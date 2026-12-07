# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S3 at TP8x2: layer 78's attention roles of the non-HTDS draft path (the MTP predictor's
attention with D(3) shards, HTDS off). The rest of the stage (prologue, preprocess, row-a gather,
BF16 MoE, greedy head) is ``draft.py``'s, topology-generic.

- catch-up (four rows, the gathered catch-up's only-row form over the accepted row ``a``): ranks 0-2 run the sharded
  only-row selector (rank 0 ``mla_selector_q4_shard3_only_row``; ranks 1-2 the ``_pull_fp8`` builds, which also take
  the latent caches); ranks 3-7 the 14-head only-row push worker ``mla_worker_q4_h14_only_row_push_fp8``. Every rank
  ends with the attention output rows (row ``a`` is the one used).
- proposals (one row, anchored on the catch-up's selection of row ``a``): rank 0 the exchange-only selector
  ``mla_selector_shared`` (no heads; it receives the o_proj exchange), ranks 1-7 the 10-head
  ``mla_worker_anchored_fp8``.
Weights (the node-local weight cache, layer 78): rank 0's ``attention`` pack = the selectors' (ranks 0-2); ranks 3-7 their
``catchup3_attention`` pack (push workers); ranks 1-7 their own ``attention`` pack (anchored workers).
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

HIDDEN = 6144
ROPE = 64
TOP_K = 2048
MTP_LAYER = 78
SHARDS = 3
CATCHUP_ROWS_BYTES = 917504 + 18432  # kMailboxBytes + kLatentStageBytes (the pull selectors' kOutputSliceBytes)
CATCHUP_SEL_BYTES = 3020800  # kShardSelectionBytes
PROPOSAL_ROWS_BYTES = 917504
SELECTOR_WEIGHTS = ("gamma_x", "qaki_weight", "wis_weight", "key_gamma", "key_bias", "gamma_q", "wqb_weight")
WORKER_FRONT = ("gamma_x", "input_weight", "gamma_q", "query_weight", "absorb_weight", "gamma_kv")
WORKER_BACK = ("kvb_weight", "o_weight")


def roles(rank: int) -> dict[str, tuple[str, int | None]]:
    """role -> (arena entry, kShardRank) on ``rank``."""

    out: dict[str, tuple[str, int | None]] = {}
    if rank == 0:
        out["csel"] = ("glm53_c1.mla_selector_q4_shard3_only_row", 0)
        out["pshared"] = ("glm53_c1.mla_selector_shared", None)
    else:
        if rank < SHARDS:
            out["csel"] = ("glm53_c1.mla_selector_q4_shard3_only_row_pull_fp8", rank)
        else:
            out["cpush"] = ("glm53_c1.mla_worker_q4_h14_only_row_push_fp8", None)
        out["anchored"] = ("glm53_c1.mla_worker_anchored_fp8", None)
    return out


def _record(entry: str, shard_rank: int | None) -> dict:
    from ..ops.glm53_c1 import kernel_table
    from .draft import _consts

    found = []
    for key, rec in kernel_table("tp8x2")["kernels"].items():
        if not rec.get("served") or entry not in {e for e, _ in rec["entries"]}:
            continue
        if shard_rank is not None and _consts(rec).get("kShardRank") != shard_rank:
            continue
        found.append({"key": key, **rec})
    if len(found) != 1:
        raise RuntimeError(f"GLM-5.3 c1v draft TP8x2: {len(found)} served records export {entry} ({shard_rank})")
    from .attn import _require_bf16w

    _require_bf16w(found[0])
    return found[0]


def mailbox_slices() -> list[tuple[str, int]]:
    from .keys import IndexKeyCompletion

    from .draft import KEYS_PREFIX

    return [*IndexKeyCompletion.slices(KEYS_PREFIX),
            ("draft.catchup.attn.rows", CATCHUP_ROWS_BYTES), ("draft.catchup.attn.sel", CATCHUP_SEL_BYTES),
            ("draft.p0.attn", PROPOSAL_ROWS_BYTES), ("draft.p1.attn", PROPOSAL_ROWS_BYTES)]


def _components(rank: int) -> list[tuple[str, int]]:
    """(component, owner) of the cache files ``rank`` reads; it builds those it owns."""

    if rank == 0:
        return [("attention", 0)]
    out = [("attention", 0), ("attention", rank)] if rank < SHARDS else [("attention", rank)]
    if rank >= SHARDS:
        out.append(("catchup3_attention", rank))
    return out


class Tp8Attention:
    def __init__(self, stage, mtp, rope: torch.Tensor) -> None:
        from ..glm53_c1.mla_selector_layout import STATE_SEED
        from ..glm53_c1.seeds import nominal_seed_words
        from ..ops.glm53_c1 import load_kernel
        from .draft import _consts
        from .keys import IndexKeyCompletion

        ctx = stage.ctx
        dev = ctx.device
        self.stage, self.ctx, self.rank = stage, ctx, ctx.rank
        self.rope = rope
        self.kernels, self.c, self.entries = {}, {}, {}
        for role, (entry, shard_rank) in roles(self.rank).items():
            rec = _record(entry, shard_rank)
            self.kernels[role] = load_kernel("tp8x2", rec["key"], device=dev.index)
            self.c[role] = _consts(rec)
            self.entries[role] = entry
        packs = self._load_weights(mtp)
        i32 = dict(dtype=torch.int32, device=dev)
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        f32 = dict(dtype=torch.float32, device=dev)
        self.final4 = torch.zeros(4, HIDDEN, **bf16)
        if "csel" in self.c:
            c = self.c["csel"]
            self.sel_w = [packs[("attention", 0)][n] for n in SELECTOR_WEIGHTS]
            state = torch.zeros(c["kSelectStateWords"], **i32)
            words = torch.tensor(nominal_seed_words(f"layers.{MTP_LAYER}"), dtype=torch.int32)
            state[STATE_SEED:STATE_SEED + len(words)].copy_(words)
            self.sel_state = [torch.zeros(1, **i32), torch.zeros(c["kFlagWords"], **i32), state]
            self.sel_scratch = [torch.zeros(4, 2048, **bf16), torch.zeros(4, 128, **bf16), torch.zeros(4, 32, **bf16),
                                torch.zeros(4, 32 * 128, **bf16), torch.zeros(4, 32, 128, **bf16)]
            self.scores = torch.zeros(4 * (1 << 20), **f32)
            self.selected = torch.zeros(4, TOP_K, **i32)
        if "cpush" in self.c:
            c = self.c["cpush"]
            p = packs[("catchup3_attention", self.rank)]
            self.push_front = [p[n] for n in WORKER_FRONT]
            self.push_back = [p[n] for n in WORKER_BACK]
            self.push_state = [torch.zeros(1, **i32), torch.zeros(c["kFlagWords"], **i32),
                               torch.zeros(c["kHandoffWords"], **i32)]
            self.push_res = [torch.zeros(4, 32, c["kHeads"], 512, **f32), torch.zeros(4, 32, c["kLseStride"], **f32)]
        self.anch = {}
        self.pshared = {}
        for s in (0, 1):
            if "anchored" in self.c:
                c = self.c["anchored"]
                p = packs[("attention", self.rank)]
                self.anch[s] = {
                    "front": [p[n] for n in WORKER_FRONT], "back": [p[n] for n in WORKER_BACK],
                    "state": [torch.zeros(1, **i32), torch.zeros(c["kFlagWords"], **i32),
                              torch.zeros(c["kHandoffWords"], **i32)],
                    "res": [torch.zeros(1, 32, c["kHeads"], 512, **f32), torch.zeros(1, 32, c["kLseStride"], **f32),
                            torch.zeros(1, HIDDEN, **bf16)],
                }
            else:
                c = self.c["pshared"]
                self.pshared[s] = {"state": [torch.zeros(1, **i32), torch.zeros(c["kFlagWords"], **i32)],
                                   "final": torch.zeros(1, HIDDEN, **bf16)}
        self.keys = IndexKeyCompletion(stage.proxy, [MTP_LAYER], SHARDS, stage_keys_prefix())
        logger.info("GLM-5.3 c1v draft TP8x2 attention rank %d: %s", self.rank,
                    {r: k.name[:56] for r, k in self.kernels.items()})

    def _load_weights(self, mtp) -> dict:
        import torch.distributed as dist

        from vllm.distributed import get_tp_group

        from ..glm53_c1 import weights as W
        from ..glm53_c1.checkpoint import CheckpointReader
        from ..glm53_c1.model import GLM53
        from .attn import _cache_dir, _checkpoint_dir

        dev = self.ctx.device
        cache = _cache_dir()
        mine = [(comp, owner) for comp, owner in _components(self.rank) if owner == self.rank]
        missing = [(comp, owner) for comp, owner in mine
                   if not W.layer_path(cache, comp, owner, MTP_LAYER, model=GLM53).exists()]
        if missing:
            reader = CheckpointReader(_checkpoint_dir(mtp), memoize=True, device=dev)
            W.build_layer(reader, cache, MTP_LAYER, model=GLM53, components=tuple(c for c, _ in missing),
                          ranks=(self.rank,))
            del reader
            torch.cuda.empty_cache()
        dist.barrier(group=get_tp_group().cpu_group)
        return {(comp, owner): W.load_layer(cache, comp, owner, MTP_LAYER, dev, model=GLM53)
                for comp, owner in _components(self.rank)}

    def _launch(self, role: str, call) -> None:
        from .launch import launch_on_stream, pdl_enabled

        kernel = self.kernels[role]
        launch = kernel.prepare(self.entries[role], call)
        self.ctx.keepalive.append(launch)
        self.ctx.count("draft")
        launch_on_stream(kernel, launch, torch.cuda.current_stream().cuda_stream, pdl=pdl_enabled())

    def catchup(self, x: torch.Tensor, freq: torch.Tensor, pos: torch.Tensor, sel_row: torch.Tensor,
                side: bool = False) -> torch.Tensor:
        """Layer 78's attention over the four catch-up rows (row ``a`` of the output is the one the MoE takes).
        ``side`` (dkeys): the index-key completion runs on the stage's forked stream (joined by the stage at the end
        of the draft prefill), beside the MoE and head instead of between the attention and the MoE."""

        from ..ops.glm53_c1 import Call
        from .attn import INDEX_BLOCK_BYTES, KV_BLOCK, KV_ROW_BYTES, _pool
        from .draft import block_table

        attn = self.stage.layer.mtp_block.self_attn
        table = block_table(attn)
        kv = _pool(attn.kv_cache, KV_BLOCK * KV_ROW_BYTES, "MLA")
        arena = self.ctx.mailboxes.arena()
        slices = [arena, "draft.catchup.attn.rows", "draft.catchup.attn.sel"]
        if "csel" in self.c:
            index = _pool(attn.indexer.k_cache.kv_cache, INDEX_BLOCK_BYTES, "indexer")
            capacity = table.shape[0] * KV_BLOCK
            scores = self.scores[: 4 * capacity].view(4, capacity)
            extra = [sel_row] + ([kv, kv] if self.rank != 0 else [])
            call = Call(tensors=[x, *self.sel_w, freq, pos, index, *self.sel_state, *extra, table, *self.sel_scratch,
                                 scores, self.selected, self.final4], scalars=slices)
            self._launch("csel", call)
        else:
            call = Call(tensors=[x, *self.push_front, freq, pos, kv, kv, *self.push_back, *self.push_state, sel_row,
                                 table, *self.push_res, self.final4], scalars=slices)
            self._launch("cpush", call)
        caches = [_pool(attn.indexer.k_cache.kv_cache, INDEX_BLOCK_BYTES, "indexer")]
        if side and self.keys._kernel is not None:
            # The rows' keys are read only by later stock indexer reads (none in the draft graphs), and rank 0 rewrites
            # the staging only in the next propose's catch-up, after exchanges every rank enters behind this join.
            stream = self.stage.side_stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.keys.run(caches, table, pos)
            self.stage._join = stream
        else:
            self.keys.run(caches, table, pos)
        return self.final4

    def proposal(self, s: int, x: torch.Tensor, freq: torch.Tensor, pos: torch.Tensor, sel_row: torch.Tensor,
                 sel_ctx: torch.Tensor) -> torch.Tensor:
        from ..ops.glm53_c1 import Call
        from .attn import KV_BLOCK, KV_ROW_BYTES, _pool
        from .draft import block_table

        arena = self.ctx.mailboxes.arena()
        rows = f"draft.p{s}.attn"
        if "pshared" in self.c:
            st = self.pshared[s]
            self._launch("pshared", Call(tensors=[x, pos, *st["state"], st["final"]], scalars=[arena, rows]))
            return st["final"]
        attn = self.stage.layer.mtp_block.self_attn
        table = block_table(attn)
        kv = _pool(attn.kv_cache, KV_BLOCK * KV_ROW_BYTES, "MLA")
        a = self.anch[s]
        call = Call(tensors=[x, *a["front"], freq, pos, kv, kv, *a["back"], *a["state"], sel_row, sel_ctx, table,
                             *a["res"]], scalars=[arena, rows, "draft.catchup.attn.sel"])
        self._launch("anchored", call)
        return a["res"][-1]


def stage_keys_prefix() -> str:
    from .draft import KEYS_PREFIX

    return KEYS_PREFIX
