# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S2: the attention stage on the fused GLM-5.3 MLA selector + worker kernels (one-request FULL-graph decode).

Per target layer (0-77) one or two launches replace vLLM's input boundary (all-reduce + residual add + RMSNorm),
the q_a / kv_a projections, the indexer, the sparse MLA decode, W_UV, o_proj and its all-reduce:

- shared layers (GLM-5.3's IndexCache layers without an indexer; 57 of 78): every rank runs the 16-head worker
  ``mla_worker_q4_h16_fp8`` over the selection its source full layer published;
- full layers (0, 1, 2, 6, 10, ..., 74; 21): ranks ``0 .. D-1`` (D = 2 shards at TP4) run the sharded selector
  ``mla_selector_q4_shard2`` (the indexer front, scores over its shard of the context, the exact top-2048 of the
  four rows, published into every rank's selection mailbox; it also appends the step's index keys to vLLM's
  indexer cache), then the consumer worker ``mla_worker_q4_h16_fp8_full``; the other ranks run the push worker
  ``mla_worker_q4_h16_push_fp8_full``.

Every worker launch: RMSNorm(x) with the input gamma, the fused q_a / kv_a projection, q norm, q_b, the absorbed
W_UK, the KV append (E4M3 latent + RoPE rows: vLLM's ``fp8`` 576-byte MLA rows, block 64) into vLLM's paged cache,
sparse attention over the selected keys, W_UV, o_proj, the TP exchange through the layer's mailbox and the residual
add: ``final = BF16(BF16(sum_r local_o_r) + x)`` (``glm53_c1.mla_worker_reference``). So the stage is ``h -> h'`` on
the reduced residual stream, like the MoE stage.

Inputs taken from vLLM at capture: the layer's KV cache and indexer cache tensors (``bind_kv_cache``), row 0 of the
step's block table (the sparse MLA metadata's ``block_table``), and per step (``AttnShared.step``, once before layer
0): ``freq`` = rows ``positions[0..3]`` of the model's FP32 interleaved RoPE table (the draft prologue copies the same
rows) and ``cur_pos`` = ``positions[0]`` (int32). Weights: the attention kernels' page packs, built from the checkpoint by
the ported weight-cache builders (``glm53_c1.weights``) into a node-local
cache (``VLLM_GLM53_C1V_CACHE``) and loaded per rank. State per layer instance (launch tickets ``full_epoch``,
``flags``, the selector's ``select_state``, the worker's ``handoff``) is zeroed at build and persists across steps:
every TP rank replays the same graph, so every instance's tickets advance in lock step, which the exchange
protocol needs.

Not yet: per-request selector seeds (installed once at build). TP8x2 (D(3), d8 mode 3, absorbed query, shared
exchange mailbox, die-placed shared workers): ``c1v/attn_tp8.py`` (roles, weights, state, slices) and
``c1v/placement.py``; this module dispatches to them.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from vllm.logger import init_logger

from . import ROWS
from .launch import launch_on_stream, pdl_enabled

logger = init_logger(__name__)

HIDDEN = 6144
ROPE = 64
TOP_K = 2048
INDEX_DIM = 128
INDEX_HEADS = 32
Q_LORA = 2048
KV_ROW_BYTES = 576  # fp8_mla_576: 512 E4M3 latent + 64 E4M3 RoPE
KV_BLOCK = 64
INDEX_BLOCK_BYTES = KV_BLOCK * (INDEX_DIM + 4)  # 128 E4M3 key bytes + one UE8M0x4 scale word per token
MAX_CONTEXT = 1 << 20
# The arena slices of these builds (the served TP4 plan's sizes).
FULL_ROWS_BYTES = 559232
SHARED_ROWS_BYTES = 393344
SELECTION_BYTES = 2750464

SELECTOR_WEIGHTS = ("gamma_x", "qaki_weight", "wis_weight", "key_gamma", "key_bias", "gamma_q", "wqb_weight")
WORKER_WEIGHTS = ("gamma_x", "input_weight", "gamma_q", "query_weight", "absorb_weight", "gamma_kv",
                  "kvb_weight", "o_weight")

# (role, entry) per topology; the selector's record also matches kShardRank.
ENTRIES = {
    "tp4": {
        "selector": "glm53_c1.mla_selector_q4_shard2",
        "full": "glm53_c1.mla_worker_q4_h16_fp8_full",
        "push": "glm53_c1.mla_worker_q4_h16_push_fp8_full",
        "worker": "glm53_c1.mla_worker_q4_h16_fp8",
    },
}


def _constants(rec: dict) -> dict:
    out = {}
    for item in rec.get("host_constants", []):
        if isinstance(item, (list, tuple)) and len(item) == 3 and item[0] != "#define":
            out[item[1]] = tuple(item[2]) if isinstance(item[2], list) else item[2]
    return out


def _record(topology: str, entry: str, shard_rank: int | None = None, args: dict | None = None) -> dict:
    """The one served record of ``entry`` (``shard_rank``: its kShardRank; ``args``: build arguments that must match,
    None meaning absent or false, for entries several records export, e.g. TP8x2's two ``_h8_fp8_full`` workers)."""

    from ..ops.glm53_c1 import kernel_table

    found = []
    for key, rec in kernel_table(topology)["kernels"].items():
        if not rec.get("served") or entry not in {e for e, _ in rec["entries"]}:
            continue
        if shard_rank is not None and _constants(rec).get("kShardRank") != shard_rank:
            continue
        built = rec.get("build", {}).get("arguments", {})
        if args and any((built.get(n) or None) != v for n, v in args.items()):
            continue
        found.append({"key": key, **rec})
    if len(found) != 1:
        raise RuntimeError(f"GLM-5.3 c1v attention: {len(found)} served {topology} records export {entry}"
                           f"{'' if shard_rank is None else f' for shard {shard_rank}'}")
    return found[0]


def _require_bf16w(rec: dict) -> None:
    """Fail closed unless an attention record is a BF16-weight build (its name ends in ``_bf16w``): the attention
    weights stay at the checkpoint's BF16, so no FP8 attention-weight build can engage."""

    if not str(rec.get("name", "")).endswith("_bf16w"):
        raise RuntimeError(f"GLM-5.3 c1v attention: record {str(rec.get('key', '?'))[:8]} ({rec.get('name')}) is not a "
                           "BF16-weight (_bf16w) build: not supported in this release")


def _checkpoint_dir(model) -> Path:
    raw = os.environ.get("VLLM_GLM53_C1V_CHECKPOINT") or getattr(model.config, "_name_or_path", "")
    if raw and Path(raw, "config.json").is_file():
        return Path(raw)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(raw, local_files_only=True))


def _cache_dir() -> Path:
    raw = os.environ.get("VLLM_GLM53_C1V_CACHE")
    if raw:
        return Path(raw)
    import vllm.envs as envs

    return Path(envs.VLLM_CACHE_ROOT) / "glm53_c1v" / "weights"


def selection_groups(model) -> list[list[int]]:
    """Full layer + the shared layers that attend over its selection, in layer order (78 layers -> 21 groups)."""

    from ..glm53_c1.model import GLM53

    groups: list[list[int]] = []
    for i, layer in enumerate(model.layers):
        if not hasattr(layer, "self_attn"):
            continue
        shared = GLM53.is_shared(i)
        has_indexer = getattr(layer.self_attn, "indexer", None) is not None
        if shared == has_indexer:
            raise RuntimeError(f"GLM-5.3 c1v attention: layer {i}: vLLM indexer={has_indexer}, shared layer={shared}")
        if shared:
            if not groups:
                raise RuntimeError("GLM-5.3 c1v attention: layer 0 must own an indexer")
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


class AttnShared:
    """Per-rank state every layer's launches share: kernels, the peer arena view, per-step inputs, scratch."""

    def __init__(self, ctx, model, layers: list[int], rope: torch.Tensor | None = None) -> None:
        from ..glm53_c1 import served
        from ..glm53_c1.model import GLM53
        from ..ops.glm53_c1 import load_kernel

        self.tp8 = ctx.topology == "tp8x2"
        if ctx.topology not in ENTRIES and not self.tp8:
            raise RuntimeError(f"GLM-5.3 c1v attention: {ctx.topology} is not ported")
        self.ctx = ctx
        dev = ctx.device
        self.shards = served.SERVED.shards
        self.selector_rank = ctx.rank < self.shards
        args = {}
        if self.tp8:
            from . import attn_tp8

            entries = attn_tp8.ENTRIES
            args = attn_tp8.ARGS
            self.shared_role, self.full_roles = attn_tp8.roles(ctx.rank, self.shards)
        else:
            entries = ENTRIES[ctx.topology]
            self.shared_role = "worker"
            self.full_roles = ("selector", "full") if self.selector_rank else ("push",)
        self.entries = entries
        roles = [self.shared_role, *self.full_roles]
        self.kernels = {}
        self.consts = {}
        self.keys_of = {}
        for role in roles:
            rec = _record(ctx.topology, entries[role], ctx.rank if role == "selector" else None, args.get(role))
            _require_bf16w(rec)
            self.kernels[role] = load_kernel(ctx.topology, rec["key"], device=dev.index)
            self.consts[role] = _constants(rec)
            self.keys_of[role] = rec["key"][:8]
        logger.info("GLM-5.3 c1v attention kernels on %s rank %d: %s", ctx.topology, ctx.rank,
                    {r: (self.keys_of[r], k.name[:60]) for r, k in self.kernels.items()})
        # Per-step inputs (written once per step before layer 0, inside the capture).
        # FP32 [2^20, 64], interleaved cos / sin (S3's MTP instance shares S2's table when both run).
        self.rope = rope if rope is not None else GLM53.rope_table(MAX_CONTEXT, device=dev)
        self.freq = torch.zeros(ROWS, ROPE, dtype=torch.float32, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        # Worker scratch (stream-ordered, shared by every layer).
        w = self.consts[self.shared_role]
        self.partial_o = torch.zeros(ROWS, 32, w["kHeads"], 512, dtype=torch.float32, device=dev)
        self.partial_lse = torch.zeros(ROWS, 32, w["kLseStride"], dtype=torch.float32, device=dev)
        for role in self.full_roles:
            if role != "selector":
                c = self.consts[role]
                if (c["kHeads"], c["kLseStride"]) != (w["kHeads"], w["kLseStride"]):
                    raise RuntimeError("GLM-5.3 c1v attention: worker builds disagree on heads")
        if self.selector_rank:
            self.qa = torch.zeros(ROWS, Q_LORA, dtype=torch.bfloat16, device=dev)
            self.raw_key = torch.zeros(ROWS, INDEX_DIM, dtype=torch.bfloat16, device=dev)
            self.head_weights = torch.zeros(ROWS, INDEX_HEADS, dtype=torch.bfloat16, device=dev)
            self.raw_query = torch.zeros(ROWS, INDEX_HEADS * INDEX_DIM, dtype=torch.bfloat16, device=dev)
            self.index_query = torch.zeros(ROWS, INDEX_HEADS, INDEX_DIM, dtype=torch.bfloat16, device=dev)
            self.scores = torch.zeros(ROWS * MAX_CONTEXT, dtype=torch.float32, device=dev)
            # TP8x2: one selected_ids per full layer (AttnStage), read by the shared layers' local-ID workers.
            self.selected_ids = None if self.tp8 else torch.zeros(ROWS, TOP_K, dtype=torch.int32, device=dev)
            self.sel_final = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16, device=dev)
        # TP8x2: each shared layer's die placement (c1v/placement.py) and each full layer's selected_ids.
        self.placer = None
        self.selected_by_layer: dict[int, torch.Tensor] = {}
        if self.tp8:
            from .placement import WorkerDiePlacer

            self.placer = WorkerDiePlacer(dev)
        self.weights = self._load_weights(model, layers)
        self.arena = None  # ctx.mailboxes.arena(), set by attach() once the mailboxes exist
        self.keys = None
        self.last_table = None
        # VLLM_GLM53_C1V_DUMP=<dir>: write every attention launch of the first capture (kernel, dims, each parameter
        # as bytes or as a named buffer + offset) to <dir>/attn_rank<r>.json, for the launch-parity check against
        # The served TP4 plan.
        self.dump_dir = os.environ.get("VLLM_GLM53_C1V_DUMP") or None
        self.dumped: list[dict] = []
        self.named: dict[str, tuple[int, int]] = {}
        self._dump_done = False
        for name in ("freq", "pos", "partial_o", "partial_lse", "qa", "raw_key", "head_weights", "raw_query",
                     "index_query", "scores", "selected_ids", "sel_final"):
            t = getattr(self, name, None)
            if t is not None:
                self.name_buffer(name, t)

    def attach(self, groups: list[list[int]], keys_prefix: str = "attn.keys") -> None:
        """After the mailboxes exist: the peer-arena view and the index-key completion (``c1v/keys.py``)."""

        from .keys import IndexKeyCompletion

        self.arena = self.ctx.mailboxes.arena()
        self.keys = None
        # STRICT: the stage counts as built only with its index-key completion (or with it disabled on purpose).
        self.keys_ok = False
        if os.environ.get("VLLM_GLM53_C1V_KEYS", "1") == "0":
            self.keys_ok = True
            return
        import torch.distributed as dist

        from vllm.distributed import get_tp_group

        keys, ok = None, 1
        try:
            keys = IndexKeyCompletion(self.ctx, [g[0] for g in groups], self.shards, keys_prefix)
        except Exception:  # noqa: BLE001 - every rank must agree before any rank launches it
            logger.exception("GLM-5.3 c1v attention: index-key completion failed to build on rank %d", self.ctx.rank)
            ok = 0
        flag = torch.tensor([ok], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_tp_group().cpu_group)
        if int(flag.item()) == 1:
            self.keys = keys
            self.keys_ok = True
        else:
            logger.warning("GLM-5.3 c1v attention: index-key completion OFF on every rank (a rank failed to build it)")

    def finish(self, stages: dict) -> None:
        """After the last layer (inside the capture): complete the non-selector ranks' index keys."""

        keys = getattr(self, "keys", None)
        if keys is None or self.last_table is None:
            return
        caches = [_pool(stages[i].layer.self_attn.indexer.k_cache.kv_cache, INDEX_BLOCK_BYTES, "indexer")
                  for i in keys.full_layers]
        keys.run(caches, self.last_table, self.pos)

    def name_buffer(self, name: str, t) -> None:
        if self.dump_dir:
            self.named[name] = (int(t.data_ptr()), int(t.numel() * t.element_size())
                                if isinstance(t, torch.Tensor) else _spec_bytes(t))

    def _where(self, value: int) -> list:
        for name, (base, size) in self.named.items():
            if base <= value < base + max(size, 1):
                return [name, value - base]
        arena = self.arena
        if arena is not None:
            for r, base in enumerate(arena.peer_addresses):
                if base <= value < base + arena.bytes_per_rank:
                    off = value - base
                    for sid, so, sz in zip(arena.slice_ids, arena.slice_offsets, arena.slice_sizes):
                        if so <= off < so + sz:
                            return [f"peer{r}:{sid}", off - so]
                    return [f"peer{r}:?", off]
        return ["?", value]

    def record(self, layer: int, role: str, entry: str, kernel, launch) -> None:
        import struct

        params = []
        for p in launch.parameters:
            item = {"kind": p.kind, "bytes": len(p.data)}
            if p.kind == "by_value":
                item["hex"] = p.data.hex()
                item["addr0"] = self._where(struct.unpack_from("<Q", p.data, 0)[0])
            elif len(p.data) == 8:
                value = struct.unpack("<Q", p.data)[0]
                where = self._where(value) if value else ["null", 0]
                item["where"] = where
                if where[0] == "?":
                    item["hex"] = p.data.hex()
            else:
                item["hex"] = p.data.hex()
            params.append(item)
        self.dumped.append({"layer": layer, "role": role, "entry": entry, "key": kernel.key, "grid": list(launch.grid),
                            "block": list(launch.block), "smem": launch.shared_memory_bytes, "params": params})

    def flush_dump(self) -> None:
        import json

        if not self.dump_dir or self._dump_done or not self.dumped:
            return
        self._dump_done = True
        os.makedirs(self.dump_dir, exist_ok=True)
        arena = self.arena
        out = {"rank": self.ctx.rank, "topology": self.ctx.topology, "launches": self.dumped,
               "slices": {sid: [so, sz] for sid, so, sz in zip(arena.slice_ids, arena.slice_offsets,
                                                                arena.slice_sizes)} if arena else {}}
        with open(os.path.join(self.dump_dir, f"attn_rank{self.ctx.rank}.json"), "w") as f:
            json.dump(out, f)
        logger.info("GLM-5.3 c1v attention: dumped %d launches to %s", len(self.dumped), self.dump_dir)

    # ------------------------------------------------------------------------------------------
    def _load_weights(self, model, layers: list[int]) -> dict[int, dict[str, dict[str, torch.Tensor]]]:
        import time

        import torch.distributed as dist

        from vllm.distributed import get_tp_group

        from ..glm53_c1 import weights as W
        from ..glm53_c1.checkpoint import CheckpointReader
        from ..glm53_c1.model import GLM53

        ctx = self.ctx
        dev = ctx.device
        cache = _cache_dir()
        rank, shards = ctx.rank, self.shards
        if self.tp8:
            return self._load_weights_tp8(model, layers, cache)
        t0 = time.monotonic()
        missing = []
        for i in layers:
            comps = self._components(i)
            for comp, owner in comps:
                if owner == rank and not W.layer_path(cache, comp, owner, i, model=GLM53).exists():
                    missing.append((i, comp))
        written = 0
        if missing:
            checkpoint = _checkpoint_dir(model)
            reader = CheckpointReader(checkpoint, memoize=True, device=dev)
            for i in sorted({i for i, _ in missing}):
                comps = tuple(c for c, owner in self._components(i) if owner == rank)
                written += len(W.build_layer(reader, cache, i, model=GLM53, components=comps, ranks=(rank,)))
            del reader
            torch.cuda.empty_cache()
        t1 = time.monotonic()
        dist.barrier(group=get_tp_group().cpu_group)
        out: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
        nbytes = 0
        for i in layers:
            if GLM53.is_shared(i):
                pack = W.load_layer(cache, "sym_attention", rank, i, dev, model=GLM53)
                out[i] = {"worker": {n: pack[n] for n in WORKER_WEIGHTS}}
            elif rank < shards:
                sel = W.load_layer(cache, "attention", 0, i, dev, model=GLM53)
                probe = W.load_layer(cache, W.FULL8_COMPONENT, rank, i, dev, model=GLM53)
                out[i] = {"selector": {n: sel[n] for n in SELECTOR_WEIGHTS},
                          "worker": {n: probe[n] for n in WORKER_WEIGHTS}}
            else:
                pack = W.load_layer(cache, W.FULL8_COMPONENT, rank, i, dev, model=GLM53)
                absq = W.load_layer(cache, W.ABSORBED_FULL8_COMPONENT, rank - shards, i, dev, model=GLM53)
                worker = {n: pack[n] for n in WORKER_WEIGHTS}
                # The push build's query pages: this rank's pages, then selector rank (r - D)'s absorbed tiles.
                worker["query_weight"] = torch.cat((worker["query_weight"], absq["absorb_weight"]))
                out[i] = {"worker": worker}
            nbytes += sum(t.numel() * t.element_size() for part in out[i].values() for t in part.values())
        torch.cuda.synchronize(dev)
        logger.info("GLM-5.3 c1v attention weights rank %d: %d layers, %.2f GiB, cache %s (%d files written in "
                    "%.1f s, load %.1f s)", rank, len(layers), nbytes / 2**30, cache, written, t1 - t0,
                    time.monotonic() - t1)
        return out

    def _load_weights_tp8(self, model, layers: list[int], cache: Path) -> dict:
        """TP8x2: every rank of a node builds its share of every file that node's ranks read (two node-local caches),
        then each rank loads its own forms (``attn_tp8.load_layer``)."""

        import time

        import torch.distributed as dist

        from vllm.distributed import get_tp_group

        from ..glm53_c1 import weights as W
        from ..glm53_c1.checkpoint import CheckpointReader
        from ..glm53_c1.model import GLM53
        from . import attn_tp8

        ctx = self.ctx
        dev = ctx.device
        rank = ctx.rank
        import socket

        # The TP ranks on this host share its node-local cache (one host per tray at TP8x2).
        hosts: list = [None] * ctx.world
        dist.all_gather_object(hosts, socket.gethostname(), group=get_tp_group().cpu_group)
        node_ranks = [r for r in range(ctx.world) if hosts[r] == hosts[rank]]
        t0 = time.monotonic()
        todo = attn_tp8.node_files(rank, node_ranks, layers, self.shards)
        missing = {i: {c: [o for o in owners if not W.layer_path(cache, c, o, i, model=GLM53).exists()]
                       for c, owners in comps.items()} for i, comps in todo.items()}
        written = 0
        if any(o for comps in missing.values() for o in comps.values()):
            reader = CheckpointReader(_checkpoint_dir(model), memoize=True, device=dev)
            for i in sorted(missing):
                for comp, owners in missing[i].items():
                    if owners:
                        written += len(W.build_layer(reader, cache, i, model=GLM53, components=(comp,),
                                                     ranks=tuple(owners)))
            del reader
            torch.cuda.empty_cache()
        t1 = time.monotonic()
        dist.barrier(group=get_tp_group().cpu_group)
        out: dict[int, dict[str, dict[str, torch.Tensor]]] = {}
        nbytes = 0
        for i in layers:
            out[i] = attn_tp8.load_layer(cache, rank, i, GLM53.is_shared(i), dev, WORKER_WEIGHTS, SELECTOR_WEIGHTS,
                                         self.shards)
            nbytes += sum(t.numel() * t.element_size() for part in out[i].values() for t in part.values())
        torch.cuda.synchronize(dev)
        logger.info("GLM-5.3 c1v attention weights tp8x2 rank %d: %d layers, %.2f GiB, cache %s (%d files written in "
                    "%.1f s, load %.1f s)", rank, len(layers), nbytes / 2**30, cache, written, t1 - t0,
                    time.monotonic() - t1)
        return out

    def _components(self, layer: int) -> list[tuple[str, int]]:
        """(component, owner rank) of the cache files ``layer`` reads on this rank."""

        from ..glm53_c1 import weights as W
        from ..glm53_c1.model import GLM53

        rank, shards = self.ctx.rank, self.shards
        if GLM53.is_shared(layer):
            return [("sym_attention", rank)]
        if rank < shards:
            return [("attention", 0), (W.FULL8_COMPONENT, rank), (W.ABSORBED_FULL8_COMPONENT, rank)]
        return [(W.FULL8_COMPONENT, rank), (W.ABSORBED_FULL8_COMPONENT, rank - shards)]

    # ------------------------------------------------------------------------------------------
    def step(self, positions: torch.Tensor) -> None:
        """Per-step inputs (inside the capture, before layer 0): RoPE rows and the first row's position."""

        torch.index_select(self.rope, 0, positions[:ROWS], out=self.freq)
        self.pos.copy_(positions[:1])

    def block_table(self, attn_layer) -> object:
        """Row 0 of the step's block table (int32), as the kernels' ``int32[blocks]`` (an even count)."""

        from vllm.forward_context import get_forward_context

        from ..ops.glm53_c1 import TensorSpec

        raw = get_forward_context().attn_metadata
        if isinstance(raw, list):
            raw = raw[0]
        meta = raw[attn_layer.layer_name] if isinstance(raw, dict) else raw
        table = meta.block_table
        if table.dtype != torch.int32 or table.dim() != 2 or table.stride(1) != 1:
            raise RuntimeError(f"GLM-5.3 c1v attention: unexpected block table {table.dtype} {tuple(table.shape)}")
        blocks = int(table.shape[1]) // 2 * 2
        if blocks * KV_BLOCK > MAX_CONTEXT:
            blocks = MAX_CONTEXT // KV_BLOCK
        return TensorSpec((blocks,), table.data_ptr(), 4)


def _spec_bytes(t) -> int:
    n = int(t.element_size())
    for d in t.shape:
        n *= int(d)
    return n


def _pool(cache: torch.Tensor, block_bytes: int, what: str):
    """A 2-D uint8 TensorSpec over vLLM's whole per-layer pool (the kernels' paged views)."""

    from ..ops.glm53_c1 import TensorSpec

    if cache.numel() == 0:
        raise RuntimeError(f"GLM-5.3 c1v attention: the {what} cache is not bound yet")
    if cache.element_size() != 1 or cache.stride(0) * cache.element_size() != block_bytes \
            or not cache[0].is_contiguous() or cache.data_ptr() % 16:
        raise RuntimeError(f"GLM-5.3 c1v attention: {what} cache layout {tuple(cache.shape)} / {cache.stride()} "
                           f"/ {cache.dtype} is not {block_bytes}-byte blocks")
    return TensorSpec((int(cache.shape[0]), block_bytes), cache.data_ptr(), 1)


class AttnStage:
    """One target layer's attention stage (selector + consumer, push worker, or shared worker)."""

    def __init__(self, ctx, layer_idx: int, layer, source: int) -> None:
        from ..glm53_c1.model import GLM53
        from ..glm53_c1.mla_selector_layout import STATE_SEED
        from ..glm53_c1.seeds import nominal_seed_words

        sh = ctx.attn_shared
        dev = ctx.device
        self.ctx = ctx
        self.layer_idx = layer_idx
        self.layer = layer
        self.shared_layer = GLM53.is_shared(layer_idx)
        self.source = source
        self.rows_slice = f"attn.{layer_idx}.rows"
        if sh.tp8 and self.shared_layer:
            from .attn_tp8 import SHARED_ROWS_SLICE

            self.rows_slice = SHARED_ROWS_SLICE  # the shared_mailbox builds: one slice for every shared layer
        self.sel_slice = f"attn.{source}.sel"
        self.selected_ids = None
        weights = sh.weights[layer_idx]

        def worker_state(role: str) -> list[torch.Tensor]:
            c = sh.consts[role]
            flags = torch.zeros(c["kFlagWords"], dtype=torch.int32, device=dev)
            if c.get("kRoleParam"):
                # A die_place build: the handoff tensor is the placement's role table + granule map (a view of its
                # granule pool), filled before the capture (prepare() reads the role table from the device).
                handoff = sh.placer.handoff(ROWS, c["kHeads"])
            else:
                handoff = torch.zeros(c["kHandoffWords"], dtype=torch.int32, device=dev)
            if handoff.numel() != c["kHandoffWords"]:
                raise RuntimeError(f"GLM-5.3 c1v attention: {role} handoff {handoff.numel()} words, build expects "
                                   f"{c['kHandoffWords']}")
            if sh.tp8 and self.shared_layer:
                from .attn_tp8 import install_shared_mailbox

                install_shared_mailbox(flags, layer_idx)
            return [torch.zeros(1, dtype=torch.int32, device=dev), flags, handoff]

        if self.shared_layer:
            self.role = sh.shared_role
            if self.role == "worker_ids":
                # This rank's own selector output of the source full layer (built before this layer).
                self.selected_ids = sh.selected_by_layer[source]
        elif sh.selector_rank:
            self.role = "full"
            c = sh.consts["selector"]
            select_state = torch.zeros(c["kSelectStateWords"], dtype=torch.int32, device=dev)
            # Install each selector node's nominal seed words (seeds.py) once, at build; the selection is
            # exact either way.
            words = torch.tensor(nominal_seed_words(f"layers.{layer_idx}"), dtype=torch.int32)
            select_state[STATE_SEED:STATE_SEED + len(words)].copy_(words)
            self.sel_state = [torch.zeros(1, dtype=torch.int32, device=dev),
                              torch.zeros(c["kFlagWords"], dtype=torch.int32, device=dev), select_state]
            self.sel_weights = [weights["selector"][n] for n in SELECTOR_WEIGHTS]
            if sh.tp8:
                # mtp_state: a target full layer's IDs, read by this rank's shared-layer local-ID workers.
                self.selected_ids = torch.full((ROWS, TOP_K), -1, dtype=torch.int32, device=dev)
                sh.selected_by_layer[layer_idx] = self.selected_ids
        else:
            self.role = sh.full_roles[0]
        self.state = worker_state(self.role)
        w = weights["worker"]
        self.w_front = [w[n] for n in ("gamma_x", "input_weight", "gamma_q", "query_weight", "absorb_weight",
                                       "gamma_kv")]
        self.w_back = [w["kvb_weight"], w["o_weight"]]
        self.final = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16, device=dev)
        if sh.dump_dir:
            L = layer_idx
            for part, tensors in weights.items():
                for n, t in tensors.items():
                    sh.name_buffer(f"w.{L}.{part}.{n}", t)
            for n, t in zip(("full_epoch", "flags", "handoff"), self.state):
                sh.name_buffer(f"s.{L}.{self.role}.{n}", t)
            if self.role == "full":
                for n, t in zip(("full_epoch", "flags", "select_state"), self.sel_state):
                    sh.name_buffer(f"s.{L}.selector.{n}", t)
            if self.selected_ids is not None and not self.shared_layer:
                sh.name_buffer(f"s.{L}.selected_ids", self.selected_ids)
            sh.name_buffer(f"out.{L}", self.final)

    def run(self, h: torch.Tensor) -> torch.Tensor:
        """``h``: BF16 ``[ROWS, hidden]``, the reduced residual stream entering the layer. Returns the stream after
        attention (o_proj all-reduced and added)."""

        from ..ops.glm53_c1 import Call

        ctx, sh = self.ctx, self.ctx.attn_shared
        assert h.shape == (ROWS, HIDDEN) and h.dtype == torch.bfloat16
        h = h.contiguous()
        attn = self.layer.self_attn
        stream = torch.cuda.current_stream().cuda_stream
        table = sh.block_table(attn)
        sh.last_table = table
        kv = _pool(attn.kv_cache, KV_BLOCK * KV_ROW_BYTES, "MLA")
        if sh.dump_dir and not sh._dump_done:
            sh.name_buffer("block_table", table)
            sh.name_buffer(f"kv.{self.layer_idx}", kv)
            sh.name_buffer(f"in.{self.layer_idx}", h)
        x = h
        if self.role == "full":
            index = _pool(attn.indexer.k_cache.kv_cache, INDEX_BLOCK_BYTES, "indexer")
            if sh.dump_dir and not sh._dump_done:
                sh.name_buffer(f"idx.{self.layer_idx}", index)
            capacity = table.shape[0] * KV_BLOCK
            scores = sh.scores[: ROWS * capacity].view(ROWS, capacity)
            call = Call(
                tensors=[h, *self.sel_weights, sh.freq, sh.pos, index, *self.sel_state, table,
                         sh.qa, sh.raw_key, sh.head_weights, sh.raw_query, sh.index_query, scores,
                         sh.selected_ids if self.selected_ids is None else self.selected_ids, sh.sel_final],
                scalars=[sh.arena, self.rows_slice, self.sel_slice],
            )
            self._launch("selector", call, stream)
            x = sh.sel_final
        if self.role == "worker_ids":
            # The local-ID build reads the source layer's selected_ids instead of a selection slice.
            call = Call(
                tensors=[x, *self.w_front, sh.freq, sh.pos, kv, kv, *self.w_back, *self.state, self.selected_ids,
                         table, sh.partial_o, sh.partial_lse, self.final],
                scalars=[sh.arena, self.rows_slice],
            )
        else:
            call = Call(
                tensors=[x, *self.w_front, sh.freq, sh.pos, kv, kv, *self.w_back, *self.state, table,
                         sh.partial_o, sh.partial_lse, self.final],
                scalars=[sh.arena, self.rows_slice, self.sel_slice],
            )
        self._launch(self.role, call, stream)
        return self.final

    def _launch(self, role: str, call, stream: int) -> None:
        sh = self.ctx.attn_shared
        kernel = sh.kernels[role]
        launch = kernel.prepare(sh.entries[role], call)
        self.ctx.keepalive.append(launch)
        self.ctx.count("attn")
        if sh.dump_dir and not sh._dump_done:
            sh.record(self.layer_idx, role, sh.entries[role], kernel, launch)
            if self.layer_idx == max(self.ctx.attn) and role != "selector":
                sh.flush_dump()
        launch_on_stream(kernel, launch, stream, pdl=pdl_enabled())


def mailbox_slices(groups: list[list[int]], keys_prefix: str = "attn.keys") -> list[tuple[str, int]]:
    """Each full layer's exchange slice directly followed by its selection slice (the selector reads both at a fixed
    distance), then each shared layer's exchange slice; the index-key completion's staging and flag."""

    from ..glm53_c1 import topology
    from .keys import IndexKeyCompletion

    if topology.TOPOLOGY.world == 8:
        from . import attn_tp8

        if keys_prefix != "attn.keys":
            raise NotImplementedError("GLM-5.3 c1v: a second index-key completion instance (S3) is not ported to TP8x2")
        return attn_tp8.mailbox_slices(groups)
    out: list[tuple[str, int]] = list(IndexKeyCompletion.slices(keys_prefix))
    for group in groups:
        full, shared = group[0], group[1:]
        out += [(f"attn.{full}.rows", FULL_ROWS_BYTES), (f"attn.{full}.sel", SELECTION_BYTES)]
        out += [(f"attn.{i}.rows", SHARED_ROWS_BYTES) for i in shared]
    return out
