# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S3: the MTP drafter stage on the fused GLM-5.3 draft kernels (one-request FULL-graph decode, MTP K = 3).

vLLM keeps the speculator (``target_dependent_ar`` + ``autoregressive``): its draft-prefill FULL graph (the four
target rows) and its fused multi-step decode FULL graph (the K - 1 = 2 one-row draft steps), its input preparation,
the draft-token bookkeeping (``update_draft_inputs``) and the rejection sampler. Inside those two captures the MTP
model's forward (``DeepseekV32MTP.forward``) and the greedy draft head (``sample_draft``) run on the fused kernels:

draft prefill (4 rows, the "catch-up"):
  prologue_q4 (embedding rows of the shifted tokens + RoPE rows) -> mtp_preprocess_q4 (enorm / hnorm, eh_proj split
  over the ranks' input columns, exchange) -> layer 78's attention (S2's selector + worker builds: writes the four
  rows' KV and index keys, publishes the selection) -> gather the accepted row (``last_token_indices``) ->
  fused_moe_bf16 (one row: norm, router, the BF16 experts read in place from vLLM's Triton tensors, shared expert,
  exchange, residual) -> lm_head_top1_q1 (shared_head.norm, the BF16 head shard, logits rounded to BF16, exact
  top-1 over the whole vocabulary with the lowest index on ties, cross-rank merge) = draft token 0;
draft step s = 1, 2 (the "proposals"):
  prologue_q1 -> mtp_preprocess_q1 -> mla_worker_anchored (the accepted row's selection of the prefill step, as vLLM's
  index sharing of MTP steps; appends the row's KV) -> fused_moe_bf16 -> lm_head_top1_q1 = draft token s.

The head is the greedy draft (``draft_sample_method="greedy"``, vLLM's default): the argmax of the BF16-rounded
logits over the whole vocabulary, what vLLM's ``greedy_argmax(compute_logits(h))`` returns up to the GEMM's
accumulation order (Q2). The stage is off for probabilistic drafting. The recycled hidden row is the head's
normalized row (vLLM recycles the post-final-norm hidden). The draft token is clamped into the vocabulary (an
all-NaN logit shard publishes an out-of-range index; such a draft is rejected by the target, never trapped).

Weights: vLLM's loaded MTP tensors (enorm / hnorm, eh_proj, the MoE's gate / router / shared / BF16 experts in
place, shared_head.norm / head), packed by the ``glm53_c1`` builders; layer 78's attention packs from the node-local
c1 weight cache (S2's ``AttnShared``); the embedding table all-gathered once from the TP shards.

Kernel instances (state, mailbox slices): ``catchup`` (prefill), ``p0`` / ``p1`` (draft steps 1 / 2). Every rank
replays the same draft graphs; the draft-prefill and draft-decode graphs always run together (K = 3), so every
instance's tickets and the selection generation the anchored workers expect advance in lock step.

Draft-graph levers (pseudo-stages in ``VLLM_GLM53_C1V_STAGES``, each under ``VLLM_GLM53_C1V_AB`` for a lock-step A/B;
TP8x2 only, a TP4 build declines them with a log line):

- ``htds`` (head-terminated draft steps): the catch-up head and the step-1 head are the HTDS builds; besides the
  top-1 they write the next draft step's layer-78 input row (the FP32 token table's embedding half + the hidden half's
  partials, the preprocess's sums in its order) and RoPE row, so draft steps 1 and 2 run no prologue / preprocess.
- ``dglue`` (draft bookkeeping in the stage): the stage writes each draft token straight into the speculator's
  ``draft_tokens`` and computes the draft steps' positions (the stock chain: ``min(p + 1, max_model_len - 1)`` per
  step, then the prologue clamp) in its catch-up prep; the speculator then skips, for a propose whose draft graphs
  carry the stage, the stock bookkeeping no kernel of those graphs reads (the positions gather, the draft sampler,
  the prefill epilogue, the top-k compaction, ``_prepare_decode_inputs``, the steps' slot mappings / attention
  metadata / step counter, ``update_draft_inputs``). Without ``htds`` a step takes its token and hidden row from the
  previous head (the bytes stock copies through ``input_ids`` / ``hidden_states``).
- ``dkeys``: layer 78's index-key completion runs on a forked capture stream, beside the catch-up MoE and head,
  joined at the end of the draft prefill (it feeds only later stock indexer reads).

``VLLM_GLM53_C1V_DRAFT_CHECK=1`` (dev): the stock bookkeeping keeps running and every draft forward also computes the
stock reference inside the graphs and counts differing words on the device (HTDS rows / RoPE rows / head token and
row vs prologue + preprocess + the plain head; dglue positions / tokens / hidden rows / draft tokens vs stock's);
the counts are logged every 256 proposes (expected 0).
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from .launch import launch_on_stream, pdl_enabled

logger = init_logger(__name__)

HIDDEN = 6144
VOCAB = 154880
ROPE = 64
ROWS4 = 4
STEPS = 2  # draft decode steps per verify step (MTP K = 3)
MTP_LAYER = 78
INSTANCES = ("catchup", "p0", "p1")
KEYS_PREFIX = "draft.keys"
HTDS_SEL = "glm53_c1.lm_head_top1_q1_htds_select"
HTDS_PROP = "glm53_c1.lm_head_top1_q1_htds_proposal"
HTDS_SLICE_BYTES = 4096 + 2 * 8 * 64 * 8 * 16  # top-1 mailbox + the half-partial mailbox (prepare.py _htds_layout)
#: The draft-graph levers (pseudo-stages; see the module docstring).
LEVERS = ("htds", "dglue", "dkeys")
# check-mode counter slots
CK_STEPS, CK_HX, CK_HF, CK_HTOK, CK_HROW, CK_GPOS, CK_GTOK, CK_GROW, CK_GDRAFT, CK_EVENTS = range(10)
CK_NAMES = ("steps", "htds_x", "htds_freq", "htds_tok", "htds_row", "glue_pos", "glue_tok", "glue_row",
            "glue_draft", "events")


def check_mode() -> bool:
    """``VLLM_GLM53_C1V_DRAFT_CHECK=1`` (dev): see the module docstring."""
    return os.environ.get("VLLM_GLM53_C1V_DRAFT_CHECK", "0") == "1"


def levers_wanted(ctx) -> set[str]:
    """The draft-graph levers listed in the stages that this build serves (TP8x2)."""
    return set(LEVERS) & set(ctx.stages) if ctx.topology == "tp8x2" else set()


def _consts(rec: dict) -> dict:
    out = {}
    for item in rec.get("host_constants", []):
        if isinstance(item, (list, tuple)) and len(item) == 3 and item[0] != "#define":
            out[item[1]] = tuple(item[2]) if isinstance(item[2], list) else item[2]
    return out


def _find(topology: str, family: str, entry: str, q: int | None = None, exclude: tuple[str, ...] = ()) -> dict:
    """The one served record of ``family`` that exports ``entry`` (and has ``kQTokens == q``)."""

    from ..ops.glm53_c1 import kernel_table

    found = []
    for key, rec in kernel_table(topology)["kernels"].items():
        if not rec.get("served") or rec["family"] != family or rec.get("use", "decode") != "decode":
            continue
        if entry not in {e for e, _ in rec["entries"]} or any(x in rec["name"] for x in exclude):
            continue
        if q is not None and _consts(rec).get("kQTokens") != q:
            continue
        found.append({"key": key, **rec})
    if len(found) != 1:
        raise RuntimeError(f"GLM-5.3 c1v draft: {len(found)} served {topology} {family} records export {entry}"
                           f"{'' if q is None else f' with kQTokens {q}'}")
    return found[0]


# (role, family, arena entry, kQTokens, name exclusions)
ROLES = {
    "tp4": (
        ("prologue4", "prologue", "glm53_c1.prologue_q4", 4, ()),
        ("prologue1", "prologue", "glm53_c1.prologue", 1, ()),
        ("pre4", "mtp_preprocess", "glm53_c1.mtp_preprocess_q4", 4, ("table",)),
        ("pre1", "mtp_preprocess", "glm53_c1.mtp_preprocess_q1", 1, ()),
        ("moe", "fused_moe", "glm53_c1.fused_moe_bf16", None, ()),
        ("head", "lm_head", "glm53_c1.lm_head_top1_q1", 1, ("tail", "htds", "sampled")),
        ("anchored", "mla_worker", "glm53_c1.mla_worker_anchored_h16_fp8", 1, ()),
    ),
    # TP8x2: layer 78's attention roles are rank-specific (draft_tp8.py).
    "tp8x2": (
        ("prologue4", "prologue", "glm53_c1.prologue_q4", 4, ()),
        ("prologue1", "prologue", "glm53_c1.prologue", 1, ()),
        ("pre4", "mtp_preprocess", "glm53_c1.mtp_preprocess_q4", 4, ("table",)),
        ("pre1", "mtp_preprocess", "glm53_c1.mtp_preprocess_q1", 1, ()),
        ("moe", "fused_moe", "glm53_c1.fused_moe_bf16", None, ()),
        ("head", "lm_head", "glm53_c1.lm_head_top1_q1", 1, ("tail", "htds", "sampled")),
    ),
}


def block_table(attn_layer):
    """Row 0 of the step's block table for ``attn_layer`` (int32, an even count), from the forward context."""

    from vllm.forward_context import get_forward_context

    from ..ops.glm53_c1 import TensorSpec
    from .attn import KV_BLOCK, MAX_CONTEXT

    raw = get_forward_context().attn_metadata
    if isinstance(raw, list):
        raw = raw[0]
    meta = raw[attn_layer.layer_name] if isinstance(raw, dict) else raw
    table = meta.block_table
    if table.dtype != torch.int32 or table.dim() != 2 or table.stride(1) != 1:
        raise RuntimeError(f"GLM-5.3 c1v draft: unexpected block table {table.dtype} {tuple(table.shape)}")
    blocks = int(table.shape[1]) // 2 * 2
    if blocks * KV_BLOCK > MAX_CONTEXT:
        blocks = MAX_CONTEXT // KV_BLOCK
    return TensorSpec((blocks,), table.data_ptr(), 4)


@triton.jit
def _prep_kernel(ids_ptr, pos_ptr, lti_ptr, tok_ptr, pos_out_ptr, row_ptr, ctx_ptr, n, vocab, pos_max,
                 PREFILL: tl.constexpr, BLOCK: tl.constexpr):
    """The stage's int32 inputs: tokens clamped into the vocabulary (the prologue traps on others), the first row's
    position (clamped below the RoPE table's last full window), and at the draft prefill the accepted row and its
    context length (the anchored workers' selection row and key count)."""
    i = tl.arange(0, BLOCK)
    m = i < n
    t = tl.load(ids_ptr + i, mask=m, other=0).to(tl.int32)
    t = tl.minimum(tl.maximum(t, 0), vocab - 1)
    tl.store(tok_ptr + i, t, mask=m)
    p0 = tl.load(pos_ptr).to(tl.int64)
    p0 = tl.minimum(tl.maximum(p0, 0), pos_max)
    tl.store(pos_out_ptr, p0.to(tl.int32))
    if PREFILL:
        a = tl.load(lti_ptr).to(tl.int64)
        a = tl.minimum(tl.maximum(a, 0), n - 1)
        pa = tl.load(pos_ptr + a).to(tl.int64)
        pa = tl.minimum(tl.maximum(pa, 0), pos_max)
        tl.store(row_ptr, a.to(tl.int32))
        tl.store(ctx_ptr, (pa + 1).to(tl.int32))


@triton.jit
def _token_kernel(tok_ptr, out_ptr, vocab):
    """The head's int32 token -> vLLM's int64 draft token, clamped into the vocabulary."""
    t = tl.load(tok_ptr)
    t = tl.minimum(tl.maximum(t, 0), vocab - 1)
    tl.store(out_ptr, t.to(tl.int64))


@triton.jit
def _prep_glue_kernel(ids_ptr, pos_ptr, lti_ptr, tok_ptr, pos_out_ptr, row_ptr, ctx_ptr, pos1_ptr, mml_ptr,
                      pos_copy_ptr, vocab, pos_max, COPY_POS: tl.constexpr, BLOCK: tl.constexpr):
    """dglue: ``_prep_kernel`` (PREFILL) over the four rows, plus the two draft steps' positions as the stock chain
    makes them: the prefill epilogue's ``positions[a]``, ``_prepare_decode_inputs``'s ``min(p + 1, max_model_len -
    1)``, ``update_draft_inputs``'s same step, each read by the step's ``_prep_kernel`` (clamp into the RoPE table).
    With COPY_POS also the HTDS select head's position scratch (= the first row's position)."""
    i = tl.arange(0, BLOCK)
    m = i < BLOCK
    t = tl.load(ids_ptr + i, mask=m, other=0).to(tl.int32)
    t = tl.minimum(tl.maximum(t, 0), vocab - 1)
    tl.store(tok_ptr + i, t, mask=m)
    p0 = tl.load(pos_ptr).to(tl.int64)
    p0 = tl.minimum(tl.maximum(p0, 0), pos_max)
    tl.store(pos_out_ptr, p0.to(tl.int32))
    if COPY_POS:
        tl.store(pos_copy_ptr, p0.to(tl.int32))
    a = tl.load(lti_ptr).to(tl.int64)
    a = tl.minimum(tl.maximum(a, 0), BLOCK - 1)
    pa_raw = tl.load(pos_ptr + a).to(tl.int64)
    pa = tl.minimum(tl.maximum(pa_raw, 0), pos_max)
    tl.store(row_ptr, a.to(tl.int32))
    tl.store(ctx_ptr, (pa + 1).to(tl.int32))
    mml = tl.load(mml_ptr).to(tl.int64)
    q1 = tl.minimum(pa_raw + 1, mml - 1)
    q2 = tl.minimum(q1 + 1, mml - 1)
    tl.store(pos1_ptr, tl.minimum(tl.maximum(q1, 0), pos_max).to(tl.int32))
    tl.store(pos1_ptr + 1, tl.minimum(tl.maximum(q2, 0), pos_max).to(tl.int32))


@triton.jit
def _post_glue_kernel(tok_ptr, draft_ptr, col, next_tok_ptr, vocab, WRITE_TOK: tl.constexpr):
    """dglue: the head's int32 token -> draft_tokens[0, col] (int64, clamped as ``_token_kernel``); with WRITE_TOK
    also the next plain draft step's token (stock: input_ids -> that step's ``_prep_kernel`` clamp)."""
    t = tl.load(tok_ptr)
    t = tl.minimum(tl.maximum(t, 0), vocab - 1)
    tl.store(draft_ptr + col, t.to(tl.int64))
    if WRITE_TOK:
        tl.store(next_tok_ptr, t)


class _Proxy:
    """The fields of the executor context S2's ``AttnShared`` / ``AttnStage`` read, with the MTP layer's instance."""

    def __init__(self, ctx, attn_shared) -> None:
        self.attn_shared = attn_shared
        self.device = ctx.device
        self.keepalive = ctx.keepalive
        self.rank = ctx.rank
        self.world = ctx.world
        self.topology = ctx.topology
        self.attn = {MTP_LAYER: None}
        self._ctx = ctx

    @property
    def mailboxes(self):
        return self._ctx.mailboxes

    def count(self, name: str) -> None:
        # STRICT bookkeeping: layer 78's attention launches (S2's classes) are the draft stage's.
        self._ctx.count("draft")


def supported(ctx, mtp) -> str | None:
    """Why the stage cannot run here (None: it can)."""

    from vllm.config import get_current_vllm_config

    if ctx.topology not in ROLES:
        return f"{ctx.topology} is not ported yet (TP4 first)"
    cfg = get_current_vllm_config()
    spec = cfg.speculative_config
    if spec is None or spec.num_speculative_tokens != STEPS + 1:
        return "needs MTP with num_speculative_tokens = 3"
    if getattr(spec, "draft_sample_method", "greedy") != "greedy":
        return "the stage's head is the greedy draft; probabilistic drafting runs stock"
    verify = getattr(spec, "rejection_sample_method", "standard")
    if verify not in ("standard", "synthetic"):
        return f"rejection_sample_method {verify!r}: only standard verification (or its synthetic measurement mode) " \
               "runs the stage; other verification methods run the stock drafter"
    if cfg.model_config.max_model_len + ROWS4 > (1 << 20):
        return "max_model_len + 4 exceeds the RoPE table (2^20 rows)"
    return None


def mailbox_slices(ctx) -> list[tuple[str, int]]:
    """The stage's peer-memory slices: layer 78's attention (rows then selection, as the selector reads them), its
    index-key completion, and each instance's preprocess / worker / MoE / head exchange slices."""

    from . import attn

    c = {role: _consts(_find(ctx.topology, fam, entry, q, ex)) for role, fam, entry, q, ex in ROLES[ctx.topology]}
    if ctx.topology == "tp4":
        out = attn.mailbox_slices([[MTP_LAYER]], keys_prefix=KEYS_PREFIX)
    else:
        from .draft_tp8 import mailbox_slices as tp8_slices

        out = tp8_slices()
    for inst in INSTANCES:
        q4 = inst == "catchup"
        out.append((f"draft.{inst}.pre", c["pre4" if q4 else "pre1"]["kMailboxBytes"]))
        if not q4 and ctx.topology == "tp4":
            out.append((f"draft.{inst}.attn", c["anchored"]["kMailboxBytes"]))
        out.append((f"draft.{inst}.moe", c["moe"]["kMailboxBytes"]))
        out.append((f"draft.{inst}.head", c["head"]["kMailboxBytes"]))
    if "htds" in levers_wanted(ctx):
        out += [("draft.catchup.htds", HTDS_SLICE_BYTES), ("draft.p0.htds", HTDS_SLICE_BYTES)]
    return out


class DraftStage:
    """One rank's S3 kernels, weights, state and scratch."""

    def __init__(self, ctx, mtp) -> None:
        import time

        from vllm.distributed import get_tp_group

        from ..glm53_c1 import served
        from ..ops.glm53_c1 import load_kernel
        from .attn import AttnShared, AttnStage

        t0 = time.monotonic()
        self.ctx = ctx
        self.mtp = mtp
        dev = ctx.device
        self.rank, self.world = ctx.rank, ctx.world
        layer = mtp.model.layers[str(mtp.model.mtp_start_layer_idx)]
        self.layer = layer
        block = layer.mtp_block
        self.kernels, self.c, self.entries = {}, {}, {}
        for role, fam, entry, q, ex in ROLES[ctx.topology]:
            rec = _find(ctx.topology, fam, entry, q, ex)
            if fam.startswith("mla_"):
                from .attn import _require_bf16w

                _require_bf16w(rec)  # attention weights at the checkpoint's BF16 (as the attention stage)
            self.kernels[role] = load_kernel(ctx.topology, rec["key"], device=dev.index)
            self.c[role] = _consts(rec)
            self.entries[role] = entry
        rope = ctx.attn_shared.rope if getattr(ctx, "attn_shared", None) is not None else None
        self.proxy = _Proxy(ctx, None)
        self.tp8 = None
        if ctx.topology == "tp4":
            # Layer 78's attention for the draft prefill: S2's selector + worker builds over the MTP layer's caches.
            self.ash = AttnShared(self.proxy, mtp, [MTP_LAYER], rope=rope)
            self.proxy.attn_shared = self.ash
            self.ash.attach([[MTP_LAYER]], keys_prefix=KEYS_PREFIX)
            self.attn = AttnStage(self.proxy, MTP_LAYER, block, MTP_LAYER)
            self.proxy.attn[MTP_LAYER] = self.attn
            self.rope, self.pos4, self.freq4 = self.ash.rope, self.ash.pos, self.ash.freq
        else:
            from ..glm53_c1.model import GLM53
            from .attn import MAX_CONTEXT
            from .draft_tp8 import Tp8Attention

            self.rope = rope if rope is not None else GLM53.rope_table(MAX_CONTEXT, device=dev)
            self.pos4 = torch.zeros(1, dtype=torch.int32, device=dev)
            self.freq4 = torch.zeros(ROWS4, ROPE, dtype=torch.float32, device=dev)
            self.tp8 = Tp8Attention(self, mtp, self.rope)
        self.shards = served.SERVED.shards
        # ---- weights (vLLM's MTP tensors, packed by the glm53_c1 builders)
        from ..glm53_c1.pages import EH_SLICE, PADDED_ROWS, eh_columns, pack_eh_shard

        embed = mtp.model.embed_tokens.weight
        if embed.shape[0] == VOCAB:
            self.embedding = embed.data
        else:
            self.embedding = get_tp_group().all_gather(embed.data.contiguous(), dim=0)[:VOCAB].contiguous()
        if tuple(self.embedding.shape) != (VOCAB, HIDDEN):
            raise RuntimeError(f"GLM-5.3 c1v draft: embedding {tuple(self.embedding.shape)}")
        half = self.rank < self.world // 2
        self.gamma = (layer.enorm.weight if half else layer.hnorm.weight).data.float().contiguous()
        eh = layer.eh_proj.weight.data
        if tuple(eh.shape) != (HIDDEN, 2 * HIDDEN):
            raise RuntimeError(f"GLM-5.3 c1v draft: eh_proj {tuple(eh.shape)} is not the replicated [6144, 12288]")
        cols = eh_columns(self.rank)
        self.eh_pages = pack_eh_shard(eh[:, cols].contiguous()).contiguous().view(torch.uint8).reshape(-1)
        if self.eh_pages.numel() != self.c["pre4"]["kWeightBytes"] or EH_SLICE * self.world != 2 * HIDDEN:
            raise RuntimeError("GLM-5.3 c1v draft: eh_proj pages do not match the preprocess build")
        self.moe_inputs = self._moe_weights(block)
        head = layer.shared_head.head.weight.data
        shard = VOCAB // self.world
        if tuple(head.shape) != (shard, HIDDEN):
            raise RuntimeError(f"GLM-5.3 c1v draft: MTP head shard {tuple(head.shape)} is not [{shard}, {HIDDEN}]")
        self.head_w = torch.zeros(PADDED_ROWS, HIDDEN, dtype=torch.bfloat16, device=dev)
        self.head_w[:shard].copy_(head)
        if PADDED_ROWS != self.c["head"]["kPaddedRows"]:
            raise RuntimeError("GLM-5.3 c1v draft: head padding does not match the lm_head build")
        self.head_norm = layer.shared_head.norm.weight.data.to(torch.bfloat16).contiguous()
        # Draft-graph levers (TP8x2): HTDS heads + token table, dglue bookkeeping, the forked index-key stream.
        self.levers = levers_wanted(ctx)
        self.htds = self._init_htds(layer, eh) if "htds" in self.levers else None
        self.side_stream = torch.cuda.Stream(device=dev) if "dkeys" in self.levers else None
        self._join: torch.cuda.Stream | None = None
        # dglue hand-over from the speculator (draft_forward): its draft_tokens and device max_model_len.
        self.spec_draft_tokens: torch.Tensor | None = None
        self.spec_mml: torch.Tensor | None = None
        a = self.c.get("anchored")
        if a is not None:
            # TP4 anchored workers: layer 78's own pack (the push ranks' catch-up pack also carries the served
            # selector rank's absorbed tiles after its own query pages).
            w = self.ash.weights[MTP_LAYER]["worker"]
            qrows = a["kQueryShape"][0]
            self.anch_front = [w["gamma_x"], w["input_weight"], w["gamma_q"], w["query_weight"][:qrows],
                               w["absorb_weight"][: a["kAbsorbShape"][0]], w["gamma_kv"]]
            self.anch_back = [w["kvb_weight"], w["o_weight"]]
        # ---- per-step inputs and scratch
        i32 = dict(dtype=torch.int32, device=dev)
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        f32 = dict(dtype=torch.float32, device=dev)
        self.tok4 = torch.zeros(ROWS4, **i32)
        self.tok1 = torch.zeros(STEPS, 1, **i32)
        self.pos1 = torch.zeros(STEPS, 1, **i32)
        self.sel_row = torch.zeros(1, **i32)
        self.sel_ctx = torch.zeros(1, **i32)
        self.emb4 = torch.zeros(ROWS4, HIDDEN, **bf16)
        self.emb1 = torch.zeros(STEPS, 1, HIDDEN, **bf16)
        self.freq1 = torch.zeros(STEPS, 1, ROPE, **f32)
        self.pos_max = int(self.rope.shape[0]) - ROWS4
        self.inst = {}
        hc, mc, ac = self.c["head"], self.c["moe"], a
        for inst in INSTANCES:
            q = ROWS4 if inst == "catchup" else 1
            st = {
                "pre_epoch": torch.zeros(1, **i32),
                "pre_local": torch.zeros(q, HIDDEN, **bf16),
                "pre_final": torch.zeros(q, HIDDEN, **bf16),
                "moe_epoch": torch.zeros(1, **i32),
                "moe_flags": torch.zeros(mc["kFlagWords"], **i32),
                "moe_res": [torch.zeros(mc["kExperts"], **f32),
                            torch.zeros(mc["kPlanes"], mc["kShard"], **bf16),
                            torch.zeros(mc["kTopK"], **i32),
                            torch.zeros(mc["kTopK"], **f32),
                            torch.zeros(1, HIDDEN, **bf16),
                            torch.zeros(1, HIDDEN, **bf16)],
                "head_done": torch.zeros(hc["kDoneWords"], **i32),
                "head_res": [torch.zeros(1, hc["kVocabShard"], **f32),
                             torch.zeros(1, hc["kGridCtas"], 2, **i32),
                             torch.zeros(1, 4, **i32),
                             torch.zeros(1, 2, **i32),
                             torch.zeros(1, HIDDEN, **bf16),
                             torch.zeros(1, **i32)],
                "token": torch.zeros(1, dtype=torch.int64, device=dev),
            }
            if inst == "catchup":
                st["row"] = torch.zeros(1, HIDDEN, **bf16)
            elif ac is not None:
                st["attn_state"] = [torch.zeros(1, **i32), torch.zeros(ac["kFlagWords"], **i32),
                                    torch.zeros(ac["kHandoffWords"], **i32)]
                st["attn_res"] = [torch.zeros(1, 32, ac["kHeads"], 512, **f32),
                                  torch.zeros(1, 32, ac["kLseStride"], **f32),
                                  torch.zeros(1, HIDDEN, **bf16)]
            self.inst[inst] = st
        self.pending: torch.Tensor | None = None
        # Check mode (dev): counters [steps, htds x / freq / token / row, glue pos / token / row / draft, events],
        # the stock reference token / position of a draft step, the reference prologue's rows and the shadow draft
        # tokens of dglue's post kernels.
        self.check = check_mode()
        self.ck = torch.zeros(16, dtype=torch.int64, device=dev)
        self.ck_tok = torch.zeros(1, **i32)
        self.ck_pos = torch.zeros(1, **i32)
        self.ck_emb = torch.zeros(1, HIDDEN, **bf16)
        self.ck_freq = torch.zeros(1, ROPE, **f32)
        self.ck_draft = torch.zeros(STEPS + 1, dtype=torch.int64, device=dev)
        self.ck_reports = 0
        for name in sorted(self.levers):
            ctx.mark_built(name)
        self.engaged: set[str] = set()
        self._warm_triton()
        torch.cuda.synchronize(dev)
        logger.info("GLM-5.3 c1v draft (S3) built on %s rank %d in %.1f s: draft head = greedy top-1 over the whole "
                    "vocabulary (vLLM's default draft_sample_method; other draft configs run the stock drafter); "
                    "kernels %s", ctx.topology, self.rank, time.monotonic() - t0,
                    {r: k.name[:48] for r, k in self.kernels.items()})

    def _warm_triton(self) -> None:
        """Compile the stage's Triton kernels now (eager): a first call inside the CUDA graph capture would load a
        module while the stream captures."""

        dev = self.ctx.device
        ids = torch.zeros(ROWS4, dtype=torch.int32, device=dev)
        pos = torch.zeros(ROWS4, dtype=torch.int64, device=dev)
        lti = torch.zeros(1, dtype=torch.int64, device=dev)
        scratch = torch.zeros(8, dtype=torch.int32, device=dev)
        _prep_kernel[(1,)](ids, pos, lti, scratch[0:4], scratch[4:5], scratch[5:6], scratch[6:7], ROWS4, VOCAB,
                           self.pos_max, PREFILL=True, BLOCK=ROWS4, num_warps=1)
        _prep_kernel[(1,)](ids, pos, pos, scratch[0:1], scratch[4:5], scratch[4:5], scratch[4:5], 1, VOCAB,
                           self.pos_max, PREFILL=False, BLOCK=1, num_warps=1)
        out = torch.zeros(1, dtype=torch.int64, device=dev)
        _token_kernel[(1,)](scratch[0:1], out, VOCAB, num_warps=1)
        if self.levers & {"dglue"} or check_mode():
            mml = torch.full((1,), 1 << 20, dtype=torch.int32, device=dev)
            pos1 = torch.zeros(STEPS, dtype=torch.int32, device=dev)
            for copy in (False, True):
                _prep_glue_kernel[(1,)](ids, pos, lti, scratch[0:4], scratch[4:5], scratch[5:6], scratch[6:7], pos1,
                                        mml, scratch[7:8], VOCAB, self.pos_max, COPY_POS=copy, BLOCK=ROWS4,
                                        num_warps=1)
            draft = torch.zeros(STEPS + 1, dtype=torch.int64, device=dev)
            for write in (False, True):
                _post_glue_kernel[(1,)](scratch[0:1], draft, 1, scratch[1:2], VOCAB, WRITE_TOK=write, num_warps=1)

    def _moe_weights(self, block) -> list[torch.Tensor]:
        from ..glm53_c1.checkpoint import Bf16ExpertShard
        from ..glm53_c1.experts import materialize_experts
        from ..glm53_c1.ffn_pages import shared_pages
        from .moe import routed_experts_module

        dev = self.ctx.device
        mlp = block.mlp
        experts = routed_experts_module(mlp)
        if experts.w13_weight.dtype != torch.bfloat16:
            raise RuntimeError(f"GLM-5.3 c1v draft: layer 78 experts are {experts.w13_weight.dtype}; the draft MoE "
                               "kernel reads vLLM's Triton BF16 experts (speculative moe_backend 'triton')")
        views = materialize_experts(MTP_LAYER, experts.w13_weight, None, experts.w2_weight, None, None).kernel_inputs()
        gate_up = mlp.shared_experts.gate_up_proj.weight
        rows = gate_up.shape[0] // 2
        up, down = shared_pages(Bf16ExpertShard(gate=gate_up[:rows], up=gate_up[rows:],
                                                down=mlp.shared_experts.down_proj.weight))
        self.expert_maps = views["expert_maps"]
        return [block.post_attention_layernorm.weight.data.to(torch.bfloat16).contiguous(),
                mlp.gate.weight.data.to(torch.bfloat16).contiguous(),
                mlp.gate.e_score_correction_bias.data.float().contiguous(),
                views["routed_up"], views["routed_down"], up.to(dev), down.to(dev)]

    # ------------------------------------------------------------------------------------------
    def _launch(self, role: str, call) -> None:
        kernel = self.kernels[role]
        launch = kernel.prepare(self.entries[role], call)
        self.ctx.keepalive.append(launch)
        self.ctx.count("draft")
        launch_on_stream(kernel, launch, torch.cuda.current_stream().cuda_stream, pdl=pdl_enabled())

    def _preprocess(self, inst: str, rows: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        from ..ops.glm53_c1 import Call

        st = self.inst[inst]
        arena = self.ctx.mailboxes.arena()
        call = Call(tensors=[rows, self.gamma, self.eh_pages, pos, st["pre_epoch"], st["pre_local"], st["pre_final"]],
                    scalars=[arena, f"draft.{inst}.pre"])
        self._launch("pre4" if inst == "catchup" else "pre1", call)
        return st["pre_final"]

    def _moe(self, inst: str, x: torch.Tensor) -> torch.Tensor:
        from ..ops.glm53_c1 import Call

        st = self.inst[inst]
        call = Call(tensors=[x, *self.moe_inputs, st["moe_epoch"], st["moe_flags"], self.expert_maps, *st["moe_res"]],
                    scalars=[self.ctx.mailboxes.arena(), f"draft.{inst}.moe"])
        self._launch("moe", call)
        return st["moe_res"][-1]

    def _head(self, inst: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Final norm + head + top-1 of one row; returns (the normalized row = the recycled hidden, the int32 token)."""

        from ..ops.glm53_c1 import Call

        st = self.inst[inst]
        call = Call(tensors=[x, self.head_norm, self.head_w, st["head_done"], *st["head_res"]],
                    scalars=[self.ctx.mailboxes.arena(), f"draft.{inst}.head"])
        self._launch("head", call)
        return st["head_res"][4], st["head_res"][5]

    # ---- draft-graph levers ------------------------------------------------------------------
    def lever_on(self, name: str) -> bool:
        """``name`` (htds / dglue / dkeys) is built here and on in the capture being recorded (its A/B arm)."""
        return name in self.levers and self.ctx.stage_on(name)

    def owns_bookkeeping(self) -> bool:
        """dglue without check mode: the stage writes the draft tokens and the steps' inputs; the speculator skips its
        stock bookkeeping for the forwards this stage records."""
        return self.lever_on("dglue") and not self.check

    def _init_htds(self, layer, eh: torch.Tensor) -> dict:
        """HTDS (TP8x2): the two head builds, the FP32 token table (every rank builds the same one from the replicated
        eh_proj and the all-gathered embedding), this rank's hidden-half pages (rows 3072 (r % 2) .. of the preprocess
        pack of rank 4 + r // 2), hnorm, the duty scratch and per-head state / results."""

        import time

        from ..glm53_c1.htds import build_token_table
        from ..glm53_c1.pages import eh_columns, pack_eh_shard
        from ..ops.glm53_c1 import load_kernel

        t0 = time.monotonic()
        dev = self.ctx.device
        for role, entry in (("head_sel", HTDS_SEL), ("head_prop", HTDS_PROP)):
            rec = _find(self.ctx.topology, "lm_head", entry, 1)
            self.kernels[role] = load_kernel(self.ctx.topology, rec["key"], device=dev.index)
            self.c[role] = _consts(rec)
            self.entries[role] = entry
        pages = [pack_eh_shard(eh[:, eh_columns(sl)].contiguous()).contiguous().view(torch.uint8).reshape(-1)
                 for sl in range(4)]
        table = build_token_table(self.embedding, layer.enorm.weight.data.float().contiguous(), None, None,
                                  eh_pages=pages)
        del pages
        own = pack_eh_shard(eh[:, eh_columns(4 + self.rank // 2)].contiguous()).contiguous().view(torch.uint8)
        own = own.reshape(128, -1)[64 * (self.rank % 2): 64 * (self.rank % 2) + 64].contiguous().reshape(-1)
        hc = self.c["head"]
        i32 = dict(dtype=torch.int32, device=dev)
        h = {
            "table": table, "pages": own, "gamma": layer.hnorm.weight.data.float().contiguous(),
            "pos": torch.zeros(1, **i32), "tokens": torch.zeros(4, **i32), "p0": torch.zeros(1, **i32),
            "p1": torch.zeros(1, **i32), "xin": torch.zeros(STEPS, 1, HIDDEN, dtype=torch.bfloat16, device=dev),
            "done": {}, "res": {},
        }
        for inst in ("catchup", "p0"):
            h["done"][inst] = torch.zeros(hc["kDoneWords"], **i32)
            h["res"][inst] = [torch.zeros(1, hc["kVocabShard"], dtype=torch.float32, device=dev),
                              torch.zeros(1, hc["kGridCtas"], 2, **i32), torch.zeros(1, 4, **i32),
                              torch.zeros(1, 2, **i32), torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device=dev),
                              torch.zeros(1, **i32)]
        torch.cuda.synchronize(dev)
        logger.info("GLM-5.3 c1v draft (S3) HTDS on %s rank %d: token table %.2f GB built in %.1f s; heads %s / %s",
                    self.ctx.topology, self.rank, table.numel() * 4 / 2**30, time.monotonic() - t0,
                    self.kernels["head_sel"].name[:48], self.kernels["head_prop"].name[:48])
        return h

    def _head_htds(self, inst: str, x: torch.Tensor, duty: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The HTDS head of instance ``inst`` (duty 1 = the catch-up head, duty 2 = the step-1 head): top-1 as the
        plain head, plus the next step's input row (``xin``) and RoPE row (``freq1``); returns (row, token). Check mode
        also runs the plain head on ``x`` (its own state and slice) and compares token and row."""

        from ..ops.glm53_c1 import Call

        h = self.htds
        res = h["res"][inst]
        head = [x, self.head_norm, self.head_w, h["done"][inst], h["table"], h["pages"], h["gamma"]]
        if duty == 1:
            tensors = [*head, self.sel_row, self.tok4, h["pos"], h["tokens"], self.rope,
                       *res, h["xin"][0], self.freq1[0], h["p0"], h["p1"]]
            role, name = "head_sel", "draft.catchup.htds"
        else:
            tensors = [*head, h["p1"], h["tokens"], self.rope, *res, h["xin"][1], self.freq1[1]]
            role, name = "head_prop", "draft.p0.htds"
        self._launch(role, Call(tensors=tensors, scalars=[self.ctx.mailboxes.arena(), name]))
        if self.check:
            row, tok = self._head(inst, x)
            self._cmp(res[5], tok, CK_HTOK)
            self._cmp(res[4].view(torch.int16), row.view(torch.int16), CK_HROW)
        return res[4], res[5]

    def _emit(self, col: int, inst: str, tok32: torch.Tensor) -> None:
        """After head ``col`` (0 = catch-up, 1 / 2 = draft steps): the draft token. Stock: ``_token_kernel`` into the
        instance's int64 token, which ``sample_draft`` takes. dglue: straight into draft_tokens[0, col] (check mode:
        a shadow, compared after the speculator's own write), plus the next plain step's token."""

        st = self.inst[inst]
        glue = self.lever_on("dglue")
        if not glue or self.check:
            _token_kernel[(1,)](tok32, st["token"], VOCAB, num_warps=1)
            self.pending = st["token"]
        if glue:
            if self.check:
                draft = self.ck_draft
            else:
                if self.spec_draft_tokens is None:
                    raise RuntimeError("GLM-5.3 c1v draft (dglue): the speculator did not hand over draft_tokens")
                draft = self.spec_draft_tokens
                self.pending = None
            write_tok = col < STEPS and not self.lever_on("htds")
            nxt = self.tok1[col] if col < STEPS else self.tok1[0]
            _post_glue_kernel[(1,)](tok32, draft, col, nxt, VOCAB, WRITE_TOK=write_tok, num_warps=1)

    def _cmp(self, a: torch.Tensor, b: torch.Tensor, slot: int, count_step: bool = False) -> None:
        """Check mode: add the number of differing words of ``a`` and ``b`` to the counters (inside the graphs)."""

        d = (a.reshape(-1) != b.reshape(-1)).sum()
        self.ck[slot] += d
        self.ck[CK_EVENTS] += (d != 0).to(torch.int64)
        if count_step:
            self.ck[CK_STEPS] += 1

    def step_done(self, col: int) -> None:
        """Check mode with dglue (the speculator, after its own write of draft_tokens[:, col] inside the same graph):
        the stage's shadow draft token against it."""

        if self.check and self.lever_on("dglue") and self.spec_draft_tokens is not None:
            self._cmp(self.ck_draft[col:col + 1], self.spec_draft_tokens[0, col:col + 1], CK_GDRAFT)

    def report(self) -> None:
        """Check mode: log the counters every 256 proposes (eager; a device read)."""

        if not self.check:
            return
        self.ck_reports += 1
        if self.ck_reports <= 2 or self.ck_reports % 256 == 0:
            vals = self.ck.tolist()
            logger.info("GLM-5.3 c1v draft CHECK rank %d after %d proposes: %s", self.rank, self.ck_reports,
                        " ".join(f"{n} {int(v)}" for n, v in zip(CK_NAMES, vals)))

    def digest(self, prefill_desc) -> None:
        """Dev (``VLLM_GLM53_C1V_DRAFT_DIGEST=<file>``, rank 0, eager after each draft prefill): append the propose's
        draft-prefill rows / mode, A/B arm, first row's position, accepted row, its draft token 0 and the previous
        propose's draft tokens 1-2 (same-server bitwise comparisons of whole requests across arms)."""

        path = os.environ.get("VLLM_GLM53_C1V_DRAFT_DIGEST", "")
        if not path or self.rank != 0 or self.spec_draft_tokens is None:
            return
        d = self.spec_draft_tokens[0, :STEPS + 1].tolist()
        arm = 1 if self.ctx._ab is not None and self.ctx._ab.current_arm() == 1 else 0
        mode = getattr(getattr(prefill_desc, "cg_mode", None), "value", -1)
        line = (f"{int(getattr(prefill_desc, 'num_tokens', 0))} {mode} {arm} {int(self.pos4.item())} "
                f"{int(self.sel_row.item())} {d[0]} {d[1]} {d[2]}\n")
        with open(path, "a") as f:
            f.write(line)

    def join_side(self) -> None:
        """dkeys: the main stream waits for the forked index-key completion (end of the draft prefill)."""

        if self._join is not None:
            torch.cuda.current_stream().wait_stream(self._join)
            self._join = None

    def prefill_row(self) -> torch.Tensor:
        """The catch-up head's normalized row (the hidden the stock epilogue would copy; dglue's eager flush)."""

        return self.htds["res"]["catchup"][4] if self.lever_on("htds") else self.inst["catchup"]["head_res"][4]

    # ------------------------------------------------------------------------------------------
    def prefill(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                last_token_indices: torch.Tensor) -> torch.Tensor:
        """The draft prefill over the four verify rows; returns the normalized hidden of the accepted row."""

        from ..ops.glm53_c1 import Call

        htds = self.lever_on("htds")
        if self.lever_on("dglue"):
            # The four rows' inputs and both draft steps' positions (the stock chain's values) in one launch.
            if self.spec_mml is None:
                raise RuntimeError("GLM-5.3 c1v draft (dglue): the speculator did not hand over max_model_len")
            hp = self.htds["pos"] if htds else self.pos4
            _prep_glue_kernel[(1,)](input_ids, positions, last_token_indices, self.tok4, self.pos4, self.sel_row,
                                    self.sel_ctx, self.pos1, self.spec_mml, hp, VOCAB, self.pos_max,
                                    COPY_POS=htds, BLOCK=ROWS4, num_warps=1)
        else:
            _prep_kernel[(1,)](input_ids, positions, last_token_indices, self.tok4, self.pos4, self.sel_row,
                               self.sel_ctx, ROWS4, VOCAB, self.pos_max, PREFILL=True, BLOCK=ROWS4, num_warps=1)
            if htds:
                self.htds["pos"].copy_(self.pos4)  # the select duty turns it into step 1's position p + a + 1
        # Embedding rows of the shifted tokens and RoPE rows of the four positions (TP4: S2's freq / pos buffers).
        self._launch("prologue4", Call(tensors=[self.tok4, self.pos4, self.embedding, self.rope, self.emb4,
                                                self.freq4]))
        half = self.rank < self.world // 2
        x = self._preprocess("catchup", self.emb4 if half else hidden[:ROWS4].contiguous(), self.pos4)
        if self.tp8 is None:
            h = self.attn.run(x)
            self.ash.finish({MTP_LAYER: self.attn})
        else:
            h = self.tp8.catchup(x, self.freq4, self.pos4, self.sel_row, side=self.lever_on("dkeys"))
        st = self.inst["catchup"]
        torch.index_select(h, 0, last_token_indices[:1], out=st["row"])
        y = self._moe("catchup", st["row"])
        out, tok = self._head_htds("catchup", y, 1) if htds else self._head("catchup", y)
        self._emit(0, "catchup", tok)
        self.join_side()
        return out

    def step(self, s: int, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Draft step ``s`` (1 or 2) over one row; returns the normalized hidden."""

        from ..ops.glm53_c1 import Call

        inst = f"p{s - 1}"
        st = self.inst[inst]
        tok, pos = self.tok1[s - 1], self.pos1[s - 1]
        htds, glue = self.lever_on("htds"), self.lever_on("dglue")
        prev = "catchup" if s == 1 else "p0"
        if glue:
            # dglue: the token and position were written by the previous head / the catch-up prep; the hidden row is
            # the previous head's normalized row (stock copies the same bytes into hidden_states).
            row = self.htds["res"][prev][4] if htds else self.inst[prev]["head_res"][4]
            ref_tok, ref_pos = self.ck_tok, self.ck_pos
            if self.check:
                # The stock chain's token / position / hidden of this step (the speculator still runs it).
                _prep_kernel[(1,)](input_ids, positions, positions, ref_tok, ref_pos, ref_pos, ref_pos, 1, VOCAB,
                                   self.pos_max, PREFILL=False, BLOCK=1, num_warps=1)
                self._cmp(pos, ref_pos, CK_GPOS, count_step=True)
                if not htds:
                    self._cmp(tok, ref_tok, CK_GTOK)
                    self._cmp(row.view(torch.int16), hidden[:1].view(torch.int16), CK_GROW)
            hid = row
        else:
            _prep_kernel[(1,)](input_ids, positions, positions, tok, pos, pos, pos, 1, VOCAB, self.pos_max,
                               PREFILL=False, BLOCK=1, num_warps=1)
            ref_tok, ref_pos = tok, pos
            hid = hidden[:1]
        emb, freq = self.emb1[s - 1], self.freq1[s - 1]
        half = self.rank < self.world // 2
        if htds:
            # HTDS: the previous head wrote this step's input row and RoPE row (bit for bit prologue + preprocess).
            x = self.htds["xin"][s - 1]
            if self.check:
                if not glue:
                    self.ck[CK_STEPS] += 1
                self._launch("prologue1", Call(tensors=[ref_tok, ref_pos, self.embedding, self.rope, self.ck_emb,
                                                        self.ck_freq]))
                ref = self._preprocess(inst, self.ck_emb if half else hidden[:1].contiguous(), ref_pos)
                self._cmp(x.view(torch.int16), ref.view(torch.int16), CK_HX)
                self._cmp(freq.view(torch.int32), self.ck_freq.view(torch.int32), CK_HF)
        else:
            self._launch("prologue1", Call(tensors=[tok, pos, self.embedding, self.rope, emb, freq]))
            x = self._preprocess(inst, emb if half else hid.contiguous(), pos)
        if self.tp8 is not None:
            y = self._moe(inst, self.tp8.proposal(s - 1, x, freq, pos, self.sel_row, self.sel_ctx))
            out, t = self._head_htds(inst, y, 2) if htds and s == 1 else self._head(inst, y)
            self._emit(s, inst, t)
            return out
        attn = self.layer.mtp_block.self_attn
        from .attn import KV_BLOCK, KV_ROW_BYTES, _pool

        table = block_table(attn)
        kv = _pool(attn.kv_cache, KV_BLOCK * KV_ROW_BYTES, "MLA")
        call = Call(
            tensors=[x, *self.anch_front, freq, pos, kv, kv, *self.anch_back, *st["attn_state"], self.sel_row,
                     self.sel_ctx, table, *st["attn_res"]],
            scalars=[self.ctx.mailboxes.arena(), f"draft.{inst}.attn", f"attn.{MTP_LAYER}.sel"],
        )
        self._launch("anchored", call)
        y = self._moe(inst, st["attn_res"][-1])
        out, t = self._head(inst, y)
        self._emit(s, inst, t)
        return out

    def end_capture(self, kind: str) -> None:
        """After an S3 forward inside a FULL draft capture: it must have recorded launches (STRICT raises if not);
        one log line per kind (prefill / step1 / step2)."""

        from . import strict

        n = self.ctx.capture_launches.pop("draft", 0)
        if n == 0 and strict():
            raise RuntimeError(f"GLM-5.3 c1v STRICT: the FULL draft {kind} capture recorded no draft launches on "
                               f"{self.ctx.topology} rank {self.rank}")
        if kind not in self.engaged:
            self.engaged.add(kind)
            logger.info("GLM-5.3 c1v: engaged stages ['draft'] in the FULL draft graphs (%s, %d launches) on %s "
                        "rank %d", kind, n, self.ctx.topology, self.rank)

    def take(self) -> torch.Tensor | None:
        """The draft token of the forward just recorded (``sample_draft``), once."""

        out, self.pending = self.pending, None
        return out


def enabled_in(stages: frozenset[str]) -> bool:
    return "draft" in stages

