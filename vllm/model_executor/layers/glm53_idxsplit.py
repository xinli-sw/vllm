# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 MID decode (dattn4): the DSA indexer's decode scoring split over the
attention tensor-parallel group by rows.

Under DP x TP attention every TP rank of a group runs the whole decode indexer
(DeepGEMM paged MQA logits over each row's keys, then the top-2048) on the same
rows; the indexer projections and the index-K cache are replicated. With the
split each TP rank scores a key-balanced subset of the step's decode requests
(whole requests: all their MTP rows), with the same kernels on full rows, so a
row's logits are bit-identical to the unsplit ones and its top-k is the one the
same selection kernel makes. The ranks all-gather the selected indices over the
TP group (the custom all-gather, MNNVL Lamport where available) and scatter
them back to row order, so every rank holds the same [rows, top-k] result.

`VLLM_GLM53_IDXSPLIT`:
  auto (default) split where it applies (below): the MID shapes (DP x TP4
                 attention groups); every other deployment keeps the stock path
  on             the same as auto
  off            stock (every TP rank scores every row)
  ab             lock-step A/B (`vllm/v1/worker/gpu/lockstep_ab.py`): arm 0
                 stock, arm 1 split; target FULL graphs are captured per arm
`VLLM_GLM53_IDXSPLIT_MIN_ROWS` (default 35 = 5 requests at K6 since v3.4; was 42):
  smallest decode row count split. Measured: 4-GPU microbench crossover between
  28 and 35 rows (35: -8 us/call); in-server MID DP8xTP4 K6 L6 (42 rows) -0.26 ms
  p50 / -0.16 mean, L8 (56) -0.37 / -0.39 (131K) and -0.95 / -0.94 (64K-393K
  mix); L5 (35 rows, mstep k3 on v3.3 bytes) -0.30 (131K) / -0.50 (mix) with the
  gvr2 local top-k, -0.09 / -0.16 with the cooperative one (k3b).
`VLLM_GLM53_IDXSPLIT_TOPK` (default `gvrfix` since v3.6; `stock` in v3.3-v3.5, `rows`
  before): the local rows' top-k backend. Kill switch: `stock`.
  `gvrfix` = the row gate with gvr2's SPLIT-form retry ladder (glm53_gvrfix:
  the gvr2 local speed without its slow mode) where the gate picks gvr2 (from 14
  local rows at TP > 1), else the configured backend. In-server lock-step MID
  DP8xTP4 K6 vs cooperative (v3.3 bytes + gvrfix): L5 / L7 / L12 -0.23 /
  -0.23 / -0.26 ms (131K), -0.66 / -0.64 / -0.60 (64K-393K mix), arm p90-p50
  0.024-0.033 (no slow-mode tail). Exact: the same top-2048 sets as cooperative
  on every tie-free row, CUDA graph = eager; ties as gvr2;
  `rows` = what the dattn row gate picks for the local row count (stock gvr2 from 14
  rows at TP > 1: its slow mode, dattn3); `stock` = the configured backend
  (cooperative at these sizes);
  `unsplit` = gvr2 with the local batch padded to 33 rows (zero-length pads), so
  gvr2 runs its one-CTA-per-row form instead of the split form it picks at <= 32
  rows (no retry ladder at k = 2048: a data-dependent slow mode, dattn3).

Applies to the target model's indexer layers at attention TP > 1 on the SM100
varlen decode path, without DCP/PCP; the MTP layer's indexer keeps the stock
path. The plan (which rank scores which request) is built once per step by the
indexer metadata builder from CPU upper bounds of the context lengths and is
identical on every rank of the group (it depends only on the scheduler output).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_FEATURE = "idxsplit"
_registered = False
_forced = False
# Indexer k-cache prefixes allowed to split (target layers; not the MTP layer).
_eligible_prefixes: set[str] = set()
_any_layer_registered = False
_SLOT_BITS = 16


def mode() -> str:
    m = os.environ.get("VLLM_GLM53_IDXSPLIT", "auto").strip().lower()
    return "on" if m in ("", "auto", "1") else m


def enabled() -> bool:
    return mode() in ("on", "ab")


def min_rows() -> int:
    try:
        return int(os.environ.get("VLLM_GLM53_IDXSPLIT_MIN_ROWS", "35"))
    except ValueError:
        return 35


_GVR2_UNSPLIT_ROWS = 33


_TOPK_FEATURE = "idxtopk"
_topk_ab_registered = False


def _topk_raw() -> str:
    return os.environ.get("VLLM_GLM53_IDXSPLIT_TOPK", "gvrfix").strip().lower()


def _topk_ab_arms() -> tuple[str, str] | None:
    """mstep: `ab:<arm0>:<arm1>` (arms rows | stock | unsplit) = a lock-step A/B of the local top-k backend."""
    raw = _topk_raw()
    if not raw.startswith("ab:"):
        return None
    parts = raw.split(":")
    if len(parts) != 3 or any(p not in ("rows", "stock", "unsplit", "gvrfix") for p in parts[1:]):
        raise ValueError(
            f"VLLM_GLM53_IDXSPLIT_TOPK={raw!r}: expected ab:<arm0>:<arm1> with rows|stock|unsplit|gvrfix"
        )
    return parts[1], parts[2]


def _topk_choice() -> str:
    arms = _topk_ab_arms()
    if arms is None:
        return _topk_raw()
    if not _topk_ab_registered:
        return arms[1]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return arms[1] if ab is None or ab.current_arm() == 1 else arms[0]


def local_topk_backend(gated: str, configured: str) -> str:
    """The local rows' top-k backend: `gated` (the dattn row gate's choice for
    the local row count), `configured` with VLLM_GLM53_IDXSPLIT_TOPK=stock, or
    gvr2 with =unsplit."""
    choice = _topk_choice()
    if choice == "gvrfix":
        backend = "gvr2_ladder" if gated != configured else configured
    else:
        backend = configured if choice == "stock" else "flashinfer_gvr2" if choice == "unsplit" else gated
    logger.info_once("GLM-5.3 idxsplit local top-k: %s (VLLM_GLM53_IDXSPLIT_TOPK=%s)", backend, choice)
    return backend


def local_compute_rows(rmax: int, topk_backend: str) -> int:
    """Rows the local logits and top-k run on: rmax, or 33 (zero-length pads)
    for gvr2's one-CTA-per-row form with VLLM_GLM53_IDXSPLIT_TOPK=unsplit."""
    if topk_backend == "flashinfer_gvr2" and _topk_choice() == "unsplit":
        return max(rmax, _GVR2_UNSPLIT_ROWS)
    return rmax


def register_indexer(k_cache_prefix: str, eligible: bool) -> None:
    """Record whether an indexer layer may split (called at model construction)."""
    global _any_layer_registered
    _any_layer_registered = True
    if eligible:
        _eligible_prefixes.add(k_cache_prefix)


def layer_eligible(k_cache_prefix: str) -> bool:
    return k_cache_prefix in _eligible_prefixes


def any_eligible(layer_names) -> bool:
    return any(name in _eligible_prefixes for name in layer_names)


def register_ab() -> None:
    """Register the lock-step A/B feature (model construction, before capture)."""
    global _registered, _topk_ab_registered
    if not _topk_ab_registered and _topk_ab_arms() is not None:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        ab = get_lockstep_ab()
        if ab is None:
            logger.warning("VLLM_GLM53_IDXSPLIT_TOPK=ab:...: no lock-step A/B instance; running arm 1")
        else:
            ab.register(_TOPK_FEATURE, target_graphs=True)
            _topk_ab_registered = True
            logger.info("GLM-5.3 idxsplit local top-k: in-server lock-step A/B registered, arms %s (feature %s)",
                        _topk_ab_arms(), _TOPK_FEATURE)
    if _registered or mode() != "ab":
        return
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is None:
        logger.warning("VLLM_GLM53_IDXSPLIT=ab: no lock-step A/B instance; running arm 1")
        return
    ab.register(_FEATURE, target_graphs=True)
    _registered = True
    logger.info("GLM-5.3 idxsplit: in-server lock-step A/B registered (feature %s)", _FEATURE)


@contextlib.contextmanager
def forced_active() -> Iterator[None]:
    global _forced
    saved, _forced = _forced, True
    try:
        yield
    finally:
        _forced = saved


def active() -> bool:
    """Whether the current forward runs the split (when a plan is present)."""
    m = mode()
    if m == "on" or (_forced and m == "ab"):
        return True
    if m != "ab":
        return False
    if not _registered:
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def rows_per_rank(num_rows: int, rows_per_req: int, world: int) -> int:
    """Local row slots of a step with `num_rows` decode rows: each rank scores at
    most ceil(requests / world) requests of at most `rows_per_req` rows. A pure
    function of the row count, so a CUDA graph captured at a size fits every
    batch replayed in it (fewer requests never need more slots)."""
    reqs = -(-num_rows // rows_per_req)
    return -(-reqs // world) * rows_per_req


@dataclass
class SplitPlan:
    """One step's split (persistent buffers; slices are taken in the forward)."""

    rows: torch.Tensor  # [cap] int32: source decode row of each local slot (-1 = pad)
    seq_lens: torch.Tensor  # [cap, 1] int32: local rows' context lengths (0 = pad)
    block_table: torch.Tensor  # [cap, W] int32: local rows' (expanded) block tables
    indices: torch.Tensor  # [cap] int32: request id of each local row (DeepGEMM varlen)
    schedule: torch.Tensor  # DeepGEMM paged-logits schedule of the local rows
    inv: torch.Tensor  # [max_tokens] int32: (owner << 16) | slot of each decode row
    num_rows: torch.Tensor  # [1] int32: decode rows of the step (rows past it get -1)
    world: int
    rank: int
    rows_per_req: int


def assign_rows(
    row_counts: np.ndarray, weights: np.ndarray, world: int, rmax: int
) -> np.ndarray:
    """Owner rank of each decode row. Requests go whole, heaviest first, to the
    least-loaded rank with room for their rows (ties: lower rank); if a request
    finds no room, rows are dealt in contiguous chunks of `rmax` instead (always
    fits: rows <= world * rmax). Deterministic in its inputs."""
    n_rows = int(row_counts.sum())
    starts = np.concatenate(([0], np.cumsum(row_counts)[:-1]))
    owner = np.empty(n_rows, dtype=np.int64)
    loads = [0] * world
    used = [0] * world
    for i in np.argsort(-weights, kind="stable"):
        n = int(row_counts[i])
        if n == 0:
            continue
        best = -1
        for w in range(world):
            if used[w] + n <= rmax and (best < 0 or loads[w] < loads[best]):
                best = w
        if best < 0:
            return np.arange(n_rows, dtype=np.int64) // rmax
        owner[starts[i] : starts[i] + n] = best
        loads[best] += int(weights[i])
        used[best] += n
    return owner


class SplitPlanner:
    """Owned by the indexer metadata builder: persistent plan buffers and the
    per-step plan build (CPU assignment, one H2D copy, two small kernels)."""

    def __init__(
        self,
        device: torch.device,
        max_tokens: int,
        block_table_width: int,
        rows_per_req: int,
        num_sms: int,
        block_size: int,
        world: int,
        rank: int,
    ) -> None:
        self.device = device
        self.world = world
        self.rank = rank
        self.rows_per_req = rows_per_req
        self.num_sms = num_sms
        self.block_size = block_size
        self.max_tokens = max_tokens
        cap = self.cap = max(
            rows_per_rank(max_tokens, rows_per_req, world), _GVR2_UNSPLIT_ROWS
        )
        # [indices (cap) | rows (cap) | num_rows (1) | inv (max_tokens)], one H2D.
        # indices first: DeepGEMM requires its varlen indices 8-byte aligned.
        self._packed = torch.full(
            (2 * cap + 1 + max_tokens,), -1, dtype=torch.int32, device=device
        )
        self.indices = self._packed[:cap]
        self.rows = self._packed[cap : 2 * cap]
        self.num_rows = self._packed[2 * cap : 2 * cap + 1]
        self.inv = self._packed[2 * cap + 1 :]
        self.seq_lens = torch.zeros((cap, 1), dtype=torch.int32, device=device)
        self.block_table = torch.zeros(
            (cap, block_table_width), dtype=torch.int32, device=device
        )
        self.schedule: torch.Tensor | None = None
        logger.info_once(
            "GLM-5.3 idxsplit: decode indexer split by rows over TP %d (rank %d), up "
            "to %d local rows; split from %d decode rows",
            world,
            rank,
            cap,
            min_rows(),
        )

    def build(
        self,
        query_start_loc_cpu: torch.Tensor,
        num_decodes: int,
        num_decode_tokens: int,
        seq_lens_cpu_upper_bound: torch.Tensor | None,
        decode_seq_lens: torch.Tensor,
        decode_block_table: torch.Tensor,
        max_seq_len: int,
    ) -> SplitPlan | None:
        """The plan of a decode batch of `num_decode_tokens` rows (padded to the
        CUDA-graph size when it runs in one). Rows past the real tokens get -1."""
        from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata
        from vllm.utils.torch_utils import async_tensor_h2d

        if num_decode_tokens > self.max_tokens:
            return None
        qsl = query_start_loc_cpu[: num_decodes + 1].numpy().astype(np.int64)
        row_counts = np.diff(qsl)
        n_real = int(qsl[-1]) if qsl.size else 0
        rmax = rows_per_rank(num_decode_tokens, self.rows_per_req, self.world)
        if seq_lens_cpu_upper_bound is not None:
            ctx = seq_lens_cpu_upper_bound[:num_decodes].numpy().astype(np.int64)
        else:
            ctx = np.full(num_decodes, max(max_seq_len, 1), dtype=np.int64)
        weights = np.maximum(ctx, 1) * row_counts
        owner = assign_rows(row_counts, weights, self.world, rmax)

        # Local slots: each rank's rows in batch order; a request's rows keep one
        # local id (DeepGEMM groups them). inv[row] = (owner << 16) | slot.
        cap = self.cap
        host = np.full(2 * cap + 1 + n_real, -1, dtype=np.int32)
        # pad slots: zero length, unique ids past the step's requests (as vLLM's
        # varlen decode metadata pads its graph rows)
        host[:cap] = np.arange(num_decodes, num_decodes + cap, dtype=np.int32)
        if n_real:
            req_of_row = np.repeat(np.arange(num_decodes, dtype=np.int64), row_counts)
            order = np.argsort(owner, kind="stable")  # rows by owner, batch order
            counts = np.bincount(owner, minlength=self.world)
            starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
            slot = np.empty(n_real, dtype=np.int64)
            slot[order] = np.arange(n_real) - np.repeat(starts, counts)
            host[2 * cap + 1 :] = (owner << _SLOT_BITS) | slot
            local = order[starts[self.rank] : starts[self.rank] + counts[self.rank]]
            host[: local.size] = req_of_row[local]
            host[cap : cap + local.size] = local
            assert int(counts.max()) <= rmax <= cap
        host[2 * cap] = n_real
        async_tensor_h2d(host, out=self._packed[: host.size])

        # Local rows' context lengths and block-table prefixes (only the columns
        # rows of this step can read).
        cols = min(
            decode_block_table.shape[1], -(-max(max_seq_len, 1) // self.block_size)
        )
        _build_local_rows[(cap,)](
            self.rows,
            decode_seq_lens,
            decode_block_table,
            self.seq_lens,
            self.block_table,
            decode_block_table.stride(0),
            self.block_table.stride(0),
            cols,
            BLOCK=1024,
        )
        # The schedule covers the graph's rmax local rows (pads have no keys).
        sched = get_paged_mqa_logits_metadata(
            self.seq_lens[:rmax],
            self.block_size,
            self.num_sms,
            indices=self.indices[:rmax],
        )
        if self.schedule is None or self.schedule.shape != sched.shape:
            self.schedule = torch.empty_like(sched)
        self.schedule.copy_(sched)
        return SplitPlan(
            rows=self.rows,
            seq_lens=self.seq_lens,
            block_table=self.block_table,
            indices=self.indices,
            schedule=self.schedule,
            inv=self.inv,
            num_rows=self.num_rows,
            world=self.world,
            rank=self.rank,
            rows_per_req=self.rows_per_req,
        )


@triton.jit
def _build_local_rows(
    rows_ptr,
    src_seq_ptr,
    src_bt_ptr,
    dst_seq_ptr,
    dst_bt_ptr,
    src_bt_stride,
    dst_bt_stride,
    cols,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0)
    row = tl.load(rows_ptr + s)
    valid = row >= 0
    seq = tl.load(src_seq_ptr + row, mask=valid, other=0)
    tl.store(dst_seq_ptr + s, tl.where(valid, seq, 0))
    if valid:
        for c0 in range(0, cols, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            m = c < cols
            v = tl.load(src_bt_ptr + row.to(tl.int64) * src_bt_stride + c, mask=m, other=0)
            tl.store(dst_bt_ptr + s.to(tl.int64) * dst_bt_stride + c, v, mask=m)


@triton.jit
def _gather_rows_kernel(
    rows_ptr,
    a_src,
    a_dst,
    a_words,
    a_sstride,
    a_dstride,
    b_src,
    b_dst,
    b_words,
    b_sstride,
    b_dstride,
    c_src,
    c_dst,
    c_words,
    c_sstride,
    c_dstride,
    BLOCK: tl.constexpr,
    HAS_C: tl.constexpr,
):
    """dst[s] = src[rows[s]] for up to three row-major int32-word tensors (grid
    (slots, 3)); pad slots (row -1) take row 0."""
    s = tl.program_id(0)
    which = tl.program_id(1)
    row = tl.load(rows_ptr + s)
    row = tl.where(row >= 0, row, 0).to(tl.int64)
    s64 = s.to(tl.int64)
    if which == 0:
        for c0 in range(0, a_words, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            m = c < a_words
            v = tl.load(a_src + row * a_sstride + c, mask=m, other=0)
            tl.store(a_dst + s64 * a_dstride + c, v, mask=m)
    elif which == 1:
        for c0 in range(0, b_words, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            m = c < b_words
            v = tl.load(b_src + row * b_sstride + c, mask=m, other=0)
            tl.store(b_dst + s64 * b_dstride + c, v, mask=m)
    elif HAS_C:
        for c0 in range(0, c_words, BLOCK):
            c = c0 + tl.arange(0, BLOCK)
            m = c < c_words
            v = tl.load(c_src + row * c_sstride + c, mask=m, other=0)
            tl.store(c_dst + s64 * c_dstride + c, v, mask=m)


@triton.jit
def _scatter_rows_kernel(
    gathered_ptr,
    out_ptr,
    inv_ptr,
    num_rows_ptr,
    rmax,
    words,
    out_stride,
    BLOCK: tl.constexpr,
    SLOT_BITS: tl.constexpr,
):
    r = tl.program_id(0)
    n = tl.load(num_rows_ptr)
    code = tl.load(inv_ptr + r, mask=r < n, other=-1)
    valid = (r < n) & (code >= 0)
    src = (code >> SLOT_BITS) * rmax + (code & ((1 << SLOT_BITS) - 1))
    src = tl.where(valid, src, 0)
    for c0 in range(0, words, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        m = c < words
        v = tl.load(gathered_ptr + src.to(tl.int64) * words + c, mask=m & valid, other=-1)
        tl.store(out_ptr + r.to(tl.int64) * out_stride + c, v, mask=m)


def _as_words(x: torch.Tensor) -> torch.Tensor:
    """A row-major [rows, ...] tensor as [rows, words] int32 (rows must be 4-byte
    multiples)."""
    flat = x.reshape(x.shape[0], -1)
    return flat.view(torch.int32) if flat.dtype != torch.int32 else flat


def gather_rows(
    rows: torch.Tensor, rmax: int, *srcs: torch.Tensor | None
) -> list[torch.Tensor | None]:
    """dst[s] = src[rows[s]] for s < rmax, for up to three tensors in one launch
    (None passes through); pad slots take row 0."""
    dsts: list[torch.Tensor | None] = [
        None
        if src is None
        else torch.empty((rmax,) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
        for src in srcs
    ]
    live = [(src, dst) for src, dst in zip(srcs, dsts) if src is not None]
    if rmax == 0 or not live:
        return dsts
    args = []
    for src, dst in live:
        s_w = _as_words(src.contiguous())
        d_w = _as_words(dst)
        args += [s_w, d_w, s_w.shape[1], s_w.stride(0), d_w.stride(0)]
    n_live = len(live)
    while len(args) < 15:  # unused slots (never run: grid and HAS_C)
        args += args[:5]
    _gather_rows_kernel[(rmax, n_live)](rows, *args, BLOCK=1024, HAS_C=n_live > 2)
    return dsts


def _tp_all_gather(x: torch.Tensor) -> torch.Tensor:
    """[rows, k] int32 -> [world * rows, k] over the attention TP group."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    comm = group.device_communicator
    custom = getattr(comm, "custom_all_gather", None)
    if custom is not None:
        out = custom(x.view(torch.float32))
        if out is not None:
            return out.view(torch.int32)
    return group.all_gather(x, dim=0)


def split_decode_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    plan: SplitPlan,
    num_rows: int,
    max_model_len: int,
    logits_dtype: torch.dtype,
    topk_backend: str,
    topk_tokens: int,
    max_seq_len: int,
    out: torch.Tensor,
) -> None:
    """The split decode indexer: local logits + top-k on this rank's rows,
    all-gather over TP, scatter into `out` ([num_rows, topk_tokens] rows of the
    shared top-k buffer). `q` is [num_rows, 1, H, D] (FP8 or packed FP4),
    `q_scale` [num_rows, 1, H] or None, `weights` [num_rows, H]."""
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits
    from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, mqa_logits_mx_inputs

    rmax = rows_per_rank(num_rows, plan.rows_per_req, plan.world)
    nloc = local_compute_rows(rmax, topk_backend)
    q_loc, w_loc, qs_loc = gather_rows(plan.rows[:nloc], nloc, q, weights, q_scale)
    assert q_loc is not None and w_loc is not None
    qs_loc, w_loc = mqa_logits_mx_inputs(q_loc, qs_loc, w_loc, logits_dtype)
    seq_lens = plan.seq_lens[:nloc]
    logits = fp8_fp4_paged_mqa_logits(
        (q_loc, qs_loc),
        kv_cache,
        w_loc,
        seq_lens,
        plan.block_table[:nloc],
        plan.schedule,
        max_model_len=max_model_len,
        logits_dtype=logits_dtype,
        indices=plan.indices[:nloc],
    )
    selector = get_indexer_topk(topk_backend)
    if not selector.takes_bf16_logits(logits, topk_tokens, logits.shape[0]):
        logits = as_fp32_logits(logits, seq_lens.view(-1))
    # gvr2 writes every entry of every row (short rows: identity + -1 tail); the
    # other kernels expect a -1-filled buffer, as the unsplit path provides.
    if topk_backend in ("flashinfer_gvr2", "gvr2_ladder"):
        local = torch.empty((nloc, topk_tokens), dtype=torch.int32, device=q.device)
    else:
        local = torch.full((nloc, topk_tokens), -1, dtype=torch.int32, device=q.device)
    selector(logits, seq_lens, 1, local, topk_tokens, max_seq_len)
    gathered = _tp_all_gather(local[:rmax])
    assert out.stride(1) == 1
    _scatter_rows_kernel[(num_rows,)](
        gathered,
        out,
        plan.inv,
        plan.num_rows,
        rmax,
        topk_tokens,
        out.stride(0),
        BLOCK=1024,
        SLOT_BITS=_SLOT_BITS,
    )
