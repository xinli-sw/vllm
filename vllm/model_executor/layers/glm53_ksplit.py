# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 MID decode (#7, gvrfix): the DSA indexer's decode scoring split over the
attention tensor-parallel group by KEYS.

Every TP rank of an attention group scores a page-strided quarter of every row's
keys (the 64-key pages p with p % 4 == rank; DeepGEMM paged MQA logits over those
pages: per (row, key) the same FP32 logits as the unsplit kernel), then
`glm53_gvrfix.ksel` selects the exact
global top-2048 of every row across the four ranks over NVLink and leaves the same
global key indices in every rank's top-k buffer. Unlike the row split
(`glm53_idxsplit`), which moves whole requests to one rank and pays only from ~35
rows, every rank scores every row on a quarter of its keys, so it pays at any row
count where the logits dominate (long contexts).

`VLLM_GLM53_KSPLIT`:
  off            the existing path (row split from VLLM_GLM53_IDXSPLIT_MIN_ROWS, else unsplit)
  on             key split for decode steps of MIN_ROWS .. MAX_ROWS rows
  auto (default) per step, the key split only where the existing path is unbalanced: its busiest
                 rank would score more key-rows (context x rows) than a balanced quarter of the
                 step's by at least VLLM_GLM53_KSPLIT_AUTO_ROW_KEYS (1M; row split: L5-L7, or one
                 dominant request) or VLLM_GLM53_KSPLIT_AUTO_UNSPLIT_KEYS (1M; below the row split's
                 MIN_ROWS, where every rank scores every key). Decided on the host from the
                 scheduled context lengths only (never output lengths), identically on the TP
                 group's ranks (same batch); both paths' FULL graphs are captured and the step
                 replays the chosen one (lockstep_ab `set_graph_policy`)
  ab             lock-step A/B (`vllm/v1/worker/gpu/lockstep_ab.py`): arm 0 the
                 existing path, arm 1 the key split; target FULL graphs per arm
  abauto         lock-step A/B of `auto`: arm 0 the existing path, arm 1 `auto`
`VLLM_GLM53_KSPLIT_MIN_ROWS` (default 14) / `VLLM_GLM53_KSPLIT_MAX_ROWS` (default 35; the
  select's own cap is 64): decode row counts the key split takes. In-server
  (seg4 DP4xTP4, abauto vs v3.7.1, ms/step): L2 -0.157, L3 -0.289, L4 -0.389, L5 -0.072, but L9 (63
  rows) +0.057, so the default stops at L5; L1 (7 rows) and L6-L8 are unmeasured.

Applies at attention TP == 4 to the target model's indexer layers on the SM100 varlen
decode path, without DCP/PCP (the same layers and path as the row split). Strided pages
(not contiguous quarters) spread a row's recent keys, where most of its top-2048 sits,
over the four ranks, so no rank carries most of the candidate traffic; every row of a
request reads the same block-table slice (bt[row, rank::4]). Exactness: the selected set is the exact top-2048 of the
row's FP32 logits (ties at the 2048th value as gvr2: a valid top-k, the member is
implementation-defined but the same on every rank).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_FEATURE = "ksplit"
_WORLD = 4
_TOPK = 2048
_registered = False
_forced = False


_MODES = ("off", "on", "ab", "auto", "abauto")


def mode() -> str:
    m = os.environ.get("VLLM_GLM53_KSPLIT", "auto").strip().lower()
    return m if m in _MODES else "off"


def policy() -> bool:
    """Whether the key split is chosen per step (`auto`, `abauto`)."""
    return mode() in ("auto", "abauto")


def enabled() -> bool:
    return mode() != "off"


def min_rows() -> int:
    try:
        return int(os.environ.get("VLLM_GLM53_KSPLIT_MIN_ROWS", "14"))
    except ValueError:
        return 14


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


# `auto` thresholds, in key-rows (keys x decode rows) of excess over a balanced quarter: the
# key split's logits saving must pay for its cross-rank select over the alternative's select
# (~ select cost delta / logits cost per key-row). In-server fit:
# row split crossover ~0.95M (L9 +0.058 at ~0.6M, L5 -0.071 at ~1.34M); unsplit wins at every measured
# excess (>= 1.7M), crossover estimated 1.4-2.1M at 14-21 rows vs ~0.3-0.5M per call: 1.0M both.
def auto_row_keys() -> float:
    return _env_float("VLLM_GLM53_KSPLIT_AUTO_ROW_KEYS", 1_000_000.0)


def auto_unsplit_keys() -> float:
    return _env_float("VLLM_GLM53_KSPLIT_AUTO_UNSPLIT_KEYS", 1_000_000.0)


_choice = False  # `auto`: this step's decision (decide())
_stats: dict[int, list[int]] = {}
_stats_n = 0


def excess_key_rows(row_counts, ctx, num_rows: int, row_split_rows_per_req: int | None) -> tuple[float, bool]:
    """(key-rows the existing path's busiest rank scores beyond a balanced quarter, whether
    that path is the row split). `row_counts` / `ctx`: per decode request (CPU int64)."""
    import numpy as np

    from vllm.model_executor.layers import glm53_idxsplit

    ctx = np.maximum(ctx, 1)
    w = ctx * row_counts
    total = float(w.sum())
    if row_split_rows_per_req is None:
        return 0.75 * total, False  # unsplit: every rank scores every key
    rmax = glm53_idxsplit.rows_per_rank(num_rows, row_split_rows_per_req, _WORLD)
    owner = glm53_idxsplit.assign_rows(row_counts, w, _WORLD, rmax)
    loads = np.bincount(owner, weights=np.repeat(ctx, row_counts), minlength=_WORLD)
    return float(loads.max()) - total / _WORLD, True


def decide(
    planned: bool,
    query_start_loc_cpu: torch.Tensor,
    num_decodes: int,
    num_rows: int,
    seq_lens_cpu: torch.Tensor | None,
    max_seq_len: int,
    row_split_rows_per_req: int | None,
    rank: int,
) -> bool:
    """`auto`: whether this step takes the key split (the attention metadata build, after
    both plans are built; `planned`: the key-split plan exists for this step). Reads the
    batch's scheduled context lengths only. Re-selects the target model's FULL graphs."""
    global _choice, _stats_n
    import numpy as np

    from vllm.model_executor.layers import glm53_idxsplit

    choice = False
    if planned and num_decodes > 0:
        qsl = query_start_loc_cpu[: num_decodes + 1].numpy().astype(np.int64)
        counts = np.diff(qsl)
        if seq_lens_cpu is not None:
            ctx = seq_lens_cpu[:num_decodes].numpy().astype(np.int64)
        else:
            ctx = np.full(num_decodes, max(max_seq_len, 1), dtype=np.int64)
        rpr = row_split_rows_per_req
        if rpr is not None and not (num_rows >= glm53_idxsplit.min_rows() and glm53_idxsplit.active()):
            rpr = None
        excess, by_rows = excess_key_rows(counts, ctx, num_rows, rpr)
        choice = excess >= (auto_row_keys() if by_rows else auto_unsplit_keys())
    _choice = bool(choice)
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is not None:
        ab.reselect_graphs()
    if planned and rank == 0:
        st = _stats.setdefault(num_rows, [0, 0])
        st[0] += 1
        st[1] += int(_choice)
        _stats_n += 1
        if _stats_n % 4000 == 0:
            logger.info(
                "GLM-5.3 ksplit auto: key split on %s of decode steps by rows",
                ", ".join(f"{r}: {k}/{n}" for r, (n, k) in sorted(_stats.items())),
            )
    return _choice


def max_rows() -> int:
    try:
        return min(int(os.environ.get("VLLM_GLM53_KSPLIT_MAX_ROWS", "35")), 64)
    except ValueError:
        return 35


def register_ab() -> None:
    """Register the lock-step A/B feature and/or the per-step graph policy (model
    construction, before capture)."""
    global _registered
    m = mode()
    if _registered or m not in ("ab", "auto", "abauto"):
        return
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is None:
        logger.warning("VLLM_GLM53_KSPLIT=%s: no lock-step A/B instance; the key split is off", m)
        return
    from vllm.distributed import get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() != _WORLD:
        return  # the key split runs only at attention TP 4: no feature, no per-arm capture
    if m in ("ab", "abauto"):
        ab.register(_FEATURE, target_graphs=True)
    if m == "auto":
        ab.set_graph_policy(lambda: 1 if _choice else 0)
    elif m == "abauto":
        ab.set_graph_policy(lambda: 1 if (ab.arm == 1 and _choice) else 0)
    _registered = True
    logger.info(
        "GLM-5.3 ksplit: %s registered (feature %s; auto row/unsplit thresholds %.0f / %.0f key-rows)",
        m,
        _FEATURE,
        auto_row_keys(),
        auto_unsplit_keys(),
    )


@contextlib.contextmanager
def forced_active() -> Iterator[None]:
    global _forced
    saved, _forced = _forced, True
    try:
        yield
    finally:
        _forced = saved


def active() -> bool:
    """Whether the current forward runs the key split (when a plan is present)."""
    m = mode()
    if m == "on" or (_forced and m != "off"):
        return True
    if m == "off":
        return False
    if not _registered:
        return m == "ab"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is None:
        return m == "ab"
    if ab._forced is not None:  # capture: the arm's graphs
        return ab._forced == 1
    if m == "ab":
        return ab.current_arm() == 1
    if m == "abauto" and ab.current_arm() != 1:
        return False
    return _choice


@dataclass
class KeyPlan:
    """One step's key split (persistent buffers; slices are taken in the forward)."""

    loc_lens: torch.Tensor  # [cap, 1] int32: this rank's keys of each row (DeepGEMM context lengths)
    key_base: torch.Tensor  # [cap] int32: zeros (the page-strided layout maps local -> global keys in ksel)
    ctx_lens: torch.Tensor  # [cap] int32: the row's global length
    block_table: torch.Tensor  # [cap, Wq] int32: the row's block-table slice for this rank
    schedule: torch.Tensor  # DeepGEMM paged-logits schedule of the local lengths
    width: int  # local logits width (max keys per row per rank)
    comm: object  # glm53_gvrfix.ksel.KselComm


class KeyPlanner:
    """Owned by the indexer metadata builder: persistent plan buffers, the TP
    group's select mailbox, and the per-step plan build (one H2D, one kernel)."""

    def __init__(
        self,
        device: torch.device,
        max_tokens: int,
        block_table_width: int,
        max_model_len: int,
        num_sms: int,
        block_size: int,
        world: int,
        rank: int,
    ) -> None:
        from vllm.distributed import get_tp_group
        from vllm.model_executor.layers.glm53_gvrfix import ksel

        assert world == _WORLD, f"ksplit needs attention TP {_WORLD}"
        self.device = device
        self.world = world
        self.rank = rank
        self.num_sms = num_sms
        self.block_size = block_size
        self.cap = max_tokens
        pages = -(-max(max_model_len, 1) // block_size)
        self.qpages = -(-pages // world)  # max pages of a quarter
        self.width = self.qpages * block_size
        self.loc_lens = torch.zeros((max_tokens, 1), dtype=torch.int32, device=device)
        self.key_base = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.ctx_lens = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.block_table = torch.zeros((max_tokens, self.qpages), dtype=torch.int32, device=device)
        self.schedule: torch.Tensor | None = None
        self.src_bt_width = block_table_width
        # The select's mailbox lives on every rank of the TP group; the kernel is
        # compiled here, before the group's first launch (a rank still compiling
        # would stall the others' polls).
        ksel.get_compiled()
        self.comm = ksel.KselComm(get_tp_group().device_group, device)
        logger.info_once(
            "GLM-5.3 ksplit: decode indexer split by keys over TP %d (rank %d), %d..%d "
            "decode rows, quarter <= %d keys",
            world,
            rank,
            min_rows(),
            max_rows(),
            self.width,
        )

    def build(
        self,
        query_start_loc_cpu: torch.Tensor,
        num_decodes: int,
        num_decode_tokens: int,
        decode_seq_lens: torch.Tensor,
        decode_block_table: torch.Tensor,
        decode_indices: torch.Tensor | None,
    ) -> KeyPlan | None:
        """The plan of a decode batch of `num_decode_tokens` rows (padded to the
        CUDA-graph size when it runs in one; pad rows have zero length)."""
        from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata

        if num_decode_tokens > self.cap or num_decode_tokens > 64:
            return None
        cols = decode_block_table.shape[1]
        _build_key_rows[(num_decode_tokens,)](
            decode_seq_lens,
            decode_block_table,
            self.loc_lens,
            self.key_base,
            self.ctx_lens,
            self.block_table,
            decode_block_table.stride(0),
            self.block_table.stride(0),
            cols,
            self.qpages,
            self.rank,
            WORLD=self.world,
            BS=self.block_size,
            BLOCK=1024,
        )
        sched = get_paged_mqa_logits_metadata(
            self.loc_lens[:num_decode_tokens],
            self.block_size,
            self.num_sms,
            indices=None if decode_indices is None else decode_indices[:num_decode_tokens],
        )
        if self.schedule is None or self.schedule.shape != sched.shape:
            self.schedule = torch.empty_like(sched)
        self.schedule.copy_(sched)
        return KeyPlan(
            loc_lens=self.loc_lens,
            key_base=self.key_base,
            ctx_lens=self.ctx_lens,
            block_table=self.block_table,
            schedule=self.schedule,
            width=self.width,
            comm=self.comm,
        )


@triton.jit
def _build_key_rows(
    seq_ptr,
    src_bt_ptr,
    loc_ptr,
    kbase_ptr,
    ctx_ptr,
    dst_bt_ptr,
    src_bt_stride,
    dst_bt_stride,
    cols,
    qpages_max,
    rank,
    WORLD: tl.constexpr,
    BS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row r on this rank: its pages p with p % WORLD == rank (local page i = global page WORLD * i + rank)."""
    r = tl.program_id(0)
    ctx = tl.load(seq_ptr + r)
    full = ctx // BS
    part = ctx - full * BS
    nf = tl.where(full > rank, (full - rank + WORLD - 1) // WORLD, 0)
    has_part = (part > 0) & ((full % WORLD) == rank)
    loc = nf * BS + tl.where(has_part, part, 0)
    tl.store(loc_ptr + r, loc)
    tl.store(kbase_ptr + r, 0)
    tl.store(ctx_ptr + r, ctx)
    # the whole strided slice, not just this row's pages: DeepGEMM's varlen kernel shares one block-table row
    # between the rows of a request (`indices`), and a request's MTP rows can end on different pages
    for c0 in range(0, qpages_max, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        g = c * WORLD + rank
        m = (c < qpages_max) & (g < cols)
        v = tl.load(src_bt_ptr + r.to(tl.int64) * src_bt_stride + g, mask=m, other=0)
        tl.store(dst_bt_ptr + r.to(tl.int64) * dst_bt_stride + c, v, mask=c < qpages_max)


def key_split_decode_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    plan: KeyPlan,
    num_rows: int,
    indices: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """The key-split decode indexer: this rank's quarter-key logits of every row,
    then the cross-rank exact top-2048 into `out` ([num_rows, 2048] rows of the
    shared top-k buffer). `q` is [num_rows, 1, H, D] (FP8 or packed FP4), `q_scale`
    [num_rows, 1, H] or None, `weights` [num_rows, H]."""
    from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, mqa_logits_mx_inputs

    qs, w = mqa_logits_mx_inputs(q, q_scale, weights, torch.float32)
    logits = fp8_fp4_paged_mqa_logits(
        (q, qs),
        kv_cache,
        w,
        plan.loc_lens[:num_rows],
        plan.block_table[:num_rows],
        plan.schedule,
        max_model_len=plan.width,
        logits_dtype=torch.float32,
        indices=None if indices is None else indices[:num_rows],
    )
    assert out.shape[1] == _TOPK and out.stride(1) == 1
    dst = out if out.is_contiguous() else torch.empty((num_rows, _TOPK), dtype=torch.int32, device=out.device)
    plan.comm.select(
        logits,
        plan.loc_lens[:num_rows].view(-1),
        plan.key_base[:num_rows],
        plan.ctx_lens[:num_rows],
        dst,
    )
    if dst is not out:
        out.copy_(dst)
