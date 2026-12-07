# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fast collectives and argmax for the DP vocab-parallel LM head (mtail D3).

``VLLM_DVP_FAST_COMM=0|1|ab`` (default 0). With the DP vocab-parallel head
(``dp_vocab_parallel_head.py``) every draft head evaluation runs two NCCL
collectives over the DP group (all-gather of the rows, all-to-all of the
(max, id) pairs), a torch max over the vocab slice and a TP all-gather of the
pairs. At MID (DP8 x TP4, 8 nodes) that is ~100 us per draft head for a
~9 us GEMM. This module replaces them with:

* the MNNVL Lamport all-gather of vLLM's CustomAllreduce (one-shot, multicast
  stores; already used by the TP4 sequence-parallel path), on a communicator
  built for the DP group and on the TP group's existing one;
* the pair exchange as an all-gather of every row's pair (8 bytes per row)
  instead of an all-to-all;
* a Triton per-row argmax over the slice (first maximum, as ``torch.max``) and a
  Triton (max value, lowest id) reduction of the gathered pairs.

Exact: the GEMM is unchanged (padding rows are extra rows of the same GEMM and
are discarded); the argmax picks the same element (largest value, lowest vocab
id among equal values, which is what the stock first-max over DP slices and
then TP shards selects since vocab ids increase with (TP shard, DP slice)).
"""

from __future__ import annotations

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV_NAME = "VLLM_DVP_FAST_COMM"
_FEATURE = "dvp_fast"
_DP_COMMS: dict[int, object] = {}


@functools.cache
def mode() -> str:
    """``auto`` (default): on wherever the DP vocab-parallel head runs: TP > 1
    (MID DP8 x TP4, CustomAllreduce transport: L8 -0.29, L3 -0.27 ms served)
    and TP 1 (HT DEP16 / DEP32, dvp's JIT one-shot transport: DEP32 L10 K4
    -0.444, DEP16 L12 K3 -0.145, L7 -0.150 ms/step, lock-step ABAB with a1f);
    ``0`` off; ``1`` on; ``ab`` lock-step A/B; ``verify`` both paths, stock
    result returned, mismatches counted. Without a fast communicator for the
    DP group the head keeps NCCL."""
    raw = os.environ.get(ENV_NAME, "auto").strip().lower() or "auto"
    if raw == "auto":
        raw = "1"
    if raw not in ("0", "1", "ab", "verify"):
        logger.warning("%s=%s not understood; off", ENV_NAME, raw)
        return "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            # Draft heads live in the drafter's FULL graphs (captured per arm once
            # any feature is registered); the verify head runs eagerly.
            lab.register(_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", ENV_NAME)
            return "1"
    if raw != "0":
        logger.info("DP vocab-parallel head fast collectives: %s", raw)
    return raw


def active() -> bool:
    m = mode()
    if m in ("1", "verify"):
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


COMM_ENV = "VLLM_DVP_COMM"


def comm_choice() -> str:
    """``VLLM_DVP_COMM``: ``auto`` (default) = at TP 1, dvp's one-shot JIT
    communicator (``dvp_comm.py``: any DP world size, plus the verify head's
    all-to-all), else vLLM's CustomAllreduce; at TP > 1 (MID, where D3 was
    measured on it) the CustomAllreduce first and the JIT one only when it
    cannot serve the group. ``jit`` / ``ca`` force one (``ca`` is D3's original
    transport, world sizes 2-16)."""
    raw = os.environ.get(COMM_ENV, "auto").strip().lower() or "auto"
    if raw not in ("auto", "jit", "ca"):
        logger.warning("%s=%s not understood; auto", COMM_ENV, raw)
        return "auto"
    return raw


def make_dp_comm(dp_group, max_rows: int = 0, hidden: int = 0, vocab_cols: int = 0):
    """The DP group's fast communicator for the head (one per DP group, shared by
    every head): dvp's JIT one-shot collectives (`DVPComm`) or a CustomAllreduce
    (its MNNVL Lamport all-gather). `max_rows` x `hidden` bounds the row gather;
    `max_rows` x `vocab_cols` (this TP rank's padded vocab) the verify all-to-all.
    Collective over the DP group: every DP rank must call it. Returns None (and
    logs) when neither can serve the group."""
    key = id(dp_group)
    if key in _DP_COMMS:
        return _DP_COMMS[key]
    choice = comm_choice()
    if choice == "auto":
        from vllm.distributed import get_tensor_model_parallel_world_size

        try:
            tp = get_tensor_model_parallel_world_size()
        except Exception:  # noqa: BLE001 - no TP group yet
            tp = 1
        order = ("jit", "ca") if tp == 1 else ("ca", "jit")
    else:
        order = (choice,)
    comm = None
    for kind in order:
        if kind == "jit" and max_rows > 0 and hidden > 0:
            comm = _make_jit_comm(dp_group, max_rows, hidden, vocab_cols)
        elif kind == "ca":
            comm = _make_dp_comm(dp_group)
        if comm is not None:
            break
    _DP_COMMS[key] = comm
    return comm


def _make_jit_comm(dp_group, max_rows: int, hidden: int, vocab_cols: int):
    try:
        from vllm.model_executor.layers.dvp_comm import DVPComm

        dp = dp_group.world_size
        comm = DVPComm(
            dp_group.cpu_group,
            dp_group.device,
            # rows (bf16) and the greedy drafts' fp32 (value, id) pairs of every rank
            max_gather_bytes=max(max_rows * hidden * 2, dp * max_rows * 8),
            max_a2a_bytes=max_rows * max(vocab_cols, 8) * 2,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("%s: dvp JIT communicator unavailable (%s)", ENV_NAME, e)
        return None
    if comm.disabled or not comm.use_mc:
        logger.warning(
            "%s: dvp JIT communicator without multicast (disabled=%s); not used",
            ENV_NAME,
            comm.disabled,
        )
        return None
    logger.info(
        "%s: DP group fast collectives ready (dvp JIT one-shot, world %d)",
        ENV_NAME,
        comm.world_size,
    )
    return comm


def _make_dp_comm(dp_group):
    try:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        ca = CustomAllreduce(group=dp_group.cpu_group, device=dp_group.device)
    except Exception as e:  # noqa: BLE001
        logger.warning("%s: no DP custom communicator (%s); NCCL kept", ENV_NAME, e)
        return None
    if ca.disabled or not (ca.mnnvl_multicast_ptr or ca.fully_connected):
        logger.warning(
            "%s: DP custom communicator unavailable (disabled=%s, multicast=%s); "
            "NCCL kept",
            ENV_NAME,
            ca.disabled,
            bool(ca.mnnvl_multicast_ptr),
        )
        return None
    logger.info(
        "%s: DP group fast all-gather ready (world %d, %s)",
        ENV_NAME,
        ca.world_size,
        "MNNVL multicast" if ca.mnnvl_multicast_ptr else "intra-node",
    )
    return ca


def all_gather0(comm, x: torch.Tensor) -> torch.Tensor | None:
    """Dim-0 all-gather through a CustomAllreduce, or None if it cannot take x."""
    if comm is None:
        return None
    return comm.custom_all_gather(x.contiguous())


@triton.jit
def _slice_argmax_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    valid_cols,
    stride_x,
    id_base,
    BLOCK: tl.constexpr,
):
    # One program per row: first maximum over columns [0, valid_cols) of a
    # [rows, n_cols] slice; out[row] = (max value fp32, id_base + column fp32).
    r = tl.program_id(0).to(tl.int64)
    best_v = tl.full([], float("-inf"), tl.float32)
    best_i = tl.full([], 0, tl.int32)
    for start in range(0, n_cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < valid_cols
        v = tl.load(x_ptr + r * stride_x + offs, mask=m, other=float("-inf")).to(
            tl.float32
        )
        # NaN counts as -inf, as in greedy_argmax (the served full-logits path).
        v = tl.where(v != v, float("-inf"), v)
        cmax = tl.max(v, axis=0)
        cidx = tl.min(tl.where(v == cmax, offs, 2147483647), axis=0)
        upd = cmax > best_v
        best_i = tl.where(upd, cidx, best_i)
        best_v = tl.where(upd, cmax, best_v)
    tl.store(out_ptr + r * 2, best_v)
    tl.store(out_ptr + r * 2 + 1, (best_i + id_base).to(tl.float32))


def slice_argmax(local: torch.Tensor, valid_cols: int, id_base: int) -> torch.Tensor:
    """[rows, n] logits -> [rows, 2] fp32 (first max value, id_base + its column;
    NaN counts as -inf)."""
    rows, n_cols = local.shape
    assert local.stride(-1) == 1
    out = torch.empty(rows, 2, dtype=torch.float32, device=local.device)
    if rows == 0:
        return out
    from vllm.v1.worker.gpu.spec_decode import kdraft_glue

    # 4096-column blocks, 8 warps (one-GPU sweep at [256, 9680]: 4.30 ->
    # 3.06 us; identical outputs: the first-max rule does not depend on the block).
    wide = kdraft_glue.glue3_active()
    _slice_argmax_kernel[(rows,)](
        local,
        out,
        n_cols,
        max(0, min(valid_cols, n_cols)),
        local.stride(0),
        id_base,
        BLOCK=4096 if wide else 1024,
        num_warps=8 if wide else 4,
    )
    return out


@triton.jit
def _pair_reduce_kernel(
    p_ptr,
    out_ptr,
    n_src,
    src_stride,
    row_off,
    BLOCK_G: tl.constexpr,
    OUT_PAIRS: tl.constexpr,
):
    # One program per output row: over n_src sources (each [.., 2] fp32 pairs,
    # source g at p_ptr + g * src_stride), the largest value and, among equal
    # values, the lowest id. OUT_PAIRS: out [rows, 2] fp32 (value, id); else
    # out [rows] int64 ids.
    r = tl.program_id(0)
    g = tl.arange(0, BLOCK_G)
    m = g < n_src
    base = p_ptr + g.to(tl.int64) * src_stride + (row_off + r) * 2
    v = tl.load(base, mask=m, other=float("-inf"))
    i = tl.load(base + 1, mask=m, other=3.0e38)
    vmax = tl.max(v, axis=0)
    imin = tl.min(tl.where(v == vmax, i, 3.0e38), axis=0)
    if OUT_PAIRS:
        tl.store(out_ptr + r * 2, vmax)
        tl.store(out_ptr + r * 2 + 1, imin)
    else:
        tl.store(out_ptr + r, imin.to(tl.int64))


def pair_reduce(
    pairs: torch.Tensor,
    n_src: int,
    src_stride: int,
    row_off: int,
    n_rows: int,
    out_pairs: bool,
) -> torch.Tensor:
    """Reduce gathered (value, id) pairs over n_src sources for rows
    [row_off, row_off + n_rows): [n_rows, 2] fp32 pairs (out_pairs) or int64
    ids [n_rows]."""
    if out_pairs:
        out = torch.empty(n_rows, 2, dtype=torch.float32, device=pairs.device)
    else:
        out = torch.empty(n_rows, dtype=torch.int64, device=pairs.device)
    if n_rows == 0:
        return out
    _pair_reduce_kernel[(n_rows,)](
        pairs,
        out,
        n_src,
        src_stride,
        row_off,
        BLOCK_G=max(2, triton.next_power_of_2(n_src)),
        OUT_PAIRS=out_pairs,
        num_warps=1,
    )
    return out


def tp_top_tokens(local_pair: torch.Tensor) -> torch.Tensor | None:
    """TP reduction of per-shard (value, id) pairs [rows, 2] through the TP
    group's custom (Lamport) all-gather: int64 ids [rows], or None to fall back."""
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

    tp = get_tensor_model_parallel_world_size()
    rows = local_pair.shape[0]
    comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
    if comm is None or comm.disabled or rows == 0:
        return None
    pad = rows % 2  # the Lamport all-gather moves 16-byte multiples
    lp = local_pair.float()
    if pad:
        # Filler row (never reduced: only rows [0, rows) of each source are read).
        lp = torch.nn.functional.pad(lp, (0, 0, 0, 1))
    gathered = all_gather0(comm, lp)  # [tp * rows_p, 2]
    if gathered is None:
        return None
    rows_p = rows + pad
    return pair_reduce(gathered, tp, rows_p * 2, 0, rows, out_pairs=False)


class _Verifier:
    """VLLM_DVP_FAST_COMM=verify: both paths run (CUDA-graph safe: device-side
    counters) and the stock result is returned. Counters (rows checked, rows
    differing): [0:2] fast top tokens vs the stock local-argmax path, [2:4] the
    verify head's fast logits vs stock, [4:6] fast top tokens vs greedy_argmax
    of the full draft logits. Logged from eager calls every 500 checks."""

    def __init__(self) -> None:
        self.buf: torch.Tensor | None = None
        self.calls = 0
        # Other mtail verify modes' device counters, logged with these (name ->
        # int64 tensor [checked, differing]); e.g. D4's draft transport check.
        self.extra: dict[str, torch.Tensor] = {}

    def _ensure(self, device) -> torch.Tensor:
        if self.buf is None:
            self.buf = torch.zeros(6, dtype=torch.int64, device=device)
        return self.buf

    def ids(self, fast: torch.Tensor, stock: torch.Tensor, slot: int = 0) -> None:
        b = self._ensure(fast.device)
        b[slot] += fast.numel()
        b[slot + 1] += (fast.view(-1) != stock.view(-1)).sum()

    def full_ids(self, fast: torch.Tensor, full: torch.Tensor) -> None:
        self.ids(fast, full, slot=4)

    def logits(self, fast: torch.Tensor, stock: torch.Tensor) -> None:
        b = self._ensure(fast.device)
        b[2] += fast.shape[0]
        b[3] += (fast.view(torch.int16) != stock.view(torch.int16)).any(dim=-1).sum()

    def maybe_log(self) -> None:
        self.calls += 1
        if self.buf is None or self.calls % 200 or torch.cuda.is_current_stream_capturing():
            return
        v = self.buf.tolist()
        logger.info(
            "[dvp-fast-verify] top tokens vs stock local argmax: %d checked, %d differ | "
            "verify logits: %d rows, %d differ | top tokens vs greedy_argmax(full "
            "logits): %d checked, %d differ",
            *v,
        )
        for name, t in self.extra.items():
            logger.info("[mtail-verify] %s: %s", name, t.tolist())


verifier = _Verifier()


def greedy_draft_via_top_tokens(speculator) -> bool:
    """mtail D3: with the fast path active, greedy drafting (no draft logits
    kept, no acceptance estimator) takes the vocab-parallel argmax
    (`get_top_tokens`) even without use_local_argmax_reduction. Same token as
    the full-logits greedy_argmax: first maximum (lowest vocab id), NaN as
    -inf."""
    if not active() or getattr(speculator, "acceptance_estimator", None) is not None:
        return False
    ok = getattr(speculator, "_dvp_fast_head_ok", None)
    if ok is None:
        # Only when the draft head itself runs the fast DP vocab-parallel path.
        ok = hasattr(speculator.model, "get_top_tokens") and any(
            getattr(getattr(m, "dp_vocab_parallel", None), "_fast_comm", None)
            is not None
            for m in speculator.model.modules()
        )
        speculator._dvp_fast_head_ok = ok
    return ok
