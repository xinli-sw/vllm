# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""kproj2: L2 hygiene for the GLM-5.3 HT decode attention chain (DEP16, TP1 attention, 64 heads).

Two exact (Q1) memory-system hints, issued from small Triton kernels on a side stream; no value changes:

1. Discard dead scratch (`discard.global.L2`). The attention chain writes ~21 MB of per-layer scratch that is read once
   and then dead: the q_b output, W_UK's ql_nope, the FP8 query, kmla's split workspace and kmla's output. Left dirty,
   these lines are written back to HBM when o_proj's 201 MB weight stream evicts them, and o_proj pays ~1:1 for the
   write-back (one GB300, real kmla on captured decode inputs: o_proj 35.0-35.25 us, as in situ, vs 32.1-32.4 clean).
   A discard invalidates a line without writing it back. Each buffer is discarded only after its last reader has
   completed (stream order) and is fully rewritten before it is read again (it is per-forward scratch).
2. Prefetch o_proj weights during the sparse MLA (`prefetch.global.L2::evict_last`), paced: kmla's KV gathers are
   DRAM-latency bound, so the prefetch runs on 4 CTAs (~1 TB/s, ~20 MB) that sit on the SMs kmla leaves free.

`VLLM_GLM53_L2HYG`: 0 (default, off) | 1 | ab (lock-step A/B, per-arm FULL graphs).
`VLLM_GLM53_L2HYG_PF`: o_proj weight prefetch, a fraction of the weight in a 1-of-8-lines stripe (default 0 = off;
e.g. 0.1). `VLLM_GLM53_L2HYG_PF_CTAS`: prefetch CTAs (default 4). `VLLM_GLM53_L2HYG_DISC_CTAS`: discard CTAs (16).
Engaged only for pure-decode TP1 calls with 64 heads and an FP8 query, and only while a FULL CUDA graph is captured
(eager / PIECEWISE forwards keep the stock path: per-launch host time would cost more than the hints save).
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)

_FEATURE = "glm53_l2hyg"
_LINE = 128
_MAX_REGIONS = 6
_logged: set[str] = set()
_side: dict[int, torch.cuda.Stream] = {}


@triton.jit(do_not_specialize=["o0", "c1", "o1", "c2", "o2", "c3", "o3", "c4", "o4", "c5", "o5", "total", "n_iter"])
def _discard_kernel(p0, o0, c1, p1, o1, c2, p2, o2, c3, p3, o3, c4, p4, o4, c5, p5, o5, total, n_iter,
                    BLOCK: tl.constexpr):
    """discard.global.L2 of `total` 128-B lines over up to 6 regions; line i of the concatenation lies in region r
    with c_r <= i < c_{r+1} (c_0 = 0, c_6 = total) at byte o_r + (i - c_r) * 128 of tensor p_r."""
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for it in range(n_iter):
        i = (it * npg + pid) * BLOCK + offs
        m = i < total
        i = tl.minimum(i, total - 1).to(tl.int64)
        a0 = p0 + o0 + i * 128
        a1 = p1 + o1 + (i - c1) * 128
        a2 = p2 + o2 + (i - c2) * 128
        a3 = p3 + o3 + (i - c3) * 128
        a4 = p4 + o4 + (i - c4) * 128
        a5 = p5 + o5 + (i - c5) * 128
        a = tl.where(i < c1, a0, tl.where(i < c2, a1, tl.where(i < c3, a2, tl.where(i < c4, a3,
                                                                                    tl.where(i < c5, a4, a5)))))
        # masked-off lanes re-discard the last line of the list (harmless: it is dead too)
        a = tl.where(m, a, a)
        tl.inline_asm_elementwise("discard.global.L2 [$1], 128; mov.u32 $0, 0;", "=r,l", [a],
                                  dtype=tl.int32, is_pure=False, pack=1)


@triton.jit(do_not_specialize=["row_stride", "n_rows", "hot_per_row", "period", "hot", "n_iter"])
def _stripe_prefetch_kernel(base, row_stride, n_rows, hot_per_row, period, hot, n_iter, BLOCK: tl.constexpr):
    """prefetch.global.L2::evict_last of `hot` of every `period` 128-B lines of each of n_rows rows."""
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    total = n_rows * hot_per_row
    for it in range(n_iter):
        h = (it * npg + pid) * BLOCK + offs
        h = tl.minimum(h, total - 1)
        row = h // hot_per_row
        r = h % hot_per_row
        line = (r // hot) * period + (r % hot)
        p = base + row.to(tl.int64) * row_stride + line.to(tl.int64) * 128
        tl.inline_asm_elementwise("prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;", "=r,l", [p],
                                  dtype=tl.int32, is_pure=False, pack=1)


def _warmup() -> None:
    """Compile and load both kernels and create the side streams before any CUDA-graph capture (the kernels are
    launched only inside FULL-graph captures, see `_capture_ok`)."""
    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        hy = Hygiene(dev)
        t = torch.empty(64, 128, dtype=torch.uint8, device=dev)
        w = torch.empty(8, 1024, dtype=torch.bfloat16, device=dev)
        hy.discard([t], ctas=1)
        hy.prefetch_rows(w, 0.125, 1)
        hy.join()
        torch.cuda.synchronize(dev)
    except Exception as e:  # pragma: no cover - the feature stays off if the kernels cannot build
        logger.warning("GLM-5.3 kproj2 L2 hygiene: kernel warmup failed (%s); off", e)
        raise


@functools.cache
def mode() -> str:
    m = os.environ.get("VLLM_GLM53_L2HYG", "0").strip().lower()
    if m not in ("1", "ab"):
        return "0"
    try:
        _warmup()
    except Exception:  # noqa: BLE001
        return "0"
    if m == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 kproj2 L2 hygiene: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return m


@functools.cache
def pf_frac() -> float:
    try:
        return max(0.0, min(1.0, float(os.environ.get("VLLM_GLM53_L2HYG_PF", "0"))))
    except ValueError:
        return 0.0


@functools.cache
def disc_ctas() -> int:
    """Discard CTAs per launch (default 16: they run beside W_UV / o_proj; 32-64 slowed W_UV in the microbench)."""
    try:
        return max(1, int(os.environ.get("VLLM_GLM53_L2HYG_DISC_CTAS", "16")))
    except ValueError:
        return 16


@functools.cache
def pf_ctas() -> int:
    try:
        return max(1, int(os.environ.get("VLLM_GLM53_L2HYG_PF_CTAS", "4")))
    except ValueError:
        return 4


def _arm_on() -> bool:
    m = mode()
    if m != "ab":
        return m == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def _capture_ok() -> bool:
    """FULL-graph captures only. Replays then carry the launches for free; an eager or PIECEWISE forward would pay
    ~4 us of host time per Triton launch (A/B k49: +0.6 ms on its few eager 128-token steps), and a breakable
    capture runs the attention op in an eager segment, where a fork could not be joined in the same graph."""
    if not torch.cuda.is_current_stream_capturing():
        return False
    try:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available
    except ImportError:
        return False
    return is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL


def active(heads: int) -> bool:
    if mode() == "0" or heads != 64:
        return False
    return _arm_on() and _capture_ok()


def note(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(msg, *args)


def _side_stream(device: torch.device, slot: int = 0) -> torch.cuda.Stream:
    """Per-device side streams: slot 0 = discards, slot 1 = the paced prefetch (its ~25 us must not hold the
    discards behind it)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _side.get((idx, slot))
    if s is None:
        s = torch.cuda.Stream(device=idx)
        _side[(idx, slot)] = s
    return s


def _lines(t: torch.Tensor) -> tuple[torch.Tensor, int, int] | None:
    """(uint8 storage view, byte offset of the first whole line, whole lines) of the storage under `t`'s span, or
    None. Only lines lying entirely inside [data_ptr, data_ptr + span) are listed."""
    if t is None or not t.is_cuda or t.numel() == 0:
        return None
    # span of a (possibly strided) view: from its first to its last element
    span = (sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1) * t.element_size()
    start = t.data_ptr()
    first = (start + _LINE - 1) // _LINE * _LINE
    end = (start + span) // _LINE * _LINE
    if end <= first:
        return None
    u8 = torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage())
    return u8, first - u8.data_ptr(), (end - first) // _LINE


class Hygiene:
    """One forward's forks: side-stream discards and the prefetch. `join()` (right after o_proj) joins them. The
    caller keeps every discarded tensor referenced until the join, so no allocator reuse races a pending discard."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.streams = (_side_stream(device, 0), _side_stream(device, 1))
        self.forked = [False, False]

    def _fork(self, slot: int) -> torch.cuda.Stream:
        side = self.streams[slot]
        side.wait_stream(torch.cuda.current_stream(self.device))
        self.forked[slot] = True
        return side

    def discard(self, tensors: list[torch.Tensor | None], ctas: int = 16) -> int:
        """discard.global.L2 the whole 128-B lines inside each tensor's span. The caller guarantees: every tensor is
        dead (its last reader is earlier on the current stream) and is fully rewritten before it is read again."""
        regs = [r for r in (_lines(t) for t in tensors) if r is not None]
        if not regs:
            return 0
        side = self._fork(0)
        n = 0
        with torch.cuda.stream(side):
            for k in range(0, len(regs), _MAX_REGIONS):
                chunk = regs[k: k + _MAX_REGIONS]
                total = sum(c for _, _, c in chunk)
                args = []
                cum = 0
                for j in range(_MAX_REGIONS):
                    if j < len(chunk):
                        u8, off, c = chunk[j]
                    else:
                        u8, off, c = chunk[-1][0], chunk[-1][1], 0
                    if j > 0:
                        args.append(cum)
                    args += [u8, off]
                    cum += c
                block = 256
                n_iter = triton.cdiv(total, ctas * block)
                _discard_kernel[(ctas,)](*args, total, n_iter, BLOCK=block, num_warps=8)
                n += total
        return n * _LINE

    def prefetch_rows(self, w: torch.Tensor, frac: float, ctas: int) -> int:
        """prefetch.global.L2::evict_last of round(8 x frac) of every 8 lines of each row of a row-major [N, K]
        weight (any 128-B aligned row stride)."""
        if w is None or w.dim() != 2 or w.stride(1) != 1 or frac <= 0:
            return 0
        row_lines = w.shape[1] * w.element_size() // _LINE
        period = 8
        hot = max(1, min(period, int(round(period * frac))))
        if row_lines % period or (w.data_ptr() % _LINE) or (w.stride(0) * w.element_size()) % _LINE:
            return 0
        hot_per_row = (row_lines // period) * hot
        total = w.shape[0] * hot_per_row
        side = self._fork(1)
        with torch.cuda.stream(side):
            block = 512
            n_iter = triton.cdiv(total, ctas * block)
            base = torch.empty(0, dtype=torch.uint8, device=w.device).set_(w.untyped_storage())
            off = w.data_ptr() - base.data_ptr()
            _stripe_prefetch_kernel[(ctas,)](base[off:], w.stride(0) * w.element_size(), w.shape[0], hot_per_row,
                                            period, hot, n_iter, BLOCK=block, num_warps=4)
        return total * _LINE

    def join(self) -> None:
        main = torch.cuda.current_stream(self.device)
        for slot in (0, 1):
            if self.forked[slot]:
                main.wait_stream(self.streams[slot])
                self.forked[slot] = False
