# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""glm53/ppipe: one-launch copy kernel for KV-offload transfers (host-tier
demotions, same-step / prefetched loads, lend staging copies).

The default KV-offload copy is ``swap_blocks_batch`` (cuMemcpyBatchAsync): one
DMA descriptor per (block, layer tensor). The driver spends ~0.3 us of host
time per descriptor (measured on GB300: 50K descriptors = 15-18 ms per call),
and a PP prefill stage moves ~40 descriptors per block (2 KV tensors x ~20
layers), so at HT load each P worker spends 16-20% of its wall time inside that
call, partly on the step's critical path (demotions before the state update,
same-step loads after the PP receive). The DMA engines also move these
fragmented 8-44 KB pages slowly (57-89 GB/s for 36 KB pages, 20-27 GB/s for
8 KB pages).

With ``VLLM_PPIPE_SWAP=kernel`` (or a control file, below) the copies run as
one Triton kernel launch per call instead: the descriptor arrays are copied to
the device and a persistent grid of ``VLLM_PPIPE_SWAP_SMS`` programs (default
128) streams every page (8-byte words) between device memory and pinned host
memory through unified addressing. Host cost ~0.05 ms per call (DMA: 11-17 ms
for 30K x 36 KB pages); the copy itself runs at 112-125 GB/s vs 60-77 GB/s for
DMA, also next to a busy GEMM stream (tools/ppipe/pp_swapbench2.py); the kernel runs
on the transfer's own stream with the same stream / event ordering as the DMA
path, so every byte lands exactly as with DMA (Q1). Requires pinned (registered)
host memory and 8-byte-aligned pages; otherwise the DMA path is kept.

``VLLM_PPIPE_CTRL=<file>``: same-server A/B switch, re-read at most once a
second; one line such as ``swap=kernel sms=128`` or ``swap=dma``.
Default (no env): DMA, exactly as before.
"""

from __future__ import annotations

import os
import time

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.swap_blocks_triton import _swap_blocks_kernel

logger = init_logger(__name__)

_LOG_S = 30.0
_BYTES_PER_CHUNK = 8192
# Below this many descriptors one DMA batch submits faster than a launch.
_MIN_N = 16


class _State:
    def __init__(self) -> None:
        self.mode = os.environ.get("VLLM_PPIPE_SWAP", "dma").strip().lower()
        self.sms = int(os.environ.get("VLLM_PPIPE_SWAP_SMS", "128"))
        self.ctrl = os.environ.get("VLLM_PPIPE_CTRL", "").strip() or None
        self.ctrl_mtime = -1.0
        self.ctrl_checked = 0.0
        self.t_log = time.monotonic()
        self.stats: dict[str, list[float]] = {}
        self.announced = False

    def refresh(self) -> None:
        if self.ctrl is None:
            return
        now = time.monotonic()
        if now - self.ctrl_checked < 1.0:
            return
        self.ctrl_checked = now
        try:
            mtime = os.stat(self.ctrl).st_mtime
            if mtime == self.ctrl_mtime:
                return
            self.ctrl_mtime = mtime
            with open(self.ctrl) as f:
                words = f.read().split()
        except OSError:
            return
        old = (self.mode, self.sms)
        for w in words:
            k, _, v = w.partition("=")
            if k == "swap" and v in ("dma", "kernel"):
                self.mode = v
            elif k == "sms" and v.isdigit() and int(v) > 0:
                self.sms = int(v)
        if (self.mode, self.sms) != old:
            logger.info("PPIPE swap ctrl: swap=%s sms=%d", self.mode, self.sms)

    def note(self, key: str, n: int, nbytes: int, host_s: float) -> None:
        s = self.stats.setdefault(key, [0.0, 0.0, 0.0, 0.0])
        s[0] += 1
        s[1] += n
        s[2] += nbytes
        s[3] += host_s
        now = time.monotonic()
        if now - self.t_log >= _LOG_S:
            span, self.t_log = now - self.t_log, now
            stats, self.stats = self.stats, {}
            logger.info(
                "PPIPE swap (%.0f s): %s",
                span,
                "; ".join(
                    "%s calls %d desc %d %.2f GB host %.1f ms (%.3f ms/call)"
                    % (k, v[0], v[1], v[2] / 1e9, v[3] * 1e3, v[3] * 1e3 / max(v[0], 1))
                    for k, v in sorted(stats.items())
                ),
            )


_STATE: _State | None = None


def _state() -> _State:
    global _STATE
    if _STATE is None:
        _STATE = _State()
    return _STATE


def enabled() -> bool:
    """True when the env asks for the kernel path or an A/B control file."""
    st = _state()
    return st.mode == "kernel" or st.ctrl is not None


class PpipeSwap:
    """Drop-in for a handler's swap function: kernel or DMA per the current
    mode; DMA when the kernel cannot be used for this handler."""

    def __init__(self, base_fn, gpu_to_cpu: bool, kernel_ok: bool) -> None:
        self.base_fn = base_fn
        self.dir = "d2h" if gpu_to_cpu else "h2d"
        self.kernel_ok = kernel_ok
        st = _state()
        if not st.announced:
            st.announced = True
            logger.info(
                "PPIPE swap on: mode %s, %d programs, ctrl %s (kernel usable: %s)",
                st.mode,
                st.sms,
                st.ctrl or "off",
                kernel_ok,
            )

    def __call__(
        self,
        src_addrs: torch.Tensor,
        dst_addrs: torch.Tensor,
        sizes: torch.Tensor,
        is_src_access_order_any: bool = False,
    ) -> None:
        st = _state()
        st.refresh()
        n = int(src_addrs.numel())
        t0 = time.perf_counter()
        if st.mode == "kernel" and self.kernel_ok and n >= _MIN_N:
            _swap_blocks_kernel[(min(st.sms, n),)](
                src_addrs.to("cuda", non_blocking=True),
                dst_addrs.to("cuda", non_blocking=True),
                sizes.to("cuda", non_blocking=True),
                n,
                BYTES_PER_CHUNK=_BYTES_PER_CHUNK,
            )
            key = "kernel-" + self.dir
        else:
            self.base_fn(
                src_addrs,
                dst_addrs,
                sizes,
                is_src_access_order_any=is_src_access_order_any,
            )
            key = "dma-" + self.dir
        nbytes = int(sizes.sum()) if n else 0
        st.note(key, n, nbytes, time.perf_counter() - t0)


def wrap(base_fn, gpu_to_cpu: bool, host_memory_is_pinned: bool, page_sizes) -> object:
    """The handler's swap function: base_fn unchanged unless ppipe is enabled."""
    if not enabled():
        return base_fn
    from vllm.platforms import current_platform
    from vllm.triton_utils import HAS_TRITON

    kernel_ok = bool(
        HAS_TRITON
        and host_memory_is_pinned
        and current_platform.is_cuda()
        and page_sizes
        and all(s % 8 == 0 for s in page_sizes)
    )
    # The DMA fallback is the plain C++ op (the Triton small-page H2D fast path
    # of the stock selection, if chosen, is kept as base_fn).
    return PpipeSwap(base_fn if base_fn is not None else ops.swap_blocks_batch, gpu_to_cpu, kernel_ok)
