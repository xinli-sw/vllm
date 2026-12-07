# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM-5.3 gvrfix host side: FlashInfer gvr2's decode varlen entry with the
SPLIT-form retry ladder (device code: ``gvr2_main.py``).

``run_varlen_ladder`` is a drop-in for the call vLLM's indexer makes
(``flashinfer.topk_varlen.kernels.gvr2_topk_host.run_varlen(logits, None,
row_ends, out, next_n=1, compress_ratio=1, max_seq_len=width, top_k=k)``):
where FlashInfer 0.7.4 would launch its streaming ``main`` family in SPLIT
form (<= 32 rows over long rows: R = 148 // rows CTAs per row, one attempt),
it launches the vendored kernel with the ladder instead; every other shape
goes to the stock entry unchanged.

Vendored verbatim from FlashInfer 0.7.4
``flashinfer/topk_varlen/kernels/gvr2_topk_host.py`` (itself a port of
TensorRT-LLM's ``gvr_topk_decode_self_sampling_host.py``): ``_big_regime``,
``route_streaming`` and the main-family half of ``_varlen_launcher``
(launch scalars). The dispatch decision itself is FlashInfer's own ``route``.
"""

from __future__ import annotations

import functools
import math
import os
import threading

import torch

from . import gvr2_main as dev

SNB = 256
_DECODE_PDL = True


# ---------------------------------------------------------------------------
# vendored verbatim (FlashInfer 0.7.4 gvr2_topk_host.py)
# ---------------------------------------------------------------------------
def _big_regime(b: int, R: int, n4: int) -> bool:
    return b * R <= 148 and not (R == 1 and b >= 75 and n4 <= 16384)


def route_streaming(
    b: int, n: int, npad: int, k: int, force_main: bool = False
) -> dict[str, object]:
    if b < 1:
        raise RuntimeError(f"route_streaming requires b >= 1, got {b}")
    R = 1
    if b <= 32:
        r1 = max(148 // b, 1)
        r2 = max(((n >> 2) + 1023) // 1024, 1)
        R = max(min(r1, r2), 1)
    elif b <= 74 and (n >> 2) >= 16384 and k <= 1024:
        R = 2
    useclus = False
    if not force_main and 2 <= R <= 8 and k <= 1024:
        p2 = 1
        while (p2 << 1) <= R:
            p2 <<= 1
        if p2 == 8 and b > 15:
            p2 = 4
        R = p2
        useclus = True
    big = _big_regime(b, R, n >> 2)
    scap = (16384 if R == 1 else 8192) if big else (8192 if k > 1024 else 4096)
    cmp_ = (4096 if k > 1024 else 2048) if big else 1024
    aim = (
        ((4 * k if k >= 1024 else 2 * k) if R == 1 else 2 * k)
        if big
        else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    )
    r_ = int(0.5 + math.sqrt(float(6 * n)))
    if r_ > aim:
        aim = r_
    sfac = (32 if R == 2 else (48 if k > 1024 else 16)) if R > 1 else (64 if k >= 1024 else 32)
    amin = 3 * k if R == 2 else (7 * k) // 2
    if R > 1 and aim < amin:
        aim = amin
    if aim > (scap >> 1):
        aim = scap >> 1
    if aim < k:
        aim = k
    n4s = n >> 2
    smp, ss2, tgt, tgt2 = 0, 1, 0, 0
    small_dense = (k > 1024) and (not big) and n <= scap and n > 2 * k
    if (n > scap or small_dense) and n4s >= 4:
        sel = min(max(sfac * n // aim, 256), n // 2)
        pairs = min(max(sel >> 3, 1), max(n4s >> 1, 1))
        half = max(n4s >> 1, 1)
        ss2 = max(half // pairs, 1)
        smp = max(half // ss2, 1)
        tgt = max((aim * (smp * 8)) // n, 1)
        tgt2 = max((k * (smp * 8)) // n, 1)
    q_ = (n4s + R - 1) // R
    if useclus:
        raise RuntimeError("route_streaming: the clus family is not vendored (force_main only)")
    smem_main = (scap + 4) * (8 if (R > 1 or b <= 296) else 4) + (cmp_ + 1) * 8

    def _main(blk_, minb_, u_, split_):
        kpt = 1 if k <= blk_ else (2 if k <= 2 * blk_ else (4 if k <= 4 * blk_ else 8))
        tshg = bool(split_) and b > 15 and k <= 1024 and (n >> 2) <= 32768
        return {
            "kernel": "main",
            "tpl": (blk_, u_, minb_, SNB, kpt, split_, tshg),
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,
                "SCAP_": scap,
                "CMP_": cmp_,
                "R": R,
                "SMP": smp,
                "TGT": tgt,
                "Q": q_,
                "SS2": ss2,
                "TGT2": tgt2,
            },
            "grid": (R, b),
            "cluster": 1,
            "block": blk_,
            "smem": smem_main,
            "ws": True,
        }

    if big:
        per = q_ >> 10
        u_ = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        return _main(1024, 1, u_, R > 1)
    if b <= 296:
        return _main(512, 2, 8, False)
    return _main(256, 4, 8, False)


# ---------------------------------------------------------------------------
# device facts (per current device)
# ---------------------------------------------------------------------------
_SM_COUNT: dict[int, int] = {}


def _sm_count() -> int:
    d = torch.cuda.current_device()
    v = _SM_COUNT.get(d)
    if v is None:
        v = _SM_COUNT[d] = int(torch.cuda.get_device_properties(d).multi_processor_count)
    return v


def _arch_token() -> str:
    env = os.environ.get("CUTE_DSL_ARCH")
    if env:
        return env
    major, minor = torch.cuda.get_device_capability()
    return f"sm{major}{minor}"


# ---------------------------------------------------------------------------
# htd (2026-11-26): the SPLIT form with R = 2 CTAs per row at 33-74 decode rows
# ---------------------------------------------------------------------------
# Upstream routes 33-74 rows at k > 1024 to the UNSPLIT streaming form (one CTA per row; route():
# R = 2 only for k <= 1024), so a call costs its longest row's single-CTA scan. At HT DEP16 L16
# (64 rows = 16 requests x 4 MTP verify rows, decode-time contexts up to ~615K keys) that is
# 43.6 us per call in situ x 22 calls per step. With R = 2 (b * R <= 148: one wave, the
# "big" regime, every CTA of a row co-resident) each CTA scans half of its row; the gvrfix ladder
# keeps the SPLIT form exact (count-crossing selection; retries / whole-row fallback otherwise).
# One GB300, 64 rows at the HT decode-time context mix, CUDA graph (topk_r2.py): 57.5 -> 41.1 us
# with L2 flushed, 38.3 -> 30.0 us warm, every row's set identical to torch.topk; R = 3-16 are no
# faster (two-per-SM or multi-wave configs; per-row fixed costs dominate).
# VLLM_GLM53_GVRFIX_R2: 0 (default) | 1 | ab (lock-step A/B: arm 0 unsplit, arm 1 R = 2; the
# target model's FULL graphs are captured per arm).
_R2_ENV = "VLLM_GLM53_GVRFIX_R2"
_R2_FEATURE = "gvrfix_r2"
_R2_MIN_ROWS = 33
_R2_MAX_ROWS = 74


@functools.cache
def r2_mode() -> str:
    mode = os.environ.get(_R2_ENV, "0").strip().lower()
    return mode if mode in ("0", "1", "ab") else "0"


def register_ab() -> None:
    """Register the R = 2 lock-step A/B feature (model construction, before capture)."""
    if r2_mode() != "ab":
        return
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        return
    ab = get_lockstep_ab()
    if ab is None:
        return
    ab.register(_R2_FEATURE, target_graphs=True)


def _r2_on() -> bool:
    mode = r2_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def _r2_applies(b: int, k: int) -> bool:
    return k > 1024 and _R2_MIN_ROWS <= b <= min(_R2_MAX_ROWS, dev.LAD_MAXROWS)


_R2_SEEN: set[tuple[str, bool, int]] = set()


def _r2_engaged(num_rows: int) -> None:
    """One 'engaged' log line per process (= DP rank), CUDA-graph runtime mode
    (FULL / PIECEWISE / NONE), capture-or-run and row count, so exactness probes and
    cold boots can show that the R = 2 SPLIT form ran (FULL graphs replay without
    Python: their line is the capture line)."""
    capturing = torch.cuda.is_current_stream_capturing()
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        mode = (
            get_forward_context().cudagraph_runtime_mode.name
            if is_forward_context_available()
            else "no-ctx"
        )
    except Exception:  # noqa: BLE001
        mode = "?"
    key = (mode, capturing, num_rows)
    if key in _R2_SEEN:
        return
    _R2_SEEN.add(key)
    from vllm.logger import init_logger

    init_logger(__name__).info(
        "gvrfix R2: engaged (%s %s; %d rows; R = 2 SPLIT form)",
        mode,
        "capture" if capturing else "run",
        num_rows,
    )


def route_split_r2(b: int, n: int, npad: int, k: int) -> dict[str, object]:
    """route_streaming's SPLIT-main plan with R = 2 forced (33 <= b <= 74, so b * R <= 148: the big
    regime). Same parameter rules as route_streaming at R = 2."""
    R = 2
    big = _big_regime(b, R, n >> 2)
    assert big, (b, n)
    scap, cmp_ = 8192, (4096 if k > 1024 else 2048)
    aim = 2 * k
    r_ = int(0.5 + math.sqrt(float(6 * n)))
    if r_ > aim:
        aim = r_
    sfac = 32
    amin = 3 * k
    if aim < amin:
        aim = amin
    if aim > (scap >> 1):
        aim = scap >> 1
    if aim < k:
        aim = k
    n4s = n >> 2
    smp, ss2, tgt, tgt2 = 0, 1, 0, 0
    if n > scap and n4s >= 4:
        sel = min(max(sfac * n // aim, 256), n // 2)
        pairs = min(max(sel >> 3, 1), max(n4s >> 1, 1))
        half = max(n4s >> 1, 1)
        ss2 = max(half // pairs, 1)
        smp = max(half // ss2, 1)
        tgt = max((aim * (smp * 8)) // n, 1)
        tgt2 = max((k * (smp * 8)) // n, 1)
    q_ = (n4s + R - 1) // R
    per = q_ >> 10
    u_ = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
    kpt = 1 if k <= 1024 else (2 if k <= 2048 else (4 if k <= 4096 else 8))
    return {
        "kernel": "main",
        "tpl": (1024, u_, 1, SNB, kpt, True, False),
        "rt": {"n": n, "npad": npad, "k": k, "SCAP_": scap, "CMP_": cmp_, "R": R, "SMP": smp,
               "TGT": tgt, "Q": q_, "SS2": ss2, "TGT2": tgt2},
        "grid": (R, b),
        "cluster": 1,
        "block": 1024,
        "smem": (scap + 4) * 8 + (cmp_ + 1) * 8,
        "ws": True,
    }


# ---------------------------------------------------------------------------
# ladder workspace: one zeroed slab per (device, stream), eager-only
# (the kernel leaves the arrival words and cursors zeroed and keeps the row
# epochs itself, so one zero fill lasts the slab's lifetime)
# ---------------------------------------------------------------------------
_WS: dict[tuple[int, int], torch.Tensor] = {}
_WS_MU = threading.Lock()


def _ws_key(d: int) -> tuple[int, int]:
    return (d, torch.cuda.current_stream(d).cuda_stream)


def workspace(ref: torch.Tensor) -> torch.Tensor:
    d = ref.get_device()
    key = _ws_key(d)
    ws = _WS.get(key)
    if ws is not None:
        return ws
    with _WS_MU:
        ws = _WS.get(key)
        if ws is not None:
            return ws
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "glm53 gvrfix: no ladder workspace for this stream yet; run one eager "
                "call (warmup_ladder) on the capturing stream before CUDA-graph capture"
            )
        buf = torch.zeros(dev.LAD_WS_BYTES, dtype=torch.uint8, device=ref.device)
        ws = buf.view(torch.int32)
        _WS[key] = ws
        _maybe_start_stats_logger()
        return ws


def ladder_stats(device: int | None = None, reset: bool = False) -> list[int]:
    """Sum of the ladder counters over this process's workspaces on `device`:
    [closed at attempt 0, 1, 2, 3, whole-row path, staged narrowing,
    abandoned, slab overflow, late waiter, waiter timeouts, longest wait (cycles,
    max over slabs)]. Synchronous (a small D2H copy per slab)."""
    d = torch.cuda.current_device() if device is None else int(device)
    tot = [0] * 11
    for (dd, _), ws in list(_WS.items()):
        if dd != d:
            continue
        b = ws.view(torch.uint8)[dev.LAD_STATS_OFF : dev.LAD_STATS_OFF + 8 * 11]
        vals = b.view(torch.int64).tolist()
        tot = [a + v for a, v in zip(tot[:10], vals[:10])] + [max(tot[10], vals[10])]
        if reset:
            b.zero_()
    return tot


_STATS_THREAD: threading.Thread | None = None


def _maybe_start_stats_logger() -> None:
    """VLLM_GLM53_GVRFIX_STATS_S=<seconds>: log the counters periodically from a
    background thread. The first read waits VLLM_GLM53_GVRFIX_STATS_DELAY_S
    (default 900 s) after the slab's creation, so no CUDA call of this thread
    can land inside the engine's CUDA-graph capture; the copy runs on its own
    stream. Diagnostics only."""
    global _STATS_THREAD
    period = os.environ.get("VLLM_GLM53_GVRFIX_STATS_S", "")
    if not period or _STATS_THREAD is not None:
        return
    try:
        sec = float(period)
        delay = float(os.environ.get("VLLM_GLM53_GVRFIX_STATS_DELAY_S", "900"))
    except ValueError:
        return
    if sec <= 0:
        return
    import time

    from vllm.logger import init_logger

    logger = init_logger(__name__)
    device = torch.cuda.current_device()

    def _loop() -> None:
        time.sleep(delay)
        torch.cuda.set_device(device)
        side = torch.cuda.Stream(device)
        while True:
            try:
                with torch.cuda.stream(side):
                    s = ladder_stats(device)
                logger.info(
                    "GLM-5.3 gvrfix ladder rows closed: att0 %d att1 %d att2 %d att3 %d | "
                    "whole-row %d staged-narrow %d abandoned %d overflow %d late %d "
                    "timeouts %d max-wait-cycles %d",
                    *s,
                )
            except Exception as e:  # noqa: BLE001 - diagnostics only
                logger.warning("gvrfix stats logger: %s", e)
                return
            time.sleep(sec)

    _STATS_THREAD = threading.Thread(target=_loop, name="gvrfix-stats", daemon=True)
    _STATS_THREAD.start()


# ---------------------------------------------------------------------------
# launcher: the vendored SPLIT-main engine with the ladder, else None
# ---------------------------------------------------------------------------
_LAUNCHERS: dict[tuple, object] = {}


def ladder_plan(num_rows: int, npad: int, k: int, n_env: int, r2: bool = False) -> dict | None:
    """The SPLIT-main plan FlashInfer 0.7.4's varlen dispatch would launch for
    this hint-free decode shape (next_n 1, compress ratio 1), or None when it
    picks any other family (then the stock entry runs). r2 (htd): an unsplit
    plan at 33-74 rows with k > 1024 becomes the R = 2 SPLIT plan."""
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import route

    n_kernel = min(n_env, npad)
    n_route = max(n_kernel, k + 1)
    if route(num_rows, n_route, npad, k, sms=_sm_count())["kernel"] not in ("main",):
        return None
    plan = route_streaming(num_rows, n_route, npad, k, force_main=True)
    if not plan["tpl"][5] and r2 and _r2_applies(num_rows, k) and _sm_count() >= 2 * num_rows:
        plan = route_split_r2(num_rows, n_route, npad, k)
    if not plan["tpl"][5] or num_rows > dev.LAD_MAXROWS:
        return None  # unsplit (one CTA per row: upstream already has its ladder)
    return plan


def _launcher(num_rows: int, npad: int, k: int, n_env: int, r2: bool = False):
    r2 = bool(r2) and _r2_applies(num_rows, k)
    key = (num_rows, npad, k, n_env, _arch_token(), _sm_count(), r2)
    hit = _LAUNCHERS.get(key)
    if hit is not None or key in _LAUNCHERS:
        return hit
    plan = ladder_plan(num_rows, npad, k, n_env, r2=r2)
    if plan is None:
        _LAUNCHERS[key] = None
        return None
    n_kernel = min(n_env, npad)
    n_route = max(n_kernel, k + 1)
    tpl = tuple(plan["tpl"])
    rt = plan["rt"]
    r_const = rt["R"]
    dbg = 0
    lad = not (dbg & 4)
    fn = dev.get_compiled(
        tpl[:6] + (False,) + (1, 0, r_const),
        hint_free=True,
        pdl=_DECODE_PDL,
        ladder=lad,
        gcap=dev.LAD_GCAP if lad else dev.GCAP,
        dbg=dbg & 27 if lad else 0,
    )
    big = _big_regime(num_rows, r_const, n_route >> 2)
    aim_base = (
        ((4 * k if k >= 1024 else 2 * k) if r_const == 1 else 2 * k)
        if big
        else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    )
    sfac = (
        (32 if r_const == 2 else (48 if k > 1024 else 16))
        if r_const > 1
        else (64 if k >= 1024 else 32)
    )
    amin = 3 * k if r_const == 2 else (7 * k) // 2
    sd_en = 1 if (k > 1024 and not big) else 0
    tsh_en = 1 if (tpl[5] and k <= 1024) else 0
    pre = (n_kernel, npad, k, rt["SCAP_"], rt["CMP_"], r_const, 0, 0, 0, 0, 0)
    tail = (aim_base, sfac, amin, sd_en, tsh_en)
    lc = (fn, pre, tail, r_const)
    _LAUNCHERS[key] = lc
    return lc


def _logits_view(logits: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Stock run_varlen's (base, row stride) widening of a row-major view."""
    num_rows = logits.shape[0]
    if logits.stride(1) != 1:
        raise RuntimeError("logits inner stride must be 1")
    if num_rows > 1 and logits.stride(0) < logits.shape[1]:
        raise RuntimeError("logits rows overlap (stride(0) < shape[1])")
    npad = logits.stride(0) if num_rows > 1 else logits.shape[1]
    lg = logits
    if not logits.is_contiguous():
        need = logits.storage_offset() + num_rows * npad
        if logits.untyped_storage().size() // 4 < need:
            raise RuntimeError("logits view storage too small to widen to its row stride")
        lg = logits.as_strided((num_rows, npad), (npad, 1), logits.storage_offset())
    if npad & 3:
        raise RuntimeError(f"npad (logits row stride) must be a multiple of 4, got {npad}")
    if lg.data_ptr() & 15:
        raise RuntimeError("logits base must be 16-byte aligned")
    return lg, npad


def run_varlen_ladder(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    top_k: int,
    max_seq_len: int,
) -> bool:
    """Exact top-k of each row's first kv_lens[r] logits into indices[r]
    (identity + -1 tail for rows of <= top_k), the contract of the stock
    hint-free run_varlen call. Returns True when the ladder engine ran, False
    when the shape went to the stock entry."""
    num_rows = logits.shape[0]
    if num_rows == 0:
        return False
    if logits.dtype is not torch.float32 or indices.dtype is not torch.int32:
        raise RuntimeError("logits must be float32 and indices int32")
    if kv_lens.dtype is not torch.int32 or kv_lens.dim() != 1 or kv_lens.shape[0] != num_rows:
        raise RuntimeError("kv_lens must be int32 [num_rows]")
    lg, npad = _logits_view(logits)
    k = int(top_k)
    n_env = min(max(int(max_seq_len), 1), npad)
    lc = None
    if indices.is_contiguous() and indices.shape[1] == k and indices.data_ptr() % 16 == 0:
        lc = _launcher(num_rows, npad, k, n_env, r2=_r2_on())
    if lc is None:
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen

        run_varlen(
            logits, None, kv_lens, indices, next_n=1, compress_ratio=1,
            max_seq_len=max_seq_len, top_k=k,
        )
        return False
    fn, pre, tail, _ = lc
    ws = workspace(logits)
    # hint-free: the pre_idx ABI slot is never read; pass the output buffer
    fn(lg, indices, indices, ws, *pre, kv_lens.contiguous(), *tail)
    if lc[3] == 2 and num_rows >= _R2_MIN_ROWS:  # the R = 2 SPLIT form (htd)
        _r2_engaged(num_rows)
    return True


_WARMED: set[tuple] = set()


def warmup_ladder(
    top_k: int, max_seq_len: int, num_rows_list, row_stride: int | None = None
) -> list[int]:
    """Compile + run once eagerly (DSL first-call init, the workspace of the
    current stream) every ladder engine of the requested row counts. Returns
    the row counts that take the ladder."""
    dev_idx = torch.cuda.current_device()
    k = int(top_k)
    n_env = max(1, int(max_seq_len))
    npad = (n_env + 63) // 64 * 64 if row_stride is None else int(row_stride)
    n_env = min(n_env, npad)
    rows = sorted({int(r) for r in num_rows_list if 1 <= int(r) <= dev.LAD_MAXROWS})
    out = []
    engines = {}
    for r2 in (False, True) if r2_mode() != "0" else (False,):
        for r in rows:
            lc = _launcher(r, npad, k, n_env, r2=r2)
            if lc is None:
                continue
            if r not in out:
                out.append(r)
            engines.setdefault(id(lc[0]), (r, r2))
    key = (dev_idx, k, n_env, npad, tuple(out), torch.cuda.current_stream().cuda_stream)
    if key in _WARMED or not out:
        return out
    rmax = max(r for r, _ in engines.values())
    x = torch.randn((rmax, npad), dtype=torch.float32, device=f"cuda:{dev_idx}")
    kv = torch.full((rmax,), n_env, dtype=torch.int32, device=x.device)
    idx = torch.empty((rmax, k), dtype=torch.int32, device=x.device)
    for r, r2 in sorted(engines.values()):
        if r2:  # the R = 2 engine (htd): run it directly, whatever the lock-step arm
            fn, pre, tail, _ = _launcher(r, npad, k, n_env, r2=True)
            fn(x[:r], idx[:r], idx[:r], workspace(x), *pre, kv[:r], *tail)
        else:
            run_varlen_ladder(x[:r], kv[:r], idx[:r], k, n_env)
    torch.cuda.synchronize()
    del x, kv, idx
    _WARMED.add(key)
    return out
