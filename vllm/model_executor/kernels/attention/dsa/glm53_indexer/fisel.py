# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Portions derived from FlashInfer 0.7.4
# (flashinfer/experimental/attn_scores/kernels/selective_topk/prefill/api.py),
# Copyright (c) 2026 by FlashInfer team, licensed under the Apache License, Version 2.0.
"""GLM-5.3 pidx5: FlashInfer's selective prefill MQA top-k on the fused prefill indexer path.

VLLM_GLM53_INDEXER=fisel routes the fused prefill indexer call (FP8 Q [rows, 32, 128], FP8 K [keys, 128] with FP32
per-key scales, FP32 head weights, per-row [start, end) key ranges, top-2048) to FlashInfer 0.7.4's four-launch
selective top-k (CuTe DSL, JIT; in the stock nightly container): K1 samples per-row thresholds, K2 runs the FP8 MMA
scan and keeps the keys above them, K3 selects the exact top-2048 from those candidates, K4 recovers rows whose
thresholds failed with an exact dense pass. QK dots accumulate in FP32 and the 32 heads reduce in four FP32 FMA chains,
so the selection is the exact top-2048 of FP32 logits up to ties at the k-th score (0 rows outside the
3e-5 tie envelope on 27.8K checked rows; within 2.4e-7 of the exact k-th score).

The constructor of upstream's prefill ThrowawayTopK is vendored for the one configuration this path serves (FP8 with
FP32 key scales, 32 heads, D128, top-2048, FP32 logits, compression 1). The kernels, their compile functions and every
policy flag are upstream's, with two changes:
  1. The candidate arena width is pinned at upstream's cap for 32 heads (18 x top-k = 36,864 per row). Upstream sizes
     it from the key count (3/16 of the keys), and the width is part of the K2 / K3 compile keys, so every ~1.4K keys
     of chunk length recompiled two kernels (1.5-2.5 s each). The cap is the largest width upstream uses, so no row
     has less candidate room than upstream gives it.
  2. Every buffer is a view of one persistent per-device workspace sized for VLLM_GLM53_IX_MAX_ROWS rows (default
     16384: 4.85 GB at the default width). warmup() compiles every policy class the fused path can reach (keys >= 64K,
     rows <= 16384) at load, so no serving step compiles; by default (VLLM_GLM53_IX_FISEL_ALLOC=lazy) it then frees
     the workspace before the memory profile and the first serving call allocates it from the memory that
     gpu_memory_utilization withholds from the KV cache (guarded: fusedb if too little is free), so the KV pool does
     not shrink; VLLM_GLM53_IX_FISEL_ALLOC=load keeps it allocated and counted (P KV pool -4.5%).
Upstream writes absolute key indices; vLLM's convention (top_k_per_row_prefill) is row-relative, so rows whose start is
not 0 are shifted in place by one small Triton kernel (rows starting at key 0 cost nothing).

Knobs (read per call): VLLM_GLM53_IX_FISEL_MATH relu_fast (default; (x + |x|) with 0.5 w, exact) | relu_strict,
VLLM_GLM53_IX_FISEL_PDL 1 (default) | 0. prefill() returns False when a call is outside the supported range (the caller
then runs the shipped fusedb path).
"""

from __future__ import annotations

import os
import time

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

TOPK = 2048
HEADS = 32
HEAD_DIM = 128
QTILE = 128 // HEADS  # recovery query tile (rows)
CAND_COLS = 18 * TOPK  # upstream's cap for H32 (min(cols, 18 * top_k, ...)); pinned (see module doc)


def _cand_cols() -> int:
    """Pinned candidate width per row (VLLM_GLM53_IX_FISEL_CAND, multiple of 256, 4096..36864; default upstream's cap
    36864). The workspace is rows x (width + 8) x 8 B: 4.83 GB at 16384 rows for 36864, 3.22 GB for 24576. Rows with
    more candidates than the width take upstream's exact K4 recovery (slower, same selection). pidx5 captures: max
    23,011 per row (28 of 380K rows above 16K)."""
    v = int(os.environ.get("VLLM_GLM53_IX_FISEL_CAND", str(CAND_COLS)))
    return max(4096, min(CAND_COLS, v // 256 * 256))
RECOVERY_WORDS = 32 * TOPK + 8
SAMPLE_COLS = 288
MAX_KEYS = 1 << 20  # fused path limit (FUSED_MQA_TOPK_MAX_KEYS); upstream accepts 1..1M keys
MIN_KEYS = 32 * TOPK  # the fused top-2048 path only runs chunks whose longest row sees >= 64K keys
CAPACITY = 24 * TOPK  # upstream's default `capacity`
FLASHINFER_VERSION = "0.7.4"

_WS: dict = {}
_SUPPORTED: dict = {}
_LOGGED: set = set()


def _ceil(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def supported(device: torch.device | None = None) -> bool:
    """FlashInfer 0.7.4 (the vendored constructor's version) with CuTe DSL, on SM100 / SM103."""
    idx = (device.index if device is not None and device.index is not None
           else torch.cuda.current_device())
    ok = _SUPPORTED.get(idx)
    if ok is None:
        why = ""
        try:
            import flashinfer

            ver = getattr(flashinfer, "__version__", "?")
            if ver != FLASHINFER_VERSION and os.environ.get("VLLM_GLM53_IX_FISEL_ANY_VERSION", "0") != "1":
                why = f"flashinfer {ver} != {FLASHINFER_VERSION}"
            else:
                from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (  # noqa: F401
                    crossing_precounted, crossing_precounted_mxfp4, queue_recovery_compile, safe_filter_compile,
                    upper_compile)
            if not why and torch.cuda.get_device_capability(idx) not in ((10, 0), (10, 3)):
                why = f"capability {torch.cuda.get_device_capability(idx)}"
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
        ok = not why
        _SUPPORTED[idx] = ok
        if not ok:
            logger.warning("glm53_indexer fisel unavailable (%s): the fused calls take fusedb", why)
    return ok


def _max_rows() -> int:
    return int(os.environ.get("VLLM_GLM53_IX_MAX_ROWS", "16384"))


def _alloc_mode() -> str:
    """VLLM_GLM53_IX_FISEL_ALLOC: lazy (default) = the load-time warm-up frees its workspace before the memory profile
    and the first serving call allocates it from the memory gpu_memory_utilization withholds from the KV cache (the
    torch cap the extensible KV cache sets covers that free memory), so the KV pool is unchanged; load = keep it
    allocated from the warm-up on (counted by the profile: P KV pool -4.5% at 4.85 GB)."""
    return "load" if os.environ.get("VLLM_GLM53_IX_FISEL_ALLOC", "lazy") == "load" else "lazy"


def _ws_bytes(mr: int, cand: int) -> int:
    rows = _ceil(mr, QTILE)
    cols = _ceil(MAX_KEYS, 256)
    sample_extent = (1 << (2048 - 1).bit_length()) * 2
    words = max(rows * (cand + 8), QTILE * (cols * 4 // 8 + RECOVERY_WORDS), rows * (sample_extent + 32) * 4 // 8)
    return words * 8 + rows * SAMPLE_COLS * 4 + (_ceil(mr, 32) + _ceil(mr, 8) * HEADS) * 4 + rows * 4 * 2 + 64


_ALLOC_FAILED: set = set()


def _workspace(device: torch.device, guard: bool = False) -> dict | None:
    """One persistent workspace per device for up to VLLM_GLM53_IX_MAX_ROWS rows and MAX_KEYS keys. With guard (the
    lazy first serving call), allocate only if the device keeps VLLM_GLM53_IX_FISEL_MIN_FREE_GB (default 4) free after
    it, else return None (the caller takes fusedb; logged once)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WS.get(idx)
    if ws is not None:
        return ws
    if idx in _ALLOC_FAILED:
        return None
    if guard:
        need = _ws_bytes(_max_rows(), _cand_cols())
        free, _ = torch.cuda.mem_get_info(idx)
        floor = float(os.environ.get("VLLM_GLM53_IX_FISEL_MIN_FREE_GB", "4")) * 2**30
        if free - need < floor:
            _ALLOC_FAILED.add(idx)
            logger.warning("glm53_indexer fisel: %.2f GiB free on cuda:%d, workspace needs %.2f GiB + %.1f GiB floor: "
                           "fused calls take fusedb", free / 2**30, idx, need / 2**30, floor / 2**30)
            return None
    mr = _max_rows()
    rows = _ceil(mr, QTILE)
    cols = _ceil(MAX_KEYS, 256)
    sample_extent = (1 << (2048 - 1).bit_length()) * 2  # largest sample target (2048)
    words = max(rows * (_cand_cols() + 8), QTILE * (cols * 4 // 8 + RECOVERY_WORDS),
                rows * (sample_extent + 32) * 4 // 8)
    dev = torch.device("cuda", idx)
    try:
        ws = _alloc_ws(dev, mr, rows, words)
    except torch.OutOfMemoryError:
        if not guard:
            raise
        _ALLOC_FAILED.add(idx)
        logger.warning("glm53_indexer fisel: workspace allocation failed on cuda:%d: fused calls take fusedb", idx)
        return None
    _WS[idx] = ws
    gb = sum(t.numel() * t.element_size() for t in ws.values() if isinstance(t, torch.Tensor)) / 1e9
    logger.info("glm53_indexer fisel: workspace %.2f GB on cuda:%d (%d rows, width %d)", gb, idx, mr, ws["cand_cols"])
    return ws


def _alloc_ws(dev: torch.device, mr: int, rows: int, words: int) -> dict:
    return dict(
        max_rows=mr,
        cand_cols=_cand_cols(),
        arena=torch.empty(words, dtype=torch.int64, device=dev),
        samples=torch.empty((rows, SAMPLE_COLS), dtype=torch.float32, device=dev),
        thresholds=torch.empty(_ceil(mr, 32) + _ceil(mr, 8) * HEADS, dtype=torch.float32, device=dev),
        counts=torch.empty(rows, dtype=torch.int32, device=dev),
        rcounters=torch.zeros(rows // QTILE, dtype=torch.int32, device=dev),
        rqueue=torch.zeros(rows // QTILE + 2, dtype=torch.int32, device=dev),
    )


class _Engine:
    """Upstream's prefill ThrowawayTopK constructor (FlashInfer 0.7.4) for FP8 / H32 / top-2048 / FP32 logits /
    compression 1, with the candidate width pinned and buffers carved from the persistent workspace."""

    def __init__(self, q, k, weights, starts, ends, k_scale, out, ws, math_mode, pdl):
        import cutlass
        from cutlass import testing
        from flashinfer.experimental.attn_scores.kernels.selective_topk.mqa_logits_util import KernelLaunch
        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.crossing_precounted import (
            compile_selector as compile_precounted_selector)
        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.crossing_precounted_mxfp4 import (
            compile_selector as compile_mxfp4_selector)
        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.queue_recovery_compile import (
            _compile_gemm)
        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.safe_filter_compile import (
            compile_filter)
        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.upper_compile import compile_sampler

        top_k, heads = TOPK, HEADS
        m, n = q.shape[0], k.shape[0]
        logits_dtype = torch.float32
        exhaustive = n <= 4 * top_k and n <= m
        capacity = CAPACITY
        qtile = QTILE
        rows, cols = _ceil(m, qtile), _ceil(n, 256)
        self.output = out
        counts = ws["counts"][:m]
        weight_offset = _ceil(m, 32)
        filter_rows = _ceil(m, 8)
        metadata_words = weight_offset + filter_rows * heads
        threshold_storage = ws["thresholds"][:metadata_words]
        thresholds = threshold_storage[:m]
        prepared_weights = threshold_storage[weight_offset:metadata_words]
        if filter_rows > m:
            prepared_weights.zero_()
        score_bytes = 4
        # pidx5: upstream's candidate width is min(cols, 18 * top_k, max(top_k, min(8 * top_k, cols / 2),
        # 3 * cols / 16)); pinned at its cap so the K2 / K3 compile keys do not follow the key count.
        candidate_cols = min(cols, ws["cand_cols"])  # fixed when the workspace was sized
        if n <= 4 * top_k:
            candidate_cols = cols
        words_per_recovery_row = cols * score_bytes // 8 + RECOVERY_WORDS
        sample_target = max(256, min(2048, (n * 4 + top_k - 1) // top_k))
        sample_extent = (1 << (sample_target - 1).bit_length()) * 2
        candidate_words = rows * (candidate_cols + 8)
        arena_words = max(candidate_words, qtile * words_per_recovery_row, rows * (sample_extent + 32) * score_bytes // 8)
        arena = ws["arena"][:arena_words]
        candidates = arena[:candidate_words].view(rows, candidate_cols + 8)
        recovery_rows = min(rows, arena_words // words_per_recovery_row // qtile * qtile)
        dense_words = recovery_rows * cols * score_bytes // 8
        dense = arena[:dense_words].view(logits_dtype).view(recovery_rows, cols)
        recovery_candidates = arena[dense_words:dense_words + recovery_rows * RECOVERY_WORDS].view(
            recovery_rows, RECOVERY_WORDS)
        sample_logits = arena.view(logits_dtype)[:rows * (sample_extent + 32)].view(rows, sample_extent + 32)
        upper_samples = ws["samples"][:rows]
        recovery_counters = ws["rcounters"][:rows // qtile]
        recovery_queue = ws["rqueue"][:rows // qtile + 2]
        # Fresh-construction state (upstream allocates these zeroed per engine).
        recovery_counters.zero_()
        recovery_queue.zero_()
        kb, qb = k.view(torch.uint8), q.view(torch.uint8)
        safe = math_mode == "relu_fast"
        gemm_inputs = (kb, k_scale, qb.reshape(-1, HEAD_DIM), weights.reshape(-1))
        filter_q = gemm_inputs[2]
        if filter_rows > m:
            filter_q = torch.cat((filter_q, torch.zeros(((filter_rows - m) * heads, HEAD_DIM), dtype=filter_q.dtype,
                                                        device=q.device)))
        filter_inputs = (kb, k_scale, filter_q, prepared_weights if safe else weights.reshape(-1))
        sample_candidates = upper_samples
        dtype = cutlass.Float32
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        tail = (starts, ends, threshold_storage, counts)
        scoring_tail = (starts, ends, threshold_storage, counts)
        sample_args = (*gemm_inputs, sample_logits, *scoring_tail, sample_candidates, out, recovery_queue, m,
                       kb.shape[0])
        filter_args = (*filter_inputs, dense, *scoring_tail, candidates, out, m, kb.shape[0])
        select_args = (candidates, counts, starts, ends, out, thresholds, upper_samples, recovery_queue)
        batch_tasks = recovery_rows // qtile
        recovery_args = (*gemm_inputs, dense, *tail, recovery_candidates, out, recovery_counters, recovery_queue,
                         upper_samples, m, kb.shape[0])

        def signature(args, dynamic):
            result = []
            for i, t in enumerate(args[:-2]):
                shape = (-1, *t.shape[1:])
                if i in dynamic:
                    shape = (-1, -1)
                result.append((t.dtype, shape))
            return tuple(result)

        sampler = compile_sampler(
            "fp8", top_k, capacity, dtype, sms, 6, signature(sample_args, ()), safe, 2,
            rank_sigma=(5.0 if m >= 8192 and 4 * top_k < n <= 8 * top_k else 0.0), count_override=0,
            glm_short_margin=False, glm_prepare_sf=False, fixed_samples=0, glm_short_quantile=False, heads=heads,
            qsa_weights=0, qsa_unit_scale=False, short_domain=(n <= 64 * top_k), dsv4=False, pro_common_domain=False,
            pdl=pdl, exhaustive=exhaustive, native_bf16=False, native_fp16=False)
        glm_kv_parts = 2 if n >= 32 * top_k else 1
        filt = compile_filter(
            "fp8", top_k, capacity, dtype, sms, signature(filter_args, (len(filter_args) - 9,)), safe, 8,
            q8192_glm_dual_kv=False,
            q8192_pair_queries=(m >= 8192 and ((32 * top_k <= n <= 128 * top_k) or (4 * top_k < n <= 8 * top_k))
                                and n % 128 == 0),
            q8192_flash_epi=False, glm_mx_tiny=False, packed_store_enabled=False, glm_prepare_sf=False,
            full_q_blocks=(m % 8 == 0), heads=heads, small_head_large_kv=(n >= 128 * top_k),
            dense_candidates=(n < 64 * top_k), qsa_weights=0, qsa_unit_scale=False,
            offsets32=(candidates.numel() < 2**31), glm_kv_parts=glm_kv_parts, glm_dual_kv=False,
            glm_short_tile=(n <= 16 * top_k), glm_mid_kv=False, dsv4=False,
            aligned_k=((n <= 16 * top_k or n >= 64 * top_k) and n % 128 == 0), dsv32_short=False,
            glm_integer_period=(32 if n >= 256 * top_k else 0), pdl=pdl, native_bf16=False, native_fp16=False,
            shared_kv_queries=False, shared_fp8_queries=False)
        if glm_kv_parts == 1:
            compile_selection = compile_precounted_selector
            policy = dict(candidate_cols=candidates.shape[1])
            if 16 * top_k <= n < 32 * top_k:
                policy["glm_mid_bins"] = True
            else:
                policy["glm_mid_bins"] = False
        else:
            compile_selection = compile_mxfp4_selector
            policy = dict(native_bf16=False, candidate_cols=candidates.shape[1],
                          offsets32=candidates.numel() < 2**31)
        selector = compile_selection(
            top_k, dtype, 15, tuple((t.dtype, t.ndim) for t in select_args), qtile, True, **policy,
            exhaustive=exhaustive, pro_short=False, compact=True, glm_short=False, exact_ties=False,
            wide_cache=(n >= 256 * top_k), pdl=pdl)
        tuning = dict(max_w_in_reg=heads, num_epi_subtiles=1, math_registers=208, store_registers=88,
                      max_umma_pipeline=True)
        recovery_splits = 16
        recovery = _compile_gemm(
            "fp8", "recover", top_k, capacity, False, dtype, min(sms // recovery_splits, batch_tasks) * recovery_splits,
            recovery_splits, 512, signature(recovery_args, (len(recovery_args) - 12, len(recovery_args) - 7)), safe,
            tuple(sorted(tuning.items())), heads=heads, glm_mid_idle=False, glm_short_recovery=False, pdl=pdl,
            native_bf16=False, native_fp16=False)
        self.stages = [
            KernelLaunch(sampler, testing.JitArguments(*sample_args), sample_logits),
            KernelLaunch(filt, testing.JitArguments(*filter_args), dense),
            KernelLaunch(selector, testing.JitArguments(*select_args), out),
            KernelLaunch(recovery, testing.JitArguments(*recovery_args), dense),
        ]
        self._keep = (filter_q, gemm_inputs)

    def run(self):
        for stage in self.stages:
            stage.run()
        return self.output


@triton.jit
def _abs_to_rel_kernel(out_ptr, starts_ptr, stride, K: tl.constexpr):
    row = tl.program_id(0)
    s = tl.load(starts_ptr + row)
    if s != 0:
        offs = tl.arange(0, K)
        ptr = out_ptr + row.to(tl.int64) * stride + offs
        v = tl.load(ptr)
        tl.store(ptr, tl.where(v >= 0, v - s, v))


def _abs_to_rel(out: torch.Tensor, starts: torch.Tensor) -> None:
    _abs_to_rel_kernel[(out.shape[0],)](out, starts, out.stride(0), K=out.shape[1])


def _math() -> str:
    m = os.environ.get("VLLM_GLM53_IX_FISEL_MATH", "relu_fast")
    return m if m in ("relu_fast", "relu_strict") else "relu_fast"


def _pdl() -> bool:
    return os.environ.get("VLLM_GLM53_IX_FISEL_PDL", "1") != "0"


def in_range(q, k, out) -> bool:
    m, n = q.shape[0], k.shape[0]
    return (0 < m <= _max_rows() and MIN_KEYS <= n <= MAX_KEYS and out.shape[1] == TOPK and q.shape[1] == HEADS
            and q.shape[2] == HEAD_DIM and q.dtype == torch.float8_e4m3fn and k.dtype == q.dtype)


def prefill(q, k, k_scale, weights, starts, ends, out) -> bool:
    """FlashInfer selective top-2048 for one fused prefill chunk; out gets row-relative indices (-1 padded).
    Returns False (nothing written) when the call is outside the supported range."""
    if not (in_range(q, k, out) and supported(q.device)) or torch.cuda.is_current_stream_capturing():
        return False
    if not (q.is_contiguous() and k.is_contiguous() and k_scale.is_contiguous() and weights.is_contiguous()
            and starts.is_contiguous() and ends.is_contiguous() and out.is_contiguous()):
        return False
    math, pdl = _math(), _pdl()
    if (math, pdl) not in _LOGGED:
        _LOGGED.add((math, pdl))
        logger.info("glm53_indexer fisel: FlashInfer selective prefill top-k (math=%s, pdl=%s)", math, pdl)
    ws = _workspace(q.device, guard=True)
    if ws is None or q.shape[0] > ws["max_rows"]:
        return False
    eng = _Engine(q, k, weights.reshape(q.shape[0], HEADS), starts, ends, k_scale.reshape(-1), out, ws, math, pdl)
    eng.run()
    _abs_to_rel(out, starts)
    return True


def warmup(device: torch.device | None = None, maths: tuple[str, ...] | None = None) -> dict:
    """Allocate the workspace and compile every policy class the fused path can reach (rows <= max rows, 64K-1M
    keys: row count >= 8192 or not, rows % 8, the key bands and 128-alignment), plus the index-shift kernel, by
    running each class once on synthetic inputs. Returns a summary."""
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not supported(device):
        return dict(ok=False)
    t0 = time.time()
    ws = _workspace(device)
    maths = maths or (_math(),)
    pdl = _pdl()
    mr = ws["max_rows"]
    ms = sorted({mr, mr - 1, min(mr, 4096), min(mr, 4096) - 1})
    ns = (98304, 98305, 196608, 196609, 262144, 262145, 393216, 393217, 786432, 786433)
    g = torch.Generator(device=device)
    g.manual_seed(0)
    nmax = max(ns)
    k = (torch.randn((nmax, HEAD_DIM), generator=g, device=device) * 0.5).to(torch.float8_e4m3fn)
    ks = torch.ones(nmax, dtype=torch.float32, device=device)
    q = (torch.randn((max(ms), HEADS, HEAD_DIM), generator=g, device=device) * 0.5).to(torch.float8_e4m3fn)
    w = torch.randn((max(ms), HEADS), generator=g, device=device) * 0.1
    out = torch.empty((max(ms), TOPK), dtype=torch.int32, device=device)
    runs = 0
    for math in maths:
        for m in ms:
            for n in ns:
                ends = torch.arange(n - m + 1, n + 1, dtype=torch.int32, device=device)
                starts = torch.zeros(m, dtype=torch.int32, device=device)
                eng = _Engine(q[:m], k[:n], w[:m], starts, ends, ks[:n], out[:m], ws, math, pdl)
                eng.run()
                runs += 1
                del eng
    starts = torch.ones(max(ms), dtype=torch.int32, device=device)
    _abs_to_rel(out, starts)
    torch.cuda.synchronize(device)
    del k, ks, q, w, out, starts, ends
    gb = sum(t.numel() * t.element_size() for t in ws.values() if isinstance(t, torch.Tensor)) / 1e9
    alloc = _alloc_mode()
    if alloc == "lazy":
        # Free it before the memory profile: the first serving call allocates it again (guarded).
        idx = device.index if device.index is not None else torch.cuda.current_device()
        _WS.pop(idx, None)
        del ws
    torch.cuda.empty_cache()
    dt = time.time() - t0
    logger.info("glm53_indexer fisel: warmed %d classes x %s in %.1f s (workspace %.2f GB, alloc %s)", runs, maths,
                dt, gb, alloc)
    return dict(ok=True, runs=runs, seconds=round(dt, 1), workspace_gb=round(gb, 2), maths=list(maths), alloc=alloc)
