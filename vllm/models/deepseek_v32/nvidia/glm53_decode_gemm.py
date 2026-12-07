# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 decode GEMMs on GB300 (SM103) at decode row counts up to 64.

At DP attention (TP1) or TP4 attention groups, a decode step runs every BF16
projection (MLA q_a/kv_a, q_b, o_proj, indexer wq_b/wk, shared expert, MTP
eh_proj) at 8-64 rows per rank, where the projections are weight-bandwidth
bound. cuBLAS picks 48-85% of the HBM roof there. This table routes each
`(N, K, M)` to the fastest FlashInfer CuTe DSL kernel measured on one GB300
(CUDA graph replay, weights cold in L2, a non-PDL kernel between calls as in
the decode step): the cluster split-K tcgen05 kernel (M <= 32), the warp
split-K kernel (M <= 32), the direct kernel, or TGV. An `(N, K, M)` without a
row stays on the stock path. Every kernel accumulates in FP32 and rounds to
BF16 once, as cuBLAS does; only the summation order differs.

`VLLM_GLM53_DECODE_GEMM`: `auto` (default) = on at TP 1 (DP attention, where it
is A/B'd at DEP4/DEP16 and GSM8K / long-context checked), off at TP > 1. MID
(DP4xTP4 K6, sequence-parallel MoE) is opt-in with `1`: -0.78 ms/step at L8 vs stock
GEMMs (A/B), GSM8K and long-context gates passed, just short of the -0.8 bar;
`1` on, `0` off, `ab` = lock-step in-server A/B against the stock path (needs
`vllm.v1.worker.gpu.lockstep_ab`).
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# (backend, tactic, pdl). Tactics: fi_splitk (mma_m, mma_n, split_k, ab_stages),
# fi_warp (output_tile, token_tile, k_tile, stages, b_loader_warps),
# fi_direct (block_size, outputs_per_block, rows_per_block), fi_tgv tactic id.
Entry = tuple[str, Any, bool]

# Measured rows: (N, K) -> {M: Entry or None}. A row serves every M from the
# previous measured M + 1 up to its own M when its tactic is valid there; None
# keeps that M range on the stock path (cuBLAS was as fast).
# GB300 (152 SMs), FlashInfer 0.7.4, nvidia-cutlass-dsl 4.8, CUDA 13.5; PDL launches
# only (the in-situ neighbours are PDL-chained), each (N, K) scored back to back
# (PDL predecessor: q_b, wq_b, o_proj, eh_proj) or after a non-PDL kernel
# (q_a/kv_a, indexer wk); v4 re-scores the PDL-predecessor shapes at M 16-64
# after a PDL Triton spacer (q_b stays on cuBLAS at M 17-64, o_proj and
# eh_proj take TGV, wq_b warp split-K). No shared-expert rows: it runs on the aux stream beside
# the routed experts (off the critical path), and in situ the FlashInfer
# kernels there were slower than cuBLAS (sh_down 11.3 vs 8.1 us) and took more SMs
# from the concurrent MoE path. v6 adds the TP4 (MID) fused q_b+wq_b row (8192, 2048)
# and moves q_b TP4 / wq_b at 49-64 rows to TGV t21 (MID, PDL spacer).
# v7 moved q_b TP4 / o_proj TP4 at 33-64 rows back to cuBLAS from per-call durations,
# which under PDL include the wait on the predecessor. v9 restores TGV: by
# exclusive critical-path time (end minus the previous kernel's end, MID profile,
# layers 3-75, ~6-8K calls) TGV wins: q_b TP4 4.35 vs 5.22 us, o_proj TP4 9.15 vs 10.27.
_SM103_DECODE_TABLE: dict[tuple[int, int], dict[int, Entry | None]] = {
    (160, 6144): {
        8: ('fi_direct', (192, 1, 8), True),
        16: ('fi_direct', (192, 2, 8), True),
        32: ('fi_warp', (16, 8, 256, 16, 2), True),
        48: None,
        64: None,
    },
    (2624, 6144): {
        8: ('fi_warp', (32, 8, 256, 10, 2), True),
        16: ('fi_warp', (32, 16, 256, 9, 2), True),
        32: ('fi_splitk', (64, 32, 3, 8), True),
        48: ('fi_tgv', 18, True),
        64: ('fi_tgv', 21, True),
    },
    (2784, 6144): {
        8: ('fi_warp', (32, 8, 256, 11, 2), True),
        16: ('fi_warp', (32, 16, 256, 9, 2), True),
        32: ('fi_splitk', (64, 32, 3, 8), True),
        48: ('fi_tgv', 18, True),
        64: ('fi_tgv', 21, True),
    },
    (4096, 2048): {
        8: ('fi_warp', (32, 8, 256, 8, 2), True),
        16: ('fi_warp', (32, 16, 256, 7, 2), True),
        32: ('fi_warp', (32, 16, 128, 7, 2), True),
        48: ('fi_tgv', 21, True),
        64: ('fi_tgv', 21, True),
    },
    (6144, 4096): {
        8: ('fi_warp', (16, 8, 256, 6, 2), True),
        16: ('fi_warp', (32, 16, 128, 8, 2), True),
        32: ('fi_tgv', 21, True),
        # t23 at 33-64 rows. v11 tried t21 (pair microbench 16.0 vs 19.8 us) but lost
        # in-situ: MID L8 A/B -0.621 vs -0.781 ms with t23 (gemm2 report 2f).
        48: ('fi_tgv', 23, True),
        64: ('fi_tgv', 23, True),
    },
    (6144, 12288): {
        8: ('fi_warp', (16, 8, 256, 6, 2), True),
        16: ('fi_tgv', 18, True),
        32: ('fi_tgv', 21, True),
        48: ('fi_tgv', 23, True),
        64: ('fi_tgv', 23, True),
    },
    (6144, 16384): {
        8: ('fi_splitk', (128, 8, 2, 6), True),
        16: ('fi_splitk', (64, 16, 2, 5), True),
        32: ('fi_tgv', 21, True),
        48: ('fi_tgv', 23, True),
        64: ('fi_tgv', 23, True),
    },
    (8192, 2048): {
        16: ('fi_warp', (32, 16, 128, 7, 1), True),
        32: None,
        48: ('fi_tgv', 23, True),
        64: ('fi_tgv', 23, True),
    },
    (16384, 2048): {
        8: ('fi_warp', (32, 8, 128, 5, 1), True),
        16: ('fi_warp', (32, 16, 128, 3, 2), True),
        32: None,
        48: None,
        64: None,
    },
    (20480, 2048): {
        8: ('fi_warp', (32, 8, 256, 2, 1), True),
        16: None,
        32: None,
        48: None,
        64: None,
    },
}

_FEATURE = "glm53_gemm"

# Rows 65-128 (MID L10-L18 at TP4), where the table above ends and cuBLAS runs. One GB300,
# cold weights, PDL spacer: q_b TP4 t23 3.85-4.20 vs cuBLAS 4.72-5.11
# us; q_b+wq_b t24 5.58-6.23 vs 7.34-7.68; o_proj TP4 t24 9.17-9.83 vs 9.61-10.02. Behind
# VLLM_GLM53_TABLE_EXT=0 (default) | 1 | ab until an in-situ A/B confirms it.
_SM103_DECODE_TABLE_EXT: dict[tuple[int, int], dict[int, Entry | None]] = {
    (4096, 2048): {128: ('fi_tgv', 23, True)},
    (8192, 2048): {128: ('fi_tgv', 24, True)},
    (6144, 4096): {128: ('fi_tgv', 24, True)},
}
_TABLE_EXT_FEATURE = "glm53_table_ext"


@functools.cache
def _table_ext_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_TABLE_EXT", "0").strip().lower()
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_TABLE_EXT_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 decode table rows 65-128: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _table_ext_shape_on(shape) -> bool:
    """VLLM_GLM53_TABLE_EXT_SHAPES = comma list of NxK weight shapes (e.g. 6144x4096 =
    o_proj TP4) that take the 65-128-row extension; unset = all of _SM103_DECODE_TABLE_EXT."""
    sel = os.environ.get("VLLM_GLM53_TABLE_EXT_SHAPES", "").strip()
    if not sel:
        return True
    return f"{shape[0]}x{shape[1]}" in {x.strip() for x in sel.split(",")}


def _table_ext_on() -> bool:
    mode = _table_ext_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1

# Shared-expert GEMMs (gate_up / down) run on the MoE aux stream beside the routed
# path. cuBLAS picks 128 CTAs at 255 regs x 256 threads and fills every SM's register
# file, which delays the routed chain's small kernels (dispatch, FC1/FC2): ~3.4-5 us
# per layer at DEP16 (fuse). The shared expert has ~95 us of slack, so run it on <= 64
# CTAs with the vendored cluster split-K kernel (FP32 accumulation, one BF16 rounding;
# split-K order only, Q2). (N, K) -> (mma_m, split_k): CTAs = N / mma_m * split_k.
_SHARED_CAP: dict[tuple[int, int], tuple[int, int]] = {
    (4096, 6144): (128, 1),  # TP1 gate_up: 32 CTAs (A/B vs 64: L8 -0.137 vs -0.039 ms)
    (6144, 2048): (128, 1),  # TP1 down: 48 CTAs
    (1024, 6144): (64, 4),  # TP4 gate_up: 16 x 4 = 64 CTAs
    (6144, 512): (128, 1),  # TP4 down: 48 CTAs
}
_SHARED_FEATURE = "glm53_shared_cap"
_SHARED_MAX_STAGES = 8


def shared_cap_mode() -> str:
    """VLLM_GLM53_SHARED_CAP: auto (default) = on wherever the decode table is active
    (A/B'd at DEP16 and MID, GSM8K-gated at DEP4 and MID), 1 on, 0 off, ab = lock-step
    A/B of this change alone (run with VLLM_GLM53_DECODE_GEMM=1)."""
    mode = os.environ.get("VLLM_GLM53_SHARED_CAP", "auto").strip().lower()
    if mode == "auto":
        return "1"
    return mode if mode in ("0", "1", "ab") else "0"


def _shared_cap_on() -> bool:
    mode = shared_cap_mode()
    if mode == "1":
        return True
    if mode != "ab":
        return False
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        return True
    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


@functools.cache
def _register_shared_ab() -> None:
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        return
    ab = get_lockstep_ab()
    if ab is None:
        return
    ab.register(_SHARED_FEATURE, target_graphs=True)
    logger.info("GLM-5.3 shared-expert capped GEMM: in-server lock-step A/B registered")


def _shared_plan(weight: torch.Tensor) -> dict[int, Entry] | None:
    cap = _SHARED_CAP.get(tuple(weight.shape))
    mod = _splitk_mod()
    if cap is None or mod is None or shared_cap_mode() == "0":
        return None
    n, k = weight.shape
    mma_m, split = cap
    # VLLM_GLM53_SHARED_CAP_SPLIT=<s>: override the gate_up split-K (CTAs = N / mma_m * s),
    # e.g. 1 -> 32 CTAs for TP1 gate_up and 16 for TP4 gate_up (fewer SMs, longer kernel).
    override = os.environ.get("VLLM_GLM53_SHARED_CAP_SPLIT", "").strip()
    if override and k == 6144:
        split = int(override)
    plan: dict[int, Entry] = {}
    for m in range(1, _BMM_MAX_M + 1):
        mma_n = next(t for t in (8, 16, 32, 48, 64) if t >= m)
        probe = mod.SplitKTactic(mma_m, mma_n, split, 1)
        stages = min(
            _SHARED_MAX_STAGES,
            max(1, k // 128 // split),  # K tiles per split rank
            mod._max_ab_stages_for(probe, mod._smem_capacity_bytes(weight.get_device())),
        )
        tactic = mod.SplitKTactic(mma_m, mma_n, split, stages)
        try:
            mod.validate_tactic(tactic, m, n, k)
        except ValueError:
            continue
        plan[m] = ("vsplitk", tactic, True)
    if plan and shared_cap_mode() == "ab":
        _register_shared_ab()
    return plan or None


def requested_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_DECODE_GEMM", "auto").strip().lower()
    if mode == "auto":
        return "1" if _auto_on() else "0"
    return mode if mode in ("0", "1", "ab") else "0"


def _auto_on() -> bool:
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        return get_tensor_model_parallel_world_size() == 1
    except Exception:  # model parallel groups not initialized
        return False


def _table() -> dict[tuple[int, int], dict[int, Entry]] | None:
    if requested_mode() == "0":
        return None
    if not current_platform.is_device_capability((10, 3)):
        return None
    return _SM103_DECODE_TABLE


@functools.cache
def _fi() -> dict[str, Any] | None:
    try:
        from flashinfer.gemm.kernels import dense_bf16_gemm_direct as direct
        from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as splitk
        from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp
        from flashinfer.gemm.kernels import tgv_gemm_cute_ext as tgv
    except Exception as e:  # pragma: no cover - depends on the installed FlashInfer
        logger.warning("GLM-5.3 decode GEMM table disabled: FlashInfer kernels: %s", e)
        return None
    return dict(splitk=splitk, warp=warp, direct=direct, tgv=tgv)


def _valid(entry: Entry, m: int, n: int, k: int) -> bool:
    """Whether the FlashInfer kernel of the entry accepts this exact shape."""
    fi = _fi()
    if fi is None:
        return False
    backend, tactic, _ = entry
    try:
        if backend == "fi_splitk":
            fi["splitk"].validate_tactic(fi["splitk"].SplitKTactic(*tactic), m, n, k)
        elif backend == "fi_warp":
            fi["warp"].validate_tactic(fi["warp"].WarpSplitKTactic(*tactic), m, n, k)
        elif backend == "fi_direct":
            fi["direct"].validate_tactic(fi["direct"].DirectTactic(*tactic), m, n, k)
        elif backend == "fi_tgv":
            return 0 <= int(tactic) < fi["tgv"]._TGV_CUTE_EXT_FIRST_SM107_TACTIC
        else:
            return False
    except (TypeError, ValueError):
        return False
    return True


def build_plan(weight: torch.Tensor | None) -> dict[int, Entry] | None:
    """Per-M plan (M = 1..max measured M) for a BF16 weight, or None."""
    table = _table()
    if table is None or weight is None or weight.dim() != 2:
        return None
    if weight.dtype != torch.bfloat16:
        return None
    if tuple(weight.shape) in _SHARED_CAP:
        return _shared_plan(weight)
    rows = table.get(tuple(weight.shape))
    if not rows or _fi() is None:
        return None
    _htproj_mode()  # register the HTPROJ lock-step feature before graph capture
    if os.environ.get("VLLM_GLM53_TABLE_EXT", "0").strip().lower() in ("1", "ab") and _table_ext_shape_on(weight.shape):
        rows = {**rows, **_SM103_DECODE_TABLE_EXT.get(tuple(weight.shape), {})}
    plan: dict[int, Entry] = {}
    measured = sorted(rows)
    n, k = weight.shape
    for m in range(1, measured[-1] + 1):
        entry = rows[next(x for x in measured if x >= m)]
        if entry is not None and _valid(entry, m, n, k):
            plan[m] = entry
    if not plan:
        return None
    if requested_mode() == "ab":
        _register_ab()
    return plan


@functools.cache
def _register_ab() -> None:
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        logger.warning("VLLM_GLM53_DECODE_GEMM=ab needs lockstep_ab; running arm 1")
        return
    ab = get_lockstep_ab()
    if ab is None:
        logger.warning("VLLM_GLM53_DECODE_GEMM=ab: no lock-step A/B instance")
        return
    # The GEMMs sit inside the target and draft forwards: capture FULL graphs per arm.
    try:
        ab.register(_FEATURE, target_graphs=True)
    except TypeError:
        # lockstep_ab without per-arm target graphs (decstruct before 9cf0891):
        # only the drafter's graphs switch arms, so the A/B would be invalid.
        logger.warning(
            "VLLM_GLM53_DECODE_GEMM=ab needs lockstep_ab with target_graphs "
            "(decstruct 9cf0891); A/B not registered, running arm 1"
        )
        return
    logger.info("GLM-5.3 decode GEMM table: in-server lock-step A/B registered")


def _active() -> bool:
    if requested_mode() != "ab":
        return True
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        return True
    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % 32 == 0


def _row_major(w: torch.Tensor) -> bool:
    """Row-major weight with a unit inner stride; the row stride may be padded."""
    return (
        w.dim() == 2
        and w.stride(1) == 1
        and w.stride(0) >= w.shape[1]
        and (w.stride(0) * w.element_size()) % 16 == 0
    )


# o_proj at TP1 is [6144, 16384] BF16: a 32 KB row stride. Every decode kernel streams it
# as 64-row x 256-byte TMA boxes, so all in-flight reads sit at the same offset of rows
# 32 KB apart and land on a few DRAM channels. Re-laying the weight out with a padded row
# stride (16384 + 128 elements = 33,024 B) lifts the stream from 5.9 to 6.5 TB/s:
# TGV t21 at 32 rows 34.2 -> 30.9 us, t23 at 48 rows 35.2 -> 32.7 us, cuBLAS at 8 rows
# 38.1 -> 34.7 us (gemm3 pad_probe, one GB300, cold weights, PDL predecessor). Same kernels
# and math: bit-exact. q_b / shared down (4 KB), TP4 o_proj (8 KB) and q_a (12 KB) row
# strides showed no gain. Cost: 1.5 MB per layer. VLLM_GLM53_PAD_WEIGHTS: auto (= on
# wherever the decode table runs), 1, 0, ab (keeps a padded copy: lock-step in-server A/B).
_PAD_SHAPES = {(6144, 16384)}
_PAD_COLS = 128
_PAD_FEATURE = "glm53_pad"


def pad_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_PAD_WEIGHTS", "auto").strip().lower()
    if mode == "auto":
        # on with the decode table (not under VLLM_GLM53_DECODE_GEMM=ab, whose arm 0 is stock)
        return "1" if requested_mode() == "1" else "0"
    return mode if mode in ("0", "1", "ab") else "0"


@functools.cache
def _register_pad_ab() -> None:
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        return
    ab = get_lockstep_ab()
    if ab is None:
        return
    ab.register(_PAD_FEATURE, target_graphs=True)
    logger.info("GLM-5.3 padded o_proj weights: in-server lock-step A/B registered")


def _pad_arm_on() -> bool:
    try:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab
    except ImportError:
        return True
    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def pad_linear_weight(linear: torch.nn.Module) -> None:
    """After weight loading: give a [6144, 16384] BF16 projection (o_proj at TP1) a padded
    row stride. Mode 1 replaces the weight's storage by a strided view (cuBLAS, TGV and the
    vendored split-K take it as is; FlashInfer's split-K rows switch to the vendored copy);
    mode ab keeps the original and a padded copy for arm 1."""
    w = getattr(linear, "weight", None)
    mode = pad_mode()
    if (
        mode == "0"
        or _table() is None
        or w is None
        or w.dim() != 2
        or tuple(w.shape) not in _PAD_SHAPES
        or w.dtype != torch.bfloat16
        or not w.is_contiguous()
        or w.is_meta
    ):
        return
    n, k = w.shape
    buf = torch.empty((n, k + _PAD_COLS), dtype=w.dtype, device=w.device)
    buf[:, :k].copy_(w)
    padded = buf[:, :k]
    if mode == "1":
        w.data = padded
    else:
        linear.glm53_w_padded = padded
        _register_pad_ab()
    logger.debug("GLM-5.3: padded %s weight row stride to %d", tuple(w.shape), k + _PAD_COLS)


def decode_weight(layer: torch.nn.Module) -> torch.Tensor:
    """The weight the decode table should read (arm 1 of the pad A/B reads the padded copy)."""
    padded = getattr(layer, "glm53_w_padded", None)
    if padded is not None and _pad_arm_on():
        return padded
    return layer.weight


# TP1 (DEP) attention projections at 33-64 rows. One GB300, cold weights, PDL spacer:
# - W_UV on the batched split-K kernel with a 128-feature tile (mma_m 128: [2, 1, 64] = 128 CTAs, one wave)
#   instead of [4, 1, 64] = 256 CTAs at 128 KB smem (two waves): W_UV 7.04 -> 4.28 us, W_UV + o_proj t23
#   chain 38.79 -> 36.56 us at 64 rows (48 rows: 38.33 -> 36.59);
# - q_b TP1 (16384 x 2048) on TGV t27 (128-feature 2-CTA tile, 128 CTAs) instead of cuBLAS nvjet 128x64:
#   12.10 -> 11.36 us at 64 rows, 12.09 -> 10.78 at 48.
# Both bit-identical to the stock kernels (same full-K order) in the kernel test. q_a / q_a+wk / q_b+wq_b /
# o_proj / W_UK stay: every tested tile (vendored split-K 2-3, TGV 22/23/27, cuBLAS) was slower.
# VLLM_GLM53_HTPROJ: auto (default, = 1: on wherever the decode table runs, i.e. TP1 / DEP; inert at TP4) | 1 | 0 (kill
# switch) | ab (lock-step A/B, per-arm FULL graphs).
_HTPROJ_FEATURE = "glm53_htproj"
_HTPROJ_MIN_M = 33
_HTPROJ_QB_TACTIC = 27
_htproj_logged: set[str] = set()


@functools.cache
def _htproj_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_HTPROJ", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_HTPROJ_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 TP1 attention-projection tiles: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _htproj_on() -> bool:
    mode = _htproj_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def _htproj_log(key: str, what: str) -> None:
    if key not in _htproj_logged:
        _htproj_logged.add(key)
        logger.info("GLM-5.3 TP1 attention-projection tiles active (HTPROJ=%s): %s",
                    _htproj_mode(), what)


def _htproj_entry(weight: torch.Tensor, m: int) -> Entry | None:
    """The TP1 q_b row at 33-64 rows (TGV t27), where the table has none (cuBLAS)."""
    if not _HTPROJ_MIN_M <= m <= 64 or tuple(weight.shape) != (16384, 2048):
        return None
    if _htproj_mode() == "0" or not _htproj_on():
        return None
    return ("fi_tgv", _HTPROJ_QB_TACTIC, True)


def run(plan: dict[int, Entry] | None, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Run the planned kernel for `x @ weight.T`, or return None (stock path)."""
    if plan is None or x.dim() != 2:
        return None
    entry = plan.get(x.shape[0])
    if entry is None and x.shape[0] >= _HTPROJ_MIN_M and _active():
        entry = _htproj_entry(weight, x.shape[0])
        if entry is not None:
            _htproj_log("q_b", f"q_b TGV t{_HTPROJ_QB_TACTIC} at {x.shape[0]} rows")
    if entry is None or not _active():
        return None
    if entry[0] == "vsplitk" and not _shared_cap_on():
        return None
    if x.shape[0] > 64 and entry[0] == "fi_tgv" and not _table_ext_on():
        return None
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not _row_major(weight)
        or not _aligned(x)
        or not _aligned(weight)
        or x.shape[1] != weight.shape[1]
    ):
        return None
    backend, tactic, pdl = entry
    padded = not weight.is_contiguous()
    if padded and backend == "fi_splitk":
        # FlashInfer's split-K wants a packed weight; the vendored copy (same kernel family,
        # FP32 accumulation, one rounding) takes the padded row stride.
        backend, tactic = "vsplitk", _splitk_mod().SplitKTactic(*tactic)
    elif padded and backend in ("fi_warp", "fi_direct"):
        return None
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    if backend == "vsplitk":
        _splitk_mod().run_splitk_dense(x.detach(), weight.detach().t(), None, out, pdl, tactic)
        return out
    fi = _fi()
    if fi is None:
        return None
    # DLPack export refuses tensors that require grad (e.g. a plain nn.Linear
    # weight such as the MTP eh_proj); detaching is free.
    x = x.detach()
    b = weight.detach().t()
    if backend == "fi_splitk":
        fi["splitk"].run_splitk_dense(x, b, None, out, pdl, fi["splitk"].SplitKTactic(*tactic))
    elif backend == "fi_warp":
        fi["warp"].run_warp_splitk_dense(x, b, out, pdl, fi["warp"].WarpSplitKTactic(*tactic))
    elif backend == "fi_direct":
        fi["direct"].run_direct_dense(x, b, out, pdl, fi["direct"].DirectTactic(*tactic))
    elif backend == "fi_tgv":
        fi["tgv"].run_tgv_cute_ext(x, b, None, out, pdl, int(tactic))
    else:
        return None
    return out


# Router GEMM (hidden 6144 -> 256 experts, BF16 weight, FP32 logits): stock routes
# M <= 16 to vLLM's ll_bf16 cluster split-K kernel (GateLinear tier 1) and larger
# M to cuBLAS + a split-K reduce kernel. ll_bf16 with the SM100-family tuned
# (split_k, stages) rows for M 17-64 is 1.5 us faster per call (3.72 vs 5.24 us at
# M=32, cold L2, CUDA graph) and needs no reduce kernel.
_ROUTER_LL_BF16_MAX_TOKENS = 64


def enable_router(module: torch.nn.Module) -> None:
    """Extend GateLinear tier 1 (ll_bf16) to 64 rows for the GLM-5.3 router."""
    if _table() is None:
        return
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    n = 0
    for child in module.modules():
        # allow_ll_bf16_gemm may be set later (set_out_dtype); forward checks it.
        if not isinstance(child, GateLinear):
            continue
        w = getattr(child, "weight", None)
        if w is None or tuple(w.shape) != (256, 6144) or w.dtype != torch.bfloat16:
            continue
        child.decode_ll_bf16_max_tokens = (_ROUTER_LL_BF16_MAX_TOKENS, _active)
        n += 1
    if n and requested_mode() == "ab":
        _register_ab()


def prefer_over_glm52(weight: torch.Tensor, m: int) -> bool:
    """Whether a glm53 table row should run before GLM-5.2's plan for this weight.
    q_a/kv_a (2624 x 6144) at 3-16 rows: GLM-5.2 picks dsv3_fused_a (82 CTAs); FI warp
    split-K (32, 16, 256, 9, 2) is 0.9 us faster after a PDL predecessor (microbench
    gemm2 qa_sp, M 11-16: 6.51 vs 7.44 us). Only at TP > 1 (MID's sequence-parallel
    rows) until it is A/B'd at TP 1."""
    if not 3 <= m <= 16 or tuple(weight.shape) != (2624, 6144) or not active():
        return False
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        return get_tensor_model_parallel_world_size() > 1
    except Exception:
        return False


def active() -> bool:
    """Whether the table path runs now (mode 1, or arm 1 of the lock-step A/B)."""
    return _table() is not None and _active()


def fuse_a_projections(attn: torch.nn.Module) -> None:
    """On indexer layers, fuse the indexer `wk_weights_proj` (160 rows) into the
    MLA q_a/kv_a projection (2624 rows): both read the same hidden states, so one
    [2784, 6144] GEMM replaces two launches (and their split-K reduce). The two
    modules' weights (and the indexer's wk / weights_proj, which alias
    `wk_weights_proj`) become row views of one buffer, so nothing is duplicated and
    reloads stay in place. Only BF16 weights; the fused GEMM runs when active()."""
    indexer = getattr(attn, "indexer", None)
    if _table() is None or indexer is None:
        return
    qa = attn.fused_qkv_a_proj
    ik = indexer.wk_weights_proj
    wa, wk = qa.weight, ik.weight
    if (
        wa.dtype != torch.bfloat16
        or wk.dtype != torch.bfloat16
        or indexer.wk.weight.dtype != torch.bfloat16
        or indexer.weights_proj.weight.dtype != torch.bfloat16
        or wa.dim() != 2
        or wk.dim() != 2
        or wa.shape[1] != wk.shape[1]
        or wa.device != wk.device
        or wa.is_meta
        or wk.is_meta
    ):
        return
    na, nk = wa.shape[0], wk.shape[0]
    fused = torch.empty((na + nk, wa.shape[1]), dtype=wa.dtype, device=wa.device)
    fused[:na].copy_(wa)
    fused[na:].copy_(wk)
    qa.weight.data = fused[:na]
    ik.weight = fused[na:]
    head_dim = indexer.head_dim
    indexer.wk.weight.data = ik.weight[:head_dim]
    indexer.weights_proj.weight.data = ik.weight[head_dim:]
    attn.glm53_a_fused = (fused, build_plan(fused), na)


def fuse_b_projections(attn: torch.nn.Module) -> None:
    """On indexer layers, fuse the indexer `wq_b` (4096 rows) into the MLA q_b
    projection (16384 rows at TP1, 4096 at TP4): both read q_c, so one GEMM
    replaces two launches. Both weights become row views of one buffer."""
    indexer = getattr(attn, "indexer", None)
    if _table() is None or indexer is None:
        return
    qb = attn.q_b_proj
    iq = indexer.wq_b
    wq, wi = qb.weight, iq.weight
    if (
        wq.dtype != torch.bfloat16
        or wi.dtype != torch.bfloat16
        or wq.dim() != 2
        or wi.dim() != 2
        or wq.shape[1] != wi.shape[1]
        or wq.device != wi.device
        or wq.is_meta
        or wi.is_meta
        or getattr(qb, "bias", None) is not None
        or getattr(iq, "bias", None) is not None
    ):
        return
    nq, ni = wq.shape[0], wi.shape[0]
    fused = torch.empty((nq + ni, wq.shape[1]), dtype=wq.dtype, device=wq.device)
    fused[:nq].copy_(wq)
    fused[nq:].copy_(wi)
    qb.weight.data = fused[:nq]
    iq.weight.data = fused[nq:]
    attn.glm53_b_fused = (fused, build_plan(fused), nq)


# Absorbed-MLA BMMs (W_UK: q_nope [H, M, 192] x W_UK_T [H, 192, 512]; W_UV:
# attn [H, M, 512] x W_UV [H, 512, 256]) on the batched entry of the vendored
# tcgen05 split-K kernel (ops/glm53_splitk_gemm.py), PDL launch: the weight stream
# starts before the predecessor ends. One K slice per CTA (split_k 1): the same
# FP32 reduction order as cuBLAS, bit-exact in the kernel test. M <= 64.
_BMM_MAX_M = 64


@functools.cache
def _splitk_mod() -> Any | None:
    try:
        from .ops import glm53_splitk_gemm
    except Exception as e:  # pragma: no cover - needs nvidia-cutlass-dsl
        logger.warning("GLM-5.3 batched split-K kernel unavailable: %s", e)
        return None
    return glm53_splitk_gemm


def _bmm_tactic(m: int, which: str) -> Any | None:
    mod = _splitk_mod()
    if mod is None or not 1 <= m <= _BMM_MAX_M:
        return None
    mma_n = next(n for n in (8, 16, 32, 48, 64) if n >= m)
    if which == "uk":
        return mod.SplitKTactic(64, mma_n, 1, 3, cta_k=64)
    return mod.SplitKTactic(64, mma_n, 1, 4, cta_k=128)


def bmm_uk(q_nope_t: torch.Tensor, w_uk_t: torch.Tensor) -> torch.Tensor | None:
    """[H, M, P] x [H, P, L] -> [H, M, L], or None (use torch.bmm)."""
    if _table() is None or not _active() or q_nope_t.dtype != torch.bfloat16:
        return None
    t = _bmm_tactic(q_nope_t.shape[1], "uk")
    # 16 heads (TP4): cuBLAS was faster in-situ (4.3 vs 4.7 us, MID profile ab10).
    if t is None or q_nope_t.stride(-1) != 1 or q_nope_t.shape[0] < 32:
        return None
    h, m, _ = q_nope_t.shape
    out = torch.empty((h, m, w_uk_t.shape[2]), dtype=q_nope_t.dtype, device=q_nope_t.device)
    _splitk_mod().run_splitk_bmm(w_uk_t.detach(), q_nope_t.detach(), out, True, t)
    return out


def bmm_uv(x: torch.Tensor, w_uv: torch.Tensor, out: torch.Tensor) -> bool:
    """out[H, M, V] = x[H, M, L] x w_uv[H, L, V]; False if not handled."""
    if _table() is None or not _active() or x.dtype != torch.bfloat16:
        return False
    t = _bmm_tactic(x.shape[1], "uv")
    # 16 heads (TP4): cuBLAS is faster on the critical path (exclusive 3.23 vs 4.38 us,
    # MID profile ab10); the vendored kernel stays at 64 heads (DEP).
    if t is None or x.stride(-1) != 1 or out.stride(-1) != 1 or x.shape[0] < 32:
        return False
    if x.shape[1] >= _HTPROJ_MIN_M and _htproj_mode() != "0" and _htproj_on():
        # One wave (128-feature tile, 128 CTAs at 64 heads); same K order (bit-identical)
        t = _splitk_mod().SplitKTactic(128, t.mma_n, 1, 4, cta_k=128)
        _htproj_log("uv", f"W_UV mma_m 128 at {x.shape[1]} rows x {x.shape[0]} heads")
    _splitk_mod().run_splitk_bmm(w_uv.detach(), x.detach(), out, True, t)
    return True


# W_UK + the FP8 query pack (fused_q) in one kernel at MID (TP4, 16 heads; gemm4 B1,
# ops/glm53_uk_qpack.py): the vendored tcgen05 W_UK mainloop (split 1, cuBLAS's K order) with an
# epilogue that writes e4m3(bf16(acc) / q_scale) straight into the packed query, and fused_q's
# q_pe RoPE / indexer-q work on the GEMM CTAs' idle warp. Bit-identical to cuBLAS + fused_q
# (kernel test over M 1-64, shared and indexer layers). Removes fused_q's PDL boundary: chain
# q_b -> fmha end -2.1 us at 21 rows, -1.9 at 28, -1.8 at 35 (one GB300, real trtllm-gen fmha). At >= 42 rows
# the trtllm-gen fmha runs ~5 us slower when launched behind a tensor-core kernel instead of
# fused_q (also behind cuBLAS W_UK), so the fused path stops at _UKQ_MAX_M. Target layers only
# (not the MTP draft layer). VLLM_GLM53_UK_QPACK: auto (= on with the decode table) | 1 | 0 | ab.
_UKQ_FEATURE = "glm53_ukq"
_UKQ_MAX_M = int(os.environ.get("VLLM_GLM53_UK_QPACK_MAX_M", "35"))
# fuse2: the slowdown above is the fmha's PDL early launch beside the tensor-core kernel: launched
# without PDL behind ukq, the fmha runs at its normal speed. Chain microbench (one GB300, spacer ->
# q_b -> ukq -> real fmha, us): 42 rows stock 30.8/31.5, ukq + PDL fmha 32.0/31.9, ukq + fmha without
# PDL 30.0/30.1; 56 rows 38.8/39.4, 42.7/42.5, 38.2/38.1 (at <= 35 rows the PDL'd fmha stays better:
# 35 rows 25.6 vs 26.7). So on layers whose fmha follows ukq directly (no indexer), ukq also serves
# _UKQ_MAX_M < rows <= _UKQ_EXT_MAX_M, with the fmha launched without PDL there.
# VLLM_GLM53_UK_QPACK_EXT: auto (= on with ukq) | 0.
_UKQ_EXT_MAX_M = int(os.environ.get("VLLM_GLM53_UK_QPACK_EXT_MAX_M", "64"))


def _ukq_ext_on() -> bool:
    return os.environ.get("VLLM_GLM53_UK_QPACK_EXT", "auto").strip().lower() not in ("0", "off")


_ukq_ext_logged = [False]

# ukq also at _UKQ_EXT_MAX_M < rows <= 128 on layers without an indexer, as
# ONE 128-token tile (8 x 1 x 16 = 128 CTAs: one wave at ukq's one CTA per SM, 170 regs x 256 threads).
# Running this range as two 64-token tiles (256 CTAs = two waves) gained nothing in situ: ukq cost
# 5.25 us after q_b vs 5.19 for cuBLAS W_UK + fused_q at 84 rows, while the prims_ts MLA behind it ran at the
# same speed in both arms (no PDL-predecessor slowdown at L12). Bit-identical to cuBLAS + fused_q
# (same K order). VLLM_GLM53_UK_QPACK_EXT3: auto (default, = 1) | 1 | 0 (kill switch) | ab (lock-step A/B).
_UKQ_EXT3_FEATURE = "glm53_ukq_ext3"
_UKQ_EXT3_MAX_M = 128


@functools.cache
def _ukq_ext3_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_UK_QPACK_EXT3", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_UKQ_EXT3_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 ukq one-wave at 65-128 rows (X1W): in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _ukq_ext3_on() -> bool:
    mode = _ukq_ext3_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


_ukq_ext3_logged = [False]


@functools.cache
def _ukq_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_UK_QPACK", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_UKQ_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 fused W_UK + FP8 query pack: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _ukq_on() -> bool:
    mode = _ukq_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


@functools.cache
def _ukq_mod() -> Any | None:
    try:
        from .ops import glm53_uk_qpack
    except Exception as e:  # pragma: no cover - needs nvidia-cutlass-dsl
        logger.warning("GLM-5.3 fused W_UK + query pack unavailable: %s", e)
        return None
    return glm53_uk_qpack


def uk_qpack(attn: torch.nn.Module, positions: torch.Tensor, q_nope: torch.Tensor,
             q_pe: torch.Tensor, index_q: torch.Tensor | None,
             index_weights: torch.Tensor | None, has_indexer: bool, softmax_scale: float,
             head_scale: float) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor] | None:
    """(index_q_fp8, index_weights_out, mqa_q) from one kernel, or None (stock path)."""
    if not active() or _ukq_mode() == "0" or getattr(attn, "_glm53_is_mtp_layer", True):
        return None
    ext3_mode = _ukq_ext3_mode()  # registers the X1W lock-step feature on the first call
    m = q_nope.shape[0]
    w = attn.W_UK_T
    ext = m > _UKQ_MAX_M
    ext3 = m > _UKQ_EXT_MAX_M
    if ext3:
        if has_indexer or m > _UKQ_EXT3_MAX_M or ext3_mode == "0" or not _ukq_ext_on():
            return None
    elif ext and (has_indexer or not _ukq_ext_on()):
        return None
    if (
        not 1 <= m <= max(_UKQ_MAX_M, _UKQ_EXT_MAX_M, _UKQ_EXT3_MAX_M if ext3 else 0)
        or q_nope.dim() != 3
        or q_nope.shape[1] != 16
        or q_nope.shape[2] != 192
        or q_pe.shape[2] != 64
        or q_nope.dtype != torch.bfloat16
        or q_nope.stride(-1) != 1
        or q_pe.stride(-1) != 1
        or w.dtype != torch.bfloat16
        or tuple(w.shape) != (16, 192, 512)
        or positions.dtype != torch.int64
        or positions.shape[0] != m
        or (has_indexer and (index_q is None or index_weights is None
                             or index_q.shape[1] % 4 or index_q.shape[2] != 128
                             or index_q.stride(-1) != 1))
    ):
        return None
    if not _ukq_on():
        return None
    if ext3 and not _ukq_ext3_on():
        return None
    mod, sk = _ukq_mod(), _splitk_mod()
    if mod is None or sk is None:
        return None
    # above 64 rows (X1W): one 128-token tile
    mma_n = mod.X1W_MMA_N if ext3 else next(n for n in (8, 16, 32, 48, 64) if n >= m)
    tactic = sk.SplitKTactic(64, mma_n, 1, 3, cta_k=64)
    from vllm.platforms import current_platform as _cp

    mqa = torch.empty((m, 16, 576), dtype=_cp.fp8_dtype(), device=q_nope.device)
    if has_indexer:
        index_q_fp8 = torch.empty(index_q.shape, dtype=_cp.fp8_dtype(), device=q_nope.device)
        index_weights_out = torch.empty(index_weights.shape, dtype=torch.float32,
                                        device=q_nope.device)
        kw = dict(index_q=index_q, index_rope_cache=attn.indexer_rope_emb.cos_sin_cache,
                  index_weights=index_weights, index_q_fp8=index_q_fp8,
                  index_weights_out=index_weights_out,
                  weight_scale=float(softmax_scale * head_scale),
                  index_rope_interleave=bool(attn._index_rope_interleave))
    else:
        index_q_fp8 = index_weights_out = None
        kw = {}
    mod.run_uk_qpack(w.detach(), q_nope.transpose(0, 1), q_pe, positions,
                     attn.rotary_emb.cos_sin_cache, attn._q_scale.view(1), mqa, tactic, **kw)
    if ext3 and not _ukq_ext3_logged[0]:
        _ukq_ext3_logged[0] = True
        logger.info("GLM-5.3 fused W_UK + FP8 query pack at %d rows (X1W: one 128-token tile, 128 CTAs; "
                    "VLLM_GLM53_UK_QPACK_EXT3=%s)", m, ext3_mode)
    if ext:
        # read by the sparse-MLA decode call of this forward: launch the fmha without PDL
        attn._glm53_fmha_pdl = False
        if not _ukq_ext_logged[0]:
            _ukq_ext_logged[0] = True
            logger.info("GLM-5.3 fused W_UK + FP8 query pack: also at %d < rows <= %d on layers "
                        "without an indexer (fmha launched without PDL there)",
                        _UKQ_MAX_M, _UKQ_EXT_MAX_M)
    return index_q_fp8, index_weights_out, mqa


# PDL-chained fused add + RMSNorm in front of q_a/kv_a and the MoE router
# (ops/pdl_add_rms_norm.py). VLLM_GLM53_PDL_NORM=0 keeps the C++ kernel.
_PDL_NORM_MAX_TOKENS = 64


def pdl_norm_active(x: torch.Tensor) -> bool:
    if os.environ.get("VLLM_GLM53_PDL_NORM", "1") == "0":
        return False
    return (
        x.dim() == 2
        and x.shape[1] == 6144
        and x.shape[0] <= _PDL_NORM_MAX_TOKENS
        and active()
    )


# Post-attention Lamport reduce-scatter + residual add + RMSNorm in one kernel on the TP > 1
# sequence-parallel path (ops/glm53_rs_norm.py; gemm3 A1). It reads the o_proj output
# unpadded, so sp_reduce_scatter's F.pad (a fill + copy that also breaks the PDL chain) goes
# away. TP4 microbench (c112 shape, 21 rows): pad + RS + norm 9.6 us -> 5.5 us; RS output
# and residual bit-identical, normalized output Q2 (sum-of-squares order).
# VLLM_GLM53_RS_NORM: auto (= on wherever the decode table runs), 1, 0, ab (lock-step A/B).
_RS_NORM_FEATURE = "glm53_rsnorm"


@functools.cache
def _rs_norm_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_RS_NORM", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_RS_NORM_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 fused RS + add + RMSNorm: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def rs_norm_mode() -> str:
    return _rs_norm_mode()


def _rs_norm_on() -> bool:
    mode = _rs_norm_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


_rs_norm_ops: dict[int, Any] = {}


def maybe_rs_add_rms_norm(
    hidden_states: torch.Tensor, residual: torch.Tensor, norm: torch.nn.Module,
    pushed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """sp_reduce_scatter(hidden_states) + add + RMSNorm in one kernel, or None (stock).
    pushed: o_proj already stored its rows into the RS stage."""
    if pushed:
        from .ops import glm53_rs_norm

        dc = __import__("vllm.distributed", fromlist=["get_tp_group"]).get_tp_group().device_communicator
        ca = dc.ca_comm
        op = _rs_norm_ops.get(id(ca))
        if op is None:
            op = glm53_rs_norm.LamportRsNorm(ca)
            _rs_norm_ops[id(ca)] = op
        return op(hidden_states, residual, norm.weight.data, norm.variance_epsilon, pushed=True)
    if (
        not active()
        or _rs_norm_mode() == "0"
        or getattr(norm, "variance_size_override", None) is not None
        or hidden_states.dim() != 2
        or hidden_states.shape[0] > 4 * _PDL_NORM_MAX_TOKENS
    ):
        return None
    if not _rs_norm_on():
        return None
    try:
        from vllm.distributed import get_tp_group

        dc = get_tp_group().device_communicator
        ca = getattr(dc, "ca_comm", None) if dc is not None else None
    except Exception:
        return None
    from .ops import glm53_rs_norm

    weight = norm.weight.data
    if not glm53_rs_norm.applicable(ca, hidden_states, residual, weight):
        return None
    op = _rs_norm_ops.get(id(ca))
    if op is None:
        op = glm53_rs_norm.LamportRsNorm(ca)
        _rs_norm_ops[id(ca)] = op
    return op(hidden_states, residual, weight, norm.variance_epsilon)


# q_a/kv_a with the TP all-gather folded into its epilogue (ops/glm53_qa_push.py):
# on the sequence-parallel TP path, the fi_warp q_a GEMM multicast-stores its BF16 tile into
# the MNNVL Lamport all-gather stage and fused_norm_rope polls that stage (POLL mode), so
# the all-gather kernel and one PDL handoff leave the chain. Same GEMM code and norm math
# (Q1). In-situ (DP4xTP4 EP16) lock-step A/B: L4 -0.178, L7 -0.220, L12 -0.249 ms/step;
# exact only where the push runs the stock path's own kernel (see qa_push).
# VLLM_GLM53_QA_PUSH: auto (default: on wherever the decode table runs q_a on the sequence-parallel TP
# path, i.e. MID recipes with VLLM_GLM53_DECODE_GEMM=1) | 1 | 0 (kill switch) | ab (lock-step A/B).
_QA_PUSH_FEATURE = "glm53_qa_push"


@functools.cache
def _qa_push_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_QA_PUSH", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_QA_PUSH_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 q_a + all-gather push: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _qa_push_on() -> bool:
    mode = _qa_push_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


# Trim: in the POLL fused_norm_rope, the q_c (2048) and kv_c (512) slices are polled with the stock
# vectorized load itself (retry while any 32-bit word is the sentinel) instead of a 32-bit word wait plus a
# reload: one L2 round trip less per slice. Their loads are whole-word (ld.volatile.global.v4), so they cannot
# tear (an exactness check found them exact); k_pe / index_k / iw keep the word wait (they tore).
# The word waits + reloads measured +0.03..+0.04 ms/step.
# VLLM_GLM53_QA_PUSH_TRIM: auto (default, = 1) | 1 | 0 (kill switch: the word wait + reload) | ab.
_QA_TRIM_FEATURE = "glm53_qa_trim"


@functools.cache
def _qa_trim_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_QA_PUSH_TRIM", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_QA_TRIM_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 q_a push POLL trim: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _qa_trim_on() -> bool:
    mode = _qa_trim_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


@functools.cache
def _qa_push_mod() -> Any | None:
    try:
        from .ops import glm53_qa_push
    except Exception as e:  # pragma: no cover - needs FlashInfer 0.7.4 + nvidia-cutlass-dsl
        logger.warning("GLM-5.3 q_a push kernel unavailable: %s", e)
        return None
    return glm53_qa_push


_qa_push_logged = [False]


def qa_push(attn: torch.nn.Module, x: torch.Tensor, num_tokens: int) -> dict | None:
    """q_a/kv_a (+ indexer wk) GEMM on this rank's sequence-parallel rows whose epilogue
    writes the all-gathered result into the Lamport AG stage. Returns the POLL-mode handle
    for fused_norm_rope (plus a [num_tokens, N] view for shapes and `n_a`), or None (stock)."""
    if _qa_push_mode() == "0" or not active() or not _qa_push_on():
        return None
    trim_mode = _qa_trim_mode()  # registers the trim's lock-step feature on the first call
    has_idx = getattr(attn, "indexer", None) is not None and not getattr(attn, "skip_topk", False)
    fused = getattr(attn, "glm53_a_fused", None)
    if has_idx:
        if fused is None:
            return None
        w, plan, n_a = fused
    else:
        # Exactness: the push copies this table's kernel bit for bit, so it may only replace
        # the stock GEMM where the stock path itself runs this table's row. The stock shared-layer q_a is
        # fused_qkv_a_proj's quant method, GLM52LowLatencyLinearMethod.apply: this table's row when
        # prefer_over_glm52 (3-16 rows at TP > 1), else GLM-5.2's plan where it has a row (SM103: the CuTe
        # skinny GEMM at 1-2 rows), else this table's row. At 1-2 rows (c1 decode, K=6: 7 tokens = 2 rows per
        # rank) the push ran FI warp split-K against the stock CuTe skinny GEMM, a different summation order:
        # that is the in-situ c1 divergence. Any other quant method (cuBLAS) never takes the push.
        layer = attn.fused_qkv_a_proj
        qm = getattr(layer, "quant_method", None)
        try:
            from .glm52_low_latency_gemm import GLM52LowLatencyLinearMethod
        except Exception:  # pragma: no cover
            return None
        if not isinstance(qm, GLM52LowLatencyLinearMethod):
            return None
        plan = getattr(qm, "_decode_plan", None)
        w = decode_weight(layer)
        n_a = w.shape[0]
        if plan is None or x.dim() != 2:
            return None
        plan52 = getattr(qm, "_plan", None)
        if plan52 is not None and plan52.get(x.shape[0]) is not None and not prefer_over_glm52(w, x.shape[0]):
            return None
    if plan is None or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    m = x.shape[0]
    entry = plan.get(m)
    if entry is None or entry[0] not in ("fi_warp", "fi_splitk") or not entry[2]:
        return None
    if entry[0] == "fi_splitk" and (entry[1][2] < 2 or os.environ.get("VLLM_GLM53_QA_PUSH_SPLITK", "1") == "0"):
        return None
    if not w.is_contiguous() or not _aligned(w) or not _aligned(x):
        return None
    try:
        from vllm.distributed import get_tp_group

        dc = get_tp_group().device_communicator
        ca = getattr(dc, "ca_comm", None) if dc is not None else None
    except Exception:
        return None
    if ca is None or getattr(ca, "disabled", True) or not getattr(ca, "mnnvl_multicast_ptr", 0):
        return None
    world = ca.world_size
    n = w.shape[0]
    if not (m * (world - 1) < num_tokens <= m * world) or n % 8:
        return None
    if m * n * 2 * world > ca.mnnvl_buffer_size or (m * n * 2) % 16:
        return None
    mod = _qa_push_mod()
    if mod is None:
        return None
    if not _qa_push_logged[0]:
        _qa_push_logged[0] = True
        logger.info("GLM-5.3 q_a + all-gather push active (rows %d, N %d, world %d; POLL trim %s)", m, n,
                    world, trim_mode)
    if entry[0] == "fi_warp":
        mod.run_qa_push(x.detach(), w.detach().t(), None, True, mod.WarpSplitKTactic(*entry[1]),
                        ca.mnnvl_lamport_ag_multicast_ptr, ca.mnnvl_lamport_ag_local_ptr,
                        ca.mnnvl_lamport_ag_epoch_ptr, ca.rank, ca.mnnvl_buffer_size // 16, num_tokens)
    else:
        mod.run_qa_push_splitk(x.detach(), w.detach().t(), True, mod.SplitKTactic(*entry[1]),
                               ca.mnnvl_lamport_ag_multicast_ptr, ca.mnnvl_lamport_ag_local_ptr,
                               ca.mnnvl_lamport_ag_epoch_ptr, ca.rank, ca.mnnvl_buffer_size // 16,
                               num_tokens)
    buf = ca.mnnvl_buffer.view(torch.bfloat16)
    return {
        "buf": buf,
        "epochs": ca.mnnvl_lamport_epochs[0],
        "stage_elems": ca.mnnvl_buffer_size // 2,
        "row_stride": n,
        "total_packs": m * world * n // 8,
        "view": buf[: num_tokens * n].view(num_tokens, n),
        "n_a": n_a,
        "trim": _qa_trim_on(),
    }


# o_proj with the TP reduce-scatter push folded into its epilogue (ops/glm53_oproj_push.py):
# on the sequence-parallel TP path, when the decode table runs o_proj on TGV t21 / t23, the GEMM's
# epilogue stores every row into its owner rank's Lamport RS stage and the fused RS + add + RMSNorm
# runs in pushed mode (no PDL wait, no push). Same GEMM and RS math (Q1). In-situ seg4 (DP4xTP4 EP16)
# lock-step A/B: L7 -0.116, L4 -0.111 ms/step, L12 -0.002 (o_proj on cuBLAS above 64 rows: inactive).
# VLLM_GLM53_OPROJ_PUSH: auto (default: on wherever the decode table runs o_proj on TGV t21 / t23 on the
# sequence-parallel TP path, i.e. MID recipes with VLLM_GLM53_DECODE_GEMM=1, 17-64 rows) | 1 | 0 (kill
# switch) | ab (lock-step A/B, per-arm FULL graphs).
_OPROJ_PUSH_FEATURE = "glm53_oproj_push"
_oproj_push_logged = [False]


@functools.cache
def _oproj_push_mode() -> str:
    mode = os.environ.get("VLLM_GLM53_OPROJ_PUSH", "auto").strip().lower()
    if mode == "auto":
        return "1"
    if mode not in ("0", "1", "ab"):
        return "0"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            ab = get_lockstep_ab()
            if ab is None:
                return "1"
            ab.register(_OPROJ_PUSH_FEATURE, target_graphs=True)
            logger.info("GLM-5.3 o_proj + RS push: in-server lock-step A/B registered")
        except (ImportError, TypeError):
            return "1"
    return mode


def _oproj_push_on() -> bool:
    mode = _oproj_push_mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def oproj_push_ctx(num_tokens: int, residual: torch.Tensor, norm: torch.nn.Module,
                   device: torch.device) -> dict | None:
    """Decoder layer, before self_attn: may the o_proj push into the RS stage (the fused RS +
    add + RMSNorm must then take the pushed path)? Returns the context or None (stock)."""
    if _oproj_push_mode() == "0" or not active() or not _oproj_push_on():
        return None
    if _rs_norm_mode() == "0" or not _rs_norm_on() or residual is None:
        return None
    if getattr(norm, "variance_size_override", None) is not None or num_tokens > 4 * _PDL_NORM_MAX_TOKENS:
        return None
    try:
        from vllm.distributed import get_tp_group

        dc = get_tp_group().device_communicator
        ca = getattr(dc, "ca_comm", None) if dc is not None else None
    except Exception:
        return None
    from .ops import glm53_rs_norm

    dummy = torch.empty((num_tokens, 6144), dtype=torch.bfloat16, device=device)
    if not glm53_rs_norm.applicable(ca, dummy, residual, norm.weight.data):
        return None
    return {"ca": ca, "dummy": dummy}


def oproj_push(attn: torch.nn.Module, x: torch.Tensor, ctx: dict) -> bool:
    """End of attention.forward: run o_proj with the RS push when the table picks TGV 21 / 23."""
    # Exactness: the push copies this table's TGV kernel, so it may only
    # replace the stock o_proj where the stock path itself runs this table's row: o_proj's quant method is
    # GLM52LowLatencyLinearMethod, GLM-5.2's plan has no row at this M (SM103: no o_proj spec at all) and
    # the decode weight is the plain one.
    layer = attn.o_proj
    qm = getattr(layer, "quant_method", None)
    try:
        from .glm52_low_latency_gemm import GLM52LowLatencyLinearMethod
    except Exception:  # pragma: no cover
        return False
    if not isinstance(qm, GLM52LowLatencyLinearMethod) or x.dim() != 2:
        return False
    w = layer.weight
    if decode_weight(layer) is not w:
        return False
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (6144, 4096) or not w.is_contiguous():
        return False
    plan = getattr(qm, "_decode_plan", None)
    m = x.shape[0]
    plan52 = getattr(qm, "_plan", None)
    if plan52 is not None and plan52.get(m) is not None:
        return False
    entry = plan.get(m) if plan is not None else None
    if entry is None or entry[0] != "fi_tgv" or int(entry[1]) not in (21, 23) or not entry[2]:
        return False
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or m != ctx["dummy"].shape[0]:
        return False
    try:
        from .ops import glm53_oproj_push, glm53_rs_norm
    except Exception as e:  # pragma: no cover
        logger.warning("GLM-5.3 o_proj push unavailable: %s", e)
        return False
    ca = ctx["ca"]
    op = _rs_norm_ops.get(id(ca))
    if op is None:
        op = glm53_rs_norm.LamportRsNorm(ca)
        _rs_norm_ops[id(ca)] = op
    if not _oproj_push_logged[0]:
        _oproj_push_logged[0] = True
        logger.info("GLM-5.3 o_proj + RS push active (rows %d, TGV t%d)", m, int(entry[1]))
    glm53_oproj_push.run_oproj_push(x.detach(), w.detach().t(), int(entry[1]), True, op.peers,
                                    op.epochs_rs_ptr, op.rank, op.stage_packs, (m + 3) // 4)
    return True
