# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe DSL swap-AB NVFP4 MoE for the decode calls of trtllm-gen MoE layers.

FlashInfer 0.7.4 ships a CuTe DSL split MoE that puts the expert weights on MMA
operand M and the routed tokens on N (``moe_swap_ab_kernel.py``):

- ``moe_sort`` (the trtllm-gen routing kernel);
- a gather FC1 with fused SwiGLU and NVFP4 output quantization;
- an FC2 that writes scattered rows;
- a deterministic top-k finalize (``moe_unpermute``; the exact path below
  uses mtail's M1 kernel instead, which follows trtllm-gen's finalize order).

With route tile 32 it beats the served trtllm-gen tactics at MID decode,
mostly on the hot receiving ranks that set the EP combine's end.

Exactness. FlashInfer's stock FC1 epilogue applies the SwiGLU scales and the
NVFP4 requantization of the intermediate in a different order from
trtllm-gen's, so about 0.2% of served rows differed by one FP4 step somewhere
in their intermediate. The default epilogue here is the glm53_swapab fork
with ``trtllm_exact``, which matches trtllm-gen's FC1 epilogue numerics and
makes the CuTe output bit-identical to trtllm-gen's
(VLLM_GLM53_CUTE_SWAPAB_EPILOGUE=exact|stock). The
exact path's own top-k finalize (no post-GEMM2 hook) uses trtllm-gen's
finalize arithmetic too.

This module keeps a second, CuTe-layout copy of each NVFP4 expert layer's
weights, built from the same canonical NVFP4 tensors as the trtllm-gen
shuffle: FC1 rows [up; gate] interleaved in 16-row groups; scales swizzled
128x4 and viewed in the MMA 6D layout. The trtllm-gen experts route
decode-sized calls to it:

- condition: mean routed rows per expert = tokens * top_k / experts <= 32;
- only when the caller wants finalized output.

Everything else stays on trtllm-gen.

VLLM_GLM53_CUTE_SWAPAB:
  0       off (default)
  1       on
  ab      lock-step A/B: arm 0 trtllm-gen, arm 1 CuTe; the target model's
          FULL graphs are captured per arm
  verify  trtllm-gen output served; each decode call also runs both CuTe
          epilogues (stock, exact) into scratch buffers and counts what
          differs. Eager only; logs every 200 calls.
  only    every call of these layers runs CuTe (any size), and the
          trtllm-gen weight copy is not built: no extra memory. For
          servers whose MoE calls are all decode-sized (P/D decode).
"""

from __future__ import annotations

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_FEATURE = "cuteswapab"
_MAX_MEAN_ROWS = 32.0
_ROUTE_TILE = 32  # default route tile (VLLM_GLM53_CUTE_ROUTE_TILE overrides; see route_tile())
_GEMM1 = ((128, _ROUTE_TILE), (1, 1))
_GEMM2 = ((256, _ROUTE_TILE), (2, 1))
_TILE_FEATURE = "cutetile"


@functools.cache
def _tile_arms() -> tuple[int, int]:
    """kgemm R64: route tiles (arm 0, arm 1); equal unless VLLM_GLM53_CUTE_ROUTE_TILE=ab.

      32 (default) | 64          one route tile for every call
      ab[:<t0>:<t1>]             lock-step A/B, default 32 vs 64; FULL graphs per arm

    A 64-row tile runs an expert with 33-64 routed rows as one weight pass instead of two (hot EP
    ranks re-stream the expert's weights per extra 32-row tile); FC1 keeps k_steps 4 (the auto choice
    at 64 rows is 8: 4 x 56 KB stages) and gathers only the row groups with valid rows (DG).
    Bit-identical to 32 (dynamic MMA N; K order unchanged).
    frecv's routing slot follows the tile (CuteSlot per (m, tile)).
    """
    raw = os.environ.get("VLLM_GLM53_CUTE_ROUTE_TILE", str(_ROUTE_TILE)).strip().lower() or str(_ROUTE_TILE)
    parts = raw.split(":")
    try:
        if parts[0] == "ab":
            t0 = int(parts[1]) if len(parts) > 1 else 32
            t1 = int(parts[2]) if len(parts) > 2 else 64
        else:
            t0 = t1 = int(parts[0])
    except ValueError:
        logger.warning("VLLM_GLM53_CUTE_ROUTE_TILE=%s not understood; %d", raw, _ROUTE_TILE)
        t0 = t1 = _ROUTE_TILE
    for t in (t0, t1):
        if t not in (16, 32, 64, 128):
            logger.warning("VLLM_GLM53_CUTE_ROUTE_TILE: tile %d unsupported; %d", t, _ROUTE_TILE)
            t0 = t1 = _ROUTE_TILE
    if t0 != t1:
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_TILE_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_GLM53_CUTE_ROUTE_TILE=ab needs lockstep_ab; %d", t1)
            t0 = t1
    if (t0, t1) != (_ROUTE_TILE, _ROUTE_TILE):
        logger.info("CuTe swap-AB route tile (kgemm R64): arms (%d, %d)", t0, t1)
    return t0, t1


def route_tile() -> int:
    """This call's route tile (the lock-step arm's in ab mode)."""
    t0, t1 = _tile_arms()
    if t0 == t1:
        return t0
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return t1 if lab is None or lab.current_arm() == 1 else t0


def route_tiles() -> tuple[int, ...]:
    """Every route tile some arm uses (frecv builds a routing slot per tile at the first eager call)."""
    return tuple(sorted(set(_tile_arms())))


def _gemm_cfg(tile: int):
    """(FC1 tiler, cluster, k_steps), (FC2 tiler, cluster, k_steps) for a route tile."""
    # 64-row tiles: the auto FC1 k_steps (8) gives 4 x 56 KB stages; 4 keeps an 8-stage ring.
    k1 = 4 if tile >= 64 else None
    return ((128, tile), (1, 1), k1), ((256, tile), (2, 1), None)


def _fc1_tile_args(tile: int) -> dict:
    """kgemm DG: at wide route tiles FC1 issues Gather4 only for row groups with valid rows
    (otherwise a 64-row tile pays twice the per-stage gather work on every expert)."""
    return {"dynamic_gather": True} if tile >= 64 else {}
_verify: dict = {"calls": 0, "elems": 0, "diff": {}, "calls_log": []}
_layer_ids = {"next": 0}


@functools.cache
def mode() -> str:
    raw = os.environ.get("VLLM_GLM53_CUTE_SWAPAB", "0").strip().lower() or "0"
    if raw not in ("0", "1", "ab", "verify", "only"):
        logger.warning("VLLM_GLM53_CUTE_SWAPAB=%s not understood; 0 (off)", raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_GLM53_CUTE_SWAPAB=ab needs lockstep_ab; on")
            raw = "1"
    if raw != "0":
        logger.info(
            "CuTe DSL swap-AB MoE for decode calls of the trtllm-gen MoE layers: %s "
            "(route tile %d, mean rows per expert <= %g)",
            raw,
            _ROUTE_TILE,
            _MAX_MEAN_ROWS,
        )
    return raw


def enabled() -> bool:
    return mode() != "0"


@functools.cache
def epilogue() -> str:
    """FC1 epilogue: "exact" (trtllm-gen's op order, default) or "stock" (FlashInfer)."""
    raw = os.environ.get("VLLM_GLM53_CUTE_SWAPAB_EPILOGUE", "exact").strip().lower()
    if raw not in ("exact", "stock"):
        logger.warning("VLLM_GLM53_CUTE_SWAPAB_EPILOGUE=%s not understood; exact", raw)
        raw = "exact"
    return raw


@functools.cache
def _pdl() -> bool:
    """Programmatic dependent launch for the CuTe kernels (VLLM_GLM53_CUTE_SWAPAB_PDL, default 1)."""
    return os.environ.get("VLLM_GLM53_CUTE_SWAPAB_PDL", "1").strip() != "0"


_EW_FEATURE = "cuteew"
_EW_DEFAULT_STAGES = 16  # clamped to the FC1 ring depth (9 stages at MID: 162 KB of weights per CTA)


@functools.cache
def _ew_mode() -> tuple[str, int, int]:
    """kgemm EW: FC1 (gather) loads the first weight stages of its statically guessed first tile
    before its PDL wait, i.e. while the EP dispatch still runs; optionally (PF) it also issues TMA
    L2 prefetches for the next K tiles of that tile (VLLM_GLM53_CUTE_EW).

      0                 off (default)
      1                 on: 16 stages requested (clamped to the ring depth), no L2 prefetch
      <n>[:<pf>]        on: n stages, plus pf K tiles of TMA L2 prefetch
      ab[:<n>[:<pf>]]   lock-step A/B: arm 0 off, arm 1 on (default 16:0); FULL graphs per arm

    Exact by construction (Q1): only when the weights are loaded changes. A wrong guess
    (route r is not local expert r: an absent expert or a multi-tile expert before it) is
    consumed as bogus stages by every role. Needs PDL and the exact (fork) FC1 path.
    """
    raw = os.environ.get("VLLM_GLM53_CUTE_EW", "0").strip().lower() or "0"
    parts = raw.split(":")
    head, nums = parts[0], parts[1:]
    try:
        vals = [int(x) for x in nums]
        if head not in ("ab", "0", "off", "false", "1", "on", "true"):
            vals = [int(head)] + vals
            head = "1" if vals[0] > 0 else "0"
    except ValueError:
        logger.warning("VLLM_GLM53_CUTE_EW=%s not understood; 0 (off)", raw)
        head, vals = "0", []
    stages = vals[0] if len(vals) > 0 else _EW_DEFAULT_STAGES
    pf = vals[1] if len(vals) > 1 else 0
    if head in ("0", "off", "false") or stages <= 0:
        return "0", 0, 0
    mode = "ab" if head == "ab" else "1"
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_EW_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_GLM53_CUTE_EW=ab needs lockstep_ab; on")
            mode = "1"
    logger.info(
        "CuTe swap-AB FC1 early weights (kgemm EW): %s, %d stages before the PDL wait, "
        "%d K tiles of L2 prefetch",
        mode,
        stages,
        pf,
    )
    return mode, stages, pf


def warmup_arms():
    """Context managers to warm (JIT-compile) every kernel variant before graph capture: both
    lock-step arms when EW or the route tile is in ab mode (FC1 with and without early weights,
    32- and 64-row tiles), else one."""
    import contextlib

    mode, _stages, _pf = _ew_mode()
    t0, t1 = _tile_arms()
    if mode != "ab" and t0 == t1 and _sched_mode()[0] != "ab":
        return [contextlib.nullcontext()]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    if lab is None:
        return [contextlib.nullcontext()]
    return [lab.force_arm(0), lab.force_arm(1)]


def _ew_args() -> dict:
    """FC1 launcher kwargs for EW on this call ({} = off), per the lock-step arm in ab mode."""
    mode, stages, pf = _ew_mode()
    if mode == "0" or not _pdl():
        return {}
    if mode == "ab":
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is not None and lab.current_arm() != 1:
            return {}
    out = {"early_weight_stages": stages}
    if pf > 0:
        out["early_l2_prefetch_ktiles"] = pf
    return out


_SCHED_FEATURE = "kwsfcsched"
_SCHED_SPECS = {
    "clc": {"use_clc_scheduler": True, "unit_order": "route"},
    "mmaj": {"use_clc_scheduler": False, "unit_order": "mmaj"},
    "clc+mmaj": {"use_clc_scheduler": True, "unit_order": "mmaj"},
}
_sched_logged: set = set()


@functools.cache
def _sched_mode() -> tuple[str, str]:
    """kwsfc: the FC1 persistent schedule of the exact CuTe path (VLLM_KWSFC_FC1).

      0 (default)                 stock: static round-robin over route-major units (EW per
                                  VLLM_GLM53_CUTE_EW)
      clc | mmaj | clc+mmaj       always this schedule
      ab:<spec>                   lock-step A/B: arm 0 stock, arm 1 <spec>; FULL graphs per arm

    clc: the kernel's CLC dynamic persistent scheduler (cluster launch control): CTAs that get
    their SMs late (at HT the shared expert's down GEMM still holds 48 SMs when FC1 starts) take
    fewer units instead of a fixed round-robin share. mmaj: m-tile-major unit order (every wave
    mixes first route tiles, whose weights come from DRAM, with the L2 re-reads of multi-tile
    experts). Both are bit-identical (Q1). EW needs the static route-major order, so an engaged
    schedule runs without EW.
    """
    raw = os.environ.get("VLLM_KWSFC_FC1", "0").strip().lower() or "0"
    head, _, spec = raw.partition(":")
    if head != "ab":
        head, spec = "1", raw
    if raw in ("0", "off", "false") or spec in ("0", "off", "false", ""):
        return "0", ""
    spec = spec.replace("_", "+").replace(" ", "")
    if spec == "mmaj+clc":
        spec = "clc+mmaj"
    if spec not in _SCHED_SPECS:
        logger.warning("VLLM_KWSFC_FC1=%s not understood; 0 (stock schedule)", raw)
        return "0", ""
    mode = head
    if mode == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_SCHED_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_KWSFC_FC1=ab needs lockstep_ab; %s always", spec)
            mode = "1"
    logger.info("kwsfc FC1 schedule: %s %s (EW off where engaged)", mode, spec)
    return mode, spec


def _sched_args() -> dict:
    """FC1 launcher kwargs of the kwsfc schedule for this call ({} = stock), per arm in ab mode."""
    mode, spec = _sched_mode()
    if mode == "0":
        return {}
    if mode == "ab":
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is not None and lab.current_arm() != 1:
            return {}
    return dict(_SCHED_SPECS[spec])


def _sched_log_once(spec: str, tile: int, ntiles_cap: int) -> None:
    try:
        from vllm.forward_context import get_forward_context

        cg = str(get_forward_context().cudagraph_runtime_mode)
    except Exception:  # noqa: BLE001
        cg = "?"
    cap = torch.cuda.is_current_stream_capturing()
    key = (spec, cg, cap)
    if key not in _sched_logged:
        _sched_logged.add(key)
        logger.info(
            "kwsfc FC1 schedule engaged: %s (route tile %d, route-tile capacity %d; cudagraph %s, %s)",
            spec, tile, ntiles_cap, cg, "capture" if cap else "run",
        )


def prepare(cw: dict[str, torch.Tensor], g1_scale_c: torch.Tensor, g1_alphas: torch.Tensor) -> None:
    """Per-layer constants of the exact epilogue; call once the scales are final."""
    cw["alpha2"] = torch.stack([g1_scale_c.float(), g1_alphas.float()], dim=1).contiguous()
    cw["one"] = torch.ones(1, dtype=torch.float32, device=g1_alphas.device)
    cw["layer_id"] = _layer_ids["next"]
    _layer_ids["next"] += 1
    _ew_mode()  # register the EW lock-step feature (ab) before any graph capture
    _tile_arms()  # and the route-tile one
    _sched_mode()  # and kwsfc's FC1 schedule


def only() -> bool:
    """CuTe for every call and no trtllm-gen weight copy (VLLM_GLM53_CUTE_SWAPAB=only)."""
    return mode() == "only"


def empty_result(
    output: torch.Tensor | None,
    topk_weights: torch.Tensor,
    top_k: int,
    hidden_dim: int,
):
    """A zero-row MoE call, launching nothing.

    Finalized (`output` given, [0, H]): nothing to write, None, as for any
    finalized call. Unfinalized: an empty UnfinalizedMoEOutput ([0, H] bf16
    rows, the [0, top_k] weights and an empty [0, top_k] permute map).
    """
    if output is not None:
        return None
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput

    dev = topk_weights.device
    return UnfinalizedMoEOutput(
        gemm2_permuted=torch.empty((0, hidden_dim), dtype=torch.bfloat16, device=dev),
        expert_weights=topk_weights.contiguous(),
        expanded_idx_to_permuted_idx=torch.empty((0, top_k), dtype=torch.int32, device=dev),
    )


def stand_in(t: torch.Tensor) -> torch.Tensor:
    """A zero-memory tensor with t's shape and dtype (stride-0 view of one element)."""
    return torch.empty(1, dtype=t.dtype, device=t.device).expand(t.shape)


def active() -> bool:
    m = mode()
    if m in ("1", "only"):
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def decode_sized(num_tokens: int, top_k: int, num_experts: int) -> bool:
    if only():
        return num_tokens > 0
    return 0 < num_tokens * top_k <= _MAX_MEAN_ROWS * num_experts


def build_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """CuTe swap-AB layout from the canonical NVFP4 expert tensors.

    w13 [E, 2I, H/2] uint8 with rows in [up; gate] order and w13_scale
    [E, 2I, H/16] float8_e4m3fn (linear); w2 [E, H, I/2] and w2_scale
    [E, H, I/16] (linear). These are the tensors the trtllm-gen path shuffles,
    so both paths hold the same FP4 codes and block scales.
    """
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        interleave_linear_and_gate,
        nvfp4_swizzled_scale_to_cutedsl_mma_view,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        swizzle_blockscale,
    )

    w1 = interleave_linear_and_gate(w13, group_size=16, dim=1).contiguous()
    w1_sf = swizzle_blockscale(
        interleave_linear_and_gate(w13_scale, group_size=16, dim=1).contiguous()
    )
    w2c = w2.clone(memory_format=torch.contiguous_format)
    w2_sf = swizzle_blockscale(w2_scale.contiguous())
    return {
        "w1": w1,
        "w1_sf_store": w1_sf,
        "w1_sf": nvfp4_swizzled_scale_to_cutedsl_mma_view(w1_sf),
        "w2": w2c,
        "w2_sf_store": w2_sf,
        "w2_sf": nvfp4_swizzled_scale_to_cutedsl_mma_view(w2_sf),
    }


def run(
    cw: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    block_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    g1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    g2_alphas: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_num_experts: int,
    ep_rank: int,
    variant: str | None = None,
    routing=None,
) -> torch.Tensor:
    if (variant or epilogue()) == "exact":
        gemm2, e2p, weights, _h1b = _split_pipeline(
            cw, hidden_states, block_scale, topk_ids, topk_weights, g1_alphas,
            a2_gscale, g2_alphas, num_experts, top_k, local_num_experts, ep_rank,
            exact=True, routing=routing,
        )
        _finalize_exact(gemm2, weights, e2p, output, top_k)
        return output

    from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

    m = hidden_states.shape[0]
    x = hidden_states if hidden_states.dtype == torch.uint8 else hidden_states.view(torch.uint8)
    x = x.contiguous()
    x_sf = block_scale.view(torch.float8_e4m3fn).reshape(m, -1).contiguous()
    return _moe_core_impl(
        x=x,
        x_sf=x_sf,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights.to(torch.float32),
        w1_weight=cw["w1"],
        w1_weight_sf=cw["w1_sf"],
        w1_alpha=g1_alphas,
        fc2_input_scale=a2_gscale,
        w2_weight=cw["w2"],
        w2_weight_sf=cw["w2_sf"],
        w2_alpha=g2_alphas,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=local_num_experts,
        local_expert_offset=ep_rank * local_num_experts,
        tile_size=route_tile(),
        gemm1_mma_tiler_mn=_gemm_cfg(route_tile())[0][0],
        gemm1_cluster_shape_mn=_gemm_cfg(route_tile())[0][1],
        gemm2_mma_tiler_mn=_gemm_cfg(route_tile())[1][0],
        gemm2_cluster_shape_mn=_gemm_cfg(route_tile())[1][1],
        moe_output=output,
        output_dtype=output.dtype,
        use_fused_finalize=False,
        enable_pdl=_pdl(),
        gemm1_use_clc_scheduler=False,
        gemm2_use_clc_scheduler=False,
        swap_ab=True,
    )


def verify(
    cw: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    block_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    reference: torch.Tensor,
    g1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    g2_alphas: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_num_experts: int,
    ep_rank: int,
) -> None:
    """verify mode: run both CuTe epilogues on this call and compare each with trtllm-gen's output."""
    for variant in ("stock", "exact"):
        scratch = torch.empty_like(reference)
        run(
            cw, hidden_states, block_scale, topk_ids, topk_weights, scratch, g1_alphas,
            a2_gscale, g2_alphas, num_experts, top_k, local_num_experts, ep_rank,
            variant=variant,
        )
        _record(variant, reference, scratch, cw.get("layer_id", -1))
    _verify["elems"] += reference.numel()
    _verify["calls"] += 1
    if _verify["calls"] % 200 == 0:
        _log_verify()


def verify_rows(
    cw: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    block_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    reference,
    g1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    g2_alphas: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_num_experts: int,
    ep_rank: int,
) -> None:
    """verify mode, unfinalized calls (a post-GEMM2 hook or the caller reduces):
    compare CuTe's GEMM2 row of every local (token, k) with trtllm-gen's, both
    epilogues. `reference` is trtllm-gen's UnfinalizedMoEOutput."""
    ref_idx = reference.expanded_idx_to_permuted_idx.view(-1, top_k)
    ref_rows = reference.gemm2_permuted
    if reference.route_major:
        # [T*top_k] rows in route order: row (t, k) sits at t*top_k + k.
        num = ref_idx.shape[0]
        ref_idx = torch.where(
            ref_idx >= 0,
            torch.arange(num * top_k, device=ref_idx.device).view(num, top_k).to(ref_idx.dtype),
            ref_idx,
        )
    for variant in ("stock", "exact"):
        gemm2, e2p, _w, _h1b = _split_pipeline(
            cw, hidden_states, block_scale, topk_ids, topk_weights, g1_alphas,
            a2_gscale, g2_alphas, num_experts, top_k, local_num_experts, ep_rank,
            exact=variant == "exact",
        )
        cut_idx = e2p.view(-1, top_k)
        mask = (ref_idx >= 0) & (cut_idx >= 0)
        if bool((ref_idx >= 0).ne(cut_idx >= 0).any()):
            logger.warning("[cute-swapab verify] local (token, k) sets differ from trtllm-gen's")
        ref_sel = ref_rows[ref_idx.clamp(min=0).long()][mask]
        cut_sel = gemm2[cut_idx.clamp(min=0).long()][mask]
        _record(variant, ref_sel, cut_sel, cw.get("layer_id", -1))
    _verify["elems"] += int(ref_rows.shape[1]) * int(ref_idx.ge(0).sum().item())
    _verify["calls"] += 1
    if _verify["calls"] % 200 == 0:
        _log_verify()


def _record(variant: str, reference: torch.Tensor, candidate: torch.Tensor, layer_id: int) -> None:
    """Accumulate on the GPU, per variant:
    - elements and rows that differ (NaN == NaN);
    - the largest absolute difference;
    - the largest per-row relative L2 difference ||c - r|| / ||r||;
    - rows with relative L2 > 1e-2.
    The exact variant also keeps per-call (rows differing, max row rel-L2, rows, layer).
    """
    ref = reference.float()
    cand = candidate.float()
    same_nan = torch.isnan(ref) & torch.isnan(cand)
    diff = (ref != cand) & ~same_nan
    d = torch.where(diff, (cand - ref).abs(), torch.zeros_like(ref))
    row_rel = torch.nan_to_num(d.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6), nan=0.0)
    rows_differ = diff.any(dim=-1).sum().float()
    max_rel = row_rel.max() if row_rel.numel() else torch.zeros((), device=ref.device)
    stats = torch.stack(
        [
            diff.sum().float(),
            rows_differ,
            torch.nan_to_num(d, nan=0.0).max() if d.numel() else torch.zeros((), device=ref.device),
            max_rel,
            (row_rel > 1e-2).sum().float(),
        ]
    )
    acc = _verify["diff"].get(variant)
    if acc is None:
        _verify["diff"][variant] = stats
    else:
        _verify["diff"][variant] = torch.stack(
            [acc[0] + stats[0], acc[1] + stats[1], torch.maximum(acc[2], stats[2]),
             torch.maximum(acc[3], stats[3]), acc[4] + stats[4]]
        )
    if variant == "exact":
        _verify["calls_log"].append(
            (torch.stack([rows_differ, max_rel]), reference.shape[0], layer_id)
        )


def _log_verify() -> None:
    for variant in ("stock", "exact"):
        acc = _verify["diff"].get(variant)
        if acc is None:
            continue
        a = acc.tolist()
        logger.info(
            "[cute-swapab verify] %s epilogue: %d calls, %d elements: %d differ in %d rows; "
            "max |d| %.4g; max row rel-L2 %.4g; rows with rel-L2 > 1e-2: %d",
            variant,
            _verify["calls"],
            _verify["elems"],
            int(a[0]),
            int(a[1]),
            a[2],
            a[3],
            int(a[4]),
        )
    calls = _verify["calls_log"]
    _verify["calls_log"] = []
    if calls:
        per_call = torch.stack([c[0] for c in calls]).tolist()
        shown = 0
        for (rows_differ, rel), (_, m, layer) in zip(per_call, calls):
            if rows_differ > 0 and shown < 10:
                shown += 1
                logger.info(
                    "[cute-swapab verify] exact epilogue differs: layer %d, %d rows in call, "
                    "%d rows differ, max row rel-L2 %.4g",
                    layer,
                    m,
                    int(rows_differ),
                    rel,
                )


def _finalize_exact(
    gemm2: torch.Tensor,
    weights: torch.Tensor,
    e2p: torch.Tensor,
    output: torch.Tensor,
    top_k: int,
) -> None:
    """Top-k reduction in trtllm-gen's finalize arithmetic, via mtail's M1 kernel.

    trtllm-gen's finalize sums a token's local-expert rows with FMA in slot
    order (finalizeKernelVecLoad) or, at small batches (ceil(H/256) * tokens
    < 1184, top_k > 4), in kSplit interleaved groups that are added at the end
    (finalizeKernelSmallBatch). FlashInfer's moe_unpermute sums in slot order
    only, so ~0.6% of decode rows differed by one bf16 ulp in one element.
    M1's finalize_into reproduces both orders bit for bit; it leaves rows
    without a local expert untouched, so zero them first, as trtllm-gen does.
    """
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
    from vllm.models.deepseek_v32.nvidia.ops.moe_finalize import finalize_into

    unfinalized = UnfinalizedMoEOutput(
        gemm2_permuted=gemm2,
        expert_weights=weights,
        expanded_idx_to_permuted_idx=e2p.view(-1, top_k).contiguous(),
    )
    output.zero_()
    if not finalize_into(unfinalized, output, use_fma=True):
        raise RuntimeError("glm53 CuTe swap-AB: M1 finalize does not take this layout")


def _split_pipeline(
    cw: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    block_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    g1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    g2_alphas: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_num_experts: int,
    ep_rank: int,
    exact: bool,
    routing=None,
    h1b=None,
):
    """moe_sort -> gather FC1 (+SwiGLU, NVFP4 requant) -> FC2 with unfused rows.

    Returns (gemm2 rows [permuted, H] bf16 unweighted, moe_sort's [T, top_k]
    expanded->permuted map, float32 routing weights, the kh1b own-buffer
    address or 0).

    h1b (kh1b, a moex_tail.H1bTarget): FC2's epilogue pushes the one-k rows
    into moex a1f's Lamport combine (exact epilogue and route tile < 128 only;
    otherwise ignored and the returned address is 0). kdec1: also on a frecv
    round, where `routing` is frecv's CuTe slot: the producer then reads the
    slot's expanded -> permuted map, the same tensor returned to finPush.

    routing (mstep): moe_sort's outputs already written by frecv's dispatch
    (frecv.CuteSlot, route tile 32, permuted map in expanded indices); then
    moe_sort is not launched.
    """
    import cutlass  # noqa: F401  (FlashInfer's CuTe DSL launchers import it lazily)
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import (
        launch_finalize_gemm,
        launch_gather_gemm,
    )
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort
    from flashinfer.tllm_enums import ActivationType

    m = hidden_states.shape[0]
    x = hidden_states if hidden_states.dtype == torch.uint8 else hidden_states.view(torch.uint8)
    x = x.contiguous()
    x_sf = block_scale.view(torch.float8_e4m3fn).reshape(m, -1).contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    tile = route_tile()
    (g1_tiler, g1_cluster, g1_k), (g2_tiler, g2_cluster, g2_k) = _gemm_cfg(tile)
    early = None
    if routing is None:
        # htd3 H3': the vendored dispatch of this round published ids-ready flags; route early (same outputs)
        from vllm.models.deepseek_v32.nvidia.ops import htd3_a2a as _htd3

        if _htd3._EARLY[0] is not None:
            early = _htd3.early_route(
                ids, num_experts, top_k, ep_rank * local_num_experts, local_num_experts, tile, _pdl()
            )
    if routing is not None:
        if routing.tile != tile or routing.m != m or routing.top_k != top_k:
            raise RuntimeError(
                f"CuTe routing slot mismatch: tile {routing.tile} rows {routing.m} top_k "
                f"{routing.top_k} vs {tile} / {m} / {top_k}"
            )
        tile2e, lim, e2p, p2e, _npad, ntiles = routing.routing()
    elif early is not None:
        tile2e, lim, e2p, p2e, _npad, ntiles = early
    else:
        tile2e, lim, e2p, p2e, _npad, ntiles = moe_sort(
            token_selected_experts=ids,
            token_final_scales=weights,
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=ep_rank * local_num_experts,
            num_local_experts=local_num_experts,
            tile_tokens_dim=tile,
            enable_pdl=_pdl(),
        )
    if exact:
        # The fork: trtllm-gen's FC1 epilogue, and K=64 MMAs for both GEMMs
        # (trtllm-gen's sm100f cubins run K=64 on SM103 as well; FlashInfer
        # picks K=96 there, which rounds the FP32 accumulation elsewhere).
        from vllm.model_executor.layers.fused_moe.glm53_swapab.moe_swap_ab import (
            launch_finalize_gemm as finalize_gemm,
        )
        from vllm.model_executor.layers.fused_moe.glm53_swapab.moe_swap_ab import (
            launch_gather_gemm as gather,
        )

        alpha, global_scale, extra = cw["alpha2"], cw["one"], {"trtllm_exact": True}
        extra2 = {"mma_k64": True}
        sched = _sched_args()
        if sched:
            # kwsfc: CLC / m-major schedule (EW needs the static route-major one)
            _sched_log_once(_sched_mode()[1], tile, int(p2e.numel()) // tile)
            extra.update(sched)
        else:
            extra.update(_ew_args())
        extra.update(_fc1_tile_args(tile))
    else:
        gather, alpha, global_scale, extra = launch_gather_gemm, g1_alphas, a2_gscale, {}
        finalize_gemm, extra2 = launch_finalize_gemm, {}
    inter, inter_sf = gather(
        a=x,
        b=cw["w1"],
        a_scale=x_sf,
        b_scale=cw["w1_sf"],
        alpha=alpha,
        tile_idx_to_expert_idx=tile2e,
        tile_idx_to_mn_limit=lim,
        token_id_mapping=p2e,
        num_non_exiting_tiles=ntiles,
        global_scale=global_scale,
        topk=top_k,
        c_dtype="float4_e2m1fn",
        quantize_output=True,
        mma_tiler_mn=g1_tiler,
        cluster_shape_mn=g1_cluster,
        enable_pdl=_pdl(),
        activation_type=ActivationType.Swiglu.value,
        gated=True,
        k_steps=g1_k,
        **({"use_clc_scheduler": False} | extra),
    )
    h1b_args = {}
    h1b_own = 0
    if h1b is not None and exact and tile < 128:
        from vllm.models.deepseek_v32.nvidia.ops import moex_tail

        h1b_args = {"h1b": h1b._replace(idx=e2p.reshape(-1).contiguous())}
        h1b_own = int(h1b.own_addr)
        moex_tail.h1b_note(m // h1b.ep, bool(getattr(h1b, "frecv", False)))
    gemm2 = finalize_gemm(
        a=inter,
        b=cw["w2"],
        a_scale=inter_sf,
        b_scale=cw["w2_sf"],
        alpha=g2_alphas,
        tile_idx_to_expert_idx=tile2e,
        num_non_exiting_tiles=ntiles,
        tile_idx_to_mn_limit=lim,
        permuted_idx_to_expanded_idx=p2e,
        token_final_scales=weights,
        a_dtype="float4_e2m1fn",
        b_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        out_dtype="bfloat16",
        mma_tiler_mn=g2_tiler,
        cluster_shape_mn=g2_cluster,
        enable_pdl=_pdl(),
        use_fused_finalize=False,
        k_steps=g2_k,
        use_clc_scheduler=False,
        **extra2,
        **h1b_args,
    )
    return gemm2, e2p, weights, h1b_own


def run_unfinalized(
    cw: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    block_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    g1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    g2_alphas: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_num_experts: int,
    ep_rank: int,
    routing=None,
    h1b=None,
):
    """moe_sort -> gather FC1 -> FC2 with unfused rows; no finalize.

    Returns an UnfinalizedMoEOutput for a post-GEMM2 hook (moex's a1 / M1):
    - gemm2_permuted: [permuted rows, H] bf16, dense, unweighted (alpha only);
    - expanded_idx_to_permuted_idx: moe_sort's [T, top_k] int32 (-1 = not local);
    - expert_weights: the routing weights.
    FC2 is the last kernel on the stream, as a1's PDL wait requires.
    """
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput

    gemm2, e2p, _weights, h1b_own = _split_pipeline(
        cw, hidden_states, block_scale, topk_ids, topk_weights, g1_alphas, a2_gscale,
        g2_alphas, num_experts, top_k, local_num_experts, ep_rank,
        exact=epilogue() == "exact", routing=routing, h1b=h1b,
    )
    weights = topk_weights.contiguous()
    return UnfinalizedMoEOutput(
        gemm2_permuted=gemm2,
        expert_weights=weights,
        expanded_idx_to_permuted_idx=e2p.contiguous(),
        h1b_own=h1b_own,
    )
