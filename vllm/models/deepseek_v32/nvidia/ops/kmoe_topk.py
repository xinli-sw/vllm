# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""kmoe B2: the GLM-5.3 MoE router top-k on one warp per token (csrc/kmoe_topk.cu), PDL-chained after the router
GEMM, in place of _moe_C.grouped_topk's block kernel (VLLM_KMOE_TOPK, default off).

  0      off (default): the stock fused grouped top-k
  1      on for every call that matches (sigmoid + e_score_correction_bias, n_group = topk_group = 1, <= 256
         experts, top-4/6/8, fp32 logits and bias)
  ab     lock-step A/B (arm 0 stock, arm 1 kmoe); FULL graphs per arm

Bit-identical to the stock op (ids, fp32 weights, padding rows -1 / 0): the same math (kmhead's verified port),
built without fast math. Pricing at MID: the stock top-k ends ~3.3 us after the router GEMM (gates the dispatch in
55-80% of layers); one warp per token after a PDL hop should take ~1.3-1.6 us.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_CSRC = Path(__file__).parent / "csrc" / "kmoe_topk.cu"
_FEATURE = "kmoetopk"


@functools.cache
def mode() -> str:
    raw = os.environ.get("VLLM_KMOE_TOPK", "0").strip().lower() or "0"
    if raw not in ("0", "1", "ab"):
        logger.warning("VLLM_KMOE_TOPK=%s not understood; 0", raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_KMOE_TOPK=ab needs lockstep_ab; 1")
            raw = "1"
    if raw != "0":
        logger.info("kmoe: router top-k on one warp per token (kmoe_topk.cu): %s", raw)
    return raw


def min_rows() -> int:
    """kmoe2 row gate (VLLM_KMOE_TOPK_MIN_ROWS, default 0 = no gate): B2 runs only on calls with at least this many
    router rows (tokens per rank; decided per captured graph size). Below it the stock top-k runs."""
    return int(os.environ.get("VLLM_KMOE_TOPK_MIN_ROWS", "0") or 0)


# kwsfc (2026-11-26): stock _moe_C.grouped_topk runs its BLOCK kernel only for calls of <= 1024 rows when E >= 256
# (csrc/moe/grouped_topk_kernels.cu single_group_topk::detail::launch); larger calls use its WARP kernel, which rebuilds
# the unbiased score as (selection - bias). With GLM-5.3's e_score_correction_bias of 8-35 that reconstruction rounds
# the routing weights by up to ~6e-6 relative (ids unchanged), so stock itself returns different weights for the same
# token in a 1024-row vs a 1025-row call. B2 is the block kernel's math, bit for bit; above 1024 rows it would differ
# from stock at that rounding level. Keep B2 to the calls where stock runs the block kernel: bit-identical everywhere.
_STOCK_BLOCK_MAX_ROWS = 1024


def active(rows: int | None = None) -> bool:
    m = mode()
    if m == "0":
        return False
    if rows is not None and rows < min_rows():
        return False
    if rows is not None and rows > _STOCK_BLOCK_MAX_ROWS:
        return False
    if m == "1":
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is not None and lab.current_arm() == 1


@functools.cache
def _module():
    """JIT-build csrc/kmoe_topk.cu with FlashInfer's toolchain, WITHOUT fast math (IEEE tanhf / division, as
    vLLM's _moe_C), so the top-k math compiles to the stock kernel's arithmetic."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"kmoe_topk_{digest}_nf",
        [_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
        use_fast_math=False,
    )
    return spec.build_and_load()


def matches(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None,
    scoring_func: str,
    num_expert_group: int,
    topk_group: int,
    topk: int,
) -> bool:
    return (
        scoring_func == "sigmoid"
        and e_score_correction_bias is not None
        and num_expert_group == 1
        and topk_group == 1
        and topk in (4, 6, 8)
        and gating_output.dim() == 2
        and gating_output.dtype == torch.float32
        and gating_output.shape[1] <= 256
        and gating_output.is_cuda
        and e_score_correction_bias.dtype == torch.float32
    )


def topk(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    is_padding: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(topk_weights fp32 [n, topk], topk_ids int32 [n, topk]), as _moe_C.grouped_topk returns them."""
    n = gating_output.shape[0]
    logits = gating_output.contiguous()
    w = torch.empty((n, topk), dtype=torch.float32, device=logits.device)
    ids = torch.empty((n, topk), dtype=torch.int32, device=logits.device)
    pad = None
    if is_padding is not None:
        pad = is_padding if is_padding.dtype == torch.bool else is_padding.to(torch.bool)
        pad = pad.contiguous()
    import tvm_ffi

    with tvm_ffi.use_torch_stream(torch.cuda.current_stream(logits.device)):
        _module().kmoe_topk(
            logits,
            e_score_correction_bias.contiguous(),
            pad,
            w,
            ids,
            bool(renormalize),
            float(routed_scaling_factor),
            True,
        )
    return w, ids
