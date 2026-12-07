# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused residual add + RMSNorm that takes part in the decode step's PDL chain.

The C++ `fused_add_rms_norm` neither waits on nor triggers programmatic
dependent launch, so the projection after it (MLA q_a/kv_a, the MoE router and
shared expert) cannot start streaming its weights while the norm runs, and the
norm cannot start before its predecessor drains. This Triton kernel waits on its
predecessor (gdc_wait) and lets its dependents launch at once
(gdc_launch_dependents), like vLLM's other decode Triton kernels.

Math matches the C++ kernel: z = bf16(x + r) (stored as the new residual),
s = rsqrt(sum(z^2) / H + eps) in FP32, out = bf16(z * s * w) with one rounding.
Only the order of the sum of squares differs (Q2).
"""

import torch

from vllm.triton_utils import tl, triton


def _early() -> bool:
    from vllm.models.deepseek_v32.common.kernels import pdl_prologue_on

    return pdl_prologue_on()


@triton.jit
def _pdl_add_rms_norm_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    x_stride,
    r_stride,
    n,
    eps,
    BLOCK: tl.constexpr,
    EARLY: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    if EARLY:
        # fuse2: dependents launch at once and the per-layer norm weight (a DRAM miss in
        # decode) loads before the wait; same arithmetic.
        tl.extra.cuda.gdc_launch_dependents()
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.extra.cuda.gdc_wait()
    else:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + row * r_stride + offs, mask=mask, other=0.0)
    z = (x.to(tl.float32) + r.to(tl.float32)).to(r_ptr.dtype.element_ty)
    tl.store(r_ptr + row * r_stride + offs, z, mask=mask)
    zf = z.to(tl.float32)
    var = tl.sum(zf * zf, axis=0) / n
    s = tl.math.rsqrt(var + eps)
    if not EARLY:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        x_ptr + row * x_stride + offs,
        (zf * s * w).to(x_ptr.dtype.element_ty),
        mask=mask,
    )


def pdl_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """In place like `torch.ops._C.fused_add_rms_norm`: residual <- x + residual,
    x <- rmsnorm(residual) * weight. Returns None when the inputs do not fit."""
    if (
        x.dim() != 2
        or x.shape != residual.shape
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.stride(1) != 1
        or residual.stride(1) != 1
        or not weight.is_contiguous()
        or weight.shape[0] != x.shape[1]
        or x.shape[1] > 16384
    ):
        return None
    m, n = x.shape
    if m == 0:
        return x, residual
    block = triton.next_power_of_2(n)
    _pdl_add_rms_norm_kernel[(m,)](
        x,
        residual,
        weight,
        x.stride(0),
        residual.stride(0),
        n,
        eps,
        BLOCK=block,
        EARLY=_early(),
        num_warps=8,
        launch_pdl=True,
    )
    return x, residual
