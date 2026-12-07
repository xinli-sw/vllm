# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-expert add folded into the next fused add + RMSNorm (fuse L4).

A GLM-5.3 MoE layer ends with `shared + routed` (a separate elementwise kernel
after the shared/routed join), and the next decoder layer starts with the fused
residual add + RMSNorm of that sum. This kernel does both in one PDL-chained
launch, without writing the intermediate sum:

    t = bf16(shared + routed)            (torch's bf16 add: FP32 sum, one rounding)
    z = bf16(t + residual)               (stored as the new residual)
    out = bf16(z * rsqrt(sum(z^2) / H + eps) * w)   (FP32, one rounding)

The roundings are the stock ones, and the reduction is the same Triton
`tl.sum` tree as `pdl_add_rms_norm.py` (gemm's PDL hook, the TP 1 decode path),
so at TP 1 the output is bit-identical to the stock add + PDL norm. Against the
C++ `fused_add_rms_norm` (the TP > 1 sequence-parallel path) only the order of
the sum of squares differs (Q2). `out` is written into `shared` in place.
"""

import torch

from vllm.triton_utils import tl, triton


def _early() -> bool:
    from vllm.models.deepseek_v32.common.kernels import pdl_prologue_on

    return pdl_prologue_on()


@triton.jit
def _pdl_add3_rms_norm_kernel(
    a_ptr,
    b_ptr,
    r_ptr,
    w_ptr,
    a_stride,
    b_stride,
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
    a = tl.load(a_ptr + row * a_stride + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + row * b_stride + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + row * r_stride + offs, mask=mask, other=0.0)
    t = (a.to(tl.float32) + b.to(tl.float32)).to(r_ptr.dtype.element_ty)
    z = (t.to(tl.float32) + r.to(tl.float32)).to(r_ptr.dtype.element_ty)
    tl.store(r_ptr + row * r_stride + offs, z, mask=mask)
    zf = z.to(tl.float32)
    var = tl.sum(zf * zf, axis=0) / n
    s = tl.math.rsqrt(var + eps)
    if not EARLY:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        a_ptr + row * a_stride + offs,
        (zf * s * w).to(a_ptr.dtype.element_ty),
        mask=mask,
    )


def pdl_fused_add3_rms_norm(
    shared: torch.Tensor,
    routed: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """residual <- bf16(bf16(shared + routed) + residual); shared <- rmsnorm(residual) * w.
    Returns (shared, residual), or None when the inputs do not fit (caller falls back)."""
    if (
        shared.dim() != 2
        or shared.shape != routed.shape
        or shared.shape != residual.shape
        or shared.dtype != torch.bfloat16
        or routed.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or shared.stride(1) != 1
        or routed.stride(1) != 1
        or residual.stride(1) != 1
        or not weight.is_contiguous()
        or weight.shape[0] != shared.shape[1]
        or shared.shape[1] > 16384
    ):
        return None
    m, n = shared.shape
    if m == 0:
        return shared, residual
    block = triton.next_power_of_2(n)
    _pdl_add3_rms_norm_kernel[(m,)](
        shared,
        routed,
        residual,
        weight,
        shared.stride(0),
        routed.stride(0),
        residual.stride(0),
        n,
        eps,
        BLOCK=block,
        EARLY=_early(),
        num_warps=8,
        launch_pdl=True,
    )
    return shared, residual
