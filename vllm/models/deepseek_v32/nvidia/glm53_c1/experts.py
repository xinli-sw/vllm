# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host-engine aggregate's routed experts of the NVFP4 cycle: one selection for two kernels.

The problem
-----------
In host-engine aggregate serving (stock ``vllm serve`` prefill and the MTP
decode in one TP8 server) the decode reads vLLM's
routed experts in place. The FP8 cycle code (the rank worker and the MTP cycle
graph) selects *one* expert layout for the whole cycle from
the host's buffers (every buffer's ``layout`` attribute must be the same object) and
passes it to every MoE registration. The NVFP4 checkpoint's routed experts come in two
forms, so two kernels read two layouts:

- layers 3-77: vLLM's FLASHINFER_CUTLASS NVFP4 tensors, read by the four-token NVFP4 MoE's
  in-place build (``expert_layout_nvfp4.VLLM_FLASHINFER_CUTLASS``);
- layer 78 (MTP): vLLM's Triton BF16 tensors, read by the one-token BF16 MoE's ``"dense"``
  build (``bf16_layout``), or, with ``GLM53_FP8_DRAFT_MOE=1``, cast once into the FP8
  one-token MoE's packed pages (``fp8_draft``), which that kernel reads instead.

What this module does
---------------------
:data:`VLLM_HOST_EXPERTS` is the one layout object both kinds of buffers report: the FP8
cycle selects it, and the NVFP4 MoE registrations of the MTP cycle
translate it into each kernel's build option. :class:`HostExpertBuffers` wraps one
layer's buffers (either kind) with that ``layout`` and forwards the views the host adapter
re-points (no-ops: the buffers hold vLLM's own tensors) and the kernel inputs the cycle's
loader binds. Nothing is copied, except layer 78's FP8 cast when it is switched on.

The layout object implements only what the FP8 cycle code reads from a layout: ``key``
and ``sizes()`` (the routed buffer sizes and the expert stride an attention-side MoE L2
prefetch would walk; that prefetch is not built for in-place experts).
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import torch

from . import experts_bf16 as bf16_layout
from .experts_bf16 import DenseBf16Experts
from .expert_layout_fp8 import RoutedSizes
from .experts_nvfp4 import ROUTED_DOWN_BYTES, ROUTED_UP_BYTES, VLLM_FLASHINFER_CUTLASS, Nvfp4VllmLayout, VllmNvfp4Experts

# --- in-place expert layouts ---

@dataclass(frozen=True, eq=False)
class HostExpertsLayout:
    """The cycle-wide layout of the host's routed experts (module docstring).

    Parameters
    ----------
    key : str
        Identity reported in errors and logs.
    nvfp4 : Nvfp4VllmLayout
        The NVFP4 layers' in-place layout (the four-token MoE's ``expert_layout``).
    draft_build : str
        The layer-78 BF16 MoE's ``expert_layout`` build option.
    """

    key: str
    nvfp4: Nvfp4VllmLayout
    draft_build: str = "dense"

    def sizes(self) -> RoutedSizes:
        """Return the NVFP4 layers' routed buffer sizes and expert stride (vLLM's dense ``w13``)."""

        return RoutedSizes(
            routed_up=ROUTED_UP_BYTES, routed_down=ROUTED_DOWN_BYTES, up_expert_stride=ROUTED_UP_BYTES // 256
        )

#: vLLM's FLASHINFER_CUTLASS NVFP4 experts (layers 3-77) and Triton BF16 experts (layer 78).
VLLM_HOST_EXPERTS = HostExpertsLayout("vllm_flashinfer_cutlass_host", VLLM_FLASHINFER_CUTLASS)

@dataclass(frozen=True, eq=False)
class HostExpertBuffers:
    """One layer's host experts (NVFP4 or BF16) under the cycle-wide layout (module docstring).

    Parameters
    ----------
    buffers : VllmNvfp4Experts or DenseBf16Experts or Fp8DraftExperts or Fp8ColocatedDraftExperts
        The layer's in-place views of vLLM's tensors (layer 78's FP8 cast with the FP8
        draft MoE: packed pages at TP8, colocated buffers at TP4).
    layout : HostExpertsLayout
        The cycle-wide layout the FP8 cycle code selects.
    """

    buffers: VllmNvfp4Experts | DenseBf16Experts
    layout: HostExpertsLayout = VLLM_HOST_EXPERTS

    def w13(self) -> torch.Tensor:
        """Return vLLM's ``w13`` (the adapter's re-point is a no-op)."""

        return self.buffers.w13()

    def w13_scale(self) -> torch.Tensor:
        """Return vLLM's ``w13`` block scales (NVFP4 layers only)."""

        if not isinstance(self.buffers, VllmNvfp4Experts):
            raise ValueError("the BF16 MTP layer's experts have no block scales")
        return self.buffers.w13_scale()

    def w2(self) -> torch.Tensor:
        """Return vLLM's ``w2``."""

        return self.buffers.w2()

    def w2_scale(self) -> torch.Tensor:
        """Return vLLM's ``w2`` block scales (NVFP4 layers only)."""

        if not isinstance(self.buffers, VllmNvfp4Experts):
            raise ValueError("the BF16 MTP layer's experts have no block scales")
        return self.buffers.w2_scale()

    def kernel_inputs(self) -> dict[str, torch.Tensor]:
        """Return the layer's MoE inputs that replace the weight cache's (``binding.load_ffn``)."""

        return self.buffers.kernel_inputs()

__all__ = ["HostExpertBuffers", "HostExpertsLayout", "VLLM_HOST_EXPERTS"]


# --- materialize_experts (the served branches) ---


def materialize_experts(
    layer: int,
    w13: torch.Tensor,
    w13_scale: torch.Tensor | None,
    w2: torch.Tensor,
    w2_scale: torch.Tensor | None,
    extras: Mapping[str, torch.Tensor] | None = None,
) -> HostExpertBuffers:
    """Keep one layer's experts where vLLM holds them (the served branches).

    Layers 3-77: vLLM's FLASHINFER_CUTLASS NVFP4 tensors (``--moe-backend flashinfer_cutlass``), read in place by the
    four-token NVFP4 MoE; layer 78: vLLM's Triton BF16 tensors (``"moe_backend": "triton"`` in the speculative
    config), read in place by the one-token BF16 MoE through two TMA descriptors. The opt-in FP8
    draft MoE (``GLM53_FP8_DRAFT_MOE=1``) is not served and not implemented here.

    Parameters
    ----------
    layer : int
        Decoder layer (3-77 NVFP4, 78 BF16).
    w13, w13_scale, w2, w2_scale : torch.Tensor or None
        vLLM's tensors (``None`` scales for the BF16 MTP layer).
    extras : Mapping[str, torch.Tensor] or None
        The NVFP4 layers' per-expert global and input scales (``EXTRAS``).
    """

    nvfp4 = w13.dtype == torch.uint8
    if nvfp4 != (w13_scale is not None and w2_scale is not None and bool(extras)):
        raise ValueError(f"layer {layer}: NVFP4 experts need block and per-expert scales; BF16 experts have none")
    if not nvfp4 and w13.dtype != torch.bfloat16:
        raise ValueError(f"layer {layer}: experts of dtype {w13.dtype}, expected NVFP4 codes or BF16")
    if nvfp4:
        assert w13_scale is not None and w2_scale is not None and extras
        return HostExpertBuffers(VLLM_HOST_EXPERTS.nvfp4.materialize(w13, w13_scale, w2, w2_scale, extras))
    return HostExpertBuffers(bf16_layout.materialize(w13, w2))


#: The routed-expert buffers the loaders bind.
RoutedExpertBuffers = HostExpertBuffers
