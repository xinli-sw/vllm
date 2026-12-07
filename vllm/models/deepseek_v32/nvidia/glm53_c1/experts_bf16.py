# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer 78's routed experts as vLLM holds them: the dense BF16 expert layout.

The problem
-----------
GLM-5.3-NVFP4 keeps its multi-token-prediction (MTP) layer 78 unquantized. In the
host-engine aggregate (stock ``vllm serve`` prefill and the one-user decode in one TP8
server) vLLM loads that layer's drafter MoE with its
Triton unquantized backend (``"moe_backend": "triton"`` in ``--speculative-config``),
which keeps the checkpoint's row order in two dense BF16 tensors per rank:

- ``w13`` ``[256, 512, 6144]``: per expert, this rank's 256 gate rows (``w1``), then its
  256 up rows (``w3``), each over the 6144 hidden columns;
- ``w2`` ``[256, 6144, 256]``: per expert, the 6144 hidden rows over this rank's 256
  intermediate columns.

The decode's layer-78 MoE (``kernel_bf16.py``) must read exactly those bytes: a second
copy of the routed experts is not allowed. Its ``"dense"`` build streams them in place
through two TMA descriptors (``authoring/fragments_bf16.py``), and its results are
bitwise the packed build's (the weight cache's register-A pages) on the same weights.

What this module does
---------------------
:func:`materialize` checks vLLM's two tensors (shape, dtype, device, density,
alignment), never copies them, and encodes the two descriptors into a 256-byte device
buffer, ``expert_maps``. The returned :class:`DenseBf16Experts` hands the same tensors
back (``w13()``/``w2()``, which the host-side expert sharing re-points vLLM's parameters
at: a no-op here) and the fused MoE's inputs (:meth:`DenseBf16Experts.kernel_inputs`):
``routed_up`` and ``routed_down`` (byte views of ``w13`` and ``w2``, the same byte
counts as the packed pages) and ``expert_maps``.

The descriptors (innermost dimension first, byte units, 128-byte swizzle):

- Up: ``(128 K bytes, 256 x 512 rows, 96 K lines)``, strides ``(12288, 128)``, box
  ``(128, 16, 8)``: 16 rows of one expert's gate (or up) block over K 512, landing as
  ``[K line][row][128 bytes]``.
- Down: ``(128, 256 x 6144 rows, 4 K lines)``, strides ``(512, 128)``, box ``(128, 48,
  4)``: one CTA's 48 hidden rows over K 256, as ``[K line][row][128 bytes]``.

The descriptors embed the tensors' addresses, so vLLM must not move or free them while
the decode can run (the aggregate refuses sleep mode and weight reloading).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from .topology import TOPOLOGY
from .expert_layout_fp8 import _encode_uint8_tensor_map


EXPERTS = 256

HIDDEN = 6144

SHARD = TOPOLOGY.expert_shard  # this rank's intermediate columns (2048 / TP: 256 at TP8, 512 at TP4)

#: vLLM's per-rank tensors (Triton unquantized MoE, checkpoint order, dense).
W13_SHAPE = (EXPERTS, 2 * SHARD, HIDDEN)

W2_SHAPE = (EXPERTS, HIDDEN, SHARD)

LINE = 128  # bytes of one swizzled K line

UP_MAP_DIMS = (LINE, EXPERTS * 2 * SHARD, HIDDEN * 2 // LINE)

UP_MAP_STRIDES = (HIDDEN * 2, LINE)

UP_MAP_BOX = (LINE, 16, 8)

DOWN_MAP_DIMS = (LINE, EXPERTS * HIDDEN, SHARD * 2 // LINE)

DOWN_MAP_STRIDES = (SHARD * 2, LINE)

DOWN_MAP_BOX = (LINE, 48, 4)

#: ``expert_maps``: the Up descriptor, then the Down descriptor (``kernel_bf16.EXPERT_MAPS_BYTES``).
EXPERT_MAPS_BYTES = 256

@dataclass(frozen=True, slots=True)
class DenseBf16Experts:
    """vLLM's layer-78 routed experts and the descriptors the dense fused MoE reads them through.

    Parameters
    ----------
    w13_tensor, w2_tensor : torch.Tensor
        vLLM's tensors (:data:`W13_SHAPE`, :data:`W2_SHAPE`), held, never copied.
    expert_maps : torch.Tensor
        ``uint8 [256]`` on the same device: the Up and Down ``CUtensorMap``.
    """

    w13_tensor: torch.Tensor
    w2_tensor: torch.Tensor
    expert_maps: torch.Tensor

    def w13(self) -> torch.Tensor:
        """Return vLLM's ``w13`` itself (re-pointing the host's parameter at it changes nothing)."""

        return self.w13_tensor

    def w2(self) -> torch.Tensor:
        """Return vLLM's ``w2`` itself."""

        return self.w2_tensor

    def kernel_inputs(self) -> dict[str, torch.Tensor]:
        """Return the dense fused MoE's routed inputs: byte views of ``w13``/``w2`` and ``expert_maps``."""

        return {
            "routed_up": self.w13_tensor.view(torch.uint8).view(-1),
            "routed_down": self.w2_tensor.view(torch.uint8).view(-1),
            "expert_maps": self.expert_maps,
        }

def _check(name: str, tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
    """Require one of vLLM's tensors to be a dense, 16-byte aligned CUDA BF16 tensor of ``shape``."""

    if tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16 {shape}, got {tensor.dtype} {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be dense (a backend that repacks the experts is not supported)")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be on a CUDA device")
    if tensor.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned (TMA)")

def expert_maps(w13_address: int, w2_address: int) -> torch.Tensor:
    """Encode the Up and Down descriptors for ``w13`` and ``w2`` at these addresses (CPU ``uint8 [256]``).

    Parameters
    ----------
    w13_address, w2_address : int
        Device addresses of expert 0's ``w13`` and ``w2`` (16-byte aligned).

    Returns
    -------
    torch.Tensor
        The two ``CUtensorMap``, Up first (module docstring).
    """

    up = _encode_uint8_tensor_map(w13_address, UP_MAP_DIMS, UP_MAP_STRIDES, UP_MAP_BOX, "dense BF16 Up pages")
    down = _encode_uint8_tensor_map(w2_address, DOWN_MAP_DIMS, DOWN_MAP_STRIDES, DOWN_MAP_BOX,
                                    "dense BF16 Down records")
    return torch.cat((up, down))

def materialize(w13: torch.Tensor, w2: torch.Tensor) -> DenseBf16Experts:
    """Validate vLLM's layer-78 routed experts in place and encode their descriptors.

    Parameters
    ----------
    w13 : torch.Tensor
        vLLM's ``w13_weight`` data, BF16 :data:`W13_SHAPE` (gate rows, then up rows).
    w2 : torch.Tensor
        vLLM's ``w2_weight`` data, BF16 :data:`W2_SHAPE`, on the same device.

    Returns
    -------
    DenseBf16Experts
        The same tensors and the new ``expert_maps`` buffer.

    Raises
    ------
    ValueError
        For a tensor of another shape, dtype or device, a non-dense or misaligned one.
    """

    _check("w13", w13, W13_SHAPE)
    _check("w2", w2, W2_SHAPE)
    if w13.device != w2.device:
        raise ValueError(f"w13 ({w13.device}) and w2 ({w2.device}) must be on one device")
    maps = expert_maps(w13.data_ptr(), w2.data_ptr()).to(w13.device)
    return DenseBf16Experts(w13, w2, maps)

__all__ = ["DenseBf16Experts", "EXPERT_MAPS_BYTES", "W13_SHAPE", "W2_SHAPE", "expert_maps", "materialize"]
