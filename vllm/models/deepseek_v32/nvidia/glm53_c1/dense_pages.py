# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pages of the FP8 W8A8 dense layers 0-2 of the GLM-5.3 NVFP4 checkpoint.

Who calls this
--------------
``ffn_pages.pack_dense`` delegates here: the checkpoint reader
(``checkpoint.py``) hands over one rank's ``DenseShard`` (E4M3 gate and up
rows ``[1536, 6144]``, E4M3 down columns ``[6144, 1536]``, and the six per-tensor FP32
scalars of the checkpoint), and :func:`pack_dense_w8a8` returns the dense operator's
inputs.

How W8A8 fits the FP8 dense kernel's pages
------------------------------------------
The FP8 dense FFN kernel streams E4M3 weight pages whose
trailers carry one FP32 scale per 128 x 128 block, converts the E4M3 values to BF16
exactly, multiplies them with BF16 activation planes, and folds each block's FP32
partial sum into its accumulator with that block's scale (``fma(partial, scale,
acc)``). Stock vLLM computes this checkpoint's dense layers as FP8 W8A8 with per-tensor
scales: ``BF16(sum(xq * w) * a * s)`` with
``xq = e4m3(x * RN(1 / a))``. Because E4M3 values are exact in BF16 and their products
exact in FP32, the same pages express it once the activation planes hold ``xq``:

- weights: vLLM's load-time ``requantize_with_max_scale`` of gate and up to
  ``s13 = max(s_gate, s_up)`` (unchanged bytes when the scales are equal); down as
  stored;
- block scales: every block of gate and up carries ``RN(a13 * s13)`` and every block of
  down ``RN(a_down * s_down)``, so the kernel's epilogue applies vLLM's
  ``a * s`` once per block (the order of FP32 roundings may differ, which the contract
  allows);
- ``act_inv_scales``: FP32 ``[2]`` = ``RN(1 / a13)``, ``RN(1 / a_down)``, the static
  inverted scales the W8A8 kernel multiplies the two activation planes by before it
  rounds them to E4M3, with ``a13 = max(in_gate, in_up)`` as vLLM's fused input scale.

The page bytes and shapes are the FP8 kernel's (``pack_dense_up_pages``,
``pack_dense_down_records`` of ``pages``); only the values differ.

vLLM's load-time processing itself (:func:`requantize_with_max_scale`,
:func:`load_dense`) is defined here, so the weight cache's ffn digest, which hashes this
file, covers every byte the pages depend on; the W8A8 per-token reference
re-exports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import torch

from . import pages


if TYPE_CHECKING:  # the reader's shard type (checkpoint.py)
    from .checkpoint import DenseShard

#: Largest finite E4M3 magnitude.
E4M3_MAX = 448.0

@dataclass(frozen=True)
class W8A8Dense:
    """One rank's dense weights and scales after vLLM's load-time processing.

    ``gate`` and ``up`` are E4M3 ``[1536, 6144]`` requantized to ``s13``; ``down`` is E4M3
    ``[6144, 1536]``. Scales are FP32 0-d tensors: the fused ``s13`` and ``a13``, and
    ``down``'s own ``s_down`` and ``a_down``.
    """

    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    s13: torch.Tensor
    a13: torch.Tensor
    s_down: torch.Tensor
    a_down: torch.Tensor

def e4m3(values: torch.Tensor) -> torch.Tensor:
    """Saturating round-to-nearest-even E4M3 of FP32 values."""

    return values.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)

def inverse(scale: torch.Tensor) -> torch.Tensor:
    """``RN_fp32(1 / scale)``, the inverted scale vLLM's static quantization multiplies by."""

    return (1.0 / scale.float()).float()

def requantize_with_max_scale(
    weights: tuple[torch.Tensor, ...], scales: tuple[torch.Tensor, ...]
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """vLLM's ``requantize_with_max_scale`` of the shards of one fused FP8 linear.

    Parameters
    ----------
    weights : tuple[torch.Tensor, ...]
        E4M3 row blocks (gate, then up).
    scales : tuple[torch.Tensor, ...]
        Their FP32 0-d ``weight_scale``.

    Returns
    -------
    tuple[tuple[torch.Tensor, ...], torch.Tensor]
        The requantized E4M3 blocks and the fused scale ``max(scales)``. With equal scales
        the blocks are returned unchanged, as vLLM skips the requantization.
    """

    stacked = torch.stack([scale.float() for scale in scales])
    largest = stacked.max()
    if bool((stacked == stacked[0]).all()):
        return weights, largest
    reciprocal = inverse(largest)
    # per_tensor_dequantize: an FP16 tensor times the FP32 0-d scale stays FP16 (one
    # rounding); scaled_fp8_quant then multiplies its FP32 value by RN(1 / max).
    requantized = tuple(
        e4m3((weight.to(torch.float16) * scale.float()).float() * reciprocal)
        for weight, scale in zip(weights, scales, strict=True)
    )
    return requantized, largest

def load_dense(
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    gate_scale: torch.Tensor,
    up_scale: torch.Tensor,
    down_scale: torch.Tensor,
    gate_input_scale: torch.Tensor,
    up_input_scale: torch.Tensor,
    down_input_scale: torch.Tensor,
) -> W8A8Dense:
    """Apply vLLM's load-time processing to one rank's checkpoint dense slice.

    Parameters
    ----------
    gate, up, down : torch.Tensor
        E4M3 ``[1536, 6144]``, ``[1536, 6144]`` and ``[6144, 1536]`` (the reader's
        ``DenseShard``).
    gate_scale, up_scale, down_scale : torch.Tensor
        FP32 0-d per-tensor ``weight_scale``.
    gate_input_scale, up_input_scale, down_input_scale : torch.Tensor
        FP32 0-d static ``input_scale``.
    """

    (gate_q, up_q), s13 = requantize_with_max_scale((gate, up), (gate_scale, up_scale))
    return W8A8Dense(
        gate=gate_q,
        up=up_q,
        down=down,
        s13=s13,
        a13=torch.maximum(gate_input_scale.float(), up_input_scale.float()),
        s_down=down_scale.float(),
        a_down=down_input_scale.float(),
    )

#: Block-scale grids of one rank's gate/up (``[12, 48]``) and down (``[48, 12]``) pages.
UP_SCALE_SHAPE = (pages.DENSE_SHARD // 128, 48)  # (12, 48) at TP8, (24, 48) at TP4

DOWN_SCALE_SHAPE = (48, pages.DENSE_SHARD // 128)

def pack_dense_w8a8(shard: DenseShard) -> dict[str, torch.Tensor]:
    """Return the W8A8 dense operator's inputs of one rank and layer.

    Parameters
    ----------
    shard : DenseShard
        The reader's logical dense shard (E4M3 weights and FP32 0-d scales).

    Returns
    -------
    dict[str, torch.Tensor]
        ``gamma`` (BF16 ``[6144]``), ``dense_up`` and ``dense_down`` (the FP8 dense
        kernel's flat uint8 page buffers) and ``act_inv_scales`` (FP32 ``[2]``).
    """

    dense = load_dense(
        shard.gate,
        shard.up,
        shard.down,
        shard.gate_scale,
        shard.up_scale,
        shard.down_scale,
        shard.gate_input_scale,
        shard.up_input_scale,
        shard.down_input_scale,
    )
    device = shard.gate.device
    up_scale = (dense.a13 * dense.s13).float().to(device)
    down_scale = (dense.a_down * dense.s_down).float().to(device)
    up_blocks = torch.full(UP_SCALE_SHAPE, float(up_scale), dtype=torch.float32, device=device)
    down_blocks = torch.full(DOWN_SCALE_SHAPE, float(down_scale), dtype=torch.float32, device=device)
    return {
        "gamma": shard.gamma.to(torch.bfloat16),
        "dense_up": pages.pack_dense_up_pages(dense.gate, up_blocks, dense.up, up_blocks).view(-1),
        "dense_down": pages.pack_dense_down_records(dense.down, down_blocks).view(-1),
        "act_inv_scales": torch.stack((inverse(dense.a13), inverse(dense.a_down))).float().to(device),
    }
