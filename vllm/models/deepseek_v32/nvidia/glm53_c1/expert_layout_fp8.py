# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The helpers the NVFP4 and BF16 in-place expert layouts take from the FP8 expert layout module."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


TMAP_BYTES = 128


@dataclass(frozen=True, slots=True)
class RoutedSizes:
    """Byte sizes of one layer's routed buffers as the kernels bind them.

    Parameters
    ----------
    routed_up, routed_down : int
        ``routed_up`` and ``routed_down`` bytes (the host preparer's
        ``kRoutedUpBytes``/``kRoutedDownBytes``).
    up_expert_stride : int
        Bytes between two experts in ``routed_up`` (what the MoE L2 prefetch walks).
    """

    routed_up: int
    routed_down: int
    up_expert_stride: int


def _encode_uint8_tensor_map(address: int, dims: Sequence[int], strides: Sequence[int], box: Sequence[int],
                             what: str) -> torch.Tensor:
    """Encode a 128-byte-swizzled ``uint8`` TMA descriptor (128 bytes, on the CPU).

    Parameters
    ----------
    address : int
        Device address of the tensor's first byte (16-byte aligned).
    dims, strides, box : Sequence[int]
        Global sizes (innermost first), the byte strides of dimensions 1 and up,
        and the box sizes, as ``cuTensorMapEncodeTiled`` takes them.
    what : str
        The descriptor's name, for the error.
    """

    import ctypes

    from cuda.bindings import driver

    error, tensor_map = driver.cuTensorMapEncodeTiled(
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        len(dims),
        address,
        [driver.cuuint64_t(value) for value in dims],
        [driver.cuuint64_t(value) for value in strides],
        [driver.cuuint32_t(value) for value in box],
        [driver.cuuint32_t(1)] * len(dims),
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if error != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled ({what}) failed: {error}")
    raw = bytes((ctypes.c_ubyte * TMAP_BYTES).from_address(tensor_map.getPtr()))
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)
