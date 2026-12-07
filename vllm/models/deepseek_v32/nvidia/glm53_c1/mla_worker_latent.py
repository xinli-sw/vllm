# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode latent cache's two dtypes and the E4M3 cast they share.

Each MLA worker keeps one compressed latent row of 512 values per cached token
(``kv_cache``) next to the 64-value RoPE key (``pe_cache``, always BF16). The
latent cache has two dtypes, chosen once per decode server by
``--latent-cache-dtype``:

- ``bf16``: ``kv_cache`` is ``[capacity, 512]`` BF16.
- ``fp8_e4m3``: ``kv_cache`` is ``[capacity, 512]`` E4M3 (stored as ``uint8``)
  with one per-tensor scale fixed at 1.0, TRT-LLM's E4M3 MLA cache (and
  SGLang's default on B200). A row is its BF16 latent cast with satfinite
  round-to-nearest; a reader uses the E4M3 values as they are.

vLLM's ``fp8_ds_mla`` cache instead keeps one FP32 scale per row and 128
columns (``scale = max(amax / 448, FLT_MIN)``, vLLM
``csrc/libtorch_stable/cache_kernels.cu``). The decode kernel was first built
for that layout; applying per-key scales inside attention cost more than the
halved gathers saved, so the E4M3 cache is TRT-LLM's. An ``fp8_ds_mla``
continuation is still accepted: its values ``E4M3 * scale``
(:func:`ds_mla_values`) are cast once more, and a TRT-LLM continuation, whose
scales are all 1.0, is copied byte for byte.

The module has no other dependencies, so the worker's reference, its fixture,
and the continuation import share one definition.
"""

from __future__ import annotations

import torch


LATENT = 512

LATENT_BLOCK = 128  # latent columns per fp8_ds_mla scale

E4M3_MAX = 448.0

LATENT_CACHE_DTYPES = ("bf16", "fp8_e4m3")

def check_latent_cache_dtype(dtype: str) -> str:
    """Return ``dtype`` if it names a latent-cache dtype, else raise ``ValueError``.

    Parameters
    ----------
    dtype : str
        ``bf16`` or ``fp8_e4m3``.
    """

    if dtype not in LATENT_CACHE_DTYPES:
        raise ValueError(
            f"latent cache dtype must be one of {LATENT_CACHE_DTYPES}, got {dtype!r}"
        )
    return dtype

def cast_latent(values: torch.Tensor) -> torch.Tensor:
    """Cast latent values to E4M3 bits with satfinite round-to-nearest (scale 1.0).

    Parameters
    ----------
    values : torch.Tensor
        ``[n, 512]`` latent values, cast from FP32 without further rounding.

    Returns
    -------
    torch.Tensor
        ``[n, 512]`` ``uint8`` E4M3 bits.
    """

    if values.shape[-1] != LATENT:
        raise ValueError(f"latent rows must have {LATENT} columns, got {tuple(values.shape)}")
    clamped = torch.clamp(values.float(), -E4M3_MAX, E4M3_MAX)
    return clamped.to(torch.float8_e4m3fn).reshape(-1, LATENT).view(torch.uint8)

def cast_e4m3(values: torch.Tensor) -> torch.Tensor:
    """Return ``values`` cast to E4M3 bits with satfinite round-to-nearest (the RoPE keys of ``fp8_mla_576`` rows).

    Finite values beyond 448 saturate, infinities become +-448 and NaN stays
    NaN, as ``cvt.rn.satfinite.e4m3x2.f32`` (SGLang's quantizer) does.

    Parameters
    ----------
    values : torch.Tensor
        Values of any float dtype and shape.
    """

    return torch.clamp(values.float(), -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)

def round_e4m3(values: torch.Tensor) -> torch.Tensor:
    """Return ``values`` rounded through E4M3 (:func:`cast_e4m3`), in their own dtype.

    Parameters
    ----------
    values : torch.Tensor
        Values of any float dtype.
    """

    return cast_e4m3(values).view(torch.float8_e4m3fn).to(values.dtype)

def quantize_latent(rows: torch.Tensor) -> torch.Tensor:
    """Return the E4M3 cache rows the decode kernel appends for these latent rows.

    Parameters
    ----------
    rows : torch.Tensor
        ``[n, 512]`` latent rows; they are rounded to BF16 first, as the cache
        writers receive them.

    Returns
    -------
    torch.Tensor
        ``[n, 512]`` ``uint8`` E4M3 bits.
    """

    return cast_latent(rows.to(torch.bfloat16))

def dequantize_latent(latent: torch.Tensor) -> torch.Tensor:
    """Return the FP32 values of E4M3 cache rows (scale 1.0).

    Parameters
    ----------
    latent : torch.Tensor
        ``[n, 512]`` E4M3 bits (``uint8`` or ``float8_e4m3fn``).
    """

    if latent.dtype == torch.uint8:
        latent = latent.view(torch.float8_e4m3fn)
    return latent.float()

def ds_mla_values(latent: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return the FP32 values ``E4M3 * scale`` of ``fp8_ds_mla`` latent rows.

    Parameters
    ----------
    latent : torch.Tensor
        ``[n, 512]`` E4M3 bits (``uint8`` or ``float8_e4m3fn``).
    scale : torch.Tensor
        ``[n, 4]`` FP32 scales, one per 128 columns.
    """

    values = dequantize_latent(latent)
    return values * scale.float().repeat_interleave(LATENT_BLOCK, dim=1)
