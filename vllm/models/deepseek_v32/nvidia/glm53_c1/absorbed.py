# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Precomputed absorbed MLA query weights: a re-quantized page set.

Why it exists
-------------
In MLA decode, the no-PE part of each head's query reaches the 512-dimensional
latent space through two consecutive linear maps with nothing nonlinear between
them (RoPE acts only on the 64 PE rows)::

    q_nope_h = W_qb_nope_h . q        (2048 -> 192: the head's no-PE rows of ``q_b_proj``)
    q_lat_h  = W_kb_h^T . q_nope_h    (192 -> 512: the head's key rows of ``kv_b_proj``, transposed)
             = M_h . q,   M_h = W_kb_h^T . W_qb_nope_h   (512 x 2048)

``q`` is the RMS-normalized q-LoRA row. The default MLA worker kernel
(``mla_worker``) runs the two products on different CTAs, joined by a
tagged-word handoff. Its absorbed-query build
(``build(absorbed_query=True)``) instead streams ``M_h`` and produces
``q_lat`` with one projection, which removes the second product and its handoff.

What this module does
---------------------
It computes ``M_h`` for every head of one worker rank in FP32 from the
dequantized checkpoint matrices, quantizes it to FP8 E4M3 with FP32 block
scales, and packs it, followed by the heads' PE rows of ``q_b_proj`` (the
unchanged checkpoint bytes and scales), into the worker's page layout. The weight
cache (``weights``) stores the result as its own
``absq_sym_attention`` component, which the MTP decode binds to the
symmetric heads' worker ``absorb_weight`` input by default
(``GLM53_ABSORBED_Q=0`` opts out). The other components and their digest
do not depend on this module.

Page layout (``H`` heads per rank; the eight-head shared-layer build has 144 CTA tiles)::

    tile c < 16 H      head c // 16, latent rows 32 (c % 16) .. 32 (c % 16) + 31 of M_h
    16 H <= c < 18 H   PE rows 32 (c - 16 H) .. + 31 of the H * 64 PE rows (head-major)

Each tile is two pages of 32 rows x K1024 in ``pages.pack_register_a_records``
order (the Q-B page format), followed by a 128-byte trailer whose first 16 FP32
words are the scales ``[m16 tile][K128 slice]``: the kernel scales each warp's
K128 partial of each 16-row MMA tile with its own word. A quantization block of
``block_rows`` x 128 (``block_rows`` 16, 32 or 128) repeats its scale over the
tiles it covers; PE rows repeat their checkpoint 128 x 128 block scale.

Numerics (not bitwise)
----------------------
``M_h`` does not exist in the checkpoint. Its FP8 rounding replaces the BF16
rounding of ``q_nope`` and the second FP8 product, so ``q_lat`` differs from
the default build's.

NVFP4 checkpoint
----------------

Precomputed absorbed MLA query weights in BF16 for the NVFP4 checkpoint.

The FP8 definitions above (the section above explains why the absorbed query
exists) compute ``M_h = W_kb_h^T . W_qb_nope_h`` from the dequantized FP8
matrices and re-quantizes it to E4M3. The NVFP4 checkpoint's ``q_b_proj`` and
``kv_b_proj`` are BF16, and a derived weight keeps the precision of its
sources, so here ``M_h`` is accumulated in float64 from the BF16 matrices,
rounded once to FP32 (as the FP8 module does) and then once to BF16, and
packed with the heads' BF16 PE rows of ``q_b_proj`` into the BF16 worker's
query pages: ``[18 H, 4, 32768]``, 32 rows x K512 per page in the
``[m_tile, k_tile]`` record order (``pages.py``).

:func:`absorbed_weights` keeps the FP8 module's signature and picks the format
from the dtypes: BF16 matrices (with ``None`` or all-ones scales) give BF16
pages, E4M3 matrices the FP8 module's pages.

Numerics (not bitwise with the two-product query)
-------------------------------------------------
vLLM rounds ``q_nope`` to BF16 and then multiplies by ``W_kb``; here the
product of the two weights is rounded to BF16 instead. The accuracy checks
(GSM8K and the long-context check) decide whether the absorbed
form stays the default.
"""

from __future__ import annotations

import torch

from . import pages

# --- FP8 checkpoint ---

LATENT = pages.KV_LORA  # 512 latent rows per head

TILE_ROWS = 32  # rows per CTA tile

PAGE_K = 1024  # K extent of one page

TILE_PAGES = pages.Q_LORA // PAGE_K  # 2

SCALE_COLUMNS = 128  # K extent of one block scale (one warp's slice of a page)

TRAILER_SCALES = (TILE_ROWS // 16) * (PAGE_K // SCALE_COLUMNS)  # 16: [m16 tile][K128]

PAGE_BYTES = TILE_ROWS * PAGE_K + pages.ATTENTION_TRAILER_BYTES  # 32896

BLOCK_ROWS = (16, 32, 128)

# Rows per FP8 block scale of M_h, chosen by measuring the error of each granularity.
DEFAULT_BLOCK_ROWS = 16

def latent_tiles(heads: int) -> int:
    """Return the number of 32-row latent tiles (``16 H``).

    Parameters
    ----------
    heads : int
        Heads per rank.
    """

    return heads * LATENT // TILE_ROWS

def tiles(heads: int) -> int:
    """Return the number of 32-row tiles of the absorbed page set (``18 H``).

    Parameters
    ----------
    heads : int
        Heads per rank.
    """

    return latent_tiles(heads) + heads * pages.PE_DIM // TILE_ROWS

def absorbed_matrix(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Return ``M_h = W_kb_h^T . W_qb_nope_h`` of every head in FP32.

    The product is accumulated in float64 and rounded once to FP32, so the
    result does not depend on the device's FP32 summation order.

    Parameters
    ----------
    query : torch.Tensor
        Dequantized Q-B ``[H, 256, 2048]`` (``pages.dequantize_query_projection``);
        rows ``0 .. 191`` of each head are its no-PE rows.
    keys : torch.Tensor
        Dequantized transposed key rows ``[H, 512, 192]``
        (``pages.dequantize_absorbed_query``).

    Returns
    -------
    torch.Tensor
        FP32 ``[H, 512, 2048]``.
    """

    heads = query.shape[0]
    if query.shape != (heads, pages.NOPE_DIM + pages.PE_DIM, pages.Q_LORA) or keys.shape != (
        heads,
        LATENT,
        pages.NOPE_DIM,
    ):
        raise ValueError(
            f"expected Q-B [H, 256, 2048] and keys [H, 512, 192], got {tuple(query.shape)} "
            f"and {tuple(keys.shape)}"
        )
    product = torch.matmul(keys.double(), query[:, : pages.NOPE_DIM].double())
    return product.float()

def quantize_blocks(matrix: torch.Tensor, block_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[H, 512, 2048]`` FP32 to E4M3 with one scale per ``block_rows x 128`` block.

    Each block's scale maps its largest magnitude to the largest finite E4M3
    value (448); an all-zero block (a padded head) takes scale 1.

    Parameters
    ----------
    matrix : torch.Tensor
        FP32 ``[H, 512, 2048]``, e.g. :func:`absorbed_matrix`.
    block_rows : int
        Rows per block, one of :data:`BLOCK_ROWS`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        E4M3 ``[H, 512, 2048]`` and FP32 scales ``[H, 512 / block_rows, 16]``
        (dequantized value = E4M3 value x scale).
    """

    if block_rows not in BLOCK_ROWS:
        raise ValueError(f"block_rows must be one of {BLOCK_ROWS}, got {block_rows}")
    heads, rows, columns = matrix.shape
    if (rows, columns) != (LATENT, pages.Q_LORA):
        raise ValueError(f"expected [H, {LATENT}, {pages.Q_LORA}], got {tuple(matrix.shape)}")
    blocks = matrix.float().reshape(
        heads, rows // block_rows, block_rows, columns // SCALE_COLUMNS, SCALE_COLUMNS
    )
    peak = blocks.abs().amax(dim=(2, 4))
    scales = torch.where(peak > 0, peak / pages.E4M3_MAX, torch.ones_like(peak))
    scaled = blocks / scales[:, :, None, :, None]
    quantized = scaled.clamp(-pages.E4M3_MAX, pages.E4M3_MAX).to(torch.float8_e4m3fn)
    return quantized.reshape(heads, rows, columns), scales

def dequantize_blocks(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Return the FP32 ``[H, 512, 2048]`` matrix of :func:`quantize_blocks`' output.

    Parameters
    ----------
    quantized : torch.Tensor
        E4M3 ``[H, 512, 2048]``.
    scales : torch.Tensor
        FP32 ``[H, 512 / block_rows, 16]``.
    """

    block_rows = quantized.shape[1] // scales.shape[1]
    expanded = scales.float().repeat_interleave(block_rows, 1).repeat_interleave(SCALE_COLUMNS, 2)
    return quantized.float() * expanded

def pack_absorbed_projection(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    query: torch.Tensor,
    query_scales: torch.Tensor,
) -> torch.Tensor:
    """Pack ``M_h`` and the Q-B PE rows into ``[18 H, 2, 32896]`` worker pages.

    Parameters
    ----------
    quantized, scales : torch.Tensor
        :func:`quantize_blocks` output for ``H`` heads.
    query : torch.Tensor
        E4M3 checkpoint ``q_b_proj`` rows ``[H, 256, 2048]`` of this rank's
        heads (``checkpoint.WorkerShard.query``); only the PE rows are packed.
    query_scales : torch.Tensor
        Their ``[2 H, 16]`` 128 x 128 block scales
        (``checkpoint.WorkerShard.query_scales``).

    Returns
    -------
    torch.Tensor
        ``uint8`` pages; see the module docstring for the tile order and trailer.
    """

    heads = pages._worker_heads(quantized.shape[0], "absorbed Q-B")
    block_rows = LATENT // scales.shape[1]
    if (
        quantized.shape != (heads, LATENT, pages.Q_LORA)
        or quantized.dtype != torch.float8_e4m3fn
        or block_rows not in BLOCK_ROWS
        or scales.shape != (heads, LATENT // block_rows, pages.Q_LORA // SCALE_COLUMNS)
        or query.shape != (heads, pages.NOPE_DIM + pages.PE_DIM, pages.Q_LORA)
        or query_scales.shape != (2 * heads, pages.Q_LORA // pages.BLOCK)
    ):
        raise ValueError(
            "absorbed Q-B expects M[H,512,2048] E4M3 with [H,512/b,16] scales and "
            "Q-B[H,256,2048] with [2H,16] scales"
        )
    pe = query[:, pages.NOPE_DIM :].reshape(heads * pages.PE_DIM, pages.Q_LORA)
    matrix = torch.cat(
        (quantized.reshape(heads * LATENT, pages.Q_LORA).view(torch.uint8), pe.view(torch.uint8))
    )
    records = pages.pack_register_a_records(matrix, rows_per_cta=TILE_ROWS, columns_per_page=PAGE_K)
    # Per-row FP32 scale of every K128 slice: [row, 16].
    row_scales = torch.cat(
        (
            scales.float().repeat_interleave(block_rows, 1).reshape(heads * LATENT, -1),
            # Head h's PE rows sit in rows 192..255 of its Q-B rows: block 2h + 1.
            query_scales.float()[1::2].repeat_interleave(pages.PE_DIM, 0),
        )
    )
    count = tiles(heads)
    # trailer[tile, page, m * 8 + warp] = scale of rows 32 tile + 16 m, K slice 8 page + warp.
    trailer = (
        row_scales.reshape(count, TILE_ROWS // 16, 16, TILE_PAGES, PAGE_K // SCALE_COLUMNS)[:, :, 0]
        .permute(0, 2, 1, 3)
        .reshape(count, TILE_PAGES, TRAILER_SCALES)
    )
    return pages._with_trailer(records, trailer.contiguous(), pages.ATTENTION_TRAILER_BYTES)

def absorbed_weights(
    query: torch.Tensor,
    query_scales: torch.Tensor,
    keys: torch.Tensor,
    key_scales: torch.Tensor,
    block_rows: int = DEFAULT_BLOCK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the packed absorbed pages and the dequantized FP32 ``M_h`` they hold.

    Parameters
    ----------
    query, query_scales : torch.Tensor
        E4M3 Q-B rows ``[H, 256, 2048]`` and their ``[2 H, 16]`` block scales.
    keys, key_scales : torch.Tensor
        E4M3 transposed key rows ``[H, 512, 192]`` and their ``[H, 4, 3]`` scales
        (``checkpoint.WorkerShard.absorbed`` / ``absorbed_scales``).
    block_rows : int
        Rows per FP8 block scale of ``M_h`` (:data:`BLOCK_ROWS`).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``uint8`` pages ``[18 H, 2, 32896]`` and FP32 ``[H, 512, 2048]``, the
        dequantized ``M_h`` the pages encode (the kernel reference's weights).
    """

    matrix = absorbed_matrix(
        pages.dequantize_query_projection(query, query_scales),
        pages.dequantize_absorbed_query(keys, key_scales),
    )
    quantized, scales = quantize_blocks(matrix, block_rows)
    packed = pack_absorbed_projection(quantized, scales, query, query_scales)
    return packed, dequantize_blocks(quantized, scales)

# --- NVFP4 checkpoint ---

#: The FP8 module's entry point, kept for E4M3 matrices.
_fp8_absorbed_weights = absorbed_weights  # noqa: F821 (FP8 module)

#: K extent of one BF16 query page.
BF16_PAGE_K = 512

def pack_bf16_absorbed_projection(matrix: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Pack BF16 ``M_h`` and the Q-B PE rows into ``[18 H, 4, 32768]`` worker pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 ``[H, 512, 2048]`` absorbed matrices.
    query : torch.Tensor
        BF16 checkpoint ``q_b_proj`` rows ``[H, 256, 2048]`` of this rank's
        heads; only the PE rows (192-255 of each head) are packed.

    Returns
    -------
    torch.Tensor
        ``uint8`` pages: tiles ``0 .. 16 H - 1`` hold the latent rows of head
        ``tile // 16``, tiles ``16 H ..`` the ``H * 64`` PE rows (head-major).
    """

    heads = pages._worker_heads(matrix.shape[0], "absorbed Q-B")  # noqa: F821
    if (
        matrix.shape != (heads, LATENT, pages.Q_LORA)  # noqa: F821
        or matrix.dtype != torch.bfloat16
        or query.shape != (heads, pages.NOPE_DIM + pages.PE_DIM, pages.Q_LORA)  # noqa: F821
        or query.dtype != torch.bfloat16
    ):
        raise ValueError("BF16 absorbed Q-B expects M[H,512,2048] and Q-B[H,256,2048], both BF16")
    pe = query[:, pages.NOPE_DIM :].reshape(heads * pages.PE_DIM, pages.Q_LORA)  # noqa: F821
    rows = torch.cat((matrix.reshape(heads * LATENT, pages.Q_LORA), pe))  # noqa: F821
    return pages.pack_register_a_records(rows, rows_per_cta=TILE_ROWS, columns_per_page=BF16_PAGE_K)  # noqa: F821

def absorbed_weights(
    query: torch.Tensor,
    query_scales: torch.Tensor | None,
    keys: torch.Tensor,
    key_scales: torch.Tensor | None,
    block_rows: int = DEFAULT_BLOCK_ROWS,  # noqa: F821
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the packed absorbed pages and the FP32 ``M_h`` they hold.

    Parameters
    ----------
    query, query_scales : torch.Tensor
        Q-B rows ``[H, 256, 2048]`` and their block scales: BF16 with ``None``
        (or ones), or E4M3 with ``[2 H, 16]`` scales.
    keys, key_scales : torch.Tensor
        Transposed key rows ``[H, 512, 192]`` and their scales: BF16 with
        ``None`` (or ones), or E4M3 with ``[H, 4, 3]`` scales.
    block_rows : int
        FP8 only: rows per E4M3 block scale of ``M_h``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``uint8`` pages (BF16: ``[18 H, 4, 32768]``; FP8: ``[18 H, 2, 32896]``)
        and the FP32 ``[H, 512, 2048]`` matrices the pages encode.
    """

    if query.dtype != torch.bfloat16 and keys.dtype != torch.bfloat16:
        return _fp8_absorbed_weights(query, query_scales, keys, key_scales, block_rows)
    if query.dtype != torch.bfloat16 or keys.dtype != torch.bfloat16:
        raise ValueError("absorbed weights: Q-B and the key rows must share one format")
    for name, scales in (("query_scales", query_scales), ("key_scales", key_scales)):
        if scales is not None and not bool((scales == 1).all()):
            raise ValueError(f"absorbed weights: BF16 matrices have no block scales ({name})")
    product = absorbed_matrix(query.float(), keys.float())  # noqa: F821 (FP8 module: float64 accumulation)
    matrix = product.to(torch.bfloat16)
    return pack_bf16_absorbed_projection(matrix, query), matrix.float()
