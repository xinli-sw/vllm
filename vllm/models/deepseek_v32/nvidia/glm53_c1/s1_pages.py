# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Input-projection pages of the worker's S1 builds (one rank's K slice), for the NVFP4 checkpoint's BF16 weights.

The worker's ``s1_input`` builds (the kernel generator,
module docstring "K-split input projection") stream only K columns ``768 r ..
768 r + 767`` of the 2624 input rows (Q-A, KV-A, PE) on rank ``r`` and sum the
eight ranks' FP32 partials. This module packs that slice in the input
projection's record order (``pages``' warp-sliced register-A
records, 32 x K256 pages). It lives apart from ``pages.py`` because the weight
cache's digests cover ``pages.py`` (``weights.py``): an opt-in
layout must not change the digest of every built cache.
"""

from __future__ import annotations

import torch

from . import pages


#: K columns per rank and per K-slice page.
S1_K = 768

S1_PAGE_K = 256

def pack_input_projection_kslice(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    """Pack rank ``rank``'s K slice of the BF16 input projection for the S1 worker builds.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 rows ``q_a_proj`` (2048) followed by ``kv_a_proj_with_mqa`` (576), ``[2624, 6144]``.
    rank : int
        Physical TP rank, 0-7.

    Returns
    -------
    torch.Tensor
        ``uint8 [82, 3, 16384]``: warp-sliced 32 x K256 pages of columns ``768 rank ..``.
    """

    if matrix.dtype != torch.bfloat16 or matrix.shape != (pages.QKVA_ROWS, pages.HIDDEN):
        raise ValueError("the S1 input projection expects BF16 W[2624,6144]")
    if not 0 <= rank < pages.HIDDEN // S1_K:
        raise ValueError(f"rank must be in 0..{pages.HIDDEN // S1_K - 1}, got {rank}")
    columns = matrix[:, S1_K * rank : S1_K * (rank + 1)].contiguous()
    records = pages.pack_register_a_records(columns, rows_per_cta=32, columns_per_page=S1_PAGE_K)
    return pages._warp_sliced_k(records, m_tiles=2, frags=S1_PAGE_K // 128)

def pack_kslice_from_input_pages(input_pages: torch.Tensor, rank: int) -> torch.Tensor:
    """Rank ``rank``'s S1 K-slice pages from the full BF16 input pages the weight cache holds.

    The cycle loads every shared layer's whole input projection as
    :func:`pages.pack_input_projection` pages; S1 repacks them at load time, so
    the cache and its digests stay as they are.

    Parameters
    ----------
    input_pages : torch.Tensor
        ``uint8 [82, 12, 32768]``: the warp-sliced 32 x K512 BF16 input pages.
    rank : int
        Physical TP rank, 0-7.

    Returns
    -------
    torch.Tensor
        ``uint8 [82, 3, 16384]`` (:func:`pack_input_projection_kslice`), on ``input_pages``' device.
    """

    ctas = pages.QKVA_ROWS // 32
    page_count = pages.HIDDEN // pages.BF16_PAGE_K
    if input_pages.dtype != torch.uint8 or tuple(input_pages.shape) != (ctas, page_count, 32 * pages.BF16_PAGE_K * 2):
        raise ValueError(f"S1 repacks BF16 input pages uint8 [{ctas}, {page_count}, {64 * pages.BF16_PAGE_K}]")
    records = pages.unwarp_sliced(input_pages, m_tiles=2, frags=pages.BF16_PAGE_K // 128)
    matrix = pages.unpack_bf16_records(records, rows_per_cta=32, columns_per_page=pages.BF16_PAGE_K)
    return pack_input_projection_kslice(matrix, rank)
