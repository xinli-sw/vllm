# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel page layouts of every weight the GLM-5.3 decode kernels stream.

The decode kernels never read a checkpoint tensor directly. Each weight-streaming
kernel loads its weights as *pages*: fixed-size, contiguous byte blocks that the
kernel's loader copies from global into shared memory with one
``cp.async.bulk`` each. A page holds one CTA's row tile times one K slice of a
weight matrix, already arranged in the exact order the kernel's
``mma.sync.m16n8k16`` instructions consume, usually followed by a small
*trailer* of FP32 block scales. Because the bytes arrive in consumption order,
the kernels do no layout math. This module turns logical per-rank matrices
(checkpoint FP8 E4M3 with 128x128 ``weight_scale_inv`` block scales, or BF16)
into those pages. ``checkpoint`` decides which rows and columns
each rank reads, and ``weights`` stores the pages, so this module is
the single source of truth for page layout.

Register-A records
------------------
Every page is a sequence of *records*: one 16x16 tile in the lane order that
``mma.sync.m16n8k16`` expects for its A operand. For a tile element at row
``8 m_hi + m_lo`` and column ``8 k_hi + 2 k_pair + e``, lane ``4 m_lo + k_pair``
holds it in register ``2 k_hi + m_hi``, pair element ``e``::

    tile [m_hi, m_lo, k_hi, k_pair, e]  ->  record [lane = (m_lo, k_pair), register = (k_hi, m_hi), e]

A record is 256 bytes for FP8 elements and 512 for BF16 ones.
:func:`pack_register_a_records` produces them in ``[m_tile, k_tile]`` order for
every layout below. Some layouts reorder K tiles into ``[k_fragment, warp]`` so
that each of the eight consumer warps reads one contiguous K128 slice
(:func:`_warp_sliced`).

Layouts
-------
================  ====================  ==========================  ==================
kernel            weight                page (rows x K, bytes)      trailer (FP32)
================  ====================  ==========================  ==================
MLA worker        input QKV-A           32 x 1024, warp-sliced      8: per warp's K128
MLA worker        query Q-B             32 x 1024 (8 CTAs/head)     8: per K128
MLA worker        absorbed query        64 x 192 (8 CTAs/head)      3: per 64-column group
MLA worker        value-B               32 x 512 (8 CTAs/head)      4: per K128
MLA worker        output O              48 x 512 (H/2 pages)        12: [m16 tile][K128]
MLA selector      QAKI, WQI             32 x 1024, warp-sliced      8: per warp's K128
MLA selector      Wis (BF16)            16 x 1024, warp-sliced      none
fused MoE, dense  up (gate + up rows)   32 x 1024 (``0x8040``)      16: [gate/up][K128]
fused MoE, dense  down                  48 x 256 (``0x3040``)       6: [m16 tile][K128]
MTP preprocess    ``eh_proj`` (BF16)    48 x 256                    none
================  ====================  ==========================  ==================

The worker's head-sharded weights (query, absorbed query, value-B, O) cover
``H`` heads per rank: 10 by default, 8 in the symmetric shared
layers, 12 or 16 under sharded selection D(2) or D(4). Only the CTA and page
counts follow ``H``; each packer reads it from the matrix shape.

Attention trailers are 128 bytes, FFN trailers 64; unused trailer bytes are
zero. Every trailer scale comes from the one checkpoint block that holds its
rows, and the packers reject tiles that would straddle a 128-row block instead
of assuming they do not. The vocabulary head streams plain BF16 rows, so it
needs only padding (:func:`lm_head_shard`) and, for the MTP draft heads, an FP8
copy with per-row scales derived at load time (:func:`fp8_draft_head`).

Each attention packer has a ``dequantize_*`` counterpart that the PyTorch
references use, so a packing error shows up as a numerical mismatch, and each
FFN packer has an exact inverse (``unpack_*``) so tests can prove that no byte
is lost and every scale sits where the kernel reads it.

NVFP4 checkpoint
----------------

Kernel page layouts of the GLM-5.3 NVFP4 checkpoint's BF16 attention weights.

The FP8 definitions above (the section above explains pages, register-A records
and every FP8 layout) pack E4M3 matrices with FP32 block-scale trailers. The
NVFP4 checkpoint keeps the attention, the DSA indexer front and the whole MTP
layer in BF16, so this module adds the BF16 pages that the NVFP4 attention
kernels stream (the kernel generator and
the kernel generator).

BF16 pages
----------
A BF16 page keeps the row tile of the FP8 page it replaces and halves its K
extent, so it stays a 32 KiB page in the kernels' 36 KiB ring slots. It holds
512-byte register-A records (``pack_register_a_records`` of BF16 elements;
lane ``l`` holds the 16 bytes of its four A registers) and has no trailer:

================  ==================  ===============================  ==================
kernel            weight              page (rows x K)                  record order
================  ==================  ===============================  ==================
MLA worker        input QKV-A         32 x 512, 12 per CTA             [m][frag][warp]
MLA worker        query Q-B           32 x 512, 4 per CTA (8 / head)   [m][warp][frag]
MLA worker        absorbed W_kb^T     64 x 192, 1 per CTA              [m][k]
MLA worker        value-B             32 x 512, 1 per CTA              [m][warp][frag]
MLA worker        output O            48 x 256, ``H`` per CTA          [m][warp][frag]
MLA selector      QAKI, WQI           32 x 512, 12 / 4 per CTA         [m][frag][warp]
MLA selector      Wis                 16 x 1024 (unchanged BF16 pages) [frag][warp]
================  ==================  ===============================  ==================

``[m][frag][warp]`` is the warp-sliced order (each of the eight consumer warps
owns one contiguous K64 slice of every K512 page, and the records of one
fragment step are adjacent); ``[m][warp][frag]`` is the plain ``[m_tile,
k_tile]`` order, in which warp ``w`` owns K tiles ``frags * w ..``.

Dispatch
--------
The packers keep the FP8 module's names and signatures and choose the layout
from the matrix dtype: an E4M3 matrix gets the FP8 pages (for same-harness
comparisons with the FP8 kernels) and a BF16 matrix the BF16 pages, whose
``scales`` must be ``None`` or all ones (a BF16 checkpoint matrix has no block
scales). The FP8 module's ``dequantize_*`` functions then give the FP32
weights of either form (``matrix.float() * scales``), so references and
fixtures written for the FP8 pages work unchanged.
"""

from __future__ import annotations

import torch

from .topology import TOPOLOGY

# --- FP8 checkpoint ---

HIDDEN = 6144

BLOCK = 128  # checkpoint block-scale granularity (``weight_scale_inv``)

WORLD = TOPOLOGY.world  # tensor-parallel ranks

ATTENTION_TRAILER_BYTES = 128

FFN_TRAILER_BYTES = 64

# One MLA worker rank: ten padded head slots by default (TileRT's PureMLA role).
# The head-sharded packers take the count from the matrix shape: 8 for the
# symmetric shared layers (every rank), 12, 14 and 16 for sharded selection
# D(2), D(3) and D(4)'s full layers (the MLA worker's builds).
WORKER_HEADS = 10

WORKER_HEAD_COUNTS = (8, 10, 12, 14, 16)

Q_LORA = 2048

KV_LORA = 512

NOPE_DIM = 192

PE_DIM = 64

VALUE_DIM = 256

QKVA_ROWS = Q_LORA + KV_LORA + PE_DIM  # 2624

# Rank 0's MLA selector (the DSA indexer front).
INDEX_DIM = 128

INDEX_HEADS = 32

QAKI_ROWS = Q_LORA + INDEX_DIM  # 2176

WQI_ROWS = INDEX_HEADS * INDEX_DIM  # 4096

# Fused MoE and dense FFN: rank r owns intermediate rows [s r, s r + s).
EXPERT_SHARD = 256  # 2048 / 8 per expert

DENSE_SHARD = TOPOLOGY.dense_shard  # 12288 / WORLD: 1536 (six 256-row planes) at TP8, 3072 at TP4

DENSE_PLANES = DENSE_SHARD // EXPERT_SHARD

UP_ROWS = 16

UP_ROW_TILES = EXPERT_SHARD // UP_ROWS  # 16

UP_PAGES = 6

UP_PAGE_K = HIDDEN // UP_PAGES  # 1024

UP_MATRIX_BYTES = 2 * UP_ROWS * UP_PAGE_K  # 32768

UP_PAGE_BYTES = UP_MATRIX_BYTES + FFN_TRAILER_BYTES  # 0x8040

DOWN_ROWS = 48

DOWN_CTAS = HIDDEN // DOWN_ROWS  # 128

DOWN_MATRIX_BYTES = DOWN_ROWS * EXPERT_SHARD  # 12288

DOWN_RECORD_BYTES = DOWN_MATRIX_BYTES + FFN_TRAILER_BYTES  # 0x3040

# MTP preprocess: rank r owns eh_proj input columns [EH_SLICE r, EH_SLICE (r + 1)).
EH_INPUT = 2 * HIDDEN  # concat(embedding, hidden)

EH_SLICE = EH_INPUT // WORLD  # 1536 at TP8

EH_ROWS = 48

EH_PAGE_K = 256

EH_CTAS = HIDDEN // EH_ROWS  # 128

EH_PAGES = EH_SLICE // EH_PAGE_K  # 6 at TP8

EH_PAGE_BYTES = EH_ROWS * EH_PAGE_K * 2  # 24,576

# Vocabulary head: rank r owns rows [VOCAB_SHARD r, VOCAB_SHARD (r + 1)), padded to
# whole three-row BF16 (and six-row FP8) pages.
VOCAB = 154880

VOCAB_SHARD = VOCAB // WORLD  # 19360 at TP8

PADDED_ROWS = -(-VOCAB_SHARD // 6) * 6  # 19362 at TP8, 38724 at TP4

E4M3_MAX = 448.0  # largest finite E4M3 magnitude

def pack_register_a_records(
    matrix: torch.Tensor, *, rows_per_cta: int, columns_per_page: int
) -> torch.Tensor:
    """Return ``[cta, page, bytes]`` register-A records in ``[m_tile, k_tile]`` order.

    Parameters
    ----------
    matrix : torch.Tensor
        ``[rows, columns]`` matrix of one-byte (E4M3 or ``uint8``) or two-byte
        (BF16) elements; its shape must be whole CTA and page tiles.
    rows_per_cta : int
        Rows owned by one CTA; a multiple of 16.
    columns_per_page : int
        K extent of one page; a multiple of 16.

    Returns
    -------
    torch.Tensor
        ``uint8`` records; record ``m * (columns_per_page // 16) + k`` of a page
        holds the tile at row tile ``m`` and K tile ``k``.
    """

    if matrix.ndim != 2 or matrix.element_size() not in (1, 2):
        raise ValueError("expected a rank-two matrix of one- or two-byte elements")
    rows, columns = matrix.shape
    if rows_per_cta % 16 or columns_per_page % 16:
        raise ValueError("CTA/page tiles must be multiples of 16")
    if rows % rows_per_cta or columns % columns_per_page:
        raise ValueError("matrix must contain complete CTA/page tiles")
    element = torch.uint8 if matrix.element_size() == 1 else torch.int16
    ctas, m_tiles = rows // rows_per_cta, rows_per_cta // 16
    pages, k_tiles = columns // columns_per_page, columns_per_page // 16
    tiles = matrix.contiguous().view(element)
    tiles = tiles.reshape(ctas, m_tiles, 16, pages, k_tiles, 16).permute(
        0, 3, 1, 4, 2, 5
    )
    # One 16x16 tile: [m_hi, m_lo, k_hi, k_pair, element]
    # -> [lane = m_lo * 4 + k_pair, register = k_hi * 2 + m_hi, element].
    tiles = tiles.reshape(ctas, pages, m_tiles, k_tiles, 2, 8, 2, 4, 2)
    tiles = tiles.permute(0, 1, 2, 3, 5, 7, 6, 4, 8)
    records = tiles.contiguous().reshape(ctas, pages, rows_per_cta * columns_per_page)
    return records.view(torch.uint8)

def unpack_register_a_records(
    records: torch.Tensor, *, rows_per_cta: int, columns_per_page: int
) -> torch.Tensor:
    """Invert :func:`pack_register_a_records` for one-byte elements.

    Parameters
    ----------
    records : torch.Tensor
        ``uint8`` ``[ctas, pages, rows_per_cta * columns_per_page]``.
    rows_per_cta : int
        Rows per CTA tile.
    columns_per_page : int
        Columns per page.

    Returns
    -------
    torch.Tensor
        ``uint8`` matrix ``[ctas * rows_per_cta, pages * columns_per_page]``.
    """

    ctas, pages, _ = records.shape
    m_tiles, k_tiles = rows_per_cta // 16, columns_per_page // 16
    atoms = records.reshape(ctas, pages, m_tiles, k_tiles, 8, 4, 2, 2, 2)
    # [.., m_lo, k_pair, k_hi, m_hi, element] -> [.., m_hi, m_lo, k_hi, k_pair, element]
    atoms = atoms.permute(0, 1, 2, 3, 7, 4, 6, 5, 8).reshape(
        ctas, pages, m_tiles, k_tiles, 16, 16
    )
    matrix = atoms.permute(0, 2, 4, 1, 3, 5)
    return matrix.reshape(ctas * rows_per_cta, pages * columns_per_page).contiguous()

def _warp_sliced(records: torch.Tensor, m_tiles: int) -> torch.Tensor:
    """Reorder K1024 pages' records from ``[m, k16]`` to ``[m, fragment, warp]``.

    Warp ``w`` of the consumer owns K16 tiles ``8 w .. 8 w + 7``, one K128 slice.
    """

    ctas, pages, size = records.shape
    tiles = records.reshape(ctas, pages, m_tiles, 8, 8, size // (m_tiles * 64))
    return tiles.transpose(3, 4).reshape(ctas, pages, size)

def _with_trailer(
    records: torch.Tensor, trailer: torch.Tensor, trailer_bytes: int
) -> torch.Tensor:
    """Append one FP32 scale trailer per page, zero-padded to ``trailer_bytes``."""

    ctas, pages, matrix_bytes = records.shape
    if trailer.shape[:2] != (ctas, pages) or trailer.dtype != torch.float32:
        raise ValueError("scale trailer must be FP32 [cta, page, scales]")
    if trailer.shape[2] * 4 > trailer_bytes:
        raise ValueError(f"scale trailer exceeds {trailer_bytes} bytes")
    output = torch.zeros(
        (ctas, pages, matrix_bytes + trailer_bytes),
        dtype=torch.uint8,
        device=records.device,
    )
    output[..., :matrix_bytes] = records
    scale_bytes = trailer.contiguous().view(torch.uint8).reshape(ctas, pages, -1)
    output[..., matrix_bytes : matrix_bytes + scale_bytes.shape[2]] = scale_bytes
    return output

def _block_rows(first_row: int, rows: int) -> int:
    """Return the checkpoint row block of a tile, rejecting straddling tiles."""

    block = first_row // BLOCK
    if (first_row + rows - 1) // BLOCK != block:
        raise ValueError(
            f"row tile [{first_row}, {first_row + rows}) straddles a {BLOCK}-row scale block"
        )
    return block

def dequantize_blocks(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Return the FP32 matrix of FP8 ``matrix`` with 128x128 block ``scales``.

    The logical form of the input, query-index (QAKI, WQI), and output
    projections.

    Parameters
    ----------
    matrix : torch.Tensor
        FP8 ``[rows, columns]``.
    scales : torch.Tensor
        ``[ceil(rows / 128), ceil(columns / 128)]`` block scales.
    """

    rows, columns = matrix.shape
    expanded = (
        scales.float()
        .repeat_interleave(BLOCK, 0)[:rows]
        .repeat_interleave(BLOCK, 1)[:, :columns]
    )
    return matrix.float() * expanded

def pack_input_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``W[2624, 6144]`` with ``[21, 48]`` block scales into ``[82, 6, 32896]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 rows ``q_a_proj`` (2048) followed by ``kv_a_proj_with_mqa`` (576).
    scales : torch.Tensor
        Concatenated 128x128 block scales (16 Q-A rows plus 5 KV-A rows).
    """

    if matrix.shape != (QKVA_ROWS, HIDDEN) or scales.shape != (21, 48):
        raise ValueError("input projection expects W[2624,6144] and scales[21,48]")
    records = pack_register_a_records(matrix, rows_per_cta=32, columns_per_page=1024)
    records = _warp_sliced(records, m_tiles=2)
    scale_rows = torch.tensor(
        [_block_rows(32 * cta, 32) for cta in range(82)], device=scales.device
    )
    trailer = scales.float()[scale_rows].reshape(82, 6, 8)
    return _with_trailer(records, trailer, ATTENTION_TRAILER_BYTES)

def _worker_heads(count: int, what: str) -> int:
    """Return ``count`` if it is a supported heads-per-rank count, else raise."""

    if count not in WORKER_HEAD_COUNTS:
        raise ValueError(
            f"{what}: {count} heads per rank (expected one of {WORKER_HEAD_COUNTS})"
        )
    return count

def _query_rows(heads: int) -> torch.Tensor:
    """Return logical row indices in page order: all no-PE rows, then all PE rows."""

    rows = torch.arange(heads * (NOPE_DIM + PE_DIM)).reshape(heads, NOPE_DIM + PE_DIM)
    return torch.cat((rows[:, :NOPE_DIM].reshape(-1), rows[:, NOPE_DIM:].reshape(-1)))

def pack_query_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``W[H, 256, 2048]`` with ``[2H, 16]`` block scales into ``[8H, 2, 32896]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 ``q_b_proj`` rows of this rank's ``H`` heads, logical head order.
    scales : torch.Tensor
        128x128 block scales of the ``[H * 256, 2048]`` per-rank matrix.
    """

    heads = _worker_heads(matrix.shape[0], "Q-B")
    ctas = heads * 8
    if matrix.shape != (heads, NOPE_DIM + PE_DIM, Q_LORA) or scales.shape != (
        heads * 2,
        16,
    ):
        raise ValueError(f"Q-B expects W[{heads},256,2048] and scales[{heads * 2},16]")
    order = _query_rows(heads).to(matrix.device)
    reordered = matrix.reshape(-1, Q_LORA)[order]
    records = pack_register_a_records(reordered, rows_per_cta=32, columns_per_page=1024)
    for cta in range(ctas):
        # Each reordered tile maps to 32 consecutive logical rows of one head part.
        tile = order[32 * cta : 32 * cta + 32]
        if int(tile[-1] - tile[0]) != 31:
            raise ValueError("Q-B row tile is not logically contiguous")
    scale_rows = torch.tensor(
        [_block_rows(int(order[32 * cta]), 32) for cta in range(ctas)],
        device=scales.device,
    )
    trailer = scales.float()[scale_rows].reshape(ctas, 2, 8)
    return _with_trailer(records, trailer, ATTENTION_TRAILER_BYTES)

def dequantize_query_projection(
    matrix: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Return the FP32 ``[H, 256, 2048]`` Q-B matrix.

    Parameters
    ----------
    matrix, scales : torch.Tensor
        As for :func:`pack_query_projection`.
    """

    rows = matrix.shape[0] * (NOPE_DIM + PE_DIM)
    return dequantize_blocks(matrix.reshape(rows, Q_LORA), scales).reshape(matrix.shape)

def pack_absorbed_query(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``W[H, 512, 192]`` with ``[H, 4, 3]`` scales into ``[8H, 1, 12416]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 transposed ``kv_b_proj`` key rows of each head.
    scales : torch.Tensor
        One scale per head, 128 latent rows, and 64 no-PE columns.
    """

    heads = _worker_heads(matrix.shape[0], "absorbed Q")
    if matrix.shape != (heads, KV_LORA, NOPE_DIM) or scales.shape != (heads, 4, 3):
        raise ValueError(
            f"absorbed Q expects W[{heads},512,192] and scales[{heads},4,3]"
        )
    records = pack_register_a_records(
        matrix.reshape(heads * KV_LORA, NOPE_DIM), rows_per_cta=64, columns_per_page=192
    )
    # CTA c = head c // 8, latent tile c % 8 (64 rows) inside 128-row block (c % 8) // 2.
    trailer = scales.float().repeat_interleave(2, dim=1).reshape(heads * 8, 1, 3)
    return _with_trailer(records, trailer, ATTENTION_TRAILER_BYTES)

def dequantize_absorbed_query(
    matrix: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Return the FP32 ``[H, 512, 192]`` absorbed-query matrix.

    Parameters
    ----------
    matrix, scales : torch.Tensor
        As for :func:`pack_absorbed_query`.
    """

    expanded = (
        scales.float().repeat_interleave(BLOCK, dim=1).repeat_interleave(64, dim=2)
    )
    return matrix.float() * expanded

def pack_value_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``W[256H, 512]`` with per-32-row-tile ``[8H, 4]`` scales into ``[8H, 1, 16512]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 ``kv_b_proj`` value rows of this rank's ``H`` heads.
    scales : torch.Tensor
        Scale of each 32-row tile and 128-column block.
    """

    heads = _worker_heads(matrix.shape[0] // VALUE_DIM, "value-B")
    if matrix.shape != (heads * VALUE_DIM, KV_LORA) or scales.shape != (heads * 8, 4):
        raise ValueError(
            f"value-B expects W[{heads * VALUE_DIM},512] and scales[{heads * 8},4]"
        )
    records = pack_register_a_records(matrix, rows_per_cta=32, columns_per_page=512)
    return _with_trailer(
        records, scales.float().reshape(heads * 8, 1, 4), ATTENTION_TRAILER_BYTES
    )

def dequantize_value_projection(
    matrix: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Return the FP32 ``[256H, 512]`` value-B matrix.

    Parameters
    ----------
    matrix, scales : torch.Tensor
        As for :func:`pack_value_projection`.
    """

    return matrix.float() * scales.float().repeat_interleave(32, 0).repeat_interleave(
        BLOCK, 1
    )

def pack_output_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``W[6144, 256H]`` with ``[48, 2H]`` block scales into ``[128, 2H / 4, 24704]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 ``o_proj`` columns of this rank's ``H`` heads.
    scales : torch.Tensor
        128x128 block scales of the per-rank ``[6144, 256H]`` matrix.
    """

    heads = _worker_heads(matrix.shape[1] // VALUE_DIM, "O")
    pages = heads * VALUE_DIM // 512
    if matrix.shape != (HIDDEN, heads * VALUE_DIM) or scales.shape != (48, heads * 2):
        raise ValueError(
            f"O expects W[6144,{heads * VALUE_DIM}] and scales[48,{heads * 2}]"
        )
    records = pack_register_a_records(matrix, rows_per_cta=48, columns_per_page=512)
    rows = torch.tensor(
        [
            [_block_rows(48 * cta + 16 * m_tile, 16) for m_tile in range(3)]
            for cta in range(128)
        ],
        device=scales.device,
    )
    # trailer[cta, page, m_tile * 4 + k_group] = scales[row block, page * 4 + k_group]
    trailer = (
        scales.float()[rows]
        .reshape(128, 3, pages, 4)
        .permute(0, 2, 1, 3)
        .reshape(128, pages, 12)
    )
    return _with_trailer(records, trailer, ATTENTION_TRAILER_BYTES)

def _pack_index_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack an E4M3 ``[rows, K]`` matrix with 128x128 block scales into pages.

    Pages are ``[rows / 32, K / 1024, 32896]``: a 32-row tile times K1024,
    warp-sliced, then the eight FP32 scales of the tile's 128-row block.
    """

    rows, columns = matrix.shape
    if (
        rows % BLOCK
        or columns % 1024
        or scales.shape != (rows // BLOCK, columns // BLOCK)
    ):
        raise ValueError(
            "index projections need 128-row blocks, K1024 pages, and 128x128 scales"
        )
    ctas, pages = rows // 32, columns // 1024
    records = pack_register_a_records(matrix, rows_per_cta=32, columns_per_page=1024)
    records = _warp_sliced(records, m_tiles=2)
    trailer = scales.float()[torch.arange(ctas, device=scales.device) // 4]
    return _with_trailer(
        records, trailer.reshape(ctas, pages, 8), ATTENTION_TRAILER_BYTES
    )

def pack_qaki_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``W[2176, 6144]`` with ``[17, 48]`` block scales into ``[68, 6, 32896]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 rows of ``q_a_proj`` (2048) followed by ``indexer.wk`` (128).
    scales : torch.Tensor
        Concatenated 128x128 block scales (16 Q-A row blocks, 1 index-key block).
    """

    if matrix.shape != (QAKI_ROWS, HIDDEN):
        raise ValueError("QAKI expects W[2176,6144] and scales[17,48]")
    return _pack_index_projection(matrix, scales)

def pack_wqb_projection(matrix: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack ``indexer.wq_b[4096, 2048]`` with ``[32, 16]`` scales into ``[128, 2, 32896]``.

    Parameters
    ----------
    matrix : torch.Tensor
        E4M3 index-query projection, 32 heads x 128 rows over the q-LoRA rank.
    scales : torch.Tensor
        128x128 block scales (``weight_scale_inv``).
    """

    if matrix.shape != (WQI_ROWS, Q_LORA):
        raise ValueError("WQI expects W[4096,2048] and scales[32,16]")
    return _pack_index_projection(matrix, scales)

def pack_wis_projection(weight: torch.Tensor) -> torch.Tensor:
    """Pack BF16 ``weights_proj[32, 6144]`` into ``[2, 6, 32768]`` bytes.

    Parameters
    ----------
    weight : torch.Tensor
        BF16 learned head-weight projection.
    """

    if weight.shape != (INDEX_HEADS, HIDDEN) or weight.dtype != torch.bfloat16:
        raise ValueError("Wis expects BF16 W[32,6144]")
    records = pack_register_a_records(weight, rows_per_cta=16, columns_per_page=1024)
    return _warp_sliced(records, m_tiles=1)

def pack_up_pages(
    gate: torch.Tensor,
    gate_scale: torch.Tensor,
    up: torch.Tensor,
    up_scale: torch.Tensor,
) -> torch.Tensor:
    """Pack one rank's gate/up shard of one expert into ``[16, 6, 0x8040]`` Up pages.

    Page ``(t, p)`` holds gate rows ``16 t .. 16 t + 15`` then the same up rows
    over K columns ``1024 p .. 1024 p + 1023``, records ordered ``m * 64 + k``
    (``m`` 0 gate, 1 up), then the 16 FP32 scales ``[m * 8 + w]`` of the page's
    eight K128 blocks.

    Parameters
    ----------
    gate, up : torch.Tensor
        FP8 E4M3 ``[256, 6144]`` rank shards.
    gate_scale, up_scale : torch.Tensor
        FP32 ``[2, 48]`` block scales of those shards.
    """

    for name, tensor, shape in (
        ("gate", gate, (EXPERT_SHARD, HIDDEN)),
        ("up", up, (EXPERT_SHARD, HIDDEN)),
        ("gate_scale", gate_scale, (EXPERT_SHARD // BLOCK, HIDDEN // BLOCK)),
        ("up_scale", up_scale, (EXPERT_SHARD // BLOCK, HIDDEN // BLOCK)),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {tuple(tensor.shape)}"
            )
    tiles = torch.stack(
        (
            gate.view(torch.uint8).reshape(UP_ROW_TILES, UP_ROWS, HIDDEN),
            up.view(torch.uint8).reshape(UP_ROW_TILES, UP_ROWS, HIDDEN),
        ),
        dim=1,
    ).reshape(UP_ROW_TILES * 2 * UP_ROWS, HIDDEN)
    records = pack_register_a_records(
        tiles, rows_per_cta=2 * UP_ROWS, columns_per_page=UP_PAGE_K
    )
    # Scale [tile, page, m, w]: row block of the tile, K block page * 8 + w.
    row_block = torch.arange(UP_ROW_TILES, device=gate.device) * UP_ROWS // BLOCK
    scales = torch.stack((gate_scale[row_block], up_scale[row_block]), dim=1)
    scales = scales.float().reshape(UP_ROW_TILES, 2, UP_PAGES, 8).permute(0, 2, 1, 3)
    return _with_trailer(
        records, scales.reshape(UP_ROW_TILES, UP_PAGES, 16), FFN_TRAILER_BYTES
    )

def unpack_up_pages(
    pages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert :func:`pack_up_pages`, returning ``(gate, gate_scale, up, up_scale)``.

    Parameters
    ----------
    pages : torch.Tensor
        ``uint8`` ``[16, 6, 0x8040]`` Up pages.
    """

    matrix = unpack_register_a_records(
        pages[..., :UP_MATRIX_BYTES].contiguous(),
        rows_per_cta=2 * UP_ROWS,
        columns_per_page=UP_PAGE_K,
    )
    tiles = matrix.reshape(UP_ROW_TILES, 2, UP_ROWS, HIDDEN)
    gate = tiles[:, 0].reshape(EXPERT_SHARD, HIDDEN).contiguous()
    up = tiles[:, 1].reshape(EXPERT_SHARD, HIDDEN).contiguous()
    scales = (
        pages[..., UP_MATRIX_BYTES : UP_MATRIX_BYTES + 64]
        .contiguous()
        .view(torch.float32)
    )
    scales = (
        scales.reshape(UP_ROW_TILES, UP_PAGES, 2, 8)
        .permute(0, 2, 1, 3)
        .reshape(UP_ROW_TILES, 2, 48)
    )
    first_tile = torch.arange(EXPERT_SHARD // BLOCK, device=pages.device) * (
        BLOCK // UP_ROWS
    )
    return (
        gate.view(torch.float8_e4m3fn),
        scales[first_tile, 0].contiguous(),
        up.view(torch.float8_e4m3fn),
        scales[first_tile, 1].contiguous(),
    )

def pack_down_records(down: torch.Tensor, down_scale: torch.Tensor) -> torch.Tensor:
    """Pack one rank's down shard of one expert into ``[128, 0x3040]`` Down records.

    Record ``c`` holds hidden rows ``48 c .. 48 c + 47`` over the rank's 256
    intermediate columns (records ordered ``m * 16 + k``), then the six FP32
    scales ``[m * 2 + kb]`` of its three 16-row tiles and two K128 blocks.

    Parameters
    ----------
    down : torch.Tensor
        FP8 E4M3 ``[6144, 256]`` rank shard.
    down_scale : torch.Tensor
        FP32 ``[48, 2]`` block scales of that shard.
    """

    if tuple(down.shape) != (HIDDEN, EXPERT_SHARD):
        raise ValueError(
            f"down must have shape {(HIDDEN, EXPERT_SHARD)}, got {tuple(down.shape)}"
        )
    if tuple(down_scale.shape) != (HIDDEN // BLOCK, EXPERT_SHARD // BLOCK):
        raise ValueError(
            f"down_scale must have shape {(HIDDEN // BLOCK, EXPERT_SHARD // BLOCK)}"
        )
    records = pack_register_a_records(
        down, rows_per_cta=DOWN_ROWS, columns_per_page=EXPERT_SHARD
    )
    row_block = (torch.arange(DOWN_CTAS * 3, device=down.device) * 16) // BLOCK
    scales = down_scale.float()[row_block].reshape(DOWN_CTAS, 1, 6)
    return _with_trailer(records, scales, FFN_TRAILER_BYTES)[:, 0]

# One TP4 rank holds WIDE_SHARD = 2 EXPERT_SHARD intermediate rows of each expert (the shared expert too).
WIDE_SHARD = 2 * EXPERT_SHARD

def pack_up_pages_wide(
    gate: torch.Tensor,
    gate_scale: torch.Tensor,
    up: torch.Tensor,
    up_scale: torch.Tensor,
) -> torch.Tensor:
    """Pack one rank's 512-row gate/up shard of one expert into ``[32, 6, 0x8040]`` Up pages.

    Row tile ``t`` (gate and up rows ``16 t .. 16 t + 15``) is :func:`pack_up_pages`' tile
    ``t % 16`` of the rank's half ``t // 16`` (rows ``256 (t // 16) ..``); every 128-row
    scale block lies inside one half, so each page keeps its rows' scales.

    Parameters
    ----------
    gate, up : torch.Tensor
        FP8 E4M3 ``[512, 6144]`` rank shards.
    gate_scale, up_scale : torch.Tensor
        FP32 ``[4, 48]`` block scales of those shards.
    """

    halves = EXPERT_SHARD // BLOCK
    return torch.cat(
        [
            pack_up_pages(
                gate[EXPERT_SHARD * h : EXPERT_SHARD * (h + 1)],
                gate_scale[halves * h : halves * (h + 1)],
                up[EXPERT_SHARD * h : EXPERT_SHARD * (h + 1)],
                up_scale[halves * h : halves * (h + 1)],
            )
            for h in range(2)
        ]
    )

def pack_down_records_wide(down: torch.Tensor, down_scale: torch.Tensor) -> torch.Tensor:
    """Pack one rank's 512-column down shard of one expert into ``[128, 2, 0x3040]`` half records.

    CTA ``c``'s record is its two :func:`pack_down_records` records of the K halves
    (columns ``256 h ..``, scale columns ``2 h, 2 h + 1``), back to back.

    Parameters
    ----------
    down : torch.Tensor
        FP8 E4M3 ``[6144, 512]`` rank shard.
    down_scale : torch.Tensor
        FP32 ``[48, 4]`` block scales of that shard.
    """

    halves = EXPERT_SHARD // BLOCK
    return torch.stack(
        [
            pack_down_records(
                down[:, EXPERT_SHARD * h : EXPERT_SHARD * (h + 1)].contiguous(),
                down_scale[:, halves * h : halves * (h + 1)].contiguous(),
            )
            for h in range(2)
        ],
        dim=1,
    )

def unpack_down_records(records: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert :func:`pack_down_records`, returning ``(down, down_scale)``.

    Parameters
    ----------
    records : torch.Tensor
        ``uint8`` ``[128, 0x3040]`` Down records.
    """

    matrix = unpack_register_a_records(
        records[:, None, :DOWN_MATRIX_BYTES].contiguous(),
        rows_per_cta=DOWN_ROWS,
        columns_per_page=EXPERT_SHARD,
    )
    scales = (
        records[:, DOWN_MATRIX_BYTES : DOWN_MATRIX_BYTES + 24]
        .contiguous()
        .view(torch.float32)
        .reshape(DOWN_CTAS * 3, 2)
    )
    first_tile = torch.arange(HIDDEN // BLOCK, device=records.device) * (BLOCK // 16)
    return matrix.view(torch.float8_e4m3fn), scales[first_tile].contiguous()

def pack_dense_up_pages(
    gate: torch.Tensor,
    gate_scale: torch.Tensor,
    up: torch.Tensor,
    up_scale: torch.Tensor,
) -> torch.Tensor:
    """Pack one rank's ``[DENSE_SHARD, 6144]`` dense gate/up shard into ``[16 DENSE_PLANES, 6, 0x8040]``.

    The shard is ``DENSE_PLANES`` 256-row planes (six at TP8), each packed exactly like one expert shard
    (:func:`pack_up_pages`): CTA ``16 j + t`` holds rows ``256 j + 16 t ..``.

    Parameters
    ----------
    gate, up : torch.Tensor
        FP8 rank shards.
    gate_scale, up_scale : torch.Tensor
        FP32 ``[DENSE_SHARD / 128, 48]`` rank scales.
    """

    planes = []
    for plane in range(DENSE_PLANES):
        rows = slice(plane * EXPERT_SHARD, (plane + 1) * EXPERT_SHARD)
        blocks = slice(plane * 2, plane * 2 + 2)
        planes.append(
            pack_up_pages(gate[rows], gate_scale[blocks], up[rows], up_scale[blocks])
        )
    return torch.cat(planes)

def unpack_dense_up_pages(
    pages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert :func:`pack_dense_up_pages`, returning ``(gate, gate_scale, up, up_scale)``.

    Parameters
    ----------
    pages : torch.Tensor
        ``uint8`` ``[96, 6, 0x8040]`` pages.
    """

    parts = [
        unpack_up_pages(pages[plane * 16 : plane * 16 + 16])
        for plane in range(DENSE_PLANES)
    ]
    return tuple(torch.cat([part[index] for part in parts]) for index in range(4))

def pack_dense_down_records(
    down: torch.Tensor, down_scale: torch.Tensor
) -> torch.Tensor:
    """Pack one rank's ``[6144, DENSE_SHARD]`` dense down shard into ``[128, DENSE_PLANES, 0x3040]``.

    Record ``(c, j)`` is chunk ``j`` (intermediate columns ``256 j ..``) of
    :func:`pack_down_records`.

    Parameters
    ----------
    down : torch.Tensor
        FP8 rank shard.
    down_scale : torch.Tensor
        FP32 ``[48, DENSE_SHARD / 128]`` rank scales.
    """

    chunks = []
    for chunk in range(DENSE_PLANES):
        columns = slice(chunk * EXPERT_SHARD, (chunk + 1) * EXPERT_SHARD)
        blocks = slice(chunk * 2, chunk * 2 + 2)
        chunks.append(
            pack_down_records(
                down[:, columns].contiguous(), down_scale[:, blocks].contiguous()
            )
        )
    return torch.stack(chunks, dim=1)

def unpack_dense_down_records(
    records: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert :func:`pack_dense_down_records`, returning ``(down, down_scale)``.

    Parameters
    ----------
    records : torch.Tensor
        ``uint8`` ``[128, 6, 0x3040]`` records.
    """

    parts = [
        unpack_down_records(records[:, chunk].contiguous())
        for chunk in range(DENSE_PLANES)
    ]
    down = torch.cat([part[0].view(torch.uint8) for part in parts], dim=1)
    return down.view(torch.float8_e4m3fn), torch.cat([part[1] for part in parts], dim=1)

def eh_columns(rank: int) -> slice:
    """Columns of ``eh_proj`` (and of its concatenated input) that ``rank`` owns.

    The first half of the ranks owns the embedding half and the second half
    the hidden half (ranks 0-3 and 4-7 at TP8).

    Parameters
    ----------
    rank : int
        Physical rank in ``[0, WORLD)``.
    """

    if not 0 <= rank < WORLD:
        raise ValueError(f"rank must be in [0, {WORLD}), got {rank}")
    return slice(EH_SLICE * rank, EH_SLICE * (rank + 1))

def pack_eh_shard(shard: torch.Tensor) -> torch.Tensor:
    """Return one rank's ``[128, EH_PAGES, 24576]`` pages of ``eh_proj``.

    The weight cache stores the logical shard; the decode server packs it when
    it binds the model.

    Parameters
    ----------
    shard : torch.Tensor
        The rank's row-major BF16 shard ``eh_proj[:, eh_columns(r)]``,
        ``[6144, EH_SLICE]``.
    """

    if shard.shape != (HIDDEN, EH_SLICE) or shard.dtype != torch.bfloat16:
        raise ValueError(f"an eh_proj shard must be BF16 [{HIDDEN}, {EH_SLICE}]")
    return pack_register_a_records(
        shard, rows_per_cta=EH_ROWS, columns_per_page=EH_PAGE_K
    )

def lm_head_shard(weight: torch.Tensor, rank: int) -> torch.Tensor:
    """Return rank ``rank``'s padded BF16 ``[PADDED_ROWS, 6144]`` ``lm_head`` shard.

    The head kernel streams its shard in three-row pages (six-row pages in the
    FP8 draft copy), so the ``VOCAB_SHARD`` rows get zero padding rows (19360
    plus two at TP8, 38720 plus four at TP4); the kernel never publishes or
    selects them.

    Parameters
    ----------
    weight : torch.Tensor
        BF16 ``[154880, 6144]`` ``lm_head.weight``.
    rank : int
        Tensor-parallel rank in ``[0, WORLD)``.
    """

    if tuple(weight.shape) != (VOCAB, HIDDEN) or weight.dtype != torch.bfloat16:
        raise ValueError("lm_head.weight must be BF16 [154880, 6144]")
    if not 0 <= rank < WORLD:
        raise ValueError(f"rank must be in [0, {WORLD}), got {rank}")
    shard = torch.zeros(
        (PADDED_ROWS, HIDDEN), dtype=torch.bfloat16, device=weight.device
    )
    shard[:VOCAB_SHARD] = weight[rank * VOCAB_SHARD : (rank + 1) * VOCAB_SHARD]
    return shard

def fp8_draft_head(shard: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a padded BF16 head shard to E4M3 rows with per-row FP32 scales.

    The MTP cycle's three draft heads read this copy instead of the BF16 shard,
    halving their traffic; their tokens are only drafts that the next cycle's
    target pass verifies. Each row's scale is ``max |w| / 448`` (448 is E4M3's
    largest finite value), or 1 for the zero padding rows; the kernel multiplies
    the row's FP32 dot product by it. The copy is derived when the model is
    bound, so it adds no weight-cache file.

    Parameters
    ----------
    shard : torch.Tensor
        BF16 ``[PADDED_ROWS, 6144]`` shard from :func:`lm_head_shard`.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        E4M3 rows as ``uint8 [PADDED_ROWS, 6144]`` and FP32 ``[PADDED_ROWS]`` scales, on the
        shard's device.
    """

    if tuple(shard.shape) != (PADDED_ROWS, HIDDEN) or shard.dtype != torch.bfloat16:
        raise ValueError(f"the draft head quantizes a BF16 [{PADDED_ROWS}, {HIDDEN}] shard")
    amax = shard.abs().amax(dim=1).float()
    scales = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax))
    quantized = torch.empty(shard.shape, dtype=torch.uint8, device=shard.device)
    # Row blocks bound the FP32 temporary to 64 MiB.
    step = 2048
    for start in range(0, PADDED_ROWS, step):
        rows = shard[start : start + step].float() / scales[start : start + step, None]
        quantized[start : start + step] = rows.to(torch.float8_e4m3fn).view(torch.uint8)
    return quantized, scales.contiguous()

# --- NVFP4 checkpoint ---

#: The FP8 module's packers, kept for E4M3 matrices.
_FP8_PACKERS = {
    name: globals()[name]
    for name in (
        "pack_input_projection",
        "pack_query_projection",
        "pack_absorbed_query",
        "pack_value_projection",
        "pack_output_projection",
        "pack_qaki_projection",
        "pack_wqb_projection",
    )
}

#: K extent of the BF16 input, query, value-B, QAKI and WQI pages.
BF16_PAGE_K = 512

#: K extent of the BF16 O pages.
BF16_O_PAGE_K = 256

#: Bytes of one BF16 register-A record (16 x 16 elements).
BF16_RECORD_BYTES = 512

def _bf16_or_none(matrix: torch.Tensor, scales: torch.Tensor | None, what: str) -> bool:
    """Return whether ``matrix`` takes BF16 pages, checking that it has no real block scales."""

    if matrix.dtype != torch.bfloat16:
        return False
    if scales is not None and not bool((scales == 1).all()):
        raise ValueError(f"{what}: a BF16 matrix has no block scales (pass None or ones)")
    return True

def _warp_sliced_k(records: torch.Tensor, m_tiles: int, frags: int) -> torch.Tensor:
    """Reorder pages' records from ``[m, k16]`` to ``[m, frag, warp]`` (warp ``w`` owns K16 tiles ``frags w ..``).

    Parameters
    ----------
    records : torch.Tensor
        ``uint8 [ctas, pages, bytes]`` records in ``[m_tile, k_tile]`` order.
    m_tiles : int
        16-row tiles per page.
    frags : int
        K16 tiles per warp and page (``8 * frags`` K16 tiles per page).
    """

    ctas, pages, size = records.shape
    tiles = records.reshape(ctas, pages, m_tiles, 8, frags, size // (m_tiles * 8 * frags))
    return tiles.transpose(3, 4).reshape(ctas, pages, size).contiguous()

def unpack_bf16_records(records: torch.Tensor, *, rows_per_cta: int, columns_per_page: int) -> torch.Tensor:
    """Invert :func:`pack_register_a_records` for BF16 elements (records in ``[m_tile, k_tile]`` order).

    Parameters
    ----------
    records : torch.Tensor
        ``uint8 [ctas, pages, rows_per_cta * columns_per_page * 2]``.
    rows_per_cta : int
        Rows per CTA tile.
    columns_per_page : int
        Columns per page.

    Returns
    -------
    torch.Tensor
        BF16 ``[ctas * rows_per_cta, pages * columns_per_page]``.
    """

    ctas, pages, _ = records.shape
    m_tiles, k_tiles = rows_per_cta // 16, columns_per_page // 16
    atoms = records.contiguous().view(torch.int16).reshape(ctas, pages, m_tiles, k_tiles, 8, 4, 2, 2, 2)
    atoms = atoms.permute(0, 1, 2, 3, 7, 4, 6, 5, 8).reshape(ctas, pages, m_tiles, k_tiles, 16, 16)
    matrix = atoms.permute(0, 2, 4, 1, 3, 5)
    return matrix.reshape(ctas * rows_per_cta, pages * columns_per_page).contiguous().view(torch.bfloat16)

def unwarp_sliced(records: torch.Tensor, m_tiles: int, frags: int) -> torch.Tensor:
    """Invert :func:`_warp_sliced_k`: ``[m, frag, warp]`` records back to ``[m, k16]``.

    Parameters
    ----------
    records : torch.Tensor
        ``uint8 [ctas, pages, bytes]`` warp-sliced records.
    m_tiles : int
        16-row tiles per page.
    frags : int
        K16 tiles per warp and page.
    """

    ctas, pages, size = records.shape
    tiles = records.reshape(ctas, pages, m_tiles, frags, 8, size // (m_tiles * 8 * frags))
    return tiles.transpose(3, 4).reshape(ctas, pages, size).contiguous()

def pack_input_projection(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack the input projection ``W[2624, 6144]`` (Q-A, KV-A, PE rows).

    BF16: ``[82, 12, 32768]`` warp-sliced 32 x K512 pages; E4M3: the FP8
    module's ``[82, 6, 32896]`` pages with ``[21, 48]`` block scales.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 rows ``q_a_proj`` (2048) followed by ``kv_a_proj_with_mqa`` (576).
    scales : torch.Tensor or None
        The FP8 matrix's block scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "input projection"):
        return _FP8_PACKERS["pack_input_projection"](matrix, scales)
    if matrix.shape != (QKVA_ROWS, HIDDEN):  # noqa: F821 (FP8 module)
        raise ValueError("input projection expects W[2624,6144]")
    records = pack_register_a_records(matrix, rows_per_cta=32, columns_per_page=BF16_PAGE_K)  # noqa: F821
    return _warp_sliced_k(records, m_tiles=2, frags=BF16_PAGE_K // 128)

def pack_query_projection(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack ``W[H, 256, 2048]`` Q-B rows of this rank's heads.

    BF16: ``[8H, 4, 32768]`` pages of 32 x K512 in the FP8 layout's row order
    (all no-PE rows, then all PE rows); E4M3: the FP8 module's pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 ``q_b_proj`` rows of this rank's ``H`` heads.
    scales : torch.Tensor or None
        The FP8 matrix's ``[2H, 16]`` block scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "Q-B"):
        return _FP8_PACKERS["pack_query_projection"](matrix, scales)
    heads = _worker_heads(matrix.shape[0], "Q-B")  # noqa: F821
    if matrix.shape != (heads, NOPE_DIM + PE_DIM, Q_LORA):  # noqa: F821
        raise ValueError(f"Q-B expects W[{heads},256,2048]")
    order = _query_rows(heads).to(matrix.device)  # noqa: F821
    reordered = matrix.reshape(-1, Q_LORA)[order]  # noqa: F821
    return pack_register_a_records(reordered, rows_per_cta=32, columns_per_page=BF16_PAGE_K)  # noqa: F821

def pack_absorbed_query(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack the two-product ``W_kb^T[H, 512, 192]`` (transposed ``kv_b_proj`` key rows).

    BF16: ``[8H, 1, 24576]`` pages of 64 x K192 (CTA ``c``: head ``c // 8``,
    latent rows ``64 (c % 8) ..``); E4M3: the FP8 module's pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 transposed key rows of each head.
    scales : torch.Tensor or None
        The FP8 matrix's ``[H, 4, 3]`` scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "absorbed Q"):
        return _FP8_PACKERS["pack_absorbed_query"](matrix, scales)
    heads = _worker_heads(matrix.shape[0], "absorbed Q")  # noqa: F821
    if matrix.shape != (heads, KV_LORA, NOPE_DIM):  # noqa: F821
        raise ValueError(f"absorbed Q expects W[{heads},512,192]")
    return pack_register_a_records(  # noqa: F821
        matrix.reshape(heads * KV_LORA, NOPE_DIM), rows_per_cta=64, columns_per_page=NOPE_DIM  # noqa: F821
    )

def pack_value_projection(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack the value-B rows ``W[256H, 512]``.

    BF16: ``[8H, 1, 32768]`` pages of 32 x K512; E4M3: the FP8 module's pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 ``kv_b_proj`` value rows of this rank's ``H`` heads.
    scales : torch.Tensor or None
        The FP8 matrix's ``[8H, 4]`` scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "value-B"):
        return _FP8_PACKERS["pack_value_projection"](matrix, scales)
    heads = _worker_heads(matrix.shape[0] // VALUE_DIM, "value-B")  # noqa: F821
    if matrix.shape != (heads * VALUE_DIM, KV_LORA):  # noqa: F821
        raise ValueError(f"value-B expects W[{heads * VALUE_DIM},512]")  # noqa: F821
    return pack_register_a_records(matrix, rows_per_cta=32, columns_per_page=KV_LORA)  # noqa: F821

def pack_output_projection(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack the output projection ``W[6144, 256H]`` (this rank's ``o_proj`` columns).

    BF16: ``[128, H, 24576]`` pages of 48 x K256; E4M3: the FP8 module's
    ``[128, H / 2, 24704]`` pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 ``o_proj`` columns of this rank's ``H`` heads.
    scales : torch.Tensor or None
        The FP8 matrix's ``[48, 2H]`` scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "O"):
        return _FP8_PACKERS["pack_output_projection"](matrix, scales)
    heads = _worker_heads(matrix.shape[1] // VALUE_DIM, "O")  # noqa: F821
    if matrix.shape != (HIDDEN, heads * VALUE_DIM):  # noqa: F821
        raise ValueError(f"O expects W[6144,{heads * VALUE_DIM}]")  # noqa: F821
    return pack_register_a_records(matrix, rows_per_cta=48, columns_per_page=BF16_O_PAGE_K)  # noqa: F821

def _pack_bf16_index_projection(matrix: torch.Tensor) -> torch.Tensor:
    """Pack a BF16 ``[rows, K]`` index-front matrix into warp-sliced 32 x K512 pages."""

    rows, columns = matrix.shape
    if rows % 32 or columns % BF16_PAGE_K:
        raise ValueError("index projections need 32-row tiles and K512 pages")
    records = pack_register_a_records(matrix, rows_per_cta=32, columns_per_page=BF16_PAGE_K)  # noqa: F821
    return _warp_sliced_k(records, m_tiles=2, frags=BF16_PAGE_K // 128)

def pack_qaki_projection(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack the selector's QAKI ``W[2176, 6144]`` (``q_a_proj`` then ``indexer.wk``).

    BF16: ``[68, 12, 32768]`` warp-sliced pages; E4M3: the FP8 module's pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 rows.
    scales : torch.Tensor or None
        The FP8 matrix's ``[17, 48]`` block scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "QAKI"):
        return _FP8_PACKERS["pack_qaki_projection"](matrix, scales)
    if matrix.shape != (QAKI_ROWS, HIDDEN):  # noqa: F821
        raise ValueError("QAKI expects W[2176,6144]")
    return _pack_bf16_index_projection(matrix)

def pack_wqb_projection(matrix: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:  # noqa: F811
    """Pack the selector's ``indexer.wq_b[4096, 2048]``.

    BF16: ``[128, 4, 32768]`` warp-sliced pages; E4M3: the FP8 module's pages.

    Parameters
    ----------
    matrix : torch.Tensor
        BF16 or E4M3 index-query projection, 32 heads x 128 rows over the q-LoRA rank.
    scales : torch.Tensor or None
        The FP8 matrix's ``[32, 16]`` block scales; ``None`` (or ones) for BF16.
    """

    if not _bf16_or_none(matrix, scales, "WQI"):
        return _FP8_PACKERS["pack_wqb_projection"](matrix, scales)
    if matrix.shape != (WQI_ROWS, Q_LORA):  # noqa: F821
        raise ValueError("WQI expects W[4096,2048]")
    return _pack_bf16_index_projection(matrix)
