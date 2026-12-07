# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HTDS token table: the MTP preprocess's embedding half of every token, summed exactly as the preprocess sums it.

The ``glm53_c1.mtp_preprocess_q4_table_local`` kernel (TP8x2 record 60fafba5) comes from the vLLM ops tree
(``ops/glm53_c1``: ``load_kernel`` + the host preparer) and is captured into a one-node CUDA graph per slice, replayed
per four-token batch.

Why it exists
-------------
Each MTP draft step's layer-78 input row is
``x_in = BF16(sum over ranks r = 0..7 of P_r)`` (the MTP preprocess kernel):
ranks 0-3 project the ``enorm``-normalized embedding of the step's token with
their quarter of ``eh_proj``'s embedding half (``P_0 .. P_3``, BF16 each), ranks
4-7 the ``hnorm``-normalized hidden row with the hidden half (``P_4 .. P_7``),
and every rank sums the eight BF16 rows in physical rank order in FP32 from
``+0.0`` with the fast-math (flush-to-zero) adds of that kernel, then cuts to
BF16. The embedding half depends on the token alone, so HTDS
("head-terminated draft steps", the LM head kernel's ``htds`` head) replaces
it by one row of a table built once::

    T[v] = FTZ(FTZ(FTZ(FTZ(+0.0 + P_0(v)) + P_1(v)) + P_2(v)) + P_3(v))

and the draft head finishes the row as ``BF16((((T[w] + P_4) + P_5) + P_6) +
P_7)``: the same additions in the same order, hence bit for bit the
preprocess's row. ``FTZ`` is the flush of an FP32 subnormal input or result to
the zero of its sign, which is what ``FADD.FTZ`` does.

How it is built
---------------
Deterministically, on one GPU, by the preprocess kernel itself: its
``local_only`` build (``build(local_only=True)``: the same normalization and
``mma.sync`` tiles, no exchange) runs through its single-GPU (local) variant
with the rank scalar set to each embedding slice ``s = 0..3`` in turn, four
tokens per launch over the whole vocabulary; each slice's BF16 partials are
then added into the FP32 table in slice order with the FTZ rule above (an
exact emulation in PyTorch: IEEE round-to-nearest additions whose subnormal
inputs and results are flushed), :data:`CHUNK_ROWS` rows at a time so that
the build's temporaries stay small (:data:`BUILD_BYTES`). The last row is the position-0 row: vLLM
zeroes the embedding of an MTP row at position 0, and the preprocess then zeroes
that row's normalized slice, so its partials are those of a zero row.

The table is a pure function of the embedding table, ``enorm`` and the
embedding half of ``eh_proj``: every rank builds the same table. It takes
154,881 x 6,144 x 4 bytes (3.81 GB) per rank.
"""

from __future__ import annotations

from pathlib import Path

import torch
from .pages import WORLD, eh_columns, pack_eh_shard
from .mla_worker_layout import PEERS

#: One rank's local mailbox of the preprocess's single-GPU build.
LOCAL_MAILBOX_SHAPE = (4 * PEERS, 2, 128, 32)
#: The table-build kernel (TP8x2 record 60fafba5, ``glm53_c1_mtp_preprocess_q4_table``) and its single-GPU entry.
TABLE_KEY = "60fafba5157c03e1bb2fd6cb"
TABLE_ENTRY = "glm53_c1.mtp_preprocess_q4_table_local"

HIDDEN = 6144
VOCAB = 154880
#: Rows of the table: every token, then the position-0 (masked embedding) row.
TABLE_ROWS = VOCAB + 1
MASKED_ROW = VOCAB
#: Tokens per table-build launch (the preprocess's four-row build).
BATCH = 4
#: Table rows per accumulation (a multiple of :data:`BATCH`): the FTZ
#: accumulation's FP32 temporaries scale with it, not with the vocabulary.
CHUNK_ROWS = 8192
#: Device bytes a whole-vocabulary build holds besides the table, bounded from
#: above: one chunk of BF16 partials (101 MB), four chunk-sized FP32
#: temporaries of the FTZ accumulation (805 MB; 3.25 were measured), the four
#: slices' packed ``eh_proj`` pages (75.5 MB) and 512 MiB for the MTP weight
#: shards being read (19 MB each) and the build's small buffers and plan.
BUILD_BYTES = CHUNK_ROWS * HIDDEN * 2 + 4 * CHUNK_ROWS * HIDDEN * 4 + 4 * 128 * 6 * 24576 + (512 << 20)


def flush_subnormals(values: torch.Tensor) -> torch.Tensor:
    """Return ``values`` with FP32 subnormals replaced by the zero of their sign.

    Parameters
    ----------
    values : torch.Tensor
        FP32 tensor.
    """

    tiny = torch.finfo(torch.float32).tiny
    return torch.where(values.abs() < tiny, torch.copysign(torch.zeros_like(values), values), values)


def accumulate_partial(table: torch.Tensor, partial: torch.Tensor) -> None:
    """Add one slice's BF16 partials into the FP32 table in place, as ``FADD.FTZ`` does.

    Parameters
    ----------
    table : torch.Tensor
        FP32 running sums (flushed), updated in place.
    partial : torch.Tensor
        BF16 partial rows of the same shape.
    """

    table.copy_(flush_subnormals(table + flush_subnormals(partial.float())))


def build_token_table(
    embedding: torch.Tensor,
    enorm: torch.Tensor,
    eh_proj: torch.Tensor | None,
    cache_directory: str | Path,
    *,
    eh_pages: list[torch.Tensor] | None = None,
    tokens: int = VOCAB,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the HTDS token table on the current GPU.

    Parameters
    ----------
    embedding : torch.Tensor
        BF16 ``[154880, 6144]`` embedding table on the GPU.
    enorm : torch.Tensor
        FP32 ``[6144]`` ``enorm`` weight (the preprocess's ``gamma`` on ranks 0-3).
    eh_proj : torch.Tensor or None
        BF16 ``[6144, 12288]`` ``eh_proj``; its embedding half is packed per
        slice (``pages.pack_eh_shard``). None with ``eh_pages``.
    cache_directory : str or Path
        Kernel artifact cache.
    eh_pages : list[torch.Tensor] or None
        The four embedding slices' packed pages (ranks 0-3's ``eh_weight``),
        instead of ``eh_proj``.
    tokens : int
        Build rows ``0 .. tokens - 1`` only (a multiple of 4; diagnostics and
        tests); the position-0 row is always built.
    out : torch.Tensor or None
        FP32 ``[154881, 6144]`` tensor on the GPU to build into (overwritten),
        instead of a new one.

    Returns
    -------
    torch.Tensor
        FP32 ``[154881, 6144]``: :data:`TABLE_ROWS` rows (unbuilt token rows
        zero); ``out`` when given.
    """

    if tokens % BATCH or not 0 < tokens <= VOCAB:
        raise ValueError(f"tokens must be a positive multiple of {BATCH} up to {VOCAB}")
    if WORLD != 8:
        raise ValueError("the HTDS token table sums TP8's four embedding slices; it is not ported to TP4")
    device = embedding.device
    if eh_pages is None:
        if eh_proj is None:
            raise ValueError("pass eh_proj or eh_pages")
        eh_pages = [pack_eh_shard(eh_proj[:, eh_columns(s)].contiguous()).reshape(-1) for s in range(4)]
    from vllm.models.deepseek_v32.nvidia.ops.glm53_c1 import Call, load_kernel

    kernel = load_kernel("tp8x2", TABLE_KEY, device=device.index, cache_dir=cache_directory)
    mailboxes = [torch.zeros(LOCAL_MAILBOX_SHAPE, dtype=torch.int32, device=device) for _ in range(8)]
    rows = torch.zeros((BATCH, HIDDEN), dtype=torch.bfloat16, device=device)
    position = torch.ones(1, dtype=torch.int32, device=device)
    local_o = torch.zeros((BATCH, HIDDEN), dtype=torch.bfloat16, device=device)
    unused = torch.zeros((BATCH, HIDDEN), dtype=torch.bfloat16, device=device)
    if out is None:
        table = torch.zeros((TABLE_ROWS, HIDDEN), dtype=torch.float32, device=device)
    elif out.shape != (TABLE_ROWS, HIDDEN) or out.dtype != torch.float32 or out.device != device:
        raise ValueError(f"out must be FP32 [{TABLE_ROWS}, {HIDDEN}] on {device}")
    else:
        table = out.zero_()
    partial = torch.empty((min(CHUNK_ROWS, tokens), HIDDEN), dtype=torch.bfloat16, device=device)
    for slice_index in range(4):
        inputs = {
            "rows": rows,
            "gamma": enorm,
            "eh_weight": eh_pages[slice_index],
            "position": position,
            "full_epoch": torch.zeros(1, dtype=torch.int32, device=device),
        }
        # The operator's inputs in order, the eight local mailboxes, the slice as the rank
        # scalar, then the results.
        launch = kernel.prepare(
            TABLE_ENTRY,
            Call(
                tensors=(*inputs.values(), *mailboxes, local_o, unused),
                scalars=(slice_index,),
                device=device.index,
            ),
        )
        executable = torch.cuda.CUDAGraph()
        with torch.cuda.graph(executable):
            kernel.launch_eager(launch, torch.cuda.current_stream(device).cuda_stream)
        torch.cuda.synchronize(device)
        # The graph lives for this slice.
        position.fill_(1)
        # Slice by slice, chunk by chunk: each row still adds the slices in order.
        for chunk in range(0, tokens, CHUNK_ROWS):
            count = min(CHUNK_ROWS, tokens - chunk)
            for first in range(chunk, chunk + count, BATCH):
                rows.copy_(embedding[first : first + BATCH])
                executable.replay()
                partial[first - chunk : first - chunk + BATCH].copy_(local_o)
            accumulate_partial(table[chunk : chunk + count], partial[:count])
        # Position 0: the preprocess zeroes row 0's normalized slice.
        position.fill_(0)
        rows.copy_(embedding[0:BATCH])
        executable.replay()
        accumulate_partial(table[MASKED_ROW : MASKED_ROW + 1], local_o[0:1])
        position.fill_(1)
    torch.cuda.synchronize(device)
    return table
