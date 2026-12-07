# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Feed-forward page packers of the GLM-5.3-NVFP4 example (the kernels' weight inputs).

Who calls this
--------------
The checkpoint reader (``checkpoint.py``) reads one rank's feed-forward
weights in checkpoint precision into logical shards (``MoeShard`` for layers 3-78,
``DenseShard`` for layers 0-2) and calls :func:`pack_moe` / :func:`pack_dense`, which
return the kernel operator's weight inputs by name. The reader owns names, dtypes and
the TP8 ownership of rows; this module owns the byte layouts the kernels stream and the
precision rules that turn checkpoint scales into kernel constants.

Routed NVFP4 experts (layers 3-77)
----------------------------------
The kernel is the NVFP4 fork of the four-token fat kernel
(the kernel generator). Its numerics are stock vLLM's on
B200 (FlashInfer's TRT-LLM-gen NVFP4 MoE):

* the layer-wide activation scales are maxima over all 256 experts: ``a13 = max
  input_scale`` of every gate and up projection and ``a2 = max input_scale`` of every
  down projection. The reader passes each expert's ``max(gate, up)`` as ``in13``; this
  packer applies the maximum over experts (every rank sees all 256 experts, so every
  rank computes the same values);
* per expert ``sG = RN(ws2_gate * a13)`` (the gate's ``weight_scale_2`` serves gate and
  up, as vLLM's ModelOpt loader; a different ``ws2_up`` is reported, as vLLM warns),
  ``sC1 = RN(sG * RN(1 / a2))`` and ``sC2 = RN(ws2_down * a2)``; ``gs1 = RN(1 / a13)``.

``expert_scales`` is FP32 ``[4, 256]``: rows sG, sC1, sC2, and gs1 in every column.

``routed_up`` (uint8 ``[256, 16, 24, 4608]``): page (expert ``e``, row block ``rb``,
stage ``ks``) holds the 128-byte-swizzled E2M1 codes (4 KB) of the 32 rows the kernel's
CTA ``rb`` of a union slot stacks into its M = 128 tile (gate rows ``16 rb .. 16 rb +
15``, then the same up rows) over inputs ``256 ks .. 256 ks + 255``, followed by those
rows' E4M3 scale rows (512 B). The swizzle is applied here because ``cp.async.bulk``
copies bytes verbatim (a tensor-map load would apply it).

``routed_down`` (uint8 ``[256, 128, 6912]``): record (``e``, low CTA ``c``) holds the
swizzled codes of Down rows ``48 c .. 48 c + 47`` over the rank's 256 inputs (6 KB, the
swapped MMA's N = 48 operand), then their 768 B of scales.

Shared expert (BF16)
--------------------
``shared_up`` (``[16, 12, 32768]`` bytes): shared CTA ``r``'s twelve K = 512 pages of its
16 gate rows ``16 r ..`` (m-tile 0) and the same up rows (m-tile 1), as register-A
records (``pages.pack_register_a_records``: lane ``l`` holds its four
``mma.m16n8k16`` A registers); ``shared_down`` (``[128, 24576]`` bytes): low CTA ``c``'s
48 Down rows over K = 256 in the same record form.

MTP layer 78 (BF16 routed experts)
-----------------------------------
The draft step runs layer 78 for one token with the checkpoint's BF16 weights unchanged
(no quantized copy, no activation quantization): the one-token fused MoE kernel's BF16
fork, whose low CTA ``c`` computes row block ``c % 16`` of selected slot ``c // 16`` over
the full K and 48 Down rows of all nine experts (FP8 one-token kernel's split). Its
pages are the shared expert's forms, per expert: ``routed_up`` (``[256, 16, 12, 32768]``
bytes; expert ``e``'s row block ``rb``: 16 gate rows ``16 rb ..`` then the same up rows,
twelve K = 512 pages of register-A records) and ``routed_down`` (``[256, 128, 24576]``
bytes; expert ``e``'s Down rows ``48 c ..`` over K = 256). There are no scales.

Dense layers 0-2
----------------
:func:`pack_dense` delegates to ``dense_pages.py`` (``pack_dense_w8a8``),
which owns the dense FP8 W8A8 kernel's pages.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
import torch

from .pages import pack_register_a_records, unpack_register_a_records


if TYPE_CHECKING:  # the reader's shard types (checkpoint.py)
    from .checkpoint import Bf16ExpertShard, DenseShard, MoeShard, RoutedExperts

LOG = logging.getLogger(__name__)

EXPERTS = 256

HIDDEN = 6144

INTER = 256  # one rank's slice of moe_intermediate_size 2048

LOW_CTAS = 128

SHARED_CTAS = 16

DOWN_ROWS = 48

def _f32(value: torch.Tensor) -> torch.Tensor:
    """Round to FP32 (a no-op on FP32 tensors; documents each vLLM rounding point)."""

    return value.to(torch.float32)

def swizzle128(codes: torch.Tensor) -> torch.Tensor:
    """The 128-byte shared-memory swizzle of ``[rows, 128]`` uint8 rows (8-row atoms).

    In each 8-row x 128-byte atom, 16-byte chunk ``j`` of row ``r`` moves to chunk
    ``j ^ (r % 8)``: the image a 2-D TMA load with ``CU_TENSOR_MAP_SWIZZLE_128B`` writes.

    Parameters
    ----------
    codes : torch.Tensor
        ``[rows, 128]`` uint8, rows a multiple of 8.
    """

    atoms = codes.reshape(-1, 8, 8, 16)
    rows = torch.arange(8, device=codes.device).view(8, 1)
    chunks = torch.arange(8, device=codes.device).view(1, 8)
    source = (chunks ^ rows).view(1, 8, 8, 1).expand(atoms.shape[0], 8, 8, 16)
    return torch.gather(atoms, 2, source).reshape(codes.shape).contiguous()

def expert_scales(routed: RoutedExperts) -> torch.Tensor:
    """vLLM's per-expert constants and ``gs1`` as the kernel's FP32 ``[4, 256]`` table.

    Parameters
    ----------
    routed : RoutedExperts
        One rank's NVFP4 routed experts (``ws2_*`` and ``in13``/``in2`` FP32 ``[256]``).

    Returns
    -------
    torch.Tensor
        Rows ``sG``, ``sC1``, ``sC2``, and ``gs1`` broadcast over the 256 columns.
    """

    a13 = _f32(routed.in13.float().max())
    a2 = _f32(routed.in2.float().max())
    gs1 = _f32(1.0 / a13)
    sg = _f32(routed.ws2_gate.float() * a13)
    sc1 = _f32(sg * _f32(1.0 / a2))
    sc2 = _f32(routed.ws2_down.float() * a2)
    if not torch.equal(routed.ws2_gate.float(), routed.ws2_up.float()):
        LOG.warning("gate and up weight_scale_2 differ; using the gate's for both, as vLLM does")
    return torch.stack((sg, sc1, sc2, gs1.expand(EXPERTS))).float().contiguous()

def stack_pages(w13: torch.Tensor, s13: torch.Tensor) -> torch.Tensor:
    """Gate/up pages of the stacked Up tile: uint8 ``[E, 16, 24, 4608]`` (module docstring).

    Parameters
    ----------
    w13, s13 : torch.Tensor
        ``[E, 512, 3072]`` codes and ``[E, 512, 384]`` E4M3 scales (gate rows, then up).
    """

    experts = w13.shape[0]
    halves = w13.reshape(experts, 2, 16, 16, 24, 128)
    rows = torch.cat((halves[:, 0], halves[:, 1]), dim=2)  # [E, rb, 32 rows, ks, 128]
    codes = swizzle128(rows.permute(0, 1, 3, 2, 4).reshape(-1, 128)).view(experts, 16, 24, 32 * 128)
    sc = s13.view(torch.uint8).reshape(experts, 2, 16, 16, 24, 16)
    scales = torch.cat((sc[:, 0], sc[:, 1]), dim=2).permute(0, 1, 3, 2, 4).reshape(experts, 16, 24, 32 * 16)
    return torch.cat((codes, scales), dim=3).contiguous()

def down_records(w2: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Down records of the swapped Down stage: uint8 ``[E, 128, 6912]`` (module docstring).

    Parameters
    ----------
    w2, s2 : torch.Tensor
        ``[E, 6144, 128]`` codes and ``[E, 6144, 16]`` E4M3 scales.
    """

    experts = w2.shape[0]
    codes = swizzle128(w2.reshape(-1, 128)).view(experts, LOW_CTAS, DOWN_ROWS * 128)
    scales = s2.view(torch.uint8).reshape(experts, LOW_CTAS, DOWN_ROWS * 16)
    return torch.cat((codes, scales), dim=2).contiguous()

def bf16_expert_pages(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One BF16 expert's Up pages and Down records (module docstring).

    Parameters
    ----------
    gate, up : torch.Tensor
        BF16 ``[256, 6144]``: this rank's gate and up rows.
    down : torch.Tensor
        BF16 ``[6144, 256]``: the matching Down input columns.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(up pages [16, 12, 32768], down records [128, 24576])`` uint8.
    """

    gate = gate.to(torch.bfloat16).reshape(SHARED_CTAS, 16, HIDDEN)
    up = up.to(torch.bfloat16).reshape(SHARED_CTAS, 16, HIDDEN)
    stacked = torch.cat((gate, up), dim=1).reshape(SHARED_CTAS * 32, HIDDEN)
    up_pages = pack_register_a_records(stacked, rows_per_cta=32, columns_per_page=512)
    records = pack_register_a_records(down.to(torch.bfloat16), rows_per_cta=DOWN_ROWS, columns_per_page=INTER)
    return up_pages.contiguous(), records.reshape(LOW_CTAS, -1).contiguous()

def shared_pages(shared: Bf16ExpertShard) -> tuple[torch.Tensor, torch.Tensor]:
    """The BF16 shared expert's ``shared_up`` and ``shared_down`` (``bf16_expert_pages``).

    A TP4 rank holds 512 rows: the four-token NVFP4 MoE (two 256-row spans)
    reads shared CTA ``r``'s pages of span 0 (rows ``16 r ..``) then of span 1 (rows ``256 + 16 r
    ..``), and low CTA ``c``'s Down record of K 0-255 then of K 256-511, so the result is
    ``[16, 12 spans, 32768]`` and ``[128, 24576 spans]`` bytes (one span: unchanged).

    Parameters
    ----------
    shared : Bf16ExpertShard
        ``gate``/``up`` BF16 ``[rows, 6144]`` and ``down`` BF16 ``[6144, rows]`` of this rank
        (``rows`` 256 at TP8, 512 at TP4).
    """

    rows = shared.gate.shape[0]
    if rows == INTER:
        return bf16_expert_pages(shared.gate, shared.up, shared.down)
    spans = [bf16_expert_pages(shared.gate[s : s + INTER], shared.up[s : s + INTER], shared.down[:, s : s + INTER])
             for s in range(0, rows, INTER)]
    return (torch.cat([up for up, _ in spans], dim=1).contiguous(),
            torch.cat([down for _, down in spans], dim=1).contiguous())

def unpack_shared_pages(shared_up: torch.Tensor, shared_down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The exact inverse of :func:`shared_pages`: the shared expert's BF16 rows from its cached pages.

    Consumers that need another form of a cached shared expert (the FP8 draft cast of layer 78)
    read it back through this, so the cache keeps one BF16
    format at every world.

    Parameters
    ----------
    shared_up : torch.Tensor
        ``uint8`` ``[16, 12 spans, 32768]`` (``shared_pages``' first result).
    shared_down : torch.Tensor
        ``uint8`` ``[128, 24576 spans]`` (its second result).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        BF16 ``gate`` and ``up`` ``[rows, 6144]`` and ``down`` ``[6144, rows]``, ``rows = 256 spans``.
    """

    spans = shared_up.shape[1] // (HIDDEN // 512)
    gates, ups, downs = [], [], []
    for span in range(spans):
        pages = shared_up[:, span * (HIDDEN // 512) : (span + 1) * (HIDDEN // 512)].contiguous().view(torch.int16)
        stacked = unpack_register_a_records(pages, rows_per_cta=32, columns_per_page=512).view(torch.bfloat16)
        stacked = stacked.reshape(SHARED_CTAS, 2, 16, HIDDEN)
        gates.append(stacked[:, 0].reshape(SHARED_CTAS * 16, HIDDEN))
        ups.append(stacked[:, 1].reshape(SHARED_CTAS * 16, HIDDEN))
        records = shared_down.view(LOW_CTAS, spans, -1)[:, span].contiguous().view(torch.int16)
        downs.append(unpack_register_a_records(records.reshape(LOW_CTAS, 1, -1), rows_per_cta=DOWN_ROWS,
                                               columns_per_page=INTER).view(torch.bfloat16))
    return torch.cat(gates).contiguous(), torch.cat(ups).contiguous(), torch.cat(downs, dim=1).contiguous()

def pack_moe(shard: MoeShard) -> dict[str, torch.Tensor]:
    """The MoE operator's weight inputs of one rank and layer.

    Parameters
    ----------
    shard : MoeShard
        The reader's logical shard: ``gamma``, ``router_weight``, ``correction_bias``,
        ``shared`` (BF16) and either ``routed`` (NVFP4, layers 3-77) or ``routed_bf16``
        (the MTP layer 78).

    Returns
    -------
    dict[str, torch.Tensor]
        ``gamma``, ``router_weight``, ``correction_bias``, ``routed_up``, ``routed_down``,
        ``shared_up``, ``shared_down`` and ``expert_scales`` (layouts in the module
        docstring).

        For the MTP layer 78 (``routed_bf16``) the same names without
        ``expert_scales``: BF16 ``routed_up`` ``[256, 16, 12, 32768]`` and ``routed_down``
        ``[256, 128, 24576]`` bytes.

        Without routed experts (TP4: ``routed`` and ``routed_bf16`` both None) only ``gamma``,
        ``router_weight``, ``correction_bias``, ``shared_up`` and ``shared_down`` (span-major,
        :func:`shared_pages`).
    """

    shared_up, shared_down = shared_pages(shard.shared)
    if shard.routed is None and shard.routed_bf16 is None:
        # TP4 (``topology.TOPOLOGY.cache_routed_experts`` False): the MoE kernels read vLLM's routed experts
        # in place (``expert_layout_nvfp4``; layer 78's FP8 cast at load), so the cache holds the router and
        # the shared expert only.
        return {
            "gamma": shard.gamma,
            "router_weight": shard.router_weight,
            "correction_bias": shard.correction_bias,
            "shared_up": shared_up,
            "shared_down": shared_down,
        }
    if shard.routed is None:
        experts = shard.routed_bf16
        pages = [bf16_expert_pages(experts.w13[e, :INTER], experts.w13[e, INTER:], experts.w2[e])
                 for e in range(experts.w13.shape[0])]
        return {
            "gamma": shard.gamma,
            "router_weight": shard.router_weight,
            "correction_bias": shard.correction_bias,
            "routed_up": torch.stack([up for up, _ in pages]).contiguous(),
            "routed_down": torch.stack([down for _, down in pages]).contiguous(),
            "shared_up": shared_up,
            "shared_down": shared_down,
        }
    routed = shard.routed
    return {
        "gamma": shard.gamma,
        "router_weight": shard.router_weight,
        "correction_bias": shard.correction_bias,
        "routed_up": stack_pages(routed.w13, routed.s13),
        "routed_down": down_records(routed.w2, routed.s2),
        "shared_up": shared_up,
        "shared_down": shared_down,
        "expert_scales": expert_scales(routed),
    }

def pack_dense(shard: DenseShard) -> dict[str, torch.Tensor]:
    """The dense FP8 W8A8 operator's inputs (layers 0-2), packed by ``dense_pages``.

    Parameters
    ----------
    shard : DenseShard
        The reader's logical dense shard.

    Returns
    -------
    dict[str, torch.Tensor]
        ``gamma``, ``dense_up``, ``dense_down`` and ``act_inv_scales``, as
        ``dense_pages.pack_dense_w8a8`` returns them.

    Raises
    ------
    checkpoint.PackerUnavailable
        ``dense_pages.py`` is not in this tree yet.
    """

    try:
        from .dense_pages import pack_dense_w8a8  # the dense kernel's packer
    except ModuleNotFoundError as error:
        if error.name != "materializers.dense_pages":
            raise
        from .checkpoint import PackerUnavailable

        raise PackerUnavailable(
            "dense_pages.py (the dense FP8 W8A8 pages) is not in this tree yet") from error
    return pack_dense_w8a8(shard)
