# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's NVFP4 routed experts read in place by the four-token NVFP4 fused MoE.

The problem
-----------
In host-engine aggregate serving one stock ``vllm
serve`` prefills ``nvidia/GLM-5.3-NVFP4`` and the MTP decode cycle runs on the same eight
GPUs. Layers 3-77's routed experts are about 45 GiB per GPU in NVFP4; there is room for
one copy only. The fused MoE kernel (the kernel generator) was written for the
weight cache's packed pages (``ffn_pages.py``: Up pages of 4 KB of swizzled
codes plus 512 B of scales, Down records of 6 KB plus 768 B). This module lets the same
kernel read vLLM's own tensors instead, so vLLM keeps the only copy and the decode allocates
nothing but a 5 KB header per layer.

What vLLM holds (``--moe-backend flashinfer_cutlass``)
------------------------------------------------------
vLLM 0.31's ModelOpt NVFP4 MoE method converts the checkpoint once at load
(``convert_to_nvfp4_moe_kernel_format`` -> ``prepare_nvfp4_moe_layer_for_fi_or_cutlass``
in ``vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py``), then
FlashInfer's CUTLASS experts fold the input scales into the global scales
(``FlashInferExperts.process_weights_after_loading``). Per layer and TP rank:

Shapes below are TP8's; at TP4 (``topology.TOPOLOGY``) every rank holds 512 rows of each
expert (:data:`SHARD`), so ``w13`` has 1,024 rows (up 0-511, gate 512-1023) and ``w2`` 256
bytes (K = 512) per row, scales likewise; the swizzle and the TMA boxes are the same.

- ``w13_weight`` uint8 ``[256, 512, 3072]``: dense packed E2M1 codes (two per byte, the
  low nibble first), rows **up (w3) 0-255, then gate (w1) 256-511** (``reorder_w1w3_to_w3w1``);
  ``--moe-backend cutlass`` keeps gate first (:data:`VLLM_CUTLASS`);
- ``w13_weight_scale`` E4M3 ``[256, 512, 384]``: one scale per 16 inputs, rows in the same
  order, in the 128 x 4 swizzle (``swizzle_blockscale``): for 128-row block ``m`` and
  4-scale column group ``g`` there is one 512-byte atom, the atoms of one row block
  contiguous along K; inside it row ``r``'s four scales sit at byte ``(r % 32) * 16 +
  ((r // 32) % 4) * 4`` (:func:`scale_offset`). 512 rows and 384 columns need no padding;
- ``w2_weight`` uint8 ``[256, 6144, 128]`` and ``w2_weight_scale`` E4M3 ``[256, 6144, 16]``,
  the same forms;
- per expert FP32: ``w13_weight_scale_2`` (the gate's global scale times ``a13``),
  ``w13_input_scale`` (``a13``, the layer's maximum input scale, repeated),
  ``w2_weight_scale_2`` (times ``a2``) and ``w2_input_scale`` (``a2``, repeated).

How the kernel reads it
-----------------------
The kernel's compute is unchanged: every MMA sees the shared-memory and tensor-memory bytes
it sees with packed pages, so the results are bitwise the packed build's. Only the loaders
change (the in-place build, ``build(expert_layout=<key>)``):

- an Up stage of a union slot (16 gate rows and 16 up rows, 128 bytes of K each) arrives
  as two 2-D TMA boxes of 16 rows x 128 bytes with the 128-byte swizzle, which is the
  image the packed page's pre-swizzled bytes leave;
- the slot's 32 rows x 4 scale words of that stage are gathered by its loader warp with
  4-byte ``cp.async`` copies (lane ``i``: row ``i``'s four words, one per 512-byte atom)
  into the staging bytes the packed page fills, tracked on the same stage barrier;
- a Down record (48 rows x 128 bytes) arrives as one 2-D TMA box, and the compute warps
  read its scale words straight from ``w2_weight_scale`` instead of the record's tail.

The header (:class:`VllmNvfp4Experts`, FP32 ``[5, 256]``) takes the place of the
``expert_scales`` input: rows 0-3 are the kernel's constants table (``sG``, ``sC1``,
``sC2``, ``gs1``; :func:`expert_scales_from_extras`), row 4 holds the Up and Down TMA
descriptors and the two scale tensors' addresses (:data:`UP_TMAP_OFFSET` and following).
``routed_up`` and ``routed_down`` are vLLM's ``w13_weight`` and ``w2_weight`` themselves.
The kernel's parameter list is the packed build's.

Invariants and scope
--------------------
- :meth:`Nvfp4VllmLayout.materialize` validates vLLM's tensors and copies nothing: the
  views it returns are vLLM's tensors, so re-pointing vLLM's parameters at them is a no-op.
  The descriptors and addresses stay valid only while vLLM's tensors do not move (the
  aggregate adapter refuses sleep mode and weight reloading).
- The constants are the FP4 line's: ``a13``/``a2`` are layer maxima, ``sG`` uses the gate's
  global scale for gate and up. With FLASHINFER_CUTLASS they follow exactly from vLLM's
  per-expert tensors; with ``cutlass`` vLLM folds per-expert input scales, so the table
  must come from the weight cache (``expert_scales=`` in ``materialize``).
- The module imports only the standard library, ``torch`` and ``topology``
  (``cuda.bindings`` when it encodes descriptors), so the kernel generator can import its constants.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import torch

from .topology import TOPOLOGY


EXPERTS = 256

HIDDEN = 6144

SHARD = TOPOLOGY.expert_shard  # one rank's intermediate rows (vLLM's TP split: 256 at TP8, 512 at TP4)

W13_ROWS = 2 * SHARD

W13_ROW_BYTES = HIDDEN // 2

W13_SCALE_COLUMNS = HIDDEN // 16

W2_ROW_BYTES = SHARD // 2

W2_SCALE_COLUMNS = SHARD // 16

DOWN_ROWS = 48

LOW_CTAS = HIDDEN // DOWN_ROWS

# The 128 x 4 scale swizzle: one atom per 128 rows x 4 scale columns.
ATOM_ROWS = 128

ATOM_COLUMNS = 4

ATOM_BYTES = ATOM_ROWS * ATOM_COLUMNS

# The header that replaces ``expert_scales``: FP32 [HEADER_ROWS, 256].
TABLE_ROWS = 4

HEADER_ROWS = TABLE_ROWS + 1

HEADER_BYTES = HEADER_ROWS * EXPERTS * 4

TMAP_BYTES = 128

UP_TMAP_OFFSET = TABLE_ROWS * EXPERTS * 4  # 4,096 (64-byte aligned, as a TMA descriptor must be)

DOWN_TMAP_OFFSET = UP_TMAP_OFFSET + TMAP_BYTES

W13_SCALE_ADDRESS_OFFSET = DOWN_TMAP_OFFSET + TMAP_BYTES  # u64

W2_SCALE_ADDRESS_OFFSET = W13_SCALE_ADDRESS_OFFSET + 8  # u64

assert W2_SCALE_ADDRESS_OFFSET + 8 <= HEADER_BYTES and UP_TMAP_OFFSET % 64 == 0

# TMA boxes: an Up half-slot (16 rows x 128 bytes of K) and a Down record (48 rows x 128 bytes).
UP_BOX = (128, 16)

DOWN_BOX = (128, DOWN_ROWS)

ROUTED_UP_BYTES = EXPERTS * W13_ROWS * W13_ROW_BYTES

ROUTED_DOWN_BYTES = EXPERTS * HIDDEN * W2_ROW_BYTES

#: The per-expert vLLM tensors :func:`expert_scales_from_extras` reads.
EXTRAS = ("w13_weight_scale_2", "w13_input_scale", "w2_weight_scale_2", "w2_input_scale")

def scale_offset(expert, row, k16, rows: int, columns: int):  # ints or generator tracing values
    """Byte offset of the E4M3 scale of (``expert``, ``row``, 16-input block ``k16``) in a swizzled tensor.

    vLLM's ``swizzle_blockscale`` of ``[E, rows, columns]`` scales (``rows`` a multiple of
    128, ``columns`` of 4): ``reshape(E, rows/128, 4, 32, columns/4, 4).permute(0, 1, 4, 3,
    2, 5)``. The kernel computes the same expression for the four-scale word of ``k16 & ~3``.

    Parameters
    ----------
    expert, row, k16 : int
        Expert, matrix row and 16-input block (Python ints, or the kernel's values when
        traced).
    rows, columns : int
        The tensor's rows and scale columns per expert.
    """

    return (
        expert * rows * columns
        + (row // ATOM_ROWS) * (columns // ATOM_COLUMNS) * ATOM_BYTES
        + (k16 // ATOM_COLUMNS) * ATOM_BYTES
        + (row % 32) * 16
        + ((row // 32) % 4) * 4
        + k16 % ATOM_COLUMNS
    )

def swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
    """vLLM's ``swizzle_blockscale`` for unpadded ``[E, rows, columns]`` scales (rows % 128 == 0, columns % 4 == 0).

    Parameters
    ----------
    scales : torch.Tensor
        Row-major E4M3 (or uint8) block scales.
    """

    experts, rows, columns = scales.shape
    if rows % ATOM_ROWS or columns % ATOM_COLUMNS:
        raise ValueError(f"scales {tuple(scales.shape)} would need vLLM's padding")
    raw = scales.view(torch.uint8) if scales.dtype == torch.float8_e4m3fn else scales
    view = raw.reshape(experts, rows // ATOM_ROWS, 4, 32, columns // ATOM_COLUMNS, ATOM_COLUMNS)
    swizzled = view.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(experts, rows, columns)
    return swizzled.view(scales.dtype) if raw is not scales else swizzled

def vllm_from_logical(
    w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, *, gate_first: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The tensors vLLM holds after loading, from logical NVFP4 experts (tests and benchmarks).

    Parameters
    ----------
    w13, s13 : torch.Tensor
        ``[E, 512, 3072]`` codes and ``[E, 512, 384]`` E4M3 scales, gate rows then up rows
        (the NVFP4 MoE reference's ``RankExperts``).
    w2, s2 : torch.Tensor
        ``[E, 6144, 128]`` codes and ``[E, 6144, 16]`` E4M3 scales.
    gate_first : bool
        Keep gate rows first (``--moe-backend cutlass``); False swaps the halves as
        FLASHINFER_CUTLASS does (``reorder_w1w3_to_w3w1``).

    Returns
    -------
    tuple of torch.Tensor
        ``w13_weight``, ``w13_weight_scale``, ``w2_weight``, ``w2_weight_scale``.
    """

    if not gate_first:
        w13 = torch.cat((w13[:, SHARD:], w13[:, :SHARD]), dim=1)
        raw = s13.view(torch.uint8)
        s13 = torch.cat((raw[:, SHARD:], raw[:, :SHARD]), dim=1).view(s13.dtype)
    return w13.contiguous(), swizzle_scales(s13), w2.contiguous(), swizzle_scales(s2)

def _f32(value: torch.Tensor) -> torch.Tensor:
    """Round to FP32 (documents each rounding point of vLLM's constants)."""

    return value.to(torch.float32)

def expert_scales_from_extras(extras: Mapping[str, torch.Tensor], *, folded: bool = True) -> torch.Tensor:
    """The kernel's FP32 ``[4, 256]`` constants from vLLM's per-expert NVFP4 tensors.

    ``a13`` and ``a2`` are the maxima of ``w13_input_scale`` and ``w2_input_scale`` (vLLM's
    FLASHINFER_CUTLASS already holds them repeated); ``sG = RN(ws2_gate * a13)`` and ``sC2 =
    RN(ws2_down * a2)`` are vLLM's folded ``w13_weight_scale_2`` and ``w2_weight_scale_2``
    (``folded``), ``sC1 = RN(sG * RN(1 / a2))``, ``gs1 = RN(1 / a13)``: the table
    ``ffn_pages.expert_scales`` builds from the checkpoint.

    Parameters
    ----------
    extras : Mapping[str, torch.Tensor]
        :data:`EXTRAS` by name, FP32 ``[256]`` each (``w13_weight_scale_2`` may be ``[256,
        2]`` unfolded, gate first).
    folded : bool
        The global scales already include the input scales (vLLM's FlashInfer and CUTLASS
        experts fold them at load); False folds them here.

    Raises
    ------
    ValueError
        A tensor is missing or misshapen, or the input scales differ per expert (vLLM's
        ``cutlass`` backend: its folded scales cannot give the FP4 line's constants).
    """

    missing = [name for name in EXTRAS if name not in extras]
    if missing:
        raise ValueError(f"NVFP4 experts lack per-expert tensors {missing}")
    ws13 = extras["w13_weight_scale_2"].float()
    if ws13.dim() == 2:
        ws13 = ws13[:, 0]
    a13_all = extras["w13_input_scale"].float().reshape(-1)
    a2_all = extras["w2_input_scale"].float().reshape(-1)
    ws2 = extras["w2_weight_scale_2"].float().reshape(-1)
    if ws13.shape != (EXPERTS,) or ws2.shape != (EXPERTS,):
        raise ValueError(f"per-expert global scales must be [{EXPERTS}], got {tuple(ws13.shape)}, {tuple(ws2.shape)}")
    a13 = _f32(a13_all.max())
    a2 = _f32(a2_all.max())
    if folded and not (bool((a13_all == a13).all()) and bool((a2_all == a2).all())):
        raise ValueError(
            "vLLM folded per-expert input scales into the global scales (--moe-backend cutlass); "
            "pass the weight cache's expert_scales table instead"
        )
    sg = ws13 if folded else _f32(ws13 * a13)
    sc2 = ws2 if folded else _f32(ws2 * a2)
    sc1 = _f32(sg * _f32(1.0 / a2))
    gs1 = _f32(1.0 / a13)
    return torch.stack((sg, sc1, sc2, gs1.expand(EXPERTS))).float().contiguous()

def up_tensor_map(w13_address: int) -> torch.Tensor:
    """Encode the Up TMA descriptor over ``w13_weight`` at ``w13_address`` (128 bytes, on the CPU).

    ``w13_weight`` as bytes ``[256 x 512 rows, 3072]``; boxes of 16 rows x 128 bytes of K
    with the 128-byte swizzle, at coordinates ``(128 ks, 512 e + row)``.

    Parameters
    ----------
    w13_address : int
        Device address of expert 0's first code byte (16-byte aligned).
    """

    from .expert_layout_fp8 import _encode_uint8_tensor_map

    return _encode_uint8_tensor_map(w13_address, (W13_ROW_BYTES, EXPERTS * W13_ROWS), (W13_ROW_BYTES,), UP_BOX,
                                    "vLLM NVFP4 w13")

def down_tensor_map(w2_address: int) -> torch.Tensor:
    """Encode the Down TMA descriptor over ``w2_weight`` at ``w2_address`` (128 bytes, on the CPU).

    ``w2_weight`` as bytes ``[256 x 6144 rows, 128]``; boxes of 48 rows x 128 bytes with the
    128-byte swizzle, at coordinates ``(0, 6144 e + 48 c)`` (low CTA ``c``'s record).

    Parameters
    ----------
    w2_address : int
        Device address of expert 0's first code byte (16-byte aligned).
    """

    from .expert_layout_fp8 import _encode_uint8_tensor_map

    return _encode_uint8_tensor_map(w2_address, (W2_ROW_BYTES, EXPERTS * HIDDEN), (W2_ROW_BYTES,), DOWN_BOX,
                                    "vLLM NVFP4 w2")

@dataclass(frozen=True, slots=True)
class VllmNvfp4Experts:
    """One layer's routed experts as vLLM holds them, and the header the in-place kernel reads.

    ``w13``/``w13_scale``/``w2``/``w2_scale`` are vLLM's tensors (not copies); the host
    adapter re-points vLLM's parameters at them, which changes nothing.

    Parameters
    ----------
    layout : Nvfp4VllmLayout
        The layout that validated the tensors.
    weights : tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ``w13_weight``, ``w13_weight_scale``, ``w2_weight``, ``w2_weight_scale``.
    header : torch.Tensor
        FP32 ``[5, 256]``: the constants table, then the descriptors and scale addresses.
    """

    layout: Nvfp4VllmLayout
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    header: torch.Tensor

    def w13(self) -> torch.Tensor:
        """Return vLLM's ``w13_weight``."""

        return self.weights[0]

    def w13_scale(self) -> torch.Tensor:
        """Return vLLM's ``w13_weight_scale``."""

        return self.weights[1]

    def w2(self) -> torch.Tensor:
        """Return vLLM's ``w2_weight``."""

        return self.weights[2]

    def w2_scale(self) -> torch.Tensor:
        """Return vLLM's ``w2_weight_scale``."""

        return self.weights[3]

    def expert_scales(self) -> torch.Tensor:
        """Return the header's constants table (FP32 ``[4, 256]``, a view)."""

        return self.header[:TABLE_ROWS]

    def kernel_inputs(self) -> dict[str, torch.Tensor]:
        """Return the MoE operator's inputs this layer replaces: ``routed_up``, ``routed_down``, ``expert_scales``."""

        return {"routed_up": self.w13(), "routed_down": self.w2(), "expert_scales": self.header}

@dataclass(frozen=True, slots=True)
class Nvfp4VllmLayout:
    """Where the in-place kernel finds vLLM's NVFP4 routed experts (module docstring).

    Parameters
    ----------
    key : str
        Build identity: the ``expert_layout`` factory argument and the artifact suffix.
    gate_first : bool
        ``w13``'s gate rows come first (``--moe-backend cutlass``); False is
        FLASHINFER_CUTLASS's up-first order.
    """

    key: str
    gate_first: bool

    @property
    def artifact_suffix(self) -> str:
        """Suffix of every artifact name built with this layout."""

        return f"_{self.key}"

    @property
    def gate_row(self) -> int:
        """First gate row of an expert's ``w13``."""

        return 0 if self.gate_first else SHARD

    @property
    def up_row(self) -> int:
        """First up row of an expert's ``w13``."""

        return SHARD if self.gate_first else 0

    def build_arguments(self) -> dict[str, str]:
        """Factory arguments that select this layout (``build``)."""

        return {"expert_layout": self.key}

    def materialize(
        self,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        extras: Mapping[str, torch.Tensor],
        expert_scales: torch.Tensor | None = None,
    ) -> VllmNvfp4Experts:
        """Validate one layer's vLLM tensors and build its header; nothing is copied.

        Parameters
        ----------
        w13, w13_scale, w2, w2_scale : torch.Tensor
            vLLM's ``w13_weight`` (uint8 ``[256, 512, 3072]``), ``w13_weight_scale`` (E4M3
            ``[256, 512, 384]``, swizzled), ``w2_weight`` (uint8 ``[256, 6144, 128]``) and
            ``w2_weight_scale`` (E4M3 ``[256, 6144, 16]``, swizzled), contiguous, on one GPU.
        extras : Mapping[str, torch.Tensor]
            vLLM's per-expert global and input scales (:data:`EXTRAS`).
        expert_scales : torch.Tensor or None
            The weight cache's FP32 ``[4, 256]`` constants. When given it is the table; for
            this layout's folded FlashInfer scales it must equal :func:`expert_scales_from_extras`.

        Returns
        -------
        VllmNvfp4Experts
            vLLM's tensors and the header (FP32 ``[5, 256]`` on their device).

        Raises
        ------
        ValueError
            A tensor has another shape, dtype, padding or device, is not contiguous or
            16-byte aligned; or the constants disagree.
        """

        for name, tensor, shape, dtype in (
            ("w13_weight", w13, (EXPERTS, W13_ROWS, W13_ROW_BYTES), torch.uint8),
            ("w13_weight_scale", w13_scale, (EXPERTS, W13_ROWS, W13_SCALE_COLUMNS), torch.float8_e4m3fn),
            ("w2_weight", w2, (EXPERTS, HIDDEN, W2_ROW_BYTES), torch.uint8),
            ("w2_weight_scale", w2_scale, (EXPERTS, HIDDEN, W2_SCALE_COLUMNS), torch.float8_e4m3fn),
        ):
            # The swizzled scales keep their logical shape only without vLLM's padding.
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"routed experts: vLLM's {name} must be {dtype} {shape} (--moe-backend flashinfer_cutlass "
                    f"or cutlass), got {tensor.dtype} {tuple(tensor.shape)}"
                )
            if not tensor.is_contiguous() or tensor.data_ptr() % 16:
                raise ValueError(f"routed experts: vLLM's {name} must be contiguous and 16-byte aligned")
            if tensor.device != w13.device:
                raise ValueError(f"routed experts: {name} is on {tensor.device}, w13_weight on {w13.device}")
        device = w13.device
        table = expert_scales_from_extras(extras) if expert_scales is None or not self.gate_first else None
        if expert_scales is not None:
            given = expert_scales.to(device=device, dtype=torch.float32).reshape(TABLE_ROWS, EXPERTS)
            if table is not None and not torch.equal(given, table.to(device)):
                raise ValueError("the weight cache's expert_scales differ from vLLM's per-expert NVFP4 scales")
            table = given
        assert table is not None
        header = torch.zeros(HEADER_ROWS, EXPERTS, dtype=torch.float32)
        header[:TABLE_ROWS] = table.cpu()
        raw = header.view(torch.uint8).view(-1)
        if device.type == "cuda":
            raw[UP_TMAP_OFFSET : UP_TMAP_OFFSET + TMAP_BYTES] = up_tensor_map(w13.data_ptr())
            raw[DOWN_TMAP_OFFSET : DOWN_TMAP_OFFSET + TMAP_BYTES] = down_tensor_map(w2.data_ptr())
        addresses = torch.tensor([w13_scale.data_ptr(), w2_scale.data_ptr()], dtype=torch.int64)
        raw[W13_SCALE_ADDRESS_OFFSET : W2_SCALE_ADDRESS_OFFSET + 8] = addresses.view(torch.uint8)
        return VllmNvfp4Experts(self, (w13, w13_scale, w2, w2_scale), header.to(device))

#: vLLM's FLASHINFER_CUTLASS NVFP4 experts (``--moe-backend flashinfer_cutlass``): up rows first.
VLLM_FLASHINFER_CUTLASS = Nvfp4VllmLayout("vllm_flashinfer_cutlass", gate_first=False)

#: vLLM's own CUTLASS NVFP4 experts (``--moe-backend cutlass``): gate rows first, same swizzle.
VLLM_CUTLASS = Nvfp4VllmLayout("vllm_cutlass", gate_first=True)

_LAYOUTS = {layout.key: layout for layout in (VLLM_FLASHINFER_CUTLASS, VLLM_CUTLASS)}

def nvfp4_layout_for(key: str) -> Nvfp4VllmLayout:
    """Return the layout a build's ``expert_layout`` argument names (the only such mapping).

    Parameters
    ----------
    key : str
        :attr:`Nvfp4VllmLayout.key`.
    """

    try:
        return _LAYOUTS[key]
    except KeyError:
        raise ValueError(f"unknown NVFP4 expert layout {key!r}; expected one of {sorted(_LAYOUTS)}") from None

__all__ = [
    "VLLM_CUTLASS",
    "VLLM_FLASHINFER_CUTLASS",
    "Nvfp4VllmLayout",
    "VllmNvfp4Experts",
    "expert_scales_from_extras",
    "nvfp4_layout_for",
    "scale_offset",
    "swizzle_scales",
    "vllm_from_logical",
]
