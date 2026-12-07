# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch preparation for the GLM-5.3 c1 decode kernels (Python ports of the kernels' C++ host preparers).

Every kernel of ``kernels_<topology>.json`` exports one or two entries (``glm53_c1.<op>`` and its
single-process ``_local`` form), each with a *prepare* function: it checks the bound tensors and
returns the launch (grid, block, dynamic shared memory, and the kernel parameters in the compiled
ABI order). This module is a line-by-line port of the kernel generator's C++ host preparers, keyed by the
same prepare-function names, so a launch here has the same parameter bytes as the C++ preparers'.

Inputs (:class:`Call`): ``tensors`` (torch tensors, or :class:`TensorSpec` for plan replays: only
``shape``, ``data_ptr()``, ``element_size()`` and the device are read), ``scalars`` (``int`` ranks,
``str`` slice names and :class:`PeerArena` peer-memory arenas), as the C++ ``KernelCall``.

Constants: each build's host constants (``kQTokens``, ``kMailboxBytes``, ..., kernel.py's
``constexpr`` lines, and its ``#define`` switches) come from the record (``host_constants``); the
block shape and dynamic shared memory are the compiled schedule's (the generator's launch record); the rank
count is the topology's (``peer_bases.h``'s ``kRanks``: 4 at TP4, 8 at TP8x2).

Switches that no served c1 build sets (MLA worker lanes, seam ``xg``, selection epochs, served
mailboxes, the MoE seam, the grammar head) raise :class:`NotImplementedError` instead of being ported.
"""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

INT32_MAX = 2**31 - 1
_U64 = (1 << 64) - 1


class PrepareError(ValueError):
    """A bound call does not match the kernel (tvm-ffi ``ValueError`` in the C++ preparers)."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise PrepareError(message)


def _i32(value: int) -> int:
    """``static_cast<int32_t>`` of an int64."""

    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= 1 << 31 else value


def _trunc_div(a: int, b: int) -> int:
    """C++ integer division (truncation toward zero)."""

    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


# ----------------------------------------------------------------------------------------------
# Calls: tensors, peer-memory arenas


@dataclass(frozen=True)
class TensorSpec:
    """A tensor described by address and shape (plan replays and parity checks; no storage)."""

    shape: tuple[int, ...]
    address: int
    itemsize: int
    device_type: str = "cuda"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_cuda(self) -> bool:
        return self.device_type == "cuda"

    def data_ptr(self) -> int:
        return self.address

    def element_size(self) -> int:
        return self.itemsize


@dataclass(frozen=True)
class PeerArena:
    """The C++ ``PeerMemoryArena`` as the preparers read it (one rank's view of a peer-memory arena)."""

    rank: int
    world_size: int
    local_address: int
    peer_addresses: tuple[int, ...]
    slice_ids: tuple[str, ...]
    slice_offsets: tuple[int, ...]
    slice_sizes: tuple[int, ...]
    slice_alignments: tuple[int, ...] = ()
    bytes_per_rank: int = 0
    device_peer_addresses: int = 0
    closed: bool = False


@dataclass(frozen=True)
class DeviceBuffer:
    address: int
    size_bytes: int
    alignment: int


@dataclass(frozen=True)
class Call:
    """A bound operator invocation (the C++ ``KernelCall``)."""

    tensors: Sequence[Any]
    scalars: Sequence[Any] = ()
    workspace: DeviceBuffer | None = None
    device: int = 0

    def tensor(self, index: int) -> Any:
        if not 0 <= index < len(self.tensors):
            raise IndexError(
                f"KernelCall tensor slot {index} is out of range for {len(self.tensors)} tensors")
        return self.tensors[index]

    def scalar(self, index: int, kind: type) -> Any:
        if not 0 <= index < len(self.scalars):
            raise IndexError(
                f"KernelCall scalar slot {index} is out of range for {len(self.scalars)} scalars")
        value = self.scalars[index]
        if kind is int and isinstance(value, bool) or not isinstance(value, kind):
            raise TypeError(f"KernelCall scalar slot {index} is {type(value).__name__}, not {kind.__name__}")
        return value


def _ndim(tensor: Any) -> int:
    return int(tensor.ndim)


def _size(tensor: Any, axis: int) -> int:
    return int(tensor.shape[axis])


def _ptr(tensor: Any) -> int:
    return int(tensor.data_ptr())


def _bits(tensor: Any) -> int:
    return int(tensor.element_size()) * 8


def _is_cpu(tensor: Any) -> bool:
    return not bool(tensor.is_cuda)


def tensor_bytes(tensor: Any, element_bytes: int) -> int:
    """peer_bases.h ``TensorBytes``: ``element_bytes`` times the element count (not the dtype)."""

    count = element_bytes
    for axis in range(_ndim(tensor)):
        count *= _size(tensor, axis)
    return count


def _check_shape(tensor: Any, shape: Sequence[int], owner: str, name: str) -> None:
    matches = _ndim(tensor) == len(shape) and all(
        _size(tensor, axis) == extent for axis, extent in enumerate(shape))
    _check(matches, f"{owner} {name} has an unexpected shape")


def _check_bytes(tensor: Any, element_bytes: int, expected: int, owner: str, name: str) -> None:
    _check(tensor_bytes(tensor, element_bytes) == expected, f"{owner} {name} must hold {expected} bytes")


# peer_bases.h


def peer_bases_from_tensors(call: Call, first: int, mailbox_bytes: int, ranks: int) -> list[int]:
    bases = []
    for peer in range(ranks):
        mailbox = call.tensor(first + peer)
        _check(tensor_bytes(mailbox, 4) == mailbox_bytes,
               f"local mailbox {peer} must hold {mailbox_bytes} bytes")
        bases.append(_ptr(mailbox))
    return bases


def arena_slice_offset(arena: PeerArena | None, name: str, required: int, ranks: int) -> int:
    if arena is None or arena.closed:
        raise RuntimeError("fused kernel requires an open peer-memory arena")
    _check(arena.world_size == ranks, f"fused kernels require a {ranks}-rank arena")
    for index, slice_id in enumerate(arena.slice_ids):
        if slice_id == name:
            _check(arena.slice_sizes[index] >= required, f"arena slice {name} is smaller than {required} bytes")
            _check(arena.slice_offsets[index] % 128 == 0, f"arena slice {name} must be 128-byte aligned")
            return arena.slice_offsets[index]
    raise PrepareError(f"peer-memory arena has no slice named {name}")


def peer_bases_from_arena(arena: PeerArena, offset: int, ranks: int) -> list[int]:
    return [arena.peer_addresses[peer] + offset for peer in range(ranks)]


# ----------------------------------------------------------------------------------------------
# Parameters and launches (the C++ kernel.h ABI)


@dataclass(frozen=True)
class Parameter:
    """One kernel argument: its ABI bytes, alignment and C++ type name."""

    kind: str  # "pointer" | "scalar" | "by_value"
    data: bytes
    alignment: int
    type_name: str


def pointer(tensor: Any) -> Parameter:
    """``PointerParameter(tensor)``: the tensor's data address."""

    return Parameter("pointer", struct.pack("<Q", _ptr(tensor) & _U64), 8, "void*")


def raw_pointer(address: int) -> Parameter:
    """``PointerParameter(int64_t)``: a validated raw device address."""

    _check(address > 0, "raw device pointer must be a positive int64")
    return Parameter("pointer", struct.pack("<Q", address), 8, "void*")


def null_pointer() -> Parameter:
    return Parameter("pointer", struct.pack("<Q", 0), 8, "void*")


def i32(value: int) -> Parameter:
    return Parameter("scalar", struct.pack("<i", _i32(value)), 4, "int32_t")


def u64(value: int) -> Parameter:
    return Parameter("scalar", struct.pack("<Q", value & _U64), 8, "uint64_t")


def by_value(data: bytes, alignment: int, type_name: str) -> Parameter:
    return Parameter("by_value", bytes(data), alignment, type_name)


class ParameterBlock:
    """Host storage holding every parameter at its alignment; ``addresses`` is CUDA's ``void**``."""

    def __init__(self, parameters: Sequence[Parameter]) -> None:
        offsets = []
        size = 0
        for parameter in parameters:
            size = (size + parameter.alignment - 1) // parameter.alignment * parameter.alignment
            offsets.append(size)
            size += len(parameter.data)
        self._storage = ctypes.create_string_buffer(size + 128)
        base = ctypes.addressof(self._storage)
        base = (base + 127) // 128 * 128
        self.addresses = tuple(base + offset for offset in offsets)
        for address, parameter in zip(self.addresses, parameters):
            ctypes.memmove(address, parameter.data, len(parameter.data))
        self.pointer_array = (ctypes.c_void_p * max(1, len(parameters)))(*self.addresses)


@dataclass(frozen=True)
class Launch:
    """``KernelLaunch``: the physical configuration and ordered arguments of one launch."""

    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_memory_bytes: int
    parameters: tuple[Parameter, ...]
    cluster_dimensions: tuple[int, int, int] | None = None
    cooperative: bool = False
    _block: list = field(default_factory=list, compare=False, repr=False)

    def __post_init__(self) -> None:
        for name, dims in (("grid", self.grid), ("block", self.block)):
            _check(len(dims) == 3 and all(d > 0 for d in dims), f"{name} extents must be positive integers")
        _check(self.shared_memory_bytes >= 0, "shared memory size must be non-negative")

    def append(self, *parameters: Parameter) -> Launch:
        return replace(self, parameters=self.parameters + tuple(parameters), _block=[])

    def parameter_block(self) -> ParameterBlock:
        """The packed parameters (built once, kept alive with this launch)."""

        if not self._block:
            self._block.append(ParameterBlock(self.parameters))
        return self._block[0]

    @property
    def parameter_addresses(self) -> tuple[int, ...]:
        return self.parameter_block().addresses

    def parameter_bytes(self) -> bytes:
        """Every parameter's bytes, concatenated (parity checks)."""

        return b"".join(parameter.data for parameter in self.parameters)


# ----------------------------------------------------------------------------------------------
# Per-build constants


class KernelSpec:
    """What a preparer needs from one record: host constants, defines, block, smem and kRanks."""

    def __init__(self, entry: dict, ranks: int) -> None:
        self.key = entry["key"]
        self.name = entry["name"]
        self.family = entry["family"]
        self.ranks = ranks
        self.block = tuple(entry["block"])
        self.shared_memory_bytes = int(entry["shared_memory_bytes"])
        if entry.get("cluster_dimensions") or entry.get("cooperative"):
            raise NotImplementedError(f"{self.name}: cluster or cooperative launches are not ported")
        constants: dict[str, Any] = {}
        defines: dict[str, str] = {}
        for ctype, name, value in entry.get("host_constants", []):
            if ctype == "#define":
                defines[name] = value
            elif ctype.startswith("int64_t["):
                constants[name] = tuple(value)
            else:
                constants[name] = value
        self.c = SimpleNamespace(**constants)
        self.defines = defines

    def define(self, name: str, default: int = 0) -> int:
        """The value of a preprocessor switch (``#ifndef X / #define X default``)."""

        return int(self.defines.get(name, default))

    def defined(self, name: str) -> bool:
        return name in self.defines

    def launch(self, grid: int | tuple[int, int, int], parameters: Sequence[Parameter]) -> Launch:
        grid3 = (grid, 1, 1) if isinstance(grid, int) else tuple(grid)
        return Launch(grid3, self.block, self.shared_memory_bytes, tuple(parameters))


# ----------------------------------------------------------------------------------------------
# CUDA driver calls of the preparers (libcuda.so.1, resolved by symbol name)

_DRIVER: dict[str, Any] = {}


def _libcuda() -> ctypes.CDLL:
    if "lib" not in _DRIVER:
        _DRIVER["lib"] = ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_LOCAL)
    return _DRIVER["lib"]


def _tensor_map_enum(group: str, name: str) -> int:
    from cuda.bindings import driver

    return int(getattr(getattr(driver, group), name))


def encode_tensor_map_tiled(data_type: str, address: int, dims: Sequence[int], strides: Sequence[int],
                            box: Sequence[int], element_strides: Sequence[int], *, swizzle: str,
                            l2_promotion: str) -> bytes:
    """``cuTensorMapEncodeTiled`` (interleave none, OOB fill none); returns the 128-byte CUtensorMap."""

    function = _libcuda().cuTensorMapEncodeTiled
    function.restype = ctypes.c_int
    rank = len(dims)
    storage = ctypes.create_string_buffer(128 + 128)
    map_address = (ctypes.addressof(storage) + 127) // 128 * 128
    result = function(
        ctypes.c_void_p(map_address),
        ctypes.c_int(_tensor_map_enum("CUtensorMapDataType", f"CU_TENSOR_MAP_DATA_TYPE_{data_type}")),
        ctypes.c_uint32(rank),
        ctypes.c_void_p(address),
        (ctypes.c_uint64 * rank)(*dims),
        (ctypes.c_uint64 * max(1, rank - 1))(*strides),
        (ctypes.c_uint32 * rank)(*box),
        (ctypes.c_uint32 * rank)(*element_strides),
        ctypes.c_int(_tensor_map_enum("CUtensorMapInterleave", "CU_TENSOR_MAP_INTERLEAVE_NONE")),
        ctypes.c_int(_tensor_map_enum("CUtensorMapSwizzle", f"CU_TENSOR_MAP_SWIZZLE_{swizzle}")),
        ctypes.c_int(_tensor_map_enum("CUtensorMapL2promotion", f"CU_TENSOR_MAP_L2_PROMOTION_{l2_promotion}")),
        ctypes.c_int(_tensor_map_enum("CUtensorMapFloatOOBfill", "CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE")),
    )
    if result != 0:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed with error {result}")
    return ctypes.string_at(map_address, 128)


# Host copies of device words, registered by their owner when it writes them (vLLM embedding): a preparer that runs
# inside a CUDA stream capture (vLLM's FULL-graph capture) cannot synchronize the context to read them back. The die
# placement's role tables (``c1v/placement.py``) are written once, before any capture, and never change.
_HOST_WORDS: dict[int, bytes] = {}


def register_host_words(address: int, data: bytes) -> None:
    """Register the host copy of the device words at ``address`` (read by :func:`read_device_words`)."""

    _HOST_WORDS[int(address)] = bytes(data)


def read_device_words(tensor: Any, count: int) -> bytes:
    """The first ``count`` uint32 of a tensor: host memory directly, a registered host copy, else device memory after
    a context sync."""

    size = 4 * count
    if _is_cpu(tensor):
        return ctypes.string_at(_ptr(tensor), size)
    host = _HOST_WORDS.get(_ptr(tensor))
    if host is not None and len(host) >= size:
        return host[:size]
    lib = _libcuda()
    lib.cuCtxSynchronize.restype = ctypes.c_int
    result = lib.cuCtxSynchronize()
    if result != 0:
        raise RuntimeError(f"cuCtxSynchronize before reading the role table failed with error {result}")
    buffer = ctypes.create_string_buffer(size)
    lib.cuMemcpyDtoH_v2.restype = ctypes.c_int
    result = lib.cuMemcpyDtoH_v2(buffer, ctypes.c_uint64(_ptr(tensor)), ctypes.c_size_t(size))
    if result != 0:
        raise RuntimeError(f"reading the die placement's role table failed with error {result}")
    return buffer.raw


# ----------------------------------------------------------------------------------------------
# prologue/kernel.cpp

_HIDDEN = 6144


def _prologue(k: KernelSpec, call: Call) -> Launch:
    c, owner = k.c, "prologue"
    vocab, rope_dim = 154880, 64
    rope_table = call.tensor(3)
    _check_shape(call.tensor(0), (c.kQTokens,), owner, "token_ids")
    _check_shape(call.tensor(1), (1,), owner, "position")
    _check_shape(call.tensor(2), (vocab, _HIDDEN), owner, "embedding")
    _check(_ndim(rope_table) == 2 and _size(rope_table, 1) == rope_dim
           and c.kQTokens <= _size(rope_table, 0) <= INT32_MAX,
           "prologue rope_table must be [capacity, 64]")
    _check_shape(call.tensor(4), (c.kQTokens, _HIDDEN), owner, "hidden")
    _check_shape(call.tensor(5), (c.kQTokens, rope_dim), owner, "freq")
    return k.launch(c.kQTokens, [
        pointer(call.tensor(0)), pointer(call.tensor(1)), pointer(call.tensor(2)), pointer(rope_table),
        pointer(call.tensor(4)), pointer(call.tensor(5)), i32(_size(rope_table, 0))])


# ----------------------------------------------------------------------------------------------
# mtp_preprocess/kernel.cpp


def _mtp_preprocess_launch(k: KernelSpec, call: Call, first_result: int, rank: int,
                           bases: Sequence[int]) -> Launch:
    c, owner = k.c, "MTP preprocess"
    inp, res = call.tensor, (lambda i: call.tensor(first_result + i))
    _check_bytes(inp(0), 2, c.kQTokens * c.kHidden * 2, owner, "rows")
    _check_bytes(inp(1), 4, c.kHidden * 4, owner, "gamma")
    _check_bytes(inp(2), 1, c.kWeightBytes, owner, "eh_weight")
    _check_bytes(inp(3), 4, 4, owner, "position")
    _check_bytes(inp(4), 4, 4, owner, "full_epoch")
    _check_bytes(res(0), 2, c.kQTokens * c.kHidden * 2, owner, "local_o")
    _check_bytes(res(1), 2, c.kQTokens * c.kHidden * 2, owner, "final")
    _check(0 <= rank < k.ranks, f"peer rank must be in [0, {k.ranks})")
    return k.launch(c.kGridCtas, [
        pointer(inp(0)), pointer(inp(1)), pointer(inp(2)), pointer(inp(3)), pointer(res(0)),
        pointer(res(1)), pointer(inp(4)), i32(rank), *(u64(b) for b in bases)])


def _mtp_preprocess_local(k: KernelSpec, call: Call) -> Launch:
    rank = _i32(call.scalar(0, int))
    return _mtp_preprocess_launch(k, call, 5 + k.ranks, rank,
                                  peer_bases_from_tensors(call, 5, k.c.kMailboxBytes, k.ranks))


def _mtp_preprocess(k: KernelSpec, call: Call) -> Launch:
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    offset = arena_slice_offset(arena, name, k.c.kMailboxBytes, k.ranks)
    return _mtp_preprocess_launch(k, call, 5, _i32(arena.rank), peer_bases_from_arena(arena, offset, k.ranks))


# ----------------------------------------------------------------------------------------------
# lm_head/kernel_top1.cpp (+ kernel_top1_sampled.cpp, kernel_top1_tail.cpp, kernel_top1_htds.cpp)


def _top1_checks(k: KernelSpec, inp: Callable[[int], Any], res: Callable[[int], Any], owner: str) -> None:
    c = k.c
    _check_bytes(inp(0), 2, c.kQTokens * c.kHidden * 2, owner, "x")
    _check_bytes(inp(1), 2, c.kHidden * 2, owner, "norm_weight")
    _check_bytes(inp(2), 2, c.kPaddedRows * c.kHidden * 2, owner, "lm_head")
    _check_bytes(inp(3), 4, c.kDoneWords * 4, owner, "done")


def _top1_result_checks(k: KernelSpec, res: Callable[[int], Any], owner: str) -> None:
    c = k.c
    _check_bytes(res(0), 4, c.kQTokens * c.kVocabShard * 4, owner, "logits")
    _check_bytes(res(1), 4, c.kQTokens * c.kGridCtas * 2 * 4, owner, "partials")
    _check_bytes(res(2), 4, c.kQTokens * 4 * 4, owner, "rank_record")
    _check_bytes(res(3), 4, c.kQTokens * 2 * 4, owner, "winner")
    _check_bytes(res(4), 2, c.kQTokens * c.kHidden * 2, owner, "norm_rows")
    _check_bytes(res(5), 4, c.kQTokens * 4, owner, "tokens")


def _top1_parameters(inp: Callable[[int], Any], res: Callable[[int], Any], rank: int,
                     bases: Sequence[int]) -> list[Parameter]:
    return [pointer(inp(0)), pointer(inp(1)), pointer(inp(2)), pointer(res(0)), pointer(res(1)),
            pointer(res(2)), pointer(res(3)), pointer(inp(3)), pointer(res(4)), pointer(res(5)), i32(rank),
            *(u64(b) for b in bases)]


def _top1_launch(k: KernelSpec, call: Call, first_result: int, rank: int, bases: Sequence[int],
                 extra: tuple[int, str] | None = None) -> Launch:
    """MakeTop1Launch; ``extra`` = (words, name) of the sampled/tail builds' input 4 (appended last)."""

    owner = "lm_head_top1"
    inp, res = call.tensor, (lambda i: call.tensor(first_result + i))
    _top1_checks(k, inp, res, owner)
    if extra is not None:
        _check_bytes(inp(4), 4, extra[0] * 4, owner, extra[1])
    _top1_result_checks(k, res, owner)
    _check(0 <= rank < k.ranks, f"peer rank must be in [0, {k.ranks})")
    parameters = _top1_parameters(inp, res, rank, bases)
    if extra is not None:
        parameters.append(pointer(inp(4)))
    return k.launch(k.c.kGridCtas, parameters)


def _top1_local(k: KernelSpec, call: Call, inputs: int, extra: tuple[int, str] | None = None) -> Launch:
    rank = _i32(call.scalar(0, int))
    return _top1_launch(k, call, inputs + k.ranks, rank,
                        peer_bases_from_tensors(call, inputs, k.c.kMailboxBytes, k.ranks), extra)


def _top1_model(k: KernelSpec, call: Call, inputs: int, extra: tuple[int, str] | None = None) -> Launch:
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    offset = arena_slice_offset(arena, name, k.c.kMailboxBytes, k.ranks)
    return _top1_launch(k, call, inputs, _i32(arena.rank), peer_bases_from_arena(arena, offset, k.ranks), extra)


_TAIL_TOKENS = (4, "token_ids")


def _htds_layout(k: KernelSpec) -> SimpleNamespace:
    c = k.c
    duty = c.kHtdsDuty
    sampled = k.define("GLM53_HTDS_SAMPLED", 0) != 0
    if k.define("GLM53_GRAMMAR", 0) != 0:
        raise NotImplementedError(f"{k.name}: the grammar head is not part of the c1 port")
    duty_inputs = 5 if duty == 1 else 3 if duty == 2 else 0
    sampled_inputs = 1 if sampled else 0
    grammar_first = 7 + sampled_inputs + duty_inputs
    return SimpleNamespace(
        table_rows=154881, pages_bytes=64 * 6 * 24576,
        slice_bytes=4096 + c.kQTokens * 2 * 8 * 64 * 8 * 16, duty=duty, sampled=sampled,
        sampled_inputs=sampled_inputs, inputs=grammar_first)


def _htds_launch(k: KernelSpec, call: Call, first_result: int, rank: int, bases: Sequence[int]) -> Launch:
    c, h, owner = k.c, _htds_layout(k), "lm_head_top1"
    if k.ranks != 8:
        raise NotImplementedError(f"{k.name}: the HTDS head is a TP8 build")
    base_input = call.tensor
    inp = (lambda i: call.tensor(i if i < 4 else i + h.sampled_inputs))
    res = (lambda i: call.tensor(first_result + i))
    _check(c.kQTokens == 1 or (c.kQTokens == 4 and h.duty == 0),
           "the htds head serves one-row draft steps or sends a four-row target head's partials")
    _top1_checks(k, inp, res, owner)
    _check_bytes(inp(4), 4, h.table_rows * c.kHidden * 4, owner, "htds_table")
    _check_bytes(inp(5), 1, h.pages_bytes, owner, "htds_pages")
    _check_bytes(inp(6), 4, c.kHidden * 4, owner, "htds_gamma")
    if h.sampled:
        _check(c.kQTokens == 4 and h.duty == 0, "sampled_skip serves the target head")
        _check_bytes(base_input(4), 4, 8 * 4, owner, "sampling_config")
    _top1_result_checks(k, res, owner)
    _check_bytes(res(6), 2, c.kHidden * 2, owner, "xin_out")
    duties: list[Parameter] = []
    if h.duty == 1:
        _check_bytes(inp(7), 4, 4, owner, "accept")
        _check_bytes(inp(8), 4, 4 * 4, owner, "catchup_tokens")
        _check_bytes(inp(9), 4, 4, owner, "position")
        _check_bytes(inp(10), 4, 4 * 4, owner, "token_ids")
        _check_bytes(res(7), 4, 64 * 4, owner, "freq")
        _check_bytes(res(8), 4, 4, owner, "propose0_position")
        _check_bytes(res(9), 4, 4, owner, "propose1_position")
        duties = [pointer(inp(7)), pointer(inp(8)), pointer(inp(9)), pointer(inp(10)), pointer(inp(11)),
                  pointer(res(7)), pointer(res(8)), pointer(res(9))]
    elif h.duty == 2:
        _check_bytes(inp(7), 4, 4, owner, "position")
        _check_bytes(inp(8), 4, 4 * 4, owner, "token_ids")
        _check_bytes(res(7), 4, 64 * 4, owner, "freq")
        duties = [pointer(inp(7)), pointer(inp(8)), pointer(inp(9)), pointer(res(7))]
    _check(0 <= rank < k.ranks, f"peer rank must be in [0, {k.ranks})")
    parameters = _top1_parameters(inp, res, rank, bases)
    if h.sampled:
        parameters.append(pointer(base_input(4)))
    parameters += [pointer(inp(4)), pointer(inp(5)), pointer(inp(6)), pointer(res(6))]
    parameters += duties
    return k.launch(c.kGridCtas, parameters)


def _top1_htds_local(k: KernelSpec, call: Call) -> Launch:
    h = _htds_layout(k)
    rank = _i32(call.scalar(0, int))
    return _htds_launch(k, call, h.inputs + 8, rank, peer_bases_from_tensors(call, h.inputs, h.slice_bytes, k.ranks))


def _top1_htds(k: KernelSpec, call: Call) -> Launch:
    h = _htds_layout(k)
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    offset = arena_slice_offset(arena, name, h.slice_bytes, k.ranks)
    return _htds_launch(k, call, h.inputs, _i32(arena.rank), peer_bases_from_arena(arena, offset, k.ranks))


# ----------------------------------------------------------------------------------------------
# dense_ffn/kernel_q4_w8a8.cpp


def _dense_launch(k: KernelSpec, call: Call, first_result: int, rank: int, bases: Sequence[int]) -> Launch:
    c, owner = k.c, "dense FFN"
    inp, res = call.tensor, (lambda i: call.tensor(first_result + i))
    _check_bytes(inp(0), 2, c.kQ * c.kHidden * 2, owner, "x")
    _check_bytes(inp(1), 2, c.kHidden * 2, owner, "gamma")
    _check_bytes(inp(2), 1, c.kDenseUpBytes, owner, "dense_up")
    _check_bytes(inp(3), 1, c.kDenseDownBytes, owner, "dense_down")
    _check_bytes(inp(4), 4, 2 * 4, owner, "act_inv_scales")
    _check_bytes(inp(5), 4, 4, owner, "full_epoch")
    _check_bytes(inp(6), 4, c.kFlagWords * 4, owner, "flags")
    _check_bytes(res(0), 2, c.kQ * c.kIntermediate * 2, owner, "activation")
    _check_bytes(res(1), 2, c.kQ * c.kHidden * 2, owner, "local_o")
    _check_bytes(res(2), 2, c.kQ * c.kHidden * 2, owner, "final")
    _check(0 <= rank < k.ranks, f"peer rank must be in [0, {k.ranks})")
    return k.launch(c.kGridCtas, [
        pointer(inp(0)), pointer(inp(1)), pointer(inp(2)), pointer(inp(3)), pointer(inp(4)), pointer(res(0)),
        pointer(res(1)), pointer(res(2)), pointer(inp(5)), pointer(inp(6)), i32(rank), *(u64(b) for b in bases)])


def _dense_local(k: KernelSpec, call: Call) -> Launch:
    rank = _i32(call.scalar(0, int))
    return _dense_launch(k, call, 7 + k.ranks, rank, peer_bases_from_tensors(call, 7, k.c.kMailboxBytes, k.ranks))


def _dense(k: KernelSpec, call: Call) -> Launch:
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    rows = arena_slice_offset(arena, name, k.c.kMailboxBytes, k.ranks)
    return _dense_launch(k, call, 7, _i32(arena.rank), peer_bases_from_arena(arena, rows, k.ranks))


# ----------------------------------------------------------------------------------------------
# fused_moe/kernel_q4_nvfp4.cpp (NVFP4 routed layers)


def _moe_nvfp4_launch(k: KernelSpec, call: Call, first_result: int, rank: int, bases: Sequence[int]) -> Launch:
    c, owner = k.c, "NVFP4 fused MoE"
    if k.defined("GLM53_MOE_SEAM"):
        raise NotImplementedError(f"{k.name}: the MoE seam build is not part of the c1 port")
    inp, res = call.tensor, (lambda i: call.tensor(first_result + i))
    _check_bytes(inp(0), 2, c.kQ * c.kHidden * 2, owner, "x")
    _check_bytes(inp(1), 2, c.kHidden * 2, owner, "gamma")
    _check_bytes(inp(2), 2, c.kExperts * c.kHidden * 2, owner, "router_weight")
    _check_bytes(inp(3), 4, c.kExperts * 4, owner, "correction_bias")
    _check_bytes(inp(4), 1, c.kRoutedUpBytes, owner, "routed_up")
    _check_bytes(inp(5), 1, c.kRoutedDownBytes, owner, "routed_down")
    _check_bytes(inp(6), 1, c.kSharedUpBytes, owner, "shared_up")
    _check_bytes(inp(7), 1, c.kSharedDownBytes, owner, "shared_down")
    _check_bytes(inp(8), 4, c.kExpertScaleRows * c.kExperts * 4, owner, "expert_scales")
    _check_bytes(inp(9), 4, 4, owner, "full_epoch")
    _check_bytes(inp(10), 4, c.kFlagWords * 4, owner, "flags")
    _check_bytes(res(0), 4, c.kQ * c.kExperts * 4, owner, "router_logits")
    _check_bytes(res(1), 1, c.kPlanes * c.kQ * c.kPlaneBytes, owner, "activation")
    _check_bytes(res(2), 2, c.kQ * c.kShard * 2, owner, "shared_activation")
    _check_bytes(res(3), 4, c.kQ * c.kTopK * 4, owner, "route_ids")
    _check_bytes(res(4), 4, c.kQ * c.kTopK * 4, owner, "route_weights")
    _check_bytes(res(5), 2, c.kQ * c.kHidden * 2, owner, "local_o")
    _check_bytes(res(6), 2, c.kQ * c.kHidden * 2, owner, "final")
    _check(0 <= rank < k.ranks, f"peer rank must be in [0, {k.ranks})")
    # The kernel ABI keeps eight peer bases; a four-rank build reads the first four.
    padded = [bases[p] if p < k.ranks else 0 for p in range(8)]
    return k.launch(c.kGridCtas, [
        *(pointer(inp(i)) for i in range(9)), *(pointer(res(i)) for i in range(7)), pointer(inp(9)),
        pointer(inp(10)), i32(rank), *(u64(b) for b in padded)])


def _moe_nvfp4_local(k: KernelSpec, call: Call) -> Launch:
    rank = _i32(call.scalar(0, int))
    return _moe_nvfp4_launch(k, call, 11 + k.ranks, rank,
                             peer_bases_from_tensors(call, 11, k.c.kMailboxBytes, k.ranks))


def _moe_nvfp4(k: KernelSpec, call: Call) -> Launch:
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    rows = arena_slice_offset(arena, name, k.c.kMailboxBytes, k.ranks)
    return _moe_nvfp4_launch(k, call, 11, _i32(arena.rank), peer_bases_from_arena(arena, rows, k.ranks))


# ----------------------------------------------------------------------------------------------
# fused_moe/kernel_bf16_tp4.cpp (TP4) and kernel.cpp + kernel_bf16_dense.cpp (TP8): the BF16 draft MoE

_EXPERT_MAPS_BYTES = 256


def _moe_bf16_checks(k: KernelSpec, inp: Callable[[int], Any], res: Callable[[int], Any], owner: str) -> None:
    c = k.c
    _check_bytes(inp(0), 2, c.kHidden * 2, owner, "x")
    _check_bytes(inp(1), 2, c.kHidden * 2, owner, "gamma")
    _check_bytes(inp(2), 2, c.kExperts * c.kHidden * 2, owner, "router_weight")
    _check_bytes(inp(3), 4, c.kExperts * 4, owner, "correction_bias")
    _check_bytes(inp(4), 1, c.kRoutedUpBytes, owner, "routed_up")
    _check_bytes(inp(5), 1, c.kRoutedDownBytes, owner, "routed_down")
    _check_bytes(inp(6), 1, c.kSharedUpBytes, owner, "shared_up")
    _check_bytes(inp(7), 1, c.kSharedDownBytes, owner, "shared_down")
    _check_bytes(inp(8), 4, 4, owner, "full_epoch")
    _check_bytes(inp(9), 4, c.kFlagWords * 4, owner, "flags")


def _moe_bf16_result_checks(k: KernelSpec, res: Callable[[int], Any], owner: str) -> None:
    c = k.c
    _check_bytes(res(0), 4, c.kExperts * 4, owner, "router_logits")
    _check_bytes(res(1), 2, c.kPlanes * c.kShard * 2, owner, "activation")
    _check_bytes(res(2), 4, c.kTopK * 4, owner, "route_ids")
    _check_bytes(res(3), 4, c.kTopK * 4, owner, "route_weights")
    _check_bytes(res(4), 2, c.kHidden * 2, owner, "local_o")
    _check_bytes(res(5), 2, c.kHidden * 2, owner, "final")


def _check_expert_maps(maps: Any, owner: str) -> None:
    _check_bytes(maps, 1, _EXPERT_MAPS_BYTES, owner, "expert_maps")
    _check(_ptr(maps) % 64 == 0, "fused MoE expert_maps must be 64-byte aligned (TMA descriptors)")


def _moe_bf16_parameters(inp: Callable[[int], Any], res: Callable[[int], Any], rank: int,
                         bases: Sequence[int]) -> list[Parameter]:
    return [*(pointer(inp(i)) for i in range(8)), *(pointer(res(i)) for i in range(6)), pointer(inp(8)),
            pointer(inp(9)), i32(rank), *(u64(b) for b in bases)]


def _moe_bf16_tp4_launch(k: KernelSpec, call: Call, first_result: int, rank: int, bases: Sequence[int]) -> Launch:
    if k.ranks != 4:
        raise PrepareError("the TP4 layer-78 MoE needs the four-rank peer bases")
    owner = "fused MoE"
    inp, res = call.tensor, (lambda i: call.tensor(first_result + i))
    _moe_bf16_checks(k, inp, res, owner)
    _check_expert_maps(inp(10), owner)
    _moe_bf16_result_checks(k, res, owner)
    _check(0 <= rank < k.ranks, f"peer rank must be in [0, {k.ranks})")
    return k.launch(k.c.kGridCtas, _moe_bf16_parameters(inp, res, rank, bases) + [pointer(inp(10))])


def _moe_bf16_tp4_local(k: KernelSpec, call: Call) -> Launch:
    rank = _i32(call.scalar(0, int))
    return _moe_bf16_tp4_launch(k, call, 15, rank, peer_bases_from_tensors(call, 11, k.c.kMailboxBytes, k.ranks))


def _moe_bf16_tp4(k: KernelSpec, call: Call) -> Launch:
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    rows = arena_slice_offset(arena, name, k.c.kMailboxBytes, k.ranks)
    return _moe_bf16_tp4_launch(k, call, 11, _i32(arena.rank), peer_bases_from_arena(arena, rows, k.ranks))


def _moe_bf16_dense_launch(k: KernelSpec, call: Call, first_result: int, rank: int, bases: Sequence[int]) -> Launch:
    if k.ranks != 8:
        raise NotImplementedError(f"{k.name}: the dense BF16 draft MoE is a TP8 build")
    owner = "fused MoE"
    inp, res = call.tensor, (lambda i: call.tensor(first_result + i))
    _moe_bf16_checks(k, inp, res, owner)
    _moe_bf16_result_checks(k, res, owner)
    _check(0 <= rank < k.ranks, "peer rank must be in [0, 8)")
    launch = k.launch(k.c.kGridCtas, _moe_bf16_parameters(inp, res, rank, bases))
    maps = call.tensor(10)
    _check_expert_maps(maps, owner)
    return launch.append(pointer(maps))


def _moe_bf16_dense_local(k: KernelSpec, call: Call) -> Launch:
    rank = _i32(call.scalar(0, int))
    return _moe_bf16_dense_launch(k, call, 19, rank, peer_bases_from_tensors(call, 11, k.c.kMailboxBytes, k.ranks))


def _moe_bf16_dense(k: KernelSpec, call: Call) -> Launch:
    arena, name = call.scalar(0, PeerArena), call.scalar(1, str)
    rows = arena_slice_offset(arena, name, k.c.kMailboxBytes, k.ranks)
    return _moe_bf16_dense_launch(k, call, 11, _i32(arena.rank), peer_bases_from_arena(arena, rows, k.ranks))


# ----------------------------------------------------------------------------------------------
# mla_selector/kernel.cpp (+ kernel_sharded.cpp, kernel_shared.cpp)

_SEL_Q_LORA, _SEL_INDEX_DIM, _SEL_INDEX_HEADS, _SEL_TOP_K, _SEL_GRID = 2048, 128, 32, 2048, 148
_SEL_LOCAL_MAILBOXES = 14


def _selector_launch(k: KernelSpec, call: Call, first_result: int, peer_bases: Sequence[int],
                     selection_bases: Sequence[int]) -> Launch:
    c, owner = k.c, "MLA selector"
    paged = k.defined("GLM53_PAGED_CACHE")
    hidden, cache = call.tensor(0), call.tensor(10)
    _check_shape(hidden, (c.kQTokens, _HIDDEN), owner, "hidden")
    _check_shape(call.tensor(1), (_HIDDEN,), owner, "gamma_x")
    _check_shape(call.tensor(2), c.kQakiShape, owner, "qaki_weight")
    _check_shape(call.tensor(3), c.kWisShape, owner, "wis_weight")
    _check_shape(call.tensor(4), (_SEL_INDEX_DIM,), owner, "key_gamma")
    _check_shape(call.tensor(5), (_SEL_INDEX_DIM,), owner, "key_bias")
    _check_shape(call.tensor(6), (_SEL_Q_LORA,), owner, "gamma_q")
    _check_shape(call.tensor(7), c.kWqbShape, owner, "wqb_weight")
    _check_shape(call.tensor(8), (c.kQTokens, 64), owner, "freq")
    _check_shape(call.tensor(9), (1,), owner, "position")
    if paged:
        block_table = call.tensor(first_result - 1)
        _check(_ndim(block_table) == 1 and _bits(block_table) == 32 and _size(block_table, 0) > 0,
               "the paged MLA selector's block table must be int32[blocks]")
        _check(bool(c.kFp8IndexKeys) and _ndim(cache) == 2 and _bits(cache) == 8
               and _size(cache, 0) * _size(cache, 1) >= c.kPagedIndexScaleOffset + c.kPagedBlockSize * 4
               and _ptr(cache) % 16 == 0,
               "paged MLA selector index_key_cache must be a 16-byte aligned 2-D uint8 view of the pool")
        capacity = _size(block_table, 0) * c.kPagedBlockSize
    else:
        _check(_ndim(cache) == 2 and _size(cache, 1) == _SEL_INDEX_DIM and _size(cache, 0) > 0
               and (not c.kFp8IndexKeys or _size(cache, 0) % 33 == 0),
               "MLA selector index-key cache must be [capacity, 128] (FP8: [capacity * 33 / 32, 128])")
        capacity = _size(cache, 0) // 33 * 32 if c.kFp8IndexKeys else _size(cache, 0)
    _check(capacity % 128 == 0, "MLA selector index-key capacity must be a multiple of 128")
    _check_shape(call.tensor(11), (1,), owner, "full_epoch")
    _check_shape(call.tensor(12), (c.kFlagWords,), owner, "flags")
    _check_shape(call.tensor(13), (c.kSelectStateWords,), owner, "select_state")
    _check(capacity <= c.kMaxContext, f"MLA selector index-key cache capacity exceeds {c.kMaxContext}")
    res = lambda i: call.tensor(first_result + i)  # noqa: E731
    _check_shape(res(0), (c.kQTokens, _SEL_Q_LORA), owner, "qa")
    _check_shape(res(1), (c.kQTokens, _SEL_INDEX_DIM), owner, "raw_key")
    _check_shape(res(2), (c.kQTokens, _SEL_INDEX_HEADS), owner, "head_weights")
    _check_shape(res(3), (c.kQTokens, _SEL_INDEX_HEADS * _SEL_INDEX_DIM), owner, "raw_query")
    _check_shape(res(4), (c.kQTokens, _SEL_INDEX_HEADS, _SEL_INDEX_DIM), owner, "index_query")
    _check_shape(res(5), (c.kQTokens, capacity), owner, "scores")
    _check_shape(res(6), (c.kQTokens, _SEL_TOP_K), owner, "selected_ids")
    _check_shape(res(7), (c.kQTokens, _HIDDEN), owner, "final")
    parameters = [*(pointer(call.tensor(i)) for i in range(10)), pointer(cache),
                  *(pointer(res(i)) for i in range(8)), pointer(call.tensor(11)), pointer(call.tensor(12)),
                  pointer(call.tensor(13)), i32(capacity)]
    parameters += [u64(peer_bases[r]) for r in range(k.ranks)]
    parameters += [u64(selection_bases[r]) for r in range(1, k.ranks)]
    if paged:
        parameters.append(pointer(block_table))
    return k.launch(_SEL_GRID, parameters)


def _selector_local_slots(k: KernelSpec) -> tuple[int, int, int]:
    selections = _SEL_LOCAL_MAILBOXES + k.ranks
    return _SEL_LOCAL_MAILBOXES, selections, selections + k.ranks


def _selector_local(k: KernelSpec, call: Call) -> Launch:
    mailboxes, selections, tail = _selector_local_slots(k)
    paged_inputs = 1 if k.defined("GLM53_PAGED_CACHE") else 0
    return _selector_launch(k, call, tail + paged_inputs,
                            peer_bases_from_tensors(call, mailboxes, k.c.kMailboxBytes, k.ranks),
                            peer_bases_from_tensors(call, selections, k.c.kSelectionBytes, k.ranks))


def _selector(k: KernelSpec, call: Call) -> Launch:
    arena = call.scalar(0, PeerArena)
    output_slice, selection_slice = call.scalar(1, str), call.scalar(2, str)
    _check(arena is not None and arena.rank == 0, "the MLA selector role runs on physical rank 0")
    output = arena_slice_offset(arena, output_slice, k.c.kMailboxBytes, k.ranks)
    selection = arena_slice_offset(arena, selection_slice, k.c.kSelectionBytes, k.ranks)
    paged_inputs = 1 if k.defined("GLM53_PAGED_CACHE") else 0
    return _selector_launch(k, call, 14 + paged_inputs, peer_bases_from_arena(arena, output, k.ranks),
                            peer_bases_from_arena(arena, selection, k.ranks))


def _append_extra_pointers(k: KernelSpec, launch: Launch, call: Call, first_slot: int) -> Launch:
    if k.c.kExtraPointers == 0:
        return launch
    return launch.append(*(pointer(call.tensor(first_slot + i)) for i in range(k.c.kExtraPointers)))


def _append_s1_front_bases(k: KernelSpec, launch: Launch, call: Call, first: int) -> Launch:
    if not k.c.kS1Front:
        return launch
    s1_arena, s1_slice = call.scalar(first, PeerArena), call.scalar(first + 1, str)
    offset = arena_slice_offset(s1_arena, s1_slice, k.c.kS1FrontSliceBytes, k.ranks)
    bases = peer_bases_from_arena(s1_arena, offset, k.ranks)
    return launch.append(*(u64(bases[r]) for r in range(k.c.kS1FrontRanks)))


def _selector_sharded_local(k: KernelSpec, call: Call) -> Launch:
    _check(not k.c.kS1Front, "S1-sel selector builds run only as peer-arena operators")
    mailboxes, selections, tail = _selector_local_slots(k)
    peers = peer_bases_from_tensors(call, mailboxes, k.c.kMailboxBytes, k.ranks)
    sels = peer_bases_from_tensors(call, selections, k.c.kShardSelectionBytes, k.ranks)
    for peer in range(1, k.ranks):
        _check(sels[peer] - peers[peer] == sels[0] - peers[0],
               "sharded selector: every rank's selection mailbox must lie at the same distance from its "
               "exchange mailbox")
    paged_inputs = 1 if k.defined("GLM53_PAGED_CACHE") else 0
    launch = _selector_launch(k, call, tail + k.c.kExtraPointers + paged_inputs, peers, sels)
    return _append_extra_pointers(k, launch, call, tail)


def _selector_sharded(k: KernelSpec, call: Call) -> Launch:
    arena = call.scalar(0, PeerArena)
    output_slice, selection_slice = call.scalar(1, str), call.scalar(2, str)
    _check(arena is not None and arena.rank == k.c.kShardRank,
           f"this sharded selector build runs on physical rank {k.c.kShardRank}")
    output = arena_slice_offset(arena, output_slice, k.c.kOutputSliceBytes, k.ranks)
    selection = arena_slice_offset(arena, selection_slice, k.c.kShardSelectionBytes, k.ranks)
    paged_inputs = 1 if k.defined("GLM53_PAGED_CACHE") else 0
    launch = _selector_launch(k, call, 14 + k.c.kExtraPointers + paged_inputs,
                              peer_bases_from_arena(arena, output, k.ranks),
                              peer_bases_from_arena(arena, selection, k.ranks))
    return _append_s1_front_bases(k, _append_extra_pointers(k, launch, call, 14), call, 3)


def _selector_shared_launch(k: KernelSpec, call: Call, final_slot: int, peer_bases: Sequence[int]) -> Launch:
    c, owner = k.c, "MLA selector"
    hidden, final_rows = call.tensor(0), call.tensor(final_slot)
    _check_shape(hidden, (c.kQTokens, _HIDDEN), owner, "hidden")
    _check_shape(call.tensor(1), (1,), owner, "position")
    _check_shape(call.tensor(2), (1,), owner, "full_epoch")
    _check_shape(call.tensor(3), (c.kFlagWords,), owner, "flags")
    _check_shape(final_rows, (c.kQTokens, _HIDDEN), owner, "final")
    null = null_pointer
    parameters = [
        pointer(hidden),                                    # X
        null(), null(), null(), null(), null(),             # GammaX .. KeyBias
        null(), null(), null(),                             # GammaQ, WqbWeight, Freq
        pointer(call.tensor(1)),                            # CurPos
        null(),                                             # IndexKeyCache
        null(), null(), null(), null(), null(),             # QA .. IndexQuery
        null(), null(),                                     # Scores, SelectedIds
        pointer(final_rows),                                # Final
        pointer(call.tensor(2)),                            # FullEpoch
        pointer(call.tensor(3)),                            # Flags
        null(),                                             # SelectState
        i32(0),                                             # score_stride
    ]
    parameters += [u64(peer_bases[r]) for r in range(k.ranks)]
    parameters += [u64(0) for _ in range(1, k.ranks)]
    return k.launch(_SEL_GRID, parameters)


def _selector_shared_local(k: KernelSpec, call: Call) -> Launch:
    return _selector_shared_launch(k, call, 4 + k.ranks,
                                   peer_bases_from_tensors(call, 4, k.c.kMailboxBytes, k.ranks))


def _selector_shared(k: KernelSpec, call: Call) -> Launch:
    arena, output_slice = call.scalar(0, PeerArena), call.scalar(1, str)
    _check(arena is not None and arena.rank == 0, "the MLA selector role runs on physical rank 0")
    output = arena_slice_offset(arena, output_slice, k.c.kMailboxBytes, k.ranks)
    return _selector_shared_launch(k, call, 4, peer_bases_from_arena(arena, output, k.ranks))


# ----------------------------------------------------------------------------------------------
# mla_worker/kernel.cpp (+ kernel_anchored.cpp, kernel_push.cpp, kernel_only_row.cpp,
# kernel_only_row_push.cpp)

_KV_LORA, _PE_DIM, _MAX_KEYS, _SPLITS, _WORKER_GRID, _Q_LORA = 512, 64, 2048, 32, 148, 2048


def _worker_layout(k: KernelSpec) -> SimpleNamespace:
    for switch in ("GLM53_WORKER_SEAM_XG", "GLM53_WORKER_LANES", "GLM53_WORKER_SELECTION_EPOCH",
                   "GLM53_WORKER_SERVED_SHARDS"):
        if k.defined(switch):
            raise NotImplementedError(f"{k.name}: {switch} builds are not part of the c1 port")
    paged = k.defined("GLM53_PAGED_CACHE")
    return SimpleNamespace(
        paged=paged, paged_inputs=1 if paged else 0, local_tail=17 + k.ranks,
        selection_bytes=2 * k.c.kSelectionRows * 1024 * 16)


def _role_table(k: KernelSpec, handoff: Any) -> bytes:
    """ReadRoleTable: the die placement's role table (the first kGridCtas words of ``handoff``)."""

    table = read_device_words(handoff, _WORKER_GRID)
    seen = [False] * _WORKER_GRID
    for (entry,) in struct.iter_unpack("<I", table):
        logical = entry & 0xFFFF
        _check(logical < _WORKER_GRID and not seen[logical] and (entry >> 16) <= 1,
               f"the handoff tensor holds no die placement role table (entry {entry})")
        seen[logical] = True
    return table


def _append_role_table(k: KernelSpec, launch: Launch, handoff: Any) -> Launch:
    if not k.c.kRoleParam:
        return launch
    return launch.append(by_value(_role_table(k, handoff), 4, "RoleTable"))


def _latent_gather_map(k: KernelSpec, cache: Any) -> bytes:
    element_bytes = 1 if k.c.kLatentFp8 else 2
    return encode_tensor_map_tiled(
        "UINT8" if k.c.kLatentFp8 else "BFLOAT16", _ptr(cache), (_KV_LORA, _size(cache, 0)),
        (_KV_LORA * element_bytes,), (128 // element_bytes, 1), (1, 1), swizzle="128B", l2_promotion="L2_256B")


def _paged_latent_gather_map(k: KernelSpec, kv_cache: Any, pe_cache: Any, block_table: Any) -> bytes:
    c = k.c
    latent_bits = 8 if c.kLatentFp8 else 16
    _check(_ndim(kv_cache) == 2 and _bits(kv_cache) == latent_bits,
           "paged MLA worker kv_cache must be a 2-D view of the pool in the latent dtype")
    pool_bytes = _size(kv_cache, 0) * _size(kv_cache, 1) * latent_bits // 8
    _check(_ptr(pe_cache) == _ptr(kv_cache),
           "paged MLA worker pe_cache must be the latent rows' pool (the same extern as kv_cache)")
    _check(_ptr(kv_cache) % 16 == 0, "the paged MLA pool must be 16-byte aligned")
    _check(_ndim(block_table) == 1 and _bits(block_table) == 32 and _size(block_table, 0) > 0,
           "the paged MLA worker's block table must be int32[blocks]")
    rows = _trunc_div(pool_bytes - c.kPagedLatentOffset - c.kPagedLatentWidth, c.kPagedLatentPitch) + 1
    _check(0 < rows < c.kPagedSentinelRow,
           f"the paged MLA pool holds {rows} virtual rows; the gather addresses fewer than {c.kPagedSentinelRow}")
    element_bytes = 1 if c.kLatentFp8 else 2
    return encode_tensor_map_tiled(
        "UINT8" if c.kLatentFp8 else "BFLOAT16", _ptr(kv_cache) + c.kPagedLatentOffset, (_KV_LORA, rows),
        (c.kPagedLatentPitch,), (128 // element_bytes, 1), (1, 1), swizzle="128B", l2_promotion="L2_256B")


def _worker_launch(k: KernelSpec, call: Call, kvb_slot: int, first_result: int, rank: int,
                   selection_mailbox: int, peer_bases: Sequence[int]) -> Launch:
    """MakeWorkerLaunch."""

    c, w, owner = k.c, _worker_layout(k), "MLA worker"
    hidden, kv_cache, pe_cache = call.tensor(0), call.tensor(9), call.tensor(10)
    kvb_weight, o_weight = call.tensor(kvb_slot), call.tensor(kvb_slot + 1)
    full_epoch, flags, handoff = call.tensor(kvb_slot + 2), call.tensor(kvb_slot + 3), call.tensor(kvb_slot + 4)
    _check_shape(hidden, (c.kQTokens, _HIDDEN), owner, "hidden")
    _check_shape(call.tensor(1), (_HIDDEN,), owner, "gamma_x")
    _check_shape(call.tensor(2), c.kInputShape, owner, "input_weight")
    _check_shape(call.tensor(3), (_Q_LORA,), owner, "gamma_q")
    _check_shape(call.tensor(4), c.kQueryShape, owner, "query_weight")
    _check_shape(call.tensor(5), c.kAbsorbShape, owner, "absorb_weight")
    _check_shape(call.tensor(6), (_KV_LORA,), owner, "gamma_kv")
    _check_shape(call.tensor(7), (c.kQTokens, _PE_DIM), owner, "freq")
    _check_shape(call.tensor(8), (1,), owner, "position")
    block_table = None
    if w.paged:
        block_table = call.tensor(first_result - 1)
        latent_map = _paged_latent_gather_map(k, kv_cache, pe_cache, block_table)
    else:
        _check(_ndim(kv_cache) == 2 and _size(kv_cache, 1) == _KV_LORA and _size(kv_cache, 0) > 0,
               "MLA worker latent cache must be [capacity, 512]")
        _check(_size(kv_cache, 0) <= c.kMaxCacheRows, f"MLA worker cache capacity exceeds {c.kMaxCacheRows} rows")
        _check_shape(pe_cache, (_size(kv_cache, 0), _PE_DIM), owner, "pe_cache")
        latent_bits = 8 if c.kLatentFp8 else 16
        _check(_bits(kv_cache) == latent_bits,
               f"MLA worker latent cache must have {latent_bits}-bit elements for this build")
        latent_map = _latent_gather_map(k, kv_cache)
    _check_shape(kvb_weight, c.kKvbShape, owner, "kvb_weight")
    _check_shape(o_weight, c.kOShape, owner, "o_weight")
    _check_shape(full_epoch, (1,), owner, "full_epoch")
    _check_shape(flags, (c.kFlagWords,), owner, "flags")
    _check_shape(handoff, (c.kHandoffWords,), owner, "handoff")
    res = lambda i: call.tensor(first_result + i)  # noqa: E731
    _check_shape(res(0), (c.kQTokens, _SPLITS, c.kHeads, _KV_LORA), owner, "partial_o")
    _check_shape(res(1), (c.kQTokens, _SPLITS, c.kLseStride), owner, "partial_lse")
    _check_shape(res(2), (c.kQTokens, _HIDDEN), owner, "final")
    low = 0 if (c.kHeads == 8 or k.ranks == 4) else 1
    _check(low <= rank < k.ranks,
           f"the MLA worker role runs on physical ranks 1-{k.ranks - 1} (every rank for eight heads or at four ranks)")
    parameters = [
        pointer(hidden), *(pointer(call.tensor(i)) for i in range(1, 9)),
        by_value(latent_map, 128, "CUtensorMap"),
        pointer(kv_cache), pointer(pe_cache), raw_pointer(selection_mailbox), pointer(handoff),
        pointer(res(0)), pointer(res(1)), pointer(kvb_weight), pointer(o_weight), pointer(hidden),
        pointer(res(2)), pointer(full_epoch), pointer(flags), i32(rank),
        u64(peer_bases[0]), u64(peer_bases[1]), u64(peer_bases[2]), u64(peer_bases[3]),
    ]
    # AppendUpperPeerBases: ranks 4 .. kRanks - 1 at TP8, then a paged build's block table.
    parameters += [u64(peer_bases[r]) for r in range(4, k.ranks)]
    if w.paged:
        parameters.append(pointer(block_table))
    return k.launch(_WORKER_GRID, parameters)


def _check_selection_mailbox(k: KernelSpec, selection: Any) -> None:
    if k.c.kLocalIds:
        _check_shape(selection, (k.c.kQTokens, _MAX_KEYS), "MLA worker", "selected_ids")
    else:
        _check_shape(selection, (2, k.c.kSelectionRows, _MAX_KEYS // 2, 4), "MLA worker", "selection_mailbox")


def _worker_local(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    selection = call.tensor(11)
    _check_selection_mailbox(k, selection)
    _check(not k.c.kS1Input, "S1 builds run only as peer-arena operators")
    rank = _i32(call.scalar(0, int))
    first_result = w.local_tail + w.paged_inputs
    launch = _worker_launch(k, call, 12, first_result, rank, _ptr(selection),
                            peer_bases_from_tensors(call, 17, k.c.kMailboxBytes, k.ranks))
    return _append_role_table(k, launch, call.tensor(12 + 4))


def _append_s1_bases(k: KernelSpec, launch: Launch, call: Call, first: int) -> Launch:
    if not k.c.kS1Input:
        return launch
    s1_arena, s1_slice = call.scalar(first, PeerArena), call.scalar(first + 1, str)
    offset = arena_slice_offset(s1_arena, s1_slice, k.c.kS1SliceBytes, k.ranks)
    return launch.append(*(u64(b) for b in peer_bases_from_arena(s1_arena, offset, k.ranks)))


def _worker_arena(k: KernelSpec, call: Call, selection_required: bool = True) -> tuple[PeerArena, int, int]:
    w = _worker_layout(k)
    arena, output_slice = call.scalar(0, PeerArena), call.scalar(1, str)
    if selection_required:
        selection_slice = call.scalar(2, str)
    output = arena_slice_offset(arena, output_slice, k.c.kMailboxBytes, k.ranks)
    selection = arena_slice_offset(arena, selection_slice, w.selection_bytes, k.ranks) if selection_required else 0
    return arena, output, selection


def _worker(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    arena, output, selection = _worker_arena(k, call)
    first_result = 16 + w.paged_inputs
    launch = _worker_launch(k, call, 11, first_result, _i32(arena.rank), arena.local_address + selection,
                            peer_bases_from_arena(arena, output, k.ranks))
    return _append_s1_bases(k, _append_role_table(k, launch, call.tensor(11 + 4)), call, 3)


def _worker_ids(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    arena, output_slice = call.scalar(0, PeerArena), call.scalar(1, str)
    output = arena_slice_offset(arena, output_slice, k.c.kMailboxBytes, k.ranks)
    selected_index = 16
    selected = call.tensor(selected_index)
    _check(bool(k.c.kLocalIds), "only local-ID builds take selected_ids")
    _check_shape(selected, (k.c.kQTokens, _MAX_KEYS), "MLA worker", "selected_ids")
    first_result = selected_index + 1 + w.paged_inputs
    launch = _worker_launch(k, call, 11, first_result, _i32(arena.rank), _ptr(selected),
                            peer_bases_from_arena(arena, output, k.ranks))
    return _append_s1_bases(k, _append_role_table(k, launch, call.tensor(11 + 4)), call, 2)


def _append_anchor(launch: Launch, call: Call, row_slot: int) -> Launch:
    row, context = call.tensor(row_slot), call.tensor(row_slot + 1)
    _check_shape(row, (1,), "MLA worker", "select_row")
    _check_shape(context, (1,), "MLA worker", "select_context")
    return launch.append(pointer(row), pointer(context))


def _worker_anchored_local(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    selection = call.tensor(11)
    _check_shape(selection, (2, k.c.kSelectionRows, _MAX_KEYS // 2, 4), "MLA worker", "selection_mailbox")
    rank = _i32(call.scalar(0, int))
    launch = _worker_launch(k, call, 12, w.local_tail + 2 + w.paged_inputs, rank, _ptr(selection),
                            peer_bases_from_tensors(call, 17, k.c.kMailboxBytes, k.ranks))
    return _append_anchor(launch, call, w.local_tail)


def _worker_anchored(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    arena, output, selection = _worker_arena(k, call)
    launch = _worker_launch(k, call, 11, 18 + w.paged_inputs, _i32(arena.rank), arena.local_address + selection,
                            peer_bases_from_arena(arena, output, k.ranks))
    return _append_anchor(launch, call, 16)


def _append_only_row(launch: Launch, call: Call, slot: int) -> Launch:
    row = call.tensor(slot)
    _check_shape(row, (1,), "MLA worker", "only_row")
    return launch.append(pointer(row))


def _worker_only_row_local(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    selection = call.tensor(11)
    _check_shape(selection, (2, k.c.kSelectionRows, _MAX_KEYS // 2, 4), "MLA worker", "selection_mailbox")
    rank = _i32(call.scalar(0, int))
    launch = _worker_launch(k, call, 12, w.local_tail + 1 + w.paged_inputs, rank, _ptr(selection),
                            peer_bases_from_tensors(call, 17, k.c.kMailboxBytes, k.ranks))
    return _append_only_row(launch, call, w.local_tail)


def _worker_only_row(k: KernelSpec, call: Call) -> Launch:
    w = _worker_layout(k)
    arena, output, selection = _worker_arena(k, call)
    launch = _worker_launch(k, call, 11, 17 + w.paged_inputs, _i32(arena.rank), arena.local_address + selection,
                            peer_bases_from_arena(arena, output, k.ranks))
    return _append_only_row(launch, call, 16)


def _check_staging_slice(k: KernelSpec, call: Call) -> None:
    arena, output_slice = call.scalar(0, PeerArena), call.scalar(1, str)
    arena_slice_offset(arena, output_slice, k.c.kMailboxBytes + k.c.kLatentStageBytes, k.ranks)


def _worker_push(k: KernelSpec, call: Call) -> Launch:
    _check_staging_slice(k, call)
    return _worker(k, call)


def _worker_only_row_push(k: KernelSpec, call: Call) -> Launch:
    _check_staging_slice(k, call)
    return _worker_only_row(k, call)


# ----------------------------------------------------------------------------------------------
# Dispatch: (family, prepare-function name) -> preparer

PREPARERS: dict[tuple[str, str], Callable[[KernelSpec, Call], Launch]] = {
    ("prologue", "prepare_glm53_c1_prologue"): _prologue,
    ("mtp_preprocess", "prepare_glm53_c1_mtp_preprocess_local"): _mtp_preprocess_local,
    ("mtp_preprocess", "prepare_glm53_c1_mtp_preprocess"): _mtp_preprocess,
    ("lm_head", "prepare_glm53_c1_lm_head_top1_local"): lambda k, call: _top1_local(k, call, 4),
    ("lm_head", "prepare_glm53_c1_lm_head_top1"): lambda k, call: _top1_model(k, call, 4),
    ("lm_head", "prepare_glm53_c1_lm_head_top1_tail_local"):
        lambda k, call: _top1_local(k, call, 5, _TAIL_TOKENS),
    ("lm_head", "prepare_glm53_c1_lm_head_top1_tail"): lambda k, call: _top1_model(k, call, 5, _TAIL_TOKENS),
    ("lm_head", "prepare_glm53_c1_lm_head_top1_htds_local"): _top1_htds_local,
    ("lm_head", "prepare_glm53_c1_lm_head_top1_htds"): _top1_htds,
    ("dense_ffn", "prepare_glm53_c1_dense_ffn_q4_local"): _dense_local,
    ("dense_ffn", "prepare_glm53_c1_dense_ffn_q4"): _dense,
    ("fused_moe", "prepare_glm53_c1_fused_moe_q4_nvfp4_local"): _moe_nvfp4_local,
    ("fused_moe", "prepare_glm53_c1_fused_moe_q4_nvfp4"): _moe_nvfp4,
    ("fused_moe", "prepare_glm53_c1_fused_moe_bf16_tp4_local"): _moe_bf16_tp4_local,
    ("fused_moe", "prepare_glm53_c1_fused_moe_bf16_tp4"): _moe_bf16_tp4,
    ("fused_moe", "prepare_glm53_c1_fused_moe_bf16_dense_local"): _moe_bf16_dense_local,
    ("fused_moe", "prepare_glm53_c1_fused_moe_bf16_dense"): _moe_bf16_dense,
    ("mla_selector", "prepare_glm53_c1_mla_selector_local"): _selector_local,
    ("mla_selector", "prepare_glm53_c1_mla_selector"): _selector,
    ("mla_selector", "prepare_glm53_c1_mla_selector_sharded_local"): _selector_sharded_local,
    ("mla_selector", "prepare_glm53_c1_mla_selector_sharded"): _selector_sharded,
    ("mla_selector", "prepare_glm53_c1_mla_selector_shared_local"): _selector_shared_local,
    ("mla_selector", "prepare_glm53_c1_mla_selector_shared"): _selector_shared,
    ("mla_worker", "prepare_glm53_c1_mla_worker_local"): _worker_local,
    ("mla_worker", "prepare_glm53_c1_mla_worker"): _worker,
    ("mla_worker", "prepare_glm53_c1_mla_worker_ids"): _worker_ids,
    ("mla_worker", "prepare_glm53_c1_mla_worker_push"): _worker_push,
    ("mla_worker", "prepare_glm53_c1_mla_worker_anchored_local"): _worker_anchored_local,
    ("mla_worker", "prepare_glm53_c1_mla_worker_anchored"): _worker_anchored,
    ("mla_worker", "prepare_glm53_c1_mla_worker_only_row_local"): _worker_only_row_local,
    ("mla_worker", "prepare_glm53_c1_mla_worker_only_row"): _worker_only_row,
    ("mla_worker", "prepare_glm53_c1_mla_worker_only_row_push"): _worker_only_row_push,
}


def preparer(family: str, prepare_function: str) -> Callable[[KernelSpec, Call], Launch]:
    try:
        return PREPARERS[(family, prepare_function)]
    except KeyError:
        raise NotImplementedError(f"no Python preparer for {family}/{prepare_function}") from None
