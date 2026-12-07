# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the GLM-5.3 c1 kernels and turn prepared launches into CUDA graph nodes or eager launches.

``load_kernel(topology, name)`` compiles (or takes from the cache) one record's cubin with NVRTC
(:mod:`.jit`, digest-checked against the record), loads it with ``cudaLibraryLoadData``, resolves its
``cudaKernel_t`` with ``cudaLibraryGetKernel`` and sets the dynamic shared-memory attribute for the
device. A :class:`C1Kernel` then

- prepares a launch for one of its entries (:meth:`C1Kernel.prepare`, the Python preparers);
- builds the kernel-node parameters of an explicitly built CUDA graph (:meth:`C1Kernel.node_params`:
  the kernel node's ``cudaGraphNodeParams``; the
  caller adds the node, its attributes and typed edges);
- or launches eagerly (:meth:`C1Kernel.launch_eager`: ``cudaLaunchKernelExC`` with the launch's
  cluster dimensions if any, no programmatic attribute).
"""

from __future__ import annotations

import ctypes
import functools
import json
from pathlib import Path
from typing import Any

from . import jit
from .prepare import Call, KernelSpec, Launch, preparer

PACKAGE = Path(__file__).resolve().parent
TOPOLOGIES = {"tp4": 4, "tp8x2": 8}
#: Dynamic shared memory above this needs cudaFuncAttributeMaxDynamicSharedMemorySize.
DEFAULT_DYNAMIC_SHARED_LIMIT = 48 * 1024
_FUNCTION_ATTRIBUTES = {
    "max_dynamic_shared_size_bytes": "cudaFuncAttributeMaxDynamicSharedMemorySize",
    "non_portable_cluster_size_allowed": "cudaFuncAttributeNonPortableClusterSizeAllowed",
}


@functools.cache
def kernel_table(topology: str) -> dict:
    """The launch facts of one topology (``kernels_<topology>.json``)."""

    if topology not in TOPOLOGIES:
        raise ValueError(f"GLM-5.3 c1 kernels exist for {sorted(TOPOLOGIES)}, not {topology!r}")
    return json.loads((PACKAGE / f"kernels_{topology}.json").read_text())


def topology_of(tensor_parallel_size: int) -> str:
    return {4: "tp4", 8: "tp8x2"}[tensor_parallel_size]


def resolve(topology: str, name: str) -> dict:
    """A record by its key (24 hex digits), key prefix (8+), or build name."""

    kernels = kernel_table(topology)["kernels"]
    if name in kernels:
        return kernels[name]
    matches = [e for k, e in kernels.items() if (len(name) >= 8 and k.startswith(name)) or e["name"] == name]
    if len(matches) != 1:
        raise LookupError(f"{topology}: {len(matches)} GLM-5.3 c1 kernels match {name!r}")
    return matches[0]


def _cuda() -> Any:
    from cuda.bindings import runtime

    return runtime


def _check_cuda(operation: str, response: tuple) -> Any:
    error, *values = response
    if int(error) != 0:
        cuda = _cuda()
        _, name = cuda.cudaGetErrorName(error)
        raise RuntimeError(f"{operation} failed: {name.decode() if isinstance(name, bytes) else name}")
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _dim3(dimensions: tuple[int, int, int]) -> Any:
    value = _cuda().dim3()
    value.x, value.y, value.z = dimensions
    return value


def compile_cubin(topology: str, entry: dict, cache_dir: str | Path | None = None) -> bytes:
    """The record's cubin, digest-checked (see :func:`jit.cached_cubin`)."""

    return jit.cached_cubin(entry, PACKAGE / entry["source"], topology, cache_dir)


class C1Kernel:
    """One loaded GLM-5.3 c1 kernel on one device, with its entries' preparers."""

    def __init__(self, topology: str, entry: dict, cubin: bytes, device: int) -> None:
        if not entry["served"] or "host_constants" not in entry:
            raise LookupError(f"{entry['name']} ({entry['key']}) is not served by the c1 decode")
        cuda = _cuda()
        self.topology = topology
        self.entry = entry
        self.key = entry["key"]
        self.name = entry["name"]
        self.device = device
        self.spec = KernelSpec(entry, TOPOLOGIES[topology])
        self.entries = {name: prepare for name, prepare in entry["entries"]}
        self._cubin = cubin
        self.library = _check_cuda(
            "cudaLibraryLoadData", cuda.cudaLibraryLoadData(cubin, None, None, 0, None, None, 0))
        self.kernel = _check_cuda(
            "cudaLibraryGetKernel", cuda.cudaLibraryGetKernel(self.library, entry["kernel_symbol"].encode()))
        attributes: dict[str, int] = {}
        if int(entry["shared_memory_bytes"]) > DEFAULT_DYNAMIC_SHARED_LIMIT:
            attributes["cudaFuncAttributeMaxDynamicSharedMemorySize"] = int(entry["shared_memory_bytes"])
        for kind, value in entry["function_attributes"]:
            attributes[_FUNCTION_ATTRIBUTES[kind]] = int(value)
        for name, value in attributes.items():
            _check_cuda("cudaKernelSetAttributeForDevice", cuda.cudaKernelSetAttributeForDevice(
                self.kernel, getattr(cuda.cudaFuncAttribute, name), value, device))

    def prepare(self, entry_name: str, call: Call) -> Launch:
        """The launch of entry ``entry_name`` (``glm53_c1.<op>``) for ``call``."""

        try:
            prepare_function = self.entries[entry_name]
        except KeyError:
            raise LookupError(f"{self.name} exports {sorted(self.entries)}, not {entry_name!r}") from None
        return preparer(self.entry["family"], prepare_function)(self.spec, call)

    def node_params(self, launch: Launch) -> tuple[Any, Any]:
        """``cudaGraphNodeParams`` of a kernel node for ``launch``, and the object keeping its storage alive."""

        cuda = _cuda()
        params = cuda.cudaGraphNodeParams()
        params.type = cuda.cudaGraphNodeType.cudaGraphNodeTypeKernel
        node = params.kernel
        # cuda-bindings built against the CUDA 13.0 headers spell the cudaKernel_t arm ``func``; newer
        # ones expose ``kern`` and ``functionType`` (both are accepted).
        if hasattr(node, "kern") and hasattr(cuda, "cudaKernelFunctionType"):
            node.kern = self.kernel
            node.functionType = cuda.cudaKernelFunctionType.cudaKernelFunctionTypeKernel
        else:
            node.func = int(self.kernel)
        node.gridDim = _dim3(launch.grid)
        node.blockDim = _dim3(launch.block)
        node.sharedMemBytes = launch.shared_memory_bytes
        block = launch.parameter_block()
        if launch.parameters:
            node.kernelParams = block.pointer_array
        return params, block

    def launch_eager(self, launch: Launch, stream: int = 0) -> None:
        """Enqueue ``launch`` on ``stream`` (tests and warm-up; the served cycle replays a graph).

        ``cuLaunchKernelEx`` with the ``cudaKernel_t`` handle (a ``CUkernel``) and only a cluster attribute
        when the launch has one (``cudaLaunchKernelExC`` launches the same way).
        """

        from cuda.bindings import driver

        config = driver.CUlaunchConfig()
        config.gridDimX, config.gridDimY, config.gridDimZ = launch.grid
        config.blockDimX, config.blockDimY, config.blockDimZ = launch.block
        config.sharedMemBytes = launch.shared_memory_bytes
        config.hStream = driver.CUstream(stream)
        attributes = []
        if launch.cluster_dimensions is not None:
            attribute = driver.CUlaunchAttribute()
            attribute.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            cluster = attribute.value.clusterDim
            cluster.x, cluster.y, cluster.z = launch.cluster_dimensions
            attributes.append(attribute)
        config.attrs = attributes
        config.numAttrs = len(attributes)
        block = launch.parameter_block()
        arguments = ctypes.addressof(block.pointer_array) if launch.parameters else 0
        error, = driver.cuLaunchKernelEx(config, driver.CUfunction(int(self.kernel)), arguments, 0)
        if int(error) != 0:
            raise RuntimeError(f"cuLaunchKernelEx({self.name}) failed: {driver.cuGetErrorName(error)[1]}")

    def close(self) -> None:
        if getattr(self, "library", None) is not None:
            _check_cuda("cudaLibraryUnload", _cuda().cudaLibraryUnload(self.library))
            self.library = None


def load_kernel(topology: str, name: str, *, device: int | None = None,
                cache_dir: str | Path | None = None) -> C1Kernel:
    """Compile (or take from the cache) and load one GLM-5.3 c1 kernel."""

    entry = resolve(topology, name)
    if device is None:
        device = _check_cuda("cudaGetDevice", _cuda().cudaGetDevice())
    return C1Kernel(topology, entry, compile_cubin(topology, entry, cache_dir), int(device))


def warm_cache(topology: str, keys: list[str] | None = None, cache_dir: str | Path | None = None,
               rank: int = 0) -> int:
    """Compile every (or the named) served kernel of ``topology`` into the cache; return the count.

    Ranks start at different kernels so the ranks of one node compile in parallel (one lock per kernel).
    """

    kernels = [e for e in kernel_table(topology)["kernels"].values() if e["served"]]
    if keys is not None:
        wanted = set(keys)
        kernels = [e for e in kernels if e["key"] in wanted]
    kernels.sort(key=lambda e: e["key"])
    if kernels:
        shift = rank % len(kernels)
        kernels = kernels[shift:] + kernels[:shift]
    for entry in kernels:
        compile_cubin(topology, entry, cache_dir)
    return len(kernels)
