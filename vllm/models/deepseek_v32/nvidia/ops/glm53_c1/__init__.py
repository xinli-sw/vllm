# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 NVFP4 c1 decode kernels for GB300 (sm_103a), runtime-compiled with NVRTC.

The kernels of the c1 decode cycle are generated CUDA C++ (``csrc/<topology>/``). They compile at
server start with NVRTC to the recorded cubins (SHA-256 checked), load with the CUDA runtime's library
API, and launch through Python ports of the kernels' host preparers. Nothing here builds a vLLM extension.

- :func:`load_kernel` / :class:`C1Kernel`: compile, load, prepare, graph-node parameters, eager launch.
- :mod:`.prepare`: the preparers and the call types (:class:`Call`, :class:`PeerArena`, :class:`TensorSpec`).
- :mod:`.jit`: NVRTC with the recorded options, the cubin cache and the digest check.
"""

from .launch import C1Kernel, kernel_table, load_kernel, resolve, topology_of, warm_cache
from .prepare import Call, DeviceBuffer, Launch, Parameter, PeerArena, PrepareError, TensorSpec

__all__ = [
    "C1Kernel",
    "Call",
    "DeviceBuffer",
    "Launch",
    "Parameter",
    "PeerArena",
    "PrepareError",
    "TensorSpec",
    "kernel_table",
    "load_kernel",
    "resolve",
    "topology_of",
    "warm_cache",
]
