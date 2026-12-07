# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch a prepared c1 kernel on vLLM's stream, optionally with programmatic dependent launch (PDL).

Same as ``ops.glm53_c1.launch.C1Kernel.launch_eager`` (``cuLaunchKernelEx`` with the ``CUkernel`` handle and the
cluster attribute when the launch has one), plus ``CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`` when
``pdl``: under vLLM's stream capture that becomes a programmatic edge, so the kernel's prologue (weight prefetch)
overlaps the previous kernel's tail; the c1 kernels wait on the grid dependency before reading their inputs
(every served record has ``use_pdl``)."""

import ctypes
import os


def pdl_enabled() -> bool:
    return os.environ.get("VLLM_GLM53_C1V_PDL", "0") == "1"


def launch_on_stream(kernel, launch, stream: int, pdl: bool = False) -> None:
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
    if pdl:
        attribute = driver.CUlaunchAttribute()
        attribute.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attribute.value.programmaticStreamSerializationAllowed = 1
        attributes.append(attribute)
    config.attrs = attributes
    config.numAttrs = len(attributes)
    block = launch.parameter_block()
    arguments = ctypes.addressof(block.pointer_array) if launch.parameters else 0
    (error,) = driver.cuLaunchKernelEx(config, driver.CUfunction(int(kernel.kernel)), arguments, 0)
    if int(error) != 0:
        raise RuntimeError(f"cuLaunchKernelEx({kernel.name}) failed: {driver.cuGetErrorName(error)[1]}")
