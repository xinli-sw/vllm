# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Home-die probe for the TP8x2 shared-layer workers' die placement (``HomeProbe``;
``c1v/placement.py`` uses it in ``homes`` mode).

A GB300 GPU is two dies; every 4 KiB physical granule is homed on one die's L2, and a polled word is fastest when its
pollers sit on its home die. Physical addresses are invisible, so the probe times atomics: every SM's latencies to a
scratch buffer classify the SMs by die (correlation with SM 0's pattern), an idle one-CTA-per-SM launch records which
SM each ``blockIdx`` lands on, and ``atom.add 0`` from one SM of each die tells the home die of any address. The atomic
adds zero, so probed words keep their values. Launches go to PyTorch's current stream before any capture; the probe
never runs inside a graph. Device code compiled with NVRTC (``ops/glm53_c1/jit.py``), loaded with the driver API.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

import torch

# Dynamic shared memory that keeps one probe CTA per SM.
ONE_CTA_PER_SM_SMEM = 160 * 1024
# Words of the 1 MiB scratch buffer the SM classification times.
_SCRATCH_WORDS = 1 << 18

SOURCE = r"""
extern "C" __global__ void hbm_atomic_chase(const unsigned long long* addrs, int n,
                                            unsigned int target, unsigned int* lat,
                                            unsigned int* found) {
  __shared__ unsigned int sink[1];
  unsigned int sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x != 0 || sm != target) return;
  *found = 1;
  for (int i = 0; i < n; ++i) {
    unsigned int* p = reinterpret_cast<unsigned int*>(addrs[i]);
    const long long start = clock64();
    unsigned int v;
    asm volatile("atom.global.add.u32 %0, [%1], 0;" : "=r"(v) : "l"(p) : "memory");
    // Storing the result before reading the clock serializes the atomics.
    asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(
                     static_cast<unsigned int>(__cvta_generic_to_shared(sink))),
                 "r"(v)
                 : "memory");
    lat[i] = static_cast<unsigned int>(clock64() - start);
  }
}

extern "C" __global__ void hbm_record_sm(unsigned int* sm_out) {
  unsigned int sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) sm_out[blockIdx.x] = sm;
}
"""


def _driver_value(operation: str, response: tuple) -> object:
    from cuda.bindings import driver

    if response[0] != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"home probe: {operation} failed: {response[0]!r}")
    return response[1] if len(response) > 1 else None


class HomeProbe:
    """Times atomics from chosen SMs to find the home die of live device words."""

    def __init__(self, device: torch.device | str) -> None:
        from cuda.bindings import driver

        from ..ops.glm53_c1.jit import nvrtc_cubin

        self._device = torch.device(device)
        if self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        major, minor = torch.cuda.get_device_capability(self._device)
        cubin = nvrtc_cubin(SOURCE, "c1v_home_probe.cu", [f"--gpu-architecture=sm_{major}{minor}"])
        self._sms = torch.cuda.get_device_properties(self._device).multi_processor_count
        with torch.cuda.device(self._device):
            torch.zeros(1, device=self._device)  # makes PyTorch's primary context current
            self._module = _driver_value("cuModuleLoadData", driver.cuModuleLoadData(cubin))
            self._chase = _driver_value("cuModuleGetFunction",
                                        driver.cuModuleGetFunction(self._module, b"hbm_atomic_chase"))
            self._record = _driver_value("cuModuleGetFunction",
                                         driver.cuModuleGetFunction(self._module, b"hbm_record_sm"))
            for function in (self._chase, self._record):
                _driver_value("cuFuncSetAttribute", driver.cuFuncSetAttribute(
                    function, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    ONE_CTA_PER_SM_SMEM))
        self._sm_dies: list[int] | None = None

    def _launch(self, function, grid: int, arguments: Sequence) -> None:
        from cuda.bindings import driver

        pointers = (ctypes.c_void_p * len(arguments))(*(ctypes.addressof(a) for a in arguments))
        with torch.cuda.device(self._device):
            stream = torch.cuda.current_stream(self._device).cuda_stream
            _driver_value("cuLaunchKernel", driver.cuLaunchKernel(
                function, grid, 1, 1, 32, 1, 1, ONE_CTA_PER_SM_SMEM, driver.CUstream(stream),
                ctypes.addressof(pointers), 0))
            torch.cuda.synchronize(self._device)

    def _latencies(self, addresses: Sequence[int], sm: int) -> list[int]:
        """Each address's atomic latency (cycles) from SM ``sm``, median of 3 passes."""

        n = len(addresses)
        table = torch.tensor(list(addresses), dtype=torch.int64, device=self._device)
        lat = torch.zeros(n, dtype=torch.int32, device=self._device)
        found = torch.zeros(1, dtype=torch.int32, device=self._device)
        passes: list[list[int]] = []
        for _ in range(3):
            found.zero_()
            self._launch(self._chase, self._sms, (ctypes.c_void_p(table.data_ptr()), ctypes.c_int(n),
                                                  ctypes.c_uint(sm), ctypes.c_void_p(lat.data_ptr()),
                                                  ctypes.c_void_p(found.data_ptr())))
            if int(found.item()) != 1:
                raise RuntimeError(f"home probe: no CTA ran on SM {sm}")
            passes.append(lat.cpu().tolist())
        return [sorted(values)[1] for values in zip(*passes)]

    def sm_dies(self) -> list[int]:
        """The die (0: SM 0's die, or 1) of every SM."""

        if self._sm_dies is None:
            scratch = torch.zeros(_SCRATCH_WORDS, dtype=torch.int32, device=self._device)
            base = scratch.data_ptr()
            addresses = [base + 16384 * i + 4096 * (i % 3) for i in range(64)]

            def centered(values: list[int]) -> list[float]:
                mean = sum(values) / len(values)
                return [v - mean for v in values]

            reference = centered(self._latencies(addresses, 0))
            dies = []
            for sm in range(self._sms):
                values = centered(self._latencies(addresses, sm))
                dies.append(0 if sum(a * b for a, b in zip(values, reference)) > 0 else 1)
            self._sm_dies = dies
        return list(self._sm_dies)

    def grid_sms(self, grid: int) -> list[int]:
        sms = torch.zeros(grid, dtype=torch.int32, device=self._device)
        self._launch(self._record, grid, (ctypes.c_void_p(sms.data_ptr()),))
        return sms.cpu().tolist()

    def grid_dies(self, grid: int) -> list[int]:
        dies = self.sm_dies()
        return [dies[sm] for sm in self.grid_sms(grid)]

    def home_dies(self, addresses: Sequence[int]) -> list[int]:
        """The home die (the die whose SM sees the faster atomic) of each address."""

        dies = self.sm_dies()
        if 0 not in dies or 1 not in dies:
            raise RuntimeError("home probe: the device does not have two dies")
        near = self._latencies(addresses, dies.index(0))
        far = self._latencies(addresses, dies.index(1))
        return [1 if b < a else 0 for a, b in zip(near, far)]
