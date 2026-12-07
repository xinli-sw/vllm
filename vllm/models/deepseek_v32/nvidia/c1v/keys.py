# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Index-key completion for S2: every TP rank's indexer cache holds the step's index keys.

vLLM replicates the indexer cache on every TP rank, and its stock indexer (prefill, steps outside the captured
one-request decode, the A/B's stock arm) reads the local replica. The fused selector writes the decoded rows' index keys
(FP8 E4M3 key + UE8M0x4 scale word) only on the selector ranks (0 .. D-1), so the
other ranks' replicas need repair. Here, once per step after the last layer: selector rank 0 copies the step's four rows of every full layer from
its cache into a staging slice of its peer mailbox and raises a step-tagged flag (system-scope release); every
non-selector rank waits for that tag (system-scope acquire) and copies the rows from rank 0's staging into its own
cache. A byte copy, so the replicas are identical; one single-CTA launch per step on rank 0 and on each non-selector
rank, none on the other selector ranks.

Ordering: rank 0 rewrites the staging only at the end of the next step, which it cannot reach before every rank has
taken part in that step's exchanges, all of which a non-selector rank enqueues after this step's copy.
"""

from __future__ import annotations

import struct

import torch

MAX_LAYERS = 32
WORDS_PER_ROW = 33  # 32 words of the 128-byte E4M3 key + the scale word
ROWS = 4
STAGING_BYTES = MAX_LAYERS * ROWS * WORDS_PER_ROW * 4
FLAG_BYTES = 128

_SOURCE = r"""
struct KeyArgs {
  unsigned long long cache[32];
  unsigned long long block_table;
  unsigned long long pos;
  unsigned long long staging;
  unsigned long long flag;
  unsigned long long epoch;
  int n;
  int mode;
};

__device__ __forceinline__ unsigned ld_acquire_sys(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

extern "C" __global__ void __launch_bounds__(256) c1v_index_keys(const KeyArgs a) {
  __shared__ unsigned s_epoch;
  __shared__ int s_skip;
  __shared__ long long s_block[4];
  __shared__ int s_off[4];
  if (threadIdx.x == 0) {
    unsigned* ep = reinterpret_cast<unsigned*>(a.epoch);
    unsigned e = *ep + 1u;
    *ep = e;
    s_epoch = e;
  }
  if (threadIdx.x < 4) {
    int p = reinterpret_cast<const int*>(a.pos)[0] + (int)threadIdx.x;
    s_block[threadIdx.x] = (long long)reinterpret_cast<const int*>(a.block_table)[p >> 6];
    s_off[threadIdx.x] = p & 63;
  }
  __syncthreads();
  unsigned* flag = reinterpret_cast<unsigned*>(a.flag);
  if (a.mode == 1) {
    if (threadIdx.x == 0) {
      // Bounded wait (~1 s): a missing stage on rank 0 must not hang the graph; count it instead.
      long long spins = 0;
      s_skip = 0;
      while (ld_acquire_sys(flag) != s_epoch) {
        __nanosleep(64);
        if (++spins > (1LL << 24)) {
          s_skip = 1;
          atomicAdd(reinterpret_cast<unsigned*>(a.epoch) + 1, 1u);
          break;
        }
      }
    }
    __syncthreads();
    if (s_skip) return;
    (void)ld_acquire_sys(flag);
  }
  const int total = a.n * 4 * 33;
  unsigned* staging = reinterpret_cast<unsigned*>(a.staging);
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    const int lr = i / 33;
    const int w = i - lr * 33;
    const int layer = lr >> 2;
    const int row = lr & 3;
    unsigned char* base = reinterpret_cast<unsigned char*>(a.cache[layer]) + s_block[row] * 8448LL;
    unsigned* cw = (w < 32) ? reinterpret_cast<unsigned*>(base + s_off[row] * 128) + w
                            : reinterpret_cast<unsigned*>(base + 8192 + s_off[row] * 4);
    if (a.mode == 0) {
      staging[i] = *cw;
    } else {
      *cw = staging[i];
    }
  }
  if (a.mode == 0) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      st_release_sys(flag, s_epoch);
    }
  }
}
"""

_KERNEL: dict[int, object] = {}


def _kernel(device: int):
    """Compile (NVRTC, once per process) and load the completion kernel for ``device``."""

    if device in _KERNEL:
        return _KERNEL[device]
    from cuda.bindings import runtime

    from ..ops.glm53_c1.jit import nvrtc_cubin

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}a"
    cubin = nvrtc_cubin(_SOURCE, "c1v_index_keys.cu", [f"--gpu-architecture={arch}", "-std=c++17",
                                                        "-default-device"])
    err, library = runtime.cudaLibraryLoadData(cubin, None, None, 0, None, None, 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaLibraryLoadData(c1v_index_keys) failed: {err}")
    err, kernel = runtime.cudaLibraryGetKernel(library, b"c1v_index_keys")
    if int(err) != 0:
        raise RuntimeError(f"cudaLibraryGetKernel(c1v_index_keys) failed: {err}")
    _KERNEL[device] = (library, kernel)
    return _KERNEL[device]


class IndexKeyCompletion:
    """One rank's end-of-step launch (mode 0 on rank 0, mode 1 on non-selector ranks; none elsewhere)."""

    def __init__(self, ctx, full_layers: list[int], shards: int, prefix: str = "attn.keys") -> None:
        if len(full_layers) > MAX_LAYERS:
            raise ValueError(f"index-key completion handles at most {MAX_LAYERS} full layers")
        self.ctx = ctx
        self.full_layers = list(full_layers)
        # Mailbox slice names (``<prefix>.stage`` / ``<prefix>.flag``): one pair per completion instance (S2's target
        # layers use ``attn.keys``; S3's MTP layer 78 its own).
        self.prefix = prefix
        self.mode = 0 if ctx.rank == 0 else (1 if ctx.rank >= shards else None)
        # [step counter, completion timeouts]
        self.epoch = torch.zeros(2, dtype=torch.int32, device=ctx.device)
        self._kernel = _kernel(ctx.device.index) if self.mode is not None and self.full_layers else None
        self._keepalive: list = []

    @staticmethod
    def slices(prefix: str = "attn.keys") -> list[tuple[str, int]]:
        return [(f"{prefix}.stage", STAGING_BYTES), (f"{prefix}.flag", FLAG_BYTES)]

    def run(self, caches: list[torch.Tensor], block_table, pos: torch.Tensor) -> None:
        """Enqueue the step's copy (inside the capture, after the last layer). ``caches``: this rank's indexer-cache
        pools of ``full_layers`` (in order); ``block_table``: row 0 of the step's block table (TensorSpec)."""

        if self._kernel is None:
            return
        from ..ops.glm53_c1.prepare import Launch, by_value

        mb = self.ctx.mailboxes
        stage = mb.peers(f"{self.prefix}.stage")[0]  # rank 0's slice, as this rank maps it
        flag = mb.peers(f"{self.prefix}.flag")[0]
        addrs = [int(c.data_ptr()) for c in caches] + [0] * (MAX_LAYERS - len(caches))
        blob = struct.pack(f"<{MAX_LAYERS}Q", *addrs) + struct.pack(
            "<5Q2i", int(block_table.data_ptr()), int(pos.data_ptr()), stage, flag, int(self.epoch.data_ptr()),
            len(caches), self.mode)
        launch = Launch((1, 1, 1), (256, 1, 1), 0, (by_value(blob, 8, "KeyArgs"),))
        self._keepalive.append(launch)
        # GLM-5.3 c1fuse E (VLLM_GLM53_C1FUSE_KEYS): the target's completion leaves the captured graph and runs on a
        # side stream after each replay (off the critical path; joined before the next step).
        from vllm.v1.worker.gpu.spec_decode import c1fuse

        if c1fuse.keys_defer(self, launch, caches, block_table, pos):
            return
        self.launch(launch, torch.cuda.current_stream().cuda_stream)

    def launch(self, launch, stream_handle: int) -> None:
        from cuda.bindings import driver

        config = driver.CUlaunchConfig()
        config.gridDimX, config.gridDimY, config.gridDimZ = 1, 1, 1
        config.blockDimX, config.blockDimY, config.blockDimZ = 256, 1, 1
        config.sharedMemBytes = 0
        config.hStream = driver.CUstream(stream_handle)
        config.attrs = []
        config.numAttrs = 0
        import ctypes

        block = launch.parameter_block()
        (err,) = driver.cuLaunchKernelEx(config, driver.CUfunction(int(self._kernel[1])),
                                         ctypes.addressof(block.pointer_array), 0)
        if int(err) != 0:
            raise RuntimeError(f"cuLaunchKernelEx(c1v_index_keys) failed: {driver.cuGetErrorName(err)[1]}")
