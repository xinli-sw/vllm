# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 decode, TP > 1 sequence-parallel path: one kernel for the post-attention
Lamport reduce-scatter + residual add + RMSNorm (gemm3 item A1).

Stock: `sp_reduce_scatter` (CustomAllreduce's MNNVL Lamport RS, csrc/
custom_all_gather_reduce_scatter.cuh) then the PDL add+RMSNorm (ops/pdl_add_rms_norm.py):
two launches, and the norm reads the reduced shard back from global memory. Here one
kernel, compiled at runtime with NVRTC (patch-only delivery), follows the RS protocol
on the same registered Lamport buffers and epoch counters:

1. griddepcontrol.wait; push my contribution to each peer's shard into the peer's
   current-stage Lamport buffer (NVLink stores, sentinel -0.0 words sanitized to +0.0);
2. launch_dependents; CTA arrive on the epoch's arrival counter; clean the dirty stage;
3. CTA b owns shard row b: poll the peers' payloads, sum the 4 sources in rank order in
   FP32 and round to BF16 (exactly as the RS), then z = bf16(rs + residual) (stored as the
   new residual), s = rsqrt(mean(z^2) + eps), out = bf16(z * s * w) (as the PDL norm);
4. CTA 0 thread 0 waits for every CTA's arrival and advances the epoch (stage, dirty size).

Other `sp_reduce_scatter` call sites keep the C++ kernel on the same buffers; the protocol
state stays consistent because this kernel advances it the same way. Numerics: the RS
output and the new residual are bit-identical; the normalized output differs from the
Triton norm only in the sum-of-squares order (Q2).
"""

from __future__ import annotations

import ctypes
import functools
import os
import threading

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_THREADS = 256
_ROW = 6144
_PACK_ELEMS = 8  # bf16 per 16-byte pack
_ROW_PACKS = _ROW // _PACK_ELEMS  # 768 = 3 per thread

_SOURCE = r"""
#include <cuda_bf16.h>

typedef unsigned int u32;
typedef unsigned long long u64;

#define NGPUS 4
#define THREADS 256
#define ROW_PACKS 768
#define CLUSTER (ROW_PACKS / THREADS)  // CTAs per row (3)

struct __align__(16) Pack { u32 w[4]; };

__device__ __forceinline__ Pack ld_volatile_pack(const Pack* p) {
  Pack v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.w[0]), "=r"(v.w[1]), "=r"(v.w[2]), "=r"(v.w[3])
               : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ bool is_dirty(const Pack& v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) if (v.w[i] == 0x80000000U) return true;
  return false;
}
__device__ __forceinline__ Pack sanitize(Pack v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) if (v.w[i] == 0x80000000U) v.w[i] = 0;
  return v;
}
__device__ __forceinline__ Pack sentinel() {
  Pack v;
#pragma unroll
  for (int i = 0; i < 4; ++i) v.w[i] = 0x80000000U;
  return v;
}
__device__ __forceinline__ Pack wait_payload(const Pack* p) {
  Pack v = ld_volatile_pack(p);
  while (is_dirty(v)) v = ld_volatile_pack(p);
  return v;
}
__device__ __forceinline__ void unpack8(const Pack& p, float (&f)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&p.w[i]);
    f[2 * i] = __bfloat162float(b.x);
    f[2 * i + 1] = __bfloat162float(b.y);
  }
}
__device__ __forceinline__ Pack pack8(const float (&f)[8]) {
  Pack p;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 b;
    b.x = __float2bfloat16(f[2 * i]);
    b.y = __float2bfloat16(f[2 * i + 1]);
    p.w[i] = *reinterpret_cast<u32*>(&b);
  }
  return p;
}
__device__ __forceinline__ void cta_arrive(u32* counter) {
  if (threadIdx.x < 32) {
    asm volatile("barrier.cta.sync 1, %0;" : : "r"(blockDim.x) : "memory");
    if (threadIdx.x == 0) {
      asm volatile("red.async.release.global.gpu.add.u32 [%0], 1;" : : "l"(counter) : "memory");
    }
  } else {
    asm volatile("barrier.cta.arrive 1, %0;" : : "r"(blockDim.x) : "memory");
  }
}

// peers[r] = rank r's Lamport RS buffer base (all stages); epochs = this RS epoch row:
// [0] stage, [1] arrival counter, [2 + s] dirty size (packs) of stage s.
extern "C" __global__ void __launch_bounds__(THREADS, 1)
glm53_lamport_rs_add_norm(const u64* __restrict__ peers,
                          const Pack* __restrict__ input,     // [in_rows, 6144] bf16, in_rows <= NGPUS * rows
                          Pack* __restrict__ out,             // [rows, 6144] bf16
                          Pack* __restrict__ residual,        // [rows, 6144] bf16, in place
                          const Pack* __restrict__ gamma,     // [6144] bf16
                          u32* __restrict__ epochs,
                          int rank, int rows, int in_rows, int stage_size, float eps,
                          u64* __restrict__ dbg, int pushed) {
  // pushed (kattn C2): the o_proj GEMM's epilogue already stored every rank's contribution
  // (own shard included, SP padding rows as zeros) into the current stage; no PDL wait on it,
  // no push phase, and the own slot is polled like the peers'.
#define DBG(slot) do { if (dbg != nullptr && threadIdx.x == 0) { u64 t_; \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); dbg[blockIdx.x * 8 + (slot)] = t_; } } while (0)
  DBG(0);
  if (!pushed) asm volatile("griddepcontrol.wait;" ::: "memory");
  DBG(1);
  const int size_per_rank = rows * ROW_PACKS;
  const int tid = blockIdx.x * THREADS + threadIdx.x;
  const int stride = gridDim.x * THREADS;
  const u32 epoch = epochs[0];
  const int cur = epoch % 3;
  const int dirty = (cur + 2) % 3;
  const int dirty_size = epochs[2 + dirty];
  Pack* local = reinterpret_cast<Pack*>(peers[rank]);
  Pack* cur_local = local + (size_t)cur * stage_size;
  Pack* dirty_local = local + (size_t)dirty * stage_size;

  // 1. push: my input rows of shard d go to peer d's current stage at slot `rank`.
  //    Rows >= in_rows are the SP padding: zero packs, as F.pad would have written.
  const int in_packs = in_rows * ROW_PACKS;
  for (int p = pushed ? (NGPUS - 1) * size_per_rank : tid; p < (NGPUS - 1) * size_per_rank; p += stride) {
    int k = p / size_per_rank;
    int idx = p - k * size_per_rank;
    int d = k < rank ? k : k + 1;
    Pack* dst = reinterpret_cast<Pack*>(peers[d]) + (size_t)cur * stage_size +
                (size_t)rank * size_per_rank;
    int src = d * size_per_rank + idx;
    dst[idx] = src < in_packs ? sanitize(input[src]) : Pack{{0u, 0u, 0u, 0u}};
  }
  DBG(2);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // 2. arrive, then clean the stage used two epochs ago (reused two epochs later), in the
  //    RS's order: both overlap the wait for the peers' payloads below.
  cta_arrive(&epochs[1]);
  for (int idx = tid; idx < dirty_size; idx += stride) dirty_local[idx] = sentinel();

  // 3. owned rows: a cluster of CLUSTER CTAs per row (cluster c <-> row c), one 16-byte
  //    pack per thread as in the RS: reduce (RS numerics), add residual, RMSNorm
  //    (PDL-norm numerics). The row's sum of squares is combined across the cluster
  //    through DSMEM in a fixed order (CTA 0, 1, 2), so every CTA gets the same scale.
  __shared__ float warp_sums[THREADS / 32];
  __shared__ float cta_sum;
  u32 crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int n_clusters = gridDim.x / CLUSTER;
  const int cluster_id = blockIdx.x / CLUSTER;
  for (int row = cluster_id; row < rows; row += n_clusters) {
    const int col = crank * THREADS + threadIdx.x;  // pack within the row
    const int idx = row * ROW_PACKS + col;
    Pack v[NGPUS];
#pragma unroll
    for (int s = 0; s < NGPUS; ++s) {
      if (s == rank && !pushed) {
        int src = rank * size_per_rank + idx;
        v[s] = src < in_packs ? input[src] : Pack{{0u, 0u, 0u, 0u}};
      } else {
        v[s] = ld_volatile_pack(cur_local + (size_t)s * size_per_rank + idx);
      }
    }
    Pack rp = residual[(size_t)row * ROW_PACKS + col];
    Pack gp = gamma[col];
    DBG(3);
    bool pending = true;
    while (pending) {
      pending = false;
#pragma unroll
      for (int s = 0; s < NGPUS; ++s) {
        if ((s != rank || pushed) && is_dirty(v[s])) {
          v[s] = ld_volatile_pack(cur_local + (size_t)s * size_per_rank + idx);
          pending = true;
        }
      }
    }
    DBG(4);
    float acc[8], t[8];
    unpack8(v[0], acc);
#pragma unroll
    for (int s = 1; s < NGPUS; ++s) {
      unpack8(v[s], t);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] += t[e];
    }
    Pack rs = sanitize(pack8(acc));      // == the RS output pack
    float x[8], r[8], zz[8], z[8];
    unpack8(rs, x);
    unpack8(rp, r);
#pragma unroll
    for (int e = 0; e < 8; ++e) zz[e] = x[e] + r[e];
    Pack zp = pack8(zz);                 // z = bf16(x + r)
    residual[(size_t)row * ROW_PACKS + col] = zp;
    unpack8(zp, z);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += z[e] * z[e];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
      float c = 0.f;
#pragma unroll
      for (int w = 0; w < THREADS / 32; ++w) c += warp_sums[w];
      cta_sum = c;
    }
    // cluster-wide: every CTA's cta_sum is written before anyone reads it
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    float tot = 0.f;
    {
      u32 local_addr = static_cast<u32>(__cvta_generic_to_shared(&cta_sum));
#pragma unroll
      for (u32 k = 0; k < CLUSTER; ++k) {
        u32 remote;
        float val;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local_addr), "r"(k));
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(val) : "r"(remote) : "memory");
        tot += val;
      }
    }
    // nobody overwrites cta_sum (next row) before every CTA has read it
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const float scale = rsqrtf(tot / (float)(ROW_PACKS * 8) + eps);
    float g[8], o8[8];
    unpack8(gp, g);
#pragma unroll
    for (int e = 0; e < 8; ++e) o8[e] = z[e] * scale * g[e];
    out[(size_t)row * ROW_PACKS + col] = pack8(o8);
  }

  DBG(5);
  DBG(6);
  // 4. the epoch moves on once every CTA has pushed and arrived
  if (tid == 0) {
    while (*reinterpret_cast<volatile u32*>(&epochs[1]) < gridDim.x) {
    }
    epochs[2 + cur] = size_per_rank * NGPUS;
    epochs[0] = (cur + 1) % 3;
    epochs[1] = 0;
  }
  DBG(7);
}
"""


def _include_dirs() -> list[str]:
    dirs = []
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and os.path.isfile(os.path.join(root, "include", "cuda_bf16.h")):
            dirs.append(os.path.join(root, "include"))
    return dirs


_lock = threading.Lock()


@functools.cache
def _kernel(device_index: int):
    """NVRTC-compile the kernel for this device and load it (driver API)."""
    for lib in ("/usr/local/cuda/lib64/libnvrtc.so.13", "/usr/local/cuda/lib64/libnvrtc.so"):
        if os.path.exists(lib):
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(device_index)
    arch = f"sm_{major}{minor}a"
    opts = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", b"-default-device"]
    opts += [f"-I{d}".encode() for d in _include_dirs()]
    err, prog = nvrtc.nvrtcCreateProgram(_SOURCE.encode(), b"glm53_rs_norm.cu", 0, [], [])
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"nvrtcCreateProgram: {err}")
    try:
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC compile failed: {log.decode(errors='replace')}")
        _, size = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    with torch.cuda.device(device_index):
        torch.cuda.current_stream().synchronize()  # make sure a context is current
        err, module = cu.cuModuleLoadData(cubin)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData: {err}")
        err, fn = cu.cuModuleGetFunction(module, b"glm53_lamport_rs_add_norm")
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction: {err}")
    return cu, module, fn


class LamportRsNorm:
    """Per-TP-group state: peer pointers of the RS Lamport buffers (device array)."""

    def __init__(self, ca_comm) -> None:
        self.ca = ca_comm
        self.world_size = ca_comm.world_size
        self.rank = ca_comm.rank
        stage_bytes = ca_comm.mnnvl_buffer_size
        self.stage_packs = stage_bytes // 16
        rs_off = stage_bytes * 3
        ptrs = [b.data_ptr() + rs_off for b in ca_comm.mnnvl_peer_buffers]
        self.peers = torch.tensor(ptrs, dtype=torch.int64, device=ca_comm.device)
        epochs = ca_comm.mnnvl_lamport_epochs
        self.epochs_rs_ptr = epochs[1].data_ptr()
        self._epochs = epochs
        self.device_index = ca_comm.device.index

    def __call__(self, inp: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                 eps: float, grid: int | None = None,
                 dbg: torch.Tensor | None = None, pushed: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        in_rows = inp.shape[0]
        rows = (in_rows + self.world_size - 1) // self.world_size
        out = torch.empty((rows, _ROW), dtype=inp.dtype, device=inp.device)
        cu, _, fn = _kernel(self.device_index)
        if grid is None:
            # as many CTAs as the C++ RS uses for the push and the cleanup (>= 1 cluster/row)
            grid = max(rows, (rows * _ROW_PACKS * self.world_size + 3 * _THREADS - 1) // (3 * _THREADS))
        grid = 3 * grid  # grid counts row clusters; each cluster is 3 CTAs
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = _THREADS, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(inp.device).cuda_stream)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cl = cu.CUlaunchAttribute()
        cl.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        cl.value.clusterDim.x, cl.value.clusterDim.y, cl.value.clusterDim.z = 3, 1, 1
        cfg.attrs = [attr, cl]
        cfg.numAttrs = 2
        args = (
            (self.peers.data_ptr(), inp.data_ptr(), out.data_ptr(), residual.data_ptr(),
             weight.data_ptr(), self.epochs_rs_ptr, self.rank, rows, in_rows,
             self.stage_packs, float(eps), 0 if dbg is None else dbg.data_ptr(), int(pushed)),
            (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_int),
        )
        (err,) = cu.cuLaunchKernelEx(cfg, fn, args, 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernelEx: {err}")
        return out, residual


def applicable(ca_comm, inp: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
    """Same gates as CustomAllreduce's choice of the MNNVL Lamport RS backend, plus the
    shapes this kernel serves (TP4, rows of 6144 BF16, residual/out contiguous)."""
    if ca_comm is None or getattr(ca_comm, "disabled", True):
        return False
    if ca_comm.world_size != 4 or not ca_comm.mnnvl_multicast_ptr:
        return False
    rows = (inp.shape[0] + 3) // 4
    # CustomAllreduce._select_reduce_scatter_backend on the input sp_reduce_scatter would
    # pass (padded to a multiple of 4 rows): the MNNVL Lamport backend.
    nbytes = 4 * rows * _ROW * inp.element_size()
    if (
        getattr(ca_comm, "batch_invariant", False)
        or (ca_comm.world_size == 16 and not ca_comm.mnnvl_only)
        or nbytes <= 0
        or (nbytes // ca_comm.world_size) % 16
        or nbytes > ca_comm.max_mnnvl_reduce_scatter_size
    ):
        return False
    return (
        inp.dim() == 2
        and inp.shape[1] == _ROW
        and inp.dtype == torch.bfloat16
        and inp.is_contiguous()
        and residual.shape == (rows, _ROW)
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.numel() == _ROW
        and rows * _ROW_PACKS * 4 <= ca_comm.mnnvl_buffer_size // 16
    )


__all__ = ["LamportRsNorm", "applicable"]
