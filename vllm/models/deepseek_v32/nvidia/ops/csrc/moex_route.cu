// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// moex (b1) lean: the trtllm-gen routing metadata of one routed NVFP4 MoE call, from its precomputed
// (received) top-k expert ids, in ONE CTA, for the MoE body to run from (`routing_metadata=`).
//
// It writes exactly what routingIndicesCluster writes for precomputed (unpacked) ids:
//   num_tokens_per_expert[e]          count of (token, k) entries routed to expert e (0 when not local)
//   cta_idx_xy_to_batch_idx[c]        local expert of grouped-GEMM CTA c
//   cta_idx_xy_to_mn_limit[c]         min((ctaOffset[e] + j + 1) * tile, ctaOffset[e] * tile + count[e])
//   permuted_idx_to_token_idx[p]      token of permuted row p; -1 in every tile's padding rows
//   expanded_idx_to_permuted_idx[i]   offset[e] + rank of entry i within expert e, or -1 (not local)
//   total_num_padded_tokens[0]        num_non_exiting_ctas * tile
//   num_non_exiting_ctas[0]           sum over local experts of ceil(count[e] / tile)
// The rank of an entry within its expert comes from warp-aggregated shared-memory atomics, so the order
// of rows within an expert can differ from the stock kernel's (whose order is also atomic-dependent):
// every GEMM row is independent and the finalize sums each token's k entries by its own map, so the
// MoE output is unchanged.
//
// PDL: launched with programmatic stream serialization. Shared counters are zeroed before
// griddepcontrol.wait (the ids come from the dispatch); dependents are released after every write.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "tvm_ffi_utils.h"

namespace moex_route {

constexpr int kThreads = 1024;
constexpr int kMaxLocal = 32;    // local experts per rank
constexpr int kMaxPerThread = 8;  // entries per thread: M * K <= 8192

struct Params {
  const int32_t* ids;  // [M * K] global expert ids (any value outside the local range: not local)
  const uint8_t* w_in;  // [M * K] routing weights (w_bytes each), copied to the slot's expert_weights
  uint8_t* w_out;
  int w_bytes;          // 2 (bf16) or 4 (fp32)
  int32_t* total_padded;
  int32_t* e2p;
  int32_t* p2t;
  int32_t* ntpe;
  int32_t* cta_batch;
  int32_t* cta_mn;
  int32_t* nne;
  int num_entries;  // M * K
  int top_k;
  int local_offset;
  int num_local;
  int num_experts;  // entries of num_tokens_per_expert
  int tile_log2;
  int p2t_capacity;  // entries of permuted_idx_to_token_idx (writes past it are dropped)
  int cta_capacity;  // entries of the CTA maps
};

__global__ void __launch_bounds__(kThreads, 1) leanRouteKernel(Params p) {
  __shared__ int s_count[kMaxLocal];
  __shared__ int s_cta_offset[kMaxLocal + 1];
  int const tid = threadIdx.x, lane = tid & 31;
  if (tid < kMaxLocal) s_count[tid] = 0;
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  // 1. Local expert and rank within it for this thread's entries (warp-aggregated atomics).
  int local_e[kMaxPerThread], rank[kMaxPerThread];
#pragma unroll
  for (int j = 0; j < kMaxPerThread; ++j) {
    int const i = tid + j * kThreads;
    int e = -1;
    if (i < p.num_entries) {
      int const id = p.ids[i] - p.local_offset;
      e = (id >= 0 && id < p.num_local) ? id : -1;
      if (p.w_bytes == 4)
        reinterpret_cast<uint32_t*>(p.w_out)[i] = reinterpret_cast<const uint32_t*>(p.w_in)[i];
      else
        reinterpret_cast<uint16_t*>(p.w_out)[i] = reinterpret_cast<const uint16_t*>(p.w_in)[i];
    }
    local_e[j] = e;
    rank[j] = 0;
    // Every lane of the warp takes part (e = -1 groups the idle and non-local lanes).
    unsigned const peers = __match_any_sync(0xffffffffu, e);
    int const leader = __ffs(peers) - 1;
    int base = 0;
    if (e >= 0 && lane == leader) base = atomicAdd(&s_count[e], __popc(peers));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (e >= 0) rank[j] = base + __popc(peers & ((1u << lane) - 1u));
  }
  __syncthreads();

  // 2. Tile offsets: an exclusive scan of ceil(count / tile) over the local experts (warp 0).
  if (tid < 32) {
    int const count = lane < p.num_local ? s_count[lane] : 0;
    int const ctas = (count + (1 << p.tile_log2) - 1) >> p.tile_log2;
    int incl = ctas;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int const v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    s_cta_offset[lane] = incl - ctas;
    if (lane == 31) {
      s_cta_offset[kMaxLocal] = incl;
      *p.nne = incl;
      *p.total_padded = incl << p.tile_log2;
    }
  }
  __syncthreads();
  int const total_ctas = s_cta_offset[kMaxLocal];

  // 3. Per-expert counts (every expert of the table: 0 when not local).
  for (int e = tid; e < p.num_experts; e += kThreads) {
    int const le = e - p.local_offset;
    p.ntpe[e] = (le >= 0 && le < p.num_local) ? s_count[le] : 0;
  }
  // 4. CTA maps and the padding rows of every tile.
  for (int c = tid; c < total_ctas && c < p.cta_capacity; c += kThreads) {
    int e = 0;
    while (e + 1 < p.num_local && s_cta_offset[e + 1] <= c) ++e;
    int const lim1 = (c + 1) << p.tile_log2;
    int const lim2 = (s_cta_offset[e] << p.tile_log2) + s_count[e];
    int const lim = min(lim1, lim2);
    p.cta_batch[c] = e;
    p.cta_mn[c] = lim;
    for (int r = lim; r < lim1; ++r)
      if (r < p.p2t_capacity) p.p2t[r] = -1;
  }
  // 5. The permutation.
#pragma unroll
  for (int j = 0; j < kMaxPerThread; ++j) {
    int const i = tid + j * kThreads;
    if (i >= p.num_entries) break;
    int const e = local_e[j];
    int perm = -1;
    if (e >= 0) {
      perm = (s_cta_offset[e] << p.tile_log2) + rank[j];
      if (perm < p.p2t_capacity) p.p2t[perm] = i / p.top_k;
    }
    p.e2p[i] = perm;
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

}  // namespace moex_route

using tvm::ffi::TensorView;

static int64_t numel_of(TensorView t) {
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  return n;
}

void moex_lean_route(TensorView ids, TensorView weights, TensorView total_padded, TensorView e2p,
                     TensorView p2t, TensorView weights_out, TensorView ntpe, TensorView cta_batch,
                     TensorView cta_mn, TensorView nne,
                     int64_t top_k, int64_t local_offset, int64_t num_local, int64_t tile_n,
                     bool pdl) {
  using namespace moex_route;
  TVM_FFI_ICHECK(ids.dtype() == dl_int32 && e2p.dtype() == dl_int32 && p2t.dtype() == dl_int32);
  TVM_FFI_ICHECK(ntpe.dtype() == dl_int32 && cta_batch.dtype() == dl_int32 && cta_mn.dtype() == dl_int32);
  TVM_FFI_ICHECK(total_padded.dtype() == dl_int32 && nne.dtype() == dl_int32);
  int64_t const n = numel_of(ids);
  TVM_FFI_ICHECK(n <= int64_t(kThreads) * kMaxPerThread) << "moex_lean_route: too many entries " << n;
  TVM_FFI_ICHECK(numel_of(e2p) >= n);
  TVM_FFI_ICHECK(weights.dtype() == weights_out.dtype() && numel_of(weights) == n && numel_of(weights_out) >= n);
  TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(num_local > 0 && num_local <= kMaxLocal && top_k > 0);
  TVM_FFI_ICHECK(tile_n > 0 && (tile_n & (tile_n - 1)) == 0) << "tile must be a power of two";
  int tile_log2 = 0;
  while ((int64_t(1) << tile_log2) < tile_n) ++tile_log2;
  Params p;
  p.ids = static_cast<const int32_t*>(ids.data_ptr());
  p.w_in = static_cast<const uint8_t*>(weights.data_ptr());
  p.w_out = static_cast<uint8_t*>(weights_out.data_ptr());
  p.w_bytes = weights.dtype() == dl_float32 ? 4 : 2;
  p.total_padded = static_cast<int32_t*>(total_padded.data_ptr());
  p.e2p = static_cast<int32_t*>(e2p.data_ptr());
  p.p2t = static_cast<int32_t*>(p2t.data_ptr());
  p.ntpe = static_cast<int32_t*>(ntpe.data_ptr());
  p.cta_batch = static_cast<int32_t*>(cta_batch.data_ptr());
  p.cta_mn = static_cast<int32_t*>(cta_mn.data_ptr());
  p.nne = static_cast<int32_t*>(nne.data_ptr());
  p.num_entries = static_cast<int>(n);
  p.top_k = static_cast<int>(top_k);
  p.local_offset = static_cast<int>(local_offset);
  p.num_local = static_cast<int>(num_local);
  p.num_experts = static_cast<int>(numel_of(ntpe));
  p.tile_log2 = tile_log2;
  p.p2t_capacity = static_cast<int>(numel_of(p2t));
  p.cta_capacity = static_cast<int>(std::min<int64_t>(numel_of(cta_batch), numel_of(cta_mn)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = get_current_stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t const err = cudaLaunchKernelEx(&cfg, leanRouteKernel, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << "moex_lean_route launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(moex_lean_route, moex_lean_route);
