// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// htd3: launchers of the vendored FlashInfer Lamport MoE dispatch (htd3_lamport.cuh) for vLLM's GLM-5.3 decode.
//
//   htd3_dispatch  = FlashInfer's lamportDispatch (csrc/nvlink_one_sided_alltoall.cu) for the NVFP4 top-8 format
//                    without a rank mask: the same DispatchParams from the same workspace layout (byte offsets computed
//                    by the caller from the FlashInfer instance's metainfo), the same kernel, grid and PDL attribute.
//   htd3_combine   = FlashInfer's lamportCombine; with zero local tokens it is what moex a1f's round close runs
//                    (re-arm the round's ids rows, advance the epoch); used for rounds this module dispatched, since
//                    FlashInfer's host bookkeeping only knows its own rounds.
// Built at run time with FlashInfer's JIT toolchain; -DHTD3_STAMP builds the stamped dispatch (debug).

#include <cuda_runtime.h>

#include <cstdint>

#include "htd3_lamport.cuh"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace {

namespace L = htd3_lamport;

constexpr int64_t kAssumedClockHz = 2000000000LL;  // timeout cycles per second (as FlashInfer / frecv assume)

int64_t numel_of(TensorView t) {
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  return n;
}

template <typename Kernel, typename Params>
void launch(Kernel kernel, Params const& p, int grid, bool pdl, cudaStream_t stream, char const* name) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(L::kNumThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p);
  TVM_FFI_ICHECK(err == cudaSuccess) << name << " launch failed: " << cudaGetErrorString(err);
}

// Every rank's slice of the [ep, bytes] workspace as mapped here, and the landing layout.
template <typename Params>
uint8_t* set_workspace(Params& p, TensorView ws, int64_t ep_rank, int64_t payload_off, int64_t scale_off,
                       int64_t weights_off, int64_t ids_off, int64_t ids_set_bytes, int64_t combine_off) {
  TVM_FFI_ICHECK(ws.ndim() == 2 && ws.size(0) <= L::kMaxRanks) << "htd3: workspace must be [ep, bytes]";
  int64_t const ep = ws.size(0);
  TVM_FFI_ICHECK(ep_rank >= 0 && ep_rank < ep);
  uint8_t* const base = static_cast<uint8_t*>(ws.data_ptr());
  for (int r = 0; r < ep; ++r) p.rank_workspaces[r] = base + r * ws.stride(0);
  uint8_t* const mine = p.rank_workspaces[ep_rank];
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(mine) % 128 == 0) << "htd3: rank slice must be 128-byte aligned";
  p.landing.payload_offset = payload_off;
  p.landing.scale_offset = scale_off;
  p.landing.weights_offset = weights_off;
  p.landing.ids_offset = ids_off;
  p.landing.ids_set_bytes = ids_set_bytes;
  p.landing.combine_offset = combine_off;
  p.ep_size = static_cast<int>(ep);
  p.ep_rank = static_cast<int>(ep_rank);
  return mine;
}

}  // namespace

// hs [n, H/2] (1-byte), hs_scale [n, H/16] (1-byte), ids [n, 8] i32, weights [n, 8] 4-byte (optional); ws [ep, bytes]
// u8 (every rank's slice mapped here); layout offsets in a rank's slice (FlashInfer's lamportLandingLayout, the round
// state, the routing table) and this step's receive buffers (FlashInfer's packed Lamport receive region at T).
// stamp: int32 ring [stamp_ring * stamp_ctas * 96] (stamped builds only; ignored otherwise).
void htd3_dispatch(TensorView hs, TensorView hs_scale, TensorView ids, Optional<TensorView> weights, TensorView ws,
                   int64_t payload_off, int64_t scale_off, int64_t weights_off, int64_t ids_off,
                   int64_t ids_set_bytes, int64_t combine_off, int64_t state_off, int64_t ttr_off,
                   int64_t recv_payload_off, int64_t recv_scale_off, int64_t recv_ids_off, int64_t recv_weights_off,
                   int64_t ep_rank, int64_t tokens_per_rank, int64_t num_experts, int64_t invalid_id,
                   int64_t timeout_sec, bool pdl, Optional<TensorView> stamp, int64_t stamp_ring,
                   int64_t stamp_ctas, int64_t stamp_tag, int64_t variant, Optional<TensorView> ids_ready) {
  L::DispatchParams p{};
  uint8_t* const mine =
      set_workspace(p, ws, ep_rank, payload_off, scale_off, weights_off, ids_off, ids_set_bytes, combine_off);
  int64_t const ep = ws.size(0);
  int64_t const n = ids.size(0);
  int64_t const top_k = ids.size(1);
  int64_t const T = tokens_per_rank;
  TVM_FFI_ICHECK(top_k == 8) << "htd3: the vendored dispatch is built for top_k 8, got " << top_k;
  TVM_FFI_ICHECK(ids.dtype() == dl_int32 && ids.ndim() == 2);
  TVM_FFI_ICHECK(T > 0 && n <= T && T <= L::kMaxTokensPerRank);
  TVM_FFI_ICHECK(num_experts % ep == 0) << "htd3: experts must split evenly";
  TVM_FFI_ICHECK(static_cast<uint32_t>(invalid_id) != L::kIdsSentinel);
  int64_t const payload_row_bytes = hs.size(1) * get_element_size(hs);
  int64_t const scale_row_bytes = hs_scale.size(1) * get_element_size(hs_scale);
  TVM_FFI_ICHECK(hs.ndim() == 2 && hs_scale.ndim() == 2 && hs.size(0) == n && hs_scale.size(0) == n);
  TVM_FFI_ICHECK(get_element_size(hs) == 1 && get_element_size(hs_scale) == 1);
  TVM_FFI_ICHECK(payload_row_bytes % 16 == 0 && scale_row_bytes % 16 == 0 &&
                 payload_row_bytes == 8 * scale_row_bytes)
      << "htd3: NVFP4 rows only (H/2 payload bytes, H/16 scale bytes)";
  TVM_FFI_ICHECK(n == 0 || (hs.stride(0) == hs.size(1) && hs_scale.stride(0) == hs_scale.size(1)))
      << "htd3: hidden states and scales must be row-contiguous";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(hs.data_ptr()) % 16 == 0 &&
                 reinterpret_cast<uintptr_t>(hs_scale.data_ptr()) % 16 == 0);
  bool const has_weights = weights.has_value();
  if (has_weights) {
    TVM_FFI_ICHECK(get_element_size(weights.value()) == 4 && weights.value().ndim() == 2 &&
                   weights.value().size(0) == n && weights.value().size(1) == top_k);
  }

  p.round_state = reinterpret_cast<int32_t*>(mine + state_off);
  p.recv_source_mask = reinterpret_cast<uint64_t*>(mine + state_off + 128);  // kLamportSourceMaskOffset
  p.topk_target_ranks = reinterpret_cast<int32_t*>(mine + ttr_off);
  p.hidden_states = static_cast<uint8_t const*>(hs.data_ptr());
  p.hidden_states_scale = static_cast<uint8_t const*>(hs_scale.data_ptr());
  p.token_selected_experts = static_cast<int32_t const*>(ids.data_ptr());
  p.topk_weights = has_weights ? static_cast<uint32_t const*>(weights.value().data_ptr()) : nullptr;
  p.recv_hidden_states = mine + recv_payload_off;
  p.recv_hidden_states_scale = mine + recv_scale_off;
  p.recv_topk_ids = reinterpret_cast<int32_t*>(mine + recv_ids_off);
  p.recv_topk_weights = has_weights ? reinterpret_cast<uint32_t*>(mine + recv_weights_off) : nullptr;
  p.num_experts = static_cast<int>(num_experts);
  p.experts_per_rank = static_cast<int>(num_experts / ep);
  p.top_k = static_cast<int>(top_k);
  p.local_num_tokens = static_cast<int>(n);
  p.max_tokens_per_rank = static_cast<int>(T);
  p.has_topk_weights = has_weights ? 1 : 0;
  p.mx_scales = 0;
  p.payload_row_bytes = static_cast<int>(payload_row_bytes);
  p.scale_row_bytes = static_cast<int>(scale_row_bytes);
  p.wire_scale_row_bytes = static_cast<int>(scale_row_bytes);  // NVFP4: e4m3 scale bytes travel as they are
  p.payload_vectors = static_cast<int>(payload_row_bytes / 16);
  p.wire_scale_vectors = static_cast<int>(scale_row_bytes / 16);
  int64_t const vectors = (payload_row_bytes + scale_row_bytes) / 16;
  p.blocks_per_token = static_cast<int>((vectors + L::kNumThreads - 1) / L::kNumThreads);
  p.invalid_expert_id = static_cast<int32_t>(invalid_id);
  p.active_rank_mask = ~uint64_t{0};
  TVM_FFI_ICHECK(timeout_sec > 0) << "htd3: timeout must be positive";
  p.timeout_cycles = timeout_sec * kAssumedClockHz;
  p.stamp = nullptr;
  p.stamp_ring = 0;
  p.stamp_ctas = 0;
  p.stamp_tag = static_cast<int>(stamp_tag);
  TVM_FFI_ICHECK(variant >= 0 &&
                 variant <= (L::kVarHsEarly | L::kVarIdsFirst | L::kVarOneRound | L::kVarStream | L::kVarIdsReady |
                             L::kVarLightPublish))
      << "htd3: unknown variant " << variant;
  p.variant = static_cast<int>(variant);
  p.ids_ready = nullptr;
  if (variant & L::kVarIdsReady) {
    TVM_FFI_ICHECK(ids_ready.has_value() && ids_ready.value().dtype() == dl_int32 &&
                   numel_of(ids_ready.value()) >= T)
        << "htd3: kVarIdsReady needs an int32 ids_ready buffer of >= T entries";
    p.ids_ready = static_cast<int32_t*>(ids_ready.value().data_ptr());
  }
#ifdef HTD3_STAMP
  if (stamp.has_value()) {
    TVM_FFI_ICHECK(stamp_ring > 0 && (stamp_ring & (stamp_ring - 1)) == 0 && stamp_ctas > 0);
    TVM_FFI_ICHECK(numel_of(stamp.value()) >= stamp_ring * stamp_ctas * L::kStampWords);
    p.stamp = static_cast<uint32_t*>(stamp.value().data_ptr());
    p.stamp_ring = static_cast<int>(stamp_ring);
    p.stamp_ctas = static_cast<int>(stamp_ctas);
  }
#endif
  int const grid = static_cast<int>(T) * p.blocks_per_token;
  bool const one = (variant & L::kVarOneRound) != 0, stream_rx = (variant & L::kVarStream) != 0;
  cudaStream_t const st = get_current_stream();
  if (one && stream_rx) {
    launch(L::moeA2ALamportDispatchKernel<8, true, L::kKindNvfp4, false, 16, true>, p, grid, pdl, st, "htd3_dispatch");
  } else if (one) {
    launch(L::moeA2ALamportDispatchKernel<8, true, L::kKindNvfp4, false, 16>, p, grid, pdl, st, "htd3_dispatch");
  } else if (stream_rx) {
    launch(L::moeA2ALamportDispatchKernel<8, true, L::kKindNvfp4, false, 8, true>, p, grid, pdl, st, "htd3_dispatch");
  } else {
    launch(L::moeA2ALamportDispatchKernel<8, true, L::kKindNvfp4, false>, p, grid, pdl, st, "htd3_dispatch");
  }
}

// FlashInfer's lamportCombine (Lamport combine kernel) of a round htd3_dispatch opened. With zero local tokens it is
// the round's close that moex a1f runs (re-arm the round's ids rows, advance the epoch; it pushes the rows of sources
// still set in the receive-source masks, which a1f's finPush clears). payload [ep, T, H] bf16 = the combine input
// rows; output [local_num_tokens, H] bf16 (unused with zero local tokens).
void htd3_combine(TensorView payload, Optional<TensorView> output, int64_t local_num_tokens, TensorView ws,
                  int64_t payload_off, int64_t scale_off, int64_t weights_off, int64_t ids_off, int64_t ids_set_bytes,
                  int64_t combine_off, int64_t state_off, int64_t ttr_off, int64_t ep_rank, int64_t tokens_per_rank,
                  int64_t top_k, int64_t timeout_sec, bool pdl) {
  L::CombineParams p{};
  uint8_t* const mine =
      set_workspace(p, ws, ep_rank, payload_off, scale_off, weights_off, ids_off, ids_set_bytes, combine_off);
  int64_t const T = tokens_per_rank;
  TVM_FFI_ICHECK(top_k == 8) << "htd3: the vendored combine is built for top_k 8";
  TVM_FFI_ICHECK(payload.ndim() == 3 && payload.size(0) == ws.size(0) && payload.size(1) == T);
  TVM_FFI_ICHECK(payload.dtype() == dl_bfloat16) << "htd3: the combine takes bf16 expert outputs";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(payload.data_ptr()) % 16 == 0);
  TVM_FFI_ICHECK(local_num_tokens >= 0 && local_num_tokens <= T);
  int64_t const hidden = payload.size(2);
  TVM_FFI_ICHECK(hidden % 8 == 0);
  if (local_num_tokens > 0) {
    TVM_FFI_ICHECK(output.has_value() && output.value().dtype() == dl_bfloat16 && output.value().ndim() == 2 &&
                   output.value().size(0) == local_num_tokens && output.value().size(1) == hidden)
        << "htd3: output must be [local_num_tokens, H] bf16";
  }
  p.round_state = reinterpret_cast<int32_t*>(mine + state_off);
  p.recv_source_mask = reinterpret_cast<uint64_t*>(mine + state_off + 128);
  p.topk_target_ranks = reinterpret_cast<int32_t*>(mine + ttr_off);
  p.expert_output = static_cast<uint8_t const*>(payload.data_ptr());
  p.output = local_num_tokens > 0 ? static_cast<uint8_t*>(output.value().data_ptr()) : nullptr;
  p.top_k = static_cast<int>(top_k);
  p.local_num_tokens = static_cast<int>(local_num_tokens);
  p.max_tokens_per_rank = static_cast<int>(T);
  p.hidden_size = static_cast<int>(hidden);
  p.row_vectors = static_cast<int>(hidden / 8);
  p.blocks_per_token = (p.row_vectors + L::kNumThreads - 1) / L::kNumThreads;
  p.active_rank_mask = ~uint64_t{0};
  TVM_FFI_ICHECK(timeout_sec > 0);
  p.timeout_cycles = timeout_sec * kAssumedClockHz;
  int const grid = static_cast<int>(T) * p.blocks_per_token;
  launch(L::moeA2ALamportCombineKernel<8, true, false>, p, grid, pdl, get_current_stream(), "htd3_combine");
}

// ------------------------------------------------------------------------------------------ early routing
// A single-CTA replacement of FlashInfer's moe_sort for the CuTe swap-AB decode path (the same six
// outputs; the within-expert permuted order is the shared-atomic order, as in trtllm-gen's kernel; the MoE output is
// bit-identical), started EARLY: instead of waiting for the dispatch grid, slot t's thread waits for
// ids_ready[t] == epoch + 1 (published by the vendored dispatch after the slot's D4, kVarIdsReady), so the routing
// runs during the dispatch's data receive. Before it lets FC1 launch it waits for the dispatch grid
// (griddepcontrol.wait at the END), so FC1's dependency on the received rows is unchanged.
namespace {
namespace route {
constexpr int kThreads = 1024;
constexpr int kPer = 8;  // expanded indices per thread: tokens * top_k <= 8192
constexpr int kMaxLocal = 256;

__device__ __forceinline__ int ld_acquire(int const* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__global__ void __launch_bounds__(kThreads, 1)
    route_early_kernel(const int* ids, int n_exp, int local_start, int num_local, int tile, int* __restrict__ tile2e,
                       int* __restrict__ mnlim, int* __restrict__ e2p, int* __restrict__ p2e,
                       int* __restrict__ padded, int* __restrict__ ntiles, const int* ready,
                       const int* round_state, int num_slots, long long timeout_cycles) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ int s_cnt[kMaxLocal];
  __shared__ int s_cta[kMaxLocal];
  __shared__ int s_fail;
  const int tid = threadIdx.x;
  if (tid == 0) s_fail = 0;
  for (int e = tid; e < num_local; e += kThreads) s_cnt[e] = 0;
  if (tid < num_slots) {  // slot tid's ids rows are in place once ids_ready[tid] == epoch + 1
    int const want = ld_acquire(round_state) + 1;
    long long const t0 = clock64();
    for (int spins = 1; ld_acquire(ready + tid) != want; ++spins) {
      if ((spins & 255) == 0 && clock64() - t0 > timeout_cycles) {
        s_fail = 1;
        break;
      }
    }
  }
  __syncthreads();
  if (s_fail) {
    if (tid == 0) printf("htd3 early routing: timed out waiting for the dispatch's ids rows\n");
    __trap();
  }
  int loc[kPer];
  int off[kPer];
  int idv[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {  // coherent loads (L2): the dispatch wrote them during this grid's life
    const int x = tid + j * kThreads;
    idv[j] = x < n_exp ? __ldcg(ids + x) : -1;
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int l = idv[j] - local_start;
    const bool is_local = (tid + j * kThreads) < n_exp && l >= 0 && l < num_local;
    loc[j] = is_local ? l : -1;
    off[j] = is_local ? atomicAdd(&s_cnt[l], 1) : 0;
  }
  __syncthreads();
  if (tid < 32) {
    constexpr int kE = kMaxLocal / 32;
    int nct[kE];
    int sum = 0;
#pragma unroll
    for (int u = 0; u < kE; ++u) {
      const int e = tid * kE + u;
      nct[u] = e < num_local ? (s_cnt[e] + tile - 1) / tile : 0;
      sum += nct[u];
    }
    int inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, o);
      if (tid >= o) inc += t;
    }
    int run = inc - sum;
#pragma unroll
    for (int u = 0; u < kE; ++u) {
      const int e = tid * kE + u;
      if (e < num_local) s_cta[e] = run;
      run += nct[u];
    }
    if (tid == 31) {
      ntiles[0] = inc;
      padded[0] = inc * tile;
    }
  }
  __syncthreads();
  for (int e = tid; e < num_local; e += kThreads) {
    const int c = s_cnt[e], t0 = s_cta[e];
    const int nt = (c + tile - 1) / tile;
    for (int t = 0; t < nt; ++t) {
      tile2e[t0 + t] = e;
      mnlim[t0 + t] = min((t0 + t + 1) * tile, t0 * tile + c);
    }
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int x = tid + j * kThreads;
    if (x < n_exp) {
      const int pp = loc[j] >= 0 ? s_cta[loc[j]] * tile + off[j] : -1;
      e2p[x] = pp;
      if (pp >= 0) p2e[pp] = x;
    }
  }
  __syncthreads();
  // the dispatch grid must be complete (its received rows flushed) before FC1, our dependent, may start
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" :::);
#else
  __trap();
#endif
}
}  // namespace route
}  // namespace

// ids [tokens, top_k] int32 (the dispatch's receive ids); outputs as FlashInfer's moe_sort (int32): tile2e
// [max_tiles], mnlim [max_tiles], e2p [tokens, top_k], p2e [max_permuted], padded [1], ntiles [1]; ready = the
// dispatch's ids_ready [>= num_slots]; ws / state_off / ep_rank locate this rank's Lamport round state (the epoch).
void htd3_route_early(TensorView ids, TensorView tile2e, TensorView mnlim, TensorView e2p, TensorView p2e,
                      TensorView padded, TensorView ntiles, TensorView ready, TensorView ws, int64_t state_off,
                      int64_t ep_rank, int64_t num_slots, int64_t local_start, int64_t num_local, int64_t tile,
                      int64_t timeout_sec, bool pdl) {
  const int64_t n_exp = ids.size(0) * ids.size(1);
  TVM_FFI_ICHECK(ids.dtype() == dl_int32) << "htd3_route_early: int32 ids";
  TVM_FFI_ICHECK(n_exp <= static_cast<int64_t>(route::kThreads) * route::kPer) << "htd3_route_early: tokens * top_k > 8192";
  TVM_FFI_ICHECK(num_local >= 1 && num_local <= route::kMaxLocal && tile >= 1);
  TVM_FFI_ICHECK(num_slots >= 1 && num_slots <= route::kThreads && numel_of(ready) >= num_slots);
  TVM_FFI_ICHECK(e2p.size(0) * e2p.size(1) == n_exp);
  uint8_t* const mine = static_cast<uint8_t*>(ws.data_ptr()) + ep_rank * ws.stride(0);
  const int* round_state = reinterpret_cast<const int*>(mine + state_off);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(route::kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = get_current_stream();
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(
      &cfg, route::route_early_kernel, static_cast<const int*>(ids.data_ptr()), static_cast<int>(n_exp),
      static_cast<int>(local_start), static_cast<int>(num_local), static_cast<int>(tile),
      static_cast<int*>(tile2e.data_ptr()), static_cast<int*>(mnlim.data_ptr()), static_cast<int*>(e2p.data_ptr()),
      static_cast<int*>(p2e.data_ptr()), static_cast<int*>(padded.data_ptr()), static_cast<int*>(ntiles.data_ptr()),
      static_cast<const int*>(ready.data_ptr()), round_state, static_cast<int>(num_slots),
      static_cast<long long>(timeout_sec * kAssumedClockHz));
  TVM_FFI_ICHECK(e == cudaSuccess) << "htd3_route_early launch: " << cudaGetErrorString(e);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(htd3_dispatch, htd3_dispatch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(htd3_route_early, htd3_route_early);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(htd3_combine, htd3_combine);
