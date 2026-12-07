// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// kmoe B2: the GLM-5.3 MoE router top-k on one warp per token, PDL-chained after the router GEMM.
//
// Bit for bit what vLLM c2cc003c's _moe_C.grouped_topk returns for n_group = topk_group = 1, sigmoid scoring with
// e_score_correction_bias, top-8, renormalize, routed_scaling_factor, the padding mask: csrc/moe/
// grouped_topk_kernels.cu single_group_topk::single_group_topk_block_kernel (the non-hierarchical branch: per-lane
// candidates expert = index * 32 + lane, reduce_topk::reduceTopK, write_outputs) with csrc/moe/moeTopKFuncs.cuh's
// 64-bit keys (twiddled score << 32 | 65535 - idx: ties go to the lower expert id). The device math is kmhead's port
// (glm53/kmhead frecv.cu head::topk_token), verified bit-identical on 1.67M served rows and adversarial unit cases.
// Built WITHOUT fast math (IEEE tanhf, as vLLM's _moe_C).
//
// PDL: the bias (a parameter) is read before griddepcontrol.wait; dependents are released at the start (the EP
// dispatch waits for this grid's completion in its own griddepcontrol.wait).

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace kmoetk {
namespace cg = cooperative_groups;
constexpr float kInvalidScore = -INFINITY;
constexpr int kWarps = 4;  // tokens per CTA

__device__ __forceinline__ float sigmoid_accurate(float x) { return 0.5f * tanhf(0.5f * x) + 0.5f; }

__device__ __forceinline__ void preprocess_score(float input, float bias, float& unbiased_score,
                                                 float& selection_score) {
  unbiased_score = 0.0F;
  selection_score = kInvalidScore;
  if (!isfinite(input) || !isfinite(bias)) return;
  float const unbiased = sigmoid_accurate(input);
  float const biased = unbiased + bias;
  unbiased_score = unbiased;
  selection_score = biased == 0.0F ? 0.0F : biased;
}

// cub::Traits<float>::TwiddleIn / TwiddleOut
__device__ __forceinline__ uint32_t twiddle_in(uint32_t key) {
  uint32_t const mask = (key & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return key ^ mask;
}
__device__ __forceinline__ uint32_t twiddle_out(uint32_t key) {
  uint32_t const mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return key ^ mask;
}

struct RedType {  // reduce_topk::TopKRedType<float>
  static constexpr int kMaxIdx = 65535;
  uint64_t compVal;
  __device__ __forceinline__ RedType() {}
  __device__ __forceinline__ RedType(float val, int32_t idx) {
    uint64_t compactTmp = twiddle_in(__float_as_uint(val));
    compVal = (compactTmp << 32) | (0xFFFF & (kMaxIdx - idx));
  }
  static __device__ __forceinline__ void unpack(float& value, int32_t& index, uint64_t cmp) {
    index = kMaxIdx - static_cast<int32_t>((cmp & 0xFFFF));
    value = __uint_as_float(twiddle_out(static_cast<uint32_t>(cmp >> 32)));
  }
  __device__ __forceinline__ uint64_t reduce() const {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t const hi = static_cast<uint32_t>(compVal >> 32);
    uint32_t const lo = static_cast<uint32_t>(compVal & 0xffffffffu);
    uint32_t maxHi;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(maxHi) : "r"(hi));
    uint32_t const loContrib = hi == maxHi ? lo : 0u;
    uint32_t maxLo;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(maxLo) : "r"(loContrib));
    return (static_cast<uint64_t>(maxHi) << 32) | static_cast<uint64_t>(maxLo);
#else
    uint64_t v = compVal;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      uint64_t const w = __shfl_xor_sync(0xffffffffu, v, o);
      v = w > v ? w : v;
    }
    return v;
#endif
  }
};

// reduce_topk::Sort<8> (power of two: bitonic, descending)
__device__ __forceinline__ void sort8(RedType* topK) {
#pragma unroll
  for (int k = 2; k <= 8; k *= 2) {
#pragma unroll
    for (int j = k / 2; j > 0; j /= 2) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int const ixj = i ^ j;
        if (ixj > i) {
          if ((i & k) == 0) {
            if (topK[i].compVal < topK[ixj].compVal) {
              uint64_t const tmp = topK[i].compVal;
              topK[i].compVal = topK[ixj].compVal;
              topK[ixj].compVal = tmp;
            }
          } else {
            if (topK[i].compVal > topK[ixj].compVal) {
              uint64_t const tmp = topK[i].compVal;
              topK[i].compVal = topK[ixj].compVal;
              topK[ixj].compVal = tmp;
            }
          }
        }
      }
    }
  }
}

// reduce_topk::reduceTopK<K, float, N = 8> (actualK = K)
template <int K>
__device__ __forceinline__ void reduce_topk8(float (&out)[K], int32_t (&outIdx)[K], float (&value)[8],
                                             int32_t (&idx)[8], float const minValue) {
  RedType topK[8];
#pragma unroll
  for (int nn = 0; nn < 8; ++nn) topK[nn] = RedType{value[nn], idx[nn]};
  sort8(topK);
  uint64_t packedMax{};
  for (int kk = 0; kk < K; ++kk) {
    bool const update = kk > 0 && packedMax == topK[0].compVal;
#pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
      topK[nn] = update && nn == 8 - 1 ? RedType{minValue, idx[nn]} : update ? topK[nn + 1] : topK[nn];
    }
    packedMax = topK[0].reduce();
    RedType::unpack(out[kk], outIdx[kk], packedMax);
  }
}

struct Params {
  float const* logits;        // [n, E] fp32
  float const* bias;          // [E] fp32
  uint8_t const* is_padding;  // [n] bool, or null
  float* w_out;               // [n, TOPK] fp32
  int32_t* ids_out;           // [n, TOPK] int32
  int n, E, renorm;
  float rsf;
};

template <int TOPK>
__global__ void __launch_bounds__(32 * kWarps) kmoeTopkKernel(Params const p) {
  static_assert(TOPK <= 8, "kmoe_topk: top-k up to 8");
  int const lane = threadIdx.x & 31;
  int const t = blockIdx.x * kWarps + (threadIdx.x >> 5);
  int const E = p.E;
  // the bias is a parameter: read it before waiting for the router GEMM
  float bias_c[8];
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    int32_t const expert = index * 32 + lane;
    bias_c[index] = expert < E ? p.bias[expert] : 0.0F;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (t >= p.n) return;
  float const* const lg = p.logits + static_cast<int64_t>(t) * E;
  float local_scores[8];
  int32_t local_indices[8];
  float lg_c[8];
  float unb_c[8];  // kmoe2 B2v2: each candidate's unbiased score stays in its owner lane's registers
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    int32_t const expert = index * 32 + lane;
    lg_c[index] = expert < E ? lg[expert] : 0.0F;
  }
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    int32_t const expert = index * 32 + lane;
    float unbiased = 0.0F, selection = kInvalidScore;
    if (expert < E) preprocess_score(lg_c[index], bias_c[index], unbiased, selection);
    local_scores[index] = selection;
    local_indices[index] = expert;
    unb_c[index] = unbiased;
  }
  float top_scores[TOPK];
  int32_t top_experts[TOPK];
  reduce_topk8<TOPK>(top_scores, top_experts, local_scores, local_indices, kInvalidScore);
  float lane_score = kInvalidScore;
  int32_t lane_expert = -1;
#pragma unroll
  for (int kk = 0; kk < TOPK; ++kk) {
    if (lane == kk) {
      lane_score = top_scores[kk];
      lane_expert = top_experts[kk];
    }
  }
  // unbiased_scores[lane_expert] of the block kernel: the same preprocess_score of the same (logit, bias) pair the
  // owner lane (lane_expert % 32, slot lane_expert / 32) already computed, fetched by shuffle instead of a dependent
  // global reload (kmoe2 B2v2; bit-identical).
  float lane_unbiased = 0.0F;
  {
    int const owner = lane_expert >= 0 ? (lane_expert & 31) : lane;
    int const slot = lane_expert >= 0 ? (lane_expert >> 5) : 0;
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      float const v = __shfl_sync(0xffffffffu, unb_c[index], owner);
      if (index == slot) lane_unbiased = v;
    }
    if (!(lane < TOPK && lane_expert >= 0 && lane_expert < E)) lane_unbiased = 0.0F;
  }
  // write_outputs
  bool const padded = p.is_padding && p.is_padding[t];
  bool const finite_selection = lane < TOPK && lane_score != kInvalidScore;
  lane_unbiased = finite_selection ? lane_unbiased : 0.0F;
  unsigned const finite_mask = __ballot_sync(0xffffffffu, finite_selection);
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  float const sum = cg::reduce(warp, lane_unbiased, cg::plus<float>{});
  float output = 0.0F;
  if (lane < TOPK) {
    if (finite_mask == 0) {
      if (p.renorm) output = 1.0F / static_cast<float>(TOPK);
    } else if (finite_selection) {
      float scale = p.rsf;
      if (p.renorm) scale /= sum + 1e-20F;
      output = lane_unbiased * scale;
    }
    p.w_out[static_cast<int64_t>(t) * TOPK + lane] = padded ? 0.0F : output;
    p.ids_out[static_cast<int64_t>(t) * TOPK + lane] = padded ? -1 : lane_expert;
  }
}

}  // namespace kmoetk

// logits [n, E] fp32 (row-contiguous), bias [E] fp32, is_padding [n] bool or none; w_out [n, K] fp32, ids_out
// [n, K] int32 (row-contiguous).
void kmoe_topk(TensorView logits, TensorView bias, Optional<TensorView> is_padding, TensorView w_out,
               TensorView ids_out, bool renorm, double rsf, bool pdl) {
  using namespace kmoetk;
  int64_t const n = logits.size(0);
  int64_t const E = logits.size(1);
  int64_t const K = w_out.size(1);
  TVM_FFI_ICHECK(logits.dtype() == dl_float32 && bias.dtype() == dl_float32 && w_out.dtype() == dl_float32 &&
                 ids_out.dtype() == dl_int32);
  TVM_FFI_ICHECK(E <= 256 && bias.size(0) == E) << "kmoe_topk: <= 256 experts";
  TVM_FFI_ICHECK(K == 8 || K == 6 || K == 4) << "kmoe_topk: unsupported top_k " << K;
  TVM_FFI_ICHECK(logits.stride(0) == E && w_out.stride(0) == K && ids_out.stride(0) == K &&
                 w_out.size(0) == n && ids_out.size(0) == n && ids_out.size(1) == K);
  if (n == 0) return;
  Params p{};
  p.logits = static_cast<float const*>(logits.data_ptr());
  p.bias = static_cast<float const*>(bias.data_ptr());
  p.is_padding = is_padding.has_value() ? static_cast<uint8_t const*>(is_padding.value().data_ptr()) : nullptr;
  p.w_out = static_cast<float*>(w_out.data_ptr());
  p.ids_out = static_cast<int32_t*>(ids_out.data_ptr());
  p.n = static_cast<int>(n);
  p.E = static_cast<int>(E);
  p.renorm = renorm ? 1 : 0;
  p.rsf = static_cast<float>(rsf);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>((n + kWarps - 1) / kWarps));
  cfg.blockDim = dim3(32 * kWarps);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = get_current_stream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaError_t err;
  switch (K) {
    case 8:
      err = cudaLaunchKernelEx(&cfg, kmoeTopkKernel<8>, p);
      break;
    case 6:
      err = cudaLaunchKernelEx(&cfg, kmoeTopkKernel<6>, p);
      break;
    default:
      err = cudaLaunchKernelEx(&cfg, kmoeTopkKernel<4>, p);
      break;
  }
  TVM_FFI_ICHECK(err == cudaSuccess) << "kmoe_topk launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kmoe_topk, kmoe_topk);
