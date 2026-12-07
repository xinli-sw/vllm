// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// pkern3 K3 exact glue pack for GLM-5.3 prefill (P) trays (VLLM_GLM53_PGLUE).
//
// N1 add3_rms_norm: the MoE layer's `shared + routed` add (torch BF16 add) folded into the next layer's fused
// residual add + RMSNorm, for prefill rows. Bit for bit what the stock pair computes:
//   t   = bf16(float(shared) + float(routed))                       (at::native CUDAFunctor_add<BFloat16>)
//   z   = t += residual  (bf16x2 __hadd2)  -> stored as the new residual
//   var = per-thread _f16Vec<BFloat16, 8>::sum_squares partials, cub::BlockReduce<float, 1024>
//   out = bf16(float(z) * rsqrtf(var / H + eps) * float(w))
// i.e. vLLM c2cc003c csrc/layernorm_kernels.cu fused_add_rms_norm_kernel<BFloat16, 8, true> with the same block
// size rule (num_tokens < 256 ? 1024 : 256 threads, capped at H) and the same reduction code, so the sum of squares is
// accumulated in the same order. Built WITHOUT fast math (IEEE division, as vLLM's _C).
//
// N2 rms_norm_fp4 (post-attention norm + the routed experts' NVFP4 input quant): the same fused add + RMSNorm, and
// the BF16 normed row is quantized to NVFP4 (16-element blocks, E4M3 scale factors, row-major SF layout) with the
// arithmetic of csrc/quantization/fp4/nvfp4_quant_kernels.cu cvt_fp16_to_fp4_sf_major<bf16, false>
// (cvt_warp_fp16_to_fp4, UE8M0_SF false).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cub/cub.cuh>
#include <cuda/std/functional>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace pglue {

struct alignas(16) BF8 {
  __nv_bfloat16 d[8];
};

// csrc/type_convert.cuh _f16Vec<BFloat16, 8>::sum_squares (width % 2 == 0 branch), verbatim arithmetic.
__device__ __forceinline__ float sum_squares8(const BF8& v) {
  float result = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float2 z = __bfloat1622float2(__nv_bfloat162{v.d[i], v.d[i + 1]});
    result += z.x * z.x + z.y * z.y;
  }
  return result;
}

// _f16Vec<BFloat16, 8>::operator+= (bf16x2 __hadd2 per pair).
__device__ __forceinline__ void add_inplace8(BF8& a, const BF8& b) {
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    __nv_bfloat162 temp{a.d[i], a.d[i + 1]};
    temp += __nv_bfloat162{b.d[i], b.d[i + 1]};
    a.d[i] = temp.x;
    a.d[i + 1] = temp.y;
  }
}

// at::native CUDAFunctor_add<BFloat16> with alpha 1: float sum, one round to BF16.
__device__ __forceinline__ BF8 torch_add8(const BF8& a, const BF8& b) {
  BF8 t;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    t.d[i] = __float2bfloat16(__bfloat162float(a.d[i]) + __bfloat162float(b.d[i]));
  }
  return t;
}

__global__ void __launch_bounds__(1024)
    add3_rms_norm_kernel(__nv_bfloat16* __restrict__ shared_io, const int64_t s_stride,
                         const __nv_bfloat16* __restrict__ routed, const int64_t r_stride,
                         __nv_bfloat16* __restrict__ residual, const int64_t res_stride,
                         const __nv_bfloat16* __restrict__ weight, const float epsilon, const int hidden_size) {
  const int vec_hidden_size = hidden_size / 8;
  __shared__ float s_variance;
  float variance = 0.0f;
  BF8* __restrict__ sh = reinterpret_cast<BF8*>(shared_io + blockIdx.x * s_stride);
  const BF8* __restrict__ ro = reinterpret_cast<const BF8*>(routed + blockIdx.x * r_stride);
  BF8* __restrict__ res = reinterpret_cast<BF8*>(residual + blockIdx.x * res_stride);
  const BF8* __restrict__ w8 = reinterpret_cast<const BF8*>(weight);

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    BF8 temp = torch_add8(sh[idx], ro[idx]);  // the materialized MoE output (stock: shared + routed)
    add_inplace8(temp, res[idx]);              // stock: temp = input_v[...]; temp += residual_v[...]
    variance += sum_squares8(temp);
    res[idx] = temp;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, cuda::std::plus<>{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    BF8 r = res[idx];
    BF8 w = w8[idx];
    BF8 o;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float x = __bfloat162float(r.d[j]);
      float wf = __bfloat162float(w.d[j]);
      o.d[j] = __float2bfloat16(x * s_variance * wf);
    }
    sh[idx] = o;
  }
}

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

inline int stock_block(int64_t num_tokens, int hidden_size) {
  // csrc/layernorm_kernels.cu fused_add_rms_norm (not batch-invariant): num_tokens < 256 ? 1024 : 256, capped at H.
  const int max_block_size = (num_tokens < 256) ? 1024 : 256;
  return hidden_size < max_block_size ? hidden_size : max_block_size;
}

}  // namespace pglue

// shared [T, H] bf16 (in: shared-expert output; out: the normed rows), routed [T, H] bf16, residual [T, H] bf16 (in/out),
// weight [H] bf16. Row strides multiples of 8, 16-byte aligned (the caller checks; stock falls back to width 0 there).
void pglue_add3_rms_norm(TensorView shared, TensorView routed, TensorView residual, TensorView weight, double eps) {
  using namespace pglue;
  TVM_FFI_ICHECK(shared.dtype() == dl_bfloat16 && routed.dtype() == dl_bfloat16 && residual.dtype() == dl_bfloat16 &&
                 weight.dtype() == dl_bfloat16);
  TVM_FFI_ICHECK(shared.ndim() == 2 && routed.ndim() == 2 && residual.ndim() == 2 && weight.ndim() == 1);
  const int64_t T = shared.size(0);
  const int64_t H = shared.size(1);
  TVM_FFI_ICHECK(routed.size(0) == T && residual.size(0) == T && routed.size(1) == H && residual.size(1) == H &&
                 weight.size(0) == H);
  TVM_FFI_ICHECK(shared.stride(1) == 1 && routed.stride(1) == 1 && residual.stride(1) == 1);
  TVM_FFI_ICHECK(H % 8 == 0 && shared.stride(0) % 8 == 0 && routed.stride(0) % 8 == 0 && residual.stride(0) % 8 == 0);
  TVM_FFI_ICHECK(aligned16(shared.data_ptr()) && aligned16(routed.data_ptr()) && aligned16(residual.data_ptr()) &&
                 aligned16(weight.data_ptr()));
  if (T == 0) return;
  dim3 grid(static_cast<unsigned>(T));
  dim3 block(stock_block(T, static_cast<int>(H)));
  add3_rms_norm_kernel<<<grid, block, 0, get_current_stream()>>>(
      static_cast<__nv_bfloat16*>(shared.data_ptr()), shared.stride(0),
      static_cast<const __nv_bfloat16*>(routed.data_ptr()), routed.stride(0),
      static_cast<__nv_bfloat16*>(residual.data_ptr()), residual.stride(0),
      static_cast<const __nv_bfloat16*>(weight.data_ptr()), static_cast<float>(eps), static_cast<int>(H));
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "pglue_add3_rms_norm launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pglue_add3_rms_norm, pglue_add3_rms_norm);

// ------------------------------------------------------------------------------------------------------------------
// N2 add_rms_norm_fp4: the post-attention fused_add_rms_norm (first pass and reduction verbatim from the stock
// kernel: temp = input + residual by __hadd2, sum_squares partials, cub::BlockReduce<float, 1024>) whose second pass
// also quantizes the BF16 normed row to NVFP4 for the routed experts, with the arithmetic of
// cvt_fp16_to_fp4_sf_major<bf16, false> / cvt_warp_fp16_to_fp4 (UE8M0_SF false) on the stored BF16 values:
//   vecMax = bf16 max |x| over the 16-element block (__habs2 / __hmax2, the pair partner by __shfl_xor 1)
//   sf     = e4m3(gs * (vecMax * rcp.approx.ftz(6)));   outScale = sf ? rcp.approx.ftz(sf * rcp.approx.ftz(gs)) : 0
//   q      = cvt.rn.satfinite.e2m1x2(x * outScale)      (low nibble = even element)
// The stock norm's thread -> 8-element-vector mapping already pairs lanes (t, t ^ 1) on one 16-element block (the
// stride is the block size, even), which is the stock quant's 8-elements-per-thread layout.
namespace pglue {

__device__ __forceinline__ float rcp_approx_ftz(float a) {
  float b;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(a));
  return b;
}

__device__ __forceinline__ uint32_t e2m1x8(const float (&v)[8]) {
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 byte0;\n"
      ".reg .b8 byte1;\n"
      ".reg .b8 byte2;\n"
      ".reg .b8 byte3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
      "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
      "}"
      : "=r"(val)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return val;
}

__global__ void __launch_bounds__(1024)
    add_rms_norm_fp4_kernel(__nv_bfloat16* __restrict__ input, const int64_t in_stride,
                            __nv_bfloat16* __restrict__ residual, const int64_t res_stride,
                            const __nv_bfloat16* __restrict__ weight, const float epsilon, const int hidden_size,
                            const float* __restrict__ gscale, uint32_t* __restrict__ fp4_out,
                            uint8_t* __restrict__ sf_out) {
  const int vec_hidden_size = hidden_size / 8;
  __shared__ float s_variance;
  float variance = 0.0f;
  BF8* __restrict__ in = reinterpret_cast<BF8*>(input + blockIdx.x * in_stride);
  BF8* __restrict__ res = reinterpret_cast<BF8*>(residual + blockIdx.x * res_stride);
  const BF8* __restrict__ w8 = reinterpret_cast<const BF8*>(weight);

  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    BF8 temp = in[idx];         // stock: temp = input_v[strided_id]
    add_inplace8(temp, res[idx]);  //        temp += residual_v[id]
    variance += sum_squares8(temp);
    res[idx] = temp;
  }

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, cuda::std::plus<>{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  const float gs = gscale[0];
  const float rcp6 = rcp_approx_ftz(6.0f);
  uint32_t* __restrict__ q = fp4_out + static_cast<int64_t>(blockIdx.x) * vec_hidden_size;
  uint8_t* __restrict__ sf = sf_out + static_cast<int64_t>(blockIdx.x) * (hidden_size / 16);
  // Uniform trip count so both lanes of every pair reach the shuffle (vec_hidden_size is even: a pair is valid
  // together or not at all).
  for (int base = 0; base < vec_hidden_size; base += blockDim.x) {
    const int idx = base + threadIdx.x;
    const bool valid = idx < vec_hidden_size;
    BF8 o;
    if (valid) {
      BF8 r = res[idx];
      BF8 w = w8[idx];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(r.d[j]);
        float wf = __bfloat162float(w.d[j]);
        o.d[j] = __float2bfloat16(x * s_variance * wf);
      }
      in[idx] = o;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) o.d[j] = __float2bfloat16(0.0f);
    }
    __nv_bfloat162 m = __habs2(__nv_bfloat162{o.d[0], o.d[1]});
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      m = __hmax2(m, __habs2(__nv_bfloat162{o.d[2 * i], o.d[2 * i + 1]}));
    }
    m = __hmax2(__shfl_xor_sync(0xffffffffu, m, 1), m);
    const float vecMax = __bfloat162float(__hmax(m.x, m.y));
    float sfv = __fmul_rn(gs, __fmul_rn(vecMax, rcp6));
    const __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(sfv);
    sfv = float(sf8);
    const float outScale = sfv != 0.0f ? rcp_approx_ftz(__fmul_rn(sfv, rcp_approx_ftz(gs))) : 0.0f;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __fmul_rn(__bfloat162float(o.d[j]), outScale);
    const uint32_t packed = e2m1x8(v);
    if (valid) {
      q[idx] = packed;
      if ((threadIdx.x & 1) == 0) sf[idx >> 1] = reinterpret_cast<const uint8_t&>(sf8);
    }
  }
}

}  // namespace pglue

// input [T, H] bf16 (in: the o_proj output; out: the normed rows), residual [T, H] bf16 (in/out), weight [H] bf16,
// gscale [>=1] fp32 (the routed experts' a1_gscale), fp4_out [T, H/2] 8-bit contiguous, sf_out [T, H/16] 8-bit
// contiguous (scaled_fp4_quant's non-swizzled outputs).
void pglue_add_rms_norm_fp4(TensorView input, TensorView residual, TensorView weight, double eps, TensorView gscale,
                            TensorView fp4_out, TensorView sf_out) {
  using namespace pglue;
  TVM_FFI_ICHECK(input.dtype() == dl_bfloat16 && residual.dtype() == dl_bfloat16 && weight.dtype() == dl_bfloat16 &&
                 gscale.dtype() == dl_float32);
  TVM_FFI_ICHECK(input.ndim() == 2 && residual.ndim() == 2 && weight.ndim() == 1 && fp4_out.ndim() == 2 &&
                 sf_out.ndim() == 2);
  const int64_t T = input.size(0);
  const int64_t H = input.size(1);
  TVM_FFI_ICHECK(residual.size(0) == T && residual.size(1) == H && weight.size(0) == H);
  TVM_FFI_ICHECK(fp4_out.dtype().bits == 8 && sf_out.dtype().bits == 8 && fp4_out.size(0) == T &&
                 fp4_out.size(1) == H / 2 && sf_out.size(0) == T && sf_out.size(1) == H / 16 &&
                 fp4_out.stride(1) == 1 && sf_out.stride(1) == 1 && fp4_out.stride(0) == H / 2 &&
                 sf_out.stride(0) == H / 16);
  TVM_FFI_ICHECK(input.stride(1) == 1 && residual.stride(1) == 1 && weight.stride(0) == 1);
  TVM_FFI_ICHECK(H % 16 == 0 && input.stride(0) % 8 == 0 && residual.stride(0) % 8 == 0);
  TVM_FFI_ICHECK(aligned16(input.data_ptr()) && aligned16(residual.data_ptr()) && aligned16(weight.data_ptr()) &&
                 (reinterpret_cast<uintptr_t>(fp4_out.data_ptr()) & 3) == 0);
  if (T == 0) return;
  dim3 grid(static_cast<unsigned>(T));
  dim3 block(stock_block(T, static_cast<int>(H)));
  add_rms_norm_fp4_kernel<<<grid, block, 0, get_current_stream()>>>(
      static_cast<__nv_bfloat16*>(input.data_ptr()), input.stride(0),
      static_cast<__nv_bfloat16*>(residual.data_ptr()), residual.stride(0),
      static_cast<const __nv_bfloat16*>(weight.data_ptr()), static_cast<float>(eps), static_cast<int>(H),
      static_cast<const float*>(gscale.data_ptr()), static_cast<uint32_t*>(fp4_out.data_ptr()),
      static_cast<uint8_t*>(sf_out.data_ptr()));
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "pglue_add_rms_norm_fp4 launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pglue_add_rms_norm_fp4, pglue_add_rms_norm_fp4);

// ------------------------------------------------------------------------------------------------------------------
// Q1 rope_pack: fused_q_cutedsl's per-element work for PREFILL rows minus the NoPE pack (which the W_UK GEMM epilogue
// writes): mqa[t, h, 512 + 2p : 514 + 2p] = e4m3x2(rope pair p of q_pe[t, h] * (1 / q_scale)), and on indexer layers
// the indexer query (RoPE + per-head power-of-2 scale + E4M3) and its scaled head weights. The arithmetic is
// fused_q's as compiled (gemm4 diag_rope: a*c - b*s -> fma(a, c, -(b*s)), a*c + b*s -> fma(a, c, b*s); the indexer's
// non-interleaved second sum -> fma(a0, s, a1*c)), spelled with _rn intrinsics so nvcc cannot re-contract it; E4M3 via
// cvt.rn.satfinite.e4m3x2.f32 (low byte = first element). Work units are 8-element chunks (16-byte loads), so the
// launch is bandwidth- rather than CTA-count-bound (fused_q runs one warp per head).
namespace pglue {

template <typename T>
__device__ __forceinline__ float tof(T x);
template <>
__device__ __forceinline__ float tof<float>(float x) { return x; }
template <>
__device__ __forceinline__ float tof<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}

struct RopeParams {
  const int64_t* positions;
  const __nv_bfloat16* q_pe;  // [T, H, 64]
  int64_t qpe_s0, qpe_s1;
  const void* rope;  // [max_pos, 64]: cos 0:32, sin 32:64
  int64_t rope_s0;
  const float* q_scale;
  uint8_t* mqa;  // [T, H, 576]
  int64_t mqa_s0, mqa_s1;
  int64_t T;
  int H;
  // indexer (optional)
  const __nv_bfloat16* idx_q;  // [T, NI, 128]
  int64_t iq_s0, iq_s1;
  const void* idx_rope;
  int64_t irope_s0;
  const void* idx_w;  // [T, NI] bf16 or fp32
  int64_t iw_s0;
  uint8_t* idx_q_fp8;  // [T, NI, 128]
  int64_t iq8_s0, iq8_s1;
  float* idx_w_out;  // [T, NI]
  int64_t iwo_s0;
  int NI;
  float weight_scale;
};

// one thread per (token, head, 8-element chunk) of the MQA q_pe; 8 chunks per head
template <typename RopeT>
__global__ void __launch_bounds__(256) rope_mqa_kernel(const RopeParams p) {
  const float inv_scale = 1.0f / p.q_scale[0];
  const int64_t total = p.T * p.H * 8;
  for (int64_t u = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; u < total; u += (int64_t)gridDim.x * blockDim.x) {
    const int64_t t = u / (p.H * 8);
    const int rem = static_cast<int>(u - t * p.H * 8);
    const int h = rem >> 3;
    const int c = rem & 7;
    const int64_t pos = p.positions[t];
    const uint4 raw = *reinterpret_cast<const uint4*>(p.q_pe + t * p.qpe_s0 + h * p.qpe_s1 + 8 * c);
    const __nv_bfloat16* q = reinterpret_cast<const __nv_bfloat16*>(&raw);
    const RopeT* rc = reinterpret_cast<const RopeT*>(p.rope) + pos * p.rope_s0;
    uint16_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int pr = 4 * c + i;  // pair index: elements 2pr, 2pr + 1; cos[pr], sin[pr]
      const float q0 = __bfloat162float(q[2 * i]);
      const float q1 = __bfloat162float(q[2 * i + 1]);
      const float cs = tof<RopeT>(rc[pr]);
      const float sn = tof<RopeT>(rc[32 + pr]);
      const float r0 = __fmul_rn(__fmaf_rn(q0, cs, -__fmul_rn(q1, sn)), inv_scale);
      const float r1 = __fmul_rn(__fmaf_rn(q1, cs, __fmul_rn(q0, sn)), inv_scale);
      out[i] = e4m3x2(r0, r1);
    }
    uint2 st;
    st.x = static_cast<uint32_t>(out[0]) | (static_cast<uint32_t>(out[1]) << 16);
    st.y = static_cast<uint32_t>(out[2]) | (static_cast<uint32_t>(out[3]) << 16);
    *reinterpret_cast<uint2*>(p.mqa + t * p.mqa_s0 + h * p.mqa_s1 + 512 + 8 * c) = st;
  }
}

// 16 lanes per (token, indexer head): lanes 0-7 the RoPE part (interleaved: elements 8l..8l+7; else 4l..4l+3 and
// 32+4l..32+4l+3, as fused_q's sublanes), lanes 8-15 the NoPE part 64+8(l-8)..; amax over the 16 lanes (order-free).
template <typename RopeT, typename WT, bool kInterleave>
__global__ void __launch_bounds__(256) rope_idx_kernel(const RopeParams p) {
  const int64_t total = p.T * p.NI * 16;
  for (int64_t u = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; u < total; u += (int64_t)gridDim.x * blockDim.x) {
    const int64_t t = u / (p.NI * 16);
    const int rem = static_cast<int>(u - t * p.NI * 16);
    const int h = rem >> 4;
    const int l = rem & 15;
    const int64_t pos = p.positions[t];
    const __nv_bfloat16* row = p.idx_q + t * p.iq_s0 + h * p.iq_s1;
    float v[8];
    if (l < 8) {
      const RopeT* rc = reinterpret_cast<const RopeT*>(p.idx_rope) + pos * p.irope_s0;
      if constexpr (kInterleave) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + 8 * l);
        const __nv_bfloat16* q = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = __bfloat162float(q[2 * i]);
          const float a1 = __bfloat162float(q[2 * i + 1]);
          const float cs = tof<RopeT>(rc[4 * l + i]);
          const float sn = tof<RopeT>(rc[32 + 4 * l + i]);
          v[2 * i] = __fmaf_rn(a0, cs, -__fmul_rn(a1, sn));
          v[2 * i + 1] = __fmaf_rn(a1, cs, __fmul_rn(a0, sn));
        }
      } else {
        const uint2 r0 = *reinterpret_cast<const uint2*>(row + 4 * l);
        const uint2 r1 = *reinterpret_cast<const uint2*>(row + 32 + 4 * l);
        const __nv_bfloat16* qa = reinterpret_cast<const __nv_bfloat16*>(&r0);
        const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&r1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a0 = __bfloat162float(qa[i]);
          const float a1 = __bfloat162float(qb[i]);
          const float cs = tof<RopeT>(rc[4 * l + i]);
          const float sn = tof<RopeT>(rc[32 + 4 * l + i]);
          v[i] = __fmaf_rn(a0, cs, -__fmul_rn(a1, sn));
          v[4 + i] = __fmaf_rn(a0, sn, __fmul_rn(a1, cs));
        }
      }
    } else {
      const uint4 raw = *reinterpret_cast<const uint4*>(row + 64 + 8 * (l - 8));
      const __nv_bfloat16* q = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(q[i]);
    }
    float amax = 1e-4f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    // exp2(ceil(log2(amax / 448))) by bit manipulation, as fused_q
    const float s0 = __fmul_rn(amax, 1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(s0);
    const uint32_t exp_bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    const float scale = __uint_as_float(exp_bits);
    const float inv = __uint_as_float(0x7F000000u - exp_bits);
    uint16_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = e4m3x2(__fmul_rn(v[2 * i], inv), __fmul_rn(v[2 * i + 1], inv));
    uint8_t* orow = p.idx_q_fp8 + t * p.iq8_s0 + h * p.iq8_s1;
    if (l >= 8 || kInterleave) {
      uint2 st;
      st.x = static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16);
      st.y = static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16);
      const int off = (l >= 8) ? 64 + 8 * (l - 8) : 8 * l;
      *reinterpret_cast<uint2*>(orow + off) = st;
    } else {
      *reinterpret_cast<uint32_t*>(orow + 4 * l) = static_cast<uint32_t>(o[0]) | (static_cast<uint32_t>(o[1]) << 16);
      *reinterpret_cast<uint32_t*>(orow + 32 + 4 * l) =
          static_cast<uint32_t>(o[2]) | (static_cast<uint32_t>(o[3]) << 16);
    }
    if (l == 0) {
      const float w = tof<WT>(reinterpret_cast<const WT*>(p.idx_w)[t * p.iw_s0 + h]);
      p.idx_w_out[t * p.iwo_s0 + h] = __fmul_rn(__fmul_rn(w, scale), p.weight_scale);
    }
  }
}

inline int grid_for(int64_t units, int sms) {
  const int64_t blocks = (units + 255) / 256;
  const int64_t cap = static_cast<int64_t>(sms) * 8;
  return static_cast<int>(blocks < cap ? blocks : cap);
}

}  // namespace pglue

// positions [T] int64, q_pe [T, H, 64] bf16 (unit inner stride; 16-byte aligned rows), rope [max_pos, 64] fp32/bf16,
// q_scale [1] fp32, mqa [T, H, 576] fp8 (as uint8 view); indexer tensors optional (all or none).
void pglue_rope_pack(TensorView positions, TensorView q_pe, TensorView rope, TensorView q_scale, TensorView mqa,
                     Optional<TensorView> idx_q, Optional<TensorView> idx_rope, Optional<TensorView> idx_w,
                     Optional<TensorView> idx_q_fp8, Optional<TensorView> idx_w_out, double weight_scale,
                     bool interleave, int64_t sms) {
  using namespace pglue;
  TVM_FFI_ICHECK(positions.dtype() == dl_int64 && q_pe.dtype() == dl_bfloat16 && q_scale.dtype() == dl_float32);
  TVM_FFI_ICHECK(q_pe.ndim() == 3 && q_pe.size(2) == 64 && q_pe.stride(2) == 1 && q_pe.stride(1) % 8 == 0 &&
                 q_pe.stride(0) % 8 == 0 && aligned16(q_pe.data_ptr()));
  TVM_FFI_ICHECK(mqa.ndim() == 3 && mqa.size(2) == 576 && mqa.stride(2) == 1 && mqa.stride(1) % 8 == 0);
  TVM_FFI_ICHECK(rope.ndim() == 2 && rope.size(1) == 64 && rope.stride(1) == 1);
  const bool rope_f32 = rope.dtype() == dl_float32;
  TVM_FFI_ICHECK(rope_f32 || rope.dtype() == dl_bfloat16);
  RopeParams p{};
  p.positions = static_cast<const int64_t*>(positions.data_ptr());
  p.q_pe = static_cast<const __nv_bfloat16*>(q_pe.data_ptr());
  p.qpe_s0 = q_pe.stride(0);
  p.qpe_s1 = q_pe.stride(1);
  p.rope = rope.data_ptr();
  p.rope_s0 = rope.stride(0);
  p.q_scale = static_cast<const float*>(q_scale.data_ptr());
  p.mqa = static_cast<uint8_t*>(mqa.data_ptr());
  p.mqa_s0 = mqa.stride(0);
  p.mqa_s1 = mqa.stride(1);
  p.T = q_pe.size(0);
  p.H = static_cast<int>(q_pe.size(1));
  p.weight_scale = static_cast<float>(weight_scale);
  if (p.T == 0) return;
  cudaStream_t stream = get_current_stream();
  const int s = static_cast<int>(sms);
  const int64_t mqa_units = p.T * p.H * 8;
  if (rope_f32) {
    rope_mqa_kernel<float><<<grid_for(mqa_units, s), 256, 0, stream>>>(p);
  } else {
    rope_mqa_kernel<__nv_bfloat16><<<grid_for(mqa_units, s), 256, 0, stream>>>(p);
  }
  if (idx_q.has_value()) {
    TensorView iq = idx_q.value(), ir = idx_rope.value(), iw = idx_w.value(), i8 = idx_q_fp8.value(),
               iwo = idx_w_out.value();
    TVM_FFI_ICHECK(iq.dtype() == dl_bfloat16 && iq.ndim() == 3 && iq.size(2) == 128 && iq.stride(2) == 1 &&
                   iq.stride(1) % 8 == 0 && iq.stride(0) % 8 == 0 && aligned16(iq.data_ptr()));
    TVM_FFI_ICHECK(i8.ndim() == 3 && i8.size(2) == 128 && i8.stride(2) == 1 && i8.stride(1) % 8 == 0);
    TVM_FFI_ICHECK(iwo.dtype() == dl_float32 && iw.ndim() == 2 && iwo.ndim() == 2 && iw.stride(1) == 1 &&
                   iwo.stride(1) == 1);
    TVM_FFI_ICHECK(ir.ndim() == 2 && ir.size(1) == 64 && ir.stride(1) == 1);
    p.idx_q = static_cast<const __nv_bfloat16*>(iq.data_ptr());
    p.iq_s0 = iq.stride(0);
    p.iq_s1 = iq.stride(1);
    p.idx_rope = ir.data_ptr();
    p.irope_s0 = ir.stride(0);
    p.idx_w = iw.data_ptr();
    p.iw_s0 = iw.stride(0);
    p.idx_q_fp8 = static_cast<uint8_t*>(i8.data_ptr());
    p.iq8_s0 = i8.stride(0);
    p.iq8_s1 = i8.stride(1);
    p.idx_w_out = static_cast<float*>(iwo.data_ptr());
    p.iwo_s0 = iwo.stride(0);
    p.NI = static_cast<int>(iq.size(1));
    TVM_FFI_ICHECK(p.NI % 2 == 0) << "pglue_rope_pack: an even number of indexer heads (warp-aligned lane groups)";
    const int64_t units = p.T * p.NI * 16;
    const bool ir_f32 = ir.dtype() == dl_float32;
    const bool w_f32 = iw.dtype() == dl_float32;
    TVM_FFI_ICHECK((ir_f32 || ir.dtype() == dl_bfloat16) && (w_f32 || iw.dtype() == dl_bfloat16));
    const int gb = grid_for(units, s);
#define PGLUE_IDX(RT, WTY)                                                     \
  if (interleave)                                                              \
    rope_idx_kernel<RT, WTY, true><<<gb, 256, 0, stream>>>(p);                 \
  else                                                                         \
    rope_idx_kernel<RT, WTY, false><<<gb, 256, 0, stream>>>(p);
    if (ir_f32 && w_f32) {
      PGLUE_IDX(float, float)
    } else if (ir_f32) {
      PGLUE_IDX(float, __nv_bfloat16)
    } else if (w_f32) {
      PGLUE_IDX(__nv_bfloat16, float)
    } else {
      PGLUE_IDX(__nv_bfloat16, __nv_bfloat16)
    }
#undef PGLUE_IDX
  }
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "pglue_rope_pack launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pglue_rope_pack, pglue_rope_pack);
