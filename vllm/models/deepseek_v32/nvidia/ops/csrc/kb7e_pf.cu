// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// kb7e (B7 step e1h): a paced L2 prefetch of the CuTe FC1's first-wave weight tiles, issued from a side stream while
// the EP dispatch runs, so part of FC1's weight stream comes from L2 instead of HBM. It moves no data the GEMM reads
// (cp.async.bulk.prefetch.L2 is a cache hint: Q1 by construction).
//
// Why paced and spread over a few small CTAs (kb7e pfbench, GB300, 2026-11-26):
//   - one SM issues bulk prefetch at <= ~266 GB/s (16-32 KB chunks; 74 GB/s with 4 KB chunks), so the dispatch's
//     single early-routing CTA can move only ~1.3 MB in its ~5 us;
//   - PACED prefetch (<= 2 TB/s from 16 CTAs) adds +1..+3% to an L2-hit poll chain on top of a gate_up-like TMA
//     stream (which itself costs +40%); unpaced bursts cost +14% (p90 +46%), and a 152-CTA flood is catastrophic
//     (kmoe pollbench), so the rate is the control;
//   - prefetched lines land fully and survive a concurrent 50 MB TMA stream.
//
// Work list (FC1's first-wave consumption order under kwsfc mmaj: m-tile-major over the routed tiles): for m-tile m in
// [m_first, m_first + m_tiles), for local expert e: the (e, m) weight tile (128 rows x H/2 bytes, contiguous in
// w1 [E, 2I, H/2]) then its scale tile (128 rows x H/16 bytes, contiguous in the 128x4-swizzled w1_sf [E, 2I, H/16]).
// Whole tiles go round-robin to the CTAs (m-tile-major, so all CTAs work on m-tile m_first first); one thread per CTA
// issues its tiles' `chunk`-byte pieces in address order, piece i no earlier than i * cyc cycles after its start, and
// stops issuing `budget_ns` after its start (the CTAs must be gone before FC1's whole-SM CTAs need their SMs).

#include <cuda_runtime.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace {

__device__ __forceinline__ unsigned long long kb7e_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void __launch_bounds__(32, 1)
    kb7e_pf_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sf, long long w_es, long long sf_es,
                   long long w_tb, long long sf_tb, int n_exp, int m_first, int m_tiles, int chunk, long long cyc,
                   long long budget_ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (threadIdx.x != 0) return;
  // Whole tiles per CTA (tile = (m - m_first) * n_exp + e; CTA b takes tiles b, b + gridDim.x, ...), each tile's
  // chunks in address order: a CTA stays inside one weight run and one scale run at a time. Spreading consecutive
  // chunks over experts (12.6 MB apart) capped a CTA at ~50-60 GB/s (TLB misses in the TMA unit, unit test 23:30).
  const int cw = static_cast<int>(w_tb / chunk), cs = static_cast<int>(sf_tb / chunk);
  const int tiles = m_tiles * n_exp;
  const unsigned long long t0 = kb7e_gtime();
  const long long c0 = clock64();
  int i = 0;
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int mt = tile / n_exp;
    const int e = tile - mt * n_exp;
    const long long m = m_first + mt;
    const uint8_t* const pw = w + e * w_es + m * w_tb;
    const uint8_t* const ps = sf + e * sf_es + m * sf_tb;
    for (int c = 0; c < cw + cs; ++c, ++i) {
      if (cyc > 0) {
        const long long target = c0 + i * cyc;
        while (clock64() < target) {
        }
      }
      if (budget_ns > 0 && (i & 3) == 0 && static_cast<long long>(kb7e_gtime() - t0) > budget_ns) return;
      const uint8_t* p = c < cw ? pw + static_cast<long long>(c) * chunk : ps + static_cast<long long>(c - cw) * chunk;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(chunk) : "memory");
    }
  }
#endif
}

}  // namespace

// w1 [E, rows, row_bytes] 1-byte contiguous (NVFP4 codes); w1_sf [E, rows, sf_row_bytes] 1-byte contiguous (the
// 128x4-swizzled block scales: a 128-row block's scales are one contiguous run of 128 * sf_row_bytes bytes).
// Prefetches m-tiles [m_first, m_first + m_tiles) of every expert (128-row tiles), `ctas` CTAs, `chunk` bytes per
// instruction, `cyc` cycles between one CTA's chunks (0 = unpaced), `budget_ns` issue window (0 = none).
void kb7e_pf(TensorView w1, TensorView w1_sf, int64_t m_first, int64_t m_tiles, int64_t ctas, int64_t chunk,
             int64_t cyc, int64_t budget_ns) {
  TVM_FFI_ICHECK(w1.ndim() == 3 && w1_sf.ndim() == 3) << "kb7e_pf: w1 / w1_sf must be [E, rows, bytes]";
  TVM_FFI_ICHECK(get_element_size(w1) == 1 && get_element_size(w1_sf) == 1) << "kb7e_pf: 1-byte tensors";
  int64_t const E = w1.size(0), rows = w1.size(1), row_b = w1.size(2);
  int64_t const sf_row_b = w1_sf.size(2);
  TVM_FFI_ICHECK(w1_sf.size(0) == E && w1_sf.size(1) == rows) << "kb7e_pf: w1_sf shape mismatch";
  TVM_FFI_ICHECK(w1.stride(2) == 1 && w1.stride(1) == row_b && w1.stride(0) == rows * row_b)
      << "kb7e_pf: w1 must be contiguous";
  TVM_FFI_ICHECK(w1_sf.stride(2) == 1 && w1_sf.stride(1) == sf_row_b && w1_sf.stride(0) == rows * sf_row_b)
      << "kb7e_pf: w1_sf must be contiguous";
  TVM_FFI_ICHECK(rows % 128 == 0) << "kb7e_pf: rows must be a multiple of 128";
  TVM_FFI_ICHECK(chunk >= 16 && chunk % 16 == 0) << "kb7e_pf: chunk must be a positive multiple of 16";
  int64_t const w_tb = 128 * row_b, sf_tb = 128 * sf_row_b;
  TVM_FFI_ICHECK(w_tb % chunk == 0 && sf_tb % chunk == 0)
      << "kb7e_pf: chunk " << chunk << " must divide the tile sizes " << w_tb << " / " << sf_tb;
  TVM_FFI_ICHECK(m_first >= 0 && m_tiles >= 0 && (m_first + m_tiles) * 128 <= rows) << "kb7e_pf: m-tiles out of range";
  TVM_FFI_ICHECK(ctas >= 1 && ctas <= 1024 && cyc >= 0 && budget_ns >= 0);
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(w1.data_ptr()) % 16 == 0 &&
                 reinterpret_cast<uintptr_t>(w1_sf.data_ptr()) % 16 == 0)
      << "kb7e_pf: 16-byte aligned bases";
  if (m_tiles == 0 || E == 0) return;
  kb7e_pf_kernel<<<static_cast<int>(ctas), 32, 0, get_current_stream()>>>(
      static_cast<const uint8_t*>(w1.data_ptr()), static_cast<const uint8_t*>(w1_sf.data_ptr()), rows * row_b,
      rows * sf_row_b, w_tb, sf_tb, static_cast<int>(E), static_cast<int>(m_first), static_cast<int>(m_tiles),
      static_cast<int>(chunk), static_cast<long long>(cyc), static_cast<long long>(budget_ns));
  cudaError_t const err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "kb7e_pf launch failed: " << cudaGetErrorString(err);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kb7e_pf, kb7e_pf);
