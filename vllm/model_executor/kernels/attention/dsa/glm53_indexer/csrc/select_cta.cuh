// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CTA-cooperative exact top-K of one row's gated candidates (the 256 math
// threads of the persistent kernel, synchronised with the kBarSelect named
// barrier), replacing the one-warp-per-row selection: 24-bit score codes
// (the stock gated path's ranking) by an 8+8+8-bit radix select, then the
// codes equal to the K-th code taken lowest key first (deterministic sets).
// Writes absolute key indices (the caller's make_relative converts them).
#pragma once
#include <cutlass/arch/barrier.h>

#include <cstdint>

#include "candidates.cuh"
#include "common.cuh"
#include "constants.h"

namespace fused_mqa_topk::selection {

constexpr uint32_t kCtaSelScalars = 8;  // scratch words before the codes

__device__ __forceinline__ void cta_sel_sync() {
  asm volatile("" ::: "memory");
  cutlass::arch::NamedBarrier(kMathThreads, kBarSelect).sync();
  asm volatile("" ::: "memory");
}

// scratch: >= 256 + kCtaSelScalars + count words of shared memory.
// Requires topk <= count <= kCandidatesPerRow.
__device__ __noinline__ inline void select_row_cta(
    uint32_t* scratch, uint32_t count, const uint16_t* __restrict__ values,
    const int32_t* __restrict__ packed, int32_t* __restrict__ out, uint32_t topk,
    uint32_t tid) {
  uint32_t* hist = scratch;
  volatile uint32_t* sc = scratch + 256;  // [0] bin, [1] above, [2] pos, [3] tpos, [4] n_eq
  uint32_t* codes = scratch + 256 + kCtaSelScalars;
  const uint32_t n = count;
  for (uint32_t j = tid; j < n; j += kMathThreads)
    codes[j] = candidate_load_score_code(__ldcg(values + j), __ldcg(packed + j));
  uint32_t prefix = 0, pmask = 0, rank = topk;
#pragma unroll 1
  for (int shift = 16; shift >= 0; shift -= 8) {
    hist[tid] = 0;  // kMathThreads == 256 bins
    cta_sel_sync();
    for (uint32_t j = tid; j < n; j += kMathThreads) {
      const uint32_t cd = codes[j];
      if ((cd & pmask) == prefix) atomicAdd(&hist[(cd >> shift) & 255u], 1u);
    }
    cta_sel_sync();
    if (tid < 32) {
      uint32_t sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += hist[255 - 8 * tid - i];
      uint32_t incl = sum;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const uint32_t v = __shfl_up_sync(kFullMask, incl, d);
        if (tid >= uint32_t(d)) incl += v;
      }
      const uint32_t w = __ffs(__ballot_sync(kFullMask, incl >= rank)) - 1;
      if (tid == w) {
        uint32_t acc = incl - sum;
        for (int i = 0; i < 8; ++i) {
          const uint32_t bin = 255 - 8 * tid - i, h = hist[bin];
          if (acc + h >= rank) {
            sc[0] = bin;
            sc[1] = acc;
            break;
          }
          acc += h;
        }
      }
    }
    cta_sel_sync();
    rank -= sc[1];
    prefix |= sc[0] << shift;
    pmask |= 255u << shift;
    cta_sel_sync();
  }
  const uint32_t T = prefix;
  // ties: how many codes equal T
  uint32_t neq = 0;
  for (uint32_t j = tid; j < n; j += kMathThreads) neq += codes[j] == T;
  neq = __reduce_add_sync(kFullMask, neq);
  if (tid == 0) sc[4] = 0;
  cta_sel_sync();
  if ((tid & 31) == 0) atomicAdd(const_cast<uint32_t*>(sc + 4), neq);
  cta_sel_sync();
  const bool all_ties = sc[4] == rank;
  uint32_t kthr = 0xffffffffu, kprefix = 0, kmask = 0, krank = rank;
  if (!all_ties) {
    // the krank-th smallest key among the ties (20-bit keys: 8 + 8 + 4 bits)
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
      const int shift = p == 0 ? 12 : (p == 1 ? 4 : 0);
      const uint32_t wmask = p == 2 ? 15u : 255u;
      hist[tid] = 0;
      cta_sel_sync();
      for (uint32_t j = tid; j < n; j += kMathThreads) {
        if (codes[j] != T) continue;
        const uint32_t key = uint32_t(candidate_decode_index(__ldcg(packed + j)));
        if ((key & kmask) == kprefix) atomicAdd(&hist[(key >> shift) & wmask], 1u);
      }
      cta_sel_sync();
      if (tid == 0) {
        uint32_t acc = 0;
        for (uint32_t bin = 0; bin <= wmask; ++bin) {
          const uint32_t h = hist[bin];
          if (acc + h >= krank) {
            sc[0] = bin;
            sc[1] = acc;
            break;
          }
          acc += h;
        }
      }
      cta_sel_sync();
      krank -= sc[1];
      kprefix |= sc[0] << shift;
      kmask |= wmask << shift;
      cta_sel_sync();
    }
    kthr = kprefix;
  }
  if (tid == 0) {
    sc[2] = 0;
    sc[3] = topk - rank;
  }
  cta_sel_sync();
  for (uint32_t j = tid; j < n; j += kMathThreads) {
    const uint32_t cd = codes[j];
    if (cd > T) {
      const uint32_t at = atomicAdd(const_cast<uint32_t*>(sc + 2), 1u);
      out[at] = candidate_decode_index(__ldcg(packed + j));
    } else if (cd == T) {
      const int32_t key = candidate_decode_index(__ldcg(packed + j));
      if (all_ties || uint32_t(key) <= kthr) {
        const uint32_t at = atomicAdd(const_cast<uint32_t*>(sc + 3), 1u);
        out[at] = key;
      }
    }
  }
  cta_sel_sync();
}

}  // namespace fused_mqa_topk::selection
