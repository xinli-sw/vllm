// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Split-K driver kernels of the GLM-5.3 indexer (see ix_host.cu):
//   ix_plan_kernel   : per-block KV ranges (exactly as the persistent claimer
//                      computes them), unit size and the unit table (block,
//                      tile range), heaviest blocks first; all on device.
//   ix_select_kernel : exact top-K of one row's candidate slab (24-bit score
//                      codes, the stock gated path's ranking), ties at the
//                      K-th code broken by the lowest key (deterministic set);
//                      rows whose count left [K, cap] flag their block for the
//                      exact rescan; rows that see <= K keys get them all.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "candidates.cuh"
#include "constants.h"

namespace fused_mqa_topk::split {

constexpr uint32_t kPlanThreads = 1024;

// Block j in claim order is block nblocks - 1 - j (heaviest first).
__global__ void __launch_bounds__(kPlanThreads)
    ix_plan_kernel(const uint32_t* __restrict__ starts_g,
                   const uint32_t* __restrict__ ends_g, uint32_t rows,
                   uint32_t keys, uint32_t nblocks, uint32_t topk,
                   uint32_t unit_tiles, uint32_t target_units,
                   uint32_t max_units, uint32_t* __restrict__ tiles_tmp,
                   uint32_t* __restrict__ unit_block,
                   uint32_t* __restrict__ unit_t0,
                   uint32_t* __restrict__ unit_t1,
                   uint32_t* __restrict__ num_units,
                   uint32_t* __restrict__ flag_count) {
  __shared__ unsigned long long red[kPlanThreads / 32];
  __shared__ uint32_t scan[kPlanThreads];
  __shared__ uint32_t s_unit;
  const uint32_t t = threadIdx.x;
  unsigned long long local = 0;
  for (uint32_t j = t; j < nblocks; j += kPlanThreads) {
    const uint32_t vb = nblocks - 1 - j, row_base = vb * kBlockRows;
    uint32_t lo = 0xffffffffu, hi = 0;
    bool any_long = false;
    for (uint32_t i = 0; i < kBlockRows; ++i) {
      // rows past the end take the last valid row's bounds (claimer rule)
      const uint32_t r = min(row_base + i, rows - 1);
      const uint32_t st = min(starts_g[r], keys);
      const uint32_t en = max(min(ends_g[r], keys), st);
      lo = min(lo, st);
      hi = max(hi, en);
      if (row_base + i < rows && en - st > topk) any_long = true;
    }
    const uint32_t kv_base = lo / 4 * 4;
    const uint32_t tiles =
        any_long ? (hi - kv_base + kTileKeys - 1) / kTileKeys : 0u;
    tiles_tmp[j] = tiles;
    local += tiles;
  }
  // total tiles
  for (int o = 16; o > 0; o >>= 1) local += __shfl_xor_sync(0xffffffffu, local, o);
  if ((t & 31) == 0) red[t / 32] = local;
  __syncthreads();
  if (t < 32) {
    unsigned long long v = red[t];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (t == 0) {
      uint32_t u = unit_tiles;
      if (u == 0) {
        const unsigned long long want = (v + target_units - 1) / max(1u, target_units);
        u = uint32_t(max(32ull, want));
      }
      // keep the unit count within max_units (each block adds <= 1 remainder unit)
      while (u < 0x7fffffffu && v / u + nblocks > max_units) u *= 2;
      s_unit = u;
    }
  }
  __syncthreads();
  const uint32_t U = s_unit;
  // per-thread contiguous range of blocks in claim order -> local unit counts
  const uint32_t per = (nblocks + kPlanThreads - 1) / kPlanThreads;
  const uint32_t j0 = min(nblocks, t * per), j1 = min(nblocks, j0 + per);
  uint32_t cnt = 0;
  for (uint32_t j = j0; j < j1; ++j) cnt += (tiles_tmp[j] + U - 1) / U;
  scan[t] = cnt;
  __syncthreads();
  for (uint32_t d = 1; d < kPlanThreads; d <<= 1) {
    const uint32_t v = t >= d ? scan[t - d] : 0u;
    __syncthreads();
    scan[t] += v;
    __syncthreads();
  }
  uint32_t off = scan[t] - cnt;
  for (uint32_t j = j0; j < j1; ++j) {
    const uint32_t tiles = tiles_tmp[j], n = (tiles + U - 1) / U,
                   vb = nblocks - 1 - j;
    for (uint32_t i = 0; i < n; ++i) {
      unit_block[off + i] = vb;
      unit_t0[off + i] = i * U;
      unit_t1[off + i] = min(tiles, (i + 1) * U);
    }
    off += n;
  }
  if (t == kPlanThreads - 1) {
    num_units[0] = scan[t];
    flag_count[0] = 0;
  }
}

constexpr uint32_t kSelThreads = 256;

// One row per CTA. Slab row r: vals[r * Cap + j], idx[r * Cap + j], j < count.
// Codes are staged in shared memory (SmemCodes of them); a row with more
// candidates (rare) reads them from the slab in every pass instead.
constexpr uint32_t kSelSmemCodes = 8192;
template <uint32_t Cap>
__global__ void __launch_bounds__(kSelThreads)
    ix_select_kernel(const uint32_t* __restrict__ starts_g,
                     const uint32_t* __restrict__ ends_g, uint32_t rows,
                     uint32_t keys, uint32_t topk,
                     const uint16_t* __restrict__ vals,
                     const int32_t* __restrict__ idxs,
                     const int* __restrict__ row_counts, int* __restrict__ out,
                     uint32_t* __restrict__ flag_count,
                     uint32_t* __restrict__ flag_list,
                     uint32_t* __restrict__ block_flagged) {
  __shared__ uint32_t codes[kSelSmemCodes < Cap ? kSelSmemCodes : Cap];
  constexpr uint32_t kSmemCodes = kSelSmemCodes < Cap ? kSelSmemCodes : Cap;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_bin, s_above, s_pos, s_tpos;
  const uint32_t r = blockIdx.x, t = threadIdx.x;
  if (r >= rows) return;
  const uint32_t st = min(starts_g[r], keys);
  const uint32_t en = max(min(ends_g[r], keys), st);
  const uint32_t vis = en - st;
  int* o = out + uint64_t(r) * topk;
  if (vis <= topk) {
    for (uint32_t j = t; j < topk; j += kSelThreads) o[j] = j < vis ? int(j) : -1;
    return;
  }
  const int c = row_counts[r];
  if (c < int(topk) || c > int(Cap)) {
    if (t == 0) {
      const uint32_t b = r / kBlockRows;
      if (atomicCAS(block_flagged + b, 0u, 1u) == 0u)
        flag_list[atomicAdd(flag_count, 1u)] = b;
    }
    return;
  }
  const uint32_t n = uint32_t(c);
  const uint64_t base = uint64_t(r) * Cap;
  const bool staged = n <= kSmemCodes;
  auto code_at = [&](uint32_t j) -> uint32_t {
    return staged ? codes[j]
                  : candidate_load_score_code(__ldcg(vals + base + j),
                                              __ldcg(idxs + base + j));
  };
  if (staged)
    for (uint32_t j = t; j < n; j += kSelThreads)
      codes[j] = candidate_load_score_code(__ldcg(vals + base + j),
                                           __ldcg(idxs + base + j));
  __syncthreads();
  // ---- radix select of the topk-th largest 24-bit code (8 + 8 + 8 bits) ----
  uint32_t prefix = 0, pmask = 0, rank = topk;
  for (int shift = 16; shift >= 0; shift -= 8) {
    hist[t] = 0;  // kSelThreads == 256 bins
    __syncthreads();
    for (uint32_t j = t; j < n; j += kSelThreads) {
      const uint32_t cd = code_at(j);
      if ((cd & pmask) == prefix) atomicAdd(&hist[(cd >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (t < 32) {
      // lane l owns bins 255 - 8l .. 248 - 8l (descending)
      uint32_t sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += hist[255 - 8 * t - i];
      uint32_t incl = sum;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
        if (t >= d) incl += v;
      }
      const uint32_t w = __ffs(__ballot_sync(0xffffffffu, incl >= rank)) - 1;
      if (t == w) {
        uint32_t acc = incl - sum;
        for (int i = 0; i < 8; ++i) {
          const uint32_t bin = 255 - 8 * t - i, h = hist[bin];
          if (acc + h >= rank) {
            s_bin = bin;
            s_above = acc;
            break;
          }
          acc += h;
        }
      }
    }
    __syncthreads();
    rank -= s_above;
    prefix |= s_bin << shift;
    pmask |= 255u << shift;
    __syncthreads();
  }
  // prefix = the topk-th largest code T; take every code > T and `rank` of the
  // codes == T (the lowest keys among them).
  const uint32_t T = prefix;
  uint32_t kprefix = 0, kmask = 0, krank = rank;
  // radix select of the krank-th smallest key among the codes == T (20 bits:
  // 8 + 8 + 4); skipped when every tie is taken.
  uint32_t n_eq_local = 0;
  for (uint32_t j = t; j < n; j += kSelThreads) n_eq_local += code_at(j) == T;
  if (t == 0) s_pos = 0;
  __syncthreads();
  atomicAdd(&s_pos, n_eq_local);
  __syncthreads();
  const uint32_t n_eq = s_pos;
  __syncthreads();
  bool all_ties = n_eq == krank;
  uint32_t kthr = 0xffffffffu;
  if (!all_ties) {
    const int shifts[3] = {12, 4, 0};
    const uint32_t widths[3] = {8, 8, 4};
    for (int p = 0; p < 3; ++p) {
      const int shift = shifts[p];
      const uint32_t wmask = (1u << widths[p]) - 1u;
      hist[t] = 0;
      __syncthreads();
      for (uint32_t j = t; j < n; j += kSelThreads) {
        if (code_at(j) != T) continue;
        const uint32_t key = uint32_t(candidate_decode_index(__ldcg(idxs + base + j)));
        if ((key & kmask) == kprefix) atomicAdd(&hist[(key >> shift) & wmask], 1u);
      }
      __syncthreads();
      if (t == 0) {
        // ascending: smallest bin where the cumulative count reaches krank
        uint32_t acc = 0;
        for (uint32_t bin = 0; bin <= wmask; ++bin) {
          const uint32_t h = hist[bin];
          if (acc + h >= krank) {
            s_bin = bin;
            s_above = acc;
            break;
          }
          acc += h;
        }
      }
      __syncthreads();
      krank -= s_above;
      kprefix |= s_bin << shift;
      kmask |= wmask << shift;
      __syncthreads();
    }
    kthr = kprefix;  // keys are unique: take ties with key <= kthr
  }
  // ---- emit: codes > T, then the chosen ties ----
  if (t == 0) {
    s_pos = 0;
    s_tpos = topk - rank;
  }
  __syncthreads();
  for (uint32_t j = t; j < n; j += kSelThreads) {
    const uint32_t cd = code_at(j);
    if (cd > T) {
      const uint32_t at = atomicAdd(&s_pos, 1u);
      o[at] = candidate_decode_index(__ldcg(idxs + base + j)) - int(st);
    } else if (cd == T) {
      const uint32_t key = uint32_t(candidate_decode_index(__ldcg(idxs + base + j)));
      if (all_ties || key <= kthr) {
        const uint32_t at = atomicAdd(&s_tpos, 1u);
        o[at] = int(key) - int(st);
      }
    }
  }
}

}  // namespace fused_mqa_topk::split
