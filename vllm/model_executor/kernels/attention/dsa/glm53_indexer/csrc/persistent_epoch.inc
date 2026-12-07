// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Body of one persistent epoch (included twice by persistent_kernel.cuh: the
// first epoch is straight-line code so the hot loops are not nested in an outer
// loop).
if (warp_idx == 9 && cute::elect_one_sync()) {
  if (epoch)
    for (uint32_t i = 0; i < BarIdx::total; ++i) mbar_inval(bar_words + i);
  for (uint32_t i = 0; i < BarIdx::total; ++i)
    reinterpret_cast<volatile uint64_t*>(bar_words)[i] = 0;
  full_q.init(1);
  empty_q.init(kMathThreads + 32);  // math threads + the UMMA warp
  for (uint32_t i = 0; i < kKVStages; ++i) {
    full_kv[i].init(kFullKvArrivals);
    empty_kv[i].init(kMathThreads);
  }
  for (uint32_t i = 0; i < BarIdx::kTmemSlots; ++i) {
    full_tmem[i].init(1);
    empty_tmem[i].init(kMathWgThreads);
  }
  full_lin->init(32);
  // Every reader lane arrives on claim_empty.
  for (uint32_t i = 0; i < 2; ++i) {
    claim_full[i].init(32);
    claim_empty[i].init(kClaimConsumers * 32);
  }
  sel_done.init(kMathWarps);  // one lane per math warp
  for (uint32_t i = 0; i < 2 * kMathWarps; ++i) {
    h_full[i].init(32);
    h_empty[i].init(32);
  }
  cutlass::arch::fence_barrier_init();
  unsafe_rows = 0;
}
__syncwarp();
if (warp_idx == 10) cute::TMEM::Allocator1Sm().allocate(512, &tmem_ptr);
__syncthreads();

if (warp_idx == 8) {
  // -------- claimer + Q/weights producer + drain of WG1 rows --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  // n_blk: blocks this CTA processed (all-short blocks excluded).
  uint32_t n_blk = 0, drain_interval = 0;
  for (uint32_t k = 0;; ++k) {
    if (lane == 0) {
      empty_q.wait((n_blk & 1) ^ 1);
    }
    __syncwarp();
    // Every lane waits: lanes 0-7 write the entry.
    claim_empty[k & 1].wait(((k >> 1) & 1) ^ 1);
    uint32_t b = 0;
    if (lane == 0)
      b = atomicOr(&pause_req, 0u) ? kPause : atomicAdd(counter, 1u);
    b = __shfl_sync(kFullMask, b, 0);
    ClaimEntry& e = entries[k & 1];
    if (b >= nwork) {
      if (lane == 0) {
        const uint32_t kind = b == kPause ? kPause : kTerm;
        e.vblock = kind;
        epoch_kind = kind;
      }
      __syncwarp();
      claim_full[k & 1].arrive();  // every writer lane arrives
      break;
    }
    // Blocks are claimed heaviest (last rows, longest context) first; SCAN
    // claims the planner's units (block, tile range) in its heaviest-first order.
    uint32_t unit_t0 = 0, unit_t1 = 0, vblock = nblocks - 1 - b;
    if (Mode == kModeScan) {
      vblock = __ldg(split.unit_block + b);
      unit_t0 = __ldg(split.unit_t0 + b);
      unit_t1 = __ldg(split.unit_t1 + b);
    }
    const uint32_t row_base = vblock * kBlockRows;
    uint32_t st = 0, en = 0;
    if (lane < kBlockRows) {
      const uint32_t r = row_base + lane;
      if (r < rows) {
        st = min(starts_g[r], keys);
        en = max(min(ends_g[r], keys), st);
      }
      e.starts[lane] = st;
      e.ends[lane] = en;
    }
    const bool all_short =
        __ballot_sync(kFullMask, lane < kBlockRows && en - st > topk) == 0;
    const bool gated =
        __ballot_sync(kFullMask,
                      lane < kBlockRows && en - st > sample_target) != 0;
    // KV range: rows past the end are clamped to the last valid row (DeepGEMM
    // scheduler).
    const uint32_t src = min(row_base + (lane & 7), rows - 1) - row_base;
    uint32_t lo = __shfl_sync(kFullMask, st, src),
             hi = __shfl_sync(kFullMask, en, src);
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      lo = min(lo, __shfl_xor_sync(kFullMask, lo, d));
      hi = max(hi, __shfl_xor_sync(kFullMask, hi, d));
    }
    uint32_t kv_base = lo / 4 * 4,
             splits = (hi - kv_base + kTileKeys - 1) / kTileKeys;
    if (Mode == kModeScan) {
      kv_base += unit_t0 * kTileKeys;
      splits = unit_t1 - unit_t0;
    } else if (Mode == kModeSample) {
      splits = 0;
    }
#ifdef IX_BLOCK_SAMPLES
    // pidx: sample only the block's own key range [lo, hi). Stock's sample grid
    // always starts at group 0, so in a multi-request chunk the rows of every
    // request but the first have no valid sample in tile 0, their histogram
    // reference stays 0 and the gate falls back to absolute bins (32 per
    // octave of |score|): too coarse for a layer whose scores share a large
    // offset (GLM-5.3 layer 1: top-2048 threshold ~+94, top tail ~15 wide), so
    // 2-4x the candidates, two-round selection and exact rescans. Starting the
    // grid at the block's range gives those rows a valid tile-0 reference and
    // skips sample tiles outside the range; single-request blocks (lo = 0)
    // keep stock's tile 0, hence stock's gate.
    const uint32_t samp_c = sample_stride / 2;
    const uint32_t samp_glo =
        lo > samp_c ? (lo - samp_c + sample_stride - 1) / sample_stride : 0u;
    const uint32_t samp_ghi =
        hi > samp_c ? min(sample_groups, (hi - 1 - samp_c) / sample_stride + 1)
                    : 0u;
    const uint32_t samp_g0 = min(samp_glo, samp_ghi);
    const uint32_t blk_samples =
        min(sample_tiles, (samp_ghi - samp_g0 + kTileKeys - 1) / kTileKeys);
#else
    const uint32_t samp_g0 = 0, blk_samples = sample_tiles;
#endif
    // CTA-private slot pair: block n of this CTA uses slot 2 * cta + (n & 1);
    // at most two blocks (one in selection, one claimed ahead) are in flight,
    // so no claim atomics.
    const uint32_t slot = kSlotsPerCta * blockIdx.x + (n_blk & 1);
    if ((Mode == kModeLegacy || Mode == kModeScanFused) && !all_short && lane < kBlockRows)
      row_counts[row_base + lane] = 0;
    if (lane == 0) {
      e.vblock = vblock;
      e.all_short = all_short;
      e.kv_base = kv_base;
      e.splits = splits;
      e.samples = (gated && Mode != kModeScan) ? blk_samples : 0u;
      e.sample_g0 = samp_g0;
      e.slot = slot;
    }
    __syncwarp();
    claim_full[k & 1].arrive();  // every writer lane arrives
    if (all_short) continue;
    if (lane == 0) {
      dg::tma_copy<kHeadDim, kBlockRows * kNumHeads, 0>(&tq, &full_q, sm.q, 0,
                                                        row_base * kNumHeads);
      dg::tma_copy<kNumHeads, kBlockRows, 0>(&tw, &full_q, sm.weights, 0,
                                             row_base);
      full_q.arrive_and_expect_tx(kQBytes + kWBytes);
    }
    __syncwarp();
    ++n_blk;
#ifndef IX_DBG_SLOTSLAB
    const int64_t row_delta =
        kPerRowSlabs ? int64_t(0) : slot_row_delta(slot, row_base);
#else
    const int64_t row_delta = slot_row_delta(slot, row_base);
#endif
    for (uint32_t base = 0; base < splits; base += Interval, ++drain_interval) {
      for (uint32_t p = kMathWarps / 2; p < kMathWarps; ++p)
#ifdef IX_QEMIT
        drain_queue_handoff(qring, h_full, h_empty, p, drain_interval,
                            row_base + 4, row_counts, base + Interval >= splits,
                            row_delta, vals, indices);
#else
        drain_handoff(hdata, h_full, h_empty, p, drain_interval, row_base + 4,
                      row_counts, base + Interval >= splits,
                      [&](uint32_t row, uint32_t slot2, uint32_t record,
                          uint32_t batch_base, uint32_t source) {
                        store_ring_record(vals, indices, row, row_delta, slot2,
                                          record, kv_base, batch_base,
                                          source % kMathWgThreads);
                      });
#endif
    }
    cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).arrive();
  }
} else if (warp_idx == 9) {
  // -------- KV producer: sample tiles then scan tiles, one ring --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  RingPipeline<kKVStages> kv_pipe;
  uint32_t n_blk = 0;
  for (uint32_t k = 0;; ++k) {
    ClaimHeader claim;
    if (!consume_claim(k, claim_full, claim_empty, entries, claim)) break;
    if (claim.all_short) continue;
    const uint32_t kv_base = claim.kv_base, splits = claim.splits,
                   samples = claim.samples, g0 = claim.sample_g0;
    {
      // The whole warp stages the strided sample scales into sf_kv[stage]
      // (prefetched one tile ahead in registers); lane 0 issues the KV TMA.
      if (lane == 0 && n_blk > 0) sel_done.wait((n_blk - 1) & 1);
      __syncwarp();
      const uint32_t center = sample_stride / 2;
      // Per-key scales of one sample tile, kScalesPerLane per lane.
      constexpr uint32_t kScalesPerLane = kTileKeys / 32;
      float pf[kScalesPerLane];
#pragma unroll
      for (uint32_t j = 0; j < kScalesPerLane; ++j) {
        const uint32_t g = g0 + j * 32 + lane;
        pf[j] = g < sample_groups ? __ldg(scales + g * sample_stride + center)
                                  : 0.0f;
      }
#pragma unroll 1
      for (uint32_t t = 0; t < samples; ++t) {
        // Only lane 0's ring state is maintained across blocks (the scan loop
        // runs on lane 0).
        CUTE_TIE_DECL(kv_pipe.advance(), s0, ph);
        const uint32_t s = __shfl_sync(kFullMask, s0, 0);
        // Every writing lane acquires and releases the stage itself.
        empty_kv[s].wait(__shfl_sync(kFullMask, ph, 0) ^ 1);
#pragma unroll
        for (uint32_t j = 0; j < kScalesPerLane; ++j)
          sm.sf_kv[s][j * 32 + lane] = pf[j];
        // Generic writes before later TMA writes of this stage.
        cutlass::arch::fence_view_async_shared();
        if (lane == 0) {
          full_kv[s].expect_transaction(kKVBytes);
          dg::tma_copy<kHeadDim, kTileKeys, 0, cutlass::float_e4m3_t, true>(
              &tks, &full_kv[s], sm.kv[s], 0, g0 + t * kTileKeys, center);
        }
        full_kv[s].arrive();
#pragma unroll
        for (uint32_t j = 0; j < kScalesPerLane; ++j) {
          const uint32_t g = g0 + (t + 1) * kTileKeys + j * 32 + lane;
          pf[j] = g < sample_groups ? __ldg(scales + g * sample_stride + center)
                                    : 0.0f;
        }
      }
    }
    if (lane == 0) {
#pragma unroll 1
      for (uint32_t t = 0; t < splits; ++t) {
        CUTE_TIE_DECL(kv_pipe.advance(), s, ph);
        empty_kv[s].wait(ph ^ 1);
        const uint32_t off = kv_base + t * kTileKeys;
        dg::tma_copy<kHeadDim, kTileKeys, 0>(&tk, &full_kv[s], sm.kv[s], 0,
                                             off);
        dg::tma_copy<kTileKeys, 1, 0>(&ts, &full_kv[s], sm.sf_kv[s], off, 0);
        mbar_arrive_expect_tx(&full_kv[s], kKVBytes + kScaleBytes,
                              kFullKvArrivals);
      }
    }
    __syncwarp();
    ++n_blk;
  }
} else if (warp_idx == 10) {
  // -------- UMMA issuer --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  RingPipeline<1> q_pipe;
  RingPipeline<kKVStages> kv_pipe;
  RingPipeline<BarIdx::kTmemSlots> tmem_pipe;
  auto instr_desc =
      cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t,
                                  float, 128, kUmmaN, cute::UMMA::Major::K,
                                  cute::UMMA::Major::K>();
  auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
  for (uint32_t k = 0;; ++k) {
    ClaimHeader claim;
    if (!consume_claim(k, claim_full, claim_empty, entries, claim)) break;
    if (claim.all_short) continue;
    const uint32_t splits = claim.splits, samples = claim.samples;
    CUTE_TIE_DECL(q_pipe.advance(), q_stage, q_phase);
    (void)q_stage;
    full_q.wait(q_phase);
    full_lin->wait(q_phase);  // this block's linear-term rows (warp 11)
    ptx::tcgen05_after_thread_sync();
    const uint32_t total = samples + splits;
#pragma unroll 1
    for (uint32_t t = 0; t < total; ++t) {
      CUTE_TIE_DECL(kv_pipe.advance(), s, ph);
      full_kv[s].wait(ph);
      if (cute::elect_one_sync()) {
#ifdef IX_ACOLLECT
        // pidx: per KV half, the two warpgroups' N=144 MMAs share A (the same
        // 128 keys x K-step): issue them back to back per K-step and keep A in
        // the collector buffer (fill, then lastuse), so each K-step reads A from
        // shared memory once instead of twice. Each accumulator still sums its
        // four K-steps in the same order (bitwise-identical logits).
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
          CUTE_TIE_DECL(tmem_pipe.advance(), ts0, tp0);
          CUTE_TIE_DECL(tmem_pipe.advance(), ts1, tp1);
          empty_tmem[ts0].wait(tp0 ^ 1);
          empty_tmem[ts1].wait(tp1 ^ 1);
          ptx::tcgen05_after_thread_sync();
          const uint32_t d0 = ts0 * kSlotCols, d1 = ts1 * kSlotCols;
          cutlass::float_e4m3_t* b0 =
              reinterpret_cast<cutlass::float_e4m3_t*>(sm.lin_lo);
          cutlass::float_e4m3_t* b1 = sm.q + 4 * kNumHeads * kHeadDim;
          const uint32_t idesc_hi = static_cast<uint32_t>(runtime_instr_desc >> 32);
#pragma unroll
          for (uint32_t kk = 0; kk < 4; ++kk) {
            auto a_desc =
                mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                    sm.kv[s], i * 128, kk * 32);
            auto b0_desc =
                mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                    b0, 0, kk * 32);
            auto b1_desc =
                mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                    b1, 0, kk * 32);
#ifndef IX_ABL_NO_MMA
            asm volatile(
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::fill [%0], %1, %2, %3, p;\n\t}\n"
                :
                : "r"(d0), "l"(a_desc), "l"(b0_desc), "r"(idesc_hi), "r"(kk));
            asm volatile(
                "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::lastuse [%0], %1, %2, %3, p;\n\t}\n"
                :
                : "r"(d1), "l"(a_desc), "l"(b1_desc), "r"(idesc_hi), "r"(kk));
#else
            (void)a_desc; (void)b0_desc; (void)b1_desc; (void)d0; (void)d1; (void)idesc_hi;
#endif
          }
          ptx::umma_arrive_no_elect(full_tmem[ts0]);
          ptx::umma_arrive_no_elect(full_tmem[ts1]);
        }
#else
        // Per KV half, one N=144 MMA per math warpgroup into its own TMEM slot
        // (ring of 3; WG0 takes even, WG1 odd positions of the issue sequence).
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
#pragma unroll
          for (uint32_t g = 0; g < 2; ++g) {
            CUTE_TIE_DECL(tmem_pipe.advance(), ts_idx, ts_ph);
            const uint32_t tmem_addr = ts_idx * kSlotCols;
            empty_tmem[ts_idx].wait(ts_ph ^ 1);
            ptx::tcgen05_after_thread_sync();
            cutlass::float_e4m3_t* b_base =
                g == 0 ? reinterpret_cast<cutlass::float_e4m3_t*>(sm.lin_lo)
                       : sm.q + 4 * kNumHeads * kHeadDim;  // WG1's rows
#pragma unroll
            for (uint32_t kk = 0; kk < 4; ++kk) {
              auto a_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                      sm.kv[s], i * 128, kk * 32);
              auto b_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                      b_base, 0, kk * 32);
#ifndef IX_ABL_NO_MMA
              ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, kk,
                                            runtime_instr_desc);
#else
              (void)a_desc; (void)b_desc; (void)tmem_addr;
#endif
            }
            ptx::umma_arrive_no_elect(full_tmem[ts_idx]);
          }
        }
#endif  // IX_ACOLLECT
      }
      __syncwarp();
    }
    empty_q.arrive();
  }
} else if (warp_idx == 11) {
  // -------- linear-term rows + drain of WG0 rows --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  uint32_t drain_interval = 0, n_lin = 0;
  for (uint32_t k = 0;; ++k) {
    ClaimHeader claim;
    if (!consume_claim(k, claim_full, claim_empty, entries, claim)) break;
    if (claim.all_short) continue;
    const uint32_t vblock = claim.vblock, kv_base = claim.kv_base,
                   splits = claim.splits, slot = claim.slot;
    // Q of block k lands while the math warps still select block k-1, so this
    // is off the critical path except for a CTA's first block.
    full_q.wait(n_lin & 1);
    ++n_lin;
    compute_lin_rows(sm, lane);
    // Generic smem writes -> UMMA (async proxy).
    cutlass::arch::fence_view_async_shared();
    full_lin->arrive();  // every lane arrives (count 32)
    const uint32_t row_base = vblock * kBlockRows;
#ifndef IX_DBG_SLOTSLAB
    const int64_t row_delta =
        kPerRowSlabs ? int64_t(0) : slot_row_delta(slot, row_base);
#else
    const int64_t row_delta = slot_row_delta(slot, row_base);
#endif
    for (uint32_t base = 0; base < splits; base += Interval, ++drain_interval) {
      for (uint32_t p = 0; p < kMathWarps / 2; ++p)
#ifdef IX_QEMIT
        drain_queue_handoff(qring, h_full, h_empty, p, drain_interval,
                            row_base, row_counts, base + Interval >= splits,
                            row_delta, vals, indices);
#else
        drain_handoff(hdata, h_full, h_empty, p, drain_interval, row_base,
                      row_counts, base + Interval >= splits,
                      [&](uint32_t row, uint32_t slot2, uint32_t record,
                          uint32_t batch_base, uint32_t source) {
                        store_ring_record(vals, indices, row, row_delta, slot2,
                                          record, kv_base, batch_base,
                                          source % kMathWgThreads);
                      });
#endif
    }
    cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).arrive();
  }
} else {
  // -------- math warps 0-7 --------
  cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
  const uint32_t math_tid = threadIdx.x;
  const uint32_t query_base = (warp_idx / 4) * kWgRows;  // 4 warps per WG
  RingPipeline<1> q_pipe;
  RingPipeline<kKVStages> kv_pipe;
  RingPipeline<BarIdx::kTmemSlots> tmem_pipe;
  // Each warpgroup consumes every second TMEM slot position (WG1 starts at 1).
  constexpr uint32_t kTmemStep = 2;
  if (warp_idx >= 4) tmem_pipe.advance(1);
  const uint32_t heads_col = warp_idx < 4 ? 16u : 0u;
  const uint32_t lin_col = warp_idx < 4 ? 0u : 128u;
  uint32_t produce_interval = 0;
  for (uint32_t k = 0;; ++k) {
    claim_full[k & 1].wait((k >> 1) & 1);
    const ClaimEntry& e = entries[k & 1];
    const uint32_t vblock = e.vblock;
    if (vblock >= kPause) break;
    const uint32_t row_base = vblock * kBlockRows;
    if (e.all_short) {
      for (uint32_t r = 0; r < kBlockRows && row_base + r < rows; ++r)
        write_all_keys(out + (uint64_t)(row_base + r) * topk, topk,
                       e.ends[r] - e.starts[r], math_tid, kMathThreads);
      __syncwarp();
      claim_empty[k & 1].arrive();
      continue;
    }
    // ---- block setup: Q, weights, sample histogram ----
    {
      CUTE_TIE_DECL(q_pipe.advance(), q_stage, q_phase);
      (void)q_stage;
      full_q.wait(q_phase);
      full_lin->wait(q_phase);
    }
    static_assert(sizeof(SampleShared) % 16 == 0);
    if (Mode != kModeScan)
      for (uint32_t j = math_tid; j < sizeof(SampleShared) / 16;
           j += kMathThreads)
        reinterpret_cast<uint4*>(sample_smem.hist)[j] = make_uint4(0, 0, 0, 0);
#ifndef IX_SMEM_W
    float weights[kWgRows][kNumHeads];
#endif
    float row_s[kWgRows];  // pow2 row scale of the linear term
#ifdef IX_FAST_EMIT
    // Keys every row of this warpgroup sees: [int_lo, int_hi). Scan tiles inside
    // it skip the per-row range check (the claim entry holds the bounds).
    uint32_t int_lo = 0, int_hi = 0xffffffffu;
#else
    uint32_t seq_k_start[kWgRows], seq_k_end[kWgRows];
#endif
#pragma unroll
    for (uint32_t i = 0; i < kWgRows; ++i) {
#ifdef IX_FAST_EMIT
      int_lo = max(int_lo, e.starts[query_base + i]);
      int_hi = min(int_hi, e.ends[query_base + i]);
#else
      seq_k_start[i] = e.starts[query_base + i];
      seq_k_end[i] = e.ends[query_base + i];
#endif
      // Weights in units of 1 / s_r (exact: s_r is a power of two).
      row_s[i] = sm.lin_scale[query_base + i];
#ifndef IX_SMEM_W
      const float inv_s = 1.0f / row_s[i];
#pragma unroll
      for (uint32_t j = 0; j < kNumHeads; j += 4) {
        const float4 w4 = *reinterpret_cast<const float4*>(
            sm.weights + (query_base + i) * kNumHeads + j);
        weights[i][j] = w4.x * 0.5f * inv_s;
        weights[i][j + 1] = w4.y * 0.5f * inv_s;
        weights[i][j + 2] = w4.z * 0.5f * inv_s;
        weights[i][j + 3] = w4.w * 0.5f * inv_s;
      }
#endif
    }
#ifdef IX_SMEM_W
    {
      // One scaled weight per math thread of the warpgroup (4 rows x 32 heads),
      // the same expression as the register path: (w * 0.5f) * (1 / s_r).
      const uint32_t wi = math_tid % kMathWgThreads;
      const uint32_t wrow = query_base + wi / kNumHeads;
      const float inv_s = 1.0f / sm.lin_scale[wrow];
      sm.sweights[wrow * kNumHeads + wi % kNumHeads] =
          sm.weights[wrow * kNumHeads + wi % kNumHeads] * 0.5f * inv_s;
    }
#endif
    {
      // Weights that are subnormal, or become subnormal or infinite once
      // scaled, take the exact recovery path.
      const float w = sm.weights[warp_idx * kNumHeads + lane];  // lane = head
      // 2^-125: the smallest magnitude whose half is still a normal float.
      constexpr float kMinScalable = 0x1p-125f;
      bool bad_w = w != 0.0f && fabsf(w) < kMinScalable;
      const float wr = w * 0.5f * (1.0f / sm.lin_scale[warp_idx]);
      bad_w |= (wr != 0.0f && fabsf(wr) < kMinScalable) || isinf(wr);
      const uint32_t bad = __ballot_sync(kFullMask, bad_w);
      if (lane == 0 && bad) atomicOr(&unsafe_rows, 1u << warp_idx);
    }
    math_wg_sync();
    // ---- sample tiles ----
    // The first tile's per-row max is the histogram reference (see
    // SampleShared): tile 0 keeps its scores until the reference is known.
    float ref[kWgRows] = {};
#pragma unroll 1
    for (uint32_t t = 0; t < e.samples; ++t) {
      CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
      full_kv[kv_stage].wait(kv_phase);
      uint32_t first_code[kWgRows] = {};
#pragma unroll
      for (uint32_t kv_half = 0; kv_half < 2; ++kv_half) {
        const uint32_t kv_lane =
            (math_tid % kMathWgThreads) + kv_half * kMathWgThreads;
        const uint32_t group = e.sample_g0 + t * kTileKeys + kv_lane;
        const uint32_t kv_offset = group * sample_stride + sample_stride / 2;
        const bool in_view = group < sample_groups;
        // 0 outside the view (staged by the KV producer).
        const float scale_kv = ptx::ld_shared(sm.sf_kv[kv_stage] + kv_lane);
        CUTE_TIE_DECL(tmem_pipe.advance(kTmemStep), tmem_stage, tmem_phase);
        full_tmem[tmem_stage].wait(tmem_phase);
        ptx::tcgen05_after_thread_sync();
        if (kv_half == 1) {
          cutlass::arch::fence_view_async_shared();
          empty_kv[kv_stage].arrive();
        }
        // One query row (32 TMEM columns) at a time keeps the sample loop's
        // live registers low enough to carry the scan weights through it.
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          float acc[kNumHeads];
          float lin[4];
          ptx::tmem_load_32dp32b<32>(
              tmem_stage * kSlotCols + heads_col + i * kNumHeads,
              reinterpret_cast<uint32_t*>(acc));
          ptx::tmem_load_32dp32b<4>(tmem_stage * kSlotCols + lin_col + i * 4,
                                    reinterpret_cast<uint32_t*>(lin));
          cutlass::arch::fence_view_async_tmem_load();
          if (i == kWgRows - 1) {
            ptx::tcgen05_before_thread_sync();
            empty_tmem[tmem_stage].arrive();
          }
#ifdef IX_SMEM_W
          const float bq = reduce_heads_with_lin(
                               acc, sm.sweights + (query_base + i) * kNumHeads,
                               lin) *
#else
          const float bq = reduce_heads_with_lin(acc, weights[i], lin) *
#endif
                           (row_s[i] * scale_kv);
#ifdef IX_FAST_EMIT
          const bool valid = in_view &&
                             kv_offset >= volatile_load(e.starts[query_base + i]) &&
                             kv_offset < volatile_load(e.ends[query_base + i]) &&
                             isfinite(bq);
#else
          const bool valid = in_view && kv_offset >= seq_k_start[i] &&
                             kv_offset < seq_k_end[i] && isfinite(bq);
#endif
          if (t == 0) {
            sample_smem.first[kv_half][i][math_tid] =
                valid ? bq : -CUDART_INF_F;
            if (valid) first_code[i] = max(first_code[i], ordered_code(bq));
          } else if (valid)
            add_sample(sample_smem.hist[query_base + i], bq - ref[i]);
        }
      }
      if (t == 0) {
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          const uint32_t code = __reduce_max_sync(kFullMask, first_code[i]);
          if (lane == 0) atomicMax(&sample_smem.ref_code[query_base + i], code);
        }
        math_wg_sync();
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          ref[i] = sample_ref(sample_smem.ref_code[query_base + i]);
#pragma unroll
          for (uint32_t h = 0; h < 2; ++h) {
            const float x = sample_smem.first[h][i][math_tid];
            if (isfinite(x))
              add_sample(sample_smem.hist[query_base + i], x - ref[i]);
          }
        }
      }
    }
    math_wg_sync();
    if (Mode == kModeScan) {
      if (lane == 0) {
        const uint32_t r = volatile_load(e.vblock) * kBlockRows + warp_idx;
        gate_s[warp_idx] = r < rows ? __ldg(split.gates + r) : -CUDART_INF_F;
      }
      __syncwarp();
    } else {
      finish_sample_histogram(
          sample_smem.hist[warp_idx], sample_ref(sample_smem.ref_code[warp_idx]),
          gate_s + warp_idx, e.ends[warp_idx] - e.starts[warp_idx],
          sample_target, lane);
    }
    math_wg_sync();
    if (Mode == kModeSample) {
      // Publish the block's per-row gates (+inf for unsafe rows: the select
      // pass then finds too few candidates and the block is rescanned).
      if (math_tid < kBlockRows) {
        const uint32_t r = volatile_load(e.vblock) * kBlockRows + math_tid;
        if (r < rows)
          split.gates[r] = ((volatile_load(unsafe_rows) >> math_tid) & 1u)
                               ? CUDART_INF_F
                               : gate_s[math_tid];
      }
      math_wg_sync();
      if (math_tid == 0) unsafe_rows = 0;
      cutlass::arch::fence_view_async_shared();
      empty_q.arrive();
      cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).sync();
      __syncwarp();
      if (lane == 0) sel_done.arrive();
      claim_empty[k & 1].arrive();
      continue;
    }
    // The block index is re-read from the claim entry (volatile) instead of
    // kept live across the sample loop.
    const uint32_t scan_row_base = volatile_load(e.vblock) * kBlockRows;

    // ---- scan tiles ----
    const uint32_t kv_base = e.kv_base, splits = e.splits;
#ifndef IX_DBG_SLOTSLAB
    const int64_t cand_row_delta =
        kPerRowSlabs ? int64_t(0)
                                : slot_row_delta(e.slot, scan_row_base);
#else
    const int64_t cand_row_delta = slot_row_delta(e.slot, scan_row_base);
#endif
    float gate_score[kWgRows];
#pragma unroll
    for (uint32_t i = 0; i < kWgRows; ++i) {
      gate_score[i] = gate_s[query_base + i];
      if ((volatile_load(unsafe_rows) >> (query_base + i)) & 1u) {
        // Unsafe weights: no key passes (+inf gate), and a count above the
        // candidate cap sends the block to the exact rescan.
        gate_score[i] = CUDART_INF_F;
        if (math_tid % kMathWgThreads == 0)
          atomicAdd(row_counts + scan_row_base + query_base + i,
                    static_cast<int>(kCandidatesPerRow) + 1);
      }
      // Compare S * scale_kv against gate / row_s (row_s is a power of two ->
      // exact).
      gate_score[i] *= 1.0f / row_s[i];
    }
    uint32_t lane_counts[kWgRows] = {};
    uint32_t flush_base = 0;
#ifdef IX_QEMIT
    uint32_t lt_mask;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_mask));
#endif
#pragma unroll 1
    for (uint32_t kv_split_idx = 0; kv_split_idx < splits; ++kv_split_idx) {
      if ((kv_split_idx & (Interval - 1)) == 0) {
        h_empty[(produce_interval & 1) * kMathWarps + warp_idx].wait(
            ((produce_interval >> 1) & 1) ^ 1);
        __syncwarp();
      }
      CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
      full_kv[kv_stage].wait(kv_phase);
#ifdef IX_FAST_EMIT
      const uint32_t tile_lo = kv_base + kv_split_idx * kTileKeys;
      const bool tile_interior = tile_lo >= int_lo && tile_lo + kTileKeys <= int_hi;
#endif
#pragma unroll
      for (uint32_t kv_half = 0; kv_half < 2; ++kv_half) {
        const uint32_t kv_lane =
            (math_tid % kMathWgThreads) + kv_half * kMathWgThreads;
        const uint32_t kv_offset = kv_base + kv_split_idx * kTileKeys + kv_lane;
        const float scale_kv = ptx::ld_shared(sm.sf_kv[kv_stage] + kv_lane);
        CUTE_TIE_DECL(tmem_pipe.advance(kTmemStep), tmem_stage, tmem_phase);
        full_tmem[tmem_stage].wait(tmem_phase);
        ptx::tcgen05_after_thread_sync();
        if (kv_half == 1) {
          cutlass::arch::fence_view_async_shared();
          empty_kv[kv_stage].arrive();
        }
        float
            bp4[kWgRows];  // row scores of the slot, in units of the row scale
#ifdef IX_SMEM_W
        {
          // pidx: both row pairs' TMEM loads in flight before one wait (the
          // weights left the registers), then four independent reductions.
          float accum4[kWgRows][kNumHeads];
          float lin4[kWgRows][4];
          const uint32_t slot_base = tmem_stage * kSlotCols;
          ptx::tmem_load_32dp32b<2 * kNumHeads>(
              slot_base + heads_col, reinterpret_cast<uint32_t*>(accum4[0]));
          ptx::tmem_load_32dp32b<8>(slot_base + lin_col,
                                    reinterpret_cast<uint32_t*>(lin4[0]));
          ptx::tmem_load_32dp32b<2 * kNumHeads>(
              slot_base + heads_col + 2 * kNumHeads,
              reinterpret_cast<uint32_t*>(accum4[2]));
          ptx::tmem_load_32dp32b<8>(slot_base + lin_col + 8,
                                    reinterpret_cast<uint32_t*>(lin4[2]));
          cutlass::arch::fence_view_async_tmem_load();
          ptx::tcgen05_before_thread_sync();
          empty_tmem[tmem_stage].arrive();
#pragma unroll
          for (uint32_t r = 0; r < kWgRows; ++r)
            bp4[r] = reduce_heads_with_lin(
                         accum4[r], sm.sweights + (query_base + r) * kNumHeads,
                         lin4[r]) *
                     scale_kv;
        }
#else
        float accum_pair[2][kNumHeads];
        float lin_pair[2][4];
#pragma unroll
        for (uint32_t pair = 0; pair < kWgRows; pair += 2) {
          const uint32_t slot_base = tmem_stage * kSlotCols;
#ifndef IX_ABL_NO_TMEM_LD
          ptx::tmem_load_32dp32b<2 * kNumHeads>(
              slot_base + heads_col + pair * kNumHeads,
              reinterpret_cast<uint32_t*>(accum_pair));
          ptx::tmem_load_32dp32b<8>(slot_base + lin_col + pair * 4,
                                    reinterpret_cast<uint32_t*>(lin_pair));
#else
#pragma unroll
          for (uint32_t z = 0; z < kNumHeads; ++z) {
            accum_pair[0][z] = __uint_as_float(kv_offset + z);
            accum_pair[1][z] = __uint_as_float(kv_offset ^ z);
          }
#pragma unroll
          for (uint32_t z = 0; z < 4; ++z) { lin_pair[0][z] = 0.f; lin_pair[1][z] = 0.f; }
#endif
          cutlass::arch::fence_view_async_tmem_load();
          if (pair + 2 >= kWgRows) {
            ptx::tcgen05_before_thread_sync();
            empty_tmem[tmem_stage].arrive();
          }
          // The linear term (sum_t term_t . k, in units of the row scale; terms
          // 2, 3 in units of s * 2^-8) seeds the sums.
#pragma unroll
          for (uint32_t r = 0; r < 2; ++r)
#ifndef IX_ABL_NO_REDUCE
            bp4[pair + r] = reduce_heads_with_lin(
                                accum_pair[r], weights[pair + r], lin_pair[r]) *
                            scale_kv;
#else
            bp4[pair + r] = (accum_pair[r][0] + accum_pair[r][31] + lin_pair[r][0]) * scale_kv;
#endif
        }
#endif  // IX_SMEM_W
        // One warp vote per slot: most keys fail every gate, so the common path
        // is 4 compares + 1 vote + 1 uniform branch.
#ifndef IX_ABL_NO_EMIT
        const bool any_pass =
            (bp4[0] > gate_score[0]) | (bp4[1] > gate_score[1]) |
            (bp4[2] > gate_score[2]) | (bp4[3] > gate_score[3]);
#else
        // keep the scores live: an impossible condition the compiler cannot fold
        const bool any_pass = (bp4[0] + bp4[1] + bp4[2] + bp4[3]) == 1.2345e38f;
#endif
#ifdef IX_QEMIT
        if (__any_sync(kFullMask, any_pass)) [[unlikely]] {
#pragma unroll
          for (uint32_t i = 0; i < kWgRows; ++i) {
            const float bp = bp4[i];
            const float bq = bp * row_s[i];
            bool pass = bp > gate_score[i] && isfinite(bq);
            if (!tile_interior)
              pass = pass &&
                     kv_offset >= volatile_load(e.starts[query_base + i]) &&
                     kv_offset < volatile_load(e.ends[query_base + i]);
            const uint32_t m = __ballot_sync(kFullMask, pass);
            if (m) {
              if (pass) {
                const uint32_t pos = lane_counts[i] + __popc(m & lt_mask);
                const uint32_t code = candidate_fp24_code(bq);
                if (pos < kQCap) {
                  qring.val[produce_interval & 1][warp_idx][i][pos] =
                      static_cast<uint16_t>(code);
                  qring.idx[produce_interval & 1][warp_idx][i][pos] =
                      candidate_pack_index(code, kv_offset);
                } else {
                  const uint32_t row = scan_row_base + query_base + i;
                  const int slot = atomicAdd(row_counts + row, 1);
                  if (slot < static_cast<int>(kCandidatesPerRow)) {
                    const uint64_t off =
                        candidate_offset(row, cand_row_delta, slot);
                    store_candidate_record(vals + off, indices + off, code,
                                           kv_offset);
                  }
                }
              }
              lane_counts[i] += __popc(m);
            }
          }
        }
#else
        if (__any_sync(kFullMask, any_pass)) [[unlikely]] {
#pragma unroll
          for (uint32_t i = 0; i < kWgRows; ++i) {
            const float bp = bp4[i];
            // Gate first; range and finiteness only for passing keys.
            if (bp > gate_score[i]) {
              const float bq = bp * row_s[i];
              const uint32_t row = scan_row_base + query_base + i;
#ifdef IX_FAST_EMIT
              const bool in_range =
                  tile_interior ||
                  (kv_offset >= volatile_load(e.starts[query_base + i]) &&
                   kv_offset < volatile_load(e.ends[query_base + i]));
              if (in_range && isfinite(bq)) {
#else
              if (kv_offset >= seq_k_start[i] && kv_offset < seq_k_end[i] &&
                  isfinite(bq)) {
#endif
                const uint32_t count = lane_counts[i];
                if (count < kRingSlots) {
                  const uint32_t code = candidate_fp24_code(bq);
                  hdata
                      .records[produce_interval & 1][warp_idx][i][count][lane] =
                      (code << 8) | ((kv_split_idx - flush_base) * 2 + kv_half);
                  lane_counts[i] = count + 1;
                } else {
                  const int slot = atomicAdd(row_counts + row, 1);
                  if (slot < static_cast<int>(kCandidatesPerRow)) {
                    const uint64_t off =
                        candidate_offset(row, cand_row_delta, slot);
                    store_candidate(vals + off, indices + off, bq, kv_offset);
                  }
                }
              }
            }
          }
        }
#endif
      }
      if (((kv_split_idx + 1) & (Interval - 1)) == 0 &&
          kv_split_idx + 1 != splits) {
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
#ifdef IX_QEMIT
          if (lane == 0) qring.num[produce_interval & 1][warp_idx][i] = lane_counts[i];
#else
          hdata.num_records[produce_interval & 1][warp_idx][i][lane] =
              lane_counts[i];
#endif
          lane_counts[i] = 0;
        }
        if (lane == 0) hdata.bases[produce_interval & 1][warp_idx] = flush_base;
        __syncwarp();
        h_full[(produce_interval & 1) * kMathWarps + warp_idx].arrive();
        ++produce_interval;
        flush_base = kv_split_idx + 1;
      }
    }
    {
      // Final interval: every math warp stores its own ring records (8 warps in
      // parallel instead of 2 drain warps after the scan); the drain warps only
      // cycle the barriers.
      const uint32_t bank = produce_interval & 1,
                     rbase = scan_row_base + query_base;
      static_assert(sizeof(hdata.records[0][0]) ==
                        kWgRows * kRingSlots * 32 * sizeof(uint32_t),
                    "ring record layout");
#ifdef IX_QEMIT
      if (lane == 0)
        for (uint32_t i = 0; i < kWgRows; ++i)
          qring.num[bank][warp_idx][i] = lane_counts[i];
      __syncwarp();
      drain_queues(qring, bank, warp_idx, rbase, row_counts, cand_row_delta,
                   vals, indices);
#else
      self_drain_last(&hdata.records[bank][warp_idx][0][0][0], lane_counts[0],
                      lane_counts[1], lane_counts[2], lane_counts[3],
                      row_counts, rbase, kv_base + (math_tid % kMathWgThreads),
                      flush_base, cand_row_delta, vals, indices);
#endif
#pragma unroll
      for (uint32_t row = 0; row < kWgRows; ++row) lane_counts[row] = 0;
      __syncwarp();
      h_full[bank * kMathWarps + warp_idx].arrive();
      ++produce_interval;
    }
    if (kPerRowSlabs) {
      math_wg_sync();
      if (math_tid == 0) unsafe_rows = 0;
    }
    cutlass::arch::fence_view_async_shared();
    empty_q.arrive();
    // Drains of this block done.
    cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).sync();
    if (kPerRowSlabs) {
      // Candidates stay in the per-row slabs for the select pass.
      cutlass::arch::fence_view_async_shared();
      __syncwarp();
      if (lane == 0) sel_done.arrive();
      claim_empty[k & 1].arrive();
      continue;
    }
    // ---- selection ----
    // Re-read as well (not kept live across the scan).
    const uint32_t sel_vblock = volatile_load(e.vblock),
                   sel_row_base = sel_vblock * kBlockRows;
    __threadfence_block();
    cutlass::arch::NamedBarrier(kMathThreads, kBarSelect).sync();
    const ClaimEntry& sel_entry = entries[k & 1];
    if (math_tid == 0) {
      uint32_t recover = 0, short_rows = 0;
      row_offset[0] = 0;
      for (uint32_t r = 0; r < kBlockRows; ++r) {
        const bool is_short = sel_entry.ends[r] - sel_entry.starts[r] <= topk;
        short_rows |= uint32_t(is_short) << r;
        const int c = __ldcg(row_counts + sel_row_base + r);
        recover |= !is_short && (c < int(topk) || c > int(kCandidatesPerRow));
#ifdef IX_STATS
        if (!is_short) {
          // stats[0..31]: candidate-count histogram in 512-wide bins; [32] rows; [33] recovered blocks
          atomicAdd(&ix_stats[min(31, max(c, 0) / 512)], 1ull);
          atomicAdd(&ix_stats[32], 1ull);
        }
#endif
        // Rows start 16-byte aligned for select_staged_row's vector loads.
        row_offset[r + 1] =
            row_offset[r] + (is_short ? 0 : (uint32_t(max(c, 0)) + 3u) & ~3u);
      }
      // 32-bit byte arithmetic (sizeof is a 64-bit size_t).
      constexpr uint32_t kWordBytes = sizeof(uint32_t);
      // Stage all 8 rows' candidates at once (1), in two rounds of 4 (2), or,
      // when they exceed the scratch, rescan exactly.
      const uint32_t half = max(row_offset[kWgRows],
                                row_offset[kBlockRows] - row_offset[kWgRows]);
      const uint32_t staged =
          recover ? 0u
                  : ((kBlockRows * selection::kBins + row_offset[kBlockRows]) *
                                 kWordBytes <=
                             phase_bytes
                         ? 1u
                         : ((kWgRows * selection::kBins + half) * kWordBytes <=
                                    phase_bytes
                                ? 2u
                                : 0u));
#ifdef IX_CTA_SELECT
      // one row at a time: its codes + 256 bins + scalars must fit the scratch
      // (kCandidatesPerRow words always do: recover already caps the count)
      (void)staged;
      static_assert((256 + selection::kCtaSelScalars + kCandidatesPerRow) * 4 <=
                        200 * 1024,
                    "CTA selection scratch");
#else
      if (staged == 0) recover = 1;
#endif
#ifdef IX_ABL_NO_SELECT
      recover = 0;
#endif
#ifdef IX_STATS
      if (recover) atomicAdd(&ix_stats[33], 1ull);
#endif
      if (recover) {
        defer_next[sel_vblock] = int(defer_head);
        defer_head = sel_vblock;
        atomicExch(&pause_req, 1u);
      }
      sel_recover = recover;
      sel_staged = staged;
      sel_short = short_rows;
      unsafe_rows = 0;
    }
    cutlass::arch::NamedBarrier(kMathThreads, kBarSelect).sync();
    const uint32_t recover = sel_recover, short_rows = sel_short;
    const auto write_short = [&](uint32_t r, uint32_t t, uint32_t stride) {
      if (r >= rows) return;
      write_all_keys(
          out + (uint64_t)r * topk, topk,
          sel_entry.ends[r - sel_row_base] - sel_entry.starts[r - sel_row_base],
          t, stride);
    };
#ifdef IX_CTA_SELECT
    if (!recover) {
      const int64_t row_delta = slot_row_delta(sel_entry.slot, sel_row_base);
      uint32_t* scratch = reinterpret_cast<uint32_t*>(smem_buffer + kSelBase);
#pragma unroll 1
      for (uint32_t local = 0; local < kBlockRows; ++local) {
        const uint32_t r = sel_row_base + local;
        if (r >= rows) break;
        if ((short_rows >> local) & 1u) {
          write_short(r, math_tid, kMathThreads);
          continue;
        }
        const uint32_t cnt = __ldcg(row_counts + r);
        const uint64_t base = candidate_offset(r, row_delta, 0);
        selection::select_row_cta(scratch, cnt, vals + base, indices + base,
                                  out + (uint64_t)r * topk, topk, math_tid);
      }
      cutlass::arch::NamedBarrier(kMathThreads, kBarSelect).sync();
    }
    if (false) {
#else
    if (!recover) {
#endif
      const int64_t row_delta = slot_row_delta(sel_entry.slot, sel_row_base);
      const uint32_t per_round = sel_staged == 1 ? kBlockRows : kWgRows;
      for (uint32_t round = 0; round < kBlockRows / per_round; ++round) {
        if (warp_idx < per_round) {
          const uint32_t local = round * per_round + warp_idx,
                         first = round * per_round;
          uint32_t* hist = reinterpret_cast<uint32_t*>(smem_buffer + kSelBase) +
                           warp_idx * selection::kBins;
          uint32_t* codes =
              reinterpret_cast<uint32_t*>(smem_buffer + kSelBase) +
              per_round * selection::kBins +
              (row_offset[local] - row_offset[first]);
          const uint32_t r = sel_row_base + local;
          const uint64_t base = candidate_offset(r, row_delta, 0);
          if ((short_rows >> local) & 1u)
            write_short(r, lane, 32);
#ifdef IX_ABL_NO_SELECT
          else if (true) {
          }
#endif
          else {
            const uint32_t cnt = __ldcg(row_counts + r);
            int* o = out + (uint64_t)r * topk;
            if (!selection::select_staged_row(codes, cnt, vals + base,
                                              indices + base, o, topk, hist))
              selection::select_row(codes, cnt, vals + base, indices + base, o,
                                    topk, hist);
          }
        }
        cutlass::arch::NamedBarrier(kMathThreads, kBarSelect).sync();
      }
    }
    // Every row is final here: the last selection round ends with a barrier,
    // and a recovered block skipped the rounds right after the barrier above.
    // Short rows were written relative already.
    if (!recover)
      make_relative(out, topk, rows, sel_row_base, starts_g, math_tid,
                    kMathThreads, [&](uint32_t local) {
                      return sel_entry.ends[local] - sel_entry.starts[local] <=
                             topk;
                    });
    // The selection scratch aliases kv[] and sf_kv[]. Order its generic
    // accesses before the next block's TMA writes, which have no proxy fence
    // of their own when that block has no sample tiles.
    cutlass::arch::fence_view_async_shared();
    __syncwarp();
    if (lane == 0) sel_done.arrive();
    claim_empty[k & 1].arrive();
  }
}

// -------- exact rescan of the blocks queued by the selection --------
// The rescan's first TMA loads overwrite the epoch's generic shared memory.
cutlass::arch::fence_view_async_shared();
__syncthreads();
if (warp_idx == 0) cute::TMEM::Allocator1Sm().free(0, 512);
if (defer_head != kTerm) {
  // The rescan expects the 224 / 56 register split of the math warps.
  __syncthreads();
  for (uint32_t cur = defer_head; cur != kTerm;) {
    const uint32_t vblock = cur, row_base = vblock * kBlockRows;
    if (threadIdx.x < kBlockRows) {
      const uint32_t r = row_base + threadIdx.x;
      row_bounds[0][threadIdx.x] = r < rows ? min(starts_g[r], keys) : 0u;
      row_bounds[1][threadIdx.x] =
          r < rows ? max(min(ends_g[r], keys), row_bounds[0][threadIdx.x]) : 0u;
    }
    __syncthreads();
    const uint32_t* const starts = row_bounds[0] - row_base;
    const uint32_t* const ends = row_bounds[1] - row_base;
    // No block is in flight during the rescan: use the CTA's first slot.
    const int64_t row_delta =
        slot_row_delta(kSlotsPerCta * blockIdx.x, row_base);
    const RescanBuffers block_buffers{
        rescan.retained + row_delta * kRetainedPerRow,
        rescan.retained_indices + row_delta * kRetainedPerRow};
    rescan::rescan_block(dense::Scheduler(vblock, rows, keys, starts, ends),
                         block_buffers, out, topk, tq, tk, ts, tw);
    __syncthreads();
    if (threadIdx.x == 0)
      dense::invalidate_barriers(
          *reinterpret_cast<dense::SharedStorage*>(smem_buffer));
    __syncthreads();
    // The rescan writes absolute indices for every row of the block.
    make_relative(out, topk, rows, row_base, starts_g, threadIdx.x, kNumThreads,
                  [](uint32_t) { return false; });
    cur = uint32_t(__ldcg(defer_next + vblock));
    // Order the generic mbarrier.inval above before the TMA writes of the
    // next rescan block or the next epoch.
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
  }
  // The loop ran at least once and ended with a barrier.
  if (threadIdx.x == 0) {
    defer_head = kTerm;
    pause_req = 0;
  }
}  // deferred blocks
more = epoch_kind != kTerm;
__syncthreads();
