// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Runtime-compiled (nvcc JIT) host entry of the GLM-5.3 long-context indexer:
// the fused FP8 MQA-logits + top-k prefill kernel of
// csrc/attention/dsa/fused_mqa_topk (vLLM c2cc003c), built at run time so a
// patch on the nightly container can change it without rebuilding vLLM's
// compiled extensions. A plain C ABI (raw pointers + the CUDA stream) loaded
// with ctypes; the Python side (jit.py) owns the tensor checks.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

#include "constants.h"
#include "persistent_kernel.cuh"
#include "split.cuh"

namespace {

using fused_mqa_topk::kBlockRows;
using fused_mqa_topk::kCandidatesPerRow;
using fused_mqa_topk::kHeadDim;
using fused_mqa_topk::kMaxKeys;
using fused_mqa_topk::kNumHeads;
using fused_mqa_topk::kNumThreads;
using fused_mqa_topk::kRetainedPerRow;
using fused_mqa_topk::kSlotsPerCta;
using fused_mqa_topk::kTileKeys;
namespace persist = fused_mqa_topk::persist;

PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static const PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status;
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &status);
    if (err != cudaSuccess || status != cudaDriverEntryPointSuccess)
      return static_cast<PFN_cuTensorMapEncodeTiled_v12000>(nullptr);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

int make_2d(CUtensorMap* tm, void* ptr, CUtensorMapDataType dt, int elem_size,
            int gmem_inner, int gmem_outer, int smem_inner, int smem_outer,
            long gmem_outer_stride, int swizzle_mode) {
  if (swizzle_mode != 0) smem_inner = swizzle_mode / elem_size;
  const cuuint64_t gdims[2] = {(cuuint64_t)gmem_inner, (cuuint64_t)gmem_outer};
  const cuuint32_t sdims[2] = {(cuuint32_t)smem_inner, (cuuint32_t)smem_outer};
  const cuuint64_t gstrides[1] = {(cuuint64_t)(gmem_outer_stride * elem_size)};
  const cuuint32_t estrides[2] = {1, 1};
  CUtensorMapSwizzle swizzle = swizzle_mode == 128  ? CU_TENSOR_MAP_SWIZZLE_128B
                               : swizzle_mode == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                               : swizzle_mode == 32
                                   ? CU_TENSOR_MAP_SWIZZLE_32B
                                   : CU_TENSOR_MAP_SWIZZLE_NONE;
  auto fn = encode_tiled();
  if (!fn) return -1;
  CUresult r = fn(tm, dt, 2, ptr, gdims, gstrides, sdims, estrides,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : -2;
}

int make_strided_kv(CUtensorMap* tm, void* ptr, uint32_t groups,
                    uint32_t stride) {
  constexpr uint64_t kRowBytes = kHeadDim;
  const cuuint64_t gdims[3] = {kRowBytes, groups, stride};
  const cuuint64_t gstrides[2] = {kRowBytes * stride, kRowBytes};
  const cuuint32_t box[3] = {kRowBytes, kTileKeys, 1};
  const cuuint32_t estrides[3] = {1, 1, 1};
  auto fn = encode_tiled();
  if (!fn) return -1;
  CUresult r = fn(tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, ptr, gdims, gstrides,
                  box, estrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : -3;
}

constexpr uint32_t kLongContextKeys = 131072;
using PersistentKernel =
    decltype(&persist::fused_mqa_topk_fp8_prefill_kernel<16, 2048>);

// Interval (scan tiles per candidate handoff) per key count (`interval` > 0
// overrides the stock rule), for the launch mode `mode`.
template <uint32_t Mode>
PersistentKernel kernel_for(uint32_t keys, int interval) {
  using namespace persist;
  if (Mode == kModeSample || Mode == kModeRescan)  // no scan tiles: one copy
    return fused_mqa_topk_fp8_prefill_kernel<64, 2048, Mode>;
  const int iv = interval > 0 ? interval
                 : keys <= 32768 ? 16
                 : keys <= kLongContextKeys ? 32
                 : keys <= 524288 ? 64 : 128;
  if (Mode == kModeScan || Mode == kModeScanFused) {
    // these only run long-context chunks (>= 64K keys): 32/64/128
    return iv <= 32 ? fused_mqa_topk_fp8_prefill_kernel<32, 2048, Mode>
           : iv == 64 ? fused_mqa_topk_fp8_prefill_kernel<64, 2048, Mode>
                      : fused_mqa_topk_fp8_prefill_kernel<128, 2048, Mode>;
  }
  return iv == 16   ? fused_mqa_topk_fp8_prefill_kernel<16, 2048, Mode>
         : iv == 32 ? fused_mqa_topk_fp8_prefill_kernel<32, 2048, Mode>
         : iv == 64 ? fused_mqa_topk_fp8_prefill_kernel<64, 2048, Mode>
                    : fused_mqa_topk_fp8_prefill_kernel<128, 2048, Mode>;
}
PersistentKernel persistent_kernel(uint32_t keys, int interval) {
  return kernel_for<persist::kModeLegacy>(keys, interval);
}

int kernel_smem(int device, PersistentKernel kernel, int& smem) {
  constexpr int kRescanSmem = int(sizeof(fused_mqa_topk::dense::SharedStorage) +
                                  sizeof(persist::RescanShared));
  constexpr int kMinSmem = int(
      sizeof(persist::KernelSmem) +
      std::max({sizeof(persist::HandoffRing), sizeof(persist::SampleShared)
#ifdef IX_QEMIT
                , sizeof(persist::QueueRing)
#endif
      }));
  static std::mutex mutex;
  static std::map<std::pair<int, PersistentKernel>, int> cache;
  const std::lock_guard<std::mutex> lock(mutex);
  if (const auto it = cache.find({device, kernel}); it != cache.end()) {
    smem = it->second;
    return 0;
  }
  int max_smem = 0;
  if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                             device) != cudaSuccess)
    return -10;
  cudaFuncAttributes attr;
  if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)) !=
      cudaSuccess)
    return -11;
  const int bytes = std::max(kRescanSmem, max_smem - int(attr.sharedSizeBytes));
  if (bytes < kMinSmem) return -12;
  if (cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           bytes) != cudaSuccess)
    return -13;
  cache.emplace(std::make_pair(device, kernel), bytes);
  smem = bytes;
  return 0;
}

}  // namespace

extern "C" {

// Same contract as torch.ops._C.fused_mqa_topk_prefill (top-k = 2048 only):
// q [rows,32,128] e4m3, k [keys,128] e4m3, scales [keys] f32, weights
// [rows,32] f32, starts/ends [rows] i32, out [rows,2048] i32, workspaces as
// get_fused_mqa_topk_workspaces. `grid_cap` (> 0) caps the persistent grid,
// `interval` (16/32/64/128, 0 = stock rule) and `gate_target`/`gate_rank`
// (0 = stock) are tuning overrides. Returns 0 or a negative error code.
int ix_prefill_launch(void* q, void* k, void* scales, void* weights,
                      void* starts, void* ends, void* out, void* counter,
                      void* values, void* indices, void* retained,
                      void* retained_indices, void* counts, void* defer,
                      long long rows, long long keys, long long slot_rows,
                      int device, int sm_count, void* stream_ptr, int grid_cap,
                      int interval, int gate_target, int gate_rank) {
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (rows <= 0 || rows >= (1ll << 26) || keys <= 0 || keys > kMaxKeys)
    return -1;
  const long long blocks = (rows + kBlockRows - 1) / kBlockRows;
  const uint32_t urows = uint32_t(rows), ukeys = uint32_t(keys),
                 ublocks = uint32_t(blocks), topk = 2048;
  const int head_rows = int(rows) * int(kNumHeads);
  CUtensorMap tq, tk, ts, tw, tks;
  int e = 0;
  e |= make_2d(&tq, q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, kHeadDim, head_rows,
               kHeadDim, kBlockRows * kNumHeads, kHeadDim, 128);
  e |= make_2d(&tk, k, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, kHeadDim, int(keys),
               kHeadDim, kTileKeys, kHeadDim, 128);
  e |= make_2d(&ts, scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, int(keys), 1,
               kTileKeys, 1, 0, 0);
  e |= make_2d(&tw, weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, kNumHeads,
               int(rows), kNumHeads, kBlockRows, kNumHeads, 0);
  if (e) return -2;
  constexpr long long kCtaRows = kSlotsPerCta * kBlockRows;
  long long g = std::min<long long>({(long long)sm_count, blocks,
                                     slot_rows / kCtaRows});
  if (grid_cap > 0) g = std::min<long long>(g, grid_cap);
  if (g <= 0) return -3;
  const uint32_t grid = uint32_t(g);

  // Gate sample (stock tuning unless overridden).
  struct Gate {
    uint32_t target, rank;
  };
  const bool long_ctx = ukeys > kLongContextKeys;
  Gate gate = long_ctx ? Gate{4096, 64} : Gate{3072, 64};
  if (gate_target > 0) gate.target = uint32_t(gate_target);
  if (gate_rank > 0) gate.rank = uint32_t(gate_rank);
  const uint64_t tile = kTileKeys;
  const uint32_t rank_tiles = std::max(
      1u, uint32_t((uint64_t(gate.rank) * ukeys + tile * gate.target - 1) /
                   (tile * gate.target)));
  const uint32_t sample_tiles =
      long_ctx ? std::min(32u, std::max(16u, rank_tiles)) : rank_tiles;
  const uint32_t sample_stride =
      std::max(1u, uint32_t((ukeys + tile * sample_tiles - 1) /
                            (tile * sample_tiles)));
  const uint32_t sample_groups =
      (ukeys - sample_stride / 2 + sample_stride - 1) / sample_stride;
  PersistentKernel kernel = persistent_kernel(ukeys, interval);
  int smem = 0;
  if (int r = kernel_smem(device, kernel, smem); r) return r;
  const uint32_t phase_bytes = uint32_t(smem) - persist::kSelBase;
  if (make_strided_kv(&tks, k, sample_groups, sample_stride)) return -4;
  const fused_mqa_topk::rescan::RescanBuffers rescan{
      static_cast<float*>(retained), static_cast<int*>(retained_indices)};
  kernel<<<grid, kNumThreads, smem, stream>>>(
      urows, ukeys, static_cast<const uint32_t*>(starts),
      static_cast<const uint32_t*>(ends), static_cast<int*>(out),
      static_cast<uint16_t*>(values), static_cast<int*>(indices),
      static_cast<int*>(counts), rescan, phase_bytes, gate.target,
      sample_stride, sample_groups, sample_tiles,
      static_cast<const float*>(scales), tks, tq, ts, tk, tw, ublocks,
      static_cast<uint32_t*>(counter), static_cast<int*>(defer),
      persist::SplitArgs{persist::kModeLegacy, nullptr, nullptr, nullptr,
                         nullptr, nullptr, nullptr, nullptr});
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "ix_prefill_launch: %s\n", cudaGetErrorString(err));
    return -100;
  }
  return 0;
}

// Split-K pipeline over row groups of `group_rows` rows (multiple of 8):
// plan -> SAMPLE (per-row gates) -> SCAN (balanced units, candidates into
// per-row slabs) -> select (exact top-K per row) -> RESCAN (flagged blocks).
// Workspace (all device, caller-owned):
//   counter [2] u32 (zeroed; kernels leave it zeroed), vals [group_rows *
//   kCandidatesPerRow] u16, idxs [same] i32, retained / retained_indices
//   [8 * 2 * SMs, 4096] f32 / i32, counts [group_rows] i32, gates [group_rows]
//   f32, units [3 * max_units + 1] u32, tiles [group blocks] u32, flags
//   [2 * group blocks + 1] u32.
int ix_split_launch(void* q, void* k, void* scales, void* weights, void* starts,
                    void* ends, void* out, void* counter, void* vals,
                    void* idxs, void* retained, void* retained_indices,
                    void* counts, void* gates, void* units, void* tiles,
                    void* flags, long long rows, long long keys,
                    long long group_rows, long long max_units, int device,
                    int sm_count, void* stream_ptr, int unit_tiles,
                    int target_units, int interval, int phases) {
  // phases: bit 0 SAMPLE, 1 SCAN, 2 select, 3 RESCAN (all = 15; for timing)
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (rows <= 0 || rows >= (1ll << 26) || keys <= 0 || keys > kMaxKeys ||
      group_rows <= 0 || group_rows % kBlockRows)
    return -1;
  const uint32_t ukeys = uint32_t(keys), topk = 2048;
  CUtensorMap tk, ts, tks;
  int e = 0;
  e |= make_2d(&tk, k, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, kHeadDim, int(keys),
               kHeadDim, kTileKeys, kHeadDim, 128);
  e |= make_2d(&ts, scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, int(keys), 1,
               kTileKeys, 1, 0, 0);
  if (e) return -2;
  const bool long_ctx = ukeys > kLongContextKeys;
  const uint32_t g_target = long_ctx ? 4096u : 3072u, g_rank = 64u;
  const uint64_t tile = kTileKeys;
  const uint32_t rank_tiles = std::max(
      1u, uint32_t((uint64_t(g_rank) * ukeys + tile * g_target - 1) /
                   (tile * g_target)));
  const uint32_t sample_tiles =
      long_ctx ? std::min(32u, std::max(16u, rank_tiles)) : rank_tiles;
  const uint32_t sample_stride = std::max(
      1u, uint32_t((ukeys + tile * sample_tiles - 1) / (tile * sample_tiles)));
  const uint32_t sample_groups =
      (ukeys - sample_stride / 2 + sample_stride - 1) / sample_stride;
  if (make_strided_kv(&tks, k, sample_groups, sample_stride)) return -4;
  PersistentKernel kernels[4] = {
      nullptr, kernel_for<persist::kModeSample>(ukeys, interval),
      kernel_for<persist::kModeScan>(ukeys, interval),
      kernel_for<persist::kModeRescan>(ukeys, interval)};
  int smem = 0;
  for (int m = 1; m < 4; ++m)
    if (int r = kernel_smem(device, kernels[m], smem); r) return r;
  const uint32_t phase_bytes = uint32_t(smem) - persist::kSelBase;
  const fused_mqa_topk::rescan::RescanBuffers rescan{
      static_cast<float*>(retained), static_cast<int*>(retained_indices)};
  uint32_t* const u = static_cast<uint32_t*>(units);
  uint32_t* const unit_block = u;
  uint32_t* const unit_t0 = u + max_units;
  uint32_t* const unit_t1 = u + 2 * max_units;
  uint32_t* const num_units = u + 3 * max_units;
  for (long long g0 = 0; g0 < rows; g0 += group_rows) {
    const long long grows = std::min(group_rows, rows - g0);
    const uint32_t ug = uint32_t(grows);
    const uint32_t nb = uint32_t((grows + kBlockRows - 1) / kBlockRows);
    uint32_t* const flag_count = static_cast<uint32_t*>(flags);
    uint32_t* const flag_list = flag_count + 1;
    uint32_t* const block_flagged = flag_list + nb;
    auto* qg = static_cast<uint8_t*>(q) + g0 * kNumHeads * kHeadDim;
    auto* wg = static_cast<float*>(weights) + g0 * kNumHeads;
    auto* sg = static_cast<const uint32_t*>(starts) + g0;
    auto* eg = static_cast<const uint32_t*>(ends) + g0;
    int* og = static_cast<int*>(out) + g0 * topk;
    CUtensorMap tq, tw;
    e = make_2d(&tq, qg, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, kHeadDim,
                int(grows) * int(kNumHeads), kHeadDim, kBlockRows * kNumHeads,
                kHeadDim, 128);
    e |= make_2d(&tw, wg, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, kNumHeads,
                 int(grows), kNumHeads, kBlockRows, kNumHeads, 0);
    if (e) return -5;
    if (cudaMemsetAsync(counts, 0, sizeof(int) * grows, stream) != cudaSuccess ||
        cudaMemsetAsync(block_flagged, 0, sizeof(uint32_t) * nb, stream) !=
            cudaSuccess)
      return -6;
    fused_mqa_topk::split::ix_plan_kernel<<<1, fused_mqa_topk::split::kPlanThreads,
                                           0, stream>>>(
        sg, eg, ug, ukeys, nb, topk, uint32_t(unit_tiles),
        uint32_t(target_units > 0 ? target_units : 6 * sm_count),
        uint32_t(max_units), static_cast<uint32_t*>(tiles), unit_block,
        unit_t0, unit_t1, num_units, flag_count);
    persist::SplitArgs sa{persist::kModeSample, unit_block, unit_t0, unit_t1,
                          num_units, static_cast<float*>(gates), flag_list,
                          flag_count};
    const uint32_t grid_blocks = uint32_t(std::min<long long>(sm_count, nb));
    auto launch = [&](uint32_t grid, uint32_t mode) {
      sa.mode = mode;
      int msmem = 0;
      kernel_smem(device, kernels[mode], msmem);
      kernels[mode]<<<grid, kNumThreads, msmem, stream>>>(
          ug, ukeys, sg, eg, og, static_cast<uint16_t*>(vals),
          static_cast<int*>(idxs), static_cast<int*>(counts), rescan,
          uint32_t(msmem) - persist::kSelBase, g_target, sample_stride,
          sample_groups, sample_tiles,
          static_cast<const float*>(scales), tks, tq, ts, tk, tw, nb,
          static_cast<uint32_t*>(counter), nullptr, sa);
      (void)phase_bytes;
    };
    if (phases & 1) launch(grid_blocks, persist::kModeSample);
    if (phases & 2) launch(uint32_t(sm_count), persist::kModeScan);
    if (phases & 4)
      fused_mqa_topk::split::ix_select_kernel<kCandidatesPerRow>
          <<<ug, fused_mqa_topk::split::kSelThreads, 0, stream>>>(
              sg, eg, ug, ukeys, topk, static_cast<const uint16_t*>(vals),
              static_cast<const int32_t*>(idxs),
              static_cast<const int*>(counts), og, flag_count, flag_list,
              block_flagged);
    if (phases & 8) launch(uint32_t(sm_count), persist::kModeRescan);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      fprintf(stderr, "ix_split_launch: %s\n", cudaGetErrorString(err));
      return -100;
    }
  }
  return 0;
}

// Fused pipeline over the whole call: SCAN_FUSED (stock block claims and
// sample gates, candidates into per-row slabs, no in-kernel selection) ->
// select (exact top-K per row) -> RESCAN (flagged blocks). Workspace as for
// ix_split_launch with group_rows = rows (rounded up to 8); `units`/`tiles`
// unused.
int ix_fused_launch(void* q, void* k, void* scales, void* weights, void* starts,
                    void* ends, void* out, void* counter, void* vals,
                    void* idxs, void* retained, void* retained_indices,
                    void* counts, void* flags, long long rows, long long keys,
                    int device, int sm_count, void* stream_ptr, int interval,
                    int phases) {
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (rows <= 0 || rows >= (1ll << 26) || keys <= 0 || keys > kMaxKeys)
    return -1;
  const uint32_t urows = uint32_t(rows), ukeys = uint32_t(keys), topk = 2048;
  const uint32_t nb = uint32_t((rows + kBlockRows - 1) / kBlockRows);
  const int head_rows = int(rows) * int(kNumHeads);
  CUtensorMap tq, tk, ts, tw, tks;
  int e = 0;
  e |= make_2d(&tq, q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, kHeadDim, head_rows,
               kHeadDim, kBlockRows * kNumHeads, kHeadDim, 128);
  e |= make_2d(&tk, k, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, kHeadDim, int(keys),
               kHeadDim, kTileKeys, kHeadDim, 128);
  e |= make_2d(&ts, scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, int(keys), 1,
               kTileKeys, 1, 0, 0);
  e |= make_2d(&tw, weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, kNumHeads,
               int(rows), kNumHeads, kBlockRows, kNumHeads, 0);
  if (e) return -2;
  const bool long_ctx = ukeys > kLongContextKeys;
  const uint32_t g_target = long_ctx ? 4096u : 3072u, g_rank = 64u;
  const uint64_t tile = kTileKeys;
  const uint32_t rank_tiles = std::max(
      1u, uint32_t((uint64_t(g_rank) * ukeys + tile * g_target - 1) /
                   (tile * g_target)));
  const uint32_t sample_tiles =
      long_ctx ? std::min(32u, std::max(16u, rank_tiles)) : rank_tiles;
  const uint32_t sample_stride = std::max(
      1u, uint32_t((ukeys + tile * sample_tiles - 1) / (tile * sample_tiles)));
  const uint32_t sample_groups =
      (ukeys - sample_stride / 2 + sample_stride - 1) / sample_stride;
  if (make_strided_kv(&tks, k, sample_groups, sample_stride)) return -4;
  PersistentKernel kf = kernel_for<persist::kModeScanFused>(ukeys, interval);
  PersistentKernel kr = kernel_for<persist::kModeRescan>(ukeys, interval);
  int smem_f = 0, smem_r = 0;
  if (int r = kernel_smem(device, kf, smem_f); r) return r;
  if (int r = kernel_smem(device, kr, smem_r); r) return r;
  const fused_mqa_topk::rescan::RescanBuffers rescan{
      static_cast<float*>(retained), static_cast<int*>(retained_indices)};
  uint32_t* const flag_count = static_cast<uint32_t*>(flags);
  uint32_t* const flag_list = flag_count + 1;
  uint32_t* const block_flagged = flag_list + nb;
  if (cudaMemsetAsync(flags, 0, sizeof(uint32_t) * (2 * nb + 1), stream) !=
      cudaSuccess)
    return -6;
  persist::SplitArgs sa{persist::kModeScanFused, nullptr, nullptr, nullptr,
                        nullptr, nullptr, flag_list, flag_count};
  const uint32_t grid = uint32_t(std::min<long long>(sm_count, nb));
  if (phases & 1)
    kf<<<grid, kNumThreads, smem_f, stream>>>(
        urows, ukeys, static_cast<const uint32_t*>(starts),
        static_cast<const uint32_t*>(ends), static_cast<int*>(out),
        static_cast<uint16_t*>(vals), static_cast<int*>(idxs),
        static_cast<int*>(counts), rescan,
        uint32_t(smem_f) - persist::kSelBase, g_target, sample_stride,
        sample_groups, sample_tiles, static_cast<const float*>(scales), tks, tq,
        ts, tk, tw, nb, static_cast<uint32_t*>(counter), nullptr, sa);
  if (phases & 2)
    fused_mqa_topk::split::ix_select_kernel<kCandidatesPerRow>
        <<<urows, fused_mqa_topk::split::kSelThreads, 0, stream>>>(
            static_cast<const uint32_t*>(starts),
            static_cast<const uint32_t*>(ends), urows, ukeys, topk,
            static_cast<const uint16_t*>(vals),
            static_cast<const int32_t*>(idxs), static_cast<const int*>(counts),
            static_cast<int*>(out), flag_count, flag_list, block_flagged);
  if (phases & 4) {
    sa.mode = persist::kModeRescan;
    kr<<<uint32_t(sm_count), kNumThreads, smem_r, stream>>>(
        urows, ukeys, static_cast<const uint32_t*>(starts),
        static_cast<const uint32_t*>(ends), static_cast<int*>(out),
        static_cast<uint16_t*>(vals), static_cast<int*>(idxs),
        static_cast<int*>(counts), rescan,
        uint32_t(smem_r) - persist::kSelBase, g_target, sample_stride,
        sample_groups, sample_tiles, static_cast<const float*>(scales), tks, tq,
        ts, tk, tw, nb, static_cast<uint32_t*>(counter), nullptr, sa);
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "ix_fused_launch: %s\n", cudaGetErrorString(err));
    return -100;
  }
  return 0;
}

// IX_STATS builds: copy (and optionally reset) the device stats counters.
int ix_read_stats(unsigned long long* host, int n, int reset) {
#ifdef IX_STATS
  if (cudaMemcpyFromSymbol(host, ix_stats, sizeof(unsigned long long) * n) != cudaSuccess) return -1;
  if (reset) {
    static unsigned long long zeros[64] = {0};
    if (cudaMemcpyToSymbol(ix_stats, zeros, sizeof(zeros)) != cudaSuccess) return -2;
  }
  return 0;
#else
  (void)host; (void)n; (void)reset;
  return -3;
#endif
}

}  // extern "C"
