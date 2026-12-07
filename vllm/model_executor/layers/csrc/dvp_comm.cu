// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// dvp: one-shot collectives for the DP vocab-parallel LM head (dp_vocab_parallel_head.py), any DP
// world size (vLLM's compiled CustomAllreduce Lamport all-gather stops at 16 ranks; DEP32 needs 32).
//
// Built at run time with FlashInfer's JIT toolchain (as moex_tail.cu). Two kernels on one
// symmetric-memory buffer (torch symmetric memory over the DP group: a multicast mapping plus a
// unicast mapping of every peer's buffer):
//
//  * dvp_ag  (all-gather): each rank stores its payload once through the MULTICAST mapping into
//    slot `rank` of the current stage of every rank's buffer (multimem.st: one NVLink hop, the
//    switch replicates), then polls the N slots of its own local buffer and copies them to `out`.
//  * dvp_a2a (all-to-all into the final layout): rank i stores block j of its [N * maxc, S]
//    input (the rows of rank j) into slot i of rank j's buffer through the UNICAST peer mapping;
//    rank j polls slot i and writes it to out[r, i * S + c] ([maxc, N * S]), i.e. the logits of
//    its own rows over the whole vocab, with no permute afterwards. Its own block is copied
//    straight from the input.
//
// Lamport protocol (as vLLM's mnnvl_lamport_all_gather, with a NaN sentinel):
//  * every 32-bit word of a stage is armed with the sentinel 0xFFFFFFFF; a 16-byte packet has
//    landed when none of its four words is the sentinel (32-bit stores are single-copy atomic);
//  * a payload word equal to 0xFFFFFFFF (only possible inside a NaN) is sent as 0x7FFFFFFF, so
//    every non-NaN payload moves bit for bit (signed zeros included);
//  * three stages rotate per call (state[0]); a call re-arms its own copy of the stage used by the
//    previous call (its packet count is kept in state[2 + stage]): this rank has finished reading it,
//    and no peer can write it again before this rank's next call has published;
//  * the last CTA of a call (state[1] arrival count) advances the stage. Device-side state, so
//    the kernels are CUDA-graph safe; every rank must make the same sequence of calls on a
//    channel (the DP vocab-parallel head guarantees it: lock-step DP).
//
// Grids are small enough to be co-resident; every CTA publishes before it polls, so no CTA waits
// on a CTA that cannot run.

#include <cuda_runtime.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace dvp {

constexpr uint32_t kSentinel = 0xFFFFFFFFu;
constexpr uint32_t kSanitized = 0x7FFFFFFFu;
constexpr int kThreads = 128;
constexpr int kSrcPerGroup = 8;  // sources polled per thread (loads in flight)

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 sanitize(uint4 v) {
  v.x = v.x == kSentinel ? kSanitized : v.x;
  v.y = v.y == kSentinel ? kSanitized : v.y;
  v.z = v.z == kSentinel ? kSanitized : v.z;
  v.w = v.w == kSentinel ? kSanitized : v.w;
  return v;
}

__device__ __forceinline__ bool landed(uint4 v) {
  return v.x != kSentinel && v.y != kSentinel && v.z != kSentinel && v.w != kSentinel;
}

__device__ __forceinline__ uint4 ld_volatile(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_multimem(uint4* mc, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(mc), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void st_remote(uint4* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// End of a call: the last CTA records the packet count of this stage (re-armed two calls later)
// and advances the stage.
__device__ __forceinline__ void finish(uint32_t* state, int stage, uint32_t received_pkts) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t total = gridDim.x * gridDim.y;
    __threadfence();
    uint32_t old = atomicAdd(&state[1], 1u);
    if (old == total - 1) {
      state[2 + stage] = received_pkts;
      state[0] = (stage + 1) % 3;
      state[1] = 0;
      __threadfence();
    }
  }
}

struct AgParams {
  const uint4* in;     // this rank's payload, n_pkt packets
  uint4* out;          // [N][n_pkt]
  uint4* mc;           // multicast alias of the channel's stage 0
  uint4* local;        // this rank's unicast alias of the channel's stage 0
  uint32_t* state;     // [0] stage, [1] arrivals, [2..4] packets to re-arm per stage
  int64_t stage_pkts;  // packets per stage
  int n_pkt, rank, world, use_mc;
  const uint64_t* peers;  // unicast stage-0 address of every rank (when !use_mc)
};

// grid (ceil(n_pkt / 128), ceil(world / 8)); thread (x, g) owns packet p of sources 8g .. 8g + 7.
__global__ void __launch_bounds__(kThreads) dvp_ag_kernel(AgParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  int const dirty = (stage + 2) % 3;
  uint32_t const dirty_n = a.state[2 + dirty];
  uint4* cur_local = a.local + stage * a.stage_pkts;
  uint4* dirty_local = a.local + dirty * a.stage_pkts;
  int const p = blockIdx.x * kThreads + threadIdx.x;
  int const g = blockIdx.y;
  uint4 mine = make_uint4(0, 0, 0, 0);
  if (p < a.n_pkt) {
    mine = a.in[p];
    if (g == 0) {
      int64_t const off = stage * a.stage_pkts + static_cast<int64_t>(a.rank) * a.n_pkt + p;
      uint4 const s = sanitize(mine);
      if (a.use_mc) {
        st_multimem(a.mc + off, s);
      } else {
        for (int r = 0; r < a.world; ++r) {
          if (r != a.rank) st_remote(reinterpret_cast<uint4*>(a.peers[r]) + off, s);
        }
      }
    }
  }
  pdl_trigger();
  // Re-arm the stage of two calls ago.
  {
    int64_t const tid = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kThreads + threadIdx.x;
    int64_t const stride = static_cast<int64_t>(gridDim.x) * gridDim.y * kThreads;
    uint4 const sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    for (int64_t i = tid; i < dirty_n; i += stride) dirty_local[i] = sent;
  }
  if (p < a.n_pkt) {
    int const s0 = g * kSrcPerGroup;
    uint4 v[kSrcPerGroup];
#pragma unroll
    for (int j = 0; j < kSrcPerGroup; ++j) {
      int const s = s0 + j;
      if (s < a.world && s != a.rank) v[j] = ld_volatile(cur_local + static_cast<int64_t>(s) * a.n_pkt + p);
    }
#pragma unroll
    for (int j = 0; j < kSrcPerGroup; ++j) {
      int const s = s0 + j;
      if (s >= a.world) continue;
      uint4* dst = a.out + static_cast<int64_t>(s) * a.n_pkt + p;
      if (s == a.rank) {
        *dst = mine;
        continue;
      }
      uint4 x = v[j];
      while (!landed(x)) x = ld_volatile(cur_local + static_cast<int64_t>(s) * a.n_pkt + p);
      *dst = x;
    }
  }
  finish(a.state, stage, static_cast<uint32_t>(a.world) * a.n_pkt);
}

struct A2aParams {
  const uint4* in;        // [N * maxc, S] -> N blocks of blk packets (block j = rows of rank j)
  uint4* out;             // [maxc, N * S]
  uint4* local;           // this rank's unicast alias of the channel's stage 0
  const uint64_t* peers;  // unicast stage-0 address of every rank's channel
  uint32_t* state;
  int64_t stage_pkts;
  int blk;     // packets per block = maxc * row_pkts
  int row_pkts;  // S / 8
  int rank, world;
};

// 1-D grid, grid-stride: phase 1 pushes the N - 1 remote blocks, phase 2 re-arms, phase 3 polls the
// N - 1 incoming blocks (and copies its own block) into the final layout.
__global__ void __launch_bounds__(kThreads) dvp_a2a_kernel(A2aParams a) {
  pdl_wait();
  int const stage = static_cast<int>(*reinterpret_cast<volatile uint32_t*>(&a.state[0]));
  int const dirty = (stage + 2) % 3;
  uint32_t const dirty_n = a.state[2 + dirty];
  int64_t const tid = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(gridDim.x) * kThreads;
  int64_t const total = static_cast<int64_t>(a.world) * a.blk;
  int64_t const slot = stage * a.stage_pkts + static_cast<int64_t>(a.rank) * a.blk;
  // Phase 1: block j of the input -> slot `rank` of rank j's current stage.
  for (int64_t q = tid; q < total; q += stride) {
    int const j = static_cast<int>(q / a.blk);
    if (j == a.rank) continue;
    int64_t const w = q - static_cast<int64_t>(j) * a.blk;
    st_remote(reinterpret_cast<uint4*>(a.peers[j]) + slot + w, sanitize(a.in[q]));
  }
  pdl_trigger();
  {
    uint4 const sent = make_uint4(kSentinel, kSentinel, kSentinel, kSentinel);
    uint4* dirty_local = a.local + dirty * a.stage_pkts;
    for (int64_t i = tid; i < dirty_n; i += stride) dirty_local[i] = sent;
  }
  // Phase 3: source block i (rows of this rank, vocab slice of rank i) -> out[r, i * S + c].
  uint4* cur_local = a.local + stage * a.stage_pkts;
  int64_t const out_row = static_cast<int64_t>(a.world) * a.row_pkts;
  for (int64_t q = tid; q < total; q += stride) {
    int const i = static_cast<int>(q / a.blk);
    int64_t const w = q - static_cast<int64_t>(i) * a.blk;
    int const r = static_cast<int>(w / a.row_pkts);
    int const c = static_cast<int>(w - static_cast<int64_t>(r) * a.row_pkts);
    uint4 x;
    if (i == a.rank) {
      x = a.in[static_cast<int64_t>(a.rank) * a.blk + w];
    } else {
      uint4 const* src = cur_local + q;
      x = ld_volatile(src);
      while (!landed(x)) x = ld_volatile(src);
    }
    a.out[r * out_row + static_cast<int64_t>(i) * a.row_pkts + c] = x;
  }
  finish(a.state, stage, static_cast<uint32_t>(total));
}

template <typename K, typename P>
void launch(K kernel, dim3 grid, P const& params, bool pdl, cudaStream_t stream) {
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, params);
  TVM_FFI_ICHECK(err == cudaSuccess) << "dvp kernel launch failed: " << cudaGetErrorString(err);
}

}  // namespace dvp

// inp: this rank's payload (any dtype, contiguous, nbytes % 16 == 0); out: world x that, contiguous.
// min_ctas (kdraft K1): launch at least this many CTAs. Every call re-arms the stage of the previous
// call with its own grid; a 2-CTA (value, id) pair gather re-arming the previous draft-row gather's
// 3.1 MB stage (DEP16 L16) ran ~27 us instead of ~11 (SM store rate). Extra CTAs only re-arm.
void dvp_all_gather(TensorView inp, TensorView out, int64_t mc_base, int64_t local_base, TensorView state,
                    int64_t stage_bytes, int64_t rank, int64_t world, int64_t nbytes, TensorView peers,
                    bool use_mc, bool pdl, int64_t min_ctas) {
  TVM_FFI_ICHECK(nbytes % 16 == 0 && nbytes > 0) << "dvp_all_gather: payload must be a positive multiple of 16 bytes";
  TVM_FFI_ICHECK(nbytes * world <= stage_bytes) << "dvp_all_gather: payload exceeds the stage";
  TVM_FFI_ICHECK(state.dtype() == dl_int32 || state.dtype() == dl_uint32);
  dvp::AgParams a;
  a.in = static_cast<uint4 const*>(inp.data_ptr());
  a.out = static_cast<uint4*>(out.data_ptr());
  a.mc = reinterpret_cast<uint4*>(mc_base);
  a.local = reinterpret_cast<uint4*>(local_base);
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.n_pkt = static_cast<int>(nbytes / 16);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  a.use_mc = use_mc ? 1 : 0;
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  int64_t const gy = (a.world + dvp::kSrcPerGroup - 1) / dvp::kSrcPerGroup;
  int64_t gx = (a.n_pkt + dvp::kThreads - 1) / dvp::kThreads;
  if (min_ctas > 0) {
    int64_t const want = (min_ctas + gy - 1) / gy;
    if (gx < want) gx = want;
  }
  dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  dvp::launch(dvp::dvp_ag_kernel, grid, a, pdl, get_current_stream());
}

// inp: [world * maxc, S] (2-byte dtype, row-major); out: [maxc, world * S]; S % 8 == 0.
void dvp_all_to_all(TensorView inp, TensorView out, int64_t local_base, TensorView peers, TensorView state,
                    int64_t stage_bytes, int64_t rank, int64_t world, int64_t maxc, int64_t row_bytes,
                    int64_t ctas, bool pdl) {
  TVM_FFI_ICHECK(row_bytes % 16 == 0 && maxc > 0) << "dvp_all_to_all: rows must be multiples of 16 bytes";
  int64_t const blk = maxc * (row_bytes / 16);
  TVM_FFI_ICHECK(blk * world * 16 <= stage_bytes) << "dvp_all_to_all: payload exceeds the stage";
  dvp::A2aParams a;
  a.in = static_cast<uint4 const*>(inp.data_ptr());
  a.out = static_cast<uint4*>(out.data_ptr());
  a.local = reinterpret_cast<uint4*>(local_base);
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  a.state = static_cast<uint32_t*>(state.data_ptr());
  a.stage_pkts = stage_bytes / 16;
  a.blk = static_cast<int>(blk);
  a.row_pkts = static_cast<int>(row_bytes / 16);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  int64_t const total = blk * world;
  int64_t want = (total + dvp::kThreads * 4 - 1) / (dvp::kThreads * 4);
  if (want > ctas) want = ctas;
  if (want < 1) want = 1;
  dvp::launch(dvp::dvp_a2a_kernel, dim3(static_cast<unsigned>(want)), a, pdl, get_current_stream());
}

// ================================================================================================
// dvp v3 (kdraft2): bulk-copy transport with completion counters (VLLM_DVP_COMM_V=3).
//
// v1 moves every 16-byte packet with an SM store, the receiver polls every packet for the Lamport
// sentinel and later re-arms the whole stage with sentinels. In the HT decode step (DEP16 L16 K3)
// the verify all-to-all moves 18.6 MB per rank in ~51 us (~365 GB/s each way) and the verify row
// gather 11.8 MB per rank in ~28 us (~420 GB/s in): about half the NVLink rate.
//
// v3 keeps the outer protocol (device-side stage state, every CTA publishes before it waits,
// CUDA-graph safe, every rank makes the same calls in the same order) and changes the transport:
//  * payload: bulk async copies (cp.async.bulk global -> shared -> peer global, one engine op per
//    chunk) or, for the multicast gather, SM multimem stores (mode 0);
//  * completion: one 64-bit counter per (receiver, sender) in symmetric memory that only grows.
//    A sender adds the number of 16-byte packets it delivered to a receiver once they are
//    complete (bulk wait_group 0 + proxy fence, or a system fence for SM stores) with a
//    red.release.sys; the receiver waits (ld.acquire.sys) until the counter reaches the cumulative
//    target state[2] + this call's packets per sender, then copies that sender's block out
//    (pipelined per sender). No sentinels, no re-arm, no sanitizing: every bit moves unchanged.
//  * two stages per channel suffice: a sender writes call c + 2's stage only after it received
//    every rank's call c + 1 data, which a rank sends only after its call c kernel completed.
namespace dvp3 {

constexpr int kThreads = 256;
constexpr int kSlots = 8;   // shared-memory ring slots per CTA (bulk modes)
constexpr int kLag = 4;     // bulk stores allowed in flight (reading their slot) per CTA
constexpr int kStages = 2;
constexpr int kPiece = 16384;  // receive copy granularity (bytes)

__device__ __forceinline__ uint32_t saddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(saddr(bar)) : "memory");
}

__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done)
        : "r"(saddr(bar)), "r"(parity)
        : "memory");
  }
}

// global -> shared (this CTA), completion counted on `bar`
__device__ __forceinline__ void bulk_g2s(void* smem, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   saddr(smem)),
               "l"(src), "r"(bytes), "r"(saddr(bar))
               : "memory");
}

// shared -> global (a peer's memory through its unicast mapping)
__device__ __forceinline__ void bulk_s2g(void* dst, const void* smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(saddr(smem)),
               "r"(bytes)
               : "memory");
}

#ifdef DVP3_MC_BULK
// shared -> global through a multicast mapping (every member receives the bytes)
__device__ __forceinline__ void bulk_s2g_mc(void* mc, const void* smem, uint32_t bytes) {
  asm volatile("multimem.cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(mc),
               "r"(saddr(smem)), "r"(bytes)
               : "memory");
}
#endif

__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }

template <int N>
__device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
}

template <int N>
__device__ __forceinline__ void bulk_wait_all() {
  asm volatile("cp.async.bulk.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void red_release_sys(uint64_t* p, uint64_t v) {
  asm volatile("red.release.sys.global.add.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void mc_red_release_sys(uint64_t* mc, uint64_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.red.release.sys.global.add.u64 [%0], %1;" ::"l"(mc), "l"(v) : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_cg(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_mc(uint4* mc, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(mc), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

// Copy `bytes` (multiple of 16) with the whole CTA, 4 packets per thread in flight.
__device__ __forceinline__ void cta_copy(uint4* dst, const uint4* src, int64_t bytes) {
  int64_t const n = bytes / 16;
  int64_t p = threadIdx.x;
  for (; p + 3 * blockDim.x < n; p += 4 * blockDim.x) {
    uint4 const v0 = ld_cg(src + p);
    uint4 const v1 = ld_cg(src + p + blockDim.x);
    uint4 const v2 = ld_cg(src + p + 2 * blockDim.x);
    uint4 const v3 = ld_cg(src + p + 3 * blockDim.x);
    dst[p] = v0;
    dst[p + blockDim.x] = v1;
    dst[p + 2 * blockDim.x] = v2;
    dst[p + 3 * blockDim.x] = v3;
  }
  for (; p < n; p += blockDim.x) dst[p] = ld_cg(src + p);
}

// Wait (thread 0, then the CTA) until sender `src` delivered this call's `target` packets into this
// call's counter. Counters alternate by call parity, so a fast sender's next call cannot complete this
// one's count; finish() re-zeroes this parity's counters once every CTA has passed its waits (several
// CTAs may wait on one sender in copy-out mode).
__device__ __forceinline__ void wait_source(const uint64_t* cnt, int src, uint64_t target, uint32_t* ready) {
  if (threadIdx.x == 0 && !(*ready & (1u << src))) {
    while (ld_acquire_sys(cnt + src) < target) {
    }
    *ready |= 1u << src;
  }
  __syncthreads();
}

// Last CTA: every CTA has passed its waits, so every sender's increments for this call have landed in
// this parity's counters: re-zero them (senders add to them again two calls from now, after they saw
// this rank's next call, which starts only after this kernel completed), flip the parity, advance the
// stage.
__device__ __forceinline__ void finish(uint64_t* state, int stage, int nstages, uint64_t const* cnt_par,
                                       int world) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    unsigned long long const total = gridDim.x;
    unsigned long long const old = atomicAdd(reinterpret_cast<unsigned long long*>(&state[1]), 1ull);
    if (old == total - 1) {
      for (int i = 0; i < world; ++i) {
        *reinterpret_cast<volatile uint64_t*>(const_cast<uint64_t*>(cnt_par) + i) = 0ull;
      }
      state[2] ^= 1ull;
      state[0] = static_cast<uint64_t>((stage + 1) % nstages);
      state[1] = 0;
      __threadfence();
    }
  }
}

struct Ring {
  uint8_t* base;
  int slot_bytes;
  __device__ __forceinline__ uint8_t* slot(int k) const { return base + static_cast<int64_t>(k % kSlots) * slot_bytes; }
};

// Bulk send pipeline run by one thread: item k is loaded into ring slot k % kSlots (kSlots - kLag items
// ahead), then `emit(k, slot)` issues its bulk store(s) and the group is committed.
template <typename ItemFn, typename EmitFn>
__device__ __forceinline__ void bulk_pipeline(int n, Ring ring, uint64_t* bars, ItemFn item, EmitFn emit) {
  for (int k = 0; k < n && k < kSlots; ++k) {
    const uint8_t* src;
    uint32_t bytes;
    item(k, src, bytes);
    mbar_expect_tx(&bars[k], bytes);
    bulk_g2s(ring.slot(k), src, bytes, &bars[k]);
  }
  for (int k = 0; k < n; ++k) {
    mbar_wait(&bars[k % kSlots], static_cast<uint32_t>((k / kSlots) & 1));
    fence_proxy_async_smem();
    emit(k, ring.slot(k));
    bulk_commit();
    int const r = k - kLag;
    if (r >= 0 && r + kSlots < n) {
      bulk_wait_read<kLag>();
      int const m = r + kSlots;
      const uint8_t* src;
      uint32_t bytes;
      item(m, src, bytes);
      mbar_expect_tx(&bars[m % kSlots], bytes);
      bulk_g2s(ring.slot(m), src, bytes, &bars[m % kSlots]);
    }
  }
  bulk_wait_all<0>();
  fence_proxy_async_global();
}

struct Ag3Params {
  const uint8_t* in;        // this rank's payload (nbytes)
  uint8_t* out;             // [world][nbytes] (copy-out mode) or nullptr (zero copy: the stage is the output)
  const uint64_t* peers;    // stage-0 base of the gather region on every rank (unicast)
  const uint64_t* pcnt;     // gather counters [world] on every rank (unicast)
  const uint64_t* cnt;      // this rank's gather counters
  uint8_t* mc;              // multicast alias of the gather region's stage 0
  uint64_t* mc_cnt;         // multicast alias of the gather counters
  uint64_t* state;          // [0] stage, [1] arrivals, [2] packets received per sender so far
  int64_t stage_bytes;
  int nbytes, rank, world, chunk, mode;  // mode 0: SM multimem stores, 1: bulk fan-out, 2: bulk multicast
  int zero_copy;            // 1: stage 0 only, no copy-out (the caller reads the stage)
};

__global__ void __launch_bounds__(kThreads) ag3_kernel(Ag3Params a) {
  extern __shared__ __align__(128) uint8_t ring_smem[];
  __shared__ uint64_t bars[kSlots];
  __shared__ uint32_t ready;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int const stage = a.zero_copy ? 0 : static_cast<int>(*reinterpret_cast<volatile uint64_t*>(&a.state[0]));
  int const par = static_cast<int>(*reinterpret_cast<volatile uint64_t*>(&a.state[2]) & 1ull);
  int64_t const n_pkt = a.nbytes / 16;
  uint64_t const target = static_cast<uint64_t>(n_pkt);
  uint64_t const* cnt = a.cnt + par * a.world;           // this call's counters [world]
  int64_t const cpar = static_cast<int64_t>(par) * a.world;  // offset of this call's counters
  int64_t const slot_off = stage * a.stage_bytes + static_cast<int64_t>(a.rank) * a.nbytes;
  if (threadIdx.x == 0) {
    ready = 0;
    if (a.mode != 0) {
      for (int s = 0; s < kSlots; ++s) mbar_init(&bars[s]);
      mbar_fence_init();
    }
  }
  __syncthreads();
  // ---- send (multicast modes also land in this rank's own slot)
  if (a.mode == 0) {
    int64_t const p0 = n_pkt * blockIdx.x / gridDim.x;
    int64_t const p1 = n_pkt * (blockIdx.x + 1) / gridDim.x;
    uint4 const* in = reinterpret_cast<uint4 const*>(a.in);
    uint4* mc = reinterpret_cast<uint4*>(a.mc + slot_off);
    int64_t p = p0 + threadIdx.x;
    for (; p + 3 * blockDim.x < p1; p += 4 * blockDim.x) {
      uint4 const v0 = ld_cg(in + p);
      uint4 const v1 = ld_cg(in + p + blockDim.x);
      uint4 const v2 = ld_cg(in + p + 2 * blockDim.x);
      uint4 const v3 = ld_cg(in + p + 3 * blockDim.x);
      st_mc(mc + p, v0);
      st_mc(mc + p + blockDim.x, v1);
      st_mc(mc + p + 2 * blockDim.x, v2);
      st_mc(mc + p + 3 * blockDim.x, v3);
    }
    for (; p < p1; p += blockDim.x) st_mc(mc + p, ld_cg(in + p));
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && p1 > p0) mc_red_release_sys(a.mc_cnt + cpar + a.rank, static_cast<uint64_t>(p1 - p0));
  } else {
    int64_t const n_ch = (a.nbytes + a.chunk - 1) / a.chunk;
    int64_t const c0 = n_ch * blockIdx.x / gridDim.x;
    int64_t const c1 = n_ch * (blockIdx.x + 1) / gridDim.x;
    if (threadIdx.x == 0 && c1 > c0) {
      Ring ring{ring_smem, (a.chunk + 127) / 128 * 128};
      int const d0 = a.zero_copy ? 0 : 1;  // fan-out: zero copy also stores this rank's own slot
      auto item = [&](int k, const uint8_t*& src, uint32_t& bytes) {
        int64_t const off = (c0 + k) * a.chunk;
        src = a.in + off;
        bytes = static_cast<uint32_t>(min(static_cast<int64_t>(a.chunk), a.nbytes - off));
      };
      auto emit = [&](int k, const uint8_t* smem) {
        int64_t const off = (c0 + k) * a.chunk;
        uint32_t const bytes = static_cast<uint32_t>(min(static_cast<int64_t>(a.chunk), a.nbytes - off));
        if (a.mode == 2) {
#ifdef DVP3_MC_BULK
          bulk_s2g_mc(a.mc + slot_off + off, smem, bytes);
#else
          asm volatile("trap;");
#endif
        } else {
          for (int d = d0; d < a.world; ++d) {
            int const j = (a.rank + d) % a.world;  // stagger the destinations over the senders
            bulk_s2g(reinterpret_cast<uint8_t*>(a.peers[j]) + slot_off + off, smem, bytes);
          }
        }
      };
      bulk_pipeline(static_cast<int>(c1 - c0), ring, bars, item, emit);
      int64_t const lo = c0 * a.chunk;
      int64_t const hi = min(c1 * a.chunk, static_cast<int64_t>(a.nbytes));
      uint64_t const pk = static_cast<uint64_t>((hi - lo) / 16);
      if (a.mode == 2) {
        mc_red_release_sys(a.mc_cnt + cpar + a.rank, pk);
      } else {
        for (int d = 1; d < a.world; ++d) {
          int const j = (a.rank + d) % a.world;
          red_release_sys(reinterpret_cast<uint64_t*>(a.pcnt[j]) + cpar + a.rank, pk);
        }
      }
    }
    __syncthreads();
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  // ---- receive
  if (a.zero_copy) {
    // every sender's slot must have landed before the kernel ends (the caller reads the stage)
    for (int i = blockIdx.x; i < a.world; i += gridDim.x) {
      if (i != a.rank) wait_source(cnt, i, target, &ready);
    }
  } else {
    // slot i of this rank's stage -> out[i], pipelined per sender
    uint8_t const* stage_local = reinterpret_cast<uint8_t const*>(a.peers[a.rank]) + stage * a.stage_bytes;
    int64_t const n_pc = (a.nbytes + kPiece - 1) / kPiece;
    int64_t const items = n_pc * a.world;
    for (int64_t u = blockIdx.x; u < items; u += gridDim.x) {
      int const i = static_cast<int>(u / n_pc);
      int64_t const off = (u - static_cast<int64_t>(i) * n_pc) * kPiece;
      int64_t const bytes = min(static_cast<int64_t>(kPiece), a.nbytes - off);
      uint8_t const* src;
      if (i == a.rank) {
        src = a.in + off;
      } else {
        wait_source(cnt, i, target, &ready);
        src = stage_local + static_cast<int64_t>(i) * a.nbytes + off;
      }
      cta_copy(reinterpret_cast<uint4*>(a.out + static_cast<int64_t>(i) * a.nbytes + off),
               reinterpret_cast<uint4 const*>(src), bytes);
    }
  }
  finish(a.state, stage, a.zero_copy ? 1 : kStages, cnt, a.world);
}

struct A2a3Params {
  const uint8_t* in;       // [world * maxc, rb]: block j = the rows of rank j
  uint8_t* out;            // [maxc, world * rb] (copy-out mode) or nullptr (zero copy)
  const uint64_t* peers;   // stage-0 base of the all-to-all region on every rank (unicast)
  const uint64_t* pcnt;    // all-to-all counters [world] on every rank
  const uint64_t* cnt;     // this rank's all-to-all counters
  uint64_t* state;
  int64_t stage_bytes;
  int maxc, rb, rank, world, chunk, sm_push, zero_copy;
  int full_rb;   // bytes of one sender's column block in the output row (rb unless column-chunked)
  int col_base;  // byte offset of this call's columns inside each sender's block (column chunks)
};

// Rank i writes block j's rows straight into rank j's stage in the final layout [maxc, world * rb]
// (row r of rank i's slice at column bytes [i * rb, (i + 1) * rb)). Copy-out mode: rank j copies them
// to `out` per sender as each sender's counter completes, and its own block straight from `in`.
// Zero copy: rank j also stores its own block into its stage, and the stage is the output.
__global__ void __launch_bounds__(kThreads) a2a3_kernel(A2a3Params a) {
  extern __shared__ __align__(128) uint8_t ring_smem[];
  __shared__ uint64_t bars[kSlots];
  __shared__ uint32_t ready;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int const stage = a.zero_copy ? 0 : static_cast<int>(*reinterpret_cast<volatile uint64_t*>(&a.state[0]));
  int const par = static_cast<int>(*reinterpret_cast<volatile uint64_t*>(&a.state[2]) & 1ull);
  uint64_t const target = static_cast<uint64_t>(a.maxc) * (a.rb / 16);
  uint64_t const* cnt = a.cnt + par * a.world;
  int64_t const cpar = static_cast<int64_t>(par) * a.world;
  int const cpr = (a.rb + a.chunk - 1) / a.chunk;
  int64_t const per_dest = static_cast<int64_t>(a.maxc) * cpr;
  int const n_dest = a.zero_copy ? a.world : a.world - 1;  // zero copy: jj = n_dest - 1 is this rank
  int64_t const n_items = per_dest * n_dest;
  int64_t const t0 = n_items * blockIdx.x / gridDim.x;
  int64_t const t1 = n_items * (blockIdx.x + 1) / gridDim.x;
  int64_t const row_out = static_cast<int64_t>(a.world) * a.full_rb;
  int64_t const stage_off = stage * a.stage_bytes;
  // item t -> source bytes in `in`, destination in rank j's stage
  auto item_at = [&](int64_t t, const uint8_t*& src, uint8_t*& dst, uint32_t& bytes, int& j) {
    int const jj = static_cast<int>(t / per_dest);
    int64_t const w = t - jj * per_dest;
    int const r = static_cast<int>(w / cpr);
    int const c = static_cast<int>(w - static_cast<int64_t>(r) * cpr);
    j = (a.rank + 1 + jj) % a.world;  // stagger the destinations over the senders
    int const off = c * a.chunk;
    bytes = static_cast<uint32_t>(min(a.chunk, a.rb - off));
    src = a.in + (static_cast<int64_t>(j) * a.maxc + r) * a.rb + off;
    dst = reinterpret_cast<uint8_t*>(a.peers[j]) + stage_off + static_cast<int64_t>(r) * row_out +
          static_cast<int64_t>(a.rank) * a.full_rb + a.col_base + off;
  };
  if (threadIdx.x == 0) {
    ready = 0;
    if (!a.sm_push) {
      for (int s = 0; s < kSlots; ++s) mbar_init(&bars[s]);
      mbar_fence_init();
    }
  }
  __syncthreads();
  // ---- send
  if (t1 > t0) {
    if (!a.sm_push) {
      if (threadIdx.x == 0) {
        Ring ring{ring_smem, (a.chunk + 127) / 128 * 128};
        auto item = [&](int k, const uint8_t*& src, uint32_t& bytes) {
          uint8_t* dst;
          int j;
          item_at(t0 + k, src, dst, bytes, j);
        };
        auto emit = [&](int k, const uint8_t* smem) {
          const uint8_t* src;
          uint8_t* dst;
          uint32_t bytes;
          int j;
          item_at(t0 + k, src, dst, bytes, j);
          bulk_s2g(dst, smem, bytes);
        };
        bulk_pipeline(static_cast<int>(t1 - t0), ring, bars, item, emit);
      }
    } else {
      // SM stores: the CTA walks its items, 4 packets per thread in flight.
      for (int64_t t = t0; t < t1; ++t) {
        const uint8_t* src;
        uint8_t* dst;
        uint32_t bytes;
        int j;
        item_at(t, src, dst, bytes, j);
        uint4 const* s4 = reinterpret_cast<uint4 const*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        int const n = static_cast<int>(bytes / 16);
        int p = threadIdx.x;
        for (; p + 3 * static_cast<int>(blockDim.x) < n; p += 4 * blockDim.x) {
          uint4 const v0 = ld_cg(s4 + p);
          uint4 const v1 = ld_cg(s4 + p + blockDim.x);
          uint4 const v2 = ld_cg(s4 + p + 2 * blockDim.x);
          uint4 const v3 = ld_cg(s4 + p + 3 * blockDim.x);
          d4[p] = v0;
          d4[p + blockDim.x] = v1;
          d4[p + 2 * blockDim.x] = v2;
          d4[p + 3 * blockDim.x] = v3;
        }
        for (; p < n; p += blockDim.x) d4[p] = ld_cg(s4 + p);
      }
      __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      // destinations touched: jj in [t0 / per_dest, (t1 - 1) / per_dest]; packets per destination
      for (int64_t jj = t0 / per_dest; jj <= (t1 - 1) / per_dest; ++jj) {
        int const j = static_cast<int>((a.rank + 1 + jj) % a.world);
        if (j == a.rank) continue;  // own block (zero copy): completed by this kernel's own waits
        int64_t const lo = max(t0, jj * per_dest);
        int64_t const hi = min(t1, (jj + 1) * per_dest);
        uint64_t pk = 0;
        for (int64_t t = lo; t < hi; ++t) {
          int const c = static_cast<int>((t - jj * per_dest) % cpr);
          pk += static_cast<uint64_t>(min(a.chunk, a.rb - c * a.chunk) / 16);
        }
        red_release_sys(reinterpret_cast<uint64_t*>(a.pcnt[j]) + cpar + a.rank, pk);
      }
    }
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (a.zero_copy) {
    for (int i = blockIdx.x; i < a.world; i += gridDim.x) {
      if (i != a.rank) wait_source(cnt, i, target, &ready);
    }
  } else {
    // (sender i, row r) -> out[r, i * rb : (i + 1) * rb]
    uint8_t const* stage_local = reinterpret_cast<uint8_t const*>(a.peers[a.rank]) + stage_off;
    int64_t const rx = static_cast<int64_t>(a.world) * a.maxc;
    for (int64_t u0 = blockIdx.x; u0 < rx; u0 += gridDim.x) {
      int const ii = static_cast<int>(u0 / a.maxc);
      int const r = static_cast<int>(u0 - static_cast<int64_t>(ii) * a.maxc);
      int const i = (a.rank + a.world - 1 - ii) % a.world;  // the order senders reach this rank
      uint8_t const* src;
      if (i == a.rank) {
        src = a.in + (static_cast<int64_t>(a.rank) * a.maxc + r) * a.rb;
      } else {
        wait_source(cnt, i, target, &ready);
        src = stage_local + static_cast<int64_t>(r) * row_out + static_cast<int64_t>(i) * a.full_rb + a.col_base;
      }
      cta_copy(reinterpret_cast<uint4*>(a.out + static_cast<int64_t>(r) * row_out +
                                        static_cast<int64_t>(i) * a.full_rb + a.col_base),
               reinterpret_cast<uint4 const*>(src), a.rb);
    }
  }
  finish(a.state, stage, a.zero_copy ? 1 : kStages, cnt, a.world);
}

template <typename K, typename P>
void launch(K kernel, int grid, int smem, P const& params, bool pdl, cudaStream_t stream) {
  if (smem > 48 * 1024) {
    cudaError_t const e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TVM_FFI_ICHECK(e == cudaSuccess) << "dvp v3: smem attribute failed: " << cudaGetErrorString(e);
  }
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = static_cast<size_t>(smem);
  cfg.stream = stream;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, params);
  TVM_FFI_ICHECK(err == cudaSuccess) << "dvp v3 kernel launch failed: " << cudaGetErrorString(err);
}

}  // namespace dvp3

// v3 all-gather. peers / pcnt: int64 [world] (stage-0 base of the gather region / its counters on
// every rank); cnt_ptr: this rank's counters; mc_base / mc_cnt: multicast aliases (modes 0 and 2).
// state: int64 [4]. ctas: grid (<= SMs; every CTA must be co-resident). chunk: bulk item bytes.
void dvp_all_gather_v3(TensorView inp, TensorView out, TensorView peers, TensorView pcnt, int64_t cnt_ptr,
                       int64_t mc_base, int64_t mc_cnt, TensorView state, int64_t stage_bytes, int64_t rank,
                       int64_t world, int64_t nbytes, int64_t mode, int64_t ctas, int64_t chunk, bool pdl,
                       bool zero_copy) {
  TVM_FFI_ICHECK(nbytes % 16 == 0 && nbytes > 0) << "dvp_all_gather_v3: payload must be a positive multiple of 16";
  TVM_FFI_ICHECK(nbytes * world <= stage_bytes) << "dvp_all_gather_v3: payload exceeds the stage";
  TVM_FFI_ICHECK(world <= 32) << "dvp_all_gather_v3: world <= 32";
  TVM_FFI_ICHECK(chunk % 16 == 0 && chunk > 0 && chunk <= 24576) << "dvp_all_gather_v3: chunk";
#ifndef DVP3_MC_BULK
  TVM_FFI_ICHECK(mode != 2) << "dvp_all_gather_v3: multicast bulk copies not built";
#endif
  dvp3::Ag3Params a;
  a.in = static_cast<uint8_t const*>(inp.data_ptr());
  a.out = static_cast<uint8_t*>(out.data_ptr());
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  a.pcnt = static_cast<uint64_t const*>(pcnt.data_ptr());
  a.cnt = reinterpret_cast<uint64_t const*>(cnt_ptr);
  a.mc = reinterpret_cast<uint8_t*>(mc_base);
  a.mc_cnt = reinterpret_cast<uint64_t*>(mc_cnt);
  a.state = static_cast<uint64_t*>(state.data_ptr());
  a.stage_bytes = stage_bytes;
  a.nbytes = static_cast<int>(nbytes);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  a.chunk = static_cast<int>(chunk);
  a.mode = static_cast<int>(mode);
  a.zero_copy = zero_copy ? 1 : 0;
  TVM_FFI_ICHECK(zero_copy || out.data_ptr() != nullptr) << "dvp_all_gather_v3: out";
  if (zero_copy) a.out = nullptr;
  int grid = static_cast<int>(ctas);
  int smem = 0;
  if (mode != 0) {
    int64_t const n_ch = (nbytes + chunk - 1) / chunk;
    if (grid > n_ch) grid = static_cast<int>(n_ch);
    smem = dvp3::kSlots * static_cast<int>((chunk + 127) / 128 * 128);
  }
  if (grid < 1) grid = 1;
  dvp3::launch(dvp3::ag3_kernel, grid, smem, a, pdl, get_current_stream());
}

// v3 all-to-all: inp [world * maxc, rb bytes], out [maxc, world * rb]; sm_push 1 = SM stores
// instead of bulk copies (same counters).
void dvp_all_to_all_v3(TensorView inp, TensorView out, TensorView peers, TensorView pcnt, int64_t cnt_ptr,
                       TensorView state, int64_t stage_bytes, int64_t rank, int64_t world, int64_t maxc,
                       int64_t row_bytes, int64_t ctas, int64_t chunk, int64_t sm_push, bool pdl,
                       bool zero_copy, int64_t full_row_bytes, int64_t col_base) {
  TVM_FFI_ICHECK(row_bytes % 16 == 0 && maxc > 0) << "dvp_all_to_all_v3: rows must be multiples of 16 bytes";
  if (full_row_bytes <= 0) full_row_bytes = row_bytes;
  TVM_FFI_ICHECK(full_row_bytes % 16 == 0 && col_base % 16 == 0 && col_base + row_bytes <= full_row_bytes)
      << "dvp_all_to_all_v3: column chunk";
  TVM_FFI_ICHECK(maxc * full_row_bytes * world <= stage_bytes) << "dvp_all_to_all_v3: payload exceeds the stage";
  TVM_FFI_ICHECK(world <= 32) << "dvp_all_to_all_v3: world <= 32";
  TVM_FFI_ICHECK(chunk % 16 == 0 && chunk > 0 && chunk <= 24576) << "dvp_all_to_all_v3: chunk";
  dvp3::A2a3Params a;
  a.in = static_cast<uint8_t const*>(inp.data_ptr());
  a.out = static_cast<uint8_t*>(out.data_ptr());
  a.peers = static_cast<uint64_t const*>(peers.data_ptr());
  a.pcnt = static_cast<uint64_t const*>(pcnt.data_ptr());
  a.cnt = reinterpret_cast<uint64_t const*>(cnt_ptr);
  a.state = static_cast<uint64_t*>(state.data_ptr());
  a.stage_bytes = stage_bytes;
  a.maxc = static_cast<int>(maxc);
  a.rb = static_cast<int>(row_bytes);
  a.rank = static_cast<int>(rank);
  a.world = static_cast<int>(world);
  a.chunk = static_cast<int>(chunk);
  a.sm_push = static_cast<int>(sm_push);
  a.zero_copy = zero_copy ? 1 : 0;
  a.full_rb = static_cast<int>(full_row_bytes);
  a.col_base = static_cast<int>(col_base);
  if (zero_copy) a.out = nullptr;
  int grid = static_cast<int>(ctas);
  if (grid < 1) grid = 1;
  int const smem = sm_push ? 0 : dvp3::kSlots * static_cast<int>((chunk + 127) / 128 * 128);
  dvp3::launch(dvp3::a2a3_kernel, grid, smem, a, pdl, get_current_stream());
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(dvp_all_gather, dvp_all_gather);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dvp_all_to_all, dvp_all_to_all);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dvp_all_gather_v3, dvp_all_gather_v3);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dvp_all_to_all_v3, dvp_all_to_all_v3);
