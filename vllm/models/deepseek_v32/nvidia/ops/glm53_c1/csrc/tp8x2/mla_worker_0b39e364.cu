typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
#if defined(__CUDACC_RTC__)
typedef unsigned long long uint64_t;
#else
typedef unsigned long      uint64_t;
#endif
static_assert(sizeof(uint64_t) == 8, "the GLM-5.3 c1 kernels require an LP64 CUDA host ABI");
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(128) Glm53TensorMap { uint64_t opaque[16]; };
struct __align__(64) Glm53TensorMap64 { uint64_t opaque[16]; };
static_assert(sizeof(Glm53TensorMap64) == 128, "64-aligned tensor-map ABI size");
static_assert(alignof(Glm53TensorMap64) == 64, "64-aligned tensor-map ABI alignment");

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap CUDA ABI must be 128 bytes");
static_assert(alignof(Glm53TensorMap) >= alignof(CUtensorMap), "Glm53TensorMap alignment must cover the CUtensorMap CUDA ABI");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define GLM53_INF CUDART_INF_F
#define NUM_MAIN_STAGES 1
#define SMEM_SCRATCH_OFF 1024
#define SMEM_SCRATCH_STAGE_BYTES 8192
#define SMEM_SCRATCH_STRIDE 8192
#define SMEM_INDICES_OFF 10240
#define SMEM_INDICES_STAGE_BYTES 256
#define SMEM_INDICES_STRIDE 256
#define SMEM_GROUP_FLAGS_OFF 10496
#define SMEM_GROUP_FLAGS_STAGE_BYTES 64
#define SMEM_GROUP_FLAGS_STRIDE 64
#define SMEM_ID_PROBE_OFF 10560
#define SMEM_ID_PROBE_STAGE_BYTES 8
#define SMEM_ID_PROBE_STRIDE 8
#define SMEM_SMEM_V4_OFF 10568
#define SMEM_SMEM_V4_STAGE_BYTES 8
#define SMEM_SMEM_V4_STRIDE 8
#define SMEM_PAIRS_OFF 10752
#define SMEM_PAIRS_STAGE_BYTES 512
#define SMEM_PAIRS_STRIDE 512
#define SMEM_MERGE_WEIGHTS_OFF 11264
#define SMEM_MERGE_WEIGHTS_STAGE_BYTES 128
#define SMEM_MERGE_WEIGHTS_STRIDE 128
#define SMEM_RESIDUAL_OFF 11776
#define SMEM_RESIDUAL_STAGE_BYTES 384
#define SMEM_RESIDUAL_STRIDE 384
#define SMEM_LOCAL_O_OFF 12288
#define SMEM_LOCAL_O_STAGE_BYTES 384
#define SMEM_LOCAL_O_STRIDE 384
#define SMEM_LOCAL_O_WORDS_OFF 12288
#define SMEM_LOCAL_O_WORDS_STAGE_BYTES 384
#define SMEM_LOCAL_O_WORDS_STRIDE 384
#define SMEM_RECEIVED_WORDS_OFF 12800
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 2688
#define SMEM_RECEIVED_WORDS_STRIDE 2688
#define SMEM_EPOCH_SLOT_OFF 17152
#define SMEM_EPOCH_SLOT_STAGE_BYTES 4
#define SMEM_EPOCH_SLOT_STRIDE 4
#define SMEM_RING_OFF 17408
#define SMEM_RING_STAGE_BYTES 147456
#define SMEM_RING_STRIDE 147456
#define SMEM_RING_WORDS_OFF 17408
#define SMEM_RING_WORDS_STAGE_BYTES 147456
#define SMEM_RING_WORDS_STRIDE 147456
#define SMEM_RING_F32_OFF 17408
#define SMEM_RING_F32_STAGE_BYTES 147456
#define SMEM_RING_F32_STRIDE 147456
#define SMEM_RING_U32_OFF 17408
#define SMEM_RING_U32_STAGE_BYTES 213248
#define SMEM_RING_U32_STRIDE 213248
#define SMEM_NORM_OFF 164864
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 164864
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_ACT_NORM_OFF 164864
#define SMEM_ACT_NORM_STAGE_BYTES 50176
#define SMEM_ACT_NORM_STRIDE 50176
#define SMEM_ACT_NORM_WORDS_OFF 164864
#define SMEM_ACT_NORM_WORDS_STAGE_BYTES 50176
#define SMEM_ACT_NORM_WORDS_STRIDE 50176
#define SMEM_OPERAND_BYTES_OFF 164864
#define SMEM_OPERAND_BYTES_STAGE_BYTES 30720
#define SMEM_OPERAND_BYTES_STRIDE 30720
#define SMEM_SMEM_V21_OFF 164864
#define SMEM_SMEM_V21_STAGE_BYTES 30720
#define SMEM_SMEM_V21_STRIDE 30720
#define SMEM_REFINE_CONTROL_OFF 17408
#define SMEM_REFINE_CONTROL_STAGE_BYTES 16
#define SMEM_REFINE_CONTROL_STRIDE 16
#define SMEM_REFINE_WARPS_OFF 17424
#define SMEM_REFINE_WARPS_STAGE_BYTES 32
#define SMEM_REFINE_WARPS_STRIDE 32
#define SMEM_REFINE_IN_OFF 17456
#define SMEM_REFINE_IN_STAGE_BYTES 16
#define SMEM_REFINE_IN_STRIDE 16
#define SMEM_REFINE_TIE_BITS_OFF 17472
#define SMEM_REFINE_TIE_BITS_STAGE_BYTES 16
#define SMEM_REFINE_TIE_BITS_STRIDE 16
#define SMEM_REFINE_HIST_OFF 18432
#define SMEM_REFINE_HIST_STAGE_BYTES 4096
#define SMEM_REFINE_HIST_STRIDE 4096
#define SMEM_REFINE_CACHE_OFF 22528
#define SMEM_REFINE_CACHE_STAGE_BYTES 129920
#define SMEM_REFINE_CACHE_STRIDE 129920
#define SMEM_REFINE_TIES_OFF 152448
#define SMEM_REFINE_TIES_STAGE_BYTES 32832
#define SMEM_REFINE_TIES_STRIDE 32832
#define SMEM_SMEM_V29_OFF 183296
#define SMEM_SMEM_V29_STAGE_BYTES 8192
#define SMEM_SMEM_V29_STRIDE 8192
#define SMEM_SMEM_V30_OFF 11392
#define SMEM_SMEM_V30_STAGE_BYTES 128
#define SMEM_SMEM_V30_STRIDE 128
#define SMEM_SMEM_V31_OFF 12288
#define SMEM_SMEM_V31_STAGE_BYTES 3200
#define SMEM_SMEM_V31_STRIDE 3200
#define SMEM_TOTAL 230656
#define THREADS 384
#define USE_PDL 1

#include <math_constants.h>

__device__ __forceinline__ uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, %1;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}\n"
        : "+r"(pred)
        : "r"(0xFFFFFFFF));
    return pred;
}


__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
        :: "r"(mbar_addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_init_generic(void* mbar_addr, int count) {
    asm volatile("mbarrier.init.b64 [%0], %1;"
        :: "l"(mbar_addr), "r"(count) : "memory");
}


__device__ __forceinline__ uint32_t mbarrier_try_wait_plain(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}

__device__ __forceinline__ uint32_t mbarrier_try_wait(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}

__device__ __forceinline__ uint32_t mbarrier_try_wait_cluster(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}


__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
    uint32_t ticks = 0x989680;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(ticks) : "memory");
}

// Source-faithful relaxed CTA wait used only by a typed protocol that does
// not attach the PTX acquire qualifier, such as FA4's interior P-ready edge.
__device__ __forceinline__ void mbarrier_wait_relaxed(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_RELAXED:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64"
        " P1, [%0], %1, 10000000;\n\t"
        "@P1 bra.uni DONE_RELAXED;\n\t"
        "bra.uni LAB_WAIT_RELAXED;\n\t"
        "DONE_RELAXED:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

// Exact source ports may request the PTX suspendTimeHint operand explicitly.
// The hint is expressed in nanoseconds and is kept separate from the canonical
// no-hint CTA helper so unrelated schedules retain their existing retry path.
__device__ __forceinline__ void mbarrier_wait_suspend(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_SUSPEND:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_SUSPEND;\n\t"
        "bra.uni LAB_WAIT_SUSPEND;\n\t"
        "DONE_SUSPEND:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_cluster(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE_CLUSTER;\n\t"
        "bra.uni LAB_WAIT_CLUSTER;\n\t"
        "DONE_CLUSTER:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        ".reg .u32 WAIT_ADDR;\n\t"
        "mov.u32 WAIT_ADDR, %0;\n\t"
        "LAB_WAIT_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [WAIT_ADDR], %1, %2;\n\t"
        "@P1 bra.uni DONE_HINT;\n\t"
        "bra.uni LAB_WAIT_HINT;\n\t"
        "DONE_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}

// Exact unqualified CTA wait used by source schedules whose PTX intentionally
// omits the acquire qualifier while retaining a typed suspendTimeHint operand.
__device__ __forceinline__ void mbarrier_wait_relaxed_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_RELAXED_HINT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra DONE_RELAXED_HINT;\n\t"
        "bra LAB_WAIT_RELAXED_HINT;\n\t"
        "DONE_RELAXED_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint));
}

__device__ __forceinline__ void mbarrier_wait_cluster_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_CLUSTER_HINT;\n\t"
        "bra.uni LAB_WAIT_CLUSTER_HINT;\n\t"
        "DONE_CLUSTER_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_token(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait(mbar_addr, phase);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_suspend(
        int mbar_addr, int phase, uint32_t token, uint32_t suspend_time_hint) {
    if (token == 0) {
        mbarrier_wait_suspend(mbar_addr, phase, suspend_time_hint);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_cluster(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait_cluster(mbar_addr, phase);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_hint(
        int mbar_addr, int phase, uint32_t token, uint32_t suspend_time_hint) {
    if (token == 0) {
        mbarrier_wait_hint(mbar_addr, phase, suspend_time_hint);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_cluster_hint(
        int mbar_addr, int phase, uint32_t token, uint32_t suspend_time_hint) {
    if (token == 0) {
        mbarrier_wait_cluster_hint(mbar_addr, phase, suspend_time_hint);
    }
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
}


__device__ __forceinline__ float approx_exp2_noftz(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}


__device__ __forceinline__ uint64_t make_smem_desc(int addr) {
    const int SBO = 1024;
    return desc_encode(addr)
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL)
         | (2ULL << 61ULL);
}


__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_gather4_gmem2smem(
    int dst, const void *tmap_ptr,
    int col_idx, int row0, int row1, int row2, int row3,
    int mbar_addr) {
    // Canonical .shared::cta form for non-multicast gather4, matching
    // trtllm-gen / cuda_ptx and the PTX ISA qualifier order
    // (dim.dst.src.load_mode.completion_mechanism). Per the PTX grammar,
    // .shared::cluster is reserved for the multicast variant (ctaMask).
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
        :: "r"(dst), "l"(tmap_ptr), "r"(col_idx),
           "r"(row0), "r"(row1), "r"(row2), "r"(row3),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

extern "C" {

__global__ __launch_bounds__(384, 1) void
kernel_glm53_mla_worker(__nv_bfloat16* __restrict__ X, float* __restrict__ GammaX, uint8_t* __restrict__ InputWeight, float* __restrict__ GammaQ, uint8_t* __restrict__ QueryWeight, uint8_t* __restrict__ AbsorbWeight, float* __restrict__ GammaKV, float* __restrict__ Freq, int* __restrict__ CurPos, const __grid_constant__ CUtensorMap KvCache, uint16_t* __restrict__ KVCachePtr, __nv_bfloat16* __restrict__ PECache, unsigned int* __restrict__ SelectionMailbox, unsigned int* __restrict__ Handoff, float* __restrict__ PartialO, float* __restrict__ PartialLSE, uint8_t* __restrict__ KVbWeight, uint8_t* __restrict__ OWeight, __nv_bfloat16* __restrict__ Hidden, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7, int* __restrict__ BlockTable)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define ring_full_addr (mbar_base + 0)
    #define ring_empty_addr (mbar_base + 32)
    #define tail_full_addr (mbar_base + 64)
    #define x_full_addr (mbar_base + 136)
    #define norm_free_addr (mbar_base + 144)
    #define merge_loaded_addr (mbar_base + 152)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    float* scratch = reinterpret_cast<float*>(smem_raw + 1024);
    const int scratch_addr = smem + 1024;
    int* indices = reinterpret_cast<int*>(smem_raw + 10240);
    const int indices_addr = smem + 10240;
    int* group_flags = reinterpret_cast<int*>(smem_raw + 10496);
    const int group_flags_addr = smem + 10496;
    int* id_probe = reinterpret_cast<int*>(smem_raw + 10560);
    const int id_probe_addr = smem + 10560;
    int* smem_v4 = reinterpret_cast<int*>(smem_raw + 10568);
    const int smem_v4_addr = smem + 10568;
    float* pairs = reinterpret_cast<float*>(smem_raw + 10752);
    const int pairs_addr = smem + 10752;
    float* merge_weights = reinterpret_cast<float*>(smem_raw + 11264);
    const int merge_weights_addr = smem + 11264;
    __nv_bfloat16* residual = reinterpret_cast<__nv_bfloat16*>(smem_raw + 11776);
    const int residual_addr = smem + 11776;
    __nv_bfloat16* local_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 12288);
    const int local_o_addr = smem + 12288;
    unsigned int* local_o_words = reinterpret_cast<unsigned int*>(smem_raw + 12288);
    const int local_o_words_addr = smem + 12288;
    unsigned int* received_words = reinterpret_cast<unsigned int*>(smem_raw + 12800);
    const int received_words_addr = smem + 12800;
    unsigned int* epoch_slot = reinterpret_cast<unsigned int*>(smem_raw + 17152);
    const int epoch_slot_addr = smem + 17152;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 17408);
    const int ring_addr = smem + 17408;
    unsigned long long* ring_words = reinterpret_cast<unsigned long long*>(smem_raw + 17408);
    const int ring_words_addr = smem + 17408;
    float* ring_f32 = reinterpret_cast<float*>(smem_raw + 17408);
    const int ring_f32_addr = smem + 17408;
    unsigned int* ring_u32 = reinterpret_cast<unsigned int*>(smem_raw + 17408);
    const int ring_u32_addr = smem + 17408;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 164864);
    const int norm_addr = smem + 164864;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int norm_words_addr = smem + 164864;
    __nv_bfloat16* act_norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 164864);
    const int act_norm_addr = smem + 164864;
    unsigned int* act_norm_words = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int act_norm_words_addr = smem + 164864;
    uint8_t* operand_bytes = reinterpret_cast<uint8_t*>(smem_raw + 164864);
    const int operand_bytes_addr = smem + 164864;
    unsigned int* smem_v21 = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int smem_v21_addr = smem + 164864;
    int* refine_control = reinterpret_cast<int*>(smem_raw + 17408);
    const int refine_control_addr = smem + 17408;
    int* refine_warps = reinterpret_cast<int*>(smem_raw + 17424);
    const int refine_warps_addr = smem + 17424;
    unsigned int* refine_in = reinterpret_cast<unsigned int*>(smem_raw + 17456);
    const int refine_in_addr = smem + 17456;
    unsigned int* refine_tie_bits = reinterpret_cast<unsigned int*>(smem_raw + 17472);
    const int refine_tie_bits_addr = smem + 17472;
    unsigned int* refine_hist = reinterpret_cast<unsigned int*>(smem_raw + 18432);
    const int refine_hist_addr = smem + 18432;
    unsigned int* refine_cache = reinterpret_cast<unsigned int*>(smem_raw + 22528);
    const int refine_cache_addr = smem + 22528;
    unsigned int* refine_ties = reinterpret_cast<unsigned int*>(smem_raw + 152448);
    const int refine_ties_addr = smem + 152448;
    unsigned long long* smem_v29 = reinterpret_cast<unsigned long long*>(smem_raw + 183296);
    const int smem_v29_addr = smem + 183296;
    float* smem_v30 = reinterpret_cast<float*>(smem_raw + 11392);
    const int smem_v30_addr = smem + 11392;
    unsigned int* smem_v31 = reinterpret_cast<unsigned int*>(smem_raw + 12288);
    const int smem_v31_addr = smem + 12288;
    if (warp == 8 && bid < 128) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&KvCache))) : "memory"); }

    // Mbarrier init (6 pipeline groups, 0 ordered-sequence groups, 20 barriers)
    // Mbarriers at smem_raw[0..160)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // ring_full: 4 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // ring_empty: 4 barriers, init_count=256
            mbarrier_init(smem + 32, 256);
            mbarrier_init(smem + 40, 256);
            mbarrier_init(smem + 48, 256);
            mbarrier_init(smem + 56, 256);
            // tail_full: 9 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            // x_full: 1 barriers, init_count=1
            mbarrier_init(smem + 136, 1);
            // norm_free: 1 barriers, init_count=256
            mbarrier_init(smem + 144, 256);
            // merge_loaded: 1 barriers, init_count=256
            mbarrier_init(smem + 152, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            if (warp == 0) {
                if (elect_sync()) {
                    {
                        asm volatile("griddepcontrol.wait;" ::: "memory");
                    }
                    if (bid < 82) {
                        mbarrier_arrive_expect_tx(x_full_addr, 49152);
                        cp_async_bulk_gmem2smem(act_norm_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)0 * (unsigned long long)2)), 12288, x_full_addr);
                        cp_async_bulk_gmem2smem(act_norm_addr + 12304, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)6144 * (unsigned long long)2)), 12288, x_full_addr);
                        cp_async_bulk_gmem2smem(act_norm_addr + 24608, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)12288 * (unsigned long long)2)), 12288, x_full_addr);
                        cp_async_bulk_gmem2smem(act_norm_addr + 36912, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)18432 * (unsigned long long)2)), 12288, x_full_addr);
                        unsigned long long l2_range_policy_0;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0) : "l"(InputWeight), "r"(32243712), "r"(32243712));
                        mbarrier_arrive_expect_tx(ring_full_addr, 32768);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)(bid * 12 * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                               "r"(ring_full_addr), "l"(l2_range_policy_0) : "memory");
                    }
                }
            }
            asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            unsigned int epoch = 0;
            if (bid < 82) {
                float _vec_load_0[8];
                {
                    unsigned _ldv8_0_0;
                    unsigned _ldv8_0_1;
                    unsigned _ldv8_0_2;
                    unsigned _ldv8_0_3;
                    unsigned _ldv8_0_4;
                    unsigned _ldv8_0_5;
                    unsigned _ldv8_0_6;
                    unsigned _ldv8_0_7;
                    asm volatile(
                        "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=r"(_ldv8_0_0), "=r"(_ldv8_0_1), "=r"(_ldv8_0_2), "=r"(_ldv8_0_3), "=r"(_ldv8_0_4), "=r"(_ldv8_0_5), "=r"(_ldv8_0_6), "=r"(_ldv8_0_7) : "l"((const void*)(GammaX + (tid * 8))) : "memory");
                    _vec_load_0[0 + 0] = __uint_as_float(_ldv8_0_0);
                    _vec_load_0[0 + 1] = __uint_as_float(_ldv8_0_1);
                    _vec_load_0[0 + 2] = __uint_as_float(_ldv8_0_2);
                    _vec_load_0[0 + 3] = __uint_as_float(_ldv8_0_3);
                    _vec_load_0[0 + 4] = __uint_as_float(_ldv8_0_4);
                    _vec_load_0[0 + 5] = __uint_as_float(_ldv8_0_5);
                    _vec_load_0[0 + 6] = __uint_as_float(_ldv8_0_6);
                    _vec_load_0[0 + 7] = __uint_as_float(_ldv8_0_7);
                }
                float _vec_load_1[8];
                {
                    unsigned _ldv8_1_0;
                    unsigned _ldv8_1_1;
                    unsigned _ldv8_1_2;
                    unsigned _ldv8_1_3;
                    unsigned _ldv8_1_4;
                    unsigned _ldv8_1_5;
                    unsigned _ldv8_1_6;
                    unsigned _ldv8_1_7;
                    asm volatile(
                        "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=r"(_ldv8_1_0), "=r"(_ldv8_1_1), "=r"(_ldv8_1_2), "=r"(_ldv8_1_3), "=r"(_ldv8_1_4), "=r"(_ldv8_1_5), "=r"(_ldv8_1_6), "=r"(_ldv8_1_7) : "l"((const void*)(GammaX + (2048 + tid * 8))) : "memory");
                    _vec_load_1[0 + 0] = __uint_as_float(_ldv8_1_0);
                    _vec_load_1[0 + 1] = __uint_as_float(_ldv8_1_1);
                    _vec_load_1[0 + 2] = __uint_as_float(_ldv8_1_2);
                    _vec_load_1[0 + 3] = __uint_as_float(_ldv8_1_3);
                    _vec_load_1[0 + 4] = __uint_as_float(_ldv8_1_4);
                    _vec_load_1[0 + 5] = __uint_as_float(_ldv8_1_5);
                    _vec_load_1[0 + 6] = __uint_as_float(_ldv8_1_6);
                    _vec_load_1[0 + 7] = __uint_as_float(_ldv8_1_7);
                }
                float _vec_load_2[8];
                {
                    unsigned _ldv8_2_0;
                    unsigned _ldv8_2_1;
                    unsigned _ldv8_2_2;
                    unsigned _ldv8_2_3;
                    unsigned _ldv8_2_4;
                    unsigned _ldv8_2_5;
                    unsigned _ldv8_2_6;
                    unsigned _ldv8_2_7;
                    asm volatile(
                        "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=r"(_ldv8_2_0), "=r"(_ldv8_2_1), "=r"(_ldv8_2_2), "=r"(_ldv8_2_3), "=r"(_ldv8_2_4), "=r"(_ldv8_2_5), "=r"(_ldv8_2_6), "=r"(_ldv8_2_7) : "l"((const void*)(GammaX + (4096 + tid * 8))) : "memory");
                    _vec_load_2[0 + 0] = __uint_as_float(_ldv8_2_0);
                    _vec_load_2[0 + 1] = __uint_as_float(_ldv8_2_1);
                    _vec_load_2[0 + 2] = __uint_as_float(_ldv8_2_2);
                    _vec_load_2[0 + 3] = __uint_as_float(_ldv8_2_3);
                    _vec_load_2[0 + 4] = __uint_as_float(_ldv8_2_4);
                    _vec_load_2[0 + 5] = __uint_as_float(_ldv8_2_5);
                    _vec_load_2[0 + 6] = __uint_as_float(_ldv8_2_6);
                    _vec_load_2[0 + 7] = __uint_as_float(_ldv8_2_7);
                }
                mbarrier_wait(x_full_addr, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                unsigned int _act_norm_words_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_0[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_1[_lr] = _smem_ptr[((2048 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_2[_lr] = _smem_ptr[((4096 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_3[_lr] = _smem_ptr[((6152 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_4[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_4[_lr] = _smem_ptr[((8200 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_5[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_5[_lr] = _smem_ptr[((10248 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_6[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_6[_lr] = _smem_ptr[((12304 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_7[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_7[_lr] = _smem_ptr[((14352 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_8[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_8[_lr] = _smem_ptr[((16400 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_9[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_9[_lr] = _smem_ptr[((18456 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_10[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_10[_lr] = _smem_ptr[((20504 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_11[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_11[_lr] = _smem_ptr[((22552 + tid * 8) / 2) + _lr];
                }
                float late_squares[4];
                #pragma unroll
                for (int query = 0; query < 4; query++) {
                    late_squares[query] = 0.0f;
                }
                float _act_norm_words_reg_0_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_0_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_0_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_0[_pair]));
                }
                float late_scaled[8];
                #pragma unroll
                for (int pair = 0; pair < 4; pair++) {
                    float _fma_0 = __fmaf_rn(_act_norm_words_reg_0_f32[pair * 2], _act_norm_words_reg_0_f32[pair * 2], _act_norm_words_reg_0_f32[pair * 2 + 1] * _act_norm_words_reg_0_f32[pair * 2 + 1]);
                    float late_pair = _fma_0;
                    late_squares[0] = late_squares[0] + late_pair;
                }
                #pragma unroll
                for (int item = 0; item < 8; item++) {
                    late_scaled[item] = _act_norm_words_reg_0_f32[item] * _vec_load_0[item];
                }
                unsigned int late_packed[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled[_lp*2 + 0], late_scaled[_lp*2+1 + 0]));
                    late_packed[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(tid * 8 * 2)), "r"(late_packed[0]), "r"(late_packed[1]), "r"(late_packed[2]), "r"(late_packed[3]) : "memory");
                float _act_norm_words_reg_1_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_1_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_1_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_1[_pair]));
                }
                float late_scaled_0[8];
                #pragma unroll
                for (int pair_1 = 0; pair_1 < 4; pair_1++) {
                    float _fma_1 = __fmaf_rn(_act_norm_words_reg_1_f32[pair_1 * 2], _act_norm_words_reg_1_f32[pair_1 * 2], _act_norm_words_reg_1_f32[pair_1 * 2 + 1] * _act_norm_words_reg_1_f32[pair_1 * 2 + 1]);
                    float late_pair_1 = _fma_1;
                    late_squares[0] = late_squares[0] + late_pair_1;
                }
                #pragma unroll
                for (int item_1 = 0; item_1 < 8; item_1++) {
                    late_scaled_0[item_1] = _act_norm_words_reg_1_f32[item_1] * _vec_load_1[item_1];
                }
                unsigned int late_packed_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_0[_lp*2 + 0], late_scaled_0[_lp*2+1 + 0]));
                    late_packed_1[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(late_packed_1[0]), "r"(late_packed_1[1]), "r"(late_packed_1[2]), "r"(late_packed_1[3]) : "memory");
                float _act_norm_words_reg_2_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_2_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_2_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_2[_pair]));
                }
                float late_scaled_2[8];
                #pragma unroll
                for (int pair_2 = 0; pair_2 < 4; pair_2++) {
                    float _fma_2 = __fmaf_rn(_act_norm_words_reg_2_f32[pair_2 * 2], _act_norm_words_reg_2_f32[pair_2 * 2], _act_norm_words_reg_2_f32[pair_2 * 2 + 1] * _act_norm_words_reg_2_f32[pair_2 * 2 + 1]);
                    float late_pair_2 = _fma_2;
                    late_squares[0] = late_squares[0] + late_pair_2;
                }
                #pragma unroll
                for (int item_2 = 0; item_2 < 8; item_2++) {
                    late_scaled_2[item_2] = _act_norm_words_reg_2_f32[item_2] * _vec_load_2[item_2];
                }
                unsigned int late_packed_3[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_2[_lp*2 + 0], late_scaled_2[_lp*2+1 + 0]));
                    late_packed_3[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(late_packed_3[0]), "r"(late_packed_3[1]), "r"(late_packed_3[2]), "r"(late_packed_3[3]) : "memory");
                float _act_norm_words_reg_3_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_3_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_3_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_3[_pair]));
                }
                float late_scaled_4[8];
                #pragma unroll
                for (int pair_3 = 0; pair_3 < 4; pair_3++) {
                    float _fma_3 = __fmaf_rn(_act_norm_words_reg_3_f32[pair_3 * 2], _act_norm_words_reg_3_f32[pair_3 * 2], _act_norm_words_reg_3_f32[pair_3 * 2 + 1] * _act_norm_words_reg_3_f32[pair_3 * 2 + 1]);
                    float late_pair_3 = _fma_3;
                    late_squares[1] = late_squares[1] + late_pair_3;
                }
                #pragma unroll
                for (int item_3 = 0; item_3 < 8; item_3++) {
                    late_scaled_4[item_3] = _act_norm_words_reg_3_f32[item_3] * _vec_load_0[item_3];
                }
                unsigned int late_packed_5[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_4[_lp*2 + 0], late_scaled_4[_lp*2+1 + 0]));
                    late_packed_5[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((6152 + tid * 8) * 2)), "r"(late_packed_5[0]), "r"(late_packed_5[1]), "r"(late_packed_5[2]), "r"(late_packed_5[3]) : "memory");
                float _act_norm_words_reg_4_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_4_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_4_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_4[_pair]));
                }
                float late_scaled_6[8];
                #pragma unroll
                for (int pair_4 = 0; pair_4 < 4; pair_4++) {
                    float _fma_4 = __fmaf_rn(_act_norm_words_reg_4_f32[pair_4 * 2], _act_norm_words_reg_4_f32[pair_4 * 2], _act_norm_words_reg_4_f32[pair_4 * 2 + 1] * _act_norm_words_reg_4_f32[pair_4 * 2 + 1]);
                    float late_pair_4 = _fma_4;
                    late_squares[1] = late_squares[1] + late_pair_4;
                }
                #pragma unroll
                for (int item_4 = 0; item_4 < 8; item_4++) {
                    late_scaled_6[item_4] = _act_norm_words_reg_4_f32[item_4] * _vec_load_1[item_4];
                }
                unsigned int late_packed_7[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_6[_lp*2 + 0], late_scaled_6[_lp*2+1 + 0]));
                    late_packed_7[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((8200 + tid * 8) * 2)), "r"(late_packed_7[0]), "r"(late_packed_7[1]), "r"(late_packed_7[2]), "r"(late_packed_7[3]) : "memory");
                float _act_norm_words_reg_5_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_5_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_5_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_5[_pair]));
                }
                float late_scaled_8[8];
                #pragma unroll
                for (int pair_5 = 0; pair_5 < 4; pair_5++) {
                    float _fma_5 = __fmaf_rn(_act_norm_words_reg_5_f32[pair_5 * 2], _act_norm_words_reg_5_f32[pair_5 * 2], _act_norm_words_reg_5_f32[pair_5 * 2 + 1] * _act_norm_words_reg_5_f32[pair_5 * 2 + 1]);
                    float late_pair_5 = _fma_5;
                    late_squares[1] = late_squares[1] + late_pair_5;
                }
                #pragma unroll
                for (int item_5 = 0; item_5 < 8; item_5++) {
                    late_scaled_8[item_5] = _act_norm_words_reg_5_f32[item_5] * _vec_load_2[item_5];
                }
                unsigned int late_packed_9[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_8[_lp*2 + 0], late_scaled_8[_lp*2+1 + 0]));
                    late_packed_9[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((10248 + tid * 8) * 2)), "r"(late_packed_9[0]), "r"(late_packed_9[1]), "r"(late_packed_9[2]), "r"(late_packed_9[3]) : "memory");
                float _act_norm_words_reg_6_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_6_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_6_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_6[_pair]));
                }
                float late_scaled_10[8];
                #pragma unroll
                for (int pair_6 = 0; pair_6 < 4; pair_6++) {
                    float _fma_6 = __fmaf_rn(_act_norm_words_reg_6_f32[pair_6 * 2], _act_norm_words_reg_6_f32[pair_6 * 2], _act_norm_words_reg_6_f32[pair_6 * 2 + 1] * _act_norm_words_reg_6_f32[pair_6 * 2 + 1]);
                    float late_pair_6 = _fma_6;
                    late_squares[2] = late_squares[2] + late_pair_6;
                }
                #pragma unroll
                for (int item_6 = 0; item_6 < 8; item_6++) {
                    late_scaled_10[item_6] = _act_norm_words_reg_6_f32[item_6] * _vec_load_0[item_6];
                }
                unsigned int late_packed_11[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_10[_lp*2 + 0], late_scaled_10[_lp*2+1 + 0]));
                    late_packed_11[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((12304 + tid * 8) * 2)), "r"(late_packed_11[0]), "r"(late_packed_11[1]), "r"(late_packed_11[2]), "r"(late_packed_11[3]) : "memory");
                float _act_norm_words_reg_7_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_7_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_7_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_7[_pair]));
                }
                float late_scaled_12[8];
                #pragma unroll
                for (int pair_7 = 0; pair_7 < 4; pair_7++) {
                    float _fma_7 = __fmaf_rn(_act_norm_words_reg_7_f32[pair_7 * 2], _act_norm_words_reg_7_f32[pair_7 * 2], _act_norm_words_reg_7_f32[pair_7 * 2 + 1] * _act_norm_words_reg_7_f32[pair_7 * 2 + 1]);
                    float late_pair_7 = _fma_7;
                    late_squares[2] = late_squares[2] + late_pair_7;
                }
                #pragma unroll
                for (int item_7 = 0; item_7 < 8; item_7++) {
                    late_scaled_12[item_7] = _act_norm_words_reg_7_f32[item_7] * _vec_load_1[item_7];
                }
                unsigned int late_packed_13[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_12[_lp*2 + 0], late_scaled_12[_lp*2+1 + 0]));
                    late_packed_13[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((14352 + tid * 8) * 2)), "r"(late_packed_13[0]), "r"(late_packed_13[1]), "r"(late_packed_13[2]), "r"(late_packed_13[3]) : "memory");
                float _act_norm_words_reg_8_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_8_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_8_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_8[_pair]));
                }
                float late_scaled_14[8];
                #pragma unroll
                for (int pair_8 = 0; pair_8 < 4; pair_8++) {
                    float _fma_8 = __fmaf_rn(_act_norm_words_reg_8_f32[pair_8 * 2], _act_norm_words_reg_8_f32[pair_8 * 2], _act_norm_words_reg_8_f32[pair_8 * 2 + 1] * _act_norm_words_reg_8_f32[pair_8 * 2 + 1]);
                    float late_pair_8 = _fma_8;
                    late_squares[2] = late_squares[2] + late_pair_8;
                }
                #pragma unroll
                for (int item_8 = 0; item_8 < 8; item_8++) {
                    late_scaled_14[item_8] = _act_norm_words_reg_8_f32[item_8] * _vec_load_2[item_8];
                }
                unsigned int late_packed_15[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_14[_lp*2 + 0], late_scaled_14[_lp*2+1 + 0]));
                    late_packed_15[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((16400 + tid * 8) * 2)), "r"(late_packed_15[0]), "r"(late_packed_15[1]), "r"(late_packed_15[2]), "r"(late_packed_15[3]) : "memory");
                float _act_norm_words_reg_9_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_9_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_9_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_9[_pair]));
                }
                float late_scaled_16[8];
                #pragma unroll
                for (int pair_9 = 0; pair_9 < 4; pair_9++) {
                    float _fma_9 = __fmaf_rn(_act_norm_words_reg_9_f32[pair_9 * 2], _act_norm_words_reg_9_f32[pair_9 * 2], _act_norm_words_reg_9_f32[pair_9 * 2 + 1] * _act_norm_words_reg_9_f32[pair_9 * 2 + 1]);
                    float late_pair_9 = _fma_9;
                    late_squares[3] = late_squares[3] + late_pair_9;
                }
                #pragma unroll
                for (int item_9 = 0; item_9 < 8; item_9++) {
                    late_scaled_16[item_9] = _act_norm_words_reg_9_f32[item_9] * _vec_load_0[item_9];
                }
                unsigned int late_packed_17[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_16[_lp*2 + 0], late_scaled_16[_lp*2+1 + 0]));
                    late_packed_17[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((18456 + tid * 8) * 2)), "r"(late_packed_17[0]), "r"(late_packed_17[1]), "r"(late_packed_17[2]), "r"(late_packed_17[3]) : "memory");
                float _act_norm_words_reg_10_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_10_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_10_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_10[_pair]));
                }
                float late_scaled_18[8];
                #pragma unroll
                for (int pair_10 = 0; pair_10 < 4; pair_10++) {
                    float _fma_10 = __fmaf_rn(_act_norm_words_reg_10_f32[pair_10 * 2], _act_norm_words_reg_10_f32[pair_10 * 2], _act_norm_words_reg_10_f32[pair_10 * 2 + 1] * _act_norm_words_reg_10_f32[pair_10 * 2 + 1]);
                    float late_pair_10 = _fma_10;
                    late_squares[3] = late_squares[3] + late_pair_10;
                }
                #pragma unroll
                for (int item_10 = 0; item_10 < 8; item_10++) {
                    late_scaled_18[item_10] = _act_norm_words_reg_10_f32[item_10] * _vec_load_1[item_10];
                }
                unsigned int late_packed_19[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_18[_lp*2 + 0], late_scaled_18[_lp*2+1 + 0]));
                    late_packed_19[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((20504 + tid * 8) * 2)), "r"(late_packed_19[0]), "r"(late_packed_19[1]), "r"(late_packed_19[2]), "r"(late_packed_19[3]) : "memory");
                float _act_norm_words_reg_11_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_11_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_11_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_11[_pair]));
                }
                float late_scaled_20[8];
                #pragma unroll
                for (int pair_11 = 0; pair_11 < 4; pair_11++) {
                    float _fma_11 = __fmaf_rn(_act_norm_words_reg_11_f32[pair_11 * 2], _act_norm_words_reg_11_f32[pair_11 * 2], _act_norm_words_reg_11_f32[pair_11 * 2 + 1] * _act_norm_words_reg_11_f32[pair_11 * 2 + 1]);
                    float late_pair_11 = _fma_11;
                    late_squares[3] = late_squares[3] + late_pair_11;
                }
                #pragma unroll
                for (int item_11 = 0; item_11 < 8; item_11++) {
                    late_scaled_20[item_11] = _act_norm_words_reg_11_f32[item_11] * _vec_load_2[item_11];
                }
                unsigned int late_packed_21[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(late_scaled_20[_lp*2 + 0], late_scaled_20[_lp*2+1 + 0]));
                    late_packed_21[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((22552 + tid * 8) * 2)), "r"(late_packed_21[0]), "r"(late_packed_21[1]), "r"(late_packed_21[2]), "r"(late_packed_21[3]) : "memory");
                #pragma unroll
                for (int step = 0; step < 5; step++) {
                    #pragma unroll
                    for (int query_1 = 0; query_1 < 4; query_1++) {
                        float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, late_squares[query_1], 16 >> step, 32);
                        late_squares[query_1] = late_squares[query_1] + _shfl_down_0;
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int query_2 = 0; query_2 < 4; query_2++) {
                        scratch[2016 + query_2 * 8 + warp] = late_squares[query_2];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                int _min_20 = ((tid / 32) < (3) ? (tid / 32) : (3));
                float late_total = scratch[2016 + _min_20 * 8];
                #pragma unroll
                for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                    late_total = late_total + scratch[2016 + _min_20 * 8 + warp_1];
                }
                float _fdiv_rn_0 = __fdiv_rn(late_total, 6144.0f);
                float late_mean = _fdiv_rn_0;
                float _rsqrt_0 = rsqrtf(late_mean + 1e-05f);
                float late_inverse = _rsqrt_0;
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                unsigned int epoch_22 = epoch_slot[0];
                unsigned int tag = epoch_22 + 1 & 32767 | 32768;
                float accum[12];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    #pragma unroll
                    for (int item_12 = 0; item_12 < 4; item_12++) {
                        accum[m * 4 + item_12] = 0.0f;
                    }
                }
                for (int page = 0; page < 12; page++) {
                    int sequence = page;
                    mbarrier_wait(ring_full_addr + (sequence % 4) * 8, sequence / 4 % 2);
                    if (page == 4) {
                    }
                    if (page == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region = page % 4 * 36864;
                    int slot_words = region / 4;
                    unsigned int b_even[2];
                    unsigned int b_odd[2];
                    int k0 = page * 512 + warp * 64;
                    unsigned int _ring_u32_reg_0[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_0[_lr] = _smem_ptr[(slot_words + warp * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_1[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_1[_lr] = _smem_ptr[(slot_words + (32 + warp) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even[4];
                    unsigned int pair_odd[4];
                    int token = lane % 4;
                    int column = k0 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even[0]), "=r"(pair_even[1]), "=r"(pair_even[2]), "=r"(pair_even[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token * 3076 + column / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_2[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_2[_lr] = _smem_ptr[(slot_words + (8 + warp) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_3[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_3[_lr] = _smem_ptr[(slot_words + (40 + warp) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0 = lane % 4;
                        int column_1 = k0 + 32 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pair_odd[0]), "=r"(pair_odd[1]), "=r"(pair_odd[2]), "=r"(pair_odd[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0 * 3076 + column_1 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_0[0]), "r"(_ring_u32_reg_0[1]), "r"(_ring_u32_reg_0[2]), "r"(_ring_u32_reg_0[3]), "r"(pair_even[0]), "r"(pair_even[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_1[0]), "r"(_ring_u32_reg_1[1]), "r"(_ring_u32_reg_1[2]), "r"(_ring_u32_reg_1[3]), "r"(pair_even[0]), "r"(pair_even[1]));
                    unsigned int _ring_u32_reg_4[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_4[_lr] = _smem_ptr[(slot_words + (16 + warp) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_5[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_5[_lr] = _smem_ptr[(slot_words + (48 + warp) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_2[0]), "r"(_ring_u32_reg_2[1]), "r"(_ring_u32_reg_2[2]), "r"(_ring_u32_reg_2[3]), "r"(pair_even[2]), "r"(pair_even[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_3[0]), "r"(_ring_u32_reg_3[1]), "r"(_ring_u32_reg_3[2]), "r"(_ring_u32_reg_3[3]), "r"(pair_even[2]), "r"(pair_even[(2) + 1]));
                    unsigned int _ring_u32_reg_6[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_6[_lr] = _smem_ptr[(slot_words + (24 + warp) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_7[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_7[_lr] = _smem_ptr[(slot_words + (56 + warp) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_4[0]), "r"(_ring_u32_reg_4[1]), "r"(_ring_u32_reg_4[2]), "r"(_ring_u32_reg_4[3]), "r"(pair_odd[0]), "r"(pair_odd[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_5[0]), "r"(_ring_u32_reg_5[1]), "r"(_ring_u32_reg_5[2]), "r"(_ring_u32_reg_5[3]), "r"(pair_odd[0]), "r"(pair_odd[1]));
                    unsigned int _ring_u32_reg_8[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_8[_lr] = _smem_ptr[(slot_words + (24 + warp) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_9[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_9[_lr] = _smem_ptr[(slot_words + (56 + warp) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_6[0]), "r"(_ring_u32_reg_6[1]), "r"(_ring_u32_reg_6[2]), "r"(_ring_u32_reg_6[3]), "r"(pair_odd[2]), "r"(pair_odd[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_7[0]), "r"(_ring_u32_reg_7[1]), "r"(_ring_u32_reg_7[2]), "r"(_ring_u32_reg_7[3]), "r"(pair_odd[2]), "r"(pair_odd[(2) + 1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (page % 4) * 8);
                }
                int group = lane / 4;
                int lane_pair = lane % 4;
                if (lane_pair * 2 < 4) {
                    #pragma unroll
                    for (int m_1 = 0; m_1 < 2; m_1++) {
                        int row = m_1 * 16 + group;
                        int base = warp * 129 + lane_pair * 2 * 32 + row;
                        scratch[base] = accum[m_1 * 4];
                        scratch[base + 8] = accum[m_1 * 4 + 2];
                        if (lane_pair * 2 + 1 < 4) {
                            scratch[base + 32] = accum[m_1 * 4 + 1];
                            scratch[base + 32 + 8] = accum[m_1 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 128) {
                    float value = scratch[tid];
                    #pragma unroll
                    for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                        value = value + scratch[warp_2 * 129 + tid];
                    }
                    if (bid < 64) {
                        __nv_bfloat162 _bf16x2_0 = __float22bfloat162_rn(make_float2(value * late_inverse, 0.0f));
                        unsigned int low = __as_u32(_bf16x2_0) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (tid / 32 * 2048 + bid * 32 + tid % 32))), "r"(static_cast<unsigned int>(low | tag << 16)) : "memory");
                    } else if (bid < 80) {
                        __nv_bfloat162 _bf16x2_1 = __float22bfloat162_rn(make_float2(value * late_inverse, 0.0f));
                        unsigned int low_1 = __as_u32(_bf16x2_1) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (8192 + tid / 32 * 512 + (bid - 64) * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_1 | tag << 16)) : "memory");
                    } else {
                        int dim = (bid - 80) * 32 + tid % 32;
                        __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(value * late_inverse);
                        float rounded = (float)_cvt_bf16_0;
                        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, rounded, 1);
                        float partner = _shfl_xor_0;
                        int angle = tid / 32 * 64 + (dim % 64 & -2);
                        float cosine = Freq[angle];
                        float sine = Freq[angle + 1];
                        float _fma_12 = __fmaf_rn(rounded, cosine, -(partner * sine));
                        float rotated = _fma_12;
                        if (dim % 2 == 1) {
                            float _fma_13 = __fmaf_rn(rounded, cosine, partner * sine);
                            rotated = _fma_13;
                        }
                        uint16_t _e4m3x2_f32_0;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(rotated), "f"(rotated));
                        (reinterpret_cast<uint8_t*>(PECache) + ((long long)BlockTable[CurPos[0] + tid / 32 >> 6] * 36864 + (long long)((CurPos[0] + tid / 32) % 64 * 576 + 512 + dim)))[0] = (uint8_t)_e4m3x2_f32_0;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (bid >= 80) {
                    int target = peer_rank - 3;
                    if (target >= 0 && target < 3) {
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 64) {
                            int token_1 = tid / 16;
                            int word = (bid - 80) * 16 + tid % 16;
                            uint32_t _bf16x2_from_e4m3x2_32;
                            asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_32) : "h"(reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(PECache) + ((long long)BlockTable[CurPos[0] + token_1 >> 6] * 36864 + (long long)((CurPos[0] + token_1) % 64 * 576 + 512 + word * 2)))[0]));
                            unsigned int pe_word = _bf16x2_from_e4m3x2_32;
                            int parity = (int)((epoch_22 + 1) % 2);
                            int offset = 917632 + ((parity * 4 + token_1) * 288 + (256 + word)) * 8;
                            unsigned long long base_1 = peer_base0;
                            if (target == 1) {
                                base_1 = peer_base1;
                            }
                            if (target == 2) {
                                base_1 = peer_base2;
                            }
                            if (target == 3) {
                                base_1 = peer_base3;
                            }
                            if (target == 4) {
                                base_1 = peer_base4;
                            }
                            if (target == 5) {
                                base_1 = peer_base5;
                            }
                            if (target == 6) {
                                base_1 = peer_base6;
                            }
                            if (target == 7) {
                                base_1 = peer_base7;
                            }
                            reinterpret_cast<volatile unsigned long long*>(base_1 + (unsigned long long)offset)[0] = (unsigned long long)(epoch_22 + 1) << 32 | (unsigned long long)pe_word;
                        }
                    }
                }
                epoch = epoch_22;
                if (bid >= 80) {
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                }
            } else {
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                epoch = epoch_slot[0];
            }
            unsigned int tag_1 = epoch + 1 & 32767 | 32768;
            if (bid < 128 || bid >= 132) {
                unsigned int deferred[4];
                float _vec_load_3[8];
                {
                    unsigned _ldv8_3_0;
                    unsigned _ldv8_3_1;
                    unsigned _ldv8_3_2;
                    unsigned _ldv8_3_3;
                    unsigned _ldv8_3_4;
                    unsigned _ldv8_3_5;
                    unsigned _ldv8_3_6;
                    unsigned _ldv8_3_7;
                    asm volatile(
                        "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                        : "=r"(_ldv8_3_0), "=r"(_ldv8_3_1), "=r"(_ldv8_3_2), "=r"(_ldv8_3_3), "=r"(_ldv8_3_4), "=r"(_ldv8_3_5), "=r"(_ldv8_3_6), "=r"(_ldv8_3_7) : "l"((const void*)(GammaQ + (tid * 8))) : "memory");
                    _vec_load_3[0 + 0] = __uint_as_float(_ldv8_3_0);
                    _vec_load_3[0 + 1] = __uint_as_float(_ldv8_3_1);
                    _vec_load_3[0 + 2] = __uint_as_float(_ldv8_3_2);
                    _vec_load_3[0 + 3] = __uint_as_float(_ldv8_3_3);
                    _vec_load_3[0 + 4] = __uint_as_float(_ldv8_3_4);
                    _vec_load_3[0 + 5] = __uint_as_float(_ldv8_3_5);
                    _vec_load_3[0 + 6] = __uint_as_float(_ldv8_3_6);
                    _vec_load_3[0 + 7] = __uint_as_float(_ldv8_3_7);
                }
                unsigned int tag_high = tag_1 << 16;
                {
                    #pragma unroll 1
                    for (int _poll = 0; _poll < 1; _poll += 0) {
                        int chunk = tid;
                        int first = chunk * 8;
                        uint32_t _sysv_ld_16[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_16[0]), "=r"(_sysv_ld_16[1]), "=r"(_sysv_ld_16[2]), "=r"(_sysv_ld_16[3]) : "l"(Handoff + first) : "memory");
                        uint32_t _sysv_ld_17[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_17[0]), "=r"(_sysv_ld_17[1]), "=r"(_sysv_ld_17[2]), "=r"(_sysv_ld_17[3]) : "l"(Handoff + (first + 4)) : "memory");
                        int chunk_0 = tid + 256;
                        if (chunk_0 >= 1024) {
                            chunk_0 = tid;
                        }
                        int first_1 = chunk_0 * 8;
                        uint32_t _sysv_ld_18[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_18[0]), "=r"(_sysv_ld_18[1]), "=r"(_sysv_ld_18[2]), "=r"(_sysv_ld_18[3]) : "l"(Handoff + first_1) : "memory");
                        uint32_t _sysv_ld_19[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_19[0]), "=r"(_sysv_ld_19[1]), "=r"(_sysv_ld_19[2]), "=r"(_sysv_ld_19[3]) : "l"(Handoff + (first_1 + 4)) : "memory");
                        int chunk_2 = tid + 512;
                        if (chunk_2 >= 1024) {
                            chunk_2 = tid;
                        }
                        int first_3 = chunk_2 * 8;
                        uint32_t _sysv_ld_20[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_20[0]), "=r"(_sysv_ld_20[1]), "=r"(_sysv_ld_20[2]), "=r"(_sysv_ld_20[3]) : "l"(Handoff + first_3) : "memory");
                        uint32_t _sysv_ld_21[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_21[0]), "=r"(_sysv_ld_21[1]), "=r"(_sysv_ld_21[2]), "=r"(_sysv_ld_21[3]) : "l"(Handoff + (first_3 + 4)) : "memory");
                        int chunk_4 = tid + 768;
                        if (chunk_4 >= 1024) {
                            chunk_4 = tid;
                        }
                        int first_5 = chunk_4 * 8;
                        uint32_t _sysv_ld_22[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_22[0]), "=r"(_sysv_ld_22[1]), "=r"(_sysv_ld_22[2]), "=r"(_sysv_ld_22[3]) : "l"(Handoff + first_5) : "memory");
                        uint32_t _sysv_ld_23[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_23[0]), "=r"(_sysv_ld_23[1]), "=r"(_sysv_ld_23[2]), "=r"(_sysv_ld_23[3]) : "l"(Handoff + (first_5 + 4)) : "memory");
                        unsigned int stale = 0;
                        stale = stale | _sysv_ld_16[0] & 4294901760u ^ tag_high | _sysv_ld_17[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[1] & 4294901760u ^ tag_high | _sysv_ld_17[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[2] & 4294901760u ^ tag_high | _sysv_ld_17[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[3] & 4294901760u ^ tag_high | _sysv_ld_17[3] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[0] & 4294901760u ^ tag_high | _sysv_ld_19[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[1] & 4294901760u ^ tag_high | _sysv_ld_19[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[2] & 4294901760u ^ tag_high | _sysv_ld_19[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[3] & 4294901760u ^ tag_high | _sysv_ld_19[3] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_20[0] & 4294901760u ^ tag_high | _sysv_ld_21[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_20[1] & 4294901760u ^ tag_high | _sysv_ld_21[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_20[2] & 4294901760u ^ tag_high | _sysv_ld_21[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_20[3] & 4294901760u ^ tag_high | _sysv_ld_21[3] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_22[0] & 4294901760u ^ tag_high | _sysv_ld_23[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_22[1] & 4294901760u ^ tag_high | _sysv_ld_23[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_22[2] & 4294901760u ^ tag_high | _sysv_ld_23[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_22[3] & 4294901760u ^ tag_high | _sysv_ld_23[3] & 4294901760u ^ tag_high;
                        if (stale == 0) {
                            int chunk_1 = tid;
                            if (chunk_1 < 1024) {
                                uint32_t _prmt_b32_16;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_16) : "r"(_sysv_ld_16[0]), "r"(_sysv_ld_16[1]));
                                uint32_t _prmt_b32_17;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_17) : "r"(_sysv_ld_16[2]), "r"(_sysv_ld_16[3]));
                                uint32_t _prmt_b32_18;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_18) : "r"(_sysv_ld_17[0]), "r"(_sysv_ld_17[1]));
                                uint32_t _prmt_b32_19;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_19) : "r"(_sysv_ld_17[2]), "r"(_sysv_ld_17[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_1 / 256 * 4112 + 2 * (chunk_1 % 256 * 8))), "r"(_prmt_b32_16), "r"(_prmt_b32_17), "r"(_prmt_b32_18), "r"(_prmt_b32_19) : "memory");
                            }
                            int chunk_3 = tid + 256;
                            if (chunk_3 < 1024) {
                                uint32_t _prmt_b32_20;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_20) : "r"(_sysv_ld_18[0]), "r"(_sysv_ld_18[1]));
                                uint32_t _prmt_b32_21;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_21) : "r"(_sysv_ld_18[2]), "r"(_sysv_ld_18[3]));
                                uint32_t _prmt_b32_22;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_22) : "r"(_sysv_ld_19[0]), "r"(_sysv_ld_19[1]));
                                uint32_t _prmt_b32_23;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_23) : "r"(_sysv_ld_19[2]), "r"(_sysv_ld_19[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_3 / 256 * 4112 + 2 * (chunk_3 % 256 * 8))), "r"(_prmt_b32_20), "r"(_prmt_b32_21), "r"(_prmt_b32_22), "r"(_prmt_b32_23) : "memory");
                            }
                            int chunk_5 = tid + 512;
                            if (chunk_5 < 1024) {
                                uint32_t _prmt_b32_24;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_24) : "r"(_sysv_ld_20[0]), "r"(_sysv_ld_20[1]));
                                uint32_t _prmt_b32_25;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_25) : "r"(_sysv_ld_20[2]), "r"(_sysv_ld_20[3]));
                                uint32_t _prmt_b32_26;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_26) : "r"(_sysv_ld_21[0]), "r"(_sysv_ld_21[1]));
                                uint32_t _prmt_b32_27;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_27) : "r"(_sysv_ld_21[2]), "r"(_sysv_ld_21[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_5 / 256 * 4112 + 2 * (chunk_5 % 256 * 8))), "r"(_prmt_b32_24), "r"(_prmt_b32_25), "r"(_prmt_b32_26), "r"(_prmt_b32_27) : "memory");
                            }
                            int chunk_6 = tid + 768;
                            if (chunk_6 < 1024) {
                                uint32_t _prmt_b32_28;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_28) : "r"(_sysv_ld_22[0]), "r"(_sysv_ld_22[1]));
                                uint32_t _prmt_b32_29;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_29) : "r"(_sysv_ld_22[2]), "r"(_sysv_ld_22[3]));
                                uint32_t _prmt_b32_30;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_30) : "r"(_sysv_ld_23[0]), "r"(_sysv_ld_23[1]));
                                uint32_t _prmt_b32_31;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_31) : "r"(_sysv_ld_23[2]), "r"(_sysv_ld_23[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_6 / 256 * 4112 + 2 * (chunk_6 % 256 * 8))), "r"(_prmt_b32_28), "r"(_prmt_b32_29), "r"(_prmt_b32_30), "r"(_prmt_b32_31) : "memory");
                            }
                            break;
                        }
                        if (bid >= 0) {
                            unsigned long long gtimer_0;
                            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0) :: "memory");
                            unsigned int begin = (unsigned int)gtimer_0;
                            #pragma unroll 1
                            for (int _wait = 0; _wait < 1; _wait += 0) {
                                unsigned long long gtimer_1;
                                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_1) :: "memory");
                                if ((unsigned int)gtimer_1 - begin >= 256) {
                                    break;
                                }
                            }
                        }
                    }
                }
                unsigned int _act_norm_words_reg_12[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_12[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_13[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_13[_lr] = _smem_ptr[((2056 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_14[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_14[_lr] = _smem_ptr[((4112 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_norm_words_reg_15[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_norm_words_reg_15[_lr] = _smem_ptr[((6168 + tid * 8) / 2) + _lr];
                }
                float values[32];
                float squares[4];
                float inverse[4];
                #pragma unroll
                for (int query_3 = 0; query_3 < 4; query_3++) {
                    squares[query_3] = 0.0f;
                }
                float _act_norm_words_reg_12_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_12_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_12_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_12[_pair]));
                }
                #pragma unroll
                for (int item_13 = 0; item_13 < 8; item_13++) {
                    values[item_13] = _act_norm_words_reg_12_f32[item_13];
                }
                float _act_norm_words_reg_13_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_13_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_13_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_13[_pair]));
                }
                #pragma unroll
                for (int item_14 = 0; item_14 < 8; item_14++) {
                    values[8 + item_14] = _act_norm_words_reg_13_f32[item_14];
                }
                float _act_norm_words_reg_14_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_14_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_14_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_14[_pair]));
                }
                #pragma unroll
                for (int item_15 = 0; item_15 < 8; item_15++) {
                    values[16 + item_15] = _act_norm_words_reg_14_f32[item_15];
                }
                float _act_norm_words_reg_15_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_norm_words_reg_15_f32[_pair * 2])[0]), "=f"((&_act_norm_words_reg_15_f32[_pair * 2])[1])
                        : "r"(_act_norm_words_reg_15[_pair]));
                }
                #pragma unroll
                for (int item_16 = 0; item_16 < 8; item_16++) {
                    values[24 + item_16] = _act_norm_words_reg_15_f32[item_16];
                }
                #pragma unroll
                for (int vector = 0; vector < 1; vector++) {
                    #pragma unroll
                    for (int pair_12 = 0; pair_12 < 4; pair_12++) {
                        #pragma unroll
                        for (int query_4 = 0; query_4 < 4; query_4++) {
                            float _fma_14 = __fmaf_rn(values[query_4 * 8 + (vector * 8 + pair_12 * 2)], values[query_4 * 8 + (vector * 8 + pair_12 * 2)], values[query_4 * 8 + (vector * 8 + pair_12 * 2 + 1)] * values[query_4 * 8 + (vector * 8 + pair_12 * 2 + 1)]);
                            float pair_sum = _fma_14;
                            squares[query_4] = squares[query_4] + pair_sum;
                        }
                    }
                }
                #pragma unroll
                for (int step_1 = 0; step_1 < 5; step_1++) {
                    #pragma unroll
                    for (int query_5 = 0; query_5 < 4; query_5++) {
                        float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, squares[query_5], 16 >> step_1, 32);
                        squares[query_5] = squares[query_5] + _shfl_down_1;
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int query_6 = 0; query_6 < 4; query_6++) {
                        scratch[query_6 * 8 + warp] = squares[query_6];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 4) {
                    float row_total = scratch[tid * 8];
                    #pragma unroll
                    for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                        row_total = row_total + scratch[tid * 8 + warp_3];
                    }
                    float _fma_15 = __fmaf_rn(row_total, 0.00048828125f, 1e-05f);
                    float _rsqrt_1 = rsqrtf(_fma_15);
                    scratch[32 + tid] = _rsqrt_1;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                #pragma unroll
                for (int query_7 = 0; query_7 < 4; query_7++) {
                    inverse[query_7] = scratch[32 + query_7];
                }
                int column_2 = tid * 8;
                float normalized[32];
                #pragma unroll
                for (int item_17 = 0; item_17 < 8; item_17++) {
                    #pragma unroll
                    for (int query_8 = 0; query_8 < 4; query_8++) {
                        normalized[query_8 * 8 + item_17] = values[query_8 * 8 + item_17] * (_vec_load_3[item_17] * inverse[query_8]);
                    }
                }
                #pragma unroll
                for (int query_9 = 0; query_9 < 4; query_9++) {
                    unsigned int packed[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized + query_9 * 8)[_lp*2 + 0], (normalized + query_9 * 8)[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)((query_9 * 2056 + column_2) * 2)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float accum_1[12];
                #pragma unroll
                for (int m_2 = 0; m_2 < 2; m_2++) {
                    #pragma unroll
                    for (int item_18 = 0; item_18 < 4; item_18++) {
                        accum_1[m_2 * 4 + item_18] = 0.0f;
                    }
                }
                for (int page_1 = 0; page_1 < 4; page_1++) {
                    int sequence_1 = 12 * (int)(bid < 82) + page_1;
                    mbarrier_wait(ring_full_addr + (sequence_1 % 4) * 8, sequence_1 / 4 % 2);
                    if (page_1 == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region_1 = (12 * (int)(bid < 82) + page_1) % 4 * 36864;
                    int slot_words_1 = region_1 / 4;
                    unsigned int b_even_1[2];
                    unsigned int b_odd_1[2];
                    int k0_1 = page_1 * 512 + warp * 64;
                    unsigned int _ring_u32_reg_10[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_10[_lr] = _smem_ptr[(slot_words_1 + warp * 4 * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_11[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_11[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 4) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even_1[4];
                    unsigned int pair_odd_1[4];
                    int token_2 = lane % 4;
                    int column_0 = k0_1 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even_1[0]), "=r"(pair_even_1[1]), "=r"(pair_even_1[2]), "=r"(pair_even_1[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token_2 * 1028 + column_0 / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_12[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_12[_lr] = _smem_ptr[(slot_words_1 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_13[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_13[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_1 = lane % 4;
                        int column_1_1 = k0_1 + 32 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pair_odd_1[0]), "=r"(pair_odd_1[1]), "=r"(pair_odd_1[2]), "=r"(pair_odd_1[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_1 * 1028 + column_1_1 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_10[0]), "r"(_ring_u32_reg_10[1]), "r"(_ring_u32_reg_10[2]), "r"(_ring_u32_reg_10[3]), "r"(pair_even_1[0]), "r"(pair_even_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_11[0]), "r"(_ring_u32_reg_11[1]), "r"(_ring_u32_reg_11[2]), "r"(_ring_u32_reg_11[3]), "r"(pair_even_1[0]), "r"(pair_even_1[1]));
                    unsigned int _ring_u32_reg_14[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_14[_lr] = _smem_ptr[(slot_words_1 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_15[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_15[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_12[0]), "r"(_ring_u32_reg_12[1]), "r"(_ring_u32_reg_12[2]), "r"(_ring_u32_reg_12[3]), "r"(pair_even_1[2]), "r"(pair_even_1[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_13[0]), "r"(_ring_u32_reg_13[1]), "r"(_ring_u32_reg_13[2]), "r"(_ring_u32_reg_13[3]), "r"(pair_even_1[2]), "r"(pair_even_1[(2) + 1]));
                    unsigned int _ring_u32_reg_16[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_16[_lr] = _smem_ptr[(slot_words_1 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_17[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_17[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_14[0]), "r"(_ring_u32_reg_14[1]), "r"(_ring_u32_reg_14[2]), "r"(_ring_u32_reg_14[3]), "r"(pair_odd_1[0]), "r"(pair_odd_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_15[0]), "r"(_ring_u32_reg_15[1]), "r"(_ring_u32_reg_15[2]), "r"(_ring_u32_reg_15[3]), "r"(pair_odd_1[0]), "r"(pair_odd_1[1]));
                    unsigned int _ring_u32_reg_18[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_18[_lr] = _smem_ptr[(slot_words_1 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_19[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_19[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_16[0]), "r"(_ring_u32_reg_16[1]), "r"(_ring_u32_reg_16[2]), "r"(_ring_u32_reg_16[3]), "r"(pair_odd_1[2]), "r"(pair_odd_1[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_17[0]), "r"(_ring_u32_reg_17[1]), "r"(_ring_u32_reg_17[2]), "r"(_ring_u32_reg_17[3]), "r"(pair_odd_1[2]), "r"(pair_odd_1[(2) + 1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + ((12 * (int)(bid < 82) + page_1) % 4) * 8);
                }
                int group_1 = lane / 4;
                int lane_pair_1 = lane % 4;
                if (lane_pair_1 * 2 < 4) {
                    #pragma unroll
                    for (int m_3 = 0; m_3 < 2; m_3++) {
                        int row_1 = m_3 * 16 + group_1;
                        int base_2 = warp * 129 + lane_pair_1 * 2 * 32 + row_1;
                        scratch[base_2] = accum_1[m_3 * 4];
                        scratch[base_2 + 8] = accum_1[m_3 * 4 + 2];
                        if (lane_pair_1 * 2 + 1 < 4) {
                            scratch[base_2 + 32] = accum_1[m_3 * 4 + 1];
                            scratch[base_2 + 32 + 8] = accum_1[m_3 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 128) {
                    float value_1 = scratch[tid];
                    #pragma unroll
                    for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                        value_1 = value_1 + scratch[warp_4 * 129 + tid];
                    }
                    int tile = bid - 4 * (int)(bid >= 132);
                    if (tile < 128) {
                        __nv_bfloat162 _bf16x2_2 = __float22bfloat162_rn(make_float2(value_1, 0.0f));
                        unsigned int low_2 = __as_u32(_bf16x2_2) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (18432 + tid / 32 * 4096 + tile * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_2 | tag_1 << 16)) : "memory");
                    } else {
                        int pe_index = (tile - 128) * 32 + tid % 32;
                        __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(value_1);
                        float rounded_1 = (float)_cvt_bf16_1;
                        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, rounded_1, 1);
                        float partner_1 = _shfl_xor_1;
                        int angle_1 = tid / 32 * 64 + (pe_index % 64 & -2);
                        float cosine_1 = Freq[angle_1];
                        float sine_1 = Freq[angle_1 + 1];
                        float _fma_16 = __fmaf_rn(rounded_1, cosine_1, -(partner_1 * sine_1));
                        float rotated_1 = _fma_16;
                        if (pe_index % 2 == 1) {
                            float _fma_17 = __fmaf_rn(rounded_1, cosine_1, partner_1 * sine_1);
                            rotated_1 = _fma_17;
                        }
                        __nv_bfloat162 _bf16x2_3 = __float22bfloat162_rn(make_float2(rotated_1, 0.0f));
                        unsigned int low_3 = __as_u32(_bf16x2_3) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (16384 + tid / 32 * 512 + pe_index))), "r"(static_cast<unsigned int>(low_3 | tag_1 << 16)) : "memory");
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                mbarrier_arrive(norm_free_addr);
                int served = peer_rank - 3;
                if (bid >= 132 && bid < 148 && served >= 0 && served < 3) {
                    unsigned long long base_3 = peer_base0;
                    if (peer_rank - 3 == 1) {
                        base_3 = peer_base1;
                    }
                    if (peer_rank - 3 == 2) {
                        base_3 = peer_base2;
                    }
                    if (peer_rank - 3 == 3) {
                        base_3 = peer_base3;
                    }
                    if (peer_rank - 3 == 4) {
                        base_3 = peer_base4;
                    }
                    if (peer_rank - 3 == 5) {
                        base_3 = peer_base5;
                    }
                    if (peer_rank - 3 == 6) {
                        base_3 = peer_base6;
                    }
                    if (peer_rank - 3 == 7) {
                        base_3 = peer_base7;
                    }
                    unsigned long long operands = base_3 + (unsigned long long)936064;
                    int first_tile = (bid - 132) * 9;
                    float accum_0[12];
                    for (int extra = 0; extra < 9; extra++) {
                        int pushed_first = 12 * (int)(bid < 82) + 4 * (1 + extra);
                        int pushed_tile = first_tile + extra;
                        #pragma unroll
                        for (int m_4 = 0; m_4 < 2; m_4++) {
                            #pragma unroll
                            for (int item_19 = 0; item_19 < 4; item_19++) {
                                accum_0[m_4 * 4 + item_19] = 0.0f;
                            }
                        }
                        for (int page_2 = 0; page_2 < 4; page_2++) {
                            int sequence_2 = pushed_first + page_2;
                            mbarrier_wait(ring_full_addr + (sequence_2 % 4) * 8, sequence_2 / 4 % 2);
                            if (page_2 == 0) {
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            int region_2 = (pushed_first + page_2) % 4 * 36864;
                            int slot_words_2 = region_2 / 4;
                            unsigned int b_even_2[2];
                            unsigned int b_odd_2[2];
                            int k0_2 = page_2 * 512 + warp * 64;
                            unsigned int _ring_u32_reg_20[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_20[_lr] = _smem_ptr[(slot_words_2 + warp * 4 * 128 + lane * 4) + _lr];
                            }
                            unsigned int _ring_u32_reg_21[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_21[_lr] = _smem_ptr[(slot_words_2 + (32 + warp * 4) * 128 + lane * 4) + _lr];
                            }
                            unsigned int pair_even_2[4];
                            unsigned int pair_odd_2[4];
                            int token_3 = lane % 4;
                            int column_0_1 = k0_2 + lane / 8 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(pair_even_2[0]), "=r"(pair_even_2[1]), "=r"(pair_even_2[2]), "=r"(pair_even_2[3])
                                : "r"(act_norm_words_addr + (unsigned int)((token_3 * 1028 + column_0_1 / 2) * 4))
                                : "memory");
                            unsigned int _ring_u32_reg_22[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_22[_lr] = _smem_ptr[(slot_words_2 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                            }
                            unsigned int _ring_u32_reg_23[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_23[_lr] = _smem_ptr[(slot_words_2 + (32 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                            }
                            {
                                int token_0_2 = lane % 4;
                                int column_1_2 = k0_2 + 32 + lane / 8 * 8;
                                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                    : "=r"(pair_odd_2[0]), "=r"(pair_odd_2[1]), "=r"(pair_odd_2[2]), "=r"(pair_odd_2[3])
                                    : "r"(act_norm_words_addr + (unsigned int)((token_0_2 * 1028 + column_1_2 / 2) * 4))
                                    : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                                : "r"(_ring_u32_reg_20[0]), "r"(_ring_u32_reg_20[1]), "r"(_ring_u32_reg_20[2]), "r"(_ring_u32_reg_20[3]), "r"(pair_even_2[0]), "r"(pair_even_2[1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                                : "r"(_ring_u32_reg_21[0]), "r"(_ring_u32_reg_21[1]), "r"(_ring_u32_reg_21[2]), "r"(_ring_u32_reg_21[3]), "r"(pair_even_2[0]), "r"(pair_even_2[1]));
                            unsigned int _ring_u32_reg_24[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_24[_lr] = _smem_ptr[(slot_words_2 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                            }
                            unsigned int _ring_u32_reg_25[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_25[_lr] = _smem_ptr[(slot_words_2 + (32 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                                : "r"(_ring_u32_reg_22[0]), "r"(_ring_u32_reg_22[1]), "r"(_ring_u32_reg_22[2]), "r"(_ring_u32_reg_22[3]), "r"(pair_even_2[2]), "r"(pair_even_2[(2) + 1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                                : "r"(_ring_u32_reg_23[0]), "r"(_ring_u32_reg_23[1]), "r"(_ring_u32_reg_23[2]), "r"(_ring_u32_reg_23[3]), "r"(pair_even_2[2]), "r"(pair_even_2[(2) + 1]));
                            unsigned int _ring_u32_reg_26[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_26[_lr] = _smem_ptr[(slot_words_2 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                            }
                            unsigned int _ring_u32_reg_27[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_27[_lr] = _smem_ptr[(slot_words_2 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                                : "r"(_ring_u32_reg_24[0]), "r"(_ring_u32_reg_24[1]), "r"(_ring_u32_reg_24[2]), "r"(_ring_u32_reg_24[3]), "r"(pair_odd_2[0]), "r"(pair_odd_2[1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                                : "r"(_ring_u32_reg_25[0]), "r"(_ring_u32_reg_25[1]), "r"(_ring_u32_reg_25[2]), "r"(_ring_u32_reg_25[3]), "r"(pair_odd_2[0]), "r"(pair_odd_2[1]));
                            unsigned int _ring_u32_reg_28[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_28[_lr] = _smem_ptr[(slot_words_2 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                            }
                            unsigned int _ring_u32_reg_29[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_29[_lr] = _smem_ptr[(slot_words_2 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                                : "r"(_ring_u32_reg_26[0]), "r"(_ring_u32_reg_26[1]), "r"(_ring_u32_reg_26[2]), "r"(_ring_u32_reg_26[3]), "r"(pair_odd_2[2]), "r"(pair_odd_2[(2) + 1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                                : "r"(_ring_u32_reg_27[0]), "r"(_ring_u32_reg_27[1]), "r"(_ring_u32_reg_27[2]), "r"(_ring_u32_reg_27[3]), "r"(pair_odd_2[2]), "r"(pair_odd_2[(2) + 1]));
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(ring_empty_addr + ((pushed_first + page_2) % 4) * 8);
                        }
                        int group_0 = lane / 4;
                        int lane_pair_1_1 = lane % 4;
                        if (lane_pair_1_1 * 2 < 4) {
                            #pragma unroll
                            for (int m_5 = 0; m_5 < 2; m_5++) {
                                int row_2 = m_5 * 16 + group_0;
                                int base_0 = warp * 129 + lane_pair_1_1 * 2 * 32 + row_2;
                                scratch[base_0] = accum_0[m_5 * 4];
                                scratch[base_0 + 8] = accum_0[m_5 * 4 + 2];
                                if (lane_pair_1_1 * 2 + 1 < 4) {
                                    scratch[base_0 + 32] = accum_0[m_5 * 4 + 1];
                                    scratch[base_0 + 32 + 8] = accum_0[m_5 * 4 + 3];
                                }
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 128) {
                            float value_2 = scratch[tid];
                            #pragma unroll
                            for (int warp_5 = 1; warp_5 < 8; warp_5++) {
                                value_2 = value_2 + scratch[warp_5 * 129 + tid];
                            }
                            if (pushed_tile < 128) {
                                __nv_bfloat162 _bf16x2_4 = __float22bfloat162_rn(make_float2(value_2, 0.0f));
                                unsigned int low_4 = __as_u32(_bf16x2_4) & 65535;
                                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(operands + (unsigned long long)((tid / 32 * 4096 + pushed_tile * 32 + tid % 32) * 4)))), "r"(static_cast<unsigned int>(low_4 | tag_1 << 16)) : "memory");
                            } else {
                                __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(value_2);
                                float rounded_2 = (float)_cvt_bf16_2;
                                float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, rounded_2, 1);
                                float partner_2 = _shfl_xor_2;
                                int angle_2 = tid / 32 * 64 + (((pushed_tile - 128) * 32 + tid % 32) % 64 & -2);
                                float cosine_2 = Freq[angle_2];
                                float sine_2 = Freq[angle_2 + 1];
                                float _fma_18 = __fmaf_rn(rounded_2, cosine_2, -(partner_2 * sine_2));
                                float rotated_2 = _fma_18;
                                if (((pushed_tile - 128) * 32 + tid % 32) % 2 == 1) {
                                    float _fma_19 = __fmaf_rn(rounded_2, cosine_2, partner_2 * sine_2);
                                    rotated_2 = _fma_19;
                                }
                                __nv_bfloat162 _bf16x2_5 = __float22bfloat162_rn(make_float2(rotated_2, 0.0f));
                                unsigned int low_5 = __as_u32(_bf16x2_5) & 65535;
                                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(operands + (unsigned long long)((16384 + tid / 32 * 512 + ((pushed_tile - 128) * 32 + tid % 32)) * 4)))), "r"(static_cast<unsigned int>(low_5 | tag_1 << 16)) : "memory");
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                    }
                }
            }
            if (bid >= 128 && bid < 132) {
                int query_10 = bid - 128;
                int column_3 = tid * 2;
                unsigned int pair_13[1];
                #pragma unroll 1
                for (int _poll_1 = 0; _poll_1 < 1; _poll_1 += 0) {
                    uint32_t _relaxed_ld_12;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_12) : "l"(Handoff + (8192 + query_10 * 512 + column_3)) : "memory");
                    unsigned int low_6 = _relaxed_ld_12;
                    uint32_t _relaxed_ld_13;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_13) : "l"(Handoff + (8192 + query_10 * 512 + column_3 + 1)) : "memory");
                    unsigned int high = _relaxed_ld_13;
                    uint32_t _prmt_b32_32;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_32) : "r"(low_6), "r"(high));
                    pair_13[0] = _prmt_b32_32;
                    if (((low_6 ^ tag_1 << 16 | high ^ tag_1 << 16) & 4294901760u) == 0) {
                        break;
                    }
                }
                float pair_f32[2];
                #pragma unroll
                for (int _pair = 0; _pair < 1; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&pair_f32[_pair * 2])[0]), "=f"((&pair_f32[_pair * 2])[1])
                        : "r"(pair_13[_pair]));
                }
                float x = pair_f32[0];
                float y = pair_f32[1];
                float _fma_20 = __fmaf_rn(x, x, y * y);
                float square = _fma_20;
                #pragma unroll
                for (int step_2 = 0; step_2 < 5; step_2++) {
                    float _shfl_down_2 = __shfl_down_sync(0xFFFFFFFF, square, 16 >> step_2, 32);
                    square = square + _shfl_down_2;
                }
                if (lane == 0) {
                    scratch[warp] = square;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float total = 0.0f;
                #pragma unroll
                for (int pair_14 = 0; pair_14 < 4; pair_14++) {
                    total = total + (scratch[pair_14 * 2] + scratch[pair_14 * 2 + 1]);
                }
                float _fma_21 = __fmaf_rn(total, 0.001953125f, 1e-05f);
                float _rsqrt_2 = rsqrtf(_fma_21);
                float inv = _rsqrt_2;
                int position = CurPos[0];
                __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(x * (inv * GammaKV[column_3]));
                float low_7 = (float)_cvt_bf16_3;
                __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(y * (inv * GammaKV[column_3 + 1]));
                float high_1 = (float)_cvt_bf16_4;
                uint16_t _e4m3x2_f32_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(high_1), "f"(low_7));
                KVCachePtr[(long long)BlockTable[position + query_10 >> 6] * 18432 + (long long)((position + query_10) % 64 * 288 + tid)] = _e4m3x2_f32_1;
                int target_1 = peer_rank - 3;
                if (target_1 >= 0 && target_1 < 3) {
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < ((1) ? 128 : 256)) {
                        int query_0 = bid - 128;
                        unsigned int kv_word = reinterpret_cast<unsigned int*>(KVCachePtr + ((long long)BlockTable[CurPos[0] + query_0 >> 6] * 18432 + (long long)((CurPos[0] + query_0) % 64 * 288 + tid * 2)))[0];
                        int parity_1 = (int)((epoch + 1) % 2);
                        int offset_1 = 917632 + ((parity_1 * 4 + query_0) * 288 + tid) * 8;
                        unsigned long long base_4 = peer_base0;
                        if (target_1 == 1) {
                            base_4 = peer_base1;
                        }
                        if (target_1 == 2) {
                            base_4 = peer_base2;
                        }
                        if (target_1 == 3) {
                            base_4 = peer_base3;
                        }
                        if (target_1 == 4) {
                            base_4 = peer_base4;
                        }
                        if (target_1 == 5) {
                            base_4 = peer_base5;
                        }
                        if (target_1 == 6) {
                            base_4 = peer_base6;
                        }
                        if (target_1 == 7) {
                            base_4 = peer_base7;
                        }
                        reinterpret_cast<volatile unsigned long long*>(base_4 + (unsigned long long)offset_1)[0] = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)kv_word;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (148 + bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            if (bid < 128) {
                {
                    int query_11 = bid / 32;
                    int _min_21 = ((CurPos[0] + query_11 + 1) < (2048) ? (CurPos[0] + query_11 + 1) : (2048));
                    if (_min_21 > bid % 32 * 64) {
                        unsigned int tag_high_1 = tag_1 << 16;
                        {
                            #pragma unroll 1
                            for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                                int chunk_7 = tid;
                                int first_2 = 18432 + query_11 * 4096 + chunk_7 * 8;
                                if (chunk_7 >= 512) {
                                    first_2 = 16384 + query_11 * 512 + (chunk_7 - 512) * 8;
                                }
                                int first_0 = first_2;
                                uint32_t _sysv_ld_30[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_30[0]), "=r"(_sysv_ld_30[1]), "=r"(_sysv_ld_30[2]), "=r"(_sysv_ld_30[3]) : "l"(Handoff + first_0) : "memory");
                                uint32_t _sysv_ld_31[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_31[0]), "=r"(_sysv_ld_31[1]), "=r"(_sysv_ld_31[2]), "=r"(_sysv_ld_31[3]) : "l"(Handoff + (first_0 + 4)) : "memory");
                                int chunk_1_1 = tid + 256;
                                if (chunk_1_1 >= 576) {
                                    chunk_1_1 = tid;
                                }
                                int first_2_1 = 18432 + query_11 * 4096 + chunk_1_1 * 8;
                                if (chunk_1_1 >= 512) {
                                    first_2_1 = 16384 + query_11 * 512 + (chunk_1_1 - 512) * 8;
                                }
                                int first_3_1 = first_2_1;
                                uint32_t _sysv_ld_32[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_32[0]), "=r"(_sysv_ld_32[1]), "=r"(_sysv_ld_32[2]), "=r"(_sysv_ld_32[3]) : "l"(Handoff + first_3_1) : "memory");
                                uint32_t _sysv_ld_33[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_33[0]), "=r"(_sysv_ld_33[1]), "=r"(_sysv_ld_33[2]), "=r"(_sysv_ld_33[3]) : "l"(Handoff + (first_3_1 + 4)) : "memory");
                                int chunk_4_1 = tid + 512;
                                if (chunk_4_1 >= 576) {
                                    chunk_4_1 = tid;
                                }
                                int first_5_1 = 18432 + query_11 * 4096 + chunk_4_1 * 8;
                                if (chunk_4_1 >= 512) {
                                    first_5_1 = 16384 + query_11 * 512 + (chunk_4_1 - 512) * 8;
                                }
                                int first_6 = first_5_1;
                                uint32_t _sysv_ld_34[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_34[0]), "=r"(_sysv_ld_34[1]), "=r"(_sysv_ld_34[2]), "=r"(_sysv_ld_34[3]) : "l"(Handoff + first_6) : "memory");
                                uint32_t _sysv_ld_35[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_35[0]), "=r"(_sysv_ld_35[1]), "=r"(_sysv_ld_35[2]), "=r"(_sysv_ld_35[3]) : "l"(Handoff + (first_6 + 4)) : "memory");
                                unsigned int stale_1 = 0;
                                stale_1 = stale_1 | _sysv_ld_30[0] & 4294901760u ^ tag_high_1 | _sysv_ld_31[0] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_30[1] & 4294901760u ^ tag_high_1 | _sysv_ld_31[1] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_30[2] & 4294901760u ^ tag_high_1 | _sysv_ld_31[2] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_30[3] & 4294901760u ^ tag_high_1 | _sysv_ld_31[3] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_32[0] & 4294901760u ^ tag_high_1 | _sysv_ld_33[0] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_32[1] & 4294901760u ^ tag_high_1 | _sysv_ld_33[1] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_32[2] & 4294901760u ^ tag_high_1 | _sysv_ld_33[2] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_32[3] & 4294901760u ^ tag_high_1 | _sysv_ld_33[3] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_34[0] & 4294901760u ^ tag_high_1 | _sysv_ld_35[0] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_34[1] & 4294901760u ^ tag_high_1 | _sysv_ld_35[1] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_34[2] & 4294901760u ^ tag_high_1 | _sysv_ld_35[2] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_34[3] & 4294901760u ^ tag_high_1 | _sysv_ld_35[3] & 4294901760u ^ tag_high_1;
                                if (stale_1 == 0) {
                                    int chunk_0_1 = tid;
                                    if (chunk_0_1 < 576) {
                                        if (chunk_0_1 < 512) {
                                            int head = chunk_0_1 / 64;
                                            int group_2 = chunk_0_1 % 64 / 2 * 16;
                                            int half = chunk_0_1 % 2 * 8;
                                            uint32_t _prmt_b32_57;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_57) : "r"(_sysv_ld_30[0]), "r"(_sysv_ld_30[1]));
                                            uint32_t _prmt_b32_58;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_58) : "r"(_sysv_ld_31[0]), "r"(_sysv_ld_31[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_2 / 64 * 2048 + head * 128 + (group_2 % 64 * 2 ^ head % 8 * 16) + half)), "r"(_prmt_b32_57), "r"(_prmt_b32_58) : "memory");
                                            uint32_t _prmt_b32_59;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_59) : "r"(_sysv_ld_30[2]), "r"(_sysv_ld_30[3]));
                                            uint32_t _prmt_b32_60;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_60) : "r"(_sysv_ld_31[2]), "r"(_sysv_ld_31[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_2 + 8) / 64 * 2048 + head * 128 + ((group_2 + 8) % 64 * 2 ^ head % 8 * 16) + half)), "r"(_prmt_b32_59), "r"(_prmt_b32_60) : "memory");
                                        }
                                        if (chunk_0_1 >= 512) {
                                            int head_1 = chunk_0_1 / 64;
                                            int col = chunk_0_1 % 64 * 8;
                                            int offset_2 = col / 64 * 2048 + head_1 * 128 + (col % 64 * 2 ^ head_1 % 8 * 16);
                                            if (chunk_0_1 >= 512) {
                                                int lane_0 = chunk_0_1 - 512;
                                                offset_2 = 16384 + lane_0 / 8 * 128 + (lane_0 % 8 ^ lane_0 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_61;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_61) : "r"(_sysv_ld_30[0]), "r"(_sysv_ld_30[1]));
                                            uint32_t _prmt_b32_62;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_62) : "r"(_sysv_ld_30[2]), "r"(_sysv_ld_30[3]));
                                            uint32_t _prmt_b32_63;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_63) : "r"(_sysv_ld_31[0]), "r"(_sysv_ld_31[1]));
                                            uint32_t _prmt_b32_64;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_64) : "r"(_sysv_ld_31[2]), "r"(_sysv_ld_31[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_2), "r"(_prmt_b32_61), "r"(_prmt_b32_62), "r"(_prmt_b32_63), "r"(_prmt_b32_64) : "memory");
                                        }
                                    }
                                    int chunk_2_1 = tid + 256;
                                    if (chunk_2_1 < 576) {
                                        if (chunk_2_1 < 512) {
                                            int head_2 = chunk_2_1 / 64;
                                            int group_3 = chunk_2_1 % 64 / 2 * 16;
                                            int half_1 = chunk_2_1 % 2 * 8;
                                            uint32_t _prmt_b32_65;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_65) : "r"(_sysv_ld_32[0]), "r"(_sysv_ld_32[1]));
                                            uint32_t _prmt_b32_66;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_66) : "r"(_sysv_ld_33[0]), "r"(_sysv_ld_33[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_3 / 64 * 2048 + head_2 * 128 + (group_3 % 64 * 2 ^ head_2 % 8 * 16) + half_1)), "r"(_prmt_b32_65), "r"(_prmt_b32_66) : "memory");
                                            uint32_t _prmt_b32_67;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_67) : "r"(_sysv_ld_32[2]), "r"(_sysv_ld_32[3]));
                                            uint32_t _prmt_b32_68;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_68) : "r"(_sysv_ld_33[2]), "r"(_sysv_ld_33[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_3 + 8) / 64 * 2048 + head_2 * 128 + ((group_3 + 8) % 64 * 2 ^ head_2 % 8 * 16) + half_1)), "r"(_prmt_b32_67), "r"(_prmt_b32_68) : "memory");
                                        }
                                        if (chunk_2_1 >= 512) {
                                            int head_3 = chunk_2_1 / 64;
                                            int col_1 = chunk_2_1 % 64 * 8;
                                            int offset_3 = col_1 / 64 * 2048 + head_3 * 128 + (col_1 % 64 * 2 ^ head_3 % 8 * 16);
                                            if (chunk_2_1 >= 512) {
                                                int lane_0_1 = chunk_2_1 - 512;
                                                offset_3 = 16384 + lane_0_1 / 8 * 128 + (lane_0_1 % 8 ^ lane_0_1 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_69;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_69) : "r"(_sysv_ld_32[0]), "r"(_sysv_ld_32[1]));
                                            uint32_t _prmt_b32_70;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_70) : "r"(_sysv_ld_32[2]), "r"(_sysv_ld_32[3]));
                                            uint32_t _prmt_b32_71;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_71) : "r"(_sysv_ld_33[0]), "r"(_sysv_ld_33[1]));
                                            uint32_t _prmt_b32_72;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_72) : "r"(_sysv_ld_33[2]), "r"(_sysv_ld_33[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_3), "r"(_prmt_b32_69), "r"(_prmt_b32_70), "r"(_prmt_b32_71), "r"(_prmt_b32_72) : "memory");
                                        }
                                    }
                                    int chunk_3_1 = tid + 512;
                                    if (chunk_3_1 < 576) {
                                        if (chunk_3_1 < 512) {
                                            int head_4 = chunk_3_1 / 64;
                                            int group_4 = chunk_3_1 % 64 / 2 * 16;
                                            int half_2 = chunk_3_1 % 2 * 8;
                                            uint32_t _prmt_b32_73;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_73) : "r"(_sysv_ld_34[0]), "r"(_sysv_ld_34[1]));
                                            uint32_t _prmt_b32_74;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_74) : "r"(_sysv_ld_35[0]), "r"(_sysv_ld_35[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_4 / 64 * 2048 + head_4 * 128 + (group_4 % 64 * 2 ^ head_4 % 8 * 16) + half_2)), "r"(_prmt_b32_73), "r"(_prmt_b32_74) : "memory");
                                            uint32_t _prmt_b32_75;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_75) : "r"(_sysv_ld_34[2]), "r"(_sysv_ld_34[3]));
                                            uint32_t _prmt_b32_76;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_76) : "r"(_sysv_ld_35[2]), "r"(_sysv_ld_35[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_4 + 8) / 64 * 2048 + head_4 * 128 + ((group_4 + 8) % 64 * 2 ^ head_4 % 8 * 16) + half_2)), "r"(_prmt_b32_75), "r"(_prmt_b32_76) : "memory");
                                        }
                                        if (chunk_3_1 >= 512) {
                                            int head_5 = chunk_3_1 / 64;
                                            int col_2 = chunk_3_1 % 64 * 8;
                                            int offset_4 = col_2 / 64 * 2048 + head_5 * 128 + (col_2 % 64 * 2 ^ head_5 % 8 * 16);
                                            if (chunk_3_1 >= 512) {
                                                int lane_0_2 = chunk_3_1 - 512;
                                                offset_4 = 16384 + lane_0_2 / 8 * 128 + (lane_0_2 % 8 ^ lane_0_2 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_77;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_77) : "r"(_sysv_ld_34[0]), "r"(_sysv_ld_34[1]));
                                            uint32_t _prmt_b32_78;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_78) : "r"(_sysv_ld_34[2]), "r"(_sysv_ld_34[3]));
                                            uint32_t _prmt_b32_79;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_79) : "r"(_sysv_ld_35[0]), "r"(_sysv_ld_35[1]));
                                            uint32_t _prmt_b32_80;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_80) : "r"(_sysv_ld_35[2]), "r"(_sysv_ld_35[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_4), "r"(_prmt_b32_77), "r"(_prmt_b32_78), "r"(_prmt_b32_79), "r"(_prmt_b32_80) : "memory");
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    int query_0_1 = bid / 32;
                    int split = bid % 32;
                    int context = CurPos[0] + query_0_1 + 1;
                    int _min_22 = ((context) < (2048) ? (context) : (2048));
                    int score_count = _min_22;
                    int split_count = (score_count + 64 - 1) / 64;
                    int active = (int)(split < split_count);
                    int index_sequence = ((bid < 128 || bid >= 132) ? 12 * (int)(bid < 82) + 4 - 1 : ((bid < 82) ? 12 : 0));
                    int first_4 = index_sequence + 1;
                    int last = index_sequence + 2;
                    int key_base = warp * 8;
                    float scores[4];
                    int head_lo = lane / 4;
                    int quad = lane % 4;
                    if (active != 0) {
                        int warp_0 = warp;
                        int group_5 = lane / 4;
                        int quad_1 = lane % 4;
                        int row_base = warp_0 * 16;
                        unsigned int km_a[16];
                        unsigned int km_b[8];
                        float km_s[4];
                        float km_t[4];
                        if (warp_0 < 4) {
                            #pragma unroll
                            for (int frag = 0; frag < 4; frag++) {
                                int row_3 = row_base + lane % 16;
                                int col_3 = frag * 16 + lane / 16 * 8;
                                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                    : "=r"(km_a[frag * 4]), "=r"(km_a[frag * 4 + 1]), "=r"(km_a[frag * 4 + 2]), "=r"(km_a[frag * 4 + 3])
                                    : "r"(ring_addr - 16384 + 182272 + (unsigned int)(row_3 * 128) + (unsigned int)(col_3 * 2 ^ (row_3 & 7) << 4))
                                    : "memory");
                                int row_0 = lane % 8;
                                int col_1_1 = frag * 16 + lane / 8 % 2 * 8;
                                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                    : "=r"(km_b[frag * 2]), "=r"(km_b[frag * 2 + 1])
                                    : "r"(ring_addr - 16384 + 163840 + 16384 + (unsigned int)(row_0 * 128) + (unsigned int)(col_1_1 * 2 ^ (row_0 & 7) << 4))
                                    : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(km_s[0]), "=f"(km_s[1]), "=f"(km_s[2]), "=f"(km_s[3])
                                : "r"(km_a[0]), "r"(km_a[1]), "r"(km_a[2]), "r"(km_a[3]), "r"(km_b[0]), "r"(km_b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(km_t[0]), "=f"(km_t[1]), "=f"(km_t[2]), "=f"(km_t[3])
                                : "r"(km_a[4]), "r"(km_a[(4) + 1]), "r"(km_a[(4) + 2]), "r"(km_a[(4) + 3]), "r"(km_b[2]), "r"(km_b[(2) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(km_s[0]), "+f"(km_s[1]), "+f"(km_s[2]), "+f"(km_s[3])
                                : "r"(km_a[8]), "r"(km_a[(8) + 1]), "r"(km_a[(8) + 2]), "r"(km_a[(8) + 3]), "r"(km_b[4]), "r"(km_b[(4) + 1]));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(km_t[0]), "+f"(km_t[1]), "+f"(km_t[2]), "+f"(km_t[3])
                                : "r"(km_a[12]), "r"(km_a[(12) + 1]), "r"(km_a[(12) + 2]), "r"(km_a[(12) + 3]), "r"(km_b[6]), "r"(km_b[(6) + 1]));
                        }
                        mbarrier_wait(ring_full_addr + (first_4 % 4) * 8, first_4 / 4 % 2);
                        mbarrier_wait(ring_full_addr + (last % 4) * 8, last / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp_0 < 4) {
                            unsigned int km_w[4];
                            #pragma unroll
                            for (int block = 0; block < 4; block++) {
                                #pragma unroll
                                for (int pair_15 = 0; pair_15 < 4; pair_15++) {
                                    int row_4 = row_base + lane / 8 % 2 * 8 + lane % 8;
                                    int unit = pair_15 * 2 + lane / 16;
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                        : "=r"(km_w[0]), "=r"(km_w[1]), "=r"(km_w[2]), "=r"(km_w[3])
                                        : "r"(ring_addr + (unsigned int)(first_4 % 4 * 36864) + (unsigned int)(block * 8192) + (unsigned int)(row_4 * 128) + (unsigned int)(unit * 16 ^ (row_4 & 7) << 4))
                                        : "memory");
                                    int row_0_1 = lane % 8;
                                    int col_4 = (block * 8 + pair_15 * 2) % 4 * 16 + lane / 8 % 2 * 8;
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                        : "=r"(km_b[0]), "=r"(km_b[1])
                                        : "r"(ring_addr - 16384 + 163840 + (unsigned int)((block * 8 + pair_15 * 2) / 4 * 2048) + (unsigned int)(row_0_1 * 128) + (unsigned int)(col_4 * 2 ^ (row_0_1 & 7) << 4))
                                        : "memory");
                                    uint32_t _bf16x2_from_e4m3x2_33;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_33) : "h"((uint16_t)km_w[0]));
                                    km_a[0] = _bf16x2_from_e4m3x2_33;
                                    uint32_t _bf16x2_from_e4m3x2_34;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_34) : "h"((uint16_t)km_w[1]));
                                    km_a[1] = _bf16x2_from_e4m3x2_34;
                                    uint32_t _bf16x2_from_e4m3x2_35;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_35) : "h"((uint16_t)(km_w[0] >> 16)));
                                    km_a[2] = _bf16x2_from_e4m3x2_35;
                                    uint32_t _bf16x2_from_e4m3x2_36;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_36) : "h"((uint16_t)(km_w[1] >> 16)));
                                    km_a[3] = _bf16x2_from_e4m3x2_36;
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                        : "+f"(km_s[0]), "+f"(km_s[1]), "+f"(km_s[2]), "+f"(km_s[3])
                                        : "r"(km_a[0]), "r"(km_a[1]), "r"(km_a[2]), "r"(km_a[3]), "r"(km_b[0]), "r"(km_b[1]));
                                    int row_1_1 = lane % 8;
                                    int col_2_1 = (block * 8 + pair_15 * 2 + 1) % 4 * 16 + lane / 8 % 2 * 8;
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                        : "=r"(km_b[2]), "=r"(km_b[3])
                                        : "r"(ring_addr - 16384 + 163840 + (unsigned int)((block * 8 + pair_15 * 2 + 1) / 4 * 2048) + (unsigned int)(row_1_1 * 128) + (unsigned int)(col_2_1 * 2 ^ (row_1_1 & 7) << 4))
                                        : "memory");
                                    uint32_t _bf16x2_from_e4m3x2_37;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_37) : "h"((uint16_t)km_w[2]));
                                    km_a[4] = _bf16x2_from_e4m3x2_37;
                                    uint32_t _bf16x2_from_e4m3x2_38;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_38) : "h"((uint16_t)km_w[3]));
                                    km_a[5] = _bf16x2_from_e4m3x2_38;
                                    uint32_t _bf16x2_from_e4m3x2_39;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_39) : "h"((uint16_t)(km_w[2] >> 16)));
                                    km_a[6] = _bf16x2_from_e4m3x2_39;
                                    uint32_t _bf16x2_from_e4m3x2_40;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_40) : "h"((uint16_t)(km_w[3] >> 16)));
                                    km_a[7] = _bf16x2_from_e4m3x2_40;
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                        : "+f"(km_t[0]), "+f"(km_t[1]), "+f"(km_t[2]), "+f"(km_t[3])
                                        : "r"(km_a[4]), "r"(km_a[(4) + 1]), "r"(km_a[(4) + 2]), "r"(km_a[(4) + 3]), "r"(km_b[2]), "r"(km_b[(2) + 1]));
                                }
                            }
                            #pragma unroll
                            for (int elem = 0; elem < 4; elem++) {
                                km_s[elem] = km_s[elem] + km_t[elem];
                            }
                        }
                        if (warp_0 < 4) {
                            if (split == split_count - 1) {
                                #pragma unroll
                                for (int elem_1 = 0; elem_1 < 4; elem_1++) {
                                    int key = row_base + group_5 + 8 * (elem_1 / 2);
                                    if (score_count <= split * 64 + key) {
                                        km_s[elem_1] = -3.4028234663852886e+38f;
                                    }
                                }
                            }
                            float _max_0 = max_noftz(km_s[0], km_s[2]);
                            float km_lo = _max_0;
                            float _max_1 = max_noftz(km_s[1], km_s[3]);
                            float km_hi = _max_1;
                            float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, km_lo, 4);
                            float _max_2 = max_noftz(km_lo, _shfl_xor_3);
                            km_lo = _max_2;
                            float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, km_hi, 4);
                            float _max_3 = max_noftz(km_hi, _shfl_xor_4);
                            km_hi = _max_3;
                            float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, km_lo, 8);
                            float _max_4 = max_noftz(km_lo, _shfl_xor_5);
                            km_lo = _max_4;
                            float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, km_hi, 8);
                            float _max_5 = max_noftz(km_hi, _shfl_xor_6);
                            km_hi = _max_5;
                            float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, km_lo, 16);
                            float _max_6 = max_noftz(km_lo, _shfl_xor_7);
                            km_lo = _max_6;
                            float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, km_hi, 16);
                            float _max_7 = max_noftz(km_hi, _shfl_xor_8);
                            km_hi = _max_7;
                            if (group_5 == 0) {
                                asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(smem_v30_addr + (unsigned int)((warp_0 * 8 + 2 * quad_1) * 4)), "f"(km_lo), "f"(km_hi) : "memory");
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp_0 < 4) {
                            float km_max[2];
                            km_max[0] = -3.4028234663852886e+38f;
                            km_max[1] = -3.4028234663852886e+38f;
                            #pragma unroll
                            for (int part = 0; part < 4; part++) {
                                float _smem_v30_reg_0[2];
                                {
                                    const float* _smem_ptr = reinterpret_cast<const float*>(smem_v30);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 2; _lr++)
                                        _smem_v30_reg_0[_lr] = _smem_ptr[(part * 8 + 2 * quad_1) + _lr];
                                }
                                float _max_8 = max_noftz(km_max[0], _smem_v30_reg_0[0]);
                                km_max[0] = _max_8;
                                float _max_9 = max_noftz(km_max[1], _smem_v30_reg_0[1]);
                                km_max[1] = _max_9;
                            }
                            float km_e[4];
                            #pragma unroll
                            for (int elem_2 = 0; elem_2 < 4; elem_2++) {
                                float _exp2_0 = approx_exp2_noftz((km_s[elem_2] - km_max[elem_2 % 2]) * 0.09016843885183334f);
                                km_e[elem_2] = _exp2_0;
                            }
                            float km_sum[4];
                            #pragma unroll
                            for (int elem_3 = 0; elem_3 < 4; elem_3++) {
                                km_sum[elem_3] = km_e[elem_3];
                            }
                            #pragma unroll
                            for (int elem_4 = 0; elem_4 < 4; elem_4++) {
                                float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, km_sum[elem_4], 4);
                                km_sum[elem_4] = km_sum[elem_4] + _shfl_xor_9;
                            }
                            #pragma unroll
                            for (int elem_5 = 0; elem_5 < 4; elem_5++) {
                                float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, km_sum[elem_5], 8);
                                km_sum[elem_5] = km_sum[elem_5] + _shfl_xor_10;
                            }
                            #pragma unroll
                            for (int elem_6 = 0; elem_6 < 4; elem_6++) {
                                float _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, km_sum[elem_6], 16);
                                km_sum[elem_6] = km_sum[elem_6] + _shfl_xor_11;
                            }
                            if (group_5 == 0) {
                                asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(pairs_addr + (unsigned int)((2 * warp_0 * 16 + 2 * quad_1) * 4)), "f"(km_sum[0]), "f"(km_sum[1]) : "memory");
                                asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(pairs_addr + (unsigned int)(((2 * warp_0 + 1) * 16 + 2 * quad_1) * 4)), "f"(km_sum[2]), "f"(km_sum[3]) : "memory");
                            }
                            unsigned int km_p[2];
                            int odd = group_5 % 2;
                            float km_send[2];
                            km_send[0] = km_e[0];
                            km_send[1] = km_e[2];
                            if (odd == 0) {
                                km_send[0] = km_e[1];
                                km_send[1] = km_e[3];
                            }
                            float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, km_send[0], 4);
                            float km_recv0 = _shfl_xor_12;
                            float _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, km_send[1], 4);
                            float km_recv1 = _shfl_xor_13;
                            float km_pair[4];
                            km_pair[0] = km_e[0];
                            km_pair[1] = km_recv0;
                            km_pair[2] = km_e[2];
                            km_pair[3] = km_recv1;
                            if (odd != 0) {
                                km_pair[0] = km_recv0;
                                km_pair[1] = km_e[1];
                                km_pair[2] = km_recv1;
                                km_pair[3] = km_e[3];
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 2; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(km_pair[_lp*2 + 0], km_pair[_lp*2+1 + 0]));
                                km_p[_lp] = *(uint32_t*)&_bf2;
                            }
                            int km_head = 2 * quad_1 + odd;
                            int km_key = row_base + group_5 - odd;
                            int within = km_key % 16;
                            int col_5 = km_key / 16 * 16 + within / 4 * 2 + within / 2 % 2 * 8;
                            smem_v21[(26624 + km_head * 128 + (col_5 * 2 ^ (km_head & 7) << 4)) / 4] = km_p[0];
                            int within_0 = (km_key + 8) % 16;
                            int col_1_2 = (km_key + 8) / 16 * 16 + within_0 / 4 * 2 + within_0 / 2 % 2 * 8;
                            smem_v21[(26624 + km_head * 128 + (col_1_2 * 2 ^ (km_head & 7) << 4)) / 4] = km_p[1];
                        }
                        if (warp_0 >= 4) {
                            int p_zero = tid - 128;
                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(27648 + p_zero * 8)), "r"(0), "r"(0) : "memory");
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float km_max_parts[8];
                        float km_sum_parts[16];
                        #pragma unroll
                        for (int half_3 = 0; half_3 < 2; half_3++) {
                            #pragma unroll
                            for (int part_1 = 0; part_1 < 4; part_1++) {
                                km_max_parts[half_3 * 4 + part_1] = -3.4028234663852886e+38f;
                                if (half_3 == 0) {
                                    km_max_parts[half_3 * 4 + part_1] = smem_v30[part_1 * 8 + group_5];
                                }
                            }
                            #pragma unroll
                            for (int octet = 0; octet < 8; octet++) {
                                km_sum_parts[half_3 * 8 + octet] = 0.0f;
                                if (half_3 == 0) {
                                    km_sum_parts[half_3 * 8 + octet] = pairs[octet * 16 + group_5];
                                }
                            }
                        }
                        float out_t[16];
                        unsigned int pt_a[4];
                        unsigned int pt_b[2];
                        unsigned int pt_w[2];
                        #pragma unroll
                        for (int key_frag = 0; key_frag < 4; key_frag++) {
                            int pt_row = lane % 8;
                            int pt_col = key_frag * 16 + lane / 8 % 2 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                : "=r"(pt_b[0]), "=r"(pt_b[1])
                                : "r"(ring_addr - 16384 + 190464 + (unsigned int)(pt_row * 128) + (unsigned int)(pt_col * 2 ^ (pt_row & 7) << 4))
                                : "memory");
                            #pragma unroll
                            for (int tile_1 = 0; tile_1 < 4; tile_1++) {
                                int row_5 = key_frag * 16 + lane % 16;
                                asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0, %1}, [%2];\n"
                                    : "=r"(pt_w[0]), "=r"(pt_w[1])
                                    : "r"(ring_addr + (unsigned int)(first_4 % 4 * 36864) + (unsigned int)(tile_1 * 8192) + (unsigned int)(row_5 * 128) + (unsigned int)(warp * 16 ^ (row_5 & 7) << 4))
                                    : "memory");
                                uint32_t _bf16x2_from_e4m3x2_41;
                                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_41) : "h"((uint16_t)pt_w[0]));
                                pt_a[0] = _bf16x2_from_e4m3x2_41;
                                uint32_t _bf16x2_from_e4m3x2_42;
                                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_42) : "h"((uint16_t)pt_w[1]));
                                pt_a[1] = _bf16x2_from_e4m3x2_42;
                                uint32_t _bf16x2_from_e4m3x2_43;
                                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_43) : "h"((uint16_t)(pt_w[0] >> 16)));
                                pt_a[2] = _bf16x2_from_e4m3x2_43;
                                uint32_t _bf16x2_from_e4m3x2_44;
                                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_44) : "h"((uint16_t)(pt_w[1] >> 16)));
                                pt_a[3] = _bf16x2_from_e4m3x2_44;
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                    : "=f"((out_t + tile_1 * 4)[0]), "=f"((out_t + tile_1 * 4)[1]), "=f"((out_t + tile_1 * 4)[2]), "=f"((out_t + tile_1 * 4)[3])
                                    : "r"(pt_a[0]), "r"(pt_a[1]), "r"(pt_a[2]), "r"(pt_a[3]), "r"(pt_b[0]), "r"(pt_b[1]), "f"(((key_frag == 0) ? 0.0f : (out_t + tile_1 * 4)[0])), "f"(((key_frag == 0) ? 0.0f : (out_t + tile_1 * 4)[1])), "f"(((key_frag == 0) ? 0.0f : (out_t + tile_1 * 4)[2])), "f"(((key_frag == 0) ? 0.0f : (out_t + tile_1 * 4)[3])));
                            }
                        }
                        float head_max[2];
                        float head_sum[2];
                        #pragma unroll
                        for (int half_4 = 0; half_4 < 2; half_4++) {
                            head_max[half_4] = -3.4028234663852886e+38f;
                            head_sum[half_4] = 0.0f;
                            #pragma unroll
                            for (int part_2 = 0; part_2 < 4; part_2++) {
                                float _max_10 = max_noftz(head_max[half_4], km_max_parts[half_4 * 4 + part_2]);
                                head_max[half_4] = _max_10;
                            }
                            #pragma unroll
                            for (int octet_1 = 0; octet_1 < 8; octet_1++) {
                                head_sum[half_4] = head_sum[half_4] + km_sum_parts[half_4 * 8 + octet_1];
                            }
                        }
                        float head_inverse[2];
                        float head_lse[2];
                        #pragma unroll
                        for (int half_5 = 0; half_5 < 2; half_5++) {
                            head_inverse[half_5] = 0.0f;
                            head_lse[half_5] = -GLM53_INF;
                            if (head_sum[half_5] > 0.0f) {
                                float _rcp_0 = __frcp_rn(head_sum[half_5]);
                                head_inverse[half_5] = _rcp_0;
                                float _log2_0;
                                asm volatile("lg2.approx.f32 %0, %1;" : "=f"(_log2_0) : "f"(head_sum[half_5]));
                                float _fma_22 = __fmaf_rn(head_max[half_5], 0.09016843885183334f, _log2_0);
                                head_lse[half_5] = _fma_22;
                            }
                        }
                        int partial_base = (query_0_1 * 32 + split) * 8 * 512;
                        float _shfl_0;
                        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_0) : "f"(head_inverse[0]), "r"(8 * quad));
                        float pt_inv0 = _shfl_0;
                        float _shfl_1;
                        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(_shfl_1) : "f"(head_inverse[0]), "r"(8 * quad + 4));
                        float pt_inv1 = _shfl_1;
                        #pragma unroll
                        for (int tile_2 = 0; tile_2 < 4; tile_2++) {
                            #pragma unroll
                            for (int row_6 = 0; row_6 < 2; row_6++) {
                                int pt_dim = (2 * tile_2 + row_6) * 64 + warp * 8 + head_lo;
                                pt_dim = tile_2 * 128 + warp * 16 + row_6 * 8 + head_lo;
                                PartialO[partial_base + 2 * quad * 512 + pt_dim] = out_t[tile_2 * 4 + 2 * row_6] * pt_inv0;
                                PartialO[partial_base + (2 * quad + 1) * 512 + pt_dim] = out_t[tile_2 * 4 + (2 * row_6 + 1)] * pt_inv1;
                            }
                        }
                        if (warp == 0 && quad == 0) {
                            #pragma unroll
                            for (int half_6 = 0; half_6 < 2; half_6++) {
                                int head_6 = head_lo + 8 * half_6;
                                if (head_6 < 8) {
                                    PartialLSE[(query_0_1 * 32 + split) * 12 + head_6] = head_lse[half_6];
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (296 + bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                    int index_sequence_1 = ((bid < 128 || bid >= 132) ? 12 * (int)(bid < 82) + 4 - 1 : ((bid < 82) ? 12 : 0));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_1 + 1) % 4) * 8);
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_1 + 2) % 4) * 8);
                }
                if (bid < 128) {
                    {
                        asm volatile("barrier.sync 11, 384;" ::: "memory");
                        int query_12 = bid / 32;
                        int context_1 = CurPos[0] + query_12 + 1;
                        int _min_25 = ((context_1) < (2048) ? (context_1) : (2048));
                        int split_count_1 = (_min_25 + 64 - 1) / 64;
                        int dims = tid % 128 * 4;
                        int split_base = tid / 128 * 16;
                        int _min_26 = ((split_base) < (split_count_1 - 1) ? (split_base) : (split_count_1 - 1));
                        int split_1 = _min_26;
                        float _vec_load_4[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_1) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_4[0 + 0] = _v4.x;
                            _vec_load_4[0 + 1] = _v4.y;
                            _vec_load_4[0 + 2] = _v4.z;
                            _vec_load_4[0 + 3] = _v4.w;
                        }
                        int _min_27 = ((split_base + 1) < (split_count_1 - 1) ? (split_base + 1) : (split_count_1 - 1));
                        int split_0 = _min_27;
                        float _vec_load_5[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_0) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_5[0 + 0] = _v4.x;
                            _vec_load_5[0 + 1] = _v4.y;
                            _vec_load_5[0 + 2] = _v4.z;
                            _vec_load_5[0 + 3] = _v4.w;
                        }
                        int _min_28 = ((split_base + 2) < (split_count_1 - 1) ? (split_base + 2) : (split_count_1 - 1));
                        int split_1_1 = _min_28;
                        float _vec_load_6[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_1_1) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_6[0 + 0] = _v4.x;
                            _vec_load_6[0 + 1] = _v4.y;
                            _vec_load_6[0 + 2] = _v4.z;
                            _vec_load_6[0 + 3] = _v4.w;
                        }
                        int _min_29 = ((split_base + 3) < (split_count_1 - 1) ? (split_base + 3) : (split_count_1 - 1));
                        int split_2 = _min_29;
                        float _vec_load_7[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_2) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_7[0 + 0] = _v4.x;
                            _vec_load_7[0 + 1] = _v4.y;
                            _vec_load_7[0 + 2] = _v4.z;
                            _vec_load_7[0 + 3] = _v4.w;
                        }
                        int _min_30 = ((split_base + 4) < (split_count_1 - 1) ? (split_base + 4) : (split_count_1 - 1));
                        int split_3 = _min_30;
                        float _vec_load_8[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_3) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_8[0 + 0] = _v4.x;
                            _vec_load_8[0 + 1] = _v4.y;
                            _vec_load_8[0 + 2] = _v4.z;
                            _vec_load_8[0 + 3] = _v4.w;
                        }
                        int _min_31 = ((split_base + 5) < (split_count_1 - 1) ? (split_base + 5) : (split_count_1 - 1));
                        int split_4 = _min_31;
                        float _vec_load_9[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_4) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_9[0 + 0] = _v4.x;
                            _vec_load_9[0 + 1] = _v4.y;
                            _vec_load_9[0 + 2] = _v4.z;
                            _vec_load_9[0 + 3] = _v4.w;
                        }
                        int _min_32 = ((split_base + 6) < (split_count_1 - 1) ? (split_base + 6) : (split_count_1 - 1));
                        int split_5 = _min_32;
                        float _vec_load_10[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_5) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_10[0 + 0] = _v4.x;
                            _vec_load_10[0 + 1] = _v4.y;
                            _vec_load_10[0 + 2] = _v4.z;
                            _vec_load_10[0 + 3] = _v4.w;
                        }
                        int _min_33 = ((split_base + 7) < (split_count_1 - 1) ? (split_base + 7) : (split_count_1 - 1));
                        int split_6 = _min_33;
                        float _vec_load_11[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_6) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_11[0 + 0] = _v4.x;
                            _vec_load_11[0 + 1] = _v4.y;
                            _vec_load_11[0 + 2] = _v4.z;
                            _vec_load_11[0 + 3] = _v4.w;
                        }
                        int _min_34 = ((split_base + 8) < (split_count_1 - 1) ? (split_base + 8) : (split_count_1 - 1));
                        int split_7 = _min_34;
                        float _vec_load_12[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_7) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_12[0 + 0] = _v4.x;
                            _vec_load_12[0 + 1] = _v4.y;
                            _vec_load_12[0 + 2] = _v4.z;
                            _vec_load_12[0 + 3] = _v4.w;
                        }
                        int _min_35 = ((split_base + 9) < (split_count_1 - 1) ? (split_base + 9) : (split_count_1 - 1));
                        int split_8 = _min_35;
                        float _vec_load_13[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_8) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_13[0 + 0] = _v4.x;
                            _vec_load_13[0 + 1] = _v4.y;
                            _vec_load_13[0 + 2] = _v4.z;
                            _vec_load_13[0 + 3] = _v4.w;
                        }
                        int _min_36 = ((split_base + 10) < (split_count_1 - 1) ? (split_base + 10) : (split_count_1 - 1));
                        int split_9 = _min_36;
                        float _vec_load_14[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_9) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_14[0 + 0] = _v4.x;
                            _vec_load_14[0 + 1] = _v4.y;
                            _vec_load_14[0 + 2] = _v4.z;
                            _vec_load_14[0 + 3] = _v4.w;
                        }
                        int _min_37 = ((split_base + 11) < (split_count_1 - 1) ? (split_base + 11) : (split_count_1 - 1));
                        int split_10 = _min_37;
                        float _vec_load_15[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_10) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_15[0 + 0] = _v4.x;
                            _vec_load_15[0 + 1] = _v4.y;
                            _vec_load_15[0 + 2] = _v4.z;
                            _vec_load_15[0 + 3] = _v4.w;
                        }
                        int _min_38 = ((split_base + 12) < (split_count_1 - 1) ? (split_base + 12) : (split_count_1 - 1));
                        int split_11 = _min_38;
                        float _vec_load_16[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_11) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_16[0 + 0] = _v4.x;
                            _vec_load_16[0 + 1] = _v4.y;
                            _vec_load_16[0 + 2] = _v4.z;
                            _vec_load_16[0 + 3] = _v4.w;
                        }
                        int _min_39 = ((split_base + 13) < (split_count_1 - 1) ? (split_base + 13) : (split_count_1 - 1));
                        int split_12 = _min_39;
                        float _vec_load_17[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_12) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_17[0 + 0] = _v4.x;
                            _vec_load_17[0 + 1] = _v4.y;
                            _vec_load_17[0 + 2] = _v4.z;
                            _vec_load_17[0 + 3] = _v4.w;
                        }
                        int _min_40 = ((split_base + 14) < (split_count_1 - 1) ? (split_base + 14) : (split_count_1 - 1));
                        int split_13 = _min_40;
                        float _vec_load_18[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_13) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_18[0 + 0] = _v4.x;
                            _vec_load_18[0 + 1] = _v4.y;
                            _vec_load_18[0 + 2] = _v4.z;
                            _vec_load_18[0 + 3] = _v4.w;
                        }
                        int _min_41 = ((split_base + 15) < (split_count_1 - 1) ? (split_base + 15) : (split_count_1 - 1));
                        int split_14 = _min_41;
                        float _vec_load_19[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_14) * 8 + bid % 32 / 4) * 512 + dims);
                            _vec_load_19[0 + 0] = _v4.x;
                            _vec_load_19[0 + 1] = _v4.y;
                            _vec_load_19[0 + 2] = _v4.z;
                            _vec_load_19[0 + 3] = _v4.w;
                        }
                        if (warp == 0) {
                            float lse = -3.4028234663852886e+38f;
                            if (split_count_1 > lane) {
                                lse = PartialLSE[(query_12 * 32 + lane) * 12 + bid % 32 / 4];
                            }
                            float maximum = lse;
                            #pragma unroll
                            for (int step_3 = 0; step_3 < 5; step_3++) {
                                float _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, maximum, 16 >> step_3);
                                float _max_22 = max_noftz(maximum, _shfl_xor_25);
                                maximum = _max_22;
                            }
                            float _exp2_2 = approx_exp2_noftz(lse - maximum);
                            float mass = _exp2_2;
                            float total_1 = mass;
                            #pragma unroll
                            for (int step_4 = 0; step_4 < 5; step_4++) {
                                float _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, total_1, 16 >> step_4);
                                total_1 = total_1 + _shfl_xor_26;
                            }
                            float _log2_2;
                            asm volatile("lg2.approx.f32 %0, %1;" : "=f"(_log2_2) : "f"(total_1));
                            float global_lse = maximum + _log2_2;
                            float weight_out = 0.0f;
                            if (split_count_1 > lane) {
                                float _exp2_3 = approx_exp2_noftz(lse - global_lse);
                                weight_out = _exp2_3;
                            }
                            merge_weights[lane] = weight_out;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float value_3[4];
                        #pragma unroll
                        for (int item_20 = 0; item_20 < 4; item_20++) {
                            value_3[item_20] = 0.0f;
                        }
                        float weight = merge_weights[split_base];
                        #pragma unroll
                        for (int item_21 = 0; item_21 < 4; item_21++) {
                            float _fma_24 = __fmaf_rn(_vec_load_4[item_21], weight, value_3[item_21]);
                            value_3[item_21] = _fma_24;
                        }
                        float weight_15 = merge_weights[split_base + 1];
                        #pragma unroll
                        for (int item_22 = 0; item_22 < 4; item_22++) {
                            float _fma_25 = __fmaf_rn(_vec_load_5[item_22], weight_15, value_3[item_22]);
                            value_3[item_22] = _fma_25;
                        }
                        float weight_16 = merge_weights[split_base + 2];
                        #pragma unroll
                        for (int item_23 = 0; item_23 < 4; item_23++) {
                            float _fma_26 = __fmaf_rn(_vec_load_6[item_23], weight_16, value_3[item_23]);
                            value_3[item_23] = _fma_26;
                        }
                        float weight_17 = merge_weights[split_base + 3];
                        #pragma unroll
                        for (int item_24 = 0; item_24 < 4; item_24++) {
                            float _fma_27 = __fmaf_rn(_vec_load_7[item_24], weight_17, value_3[item_24]);
                            value_3[item_24] = _fma_27;
                        }
                        float weight_18 = merge_weights[split_base + 4];
                        #pragma unroll
                        for (int item_25 = 0; item_25 < 4; item_25++) {
                            float _fma_28 = __fmaf_rn(_vec_load_8[item_25], weight_18, value_3[item_25]);
                            value_3[item_25] = _fma_28;
                        }
                        float weight_19 = merge_weights[split_base + 5];
                        #pragma unroll
                        for (int item_26 = 0; item_26 < 4; item_26++) {
                            float _fma_29 = __fmaf_rn(_vec_load_9[item_26], weight_19, value_3[item_26]);
                            value_3[item_26] = _fma_29;
                        }
                        float weight_20 = merge_weights[split_base + 6];
                        #pragma unroll
                        for (int item_27 = 0; item_27 < 4; item_27++) {
                            float _fma_30 = __fmaf_rn(_vec_load_10[item_27], weight_20, value_3[item_27]);
                            value_3[item_27] = _fma_30;
                        }
                        float weight_21 = merge_weights[split_base + 7];
                        #pragma unroll
                        for (int item_28 = 0; item_28 < 4; item_28++) {
                            float _fma_31 = __fmaf_rn(_vec_load_11[item_28], weight_21, value_3[item_28]);
                            value_3[item_28] = _fma_31;
                        }
                        float weight_22 = merge_weights[split_base + 8];
                        #pragma unroll
                        for (int item_29 = 0; item_29 < 4; item_29++) {
                            float _fma_32 = __fmaf_rn(_vec_load_12[item_29], weight_22, value_3[item_29]);
                            value_3[item_29] = _fma_32;
                        }
                        float weight_23 = merge_weights[split_base + 9];
                        #pragma unroll
                        for (int item_30 = 0; item_30 < 4; item_30++) {
                            float _fma_33 = __fmaf_rn(_vec_load_13[item_30], weight_23, value_3[item_30]);
                            value_3[item_30] = _fma_33;
                        }
                        float weight_24 = merge_weights[split_base + 10];
                        #pragma unroll
                        for (int item_31 = 0; item_31 < 4; item_31++) {
                            float _fma_34 = __fmaf_rn(_vec_load_14[item_31], weight_24, value_3[item_31]);
                            value_3[item_31] = _fma_34;
                        }
                        float weight_25 = merge_weights[split_base + 11];
                        #pragma unroll
                        for (int item_32 = 0; item_32 < 4; item_32++) {
                            float _fma_35 = __fmaf_rn(_vec_load_15[item_32], weight_25, value_3[item_32]);
                            value_3[item_32] = _fma_35;
                        }
                        float weight_26 = merge_weights[split_base + 12];
                        #pragma unroll
                        for (int item_33 = 0; item_33 < 4; item_33++) {
                            float _fma_36 = __fmaf_rn(_vec_load_16[item_33], weight_26, value_3[item_33]);
                            value_3[item_33] = _fma_36;
                        }
                        float weight_27 = merge_weights[split_base + 13];
                        #pragma unroll
                        for (int item_34 = 0; item_34 < 4; item_34++) {
                            float _fma_37 = __fmaf_rn(_vec_load_17[item_34], weight_27, value_3[item_34]);
                            value_3[item_34] = _fma_37;
                        }
                        float weight_28 = merge_weights[split_base + 14];
                        #pragma unroll
                        for (int item_35 = 0; item_35 < 4; item_35++) {
                            float _fma_38 = __fmaf_rn(_vec_load_18[item_35], weight_28, value_3[item_35]);
                            value_3[item_35] = _fma_38;
                        }
                        float weight_29 = merge_weights[split_base + 15];
                        #pragma unroll
                        for (int item_36 = 0; item_36 < 4; item_36++) {
                            float _fma_39 = __fmaf_rn(_vec_load_19[item_36], weight_29, value_3[item_36]);
                            value_3[item_36] = _fma_39;
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(merge_loaded_addr);
                        if (tid >= 128) {
                            #pragma unroll
                            for (int item_37 = 0; item_37 < 4; item_37++) {
                                scratch[(tid - 128) * 4 + item_37] = value_3[item_37];
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 128) {
                            #pragma unroll
                            for (int item_38 = 0; item_38 < 4; item_38++) {
                                value_3[item_38] = value_3[item_38] + scratch[tid * 4 + item_38];
                            }
                            int word_1 = (query_12 * 1040 + 2 * dims) / 4;
                            __nv_bfloat162 _bf16x2_6 = __float22bfloat162_rn(make_float2(value_3[0], value_3[1]));
                            act_norm_words[word_1] = __as_u32(_bf16x2_6);
                            __nv_bfloat162 _bf16x2_7 = __float22bfloat162_rn(make_float2(value_3[2], value_3[3]));
                            act_norm_words[word_1 + 1] = __as_u32(_bf16x2_7);
                        }
                    }
                }
            }
            if (bid < 128) {
                int head_7 = bid / 8;
                head_7 = bid % 32 / 4;
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float pair_accum[16];
                #pragma unroll
                for (int m_6 = 0; m_6 < 4; m_6++) {
                    #pragma unroll
                    for (int item_39 = 0; item_39 < 4; item_39++) {
                        pair_accum[m_6 * 4 + item_39] = 0.0f;
                    }
                }
                #pragma unroll
                for (int page_3 = 0; page_3 < 1; page_3++) {
                    mbarrier_wait(tail_full_addr + (page_3) * 8, 0);
                    if (page_3 == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region_3 = ((page_3 == 0) ? 0 : 65536 + (page_3 - 1 - 5 * ((page_3 - 1) / 5)) * 24576 + (page_3 - 1 - 5 * ((page_3 - 1) / 5)) / 3 * 24832);
                    int slot_words_3 = region_3 / 4;
                    unsigned int b_even_3[2];
                    unsigned int b_odd_3[2];
                    int k0_3 = page_3 * 512 + warp * 64;
                    unsigned int _ring_u32_reg_30[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_30[_lr] = _smem_ptr[(slot_words_3 + warp * 4 * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_31[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_31[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_32[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_32[_lr] = _smem_ptr[(slot_words_3 + (64 + warp * 4) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_33[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_33[_lr] = _smem_ptr[(slot_words_3 + (96 + warp * 4) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even_3[4];
                    unsigned int pair_odd_3[4];
                    int token_4 = lane % 4;
                    int column_4 = k0_3 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even_3[0]), "=r"(pair_even_3[1]), "=r"(pair_even_3[2]), "=r"(pair_even_3[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token_4 * 260 + column_4 / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_34[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_34[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_35[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_35[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_36[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_36[_lr] = _smem_ptr[(slot_words_3 + (64 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_37[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_37[_lr] = _smem_ptr[(slot_words_3 + (96 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_3 = lane % 4;
                        int column_1_3 = k0_3 + 32 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pair_odd_3[0]), "=r"(pair_odd_3[1]), "=r"(pair_odd_3[2]), "=r"(pair_odd_3[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_3 * 260 + column_1_3 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[0]), "+f"(pair_accum[1]), "+f"(pair_accum[2]), "+f"(pair_accum[3])
                        : "r"(_ring_u32_reg_30[0]), "r"(_ring_u32_reg_30[1]), "r"(_ring_u32_reg_30[2]), "r"(_ring_u32_reg_30[3]), "r"(pair_even_3[0]), "r"(pair_even_3[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[4]), "+f"(pair_accum[(4) + 1]), "+f"(pair_accum[(4) + 2]), "+f"(pair_accum[(4) + 3])
                        : "r"(_ring_u32_reg_31[0]), "r"(_ring_u32_reg_31[1]), "r"(_ring_u32_reg_31[2]), "r"(_ring_u32_reg_31[3]), "r"(pair_even_3[0]), "r"(pair_even_3[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[8]), "+f"(pair_accum[(8) + 1]), "+f"(pair_accum[(8) + 2]), "+f"(pair_accum[(8) + 3])
                        : "r"(_ring_u32_reg_32[0]), "r"(_ring_u32_reg_32[1]), "r"(_ring_u32_reg_32[2]), "r"(_ring_u32_reg_32[3]), "r"(pair_even_3[0]), "r"(pair_even_3[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[12]), "+f"(pair_accum[(12) + 1]), "+f"(pair_accum[(12) + 2]), "+f"(pair_accum[(12) + 3])
                        : "r"(_ring_u32_reg_33[0]), "r"(_ring_u32_reg_33[1]), "r"(_ring_u32_reg_33[2]), "r"(_ring_u32_reg_33[3]), "r"(pair_even_3[0]), "r"(pair_even_3[1]));
                    unsigned int _ring_u32_reg_38[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_38[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_39[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_39[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_40[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_40[_lr] = _smem_ptr[(slot_words_3 + (64 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_41[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_41[_lr] = _smem_ptr[(slot_words_3 + (96 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[0]), "+f"(pair_accum[1]), "+f"(pair_accum[2]), "+f"(pair_accum[3])
                        : "r"(_ring_u32_reg_34[0]), "r"(_ring_u32_reg_34[1]), "r"(_ring_u32_reg_34[2]), "r"(_ring_u32_reg_34[3]), "r"(pair_even_3[2]), "r"(pair_even_3[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[4]), "+f"(pair_accum[(4) + 1]), "+f"(pair_accum[(4) + 2]), "+f"(pair_accum[(4) + 3])
                        : "r"(_ring_u32_reg_35[0]), "r"(_ring_u32_reg_35[1]), "r"(_ring_u32_reg_35[2]), "r"(_ring_u32_reg_35[3]), "r"(pair_even_3[2]), "r"(pair_even_3[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[8]), "+f"(pair_accum[(8) + 1]), "+f"(pair_accum[(8) + 2]), "+f"(pair_accum[(8) + 3])
                        : "r"(_ring_u32_reg_36[0]), "r"(_ring_u32_reg_36[1]), "r"(_ring_u32_reg_36[2]), "r"(_ring_u32_reg_36[3]), "r"(pair_even_3[2]), "r"(pair_even_3[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[12]), "+f"(pair_accum[(12) + 1]), "+f"(pair_accum[(12) + 2]), "+f"(pair_accum[(12) + 3])
                        : "r"(_ring_u32_reg_37[0]), "r"(_ring_u32_reg_37[1]), "r"(_ring_u32_reg_37[2]), "r"(_ring_u32_reg_37[3]), "r"(pair_even_3[2]), "r"(pair_even_3[(2) + 1]));
                    unsigned int _ring_u32_reg_42[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_42[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_43[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_43[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_44[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_44[_lr] = _smem_ptr[(slot_words_3 + (64 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_45[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_45[_lr] = _smem_ptr[(slot_words_3 + (96 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[0]), "+f"(pair_accum[1]), "+f"(pair_accum[2]), "+f"(pair_accum[3])
                        : "r"(_ring_u32_reg_38[0]), "r"(_ring_u32_reg_38[1]), "r"(_ring_u32_reg_38[2]), "r"(_ring_u32_reg_38[3]), "r"(pair_odd_3[0]), "r"(pair_odd_3[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[4]), "+f"(pair_accum[(4) + 1]), "+f"(pair_accum[(4) + 2]), "+f"(pair_accum[(4) + 3])
                        : "r"(_ring_u32_reg_39[0]), "r"(_ring_u32_reg_39[1]), "r"(_ring_u32_reg_39[2]), "r"(_ring_u32_reg_39[3]), "r"(pair_odd_3[0]), "r"(pair_odd_3[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[8]), "+f"(pair_accum[(8) + 1]), "+f"(pair_accum[(8) + 2]), "+f"(pair_accum[(8) + 3])
                        : "r"(_ring_u32_reg_40[0]), "r"(_ring_u32_reg_40[1]), "r"(_ring_u32_reg_40[2]), "r"(_ring_u32_reg_40[3]), "r"(pair_odd_3[0]), "r"(pair_odd_3[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[12]), "+f"(pair_accum[(12) + 1]), "+f"(pair_accum[(12) + 2]), "+f"(pair_accum[(12) + 3])
                        : "r"(_ring_u32_reg_41[0]), "r"(_ring_u32_reg_41[1]), "r"(_ring_u32_reg_41[2]), "r"(_ring_u32_reg_41[3]), "r"(pair_odd_3[0]), "r"(pair_odd_3[1]));
                    unsigned int _ring_u32_reg_46[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_46[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_47[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_47[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_48[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_48[_lr] = _smem_ptr[(slot_words_3 + (64 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_49[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_49[_lr] = _smem_ptr[(slot_words_3 + (96 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[0]), "+f"(pair_accum[1]), "+f"(pair_accum[2]), "+f"(pair_accum[3])
                        : "r"(_ring_u32_reg_42[0]), "r"(_ring_u32_reg_42[1]), "r"(_ring_u32_reg_42[2]), "r"(_ring_u32_reg_42[3]), "r"(pair_odd_3[2]), "r"(pair_odd_3[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[4]), "+f"(pair_accum[(4) + 1]), "+f"(pair_accum[(4) + 2]), "+f"(pair_accum[(4) + 3])
                        : "r"(_ring_u32_reg_43[0]), "r"(_ring_u32_reg_43[1]), "r"(_ring_u32_reg_43[2]), "r"(_ring_u32_reg_43[3]), "r"(pair_odd_3[2]), "r"(pair_odd_3[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[8]), "+f"(pair_accum[(8) + 1]), "+f"(pair_accum[(8) + 2]), "+f"(pair_accum[(8) + 3])
                        : "r"(_ring_u32_reg_44[0]), "r"(_ring_u32_reg_44[1]), "r"(_ring_u32_reg_44[2]), "r"(_ring_u32_reg_44[3]), "r"(pair_odd_3[2]), "r"(pair_odd_3[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(pair_accum[12]), "+f"(pair_accum[(12) + 1]), "+f"(pair_accum[(12) + 2]), "+f"(pair_accum[(12) + 3])
                        : "r"(_ring_u32_reg_45[0]), "r"(_ring_u32_reg_45[1]), "r"(_ring_u32_reg_45[2]), "r"(_ring_u32_reg_45[3]), "r"(pair_odd_3[2]), "r"(pair_odd_3[(2) + 1]));
                }
                int token_group = lane / 4;
                if (lane % 4 == bid / 32 / 2) {
                    #pragma unroll
                    for (int m_7 = 0; m_7 < 4; m_7++) {
                        float token_low = pair_accum[m_7 * 4];
                        float token_high = pair_accum[m_7 * 4 + 2];
                        if (bid / 32 % 2 != 0) {
                            token_low = pair_accum[m_7 * 4 + 1];
                            token_high = pair_accum[m_7 * 4 + 3];
                        }
                        scratch[warp * 65 + m_7 * 16 + token_group] = token_low;
                        scratch[warp * 65 + m_7 * 16 + token_group + 8] = token_high;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 64) {
                    float token_value = scratch[tid];
                    #pragma unroll
                    for (int warp_6 = 1; warp_6 < 8; warp_6++) {
                        token_value = token_value + scratch[warp_6 * 65 + tid];
                    }
                    int word_2 = bid / 32 * 2048 + head_7 * 256 + bid % 4 * 64 + tid;
                    __nv_bfloat162 _bf16x2_13 = __float22bfloat162_rn(make_float2(token_value, 0.0f));
                    unsigned int low_8 = __as_u32(_bf16x2_13) & 65535;
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (51200 + word_2))), "r"(static_cast<unsigned int>(low_8 | tag_1 << 16)) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high_2 = tag_1 << 16;
                unsigned int o_pending[8];
                int o_token = lane / 8;
                int o_first = 51200 + o_token * 2048 + (lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
                uint32_t _sysv_ld_48[4];
                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_48[0]), "=r"(_sysv_ld_48[1]), "=r"(_sysv_ld_48[2]), "=r"(_sysv_ld_48[3]) : "l"(Handoff + o_first) : "memory");
                uint32_t _sysv_ld_49[4];
                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_49[0]), "=r"(_sysv_ld_49[1]), "=r"(_sysv_ld_49[2]), "=r"(_sysv_ld_49[3]) : "l"(Handoff + (o_first + 4)) : "memory");
                o_pending[0] = _sysv_ld_48[0];
                o_pending[4] = _sysv_ld_49[0];
                o_pending[1] = _sysv_ld_48[1];
                o_pending[5] = _sysv_ld_49[1];
                o_pending[2] = _sysv_ld_48[2];
                o_pending[6] = _sysv_ld_49[2];
                o_pending[3] = _sysv_ld_48[3];
                o_pending[7] = _sysv_ld_49[3];
                float accum_2[12];
                #pragma unroll
                for (int m_8 = 0; m_8 < 3; m_8++) {
                    #pragma unroll
                    for (int item_40 = 0; item_40 < 4; item_40++) {
                        accum_2[m_8 * 4 + item_40] = 0.0f;
                    }
                }
                for (int page_4 = 0; page_4 < 8; page_4++) {
                    mbarrier_wait(tail_full_addr + (1 + page_4) * 8, 0);
                    if (page_4 % 2 == 0) {
                        int o_pair = page_4 / 2;
                        #pragma unroll 1
                        for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                            unsigned int o_stale = 0;
                            o_stale = o_stale | o_pending[0] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[1] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[2] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[3] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[4] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[5] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[6] & 4294901760u ^ tag_high_2;
                            o_stale = o_stale | o_pending[7] & 4294901760u ^ tag_high_2;
                            int _vote_20 = __all_sync(0xFFFFFFFF, o_stale == 0);
                            if (_vote_20 != 0) {
                                break;
                            }
                            int o_first_0 = 51200 + o_token * 2048 + (o_pair * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
                            uint32_t _sysv_ld_50[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_50[0]), "=r"(_sysv_ld_50[1]), "=r"(_sysv_ld_50[2]), "=r"(_sysv_ld_50[3]) : "l"(Handoff + o_first_0) : "memory");
                            uint32_t _sysv_ld_51[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_51[0]), "=r"(_sysv_ld_51[1]), "=r"(_sysv_ld_51[2]), "=r"(_sysv_ld_51[3]) : "l"(Handoff + (o_first_0 + 4)) : "memory");
                            o_pending[0] = _sysv_ld_50[0];
                            o_pending[4] = _sysv_ld_51[0];
                            o_pending[1] = _sysv_ld_50[1];
                            o_pending[5] = _sysv_ld_51[1];
                            o_pending[2] = _sysv_ld_50[2];
                            o_pending[6] = _sysv_ld_51[2];
                            o_pending[3] = _sysv_ld_50[3];
                            o_pending[7] = _sysv_ld_51[3];
                        }
                        uint32_t _prmt_b32_129;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_129) : "r"(o_pending[0]), "r"(o_pending[1]));
                        uint32_t _prmt_b32_130;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_130) : "r"(o_pending[2]), "r"(o_pending[3]));
                        uint32_t _prmt_b32_131;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_131) : "r"(o_pending[4]), "r"(o_pending[5]));
                        uint32_t _prmt_b32_132;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_132) : "r"(o_pending[6]), "r"(o_pending[7]));
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(o_token * 4112 + 2 * (o_pair * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8))), "r"(_prmt_b32_129), "r"(_prmt_b32_130), "r"(_prmt_b32_131), "r"(_prmt_b32_132) : "memory");
                        __syncwarp();
                        if (page_4 == 0) {
                        }
                        if (o_pair + 1 < 4) {
                            int o_first_0_1 = 51200 + o_token * 2048 + ((o_pair + 1) * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
                            uint32_t _sysv_ld_52[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_52[0]), "=r"(_sysv_ld_52[1]), "=r"(_sysv_ld_52[2]), "=r"(_sysv_ld_52[3]) : "l"(Handoff + o_first_0_1) : "memory");
                            uint32_t _sysv_ld_53[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_53[0]), "=r"(_sysv_ld_53[1]), "=r"(_sysv_ld_53[2]), "=r"(_sysv_ld_53[3]) : "l"(Handoff + (o_first_0_1 + 4)) : "memory");
                            o_pending[0] = _sysv_ld_52[0];
                            o_pending[4] = _sysv_ld_53[0];
                            o_pending[1] = _sysv_ld_52[1];
                            o_pending[5] = _sysv_ld_53[1];
                            o_pending[2] = _sysv_ld_52[2];
                            o_pending[6] = _sysv_ld_53[2];
                            o_pending[3] = _sysv_ld_52[3];
                            o_pending[7] = _sysv_ld_53[3];
                        }
                    }
                    if (page_4 == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region_4 = 65536 + (page_4 - 5 * (page_4 / 5)) * 24576 + (page_4 - 5 * (page_4 / 5)) / 3 * 24832;
                    int slot_words_4 = region_4 / 4;
                    unsigned int b_even_4[2];
                    unsigned int b_odd_4[2];
                    int k0_4 = page_4 * 256 + warp * 32;
                    unsigned int _ring_u32_reg_50[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_50[_lr] = _smem_ptr[(slot_words_4 + warp * 2 * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_51[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_51[_lr] = _smem_ptr[(slot_words_4 + (16 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_52[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_52[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even_4[4];
                    unsigned int pair_odd_4[4];
                    int token_5 = lane % 4;
                    int column_5 = k0_4 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even_4[0]), "=r"(pair_even_4[1]), "=r"(pair_even_4[2]), "=r"(pair_even_4[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token_5 * 1028 + column_5 / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_53[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_53[_lr] = _smem_ptr[(slot_words_4 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_54[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_54[_lr] = _smem_ptr[(slot_words_4 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_55[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_55[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                        : "r"(_ring_u32_reg_50[0]), "r"(_ring_u32_reg_50[1]), "r"(_ring_u32_reg_50[2]), "r"(_ring_u32_reg_50[3]), "r"(pair_even_4[0]), "r"(pair_even_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                        : "r"(_ring_u32_reg_51[0]), "r"(_ring_u32_reg_51[1]), "r"(_ring_u32_reg_51[2]), "r"(_ring_u32_reg_51[3]), "r"(pair_even_4[0]), "r"(pair_even_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_2[8]), "+f"(accum_2[(8) + 1]), "+f"(accum_2[(8) + 2]), "+f"(accum_2[(8) + 3])
                        : "r"(_ring_u32_reg_52[0]), "r"(_ring_u32_reg_52[1]), "r"(_ring_u32_reg_52[2]), "r"(_ring_u32_reg_52[3]), "r"(pair_even_4[0]), "r"(pair_even_4[1]));
                    unsigned int _ring_u32_reg_56[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_56[_lr] = _smem_ptr[(slot_words_4 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_57[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_57[_lr] = _smem_ptr[(slot_words_4 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_58[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_58[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                        : "r"(_ring_u32_reg_53[0]), "r"(_ring_u32_reg_53[1]), "r"(_ring_u32_reg_53[2]), "r"(_ring_u32_reg_53[3]), "r"(pair_even_4[2]), "r"(pair_even_4[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                        : "r"(_ring_u32_reg_54[0]), "r"(_ring_u32_reg_54[1]), "r"(_ring_u32_reg_54[2]), "r"(_ring_u32_reg_54[3]), "r"(pair_even_4[2]), "r"(pair_even_4[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_2[8]), "+f"(accum_2[(8) + 1]), "+f"(accum_2[(8) + 2]), "+f"(accum_2[(8) + 3])
                        : "r"(_ring_u32_reg_55[0]), "r"(_ring_u32_reg_55[1]), "r"(_ring_u32_reg_55[2]), "r"(_ring_u32_reg_55[3]), "r"(pair_even_4[2]), "r"(pair_even_4[(2) + 1]));
                    if (page_4 < 3) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                mbarrier_arrive_expect_tx(tail_full_addr + (6 + page_4) * 8, 24576);
                                cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(65536 + (5 + page_4 - 5 * ((5 + page_4) / 5)) * 24576 + (5 + page_4 - 5 * ((5 + page_4) / 5)) / 3 * 24832), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)((bid * 8 + 5 + page_4) * 24576) * (unsigned long long)1)), 24576, tail_full_addr + (6 + page_4) * 8);
                            }
                        }
                    }
                }
                int group_6 = lane / 4;
                int lane_pair_2 = lane % 4;
                if (lane_pair_2 * 2 < 4) {
                    #pragma unroll
                    for (int m_9 = 0; m_9 < 3; m_9++) {
                        int row_7 = m_9 * 16 + group_6;
                        int base_5 = warp * 193 + lane_pair_2 * 2 * 48 + row_7;
                        scratch[base_5] = accum_2[m_9 * 4];
                        scratch[base_5 + 8] = accum_2[m_9 * 4 + 2];
                        if (lane_pair_2 * 2 + 1 < 4) {
                            scratch[base_5 + 48] = accum_2[m_9 * 4 + 1];
                            scratch[base_5 + 48 + 8] = accum_2[m_9 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 192) {
                    float value_4 = scratch[tid];
                    #pragma unroll
                    for (int warp_7 = 1; warp_7 < 8; warp_7++) {
                        value_4 = value_4 + scratch[warp_7 * 193 + tid];
                    }
                    __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(value_4);
                    local_o[tid / 48 * 48 + tid % 48] = _cvt_bf16_5;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high_0 = (128 | epoch + 1 & 127) << 24;
                int parity_2 = (int)((epoch + 1) % 2);
                if (tid < 224) {
                    int token_6 = tid / 56;
                    int packed_peer = tid / 8 % 7;
                    int chunk_8 = tid % 8;
                    token_6 = lane / 8;
                    packed_peer = warp;
                    chunk_8 = lane % 8;
                    int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                    int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                    unsigned int _local_o_words_reg_0[3];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 3; _lr++)
                            _local_o_words_reg_0[_lr] = _smem_ptr[(token_6 * 24 + chunk_8 * 3) + _lr];
                    }
                    unsigned int words[4];
                    words[0] = _local_o_words_reg_0[0] & 16777215 | tag_high_0;
                    words[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high_0;
                    words[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high_0;
                    words[3] = _local_o_words_reg_0[2] >> 8 | tag_high_0;
                    int first_7 = token_6 * 57344 + source_slot * 8192 + parity_2 * 4096 + bid * 32 + chunk_8 * 4;
                    unsigned long long base_6 = peer_base0;
                    if (destination == 1) {
                        base_6 = peer_base1;
                    }
                    if (destination == 2) {
                        base_6 = peer_base2;
                    }
                    if (destination == 3) {
                        base_6 = peer_base3;
                    }
                    if (destination == 4) {
                        base_6 = peer_base4;
                    }
                    if (destination == 5) {
                        base_6 = peer_base5;
                    }
                    if (destination == 6) {
                        base_6 = peer_base6;
                    }
                    if (destination == 7) {
                        base_6 = peer_base7;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_6 + (unsigned long long)(first_7 * 4))), "r"((words)[0]), "r"((words)[1]), "r"((words)[2]), "r"((words)[3]) : "memory");
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int query_13 = warp / 2;
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp % 2 == 0 && lane < 12 && query_13 < 4) {
                    float sums[4];
                    #pragma unroll
                    for (int word_3 = 0; word_3 < 4; word_3++) {
                        sums[word_3] = 0.0f;
                    }
                    int own_rank = (int)(0 == peer_rank);
                    int above_rank = (int)(peer_rank < 0);
                    int pair_word = own_rank * (query_13 * 24 + lane * 2) + (1 - own_rank) * (128 + query_13 * 7 * 24 + (-above_rank) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_0[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_0[_lr] = _smem_ptr[(pair_word) + _lr];
                    }
                    int own_rank_0 = (int)(1 == peer_rank);
                    int above_rank_1 = (int)(peer_rank < 1);
                    int pair_word_2 = own_rank_0 * (query_13 * 24 + lane * 2) + (1 - own_rank_0) * (128 + query_13 * 7 * 24 + (1 - above_rank_1) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_1[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_1[_lr] = _smem_ptr[(pair_word_2) + _lr];
                    }
                    int own_rank_3 = (int)(2 == peer_rank);
                    int above_rank_4 = (int)(peer_rank < 2);
                    int pair_word_5 = own_rank_3 * (query_13 * 24 + lane * 2) + (1 - own_rank_3) * (128 + query_13 * 7 * 24 + (2 - above_rank_4) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_2[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_2[_lr] = _smem_ptr[(pair_word_5) + _lr];
                    }
                    int own_rank_6 = (int)(3 == peer_rank);
                    int above_rank_7 = (int)(peer_rank < 3);
                    int pair_word_8 = own_rank_6 * (query_13 * 24 + lane * 2) + (1 - own_rank_6) * (128 + query_13 * 7 * 24 + (3 - above_rank_7) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_3[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_3[_lr] = _smem_ptr[(pair_word_8) + _lr];
                    }
                    int own_rank_9 = (int)(4 == peer_rank);
                    int above_rank_10 = (int)(peer_rank < 4);
                    int pair_word_11 = own_rank_9 * (query_13 * 24 + lane * 2) + (1 - own_rank_9) * (128 + query_13 * 7 * 24 + (4 - above_rank_10) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_4[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_4[_lr] = _smem_ptr[(pair_word_11) + _lr];
                    }
                    int own_rank_12 = (int)(5 == peer_rank);
                    int above_rank_13 = (int)(peer_rank < 5);
                    int pair_word_14 = own_rank_12 * (query_13 * 24 + lane * 2) + (1 - own_rank_12) * (128 + query_13 * 7 * 24 + (5 - above_rank_13) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_5[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_5[_lr] = _smem_ptr[(pair_word_14) + _lr];
                    }
                    int own_rank_15 = (int)(6 == peer_rank);
                    int above_rank_16 = (int)(peer_rank < 6);
                    int pair_word_17 = own_rank_15 * (query_13 * 24 + lane * 2) + (1 - own_rank_15) * (128 + query_13 * 7 * 24 + (6 - above_rank_16) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_6[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_6[_lr] = _smem_ptr[(pair_word_17) + _lr];
                    }
                    int own_rank_18 = (int)(7 == peer_rank);
                    int above_rank_19 = (int)(peer_rank < 7);
                    int pair_word_20 = own_rank_18 * (query_13 * 24 + lane * 2) + (1 - own_rank_18) * (128 + query_13 * 7 * 24 + (7 - above_rank_19) * 24 + lane * 2);
                    unsigned int _smem_v31_reg_7[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v31);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v31_reg_7[_lr] = _smem_ptr[(pair_word_20) + _lr];
                    }
                    float _smem_v31_reg_0_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_0_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_0_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_0[_pair]));
                    }
                    #pragma unroll
                    for (int word_4 = 0; word_4 < 4; word_4++) {
                        sums[word_4] = sums[word_4] + _smem_v31_reg_0_f32[word_4];
                    }
                    float _smem_v31_reg_1_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_1_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_1_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_1[_pair]));
                    }
                    #pragma unroll
                    for (int word_5 = 0; word_5 < 4; word_5++) {
                        sums[word_5] = sums[word_5] + _smem_v31_reg_1_f32[word_5];
                    }
                    float _smem_v31_reg_2_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_2_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_2_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_2[_pair]));
                    }
                    #pragma unroll
                    for (int word_6 = 0; word_6 < 4; word_6++) {
                        sums[word_6] = sums[word_6] + _smem_v31_reg_2_f32[word_6];
                    }
                    float _smem_v31_reg_3_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_3_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_3_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_3[_pair]));
                    }
                    #pragma unroll
                    for (int word_7 = 0; word_7 < 4; word_7++) {
                        sums[word_7] = sums[word_7] + _smem_v31_reg_3_f32[word_7];
                    }
                    float _smem_v31_reg_4_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_4_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_4_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_4[_pair]));
                    }
                    #pragma unroll
                    for (int word_8 = 0; word_8 < 4; word_8++) {
                        sums[word_8] = sums[word_8] + _smem_v31_reg_4_f32[word_8];
                    }
                    float _smem_v31_reg_5_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_5_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_5_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_5[_pair]));
                    }
                    #pragma unroll
                    for (int word_9 = 0; word_9 < 4; word_9++) {
                        sums[word_9] = sums[word_9] + _smem_v31_reg_5_f32[word_9];
                    }
                    float _smem_v31_reg_6_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_6_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_6_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_6[_pair]));
                    }
                    #pragma unroll
                    for (int word_10 = 0; word_10 < 4; word_10++) {
                        sums[word_10] = sums[word_10] + _smem_v31_reg_6_f32[word_10];
                    }
                    float _smem_v31_reg_7_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v31_reg_7_f32[_pair * 2])[0]), "=f"((&_smem_v31_reg_7_f32[_pair * 2])[1])
                            : "r"(_smem_v31_reg_7[_pair]));
                    }
                    #pragma unroll
                    for (int word_11 = 0; word_11 < 4; word_11++) {
                        sums[word_11] = sums[word_11] + _smem_v31_reg_7_f32[word_11];
                    }
                    unsigned int reduced_pair[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                        reduced_pair[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)((query_13 * 24 + lane * 2) * 4)), "r"(reduced_pair[0]), "r"(reduced_pair[1]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    #pragma unroll
                    for (int token_7 = 0; token_7 < 4; token_7++) {
                        Final[token_7 * 6144 + bid * 48 + tid] = (float)local_o[token_7 * 48 + tid] + (float)residual[token_7 * 48 + tid];
                    }
                }
            }
            if (bid >= 128 && bid < 132) {
                unsigned int refine_generation = epoch + 1;
                int refine_parity = (int)(epoch % 2);
                int refine_live = CurPos[0] + (bid - 128) + 1;
                if (refine_live > 2048) {
                    #pragma unroll 1
                    for (int refine_round = 0; refine_round < 2; refine_round++) {
                        int refine_dry = (int)(refine_round == 0);
                        if (warp == 0) {
                            unsigned long long header_word = 16779234;
                            for (int _poll_4 = 0; _poll_4 < 1 - refine_dry; _poll_4 += 0) {
                                header_word = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (552448 + (refine_parity * 4 + (bid - 128)) * 2))[0];
                                int _vote_21 = __all_sync(0xFFFFFFFF, (unsigned int)(header_word >> 32) == refine_generation);
                                if (_vote_21 != 0) {
                                    break;
                                }
                                unsigned long long gtimer_0_1;
                                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0_1) :: "memory");
                                unsigned long long backoff_start = gtimer_0_1;
                                for (int _backoff = 0; _backoff < 1; _backoff += 0) {
                                    unsigned long long gtimer_1_1;
                                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_1_1) :: "memory");
                                    unsigned long long backoff_now = gtimer_1_1;
                                    int _vote_22 = __all_sync(0xFFFFFFFF, backoff_now - backoff_start >= 256);
                                    if (_vote_22 != 0) {
                                        break;
                                    }
                                }
                            }
                            if (lane == 0) {
                                refine_in[0] = (unsigned int)header_word & 65535;
                                refine_in[1] = (unsigned int)header_word >> 16;
                                refine_in[2] = 0;
                                refine_in[3] = 0;
                            }
                        }
                        #pragma unroll
                        for (int part_3 = 0; part_3 < 4; part_3++) {
                            refine_hist[part_3 * 256 + tid] = 0;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        int refine_above = (int)refine_in[0];
                        int refine_count = (int)refine_in[1];
                        if (refine_count <= 16240) {
                            unsigned int stream_largest = 0;
                            unsigned int stream_inverted = 0;
                            for (int stream_base = 0; stream_base < refine_count; stream_base += 2048) {
                                unsigned int stream_pending = 0;
                                #pragma unroll
                                for (int item_41 = 0; item_41 < 8; item_41++) {
                                    if (refine_count > stream_base + item_41 * 256 + tid) {
                                        stream_pending = stream_pending | (unsigned int)(1 << item_41);
                                    }
                                }
                                for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                                    unsigned long long stream_ids[8];
                                    unsigned long long stream_keys[8];
                                    #pragma unroll
                                    for (int item_42 = 0; item_42 < 8; item_42++) {
                                        stream_ids[item_42] = 0;
                                        stream_keys[item_42] = 0;
                                        if ((stream_pending >> (unsigned int)item_42 & 1) != 0 && refine_dry == 0) {
                                            int stream_word = 32768 + ((refine_parity * 4 + (bid - 128)) * 16240 + stream_base + item_42 * 256 + tid) * 4;
                                            uint32_t _sysv_ld_54[4];
                                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_54[0]), "=r"(_sysv_ld_54[1]), "=r"(_sysv_ld_54[2]), "=r"(_sysv_ld_54[3]) : "l"(reinterpret_cast<unsigned int*>(SelectionMailbox + stream_word)) : "memory");
                                            stream_ids[item_42] = (unsigned long long)_sysv_ld_54[1] << 32 | (unsigned long long)_sysv_ld_54[0];
                                            stream_keys[item_42] = (unsigned long long)_sysv_ld_54[3] << 32 | (unsigned long long)_sysv_ld_54[2];
                                        }
                                    }
                                    #pragma unroll
                                    for (int item_43 = 0; item_43 < 8; item_43++) {
                                        if ((stream_pending >> (unsigned int)item_43 & 1) != 0) {
                                            int stream_ready = refine_dry | (int)((unsigned int)(stream_ids[item_43] >> 32) == refine_generation && (unsigned int)(stream_keys[item_43] >> 32) == refine_generation);
                                            if (stream_ready != 0) {
                                                int stream_slot = stream_base + item_43 * 256 + tid;
                                                unsigned int stream_key = (unsigned int)stream_keys[item_43];
                                                unsigned int stream_id = (unsigned int)stream_ids[item_43];
                                                if (refine_dry != 0) {
                                                    stream_key = 2147483648u | ((unsigned int)stream_slot & 63) << 10;
                                                    stream_id = (unsigned int)stream_slot;
                                                }
                                                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(refine_cache_addr + (unsigned int)(stream_slot * 8)), "r"(stream_id), "r"(stream_key) : "memory");
                                                atomicAdd(&refine_hist[(int)(stream_key >> 10 & 1023)], 1);
                                                unsigned int _max_25 = ((stream_largest) > (stream_key) ? (stream_largest) : (stream_key));
                                                stream_largest = _max_25;
                                                unsigned int _max_26 = ((stream_inverted) > (stream_key ^ 4294967295u) ? (stream_inverted) : (stream_key ^ 4294967295u));
                                                stream_inverted = _max_26;
                                                stream_pending = stream_pending & (unsigned int)(4294967295 ^ 1 << item_43);
                                            }
                                        }
                                    }
                                    int _vote_23 = __all_sync(0xFFFFFFFF, stream_pending == 0);
                                    if (_vote_23 != 0) {
                                        break;
                                    }
                                }
                            }
                            unsigned int _warp_redux_u32_0;
                            asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_0) : "r"(stream_largest));
                            stream_largest = _warp_redux_u32_0;
                            unsigned int _warp_redux_u32_1;
                            asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_1) : "r"(stream_inverted));
                            stream_inverted = _warp_redux_u32_1;
                            if (lane == 0) {
                                atomicMax(&refine_in[2], stream_largest);
                                atomicMax(&refine_in[3], stream_inverted);
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            unsigned int refine_largest = refine_in[2];
                            unsigned int refine_smallest = refine_in[3] ^ 4294967295u;
                            unsigned int threshold = refine_largest;
                            int remaining_need = 2048 - refine_above;
                            int ties = refine_count;
                            if (refine_largest != refine_smallest) {
                                int lean_bits = 20;
                                unsigned int lean_prefix = refine_largest >> 20;
                                #pragma unroll 1
                                for (int lean_pass = 0; lean_pass < 2; lean_pass++) {
                                    unsigned int pass_shift = (unsigned int)(lean_bits - 10);
                                    if (lean_pass != 0) {
                                        #pragma unroll
                                        for (int part_4 = 0; part_4 < 4; part_4++) {
                                            refine_hist[part_4 * 256 + tid] = 0;
                                        }
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        for (int index = tid; index < refine_count; index += 256) {
                                            unsigned int _refine_cache_reg_0[2];
                                            {
                                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                                #pragma unroll
                                                for (int _lr = 0; _lr < 2; _lr++)
                                                    _refine_cache_reg_0[_lr] = _smem_ptr[(index * 2) + _lr];
                                            }
                                            if (_refine_cache_reg_0[1] >> (unsigned int)lean_bits == lean_prefix) {
                                                atomicAdd(&refine_hist[(int)(_refine_cache_reg_0[1] >> pass_shift & 1023)], 1);
                                            }
                                        }
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    int digit_top = 1023 - tid * 4;
                                    int digit_counts[4];
                                    int digit_own = 0;
                                    #pragma unroll
                                    for (int item_44 = 0; item_44 < 4; item_44++) {
                                        digit_counts[item_44] = (int)refine_hist[digit_top - item_44];
                                        digit_own = digit_own + digit_counts[item_44];
                                    }
                                    int scan_inclusive = digit_own;
                                    int _shfl_up_0 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive, 1, 32);
                                    int scan_carried = _shfl_up_0;
                                    if (lane >= 1) {
                                        scan_inclusive = scan_inclusive + scan_carried;
                                    }
                                    int _shfl_up_1 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive, 2, 32);
                                    int scan_carried_0 = _shfl_up_1;
                                    if (lane >= 2) {
                                        scan_inclusive = scan_inclusive + scan_carried_0;
                                    }
                                    int _shfl_up_2 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive, 4, 32);
                                    int scan_carried_1 = _shfl_up_2;
                                    if (lane >= 4) {
                                        scan_inclusive = scan_inclusive + scan_carried_1;
                                    }
                                    int _shfl_up_3 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive, 8, 32);
                                    int scan_carried_2 = _shfl_up_3;
                                    if (lane >= 8) {
                                        scan_inclusive = scan_inclusive + scan_carried_2;
                                    }
                                    int _shfl_up_4 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive, 16, 32);
                                    int scan_carried_3 = _shfl_up_4;
                                    if (lane >= 16) {
                                        scan_inclusive = scan_inclusive + scan_carried_3;
                                    }
                                    if (lane == 31) {
                                        refine_warps[warp] = scan_inclusive;
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    int scan_before = 0;
                                    #pragma unroll
                                    for (int warp_8 = 0; warp_8 < 8; warp_8++) {
                                        int scan_count = refine_warps[warp_8];
                                        if (warp > warp_8) {
                                            scan_before = scan_before + scan_count;
                                        }
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    if (remaining_need > scan_before + scan_inclusive - digit_own && remaining_need <= scan_before + scan_inclusive - digit_own + digit_own) {
                                        int digit_running = scan_before + scan_inclusive - digit_own;
                                        int digit_found = 0;
                                        #pragma unroll
                                        for (int item_45 = 0; item_45 < 4; item_45++) {
                                            digit_running = digit_running + digit_counts[item_45];
                                            if (digit_found == 0 && digit_running >= remaining_need) {
                                                refine_control[0] = digit_top - item_45;
                                                refine_control[1] = digit_running - digit_counts[item_45];
                                                refine_control[2] = digit_counts[item_45];
                                                digit_found = 1;
                                            }
                                        }
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    int lean_digit = refine_control[0];
                                    int lean_above = refine_control[1];
                                    ties = refine_control[2];
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    lean_prefix = lean_prefix << 10 | (unsigned int)lean_digit;
                                    remaining_need = remaining_need - lean_above;
                                    lean_bits = lean_bits - 10;
                                }
                                threshold = lean_prefix;
                            }
                            unsigned int limit = 4294967295;
                            if (remaining_need < ties) {
                                int tie_blocks = (refine_live + 128 - 1) / 128;
                                if (refine_dry != 0) {
                                    tie_blocks = 2;
                                }
                                for (int block_1 = tid; block_1 < tie_blocks; block_1 += 256) {
                                    refine_ties[block_1] = 0;
                                }
                                if (tid < 4) {
                                    refine_tie_bits[tid] = 0;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                for (int index_1 = tid; index_1 < refine_count; index_1 += 256) {
                                    unsigned int _refine_cache_reg_1[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_1[_lr] = _smem_ptr[(index_1 * 2) + _lr];
                                    }
                                    if (_refine_cache_reg_1[1] == threshold) {
                                        atomicAdd(&refine_ties[_refine_cache_reg_1[0] / 128], 1);
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int tie_span = (tie_blocks + 256 - 1) / 256;
                                int _min_76 = ((tid * tie_span) < (tie_blocks) ? (tid * tie_span) : (tie_blocks));
                                int tie_begin = _min_76;
                                int _min_77 = ((tie_begin + tie_span) < (tie_blocks) ? (tie_begin + tie_span) : (tie_blocks));
                                int tie_end = _min_77;
                                int tie_own = 0;
                                for (int block_2 = tie_begin; block_2 < tie_end; block_2++) {
                                    tie_own = tie_own + (int)refine_ties[block_2];
                                }
                                int scan_inclusive_1 = tie_own;
                                int _shfl_up_5 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive_1, 1, 32);
                                int scan_carried_4 = _shfl_up_5;
                                if (lane >= 1) {
                                    scan_inclusive_1 = scan_inclusive_1 + scan_carried_4;
                                }
                                int _shfl_up_6 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive_1, 2, 32);
                                int scan_carried_0_1 = _shfl_up_6;
                                if (lane >= 2) {
                                    scan_inclusive_1 = scan_inclusive_1 + scan_carried_0_1;
                                }
                                int _shfl_up_7 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive_1, 4, 32);
                                int scan_carried_1_1 = _shfl_up_7;
                                if (lane >= 4) {
                                    scan_inclusive_1 = scan_inclusive_1 + scan_carried_1_1;
                                }
                                int _shfl_up_8 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive_1, 8, 32);
                                int scan_carried_2_1 = _shfl_up_8;
                                if (lane >= 8) {
                                    scan_inclusive_1 = scan_inclusive_1 + scan_carried_2_1;
                                }
                                int _shfl_up_9 = __shfl_up_sync(0xFFFFFFFF, scan_inclusive_1, 16, 32);
                                int scan_carried_3_1 = _shfl_up_9;
                                if (lane >= 16) {
                                    scan_inclusive_1 = scan_inclusive_1 + scan_carried_3_1;
                                }
                                if (lane == 31) {
                                    refine_warps[warp] = scan_inclusive_1;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int scan_before_1 = 0;
                                #pragma unroll
                                for (int warp_9 = 0; warp_9 < 8; warp_9++) {
                                    int scan_count_1 = refine_warps[warp_9];
                                    if (warp > warp_9) {
                                        scan_before_1 = scan_before_1 + scan_count_1;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (remaining_need > scan_before_1 + scan_inclusive_1 - tie_own && remaining_need <= scan_before_1 + scan_inclusive_1 - tie_own + tie_own) {
                                    int tie_running = scan_before_1 + scan_inclusive_1 - tie_own;
                                    int tie_found = 0;
                                    for (int block_3 = tie_begin; block_3 < tie_end; block_3++) {
                                        int tie_count = (int)refine_ties[block_3];
                                        if (tie_found == 0 && remaining_need <= tie_running + tie_count) {
                                            refine_control[0] = block_3;
                                            refine_control[1] = remaining_need - tie_running;
                                            tie_found = 1;
                                        }
                                        tie_running = tie_running + tie_count;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int tie_target = refine_control[0];
                                int tie_rank = refine_control[1];
                                for (int index_2 = tid; index_2 < refine_count; index_2 += 256) {
                                    unsigned int _refine_cache_reg_2[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_2[_lr] = _smem_ptr[(index_2 * 2) + _lr];
                                    }
                                    if (_refine_cache_reg_2[1] == threshold && (int)_refine_cache_reg_2[0] / 128 == tie_target) {
                                        int tie_bit = (int)_refine_cache_reg_2[0] % 128;
                                        atomicAdd(&refine_tie_bits[tie_bit / 32], (unsigned int)1 << (unsigned int)(tie_bit % 32));
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int tie_position = 0;
                                int tie_seen = 0;
                                #pragma unroll
                                for (int word_12 = 0; word_12 < 4; word_12++) {
                                    unsigned int tie_mask = refine_tie_bits[word_12];
                                    #pragma unroll 1
                                    for (int tie_bit_index = 0; tie_bit_index < 32; tie_bit_index++) {
                                        if ((tie_mask >> (unsigned int)tie_bit_index & 1) != 0) {
                                            tie_seen = tie_seen + 1;
                                            if (tie_seen == tie_rank) {
                                                tie_position = word_12 * 32 + tie_bit_index;
                                            }
                                        }
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                limit = (unsigned int)(tie_target * 128 + tie_position);
                            }
                            int emit_span = (refine_count + 256 - 1) / 256 * 32;
                            int _min_78 = ((warp * emit_span) < (refine_count) ? (warp * emit_span) : (refine_count));
                            int emit_begin = _min_78;
                            int _min_79 = ((emit_begin + emit_span) < (refine_count) ? (emit_begin + emit_span) : (refine_count));
                            int emit_end = _min_79;
                            unsigned int emit_below = ((unsigned int)1 << (unsigned int)lane) - 1;
                            int emit_chosen = 0;
                            unsigned int fused_ids[8];
                            unsigned int fused_ballots[8];
                            int fused_one = (int)(emit_span <= 256);
                            #pragma unroll
                            for (int item_46 = 0; item_46 < 8; item_46++) {
                                fused_ids[item_46] = 0;
                                fused_ballots[item_46] = 0;
                            }
                            #pragma unroll 1
                            for (int count_batch = emit_begin; count_batch < emit_end; count_batch += 256) {
                                unsigned int count_keys[8];
                                unsigned int count_ids[8];
                                #pragma unroll
                                for (int item_47 = 0; item_47 < 8; item_47++) {
                                    int _min_80 = ((count_batch + item_47 * 32 + lane) < (emit_end - 1) ? (count_batch + item_47 * 32 + lane) : (emit_end - 1));
                                    unsigned int _refine_cache_reg_3[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_3[_lr] = _smem_ptr[(_min_80 * 2) + _lr];
                                    }
                                    count_ids[item_47] = _refine_cache_reg_3[0];
                                    count_keys[item_47] = _refine_cache_reg_3[1];
                                }
                                #pragma unroll
                                for (int item_48 = 0; item_48 < 8; item_48++) {
                                    int count_take = (int)(emit_end > count_batch + item_48 * 32 + lane) & ((int)(threshold < count_keys[item_48]) | (int)(count_keys[item_48] == threshold && limit >= count_ids[item_48]));
                                    unsigned int _vote_24 = __ballot_sync(0xFFFFFFFF, count_take != 0);
                                    int _popc_0 = __popc(_vote_24);
                                    emit_chosen = emit_chosen + _popc_0;
                                    fused_ids[item_48] = count_ids[item_48];
                                    fused_ballots[item_48] = _vote_24;
                                }
                            }
                            if (lane == 0) {
                                refine_warps[warp] = emit_chosen;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int emit_slot = refine_above;
                            #pragma unroll
                            for (int warp_10 = 0; warp_10 < 8; warp_10++) {
                                int emit_count = refine_warps[warp_10];
                                if (warp > warp_10) {
                                    emit_slot = emit_slot + emit_count;
                                }
                            }
                            int emit_first = (refine_generation % 2 * 4 + (unsigned int)(bid - 128)) * 2048;
                            int emit_last = emit_end;
                            if (fused_one != 0) {
                                emit_last = emit_begin;
                                #pragma unroll
                                for (int item_49 = 0; item_49 < 8; item_49++) {
                                    unsigned int fused_take = fused_ballots[item_49] >> (unsigned int)lane & 1;
                                    if (fused_take != 0 && refine_dry == 0) {
                                        unsigned long long fused_record = (unsigned long long)refine_generation << 32 | (unsigned long long)fused_ids[item_49];
                                        int _popc_1 = __popc(fused_ballots[item_49] & emit_below);
                                        int fused_slot = emit_first + emit_slot + _popc_1;
                                        reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (fused_slot * 2))[0] = fused_record;
                                        unsigned long long base_7 = peer_base0;
                                        if (peer_rank - 3 == 1) {
                                            base_7 = peer_base1;
                                        }
                                        if (peer_rank - 3 == 2) {
                                            base_7 = peer_base2;
                                        }
                                        if (peer_rank - 3 == 3) {
                                            base_7 = peer_base3;
                                        }
                                        if (peer_rank - 3 == 4) {
                                            base_7 = peer_base4;
                                        }
                                        if (peer_rank - 3 == 5) {
                                            base_7 = peer_base5;
                                        }
                                        if (peer_rank - 3 == 6) {
                                            base_7 = peer_base6;
                                        }
                                        if (peer_rank - 3 == 7) {
                                            base_7 = peer_base7;
                                        }
                                        unsigned long long base_0_1 = peer_base0;
                                        if (peer_rank == 1) {
                                            base_0_1 = peer_base1;
                                        }
                                        if (peer_rank == 2) {
                                            base_0_1 = peer_base2;
                                        }
                                        if (peer_rank == 3) {
                                            base_0_1 = peer_base3;
                                        }
                                        if (peer_rank == 4) {
                                            base_0_1 = peer_base4;
                                        }
                                        if (peer_rank == 5) {
                                            base_0_1 = peer_base5;
                                        }
                                        if (peer_rank == 6) {
                                            base_0_1 = peer_base6;
                                        }
                                        if (peer_rank == 7) {
                                            base_0_1 = peer_base7;
                                        }
                                        long long served_words = (long long)(base_7 - base_0_1) / 4;
                                        reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (served_words + (long long)(fused_slot * 2)))[0] = fused_record;
                                    }
                                    int _popc_2 = __popc(fused_ballots[item_49]);
                                    emit_slot = emit_slot + _popc_2;
                                }
                            }
                            #pragma unroll 1
                            for (int emit_batch = emit_begin; emit_batch < emit_last; emit_batch += 256) {
                                unsigned int emit_keys[8];
                                unsigned int emit_ids[8];
                                #pragma unroll
                                for (int item_50 = 0; item_50 < 8; item_50++) {
                                    int _min_81 = ((emit_batch + item_50 * 32 + lane) < (emit_end - 1) ? (emit_batch + item_50 * 32 + lane) : (emit_end - 1));
                                    unsigned int _refine_cache_reg_4[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_4[_lr] = _smem_ptr[(_min_81 * 2) + _lr];
                                    }
                                    emit_ids[item_50] = _refine_cache_reg_4[0];
                                    emit_keys[item_50] = _refine_cache_reg_4[1];
                                }
                                #pragma unroll
                                for (int item_51 = 0; item_51 < 8; item_51++) {
                                    int emit_take = (int)(emit_end > emit_batch + item_51 * 32 + lane) & ((int)(threshold < emit_keys[item_51]) | (int)(emit_keys[item_51] == threshold && limit >= emit_ids[item_51]));
                                    unsigned int _vote_25 = __ballot_sync(0xFFFFFFFF, emit_take != 0);
                                    if (emit_take != 0 && refine_dry == 0) {
                                        unsigned long long emit_record = (unsigned long long)refine_generation << 32 | (unsigned long long)emit_ids[item_51];
                                        int _popc_3 = __popc(_vote_25 & emit_below);
                                        reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + ((emit_first + emit_slot + _popc_3) * 2))[0] = emit_record;
                                        int _popc_4 = __popc(_vote_25 & emit_below);
                                        unsigned long long base_8 = peer_base0;
                                        if (peer_rank - 3 == 1) {
                                            base_8 = peer_base1;
                                        }
                                        if (peer_rank - 3 == 2) {
                                            base_8 = peer_base2;
                                        }
                                        if (peer_rank - 3 == 3) {
                                            base_8 = peer_base3;
                                        }
                                        if (peer_rank - 3 == 4) {
                                            base_8 = peer_base4;
                                        }
                                        if (peer_rank - 3 == 5) {
                                            base_8 = peer_base5;
                                        }
                                        if (peer_rank - 3 == 6) {
                                            base_8 = peer_base6;
                                        }
                                        if (peer_rank - 3 == 7) {
                                            base_8 = peer_base7;
                                        }
                                        unsigned long long base_0_2 = peer_base0;
                                        if (peer_rank == 1) {
                                            base_0_2 = peer_base1;
                                        }
                                        if (peer_rank == 2) {
                                            base_0_2 = peer_base2;
                                        }
                                        if (peer_rank == 3) {
                                            base_0_2 = peer_base3;
                                        }
                                        if (peer_rank == 4) {
                                            base_0_2 = peer_base4;
                                        }
                                        if (peer_rank == 5) {
                                            base_0_2 = peer_base5;
                                        }
                                        if (peer_rank == 6) {
                                            base_0_2 = peer_base6;
                                        }
                                        if (peer_rank == 7) {
                                            base_0_2 = peer_base7;
                                        }
                                        long long served_words_1 = (long long)(base_8 - base_0_2) / 4;
                                        reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (served_words_1 + (long long)((emit_first + emit_slot + _popc_4) * 2)))[0] = emit_record;
                                    }
                                    int _popc_5 = __popc(_vote_25);
                                    emit_slot = emit_slot + _popc_5;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            unsigned long long l2_range_policy_0_1;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_0_1) : "l"(InputWeight), "r"(32243712), "r"(32243712));
            unsigned long long l2_range_policy_1;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_1) : "l"(AbsorbWeight), "r"(37748736), "r"(37748736));
            unsigned long long l2_range_policy_2;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_2) : "l"(KVbWeight), "r"(2097152), "r"(2097152));
            unsigned long long l2_range_policy_3;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_3) : "l"(OWeight), "r"(25165824), "r"(25165824));
            if (bid < 82) {
                for (int page_5 = 1; page_5 < 4; page_5++) {
                    int slot = page_5 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot) * 8, page_5 / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)((bid * 12 + page_5) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
            }
            if (warp == 9) {
                if (elect_sync()) {
                    unsigned int _atomic_old_0 = atomicAdd(FullEpoch, 1);
                    unsigned int ticket = _atomic_old_0;
                    epoch_slot[0] = ticket / 148;
                }
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            if (bid < 128) {
                if (tid < 280) {
                    int lane_1 = tid - 256;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_1 * 16)), "l"(Hidden + (lane_1 / 6 * 6144 + bid * 48 + lane_1 % 6 * 8)));
                }
                asm volatile("cp.async.commit_group;");
            }
            if (bid < 82) {
                for (int page_6 = 4; page_6 < 12; page_6++) {
                    int slot_1 = page_6 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_1) * 8, page_6 / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_1) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)((bid * 12 + page_6) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_1) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
            }
            if (bid < 128 || bid >= 132) {
                for (int page_7 = 0; page_7 < 4; page_7++) {
                    int slot_2 = (12 * (int)(bid < 82) + page_7) % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_2) * 8, (12 * (int)(bid < 82) + page_7) / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_2) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_2 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(AbsorbWeight) + ((unsigned long long)(((bid - 4 * (int)(bid >= 132)) * 4 + page_7) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_2) * 8), "l"(l2_range_policy_1) : "memory");
                        }
                    }
                }
                int served_1 = peer_rank - 3;
                if (bid >= 132 && bid < 148 && served_1 >= 0 && served_1 < 3) {
                    int pushed_page = (144 + (bid - 132) * 9) * 4;
                    for (int extra_1 = 0; extra_1 < 36; extra_1++) {
                        int slot_3 = (12 * (int)(bid < 82) + 4 + extra_1) % 4;
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_wait(ring_empty_addr + (slot_3) * 8, (12 * (int)(bid < 82) + 4 + extra_1) / 4 % 2 ^ 1);
                                mbarrier_arrive_expect_tx(ring_full_addr + (slot_3) * 8, 32768);
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_3 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(AbsorbWeight) + ((unsigned long long)((pushed_page + extra_1) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                       "r"(ring_full_addr + (slot_3) * 8), "l"(l2_range_policy_1) : "memory");
                            }
                        }
                    }
                }
            }
            {
                if (bid < 128) {
                    int query_14 = bid / 32;
                    int split_15 = bid % 32;
                    int index_sequence_2 = ((bid < 128 || bid >= 132) ? 12 * (int)(bid < 82) + 4 - 1 : ((bid < 82) ? 12 : 0));
                    int first_8 = index_sequence_2 + 1;
                    int last_1 = index_sequence_2 + 2;
                    int position_1 = CurPos[0];
                    int context_2 = position_1 + query_14 + 1;
                    int _min_0 = ((context_2) < (2048) ? (context_2) : (2048));
                    int score_count_1 = _min_0;
                    {
                        int local_key = tid - 256;
                        int index_3 = 4194304;
                        int fresh = 1;
                        int record_index = 0;
                        unsigned int generation = epoch_1 + 1;
                        if (tid < 320) {
                            if (score_count_1 > split_15 * 64 + local_key) {
                                index_3 = split_15 * 64 + local_key;
                                if (context_2 > 2048) {
                                    record_index = (generation % 2 * 4 + (unsigned int)query_14) * 2048 + (unsigned int)(split_15 * 64) + (unsigned int)local_key;
                                    unsigned long long word_13 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index_3 = (int)word_13;
                                    fresh = (int)((unsigned int)(word_13 >> 32) == generation);
                                }
                            }
                            int _vote_1 = __all_sync(0xFFFFFFFF, fresh != 0);
                            if (lane == 0) {
                                id_probe[warp - 8] = (int)(_vote_1 != 0);
                            }
                        }
                        asm volatile("barrier.sync 9, 128;" ::: "memory");
                        if (id_probe[0] == 0 || id_probe[1] == 0) {
                            int lane_0_3 = tid - 256;
                            int owned = (int)(lane_0_3 < 2);
                            int _min_1 = ((lane_0_3) < (1) ? (lane_0_3) : (1));
                            int index_1_1 = 80 + _min_1;
                            #pragma unroll 1
                            for (int poll = 0; poll < 1; poll += 0) {
                                int satisfied = 1;
                                if (owned != 0) {
                                    uint32_t _relaxed_ld_0;
                                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Flags + index_1_1) : "memory");
                                    unsigned int observed = _relaxed_ld_0;
                                    satisfied = (int)(observed >= epoch_1 + 1);
                                }
                                int _vote_2 = __all_sync(0xFFFFFFFF, satisfied != 0);
                                if (_vote_2 != 0) {
                                    break;
                                }
                            }
                            asm volatile("fence.acquire.gpu;" ::: "memory");
                            asm volatile("barrier.sync 9, 128;" ::: "memory");
                            int lane_2 = tid - 256;
                            int owned_3 = (int)(lane_2 < 4);
                            int _min_2 = ((lane_2) < (3) ? (lane_2) : (3));
                            int index_4 = 276 + _min_2;
                            #pragma unroll 1
                            for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                                int satisfied_1 = 1;
                                if (owned_3 != 0) {
                                    uint32_t _relaxed_ld_1;
                                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Flags + index_4) : "memory");
                                    unsigned int observed_1 = _relaxed_ld_1;
                                    satisfied_1 = (int)(observed_1 >= epoch_1 + 1);
                                }
                                int _vote_3 = __all_sync(0xFFFFFFFF, satisfied_1 != 0);
                                if (_vote_3 != 0) {
                                    break;
                                }
                            }
                            asm volatile("fence.acquire.gpu;" ::: "memory");
                            asm volatile("barrier.sync 9, 128;" ::: "memory");
                            int rows = position_1 + 4;
                            if (tid >= 320 && rows <= 16384) {
                                int slice_rows = (rows + 128 - 1) / 128;
                                int _min_3 = ((rows) < ((bid + 1) * slice_rows) ? (rows) : ((bid + 1) * slice_rows));
                                int end = _min_3;
                                for (int row_8 = bid * slice_rows + tid - 320; row_8 < end; row_8 += 64) {
                                    #pragma unroll
                                    for (int plane = 0; plane < 4; plane++) {
                                        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&KvCache))), "r"((int)(plane * 128)), "r"((int)(((row_8 < 4194304) ? BlockTable[row_8 >> 6] * 64 + row_8 % 64 : 2147483647))) : "memory");
                                    }
                                }
                            }
                        }
                        if (tid < 320) {
                            if (fresh == 0) {
                                for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                                    unsigned long long word_14 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index_3 = (int)word_14;
                                    if ((unsigned int)(word_14 >> 32) == generation) {
                                        break;
                                    }
                                }
                            }
                            indices[local_key] = ((index_3 < 4194304) ? BlockTable[index_3 >> 6] * 64 + index_3 % 64 : 2147483647);
                            int appended = (int)(index_3 >= position_1 && index_3 < position_1 + 4);
                            unsigned int quad_mask = 15 << (lane & 28);
                            int _vote_4 = __any_sync(quad_mask, appended != 0);
                            int group_hit = _vote_4;
                            if (lane % 4 == 0) {
                                group_flags[local_key / 4] = group_hit;
                            }
                            int _vote_5 = __any_sync(0xFFFFFFFF, appended != 0);
                            int warp_hit = _vote_5;
                            if (lane == 0) {
                                smem_v4[warp - 8] = (int)(warp_hit != 0);
                            }
                        }
                    }
                    int active_1 = (int)(score_count_1 > split_15 * 64);
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (first_8 % 4) * 8, first_8 / 4 % 2 ^ 1);
                            mbarrier_arrive(ring_full_addr + (first_8 % 4) * 8);
                            mbarrier_wait(ring_empty_addr + (last_1 % 4) * 8, last_1 / 4 % 2 ^ 1);
                            if (active_1 != 0) {
                                mbarrier_arrive_expect_tx(ring_full_addr + (last_1 % 4) * 8, 32768);
                            } else {
                                mbarrier_arrive(ring_full_addr + (last_1 % 4) * 8);
                            }
                        }
                    }
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    if (id_probe[0] == 0 || id_probe[1] == 0) {
                        if (bid < 82) {
                            mbarrier_wait(norm_free_addr, 0);
                        }
                        if (active_1 != 0) {
                            int lane_0_4 = tid - 256;
                            int pe_offset = lane_0_4 / 8 * 128 + (lane_0_4 % 8 ^ lane_0_4 / 8 % 8) * 16;
                            int pe_async_row0 = indices[lane_0_4 / 8];
                            int pe_async_row1 = indices[lane_0_4 / 8 + 16];
                            int pe_async_row2 = indices[lane_0_4 / 8 + 32];
                            int pe_async_row3 = indices[lane_0_4 / 8 + 48];
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row0 * 576 + 512 + (long long)(lane_0_4 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_4 / 8) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 2048 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row1 * 576 + 512 + (long long)(lane_0_4 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_4 / 8 + 16) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 4096 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row2 * 576 + 512 + (long long)(lane_0_4 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_4 / 8 + 32) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 6144 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row3 * 576 + 512 + (long long)(lane_0_4 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_4 / 8 + 48) ? 8 : 0), "l"(0x12F0000000000000ULL));
                        }
                        asm volatile("cp.async.commit_group;");
                    }
                    if (active_1 != 0) {
                        if (elect_sync()) {
                            #pragma unroll 1
                            for (int part_5 = 0; part_5 < 4; part_5++) {
                                int group_7 = warp - 8 + part_5 * 4;
                                if (group_flags[group_7] == 0) {
                                    int row0 = indices[group_7 * 4];
                                    int row1 = indices[group_7 * 4 + 1];
                                    int row2 = indices[group_7 * 4 + 2];
                                    int row3 = indices[group_7 * 4 + 3];
                                    #pragma unroll 1
                                    for (int plane_1 = 0; plane_1 < 4; plane_1++) {
                                        int dst_slot = (first_8 + plane_1 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot * 36864) + (unsigned int)(plane_1 % 4 * 8192) + (unsigned int)(group_7 * 512)), "l"((&KvCache)), "r"(plane_1 * 128), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(ring_full_addr + (last_1 % 4) * 8), "l"(0x12F0000000000000ULL) : "memory");
                                    }
                                }
                            }
                        }
                    }
                    int overlap = (int)(id_probe[0] != 0 && id_probe[1] != 0 && (smem_v4[0] | smem_v4[1]) != 0);
                    if (overlap != 0 && warp == 8) {
                        int lane_0_5 = lane;
                        int owned_1 = (int)(lane_0_5 < 6);
                        int _min_4 = ((lane_0_5) < (1) ? (lane_0_5) : (1));
                        int index_5 = 80 + _min_4;
                        if (lane_0_5 >= 2) {
                            int _min_5 = ((lane_0_5 - 2) < (3) ? (lane_0_5 - 2) : (3));
                            index_5 = 276 + _min_5;
                        }
                        #pragma unroll 1
                        for (int poll_3 = 0; poll_3 < 1; poll_3 += 0) {
                            int satisfied_2 = 1;
                            if (owned_1 != 0) {
                                uint32_t _relaxed_ld_2;
                                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Flags + index_5) : "memory");
                                unsigned int observed_2 = _relaxed_ld_2;
                                satisfied_2 = (int)(observed_2 >= epoch_1 + 1);
                            }
                            int _vote_6 = __all_sync(0xFFFFFFFF, satisfied_2 != 0);
                            if (_vote_6 != 0) {
                                break;
                            }
                        }
                        asm volatile("fence.acquire.gpu;" ::: "memory");
                    }
                }
                if (bid < 128) {
                    int query_15 = bid / 32;
                    int split_16 = bid % 32;
                    int index_sequence_3 = ((bid < 128 || bid >= 132) ? 12 * (int)(bid < 82) + 4 - 1 : ((bid < 82) ? 12 : 0));
                    int first_9 = index_sequence_3 + 1;
                    int last_2 = index_sequence_3 + 2;
                    int _min_6 = ((CurPos[0] + query_15 + 1) < (2048) ? (CurPos[0] + query_15 + 1) : (2048));
                    int score_count_2 = _min_6;
                    int active_2 = (int)(score_count_2 > split_16 * 64);
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    int pe_staged = 0;
                    {
                        pe_staged = (int)(id_probe[0] == 0 || id_probe[1] == 0);
                    }
                    if (pe_staged == 0) {
                        if (bid < 82) {
                            mbarrier_wait(norm_free_addr, 0);
                        }
                        if (active_2 != 0) {
                            int lane_0_6 = tid - 256;
                            int pe_offset_1 = lane_0_6 / 8 * 128 + (lane_0_6 % 8 ^ lane_0_6 / 8 % 8) * 16;
                            int pe_async_row0_1 = indices[lane_0_6 / 8];
                            int pe_async_row1_1 = indices[lane_0_6 / 8 + 16];
                            int pe_async_row2_1 = indices[lane_0_6 / 8 + 32];
                            int pe_async_row3_1 = indices[lane_0_6 / 8 + 48];
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row0_1 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 2048 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row1_1 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8 + 16) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 4096 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row2_1 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8 + 32) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 6144 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row3_1 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8 + 48) ? 8 : 0), "l"(0x12F0000000000000ULL));
                        }
                    }
                    asm volatile("cp.async.commit_group;");
                    if (active_2 != 0) {
                        if (elect_sync()) {
                            #pragma unroll 1
                            for (int part_6 = 0; part_6 < 4; part_6++) {
                                int group_8 = warp - 8 + part_6 * 4;
                                if (group_flags[group_8] == 1) {
                                    {
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                    }
                                    int row0_1 = indices[group_8 * 4];
                                    int row1_1 = indices[group_8 * 4 + 1];
                                    int row2_1 = indices[group_8 * 4 + 2];
                                    int row3_1 = indices[group_8 * 4 + 3];
                                    #pragma unroll 1
                                    for (int plane_2 = 0; plane_2 < 4; plane_2++) {
                                        int dst_slot_1 = (first_9 + plane_2 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot_1 * 36864) + (unsigned int)(plane_2 % 4 * 8192) + (unsigned int)(group_8 * 512)), "l"((&KvCache)), "r"(plane_2 * 128), "r"(row0_1), "r"(row1_1), "r"(row2_1), "r"(row3_1), "r"(ring_full_addr + (last_2 % 4) * 8), "l"(0x12F0000000000000ULL) : "memory");
                                    }
                                }
                            }
                        }
                    }
                    asm volatile("cp.async.wait_group 0;");
                    if (active_2 != 0) {
                        int lane_0_7 = tid - 256;
                        int pe_offset_2 = lane_0_7 / 8 * 128 + (lane_0_7 % 8 ^ lane_0_7 / 8 % 8) * 16;
                        __syncwarp();
                        unsigned long long pe_async_e4m3_0 = smem_v29[(pe_offset_2 + 8) / 8];
                        unsigned long long pe_async_e4m3_1 = smem_v29[(pe_offset_2 + 2048 + 8) / 8];
                        unsigned long long pe_async_e4m3_2 = smem_v29[(pe_offset_2 + 4096 + 8) / 8];
                        unsigned long long pe_async_e4m3_3 = smem_v29[(pe_offset_2 + 6144 + 8) / 8];
                        unsigned int pe_async_bf16_0[4];
                        uint32_t _bf16x2_from_e4m3x2_0;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_0) : "h"((uint16_t)pe_async_e4m3_0));
                        pe_async_bf16_0[0] = _bf16x2_from_e4m3x2_0;
                        uint32_t _bf16x2_from_e4m3x2_1;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_1) : "h"((uint16_t)(pe_async_e4m3_0 >> 16)));
                        pe_async_bf16_0[1] = _bf16x2_from_e4m3x2_1;
                        uint32_t _bf16x2_from_e4m3x2_2;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_2) : "h"((uint16_t)(pe_async_e4m3_0 >> 32)));
                        pe_async_bf16_0[2] = _bf16x2_from_e4m3x2_2;
                        uint32_t _bf16x2_from_e4m3x2_3;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_3) : "h"((uint16_t)(pe_async_e4m3_0 >> 48)));
                        pe_async_bf16_0[3] = _bf16x2_from_e4m3x2_3;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_2), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[(0) + 3])));
                        unsigned int pe_async_bf16_1[4];
                        uint32_t _bf16x2_from_e4m3x2_4;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_4) : "h"((uint16_t)pe_async_e4m3_1));
                        pe_async_bf16_1[0] = _bf16x2_from_e4m3x2_4;
                        uint32_t _bf16x2_from_e4m3x2_5;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_5) : "h"((uint16_t)(pe_async_e4m3_1 >> 16)));
                        pe_async_bf16_1[1] = _bf16x2_from_e4m3x2_5;
                        uint32_t _bf16x2_from_e4m3x2_6;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_6) : "h"((uint16_t)(pe_async_e4m3_1 >> 32)));
                        pe_async_bf16_1[2] = _bf16x2_from_e4m3x2_6;
                        uint32_t _bf16x2_from_e4m3x2_7;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_7) : "h"((uint16_t)(pe_async_e4m3_1 >> 48)));
                        pe_async_bf16_1[3] = _bf16x2_from_e4m3x2_7;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_2 + 2048), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[(0) + 3])));
                        unsigned int pe_async_bf16_2[4];
                        uint32_t _bf16x2_from_e4m3x2_8;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_8) : "h"((uint16_t)pe_async_e4m3_2));
                        pe_async_bf16_2[0] = _bf16x2_from_e4m3x2_8;
                        uint32_t _bf16x2_from_e4m3x2_9;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_9) : "h"((uint16_t)(pe_async_e4m3_2 >> 16)));
                        pe_async_bf16_2[1] = _bf16x2_from_e4m3x2_9;
                        uint32_t _bf16x2_from_e4m3x2_10;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_10) : "h"((uint16_t)(pe_async_e4m3_2 >> 32)));
                        pe_async_bf16_2[2] = _bf16x2_from_e4m3x2_10;
                        uint32_t _bf16x2_from_e4m3x2_11;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_11) : "h"((uint16_t)(pe_async_e4m3_2 >> 48)));
                        pe_async_bf16_2[3] = _bf16x2_from_e4m3x2_11;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_2 + 4096), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[(0) + 3])));
                        unsigned int pe_async_bf16_3[4];
                        uint32_t _bf16x2_from_e4m3x2_12;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_12) : "h"((uint16_t)pe_async_e4m3_3));
                        pe_async_bf16_3[0] = _bf16x2_from_e4m3x2_12;
                        uint32_t _bf16x2_from_e4m3x2_13;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_13) : "h"((uint16_t)(pe_async_e4m3_3 >> 16)));
                        pe_async_bf16_3[1] = _bf16x2_from_e4m3x2_13;
                        uint32_t _bf16x2_from_e4m3x2_14;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_14) : "h"((uint16_t)(pe_async_e4m3_3 >> 32)));
                        pe_async_bf16_3[2] = _bf16x2_from_e4m3x2_14;
                        uint32_t _bf16x2_from_e4m3x2_15;
                        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_15) : "h"((uint16_t)(pe_async_e4m3_3 >> 48)));
                        pe_async_bf16_3[3] = _bf16x2_from_e4m3x2_15;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_2 + 6144), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[(0) + 3])));
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    {
                    }
                }
            }
            if (bid < 128) {
                if (warp == 8) {
                    if (elect_sync()) {
                        if (bid < 128) {
                            int index_sequence_4 = ((bid < 128 || bid >= 132) ? 12 * (int)(bid < 82) + 4 - 1 : ((bid < 82) ? 12 : 0));
                            int first_10 = index_sequence_4 + 1;
                            int last_3 = index_sequence_4 + 2;
                            mbarrier_wait(ring_empty_addr + (first_10 % 4) * 8, first_10 / 4 % 2);
                            mbarrier_wait(ring_empty_addr + (last_3 % 4) * 8, last_3 / 4 % 2);
                            if (index_sequence_4 > 0) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 1) % 4) * 8, (index_sequence_4 - 1) / 4 % 2);
                            }
                            mbarrier_wait(ring_empty_addr + (index_sequence_4 % 4) * 8, index_sequence_4 / 4 % 2);
                        } else {
                            int prelude = ((bid < 128 || bid >= 132) ? 12 * (int)(bid < 82) + 4 - 1 : ((bid < 82) ? 12 : 0));
                            #pragma unroll
                            for (int slot_4 = 0; slot_4 < 4; slot_4++) {
                                if (prelude > slot_4) {
                                    int last_use = prelude - 1 - (prelude - 1 - slot_4) % 4;
                                    mbarrier_wait(ring_empty_addr + (slot_4) * 8, last_use / 4 % 2);
                                }
                            }
                        }
                        int pair_offset = bid % 32 * 65536;
                        mbarrier_arrive_expect_tx(tail_full_addr, 65536);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(KVbWeight) + ((unsigned long long)pair_offset * (unsigned long long)1))), "r"((uint32_t)(32768)),
                               "r"(tail_full_addr), "l"(l2_range_policy_2) : "memory");
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + 32768), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(KVbWeight) + ((unsigned long long)(pair_offset + 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                               "r"(tail_full_addr), "l"(l2_range_policy_2) : "memory");
                        for (int page_8 = 0; page_8 < 2; page_8++) {
                            int early_o_offset = (bid * 8 + page_8) * 24576;
                            mbarrier_arrive_expect_tx(tail_full_addr + (1 + page_8) * 8, 24576);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(65536 + (page_8 - 5 * (page_8 / 5)) * 24576 + (page_8 - 5 * (page_8 / 5)) / 3 * 24832)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)early_o_offset * (unsigned long long)1))), "r"((uint32_t)(24576)),
                                   "r"(tail_full_addr + (1 + page_8) * 8), "l"(l2_range_policy_3) : "memory");
                        }
                    }
                }
                if (bid < 128 && bid < 128) {
                    int lane_0_8 = tid - 256;
                    int owned_2 = (int)(lane_0_8 < 32);
                    int _min_18 = ((lane_0_8) < (31) ? (lane_0_8) : (31));
                    int index_6 = 296 + bid / 32 * 32 + _min_18;
                    #pragma unroll 1
                    for (int poll_4 = 0; poll_4 < 1; poll_4 += 0) {
                        int satisfied_3 = 1;
                        if (owned_2 != 0) {
                            uint32_t _relaxed_ld_10;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_10) : "l"(Flags + index_6) : "memory");
                            unsigned int observed_3 = _relaxed_ld_10;
                            satisfied_3 = (int)(observed_3 >= epoch_1 + 1);
                        }
                        int _vote_18 = __all_sync(0xFFFFFFFF, satisfied_3 != 0);
                        if (_vote_18 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
                if (warp == 8) {
                    if (elect_sync()) {
                        if (bid < 128) {
                            mbarrier_wait(merge_loaded_addr, 0);
                        }
                        for (int page_9 = 2; page_9 < 5; page_9++) {
                            int o_offset = (bid * 8 + page_9) * 24576;
                            mbarrier_arrive_expect_tx(tail_full_addr + (1 + page_9) * 8, 24576);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(65536 + (page_9 - 5 * (page_9 / 5)) * 24576 + (page_9 - 5 * (page_9 / 5)) / 3 * 24832)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)o_offset * (unsigned long long)1))), "r"((uint32_t)(24576)),
                                   "r"(tail_full_addr + (1 + page_9) * 8), "l"(l2_range_policy_3) : "memory");
                        }
                    }
                }
                int lane_0_9 = tid - 256;
                asm volatile("cp.async.wait_group 0;");
                int parity_3 = (int)((epoch_1 + 1) % 2);
                {
                    unsigned long long base_9 = peer_base0;
                    if (peer_rank == 1) {
                        base_9 = peer_base1;
                    }
                    if (peer_rank == 2) {
                        base_9 = peer_base2;
                    }
                    if (peer_rank == 3) {
                        base_9 = peer_base3;
                    }
                    if (peer_rank == 4) {
                        base_9 = peer_base4;
                    }
                    if (peer_rank == 5) {
                        base_9 = peer_base5;
                    }
                    if (peer_rank == 6) {
                        base_9 = peer_base6;
                    }
                    if (peer_rank == 7) {
                        base_9 = peer_base7;
                    }
                    int item_52 = lane_0_9;
                    int item_0 = lane_0_9 + 128;
                    if (item_0 >= 224) {
                        item_0 = lane_0_9;
                    }
                    unsigned int incoming[6];
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    {
                        #pragma unroll 1
                        for (int _poll_6 = 0; _poll_6 < 1; _poll_6 += 0) {
                            uint32_t _sysv_ld_2[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(base_9) + (item_52 / 56 * 57344 + item_52 / 8 % 7 * 8192 + parity_3 * 4096 + bid * 32 + item_52 % 8 * 4)) : "memory");
                            uint32_t _sysv_ld_3[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_3[0]), "=r"(_sysv_ld_3[1]), "=r"(_sysv_ld_3[2]), "=r"(_sysv_ld_3[3]) : "l"(reinterpret_cast<unsigned int*>(base_9) + (item_0 / 56 * 57344 + item_0 / 8 % 7 * 8192 + parity_3 * 4096 + bid * 32 + item_0 % 8 * 4)) : "memory");
                            unsigned int stale_2 = 0;
                            stale_2 = stale_2 | _sysv_ld_2[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_2[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_2[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_2[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_3[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_3[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_3[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_3[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            if (stale_2 == 0) {
                                incoming[0] = _sysv_ld_2[0] & 16777215 | _sysv_ld_2[1] << 24;
                                incoming[1] = _sysv_ld_2[1] >> 8 & 65535 | _sysv_ld_2[2] << 16;
                                incoming[2] = _sysv_ld_2[2] >> 16 & 255 | _sysv_ld_2[3] << 8;
                                incoming[3] = _sysv_ld_3[0] & 16777215 | _sysv_ld_3[1] << 24;
                                incoming[4] = _sysv_ld_3[1] >> 8 & 65535 | _sysv_ld_3[2] << 16;
                                incoming[5] = _sysv_ld_3[2] >> 16 & 255 | _sysv_ld_3[3] << 8;
                                break;
                            }
                        }
                    }
                    int item_1_1 = lane_0_9;
                    if (item_1_1 < 224) {
                        int word_15 = item_1_1 / 8 * 24 + item_1_1 % 8 * 3;
                        #pragma unroll
                        for (int pair_16 = 0; pair_16 < 3; pair_16++) {
                            received_words[word_15 + pair_16] = incoming[pair_16];
                        }
                    }
                    int item_2_1 = lane_0_9 + 128;
                    if (item_2_1 < 224) {
                        int word_16 = item_2_1 / 8 * 24 + item_2_1 % 8 * 3;
                        #pragma unroll
                        for (int pair_17 = 0; pair_17 < 3; pair_17++) {
                            received_words[word_16 + pair_17] = incoming[3 + pair_17];
                        }
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"

