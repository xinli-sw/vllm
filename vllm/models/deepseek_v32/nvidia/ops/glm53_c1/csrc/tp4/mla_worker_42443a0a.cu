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
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 1152
#define SMEM_RECEIVED_WORDS_STRIDE 1152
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
#define SMEM_RING_U32_STAGE_BYTES 205056
#define SMEM_RING_U32_STRIDE 205056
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
#define SMEM_SMEM_V30_OFF 12288
#define SMEM_SMEM_V30_STAGE_BYTES 1664
#define SMEM_SMEM_V30_STRIDE 1664
#define SMEM_TOTAL 222464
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
kernel_glm53_mla_worker(__nv_bfloat16* __restrict__ X, float* __restrict__ GammaX, uint8_t* __restrict__ InputWeight, float* __restrict__ GammaQ, uint8_t* __restrict__ QueryWeight, uint8_t* __restrict__ AbsorbWeight, float* __restrict__ GammaKV, float* __restrict__ Freq, int* __restrict__ CurPos, const __grid_constant__ CUtensorMap KvCache, uint16_t* __restrict__ KVCachePtr, __nv_bfloat16* __restrict__ PECache, unsigned int* __restrict__ SelectionMailbox, unsigned int* __restrict__ Handoff, float* __restrict__ PartialO, float* __restrict__ PartialLSE, uint8_t* __restrict__ KVbWeight, uint8_t* __restrict__ OWeight, __nv_bfloat16* __restrict__ Hidden, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, int* __restrict__ BlockTable)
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
    #define x_full_addr (mbar_base + 200)
    #define norm_free_addr (mbar_base + 208)
    #define merge_loaded_addr (mbar_base + 216)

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
    unsigned int* smem_v30 = reinterpret_cast<unsigned int*>(smem_raw + 12288);
    const int smem_v30_addr = smem + 12288;
    if (warp == 8 && bid < 128) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&KvCache))) : "memory"); }

    // Mbarrier init (6 pipeline groups, 0 ordered-sequence groups, 28 barriers)
    // Mbarriers at smem_raw[0..224)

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
            // tail_full: 17 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            mbarrier_init(smem + 184, 1);
            mbarrier_init(smem + 192, 1);
            // x_full: 1 barriers, init_count=1
            mbarrier_init(smem + 200, 1);
            // norm_free: 1 barriers, init_count=256
            mbarrier_init(smem + 208, 256);
            // merge_loaded: 1 barriers, init_count=256
            mbarrier_init(smem + 216, 256);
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
                    int target = peer_rank - 2;
                    if (target >= 0 && target < 2) {
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 64) {
                            int token_1 = tid / 16;
                            int word = (bid - 80) * 16 + tid % 16;
                            uint32_t _bf16x2_from_e4m3x2_32;
                            asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_32) : "h"(reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(PECache) + ((long long)BlockTable[CurPos[0] + token_1 >> 6] * 36864 + (long long)((CurPos[0] + token_1) % 64 * 576 + 512 + word * 2)))[0]));
                            unsigned int pe_word = _bf16x2_from_e4m3x2_32;
                            int parity = (int)((epoch_22 + 1) % 2);
                            int offset = 393344 + ((parity * 4 + token_1) * 288 + (256 + word)) * 8;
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
                            reinterpret_cast<volatile unsigned long long*>(base_1 + (unsigned long long)offset)[0] = (unsigned long long)(epoch_22 + 1) << 32 | (unsigned long long)pe_word;
                        }
                    }
                }
                epoch = epoch_22;
                if (bid >= 128) {
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                    mbarrier_arrive(norm_free_addr);
                }
                if (bid >= 80 && bid < 128) {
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
            if (bid < 128) {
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
                        uint32_t _sysv_ld_12[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_12[0]), "=r"(_sysv_ld_12[1]), "=r"(_sysv_ld_12[2]), "=r"(_sysv_ld_12[3]) : "l"(Handoff + first) : "memory");
                        uint32_t _sysv_ld_13[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_13[0]), "=r"(_sysv_ld_13[1]), "=r"(_sysv_ld_13[2]), "=r"(_sysv_ld_13[3]) : "l"(Handoff + (first + 4)) : "memory");
                        int chunk_0 = tid + 256;
                        if (chunk_0 >= 1024) {
                            chunk_0 = tid;
                        }
                        int first_1 = chunk_0 * 8;
                        uint32_t _sysv_ld_14[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_14[0]), "=r"(_sysv_ld_14[1]), "=r"(_sysv_ld_14[2]), "=r"(_sysv_ld_14[3]) : "l"(Handoff + first_1) : "memory");
                        uint32_t _sysv_ld_15[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_15[0]), "=r"(_sysv_ld_15[1]), "=r"(_sysv_ld_15[2]), "=r"(_sysv_ld_15[3]) : "l"(Handoff + (first_1 + 4)) : "memory");
                        int chunk_2 = tid + 512;
                        if (chunk_2 >= 1024) {
                            chunk_2 = tid;
                        }
                        int first_3 = chunk_2 * 8;
                        uint32_t _sysv_ld_16[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_16[0]), "=r"(_sysv_ld_16[1]), "=r"(_sysv_ld_16[2]), "=r"(_sysv_ld_16[3]) : "l"(Handoff + first_3) : "memory");
                        uint32_t _sysv_ld_17[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_17[0]), "=r"(_sysv_ld_17[1]), "=r"(_sysv_ld_17[2]), "=r"(_sysv_ld_17[3]) : "l"(Handoff + (first_3 + 4)) : "memory");
                        int chunk_4 = tid + 768;
                        if (chunk_4 >= 1024) {
                            chunk_4 = tid;
                        }
                        int first_5 = chunk_4 * 8;
                        uint32_t _sysv_ld_18[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_18[0]), "=r"(_sysv_ld_18[1]), "=r"(_sysv_ld_18[2]), "=r"(_sysv_ld_18[3]) : "l"(Handoff + first_5) : "memory");
                        uint32_t _sysv_ld_19[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_19[0]), "=r"(_sysv_ld_19[1]), "=r"(_sysv_ld_19[2]), "=r"(_sysv_ld_19[3]) : "l"(Handoff + (first_5 + 4)) : "memory");
                        unsigned int stale = 0;
                        stale = stale | _sysv_ld_12[0] & 4294901760u ^ tag_high | _sysv_ld_13[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_12[1] & 4294901760u ^ tag_high | _sysv_ld_13[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_12[2] & 4294901760u ^ tag_high | _sysv_ld_13[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_12[3] & 4294901760u ^ tag_high | _sysv_ld_13[3] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_14[0] & 4294901760u ^ tag_high | _sysv_ld_15[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_14[1] & 4294901760u ^ tag_high | _sysv_ld_15[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_14[2] & 4294901760u ^ tag_high | _sysv_ld_15[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_14[3] & 4294901760u ^ tag_high | _sysv_ld_15[3] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[0] & 4294901760u ^ tag_high | _sysv_ld_17[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[1] & 4294901760u ^ tag_high | _sysv_ld_17[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[2] & 4294901760u ^ tag_high | _sysv_ld_17[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_16[3] & 4294901760u ^ tag_high | _sysv_ld_17[3] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[0] & 4294901760u ^ tag_high | _sysv_ld_19[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[1] & 4294901760u ^ tag_high | _sysv_ld_19[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[2] & 4294901760u ^ tag_high | _sysv_ld_19[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_18[3] & 4294901760u ^ tag_high | _sysv_ld_19[3] & 4294901760u ^ tag_high;
                        if (stale == 0) {
                            int chunk_1 = tid;
                            if (chunk_1 < 1024) {
                                uint32_t _prmt_b32_16;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_16) : "r"(_sysv_ld_12[0]), "r"(_sysv_ld_12[1]));
                                uint32_t _prmt_b32_17;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_17) : "r"(_sysv_ld_12[2]), "r"(_sysv_ld_12[3]));
                                uint32_t _prmt_b32_18;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_18) : "r"(_sysv_ld_13[0]), "r"(_sysv_ld_13[1]));
                                uint32_t _prmt_b32_19;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_19) : "r"(_sysv_ld_13[2]), "r"(_sysv_ld_13[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_1 / 256 * 4112 + 2 * (chunk_1 % 256 * 8))), "r"(_prmt_b32_16), "r"(_prmt_b32_17), "r"(_prmt_b32_18), "r"(_prmt_b32_19) : "memory");
                            }
                            int chunk_3 = tid + 256;
                            if (chunk_3 < 1024) {
                                uint32_t _prmt_b32_20;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_20) : "r"(_sysv_ld_14[0]), "r"(_sysv_ld_14[1]));
                                uint32_t _prmt_b32_21;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_21) : "r"(_sysv_ld_14[2]), "r"(_sysv_ld_14[3]));
                                uint32_t _prmt_b32_22;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_22) : "r"(_sysv_ld_15[0]), "r"(_sysv_ld_15[1]));
                                uint32_t _prmt_b32_23;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_23) : "r"(_sysv_ld_15[2]), "r"(_sysv_ld_15[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_3 / 256 * 4112 + 2 * (chunk_3 % 256 * 8))), "r"(_prmt_b32_20), "r"(_prmt_b32_21), "r"(_prmt_b32_22), "r"(_prmt_b32_23) : "memory");
                            }
                            int chunk_5 = tid + 512;
                            if (chunk_5 < 1024) {
                                uint32_t _prmt_b32_24;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_24) : "r"(_sysv_ld_16[0]), "r"(_sysv_ld_16[1]));
                                uint32_t _prmt_b32_25;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_25) : "r"(_sysv_ld_16[2]), "r"(_sysv_ld_16[3]));
                                uint32_t _prmt_b32_26;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_26) : "r"(_sysv_ld_17[0]), "r"(_sysv_ld_17[1]));
                                uint32_t _prmt_b32_27;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_27) : "r"(_sysv_ld_17[2]), "r"(_sysv_ld_17[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_5 / 256 * 4112 + 2 * (chunk_5 % 256 * 8))), "r"(_prmt_b32_24), "r"(_prmt_b32_25), "r"(_prmt_b32_26), "r"(_prmt_b32_27) : "memory");
                            }
                            int chunk_6 = tid + 768;
                            if (chunk_6 < 1024) {
                                uint32_t _prmt_b32_28;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_28) : "r"(_sysv_ld_18[0]), "r"(_sysv_ld_18[1]));
                                uint32_t _prmt_b32_29;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_29) : "r"(_sysv_ld_18[2]), "r"(_sysv_ld_18[3]));
                                uint32_t _prmt_b32_30;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_30) : "r"(_sysv_ld_19[0]), "r"(_sysv_ld_19[1]));
                                uint32_t _prmt_b32_31;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_31) : "r"(_sysv_ld_19[2]), "r"(_sysv_ld_19[3]));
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
                    if (bid < 96) {
                        __nv_bfloat162 _bf16x2_2 = __float22bfloat162_rn(make_float2(value_1, 0.0f));
                        unsigned int low_2 = __as_u32(_bf16x2_2) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (10240 + tid / 32 * 3072 + bid * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_2 | tag_1 << 16)) : "memory");
                    } else {
                        int index = (bid - 96) * 32 + tid % 32;
                        __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(value_1);
                        float rounded_1 = (float)_cvt_bf16_1;
                        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, rounded_1, 1);
                        float partner_1 = _shfl_xor_1;
                        int angle_1 = tid / 32 * 64 + (index % 64 & -2);
                        float cosine_1 = Freq[angle_1];
                        float sine_1 = Freq[angle_1 + 1];
                        float _fma_16 = __fmaf_rn(rounded_1, cosine_1, -(partner_1 * sine_1));
                        float rotated_1 = _fma_16;
                        if (index % 2 == 1) {
                            float _fma_17 = __fmaf_rn(rounded_1, cosine_1, partner_1 * sine_1);
                            rotated_1 = _fma_17;
                        }
                        __nv_bfloat162 _bf16x2_3 = __float22bfloat162_rn(make_float2(rotated_1, 0.0f));
                        unsigned int low_3 = __as_u32(_bf16x2_3) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (22528 + tid / 32 * 1024 + index))), "r"(static_cast<unsigned int>(low_3 | tag_1 << 16)) : "memory");
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                int served = peer_rank - 2;
                if (bid >= 0 && bid < 96 && served >= 0 && served < 2) {
                    unsigned long long base_3 = peer_base0;
                    if (peer_rank - 2 == 1) {
                        base_3 = peer_base1;
                    }
                    if (peer_rank - 2 == 2) {
                        base_3 = peer_base2;
                    }
                    if (peer_rank - 2 == 3) {
                        base_3 = peer_base3;
                    }
                    unsigned long long operands = base_3 + (unsigned long long)411776;
                    int first_tile = bid * 3;
                    float accum_0[12];
                    for (int extra = 0; extra < 3; extra++) {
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
                            if (pushed_tile < 256) {
                                __nv_bfloat162 _bf16x2_4 = __float22bfloat162_rn(make_float2(value_2, 0.0f));
                                unsigned int low_4 = __as_u32(_bf16x2_4) & 65535;
                                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(operands + (unsigned long long)((tid / 32 * 8192 + pushed_tile * 32 + tid % 32) * 4)))), "r"(static_cast<unsigned int>(low_4 | tag_1 << 16)) : "memory");
                            } else {
                                __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(value_2);
                                float rounded_2 = (float)_cvt_bf16_2;
                                float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, rounded_2, 1);
                                float partner_2 = _shfl_xor_2;
                                int angle_2 = tid / 32 * 64 + (((pushed_tile - 256) * 32 + tid % 32) % 64 & -2);
                                float cosine_2 = Freq[angle_2];
                                float sine_2 = Freq[angle_2 + 1];
                                float _fma_18 = __fmaf_rn(rounded_2, cosine_2, -(partner_2 * sine_2));
                                float rotated_2 = _fma_18;
                                if (((pushed_tile - 256) * 32 + tid % 32) % 2 == 1) {
                                    float _fma_19 = __fmaf_rn(rounded_2, cosine_2, partner_2 * sine_2);
                                    rotated_2 = _fma_19;
                                }
                                __nv_bfloat162 _bf16x2_5 = __float22bfloat162_rn(make_float2(rotated_2, 0.0f));
                                unsigned int low_5 = __as_u32(_bf16x2_5) & 65535;
                                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(operands + (unsigned long long)((32768 + tid / 32 * 1024 + ((pushed_tile - 256) * 32 + tid % 32)) * 4)))), "r"(static_cast<unsigned int>(low_5 | tag_1 << 16)) : "memory");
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
                int target_1 = peer_rank - 2;
                if (target_1 >= 0 && target_1 < 2) {
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < ((1) ? 128 : 256)) {
                        int query_0 = bid - 128;
                        unsigned int kv_word = reinterpret_cast<unsigned int*>(KVCachePtr + ((long long)BlockTable[CurPos[0] + query_0 >> 6] * 18432 + (long long)((CurPos[0] + query_0) % 64 * 288 + tid * 2)))[0];
                        int parity_1 = (int)((epoch + 1) % 2);
                        int offset_1 = 393344 + ((parity_1 * 4 + query_0) * 288 + tid) * 8;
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
                int head = bid / 8;
                unsigned int tag_high_1 = tag_1 << 16;
                if (tid < 96) {
                    #pragma unroll 1
                    for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                        int chunk_7 = tid;
                        int first_2 = 10240 + chunk_7 / 24 * 3072 + head * 192 + chunk_7 % 24 * 8;
                        uint32_t _sysv_ld_20[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_20[0]), "=r"(_sysv_ld_20[1]), "=r"(_sysv_ld_20[2]), "=r"(_sysv_ld_20[3]) : "l"(Handoff + first_2) : "memory");
                        uint32_t _sysv_ld_21[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_21[0]), "=r"(_sysv_ld_21[1]), "=r"(_sysv_ld_21[2]), "=r"(_sysv_ld_21[3]) : "l"(Handoff + (first_2 + 4)) : "memory");
                        unsigned int stale_1 = 0;
                        stale_1 = stale_1 | _sysv_ld_20[0] & 4294901760u ^ tag_high_1 | _sysv_ld_21[0] & 4294901760u ^ tag_high_1;
                        stale_1 = stale_1 | _sysv_ld_20[1] & 4294901760u ^ tag_high_1 | _sysv_ld_21[1] & 4294901760u ^ tag_high_1;
                        stale_1 = stale_1 | _sysv_ld_20[2] & 4294901760u ^ tag_high_1 | _sysv_ld_21[2] & 4294901760u ^ tag_high_1;
                        stale_1 = stale_1 | _sysv_ld_20[3] & 4294901760u ^ tag_high_1 | _sysv_ld_21[3] & 4294901760u ^ tag_high_1;
                        if (stale_1 == 0) {
                            int chunk_0_1 = tid;
                            if (chunk_0_1 < 96) {
                                uint32_t _prmt_b32_33;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_33) : "r"(_sysv_ld_20[0]), "r"(_sysv_ld_20[1]));
                                uint32_t _prmt_b32_34;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_34) : "r"(_sysv_ld_20[2]), "r"(_sysv_ld_20[3]));
                                uint32_t _prmt_b32_35;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_35) : "r"(_sysv_ld_21[0]), "r"(_sysv_ld_21[1]));
                                uint32_t _prmt_b32_36;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_36) : "r"(_sysv_ld_21[2]), "r"(_sysv_ld_21[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_0_1 / 24 * 400 + 2 * (chunk_0_1 % 24 * 8))), "r"(_prmt_b32_33), "r"(_prmt_b32_34), "r"(_prmt_b32_35), "r"(_prmt_b32_36) : "memory");
                            }
                            break;
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                int served_1 = peer_rank - 2;
                int sequence_3 = 12 * (int)(bid < 82) + 4 + (int)(bid >= 0 && bid < 96 && served_1 >= 0 && served_1 < 2) * 12;
                int slot = sequence_3 % 4;
                mbarrier_wait(ring_full_addr + (slot) * 8, sequence_3 / 4 % 2);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                if (warp < 4) {
                    int group_2 = lane / 4;
                    int lane_pair_2 = lane % 4;
                    float total_1[4];
                    #pragma unroll
                    for (int item_20 = 0; item_20 < 4; item_20++) {
                        total_1[item_20] = 0.0f;
                    }
                    int slot_words_3 = slot * 9216;
                    unsigned int b_even_3[2];
                    unsigned int b_odd_3[2];
                    unsigned int _ring_u32_reg_30[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_30[_lr] = _smem_ptr[(slot_words_3 + warp * 12 * 128 + lane * 4) + _lr];
                    }
                    unsigned int absorb_even[4];
                    unsigned int absorb_odd[4];
                    int token_4 = lane % 4;
                    int column_4 = lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(absorb_even[0]), "=r"(absorb_even[1]), "=r"(absorb_even[2]), "=r"(absorb_even[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token_4 * 100 + column_4 / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_31[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_31[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 1) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_3 = lane % 4;
                        int column_1_3 = 32 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(absorb_odd[0]), "=r"(absorb_odd[1]), "=r"(absorb_odd[2]), "=r"(absorb_odd[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_3 * 100 + column_1_3 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_30[0]), "r"(_ring_u32_reg_30[1]), "r"(_ring_u32_reg_30[2]), "r"(_ring_u32_reg_30[3]), "r"(absorb_even[0]), "r"(absorb_even[1]));
                    unsigned int _ring_u32_reg_32[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_32[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_31[0]), "r"(_ring_u32_reg_31[1]), "r"(_ring_u32_reg_31[2]), "r"(_ring_u32_reg_31[3]), "r"(absorb_even[2]), "r"(absorb_even[(2) + 1]));
                    unsigned int _ring_u32_reg_33[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_33[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 3) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_4 = lane % 4;
                        int column_1_4 = 64 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(absorb_even[0]), "=r"(absorb_even[1]), "=r"(absorb_even[2]), "=r"(absorb_even[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_4 * 100 + column_1_4 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_32[0]), "r"(_ring_u32_reg_32[1]), "r"(_ring_u32_reg_32[2]), "r"(_ring_u32_reg_32[3]), "r"(absorb_odd[0]), "r"(absorb_odd[1]));
                    unsigned int _ring_u32_reg_34[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_34[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 4) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_33[0]), "r"(_ring_u32_reg_33[1]), "r"(_ring_u32_reg_33[2]), "r"(_ring_u32_reg_33[3]), "r"(absorb_odd[2]), "r"(absorb_odd[(2) + 1]));
                    unsigned int _ring_u32_reg_35[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_35[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 5) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_5 = lane % 4;
                        int column_1_5 = 96 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(absorb_odd[0]), "=r"(absorb_odd[1]), "=r"(absorb_odd[2]), "=r"(absorb_odd[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_5 * 100 + column_1_5 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_34[0]), "r"(_ring_u32_reg_34[1]), "r"(_ring_u32_reg_34[2]), "r"(_ring_u32_reg_34[3]), "r"(absorb_even[0]), "r"(absorb_even[1]));
                    unsigned int _ring_u32_reg_36[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_36[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 6) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_35[0]), "r"(_ring_u32_reg_35[1]), "r"(_ring_u32_reg_35[2]), "r"(_ring_u32_reg_35[3]), "r"(absorb_even[2]), "r"(absorb_even[(2) + 1]));
                    unsigned int _ring_u32_reg_37[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_37[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 7) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_6 = lane % 4;
                        int column_1_6 = 128 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(absorb_even[0]), "=r"(absorb_even[1]), "=r"(absorb_even[2]), "=r"(absorb_even[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_6 * 100 + column_1_6 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_36[0]), "r"(_ring_u32_reg_36[1]), "r"(_ring_u32_reg_36[2]), "r"(_ring_u32_reg_36[3]), "r"(absorb_odd[0]), "r"(absorb_odd[1]));
                    unsigned int _ring_u32_reg_38[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_38[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 8) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_37[0]), "r"(_ring_u32_reg_37[1]), "r"(_ring_u32_reg_37[2]), "r"(_ring_u32_reg_37[3]), "r"(absorb_odd[2]), "r"(absorb_odd[(2) + 1]));
                    unsigned int _ring_u32_reg_39[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_39[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 9) * 128 + lane * 4) + _lr];
                    }
                    {
                        int token_0_7 = lane % 4;
                        int column_1_7 = 160 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(absorb_odd[0]), "=r"(absorb_odd[1]), "=r"(absorb_odd[2]), "=r"(absorb_odd[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_0_7 * 100 + column_1_7 / 2) * 4))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_38[0]), "r"(_ring_u32_reg_38[1]), "r"(_ring_u32_reg_38[2]), "r"(_ring_u32_reg_38[3]), "r"(absorb_even[0]), "r"(absorb_even[1]));
                    unsigned int _ring_u32_reg_40[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_40[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 10) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_39[0]), "r"(_ring_u32_reg_39[1]), "r"(_ring_u32_reg_39[2]), "r"(_ring_u32_reg_39[3]), "r"(absorb_even[2]), "r"(absorb_even[(2) + 1]));
                    unsigned int _ring_u32_reg_41[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_41[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 11) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_40[0]), "r"(_ring_u32_reg_40[1]), "r"(_ring_u32_reg_40[2]), "r"(_ring_u32_reg_40[3]), "r"(absorb_odd[0]), "r"(absorb_odd[1]));
                    unsigned int _ring_u32_reg_42[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_42[_lr] = _smem_ptr[(slot_words_3 + (warp * 12 + 11) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_1[0]), "+f"(total_1[1]), "+f"(total_1[2]), "+f"(total_1[3])
                        : "r"(_ring_u32_reg_41[0]), "r"(_ring_u32_reg_41[1]), "r"(_ring_u32_reg_41[2]), "r"(_ring_u32_reg_41[3]), "r"(absorb_odd[2]), "r"(absorb_odd[(2) + 1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot) * 8);
                    if (lane_pair_2 * 2 < 4) {
                        int row_3 = 26624 + bid * 64 + warp * 16 + group_2;
                        int token_0_8 = lane_pair_2 * 2;
                        __nv_bfloat162 _bf16x2_6 = __float22bfloat162_rn(make_float2(total_1[0], 0.0f));
                        unsigned int low_8 = __as_u32(_bf16x2_6) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_3 + token_0_8 * 8192))), "r"(static_cast<unsigned int>(low_8 | tag_1 << 16)) : "memory");
                        __nv_bfloat162 _bf16x2_7 = __float22bfloat162_rn(make_float2(total_1[2], 0.0f));
                        unsigned int low_1_1 = __as_u32(_bf16x2_7) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_3 + token_0_8 * 8192 + 8))), "r"(static_cast<unsigned int>(low_1_1 | tag_1 << 16)) : "memory");
                        if (lane_pair_2 * 2 + 1 < 4) {
                            __nv_bfloat162 _bf16x2_8 = __float22bfloat162_rn(make_float2(total_1[1], 0.0f));
                            unsigned int low_0 = __as_u32(_bf16x2_8) & 65535;
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_3 + (token_0_8 + 1) * 8192))), "r"(static_cast<unsigned int>(low_0 | tag_1 << 16)) : "memory");
                            __nv_bfloat162 _bf16x2_9 = __float22bfloat162_rn(make_float2(total_1[3], 0.0f));
                            unsigned int low_2_1 = __as_u32(_bf16x2_9) & 65535;
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_3 + (token_0_8 + 1) * 8192 + 8))), "r"(static_cast<unsigned int>(low_2_1 | tag_1 << 16)) : "memory");
                        }
                    }
                }
                if (warp >= 4) {
                    mbarrier_arrive(ring_empty_addr + (slot) * 8);
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                mbarrier_arrive(norm_free_addr);
            }
            if (bid < 128) {
                {
                    int query_11 = bid / 32;
                    int _min_21 = ((CurPos[0] + query_11 + 1) < (2048) ? (CurPos[0] + query_11 + 1) : (2048));
                    if (_min_21 > bid % 32 * 64) {
                        unsigned int tag_high_2 = tag_1 << 16;
                        {
                            #pragma unroll 1
                            for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                                int chunk_8 = tid;
                                int first_4 = 26624 + query_11 * 8192 + chunk_8 * 8;
                                if (chunk_8 >= 1024) {
                                    first_4 = 22528 + query_11 * 1024 + (chunk_8 - 1024) * 8;
                                }
                                int first_0 = first_4;
                                uint32_t _sysv_ld_34[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_34[0]), "=r"(_sysv_ld_34[1]), "=r"(_sysv_ld_34[2]), "=r"(_sysv_ld_34[3]) : "l"(Handoff + first_0) : "memory");
                                uint32_t _sysv_ld_35[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_35[0]), "=r"(_sysv_ld_35[1]), "=r"(_sysv_ld_35[2]), "=r"(_sysv_ld_35[3]) : "l"(Handoff + (first_0 + 4)) : "memory");
                                int chunk_1_1 = tid + 256;
                                if (chunk_1_1 >= 1152) {
                                    chunk_1_1 = tid;
                                }
                                int first_2_1 = 26624 + query_11 * 8192 + chunk_1_1 * 8;
                                if (chunk_1_1 >= 1024) {
                                    first_2_1 = 22528 + query_11 * 1024 + (chunk_1_1 - 1024) * 8;
                                }
                                int first_3_1 = first_2_1;
                                uint32_t _sysv_ld_36[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_36[0]), "=r"(_sysv_ld_36[1]), "=r"(_sysv_ld_36[2]), "=r"(_sysv_ld_36[3]) : "l"(Handoff + first_3_1) : "memory");
                                uint32_t _sysv_ld_37[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_37[0]), "=r"(_sysv_ld_37[1]), "=r"(_sysv_ld_37[2]), "=r"(_sysv_ld_37[3]) : "l"(Handoff + (first_3_1 + 4)) : "memory");
                                int chunk_4_1 = tid + 512;
                                if (chunk_4_1 >= 1152) {
                                    chunk_4_1 = tid;
                                }
                                int first_5_1 = 26624 + query_11 * 8192 + chunk_4_1 * 8;
                                if (chunk_4_1 >= 1024) {
                                    first_5_1 = 22528 + query_11 * 1024 + (chunk_4_1 - 1024) * 8;
                                }
                                int first_6 = first_5_1;
                                uint32_t _sysv_ld_38[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_38[0]), "=r"(_sysv_ld_38[1]), "=r"(_sysv_ld_38[2]), "=r"(_sysv_ld_38[3]) : "l"(Handoff + first_6) : "memory");
                                uint32_t _sysv_ld_39[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_39[0]), "=r"(_sysv_ld_39[1]), "=r"(_sysv_ld_39[2]), "=r"(_sysv_ld_39[3]) : "l"(Handoff + (first_6 + 4)) : "memory");
                                int chunk_7_1 = tid + 768;
                                if (chunk_7_1 >= 1152) {
                                    chunk_7_1 = tid;
                                }
                                int first_8 = 26624 + query_11 * 8192 + chunk_7_1 * 8;
                                if (chunk_7_1 >= 1024) {
                                    first_8 = 22528 + query_11 * 1024 + (chunk_7_1 - 1024) * 8;
                                }
                                int first_9 = first_8;
                                uint32_t _sysv_ld_40[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_40[0]), "=r"(_sysv_ld_40[1]), "=r"(_sysv_ld_40[2]), "=r"(_sysv_ld_40[3]) : "l"(Handoff + first_9) : "memory");
                                uint32_t _sysv_ld_41[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_41[0]), "=r"(_sysv_ld_41[1]), "=r"(_sysv_ld_41[2]), "=r"(_sysv_ld_41[3]) : "l"(Handoff + (first_9 + 4)) : "memory");
                                int chunk_10 = tid + 1024;
                                if (chunk_10 >= 1152) {
                                    chunk_10 = tid;
                                }
                                int first_11 = 26624 + query_11 * 8192 + chunk_10 * 8;
                                if (chunk_10 >= 1024) {
                                    first_11 = 22528 + query_11 * 1024 + (chunk_10 - 1024) * 8;
                                }
                                int first_12 = first_11;
                                uint32_t _sysv_ld_42[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_42[0]), "=r"(_sysv_ld_42[1]), "=r"(_sysv_ld_42[2]), "=r"(_sysv_ld_42[3]) : "l"(Handoff + first_12) : "memory");
                                uint32_t _sysv_ld_43[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_43[0]), "=r"(_sysv_ld_43[1]), "=r"(_sysv_ld_43[2]), "=r"(_sysv_ld_43[3]) : "l"(Handoff + (first_12 + 4)) : "memory");
                                unsigned int stale_2 = 0;
                                stale_2 = stale_2 | _sysv_ld_34[0] & 4294901760u ^ tag_high_2 | _sysv_ld_35[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_34[1] & 4294901760u ^ tag_high_2 | _sysv_ld_35[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_34[2] & 4294901760u ^ tag_high_2 | _sysv_ld_35[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_34[3] & 4294901760u ^ tag_high_2 | _sysv_ld_35[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_36[0] & 4294901760u ^ tag_high_2 | _sysv_ld_37[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_36[1] & 4294901760u ^ tag_high_2 | _sysv_ld_37[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_36[2] & 4294901760u ^ tag_high_2 | _sysv_ld_37[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_36[3] & 4294901760u ^ tag_high_2 | _sysv_ld_37[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_38[0] & 4294901760u ^ tag_high_2 | _sysv_ld_39[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_38[1] & 4294901760u ^ tag_high_2 | _sysv_ld_39[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_38[2] & 4294901760u ^ tag_high_2 | _sysv_ld_39[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_38[3] & 4294901760u ^ tag_high_2 | _sysv_ld_39[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_40[0] & 4294901760u ^ tag_high_2 | _sysv_ld_41[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_40[1] & 4294901760u ^ tag_high_2 | _sysv_ld_41[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_40[2] & 4294901760u ^ tag_high_2 | _sysv_ld_41[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_40[3] & 4294901760u ^ tag_high_2 | _sysv_ld_41[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_42[0] & 4294901760u ^ tag_high_2 | _sysv_ld_43[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_42[1] & 4294901760u ^ tag_high_2 | _sysv_ld_43[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_42[2] & 4294901760u ^ tag_high_2 | _sysv_ld_43[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_42[3] & 4294901760u ^ tag_high_2 | _sysv_ld_43[3] & 4294901760u ^ tag_high_2;
                                if (stale_2 == 0) {
                                    int chunk_0_2 = tid;
                                    if (chunk_0_2 < 1152) {
                                        if (chunk_0_2 < 1024) {
                                            int head_1 = chunk_0_2 / 64;
                                            int group_3 = chunk_0_2 % 64 / 2 * 16;
                                            int half = chunk_0_2 % 2 * 8;
                                            uint32_t _prmt_b32_81;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_81) : "r"(_sysv_ld_34[0]), "r"(_sysv_ld_34[1]));
                                            uint32_t _prmt_b32_82;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_82) : "r"(_sysv_ld_35[0]), "r"(_sysv_ld_35[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_3 / 64 * 2048 + head_1 * 128 + (group_3 % 64 * 2 ^ head_1 % 8 * 16) + half)), "r"(_prmt_b32_81), "r"(_prmt_b32_82) : "memory");
                                            uint32_t _prmt_b32_83;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_83) : "r"(_sysv_ld_34[2]), "r"(_sysv_ld_34[3]));
                                            uint32_t _prmt_b32_84;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_84) : "r"(_sysv_ld_35[2]), "r"(_sysv_ld_35[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_3 + 8) / 64 * 2048 + head_1 * 128 + ((group_3 + 8) % 64 * 2 ^ head_1 % 8 * 16) + half)), "r"(_prmt_b32_83), "r"(_prmt_b32_84) : "memory");
                                        }
                                        if (chunk_0_2 >= 1024) {
                                            int head_2 = chunk_0_2 / 64;
                                            int col = chunk_0_2 % 64 * 8;
                                            int offset_2 = col / 64 * 2048 + head_2 * 128 + (col % 64 * 2 ^ head_2 % 8 * 16);
                                            if (chunk_0_2 >= 1024) {
                                                int lane_0 = chunk_0_2 - 1024;
                                                offset_2 = 16384 + lane_0 / 8 * 128 + (lane_0 % 8 ^ lane_0 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_85;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_85) : "r"(_sysv_ld_34[0]), "r"(_sysv_ld_34[1]));
                                            uint32_t _prmt_b32_86;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_86) : "r"(_sysv_ld_34[2]), "r"(_sysv_ld_34[3]));
                                            uint32_t _prmt_b32_87;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_87) : "r"(_sysv_ld_35[0]), "r"(_sysv_ld_35[1]));
                                            uint32_t _prmt_b32_88;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_88) : "r"(_sysv_ld_35[2]), "r"(_sysv_ld_35[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_2), "r"(_prmt_b32_85), "r"(_prmt_b32_86), "r"(_prmt_b32_87), "r"(_prmt_b32_88) : "memory");
                                        }
                                    }
                                    int chunk_2_1 = tid + 256;
                                    if (chunk_2_1 < 1152) {
                                        if (chunk_2_1 < 1024) {
                                            int head_3 = chunk_2_1 / 64;
                                            int group_4 = chunk_2_1 % 64 / 2 * 16;
                                            int half_1 = chunk_2_1 % 2 * 8;
                                            uint32_t _prmt_b32_89;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_89) : "r"(_sysv_ld_36[0]), "r"(_sysv_ld_36[1]));
                                            uint32_t _prmt_b32_90;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_90) : "r"(_sysv_ld_37[0]), "r"(_sysv_ld_37[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_4 / 64 * 2048 + head_3 * 128 + (group_4 % 64 * 2 ^ head_3 % 8 * 16) + half_1)), "r"(_prmt_b32_89), "r"(_prmt_b32_90) : "memory");
                                            uint32_t _prmt_b32_91;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_91) : "r"(_sysv_ld_36[2]), "r"(_sysv_ld_36[3]));
                                            uint32_t _prmt_b32_92;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_92) : "r"(_sysv_ld_37[2]), "r"(_sysv_ld_37[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_4 + 8) / 64 * 2048 + head_3 * 128 + ((group_4 + 8) % 64 * 2 ^ head_3 % 8 * 16) + half_1)), "r"(_prmt_b32_91), "r"(_prmt_b32_92) : "memory");
                                        }
                                        if (chunk_2_1 >= 1024) {
                                            int head_4 = chunk_2_1 / 64;
                                            int col_1 = chunk_2_1 % 64 * 8;
                                            int offset_3 = col_1 / 64 * 2048 + head_4 * 128 + (col_1 % 64 * 2 ^ head_4 % 8 * 16);
                                            if (chunk_2_1 >= 1024) {
                                                int lane_0_1 = chunk_2_1 - 1024;
                                                offset_3 = 16384 + lane_0_1 / 8 * 128 + (lane_0_1 % 8 ^ lane_0_1 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_93;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_93) : "r"(_sysv_ld_36[0]), "r"(_sysv_ld_36[1]));
                                            uint32_t _prmt_b32_94;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_94) : "r"(_sysv_ld_36[2]), "r"(_sysv_ld_36[3]));
                                            uint32_t _prmt_b32_95;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_95) : "r"(_sysv_ld_37[0]), "r"(_sysv_ld_37[1]));
                                            uint32_t _prmt_b32_96;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_96) : "r"(_sysv_ld_37[2]), "r"(_sysv_ld_37[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_3), "r"(_prmt_b32_93), "r"(_prmt_b32_94), "r"(_prmt_b32_95), "r"(_prmt_b32_96) : "memory");
                                        }
                                    }
                                    int chunk_3_1 = tid + 512;
                                    if (chunk_3_1 < 1152) {
                                        if (chunk_3_1 < 1024) {
                                            int head_5 = chunk_3_1 / 64;
                                            int group_5 = chunk_3_1 % 64 / 2 * 16;
                                            int half_2 = chunk_3_1 % 2 * 8;
                                            uint32_t _prmt_b32_97;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_97) : "r"(_sysv_ld_38[0]), "r"(_sysv_ld_38[1]));
                                            uint32_t _prmt_b32_98;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_98) : "r"(_sysv_ld_39[0]), "r"(_sysv_ld_39[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_5 / 64 * 2048 + head_5 * 128 + (group_5 % 64 * 2 ^ head_5 % 8 * 16) + half_2)), "r"(_prmt_b32_97), "r"(_prmt_b32_98) : "memory");
                                            uint32_t _prmt_b32_99;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_99) : "r"(_sysv_ld_38[2]), "r"(_sysv_ld_38[3]));
                                            uint32_t _prmt_b32_100;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_100) : "r"(_sysv_ld_39[2]), "r"(_sysv_ld_39[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_5 + 8) / 64 * 2048 + head_5 * 128 + ((group_5 + 8) % 64 * 2 ^ head_5 % 8 * 16) + half_2)), "r"(_prmt_b32_99), "r"(_prmt_b32_100) : "memory");
                                        }
                                        if (chunk_3_1 >= 1024) {
                                            int head_6 = chunk_3_1 / 64;
                                            int col_2 = chunk_3_1 % 64 * 8;
                                            int offset_4 = col_2 / 64 * 2048 + head_6 * 128 + (col_2 % 64 * 2 ^ head_6 % 8 * 16);
                                            if (chunk_3_1 >= 1024) {
                                                int lane_0_2 = chunk_3_1 - 1024;
                                                offset_4 = 16384 + lane_0_2 / 8 * 128 + (lane_0_2 % 8 ^ lane_0_2 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_101;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_101) : "r"(_sysv_ld_38[0]), "r"(_sysv_ld_38[1]));
                                            uint32_t _prmt_b32_102;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_102) : "r"(_sysv_ld_38[2]), "r"(_sysv_ld_38[3]));
                                            uint32_t _prmt_b32_103;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_103) : "r"(_sysv_ld_39[0]), "r"(_sysv_ld_39[1]));
                                            uint32_t _prmt_b32_104;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_104) : "r"(_sysv_ld_39[2]), "r"(_sysv_ld_39[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_4), "r"(_prmt_b32_101), "r"(_prmt_b32_102), "r"(_prmt_b32_103), "r"(_prmt_b32_104) : "memory");
                                        }
                                    }
                                    int chunk_5_1 = tid + 768;
                                    if (chunk_5_1 < 1152) {
                                        if (chunk_5_1 < 1024) {
                                            int head_7 = chunk_5_1 / 64;
                                            int group_6 = chunk_5_1 % 64 / 2 * 16;
                                            int half_3 = chunk_5_1 % 2 * 8;
                                            uint32_t _prmt_b32_105;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_105) : "r"(_sysv_ld_40[0]), "r"(_sysv_ld_40[1]));
                                            uint32_t _prmt_b32_106;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_106) : "r"(_sysv_ld_41[0]), "r"(_sysv_ld_41[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_6 / 64 * 2048 + head_7 * 128 + (group_6 % 64 * 2 ^ head_7 % 8 * 16) + half_3)), "r"(_prmt_b32_105), "r"(_prmt_b32_106) : "memory");
                                            uint32_t _prmt_b32_107;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_107) : "r"(_sysv_ld_40[2]), "r"(_sysv_ld_40[3]));
                                            uint32_t _prmt_b32_108;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_108) : "r"(_sysv_ld_41[2]), "r"(_sysv_ld_41[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_6 + 8) / 64 * 2048 + head_7 * 128 + ((group_6 + 8) % 64 * 2 ^ head_7 % 8 * 16) + half_3)), "r"(_prmt_b32_107), "r"(_prmt_b32_108) : "memory");
                                        }
                                        if (chunk_5_1 >= 1024) {
                                            int head_8 = chunk_5_1 / 64;
                                            int col_3 = chunk_5_1 % 64 * 8;
                                            int offset_5 = col_3 / 64 * 2048 + head_8 * 128 + (col_3 % 64 * 2 ^ head_8 % 8 * 16);
                                            if (chunk_5_1 >= 1024) {
                                                int lane_0_3 = chunk_5_1 - 1024;
                                                offset_5 = 16384 + lane_0_3 / 8 * 128 + (lane_0_3 % 8 ^ lane_0_3 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_109;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_109) : "r"(_sysv_ld_40[0]), "r"(_sysv_ld_40[1]));
                                            uint32_t _prmt_b32_110;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_110) : "r"(_sysv_ld_40[2]), "r"(_sysv_ld_40[3]));
                                            uint32_t _prmt_b32_111;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_111) : "r"(_sysv_ld_41[0]), "r"(_sysv_ld_41[1]));
                                            uint32_t _prmt_b32_112;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_112) : "r"(_sysv_ld_41[2]), "r"(_sysv_ld_41[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_5), "r"(_prmt_b32_109), "r"(_prmt_b32_110), "r"(_prmt_b32_111), "r"(_prmt_b32_112) : "memory");
                                        }
                                    }
                                    int chunk_6_1 = tid + 1024;
                                    if (chunk_6_1 < 1152) {
                                        if (chunk_6_1 < 1024) {
                                            int head_9 = chunk_6_1 / 64;
                                            int group_7 = chunk_6_1 % 64 / 2 * 16;
                                            int half_4 = chunk_6_1 % 2 * 8;
                                            uint32_t _prmt_b32_113;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_113) : "r"(_sysv_ld_42[0]), "r"(_sysv_ld_42[1]));
                                            uint32_t _prmt_b32_114;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_114) : "r"(_sysv_ld_43[0]), "r"(_sysv_ld_43[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_7 / 64 * 2048 + head_9 * 128 + (group_7 % 64 * 2 ^ head_9 % 8 * 16) + half_4)), "r"(_prmt_b32_113), "r"(_prmt_b32_114) : "memory");
                                            uint32_t _prmt_b32_115;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_115) : "r"(_sysv_ld_42[2]), "r"(_sysv_ld_42[3]));
                                            uint32_t _prmt_b32_116;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_116) : "r"(_sysv_ld_43[2]), "r"(_sysv_ld_43[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_7 + 8) / 64 * 2048 + head_9 * 128 + ((group_7 + 8) % 64 * 2 ^ head_9 % 8 * 16) + half_4)), "r"(_prmt_b32_115), "r"(_prmt_b32_116) : "memory");
                                        }
                                        if (chunk_6_1 >= 1024) {
                                            int head_10 = chunk_6_1 / 64;
                                            int col_4 = chunk_6_1 % 64 * 8;
                                            int offset_6 = col_4 / 64 * 2048 + head_10 * 128 + (col_4 % 64 * 2 ^ head_10 % 8 * 16);
                                            if (chunk_6_1 >= 1024) {
                                                int lane_0_4 = chunk_6_1 - 1024;
                                                offset_6 = 16384 + lane_0_4 / 8 * 128 + (lane_0_4 % 8 ^ lane_0_4 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_117;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_117) : "r"(_sysv_ld_42[0]), "r"(_sysv_ld_42[1]));
                                            uint32_t _prmt_b32_118;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_118) : "r"(_sysv_ld_42[2]), "r"(_sysv_ld_42[3]));
                                            uint32_t _prmt_b32_119;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_119) : "r"(_sysv_ld_43[0]), "r"(_sysv_ld_43[1]));
                                            uint32_t _prmt_b32_120;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_120) : "r"(_sysv_ld_43[2]), "r"(_sysv_ld_43[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_6), "r"(_prmt_b32_117), "r"(_prmt_b32_118), "r"(_prmt_b32_119), "r"(_prmt_b32_120) : "memory");
                                        }
                                    }
                                    break;
                                }
                                if (bid >= 128) {
                                    unsigned long long gtimer_0_1;
                                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0_1) :: "memory");
                                    unsigned int begin_1 = (unsigned int)gtimer_0_1;
                                    #pragma unroll 1
                                    for (int _wait_1 = 0; _wait_1 < 1; _wait_1 += 0) {
                                        unsigned long long gtimer_1_1;
                                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_1_1) :: "memory");
                                        if ((unsigned int)gtimer_1_1 - begin_1 >= 256) {
                                            break;
                                        }
                                    }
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
                    int served_2 = peer_rank - 2;
                    int index_sequence = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 + (int)(bid >= 0 && bid < 96 && served_2 >= 0 && served_2 < 2) * 12 : ((bid < 82) ? 12 : 0));
                    int first_7 = index_sequence + 1;
                    int last = index_sequence + 2;
                    int key_base = warp * 8;
                    float scores[4];
                    int head_lo = lane / 4;
                    int quad = lane % 4;
                    if (active != 0) {
                        unsigned int q_page[16];
                        unsigned int k_page[8];
                        #pragma unroll
                        for (int frag = 0; frag < 4; frag++) {
                            int row_4 = lane % 16;
                            int col_5 = frag * 16 + lane / 16 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(q_page[frag * 4]), "=r"(q_page[frag * 4 + 1]), "=r"(q_page[frag * 4 + 2]), "=r"(q_page[frag * 4 + 3])
                                : "r"(ring_addr - 16384 + 180224 + (unsigned int)(row_4 * 128) + (unsigned int)(col_5 * 2 ^ (row_4 & 7) << 4))
                                : "memory");
                            int col_0 = frag * 16 + lane / 8 % 2 * 8;
                            int row_1_1 = key_base + lane % 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                : "=r"(k_page[frag * 2]), "=r"(k_page[frag * 2 + 1])
                                : "r"(ring_addr - 16384 + 182272 + (unsigned int)(row_1_1 * 128) + (unsigned int)(col_0 * 2 ^ (row_1_1 & 7) << 4))
                                : "memory");
                        }
                        #pragma unroll
                        for (int frag_1 = 0; frag_1 < 4; frag_1++) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(scores[0]), "=f"(scores[1]), "=f"(scores[2]), "=f"(scores[3])
                                : "r"((q_page + frag_1 * 4)[0]), "r"((q_page + frag_1 * 4)[1]), "r"((q_page + frag_1 * 4)[2]), "r"((q_page + frag_1 * 4)[3]), "r"((k_page + frag_1 * 2)[0]), "r"((k_page + frag_1 * 2)[1]), "f"(((frag_1 == 0) ? 0.0f : scores[0])), "f"(((frag_1 == 0) ? 0.0f : scores[1])), "f"(((frag_1 == 0) ? 0.0f : scores[2])), "f"(((frag_1 == 0) ? 0.0f : scores[3])));
                        }
                        mbarrier_wait(ring_full_addr + (first_7 % 4) * 8, first_7 / 4 % 2);
                        mbarrier_wait(ring_full_addr + (last % 4) * 8, last / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        unsigned int k_words[4];
                        #pragma unroll
                        for (int block = 0; block < 4; block++) {
                            #pragma unroll
                            for (int half_5 = 0; half_5 < 2; half_5++) {
                                int row_5 = key_base + lane % 8;
                                int unit = half_5 * 4 + lane / 8;
                                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                    : "=r"(k_words[0]), "=r"(k_words[1]), "=r"(k_words[2]), "=r"(k_words[3])
                                    : "r"(ring_addr + (unsigned int)(first_7 % 4 * 36864) + (unsigned int)(block * 8192) + (unsigned int)(row_5 * 128) + (unsigned int)(unit * 16 ^ (row_5 & 7) << 4))
                                    : "memory");
                                #pragma unroll
                                for (int chunk_9 = 0; chunk_9 < 4; chunk_9++) {
                                    int row_0 = lane % 16;
                                    int col_6 = (block * 8 + half_5 * 4 + chunk_9) % 4 * 16 + lane / 16 * 8;
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                        : "=r"(q_page[chunk_9 * 4]), "=r"(q_page[chunk_9 * 4 + 1]), "=r"(q_page[chunk_9 * 4 + 2]), "=r"(q_page[chunk_9 * 4 + 3])
                                        : "r"(ring_addr - 16384 + 163840 + (unsigned int)((block * 8 + half_5 * 4 + chunk_9) / 4 * 2048) + (unsigned int)(row_0 * 128) + (unsigned int)(col_6 * 2 ^ (row_0 & 7) << 4))
                                        : "memory");
                                    uint32_t _bf16x2_from_e4m3x2_33;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_33) : "h"((uint16_t)k_words[chunk_9]));
                                    k_page[chunk_9 * 2] = _bf16x2_from_e4m3x2_33;
                                    uint32_t _bf16x2_from_e4m3x2_34;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_34) : "h"((uint16_t)(k_words[chunk_9] >> 16)));
                                    k_page[chunk_9 * 2 + 1] = _bf16x2_from_e4m3x2_34;
                                }
                                #pragma unroll
                                for (int chunk_11 = 0; chunk_11 < 4; chunk_11++) {
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                        : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                                        : "r"((q_page + chunk_11 * 4)[0]), "r"((q_page + chunk_11 * 4)[1]), "r"((q_page + chunk_11 * 4)[2]), "r"((q_page + chunk_11 * 4)[3]), "r"((k_page + chunk_11 * 2)[0]), "r"((k_page + chunk_11 * 2)[1]));
                                }
                            }
                        }
                        if (split == split_count - 1) {
                            #pragma unroll
                            for (int elem = 0; elem < 4; elem++) {
                                int key = key_base + 2 * quad + elem % 2;
                                if (score_count <= split * 64 + key) {
                                    scores[elem] = -3.4028234663852886e+38f;
                                }
                            }
                        }
                        if ((lane & 0) != 0) {
                            scores[2] = -3.4028234663852886e+38f;
                            scores[3] = -3.4028234663852886e+38f;
                        }
                        float _max_0 = max_noftz(scores[0], scores[1]);
                        float max_lo = _max_0;
                        float _max_1 = max_noftz(scores[2], scores[3]);
                        float max_hi = _max_1;
                        float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, max_lo, 1);
                        float _max_2 = max_noftz(max_lo, _shfl_xor_3);
                        max_lo = _max_2;
                        float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, max_hi, 1);
                        float _max_3 = max_noftz(max_hi, _shfl_xor_4);
                        max_hi = _max_3;
                        float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, max_lo, 2);
                        float _max_4 = max_noftz(max_lo, _shfl_xor_5);
                        max_lo = _max_4;
                        float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, max_hi, 2);
                        float _max_5 = max_noftz(max_hi, _shfl_xor_6);
                        max_hi = _max_5;
                        if (quad == 0) {
                            asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(pairs_addr + (unsigned int)((warp * 16 + 2 * head_lo) * 4)), "f"(max_lo), "f"(max_hi) : "memory");
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float head_max[2];
                        head_max[0] = -3.4028234663852886e+38f;
                        head_max[1] = -3.4028234663852886e+38f;
                        #pragma unroll
                        for (int warp_6 = 0; warp_6 < 8; warp_6++) {
                            float _pairs_reg_0[2];
                            {
                                const float* _smem_ptr = reinterpret_cast<const float*>(pairs);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _pairs_reg_0[_lr] = _smem_ptr[(warp_6 * 16 + 2 * head_lo) + _lr];
                            }
                            float _max_6 = max_noftz(head_max[0], _pairs_reg_0[0]);
                            head_max[0] = _max_6;
                            float _max_7 = max_noftz(head_max[1], _pairs_reg_0[1]);
                            head_max[1] = _max_7;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        #pragma unroll
                        for (int elem_1 = 0; elem_1 < 4; elem_1++) {
                            float _exp2_0 = approx_exp2_noftz((scores[elem_1] - head_max[elem_1 / 2]) * 0.09016843885183334f);
                            scores[elem_1] = _exp2_0;
                        }
                        float sum_lo = scores[0] + scores[1];
                        float sum_hi = scores[2] + scores[3];
                        float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, sum_lo, 1);
                        sum_lo = sum_lo + _shfl_xor_7;
                        float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, sum_hi, 1);
                        sum_hi = sum_hi + _shfl_xor_8;
                        float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, sum_lo, 2);
                        sum_lo = sum_lo + _shfl_xor_9;
                        float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, sum_hi, 2);
                        sum_hi = sum_hi + _shfl_xor_10;
                        if (quad == 0) {
                            asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(pairs_addr + (unsigned int)((warp * 16 + 2 * head_lo) * 4)), "f"(sum_lo), "f"(sum_hi) : "memory");
                        }
                        unsigned int packed_p[2];
                        int key_lo_p = key_base + 2 * quad;
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(scores[_lp*2 + 0], scores[_lp*2+1 + 0]));
                            packed_p[_lp] = *(uint32_t*)&_bf2;
                        }
                        int within = key_lo_p % 16;
                        int col_7 = key_lo_p / 16 * 16 + within / 4 * 2 + within / 2 % 2 * 8;
                        smem_v21[(26624 + head_lo * 128 + (col_7 * 2 ^ (head_lo & 7) << 4)) / 4] = packed_p[0];
                        int within_0 = key_lo_p % 16;
                        int col_1_1 = key_lo_p / 16 * 16 + within_0 / 4 * 2 + within_0 / 2 % 2 * 8;
                        smem_v21[(26624 + (head_lo + 8) * 128 + (col_1_1 * 2 ^ (head_lo + 8 & 7) << 4)) / 4] = packed_p[1];
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float head_sum[2];
                        head_sum[0] = 0.0f;
                        head_sum[1] = 0.0f;
                        #pragma unroll
                        for (int warp_7 = 0; warp_7 < 8; warp_7++) {
                            float _pairs_reg_1[2];
                            {
                                const float* _smem_ptr = reinterpret_cast<const float*>(pairs);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _pairs_reg_1[_lr] = _smem_ptr[(warp_7 * 16 + 2 * head_lo) + _lr];
                            }
                            head_sum[0] = head_sum[0] + _pairs_reg_1[0];
                            head_sum[1] = head_sum[1] + _pairs_reg_1[1];
                        }
                        float output[32];
                        unsigned int p_frag[4];
                        unsigned int v_frag[2];
                        unsigned int v_words[2];
                        #pragma unroll
                        for (int key_frag = 0; key_frag < 4; key_frag++) {
                            int pr = lane % 16;
                            int pc = key_frag * 16 + lane / 16 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(p_frag[0]), "=r"(p_frag[1]), "=r"(p_frag[2]), "=r"(p_frag[3])
                                : "r"(ring_addr - 16384 + 190464 + (unsigned int)(pr * 128) + (unsigned int)(pc * 2 ^ (pr & 7) << 4))
                                : "memory");
                            #pragma unroll
                            for (int block_1 = 0; block_1 < 4; block_1++) {
                                int row_6 = key_frag * 16 + lane % 16;
                                asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0, %1}, [%2];\n"
                                    : "=r"(v_words[0]), "=r"(v_words[1])
                                    : "r"(ring_addr + (unsigned int)(first_7 % 4 * 36864) + (unsigned int)(block_1 * 8192) + (unsigned int)(row_6 * 128) + (unsigned int)(warp * 16 ^ (row_6 & 7) << 4))
                                    : "memory");
                                #pragma unroll
                                for (int tile = 0; tile < 2; tile++) {
                                    uint32_t _bf16x2_from_e4m3x2_35;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_35) : "h"((uint16_t)v_words[tile]));
                                    v_frag[0] = _bf16x2_from_e4m3x2_35;
                                    uint32_t _bf16x2_from_e4m3x2_36;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_36) : "h"((uint16_t)(v_words[tile] >> 16)));
                                    v_frag[1] = _bf16x2_from_e4m3x2_36;
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                        : "=f"((output + (block_1 * 2 + tile) * 4)[0]), "=f"((output + (block_1 * 2 + tile) * 4)[1]), "=f"((output + (block_1 * 2 + tile) * 4)[2]), "=f"((output + (block_1 * 2 + tile) * 4)[3])
                                        : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]), "f"(((key_frag == 0) ? 0.0f : (output + (block_1 * 2 + tile) * 4)[0])), "f"(((key_frag == 0) ? 0.0f : (output + (block_1 * 2 + tile) * 4)[1])), "f"(((key_frag == 0) ? 0.0f : (output + (block_1 * 2 + tile) * 4)[2])), "f"(((key_frag == 0) ? 0.0f : (output + (block_1 * 2 + tile) * 4)[3])));
                                }
                            }
                        }
                        float head_inverse[2];
                        float head_lse[2];
                        #pragma unroll
                        for (int half_6 = 0; half_6 < 2; half_6++) {
                            head_inverse[half_6] = 0.0f;
                            head_lse[half_6] = -GLM53_INF;
                            if (head_sum[half_6] > 0.0f) {
                                float _rcp_0 = __frcp_rn(head_sum[half_6]);
                                head_inverse[half_6] = _rcp_0;
                                float _log2_0;
                                asm volatile("lg2.approx.f32 %0, %1;" : "=f"(_log2_0) : "f"(head_sum[half_6]));
                                float _fma_22 = __fmaf_rn(head_max[half_6], 0.09016843885183334f, _log2_0);
                                head_lse[half_6] = _fma_22;
                            }
                        }
                        int partial_base = (query_0_1 * 32 + split) * 16 * 512;
                        #pragma unroll
                        for (int plane = 0; plane < 8; plane++) {
                            #pragma unroll
                            for (int half_7 = 0; half_7 < 2; half_7++) {
                                int head_11 = head_lo + 8 * half_7;
                                int dim_1 = plane * 64 + warp * 8 + 2 * quad;
                                dim_1 = plane / 2 * 128 + warp * 16 + plane % 2 * 8 + 2 * quad;
                                if (head_11 < 16) {
                                    float normalized_1[2];
                                    normalized_1[0] = output[plane * 4 + 2 * half_7] * head_inverse[half_7];
                                    normalized_1[1] = output[plane * 4 + (2 * half_7 + 1)] * head_inverse[half_7];
                                    {
                                        float2 _v2 = make_float2(normalized_1[0 + 0], normalized_1[0 + 1]);
                                        *reinterpret_cast<float2*>(PartialO + partial_base + head_11 * 512 + dim_1) = _v2;
                                    }
                                }
                            }
                        }
                        if (warp == 0 && quad == 0) {
                            #pragma unroll
                            for (int half_8 = 0; half_8 < 2; half_8++) {
                                int head_12 = head_lo + 8 * half_8;
                                if (head_12 < 16) {
                                    PartialLSE[(query_0_1 * 32 + split) * 16 + head_12] = head_lse[half_8];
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
                    int served_1_1 = peer_rank - 2;
                    int index_sequence_2 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 + (int)(bid >= 0 && bid < 96 && served_1_1 >= 0 && served_1_1 < 2) * 12 : ((bid < 82) ? 12 : 0));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_2 + 1) % 4) * 8);
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_2 + 2) % 4) * 8);
                }
                if (bid % 32 < 32) {
                    {
                        asm volatile("barrier.sync 11, 384;" ::: "memory");
                        int query_12 = bid / 32;
                        int head_13 = bid % 32 % 16;
                        int context_1 = CurPos[0] + query_12 + 1;
                        int _min_25 = ((context_1) < (2048) ? (context_1) : (2048));
                        int split_count_1 = (_min_25 + 64 - 1) / 64;
                        int dims = bid % 32 / 16 * 256 + tid % 64 * 4;
                        int split_base = tid / 128 * 16;
                        float loaded[64];
                        if (tid % 128 < 64) {
                            int _min_26 = ((split_base) < (split_count_1 - 1) ? (split_base) : (split_count_1 - 1));
                            int split_1 = _min_26;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_1) * 16 + head_13) * 512 + dims);
                                loaded[0 + 0] = _v4.x;
                                loaded[0 + 1] = _v4.y;
                                loaded[0 + 2] = _v4.z;
                                loaded[0 + 3] = _v4.w;
                            }
                            int _min_27 = ((split_base + 1) < (split_count_1 - 1) ? (split_base + 1) : (split_count_1 - 1));
                            int split_0 = _min_27;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_0) * 16 + head_13) * 512 + dims);
                                loaded[4 + 0] = _v4.x;
                                loaded[4 + 1] = _v4.y;
                                loaded[4 + 2] = _v4.z;
                                loaded[4 + 3] = _v4.w;
                            }
                            int _min_28 = ((split_base + 2) < (split_count_1 - 1) ? (split_base + 2) : (split_count_1 - 1));
                            int split_1_1 = _min_28;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_1_1) * 16 + head_13) * 512 + dims);
                                loaded[8 + 0] = _v4.x;
                                loaded[8 + 1] = _v4.y;
                                loaded[8 + 2] = _v4.z;
                                loaded[8 + 3] = _v4.w;
                            }
                            int _min_29 = ((split_base + 3) < (split_count_1 - 1) ? (split_base + 3) : (split_count_1 - 1));
                            int split_2 = _min_29;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_2) * 16 + head_13) * 512 + dims);
                                loaded[12 + 0] = _v4.x;
                                loaded[12 + 1] = _v4.y;
                                loaded[12 + 2] = _v4.z;
                                loaded[12 + 3] = _v4.w;
                            }
                            int _min_30 = ((split_base + 4) < (split_count_1 - 1) ? (split_base + 4) : (split_count_1 - 1));
                            int split_3 = _min_30;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_3) * 16 + head_13) * 512 + dims);
                                loaded[16 + 0] = _v4.x;
                                loaded[16 + 1] = _v4.y;
                                loaded[16 + 2] = _v4.z;
                                loaded[16 + 3] = _v4.w;
                            }
                            int _min_31 = ((split_base + 5) < (split_count_1 - 1) ? (split_base + 5) : (split_count_1 - 1));
                            int split_4 = _min_31;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_4) * 16 + head_13) * 512 + dims);
                                loaded[20 + 0] = _v4.x;
                                loaded[20 + 1] = _v4.y;
                                loaded[20 + 2] = _v4.z;
                                loaded[20 + 3] = _v4.w;
                            }
                            int _min_32 = ((split_base + 6) < (split_count_1 - 1) ? (split_base + 6) : (split_count_1 - 1));
                            int split_5 = _min_32;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_5) * 16 + head_13) * 512 + dims);
                                loaded[24 + 0] = _v4.x;
                                loaded[24 + 1] = _v4.y;
                                loaded[24 + 2] = _v4.z;
                                loaded[24 + 3] = _v4.w;
                            }
                            int _min_33 = ((split_base + 7) < (split_count_1 - 1) ? (split_base + 7) : (split_count_1 - 1));
                            int split_6 = _min_33;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_6) * 16 + head_13) * 512 + dims);
                                loaded[28 + 0] = _v4.x;
                                loaded[28 + 1] = _v4.y;
                                loaded[28 + 2] = _v4.z;
                                loaded[28 + 3] = _v4.w;
                            }
                            int _min_34 = ((split_base + 8) < (split_count_1 - 1) ? (split_base + 8) : (split_count_1 - 1));
                            int split_7 = _min_34;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_7) * 16 + head_13) * 512 + dims);
                                loaded[32 + 0] = _v4.x;
                                loaded[32 + 1] = _v4.y;
                                loaded[32 + 2] = _v4.z;
                                loaded[32 + 3] = _v4.w;
                            }
                            int _min_35 = ((split_base + 9) < (split_count_1 - 1) ? (split_base + 9) : (split_count_1 - 1));
                            int split_8 = _min_35;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_8) * 16 + head_13) * 512 + dims);
                                loaded[36 + 0] = _v4.x;
                                loaded[36 + 1] = _v4.y;
                                loaded[36 + 2] = _v4.z;
                                loaded[36 + 3] = _v4.w;
                            }
                            int _min_36 = ((split_base + 10) < (split_count_1 - 1) ? (split_base + 10) : (split_count_1 - 1));
                            int split_9 = _min_36;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_9) * 16 + head_13) * 512 + dims);
                                loaded[40 + 0] = _v4.x;
                                loaded[40 + 1] = _v4.y;
                                loaded[40 + 2] = _v4.z;
                                loaded[40 + 3] = _v4.w;
                            }
                            int _min_37 = ((split_base + 11) < (split_count_1 - 1) ? (split_base + 11) : (split_count_1 - 1));
                            int split_10 = _min_37;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_10) * 16 + head_13) * 512 + dims);
                                loaded[44 + 0] = _v4.x;
                                loaded[44 + 1] = _v4.y;
                                loaded[44 + 2] = _v4.z;
                                loaded[44 + 3] = _v4.w;
                            }
                            int _min_38 = ((split_base + 12) < (split_count_1 - 1) ? (split_base + 12) : (split_count_1 - 1));
                            int split_11 = _min_38;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_11) * 16 + head_13) * 512 + dims);
                                loaded[48 + 0] = _v4.x;
                                loaded[48 + 1] = _v4.y;
                                loaded[48 + 2] = _v4.z;
                                loaded[48 + 3] = _v4.w;
                            }
                            int _min_39 = ((split_base + 13) < (split_count_1 - 1) ? (split_base + 13) : (split_count_1 - 1));
                            int split_12 = _min_39;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_12) * 16 + head_13) * 512 + dims);
                                loaded[52 + 0] = _v4.x;
                                loaded[52 + 1] = _v4.y;
                                loaded[52 + 2] = _v4.z;
                                loaded[52 + 3] = _v4.w;
                            }
                            int _min_40 = ((split_base + 14) < (split_count_1 - 1) ? (split_base + 14) : (split_count_1 - 1));
                            int split_13 = _min_40;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_13) * 16 + head_13) * 512 + dims);
                                loaded[56 + 0] = _v4.x;
                                loaded[56 + 1] = _v4.y;
                                loaded[56 + 2] = _v4.z;
                                loaded[56 + 3] = _v4.w;
                            }
                            int _min_41 = ((split_base + 15) < (split_count_1 - 1) ? (split_base + 15) : (split_count_1 - 1));
                            int split_14 = _min_41;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_12 * 32 + split_14) * 16 + head_13) * 512 + dims);
                                loaded[60 + 0] = _v4.x;
                                loaded[60 + 1] = _v4.y;
                                loaded[60 + 2] = _v4.z;
                                loaded[60 + 3] = _v4.w;
                            }
                        }
                        if (warp == 0) {
                            float lse = -3.4028234663852886e+38f;
                            if (split_count_1 > lane) {
                                lse = PartialLSE[(query_12 * 32 + lane) * 16 + head_13];
                            }
                            float maximum = lse;
                            #pragma unroll
                            for (int step_3 = 0; step_3 < 5; step_3++) {
                                float _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, maximum, 16 >> step_3);
                                float _max_16 = max_noftz(maximum, _shfl_xor_19);
                                maximum = _max_16;
                            }
                            float _exp2_2 = approx_exp2_noftz(lse - maximum);
                            float mass = _exp2_2;
                            float total_2 = mass;
                            #pragma unroll
                            for (int step_4 = 0; step_4 < 5; step_4++) {
                                float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, total_2, 16 >> step_4);
                                total_2 = total_2 + _shfl_xor_20;
                            }
                            float _log2_2;
                            asm volatile("lg2.approx.f32 %0, %1;" : "=f"(_log2_2) : "f"(total_2));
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
                        for (int item_21 = 0; item_21 < 4; item_21++) {
                            value_3[item_21] = 0.0f;
                        }
                        if (tid % 128 < 64) {
                            float weight = merge_weights[split_base];
                            #pragma unroll
                            for (int item_22 = 0; item_22 < 4; item_22++) {
                                float _fma_24 = __fmaf_rn((loaded + 0)[item_22], weight, value_3[item_22]);
                                value_3[item_22] = _fma_24;
                            }
                            float weight_0 = merge_weights[split_base + 1];
                            #pragma unroll
                            for (int item_23 = 0; item_23 < 4; item_23++) {
                                float _fma_25 = __fmaf_rn((loaded + 4)[item_23], weight_0, value_3[item_23]);
                                value_3[item_23] = _fma_25;
                            }
                            float weight_1 = merge_weights[split_base + 2];
                            #pragma unroll
                            for (int item_24 = 0; item_24 < 4; item_24++) {
                                float _fma_26 = __fmaf_rn((loaded + 8)[item_24], weight_1, value_3[item_24]);
                                value_3[item_24] = _fma_26;
                            }
                            float weight_2 = merge_weights[split_base + 3];
                            #pragma unroll
                            for (int item_25 = 0; item_25 < 4; item_25++) {
                                float _fma_27 = __fmaf_rn((loaded + 12)[item_25], weight_2, value_3[item_25]);
                                value_3[item_25] = _fma_27;
                            }
                            float weight_3 = merge_weights[split_base + 4];
                            #pragma unroll
                            for (int item_26 = 0; item_26 < 4; item_26++) {
                                float _fma_28 = __fmaf_rn((loaded + 16)[item_26], weight_3, value_3[item_26]);
                                value_3[item_26] = _fma_28;
                            }
                            float weight_4 = merge_weights[split_base + 5];
                            #pragma unroll
                            for (int item_27 = 0; item_27 < 4; item_27++) {
                                float _fma_29 = __fmaf_rn((loaded + 20)[item_27], weight_4, value_3[item_27]);
                                value_3[item_27] = _fma_29;
                            }
                            float weight_5 = merge_weights[split_base + 6];
                            #pragma unroll
                            for (int item_28 = 0; item_28 < 4; item_28++) {
                                float _fma_30 = __fmaf_rn((loaded + 24)[item_28], weight_5, value_3[item_28]);
                                value_3[item_28] = _fma_30;
                            }
                            float weight_6 = merge_weights[split_base + 7];
                            #pragma unroll
                            for (int item_29 = 0; item_29 < 4; item_29++) {
                                float _fma_31 = __fmaf_rn((loaded + 28)[item_29], weight_6, value_3[item_29]);
                                value_3[item_29] = _fma_31;
                            }
                            float weight_7 = merge_weights[split_base + 8];
                            #pragma unroll
                            for (int item_30 = 0; item_30 < 4; item_30++) {
                                float _fma_32 = __fmaf_rn((loaded + 32)[item_30], weight_7, value_3[item_30]);
                                value_3[item_30] = _fma_32;
                            }
                            float weight_8 = merge_weights[split_base + 9];
                            #pragma unroll
                            for (int item_31 = 0; item_31 < 4; item_31++) {
                                float _fma_33 = __fmaf_rn((loaded + 36)[item_31], weight_8, value_3[item_31]);
                                value_3[item_31] = _fma_33;
                            }
                            float weight_9 = merge_weights[split_base + 10];
                            #pragma unroll
                            for (int item_32 = 0; item_32 < 4; item_32++) {
                                float _fma_34 = __fmaf_rn((loaded + 40)[item_32], weight_9, value_3[item_32]);
                                value_3[item_32] = _fma_34;
                            }
                            float weight_10 = merge_weights[split_base + 11];
                            #pragma unroll
                            for (int item_33 = 0; item_33 < 4; item_33++) {
                                float _fma_35 = __fmaf_rn((loaded + 44)[item_33], weight_10, value_3[item_33]);
                                value_3[item_33] = _fma_35;
                            }
                            float weight_11 = merge_weights[split_base + 12];
                            #pragma unroll
                            for (int item_34 = 0; item_34 < 4; item_34++) {
                                float _fma_36 = __fmaf_rn((loaded + 48)[item_34], weight_11, value_3[item_34]);
                                value_3[item_34] = _fma_36;
                            }
                            float weight_12 = merge_weights[split_base + 13];
                            #pragma unroll
                            for (int item_35 = 0; item_35 < 4; item_35++) {
                                float _fma_37 = __fmaf_rn((loaded + 52)[item_35], weight_12, value_3[item_35]);
                                value_3[item_35] = _fma_37;
                            }
                            float weight_13 = merge_weights[split_base + 14];
                            #pragma unroll
                            for (int item_36 = 0; item_36 < 4; item_36++) {
                                float _fma_38 = __fmaf_rn((loaded + 56)[item_36], weight_13, value_3[item_36]);
                                value_3[item_36] = _fma_38;
                            }
                            float weight_14 = merge_weights[split_base + 15];
                            #pragma unroll
                            for (int item_37 = 0; item_37 < 4; item_37++) {
                                float _fma_39 = __fmaf_rn((loaded + 60)[item_37], weight_14, value_3[item_37]);
                                value_3[item_37] = _fma_39;
                            }
                        }
                        if (bid >= 128) {
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(merge_loaded_addr);
                        }
                        if (tid >= 128) {
                            #pragma unroll
                            for (int item_38 = 0; item_38 < 4; item_38++) {
                                scratch[(tid - 128) * 4 + item_38] = value_3[item_38];
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 64) {
                            #pragma unroll
                            for (int item_39 = 0; item_39 < 4; item_39++) {
                                value_3[item_39] = value_3[item_39] + scratch[tid * 4 + item_39];
                            }
                            unsigned int words[4];
                            #pragma unroll
                            for (int item_40 = 0; item_40 < 4; item_40++) {
                                __nv_bfloat162 _bf16x2_10 = __float22bfloat162_rn(make_float2(value_3[item_40], 0.0f));
                                unsigned int low_9 = __as_u32(_bf16x2_10) & 65535;
                                words[item_40] = low_9 | tag_1 << 16;
                            }
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(Handoff + (59392 + (query_12 * 16 + head_13) * 512 + dims)), "r"((words)[0]), "r"((words)[1]), "r"((words)[2]), "r"((words)[3]) : "memory");
                        }
                    }
                }
            }
            if (bid < 128) {
                if (bid < 128) {
                    int head_14 = bid / 8;
                    {
                        unsigned int tag_high_3 = tag_1 << 16;
                        {
                            #pragma unroll 1
                            for (int _poll_4 = 0; _poll_4 < 1; _poll_4 += 0) {
                                int chunk_12 = tid;
                                int first_10 = 59392 + chunk_12 / 64 * 8192 + head_14 * 512 + chunk_12 % 64 * 8;
                                uint32_t _sysv_ld_66[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_66[0]), "=r"(_sysv_ld_66[1]), "=r"(_sysv_ld_66[2]), "=r"(_sysv_ld_66[3]) : "l"(Handoff + first_10) : "memory");
                                uint32_t _sysv_ld_67[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_67[0]), "=r"(_sysv_ld_67[1]), "=r"(_sysv_ld_67[2]), "=r"(_sysv_ld_67[3]) : "l"(Handoff + (first_10 + 4)) : "memory");
                                unsigned int stale_3 = 0;
                                stale_3 = stale_3 | _sysv_ld_66[0] & 4294901760u ^ tag_high_3 | _sysv_ld_67[0] & 4294901760u ^ tag_high_3;
                                stale_3 = stale_3 | _sysv_ld_66[1] & 4294901760u ^ tag_high_3 | _sysv_ld_67[1] & 4294901760u ^ tag_high_3;
                                stale_3 = stale_3 | _sysv_ld_66[2] & 4294901760u ^ tag_high_3 | _sysv_ld_67[2] & 4294901760u ^ tag_high_3;
                                stale_3 = stale_3 | _sysv_ld_66[3] & 4294901760u ^ tag_high_3 | _sysv_ld_67[3] & 4294901760u ^ tag_high_3;
                                if (stale_3 == 0) {
                                    int chunk_0_3 = tid;
                                    if (chunk_0_3 < 256) {
                                        uint32_t _prmt_b32_205;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_205) : "r"(_sysv_ld_66[0]), "r"(_sysv_ld_66[1]));
                                        uint32_t _prmt_b32_206;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_206) : "r"(_sysv_ld_66[2]), "r"(_sysv_ld_66[3]));
                                        uint32_t _prmt_b32_207;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_207) : "r"(_sysv_ld_67[0]), "r"(_sysv_ld_67[1]));
                                        uint32_t _prmt_b32_208;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_208) : "r"(_sysv_ld_67[2]), "r"(_sysv_ld_67[3]));
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_0_3 / 64 * 1040 + 2 * (chunk_0_3 % 64 * 8))), "r"(_prmt_b32_205), "r"(_prmt_b32_206), "r"(_prmt_b32_207), "r"(_prmt_b32_208) : "memory");
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (bid % 32 < 32) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(merge_loaded_addr);
                    }
                    float accum_2[12];
                    #pragma unroll
                    for (int m_6 = 0; m_6 < 2; m_6++) {
                        #pragma unroll
                        for (int item_41 = 0; item_41 < 4; item_41++) {
                            accum_2[m_6 * 4 + item_41] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int page_3 = 0; page_3 < 1; page_3++) {
                        mbarrier_wait(tail_full_addr + (page_3) * 8, 0);
                        if (page_3 == 0) {
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int region_3 = ((page_3 == 0) ? 0 : 32768 + (page_3 - 1 - 5 * ((page_3 - 1) / 5)) * 24576 + (page_3 - 1 - 5 * ((page_3 - 1) / 5)) / 4 * 49408);
                        int slot_words_4 = region_3 / 4;
                        unsigned int b_even_4[2];
                        unsigned int b_odd_4[2];
                        int k0_3 = page_3 * 512 + warp * 64;
                        unsigned int _ring_u32_reg_43[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_43[_lr] = _smem_ptr[(slot_words_4 + warp * 4 * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_44[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_44[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 4) * 128 + lane * 4) + _lr];
                        }
                        unsigned int pair_even_3[4];
                        unsigned int pair_odd_3[4];
                        int token_5 = lane % 4;
                        int column_5 = k0_3 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pair_even_3[0]), "=r"(pair_even_3[1]), "=r"(pair_even_3[2]), "=r"(pair_even_3[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_5 * 260 + column_5 / 2) * 4))
                            : "memory");
                        unsigned int _ring_u32_reg_45[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_45[_lr] = _smem_ptr[(slot_words_4 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_46[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_46[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                        }
                        {
                            int token_0_9 = lane % 4;
                            int column_1_8 = k0_3 + 32 + lane / 8 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(pair_odd_3[0]), "=r"(pair_odd_3[1]), "=r"(pair_odd_3[2]), "=r"(pair_odd_3[3])
                                : "r"(act_norm_words_addr + (unsigned int)((token_0_9 * 260 + column_1_8 / 2) * 4))
                                : "memory");
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_43[0]), "r"(_ring_u32_reg_43[1]), "r"(_ring_u32_reg_43[2]), "r"(_ring_u32_reg_43[3]), "r"(pair_even_3[0]), "r"(pair_even_3[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_44[0]), "r"(_ring_u32_reg_44[1]), "r"(_ring_u32_reg_44[2]), "r"(_ring_u32_reg_44[3]), "r"(pair_even_3[0]), "r"(pair_even_3[1]));
                        unsigned int _ring_u32_reg_47[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_47[_lr] = _smem_ptr[(slot_words_4 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_48[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_48[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_45[0]), "r"(_ring_u32_reg_45[1]), "r"(_ring_u32_reg_45[2]), "r"(_ring_u32_reg_45[3]), "r"(pair_even_3[2]), "r"(pair_even_3[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_46[0]), "r"(_ring_u32_reg_46[1]), "r"(_ring_u32_reg_46[2]), "r"(_ring_u32_reg_46[3]), "r"(pair_even_3[2]), "r"(pair_even_3[(2) + 1]));
                        unsigned int _ring_u32_reg_49[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_49[_lr] = _smem_ptr[(slot_words_4 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_50[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_50[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_47[0]), "r"(_ring_u32_reg_47[1]), "r"(_ring_u32_reg_47[2]), "r"(_ring_u32_reg_47[3]), "r"(pair_odd_3[0]), "r"(pair_odd_3[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_48[0]), "r"(_ring_u32_reg_48[1]), "r"(_ring_u32_reg_48[2]), "r"(_ring_u32_reg_48[3]), "r"(pair_odd_3[0]), "r"(pair_odd_3[1]));
                        unsigned int _ring_u32_reg_51[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_51[_lr] = _smem_ptr[(slot_words_4 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_52[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_52[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_49[0]), "r"(_ring_u32_reg_49[1]), "r"(_ring_u32_reg_49[2]), "r"(_ring_u32_reg_49[3]), "r"(pair_odd_3[2]), "r"(pair_odd_3[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_50[0]), "r"(_ring_u32_reg_50[1]), "r"(_ring_u32_reg_50[2]), "r"(_ring_u32_reg_50[3]), "r"(pair_odd_3[2]), "r"(pair_odd_3[(2) + 1]));
                    }
                    int group_8 = lane / 4;
                    int lane_pair_3 = lane % 4;
                    if (lane_pair_3 * 2 < 4) {
                        #pragma unroll
                        for (int m_7 = 0; m_7 < 2; m_7++) {
                            int row_7 = m_7 * 16 + group_8;
                            int base_5 = warp * 129 + lane_pair_3 * 2 * 32 + row_7;
                            scratch[base_5] = accum_2[m_7 * 4];
                            scratch[base_5 + 8] = accum_2[m_7 * 4 + 2];
                            if (lane_pair_3 * 2 + 1 < 4) {
                                scratch[base_5 + 32] = accum_2[m_7 * 4 + 1];
                                scratch[base_5 + 32 + 8] = accum_2[m_7 * 4 + 3];
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 128) {
                        float value_4 = scratch[tid];
                        #pragma unroll
                        for (int warp_8 = 1; warp_8 < 8; warp_8++) {
                            value_4 = value_4 + scratch[warp_8 * 129 + tid];
                        }
                        __nv_bfloat162 _bf16x2_15 = __float22bfloat162_rn(make_float2(value_4, 0.0f));
                        unsigned int low_10 = __as_u32(_bf16x2_15) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (92160 + tid / 32 * 4096 + head_14 * 256 + bid % 8 * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_10 | tag_1 << 16)) : "memory");
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                }
                unsigned int tag_high_4 = tag_1 << 16;
                unsigned int o_pending[8];
                int o_token = lane / 8;
                int o_first = 92160 + o_token * 4096 + (lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
                uint32_t _sysv_ld_68[4];
                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_68[0]), "=r"(_sysv_ld_68[1]), "=r"(_sysv_ld_68[2]), "=r"(_sysv_ld_68[3]) : "l"(Handoff + o_first) : "memory");
                uint32_t _sysv_ld_69[4];
                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_69[0]), "=r"(_sysv_ld_69[1]), "=r"(_sysv_ld_69[2]), "=r"(_sysv_ld_69[3]) : "l"(Handoff + (o_first + 4)) : "memory");
                o_pending[0] = _sysv_ld_68[0];
                o_pending[4] = _sysv_ld_69[0];
                o_pending[1] = _sysv_ld_68[1];
                o_pending[5] = _sysv_ld_69[1];
                o_pending[2] = _sysv_ld_68[2];
                o_pending[6] = _sysv_ld_69[2];
                o_pending[3] = _sysv_ld_68[3];
                o_pending[7] = _sysv_ld_69[3];
                float accum_3[12];
                #pragma unroll
                for (int m_8 = 0; m_8 < 3; m_8++) {
                    #pragma unroll
                    for (int item_42 = 0; item_42 < 4; item_42++) {
                        accum_3[m_8 * 4 + item_42] = 0.0f;
                    }
                }
                for (int page_4 = 0; page_4 < 16; page_4++) {
                    mbarrier_wait(tail_full_addr + (1 + page_4) * 8, 0);
                    if (page_4 % 2 == 0) {
                        int o_pair = page_4 / 2;
                        #pragma unroll 1
                        for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                            unsigned int o_stale = 0;
                            o_stale = o_stale | o_pending[0] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[1] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[2] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[3] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[4] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[5] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[6] & 4294901760u ^ tag_high_4;
                            o_stale = o_stale | o_pending[7] & 4294901760u ^ tag_high_4;
                            int _vote_20 = __all_sync(0xFFFFFFFF, o_stale == 0);
                            if (_vote_20 != 0) {
                                break;
                            }
                            int o_first_0 = 92160 + o_token * 4096 + (o_pair * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
                            uint32_t _sysv_ld_70[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_70[0]), "=r"(_sysv_ld_70[1]), "=r"(_sysv_ld_70[2]), "=r"(_sysv_ld_70[3]) : "l"(Handoff + o_first_0) : "memory");
                            uint32_t _sysv_ld_71[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_71[0]), "=r"(_sysv_ld_71[1]), "=r"(_sysv_ld_71[2]), "=r"(_sysv_ld_71[3]) : "l"(Handoff + (o_first_0 + 4)) : "memory");
                            o_pending[0] = _sysv_ld_70[0];
                            o_pending[4] = _sysv_ld_71[0];
                            o_pending[1] = _sysv_ld_70[1];
                            o_pending[5] = _sysv_ld_71[1];
                            o_pending[2] = _sysv_ld_70[2];
                            o_pending[6] = _sysv_ld_71[2];
                            o_pending[3] = _sysv_ld_70[3];
                            o_pending[7] = _sysv_ld_71[3];
                        }
                        uint32_t _prmt_b32_209;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_209) : "r"(o_pending[0]), "r"(o_pending[1]));
                        uint32_t _prmt_b32_210;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_210) : "r"(o_pending[2]), "r"(o_pending[3]));
                        uint32_t _prmt_b32_211;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_211) : "r"(o_pending[4]), "r"(o_pending[5]));
                        uint32_t _prmt_b32_212;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_212) : "r"(o_pending[6]), "r"(o_pending[7]));
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(o_token * 8208 + 2 * (o_pair * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8))), "r"(_prmt_b32_209), "r"(_prmt_b32_210), "r"(_prmt_b32_211), "r"(_prmt_b32_212) : "memory");
                        __syncwarp();
                        if (page_4 == 0) {
                        }
                        if (o_pair + 1 < 8) {
                            int o_first_0_1 = 92160 + o_token * 4096 + ((o_pair + 1) * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
                            uint32_t _sysv_ld_72[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_72[0]), "=r"(_sysv_ld_72[1]), "=r"(_sysv_ld_72[2]), "=r"(_sysv_ld_72[3]) : "l"(Handoff + o_first_0_1) : "memory");
                            uint32_t _sysv_ld_73[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_73[0]), "=r"(_sysv_ld_73[1]), "=r"(_sysv_ld_73[2]), "=r"(_sysv_ld_73[3]) : "l"(Handoff + (o_first_0_1 + 4)) : "memory");
                            o_pending[0] = _sysv_ld_72[0];
                            o_pending[4] = _sysv_ld_73[0];
                            o_pending[1] = _sysv_ld_72[1];
                            o_pending[5] = _sysv_ld_73[1];
                            o_pending[2] = _sysv_ld_72[2];
                            o_pending[6] = _sysv_ld_73[2];
                            o_pending[3] = _sysv_ld_72[3];
                            o_pending[7] = _sysv_ld_73[3];
                        }
                    }
                    if (page_4 == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region_4 = 32768 + (page_4 - 5 * (page_4 / 5)) * 24576 + (page_4 - 5 * (page_4 / 5)) / 4 * 49408;
                    int slot_words_5 = region_4 / 4;
                    unsigned int b_even_5[2];
                    unsigned int b_odd_5[2];
                    int k0_4 = page_4 * 256 + warp * 32;
                    unsigned int _ring_u32_reg_53[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_53[_lr] = _smem_ptr[(slot_words_5 + warp * 2 * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_54[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_54[_lr] = _smem_ptr[(slot_words_5 + (16 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_55[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_55[_lr] = _smem_ptr[(slot_words_5 + (32 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even_4[4];
                    unsigned int pair_odd_4[4];
                    int token_6 = lane % 4;
                    int column_6 = k0_4 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even_4[0]), "=r"(pair_even_4[1]), "=r"(pair_even_4[2]), "=r"(pair_even_4[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token_6 * 2052 + column_6 / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_56[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_56[_lr] = _smem_ptr[(slot_words_5 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_57[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_57[_lr] = _smem_ptr[(slot_words_5 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_58[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_58[_lr] = _smem_ptr[(slot_words_5 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(_ring_u32_reg_53[0]), "r"(_ring_u32_reg_53[1]), "r"(_ring_u32_reg_53[2]), "r"(_ring_u32_reg_53[3]), "r"(pair_even_4[0]), "r"(pair_even_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(_ring_u32_reg_54[0]), "r"(_ring_u32_reg_54[1]), "r"(_ring_u32_reg_54[2]), "r"(_ring_u32_reg_54[3]), "r"(pair_even_4[0]), "r"(pair_even_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[8]), "+f"(accum_3[(8) + 1]), "+f"(accum_3[(8) + 2]), "+f"(accum_3[(8) + 3])
                        : "r"(_ring_u32_reg_55[0]), "r"(_ring_u32_reg_55[1]), "r"(_ring_u32_reg_55[2]), "r"(_ring_u32_reg_55[3]), "r"(pair_even_4[0]), "r"(pair_even_4[1]));
                    unsigned int _ring_u32_reg_59[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_59[_lr] = _smem_ptr[(slot_words_5 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_60[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_60[_lr] = _smem_ptr[(slot_words_5 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_61[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_61[_lr] = _smem_ptr[(slot_words_5 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(_ring_u32_reg_56[0]), "r"(_ring_u32_reg_56[1]), "r"(_ring_u32_reg_56[2]), "r"(_ring_u32_reg_56[3]), "r"(pair_even_4[2]), "r"(pair_even_4[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(_ring_u32_reg_57[0]), "r"(_ring_u32_reg_57[1]), "r"(_ring_u32_reg_57[2]), "r"(_ring_u32_reg_57[3]), "r"(pair_even_4[2]), "r"(pair_even_4[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[8]), "+f"(accum_3[(8) + 1]), "+f"(accum_3[(8) + 2]), "+f"(accum_3[(8) + 3])
                        : "r"(_ring_u32_reg_58[0]), "r"(_ring_u32_reg_58[1]), "r"(_ring_u32_reg_58[2]), "r"(_ring_u32_reg_58[3]), "r"(pair_even_4[2]), "r"(pair_even_4[(2) + 1]));
                    if (page_4 < 11) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                mbarrier_arrive_expect_tx(tail_full_addr + (6 + page_4) * 8, 24576);
                                cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(32768 + (5 + page_4 - 5 * ((5 + page_4) / 5)) * 24576 + (5 + page_4 - 5 * ((5 + page_4) / 5)) / 4 * 49408), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)((bid * 16 + 5 + page_4) * 24576) * (unsigned long long)1)), 24576, tail_full_addr + (6 + page_4) * 8);
                            }
                        }
                    }
                }
                int group_9 = lane / 4;
                int lane_pair_4 = lane % 4;
                if (lane_pair_4 * 2 < 4) {
                    #pragma unroll
                    for (int m_9 = 0; m_9 < 3; m_9++) {
                        int row_8 = m_9 * 16 + group_9;
                        int base_6 = warp * 193 + lane_pair_4 * 2 * 48 + row_8;
                        scratch[base_6] = accum_3[m_9 * 4];
                        scratch[base_6 + 8] = accum_3[m_9 * 4 + 2];
                        if (lane_pair_4 * 2 + 1 < 4) {
                            scratch[base_6 + 48] = accum_3[m_9 * 4 + 1];
                            scratch[base_6 + 48 + 8] = accum_3[m_9 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 192) {
                    float value_5 = scratch[tid];
                    #pragma unroll
                    for (int warp_9 = 1; warp_9 < 8; warp_9++) {
                        value_5 = value_5 + scratch[warp_9 * 193 + tid];
                    }
                    __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(value_5);
                    local_o[tid / 48 * 48 + tid % 48] = _cvt_bf16_5;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high_0 = (128 | epoch + 1 & 127) << 24;
                int parity_2 = (int)((epoch + 1) % 2);
                if (tid < 96) {
                    int token_7 = tid / 24;
                    int packed_peer = tid / 8 % 3;
                    int chunk_13 = tid % 8;
                    token_7 = lane / 8;
                    packed_peer = warp;
                    chunk_13 = lane % 8;
                    int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                    int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                    unsigned int _local_o_words_reg_0[3];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 3; _lr++)
                            _local_o_words_reg_0[_lr] = _smem_ptr[(token_7 * 24 + chunk_13 * 3) + _lr];
                    }
                    unsigned int words_1[4];
                    words_1[0] = _local_o_words_reg_0[0] & 16777215 | tag_high_0;
                    words_1[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high_0;
                    words_1[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high_0;
                    words_1[3] = _local_o_words_reg_0[2] >> 8 | tag_high_0;
                    int first_13 = token_7 * 24576 + source_slot * 8192 + parity_2 * 4096 + bid * 32 + chunk_13 * 4;
                    unsigned long long base_7 = peer_base0;
                    if (destination == 1) {
                        base_7 = peer_base1;
                    }
                    if (destination == 2) {
                        base_7 = peer_base2;
                    }
                    if (destination == 3) {
                        base_7 = peer_base3;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_7 + (unsigned long long)(first_13 * 4))), "r"((words_1)[0]), "r"((words_1)[1]), "r"((words_1)[2]), "r"((words_1)[3]) : "memory");
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int query_13 = warp / 2;
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp % 2 == 0 && lane < 12 && query_13 < 4) {
                    float sums[4];
                    #pragma unroll
                    for (int word_1 = 0; word_1 < 4; word_1++) {
                        sums[word_1] = 0.0f;
                    }
                    int own_rank = (int)(0 == peer_rank);
                    int above_rank = (int)(peer_rank < 0);
                    int pair_word = own_rank * (query_13 * 24 + lane * 2) + (1 - own_rank) * (128 + query_13 * 3 * 24 + (-above_rank) * 24 + lane * 2);
                    unsigned int _smem_v30_reg_0[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v30);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v30_reg_0[_lr] = _smem_ptr[(pair_word) + _lr];
                    }
                    int own_rank_0 = (int)(1 == peer_rank);
                    int above_rank_1 = (int)(peer_rank < 1);
                    int pair_word_2 = own_rank_0 * (query_13 * 24 + lane * 2) + (1 - own_rank_0) * (128 + query_13 * 3 * 24 + (1 - above_rank_1) * 24 + lane * 2);
                    unsigned int _smem_v30_reg_1[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v30);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v30_reg_1[_lr] = _smem_ptr[(pair_word_2) + _lr];
                    }
                    int own_rank_3 = (int)(2 == peer_rank);
                    int above_rank_4 = (int)(peer_rank < 2);
                    int pair_word_5 = own_rank_3 * (query_13 * 24 + lane * 2) + (1 - own_rank_3) * (128 + query_13 * 3 * 24 + (2 - above_rank_4) * 24 + lane * 2);
                    unsigned int _smem_v30_reg_2[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v30);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v30_reg_2[_lr] = _smem_ptr[(pair_word_5) + _lr];
                    }
                    int own_rank_6 = (int)(3 == peer_rank);
                    int above_rank_7 = (int)(peer_rank < 3);
                    int pair_word_8 = own_rank_6 * (query_13 * 24 + lane * 2) + (1 - own_rank_6) * (128 + query_13 * 3 * 24 + (3 - above_rank_7) * 24 + lane * 2);
                    unsigned int _smem_v30_reg_3[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v30);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v30_reg_3[_lr] = _smem_ptr[(pair_word_8) + _lr];
                    }
                    float _smem_v30_reg_0_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v30_reg_0_f32[_pair * 2])[0]), "=f"((&_smem_v30_reg_0_f32[_pair * 2])[1])
                            : "r"(_smem_v30_reg_0[_pair]));
                    }
                    #pragma unroll
                    for (int word_2 = 0; word_2 < 4; word_2++) {
                        sums[word_2] = sums[word_2] + _smem_v30_reg_0_f32[word_2];
                    }
                    float _smem_v30_reg_1_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v30_reg_1_f32[_pair * 2])[0]), "=f"((&_smem_v30_reg_1_f32[_pair * 2])[1])
                            : "r"(_smem_v30_reg_1[_pair]));
                    }
                    #pragma unroll
                    for (int word_3 = 0; word_3 < 4; word_3++) {
                        sums[word_3] = sums[word_3] + _smem_v30_reg_1_f32[word_3];
                    }
                    float _smem_v30_reg_2_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v30_reg_2_f32[_pair * 2])[0]), "=f"((&_smem_v30_reg_2_f32[_pair * 2])[1])
                            : "r"(_smem_v30_reg_2[_pair]));
                    }
                    #pragma unroll
                    for (int word_4 = 0; word_4 < 4; word_4++) {
                        sums[word_4] = sums[word_4] + _smem_v30_reg_2_f32[word_4];
                    }
                    float _smem_v30_reg_3_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v30_reg_3_f32[_pair * 2])[0]), "=f"((&_smem_v30_reg_3_f32[_pair * 2])[1])
                            : "r"(_smem_v30_reg_3[_pair]));
                    }
                    #pragma unroll
                    for (int word_5 = 0; word_5 < 4; word_5++) {
                        sums[word_5] = sums[word_5] + _smem_v30_reg_3_f32[word_5];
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
                    for (int token_8 = 0; token_8 < 4; token_8++) {
                        Final[token_8 * 6144 + bid * 48 + tid] = (float)local_o[token_8 * 48 + tid] + (float)residual[token_8 * 48 + tid];
                    }
                }
            }
            if (bid >= 132 && bid < 136) {
                unsigned int refine_generation = epoch + 1;
                int refine_parity = (int)(epoch % 2);
                int refine_live = CurPos[0] + (bid - 132) + 1;
                if (refine_live > 2048) {
                    #pragma unroll 1
                    for (int refine_round = 0; refine_round < 2; refine_round++) {
                        int refine_dry = (int)(refine_round == 0);
                        if (warp == 0) {
                            unsigned long long header_word = 16779234;
                            for (int _poll_6 = 0; _poll_6 < 1 - refine_dry; _poll_6 += 0) {
                                header_word = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (552448 + (refine_parity * 4 + (bid - 132)) * 2))[0];
                                int _vote_21 = __all_sync(0xFFFFFFFF, (unsigned int)(header_word >> 32) == refine_generation);
                                if (_vote_21 != 0) {
                                    break;
                                }
                                unsigned long long gtimer_0_2;
                                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0_2) :: "memory");
                                unsigned long long backoff_start = gtimer_0_2;
                                for (int _backoff = 0; _backoff < 1; _backoff += 0) {
                                    unsigned long long gtimer_1_2;
                                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_1_2) :: "memory");
                                    unsigned long long backoff_now = gtimer_1_2;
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
                        for (int part = 0; part < 4; part++) {
                            refine_hist[part * 256 + tid] = 0;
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
                                for (int item_43 = 0; item_43 < 8; item_43++) {
                                    if (refine_count > stream_base + item_43 * 256 + tid) {
                                        stream_pending = stream_pending | (unsigned int)(1 << item_43);
                                    }
                                }
                                for (int _poll_7 = 0; _poll_7 < 1; _poll_7 += 0) {
                                    unsigned long long stream_ids[8];
                                    unsigned long long stream_keys[8];
                                    #pragma unroll
                                    for (int item_44 = 0; item_44 < 8; item_44++) {
                                        stream_ids[item_44] = 0;
                                        stream_keys[item_44] = 0;
                                        if ((stream_pending >> (unsigned int)item_44 & 1) != 0 && refine_dry == 0) {
                                            int stream_word = 32768 + ((refine_parity * 4 + (bid - 132)) * 16240 + stream_base + item_44 * 256 + tid) * 4;
                                            uint32_t _sysv_ld_74[4];
                                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_74[0]), "=r"(_sysv_ld_74[1]), "=r"(_sysv_ld_74[2]), "=r"(_sysv_ld_74[3]) : "l"(reinterpret_cast<unsigned int*>(SelectionMailbox + stream_word)) : "memory");
                                            stream_ids[item_44] = (unsigned long long)_sysv_ld_74[1] << 32 | (unsigned long long)_sysv_ld_74[0];
                                            stream_keys[item_44] = (unsigned long long)_sysv_ld_74[3] << 32 | (unsigned long long)_sysv_ld_74[2];
                                        }
                                    }
                                    #pragma unroll
                                    for (int item_45 = 0; item_45 < 8; item_45++) {
                                        if ((stream_pending >> (unsigned int)item_45 & 1) != 0) {
                                            int stream_ready = refine_dry | (int)((unsigned int)(stream_ids[item_45] >> 32) == refine_generation && (unsigned int)(stream_keys[item_45] >> 32) == refine_generation);
                                            if (stream_ready != 0) {
                                                int stream_slot = stream_base + item_45 * 256 + tid;
                                                unsigned int stream_key = (unsigned int)stream_keys[item_45];
                                                unsigned int stream_id = (unsigned int)stream_ids[item_45];
                                                if (refine_dry != 0) {
                                                    stream_key = 2147483648u | ((unsigned int)stream_slot & 63) << 10;
                                                    stream_id = (unsigned int)stream_slot;
                                                }
                                                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(refine_cache_addr + (unsigned int)(stream_slot * 8)), "r"(stream_id), "r"(stream_key) : "memory");
                                                atomicAdd(&refine_hist[(int)(stream_key >> 10 & 1023)], 1);
                                                unsigned int _max_19 = ((stream_largest) > (stream_key) ? (stream_largest) : (stream_key));
                                                stream_largest = _max_19;
                                                unsigned int _max_20 = ((stream_inverted) > (stream_key ^ 4294967295u) ? (stream_inverted) : (stream_key ^ 4294967295u));
                                                stream_inverted = _max_20;
                                                stream_pending = stream_pending & (unsigned int)(4294967295 ^ 1 << item_45);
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
                                        for (int part_1 = 0; part_1 < 4; part_1++) {
                                            refine_hist[part_1 * 256 + tid] = 0;
                                        }
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        for (int index_1 = tid; index_1 < refine_count; index_1 += 256) {
                                            unsigned int _refine_cache_reg_0[2];
                                            {
                                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                                #pragma unroll
                                                for (int _lr = 0; _lr < 2; _lr++)
                                                    _refine_cache_reg_0[_lr] = _smem_ptr[(index_1 * 2) + _lr];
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
                                    for (int item_46 = 0; item_46 < 4; item_46++) {
                                        digit_counts[item_46] = (int)refine_hist[digit_top - item_46];
                                        digit_own = digit_own + digit_counts[item_46];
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
                                    for (int warp_10 = 0; warp_10 < 8; warp_10++) {
                                        int scan_count = refine_warps[warp_10];
                                        if (warp > warp_10) {
                                            scan_before = scan_before + scan_count;
                                        }
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    if (remaining_need > scan_before + scan_inclusive - digit_own && remaining_need <= scan_before + scan_inclusive - digit_own + digit_own) {
                                        int digit_running = scan_before + scan_inclusive - digit_own;
                                        int digit_found = 0;
                                        #pragma unroll
                                        for (int item_47 = 0; item_47 < 4; item_47++) {
                                            digit_running = digit_running + digit_counts[item_47];
                                            if (digit_found == 0 && digit_running >= remaining_need) {
                                                refine_control[0] = digit_top - item_47;
                                                refine_control[1] = digit_running - digit_counts[item_47];
                                                refine_control[2] = digit_counts[item_47];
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
                                for (int block_2 = tid; block_2 < tie_blocks; block_2 += 256) {
                                    refine_ties[block_2] = 0;
                                }
                                if (tid < 4) {
                                    refine_tie_bits[tid] = 0;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                for (int index_2 = tid; index_2 < refine_count; index_2 += 256) {
                                    unsigned int _refine_cache_reg_1[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_1[_lr] = _smem_ptr[(index_2 * 2) + _lr];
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
                                for (int block_3 = tie_begin; block_3 < tie_end; block_3++) {
                                    tie_own = tie_own + (int)refine_ties[block_3];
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
                                for (int warp_11 = 0; warp_11 < 8; warp_11++) {
                                    int scan_count_1 = refine_warps[warp_11];
                                    if (warp > warp_11) {
                                        scan_before_1 = scan_before_1 + scan_count_1;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (remaining_need > scan_before_1 + scan_inclusive_1 - tie_own && remaining_need <= scan_before_1 + scan_inclusive_1 - tie_own + tie_own) {
                                    int tie_running = scan_before_1 + scan_inclusive_1 - tie_own;
                                    int tie_found = 0;
                                    for (int block_4 = tie_begin; block_4 < tie_end; block_4++) {
                                        int tie_count = (int)refine_ties[block_4];
                                        if (tie_found == 0 && remaining_need <= tie_running + tie_count) {
                                            refine_control[0] = block_4;
                                            refine_control[1] = remaining_need - tie_running;
                                            tie_found = 1;
                                        }
                                        tie_running = tie_running + tie_count;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int tie_target = refine_control[0];
                                int tie_rank = refine_control[1];
                                for (int index_3 = tid; index_3 < refine_count; index_3 += 256) {
                                    unsigned int _refine_cache_reg_2[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_2[_lr] = _smem_ptr[(index_3 * 2) + _lr];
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
                                for (int word_6 = 0; word_6 < 4; word_6++) {
                                    unsigned int tie_mask = refine_tie_bits[word_6];
                                    #pragma unroll 1
                                    for (int tie_bit_index = 0; tie_bit_index < 32; tie_bit_index++) {
                                        if ((tie_mask >> (unsigned int)tie_bit_index & 1) != 0) {
                                            tie_seen = tie_seen + 1;
                                            if (tie_seen == tie_rank) {
                                                tie_position = word_6 * 32 + tie_bit_index;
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
                            #pragma unroll 1
                            for (int count_batch = emit_begin; count_batch < emit_end; count_batch += 256) {
                                unsigned int count_keys[8];
                                unsigned int count_ids[8];
                                #pragma unroll
                                for (int item_48 = 0; item_48 < 8; item_48++) {
                                    int _min_80 = ((count_batch + item_48 * 32 + lane) < (emit_end - 1) ? (count_batch + item_48 * 32 + lane) : (emit_end - 1));
                                    unsigned int _refine_cache_reg_3[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_cache);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_cache_reg_3[_lr] = _smem_ptr[(_min_80 * 2) + _lr];
                                    }
                                    count_ids[item_48] = _refine_cache_reg_3[0];
                                    count_keys[item_48] = _refine_cache_reg_3[1];
                                }
                                #pragma unroll
                                for (int item_49 = 0; item_49 < 8; item_49++) {
                                    int count_take = (int)(emit_end > count_batch + item_49 * 32 + lane) & ((int)(threshold < count_keys[item_49]) | (int)(count_keys[item_49] == threshold && limit >= count_ids[item_49]));
                                    unsigned int _vote_24 = __ballot_sync(0xFFFFFFFF, count_take != 0);
                                    int _popc_0 = __popc(_vote_24);
                                    emit_chosen = emit_chosen + _popc_0;
                                }
                            }
                            if (lane == 0) {
                                refine_warps[warp] = emit_chosen;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int emit_slot = refine_above;
                            #pragma unroll
                            for (int warp_12 = 0; warp_12 < 8; warp_12++) {
                                int emit_count = refine_warps[warp_12];
                                if (warp > warp_12) {
                                    emit_slot = emit_slot + emit_count;
                                }
                            }
                            int emit_first = (refine_generation % 2 * 4 + (unsigned int)(bid - 132)) * 2048;
                            int emit_last = emit_end;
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
                                        int _popc_1 = __popc(_vote_25 & emit_below);
                                        reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + ((emit_first + emit_slot + _popc_1) * 2))[0] = emit_record;
                                        int _popc_2 = __popc(_vote_25 & emit_below);
                                        unsigned long long base_8 = peer_base0;
                                        if (peer_rank - 2 == 1) {
                                            base_8 = peer_base1;
                                        }
                                        if (peer_rank - 2 == 2) {
                                            base_8 = peer_base2;
                                        }
                                        if (peer_rank - 2 == 3) {
                                            base_8 = peer_base3;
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
                                        long long served_words = (long long)(base_8 - base_0_1) / 4;
                                        reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (served_words + (long long)((emit_first + emit_slot + _popc_2) * 2)))[0] = emit_record;
                                    }
                                    int _popc_3 = __popc(_vote_25);
                                    emit_slot = emit_slot + _popc_3;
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
                : "=l"(l2_range_policy_1) : "l"(QueryWeight), "r"(54525952), "r"(54525952));
            unsigned long long l2_range_policy_2;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_2) : "l"(AbsorbWeight), "r"(3145728), "r"(3145728));
            unsigned long long l2_range_policy_3;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_3) : "l"(KVbWeight), "r"(4194304), "r"(4194304));
            unsigned long long l2_range_policy_4;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_4) : "l"(OWeight), "r"(50331648), "r"(50331648));
            if (bid < 82) {
                for (int page_5 = 1; page_5 < 4; page_5++) {
                    int slot_1 = page_5 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_1) * 8, page_5 / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_1) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)((bid * 12 + page_5) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_1) * 8), "l"(l2_range_policy_0_1) : "memory");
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
                    int slot_2 = page_6 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_2) * 8, page_6 / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_2) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_2 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)((bid * 12 + page_6) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_2) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
            }
            if (bid < 128) {
                for (int page_7 = 0; page_7 < 4; page_7++) {
                    int slot_3 = (12 * (int)(bid < 82) + page_7) % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_3) * 8, (12 * (int)(bid < 82) + page_7) / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_3) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_3 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(QueryWeight) + ((unsigned long long)((bid * 4 + page_7) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_3) * 8), "l"(l2_range_policy_1) : "memory");
                        }
                    }
                }
                int served_3 = peer_rank - 2;
                if (bid >= 0 && bid < 96 && served_3 >= 0 && served_3 < 2) {
                    int served_page = (128 + bid * 3) * 4;
                    for (int extra_1 = 0; extra_1 < 12; extra_1++) {
                        int slot_4 = (12 * (int)(bid < 82) + 4 + extra_1) % 4;
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_wait(ring_empty_addr + (slot_4) * 8, (12 * (int)(bid < 82) + 4 + extra_1) / 4 % 2 ^ 1);
                                mbarrier_arrive_expect_tx(ring_full_addr + (slot_4) * 8, 32768);
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_4 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(QueryWeight) + ((unsigned long long)((served_page + extra_1) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                       "r"(ring_full_addr + (slot_4) * 8), "l"(l2_range_policy_1) : "memory");
                            }
                        }
                    }
                }
                int served_0 = peer_rank - 2;
                int slot_5 = (12 * (int)(bid < 82) + 4 + (int)(bid >= 0 && bid < 96 && served_0 >= 0 && served_0 < 2) * 12) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_5) * 8, (12 * (int)(bid < 82) + 4 + (int)(bid >= 0 && bid < 96 && served_0 >= 0 && served_0 < 2) * 12) / 4 % 2 ^ 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_5) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_5 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(AbsorbWeight) + ((unsigned long long)(bid * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_5) * 8), "l"(l2_range_policy_2) : "memory");
                    }
                }
            }
            {
                if (bid < 128) {
                    int query_14 = bid / 32;
                    int split_15 = bid % 32;
                    int served_4 = peer_rank - 2;
                    int index_sequence_1 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 + (int)(bid >= 0 && bid < 96 && served_4 >= 0 && served_4 < 2) * 12 : ((bid < 82) ? 12 : 0));
                    int first_14 = index_sequence_1 + 1;
                    int last_1 = index_sequence_1 + 2;
                    int position_1 = CurPos[0];
                    int context_2 = position_1 + query_14 + 1;
                    int _min_0 = ((context_2) < (2048) ? (context_2) : (2048));
                    int score_count_1 = _min_0;
                    {
                        int local_key = tid - 256;
                        int index_4 = 4194304;
                        int fresh = 1;
                        int record_index = 0;
                        unsigned int generation = epoch_1 + 1;
                        if (tid < 320) {
                            if (score_count_1 > split_15 * 64 + local_key) {
                                index_4 = split_15 * 64 + local_key;
                                if (context_2 > 2048) {
                                    record_index = (generation % 2 * 4 + (unsigned int)query_14) * 2048 + (unsigned int)(split_15 * 64) + (unsigned int)local_key;
                                    unsigned long long word_7 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index_4 = (int)word_7;
                                    fresh = (int)((unsigned int)(word_7 >> 32) == generation);
                                }
                            }
                            int _vote_1 = __all_sync(0xFFFFFFFF, fresh != 0);
                            if (lane == 0) {
                                id_probe[warp - 8] = (int)(_vote_1 != 0);
                            }
                        }
                        asm volatile("barrier.sync 9, 128;" ::: "memory");
                        if (id_probe[0] == 0 || id_probe[1] == 0) {
                            int lane_0_5 = tid - 256;
                            int owned = (int)(lane_0_5 < 2);
                            int _min_1 = ((lane_0_5) < (1) ? (lane_0_5) : (1));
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
                            int index_4_1 = 276 + _min_2;
                            #pragma unroll 1
                            for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                                int satisfied_1 = 1;
                                if (owned_3 != 0) {
                                    uint32_t _relaxed_ld_1;
                                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Flags + index_4_1) : "memory");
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
                                for (int row_9 = bid * slice_rows + tid - 320; row_9 < end; row_9 += 64) {
                                    #pragma unroll
                                    for (int plane_1 = 0; plane_1 < 4; plane_1++) {
                                        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&KvCache))), "r"((int)(plane_1 * 128)), "r"((int)(((row_9 < 4194304) ? BlockTable[row_9 >> 6] * 64 + row_9 % 64 : 2147483647))) : "memory");
                                    }
                                }
                            }
                        }
                        if (tid < 320) {
                            if (fresh == 0) {
                                for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                                    unsigned long long word_8 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index_4 = (int)word_8;
                                    if ((unsigned int)(word_8 >> 32) == generation) {
                                        break;
                                    }
                                }
                            }
                            indices[local_key] = ((index_4 < 4194304) ? BlockTable[index_4 >> 6] * 64 + index_4 % 64 : 2147483647);
                            int appended = (int)(index_4 >= position_1 && index_4 < position_1 + 4);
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
                            mbarrier_wait(ring_empty_addr + (first_14 % 4) * 8, first_14 / 4 % 2 ^ 1);
                            mbarrier_arrive(ring_full_addr + (first_14 % 4) * 8);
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
                            int lane_0_6 = tid - 256;
                            int pe_offset = lane_0_6 / 8 * 128 + (lane_0_6 % 8 ^ lane_0_6 / 8 % 8) * 16;
                            int pe_async_row0 = indices[lane_0_6 / 8];
                            int pe_async_row1 = indices[lane_0_6 / 8 + 16];
                            int pe_async_row2 = indices[lane_0_6 / 8 + 32];
                            int pe_async_row3 = indices[lane_0_6 / 8 + 48];
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row0 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_6 / 8) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 2048 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row1 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_6 / 8 + 16) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 4096 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row2 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_6 / 8 + 32) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 6144 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row3 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_1 > split_15 * 64 + lane_0_6 / 8 + 48) ? 8 : 0), "l"(0x12F0000000000000ULL));
                        }
                        asm volatile("cp.async.commit_group;");
                    }
                    if (active_1 != 0) {
                        if (elect_sync()) {
                            #pragma unroll 1
                            for (int part_2 = 0; part_2 < 4; part_2++) {
                                int group_10 = warp - 8 + part_2 * 4;
                                if (group_flags[group_10] == 0) {
                                    int row0 = indices[group_10 * 4];
                                    int row1 = indices[group_10 * 4 + 1];
                                    int row2 = indices[group_10 * 4 + 2];
                                    int row3 = indices[group_10 * 4 + 3];
                                    #pragma unroll 1
                                    for (int plane_2 = 0; plane_2 < 4; plane_2++) {
                                        int dst_slot = (first_14 + plane_2 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot * 36864) + (unsigned int)(plane_2 % 4 * 8192) + (unsigned int)(group_10 * 512)), "l"((&KvCache)), "r"(plane_2 * 128), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(ring_full_addr + (last_1 % 4) * 8), "l"(0x12F0000000000000ULL) : "memory");
                                    }
                                }
                            }
                        }
                    }
                    int overlap = (int)(id_probe[0] != 0 && id_probe[1] != 0 && (smem_v4[0] | smem_v4[1]) != 0);
                    if (overlap != 0 && warp == 8) {
                        int lane_0_7 = lane;
                        int owned_1 = (int)(lane_0_7 < 6);
                        int _min_4 = ((lane_0_7) < (1) ? (lane_0_7) : (1));
                        int index_5 = 80 + _min_4;
                        if (lane_0_7 >= 2) {
                            int _min_5 = ((lane_0_7 - 2) < (3) ? (lane_0_7 - 2) : (3));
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
                    int served_5 = peer_rank - 2;
                    int index_sequence_3 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 + (int)(bid >= 0 && bid < 96 && served_5 >= 0 && served_5 < 2) * 12 : ((bid < 82) ? 12 : 0));
                    int first_15 = index_sequence_3 + 1;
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
                            int lane_0_8 = tid - 256;
                            int pe_offset_1 = lane_0_8 / 8 * 128 + (lane_0_8 % 8 ^ lane_0_8 / 8 % 8) * 16;
                            int pe_async_row0_1 = indices[lane_0_8 / 8];
                            int pe_async_row1_1 = indices[lane_0_8 / 8 + 16];
                            int pe_async_row2_1 = indices[lane_0_8 / 8 + 32];
                            int pe_async_row3_1 = indices[lane_0_8 / 8 + 48];
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row0_1 * 576 + 512 + (long long)(lane_0_8 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_8 / 8) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 2048 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row1_1 * 576 + 512 + (long long)(lane_0_8 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_8 / 8 + 16) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 4096 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row2_1 * 576 + 512 + (long long)(lane_0_8 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_8 / 8 + 32) ? 8 : 0), "l"(0x12F0000000000000ULL));
                            asm volatile("cp.async.ca.shared::cta.global.L2::cache_hint [%0], [%1], 8, %2, %3;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 6144 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row3_1 * 576 + 512 + (long long)(lane_0_8 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_8 / 8 + 48) ? 8 : 0), "l"(0x12F0000000000000ULL));
                        }
                    }
                    asm volatile("cp.async.commit_group;");
                    if (active_2 != 0) {
                        if (elect_sync()) {
                            #pragma unroll 1
                            for (int part_3 = 0; part_3 < 4; part_3++) {
                                int group_11 = warp - 8 + part_3 * 4;
                                if (group_flags[group_11] == 1) {
                                    {
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                    }
                                    int row0_1 = indices[group_11 * 4];
                                    int row1_1 = indices[group_11 * 4 + 1];
                                    int row2_1 = indices[group_11 * 4 + 2];
                                    int row3_1 = indices[group_11 * 4 + 3];
                                    #pragma unroll 1
                                    for (int plane_3 = 0; plane_3 < 4; plane_3++) {
                                        int dst_slot_1 = (first_15 + plane_3 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot_1 * 36864) + (unsigned int)(plane_3 % 4 * 8192) + (unsigned int)(group_11 * 512)), "l"((&KvCache)), "r"(plane_3 * 128), "r"(row0_1), "r"(row1_1), "r"(row2_1), "r"(row3_1), "r"(ring_full_addr + (last_2 % 4) * 8), "l"(0x12F0000000000000ULL) : "memory");
                                    }
                                }
                            }
                        }
                    }
                    asm volatile("cp.async.wait_group 0;");
                    if (active_2 != 0) {
                        int lane_0_9 = tid - 256;
                        int pe_offset_2 = lane_0_9 / 8 * 128 + (lane_0_9 % 8 ^ lane_0_9 / 8 % 8) * 16;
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
                            int served_6 = peer_rank - 2;
                            int index_sequence_4 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 + (int)(bid >= 0 && bid < 96 && served_6 >= 0 && served_6 < 2) * 12 : ((bid < 82) ? 12 : 0));
                            int first_16 = index_sequence_4 + 1;
                            int last_3 = index_sequence_4 + 2;
                            mbarrier_wait(ring_empty_addr + (first_16 % 4) * 8, first_16 / 4 % 2);
                            mbarrier_wait(ring_empty_addr + (last_3 % 4) * 8, last_3 / 4 % 2);
                            if (index_sequence_4 > 0) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 1) % 4) * 8, (index_sequence_4 - 1) / 4 % 2);
                            }
                            if (index_sequence_4 > 3) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 4) % 4) * 8, (index_sequence_4 - 4) / 4 % 2);
                            }
                        } else {
                            int served_7 = peer_rank - 2;
                            int prelude = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 + (int)(bid >= 0 && bid < 96 && served_7 >= 0 && served_7 < 2) * 12 : ((bid < 82) ? 12 : 0));
                            #pragma unroll
                            for (int slot_6 = 0; slot_6 < 4; slot_6++) {
                                if (prelude > slot_6) {
                                    int last_use = prelude - 1 - (prelude - 1 - slot_6) % 4;
                                    mbarrier_wait(ring_empty_addr + (slot_6) * 8, last_use / 4 % 2);
                                }
                            }
                        }
                        if (bid < 128) {
                            mbarrier_arrive_expect_tx(tail_full_addr, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(KVbWeight) + ((unsigned long long)(bid * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(tail_full_addr), "l"(l2_range_policy_3) : "memory");
                        }
                    }
                }
                if (bid < 128 && bid % 32 < 32) {
                    int lane_0_10 = tid - 256;
                    int owned_2 = (int)(lane_0_10 < 32);
                    int _min_18 = ((lane_0_10) < (31) ? (lane_0_10) : (31));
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
                        if (bid % 32 < 32) {
                            mbarrier_wait(merge_loaded_addr, 0);
                        }
                        for (int page_8 = 0; page_8 < 5; page_8++) {
                            int o_offset = (bid * 16 + page_8) * 24576;
                            mbarrier_arrive_expect_tx(tail_full_addr + (1 + page_8) * 8, 24576);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(32768 + (page_8 - 5 * (page_8 / 5)) * 24576 + (page_8 - 5 * (page_8 / 5)) / 4 * 49408)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)o_offset * (unsigned long long)1))), "r"((uint32_t)(24576)),
                                   "r"(tail_full_addr + (1 + page_8) * 8), "l"(l2_range_policy_4) : "memory");
                        }
                    }
                }
                int lane_0_11 = tid - 256;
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
                    int item_52 = lane_0_11;
                    unsigned int incoming[3];
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    if (lane_0_11 < 96) {
                        #pragma unroll 1
                        for (int _poll_8 = 0; _poll_8 < 1; _poll_8 += 0) {
                            uint32_t _sysv_ld_0[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_9) + (item_52 / 24 * 24576 + item_52 / 8 % 3 * 8192 + parity_3 * 4096 + bid * 32 + item_52 % 8 * 4)) : "memory");
                            unsigned int stale_4 = 0;
                            stale_4 = stale_4 | _sysv_ld_0[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_4 = stale_4 | _sysv_ld_0[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_4 = stale_4 | _sysv_ld_0[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_4 = stale_4 | _sysv_ld_0[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            if (stale_4 == 0) {
                                incoming[0] = _sysv_ld_0[0] & 16777215 | _sysv_ld_0[1] << 24;
                                incoming[1] = _sysv_ld_0[1] >> 8 & 65535 | _sysv_ld_0[2] << 16;
                                incoming[2] = _sysv_ld_0[2] >> 16 & 255 | _sysv_ld_0[3] << 8;
                                break;
                            }
                        }
                    }
                    int item_0 = lane_0_11;
                    if (item_0 < 96) {
                        int word_9 = item_0 / 8 * 24 + item_0 % 8 * 3;
                        #pragma unroll
                        for (int pair_15 = 0; pair_15 < 3; pair_15++) {
                            received_words[word_9 + pair_15] = incoming[pair_15];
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

