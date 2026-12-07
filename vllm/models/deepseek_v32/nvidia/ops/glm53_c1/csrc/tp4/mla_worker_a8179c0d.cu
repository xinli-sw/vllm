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
#define SMEM_SMEM_V22_OFF 183296
#define SMEM_SMEM_V22_STAGE_BYTES 8192
#define SMEM_SMEM_V22_STRIDE 8192
#define SMEM_SMEM_V23_OFF 12288
#define SMEM_SMEM_V23_STAGE_BYTES 1664
#define SMEM_SMEM_V23_STRIDE 1664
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
    unsigned long long* smem_v22 = reinterpret_cast<unsigned long long*>(smem_raw + 183296);
    const int smem_v22_addr = smem + 183296;
    unsigned int* smem_v23 = reinterpret_cast<unsigned int*>(smem_raw + 12288);
    const int smem_v23_addr = smem + 12288;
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
            asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
            unsigned int epoch = 0;
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            epoch = epoch_slot[0];
            unsigned int tag = epoch + 1 & 32767 | 32768;
            if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 >= 128 && bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 132) {
                unsigned int generation = epoch + 1;
                int token = bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 - 128;
                int position = CurPos[0];
                if (tid < ((1) ? 128 : 256)) {
                    int parity = (int)(generation % 2);
                    int offset = 393344 + ((parity * 4 + token) * 288 + tid) * 8;
                    unsigned long long base = peer_base0;
                    if (peer_rank == 1) {
                        base = peer_base1;
                    }
                    if (peer_rank == 2) {
                        base = peer_base2;
                    }
                    if (peer_rank == 3) {
                        base = peer_base3;
                    }
                    unsigned long long staged_word = 0;
                    for (int _poll = 0; _poll < 1; _poll += 0) {
                        staged_word = reinterpret_cast<volatile unsigned long long*>(base + (unsigned long long)offset)[0];
                        if ((unsigned int)(staged_word >> 32) == generation) {
                            break;
                        }
                    }
                    unsigned int kv_word = (unsigned int)staged_word;
                    reinterpret_cast<unsigned int*>(KVCachePtr + ((long long)BlockTable[position + token >> 6] * 18432 + (long long)((position + token) % 64 * 288 + tid * 2)))[0] = kv_word;
                }
                if (token < 2) {
                    if (tid >= 128 && tid < 192) {
                        int pe_token = (tid - 128) / 16;
                        int pe_word_index = token * 16 + (tid - 128) % 16;
                        int parity_1 = (int)(generation % 2);
                        int offset_1 = 393344 + ((parity_1 * 4 + pe_token) * 288 + (256 + pe_word_index)) * 8;
                        unsigned long long base_1 = peer_base0;
                        if (peer_rank == 1) {
                            base_1 = peer_base1;
                        }
                        if (peer_rank == 2) {
                            base_1 = peer_base2;
                        }
                        if (peer_rank == 3) {
                            base_1 = peer_base3;
                        }
                        unsigned long long staged_word_1 = 0;
                        for (int _poll_1 = 0; _poll_1 < 1; _poll_1 += 0) {
                            staged_word_1 = reinterpret_cast<volatile unsigned long long*>(base_1 + (unsigned long long)offset_1)[0];
                            if ((unsigned int)(staged_word_1 >> 32) == generation) {
                                break;
                            }
                        }
                        unsigned int pe_word = (unsigned int)staged_word_1;
                        uint16_t _e4m3x2_f32_0;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(__uint_as_float(pe_word & 4294901760u)), "f"(__uint_as_float(pe_word << 16)));
                        reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(PECache) + ((long long)BlockTable[position + pe_token >> 6] * 36864 + (long long)((position + pe_token) % 64 * 576 + 512 + pe_word_index * 2)))[0] = _e4m3x2_f32_0;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (148 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4)))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
                if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 130) {
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (80 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) - 128))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                }
            }
            if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                {
                    int query = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 32;
                    int _min_20 = ((CurPos[0] + query + 1) < (2048) ? (CurPos[0] + query + 1) : (2048));
                    if (_min_20 > (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 * 64) {
                        unsigned long long base_2 = peer_base0;
                        if (peer_rank == 1) {
                            base_2 = peer_base1;
                        }
                        if (peer_rank == 2) {
                            base_2 = peer_base2;
                        }
                        if (peer_rank == 3) {
                            base_2 = peer_base3;
                        }
                        unsigned int tag_high = tag << 16;
                        {
                            #pragma unroll 1
                            for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                                int chunk = tid;
                                int pushed = query * 8192 + chunk * 8;
                                if (chunk >= 1024) {
                                    pushed = 32768 + query * 1024 + (chunk - 1024) * 8;
                                }
                                int first = pushed;
                                uint32_t _sysv_ld_14[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_14[0]), "=r"(_sysv_ld_14[1]), "=r"(_sysv_ld_14[2]), "=r"(_sysv_ld_14[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + first) : "memory");
                                uint32_t _sysv_ld_15[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_15[0]), "=r"(_sysv_ld_15[1]), "=r"(_sysv_ld_15[2]), "=r"(_sysv_ld_15[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + (first + 4)) : "memory");
                                int chunk_0 = tid + 256;
                                if (chunk_0 >= 1152) {
                                    chunk_0 = tid;
                                }
                                int pushed_1 = query * 8192 + chunk_0 * 8;
                                if (chunk_0 >= 1024) {
                                    pushed_1 = 32768 + query * 1024 + (chunk_0 - 1024) * 8;
                                }
                                int first_2 = pushed_1;
                                uint32_t _sysv_ld_16[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_16[0]), "=r"(_sysv_ld_16[1]), "=r"(_sysv_ld_16[2]), "=r"(_sysv_ld_16[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + first_2) : "memory");
                                uint32_t _sysv_ld_17[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_17[0]), "=r"(_sysv_ld_17[1]), "=r"(_sysv_ld_17[2]), "=r"(_sysv_ld_17[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + (first_2 + 4)) : "memory");
                                int chunk_3 = tid + 512;
                                if (chunk_3 >= 1152) {
                                    chunk_3 = tid;
                                }
                                int pushed_4 = query * 8192 + chunk_3 * 8;
                                if (chunk_3 >= 1024) {
                                    pushed_4 = 32768 + query * 1024 + (chunk_3 - 1024) * 8;
                                }
                                int first_5 = pushed_4;
                                uint32_t _sysv_ld_18[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_18[0]), "=r"(_sysv_ld_18[1]), "=r"(_sysv_ld_18[2]), "=r"(_sysv_ld_18[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + first_5) : "memory");
                                uint32_t _sysv_ld_19[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_19[0]), "=r"(_sysv_ld_19[1]), "=r"(_sysv_ld_19[2]), "=r"(_sysv_ld_19[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + (first_5 + 4)) : "memory");
                                int chunk_6 = tid + 768;
                                if (chunk_6 >= 1152) {
                                    chunk_6 = tid;
                                }
                                int pushed_7 = query * 8192 + chunk_6 * 8;
                                if (chunk_6 >= 1024) {
                                    pushed_7 = 32768 + query * 1024 + (chunk_6 - 1024) * 8;
                                }
                                int first_8 = pushed_7;
                                uint32_t _sysv_ld_20[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_20[0]), "=r"(_sysv_ld_20[1]), "=r"(_sysv_ld_20[2]), "=r"(_sysv_ld_20[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + first_8) : "memory");
                                uint32_t _sysv_ld_21[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_21[0]), "=r"(_sysv_ld_21[1]), "=r"(_sysv_ld_21[2]), "=r"(_sysv_ld_21[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + (first_8 + 4)) : "memory");
                                int chunk_9 = tid + 1024;
                                if (chunk_9 >= 1152) {
                                    chunk_9 = tid;
                                }
                                int pushed_10 = query * 8192 + chunk_9 * 8;
                                if (chunk_9 >= 1024) {
                                    pushed_10 = 32768 + query * 1024 + (chunk_9 - 1024) * 8;
                                }
                                int first_11 = pushed_10;
                                uint32_t _sysv_ld_22[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_22[0]), "=r"(_sysv_ld_22[1]), "=r"(_sysv_ld_22[2]), "=r"(_sysv_ld_22[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + first_11) : "memory");
                                uint32_t _sysv_ld_23[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_23[0]), "=r"(_sysv_ld_23[1]), "=r"(_sysv_ld_23[2]), "=r"(_sysv_ld_23[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)411776) + (first_11 + 4)) : "memory");
                                unsigned int stale = 0;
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
                                    if (chunk_1 < 1152) {
                                        if (chunk_1 < 1024) {
                                            int head = chunk_1 / 64;
                                            int group = chunk_1 % 64 / 2 * 16;
                                            int half = chunk_1 % 2 * 8;
                                            uint32_t _prmt_b32_40;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_40) : "r"(_sysv_ld_14[0]), "r"(_sysv_ld_14[1]));
                                            uint32_t _prmt_b32_41;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_41) : "r"(_sysv_ld_15[0]), "r"(_sysv_ld_15[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group / 64 * 2048 + head * 128 + (group % 64 * 2 ^ head % 8 * 16) + half)), "r"(_prmt_b32_40), "r"(_prmt_b32_41) : "memory");
                                            uint32_t _prmt_b32_42;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_42) : "r"(_sysv_ld_14[2]), "r"(_sysv_ld_14[3]));
                                            uint32_t _prmt_b32_43;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_43) : "r"(_sysv_ld_15[2]), "r"(_sysv_ld_15[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group + 8) / 64 * 2048 + head * 128 + ((group + 8) % 64 * 2 ^ head % 8 * 16) + half)), "r"(_prmt_b32_42), "r"(_prmt_b32_43) : "memory");
                                        }
                                        if (chunk_1 >= 1024) {
                                            int head_1 = chunk_1 / 64;
                                            int col = chunk_1 % 64 * 8;
                                            int offset_2 = col / 64 * 2048 + head_1 * 128 + (col % 64 * 2 ^ head_1 % 8 * 16);
                                            if (chunk_1 >= 1024) {
                                                int lane_0 = chunk_1 - 1024;
                                                offset_2 = 16384 + lane_0 / 8 * 128 + (lane_0 % 8 ^ lane_0 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_44;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_44) : "r"(_sysv_ld_14[0]), "r"(_sysv_ld_14[1]));
                                            uint32_t _prmt_b32_45;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_45) : "r"(_sysv_ld_14[2]), "r"(_sysv_ld_14[3]));
                                            uint32_t _prmt_b32_46;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_46) : "r"(_sysv_ld_15[0]), "r"(_sysv_ld_15[1]));
                                            uint32_t _prmt_b32_47;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_47) : "r"(_sysv_ld_15[2]), "r"(_sysv_ld_15[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_2), "r"(_prmt_b32_44), "r"(_prmt_b32_45), "r"(_prmt_b32_46), "r"(_prmt_b32_47) : "memory");
                                        }
                                    }
                                    int chunk_2 = tid + 256;
                                    if (chunk_2 < 1152) {
                                        if (chunk_2 < 1024) {
                                            int head_2 = chunk_2 / 64;
                                            int group_1 = chunk_2 % 64 / 2 * 16;
                                            int half_1 = chunk_2 % 2 * 8;
                                            uint32_t _prmt_b32_48;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_48) : "r"(_sysv_ld_16[0]), "r"(_sysv_ld_16[1]));
                                            uint32_t _prmt_b32_49;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_49) : "r"(_sysv_ld_17[0]), "r"(_sysv_ld_17[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_1 / 64 * 2048 + head_2 * 128 + (group_1 % 64 * 2 ^ head_2 % 8 * 16) + half_1)), "r"(_prmt_b32_48), "r"(_prmt_b32_49) : "memory");
                                            uint32_t _prmt_b32_50;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_50) : "r"(_sysv_ld_16[2]), "r"(_sysv_ld_16[3]));
                                            uint32_t _prmt_b32_51;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_51) : "r"(_sysv_ld_17[2]), "r"(_sysv_ld_17[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_1 + 8) / 64 * 2048 + head_2 * 128 + ((group_1 + 8) % 64 * 2 ^ head_2 % 8 * 16) + half_1)), "r"(_prmt_b32_50), "r"(_prmt_b32_51) : "memory");
                                        }
                                        if (chunk_2 >= 1024) {
                                            int head_3 = chunk_2 / 64;
                                            int col_1 = chunk_2 % 64 * 8;
                                            int offset_3 = col_1 / 64 * 2048 + head_3 * 128 + (col_1 % 64 * 2 ^ head_3 % 8 * 16);
                                            if (chunk_2 >= 1024) {
                                                int lane_0_1 = chunk_2 - 1024;
                                                offset_3 = 16384 + lane_0_1 / 8 * 128 + (lane_0_1 % 8 ^ lane_0_1 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_52;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_52) : "r"(_sysv_ld_16[0]), "r"(_sysv_ld_16[1]));
                                            uint32_t _prmt_b32_53;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_53) : "r"(_sysv_ld_16[2]), "r"(_sysv_ld_16[3]));
                                            uint32_t _prmt_b32_54;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_54) : "r"(_sysv_ld_17[0]), "r"(_sysv_ld_17[1]));
                                            uint32_t _prmt_b32_55;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_55) : "r"(_sysv_ld_17[2]), "r"(_sysv_ld_17[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_3), "r"(_prmt_b32_52), "r"(_prmt_b32_53), "r"(_prmt_b32_54), "r"(_prmt_b32_55) : "memory");
                                        }
                                    }
                                    int chunk_4 = tid + 512;
                                    if (chunk_4 < 1152) {
                                        if (chunk_4 < 1024) {
                                            int head_4 = chunk_4 / 64;
                                            int group_2 = chunk_4 % 64 / 2 * 16;
                                            int half_2 = chunk_4 % 2 * 8;
                                            uint32_t _prmt_b32_56;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_56) : "r"(_sysv_ld_18[0]), "r"(_sysv_ld_18[1]));
                                            uint32_t _prmt_b32_57;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_57) : "r"(_sysv_ld_19[0]), "r"(_sysv_ld_19[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_2 / 64 * 2048 + head_4 * 128 + (group_2 % 64 * 2 ^ head_4 % 8 * 16) + half_2)), "r"(_prmt_b32_56), "r"(_prmt_b32_57) : "memory");
                                            uint32_t _prmt_b32_58;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_58) : "r"(_sysv_ld_18[2]), "r"(_sysv_ld_18[3]));
                                            uint32_t _prmt_b32_59;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_59) : "r"(_sysv_ld_19[2]), "r"(_sysv_ld_19[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_2 + 8) / 64 * 2048 + head_4 * 128 + ((group_2 + 8) % 64 * 2 ^ head_4 % 8 * 16) + half_2)), "r"(_prmt_b32_58), "r"(_prmt_b32_59) : "memory");
                                        }
                                        if (chunk_4 >= 1024) {
                                            int head_5 = chunk_4 / 64;
                                            int col_2 = chunk_4 % 64 * 8;
                                            int offset_4 = col_2 / 64 * 2048 + head_5 * 128 + (col_2 % 64 * 2 ^ head_5 % 8 * 16);
                                            if (chunk_4 >= 1024) {
                                                int lane_0_2 = chunk_4 - 1024;
                                                offset_4 = 16384 + lane_0_2 / 8 * 128 + (lane_0_2 % 8 ^ lane_0_2 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_60;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_60) : "r"(_sysv_ld_18[0]), "r"(_sysv_ld_18[1]));
                                            uint32_t _prmt_b32_61;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_61) : "r"(_sysv_ld_18[2]), "r"(_sysv_ld_18[3]));
                                            uint32_t _prmt_b32_62;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_62) : "r"(_sysv_ld_19[0]), "r"(_sysv_ld_19[1]));
                                            uint32_t _prmt_b32_63;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_63) : "r"(_sysv_ld_19[2]), "r"(_sysv_ld_19[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_4), "r"(_prmt_b32_60), "r"(_prmt_b32_61), "r"(_prmt_b32_62), "r"(_prmt_b32_63) : "memory");
                                        }
                                    }
                                    int chunk_5 = tid + 768;
                                    if (chunk_5 < 1152) {
                                        if (chunk_5 < 1024) {
                                            int head_6 = chunk_5 / 64;
                                            int group_3 = chunk_5 % 64 / 2 * 16;
                                            int half_3 = chunk_5 % 2 * 8;
                                            uint32_t _prmt_b32_64;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_64) : "r"(_sysv_ld_20[0]), "r"(_sysv_ld_20[1]));
                                            uint32_t _prmt_b32_65;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_65) : "r"(_sysv_ld_21[0]), "r"(_sysv_ld_21[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_3 / 64 * 2048 + head_6 * 128 + (group_3 % 64 * 2 ^ head_6 % 8 * 16) + half_3)), "r"(_prmt_b32_64), "r"(_prmt_b32_65) : "memory");
                                            uint32_t _prmt_b32_66;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_66) : "r"(_sysv_ld_20[2]), "r"(_sysv_ld_20[3]));
                                            uint32_t _prmt_b32_67;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_67) : "r"(_sysv_ld_21[2]), "r"(_sysv_ld_21[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_3 + 8) / 64 * 2048 + head_6 * 128 + ((group_3 + 8) % 64 * 2 ^ head_6 % 8 * 16) + half_3)), "r"(_prmt_b32_66), "r"(_prmt_b32_67) : "memory");
                                        }
                                        if (chunk_5 >= 1024) {
                                            int head_7 = chunk_5 / 64;
                                            int col_3 = chunk_5 % 64 * 8;
                                            int offset_5 = col_3 / 64 * 2048 + head_7 * 128 + (col_3 % 64 * 2 ^ head_7 % 8 * 16);
                                            if (chunk_5 >= 1024) {
                                                int lane_0_3 = chunk_5 - 1024;
                                                offset_5 = 16384 + lane_0_3 / 8 * 128 + (lane_0_3 % 8 ^ lane_0_3 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_68;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_68) : "r"(_sysv_ld_20[0]), "r"(_sysv_ld_20[1]));
                                            uint32_t _prmt_b32_69;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_69) : "r"(_sysv_ld_20[2]), "r"(_sysv_ld_20[3]));
                                            uint32_t _prmt_b32_70;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_70) : "r"(_sysv_ld_21[0]), "r"(_sysv_ld_21[1]));
                                            uint32_t _prmt_b32_71;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_71) : "r"(_sysv_ld_21[2]), "r"(_sysv_ld_21[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_5), "r"(_prmt_b32_68), "r"(_prmt_b32_69), "r"(_prmt_b32_70), "r"(_prmt_b32_71) : "memory");
                                        }
                                    }
                                    int chunk_7 = tid + 1024;
                                    if (chunk_7 < 1152) {
                                        if (chunk_7 < 1024) {
                                            int head_8 = chunk_7 / 64;
                                            int group_4 = chunk_7 % 64 / 2 * 16;
                                            int half_4 = chunk_7 % 2 * 8;
                                            uint32_t _prmt_b32_72;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_72) : "r"(_sysv_ld_22[0]), "r"(_sysv_ld_22[1]));
                                            uint32_t _prmt_b32_73;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_73) : "r"(_sysv_ld_23[0]), "r"(_sysv_ld_23[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_4 / 64 * 2048 + head_8 * 128 + (group_4 % 64 * 2 ^ head_8 % 8 * 16) + half_4)), "r"(_prmt_b32_72), "r"(_prmt_b32_73) : "memory");
                                            uint32_t _prmt_b32_74;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_74) : "r"(_sysv_ld_22[2]), "r"(_sysv_ld_22[3]));
                                            uint32_t _prmt_b32_75;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_75) : "r"(_sysv_ld_23[2]), "r"(_sysv_ld_23[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_4 + 8) / 64 * 2048 + head_8 * 128 + ((group_4 + 8) % 64 * 2 ^ head_8 % 8 * 16) + half_4)), "r"(_prmt_b32_74), "r"(_prmt_b32_75) : "memory");
                                        }
                                        if (chunk_7 >= 1024) {
                                            int head_9 = chunk_7 / 64;
                                            int col_4 = chunk_7 % 64 * 8;
                                            int offset_6 = col_4 / 64 * 2048 + head_9 * 128 + (col_4 % 64 * 2 ^ head_9 % 8 * 16);
                                            if (chunk_7 >= 1024) {
                                                int lane_0_4 = chunk_7 - 1024;
                                                offset_6 = 16384 + lane_0_4 / 8 * 128 + (lane_0_4 % 8 ^ lane_0_4 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_76;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_76) : "r"(_sysv_ld_22[0]), "r"(_sysv_ld_22[1]));
                                            uint32_t _prmt_b32_77;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_77) : "r"(_sysv_ld_22[2]), "r"(_sysv_ld_22[3]));
                                            uint32_t _prmt_b32_78;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_78) : "r"(_sysv_ld_23[0]), "r"(_sysv_ld_23[1]));
                                            uint32_t _prmt_b32_79;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_79) : "r"(_sysv_ld_23[2]), "r"(_sysv_ld_23[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_6), "r"(_prmt_b32_76), "r"(_prmt_b32_77), "r"(_prmt_b32_78), "r"(_prmt_b32_79) : "memory");
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    int query_0 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 32;
                    int split = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32;
                    int context = CurPos[0] + query_0 + 1;
                    int _min_21 = ((context) < (2048) ? (context) : (2048));
                    int score_count = _min_21;
                    int split_count = (score_count + 64 - 1) / 64;
                    int active = (int)(split < split_count);
                    int index_sequence = 0;
                    int first_1 = index_sequence + 1;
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
                            int row = lane % 16;
                            int col_5 = frag * 16 + lane / 16 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(q_page[frag * 4]), "=r"(q_page[frag * 4 + 1]), "=r"(q_page[frag * 4 + 2]), "=r"(q_page[frag * 4 + 3])
                                : "r"(ring_addr - 16384 + 180224 + (unsigned int)(row * 128) + (unsigned int)(col_5 * 2 ^ (row & 7) << 4))
                                : "memory");
                            int col_0 = frag * 16 + lane / 8 % 2 * 8;
                            int row_1 = key_base + lane % 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                                : "=r"(k_page[frag * 2]), "=r"(k_page[frag * 2 + 1])
                                : "r"(ring_addr - 16384 + 182272 + (unsigned int)(row_1 * 128) + (unsigned int)(col_0 * 2 ^ (row_1 & 7) << 4))
                                : "memory");
                        }
                        #pragma unroll
                        for (int frag_1 = 0; frag_1 < 4; frag_1++) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=f"(scores[0]), "=f"(scores[1]), "=f"(scores[2]), "=f"(scores[3])
                                : "r"((q_page + frag_1 * 4)[0]), "r"((q_page + frag_1 * 4)[1]), "r"((q_page + frag_1 * 4)[2]), "r"((q_page + frag_1 * 4)[3]), "r"((k_page + frag_1 * 2)[0]), "r"((k_page + frag_1 * 2)[1]), "f"(((frag_1 == 0) ? 0.0f : scores[0])), "f"(((frag_1 == 0) ? 0.0f : scores[1])), "f"(((frag_1 == 0) ? 0.0f : scores[2])), "f"(((frag_1 == 0) ? 0.0f : scores[3])));
                        }
                        mbarrier_wait(ring_full_addr + (first_1 % 4) * 8, first_1 / 4 % 2);
                        mbarrier_wait(ring_full_addr + (last % 4) * 8, last / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        unsigned int k_words[4];
                        #pragma unroll
                        for (int block = 0; block < 4; block++) {
                            #pragma unroll
                            for (int half_5 = 0; half_5 < 2; half_5++) {
                                int row_2 = key_base + lane % 8;
                                int unit = half_5 * 4 + lane / 8;
                                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                    : "=r"(k_words[0]), "=r"(k_words[1]), "=r"(k_words[2]), "=r"(k_words[3])
                                    : "r"(ring_addr + (unsigned int)(first_1 % 4 * 36864) + (unsigned int)(block * 8192) + (unsigned int)(row_2 * 128) + (unsigned int)(unit * 16 ^ (row_2 & 7) << 4))
                                    : "memory");
                                #pragma unroll
                                for (int chunk_8 = 0; chunk_8 < 4; chunk_8++) {
                                    int row_0 = lane % 16;
                                    int col_6 = (block * 8 + half_5 * 4 + chunk_8) % 4 * 16 + lane / 16 * 8;
                                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                        : "=r"(q_page[chunk_8 * 4]), "=r"(q_page[chunk_8 * 4 + 1]), "=r"(q_page[chunk_8 * 4 + 2]), "=r"(q_page[chunk_8 * 4 + 3])
                                        : "r"(ring_addr - 16384 + 163840 + (unsigned int)((block * 8 + half_5 * 4 + chunk_8) / 4 * 2048) + (unsigned int)(row_0 * 128) + (unsigned int)(col_6 * 2 ^ (row_0 & 7) << 4))
                                        : "memory");
                                    uint32_t _bf16x2_from_e4m3x2_32;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_32) : "h"((uint16_t)k_words[chunk_8]));
                                    k_page[chunk_8 * 2] = _bf16x2_from_e4m3x2_32;
                                    uint32_t _bf16x2_from_e4m3x2_33;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_33) : "h"((uint16_t)(k_words[chunk_8] >> 16)));
                                    k_page[chunk_8 * 2 + 1] = _bf16x2_from_e4m3x2_33;
                                }
                                #pragma unroll
                                for (int chunk_10 = 0; chunk_10 < 4; chunk_10++) {
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                        : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                                        : "r"((q_page + chunk_10 * 4)[0]), "r"((q_page + chunk_10 * 4)[1]), "r"((q_page + chunk_10 * 4)[2]), "r"((q_page + chunk_10 * 4)[3]), "r"((k_page + chunk_10 * 2)[0]), "r"((k_page + chunk_10 * 2)[1]));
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
                        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, max_lo, 1);
                        float _max_2 = max_noftz(max_lo, _shfl_xor_0);
                        max_lo = _max_2;
                        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, max_hi, 1);
                        float _max_3 = max_noftz(max_hi, _shfl_xor_1);
                        max_hi = _max_3;
                        float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, max_lo, 2);
                        float _max_4 = max_noftz(max_lo, _shfl_xor_2);
                        max_lo = _max_4;
                        float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, max_hi, 2);
                        float _max_5 = max_noftz(max_hi, _shfl_xor_3);
                        max_hi = _max_5;
                        if (quad == 0) {
                            asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(pairs_addr + (unsigned int)((warp * 16 + 2 * head_lo) * 4)), "f"(max_lo), "f"(max_hi) : "memory");
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float head_max[2];
                        head_max[0] = -3.4028234663852886e+38f;
                        head_max[1] = -3.4028234663852886e+38f;
                        #pragma unroll
                        for (int warp_1 = 0; warp_1 < 8; warp_1++) {
                            float _pairs_reg_0[2];
                            {
                                const float* _smem_ptr = reinterpret_cast<const float*>(pairs);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _pairs_reg_0[_lr] = _smem_ptr[(warp_1 * 16 + 2 * head_lo) + _lr];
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
                        float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, sum_lo, 1);
                        sum_lo = sum_lo + _shfl_xor_4;
                        float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, sum_hi, 1);
                        sum_hi = sum_hi + _shfl_xor_5;
                        float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, sum_lo, 2);
                        sum_lo = sum_lo + _shfl_xor_6;
                        float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, sum_hi, 2);
                        sum_hi = sum_hi + _shfl_xor_7;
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
                        for (int warp_2 = 0; warp_2 < 8; warp_2++) {
                            float _pairs_reg_1[2];
                            {
                                const float* _smem_ptr = reinterpret_cast<const float*>(pairs);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _pairs_reg_1[_lr] = _smem_ptr[(warp_2 * 16 + 2 * head_lo) + _lr];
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
                                int row_3 = key_frag * 16 + lane % 16;
                                asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0, %1}, [%2];\n"
                                    : "=r"(v_words[0]), "=r"(v_words[1])
                                    : "r"(ring_addr + (unsigned int)(first_1 % 4 * 36864) + (unsigned int)(block_1 * 8192) + (unsigned int)(row_3 * 128) + (unsigned int)(warp * 16 ^ (row_3 & 7) << 4))
                                    : "memory");
                                #pragma unroll
                                for (int tile = 0; tile < 2; tile++) {
                                    uint32_t _bf16x2_from_e4m3x2_34;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_34) : "h"((uint16_t)v_words[tile]));
                                    v_frag[0] = _bf16x2_from_e4m3x2_34;
                                    uint32_t _bf16x2_from_e4m3x2_35;
                                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_35) : "h"((uint16_t)(v_words[tile] >> 16)));
                                    v_frag[1] = _bf16x2_from_e4m3x2_35;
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
                                float _fma_0 = __fmaf_rn(head_max[half_6], 0.09016843885183334f, _log2_0);
                                head_lse[half_6] = _fma_0;
                            }
                        }
                        int partial_base = (query_0 * 32 + split) * 16 * 512;
                        #pragma unroll
                        for (int plane = 0; plane < 8; plane++) {
                            #pragma unroll
                            for (int half_7 = 0; half_7 < 2; half_7++) {
                                int head_10 = head_lo + 8 * half_7;
                                int dim = plane * 64 + warp * 8 + 2 * quad;
                                dim = plane / 2 * 128 + warp * 16 + plane % 2 * 8 + 2 * quad;
                                if (head_10 < 16) {
                                    float normalized[2];
                                    normalized[0] = output[plane * 4 + 2 * half_7] * head_inverse[half_7];
                                    normalized[1] = output[plane * 4 + (2 * half_7 + 1)] * head_inverse[half_7];
                                    {
                                        float2 _v2 = make_float2(normalized[0 + 0], normalized[0 + 1]);
                                        *reinterpret_cast<float2*>(PartialO + partial_base + head_10 * 512 + dim) = _v2;
                                    }
                                }
                            }
                        }
                        if (warp == 0 && quad == 0) {
                            #pragma unroll
                            for (int half_8 = 0; half_8 < 2; half_8++) {
                                int head_11 = head_lo + 8 * half_8;
                                if (head_11 < 16) {
                                    PartialLSE[(query_0 * 32 + split) * 16 + head_11] = head_lse[half_8];
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (296 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4)))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                    int index_sequence_1 = 0;
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_1 + 1) % 4) * 8);
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_1 + 2) % 4) * 8);
                }
                if ((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 < 32) {
                    {
                        asm volatile("barrier.sync 11, 384;" ::: "memory");
                        int query_1 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 32;
                        int head_12 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 % 16;
                        int context_1 = CurPos[0] + query_1 + 1;
                        int _min_24 = ((context_1) < (2048) ? (context_1) : (2048));
                        int split_count_1 = (_min_24 + 64 - 1) / 64;
                        int dims = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 / 16 * 256 + tid % 64 * 4;
                        int split_base = tid / 128 * 16;
                        float loaded[64];
                        if (tid % 128 < 64) {
                            int _min_25 = ((split_base) < (split_count_1 - 1) ? (split_base) : (split_count_1 - 1));
                            int split_1 = _min_25;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_1) * 16 + head_12) * 512 + dims);
                                loaded[0 + 0] = _v4.x;
                                loaded[0 + 1] = _v4.y;
                                loaded[0 + 2] = _v4.z;
                                loaded[0 + 3] = _v4.w;
                            }
                            int _min_26 = ((split_base + 1) < (split_count_1 - 1) ? (split_base + 1) : (split_count_1 - 1));
                            int split_0 = _min_26;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_0) * 16 + head_12) * 512 + dims);
                                loaded[4 + 0] = _v4.x;
                                loaded[4 + 1] = _v4.y;
                                loaded[4 + 2] = _v4.z;
                                loaded[4 + 3] = _v4.w;
                            }
                            int _min_27 = ((split_base + 2) < (split_count_1 - 1) ? (split_base + 2) : (split_count_1 - 1));
                            int split_1_1 = _min_27;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_1_1) * 16 + head_12) * 512 + dims);
                                loaded[8 + 0] = _v4.x;
                                loaded[8 + 1] = _v4.y;
                                loaded[8 + 2] = _v4.z;
                                loaded[8 + 3] = _v4.w;
                            }
                            int _min_28 = ((split_base + 3) < (split_count_1 - 1) ? (split_base + 3) : (split_count_1 - 1));
                            int split_2 = _min_28;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_2) * 16 + head_12) * 512 + dims);
                                loaded[12 + 0] = _v4.x;
                                loaded[12 + 1] = _v4.y;
                                loaded[12 + 2] = _v4.z;
                                loaded[12 + 3] = _v4.w;
                            }
                            int _min_29 = ((split_base + 4) < (split_count_1 - 1) ? (split_base + 4) : (split_count_1 - 1));
                            int split_3 = _min_29;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_3) * 16 + head_12) * 512 + dims);
                                loaded[16 + 0] = _v4.x;
                                loaded[16 + 1] = _v4.y;
                                loaded[16 + 2] = _v4.z;
                                loaded[16 + 3] = _v4.w;
                            }
                            int _min_30 = ((split_base + 5) < (split_count_1 - 1) ? (split_base + 5) : (split_count_1 - 1));
                            int split_4 = _min_30;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_4) * 16 + head_12) * 512 + dims);
                                loaded[20 + 0] = _v4.x;
                                loaded[20 + 1] = _v4.y;
                                loaded[20 + 2] = _v4.z;
                                loaded[20 + 3] = _v4.w;
                            }
                            int _min_31 = ((split_base + 6) < (split_count_1 - 1) ? (split_base + 6) : (split_count_1 - 1));
                            int split_5 = _min_31;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_5) * 16 + head_12) * 512 + dims);
                                loaded[24 + 0] = _v4.x;
                                loaded[24 + 1] = _v4.y;
                                loaded[24 + 2] = _v4.z;
                                loaded[24 + 3] = _v4.w;
                            }
                            int _min_32 = ((split_base + 7) < (split_count_1 - 1) ? (split_base + 7) : (split_count_1 - 1));
                            int split_6 = _min_32;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_6) * 16 + head_12) * 512 + dims);
                                loaded[28 + 0] = _v4.x;
                                loaded[28 + 1] = _v4.y;
                                loaded[28 + 2] = _v4.z;
                                loaded[28 + 3] = _v4.w;
                            }
                            int _min_33 = ((split_base + 8) < (split_count_1 - 1) ? (split_base + 8) : (split_count_1 - 1));
                            int split_7 = _min_33;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_7) * 16 + head_12) * 512 + dims);
                                loaded[32 + 0] = _v4.x;
                                loaded[32 + 1] = _v4.y;
                                loaded[32 + 2] = _v4.z;
                                loaded[32 + 3] = _v4.w;
                            }
                            int _min_34 = ((split_base + 9) < (split_count_1 - 1) ? (split_base + 9) : (split_count_1 - 1));
                            int split_8 = _min_34;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_8) * 16 + head_12) * 512 + dims);
                                loaded[36 + 0] = _v4.x;
                                loaded[36 + 1] = _v4.y;
                                loaded[36 + 2] = _v4.z;
                                loaded[36 + 3] = _v4.w;
                            }
                            int _min_35 = ((split_base + 10) < (split_count_1 - 1) ? (split_base + 10) : (split_count_1 - 1));
                            int split_9 = _min_35;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_9) * 16 + head_12) * 512 + dims);
                                loaded[40 + 0] = _v4.x;
                                loaded[40 + 1] = _v4.y;
                                loaded[40 + 2] = _v4.z;
                                loaded[40 + 3] = _v4.w;
                            }
                            int _min_36 = ((split_base + 11) < (split_count_1 - 1) ? (split_base + 11) : (split_count_1 - 1));
                            int split_10 = _min_36;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_10) * 16 + head_12) * 512 + dims);
                                loaded[44 + 0] = _v4.x;
                                loaded[44 + 1] = _v4.y;
                                loaded[44 + 2] = _v4.z;
                                loaded[44 + 3] = _v4.w;
                            }
                            int _min_37 = ((split_base + 12) < (split_count_1 - 1) ? (split_base + 12) : (split_count_1 - 1));
                            int split_11 = _min_37;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_11) * 16 + head_12) * 512 + dims);
                                loaded[48 + 0] = _v4.x;
                                loaded[48 + 1] = _v4.y;
                                loaded[48 + 2] = _v4.z;
                                loaded[48 + 3] = _v4.w;
                            }
                            int _min_38 = ((split_base + 13) < (split_count_1 - 1) ? (split_base + 13) : (split_count_1 - 1));
                            int split_12 = _min_38;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_12) * 16 + head_12) * 512 + dims);
                                loaded[52 + 0] = _v4.x;
                                loaded[52 + 1] = _v4.y;
                                loaded[52 + 2] = _v4.z;
                                loaded[52 + 3] = _v4.w;
                            }
                            int _min_39 = ((split_base + 14) < (split_count_1 - 1) ? (split_base + 14) : (split_count_1 - 1));
                            int split_13 = _min_39;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_13) * 16 + head_12) * 512 + dims);
                                loaded[56 + 0] = _v4.x;
                                loaded[56 + 1] = _v4.y;
                                loaded[56 + 2] = _v4.z;
                                loaded[56 + 3] = _v4.w;
                            }
                            int _min_40 = ((split_base + 15) < (split_count_1 - 1) ? (split_base + 15) : (split_count_1 - 1));
                            int split_14 = _min_40;
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(PartialO + ((query_1 * 32 + split_14) * 16 + head_12) * 512 + dims);
                                loaded[60 + 0] = _v4.x;
                                loaded[60 + 1] = _v4.y;
                                loaded[60 + 2] = _v4.z;
                                loaded[60 + 3] = _v4.w;
                            }
                        }
                        if (warp == 0) {
                            float lse = -3.4028234663852886e+38f;
                            if (split_count_1 > lane) {
                                lse = PartialLSE[(query_1 * 32 + lane) * 16 + head_12];
                            }
                            float maximum = lse;
                            #pragma unroll
                            for (int step = 0; step < 5; step++) {
                                float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, maximum, 16 >> step);
                                float _max_16 = max_noftz(maximum, _shfl_xor_16);
                                maximum = _max_16;
                            }
                            float _exp2_2 = approx_exp2_noftz(lse - maximum);
                            float mass = _exp2_2;
                            float total = mass;
                            #pragma unroll
                            for (int step_1 = 0; step_1 < 5; step_1++) {
                                float _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, total, 16 >> step_1);
                                total = total + _shfl_xor_17;
                            }
                            float _log2_2;
                            asm volatile("lg2.approx.f32 %0, %1;" : "=f"(_log2_2) : "f"(total));
                            float global_lse = maximum + _log2_2;
                            float weight_out = 0.0f;
                            if (split_count_1 > lane) {
                                float _exp2_3 = approx_exp2_noftz(lse - global_lse);
                                weight_out = _exp2_3;
                            }
                            merge_weights[lane] = weight_out;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float value[4];
                        #pragma unroll
                        for (int item = 0; item < 4; item++) {
                            value[item] = 0.0f;
                        }
                        if (tid % 128 < 64) {
                            float weight = merge_weights[split_base];
                            #pragma unroll
                            for (int item_1 = 0; item_1 < 4; item_1++) {
                                float _fma_2 = __fmaf_rn((loaded + 0)[item_1], weight, value[item_1]);
                                value[item_1] = _fma_2;
                            }
                            float weight_0 = merge_weights[split_base + 1];
                            #pragma unroll
                            for (int item_2 = 0; item_2 < 4; item_2++) {
                                float _fma_3 = __fmaf_rn((loaded + 4)[item_2], weight_0, value[item_2]);
                                value[item_2] = _fma_3;
                            }
                            float weight_1 = merge_weights[split_base + 2];
                            #pragma unroll
                            for (int item_3 = 0; item_3 < 4; item_3++) {
                                float _fma_4 = __fmaf_rn((loaded + 8)[item_3], weight_1, value[item_3]);
                                value[item_3] = _fma_4;
                            }
                            float weight_2 = merge_weights[split_base + 3];
                            #pragma unroll
                            for (int item_4 = 0; item_4 < 4; item_4++) {
                                float _fma_5 = __fmaf_rn((loaded + 12)[item_4], weight_2, value[item_4]);
                                value[item_4] = _fma_5;
                            }
                            float weight_3 = merge_weights[split_base + 4];
                            #pragma unroll
                            for (int item_5 = 0; item_5 < 4; item_5++) {
                                float _fma_6 = __fmaf_rn((loaded + 16)[item_5], weight_3, value[item_5]);
                                value[item_5] = _fma_6;
                            }
                            float weight_4 = merge_weights[split_base + 5];
                            #pragma unroll
                            for (int item_6 = 0; item_6 < 4; item_6++) {
                                float _fma_7 = __fmaf_rn((loaded + 20)[item_6], weight_4, value[item_6]);
                                value[item_6] = _fma_7;
                            }
                            float weight_5 = merge_weights[split_base + 6];
                            #pragma unroll
                            for (int item_7 = 0; item_7 < 4; item_7++) {
                                float _fma_8 = __fmaf_rn((loaded + 24)[item_7], weight_5, value[item_7]);
                                value[item_7] = _fma_8;
                            }
                            float weight_6 = merge_weights[split_base + 7];
                            #pragma unroll
                            for (int item_8 = 0; item_8 < 4; item_8++) {
                                float _fma_9 = __fmaf_rn((loaded + 28)[item_8], weight_6, value[item_8]);
                                value[item_8] = _fma_9;
                            }
                            float weight_7 = merge_weights[split_base + 8];
                            #pragma unroll
                            for (int item_9 = 0; item_9 < 4; item_9++) {
                                float _fma_10 = __fmaf_rn((loaded + 32)[item_9], weight_7, value[item_9]);
                                value[item_9] = _fma_10;
                            }
                            float weight_8 = merge_weights[split_base + 9];
                            #pragma unroll
                            for (int item_10 = 0; item_10 < 4; item_10++) {
                                float _fma_11 = __fmaf_rn((loaded + 36)[item_10], weight_8, value[item_10]);
                                value[item_10] = _fma_11;
                            }
                            float weight_9 = merge_weights[split_base + 10];
                            #pragma unroll
                            for (int item_11 = 0; item_11 < 4; item_11++) {
                                float _fma_12 = __fmaf_rn((loaded + 40)[item_11], weight_9, value[item_11]);
                                value[item_11] = _fma_12;
                            }
                            float weight_10 = merge_weights[split_base + 11];
                            #pragma unroll
                            for (int item_12 = 0; item_12 < 4; item_12++) {
                                float _fma_13 = __fmaf_rn((loaded + 44)[item_12], weight_10, value[item_12]);
                                value[item_12] = _fma_13;
                            }
                            float weight_11 = merge_weights[split_base + 12];
                            #pragma unroll
                            for (int item_13 = 0; item_13 < 4; item_13++) {
                                float _fma_14 = __fmaf_rn((loaded + 48)[item_13], weight_11, value[item_13]);
                                value[item_13] = _fma_14;
                            }
                            float weight_12 = merge_weights[split_base + 13];
                            #pragma unroll
                            for (int item_14 = 0; item_14 < 4; item_14++) {
                                float _fma_15 = __fmaf_rn((loaded + 52)[item_14], weight_12, value[item_14]);
                                value[item_14] = _fma_15;
                            }
                            float weight_13 = merge_weights[split_base + 14];
                            #pragma unroll
                            for (int item_15 = 0; item_15 < 4; item_15++) {
                                float _fma_16 = __fmaf_rn((loaded + 56)[item_15], weight_13, value[item_15]);
                                value[item_15] = _fma_16;
                            }
                            float weight_14 = merge_weights[split_base + 15];
                            #pragma unroll
                            for (int item_16 = 0; item_16 < 4; item_16++) {
                                float _fma_17 = __fmaf_rn((loaded + 60)[item_16], weight_14, value[item_16]);
                                value[item_16] = _fma_17;
                            }
                        }
                        if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 >= 128) {
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(merge_loaded_addr);
                        }
                        if (tid >= 128) {
                            #pragma unroll
                            for (int item_17 = 0; item_17 < 4; item_17++) {
                                scratch[(tid - 128) * 4 + item_17] = value[item_17];
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 64) {
                            #pragma unroll
                            for (int item_18 = 0; item_18 < 4; item_18++) {
                                value[item_18] = value[item_18] + scratch[tid * 4 + item_18];
                            }
                            unsigned int words[4];
                            #pragma unroll
                            for (int item_19 = 0; item_19 < 4; item_19++) {
                                __nv_bfloat162 _bf16x2_0 = __float22bfloat162_rn(make_float2(value[item_19], 0.0f));
                                unsigned int low = __as_u32(_bf16x2_0) & 65535;
                                words[item_19] = low | tag << 16;
                            }
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(Handoff + (59392 + (query_1 * 16 + head_12) * 512 + dims)), "r"((words)[0]), "r"((words)[1]), "r"((words)[2]), "r"((words)[3]) : "memory");
                        }
                    }
                }
            }
            if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                    int head_13 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 8;
                    {
                        unsigned int tag_high_1 = tag << 16;
                        {
                            #pragma unroll 1
                            for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                                int chunk_11 = tid;
                                int first_3 = 59392 + chunk_11 / 64 * 8192 + head_13 * 512 + chunk_11 % 64 * 8;
                                uint32_t _sysv_ld_46[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_46[0]), "=r"(_sysv_ld_46[1]), "=r"(_sysv_ld_46[2]), "=r"(_sysv_ld_46[3]) : "l"(Handoff + first_3) : "memory");
                                uint32_t _sysv_ld_47[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_47[0]), "=r"(_sysv_ld_47[1]), "=r"(_sysv_ld_47[2]), "=r"(_sysv_ld_47[3]) : "l"(Handoff + (first_3 + 4)) : "memory");
                                unsigned int stale_1 = 0;
                                stale_1 = stale_1 | _sysv_ld_46[0] & 4294901760u ^ tag_high_1 | _sysv_ld_47[0] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_46[1] & 4294901760u ^ tag_high_1 | _sysv_ld_47[1] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_46[2] & 4294901760u ^ tag_high_1 | _sysv_ld_47[2] & 4294901760u ^ tag_high_1;
                                stale_1 = stale_1 | _sysv_ld_46[3] & 4294901760u ^ tag_high_1 | _sysv_ld_47[3] & 4294901760u ^ tag_high_1;
                                if (stale_1 == 0) {
                                    int chunk_0_1 = tid;
                                    if (chunk_0_1 < 256) {
                                        uint32_t _prmt_b32_164;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_164) : "r"(_sysv_ld_46[0]), "r"(_sysv_ld_46[1]));
                                        uint32_t _prmt_b32_165;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_165) : "r"(_sysv_ld_46[2]), "r"(_sysv_ld_46[3]));
                                        uint32_t _prmt_b32_166;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_166) : "r"(_sysv_ld_47[0]), "r"(_sysv_ld_47[1]));
                                        uint32_t _prmt_b32_167;
                                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_167) : "r"(_sysv_ld_47[2]), "r"(_sysv_ld_47[3]));
                                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(chunk_0_1 / 64 * 1040 + 2 * (chunk_0_1 % 64 * 8))), "r"(_prmt_b32_164), "r"(_prmt_b32_165), "r"(_prmt_b32_166), "r"(_prmt_b32_167) : "memory");
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if ((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 < 32) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(merge_loaded_addr);
                    }
                    float accum[12];
                    #pragma unroll
                    for (int m = 0; m < 2; m++) {
                        #pragma unroll
                        for (int item_20 = 0; item_20 < 4; item_20++) {
                            accum[m * 4 + item_20] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int page = 0; page < 1; page++) {
                        mbarrier_wait(tail_full_addr + (page) * 8, 0);
                        if (page == 0) {
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int region = ((page == 0) ? 0 : 32768 + (page - 1 - 5 * ((page - 1) / 5)) * 24576 + (page - 1 - 5 * ((page - 1) / 5)) / 4 * 49408);
                        int slot_words = region / 4;
                        unsigned int b_even[2];
                        unsigned int b_odd[2];
                        int k0 = page * 512 + warp * 64;
                        unsigned int _ring_u32_reg_0[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_0[_lr] = _smem_ptr[(slot_words + warp * 4 * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_1[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_1[_lr] = _smem_ptr[(slot_words + (32 + warp * 4) * 128 + lane * 4) + _lr];
                        }
                        unsigned int pair_even[4];
                        unsigned int pair_odd[4];
                        int token_1 = lane % 4;
                        int column = k0 + lane / 8 * 8;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(pair_even[0]), "=r"(pair_even[1]), "=r"(pair_even[2]), "=r"(pair_even[3])
                            : "r"(act_norm_words_addr + (unsigned int)((token_1 * 260 + column / 2) * 4))
                            : "memory");
                        unsigned int _ring_u32_reg_2[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_2[_lr] = _smem_ptr[(slot_words + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_3[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_3[_lr] = _smem_ptr[(slot_words + (32 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                        }
                        {
                            int token_0 = lane % 4;
                            int column_1 = k0 + 32 + lane / 8 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(pair_odd[0]), "=r"(pair_odd[1]), "=r"(pair_odd[2]), "=r"(pair_odd[3])
                                : "r"(act_norm_words_addr + (unsigned int)((token_0 * 260 + column_1 / 2) * 4))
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
                                _ring_u32_reg_4[_lr] = _smem_ptr[(slot_words + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_5[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_5[_lr] = _smem_ptr[(slot_words + (32 + warp * 4 + 2) * 128 + lane * 4) + _lr];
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
                                _ring_u32_reg_6[_lr] = _smem_ptr[(slot_words + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_7[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_7[_lr] = _smem_ptr[(slot_words + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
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
                                _ring_u32_reg_8[_lr] = _smem_ptr[(slot_words + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_9[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_9[_lr] = _smem_ptr[(slot_words + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                            : "r"(_ring_u32_reg_6[0]), "r"(_ring_u32_reg_6[1]), "r"(_ring_u32_reg_6[2]), "r"(_ring_u32_reg_6[3]), "r"(pair_odd[2]), "r"(pair_odd[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                            : "r"(_ring_u32_reg_7[0]), "r"(_ring_u32_reg_7[1]), "r"(_ring_u32_reg_7[2]), "r"(_ring_u32_reg_7[3]), "r"(pair_odd[2]), "r"(pair_odd[(2) + 1]));
                    }
                    int group_5 = lane / 4;
                    int lane_pair = lane % 4;
                    if (lane_pair * 2 < 4) {
                        #pragma unroll
                        for (int m_1 = 0; m_1 < 2; m_1++) {
                            int row_4 = m_1 * 16 + group_5;
                            int base_3 = warp * 129 + lane_pair * 2 * 32 + row_4;
                            scratch[base_3] = accum[m_1 * 4];
                            scratch[base_3 + 8] = accum[m_1 * 4 + 2];
                            if (lane_pair * 2 + 1 < 4) {
                                scratch[base_3 + 32] = accum[m_1 * 4 + 1];
                                scratch[base_3 + 32 + 8] = accum[m_1 * 4 + 3];
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 128) {
                        float value_1 = scratch[tid];
                        #pragma unroll
                        for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                            value_1 = value_1 + scratch[warp_3 * 129 + tid];
                        }
                        __nv_bfloat162 _bf16x2_5 = __float22bfloat162_rn(make_float2(value_1, 0.0f));
                        unsigned int low_1 = __as_u32(_bf16x2_5) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (92160 + tid / 32 * 4096 + head_13 * 256 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 8 * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_1 | tag << 16)) : "memory");
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                }
                unsigned int tag_high_2 = tag << 16;
                unsigned int o_pending[8];
                int o_token = lane / 8;
                int o_first = 92160 + o_token * 4096 + (lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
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
                float accum_1[12];
                #pragma unroll
                for (int m_2 = 0; m_2 < 3; m_2++) {
                    #pragma unroll
                    for (int item_21 = 0; item_21 < 4; item_21++) {
                        accum_1[m_2 * 4 + item_21] = 0.0f;
                    }
                }
                for (int page_1 = 0; page_1 < 16; page_1++) {
                    mbarrier_wait(tail_full_addr + (1 + page_1) * 8, 0);
                    if (page_1 % 2 == 0) {
                        int o_pair = page_1 / 2;
                        #pragma unroll 1
                        for (int _poll_4 = 0; _poll_4 < 1; _poll_4 += 0) {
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
                            int o_first_0 = 92160 + o_token * 4096 + (o_pair * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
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
                        uint32_t _prmt_b32_168;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_168) : "r"(o_pending[0]), "r"(o_pending[1]));
                        uint32_t _prmt_b32_169;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_169) : "r"(o_pending[2]), "r"(o_pending[3]));
                        uint32_t _prmt_b32_170;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_170) : "r"(o_pending[4]), "r"(o_pending[5]));
                        uint32_t _prmt_b32_171;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_171) : "r"(o_pending[6]), "r"(o_pending[7]));
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_norm_addr + (unsigned int)(o_token * 8208 + 2 * (o_pair * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8))), "r"(_prmt_b32_168), "r"(_prmt_b32_169), "r"(_prmt_b32_170), "r"(_prmt_b32_171) : "memory");
                        __syncwarp();
                        if (page_1 == 0) {
                        }
                        if (o_pair + 1 < 8) {
                            int o_first_0_1 = 92160 + o_token * 4096 + ((o_pair + 1) * 512 + lane % 8 / 4 * 256 + warp * 32 + lane % 4 * 8);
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
                    if (page_1 == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region_1 = 32768 + (page_1 - 5 * (page_1 / 5)) * 24576 + (page_1 - 5 * (page_1 / 5)) / 4 * 49408;
                    int slot_words_1 = region_1 / 4;
                    unsigned int b_even_1[2];
                    unsigned int b_odd_1[2];
                    int k0_1 = page_1 * 256 + warp * 32;
                    unsigned int _ring_u32_reg_10[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_10[_lr] = _smem_ptr[(slot_words_1 + warp * 2 * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_11[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_11[_lr] = _smem_ptr[(slot_words_1 + (16 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_12[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_12[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even_1[4];
                    unsigned int pair_odd_1[4];
                    int token_2 = lane % 4;
                    int column_2 = k0_1 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even_1[0]), "=r"(pair_even_1[1]), "=r"(pair_even_1[2]), "=r"(pair_even_1[3])
                        : "r"(act_norm_words_addr + (unsigned int)((token_2 * 2052 + column_2 / 2) * 4))
                        : "memory");
                    unsigned int _ring_u32_reg_13[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_13[_lr] = _smem_ptr[(slot_words_1 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_14[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_14[_lr] = _smem_ptr[(slot_words_1 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_15[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_15[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_10[0]), "r"(_ring_u32_reg_10[1]), "r"(_ring_u32_reg_10[2]), "r"(_ring_u32_reg_10[3]), "r"(pair_even_1[0]), "r"(pair_even_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_11[0]), "r"(_ring_u32_reg_11[1]), "r"(_ring_u32_reg_11[2]), "r"(_ring_u32_reg_11[3]), "r"(pair_even_1[0]), "r"(pair_even_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[8]), "+f"(accum_1[(8) + 1]), "+f"(accum_1[(8) + 2]), "+f"(accum_1[(8) + 3])
                        : "r"(_ring_u32_reg_12[0]), "r"(_ring_u32_reg_12[1]), "r"(_ring_u32_reg_12[2]), "r"(_ring_u32_reg_12[3]), "r"(pair_even_1[0]), "r"(pair_even_1[1]));
                    unsigned int _ring_u32_reg_16[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_16[_lr] = _smem_ptr[(slot_words_1 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_17[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_17[_lr] = _smem_ptr[(slot_words_1 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_18[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_18[_lr] = _smem_ptr[(slot_words_1 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_13[0]), "r"(_ring_u32_reg_13[1]), "r"(_ring_u32_reg_13[2]), "r"(_ring_u32_reg_13[3]), "r"(pair_even_1[2]), "r"(pair_even_1[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_14[0]), "r"(_ring_u32_reg_14[1]), "r"(_ring_u32_reg_14[2]), "r"(_ring_u32_reg_14[3]), "r"(pair_even_1[2]), "r"(pair_even_1[(2) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[8]), "+f"(accum_1[(8) + 1]), "+f"(accum_1[(8) + 2]), "+f"(accum_1[(8) + 3])
                        : "r"(_ring_u32_reg_15[0]), "r"(_ring_u32_reg_15[1]), "r"(_ring_u32_reg_15[2]), "r"(_ring_u32_reg_15[3]), "r"(pair_even_1[2]), "r"(pair_even_1[(2) + 1]));
                    if (page_1 < 11) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                mbarrier_arrive_expect_tx(tail_full_addr + (6 + page_1) * 8, 24576);
                                cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(32768 + (5 + page_1 - 5 * ((5 + page_1) / 5)) * 24576 + (5 + page_1 - 5 * ((5 + page_1) / 5)) / 4 * 49408), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)(((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 16 + 5 + page_1) * 24576) * (unsigned long long)1)), 24576, tail_full_addr + (6 + page_1) * 8);
                            }
                        }
                    }
                }
                int group_6 = lane / 4;
                int lane_pair_1 = lane % 4;
                if (lane_pair_1 * 2 < 4) {
                    #pragma unroll
                    for (int m_3 = 0; m_3 < 3; m_3++) {
                        int row_5 = m_3 * 16 + group_6;
                        int base_4 = warp * 193 + lane_pair_1 * 2 * 48 + row_5;
                        scratch[base_4] = accum_1[m_3 * 4];
                        scratch[base_4 + 8] = accum_1[m_3 * 4 + 2];
                        if (lane_pair_1 * 2 + 1 < 4) {
                            scratch[base_4 + 48] = accum_1[m_3 * 4 + 1];
                            scratch[base_4 + 48 + 8] = accum_1[m_3 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 192) {
                    float value_2 = scratch[tid];
                    #pragma unroll
                    for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                        value_2 = value_2 + scratch[warp_4 * 193 + tid];
                    }
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(value_2);
                    local_o[tid / 48 * 48 + tid % 48] = _cvt_bf16_0;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high_0 = (128 | epoch + 1 & 127) << 24;
                int parity_2 = (int)((epoch + 1) % 2);
                if (tid < 96) {
                    int token_3 = tid / 24;
                    int packed_peer = tid / 8 % 3;
                    int chunk_12 = tid % 8;
                    token_3 = lane / 8;
                    packed_peer = warp;
                    chunk_12 = lane % 8;
                    int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                    int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                    unsigned int _local_o_words_reg_0[3];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 3; _lr++)
                            _local_o_words_reg_0[_lr] = _smem_ptr[(token_3 * 24 + chunk_12 * 3) + _lr];
                    }
                    unsigned int words_1[4];
                    words_1[0] = _local_o_words_reg_0[0] & 16777215 | tag_high_0;
                    words_1[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high_0;
                    words_1[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high_0;
                    words_1[3] = _local_o_words_reg_0[2] >> 8 | tag_high_0;
                    int first_4 = token_3 * 24576 + source_slot * 8192 + parity_2 * 4096 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 32 + chunk_12 * 4;
                    unsigned long long base_5 = peer_base0;
                    if (destination == 1) {
                        base_5 = peer_base1;
                    }
                    if (destination == 2) {
                        base_5 = peer_base2;
                    }
                    if (destination == 3) {
                        base_5 = peer_base3;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_5 + (unsigned long long)(first_4 * 4))), "r"((words_1)[0]), "r"((words_1)[1]), "r"((words_1)[2]), "r"((words_1)[3]) : "memory");
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int query_2 = warp / 2;
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp % 2 == 0 && lane < 12 && query_2 < 4) {
                    float sums[4];
                    #pragma unroll
                    for (int word = 0; word < 4; word++) {
                        sums[word] = 0.0f;
                    }
                    int own_rank = (int)(0 == peer_rank);
                    int above_rank = (int)(peer_rank < 0);
                    int pair_word = own_rank * (query_2 * 24 + lane * 2) + (1 - own_rank) * (128 + query_2 * 3 * 24 + (-above_rank) * 24 + lane * 2);
                    unsigned int _smem_v23_reg_0[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v23);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v23_reg_0[_lr] = _smem_ptr[(pair_word) + _lr];
                    }
                    int own_rank_0 = (int)(1 == peer_rank);
                    int above_rank_1 = (int)(peer_rank < 1);
                    int pair_word_2 = own_rank_0 * (query_2 * 24 + lane * 2) + (1 - own_rank_0) * (128 + query_2 * 3 * 24 + (1 - above_rank_1) * 24 + lane * 2);
                    unsigned int _smem_v23_reg_1[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v23);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v23_reg_1[_lr] = _smem_ptr[(pair_word_2) + _lr];
                    }
                    int own_rank_3 = (int)(2 == peer_rank);
                    int above_rank_4 = (int)(peer_rank < 2);
                    int pair_word_5 = own_rank_3 * (query_2 * 24 + lane * 2) + (1 - own_rank_3) * (128 + query_2 * 3 * 24 + (2 - above_rank_4) * 24 + lane * 2);
                    unsigned int _smem_v23_reg_2[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v23);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v23_reg_2[_lr] = _smem_ptr[(pair_word_5) + _lr];
                    }
                    int own_rank_6 = (int)(3 == peer_rank);
                    int above_rank_7 = (int)(peer_rank < 3);
                    int pair_word_8 = own_rank_6 * (query_2 * 24 + lane * 2) + (1 - own_rank_6) * (128 + query_2 * 3 * 24 + (3 - above_rank_7) * 24 + lane * 2);
                    unsigned int _smem_v23_reg_3[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(smem_v23);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _smem_v23_reg_3[_lr] = _smem_ptr[(pair_word_8) + _lr];
                    }
                    float _smem_v23_reg_0_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v23_reg_0_f32[_pair * 2])[0]), "=f"((&_smem_v23_reg_0_f32[_pair * 2])[1])
                            : "r"(_smem_v23_reg_0[_pair]));
                    }
                    #pragma unroll
                    for (int word_1 = 0; word_1 < 4; word_1++) {
                        sums[word_1] = sums[word_1] + _smem_v23_reg_0_f32[word_1];
                    }
                    float _smem_v23_reg_1_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v23_reg_1_f32[_pair * 2])[0]), "=f"((&_smem_v23_reg_1_f32[_pair * 2])[1])
                            : "r"(_smem_v23_reg_1[_pair]));
                    }
                    #pragma unroll
                    for (int word_2 = 0; word_2 < 4; word_2++) {
                        sums[word_2] = sums[word_2] + _smem_v23_reg_1_f32[word_2];
                    }
                    float _smem_v23_reg_2_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v23_reg_2_f32[_pair * 2])[0]), "=f"((&_smem_v23_reg_2_f32[_pair * 2])[1])
                            : "r"(_smem_v23_reg_2[_pair]));
                    }
                    #pragma unroll
                    for (int word_3 = 0; word_3 < 4; word_3++) {
                        sums[word_3] = sums[word_3] + _smem_v23_reg_2_f32[word_3];
                    }
                    float _smem_v23_reg_3_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_smem_v23_reg_3_f32[_pair * 2])[0]), "=f"((&_smem_v23_reg_3_f32[_pair * 2])[1])
                            : "r"(_smem_v23_reg_3[_pair]));
                    }
                    #pragma unroll
                    for (int word_4 = 0; word_4 < 4; word_4++) {
                        sums[word_4] = sums[word_4] + _smem_v23_reg_3_f32[word_4];
                    }
                    unsigned int reduced_pair[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                        reduced_pair[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)((query_2 * 24 + lane * 2) * 4)), "r"(reduced_pair[0]), "r"(reduced_pair[1]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    #pragma unroll
                    for (int token_4 = 0; token_4 < 4; token_4++) {
                        Final[token_4 * 6144 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 48 + tid] = (float)local_o[token_4 * 48 + tid] + (float)residual[token_4 * 48 + tid];
                    }
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            unsigned long long l2_range_policy_0;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_0) : "l"(InputWeight), "r"(32243712), "r"(32243712));
            unsigned long long l2_range_policy_1;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_1) : "l"(QueryWeight), "r"(16777216), "r"(16777216));
            unsigned long long l2_range_policy_2;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_2) : "l"(AbsorbWeight), "r"(3145728), "r"(3145728));
            unsigned long long l2_range_policy_3;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_3) : "l"(KVbWeight), "r"(4194304), "r"(4194304));
            unsigned long long l2_range_policy_4;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_4) : "l"(OWeight), "r"(50331648), "r"(50331648));
            if (warp == 9) {
                if (elect_sync()) {
                    unsigned int _atomic_old_0 = atomicAdd(FullEpoch, 1);
                    unsigned int ticket = _atomic_old_0;
                    epoch_slot[0] = ticket / 148;
                }
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            {
                if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                    int query_3 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 32;
                    int split_15 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32;
                    int index_sequence_2 = 0;
                    int first_6 = index_sequence_2 + 1;
                    int last_1 = index_sequence_2 + 2;
                    int position_1 = CurPos[0];
                    int context_2 = position_1 + query_3 + 1;
                    int _min_0 = ((context_2) < (2048) ? (context_2) : (2048));
                    int score_count_1 = _min_0;
                    {
                        int local_key = tid - 256;
                        int index = 4194304;
                        int fresh = 1;
                        int record_index = 0;
                        unsigned int generation_1 = epoch_1 + 1;
                        if (tid < 320) {
                            if (score_count_1 > split_15 * 64 + local_key) {
                                index = split_15 * 64 + local_key;
                                if (context_2 > 2048) {
                                    record_index = (generation_1 % 2 * 4 + (unsigned int)query_3) * 2048 + (unsigned int)(split_15 * 64) + (unsigned int)local_key;
                                    unsigned long long word_5 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index = (int)word_5;
                                    fresh = (int)((unsigned int)(word_5 >> 32) == generation_1);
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
                            int index_1 = 80 + _min_1;
                            #pragma unroll 1
                            for (int poll = 0; poll < 1; poll += 0) {
                                int satisfied = 1;
                                if (owned != 0) {
                                    uint32_t _relaxed_ld_0;
                                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Flags + index_1) : "memory");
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
                                int _min_3 = ((rows) < ((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 + 1) * slice_rows) ? (rows) : ((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 + 1) * slice_rows));
                                int end = _min_3;
                                for (int row_6 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * slice_rows + tid - 320; row_6 < end; row_6 += 64) {
                                    #pragma unroll
                                    for (int plane_1 = 0; plane_1 < 4; plane_1++) {
                                        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&KvCache))), "r"((int)(plane_1 * 128)), "r"((int)(((row_6 < 4194304) ? BlockTable[row_6 >> 6] * 64 + row_6 % 64 : 2147483647))) : "memory");
                                    }
                                }
                            }
                        }
                        if (tid < 320) {
                            if (fresh == 0) {
                                for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                                    unsigned long long word_6 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index = (int)word_6;
                                    if ((unsigned int)(word_6 >> 32) == generation_1) {
                                        break;
                                    }
                                }
                            }
                            indices[local_key] = ((index < 4194304) ? BlockTable[index >> 6] * 64 + index % 64 : 2147483647);
                            int appended = (int)(index >= position_1 && index < position_1 + 4);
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
                            mbarrier_wait(ring_empty_addr + (first_6 % 4) * 8, first_6 / 4 % 2 ^ 1);
                            mbarrier_arrive(ring_full_addr + (first_6 % 4) * 8);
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
                            for (int part = 0; part < 4; part++) {
                                int group_7 = warp - 8 + part * 4;
                                if (group_flags[group_7] == 0) {
                                    int row0 = indices[group_7 * 4];
                                    int row1 = indices[group_7 * 4 + 1];
                                    int row2 = indices[group_7 * 4 + 2];
                                    int row3 = indices[group_7 * 4 + 3];
                                    #pragma unroll 1
                                    for (int plane_2 = 0; plane_2 < 4; plane_2++) {
                                        int dst_slot = (first_6 + plane_2 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot * 36864) + (unsigned int)(plane_2 % 4 * 8192) + (unsigned int)(group_7 * 512)), "l"((&KvCache)), "r"(plane_2 * 128), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(ring_full_addr + (last_1 % 4) * 8), "l"(0x12F0000000000000ULL) : "memory");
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
                        int index_2 = 80 + _min_4;
                        if (lane_0_7 >= 2) {
                            int _min_5 = ((lane_0_7 - 2) < (3) ? (lane_0_7 - 2) : (3));
                            index_2 = 276 + _min_5;
                        }
                        #pragma unroll 1
                        for (int poll_3 = 0; poll_3 < 1; poll_3 += 0) {
                            int satisfied_2 = 1;
                            if (owned_1 != 0) {
                                uint32_t _relaxed_ld_2;
                                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Flags + index_2) : "memory");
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
                if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                    int query_4 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 32;
                    int split_16 = (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32;
                    int index_sequence_3 = 0;
                    int first_7 = index_sequence_3 + 1;
                    int last_2 = index_sequence_3 + 2;
                    int _min_6 = ((CurPos[0] + query_4 + 1) < (2048) ? (CurPos[0] + query_4 + 1) : (2048));
                    int score_count_2 = _min_6;
                    int active_2 = (int)(score_count_2 > split_16 * 64);
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    int pe_staged = 0;
                    {
                        pe_staged = (int)(id_probe[0] == 0 || id_probe[1] == 0);
                    }
                    if (pe_staged == 0) {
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
                            for (int part_1 = 0; part_1 < 4; part_1++) {
                                int group_8 = warp - 8 + part_1 * 4;
                                if (group_flags[group_8] == 1) {
                                    {
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                    }
                                    int row0_1 = indices[group_8 * 4];
                                    int row1_1 = indices[group_8 * 4 + 1];
                                    int row2_1 = indices[group_8 * 4 + 2];
                                    int row3_1 = indices[group_8 * 4 + 3];
                                    #pragma unroll 1
                                    for (int plane_3 = 0; plane_3 < 4; plane_3++) {
                                        int dst_slot_1 = (first_7 + plane_3 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot_1 * 36864) + (unsigned int)(plane_3 % 4 * 8192) + (unsigned int)(group_8 * 512)), "l"((&KvCache)), "r"(plane_3 * 128), "r"(row0_1), "r"(row1_1), "r"(row2_1), "r"(row3_1), "r"(ring_full_addr + (last_2 % 4) * 8), "l"(0x12F0000000000000ULL) : "memory");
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
                        unsigned long long pe_async_e4m3_0 = smem_v22[(pe_offset_2 + 8) / 8];
                        unsigned long long pe_async_e4m3_1 = smem_v22[(pe_offset_2 + 2048 + 8) / 8];
                        unsigned long long pe_async_e4m3_2 = smem_v22[(pe_offset_2 + 4096 + 8) / 8];
                        unsigned long long pe_async_e4m3_3 = smem_v22[(pe_offset_2 + 6144 + 8) / 8];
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
            if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                if (warp == 8) {
                    if (elect_sync()) {
                        if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                            int index_sequence_4 = 0;
                            int first_9 = index_sequence_4 + 1;
                            int last_3 = index_sequence_4 + 2;
                            mbarrier_wait(ring_empty_addr + (first_9 % 4) * 8, first_9 / 4 % 2);
                            mbarrier_wait(ring_empty_addr + (last_3 % 4) * 8, last_3 / 4 % 2);
                            if (index_sequence_4 > 0) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 1) % 4) * 8, (index_sequence_4 - 1) / 4 % 2);
                            }
                            if (index_sequence_4 > 3) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 4) % 4) * 8, (index_sequence_4 - 4) / 4 % 2);
                            }
                        } else {
                            int prelude = 0;
                            #pragma unroll
                            for (int slot = 0; slot < 4; slot++) {
                                if (prelude > slot) {
                                    int last_use = prelude - 1 - (prelude - 1 - slot) % 4;
                                    mbarrier_wait(ring_empty_addr + (slot) * 8, last_use / 4 % 2);
                                }
                            }
                        }
                        if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128) {
                            mbarrier_arrive_expect_tx(tail_full_addr, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(KVbWeight) + ((unsigned long long)((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(tail_full_addr), "l"(l2_range_policy_3) : "memory");
                        }
                    }
                }
                if (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4 < 128 && (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 < 32) {
                    int lane_0_10 = tid - 256;
                    int owned_2 = (int)(lane_0_10 < 32);
                    int _min_18 = ((lane_0_10) < (31) ? (lane_0_10) : (31));
                    int index_3 = 296 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) / 32 * 32 + _min_18;
                    #pragma unroll 1
                    for (int poll_4 = 0; poll_4 < 1; poll_4 += 0) {
                        int satisfied_3 = 1;
                        if (owned_2 != 0) {
                            uint32_t _relaxed_ld_10;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_10) : "l"(Flags + index_3) : "memory");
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
                        if ((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) % 32 < 32) {
                            mbarrier_wait(merge_loaded_addr, 0);
                        }
                        for (int page_2 = 0; page_2 < 5; page_2++) {
                            int o_offset = ((bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 16 + page_2) * 24576;
                            mbarrier_arrive_expect_tx(tail_full_addr + (1 + page_2) * 8, 24576);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(32768 + (page_2 - 5 * (page_2 / 5)) * 24576 + (page_2 - 5 * (page_2 / 5)) / 4 * 49408)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)o_offset * (unsigned long long)1))), "r"((uint32_t)(24576)),
                                   "r"(tail_full_addr + (1 + page_2) * 8), "l"(l2_range_policy_4) : "memory");
                        }
                    }
                }
                int lane_0_11 = tid - 256;
                {
                    asm volatile("griddepcontrol.wait;" ::: "memory");
                }
                if (tid < 280) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_0_11 * 16)), "l"(Hidden + (lane_0_11 / 6 * 6144 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 48 + lane_0_11 % 6 * 8)));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;");
                int parity_3 = (int)((epoch_1 + 1) % 2);
                {
                    unsigned long long base_6 = peer_base0;
                    if (peer_rank == 1) {
                        base_6 = peer_base1;
                    }
                    if (peer_rank == 2) {
                        base_6 = peer_base2;
                    }
                    if (peer_rank == 3) {
                        base_6 = peer_base3;
                    }
                    int item_22 = lane_0_11;
                    unsigned int incoming[3];
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    if (lane_0_11 < 96) {
                        #pragma unroll 1
                        for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                            uint32_t _sysv_ld_0[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_6) + (item_22 / 24 * 24576 + item_22 / 8 % 3 * 8192 + parity_3 * 4096 + (bid - 8 + (int)(bid < 8) * (136 + 12 * (int)(bid >= 4)) + (int)(bid >= 136) * 4) * 32 + item_22 % 8 * 4)) : "memory");
                            unsigned int stale_2 = 0;
                            stale_2 = stale_2 | _sysv_ld_0[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_0[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_0[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            stale_2 = stale_2 | _sysv_ld_0[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                            if (stale_2 == 0) {
                                incoming[0] = _sysv_ld_0[0] & 16777215 | _sysv_ld_0[1] << 24;
                                incoming[1] = _sysv_ld_0[1] >> 8 & 65535 | _sysv_ld_0[2] << 16;
                                incoming[2] = _sysv_ld_0[2] >> 16 & 255 | _sysv_ld_0[3] << 8;
                                break;
                            }
                        }
                    }
                    int item_0 = lane_0_11;
                    if (item_0 < 96) {
                        int word_7 = item_0 / 8 * 24 + item_0 % 8 * 3;
                        #pragma unroll
                        for (int pair = 0; pair < 3; pair++) {
                            received_words[word_7 + pair] = incoming[pair];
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

