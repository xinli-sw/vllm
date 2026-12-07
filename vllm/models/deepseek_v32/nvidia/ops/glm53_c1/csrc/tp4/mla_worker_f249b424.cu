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
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 288
#define SMEM_RECEIVED_WORDS_STRIDE 288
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
#define SMEM_NORM_STAGE_BYTES 12288
#define SMEM_NORM_STRIDE 12288
#define SMEM_NORM_WORDS_OFF 164864
#define SMEM_NORM_WORDS_STAGE_BYTES 12288
#define SMEM_NORM_WORDS_STRIDE 12288
#define SMEM_OPERAND_BYTES_OFF 164864
#define SMEM_OPERAND_BYTES_STAGE_BYTES 30720
#define SMEM_OPERAND_BYTES_STRIDE 30720
#define SMEM_SMEM_V18_OFF 164864
#define SMEM_SMEM_V18_STAGE_BYTES 30720
#define SMEM_SMEM_V18_STRIDE 30720
#define SMEM_SMEM_V19_OFF 183296
#define SMEM_SMEM_V19_STAGE_BYTES 8192
#define SMEM_SMEM_V19_STRIDE 8192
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
kernel_glm53_mla_worker(__nv_bfloat16* __restrict__ X, float* __restrict__ GammaX, uint8_t* __restrict__ InputWeight, float* __restrict__ GammaQ, uint8_t* __restrict__ QueryWeight, uint8_t* __restrict__ AbsorbWeight, float* __restrict__ GammaKV, float* __restrict__ Freq, int* __restrict__ CurPos, const __grid_constant__ CUtensorMap KvCache, uint16_t* __restrict__ KVCachePtr, __nv_bfloat16* __restrict__ PECache, unsigned int* __restrict__ SelectionMailbox, unsigned int* __restrict__ Handoff, float* __restrict__ PartialO, float* __restrict__ PartialLSE, uint8_t* __restrict__ KVbWeight, uint8_t* __restrict__ OWeight, __nv_bfloat16* __restrict__ Hidden, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, int* __restrict__ BlockTable, int* __restrict__ SelectRow, int* __restrict__ SelectContext)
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
    uint8_t* operand_bytes = reinterpret_cast<uint8_t*>(smem_raw + 164864);
    const int operand_bytes_addr = smem + 164864;
    unsigned int* smem_v18 = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int smem_v18_addr = smem + 164864;
    unsigned long long* smem_v19 = reinterpret_cast<unsigned long long*>(smem_raw + 183296);
    const int smem_v19_addr = smem + 183296;
    if (warp == 8 && bid < 32) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&KvCache))) : "memory"); }

    // Mbarrier init (5 pipeline groups, 0 ordered-sequence groups, 27 barriers)
    // Mbarriers at smem_raw[0..216)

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
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
                unsigned int _norm_words_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_0[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
                }
                unsigned int _norm_words_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_1[_lr] = _smem_ptr[((2048 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_2[_lr] = _smem_ptr[((4096 + tid * 8) / 2) + _lr];
                }
                float values[24];
                float squares[1];
                float inverse[1];
                #pragma unroll
                for (int query = 0; query < 1; query++) {
                    squares[query] = 0.0f;
                }
                float _norm_words_reg_0_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_0_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_0_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_0[_pair]));
                }
                #pragma unroll
                for (int item = 0; item < 8; item++) {
                    values[item] = _norm_words_reg_0_f32[item];
                }
                float _norm_words_reg_1_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_1_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_1_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_1[_pair]));
                }
                #pragma unroll
                for (int item_1 = 0; item_1 < 8; item_1++) {
                    values[8 + item_1] = _norm_words_reg_1_f32[item_1];
                }
                float _norm_words_reg_2_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_2_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_2_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_2[_pair]));
                }
                #pragma unroll
                for (int item_2 = 0; item_2 < 8; item_2++) {
                    values[16 + item_2] = _norm_words_reg_2_f32[item_2];
                }
                #pragma unroll
                for (int vector = 0; vector < 3; vector++) {
                    #pragma unroll
                    for (int pair = 0; pair < 4; pair++) {
                        #pragma unroll
                        for (int query_1 = 0; query_1 < 1; query_1++) {
                            float _fma_0 = __fmaf_rn(values[query_1 * 24 + (vector * 8 + pair * 2)], values[query_1 * 24 + (vector * 8 + pair * 2)], values[query_1 * 24 + (vector * 8 + pair * 2 + 1)] * values[query_1 * 24 + (vector * 8 + pair * 2 + 1)]);
                            float pair_sum = _fma_0;
                            squares[query_1] = squares[query_1] + pair_sum;
                        }
                    }
                }
                #pragma unroll
                for (int step = 0; step < 5; step++) {
                    #pragma unroll
                    for (int query_2 = 0; query_2 < 1; query_2++) {
                        float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, squares[query_2], 16 >> step, 32);
                        squares[query_2] = squares[query_2] + _shfl_down_0;
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int query_3 = 0; query_3 < 1; query_3++) {
                        scratch[query_3 * 8 + warp] = squares[query_3];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                #pragma unroll
                for (int query_4 = 0; query_4 < 1; query_4++) {
                    float total = scratch[query_4 * 8];
                    #pragma unroll
                    for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                        total = total + scratch[query_4 * 8 + warp_1];
                    }
                    float _fdiv_rn_0 = __fdiv_rn(total, 6144.0f);
                    float mean = _fdiv_rn_0;
                    float _rsqrt_0 = rsqrtf(mean + 1e-05f);
                    inverse[query_4] = _rsqrt_0;
                }
                int column = tid * 8;
                float normalized[8];
                #pragma unroll
                for (int item_3 = 0; item_3 < 8; item_3++) {
                    #pragma unroll
                    for (int query_5 = 0; query_5 < 1; query_5++) {
                        normalized[query_5 * 8 + item_3] = values[query_5 * 24 + item_3] * (_vec_load_0[item_3] * inverse[query_5]);
                    }
                }
                #pragma unroll
                for (int query_6 = 0; query_6 < 1; query_6++) {
                    unsigned int packed[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized + query_6 * 8)[_lp*2 + 0], (normalized + query_6 * 8)[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((query_6 * 6144 + column) * 2)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                }
                int column_0 = 2048 + tid * 8;
                float normalized_1[8];
                #pragma unroll
                for (int item_4 = 0; item_4 < 8; item_4++) {
                    #pragma unroll
                    for (int query_7 = 0; query_7 < 1; query_7++) {
                        normalized_1[query_7 * 8 + item_4] = values[query_7 * 24 + (8 + item_4)] * (_vec_load_1[item_4] * inverse[query_7]);
                    }
                }
                #pragma unroll
                for (int query_8 = 0; query_8 < 1; query_8++) {
                    unsigned int packed_1[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_1 + query_8 * 8)[_lp*2 + 0], (normalized_1 + query_8 * 8)[_lp*2+1 + 0]));
                        packed_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((query_8 * 6144 + column_0) * 2)), "r"(packed_1[0]), "r"(packed_1[1]), "r"(packed_1[2]), "r"(packed_1[3]) : "memory");
                }
                int column_2 = 4096 + tid * 8;
                float normalized_3[8];
                #pragma unroll
                for (int item_5 = 0; item_5 < 8; item_5++) {
                    #pragma unroll
                    for (int query_9 = 0; query_9 < 1; query_9++) {
                        normalized_3[query_9 * 8 + item_5] = values[query_9 * 24 + (16 + item_5)] * (_vec_load_2[item_5] * inverse[query_9]);
                    }
                }
                #pragma unroll
                for (int query_10 = 0; query_10 < 1; query_10++) {
                    unsigned int packed_2[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_3 + query_10 * 8)[_lp*2 + 0], (normalized_3 + query_10 * 8)[_lp*2+1 + 0]));
                        packed_2[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((query_10 * 6144 + column_2) * 2)), "r"(packed_2[0]), "r"(packed_2[1]), "r"(packed_2[2]), "r"(packed_2[3]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                unsigned int epoch_4 = epoch_slot[0];
                unsigned int tag = epoch_4 + 1 & 32767 | 32768;
                float accum[12];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    #pragma unroll
                    for (int item_6 = 0; item_6 < 4; item_6++) {
                        accum[m * 4 + item_6] = 0.0f;
                    }
                }
                #pragma unroll
                for (int page = 0; page < 12; page++) {
                    int sequence = page;
                    mbarrier_wait(ring_full_addr + (sequence % 4) * 8, sequence / 4 % 2);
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
                    int group = lane / 4;
                    int lane_pair = lane % 4;
                    b_even[0] = 0;
                    b_even[1] = 0;
                    if (group < 1) {
                        int kk = k0 + lane_pair * 2;
                        unsigned int _norm_words_reg_3[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_3[_lr] = _smem_ptr[(group * 3072 + kk / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_4[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_4[_lr] = _smem_ptr[(group * 3072 + kk / 2 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_3[0];
                        b_even[1] = _norm_words_reg_4[0];
                    }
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
                    int group_0 = lane / 4;
                    int lane_pair_1 = lane % 4;
                    b_odd[0] = 0;
                    b_odd[1] = 0;
                    if (group_0 < 1) {
                        int kk_1 = k0 + 16 + lane_pair_1 * 2;
                        unsigned int _norm_words_reg_5[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_5[_lr] = _smem_ptr[(group_0 * 3072 + kk_1 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_6[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_6[_lr] = _smem_ptr[(group_0 * 3072 + kk_1 / 2 + 4) + _lr];
                        }
                        b_odd[0] = _norm_words_reg_5[0];
                        b_odd[1] = _norm_words_reg_6[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_0[0]), "r"(_ring_u32_reg_0[1]), "r"(_ring_u32_reg_0[2]), "r"(_ring_u32_reg_0[3]), "r"(b_even[0]), "r"(b_even[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_1[0]), "r"(_ring_u32_reg_1[1]), "r"(_ring_u32_reg_1[2]), "r"(_ring_u32_reg_1[3]), "r"(b_even[0]), "r"(b_even[1]));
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
                    int group_2 = lane / 4;
                    int lane_pair_3 = lane % 4;
                    b_even[0] = 0;
                    b_even[1] = 0;
                    if (group_2 < 1) {
                        int kk_2 = k0 + 32 + lane_pair_3 * 2;
                        unsigned int _norm_words_reg_7[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_7[_lr] = _smem_ptr[(group_2 * 3072 + kk_2 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_8[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_8[_lr] = _smem_ptr[(group_2 * 3072 + kk_2 / 2 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_7[0];
                        b_even[1] = _norm_words_reg_8[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_2[0]), "r"(_ring_u32_reg_2[1]), "r"(_ring_u32_reg_2[2]), "r"(_ring_u32_reg_2[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_3[0]), "r"(_ring_u32_reg_3[1]), "r"(_ring_u32_reg_3[2]), "r"(_ring_u32_reg_3[3]), "r"(b_odd[0]), "r"(b_odd[1]));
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
                    int group_4 = lane / 4;
                    int lane_pair_5 = lane % 4;
                    b_odd[0] = 0;
                    b_odd[1] = 0;
                    if (group_4 < 1) {
                        int kk_3 = k0 + 48 + lane_pair_5 * 2;
                        unsigned int _norm_words_reg_9[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_9[_lr] = _smem_ptr[(group_4 * 3072 + kk_3 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_10[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_10[_lr] = _smem_ptr[(group_4 * 3072 + kk_3 / 2 + 4) + _lr];
                        }
                        b_odd[0] = _norm_words_reg_9[0];
                        b_odd[1] = _norm_words_reg_10[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_4[0]), "r"(_ring_u32_reg_4[1]), "r"(_ring_u32_reg_4[2]), "r"(_ring_u32_reg_4[3]), "r"(b_even[0]), "r"(b_even[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_5[0]), "r"(_ring_u32_reg_5[1]), "r"(_ring_u32_reg_5[2]), "r"(_ring_u32_reg_5[3]), "r"(b_even[0]), "r"(b_even[1]));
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
                    int group_6 = lane / 4;
                    int lane_pair_7 = lane % 4;
                    b_even[0] = 0;
                    b_even[1] = 0;
                    if (group_6 < 1) {
                        int kk_4 = k0 + 48 + lane_pair_7 * 2;
                        unsigned int _norm_words_reg_11[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_11[_lr] = _smem_ptr[(group_6 * 3072 + kk_4 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_12[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_12[_lr] = _smem_ptr[(group_6 * 3072 + kk_4 / 2 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_11[0];
                        b_even[1] = _norm_words_reg_12[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_6[0]), "r"(_ring_u32_reg_6[1]), "r"(_ring_u32_reg_6[2]), "r"(_ring_u32_reg_6[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_7[0]), "r"(_ring_u32_reg_7[1]), "r"(_ring_u32_reg_7[2]), "r"(_ring_u32_reg_7[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (page % 4) * 8);
                }
                int group_1 = lane / 4;
                int lane_pair_2 = lane % 4;
                if (lane_pair_2 * 2 < 1) {
                    #pragma unroll
                    for (int m_1 = 0; m_1 < 2; m_1++) {
                        int row = m_1 * 16 + group_1;
                        int base = warp * 33 + lane_pair_2 * 2 * 32 + row;
                        scratch[base] = accum[m_1 * 4];
                        scratch[base + 8] = accum[m_1 * 4 + 2];
                        if (lane_pair_2 * 2 + 1 < 1) {
                            scratch[base + 32] = accum[m_1 * 4 + 1];
                            scratch[base + 32 + 8] = accum[m_1 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 32) {
                    float value = scratch[tid];
                    #pragma unroll
                    for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                        value = value + scratch[warp_2 * 33 + tid];
                    }
                    if (bid < 64) {
                        __nv_bfloat162 _bf16x2_0 = __float22bfloat162_rn(make_float2(value, 0.0f));
                        unsigned int low = __as_u32(_bf16x2_0) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (tid / 32 * 2048 + bid * 32 + tid % 32))), "r"(static_cast<unsigned int>(low | tag << 16)) : "memory");
                    } else if (bid < 80) {
                        __nv_bfloat162 _bf16x2_1 = __float22bfloat162_rn(make_float2(value, 0.0f));
                        unsigned int low_1 = __as_u32(_bf16x2_1) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (2048 + tid / 32 * 512 + (bid - 64) * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_1 | tag << 16)) : "memory");
                    } else {
                        int dim = (bid - 80) * 32 + tid % 32;
                        __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(value);
                        float rounded = (float)_cvt_bf16_0;
                        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, rounded, 1);
                        float partner = _shfl_xor_0;
                        int angle = tid / 32 * 64 + (dim % 64 & -2);
                        float cosine = Freq[angle];
                        float sine = Freq[angle + 1];
                        float _fma_1 = __fmaf_rn(rounded, cosine, -(partner * sine));
                        float rotated = _fma_1;
                        if (dim % 2 == 1) {
                            float _fma_2 = __fmaf_rn(rounded, cosine, partner * sine);
                            rotated = _fma_2;
                        }
                        uint16_t _e4m3x2_f32_0;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(rotated), "f"(rotated));
                        (reinterpret_cast<uint8_t*>(PECache) + ((long long)BlockTable[CurPos[0] + tid / 32 >> 6] * 36864 + (long long)((CurPos[0] + tid / 32) % 64 * 576 + 512 + dim)))[0] = (uint8_t)_e4m3x2_f32_0;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                epoch = epoch_4;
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
                        uint32_t _sysv_ld_6[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_6[0]), "=r"(_sysv_ld_6[1]), "=r"(_sysv_ld_6[2]), "=r"(_sysv_ld_6[3]) : "l"(Handoff + first) : "memory");
                        uint32_t _sysv_ld_7[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_7[0]), "=r"(_sysv_ld_7[1]), "=r"(_sysv_ld_7[2]), "=r"(_sysv_ld_7[3]) : "l"(Handoff + (first + 4)) : "memory");
                        unsigned int stale = 0;
                        stale = stale | _sysv_ld_6[0] & 4294901760u ^ tag_high | _sysv_ld_7[0] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_6[1] & 4294901760u ^ tag_high | _sysv_ld_7[1] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_6[2] & 4294901760u ^ tag_high | _sysv_ld_7[2] & 4294901760u ^ tag_high;
                        stale = stale | _sysv_ld_6[3] & 4294901760u ^ tag_high | _sysv_ld_7[3] & 4294901760u ^ tag_high;
                        if (stale == 0) {
                            int chunk_0 = tid;
                            if (chunk_0 < 256) {
                                uint32_t _prmt_b32_4;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_4) : "r"(_sysv_ld_6[0]), "r"(_sysv_ld_6[1]));
                                uint32_t _prmt_b32_5;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_5) : "r"(_sysv_ld_6[2]), "r"(_sysv_ld_6[3]));
                                uint32_t _prmt_b32_6;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_6) : "r"(_sysv_ld_7[0]), "r"(_sysv_ld_7[1]));
                                uint32_t _prmt_b32_7;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_7) : "r"(_sysv_ld_7[2]), "r"(_sysv_ld_7[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(chunk_0 * 16)), "r"(_prmt_b32_4), "r"(_prmt_b32_5), "r"(_prmt_b32_6), "r"(_prmt_b32_7) : "memory");
                            }
                            break;
                        }
                    }
                }
                unsigned int _norm_words_reg_13[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_13[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
                }
                float values_1[8];
                float squares_1[1];
                float inverse_1[1];
                #pragma unroll
                for (int query_11 = 0; query_11 < 1; query_11++) {
                    squares_1[query_11] = 0.0f;
                }
                float _norm_words_reg_13_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_13_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_13_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_13[_pair]));
                }
                #pragma unroll
                for (int item_7 = 0; item_7 < 8; item_7++) {
                    values_1[item_7] = _norm_words_reg_13_f32[item_7];
                }
                #pragma unroll
                for (int vector_1 = 0; vector_1 < 1; vector_1++) {
                    #pragma unroll
                    for (int pair_1 = 0; pair_1 < 4; pair_1++) {
                        #pragma unroll
                        for (int query_12 = 0; query_12 < 1; query_12++) {
                            float _fma_3 = __fmaf_rn(values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2)], values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2)], values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2 + 1)] * values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2 + 1)]);
                            float pair_sum_1 = _fma_3;
                            squares_1[query_12] = squares_1[query_12] + pair_sum_1;
                        }
                    }
                }
                #pragma unroll
                for (int step_1 = 0; step_1 < 5; step_1++) {
                    #pragma unroll
                    for (int query_13 = 0; query_13 < 1; query_13++) {
                        float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, squares_1[query_13], 16 >> step_1, 32);
                        squares_1[query_13] = squares_1[query_13] + _shfl_down_1;
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int query_14 = 0; query_14 < 1; query_14++) {
                        scratch[query_14 * 8 + warp] = squares_1[query_14];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                #pragma unroll
                for (int query_15 = 0; query_15 < 1; query_15++) {
                    float total_1 = scratch[query_15 * 8];
                    #pragma unroll
                    for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                        total_1 = total_1 + scratch[query_15 * 8 + warp_3];
                    }
                    float _fma_4 = __fmaf_rn(total_1, 0.00048828125f, 1e-05f);
                    float _rsqrt_1 = rsqrtf(_fma_4);
                    inverse_1[query_15] = _rsqrt_1;
                }
                int column_1 = tid * 8;
                float normalized_2[8];
                #pragma unroll
                for (int item_8 = 0; item_8 < 8; item_8++) {
                    #pragma unroll
                    for (int query_16 = 0; query_16 < 1; query_16++) {
                        normalized_2[query_16 * 8 + item_8] = values_1[query_16 * 8 + item_8] * (_vec_load_3[item_8] * inverse_1[query_16]);
                    }
                }
                #pragma unroll
                for (int query_17 = 0; query_17 < 1; query_17++) {
                    unsigned int packed_3[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_2 + query_17 * 8)[_lp*2 + 0], (normalized_2 + query_17 * 8)[_lp*2+1 + 0]));
                        packed_3[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((query_17 * 2048 + column_1) * 2)), "r"(packed_3[0]), "r"(packed_3[1]), "r"(packed_3[2]), "r"(packed_3[3]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float accum_1[12];
                #pragma unroll
                for (int m_2 = 0; m_2 < 2; m_2++) {
                    #pragma unroll
                    for (int item_9 = 0; item_9 < 4; item_9++) {
                        accum_1[m_2 * 4 + item_9] = 0.0f;
                    }
                }
                #pragma unroll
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
                    int group_3 = lane / 4;
                    int lane_pair_4 = lane % 4;
                    b_even_1[0] = 0;
                    b_even_1[1] = 0;
                    if (group_3 < 1) {
                        int kk_5 = k0_1 + lane_pair_4 * 2;
                        unsigned int _norm_words_reg_14[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_14[_lr] = _smem_ptr[(group_3 * 1024 + kk_5 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_15[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_15[_lr] = _smem_ptr[(group_3 * 1024 + kk_5 / 2 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_14[0];
                        b_even_1[1] = _norm_words_reg_15[0];
                    }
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
                    int group_0_1 = lane / 4;
                    int lane_pair_1_1 = lane % 4;
                    b_odd_1[0] = 0;
                    b_odd_1[1] = 0;
                    if (group_0_1 < 1) {
                        int kk_6 = k0_1 + 16 + lane_pair_1_1 * 2;
                        unsigned int _norm_words_reg_16[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_16[_lr] = _smem_ptr[(group_0_1 * 1024 + kk_6 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_17[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_17[_lr] = _smem_ptr[(group_0_1 * 1024 + kk_6 / 2 + 4) + _lr];
                        }
                        b_odd_1[0] = _norm_words_reg_16[0];
                        b_odd_1[1] = _norm_words_reg_17[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_10[0]), "r"(_ring_u32_reg_10[1]), "r"(_ring_u32_reg_10[2]), "r"(_ring_u32_reg_10[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_11[0]), "r"(_ring_u32_reg_11[1]), "r"(_ring_u32_reg_11[2]), "r"(_ring_u32_reg_11[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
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
                    int group_2_1 = lane / 4;
                    int lane_pair_3_1 = lane % 4;
                    b_even_1[0] = 0;
                    b_even_1[1] = 0;
                    if (group_2_1 < 1) {
                        int kk_7 = k0_1 + 32 + lane_pair_3_1 * 2;
                        unsigned int _norm_words_reg_18[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_18[_lr] = _smem_ptr[(group_2_1 * 1024 + kk_7 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_19[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_19[_lr] = _smem_ptr[(group_2_1 * 1024 + kk_7 / 2 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_18[0];
                        b_even_1[1] = _norm_words_reg_19[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_12[0]), "r"(_ring_u32_reg_12[1]), "r"(_ring_u32_reg_12[2]), "r"(_ring_u32_reg_12[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_13[0]), "r"(_ring_u32_reg_13[1]), "r"(_ring_u32_reg_13[2]), "r"(_ring_u32_reg_13[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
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
                    int group_4_1 = lane / 4;
                    int lane_pair_5_1 = lane % 4;
                    b_odd_1[0] = 0;
                    b_odd_1[1] = 0;
                    if (group_4_1 < 1) {
                        int kk_8 = k0_1 + 48 + lane_pair_5_1 * 2;
                        unsigned int _norm_words_reg_20[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_20[_lr] = _smem_ptr[(group_4_1 * 1024 + kk_8 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_21[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_21[_lr] = _smem_ptr[(group_4_1 * 1024 + kk_8 / 2 + 4) + _lr];
                        }
                        b_odd_1[0] = _norm_words_reg_20[0];
                        b_odd_1[1] = _norm_words_reg_21[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_14[0]), "r"(_ring_u32_reg_14[1]), "r"(_ring_u32_reg_14[2]), "r"(_ring_u32_reg_14[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_15[0]), "r"(_ring_u32_reg_15[1]), "r"(_ring_u32_reg_15[2]), "r"(_ring_u32_reg_15[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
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
                    int group_6_1 = lane / 4;
                    int lane_pair_7_1 = lane % 4;
                    b_even_1[0] = 0;
                    b_even_1[1] = 0;
                    if (group_6_1 < 1) {
                        int kk_9 = k0_1 + 48 + lane_pair_7_1 * 2;
                        unsigned int _norm_words_reg_22[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_22[_lr] = _smem_ptr[(group_6_1 * 1024 + kk_9 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_23[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_23[_lr] = _smem_ptr[(group_6_1 * 1024 + kk_9 / 2 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_22[0];
                        b_even_1[1] = _norm_words_reg_23[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(_ring_u32_reg_16[0]), "r"(_ring_u32_reg_16[1]), "r"(_ring_u32_reg_16[2]), "r"(_ring_u32_reg_16[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(_ring_u32_reg_17[0]), "r"(_ring_u32_reg_17[1]), "r"(_ring_u32_reg_17[2]), "r"(_ring_u32_reg_17[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + ((12 * (int)(bid < 82) + page_1) % 4) * 8);
                }
                int group_5 = lane / 4;
                int lane_pair_6 = lane % 4;
                if (lane_pair_6 * 2 < 1) {
                    #pragma unroll
                    for (int m_3 = 0; m_3 < 2; m_3++) {
                        int row_1 = m_3 * 16 + group_5;
                        int base_1 = warp * 33 + lane_pair_6 * 2 * 32 + row_1;
                        scratch[base_1] = accum_1[m_3 * 4];
                        scratch[base_1 + 8] = accum_1[m_3 * 4 + 2];
                        if (lane_pair_6 * 2 + 1 < 1) {
                            scratch[base_1 + 32] = accum_1[m_3 * 4 + 1];
                            scratch[base_1 + 32 + 8] = accum_1[m_3 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 32) {
                    float value_1 = scratch[tid];
                    #pragma unroll
                    for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                        value_1 = value_1 + scratch[warp_4 * 33 + tid];
                    }
                    if (bid < 96) {
                        __nv_bfloat162 _bf16x2_2 = __float22bfloat162_rn(make_float2(value_1, 0.0f));
                        unsigned int low_2 = __as_u32(_bf16x2_2) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (2560 + tid / 32 * 3072 + bid * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_2 | tag_1 << 16)) : "memory");
                    } else {
                        int index = (bid - 96) * 32 + tid % 32;
                        __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(value_1);
                        float rounded_1 = (float)_cvt_bf16_1;
                        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, rounded_1, 1);
                        float partner_1 = _shfl_xor_1;
                        int angle_1 = tid / 32 * 64 + (index % 64 & -2);
                        float cosine_1 = Freq[angle_1];
                        float sine_1 = Freq[angle_1 + 1];
                        float _fma_5 = __fmaf_rn(rounded_1, cosine_1, -(partner_1 * sine_1));
                        float rotated_1 = _fma_5;
                        if (index % 2 == 1) {
                            float _fma_6 = __fmaf_rn(rounded_1, cosine_1, partner_1 * sine_1);
                            rotated_1 = _fma_6;
                        }
                        __nv_bfloat162 _bf16x2_3 = __float22bfloat162_rn(make_float2(rotated_1, 0.0f));
                        unsigned int low_3 = __as_u32(_bf16x2_3) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (5632 + tid / 32 * 1024 + index))), "r"(static_cast<unsigned int>(low_3 | tag_1 << 16)) : "memory");
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
            }
            if (bid >= 128 && bid < 129) {
                int query_18 = bid - 128;
                int column_3 = tid * 2;
                unsigned int pair_2[1];
                #pragma unroll 1
                for (int _poll_1 = 0; _poll_1 < 1; _poll_1 += 0) {
                    uint32_t _relaxed_ld_17;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_17) : "l"(Handoff + (2048 + query_18 * 512 + column_3)) : "memory");
                    unsigned int low_4 = _relaxed_ld_17;
                    uint32_t _relaxed_ld_18;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_18) : "l"(Handoff + (2048 + query_18 * 512 + column_3 + 1)) : "memory");
                    unsigned int high = _relaxed_ld_18;
                    uint32_t _prmt_b32_8;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_8) : "r"(low_4), "r"(high));
                    pair_2[0] = _prmt_b32_8;
                    if (((low_4 ^ tag_1 << 16 | high ^ tag_1 << 16) & 4294901760u) == 0) {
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
                        : "r"(pair_2[_pair]));
                }
                float x = pair_f32[0];
                float y = pair_f32[1];
                float _fma_7 = __fmaf_rn(x, x, y * y);
                float square = _fma_7;
                #pragma unroll
                for (int step_2 = 0; step_2 < 5; step_2++) {
                    float _shfl_down_2 = __shfl_down_sync(0xFFFFFFFF, square, 16 >> step_2, 32);
                    square = square + _shfl_down_2;
                }
                if (lane == 0) {
                    scratch[warp] = square;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float total_2 = 0.0f;
                #pragma unroll
                for (int pair_3 = 0; pair_3 < 4; pair_3++) {
                    total_2 = total_2 + (scratch[pair_3 * 2] + scratch[pair_3 * 2 + 1]);
                }
                float _fma_8 = __fmaf_rn(total_2, 0.001953125f, 1e-05f);
                float _rsqrt_2 = rsqrtf(_fma_8);
                float inv = _rsqrt_2;
                int position = CurPos[0];
                __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(x * (inv * GammaKV[column_3]));
                float low_5 = (float)_cvt_bf16_2;
                __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(y * (inv * GammaKV[column_3 + 1]));
                float high_1 = (float)_cvt_bf16_3;
                uint16_t _e4m3x2_f32_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(high_1), "f"(low_5));
                KVCachePtr[(long long)BlockTable[position + query_18 >> 6] * 18432 + (long long)((position + query_18) % 64 * 288 + tid)] = _e4m3x2_f32_1;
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
                if (tid < 24) {
                    #pragma unroll 1
                    for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                        int chunk_1 = tid;
                        int first_1 = 2560 + chunk_1 / 24 * 3072 + head * 192 + chunk_1 % 24 * 8;
                        uint32_t _sysv_ld_8[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_8[0]), "=r"(_sysv_ld_8[1]), "=r"(_sysv_ld_8[2]), "=r"(_sysv_ld_8[3]) : "l"(Handoff + first_1) : "memory");
                        uint32_t _sysv_ld_9[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_9[0]), "=r"(_sysv_ld_9[1]), "=r"(_sysv_ld_9[2]), "=r"(_sysv_ld_9[3]) : "l"(Handoff + (first_1 + 4)) : "memory");
                        unsigned int stale_1 = 0;
                        stale_1 = stale_1 | _sysv_ld_8[0] & 4294901760u ^ tag_high_1 | _sysv_ld_9[0] & 4294901760u ^ tag_high_1;
                        stale_1 = stale_1 | _sysv_ld_8[1] & 4294901760u ^ tag_high_1 | _sysv_ld_9[1] & 4294901760u ^ tag_high_1;
                        stale_1 = stale_1 | _sysv_ld_8[2] & 4294901760u ^ tag_high_1 | _sysv_ld_9[2] & 4294901760u ^ tag_high_1;
                        stale_1 = stale_1 | _sysv_ld_8[3] & 4294901760u ^ tag_high_1 | _sysv_ld_9[3] & 4294901760u ^ tag_high_1;
                        if (stale_1 == 0) {
                            int chunk_0_1 = tid;
                            if (chunk_0_1 < 24) {
                                uint32_t _prmt_b32_9;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_9) : "r"(_sysv_ld_8[0]), "r"(_sysv_ld_8[1]));
                                uint32_t _prmt_b32_10;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_10) : "r"(_sysv_ld_8[2]), "r"(_sysv_ld_8[3]));
                                uint32_t _prmt_b32_11;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_11) : "r"(_sysv_ld_9[0]), "r"(_sysv_ld_9[1]));
                                uint32_t _prmt_b32_12;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_12) : "r"(_sysv_ld_9[2]), "r"(_sysv_ld_9[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(chunk_0_1 * 16)), "r"(_prmt_b32_9), "r"(_prmt_b32_10), "r"(_prmt_b32_11), "r"(_prmt_b32_12) : "memory");
                            }
                            break;
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                int sequence_2 = 12 * (int)(bid < 82) + 4;
                int slot = sequence_2 % 4;
                mbarrier_wait(ring_full_addr + (slot) * 8, sequence_2 / 4 % 2);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                if (warp < 4) {
                    int group_7 = lane / 4;
                    int lane_pair_8 = lane % 4;
                    float total_3[4];
                    #pragma unroll
                    for (int item_10 = 0; item_10 < 4; item_10++) {
                        total_3[item_10] = 0.0f;
                    }
                    int slot_words_2 = slot * 9216;
                    unsigned int b_even_2[2];
                    unsigned int b_odd_2[2];
                    unsigned int _ring_u32_reg_20[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_20[_lr] = _smem_ptr[(slot_words_2 + warp * 12 * 128 + lane * 4) + _lr];
                    }
                    unsigned int absorb_even[4];
                    unsigned int absorb_odd[4];
                    int group_0_2 = lane / 4;
                    int lane_pair_1_2 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_0_2 < 1) {
                        int kk_10 = lane_pair_1_2 * 2;
                        unsigned int _norm_words_reg_24[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_24[_lr] = _smem_ptr[(group_0_2 * 96 + kk_10 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_25[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_25[_lr] = _smem_ptr[(group_0_2 * 96 + kk_10 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_24[0];
                        b_even_2[1] = _norm_words_reg_25[0];
                    }
                    unsigned int _ring_u32_reg_21[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_21[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 1) * 128 + lane * 4) + _lr];
                    }
                    int group_2_2 = lane / 4;
                    int lane_pair_3_2 = lane % 4;
                    b_odd_2[0] = 0;
                    b_odd_2[1] = 0;
                    if (group_2_2 < 1) {
                        int kk_11 = 16 + lane_pair_3_2 * 2;
                        unsigned int _norm_words_reg_26[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_26[_lr] = _smem_ptr[(group_2_2 * 96 + kk_11 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_27[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_27[_lr] = _smem_ptr[(group_2_2 * 96 + kk_11 / 2 + 4) + _lr];
                        }
                        b_odd_2[0] = _norm_words_reg_26[0];
                        b_odd_2[1] = _norm_words_reg_27[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_20[0]), "r"(_ring_u32_reg_20[1]), "r"(_ring_u32_reg_20[2]), "r"(_ring_u32_reg_20[3]), "r"(b_even_2[0]), "r"(b_even_2[1]));
                    unsigned int _ring_u32_reg_22[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_22[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 2) * 128 + lane * 4) + _lr];
                    }
                    int group_4_2 = lane / 4;
                    int lane_pair_5_2 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_4_2 < 1) {
                        int kk_12 = 32 + lane_pair_5_2 * 2;
                        unsigned int _norm_words_reg_28[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_28[_lr] = _smem_ptr[(group_4_2 * 96 + kk_12 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_29[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_29[_lr] = _smem_ptr[(group_4_2 * 96 + kk_12 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_28[0];
                        b_even_2[1] = _norm_words_reg_29[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_21[0]), "r"(_ring_u32_reg_21[1]), "r"(_ring_u32_reg_21[2]), "r"(_ring_u32_reg_21[3]), "r"(b_odd_2[0]), "r"(b_odd_2[1]));
                    unsigned int _ring_u32_reg_23[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_23[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 3) * 128 + lane * 4) + _lr];
                    }
                    int group_6_2 = lane / 4;
                    int lane_pair_7_2 = lane % 4;
                    b_odd_2[0] = 0;
                    b_odd_2[1] = 0;
                    if (group_6_2 < 1) {
                        int kk_13 = 48 + lane_pair_7_2 * 2;
                        unsigned int _norm_words_reg_30[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_30[_lr] = _smem_ptr[(group_6_2 * 96 + kk_13 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_31[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_31[_lr] = _smem_ptr[(group_6_2 * 96 + kk_13 / 2 + 4) + _lr];
                        }
                        b_odd_2[0] = _norm_words_reg_30[0];
                        b_odd_2[1] = _norm_words_reg_31[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_22[0]), "r"(_ring_u32_reg_22[1]), "r"(_ring_u32_reg_22[2]), "r"(_ring_u32_reg_22[3]), "r"(b_even_2[0]), "r"(b_even_2[1]));
                    unsigned int _ring_u32_reg_24[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_24[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 4) * 128 + lane * 4) + _lr];
                    }
                    int group_8 = lane / 4;
                    int lane_pair_9 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_8 < 1) {
                        int kk_14 = 64 + lane_pair_9 * 2;
                        unsigned int _norm_words_reg_32[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_32[_lr] = _smem_ptr[(group_8 * 96 + kk_14 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_33[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_33[_lr] = _smem_ptr[(group_8 * 96 + kk_14 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_32[0];
                        b_even_2[1] = _norm_words_reg_33[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_23[0]), "r"(_ring_u32_reg_23[1]), "r"(_ring_u32_reg_23[2]), "r"(_ring_u32_reg_23[3]), "r"(b_odd_2[0]), "r"(b_odd_2[1]));
                    unsigned int _ring_u32_reg_25[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_25[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 5) * 128 + lane * 4) + _lr];
                    }
                    int group_10 = lane / 4;
                    int lane_pair_11 = lane % 4;
                    b_odd_2[0] = 0;
                    b_odd_2[1] = 0;
                    if (group_10 < 1) {
                        int kk_15 = 80 + lane_pair_11 * 2;
                        unsigned int _norm_words_reg_34[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_34[_lr] = _smem_ptr[(group_10 * 96 + kk_15 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_35[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_35[_lr] = _smem_ptr[(group_10 * 96 + kk_15 / 2 + 4) + _lr];
                        }
                        b_odd_2[0] = _norm_words_reg_34[0];
                        b_odd_2[1] = _norm_words_reg_35[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_24[0]), "r"(_ring_u32_reg_24[1]), "r"(_ring_u32_reg_24[2]), "r"(_ring_u32_reg_24[3]), "r"(b_even_2[0]), "r"(b_even_2[1]));
                    unsigned int _ring_u32_reg_26[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_26[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 6) * 128 + lane * 4) + _lr];
                    }
                    int group_12 = lane / 4;
                    int lane_pair_13 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_12 < 1) {
                        int kk_16 = 96 + lane_pair_13 * 2;
                        unsigned int _norm_words_reg_36[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_36[_lr] = _smem_ptr[(group_12 * 96 + kk_16 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_37[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_37[_lr] = _smem_ptr[(group_12 * 96 + kk_16 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_36[0];
                        b_even_2[1] = _norm_words_reg_37[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_25[0]), "r"(_ring_u32_reg_25[1]), "r"(_ring_u32_reg_25[2]), "r"(_ring_u32_reg_25[3]), "r"(b_odd_2[0]), "r"(b_odd_2[1]));
                    unsigned int _ring_u32_reg_27[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_27[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 7) * 128 + lane * 4) + _lr];
                    }
                    int group_14 = lane / 4;
                    int lane_pair_15 = lane % 4;
                    b_odd_2[0] = 0;
                    b_odd_2[1] = 0;
                    if (group_14 < 1) {
                        int kk_17 = 112 + lane_pair_15 * 2;
                        unsigned int _norm_words_reg_38[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_38[_lr] = _smem_ptr[(group_14 * 96 + kk_17 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_39[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_39[_lr] = _smem_ptr[(group_14 * 96 + kk_17 / 2 + 4) + _lr];
                        }
                        b_odd_2[0] = _norm_words_reg_38[0];
                        b_odd_2[1] = _norm_words_reg_39[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_26[0]), "r"(_ring_u32_reg_26[1]), "r"(_ring_u32_reg_26[2]), "r"(_ring_u32_reg_26[3]), "r"(b_even_2[0]), "r"(b_even_2[1]));
                    unsigned int _ring_u32_reg_28[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_28[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 8) * 128 + lane * 4) + _lr];
                    }
                    int group_16 = lane / 4;
                    int lane_pair_17 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_16 < 1) {
                        int kk_18 = 128 + lane_pair_17 * 2;
                        unsigned int _norm_words_reg_40[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_40[_lr] = _smem_ptr[(group_16 * 96 + kk_18 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_41[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_41[_lr] = _smem_ptr[(group_16 * 96 + kk_18 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_40[0];
                        b_even_2[1] = _norm_words_reg_41[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_27[0]), "r"(_ring_u32_reg_27[1]), "r"(_ring_u32_reg_27[2]), "r"(_ring_u32_reg_27[3]), "r"(b_odd_2[0]), "r"(b_odd_2[1]));
                    unsigned int _ring_u32_reg_29[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_29[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 9) * 128 + lane * 4) + _lr];
                    }
                    int group_18 = lane / 4;
                    int lane_pair_19 = lane % 4;
                    b_odd_2[0] = 0;
                    b_odd_2[1] = 0;
                    if (group_18 < 1) {
                        int kk_19 = 144 + lane_pair_19 * 2;
                        unsigned int _norm_words_reg_42[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_42[_lr] = _smem_ptr[(group_18 * 96 + kk_19 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_43[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_43[_lr] = _smem_ptr[(group_18 * 96 + kk_19 / 2 + 4) + _lr];
                        }
                        b_odd_2[0] = _norm_words_reg_42[0];
                        b_odd_2[1] = _norm_words_reg_43[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_28[0]), "r"(_ring_u32_reg_28[1]), "r"(_ring_u32_reg_28[2]), "r"(_ring_u32_reg_28[3]), "r"(b_even_2[0]), "r"(b_even_2[1]));
                    unsigned int _ring_u32_reg_30[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_30[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 10) * 128 + lane * 4) + _lr];
                    }
                    int group_20 = lane / 4;
                    int lane_pair_21 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_20 < 1) {
                        int kk_20 = 160 + lane_pair_21 * 2;
                        unsigned int _norm_words_reg_44[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_44[_lr] = _smem_ptr[(group_20 * 96 + kk_20 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_45[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_45[_lr] = _smem_ptr[(group_20 * 96 + kk_20 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_44[0];
                        b_even_2[1] = _norm_words_reg_45[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_29[0]), "r"(_ring_u32_reg_29[1]), "r"(_ring_u32_reg_29[2]), "r"(_ring_u32_reg_29[3]), "r"(b_odd_2[0]), "r"(b_odd_2[1]));
                    unsigned int _ring_u32_reg_31[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_31[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 11) * 128 + lane * 4) + _lr];
                    }
                    int group_22 = lane / 4;
                    int lane_pair_23 = lane % 4;
                    b_odd_2[0] = 0;
                    b_odd_2[1] = 0;
                    if (group_22 < 1) {
                        int kk_21 = 176 + lane_pair_23 * 2;
                        unsigned int _norm_words_reg_46[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_46[_lr] = _smem_ptr[(group_22 * 96 + kk_21 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_47[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_47[_lr] = _smem_ptr[(group_22 * 96 + kk_21 / 2 + 4) + _lr];
                        }
                        b_odd_2[0] = _norm_words_reg_46[0];
                        b_odd_2[1] = _norm_words_reg_47[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_30[0]), "r"(_ring_u32_reg_30[1]), "r"(_ring_u32_reg_30[2]), "r"(_ring_u32_reg_30[3]), "r"(b_even_2[0]), "r"(b_even_2[1]));
                    unsigned int _ring_u32_reg_32[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_32[_lr] = _smem_ptr[(slot_words_2 + (warp * 12 + 11) * 128 + lane * 4) + _lr];
                    }
                    int group_24 = lane / 4;
                    int lane_pair_25 = lane % 4;
                    b_even_2[0] = 0;
                    b_even_2[1] = 0;
                    if (group_24 < 1) {
                        int kk_22 = 176 + lane_pair_25 * 2;
                        unsigned int _norm_words_reg_48[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_48[_lr] = _smem_ptr[(group_24 * 96 + kk_22 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_49[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_49[_lr] = _smem_ptr[(group_24 * 96 + kk_22 / 2 + 4) + _lr];
                        }
                        b_even_2[0] = _norm_words_reg_48[0];
                        b_even_2[1] = _norm_words_reg_49[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(total_3[0]), "+f"(total_3[1]), "+f"(total_3[2]), "+f"(total_3[3])
                        : "r"(_ring_u32_reg_31[0]), "r"(_ring_u32_reg_31[1]), "r"(_ring_u32_reg_31[2]), "r"(_ring_u32_reg_31[3]), "r"(b_odd_2[0]), "r"(b_odd_2[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot) * 8);
                    if (lane_pair_8 * 2 < 1) {
                        int row_2 = 6656 + bid * 64 + warp * 16 + group_7;
                        int token = lane_pair_8 * 2;
                        __nv_bfloat162 _bf16x2_4 = __float22bfloat162_rn(make_float2(total_3[0], 0.0f));
                        unsigned int low_6 = __as_u32(_bf16x2_4) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_2 + token * 8192))), "r"(static_cast<unsigned int>(low_6 | tag_1 << 16)) : "memory");
                        __nv_bfloat162 _bf16x2_5 = __float22bfloat162_rn(make_float2(total_3[2], 0.0f));
                        unsigned int low_0 = __as_u32(_bf16x2_5) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_2 + token * 8192 + 8))), "r"(static_cast<unsigned int>(low_0 | tag_1 << 16)) : "memory");
                        if (lane_pair_8 * 2 + 1 < 1) {
                            __nv_bfloat162 _bf16x2_6 = __float22bfloat162_rn(make_float2(total_3[1], 0.0f));
                            unsigned int low_1_1 = __as_u32(_bf16x2_6) & 65535;
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_2 + (token + 1) * 8192))), "r"(static_cast<unsigned int>(low_1_1 | tag_1 << 16)) : "memory");
                            __nv_bfloat162 _bf16x2_7 = __float22bfloat162_rn(make_float2(total_3[3], 0.0f));
                            unsigned int low_2_1 = __as_u32(_bf16x2_7) & 65535;
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (row_2 + (token + 1) * 8192 + 8))), "r"(static_cast<unsigned int>(low_2_1 | tag_1 << 16)) : "memory");
                        }
                    }
                }
                if (warp >= 4) {
                    mbarrier_arrive(ring_empty_addr + (slot) * 8);
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                mbarrier_arrive(norm_free_addr);
            }
            if (bid < 32) {
                {
                    int query_19 = bid / 32;
                    int _min_25 = ((SelectContext[0] + query_19) < (2048) ? (SelectContext[0] + query_19) : (2048));
                    int live = _min_25;
                    if (live > bid % 32 * 64) {
                        unsigned int tag_high_2 = tag_1 << 16;
                        {
                            #pragma unroll 1
                            for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                                int chunk_2 = tid;
                                int first_2 = 6656 + query_19 * 8192 + chunk_2 * 8;
                                if (chunk_2 >= 1024) {
                                    first_2 = 5632 + query_19 * 1024 + (chunk_2 - 1024) * 8;
                                }
                                int first_0 = first_2;
                                uint32_t _sysv_ld_22[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_22[0]), "=r"(_sysv_ld_22[1]), "=r"(_sysv_ld_22[2]), "=r"(_sysv_ld_22[3]) : "l"(Handoff + first_0) : "memory");
                                uint32_t _sysv_ld_23[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_23[0]), "=r"(_sysv_ld_23[1]), "=r"(_sysv_ld_23[2]), "=r"(_sysv_ld_23[3]) : "l"(Handoff + (first_0 + 4)) : "memory");
                                int chunk_1_1 = tid + 256;
                                if (chunk_1_1 >= 1152) {
                                    chunk_1_1 = tid;
                                }
                                int first_2_1 = 6656 + query_19 * 8192 + chunk_1_1 * 8;
                                if (chunk_1_1 >= 1024) {
                                    first_2_1 = 5632 + query_19 * 1024 + (chunk_1_1 - 1024) * 8;
                                }
                                int first_3 = first_2_1;
                                uint32_t _sysv_ld_24[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_24[0]), "=r"(_sysv_ld_24[1]), "=r"(_sysv_ld_24[2]), "=r"(_sysv_ld_24[3]) : "l"(Handoff + first_3) : "memory");
                                uint32_t _sysv_ld_25[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_25[0]), "=r"(_sysv_ld_25[1]), "=r"(_sysv_ld_25[2]), "=r"(_sysv_ld_25[3]) : "l"(Handoff + (first_3 + 4)) : "memory");
                                int chunk_4 = tid + 512;
                                if (chunk_4 >= 1152) {
                                    chunk_4 = tid;
                                }
                                int first_5 = 6656 + query_19 * 8192 + chunk_4 * 8;
                                if (chunk_4 >= 1024) {
                                    first_5 = 5632 + query_19 * 1024 + (chunk_4 - 1024) * 8;
                                }
                                int first_6 = first_5;
                                uint32_t _sysv_ld_26[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_26[0]), "=r"(_sysv_ld_26[1]), "=r"(_sysv_ld_26[2]), "=r"(_sysv_ld_26[3]) : "l"(Handoff + first_6) : "memory");
                                uint32_t _sysv_ld_27[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_27[0]), "=r"(_sysv_ld_27[1]), "=r"(_sysv_ld_27[2]), "=r"(_sysv_ld_27[3]) : "l"(Handoff + (first_6 + 4)) : "memory");
                                int chunk_7 = tid + 768;
                                if (chunk_7 >= 1152) {
                                    chunk_7 = tid;
                                }
                                int first_8 = 6656 + query_19 * 8192 + chunk_7 * 8;
                                if (chunk_7 >= 1024) {
                                    first_8 = 5632 + query_19 * 1024 + (chunk_7 - 1024) * 8;
                                }
                                int first_9 = first_8;
                                uint32_t _sysv_ld_28[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_28[0]), "=r"(_sysv_ld_28[1]), "=r"(_sysv_ld_28[2]), "=r"(_sysv_ld_28[3]) : "l"(Handoff + first_9) : "memory");
                                uint32_t _sysv_ld_29[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_29[0]), "=r"(_sysv_ld_29[1]), "=r"(_sysv_ld_29[2]), "=r"(_sysv_ld_29[3]) : "l"(Handoff + (first_9 + 4)) : "memory");
                                int chunk_10 = tid + 1024;
                                if (chunk_10 >= 1152) {
                                    chunk_10 = tid;
                                }
                                int first_11 = 6656 + query_19 * 8192 + chunk_10 * 8;
                                if (chunk_10 >= 1024) {
                                    first_11 = 5632 + query_19 * 1024 + (chunk_10 - 1024) * 8;
                                }
                                int first_12 = first_11;
                                uint32_t _sysv_ld_30[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_30[0]), "=r"(_sysv_ld_30[1]), "=r"(_sysv_ld_30[2]), "=r"(_sysv_ld_30[3]) : "l"(Handoff + first_12) : "memory");
                                uint32_t _sysv_ld_31[4];
                                asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_31[0]), "=r"(_sysv_ld_31[1]), "=r"(_sysv_ld_31[2]), "=r"(_sysv_ld_31[3]) : "l"(Handoff + (first_12 + 4)) : "memory");
                                unsigned int stale_2 = 0;
                                stale_2 = stale_2 | _sysv_ld_22[0] & 4294901760u ^ tag_high_2 | _sysv_ld_23[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_22[1] & 4294901760u ^ tag_high_2 | _sysv_ld_23[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_22[2] & 4294901760u ^ tag_high_2 | _sysv_ld_23[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_22[3] & 4294901760u ^ tag_high_2 | _sysv_ld_23[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_24[0] & 4294901760u ^ tag_high_2 | _sysv_ld_25[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_24[1] & 4294901760u ^ tag_high_2 | _sysv_ld_25[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_24[2] & 4294901760u ^ tag_high_2 | _sysv_ld_25[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_24[3] & 4294901760u ^ tag_high_2 | _sysv_ld_25[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_26[0] & 4294901760u ^ tag_high_2 | _sysv_ld_27[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_26[1] & 4294901760u ^ tag_high_2 | _sysv_ld_27[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_26[2] & 4294901760u ^ tag_high_2 | _sysv_ld_27[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_26[3] & 4294901760u ^ tag_high_2 | _sysv_ld_27[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_28[0] & 4294901760u ^ tag_high_2 | _sysv_ld_29[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_28[1] & 4294901760u ^ tag_high_2 | _sysv_ld_29[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_28[2] & 4294901760u ^ tag_high_2 | _sysv_ld_29[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_28[3] & 4294901760u ^ tag_high_2 | _sysv_ld_29[3] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_30[0] & 4294901760u ^ tag_high_2 | _sysv_ld_31[0] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_30[1] & 4294901760u ^ tag_high_2 | _sysv_ld_31[1] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_30[2] & 4294901760u ^ tag_high_2 | _sysv_ld_31[2] & 4294901760u ^ tag_high_2;
                                stale_2 = stale_2 | _sysv_ld_30[3] & 4294901760u ^ tag_high_2 | _sysv_ld_31[3] & 4294901760u ^ tag_high_2;
                                if (stale_2 == 0) {
                                    int chunk_0_2 = tid;
                                    if (chunk_0_2 < 1152) {
                                        if (chunk_0_2 < 1024) {
                                            int head_1 = chunk_0_2 / 64;
                                            int group_9 = chunk_0_2 % 64 / 2 * 16;
                                            int half = chunk_0_2 % 2 * 8;
                                            uint32_t _prmt_b32_57;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_57) : "r"(_sysv_ld_22[0]), "r"(_sysv_ld_22[1]));
                                            uint32_t _prmt_b32_58;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_58) : "r"(_sysv_ld_23[0]), "r"(_sysv_ld_23[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_9 / 64 * 2048 + head_1 * 128 + (group_9 % 64 * 2 ^ head_1 % 8 * 16) + half)), "r"(_prmt_b32_57), "r"(_prmt_b32_58) : "memory");
                                            uint32_t _prmt_b32_59;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_59) : "r"(_sysv_ld_22[2]), "r"(_sysv_ld_22[3]));
                                            uint32_t _prmt_b32_60;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_60) : "r"(_sysv_ld_23[2]), "r"(_sysv_ld_23[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_9 + 8) / 64 * 2048 + head_1 * 128 + ((group_9 + 8) % 64 * 2 ^ head_1 % 8 * 16) + half)), "r"(_prmt_b32_59), "r"(_prmt_b32_60) : "memory");
                                        }
                                        if (chunk_0_2 >= 1024) {
                                            int head_2 = chunk_0_2 / 64;
                                            int col = chunk_0_2 % 64 * 8;
                                            int offset = col / 64 * 2048 + head_2 * 128 + (col % 64 * 2 ^ head_2 % 8 * 16);
                                            if (chunk_0_2 >= 1024) {
                                                int lane_0 = chunk_0_2 - 1024;
                                                offset = 16384 + lane_0 / 8 * 128 + (lane_0 % 8 ^ lane_0 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_61;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_61) : "r"(_sysv_ld_22[0]), "r"(_sysv_ld_22[1]));
                                            uint32_t _prmt_b32_62;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_62) : "r"(_sysv_ld_22[2]), "r"(_sysv_ld_22[3]));
                                            uint32_t _prmt_b32_63;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_63) : "r"(_sysv_ld_23[0]), "r"(_sysv_ld_23[1]));
                                            uint32_t _prmt_b32_64;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_64) : "r"(_sysv_ld_23[2]), "r"(_sysv_ld_23[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset), "r"(_prmt_b32_61), "r"(_prmt_b32_62), "r"(_prmt_b32_63), "r"(_prmt_b32_64) : "memory");
                                        }
                                    }
                                    int chunk_2_1 = tid + 256;
                                    if (chunk_2_1 < 1152) {
                                        if (chunk_2_1 < 1024) {
                                            int head_3 = chunk_2_1 / 64;
                                            int group_11 = chunk_2_1 % 64 / 2 * 16;
                                            int half_1 = chunk_2_1 % 2 * 8;
                                            uint32_t _prmt_b32_65;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_65) : "r"(_sysv_ld_24[0]), "r"(_sysv_ld_24[1]));
                                            uint32_t _prmt_b32_66;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_66) : "r"(_sysv_ld_25[0]), "r"(_sysv_ld_25[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_11 / 64 * 2048 + head_3 * 128 + (group_11 % 64 * 2 ^ head_3 % 8 * 16) + half_1)), "r"(_prmt_b32_65), "r"(_prmt_b32_66) : "memory");
                                            uint32_t _prmt_b32_67;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_67) : "r"(_sysv_ld_24[2]), "r"(_sysv_ld_24[3]));
                                            uint32_t _prmt_b32_68;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_68) : "r"(_sysv_ld_25[2]), "r"(_sysv_ld_25[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_11 + 8) / 64 * 2048 + head_3 * 128 + ((group_11 + 8) % 64 * 2 ^ head_3 % 8 * 16) + half_1)), "r"(_prmt_b32_67), "r"(_prmt_b32_68) : "memory");
                                        }
                                        if (chunk_2_1 >= 1024) {
                                            int head_4 = chunk_2_1 / 64;
                                            int col_1 = chunk_2_1 % 64 * 8;
                                            int offset_1 = col_1 / 64 * 2048 + head_4 * 128 + (col_1 % 64 * 2 ^ head_4 % 8 * 16);
                                            if (chunk_2_1 >= 1024) {
                                                int lane_0_1 = chunk_2_1 - 1024;
                                                offset_1 = 16384 + lane_0_1 / 8 * 128 + (lane_0_1 % 8 ^ lane_0_1 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_69;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_69) : "r"(_sysv_ld_24[0]), "r"(_sysv_ld_24[1]));
                                            uint32_t _prmt_b32_70;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_70) : "r"(_sysv_ld_24[2]), "r"(_sysv_ld_24[3]));
                                            uint32_t _prmt_b32_71;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_71) : "r"(_sysv_ld_25[0]), "r"(_sysv_ld_25[1]));
                                            uint32_t _prmt_b32_72;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_72) : "r"(_sysv_ld_25[2]), "r"(_sysv_ld_25[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_1), "r"(_prmt_b32_69), "r"(_prmt_b32_70), "r"(_prmt_b32_71), "r"(_prmt_b32_72) : "memory");
                                        }
                                    }
                                    int chunk_3 = tid + 512;
                                    if (chunk_3 < 1152) {
                                        if (chunk_3 < 1024) {
                                            int head_5 = chunk_3 / 64;
                                            int group_13 = chunk_3 % 64 / 2 * 16;
                                            int half_2 = chunk_3 % 2 * 8;
                                            uint32_t _prmt_b32_73;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_73) : "r"(_sysv_ld_26[0]), "r"(_sysv_ld_26[1]));
                                            uint32_t _prmt_b32_74;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_74) : "r"(_sysv_ld_27[0]), "r"(_sysv_ld_27[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_13 / 64 * 2048 + head_5 * 128 + (group_13 % 64 * 2 ^ head_5 % 8 * 16) + half_2)), "r"(_prmt_b32_73), "r"(_prmt_b32_74) : "memory");
                                            uint32_t _prmt_b32_75;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_75) : "r"(_sysv_ld_26[2]), "r"(_sysv_ld_26[3]));
                                            uint32_t _prmt_b32_76;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_76) : "r"(_sysv_ld_27[2]), "r"(_sysv_ld_27[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_13 + 8) / 64 * 2048 + head_5 * 128 + ((group_13 + 8) % 64 * 2 ^ head_5 % 8 * 16) + half_2)), "r"(_prmt_b32_75), "r"(_prmt_b32_76) : "memory");
                                        }
                                        if (chunk_3 >= 1024) {
                                            int head_6 = chunk_3 / 64;
                                            int col_2 = chunk_3 % 64 * 8;
                                            int offset_2 = col_2 / 64 * 2048 + head_6 * 128 + (col_2 % 64 * 2 ^ head_6 % 8 * 16);
                                            if (chunk_3 >= 1024) {
                                                int lane_0_2 = chunk_3 - 1024;
                                                offset_2 = 16384 + lane_0_2 / 8 * 128 + (lane_0_2 % 8 ^ lane_0_2 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_77;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_77) : "r"(_sysv_ld_26[0]), "r"(_sysv_ld_26[1]));
                                            uint32_t _prmt_b32_78;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_78) : "r"(_sysv_ld_26[2]), "r"(_sysv_ld_26[3]));
                                            uint32_t _prmt_b32_79;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_79) : "r"(_sysv_ld_27[0]), "r"(_sysv_ld_27[1]));
                                            uint32_t _prmt_b32_80;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_80) : "r"(_sysv_ld_27[2]), "r"(_sysv_ld_27[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_2), "r"(_prmt_b32_77), "r"(_prmt_b32_78), "r"(_prmt_b32_79), "r"(_prmt_b32_80) : "memory");
                                        }
                                    }
                                    int chunk_5 = tid + 768;
                                    if (chunk_5 < 1152) {
                                        if (chunk_5 < 1024) {
                                            int head_7 = chunk_5 / 64;
                                            int group_15 = chunk_5 % 64 / 2 * 16;
                                            int half_3 = chunk_5 % 2 * 8;
                                            uint32_t _prmt_b32_81;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_81) : "r"(_sysv_ld_28[0]), "r"(_sysv_ld_28[1]));
                                            uint32_t _prmt_b32_82;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_82) : "r"(_sysv_ld_29[0]), "r"(_sysv_ld_29[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_15 / 64 * 2048 + head_7 * 128 + (group_15 % 64 * 2 ^ head_7 % 8 * 16) + half_3)), "r"(_prmt_b32_81), "r"(_prmt_b32_82) : "memory");
                                            uint32_t _prmt_b32_83;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_83) : "r"(_sysv_ld_28[2]), "r"(_sysv_ld_28[3]));
                                            uint32_t _prmt_b32_84;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_84) : "r"(_sysv_ld_29[2]), "r"(_sysv_ld_29[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_15 + 8) / 64 * 2048 + head_7 * 128 + ((group_15 + 8) % 64 * 2 ^ head_7 % 8 * 16) + half_3)), "r"(_prmt_b32_83), "r"(_prmt_b32_84) : "memory");
                                        }
                                        if (chunk_5 >= 1024) {
                                            int head_8 = chunk_5 / 64;
                                            int col_3 = chunk_5 % 64 * 8;
                                            int offset_3 = col_3 / 64 * 2048 + head_8 * 128 + (col_3 % 64 * 2 ^ head_8 % 8 * 16);
                                            if (chunk_5 >= 1024) {
                                                int lane_0_3 = chunk_5 - 1024;
                                                offset_3 = 16384 + lane_0_3 / 8 * 128 + (lane_0_3 % 8 ^ lane_0_3 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_85;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_85) : "r"(_sysv_ld_28[0]), "r"(_sysv_ld_28[1]));
                                            uint32_t _prmt_b32_86;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_86) : "r"(_sysv_ld_28[2]), "r"(_sysv_ld_28[3]));
                                            uint32_t _prmt_b32_87;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_87) : "r"(_sysv_ld_29[0]), "r"(_sysv_ld_29[1]));
                                            uint32_t _prmt_b32_88;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_88) : "r"(_sysv_ld_29[2]), "r"(_sysv_ld_29[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_3), "r"(_prmt_b32_85), "r"(_prmt_b32_86), "r"(_prmt_b32_87), "r"(_prmt_b32_88) : "memory");
                                        }
                                    }
                                    int chunk_6 = tid + 1024;
                                    if (chunk_6 < 1152) {
                                        if (chunk_6 < 1024) {
                                            int head_9 = chunk_6 / 64;
                                            int group_17 = chunk_6 % 64 / 2 * 16;
                                            int half_4 = chunk_6 % 2 * 8;
                                            uint32_t _prmt_b32_89;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_89) : "r"(_sysv_ld_30[0]), "r"(_sysv_ld_30[1]));
                                            uint32_t _prmt_b32_90;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_90) : "r"(_sysv_ld_31[0]), "r"(_sysv_ld_31[1]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)(group_17 / 64 * 2048 + head_9 * 128 + (group_17 % 64 * 2 ^ head_9 % 8 * 16) + half_4)), "r"(_prmt_b32_89), "r"(_prmt_b32_90) : "memory");
                                            uint32_t _prmt_b32_91;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_91) : "r"(_sysv_ld_30[2]), "r"(_sysv_ld_30[3]));
                                            uint32_t _prmt_b32_92;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_92) : "r"(_sysv_ld_31[2]), "r"(_sysv_ld_31[3]));
                                            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(operand_bytes_addr + (unsigned int)((group_17 + 8) / 64 * 2048 + head_9 * 128 + ((group_17 + 8) % 64 * 2 ^ head_9 % 8 * 16) + half_4)), "r"(_prmt_b32_91), "r"(_prmt_b32_92) : "memory");
                                        }
                                        if (chunk_6 >= 1024) {
                                            int head_10 = chunk_6 / 64;
                                            int col_4 = chunk_6 % 64 * 8;
                                            int offset_4 = col_4 / 64 * 2048 + head_10 * 128 + (col_4 % 64 * 2 ^ head_10 % 8 * 16);
                                            if (chunk_6 >= 1024) {
                                                int lane_0_4 = chunk_6 - 1024;
                                                offset_4 = 16384 + lane_0_4 / 8 * 128 + (lane_0_4 % 8 ^ lane_0_4 / 8 % 8) * 16;
                                            }
                                            uint32_t _prmt_b32_93;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_93) : "r"(_sysv_ld_30[0]), "r"(_sysv_ld_30[1]));
                                            uint32_t _prmt_b32_94;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_94) : "r"(_sysv_ld_30[2]), "r"(_sysv_ld_30[3]));
                                            uint32_t _prmt_b32_95;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_95) : "r"(_sysv_ld_31[0]), "r"(_sysv_ld_31[1]));
                                            uint32_t _prmt_b32_96;
                                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_96) : "r"(_sysv_ld_31[2]), "r"(_sysv_ld_31[3]));
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(operand_bytes_addr + (unsigned int)offset_4), "r"(_prmt_b32_93), "r"(_prmt_b32_94), "r"(_prmt_b32_95), "r"(_prmt_b32_96) : "memory");
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    int query_0 = bid / 32;
                    int split = bid % 32;
                    int context = CurPos[0] + query_0 + 1;
                    context = SelectContext[0] + query_0;
                    int _min_26 = ((context) < (2048) ? (context) : (2048));
                    int score_count = _min_26;
                    int split_count = (score_count + 64 - 1) / 64;
                    int active = (int)(split < split_count);
                    int index_sequence = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 : ((bid < 82) ? 12 : 0));
                    int first_4 = index_sequence + 1;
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
                            int row_3 = lane % 16;
                            int col_5 = frag * 16 + lane / 16 * 8;
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(q_page[frag * 4]), "=r"(q_page[frag * 4 + 1]), "=r"(q_page[frag * 4 + 2]), "=r"(q_page[frag * 4 + 3])
                                : "r"(ring_addr - 16384 + 180224 + (unsigned int)(row_3 * 128) + (unsigned int)(col_5 * 2 ^ (row_3 & 7) << 4))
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
                        mbarrier_wait(ring_full_addr + (first_4 % 4) * 8, first_4 / 4 % 2);
                        mbarrier_wait(ring_full_addr + (last % 4) * 8, last / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        unsigned int k_words[4];
                        #pragma unroll
                        for (int block = 0; block < 4; block++) {
                            #pragma unroll
                            for (int half_5 = 0; half_5 < 2; half_5++) {
                                int row_4 = key_base + lane % 8;
                                int unit = half_5 * 4 + lane / 8;
                                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                    : "=r"(k_words[0]), "=r"(k_words[1]), "=r"(k_words[2]), "=r"(k_words[3])
                                    : "r"(ring_addr + (unsigned int)(first_4 % 4 * 36864) + (unsigned int)(block * 8192) + (unsigned int)(row_4 * 128) + (unsigned int)(unit * 16 ^ (row_4 & 7) << 4))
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
                                for (int chunk_9 = 0; chunk_9 < 4; chunk_9++) {
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                        : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                                        : "r"((q_page + chunk_9 * 4)[0]), "r"((q_page + chunk_9 * 4)[1]), "r"((q_page + chunk_9 * 4)[2]), "r"((q_page + chunk_9 * 4)[3]), "r"((k_page + chunk_9 * 2)[0]), "r"((k_page + chunk_9 * 2)[1]));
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
                        float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, max_lo, 1);
                        float _max_2 = max_noftz(max_lo, _shfl_xor_2);
                        max_lo = _max_2;
                        float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, max_hi, 1);
                        float _max_3 = max_noftz(max_hi, _shfl_xor_3);
                        max_hi = _max_3;
                        float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, max_lo, 2);
                        float _max_4 = max_noftz(max_lo, _shfl_xor_4);
                        max_lo = _max_4;
                        float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, max_hi, 2);
                        float _max_5 = max_noftz(max_hi, _shfl_xor_5);
                        max_hi = _max_5;
                        if (quad == 0) {
                            asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(pairs_addr + (unsigned int)((warp * 16 + 2 * head_lo) * 4)), "f"(max_lo), "f"(max_hi) : "memory");
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float head_max[2];
                        head_max[0] = -3.4028234663852886e+38f;
                        head_max[1] = -3.4028234663852886e+38f;
                        #pragma unroll
                        for (int warp_5 = 0; warp_5 < 8; warp_5++) {
                            float _pairs_reg_0[2];
                            {
                                const float* _smem_ptr = reinterpret_cast<const float*>(pairs);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _pairs_reg_0[_lr] = _smem_ptr[(warp_5 * 16 + 2 * head_lo) + _lr];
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
                        float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, sum_lo, 1);
                        sum_lo = sum_lo + _shfl_xor_6;
                        float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, sum_hi, 1);
                        sum_hi = sum_hi + _shfl_xor_7;
                        float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, sum_lo, 2);
                        sum_lo = sum_lo + _shfl_xor_8;
                        float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, sum_hi, 2);
                        sum_hi = sum_hi + _shfl_xor_9;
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
                        smem_v18[(26624 + head_lo * 128 + (col_7 * 2 ^ (head_lo & 7) << 4)) / 4] = packed_p[0];
                        int within_0 = key_lo_p % 16;
                        int col_1_1 = key_lo_p / 16 * 16 + within_0 / 4 * 2 + within_0 / 2 % 2 * 8;
                        smem_v18[(26624 + (head_lo + 8) * 128 + (col_1_1 * 2 ^ (head_lo + 8 & 7) << 4)) / 4] = packed_p[1];
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        float head_sum[2];
                        head_sum[0] = 0.0f;
                        head_sum[1] = 0.0f;
                        #pragma unroll
                        for (int warp_6 = 0; warp_6 < 8; warp_6++) {
                            float _pairs_reg_1[2];
                            {
                                const float* _smem_ptr = reinterpret_cast<const float*>(pairs);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _pairs_reg_1[_lr] = _smem_ptr[(warp_6 * 16 + 2 * head_lo) + _lr];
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
                                int row_5 = key_frag * 16 + lane % 16;
                                asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0, %1}, [%2];\n"
                                    : "=r"(v_words[0]), "=r"(v_words[1])
                                    : "r"(ring_addr + (unsigned int)(first_4 % 4 * 36864) + (unsigned int)(block_1 * 8192) + (unsigned int)(row_5 * 128) + (unsigned int)(warp * 16 ^ (row_5 & 7) << 4))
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
                                float _fma_9 = __fmaf_rn(head_max[half_6], 0.09016843885183334f, _log2_0);
                                head_lse[half_6] = _fma_9;
                            }
                        }
                        int partial_base = (query_0 * 32 + split) * 16 * 512;
                        #pragma unroll
                        for (int plane = 0; plane < 8; plane++) {
                            #pragma unroll
                            for (int half_7 = 0; half_7 < 2; half_7++) {
                                int head_11 = head_lo + 8 * half_7;
                                int dim_1 = plane * 64 + warp * 8 + 2 * quad;
                                dim_1 = plane / 2 * 128 + warp * 16 + plane % 2 * 8 + 2 * quad;
                                if (head_11 < 16) {
                                    float normalized_4[2];
                                    normalized_4[0] = output[plane * 4 + 2 * half_7] * head_inverse[half_7];
                                    normalized_4[1] = output[plane * 4 + (2 * half_7 + 1)] * head_inverse[half_7];
                                    {
                                        float2 _v2 = make_float2(normalized_4[0 + 0], normalized_4[0 + 1]);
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
                                    PartialLSE[(query_0 * 32 + split) * 16 + head_12] = head_lse[half_8];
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
                    int index_sequence_1 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 : ((bid < 82) ? 12 : 0));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_1 + 1) % 4) * 8);
                    mbarrier_arrive(ring_empty_addr + ((index_sequence_1 + 2) % 4) * 8);
                }
            }
            if (bid < 128) {
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int head_13 = bid / 8;
                int context_1 = CurPos[0] + 1;
                context_1 = SelectContext[0];
                int _min_63 = ((context_1) < (2048) ? (context_1) : (2048));
                int split_count_1 = (_min_63 + 64 - 1) / 64;
                if (warp == 0) {
                    float lse = -3.4028234663852886e+38f;
                    if (split_count_1 > lane) {
                        lse = PartialLSE[lane * 16 + head_13];
                    }
                    float maximum = lse;
                    #pragma unroll
                    for (int step_3 = 0; step_3 < 5; step_3++) {
                        float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, maximum, 16 >> step_3);
                        float _max_18 = max_noftz(maximum, _shfl_xor_22);
                        maximum = _max_18;
                    }
                    float _exp2_6 = approx_exp2_noftz(lse - maximum);
                    float mass = _exp2_6;
                    float total_4 = mass;
                    #pragma unroll
                    for (int step_4 = 0; step_4 < 5; step_4++) {
                        float _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, total_4, 16 >> step_4);
                        total_4 = total_4 + _shfl_xor_23;
                    }
                    float _log2_4;
                    asm volatile("lg2.approx.f32 %0, %1;" : "=f"(_log2_4) : "f"(total_4));
                    float global_lse = maximum + _log2_4;
                    float weight_out = 0.0f;
                    if (split_count_1 > lane) {
                        float _exp2_7 = approx_exp2_noftz(lse - global_lse);
                        weight_out = _exp2_7;
                    }
                    merge_weights[lane] = weight_out;
                }
                int dims = tid % 128 * 4;
                int split_base = tid / 128 * 16;
                int _min_64 = ((split_base) < (split_count_1 - 1) ? (split_base) : (split_count_1 - 1));
                int split_1 = _min_64;
                float _vec_load_4[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_1 * 16 + head_13) * 512 + dims);
                    _vec_load_4[0 + 0] = _v4.x;
                    _vec_load_4[0 + 1] = _v4.y;
                    _vec_load_4[0 + 2] = _v4.z;
                    _vec_load_4[0 + 3] = _v4.w;
                }
                int _min_65 = ((split_base + 1) < (split_count_1 - 1) ? (split_base + 1) : (split_count_1 - 1));
                int split_0 = _min_65;
                float _vec_load_5[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_0 * 16 + head_13) * 512 + dims);
                    _vec_load_5[0 + 0] = _v4.x;
                    _vec_load_5[0 + 1] = _v4.y;
                    _vec_load_5[0 + 2] = _v4.z;
                    _vec_load_5[0 + 3] = _v4.w;
                }
                int _min_66 = ((split_base + 2) < (split_count_1 - 1) ? (split_base + 2) : (split_count_1 - 1));
                int split_1_1 = _min_66;
                float _vec_load_6[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_1_1 * 16 + head_13) * 512 + dims);
                    _vec_load_6[0 + 0] = _v4.x;
                    _vec_load_6[0 + 1] = _v4.y;
                    _vec_load_6[0 + 2] = _v4.z;
                    _vec_load_6[0 + 3] = _v4.w;
                }
                int _min_67 = ((split_base + 3) < (split_count_1 - 1) ? (split_base + 3) : (split_count_1 - 1));
                int split_2 = _min_67;
                float _vec_load_7[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_2 * 16 + head_13) * 512 + dims);
                    _vec_load_7[0 + 0] = _v4.x;
                    _vec_load_7[0 + 1] = _v4.y;
                    _vec_load_7[0 + 2] = _v4.z;
                    _vec_load_7[0 + 3] = _v4.w;
                }
                int _min_68 = ((split_base + 4) < (split_count_1 - 1) ? (split_base + 4) : (split_count_1 - 1));
                int split_3 = _min_68;
                float _vec_load_8[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_3 * 16 + head_13) * 512 + dims);
                    _vec_load_8[0 + 0] = _v4.x;
                    _vec_load_8[0 + 1] = _v4.y;
                    _vec_load_8[0 + 2] = _v4.z;
                    _vec_load_8[0 + 3] = _v4.w;
                }
                int _min_69 = ((split_base + 5) < (split_count_1 - 1) ? (split_base + 5) : (split_count_1 - 1));
                int split_4 = _min_69;
                float _vec_load_9[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_4 * 16 + head_13) * 512 + dims);
                    _vec_load_9[0 + 0] = _v4.x;
                    _vec_load_9[0 + 1] = _v4.y;
                    _vec_load_9[0 + 2] = _v4.z;
                    _vec_load_9[0 + 3] = _v4.w;
                }
                int _min_70 = ((split_base + 6) < (split_count_1 - 1) ? (split_base + 6) : (split_count_1 - 1));
                int split_5 = _min_70;
                float _vec_load_10[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_5 * 16 + head_13) * 512 + dims);
                    _vec_load_10[0 + 0] = _v4.x;
                    _vec_load_10[0 + 1] = _v4.y;
                    _vec_load_10[0 + 2] = _v4.z;
                    _vec_load_10[0 + 3] = _v4.w;
                }
                int _min_71 = ((split_base + 7) < (split_count_1 - 1) ? (split_base + 7) : (split_count_1 - 1));
                int split_6 = _min_71;
                float _vec_load_11[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_6 * 16 + head_13) * 512 + dims);
                    _vec_load_11[0 + 0] = _v4.x;
                    _vec_load_11[0 + 1] = _v4.y;
                    _vec_load_11[0 + 2] = _v4.z;
                    _vec_load_11[0 + 3] = _v4.w;
                }
                int _min_72 = ((split_base + 8) < (split_count_1 - 1) ? (split_base + 8) : (split_count_1 - 1));
                int split_7 = _min_72;
                float _vec_load_12[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_7 * 16 + head_13) * 512 + dims);
                    _vec_load_12[0 + 0] = _v4.x;
                    _vec_load_12[0 + 1] = _v4.y;
                    _vec_load_12[0 + 2] = _v4.z;
                    _vec_load_12[0 + 3] = _v4.w;
                }
                int _min_73 = ((split_base + 9) < (split_count_1 - 1) ? (split_base + 9) : (split_count_1 - 1));
                int split_8 = _min_73;
                float _vec_load_13[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_8 * 16 + head_13) * 512 + dims);
                    _vec_load_13[0 + 0] = _v4.x;
                    _vec_load_13[0 + 1] = _v4.y;
                    _vec_load_13[0 + 2] = _v4.z;
                    _vec_load_13[0 + 3] = _v4.w;
                }
                int _min_74 = ((split_base + 10) < (split_count_1 - 1) ? (split_base + 10) : (split_count_1 - 1));
                int split_9 = _min_74;
                float _vec_load_14[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_9 * 16 + head_13) * 512 + dims);
                    _vec_load_14[0 + 0] = _v4.x;
                    _vec_load_14[0 + 1] = _v4.y;
                    _vec_load_14[0 + 2] = _v4.z;
                    _vec_load_14[0 + 3] = _v4.w;
                }
                int _min_75 = ((split_base + 11) < (split_count_1 - 1) ? (split_base + 11) : (split_count_1 - 1));
                int split_10 = _min_75;
                float _vec_load_15[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_10 * 16 + head_13) * 512 + dims);
                    _vec_load_15[0 + 0] = _v4.x;
                    _vec_load_15[0 + 1] = _v4.y;
                    _vec_load_15[0 + 2] = _v4.z;
                    _vec_load_15[0 + 3] = _v4.w;
                }
                int _min_76 = ((split_base + 12) < (split_count_1 - 1) ? (split_base + 12) : (split_count_1 - 1));
                int split_11 = _min_76;
                float _vec_load_16[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_11 * 16 + head_13) * 512 + dims);
                    _vec_load_16[0 + 0] = _v4.x;
                    _vec_load_16[0 + 1] = _v4.y;
                    _vec_load_16[0 + 2] = _v4.z;
                    _vec_load_16[0 + 3] = _v4.w;
                }
                int _min_77 = ((split_base + 13) < (split_count_1 - 1) ? (split_base + 13) : (split_count_1 - 1));
                int split_12 = _min_77;
                float _vec_load_17[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_12 * 16 + head_13) * 512 + dims);
                    _vec_load_17[0 + 0] = _v4.x;
                    _vec_load_17[0 + 1] = _v4.y;
                    _vec_load_17[0 + 2] = _v4.z;
                    _vec_load_17[0 + 3] = _v4.w;
                }
                int _min_78 = ((split_base + 14) < (split_count_1 - 1) ? (split_base + 14) : (split_count_1 - 1));
                int split_13 = _min_78;
                float _vec_load_18[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_13 * 16 + head_13) * 512 + dims);
                    _vec_load_18[0 + 0] = _v4.x;
                    _vec_load_18[0 + 1] = _v4.y;
                    _vec_load_18[0 + 2] = _v4.z;
                    _vec_load_18[0 + 3] = _v4.w;
                }
                int _min_79 = ((split_base + 15) < (split_count_1 - 1) ? (split_base + 15) : (split_count_1 - 1));
                int split_14 = _min_79;
                float _vec_load_19[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(PartialO + (split_14 * 16 + head_13) * 512 + dims);
                    _vec_load_19[0 + 0] = _v4.x;
                    _vec_load_19[0 + 1] = _v4.y;
                    _vec_load_19[0 + 2] = _v4.z;
                    _vec_load_19[0 + 3] = _v4.w;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float value_2[4];
                #pragma unroll
                for (int item_11 = 0; item_11 < 4; item_11++) {
                    value_2[item_11] = 0.0f;
                }
                float weight = merge_weights[split_base];
                #pragma unroll
                for (int item_12 = 0; item_12 < 4; item_12++) {
                    float _fma_43 = __fmaf_rn(_vec_load_4[item_12], weight, value_2[item_12]);
                    value_2[item_12] = _fma_43;
                }
                float weight_15 = merge_weights[split_base + 1];
                #pragma unroll
                for (int item_13 = 0; item_13 < 4; item_13++) {
                    float _fma_44 = __fmaf_rn(_vec_load_5[item_13], weight_15, value_2[item_13]);
                    value_2[item_13] = _fma_44;
                }
                float weight_16 = merge_weights[split_base + 2];
                #pragma unroll
                for (int item_14 = 0; item_14 < 4; item_14++) {
                    float _fma_45 = __fmaf_rn(_vec_load_6[item_14], weight_16, value_2[item_14]);
                    value_2[item_14] = _fma_45;
                }
                float weight_17 = merge_weights[split_base + 3];
                #pragma unroll
                for (int item_15 = 0; item_15 < 4; item_15++) {
                    float _fma_46 = __fmaf_rn(_vec_load_7[item_15], weight_17, value_2[item_15]);
                    value_2[item_15] = _fma_46;
                }
                float weight_18 = merge_weights[split_base + 4];
                #pragma unroll
                for (int item_16 = 0; item_16 < 4; item_16++) {
                    float _fma_47 = __fmaf_rn(_vec_load_8[item_16], weight_18, value_2[item_16]);
                    value_2[item_16] = _fma_47;
                }
                float weight_19 = merge_weights[split_base + 5];
                #pragma unroll
                for (int item_17 = 0; item_17 < 4; item_17++) {
                    float _fma_48 = __fmaf_rn(_vec_load_9[item_17], weight_19, value_2[item_17]);
                    value_2[item_17] = _fma_48;
                }
                float weight_20 = merge_weights[split_base + 6];
                #pragma unroll
                for (int item_18 = 0; item_18 < 4; item_18++) {
                    float _fma_49 = __fmaf_rn(_vec_load_10[item_18], weight_20, value_2[item_18]);
                    value_2[item_18] = _fma_49;
                }
                float weight_21 = merge_weights[split_base + 7];
                #pragma unroll
                for (int item_19 = 0; item_19 < 4; item_19++) {
                    float _fma_50 = __fmaf_rn(_vec_load_11[item_19], weight_21, value_2[item_19]);
                    value_2[item_19] = _fma_50;
                }
                float weight_22 = merge_weights[split_base + 8];
                #pragma unroll
                for (int item_20 = 0; item_20 < 4; item_20++) {
                    float _fma_51 = __fmaf_rn(_vec_load_12[item_20], weight_22, value_2[item_20]);
                    value_2[item_20] = _fma_51;
                }
                float weight_23 = merge_weights[split_base + 9];
                #pragma unroll
                for (int item_21 = 0; item_21 < 4; item_21++) {
                    float _fma_52 = __fmaf_rn(_vec_load_13[item_21], weight_23, value_2[item_21]);
                    value_2[item_21] = _fma_52;
                }
                float weight_24 = merge_weights[split_base + 10];
                #pragma unroll
                for (int item_22 = 0; item_22 < 4; item_22++) {
                    float _fma_53 = __fmaf_rn(_vec_load_14[item_22], weight_24, value_2[item_22]);
                    value_2[item_22] = _fma_53;
                }
                float weight_25 = merge_weights[split_base + 11];
                #pragma unroll
                for (int item_23 = 0; item_23 < 4; item_23++) {
                    float _fma_54 = __fmaf_rn(_vec_load_15[item_23], weight_25, value_2[item_23]);
                    value_2[item_23] = _fma_54;
                }
                float weight_26 = merge_weights[split_base + 12];
                #pragma unroll
                for (int item_24 = 0; item_24 < 4; item_24++) {
                    float _fma_55 = __fmaf_rn(_vec_load_16[item_24], weight_26, value_2[item_24]);
                    value_2[item_24] = _fma_55;
                }
                float weight_27 = merge_weights[split_base + 13];
                #pragma unroll
                for (int item_25 = 0; item_25 < 4; item_25++) {
                    float _fma_56 = __fmaf_rn(_vec_load_17[item_25], weight_27, value_2[item_25]);
                    value_2[item_25] = _fma_56;
                }
                float weight_28 = merge_weights[split_base + 14];
                #pragma unroll
                for (int item_26 = 0; item_26 < 4; item_26++) {
                    float _fma_57 = __fmaf_rn(_vec_load_18[item_26], weight_28, value_2[item_26]);
                    value_2[item_26] = _fma_57;
                }
                float weight_29 = merge_weights[split_base + 15];
                #pragma unroll
                for (int item_27 = 0; item_27 < 4; item_27++) {
                    float _fma_58 = __fmaf_rn(_vec_load_19[item_27], weight_29, value_2[item_27]);
                    value_2[item_27] = _fma_58;
                }
                if (tid >= 128) {
                    #pragma unroll
                    for (int item_28 = 0; item_28 < 4; item_28++) {
                        scratch[(tid - 128) * 4 + item_28] = value_2[item_28];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 128) {
                    #pragma unroll
                    for (int item_29 = 0; item_29 < 4; item_29++) {
                        value_2[item_29] = value_2[item_29] + scratch[tid * 4 + item_29];
                    }
                    __nv_bfloat162 _bf16x2_10 = __float22bfloat162_rn(make_float2(value_2[0], value_2[1]));
                    norm_words[dims / 2] = __as_u32(_bf16x2_10);
                    __nv_bfloat162 _bf16x2_11 = __float22bfloat162_rn(make_float2(value_2[2], value_2[3]));
                    norm_words[dims / 2 + 1] = __as_u32(_bf16x2_11);
                    if (bid % 8 == 0) {
                        unsigned int words[4];
                        #pragma unroll
                        for (int item_30 = 0; item_30 < 4; item_30++) {
                            __nv_bfloat162 _bf16x2_12 = __float22bfloat162_rn(make_float2(value_2[item_30], 0.0f));
                            unsigned int low_7 = __as_u32(_bf16x2_12) & 65535;
                            words[item_30] = low_7 | tag_1 << 16;
                        }
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(Handoff + (14848 + head_13 * 512 + dims)), "r"((words)[0]), "r"((words)[1]), "r"((words)[2]), "r"((words)[3]) : "memory");
                    }
                }
            }
            if (bid < 128) {
                if (bid < 128) {
                    int head_14 = bid / 8;
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    float accum_2[12];
                    #pragma unroll
                    for (int m_4 = 0; m_4 < 2; m_4++) {
                        #pragma unroll
                        for (int item_31 = 0; item_31 < 4; item_31++) {
                            accum_2[m_4 * 4 + item_31] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int page_2 = 0; page_2 < 1; page_2++) {
                        mbarrier_wait(tail_full_addr + (page_2) * 8, 0);
                        if (page_2 == 0) {
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int region_2 = ((page_2 == 0) ? 0 : 32768 + (page_2 - 1 - 5 * ((page_2 - 1) / 5)) * 24576 + (page_2 - 1 - 5 * ((page_2 - 1) / 5)) / 4 * 49408);
                        int slot_words_3 = region_2 / 4;
                        unsigned int b_even_3[2];
                        unsigned int b_odd_3[2];
                        int k0_2 = page_2 * 512 + warp * 64;
                        unsigned int _ring_u32_reg_33[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_33[_lr] = _smem_ptr[(slot_words_3 + warp * 4 * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_34[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_34[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4) * 128 + lane * 4) + _lr];
                        }
                        unsigned int pair_even_2[4];
                        unsigned int pair_odd_2[4];
                        int group_19 = lane / 4;
                        int lane_pair_10 = lane % 4;
                        b_even_3[0] = 0;
                        b_even_3[1] = 0;
                        if (group_19 < 1) {
                            int kk_23 = k0_2 + lane_pair_10 * 2;
                            unsigned int _norm_words_reg_50[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_50[_lr] = _smem_ptr[(group_19 * 256 + kk_23 / 2) + _lr];
                            }
                            unsigned int _norm_words_reg_51[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_51[_lr] = _smem_ptr[(group_19 * 256 + kk_23 / 2 + 4) + _lr];
                            }
                            b_even_3[0] = _norm_words_reg_50[0];
                            b_even_3[1] = _norm_words_reg_51[0];
                        }
                        unsigned int _ring_u32_reg_35[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_35[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_36[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_36[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 1) * 128 + lane * 4) + _lr];
                        }
                        int group_0_3 = lane / 4;
                        int lane_pair_1_3 = lane % 4;
                        b_odd_3[0] = 0;
                        b_odd_3[1] = 0;
                        if (group_0_3 < 1) {
                            int kk_24 = k0_2 + 16 + lane_pair_1_3 * 2;
                            unsigned int _norm_words_reg_52[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_52[_lr] = _smem_ptr[(group_0_3 * 256 + kk_24 / 2) + _lr];
                            }
                            unsigned int _norm_words_reg_53[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_53[_lr] = _smem_ptr[(group_0_3 * 256 + kk_24 / 2 + 4) + _lr];
                            }
                            b_odd_3[0] = _norm_words_reg_52[0];
                            b_odd_3[1] = _norm_words_reg_53[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_33[0]), "r"(_ring_u32_reg_33[1]), "r"(_ring_u32_reg_33[2]), "r"(_ring_u32_reg_33[3]), "r"(b_even_3[0]), "r"(b_even_3[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_34[0]), "r"(_ring_u32_reg_34[1]), "r"(_ring_u32_reg_34[2]), "r"(_ring_u32_reg_34[3]), "r"(b_even_3[0]), "r"(b_even_3[1]));
                        unsigned int _ring_u32_reg_37[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_37[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_38[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_38[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 2) * 128 + lane * 4) + _lr];
                        }
                        int group_2_3 = lane / 4;
                        int lane_pair_3_3 = lane % 4;
                        b_even_3[0] = 0;
                        b_even_3[1] = 0;
                        if (group_2_3 < 1) {
                            int kk_25 = k0_2 + 32 + lane_pair_3_3 * 2;
                            unsigned int _norm_words_reg_54[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_54[_lr] = _smem_ptr[(group_2_3 * 256 + kk_25 / 2) + _lr];
                            }
                            unsigned int _norm_words_reg_55[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_55[_lr] = _smem_ptr[(group_2_3 * 256 + kk_25 / 2 + 4) + _lr];
                            }
                            b_even_3[0] = _norm_words_reg_54[0];
                            b_even_3[1] = _norm_words_reg_55[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_35[0]), "r"(_ring_u32_reg_35[1]), "r"(_ring_u32_reg_35[2]), "r"(_ring_u32_reg_35[3]), "r"(b_odd_3[0]), "r"(b_odd_3[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_36[0]), "r"(_ring_u32_reg_36[1]), "r"(_ring_u32_reg_36[2]), "r"(_ring_u32_reg_36[3]), "r"(b_odd_3[0]), "r"(b_odd_3[1]));
                        unsigned int _ring_u32_reg_39[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_39[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_40[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_40[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        int group_4_3 = lane / 4;
                        int lane_pair_5_3 = lane % 4;
                        b_odd_3[0] = 0;
                        b_odd_3[1] = 0;
                        if (group_4_3 < 1) {
                            int kk_26 = k0_2 + 48 + lane_pair_5_3 * 2;
                            unsigned int _norm_words_reg_56[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_56[_lr] = _smem_ptr[(group_4_3 * 256 + kk_26 / 2) + _lr];
                            }
                            unsigned int _norm_words_reg_57[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_57[_lr] = _smem_ptr[(group_4_3 * 256 + kk_26 / 2 + 4) + _lr];
                            }
                            b_odd_3[0] = _norm_words_reg_56[0];
                            b_odd_3[1] = _norm_words_reg_57[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_37[0]), "r"(_ring_u32_reg_37[1]), "r"(_ring_u32_reg_37[2]), "r"(_ring_u32_reg_37[3]), "r"(b_even_3[0]), "r"(b_even_3[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_38[0]), "r"(_ring_u32_reg_38[1]), "r"(_ring_u32_reg_38[2]), "r"(_ring_u32_reg_38[3]), "r"(b_even_3[0]), "r"(b_even_3[1]));
                        unsigned int _ring_u32_reg_41[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_41[_lr] = _smem_ptr[(slot_words_3 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_42[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_42[_lr] = _smem_ptr[(slot_words_3 + (32 + warp * 4 + 3) * 128 + lane * 4) + _lr];
                        }
                        int group_6_3 = lane / 4;
                        int lane_pair_7_3 = lane % 4;
                        b_even_3[0] = 0;
                        b_even_3[1] = 0;
                        if (group_6_3 < 1) {
                            int kk_27 = k0_2 + 48 + lane_pair_7_3 * 2;
                            unsigned int _norm_words_reg_58[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_58[_lr] = _smem_ptr[(group_6_3 * 256 + kk_27 / 2) + _lr];
                            }
                            unsigned int _norm_words_reg_59[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _norm_words_reg_59[_lr] = _smem_ptr[(group_6_3 * 256 + kk_27 / 2 + 4) + _lr];
                            }
                            b_even_3[0] = _norm_words_reg_58[0];
                            b_even_3[1] = _norm_words_reg_59[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_39[0]), "r"(_ring_u32_reg_39[1]), "r"(_ring_u32_reg_39[2]), "r"(_ring_u32_reg_39[3]), "r"(b_odd_3[0]), "r"(b_odd_3[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_40[0]), "r"(_ring_u32_reg_40[1]), "r"(_ring_u32_reg_40[2]), "r"(_ring_u32_reg_40[3]), "r"(b_odd_3[0]), "r"(b_odd_3[1]));
                    }
                    int group_21 = lane / 4;
                    int lane_pair_12 = lane % 4;
                    if (lane_pair_12 * 2 < 1) {
                        #pragma unroll
                        for (int m_5 = 0; m_5 < 2; m_5++) {
                            int row_6 = m_5 * 16 + group_21;
                            int base_2 = warp * 33 + lane_pair_12 * 2 * 32 + row_6;
                            scratch[base_2] = accum_2[m_5 * 4];
                            scratch[base_2 + 8] = accum_2[m_5 * 4 + 2];
                            if (lane_pair_12 * 2 + 1 < 1) {
                                scratch[base_2 + 32] = accum_2[m_5 * 4 + 1];
                                scratch[base_2 + 32 + 8] = accum_2[m_5 * 4 + 3];
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 32) {
                        float value_3 = scratch[tid];
                        #pragma unroll
                        for (int warp_7 = 1; warp_7 < 8; warp_7++) {
                            value_3 = value_3 + scratch[warp_7 * 33 + tid];
                        }
                        __nv_bfloat162 _bf16x2_13 = __float22bfloat162_rn(make_float2(value_3, 0.0f));
                        unsigned int low_8 = __as_u32(_bf16x2_13) & 65535;
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Handoff) + (23040 + tid / 32 * 4096 + head_14 * 256 + bid % 8 * 32 + tid % 32))), "r"(static_cast<unsigned int>(low_8 | tag_1 << 16)) : "memory");
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                }
                unsigned int tag_high_3 = tag_1 << 16;
                {
                    #pragma unroll 1
                    for (int _poll_4 = 0; _poll_4 < 1; _poll_4 += 0) {
                        int chunk_11 = tid;
                        int first_7 = 23040 + chunk_11 * 8;
                        uint32_t _sysv_ld_60[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_60[0]), "=r"(_sysv_ld_60[1]), "=r"(_sysv_ld_60[2]), "=r"(_sysv_ld_60[3]) : "l"(Handoff + first_7) : "memory");
                        uint32_t _sysv_ld_61[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_61[0]), "=r"(_sysv_ld_61[1]), "=r"(_sysv_ld_61[2]), "=r"(_sysv_ld_61[3]) : "l"(Handoff + (first_7 + 4)) : "memory");
                        int chunk_0_3 = tid + 256;
                        if (chunk_0_3 >= 512) {
                            chunk_0_3 = tid;
                        }
                        int first_1_1 = 23040 + chunk_0_3 * 8;
                        uint32_t _sysv_ld_62[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_62[0]), "=r"(_sysv_ld_62[1]), "=r"(_sysv_ld_62[2]), "=r"(_sysv_ld_62[3]) : "l"(Handoff + first_1_1) : "memory");
                        uint32_t _sysv_ld_63[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_63[0]), "=r"(_sysv_ld_63[1]), "=r"(_sysv_ld_63[2]), "=r"(_sysv_ld_63[3]) : "l"(Handoff + (first_1_1 + 4)) : "memory");
                        unsigned int stale_3 = 0;
                        stale_3 = stale_3 | _sysv_ld_60[0] & 4294901760u ^ tag_high_3 | _sysv_ld_61[0] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_60[1] & 4294901760u ^ tag_high_3 | _sysv_ld_61[1] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_60[2] & 4294901760u ^ tag_high_3 | _sysv_ld_61[2] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_60[3] & 4294901760u ^ tag_high_3 | _sysv_ld_61[3] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_62[0] & 4294901760u ^ tag_high_3 | _sysv_ld_63[0] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_62[1] & 4294901760u ^ tag_high_3 | _sysv_ld_63[1] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_62[2] & 4294901760u ^ tag_high_3 | _sysv_ld_63[2] & 4294901760u ^ tag_high_3;
                        stale_3 = stale_3 | _sysv_ld_62[3] & 4294901760u ^ tag_high_3 | _sysv_ld_63[3] & 4294901760u ^ tag_high_3;
                        if (stale_3 == 0) {
                            int chunk_1_2 = tid;
                            if (chunk_1_2 < 512) {
                                uint32_t _prmt_b32_193;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_193) : "r"(_sysv_ld_60[0]), "r"(_sysv_ld_60[1]));
                                uint32_t _prmt_b32_194;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_194) : "r"(_sysv_ld_60[2]), "r"(_sysv_ld_60[3]));
                                uint32_t _prmt_b32_195;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_195) : "r"(_sysv_ld_61[0]), "r"(_sysv_ld_61[1]));
                                uint32_t _prmt_b32_196;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_196) : "r"(_sysv_ld_61[2]), "r"(_sysv_ld_61[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(chunk_1_2 * 16)), "r"(_prmt_b32_193), "r"(_prmt_b32_194), "r"(_prmt_b32_195), "r"(_prmt_b32_196) : "memory");
                            }
                            int chunk_2_2 = tid + 256;
                            if (chunk_2_2 < 512) {
                                uint32_t _prmt_b32_197;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_197) : "r"(_sysv_ld_62[0]), "r"(_sysv_ld_62[1]));
                                uint32_t _prmt_b32_198;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_198) : "r"(_sysv_ld_62[2]), "r"(_sysv_ld_62[3]));
                                uint32_t _prmt_b32_199;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_199) : "r"(_sysv_ld_63[0]), "r"(_sysv_ld_63[1]));
                                uint32_t _prmt_b32_200;
                                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_b32_200) : "r"(_sysv_ld_63[2]), "r"(_sysv_ld_63[3]));
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(chunk_2_2 * 16)), "r"(_prmt_b32_197), "r"(_prmt_b32_198), "r"(_prmt_b32_199), "r"(_prmt_b32_200) : "memory");
                            }
                            break;
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float accum_3[12];
                #pragma unroll
                for (int m_6 = 0; m_6 < 3; m_6++) {
                    #pragma unroll
                    for (int item_32 = 0; item_32 < 4; item_32++) {
                        accum_3[m_6 * 4 + item_32] = 0.0f;
                    }
                }
                #pragma unroll
                for (int page_3 = 0; page_3 < 16; page_3++) {
                    mbarrier_wait(tail_full_addr + (1 + page_3) * 8, 0);
                    if (page_3 == 0) {
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    int region_3 = ((1 + page_3 == 0) ? 0 : 32768 + (1 + page_3 - 1 - 5 * ((1 + page_3 - 1) / 5)) * 24576 + (1 + page_3 - 1 - 5 * ((1 + page_3 - 1) / 5)) / 4 * 49408);
                    int slot_words_4 = region_3 / 4;
                    unsigned int b_even_4[2];
                    unsigned int b_odd_4[2];
                    int k0_3 = page_3 * 256 + warp * 32;
                    unsigned int _ring_u32_reg_43[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_43[_lr] = _smem_ptr[(slot_words_4 + warp * 2 * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_44[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_44[_lr] = _smem_ptr[(slot_words_4 + (16 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_45[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_45[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 2) * 128 + lane * 4) + _lr];
                    }
                    unsigned int pair_even_3[4];
                    unsigned int pair_odd_3[4];
                    int group_23 = lane / 4;
                    int lane_pair_14 = lane % 4;
                    b_even_4[0] = 0;
                    b_even_4[1] = 0;
                    if (group_23 < 1) {
                        int kk_28 = k0_3 + lane_pair_14 * 2;
                        unsigned int _norm_words_reg_60[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_60[_lr] = _smem_ptr[(group_23 * 2048 + kk_28 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_61[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_61[_lr] = _smem_ptr[(group_23 * 2048 + kk_28 / 2 + 4) + _lr];
                        }
                        b_even_4[0] = _norm_words_reg_60[0];
                        b_even_4[1] = _norm_words_reg_61[0];
                    }
                    unsigned int _ring_u32_reg_46[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_46[_lr] = _smem_ptr[(slot_words_4 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_47[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_47[_lr] = _smem_ptr[(slot_words_4 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_48[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_48[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    int group_0_4 = lane / 4;
                    int lane_pair_1_4 = lane % 4;
                    b_odd_4[0] = 0;
                    b_odd_4[1] = 0;
                    if (group_0_4 < 1) {
                        int kk_29 = k0_3 + 16 + lane_pair_1_4 * 2;
                        unsigned int _norm_words_reg_62[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_62[_lr] = _smem_ptr[(group_0_4 * 2048 + kk_29 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_63[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_63[_lr] = _smem_ptr[(group_0_4 * 2048 + kk_29 / 2 + 4) + _lr];
                        }
                        b_odd_4[0] = _norm_words_reg_62[0];
                        b_odd_4[1] = _norm_words_reg_63[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(_ring_u32_reg_43[0]), "r"(_ring_u32_reg_43[1]), "r"(_ring_u32_reg_43[2]), "r"(_ring_u32_reg_43[3]), "r"(b_even_4[0]), "r"(b_even_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(_ring_u32_reg_44[0]), "r"(_ring_u32_reg_44[1]), "r"(_ring_u32_reg_44[2]), "r"(_ring_u32_reg_44[3]), "r"(b_even_4[0]), "r"(b_even_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[8]), "+f"(accum_3[(8) + 1]), "+f"(accum_3[(8) + 2]), "+f"(accum_3[(8) + 3])
                        : "r"(_ring_u32_reg_45[0]), "r"(_ring_u32_reg_45[1]), "r"(_ring_u32_reg_45[2]), "r"(_ring_u32_reg_45[3]), "r"(b_even_4[0]), "r"(b_even_4[1]));
                    unsigned int _ring_u32_reg_49[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_49[_lr] = _smem_ptr[(slot_words_4 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_50[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_50[_lr] = _smem_ptr[(slot_words_4 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    unsigned int _ring_u32_reg_51[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_51[_lr] = _smem_ptr[(slot_words_4 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                    }
                    int group_2_4 = lane / 4;
                    int lane_pair_3_4 = lane % 4;
                    b_even_4[0] = 0;
                    b_even_4[1] = 0;
                    if (group_2_4 < 1) {
                        int kk_30 = k0_3 + 16 + lane_pair_3_4 * 2;
                        unsigned int _norm_words_reg_64[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_64[_lr] = _smem_ptr[(group_2_4 * 2048 + kk_30 / 2) + _lr];
                        }
                        unsigned int _norm_words_reg_65[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_65[_lr] = _smem_ptr[(group_2_4 * 2048 + kk_30 / 2 + 4) + _lr];
                        }
                        b_even_4[0] = _norm_words_reg_64[0];
                        b_even_4[1] = _norm_words_reg_65[0];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(_ring_u32_reg_46[0]), "r"(_ring_u32_reg_46[1]), "r"(_ring_u32_reg_46[2]), "r"(_ring_u32_reg_46[3]), "r"(b_odd_4[0]), "r"(b_odd_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(_ring_u32_reg_47[0]), "r"(_ring_u32_reg_47[1]), "r"(_ring_u32_reg_47[2]), "r"(_ring_u32_reg_47[3]), "r"(b_odd_4[0]), "r"(b_odd_4[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[8]), "+f"(accum_3[(8) + 1]), "+f"(accum_3[(8) + 2]), "+f"(accum_3[(8) + 3])
                        : "r"(_ring_u32_reg_48[0]), "r"(_ring_u32_reg_48[1]), "r"(_ring_u32_reg_48[2]), "r"(_ring_u32_reg_48[3]), "r"(b_odd_4[0]), "r"(b_odd_4[1]));
                    if (page_3 < 11) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                mbarrier_arrive_expect_tx(tail_full_addr + (6 + page_3) * 8, 24576);
                                cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(32768 + (5 + page_3 - 5 * ((5 + page_3) / 5)) * 24576 + (5 + page_3 - 5 * ((5 + page_3) / 5)) / 4 * 49408), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)((bid * 16 + 5 + page_3) * 24576) * (unsigned long long)1)), 24576, tail_full_addr + (6 + page_3) * 8);
                            }
                        }
                    }
                }
                int group_25 = lane / 4;
                int lane_pair_16 = lane % 4;
                if (lane_pair_16 * 2 < 1) {
                    #pragma unroll
                    for (int m_7 = 0; m_7 < 3; m_7++) {
                        int row_7 = m_7 * 16 + group_25;
                        int base_3 = warp * 49 + lane_pair_16 * 2 * 48 + row_7;
                        scratch[base_3] = accum_3[m_7 * 4];
                        scratch[base_3 + 8] = accum_3[m_7 * 4 + 2];
                        if (lane_pair_16 * 2 + 1 < 1) {
                            scratch[base_3 + 48] = accum_3[m_7 * 4 + 1];
                            scratch[base_3 + 48 + 8] = accum_3[m_7 * 4 + 3];
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    float value_4 = scratch[tid];
                    #pragma unroll
                    for (int warp_8 = 1; warp_8 < 8; warp_8++) {
                        value_4 = value_4 + scratch[warp_8 * 49 + tid];
                    }
                    __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(value_4);
                    local_o[tid / 48 * 48 + tid % 48] = _cvt_bf16_4;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high_0 = (128 | epoch + 1 & 127) << 24;
                int parity = (int)((epoch + 1) % 2);
                if (tid < 24) {
                    int token_1 = tid / 24;
                    int packed_peer = tid / 8 % 3;
                    int chunk_12 = tid % 8;
                    int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                    int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                    unsigned int _local_o_words_reg_0[3];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 3; _lr++)
                            _local_o_words_reg_0[_lr] = _smem_ptr[(token_1 * 24 + chunk_12 * 3) + _lr];
                    }
                    unsigned int words_1[4];
                    words_1[0] = _local_o_words_reg_0[0] & 16777215 | tag_high_0;
                    words_1[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high_0;
                    words_1[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high_0;
                    words_1[3] = _local_o_words_reg_0[2] >> 8 | tag_high_0;
                    int first_10 = token_1 * 24576 + source_slot * 8192 + parity * 4096 + bid * 32 + chunk_12 * 4;
                    unsigned long long base_4 = peer_base0;
                    if (destination == 1) {
                        base_4 = peer_base1;
                    }
                    if (destination == 2) {
                        base_4 = peer_base2;
                    }
                    if (destination == 3) {
                        base_4 = peer_base3;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_4 + (unsigned long long)(first_10 * 4))), "r"((words_1)[0]), "r"((words_1)[1]), "r"((words_1)[2]), "r"((words_1)[3]) : "memory");
                }
                int query_20 = warp / 2;
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp % 2 == 0 && lane < 12 && query_20 < 1) {
                    float sums[4];
                    #pragma unroll
                    for (int word = 0; word < 4; word++) {
                        sums[word] = 0.0f;
                    }
                    #pragma unroll
                    for (int physical = 0; physical < 4; physical++) {
                        int slot_1 = ((physical < peer_rank) ? physical : physical - 1);
                        unsigned int packed_4[2];
                        if (physical == peer_rank) {
                            unsigned int _local_o_words_reg_1[2];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _local_o_words_reg_1[_lr] = _smem_ptr[(query_20 * 24 + lane * 2) + _lr];
                            }
                            packed_4[0] = _local_o_words_reg_1[0];
                            packed_4[1] = _local_o_words_reg_1[1];
                        } else {
                            unsigned int _received_words_reg_0[2];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _received_words_reg_0[_lr] = _smem_ptr[(query_20 * 3 * 24 + slot_1 * 24 + lane * 2) + _lr];
                            }
                            packed_4[0] = _received_words_reg_0[0];
                            packed_4[1] = _received_words_reg_0[1];
                        }
                        float packed_f32[4];
                        #pragma unroll
                        for (int _pair = 0; _pair < 2; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&packed_f32[_pair * 2])[0]), "=f"((&packed_f32[_pair * 2])[1])
                                : "r"(packed_4[_pair]));
                        }
                        #pragma unroll
                        for (int word_1 = 0; word_1 < 4; word_1++) {
                            sums[word_1] = sums[word_1] + packed_f32[word_1];
                        }
                    }
                    unsigned int reduced_pair[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                        reduced_pair[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)((query_20 * 24 + lane * 2) * 4)), "r"(reduced_pair[0]), "r"(reduced_pair[1]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    #pragma unroll
                    for (int token_2 = 0; token_2 < 1; token_2++) {
                        Final[token_2 * 6144 + bid * 48 + tid] = (float)local_o[token_2 * 48 + tid] + (float)residual[token_2 * 48 + tid];
                    }
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            if (bid < 82) {
                #pragma unroll
                for (int page_4 = 0; page_4 < 4; page_4++) {
                    int slot_2 = page_4 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_2) * 8, page_4 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0) : "l"(InputWeight + (unsigned long long)((bid * 12 + page_4) * 32768)), "r"(32768), "r"(32768));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_2) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_2 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)((bid * 12 + page_4) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_2) * 8), "l"(l2_range_policy_0) : "memory");
                        }
                    }
                }
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            if (bid < 82) {
                int x_lane = tid - 256;
                #pragma unroll
                for (int part = 0; part < 6; part++) {
                    int item_33 = x_lane + part * 128;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(norm_addr + (unsigned int)(item_33 * 16)), "l"(X + (item_33 * 8)));
                }
                asm volatile("cp.async.commit_group;");
            }
            if (warp == 9) {
                if (elect_sync()) {
                    unsigned int _atomic_old_0 = atomicAdd(FullEpoch, 1);
                    unsigned int ticket = _atomic_old_0;
                    epoch_slot[0] = ticket / 148;
                }
            }
            if (bid < 82) {
                asm volatile("cp.async.wait_group 0;");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_arrive(x_full_addr);
                    }
                }
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            if (bid < 128) {
                if (tid < 262) {
                    int lane_1 = tid - 256;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_1 * 16)), "l"(Hidden + (lane_1 / 6 * 6144 + bid * 48 + lane_1 % 6 * 8)));
                }
                asm volatile("cp.async.commit_group;");
            }
            if (bid < 82) {
                #pragma unroll
                for (int page_5 = 4; page_5 < 12; page_5++) {
                    int slot_3 = page_5 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_3) * 8, page_5 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0_1;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_1) : "l"(InputWeight + (unsigned long long)((bid * 12 + page_5) * 32768)), "r"(32768), "r"(32768));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_3) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_3 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(InputWeight) + ((unsigned long long)((bid * 12 + page_5) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_3) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
            }
            if (bid < 128) {
                #pragma unroll
                for (int page_6 = 0; page_6 < 4; page_6++) {
                    int slot_4 = (12 * (int)(bid < 82) + page_6) % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_4) * 8, (12 * (int)(bid < 82) + page_6) / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0_2;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_2) : "l"(QueryWeight + (unsigned long long)((bid * 4 + page_6) * 32768)), "r"(32768), "r"(32768));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_4) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_4 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(QueryWeight) + ((unsigned long long)((bid * 4 + page_6) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_4) * 8), "l"(l2_range_policy_0_2) : "memory");
                        }
                    }
                }
                int slot_5 = (12 * (int)(bid < 82) + 4) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_5) * 8, (12 * (int)(bid < 82) + 4) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_3;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_3) : "l"(AbsorbWeight + (unsigned long long)(bid * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_5) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_5 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(AbsorbWeight) + ((unsigned long long)(bid * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_5) * 8), "l"(l2_range_policy_0_3) : "memory");
                    }
                }
            }
            {
                if (bid < 32) {
                    int query_21 = bid / 32;
                    int split_15 = bid % 32;
                    int index_sequence_2 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 : ((bid < 82) ? 12 : 0));
                    int first_13 = index_sequence_2 + 1;
                    int last_1 = index_sequence_2 + 2;
                    int position_1 = CurPos[0];
                    int context_2 = position_1 + query_21 + 1;
                    context_2 = SelectContext[0] + query_21;
                    int _min_0 = ((context_2) < (2048) ? (context_2) : (2048));
                    int score_count_1 = _min_0;
                    if (tid < 320) {
                        int local_key = tid - 256;
                        int index_1 = 4194304;
                        if (score_count_1 > split_15 * 64 + local_key) {
                            index_1 = split_15 * 64 + local_key;
                            if (context_2 > 2048) {
                                unsigned int generation = epoch_1 + 1;
                                int record_index = (generation % 2 * 4 + (unsigned int)SelectRow[0] + (unsigned int)query_21) * 2048 + (unsigned int)(split_15 * 64) + (unsigned int)local_key;
                                for (int poll = 0; poll < 1; poll += 0) {
                                    unsigned long long word_2 = reinterpret_cast<volatile unsigned long long*>(SelectionMailbox + (record_index * 2))[0];
                                    index_1 = (int)word_2;
                                    if ((unsigned int)(word_2 >> 32) == generation) {
                                        break;
                                    }
                                }
                            }
                        }
                        indices[local_key] = ((index_1 < 4194304) ? BlockTable[index_1 >> 6] * 64 + index_1 % 64 : 2147483647);
                        int appended = (int)(index_1 >= position_1 && index_1 < position_1 + 1);
                        unsigned int quad_mask = 15 << (lane & 28);
                        int _vote_0 = __any_sync(quad_mask, appended != 0);
                        int group_hit = _vote_0;
                        if (lane % 4 == 0) {
                            group_flags[local_key / 4] = group_hit;
                        }
                    }
                    int active_1 = (int)(score_count_1 > split_15 * 64);
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (first_13 % 4) * 8, first_13 / 4 % 2 ^ 1);
                            mbarrier_arrive(ring_full_addr + (first_13 % 4) * 8);
                            mbarrier_wait(ring_empty_addr + (last_1 % 4) * 8, last_1 / 4 % 2 ^ 1);
                            if (active_1 != 0) {
                                mbarrier_arrive_expect_tx(ring_full_addr + (last_1 % 4) * 8, 32768);
                            } else {
                                mbarrier_arrive(ring_full_addr + (last_1 % 4) * 8);
                            }
                        }
                    }
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    if (active_1 != 0) {
                        if (elect_sync()) {
                            #pragma unroll
                            for (int part_1 = 0; part_1 < 4; part_1++) {
                                int group_26 = warp - 8 + part_1 * 4;
                                if (group_flags[group_26] == 0) {
                                    int row0 = indices[group_26 * 4];
                                    int row1 = indices[group_26 * 4 + 1];
                                    int row2 = indices[group_26 * 4 + 2];
                                    int row3 = indices[group_26 * 4 + 3];
                                    #pragma unroll
                                    for (int plane_1 = 0; plane_1 < 4; plane_1++) {
                                        int dst_slot = (first_13 + plane_1 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot * 36864) + (unsigned int)(plane_1 % 4 * 8192) + (unsigned int)(group_26 * 512)), "l"((&KvCache)), "r"(plane_1 * 128), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(ring_full_addr + (last_1 % 4) * 8), "l"(0x1000000000000000ULL) : "memory");
                                    }
                                }
                            }
                        }
                    }
                }
                if (bid < 32) {
                    int query_22 = bid / 32;
                    int split_16 = bid % 32;
                    int index_sequence_3 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 : ((bid < 82) ? 12 : 0));
                    int first_14 = index_sequence_3 + 1;
                    int last_2 = index_sequence_3 + 2;
                    int _min_4 = ((CurPos[0] + query_22 + 1) < (2048) ? (CurPos[0] + query_22 + 1) : (2048));
                    int score_count_2 = _min_4;
                    int _min_5 = ((SelectContext[0] + query_22) < (2048) ? (SelectContext[0] + query_22) : (2048));
                    score_count_2 = _min_5;
                    int active_2 = (int)(score_count_2 > split_16 * 64);
                    {
                        int lane_0_5 = tid - 256;
                        int owned = (int)(lane_0_5 < 2);
                        int _min_6 = ((lane_0_5) < (1) ? (lane_0_5) : (1));
                        int index_2 = 80 + _min_6;
                        #pragma unroll 1
                        for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                            int satisfied = 1;
                            if (owned != 0) {
                                uint32_t _relaxed_ld_2;
                                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Flags + index_2) : "memory");
                                unsigned int observed = _relaxed_ld_2;
                                satisfied = (int)(observed >= epoch_1 + 1);
                            }
                            int _vote_5 = __all_sync(0xFFFFFFFF, satisfied != 0);
                            if (_vote_5 != 0) {
                                break;
                            }
                        }
                        asm volatile("fence.acquire.gpu;" ::: "memory");
                        asm volatile("barrier.sync 9, 128;" ::: "memory");
                    }
                    int pe_staged = 0;
                    if (pe_staged == 0) {
                        if (active_2 != 0) {
                            int lane_0_6 = tid - 256;
                            int pe_offset = lane_0_6 / 8 * 128 + (lane_0_6 % 8 ^ lane_0_6 / 8 % 8) * 16;
                            int pe_async_row0 = indices[lane_0_6 / 8];
                            int pe_async_row1 = indices[lane_0_6 / 8 + 16];
                            int pe_async_row2 = indices[lane_0_6 / 8 + 32];
                            int pe_async_row3 = indices[lane_0_6 / 8 + 48];
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 8, %2;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row0 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8) ? 8 : 0));
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 8, %2;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 2048 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row1 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8 + 16) ? 8 : 0));
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 8, %2;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 4096 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row2 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8 + 32) ? 8 : 0));
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 8, %2;"
                                :: "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset + 6144 + 8), "l"(reinterpret_cast<uint8_t*>(PECache) + ((long long)pe_async_row3 * 576 + 512 + (long long)(lane_0_6 % 8 * 8))), "r"((score_count_2 > split_16 * 64 + lane_0_6 / 8 + 48) ? 8 : 0));
                        }
                    }
                    asm volatile("cp.async.commit_group;");
                    {
                        int lane_0_7 = tid - 256;
                        int owned_1 = (int)(lane_0_7 < 1);
                        int _min_8 = ((lane_0_7) < (0) ? (lane_0_7) : (0));
                        int index_3 = 276 + _min_8;
                        #pragma unroll 1
                        for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                            int satisfied_1 = 1;
                            if (owned_1 != 0) {
                                uint32_t _relaxed_ld_4;
                                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_4) : "l"(Flags + index_3) : "memory");
                                unsigned int observed_1 = _relaxed_ld_4;
                                satisfied_1 = (int)(observed_1 >= epoch_1 + 1);
                            }
                            int _vote_7 = __all_sync(0xFFFFFFFF, satisfied_1 != 0);
                            if (_vote_7 != 0) {
                                break;
                            }
                        }
                        asm volatile("fence.acquire.gpu;" ::: "memory");
                        asm volatile("barrier.sync 9, 128;" ::: "memory");
                    }
                    if (active_2 != 0) {
                        if (elect_sync()) {
                            #pragma unroll
                            for (int part_2 = 0; part_2 < 4; part_2++) {
                                int group_27 = warp - 8 + part_2 * 4;
                                if (group_flags[group_27] == 1) {
                                    {
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                    }
                                    int row0_1 = indices[group_27 * 4];
                                    int row1_1 = indices[group_27 * 4 + 1];
                                    int row2_1 = indices[group_27 * 4 + 2];
                                    int row3_1 = indices[group_27 * 4 + 3];
                                    #pragma unroll
                                    for (int plane_2 = 0; plane_2 < 4; plane_2++) {
                                        int dst_slot_1 = (first_14 + plane_2 / 4) % 4;
                                        asm volatile(
                                            "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint ""[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                                            :: "r"(ring_addr + (unsigned int)(dst_slot_1 * 36864) + (unsigned int)(plane_2 % 4 * 8192) + (unsigned int)(group_27 * 512)), "l"((&KvCache)), "r"(plane_2 * 128), "r"(row0_1), "r"(row1_1), "r"(row2_1), "r"(row3_1), "r"(ring_full_addr + (last_2 % 4) * 8), "l"(0x1000000000000000ULL) : "memory");
                                    }
                                }
                            }
                        }
                    }
                    asm volatile("cp.async.wait_group 0;");
                    if (active_2 != 0) {
                        int lane_0_8 = tid - 256;
                        int pe_offset_1 = lane_0_8 / 8 * 128 + (lane_0_8 % 8 ^ lane_0_8 / 8 % 8) * 16;
                        __syncwarp();
                        unsigned long long pe_async_e4m3_0 = smem_v19[(pe_offset_1 + 8) / 8];
                        unsigned long long pe_async_e4m3_1 = smem_v19[(pe_offset_1 + 2048 + 8) / 8];
                        unsigned long long pe_async_e4m3_2 = smem_v19[(pe_offset_1 + 4096 + 8) / 8];
                        unsigned long long pe_async_e4m3_3 = smem_v19[(pe_offset_1 + 6144 + 8) / 8];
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
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_0[(0) + 3])));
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
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 2048), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_1[(0) + 3])));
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
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 4096), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_2[(0) + 3])));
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
                            "r"(operand_bytes_addr + 18432 + (unsigned int)pe_offset_1 + 6144), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[0])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[(0) + 1])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[(0) + 2])), "r"(*reinterpret_cast<uint32_t*>(&pe_async_bf16_3[(0) + 3])));
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
            }
            if (bid < 128) {
                if (warp == 8) {
                    if (elect_sync()) {
                        if (bid < 32) {
                            int index_sequence_4 = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 : ((bid < 82) ? 12 : 0));
                            int first_15 = index_sequence_4 + 1;
                            int last_3 = index_sequence_4 + 2;
                            mbarrier_wait(ring_empty_addr + (first_15 % 4) * 8, first_15 / 4 % 2);
                            mbarrier_wait(ring_empty_addr + (last_3 % 4) * 8, last_3 / 4 % 2);
                            if (index_sequence_4 > 0) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 1) % 4) * 8, (index_sequence_4 - 1) / 4 % 2);
                            }
                            if (index_sequence_4 > 3) {
                                mbarrier_wait(ring_empty_addr + ((index_sequence_4 - 4) % 4) * 8, (index_sequence_4 - 4) / 4 % 2);
                            }
                        } else {
                            int prelude = ((bid < 128) ? 12 * (int)(bid < 82) + 4 + 1 : ((bid < 82) ? 12 : 0));
                            #pragma unroll
                            for (int slot_6 = 0; slot_6 < 4; slot_6++) {
                                if (prelude > slot_6) {
                                    int last_use = prelude - 1 - (prelude - 1 - slot_6) % 4;
                                    mbarrier_wait(ring_empty_addr + (slot_6) * 8, last_use / 4 % 2);
                                }
                            }
                        }
                        if (bid < 128) {
                            unsigned long long l2_range_policy_0_4;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_4) : "l"(KVbWeight + (unsigned long long)(bid * 32768)), "r"(32768), "r"(32768));
                            mbarrier_arrive_expect_tx(tail_full_addr, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(KVbWeight) + ((unsigned long long)(bid * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(tail_full_addr), "l"(l2_range_policy_0_4) : "memory");
                        }
                        #pragma unroll
                        for (int page_7 = 0; page_7 < 5; page_7++) {
                            int o_offset = (bid * 16 + page_7) * 24576;
                            unsigned long long l2_range_policy_0_5;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_5) : "l"(OWeight + (unsigned long long)o_offset), "r"(24576), "r"(24576));
                            mbarrier_arrive_expect_tx(tail_full_addr + (1 + page_7) * 8, 24576);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(32768 + (page_7 - 5 * (page_7 / 5)) * 24576 + (page_7 - 5 * (page_7 / 5)) / 4 * 49408)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(OWeight) + ((unsigned long long)o_offset * (unsigned long long)1))), "r"((uint32_t)(24576)),
                                   "r"(tail_full_addr + (1 + page_7) * 8), "l"(l2_range_policy_0_5) : "memory");
                        }
                    }
                }
                if (bid < 128) {
                    int lane_0_9 = tid - 256;
                    int owned_2 = (int)(lane_0_9 < 32);
                    int _min_24 = ((lane_0_9) < (31) ? (lane_0_9) : (31));
                    int index_4 = 296 + _min_24;
                    #pragma unroll 1
                    for (int poll_3 = 0; poll_3 < 1; poll_3 += 0) {
                        int satisfied_2 = 1;
                        if (owned_2 != 0) {
                            uint32_t _relaxed_ld_16;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_16) : "l"(Flags + index_4) : "memory");
                            unsigned int observed_2 = _relaxed_ld_16;
                            satisfied_2 = (int)(observed_2 >= epoch_1 + 1);
                        }
                        int _vote_22 = __all_sync(0xFFFFFFFF, satisfied_2 != 0);
                        if (_vote_22 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
                int lane_0_10 = tid - 256;
                asm volatile("cp.async.wait_group 0;");
                int parity_1 = (int)((epoch_1 + 1) % 2);
                {
                    unsigned long long base_5 = peer_base0;
                    if (peer_rank == 1) {
                        base_5 = peer_base1;
                    }
                    if (peer_rank == 2) {
                        base_5 = peer_base2;
                    }
                    if (peer_rank == 3) {
                        base_5 = peer_base3;
                    }
                    int item_34 = lane_0_10;
                    unsigned int incoming[3];
                    if (lane_0_10 < 24) {
                        #pragma unroll 1
                        for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                            uint32_t _sysv_ld_0[4];
                            asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_5) + (item_34 / 24 * 24576 + item_34 / 8 % 3 * 8192 + parity_1 * 4096 + bid * 32 + item_34 % 8 * 4)) : "memory");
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
                    int item_0 = lane_0_10;
                    if (item_0 < 24) {
                        int word_3 = item_0 / 8 * 24 + item_0 % 8 * 3;
                        #pragma unroll
                        for (int pair_4 = 0; pair_4 < 3; pair_4++) {
                            received_words[word_3 + pair_4] = incoming[pair_4];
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

