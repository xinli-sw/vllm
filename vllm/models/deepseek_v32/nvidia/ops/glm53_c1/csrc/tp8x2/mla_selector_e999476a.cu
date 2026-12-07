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
template <int N>
struct __align__(128) Glm53TensorMapPack { Glm53TensorMap maps[N]; };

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
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 672
#define SMEM_RECEIVED_WORDS_STRIDE 672
#define SMEM_EPOCH_SLOT_OFF 17152
#define SMEM_EPOCH_SLOT_STAGE_BYTES 4
#define SMEM_EPOCH_SLOT_STRIDE 4
#define SMEM_RING_OFF 17408
#define SMEM_RING_STAGE_BYTES 147456
#define SMEM_RING_STRIDE 147456
#define SMEM_RING_WORDS_OFF 17408
#define SMEM_RING_WORDS_STAGE_BYTES 147456
#define SMEM_RING_WORDS_STRIDE 147456
#define SMEM_RING_U32_OFF 17408
#define SMEM_RING_U32_STAGE_BYTES 147456
#define SMEM_RING_U32_STRIDE 147456
#define SMEM_RING_F32_OFF 17408
#define SMEM_RING_F32_STAGE_BYTES 147456
#define SMEM_RING_F32_STRIDE 147456
#define SMEM_NORM_OFF 164864
#define SMEM_NORM_STAGE_BYTES 12288
#define SMEM_NORM_STRIDE 12288
#define SMEM_NORM_WORDS_OFF 164864
#define SMEM_NORM_WORDS_STAGE_BYTES 12288
#define SMEM_NORM_WORDS_STRIDE 12288
#define SMEM_QUERY_WORDS_OFF 164864
#define SMEM_QUERY_WORDS_STAGE_BYTES 34816
#define SMEM_QUERY_WORDS_STRIDE 34816
#define SMEM_HEAD_WEIGHT_OFF 199680
#define SMEM_HEAD_WEIGHT_STAGE_BYTES 512
#define SMEM_HEAD_WEIGHT_STRIDE 512
#define SMEM_HIST_OFF 17408
#define SMEM_HIST_STAGE_BYTES 1024
#define SMEM_HIST_STRIDE 1024
#define SMEM_WARP_EQ_OFF 18432
#define SMEM_WARP_EQ_STAGE_BYTES 32
#define SMEM_WARP_EQ_STRIDE 32
#define SMEM_WARP_SEL_OFF 18464
#define SMEM_WARP_SEL_STAGE_BYTES 32
#define SMEM_WARP_SEL_STRIDE 32
#define SMEM_CONTROL_OFF 18496
#define SMEM_CONTROL_STAGE_BYTES 16
#define SMEM_CONTROL_STRIDE 16
#define SMEM_REFINE_WORDS_OFF 19456
#define SMEM_REFINE_WORDS_STAGE_BYTES 195584
#define SMEM_REFINE_WORDS_STRIDE 195584
#define SMEM_REFINE_IN_OFF 18528
#define SMEM_REFINE_IN_STAGE_BYTES 16
#define SMEM_REFINE_IN_STRIDE 16
#define SMEM_TIE_BITS_OFF 18560
#define SMEM_TIE_BITS_STAGE_BYTES 16
#define SMEM_TIE_BITS_STRIDE 16
#define SMEM_TIE_BLOCKS_OFF 182208
#define SMEM_TIE_BLOCKS_STAGE_BYTES 32832
#define SMEM_TIE_BLOCKS_STRIDE 32832
#define SMEM_COARSE_OFF 17408
#define SMEM_COARSE_STAGE_BYTES 65536
#define SMEM_COARSE_STRIDE 65536
#define SMEM_COARSE_SCAN_OFF 82944
#define SMEM_COARSE_SCAN_STAGE_BYTES 64
#define SMEM_COARSE_SCAN_STRIDE 64
#define SMEM_ROUND_COUNTS_OFF 83008
#define SMEM_ROUND_COUNTS_STAGE_BYTES 912
#define SMEM_ROUND_COUNTS_STRIDE 912
#define SMEM_EMISSION_OFF 84032
#define SMEM_EMISSION_STAGE_BYTES 944
#define SMEM_EMISSION_STRIDE 944
#define SMEM_STASH_OFF 87040
#define SMEM_STASH_STAGE_BYTES 32768
#define SMEM_STASH_STRIDE 32768
#define SMEM_BATCH_BOUNDS_OFF 17536
#define SMEM_BATCH_BOUNDS_STAGE_BYTES 128
#define SMEM_BATCH_BOUNDS_STRIDE 128
#define SMEM_NEAR_WORDS_OFF 152576
#define SMEM_NEAR_WORDS_STAGE_BYTES 12288
#define SMEM_NEAR_WORDS_STRIDE 12288
#define SMEM_NEAR_META_OFF 1024
#define SMEM_NEAR_META_STAGE_BYTES 256
#define SMEM_NEAR_META_STRIDE 256
#define SMEM_Q_SCALES_OFF 7168
#define SMEM_Q_SCALES_STAGE_BYTES 512
#define SMEM_Q_SCALES_STRIDE 512
#define SMEM_UNIT_MAX_OFF 3072
#define SMEM_UNIT_MAX_STAGE_BYTES 3648
#define SMEM_UNIT_MAX_STRIDE 3648
#define SMEM_KEEP_WORDS_OFF 119808
#define SMEM_KEEP_WORDS_STAGE_BYTES 32768
#define SMEM_KEEP_WORDS_STRIDE 32768
#define SMEM_KEEP_META_OFF 1280
#define SMEM_KEEP_META_STAGE_BYTES 256
#define SMEM_KEEP_META_STRIDE 256
#define SMEM_NEAR_COUNTS_OFF 23360
#define SMEM_NEAR_COUNTS_STAGE_BYTES 3648
#define SMEM_NEAR_COUNTS_STRIDE 3648
#define SMEM_NEAR_OFFSETS_OFF 27008
#define SMEM_NEAR_OFFSETS_STAGE_BYTES 3648
#define SMEM_NEAR_OFFSETS_STRIDE 3648
#define SMEM_NEAR_PREFIX_OFF 30656
#define SMEM_NEAR_PREFIX_STAGE_BYTES 3648
#define SMEM_NEAR_PREFIX_STRIDE 3648
#define SMEM_STORED_BITS_OFF 34304
#define SMEM_STORED_BITS_STAGE_BYTES 3648
#define SMEM_STORED_BITS_STRIDE 3648
#define SMEM_BATCH_COUNTS_OFF 17664
#define SMEM_BATCH_COUNTS_STAGE_BYTES 3648
#define SMEM_BATCH_COUNTS_STRIDE 3648
#define SMEM_BATCH_CANDS_OFF 21312
#define SMEM_BATCH_CANDS_STAGE_BYTES 1024
#define SMEM_BATCH_CANDS_STRIDE 1024
#define SMEM_BATCH_FIRST_OFF 22336
#define SMEM_BATCH_FIRST_STAGE_BYTES 1024
#define SMEM_BATCH_FIRST_STRIDE 1024
#define SMEM_TOTAL 215040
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


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}

extern "C" {

__global__ __launch_bounds__(384, 1) void
kernel_glm53_mla_selector(__nv_bfloat16* __restrict__ X, float* __restrict__ GammaX, uint8_t* __restrict__ QakiWeight, uint8_t* __restrict__ WisWeight, float* __restrict__ KeyGamma, float* __restrict__ KeyBias, float* __restrict__ GammaQ, uint8_t* __restrict__ WqbWeight, float* __restrict__ Freq, int* __restrict__ CurPos, __nv_bfloat16* __restrict__ IndexKeyCache, __nv_bfloat16* __restrict__ QA, __nv_bfloat16* __restrict__ RawKey, __nv_bfloat16* __restrict__ HeadWeights, __nv_bfloat16* __restrict__ RawQuery, __nv_bfloat16* __restrict__ IndexQuery, float* __restrict__ Scores, int* __restrict__ SelectedIds, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, unsigned int* __restrict__ SelectState, int score_stride, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7, unsigned long long selection_base1, unsigned long long selection_base2, unsigned long long selection_base3, unsigned long long selection_base4, unsigned long long selection_base5, unsigned long long selection_base6, unsigned long long selection_base7)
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
    #define x_full_addr (mbar_base + 64)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    float* scratch = reinterpret_cast<float*>(smem_raw + 1024);
    const int scratch_addr = smem + 1024;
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
    unsigned int* ring_u32 = reinterpret_cast<unsigned int*>(smem_raw + 17408);
    const int ring_u32_addr = smem + 17408;
    float* ring_f32 = reinterpret_cast<float*>(smem_raw + 17408);
    const int ring_f32_addr = smem + 17408;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 164864);
    const int norm_addr = smem + 164864;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int norm_words_addr = smem + 164864;
    unsigned int* query_words = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int query_words_addr = smem + 164864;
    float* head_weight = reinterpret_cast<float*>(smem_raw + 199680);
    const int head_weight_addr = smem + 199680;
    unsigned int* hist = reinterpret_cast<unsigned int*>(smem_raw + 17408);
    const int hist_addr = smem + 17408;
    int* warp_eq = reinterpret_cast<int*>(smem_raw + 18432);
    const int warp_eq_addr = smem + 18432;
    int* warp_sel = reinterpret_cast<int*>(smem_raw + 18464);
    const int warp_sel_addr = smem + 18464;
    int* control = reinterpret_cast<int*>(smem_raw + 18496);
    const int control_addr = smem + 18496;
    unsigned int* refine_words = reinterpret_cast<unsigned int*>(smem_raw + 19456);
    const int refine_words_addr = smem + 19456;
    unsigned int* refine_in = reinterpret_cast<unsigned int*>(smem_raw + 18528);
    const int refine_in_addr = smem + 18528;
    unsigned int* tie_bits = reinterpret_cast<unsigned int*>(smem_raw + 18560);
    const int tie_bits_addr = smem + 18560;
    unsigned int* tie_blocks = reinterpret_cast<unsigned int*>(smem_raw + 182208);
    const int tie_blocks_addr = smem + 182208;
    unsigned int* coarse = reinterpret_cast<unsigned int*>(smem_raw + 17408);
    const int coarse_addr = smem + 17408;
    int* coarse_scan = reinterpret_cast<int*>(smem_raw + 82944);
    const int coarse_scan_addr = smem + 82944;
    int* round_counts = reinterpret_cast<int*>(smem_raw + 83008);
    const int round_counts_addr = smem + 83008;
    unsigned int* emission = reinterpret_cast<unsigned int*>(smem_raw + 84032);
    const int emission_addr = smem + 84032;
    float* stash = reinterpret_cast<float*>(smem_raw + 87040);
    const int stash_addr = smem + 87040;
    int* batch_bounds = reinterpret_cast<int*>(smem_raw + 17536);
    const int batch_bounds_addr = smem + 17536;
    unsigned int* near_words = reinterpret_cast<unsigned int*>(smem_raw + 152576);
    const int near_words_addr = smem + 152576;
    int* near_meta = reinterpret_cast<int*>(smem_raw + 1024);
    const int near_meta_addr = smem + 1024;
    float* q_scales = reinterpret_cast<float*>(smem_raw + 7168);
    const int q_scales_addr = smem + 7168;
    unsigned int* unit_max = reinterpret_cast<unsigned int*>(smem_raw + 3072);
    const int unit_max_addr = smem + 3072;
    unsigned int* keep_words = reinterpret_cast<unsigned int*>(smem_raw + 119808);
    const int keep_words_addr = smem + 119808;
    int* keep_meta = reinterpret_cast<int*>(smem_raw + 1280);
    const int keep_meta_addr = smem + 1280;
    int* near_counts = reinterpret_cast<int*>(smem_raw + 23360);
    const int near_counts_addr = smem + 23360;
    int* near_offsets = reinterpret_cast<int*>(smem_raw + 27008);
    const int near_offsets_addr = smem + 27008;
    int* near_prefix = reinterpret_cast<int*>(smem_raw + 30656);
    const int near_prefix_addr = smem + 30656;
    unsigned int* stored_bits = reinterpret_cast<unsigned int*>(smem_raw + 34304);
    const int stored_bits_addr = smem + 34304;
    int* batch_counts = reinterpret_cast<int*>(smem_raw + 17664);
    const int batch_counts_addr = smem + 17664;
    int* batch_cands = reinterpret_cast<int*>(smem_raw + 21312);
    const int batch_cands_addr = smem + 21312;
    int* batch_first = reinterpret_cast<int*>(smem_raw + 22336);
    const int batch_first_addr = smem + 22336;

    // Mbarrier init (3 pipeline groups, 0 ordered-sequence groups, 9 barriers)
    // Mbarriers at smem_raw[0..72)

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
            // x_full: 1 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            {
                asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            }
            int position = CurPos[0];
            int long_context = (int)(position + 1 > 2048);
            unsigned int epoch = 0;
            {
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                epoch = epoch_slot[0];
            }
            if (bid < 128) {
                if (tid < 96) {
                    local_o_words[tid] = 0;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high = (128 | epoch + 1 & 127) << 24;
                int parity = (int)((epoch + 1) % 2);
                if (tid < 56) {
                    int token = tid / 56;
                    int destination = tid / 8 % 7 + 1;
                    int chunk = tid % 8;
                    int first = token * 57344 + parity * 4096 + bid * 32 + chunk * 4;
                    unsigned int words[4];
                    #pragma unroll
                    for (int word = 0; word < 4; word++) {
                        words[word] = tag_high;
                    }
                    unsigned long long base = peer_base0;
                    if (destination == 1) {
                        base = peer_base1;
                    }
                    if (destination == 2) {
                        base = peer_base2;
                    }
                    if (destination == 3) {
                        base = peer_base3;
                    }
                    if (destination == 4) {
                        base = peer_base4;
                    }
                    if (destination == 5) {
                        base = peer_base5;
                    }
                    if (destination == 6) {
                        base = peer_base6;
                    }
                    if (destination == 7) {
                        base = peer_base7;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base + (unsigned long long)(first * 4))), "r"((words)[0]), "r"((words)[1]), "r"((words)[2]), "r"((words)[3]) : "memory");
                }
                int query = warp / 2;
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp % 2 == 0 && lane < 12 && query < 1) {
                    unsigned int _local_o_words_reg_0[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _local_o_words_reg_0[_lr] = _smem_ptr[(query * 24 + lane * 2) + _lr];
                    }
                    float _local_o_words_reg_0_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_local_o_words_reg_0_f32[_pair * 2])[0]), "=f"((&_local_o_words_reg_0_f32[_pair * 2])[1])
                            : "r"(_local_o_words_reg_0[_pair]));
                    }
                    #pragma unroll
                    for (int physical = 1; physical < 8; physical++) {
                        unsigned int _received_words_reg_0[2];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 2; _lr++)
                                _received_words_reg_0[_lr] = _smem_ptr[(query * 7 * 24 + (physical - 1) * 24 + lane * 2) + _lr];
                        }
                        float _received_words_reg_0_f32[4];
                        #pragma unroll
                        for (int _pair = 0; _pair < 2; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&_received_words_reg_0_f32[_pair * 2])[0]), "=f"((&_received_words_reg_0_f32[_pair * 2])[1])
                                : "r"(_received_words_reg_0[_pair]));
                        }
                        #pragma unroll
                        for (int word_1 = 0; word_1 < 4; word_1++) {
                            _local_o_words_reg_0_f32[word_1] = _local_o_words_reg_0_f32[word_1] + _received_words_reg_0_f32[word_1];
                        }
                    }
                    unsigned int reduced_pair[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_local_o_words_reg_0_f32[_lp*2 + 0], _local_o_words_reg_0_f32[_lp*2+1 + 0]));
                        reduced_pair[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)((query * 24 + lane * 2) * 4)), "r"(reduced_pair[0]), "r"(reduced_pair[1]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    #pragma unroll
                    for (int token_1 = 0; token_1 < 1; token_1++) {
                        Final[token_1 * 6144 + bid * 48 + tid] = (float)local_o[token_1 * 48 + tid] + (float)residual[token_1 * 48 + tid];
                    }
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            {
                asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            int position_1 = CurPos[0];
            int long_context_1 = (int)(position_1 + 1 > 2048);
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
                if (tid < 262) {
                    int lane_1 = tid - 256;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_1 * 16)), "l"(X + (lane_1 / 6 * 6144 + bid * 48 + lane_1 % 6 * 8)));
                }
                asm volatile("cp.async.commit_group;");
            }
            if (bid < 128) {
                asm volatile("cp.async.wait_group 0;");
                int lane_2 = tid - 256;
                int parity_1 = (int)((epoch_1 + 1) % 2);
                unsigned long long base_1 = peer_base0;
                int item = lane_2;
                unsigned int incoming[3];
                if (lane_2 < 56) {
                    #pragma unroll 1
                    for (int _poll = 0; _poll < 1; _poll += 0) {
                        uint32_t _sysv_ld_0[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_1) + (item / 56 * 57344 + item / 8 % 7 * 8192 + parity_1 * 4096 + bid * 32 + item % 8 * 4)) : "memory");
                        unsigned int stale = 0;
                        stale = stale | _sysv_ld_0[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_0[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_0[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_0[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        if (stale == 0) {
                            incoming[0] = _sysv_ld_0[0] & 16777215 | _sysv_ld_0[1] << 24;
                            incoming[1] = _sysv_ld_0[1] >> 8 & 65535 | _sysv_ld_0[2] << 16;
                            incoming[2] = _sysv_ld_0[2] >> 16 & 255 | _sysv_ld_0[3] << 8;
                            break;
                        }
                    }
                }
                int item_0 = lane_2;
                if (item_0 < 56) {
                    int word_2 = item_0 / 8 * 24 + item_0 % 8 * 3;
                    #pragma unroll
                    for (int pair = 0; pair < 3; pair++) {
                        received_words[word_2 + pair] = incoming[pair];
                    }
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
            }
        }
    }

    // Cleanup
}

} // extern "C"

