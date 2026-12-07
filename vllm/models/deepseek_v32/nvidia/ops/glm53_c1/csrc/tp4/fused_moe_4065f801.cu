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
#define SMEM_LOGITS_OFF 9216
#define SMEM_LOGITS_STAGE_BYTES 1024
#define SMEM_LOGITS_STRIDE 1024
#define SMEM_CORRECTED_OFF 10240
#define SMEM_CORRECTED_STAGE_BYTES 1024
#define SMEM_CORRECTED_STRIDE 1024
#define SMEM_SCORES_OFF 11264
#define SMEM_SCORES_STAGE_BYTES 1024
#define SMEM_SCORES_STRIDE 1024
#define SMEM_ROUTE_IDS_OFF 12288
#define SMEM_ROUTE_IDS_STAGE_BYTES 32
#define SMEM_ROUTE_IDS_STRIDE 32
#define SMEM_ROUTE_WEIGHTS_OFF 12320
#define SMEM_ROUTE_WEIGHTS_STAGE_BYTES 32
#define SMEM_ROUTE_WEIGHTS_STRIDE 32
#define SMEM_EPOCH_SLOT_OFF 12352
#define SMEM_EPOCH_SLOT_STAGE_BYTES 4
#define SMEM_EPOCH_SLOT_STRIDE 4
#define SMEM_RESIDUAL_OFF 12416
#define SMEM_RESIDUAL_STAGE_BYTES 96
#define SMEM_RESIDUAL_STRIDE 96
#define SMEM_LOCAL_O_OFF 12544
#define SMEM_LOCAL_O_STAGE_BYTES 96
#define SMEM_LOCAL_O_STRIDE 96
#define SMEM_LOCAL_O_WORDS_OFF 12544
#define SMEM_LOCAL_O_WORDS_STAGE_BYTES 96
#define SMEM_LOCAL_O_WORDS_STRIDE 96
#define SMEM_RECEIVED_OFF 12672
#define SMEM_RECEIVED_STAGE_BYTES 288
#define SMEM_RECEIVED_STRIDE 288
#define SMEM_RECEIVED_WORDS_OFF 12672
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 288
#define SMEM_RECEIVED_WORDS_STRIDE 288
#define SMEM_ACT_WORDS_OFF 13568
#define SMEM_ACT_WORDS_STAGE_BYTES 9216
#define SMEM_ACT_WORDS_STRIDE 9216
#define SMEM_NORM_OFF 23552
#define SMEM_NORM_STAGE_BYTES 12288
#define SMEM_NORM_STRIDE 12288
#define SMEM_NORM_WORDS_OFF 23552
#define SMEM_NORM_WORDS_STAGE_BYTES 12288
#define SMEM_NORM_WORDS_STRIDE 12288
#define SMEM_RING_OFF 35840
#define SMEM_RING_STAGE_BYTES 196608
#define SMEM_RING_STRIDE 196608
#define SMEM_RING_BF16_OFF 35840
#define SMEM_RING_BF16_STAGE_BYTES 131072
#define SMEM_RING_BF16_STRIDE 131072
#define SMEM_RING_U32_OFF 35840
#define SMEM_RING_U32_STAGE_BYTES 196608
#define SMEM_RING_U32_STRIDE 196608
#define SMEM_TOTAL 232448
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


__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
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
kernel_glm53_fused_moe_bf16_tp4(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Gamma, __nv_bfloat16* __restrict__ RouterWeight, float* __restrict__ CorrectionBias, uint8_t* __restrict__ RoutedUp, uint8_t* __restrict__ RoutedDown, uint8_t* __restrict__ SharedUp, uint8_t* __restrict__ SharedDown, float* __restrict__ RouterLogits, __nv_bfloat16* __restrict__ Activation, int* __restrict__ RouteIds, float* __restrict__ RouteWeights, __nv_bfloat16* __restrict__ LocalO, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, uint8_t* __restrict__ ExpertMaps)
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
    #define route_full_addr (mbar_base + 72)
    #define routes_full_addr (mbar_base + 80)
    #define dn_full_addr (mbar_base + 88)
    #define dn_empty_addr (mbar_base + 152)
    #define up_published_addr (mbar_base + 216)
    #define act_full_addr (mbar_base + 224)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    float* scratch = reinterpret_cast<float*>(smem_raw + 1024);
    const int scratch_addr = smem + 1024;
    float* logits = reinterpret_cast<float*>(smem_raw + 9216);
    const int logits_addr = smem + 9216;
    float* corrected = reinterpret_cast<float*>(smem_raw + 10240);
    const int corrected_addr = smem + 10240;
    float* scores = reinterpret_cast<float*>(smem_raw + 11264);
    const int scores_addr = smem + 11264;
    int* route_ids = reinterpret_cast<int*>(smem_raw + 12288);
    const int route_ids_addr = smem + 12288;
    float* route_weights = reinterpret_cast<float*>(smem_raw + 12320);
    const int route_weights_addr = smem + 12320;
    unsigned int* epoch_slot = reinterpret_cast<unsigned int*>(smem_raw + 12352);
    const int epoch_slot_addr = smem + 12352;
    __nv_bfloat16* residual = reinterpret_cast<__nv_bfloat16*>(smem_raw + 12416);
    const int residual_addr = smem + 12416;
    __nv_bfloat16* local_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 12544);
    const int local_o_addr = smem + 12544;
    unsigned int* local_o_words = reinterpret_cast<unsigned int*>(smem_raw + 12544);
    const int local_o_words_addr = smem + 12544;
    __nv_bfloat16* received = reinterpret_cast<__nv_bfloat16*>(smem_raw + 12672);
    const int received_addr = smem + 12672;
    unsigned int* received_words = reinterpret_cast<unsigned int*>(smem_raw + 12672);
    const int received_words_addr = smem + 12672;
    unsigned int* act_words = reinterpret_cast<unsigned int*>(smem_raw + 13568);
    const int act_words_addr = smem + 13568;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 23552);
    const int norm_addr = smem + 23552;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 23552);
    const int norm_words_addr = smem + 23552;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 35840);
    const int ring_addr = smem + 35840;
    __nv_bfloat16* ring_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 35840);
    const int ring_bf16_addr = smem + 35840;
    unsigned int* ring_u32 = reinterpret_cast<unsigned int*>(smem_raw + 35840);
    const int ring_u32_addr = smem + 35840;

    // Mbarrier init (9 pipeline groups, 0 ordered-sequence groups, 33 barriers)
    // Mbarriers at smem_raw[0..264)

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
            // route_full: 1 barriers, init_count=1
            mbarrier_init(smem + 72, 1);
            // routes_full: 1 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            // dn_full: 8 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            // dn_empty: 8 barriers, init_count=256
            mbarrier_init(smem + 152, 256);
            mbarrier_init(smem + 160, 256);
            mbarrier_init(smem + 168, 256);
            mbarrier_init(smem + 176, 256);
            mbarrier_init(smem + 184, 256);
            mbarrier_init(smem + 192, 256);
            mbarrier_init(smem + 200, 256);
            mbarrier_init(smem + 208, 256);
            // up_published: 1 barriers, init_count=1
            mbarrier_init(smem + 216, 1);
            // act_full: 5 barriers, init_count=32
            mbarrier_init(smem + 224, 32);
            mbarrier_init(smem + 232, 32);
            mbarrier_init(smem + 240, 32);
            mbarrier_init(smem + 248, 32);
            mbarrier_init(smem + 256, 32);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
            float _vec_load_0[8];
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(Gamma + tid * 8);
                uint4 _vld_0[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_0[_blk] = _vptr_0[_blk];
                    uint32_t* _vpairs_0 = reinterpret_cast<uint32_t*>(&_vld_0[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_vec_load_0[0 + _blk * 8 + _pair * 2])[0]), "=f"((&_vec_load_0[0 + _blk * 8 + _pair * 2])[1])
                            : "r"(_vpairs_0[_pair]));
                    }
                }
            }
            float _vec_load_1[8];
            {
                const uint4* _vptr_1 = reinterpret_cast<const uint4*>(Gamma + 2048 + tid * 8);
                uint4 _vld_1[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_1[_blk] = _vptr_1[_blk];
                    uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_vec_load_1[0 + _blk * 8 + _pair * 2])[0]), "=f"((&_vec_load_1[0 + _blk * 8 + _pair * 2])[1])
                            : "r"(_vpairs_1[_pair]));
                    }
                }
            }
            float _vec_load_2[8];
            {
                const uint4* _vptr_2 = reinterpret_cast<const uint4*>(Gamma + 4096 + tid * 8);
                uint4 _vld_2[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_2[_blk] = _vptr_2[_blk];
                    uint32_t* _vpairs_2 = reinterpret_cast<uint32_t*>(&_vld_2[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_vec_load_2[0 + _blk * 8 + _pair * 2])[0]), "=f"((&_vec_load_2[0 + _blk * 8 + _pair * 2])[1])
                            : "r"(_vpairs_2[_pair]));
                    }
                }
            }
            float early_bias = CorrectionBias[tid];
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
            float square = 0.0f;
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
                float _fma_0 = __fmaf_rn(_norm_words_reg_0_f32[item], _norm_words_reg_0_f32[item], square);
                square = _fma_0;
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
                float _fma_1 = __fmaf_rn(_norm_words_reg_1_f32[item_1], _norm_words_reg_1_f32[item_1], square);
                square = _fma_1;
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
                float _fma_2 = __fmaf_rn(_norm_words_reg_2_f32[item_2], _norm_words_reg_2_f32[item_2], square);
                square = _fma_2;
            }
            #pragma unroll
            for (int step = 0; step < 5; step++) {
                float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, square, 16 >> step, 32);
                square = square + _shfl_down_0;
            }
            if (lane == 0) {
                scratch[warp] = square;
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            float total = scratch[0];
            #pragma unroll
            for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                total = total + scratch[warp_1];
            }
            float _fdiv_rn_0 = __fdiv_rn(total, 6144.0f);
            float _rsqrt_0 = rsqrtf(_fdiv_rn_0 + 1e-05f);
            float inverse = _rsqrt_0;
            float normalized[8];
            #pragma unroll
            for (int item_3 = 0; item_3 < 8; item_3++) {
                normalized[item_3] = values[item_3] * inverse * _vec_load_0[item_3];
            }
            unsigned int packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized[_lp*2 + 0], normalized[_lp*2+1 + 0]));
                packed[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(tid * 8 * 2)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
            float normalized_0[8];
            #pragma unroll
            for (int item_4 = 0; item_4 < 8; item_4++) {
                normalized_0[item_4] = values[8 + item_4] * inverse * _vec_load_1[item_4];
            }
            unsigned int packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized_0[_lp*2 + 0], normalized_0[_lp*2+1 + 0]));
                packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(packed_1[0]), "r"(packed_1[1]), "r"(packed_1[2]), "r"(packed_1[3]) : "memory");
            float normalized_2[8];
            #pragma unroll
            for (int item_5 = 0; item_5 < 8; item_5++) {
                normalized_2[item_5] = values[16 + item_5] * inverse * _vec_load_2[item_5];
            }
            unsigned int packed_3[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized_2[_lp*2 + 0], normalized_2[_lp*2+1 + 0]));
                packed_3[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(packed_3[0]), "r"(packed_3[1]), "r"(packed_3[2]), "r"(packed_3[3]) : "memory");
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch = epoch_slot[0];
            if (bid >= 128) {
                int shared_row16 = bid - 128;
                float accum[8];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    #pragma unroll
                    for (int item_6 = 0; item_6 < 4; item_6++) {
                        accum[m * 4 + item_6] = 0.0f;
                    }
                }
                #pragma unroll 1
                for (int page = 0; page < 12; page++) {
                    int sequence = page;
                    int slot = sequence % 4;
                    mbarrier_wait(ring_full_addr + (slot) * 8, sequence / 4 % 2);
                    int k0 = page * 512 + warp * 64;
                    unsigned int b_0[2];
                    unsigned int b_1[2];
                    unsigned int b_2[2];
                    unsigned int b_3[2];
                    int lane_pair = lane % 4;
                    unsigned int _norm_words_reg_3[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_3[_lr] = _smem_ptr[((k0 + lane_pair * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_4[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_4[_lr] = _smem_ptr[((k0 + lane_pair * 2) / 2 + 4) + _lr];
                    }
                    b_0[0] = _norm_words_reg_3[0];
                    b_0[1] = _norm_words_reg_4[0];
                    int lane_pair_0 = lane % 4;
                    unsigned int _norm_words_reg_5[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_5[_lr] = _smem_ptr[((k0 + 16 + lane_pair_0 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_6[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_6[_lr] = _smem_ptr[((k0 + 16 + lane_pair_0 * 2) / 2 + 4) + _lr];
                    }
                    b_1[0] = _norm_words_reg_5[0];
                    b_1[1] = _norm_words_reg_6[0];
                    int lane_pair_1 = lane % 4;
                    unsigned int _norm_words_reg_7[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_7[_lr] = _smem_ptr[((k0 + 32 + lane_pair_1 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_8[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_8[_lr] = _smem_ptr[((k0 + 32 + lane_pair_1 * 2) / 2 + 4) + _lr];
                    }
                    b_2[0] = _norm_words_reg_7[0];
                    b_2[1] = _norm_words_reg_8[0];
                    int lane_pair_2 = lane % 4;
                    unsigned int _norm_words_reg_9[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_9[_lr] = _smem_ptr[((k0 + 48 + lane_pair_2 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_10[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_10[_lr] = _smem_ptr[((k0 + 48 + lane_pair_2 * 2) / 2 + 4) + _lr];
                    }
                    b_3[0] = _norm_words_reg_9[0];
                    b_3[1] = _norm_words_reg_10[0];
                    unsigned int _ring_u32_reg_0[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_0[_lr] = _smem_ptr[(slot * 8192 + warp * 4 * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_0[0]), "r"(_ring_u32_reg_0[1]), "r"(_ring_u32_reg_0[2]), "r"(_ring_u32_reg_0[3]), "r"(b_0[0]), "r"(b_0[1]));
                    unsigned int _ring_u32_reg_1[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_1[_lr] = _smem_ptr[(slot * 8192 + (8 + warp) * 4 * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_1[0]), "r"(_ring_u32_reg_1[1]), "r"(_ring_u32_reg_1[2]), "r"(_ring_u32_reg_1[3]), "r"(b_0[0]), "r"(b_0[1]));
                    unsigned int _ring_u32_reg_2[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_2[_lr] = _smem_ptr[(slot * 8192 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_2[0]), "r"(_ring_u32_reg_2[1]), "r"(_ring_u32_reg_2[2]), "r"(_ring_u32_reg_2[3]), "r"(b_1[0]), "r"(b_1[1]));
                    unsigned int _ring_u32_reg_3[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_3[_lr] = _smem_ptr[(slot * 8192 + ((8 + warp) * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_3[0]), "r"(_ring_u32_reg_3[1]), "r"(_ring_u32_reg_3[2]), "r"(_ring_u32_reg_3[3]), "r"(b_1[0]), "r"(b_1[1]));
                    unsigned int _ring_u32_reg_4[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_4[_lr] = _smem_ptr[(slot * 8192 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_4[0]), "r"(_ring_u32_reg_4[1]), "r"(_ring_u32_reg_4[2]), "r"(_ring_u32_reg_4[3]), "r"(b_2[0]), "r"(b_2[1]));
                    unsigned int _ring_u32_reg_5[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_5[_lr] = _smem_ptr[(slot * 8192 + ((8 + warp) * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_5[0]), "r"(_ring_u32_reg_5[1]), "r"(_ring_u32_reg_5[2]), "r"(_ring_u32_reg_5[3]), "r"(b_2[0]), "r"(b_2[1]));
                    unsigned int _ring_u32_reg_6[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_6[_lr] = _smem_ptr[(slot * 8192 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_u32_reg_6[0]), "r"(_ring_u32_reg_6[1]), "r"(_ring_u32_reg_6[2]), "r"(_ring_u32_reg_6[3]), "r"(b_3[0]), "r"(b_3[1]));
                    unsigned int _ring_u32_reg_7[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_7[_lr] = _smem_ptr[(slot * 8192 + ((8 + warp) * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_u32_reg_7[0]), "r"(_ring_u32_reg_7[1]), "r"(_ring_u32_reg_7[2]), "r"(_ring_u32_reg_7[3]), "r"(b_3[0]), "r"(b_3[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot) * 8);
                }
                int group = lane / 4;
                if (lane % 4 == 0) {
                    #pragma unroll
                    for (int m_1 = 0; m_1 < 2; m_1++) {
                        scratch[warp * 49 + m_1 * 16 + group] = accum[m_1 * 4];
                        scratch[warp * 49 + m_1 * 16 + group + 8] = accum[m_1 * 4 + 2];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 16) {
                    float total_0 = scratch[tid];
                    #pragma unroll
                    for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                        total_0 = total_0 + scratch[warp_2 * 49 + tid];
                    }
                    float gate = total_0;
                    float total_1 = scratch[16 + tid];
                    #pragma unroll
                    for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                        total_1 = total_1 + scratch[warp_3 * 49 + (16 + tid)];
                    }
                    float up = total_1;
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(gate);
                    gate = (float)_cvt_bf16_0;
                    __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(up);
                    up = (float)_cvt_bf16_1;
                    float _exp2_0 = approx_exp2((-gate) * 1.4426950408889634f);
                    float _rcp_0 = __frcp_rn(1.0f + _exp2_0);
                    float silu = gate * _rcp_0;
                    Activation[shared_row16 * 16 + tid] = silu * up;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float accum_0[8];
                #pragma unroll
                for (int m_2 = 0; m_2 < 2; m_2++) {
                    #pragma unroll
                    for (int item_7 = 0; item_7 < 4; item_7++) {
                        accum_0[m_2 * 4 + item_7] = 0.0f;
                    }
                }
                #pragma unroll 1
                for (int page_1 = 0; page_1 < 12; page_1++) {
                    int sequence_1 = 12 + page_1;
                    int slot_1 = sequence_1 % 4;
                    mbarrier_wait(ring_full_addr + (slot_1) * 8, sequence_1 / 4 % 2);
                    int k0_1 = page_1 * 512 + warp * 64;
                    unsigned int b_0_1[2];
                    unsigned int b_1_1[2];
                    unsigned int b_2_1[2];
                    unsigned int b_3_1[2];
                    int lane_pair_3 = lane % 4;
                    unsigned int _norm_words_reg_11[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_11[_lr] = _smem_ptr[((k0_1 + lane_pair_3 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_12[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_12[_lr] = _smem_ptr[((k0_1 + lane_pair_3 * 2) / 2 + 4) + _lr];
                    }
                    b_0_1[0] = _norm_words_reg_11[0];
                    b_0_1[1] = _norm_words_reg_12[0];
                    int lane_pair_0_1 = lane % 4;
                    unsigned int _norm_words_reg_13[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_13[_lr] = _smem_ptr[((k0_1 + 16 + lane_pair_0_1 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_14[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_14[_lr] = _smem_ptr[((k0_1 + 16 + lane_pair_0_1 * 2) / 2 + 4) + _lr];
                    }
                    b_1_1[0] = _norm_words_reg_13[0];
                    b_1_1[1] = _norm_words_reg_14[0];
                    int lane_pair_1_1 = lane % 4;
                    unsigned int _norm_words_reg_15[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_15[_lr] = _smem_ptr[((k0_1 + 32 + lane_pair_1_1 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_16[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_16[_lr] = _smem_ptr[((k0_1 + 32 + lane_pair_1_1 * 2) / 2 + 4) + _lr];
                    }
                    b_2_1[0] = _norm_words_reg_15[0];
                    b_2_1[1] = _norm_words_reg_16[0];
                    int lane_pair_2_1 = lane % 4;
                    unsigned int _norm_words_reg_17[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_17[_lr] = _smem_ptr[((k0_1 + 48 + lane_pair_2_1 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_18[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_18[_lr] = _smem_ptr[((k0_1 + 48 + lane_pair_2_1 * 2) / 2 + 4) + _lr];
                    }
                    b_3_1[0] = _norm_words_reg_17[0];
                    b_3_1[1] = _norm_words_reg_18[0];
                    unsigned int _ring_u32_reg_8[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_8[_lr] = _smem_ptr[(slot_1 * 8192 + warp * 4 * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                        : "r"(_ring_u32_reg_8[0]), "r"(_ring_u32_reg_8[1]), "r"(_ring_u32_reg_8[2]), "r"(_ring_u32_reg_8[3]), "r"(b_0_1[0]), "r"(b_0_1[1]));
                    unsigned int _ring_u32_reg_9[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_9[_lr] = _smem_ptr[(slot_1 * 8192 + (8 + warp) * 4 * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                        : "r"(_ring_u32_reg_9[0]), "r"(_ring_u32_reg_9[1]), "r"(_ring_u32_reg_9[2]), "r"(_ring_u32_reg_9[3]), "r"(b_0_1[0]), "r"(b_0_1[1]));
                    unsigned int _ring_u32_reg_10[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_10[_lr] = _smem_ptr[(slot_1 * 8192 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                        : "r"(_ring_u32_reg_10[0]), "r"(_ring_u32_reg_10[1]), "r"(_ring_u32_reg_10[2]), "r"(_ring_u32_reg_10[3]), "r"(b_1_1[0]), "r"(b_1_1[1]));
                    unsigned int _ring_u32_reg_11[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_11[_lr] = _smem_ptr[(slot_1 * 8192 + ((8 + warp) * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                        : "r"(_ring_u32_reg_11[0]), "r"(_ring_u32_reg_11[1]), "r"(_ring_u32_reg_11[2]), "r"(_ring_u32_reg_11[3]), "r"(b_1_1[0]), "r"(b_1_1[1]));
                    unsigned int _ring_u32_reg_12[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_12[_lr] = _smem_ptr[(slot_1 * 8192 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                        : "r"(_ring_u32_reg_12[0]), "r"(_ring_u32_reg_12[1]), "r"(_ring_u32_reg_12[2]), "r"(_ring_u32_reg_12[3]), "r"(b_2_1[0]), "r"(b_2_1[1]));
                    unsigned int _ring_u32_reg_13[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_13[_lr] = _smem_ptr[(slot_1 * 8192 + ((8 + warp) * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                        : "r"(_ring_u32_reg_13[0]), "r"(_ring_u32_reg_13[1]), "r"(_ring_u32_reg_13[2]), "r"(_ring_u32_reg_13[3]), "r"(b_2_1[0]), "r"(b_2_1[1]));
                    unsigned int _ring_u32_reg_14[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_14[_lr] = _smem_ptr[(slot_1 * 8192 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[0]), "+f"(accum_0[1]), "+f"(accum_0[2]), "+f"(accum_0[3])
                        : "r"(_ring_u32_reg_14[0]), "r"(_ring_u32_reg_14[1]), "r"(_ring_u32_reg_14[2]), "r"(_ring_u32_reg_14[3]), "r"(b_3_1[0]), "r"(b_3_1[1]));
                    unsigned int _ring_u32_reg_15[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_15[_lr] = _smem_ptr[(slot_1 * 8192 + ((8 + warp) * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_0[4]), "+f"(accum_0[(4) + 1]), "+f"(accum_0[(4) + 2]), "+f"(accum_0[(4) + 3])
                        : "r"(_ring_u32_reg_15[0]), "r"(_ring_u32_reg_15[1]), "r"(_ring_u32_reg_15[2]), "r"(_ring_u32_reg_15[3]), "r"(b_3_1[0]), "r"(b_3_1[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot_1) * 8);
                }
                int group_1 = lane / 4;
                if (lane % 4 == 0) {
                    #pragma unroll
                    for (int m_3 = 0; m_3 < 2; m_3++) {
                        scratch[warp * 49 + m_3 * 16 + group_1] = accum_0[m_3 * 4];
                        scratch[warp * 49 + m_3 * 16 + group_1 + 8] = accum_0[m_3 * 4 + 2];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 16) {
                    float total_0_1 = scratch[tid];
                    #pragma unroll
                    for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                        total_0_1 = total_0_1 + scratch[warp_4 * 49 + tid];
                    }
                    float gate_1 = total_0_1;
                    float total_1_1 = scratch[16 + tid];
                    #pragma unroll
                    for (int warp_5 = 1; warp_5 < 8; warp_5++) {
                        total_1_1 = total_1_1 + scratch[warp_5 * 49 + (16 + tid)];
                    }
                    float up_1 = total_1_1;
                    __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(gate_1);
                    gate_1 = (float)_cvt_bf16_2;
                    __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(up_1);
                    up_1 = (float)_cvt_bf16_3;
                    float _exp2_1 = approx_exp2((-gate_1) * 1.4426950408889634f);
                    float _rcp_1 = __frcp_rn(1.0f + _exp2_1);
                    float silu_1 = gate_1 * _rcp_1;
                    Activation[256 + shared_row16 * 16 + tid] = silu_1 * up_1;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("fence.release.gpu;" ::: "memory");
                        unsigned int _atomic_old_2 = atomicAdd(Flags + (144 + bid), 1);
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_3 = atomicAdd(Flags + (576 + bid), 1);
                    }
                }
            } else {
                int slot_2 = 0;
                mbarrier_wait(ring_full_addr + (slot_2) * 8, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float acc[2];
                acc[0] = 0.0f;
                acc[1] = 0.0f;
                int column = tid * 8;
                unsigned int _norm_words_reg_19[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_19[_lr] = _smem_ptr[(column / 2) + _lr];
                }
                float _norm_words_reg_19_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_19_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_19_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_19[_pair]));
                }
                #pragma unroll
                for (int row = 0; row < 2; row++) {
                    unsigned int _ring_u32_reg_16[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_16[_lr] = _smem_ptr[((row * 6144 + column) / 2) + _lr];
                    }
                    float _ring_u32_reg_16_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_ring_u32_reg_16_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_16_f32[_pair * 2])[1])
                            : "r"(_ring_u32_reg_16[_pair]));
                    }
                    #pragma unroll
                    for (int item_8 = 0; item_8 < 8; item_8++) {
                        float _fma_3 = __fmaf_rn(_norm_words_reg_19_f32[item_8], _ring_u32_reg_16_f32[item_8], acc[row]);
                        acc[row] = _fma_3;
                    }
                }
                int column_0 = 2048 + tid * 8;
                unsigned int _norm_words_reg_20[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_20[_lr] = _smem_ptr[(column_0 / 2) + _lr];
                }
                float _norm_words_reg_20_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_20_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_20_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_20[_pair]));
                }
                #pragma unroll
                for (int row_1 = 0; row_1 < 2; row_1++) {
                    unsigned int _ring_u32_reg_17[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_17[_lr] = _smem_ptr[((row_1 * 6144 + column_0) / 2) + _lr];
                    }
                    float _ring_u32_reg_17_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_ring_u32_reg_17_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_17_f32[_pair * 2])[1])
                            : "r"(_ring_u32_reg_17[_pair]));
                    }
                    #pragma unroll
                    for (int item_9 = 0; item_9 < 8; item_9++) {
                        float _fma_4 = __fmaf_rn(_norm_words_reg_20_f32[item_9], _ring_u32_reg_17_f32[item_9], acc[row_1]);
                        acc[row_1] = _fma_4;
                    }
                }
                int column_1 = 4096 + tid * 8;
                unsigned int _norm_words_reg_21[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_21[_lr] = _smem_ptr[(column_1 / 2) + _lr];
                }
                float _norm_words_reg_21_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_21_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_21_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_21[_pair]));
                }
                #pragma unroll
                for (int row_2 = 0; row_2 < 2; row_2++) {
                    unsigned int _ring_u32_reg_18[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_u32_reg_18[_lr] = _smem_ptr[((row_2 * 6144 + column_1) / 2) + _lr];
                    }
                    float _ring_u32_reg_18_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_ring_u32_reg_18_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_18_f32[_pair * 2])[1])
                            : "r"(_ring_u32_reg_18[_pair]));
                    }
                    #pragma unroll
                    for (int item_10 = 0; item_10 < 8; item_10++) {
                        float _fma_5 = __fmaf_rn(_norm_words_reg_21_f32[item_10], _ring_u32_reg_18_f32[item_10], acc[row_2]);
                        acc[row_2] = _fma_5;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(ring_empty_addr + (slot_2) * 8);
                #pragma unroll
                for (int row_3 = 0; row_3 < 2; row_3++) {
                    #pragma unroll
                    for (int step_1 = 0; step_1 < 5; step_1++) {
                        float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, acc[row_3], 16 >> step_1, 32);
                        acc[row_3] = acc[row_3] + _shfl_down_1;
                    }
                }
                if (lane == 0) {
                    scratch[warp * 2] = acc[0];
                    scratch[warp * 2 + 1] = acc[1];
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 2) {
                    float total_0_2 = scratch[tid];
                    #pragma unroll
                    for (int warp_6 = 1; warp_6 < 8; warp_6++) {
                        total_0_2 = total_0_2 + scratch[warp_6 * 2 + tid];
                    }
                    RouterLogits[bid * 2 + tid] = total_0_2;
                }
                int row_4 = tid % 2;
                float total_2 = scratch[row_4];
                #pragma unroll
                for (int warp_7 = 1; warp_7 < 8; warp_7++) {
                    total_2 = total_2 + scratch[warp_7 * 2 + row_4];
                }
                atomicMax(&reinterpret_cast<unsigned long long*>(Flags + (3280 + tid / 2 * 512 + bid * 4 + row_4 * 2))[0], (unsigned long long)(epoch + 1) << 32 | (unsigned long long)__as_u32(total_2));
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_4 = atomicAdd(Flags + bid, 1);
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 1)) : "memory");
                unsigned long long _wait_acquire_mask_0;
                do {
                asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(_wait_acquire_mask_0) : "l"(reinterpret_cast<unsigned long long*>(reinterpret_cast<unsigned long long*>(Flags + (3280 + bid * 512 + tid * 2)))) : "memory");
                } while (((_wait_acquire_mask_0 ^ static_cast<unsigned long long>((unsigned long long)(epoch + 1) << 32)) & static_cast<unsigned long long>(-4294967296)) != 0);
                logits[tid] = __uint_as_float((unsigned int)_wait_acquire_mask_0);
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 2)) : "memory");
                float logit = logits[tid];
                float _exp2_2 = approx_exp2((-logit) * 1.4426950408889634f);
                float _rcp_2 = __frcp_rn(1.0f + _exp2_2);
                float score = _rcp_2;
                scores[tid] = score;
                float candidate = score + early_bias;
                if (candidate >= -3.4028234663852886e+38f && candidate <= 3.4028234663852886e+38f) {
                    corrected[tid] = candidate;
                } else {
                    corrected[tid] = -3.4028234663852886e+38f;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    float local[8];
                    #pragma unroll
                    for (int item_11 = 0; item_11 < 8; item_11++) {
                        local[item_11] = corrected[lane + 32 * item_11];
                    }
                    #pragma unroll
                    for (int slot_3 = 0; slot_3 < 8; slot_3++) {
                        float _max3_0;
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                        #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                        #endif
                        asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_0) : "f"(local[0]), "f"(local[1]), "f"(local[2]));
                        float _max3_1;
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                        #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                        #endif
                        asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_1) : "f"(local[3]), "f"(local[4]), "f"(local[5]));
                        float _fmax_0 = fmaxf(local[6], local[7]);
                        float _max3_2;
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                        #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                        #endif
                        asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_2) : "f"(_max3_0), "f"(_max3_1), "f"(_fmax_0));
                        float _warp_redux_f32_0;
                        asm volatile("redux.sync.max.NaN.f32 %0, %1, 0xffffffff;" : "=f"(_warp_redux_f32_0) : "f"(_max3_2));
                        unsigned int owned = 4294967295;
                        if (local[7] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 224);
                        }
                        if (local[6] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 192);
                        }
                        if (local[5] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 160);
                        }
                        if (local[4] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 128);
                        }
                        if (local[3] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 96);
                        }
                        if (local[2] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 64);
                        }
                        if (local[1] == _warp_redux_f32_0) {
                            owned = (unsigned int)(lane + 32);
                        }
                        if (local[0] == _warp_redux_f32_0) {
                            owned = (unsigned int)lane;
                        }
                        unsigned int _warp_redux_u32_0;
                        asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_0) : "r"(owned));
                        int best_id = (int)_warp_redux_u32_0;
                        #pragma unroll
                        for (int item_12 = 0; item_12 < 8; item_12++) {
                            if (best_id == lane + 32 * item_12) {
                                local[item_12] = -GLM53_INF;
                            }
                        }
                        if (lane == 0) {
                            route_ids[slot_3] = best_id;
                            if (slot_3 == bid / 16) {
                                mbarrier_arrive(route_full_addr);
                            }
                        }
                    }
                    __syncwarp();
                    float selected = 0.0f;
                    if (lane < 8) {
                        selected = scores[route_ids[lane]];
                    }
                    float total_0_3 = selected;
                    #pragma unroll
                    for (int step_2 = 0; step_2 < 5; step_2++) {
                        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, total_0_3, 16 >> step_2);
                        total_0_3 = total_0_3 + _shfl_xor_0;
                    }
                    if (total_0_3 <= 0.0f) {
                        total_0_3 = 1.0f;
                    }
                    if (lane < 8) {
                        float _fdiv_rn_1 = __fdiv_rn(selected * 2.5f, total_0_3);
                        float weight = _fdiv_rn_1;
                        route_weights[lane] = weight;
                        if (bid == 0) {
                            RouteIds[lane] = route_ids[lane];
                            RouteWeights[lane] = weight;
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        mbarrier_arrive(routes_full_addr);
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 3)) : "memory");
                int plane = 1 + bid / 16;
                int row16 = bid % 16;
                float accum_1[8];
                #pragma unroll
                for (int m_4 = 0; m_4 < 2; m_4++) {
                    #pragma unroll
                    for (int item_13 = 0; item_13 < 4; item_13++) {
                        accum_1[m_4 * 4 + item_13] = 0.0f;
                    }
                }
                #pragma unroll 1
                for (int page_2 = 0; page_2 < 12; page_2++) {
                    int sequence_2 = 1 + page_2;
                    int slot_0 = sequence_2 % 4;
                    mbarrier_wait(ring_full_addr + (slot_0) * 8, sequence_2 / 4 % 2);
                    int k0_2 = page_2 * 512 + warp * 64;
                    unsigned int b_0_2[2];
                    unsigned int b_1_2[2];
                    unsigned int b_2_2[2];
                    unsigned int b_3_2[2];
                    int lane_pair_4 = lane % 4;
                    unsigned int _norm_words_reg_22[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_22[_lr] = _smem_ptr[((k0_2 + lane_pair_4 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_23[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_23[_lr] = _smem_ptr[((k0_2 + lane_pair_4 * 2) / 2 + 4) + _lr];
                    }
                    b_0_2[0] = _norm_words_reg_22[0];
                    b_0_2[1] = _norm_words_reg_23[0];
                    int lane_pair_1_2 = lane % 4;
                    unsigned int _norm_words_reg_24[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_24[_lr] = _smem_ptr[((k0_2 + 16 + lane_pair_1_2 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_25[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_25[_lr] = _smem_ptr[((k0_2 + 16 + lane_pair_1_2 * 2) / 2 + 4) + _lr];
                    }
                    b_1_2[0] = _norm_words_reg_24[0];
                    b_1_2[1] = _norm_words_reg_25[0];
                    int lane_pair_2_2 = lane % 4;
                    unsigned int _norm_words_reg_26[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_26[_lr] = _smem_ptr[((k0_2 + 32 + lane_pair_2_2 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_27[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_27[_lr] = _smem_ptr[((k0_2 + 32 + lane_pair_2_2 * 2) / 2 + 4) + _lr];
                    }
                    b_2_2[0] = _norm_words_reg_26[0];
                    b_2_2[1] = _norm_words_reg_27[0];
                    int lane_pair_3_1 = lane % 4;
                    unsigned int _norm_words_reg_28[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_28[_lr] = _smem_ptr[((k0_2 + 48 + lane_pair_3_1 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_29[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_29[_lr] = _smem_ptr[((k0_2 + 48 + lane_pair_3_1 * 2) / 2 + 4) + _lr];
                    }
                    b_3_2[0] = _norm_words_reg_28[0];
                    b_3_2[1] = _norm_words_reg_29[0];
                    unsigned int up_a[4];
                    int up_row = lane % 16;
                    int up_unit = lane / 16 ^ up_row % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a[0]), "=r"(up_a[1]), "=r"(up_a[2]), "=r"(up_a[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row * 128) + (unsigned int)(up_unit * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(up_a[0]), "r"(up_a[1]), "r"(up_a[2]), "r"(up_a[3]), "r"(b_0_2[0]), "r"(b_0_2[1]));
                    unsigned int up_a_4[4];
                    int up_row_5 = lane % 16;
                    int up_unit_6 = lane / 16 ^ up_row_5 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_4[0]), "=r"(up_a_4[1]), "=r"(up_a_4[2]), "=r"(up_a_4[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_5 * 128) + (unsigned int)(up_unit_6 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(up_a_4[0]), "r"(up_a_4[1]), "r"(up_a_4[2]), "r"(up_a_4[3]), "r"(b_0_2[0]), "r"(b_0_2[1]));
                    unsigned int up_a_7[4];
                    int up_row_8 = lane % 16;
                    int up_unit_9 = 2 + lane / 16 ^ up_row_8 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_7[0]), "=r"(up_a_7[1]), "=r"(up_a_7[2]), "=r"(up_a_7[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_8 * 128) + (unsigned int)(up_unit_9 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(up_a_7[0]), "r"(up_a_7[1]), "r"(up_a_7[2]), "r"(up_a_7[3]), "r"(b_1_2[0]), "r"(b_1_2[1]));
                    unsigned int up_a_10[4];
                    int up_row_11 = lane % 16;
                    int up_unit_12 = 2 + lane / 16 ^ up_row_11 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_10[0]), "=r"(up_a_10[1]), "=r"(up_a_10[2]), "=r"(up_a_10[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_11 * 128) + (unsigned int)(up_unit_12 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(up_a_10[0]), "r"(up_a_10[1]), "r"(up_a_10[2]), "r"(up_a_10[3]), "r"(b_1_2[0]), "r"(b_1_2[1]));
                    unsigned int up_a_13[4];
                    int up_row_14 = lane % 16;
                    int up_unit_15 = 4 + lane / 16 ^ up_row_14 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_13[0]), "=r"(up_a_13[1]), "=r"(up_a_13[2]), "=r"(up_a_13[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_14 * 128) + (unsigned int)(up_unit_15 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(up_a_13[0]), "r"(up_a_13[1]), "r"(up_a_13[2]), "r"(up_a_13[3]), "r"(b_2_2[0]), "r"(b_2_2[1]));
                    unsigned int up_a_16[4];
                    int up_row_17 = lane % 16;
                    int up_unit_18 = 4 + lane / 16 ^ up_row_17 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_16[0]), "=r"(up_a_16[1]), "=r"(up_a_16[2]), "=r"(up_a_16[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_17 * 128) + (unsigned int)(up_unit_18 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(up_a_16[0]), "r"(up_a_16[1]), "r"(up_a_16[2]), "r"(up_a_16[3]), "r"(b_2_2[0]), "r"(b_2_2[1]));
                    unsigned int up_a_19[4];
                    int up_row_20 = lane % 16;
                    int up_unit_21 = 6 + lane / 16 ^ up_row_20 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_19[0]), "=r"(up_a_19[1]), "=r"(up_a_19[2]), "=r"(up_a_19[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_20 * 128) + (unsigned int)(up_unit_21 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                        : "r"(up_a_19[0]), "r"(up_a_19[1]), "r"(up_a_19[2]), "r"(up_a_19[3]), "r"(b_3_2[0]), "r"(b_3_2[1]));
                    unsigned int up_a_22[4];
                    int up_row_23 = lane % 16;
                    int up_unit_24 = 6 + lane / 16 ^ up_row_23 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_22[0]), "=r"(up_a_22[1]), "=r"(up_a_22[2]), "=r"(up_a_22[3])
                        : "r"(ring_addr + (unsigned int)(slot_0 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_23 * 128) + (unsigned int)(up_unit_24 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_1[4]), "+f"(accum_1[(4) + 1]), "+f"(accum_1[(4) + 2]), "+f"(accum_1[(4) + 3])
                        : "r"(up_a_22[0]), "r"(up_a_22[1]), "r"(up_a_22[2]), "r"(up_a_22[3]), "r"(b_3_2[0]), "r"(b_3_2[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot_0) * 8);
                }
                int group_2 = lane / 4;
                if (lane % 4 == 0) {
                    #pragma unroll
                    for (int m_5 = 0; m_5 < 2; m_5++) {
                        scratch[warp * 49 + m_5 * 16 + group_2] = accum_1[m_5 * 4];
                        scratch[warp * 49 + m_5 * 16 + group_2 + 8] = accum_1[m_5 * 4 + 2];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 16) {
                    float total_0_4 = scratch[tid];
                    #pragma unroll
                    for (int warp_8 = 1; warp_8 < 8; warp_8++) {
                        total_0_4 = total_0_4 + scratch[warp_8 * 49 + tid];
                    }
                    float gate_2 = total_0_4;
                    float total_1_2 = scratch[16 + tid];
                    #pragma unroll
                    for (int warp_9 = 1; warp_9 < 8; warp_9++) {
                        total_1_2 = total_1_2 + scratch[warp_9 * 49 + (16 + tid)];
                    }
                    float up_2 = total_1_2;
                    __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(gate_2);
                    gate_2 = (float)_cvt_bf16_4;
                    __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(up_2);
                    up_2 = (float)_cvt_bf16_5;
                    float _exp2_3 = approx_exp2((-gate_2) * 1.4426950408889634f);
                    float _rcp_3 = __frcp_rn(1.0f + _exp2_3);
                    float silu_2 = gate_2 * _rcp_3;
                    Activation[plane * 512 + row16 * 16 + tid] = silu_2 * up_2;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float accum_3[8];
                #pragma unroll
                for (int m_6 = 0; m_6 < 2; m_6++) {
                    #pragma unroll
                    for (int item_14 = 0; item_14 < 4; item_14++) {
                        accum_3[m_6 * 4 + item_14] = 0.0f;
                    }
                }
                #pragma unroll 1
                for (int page_3 = 0; page_3 < 12; page_3++) {
                    int sequence_3 = 13 + page_3;
                    int slot_0_1 = sequence_3 % 4;
                    mbarrier_wait(ring_full_addr + (slot_0_1) * 8, sequence_3 / 4 % 2);
                    int k0_3 = page_3 * 512 + warp * 64;
                    unsigned int b_0_3[2];
                    unsigned int b_1_3[2];
                    unsigned int b_2_3[2];
                    unsigned int b_3_3[2];
                    int lane_pair_5 = lane % 4;
                    unsigned int _norm_words_reg_30[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_30[_lr] = _smem_ptr[((k0_3 + lane_pair_5 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_31[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_31[_lr] = _smem_ptr[((k0_3 + lane_pair_5 * 2) / 2 + 4) + _lr];
                    }
                    b_0_3[0] = _norm_words_reg_30[0];
                    b_0_3[1] = _norm_words_reg_31[0];
                    int lane_pair_1_3 = lane % 4;
                    unsigned int _norm_words_reg_32[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_32[_lr] = _smem_ptr[((k0_3 + 16 + lane_pair_1_3 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_33[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_33[_lr] = _smem_ptr[((k0_3 + 16 + lane_pair_1_3 * 2) / 2 + 4) + _lr];
                    }
                    b_1_3[0] = _norm_words_reg_32[0];
                    b_1_3[1] = _norm_words_reg_33[0];
                    int lane_pair_2_3 = lane % 4;
                    unsigned int _norm_words_reg_34[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_34[_lr] = _smem_ptr[((k0_3 + 32 + lane_pair_2_3 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_35[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_35[_lr] = _smem_ptr[((k0_3 + 32 + lane_pair_2_3 * 2) / 2 + 4) + _lr];
                    }
                    b_2_3[0] = _norm_words_reg_34[0];
                    b_2_3[1] = _norm_words_reg_35[0];
                    int lane_pair_3_2 = lane % 4;
                    unsigned int _norm_words_reg_36[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_36[_lr] = _smem_ptr[((k0_3 + 48 + lane_pair_3_2 * 2) / 2) + _lr];
                    }
                    unsigned int _norm_words_reg_37[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_37[_lr] = _smem_ptr[((k0_3 + 48 + lane_pair_3_2 * 2) / 2 + 4) + _lr];
                    }
                    b_3_3[0] = _norm_words_reg_36[0];
                    b_3_3[1] = _norm_words_reg_37[0];
                    unsigned int up_a_1[4];
                    int up_row_1 = lane % 16;
                    int up_unit_1 = lane / 16 ^ up_row_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_1[0]), "=r"(up_a_1[1]), "=r"(up_a_1[2]), "=r"(up_a_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_1 * 128) + (unsigned int)(up_unit_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(up_a_1[0]), "r"(up_a_1[1]), "r"(up_a_1[2]), "r"(up_a_1[3]), "r"(b_0_3[0]), "r"(b_0_3[1]));
                    unsigned int up_a_4_1[4];
                    int up_row_5_1 = lane % 16;
                    int up_unit_6_1 = lane / 16 ^ up_row_5_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_4_1[0]), "=r"(up_a_4_1[1]), "=r"(up_a_4_1[2]), "=r"(up_a_4_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_5_1 * 128) + (unsigned int)(up_unit_6_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(up_a_4_1[0]), "r"(up_a_4_1[1]), "r"(up_a_4_1[2]), "r"(up_a_4_1[3]), "r"(b_0_3[0]), "r"(b_0_3[1]));
                    unsigned int up_a_7_1[4];
                    int up_row_8_1 = lane % 16;
                    int up_unit_9_1 = 2 + lane / 16 ^ up_row_8_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_7_1[0]), "=r"(up_a_7_1[1]), "=r"(up_a_7_1[2]), "=r"(up_a_7_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_8_1 * 128) + (unsigned int)(up_unit_9_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(up_a_7_1[0]), "r"(up_a_7_1[1]), "r"(up_a_7_1[2]), "r"(up_a_7_1[3]), "r"(b_1_3[0]), "r"(b_1_3[1]));
                    unsigned int up_a_10_1[4];
                    int up_row_11_1 = lane % 16;
                    int up_unit_12_1 = 2 + lane / 16 ^ up_row_11_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_10_1[0]), "=r"(up_a_10_1[1]), "=r"(up_a_10_1[2]), "=r"(up_a_10_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_11_1 * 128) + (unsigned int)(up_unit_12_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(up_a_10_1[0]), "r"(up_a_10_1[1]), "r"(up_a_10_1[2]), "r"(up_a_10_1[3]), "r"(b_1_3[0]), "r"(b_1_3[1]));
                    unsigned int up_a_13_1[4];
                    int up_row_14_1 = lane % 16;
                    int up_unit_15_1 = 4 + lane / 16 ^ up_row_14_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_13_1[0]), "=r"(up_a_13_1[1]), "=r"(up_a_13_1[2]), "=r"(up_a_13_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_14_1 * 128) + (unsigned int)(up_unit_15_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(up_a_13_1[0]), "r"(up_a_13_1[1]), "r"(up_a_13_1[2]), "r"(up_a_13_1[3]), "r"(b_2_3[0]), "r"(b_2_3[1]));
                    unsigned int up_a_16_1[4];
                    int up_row_17_1 = lane % 16;
                    int up_unit_18_1 = 4 + lane / 16 ^ up_row_17_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_16_1[0]), "=r"(up_a_16_1[1]), "=r"(up_a_16_1[2]), "=r"(up_a_16_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_17_1 * 128) + (unsigned int)(up_unit_18_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(up_a_16_1[0]), "r"(up_a_16_1[1]), "r"(up_a_16_1[2]), "r"(up_a_16_1[3]), "r"(b_2_3[0]), "r"(b_2_3[1]));
                    unsigned int up_a_19_1[4];
                    int up_row_20_1 = lane % 16;
                    int up_unit_21_1 = 6 + lane / 16 ^ up_row_20_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_19_1[0]), "=r"(up_a_19_1[1]), "=r"(up_a_19_1[2]), "=r"(up_a_19_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + (unsigned int)(warp * 2048) + (unsigned int)(up_row_20_1 * 128) + (unsigned int)(up_unit_21_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[0]), "+f"(accum_3[1]), "+f"(accum_3[2]), "+f"(accum_3[3])
                        : "r"(up_a_19_1[0]), "r"(up_a_19_1[1]), "r"(up_a_19_1[2]), "r"(up_a_19_1[3]), "r"(b_3_3[0]), "r"(b_3_3[1]));
                    unsigned int up_a_22_1[4];
                    int up_row_23_1 = lane % 16;
                    int up_unit_24_1 = 6 + lane / 16 ^ up_row_23_1 % 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(up_a_22_1[0]), "=r"(up_a_22_1[1]), "=r"(up_a_22_1[2]), "=r"(up_a_22_1[3])
                        : "r"(ring_addr + (unsigned int)(slot_0_1 * 8192 * 4) + 16384 + (unsigned int)(warp * 2048) + (unsigned int)(up_row_23_1 * 128) + (unsigned int)(up_unit_24_1 * 16))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum_3[4]), "+f"(accum_3[(4) + 1]), "+f"(accum_3[(4) + 2]), "+f"(accum_3[(4) + 3])
                        : "r"(up_a_22_1[0]), "r"(up_a_22_1[1]), "r"(up_a_22_1[2]), "r"(up_a_22_1[3]), "r"(b_3_3[0]), "r"(b_3_3[1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot_0_1) * 8);
                }
                int group_4 = lane / 4;
                if (lane % 4 == 0) {
                    #pragma unroll
                    for (int m_7 = 0; m_7 < 2; m_7++) {
                        scratch[warp * 49 + m_7 * 16 + group_4] = accum_3[m_7 * 4];
                        scratch[warp * 49 + m_7 * 16 + group_4 + 8] = accum_3[m_7 * 4 + 2];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 16) {
                    float total_0_5 = scratch[tid];
                    #pragma unroll
                    for (int warp_10 = 1; warp_10 < 8; warp_10++) {
                        total_0_5 = total_0_5 + scratch[warp_10 * 49 + tid];
                    }
                    float gate_3 = total_0_5;
                    float total_1_3 = scratch[16 + tid];
                    #pragma unroll
                    for (int warp_11 = 1; warp_11 < 8; warp_11++) {
                        total_1_3 = total_1_3 + scratch[warp_11 * 49 + (16 + tid)];
                    }
                    float up_3 = total_1_3;
                    __nv_bfloat16 _cvt_bf16_6 = __float2bfloat16(gate_3);
                    gate_3 = (float)_cvt_bf16_6;
                    __nv_bfloat16 _cvt_bf16_7 = __float2bfloat16(up_3);
                    up_3 = (float)_cvt_bf16_7;
                    float _exp2_4 = approx_exp2((-gate_3) * 1.4426950408889634f);
                    float _rcp_4 = __frcp_rn(1.0f + _exp2_4);
                    float silu_3 = gate_3 * _rcp_4;
                    Activation[plane * 512 + 256 + row16 * 16 + tid] = silu_3 * up_3;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("fence.release.gpu;" ::: "memory");
                        unsigned int _atomic_old_5 = atomicAdd(Flags + (144 + bid), 1);
                    }
                }
                if (warp == 0) {
                    if (elect_sync()) {
                        mbarrier_arrive(up_published_addr);
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 4)) : "memory");
                float total_5[12];
                #pragma unroll
                for (int m_8 = 0; m_8 < 3; m_8++) {
                    #pragma unroll
                    for (int item_15 = 0; item_15 < 4; item_15++) {
                        total_5[m_8 * 4 + item_15] = 0.0f;
                    }
                }
                mbarrier_wait(act_full_addr, 0);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 5)) : "memory");
                mbarrier_wait(dn_full_addr + 48, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float part[12];
                unsigned int b[2];
                int k_tile = warp * 2;
                int lane_pair_6 = lane % 4;
                unsigned int _act_words_reg_0[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_0[_lr] = _smem_ptr[((k_tile * 16 + lane_pair_6 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_1[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_1[_lr] = _smem_ptr[((k_tile * 16 + lane_pair_6 * 2) / 2 + 4) + _lr];
                }
                b[0] = _act_words_reg_0[0];
                b[1] = _act_words_reg_1[0];
                unsigned int _ring_u32_reg_19[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_19[_lr] = _smem_ptr[(36864 + k_tile * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[0]), "=f"(part[1]), "=f"(part[2]), "=f"(part[3])
                    : "r"(_ring_u32_reg_19[0]), "r"(_ring_u32_reg_19[1]), "r"(_ring_u32_reg_19[2]), "r"(_ring_u32_reg_19[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _ring_u32_reg_20[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_20[_lr] = _smem_ptr[(36864 + (16 + k_tile) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[4]), "=f"(part[(4) + 1]), "=f"(part[(4) + 2]), "=f"(part[(4) + 3])
                    : "r"(_ring_u32_reg_20[0]), "r"(_ring_u32_reg_20[1]), "r"(_ring_u32_reg_20[2]), "r"(_ring_u32_reg_20[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _ring_u32_reg_21[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_21[_lr] = _smem_ptr[(36864 + (32 + k_tile) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[8]), "=f"(part[(8) + 1]), "=f"(part[(8) + 2]), "=f"(part[(8) + 3])
                    : "r"(_ring_u32_reg_21[0]), "r"(_ring_u32_reg_21[1]), "r"(_ring_u32_reg_21[2]), "r"(_ring_u32_reg_21[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_6 = warp * 2 + 1;
                int lane_pair_7 = lane % 4;
                unsigned int _act_words_reg_2[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_2[_lr] = _smem_ptr[((k_tile_6 * 16 + lane_pair_7 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_3[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_3[_lr] = _smem_ptr[((k_tile_6 * 16 + lane_pair_7 * 2) / 2 + 4) + _lr];
                }
                b[0] = _act_words_reg_2[0];
                b[1] = _act_words_reg_3[0];
                unsigned int _ring_u32_reg_22[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_22[_lr] = _smem_ptr[(36864 + k_tile_6 * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part[0]), "+f"(part[1]), "+f"(part[2]), "+f"(part[3])
                    : "r"(_ring_u32_reg_22[0]), "r"(_ring_u32_reg_22[1]), "r"(_ring_u32_reg_22[2]), "r"(_ring_u32_reg_22[3]), "r"(b[0]), "r"(b[1]));
                unsigned int _ring_u32_reg_23[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_23[_lr] = _smem_ptr[(36864 + (16 + k_tile_6) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part[4]), "+f"(part[(4) + 1]), "+f"(part[(4) + 2]), "+f"(part[(4) + 3])
                    : "r"(_ring_u32_reg_23[0]), "r"(_ring_u32_reg_23[1]), "r"(_ring_u32_reg_23[2]), "r"(_ring_u32_reg_23[3]), "r"(b[0]), "r"(b[1]));
                unsigned int _ring_u32_reg_24[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_24[_lr] = _smem_ptr[(36864 + (32 + k_tile_6) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part[8]), "+f"(part[(8) + 1]), "+f"(part[(8) + 2]), "+f"(part[(8) + 3])
                    : "r"(_ring_u32_reg_24[0]), "r"(_ring_u32_reg_24[1]), "r"(_ring_u32_reg_24[2]), "r"(_ring_u32_reg_24[3]), "r"(b[0]), "r"(b[1]));
                #pragma unroll
                for (int m_9 = 0; m_9 < 3; m_9++) {
                    #pragma unroll
                    for (int item_16 = 0; item_16 < 4; item_16++) {
                        float _fma_6 = __fmaf_rn(part[m_9 * 4 + item_16], 1.0f, total_5[m_9 * 4 + item_16]);
                        total_5[m_9 * 4 + item_16] = _fma_6;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 48);
                mbarrier_wait(dn_full_addr + 56, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float part_8[12];
                unsigned int b_9[2];
                int k_tile_10 = warp * 2;
                int lane_pair_11 = lane % 4;
                unsigned int _act_words_reg_4[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_4[_lr] = _smem_ptr[(128 + (k_tile_10 * 16 + lane_pair_11 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_5[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_5[_lr] = _smem_ptr[(128 + (k_tile_10 * 16 + lane_pair_11 * 2) / 2 + 4) + _lr];
                }
                b_9[0] = _act_words_reg_4[0];
                b_9[1] = _act_words_reg_5[0];
                unsigned int _ring_u32_reg_25[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_25[_lr] = _smem_ptr[(43008 + k_tile_10 * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_8[0]), "=f"(part_8[1]), "=f"(part_8[2]), "=f"(part_8[3])
                    : "r"(_ring_u32_reg_25[0]), "r"(_ring_u32_reg_25[1]), "r"(_ring_u32_reg_25[2]), "r"(_ring_u32_reg_25[3]), "r"(b_9[0]), "r"(b_9[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _ring_u32_reg_26[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_26[_lr] = _smem_ptr[(43008 + (16 + k_tile_10) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_8[4]), "=f"(part_8[(4) + 1]), "=f"(part_8[(4) + 2]), "=f"(part_8[(4) + 3])
                    : "r"(_ring_u32_reg_26[0]), "r"(_ring_u32_reg_26[1]), "r"(_ring_u32_reg_26[2]), "r"(_ring_u32_reg_26[3]), "r"(b_9[0]), "r"(b_9[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _ring_u32_reg_27[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_27[_lr] = _smem_ptr[(43008 + (32 + k_tile_10) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_8[8]), "=f"(part_8[(8) + 1]), "=f"(part_8[(8) + 2]), "=f"(part_8[(8) + 3])
                    : "r"(_ring_u32_reg_27[0]), "r"(_ring_u32_reg_27[1]), "r"(_ring_u32_reg_27[2]), "r"(_ring_u32_reg_27[3]), "r"(b_9[0]), "r"(b_9[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_12 = warp * 2 + 1;
                int lane_pair_13 = lane % 4;
                unsigned int _act_words_reg_6[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_6[_lr] = _smem_ptr[(128 + (k_tile_12 * 16 + lane_pair_13 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_7[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_7[_lr] = _smem_ptr[(128 + (k_tile_12 * 16 + lane_pair_13 * 2) / 2 + 4) + _lr];
                }
                b_9[0] = _act_words_reg_6[0];
                b_9[1] = _act_words_reg_7[0];
                unsigned int _ring_u32_reg_28[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_28[_lr] = _smem_ptr[(43008 + k_tile_12 * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_8[0]), "+f"(part_8[1]), "+f"(part_8[2]), "+f"(part_8[3])
                    : "r"(_ring_u32_reg_28[0]), "r"(_ring_u32_reg_28[1]), "r"(_ring_u32_reg_28[2]), "r"(_ring_u32_reg_28[3]), "r"(b_9[0]), "r"(b_9[1]));
                unsigned int _ring_u32_reg_29[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_29[_lr] = _smem_ptr[(43008 + (16 + k_tile_12) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_8[4]), "+f"(part_8[(4) + 1]), "+f"(part_8[(4) + 2]), "+f"(part_8[(4) + 3])
                    : "r"(_ring_u32_reg_29[0]), "r"(_ring_u32_reg_29[1]), "r"(_ring_u32_reg_29[2]), "r"(_ring_u32_reg_29[3]), "r"(b_9[0]), "r"(b_9[1]));
                unsigned int _ring_u32_reg_30[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_30[_lr] = _smem_ptr[(43008 + (32 + k_tile_12) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_8[8]), "+f"(part_8[(8) + 1]), "+f"(part_8[(8) + 2]), "+f"(part_8[(8) + 3])
                    : "r"(_ring_u32_reg_30[0]), "r"(_ring_u32_reg_30[1]), "r"(_ring_u32_reg_30[2]), "r"(_ring_u32_reg_30[3]), "r"(b_9[0]), "r"(b_9[1]));
                #pragma unroll
                for (int m_10 = 0; m_10 < 3; m_10++) {
                    #pragma unroll
                    for (int item_17 = 0; item_17 < 4; item_17++) {
                        float _fma_7 = __fmaf_rn(part_8[m_10 * 4 + item_17], 1.0f, total_5[m_10 * 4 + item_17]);
                        total_5[m_10 * 4 + item_17] = _fma_7;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 56);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 6)) : "memory");
                mbarrier_wait(act_full_addr + 8, 0);
                mbarrier_wait(dn_full_addr, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route = route_weights[0];
                float part_14[12];
                unsigned int b_15[2];
                int k_tile_16 = warp * 2;
                int lane_pair_17 = lane % 4;
                unsigned int _act_words_reg_8[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_8[_lr] = _smem_ptr[(256 + (k_tile_16 * 16 + lane_pair_17 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_9[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_9[_lr] = _smem_ptr[(256 + (k_tile_16 * 16 + lane_pair_17 * 2) / 2 + 4) + _lr];
                }
                b_15[0] = _act_words_reg_8[0];
                b_15[1] = _act_words_reg_9[0];
                unsigned int dn_a[4];
                int dn_row = lane % 16;
                int dn_unit = 2 * (k_tile_16 % 4) + lane / 16 ^ dn_row % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a[0]), "=r"(dn_a[1]), "=r"(dn_a[2]), "=r"(dn_a[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_16 / 4 * 6144) + (unsigned int)(dn_row * 128) + (unsigned int)(dn_unit * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_14[0]), "=f"(part_14[1]), "=f"(part_14[2]), "=f"(part_14[3])
                    : "r"(dn_a[0]), "r"(dn_a[1]), "r"(dn_a[2]), "r"(dn_a[3]), "r"(b_15[0]), "r"(b_15[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_18[4];
                int dn_row_19 = lane % 16;
                int dn_unit_20 = 2 * (k_tile_16 % 4) + lane / 16 ^ dn_row_19 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_18[0]), "=r"(dn_a_18[1]), "=r"(dn_a_18[2]), "=r"(dn_a_18[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_16 / 4 * 6144) + (unsigned int)((16 + dn_row_19) * 128) + (unsigned int)(dn_unit_20 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_14[4]), "=f"(part_14[(4) + 1]), "=f"(part_14[(4) + 2]), "=f"(part_14[(4) + 3])
                    : "r"(dn_a_18[0]), "r"(dn_a_18[1]), "r"(dn_a_18[2]), "r"(dn_a_18[3]), "r"(b_15[0]), "r"(b_15[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_21[4];
                int dn_row_22 = lane % 16;
                int dn_unit_23 = 2 * (k_tile_16 % 4) + lane / 16 ^ dn_row_22 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_21[0]), "=r"(dn_a_21[1]), "=r"(dn_a_21[2]), "=r"(dn_a_21[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_16 / 4 * 6144) + (unsigned int)((32 + dn_row_22) * 128) + (unsigned int)(dn_unit_23 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_14[8]), "=f"(part_14[(8) + 1]), "=f"(part_14[(8) + 2]), "=f"(part_14[(8) + 3])
                    : "r"(dn_a_21[0]), "r"(dn_a_21[1]), "r"(dn_a_21[2]), "r"(dn_a_21[3]), "r"(b_15[0]), "r"(b_15[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_24 = warp * 2 + 1;
                int lane_pair_25 = lane % 4;
                unsigned int _act_words_reg_10[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_10[_lr] = _smem_ptr[(256 + (k_tile_24 * 16 + lane_pair_25 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_11[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_11[_lr] = _smem_ptr[(256 + (k_tile_24 * 16 + lane_pair_25 * 2) / 2 + 4) + _lr];
                }
                b_15[0] = _act_words_reg_10[0];
                b_15[1] = _act_words_reg_11[0];
                unsigned int dn_a_26[4];
                int dn_row_27 = lane % 16;
                int dn_unit_28 = 2 * (k_tile_24 % 4) + lane / 16 ^ dn_row_27 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_26[0]), "=r"(dn_a_26[1]), "=r"(dn_a_26[2]), "=r"(dn_a_26[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_24 / 4 * 6144) + (unsigned int)(dn_row_27 * 128) + (unsigned int)(dn_unit_28 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_14[0]), "+f"(part_14[1]), "+f"(part_14[2]), "+f"(part_14[3])
                    : "r"(dn_a_26[0]), "r"(dn_a_26[1]), "r"(dn_a_26[2]), "r"(dn_a_26[3]), "r"(b_15[0]), "r"(b_15[1]));
                unsigned int dn_a_29[4];
                int dn_row_30 = lane % 16;
                int dn_unit_31 = 2 * (k_tile_24 % 4) + lane / 16 ^ dn_row_30 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_29[0]), "=r"(dn_a_29[1]), "=r"(dn_a_29[2]), "=r"(dn_a_29[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_24 / 4 * 6144) + (unsigned int)((16 + dn_row_30) * 128) + (unsigned int)(dn_unit_31 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_14[4]), "+f"(part_14[(4) + 1]), "+f"(part_14[(4) + 2]), "+f"(part_14[(4) + 3])
                    : "r"(dn_a_29[0]), "r"(dn_a_29[1]), "r"(dn_a_29[2]), "r"(dn_a_29[3]), "r"(b_15[0]), "r"(b_15[1]));
                unsigned int dn_a_32[4];
                int dn_row_33 = lane % 16;
                int dn_unit_34 = 2 * (k_tile_24 % 4) + lane / 16 ^ dn_row_33 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_32[0]), "=r"(dn_a_32[1]), "=r"(dn_a_32[2]), "=r"(dn_a_32[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_24 / 4 * 6144) + (unsigned int)((32 + dn_row_33) * 128) + (unsigned int)(dn_unit_34 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_14[8]), "+f"(part_14[(8) + 1]), "+f"(part_14[(8) + 2]), "+f"(part_14[(8) + 3])
                    : "r"(dn_a_32[0]), "r"(dn_a_32[1]), "r"(dn_a_32[2]), "r"(dn_a_32[3]), "r"(b_15[0]), "r"(b_15[1]));
                #pragma unroll
                for (int m_11 = 0; m_11 < 3; m_11++) {
                    #pragma unroll
                    for (int item_18 = 0; item_18 < 4; item_18++) {
                        float _fma_8 = __fmaf_rn(part_14[m_11 * 4 + item_18], route, total_5[m_11 * 4 + item_18]);
                        total_5[m_11 * 4 + item_18] = _fma_8;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7)) : "memory");
                mbarrier_wait(act_full_addr + 8, 0);
                mbarrier_wait(dn_full_addr + 8, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_35 = route_weights[0];
                float part_36[12];
                unsigned int b_37[2];
                int k_tile_38 = warp * 2;
                int lane_pair_39 = lane % 4;
                unsigned int _act_words_reg_12[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_12[_lr] = _smem_ptr[(384 + (k_tile_38 * 16 + lane_pair_39 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_13[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_13[_lr] = _smem_ptr[(384 + (k_tile_38 * 16 + lane_pair_39 * 2) / 2 + 4) + _lr];
                }
                b_37[0] = _act_words_reg_12[0];
                b_37[1] = _act_words_reg_13[0];
                unsigned int dn_a_40[4];
                int dn_row_41 = lane % 16;
                int dn_unit_42 = 2 * (k_tile_38 % 4) + lane / 16 ^ dn_row_41 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_40[0]), "=r"(dn_a_40[1]), "=r"(dn_a_40[2]), "=r"(dn_a_40[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_38 / 4 * 6144) + (unsigned int)(dn_row_41 * 128) + (unsigned int)(dn_unit_42 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_36[0]), "=f"(part_36[1]), "=f"(part_36[2]), "=f"(part_36[3])
                    : "r"(dn_a_40[0]), "r"(dn_a_40[1]), "r"(dn_a_40[2]), "r"(dn_a_40[3]), "r"(b_37[0]), "r"(b_37[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_43[4];
                int dn_row_44 = lane % 16;
                int dn_unit_45 = 2 * (k_tile_38 % 4) + lane / 16 ^ dn_row_44 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_43[0]), "=r"(dn_a_43[1]), "=r"(dn_a_43[2]), "=r"(dn_a_43[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_38 / 4 * 6144) + (unsigned int)((16 + dn_row_44) * 128) + (unsigned int)(dn_unit_45 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_36[4]), "=f"(part_36[(4) + 1]), "=f"(part_36[(4) + 2]), "=f"(part_36[(4) + 3])
                    : "r"(dn_a_43[0]), "r"(dn_a_43[1]), "r"(dn_a_43[2]), "r"(dn_a_43[3]), "r"(b_37[0]), "r"(b_37[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_46[4];
                int dn_row_47 = lane % 16;
                int dn_unit_48 = 2 * (k_tile_38 % 4) + lane / 16 ^ dn_row_47 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_46[0]), "=r"(dn_a_46[1]), "=r"(dn_a_46[2]), "=r"(dn_a_46[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_38 / 4 * 6144) + (unsigned int)((32 + dn_row_47) * 128) + (unsigned int)(dn_unit_48 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_36[8]), "=f"(part_36[(8) + 1]), "=f"(part_36[(8) + 2]), "=f"(part_36[(8) + 3])
                    : "r"(dn_a_46[0]), "r"(dn_a_46[1]), "r"(dn_a_46[2]), "r"(dn_a_46[3]), "r"(b_37[0]), "r"(b_37[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_49 = warp * 2 + 1;
                int lane_pair_50 = lane % 4;
                unsigned int _act_words_reg_14[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_14[_lr] = _smem_ptr[(384 + (k_tile_49 * 16 + lane_pair_50 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_15[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_15[_lr] = _smem_ptr[(384 + (k_tile_49 * 16 + lane_pair_50 * 2) / 2 + 4) + _lr];
                }
                b_37[0] = _act_words_reg_14[0];
                b_37[1] = _act_words_reg_15[0];
                unsigned int dn_a_51[4];
                int dn_row_52 = lane % 16;
                int dn_unit_53 = 2 * (k_tile_49 % 4) + lane / 16 ^ dn_row_52 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_51[0]), "=r"(dn_a_51[1]), "=r"(dn_a_51[2]), "=r"(dn_a_51[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_49 / 4 * 6144) + (unsigned int)(dn_row_52 * 128) + (unsigned int)(dn_unit_53 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_36[0]), "+f"(part_36[1]), "+f"(part_36[2]), "+f"(part_36[3])
                    : "r"(dn_a_51[0]), "r"(dn_a_51[1]), "r"(dn_a_51[2]), "r"(dn_a_51[3]), "r"(b_37[0]), "r"(b_37[1]));
                unsigned int dn_a_54[4];
                int dn_row_55 = lane % 16;
                int dn_unit_56 = 2 * (k_tile_49 % 4) + lane / 16 ^ dn_row_55 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_54[0]), "=r"(dn_a_54[1]), "=r"(dn_a_54[2]), "=r"(dn_a_54[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_49 / 4 * 6144) + (unsigned int)((16 + dn_row_55) * 128) + (unsigned int)(dn_unit_56 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_36[4]), "+f"(part_36[(4) + 1]), "+f"(part_36[(4) + 2]), "+f"(part_36[(4) + 3])
                    : "r"(dn_a_54[0]), "r"(dn_a_54[1]), "r"(dn_a_54[2]), "r"(dn_a_54[3]), "r"(b_37[0]), "r"(b_37[1]));
                unsigned int dn_a_57[4];
                int dn_row_58 = lane % 16;
                int dn_unit_59 = 2 * (k_tile_49 % 4) + lane / 16 ^ dn_row_58 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_57[0]), "=r"(dn_a_57[1]), "=r"(dn_a_57[2]), "=r"(dn_a_57[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_49 / 4 * 6144) + (unsigned int)((32 + dn_row_58) * 128) + (unsigned int)(dn_unit_59 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_36[8]), "+f"(part_36[(8) + 1]), "+f"(part_36[(8) + 2]), "+f"(part_36[(8) + 3])
                    : "r"(dn_a_57[0]), "r"(dn_a_57[1]), "r"(dn_a_57[2]), "r"(dn_a_57[3]), "r"(b_37[0]), "r"(b_37[1]));
                #pragma unroll
                for (int m_12 = 0; m_12 < 3; m_12++) {
                    #pragma unroll
                    for (int item_19 = 0; item_19 < 4; item_19++) {
                        float _fma_9 = __fmaf_rn(part_36[m_12 * 4 + item_19], route_35, total_5[m_12 * 4 + item_19]);
                        total_5[m_12 * 4 + item_19] = _fma_9;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 8);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 1)) : "memory");
                mbarrier_wait(act_full_addr + 8, 0);
                mbarrier_wait(dn_full_addr + 16, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_60 = route_weights[1];
                float part_61[12];
                unsigned int b_62[2];
                int k_tile_63 = warp * 2;
                int lane_pair_64 = lane % 4;
                unsigned int _act_words_reg_16[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_16[_lr] = _smem_ptr[(512 + (k_tile_63 * 16 + lane_pair_64 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_17[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_17[_lr] = _smem_ptr[(512 + (k_tile_63 * 16 + lane_pair_64 * 2) / 2 + 4) + _lr];
                }
                b_62[0] = _act_words_reg_16[0];
                b_62[1] = _act_words_reg_17[0];
                unsigned int dn_a_65[4];
                int dn_row_66 = lane % 16;
                int dn_unit_67 = 2 * (k_tile_63 % 4) + lane / 16 ^ dn_row_66 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_65[0]), "=r"(dn_a_65[1]), "=r"(dn_a_65[2]), "=r"(dn_a_65[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_63 / 4 * 6144) + (unsigned int)(dn_row_66 * 128) + (unsigned int)(dn_unit_67 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_61[0]), "=f"(part_61[1]), "=f"(part_61[2]), "=f"(part_61[3])
                    : "r"(dn_a_65[0]), "r"(dn_a_65[1]), "r"(dn_a_65[2]), "r"(dn_a_65[3]), "r"(b_62[0]), "r"(b_62[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_68[4];
                int dn_row_69 = lane % 16;
                int dn_unit_70 = 2 * (k_tile_63 % 4) + lane / 16 ^ dn_row_69 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_68[0]), "=r"(dn_a_68[1]), "=r"(dn_a_68[2]), "=r"(dn_a_68[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_63 / 4 * 6144) + (unsigned int)((16 + dn_row_69) * 128) + (unsigned int)(dn_unit_70 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_61[4]), "=f"(part_61[(4) + 1]), "=f"(part_61[(4) + 2]), "=f"(part_61[(4) + 3])
                    : "r"(dn_a_68[0]), "r"(dn_a_68[1]), "r"(dn_a_68[2]), "r"(dn_a_68[3]), "r"(b_62[0]), "r"(b_62[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_71[4];
                int dn_row_72 = lane % 16;
                int dn_unit_73 = 2 * (k_tile_63 % 4) + lane / 16 ^ dn_row_72 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_71[0]), "=r"(dn_a_71[1]), "=r"(dn_a_71[2]), "=r"(dn_a_71[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_63 / 4 * 6144) + (unsigned int)((32 + dn_row_72) * 128) + (unsigned int)(dn_unit_73 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_61[8]), "=f"(part_61[(8) + 1]), "=f"(part_61[(8) + 2]), "=f"(part_61[(8) + 3])
                    : "r"(dn_a_71[0]), "r"(dn_a_71[1]), "r"(dn_a_71[2]), "r"(dn_a_71[3]), "r"(b_62[0]), "r"(b_62[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_74 = warp * 2 + 1;
                int lane_pair_75 = lane % 4;
                unsigned int _act_words_reg_18[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_18[_lr] = _smem_ptr[(512 + (k_tile_74 * 16 + lane_pair_75 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_19[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_19[_lr] = _smem_ptr[(512 + (k_tile_74 * 16 + lane_pair_75 * 2) / 2 + 4) + _lr];
                }
                b_62[0] = _act_words_reg_18[0];
                b_62[1] = _act_words_reg_19[0];
                unsigned int dn_a_76[4];
                int dn_row_77 = lane % 16;
                int dn_unit_78 = 2 * (k_tile_74 % 4) + lane / 16 ^ dn_row_77 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_76[0]), "=r"(dn_a_76[1]), "=r"(dn_a_76[2]), "=r"(dn_a_76[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_74 / 4 * 6144) + (unsigned int)(dn_row_77 * 128) + (unsigned int)(dn_unit_78 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_61[0]), "+f"(part_61[1]), "+f"(part_61[2]), "+f"(part_61[3])
                    : "r"(dn_a_76[0]), "r"(dn_a_76[1]), "r"(dn_a_76[2]), "r"(dn_a_76[3]), "r"(b_62[0]), "r"(b_62[1]));
                unsigned int dn_a_79[4];
                int dn_row_80 = lane % 16;
                int dn_unit_81 = 2 * (k_tile_74 % 4) + lane / 16 ^ dn_row_80 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_79[0]), "=r"(dn_a_79[1]), "=r"(dn_a_79[2]), "=r"(dn_a_79[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_74 / 4 * 6144) + (unsigned int)((16 + dn_row_80) * 128) + (unsigned int)(dn_unit_81 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_61[4]), "+f"(part_61[(4) + 1]), "+f"(part_61[(4) + 2]), "+f"(part_61[(4) + 3])
                    : "r"(dn_a_79[0]), "r"(dn_a_79[1]), "r"(dn_a_79[2]), "r"(dn_a_79[3]), "r"(b_62[0]), "r"(b_62[1]));
                unsigned int dn_a_82[4];
                int dn_row_83 = lane % 16;
                int dn_unit_84 = 2 * (k_tile_74 % 4) + lane / 16 ^ dn_row_83 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_82[0]), "=r"(dn_a_82[1]), "=r"(dn_a_82[2]), "=r"(dn_a_82[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_74 / 4 * 6144) + (unsigned int)((32 + dn_row_83) * 128) + (unsigned int)(dn_unit_84 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_61[8]), "+f"(part_61[(8) + 1]), "+f"(part_61[(8) + 2]), "+f"(part_61[(8) + 3])
                    : "r"(dn_a_82[0]), "r"(dn_a_82[1]), "r"(dn_a_82[2]), "r"(dn_a_82[3]), "r"(b_62[0]), "r"(b_62[1]));
                #pragma unroll
                for (int m_13 = 0; m_13 < 3; m_13++) {
                    #pragma unroll
                    for (int item_20 = 0; item_20 < 4; item_20++) {
                        float _fma_10 = __fmaf_rn(part_61[m_13 * 4 + item_20], route_60, total_5[m_13 * 4 + item_20]);
                        total_5[m_13 * 4 + item_20] = _fma_10;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 16);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 2)) : "memory");
                mbarrier_wait(act_full_addr + 8, 0);
                mbarrier_wait(dn_full_addr + 24, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_85 = route_weights[1];
                float part_86[12];
                unsigned int b_87[2];
                int k_tile_88 = warp * 2;
                int lane_pair_89 = lane % 4;
                unsigned int _act_words_reg_20[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_20[_lr] = _smem_ptr[(640 + (k_tile_88 * 16 + lane_pair_89 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_21[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_21[_lr] = _smem_ptr[(640 + (k_tile_88 * 16 + lane_pair_89 * 2) / 2 + 4) + _lr];
                }
                b_87[0] = _act_words_reg_20[0];
                b_87[1] = _act_words_reg_21[0];
                unsigned int dn_a_90[4];
                int dn_row_91 = lane % 16;
                int dn_unit_92 = 2 * (k_tile_88 % 4) + lane / 16 ^ dn_row_91 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_90[0]), "=r"(dn_a_90[1]), "=r"(dn_a_90[2]), "=r"(dn_a_90[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_88 / 4 * 6144) + (unsigned int)(dn_row_91 * 128) + (unsigned int)(dn_unit_92 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_86[0]), "=f"(part_86[1]), "=f"(part_86[2]), "=f"(part_86[3])
                    : "r"(dn_a_90[0]), "r"(dn_a_90[1]), "r"(dn_a_90[2]), "r"(dn_a_90[3]), "r"(b_87[0]), "r"(b_87[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_93[4];
                int dn_row_94 = lane % 16;
                int dn_unit_95 = 2 * (k_tile_88 % 4) + lane / 16 ^ dn_row_94 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_93[0]), "=r"(dn_a_93[1]), "=r"(dn_a_93[2]), "=r"(dn_a_93[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_88 / 4 * 6144) + (unsigned int)((16 + dn_row_94) * 128) + (unsigned int)(dn_unit_95 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_86[4]), "=f"(part_86[(4) + 1]), "=f"(part_86[(4) + 2]), "=f"(part_86[(4) + 3])
                    : "r"(dn_a_93[0]), "r"(dn_a_93[1]), "r"(dn_a_93[2]), "r"(dn_a_93[3]), "r"(b_87[0]), "r"(b_87[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_96[4];
                int dn_row_97 = lane % 16;
                int dn_unit_98 = 2 * (k_tile_88 % 4) + lane / 16 ^ dn_row_97 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_96[0]), "=r"(dn_a_96[1]), "=r"(dn_a_96[2]), "=r"(dn_a_96[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_88 / 4 * 6144) + (unsigned int)((32 + dn_row_97) * 128) + (unsigned int)(dn_unit_98 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_86[8]), "=f"(part_86[(8) + 1]), "=f"(part_86[(8) + 2]), "=f"(part_86[(8) + 3])
                    : "r"(dn_a_96[0]), "r"(dn_a_96[1]), "r"(dn_a_96[2]), "r"(dn_a_96[3]), "r"(b_87[0]), "r"(b_87[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_99 = warp * 2 + 1;
                int lane_pair_100 = lane % 4;
                unsigned int _act_words_reg_22[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_22[_lr] = _smem_ptr[(640 + (k_tile_99 * 16 + lane_pair_100 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_23[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_23[_lr] = _smem_ptr[(640 + (k_tile_99 * 16 + lane_pair_100 * 2) / 2 + 4) + _lr];
                }
                b_87[0] = _act_words_reg_22[0];
                b_87[1] = _act_words_reg_23[0];
                unsigned int dn_a_101[4];
                int dn_row_102 = lane % 16;
                int dn_unit_103 = 2 * (k_tile_99 % 4) + lane / 16 ^ dn_row_102 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_101[0]), "=r"(dn_a_101[1]), "=r"(dn_a_101[2]), "=r"(dn_a_101[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_99 / 4 * 6144) + (unsigned int)(dn_row_102 * 128) + (unsigned int)(dn_unit_103 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_86[0]), "+f"(part_86[1]), "+f"(part_86[2]), "+f"(part_86[3])
                    : "r"(dn_a_101[0]), "r"(dn_a_101[1]), "r"(dn_a_101[2]), "r"(dn_a_101[3]), "r"(b_87[0]), "r"(b_87[1]));
                unsigned int dn_a_104[4];
                int dn_row_105 = lane % 16;
                int dn_unit_106 = 2 * (k_tile_99 % 4) + lane / 16 ^ dn_row_105 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_104[0]), "=r"(dn_a_104[1]), "=r"(dn_a_104[2]), "=r"(dn_a_104[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_99 / 4 * 6144) + (unsigned int)((16 + dn_row_105) * 128) + (unsigned int)(dn_unit_106 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_86[4]), "+f"(part_86[(4) + 1]), "+f"(part_86[(4) + 2]), "+f"(part_86[(4) + 3])
                    : "r"(dn_a_104[0]), "r"(dn_a_104[1]), "r"(dn_a_104[2]), "r"(dn_a_104[3]), "r"(b_87[0]), "r"(b_87[1]));
                unsigned int dn_a_107[4];
                int dn_row_108 = lane % 16;
                int dn_unit_109 = 2 * (k_tile_99 % 4) + lane / 16 ^ dn_row_108 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_107[0]), "=r"(dn_a_107[1]), "=r"(dn_a_107[2]), "=r"(dn_a_107[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_99 / 4 * 6144) + (unsigned int)((32 + dn_row_108) * 128) + (unsigned int)(dn_unit_109 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_86[8]), "+f"(part_86[(8) + 1]), "+f"(part_86[(8) + 2]), "+f"(part_86[(8) + 3])
                    : "r"(dn_a_107[0]), "r"(dn_a_107[1]), "r"(dn_a_107[2]), "r"(dn_a_107[3]), "r"(b_87[0]), "r"(b_87[1]));
                #pragma unroll
                for (int m_14 = 0; m_14 < 3; m_14++) {
                    #pragma unroll
                    for (int item_21 = 0; item_21 < 4; item_21++) {
                        float _fma_11 = __fmaf_rn(part_86[m_14 * 4 + item_21], route_85, total_5[m_14 * 4 + item_21]);
                        total_5[m_14 * 4 + item_21] = _fma_11;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 24);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 3)) : "memory");
                mbarrier_wait(act_full_addr + 16, 0);
                mbarrier_wait(dn_full_addr + 32, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_110 = route_weights[2];
                float part_111[12];
                unsigned int b_112[2];
                int k_tile_113 = warp * 2;
                int lane_pair_114 = lane % 4;
                unsigned int _act_words_reg_24[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_24[_lr] = _smem_ptr[(768 + (k_tile_113 * 16 + lane_pair_114 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_25[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_25[_lr] = _smem_ptr[(768 + (k_tile_113 * 16 + lane_pair_114 * 2) / 2 + 4) + _lr];
                }
                b_112[0] = _act_words_reg_24[0];
                b_112[1] = _act_words_reg_25[0];
                unsigned int dn_a_115[4];
                int dn_row_116 = lane % 16;
                int dn_unit_117 = 2 * (k_tile_113 % 4) + lane / 16 ^ dn_row_116 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_115[0]), "=r"(dn_a_115[1]), "=r"(dn_a_115[2]), "=r"(dn_a_115[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_113 / 4 * 6144) + (unsigned int)(dn_row_116 * 128) + (unsigned int)(dn_unit_117 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_111[0]), "=f"(part_111[1]), "=f"(part_111[2]), "=f"(part_111[3])
                    : "r"(dn_a_115[0]), "r"(dn_a_115[1]), "r"(dn_a_115[2]), "r"(dn_a_115[3]), "r"(b_112[0]), "r"(b_112[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_118[4];
                int dn_row_119 = lane % 16;
                int dn_unit_120 = 2 * (k_tile_113 % 4) + lane / 16 ^ dn_row_119 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_118[0]), "=r"(dn_a_118[1]), "=r"(dn_a_118[2]), "=r"(dn_a_118[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_113 / 4 * 6144) + (unsigned int)((16 + dn_row_119) * 128) + (unsigned int)(dn_unit_120 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_111[4]), "=f"(part_111[(4) + 1]), "=f"(part_111[(4) + 2]), "=f"(part_111[(4) + 3])
                    : "r"(dn_a_118[0]), "r"(dn_a_118[1]), "r"(dn_a_118[2]), "r"(dn_a_118[3]), "r"(b_112[0]), "r"(b_112[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_121[4];
                int dn_row_122 = lane % 16;
                int dn_unit_123 = 2 * (k_tile_113 % 4) + lane / 16 ^ dn_row_122 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_121[0]), "=r"(dn_a_121[1]), "=r"(dn_a_121[2]), "=r"(dn_a_121[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_113 / 4 * 6144) + (unsigned int)((32 + dn_row_122) * 128) + (unsigned int)(dn_unit_123 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_111[8]), "=f"(part_111[(8) + 1]), "=f"(part_111[(8) + 2]), "=f"(part_111[(8) + 3])
                    : "r"(dn_a_121[0]), "r"(dn_a_121[1]), "r"(dn_a_121[2]), "r"(dn_a_121[3]), "r"(b_112[0]), "r"(b_112[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_124 = warp * 2 + 1;
                int lane_pair_125 = lane % 4;
                unsigned int _act_words_reg_26[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_26[_lr] = _smem_ptr[(768 + (k_tile_124 * 16 + lane_pair_125 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_27[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_27[_lr] = _smem_ptr[(768 + (k_tile_124 * 16 + lane_pair_125 * 2) / 2 + 4) + _lr];
                }
                b_112[0] = _act_words_reg_26[0];
                b_112[1] = _act_words_reg_27[0];
                unsigned int dn_a_126[4];
                int dn_row_127 = lane % 16;
                int dn_unit_128 = 2 * (k_tile_124 % 4) + lane / 16 ^ dn_row_127 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_126[0]), "=r"(dn_a_126[1]), "=r"(dn_a_126[2]), "=r"(dn_a_126[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_124 / 4 * 6144) + (unsigned int)(dn_row_127 * 128) + (unsigned int)(dn_unit_128 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_111[0]), "+f"(part_111[1]), "+f"(part_111[2]), "+f"(part_111[3])
                    : "r"(dn_a_126[0]), "r"(dn_a_126[1]), "r"(dn_a_126[2]), "r"(dn_a_126[3]), "r"(b_112[0]), "r"(b_112[1]));
                unsigned int dn_a_129[4];
                int dn_row_130 = lane % 16;
                int dn_unit_131 = 2 * (k_tile_124 % 4) + lane / 16 ^ dn_row_130 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_129[0]), "=r"(dn_a_129[1]), "=r"(dn_a_129[2]), "=r"(dn_a_129[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_124 / 4 * 6144) + (unsigned int)((16 + dn_row_130) * 128) + (unsigned int)(dn_unit_131 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_111[4]), "+f"(part_111[(4) + 1]), "+f"(part_111[(4) + 2]), "+f"(part_111[(4) + 3])
                    : "r"(dn_a_129[0]), "r"(dn_a_129[1]), "r"(dn_a_129[2]), "r"(dn_a_129[3]), "r"(b_112[0]), "r"(b_112[1]));
                unsigned int dn_a_132[4];
                int dn_row_133 = lane % 16;
                int dn_unit_134 = 2 * (k_tile_124 % 4) + lane / 16 ^ dn_row_133 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_132[0]), "=r"(dn_a_132[1]), "=r"(dn_a_132[2]), "=r"(dn_a_132[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_124 / 4 * 6144) + (unsigned int)((32 + dn_row_133) * 128) + (unsigned int)(dn_unit_134 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_111[8]), "+f"(part_111[(8) + 1]), "+f"(part_111[(8) + 2]), "+f"(part_111[(8) + 3])
                    : "r"(dn_a_132[0]), "r"(dn_a_132[1]), "r"(dn_a_132[2]), "r"(dn_a_132[3]), "r"(b_112[0]), "r"(b_112[1]));
                #pragma unroll
                for (int m_15 = 0; m_15 < 3; m_15++) {
                    #pragma unroll
                    for (int item_22 = 0; item_22 < 4; item_22++) {
                        float _fma_12 = __fmaf_rn(part_111[m_15 * 4 + item_22], route_110, total_5[m_15 * 4 + item_22]);
                        total_5[m_15 * 4 + item_22] = _fma_12;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 32);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 4)) : "memory");
                mbarrier_wait(act_full_addr + 16, 0);
                mbarrier_wait(dn_full_addr + 40, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_135 = route_weights[2];
                float part_136[12];
                unsigned int b_137[2];
                int k_tile_138 = warp * 2;
                int lane_pair_139 = lane % 4;
                unsigned int _act_words_reg_28[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_28[_lr] = _smem_ptr[(896 + (k_tile_138 * 16 + lane_pair_139 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_29[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_29[_lr] = _smem_ptr[(896 + (k_tile_138 * 16 + lane_pair_139 * 2) / 2 + 4) + _lr];
                }
                b_137[0] = _act_words_reg_28[0];
                b_137[1] = _act_words_reg_29[0];
                unsigned int dn_a_140[4];
                int dn_row_141 = lane % 16;
                int dn_unit_142 = 2 * (k_tile_138 % 4) + lane / 16 ^ dn_row_141 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_140[0]), "=r"(dn_a_140[1]), "=r"(dn_a_140[2]), "=r"(dn_a_140[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_138 / 4 * 6144) + (unsigned int)(dn_row_141 * 128) + (unsigned int)(dn_unit_142 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_136[0]), "=f"(part_136[1]), "=f"(part_136[2]), "=f"(part_136[3])
                    : "r"(dn_a_140[0]), "r"(dn_a_140[1]), "r"(dn_a_140[2]), "r"(dn_a_140[3]), "r"(b_137[0]), "r"(b_137[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_143[4];
                int dn_row_144 = lane % 16;
                int dn_unit_145 = 2 * (k_tile_138 % 4) + lane / 16 ^ dn_row_144 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_143[0]), "=r"(dn_a_143[1]), "=r"(dn_a_143[2]), "=r"(dn_a_143[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_138 / 4 * 6144) + (unsigned int)((16 + dn_row_144) * 128) + (unsigned int)(dn_unit_145 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_136[4]), "=f"(part_136[(4) + 1]), "=f"(part_136[(4) + 2]), "=f"(part_136[(4) + 3])
                    : "r"(dn_a_143[0]), "r"(dn_a_143[1]), "r"(dn_a_143[2]), "r"(dn_a_143[3]), "r"(b_137[0]), "r"(b_137[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_146[4];
                int dn_row_147 = lane % 16;
                int dn_unit_148 = 2 * (k_tile_138 % 4) + lane / 16 ^ dn_row_147 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_146[0]), "=r"(dn_a_146[1]), "=r"(dn_a_146[2]), "=r"(dn_a_146[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_138 / 4 * 6144) + (unsigned int)((32 + dn_row_147) * 128) + (unsigned int)(dn_unit_148 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_136[8]), "=f"(part_136[(8) + 1]), "=f"(part_136[(8) + 2]), "=f"(part_136[(8) + 3])
                    : "r"(dn_a_146[0]), "r"(dn_a_146[1]), "r"(dn_a_146[2]), "r"(dn_a_146[3]), "r"(b_137[0]), "r"(b_137[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_149 = warp * 2 + 1;
                int lane_pair_150 = lane % 4;
                unsigned int _act_words_reg_30[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_30[_lr] = _smem_ptr[(896 + (k_tile_149 * 16 + lane_pair_150 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_31[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_31[_lr] = _smem_ptr[(896 + (k_tile_149 * 16 + lane_pair_150 * 2) / 2 + 4) + _lr];
                }
                b_137[0] = _act_words_reg_30[0];
                b_137[1] = _act_words_reg_31[0];
                unsigned int dn_a_151[4];
                int dn_row_152 = lane % 16;
                int dn_unit_153 = 2 * (k_tile_149 % 4) + lane / 16 ^ dn_row_152 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_151[0]), "=r"(dn_a_151[1]), "=r"(dn_a_151[2]), "=r"(dn_a_151[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_149 / 4 * 6144) + (unsigned int)(dn_row_152 * 128) + (unsigned int)(dn_unit_153 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_136[0]), "+f"(part_136[1]), "+f"(part_136[2]), "+f"(part_136[3])
                    : "r"(dn_a_151[0]), "r"(dn_a_151[1]), "r"(dn_a_151[2]), "r"(dn_a_151[3]), "r"(b_137[0]), "r"(b_137[1]));
                unsigned int dn_a_154[4];
                int dn_row_155 = lane % 16;
                int dn_unit_156 = 2 * (k_tile_149 % 4) + lane / 16 ^ dn_row_155 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_154[0]), "=r"(dn_a_154[1]), "=r"(dn_a_154[2]), "=r"(dn_a_154[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_149 / 4 * 6144) + (unsigned int)((16 + dn_row_155) * 128) + (unsigned int)(dn_unit_156 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_136[4]), "+f"(part_136[(4) + 1]), "+f"(part_136[(4) + 2]), "+f"(part_136[(4) + 3])
                    : "r"(dn_a_154[0]), "r"(dn_a_154[1]), "r"(dn_a_154[2]), "r"(dn_a_154[3]), "r"(b_137[0]), "r"(b_137[1]));
                unsigned int dn_a_157[4];
                int dn_row_158 = lane % 16;
                int dn_unit_159 = 2 * (k_tile_149 % 4) + lane / 16 ^ dn_row_158 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_157[0]), "=r"(dn_a_157[1]), "=r"(dn_a_157[2]), "=r"(dn_a_157[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_149 / 4 * 6144) + (unsigned int)((32 + dn_row_158) * 128) + (unsigned int)(dn_unit_159 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_136[8]), "+f"(part_136[(8) + 1]), "+f"(part_136[(8) + 2]), "+f"(part_136[(8) + 3])
                    : "r"(dn_a_157[0]), "r"(dn_a_157[1]), "r"(dn_a_157[2]), "r"(dn_a_157[3]), "r"(b_137[0]), "r"(b_137[1]));
                #pragma unroll
                for (int m_16 = 0; m_16 < 3; m_16++) {
                    #pragma unroll
                    for (int item_23 = 0; item_23 < 4; item_23++) {
                        float _fma_13 = __fmaf_rn(part_136[m_16 * 4 + item_23], route_135, total_5[m_16 * 4 + item_23]);
                        total_5[m_16 * 4 + item_23] = _fma_13;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 40);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 5)) : "memory");
                mbarrier_wait(act_full_addr + 16, 0);
                mbarrier_wait(dn_full_addr + 48, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_160 = route_weights[3];
                float part_161[12];
                unsigned int b_162[2];
                int k_tile_163 = warp * 2;
                int lane_pair_164 = lane % 4;
                unsigned int _act_words_reg_32[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_32[_lr] = _smem_ptr[(1024 + (k_tile_163 * 16 + lane_pair_164 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_33[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_33[_lr] = _smem_ptr[(1024 + (k_tile_163 * 16 + lane_pair_164 * 2) / 2 + 4) + _lr];
                }
                b_162[0] = _act_words_reg_32[0];
                b_162[1] = _act_words_reg_33[0];
                unsigned int dn_a_165[4];
                int dn_row_166 = lane % 16;
                int dn_unit_167 = 2 * (k_tile_163 % 4) + lane / 16 ^ dn_row_166 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_165[0]), "=r"(dn_a_165[1]), "=r"(dn_a_165[2]), "=r"(dn_a_165[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_163 / 4 * 6144) + (unsigned int)(dn_row_166 * 128) + (unsigned int)(dn_unit_167 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_161[0]), "=f"(part_161[1]), "=f"(part_161[2]), "=f"(part_161[3])
                    : "r"(dn_a_165[0]), "r"(dn_a_165[1]), "r"(dn_a_165[2]), "r"(dn_a_165[3]), "r"(b_162[0]), "r"(b_162[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_168[4];
                int dn_row_169 = lane % 16;
                int dn_unit_170 = 2 * (k_tile_163 % 4) + lane / 16 ^ dn_row_169 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_168[0]), "=r"(dn_a_168[1]), "=r"(dn_a_168[2]), "=r"(dn_a_168[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_163 / 4 * 6144) + (unsigned int)((16 + dn_row_169) * 128) + (unsigned int)(dn_unit_170 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_161[4]), "=f"(part_161[(4) + 1]), "=f"(part_161[(4) + 2]), "=f"(part_161[(4) + 3])
                    : "r"(dn_a_168[0]), "r"(dn_a_168[1]), "r"(dn_a_168[2]), "r"(dn_a_168[3]), "r"(b_162[0]), "r"(b_162[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_171[4];
                int dn_row_172 = lane % 16;
                int dn_unit_173 = 2 * (k_tile_163 % 4) + lane / 16 ^ dn_row_172 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_171[0]), "=r"(dn_a_171[1]), "=r"(dn_a_171[2]), "=r"(dn_a_171[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_163 / 4 * 6144) + (unsigned int)((32 + dn_row_172) * 128) + (unsigned int)(dn_unit_173 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_161[8]), "=f"(part_161[(8) + 1]), "=f"(part_161[(8) + 2]), "=f"(part_161[(8) + 3])
                    : "r"(dn_a_171[0]), "r"(dn_a_171[1]), "r"(dn_a_171[2]), "r"(dn_a_171[3]), "r"(b_162[0]), "r"(b_162[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_174 = warp * 2 + 1;
                int lane_pair_175 = lane % 4;
                unsigned int _act_words_reg_34[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_34[_lr] = _smem_ptr[(1024 + (k_tile_174 * 16 + lane_pair_175 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_35[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_35[_lr] = _smem_ptr[(1024 + (k_tile_174 * 16 + lane_pair_175 * 2) / 2 + 4) + _lr];
                }
                b_162[0] = _act_words_reg_34[0];
                b_162[1] = _act_words_reg_35[0];
                unsigned int dn_a_176[4];
                int dn_row_177 = lane % 16;
                int dn_unit_178 = 2 * (k_tile_174 % 4) + lane / 16 ^ dn_row_177 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_176[0]), "=r"(dn_a_176[1]), "=r"(dn_a_176[2]), "=r"(dn_a_176[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_174 / 4 * 6144) + (unsigned int)(dn_row_177 * 128) + (unsigned int)(dn_unit_178 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_161[0]), "+f"(part_161[1]), "+f"(part_161[2]), "+f"(part_161[3])
                    : "r"(dn_a_176[0]), "r"(dn_a_176[1]), "r"(dn_a_176[2]), "r"(dn_a_176[3]), "r"(b_162[0]), "r"(b_162[1]));
                unsigned int dn_a_179[4];
                int dn_row_180 = lane % 16;
                int dn_unit_181 = 2 * (k_tile_174 % 4) + lane / 16 ^ dn_row_180 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_179[0]), "=r"(dn_a_179[1]), "=r"(dn_a_179[2]), "=r"(dn_a_179[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_174 / 4 * 6144) + (unsigned int)((16 + dn_row_180) * 128) + (unsigned int)(dn_unit_181 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_161[4]), "+f"(part_161[(4) + 1]), "+f"(part_161[(4) + 2]), "+f"(part_161[(4) + 3])
                    : "r"(dn_a_179[0]), "r"(dn_a_179[1]), "r"(dn_a_179[2]), "r"(dn_a_179[3]), "r"(b_162[0]), "r"(b_162[1]));
                unsigned int dn_a_182[4];
                int dn_row_183 = lane % 16;
                int dn_unit_184 = 2 * (k_tile_174 % 4) + lane / 16 ^ dn_row_183 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_182[0]), "=r"(dn_a_182[1]), "=r"(dn_a_182[2]), "=r"(dn_a_182[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_174 / 4 * 6144) + (unsigned int)((32 + dn_row_183) * 128) + (unsigned int)(dn_unit_184 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_161[8]), "+f"(part_161[(8) + 1]), "+f"(part_161[(8) + 2]), "+f"(part_161[(8) + 3])
                    : "r"(dn_a_182[0]), "r"(dn_a_182[1]), "r"(dn_a_182[2]), "r"(dn_a_182[3]), "r"(b_162[0]), "r"(b_162[1]));
                #pragma unroll
                for (int m_17 = 0; m_17 < 3; m_17++) {
                    #pragma unroll
                    for (int item_24 = 0; item_24 < 4; item_24++) {
                        float _fma_14 = __fmaf_rn(part_161[m_17 * 4 + item_24], route_160, total_5[m_17 * 4 + item_24]);
                        total_5[m_17 * 4 + item_24] = _fma_14;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 48);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 6)) : "memory");
                mbarrier_wait(act_full_addr + 16, 0);
                mbarrier_wait(dn_full_addr + 56, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_185 = route_weights[3];
                float part_186[12];
                unsigned int b_187[2];
                int k_tile_188 = warp * 2;
                int lane_pair_189 = lane % 4;
                unsigned int _act_words_reg_36[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_36[_lr] = _smem_ptr[(1152 + (k_tile_188 * 16 + lane_pair_189 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_37[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_37[_lr] = _smem_ptr[(1152 + (k_tile_188 * 16 + lane_pair_189 * 2) / 2 + 4) + _lr];
                }
                b_187[0] = _act_words_reg_36[0];
                b_187[1] = _act_words_reg_37[0];
                unsigned int dn_a_190[4];
                int dn_row_191 = lane % 16;
                int dn_unit_192 = 2 * (k_tile_188 % 4) + lane / 16 ^ dn_row_191 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_190[0]), "=r"(dn_a_190[1]), "=r"(dn_a_190[2]), "=r"(dn_a_190[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_188 / 4 * 6144) + (unsigned int)(dn_row_191 * 128) + (unsigned int)(dn_unit_192 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_186[0]), "=f"(part_186[1]), "=f"(part_186[2]), "=f"(part_186[3])
                    : "r"(dn_a_190[0]), "r"(dn_a_190[1]), "r"(dn_a_190[2]), "r"(dn_a_190[3]), "r"(b_187[0]), "r"(b_187[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_193[4];
                int dn_row_194 = lane % 16;
                int dn_unit_195 = 2 * (k_tile_188 % 4) + lane / 16 ^ dn_row_194 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_193[0]), "=r"(dn_a_193[1]), "=r"(dn_a_193[2]), "=r"(dn_a_193[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_188 / 4 * 6144) + (unsigned int)((16 + dn_row_194) * 128) + (unsigned int)(dn_unit_195 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_186[4]), "=f"(part_186[(4) + 1]), "=f"(part_186[(4) + 2]), "=f"(part_186[(4) + 3])
                    : "r"(dn_a_193[0]), "r"(dn_a_193[1]), "r"(dn_a_193[2]), "r"(dn_a_193[3]), "r"(b_187[0]), "r"(b_187[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_196[4];
                int dn_row_197 = lane % 16;
                int dn_unit_198 = 2 * (k_tile_188 % 4) + lane / 16 ^ dn_row_197 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_196[0]), "=r"(dn_a_196[1]), "=r"(dn_a_196[2]), "=r"(dn_a_196[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_188 / 4 * 6144) + (unsigned int)((32 + dn_row_197) * 128) + (unsigned int)(dn_unit_198 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_186[8]), "=f"(part_186[(8) + 1]), "=f"(part_186[(8) + 2]), "=f"(part_186[(8) + 3])
                    : "r"(dn_a_196[0]), "r"(dn_a_196[1]), "r"(dn_a_196[2]), "r"(dn_a_196[3]), "r"(b_187[0]), "r"(b_187[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_199 = warp * 2 + 1;
                int lane_pair_200 = lane % 4;
                unsigned int _act_words_reg_38[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_38[_lr] = _smem_ptr[(1152 + (k_tile_199 * 16 + lane_pair_200 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_39[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_39[_lr] = _smem_ptr[(1152 + (k_tile_199 * 16 + lane_pair_200 * 2) / 2 + 4) + _lr];
                }
                b_187[0] = _act_words_reg_38[0];
                b_187[1] = _act_words_reg_39[0];
                unsigned int dn_a_201[4];
                int dn_row_202 = lane % 16;
                int dn_unit_203 = 2 * (k_tile_199 % 4) + lane / 16 ^ dn_row_202 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_201[0]), "=r"(dn_a_201[1]), "=r"(dn_a_201[2]), "=r"(dn_a_201[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_199 / 4 * 6144) + (unsigned int)(dn_row_202 * 128) + (unsigned int)(dn_unit_203 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_186[0]), "+f"(part_186[1]), "+f"(part_186[2]), "+f"(part_186[3])
                    : "r"(dn_a_201[0]), "r"(dn_a_201[1]), "r"(dn_a_201[2]), "r"(dn_a_201[3]), "r"(b_187[0]), "r"(b_187[1]));
                unsigned int dn_a_204[4];
                int dn_row_205 = lane % 16;
                int dn_unit_206 = 2 * (k_tile_199 % 4) + lane / 16 ^ dn_row_205 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_204[0]), "=r"(dn_a_204[1]), "=r"(dn_a_204[2]), "=r"(dn_a_204[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_199 / 4 * 6144) + (unsigned int)((16 + dn_row_205) * 128) + (unsigned int)(dn_unit_206 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_186[4]), "+f"(part_186[(4) + 1]), "+f"(part_186[(4) + 2]), "+f"(part_186[(4) + 3])
                    : "r"(dn_a_204[0]), "r"(dn_a_204[1]), "r"(dn_a_204[2]), "r"(dn_a_204[3]), "r"(b_187[0]), "r"(b_187[1]));
                unsigned int dn_a_207[4];
                int dn_row_208 = lane % 16;
                int dn_unit_209 = 2 * (k_tile_199 % 4) + lane / 16 ^ dn_row_208 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_207[0]), "=r"(dn_a_207[1]), "=r"(dn_a_207[2]), "=r"(dn_a_207[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_199 / 4 * 6144) + (unsigned int)((32 + dn_row_208) * 128) + (unsigned int)(dn_unit_209 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_186[8]), "+f"(part_186[(8) + 1]), "+f"(part_186[(8) + 2]), "+f"(part_186[(8) + 3])
                    : "r"(dn_a_207[0]), "r"(dn_a_207[1]), "r"(dn_a_207[2]), "r"(dn_a_207[3]), "r"(b_187[0]), "r"(b_187[1]));
                #pragma unroll
                for (int m_18 = 0; m_18 < 3; m_18++) {
                    #pragma unroll
                    for (int item_25 = 0; item_25 < 4; item_25++) {
                        float _fma_15 = __fmaf_rn(part_186[m_18 * 4 + item_25], route_185, total_5[m_18 * 4 + item_25]);
                        total_5[m_18 * 4 + item_25] = _fma_15;
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(dn_empty_addr + 56);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 7)) : "memory");
                mbarrier_wait(act_full_addr + 24, 0);
                mbarrier_wait(dn_full_addr, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_210 = route_weights[4];
                float part_211[12];
                unsigned int b_212[2];
                int k_tile_213 = warp * 2;
                int lane_pair_214 = lane % 4;
                unsigned int _act_words_reg_40[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_40[_lr] = _smem_ptr[(1280 + (k_tile_213 * 16 + lane_pair_214 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_41[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_41[_lr] = _smem_ptr[(1280 + (k_tile_213 * 16 + lane_pair_214 * 2) / 2 + 4) + _lr];
                }
                b_212[0] = _act_words_reg_40[0];
                b_212[1] = _act_words_reg_41[0];
                unsigned int dn_a_215[4];
                int dn_row_216 = lane % 16;
                int dn_unit_217 = 2 * (k_tile_213 % 4) + lane / 16 ^ dn_row_216 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_215[0]), "=r"(dn_a_215[1]), "=r"(dn_a_215[2]), "=r"(dn_a_215[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_213 / 4 * 6144) + (unsigned int)(dn_row_216 * 128) + (unsigned int)(dn_unit_217 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_211[0]), "=f"(part_211[1]), "=f"(part_211[2]), "=f"(part_211[3])
                    : "r"(dn_a_215[0]), "r"(dn_a_215[1]), "r"(dn_a_215[2]), "r"(dn_a_215[3]), "r"(b_212[0]), "r"(b_212[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_218[4];
                int dn_row_219 = lane % 16;
                int dn_unit_220 = 2 * (k_tile_213 % 4) + lane / 16 ^ dn_row_219 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_218[0]), "=r"(dn_a_218[1]), "=r"(dn_a_218[2]), "=r"(dn_a_218[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_213 / 4 * 6144) + (unsigned int)((16 + dn_row_219) * 128) + (unsigned int)(dn_unit_220 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_211[4]), "=f"(part_211[(4) + 1]), "=f"(part_211[(4) + 2]), "=f"(part_211[(4) + 3])
                    : "r"(dn_a_218[0]), "r"(dn_a_218[1]), "r"(dn_a_218[2]), "r"(dn_a_218[3]), "r"(b_212[0]), "r"(b_212[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_221[4];
                int dn_row_222 = lane % 16;
                int dn_unit_223 = 2 * (k_tile_213 % 4) + lane / 16 ^ dn_row_222 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_221[0]), "=r"(dn_a_221[1]), "=r"(dn_a_221[2]), "=r"(dn_a_221[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_213 / 4 * 6144) + (unsigned int)((32 + dn_row_222) * 128) + (unsigned int)(dn_unit_223 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_211[8]), "=f"(part_211[(8) + 1]), "=f"(part_211[(8) + 2]), "=f"(part_211[(8) + 3])
                    : "r"(dn_a_221[0]), "r"(dn_a_221[1]), "r"(dn_a_221[2]), "r"(dn_a_221[3]), "r"(b_212[0]), "r"(b_212[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_224 = warp * 2 + 1;
                int lane_pair_225 = lane % 4;
                unsigned int _act_words_reg_42[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_42[_lr] = _smem_ptr[(1280 + (k_tile_224 * 16 + lane_pair_225 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_43[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_43[_lr] = _smem_ptr[(1280 + (k_tile_224 * 16 + lane_pair_225 * 2) / 2 + 4) + _lr];
                }
                b_212[0] = _act_words_reg_42[0];
                b_212[1] = _act_words_reg_43[0];
                unsigned int dn_a_226[4];
                int dn_row_227 = lane % 16;
                int dn_unit_228 = 2 * (k_tile_224 % 4) + lane / 16 ^ dn_row_227 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_226[0]), "=r"(dn_a_226[1]), "=r"(dn_a_226[2]), "=r"(dn_a_226[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_224 / 4 * 6144) + (unsigned int)(dn_row_227 * 128) + (unsigned int)(dn_unit_228 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_211[0]), "+f"(part_211[1]), "+f"(part_211[2]), "+f"(part_211[3])
                    : "r"(dn_a_226[0]), "r"(dn_a_226[1]), "r"(dn_a_226[2]), "r"(dn_a_226[3]), "r"(b_212[0]), "r"(b_212[1]));
                unsigned int dn_a_229[4];
                int dn_row_230 = lane % 16;
                int dn_unit_231 = 2 * (k_tile_224 % 4) + lane / 16 ^ dn_row_230 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_229[0]), "=r"(dn_a_229[1]), "=r"(dn_a_229[2]), "=r"(dn_a_229[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_224 / 4 * 6144) + (unsigned int)((16 + dn_row_230) * 128) + (unsigned int)(dn_unit_231 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_211[4]), "+f"(part_211[(4) + 1]), "+f"(part_211[(4) + 2]), "+f"(part_211[(4) + 3])
                    : "r"(dn_a_229[0]), "r"(dn_a_229[1]), "r"(dn_a_229[2]), "r"(dn_a_229[3]), "r"(b_212[0]), "r"(b_212[1]));
                unsigned int dn_a_232[4];
                int dn_row_233 = lane % 16;
                int dn_unit_234 = 2 * (k_tile_224 % 4) + lane / 16 ^ dn_row_233 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_232[0]), "=r"(dn_a_232[1]), "=r"(dn_a_232[2]), "=r"(dn_a_232[3])
                    : "r"(ring_addr + (unsigned int)(k_tile_224 / 4 * 6144) + (unsigned int)((32 + dn_row_233) * 128) + (unsigned int)(dn_unit_234 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_211[8]), "+f"(part_211[(8) + 1]), "+f"(part_211[(8) + 2]), "+f"(part_211[(8) + 3])
                    : "r"(dn_a_232[0]), "r"(dn_a_232[1]), "r"(dn_a_232[2]), "r"(dn_a_232[3]), "r"(b_212[0]), "r"(b_212[1]));
                #pragma unroll
                for (int m_19 = 0; m_19 < 3; m_19++) {
                    #pragma unroll
                    for (int item_26 = 0; item_26 < 4; item_26++) {
                        float _fma_16 = __fmaf_rn(part_211[m_19 * 4 + item_26], route_210, total_5[m_19 * 4 + item_26]);
                        total_5[m_19 * 4 + item_26] = _fma_16;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 8)) : "memory");
                mbarrier_wait(act_full_addr + 24, 0);
                mbarrier_wait(dn_full_addr + 8, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_235 = route_weights[4];
                float part_236[12];
                unsigned int b_237[2];
                int k_tile_238 = warp * 2;
                int lane_pair_239 = lane % 4;
                unsigned int _act_words_reg_44[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_44[_lr] = _smem_ptr[(1408 + (k_tile_238 * 16 + lane_pair_239 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_45[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_45[_lr] = _smem_ptr[(1408 + (k_tile_238 * 16 + lane_pair_239 * 2) / 2 + 4) + _lr];
                }
                b_237[0] = _act_words_reg_44[0];
                b_237[1] = _act_words_reg_45[0];
                unsigned int dn_a_240[4];
                int dn_row_241 = lane % 16;
                int dn_unit_242 = 2 * (k_tile_238 % 4) + lane / 16 ^ dn_row_241 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_240[0]), "=r"(dn_a_240[1]), "=r"(dn_a_240[2]), "=r"(dn_a_240[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_238 / 4 * 6144) + (unsigned int)(dn_row_241 * 128) + (unsigned int)(dn_unit_242 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_236[0]), "=f"(part_236[1]), "=f"(part_236[2]), "=f"(part_236[3])
                    : "r"(dn_a_240[0]), "r"(dn_a_240[1]), "r"(dn_a_240[2]), "r"(dn_a_240[3]), "r"(b_237[0]), "r"(b_237[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_243[4];
                int dn_row_244 = lane % 16;
                int dn_unit_245 = 2 * (k_tile_238 % 4) + lane / 16 ^ dn_row_244 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_243[0]), "=r"(dn_a_243[1]), "=r"(dn_a_243[2]), "=r"(dn_a_243[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_238 / 4 * 6144) + (unsigned int)((16 + dn_row_244) * 128) + (unsigned int)(dn_unit_245 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_236[4]), "=f"(part_236[(4) + 1]), "=f"(part_236[(4) + 2]), "=f"(part_236[(4) + 3])
                    : "r"(dn_a_243[0]), "r"(dn_a_243[1]), "r"(dn_a_243[2]), "r"(dn_a_243[3]), "r"(b_237[0]), "r"(b_237[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_246[4];
                int dn_row_247 = lane % 16;
                int dn_unit_248 = 2 * (k_tile_238 % 4) + lane / 16 ^ dn_row_247 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_246[0]), "=r"(dn_a_246[1]), "=r"(dn_a_246[2]), "=r"(dn_a_246[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_238 / 4 * 6144) + (unsigned int)((32 + dn_row_247) * 128) + (unsigned int)(dn_unit_248 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_236[8]), "=f"(part_236[(8) + 1]), "=f"(part_236[(8) + 2]), "=f"(part_236[(8) + 3])
                    : "r"(dn_a_246[0]), "r"(dn_a_246[1]), "r"(dn_a_246[2]), "r"(dn_a_246[3]), "r"(b_237[0]), "r"(b_237[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_249 = warp * 2 + 1;
                int lane_pair_250 = lane % 4;
                unsigned int _act_words_reg_46[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_46[_lr] = _smem_ptr[(1408 + (k_tile_249 * 16 + lane_pair_250 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_47[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_47[_lr] = _smem_ptr[(1408 + (k_tile_249 * 16 + lane_pair_250 * 2) / 2 + 4) + _lr];
                }
                b_237[0] = _act_words_reg_46[0];
                b_237[1] = _act_words_reg_47[0];
                unsigned int dn_a_251[4];
                int dn_row_252 = lane % 16;
                int dn_unit_253 = 2 * (k_tile_249 % 4) + lane / 16 ^ dn_row_252 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_251[0]), "=r"(dn_a_251[1]), "=r"(dn_a_251[2]), "=r"(dn_a_251[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_249 / 4 * 6144) + (unsigned int)(dn_row_252 * 128) + (unsigned int)(dn_unit_253 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_236[0]), "+f"(part_236[1]), "+f"(part_236[2]), "+f"(part_236[3])
                    : "r"(dn_a_251[0]), "r"(dn_a_251[1]), "r"(dn_a_251[2]), "r"(dn_a_251[3]), "r"(b_237[0]), "r"(b_237[1]));
                unsigned int dn_a_254[4];
                int dn_row_255 = lane % 16;
                int dn_unit_256 = 2 * (k_tile_249 % 4) + lane / 16 ^ dn_row_255 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_254[0]), "=r"(dn_a_254[1]), "=r"(dn_a_254[2]), "=r"(dn_a_254[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_249 / 4 * 6144) + (unsigned int)((16 + dn_row_255) * 128) + (unsigned int)(dn_unit_256 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_236[4]), "+f"(part_236[(4) + 1]), "+f"(part_236[(4) + 2]), "+f"(part_236[(4) + 3])
                    : "r"(dn_a_254[0]), "r"(dn_a_254[1]), "r"(dn_a_254[2]), "r"(dn_a_254[3]), "r"(b_237[0]), "r"(b_237[1]));
                unsigned int dn_a_257[4];
                int dn_row_258 = lane % 16;
                int dn_unit_259 = 2 * (k_tile_249 % 4) + lane / 16 ^ dn_row_258 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_257[0]), "=r"(dn_a_257[1]), "=r"(dn_a_257[2]), "=r"(dn_a_257[3])
                    : "r"(ring_addr + 24576 + (unsigned int)(k_tile_249 / 4 * 6144) + (unsigned int)((32 + dn_row_258) * 128) + (unsigned int)(dn_unit_259 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_236[8]), "+f"(part_236[(8) + 1]), "+f"(part_236[(8) + 2]), "+f"(part_236[(8) + 3])
                    : "r"(dn_a_257[0]), "r"(dn_a_257[1]), "r"(dn_a_257[2]), "r"(dn_a_257[3]), "r"(b_237[0]), "r"(b_237[1]));
                #pragma unroll
                for (int m_20 = 0; m_20 < 3; m_20++) {
                    #pragma unroll
                    for (int item_27 = 0; item_27 < 4; item_27++) {
                        float _fma_17 = __fmaf_rn(part_236[m_20 * 4 + item_27], route_235, total_5[m_20 * 4 + item_27]);
                        total_5[m_20 * 4 + item_27] = _fma_17;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 9)) : "memory");
                mbarrier_wait(act_full_addr + 24, 0);
                mbarrier_wait(dn_full_addr + 16, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_260 = route_weights[5];
                float part_261[12];
                unsigned int b_262[2];
                int k_tile_263 = warp * 2;
                int lane_pair_264 = lane % 4;
                unsigned int _act_words_reg_48[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_48[_lr] = _smem_ptr[(1536 + (k_tile_263 * 16 + lane_pair_264 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_49[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_49[_lr] = _smem_ptr[(1536 + (k_tile_263 * 16 + lane_pair_264 * 2) / 2 + 4) + _lr];
                }
                b_262[0] = _act_words_reg_48[0];
                b_262[1] = _act_words_reg_49[0];
                unsigned int dn_a_265[4];
                int dn_row_266 = lane % 16;
                int dn_unit_267 = 2 * (k_tile_263 % 4) + lane / 16 ^ dn_row_266 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_265[0]), "=r"(dn_a_265[1]), "=r"(dn_a_265[2]), "=r"(dn_a_265[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_263 / 4 * 6144) + (unsigned int)(dn_row_266 * 128) + (unsigned int)(dn_unit_267 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_261[0]), "=f"(part_261[1]), "=f"(part_261[2]), "=f"(part_261[3])
                    : "r"(dn_a_265[0]), "r"(dn_a_265[1]), "r"(dn_a_265[2]), "r"(dn_a_265[3]), "r"(b_262[0]), "r"(b_262[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_268[4];
                int dn_row_269 = lane % 16;
                int dn_unit_270 = 2 * (k_tile_263 % 4) + lane / 16 ^ dn_row_269 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_268[0]), "=r"(dn_a_268[1]), "=r"(dn_a_268[2]), "=r"(dn_a_268[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_263 / 4 * 6144) + (unsigned int)((16 + dn_row_269) * 128) + (unsigned int)(dn_unit_270 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_261[4]), "=f"(part_261[(4) + 1]), "=f"(part_261[(4) + 2]), "=f"(part_261[(4) + 3])
                    : "r"(dn_a_268[0]), "r"(dn_a_268[1]), "r"(dn_a_268[2]), "r"(dn_a_268[3]), "r"(b_262[0]), "r"(b_262[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_271[4];
                int dn_row_272 = lane % 16;
                int dn_unit_273 = 2 * (k_tile_263 % 4) + lane / 16 ^ dn_row_272 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_271[0]), "=r"(dn_a_271[1]), "=r"(dn_a_271[2]), "=r"(dn_a_271[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_263 / 4 * 6144) + (unsigned int)((32 + dn_row_272) * 128) + (unsigned int)(dn_unit_273 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_261[8]), "=f"(part_261[(8) + 1]), "=f"(part_261[(8) + 2]), "=f"(part_261[(8) + 3])
                    : "r"(dn_a_271[0]), "r"(dn_a_271[1]), "r"(dn_a_271[2]), "r"(dn_a_271[3]), "r"(b_262[0]), "r"(b_262[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_274 = warp * 2 + 1;
                int lane_pair_275 = lane % 4;
                unsigned int _act_words_reg_50[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_50[_lr] = _smem_ptr[(1536 + (k_tile_274 * 16 + lane_pair_275 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_51[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_51[_lr] = _smem_ptr[(1536 + (k_tile_274 * 16 + lane_pair_275 * 2) / 2 + 4) + _lr];
                }
                b_262[0] = _act_words_reg_50[0];
                b_262[1] = _act_words_reg_51[0];
                unsigned int dn_a_276[4];
                int dn_row_277 = lane % 16;
                int dn_unit_278 = 2 * (k_tile_274 % 4) + lane / 16 ^ dn_row_277 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_276[0]), "=r"(dn_a_276[1]), "=r"(dn_a_276[2]), "=r"(dn_a_276[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_274 / 4 * 6144) + (unsigned int)(dn_row_277 * 128) + (unsigned int)(dn_unit_278 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_261[0]), "+f"(part_261[1]), "+f"(part_261[2]), "+f"(part_261[3])
                    : "r"(dn_a_276[0]), "r"(dn_a_276[1]), "r"(dn_a_276[2]), "r"(dn_a_276[3]), "r"(b_262[0]), "r"(b_262[1]));
                unsigned int dn_a_279[4];
                int dn_row_280 = lane % 16;
                int dn_unit_281 = 2 * (k_tile_274 % 4) + lane / 16 ^ dn_row_280 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_279[0]), "=r"(dn_a_279[1]), "=r"(dn_a_279[2]), "=r"(dn_a_279[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_274 / 4 * 6144) + (unsigned int)((16 + dn_row_280) * 128) + (unsigned int)(dn_unit_281 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_261[4]), "+f"(part_261[(4) + 1]), "+f"(part_261[(4) + 2]), "+f"(part_261[(4) + 3])
                    : "r"(dn_a_279[0]), "r"(dn_a_279[1]), "r"(dn_a_279[2]), "r"(dn_a_279[3]), "r"(b_262[0]), "r"(b_262[1]));
                unsigned int dn_a_282[4];
                int dn_row_283 = lane % 16;
                int dn_unit_284 = 2 * (k_tile_274 % 4) + lane / 16 ^ dn_row_283 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_282[0]), "=r"(dn_a_282[1]), "=r"(dn_a_282[2]), "=r"(dn_a_282[3])
                    : "r"(ring_addr + 49152 + (unsigned int)(k_tile_274 / 4 * 6144) + (unsigned int)((32 + dn_row_283) * 128) + (unsigned int)(dn_unit_284 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_261[8]), "+f"(part_261[(8) + 1]), "+f"(part_261[(8) + 2]), "+f"(part_261[(8) + 3])
                    : "r"(dn_a_282[0]), "r"(dn_a_282[1]), "r"(dn_a_282[2]), "r"(dn_a_282[3]), "r"(b_262[0]), "r"(b_262[1]));
                #pragma unroll
                for (int m_21 = 0; m_21 < 3; m_21++) {
                    #pragma unroll
                    for (int item_28 = 0; item_28 < 4; item_28++) {
                        float _fma_18 = __fmaf_rn(part_261[m_21 * 4 + item_28], route_260, total_5[m_21 * 4 + item_28]);
                        total_5[m_21 * 4 + item_28] = _fma_18;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 10)) : "memory");
                mbarrier_wait(act_full_addr + 24, 0);
                mbarrier_wait(dn_full_addr + 24, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_285 = route_weights[5];
                float part_286[12];
                unsigned int b_287[2];
                int k_tile_288 = warp * 2;
                int lane_pair_289 = lane % 4;
                unsigned int _act_words_reg_52[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_52[_lr] = _smem_ptr[(1664 + (k_tile_288 * 16 + lane_pair_289 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_53[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_53[_lr] = _smem_ptr[(1664 + (k_tile_288 * 16 + lane_pair_289 * 2) / 2 + 4) + _lr];
                }
                b_287[0] = _act_words_reg_52[0];
                b_287[1] = _act_words_reg_53[0];
                unsigned int dn_a_290[4];
                int dn_row_291 = lane % 16;
                int dn_unit_292 = 2 * (k_tile_288 % 4) + lane / 16 ^ dn_row_291 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_290[0]), "=r"(dn_a_290[1]), "=r"(dn_a_290[2]), "=r"(dn_a_290[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_288 / 4 * 6144) + (unsigned int)(dn_row_291 * 128) + (unsigned int)(dn_unit_292 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_286[0]), "=f"(part_286[1]), "=f"(part_286[2]), "=f"(part_286[3])
                    : "r"(dn_a_290[0]), "r"(dn_a_290[1]), "r"(dn_a_290[2]), "r"(dn_a_290[3]), "r"(b_287[0]), "r"(b_287[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_293[4];
                int dn_row_294 = lane % 16;
                int dn_unit_295 = 2 * (k_tile_288 % 4) + lane / 16 ^ dn_row_294 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_293[0]), "=r"(dn_a_293[1]), "=r"(dn_a_293[2]), "=r"(dn_a_293[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_288 / 4 * 6144) + (unsigned int)((16 + dn_row_294) * 128) + (unsigned int)(dn_unit_295 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_286[4]), "=f"(part_286[(4) + 1]), "=f"(part_286[(4) + 2]), "=f"(part_286[(4) + 3])
                    : "r"(dn_a_293[0]), "r"(dn_a_293[1]), "r"(dn_a_293[2]), "r"(dn_a_293[3]), "r"(b_287[0]), "r"(b_287[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_296[4];
                int dn_row_297 = lane % 16;
                int dn_unit_298 = 2 * (k_tile_288 % 4) + lane / 16 ^ dn_row_297 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_296[0]), "=r"(dn_a_296[1]), "=r"(dn_a_296[2]), "=r"(dn_a_296[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_288 / 4 * 6144) + (unsigned int)((32 + dn_row_297) * 128) + (unsigned int)(dn_unit_298 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_286[8]), "=f"(part_286[(8) + 1]), "=f"(part_286[(8) + 2]), "=f"(part_286[(8) + 3])
                    : "r"(dn_a_296[0]), "r"(dn_a_296[1]), "r"(dn_a_296[2]), "r"(dn_a_296[3]), "r"(b_287[0]), "r"(b_287[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_299 = warp * 2 + 1;
                int lane_pair_300 = lane % 4;
                unsigned int _act_words_reg_54[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_54[_lr] = _smem_ptr[(1664 + (k_tile_299 * 16 + lane_pair_300 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_55[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_55[_lr] = _smem_ptr[(1664 + (k_tile_299 * 16 + lane_pair_300 * 2) / 2 + 4) + _lr];
                }
                b_287[0] = _act_words_reg_54[0];
                b_287[1] = _act_words_reg_55[0];
                unsigned int dn_a_301[4];
                int dn_row_302 = lane % 16;
                int dn_unit_303 = 2 * (k_tile_299 % 4) + lane / 16 ^ dn_row_302 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_301[0]), "=r"(dn_a_301[1]), "=r"(dn_a_301[2]), "=r"(dn_a_301[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_299 / 4 * 6144) + (unsigned int)(dn_row_302 * 128) + (unsigned int)(dn_unit_303 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_286[0]), "+f"(part_286[1]), "+f"(part_286[2]), "+f"(part_286[3])
                    : "r"(dn_a_301[0]), "r"(dn_a_301[1]), "r"(dn_a_301[2]), "r"(dn_a_301[3]), "r"(b_287[0]), "r"(b_287[1]));
                unsigned int dn_a_304[4];
                int dn_row_305 = lane % 16;
                int dn_unit_306 = 2 * (k_tile_299 % 4) + lane / 16 ^ dn_row_305 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_304[0]), "=r"(dn_a_304[1]), "=r"(dn_a_304[2]), "=r"(dn_a_304[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_299 / 4 * 6144) + (unsigned int)((16 + dn_row_305) * 128) + (unsigned int)(dn_unit_306 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_286[4]), "+f"(part_286[(4) + 1]), "+f"(part_286[(4) + 2]), "+f"(part_286[(4) + 3])
                    : "r"(dn_a_304[0]), "r"(dn_a_304[1]), "r"(dn_a_304[2]), "r"(dn_a_304[3]), "r"(b_287[0]), "r"(b_287[1]));
                unsigned int dn_a_307[4];
                int dn_row_308 = lane % 16;
                int dn_unit_309 = 2 * (k_tile_299 % 4) + lane / 16 ^ dn_row_308 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_307[0]), "=r"(dn_a_307[1]), "=r"(dn_a_307[2]), "=r"(dn_a_307[3])
                    : "r"(ring_addr + 73728 + (unsigned int)(k_tile_299 / 4 * 6144) + (unsigned int)((32 + dn_row_308) * 128) + (unsigned int)(dn_unit_309 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_286[8]), "+f"(part_286[(8) + 1]), "+f"(part_286[(8) + 2]), "+f"(part_286[(8) + 3])
                    : "r"(dn_a_307[0]), "r"(dn_a_307[1]), "r"(dn_a_307[2]), "r"(dn_a_307[3]), "r"(b_287[0]), "r"(b_287[1]));
                #pragma unroll
                for (int m_22 = 0; m_22 < 3; m_22++) {
                    #pragma unroll
                    for (int item_29 = 0; item_29 < 4; item_29++) {
                        float _fma_19 = __fmaf_rn(part_286[m_22 * 4 + item_29], route_285, total_5[m_22 * 4 + item_29]);
                        total_5[m_22 * 4 + item_29] = _fma_19;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 11)) : "memory");
                mbarrier_wait(act_full_addr + 32, 0);
                mbarrier_wait(dn_full_addr + 32, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_310 = route_weights[6];
                float part_311[12];
                unsigned int b_312[2];
                int k_tile_313 = warp * 2;
                int lane_pair_314 = lane % 4;
                unsigned int _act_words_reg_56[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_56[_lr] = _smem_ptr[(1792 + (k_tile_313 * 16 + lane_pair_314 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_57[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_57[_lr] = _smem_ptr[(1792 + (k_tile_313 * 16 + lane_pair_314 * 2) / 2 + 4) + _lr];
                }
                b_312[0] = _act_words_reg_56[0];
                b_312[1] = _act_words_reg_57[0];
                unsigned int dn_a_315[4];
                int dn_row_316 = lane % 16;
                int dn_unit_317 = 2 * (k_tile_313 % 4) + lane / 16 ^ dn_row_316 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_315[0]), "=r"(dn_a_315[1]), "=r"(dn_a_315[2]), "=r"(dn_a_315[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_313 / 4 * 6144) + (unsigned int)(dn_row_316 * 128) + (unsigned int)(dn_unit_317 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_311[0]), "=f"(part_311[1]), "=f"(part_311[2]), "=f"(part_311[3])
                    : "r"(dn_a_315[0]), "r"(dn_a_315[1]), "r"(dn_a_315[2]), "r"(dn_a_315[3]), "r"(b_312[0]), "r"(b_312[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_318[4];
                int dn_row_319 = lane % 16;
                int dn_unit_320 = 2 * (k_tile_313 % 4) + lane / 16 ^ dn_row_319 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_318[0]), "=r"(dn_a_318[1]), "=r"(dn_a_318[2]), "=r"(dn_a_318[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_313 / 4 * 6144) + (unsigned int)((16 + dn_row_319) * 128) + (unsigned int)(dn_unit_320 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_311[4]), "=f"(part_311[(4) + 1]), "=f"(part_311[(4) + 2]), "=f"(part_311[(4) + 3])
                    : "r"(dn_a_318[0]), "r"(dn_a_318[1]), "r"(dn_a_318[2]), "r"(dn_a_318[3]), "r"(b_312[0]), "r"(b_312[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_321[4];
                int dn_row_322 = lane % 16;
                int dn_unit_323 = 2 * (k_tile_313 % 4) + lane / 16 ^ dn_row_322 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_321[0]), "=r"(dn_a_321[1]), "=r"(dn_a_321[2]), "=r"(dn_a_321[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_313 / 4 * 6144) + (unsigned int)((32 + dn_row_322) * 128) + (unsigned int)(dn_unit_323 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_311[8]), "=f"(part_311[(8) + 1]), "=f"(part_311[(8) + 2]), "=f"(part_311[(8) + 3])
                    : "r"(dn_a_321[0]), "r"(dn_a_321[1]), "r"(dn_a_321[2]), "r"(dn_a_321[3]), "r"(b_312[0]), "r"(b_312[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_324 = warp * 2 + 1;
                int lane_pair_325 = lane % 4;
                unsigned int _act_words_reg_58[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_58[_lr] = _smem_ptr[(1792 + (k_tile_324 * 16 + lane_pair_325 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_59[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_59[_lr] = _smem_ptr[(1792 + (k_tile_324 * 16 + lane_pair_325 * 2) / 2 + 4) + _lr];
                }
                b_312[0] = _act_words_reg_58[0];
                b_312[1] = _act_words_reg_59[0];
                unsigned int dn_a_326[4];
                int dn_row_327 = lane % 16;
                int dn_unit_328 = 2 * (k_tile_324 % 4) + lane / 16 ^ dn_row_327 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_326[0]), "=r"(dn_a_326[1]), "=r"(dn_a_326[2]), "=r"(dn_a_326[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_324 / 4 * 6144) + (unsigned int)(dn_row_327 * 128) + (unsigned int)(dn_unit_328 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_311[0]), "+f"(part_311[1]), "+f"(part_311[2]), "+f"(part_311[3])
                    : "r"(dn_a_326[0]), "r"(dn_a_326[1]), "r"(dn_a_326[2]), "r"(dn_a_326[3]), "r"(b_312[0]), "r"(b_312[1]));
                unsigned int dn_a_329[4];
                int dn_row_330 = lane % 16;
                int dn_unit_331 = 2 * (k_tile_324 % 4) + lane / 16 ^ dn_row_330 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_329[0]), "=r"(dn_a_329[1]), "=r"(dn_a_329[2]), "=r"(dn_a_329[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_324 / 4 * 6144) + (unsigned int)((16 + dn_row_330) * 128) + (unsigned int)(dn_unit_331 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_311[4]), "+f"(part_311[(4) + 1]), "+f"(part_311[(4) + 2]), "+f"(part_311[(4) + 3])
                    : "r"(dn_a_329[0]), "r"(dn_a_329[1]), "r"(dn_a_329[2]), "r"(dn_a_329[3]), "r"(b_312[0]), "r"(b_312[1]));
                unsigned int dn_a_332[4];
                int dn_row_333 = lane % 16;
                int dn_unit_334 = 2 * (k_tile_324 % 4) + lane / 16 ^ dn_row_333 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_332[0]), "=r"(dn_a_332[1]), "=r"(dn_a_332[2]), "=r"(dn_a_332[3])
                    : "r"(ring_addr + 98304 + (unsigned int)(k_tile_324 / 4 * 6144) + (unsigned int)((32 + dn_row_333) * 128) + (unsigned int)(dn_unit_334 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_311[8]), "+f"(part_311[(8) + 1]), "+f"(part_311[(8) + 2]), "+f"(part_311[(8) + 3])
                    : "r"(dn_a_332[0]), "r"(dn_a_332[1]), "r"(dn_a_332[2]), "r"(dn_a_332[3]), "r"(b_312[0]), "r"(b_312[1]));
                #pragma unroll
                for (int m_23 = 0; m_23 < 3; m_23++) {
                    #pragma unroll
                    for (int item_30 = 0; item_30 < 4; item_30++) {
                        float _fma_20 = __fmaf_rn(part_311[m_23 * 4 + item_30], route_310, total_5[m_23 * 4 + item_30]);
                        total_5[m_23 * 4 + item_30] = _fma_20;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 12)) : "memory");
                mbarrier_wait(act_full_addr + 32, 0);
                mbarrier_wait(dn_full_addr + 40, 1);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_335 = route_weights[6];
                float part_336[12];
                unsigned int b_337[2];
                int k_tile_338 = warp * 2;
                int lane_pair_339 = lane % 4;
                unsigned int _act_words_reg_60[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_60[_lr] = _smem_ptr[(1920 + (k_tile_338 * 16 + lane_pair_339 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_61[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_61[_lr] = _smem_ptr[(1920 + (k_tile_338 * 16 + lane_pair_339 * 2) / 2 + 4) + _lr];
                }
                b_337[0] = _act_words_reg_60[0];
                b_337[1] = _act_words_reg_61[0];
                unsigned int dn_a_340[4];
                int dn_row_341 = lane % 16;
                int dn_unit_342 = 2 * (k_tile_338 % 4) + lane / 16 ^ dn_row_341 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_340[0]), "=r"(dn_a_340[1]), "=r"(dn_a_340[2]), "=r"(dn_a_340[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_338 / 4 * 6144) + (unsigned int)(dn_row_341 * 128) + (unsigned int)(dn_unit_342 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_336[0]), "=f"(part_336[1]), "=f"(part_336[2]), "=f"(part_336[3])
                    : "r"(dn_a_340[0]), "r"(dn_a_340[1]), "r"(dn_a_340[2]), "r"(dn_a_340[3]), "r"(b_337[0]), "r"(b_337[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_343[4];
                int dn_row_344 = lane % 16;
                int dn_unit_345 = 2 * (k_tile_338 % 4) + lane / 16 ^ dn_row_344 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_343[0]), "=r"(dn_a_343[1]), "=r"(dn_a_343[2]), "=r"(dn_a_343[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_338 / 4 * 6144) + (unsigned int)((16 + dn_row_344) * 128) + (unsigned int)(dn_unit_345 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_336[4]), "=f"(part_336[(4) + 1]), "=f"(part_336[(4) + 2]), "=f"(part_336[(4) + 3])
                    : "r"(dn_a_343[0]), "r"(dn_a_343[1]), "r"(dn_a_343[2]), "r"(dn_a_343[3]), "r"(b_337[0]), "r"(b_337[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_346[4];
                int dn_row_347 = lane % 16;
                int dn_unit_348 = 2 * (k_tile_338 % 4) + lane / 16 ^ dn_row_347 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_346[0]), "=r"(dn_a_346[1]), "=r"(dn_a_346[2]), "=r"(dn_a_346[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_338 / 4 * 6144) + (unsigned int)((32 + dn_row_347) * 128) + (unsigned int)(dn_unit_348 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_336[8]), "=f"(part_336[(8) + 1]), "=f"(part_336[(8) + 2]), "=f"(part_336[(8) + 3])
                    : "r"(dn_a_346[0]), "r"(dn_a_346[1]), "r"(dn_a_346[2]), "r"(dn_a_346[3]), "r"(b_337[0]), "r"(b_337[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_349 = warp * 2 + 1;
                int lane_pair_350 = lane % 4;
                unsigned int _act_words_reg_62[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_62[_lr] = _smem_ptr[(1920 + (k_tile_349 * 16 + lane_pair_350 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_63[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_63[_lr] = _smem_ptr[(1920 + (k_tile_349 * 16 + lane_pair_350 * 2) / 2 + 4) + _lr];
                }
                b_337[0] = _act_words_reg_62[0];
                b_337[1] = _act_words_reg_63[0];
                unsigned int dn_a_351[4];
                int dn_row_352 = lane % 16;
                int dn_unit_353 = 2 * (k_tile_349 % 4) + lane / 16 ^ dn_row_352 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_351[0]), "=r"(dn_a_351[1]), "=r"(dn_a_351[2]), "=r"(dn_a_351[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_349 / 4 * 6144) + (unsigned int)(dn_row_352 * 128) + (unsigned int)(dn_unit_353 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_336[0]), "+f"(part_336[1]), "+f"(part_336[2]), "+f"(part_336[3])
                    : "r"(dn_a_351[0]), "r"(dn_a_351[1]), "r"(dn_a_351[2]), "r"(dn_a_351[3]), "r"(b_337[0]), "r"(b_337[1]));
                unsigned int dn_a_354[4];
                int dn_row_355 = lane % 16;
                int dn_unit_356 = 2 * (k_tile_349 % 4) + lane / 16 ^ dn_row_355 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_354[0]), "=r"(dn_a_354[1]), "=r"(dn_a_354[2]), "=r"(dn_a_354[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_349 / 4 * 6144) + (unsigned int)((16 + dn_row_355) * 128) + (unsigned int)(dn_unit_356 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_336[4]), "+f"(part_336[(4) + 1]), "+f"(part_336[(4) + 2]), "+f"(part_336[(4) + 3])
                    : "r"(dn_a_354[0]), "r"(dn_a_354[1]), "r"(dn_a_354[2]), "r"(dn_a_354[3]), "r"(b_337[0]), "r"(b_337[1]));
                unsigned int dn_a_357[4];
                int dn_row_358 = lane % 16;
                int dn_unit_359 = 2 * (k_tile_349 % 4) + lane / 16 ^ dn_row_358 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_357[0]), "=r"(dn_a_357[1]), "=r"(dn_a_357[2]), "=r"(dn_a_357[3])
                    : "r"(ring_addr + 122880 + (unsigned int)(k_tile_349 / 4 * 6144) + (unsigned int)((32 + dn_row_358) * 128) + (unsigned int)(dn_unit_359 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_336[8]), "+f"(part_336[(8) + 1]), "+f"(part_336[(8) + 2]), "+f"(part_336[(8) + 3])
                    : "r"(dn_a_357[0]), "r"(dn_a_357[1]), "r"(dn_a_357[2]), "r"(dn_a_357[3]), "r"(b_337[0]), "r"(b_337[1]));
                #pragma unroll
                for (int m_24 = 0; m_24 < 3; m_24++) {
                    #pragma unroll
                    for (int item_31 = 0; item_31 < 4; item_31++) {
                        float _fma_21 = __fmaf_rn(part_336[m_24 * 4 + item_31], route_335, total_5[m_24 * 4 + item_31]);
                        total_5[m_24 * 4 + item_31] = _fma_21;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 13)) : "memory");
                mbarrier_wait(act_full_addr + 32, 0);
                mbarrier_wait(dn_full_addr + 48, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_360 = route_weights[7];
                float part_361[12];
                unsigned int b_362[2];
                int k_tile_363 = warp * 2;
                int lane_pair_364 = lane % 4;
                unsigned int _act_words_reg_64[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_64[_lr] = _smem_ptr[(2048 + (k_tile_363 * 16 + lane_pair_364 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_65[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_65[_lr] = _smem_ptr[(2048 + (k_tile_363 * 16 + lane_pair_364 * 2) / 2 + 4) + _lr];
                }
                b_362[0] = _act_words_reg_64[0];
                b_362[1] = _act_words_reg_65[0];
                unsigned int dn_a_365[4];
                int dn_row_366 = lane % 16;
                int dn_unit_367 = 2 * (k_tile_363 % 4) + lane / 16 ^ dn_row_366 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_365[0]), "=r"(dn_a_365[1]), "=r"(dn_a_365[2]), "=r"(dn_a_365[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_363 / 4 * 6144) + (unsigned int)(dn_row_366 * 128) + (unsigned int)(dn_unit_367 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_361[0]), "=f"(part_361[1]), "=f"(part_361[2]), "=f"(part_361[3])
                    : "r"(dn_a_365[0]), "r"(dn_a_365[1]), "r"(dn_a_365[2]), "r"(dn_a_365[3]), "r"(b_362[0]), "r"(b_362[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_368[4];
                int dn_row_369 = lane % 16;
                int dn_unit_370 = 2 * (k_tile_363 % 4) + lane / 16 ^ dn_row_369 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_368[0]), "=r"(dn_a_368[1]), "=r"(dn_a_368[2]), "=r"(dn_a_368[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_363 / 4 * 6144) + (unsigned int)((16 + dn_row_369) * 128) + (unsigned int)(dn_unit_370 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_361[4]), "=f"(part_361[(4) + 1]), "=f"(part_361[(4) + 2]), "=f"(part_361[(4) + 3])
                    : "r"(dn_a_368[0]), "r"(dn_a_368[1]), "r"(dn_a_368[2]), "r"(dn_a_368[3]), "r"(b_362[0]), "r"(b_362[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_371[4];
                int dn_row_372 = lane % 16;
                int dn_unit_373 = 2 * (k_tile_363 % 4) + lane / 16 ^ dn_row_372 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_371[0]), "=r"(dn_a_371[1]), "=r"(dn_a_371[2]), "=r"(dn_a_371[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_363 / 4 * 6144) + (unsigned int)((32 + dn_row_372) * 128) + (unsigned int)(dn_unit_373 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_361[8]), "=f"(part_361[(8) + 1]), "=f"(part_361[(8) + 2]), "=f"(part_361[(8) + 3])
                    : "r"(dn_a_371[0]), "r"(dn_a_371[1]), "r"(dn_a_371[2]), "r"(dn_a_371[3]), "r"(b_362[0]), "r"(b_362[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_374 = warp * 2 + 1;
                int lane_pair_375 = lane % 4;
                unsigned int _act_words_reg_66[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_66[_lr] = _smem_ptr[(2048 + (k_tile_374 * 16 + lane_pair_375 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_67[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_67[_lr] = _smem_ptr[(2048 + (k_tile_374 * 16 + lane_pair_375 * 2) / 2 + 4) + _lr];
                }
                b_362[0] = _act_words_reg_66[0];
                b_362[1] = _act_words_reg_67[0];
                unsigned int dn_a_376[4];
                int dn_row_377 = lane % 16;
                int dn_unit_378 = 2 * (k_tile_374 % 4) + lane / 16 ^ dn_row_377 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_376[0]), "=r"(dn_a_376[1]), "=r"(dn_a_376[2]), "=r"(dn_a_376[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_374 / 4 * 6144) + (unsigned int)(dn_row_377 * 128) + (unsigned int)(dn_unit_378 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_361[0]), "+f"(part_361[1]), "+f"(part_361[2]), "+f"(part_361[3])
                    : "r"(dn_a_376[0]), "r"(dn_a_376[1]), "r"(dn_a_376[2]), "r"(dn_a_376[3]), "r"(b_362[0]), "r"(b_362[1]));
                unsigned int dn_a_379[4];
                int dn_row_380 = lane % 16;
                int dn_unit_381 = 2 * (k_tile_374 % 4) + lane / 16 ^ dn_row_380 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_379[0]), "=r"(dn_a_379[1]), "=r"(dn_a_379[2]), "=r"(dn_a_379[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_374 / 4 * 6144) + (unsigned int)((16 + dn_row_380) * 128) + (unsigned int)(dn_unit_381 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_361[4]), "+f"(part_361[(4) + 1]), "+f"(part_361[(4) + 2]), "+f"(part_361[(4) + 3])
                    : "r"(dn_a_379[0]), "r"(dn_a_379[1]), "r"(dn_a_379[2]), "r"(dn_a_379[3]), "r"(b_362[0]), "r"(b_362[1]));
                unsigned int dn_a_382[4];
                int dn_row_383 = lane % 16;
                int dn_unit_384 = 2 * (k_tile_374 % 4) + lane / 16 ^ dn_row_383 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_382[0]), "=r"(dn_a_382[1]), "=r"(dn_a_382[2]), "=r"(dn_a_382[3])
                    : "r"(ring_addr + 147456 + (unsigned int)(k_tile_374 / 4 * 6144) + (unsigned int)((32 + dn_row_383) * 128) + (unsigned int)(dn_unit_384 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_361[8]), "+f"(part_361[(8) + 1]), "+f"(part_361[(8) + 2]), "+f"(part_361[(8) + 3])
                    : "r"(dn_a_382[0]), "r"(dn_a_382[1]), "r"(dn_a_382[2]), "r"(dn_a_382[3]), "r"(b_362[0]), "r"(b_362[1]));
                #pragma unroll
                for (int m_25 = 0; m_25 < 3; m_25++) {
                    #pragma unroll
                    for (int item_32 = 0; item_32 < 4; item_32++) {
                        float _fma_22 = __fmaf_rn(part_361[m_25 * 4 + item_32], route_360, total_5[m_25 * 4 + item_32]);
                        total_5[m_25 * 4 + item_32] = _fma_22;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 14)) : "memory");
                mbarrier_wait(act_full_addr + 32, 0);
                mbarrier_wait(dn_full_addr + 56, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float route_385 = route_weights[7];
                float part_386[12];
                unsigned int b_387[2];
                int k_tile_388 = warp * 2;
                int lane_pair_389 = lane % 4;
                unsigned int _act_words_reg_68[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_68[_lr] = _smem_ptr[(2176 + (k_tile_388 * 16 + lane_pair_389 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_69[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_69[_lr] = _smem_ptr[(2176 + (k_tile_388 * 16 + lane_pair_389 * 2) / 2 + 4) + _lr];
                }
                b_387[0] = _act_words_reg_68[0];
                b_387[1] = _act_words_reg_69[0];
                unsigned int dn_a_390[4];
                int dn_row_391 = lane % 16;
                int dn_unit_392 = 2 * (k_tile_388 % 4) + lane / 16 ^ dn_row_391 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_390[0]), "=r"(dn_a_390[1]), "=r"(dn_a_390[2]), "=r"(dn_a_390[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_388 / 4 * 6144) + (unsigned int)(dn_row_391 * 128) + (unsigned int)(dn_unit_392 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_386[0]), "=f"(part_386[1]), "=f"(part_386[2]), "=f"(part_386[3])
                    : "r"(dn_a_390[0]), "r"(dn_a_390[1]), "r"(dn_a_390[2]), "r"(dn_a_390[3]), "r"(b_387[0]), "r"(b_387[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_393[4];
                int dn_row_394 = lane % 16;
                int dn_unit_395 = 2 * (k_tile_388 % 4) + lane / 16 ^ dn_row_394 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_393[0]), "=r"(dn_a_393[1]), "=r"(dn_a_393[2]), "=r"(dn_a_393[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_388 / 4 * 6144) + (unsigned int)((16 + dn_row_394) * 128) + (unsigned int)(dn_unit_395 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_386[4]), "=f"(part_386[(4) + 1]), "=f"(part_386[(4) + 2]), "=f"(part_386[(4) + 3])
                    : "r"(dn_a_393[0]), "r"(dn_a_393[1]), "r"(dn_a_393[2]), "r"(dn_a_393[3]), "r"(b_387[0]), "r"(b_387[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int dn_a_396[4];
                int dn_row_397 = lane % 16;
                int dn_unit_398 = 2 * (k_tile_388 % 4) + lane / 16 ^ dn_row_397 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_396[0]), "=r"(dn_a_396[1]), "=r"(dn_a_396[2]), "=r"(dn_a_396[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_388 / 4 * 6144) + (unsigned int)((32 + dn_row_397) * 128) + (unsigned int)(dn_unit_398 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_386[8]), "=f"(part_386[(8) + 1]), "=f"(part_386[(8) + 2]), "=f"(part_386[(8) + 3])
                    : "r"(dn_a_396[0]), "r"(dn_a_396[1]), "r"(dn_a_396[2]), "r"(dn_a_396[3]), "r"(b_387[0]), "r"(b_387[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                int k_tile_399 = warp * 2 + 1;
                int lane_pair_400 = lane % 4;
                unsigned int _act_words_reg_70[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_70[_lr] = _smem_ptr[(2176 + (k_tile_399 * 16 + lane_pair_400 * 2) / 2) + _lr];
                }
                unsigned int _act_words_reg_71[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_71[_lr] = _smem_ptr[(2176 + (k_tile_399 * 16 + lane_pair_400 * 2) / 2 + 4) + _lr];
                }
                b_387[0] = _act_words_reg_70[0];
                b_387[1] = _act_words_reg_71[0];
                unsigned int dn_a_401[4];
                int dn_row_402 = lane % 16;
                int dn_unit_403 = 2 * (k_tile_399 % 4) + lane / 16 ^ dn_row_402 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_401[0]), "=r"(dn_a_401[1]), "=r"(dn_a_401[2]), "=r"(dn_a_401[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_399 / 4 * 6144) + (unsigned int)(dn_row_402 * 128) + (unsigned int)(dn_unit_403 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_386[0]), "+f"(part_386[1]), "+f"(part_386[2]), "+f"(part_386[3])
                    : "r"(dn_a_401[0]), "r"(dn_a_401[1]), "r"(dn_a_401[2]), "r"(dn_a_401[3]), "r"(b_387[0]), "r"(b_387[1]));
                unsigned int dn_a_404[4];
                int dn_row_405 = lane % 16;
                int dn_unit_406 = 2 * (k_tile_399 % 4) + lane / 16 ^ dn_row_405 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_404[0]), "=r"(dn_a_404[1]), "=r"(dn_a_404[2]), "=r"(dn_a_404[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_399 / 4 * 6144) + (unsigned int)((16 + dn_row_405) * 128) + (unsigned int)(dn_unit_406 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_386[4]), "+f"(part_386[(4) + 1]), "+f"(part_386[(4) + 2]), "+f"(part_386[(4) + 3])
                    : "r"(dn_a_404[0]), "r"(dn_a_404[1]), "r"(dn_a_404[2]), "r"(dn_a_404[3]), "r"(b_387[0]), "r"(b_387[1]));
                unsigned int dn_a_407[4];
                int dn_row_408 = lane % 16;
                int dn_unit_409 = 2 * (k_tile_399 % 4) + lane / 16 ^ dn_row_408 % 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(dn_a_407[0]), "=r"(dn_a_407[1]), "=r"(dn_a_407[2]), "=r"(dn_a_407[3])
                    : "r"(ring_addr + 172032 + (unsigned int)(k_tile_399 / 4 * 6144) + (unsigned int)((32 + dn_row_408) * 128) + (unsigned int)(dn_unit_409 * 16))
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part_386[8]), "+f"(part_386[(8) + 1]), "+f"(part_386[(8) + 2]), "+f"(part_386[(8) + 3])
                    : "r"(dn_a_407[0]), "r"(dn_a_407[1]), "r"(dn_a_407[2]), "r"(dn_a_407[3]), "r"(b_387[0]), "r"(b_387[1]));
                #pragma unroll
                for (int m_26 = 0; m_26 < 3; m_26++) {
                    #pragma unroll
                    for (int item_33 = 0; item_33 < 4; item_33++) {
                        float _fma_23 = __fmaf_rn(part_386[m_26 * 4 + item_33], route_385, total_5[m_26 * 4 + item_33]);
                        total_5[m_26 * 4 + item_33] = _fma_23;
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7 + 15)) : "memory");
                int group_410 = lane / 4;
                if (lane % 4 == 0) {
                    #pragma unroll
                    for (int m_27 = 0; m_27 < 3; m_27++) {
                        scratch[warp * 49 + m_27 * 16 + group_410] = total_5[m_27 * 4];
                        scratch[warp * 49 + m_27 * 16 + group_410 + 8] = total_5[m_27 * 4 + 2];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    float total_0_6 = scratch[tid];
                    #pragma unroll
                    for (int warp_12 = 1; warp_12 < 8; warp_12++) {
                        total_0_6 = total_0_6 + scratch[warp_12 * 49 + tid];
                    }
                    float value = total_0_6;
                    __nv_bfloat16 _cvt_bf16_8 = __float2bfloat16(value);
                    local_o[tid] = _cvt_bf16_8;
                    LocalO[bid * 48 + tid] = value;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 23)) : "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_6 = atomicAdd(Flags + (432 + bid), 1);
                    }
                }
                int packed_peer = lane % 4;
                int chunk = lane / 4;
                unsigned int group_mask = 286331153 << lane % 4;
                unsigned int tag_high = (128 | epoch + 1 & 127) << 24;
                if (warp == 0) {
                    int message_offset = (int)(epoch % 2) * 16384 + bid * 128 + chunk * 16;
                    if (packed_peer < 3) {
                        int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                        int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                        unsigned int _local_o_words_reg_0[3];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 3; _lr++)
                                _local_o_words_reg_0[_lr] = _smem_ptr[(chunk * 3) + _lr];
                        }
                        unsigned int outgoing[4];
                        outgoing[0] = _local_o_words_reg_0[0] & 16777215 | tag_high;
                        outgoing[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high;
                        outgoing[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high;
                        outgoing[3] = _local_o_words_reg_0[2] >> 8 | tag_high;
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
                        __syncwarp(group_mask);
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base + (unsigned long long)(message_offset + source_slot * 32768))), "r"((outgoing)[0]), "r"((outgoing)[1]), "r"((outgoing)[2]), "r"((outgoing)[3]) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 24)) : "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 25)) : "memory");
                if (warp == 0 && lane < 12) {
                    float sums[4];
                    #pragma unroll
                    for (int word = 0; word < 4; word++) {
                        sums[word] = 0.0f;
                    }
                    #pragma unroll
                    for (int physical = 0; physical < 4; physical++) {
                        int slot_0_2 = ((physical < peer_rank) ? physical : physical - 1);
                        unsigned int packed_2[2];
                        if (physical == peer_rank) {
                            unsigned int _local_o_words_reg_1[2];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _local_o_words_reg_1[_lr] = _smem_ptr[(lane * 2) + _lr];
                            }
                            packed_2[0] = _local_o_words_reg_1[0];
                            packed_2[1] = _local_o_words_reg_1[1];
                        } else {
                            unsigned int _received_words_reg_0[2];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 2; _lr++)
                                    _received_words_reg_0[_lr] = _smem_ptr[(slot_0_2 * 24 + lane * 2) + _lr];
                            }
                            packed_2[0] = _received_words_reg_0[0];
                            packed_2[1] = _received_words_reg_0[1];
                        }
                        float packed_2_f32[4];
                        #pragma unroll
                        for (int _pair = 0; _pair < 2; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&packed_2_f32[_pair * 2])[0]), "=f"((&packed_2_f32[_pair * 2])[1])
                                : "r"(packed_2[_pair]));
                        }
                        #pragma unroll
                        for (int word_1 = 0; word_1 < 4; word_1++) {
                            sums[word_1] = sums[word_1] + packed_2_f32[word_1];
                        }
                    }
                    unsigned int reduced_pair[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                        reduced_pair[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)(lane * 8)), "r"(reduced_pair[0]), "r"(reduced_pair[1]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    Final[bid * 48 + tid] = (float)local_o[tid] + (float)residual[tid];
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_7 = atomicAdd(Flags + (576 + bid), 1);
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 26)) : "memory");
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            if (warp == 9) {
                if (elect_sync()) {
                    unsigned int _atomic_old_0 = atomicAdd(FullEpoch, 1);
                    unsigned int ticket = _atomic_old_0;
                    epoch_slot[0] = ticket / 144;
                }
            }
            if (bid < 128) {
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(ring_full_addr, 24576);
                        cp_async_bulk_gmem2smem(ring_bf16_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(RouterWeight) + ((unsigned long long)(bid * 2 * 6144) * (unsigned long long)2)), 24576, ring_full_addr);
                        mbarrier_arrive_expect_tx(dn_full_addr + 48, 24576);
                        cp_async_bulk_gmem2smem(ring_addr + 147456, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedDown) + ((unsigned long long)((unsigned long long)(bid * 2) * 24576) * (unsigned long long)1)), 24576, dn_full_addr + 48);
                        mbarrier_arrive_expect_tx(dn_full_addr + 56, 24576);
                        cp_async_bulk_gmem2smem(ring_addr + 172032, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedDown) + ((unsigned long long)((unsigned long long)(bid * 2 + 1) * 24576) * (unsigned long long)1)), 24576, dn_full_addr + 56);
                        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(reinterpret_cast<uint8_t*>(ExpertMaps) + 0)) : "memory");
                        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(reinterpret_cast<uint8_t*>(ExpertMaps) + 128)) : "memory");
                    }
                }
            } else {
                #pragma unroll
                for (int page_4 = 0; page_4 < 4; page_4++) {
                    int slot_4 = page_4 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_4) * 8, page_4 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0) : "l"(SharedUp + (unsigned long long)(((bid - 128) * 24 + page_4) * 32768)), "r"(32768), "r"(32768));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_4) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_4 * 32768)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedUp) + ((unsigned long long)(((bid - 128) * 24 + page_4) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_4) * 8), "l"(l2_range_policy_0) : "memory");
                        }
                    }
                }
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            if (warp == 8) {
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(x_full_addr, 12288);
                    cp_async_bulk_gmem2smem(norm_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)0 * (unsigned long long)2)), 12288, x_full_addr);
                }
            }
            if (bid < 128) {
                int lane_1 = tid - 256;
                if (lane_1 < 6) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_1 * 16)), "l"(X + (bid * 48 + lane_1 * 8)));
                }
                asm volatile("cp.async.commit_group;");
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            if (bid >= 128) {
                #pragma unroll 1
                for (int page_5 = 4; page_5 < 24; page_5++) {
                    int slot_5 = page_5 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_5) * 8, page_5 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0_1;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_1) : "l"(SharedUp + (unsigned long long)(((bid - 128) * 24 + page_5) * 32768)), "r"(32768), "r"(32768));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_5) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_5 * 32768)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedUp) + ((unsigned long long)(((bid - 128) * 24 + page_5) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_5) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
            } else {
                int lane_2 = tid - 256;
                if (warp == 9) {
                    if (elect_sync()) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 7))), "r"(static_cast<unsigned int>(epoch_1 + 1)) : "memory");
                    }
                }
                asm volatile("cp.async.wait_group 0;");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                mbarrier_wait(route_full_addr, 0);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 1)) : "memory");
                int expert = route_ids[bid / 16];
                int row16_1 = bid % 16;
                #pragma unroll 1
                for (int page_6 = 0; page_6 < 24; page_6++) {
                    int span = page_6 / 12;
                    int slot_6 = (1 + page_6) % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_6) * 8, (1 + page_6) / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_6) * 8, 32768);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + (unsigned int)(slot_6 * 32768)), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 0), "r"(0), "r"(expert * 1024 + (span * 16 + row16_1) * 16), "r"((page_6 - span * 12) * 8),
                                   "r"(ring_full_addr + (slot_6) * 8), "l"(0x12F0000000000000ULL) : "memory");
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + (unsigned int)(slot_6 * 32768) + 16384), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 0), "r"(0), "r"(expert * 1024 + 512 + (span * 16 + row16_1) * 16), "r"((page_6 - span * 12) * 8),
                                   "r"(ring_full_addr + (slot_6) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 2)) : "memory");
                mbarrier_wait(routes_full_addr, 0);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 3)) : "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr, 0);
                        mbarrier_arrive_expect_tx(dn_full_addr, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(ring_addr), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[0] * 6144 + bid * 48), "r"(0),
                               "r"(dn_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4)) : "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr, 0);
                        mbarrier_wait(ring_empty_addr + 8, 1);
                        mbarrier_arrive_expect_tx(dn_full_addr + 8, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(ring_addr + 24576), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[0] * 6144 + bid * 48), "r"(4),
                               "r"(dn_full_addr + 8), "l"(0x12F0000000000000ULL) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 1)) : "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + 8, 1);
                        mbarrier_wait(ring_empty_addr + 16, 1);
                        mbarrier_arrive_expect_tx(dn_full_addr + 16, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(ring_addr + 49152), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[1] * 6144 + bid * 48), "r"(0),
                               "r"(dn_full_addr + 16), "l"(0x12F0000000000000ULL) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 2)) : "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + 16, 1);
                        mbarrier_arrive_expect_tx(dn_full_addr + 24, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(ring_addr + 73728), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[1] * 6144 + bid * 48), "r"(4),
                               "r"(dn_full_addr + 24), "l"(0x12F0000000000000ULL) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 3)) : "memory");
                mbarrier_wait(up_published_addr, 0);
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + 24, 1);
                        mbarrier_arrive_expect_tx(dn_full_addr + 32, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(ring_addr + 98304), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[2] * 6144 + bid * 48), "r"(0),
                               "r"(dn_full_addr + 32), "l"(0x12F0000000000000ULL) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 4)) : "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + 24, 1);
                        mbarrier_arrive_expect_tx(dn_full_addr + 40, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(ring_addr + 122880), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[2] * 6144 + bid * 48), "r"(4),
                               "r"(dn_full_addr + 40), "l"(0x12F0000000000000ULL) : "memory");
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 5)) : "memory");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 20)) : "memory");
                if (warp == 8) {
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 48, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 48, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 147456), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[3] * 6144 + bid * 48), "r"(0),
                                   "r"(dn_full_addr + 48), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 6)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 56, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 56, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 172032), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[3] * 6144 + bid * 48), "r"(4),
                                   "r"(dn_full_addr + 56), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 7)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[4] * 6144 + bid * 48), "r"(0),
                                   "r"(dn_full_addr), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 8)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 8, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 8, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 24576), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[4] * 6144 + bid * 48), "r"(4),
                                   "r"(dn_full_addr + 8), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 9)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 16, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 16, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 49152), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[5] * 6144 + bid * 48), "r"(0),
                                   "r"(dn_full_addr + 16), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 10)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 24, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 24, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 73728), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[5] * 6144 + bid * 48), "r"(4),
                                   "r"(dn_full_addr + 24), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 11)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 32, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 32, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 98304), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[6] * 6144 + bid * 48), "r"(0),
                                   "r"(dn_full_addr + 32), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 12)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 40, 0);
                            mbarrier_arrive_expect_tx(dn_full_addr + 40, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 122880), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[6] * 6144 + bid * 48), "r"(4),
                                   "r"(dn_full_addr + 40), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 13)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 48, 1);
                            mbarrier_arrive_expect_tx(dn_full_addr + 48, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 147456), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[7] * 6144 + bid * 48), "r"(0),
                                   "r"(dn_full_addr + 48), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 14)) : "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(dn_empty_addr + 56, 1);
                            mbarrier_arrive_expect_tx(dn_full_addr + 56, 24576);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(ring_addr + 172032), "l"(reinterpret_cast<uint8_t*>(ExpertMaps) + 128), "r"(0), "r"(route_ids[7] * 6144 + bid * 48), "r"(4),
                                   "r"(dn_full_addr + 56), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4 + 15)) : "memory");
                }
                if (warp == 9) {
                    int owned_1 = (int)(lane < 16);
                    int _min_0 = ((lane) < (15) ? (lane) : (15));
                    int index = 272 + _min_0;
                    #pragma unroll 1
                    for (int poll = 0; poll < 1; poll += 0) {
                        int satisfied = 1;
                        if (owned_1 != 0) {
                            uint32_t _relaxed_ld_0;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Flags + index) : "memory");
                            unsigned int observed = _relaxed_ld_0;
                            satisfied = (int)(observed >= epoch_1 + 1);
                        }
                        int _vote_0 = __all_sync(0xFFFFFFFF, satisfied != 0);
                        if (_vote_0 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + (unsigned int)(lane * 16)), "l"(Activation + (lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 512 + (unsigned int)(lane * 16)), "l"(Activation + (256 + lane * 8)));
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 0;");
                    mbarrier_arrive(act_full_addr);
                }
                if (warp == 10) {
                    int owned_2 = (int)(lane < 32);
                    int _min_1 = ((lane) < (31) ? (lane) : (31));
                    int index_1 = 144 + _min_1;
                    #pragma unroll 1
                    for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                        int satisfied_1 = 1;
                        if (owned_2 != 0) {
                            uint32_t _relaxed_ld_1;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Flags + index_1) : "memory");
                            unsigned int observed_1 = _relaxed_ld_1;
                            satisfied_1 = (int)(observed_1 >= epoch_1 + 1);
                        }
                        int _vote_1 = __all_sync(0xFFFFFFFF, satisfied_1 != 0);
                        if (_vote_1 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 1024 + (unsigned int)(lane * 16)), "l"(Activation + (512 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 1024 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (768 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 2048 + (unsigned int)(lane * 16)), "l"(Activation + (1024 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 2048 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (1280 + lane * 8)));
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 0;");
                    mbarrier_arrive(act_full_addr + 8);
                }
                if (warp == 11) {
                    int owned_3 = (int)(lane < 32);
                    int _min_2 = ((lane) < (31) ? (lane) : (31));
                    int index_2 = 176 + _min_2;
                    #pragma unroll 1
                    for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                        int satisfied_2 = 1;
                        if (owned_3 != 0) {
                            uint32_t _relaxed_ld_2;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Flags + index_2) : "memory");
                            unsigned int observed_2 = _relaxed_ld_2;
                            satisfied_2 = (int)(observed_2 >= epoch_1 + 1);
                        }
                        int _vote_2 = __all_sync(0xFFFFFFFF, satisfied_2 != 0);
                        if (_vote_2 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 3072 + (unsigned int)(lane * 16)), "l"(Activation + (1536 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 3072 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (1792 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 4096 + (unsigned int)(lane * 16)), "l"(Activation + (2048 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 4096 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (2304 + lane * 8)));
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 0;");
                    mbarrier_arrive(act_full_addr + 16);
                }
                if (warp == 9) {
                    int owned_4 = (int)(lane < 32);
                    int _min_3 = ((lane) < (31) ? (lane) : (31));
                    int index_3 = 208 + _min_3;
                    #pragma unroll 1
                    for (int poll_3 = 0; poll_3 < 1; poll_3 += 0) {
                        int satisfied_3 = 1;
                        if (owned_4 != 0) {
                            uint32_t _relaxed_ld_3;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_3) : "l"(Flags + index_3) : "memory");
                            unsigned int observed_3 = _relaxed_ld_3;
                            satisfied_3 = (int)(observed_3 >= epoch_1 + 1);
                        }
                        int _vote_3 = __all_sync(0xFFFFFFFF, satisfied_3 != 0);
                        if (_vote_3 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 5120 + (unsigned int)(lane * 16)), "l"(Activation + (2560 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 5120 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (2816 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 6144 + (unsigned int)(lane * 16)), "l"(Activation + (3072 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 6144 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (3328 + lane * 8)));
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 0;");
                    mbarrier_arrive(act_full_addr + 24);
                }
                if (warp == 10) {
                    int owned_5 = (int)(lane < 32);
                    int _min_4 = ((lane) < (31) ? (lane) : (31));
                    int index_4 = 240 + _min_4;
                    #pragma unroll 1
                    for (int poll_4 = 0; poll_4 < 1; poll_4 += 0) {
                        int satisfied_4 = 1;
                        if (owned_5 != 0) {
                            uint32_t _relaxed_ld_4;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_4) : "l"(Flags + index_4) : "memory");
                            unsigned int observed_4 = _relaxed_ld_4;
                            satisfied_4 = (int)(observed_4 >= epoch_1 + 1);
                        }
                        int _vote_4 = __all_sync(0xFFFFFFFF, satisfied_4 != 0);
                        if (_vote_4 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 7168 + (unsigned int)(lane * 16)), "l"(Activation + (3584 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 7168 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (3840 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 8192 + (unsigned int)(lane * 16)), "l"(Activation + (4096 + lane * 8)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(act_words_addr + 8192 + 512 + (unsigned int)(lane * 16)), "l"(Activation + (4352 + lane * 8)));
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 0;");
                    mbarrier_arrive(act_full_addr + 32);
                }
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 21)) : "memory");
                if (warp == 8) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_1 = atomicAdd(Flags + (288 + bid), 1);
                    }
                }
                int chunk_1 = lane_2 % 8;
                int packet = lane_2 / 8;
                unsigned int tag8 = 128 | epoch_1 + 1 & 127;
                if (packet < 3) {
                    int offset = (int)(epoch_1 % 2) * 16384 + bid * 128 + packet * 32768 + chunk_1 * 16;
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
                    unsigned int spins = 0;
                    for (int poll_5 = 0; poll_5 < 1; poll_5 += 0) {
                        uint32_t _sysv_ld_0[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_1 + (unsigned long long)offset)) : "memory");
                        int ready = (int)(_sysv_ld_0[0] >> 24 == tag8 && _sysv_ld_0[1] >> 24 == tag8 && _sysv_ld_0[2] >> 24 == tag8 && _sysv_ld_0[3] >> 24 == tag8);
                        spins = spins + 1;
                        if (chunk_1 == 0 && (ready != 0 || spins == 1048576)) {
                            unsigned int seen = ((ready != 0) ? epoch_1 + 1 : _sysv_ld_0[0] >> 24);
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + packet))), "r"(static_cast<unsigned int>(seen)) : "memory");
                        }
                        if (ready != 0) {
                            int word_2 = packet * 24 + chunk_1 * 3;
                            received_words[word_2] = _sysv_ld_0[0] & 16777215 | _sysv_ld_0[1] << 24;
                            received_words[word_2 + 1] = _sysv_ld_0[1] >> 8 & 65535 | _sysv_ld_0[2] << 16;
                            received_words[word_2 + 2] = _sysv_ld_0[2] >> 16 & 255 | _sysv_ld_0[3] << 8;
                            break;
                        }
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 22)) : "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 20 + 8 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 23)) : "memory");
            }
        }
    }

    // Cleanup
}

} // extern "C"

