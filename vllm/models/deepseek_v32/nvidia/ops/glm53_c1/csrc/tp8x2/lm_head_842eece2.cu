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
#define SMEM_SCRATCH_STAGE_BYTES 1024
#define SMEM_SCRATCH_STRIDE 1024
#define SMEM_SCRATCH_I32_OFF 1024
#define SMEM_SCRATCH_I32_STAGE_BYTES 1024
#define SMEM_SCRATCH_I32_STRIDE 1024
#define SMEM_TICKET_SLOT_OFF 2048
#define SMEM_TICKET_SLOT_STAGE_BYTES 4
#define SMEM_TICKET_SLOT_STRIDE 4
#define SMEM_PARTIALS_OFF 3072
#define SMEM_PARTIALS_STAGE_BYTES 21504
#define SMEM_PARTIALS_STRIDE 21504
#define SMEM_NORM_OFF 24576
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 24576
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_RING_OFF 74752
#define SMEM_RING_STAGE_BYTES 147456
#define SMEM_RING_STRIDE 147456
#define SMEM_RING_U32_OFF 74752
#define SMEM_RING_U32_STAGE_BYTES 147456
#define SMEM_RING_U32_STRIDE 147456
#define SMEM_PAGE_IDS_OFF 2304
#define SMEM_PAGE_IDS_STAGE_BYTES 224
#define SMEM_PAGE_IDS_STRIDE 224
#define SMEM_HNORM_OFF 36864
#define SMEM_HNORM_STAGE_BYTES 12288
#define SMEM_HNORM_STRIDE 12288
#define SMEM_HNORM_WORDS_OFF 36864
#define SMEM_HNORM_WORDS_STAGE_BYTES 12288
#define SMEM_HNORM_WORDS_STRIDE 12288
#define SMEM_HTDS_SCRATCH_OFF 9216
#define SMEM_HTDS_SCRATCH_STAGE_BYTES 1536
#define SMEM_HTDS_SCRATCH_STRIDE 1536
#define SMEM_HTDS_LOCAL_OFF 11264
#define SMEM_HTDS_LOCAL_STAGE_BYTES 96
#define SMEM_HTDS_LOCAL_STRIDE 96
#define SMEM_HTDS_LOCAL_WORDS_OFF 11264
#define SMEM_HTDS_LOCAL_WORDS_STAGE_BYTES 96
#define SMEM_HTDS_LOCAL_WORDS_STRIDE 96
#define SMEM_TOTAL 222208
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
kernel_glm53_lm_head_top1(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ NormWeight, uint8_t* __restrict__ LmHead, float* __restrict__ Logits, unsigned int* __restrict__ Partials, unsigned int* __restrict__ RankRecord, unsigned int* __restrict__ Winner, unsigned int* __restrict__ Done, __nv_bfloat16* __restrict__ NormRows, int* __restrict__ Tokens, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7, float* __restrict__ HtdsTable, uint8_t* __restrict__ HtdsPages, float* __restrict__ HtdsGamma, __nv_bfloat16* __restrict__ HtdsOut, int* __restrict__ DutyAccept, int* __restrict__ DutyCatchupTokens, int* __restrict__ DutyPosition, int* __restrict__ DutyTokenIds, float* __restrict__ DutyRope, float* __restrict__ DutyFreq, int* __restrict__ DutyPosition0, int* __restrict__ DutyPosition1)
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
    #define ticket_full_addr (mbar_base + 72)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    float* scratch = reinterpret_cast<float*>(smem_raw + 1024);
    const int scratch_addr = smem + 1024;
    int* scratch_i32 = reinterpret_cast<int*>(smem_raw + 1024);
    const int scratch_i32_addr = smem + 1024;
    unsigned int* ticket_slot = reinterpret_cast<unsigned int*>(smem_raw + 2048);
    const int ticket_slot_addr = smem + 2048;
    float* partials = reinterpret_cast<float*>(smem_raw + 3072);
    const int partials_addr = smem + 3072;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    const int norm_addr = smem + 24576;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 24576);
    const int norm_words_addr = smem + 24576;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 74752);
    const int ring_addr = smem + 74752;
    unsigned int* ring_u32 = reinterpret_cast<unsigned int*>(smem_raw + 74752);
    const int ring_u32_addr = smem + 74752;
    int* page_ids = reinterpret_cast<int*>(smem_raw + 2304);
    const int page_ids_addr = smem + 2304;
    __nv_bfloat16* hnorm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 36864);
    const int hnorm_addr = smem + 36864;
    unsigned int* hnorm_words = reinterpret_cast<unsigned int*>(smem_raw + 36864);
    const int hnorm_words_addr = smem + 36864;
    float* htds_scratch = reinterpret_cast<float*>(smem_raw + 9216);
    const int htds_scratch_addr = smem + 9216;
    __nv_bfloat16* htds_local = reinterpret_cast<__nv_bfloat16*>(smem_raw + 11264);
    const int htds_local_addr = smem + 11264;
    unsigned int* htds_local_words = reinterpret_cast<unsigned int*>(smem_raw + 11264);
    const int htds_local_words_addr = smem + 11264;

    // Mbarrier init (4 pipeline groups, 0 ordered-sequence groups, 10 barriers)
    // Mbarriers at smem_raw[0..80)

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
            // ticket_full: 1 barriers, init_count=1
            mbarrier_init(smem + 72, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            unsigned int raw_gamma[4];
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(NormWeight + tid * 8);
                uint4* _vdst_0 = reinterpret_cast<uint4*>(&raw_gamma[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_0[_blk] = _vptr_0[_blk];
                }
            }
            unsigned int raw_gamma_0[4];
            {
                const uint4* _vptr_1 = reinterpret_cast<const uint4*>(NormWeight + 2048 + tid * 8);
                uint4* _vdst_1 = reinterpret_cast<uint4*>(&raw_gamma_0[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_1[_blk] = _vptr_1[_blk];
                }
            }
            unsigned int raw_gamma_1[4];
            {
                const uint4* _vptr_2 = reinterpret_cast<const uint4*>(NormWeight + 4096 + tid * 8);
                uint4* _vdst_2 = reinterpret_cast<uint4*>(&raw_gamma_1[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_2[_blk] = _vptr_2[_blk];
                }
            }
            float _vec_load_0[8];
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
                    : "=r"(_ldv8_3_0), "=r"(_ldv8_3_1), "=r"(_ldv8_3_2), "=r"(_ldv8_3_3), "=r"(_ldv8_3_4), "=r"(_ldv8_3_5), "=r"(_ldv8_3_6), "=r"(_ldv8_3_7) : "l"((const void*)(HtdsGamma + (tid * 8))) : "memory");
                _vec_load_0[0 + 0] = __uint_as_float(_ldv8_3_0);
                _vec_load_0[0 + 1] = __uint_as_float(_ldv8_3_1);
                _vec_load_0[0 + 2] = __uint_as_float(_ldv8_3_2);
                _vec_load_0[0 + 3] = __uint_as_float(_ldv8_3_3);
                _vec_load_0[0 + 4] = __uint_as_float(_ldv8_3_4);
                _vec_load_0[0 + 5] = __uint_as_float(_ldv8_3_5);
                _vec_load_0[0 + 6] = __uint_as_float(_ldv8_3_6);
                _vec_load_0[0 + 7] = __uint_as_float(_ldv8_3_7);
            }
            float _vec_load_1[8];
            {
                unsigned _ldv8_4_0;
                unsigned _ldv8_4_1;
                unsigned _ldv8_4_2;
                unsigned _ldv8_4_3;
                unsigned _ldv8_4_4;
                unsigned _ldv8_4_5;
                unsigned _ldv8_4_6;
                unsigned _ldv8_4_7;
                asm volatile(
                    "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                    : "=r"(_ldv8_4_0), "=r"(_ldv8_4_1), "=r"(_ldv8_4_2), "=r"(_ldv8_4_3), "=r"(_ldv8_4_4), "=r"(_ldv8_4_5), "=r"(_ldv8_4_6), "=r"(_ldv8_4_7) : "l"((const void*)(HtdsGamma + (2048 + tid * 8))) : "memory");
                _vec_load_1[0 + 0] = __uint_as_float(_ldv8_4_0);
                _vec_load_1[0 + 1] = __uint_as_float(_ldv8_4_1);
                _vec_load_1[0 + 2] = __uint_as_float(_ldv8_4_2);
                _vec_load_1[0 + 3] = __uint_as_float(_ldv8_4_3);
                _vec_load_1[0 + 4] = __uint_as_float(_ldv8_4_4);
                _vec_load_1[0 + 5] = __uint_as_float(_ldv8_4_5);
                _vec_load_1[0 + 6] = __uint_as_float(_ldv8_4_6);
                _vec_load_1[0 + 7] = __uint_as_float(_ldv8_4_7);
            }
            float _vec_load_2[8];
            {
                unsigned _ldv8_5_0;
                unsigned _ldv8_5_1;
                unsigned _ldv8_5_2;
                unsigned _ldv8_5_3;
                unsigned _ldv8_5_4;
                unsigned _ldv8_5_5;
                unsigned _ldv8_5_6;
                unsigned _ldv8_5_7;
                asm volatile(
                    "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                    : "=r"(_ldv8_5_0), "=r"(_ldv8_5_1), "=r"(_ldv8_5_2), "=r"(_ldv8_5_3), "=r"(_ldv8_5_4), "=r"(_ldv8_5_5), "=r"(_ldv8_5_6), "=r"(_ldv8_5_7) : "l"((const void*)(HtdsGamma + (4096 + tid * 8))) : "memory");
                _vec_load_2[0 + 0] = __uint_as_float(_ldv8_5_0);
                _vec_load_2[0 + 1] = __uint_as_float(_ldv8_5_1);
                _vec_load_2[0 + 2] = __uint_as_float(_ldv8_5_2);
                _vec_load_2[0 + 3] = __uint_as_float(_ldv8_5_3);
                _vec_load_2[0 + 4] = __uint_as_float(_ldv8_5_4);
                _vec_load_2[0 + 5] = __uint_as_float(_ldv8_5_5);
                _vec_load_2[0 + 6] = __uint_as_float(_ldv8_5_6);
                _vec_load_2[0 + 7] = __uint_as_float(_ldv8_5_7);
            }
            asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
            unsigned int launch_ticket = 0;
            if (tid == 0) {
                unsigned int _atomic_old_2 = atomicAdd(Done, 1);
                launch_ticket = _atomic_old_2;
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            }
            unsigned int x_raw[12];
            {
                const uint4* _vptr_6 = reinterpret_cast<const uint4*>(X + tid * 8);
                uint4* _vdst_6 = reinterpret_cast<uint4*>(&x_raw[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_6[_blk] = _vptr_6[_blk];
                }
            }
            {
                const uint4* _vptr_7 = reinterpret_cast<const uint4*>(X + 2048 + tid * 8);
                uint4* _vdst_7 = reinterpret_cast<uint4*>(&x_raw[4]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_7[_blk] = _vptr_7[_blk];
                }
            }
            {
                const uint4* _vptr_8 = reinterpret_cast<const uint4*>(X + 4096 + tid * 8);
                uint4* _vdst_8 = reinterpret_cast<uint4*>(&x_raw[8]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_8[_blk] = _vptr_8[_blk];
                }
            }
            float values[24];
            float squares[1];
            squares[0] = 0.0f;
            float x_raw_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32[_pair * 2])[0]), "=f"((&x_raw_f32[_pair * 2])[1])
                    : "r"(x_raw[_pair]));
            }
            #pragma unroll
            for (int item = 0; item < 8; item++) {
                values[item] = x_raw_f32[item];
                float _fma_0 = __fmaf_rn(x_raw_f32[item], x_raw_f32[item], squares[0]);
                squares[0] = _fma_0;
            }
            float x_raw_f32_2[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_2[_pair * 2])[0]), "=f"((&x_raw_f32_2[_pair * 2])[1])
                    : "r"(x_raw[4 + _pair]));
            }
            #pragma unroll
            for (int item_1 = 0; item_1 < 8; item_1++) {
                values[8 + item_1] = x_raw_f32_2[item_1];
                float _fma_1 = __fmaf_rn(x_raw_f32_2[item_1], x_raw_f32_2[item_1], squares[0]);
                squares[0] = _fma_1;
            }
            float x_raw_f32_3[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_3[_pair * 2])[0]), "=f"((&x_raw_f32_3[_pair * 2])[1])
                    : "r"(x_raw[8 + _pair]));
            }
            #pragma unroll
            for (int item_2 = 0; item_2 < 8; item_2++) {
                values[16 + item_2] = x_raw_f32_3[item_2];
                float _fma_2 = __fmaf_rn(x_raw_f32_3[item_2], x_raw_f32_3[item_2], squares[0]);
                squares[0] = _fma_2;
            }
            #pragma unroll
            for (int step = 0; step < 5; step++) {
                float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, squares[0], 16 >> step, 32);
                squares[0] = squares[0] + _shfl_down_0;
            }
            if (lane == 0) {
                scratch[warp] = squares[0];
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            float raw_gamma_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&raw_gamma_f32[_pair * 2])[0]), "=f"((&raw_gamma_f32[_pair * 2])[1])
                    : "r"(raw_gamma[_pair]));
            }
            float raw_gamma_0_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&raw_gamma_0_f32[_pair * 2])[0]), "=f"((&raw_gamma_0_f32[_pair * 2])[1])
                    : "r"(raw_gamma_0[_pair]));
            }
            float raw_gamma_1_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&raw_gamma_1_f32[_pair * 2])[0]), "=f"((&raw_gamma_1_f32[_pair * 2])[1])
                    : "r"(raw_gamma_1[_pair]));
            }
            float total = scratch[0];
            #pragma unroll
            for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                total = total + scratch[warp_1];
            }
            float _fdiv_rn_0 = __fdiv_rn(total, 6144.0f);
            float _rsqrt_0 = rsqrtf(_fdiv_rn_0 + 1e-05f);
            float inverse = _rsqrt_0;
            float row_normalized[8];
            #pragma unroll
            for (int item_3 = 0; item_3 < 8; item_3++) {
                row_normalized[item_3] = values[item_3] * inverse * raw_gamma_f32[item_3];
            }
            unsigned int row_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized[_lp*2 + 0], row_normalized[_lp*2+1 + 0]));
                row_packed[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(tid * 8 * 2)), "r"(row_packed[0]), "r"(row_packed[1]), "r"(row_packed[2]), "r"(row_packed[3]) : "memory");
            float row_normalized_4[8];
            #pragma unroll
            for (int item_4 = 0; item_4 < 8; item_4++) {
                row_normalized_4[item_4] = values[8 + item_4] * inverse * raw_gamma_0_f32[item_4];
            }
            unsigned int row_packed_5[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_4[_lp*2 + 0], row_normalized_4[_lp*2+1 + 0]));
                row_packed_5[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(row_packed_5[0]), "r"(row_packed_5[1]), "r"(row_packed_5[2]), "r"(row_packed_5[3]) : "memory");
            float row_normalized_6[8];
            #pragma unroll
            for (int item_5 = 0; item_5 < 8; item_5++) {
                row_normalized_6[item_5] = values[16 + item_5] * inverse * raw_gamma_1_f32[item_5];
            }
            unsigned int row_packed_7[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_6[_lp*2 + 0], row_normalized_6[_lp*2+1 + 0]));
                row_packed_7[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(row_packed_7[0]), "r"(row_packed_7[1]), "r"(row_packed_7[2]), "r"(row_packed_7[3]) : "memory");
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            int element = bid * 42 + tid;
            if (tid < 42 && element < 6144) {
                NormRows[element] = norm[element];
            }
            if (tid == 0) {
                ticket_slot[0] = launch_ticket;
                mbarrier_arrive(ticket_full_addr);
            }
            if (tid == 0) {
                ticket_slot[0] = launch_ticket;
            }
            int compute_extra = 0;
            if (bid < 64) {
                compute_extra = 6;
                unsigned int raw[12];
                unsigned int _norm_words_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_0[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
                }
                raw[0] = _norm_words_reg_0[0];
                raw[1] = _norm_words_reg_0[1];
                raw[2] = _norm_words_reg_0[2];
                raw[3] = _norm_words_reg_0[3];
                unsigned int _norm_words_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_1[_lr] = _smem_ptr[((2048 + tid * 8) / 2) + _lr];
                }
                raw[4] = _norm_words_reg_1[0];
                raw[5] = _norm_words_reg_1[1];
                raw[6] = _norm_words_reg_1[2];
                raw[7] = _norm_words_reg_1[3];
                unsigned int _norm_words_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_2[_lr] = _smem_ptr[((4096 + tid * 8) / 2) + _lr];
                }
                raw[8] = _norm_words_reg_2[0];
                raw[9] = _norm_words_reg_2[1];
                raw[10] = _norm_words_reg_2[2];
                raw[11] = _norm_words_reg_2[3];
                float values_0[24];
                float raw_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&raw_f32[_pair * 2])[0]), "=f"((&raw_f32[_pair * 2])[1])
                        : "r"(raw[_pair]));
                }
                #pragma unroll
                for (int item_6 = 0; item_6 < 8; item_6++) {
                    values_0[item_6] = raw_f32[item_6];
                }
                float raw_f32_1[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&raw_f32_1[_pair * 2])[0]), "=f"((&raw_f32_1[_pair * 2])[1])
                        : "r"(raw[4 + _pair]));
                }
                #pragma unroll
                for (int item_7 = 0; item_7 < 8; item_7++) {
                    values_0[8 + item_7] = raw_f32_1[item_7];
                }
                float raw_f32_2[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&raw_f32_2[_pair * 2])[0]), "=f"((&raw_f32_2[_pair * 2])[1])
                        : "r"(raw[8 + _pair]));
                }
                #pragma unroll
                for (int item_8 = 0; item_8 < 8; item_8++) {
                    values_0[16 + item_8] = raw_f32_2[item_8];
                }
                float squares_3 = 0.0f;
                #pragma unroll
                for (int vector = 0; vector < 3; vector++) {
                    #pragma unroll
                    for (int pair = 0; pair < 4; pair++) {
                        float _fma_3 = __fmaf_rn(values_0[vector * 8 + pair * 2], values_0[vector * 8 + pair * 2], values_0[vector * 8 + pair * 2 + 1] * values_0[vector * 8 + pair * 2 + 1]);
                        float pair_sum = _fma_3;
                        squares_3 = squares_3 + pair_sum;
                    }
                }
                #pragma unroll
                for (int step_1 = 0; step_1 < 5; step_1++) {
                    float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, squares_3, 16 >> step_1, 32);
                    squares_3 = squares_3 + _shfl_down_1;
                }
                if (lane == 0) {
                    scratch[warp] = squares_3;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float total_4 = scratch[0];
                #pragma unroll
                for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                    total_4 = total_4 + scratch[warp_2];
                }
                float _fdiv_rn_1 = __fdiv_rn(total_4, 6144.0f);
                float mean = _fdiv_rn_1;
                float _rsqrt_1 = rsqrtf(mean + 1e-05f);
                float inverse_5 = _rsqrt_1;
                float normalized[8];
                #pragma unroll
                for (int item_9 = 0; item_9 < 8; item_9++) {
                    normalized[item_9] = values_0[item_9] * (_vec_load_0[item_9] * inverse_5);
                }
                unsigned int packed[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized[_lp*2 + 0], normalized[_lp*2+1 + 0]));
                    packed[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(hnorm_addr + (unsigned int)(tid * 8 * 2)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                float normalized_6[8];
                #pragma unroll
                for (int item_10 = 0; item_10 < 8; item_10++) {
                    normalized_6[item_10] = values_0[8 + item_10] * (_vec_load_1[item_10] * inverse_5);
                }
                unsigned int packed_7[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized_6[_lp*2 + 0], normalized_6[_lp*2+1 + 0]));
                    packed_7[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(hnorm_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(packed_7[0]), "r"(packed_7[1]), "r"(packed_7[2]), "r"(packed_7[3]) : "memory");
                float normalized_8[8];
                #pragma unroll
                for (int item_11 = 0; item_11 < 8; item_11++) {
                    normalized_8[item_11] = values_0[16 + item_11] * (_vec_load_2[item_11] * inverse_5);
                }
                unsigned int packed_9[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized_8[_lp*2 + 0], normalized_8[_lp*2+1 + 0]));
                    packed_9[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(hnorm_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(packed_9[0]), "r"(packed_9[1]), "r"(packed_9[2]), "r"(packed_9[3]) : "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
            }
            unsigned int _norm_words_reg_3[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_3[_lr] = _smem_ptr[((warp * 768 + lane * 8) / 2) + _lr];
            }
            float _norm_words_reg_3_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_norm_words_reg_3_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_3_f32[_pair * 2])[1])
                    : "r"(_norm_words_reg_3[_pair]));
            }
            unsigned int _norm_words_reg_4[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_4[_lr] = _smem_ptr[((warp * 768 + 256 + lane * 8) / 2) + _lr];
            }
            float _norm_words_reg_4_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_norm_words_reg_4_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_4_f32[_pair * 2])[1])
                    : "r"(_norm_words_reg_4[_pair]));
            }
            unsigned int _norm_words_reg_5[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_5[_lr] = _smem_ptr[((warp * 768 + 512 + lane * 8) / 2) + _lr];
            }
            float _norm_words_reg_5_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_norm_words_reg_5_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_5_f32[_pair * 2])[1])
                    : "r"(_norm_words_reg_5[_pair]));
            }
            int first_page = bid * 5624 / 148;
            int pages = (bid + 1) * 5624 / 148 - first_page;
            int processed = pages;
            int compute_static = pages;
            for (int page = 0; page < 56; page++) {
                if (page == pages) {
                    if (bid < 64) {
                        int half_column = peer_rank / 2 * 1536;
                        float eh_accum[12];
                        int eh_slot = pages % 4;
                        mbarrier_wait(ring_full_addr + (eh_slot) * 8, pages / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int k_tile = warp * 2;
                        unsigned int b[2];
                        int group = lane / 4;
                        int lane_pair = lane % 4;
                        b[0] = 0;
                        b[1] = 0;
                        if (group < 1) {
                            int kk = half_column + k_tile * 16 + lane_pair * 2;
                            unsigned int _hnorm_words_reg_0[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_0[_lr] = _smem_ptr[(group * 3072 + kk / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_1[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_1[_lr] = _smem_ptr[(group * 3072 + kk / 2 + 4) + _lr];
                            }
                            b[0] = _hnorm_words_reg_0[0];
                            b[1] = _hnorm_words_reg_1[0];
                        }
                        unsigned int _ring_u32_reg_0[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_0[_lr] = _smem_ptr[(eh_slot * 9216 + k_tile * 128 + lane * 4) + _lr];
                        }
                        unsigned int a[4];
                        #pragma unroll
                        for (int item_12 = 0; item_12 < 4; item_12++) {
                            a[item_12] = _ring_u32_reg_0[item_12];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(eh_accum[0]), "=f"(eh_accum[1]), "=f"(eh_accum[2]), "=f"(eh_accum[3])
                            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        unsigned int _ring_u32_reg_1[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_1[_lr] = _smem_ptr[(eh_slot * 9216 + (16 + k_tile) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_0[4];
                        #pragma unroll
                        for (int item_13 = 0; item_13 < 4; item_13++) {
                            a_0[item_13] = _ring_u32_reg_1[item_13];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(eh_accum[4]), "=f"(eh_accum[(4) + 1]), "=f"(eh_accum[(4) + 2]), "=f"(eh_accum[(4) + 3])
                            : "r"(a_0[0]), "r"(a_0[1]), "r"(a_0[2]), "r"(a_0[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        unsigned int _ring_u32_reg_2[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_2[_lr] = _smem_ptr[(eh_slot * 9216 + (32 + k_tile) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_1[4];
                        #pragma unroll
                        for (int item_14 = 0; item_14 < 4; item_14++) {
                            a_1[item_14] = _ring_u32_reg_2[item_14];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(eh_accum[8]), "=f"(eh_accum[(8) + 1]), "=f"(eh_accum[(8) + 2]), "=f"(eh_accum[(8) + 3])
                            : "r"(a_1[0]), "r"(a_1[1]), "r"(a_1[2]), "r"(a_1[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        int k_tile_2 = warp * 2 + 1;
                        unsigned int b_3[2];
                        int group_4 = lane / 4;
                        int lane_pair_5 = lane % 4;
                        b_3[0] = 0;
                        b_3[1] = 0;
                        if (group_4 < 1) {
                            int kk_1 = half_column + k_tile_2 * 16 + lane_pair_5 * 2;
                            unsigned int _hnorm_words_reg_2[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_2[_lr] = _smem_ptr[(group_4 * 3072 + kk_1 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_3[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_3[_lr] = _smem_ptr[(group_4 * 3072 + kk_1 / 2 + 4) + _lr];
                            }
                            b_3[0] = _hnorm_words_reg_2[0];
                            b_3[1] = _hnorm_words_reg_3[0];
                        }
                        unsigned int _ring_u32_reg_3[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_3[_lr] = _smem_ptr[(eh_slot * 9216 + k_tile_2 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_6[4];
                        #pragma unroll
                        for (int item_15 = 0; item_15 < 4; item_15++) {
                            a_6[item_15] = _ring_u32_reg_3[item_15];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_6[0]), "r"(a_6[1]), "r"(a_6[2]), "r"(a_6[3]), "r"(b_3[0]), "r"(b_3[1]));
                        unsigned int _ring_u32_reg_4[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_4[_lr] = _smem_ptr[(eh_slot * 9216 + (16 + k_tile_2) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_7[4];
                        #pragma unroll
                        for (int item_16 = 0; item_16 < 4; item_16++) {
                            a_7[item_16] = _ring_u32_reg_4[item_16];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_7[0]), "r"(a_7[1]), "r"(a_7[2]), "r"(a_7[3]), "r"(b_3[0]), "r"(b_3[1]));
                        unsigned int _ring_u32_reg_5[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_5[_lr] = _smem_ptr[(eh_slot * 9216 + (32 + k_tile_2) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_8[4];
                        #pragma unroll
                        for (int item_17 = 0; item_17 < 4; item_17++) {
                            a_8[item_17] = _ring_u32_reg_5[item_17];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_8[0]), "r"(a_8[1]), "r"(a_8[2]), "r"(a_8[3]), "r"(b_3[0]), "r"(b_3[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (eh_slot) * 8);
                        int eh_slot_9 = (pages + 1) % 4;
                        mbarrier_wait(ring_full_addr + (eh_slot_9) * 8, (pages + 1) / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int k_tile_10 = warp * 2;
                        unsigned int b_11[2];
                        int group_12 = lane / 4;
                        int lane_pair_13 = lane % 4;
                        b_11[0] = 0;
                        b_11[1] = 0;
                        if (group_12 < 1) {
                            int kk_2 = half_column + 256 + k_tile_10 * 16 + lane_pair_13 * 2;
                            unsigned int _hnorm_words_reg_4[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_4[_lr] = _smem_ptr[(group_12 * 3072 + kk_2 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_5[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_5[_lr] = _smem_ptr[(group_12 * 3072 + kk_2 / 2 + 4) + _lr];
                            }
                            b_11[0] = _hnorm_words_reg_4[0];
                            b_11[1] = _hnorm_words_reg_5[0];
                        }
                        unsigned int _ring_u32_reg_6[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_6[_lr] = _smem_ptr[(eh_slot_9 * 9216 + k_tile_10 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_14[4];
                        #pragma unroll
                        for (int item_18 = 0; item_18 < 4; item_18++) {
                            a_14[item_18] = _ring_u32_reg_6[item_18];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_14[0]), "r"(a_14[1]), "r"(a_14[2]), "r"(a_14[3]), "r"(b_11[0]), "r"(b_11[1]));
                        unsigned int _ring_u32_reg_7[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_7[_lr] = _smem_ptr[(eh_slot_9 * 9216 + (16 + k_tile_10) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_15[4];
                        #pragma unroll
                        for (int item_19 = 0; item_19 < 4; item_19++) {
                            a_15[item_19] = _ring_u32_reg_7[item_19];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_15[0]), "r"(a_15[1]), "r"(a_15[2]), "r"(a_15[3]), "r"(b_11[0]), "r"(b_11[1]));
                        unsigned int _ring_u32_reg_8[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_8[_lr] = _smem_ptr[(eh_slot_9 * 9216 + (32 + k_tile_10) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_16[4];
                        #pragma unroll
                        for (int item_20 = 0; item_20 < 4; item_20++) {
                            a_16[item_20] = _ring_u32_reg_8[item_20];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_16[0]), "r"(a_16[1]), "r"(a_16[2]), "r"(a_16[3]), "r"(b_11[0]), "r"(b_11[1]));
                        int k_tile_17 = warp * 2 + 1;
                        unsigned int b_18[2];
                        int group_19 = lane / 4;
                        int lane_pair_20 = lane % 4;
                        b_18[0] = 0;
                        b_18[1] = 0;
                        if (group_19 < 1) {
                            int kk_3 = half_column + 256 + k_tile_17 * 16 + lane_pair_20 * 2;
                            unsigned int _hnorm_words_reg_6[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_6[_lr] = _smem_ptr[(group_19 * 3072 + kk_3 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_7[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_7[_lr] = _smem_ptr[(group_19 * 3072 + kk_3 / 2 + 4) + _lr];
                            }
                            b_18[0] = _hnorm_words_reg_6[0];
                            b_18[1] = _hnorm_words_reg_7[0];
                        }
                        unsigned int _ring_u32_reg_9[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_9[_lr] = _smem_ptr[(eh_slot_9 * 9216 + k_tile_17 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_21[4];
                        #pragma unroll
                        for (int item_21 = 0; item_21 < 4; item_21++) {
                            a_21[item_21] = _ring_u32_reg_9[item_21];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_21[0]), "r"(a_21[1]), "r"(a_21[2]), "r"(a_21[3]), "r"(b_18[0]), "r"(b_18[1]));
                        unsigned int _ring_u32_reg_10[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_10[_lr] = _smem_ptr[(eh_slot_9 * 9216 + (16 + k_tile_17) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_22[4];
                        #pragma unroll
                        for (int item_22 = 0; item_22 < 4; item_22++) {
                            a_22[item_22] = _ring_u32_reg_10[item_22];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_22[0]), "r"(a_22[1]), "r"(a_22[2]), "r"(a_22[3]), "r"(b_18[0]), "r"(b_18[1]));
                        unsigned int _ring_u32_reg_11[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_11[_lr] = _smem_ptr[(eh_slot_9 * 9216 + (32 + k_tile_17) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_23[4];
                        #pragma unroll
                        for (int item_23 = 0; item_23 < 4; item_23++) {
                            a_23[item_23] = _ring_u32_reg_11[item_23];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_23[0]), "r"(a_23[1]), "r"(a_23[2]), "r"(a_23[3]), "r"(b_18[0]), "r"(b_18[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (eh_slot_9) * 8);
                        int eh_slot_24 = (pages + 2) % 4;
                        mbarrier_wait(ring_full_addr + (eh_slot_24) * 8, (pages + 2) / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int k_tile_25 = warp * 2;
                        unsigned int b_26[2];
                        int group_27 = lane / 4;
                        int lane_pair_28 = lane % 4;
                        b_26[0] = 0;
                        b_26[1] = 0;
                        if (group_27 < 1) {
                            int kk_4 = half_column + 512 + k_tile_25 * 16 + lane_pair_28 * 2;
                            unsigned int _hnorm_words_reg_8[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_8[_lr] = _smem_ptr[(group_27 * 3072 + kk_4 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_9[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_9[_lr] = _smem_ptr[(group_27 * 3072 + kk_4 / 2 + 4) + _lr];
                            }
                            b_26[0] = _hnorm_words_reg_8[0];
                            b_26[1] = _hnorm_words_reg_9[0];
                        }
                        unsigned int _ring_u32_reg_12[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_12[_lr] = _smem_ptr[(eh_slot_24 * 9216 + k_tile_25 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_29[4];
                        #pragma unroll
                        for (int item_24 = 0; item_24 < 4; item_24++) {
                            a_29[item_24] = _ring_u32_reg_12[item_24];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_29[0]), "r"(a_29[1]), "r"(a_29[2]), "r"(a_29[3]), "r"(b_26[0]), "r"(b_26[1]));
                        unsigned int _ring_u32_reg_13[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_13[_lr] = _smem_ptr[(eh_slot_24 * 9216 + (16 + k_tile_25) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_30[4];
                        #pragma unroll
                        for (int item_25 = 0; item_25 < 4; item_25++) {
                            a_30[item_25] = _ring_u32_reg_13[item_25];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_30[0]), "r"(a_30[1]), "r"(a_30[2]), "r"(a_30[3]), "r"(b_26[0]), "r"(b_26[1]));
                        unsigned int _ring_u32_reg_14[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_14[_lr] = _smem_ptr[(eh_slot_24 * 9216 + (32 + k_tile_25) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_31[4];
                        #pragma unroll
                        for (int item_26 = 0; item_26 < 4; item_26++) {
                            a_31[item_26] = _ring_u32_reg_14[item_26];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_31[0]), "r"(a_31[1]), "r"(a_31[2]), "r"(a_31[3]), "r"(b_26[0]), "r"(b_26[1]));
                        int k_tile_32 = warp * 2 + 1;
                        unsigned int b_33[2];
                        int group_34 = lane / 4;
                        int lane_pair_35 = lane % 4;
                        b_33[0] = 0;
                        b_33[1] = 0;
                        if (group_34 < 1) {
                            int kk_5 = half_column + 512 + k_tile_32 * 16 + lane_pair_35 * 2;
                            unsigned int _hnorm_words_reg_10[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_10[_lr] = _smem_ptr[(group_34 * 3072 + kk_5 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_11[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_11[_lr] = _smem_ptr[(group_34 * 3072 + kk_5 / 2 + 4) + _lr];
                            }
                            b_33[0] = _hnorm_words_reg_10[0];
                            b_33[1] = _hnorm_words_reg_11[0];
                        }
                        unsigned int _ring_u32_reg_15[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_15[_lr] = _smem_ptr[(eh_slot_24 * 9216 + k_tile_32 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_36[4];
                        #pragma unroll
                        for (int item_27 = 0; item_27 < 4; item_27++) {
                            a_36[item_27] = _ring_u32_reg_15[item_27];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_36[0]), "r"(a_36[1]), "r"(a_36[2]), "r"(a_36[3]), "r"(b_33[0]), "r"(b_33[1]));
                        unsigned int _ring_u32_reg_16[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_16[_lr] = _smem_ptr[(eh_slot_24 * 9216 + (16 + k_tile_32) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_37[4];
                        #pragma unroll
                        for (int item_28 = 0; item_28 < 4; item_28++) {
                            a_37[item_28] = _ring_u32_reg_16[item_28];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_37[0]), "r"(a_37[1]), "r"(a_37[2]), "r"(a_37[3]), "r"(b_33[0]), "r"(b_33[1]));
                        unsigned int _ring_u32_reg_17[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_17[_lr] = _smem_ptr[(eh_slot_24 * 9216 + (32 + k_tile_32) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_38[4];
                        #pragma unroll
                        for (int item_29 = 0; item_29 < 4; item_29++) {
                            a_38[item_29] = _ring_u32_reg_17[item_29];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_38[0]), "r"(a_38[1]), "r"(a_38[2]), "r"(a_38[3]), "r"(b_33[0]), "r"(b_33[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (eh_slot_24) * 8);
                        int eh_slot_39 = (pages + 3) % 4;
                        mbarrier_wait(ring_full_addr + (eh_slot_39) * 8, (pages + 3) / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int k_tile_40 = warp * 2;
                        unsigned int b_41[2];
                        int group_42 = lane / 4;
                        int lane_pair_43 = lane % 4;
                        b_41[0] = 0;
                        b_41[1] = 0;
                        if (group_42 < 1) {
                            int kk_6 = half_column + 768 + k_tile_40 * 16 + lane_pair_43 * 2;
                            unsigned int _hnorm_words_reg_12[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_12[_lr] = _smem_ptr[(group_42 * 3072 + kk_6 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_13[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_13[_lr] = _smem_ptr[(group_42 * 3072 + kk_6 / 2 + 4) + _lr];
                            }
                            b_41[0] = _hnorm_words_reg_12[0];
                            b_41[1] = _hnorm_words_reg_13[0];
                        }
                        unsigned int _ring_u32_reg_18[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_18[_lr] = _smem_ptr[(eh_slot_39 * 9216 + k_tile_40 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_44[4];
                        #pragma unroll
                        for (int item_30 = 0; item_30 < 4; item_30++) {
                            a_44[item_30] = _ring_u32_reg_18[item_30];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_44[0]), "r"(a_44[1]), "r"(a_44[2]), "r"(a_44[3]), "r"(b_41[0]), "r"(b_41[1]));
                        unsigned int _ring_u32_reg_19[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_19[_lr] = _smem_ptr[(eh_slot_39 * 9216 + (16 + k_tile_40) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_45[4];
                        #pragma unroll
                        for (int item_31 = 0; item_31 < 4; item_31++) {
                            a_45[item_31] = _ring_u32_reg_19[item_31];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_45[0]), "r"(a_45[1]), "r"(a_45[2]), "r"(a_45[3]), "r"(b_41[0]), "r"(b_41[1]));
                        unsigned int _ring_u32_reg_20[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_20[_lr] = _smem_ptr[(eh_slot_39 * 9216 + (32 + k_tile_40) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_46[4];
                        #pragma unroll
                        for (int item_32 = 0; item_32 < 4; item_32++) {
                            a_46[item_32] = _ring_u32_reg_20[item_32];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_46[0]), "r"(a_46[1]), "r"(a_46[2]), "r"(a_46[3]), "r"(b_41[0]), "r"(b_41[1]));
                        int k_tile_47 = warp * 2 + 1;
                        unsigned int b_48[2];
                        int group_49 = lane / 4;
                        int lane_pair_50 = lane % 4;
                        b_48[0] = 0;
                        b_48[1] = 0;
                        if (group_49 < 1) {
                            int kk_7 = half_column + 768 + k_tile_47 * 16 + lane_pair_50 * 2;
                            unsigned int _hnorm_words_reg_14[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_14[_lr] = _smem_ptr[(group_49 * 3072 + kk_7 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_15[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_15[_lr] = _smem_ptr[(group_49 * 3072 + kk_7 / 2 + 4) + _lr];
                            }
                            b_48[0] = _hnorm_words_reg_14[0];
                            b_48[1] = _hnorm_words_reg_15[0];
                        }
                        unsigned int _ring_u32_reg_21[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_21[_lr] = _smem_ptr[(eh_slot_39 * 9216 + k_tile_47 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_51[4];
                        #pragma unroll
                        for (int item_33 = 0; item_33 < 4; item_33++) {
                            a_51[item_33] = _ring_u32_reg_21[item_33];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_51[0]), "r"(a_51[1]), "r"(a_51[2]), "r"(a_51[3]), "r"(b_48[0]), "r"(b_48[1]));
                        unsigned int _ring_u32_reg_22[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_22[_lr] = _smem_ptr[(eh_slot_39 * 9216 + (16 + k_tile_47) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_52[4];
                        #pragma unroll
                        for (int item_34 = 0; item_34 < 4; item_34++) {
                            a_52[item_34] = _ring_u32_reg_22[item_34];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_52[0]), "r"(a_52[1]), "r"(a_52[2]), "r"(a_52[3]), "r"(b_48[0]), "r"(b_48[1]));
                        unsigned int _ring_u32_reg_23[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_23[_lr] = _smem_ptr[(eh_slot_39 * 9216 + (32 + k_tile_47) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_53[4];
                        #pragma unroll
                        for (int item_35 = 0; item_35 < 4; item_35++) {
                            a_53[item_35] = _ring_u32_reg_23[item_35];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_53[0]), "r"(a_53[1]), "r"(a_53[2]), "r"(a_53[3]), "r"(b_48[0]), "r"(b_48[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (eh_slot_39) * 8);
                        int eh_slot_54 = (pages + 4) % 4;
                        mbarrier_wait(ring_full_addr + (eh_slot_54) * 8, (pages + 4) / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int k_tile_55 = warp * 2;
                        unsigned int b_56[2];
                        int group_57 = lane / 4;
                        int lane_pair_58 = lane % 4;
                        b_56[0] = 0;
                        b_56[1] = 0;
                        if (group_57 < 1) {
                            int kk_8 = half_column + 1024 + k_tile_55 * 16 + lane_pair_58 * 2;
                            unsigned int _hnorm_words_reg_16[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_16[_lr] = _smem_ptr[(group_57 * 3072 + kk_8 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_17[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_17[_lr] = _smem_ptr[(group_57 * 3072 + kk_8 / 2 + 4) + _lr];
                            }
                            b_56[0] = _hnorm_words_reg_16[0];
                            b_56[1] = _hnorm_words_reg_17[0];
                        }
                        unsigned int _ring_u32_reg_24[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_24[_lr] = _smem_ptr[(eh_slot_54 * 9216 + k_tile_55 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_59[4];
                        #pragma unroll
                        for (int item_36 = 0; item_36 < 4; item_36++) {
                            a_59[item_36] = _ring_u32_reg_24[item_36];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_59[0]), "r"(a_59[1]), "r"(a_59[2]), "r"(a_59[3]), "r"(b_56[0]), "r"(b_56[1]));
                        unsigned int _ring_u32_reg_25[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_25[_lr] = _smem_ptr[(eh_slot_54 * 9216 + (16 + k_tile_55) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_60[4];
                        #pragma unroll
                        for (int item_37 = 0; item_37 < 4; item_37++) {
                            a_60[item_37] = _ring_u32_reg_25[item_37];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_60[0]), "r"(a_60[1]), "r"(a_60[2]), "r"(a_60[3]), "r"(b_56[0]), "r"(b_56[1]));
                        unsigned int _ring_u32_reg_26[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_26[_lr] = _smem_ptr[(eh_slot_54 * 9216 + (32 + k_tile_55) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_61[4];
                        #pragma unroll
                        for (int item_38 = 0; item_38 < 4; item_38++) {
                            a_61[item_38] = _ring_u32_reg_26[item_38];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_61[0]), "r"(a_61[1]), "r"(a_61[2]), "r"(a_61[3]), "r"(b_56[0]), "r"(b_56[1]));
                        int k_tile_62 = warp * 2 + 1;
                        unsigned int b_63[2];
                        int group_64 = lane / 4;
                        int lane_pair_65 = lane % 4;
                        b_63[0] = 0;
                        b_63[1] = 0;
                        if (group_64 < 1) {
                            int kk_9 = half_column + 1024 + k_tile_62 * 16 + lane_pair_65 * 2;
                            unsigned int _hnorm_words_reg_18[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_18[_lr] = _smem_ptr[(group_64 * 3072 + kk_9 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_19[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_19[_lr] = _smem_ptr[(group_64 * 3072 + kk_9 / 2 + 4) + _lr];
                            }
                            b_63[0] = _hnorm_words_reg_18[0];
                            b_63[1] = _hnorm_words_reg_19[0];
                        }
                        unsigned int _ring_u32_reg_27[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_27[_lr] = _smem_ptr[(eh_slot_54 * 9216 + k_tile_62 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_66[4];
                        #pragma unroll
                        for (int item_39 = 0; item_39 < 4; item_39++) {
                            a_66[item_39] = _ring_u32_reg_27[item_39];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_66[0]), "r"(a_66[1]), "r"(a_66[2]), "r"(a_66[3]), "r"(b_63[0]), "r"(b_63[1]));
                        unsigned int _ring_u32_reg_28[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_28[_lr] = _smem_ptr[(eh_slot_54 * 9216 + (16 + k_tile_62) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_67[4];
                        #pragma unroll
                        for (int item_40 = 0; item_40 < 4; item_40++) {
                            a_67[item_40] = _ring_u32_reg_28[item_40];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_67[0]), "r"(a_67[1]), "r"(a_67[2]), "r"(a_67[3]), "r"(b_63[0]), "r"(b_63[1]));
                        unsigned int _ring_u32_reg_29[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_29[_lr] = _smem_ptr[(eh_slot_54 * 9216 + (32 + k_tile_62) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_68[4];
                        #pragma unroll
                        for (int item_41 = 0; item_41 < 4; item_41++) {
                            a_68[item_41] = _ring_u32_reg_29[item_41];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_68[0]), "r"(a_68[1]), "r"(a_68[2]), "r"(a_68[3]), "r"(b_63[0]), "r"(b_63[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (eh_slot_54) * 8);
                        int eh_slot_69 = (pages + 5) % 4;
                        mbarrier_wait(ring_full_addr + (eh_slot_69) * 8, (pages + 5) / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int k_tile_70 = warp * 2;
                        unsigned int b_71[2];
                        int group_72 = lane / 4;
                        int lane_pair_73 = lane % 4;
                        b_71[0] = 0;
                        b_71[1] = 0;
                        if (group_72 < 1) {
                            int kk_10 = half_column + 1280 + k_tile_70 * 16 + lane_pair_73 * 2;
                            unsigned int _hnorm_words_reg_20[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_20[_lr] = _smem_ptr[(group_72 * 3072 + kk_10 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_21[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_21[_lr] = _smem_ptr[(group_72 * 3072 + kk_10 / 2 + 4) + _lr];
                            }
                            b_71[0] = _hnorm_words_reg_20[0];
                            b_71[1] = _hnorm_words_reg_21[0];
                        }
                        unsigned int _ring_u32_reg_30[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_30[_lr] = _smem_ptr[(eh_slot_69 * 9216 + k_tile_70 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_74[4];
                        #pragma unroll
                        for (int item_42 = 0; item_42 < 4; item_42++) {
                            a_74[item_42] = _ring_u32_reg_30[item_42];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_74[0]), "r"(a_74[1]), "r"(a_74[2]), "r"(a_74[3]), "r"(b_71[0]), "r"(b_71[1]));
                        unsigned int _ring_u32_reg_31[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_31[_lr] = _smem_ptr[(eh_slot_69 * 9216 + (16 + k_tile_70) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_75[4];
                        #pragma unroll
                        for (int item_43 = 0; item_43 < 4; item_43++) {
                            a_75[item_43] = _ring_u32_reg_31[item_43];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_75[0]), "r"(a_75[1]), "r"(a_75[2]), "r"(a_75[3]), "r"(b_71[0]), "r"(b_71[1]));
                        unsigned int _ring_u32_reg_32[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_32[_lr] = _smem_ptr[(eh_slot_69 * 9216 + (32 + k_tile_70) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_76[4];
                        #pragma unroll
                        for (int item_44 = 0; item_44 < 4; item_44++) {
                            a_76[item_44] = _ring_u32_reg_32[item_44];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_76[0]), "r"(a_76[1]), "r"(a_76[2]), "r"(a_76[3]), "r"(b_71[0]), "r"(b_71[1]));
                        int k_tile_77 = warp * 2 + 1;
                        unsigned int b_78[2];
                        int group_79 = lane / 4;
                        int lane_pair_80 = lane % 4;
                        b_78[0] = 0;
                        b_78[1] = 0;
                        if (group_79 < 1) {
                            int kk_11 = half_column + 1280 + k_tile_77 * 16 + lane_pair_80 * 2;
                            unsigned int _hnorm_words_reg_22[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_22[_lr] = _smem_ptr[(group_79 * 3072 + kk_11 / 2) + _lr];
                            }
                            unsigned int _hnorm_words_reg_23[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(hnorm_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _hnorm_words_reg_23[_lr] = _smem_ptr[(group_79 * 3072 + kk_11 / 2 + 4) + _lr];
                            }
                            b_78[0] = _hnorm_words_reg_22[0];
                            b_78[1] = _hnorm_words_reg_23[0];
                        }
                        unsigned int _ring_u32_reg_33[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_33[_lr] = _smem_ptr[(eh_slot_69 * 9216 + k_tile_77 * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_81[4];
                        #pragma unroll
                        for (int item_45 = 0; item_45 < 4; item_45++) {
                            a_81[item_45] = _ring_u32_reg_33[item_45];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[0]), "+f"(eh_accum[1]), "+f"(eh_accum[2]), "+f"(eh_accum[3])
                            : "r"(a_81[0]), "r"(a_81[1]), "r"(a_81[2]), "r"(a_81[3]), "r"(b_78[0]), "r"(b_78[1]));
                        unsigned int _ring_u32_reg_34[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_34[_lr] = _smem_ptr[(eh_slot_69 * 9216 + (16 + k_tile_77) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_82[4];
                        #pragma unroll
                        for (int item_46 = 0; item_46 < 4; item_46++) {
                            a_82[item_46] = _ring_u32_reg_34[item_46];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[4]), "+f"(eh_accum[(4) + 1]), "+f"(eh_accum[(4) + 2]), "+f"(eh_accum[(4) + 3])
                            : "r"(a_82[0]), "r"(a_82[1]), "r"(a_82[2]), "r"(a_82[3]), "r"(b_78[0]), "r"(b_78[1]));
                        unsigned int _ring_u32_reg_35[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_35[_lr] = _smem_ptr[(eh_slot_69 * 9216 + (32 + k_tile_77) * 128 + lane * 4) + _lr];
                        }
                        unsigned int a_83[4];
                        #pragma unroll
                        for (int item_47 = 0; item_47 < 4; item_47++) {
                            a_83[item_47] = _ring_u32_reg_35[item_47];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(eh_accum[8]), "+f"(eh_accum[(8) + 1]), "+f"(eh_accum[(8) + 2]), "+f"(eh_accum[(8) + 3])
                            : "r"(a_83[0]), "r"(a_83[1]), "r"(a_83[2]), "r"(a_83[3]), "r"(b_78[0]), "r"(b_78[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (eh_slot_69) * 8);
                        int eh_group = lane / 4;
                        if (lane % 4 == 0) {
                            #pragma unroll
                            for (int m = 0; m < 3; m++) {
                                int eh_base = warp * 48 + m * 16 + eh_group;
                                htds_scratch[eh_base] = eh_accum[m * 4];
                                htds_scratch[eh_base + 8] = eh_accum[m * 4 + 2];
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 48) {
                            float eh_total = htds_scratch[tid];
                            #pragma unroll
                            for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                                eh_total = eh_total + htds_scratch[warp_3 * 48 + tid];
                            }
                            htds_local[tid] = eh_total;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        unsigned int send_generation = ticket_slot[0] / 148 + 1;
                        unsigned int send_tag = (128 | send_generation & 127) << 24;
                        int send_parity = (int)(send_generation % 2);
                        if (tid < 64) {
                            int send_rank = tid / 8;
                            int send_chunk = tid % 8;
                            unsigned int _htds_local_words_reg_0[3];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(htds_local_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 3; _lr++)
                                    _htds_local_words_reg_0[_lr] = _smem_ptr[(send_chunk * 3) + _lr];
                            }
                            unsigned int send_words[4];
                            send_words[0] = _htds_local_words_reg_0[0] & 16777215 | send_tag;
                            send_words[1] = _htds_local_words_reg_0[0] >> 24 | (_htds_local_words_reg_0[1] & 65535) << 8 | send_tag;
                            send_words[2] = _htds_local_words_reg_0[1] >> 16 | (_htds_local_words_reg_0[2] & 255) << 16 | send_tag;
                            send_words[3] = _htds_local_words_reg_0[2] >> 8 | send_tag;
                            int send_word = (((send_parity * 8 + peer_rank) * 64 + bid) * 8 + send_chunk) * 4;
                            unsigned long long base = peer_base0;
                            if (send_rank == 1) {
                                base = peer_base1;
                            }
                            if (send_rank == 2) {
                                base = peer_base2;
                            }
                            if (send_rank == 3) {
                                base = peer_base3;
                            }
                            if (send_rank == 4) {
                                base = peer_base4;
                            }
                            if (send_rank == 5) {
                                base = peer_base5;
                            }
                            if (send_rank == 6) {
                                base = peer_base6;
                            }
                            if (send_rank == 7) {
                                base = peer_base7;
                            }
                            asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base + (unsigned long long)(4096 + send_word * 4))), "r"((send_words)[0]), "r"((send_words)[1]), "r"((send_words)[2]), "r"((send_words)[3]) : "memory");
                        }
                    }
                }
                int slot = (page + compute_extra * (int)(compute_static <= page)) % 4;
                mbarrier_wait(ring_full_addr + (slot) * 8, (page + compute_extra * (int)(compute_static <= page)) / 4 % 2);
                if (pages <= page) {
                    int page_id = page_ids[page];
                    int _vote_0 = __all_sync(0xFFFFFFFF, page_id < 0);
                    if (_vote_0 != 0) {
                        break;
                    }
                }
                processed = page + 1;
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                float acc[1];
                acc[0] = 0.0f;
                int word = slot * 9216 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_36[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_36[_lr] = _smem_ptr[(word) + _lr];
                }
                float _ring_u32_reg_36_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_36_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_36_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_36[_pair]));
                }
                float _fma_4 = __fmaf_rn(_norm_words_reg_3_f32[0], _ring_u32_reg_36_f32[0], acc[0]);
                acc[0] = _fma_4;
                float _fma_5 = __fmaf_rn(_norm_words_reg_3_f32[1], _ring_u32_reg_36_f32[1], acc[0]);
                acc[0] = _fma_5;
                float _fma_6 = __fmaf_rn(_norm_words_reg_3_f32[2], _ring_u32_reg_36_f32[2], acc[0]);
                acc[0] = _fma_6;
                float _fma_7 = __fmaf_rn(_norm_words_reg_3_f32[3], _ring_u32_reg_36_f32[3], acc[0]);
                acc[0] = _fma_7;
                float _fma_8 = __fmaf_rn(_norm_words_reg_3_f32[4], _ring_u32_reg_36_f32[4], acc[0]);
                acc[0] = _fma_8;
                float _fma_9 = __fmaf_rn(_norm_words_reg_3_f32[5], _ring_u32_reg_36_f32[5], acc[0]);
                acc[0] = _fma_9;
                float _fma_10 = __fmaf_rn(_norm_words_reg_3_f32[6], _ring_u32_reg_36_f32[6], acc[0]);
                acc[0] = _fma_10;
                float _fma_11 = __fmaf_rn(_norm_words_reg_3_f32[7], _ring_u32_reg_36_f32[7], acc[0]);
                acc[0] = _fma_11;
                int word_0 = slot * 9216 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_37[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_37[_lr] = _smem_ptr[(word_0) + _lr];
                }
                float _ring_u32_reg_37_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_37_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_37_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_37[_pair]));
                }
                float _fma_12 = __fmaf_rn(_norm_words_reg_4_f32[0], _ring_u32_reg_37_f32[0], acc[0]);
                acc[0] = _fma_12;
                float _fma_13 = __fmaf_rn(_norm_words_reg_4_f32[1], _ring_u32_reg_37_f32[1], acc[0]);
                acc[0] = _fma_13;
                float _fma_14 = __fmaf_rn(_norm_words_reg_4_f32[2], _ring_u32_reg_37_f32[2], acc[0]);
                acc[0] = _fma_14;
                float _fma_15 = __fmaf_rn(_norm_words_reg_4_f32[3], _ring_u32_reg_37_f32[3], acc[0]);
                acc[0] = _fma_15;
                float _fma_16 = __fmaf_rn(_norm_words_reg_4_f32[4], _ring_u32_reg_37_f32[4], acc[0]);
                acc[0] = _fma_16;
                float _fma_17 = __fmaf_rn(_norm_words_reg_4_f32[5], _ring_u32_reg_37_f32[5], acc[0]);
                acc[0] = _fma_17;
                float _fma_18 = __fmaf_rn(_norm_words_reg_4_f32[6], _ring_u32_reg_37_f32[6], acc[0]);
                acc[0] = _fma_18;
                float _fma_19 = __fmaf_rn(_norm_words_reg_4_f32[7], _ring_u32_reg_37_f32[7], acc[0]);
                acc[0] = _fma_19;
                int word_1 = slot * 9216 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_38[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_38[_lr] = _smem_ptr[(word_1) + _lr];
                }
                float _ring_u32_reg_38_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_38_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_38_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_38[_pair]));
                }
                float _fma_20 = __fmaf_rn(_norm_words_reg_5_f32[0], _ring_u32_reg_38_f32[0], acc[0]);
                acc[0] = _fma_20;
                float _fma_21 = __fmaf_rn(_norm_words_reg_5_f32[1], _ring_u32_reg_38_f32[1], acc[0]);
                acc[0] = _fma_21;
                float _fma_22 = __fmaf_rn(_norm_words_reg_5_f32[2], _ring_u32_reg_38_f32[2], acc[0]);
                acc[0] = _fma_22;
                float _fma_23 = __fmaf_rn(_norm_words_reg_5_f32[3], _ring_u32_reg_38_f32[3], acc[0]);
                acc[0] = _fma_23;
                float _fma_24 = __fmaf_rn(_norm_words_reg_5_f32[4], _ring_u32_reg_38_f32[4], acc[0]);
                acc[0] = _fma_24;
                float _fma_25 = __fmaf_rn(_norm_words_reg_5_f32[5], _ring_u32_reg_38_f32[5], acc[0]);
                acc[0] = _fma_25;
                float _fma_26 = __fmaf_rn(_norm_words_reg_5_f32[6], _ring_u32_reg_38_f32[6], acc[0]);
                acc[0] = _fma_26;
                float _fma_27 = __fmaf_rn(_norm_words_reg_5_f32[7], _ring_u32_reg_38_f32[7], acc[0]);
                acc[0] = _fma_27;
                float acc_2[1];
                acc_2[0] = 0.0f;
                int word_3 = slot * 9216 + 3072 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_39[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_39[_lr] = _smem_ptr[(word_3) + _lr];
                }
                float _ring_u32_reg_39_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_39_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_39_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_39[_pair]));
                }
                float _fma_28 = __fmaf_rn(_norm_words_reg_3_f32[0], _ring_u32_reg_39_f32[0], acc_2[0]);
                acc_2[0] = _fma_28;
                float _fma_29 = __fmaf_rn(_norm_words_reg_3_f32[1], _ring_u32_reg_39_f32[1], acc_2[0]);
                acc_2[0] = _fma_29;
                float _fma_30 = __fmaf_rn(_norm_words_reg_3_f32[2], _ring_u32_reg_39_f32[2], acc_2[0]);
                acc_2[0] = _fma_30;
                float _fma_31 = __fmaf_rn(_norm_words_reg_3_f32[3], _ring_u32_reg_39_f32[3], acc_2[0]);
                acc_2[0] = _fma_31;
                float _fma_32 = __fmaf_rn(_norm_words_reg_3_f32[4], _ring_u32_reg_39_f32[4], acc_2[0]);
                acc_2[0] = _fma_32;
                float _fma_33 = __fmaf_rn(_norm_words_reg_3_f32[5], _ring_u32_reg_39_f32[5], acc_2[0]);
                acc_2[0] = _fma_33;
                float _fma_34 = __fmaf_rn(_norm_words_reg_3_f32[6], _ring_u32_reg_39_f32[6], acc_2[0]);
                acc_2[0] = _fma_34;
                float _fma_35 = __fmaf_rn(_norm_words_reg_3_f32[7], _ring_u32_reg_39_f32[7], acc_2[0]);
                acc_2[0] = _fma_35;
                int word_4 = slot * 9216 + 3072 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_40[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_40[_lr] = _smem_ptr[(word_4) + _lr];
                }
                float _ring_u32_reg_40_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_40_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_40_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_40[_pair]));
                }
                float _fma_36 = __fmaf_rn(_norm_words_reg_4_f32[0], _ring_u32_reg_40_f32[0], acc_2[0]);
                acc_2[0] = _fma_36;
                float _fma_37 = __fmaf_rn(_norm_words_reg_4_f32[1], _ring_u32_reg_40_f32[1], acc_2[0]);
                acc_2[0] = _fma_37;
                float _fma_38 = __fmaf_rn(_norm_words_reg_4_f32[2], _ring_u32_reg_40_f32[2], acc_2[0]);
                acc_2[0] = _fma_38;
                float _fma_39 = __fmaf_rn(_norm_words_reg_4_f32[3], _ring_u32_reg_40_f32[3], acc_2[0]);
                acc_2[0] = _fma_39;
                float _fma_40 = __fmaf_rn(_norm_words_reg_4_f32[4], _ring_u32_reg_40_f32[4], acc_2[0]);
                acc_2[0] = _fma_40;
                float _fma_41 = __fmaf_rn(_norm_words_reg_4_f32[5], _ring_u32_reg_40_f32[5], acc_2[0]);
                acc_2[0] = _fma_41;
                float _fma_42 = __fmaf_rn(_norm_words_reg_4_f32[6], _ring_u32_reg_40_f32[6], acc_2[0]);
                acc_2[0] = _fma_42;
                float _fma_43 = __fmaf_rn(_norm_words_reg_4_f32[7], _ring_u32_reg_40_f32[7], acc_2[0]);
                acc_2[0] = _fma_43;
                int word_5 = slot * 9216 + 3072 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_41[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_41[_lr] = _smem_ptr[(word_5) + _lr];
                }
                float _ring_u32_reg_41_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_41_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_41_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_41[_pair]));
                }
                float _fma_44 = __fmaf_rn(_norm_words_reg_5_f32[0], _ring_u32_reg_41_f32[0], acc_2[0]);
                acc_2[0] = _fma_44;
                float _fma_45 = __fmaf_rn(_norm_words_reg_5_f32[1], _ring_u32_reg_41_f32[1], acc_2[0]);
                acc_2[0] = _fma_45;
                float _fma_46 = __fmaf_rn(_norm_words_reg_5_f32[2], _ring_u32_reg_41_f32[2], acc_2[0]);
                acc_2[0] = _fma_46;
                float _fma_47 = __fmaf_rn(_norm_words_reg_5_f32[3], _ring_u32_reg_41_f32[3], acc_2[0]);
                acc_2[0] = _fma_47;
                float _fma_48 = __fmaf_rn(_norm_words_reg_5_f32[4], _ring_u32_reg_41_f32[4], acc_2[0]);
                acc_2[0] = _fma_48;
                float _fma_49 = __fmaf_rn(_norm_words_reg_5_f32[5], _ring_u32_reg_41_f32[5], acc_2[0]);
                acc_2[0] = _fma_49;
                float _fma_50 = __fmaf_rn(_norm_words_reg_5_f32[6], _ring_u32_reg_41_f32[6], acc_2[0]);
                acc_2[0] = _fma_50;
                float _fma_51 = __fmaf_rn(_norm_words_reg_5_f32[7], _ring_u32_reg_41_f32[7], acc_2[0]);
                acc_2[0] = _fma_51;
                float acc_6[1];
                acc_6[0] = 0.0f;
                int word_7 = slot * 9216 + 6144 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_42[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_42[_lr] = _smem_ptr[(word_7) + _lr];
                }
                float _ring_u32_reg_42_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_42_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_42_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_42[_pair]));
                }
                float _fma_52 = __fmaf_rn(_norm_words_reg_3_f32[0], _ring_u32_reg_42_f32[0], acc_6[0]);
                acc_6[0] = _fma_52;
                float _fma_53 = __fmaf_rn(_norm_words_reg_3_f32[1], _ring_u32_reg_42_f32[1], acc_6[0]);
                acc_6[0] = _fma_53;
                float _fma_54 = __fmaf_rn(_norm_words_reg_3_f32[2], _ring_u32_reg_42_f32[2], acc_6[0]);
                acc_6[0] = _fma_54;
                float _fma_55 = __fmaf_rn(_norm_words_reg_3_f32[3], _ring_u32_reg_42_f32[3], acc_6[0]);
                acc_6[0] = _fma_55;
                float _fma_56 = __fmaf_rn(_norm_words_reg_3_f32[4], _ring_u32_reg_42_f32[4], acc_6[0]);
                acc_6[0] = _fma_56;
                float _fma_57 = __fmaf_rn(_norm_words_reg_3_f32[5], _ring_u32_reg_42_f32[5], acc_6[0]);
                acc_6[0] = _fma_57;
                float _fma_58 = __fmaf_rn(_norm_words_reg_3_f32[6], _ring_u32_reg_42_f32[6], acc_6[0]);
                acc_6[0] = _fma_58;
                float _fma_59 = __fmaf_rn(_norm_words_reg_3_f32[7], _ring_u32_reg_42_f32[7], acc_6[0]);
                acc_6[0] = _fma_59;
                int word_8 = slot * 9216 + 6144 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_43[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_43[_lr] = _smem_ptr[(word_8) + _lr];
                }
                float _ring_u32_reg_43_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_43_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_43_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_43[_pair]));
                }
                float _fma_60 = __fmaf_rn(_norm_words_reg_4_f32[0], _ring_u32_reg_43_f32[0], acc_6[0]);
                acc_6[0] = _fma_60;
                float _fma_61 = __fmaf_rn(_norm_words_reg_4_f32[1], _ring_u32_reg_43_f32[1], acc_6[0]);
                acc_6[0] = _fma_61;
                float _fma_62 = __fmaf_rn(_norm_words_reg_4_f32[2], _ring_u32_reg_43_f32[2], acc_6[0]);
                acc_6[0] = _fma_62;
                float _fma_63 = __fmaf_rn(_norm_words_reg_4_f32[3], _ring_u32_reg_43_f32[3], acc_6[0]);
                acc_6[0] = _fma_63;
                float _fma_64 = __fmaf_rn(_norm_words_reg_4_f32[4], _ring_u32_reg_43_f32[4], acc_6[0]);
                acc_6[0] = _fma_64;
                float _fma_65 = __fmaf_rn(_norm_words_reg_4_f32[5], _ring_u32_reg_43_f32[5], acc_6[0]);
                acc_6[0] = _fma_65;
                float _fma_66 = __fmaf_rn(_norm_words_reg_4_f32[6], _ring_u32_reg_43_f32[6], acc_6[0]);
                acc_6[0] = _fma_66;
                float _fma_67 = __fmaf_rn(_norm_words_reg_4_f32[7], _ring_u32_reg_43_f32[7], acc_6[0]);
                acc_6[0] = _fma_67;
                int word_9 = slot * 9216 + 6144 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_44[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_44[_lr] = _smem_ptr[(word_9) + _lr];
                }
                float _ring_u32_reg_44_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_44_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_44_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_44[_pair]));
                }
                float _fma_68 = __fmaf_rn(_norm_words_reg_5_f32[0], _ring_u32_reg_44_f32[0], acc_6[0]);
                acc_6[0] = _fma_68;
                float _fma_69 = __fmaf_rn(_norm_words_reg_5_f32[1], _ring_u32_reg_44_f32[1], acc_6[0]);
                acc_6[0] = _fma_69;
                float _fma_70 = __fmaf_rn(_norm_words_reg_5_f32[2], _ring_u32_reg_44_f32[2], acc_6[0]);
                acc_6[0] = _fma_70;
                float _fma_71 = __fmaf_rn(_norm_words_reg_5_f32[3], _ring_u32_reg_44_f32[3], acc_6[0]);
                acc_6[0] = _fma_71;
                float _fma_72 = __fmaf_rn(_norm_words_reg_5_f32[4], _ring_u32_reg_44_f32[4], acc_6[0]);
                acc_6[0] = _fma_72;
                float _fma_73 = __fmaf_rn(_norm_words_reg_5_f32[5], _ring_u32_reg_44_f32[5], acc_6[0]);
                acc_6[0] = _fma_73;
                float _fma_74 = __fmaf_rn(_norm_words_reg_5_f32[6], _ring_u32_reg_44_f32[6], acc_6[0]);
                acc_6[0] = _fma_74;
                float _fma_75 = __fmaf_rn(_norm_words_reg_5_f32[7], _ring_u32_reg_44_f32[7], acc_6[0]);
                acc_6[0] = _fma_75;
                int upper = lane & 16;
                float send = ((upper != 0) ? acc[0] : acc_6[0]);
                float keep = ((upper != 0) ? acc_6[0] : acc[0]);
                float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, send, 16);
                float received = _shfl_xor_0;
                float kept = keep + received;
                float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, acc_2[0], 16);
                float other = _shfl_xor_1;
                float total_10 = acc_2[0] + other;
                int upper_11 = lane & 8;
                float send_12 = ((upper_11 != 0) ? kept : total_10);
                float keep_13 = ((upper_11 != 0) ? total_10 : kept);
                float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, send_12, 8);
                float received_14 = _shfl_xor_2;
                float kept_15 = keep_13 + received_14;
                float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, kept_15, 4);
                float other_16 = _shfl_xor_3;
                float total_17 = kept_15 + other_16;
                float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, total_17, 2);
                float other_18 = _shfl_xor_4;
                float total_19 = total_17 + other_18;
                float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, total_19, 1);
                float other_20 = _shfl_xor_5;
                float total_21 = total_19 + other_20;
                int entry = lane >> 3;
                if ((lane & 7) == 0 && entry < 3) {
                    partials[warp * 168 + page * 3 + entry] = total_21;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(ring_empty_addr + (slot) * 8);
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid == 0) {
                ticket_slot[0] = launch_ticket;
            }
            int rows = pages * 3;
            rows = processed * 3;
            int first_row = first_page * 3;
            float best = -GLM53_INF;
            int best_index = 2147483647;
            if (rows > tid) {
                float logit = partials[tid];
                logit = logit + partials[168 + tid];
                logit = logit + partials[336 + tid];
                logit = logit + partials[504 + tid];
                logit = logit + partials[672 + tid];
                logit = logit + partials[840 + tid];
                logit = logit + partials[1008 + tid];
                logit = logit + partials[1176 + tid];
                int row = first_row + tid;
                if (tid >= pages * 3) {
                    int tail_page = page_ids[tid / 3];
                    row = tail_page * 3 + tid % 3;
                }
                if (row < 19360) {
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(logit);
                    best = (float)_cvt_bf16_0;
                    Logits[row] = best;
                    best_index = row;
                }
            }
            float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, best, 16);
            float other_1 = _shfl_xor_6;
            int _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, best_index, 16);
            int other_index = _shfl_xor_7;
            int better = (int)(other_1 > best || other_1 == best && other_index < best_index);
            float new_value = ((better != 0) ? other_1 : best);
            int new_index = ((better != 0) ? other_index : best_index);
            float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, new_value, 8);
            float other_8 = _shfl_xor_8;
            int _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, new_index, 8);
            int other_index_9 = _shfl_xor_9;
            int better_10 = (int)(other_8 > new_value || other_8 == new_value && other_index_9 < new_index);
            float new_value_11 = ((better_10 != 0) ? other_8 : new_value);
            int new_index_12 = ((better_10 != 0) ? other_index_9 : new_index);
            float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, new_value_11, 4);
            float other_13 = _shfl_xor_10;
            int _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, new_index_12, 4);
            int other_index_14 = _shfl_xor_11;
            int better_15 = (int)(other_13 > new_value_11 || other_13 == new_value_11 && other_index_14 < new_index_12);
            float new_value_16 = ((better_15 != 0) ? other_13 : new_value_11);
            int new_index_17 = ((better_15 != 0) ? other_index_14 : new_index_12);
            float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, new_value_16, 2);
            float other_18_1 = _shfl_xor_12;
            int _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, new_index_17, 2);
            int other_index_19 = _shfl_xor_13;
            int better_20 = (int)(other_18_1 > new_value_16 || other_18_1 == new_value_16 && other_index_19 < new_index_17);
            float new_value_21 = ((better_20 != 0) ? other_18_1 : new_value_16);
            int new_index_22 = ((better_20 != 0) ? other_index_19 : new_index_17);
            float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, new_value_21, 1);
            float other_23 = _shfl_xor_14;
            int _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, new_index_22, 1);
            int other_index_24 = _shfl_xor_15;
            int better_25 = (int)(other_23 > new_value_21 || other_23 == new_value_21 && other_index_24 < new_index_22);
            float new_value_26 = ((better_25 != 0) ? other_23 : new_value_21);
            int new_index_27 = ((better_25 != 0) ? other_index_24 : new_index_22);
            best = new_value_26;
            best_index = new_index_27;
            if (lane == 0) {
                scratch[warp * 2] = best;
                scratch_i32[warp * 2 + 1] = best_index;
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 1) {
                float cta_best = scratch[tid * 16];
                int cta_index = scratch_i32[tid * 16 + 1];
                float other_0 = scratch[(tid * 8 + 1) * 2];
                int other_index_1 = scratch_i32[(tid * 8 + 1) * 2 + 1];
                if (other_0 > cta_best || other_0 == cta_best && other_index_1 < cta_index) {
                    cta_best = other_0;
                    cta_index = other_index_1;
                }
                float other_2 = scratch[(tid * 8 + 2) * 2];
                int other_index_3 = scratch_i32[(tid * 8 + 2) * 2 + 1];
                if (other_2 > cta_best || other_2 == cta_best && other_index_3 < cta_index) {
                    cta_best = other_2;
                    cta_index = other_index_3;
                }
                float other_4 = scratch[(tid * 8 + 3) * 2];
                int other_index_5 = scratch_i32[(tid * 8 + 3) * 2 + 1];
                if (other_4 > cta_best || other_4 == cta_best && other_index_5 < cta_index) {
                    cta_best = other_4;
                    cta_index = other_index_5;
                }
                float other_6 = scratch[(tid * 8 + 4) * 2];
                int other_index_7 = scratch_i32[(tid * 8 + 4) * 2 + 1];
                if (other_6 > cta_best || other_6 == cta_best && other_index_7 < cta_index) {
                    cta_best = other_6;
                    cta_index = other_index_7;
                }
                float other_9 = scratch[(tid * 8 + 5) * 2];
                int other_index_10 = scratch_i32[(tid * 8 + 5) * 2 + 1];
                if (other_9 > cta_best || other_9 == cta_best && other_index_10 < cta_index) {
                    cta_best = other_9;
                    cta_index = other_index_10;
                }
                float other_11 = scratch[(tid * 8 + 6) * 2];
                int other_index_12 = scratch_i32[(tid * 8 + 6) * 2 + 1];
                if (other_11 > cta_best || other_11 == cta_best && other_index_12 < cta_index) {
                    cta_best = other_11;
                    cta_index = other_index_12;
                }
                float other_14 = scratch[(tid * 8 + 7) * 2];
                int other_index_15 = scratch_i32[(tid * 8 + 7) * 2 + 1];
                if (other_14 > cta_best || other_14 == cta_best && other_index_15 < cta_index) {
                    cta_best = other_14;
                    cta_index = other_index_15;
                }
                Partials[(tid * 148 + bid) * 2] = __as_u32(cta_best);
                Partials[(tid * 148 + bid) * 2 + 1] = (unsigned int)cta_index;
                unsigned int record_epoch = ticket_slot[0] / 148;
                unsigned int record_tag = (128 | record_epoch + 1 & 127) << 24;
                int record_word = 1 + (tid * 148 + bid) * 2;
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Done) + (record_word))), "r"(static_cast<unsigned int>(record_tag | __as_u32(cta_best) >> 16)) : "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Done) + (record_word + 1))), "r"(static_cast<unsigned int>(record_tag | (unsigned int)cta_index & 65535)) : "memory");
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            unsigned int old = ticket_slot[0];
            int reducing = (int)(old % 148 == 147);
            reducing = (int)(bid == 0);
            int exchanging = reducing & (int)(warp == 0);
            if (exchanging != 0) {
                unsigned int epoch = old / 148;
                unsigned int tag = epoch + 1;
                int parity = (int)(epoch % 2);
                unsigned int record_tag8 = 128 | tag & 127;
                unsigned int polled_words[10];
                polled_words[0] = 0;
                polled_words[1] = 0;
                polled_words[2] = 0;
                polled_words[3] = 0;
                polled_words[4] = 0;
                polled_words[5] = 0;
                polled_words[6] = 0;
                polled_words[7] = 0;
                polled_words[8] = 0;
                polled_words[9] = 0;
                for (int poll = 0; poll < 1; poll += 0) {
                    int ready = 1;
                    int cta = lane;
                    if (cta < 148) {
                        int record_at = 1 + cta * 2;
                        uint32_t _relaxed_ld_0;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Done + record_at) : "memory");
                        polled_words[0] = _relaxed_ld_0;
                        uint32_t _relaxed_ld_1;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Done + (record_at + 1)) : "memory");
                        polled_words[1] = _relaxed_ld_1;
                        ready = ready & (int)(polled_words[0] >> 24 == record_tag8 && polled_words[1] >> 24 == record_tag8);
                    }
                    int cta_0 = lane + 32;
                    if (cta_0 < 148) {
                        int record_at_1 = 1 + cta_0 * 2;
                        uint32_t _relaxed_ld_2;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Done + record_at_1) : "memory");
                        polled_words[2] = _relaxed_ld_2;
                        uint32_t _relaxed_ld_3;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_3) : "l"(Done + (record_at_1 + 1)) : "memory");
                        polled_words[3] = _relaxed_ld_3;
                        ready = ready & (int)(polled_words[2] >> 24 == record_tag8 && polled_words[3] >> 24 == record_tag8);
                    }
                    int cta_1 = lane + 64;
                    if (cta_1 < 148) {
                        int record_at_2 = 1 + cta_1 * 2;
                        uint32_t _relaxed_ld_4;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_4) : "l"(Done + record_at_2) : "memory");
                        polled_words[4] = _relaxed_ld_4;
                        uint32_t _relaxed_ld_5;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_5) : "l"(Done + (record_at_2 + 1)) : "memory");
                        polled_words[5] = _relaxed_ld_5;
                        ready = ready & (int)(polled_words[4] >> 24 == record_tag8 && polled_words[5] >> 24 == record_tag8);
                    }
                    int cta_2 = lane + 96;
                    if (cta_2 < 148) {
                        int record_at_3 = 1 + cta_2 * 2;
                        uint32_t _relaxed_ld_6;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_6) : "l"(Done + record_at_3) : "memory");
                        polled_words[6] = _relaxed_ld_6;
                        uint32_t _relaxed_ld_7;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_7) : "l"(Done + (record_at_3 + 1)) : "memory");
                        polled_words[7] = _relaxed_ld_7;
                        ready = ready & (int)(polled_words[6] >> 24 == record_tag8 && polled_words[7] >> 24 == record_tag8);
                    }
                    int cta_3 = lane + 128;
                    if (cta_3 < 148) {
                        int record_at_4 = 1 + cta_3 * 2;
                        uint32_t _relaxed_ld_8;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_8) : "l"(Done + record_at_4) : "memory");
                        polled_words[8] = _relaxed_ld_8;
                        uint32_t _relaxed_ld_9;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_9) : "l"(Done + (record_at_4 + 1)) : "memory");
                        polled_words[9] = _relaxed_ld_9;
                        ready = ready & (int)(polled_words[8] >> 24 == record_tag8 && polled_words[9] >> 24 == record_tag8);
                    }
                    int _vote_1 = __all_sync(0xFFFFFFFF, ready != 0);
                    if (_vote_1 != 0) {
                        break;
                    }
                }
                float rank_best = -GLM53_INF;
                int rank_index = 2147483647;
                int cta_4 = lane;
                if (cta_4 < 148) {
                    unsigned int value_word = (polled_words[0] & 65535) << 16;
                    unsigned int index_word = polled_words[1] & 65535;
                    float value = __uint_as_float(value_word);
                    int index = (int)index_word;
                    if (index == 65535) {
                        index = 2147483647;
                    }
                    if (value > rank_best || value == rank_best && index < rank_index) {
                        rank_best = value;
                        rank_index = index;
                    }
                }
                int cta_0_1 = lane + 32;
                if (cta_0_1 < 148) {
                    unsigned int value_word_1 = (polled_words[2] & 65535) << 16;
                    unsigned int index_word_1 = polled_words[3] & 65535;
                    float value_1 = __uint_as_float(value_word_1);
                    int index_1 = (int)index_word_1;
                    if (index_1 == 65535) {
                        index_1 = 2147483647;
                    }
                    if (value_1 > rank_best || value_1 == rank_best && index_1 < rank_index) {
                        rank_best = value_1;
                        rank_index = index_1;
                    }
                }
                int cta_1_1 = lane + 64;
                if (cta_1_1 < 148) {
                    unsigned int value_word_2 = (polled_words[4] & 65535) << 16;
                    unsigned int index_word_2 = polled_words[5] & 65535;
                    float value_2 = __uint_as_float(value_word_2);
                    int index_2 = (int)index_word_2;
                    if (index_2 == 65535) {
                        index_2 = 2147483647;
                    }
                    if (value_2 > rank_best || value_2 == rank_best && index_2 < rank_index) {
                        rank_best = value_2;
                        rank_index = index_2;
                    }
                }
                int cta_2_1 = lane + 96;
                if (cta_2_1 < 148) {
                    unsigned int value_word_3 = (polled_words[6] & 65535) << 16;
                    unsigned int index_word_3 = polled_words[7] & 65535;
                    float value_3 = __uint_as_float(value_word_3);
                    int index_3 = (int)index_word_3;
                    if (index_3 == 65535) {
                        index_3 = 2147483647;
                    }
                    if (value_3 > rank_best || value_3 == rank_best && index_3 < rank_index) {
                        rank_best = value_3;
                        rank_index = index_3;
                    }
                }
                int cta_3_1 = lane + 128;
                if (cta_3_1 < 148) {
                    unsigned int value_word_4 = (polled_words[8] & 65535) << 16;
                    unsigned int index_word_4 = polled_words[9] & 65535;
                    float value_4 = __uint_as_float(value_word_4);
                    int index_4 = (int)index_word_4;
                    if (index_4 == 65535) {
                        index_4 = 2147483647;
                    }
                    if (value_4 > rank_best || value_4 == rank_best && index_4 < rank_index) {
                        rank_best = value_4;
                        rank_index = index_4;
                    }
                }
                float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, rank_best, 16);
                float other_4_1 = _shfl_xor_16;
                int _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, rank_index, 16);
                int other_index_5_1 = _shfl_xor_17;
                int better_6 = (int)(other_4_1 > rank_best || other_4_1 == rank_best && other_index_5_1 < rank_index);
                float new_value_7 = ((better_6 != 0) ? other_4_1 : rank_best);
                int new_index_8 = ((better_6 != 0) ? other_index_5_1 : rank_index);
                float _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, new_value_7, 8);
                float other_9_1 = _shfl_xor_18;
                int _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, new_index_8, 8);
                int other_index_10_1 = _shfl_xor_19;
                int better_11 = (int)(other_9_1 > new_value_7 || other_9_1 == new_value_7 && other_index_10_1 < new_index_8);
                float new_value_12 = ((better_11 != 0) ? other_9_1 : new_value_7);
                int new_index_13 = ((better_11 != 0) ? other_index_10_1 : new_index_8);
                float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, new_value_12, 4);
                float other_14_1 = _shfl_xor_20;
                int _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, new_index_13, 4);
                int other_index_15_1 = _shfl_xor_21;
                int better_16 = (int)(other_14_1 > new_value_12 || other_14_1 == new_value_12 && other_index_15_1 < new_index_13);
                float new_value_17 = ((better_16 != 0) ? other_14_1 : new_value_12);
                int new_index_18 = ((better_16 != 0) ? other_index_15_1 : new_index_13);
                float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, new_value_17, 2);
                float other_19 = _shfl_xor_22;
                int _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, new_index_18, 2);
                int other_index_20 = _shfl_xor_23;
                int better_21 = (int)(other_19 > new_value_17 || other_19 == new_value_17 && other_index_20 < new_index_18);
                float new_value_22 = ((better_21 != 0) ? other_19 : new_value_17);
                int new_index_23 = ((better_21 != 0) ? other_index_20 : new_index_18);
                float _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, new_value_22, 1);
                float other_24 = _shfl_xor_24;
                int _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, new_index_23, 1);
                int other_index_25 = _shfl_xor_25;
                int better_26 = (int)(other_24 > new_value_22 || other_24 == new_value_22 && other_index_25 < new_index_23);
                float new_value_27 = ((better_26 != 0) ? other_24 : new_value_22);
                int new_index_28 = ((better_26 != 0) ? other_index_25 : new_index_23);
                unsigned int outgoing[4];
                outgoing[0] = __as_u32(new_value_27);
                outgoing[1] = (unsigned int)(peer_rank * 19360 + new_index_28);
                outgoing[2] = tag;
                outgoing[3] = tag;
                if (lane == 0) {
                    RankRecord[0] = outgoing[0];
                    RankRecord[1] = outgoing[1];
                    RankRecord[2] = outgoing[2];
                    RankRecord[3] = outgoing[3];
                }
                int record = (parity * 8 + peer_rank) * 4 * 16;
                if (lane < 8) {
                    unsigned long long base_1 = peer_base0;
                    if (lane == 1) {
                        base_1 = peer_base1;
                    }
                    if (lane == 2) {
                        base_1 = peer_base2;
                    }
                    if (lane == 3) {
                        base_1 = peer_base3;
                    }
                    if (lane == 4) {
                        base_1 = peer_base4;
                    }
                    if (lane == 5) {
                        base_1 = peer_base5;
                    }
                    if (lane == 6) {
                        base_1 = peer_base6;
                    }
                    if (lane == 7) {
                        base_1 = peer_base7;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_1 + (unsigned long long)record)), "r"((outgoing)[0]), "r"((outgoing)[1]), "r"((outgoing)[2]), "r"((outgoing)[3]) : "memory");
                }
                int source = (parity * 8 + lane) * 4 * 16;
                unsigned int received_bits = 0;
                unsigned int received_index = 0;
                for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                    int ready_1 = 1;
                    if (lane < 8) {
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
                        if (peer_rank == 4) {
                            base_2 = peer_base4;
                        }
                        if (peer_rank == 5) {
                            base_2 = peer_base5;
                        }
                        if (peer_rank == 6) {
                            base_2 = peer_base6;
                        }
                        if (peer_rank == 7) {
                            base_2 = peer_base7;
                        }
                        uint32_t _sysv_ld_0[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_2 + (unsigned long long)source)) : "memory");
                        ready_1 = (int)(_sysv_ld_0[2] == tag && _sysv_ld_0[3] == tag);
                        received_bits = _sysv_ld_0[0];
                        received_index = _sysv_ld_0[1];
                    }
                    int _vote_2 = __all_sync(0xFFFFFFFF, ready_1 != 0);
                    if (_vote_2 != 0) {
                        break;
                    }
                }
                float winner = -GLM53_INF;
                int winner_index = 2147483647;
                if (lane < 8) {
                    winner = __uint_as_float(received_bits);
                    winner_index = (int)received_index;
                }
                float _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, winner, 16);
                float other_29 = _shfl_xor_26;
                int _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, winner_index, 16);
                int other_index_30 = _shfl_xor_27;
                int better_31 = (int)(other_29 > winner || other_29 == winner && other_index_30 < winner_index);
                float new_value_32 = ((better_31 != 0) ? other_29 : winner);
                int new_index_33 = ((better_31 != 0) ? other_index_30 : winner_index);
                float _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, new_value_32, 8);
                float other_34 = _shfl_xor_28;
                int _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, new_index_33, 8);
                int other_index_35 = _shfl_xor_29;
                int better_36 = (int)(other_34 > new_value_32 || other_34 == new_value_32 && other_index_35 < new_index_33);
                float new_value_37 = ((better_36 != 0) ? other_34 : new_value_32);
                int new_index_38 = ((better_36 != 0) ? other_index_35 : new_index_33);
                float _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, new_value_37, 4);
                float other_39 = _shfl_xor_30;
                int _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, new_index_38, 4);
                int other_index_40 = _shfl_xor_31;
                int better_41 = (int)(other_39 > new_value_37 || other_39 == new_value_37 && other_index_40 < new_index_38);
                float new_value_42 = ((better_41 != 0) ? other_39 : new_value_37);
                int new_index_43 = ((better_41 != 0) ? other_index_40 : new_index_38);
                float _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, new_value_42, 2);
                float other_44 = _shfl_xor_32;
                int _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, new_index_43, 2);
                int other_index_45 = _shfl_xor_33;
                int better_46 = (int)(other_44 > new_value_42 || other_44 == new_value_42 && other_index_45 < new_index_43);
                float new_value_47 = ((better_46 != 0) ? other_44 : new_value_42);
                int new_index_48 = ((better_46 != 0) ? other_index_45 : new_index_43);
                float _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, new_value_47, 1);
                float other_49 = _shfl_xor_34;
                int _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, new_index_48, 1);
                int other_index_50 = _shfl_xor_35;
                int better_51 = (int)(other_49 > new_value_47 || other_49 == new_value_47 && other_index_50 < new_index_48);
                float new_value_52 = ((better_51 != 0) ? other_49 : new_value_47);
                int new_index_53 = ((better_51 != 0) ? other_index_50 : new_index_48);
                winner = new_value_52;
                winner_index = new_index_53;
                if (lane == 0) {
                    Winner[0] = __as_u32(winner);
                    Winner[1] = (unsigned int)winner_index;
                    Tokens[0] = winner_index;
                }
            }
            if (bid <= 24) {
                unsigned int ep_epoch = ticket_slot[0] / 148;
                unsigned int ep_generation = ep_epoch + 1;
                unsigned int ep_tag8 = 128 | ep_generation & 127;
                int ep_parity = (int)(ep_generation % 2);
                int ep_element = (bid - 1) * 256 + tid;
                float ep_halves[4];
                ep_halves[0] = 0.0f;
                ep_halves[1] = 0.0f;
                ep_halves[2] = 0.0f;
                ep_halves[3] = 0.0f;
                if (bid >= 1) {
                    int ep_upper = (int)(ep_element >= 3072);
                    int ep_local = ep_element - ep_upper * 3072;
                    int ep_cta = ep_local / 48;
                    int ep_row = ep_local % 48;
                    int ep_within = ep_row % 6;
                    unsigned long long base_3 = peer_base0;
                    if (peer_rank == 1) {
                        base_3 = peer_base1;
                    }
                    if (peer_rank == 2) {
                        base_3 = peer_base2;
                    }
                    if (peer_rank == 3) {
                        base_3 = peer_base3;
                    }
                    if (peer_rank == 4) {
                        base_3 = peer_base4;
                    }
                    if (peer_rank == 5) {
                        base_3 = peer_base5;
                    }
                    if (peer_rank == 6) {
                        base_3 = peer_base6;
                    }
                    if (peer_rank == 7) {
                        base_3 = peer_base7;
                    }
                    unsigned int ep_received[12];
                    #pragma unroll 1
                    for (int _poll = 0; _poll < 1; _poll += 0) {
                        uint32_t _sysv_ld_1[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_1[0]), "=r"(_sysv_ld_1[1]), "=r"(_sysv_ld_1[2]), "=r"(_sysv_ld_1[3]) : "l"(reinterpret_cast<unsigned int*>(base_3 + 4096) + ((((ep_parity * 8 + ep_upper) * 64 + ep_cta) * 8 + ep_row / 6) * 4)) : "memory");
                        uint32_t _sysv_ld_2[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(base_3 + 4096) + ((((ep_parity * 8 + 2 + ep_upper) * 64 + ep_cta) * 8 + ep_row / 6) * 4)) : "memory");
                        uint32_t _sysv_ld_3[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_3[0]), "=r"(_sysv_ld_3[1]), "=r"(_sysv_ld_3[2]), "=r"(_sysv_ld_3[3]) : "l"(reinterpret_cast<unsigned int*>(base_3 + 4096) + ((((ep_parity * 8 + 4 + ep_upper) * 64 + ep_cta) * 8 + ep_row / 6) * 4)) : "memory");
                        uint32_t _sysv_ld_4[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_4[0]), "=r"(_sysv_ld_4[1]), "=r"(_sysv_ld_4[2]), "=r"(_sysv_ld_4[3]) : "l"(reinterpret_cast<unsigned int*>(base_3 + 4096) + ((((ep_parity * 8 + 6 + ep_upper) * 64 + ep_cta) * 8 + ep_row / 6) * 4)) : "memory");
                        unsigned int stale = 0;
                        stale = stale | _sysv_ld_1[0] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_1[1] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_1[2] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_1[3] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_2[0] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_2[1] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_2[2] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_2[3] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_3[0] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_3[1] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_3[2] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_3[3] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_4[0] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_4[1] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_4[2] >> 24 ^ ep_tag8;
                        stale = stale | _sysv_ld_4[3] >> 24 ^ ep_tag8;
                        if (stale == 0) {
                            ep_received[0] = _sysv_ld_1[0] & 16777215 | _sysv_ld_1[1] << 24;
                            ep_received[1] = _sysv_ld_1[1] >> 8 & 65535 | _sysv_ld_1[2] << 16;
                            ep_received[2] = _sysv_ld_1[2] >> 16 & 255 | _sysv_ld_1[3] << 8;
                            ep_received[3] = _sysv_ld_2[0] & 16777215 | _sysv_ld_2[1] << 24;
                            ep_received[4] = _sysv_ld_2[1] >> 8 & 65535 | _sysv_ld_2[2] << 16;
                            ep_received[5] = _sysv_ld_2[2] >> 16 & 255 | _sysv_ld_2[3] << 8;
                            ep_received[6] = _sysv_ld_3[0] & 16777215 | _sysv_ld_3[1] << 24;
                            ep_received[7] = _sysv_ld_3[1] >> 8 & 65535 | _sysv_ld_3[2] << 16;
                            ep_received[8] = _sysv_ld_3[2] >> 16 & 255 | _sysv_ld_3[3] << 8;
                            ep_received[9] = _sysv_ld_4[0] & 16777215 | _sysv_ld_4[1] << 24;
                            ep_received[10] = _sysv_ld_4[1] >> 8 & 65535 | _sysv_ld_4[2] << 16;
                            ep_received[11] = _sysv_ld_4[2] >> 16 & 255 | _sysv_ld_4[3] << 8;
                            break;
                        }
                    }
                    unsigned int ep_pair = ep_received[0];
                    if (ep_within >= 2) {
                        ep_pair = ep_received[1];
                    }
                    if (ep_within >= 4) {
                        ep_pair = ep_received[2];
                    }
                    unsigned int ep_bits = ((ep_within % 2 == 1) ? ep_pair & 4294901760u : ep_pair << 16);
                    ep_halves[0] = __uint_as_float(ep_bits);
                    unsigned int ep_pair_0 = ep_received[3];
                    if (ep_within >= 2) {
                        ep_pair_0 = ep_received[4];
                    }
                    if (ep_within >= 4) {
                        ep_pair_0 = ep_received[5];
                    }
                    unsigned int ep_bits_1 = ((ep_within % 2 == 1) ? ep_pair_0 & 4294901760u : ep_pair_0 << 16);
                    ep_halves[1] = __uint_as_float(ep_bits_1);
                    unsigned int ep_pair_2 = ep_received[6];
                    if (ep_within >= 2) {
                        ep_pair_2 = ep_received[7];
                    }
                    if (ep_within >= 4) {
                        ep_pair_2 = ep_received[8];
                    }
                    unsigned int ep_bits_3 = ((ep_within % 2 == 1) ? ep_pair_2 & 4294901760u : ep_pair_2 << 16);
                    ep_halves[2] = __uint_as_float(ep_bits_3);
                    unsigned int ep_pair_4 = ep_received[9];
                    if (ep_within >= 2) {
                        ep_pair_4 = ep_received[10];
                    }
                    if (ep_within >= 4) {
                        ep_pair_4 = ep_received[11];
                    }
                    unsigned int ep_bits_5 = ((ep_within % 2 == 1) ? ep_pair_4 & 4294901760u : ep_pair_4 << 16);
                    ep_halves[3] = __uint_as_float(ep_bits_5);
                }
                int ep_source = ((int)(ep_epoch % 2) * 8 + lane) * 4 * 16;
                unsigned int ep_bits_w = 0;
                unsigned int ep_index_w = 0;
                for (int ep_poll = 0; ep_poll < 1; ep_poll += 0) {
                    int ep_ready = 1;
                    if (lane < 8) {
                        unsigned long long base_4 = peer_base0;
                        if (peer_rank == 1) {
                            base_4 = peer_base1;
                        }
                        if (peer_rank == 2) {
                            base_4 = peer_base2;
                        }
                        if (peer_rank == 3) {
                            base_4 = peer_base3;
                        }
                        if (peer_rank == 4) {
                            base_4 = peer_base4;
                        }
                        if (peer_rank == 5) {
                            base_4 = peer_base5;
                        }
                        if (peer_rank == 6) {
                            base_4 = peer_base6;
                        }
                        if (peer_rank == 7) {
                            base_4 = peer_base7;
                        }
                        uint32_t _sysv_ld_5[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_5[0]), "=r"(_sysv_ld_5[1]), "=r"(_sysv_ld_5[2]), "=r"(_sysv_ld_5[3]) : "l"(reinterpret_cast<unsigned int*>(base_4 + (unsigned long long)ep_source)) : "memory");
                        ep_ready = (int)(_sysv_ld_5[2] == ep_generation && _sysv_ld_5[3] == ep_generation);
                        ep_bits_w = _sysv_ld_5[0];
                        ep_index_w = _sysv_ld_5[1];
                    }
                    int _vote_3 = __all_sync(0xFFFFFFFF, ep_ready != 0);
                    if (_vote_3 != 0) {
                        break;
                    }
                }
                float ep_value = -GLM53_INF;
                int ep_winner = 2147483647;
                if (lane < 8) {
                    ep_value = __uint_as_float(ep_bits_w);
                    ep_winner = (int)ep_index_w;
                }
                float _shfl_xor_36 = __shfl_xor_sync(0xFFFFFFFF, ep_value, 16);
                float other_0_1 = _shfl_xor_36;
                int _shfl_xor_37 = __shfl_xor_sync(0xFFFFFFFF, ep_winner, 16);
                int other_index_1_1 = _shfl_xor_37;
                int better_2 = (int)(other_0_1 > ep_value || other_0_1 == ep_value && other_index_1_1 < ep_winner);
                float new_value_3 = ((better_2 != 0) ? other_0_1 : ep_value);
                int new_index_4 = ((better_2 != 0) ? other_index_1_1 : ep_winner);
                float _shfl_xor_38 = __shfl_xor_sync(0xFFFFFFFF, new_value_3, 8);
                float other_5 = _shfl_xor_38;
                int _shfl_xor_39 = __shfl_xor_sync(0xFFFFFFFF, new_index_4, 8);
                int other_index_6 = _shfl_xor_39;
                int better_7 = (int)(other_5 > new_value_3 || other_5 == new_value_3 && other_index_6 < new_index_4);
                float new_value_8 = ((better_7 != 0) ? other_5 : new_value_3);
                int new_index_9 = ((better_7 != 0) ? other_index_6 : new_index_4);
                float _shfl_xor_40 = __shfl_xor_sync(0xFFFFFFFF, new_value_8, 4);
                float other_10 = _shfl_xor_40;
                int _shfl_xor_41 = __shfl_xor_sync(0xFFFFFFFF, new_index_9, 4);
                int other_index_11 = _shfl_xor_41;
                int better_12 = (int)(other_10 > new_value_8 || other_10 == new_value_8 && other_index_11 < new_index_9);
                float new_value_13 = ((better_12 != 0) ? other_10 : new_value_8);
                int new_index_14 = ((better_12 != 0) ? other_index_11 : new_index_9);
                float _shfl_xor_42 = __shfl_xor_sync(0xFFFFFFFF, new_value_13, 2);
                float other_15 = _shfl_xor_42;
                int _shfl_xor_43 = __shfl_xor_sync(0xFFFFFFFF, new_index_14, 2);
                int other_index_16 = _shfl_xor_43;
                int better_17 = (int)(other_15 > new_value_13 || other_15 == new_value_13 && other_index_16 < new_index_14);
                float new_value_18 = ((better_17 != 0) ? other_15 : new_value_13);
                int new_index_19 = ((better_17 != 0) ? other_index_16 : new_index_14);
                float _shfl_xor_44 = __shfl_xor_sync(0xFFFFFFFF, new_value_18, 1);
                float other_20_1 = _shfl_xor_44;
                int _shfl_xor_45 = __shfl_xor_sync(0xFFFFFFFF, new_index_19, 1);
                int other_index_21 = _shfl_xor_45;
                int better_22 = (int)(other_20_1 > new_value_18 || other_20_1 == new_value_18 && other_index_21 < new_index_19);
                float new_value_23 = ((better_22 != 0) ? other_20_1 : new_value_18);
                int new_index_24 = ((better_22 != 0) ? other_index_21 : new_index_19);
                ep_value = new_value_23;
                ep_winner = new_index_24;
                if (bid >= 1) {
                    float ep_total = HtdsTable[ep_winner * 6144 + ep_element];
                    ep_total = ep_total + ep_halves[0];
                    ep_total = ep_total + ep_halves[1];
                    ep_total = ep_total + ep_halves[2];
                    ep_total = ep_total + ep_halves[3];
                    __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(ep_total);
                    HtdsOut[ep_element] = _cvt_bf16_1;
                }
                if (bid == 0) {
                    if (tid < 32) {
                        int select_accept = DutyAccept[0];
                        int select_own = 0;
                        if (lane == 0) {
                            select_own = DutyPosition[0] + select_accept + 1;
                        }
                        int _shfl_0 = __shfl_sync(0xFFFFFFFF, select_own, 0);
                        int select_next = _shfl_0;
                        if (lane == 0) {
                            DutyTokenIds[0] = DutyCatchupTokens[select_accept];
                            DutyTokenIds[1] = ep_winner;
                            DutyPosition[0] = select_next;
                            DutyPosition0[0] = select_next;
                            DutyPosition1[0] = select_next + 1;
                        }
                        DutyFreq[lane] = DutyRope[select_next * 64 + lane];
                        DutyFreq[32 + lane] = DutyRope[select_next * 64 + 32 + lane];
                    }
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            int first_page_1 = bid * 5624 / 148;
            int pages_1 = (bid + 1) * 5624 / 148 - first_page_1;
            int loader_extra = 0;
            if (bid < 64) {
                loader_extra = 6;
            }
            int loader_static = pages_1;
            #pragma unroll
            for (int page_1 = 0; page_1 < 4; page_1++) {
                int slot_1 = (page_1 + loader_extra * (int)(loader_static <= page_1)) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1) * 8, (page_1 + loader_extra * (int)(loader_static <= page_1)) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0) : "l"(LmHead + (unsigned long long)((first_page_1 + page_1) * 36864)), "r"(36864), "r"(36864));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1) * 8, 36864);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(LmHead) + ((unsigned long long)((first_page_1 + page_1) * 36864) * (unsigned long long)1))), "r"((uint32_t)(36864)),
                               "r"(ring_full_addr + (slot_1) * 8), "l"(l2_range_policy_0) : "memory");
                    }
                }
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            for (int page_2 = 4; page_2 < pages_1; page_2++) {
                int slot_2 = (page_2 + loader_extra * (int)(loader_static <= page_2)) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2) * 8, (page_2 + loader_extra * (int)(loader_static <= page_2)) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_1;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_1) : "l"(LmHead + (unsigned long long)((first_page_1 + page_2) * 36864)), "r"(36864), "r"(36864));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_2) * 8, 36864);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_2 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(LmHead) + ((unsigned long long)((first_page_1 + page_2) * 36864) * (unsigned long long)1))), "r"((uint32_t)(36864)),
                               "r"(ring_full_addr + (slot_2) * 8), "l"(l2_range_policy_0_1) : "memory");
                    }
                }
            }
            if (bid < 64) {
                int slot_3 = pages_1 % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_3) * 8, pages_1 / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_2;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_2) : "l"(HtdsPages + (unsigned long long)(bid * 6 * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_3) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_3 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(HtdsPages) + ((unsigned long long)(bid * 6 * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_3) * 8), "l"(l2_range_policy_0_2) : "memory");
                    }
                }
                int slot_0 = (pages_1 + 1) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_0) * 8, (pages_1 + 1) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_3;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_3) : "l"(HtdsPages + (unsigned long long)((bid * 6 + 1) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_0) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_0 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(HtdsPages) + ((unsigned long long)((bid * 6 + 1) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_0) * 8), "l"(l2_range_policy_0_3) : "memory");
                    }
                }
                int slot_1_1 = (pages_1 + 2) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1_1) * 8, (pages_1 + 2) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_4;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_4) : "l"(HtdsPages + (unsigned long long)((bid * 6 + 2) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1_1) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_1_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(HtdsPages) + ((unsigned long long)((bid * 6 + 2) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_1_1) * 8), "l"(l2_range_policy_0_4) : "memory");
                    }
                }
                int slot_2_1 = (pages_1 + 3) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2_1) * 8, (pages_1 + 3) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_5;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_5) : "l"(HtdsPages + (unsigned long long)((bid * 6 + 3) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_2_1) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_2_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(HtdsPages) + ((unsigned long long)((bid * 6 + 3) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_2_1) * 8), "l"(l2_range_policy_0_5) : "memory");
                    }
                }
                int slot_3_1 = (pages_1 + 4) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_3_1) * 8, (pages_1 + 4) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_6;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_6) : "l"(HtdsPages + (unsigned long long)((bid * 6 + 4) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_3_1) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_3_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(HtdsPages) + ((unsigned long long)((bid * 6 + 4) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_3_1) * 8), "l"(l2_range_policy_0_6) : "memory");
                    }
                }
                int slot_4 = (pages_1 + 5) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_4) * 8, (pages_1 + 5) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_7;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_7) : "l"(HtdsPages + (unsigned long long)((bid * 6 + 5) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_4) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_4 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(HtdsPages) + ((unsigned long long)((bid * 6 + 5) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_4) * 8), "l"(l2_range_policy_0_7) : "memory");
                    }
                }
            }
            if (warp == 8) {
                if (elect_sync()) {
                    mbarrier_wait(ticket_full_addr, 0);
                    unsigned int claim_epoch = ticket_slot[0] / 148;
                    int claim_parity = (int)(claim_epoch % 2);
                    if (bid == 0) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Done) + (298 - claim_parity))), "r"(static_cast<unsigned int>(0)) : "memory");
                    }
                    unsigned int _atomic_old_0 = atomicAdd(Done + (297 + claim_parity), 1);
                    unsigned int claimed = _atomic_old_0;
                    int sequence = pages_1;
                    for (int claim_step = 0; claim_step < 18; claim_step++) {
                        if (claimed >= 830) {
                            break;
                        }
                        int claimed_page = 5624 + (int)claimed;
                        unsigned int next_claim = 830;
                        if (sequence + 1 < 56) {
                            unsigned int _atomic_old_1 = atomicAdd(Done + (297 + claim_parity), 1);
                            next_claim = _atomic_old_1;
                        }
                        int claim_slot = (sequence + loader_extra * (int)(sequence >= loader_static)) % 4;
                        mbarrier_wait(ring_empty_addr + (claim_slot) * 8, (sequence + loader_extra * (int)(sequence >= loader_static)) / 4 % 2 ^ 1);
                        page_ids[sequence] = claimed_page;
                        unsigned long long l2_range_policy_0_8;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_8) : "l"(LmHead + (unsigned long long)(claimed_page * 36864)), "r"(36864), "r"(36864));
                        mbarrier_arrive_expect_tx(ring_full_addr + (claim_slot) * 8, 36864);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(claim_slot * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(LmHead) + ((unsigned long long)(claimed_page * 36864) * (unsigned long long)1))), "r"((uint32_t)(36864)),
                               "r"(ring_full_addr + (claim_slot) * 8), "l"(l2_range_policy_0_8) : "memory");
                        sequence = sequence + 1;
                        claimed = next_claim;
                    }
                    if (sequence < 56) {
                        int end_slot = (sequence + loader_extra * (int)(sequence >= loader_static)) % 4;
                        mbarrier_wait(ring_empty_addr + (end_slot) * 8, (sequence + loader_extra * (int)(sequence >= loader_static)) / 4 % 2 ^ 1);
                        page_ids[sequence] = -1;
                        mbarrier_arrive(ring_full_addr + (end_slot) * 8);
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"

