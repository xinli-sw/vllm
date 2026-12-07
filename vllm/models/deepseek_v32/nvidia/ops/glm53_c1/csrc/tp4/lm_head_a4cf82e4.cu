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
#define SMEM_PARTIALS_STAGE_BYTES 43008
#define SMEM_PARTIALS_STRIDE 43008
#define SMEM_NORM_OFF 3072
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 3072
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_RING_OFF 54272
#define SMEM_RING_STAGE_BYTES 147456
#define SMEM_RING_STRIDE 147456
#define SMEM_RING_U32_OFF 54272
#define SMEM_RING_U32_STAGE_BYTES 147456
#define SMEM_RING_U32_STRIDE 147456
#define SMEM_PAGE_IDS_OFF 2304
#define SMEM_PAGE_IDS_STAGE_BYTES 448
#define SMEM_PAGE_IDS_STRIDE 448
#define SMEM_TOTAL 201728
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
kernel_glm53_lm_head_top1(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ NormWeight, uint8_t* __restrict__ LmHead, float* __restrict__ Logits, unsigned int* __restrict__ Partials, unsigned int* __restrict__ RankRecord, unsigned int* __restrict__ Winner, unsigned int* __restrict__ Done, __nv_bfloat16* __restrict__ NormRows, int* __restrict__ Tokens, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3)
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
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 3072);
    const int norm_addr = smem + 3072;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 3072);
    const int norm_words_addr = smem + 3072;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 54272);
    const int ring_addr = smem + 54272;
    unsigned int* ring_u32 = reinterpret_cast<unsigned int*>(smem_raw + 54272);
    const int ring_u32_addr = smem + 54272;
    int* page_ids = reinterpret_cast<int*>(smem_raw + 2304);
    const int page_ids_addr = smem + 2304;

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
                const uint4* _vptr_3 = reinterpret_cast<const uint4*>(X + tid * 8);
                uint4* _vdst_3 = reinterpret_cast<uint4*>(&x_raw[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_3[_blk] = _vptr_3[_blk];
                }
            }
            {
                const uint4* _vptr_4 = reinterpret_cast<const uint4*>(X + 2048 + tid * 8);
                uint4* _vdst_4 = reinterpret_cast<uint4*>(&x_raw[4]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_4[_blk] = _vptr_4[_blk];
                }
            }
            {
                const uint4* _vptr_5 = reinterpret_cast<const uint4*>(X + 4096 + tid * 8);
                uint4* _vdst_5 = reinterpret_cast<uint4*>(&x_raw[8]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_5[_blk] = _vptr_5[_blk];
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
            unsigned int _norm_words_reg_0[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_0[_lr] = _smem_ptr[((warp * 768 + lane * 8) / 2) + _lr];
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
            unsigned int _norm_words_reg_1[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_1[_lr] = _smem_ptr[((warp * 768 + 256 + lane * 8) / 2) + _lr];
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
            unsigned int _norm_words_reg_2[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_2[_lr] = _smem_ptr[((warp * 768 + 512 + lane * 8) / 2) + _lr];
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
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            int first_page = bid * 11248 / 148;
            int pages = (bid + 1) * 11248 / 148 - first_page;
            int processed = pages;
            for (int page = 0; page < 112; page++) {
                int slot = page % 4;
                mbarrier_wait(ring_full_addr + (slot) * 8, page / 4 % 2);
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
                unsigned int _ring_u32_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_0[_lr] = _smem_ptr[(word) + _lr];
                }
                float _ring_u32_reg_0_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_0_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_0_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_0[_pair]));
                }
                float _fma_3 = __fmaf_rn(_norm_words_reg_0_f32[0], _ring_u32_reg_0_f32[0], acc[0]);
                acc[0] = _fma_3;
                float _fma_4 = __fmaf_rn(_norm_words_reg_0_f32[1], _ring_u32_reg_0_f32[1], acc[0]);
                acc[0] = _fma_4;
                float _fma_5 = __fmaf_rn(_norm_words_reg_0_f32[2], _ring_u32_reg_0_f32[2], acc[0]);
                acc[0] = _fma_5;
                float _fma_6 = __fmaf_rn(_norm_words_reg_0_f32[3], _ring_u32_reg_0_f32[3], acc[0]);
                acc[0] = _fma_6;
                float _fma_7 = __fmaf_rn(_norm_words_reg_0_f32[4], _ring_u32_reg_0_f32[4], acc[0]);
                acc[0] = _fma_7;
                float _fma_8 = __fmaf_rn(_norm_words_reg_0_f32[5], _ring_u32_reg_0_f32[5], acc[0]);
                acc[0] = _fma_8;
                float _fma_9 = __fmaf_rn(_norm_words_reg_0_f32[6], _ring_u32_reg_0_f32[6], acc[0]);
                acc[0] = _fma_9;
                float _fma_10 = __fmaf_rn(_norm_words_reg_0_f32[7], _ring_u32_reg_0_f32[7], acc[0]);
                acc[0] = _fma_10;
                int word_0 = slot * 9216 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_1[_lr] = _smem_ptr[(word_0) + _lr];
                }
                float _ring_u32_reg_1_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_1_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_1_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_1[_pair]));
                }
                float _fma_11 = __fmaf_rn(_norm_words_reg_1_f32[0], _ring_u32_reg_1_f32[0], acc[0]);
                acc[0] = _fma_11;
                float _fma_12 = __fmaf_rn(_norm_words_reg_1_f32[1], _ring_u32_reg_1_f32[1], acc[0]);
                acc[0] = _fma_12;
                float _fma_13 = __fmaf_rn(_norm_words_reg_1_f32[2], _ring_u32_reg_1_f32[2], acc[0]);
                acc[0] = _fma_13;
                float _fma_14 = __fmaf_rn(_norm_words_reg_1_f32[3], _ring_u32_reg_1_f32[3], acc[0]);
                acc[0] = _fma_14;
                float _fma_15 = __fmaf_rn(_norm_words_reg_1_f32[4], _ring_u32_reg_1_f32[4], acc[0]);
                acc[0] = _fma_15;
                float _fma_16 = __fmaf_rn(_norm_words_reg_1_f32[5], _ring_u32_reg_1_f32[5], acc[0]);
                acc[0] = _fma_16;
                float _fma_17 = __fmaf_rn(_norm_words_reg_1_f32[6], _ring_u32_reg_1_f32[6], acc[0]);
                acc[0] = _fma_17;
                float _fma_18 = __fmaf_rn(_norm_words_reg_1_f32[7], _ring_u32_reg_1_f32[7], acc[0]);
                acc[0] = _fma_18;
                int word_1 = slot * 9216 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_2[_lr] = _smem_ptr[(word_1) + _lr];
                }
                float _ring_u32_reg_2_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_2_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_2_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_2[_pair]));
                }
                float _fma_19 = __fmaf_rn(_norm_words_reg_2_f32[0], _ring_u32_reg_2_f32[0], acc[0]);
                acc[0] = _fma_19;
                float _fma_20 = __fmaf_rn(_norm_words_reg_2_f32[1], _ring_u32_reg_2_f32[1], acc[0]);
                acc[0] = _fma_20;
                float _fma_21 = __fmaf_rn(_norm_words_reg_2_f32[2], _ring_u32_reg_2_f32[2], acc[0]);
                acc[0] = _fma_21;
                float _fma_22 = __fmaf_rn(_norm_words_reg_2_f32[3], _ring_u32_reg_2_f32[3], acc[0]);
                acc[0] = _fma_22;
                float _fma_23 = __fmaf_rn(_norm_words_reg_2_f32[4], _ring_u32_reg_2_f32[4], acc[0]);
                acc[0] = _fma_23;
                float _fma_24 = __fmaf_rn(_norm_words_reg_2_f32[5], _ring_u32_reg_2_f32[5], acc[0]);
                acc[0] = _fma_24;
                float _fma_25 = __fmaf_rn(_norm_words_reg_2_f32[6], _ring_u32_reg_2_f32[6], acc[0]);
                acc[0] = _fma_25;
                float _fma_26 = __fmaf_rn(_norm_words_reg_2_f32[7], _ring_u32_reg_2_f32[7], acc[0]);
                acc[0] = _fma_26;
                float acc_2[1];
                acc_2[0] = 0.0f;
                int word_3 = slot * 9216 + 3072 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_3[_lr] = _smem_ptr[(word_3) + _lr];
                }
                float _ring_u32_reg_3_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_3_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_3_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_3[_pair]));
                }
                float _fma_27 = __fmaf_rn(_norm_words_reg_0_f32[0], _ring_u32_reg_3_f32[0], acc_2[0]);
                acc_2[0] = _fma_27;
                float _fma_28 = __fmaf_rn(_norm_words_reg_0_f32[1], _ring_u32_reg_3_f32[1], acc_2[0]);
                acc_2[0] = _fma_28;
                float _fma_29 = __fmaf_rn(_norm_words_reg_0_f32[2], _ring_u32_reg_3_f32[2], acc_2[0]);
                acc_2[0] = _fma_29;
                float _fma_30 = __fmaf_rn(_norm_words_reg_0_f32[3], _ring_u32_reg_3_f32[3], acc_2[0]);
                acc_2[0] = _fma_30;
                float _fma_31 = __fmaf_rn(_norm_words_reg_0_f32[4], _ring_u32_reg_3_f32[4], acc_2[0]);
                acc_2[0] = _fma_31;
                float _fma_32 = __fmaf_rn(_norm_words_reg_0_f32[5], _ring_u32_reg_3_f32[5], acc_2[0]);
                acc_2[0] = _fma_32;
                float _fma_33 = __fmaf_rn(_norm_words_reg_0_f32[6], _ring_u32_reg_3_f32[6], acc_2[0]);
                acc_2[0] = _fma_33;
                float _fma_34 = __fmaf_rn(_norm_words_reg_0_f32[7], _ring_u32_reg_3_f32[7], acc_2[0]);
                acc_2[0] = _fma_34;
                int word_4 = slot * 9216 + 3072 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_4[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_4[_lr] = _smem_ptr[(word_4) + _lr];
                }
                float _ring_u32_reg_4_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_4_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_4_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_4[_pair]));
                }
                float _fma_35 = __fmaf_rn(_norm_words_reg_1_f32[0], _ring_u32_reg_4_f32[0], acc_2[0]);
                acc_2[0] = _fma_35;
                float _fma_36 = __fmaf_rn(_norm_words_reg_1_f32[1], _ring_u32_reg_4_f32[1], acc_2[0]);
                acc_2[0] = _fma_36;
                float _fma_37 = __fmaf_rn(_norm_words_reg_1_f32[2], _ring_u32_reg_4_f32[2], acc_2[0]);
                acc_2[0] = _fma_37;
                float _fma_38 = __fmaf_rn(_norm_words_reg_1_f32[3], _ring_u32_reg_4_f32[3], acc_2[0]);
                acc_2[0] = _fma_38;
                float _fma_39 = __fmaf_rn(_norm_words_reg_1_f32[4], _ring_u32_reg_4_f32[4], acc_2[0]);
                acc_2[0] = _fma_39;
                float _fma_40 = __fmaf_rn(_norm_words_reg_1_f32[5], _ring_u32_reg_4_f32[5], acc_2[0]);
                acc_2[0] = _fma_40;
                float _fma_41 = __fmaf_rn(_norm_words_reg_1_f32[6], _ring_u32_reg_4_f32[6], acc_2[0]);
                acc_2[0] = _fma_41;
                float _fma_42 = __fmaf_rn(_norm_words_reg_1_f32[7], _ring_u32_reg_4_f32[7], acc_2[0]);
                acc_2[0] = _fma_42;
                int word_5 = slot * 9216 + 3072 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_5[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_5[_lr] = _smem_ptr[(word_5) + _lr];
                }
                float _ring_u32_reg_5_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_5_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_5_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_5[_pair]));
                }
                float _fma_43 = __fmaf_rn(_norm_words_reg_2_f32[0], _ring_u32_reg_5_f32[0], acc_2[0]);
                acc_2[0] = _fma_43;
                float _fma_44 = __fmaf_rn(_norm_words_reg_2_f32[1], _ring_u32_reg_5_f32[1], acc_2[0]);
                acc_2[0] = _fma_44;
                float _fma_45 = __fmaf_rn(_norm_words_reg_2_f32[2], _ring_u32_reg_5_f32[2], acc_2[0]);
                acc_2[0] = _fma_45;
                float _fma_46 = __fmaf_rn(_norm_words_reg_2_f32[3], _ring_u32_reg_5_f32[3], acc_2[0]);
                acc_2[0] = _fma_46;
                float _fma_47 = __fmaf_rn(_norm_words_reg_2_f32[4], _ring_u32_reg_5_f32[4], acc_2[0]);
                acc_2[0] = _fma_47;
                float _fma_48 = __fmaf_rn(_norm_words_reg_2_f32[5], _ring_u32_reg_5_f32[5], acc_2[0]);
                acc_2[0] = _fma_48;
                float _fma_49 = __fmaf_rn(_norm_words_reg_2_f32[6], _ring_u32_reg_5_f32[6], acc_2[0]);
                acc_2[0] = _fma_49;
                float _fma_50 = __fmaf_rn(_norm_words_reg_2_f32[7], _ring_u32_reg_5_f32[7], acc_2[0]);
                acc_2[0] = _fma_50;
                float acc_6[1];
                acc_6[0] = 0.0f;
                int word_7 = slot * 9216 + 6144 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_6[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_6[_lr] = _smem_ptr[(word_7) + _lr];
                }
                float _ring_u32_reg_6_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_6_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_6_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_6[_pair]));
                }
                float _fma_51 = __fmaf_rn(_norm_words_reg_0_f32[0], _ring_u32_reg_6_f32[0], acc_6[0]);
                acc_6[0] = _fma_51;
                float _fma_52 = __fmaf_rn(_norm_words_reg_0_f32[1], _ring_u32_reg_6_f32[1], acc_6[0]);
                acc_6[0] = _fma_52;
                float _fma_53 = __fmaf_rn(_norm_words_reg_0_f32[2], _ring_u32_reg_6_f32[2], acc_6[0]);
                acc_6[0] = _fma_53;
                float _fma_54 = __fmaf_rn(_norm_words_reg_0_f32[3], _ring_u32_reg_6_f32[3], acc_6[0]);
                acc_6[0] = _fma_54;
                float _fma_55 = __fmaf_rn(_norm_words_reg_0_f32[4], _ring_u32_reg_6_f32[4], acc_6[0]);
                acc_6[0] = _fma_55;
                float _fma_56 = __fmaf_rn(_norm_words_reg_0_f32[5], _ring_u32_reg_6_f32[5], acc_6[0]);
                acc_6[0] = _fma_56;
                float _fma_57 = __fmaf_rn(_norm_words_reg_0_f32[6], _ring_u32_reg_6_f32[6], acc_6[0]);
                acc_6[0] = _fma_57;
                float _fma_58 = __fmaf_rn(_norm_words_reg_0_f32[7], _ring_u32_reg_6_f32[7], acc_6[0]);
                acc_6[0] = _fma_58;
                int word_8 = slot * 9216 + 6144 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_7[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_7[_lr] = _smem_ptr[(word_8) + _lr];
                }
                float _ring_u32_reg_7_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_7_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_7_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_7[_pair]));
                }
                float _fma_59 = __fmaf_rn(_norm_words_reg_1_f32[0], _ring_u32_reg_7_f32[0], acc_6[0]);
                acc_6[0] = _fma_59;
                float _fma_60 = __fmaf_rn(_norm_words_reg_1_f32[1], _ring_u32_reg_7_f32[1], acc_6[0]);
                acc_6[0] = _fma_60;
                float _fma_61 = __fmaf_rn(_norm_words_reg_1_f32[2], _ring_u32_reg_7_f32[2], acc_6[0]);
                acc_6[0] = _fma_61;
                float _fma_62 = __fmaf_rn(_norm_words_reg_1_f32[3], _ring_u32_reg_7_f32[3], acc_6[0]);
                acc_6[0] = _fma_62;
                float _fma_63 = __fmaf_rn(_norm_words_reg_1_f32[4], _ring_u32_reg_7_f32[4], acc_6[0]);
                acc_6[0] = _fma_63;
                float _fma_64 = __fmaf_rn(_norm_words_reg_1_f32[5], _ring_u32_reg_7_f32[5], acc_6[0]);
                acc_6[0] = _fma_64;
                float _fma_65 = __fmaf_rn(_norm_words_reg_1_f32[6], _ring_u32_reg_7_f32[6], acc_6[0]);
                acc_6[0] = _fma_65;
                float _fma_66 = __fmaf_rn(_norm_words_reg_1_f32[7], _ring_u32_reg_7_f32[7], acc_6[0]);
                acc_6[0] = _fma_66;
                int word_9 = slot * 9216 + 6144 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_8[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_8[_lr] = _smem_ptr[(word_9) + _lr];
                }
                float _ring_u32_reg_8_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_8_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_8_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_8[_pair]));
                }
                float _fma_67 = __fmaf_rn(_norm_words_reg_2_f32[0], _ring_u32_reg_8_f32[0], acc_6[0]);
                acc_6[0] = _fma_67;
                float _fma_68 = __fmaf_rn(_norm_words_reg_2_f32[1], _ring_u32_reg_8_f32[1], acc_6[0]);
                acc_6[0] = _fma_68;
                float _fma_69 = __fmaf_rn(_norm_words_reg_2_f32[2], _ring_u32_reg_8_f32[2], acc_6[0]);
                acc_6[0] = _fma_69;
                float _fma_70 = __fmaf_rn(_norm_words_reg_2_f32[3], _ring_u32_reg_8_f32[3], acc_6[0]);
                acc_6[0] = _fma_70;
                float _fma_71 = __fmaf_rn(_norm_words_reg_2_f32[4], _ring_u32_reg_8_f32[4], acc_6[0]);
                acc_6[0] = _fma_71;
                float _fma_72 = __fmaf_rn(_norm_words_reg_2_f32[5], _ring_u32_reg_8_f32[5], acc_6[0]);
                acc_6[0] = _fma_72;
                float _fma_73 = __fmaf_rn(_norm_words_reg_2_f32[6], _ring_u32_reg_8_f32[6], acc_6[0]);
                acc_6[0] = _fma_73;
                float _fma_74 = __fmaf_rn(_norm_words_reg_2_f32[7], _ring_u32_reg_8_f32[7], acc_6[0]);
                acc_6[0] = _fma_74;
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
                    partials[warp * 336 + page * 3 + entry] = total_21;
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
            int local = tid;
            if (local < rows) {
                float logit = partials[local];
                logit = logit + partials[336 + local];
                logit = logit + partials[672 + local];
                logit = logit + partials[1008 + local];
                logit = logit + partials[1344 + local];
                logit = logit + partials[1680 + local];
                logit = logit + partials[2016 + local];
                logit = logit + partials[2352 + local];
                int row = first_row + local;
                if (local >= pages * 3) {
                    int tail_page = page_ids[local / 3];
                    row = tail_page * 3 + local % 3;
                }
                if (row < 38720) {
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(logit);
                    float value = (float)_cvt_bf16_0;
                    Logits[row] = value;
                    if (value > best || value == best && row < best_index) {
                        best = value;
                        best_index = row;
                    }
                }
            }
            int local_8 = tid + 256;
            if (local_8 < rows) {
                float logit_1 = partials[local_8];
                logit_1 = logit_1 + partials[336 + local_8];
                logit_1 = logit_1 + partials[672 + local_8];
                logit_1 = logit_1 + partials[1008 + local_8];
                logit_1 = logit_1 + partials[1344 + local_8];
                logit_1 = logit_1 + partials[1680 + local_8];
                logit_1 = logit_1 + partials[2016 + local_8];
                logit_1 = logit_1 + partials[2352 + local_8];
                int row_1 = first_row + local_8;
                if (local_8 >= pages * 3) {
                    int tail_page_1 = page_ids[local_8 / 3];
                    row_1 = tail_page_1 * 3 + local_8 % 3;
                }
                if (row_1 < 38720) {
                    __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(logit_1);
                    float value_1 = (float)_cvt_bf16_1;
                    Logits[row_1] = value_1;
                    if (value_1 > best || value_1 == best && row_1 < best_index) {
                        best = value_1;
                        best_index = row_1;
                    }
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
            float other_9 = _shfl_xor_8;
            int _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, new_index, 8);
            int other_index_10 = _shfl_xor_9;
            int better_11 = (int)(other_9 > new_value || other_9 == new_value && other_index_10 < new_index);
            float new_value_12 = ((better_11 != 0) ? other_9 : new_value);
            int new_index_13 = ((better_11 != 0) ? other_index_10 : new_index);
            float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, new_value_12, 4);
            float other_14 = _shfl_xor_10;
            int _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, new_index_13, 4);
            int other_index_15 = _shfl_xor_11;
            int better_16 = (int)(other_14 > new_value_12 || other_14 == new_value_12 && other_index_15 < new_index_13);
            float new_value_17 = ((better_16 != 0) ? other_14 : new_value_12);
            int new_index_18 = ((better_16 != 0) ? other_index_15 : new_index_13);
            float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, new_value_17, 2);
            float other_19 = _shfl_xor_12;
            int _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, new_index_18, 2);
            int other_index_20 = _shfl_xor_13;
            int better_21 = (int)(other_19 > new_value_17 || other_19 == new_value_17 && other_index_20 < new_index_18);
            float new_value_22 = ((better_21 != 0) ? other_19 : new_value_17);
            int new_index_23 = ((better_21 != 0) ? other_index_20 : new_index_18);
            float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, new_value_22, 1);
            float other_24 = _shfl_xor_14;
            int _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, new_index_23, 1);
            int other_index_25 = _shfl_xor_15;
            int better_26 = (int)(other_24 > new_value_22 || other_24 == new_value_22 && other_index_25 < new_index_23);
            float new_value_27 = ((better_26 != 0) ? other_24 : new_value_22);
            int new_index_28 = ((better_26 != 0) ? other_index_25 : new_index_23);
            best = new_value_27;
            best_index = new_index_28;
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
                float other_8 = scratch[(tid * 8 + 5) * 2];
                int other_index_9 = scratch_i32[(tid * 8 + 5) * 2 + 1];
                if (other_8 > cta_best || other_8 == cta_best && other_index_9 < cta_index) {
                    cta_best = other_8;
                    cta_index = other_index_9;
                }
                float other_10 = scratch[(tid * 8 + 6) * 2];
                int other_index_11 = scratch_i32[(tid * 8 + 6) * 2 + 1];
                if (other_10 > cta_best || other_10 == cta_best && other_index_11 < cta_index) {
                    cta_best = other_10;
                    cta_index = other_index_11;
                }
                float other_12 = scratch[(tid * 8 + 7) * 2];
                int other_index_13 = scratch_i32[(tid * 8 + 7) * 2 + 1];
                if (other_12 > cta_best || other_12 == cta_best && other_index_13 < cta_index) {
                    cta_best = other_12;
                    cta_index = other_index_13;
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
                    float value_2 = __uint_as_float(value_word);
                    int index = (int)index_word;
                    if (index == 65535) {
                        index = 2147483647;
                    }
                    if (value_2 > rank_best || value_2 == rank_best && index < rank_index) {
                        rank_best = value_2;
                        rank_index = index;
                    }
                }
                int cta_0_1 = lane + 32;
                if (cta_0_1 < 148) {
                    unsigned int value_word_1 = (polled_words[2] & 65535) << 16;
                    unsigned int index_word_1 = polled_words[3] & 65535;
                    float value_3 = __uint_as_float(value_word_1);
                    int index_1 = (int)index_word_1;
                    if (index_1 == 65535) {
                        index_1 = 2147483647;
                    }
                    if (value_3 > rank_best || value_3 == rank_best && index_1 < rank_index) {
                        rank_best = value_3;
                        rank_index = index_1;
                    }
                }
                int cta_1_1 = lane + 64;
                if (cta_1_1 < 148) {
                    unsigned int value_word_2 = (polled_words[4] & 65535) << 16;
                    unsigned int index_word_2 = polled_words[5] & 65535;
                    float value_4 = __uint_as_float(value_word_2);
                    int index_2 = (int)index_word_2;
                    if (index_2 == 65535) {
                        index_2 = 2147483647;
                    }
                    if (value_4 > rank_best || value_4 == rank_best && index_2 < rank_index) {
                        rank_best = value_4;
                        rank_index = index_2;
                    }
                }
                int cta_2_1 = lane + 96;
                if (cta_2_1 < 148) {
                    unsigned int value_word_3 = (polled_words[6] & 65535) << 16;
                    unsigned int index_word_3 = polled_words[7] & 65535;
                    float value_5 = __uint_as_float(value_word_3);
                    int index_3 = (int)index_word_3;
                    if (index_3 == 65535) {
                        index_3 = 2147483647;
                    }
                    if (value_5 > rank_best || value_5 == rank_best && index_3 < rank_index) {
                        rank_best = value_5;
                        rank_index = index_3;
                    }
                }
                int cta_3_1 = lane + 128;
                if (cta_3_1 < 148) {
                    unsigned int value_word_4 = (polled_words[8] & 65535) << 16;
                    unsigned int index_word_4 = polled_words[9] & 65535;
                    float value_6 = __uint_as_float(value_word_4);
                    int index_4 = (int)index_word_4;
                    if (index_4 == 65535) {
                        index_4 = 2147483647;
                    }
                    if (value_6 > rank_best || value_6 == rank_best && index_4 < rank_index) {
                        rank_best = value_6;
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
                float other_10_1 = _shfl_xor_18;
                int _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, new_index_8, 8);
                int other_index_11_1 = _shfl_xor_19;
                int better_12 = (int)(other_10_1 > new_value_7 || other_10_1 == new_value_7 && other_index_11_1 < new_index_8);
                float new_value_13 = ((better_12 != 0) ? other_10_1 : new_value_7);
                int new_index_14 = ((better_12 != 0) ? other_index_11_1 : new_index_8);
                float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, new_value_13, 4);
                float other_15 = _shfl_xor_20;
                int _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, new_index_14, 4);
                int other_index_16 = _shfl_xor_21;
                int better_17 = (int)(other_15 > new_value_13 || other_15 == new_value_13 && other_index_16 < new_index_14);
                float new_value_18 = ((better_17 != 0) ? other_15 : new_value_13);
                int new_index_19 = ((better_17 != 0) ? other_index_16 : new_index_14);
                float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, new_value_18, 2);
                float other_20_1 = _shfl_xor_22;
                int _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, new_index_19, 2);
                int other_index_21 = _shfl_xor_23;
                int better_22 = (int)(other_20_1 > new_value_18 || other_20_1 == new_value_18 && other_index_21 < new_index_19);
                float new_value_23 = ((better_22 != 0) ? other_20_1 : new_value_18);
                int new_index_24 = ((better_22 != 0) ? other_index_21 : new_index_19);
                float _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, new_value_23, 1);
                float other_25 = _shfl_xor_24;
                int _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, new_index_24, 1);
                int other_index_26 = _shfl_xor_25;
                int better_27 = (int)(other_25 > new_value_23 || other_25 == new_value_23 && other_index_26 < new_index_24);
                float new_value_28 = ((better_27 != 0) ? other_25 : new_value_23);
                int new_index_29 = ((better_27 != 0) ? other_index_26 : new_index_24);
                unsigned int outgoing[4];
                outgoing[0] = __as_u32(new_value_28);
                outgoing[1] = (unsigned int)(peer_rank * 38720 + new_index_29);
                outgoing[2] = tag;
                outgoing[3] = tag;
                if (lane == 0) {
                    RankRecord[0] = outgoing[0];
                    RankRecord[1] = outgoing[1];
                    RankRecord[2] = outgoing[2];
                    RankRecord[3] = outgoing[3];
                }
                int record = (parity * 4 + peer_rank) * 4 * 16;
                if (lane < 4) {
                    unsigned long long base = peer_base0;
                    if (lane == 1) {
                        base = peer_base1;
                    }
                    if (lane == 2) {
                        base = peer_base2;
                    }
                    if (lane == 3) {
                        base = peer_base3;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base + (unsigned long long)record)), "r"((outgoing)[0]), "r"((outgoing)[1]), "r"((outgoing)[2]), "r"((outgoing)[3]) : "memory");
                }
                int source = (parity * 4 + lane) * 4 * 16;
                unsigned int received_bits = 0;
                unsigned int received_index = 0;
                for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                    int ready_1 = 1;
                    if (lane < 4) {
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
                        uint32_t _sysv_ld_0[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_1 + (unsigned long long)source)) : "memory");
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
                if (lane < 4) {
                    winner = __uint_as_float(received_bits);
                    winner_index = (int)received_index;
                }
                float _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, winner, 16);
                float other_30 = _shfl_xor_26;
                int _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, winner_index, 16);
                int other_index_31 = _shfl_xor_27;
                int better_32 = (int)(other_30 > winner || other_30 == winner && other_index_31 < winner_index);
                float new_value_33 = ((better_32 != 0) ? other_30 : winner);
                int new_index_34 = ((better_32 != 0) ? other_index_31 : winner_index);
                float _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, new_value_33, 8);
                float other_35 = _shfl_xor_28;
                int _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, new_index_34, 8);
                int other_index_36 = _shfl_xor_29;
                int better_37 = (int)(other_35 > new_value_33 || other_35 == new_value_33 && other_index_36 < new_index_34);
                float new_value_38 = ((better_37 != 0) ? other_35 : new_value_33);
                int new_index_39 = ((better_37 != 0) ? other_index_36 : new_index_34);
                float _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, new_value_38, 4);
                float other_40 = _shfl_xor_30;
                int _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, new_index_39, 4);
                int other_index_41 = _shfl_xor_31;
                int better_42 = (int)(other_40 > new_value_38 || other_40 == new_value_38 && other_index_41 < new_index_39);
                float new_value_43 = ((better_42 != 0) ? other_40 : new_value_38);
                int new_index_44 = ((better_42 != 0) ? other_index_41 : new_index_39);
                float _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, new_value_43, 2);
                float other_45 = _shfl_xor_32;
                int _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, new_index_44, 2);
                int other_index_46 = _shfl_xor_33;
                int better_47 = (int)(other_45 > new_value_43 || other_45 == new_value_43 && other_index_46 < new_index_44);
                float new_value_48 = ((better_47 != 0) ? other_45 : new_value_43);
                int new_index_49 = ((better_47 != 0) ? other_index_46 : new_index_44);
                float _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, new_value_48, 1);
                float other_50 = _shfl_xor_34;
                int _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, new_index_49, 1);
                int other_index_51 = _shfl_xor_35;
                int better_52 = (int)(other_50 > new_value_48 || other_50 == new_value_48 && other_index_51 < new_index_49);
                float new_value_53 = ((better_52 != 0) ? other_50 : new_value_48);
                int new_index_54 = ((better_52 != 0) ? other_index_51 : new_index_49);
                winner = new_value_53;
                winner_index = new_index_54;
                if (lane == 0) {
                    Winner[0] = __as_u32(winner);
                    Winner[1] = (unsigned int)winner_index;
                    Tokens[0] = winner_index;
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
            int first_page_1 = bid * 11248 / 148;
            int pages_1 = (bid + 1) * 11248 / 148 - first_page_1;
            #pragma unroll
            for (int page_1 = 0; page_1 < 4; page_1++) {
                int slot_1 = page_1 % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1) * 8, page_1 / 4 % 2 ^ 1);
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
                int slot_2 = page_2 % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2) * 8, page_2 / 4 % 2 ^ 1);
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
                    for (int claim_step = 0; claim_step < 36; claim_step++) {
                        if (claimed >= 1660) {
                            break;
                        }
                        int claimed_page = 11248 + (int)claimed;
                        unsigned int next_claim = 1660;
                        if (sequence + 1 < 112) {
                            unsigned int _atomic_old_1 = atomicAdd(Done + (297 + claim_parity), 1);
                            next_claim = _atomic_old_1;
                        }
                        int claim_slot = sequence % 4;
                        mbarrier_wait(ring_empty_addr + (claim_slot) * 8, sequence / 4 % 2 ^ 1);
                        page_ids[sequence] = claimed_page;
                        unsigned long long l2_range_policy_0_2;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_2) : "l"(LmHead + (unsigned long long)(claimed_page * 36864)), "r"(36864), "r"(36864));
                        mbarrier_arrive_expect_tx(ring_full_addr + (claim_slot) * 8, 36864);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(claim_slot * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(LmHead) + ((unsigned long long)(claimed_page * 36864) * (unsigned long long)1))), "r"((uint32_t)(36864)),
                               "r"(ring_full_addr + (claim_slot) * 8), "l"(l2_range_policy_0_2) : "memory");
                        sequence = sequence + 1;
                        claimed = next_claim;
                    }
                    if (sequence < 112) {
                        int end_slot = sequence % 4;
                        mbarrier_wait(ring_empty_addr + (end_slot) * 8, sequence / 4 % 2 ^ 1);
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

