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
#define SMEM_SCRATCH_STAGE_BYTES 6144
#define SMEM_SCRATCH_STRIDE 6144
#define SMEM_EPOCH_SLOT_OFF 7168
#define SMEM_EPOCH_SLOT_STAGE_BYTES 4
#define SMEM_EPOCH_SLOT_STRIDE 4
#define SMEM_LOCAL_O_OFF 7424
#define SMEM_LOCAL_O_STAGE_BYTES 384
#define SMEM_LOCAL_O_STRIDE 384
#define SMEM_LOCAL_O_WORDS_OFF 7424
#define SMEM_LOCAL_O_WORDS_STAGE_BYTES 384
#define SMEM_LOCAL_O_WORDS_STRIDE 384
#define SMEM_RECEIVED_WORDS_OFF 7808
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 2688
#define SMEM_RECEIVED_WORDS_STRIDE 2688
#define SMEM_NORM_OFF 11264
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 11264
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_RING_OFF 66560
#define SMEM_RING_STAGE_BYTES 147456
#define SMEM_RING_STRIDE 147456
#define SMEM_RING_WORDS_OFF 66560
#define SMEM_RING_WORDS_STAGE_BYTES 147456
#define SMEM_RING_WORDS_STRIDE 147456
#define SMEM_TOTAL 214016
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

extern "C" {

__global__ __launch_bounds__(384, 1) void
kernel_glm53_mtp_preprocess(__nv_bfloat16* __restrict__ Rows, float* __restrict__ Gamma, uint8_t* __restrict__ Weight, int* __restrict__ Position, __nv_bfloat16* __restrict__ LocalO, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7)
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

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    float* scratch = reinterpret_cast<float*>(smem_raw + 1024);
    const int scratch_addr = smem + 1024;
    unsigned int* epoch_slot = reinterpret_cast<unsigned int*>(smem_raw + 7168);
    const int epoch_slot_addr = smem + 7168;
    __nv_bfloat16* local_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 7424);
    const int local_o_addr = smem + 7424;
    unsigned int* local_o_words = reinterpret_cast<unsigned int*>(smem_raw + 7424);
    const int local_o_words_addr = smem + 7424;
    unsigned int* received_words = reinterpret_cast<unsigned int*>(smem_raw + 7808);
    const int received_words_addr = smem + 7808;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 11264);
    const int norm_addr = smem + 11264;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 11264);
    const int norm_words_addr = smem + 11264;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int ring_addr = smem + 66560;
    unsigned int* ring_words = reinterpret_cast<unsigned int*>(smem_raw + 66560);
    const int ring_words_addr = smem + 66560;

    // Mbarrier init (2 pipeline groups, 0 ordered-sequence groups, 8 barriers)
    // Mbarriers at smem_raw[0..64)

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
            unsigned int raw[12];
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(Rows + tid * 8);
                uint4* _vdst_0 = reinterpret_cast<uint4*>(&raw[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_0[_blk] = _vptr_0[_blk];
                }
            }
            {
                const uint4* _vptr_1 = reinterpret_cast<const uint4*>(Rows + 2048 + tid * 8);
                uint4* _vdst_1 = reinterpret_cast<uint4*>(&raw[4]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_1[_blk] = _vptr_1[_blk];
                }
            }
            {
                const uint4* _vptr_2 = reinterpret_cast<const uint4*>(Rows + 4096 + tid * 8);
                uint4* _vdst_2 = reinterpret_cast<uint4*>(&raw[8]);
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
                    : "=r"(_ldv8_3_0), "=r"(_ldv8_3_1), "=r"(_ldv8_3_2), "=r"(_ldv8_3_3), "=r"(_ldv8_3_4), "=r"(_ldv8_3_5), "=r"(_ldv8_3_6), "=r"(_ldv8_3_7) : "l"((const void*)(Gamma + (tid * 8))) : "memory");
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
                    : "=r"(_ldv8_4_0), "=r"(_ldv8_4_1), "=r"(_ldv8_4_2), "=r"(_ldv8_4_3), "=r"(_ldv8_4_4), "=r"(_ldv8_4_5), "=r"(_ldv8_4_6), "=r"(_ldv8_4_7) : "l"((const void*)(Gamma + (2048 + tid * 8))) : "memory");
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
                    : "=r"(_ldv8_5_0), "=r"(_ldv8_5_1), "=r"(_ldv8_5_2), "=r"(_ldv8_5_3), "=r"(_ldv8_5_4), "=r"(_ldv8_5_5), "=r"(_ldv8_5_6), "=r"(_ldv8_5_7) : "l"((const void*)(Gamma + (4096 + tid * 8))) : "memory");
                _vec_load_2[0 + 0] = __uint_as_float(_ldv8_5_0);
                _vec_load_2[0 + 1] = __uint_as_float(_ldv8_5_1);
                _vec_load_2[0 + 2] = __uint_as_float(_ldv8_5_2);
                _vec_load_2[0 + 3] = __uint_as_float(_ldv8_5_3);
                _vec_load_2[0 + 4] = __uint_as_float(_ldv8_5_4);
                _vec_load_2[0 + 5] = __uint_as_float(_ldv8_5_5);
                _vec_load_2[0 + 6] = __uint_as_float(_ldv8_5_6);
                _vec_load_2[0 + 7] = __uint_as_float(_ldv8_5_7);
            }
            float values[24];
            float squares[1];
            float inverse[1];
            #pragma unroll
            for (int query = 0; query < 1; query++) {
                squares[query] = 0.0f;
            }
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
            for (int item = 0; item < 8; item++) {
                values[item] = raw_f32[item];
            }
            float raw_f32_0[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&raw_f32_0[_pair * 2])[0]), "=f"((&raw_f32_0[_pair * 2])[1])
                    : "r"(raw[4 + _pair]));
            }
            #pragma unroll
            for (int item_1 = 0; item_1 < 8; item_1++) {
                values[8 + item_1] = raw_f32_0[item_1];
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
                    : "r"(raw[8 + _pair]));
            }
            #pragma unroll
            for (int item_2 = 0; item_2 < 8; item_2++) {
                values[16 + item_2] = raw_f32_1[item_2];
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
            int column_2 = 2048 + tid * 8;
            float normalized_3[8];
            #pragma unroll
            for (int item_4 = 0; item_4 < 8; item_4++) {
                #pragma unroll
                for (int query_7 = 0; query_7 < 1; query_7++) {
                    normalized_3[query_7 * 8 + item_4] = values[query_7 * 24 + (8 + item_4)] * (_vec_load_1[item_4] * inverse[query_7]);
                }
            }
            #pragma unroll
            for (int query_8 = 0; query_8 < 1; query_8++) {
                unsigned int packed_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_3 + query_8 * 8)[_lp*2 + 0], (normalized_3 + query_8 * 8)[_lp*2+1 + 0]));
                    packed_1[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((query_8 * 6144 + column_2) * 2)), "r"(packed_1[0]), "r"(packed_1[1]), "r"(packed_1[2]), "r"(packed_1[3]) : "memory");
            }
            int column_4 = 4096 + tid * 8;
            float normalized_5[8];
            #pragma unroll
            for (int item_5 = 0; item_5 < 8; item_5++) {
                #pragma unroll
                for (int query_9 = 0; query_9 < 1; query_9++) {
                    normalized_5[query_9 * 8 + item_5] = values[query_9 * 24 + (16 + item_5)] * (_vec_load_2[item_5] * inverse[query_9]);
                }
            }
            #pragma unroll
            for (int query_10 = 0; query_10 < 1; query_10++) {
                unsigned int packed_2[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_5 + query_10 * 8)[_lp*2 + 0], (normalized_5 + query_10 * 8)[_lp*2+1 + 0]));
                    packed_2[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((query_10 * 6144 + column_4) * 2)), "r"(packed_2[0]), "r"(packed_2[1]), "r"(packed_2[2]), "r"(packed_2[3]) : "memory");
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            int column_6 = peer_rank % 4 * 1536;
            if (peer_rank < 4 && Position[0] == 0) {
                if (tid < 192) {
                    unsigned int zero = 0;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((column_6 + tid * 8) * 2)), "r"(zero), "r"(zero), "r"(zero), "r"(zero) : "memory");
                }
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch = epoch_slot[0];
            float accum[12];
            mbarrier_wait(ring_full_addr, 0);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int k_tile = warp * 2;
            unsigned int b[2];
            int group = lane / 4;
            int lane_pair = lane % 4;
            b[0] = 0;
            b[1] = 0;
            if (group < 1) {
                int kk = column_6 + k_tile * 16 + lane_pair * 2;
                unsigned int _norm_words_reg_0[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_0[_lr] = _smem_ptr[(group * 3072 + kk / 2) + _lr];
                }
                unsigned int _norm_words_reg_1[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_1[_lr] = _smem_ptr[(group * 3072 + kk / 2 + 4) + _lr];
                }
                b[0] = _norm_words_reg_0[0];
                b[1] = _norm_words_reg_1[0];
            }
            unsigned int _ring_words_reg_0[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_0[_lr] = _smem_ptr[(k_tile * 128 + lane * 4) + _lr];
            }
            unsigned int a[4];
            #pragma unroll
            for (int item_6 = 0; item_6 < 4; item_6++) {
                a[item_6] = _ring_words_reg_0[item_6];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int _ring_words_reg_1[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_1[_lr] = _smem_ptr[((16 + k_tile) * 128 + lane * 4) + _lr];
            }
            unsigned int a_7[4];
            #pragma unroll
            for (int item_7 = 0; item_7 < 4; item_7++) {
                a_7[item_7] = _ring_words_reg_1[item_7];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(accum[4]), "=f"(accum[(4) + 1]), "=f"(accum[(4) + 2]), "=f"(accum[(4) + 3])
                : "r"(a_7[0]), "r"(a_7[1]), "r"(a_7[2]), "r"(a_7[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            unsigned int _ring_words_reg_2[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_2[_lr] = _smem_ptr[((32 + k_tile) * 128 + lane * 4) + _lr];
            }
            unsigned int a_8[4];
            #pragma unroll
            for (int item_8 = 0; item_8 < 4; item_8++) {
                a_8[item_8] = _ring_words_reg_2[item_8];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=f"(accum[8]), "=f"(accum[(8) + 1]), "=f"(accum[(8) + 2]), "=f"(accum[(8) + 3])
                : "r"(a_8[0]), "r"(a_8[1]), "r"(a_8[2]), "r"(a_8[3]), "r"(b[0]), "r"(b[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            int k_tile_9 = warp * 2 + 1;
            unsigned int b_10[2];
            int group_11 = lane / 4;
            int lane_pair_12 = lane % 4;
            b_10[0] = 0;
            b_10[1] = 0;
            if (group_11 < 1) {
                int kk_1 = column_6 + k_tile_9 * 16 + lane_pair_12 * 2;
                unsigned int _norm_words_reg_2[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_2[_lr] = _smem_ptr[(group_11 * 3072 + kk_1 / 2) + _lr];
                }
                unsigned int _norm_words_reg_3[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_3[_lr] = _smem_ptr[(group_11 * 3072 + kk_1 / 2 + 4) + _lr];
                }
                b_10[0] = _norm_words_reg_2[0];
                b_10[1] = _norm_words_reg_3[0];
            }
            unsigned int _ring_words_reg_3[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_3[_lr] = _smem_ptr[(k_tile_9 * 128 + lane * 4) + _lr];
            }
            unsigned int a_13[4];
            #pragma unroll
            for (int item_9 = 0; item_9 < 4; item_9++) {
                a_13[item_9] = _ring_words_reg_3[item_9];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_13[0]), "r"(a_13[1]), "r"(a_13[2]), "r"(a_13[3]), "r"(b_10[0]), "r"(b_10[1]));
            unsigned int _ring_words_reg_4[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_4[_lr] = _smem_ptr[((16 + k_tile_9) * 128 + lane * 4) + _lr];
            }
            unsigned int a_14[4];
            #pragma unroll
            for (int item_10 = 0; item_10 < 4; item_10++) {
                a_14[item_10] = _ring_words_reg_4[item_10];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_14[0]), "r"(a_14[1]), "r"(a_14[2]), "r"(a_14[3]), "r"(b_10[0]), "r"(b_10[1]));
            unsigned int _ring_words_reg_5[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_5[_lr] = _smem_ptr[((32 + k_tile_9) * 128 + lane * 4) + _lr];
            }
            unsigned int a_15[4];
            #pragma unroll
            for (int item_11 = 0; item_11 < 4; item_11++) {
                a_15[item_11] = _ring_words_reg_5[item_11];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_15[0]), "r"(a_15[1]), "r"(a_15[2]), "r"(a_15[3]), "r"(b_10[0]), "r"(b_10[1]));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr);
            mbarrier_wait(ring_full_addr + 8, 0);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int k_tile_16 = warp * 2;
            unsigned int b_17[2];
            int group_18 = lane / 4;
            int lane_pair_19 = lane % 4;
            b_17[0] = 0;
            b_17[1] = 0;
            if (group_18 < 1) {
                int kk_2 = column_6 + 256 + k_tile_16 * 16 + lane_pair_19 * 2;
                unsigned int _norm_words_reg_4[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_4[_lr] = _smem_ptr[(group_18 * 3072 + kk_2 / 2) + _lr];
                }
                unsigned int _norm_words_reg_5[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_5[_lr] = _smem_ptr[(group_18 * 3072 + kk_2 / 2 + 4) + _lr];
                }
                b_17[0] = _norm_words_reg_4[0];
                b_17[1] = _norm_words_reg_5[0];
            }
            unsigned int _ring_words_reg_6[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_6[_lr] = _smem_ptr[(9216 + k_tile_16 * 128 + lane * 4) + _lr];
            }
            unsigned int a_20[4];
            #pragma unroll
            for (int item_12 = 0; item_12 < 4; item_12++) {
                a_20[item_12] = _ring_words_reg_6[item_12];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_20[0]), "r"(a_20[1]), "r"(a_20[2]), "r"(a_20[3]), "r"(b_17[0]), "r"(b_17[1]));
            unsigned int _ring_words_reg_7[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_7[_lr] = _smem_ptr[(9216 + (16 + k_tile_16) * 128 + lane * 4) + _lr];
            }
            unsigned int a_21[4];
            #pragma unroll
            for (int item_13 = 0; item_13 < 4; item_13++) {
                a_21[item_13] = _ring_words_reg_7[item_13];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_21[0]), "r"(a_21[1]), "r"(a_21[2]), "r"(a_21[3]), "r"(b_17[0]), "r"(b_17[1]));
            unsigned int _ring_words_reg_8[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_8[_lr] = _smem_ptr[(9216 + (32 + k_tile_16) * 128 + lane * 4) + _lr];
            }
            unsigned int a_22[4];
            #pragma unroll
            for (int item_14 = 0; item_14 < 4; item_14++) {
                a_22[item_14] = _ring_words_reg_8[item_14];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_22[0]), "r"(a_22[1]), "r"(a_22[2]), "r"(a_22[3]), "r"(b_17[0]), "r"(b_17[1]));
            int k_tile_23 = warp * 2 + 1;
            unsigned int b_24[2];
            int group_25 = lane / 4;
            int lane_pair_26 = lane % 4;
            b_24[0] = 0;
            b_24[1] = 0;
            if (group_25 < 1) {
                int kk_3 = column_6 + 256 + k_tile_23 * 16 + lane_pair_26 * 2;
                unsigned int _norm_words_reg_6[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_6[_lr] = _smem_ptr[(group_25 * 3072 + kk_3 / 2) + _lr];
                }
                unsigned int _norm_words_reg_7[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_7[_lr] = _smem_ptr[(group_25 * 3072 + kk_3 / 2 + 4) + _lr];
                }
                b_24[0] = _norm_words_reg_6[0];
                b_24[1] = _norm_words_reg_7[0];
            }
            unsigned int _ring_words_reg_9[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_9[_lr] = _smem_ptr[(9216 + k_tile_23 * 128 + lane * 4) + _lr];
            }
            unsigned int a_27[4];
            #pragma unroll
            for (int item_15 = 0; item_15 < 4; item_15++) {
                a_27[item_15] = _ring_words_reg_9[item_15];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_27[0]), "r"(a_27[1]), "r"(a_27[2]), "r"(a_27[3]), "r"(b_24[0]), "r"(b_24[1]));
            unsigned int _ring_words_reg_10[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_10[_lr] = _smem_ptr[(9216 + (16 + k_tile_23) * 128 + lane * 4) + _lr];
            }
            unsigned int a_28[4];
            #pragma unroll
            for (int item_16 = 0; item_16 < 4; item_16++) {
                a_28[item_16] = _ring_words_reg_10[item_16];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_28[0]), "r"(a_28[1]), "r"(a_28[2]), "r"(a_28[3]), "r"(b_24[0]), "r"(b_24[1]));
            unsigned int _ring_words_reg_11[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_11[_lr] = _smem_ptr[(9216 + (32 + k_tile_23) * 128 + lane * 4) + _lr];
            }
            unsigned int a_29[4];
            #pragma unroll
            for (int item_17 = 0; item_17 < 4; item_17++) {
                a_29[item_17] = _ring_words_reg_11[item_17];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_29[0]), "r"(a_29[1]), "r"(a_29[2]), "r"(a_29[3]), "r"(b_24[0]), "r"(b_24[1]));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + 8);
            mbarrier_wait(ring_full_addr + 16, 0);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int k_tile_30 = warp * 2;
            unsigned int b_31[2];
            int group_32 = lane / 4;
            int lane_pair_33 = lane % 4;
            b_31[0] = 0;
            b_31[1] = 0;
            if (group_32 < 1) {
                int kk_4 = column_6 + 512 + k_tile_30 * 16 + lane_pair_33 * 2;
                unsigned int _norm_words_reg_8[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_8[_lr] = _smem_ptr[(group_32 * 3072 + kk_4 / 2) + _lr];
                }
                unsigned int _norm_words_reg_9[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_9[_lr] = _smem_ptr[(group_32 * 3072 + kk_4 / 2 + 4) + _lr];
                }
                b_31[0] = _norm_words_reg_8[0];
                b_31[1] = _norm_words_reg_9[0];
            }
            unsigned int _ring_words_reg_12[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_12[_lr] = _smem_ptr[(18432 + k_tile_30 * 128 + lane * 4) + _lr];
            }
            unsigned int a_34[4];
            #pragma unroll
            for (int item_18 = 0; item_18 < 4; item_18++) {
                a_34[item_18] = _ring_words_reg_12[item_18];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_34[0]), "r"(a_34[1]), "r"(a_34[2]), "r"(a_34[3]), "r"(b_31[0]), "r"(b_31[1]));
            unsigned int _ring_words_reg_13[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_13[_lr] = _smem_ptr[(18432 + (16 + k_tile_30) * 128 + lane * 4) + _lr];
            }
            unsigned int a_35[4];
            #pragma unroll
            for (int item_19 = 0; item_19 < 4; item_19++) {
                a_35[item_19] = _ring_words_reg_13[item_19];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_35[0]), "r"(a_35[1]), "r"(a_35[2]), "r"(a_35[3]), "r"(b_31[0]), "r"(b_31[1]));
            unsigned int _ring_words_reg_14[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_14[_lr] = _smem_ptr[(18432 + (32 + k_tile_30) * 128 + lane * 4) + _lr];
            }
            unsigned int a_36[4];
            #pragma unroll
            for (int item_20 = 0; item_20 < 4; item_20++) {
                a_36[item_20] = _ring_words_reg_14[item_20];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_36[0]), "r"(a_36[1]), "r"(a_36[2]), "r"(a_36[3]), "r"(b_31[0]), "r"(b_31[1]));
            int k_tile_37 = warp * 2 + 1;
            unsigned int b_38[2];
            int group_39 = lane / 4;
            int lane_pair_40 = lane % 4;
            b_38[0] = 0;
            b_38[1] = 0;
            if (group_39 < 1) {
                int kk_5 = column_6 + 512 + k_tile_37 * 16 + lane_pair_40 * 2;
                unsigned int _norm_words_reg_10[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_10[_lr] = _smem_ptr[(group_39 * 3072 + kk_5 / 2) + _lr];
                }
                unsigned int _norm_words_reg_11[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_11[_lr] = _smem_ptr[(group_39 * 3072 + kk_5 / 2 + 4) + _lr];
                }
                b_38[0] = _norm_words_reg_10[0];
                b_38[1] = _norm_words_reg_11[0];
            }
            unsigned int _ring_words_reg_15[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_15[_lr] = _smem_ptr[(18432 + k_tile_37 * 128 + lane * 4) + _lr];
            }
            unsigned int a_41[4];
            #pragma unroll
            for (int item_21 = 0; item_21 < 4; item_21++) {
                a_41[item_21] = _ring_words_reg_15[item_21];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_41[0]), "r"(a_41[1]), "r"(a_41[2]), "r"(a_41[3]), "r"(b_38[0]), "r"(b_38[1]));
            unsigned int _ring_words_reg_16[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_16[_lr] = _smem_ptr[(18432 + (16 + k_tile_37) * 128 + lane * 4) + _lr];
            }
            unsigned int a_42[4];
            #pragma unroll
            for (int item_22 = 0; item_22 < 4; item_22++) {
                a_42[item_22] = _ring_words_reg_16[item_22];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_42[0]), "r"(a_42[1]), "r"(a_42[2]), "r"(a_42[3]), "r"(b_38[0]), "r"(b_38[1]));
            unsigned int _ring_words_reg_17[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_17[_lr] = _smem_ptr[(18432 + (32 + k_tile_37) * 128 + lane * 4) + _lr];
            }
            unsigned int a_43[4];
            #pragma unroll
            for (int item_23 = 0; item_23 < 4; item_23++) {
                a_43[item_23] = _ring_words_reg_17[item_23];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_43[0]), "r"(a_43[1]), "r"(a_43[2]), "r"(a_43[3]), "r"(b_38[0]), "r"(b_38[1]));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + 16);
            mbarrier_wait(ring_full_addr + 24, 0);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int k_tile_44 = warp * 2;
            unsigned int b_45[2];
            int group_46 = lane / 4;
            int lane_pair_47 = lane % 4;
            b_45[0] = 0;
            b_45[1] = 0;
            if (group_46 < 1) {
                int kk_6 = column_6 + 768 + k_tile_44 * 16 + lane_pair_47 * 2;
                unsigned int _norm_words_reg_12[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_12[_lr] = _smem_ptr[(group_46 * 3072 + kk_6 / 2) + _lr];
                }
                unsigned int _norm_words_reg_13[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_13[_lr] = _smem_ptr[(group_46 * 3072 + kk_6 / 2 + 4) + _lr];
                }
                b_45[0] = _norm_words_reg_12[0];
                b_45[1] = _norm_words_reg_13[0];
            }
            unsigned int _ring_words_reg_18[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_18[_lr] = _smem_ptr[(27648 + k_tile_44 * 128 + lane * 4) + _lr];
            }
            unsigned int a_48[4];
            #pragma unroll
            for (int item_24 = 0; item_24 < 4; item_24++) {
                a_48[item_24] = _ring_words_reg_18[item_24];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_48[0]), "r"(a_48[1]), "r"(a_48[2]), "r"(a_48[3]), "r"(b_45[0]), "r"(b_45[1]));
            unsigned int _ring_words_reg_19[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_19[_lr] = _smem_ptr[(27648 + (16 + k_tile_44) * 128 + lane * 4) + _lr];
            }
            unsigned int a_49[4];
            #pragma unroll
            for (int item_25 = 0; item_25 < 4; item_25++) {
                a_49[item_25] = _ring_words_reg_19[item_25];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_49[0]), "r"(a_49[1]), "r"(a_49[2]), "r"(a_49[3]), "r"(b_45[0]), "r"(b_45[1]));
            unsigned int _ring_words_reg_20[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_20[_lr] = _smem_ptr[(27648 + (32 + k_tile_44) * 128 + lane * 4) + _lr];
            }
            unsigned int a_50[4];
            #pragma unroll
            for (int item_26 = 0; item_26 < 4; item_26++) {
                a_50[item_26] = _ring_words_reg_20[item_26];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_50[0]), "r"(a_50[1]), "r"(a_50[2]), "r"(a_50[3]), "r"(b_45[0]), "r"(b_45[1]));
            int k_tile_51 = warp * 2 + 1;
            unsigned int b_52[2];
            int group_53 = lane / 4;
            int lane_pair_54 = lane % 4;
            b_52[0] = 0;
            b_52[1] = 0;
            if (group_53 < 1) {
                int kk_7 = column_6 + 768 + k_tile_51 * 16 + lane_pair_54 * 2;
                unsigned int _norm_words_reg_14[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_14[_lr] = _smem_ptr[(group_53 * 3072 + kk_7 / 2) + _lr];
                }
                unsigned int _norm_words_reg_15[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_15[_lr] = _smem_ptr[(group_53 * 3072 + kk_7 / 2 + 4) + _lr];
                }
                b_52[0] = _norm_words_reg_14[0];
                b_52[1] = _norm_words_reg_15[0];
            }
            unsigned int _ring_words_reg_21[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_21[_lr] = _smem_ptr[(27648 + k_tile_51 * 128 + lane * 4) + _lr];
            }
            unsigned int a_55[4];
            #pragma unroll
            for (int item_27 = 0; item_27 < 4; item_27++) {
                a_55[item_27] = _ring_words_reg_21[item_27];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_55[0]), "r"(a_55[1]), "r"(a_55[2]), "r"(a_55[3]), "r"(b_52[0]), "r"(b_52[1]));
            unsigned int _ring_words_reg_22[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_22[_lr] = _smem_ptr[(27648 + (16 + k_tile_51) * 128 + lane * 4) + _lr];
            }
            unsigned int a_56[4];
            #pragma unroll
            for (int item_28 = 0; item_28 < 4; item_28++) {
                a_56[item_28] = _ring_words_reg_22[item_28];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_56[0]), "r"(a_56[1]), "r"(a_56[2]), "r"(a_56[3]), "r"(b_52[0]), "r"(b_52[1]));
            unsigned int _ring_words_reg_23[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_23[_lr] = _smem_ptr[(27648 + (32 + k_tile_51) * 128 + lane * 4) + _lr];
            }
            unsigned int a_57[4];
            #pragma unroll
            for (int item_29 = 0; item_29 < 4; item_29++) {
                a_57[item_29] = _ring_words_reg_23[item_29];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_57[0]), "r"(a_57[1]), "r"(a_57[2]), "r"(a_57[3]), "r"(b_52[0]), "r"(b_52[1]));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + 24);
            mbarrier_wait(ring_full_addr, 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int k_tile_58 = warp * 2;
            unsigned int b_59[2];
            int group_60 = lane / 4;
            int lane_pair_61 = lane % 4;
            b_59[0] = 0;
            b_59[1] = 0;
            if (group_60 < 1) {
                int kk_8 = column_6 + 1024 + k_tile_58 * 16 + lane_pair_61 * 2;
                unsigned int _norm_words_reg_16[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_16[_lr] = _smem_ptr[(group_60 * 3072 + kk_8 / 2) + _lr];
                }
                unsigned int _norm_words_reg_17[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_17[_lr] = _smem_ptr[(group_60 * 3072 + kk_8 / 2 + 4) + _lr];
                }
                b_59[0] = _norm_words_reg_16[0];
                b_59[1] = _norm_words_reg_17[0];
            }
            unsigned int _ring_words_reg_24[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_24[_lr] = _smem_ptr[(k_tile_58 * 128 + lane * 4) + _lr];
            }
            unsigned int a_62[4];
            #pragma unroll
            for (int item_30 = 0; item_30 < 4; item_30++) {
                a_62[item_30] = _ring_words_reg_24[item_30];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_62[0]), "r"(a_62[1]), "r"(a_62[2]), "r"(a_62[3]), "r"(b_59[0]), "r"(b_59[1]));
            unsigned int _ring_words_reg_25[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_25[_lr] = _smem_ptr[((16 + k_tile_58) * 128 + lane * 4) + _lr];
            }
            unsigned int a_63[4];
            #pragma unroll
            for (int item_31 = 0; item_31 < 4; item_31++) {
                a_63[item_31] = _ring_words_reg_25[item_31];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_63[0]), "r"(a_63[1]), "r"(a_63[2]), "r"(a_63[3]), "r"(b_59[0]), "r"(b_59[1]));
            unsigned int _ring_words_reg_26[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_26[_lr] = _smem_ptr[((32 + k_tile_58) * 128 + lane * 4) + _lr];
            }
            unsigned int a_64[4];
            #pragma unroll
            for (int item_32 = 0; item_32 < 4; item_32++) {
                a_64[item_32] = _ring_words_reg_26[item_32];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_64[0]), "r"(a_64[1]), "r"(a_64[2]), "r"(a_64[3]), "r"(b_59[0]), "r"(b_59[1]));
            int k_tile_65 = warp * 2 + 1;
            unsigned int b_66[2];
            int group_67 = lane / 4;
            int lane_pair_68 = lane % 4;
            b_66[0] = 0;
            b_66[1] = 0;
            if (group_67 < 1) {
                int kk_9 = column_6 + 1024 + k_tile_65 * 16 + lane_pair_68 * 2;
                unsigned int _norm_words_reg_18[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_18[_lr] = _smem_ptr[(group_67 * 3072 + kk_9 / 2) + _lr];
                }
                unsigned int _norm_words_reg_19[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_19[_lr] = _smem_ptr[(group_67 * 3072 + kk_9 / 2 + 4) + _lr];
                }
                b_66[0] = _norm_words_reg_18[0];
                b_66[1] = _norm_words_reg_19[0];
            }
            unsigned int _ring_words_reg_27[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_27[_lr] = _smem_ptr[(k_tile_65 * 128 + lane * 4) + _lr];
            }
            unsigned int a_69[4];
            #pragma unroll
            for (int item_33 = 0; item_33 < 4; item_33++) {
                a_69[item_33] = _ring_words_reg_27[item_33];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_69[0]), "r"(a_69[1]), "r"(a_69[2]), "r"(a_69[3]), "r"(b_66[0]), "r"(b_66[1]));
            unsigned int _ring_words_reg_28[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_28[_lr] = _smem_ptr[((16 + k_tile_65) * 128 + lane * 4) + _lr];
            }
            unsigned int a_70[4];
            #pragma unroll
            for (int item_34 = 0; item_34 < 4; item_34++) {
                a_70[item_34] = _ring_words_reg_28[item_34];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_70[0]), "r"(a_70[1]), "r"(a_70[2]), "r"(a_70[3]), "r"(b_66[0]), "r"(b_66[1]));
            unsigned int _ring_words_reg_29[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_29[_lr] = _smem_ptr[((32 + k_tile_65) * 128 + lane * 4) + _lr];
            }
            unsigned int a_71[4];
            #pragma unroll
            for (int item_35 = 0; item_35 < 4; item_35++) {
                a_71[item_35] = _ring_words_reg_29[item_35];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_71[0]), "r"(a_71[1]), "r"(a_71[2]), "r"(a_71[3]), "r"(b_66[0]), "r"(b_66[1]));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr);
            mbarrier_wait(ring_full_addr + 8, 1);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            int k_tile_72 = warp * 2;
            unsigned int b_73[2];
            int group_74 = lane / 4;
            int lane_pair_75 = lane % 4;
            b_73[0] = 0;
            b_73[1] = 0;
            if (group_74 < 1) {
                int kk_10 = column_6 + 1280 + k_tile_72 * 16 + lane_pair_75 * 2;
                unsigned int _norm_words_reg_20[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_20[_lr] = _smem_ptr[(group_74 * 3072 + kk_10 / 2) + _lr];
                }
                unsigned int _norm_words_reg_21[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_21[_lr] = _smem_ptr[(group_74 * 3072 + kk_10 / 2 + 4) + _lr];
                }
                b_73[0] = _norm_words_reg_20[0];
                b_73[1] = _norm_words_reg_21[0];
            }
            unsigned int _ring_words_reg_30[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_30[_lr] = _smem_ptr[(9216 + k_tile_72 * 128 + lane * 4) + _lr];
            }
            unsigned int a_76[4];
            #pragma unroll
            for (int item_36 = 0; item_36 < 4; item_36++) {
                a_76[item_36] = _ring_words_reg_30[item_36];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_76[0]), "r"(a_76[1]), "r"(a_76[2]), "r"(a_76[3]), "r"(b_73[0]), "r"(b_73[1]));
            unsigned int _ring_words_reg_31[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_31[_lr] = _smem_ptr[(9216 + (16 + k_tile_72) * 128 + lane * 4) + _lr];
            }
            unsigned int a_77[4];
            #pragma unroll
            for (int item_37 = 0; item_37 < 4; item_37++) {
                a_77[item_37] = _ring_words_reg_31[item_37];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_77[0]), "r"(a_77[1]), "r"(a_77[2]), "r"(a_77[3]), "r"(b_73[0]), "r"(b_73[1]));
            unsigned int _ring_words_reg_32[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_32[_lr] = _smem_ptr[(9216 + (32 + k_tile_72) * 128 + lane * 4) + _lr];
            }
            unsigned int a_78[4];
            #pragma unroll
            for (int item_38 = 0; item_38 < 4; item_38++) {
                a_78[item_38] = _ring_words_reg_32[item_38];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_78[0]), "r"(a_78[1]), "r"(a_78[2]), "r"(a_78[3]), "r"(b_73[0]), "r"(b_73[1]));
            int k_tile_79 = warp * 2 + 1;
            unsigned int b_80[2];
            int group_81 = lane / 4;
            int lane_pair_82 = lane % 4;
            b_80[0] = 0;
            b_80[1] = 0;
            if (group_81 < 1) {
                int kk_11 = column_6 + 1280 + k_tile_79 * 16 + lane_pair_82 * 2;
                unsigned int _norm_words_reg_22[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_22[_lr] = _smem_ptr[(group_81 * 3072 + kk_11 / 2) + _lr];
                }
                unsigned int _norm_words_reg_23[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _norm_words_reg_23[_lr] = _smem_ptr[(group_81 * 3072 + kk_11 / 2 + 4) + _lr];
                }
                b_80[0] = _norm_words_reg_22[0];
                b_80[1] = _norm_words_reg_23[0];
            }
            unsigned int _ring_words_reg_33[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_33[_lr] = _smem_ptr[(9216 + k_tile_79 * 128 + lane * 4) + _lr];
            }
            unsigned int a_83[4];
            #pragma unroll
            for (int item_39 = 0; item_39 < 4; item_39++) {
                a_83[item_39] = _ring_words_reg_33[item_39];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                : "r"(a_83[0]), "r"(a_83[1]), "r"(a_83[2]), "r"(a_83[3]), "r"(b_80[0]), "r"(b_80[1]));
            unsigned int _ring_words_reg_34[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_34[_lr] = _smem_ptr[(9216 + (16 + k_tile_79) * 128 + lane * 4) + _lr];
            }
            unsigned int a_84[4];
            #pragma unroll
            for (int item_40 = 0; item_40 < 4; item_40++) {
                a_84[item_40] = _ring_words_reg_34[item_40];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                : "r"(a_84[0]), "r"(a_84[1]), "r"(a_84[2]), "r"(a_84[3]), "r"(b_80[0]), "r"(b_80[1]));
            unsigned int _ring_words_reg_35[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _ring_words_reg_35[_lr] = _smem_ptr[(9216 + (32 + k_tile_79) * 128 + lane * 4) + _lr];
            }
            unsigned int a_85[4];
            #pragma unroll
            for (int item_41 = 0; item_41 < 4; item_41++) {
                a_85[item_41] = _ring_words_reg_35[item_41];
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                : "r"(a_85[0]), "r"(a_85[1]), "r"(a_85[2]), "r"(a_85[3]), "r"(b_80[0]), "r"(b_80[1]));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + 8);
            int group_86 = lane / 4;
            int lane_pair_87 = lane % 4;
            if (lane_pair_87 * 2 < 1) {
                #pragma unroll
                for (int m = 0; m < 3; m++) {
                    int base = (warp + lane_pair_87 * 2) * 48 + m * 16 + group_86;
                    scratch[base] = accum[m * 4];
                    scratch[base + 8] = accum[m * 4 + 2];
                    if (lane_pair_87 * 2 + 1 < 1) {
                        scratch[base + 48] = accum[m * 4 + 1];
                        scratch[base + 48 + 8] = accum[m * 4 + 3];
                    }
                }
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 48) {
                float total_1 = scratch[tid];
                #pragma unroll
                for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                    total_1 = total_1 + scratch[warp_2 * 48 + tid];
                }
                local_o[tid] = total_1;
                {
                    LocalO[tid / 48 * 6144 + bid * 48 + tid % 48] = total_1;
                }
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            unsigned int generation = epoch + 1;
            unsigned int tag_high = (128 | generation & 127) << 24;
            int parity = (int)(generation % 2);
            if (tid < 56) {
                int token = tid / 56;
                int packed_peer = tid / 8 % 7;
                int chunk = tid % 8;
                int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                unsigned int _local_o_words_reg_0[3];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 3; _lr++)
                        _local_o_words_reg_0[_lr] = _smem_ptr[(token * 24 + chunk * 3) + _lr];
                }
                unsigned int words[4];
                words[0] = _local_o_words_reg_0[0] & 16777215 | tag_high;
                words[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high;
                words[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high;
                words[3] = _local_o_words_reg_0[2] >> 8 | tag_high;
                int first = token * 57344 + source_slot * 8192 + parity * 4096 + bid * 32 + chunk * 4;
                unsigned long long base_1 = peer_base0;
                if (destination == 1) {
                    base_1 = peer_base1;
                }
                if (destination == 2) {
                    base_1 = peer_base2;
                }
                if (destination == 3) {
                    base_1 = peer_base3;
                }
                if (destination == 4) {
                    base_1 = peer_base4;
                }
                if (destination == 5) {
                    base_1 = peer_base5;
                }
                if (destination == 6) {
                    base_1 = peer_base6;
                }
                if (destination == 7) {
                    base_1 = peer_base7;
                }
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_1 + (unsigned long long)(first * 4))), "r"((words)[0]), "r"((words)[1]), "r"((words)[2]), "r"((words)[3]) : "memory");
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            int query_row = warp / 2;
            if (warp % 2 == 0 && lane < 12 && query_row < 1) {
                float sums[4];
                #pragma unroll
                for (int item_42 = 0; item_42 < 4; item_42++) {
                    sums[item_42] = 0.0f;
                }
                #pragma unroll
                for (int physical = 0; physical < 8; physical++) {
                    int slot = ((physical < peer_rank) ? physical : physical - 1);
                    unsigned int packed_3[2];
                    if (physical == peer_rank) {
                        unsigned int _local_o_words_reg_1[2];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 2; _lr++)
                                _local_o_words_reg_1[_lr] = _smem_ptr[(query_row * 24 + lane * 2) + _lr];
                        }
                        packed_3[0] = _local_o_words_reg_1[0];
                        packed_3[1] = _local_o_words_reg_1[1];
                    } else {
                        unsigned int _received_words_reg_0[2];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 2; _lr++)
                                _received_words_reg_0[_lr] = _smem_ptr[((query_row * 7 + slot) * 24 + lane * 2) + _lr];
                        }
                        packed_3[0] = _received_words_reg_0[0];
                        packed_3[1] = _received_words_reg_0[1];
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
                            : "r"(packed_3[_pair]));
                    }
                    #pragma unroll
                    for (int item_43 = 0; item_43 < 4; item_43++) {
                        sums[item_43] = sums[item_43] + packed_f32[item_43];
                    }
                }
                unsigned int reduced[2];
                #pragma unroll
                for (int _lp = 0; _lp < 2; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                    reduced[_lp] = *(uint32_t*)&_bf2;
                }
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)((query_row * 24 + lane * 2) * 4)), "r"(reduced[0]), "r"(reduced[1]) : "memory");
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 48) {
                {
                    #pragma unroll
                    for (int token_1 = 0; token_1 < 1; token_1++) {
                        Final[token_1 * 6144 + bid * 48 + tid] = (float)local_o[token_1 * 48 + tid];
                    }
                }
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
                    epoch_slot[0] = ticket / 128;
                }
            }
            #pragma unroll
            for (int page = 0; page < 4; page++) {
                int slot_1 = page % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1) * 8, page / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0) : "l"(Weight + (unsigned long long)((bid * 6 + page) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_1 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(Weight) + ((unsigned long long)((bid * 6 + page) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_1) * 8), "l"(l2_range_policy_0) : "memory");
                    }
                }
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            #pragma unroll
            for (int page_1 = 4; page_1 < 6; page_1++) {
                int slot_2 = page_1 % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2) * 8, page_1 / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_1;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_1) : "l"(Weight + (unsigned long long)((bid * 6 + page_1) * 24576)), "r"(24576), "r"(24576));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_2) * 8, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_2 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(Weight) + ((unsigned long long)((bid * 6 + page_1) * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                               "r"(ring_full_addr + (slot_2) * 8), "l"(l2_range_policy_0_1) : "memory");
                    }
                }
            }
            int lane_1 = tid - 256;
            unsigned int generation_1 = epoch_1 + 1;
            int parity_1 = (int)(generation_1 % 2);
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
            int item_44 = lane_1;
            unsigned int incoming[3];
            unsigned int tag8 = 128 | generation_1 & 127;
            if (lane_1 < 56) {
                #pragma unroll 1
                for (int _poll = 0; _poll < 1; _poll += 0) {
                    uint32_t _sysv_ld_0[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(base_2) + (item_44 / 56 * 57344 + item_44 / 8 % 7 * 8192 + parity_1 * 4096 + bid * 32 + item_44 % 8 * 4)) : "memory");
                    unsigned int stale = 0;
                    stale = stale | _sysv_ld_0[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_0[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_0[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_0[3] >> 24 ^ tag8;
                    if (stale == 0) {
                        incoming[0] = _sysv_ld_0[0] & 16777215 | _sysv_ld_0[1] << 24;
                        incoming[1] = _sysv_ld_0[1] >> 8 & 65535 | _sysv_ld_0[2] << 16;
                        incoming[2] = _sysv_ld_0[2] >> 16 & 255 | _sysv_ld_0[3] << 8;
                        break;
                    }
                }
            }
            int item_0 = lane_1;
            if (item_0 < 56) {
                int word = item_0 / 8 * 24 + item_0 % 8 * 3;
                #pragma unroll
                for (int pair_1 = 0; pair_1 < 3; pair_1++) {
                    received_words[word + pair_1] = incoming[pair_1];
                }
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
        }
    }

    // Cleanup
}

} // extern "C"

