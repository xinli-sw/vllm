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
#define SMEM_EPOCH_SLOT_OFF 9216
#define SMEM_EPOCH_SLOT_STAGE_BYTES 4
#define SMEM_EPOCH_SLOT_STRIDE 4
#define SMEM_RESIDUAL_OFF 9344
#define SMEM_RESIDUAL_STAGE_BYTES 384
#define SMEM_RESIDUAL_STRIDE 384
#define SMEM_LOCAL_O_OFF 9728
#define SMEM_LOCAL_O_STAGE_BYTES 384
#define SMEM_LOCAL_O_STRIDE 384
#define SMEM_LOCAL_O_WORDS_OFF 9728
#define SMEM_LOCAL_O_WORDS_STAGE_BYTES 384
#define SMEM_LOCAL_O_WORDS_STRIDE 384
#define SMEM_RECEIVED_WORDS_OFF 10112
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 2688
#define SMEM_RECEIVED_WORDS_STRIDE 2688
#define SMEM_ACT_WORDS_OFF 12800
#define SMEM_ACT_WORDS_STAGE_BYTES 12288
#define SMEM_ACT_WORDS_STRIDE 12288
#define SMEM_ACT_OFF 12800
#define SMEM_ACT_STAGE_BYTES 12288
#define SMEM_ACT_STRIDE 12288
#define SMEM_NORM_OFF 25600
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 25600
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_RING_OFF 74752
#define SMEM_RING_STAGE_BYTES 131584
#define SMEM_RING_STRIDE 131584
#define SMEM_RING_WORDS_OFF 74752
#define SMEM_RING_WORDS_STAGE_BYTES 131584
#define SMEM_RING_WORDS_STRIDE 131584
#define SMEM_RING_F32_OFF 74752
#define SMEM_RING_F32_STAGE_BYTES 131584
#define SMEM_RING_F32_STRIDE 131584
#define SMEM_TOTAL 206336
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
kernel_glm53_dense_ffn_q4_w8a8(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Gamma, uint8_t* __restrict__ DenseUp, uint8_t* __restrict__ DenseDown, float* __restrict__ ActInvScales, __nv_bfloat16* __restrict__ Activation, __nv_bfloat16* __restrict__ LocalO, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7)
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
    unsigned int* epoch_slot = reinterpret_cast<unsigned int*>(smem_raw + 9216);
    const int epoch_slot_addr = smem + 9216;
    __nv_bfloat16* residual = reinterpret_cast<__nv_bfloat16*>(smem_raw + 9344);
    const int residual_addr = smem + 9344;
    __nv_bfloat16* local_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 9728);
    const int local_o_addr = smem + 9728;
    unsigned int* local_o_words = reinterpret_cast<unsigned int*>(smem_raw + 9728);
    const int local_o_words_addr = smem + 9728;
    unsigned int* received_words = reinterpret_cast<unsigned int*>(smem_raw + 10112);
    const int received_words_addr = smem + 10112;
    unsigned int* act_words = reinterpret_cast<unsigned int*>(smem_raw + 12800);
    const int act_words_addr = smem + 12800;
    __nv_bfloat16* act = reinterpret_cast<__nv_bfloat16*>(smem_raw + 12800);
    const int act_addr = smem + 12800;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 25600);
    const int norm_addr = smem + 25600;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 25600);
    const int norm_words_addr = smem + 25600;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 74752);
    const int ring_addr = smem + 74752;
    unsigned long long* ring_words = reinterpret_cast<unsigned long long*>(smem_raw + 74752);
    const int ring_words_addr = smem + 74752;
    float* ring_f32 = reinterpret_cast<float*>(smem_raw + 74752);
    const int ring_f32_addr = smem + 74752;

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
            float inv_input = ActInvScales[0];
            float inv_act = ActInvScales[1];
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            if (bid < 96) {
                mbarrier_wait(x_full_addr, 0);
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
                float w8_values[24];
                float w8_square = 0.0f;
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
                    w8_values[item] = _norm_words_reg_0_f32[item];
                    float _fma_0 = __fmaf_rn(_norm_words_reg_0_f32[item], _norm_words_reg_0_f32[item], w8_square);
                    w8_square = _fma_0;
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
                    w8_values[8 + item_1] = _norm_words_reg_1_f32[item_1];
                    float _fma_1 = __fmaf_rn(_norm_words_reg_1_f32[item_1], _norm_words_reg_1_f32[item_1], w8_square);
                    w8_square = _fma_1;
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
                    w8_values[16 + item_2] = _norm_words_reg_2_f32[item_2];
                    float _fma_2 = __fmaf_rn(_norm_words_reg_2_f32[item_2], _norm_words_reg_2_f32[item_2], w8_square);
                    w8_square = _fma_2;
                }
                #pragma unroll
                for (int step = 0; step < 5; step++) {
                    float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, w8_square, 16 >> step, 32);
                    w8_square = w8_square + _shfl_down_0;
                }
                if (lane == 0) {
                    scratch[warp] = w8_square;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float w8_total = scratch[0];
                #pragma unroll
                for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                    w8_total = w8_total + scratch[warp_1];
                }
                float _fdiv_rn_0 = __fdiv_rn(w8_total, 6144.0f);
                float _rsqrt_0 = rsqrtf(_fdiv_rn_0 + 1e-05f);
                float w8_inverse = _rsqrt_0;
                unsigned int w8_packed[4];
                #pragma unroll
                for (int pair = 0; pair < 4; pair++) {
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(w8_values[2 * pair] * w8_inverse * _vec_load_0[2 * pair]);
                    float _cvt_f32_0 = __bfloat162float(_cvt_bf16_0);
                    float w8_lo = _cvt_f32_0;
                    __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(w8_values[2 * pair + 1] * w8_inverse * _vec_load_0[2 * pair + 1]);
                    float _cvt_f32_1 = __bfloat162float(_cvt_bf16_1);
                    float w8_hi = _cvt_f32_1;
                    uint16_t _e4m3x2_f32_0;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(w8_hi * inv_input), "f"(w8_lo * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_0;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_0) : "h"(_e4m3x2_f32_0));
                    w8_packed[pair] = _bf16x2_from_e4m3x2_0;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(tid * 8 * 2)), "r"(w8_packed[0]), "r"(w8_packed[1]), "r"(w8_packed[2]), "r"(w8_packed[3]) : "memory");
                unsigned int w8_packed_0[4];
                #pragma unroll
                for (int pair_1 = 0; pair_1 < 4; pair_1++) {
                    __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(w8_values[8 + 2 * pair_1] * w8_inverse * _vec_load_1[2 * pair_1]);
                    float _cvt_f32_2 = __bfloat162float(_cvt_bf16_2);
                    float w8_lo_1 = _cvt_f32_2;
                    __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(w8_values[8 + 2 * pair_1 + 1] * w8_inverse * _vec_load_1[2 * pair_1 + 1]);
                    float _cvt_f32_3 = __bfloat162float(_cvt_bf16_3);
                    float w8_hi_1 = _cvt_f32_3;
                    uint16_t _e4m3x2_f32_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(w8_hi_1 * inv_input), "f"(w8_lo_1 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_1;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_1) : "h"(_e4m3x2_f32_1));
                    w8_packed_0[pair_1] = _bf16x2_from_e4m3x2_1;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(w8_packed_0[0]), "r"(w8_packed_0[1]), "r"(w8_packed_0[2]), "r"(w8_packed_0[3]) : "memory");
                unsigned int w8_packed_1[4];
                #pragma unroll
                for (int pair_2 = 0; pair_2 < 4; pair_2++) {
                    __nv_bfloat16 _cvt_bf16_4 = __float2bfloat16(w8_values[16 + 2 * pair_2] * w8_inverse * _vec_load_2[2 * pair_2]);
                    float _cvt_f32_4 = __bfloat162float(_cvt_bf16_4);
                    float w8_lo_2 = _cvt_f32_4;
                    __nv_bfloat16 _cvt_bf16_5 = __float2bfloat16(w8_values[16 + 2 * pair_2 + 1] * w8_inverse * _vec_load_2[2 * pair_2 + 1]);
                    float _cvt_f32_5 = __bfloat162float(_cvt_bf16_5);
                    float w8_hi_2 = _cvt_f32_5;
                    uint16_t _e4m3x2_f32_2;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_2) : "f"(w8_hi_2 * inv_input), "f"(w8_lo_2 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_2;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_2) : "h"(_e4m3x2_f32_2));
                    w8_packed_1[pair_2] = _bf16x2_from_e4m3x2_2;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(w8_packed_1[0]), "r"(w8_packed_1[1]), "r"(w8_packed_1[2]), "r"(w8_packed_1[3]) : "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int _norm_words_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_3[_lr] = _smem_ptr[((6144 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_4[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_4[_lr] = _smem_ptr[((8192 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_5[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_5[_lr] = _smem_ptr[((10240 + tid * 8) / 2) + _lr];
                }
                float w8_values_2[24];
                float w8_square_3 = 0.0f;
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
                #pragma unroll
                for (int item_3 = 0; item_3 < 8; item_3++) {
                    w8_values_2[item_3] = _norm_words_reg_3_f32[item_3];
                    float _fma_3 = __fmaf_rn(_norm_words_reg_3_f32[item_3], _norm_words_reg_3_f32[item_3], w8_square_3);
                    w8_square_3 = _fma_3;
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
                #pragma unroll
                for (int item_4 = 0; item_4 < 8; item_4++) {
                    w8_values_2[8 + item_4] = _norm_words_reg_4_f32[item_4];
                    float _fma_4 = __fmaf_rn(_norm_words_reg_4_f32[item_4], _norm_words_reg_4_f32[item_4], w8_square_3);
                    w8_square_3 = _fma_4;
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
                #pragma unroll
                for (int item_5 = 0; item_5 < 8; item_5++) {
                    w8_values_2[16 + item_5] = _norm_words_reg_5_f32[item_5];
                    float _fma_5 = __fmaf_rn(_norm_words_reg_5_f32[item_5], _norm_words_reg_5_f32[item_5], w8_square_3);
                    w8_square_3 = _fma_5;
                }
                #pragma unroll
                for (int step_1 = 0; step_1 < 5; step_1++) {
                    float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, w8_square_3, 16 >> step_1, 32);
                    w8_square_3 = w8_square_3 + _shfl_down_1;
                }
                if (lane == 0) {
                    scratch[warp] = w8_square_3;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float w8_total_4 = scratch[0];
                #pragma unroll
                for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                    w8_total_4 = w8_total_4 + scratch[warp_2];
                }
                float _fdiv_rn_1 = __fdiv_rn(w8_total_4, 6144.0f);
                float _rsqrt_1 = rsqrtf(_fdiv_rn_1 + 1e-05f);
                float w8_inverse_5 = _rsqrt_1;
                unsigned int w8_packed_6[4];
                #pragma unroll
                for (int pair_3 = 0; pair_3 < 4; pair_3++) {
                    __nv_bfloat16 _cvt_bf16_6 = __float2bfloat16(w8_values_2[2 * pair_3] * w8_inverse_5 * _vec_load_0[2 * pair_3]);
                    float _cvt_f32_6 = __bfloat162float(_cvt_bf16_6);
                    float w8_lo_3 = _cvt_f32_6;
                    __nv_bfloat16 _cvt_bf16_7 = __float2bfloat16(w8_values_2[2 * pair_3 + 1] * w8_inverse_5 * _vec_load_0[2 * pair_3 + 1]);
                    float _cvt_f32_7 = __bfloat162float(_cvt_bf16_7);
                    float w8_hi_3 = _cvt_f32_7;
                    uint16_t _e4m3x2_f32_3;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_3) : "f"(w8_hi_3 * inv_input), "f"(w8_lo_3 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_3;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_3) : "h"(_e4m3x2_f32_3));
                    w8_packed_6[pair_3] = _bf16x2_from_e4m3x2_3;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((6144 + tid * 8) * 2)), "r"(w8_packed_6[0]), "r"(w8_packed_6[1]), "r"(w8_packed_6[2]), "r"(w8_packed_6[3]) : "memory");
                unsigned int w8_packed_7[4];
                #pragma unroll
                for (int pair_4 = 0; pair_4 < 4; pair_4++) {
                    __nv_bfloat16 _cvt_bf16_8 = __float2bfloat16(w8_values_2[8 + 2 * pair_4] * w8_inverse_5 * _vec_load_1[2 * pair_4]);
                    float _cvt_f32_8 = __bfloat162float(_cvt_bf16_8);
                    float w8_lo_4 = _cvt_f32_8;
                    __nv_bfloat16 _cvt_bf16_9 = __float2bfloat16(w8_values_2[8 + 2 * pair_4 + 1] * w8_inverse_5 * _vec_load_1[2 * pair_4 + 1]);
                    float _cvt_f32_9 = __bfloat162float(_cvt_bf16_9);
                    float w8_hi_4 = _cvt_f32_9;
                    uint16_t _e4m3x2_f32_4;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_4) : "f"(w8_hi_4 * inv_input), "f"(w8_lo_4 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_4;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_4) : "h"(_e4m3x2_f32_4));
                    w8_packed_7[pair_4] = _bf16x2_from_e4m3x2_4;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((8192 + tid * 8) * 2)), "r"(w8_packed_7[0]), "r"(w8_packed_7[1]), "r"(w8_packed_7[2]), "r"(w8_packed_7[3]) : "memory");
                unsigned int w8_packed_8[4];
                #pragma unroll
                for (int pair_5 = 0; pair_5 < 4; pair_5++) {
                    __nv_bfloat16 _cvt_bf16_10 = __float2bfloat16(w8_values_2[16 + 2 * pair_5] * w8_inverse_5 * _vec_load_2[2 * pair_5]);
                    float _cvt_f32_10 = __bfloat162float(_cvt_bf16_10);
                    float w8_lo_5 = _cvt_f32_10;
                    __nv_bfloat16 _cvt_bf16_11 = __float2bfloat16(w8_values_2[16 + 2 * pair_5 + 1] * w8_inverse_5 * _vec_load_2[2 * pair_5 + 1]);
                    float _cvt_f32_11 = __bfloat162float(_cvt_bf16_11);
                    float w8_hi_5 = _cvt_f32_11;
                    uint16_t _e4m3x2_f32_5;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_5) : "f"(w8_hi_5 * inv_input), "f"(w8_lo_5 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_5;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_5) : "h"(_e4m3x2_f32_5));
                    w8_packed_8[pair_5] = _bf16x2_from_e4m3x2_5;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((10240 + tid * 8) * 2)), "r"(w8_packed_8[0]), "r"(w8_packed_8[1]), "r"(w8_packed_8[2]), "r"(w8_packed_8[3]) : "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int _norm_words_reg_6[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_6[_lr] = _smem_ptr[((12288 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_7[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_7[_lr] = _smem_ptr[((14336 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_8[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_8[_lr] = _smem_ptr[((16384 + tid * 8) / 2) + _lr];
                }
                float w8_values_9[24];
                float w8_square_10 = 0.0f;
                float _norm_words_reg_6_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_6_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_6_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_6[_pair]));
                }
                #pragma unroll
                for (int item_6 = 0; item_6 < 8; item_6++) {
                    w8_values_9[item_6] = _norm_words_reg_6_f32[item_6];
                    float _fma_6 = __fmaf_rn(_norm_words_reg_6_f32[item_6], _norm_words_reg_6_f32[item_6], w8_square_10);
                    w8_square_10 = _fma_6;
                }
                float _norm_words_reg_7_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_7_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_7_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_7[_pair]));
                }
                #pragma unroll
                for (int item_7 = 0; item_7 < 8; item_7++) {
                    w8_values_9[8 + item_7] = _norm_words_reg_7_f32[item_7];
                    float _fma_7 = __fmaf_rn(_norm_words_reg_7_f32[item_7], _norm_words_reg_7_f32[item_7], w8_square_10);
                    w8_square_10 = _fma_7;
                }
                float _norm_words_reg_8_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_8_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_8_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_8[_pair]));
                }
                #pragma unroll
                for (int item_8 = 0; item_8 < 8; item_8++) {
                    w8_values_9[16 + item_8] = _norm_words_reg_8_f32[item_8];
                    float _fma_8 = __fmaf_rn(_norm_words_reg_8_f32[item_8], _norm_words_reg_8_f32[item_8], w8_square_10);
                    w8_square_10 = _fma_8;
                }
                #pragma unroll
                for (int step_2 = 0; step_2 < 5; step_2++) {
                    float _shfl_down_2 = __shfl_down_sync(0xFFFFFFFF, w8_square_10, 16 >> step_2, 32);
                    w8_square_10 = w8_square_10 + _shfl_down_2;
                }
                if (lane == 0) {
                    scratch[warp] = w8_square_10;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float w8_total_11 = scratch[0];
                #pragma unroll
                for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                    w8_total_11 = w8_total_11 + scratch[warp_3];
                }
                float _fdiv_rn_2 = __fdiv_rn(w8_total_11, 6144.0f);
                float _rsqrt_2 = rsqrtf(_fdiv_rn_2 + 1e-05f);
                float w8_inverse_12 = _rsqrt_2;
                unsigned int w8_packed_13[4];
                #pragma unroll
                for (int pair_6 = 0; pair_6 < 4; pair_6++) {
                    __nv_bfloat16 _cvt_bf16_12 = __float2bfloat16(w8_values_9[2 * pair_6] * w8_inverse_12 * _vec_load_0[2 * pair_6]);
                    float _cvt_f32_12 = __bfloat162float(_cvt_bf16_12);
                    float w8_lo_6 = _cvt_f32_12;
                    __nv_bfloat16 _cvt_bf16_13 = __float2bfloat16(w8_values_9[2 * pair_6 + 1] * w8_inverse_12 * _vec_load_0[2 * pair_6 + 1]);
                    float _cvt_f32_13 = __bfloat162float(_cvt_bf16_13);
                    float w8_hi_6 = _cvt_f32_13;
                    uint16_t _e4m3x2_f32_6;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_6) : "f"(w8_hi_6 * inv_input), "f"(w8_lo_6 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_6;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_6) : "h"(_e4m3x2_f32_6));
                    w8_packed_13[pair_6] = _bf16x2_from_e4m3x2_6;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((12288 + tid * 8) * 2)), "r"(w8_packed_13[0]), "r"(w8_packed_13[1]), "r"(w8_packed_13[2]), "r"(w8_packed_13[3]) : "memory");
                unsigned int w8_packed_14[4];
                #pragma unroll
                for (int pair_7 = 0; pair_7 < 4; pair_7++) {
                    __nv_bfloat16 _cvt_bf16_14 = __float2bfloat16(w8_values_9[8 + 2 * pair_7] * w8_inverse_12 * _vec_load_1[2 * pair_7]);
                    float _cvt_f32_14 = __bfloat162float(_cvt_bf16_14);
                    float w8_lo_7 = _cvt_f32_14;
                    __nv_bfloat16 _cvt_bf16_15 = __float2bfloat16(w8_values_9[8 + 2 * pair_7 + 1] * w8_inverse_12 * _vec_load_1[2 * pair_7 + 1]);
                    float _cvt_f32_15 = __bfloat162float(_cvt_bf16_15);
                    float w8_hi_7 = _cvt_f32_15;
                    uint16_t _e4m3x2_f32_7;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_7) : "f"(w8_hi_7 * inv_input), "f"(w8_lo_7 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_7;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_7) : "h"(_e4m3x2_f32_7));
                    w8_packed_14[pair_7] = _bf16x2_from_e4m3x2_7;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((14336 + tid * 8) * 2)), "r"(w8_packed_14[0]), "r"(w8_packed_14[1]), "r"(w8_packed_14[2]), "r"(w8_packed_14[3]) : "memory");
                unsigned int w8_packed_15[4];
                #pragma unroll
                for (int pair_8 = 0; pair_8 < 4; pair_8++) {
                    __nv_bfloat16 _cvt_bf16_16 = __float2bfloat16(w8_values_9[16 + 2 * pair_8] * w8_inverse_12 * _vec_load_2[2 * pair_8]);
                    float _cvt_f32_16 = __bfloat162float(_cvt_bf16_16);
                    float w8_lo_8 = _cvt_f32_16;
                    __nv_bfloat16 _cvt_bf16_17 = __float2bfloat16(w8_values_9[16 + 2 * pair_8 + 1] * w8_inverse_12 * _vec_load_2[2 * pair_8 + 1]);
                    float _cvt_f32_17 = __bfloat162float(_cvt_bf16_17);
                    float w8_hi_8 = _cvt_f32_17;
                    uint16_t _e4m3x2_f32_8;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_8) : "f"(w8_hi_8 * inv_input), "f"(w8_lo_8 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_8;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_8) : "h"(_e4m3x2_f32_8));
                    w8_packed_15[pair_8] = _bf16x2_from_e4m3x2_8;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((16384 + tid * 8) * 2)), "r"(w8_packed_15[0]), "r"(w8_packed_15[1]), "r"(w8_packed_15[2]), "r"(w8_packed_15[3]) : "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int _norm_words_reg_9[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_9[_lr] = _smem_ptr[((18432 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_10[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_10[_lr] = _smem_ptr[((20480 + tid * 8) / 2) + _lr];
                }
                unsigned int _norm_words_reg_11[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_11[_lr] = _smem_ptr[((22528 + tid * 8) / 2) + _lr];
                }
                float w8_values_16[24];
                float w8_square_17 = 0.0f;
                float _norm_words_reg_9_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_9_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_9_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_9[_pair]));
                }
                #pragma unroll
                for (int item_9 = 0; item_9 < 8; item_9++) {
                    w8_values_16[item_9] = _norm_words_reg_9_f32[item_9];
                    float _fma_9 = __fmaf_rn(_norm_words_reg_9_f32[item_9], _norm_words_reg_9_f32[item_9], w8_square_17);
                    w8_square_17 = _fma_9;
                }
                float _norm_words_reg_10_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_10_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_10_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_10[_pair]));
                }
                #pragma unroll
                for (int item_10 = 0; item_10 < 8; item_10++) {
                    w8_values_16[8 + item_10] = _norm_words_reg_10_f32[item_10];
                    float _fma_10 = __fmaf_rn(_norm_words_reg_10_f32[item_10], _norm_words_reg_10_f32[item_10], w8_square_17);
                    w8_square_17 = _fma_10;
                }
                float _norm_words_reg_11_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_11_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_11_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_11[_pair]));
                }
                #pragma unroll
                for (int item_11 = 0; item_11 < 8; item_11++) {
                    w8_values_16[16 + item_11] = _norm_words_reg_11_f32[item_11];
                    float _fma_11 = __fmaf_rn(_norm_words_reg_11_f32[item_11], _norm_words_reg_11_f32[item_11], w8_square_17);
                    w8_square_17 = _fma_11;
                }
                #pragma unroll
                for (int step_3 = 0; step_3 < 5; step_3++) {
                    float _shfl_down_3 = __shfl_down_sync(0xFFFFFFFF, w8_square_17, 16 >> step_3, 32);
                    w8_square_17 = w8_square_17 + _shfl_down_3;
                }
                if (lane == 0) {
                    scratch[warp] = w8_square_17;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float w8_total_18 = scratch[0];
                #pragma unroll
                for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                    w8_total_18 = w8_total_18 + scratch[warp_4];
                }
                float _fdiv_rn_3 = __fdiv_rn(w8_total_18, 6144.0f);
                float _rsqrt_3 = rsqrtf(_fdiv_rn_3 + 1e-05f);
                float w8_inverse_19 = _rsqrt_3;
                unsigned int w8_packed_20[4];
                #pragma unroll
                for (int pair_9 = 0; pair_9 < 4; pair_9++) {
                    __nv_bfloat16 _cvt_bf16_18 = __float2bfloat16(w8_values_16[2 * pair_9] * w8_inverse_19 * _vec_load_0[2 * pair_9]);
                    float _cvt_f32_18 = __bfloat162float(_cvt_bf16_18);
                    float w8_lo_9 = _cvt_f32_18;
                    __nv_bfloat16 _cvt_bf16_19 = __float2bfloat16(w8_values_16[2 * pair_9 + 1] * w8_inverse_19 * _vec_load_0[2 * pair_9 + 1]);
                    float _cvt_f32_19 = __bfloat162float(_cvt_bf16_19);
                    float w8_hi_9 = _cvt_f32_19;
                    uint16_t _e4m3x2_f32_9;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_9) : "f"(w8_hi_9 * inv_input), "f"(w8_lo_9 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_9;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_9) : "h"(_e4m3x2_f32_9));
                    w8_packed_20[pair_9] = _bf16x2_from_e4m3x2_9;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((18432 + tid * 8) * 2)), "r"(w8_packed_20[0]), "r"(w8_packed_20[1]), "r"(w8_packed_20[2]), "r"(w8_packed_20[3]) : "memory");
                unsigned int w8_packed_21[4];
                #pragma unroll
                for (int pair_10 = 0; pair_10 < 4; pair_10++) {
                    __nv_bfloat16 _cvt_bf16_20 = __float2bfloat16(w8_values_16[8 + 2 * pair_10] * w8_inverse_19 * _vec_load_1[2 * pair_10]);
                    float _cvt_f32_20 = __bfloat162float(_cvt_bf16_20);
                    float w8_lo_10 = _cvt_f32_20;
                    __nv_bfloat16 _cvt_bf16_21 = __float2bfloat16(w8_values_16[8 + 2 * pair_10 + 1] * w8_inverse_19 * _vec_load_1[2 * pair_10 + 1]);
                    float _cvt_f32_21 = __bfloat162float(_cvt_bf16_21);
                    float w8_hi_10 = _cvt_f32_21;
                    uint16_t _e4m3x2_f32_10;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_10) : "f"(w8_hi_10 * inv_input), "f"(w8_lo_10 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_10;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_10) : "h"(_e4m3x2_f32_10));
                    w8_packed_21[pair_10] = _bf16x2_from_e4m3x2_10;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((20480 + tid * 8) * 2)), "r"(w8_packed_21[0]), "r"(w8_packed_21[1]), "r"(w8_packed_21[2]), "r"(w8_packed_21[3]) : "memory");
                unsigned int w8_packed_22[4];
                #pragma unroll
                for (int pair_11 = 0; pair_11 < 4; pair_11++) {
                    __nv_bfloat16 _cvt_bf16_22 = __float2bfloat16(w8_values_16[16 + 2 * pair_11] * w8_inverse_19 * _vec_load_2[2 * pair_11]);
                    float _cvt_f32_22 = __bfloat162float(_cvt_bf16_22);
                    float w8_lo_11 = _cvt_f32_22;
                    __nv_bfloat16 _cvt_bf16_23 = __float2bfloat16(w8_values_16[16 + 2 * pair_11 + 1] * w8_inverse_19 * _vec_load_2[2 * pair_11 + 1]);
                    float _cvt_f32_23 = __bfloat162float(_cvt_bf16_23);
                    float w8_hi_11 = _cvt_f32_23;
                    uint16_t _e4m3x2_f32_11;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_11) : "f"(w8_hi_11 * inv_input), "f"(w8_lo_11 * inv_input));
                    uint32_t _bf16x2_from_e4m3x2_11;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_11) : "h"(_e4m3x2_f32_11));
                    w8_packed_22[pair_11] = _bf16x2_from_e4m3x2_11;
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((22528 + tid * 8) * 2)), "r"(w8_packed_22[0]), "r"(w8_packed_22[1]), "r"(w8_packed_22[2]), "r"(w8_packed_22[3]) : "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch = epoch_slot[0];
            int first_down = 0;
            if (bid < 96) {
                float accum[8];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    #pragma unroll
                    for (int item_12 = 0; item_12 < 4; item_12++) {
                        accum[m * 4 + item_12] = 0.0f;
                    }
                }
                #pragma unroll
                for (int page = 0; page < 6; page++) {
                    int sequence = page;
                    int slot = sequence % 4;
                    mbarrier_wait(ring_full_addr + (slot) * 8, sequence / 4 % 2);
                    float page_acc[8];
                    int slot_words = slot * 4112;
                    unsigned int b_even[2];
                    unsigned int b_odd[2];
                    int k0 = page * 1024 + warp * 128;
                    unsigned long long _ring_words_reg_0[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_0[_lr] = _smem_ptr[(slot_words + warp * 8 * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_1[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_1[_lr] = _smem_ptr[(slot_words + (64 + warp * 8) * 32 + lane) + _lr];
                    }
                    unsigned int pair_even[4];
                    unsigned int pair_odd[4];
                    int lane_pair = lane % 4;
                    int base = lane / 4 % 4 * 3072 + (k0 + lane_pair * 2) / 2;
                    unsigned int _norm_words_reg_12[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_12[_lr] = _smem_ptr[(base) + _lr];
                    }
                    unsigned int _norm_words_reg_13[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_13[_lr] = _smem_ptr[(base + 4) + _lr];
                    }
                    b_even[0] = _norm_words_reg_12[0];
                    b_even[1] = _norm_words_reg_13[0];
                    unsigned long long _ring_words_reg_2[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_2[_lr] = _smem_ptr[(slot_words + (warp * 8 + 1) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_3[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_3[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 1) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0 = lane % 4;
                        int base_1 = lane / 4 % 4 * 3072 + (k0 + 16 + lane_pair_0 * 2) / 2;
                        unsigned int _norm_words_reg_14[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_14[_lr] = _smem_ptr[(base_1) + _lr];
                        }
                        unsigned int _norm_words_reg_15[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_15[_lr] = _smem_ptr[(base_1 + 4) + _lr];
                        }
                        b_odd[0] = _norm_words_reg_14[0];
                        b_odd[1] = _norm_words_reg_15[0];
                    }
                    unsigned int a[4];
                    uint16_t _mov_b64_unpack_u16x4_0;
                    uint16_t _mov_b64_unpack_u16x4_1;
                    uint16_t _mov_b64_unpack_u16x4_2;
                    uint16_t _mov_b64_unpack_u16x4_3;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_0), "=h"(_mov_b64_unpack_u16x4_1), "=h"(_mov_b64_unpack_u16x4_2), "=h"(_mov_b64_unpack_u16x4_3) : "l"(_ring_words_reg_0[0]));
                    uint32_t _bf16x2_from_e4m3x2_12;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_12) : "h"(_mov_b64_unpack_u16x4_0));
                    a[0] = _bf16x2_from_e4m3x2_12;
                    uint32_t _bf16x2_from_e4m3x2_13;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_13) : "h"(_mov_b64_unpack_u16x4_1));
                    a[1] = _bf16x2_from_e4m3x2_13;
                    uint32_t _bf16x2_from_e4m3x2_14;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_14) : "h"(_mov_b64_unpack_u16x4_2));
                    a[2] = _bf16x2_from_e4m3x2_14;
                    uint32_t _bf16x2_from_e4m3x2_15;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_15) : "h"(_mov_b64_unpack_u16x4_3));
                    a[3] = _bf16x2_from_e4m3x2_15;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(page_acc[0]), "=f"(page_acc[1]), "=f"(page_acc[2]), "=f"(page_acc[3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_even[0]), "r"(b_even[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    unsigned int a_0[4];
                    uint16_t _mov_b64_unpack_u16x4_4;
                    uint16_t _mov_b64_unpack_u16x4_5;
                    uint16_t _mov_b64_unpack_u16x4_6;
                    uint16_t _mov_b64_unpack_u16x4_7;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_4), "=h"(_mov_b64_unpack_u16x4_5), "=h"(_mov_b64_unpack_u16x4_6), "=h"(_mov_b64_unpack_u16x4_7) : "l"(_ring_words_reg_1[0]));
                    uint32_t _bf16x2_from_e4m3x2_16;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_16) : "h"(_mov_b64_unpack_u16x4_4));
                    a_0[0] = _bf16x2_from_e4m3x2_16;
                    uint32_t _bf16x2_from_e4m3x2_17;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_17) : "h"(_mov_b64_unpack_u16x4_5));
                    a_0[1] = _bf16x2_from_e4m3x2_17;
                    uint32_t _bf16x2_from_e4m3x2_18;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_18) : "h"(_mov_b64_unpack_u16x4_6));
                    a_0[2] = _bf16x2_from_e4m3x2_18;
                    uint32_t _bf16x2_from_e4m3x2_19;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_19) : "h"(_mov_b64_unpack_u16x4_7));
                    a_0[3] = _bf16x2_from_e4m3x2_19;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(page_acc[4]), "=f"(page_acc[(4) + 1]), "=f"(page_acc[(4) + 2]), "=f"(page_acc[(4) + 3])
                        : "r"(a_0[0]), "r"(a_0[1]), "r"(a_0[2]), "r"(a_0[3]), "r"(b_even[0]), "r"(b_even[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    unsigned long long _ring_words_reg_4[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_4[_lr] = _smem_ptr[(slot_words + (warp * 8 + 2) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_5[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_5[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 2) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_1 = lane % 4;
                        int base_1_1 = lane / 4 % 4 * 3072 + (k0 + 32 + lane_pair_0_1 * 2) / 2;
                        unsigned int _norm_words_reg_16[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_16[_lr] = _smem_ptr[(base_1_1) + _lr];
                        }
                        unsigned int _norm_words_reg_17[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_17[_lr] = _smem_ptr[(base_1_1 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_16[0];
                        b_even[1] = _norm_words_reg_17[0];
                    }
                    unsigned int a_1[4];
                    uint16_t _mov_b64_unpack_u16x4_8;
                    uint16_t _mov_b64_unpack_u16x4_9;
                    uint16_t _mov_b64_unpack_u16x4_10;
                    uint16_t _mov_b64_unpack_u16x4_11;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_8), "=h"(_mov_b64_unpack_u16x4_9), "=h"(_mov_b64_unpack_u16x4_10), "=h"(_mov_b64_unpack_u16x4_11) : "l"(_ring_words_reg_2[0]));
                    uint32_t _bf16x2_from_e4m3x2_20;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_20) : "h"(_mov_b64_unpack_u16x4_8));
                    a_1[0] = _bf16x2_from_e4m3x2_20;
                    uint32_t _bf16x2_from_e4m3x2_21;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_21) : "h"(_mov_b64_unpack_u16x4_9));
                    a_1[1] = _bf16x2_from_e4m3x2_21;
                    uint32_t _bf16x2_from_e4m3x2_22;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_22) : "h"(_mov_b64_unpack_u16x4_10));
                    a_1[2] = _bf16x2_from_e4m3x2_22;
                    uint32_t _bf16x2_from_e4m3x2_23;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_23) : "h"(_mov_b64_unpack_u16x4_11));
                    a_1[3] = _bf16x2_from_e4m3x2_23;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_1[0]), "r"(a_1[1]), "r"(a_1[2]), "r"(a_1[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned int a_2[4];
                    uint16_t _mov_b64_unpack_u16x4_12;
                    uint16_t _mov_b64_unpack_u16x4_13;
                    uint16_t _mov_b64_unpack_u16x4_14;
                    uint16_t _mov_b64_unpack_u16x4_15;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_12), "=h"(_mov_b64_unpack_u16x4_13), "=h"(_mov_b64_unpack_u16x4_14), "=h"(_mov_b64_unpack_u16x4_15) : "l"(_ring_words_reg_3[0]));
                    uint32_t _bf16x2_from_e4m3x2_24;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_24) : "h"(_mov_b64_unpack_u16x4_12));
                    a_2[0] = _bf16x2_from_e4m3x2_24;
                    uint32_t _bf16x2_from_e4m3x2_25;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_25) : "h"(_mov_b64_unpack_u16x4_13));
                    a_2[1] = _bf16x2_from_e4m3x2_25;
                    uint32_t _bf16x2_from_e4m3x2_26;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_26) : "h"(_mov_b64_unpack_u16x4_14));
                    a_2[2] = _bf16x2_from_e4m3x2_26;
                    uint32_t _bf16x2_from_e4m3x2_27;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_27) : "h"(_mov_b64_unpack_u16x4_15));
                    a_2[3] = _bf16x2_from_e4m3x2_27;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_2[0]), "r"(a_2[1]), "r"(a_2[2]), "r"(a_2[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned long long _ring_words_reg_6[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_6[_lr] = _smem_ptr[(slot_words + (warp * 8 + 3) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_7[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_7[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 3) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_2 = lane % 4;
                        int base_1_2 = lane / 4 % 4 * 3072 + (k0 + 48 + lane_pair_0_2 * 2) / 2;
                        unsigned int _norm_words_reg_18[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_18[_lr] = _smem_ptr[(base_1_2) + _lr];
                        }
                        unsigned int _norm_words_reg_19[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_19[_lr] = _smem_ptr[(base_1_2 + 4) + _lr];
                        }
                        b_odd[0] = _norm_words_reg_18[0];
                        b_odd[1] = _norm_words_reg_19[0];
                    }
                    unsigned int a_3[4];
                    uint16_t _mov_b64_unpack_u16x4_16;
                    uint16_t _mov_b64_unpack_u16x4_17;
                    uint16_t _mov_b64_unpack_u16x4_18;
                    uint16_t _mov_b64_unpack_u16x4_19;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_16), "=h"(_mov_b64_unpack_u16x4_17), "=h"(_mov_b64_unpack_u16x4_18), "=h"(_mov_b64_unpack_u16x4_19) : "l"(_ring_words_reg_4[0]));
                    uint32_t _bf16x2_from_e4m3x2_28;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_28) : "h"(_mov_b64_unpack_u16x4_16));
                    a_3[0] = _bf16x2_from_e4m3x2_28;
                    uint32_t _bf16x2_from_e4m3x2_29;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_29) : "h"(_mov_b64_unpack_u16x4_17));
                    a_3[1] = _bf16x2_from_e4m3x2_29;
                    uint32_t _bf16x2_from_e4m3x2_30;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_30) : "h"(_mov_b64_unpack_u16x4_18));
                    a_3[2] = _bf16x2_from_e4m3x2_30;
                    uint32_t _bf16x2_from_e4m3x2_31;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_31) : "h"(_mov_b64_unpack_u16x4_19));
                    a_3[3] = _bf16x2_from_e4m3x2_31;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_3[0]), "r"(a_3[1]), "r"(a_3[2]), "r"(a_3[3]), "r"(b_even[0]), "r"(b_even[1]));
                    unsigned int a_4[4];
                    uint16_t _mov_b64_unpack_u16x4_20;
                    uint16_t _mov_b64_unpack_u16x4_21;
                    uint16_t _mov_b64_unpack_u16x4_22;
                    uint16_t _mov_b64_unpack_u16x4_23;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_20), "=h"(_mov_b64_unpack_u16x4_21), "=h"(_mov_b64_unpack_u16x4_22), "=h"(_mov_b64_unpack_u16x4_23) : "l"(_ring_words_reg_5[0]));
                    uint32_t _bf16x2_from_e4m3x2_32;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_32) : "h"(_mov_b64_unpack_u16x4_20));
                    a_4[0] = _bf16x2_from_e4m3x2_32;
                    uint32_t _bf16x2_from_e4m3x2_33;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_33) : "h"(_mov_b64_unpack_u16x4_21));
                    a_4[1] = _bf16x2_from_e4m3x2_33;
                    uint32_t _bf16x2_from_e4m3x2_34;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_34) : "h"(_mov_b64_unpack_u16x4_22));
                    a_4[2] = _bf16x2_from_e4m3x2_34;
                    uint32_t _bf16x2_from_e4m3x2_35;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_35) : "h"(_mov_b64_unpack_u16x4_23));
                    a_4[3] = _bf16x2_from_e4m3x2_35;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_4[0]), "r"(a_4[1]), "r"(a_4[2]), "r"(a_4[3]), "r"(b_even[0]), "r"(b_even[1]));
                    unsigned long long _ring_words_reg_8[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_8[_lr] = _smem_ptr[(slot_words + (warp * 8 + 4) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_9[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_9[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 4) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_3 = lane % 4;
                        int base_1_3 = lane / 4 % 4 * 3072 + (k0 + 64 + lane_pair_0_3 * 2) / 2;
                        unsigned int _norm_words_reg_20[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_20[_lr] = _smem_ptr[(base_1_3) + _lr];
                        }
                        unsigned int _norm_words_reg_21[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_21[_lr] = _smem_ptr[(base_1_3 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_20[0];
                        b_even[1] = _norm_words_reg_21[0];
                    }
                    unsigned int a_5[4];
                    uint16_t _mov_b64_unpack_u16x4_24;
                    uint16_t _mov_b64_unpack_u16x4_25;
                    uint16_t _mov_b64_unpack_u16x4_26;
                    uint16_t _mov_b64_unpack_u16x4_27;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_24), "=h"(_mov_b64_unpack_u16x4_25), "=h"(_mov_b64_unpack_u16x4_26), "=h"(_mov_b64_unpack_u16x4_27) : "l"(_ring_words_reg_6[0]));
                    uint32_t _bf16x2_from_e4m3x2_36;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_36) : "h"(_mov_b64_unpack_u16x4_24));
                    a_5[0] = _bf16x2_from_e4m3x2_36;
                    uint32_t _bf16x2_from_e4m3x2_37;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_37) : "h"(_mov_b64_unpack_u16x4_25));
                    a_5[1] = _bf16x2_from_e4m3x2_37;
                    uint32_t _bf16x2_from_e4m3x2_38;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_38) : "h"(_mov_b64_unpack_u16x4_26));
                    a_5[2] = _bf16x2_from_e4m3x2_38;
                    uint32_t _bf16x2_from_e4m3x2_39;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_39) : "h"(_mov_b64_unpack_u16x4_27));
                    a_5[3] = _bf16x2_from_e4m3x2_39;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_5[0]), "r"(a_5[1]), "r"(a_5[2]), "r"(a_5[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned int a_6[4];
                    uint16_t _mov_b64_unpack_u16x4_28;
                    uint16_t _mov_b64_unpack_u16x4_29;
                    uint16_t _mov_b64_unpack_u16x4_30;
                    uint16_t _mov_b64_unpack_u16x4_31;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_28), "=h"(_mov_b64_unpack_u16x4_29), "=h"(_mov_b64_unpack_u16x4_30), "=h"(_mov_b64_unpack_u16x4_31) : "l"(_ring_words_reg_7[0]));
                    uint32_t _bf16x2_from_e4m3x2_40;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_40) : "h"(_mov_b64_unpack_u16x4_28));
                    a_6[0] = _bf16x2_from_e4m3x2_40;
                    uint32_t _bf16x2_from_e4m3x2_41;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_41) : "h"(_mov_b64_unpack_u16x4_29));
                    a_6[1] = _bf16x2_from_e4m3x2_41;
                    uint32_t _bf16x2_from_e4m3x2_42;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_42) : "h"(_mov_b64_unpack_u16x4_30));
                    a_6[2] = _bf16x2_from_e4m3x2_42;
                    uint32_t _bf16x2_from_e4m3x2_43;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_43) : "h"(_mov_b64_unpack_u16x4_31));
                    a_6[3] = _bf16x2_from_e4m3x2_43;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_6[0]), "r"(a_6[1]), "r"(a_6[2]), "r"(a_6[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned long long _ring_words_reg_10[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_10[_lr] = _smem_ptr[(slot_words + (warp * 8 + 5) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_11[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_11[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 5) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_4 = lane % 4;
                        int base_1_4 = lane / 4 % 4 * 3072 + (k0 + 80 + lane_pair_0_4 * 2) / 2;
                        unsigned int _norm_words_reg_22[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_22[_lr] = _smem_ptr[(base_1_4) + _lr];
                        }
                        unsigned int _norm_words_reg_23[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_23[_lr] = _smem_ptr[(base_1_4 + 4) + _lr];
                        }
                        b_odd[0] = _norm_words_reg_22[0];
                        b_odd[1] = _norm_words_reg_23[0];
                    }
                    unsigned int a_7[4];
                    uint16_t _mov_b64_unpack_u16x4_32;
                    uint16_t _mov_b64_unpack_u16x4_33;
                    uint16_t _mov_b64_unpack_u16x4_34;
                    uint16_t _mov_b64_unpack_u16x4_35;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_32), "=h"(_mov_b64_unpack_u16x4_33), "=h"(_mov_b64_unpack_u16x4_34), "=h"(_mov_b64_unpack_u16x4_35) : "l"(_ring_words_reg_8[0]));
                    uint32_t _bf16x2_from_e4m3x2_44;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_44) : "h"(_mov_b64_unpack_u16x4_32));
                    a_7[0] = _bf16x2_from_e4m3x2_44;
                    uint32_t _bf16x2_from_e4m3x2_45;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_45) : "h"(_mov_b64_unpack_u16x4_33));
                    a_7[1] = _bf16x2_from_e4m3x2_45;
                    uint32_t _bf16x2_from_e4m3x2_46;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_46) : "h"(_mov_b64_unpack_u16x4_34));
                    a_7[2] = _bf16x2_from_e4m3x2_46;
                    uint32_t _bf16x2_from_e4m3x2_47;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_47) : "h"(_mov_b64_unpack_u16x4_35));
                    a_7[3] = _bf16x2_from_e4m3x2_47;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_7[0]), "r"(a_7[1]), "r"(a_7[2]), "r"(a_7[3]), "r"(b_even[0]), "r"(b_even[1]));
                    unsigned int a_8[4];
                    uint16_t _mov_b64_unpack_u16x4_36;
                    uint16_t _mov_b64_unpack_u16x4_37;
                    uint16_t _mov_b64_unpack_u16x4_38;
                    uint16_t _mov_b64_unpack_u16x4_39;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_36), "=h"(_mov_b64_unpack_u16x4_37), "=h"(_mov_b64_unpack_u16x4_38), "=h"(_mov_b64_unpack_u16x4_39) : "l"(_ring_words_reg_9[0]));
                    uint32_t _bf16x2_from_e4m3x2_48;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_48) : "h"(_mov_b64_unpack_u16x4_36));
                    a_8[0] = _bf16x2_from_e4m3x2_48;
                    uint32_t _bf16x2_from_e4m3x2_49;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_49) : "h"(_mov_b64_unpack_u16x4_37));
                    a_8[1] = _bf16x2_from_e4m3x2_49;
                    uint32_t _bf16x2_from_e4m3x2_50;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_50) : "h"(_mov_b64_unpack_u16x4_38));
                    a_8[2] = _bf16x2_from_e4m3x2_50;
                    uint32_t _bf16x2_from_e4m3x2_51;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_51) : "h"(_mov_b64_unpack_u16x4_39));
                    a_8[3] = _bf16x2_from_e4m3x2_51;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_8[0]), "r"(a_8[1]), "r"(a_8[2]), "r"(a_8[3]), "r"(b_even[0]), "r"(b_even[1]));
                    unsigned long long _ring_words_reg_12[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_12[_lr] = _smem_ptr[(slot_words + (warp * 8 + 6) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_13[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_13[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 6) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_5 = lane % 4;
                        int base_1_5 = lane / 4 % 4 * 3072 + (k0 + 96 + lane_pair_0_5 * 2) / 2;
                        unsigned int _norm_words_reg_24[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_24[_lr] = _smem_ptr[(base_1_5) + _lr];
                        }
                        unsigned int _norm_words_reg_25[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_25[_lr] = _smem_ptr[(base_1_5 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_24[0];
                        b_even[1] = _norm_words_reg_25[0];
                    }
                    unsigned int a_9[4];
                    uint16_t _mov_b64_unpack_u16x4_40;
                    uint16_t _mov_b64_unpack_u16x4_41;
                    uint16_t _mov_b64_unpack_u16x4_42;
                    uint16_t _mov_b64_unpack_u16x4_43;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_40), "=h"(_mov_b64_unpack_u16x4_41), "=h"(_mov_b64_unpack_u16x4_42), "=h"(_mov_b64_unpack_u16x4_43) : "l"(_ring_words_reg_10[0]));
                    uint32_t _bf16x2_from_e4m3x2_52;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_52) : "h"(_mov_b64_unpack_u16x4_40));
                    a_9[0] = _bf16x2_from_e4m3x2_52;
                    uint32_t _bf16x2_from_e4m3x2_53;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_53) : "h"(_mov_b64_unpack_u16x4_41));
                    a_9[1] = _bf16x2_from_e4m3x2_53;
                    uint32_t _bf16x2_from_e4m3x2_54;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_54) : "h"(_mov_b64_unpack_u16x4_42));
                    a_9[2] = _bf16x2_from_e4m3x2_54;
                    uint32_t _bf16x2_from_e4m3x2_55;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_55) : "h"(_mov_b64_unpack_u16x4_43));
                    a_9[3] = _bf16x2_from_e4m3x2_55;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_9[0]), "r"(a_9[1]), "r"(a_9[2]), "r"(a_9[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned int a_10[4];
                    uint16_t _mov_b64_unpack_u16x4_44;
                    uint16_t _mov_b64_unpack_u16x4_45;
                    uint16_t _mov_b64_unpack_u16x4_46;
                    uint16_t _mov_b64_unpack_u16x4_47;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_44), "=h"(_mov_b64_unpack_u16x4_45), "=h"(_mov_b64_unpack_u16x4_46), "=h"(_mov_b64_unpack_u16x4_47) : "l"(_ring_words_reg_11[0]));
                    uint32_t _bf16x2_from_e4m3x2_56;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_56) : "h"(_mov_b64_unpack_u16x4_44));
                    a_10[0] = _bf16x2_from_e4m3x2_56;
                    uint32_t _bf16x2_from_e4m3x2_57;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_57) : "h"(_mov_b64_unpack_u16x4_45));
                    a_10[1] = _bf16x2_from_e4m3x2_57;
                    uint32_t _bf16x2_from_e4m3x2_58;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_58) : "h"(_mov_b64_unpack_u16x4_46));
                    a_10[2] = _bf16x2_from_e4m3x2_58;
                    uint32_t _bf16x2_from_e4m3x2_59;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_59) : "h"(_mov_b64_unpack_u16x4_47));
                    a_10[3] = _bf16x2_from_e4m3x2_59;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_10[0]), "r"(a_10[1]), "r"(a_10[2]), "r"(a_10[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned long long _ring_words_reg_14[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_14[_lr] = _smem_ptr[(slot_words + (warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_15[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_15[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_6 = lane % 4;
                        int base_1_6 = lane / 4 % 4 * 3072 + (k0 + 112 + lane_pair_0_6 * 2) / 2;
                        unsigned int _norm_words_reg_26[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_26[_lr] = _smem_ptr[(base_1_6) + _lr];
                        }
                        unsigned int _norm_words_reg_27[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_27[_lr] = _smem_ptr[(base_1_6 + 4) + _lr];
                        }
                        b_odd[0] = _norm_words_reg_26[0];
                        b_odd[1] = _norm_words_reg_27[0];
                    }
                    unsigned int a_11[4];
                    uint16_t _mov_b64_unpack_u16x4_48;
                    uint16_t _mov_b64_unpack_u16x4_49;
                    uint16_t _mov_b64_unpack_u16x4_50;
                    uint16_t _mov_b64_unpack_u16x4_51;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_48), "=h"(_mov_b64_unpack_u16x4_49), "=h"(_mov_b64_unpack_u16x4_50), "=h"(_mov_b64_unpack_u16x4_51) : "l"(_ring_words_reg_12[0]));
                    uint32_t _bf16x2_from_e4m3x2_60;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_60) : "h"(_mov_b64_unpack_u16x4_48));
                    a_11[0] = _bf16x2_from_e4m3x2_60;
                    uint32_t _bf16x2_from_e4m3x2_61;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_61) : "h"(_mov_b64_unpack_u16x4_49));
                    a_11[1] = _bf16x2_from_e4m3x2_61;
                    uint32_t _bf16x2_from_e4m3x2_62;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_62) : "h"(_mov_b64_unpack_u16x4_50));
                    a_11[2] = _bf16x2_from_e4m3x2_62;
                    uint32_t _bf16x2_from_e4m3x2_63;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_63) : "h"(_mov_b64_unpack_u16x4_51));
                    a_11[3] = _bf16x2_from_e4m3x2_63;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_11[0]), "r"(a_11[1]), "r"(a_11[2]), "r"(a_11[3]), "r"(b_even[0]), "r"(b_even[1]));
                    unsigned int a_12[4];
                    uint16_t _mov_b64_unpack_u16x4_52;
                    uint16_t _mov_b64_unpack_u16x4_53;
                    uint16_t _mov_b64_unpack_u16x4_54;
                    uint16_t _mov_b64_unpack_u16x4_55;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_52), "=h"(_mov_b64_unpack_u16x4_53), "=h"(_mov_b64_unpack_u16x4_54), "=h"(_mov_b64_unpack_u16x4_55) : "l"(_ring_words_reg_13[0]));
                    uint32_t _bf16x2_from_e4m3x2_64;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_64) : "h"(_mov_b64_unpack_u16x4_52));
                    a_12[0] = _bf16x2_from_e4m3x2_64;
                    uint32_t _bf16x2_from_e4m3x2_65;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_65) : "h"(_mov_b64_unpack_u16x4_53));
                    a_12[1] = _bf16x2_from_e4m3x2_65;
                    uint32_t _bf16x2_from_e4m3x2_66;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_66) : "h"(_mov_b64_unpack_u16x4_54));
                    a_12[2] = _bf16x2_from_e4m3x2_66;
                    uint32_t _bf16x2_from_e4m3x2_67;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_67) : "h"(_mov_b64_unpack_u16x4_55));
                    a_12[3] = _bf16x2_from_e4m3x2_67;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_12[0]), "r"(a_12[1]), "r"(a_12[2]), "r"(a_12[3]), "r"(b_even[0]), "r"(b_even[1]));
                    unsigned long long _ring_words_reg_16[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_16[_lr] = _smem_ptr[(slot_words + (warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_17[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_17[_lr] = _smem_ptr[(slot_words + (64 + warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_7 = lane % 4;
                        int base_1_7 = lane / 4 % 4 * 3072 + (k0 + 112 + lane_pair_0_7 * 2) / 2;
                        unsigned int _norm_words_reg_28[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_28[_lr] = _smem_ptr[(base_1_7) + _lr];
                        }
                        unsigned int _norm_words_reg_29[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_29[_lr] = _smem_ptr[(base_1_7 + 4) + _lr];
                        }
                        b_even[0] = _norm_words_reg_28[0];
                        b_even[1] = _norm_words_reg_29[0];
                    }
                    unsigned int a_13[4];
                    uint16_t _mov_b64_unpack_u16x4_56;
                    uint16_t _mov_b64_unpack_u16x4_57;
                    uint16_t _mov_b64_unpack_u16x4_58;
                    uint16_t _mov_b64_unpack_u16x4_59;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_56), "=h"(_mov_b64_unpack_u16x4_57), "=h"(_mov_b64_unpack_u16x4_58), "=h"(_mov_b64_unpack_u16x4_59) : "l"(_ring_words_reg_14[0]));
                    uint32_t _bf16x2_from_e4m3x2_68;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_68) : "h"(_mov_b64_unpack_u16x4_56));
                    a_13[0] = _bf16x2_from_e4m3x2_68;
                    uint32_t _bf16x2_from_e4m3x2_69;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_69) : "h"(_mov_b64_unpack_u16x4_57));
                    a_13[1] = _bf16x2_from_e4m3x2_69;
                    uint32_t _bf16x2_from_e4m3x2_70;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_70) : "h"(_mov_b64_unpack_u16x4_58));
                    a_13[2] = _bf16x2_from_e4m3x2_70;
                    uint32_t _bf16x2_from_e4m3x2_71;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_71) : "h"(_mov_b64_unpack_u16x4_59));
                    a_13[3] = _bf16x2_from_e4m3x2_71;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[0]), "+f"(page_acc[1]), "+f"(page_acc[2]), "+f"(page_acc[3])
                        : "r"(a_13[0]), "r"(a_13[1]), "r"(a_13[2]), "r"(a_13[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    unsigned int a_14[4];
                    uint16_t _mov_b64_unpack_u16x4_60;
                    uint16_t _mov_b64_unpack_u16x4_61;
                    uint16_t _mov_b64_unpack_u16x4_62;
                    uint16_t _mov_b64_unpack_u16x4_63;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_60), "=h"(_mov_b64_unpack_u16x4_61), "=h"(_mov_b64_unpack_u16x4_62), "=h"(_mov_b64_unpack_u16x4_63) : "l"(_ring_words_reg_15[0]));
                    uint32_t _bf16x2_from_e4m3x2_72;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_72) : "h"(_mov_b64_unpack_u16x4_60));
                    a_14[0] = _bf16x2_from_e4m3x2_72;
                    uint32_t _bf16x2_from_e4m3x2_73;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_73) : "h"(_mov_b64_unpack_u16x4_61));
                    a_14[1] = _bf16x2_from_e4m3x2_73;
                    uint32_t _bf16x2_from_e4m3x2_74;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_74) : "h"(_mov_b64_unpack_u16x4_62));
                    a_14[2] = _bf16x2_from_e4m3x2_74;
                    uint32_t _bf16x2_from_e4m3x2_75;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_75) : "h"(_mov_b64_unpack_u16x4_63));
                    a_14[3] = _bf16x2_from_e4m3x2_75;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc[4]), "+f"(page_acc[(4) + 1]), "+f"(page_acc[(4) + 2]), "+f"(page_acc[(4) + 3])
                        : "r"(a_14[0]), "r"(a_14[1]), "r"(a_14[2]), "r"(a_14[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                    int scale_base = slot * 8224 + 8192;
                    #pragma unroll
                    for (int m_1 = 0; m_1 < 2; m_1++) {
                        float scale = ring_f32[scale_base + m_1 * 8 + warp];
                        #pragma unroll
                        for (int item_13 = 0; item_13 < 4; item_13++) {
                            float _fma_12 = __fmaf_rn(page_acc[m_1 * 4 + item_13], scale, accum[m_1 * 4 + item_13]);
                            accum[m_1 * 4 + item_13] = _fma_12;
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot) * 8);
                }
                int group = lane / 4;
                if (lane % 4 < 2) {
                    int base_2 = warp * 129 + group;
                    #pragma unroll
                    for (int m_2 = 0; m_2 < 2; m_2++) {
                        scratch[base_2 + lane % 4 * 2 % 4 * 32 + m_2 * 16] = accum[m_2 * 4];
                        scratch[base_2 + (lane % 4 * 2 % 4 + 1) * 32 + m_2 * 16] = accum[m_2 * 4 + 1];
                        scratch[base_2 + lane % 4 * 2 % 4 * 32 + m_2 * 16 + 8] = accum[m_2 * 4 + 2];
                        scratch[base_2 + (lane % 4 * 2 % 4 + 1) * 32 + m_2 * 16 + 8] = accum[m_2 * 4 + 3];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 64) {
                    int token = tid / 16;
                    int row = tid % 16;
                    float gate = scratch[token * 32 + row];
                    float up = scratch[token * 32 + 16 + row];
                    #pragma unroll
                    for (int warp_5 = 1; warp_5 < 8; warp_5++) {
                        gate = gate + scratch[warp_5 * 129 + token * 32 + row];
                        up = up + scratch[warp_5 * 129 + token * 32 + 16 + row];
                    }
                    __nv_bfloat16 _cvt_bf16_24 = __float2bfloat16(gate);
                    gate = (float)_cvt_bf16_24;
                    __nv_bfloat16 _cvt_bf16_25 = __float2bfloat16(up);
                    up = (float)_cvt_bf16_25;
                    float _exp2_0 = approx_exp2((-gate) * 1.4426950408889634f);
                    float _rcp_0 = __frcp_rn(1.0f + _exp2_0);
                    float silu = gate * _rcp_0;
                    Activation[(bid / 16 * 4 + token) * 256 + bid % 16 * 16 + row] = silu * up;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("fence.release.gpu;" ::: "memory");
                        unsigned int _atomic_old_1 = atomicAdd(Flags + bid, 1);
                    }
                }
                first_down = 6;
            }
            float total[12];
            #pragma unroll
            for (int m_3 = 0; m_3 < 3; m_3++) {
                #pragma unroll
                for (int item_14 = 0; item_14 < 4; item_14++) {
                    total[m_3 * 4 + item_14] = 0.0f;
                }
            }
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int _act_words_reg_0[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _act_words_reg_0[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
            }
            float _act_words_reg_0_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_act_words_reg_0_f32[_pair * 2])[0]), "=f"((&_act_words_reg_0_f32[_pair * 2])[1])
                    : "r"(_act_words_reg_0[_pair]));
            }
            unsigned int w8a_packed[4];
            #pragma unroll
            for (int pair_12 = 0; pair_12 < 4; pair_12++) {
                uint16_t _e4m3x2_f32_12;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_12) : "f"(_act_words_reg_0_f32[2 * pair_12 + 1] * inv_act), "f"(_act_words_reg_0_f32[2 * pair_12] * inv_act));
                uint32_t _bf16x2_from_e4m3x2_76;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_76) : "h"(_e4m3x2_f32_12));
                w8a_packed[pair_12] = _bf16x2_from_e4m3x2_76;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)(tid * 8 * 2)), "r"(w8a_packed[0]), "r"(w8a_packed[1]), "r"(w8a_packed[2]), "r"(w8a_packed[3]) : "memory");
            unsigned int _act_words_reg_1[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _act_words_reg_1[_lr] = _smem_ptr[((2048 + tid * 8) / 2) + _lr];
            }
            float _act_words_reg_1_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_act_words_reg_1_f32[_pair * 2])[0]), "=f"((&_act_words_reg_1_f32[_pair * 2])[1])
                    : "r"(_act_words_reg_1[_pair]));
            }
            unsigned int w8a_packed_0[4];
            #pragma unroll
            for (int pair_13 = 0; pair_13 < 4; pair_13++) {
                uint16_t _e4m3x2_f32_13;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_13) : "f"(_act_words_reg_1_f32[2 * pair_13 + 1] * inv_act), "f"(_act_words_reg_1_f32[2 * pair_13] * inv_act));
                uint32_t _bf16x2_from_e4m3x2_77;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_77) : "h"(_e4m3x2_f32_13));
                w8a_packed_0[pair_13] = _bf16x2_from_e4m3x2_77;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(w8a_packed_0[0]), "r"(w8a_packed_0[1]), "r"(w8a_packed_0[2]), "r"(w8a_packed_0[3]) : "memory");
            unsigned int _act_words_reg_2[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _act_words_reg_2[_lr] = _smem_ptr[((4096 + tid * 8) / 2) + _lr];
            }
            float _act_words_reg_2_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_act_words_reg_2_f32[_pair * 2])[0]), "=f"((&_act_words_reg_2_f32[_pair * 2])[1])
                    : "r"(_act_words_reg_2[_pair]));
            }
            unsigned int w8a_packed_1[4];
            #pragma unroll
            for (int pair_14 = 0; pair_14 < 4; pair_14++) {
                uint16_t _e4m3x2_f32_14;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_14) : "f"(_act_words_reg_2_f32[2 * pair_14 + 1] * inv_act), "f"(_act_words_reg_2_f32[2 * pair_14] * inv_act));
                uint32_t _bf16x2_from_e4m3x2_78;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_78) : "h"(_e4m3x2_f32_14));
                w8a_packed_1[pair_14] = _bf16x2_from_e4m3x2_78;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(w8a_packed_1[0]), "r"(w8a_packed_1[1]), "r"(w8a_packed_1[2]), "r"(w8a_packed_1[3]) : "memory");
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            int sequence_1 = first_down;
            int slot_1 = sequence_1 % 4;
            mbarrier_wait(ring_full_addr + (slot_1) * 8, sequence_1 / 4 % 2);
            float part[12];
            unsigned int pair_15[4];
            unsigned int b[2];
            #pragma unroll
            for (int kf = 0; kf < 2; kf++) {
                int k_tile = warp * 2 + kf;
                int lane_pair_1 = lane % 4;
                int base_3 = lane / 4 % 4 * 128 + (k_tile * 16 + lane_pair_1 * 2) / 2;
                unsigned int _act_words_reg_3[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_3[_lr] = _smem_ptr[(base_3) + _lr];
                }
                unsigned int _act_words_reg_4[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_4[_lr] = _smem_ptr[(base_3 + 4) + _lr];
                }
                b[0] = _act_words_reg_3[0];
                b[1] = _act_words_reg_4[0];
                unsigned long long _ring_words_reg_18[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_18[_lr] = _smem_ptr[(slot_1 * 32896 / 8 + k_tile * 32 + lane) + _lr];
                }
                unsigned int a_15[4];
                uint16_t _mov_b64_unpack_u16x4_64;
                uint16_t _mov_b64_unpack_u16x4_65;
                uint16_t _mov_b64_unpack_u16x4_66;
                uint16_t _mov_b64_unpack_u16x4_67;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_64), "=h"(_mov_b64_unpack_u16x4_65), "=h"(_mov_b64_unpack_u16x4_66), "=h"(_mov_b64_unpack_u16x4_67) : "l"(_ring_words_reg_18[0]));
                uint32_t _bf16x2_from_e4m3x2_79;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_79) : "h"(_mov_b64_unpack_u16x4_64));
                a_15[0] = _bf16x2_from_e4m3x2_79;
                uint32_t _bf16x2_from_e4m3x2_80;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_80) : "h"(_mov_b64_unpack_u16x4_65));
                a_15[1] = _bf16x2_from_e4m3x2_80;
                uint32_t _bf16x2_from_e4m3x2_81;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_81) : "h"(_mov_b64_unpack_u16x4_66));
                a_15[2] = _bf16x2_from_e4m3x2_81;
                uint32_t _bf16x2_from_e4m3x2_82;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_82) : "h"(_mov_b64_unpack_u16x4_67));
                a_15[3] = _bf16x2_from_e4m3x2_82;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[0]), "=f"(part[1]), "=f"(part[2]), "=f"(part[3])
                    : "r"(a_15[0]), "r"(a_15[1]), "r"(a_15[2]), "r"(a_15[3]), "r"(b[0]), "r"(b[1]), "f"(((kf == 0) ? 0.0f : part[0])), "f"(((kf == 0) ? 0.0f : part[1])), "f"(((kf == 0) ? 0.0f : part[2])), "f"(((kf == 0) ? 0.0f : part[3])));
                unsigned long long _ring_words_reg_19[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_19[_lr] = _smem_ptr[(slot_1 * 32896 / 8 + (16 + k_tile) * 32 + lane) + _lr];
                }
                unsigned int a_0_1[4];
                uint16_t _mov_b64_unpack_u16x4_68;
                uint16_t _mov_b64_unpack_u16x4_69;
                uint16_t _mov_b64_unpack_u16x4_70;
                uint16_t _mov_b64_unpack_u16x4_71;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_68), "=h"(_mov_b64_unpack_u16x4_69), "=h"(_mov_b64_unpack_u16x4_70), "=h"(_mov_b64_unpack_u16x4_71) : "l"(_ring_words_reg_19[0]));
                uint32_t _bf16x2_from_e4m3x2_83;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_83) : "h"(_mov_b64_unpack_u16x4_68));
                a_0_1[0] = _bf16x2_from_e4m3x2_83;
                uint32_t _bf16x2_from_e4m3x2_84;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_84) : "h"(_mov_b64_unpack_u16x4_69));
                a_0_1[1] = _bf16x2_from_e4m3x2_84;
                uint32_t _bf16x2_from_e4m3x2_85;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_85) : "h"(_mov_b64_unpack_u16x4_70));
                a_0_1[2] = _bf16x2_from_e4m3x2_85;
                uint32_t _bf16x2_from_e4m3x2_86;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_86) : "h"(_mov_b64_unpack_u16x4_71));
                a_0_1[3] = _bf16x2_from_e4m3x2_86;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[4]), "=f"(part[(4) + 1]), "=f"(part[(4) + 2]), "=f"(part[(4) + 3])
                    : "r"(a_0_1[0]), "r"(a_0_1[1]), "r"(a_0_1[2]), "r"(a_0_1[3]), "r"(b[0]), "r"(b[1]), "f"(((kf == 0) ? 0.0f : part[4])), "f"(((kf == 0) ? 0.0f : part[(4) + 1])), "f"(((kf == 0) ? 0.0f : part[(4) + 2])), "f"(((kf == 0) ? 0.0f : part[(4) + 3])));
                unsigned long long _ring_words_reg_20[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_20[_lr] = _smem_ptr[(slot_1 * 32896 / 8 + (32 + k_tile) * 32 + lane) + _lr];
                }
                unsigned int a_1_1[4];
                uint16_t _mov_b64_unpack_u16x4_72;
                uint16_t _mov_b64_unpack_u16x4_73;
                uint16_t _mov_b64_unpack_u16x4_74;
                uint16_t _mov_b64_unpack_u16x4_75;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_72), "=h"(_mov_b64_unpack_u16x4_73), "=h"(_mov_b64_unpack_u16x4_74), "=h"(_mov_b64_unpack_u16x4_75) : "l"(_ring_words_reg_20[0]));
                uint32_t _bf16x2_from_e4m3x2_87;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_87) : "h"(_mov_b64_unpack_u16x4_72));
                a_1_1[0] = _bf16x2_from_e4m3x2_87;
                uint32_t _bf16x2_from_e4m3x2_88;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_88) : "h"(_mov_b64_unpack_u16x4_73));
                a_1_1[1] = _bf16x2_from_e4m3x2_88;
                uint32_t _bf16x2_from_e4m3x2_89;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_89) : "h"(_mov_b64_unpack_u16x4_74));
                a_1_1[2] = _bf16x2_from_e4m3x2_89;
                uint32_t _bf16x2_from_e4m3x2_90;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_90) : "h"(_mov_b64_unpack_u16x4_75));
                a_1_1[3] = _bf16x2_from_e4m3x2_90;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[8]), "=f"(part[(8) + 1]), "=f"(part[(8) + 2]), "=f"(part[(8) + 3])
                    : "r"(a_1_1[0]), "r"(a_1_1[1]), "r"(a_1_1[2]), "r"(a_1_1[3]), "r"(b[0]), "r"(b[1]), "f"(((kf == 0) ? 0.0f : part[8])), "f"(((kf == 0) ? 0.0f : part[(8) + 1])), "f"(((kf == 0) ? 0.0f : part[(8) + 2])), "f"(((kf == 0) ? 0.0f : part[(8) + 3])));
            }
            #pragma unroll
            for (int m_4 = 0; m_4 < 3; m_4++) {
                float scale_1 = ring_f32[(slot_1 * 32896 + 12288) / 4 + m_4 * 2 + warp / 4];
                float first = scale_1;
                float second = scale_1;
                float _fma_13 = __fmaf_rn(part[m_4 * 4], first, total[m_4 * 4]);
                total[m_4 * 4] = _fma_13;
                float _fma_14 = __fmaf_rn(part[m_4 * 4 + 1], second, total[m_4 * 4 + 1]);
                total[m_4 * 4 + 1] = _fma_14;
                float _fma_15 = __fmaf_rn(part[m_4 * 4 + 2], first, total[m_4 * 4 + 2]);
                total[m_4 * 4 + 2] = _fma_15;
                float _fma_16 = __fmaf_rn(part[m_4 * 4 + 3], second, total[m_4 * 4 + 3]);
                total[m_4 * 4 + 3] = _fma_16;
            }
            float part_2[12];
            unsigned int pair_3_1[4];
            unsigned int b_4[2];
            #pragma unroll
            for (int kf_1 = 0; kf_1 < 2; kf_1++) {
                int k_tile_1 = warp * 2 + kf_1;
                int lane_pair_2 = lane % 4;
                int base_4 = 512 + lane / 4 % 4 * 128 + (k_tile_1 * 16 + lane_pair_2 * 2) / 2;
                unsigned int _act_words_reg_5[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_5[_lr] = _smem_ptr[(base_4) + _lr];
                }
                unsigned int _act_words_reg_6[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_6[_lr] = _smem_ptr[(base_4 + 4) + _lr];
                }
                b_4[0] = _act_words_reg_5[0];
                b_4[1] = _act_words_reg_6[0];
                unsigned long long _ring_words_reg_21[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_21[_lr] = _smem_ptr[((slot_1 * 32896 + 12352) / 8 + k_tile_1 * 32 + lane) + _lr];
                }
                unsigned int a_16[4];
                uint16_t _mov_b64_unpack_u16x4_76;
                uint16_t _mov_b64_unpack_u16x4_77;
                uint16_t _mov_b64_unpack_u16x4_78;
                uint16_t _mov_b64_unpack_u16x4_79;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_76), "=h"(_mov_b64_unpack_u16x4_77), "=h"(_mov_b64_unpack_u16x4_78), "=h"(_mov_b64_unpack_u16x4_79) : "l"(_ring_words_reg_21[0]));
                uint32_t _bf16x2_from_e4m3x2_91;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_91) : "h"(_mov_b64_unpack_u16x4_76));
                a_16[0] = _bf16x2_from_e4m3x2_91;
                uint32_t _bf16x2_from_e4m3x2_92;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_92) : "h"(_mov_b64_unpack_u16x4_77));
                a_16[1] = _bf16x2_from_e4m3x2_92;
                uint32_t _bf16x2_from_e4m3x2_93;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_93) : "h"(_mov_b64_unpack_u16x4_78));
                a_16[2] = _bf16x2_from_e4m3x2_93;
                uint32_t _bf16x2_from_e4m3x2_94;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_94) : "h"(_mov_b64_unpack_u16x4_79));
                a_16[3] = _bf16x2_from_e4m3x2_94;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_2[0]), "=f"(part_2[1]), "=f"(part_2[2]), "=f"(part_2[3])
                    : "r"(a_16[0]), "r"(a_16[1]), "r"(a_16[2]), "r"(a_16[3]), "r"(b_4[0]), "r"(b_4[1]), "f"(((kf_1 == 0) ? 0.0f : part_2[0])), "f"(((kf_1 == 0) ? 0.0f : part_2[1])), "f"(((kf_1 == 0) ? 0.0f : part_2[2])), "f"(((kf_1 == 0) ? 0.0f : part_2[3])));
                unsigned long long _ring_words_reg_22[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_22[_lr] = _smem_ptr[((slot_1 * 32896 + 12352) / 8 + (16 + k_tile_1) * 32 + lane) + _lr];
                }
                unsigned int a_0_2[4];
                uint16_t _mov_b64_unpack_u16x4_80;
                uint16_t _mov_b64_unpack_u16x4_81;
                uint16_t _mov_b64_unpack_u16x4_82;
                uint16_t _mov_b64_unpack_u16x4_83;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_80), "=h"(_mov_b64_unpack_u16x4_81), "=h"(_mov_b64_unpack_u16x4_82), "=h"(_mov_b64_unpack_u16x4_83) : "l"(_ring_words_reg_22[0]));
                uint32_t _bf16x2_from_e4m3x2_95;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_95) : "h"(_mov_b64_unpack_u16x4_80));
                a_0_2[0] = _bf16x2_from_e4m3x2_95;
                uint32_t _bf16x2_from_e4m3x2_96;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_96) : "h"(_mov_b64_unpack_u16x4_81));
                a_0_2[1] = _bf16x2_from_e4m3x2_96;
                uint32_t _bf16x2_from_e4m3x2_97;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_97) : "h"(_mov_b64_unpack_u16x4_82));
                a_0_2[2] = _bf16x2_from_e4m3x2_97;
                uint32_t _bf16x2_from_e4m3x2_98;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_98) : "h"(_mov_b64_unpack_u16x4_83));
                a_0_2[3] = _bf16x2_from_e4m3x2_98;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_2[4]), "=f"(part_2[(4) + 1]), "=f"(part_2[(4) + 2]), "=f"(part_2[(4) + 3])
                    : "r"(a_0_2[0]), "r"(a_0_2[1]), "r"(a_0_2[2]), "r"(a_0_2[3]), "r"(b_4[0]), "r"(b_4[1]), "f"(((kf_1 == 0) ? 0.0f : part_2[4])), "f"(((kf_1 == 0) ? 0.0f : part_2[(4) + 1])), "f"(((kf_1 == 0) ? 0.0f : part_2[(4) + 2])), "f"(((kf_1 == 0) ? 0.0f : part_2[(4) + 3])));
                unsigned long long _ring_words_reg_23[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_23[_lr] = _smem_ptr[((slot_1 * 32896 + 12352) / 8 + (32 + k_tile_1) * 32 + lane) + _lr];
                }
                unsigned int a_1_2[4];
                uint16_t _mov_b64_unpack_u16x4_84;
                uint16_t _mov_b64_unpack_u16x4_85;
                uint16_t _mov_b64_unpack_u16x4_86;
                uint16_t _mov_b64_unpack_u16x4_87;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_84), "=h"(_mov_b64_unpack_u16x4_85), "=h"(_mov_b64_unpack_u16x4_86), "=h"(_mov_b64_unpack_u16x4_87) : "l"(_ring_words_reg_23[0]));
                uint32_t _bf16x2_from_e4m3x2_99;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_99) : "h"(_mov_b64_unpack_u16x4_84));
                a_1_2[0] = _bf16x2_from_e4m3x2_99;
                uint32_t _bf16x2_from_e4m3x2_100;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_100) : "h"(_mov_b64_unpack_u16x4_85));
                a_1_2[1] = _bf16x2_from_e4m3x2_100;
                uint32_t _bf16x2_from_e4m3x2_101;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_101) : "h"(_mov_b64_unpack_u16x4_86));
                a_1_2[2] = _bf16x2_from_e4m3x2_101;
                uint32_t _bf16x2_from_e4m3x2_102;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_102) : "h"(_mov_b64_unpack_u16x4_87));
                a_1_2[3] = _bf16x2_from_e4m3x2_102;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_2[8]), "=f"(part_2[(8) + 1]), "=f"(part_2[(8) + 2]), "=f"(part_2[(8) + 3])
                    : "r"(a_1_2[0]), "r"(a_1_2[1]), "r"(a_1_2[2]), "r"(a_1_2[3]), "r"(b_4[0]), "r"(b_4[1]), "f"(((kf_1 == 0) ? 0.0f : part_2[8])), "f"(((kf_1 == 0) ? 0.0f : part_2[(8) + 1])), "f"(((kf_1 == 0) ? 0.0f : part_2[(8) + 2])), "f"(((kf_1 == 0) ? 0.0f : part_2[(8) + 3])));
            }
            #pragma unroll
            for (int m_5 = 0; m_5 < 3; m_5++) {
                float scale_2 = ring_f32[(slot_1 * 32896 + 12352 + 12288) / 4 + m_5 * 2 + warp / 4];
                float first_1 = scale_2;
                float second_1 = scale_2;
                float _fma_17 = __fmaf_rn(part_2[m_5 * 4], first_1, total[m_5 * 4]);
                total[m_5 * 4] = _fma_17;
                float _fma_18 = __fmaf_rn(part_2[m_5 * 4 + 1], second_1, total[m_5 * 4 + 1]);
                total[m_5 * 4 + 1] = _fma_18;
                float _fma_19 = __fmaf_rn(part_2[m_5 * 4 + 2], first_1, total[m_5 * 4 + 2]);
                total[m_5 * 4 + 2] = _fma_19;
                float _fma_20 = __fmaf_rn(part_2[m_5 * 4 + 3], second_1, total[m_5 * 4 + 3]);
                total[m_5 * 4 + 3] = _fma_20;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_1) * 8);
            int sequence_5 = first_down + 1;
            int slot_6 = sequence_5 % 4;
            mbarrier_wait(ring_full_addr + (slot_6) * 8, sequence_5 / 4 % 2);
            float part_7[12];
            unsigned int pair_8_1[4];
            unsigned int b_9[2];
            #pragma unroll
            for (int kf_2 = 0; kf_2 < 2; kf_2++) {
                int k_tile_2 = warp * 2 + kf_2;
                int lane_pair_3 = lane % 4;
                int base_5 = 1024 + lane / 4 % 4 * 128 + (k_tile_2 * 16 + lane_pair_3 * 2) / 2;
                unsigned int _act_words_reg_7[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_7[_lr] = _smem_ptr[(base_5) + _lr];
                }
                unsigned int _act_words_reg_8[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_8[_lr] = _smem_ptr[(base_5 + 4) + _lr];
                }
                b_9[0] = _act_words_reg_7[0];
                b_9[1] = _act_words_reg_8[0];
                unsigned long long _ring_words_reg_24[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_24[_lr] = _smem_ptr[(slot_6 * 32896 / 8 + k_tile_2 * 32 + lane) + _lr];
                }
                unsigned int a_17[4];
                uint16_t _mov_b64_unpack_u16x4_88;
                uint16_t _mov_b64_unpack_u16x4_89;
                uint16_t _mov_b64_unpack_u16x4_90;
                uint16_t _mov_b64_unpack_u16x4_91;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_88), "=h"(_mov_b64_unpack_u16x4_89), "=h"(_mov_b64_unpack_u16x4_90), "=h"(_mov_b64_unpack_u16x4_91) : "l"(_ring_words_reg_24[0]));
                uint32_t _bf16x2_from_e4m3x2_103;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_103) : "h"(_mov_b64_unpack_u16x4_88));
                a_17[0] = _bf16x2_from_e4m3x2_103;
                uint32_t _bf16x2_from_e4m3x2_104;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_104) : "h"(_mov_b64_unpack_u16x4_89));
                a_17[1] = _bf16x2_from_e4m3x2_104;
                uint32_t _bf16x2_from_e4m3x2_105;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_105) : "h"(_mov_b64_unpack_u16x4_90));
                a_17[2] = _bf16x2_from_e4m3x2_105;
                uint32_t _bf16x2_from_e4m3x2_106;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_106) : "h"(_mov_b64_unpack_u16x4_91));
                a_17[3] = _bf16x2_from_e4m3x2_106;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_7[0]), "=f"(part_7[1]), "=f"(part_7[2]), "=f"(part_7[3])
                    : "r"(a_17[0]), "r"(a_17[1]), "r"(a_17[2]), "r"(a_17[3]), "r"(b_9[0]), "r"(b_9[1]), "f"(((kf_2 == 0) ? 0.0f : part_7[0])), "f"(((kf_2 == 0) ? 0.0f : part_7[1])), "f"(((kf_2 == 0) ? 0.0f : part_7[2])), "f"(((kf_2 == 0) ? 0.0f : part_7[3])));
                unsigned long long _ring_words_reg_25[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_25[_lr] = _smem_ptr[(slot_6 * 32896 / 8 + (16 + k_tile_2) * 32 + lane) + _lr];
                }
                unsigned int a_0_3[4];
                uint16_t _mov_b64_unpack_u16x4_92;
                uint16_t _mov_b64_unpack_u16x4_93;
                uint16_t _mov_b64_unpack_u16x4_94;
                uint16_t _mov_b64_unpack_u16x4_95;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_92), "=h"(_mov_b64_unpack_u16x4_93), "=h"(_mov_b64_unpack_u16x4_94), "=h"(_mov_b64_unpack_u16x4_95) : "l"(_ring_words_reg_25[0]));
                uint32_t _bf16x2_from_e4m3x2_107;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_107) : "h"(_mov_b64_unpack_u16x4_92));
                a_0_3[0] = _bf16x2_from_e4m3x2_107;
                uint32_t _bf16x2_from_e4m3x2_108;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_108) : "h"(_mov_b64_unpack_u16x4_93));
                a_0_3[1] = _bf16x2_from_e4m3x2_108;
                uint32_t _bf16x2_from_e4m3x2_109;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_109) : "h"(_mov_b64_unpack_u16x4_94));
                a_0_3[2] = _bf16x2_from_e4m3x2_109;
                uint32_t _bf16x2_from_e4m3x2_110;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_110) : "h"(_mov_b64_unpack_u16x4_95));
                a_0_3[3] = _bf16x2_from_e4m3x2_110;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_7[4]), "=f"(part_7[(4) + 1]), "=f"(part_7[(4) + 2]), "=f"(part_7[(4) + 3])
                    : "r"(a_0_3[0]), "r"(a_0_3[1]), "r"(a_0_3[2]), "r"(a_0_3[3]), "r"(b_9[0]), "r"(b_9[1]), "f"(((kf_2 == 0) ? 0.0f : part_7[4])), "f"(((kf_2 == 0) ? 0.0f : part_7[(4) + 1])), "f"(((kf_2 == 0) ? 0.0f : part_7[(4) + 2])), "f"(((kf_2 == 0) ? 0.0f : part_7[(4) + 3])));
                unsigned long long _ring_words_reg_26[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_26[_lr] = _smem_ptr[(slot_6 * 32896 / 8 + (32 + k_tile_2) * 32 + lane) + _lr];
                }
                unsigned int a_1_3[4];
                uint16_t _mov_b64_unpack_u16x4_96;
                uint16_t _mov_b64_unpack_u16x4_97;
                uint16_t _mov_b64_unpack_u16x4_98;
                uint16_t _mov_b64_unpack_u16x4_99;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_96), "=h"(_mov_b64_unpack_u16x4_97), "=h"(_mov_b64_unpack_u16x4_98), "=h"(_mov_b64_unpack_u16x4_99) : "l"(_ring_words_reg_26[0]));
                uint32_t _bf16x2_from_e4m3x2_111;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_111) : "h"(_mov_b64_unpack_u16x4_96));
                a_1_3[0] = _bf16x2_from_e4m3x2_111;
                uint32_t _bf16x2_from_e4m3x2_112;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_112) : "h"(_mov_b64_unpack_u16x4_97));
                a_1_3[1] = _bf16x2_from_e4m3x2_112;
                uint32_t _bf16x2_from_e4m3x2_113;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_113) : "h"(_mov_b64_unpack_u16x4_98));
                a_1_3[2] = _bf16x2_from_e4m3x2_113;
                uint32_t _bf16x2_from_e4m3x2_114;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_114) : "h"(_mov_b64_unpack_u16x4_99));
                a_1_3[3] = _bf16x2_from_e4m3x2_114;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_7[8]), "=f"(part_7[(8) + 1]), "=f"(part_7[(8) + 2]), "=f"(part_7[(8) + 3])
                    : "r"(a_1_3[0]), "r"(a_1_3[1]), "r"(a_1_3[2]), "r"(a_1_3[3]), "r"(b_9[0]), "r"(b_9[1]), "f"(((kf_2 == 0) ? 0.0f : part_7[8])), "f"(((kf_2 == 0) ? 0.0f : part_7[(8) + 1])), "f"(((kf_2 == 0) ? 0.0f : part_7[(8) + 2])), "f"(((kf_2 == 0) ? 0.0f : part_7[(8) + 3])));
            }
            #pragma unroll
            for (int m_6 = 0; m_6 < 3; m_6++) {
                float scale_3 = ring_f32[(slot_6 * 32896 + 12288) / 4 + m_6 * 2 + warp / 4];
                float first_2 = scale_3;
                float second_2 = scale_3;
                float _fma_21 = __fmaf_rn(part_7[m_6 * 4], first_2, total[m_6 * 4]);
                total[m_6 * 4] = _fma_21;
                float _fma_22 = __fmaf_rn(part_7[m_6 * 4 + 1], second_2, total[m_6 * 4 + 1]);
                total[m_6 * 4 + 1] = _fma_22;
                float _fma_23 = __fmaf_rn(part_7[m_6 * 4 + 2], first_2, total[m_6 * 4 + 2]);
                total[m_6 * 4 + 2] = _fma_23;
                float _fma_24 = __fmaf_rn(part_7[m_6 * 4 + 3], second_2, total[m_6 * 4 + 3]);
                total[m_6 * 4 + 3] = _fma_24;
            }
            float part_10[12];
            unsigned int pair_11_1[4];
            unsigned int b_12[2];
            #pragma unroll
            for (int kf_3 = 0; kf_3 < 2; kf_3++) {
                int k_tile_3 = warp * 2 + kf_3;
                int lane_pair_4 = lane % 4;
                int base_6 = 1536 + lane / 4 % 4 * 128 + (k_tile_3 * 16 + lane_pair_4 * 2) / 2;
                unsigned int _act_words_reg_9[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_9[_lr] = _smem_ptr[(base_6) + _lr];
                }
                unsigned int _act_words_reg_10[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_10[_lr] = _smem_ptr[(base_6 + 4) + _lr];
                }
                b_12[0] = _act_words_reg_9[0];
                b_12[1] = _act_words_reg_10[0];
                unsigned long long _ring_words_reg_27[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_27[_lr] = _smem_ptr[((slot_6 * 32896 + 12352) / 8 + k_tile_3 * 32 + lane) + _lr];
                }
                unsigned int a_18[4];
                uint16_t _mov_b64_unpack_u16x4_100;
                uint16_t _mov_b64_unpack_u16x4_101;
                uint16_t _mov_b64_unpack_u16x4_102;
                uint16_t _mov_b64_unpack_u16x4_103;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_100), "=h"(_mov_b64_unpack_u16x4_101), "=h"(_mov_b64_unpack_u16x4_102), "=h"(_mov_b64_unpack_u16x4_103) : "l"(_ring_words_reg_27[0]));
                uint32_t _bf16x2_from_e4m3x2_115;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_115) : "h"(_mov_b64_unpack_u16x4_100));
                a_18[0] = _bf16x2_from_e4m3x2_115;
                uint32_t _bf16x2_from_e4m3x2_116;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_116) : "h"(_mov_b64_unpack_u16x4_101));
                a_18[1] = _bf16x2_from_e4m3x2_116;
                uint32_t _bf16x2_from_e4m3x2_117;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_117) : "h"(_mov_b64_unpack_u16x4_102));
                a_18[2] = _bf16x2_from_e4m3x2_117;
                uint32_t _bf16x2_from_e4m3x2_118;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_118) : "h"(_mov_b64_unpack_u16x4_103));
                a_18[3] = _bf16x2_from_e4m3x2_118;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_10[0]), "=f"(part_10[1]), "=f"(part_10[2]), "=f"(part_10[3])
                    : "r"(a_18[0]), "r"(a_18[1]), "r"(a_18[2]), "r"(a_18[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(((kf_3 == 0) ? 0.0f : part_10[0])), "f"(((kf_3 == 0) ? 0.0f : part_10[1])), "f"(((kf_3 == 0) ? 0.0f : part_10[2])), "f"(((kf_3 == 0) ? 0.0f : part_10[3])));
                unsigned long long _ring_words_reg_28[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_28[_lr] = _smem_ptr[((slot_6 * 32896 + 12352) / 8 + (16 + k_tile_3) * 32 + lane) + _lr];
                }
                unsigned int a_0_4[4];
                uint16_t _mov_b64_unpack_u16x4_104;
                uint16_t _mov_b64_unpack_u16x4_105;
                uint16_t _mov_b64_unpack_u16x4_106;
                uint16_t _mov_b64_unpack_u16x4_107;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_104), "=h"(_mov_b64_unpack_u16x4_105), "=h"(_mov_b64_unpack_u16x4_106), "=h"(_mov_b64_unpack_u16x4_107) : "l"(_ring_words_reg_28[0]));
                uint32_t _bf16x2_from_e4m3x2_119;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_119) : "h"(_mov_b64_unpack_u16x4_104));
                a_0_4[0] = _bf16x2_from_e4m3x2_119;
                uint32_t _bf16x2_from_e4m3x2_120;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_120) : "h"(_mov_b64_unpack_u16x4_105));
                a_0_4[1] = _bf16x2_from_e4m3x2_120;
                uint32_t _bf16x2_from_e4m3x2_121;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_121) : "h"(_mov_b64_unpack_u16x4_106));
                a_0_4[2] = _bf16x2_from_e4m3x2_121;
                uint32_t _bf16x2_from_e4m3x2_122;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_122) : "h"(_mov_b64_unpack_u16x4_107));
                a_0_4[3] = _bf16x2_from_e4m3x2_122;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_10[4]), "=f"(part_10[(4) + 1]), "=f"(part_10[(4) + 2]), "=f"(part_10[(4) + 3])
                    : "r"(a_0_4[0]), "r"(a_0_4[1]), "r"(a_0_4[2]), "r"(a_0_4[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(((kf_3 == 0) ? 0.0f : part_10[4])), "f"(((kf_3 == 0) ? 0.0f : part_10[(4) + 1])), "f"(((kf_3 == 0) ? 0.0f : part_10[(4) + 2])), "f"(((kf_3 == 0) ? 0.0f : part_10[(4) + 3])));
                unsigned long long _ring_words_reg_29[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_29[_lr] = _smem_ptr[((slot_6 * 32896 + 12352) / 8 + (32 + k_tile_3) * 32 + lane) + _lr];
                }
                unsigned int a_1_4[4];
                uint16_t _mov_b64_unpack_u16x4_108;
                uint16_t _mov_b64_unpack_u16x4_109;
                uint16_t _mov_b64_unpack_u16x4_110;
                uint16_t _mov_b64_unpack_u16x4_111;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_108), "=h"(_mov_b64_unpack_u16x4_109), "=h"(_mov_b64_unpack_u16x4_110), "=h"(_mov_b64_unpack_u16x4_111) : "l"(_ring_words_reg_29[0]));
                uint32_t _bf16x2_from_e4m3x2_123;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_123) : "h"(_mov_b64_unpack_u16x4_108));
                a_1_4[0] = _bf16x2_from_e4m3x2_123;
                uint32_t _bf16x2_from_e4m3x2_124;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_124) : "h"(_mov_b64_unpack_u16x4_109));
                a_1_4[1] = _bf16x2_from_e4m3x2_124;
                uint32_t _bf16x2_from_e4m3x2_125;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_125) : "h"(_mov_b64_unpack_u16x4_110));
                a_1_4[2] = _bf16x2_from_e4m3x2_125;
                uint32_t _bf16x2_from_e4m3x2_126;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_126) : "h"(_mov_b64_unpack_u16x4_111));
                a_1_4[3] = _bf16x2_from_e4m3x2_126;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_10[8]), "=f"(part_10[(8) + 1]), "=f"(part_10[(8) + 2]), "=f"(part_10[(8) + 3])
                    : "r"(a_1_4[0]), "r"(a_1_4[1]), "r"(a_1_4[2]), "r"(a_1_4[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(((kf_3 == 0) ? 0.0f : part_10[8])), "f"(((kf_3 == 0) ? 0.0f : part_10[(8) + 1])), "f"(((kf_3 == 0) ? 0.0f : part_10[(8) + 2])), "f"(((kf_3 == 0) ? 0.0f : part_10[(8) + 3])));
            }
            #pragma unroll
            for (int m_7 = 0; m_7 < 3; m_7++) {
                float scale_4 = ring_f32[(slot_6 * 32896 + 12352 + 12288) / 4 + m_7 * 2 + warp / 4];
                float first_3 = scale_4;
                float second_3 = scale_4;
                float _fma_25 = __fmaf_rn(part_10[m_7 * 4], first_3, total[m_7 * 4]);
                total[m_7 * 4] = _fma_25;
                float _fma_26 = __fmaf_rn(part_10[m_7 * 4 + 1], second_3, total[m_7 * 4 + 1]);
                total[m_7 * 4 + 1] = _fma_26;
                float _fma_27 = __fmaf_rn(part_10[m_7 * 4 + 2], first_3, total[m_7 * 4 + 2]);
                total[m_7 * 4 + 2] = _fma_27;
                float _fma_28 = __fmaf_rn(part_10[m_7 * 4 + 3], second_3, total[m_7 * 4 + 3]);
                total[m_7 * 4 + 3] = _fma_28;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_6) * 8);
            int sequence_13 = first_down + 2;
            int slot_14 = sequence_13 % 4;
            mbarrier_wait(ring_full_addr + (slot_14) * 8, sequence_13 / 4 % 2);
            float part_15[12];
            unsigned int pair_16[4];
            unsigned int b_17[2];
            #pragma unroll
            for (int kf_4 = 0; kf_4 < 2; kf_4++) {
                int k_tile_4 = warp * 2 + kf_4;
                int lane_pair_5 = lane % 4;
                int base_7 = 2048 + lane / 4 % 4 * 128 + (k_tile_4 * 16 + lane_pair_5 * 2) / 2;
                unsigned int _act_words_reg_11[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_11[_lr] = _smem_ptr[(base_7) + _lr];
                }
                unsigned int _act_words_reg_12[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_12[_lr] = _smem_ptr[(base_7 + 4) + _lr];
                }
                b_17[0] = _act_words_reg_11[0];
                b_17[1] = _act_words_reg_12[0];
                unsigned long long _ring_words_reg_30[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_30[_lr] = _smem_ptr[(slot_14 * 32896 / 8 + k_tile_4 * 32 + lane) + _lr];
                }
                unsigned int a_19[4];
                uint16_t _mov_b64_unpack_u16x4_112;
                uint16_t _mov_b64_unpack_u16x4_113;
                uint16_t _mov_b64_unpack_u16x4_114;
                uint16_t _mov_b64_unpack_u16x4_115;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_112), "=h"(_mov_b64_unpack_u16x4_113), "=h"(_mov_b64_unpack_u16x4_114), "=h"(_mov_b64_unpack_u16x4_115) : "l"(_ring_words_reg_30[0]));
                uint32_t _bf16x2_from_e4m3x2_127;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_127) : "h"(_mov_b64_unpack_u16x4_112));
                a_19[0] = _bf16x2_from_e4m3x2_127;
                uint32_t _bf16x2_from_e4m3x2_128;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_128) : "h"(_mov_b64_unpack_u16x4_113));
                a_19[1] = _bf16x2_from_e4m3x2_128;
                uint32_t _bf16x2_from_e4m3x2_129;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_129) : "h"(_mov_b64_unpack_u16x4_114));
                a_19[2] = _bf16x2_from_e4m3x2_129;
                uint32_t _bf16x2_from_e4m3x2_130;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_130) : "h"(_mov_b64_unpack_u16x4_115));
                a_19[3] = _bf16x2_from_e4m3x2_130;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_15[0]), "=f"(part_15[1]), "=f"(part_15[2]), "=f"(part_15[3])
                    : "r"(a_19[0]), "r"(a_19[1]), "r"(a_19[2]), "r"(a_19[3]), "r"(b_17[0]), "r"(b_17[1]), "f"(((kf_4 == 0) ? 0.0f : part_15[0])), "f"(((kf_4 == 0) ? 0.0f : part_15[1])), "f"(((kf_4 == 0) ? 0.0f : part_15[2])), "f"(((kf_4 == 0) ? 0.0f : part_15[3])));
                unsigned long long _ring_words_reg_31[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_31[_lr] = _smem_ptr[(slot_14 * 32896 / 8 + (16 + k_tile_4) * 32 + lane) + _lr];
                }
                unsigned int a_0_5[4];
                uint16_t _mov_b64_unpack_u16x4_116;
                uint16_t _mov_b64_unpack_u16x4_117;
                uint16_t _mov_b64_unpack_u16x4_118;
                uint16_t _mov_b64_unpack_u16x4_119;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_116), "=h"(_mov_b64_unpack_u16x4_117), "=h"(_mov_b64_unpack_u16x4_118), "=h"(_mov_b64_unpack_u16x4_119) : "l"(_ring_words_reg_31[0]));
                uint32_t _bf16x2_from_e4m3x2_131;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_131) : "h"(_mov_b64_unpack_u16x4_116));
                a_0_5[0] = _bf16x2_from_e4m3x2_131;
                uint32_t _bf16x2_from_e4m3x2_132;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_132) : "h"(_mov_b64_unpack_u16x4_117));
                a_0_5[1] = _bf16x2_from_e4m3x2_132;
                uint32_t _bf16x2_from_e4m3x2_133;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_133) : "h"(_mov_b64_unpack_u16x4_118));
                a_0_5[2] = _bf16x2_from_e4m3x2_133;
                uint32_t _bf16x2_from_e4m3x2_134;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_134) : "h"(_mov_b64_unpack_u16x4_119));
                a_0_5[3] = _bf16x2_from_e4m3x2_134;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_15[4]), "=f"(part_15[(4) + 1]), "=f"(part_15[(4) + 2]), "=f"(part_15[(4) + 3])
                    : "r"(a_0_5[0]), "r"(a_0_5[1]), "r"(a_0_5[2]), "r"(a_0_5[3]), "r"(b_17[0]), "r"(b_17[1]), "f"(((kf_4 == 0) ? 0.0f : part_15[4])), "f"(((kf_4 == 0) ? 0.0f : part_15[(4) + 1])), "f"(((kf_4 == 0) ? 0.0f : part_15[(4) + 2])), "f"(((kf_4 == 0) ? 0.0f : part_15[(4) + 3])));
                unsigned long long _ring_words_reg_32[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_32[_lr] = _smem_ptr[(slot_14 * 32896 / 8 + (32 + k_tile_4) * 32 + lane) + _lr];
                }
                unsigned int a_1_5[4];
                uint16_t _mov_b64_unpack_u16x4_120;
                uint16_t _mov_b64_unpack_u16x4_121;
                uint16_t _mov_b64_unpack_u16x4_122;
                uint16_t _mov_b64_unpack_u16x4_123;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_120), "=h"(_mov_b64_unpack_u16x4_121), "=h"(_mov_b64_unpack_u16x4_122), "=h"(_mov_b64_unpack_u16x4_123) : "l"(_ring_words_reg_32[0]));
                uint32_t _bf16x2_from_e4m3x2_135;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_135) : "h"(_mov_b64_unpack_u16x4_120));
                a_1_5[0] = _bf16x2_from_e4m3x2_135;
                uint32_t _bf16x2_from_e4m3x2_136;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_136) : "h"(_mov_b64_unpack_u16x4_121));
                a_1_5[1] = _bf16x2_from_e4m3x2_136;
                uint32_t _bf16x2_from_e4m3x2_137;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_137) : "h"(_mov_b64_unpack_u16x4_122));
                a_1_5[2] = _bf16x2_from_e4m3x2_137;
                uint32_t _bf16x2_from_e4m3x2_138;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_138) : "h"(_mov_b64_unpack_u16x4_123));
                a_1_5[3] = _bf16x2_from_e4m3x2_138;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_15[8]), "=f"(part_15[(8) + 1]), "=f"(part_15[(8) + 2]), "=f"(part_15[(8) + 3])
                    : "r"(a_1_5[0]), "r"(a_1_5[1]), "r"(a_1_5[2]), "r"(a_1_5[3]), "r"(b_17[0]), "r"(b_17[1]), "f"(((kf_4 == 0) ? 0.0f : part_15[8])), "f"(((kf_4 == 0) ? 0.0f : part_15[(8) + 1])), "f"(((kf_4 == 0) ? 0.0f : part_15[(8) + 2])), "f"(((kf_4 == 0) ? 0.0f : part_15[(8) + 3])));
            }
            #pragma unroll
            for (int m_8 = 0; m_8 < 3; m_8++) {
                float scale_5 = ring_f32[(slot_14 * 32896 + 12288) / 4 + m_8 * 2 + warp / 4];
                float first_4 = scale_5;
                float second_4 = scale_5;
                float _fma_29 = __fmaf_rn(part_15[m_8 * 4], first_4, total[m_8 * 4]);
                total[m_8 * 4] = _fma_29;
                float _fma_30 = __fmaf_rn(part_15[m_8 * 4 + 1], second_4, total[m_8 * 4 + 1]);
                total[m_8 * 4 + 1] = _fma_30;
                float _fma_31 = __fmaf_rn(part_15[m_8 * 4 + 2], first_4, total[m_8 * 4 + 2]);
                total[m_8 * 4 + 2] = _fma_31;
                float _fma_32 = __fmaf_rn(part_15[m_8 * 4 + 3], second_4, total[m_8 * 4 + 3]);
                total[m_8 * 4 + 3] = _fma_32;
            }
            float part_18[12];
            unsigned int pair_19[4];
            unsigned int b_20[2];
            #pragma unroll
            for (int kf_5 = 0; kf_5 < 2; kf_5++) {
                int k_tile_5 = warp * 2 + kf_5;
                int lane_pair_6 = lane % 4;
                int base_8 = 2560 + lane / 4 % 4 * 128 + (k_tile_5 * 16 + lane_pair_6 * 2) / 2;
                unsigned int _act_words_reg_13[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_13[_lr] = _smem_ptr[(base_8) + _lr];
                }
                unsigned int _act_words_reg_14[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_14[_lr] = _smem_ptr[(base_8 + 4) + _lr];
                }
                b_20[0] = _act_words_reg_13[0];
                b_20[1] = _act_words_reg_14[0];
                unsigned long long _ring_words_reg_33[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_33[_lr] = _smem_ptr[((slot_14 * 32896 + 12352) / 8 + k_tile_5 * 32 + lane) + _lr];
                }
                unsigned int a_20[4];
                uint16_t _mov_b64_unpack_u16x4_124;
                uint16_t _mov_b64_unpack_u16x4_125;
                uint16_t _mov_b64_unpack_u16x4_126;
                uint16_t _mov_b64_unpack_u16x4_127;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_124), "=h"(_mov_b64_unpack_u16x4_125), "=h"(_mov_b64_unpack_u16x4_126), "=h"(_mov_b64_unpack_u16x4_127) : "l"(_ring_words_reg_33[0]));
                uint32_t _bf16x2_from_e4m3x2_139;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_139) : "h"(_mov_b64_unpack_u16x4_124));
                a_20[0] = _bf16x2_from_e4m3x2_139;
                uint32_t _bf16x2_from_e4m3x2_140;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_140) : "h"(_mov_b64_unpack_u16x4_125));
                a_20[1] = _bf16x2_from_e4m3x2_140;
                uint32_t _bf16x2_from_e4m3x2_141;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_141) : "h"(_mov_b64_unpack_u16x4_126));
                a_20[2] = _bf16x2_from_e4m3x2_141;
                uint32_t _bf16x2_from_e4m3x2_142;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_142) : "h"(_mov_b64_unpack_u16x4_127));
                a_20[3] = _bf16x2_from_e4m3x2_142;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_18[0]), "=f"(part_18[1]), "=f"(part_18[2]), "=f"(part_18[3])
                    : "r"(a_20[0]), "r"(a_20[1]), "r"(a_20[2]), "r"(a_20[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(((kf_5 == 0) ? 0.0f : part_18[0])), "f"(((kf_5 == 0) ? 0.0f : part_18[1])), "f"(((kf_5 == 0) ? 0.0f : part_18[2])), "f"(((kf_5 == 0) ? 0.0f : part_18[3])));
                unsigned long long _ring_words_reg_34[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_34[_lr] = _smem_ptr[((slot_14 * 32896 + 12352) / 8 + (16 + k_tile_5) * 32 + lane) + _lr];
                }
                unsigned int a_0_6[4];
                uint16_t _mov_b64_unpack_u16x4_128;
                uint16_t _mov_b64_unpack_u16x4_129;
                uint16_t _mov_b64_unpack_u16x4_130;
                uint16_t _mov_b64_unpack_u16x4_131;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_128), "=h"(_mov_b64_unpack_u16x4_129), "=h"(_mov_b64_unpack_u16x4_130), "=h"(_mov_b64_unpack_u16x4_131) : "l"(_ring_words_reg_34[0]));
                uint32_t _bf16x2_from_e4m3x2_143;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_143) : "h"(_mov_b64_unpack_u16x4_128));
                a_0_6[0] = _bf16x2_from_e4m3x2_143;
                uint32_t _bf16x2_from_e4m3x2_144;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_144) : "h"(_mov_b64_unpack_u16x4_129));
                a_0_6[1] = _bf16x2_from_e4m3x2_144;
                uint32_t _bf16x2_from_e4m3x2_145;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_145) : "h"(_mov_b64_unpack_u16x4_130));
                a_0_6[2] = _bf16x2_from_e4m3x2_145;
                uint32_t _bf16x2_from_e4m3x2_146;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_146) : "h"(_mov_b64_unpack_u16x4_131));
                a_0_6[3] = _bf16x2_from_e4m3x2_146;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_18[4]), "=f"(part_18[(4) + 1]), "=f"(part_18[(4) + 2]), "=f"(part_18[(4) + 3])
                    : "r"(a_0_6[0]), "r"(a_0_6[1]), "r"(a_0_6[2]), "r"(a_0_6[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(((kf_5 == 0) ? 0.0f : part_18[4])), "f"(((kf_5 == 0) ? 0.0f : part_18[(4) + 1])), "f"(((kf_5 == 0) ? 0.0f : part_18[(4) + 2])), "f"(((kf_5 == 0) ? 0.0f : part_18[(4) + 3])));
                unsigned long long _ring_words_reg_35[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_35[_lr] = _smem_ptr[((slot_14 * 32896 + 12352) / 8 + (32 + k_tile_5) * 32 + lane) + _lr];
                }
                unsigned int a_1_6[4];
                uint16_t _mov_b64_unpack_u16x4_132;
                uint16_t _mov_b64_unpack_u16x4_133;
                uint16_t _mov_b64_unpack_u16x4_134;
                uint16_t _mov_b64_unpack_u16x4_135;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_132), "=h"(_mov_b64_unpack_u16x4_133), "=h"(_mov_b64_unpack_u16x4_134), "=h"(_mov_b64_unpack_u16x4_135) : "l"(_ring_words_reg_35[0]));
                uint32_t _bf16x2_from_e4m3x2_147;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_147) : "h"(_mov_b64_unpack_u16x4_132));
                a_1_6[0] = _bf16x2_from_e4m3x2_147;
                uint32_t _bf16x2_from_e4m3x2_148;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_148) : "h"(_mov_b64_unpack_u16x4_133));
                a_1_6[1] = _bf16x2_from_e4m3x2_148;
                uint32_t _bf16x2_from_e4m3x2_149;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_149) : "h"(_mov_b64_unpack_u16x4_134));
                a_1_6[2] = _bf16x2_from_e4m3x2_149;
                uint32_t _bf16x2_from_e4m3x2_150;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_150) : "h"(_mov_b64_unpack_u16x4_135));
                a_1_6[3] = _bf16x2_from_e4m3x2_150;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_18[8]), "=f"(part_18[(8) + 1]), "=f"(part_18[(8) + 2]), "=f"(part_18[(8) + 3])
                    : "r"(a_1_6[0]), "r"(a_1_6[1]), "r"(a_1_6[2]), "r"(a_1_6[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(((kf_5 == 0) ? 0.0f : part_18[8])), "f"(((kf_5 == 0) ? 0.0f : part_18[(8) + 1])), "f"(((kf_5 == 0) ? 0.0f : part_18[(8) + 2])), "f"(((kf_5 == 0) ? 0.0f : part_18[(8) + 3])));
            }
            #pragma unroll
            for (int m_9 = 0; m_9 < 3; m_9++) {
                float scale_6 = ring_f32[(slot_14 * 32896 + 12352 + 12288) / 4 + m_9 * 2 + warp / 4];
                float first_5 = scale_6;
                float second_5 = scale_6;
                float _fma_33 = __fmaf_rn(part_18[m_9 * 4], first_5, total[m_9 * 4]);
                total[m_9 * 4] = _fma_33;
                float _fma_34 = __fmaf_rn(part_18[m_9 * 4 + 1], second_5, total[m_9 * 4 + 1]);
                total[m_9 * 4 + 1] = _fma_34;
                float _fma_35 = __fmaf_rn(part_18[m_9 * 4 + 2], first_5, total[m_9 * 4 + 2]);
                total[m_9 * 4 + 2] = _fma_35;
                float _fma_36 = __fmaf_rn(part_18[m_9 * 4 + 3], second_5, total[m_9 * 4 + 3]);
                total[m_9 * 4 + 3] = _fma_36;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_14) * 8);
            int group_1 = lane / 4;
            if (lane % 4 < 2) {
                int base_9 = warp * 193 + group_1;
                #pragma unroll
                for (int m_10 = 0; m_10 < 3; m_10++) {
                    scratch[base_9 + lane % 4 * 2 % 4 * 48 + m_10 * 16] = total[m_10 * 4];
                    scratch[base_9 + (lane % 4 * 2 % 4 + 1) * 48 + m_10 * 16] = total[m_10 * 4 + 1];
                    scratch[base_9 + lane % 4 * 2 % 4 * 48 + m_10 * 16 + 8] = total[m_10 * 4 + 2];
                    scratch[base_9 + (lane % 4 * 2 % 4 + 1) * 48 + m_10 * 16 + 8] = total[m_10 * 4 + 3];
                }
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 192) {
                float value = scratch[tid];
                #pragma unroll
                for (int warp_6 = 1; warp_6 < 8; warp_6++) {
                    value = value + scratch[warp_6 * 193 + tid];
                }
                __nv_bfloat16 _cvt_bf16_26 = __float2bfloat16(value);
                local_o[tid] = _cvt_bf16_26;
                LocalO[tid / 48 * 6144 + bid * 48 + tid % 48] = value;
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 224) {
                int token_1 = lane / 8;
                int packed_peer = warp;
                int chunk = lane % 8;
                unsigned int tag_high = (128 | epoch + 1 & 127) << 24;
                int destination = ((packed_peer < peer_rank) ? packed_peer : packed_peer + 1);
                int source_slot = ((destination > peer_rank) ? peer_rank : peer_rank - 1);
                unsigned int _local_o_words_reg_0[3];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 3; _lr++)
                        _local_o_words_reg_0[_lr] = _smem_ptr[(token_1 * 24 + chunk * 3) + _lr];
                }
                unsigned int outgoing[4];
                outgoing[0] = _local_o_words_reg_0[0] & 16777215 | tag_high;
                outgoing[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high;
                outgoing[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high;
                outgoing[3] = _local_o_words_reg_0[2] >> 8 | tag_high;
                int offset = source_slot * 131072 + (int)(epoch % 2) * 65536 + bid * 512 + token_1 * 128 + chunk * 16;
                unsigned long long base_10 = peer_base0;
                if (destination == 1) {
                    base_10 = peer_base1;
                }
                if (destination == 2) {
                    base_10 = peer_base2;
                }
                if (destination == 3) {
                    base_10 = peer_base3;
                }
                if (destination == 4) {
                    base_10 = peer_base4;
                }
                if (destination == 5) {
                    base_10 = peer_base5;
                }
                if (destination == 6) {
                    base_10 = peer_base6;
                }
                if (destination == 7) {
                    base_10 = peer_base7;
                }
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_10 + (unsigned long long)offset)), "r"((outgoing)[0]), "r"((outgoing)[1]), "r"((outgoing)[2]), "r"((outgoing)[3]) : "memory");
            }
            if (warp == 0) {
                int token_2 = lane / 8;
                int chunk_1 = lane % 8;
                int row_1 = token_2 * 6144 + bid * 48 + chunk_1 * 6;
                float residual_0[6];
                #pragma unroll
                for (int item_15 = 0; item_15 < 6; item_15++) {
                    residual_0[item_15] = (float)X[row_1 + item_15];
                }
                unsigned int _local_o_words_reg_1[3];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 3; _lr++)
                        _local_o_words_reg_1[_lr] = _smem_ptr[(token_2 * 24 + chunk_1 * 3) + _lr];
                }
                unsigned long long base_11 = peer_base0;
                if (peer_rank == 1) {
                    base_11 = peer_base1;
                }
                if (peer_rank == 2) {
                    base_11 = peer_base2;
                }
                if (peer_rank == 3) {
                    base_11 = peer_base3;
                }
                if (peer_rank == 4) {
                    base_11 = peer_base4;
                }
                if (peer_rank == 5) {
                    base_11 = peer_base5;
                }
                if (peer_rank == 6) {
                    base_11 = peer_base6;
                }
                if (peer_rank == 7) {
                    base_11 = peer_base7;
                }
                unsigned long long mailbox = base_11;
                unsigned int tag8 = 128 | epoch + 1 & 127;
                int first_6 = (int)(epoch % 2) * 65536 + bid * 512 + token_2 * 128 + chunk_1 * 16;
                unsigned int incoming[21];
                unsigned int spins = 0;
                for (int poll = 0; poll < 1; poll += 0) {
                    spins = spins + 1;
                    uint32_t _sysv_ld_0[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)first_6)) : "memory");
                    uint32_t _sysv_ld_1[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_1[0]), "=r"(_sysv_ld_1[1]), "=r"(_sysv_ld_1[2]), "=r"(_sysv_ld_1[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_6 + 131072))) : "memory");
                    uint32_t _sysv_ld_2[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_6 + 262144))) : "memory");
                    uint32_t _sysv_ld_3[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_3[0]), "=r"(_sysv_ld_3[1]), "=r"(_sysv_ld_3[2]), "=r"(_sysv_ld_3[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_6 + 393216))) : "memory");
                    uint32_t _sysv_ld_4[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_4[0]), "=r"(_sysv_ld_4[1]), "=r"(_sysv_ld_4[2]), "=r"(_sysv_ld_4[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_6 + 524288))) : "memory");
                    uint32_t _sysv_ld_5[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_5[0]), "=r"(_sysv_ld_5[1]), "=r"(_sysv_ld_5[2]), "=r"(_sysv_ld_5[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_6 + 655360))) : "memory");
                    uint32_t _sysv_ld_6[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_6[0]), "=r"(_sysv_ld_6[1]), "=r"(_sysv_ld_6[2]), "=r"(_sysv_ld_6[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_6 + 786432))) : "memory");
                    unsigned int stale = 0;
                    stale = stale | _sysv_ld_0[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_0[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_0[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_0[3] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_1[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_1[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_1[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_1[3] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_2[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_2[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_2[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_2[3] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_3[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_3[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_3[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_3[3] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_4[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_4[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_4[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_4[3] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_5[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_5[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_5[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_5[3] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_6[0] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_6[1] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_6[2] >> 24 ^ tag8;
                    stale = stale | _sysv_ld_6[3] >> 24 ^ tag8;
                    if (chunk_1 == 0 && spins == 1048576) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7))), "r"(static_cast<unsigned int>(_sysv_ld_0[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + 1))), "r"(static_cast<unsigned int>(_sysv_ld_1[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + 2))), "r"(static_cast<unsigned int>(_sysv_ld_2[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + 3))), "r"(static_cast<unsigned int>(_sysv_ld_3[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + 4))), "r"(static_cast<unsigned int>(_sysv_ld_4[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + 5))), "r"(static_cast<unsigned int>(_sysv_ld_5[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + 6))), "r"(static_cast<unsigned int>(_sysv_ld_6[0] >> 24)) : "memory");
                    }
                    if (stale == 0) {
                        incoming[0] = _sysv_ld_0[0] & 16777215 | _sysv_ld_0[1] << 24;
                        incoming[1] = _sysv_ld_0[1] >> 8 & 65535 | _sysv_ld_0[2] << 16;
                        incoming[2] = _sysv_ld_0[2] >> 16 & 255 | _sysv_ld_0[3] << 8;
                        incoming[3] = _sysv_ld_1[0] & 16777215 | _sysv_ld_1[1] << 24;
                        incoming[4] = _sysv_ld_1[1] >> 8 & 65535 | _sysv_ld_1[2] << 16;
                        incoming[5] = _sysv_ld_1[2] >> 16 & 255 | _sysv_ld_1[3] << 8;
                        incoming[6] = _sysv_ld_2[0] & 16777215 | _sysv_ld_2[1] << 24;
                        incoming[7] = _sysv_ld_2[1] >> 8 & 65535 | _sysv_ld_2[2] << 16;
                        incoming[8] = _sysv_ld_2[2] >> 16 & 255 | _sysv_ld_2[3] << 8;
                        incoming[9] = _sysv_ld_3[0] & 16777215 | _sysv_ld_3[1] << 24;
                        incoming[10] = _sysv_ld_3[1] >> 8 & 65535 | _sysv_ld_3[2] << 16;
                        incoming[11] = _sysv_ld_3[2] >> 16 & 255 | _sysv_ld_3[3] << 8;
                        incoming[12] = _sysv_ld_4[0] & 16777215 | _sysv_ld_4[1] << 24;
                        incoming[13] = _sysv_ld_4[1] >> 8 & 65535 | _sysv_ld_4[2] << 16;
                        incoming[14] = _sysv_ld_4[2] >> 16 & 255 | _sysv_ld_4[3] << 8;
                        incoming[15] = _sysv_ld_5[0] & 16777215 | _sysv_ld_5[1] << 24;
                        incoming[16] = _sysv_ld_5[1] >> 8 & 65535 | _sysv_ld_5[2] << 16;
                        incoming[17] = _sysv_ld_5[2] >> 16 & 255 | _sysv_ld_5[3] << 8;
                        incoming[18] = _sysv_ld_6[0] & 16777215 | _sysv_ld_6[1] << 24;
                        incoming[19] = _sysv_ld_6[1] >> 8 & 65535 | _sysv_ld_6[2] << 16;
                        incoming[20] = _sysv_ld_6[2] >> 16 & 255 | _sysv_ld_6[3] << 8;
                        break;
                    }
                }
                float sums[6];
                #pragma unroll
                for (int item_16 = 0; item_16 < 6; item_16++) {
                    sums[item_16] = 0.0f;
                }
                unsigned int words[3];
                if (0 == peer_rank) {
                    #pragma unroll
                    for (int pair_17 = 0; pair_17 < 3; pair_17++) {
                        words[pair_17] = _local_o_words_reg_1[pair_17];
                    }
                } else if (peer_rank > 0) {
                    #pragma unroll
                    for (int pair_18 = 0; pair_18 < 3; pair_18++) {
                        words[pair_18] = incoming[pair_18];
                    }
                } else {
                    #pragma unroll
                    for (int pair_20 = 0; pair_20 < 3; pair_20++) {
                        words[pair_20] = incoming[pair_20];
                    }
                }
                float words_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_f32[_pair * 2])[0]), "=f"((&words_f32[_pair * 2])[1])
                        : "r"(words[_pair]));
                }
                #pragma unroll
                for (int item_17 = 0; item_17 < 6; item_17++) {
                    sums[item_17] = sums[item_17] + words_f32[item_17];
                }
                unsigned int words_1[3];
                if (1 == peer_rank) {
                    #pragma unroll
                    for (int pair_21 = 0; pair_21 < 3; pair_21++) {
                        words_1[pair_21] = _local_o_words_reg_1[pair_21];
                    }
                } else if (peer_rank > 1) {
                    #pragma unroll
                    for (int pair_22 = 0; pair_22 < 3; pair_22++) {
                        words_1[pair_22] = incoming[3 + pair_22];
                    }
                } else {
                    #pragma unroll
                    for (int pair_23 = 0; pair_23 < 3; pair_23++) {
                        words_1[pair_23] = incoming[pair_23];
                    }
                }
                float words_1_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_1_f32[_pair * 2])[0]), "=f"((&words_1_f32[_pair * 2])[1])
                        : "r"(words_1[_pair]));
                }
                #pragma unroll
                for (int item_18 = 0; item_18 < 6; item_18++) {
                    sums[item_18] = sums[item_18] + words_1_f32[item_18];
                }
                unsigned int words_2[3];
                if (2 == peer_rank) {
                    #pragma unroll
                    for (int pair_24 = 0; pair_24 < 3; pair_24++) {
                        words_2[pair_24] = _local_o_words_reg_1[pair_24];
                    }
                } else if (peer_rank > 2) {
                    #pragma unroll
                    for (int pair_25 = 0; pair_25 < 3; pair_25++) {
                        words_2[pair_25] = incoming[6 + pair_25];
                    }
                } else {
                    #pragma unroll
                    for (int pair_26 = 0; pair_26 < 3; pair_26++) {
                        words_2[pair_26] = incoming[3 + pair_26];
                    }
                }
                float words_2_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_2_f32[_pair * 2])[0]), "=f"((&words_2_f32[_pair * 2])[1])
                        : "r"(words_2[_pair]));
                }
                #pragma unroll
                for (int item_19 = 0; item_19 < 6; item_19++) {
                    sums[item_19] = sums[item_19] + words_2_f32[item_19];
                }
                unsigned int words_3[3];
                if (3 == peer_rank) {
                    #pragma unroll
                    for (int pair_27 = 0; pair_27 < 3; pair_27++) {
                        words_3[pair_27] = _local_o_words_reg_1[pair_27];
                    }
                } else if (peer_rank > 3) {
                    #pragma unroll
                    for (int pair_28 = 0; pair_28 < 3; pair_28++) {
                        words_3[pair_28] = incoming[9 + pair_28];
                    }
                } else {
                    #pragma unroll
                    for (int pair_29 = 0; pair_29 < 3; pair_29++) {
                        words_3[pair_29] = incoming[6 + pair_29];
                    }
                }
                float words_3_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_3_f32[_pair * 2])[0]), "=f"((&words_3_f32[_pair * 2])[1])
                        : "r"(words_3[_pair]));
                }
                #pragma unroll
                for (int item_20 = 0; item_20 < 6; item_20++) {
                    sums[item_20] = sums[item_20] + words_3_f32[item_20];
                }
                unsigned int words_4[3];
                if (4 == peer_rank) {
                    #pragma unroll
                    for (int pair_30 = 0; pair_30 < 3; pair_30++) {
                        words_4[pair_30] = _local_o_words_reg_1[pair_30];
                    }
                } else if (peer_rank > 4) {
                    #pragma unroll
                    for (int pair_31 = 0; pair_31 < 3; pair_31++) {
                        words_4[pair_31] = incoming[12 + pair_31];
                    }
                } else {
                    #pragma unroll
                    for (int pair_32 = 0; pair_32 < 3; pair_32++) {
                        words_4[pair_32] = incoming[9 + pair_32];
                    }
                }
                float words_4_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_4_f32[_pair * 2])[0]), "=f"((&words_4_f32[_pair * 2])[1])
                        : "r"(words_4[_pair]));
                }
                #pragma unroll
                for (int item_21 = 0; item_21 < 6; item_21++) {
                    sums[item_21] = sums[item_21] + words_4_f32[item_21];
                }
                unsigned int words_5[3];
                if (5 == peer_rank) {
                    #pragma unroll
                    for (int pair_33 = 0; pair_33 < 3; pair_33++) {
                        words_5[pair_33] = _local_o_words_reg_1[pair_33];
                    }
                } else if (peer_rank > 5) {
                    #pragma unroll
                    for (int pair_34 = 0; pair_34 < 3; pair_34++) {
                        words_5[pair_34] = incoming[15 + pair_34];
                    }
                } else {
                    #pragma unroll
                    for (int pair_35 = 0; pair_35 < 3; pair_35++) {
                        words_5[pair_35] = incoming[12 + pair_35];
                    }
                }
                float words_5_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_5_f32[_pair * 2])[0]), "=f"((&words_5_f32[_pair * 2])[1])
                        : "r"(words_5[_pair]));
                }
                #pragma unroll
                for (int item_22 = 0; item_22 < 6; item_22++) {
                    sums[item_22] = sums[item_22] + words_5_f32[item_22];
                }
                unsigned int words_6[3];
                if (6 == peer_rank) {
                    #pragma unroll
                    for (int pair_36 = 0; pair_36 < 3; pair_36++) {
                        words_6[pair_36] = _local_o_words_reg_1[pair_36];
                    }
                } else if (peer_rank > 6) {
                    #pragma unroll
                    for (int pair_37 = 0; pair_37 < 3; pair_37++) {
                        words_6[pair_37] = incoming[18 + pair_37];
                    }
                } else {
                    #pragma unroll
                    for (int pair_38 = 0; pair_38 < 3; pair_38++) {
                        words_6[pair_38] = incoming[15 + pair_38];
                    }
                }
                float words_6_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_6_f32[_pair * 2])[0]), "=f"((&words_6_f32[_pair * 2])[1])
                        : "r"(words_6[_pair]));
                }
                #pragma unroll
                for (int item_23 = 0; item_23 < 6; item_23++) {
                    sums[item_23] = sums[item_23] + words_6_f32[item_23];
                }
                unsigned int words_7[3];
                if (7 == peer_rank) {
                    #pragma unroll
                    for (int pair_39 = 0; pair_39 < 3; pair_39++) {
                        words_7[pair_39] = _local_o_words_reg_1[pair_39];
                    }
                } else if (peer_rank > 7) {
                    #pragma unroll
                    for (int pair_40 = 0; pair_40 < 3; pair_40++) {
                        words_7[pair_40] = incoming[18 + pair_40];
                    }
                } else {
                    #pragma unroll
                    for (int pair_41 = 0; pair_41 < 3; pair_41++) {
                        words_7[pair_41] = incoming[18 + pair_41];
                    }
                }
                float words_7_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&words_7_f32[_pair * 2])[0]), "=f"((&words_7_f32[_pair * 2])[1])
                        : "r"(words_7[_pair]));
                }
                #pragma unroll
                for (int item_24 = 0; item_24 < 6; item_24++) {
                    sums[item_24] = sums[item_24] + words_7_f32[item_24];
                }
                unsigned int reduced[3];
                #pragma unroll
                for (int _lp = 0; _lp < 3; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                    reduced[_lp] = *(uint32_t*)&_bf2;
                }
                float reduced_f32[6];
                #pragma unroll
                for (int _pair = 0; _pair < 3; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&reduced_f32[_pair * 2])[0]), "=f"((&reduced_f32[_pair * 2])[1])
                        : "r"(reduced[_pair]));
                }
                Final[row_1] = reduced_f32[0] + residual_0[0];
                Final[row_1 + 1] = reduced_f32[1] + residual_0[1];
                Final[row_1 + 2] = reduced_f32[2] + residual_0[2];
                Final[row_1 + 3] = reduced_f32[3] + residual_0[3];
                Final[row_1 + 4] = reduced_f32[4] + residual_0[4];
                Final[row_1 + 5] = reduced_f32[5] + residual_0[5];
                if (chunk_1 == 0) {
                    #pragma unroll
                    for (int packet = 0; packet < 7; packet++) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + token_2 * 7 + packet))), "r"(static_cast<unsigned int>(epoch + 1)) : "memory");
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
            if (bid >= 96) {
                int slot_2 = 0;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_2) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_2 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_2) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_2 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 1) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_2) * 8);
                    }
                }
                int slot_0 = 1;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_0) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_0) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 2) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 3) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0) * 8);
                    }
                }
                int slot_1_1 = 2;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1_1) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1_1) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_1 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 4) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_1) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_1 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 5) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_1) * 8);
                    }
                }
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            if (bid < 96) {
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(x_full_addr, 49152);
                        cp_async_bulk_gmem2smem(norm_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)0 * (unsigned long long)2)), 49152, x_full_addr);
                    }
                }
            }
            if (bid < 96) {
                #pragma unroll
                for (int page_1 = 0; page_1 < 4; page_1++) {
                    int slot_3 = page_1 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_3) * 8, page_1 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0) : "l"(DenseUp + (unsigned long long)((bid * 6 + page_1) * 32832)), "r"(32832), "r"(32832));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_3) * 8, 32832);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_3 * 32896)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseUp) + ((unsigned long long)((bid * 6 + page_1) * 32832) * (unsigned long long)1))), "r"((uint32_t)(32832)),
                                   "r"(ring_full_addr + (slot_3) * 8), "l"(l2_range_policy_0) : "memory");
                        }
                    }
                }
            }
            int lane_1 = tid - 256;
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            if (warp == 9) {
                if (elect_sync()) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 29 + 28))), "r"(static_cast<unsigned int>(epoch_1 + 1)) : "memory");
                }
            }
            if (bid < 96) {
                #pragma unroll
                for (int page_2 = 4; page_2 < 6; page_2++) {
                    int slot_4 = page_2 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_4) * 8, page_2 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0_1;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_1) : "l"(DenseUp + (unsigned long long)((bid * 6 + page_2) * 32832)), "r"(32832), "r"(32832));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_4) * 8, 32832);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_4 * 32896)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseUp) + ((unsigned long long)((bid * 6 + page_2) * 32832) * (unsigned long long)1))), "r"((uint32_t)(32832)),
                                   "r"(ring_full_addr + (slot_4) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
                int slot_5 = 2;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_5) * 8, 0);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_5) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_5 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_5) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_5 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 1) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_5) * 8);
                    }
                }
                int slot_0_1 = 3;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_0_1) * 8, 0);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_0_1) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0_1 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 2) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0_1) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0_1 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 3) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0_1) * 8);
                    }
                }
                int slot_1_2 = 0;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1_2) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1_2) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_2 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 4) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_2) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_2 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 6 + 5) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_2) * 8);
                    }
                }
            }
            int lane_0 = tid - 256;
            int slot_owned = (int)(lane_0 < 96);
            int _min_0 = ((lane_0) < (95) ? (lane_0) : (95));
            int slot_index = _min_0;
            #pragma unroll 1
            for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                int satisfied = 1;
                if (slot_owned != 0) {
                    uint32_t _relaxed_ld_0;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Flags + slot_index) : "memory");
                    unsigned int observed = _relaxed_ld_0;
                    satisfied = satisfied & (int)(observed >= epoch_1 + 1);
                }
                int _vote_0 = __all_sync(0xFFFFFFFF, satisfied != 0);
                if (_vote_0 != 0) {
                    break;
                }
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
            asm volatile("barrier.sync 9, 128;" ::: "memory");
            int chunk_2 = lane_1;
            if (chunk_2 < 768) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_2 * 16)), "l"(Activation + (chunk_2 * 8)));
            }
            int chunk_1_1 = lane_1 + 128;
            if (chunk_1_1 < 768) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_1_1 * 16)), "l"(Activation + (chunk_1_1 * 8)));
            }
            int chunk_2_1 = lane_1 + 256;
            if (chunk_2_1 < 768) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_2_1 * 16)), "l"(Activation + (chunk_2_1 * 8)));
            }
            int chunk_3 = lane_1 + 384;
            if (chunk_3 < 768) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_3 * 16)), "l"(Activation + (chunk_3 * 8)));
            }
            int chunk_4 = lane_1 + 512;
            if (chunk_4 < 768) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_4 * 16)), "l"(Activation + (chunk_4 * 8)));
            }
            int chunk_5 = lane_1 + 640;
            if (chunk_5 < 768) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_5 * 16)), "l"(Activation + (chunk_5 * 8)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 11, 384;" ::: "memory");
        }
    }

    // Cleanup
}

} // extern "C"

