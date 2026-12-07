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
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 1152
#define SMEM_RECEIVED_WORDS_STRIDE 1152
#define SMEM_ACT_WORDS_OFF 12800
#define SMEM_ACT_WORDS_STAGE_BYTES 24576
#define SMEM_ACT_WORDS_STRIDE 24576
#define SMEM_ACT_OFF 12800
#define SMEM_ACT_STAGE_BYTES 24576
#define SMEM_ACT_STRIDE 24576
#define SMEM_NORM_OFF 37888
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 37888
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_RING_OFF 87040
#define SMEM_RING_STAGE_BYTES 131584
#define SMEM_RING_STRIDE 131584
#define SMEM_RING_WORDS_OFF 87040
#define SMEM_RING_WORDS_STAGE_BYTES 131584
#define SMEM_RING_WORDS_STRIDE 131584
#define SMEM_RING_F32_OFF 87040
#define SMEM_RING_F32_STAGE_BYTES 131584
#define SMEM_RING_F32_STRIDE 131584
#define SMEM_TOTAL 218624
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
kernel_glm53_dense_ffn_q4_w8a8(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Gamma, uint8_t* __restrict__ DenseUp, uint8_t* __restrict__ DenseDown, float* __restrict__ ActInvScales, __nv_bfloat16* __restrict__ Activation, __nv_bfloat16* __restrict__ LocalO, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3)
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
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 37888);
    const int norm_addr = smem + 37888;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 37888);
    const int norm_words_addr = smem + 37888;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 87040);
    const int ring_addr = smem + 87040;
    unsigned long long* ring_words = reinterpret_cast<unsigned long long*>(smem_raw + 87040);
    const int ring_words_addr = smem + 87040;
    float* ring_f32 = reinterpret_cast<float*>(smem_raw + 87040);
    const int ring_f32_addr = smem + 87040;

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
                float accum_0[8];
                #pragma unroll
                for (int m_3 = 0; m_3 < 2; m_3++) {
                    #pragma unroll
                    for (int item_14 = 0; item_14 < 4; item_14++) {
                        accum_0[m_3 * 4 + item_14] = 0.0f;
                    }
                }
                #pragma unroll
                for (int page_1 = 0; page_1 < 6; page_1++) {
                    int sequence_1 = 6 + page_1;
                    int slot_1 = sequence_1 % 4;
                    mbarrier_wait(ring_full_addr + (slot_1) * 8, sequence_1 / 4 % 2);
                    float page_acc_1[8];
                    int slot_words_1 = slot_1 * 4112;
                    unsigned int b_even_1[2];
                    unsigned int b_odd_1[2];
                    int k0_1 = page_1 * 1024 + warp * 128;
                    unsigned long long _ring_words_reg_18[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_18[_lr] = _smem_ptr[(slot_words_1 + warp * 8 * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_19[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_19[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8) * 32 + lane) + _lr];
                    }
                    unsigned int pair_even_1[4];
                    unsigned int pair_odd_1[4];
                    int lane_pair_1 = lane % 4;
                    int base_3 = lane / 4 % 4 * 3072 + (k0_1 + lane_pair_1 * 2) / 2;
                    unsigned int _norm_words_reg_30[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_30[_lr] = _smem_ptr[(base_3) + _lr];
                    }
                    unsigned int _norm_words_reg_31[1];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _norm_words_reg_31[_lr] = _smem_ptr[(base_3 + 4) + _lr];
                    }
                    b_even_1[0] = _norm_words_reg_30[0];
                    b_even_1[1] = _norm_words_reg_31[0];
                    unsigned long long _ring_words_reg_20[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_20[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 1) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_21[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_21[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 1) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_8 = lane % 4;
                        int base_1_8 = lane / 4 % 4 * 3072 + (k0_1 + 16 + lane_pair_0_8 * 2) / 2;
                        unsigned int _norm_words_reg_32[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_32[_lr] = _smem_ptr[(base_1_8) + _lr];
                        }
                        unsigned int _norm_words_reg_33[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_33[_lr] = _smem_ptr[(base_1_8 + 4) + _lr];
                        }
                        b_odd_1[0] = _norm_words_reg_32[0];
                        b_odd_1[1] = _norm_words_reg_33[0];
                    }
                    unsigned int a_15[4];
                    uint16_t _mov_b64_unpack_u16x4_64;
                    uint16_t _mov_b64_unpack_u16x4_65;
                    uint16_t _mov_b64_unpack_u16x4_66;
                    uint16_t _mov_b64_unpack_u16x4_67;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_64), "=h"(_mov_b64_unpack_u16x4_65), "=h"(_mov_b64_unpack_u16x4_66), "=h"(_mov_b64_unpack_u16x4_67) : "l"(_ring_words_reg_18[0]));
                    uint32_t _bf16x2_from_e4m3x2_76;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_76) : "h"(_mov_b64_unpack_u16x4_64));
                    a_15[0] = _bf16x2_from_e4m3x2_76;
                    uint32_t _bf16x2_from_e4m3x2_77;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_77) : "h"(_mov_b64_unpack_u16x4_65));
                    a_15[1] = _bf16x2_from_e4m3x2_77;
                    uint32_t _bf16x2_from_e4m3x2_78;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_78) : "h"(_mov_b64_unpack_u16x4_66));
                    a_15[2] = _bf16x2_from_e4m3x2_78;
                    uint32_t _bf16x2_from_e4m3x2_79;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_79) : "h"(_mov_b64_unpack_u16x4_67));
                    a_15[3] = _bf16x2_from_e4m3x2_79;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(page_acc_1[0]), "=f"(page_acc_1[1]), "=f"(page_acc_1[2]), "=f"(page_acc_1[3])
                        : "r"(a_15[0]), "r"(a_15[1]), "r"(a_15[2]), "r"(a_15[3]), "r"(b_even_1[0]), "r"(b_even_1[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    unsigned int a_0_1[4];
                    uint16_t _mov_b64_unpack_u16x4_68;
                    uint16_t _mov_b64_unpack_u16x4_69;
                    uint16_t _mov_b64_unpack_u16x4_70;
                    uint16_t _mov_b64_unpack_u16x4_71;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_68), "=h"(_mov_b64_unpack_u16x4_69), "=h"(_mov_b64_unpack_u16x4_70), "=h"(_mov_b64_unpack_u16x4_71) : "l"(_ring_words_reg_19[0]));
                    uint32_t _bf16x2_from_e4m3x2_80;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_80) : "h"(_mov_b64_unpack_u16x4_68));
                    a_0_1[0] = _bf16x2_from_e4m3x2_80;
                    uint32_t _bf16x2_from_e4m3x2_81;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_81) : "h"(_mov_b64_unpack_u16x4_69));
                    a_0_1[1] = _bf16x2_from_e4m3x2_81;
                    uint32_t _bf16x2_from_e4m3x2_82;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_82) : "h"(_mov_b64_unpack_u16x4_70));
                    a_0_1[2] = _bf16x2_from_e4m3x2_82;
                    uint32_t _bf16x2_from_e4m3x2_83;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_83) : "h"(_mov_b64_unpack_u16x4_71));
                    a_0_1[3] = _bf16x2_from_e4m3x2_83;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(page_acc_1[4]), "=f"(page_acc_1[(4) + 1]), "=f"(page_acc_1[(4) + 2]), "=f"(page_acc_1[(4) + 3])
                        : "r"(a_0_1[0]), "r"(a_0_1[1]), "r"(a_0_1[2]), "r"(a_0_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    unsigned long long _ring_words_reg_22[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_22[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 2) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_23[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_23[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 2) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_9 = lane % 4;
                        int base_1_9 = lane / 4 % 4 * 3072 + (k0_1 + 32 + lane_pair_0_9 * 2) / 2;
                        unsigned int _norm_words_reg_34[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_34[_lr] = _smem_ptr[(base_1_9) + _lr];
                        }
                        unsigned int _norm_words_reg_35[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_35[_lr] = _smem_ptr[(base_1_9 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_34[0];
                        b_even_1[1] = _norm_words_reg_35[0];
                    }
                    unsigned int a_1_1[4];
                    uint16_t _mov_b64_unpack_u16x4_72;
                    uint16_t _mov_b64_unpack_u16x4_73;
                    uint16_t _mov_b64_unpack_u16x4_74;
                    uint16_t _mov_b64_unpack_u16x4_75;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_72), "=h"(_mov_b64_unpack_u16x4_73), "=h"(_mov_b64_unpack_u16x4_74), "=h"(_mov_b64_unpack_u16x4_75) : "l"(_ring_words_reg_20[0]));
                    uint32_t _bf16x2_from_e4m3x2_84;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_84) : "h"(_mov_b64_unpack_u16x4_72));
                    a_1_1[0] = _bf16x2_from_e4m3x2_84;
                    uint32_t _bf16x2_from_e4m3x2_85;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_85) : "h"(_mov_b64_unpack_u16x4_73));
                    a_1_1[1] = _bf16x2_from_e4m3x2_85;
                    uint32_t _bf16x2_from_e4m3x2_86;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_86) : "h"(_mov_b64_unpack_u16x4_74));
                    a_1_1[2] = _bf16x2_from_e4m3x2_86;
                    uint32_t _bf16x2_from_e4m3x2_87;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_87) : "h"(_mov_b64_unpack_u16x4_75));
                    a_1_1[3] = _bf16x2_from_e4m3x2_87;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_1_1[0]), "r"(a_1_1[1]), "r"(a_1_1[2]), "r"(a_1_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned int a_2_1[4];
                    uint16_t _mov_b64_unpack_u16x4_76;
                    uint16_t _mov_b64_unpack_u16x4_77;
                    uint16_t _mov_b64_unpack_u16x4_78;
                    uint16_t _mov_b64_unpack_u16x4_79;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_76), "=h"(_mov_b64_unpack_u16x4_77), "=h"(_mov_b64_unpack_u16x4_78), "=h"(_mov_b64_unpack_u16x4_79) : "l"(_ring_words_reg_21[0]));
                    uint32_t _bf16x2_from_e4m3x2_88;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_88) : "h"(_mov_b64_unpack_u16x4_76));
                    a_2_1[0] = _bf16x2_from_e4m3x2_88;
                    uint32_t _bf16x2_from_e4m3x2_89;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_89) : "h"(_mov_b64_unpack_u16x4_77));
                    a_2_1[1] = _bf16x2_from_e4m3x2_89;
                    uint32_t _bf16x2_from_e4m3x2_90;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_90) : "h"(_mov_b64_unpack_u16x4_78));
                    a_2_1[2] = _bf16x2_from_e4m3x2_90;
                    uint32_t _bf16x2_from_e4m3x2_91;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_91) : "h"(_mov_b64_unpack_u16x4_79));
                    a_2_1[3] = _bf16x2_from_e4m3x2_91;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_2_1[0]), "r"(a_2_1[1]), "r"(a_2_1[2]), "r"(a_2_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned long long _ring_words_reg_24[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_24[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 3) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_25[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_25[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 3) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_10 = lane % 4;
                        int base_1_10 = lane / 4 % 4 * 3072 + (k0_1 + 48 + lane_pair_0_10 * 2) / 2;
                        unsigned int _norm_words_reg_36[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_36[_lr] = _smem_ptr[(base_1_10) + _lr];
                        }
                        unsigned int _norm_words_reg_37[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_37[_lr] = _smem_ptr[(base_1_10 + 4) + _lr];
                        }
                        b_odd_1[0] = _norm_words_reg_36[0];
                        b_odd_1[1] = _norm_words_reg_37[0];
                    }
                    unsigned int a_3_1[4];
                    uint16_t _mov_b64_unpack_u16x4_80;
                    uint16_t _mov_b64_unpack_u16x4_81;
                    uint16_t _mov_b64_unpack_u16x4_82;
                    uint16_t _mov_b64_unpack_u16x4_83;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_80), "=h"(_mov_b64_unpack_u16x4_81), "=h"(_mov_b64_unpack_u16x4_82), "=h"(_mov_b64_unpack_u16x4_83) : "l"(_ring_words_reg_22[0]));
                    uint32_t _bf16x2_from_e4m3x2_92;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_92) : "h"(_mov_b64_unpack_u16x4_80));
                    a_3_1[0] = _bf16x2_from_e4m3x2_92;
                    uint32_t _bf16x2_from_e4m3x2_93;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_93) : "h"(_mov_b64_unpack_u16x4_81));
                    a_3_1[1] = _bf16x2_from_e4m3x2_93;
                    uint32_t _bf16x2_from_e4m3x2_94;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_94) : "h"(_mov_b64_unpack_u16x4_82));
                    a_3_1[2] = _bf16x2_from_e4m3x2_94;
                    uint32_t _bf16x2_from_e4m3x2_95;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_95) : "h"(_mov_b64_unpack_u16x4_83));
                    a_3_1[3] = _bf16x2_from_e4m3x2_95;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_3_1[0]), "r"(a_3_1[1]), "r"(a_3_1[2]), "r"(a_3_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    unsigned int a_4_1[4];
                    uint16_t _mov_b64_unpack_u16x4_84;
                    uint16_t _mov_b64_unpack_u16x4_85;
                    uint16_t _mov_b64_unpack_u16x4_86;
                    uint16_t _mov_b64_unpack_u16x4_87;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_84), "=h"(_mov_b64_unpack_u16x4_85), "=h"(_mov_b64_unpack_u16x4_86), "=h"(_mov_b64_unpack_u16x4_87) : "l"(_ring_words_reg_23[0]));
                    uint32_t _bf16x2_from_e4m3x2_96;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_96) : "h"(_mov_b64_unpack_u16x4_84));
                    a_4_1[0] = _bf16x2_from_e4m3x2_96;
                    uint32_t _bf16x2_from_e4m3x2_97;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_97) : "h"(_mov_b64_unpack_u16x4_85));
                    a_4_1[1] = _bf16x2_from_e4m3x2_97;
                    uint32_t _bf16x2_from_e4m3x2_98;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_98) : "h"(_mov_b64_unpack_u16x4_86));
                    a_4_1[2] = _bf16x2_from_e4m3x2_98;
                    uint32_t _bf16x2_from_e4m3x2_99;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_99) : "h"(_mov_b64_unpack_u16x4_87));
                    a_4_1[3] = _bf16x2_from_e4m3x2_99;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_4_1[0]), "r"(a_4_1[1]), "r"(a_4_1[2]), "r"(a_4_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    unsigned long long _ring_words_reg_26[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_26[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 4) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_27[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_27[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 4) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_11 = lane % 4;
                        int base_1_11 = lane / 4 % 4 * 3072 + (k0_1 + 64 + lane_pair_0_11 * 2) / 2;
                        unsigned int _norm_words_reg_38[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_38[_lr] = _smem_ptr[(base_1_11) + _lr];
                        }
                        unsigned int _norm_words_reg_39[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_39[_lr] = _smem_ptr[(base_1_11 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_38[0];
                        b_even_1[1] = _norm_words_reg_39[0];
                    }
                    unsigned int a_5_1[4];
                    uint16_t _mov_b64_unpack_u16x4_88;
                    uint16_t _mov_b64_unpack_u16x4_89;
                    uint16_t _mov_b64_unpack_u16x4_90;
                    uint16_t _mov_b64_unpack_u16x4_91;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_88), "=h"(_mov_b64_unpack_u16x4_89), "=h"(_mov_b64_unpack_u16x4_90), "=h"(_mov_b64_unpack_u16x4_91) : "l"(_ring_words_reg_24[0]));
                    uint32_t _bf16x2_from_e4m3x2_100;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_100) : "h"(_mov_b64_unpack_u16x4_88));
                    a_5_1[0] = _bf16x2_from_e4m3x2_100;
                    uint32_t _bf16x2_from_e4m3x2_101;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_101) : "h"(_mov_b64_unpack_u16x4_89));
                    a_5_1[1] = _bf16x2_from_e4m3x2_101;
                    uint32_t _bf16x2_from_e4m3x2_102;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_102) : "h"(_mov_b64_unpack_u16x4_90));
                    a_5_1[2] = _bf16x2_from_e4m3x2_102;
                    uint32_t _bf16x2_from_e4m3x2_103;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_103) : "h"(_mov_b64_unpack_u16x4_91));
                    a_5_1[3] = _bf16x2_from_e4m3x2_103;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_5_1[0]), "r"(a_5_1[1]), "r"(a_5_1[2]), "r"(a_5_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned int a_6_1[4];
                    uint16_t _mov_b64_unpack_u16x4_92;
                    uint16_t _mov_b64_unpack_u16x4_93;
                    uint16_t _mov_b64_unpack_u16x4_94;
                    uint16_t _mov_b64_unpack_u16x4_95;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_92), "=h"(_mov_b64_unpack_u16x4_93), "=h"(_mov_b64_unpack_u16x4_94), "=h"(_mov_b64_unpack_u16x4_95) : "l"(_ring_words_reg_25[0]));
                    uint32_t _bf16x2_from_e4m3x2_104;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_104) : "h"(_mov_b64_unpack_u16x4_92));
                    a_6_1[0] = _bf16x2_from_e4m3x2_104;
                    uint32_t _bf16x2_from_e4m3x2_105;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_105) : "h"(_mov_b64_unpack_u16x4_93));
                    a_6_1[1] = _bf16x2_from_e4m3x2_105;
                    uint32_t _bf16x2_from_e4m3x2_106;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_106) : "h"(_mov_b64_unpack_u16x4_94));
                    a_6_1[2] = _bf16x2_from_e4m3x2_106;
                    uint32_t _bf16x2_from_e4m3x2_107;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_107) : "h"(_mov_b64_unpack_u16x4_95));
                    a_6_1[3] = _bf16x2_from_e4m3x2_107;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_6_1[0]), "r"(a_6_1[1]), "r"(a_6_1[2]), "r"(a_6_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned long long _ring_words_reg_28[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_28[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 5) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_29[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_29[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 5) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_12 = lane % 4;
                        int base_1_12 = lane / 4 % 4 * 3072 + (k0_1 + 80 + lane_pair_0_12 * 2) / 2;
                        unsigned int _norm_words_reg_40[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_40[_lr] = _smem_ptr[(base_1_12) + _lr];
                        }
                        unsigned int _norm_words_reg_41[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_41[_lr] = _smem_ptr[(base_1_12 + 4) + _lr];
                        }
                        b_odd_1[0] = _norm_words_reg_40[0];
                        b_odd_1[1] = _norm_words_reg_41[0];
                    }
                    unsigned int a_7_1[4];
                    uint16_t _mov_b64_unpack_u16x4_96;
                    uint16_t _mov_b64_unpack_u16x4_97;
                    uint16_t _mov_b64_unpack_u16x4_98;
                    uint16_t _mov_b64_unpack_u16x4_99;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_96), "=h"(_mov_b64_unpack_u16x4_97), "=h"(_mov_b64_unpack_u16x4_98), "=h"(_mov_b64_unpack_u16x4_99) : "l"(_ring_words_reg_26[0]));
                    uint32_t _bf16x2_from_e4m3x2_108;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_108) : "h"(_mov_b64_unpack_u16x4_96));
                    a_7_1[0] = _bf16x2_from_e4m3x2_108;
                    uint32_t _bf16x2_from_e4m3x2_109;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_109) : "h"(_mov_b64_unpack_u16x4_97));
                    a_7_1[1] = _bf16x2_from_e4m3x2_109;
                    uint32_t _bf16x2_from_e4m3x2_110;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_110) : "h"(_mov_b64_unpack_u16x4_98));
                    a_7_1[2] = _bf16x2_from_e4m3x2_110;
                    uint32_t _bf16x2_from_e4m3x2_111;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_111) : "h"(_mov_b64_unpack_u16x4_99));
                    a_7_1[3] = _bf16x2_from_e4m3x2_111;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_7_1[0]), "r"(a_7_1[1]), "r"(a_7_1[2]), "r"(a_7_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    unsigned int a_8_1[4];
                    uint16_t _mov_b64_unpack_u16x4_100;
                    uint16_t _mov_b64_unpack_u16x4_101;
                    uint16_t _mov_b64_unpack_u16x4_102;
                    uint16_t _mov_b64_unpack_u16x4_103;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_100), "=h"(_mov_b64_unpack_u16x4_101), "=h"(_mov_b64_unpack_u16x4_102), "=h"(_mov_b64_unpack_u16x4_103) : "l"(_ring_words_reg_27[0]));
                    uint32_t _bf16x2_from_e4m3x2_112;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_112) : "h"(_mov_b64_unpack_u16x4_100));
                    a_8_1[0] = _bf16x2_from_e4m3x2_112;
                    uint32_t _bf16x2_from_e4m3x2_113;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_113) : "h"(_mov_b64_unpack_u16x4_101));
                    a_8_1[1] = _bf16x2_from_e4m3x2_113;
                    uint32_t _bf16x2_from_e4m3x2_114;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_114) : "h"(_mov_b64_unpack_u16x4_102));
                    a_8_1[2] = _bf16x2_from_e4m3x2_114;
                    uint32_t _bf16x2_from_e4m3x2_115;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_115) : "h"(_mov_b64_unpack_u16x4_103));
                    a_8_1[3] = _bf16x2_from_e4m3x2_115;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_8_1[0]), "r"(a_8_1[1]), "r"(a_8_1[2]), "r"(a_8_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    unsigned long long _ring_words_reg_30[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_30[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 6) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_31[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_31[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 6) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_13 = lane % 4;
                        int base_1_13 = lane / 4 % 4 * 3072 + (k0_1 + 96 + lane_pair_0_13 * 2) / 2;
                        unsigned int _norm_words_reg_42[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_42[_lr] = _smem_ptr[(base_1_13) + _lr];
                        }
                        unsigned int _norm_words_reg_43[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_43[_lr] = _smem_ptr[(base_1_13 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_42[0];
                        b_even_1[1] = _norm_words_reg_43[0];
                    }
                    unsigned int a_9_1[4];
                    uint16_t _mov_b64_unpack_u16x4_104;
                    uint16_t _mov_b64_unpack_u16x4_105;
                    uint16_t _mov_b64_unpack_u16x4_106;
                    uint16_t _mov_b64_unpack_u16x4_107;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_104), "=h"(_mov_b64_unpack_u16x4_105), "=h"(_mov_b64_unpack_u16x4_106), "=h"(_mov_b64_unpack_u16x4_107) : "l"(_ring_words_reg_28[0]));
                    uint32_t _bf16x2_from_e4m3x2_116;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_116) : "h"(_mov_b64_unpack_u16x4_104));
                    a_9_1[0] = _bf16x2_from_e4m3x2_116;
                    uint32_t _bf16x2_from_e4m3x2_117;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_117) : "h"(_mov_b64_unpack_u16x4_105));
                    a_9_1[1] = _bf16x2_from_e4m3x2_117;
                    uint32_t _bf16x2_from_e4m3x2_118;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_118) : "h"(_mov_b64_unpack_u16x4_106));
                    a_9_1[2] = _bf16x2_from_e4m3x2_118;
                    uint32_t _bf16x2_from_e4m3x2_119;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_119) : "h"(_mov_b64_unpack_u16x4_107));
                    a_9_1[3] = _bf16x2_from_e4m3x2_119;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_9_1[0]), "r"(a_9_1[1]), "r"(a_9_1[2]), "r"(a_9_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned int a_10_1[4];
                    uint16_t _mov_b64_unpack_u16x4_108;
                    uint16_t _mov_b64_unpack_u16x4_109;
                    uint16_t _mov_b64_unpack_u16x4_110;
                    uint16_t _mov_b64_unpack_u16x4_111;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_108), "=h"(_mov_b64_unpack_u16x4_109), "=h"(_mov_b64_unpack_u16x4_110), "=h"(_mov_b64_unpack_u16x4_111) : "l"(_ring_words_reg_29[0]));
                    uint32_t _bf16x2_from_e4m3x2_120;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_120) : "h"(_mov_b64_unpack_u16x4_108));
                    a_10_1[0] = _bf16x2_from_e4m3x2_120;
                    uint32_t _bf16x2_from_e4m3x2_121;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_121) : "h"(_mov_b64_unpack_u16x4_109));
                    a_10_1[1] = _bf16x2_from_e4m3x2_121;
                    uint32_t _bf16x2_from_e4m3x2_122;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_122) : "h"(_mov_b64_unpack_u16x4_110));
                    a_10_1[2] = _bf16x2_from_e4m3x2_122;
                    uint32_t _bf16x2_from_e4m3x2_123;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_123) : "h"(_mov_b64_unpack_u16x4_111));
                    a_10_1[3] = _bf16x2_from_e4m3x2_123;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_10_1[0]), "r"(a_10_1[1]), "r"(a_10_1[2]), "r"(a_10_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned long long _ring_words_reg_32[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_32[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_33[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_33[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_14 = lane % 4;
                        int base_1_14 = lane / 4 % 4 * 3072 + (k0_1 + 112 + lane_pair_0_14 * 2) / 2;
                        unsigned int _norm_words_reg_44[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_44[_lr] = _smem_ptr[(base_1_14) + _lr];
                        }
                        unsigned int _norm_words_reg_45[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_45[_lr] = _smem_ptr[(base_1_14 + 4) + _lr];
                        }
                        b_odd_1[0] = _norm_words_reg_44[0];
                        b_odd_1[1] = _norm_words_reg_45[0];
                    }
                    unsigned int a_11_1[4];
                    uint16_t _mov_b64_unpack_u16x4_112;
                    uint16_t _mov_b64_unpack_u16x4_113;
                    uint16_t _mov_b64_unpack_u16x4_114;
                    uint16_t _mov_b64_unpack_u16x4_115;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_112), "=h"(_mov_b64_unpack_u16x4_113), "=h"(_mov_b64_unpack_u16x4_114), "=h"(_mov_b64_unpack_u16x4_115) : "l"(_ring_words_reg_30[0]));
                    uint32_t _bf16x2_from_e4m3x2_124;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_124) : "h"(_mov_b64_unpack_u16x4_112));
                    a_11_1[0] = _bf16x2_from_e4m3x2_124;
                    uint32_t _bf16x2_from_e4m3x2_125;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_125) : "h"(_mov_b64_unpack_u16x4_113));
                    a_11_1[1] = _bf16x2_from_e4m3x2_125;
                    uint32_t _bf16x2_from_e4m3x2_126;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_126) : "h"(_mov_b64_unpack_u16x4_114));
                    a_11_1[2] = _bf16x2_from_e4m3x2_126;
                    uint32_t _bf16x2_from_e4m3x2_127;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_127) : "h"(_mov_b64_unpack_u16x4_115));
                    a_11_1[3] = _bf16x2_from_e4m3x2_127;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_11_1[0]), "r"(a_11_1[1]), "r"(a_11_1[2]), "r"(a_11_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    unsigned int a_12_1[4];
                    uint16_t _mov_b64_unpack_u16x4_116;
                    uint16_t _mov_b64_unpack_u16x4_117;
                    uint16_t _mov_b64_unpack_u16x4_118;
                    uint16_t _mov_b64_unpack_u16x4_119;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_116), "=h"(_mov_b64_unpack_u16x4_117), "=h"(_mov_b64_unpack_u16x4_118), "=h"(_mov_b64_unpack_u16x4_119) : "l"(_ring_words_reg_31[0]));
                    uint32_t _bf16x2_from_e4m3x2_128;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_128) : "h"(_mov_b64_unpack_u16x4_116));
                    a_12_1[0] = _bf16x2_from_e4m3x2_128;
                    uint32_t _bf16x2_from_e4m3x2_129;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_129) : "h"(_mov_b64_unpack_u16x4_117));
                    a_12_1[1] = _bf16x2_from_e4m3x2_129;
                    uint32_t _bf16x2_from_e4m3x2_130;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_130) : "h"(_mov_b64_unpack_u16x4_118));
                    a_12_1[2] = _bf16x2_from_e4m3x2_130;
                    uint32_t _bf16x2_from_e4m3x2_131;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_131) : "h"(_mov_b64_unpack_u16x4_119));
                    a_12_1[3] = _bf16x2_from_e4m3x2_131;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_12_1[0]), "r"(a_12_1[1]), "r"(a_12_1[2]), "r"(a_12_1[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                    unsigned long long _ring_words_reg_34[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_34[_lr] = _smem_ptr[(slot_words_1 + (warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    unsigned long long _ring_words_reg_35[1];
                    {
                        const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 1; _lr++)
                            _ring_words_reg_35[_lr] = _smem_ptr[(slot_words_1 + (64 + warp * 8 + 7) * 32 + lane) + _lr];
                    }
                    {
                        int lane_pair_0_15 = lane % 4;
                        int base_1_15 = lane / 4 % 4 * 3072 + (k0_1 + 112 + lane_pair_0_15 * 2) / 2;
                        unsigned int _norm_words_reg_46[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_46[_lr] = _smem_ptr[(base_1_15) + _lr];
                        }
                        unsigned int _norm_words_reg_47[1];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 1; _lr++)
                                _norm_words_reg_47[_lr] = _smem_ptr[(base_1_15 + 4) + _lr];
                        }
                        b_even_1[0] = _norm_words_reg_46[0];
                        b_even_1[1] = _norm_words_reg_47[0];
                    }
                    unsigned int a_13_1[4];
                    uint16_t _mov_b64_unpack_u16x4_120;
                    uint16_t _mov_b64_unpack_u16x4_121;
                    uint16_t _mov_b64_unpack_u16x4_122;
                    uint16_t _mov_b64_unpack_u16x4_123;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_120), "=h"(_mov_b64_unpack_u16x4_121), "=h"(_mov_b64_unpack_u16x4_122), "=h"(_mov_b64_unpack_u16x4_123) : "l"(_ring_words_reg_32[0]));
                    uint32_t _bf16x2_from_e4m3x2_132;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_132) : "h"(_mov_b64_unpack_u16x4_120));
                    a_13_1[0] = _bf16x2_from_e4m3x2_132;
                    uint32_t _bf16x2_from_e4m3x2_133;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_133) : "h"(_mov_b64_unpack_u16x4_121));
                    a_13_1[1] = _bf16x2_from_e4m3x2_133;
                    uint32_t _bf16x2_from_e4m3x2_134;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_134) : "h"(_mov_b64_unpack_u16x4_122));
                    a_13_1[2] = _bf16x2_from_e4m3x2_134;
                    uint32_t _bf16x2_from_e4m3x2_135;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_135) : "h"(_mov_b64_unpack_u16x4_123));
                    a_13_1[3] = _bf16x2_from_e4m3x2_135;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[0]), "+f"(page_acc_1[1]), "+f"(page_acc_1[2]), "+f"(page_acc_1[3])
                        : "r"(a_13_1[0]), "r"(a_13_1[1]), "r"(a_13_1[2]), "r"(a_13_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    unsigned int a_14_1[4];
                    uint16_t _mov_b64_unpack_u16x4_124;
                    uint16_t _mov_b64_unpack_u16x4_125;
                    uint16_t _mov_b64_unpack_u16x4_126;
                    uint16_t _mov_b64_unpack_u16x4_127;
                    asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_124), "=h"(_mov_b64_unpack_u16x4_125), "=h"(_mov_b64_unpack_u16x4_126), "=h"(_mov_b64_unpack_u16x4_127) : "l"(_ring_words_reg_33[0]));
                    uint32_t _bf16x2_from_e4m3x2_136;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_136) : "h"(_mov_b64_unpack_u16x4_124));
                    a_14_1[0] = _bf16x2_from_e4m3x2_136;
                    uint32_t _bf16x2_from_e4m3x2_137;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_137) : "h"(_mov_b64_unpack_u16x4_125));
                    a_14_1[1] = _bf16x2_from_e4m3x2_137;
                    uint32_t _bf16x2_from_e4m3x2_138;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_138) : "h"(_mov_b64_unpack_u16x4_126));
                    a_14_1[2] = _bf16x2_from_e4m3x2_138;
                    uint32_t _bf16x2_from_e4m3x2_139;
                    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_139) : "h"(_mov_b64_unpack_u16x4_127));
                    a_14_1[3] = _bf16x2_from_e4m3x2_139;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(page_acc_1[4]), "+f"(page_acc_1[(4) + 1]), "+f"(page_acc_1[(4) + 2]), "+f"(page_acc_1[(4) + 3])
                        : "r"(a_14_1[0]), "r"(a_14_1[1]), "r"(a_14_1[2]), "r"(a_14_1[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                    int scale_base_1 = slot_1 * 8224 + 8192;
                    #pragma unroll
                    for (int m_4 = 0; m_4 < 2; m_4++) {
                        float scale_1 = ring_f32[scale_base_1 + m_4 * 8 + warp];
                        #pragma unroll
                        for (int item_15 = 0; item_15 < 4; item_15++) {
                            float _fma_13 = __fmaf_rn(page_acc_1[m_4 * 4 + item_15], scale_1, accum_0[m_4 * 4 + item_15]);
                            accum_0[m_4 * 4 + item_15] = _fma_13;
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(ring_empty_addr + (slot_1) * 8);
                }
                int group_1 = lane / 4;
                if (lane % 4 < 2) {
                    int base_4 = warp * 129 + group_1;
                    #pragma unroll
                    for (int m_5 = 0; m_5 < 2; m_5++) {
                        scratch[base_4 + lane % 4 * 2 % 4 * 32 + m_5 * 16] = accum_0[m_5 * 4];
                        scratch[base_4 + (lane % 4 * 2 % 4 + 1) * 32 + m_5 * 16] = accum_0[m_5 * 4 + 1];
                        scratch[base_4 + lane % 4 * 2 % 4 * 32 + m_5 * 16 + 8] = accum_0[m_5 * 4 + 2];
                        scratch[base_4 + (lane % 4 * 2 % 4 + 1) * 32 + m_5 * 16 + 8] = accum_0[m_5 * 4 + 3];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 64) {
                    int token_1 = tid / 16;
                    int row_1 = tid % 16;
                    float gate_1 = scratch[token_1 * 32 + row_1];
                    float up_1 = scratch[token_1 * 32 + 16 + row_1];
                    #pragma unroll
                    for (int warp_6 = 1; warp_6 < 8; warp_6++) {
                        gate_1 = gate_1 + scratch[warp_6 * 129 + token_1 * 32 + row_1];
                        up_1 = up_1 + scratch[warp_6 * 129 + token_1 * 32 + 16 + row_1];
                    }
                    __nv_bfloat16 _cvt_bf16_26 = __float2bfloat16(gate_1);
                    gate_1 = (float)_cvt_bf16_26;
                    __nv_bfloat16 _cvt_bf16_27 = __float2bfloat16(up_1);
                    up_1 = (float)_cvt_bf16_27;
                    float _exp2_1 = approx_exp2((-gate_1) * 1.4426950408889634f);
                    float _rcp_1 = __frcp_rn(1.0f + _exp2_1);
                    float silu_1 = gate_1 * _rcp_1;
                    Activation[((bid / 16 + 6) * 4 + token_1) * 256 + bid % 16 * 16 + row_1] = silu_1 * up_1;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("fence.release.gpu;" ::: "memory");
                        unsigned int _atomic_old_1 = atomicAdd(Flags + bid, 1);
                    }
                }
                first_down = 12;
            }
            float total[12];
            #pragma unroll
            for (int m_6 = 0; m_6 < 3; m_6++) {
                #pragma unroll
                for (int item_16 = 0; item_16 < 4; item_16++) {
                    total[m_6 * 4 + item_16] = 0.0f;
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
                uint32_t _bf16x2_from_e4m3x2_140;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_140) : "h"(_e4m3x2_f32_12));
                w8a_packed[pair_12] = _bf16x2_from_e4m3x2_140;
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
                uint32_t _bf16x2_from_e4m3x2_141;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_141) : "h"(_e4m3x2_f32_13));
                w8a_packed_0[pair_13] = _bf16x2_from_e4m3x2_141;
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
                uint32_t _bf16x2_from_e4m3x2_142;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_142) : "h"(_e4m3x2_f32_14));
                w8a_packed_1[pair_14] = _bf16x2_from_e4m3x2_142;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(w8a_packed_1[0]), "r"(w8a_packed_1[1]), "r"(w8a_packed_1[2]), "r"(w8a_packed_1[3]) : "memory");
            unsigned int _act_words_reg_3[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _act_words_reg_3[_lr] = _smem_ptr[((6144 + tid * 8) / 2) + _lr];
            }
            float _act_words_reg_3_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_act_words_reg_3_f32[_pair * 2])[0]), "=f"((&_act_words_reg_3_f32[_pair * 2])[1])
                    : "r"(_act_words_reg_3[_pair]));
            }
            unsigned int w8a_packed_2[4];
            #pragma unroll
            for (int pair_15 = 0; pair_15 < 4; pair_15++) {
                uint16_t _e4m3x2_f32_15;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_15) : "f"(_act_words_reg_3_f32[2 * pair_15 + 1] * inv_act), "f"(_act_words_reg_3_f32[2 * pair_15] * inv_act));
                uint32_t _bf16x2_from_e4m3x2_143;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_143) : "h"(_e4m3x2_f32_15));
                w8a_packed_2[pair_15] = _bf16x2_from_e4m3x2_143;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((6144 + tid * 8) * 2)), "r"(w8a_packed_2[0]), "r"(w8a_packed_2[1]), "r"(w8a_packed_2[2]), "r"(w8a_packed_2[3]) : "memory");
            unsigned int _act_words_reg_4[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _act_words_reg_4[_lr] = _smem_ptr[((8192 + tid * 8) / 2) + _lr];
            }
            float _act_words_reg_4_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_act_words_reg_4_f32[_pair * 2])[0]), "=f"((&_act_words_reg_4_f32[_pair * 2])[1])
                    : "r"(_act_words_reg_4[_pair]));
            }
            unsigned int w8a_packed_3[4];
            #pragma unroll
            for (int pair_16 = 0; pair_16 < 4; pair_16++) {
                uint16_t _e4m3x2_f32_16;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_16) : "f"(_act_words_reg_4_f32[2 * pair_16 + 1] * inv_act), "f"(_act_words_reg_4_f32[2 * pair_16] * inv_act));
                uint32_t _bf16x2_from_e4m3x2_144;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_144) : "h"(_e4m3x2_f32_16));
                w8a_packed_3[pair_16] = _bf16x2_from_e4m3x2_144;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((8192 + tid * 8) * 2)), "r"(w8a_packed_3[0]), "r"(w8a_packed_3[1]), "r"(w8a_packed_3[2]), "r"(w8a_packed_3[3]) : "memory");
            unsigned int _act_words_reg_5[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _act_words_reg_5[_lr] = _smem_ptr[((10240 + tid * 8) / 2) + _lr];
            }
            float _act_words_reg_5_f32[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&_act_words_reg_5_f32[_pair * 2])[0]), "=f"((&_act_words_reg_5_f32[_pair * 2])[1])
                    : "r"(_act_words_reg_5[_pair]));
            }
            unsigned int w8a_packed_4[4];
            #pragma unroll
            for (int pair_17 = 0; pair_17 < 4; pair_17++) {
                uint16_t _e4m3x2_f32_17;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_17) : "f"(_act_words_reg_5_f32[2 * pair_17 + 1] * inv_act), "f"(_act_words_reg_5_f32[2 * pair_17] * inv_act));
                uint32_t _bf16x2_from_e4m3x2_145;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_145) : "h"(_e4m3x2_f32_17));
                w8a_packed_4[pair_17] = _bf16x2_from_e4m3x2_145;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((10240 + tid * 8) * 2)), "r"(w8a_packed_4[0]), "r"(w8a_packed_4[1]), "r"(w8a_packed_4[2]), "r"(w8a_packed_4[3]) : "memory");
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            int sequence_2 = first_down;
            int slot_2 = sequence_2 % 4;
            mbarrier_wait(ring_full_addr + (slot_2) * 8, sequence_2 / 4 % 2);
            float part[12];
            unsigned int pair_18[4];
            unsigned int b[2];
            #pragma unroll
            for (int kf = 0; kf < 2; kf++) {
                int k_tile = warp * 2 + kf;
                int lane_pair_2 = lane % 4;
                int base_5 = lane / 4 % 4 * 128 + (k_tile * 16 + lane_pair_2 * 2) / 2;
                unsigned int _act_words_reg_6[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_6[_lr] = _smem_ptr[(base_5) + _lr];
                }
                unsigned int _act_words_reg_7[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_7[_lr] = _smem_ptr[(base_5 + 4) + _lr];
                }
                b[0] = _act_words_reg_6[0];
                b[1] = _act_words_reg_7[0];
                unsigned long long _ring_words_reg_36[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_36[_lr] = _smem_ptr[(slot_2 * 32896 / 8 + k_tile * 32 + lane) + _lr];
                }
                unsigned int a_16[4];
                uint16_t _mov_b64_unpack_u16x4_128;
                uint16_t _mov_b64_unpack_u16x4_129;
                uint16_t _mov_b64_unpack_u16x4_130;
                uint16_t _mov_b64_unpack_u16x4_131;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_128), "=h"(_mov_b64_unpack_u16x4_129), "=h"(_mov_b64_unpack_u16x4_130), "=h"(_mov_b64_unpack_u16x4_131) : "l"(_ring_words_reg_36[0]));
                uint32_t _bf16x2_from_e4m3x2_146;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_146) : "h"(_mov_b64_unpack_u16x4_128));
                a_16[0] = _bf16x2_from_e4m3x2_146;
                uint32_t _bf16x2_from_e4m3x2_147;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_147) : "h"(_mov_b64_unpack_u16x4_129));
                a_16[1] = _bf16x2_from_e4m3x2_147;
                uint32_t _bf16x2_from_e4m3x2_148;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_148) : "h"(_mov_b64_unpack_u16x4_130));
                a_16[2] = _bf16x2_from_e4m3x2_148;
                uint32_t _bf16x2_from_e4m3x2_149;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_149) : "h"(_mov_b64_unpack_u16x4_131));
                a_16[3] = _bf16x2_from_e4m3x2_149;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[0]), "=f"(part[1]), "=f"(part[2]), "=f"(part[3])
                    : "r"(a_16[0]), "r"(a_16[1]), "r"(a_16[2]), "r"(a_16[3]), "r"(b[0]), "r"(b[1]), "f"(((kf == 0) ? 0.0f : part[0])), "f"(((kf == 0) ? 0.0f : part[1])), "f"(((kf == 0) ? 0.0f : part[2])), "f"(((kf == 0) ? 0.0f : part[3])));
                unsigned long long _ring_words_reg_37[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_37[_lr] = _smem_ptr[(slot_2 * 32896 / 8 + (16 + k_tile) * 32 + lane) + _lr];
                }
                unsigned int a_0_2[4];
                uint16_t _mov_b64_unpack_u16x4_132;
                uint16_t _mov_b64_unpack_u16x4_133;
                uint16_t _mov_b64_unpack_u16x4_134;
                uint16_t _mov_b64_unpack_u16x4_135;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_132), "=h"(_mov_b64_unpack_u16x4_133), "=h"(_mov_b64_unpack_u16x4_134), "=h"(_mov_b64_unpack_u16x4_135) : "l"(_ring_words_reg_37[0]));
                uint32_t _bf16x2_from_e4m3x2_150;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_150) : "h"(_mov_b64_unpack_u16x4_132));
                a_0_2[0] = _bf16x2_from_e4m3x2_150;
                uint32_t _bf16x2_from_e4m3x2_151;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_151) : "h"(_mov_b64_unpack_u16x4_133));
                a_0_2[1] = _bf16x2_from_e4m3x2_151;
                uint32_t _bf16x2_from_e4m3x2_152;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_152) : "h"(_mov_b64_unpack_u16x4_134));
                a_0_2[2] = _bf16x2_from_e4m3x2_152;
                uint32_t _bf16x2_from_e4m3x2_153;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_153) : "h"(_mov_b64_unpack_u16x4_135));
                a_0_2[3] = _bf16x2_from_e4m3x2_153;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[4]), "=f"(part[(4) + 1]), "=f"(part[(4) + 2]), "=f"(part[(4) + 3])
                    : "r"(a_0_2[0]), "r"(a_0_2[1]), "r"(a_0_2[2]), "r"(a_0_2[3]), "r"(b[0]), "r"(b[1]), "f"(((kf == 0) ? 0.0f : part[4])), "f"(((kf == 0) ? 0.0f : part[(4) + 1])), "f"(((kf == 0) ? 0.0f : part[(4) + 2])), "f"(((kf == 0) ? 0.0f : part[(4) + 3])));
                unsigned long long _ring_words_reg_38[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_38[_lr] = _smem_ptr[(slot_2 * 32896 / 8 + (32 + k_tile) * 32 + lane) + _lr];
                }
                unsigned int a_1_2[4];
                uint16_t _mov_b64_unpack_u16x4_136;
                uint16_t _mov_b64_unpack_u16x4_137;
                uint16_t _mov_b64_unpack_u16x4_138;
                uint16_t _mov_b64_unpack_u16x4_139;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_136), "=h"(_mov_b64_unpack_u16x4_137), "=h"(_mov_b64_unpack_u16x4_138), "=h"(_mov_b64_unpack_u16x4_139) : "l"(_ring_words_reg_38[0]));
                uint32_t _bf16x2_from_e4m3x2_154;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_154) : "h"(_mov_b64_unpack_u16x4_136));
                a_1_2[0] = _bf16x2_from_e4m3x2_154;
                uint32_t _bf16x2_from_e4m3x2_155;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_155) : "h"(_mov_b64_unpack_u16x4_137));
                a_1_2[1] = _bf16x2_from_e4m3x2_155;
                uint32_t _bf16x2_from_e4m3x2_156;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_156) : "h"(_mov_b64_unpack_u16x4_138));
                a_1_2[2] = _bf16x2_from_e4m3x2_156;
                uint32_t _bf16x2_from_e4m3x2_157;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_157) : "h"(_mov_b64_unpack_u16x4_139));
                a_1_2[3] = _bf16x2_from_e4m3x2_157;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[8]), "=f"(part[(8) + 1]), "=f"(part[(8) + 2]), "=f"(part[(8) + 3])
                    : "r"(a_1_2[0]), "r"(a_1_2[1]), "r"(a_1_2[2]), "r"(a_1_2[3]), "r"(b[0]), "r"(b[1]), "f"(((kf == 0) ? 0.0f : part[8])), "f"(((kf == 0) ? 0.0f : part[(8) + 1])), "f"(((kf == 0) ? 0.0f : part[(8) + 2])), "f"(((kf == 0) ? 0.0f : part[(8) + 3])));
            }
            #pragma unroll
            for (int m_7 = 0; m_7 < 3; m_7++) {
                float scale_2 = ring_f32[(slot_2 * 32896 + 12288) / 4 + m_7 * 2 + warp / 4];
                float first = scale_2;
                float second = scale_2;
                float _fma_14 = __fmaf_rn(part[m_7 * 4], first, total[m_7 * 4]);
                total[m_7 * 4] = _fma_14;
                float _fma_15 = __fmaf_rn(part[m_7 * 4 + 1], second, total[m_7 * 4 + 1]);
                total[m_7 * 4 + 1] = _fma_15;
                float _fma_16 = __fmaf_rn(part[m_7 * 4 + 2], first, total[m_7 * 4 + 2]);
                total[m_7 * 4 + 2] = _fma_16;
                float _fma_17 = __fmaf_rn(part[m_7 * 4 + 3], second, total[m_7 * 4 + 3]);
                total[m_7 * 4 + 3] = _fma_17;
            }
            float part_5[12];
            unsigned int pair_6_1[4];
            unsigned int b_7[2];
            #pragma unroll
            for (int kf_1 = 0; kf_1 < 2; kf_1++) {
                int k_tile_1 = warp * 2 + kf_1;
                int lane_pair_3 = lane % 4;
                int base_6 = 512 + lane / 4 % 4 * 128 + (k_tile_1 * 16 + lane_pair_3 * 2) / 2;
                unsigned int _act_words_reg_8[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_8[_lr] = _smem_ptr[(base_6) + _lr];
                }
                unsigned int _act_words_reg_9[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_9[_lr] = _smem_ptr[(base_6 + 4) + _lr];
                }
                b_7[0] = _act_words_reg_8[0];
                b_7[1] = _act_words_reg_9[0];
                unsigned long long _ring_words_reg_39[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_39[_lr] = _smem_ptr[((slot_2 * 32896 + 12352) / 8 + k_tile_1 * 32 + lane) + _lr];
                }
                unsigned int a_17[4];
                uint16_t _mov_b64_unpack_u16x4_140;
                uint16_t _mov_b64_unpack_u16x4_141;
                uint16_t _mov_b64_unpack_u16x4_142;
                uint16_t _mov_b64_unpack_u16x4_143;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_140), "=h"(_mov_b64_unpack_u16x4_141), "=h"(_mov_b64_unpack_u16x4_142), "=h"(_mov_b64_unpack_u16x4_143) : "l"(_ring_words_reg_39[0]));
                uint32_t _bf16x2_from_e4m3x2_158;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_158) : "h"(_mov_b64_unpack_u16x4_140));
                a_17[0] = _bf16x2_from_e4m3x2_158;
                uint32_t _bf16x2_from_e4m3x2_159;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_159) : "h"(_mov_b64_unpack_u16x4_141));
                a_17[1] = _bf16x2_from_e4m3x2_159;
                uint32_t _bf16x2_from_e4m3x2_160;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_160) : "h"(_mov_b64_unpack_u16x4_142));
                a_17[2] = _bf16x2_from_e4m3x2_160;
                uint32_t _bf16x2_from_e4m3x2_161;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_161) : "h"(_mov_b64_unpack_u16x4_143));
                a_17[3] = _bf16x2_from_e4m3x2_161;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_5[0]), "=f"(part_5[1]), "=f"(part_5[2]), "=f"(part_5[3])
                    : "r"(a_17[0]), "r"(a_17[1]), "r"(a_17[2]), "r"(a_17[3]), "r"(b_7[0]), "r"(b_7[1]), "f"(((kf_1 == 0) ? 0.0f : part_5[0])), "f"(((kf_1 == 0) ? 0.0f : part_5[1])), "f"(((kf_1 == 0) ? 0.0f : part_5[2])), "f"(((kf_1 == 0) ? 0.0f : part_5[3])));
                unsigned long long _ring_words_reg_40[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_40[_lr] = _smem_ptr[((slot_2 * 32896 + 12352) / 8 + (16 + k_tile_1) * 32 + lane) + _lr];
                }
                unsigned int a_0_3[4];
                uint16_t _mov_b64_unpack_u16x4_144;
                uint16_t _mov_b64_unpack_u16x4_145;
                uint16_t _mov_b64_unpack_u16x4_146;
                uint16_t _mov_b64_unpack_u16x4_147;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_144), "=h"(_mov_b64_unpack_u16x4_145), "=h"(_mov_b64_unpack_u16x4_146), "=h"(_mov_b64_unpack_u16x4_147) : "l"(_ring_words_reg_40[0]));
                uint32_t _bf16x2_from_e4m3x2_162;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_162) : "h"(_mov_b64_unpack_u16x4_144));
                a_0_3[0] = _bf16x2_from_e4m3x2_162;
                uint32_t _bf16x2_from_e4m3x2_163;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_163) : "h"(_mov_b64_unpack_u16x4_145));
                a_0_3[1] = _bf16x2_from_e4m3x2_163;
                uint32_t _bf16x2_from_e4m3x2_164;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_164) : "h"(_mov_b64_unpack_u16x4_146));
                a_0_3[2] = _bf16x2_from_e4m3x2_164;
                uint32_t _bf16x2_from_e4m3x2_165;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_165) : "h"(_mov_b64_unpack_u16x4_147));
                a_0_3[3] = _bf16x2_from_e4m3x2_165;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_5[4]), "=f"(part_5[(4) + 1]), "=f"(part_5[(4) + 2]), "=f"(part_5[(4) + 3])
                    : "r"(a_0_3[0]), "r"(a_0_3[1]), "r"(a_0_3[2]), "r"(a_0_3[3]), "r"(b_7[0]), "r"(b_7[1]), "f"(((kf_1 == 0) ? 0.0f : part_5[4])), "f"(((kf_1 == 0) ? 0.0f : part_5[(4) + 1])), "f"(((kf_1 == 0) ? 0.0f : part_5[(4) + 2])), "f"(((kf_1 == 0) ? 0.0f : part_5[(4) + 3])));
                unsigned long long _ring_words_reg_41[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_41[_lr] = _smem_ptr[((slot_2 * 32896 + 12352) / 8 + (32 + k_tile_1) * 32 + lane) + _lr];
                }
                unsigned int a_1_3[4];
                uint16_t _mov_b64_unpack_u16x4_148;
                uint16_t _mov_b64_unpack_u16x4_149;
                uint16_t _mov_b64_unpack_u16x4_150;
                uint16_t _mov_b64_unpack_u16x4_151;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_148), "=h"(_mov_b64_unpack_u16x4_149), "=h"(_mov_b64_unpack_u16x4_150), "=h"(_mov_b64_unpack_u16x4_151) : "l"(_ring_words_reg_41[0]));
                uint32_t _bf16x2_from_e4m3x2_166;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_166) : "h"(_mov_b64_unpack_u16x4_148));
                a_1_3[0] = _bf16x2_from_e4m3x2_166;
                uint32_t _bf16x2_from_e4m3x2_167;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_167) : "h"(_mov_b64_unpack_u16x4_149));
                a_1_3[1] = _bf16x2_from_e4m3x2_167;
                uint32_t _bf16x2_from_e4m3x2_168;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_168) : "h"(_mov_b64_unpack_u16x4_150));
                a_1_3[2] = _bf16x2_from_e4m3x2_168;
                uint32_t _bf16x2_from_e4m3x2_169;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_169) : "h"(_mov_b64_unpack_u16x4_151));
                a_1_3[3] = _bf16x2_from_e4m3x2_169;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_5[8]), "=f"(part_5[(8) + 1]), "=f"(part_5[(8) + 2]), "=f"(part_5[(8) + 3])
                    : "r"(a_1_3[0]), "r"(a_1_3[1]), "r"(a_1_3[2]), "r"(a_1_3[3]), "r"(b_7[0]), "r"(b_7[1]), "f"(((kf_1 == 0) ? 0.0f : part_5[8])), "f"(((kf_1 == 0) ? 0.0f : part_5[(8) + 1])), "f"(((kf_1 == 0) ? 0.0f : part_5[(8) + 2])), "f"(((kf_1 == 0) ? 0.0f : part_5[(8) + 3])));
            }
            #pragma unroll
            for (int m_8 = 0; m_8 < 3; m_8++) {
                float scale_3 = ring_f32[(slot_2 * 32896 + 12352 + 12288) / 4 + m_8 * 2 + warp / 4];
                float first_1 = scale_3;
                float second_1 = scale_3;
                float _fma_18 = __fmaf_rn(part_5[m_8 * 4], first_1, total[m_8 * 4]);
                total[m_8 * 4] = _fma_18;
                float _fma_19 = __fmaf_rn(part_5[m_8 * 4 + 1], second_1, total[m_8 * 4 + 1]);
                total[m_8 * 4 + 1] = _fma_19;
                float _fma_20 = __fmaf_rn(part_5[m_8 * 4 + 2], first_1, total[m_8 * 4 + 2]);
                total[m_8 * 4 + 2] = _fma_20;
                float _fma_21 = __fmaf_rn(part_5[m_8 * 4 + 3], second_1, total[m_8 * 4 + 3]);
                total[m_8 * 4 + 3] = _fma_21;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_2) * 8);
            int sequence_8 = first_down + 1;
            int slot_9 = sequence_8 % 4;
            mbarrier_wait(ring_full_addr + (slot_9) * 8, sequence_8 / 4 % 2);
            float part_10[12];
            unsigned int pair_11_1[4];
            unsigned int b_12[2];
            #pragma unroll
            for (int kf_2 = 0; kf_2 < 2; kf_2++) {
                int k_tile_2 = warp * 2 + kf_2;
                int lane_pair_4 = lane % 4;
                int base_7 = 1024 + lane / 4 % 4 * 128 + (k_tile_2 * 16 + lane_pair_4 * 2) / 2;
                unsigned int _act_words_reg_10[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_10[_lr] = _smem_ptr[(base_7) + _lr];
                }
                unsigned int _act_words_reg_11[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_11[_lr] = _smem_ptr[(base_7 + 4) + _lr];
                }
                b_12[0] = _act_words_reg_10[0];
                b_12[1] = _act_words_reg_11[0];
                unsigned long long _ring_words_reg_42[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_42[_lr] = _smem_ptr[(slot_9 * 32896 / 8 + k_tile_2 * 32 + lane) + _lr];
                }
                unsigned int a_18[4];
                uint16_t _mov_b64_unpack_u16x4_152;
                uint16_t _mov_b64_unpack_u16x4_153;
                uint16_t _mov_b64_unpack_u16x4_154;
                uint16_t _mov_b64_unpack_u16x4_155;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_152), "=h"(_mov_b64_unpack_u16x4_153), "=h"(_mov_b64_unpack_u16x4_154), "=h"(_mov_b64_unpack_u16x4_155) : "l"(_ring_words_reg_42[0]));
                uint32_t _bf16x2_from_e4m3x2_170;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_170) : "h"(_mov_b64_unpack_u16x4_152));
                a_18[0] = _bf16x2_from_e4m3x2_170;
                uint32_t _bf16x2_from_e4m3x2_171;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_171) : "h"(_mov_b64_unpack_u16x4_153));
                a_18[1] = _bf16x2_from_e4m3x2_171;
                uint32_t _bf16x2_from_e4m3x2_172;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_172) : "h"(_mov_b64_unpack_u16x4_154));
                a_18[2] = _bf16x2_from_e4m3x2_172;
                uint32_t _bf16x2_from_e4m3x2_173;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_173) : "h"(_mov_b64_unpack_u16x4_155));
                a_18[3] = _bf16x2_from_e4m3x2_173;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_10[0]), "=f"(part_10[1]), "=f"(part_10[2]), "=f"(part_10[3])
                    : "r"(a_18[0]), "r"(a_18[1]), "r"(a_18[2]), "r"(a_18[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(((kf_2 == 0) ? 0.0f : part_10[0])), "f"(((kf_2 == 0) ? 0.0f : part_10[1])), "f"(((kf_2 == 0) ? 0.0f : part_10[2])), "f"(((kf_2 == 0) ? 0.0f : part_10[3])));
                unsigned long long _ring_words_reg_43[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_43[_lr] = _smem_ptr[(slot_9 * 32896 / 8 + (16 + k_tile_2) * 32 + lane) + _lr];
                }
                unsigned int a_0_4[4];
                uint16_t _mov_b64_unpack_u16x4_156;
                uint16_t _mov_b64_unpack_u16x4_157;
                uint16_t _mov_b64_unpack_u16x4_158;
                uint16_t _mov_b64_unpack_u16x4_159;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_156), "=h"(_mov_b64_unpack_u16x4_157), "=h"(_mov_b64_unpack_u16x4_158), "=h"(_mov_b64_unpack_u16x4_159) : "l"(_ring_words_reg_43[0]));
                uint32_t _bf16x2_from_e4m3x2_174;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_174) : "h"(_mov_b64_unpack_u16x4_156));
                a_0_4[0] = _bf16x2_from_e4m3x2_174;
                uint32_t _bf16x2_from_e4m3x2_175;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_175) : "h"(_mov_b64_unpack_u16x4_157));
                a_0_4[1] = _bf16x2_from_e4m3x2_175;
                uint32_t _bf16x2_from_e4m3x2_176;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_176) : "h"(_mov_b64_unpack_u16x4_158));
                a_0_4[2] = _bf16x2_from_e4m3x2_176;
                uint32_t _bf16x2_from_e4m3x2_177;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_177) : "h"(_mov_b64_unpack_u16x4_159));
                a_0_4[3] = _bf16x2_from_e4m3x2_177;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_10[4]), "=f"(part_10[(4) + 1]), "=f"(part_10[(4) + 2]), "=f"(part_10[(4) + 3])
                    : "r"(a_0_4[0]), "r"(a_0_4[1]), "r"(a_0_4[2]), "r"(a_0_4[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(((kf_2 == 0) ? 0.0f : part_10[4])), "f"(((kf_2 == 0) ? 0.0f : part_10[(4) + 1])), "f"(((kf_2 == 0) ? 0.0f : part_10[(4) + 2])), "f"(((kf_2 == 0) ? 0.0f : part_10[(4) + 3])));
                unsigned long long _ring_words_reg_44[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_44[_lr] = _smem_ptr[(slot_9 * 32896 / 8 + (32 + k_tile_2) * 32 + lane) + _lr];
                }
                unsigned int a_1_4[4];
                uint16_t _mov_b64_unpack_u16x4_160;
                uint16_t _mov_b64_unpack_u16x4_161;
                uint16_t _mov_b64_unpack_u16x4_162;
                uint16_t _mov_b64_unpack_u16x4_163;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_160), "=h"(_mov_b64_unpack_u16x4_161), "=h"(_mov_b64_unpack_u16x4_162), "=h"(_mov_b64_unpack_u16x4_163) : "l"(_ring_words_reg_44[0]));
                uint32_t _bf16x2_from_e4m3x2_178;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_178) : "h"(_mov_b64_unpack_u16x4_160));
                a_1_4[0] = _bf16x2_from_e4m3x2_178;
                uint32_t _bf16x2_from_e4m3x2_179;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_179) : "h"(_mov_b64_unpack_u16x4_161));
                a_1_4[1] = _bf16x2_from_e4m3x2_179;
                uint32_t _bf16x2_from_e4m3x2_180;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_180) : "h"(_mov_b64_unpack_u16x4_162));
                a_1_4[2] = _bf16x2_from_e4m3x2_180;
                uint32_t _bf16x2_from_e4m3x2_181;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_181) : "h"(_mov_b64_unpack_u16x4_163));
                a_1_4[3] = _bf16x2_from_e4m3x2_181;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_10[8]), "=f"(part_10[(8) + 1]), "=f"(part_10[(8) + 2]), "=f"(part_10[(8) + 3])
                    : "r"(a_1_4[0]), "r"(a_1_4[1]), "r"(a_1_4[2]), "r"(a_1_4[3]), "r"(b_12[0]), "r"(b_12[1]), "f"(((kf_2 == 0) ? 0.0f : part_10[8])), "f"(((kf_2 == 0) ? 0.0f : part_10[(8) + 1])), "f"(((kf_2 == 0) ? 0.0f : part_10[(8) + 2])), "f"(((kf_2 == 0) ? 0.0f : part_10[(8) + 3])));
            }
            #pragma unroll
            for (int m_9 = 0; m_9 < 3; m_9++) {
                float scale_4 = ring_f32[(slot_9 * 32896 + 12288) / 4 + m_9 * 2 + warp / 4];
                float first_2 = scale_4;
                float second_2 = scale_4;
                float _fma_22 = __fmaf_rn(part_10[m_9 * 4], first_2, total[m_9 * 4]);
                total[m_9 * 4] = _fma_22;
                float _fma_23 = __fmaf_rn(part_10[m_9 * 4 + 1], second_2, total[m_9 * 4 + 1]);
                total[m_9 * 4 + 1] = _fma_23;
                float _fma_24 = __fmaf_rn(part_10[m_9 * 4 + 2], first_2, total[m_9 * 4 + 2]);
                total[m_9 * 4 + 2] = _fma_24;
                float _fma_25 = __fmaf_rn(part_10[m_9 * 4 + 3], second_2, total[m_9 * 4 + 3]);
                total[m_9 * 4 + 3] = _fma_25;
            }
            float part_13[12];
            unsigned int pair_14_1[4];
            unsigned int b_15[2];
            #pragma unroll
            for (int kf_3 = 0; kf_3 < 2; kf_3++) {
                int k_tile_3 = warp * 2 + kf_3;
                int lane_pair_5 = lane % 4;
                int base_8 = 1536 + lane / 4 % 4 * 128 + (k_tile_3 * 16 + lane_pair_5 * 2) / 2;
                unsigned int _act_words_reg_12[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_12[_lr] = _smem_ptr[(base_8) + _lr];
                }
                unsigned int _act_words_reg_13[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_13[_lr] = _smem_ptr[(base_8 + 4) + _lr];
                }
                b_15[0] = _act_words_reg_12[0];
                b_15[1] = _act_words_reg_13[0];
                unsigned long long _ring_words_reg_45[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_45[_lr] = _smem_ptr[((slot_9 * 32896 + 12352) / 8 + k_tile_3 * 32 + lane) + _lr];
                }
                unsigned int a_19[4];
                uint16_t _mov_b64_unpack_u16x4_164;
                uint16_t _mov_b64_unpack_u16x4_165;
                uint16_t _mov_b64_unpack_u16x4_166;
                uint16_t _mov_b64_unpack_u16x4_167;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_164), "=h"(_mov_b64_unpack_u16x4_165), "=h"(_mov_b64_unpack_u16x4_166), "=h"(_mov_b64_unpack_u16x4_167) : "l"(_ring_words_reg_45[0]));
                uint32_t _bf16x2_from_e4m3x2_182;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_182) : "h"(_mov_b64_unpack_u16x4_164));
                a_19[0] = _bf16x2_from_e4m3x2_182;
                uint32_t _bf16x2_from_e4m3x2_183;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_183) : "h"(_mov_b64_unpack_u16x4_165));
                a_19[1] = _bf16x2_from_e4m3x2_183;
                uint32_t _bf16x2_from_e4m3x2_184;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_184) : "h"(_mov_b64_unpack_u16x4_166));
                a_19[2] = _bf16x2_from_e4m3x2_184;
                uint32_t _bf16x2_from_e4m3x2_185;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_185) : "h"(_mov_b64_unpack_u16x4_167));
                a_19[3] = _bf16x2_from_e4m3x2_185;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_13[0]), "=f"(part_13[1]), "=f"(part_13[2]), "=f"(part_13[3])
                    : "r"(a_19[0]), "r"(a_19[1]), "r"(a_19[2]), "r"(a_19[3]), "r"(b_15[0]), "r"(b_15[1]), "f"(((kf_3 == 0) ? 0.0f : part_13[0])), "f"(((kf_3 == 0) ? 0.0f : part_13[1])), "f"(((kf_3 == 0) ? 0.0f : part_13[2])), "f"(((kf_3 == 0) ? 0.0f : part_13[3])));
                unsigned long long _ring_words_reg_46[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_46[_lr] = _smem_ptr[((slot_9 * 32896 + 12352) / 8 + (16 + k_tile_3) * 32 + lane) + _lr];
                }
                unsigned int a_0_5[4];
                uint16_t _mov_b64_unpack_u16x4_168;
                uint16_t _mov_b64_unpack_u16x4_169;
                uint16_t _mov_b64_unpack_u16x4_170;
                uint16_t _mov_b64_unpack_u16x4_171;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_168), "=h"(_mov_b64_unpack_u16x4_169), "=h"(_mov_b64_unpack_u16x4_170), "=h"(_mov_b64_unpack_u16x4_171) : "l"(_ring_words_reg_46[0]));
                uint32_t _bf16x2_from_e4m3x2_186;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_186) : "h"(_mov_b64_unpack_u16x4_168));
                a_0_5[0] = _bf16x2_from_e4m3x2_186;
                uint32_t _bf16x2_from_e4m3x2_187;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_187) : "h"(_mov_b64_unpack_u16x4_169));
                a_0_5[1] = _bf16x2_from_e4m3x2_187;
                uint32_t _bf16x2_from_e4m3x2_188;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_188) : "h"(_mov_b64_unpack_u16x4_170));
                a_0_5[2] = _bf16x2_from_e4m3x2_188;
                uint32_t _bf16x2_from_e4m3x2_189;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_189) : "h"(_mov_b64_unpack_u16x4_171));
                a_0_5[3] = _bf16x2_from_e4m3x2_189;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_13[4]), "=f"(part_13[(4) + 1]), "=f"(part_13[(4) + 2]), "=f"(part_13[(4) + 3])
                    : "r"(a_0_5[0]), "r"(a_0_5[1]), "r"(a_0_5[2]), "r"(a_0_5[3]), "r"(b_15[0]), "r"(b_15[1]), "f"(((kf_3 == 0) ? 0.0f : part_13[4])), "f"(((kf_3 == 0) ? 0.0f : part_13[(4) + 1])), "f"(((kf_3 == 0) ? 0.0f : part_13[(4) + 2])), "f"(((kf_3 == 0) ? 0.0f : part_13[(4) + 3])));
                unsigned long long _ring_words_reg_47[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_47[_lr] = _smem_ptr[((slot_9 * 32896 + 12352) / 8 + (32 + k_tile_3) * 32 + lane) + _lr];
                }
                unsigned int a_1_5[4];
                uint16_t _mov_b64_unpack_u16x4_172;
                uint16_t _mov_b64_unpack_u16x4_173;
                uint16_t _mov_b64_unpack_u16x4_174;
                uint16_t _mov_b64_unpack_u16x4_175;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_172), "=h"(_mov_b64_unpack_u16x4_173), "=h"(_mov_b64_unpack_u16x4_174), "=h"(_mov_b64_unpack_u16x4_175) : "l"(_ring_words_reg_47[0]));
                uint32_t _bf16x2_from_e4m3x2_190;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_190) : "h"(_mov_b64_unpack_u16x4_172));
                a_1_5[0] = _bf16x2_from_e4m3x2_190;
                uint32_t _bf16x2_from_e4m3x2_191;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_191) : "h"(_mov_b64_unpack_u16x4_173));
                a_1_5[1] = _bf16x2_from_e4m3x2_191;
                uint32_t _bf16x2_from_e4m3x2_192;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_192) : "h"(_mov_b64_unpack_u16x4_174));
                a_1_5[2] = _bf16x2_from_e4m3x2_192;
                uint32_t _bf16x2_from_e4m3x2_193;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_193) : "h"(_mov_b64_unpack_u16x4_175));
                a_1_5[3] = _bf16x2_from_e4m3x2_193;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_13[8]), "=f"(part_13[(8) + 1]), "=f"(part_13[(8) + 2]), "=f"(part_13[(8) + 3])
                    : "r"(a_1_5[0]), "r"(a_1_5[1]), "r"(a_1_5[2]), "r"(a_1_5[3]), "r"(b_15[0]), "r"(b_15[1]), "f"(((kf_3 == 0) ? 0.0f : part_13[8])), "f"(((kf_3 == 0) ? 0.0f : part_13[(8) + 1])), "f"(((kf_3 == 0) ? 0.0f : part_13[(8) + 2])), "f"(((kf_3 == 0) ? 0.0f : part_13[(8) + 3])));
            }
            #pragma unroll
            for (int m_10 = 0; m_10 < 3; m_10++) {
                float scale_5 = ring_f32[(slot_9 * 32896 + 12352 + 12288) / 4 + m_10 * 2 + warp / 4];
                float first_3 = scale_5;
                float second_3 = scale_5;
                float _fma_26 = __fmaf_rn(part_13[m_10 * 4], first_3, total[m_10 * 4]);
                total[m_10 * 4] = _fma_26;
                float _fma_27 = __fmaf_rn(part_13[m_10 * 4 + 1], second_3, total[m_10 * 4 + 1]);
                total[m_10 * 4 + 1] = _fma_27;
                float _fma_28 = __fmaf_rn(part_13[m_10 * 4 + 2], first_3, total[m_10 * 4 + 2]);
                total[m_10 * 4 + 2] = _fma_28;
                float _fma_29 = __fmaf_rn(part_13[m_10 * 4 + 3], second_3, total[m_10 * 4 + 3]);
                total[m_10 * 4 + 3] = _fma_29;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_9) * 8);
            int sequence_16 = first_down + 2;
            int slot_17 = sequence_16 % 4;
            mbarrier_wait(ring_full_addr + (slot_17) * 8, sequence_16 / 4 % 2);
            float part_18[12];
            unsigned int pair_19[4];
            unsigned int b_20[2];
            #pragma unroll
            for (int kf_4 = 0; kf_4 < 2; kf_4++) {
                int k_tile_4 = warp * 2 + kf_4;
                int lane_pair_6 = lane % 4;
                int base_9 = 2048 + lane / 4 % 4 * 128 + (k_tile_4 * 16 + lane_pair_6 * 2) / 2;
                unsigned int _act_words_reg_14[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_14[_lr] = _smem_ptr[(base_9) + _lr];
                }
                unsigned int _act_words_reg_15[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_15[_lr] = _smem_ptr[(base_9 + 4) + _lr];
                }
                b_20[0] = _act_words_reg_14[0];
                b_20[1] = _act_words_reg_15[0];
                unsigned long long _ring_words_reg_48[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_48[_lr] = _smem_ptr[(slot_17 * 32896 / 8 + k_tile_4 * 32 + lane) + _lr];
                }
                unsigned int a_20[4];
                uint16_t _mov_b64_unpack_u16x4_176;
                uint16_t _mov_b64_unpack_u16x4_177;
                uint16_t _mov_b64_unpack_u16x4_178;
                uint16_t _mov_b64_unpack_u16x4_179;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_176), "=h"(_mov_b64_unpack_u16x4_177), "=h"(_mov_b64_unpack_u16x4_178), "=h"(_mov_b64_unpack_u16x4_179) : "l"(_ring_words_reg_48[0]));
                uint32_t _bf16x2_from_e4m3x2_194;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_194) : "h"(_mov_b64_unpack_u16x4_176));
                a_20[0] = _bf16x2_from_e4m3x2_194;
                uint32_t _bf16x2_from_e4m3x2_195;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_195) : "h"(_mov_b64_unpack_u16x4_177));
                a_20[1] = _bf16x2_from_e4m3x2_195;
                uint32_t _bf16x2_from_e4m3x2_196;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_196) : "h"(_mov_b64_unpack_u16x4_178));
                a_20[2] = _bf16x2_from_e4m3x2_196;
                uint32_t _bf16x2_from_e4m3x2_197;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_197) : "h"(_mov_b64_unpack_u16x4_179));
                a_20[3] = _bf16x2_from_e4m3x2_197;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_18[0]), "=f"(part_18[1]), "=f"(part_18[2]), "=f"(part_18[3])
                    : "r"(a_20[0]), "r"(a_20[1]), "r"(a_20[2]), "r"(a_20[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(((kf_4 == 0) ? 0.0f : part_18[0])), "f"(((kf_4 == 0) ? 0.0f : part_18[1])), "f"(((kf_4 == 0) ? 0.0f : part_18[2])), "f"(((kf_4 == 0) ? 0.0f : part_18[3])));
                unsigned long long _ring_words_reg_49[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_49[_lr] = _smem_ptr[(slot_17 * 32896 / 8 + (16 + k_tile_4) * 32 + lane) + _lr];
                }
                unsigned int a_0_6[4];
                uint16_t _mov_b64_unpack_u16x4_180;
                uint16_t _mov_b64_unpack_u16x4_181;
                uint16_t _mov_b64_unpack_u16x4_182;
                uint16_t _mov_b64_unpack_u16x4_183;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_180), "=h"(_mov_b64_unpack_u16x4_181), "=h"(_mov_b64_unpack_u16x4_182), "=h"(_mov_b64_unpack_u16x4_183) : "l"(_ring_words_reg_49[0]));
                uint32_t _bf16x2_from_e4m3x2_198;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_198) : "h"(_mov_b64_unpack_u16x4_180));
                a_0_6[0] = _bf16x2_from_e4m3x2_198;
                uint32_t _bf16x2_from_e4m3x2_199;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_199) : "h"(_mov_b64_unpack_u16x4_181));
                a_0_6[1] = _bf16x2_from_e4m3x2_199;
                uint32_t _bf16x2_from_e4m3x2_200;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_200) : "h"(_mov_b64_unpack_u16x4_182));
                a_0_6[2] = _bf16x2_from_e4m3x2_200;
                uint32_t _bf16x2_from_e4m3x2_201;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_201) : "h"(_mov_b64_unpack_u16x4_183));
                a_0_6[3] = _bf16x2_from_e4m3x2_201;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_18[4]), "=f"(part_18[(4) + 1]), "=f"(part_18[(4) + 2]), "=f"(part_18[(4) + 3])
                    : "r"(a_0_6[0]), "r"(a_0_6[1]), "r"(a_0_6[2]), "r"(a_0_6[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(((kf_4 == 0) ? 0.0f : part_18[4])), "f"(((kf_4 == 0) ? 0.0f : part_18[(4) + 1])), "f"(((kf_4 == 0) ? 0.0f : part_18[(4) + 2])), "f"(((kf_4 == 0) ? 0.0f : part_18[(4) + 3])));
                unsigned long long _ring_words_reg_50[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_50[_lr] = _smem_ptr[(slot_17 * 32896 / 8 + (32 + k_tile_4) * 32 + lane) + _lr];
                }
                unsigned int a_1_6[4];
                uint16_t _mov_b64_unpack_u16x4_184;
                uint16_t _mov_b64_unpack_u16x4_185;
                uint16_t _mov_b64_unpack_u16x4_186;
                uint16_t _mov_b64_unpack_u16x4_187;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_184), "=h"(_mov_b64_unpack_u16x4_185), "=h"(_mov_b64_unpack_u16x4_186), "=h"(_mov_b64_unpack_u16x4_187) : "l"(_ring_words_reg_50[0]));
                uint32_t _bf16x2_from_e4m3x2_202;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_202) : "h"(_mov_b64_unpack_u16x4_184));
                a_1_6[0] = _bf16x2_from_e4m3x2_202;
                uint32_t _bf16x2_from_e4m3x2_203;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_203) : "h"(_mov_b64_unpack_u16x4_185));
                a_1_6[1] = _bf16x2_from_e4m3x2_203;
                uint32_t _bf16x2_from_e4m3x2_204;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_204) : "h"(_mov_b64_unpack_u16x4_186));
                a_1_6[2] = _bf16x2_from_e4m3x2_204;
                uint32_t _bf16x2_from_e4m3x2_205;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_205) : "h"(_mov_b64_unpack_u16x4_187));
                a_1_6[3] = _bf16x2_from_e4m3x2_205;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_18[8]), "=f"(part_18[(8) + 1]), "=f"(part_18[(8) + 2]), "=f"(part_18[(8) + 3])
                    : "r"(a_1_6[0]), "r"(a_1_6[1]), "r"(a_1_6[2]), "r"(a_1_6[3]), "r"(b_20[0]), "r"(b_20[1]), "f"(((kf_4 == 0) ? 0.0f : part_18[8])), "f"(((kf_4 == 0) ? 0.0f : part_18[(8) + 1])), "f"(((kf_4 == 0) ? 0.0f : part_18[(8) + 2])), "f"(((kf_4 == 0) ? 0.0f : part_18[(8) + 3])));
            }
            #pragma unroll
            for (int m_11 = 0; m_11 < 3; m_11++) {
                float scale_6 = ring_f32[(slot_17 * 32896 + 12288) / 4 + m_11 * 2 + warp / 4];
                float first_4 = scale_6;
                float second_4 = scale_6;
                float _fma_30 = __fmaf_rn(part_18[m_11 * 4], first_4, total[m_11 * 4]);
                total[m_11 * 4] = _fma_30;
                float _fma_31 = __fmaf_rn(part_18[m_11 * 4 + 1], second_4, total[m_11 * 4 + 1]);
                total[m_11 * 4 + 1] = _fma_31;
                float _fma_32 = __fmaf_rn(part_18[m_11 * 4 + 2], first_4, total[m_11 * 4 + 2]);
                total[m_11 * 4 + 2] = _fma_32;
                float _fma_33 = __fmaf_rn(part_18[m_11 * 4 + 3], second_4, total[m_11 * 4 + 3]);
                total[m_11 * 4 + 3] = _fma_33;
            }
            float part_21[12];
            unsigned int pair_22[4];
            unsigned int b_23[2];
            #pragma unroll
            for (int kf_5 = 0; kf_5 < 2; kf_5++) {
                int k_tile_5 = warp * 2 + kf_5;
                int lane_pair_7 = lane % 4;
                int base_10 = 2560 + lane / 4 % 4 * 128 + (k_tile_5 * 16 + lane_pair_7 * 2) / 2;
                unsigned int _act_words_reg_16[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_16[_lr] = _smem_ptr[(base_10) + _lr];
                }
                unsigned int _act_words_reg_17[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_17[_lr] = _smem_ptr[(base_10 + 4) + _lr];
                }
                b_23[0] = _act_words_reg_16[0];
                b_23[1] = _act_words_reg_17[0];
                unsigned long long _ring_words_reg_51[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_51[_lr] = _smem_ptr[((slot_17 * 32896 + 12352) / 8 + k_tile_5 * 32 + lane) + _lr];
                }
                unsigned int a_21[4];
                uint16_t _mov_b64_unpack_u16x4_188;
                uint16_t _mov_b64_unpack_u16x4_189;
                uint16_t _mov_b64_unpack_u16x4_190;
                uint16_t _mov_b64_unpack_u16x4_191;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_188), "=h"(_mov_b64_unpack_u16x4_189), "=h"(_mov_b64_unpack_u16x4_190), "=h"(_mov_b64_unpack_u16x4_191) : "l"(_ring_words_reg_51[0]));
                uint32_t _bf16x2_from_e4m3x2_206;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_206) : "h"(_mov_b64_unpack_u16x4_188));
                a_21[0] = _bf16x2_from_e4m3x2_206;
                uint32_t _bf16x2_from_e4m3x2_207;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_207) : "h"(_mov_b64_unpack_u16x4_189));
                a_21[1] = _bf16x2_from_e4m3x2_207;
                uint32_t _bf16x2_from_e4m3x2_208;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_208) : "h"(_mov_b64_unpack_u16x4_190));
                a_21[2] = _bf16x2_from_e4m3x2_208;
                uint32_t _bf16x2_from_e4m3x2_209;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_209) : "h"(_mov_b64_unpack_u16x4_191));
                a_21[3] = _bf16x2_from_e4m3x2_209;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_21[0]), "=f"(part_21[1]), "=f"(part_21[2]), "=f"(part_21[3])
                    : "r"(a_21[0]), "r"(a_21[1]), "r"(a_21[2]), "r"(a_21[3]), "r"(b_23[0]), "r"(b_23[1]), "f"(((kf_5 == 0) ? 0.0f : part_21[0])), "f"(((kf_5 == 0) ? 0.0f : part_21[1])), "f"(((kf_5 == 0) ? 0.0f : part_21[2])), "f"(((kf_5 == 0) ? 0.0f : part_21[3])));
                unsigned long long _ring_words_reg_52[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_52[_lr] = _smem_ptr[((slot_17 * 32896 + 12352) / 8 + (16 + k_tile_5) * 32 + lane) + _lr];
                }
                unsigned int a_0_7[4];
                uint16_t _mov_b64_unpack_u16x4_192;
                uint16_t _mov_b64_unpack_u16x4_193;
                uint16_t _mov_b64_unpack_u16x4_194;
                uint16_t _mov_b64_unpack_u16x4_195;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_192), "=h"(_mov_b64_unpack_u16x4_193), "=h"(_mov_b64_unpack_u16x4_194), "=h"(_mov_b64_unpack_u16x4_195) : "l"(_ring_words_reg_52[0]));
                uint32_t _bf16x2_from_e4m3x2_210;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_210) : "h"(_mov_b64_unpack_u16x4_192));
                a_0_7[0] = _bf16x2_from_e4m3x2_210;
                uint32_t _bf16x2_from_e4m3x2_211;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_211) : "h"(_mov_b64_unpack_u16x4_193));
                a_0_7[1] = _bf16x2_from_e4m3x2_211;
                uint32_t _bf16x2_from_e4m3x2_212;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_212) : "h"(_mov_b64_unpack_u16x4_194));
                a_0_7[2] = _bf16x2_from_e4m3x2_212;
                uint32_t _bf16x2_from_e4m3x2_213;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_213) : "h"(_mov_b64_unpack_u16x4_195));
                a_0_7[3] = _bf16x2_from_e4m3x2_213;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_21[4]), "=f"(part_21[(4) + 1]), "=f"(part_21[(4) + 2]), "=f"(part_21[(4) + 3])
                    : "r"(a_0_7[0]), "r"(a_0_7[1]), "r"(a_0_7[2]), "r"(a_0_7[3]), "r"(b_23[0]), "r"(b_23[1]), "f"(((kf_5 == 0) ? 0.0f : part_21[4])), "f"(((kf_5 == 0) ? 0.0f : part_21[(4) + 1])), "f"(((kf_5 == 0) ? 0.0f : part_21[(4) + 2])), "f"(((kf_5 == 0) ? 0.0f : part_21[(4) + 3])));
                unsigned long long _ring_words_reg_53[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_53[_lr] = _smem_ptr[((slot_17 * 32896 + 12352) / 8 + (32 + k_tile_5) * 32 + lane) + _lr];
                }
                unsigned int a_1_7[4];
                uint16_t _mov_b64_unpack_u16x4_196;
                uint16_t _mov_b64_unpack_u16x4_197;
                uint16_t _mov_b64_unpack_u16x4_198;
                uint16_t _mov_b64_unpack_u16x4_199;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_196), "=h"(_mov_b64_unpack_u16x4_197), "=h"(_mov_b64_unpack_u16x4_198), "=h"(_mov_b64_unpack_u16x4_199) : "l"(_ring_words_reg_53[0]));
                uint32_t _bf16x2_from_e4m3x2_214;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_214) : "h"(_mov_b64_unpack_u16x4_196));
                a_1_7[0] = _bf16x2_from_e4m3x2_214;
                uint32_t _bf16x2_from_e4m3x2_215;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_215) : "h"(_mov_b64_unpack_u16x4_197));
                a_1_7[1] = _bf16x2_from_e4m3x2_215;
                uint32_t _bf16x2_from_e4m3x2_216;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_216) : "h"(_mov_b64_unpack_u16x4_198));
                a_1_7[2] = _bf16x2_from_e4m3x2_216;
                uint32_t _bf16x2_from_e4m3x2_217;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_217) : "h"(_mov_b64_unpack_u16x4_199));
                a_1_7[3] = _bf16x2_from_e4m3x2_217;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_21[8]), "=f"(part_21[(8) + 1]), "=f"(part_21[(8) + 2]), "=f"(part_21[(8) + 3])
                    : "r"(a_1_7[0]), "r"(a_1_7[1]), "r"(a_1_7[2]), "r"(a_1_7[3]), "r"(b_23[0]), "r"(b_23[1]), "f"(((kf_5 == 0) ? 0.0f : part_21[8])), "f"(((kf_5 == 0) ? 0.0f : part_21[(8) + 1])), "f"(((kf_5 == 0) ? 0.0f : part_21[(8) + 2])), "f"(((kf_5 == 0) ? 0.0f : part_21[(8) + 3])));
            }
            #pragma unroll
            for (int m_12 = 0; m_12 < 3; m_12++) {
                float scale_7 = ring_f32[(slot_17 * 32896 + 12352 + 12288) / 4 + m_12 * 2 + warp / 4];
                float first_5 = scale_7;
                float second_5 = scale_7;
                float _fma_34 = __fmaf_rn(part_21[m_12 * 4], first_5, total[m_12 * 4]);
                total[m_12 * 4] = _fma_34;
                float _fma_35 = __fmaf_rn(part_21[m_12 * 4 + 1], second_5, total[m_12 * 4 + 1]);
                total[m_12 * 4 + 1] = _fma_35;
                float _fma_36 = __fmaf_rn(part_21[m_12 * 4 + 2], first_5, total[m_12 * 4 + 2]);
                total[m_12 * 4 + 2] = _fma_36;
                float _fma_37 = __fmaf_rn(part_21[m_12 * 4 + 3], second_5, total[m_12 * 4 + 3]);
                total[m_12 * 4 + 3] = _fma_37;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_17) * 8);
            int sequence_24 = first_down + 3;
            int slot_25 = sequence_24 % 4;
            mbarrier_wait(ring_full_addr + (slot_25) * 8, sequence_24 / 4 % 2);
            float part_26[12];
            unsigned int pair_27[4];
            unsigned int b_28[2];
            #pragma unroll
            for (int kf_6 = 0; kf_6 < 2; kf_6++) {
                int k_tile_6 = warp * 2 + kf_6;
                int lane_pair_8 = lane % 4;
                int base_11 = 3072 + lane / 4 % 4 * 128 + (k_tile_6 * 16 + lane_pair_8 * 2) / 2;
                unsigned int _act_words_reg_18[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_18[_lr] = _smem_ptr[(base_11) + _lr];
                }
                unsigned int _act_words_reg_19[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_19[_lr] = _smem_ptr[(base_11 + 4) + _lr];
                }
                b_28[0] = _act_words_reg_18[0];
                b_28[1] = _act_words_reg_19[0];
                unsigned long long _ring_words_reg_54[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_54[_lr] = _smem_ptr[(slot_25 * 32896 / 8 + k_tile_6 * 32 + lane) + _lr];
                }
                unsigned int a_22[4];
                uint16_t _mov_b64_unpack_u16x4_200;
                uint16_t _mov_b64_unpack_u16x4_201;
                uint16_t _mov_b64_unpack_u16x4_202;
                uint16_t _mov_b64_unpack_u16x4_203;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_200), "=h"(_mov_b64_unpack_u16x4_201), "=h"(_mov_b64_unpack_u16x4_202), "=h"(_mov_b64_unpack_u16x4_203) : "l"(_ring_words_reg_54[0]));
                uint32_t _bf16x2_from_e4m3x2_218;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_218) : "h"(_mov_b64_unpack_u16x4_200));
                a_22[0] = _bf16x2_from_e4m3x2_218;
                uint32_t _bf16x2_from_e4m3x2_219;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_219) : "h"(_mov_b64_unpack_u16x4_201));
                a_22[1] = _bf16x2_from_e4m3x2_219;
                uint32_t _bf16x2_from_e4m3x2_220;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_220) : "h"(_mov_b64_unpack_u16x4_202));
                a_22[2] = _bf16x2_from_e4m3x2_220;
                uint32_t _bf16x2_from_e4m3x2_221;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_221) : "h"(_mov_b64_unpack_u16x4_203));
                a_22[3] = _bf16x2_from_e4m3x2_221;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_26[0]), "=f"(part_26[1]), "=f"(part_26[2]), "=f"(part_26[3])
                    : "r"(a_22[0]), "r"(a_22[1]), "r"(a_22[2]), "r"(a_22[3]), "r"(b_28[0]), "r"(b_28[1]), "f"(((kf_6 == 0) ? 0.0f : part_26[0])), "f"(((kf_6 == 0) ? 0.0f : part_26[1])), "f"(((kf_6 == 0) ? 0.0f : part_26[2])), "f"(((kf_6 == 0) ? 0.0f : part_26[3])));
                unsigned long long _ring_words_reg_55[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_55[_lr] = _smem_ptr[(slot_25 * 32896 / 8 + (16 + k_tile_6) * 32 + lane) + _lr];
                }
                unsigned int a_0_8[4];
                uint16_t _mov_b64_unpack_u16x4_204;
                uint16_t _mov_b64_unpack_u16x4_205;
                uint16_t _mov_b64_unpack_u16x4_206;
                uint16_t _mov_b64_unpack_u16x4_207;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_204), "=h"(_mov_b64_unpack_u16x4_205), "=h"(_mov_b64_unpack_u16x4_206), "=h"(_mov_b64_unpack_u16x4_207) : "l"(_ring_words_reg_55[0]));
                uint32_t _bf16x2_from_e4m3x2_222;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_222) : "h"(_mov_b64_unpack_u16x4_204));
                a_0_8[0] = _bf16x2_from_e4m3x2_222;
                uint32_t _bf16x2_from_e4m3x2_223;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_223) : "h"(_mov_b64_unpack_u16x4_205));
                a_0_8[1] = _bf16x2_from_e4m3x2_223;
                uint32_t _bf16x2_from_e4m3x2_224;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_224) : "h"(_mov_b64_unpack_u16x4_206));
                a_0_8[2] = _bf16x2_from_e4m3x2_224;
                uint32_t _bf16x2_from_e4m3x2_225;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_225) : "h"(_mov_b64_unpack_u16x4_207));
                a_0_8[3] = _bf16x2_from_e4m3x2_225;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_26[4]), "=f"(part_26[(4) + 1]), "=f"(part_26[(4) + 2]), "=f"(part_26[(4) + 3])
                    : "r"(a_0_8[0]), "r"(a_0_8[1]), "r"(a_0_8[2]), "r"(a_0_8[3]), "r"(b_28[0]), "r"(b_28[1]), "f"(((kf_6 == 0) ? 0.0f : part_26[4])), "f"(((kf_6 == 0) ? 0.0f : part_26[(4) + 1])), "f"(((kf_6 == 0) ? 0.0f : part_26[(4) + 2])), "f"(((kf_6 == 0) ? 0.0f : part_26[(4) + 3])));
                unsigned long long _ring_words_reg_56[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_56[_lr] = _smem_ptr[(slot_25 * 32896 / 8 + (32 + k_tile_6) * 32 + lane) + _lr];
                }
                unsigned int a_1_8[4];
                uint16_t _mov_b64_unpack_u16x4_208;
                uint16_t _mov_b64_unpack_u16x4_209;
                uint16_t _mov_b64_unpack_u16x4_210;
                uint16_t _mov_b64_unpack_u16x4_211;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_208), "=h"(_mov_b64_unpack_u16x4_209), "=h"(_mov_b64_unpack_u16x4_210), "=h"(_mov_b64_unpack_u16x4_211) : "l"(_ring_words_reg_56[0]));
                uint32_t _bf16x2_from_e4m3x2_226;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_226) : "h"(_mov_b64_unpack_u16x4_208));
                a_1_8[0] = _bf16x2_from_e4m3x2_226;
                uint32_t _bf16x2_from_e4m3x2_227;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_227) : "h"(_mov_b64_unpack_u16x4_209));
                a_1_8[1] = _bf16x2_from_e4m3x2_227;
                uint32_t _bf16x2_from_e4m3x2_228;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_228) : "h"(_mov_b64_unpack_u16x4_210));
                a_1_8[2] = _bf16x2_from_e4m3x2_228;
                uint32_t _bf16x2_from_e4m3x2_229;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_229) : "h"(_mov_b64_unpack_u16x4_211));
                a_1_8[3] = _bf16x2_from_e4m3x2_229;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_26[8]), "=f"(part_26[(8) + 1]), "=f"(part_26[(8) + 2]), "=f"(part_26[(8) + 3])
                    : "r"(a_1_8[0]), "r"(a_1_8[1]), "r"(a_1_8[2]), "r"(a_1_8[3]), "r"(b_28[0]), "r"(b_28[1]), "f"(((kf_6 == 0) ? 0.0f : part_26[8])), "f"(((kf_6 == 0) ? 0.0f : part_26[(8) + 1])), "f"(((kf_6 == 0) ? 0.0f : part_26[(8) + 2])), "f"(((kf_6 == 0) ? 0.0f : part_26[(8) + 3])));
            }
            #pragma unroll
            for (int m_13 = 0; m_13 < 3; m_13++) {
                float scale_8 = ring_f32[(slot_25 * 32896 + 12288) / 4 + m_13 * 2 + warp / 4];
                float first_6 = scale_8;
                float second_6 = scale_8;
                float _fma_38 = __fmaf_rn(part_26[m_13 * 4], first_6, total[m_13 * 4]);
                total[m_13 * 4] = _fma_38;
                float _fma_39 = __fmaf_rn(part_26[m_13 * 4 + 1], second_6, total[m_13 * 4 + 1]);
                total[m_13 * 4 + 1] = _fma_39;
                float _fma_40 = __fmaf_rn(part_26[m_13 * 4 + 2], first_6, total[m_13 * 4 + 2]);
                total[m_13 * 4 + 2] = _fma_40;
                float _fma_41 = __fmaf_rn(part_26[m_13 * 4 + 3], second_6, total[m_13 * 4 + 3]);
                total[m_13 * 4 + 3] = _fma_41;
            }
            float part_29[12];
            unsigned int pair_30[4];
            unsigned int b_31[2];
            #pragma unroll
            for (int kf_7 = 0; kf_7 < 2; kf_7++) {
                int k_tile_7 = warp * 2 + kf_7;
                int lane_pair_9 = lane % 4;
                int base_12 = 3584 + lane / 4 % 4 * 128 + (k_tile_7 * 16 + lane_pair_9 * 2) / 2;
                unsigned int _act_words_reg_20[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_20[_lr] = _smem_ptr[(base_12) + _lr];
                }
                unsigned int _act_words_reg_21[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_21[_lr] = _smem_ptr[(base_12 + 4) + _lr];
                }
                b_31[0] = _act_words_reg_20[0];
                b_31[1] = _act_words_reg_21[0];
                unsigned long long _ring_words_reg_57[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_57[_lr] = _smem_ptr[((slot_25 * 32896 + 12352) / 8 + k_tile_7 * 32 + lane) + _lr];
                }
                unsigned int a_23[4];
                uint16_t _mov_b64_unpack_u16x4_212;
                uint16_t _mov_b64_unpack_u16x4_213;
                uint16_t _mov_b64_unpack_u16x4_214;
                uint16_t _mov_b64_unpack_u16x4_215;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_212), "=h"(_mov_b64_unpack_u16x4_213), "=h"(_mov_b64_unpack_u16x4_214), "=h"(_mov_b64_unpack_u16x4_215) : "l"(_ring_words_reg_57[0]));
                uint32_t _bf16x2_from_e4m3x2_230;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_230) : "h"(_mov_b64_unpack_u16x4_212));
                a_23[0] = _bf16x2_from_e4m3x2_230;
                uint32_t _bf16x2_from_e4m3x2_231;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_231) : "h"(_mov_b64_unpack_u16x4_213));
                a_23[1] = _bf16x2_from_e4m3x2_231;
                uint32_t _bf16x2_from_e4m3x2_232;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_232) : "h"(_mov_b64_unpack_u16x4_214));
                a_23[2] = _bf16x2_from_e4m3x2_232;
                uint32_t _bf16x2_from_e4m3x2_233;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_233) : "h"(_mov_b64_unpack_u16x4_215));
                a_23[3] = _bf16x2_from_e4m3x2_233;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_29[0]), "=f"(part_29[1]), "=f"(part_29[2]), "=f"(part_29[3])
                    : "r"(a_23[0]), "r"(a_23[1]), "r"(a_23[2]), "r"(a_23[3]), "r"(b_31[0]), "r"(b_31[1]), "f"(((kf_7 == 0) ? 0.0f : part_29[0])), "f"(((kf_7 == 0) ? 0.0f : part_29[1])), "f"(((kf_7 == 0) ? 0.0f : part_29[2])), "f"(((kf_7 == 0) ? 0.0f : part_29[3])));
                unsigned long long _ring_words_reg_58[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_58[_lr] = _smem_ptr[((slot_25 * 32896 + 12352) / 8 + (16 + k_tile_7) * 32 + lane) + _lr];
                }
                unsigned int a_0_9[4];
                uint16_t _mov_b64_unpack_u16x4_216;
                uint16_t _mov_b64_unpack_u16x4_217;
                uint16_t _mov_b64_unpack_u16x4_218;
                uint16_t _mov_b64_unpack_u16x4_219;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_216), "=h"(_mov_b64_unpack_u16x4_217), "=h"(_mov_b64_unpack_u16x4_218), "=h"(_mov_b64_unpack_u16x4_219) : "l"(_ring_words_reg_58[0]));
                uint32_t _bf16x2_from_e4m3x2_234;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_234) : "h"(_mov_b64_unpack_u16x4_216));
                a_0_9[0] = _bf16x2_from_e4m3x2_234;
                uint32_t _bf16x2_from_e4m3x2_235;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_235) : "h"(_mov_b64_unpack_u16x4_217));
                a_0_9[1] = _bf16x2_from_e4m3x2_235;
                uint32_t _bf16x2_from_e4m3x2_236;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_236) : "h"(_mov_b64_unpack_u16x4_218));
                a_0_9[2] = _bf16x2_from_e4m3x2_236;
                uint32_t _bf16x2_from_e4m3x2_237;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_237) : "h"(_mov_b64_unpack_u16x4_219));
                a_0_9[3] = _bf16x2_from_e4m3x2_237;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_29[4]), "=f"(part_29[(4) + 1]), "=f"(part_29[(4) + 2]), "=f"(part_29[(4) + 3])
                    : "r"(a_0_9[0]), "r"(a_0_9[1]), "r"(a_0_9[2]), "r"(a_0_9[3]), "r"(b_31[0]), "r"(b_31[1]), "f"(((kf_7 == 0) ? 0.0f : part_29[4])), "f"(((kf_7 == 0) ? 0.0f : part_29[(4) + 1])), "f"(((kf_7 == 0) ? 0.0f : part_29[(4) + 2])), "f"(((kf_7 == 0) ? 0.0f : part_29[(4) + 3])));
                unsigned long long _ring_words_reg_59[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_59[_lr] = _smem_ptr[((slot_25 * 32896 + 12352) / 8 + (32 + k_tile_7) * 32 + lane) + _lr];
                }
                unsigned int a_1_9[4];
                uint16_t _mov_b64_unpack_u16x4_220;
                uint16_t _mov_b64_unpack_u16x4_221;
                uint16_t _mov_b64_unpack_u16x4_222;
                uint16_t _mov_b64_unpack_u16x4_223;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_220), "=h"(_mov_b64_unpack_u16x4_221), "=h"(_mov_b64_unpack_u16x4_222), "=h"(_mov_b64_unpack_u16x4_223) : "l"(_ring_words_reg_59[0]));
                uint32_t _bf16x2_from_e4m3x2_238;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_238) : "h"(_mov_b64_unpack_u16x4_220));
                a_1_9[0] = _bf16x2_from_e4m3x2_238;
                uint32_t _bf16x2_from_e4m3x2_239;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_239) : "h"(_mov_b64_unpack_u16x4_221));
                a_1_9[1] = _bf16x2_from_e4m3x2_239;
                uint32_t _bf16x2_from_e4m3x2_240;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_240) : "h"(_mov_b64_unpack_u16x4_222));
                a_1_9[2] = _bf16x2_from_e4m3x2_240;
                uint32_t _bf16x2_from_e4m3x2_241;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_241) : "h"(_mov_b64_unpack_u16x4_223));
                a_1_9[3] = _bf16x2_from_e4m3x2_241;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_29[8]), "=f"(part_29[(8) + 1]), "=f"(part_29[(8) + 2]), "=f"(part_29[(8) + 3])
                    : "r"(a_1_9[0]), "r"(a_1_9[1]), "r"(a_1_9[2]), "r"(a_1_9[3]), "r"(b_31[0]), "r"(b_31[1]), "f"(((kf_7 == 0) ? 0.0f : part_29[8])), "f"(((kf_7 == 0) ? 0.0f : part_29[(8) + 1])), "f"(((kf_7 == 0) ? 0.0f : part_29[(8) + 2])), "f"(((kf_7 == 0) ? 0.0f : part_29[(8) + 3])));
            }
            #pragma unroll
            for (int m_14 = 0; m_14 < 3; m_14++) {
                float scale_9 = ring_f32[(slot_25 * 32896 + 12352 + 12288) / 4 + m_14 * 2 + warp / 4];
                float first_7 = scale_9;
                float second_7 = scale_9;
                float _fma_42 = __fmaf_rn(part_29[m_14 * 4], first_7, total[m_14 * 4]);
                total[m_14 * 4] = _fma_42;
                float _fma_43 = __fmaf_rn(part_29[m_14 * 4 + 1], second_7, total[m_14 * 4 + 1]);
                total[m_14 * 4 + 1] = _fma_43;
                float _fma_44 = __fmaf_rn(part_29[m_14 * 4 + 2], first_7, total[m_14 * 4 + 2]);
                total[m_14 * 4 + 2] = _fma_44;
                float _fma_45 = __fmaf_rn(part_29[m_14 * 4 + 3], second_7, total[m_14 * 4 + 3]);
                total[m_14 * 4 + 3] = _fma_45;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_25) * 8);
            int sequence_32 = first_down + 4;
            int slot_33 = sequence_32 % 4;
            mbarrier_wait(ring_full_addr + (slot_33) * 8, sequence_32 / 4 % 2);
            float part_34[12];
            unsigned int pair_35[4];
            unsigned int b_36[2];
            #pragma unroll
            for (int kf_8 = 0; kf_8 < 2; kf_8++) {
                int k_tile_8 = warp * 2 + kf_8;
                int lane_pair_10 = lane % 4;
                int base_13 = 4096 + lane / 4 % 4 * 128 + (k_tile_8 * 16 + lane_pair_10 * 2) / 2;
                unsigned int _act_words_reg_22[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_22[_lr] = _smem_ptr[(base_13) + _lr];
                }
                unsigned int _act_words_reg_23[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_23[_lr] = _smem_ptr[(base_13 + 4) + _lr];
                }
                b_36[0] = _act_words_reg_22[0];
                b_36[1] = _act_words_reg_23[0];
                unsigned long long _ring_words_reg_60[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_60[_lr] = _smem_ptr[(slot_33 * 32896 / 8 + k_tile_8 * 32 + lane) + _lr];
                }
                unsigned int a_24[4];
                uint16_t _mov_b64_unpack_u16x4_224;
                uint16_t _mov_b64_unpack_u16x4_225;
                uint16_t _mov_b64_unpack_u16x4_226;
                uint16_t _mov_b64_unpack_u16x4_227;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_224), "=h"(_mov_b64_unpack_u16x4_225), "=h"(_mov_b64_unpack_u16x4_226), "=h"(_mov_b64_unpack_u16x4_227) : "l"(_ring_words_reg_60[0]));
                uint32_t _bf16x2_from_e4m3x2_242;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_242) : "h"(_mov_b64_unpack_u16x4_224));
                a_24[0] = _bf16x2_from_e4m3x2_242;
                uint32_t _bf16x2_from_e4m3x2_243;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_243) : "h"(_mov_b64_unpack_u16x4_225));
                a_24[1] = _bf16x2_from_e4m3x2_243;
                uint32_t _bf16x2_from_e4m3x2_244;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_244) : "h"(_mov_b64_unpack_u16x4_226));
                a_24[2] = _bf16x2_from_e4m3x2_244;
                uint32_t _bf16x2_from_e4m3x2_245;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_245) : "h"(_mov_b64_unpack_u16x4_227));
                a_24[3] = _bf16x2_from_e4m3x2_245;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_34[0]), "=f"(part_34[1]), "=f"(part_34[2]), "=f"(part_34[3])
                    : "r"(a_24[0]), "r"(a_24[1]), "r"(a_24[2]), "r"(a_24[3]), "r"(b_36[0]), "r"(b_36[1]), "f"(((kf_8 == 0) ? 0.0f : part_34[0])), "f"(((kf_8 == 0) ? 0.0f : part_34[1])), "f"(((kf_8 == 0) ? 0.0f : part_34[2])), "f"(((kf_8 == 0) ? 0.0f : part_34[3])));
                unsigned long long _ring_words_reg_61[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_61[_lr] = _smem_ptr[(slot_33 * 32896 / 8 + (16 + k_tile_8) * 32 + lane) + _lr];
                }
                unsigned int a_0_10[4];
                uint16_t _mov_b64_unpack_u16x4_228;
                uint16_t _mov_b64_unpack_u16x4_229;
                uint16_t _mov_b64_unpack_u16x4_230;
                uint16_t _mov_b64_unpack_u16x4_231;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_228), "=h"(_mov_b64_unpack_u16x4_229), "=h"(_mov_b64_unpack_u16x4_230), "=h"(_mov_b64_unpack_u16x4_231) : "l"(_ring_words_reg_61[0]));
                uint32_t _bf16x2_from_e4m3x2_246;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_246) : "h"(_mov_b64_unpack_u16x4_228));
                a_0_10[0] = _bf16x2_from_e4m3x2_246;
                uint32_t _bf16x2_from_e4m3x2_247;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_247) : "h"(_mov_b64_unpack_u16x4_229));
                a_0_10[1] = _bf16x2_from_e4m3x2_247;
                uint32_t _bf16x2_from_e4m3x2_248;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_248) : "h"(_mov_b64_unpack_u16x4_230));
                a_0_10[2] = _bf16x2_from_e4m3x2_248;
                uint32_t _bf16x2_from_e4m3x2_249;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_249) : "h"(_mov_b64_unpack_u16x4_231));
                a_0_10[3] = _bf16x2_from_e4m3x2_249;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_34[4]), "=f"(part_34[(4) + 1]), "=f"(part_34[(4) + 2]), "=f"(part_34[(4) + 3])
                    : "r"(a_0_10[0]), "r"(a_0_10[1]), "r"(a_0_10[2]), "r"(a_0_10[3]), "r"(b_36[0]), "r"(b_36[1]), "f"(((kf_8 == 0) ? 0.0f : part_34[4])), "f"(((kf_8 == 0) ? 0.0f : part_34[(4) + 1])), "f"(((kf_8 == 0) ? 0.0f : part_34[(4) + 2])), "f"(((kf_8 == 0) ? 0.0f : part_34[(4) + 3])));
                unsigned long long _ring_words_reg_62[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_62[_lr] = _smem_ptr[(slot_33 * 32896 / 8 + (32 + k_tile_8) * 32 + lane) + _lr];
                }
                unsigned int a_1_10[4];
                uint16_t _mov_b64_unpack_u16x4_232;
                uint16_t _mov_b64_unpack_u16x4_233;
                uint16_t _mov_b64_unpack_u16x4_234;
                uint16_t _mov_b64_unpack_u16x4_235;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_232), "=h"(_mov_b64_unpack_u16x4_233), "=h"(_mov_b64_unpack_u16x4_234), "=h"(_mov_b64_unpack_u16x4_235) : "l"(_ring_words_reg_62[0]));
                uint32_t _bf16x2_from_e4m3x2_250;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_250) : "h"(_mov_b64_unpack_u16x4_232));
                a_1_10[0] = _bf16x2_from_e4m3x2_250;
                uint32_t _bf16x2_from_e4m3x2_251;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_251) : "h"(_mov_b64_unpack_u16x4_233));
                a_1_10[1] = _bf16x2_from_e4m3x2_251;
                uint32_t _bf16x2_from_e4m3x2_252;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_252) : "h"(_mov_b64_unpack_u16x4_234));
                a_1_10[2] = _bf16x2_from_e4m3x2_252;
                uint32_t _bf16x2_from_e4m3x2_253;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_253) : "h"(_mov_b64_unpack_u16x4_235));
                a_1_10[3] = _bf16x2_from_e4m3x2_253;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_34[8]), "=f"(part_34[(8) + 1]), "=f"(part_34[(8) + 2]), "=f"(part_34[(8) + 3])
                    : "r"(a_1_10[0]), "r"(a_1_10[1]), "r"(a_1_10[2]), "r"(a_1_10[3]), "r"(b_36[0]), "r"(b_36[1]), "f"(((kf_8 == 0) ? 0.0f : part_34[8])), "f"(((kf_8 == 0) ? 0.0f : part_34[(8) + 1])), "f"(((kf_8 == 0) ? 0.0f : part_34[(8) + 2])), "f"(((kf_8 == 0) ? 0.0f : part_34[(8) + 3])));
            }
            #pragma unroll
            for (int m_15 = 0; m_15 < 3; m_15++) {
                float scale_10 = ring_f32[(slot_33 * 32896 + 12288) / 4 + m_15 * 2 + warp / 4];
                float first_8 = scale_10;
                float second_8 = scale_10;
                float _fma_46 = __fmaf_rn(part_34[m_15 * 4], first_8, total[m_15 * 4]);
                total[m_15 * 4] = _fma_46;
                float _fma_47 = __fmaf_rn(part_34[m_15 * 4 + 1], second_8, total[m_15 * 4 + 1]);
                total[m_15 * 4 + 1] = _fma_47;
                float _fma_48 = __fmaf_rn(part_34[m_15 * 4 + 2], first_8, total[m_15 * 4 + 2]);
                total[m_15 * 4 + 2] = _fma_48;
                float _fma_49 = __fmaf_rn(part_34[m_15 * 4 + 3], second_8, total[m_15 * 4 + 3]);
                total[m_15 * 4 + 3] = _fma_49;
            }
            float part_37[12];
            unsigned int pair_38[4];
            unsigned int b_39[2];
            #pragma unroll
            for (int kf_9 = 0; kf_9 < 2; kf_9++) {
                int k_tile_9 = warp * 2 + kf_9;
                int lane_pair_11 = lane % 4;
                int base_14 = 4608 + lane / 4 % 4 * 128 + (k_tile_9 * 16 + lane_pair_11 * 2) / 2;
                unsigned int _act_words_reg_24[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_24[_lr] = _smem_ptr[(base_14) + _lr];
                }
                unsigned int _act_words_reg_25[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_25[_lr] = _smem_ptr[(base_14 + 4) + _lr];
                }
                b_39[0] = _act_words_reg_24[0];
                b_39[1] = _act_words_reg_25[0];
                unsigned long long _ring_words_reg_63[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_63[_lr] = _smem_ptr[((slot_33 * 32896 + 12352) / 8 + k_tile_9 * 32 + lane) + _lr];
                }
                unsigned int a_25[4];
                uint16_t _mov_b64_unpack_u16x4_236;
                uint16_t _mov_b64_unpack_u16x4_237;
                uint16_t _mov_b64_unpack_u16x4_238;
                uint16_t _mov_b64_unpack_u16x4_239;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_236), "=h"(_mov_b64_unpack_u16x4_237), "=h"(_mov_b64_unpack_u16x4_238), "=h"(_mov_b64_unpack_u16x4_239) : "l"(_ring_words_reg_63[0]));
                uint32_t _bf16x2_from_e4m3x2_254;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_254) : "h"(_mov_b64_unpack_u16x4_236));
                a_25[0] = _bf16x2_from_e4m3x2_254;
                uint32_t _bf16x2_from_e4m3x2_255;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_255) : "h"(_mov_b64_unpack_u16x4_237));
                a_25[1] = _bf16x2_from_e4m3x2_255;
                uint32_t _bf16x2_from_e4m3x2_256;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_256) : "h"(_mov_b64_unpack_u16x4_238));
                a_25[2] = _bf16x2_from_e4m3x2_256;
                uint32_t _bf16x2_from_e4m3x2_257;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_257) : "h"(_mov_b64_unpack_u16x4_239));
                a_25[3] = _bf16x2_from_e4m3x2_257;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_37[0]), "=f"(part_37[1]), "=f"(part_37[2]), "=f"(part_37[3])
                    : "r"(a_25[0]), "r"(a_25[1]), "r"(a_25[2]), "r"(a_25[3]), "r"(b_39[0]), "r"(b_39[1]), "f"(((kf_9 == 0) ? 0.0f : part_37[0])), "f"(((kf_9 == 0) ? 0.0f : part_37[1])), "f"(((kf_9 == 0) ? 0.0f : part_37[2])), "f"(((kf_9 == 0) ? 0.0f : part_37[3])));
                unsigned long long _ring_words_reg_64[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_64[_lr] = _smem_ptr[((slot_33 * 32896 + 12352) / 8 + (16 + k_tile_9) * 32 + lane) + _lr];
                }
                unsigned int a_0_11[4];
                uint16_t _mov_b64_unpack_u16x4_240;
                uint16_t _mov_b64_unpack_u16x4_241;
                uint16_t _mov_b64_unpack_u16x4_242;
                uint16_t _mov_b64_unpack_u16x4_243;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_240), "=h"(_mov_b64_unpack_u16x4_241), "=h"(_mov_b64_unpack_u16x4_242), "=h"(_mov_b64_unpack_u16x4_243) : "l"(_ring_words_reg_64[0]));
                uint32_t _bf16x2_from_e4m3x2_258;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_258) : "h"(_mov_b64_unpack_u16x4_240));
                a_0_11[0] = _bf16x2_from_e4m3x2_258;
                uint32_t _bf16x2_from_e4m3x2_259;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_259) : "h"(_mov_b64_unpack_u16x4_241));
                a_0_11[1] = _bf16x2_from_e4m3x2_259;
                uint32_t _bf16x2_from_e4m3x2_260;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_260) : "h"(_mov_b64_unpack_u16x4_242));
                a_0_11[2] = _bf16x2_from_e4m3x2_260;
                uint32_t _bf16x2_from_e4m3x2_261;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_261) : "h"(_mov_b64_unpack_u16x4_243));
                a_0_11[3] = _bf16x2_from_e4m3x2_261;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_37[4]), "=f"(part_37[(4) + 1]), "=f"(part_37[(4) + 2]), "=f"(part_37[(4) + 3])
                    : "r"(a_0_11[0]), "r"(a_0_11[1]), "r"(a_0_11[2]), "r"(a_0_11[3]), "r"(b_39[0]), "r"(b_39[1]), "f"(((kf_9 == 0) ? 0.0f : part_37[4])), "f"(((kf_9 == 0) ? 0.0f : part_37[(4) + 1])), "f"(((kf_9 == 0) ? 0.0f : part_37[(4) + 2])), "f"(((kf_9 == 0) ? 0.0f : part_37[(4) + 3])));
                unsigned long long _ring_words_reg_65[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_65[_lr] = _smem_ptr[((slot_33 * 32896 + 12352) / 8 + (32 + k_tile_9) * 32 + lane) + _lr];
                }
                unsigned int a_1_11[4];
                uint16_t _mov_b64_unpack_u16x4_244;
                uint16_t _mov_b64_unpack_u16x4_245;
                uint16_t _mov_b64_unpack_u16x4_246;
                uint16_t _mov_b64_unpack_u16x4_247;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_244), "=h"(_mov_b64_unpack_u16x4_245), "=h"(_mov_b64_unpack_u16x4_246), "=h"(_mov_b64_unpack_u16x4_247) : "l"(_ring_words_reg_65[0]));
                uint32_t _bf16x2_from_e4m3x2_262;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_262) : "h"(_mov_b64_unpack_u16x4_244));
                a_1_11[0] = _bf16x2_from_e4m3x2_262;
                uint32_t _bf16x2_from_e4m3x2_263;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_263) : "h"(_mov_b64_unpack_u16x4_245));
                a_1_11[1] = _bf16x2_from_e4m3x2_263;
                uint32_t _bf16x2_from_e4m3x2_264;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_264) : "h"(_mov_b64_unpack_u16x4_246));
                a_1_11[2] = _bf16x2_from_e4m3x2_264;
                uint32_t _bf16x2_from_e4m3x2_265;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_265) : "h"(_mov_b64_unpack_u16x4_247));
                a_1_11[3] = _bf16x2_from_e4m3x2_265;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_37[8]), "=f"(part_37[(8) + 1]), "=f"(part_37[(8) + 2]), "=f"(part_37[(8) + 3])
                    : "r"(a_1_11[0]), "r"(a_1_11[1]), "r"(a_1_11[2]), "r"(a_1_11[3]), "r"(b_39[0]), "r"(b_39[1]), "f"(((kf_9 == 0) ? 0.0f : part_37[8])), "f"(((kf_9 == 0) ? 0.0f : part_37[(8) + 1])), "f"(((kf_9 == 0) ? 0.0f : part_37[(8) + 2])), "f"(((kf_9 == 0) ? 0.0f : part_37[(8) + 3])));
            }
            #pragma unroll
            for (int m_16 = 0; m_16 < 3; m_16++) {
                float scale_11 = ring_f32[(slot_33 * 32896 + 12352 + 12288) / 4 + m_16 * 2 + warp / 4];
                float first_9 = scale_11;
                float second_9 = scale_11;
                float _fma_50 = __fmaf_rn(part_37[m_16 * 4], first_9, total[m_16 * 4]);
                total[m_16 * 4] = _fma_50;
                float _fma_51 = __fmaf_rn(part_37[m_16 * 4 + 1], second_9, total[m_16 * 4 + 1]);
                total[m_16 * 4 + 1] = _fma_51;
                float _fma_52 = __fmaf_rn(part_37[m_16 * 4 + 2], first_9, total[m_16 * 4 + 2]);
                total[m_16 * 4 + 2] = _fma_52;
                float _fma_53 = __fmaf_rn(part_37[m_16 * 4 + 3], second_9, total[m_16 * 4 + 3]);
                total[m_16 * 4 + 3] = _fma_53;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_33) * 8);
            int sequence_40 = first_down + 5;
            int slot_41 = sequence_40 % 4;
            mbarrier_wait(ring_full_addr + (slot_41) * 8, sequence_40 / 4 % 2);
            float part_42[12];
            unsigned int pair_43[4];
            unsigned int b_44[2];
            #pragma unroll
            for (int kf_10 = 0; kf_10 < 2; kf_10++) {
                int k_tile_10 = warp * 2 + kf_10;
                int lane_pair_12 = lane % 4;
                int base_15 = 5120 + lane / 4 % 4 * 128 + (k_tile_10 * 16 + lane_pair_12 * 2) / 2;
                unsigned int _act_words_reg_26[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_26[_lr] = _smem_ptr[(base_15) + _lr];
                }
                unsigned int _act_words_reg_27[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_27[_lr] = _smem_ptr[(base_15 + 4) + _lr];
                }
                b_44[0] = _act_words_reg_26[0];
                b_44[1] = _act_words_reg_27[0];
                unsigned long long _ring_words_reg_66[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_66[_lr] = _smem_ptr[(slot_41 * 32896 / 8 + k_tile_10 * 32 + lane) + _lr];
                }
                unsigned int a_26[4];
                uint16_t _mov_b64_unpack_u16x4_248;
                uint16_t _mov_b64_unpack_u16x4_249;
                uint16_t _mov_b64_unpack_u16x4_250;
                uint16_t _mov_b64_unpack_u16x4_251;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_248), "=h"(_mov_b64_unpack_u16x4_249), "=h"(_mov_b64_unpack_u16x4_250), "=h"(_mov_b64_unpack_u16x4_251) : "l"(_ring_words_reg_66[0]));
                uint32_t _bf16x2_from_e4m3x2_266;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_266) : "h"(_mov_b64_unpack_u16x4_248));
                a_26[0] = _bf16x2_from_e4m3x2_266;
                uint32_t _bf16x2_from_e4m3x2_267;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_267) : "h"(_mov_b64_unpack_u16x4_249));
                a_26[1] = _bf16x2_from_e4m3x2_267;
                uint32_t _bf16x2_from_e4m3x2_268;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_268) : "h"(_mov_b64_unpack_u16x4_250));
                a_26[2] = _bf16x2_from_e4m3x2_268;
                uint32_t _bf16x2_from_e4m3x2_269;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_269) : "h"(_mov_b64_unpack_u16x4_251));
                a_26[3] = _bf16x2_from_e4m3x2_269;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_42[0]), "=f"(part_42[1]), "=f"(part_42[2]), "=f"(part_42[3])
                    : "r"(a_26[0]), "r"(a_26[1]), "r"(a_26[2]), "r"(a_26[3]), "r"(b_44[0]), "r"(b_44[1]), "f"(((kf_10 == 0) ? 0.0f : part_42[0])), "f"(((kf_10 == 0) ? 0.0f : part_42[1])), "f"(((kf_10 == 0) ? 0.0f : part_42[2])), "f"(((kf_10 == 0) ? 0.0f : part_42[3])));
                unsigned long long _ring_words_reg_67[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_67[_lr] = _smem_ptr[(slot_41 * 32896 / 8 + (16 + k_tile_10) * 32 + lane) + _lr];
                }
                unsigned int a_0_12[4];
                uint16_t _mov_b64_unpack_u16x4_252;
                uint16_t _mov_b64_unpack_u16x4_253;
                uint16_t _mov_b64_unpack_u16x4_254;
                uint16_t _mov_b64_unpack_u16x4_255;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_252), "=h"(_mov_b64_unpack_u16x4_253), "=h"(_mov_b64_unpack_u16x4_254), "=h"(_mov_b64_unpack_u16x4_255) : "l"(_ring_words_reg_67[0]));
                uint32_t _bf16x2_from_e4m3x2_270;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_270) : "h"(_mov_b64_unpack_u16x4_252));
                a_0_12[0] = _bf16x2_from_e4m3x2_270;
                uint32_t _bf16x2_from_e4m3x2_271;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_271) : "h"(_mov_b64_unpack_u16x4_253));
                a_0_12[1] = _bf16x2_from_e4m3x2_271;
                uint32_t _bf16x2_from_e4m3x2_272;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_272) : "h"(_mov_b64_unpack_u16x4_254));
                a_0_12[2] = _bf16x2_from_e4m3x2_272;
                uint32_t _bf16x2_from_e4m3x2_273;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_273) : "h"(_mov_b64_unpack_u16x4_255));
                a_0_12[3] = _bf16x2_from_e4m3x2_273;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_42[4]), "=f"(part_42[(4) + 1]), "=f"(part_42[(4) + 2]), "=f"(part_42[(4) + 3])
                    : "r"(a_0_12[0]), "r"(a_0_12[1]), "r"(a_0_12[2]), "r"(a_0_12[3]), "r"(b_44[0]), "r"(b_44[1]), "f"(((kf_10 == 0) ? 0.0f : part_42[4])), "f"(((kf_10 == 0) ? 0.0f : part_42[(4) + 1])), "f"(((kf_10 == 0) ? 0.0f : part_42[(4) + 2])), "f"(((kf_10 == 0) ? 0.0f : part_42[(4) + 3])));
                unsigned long long _ring_words_reg_68[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_68[_lr] = _smem_ptr[(slot_41 * 32896 / 8 + (32 + k_tile_10) * 32 + lane) + _lr];
                }
                unsigned int a_1_12[4];
                uint16_t _mov_b64_unpack_u16x4_256;
                uint16_t _mov_b64_unpack_u16x4_257;
                uint16_t _mov_b64_unpack_u16x4_258;
                uint16_t _mov_b64_unpack_u16x4_259;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_256), "=h"(_mov_b64_unpack_u16x4_257), "=h"(_mov_b64_unpack_u16x4_258), "=h"(_mov_b64_unpack_u16x4_259) : "l"(_ring_words_reg_68[0]));
                uint32_t _bf16x2_from_e4m3x2_274;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_274) : "h"(_mov_b64_unpack_u16x4_256));
                a_1_12[0] = _bf16x2_from_e4m3x2_274;
                uint32_t _bf16x2_from_e4m3x2_275;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_275) : "h"(_mov_b64_unpack_u16x4_257));
                a_1_12[1] = _bf16x2_from_e4m3x2_275;
                uint32_t _bf16x2_from_e4m3x2_276;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_276) : "h"(_mov_b64_unpack_u16x4_258));
                a_1_12[2] = _bf16x2_from_e4m3x2_276;
                uint32_t _bf16x2_from_e4m3x2_277;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_277) : "h"(_mov_b64_unpack_u16x4_259));
                a_1_12[3] = _bf16x2_from_e4m3x2_277;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_42[8]), "=f"(part_42[(8) + 1]), "=f"(part_42[(8) + 2]), "=f"(part_42[(8) + 3])
                    : "r"(a_1_12[0]), "r"(a_1_12[1]), "r"(a_1_12[2]), "r"(a_1_12[3]), "r"(b_44[0]), "r"(b_44[1]), "f"(((kf_10 == 0) ? 0.0f : part_42[8])), "f"(((kf_10 == 0) ? 0.0f : part_42[(8) + 1])), "f"(((kf_10 == 0) ? 0.0f : part_42[(8) + 2])), "f"(((kf_10 == 0) ? 0.0f : part_42[(8) + 3])));
            }
            #pragma unroll
            for (int m_17 = 0; m_17 < 3; m_17++) {
                float scale_12 = ring_f32[(slot_41 * 32896 + 12288) / 4 + m_17 * 2 + warp / 4];
                float first_10 = scale_12;
                float second_10 = scale_12;
                float _fma_54 = __fmaf_rn(part_42[m_17 * 4], first_10, total[m_17 * 4]);
                total[m_17 * 4] = _fma_54;
                float _fma_55 = __fmaf_rn(part_42[m_17 * 4 + 1], second_10, total[m_17 * 4 + 1]);
                total[m_17 * 4 + 1] = _fma_55;
                float _fma_56 = __fmaf_rn(part_42[m_17 * 4 + 2], first_10, total[m_17 * 4 + 2]);
                total[m_17 * 4 + 2] = _fma_56;
                float _fma_57 = __fmaf_rn(part_42[m_17 * 4 + 3], second_10, total[m_17 * 4 + 3]);
                total[m_17 * 4 + 3] = _fma_57;
            }
            float part_45[12];
            unsigned int pair_46[4];
            unsigned int b_47[2];
            #pragma unroll
            for (int kf_11 = 0; kf_11 < 2; kf_11++) {
                int k_tile_11 = warp * 2 + kf_11;
                int lane_pair_13 = lane % 4;
                int base_16 = 5632 + lane / 4 % 4 * 128 + (k_tile_11 * 16 + lane_pair_13 * 2) / 2;
                unsigned int _act_words_reg_28[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_28[_lr] = _smem_ptr[(base_16) + _lr];
                }
                unsigned int _act_words_reg_29[1];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _act_words_reg_29[_lr] = _smem_ptr[(base_16 + 4) + _lr];
                }
                b_47[0] = _act_words_reg_28[0];
                b_47[1] = _act_words_reg_29[0];
                unsigned long long _ring_words_reg_69[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_69[_lr] = _smem_ptr[((slot_41 * 32896 + 12352) / 8 + k_tile_11 * 32 + lane) + _lr];
                }
                unsigned int a_27[4];
                uint16_t _mov_b64_unpack_u16x4_260;
                uint16_t _mov_b64_unpack_u16x4_261;
                uint16_t _mov_b64_unpack_u16x4_262;
                uint16_t _mov_b64_unpack_u16x4_263;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_260), "=h"(_mov_b64_unpack_u16x4_261), "=h"(_mov_b64_unpack_u16x4_262), "=h"(_mov_b64_unpack_u16x4_263) : "l"(_ring_words_reg_69[0]));
                uint32_t _bf16x2_from_e4m3x2_278;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_278) : "h"(_mov_b64_unpack_u16x4_260));
                a_27[0] = _bf16x2_from_e4m3x2_278;
                uint32_t _bf16x2_from_e4m3x2_279;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_279) : "h"(_mov_b64_unpack_u16x4_261));
                a_27[1] = _bf16x2_from_e4m3x2_279;
                uint32_t _bf16x2_from_e4m3x2_280;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_280) : "h"(_mov_b64_unpack_u16x4_262));
                a_27[2] = _bf16x2_from_e4m3x2_280;
                uint32_t _bf16x2_from_e4m3x2_281;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_281) : "h"(_mov_b64_unpack_u16x4_263));
                a_27[3] = _bf16x2_from_e4m3x2_281;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_45[0]), "=f"(part_45[1]), "=f"(part_45[2]), "=f"(part_45[3])
                    : "r"(a_27[0]), "r"(a_27[1]), "r"(a_27[2]), "r"(a_27[3]), "r"(b_47[0]), "r"(b_47[1]), "f"(((kf_11 == 0) ? 0.0f : part_45[0])), "f"(((kf_11 == 0) ? 0.0f : part_45[1])), "f"(((kf_11 == 0) ? 0.0f : part_45[2])), "f"(((kf_11 == 0) ? 0.0f : part_45[3])));
                unsigned long long _ring_words_reg_70[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_70[_lr] = _smem_ptr[((slot_41 * 32896 + 12352) / 8 + (16 + k_tile_11) * 32 + lane) + _lr];
                }
                unsigned int a_0_13[4];
                uint16_t _mov_b64_unpack_u16x4_264;
                uint16_t _mov_b64_unpack_u16x4_265;
                uint16_t _mov_b64_unpack_u16x4_266;
                uint16_t _mov_b64_unpack_u16x4_267;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_264), "=h"(_mov_b64_unpack_u16x4_265), "=h"(_mov_b64_unpack_u16x4_266), "=h"(_mov_b64_unpack_u16x4_267) : "l"(_ring_words_reg_70[0]));
                uint32_t _bf16x2_from_e4m3x2_282;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_282) : "h"(_mov_b64_unpack_u16x4_264));
                a_0_13[0] = _bf16x2_from_e4m3x2_282;
                uint32_t _bf16x2_from_e4m3x2_283;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_283) : "h"(_mov_b64_unpack_u16x4_265));
                a_0_13[1] = _bf16x2_from_e4m3x2_283;
                uint32_t _bf16x2_from_e4m3x2_284;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_284) : "h"(_mov_b64_unpack_u16x4_266));
                a_0_13[2] = _bf16x2_from_e4m3x2_284;
                uint32_t _bf16x2_from_e4m3x2_285;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_285) : "h"(_mov_b64_unpack_u16x4_267));
                a_0_13[3] = _bf16x2_from_e4m3x2_285;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_45[4]), "=f"(part_45[(4) + 1]), "=f"(part_45[(4) + 2]), "=f"(part_45[(4) + 3])
                    : "r"(a_0_13[0]), "r"(a_0_13[1]), "r"(a_0_13[2]), "r"(a_0_13[3]), "r"(b_47[0]), "r"(b_47[1]), "f"(((kf_11 == 0) ? 0.0f : part_45[4])), "f"(((kf_11 == 0) ? 0.0f : part_45[(4) + 1])), "f"(((kf_11 == 0) ? 0.0f : part_45[(4) + 2])), "f"(((kf_11 == 0) ? 0.0f : part_45[(4) + 3])));
                unsigned long long _ring_words_reg_71[1];
                {
                    const unsigned long long* _smem_ptr = reinterpret_cast<const unsigned long long*>(ring_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 1; _lr++)
                        _ring_words_reg_71[_lr] = _smem_ptr[((slot_41 * 32896 + 12352) / 8 + (32 + k_tile_11) * 32 + lane) + _lr];
                }
                unsigned int a_1_13[4];
                uint16_t _mov_b64_unpack_u16x4_268;
                uint16_t _mov_b64_unpack_u16x4_269;
                uint16_t _mov_b64_unpack_u16x4_270;
                uint16_t _mov_b64_unpack_u16x4_271;
                asm("mov.b64 {%0, %1, %2, %3}, %4;" : "=h"(_mov_b64_unpack_u16x4_268), "=h"(_mov_b64_unpack_u16x4_269), "=h"(_mov_b64_unpack_u16x4_270), "=h"(_mov_b64_unpack_u16x4_271) : "l"(_ring_words_reg_71[0]));
                uint32_t _bf16x2_from_e4m3x2_286;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_286) : "h"(_mov_b64_unpack_u16x4_268));
                a_1_13[0] = _bf16x2_from_e4m3x2_286;
                uint32_t _bf16x2_from_e4m3x2_287;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_287) : "h"(_mov_b64_unpack_u16x4_269));
                a_1_13[1] = _bf16x2_from_e4m3x2_287;
                uint32_t _bf16x2_from_e4m3x2_288;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_288) : "h"(_mov_b64_unpack_u16x4_270));
                a_1_13[2] = _bf16x2_from_e4m3x2_288;
                uint32_t _bf16x2_from_e4m3x2_289;
                asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(_bf16x2_from_e4m3x2_289) : "h"(_mov_b64_unpack_u16x4_271));
                a_1_13[3] = _bf16x2_from_e4m3x2_289;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part_45[8]), "=f"(part_45[(8) + 1]), "=f"(part_45[(8) + 2]), "=f"(part_45[(8) + 3])
                    : "r"(a_1_13[0]), "r"(a_1_13[1]), "r"(a_1_13[2]), "r"(a_1_13[3]), "r"(b_47[0]), "r"(b_47[1]), "f"(((kf_11 == 0) ? 0.0f : part_45[8])), "f"(((kf_11 == 0) ? 0.0f : part_45[(8) + 1])), "f"(((kf_11 == 0) ? 0.0f : part_45[(8) + 2])), "f"(((kf_11 == 0) ? 0.0f : part_45[(8) + 3])));
            }
            #pragma unroll
            for (int m_18 = 0; m_18 < 3; m_18++) {
                float scale_13 = ring_f32[(slot_41 * 32896 + 12352 + 12288) / 4 + m_18 * 2 + warp / 4];
                float first_11 = scale_13;
                float second_11 = scale_13;
                float _fma_58 = __fmaf_rn(part_45[m_18 * 4], first_11, total[m_18 * 4]);
                total[m_18 * 4] = _fma_58;
                float _fma_59 = __fmaf_rn(part_45[m_18 * 4 + 1], second_11, total[m_18 * 4 + 1]);
                total[m_18 * 4 + 1] = _fma_59;
                float _fma_60 = __fmaf_rn(part_45[m_18 * 4 + 2], first_11, total[m_18 * 4 + 2]);
                total[m_18 * 4 + 2] = _fma_60;
                float _fma_61 = __fmaf_rn(part_45[m_18 * 4 + 3], second_11, total[m_18 * 4 + 3]);
                total[m_18 * 4 + 3] = _fma_61;
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(ring_empty_addr + (slot_41) * 8);
            int group_2 = lane / 4;
            if (lane % 4 < 2) {
                int base_17 = warp * 193 + group_2;
                #pragma unroll
                for (int m_19 = 0; m_19 < 3; m_19++) {
                    scratch[base_17 + lane % 4 * 2 % 4 * 48 + m_19 * 16] = total[m_19 * 4];
                    scratch[base_17 + (lane % 4 * 2 % 4 + 1) * 48 + m_19 * 16] = total[m_19 * 4 + 1];
                    scratch[base_17 + lane % 4 * 2 % 4 * 48 + m_19 * 16 + 8] = total[m_19 * 4 + 2];
                    scratch[base_17 + (lane % 4 * 2 % 4 + 1) * 48 + m_19 * 16 + 8] = total[m_19 * 4 + 3];
                }
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 192) {
                float value = scratch[tid];
                #pragma unroll
                for (int warp_7 = 1; warp_7 < 8; warp_7++) {
                    value = value + scratch[warp_7 * 193 + tid];
                }
                __nv_bfloat16 _cvt_bf16_28 = __float2bfloat16(value);
                local_o[tid] = _cvt_bf16_28;
                if (tid < 192) {
                    LocalO[tid / 48 * 6144 + bid * 48 + tid % 48] = value;
                }
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 96) {
                int token_2 = lane / 8;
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
                        _local_o_words_reg_0[_lr] = _smem_ptr[(token_2 * 24 + chunk * 3) + _lr];
                }
                unsigned int outgoing[4];
                outgoing[0] = _local_o_words_reg_0[0] & 16777215 | tag_high;
                outgoing[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high;
                outgoing[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high;
                outgoing[3] = _local_o_words_reg_0[2] >> 8 | tag_high;
                int offset = source_slot * 131072 + (int)(epoch % 2) * 65536 + bid * 512 + token_2 * 128 + chunk * 16;
                unsigned long long base_18 = peer_base0;
                if (destination == 1) {
                    base_18 = peer_base1;
                }
                if (destination == 2) {
                    base_18 = peer_base2;
                }
                if (destination == 3) {
                    base_18 = peer_base3;
                }
                asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_18 + (unsigned long long)offset)), "r"((outgoing)[0]), "r"((outgoing)[1]), "r"((outgoing)[2]), "r"((outgoing)[3]) : "memory");
            }
            if (warp == 0) {
                int token_3 = lane / 8;
                int chunk_1 = lane % 8;
                int row_2 = ((1) ? token_3 : 0) * 6144 + bid * 48 + chunk_1 * 6;
                float residual_0[6];
                #pragma unroll
                for (int item_17 = 0; item_17 < 6; item_17++) {
                    residual_0[item_17] = (float)X[row_2 + item_17];
                }
                unsigned int _local_o_words_reg_1[3];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 3; _lr++)
                        _local_o_words_reg_1[_lr] = _smem_ptr[(token_3 * 24 + chunk_1 * 3) + _lr];
                }
                unsigned long long base_19 = peer_base0;
                if (peer_rank == 1) {
                    base_19 = peer_base1;
                }
                if (peer_rank == 2) {
                    base_19 = peer_base2;
                }
                if (peer_rank == 3) {
                    base_19 = peer_base3;
                }
                unsigned long long mailbox = base_19;
                unsigned int tag8 = 128 | epoch + 1 & 127;
                int first_12 = (int)(epoch % 2) * 65536 + bid * 512 + token_3 * 128 + chunk_1 * 16;
                unsigned int incoming[9];
                unsigned int spins = 0;
                for (int poll = 0; poll < 1; poll += 0) {
                    spins = spins + 1;
                    uint32_t _sysv_ld_0[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)first_12)) : "memory");
                    uint32_t _sysv_ld_1[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_1[0]), "=r"(_sysv_ld_1[1]), "=r"(_sysv_ld_1[2]), "=r"(_sysv_ld_1[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_12 + 131072))) : "memory");
                    uint32_t _sysv_ld_2[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_12 + 262144))) : "memory");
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
                    if (chunk_1 == 0 && spins == 1048576) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 13 + token_3 * 3))), "r"(static_cast<unsigned int>(_sysv_ld_0[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 13 + token_3 * 3 + 1))), "r"(static_cast<unsigned int>(_sysv_ld_1[0] >> 24)) : "memory");
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 13 + token_3 * 3 + 2))), "r"(static_cast<unsigned int>(_sysv_ld_2[0] >> 24)) : "memory");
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
                        break;
                    }
                }
                float sums[6];
                #pragma unroll
                for (int item_18 = 0; item_18 < 6; item_18++) {
                    sums[item_18] = 0.0f;
                }
                unsigned int words[3];
                if (0 == peer_rank) {
                    #pragma unroll
                    for (int pair_20 = 0; pair_20 < 3; pair_20++) {
                        words[pair_20] = _local_o_words_reg_1[pair_20];
                    }
                } else if (peer_rank > 0) {
                    #pragma unroll
                    for (int pair_21 = 0; pair_21 < 3; pair_21++) {
                        words[pair_21] = incoming[pair_21];
                    }
                } else {
                    #pragma unroll
                    for (int pair_23 = 0; pair_23 < 3; pair_23++) {
                        words[pair_23] = incoming[pair_23];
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
                for (int item_19 = 0; item_19 < 6; item_19++) {
                    sums[item_19] = sums[item_19] + words_f32[item_19];
                }
                unsigned int words_1[3];
                if (1 == peer_rank) {
                    #pragma unroll
                    for (int pair_24 = 0; pair_24 < 3; pair_24++) {
                        words_1[pair_24] = _local_o_words_reg_1[pair_24];
                    }
                } else if (peer_rank > 1) {
                    #pragma unroll
                    for (int pair_25 = 0; pair_25 < 3; pair_25++) {
                        words_1[pair_25] = incoming[3 + pair_25];
                    }
                } else {
                    #pragma unroll
                    for (int pair_26 = 0; pair_26 < 3; pair_26++) {
                        words_1[pair_26] = incoming[pair_26];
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
                for (int item_20 = 0; item_20 < 6; item_20++) {
                    sums[item_20] = sums[item_20] + words_1_f32[item_20];
                }
                unsigned int words_2[3];
                if (2 == peer_rank) {
                    #pragma unroll
                    for (int pair_28 = 0; pair_28 < 3; pair_28++) {
                        words_2[pair_28] = _local_o_words_reg_1[pair_28];
                    }
                } else if (peer_rank > 2) {
                    #pragma unroll
                    for (int pair_29 = 0; pair_29 < 3; pair_29++) {
                        words_2[pair_29] = incoming[6 + pair_29];
                    }
                } else {
                    #pragma unroll
                    for (int pair_31 = 0; pair_31 < 3; pair_31++) {
                        words_2[pair_31] = incoming[3 + pair_31];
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
                for (int item_21 = 0; item_21 < 6; item_21++) {
                    sums[item_21] = sums[item_21] + words_2_f32[item_21];
                }
                unsigned int words_3[3];
                if (3 == peer_rank) {
                    #pragma unroll
                    for (int pair_32 = 0; pair_32 < 3; pair_32++) {
                        words_3[pair_32] = _local_o_words_reg_1[pair_32];
                    }
                } else if (peer_rank > 3) {
                    #pragma unroll
                    for (int pair_33 = 0; pair_33 < 3; pair_33++) {
                        words_3[pair_33] = incoming[6 + pair_33];
                    }
                } else {
                    #pragma unroll
                    for (int pair_34 = 0; pair_34 < 3; pair_34++) {
                        words_3[pair_34] = incoming[6 + pair_34];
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
                for (int item_22 = 0; item_22 < 6; item_22++) {
                    sums[item_22] = sums[item_22] + words_3_f32[item_22];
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
                if (token_3 < 4) {
                    Final[row_2] = reduced_f32[0] + residual_0[0];
                    Final[row_2 + 1] = reduced_f32[1] + residual_0[1];
                    Final[row_2 + 2] = reduced_f32[2] + residual_0[2];
                    Final[row_2 + 3] = reduced_f32[3] + residual_0[3];
                    Final[row_2 + 4] = reduced_f32[4] + residual_0[4];
                    Final[row_2 + 5] = reduced_f32[5] + residual_0[5];
                }
                if (chunk_1 == 0) {
                    #pragma unroll
                    for (int packet = 0; packet < 3; packet++) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 13 + token_3 * 3 + packet))), "r"(static_cast<unsigned int>(epoch + 1)) : "memory");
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
                int slot_3 = 0;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_3) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_3) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_3 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_3) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_3 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 1) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_3) * 8);
                    }
                }
                int slot_0 = 1;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_0) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_0) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 2) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 3) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0) * 8);
                    }
                }
                int slot_1_1 = 2;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1_1) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1_1) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_1 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 4) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_1) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_1 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 5) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_1) * 8);
                    }
                }
                int slot_2_1 = 3;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2_1) * 8, 1);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_2_1) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_2_1 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 6) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_2_1) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_2_1 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 7) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_2_1) * 8);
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
                for (int page_2 = 0; page_2 < 4; page_2++) {
                    int slot_4 = page_2 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_4) * 8, page_2 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0) : "l"(DenseUp + (unsigned long long)(((bid + 96 * (page_2 / 6)) * 6 + page_2 % 6) * 32832)), "r"(32832), "r"(32832));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_4) * 8, 32832);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_4 * 32896)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseUp) + ((unsigned long long)(((bid + 96 * (page_2 / 6)) * 6 + page_2 % 6) * 32832) * (unsigned long long)1))), "r"((uint32_t)(32832)),
                                   "r"(ring_full_addr + (slot_4) * 8), "l"(l2_range_policy_0) : "memory");
                        }
                    }
                }
            }
            int lane_1 = tid - 256;
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            unsigned int epoch_1 = epoch_slot[0];
            if (warp == 9) {
                if (elect_sync()) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (128 + bid * 13 + 12))), "r"(static_cast<unsigned int>(epoch_1 + 1)) : "memory");
                }
            }
            if (bid < 96) {
                for (int page_3 = 4; page_3 < 12; page_3++) {
                    int slot_5 = page_3 % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_5) * 8, page_3 / 4 % 2 ^ 1);
                            unsigned long long l2_range_policy_0_1;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_0_1) : "l"(DenseUp + (unsigned long long)(((bid + 96 * (page_3 / 6)) * 6 + page_3 % 6) * 32832)), "r"(32832), "r"(32832));
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_5) * 8, 32832);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_5 * 32896)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseUp) + ((unsigned long long)(((bid + 96 * (page_3 / 6)) * 6 + page_3 % 6) * 32832) * (unsigned long long)1))), "r"((uint32_t)(32832)),
                                   "r"(ring_full_addr + (slot_5) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
                int slot_6 = 0;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_6) * 8, 0);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_6) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_6 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_6) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_6 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 1) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_6) * 8);
                    }
                }
                int slot_0_1 = 1;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_0_1) * 8, 0);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_0_1) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0_1 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 2) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0_1) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_0_1 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 3) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_0_1) * 8);
                    }
                }
                int slot_1_2 = 2;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1_2) * 8, 0);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_1_2) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_2 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 4) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_2) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_1_2 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 5) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_1_2) * 8);
                    }
                }
                int slot_2_2 = 3;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2_2) * 8, 0);
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_2_2) * 8, 24704);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_2_2 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 6) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_2_2) * 8);
                        cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_2_2 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 7) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_2_2) * 8);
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
            if (chunk_2 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_2 * 16)), "l"(Activation + (chunk_2 * 8)));
            }
            int chunk_1_1 = lane_1 + 128;
            if (chunk_1_1 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_1_1 * 16)), "l"(Activation + (chunk_1_1 * 8)));
            }
            int chunk_2_1 = lane_1 + 256;
            if (chunk_2_1 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_2_1 * 16)), "l"(Activation + (chunk_2_1 * 8)));
            }
            int chunk_3 = lane_1 + 384;
            if (chunk_3 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_3 * 16)), "l"(Activation + (chunk_3 * 8)));
            }
            int chunk_4 = lane_1 + 512;
            if (chunk_4 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_4 * 16)), "l"(Activation + (chunk_4 * 8)));
            }
            int chunk_5 = lane_1 + 640;
            if (chunk_5 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_5 * 16)), "l"(Activation + (chunk_5 * 8)));
            }
            int chunk_6 = lane_1 + 768;
            if (chunk_6 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_6 * 16)), "l"(Activation + (chunk_6 * 8)));
            }
            int chunk_7 = lane_1 + 896;
            if (chunk_7 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_7 * 16)), "l"(Activation + (chunk_7 * 8)));
            }
            int chunk_8 = lane_1 + 1024;
            if (chunk_8 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_8 * 16)), "l"(Activation + (chunk_8 * 8)));
            }
            int chunk_9 = lane_1 + 1152;
            if (chunk_9 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_9 * 16)), "l"(Activation + (chunk_9 * 8)));
            }
            int chunk_10 = lane_1 + 1280;
            if (chunk_10 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_10 * 16)), "l"(Activation + (chunk_10 * 8)));
            }
            int chunk_11 = lane_1 + 1408;
            if (chunk_11 < 1536) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(act_words_addr + (unsigned int)(chunk_11 * 16)), "l"(Activation + (chunk_11 * 8)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 11, 384;" ::: "memory");
            int late_first = 0;
            if (bid < 96) {
                late_first = 12;
            }
            int slot_7 = (late_first + 4) % 4;
            if (warp == 8) {
                if (elect_sync()) {
                    mbarrier_wait(ring_empty_addr + (slot_7) * 8, (late_first + 4) / 4 % 2 ^ 1);
                    mbarrier_arrive_expect_tx(ring_full_addr + (slot_7) * 8, 24704);
                    cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_7 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 8) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_7) * 8);
                    cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_7 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 9) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_7) * 8);
                }
            }
            int slot_12 = (late_first + 5) % 4;
            if (warp == 8) {
                if (elect_sync()) {
                    mbarrier_wait(ring_empty_addr + (slot_12) * 8, (late_first + 5) / 4 % 2 ^ 1);
                    mbarrier_arrive_expect_tx(ring_full_addr + (slot_12) * 8, 24704);
                    cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_12 * 32896), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 10) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_12) * 8);
                    cp_async_bulk_gmem2smem(ring_addr + (unsigned int)(slot_12 * 32896 + 12352), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(DenseDown) + ((unsigned long long)((unsigned long long)(bid * 12 + 11) * 12352) * (unsigned long long)1)), 12352, ring_full_addr + (slot_12) * 8);
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"

