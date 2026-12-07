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

#define GLM53_INF CUDART_INF_F
#define TMEM_NCOLS 480
#define TMEM_UP_ACC_OFFSET 0
#define TMEM_UP_W_SF_OFFSET 16
#define TMEM_UP_X_SF_OFFSET 112
#define TMEM_DN_ACC_OFFSET 0
#define TMEM_DN_SFA_OFFSET 288
#define TMEM_DN_SFB_OFFSET 384
#define NUM_MAIN_STAGES 1
#define SMEM_SCRATCH_OFF 1024
#define SMEM_SCRATCH_STAGE_BYTES 8192
#define SMEM_SCRATCH_STRIDE 8192
#define SMEM_FIRST_LANE_OFF 5120
#define SMEM_FIRST_LANE_STAGE_BYTES 1024
#define SMEM_FIRST_LANE_STRIDE 1024
#define SMEM_ROUTE_IDS_OFF 9216
#define SMEM_ROUTE_IDS_STAGE_BYTES 128
#define SMEM_ROUTE_IDS_STRIDE 128
#define SMEM_ROUTE_WEIGHTS_OFF 9344
#define SMEM_ROUTE_WEIGHTS_STAGE_BYTES 128
#define SMEM_ROUTE_WEIGHTS_STRIDE 128
#define SMEM_UNION_IDS_OFF 9472
#define SMEM_UNION_IDS_STAGE_BYTES 128
#define SMEM_UNION_IDS_STRIDE 128
#define SMEM_UNION_ROUTE_OFF 9600
#define SMEM_UNION_ROUTE_STAGE_BYTES 512
#define SMEM_UNION_ROUTE_STRIDE 512
#define SMEM_UNION_COUNT_OFF 10112
#define SMEM_UNION_COUNT_STAGE_BYTES 4
#define SMEM_UNION_COUNT_STRIDE 4
#define SMEM_EPOCH_SLOT_OFF 10116
#define SMEM_EPOCH_SLOT_STAGE_BYTES 4
#define SMEM_EPOCH_SLOT_STRIDE 4
#define SMEM_COPY_NS_OFF 10120
#define SMEM_COPY_NS_STAGE_BYTES 8
#define SMEM_COPY_NS_STRIDE 8
#define SMEM_RESIDUAL_OFF 10240
#define SMEM_RESIDUAL_STAGE_BYTES 384
#define SMEM_RESIDUAL_STRIDE 384
#define SMEM_LOCAL_O_OFF 10624
#define SMEM_LOCAL_O_STAGE_BYTES 384
#define SMEM_LOCAL_O_STRIDE 384
#define SMEM_LOCAL_O_WORDS_OFF 10624
#define SMEM_LOCAL_O_WORDS_STAGE_BYTES 384
#define SMEM_LOCAL_O_WORDS_STRIDE 384
#define SMEM_RECEIVED_WORDS_OFF 11008
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 2688
#define SMEM_RECEIVED_WORDS_STRIDE 2688
#define SMEM_NORM_OFF 14336
#define SMEM_NORM_STAGE_BYTES 49216
#define SMEM_NORM_STRIDE 49216
#define SMEM_NORM_WORDS_OFF 14336
#define SMEM_NORM_WORDS_STAGE_BYTES 49216
#define SMEM_NORM_WORDS_STRIDE 49216
#define SMEM_ATOM_WORDS_OFF 14336
#define SMEM_ATOM_WORDS_STAGE_BYTES 32768
#define SMEM_ATOM_WORDS_STRIDE 32768
#define SMEM_TOKEN_SCALE_WORDS_OFF 47104
#define SMEM_TOKEN_SCALE_WORDS_STAGE_BYTES 2048
#define SMEM_TOKEN_SCALE_WORDS_STRIDE 2048
#define SMEM_PLANE_WORDS_OFF 49152
#define SMEM_PLANE_WORDS_STAGE_BYTES 2112
#define SMEM_PLANE_WORDS_STRIDE 2112
#define SMEM_SLOT_WEIGHTS_OFF 51264
#define SMEM_SLOT_WEIGHTS_STAGE_BYTES 512
#define SMEM_SLOT_WEIGHTS_STRIDE 512
#define SMEM_ROUTER_WORDS_OFF 64512
#define SMEM_ROUTER_WORDS_STAGE_BYTES 24576
#define SMEM_ROUTER_WORDS_STRIDE 24576
#define SMEM_ROUTER_BF16_OFF 64512
#define SMEM_ROUTER_BF16_STAGE_BYTES 24576
#define SMEM_ROUTER_BF16_STRIDE 24576
#define SMEM_LOGITS_OFF 64512
#define SMEM_LOGITS_STAGE_BYTES 4096
#define SMEM_LOGITS_STRIDE 4096
#define SMEM_CORRECTED_OFF 68608
#define SMEM_CORRECTED_STAGE_BYTES 4096
#define SMEM_CORRECTED_STRIDE 4096
#define SMEM_SCORES_OFF 72704
#define SMEM_SCORES_STAGE_BYTES 4096
#define SMEM_SCORES_STRIDE 4096
#define SMEM_X_WORDS_OFF 64512
#define SMEM_X_WORDS_STAGE_BYTES 24576
#define SMEM_X_WORDS_STRIDE 24576
#define SMEM_X_SCALES_OFF 89088
#define SMEM_X_SCALES_STAGE_BYTES 1536
#define SMEM_X_SCALES_STRIDE 1536
#define SMEM_X_SCALE_WORDS_OFF 89088
#define SMEM_X_SCALE_WORDS_STAGE_BYTES 1536
#define SMEM_X_SCALE_WORDS_STRIDE 1536
#define SMEM_XOP_BYTES_OFF 64512
#define SMEM_XOP_BYTES_STAGE_BYTES 24576
#define SMEM_XOP_BYTES_STRIDE 24576
#define SMEM_SHARED_DOWN_BYTES_OFF 64512
#define SMEM_SHARED_DOWN_BYTES_STAGE_BYTES 24576
#define SMEM_SHARED_DOWN_BYTES_STRIDE 24576
#define SMEM_SHARED_DOWN_WORDS_OFF 64512
#define SMEM_SHARED_DOWN_WORDS_STAGE_BYTES 24576
#define SMEM_SHARED_DOWN_WORDS_STRIDE 24576
#define SMEM_RING_OFF 91136
#define SMEM_RING_STAGE_BYTES 114688
#define SMEM_RING_STRIDE 114688
#define SMEM_RING_WORDS_OFF 91136
#define SMEM_RING_WORDS_STAGE_BYTES 114688
#define SMEM_RING_WORDS_STRIDE 114688
#define SMEM_SMEM_UP_W_OFF 91136
#define SMEM_SMEM_UP_W_STAGE_BYTES 16384
#define SMEM_SMEM_UP_W_STRIDE 18432
#define SMEM_SMEM_UP_X_OFF 64512
#define SMEM_SMEM_UP_X_STAGE_BYTES 1024
#define SMEM_SMEM_UP_X_STRIDE 1024
#define SMEM_SMEM_DN_W_OFF 91136
#define SMEM_SMEM_DN_W_STAGE_BYTES 6144
#define SMEM_SMEM_DN_W_STRIDE 7168
#define SMEM_SMEM_DN_A_OFF 14336
#define SMEM_SMEM_DN_A_STAGE_BYTES 16384
#define SMEM_SMEM_DN_A_STRIDE 1024
#define SMEM_SFA_STAGE_OFF 205824
#define SMEM_SFA_STAGE_STAGE_BYTES 2048
#define SMEM_SFA_STAGE_STRIDE 64
#define SMEM_SFB_STAGE_OFF 208896
#define SMEM_SFB_STAGE_STAGE_BYTES 2048
#define SMEM_SFB_STAGE_STRIDE 2048
#define SMEM_SFA_WORDS_OFF 205824
#define SMEM_SFA_WORDS_STAGE_BYTES 2496
#define SMEM_SFA_WORDS_STRIDE 2496
#define SMEM_SFB_WORDS_OFF 208896
#define SMEM_SFB_WORDS_STAGE_BYTES 16384
#define SMEM_SFB_WORDS_STRIDE 16384
#define SMEM_LOGITS_WORDS_OFF 64512
#define SMEM_LOGITS_WORDS_STAGE_BYTES 4096
#define SMEM_LOGITS_WORDS_STRIDE 4096
#define SMEM_TOTAL 225280
#define THREADS 448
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


__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_bs(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}


union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};

__device__ __forceinline__ void incr_smem_desc_lo(uint64_t& smem_desc, uint32_t offset) {
    MmaSmemDesc tmp;
    tmp.u64 = smem_desc;
    tmp.u32[0] += offset;
    smem_desc = tmp.u64;
}


__device__ __forceinline__ void elect_commit(int mbar_addr) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(mbar_addr));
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


__device__ __forceinline__ void tmem_ld_x16(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7,"
        "  %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
          "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
          "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15])
        : "r"(tmem_addr));
}


__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ void fma_f32x2_inplace(float2* a, float2 b, float2 c) {
    unsigned long long r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(r)
        : "l"(*(unsigned long long*)a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    *(unsigned long long*)a = r;
}

__device__ __forceinline__ void fma_f32x2_noftz_inplace(float2* a, float2 b, float2 c) {
    unsigned long long r;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(r)
        : "l"(*(unsigned long long*)a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    *(unsigned long long*)a = r;
}

__device__ __forceinline__ void mul_f32x2_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ void add_f32x2_inplace(float2* a, float2 b) {
    asm("add.rn.ftz.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ void add_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("add.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ void sub_f32x2_inplace(float2* a, float2 b) {
    asm("sub.rn.ftz.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ void sub_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("sub.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    float2 r;
    asm("add.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 sub_f32x2(float2 a, float2 b) {
    float2 r;
    asm("sub.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 sub_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("sub.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ void fma_scale_x32(
    float* sv, const float2* scale2, const float2* neg_max2)
{
    float2* sv_2 = reinterpret_cast<float2*>(sv);
    #pragma unroll
    for (int j = 0; j < 16; j++)
        fma_f32x2_inplace(&sv_2[j], *scale2, *neg_max2);
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rn.ftz.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 add_f32x2_rn_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rn_ftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rz_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rz_ftz(float2 a, float2 b) {
    float2 r;
    asm("add.rz.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rm_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rm.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rm_ftz(float2 a, float2 b) {
    float2 r;
    asm("add.rm.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rp_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rp.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 add_f32x2_rp_ftz(float2 a, float2 b) {
    float2 r;
    asm("add.rp.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rn_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rn_ftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rz_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rz_ftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rz.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rm_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rm.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rm_ftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rm.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rp_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rp.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_rp_ftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rp.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rn_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rn_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rn.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rn_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rn_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rn.ftz.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rz_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rz_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rz.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rz_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rz.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rz_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rz.ftz.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rm_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rm.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rm_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rm.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rm_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rm.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rm_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rm.ftz.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rp_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rp.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rp_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rp.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rp_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rp.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

__device__ __forceinline__ float2 fma_sub_f32x2_rp_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm volatile("{\n\t"
        ".reg .f32 _c0, _c1;\n\t"
        ".reg .b64 _neg_c;\n\t"
        "mov.b64 {_c0, _c1}, %3;\n\t"
        "neg.f32 _c0, _c0;\n\t"
        "neg.f32 _c1, _c1;\n\t"
        "mov.b64 _neg_c, {_c0, _c1};\n\t"
        "fma.rp.ftz.f32x2 %0, %1, %2, _neg_c;\n\t"
        "}\n"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}


__device__ __forceinline__ uint64_t make_sf_cp_desc_sbo128(int addr) {
    const int SBO = 128;
    return desc_encode(addr)
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL);
}


__device__ __forceinline__ uint64_t make_sf_cp_desc_lo_sbo128(int lo) {
    const int SBO = 128;
    return (uint64_t)(uint32_t)lo
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL);
}


__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4(
    int taddr, uint64_t s_desc) {
    asm volatile(
        "tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
        :: "r"(taddr), "l"(s_desc));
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


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tmem_ld_x8(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(tmem_addr));
}


__device__ __forceinline__ void tmem_ld_x8_wait(float* dst, int addr) {
    tmem_ld_x8(dst, addr);
    asm volatile("tcgen05.wait::ld.sync.aligned;");
}


__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;"
        : "=r"(result) : "r"(val));
    return result;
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

__global__ __launch_bounds__(448, 1) void
kernel_glm53_fused_moe_q4_nvfp4(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Gamma, __nv_bfloat16* __restrict__ RouterWeight, float* __restrict__ CorrectionBias, uint8_t* __restrict__ RoutedUp, uint8_t* __restrict__ RoutedDown, uint8_t* __restrict__ SharedUp, uint8_t* __restrict__ SharedDown, float* __restrict__ ExpertScales, float* __restrict__ RouterLogits, uint8_t* __restrict__ Activation, __nv_bfloat16* __restrict__ SharedActivation, int* __restrict__ RouteIds, float* __restrict__ RouteWeights, __nv_bfloat16* __restrict__ LocalO, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define x_full_addr (mbar_base + 0)
    #define rows_full_addr (mbar_base + 8)
    #define route_full_addr (mbar_base + 16)
    #define union_full_addr (mbar_base + 24)
    #define xq_ready_addr (mbar_base + 32)
    #define up_full_addr (mbar_base + 40)
    #define up_free_addr (mbar_base + 88)
    #define up_sf_full_addr (mbar_base + 136)
    #define acc_ready_addr (mbar_base + 184)
    #define turn_odd_addr (mbar_base + 192)
    #define turn_even_addr (mbar_base + 200)
    #define planes_stored_addr (mbar_base + 208)
    #define planes_full_addr (mbar_base + 216)
    #define shared_down_full_addr (mbar_base + 224)
    #define dn_full_addr (mbar_base + 232)
    #define dn_free_addr (mbar_base + 360)
    #define dn_sf_full_addr (mbar_base + 488)
    #define dn_sf_free_addr (mbar_base + 552)
    #define d_full_addr (mbar_base + 616)
    #define d_free_addr (mbar_base + 664)
    #define routed_done_addr (mbar_base + 760)
    #define weights_ready_addr (mbar_base + 768)
    #define sh_full_addr (mbar_base + 776)
    #define sh_empty_addr (mbar_base + 800)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    float* scratch = reinterpret_cast<float*>(smem_raw + 1024);
    const int scratch_addr = smem + 1024;
    int* first_lane = reinterpret_cast<int*>(smem_raw + 5120);
    const int first_lane_addr = smem + 5120;
    int* route_ids = reinterpret_cast<int*>(smem_raw + 9216);
    const int route_ids_addr = smem + 9216;
    float* route_weights = reinterpret_cast<float*>(smem_raw + 9344);
    const int route_weights_addr = smem + 9344;
    int* union_ids = reinterpret_cast<int*>(smem_raw + 9472);
    const int union_ids_addr = smem + 9472;
    float* union_route = reinterpret_cast<float*>(smem_raw + 9600);
    const int union_route_addr = smem + 9600;
    int* union_count = reinterpret_cast<int*>(smem_raw + 10112);
    const int union_count_addr = smem + 10112;
    unsigned int* epoch_slot = reinterpret_cast<unsigned int*>(smem_raw + 10116);
    const int epoch_slot_addr = smem + 10116;
    unsigned int* copy_ns = reinterpret_cast<unsigned int*>(smem_raw + 10120);
    const int copy_ns_addr = smem + 10120;
    __nv_bfloat16* residual = reinterpret_cast<__nv_bfloat16*>(smem_raw + 10240);
    const int residual_addr = smem + 10240;
    __nv_bfloat16* local_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 10624);
    const int local_o_addr = smem + 10624;
    unsigned int* local_o_words = reinterpret_cast<unsigned int*>(smem_raw + 10624);
    const int local_o_words_addr = smem + 10624;
    unsigned int* received_words = reinterpret_cast<unsigned int*>(smem_raw + 11008);
    const int received_words_addr = smem + 11008;
    __nv_bfloat16* norm = reinterpret_cast<__nv_bfloat16*>(smem_raw + 14336);
    const int norm_addr = smem + 14336;
    unsigned int* norm_words = reinterpret_cast<unsigned int*>(smem_raw + 14336);
    const int norm_words_addr = smem + 14336;
    unsigned int* atom_words = reinterpret_cast<unsigned int*>(smem_raw + 14336);
    const int atom_words_addr = smem + 14336;
    unsigned int* token_scale_words = reinterpret_cast<unsigned int*>(smem_raw + 47104);
    const int token_scale_words_addr = smem + 47104;
    unsigned int* plane_words = reinterpret_cast<unsigned int*>(smem_raw + 49152);
    const int plane_words_addr = smem + 49152;
    float* slot_weights = reinterpret_cast<float*>(smem_raw + 51264);
    const int slot_weights_addr = smem + 51264;
    unsigned int* router_words = reinterpret_cast<unsigned int*>(smem_raw + 64512);
    const int router_words_addr = smem + 64512;
    __nv_bfloat16* router_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 64512);
    const int router_bf16_addr = smem + 64512;
    float* logits = reinterpret_cast<float*>(smem_raw + 64512);
    const int logits_addr = smem + 64512;
    float* corrected = reinterpret_cast<float*>(smem_raw + 68608);
    const int corrected_addr = smem + 68608;
    float* scores = reinterpret_cast<float*>(smem_raw + 72704);
    const int scores_addr = smem + 72704;
    unsigned int* x_words = reinterpret_cast<unsigned int*>(smem_raw + 64512);
    const int x_words_addr = smem + 64512;
    uint8_t* x_scales = reinterpret_cast<uint8_t*>(smem_raw + 89088);
    const int x_scales_addr = smem + 89088;
    unsigned int* x_scale_words = reinterpret_cast<unsigned int*>(smem_raw + 89088);
    const int x_scale_words_addr = smem + 89088;
    uint8_t* xop_bytes = reinterpret_cast<uint8_t*>(smem_raw + 64512);
    const int xop_bytes_addr = smem + 64512;
    uint8_t* shared_down_bytes = reinterpret_cast<uint8_t*>(smem_raw + 64512);
    const int shared_down_bytes_addr = smem + 64512;
    unsigned int* shared_down_words = reinterpret_cast<unsigned int*>(smem_raw + 64512);
    const int shared_down_words_addr = smem + 64512;
    uint8_t* ring = reinterpret_cast<uint8_t*>(smem_raw + 91136);
    const int ring_addr = smem + 91136;
    unsigned int* ring_words = reinterpret_cast<unsigned int*>(smem_raw + 91136);
    const int ring_words_addr = smem + 91136;
    uint8_t* smem_up_w = reinterpret_cast<uint8_t*>(smem_raw + 91136);
    const int smem_up_w_addr = smem + 91136;
    uint8_t* smem_up_x = reinterpret_cast<uint8_t*>(smem_raw + 64512);
    const int smem_up_x_addr = smem + 64512;
    uint8_t* smem_dn_w = reinterpret_cast<uint8_t*>(smem_raw + 91136);
    const int smem_dn_w_addr = smem + 91136;
    uint8_t* smem_dn_a = reinterpret_cast<uint8_t*>(smem_raw + 14336);
    const int smem_dn_a_addr = smem + 14336;
    uint8_t* sfa_stage = reinterpret_cast<uint8_t*>(smem_raw + 205824);
    const int sfa_stage_addr = smem + 205824;
    uint8_t* sfb_stage = reinterpret_cast<uint8_t*>(smem_raw + 208896);
    const int sfb_stage_addr = smem + 208896;
    unsigned int* sfa_words = reinterpret_cast<unsigned int*>(smem_raw + 205824);
    const int sfa_words_addr = smem + 205824;
    unsigned int* sfb_words = reinterpret_cast<unsigned int*>(smem_raw + 208896);
    const int sfb_words_addr = smem + 208896;
    unsigned int* logits_words = reinterpret_cast<unsigned int*>(smem_raw + 64512);
    const int logits_words_addr = smem + 64512;

    // Mbarrier init (24 pipeline groups, 0 ordered-sequence groups, 103 barriers)
    // Mbarriers at smem_raw[0..824)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // x_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // rows_full: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // route_full: 1 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            // union_full: 1 barriers, init_count=1
            mbarrier_init(smem + 24, 1);
            // xq_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            // up_full: 6 barriers, init_count=1
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            // up_free: 6 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            // up_sf_full: 6 barriers, init_count=4
            mbarrier_init(smem + 136, 4);
            mbarrier_init(smem + 144, 4);
            mbarrier_init(smem + 152, 4);
            mbarrier_init(smem + 160, 4);
            mbarrier_init(smem + 168, 4);
            mbarrier_init(smem + 176, 4);
            // acc_ready: 1 barriers, init_count=2
            mbarrier_init(smem + 184, 2);
            // turn_odd: 1 barriers, init_count=1
            mbarrier_init(smem + 192, 1);
            // turn_even: 1 barriers, init_count=1
            mbarrier_init(smem + 200, 1);
            // planes_stored: 1 barriers, init_count=4
            mbarrier_init(smem + 208, 4);
            // planes_full: 1 barriers, init_count=96
            mbarrier_init(smem + 216, 96);
            // shared_down_full: 1 barriers, init_count=1
            mbarrier_init(smem + 224, 1);
            // dn_full: 16 barriers, init_count=1
            mbarrier_init(smem + 232, 1);
            mbarrier_init(smem + 240, 1);
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            mbarrier_init(smem + 264, 1);
            mbarrier_init(smem + 272, 1);
            mbarrier_init(smem + 280, 1);
            mbarrier_init(smem + 288, 1);
            mbarrier_init(smem + 296, 1);
            mbarrier_init(smem + 304, 1);
            mbarrier_init(smem + 312, 1);
            mbarrier_init(smem + 320, 1);
            mbarrier_init(smem + 328, 1);
            mbarrier_init(smem + 336, 1);
            mbarrier_init(smem + 344, 1);
            mbarrier_init(smem + 352, 1);
            // dn_free: 16 barriers, init_count=1
            mbarrier_init(smem + 360, 1);
            mbarrier_init(smem + 368, 1);
            mbarrier_init(smem + 376, 1);
            mbarrier_init(smem + 384, 1);
            mbarrier_init(smem + 392, 1);
            mbarrier_init(smem + 400, 1);
            mbarrier_init(smem + 408, 1);
            mbarrier_init(smem + 416, 1);
            mbarrier_init(smem + 424, 1);
            mbarrier_init(smem + 432, 1);
            mbarrier_init(smem + 440, 1);
            mbarrier_init(smem + 448, 1);
            mbarrier_init(smem + 456, 1);
            mbarrier_init(smem + 464, 1);
            mbarrier_init(smem + 472, 1);
            mbarrier_init(smem + 480, 1);
            // dn_sf_full: 8 barriers, init_count=1
            mbarrier_init(smem + 488, 1);
            mbarrier_init(smem + 496, 1);
            mbarrier_init(smem + 504, 1);
            mbarrier_init(smem + 512, 1);
            mbarrier_init(smem + 520, 1);
            mbarrier_init(smem + 528, 1);
            mbarrier_init(smem + 536, 1);
            mbarrier_init(smem + 544, 1);
            // dn_sf_free: 8 barriers, init_count=1
            mbarrier_init(smem + 552, 1);
            mbarrier_init(smem + 560, 1);
            mbarrier_init(smem + 568, 1);
            mbarrier_init(smem + 576, 1);
            mbarrier_init(smem + 584, 1);
            mbarrier_init(smem + 592, 1);
            mbarrier_init(smem + 600, 1);
            mbarrier_init(smem + 608, 1);
            // d_full: 6 barriers, init_count=1
            mbarrier_init(smem + 616, 1);
            mbarrier_init(smem + 624, 1);
            mbarrier_init(smem + 632, 1);
            mbarrier_init(smem + 640, 1);
            mbarrier_init(smem + 648, 1);
            mbarrier_init(smem + 656, 1);
            // d_free: 12 barriers, init_count=2
            mbarrier_init(smem + 664, 2);
            mbarrier_init(smem + 672, 2);
            mbarrier_init(smem + 680, 2);
            mbarrier_init(smem + 688, 2);
            mbarrier_init(smem + 696, 2);
            mbarrier_init(smem + 704, 2);
            mbarrier_init(smem + 712, 2);
            mbarrier_init(smem + 720, 2);
            mbarrier_init(smem + 728, 2);
            mbarrier_init(smem + 736, 2);
            mbarrier_init(smem + 744, 2);
            mbarrier_init(smem + 752, 2);
            // routed_done: 1 barriers, init_count=2
            mbarrier_init(smem + 760, 2);
            // weights_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 768, 1);
            // sh_full: 3 barriers, init_count=1
            mbarrier_init(smem + 776, 1);
            mbarrier_init(smem + 784, 1);
            mbarrier_init(smem + 792, 1);
            // sh_empty: 3 barriers, init_count=256
            mbarrier_init(smem + 800, 256);
            mbarrier_init(smem + 808, 256);
            mbarrier_init(smem + 816, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 480 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 824);
    if (warp == 0) {
        int _tmem_hold = smem + 824;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_up_acc = taddr;
    const int tmem_up_w_sf = taddr + 16;
    const int tmem_up_x_sf = taddr + 112;
    const int tmem_dn_acc = taddr;
    const int tmem_dn_sfa = taddr + 288;
    const int tmem_dn_sfb = taddr + 384;

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            if (warp == 0) {
                if (elect_sync()) {
                    {
                        asm volatile("griddepcontrol.wait;" ::: "memory");
                    }
                    mbarrier_arrive_expect_tx(x_full_addr, 49152);
                    #pragma unroll
                    for (int token = 0; token < 4; token++) {
                        cp_async_bulk_gmem2smem(norm_addr + (unsigned int)(token * 6152 * 2), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)(token * 6144) * (unsigned long long)2)), 12288, x_full_addr);
                    }
                    if (bid < 128) {
                        unsigned long long l2_range_policy_0;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0) : "l"(RouterWeight), "r"(3145728), "r"(3145728));
                        mbarrier_arrive_expect_tx(rows_full_addr, 24576);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(router_bf16_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(RouterWeight) + ((unsigned long long)(bid * 2 * 6144) * (unsigned long long)2))), "r"((uint32_t)(24576)),
                               "r"(rows_full_addr), "l"(l2_range_policy_0) : "memory");
                    }
                }
            }
            unsigned int raw_gamma[4];
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(Gamma + tid * 8);
                uint4* _vdst_0 = reinterpret_cast<uint4*>(&raw_gamma[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_0[_blk] = _vptr_0[_blk];
                }
            }
            unsigned int raw_gamma_0[4];
            {
                const uint4* _vptr_1 = reinterpret_cast<const uint4*>(Gamma + 2048 + tid * 8);
                uint4* _vdst_1 = reinterpret_cast<uint4*>(&raw_gamma_0[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_1[_blk] = _vptr_1[_blk];
                }
            }
            unsigned int raw_gamma_1[4];
            {
                const uint4* _vptr_2 = reinterpret_cast<const uint4*>(Gamma + 4096 + tid * 8);
                uint4* _vdst_2 = reinterpret_cast<uint4*>(&raw_gamma_1[0]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_2[_blk] = _vptr_2[_blk];
                }
            }
            float early_bias = CorrectionBias[tid];
            asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            mbarrier_wait(x_full_addr, 0);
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
            if (bid >= 128) {
                float values[96];
                float squares[4];
                #pragma unroll
                for (int token_1 = 0; token_1 < 4; token_1++) {
                    squares[token_1] = 0.0f;
                    unsigned int _norm_words_reg_0[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_0[_lr] = _smem_ptr[((token_1 * 6152 + tid * 8) / 2) + _lr];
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
                        values[token_1 * 24 + item] = _norm_words_reg_0_f32[item];
                        float _fma_3 = __fmaf_rn(_norm_words_reg_0_f32[item], _norm_words_reg_0_f32[item], squares[token_1]);
                        squares[token_1] = _fma_3;
                    }
                    unsigned int _norm_words_reg_1[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_1[_lr] = _smem_ptr[((token_1 * 6152 + 2048 + tid * 8) / 2) + _lr];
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
                        values[token_1 * 24 + (8 + item_1)] = _norm_words_reg_1_f32[item_1];
                        float _fma_4 = __fmaf_rn(_norm_words_reg_1_f32[item_1], _norm_words_reg_1_f32[item_1], squares[token_1]);
                        squares[token_1] = _fma_4;
                    }
                    unsigned int _norm_words_reg_2[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_2[_lr] = _smem_ptr[((token_1 * 6152 + 4096 + tid * 8) / 2) + _lr];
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
                        values[token_1 * 24 + (16 + item_2)] = _norm_words_reg_2_f32[item_2];
                        float _fma_5 = __fmaf_rn(_norm_words_reg_2_f32[item_2], _norm_words_reg_2_f32[item_2], squares[token_1]);
                        squares[token_1] = _fma_5;
                    }
                }
                int upper = lane & 16;
                int upper_0 = lane & 8;
                float reduced[2];
                float kept = squares[0];
                float sent = squares[2];
                if (upper != 0) {
                    kept = squares[2];
                    sent = squares[0];
                }
                float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, sent, 16);
                reduced[0] = kept + _shfl_xor_0;
                float kept_1 = squares[1];
                float sent_2 = squares[3];
                if (upper != 0) {
                    kept_1 = squares[3];
                    sent_2 = squares[1];
                }
                float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, sent_2, 16);
                reduced[1] = kept_1 + _shfl_xor_1;
                float last = reduced[0];
                float other = reduced[1];
                if (upper_0 != 0) {
                    last = reduced[1];
                    other = reduced[0];
                }
                float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, other, 8);
                last = last + _shfl_xor_2;
                float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, last, 4);
                last = last + _shfl_xor_3;
                float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, last, 2);
                last = last + _shfl_xor_4;
                float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, last, 1);
                last = last + _shfl_xor_5;
                if ((lane & 7) == 0) {
                    scratch[(lane >> 3 & 3) * 8 + warp] = last;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float inverses[4];
                #pragma unroll
                for (int token_2 = 0; token_2 < 4; token_2++) {
                    float total = scratch[token_2 * 8];
                    #pragma unroll
                    for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                        total = total + scratch[token_2 * 8 + warp_1];
                    }
                    float _fdiv_rn_0 = __fdiv_rn(total, 6144.0f);
                    inverses[token_2] = _fdiv_rn_0;
                }
                #pragma unroll
                for (int token_3 = 0; token_3 < 4; token_3++) {
                    float _rsqrt_0 = rsqrtf(inverses[token_3] + 1e-05f);
                    inverses[token_3] = _rsqrt_0;
                }
                #pragma unroll
                for (int token_4 = 0; token_4 < 4; token_4++) {
                    float normalized[8];
                    #pragma unroll
                    for (int item_3 = 0; item_3 < 8; item_3++) {
                        normalized[item_3] = values[token_4 * 24 + item_3] * inverses[token_4] * raw_gamma_f32[item_3];
                    }
                    unsigned int packed[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized[_lp*2 + 0], normalized[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((token_4 * 6152 + tid * 8) * 2)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                    float normalized_0[8];
                    #pragma unroll
                    for (int item_4 = 0; item_4 < 8; item_4++) {
                        normalized_0[item_4] = values[token_4 * 24 + (8 + item_4)] * inverses[token_4] * raw_gamma_0_f32[item_4];
                    }
                    unsigned int packed_1[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized_0[_lp*2 + 0], normalized_0[_lp*2+1 + 0]));
                        packed_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((token_4 * 6152 + 2048 + tid * 8) * 2)), "r"(packed_1[0]), "r"(packed_1[1]), "r"(packed_1[2]), "r"(packed_1[3]) : "memory");
                    float normalized_2[8];
                    #pragma unroll
                    for (int item_5 = 0; item_5 < 8; item_5++) {
                        normalized_2[item_5] = values[token_4 * 24 + (16 + item_5)] * inverses[token_4] * raw_gamma_1_f32[item_5];
                    }
                    unsigned int packed_3[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normalized_2[_lp*2 + 0], normalized_2[_lp*2+1 + 0]));
                        packed_3[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((token_4 * 6152 + 4096 + tid * 8) * 2)), "r"(packed_3[0]), "r"(packed_3[1]), "r"(packed_3[2]), "r"(packed_3[3]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
            }
            if (bid >= 128) {
                asm volatile("barrier.sync 11, 384;" ::: "memory");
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
                    int slot = page % 3;
                    mbarrier_wait(sh_full_addr + (slot) * 8, page / 3 % 2);
                    int k0 = page * 512 + warp * 64;
                    unsigned int pair_even[4];
                    unsigned int pair_odd[4];
                    int token_5 = lane % 4;
                    int column = k0 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_even[0]), "=r"(pair_even[1]), "=r"(pair_even[2]), "=r"(pair_even[3])
                        : "r"(norm_words_addr + (unsigned int)((token_5 * 3076 + column / 2) * 4))
                        : "memory");
                    int token_0 = lane % 4;
                    int column_1 = k0 + 32 + lane / 8 * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(pair_odd[0]), "=r"(pair_odd[1]), "=r"(pair_odd[2]), "=r"(pair_odd[3])
                        : "r"(norm_words_addr + (unsigned int)((token_0 * 3076 + column_1 / 2) * 4))
                        : "memory");
                    unsigned int _ring_words_reg_0[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_0[_lr] = _smem_ptr[(slot * 8192 + warp * 4 * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_words_reg_0[0]), "r"(_ring_words_reg_0[1]), "r"(_ring_words_reg_0[2]), "r"(_ring_words_reg_0[3]), "r"(pair_even[0]), "r"(pair_even[1]));
                    unsigned int _ring_words_reg_1[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_1[_lr] = _smem_ptr[(slot * 8192 + (8 + warp) * 4 * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_words_reg_1[0]), "r"(_ring_words_reg_1[1]), "r"(_ring_words_reg_1[2]), "r"(_ring_words_reg_1[3]), "r"(pair_even[0]), "r"(pair_even[1]));
                    unsigned int _ring_words_reg_2[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_2[_lr] = _smem_ptr[(slot * 8192 + (warp * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_words_reg_2[0]), "r"(_ring_words_reg_2[1]), "r"(_ring_words_reg_2[2]), "r"(_ring_words_reg_2[3]), "r"(pair_even[2]), "r"(pair_even[(2) + 1]));
                    unsigned int _ring_words_reg_3[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_3[_lr] = _smem_ptr[(slot * 8192 + ((8 + warp) * 4 + 1) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_words_reg_3[0]), "r"(_ring_words_reg_3[1]), "r"(_ring_words_reg_3[2]), "r"(_ring_words_reg_3[3]), "r"(pair_even[2]), "r"(pair_even[(2) + 1]));
                    unsigned int _ring_words_reg_4[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_4[_lr] = _smem_ptr[(slot * 8192 + (warp * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_words_reg_4[0]), "r"(_ring_words_reg_4[1]), "r"(_ring_words_reg_4[2]), "r"(_ring_words_reg_4[3]), "r"(pair_odd[0]), "r"(pair_odd[1]));
                    unsigned int _ring_words_reg_5[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_5[_lr] = _smem_ptr[(slot * 8192 + ((8 + warp) * 4 + 2) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_words_reg_5[0]), "r"(_ring_words_reg_5[1]), "r"(_ring_words_reg_5[2]), "r"(_ring_words_reg_5[3]), "r"(pair_odd[0]), "r"(pair_odd[1]));
                    unsigned int _ring_words_reg_6[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_6[_lr] = _smem_ptr[(slot * 8192 + (warp * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                        : "r"(_ring_words_reg_6[0]), "r"(_ring_words_reg_6[1]), "r"(_ring_words_reg_6[2]), "r"(_ring_words_reg_6[3]), "r"(pair_odd[2]), "r"(pair_odd[(2) + 1]));
                    unsigned int _ring_words_reg_7[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _ring_words_reg_7[_lr] = _smem_ptr[(slot * 8192 + ((8 + warp) * 4 + 3) * 128 + lane * 4) + _lr];
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                        : "r"(_ring_words_reg_7[0]), "r"(_ring_words_reg_7[1]), "r"(_ring_words_reg_7[2]), "r"(_ring_words_reg_7[3]), "r"(pair_odd[2]), "r"(pair_odd[(2) + 1]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(sh_empty_addr + (slot) * 8);
                }
                int group = lane / 4;
                if (lane % 4 < 2) {
                    int base = warp * 129 + group;
                    #pragma unroll
                    for (int m_1 = 0; m_1 < 2; m_1++) {
                        scratch[base + lane % 4 * 2 % 4 * 32 + m_1 * 16] = accum[m_1 * 4];
                        scratch[base + (lane % 4 * 2 % 4 + 1) * 32 + m_1 * 16] = accum[m_1 * 4 + 1];
                        scratch[base + lane % 4 * 2 % 4 * 32 + m_1 * 16 + 8] = accum[m_1 * 4 + 2];
                        scratch[base + (lane % 4 * 2 % 4 + 1) * 32 + m_1 * 16 + 8] = accum[m_1 * 4 + 3];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 64) {
                    int token_6 = tid / 16;
                    int row = tid % 16;
                    float gate = scratch[token_6 * 32 + row];
                    float up = scratch[token_6 * 32 + 16 + row];
                    #pragma unroll
                    for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                        gate = gate + scratch[warp_2 * 129 + token_6 * 32 + row];
                        up = up + scratch[warp_2 * 129 + token_6 * 32 + 16 + row];
                    }
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(gate);
                    gate = (float)_cvt_bf16_0;
                    __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(up);
                    up = (float)_cvt_bf16_1;
                    float _exp2_0 = approx_exp2((-gate) * 1.4426950408889634f);
                    float _rcp_0 = __frcp_rn(1.0f + _exp2_0);
                    float silu = gate * _rcp_0;
                    SharedActivation[token_6 * 256 + (bid - 128) * 16 + row] = silu * up;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("fence.release.gpu;" ::: "memory");
                        unsigned long long address = (unsigned long long)Flags + 46916;
                        unsigned long long pad = 32768 - (address & 32767) & 32767;
                        int base_1 = 11729 + (int)(pad >> 2) + (128 + bid - 128);
                        unsigned int _atomic_old_8 = atomicAdd(Flags + base_1, 1);
                        unsigned int _atomic_old_9 = atomicAdd(Flags + (base_1 + 1024), 1);
                        unsigned int _atomic_old_10 = atomicAdd(Flags + (144 + bid), 1);
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_11 = atomicAdd(Flags + (576 + bid), 1);
                    }
                }
            } else {
                float squares_1[4];
                float2 _f2_0 = make_float2(0.0f, 0.0f);
                float2 sums01 = _f2_0;
                float2 _f2_1 = make_float2(0.0f, 0.0f);
                float2 sums23 = _f2_1;
                unsigned int _norm_words_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_3[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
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
                        _norm_words_reg_4[_lr] = _smem_ptr[((6152 + tid * 8) / 2) + _lr];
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
                        _norm_words_reg_5[_lr] = _smem_ptr[((12304 + tid * 8) / 2) + _lr];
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
                unsigned int _norm_words_reg_6[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_6[_lr] = _smem_ptr[((18456 + tid * 8) / 2) + _lr];
                }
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
                float2 _f2_2 = make_float2(raw_gamma_f32[0], raw_gamma_f32[0]);
                float2 _f2_3 = make_float2(_norm_words_reg_3_f32[0], _norm_words_reg_4_f32[0]);
                float2 _f2_4 = make_float2(_norm_words_reg_5_f32[0], _norm_words_reg_6_f32[0]);
                sums01 = fma_f32x2_rn_ftz(_f2_3, _f2_3, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_4, _f2_4, sums23);
                float2 _mul_f32x2_0;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_0) : "l"(*(const unsigned long long*)&_f2_3), "l"(*(const unsigned long long*)&_f2_2));
                float2 _mul_f32x2_1;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_1) : "l"(*(const unsigned long long*)&_f2_4), "l"(*(const unsigned long long*)&_f2_2));
                float2 _f2_5 = make_float2(raw_gamma_f32[1], raw_gamma_f32[1]);
                float2 _f2_6 = make_float2(_norm_words_reg_3_f32[1], _norm_words_reg_4_f32[1]);
                float2 _f2_7 = make_float2(_norm_words_reg_5_f32[1], _norm_words_reg_6_f32[1]);
                sums01 = fma_f32x2_rn_ftz(_f2_6, _f2_6, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_7, _f2_7, sums23);
                float2 _mul_f32x2_2;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_2) : "l"(*(const unsigned long long*)&_f2_6), "l"(*(const unsigned long long*)&_f2_5));
                float2 _mul_f32x2_3;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_3) : "l"(*(const unsigned long long*)&_f2_7), "l"(*(const unsigned long long*)&_f2_5));
                float2 _f2_8 = make_float2(raw_gamma_f32[2], raw_gamma_f32[2]);
                float2 _f2_9 = make_float2(_norm_words_reg_3_f32[2], _norm_words_reg_4_f32[2]);
                float2 _f2_10 = make_float2(_norm_words_reg_5_f32[2], _norm_words_reg_6_f32[2]);
                sums01 = fma_f32x2_rn_ftz(_f2_9, _f2_9, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_10, _f2_10, sums23);
                float2 _mul_f32x2_4;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_4) : "l"(*(const unsigned long long*)&_f2_9), "l"(*(const unsigned long long*)&_f2_8));
                float2 _mul_f32x2_5;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_5) : "l"(*(const unsigned long long*)&_f2_10), "l"(*(const unsigned long long*)&_f2_8));
                float2 _f2_11 = make_float2(raw_gamma_f32[3], raw_gamma_f32[3]);
                float2 _f2_12 = make_float2(_norm_words_reg_3_f32[3], _norm_words_reg_4_f32[3]);
                float2 _f2_13 = make_float2(_norm_words_reg_5_f32[3], _norm_words_reg_6_f32[3]);
                sums01 = fma_f32x2_rn_ftz(_f2_12, _f2_12, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_13, _f2_13, sums23);
                float2 _mul_f32x2_6;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_6) : "l"(*(const unsigned long long*)&_f2_12), "l"(*(const unsigned long long*)&_f2_11));
                float2 _mul_f32x2_7;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_7) : "l"(*(const unsigned long long*)&_f2_13), "l"(*(const unsigned long long*)&_f2_11));
                float2 _f2_14 = make_float2(raw_gamma_f32[4], raw_gamma_f32[4]);
                float2 _f2_15 = make_float2(_norm_words_reg_3_f32[4], _norm_words_reg_4_f32[4]);
                float2 _f2_16 = make_float2(_norm_words_reg_5_f32[4], _norm_words_reg_6_f32[4]);
                sums01 = fma_f32x2_rn_ftz(_f2_15, _f2_15, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_16, _f2_16, sums23);
                float2 _mul_f32x2_8;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_8) : "l"(*(const unsigned long long*)&_f2_15), "l"(*(const unsigned long long*)&_f2_14));
                float2 _mul_f32x2_9;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_9) : "l"(*(const unsigned long long*)&_f2_16), "l"(*(const unsigned long long*)&_f2_14));
                float2 _f2_17 = make_float2(raw_gamma_f32[5], raw_gamma_f32[5]);
                float2 _f2_18 = make_float2(_norm_words_reg_3_f32[5], _norm_words_reg_4_f32[5]);
                float2 _f2_19 = make_float2(_norm_words_reg_5_f32[5], _norm_words_reg_6_f32[5]);
                sums01 = fma_f32x2_rn_ftz(_f2_18, _f2_18, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_19, _f2_19, sums23);
                float2 _mul_f32x2_10;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_10) : "l"(*(const unsigned long long*)&_f2_18), "l"(*(const unsigned long long*)&_f2_17));
                float2 _mul_f32x2_11;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_11) : "l"(*(const unsigned long long*)&_f2_19), "l"(*(const unsigned long long*)&_f2_17));
                float2 _f2_20 = make_float2(raw_gamma_f32[6], raw_gamma_f32[6]);
                float2 _f2_21 = make_float2(_norm_words_reg_3_f32[6], _norm_words_reg_4_f32[6]);
                float2 _f2_22 = make_float2(_norm_words_reg_5_f32[6], _norm_words_reg_6_f32[6]);
                sums01 = fma_f32x2_rn_ftz(_f2_21, _f2_21, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_22, _f2_22, sums23);
                float2 _mul_f32x2_12;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_12) : "l"(*(const unsigned long long*)&_f2_21), "l"(*(const unsigned long long*)&_f2_20));
                float2 _mul_f32x2_13;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_13) : "l"(*(const unsigned long long*)&_f2_22), "l"(*(const unsigned long long*)&_f2_20));
                float2 _f2_23 = make_float2(raw_gamma_f32[7], raw_gamma_f32[7]);
                float2 _f2_24 = make_float2(_norm_words_reg_3_f32[7], _norm_words_reg_4_f32[7]);
                float2 _f2_25 = make_float2(_norm_words_reg_5_f32[7], _norm_words_reg_6_f32[7]);
                sums01 = fma_f32x2_rn_ftz(_f2_24, _f2_24, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_25, _f2_25, sums23);
                float2 _mul_f32x2_14;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_14) : "l"(*(const unsigned long long*)&_f2_24), "l"(*(const unsigned long long*)&_f2_23));
                float2 _mul_f32x2_15;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_15) : "l"(*(const unsigned long long*)&_f2_25), "l"(*(const unsigned long long*)&_f2_23));
                unsigned int _norm_words_reg_7[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_7[_lr] = _smem_ptr[((2048 + tid * 8) / 2) + _lr];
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
                unsigned int _norm_words_reg_8[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_8[_lr] = _smem_ptr[((8200 + tid * 8) / 2) + _lr];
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
                unsigned int _norm_words_reg_9[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_9[_lr] = _smem_ptr[((14352 + tid * 8) / 2) + _lr];
                }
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
                unsigned int _norm_words_reg_10[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_10[_lr] = _smem_ptr[((20504 + tid * 8) / 2) + _lr];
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
                float2 _f2_26 = make_float2(raw_gamma_0_f32[0], raw_gamma_0_f32[0]);
                float2 _f2_27 = make_float2(_norm_words_reg_7_f32[0], _norm_words_reg_8_f32[0]);
                float2 _f2_28 = make_float2(_norm_words_reg_9_f32[0], _norm_words_reg_10_f32[0]);
                sums01 = fma_f32x2_rn_ftz(_f2_27, _f2_27, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_28, _f2_28, sums23);
                float2 _mul_f32x2_16;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_16) : "l"(*(const unsigned long long*)&_f2_27), "l"(*(const unsigned long long*)&_f2_26));
                float2 _mul_f32x2_17;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_17) : "l"(*(const unsigned long long*)&_f2_28), "l"(*(const unsigned long long*)&_f2_26));
                float2 _f2_29 = make_float2(raw_gamma_0_f32[1], raw_gamma_0_f32[1]);
                float2 _f2_30 = make_float2(_norm_words_reg_7_f32[1], _norm_words_reg_8_f32[1]);
                float2 _f2_31 = make_float2(_norm_words_reg_9_f32[1], _norm_words_reg_10_f32[1]);
                sums01 = fma_f32x2_rn_ftz(_f2_30, _f2_30, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_31, _f2_31, sums23);
                float2 _mul_f32x2_18;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_18) : "l"(*(const unsigned long long*)&_f2_30), "l"(*(const unsigned long long*)&_f2_29));
                float2 _mul_f32x2_19;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_19) : "l"(*(const unsigned long long*)&_f2_31), "l"(*(const unsigned long long*)&_f2_29));
                float2 _f2_32 = make_float2(raw_gamma_0_f32[2], raw_gamma_0_f32[2]);
                float2 _f2_33 = make_float2(_norm_words_reg_7_f32[2], _norm_words_reg_8_f32[2]);
                float2 _f2_34 = make_float2(_norm_words_reg_9_f32[2], _norm_words_reg_10_f32[2]);
                sums01 = fma_f32x2_rn_ftz(_f2_33, _f2_33, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_34, _f2_34, sums23);
                float2 _mul_f32x2_20;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_20) : "l"(*(const unsigned long long*)&_f2_33), "l"(*(const unsigned long long*)&_f2_32));
                float2 _mul_f32x2_21;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_21) : "l"(*(const unsigned long long*)&_f2_34), "l"(*(const unsigned long long*)&_f2_32));
                float2 _f2_35 = make_float2(raw_gamma_0_f32[3], raw_gamma_0_f32[3]);
                float2 _f2_36 = make_float2(_norm_words_reg_7_f32[3], _norm_words_reg_8_f32[3]);
                float2 _f2_37 = make_float2(_norm_words_reg_9_f32[3], _norm_words_reg_10_f32[3]);
                sums01 = fma_f32x2_rn_ftz(_f2_36, _f2_36, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_37, _f2_37, sums23);
                float2 _mul_f32x2_22;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_22) : "l"(*(const unsigned long long*)&_f2_36), "l"(*(const unsigned long long*)&_f2_35));
                float2 _mul_f32x2_23;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_23) : "l"(*(const unsigned long long*)&_f2_37), "l"(*(const unsigned long long*)&_f2_35));
                float2 _f2_38 = make_float2(raw_gamma_0_f32[4], raw_gamma_0_f32[4]);
                float2 _f2_39 = make_float2(_norm_words_reg_7_f32[4], _norm_words_reg_8_f32[4]);
                float2 _f2_40 = make_float2(_norm_words_reg_9_f32[4], _norm_words_reg_10_f32[4]);
                sums01 = fma_f32x2_rn_ftz(_f2_39, _f2_39, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_40, _f2_40, sums23);
                float2 _mul_f32x2_24;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_24) : "l"(*(const unsigned long long*)&_f2_39), "l"(*(const unsigned long long*)&_f2_38));
                float2 _mul_f32x2_25;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_25) : "l"(*(const unsigned long long*)&_f2_40), "l"(*(const unsigned long long*)&_f2_38));
                float2 _f2_41 = make_float2(raw_gamma_0_f32[5], raw_gamma_0_f32[5]);
                float2 _f2_42 = make_float2(_norm_words_reg_7_f32[5], _norm_words_reg_8_f32[5]);
                float2 _f2_43 = make_float2(_norm_words_reg_9_f32[5], _norm_words_reg_10_f32[5]);
                sums01 = fma_f32x2_rn_ftz(_f2_42, _f2_42, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_43, _f2_43, sums23);
                float2 _mul_f32x2_26;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_26) : "l"(*(const unsigned long long*)&_f2_42), "l"(*(const unsigned long long*)&_f2_41));
                float2 _mul_f32x2_27;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_27) : "l"(*(const unsigned long long*)&_f2_43), "l"(*(const unsigned long long*)&_f2_41));
                float2 _f2_44 = make_float2(raw_gamma_0_f32[6], raw_gamma_0_f32[6]);
                float2 _f2_45 = make_float2(_norm_words_reg_7_f32[6], _norm_words_reg_8_f32[6]);
                float2 _f2_46 = make_float2(_norm_words_reg_9_f32[6], _norm_words_reg_10_f32[6]);
                sums01 = fma_f32x2_rn_ftz(_f2_45, _f2_45, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_46, _f2_46, sums23);
                float2 _mul_f32x2_28;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_28) : "l"(*(const unsigned long long*)&_f2_45), "l"(*(const unsigned long long*)&_f2_44));
                float2 _mul_f32x2_29;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_29) : "l"(*(const unsigned long long*)&_f2_46), "l"(*(const unsigned long long*)&_f2_44));
                float2 _f2_47 = make_float2(raw_gamma_0_f32[7], raw_gamma_0_f32[7]);
                float2 _f2_48 = make_float2(_norm_words_reg_7_f32[7], _norm_words_reg_8_f32[7]);
                float2 _f2_49 = make_float2(_norm_words_reg_9_f32[7], _norm_words_reg_10_f32[7]);
                sums01 = fma_f32x2_rn_ftz(_f2_48, _f2_48, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_49, _f2_49, sums23);
                float2 _mul_f32x2_30;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_30) : "l"(*(const unsigned long long*)&_f2_48), "l"(*(const unsigned long long*)&_f2_47));
                float2 _mul_f32x2_31;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_31) : "l"(*(const unsigned long long*)&_f2_49), "l"(*(const unsigned long long*)&_f2_47));
                unsigned int _norm_words_reg_11[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_11[_lr] = _smem_ptr[((4096 + tid * 8) / 2) + _lr];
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
                unsigned int _norm_words_reg_12[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_12[_lr] = _smem_ptr[((10248 + tid * 8) / 2) + _lr];
                }
                float _norm_words_reg_12_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_12_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_12_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_12[_pair]));
                }
                unsigned int _norm_words_reg_13[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_13[_lr] = _smem_ptr[((16400 + tid * 8) / 2) + _lr];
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
                unsigned int _norm_words_reg_14[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _norm_words_reg_14[_lr] = _smem_ptr[((22552 + tid * 8) / 2) + _lr];
                }
                float _norm_words_reg_14_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_norm_words_reg_14_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_14_f32[_pair * 2])[1])
                        : "r"(_norm_words_reg_14[_pair]));
                }
                float2 _f2_50 = make_float2(raw_gamma_1_f32[0], raw_gamma_1_f32[0]);
                float2 _f2_51 = make_float2(_norm_words_reg_11_f32[0], _norm_words_reg_12_f32[0]);
                float2 _f2_52 = make_float2(_norm_words_reg_13_f32[0], _norm_words_reg_14_f32[0]);
                sums01 = fma_f32x2_rn_ftz(_f2_51, _f2_51, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_52, _f2_52, sums23);
                float2 _mul_f32x2_32;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_32) : "l"(*(const unsigned long long*)&_f2_51), "l"(*(const unsigned long long*)&_f2_50));
                float2 _mul_f32x2_33;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_33) : "l"(*(const unsigned long long*)&_f2_52), "l"(*(const unsigned long long*)&_f2_50));
                float2 _f2_53 = make_float2(raw_gamma_1_f32[1], raw_gamma_1_f32[1]);
                float2 _f2_54 = make_float2(_norm_words_reg_11_f32[1], _norm_words_reg_12_f32[1]);
                float2 _f2_55 = make_float2(_norm_words_reg_13_f32[1], _norm_words_reg_14_f32[1]);
                sums01 = fma_f32x2_rn_ftz(_f2_54, _f2_54, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_55, _f2_55, sums23);
                float2 _mul_f32x2_34;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_34) : "l"(*(const unsigned long long*)&_f2_54), "l"(*(const unsigned long long*)&_f2_53));
                float2 _mul_f32x2_35;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_35) : "l"(*(const unsigned long long*)&_f2_55), "l"(*(const unsigned long long*)&_f2_53));
                float2 _f2_56 = make_float2(raw_gamma_1_f32[2], raw_gamma_1_f32[2]);
                float2 _f2_57 = make_float2(_norm_words_reg_11_f32[2], _norm_words_reg_12_f32[2]);
                float2 _f2_58 = make_float2(_norm_words_reg_13_f32[2], _norm_words_reg_14_f32[2]);
                sums01 = fma_f32x2_rn_ftz(_f2_57, _f2_57, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_58, _f2_58, sums23);
                float2 _mul_f32x2_36;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_36) : "l"(*(const unsigned long long*)&_f2_57), "l"(*(const unsigned long long*)&_f2_56));
                float2 _mul_f32x2_37;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_37) : "l"(*(const unsigned long long*)&_f2_58), "l"(*(const unsigned long long*)&_f2_56));
                float2 _f2_59 = make_float2(raw_gamma_1_f32[3], raw_gamma_1_f32[3]);
                float2 _f2_60 = make_float2(_norm_words_reg_11_f32[3], _norm_words_reg_12_f32[3]);
                float2 _f2_61 = make_float2(_norm_words_reg_13_f32[3], _norm_words_reg_14_f32[3]);
                sums01 = fma_f32x2_rn_ftz(_f2_60, _f2_60, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_61, _f2_61, sums23);
                float2 _mul_f32x2_38;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_38) : "l"(*(const unsigned long long*)&_f2_60), "l"(*(const unsigned long long*)&_f2_59));
                float2 _mul_f32x2_39;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_39) : "l"(*(const unsigned long long*)&_f2_61), "l"(*(const unsigned long long*)&_f2_59));
                float2 _f2_62 = make_float2(raw_gamma_1_f32[4], raw_gamma_1_f32[4]);
                float2 _f2_63 = make_float2(_norm_words_reg_11_f32[4], _norm_words_reg_12_f32[4]);
                float2 _f2_64 = make_float2(_norm_words_reg_13_f32[4], _norm_words_reg_14_f32[4]);
                sums01 = fma_f32x2_rn_ftz(_f2_63, _f2_63, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_64, _f2_64, sums23);
                float2 _mul_f32x2_40;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_40) : "l"(*(const unsigned long long*)&_f2_63), "l"(*(const unsigned long long*)&_f2_62));
                float2 _mul_f32x2_41;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_41) : "l"(*(const unsigned long long*)&_f2_64), "l"(*(const unsigned long long*)&_f2_62));
                float2 _f2_65 = make_float2(raw_gamma_1_f32[5], raw_gamma_1_f32[5]);
                float2 _f2_66 = make_float2(_norm_words_reg_11_f32[5], _norm_words_reg_12_f32[5]);
                float2 _f2_67 = make_float2(_norm_words_reg_13_f32[5], _norm_words_reg_14_f32[5]);
                sums01 = fma_f32x2_rn_ftz(_f2_66, _f2_66, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_67, _f2_67, sums23);
                float2 _mul_f32x2_42;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_42) : "l"(*(const unsigned long long*)&_f2_66), "l"(*(const unsigned long long*)&_f2_65));
                float2 _mul_f32x2_43;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_43) : "l"(*(const unsigned long long*)&_f2_67), "l"(*(const unsigned long long*)&_f2_65));
                float2 _f2_68 = make_float2(raw_gamma_1_f32[6], raw_gamma_1_f32[6]);
                float2 _f2_69 = make_float2(_norm_words_reg_11_f32[6], _norm_words_reg_12_f32[6]);
                float2 _f2_70 = make_float2(_norm_words_reg_13_f32[6], _norm_words_reg_14_f32[6]);
                sums01 = fma_f32x2_rn_ftz(_f2_69, _f2_69, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_70, _f2_70, sums23);
                float2 _mul_f32x2_44;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_44) : "l"(*(const unsigned long long*)&_f2_69), "l"(*(const unsigned long long*)&_f2_68));
                float2 _mul_f32x2_45;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_45) : "l"(*(const unsigned long long*)&_f2_70), "l"(*(const unsigned long long*)&_f2_68));
                float2 _f2_71 = make_float2(raw_gamma_1_f32[7], raw_gamma_1_f32[7]);
                float2 _f2_72 = make_float2(_norm_words_reg_11_f32[7], _norm_words_reg_12_f32[7]);
                float2 _f2_73 = make_float2(_norm_words_reg_13_f32[7], _norm_words_reg_14_f32[7]);
                sums01 = fma_f32x2_rn_ftz(_f2_72, _f2_72, sums01);
                sums23 = fma_f32x2_rn_ftz(_f2_73, _f2_73, sums23);
                float2 _mul_f32x2_46;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_46) : "l"(*(const unsigned long long*)&_f2_72), "l"(*(const unsigned long long*)&_f2_71));
                float2 _mul_f32x2_47;
                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&_mul_f32x2_47) : "l"(*(const unsigned long long*)&_f2_73), "l"(*(const unsigned long long*)&_f2_71));
                squares_1[0] = sums01.x;
                squares_1[1] = sums01.y;
                squares_1[2] = sums23.x;
                squares_1[3] = sums23.y;
                int upper16 = lane & 16;
                int upper8 = lane & 8;
                float halves[2];
                #pragma unroll
                for (int pair = 0; pair < 2; pair++) {
                    float kept_2 = squares_1[pair];
                    float sent_1 = squares_1[2 + pair];
                    if (upper16 != 0) {
                        kept_2 = squares_1[2 + pair];
                        sent_1 = squares_1[pair];
                    }
                    float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, sent_1, 16);
                    halves[pair] = kept_2 + _shfl_xor_6;
                }
                float last_1 = halves[0];
                float other_1 = halves[1];
                if (upper8 != 0) {
                    last_1 = halves[1];
                    other_1 = halves[0];
                }
                float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, other_1, 8);
                last_1 = last_1 + _shfl_xor_7;
                #pragma unroll
                for (int step = 0; step < 3; step++) {
                    float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, last_1, 4 >> step);
                    last_1 = last_1 + _shfl_xor_8;
                }
                if ((lane & 7) == 0) {
                    scratch[(lane >> 3 & 3) * 8 + warp] = last_1;
                }
                mbarrier_wait(rows_full_addr, 0);
                float acc[8];
                float2 _f2_74 = make_float2(0.0f, 0.0f);
                float2 fused0_01 = _f2_74;
                float2 _f2_75 = make_float2(0.0f, 0.0f);
                float2 fused1_01 = _f2_75;
                float2 _f2_76 = make_float2(0.0f, 0.0f);
                float2 fused0_23 = _f2_76;
                float2 _f2_77 = make_float2(0.0f, 0.0f);
                float2 fused1_23 = _f2_77;
                int column_2 = tid * 8;
                unsigned int _router_words_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(router_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _router_words_reg_0[_lr] = _smem_ptr[(column_2 / 2) + _lr];
                }
                float _router_words_reg_0_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_router_words_reg_0_f32[_pair * 2])[0]), "=f"((&_router_words_reg_0_f32[_pair * 2])[1])
                        : "r"(_router_words_reg_0[_pair]));
                }
                unsigned int _router_words_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(router_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _router_words_reg_1[_lr] = _smem_ptr[((6144 + column_2) / 2) + _lr];
                }
                float _router_words_reg_1_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_router_words_reg_1_f32[_pair * 2])[0]), "=f"((&_router_words_reg_1_f32[_pair * 2])[1])
                        : "r"(_router_words_reg_1[_pair]));
                }
                float2 _f2_78 = make_float2(_router_words_reg_0_f32[0], _router_words_reg_0_f32[0]);
                float2 _f2_79 = make_float2(_router_words_reg_1_f32[0], _router_words_reg_1_f32[0]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_0, _f2_78, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_0, _f2_79, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_1, _f2_78, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_1, _f2_79, fused1_23);
                float2 _f2_80 = make_float2(_router_words_reg_0_f32[1], _router_words_reg_0_f32[1]);
                float2 _f2_81 = make_float2(_router_words_reg_1_f32[1], _router_words_reg_1_f32[1]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_2, _f2_80, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_2, _f2_81, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_3, _f2_80, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_3, _f2_81, fused1_23);
                float2 _f2_82 = make_float2(_router_words_reg_0_f32[2], _router_words_reg_0_f32[2]);
                float2 _f2_83 = make_float2(_router_words_reg_1_f32[2], _router_words_reg_1_f32[2]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_4, _f2_82, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_4, _f2_83, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_5, _f2_82, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_5, _f2_83, fused1_23);
                float2 _f2_84 = make_float2(_router_words_reg_0_f32[3], _router_words_reg_0_f32[3]);
                float2 _f2_85 = make_float2(_router_words_reg_1_f32[3], _router_words_reg_1_f32[3]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_6, _f2_84, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_6, _f2_85, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_7, _f2_84, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_7, _f2_85, fused1_23);
                float2 _f2_86 = make_float2(_router_words_reg_0_f32[4], _router_words_reg_0_f32[4]);
                float2 _f2_87 = make_float2(_router_words_reg_1_f32[4], _router_words_reg_1_f32[4]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_8, _f2_86, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_8, _f2_87, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_9, _f2_86, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_9, _f2_87, fused1_23);
                float2 _f2_88 = make_float2(_router_words_reg_0_f32[5], _router_words_reg_0_f32[5]);
                float2 _f2_89 = make_float2(_router_words_reg_1_f32[5], _router_words_reg_1_f32[5]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_10, _f2_88, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_10, _f2_89, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_11, _f2_88, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_11, _f2_89, fused1_23);
                float2 _f2_90 = make_float2(_router_words_reg_0_f32[6], _router_words_reg_0_f32[6]);
                float2 _f2_91 = make_float2(_router_words_reg_1_f32[6], _router_words_reg_1_f32[6]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_12, _f2_90, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_12, _f2_91, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_13, _f2_90, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_13, _f2_91, fused1_23);
                float2 _f2_92 = make_float2(_router_words_reg_0_f32[7], _router_words_reg_0_f32[7]);
                float2 _f2_93 = make_float2(_router_words_reg_1_f32[7], _router_words_reg_1_f32[7]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_14, _f2_92, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_14, _f2_93, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_15, _f2_92, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_15, _f2_93, fused1_23);
                int column_0 = 2048 + tid * 8;
                unsigned int _router_words_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(router_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _router_words_reg_2[_lr] = _smem_ptr[(column_0 / 2) + _lr];
                }
                float _router_words_reg_2_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_router_words_reg_2_f32[_pair * 2])[0]), "=f"((&_router_words_reg_2_f32[_pair * 2])[1])
                        : "r"(_router_words_reg_2[_pair]));
                }
                unsigned int _router_words_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(router_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _router_words_reg_3[_lr] = _smem_ptr[((6144 + column_0) / 2) + _lr];
                }
                float _router_words_reg_3_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_router_words_reg_3_f32[_pair * 2])[0]), "=f"((&_router_words_reg_3_f32[_pair * 2])[1])
                        : "r"(_router_words_reg_3[_pair]));
                }
                float2 _f2_94 = make_float2(_router_words_reg_2_f32[0], _router_words_reg_2_f32[0]);
                float2 _f2_95 = make_float2(_router_words_reg_3_f32[0], _router_words_reg_3_f32[0]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_16, _f2_94, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_16, _f2_95, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_17, _f2_94, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_17, _f2_95, fused1_23);
                float2 _f2_96 = make_float2(_router_words_reg_2_f32[1], _router_words_reg_2_f32[1]);
                float2 _f2_97 = make_float2(_router_words_reg_3_f32[1], _router_words_reg_3_f32[1]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_18, _f2_96, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_18, _f2_97, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_19, _f2_96, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_19, _f2_97, fused1_23);
                float2 _f2_98 = make_float2(_router_words_reg_2_f32[2], _router_words_reg_2_f32[2]);
                float2 _f2_99 = make_float2(_router_words_reg_3_f32[2], _router_words_reg_3_f32[2]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_20, _f2_98, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_20, _f2_99, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_21, _f2_98, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_21, _f2_99, fused1_23);
                float2 _f2_100 = make_float2(_router_words_reg_2_f32[3], _router_words_reg_2_f32[3]);
                float2 _f2_101 = make_float2(_router_words_reg_3_f32[3], _router_words_reg_3_f32[3]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_22, _f2_100, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_22, _f2_101, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_23, _f2_100, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_23, _f2_101, fused1_23);
                float2 _f2_102 = make_float2(_router_words_reg_2_f32[4], _router_words_reg_2_f32[4]);
                float2 _f2_103 = make_float2(_router_words_reg_3_f32[4], _router_words_reg_3_f32[4]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_24, _f2_102, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_24, _f2_103, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_25, _f2_102, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_25, _f2_103, fused1_23);
                float2 _f2_104 = make_float2(_router_words_reg_2_f32[5], _router_words_reg_2_f32[5]);
                float2 _f2_105 = make_float2(_router_words_reg_3_f32[5], _router_words_reg_3_f32[5]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_26, _f2_104, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_26, _f2_105, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_27, _f2_104, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_27, _f2_105, fused1_23);
                float2 _f2_106 = make_float2(_router_words_reg_2_f32[6], _router_words_reg_2_f32[6]);
                float2 _f2_107 = make_float2(_router_words_reg_3_f32[6], _router_words_reg_3_f32[6]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_28, _f2_106, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_28, _f2_107, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_29, _f2_106, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_29, _f2_107, fused1_23);
                float2 _f2_108 = make_float2(_router_words_reg_2_f32[7], _router_words_reg_2_f32[7]);
                float2 _f2_109 = make_float2(_router_words_reg_3_f32[7], _router_words_reg_3_f32[7]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_30, _f2_108, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_30, _f2_109, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_31, _f2_108, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_31, _f2_109, fused1_23);
                int column_1_1 = 4096 + tid * 8;
                unsigned int _router_words_reg_4[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(router_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _router_words_reg_4[_lr] = _smem_ptr[(column_1_1 / 2) + _lr];
                }
                float _router_words_reg_4_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_router_words_reg_4_f32[_pair * 2])[0]), "=f"((&_router_words_reg_4_f32[_pair * 2])[1])
                        : "r"(_router_words_reg_4[_pair]));
                }
                unsigned int _router_words_reg_5[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(router_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _router_words_reg_5[_lr] = _smem_ptr[((6144 + column_1_1) / 2) + _lr];
                }
                float _router_words_reg_5_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_router_words_reg_5_f32[_pair * 2])[0]), "=f"((&_router_words_reg_5_f32[_pair * 2])[1])
                        : "r"(_router_words_reg_5[_pair]));
                }
                float2 _f2_110 = make_float2(_router_words_reg_4_f32[0], _router_words_reg_4_f32[0]);
                float2 _f2_111 = make_float2(_router_words_reg_5_f32[0], _router_words_reg_5_f32[0]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_32, _f2_110, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_32, _f2_111, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_33, _f2_110, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_33, _f2_111, fused1_23);
                float2 _f2_112 = make_float2(_router_words_reg_4_f32[1], _router_words_reg_4_f32[1]);
                float2 _f2_113 = make_float2(_router_words_reg_5_f32[1], _router_words_reg_5_f32[1]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_34, _f2_112, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_34, _f2_113, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_35, _f2_112, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_35, _f2_113, fused1_23);
                float2 _f2_114 = make_float2(_router_words_reg_4_f32[2], _router_words_reg_4_f32[2]);
                float2 _f2_115 = make_float2(_router_words_reg_5_f32[2], _router_words_reg_5_f32[2]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_36, _f2_114, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_36, _f2_115, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_37, _f2_114, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_37, _f2_115, fused1_23);
                float2 _f2_116 = make_float2(_router_words_reg_4_f32[3], _router_words_reg_4_f32[3]);
                float2 _f2_117 = make_float2(_router_words_reg_5_f32[3], _router_words_reg_5_f32[3]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_38, _f2_116, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_38, _f2_117, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_39, _f2_116, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_39, _f2_117, fused1_23);
                float2 _f2_118 = make_float2(_router_words_reg_4_f32[4], _router_words_reg_4_f32[4]);
                float2 _f2_119 = make_float2(_router_words_reg_5_f32[4], _router_words_reg_5_f32[4]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_40, _f2_118, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_40, _f2_119, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_41, _f2_118, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_41, _f2_119, fused1_23);
                float2 _f2_120 = make_float2(_router_words_reg_4_f32[5], _router_words_reg_4_f32[5]);
                float2 _f2_121 = make_float2(_router_words_reg_5_f32[5], _router_words_reg_5_f32[5]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_42, _f2_120, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_42, _f2_121, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_43, _f2_120, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_43, _f2_121, fused1_23);
                float2 _f2_122 = make_float2(_router_words_reg_4_f32[6], _router_words_reg_4_f32[6]);
                float2 _f2_123 = make_float2(_router_words_reg_5_f32[6], _router_words_reg_5_f32[6]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_44, _f2_122, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_44, _f2_123, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_45, _f2_122, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_45, _f2_123, fused1_23);
                float2 _f2_124 = make_float2(_router_words_reg_4_f32[7], _router_words_reg_4_f32[7]);
                float2 _f2_125 = make_float2(_router_words_reg_5_f32[7], _router_words_reg_5_f32[7]);
                fused0_01 = fma_f32x2_rn_ftz(_mul_f32x2_46, _f2_124, fused0_01);
                fused1_01 = fma_f32x2_rn_ftz(_mul_f32x2_46, _f2_125, fused1_01);
                fused0_23 = fma_f32x2_rn_ftz(_mul_f32x2_47, _f2_124, fused0_23);
                fused1_23 = fma_f32x2_rn_ftz(_mul_f32x2_47, _f2_125, fused1_23);
                acc[0] = fused0_01.x;
                acc[2] = fused0_01.y;
                acc[1] = fused1_01.x;
                acc[3] = fused1_01.y;
                acc[4] = fused0_23.x;
                acc[6] = fused0_23.y;
                acc[5] = fused1_23.x;
                acc[7] = fused1_23.y;
                int upper16_2 = lane & 16;
                int upper8_3 = lane & 8;
                int upper4 = lane & 4;
                float quarter[4];
                #pragma unroll
                for (int item_7 = 0; item_7 < 4; item_7++) {
                    float kept_3 = acc[item_7 / 2 * 2 + item_7 % 2];
                    float sent_3 = acc[(2 + item_7 / 2) * 2 + item_7 % 2];
                    if (upper16_2 != 0) {
                        kept_3 = acc[(2 + item_7 / 2) * 2 + item_7 % 2];
                        sent_3 = acc[item_7 / 2 * 2 + item_7 % 2];
                    }
                    float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, sent_3, 16);
                    quarter[item_7] = kept_3 + _shfl_xor_9;
                }
                float eighth[2];
                #pragma unroll
                for (int item_8 = 0; item_8 < 2; item_8++) {
                    float kept8 = quarter[item_8];
                    float sent8 = quarter[2 + item_8];
                    if (upper8_3 != 0) {
                        kept8 = quarter[2 + item_8];
                        sent8 = quarter[item_8];
                    }
                    float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, sent8, 8);
                    eighth[item_8] = kept8 + _shfl_xor_10;
                }
                float last_4 = eighth[0];
                float other_5 = eighth[1];
                if (upper4 != 0) {
                    last_4 = eighth[1];
                    other_5 = eighth[0];
                }
                float _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, other_5, 4);
                last_4 = last_4 + _shfl_xor_11;
                #pragma unroll
                for (int step_1 = 0; step_1 < 2; step_1++) {
                    float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, last_4, 2 >> step_1);
                    last_4 = last_4 + _shfl_xor_12;
                }
                if ((lane & 3) == 0) {
                    scratch[64 + warp * 2 * 4 + (lane >> 2 & 7)] = last_4;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                unsigned int fused_epoch = epoch_slot[0];
                if (tid < 8) {
                    float square_total = scratch[tid / 2 * 8];
                    #pragma unroll
                    for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                        square_total = square_total + scratch[tid / 2 * 8 + warp_3];
                    }
                    float _fdiv_rn_1 = __fdiv_rn(square_total, 6144.0f);
                    float _rsqrt_1 = rsqrtf(_fdiv_rn_1 + 1e-05f);
                    float inverse = _rsqrt_1;
                    float total_1 = scratch[64 + tid];
                    #pragma unroll
                    for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                        total_1 = total_1 + scratch[64 + warp_4 * 2 * 4 + tid];
                    }
                    float logit = total_1 * inverse;
                    RouterLogits[tid / 2 * 256 + bid * 2 + tid % 2] = logit;
                    unsigned int bits = __as_u32(logit);
                    if (bits == 2147483648u) {
                        bits = 0;
                    }
                    int word = tid / 2 * 256 + bid * 2 + tid % 2;
                    int parity = (int)(fused_epoch % 2);
                    unsigned long long address_1 = (unsigned long long)Flags + 46916;
                    unsigned long long pad_1 = 32768 - (address_1 & 32767) & 32767;
                    int filled = 11729 + (int)(pad_1 >> 2) + (2 + 2 * parity) * 1024 + word;
                    unsigned long long address_0 = (unsigned long long)Flags + 46916;
                    unsigned long long pad_1_1 = 32768 - (address_0 & 32767) & 32767;
                    int cleared = 11729 + (int)(pad_1_1 >> 2) + (4 - 2 * parity) * 1024 + word;
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (filled))), "r"(static_cast<unsigned int>(bits ^ 2147483648u)) : "memory");
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (filled + 1024))), "r"(static_cast<unsigned int>(bits ^ 2147483648u)) : "memory");
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (cleared))), "r"(static_cast<unsigned int>(0)) : "memory");
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (cleared + 1024))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                unsigned int epoch = epoch_slot[0];
                if (tid == 0) {
                    unsigned long long address_2 = (unsigned long long)Flags + 46916;
                    unsigned long long pad_2 = 32768 - (address_2 & 32767) & 32767;
                    int base_2 = 11729 + (int)(pad_2 >> 2) + bid;
                    unsigned int _atomic_old_12 = atomicAdd(Flags + base_2, 1);
                    unsigned int _atomic_old_13 = atomicAdd(Flags + (base_2 + 1024), 1);
                    unsigned int _atomic_old_14 = atomicAdd(Flags + bid, 1);
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 1)) : "memory");
                float inverses_1[4];
                #pragma unroll
                for (int token_7 = 0; token_7 < 4; token_7++) {
                    float row_total = scratch[token_7 * 8];
                    #pragma unroll
                    for (int warp_5 = 1; warp_5 < 8; warp_5++) {
                        row_total = row_total + scratch[token_7 * 8 + warp_5];
                    }
                    float _fdiv_rn_2 = __fdiv_rn(row_total, 6144.0f);
                    inverses_1[token_7] = _fdiv_rn_2;
                }
                #pragma unroll
                for (int token_8 = 0; token_8 < 4; token_8++) {
                    float _rsqrt_2 = rsqrtf(inverses_1[token_8] + 1e-05f);
                    inverses_1[token_8] = _rsqrt_2;
                }
                #pragma unroll
                for (int token_9 = 0; token_9 < 4; token_9++) {
                    unsigned int _norm_words_reg_15[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_15[_lr] = _smem_ptr[((token_9 * 6152 + tid * 8) / 2) + _lr];
                    }
                    float _norm_words_reg_15_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_norm_words_reg_15_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_15_f32[_pair * 2])[1])
                            : "r"(_norm_words_reg_15[_pair]));
                    }
                    float normed[8];
                    #pragma unroll
                    for (int item_9 = 0; item_9 < 8; item_9++) {
                        normed[item_9] = _norm_words_reg_15_f32[item_9] * inverses_1[token_9] * raw_gamma_f32[item_9];
                    }
                    unsigned int normed_words[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normed[_lp*2 + 0], normed[_lp*2+1 + 0]));
                        normed_words[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((token_9 * 6152 + tid * 8) * 2)), "r"(normed_words[0]), "r"(normed_words[1]), "r"(normed_words[2]), "r"(normed_words[3]) : "memory");
                    unsigned int _norm_words_reg_16[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_16[_lr] = _smem_ptr[((token_9 * 6152 + 2048 + tid * 8) / 2) + _lr];
                    }
                    float _norm_words_reg_16_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_norm_words_reg_16_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_16_f32[_pair * 2])[1])
                            : "r"(_norm_words_reg_16[_pair]));
                    }
                    float normed_0[8];
                    #pragma unroll
                    for (int item_10 = 0; item_10 < 8; item_10++) {
                        normed_0[item_10] = _norm_words_reg_16_f32[item_10] * inverses_1[token_9] * raw_gamma_0_f32[item_10];
                    }
                    unsigned int normed_words_1[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normed_0[_lp*2 + 0], normed_0[_lp*2+1 + 0]));
                        normed_words_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((token_9 * 6152 + 2048 + tid * 8) * 2)), "r"(normed_words_1[0]), "r"(normed_words_1[1]), "r"(normed_words_1[2]), "r"(normed_words_1[3]) : "memory");
                    unsigned int _norm_words_reg_17[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_17[_lr] = _smem_ptr[((token_9 * 6152 + 4096 + tid * 8) / 2) + _lr];
                    }
                    float _norm_words_reg_17_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_norm_words_reg_17_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_17_f32[_pair * 2])[1])
                            : "r"(_norm_words_reg_17[_pair]));
                    }
                    float normed_2[8];
                    #pragma unroll
                    for (int item_11 = 0; item_11 < 8; item_11++) {
                        normed_2[item_11] = _norm_words_reg_17_f32[item_11] * inverses_1[token_9] * raw_gamma_1_f32[item_11];
                    }
                    unsigned int normed_words_3[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(normed_2[_lp*2 + 0], normed_2[_lp*2+1 + 0]));
                        normed_words_3[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((token_9 * 6152 + 4096 + tid * 8) * 2)), "r"(normed_words_3[0]), "r"(normed_words_3[1]), "r"(normed_words_3[2]), "r"(normed_words_3[3]) : "memory");
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 2)) : "memory");
                float bias = early_bias;
                float denominators[4];
                #pragma unroll
                for (int token_10 = 0; token_10 < 4; token_10++) {
                    float _exp2_1 = approx_exp2((-logits[token_10 * 256 + tid]) * 1.4426950408889634f);
                    denominators[token_10] = 1.0f + _exp2_1;
                }
                first_lane[tid] = 32;
                #pragma unroll
                for (int token_11 = 0; token_11 < 4; token_11++) {
                    float _rcp_1 = __frcp_rn(denominators[token_11]);
                    float score = _rcp_1;
                    scores[token_11 * 256 + tid] = score;
                    float candidate = score + bias;
                    if (candidate >= -3.4028234663852886e+38f && candidate <= 3.4028234663852886e+38f) {
                        corrected[token_11 * 256 + tid] = candidate;
                    } else {
                        corrected[token_11 * 256 + tid] = -3.4028234663852886e+38f;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp < 4) {
                    int base_3 = warp * 256;
                    float local[8];
                    #pragma unroll
                    for (int item_12 = 0; item_12 < 8; item_12++) {
                        local[item_12] = corrected[base_3 + lane + 32 * item_12];
                    }
                    #pragma unroll
                    for (int slot_1 = 0; slot_1 < 8; slot_1++) {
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
                        for (int item_13 = 0; item_13 < 8; item_13++) {
                            if (best_id == lane + 32 * item_13) {
                                local[item_13] = -GLM53_INF;
                            }
                        }
                        if (lane == 0) {
                            route_ids[warp * 8 + slot_1] = best_id;
                        }
                        if (warp == 0 && slot_1 == bid / 16) {
                            if (warp == 0) {
                                if (elect_sync()) {
                                    route_ids[slot_1] = best_id;
                                    mbarrier_arrive(route_full_addr);
                                }
                            }
                        }
                    }
                    __syncwarp();
                    float picked = scores[base_3 + route_ids[warp * 8 + lane % 8]];
                    float selected = 0.0f;
                    if (lane < 8) {
                        selected = picked;
                    }
                    float total_2 = selected;
                    #pragma unroll
                    for (int step_2 = 0; step_2 < 5; step_2++) {
                        float _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, total_2, 16 >> step_2);
                        total_2 = total_2 + _shfl_xor_13;
                    }
                    if (total_2 <= 0.0f) {
                        total_2 = 1.0f;
                    }
                    float _fdiv_rn_3 = __fdiv_rn(picked * 2.5f, total_2);
                    float weight = _fdiv_rn_3;
                    if (lane < 8) {
                        route_weights[warp * 8 + lane] = weight;
                        if (bid == 0) {
                            RouteIds[warp * 8 + lane] = route_ids[warp * 8 + lane];
                            RouteWeights[warp * 8 + lane] = weight;
                        }
                    }
                }
                if (tid < 128) {
                    union_route[tid] = 0.0f;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 3)) : "memory");
                if (warp == 0) {
                    int expert = route_ids[lane];
                    atomicMin(&first_lane[expert], lane);
                    __syncwarp();
                    int first = first_lane[expert];
                    unsigned int _vote_3 = __ballot_sync(0xFFFFFFFF, first == lane);
                    unsigned int one = 1;
                    unsigned int below = (one << (unsigned int)first) - 1;
                    int _popc_0 = __popc(_vote_3 & below);
                    int index = (int)_popc_0;
                    if (first == lane) {
                        union_ids[index] = expert;
                    }
                    union_route[index * 4 + lane / 8] = route_weights[lane];
                    int _popc_1 = __popc(_vote_3);
                    int count = (int)_popc_1;
                    if (lane == 0) {
                        union_count[0] = count;
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (lane == 0) {
                        mbarrier_arrive(union_full_addr);
                        if (bid == 0) {
                            unsigned int _atomic_old_15 = atomicAdd(Flags + (5968 + count), 1);
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 4)) : "memory");
                int count_f = union_count[0];
                int group_f = bid / 16;
                int rb_f = bid % 16;
                int _max_3 = (((count_f - group_f + 8 - 1) / 8) > (0) ? ((count_f - group_f + 8 - 1) / 8) : (0));
                int _min_6 = ((_max_3) < (4) ? (_max_3) : (4));
                int present_f = _min_6;
                #pragma unroll
                for (int word_1 = 0; word_1 < 24; word_1++) {
                    x_words[word_1 * 256 + tid] = 0;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                float gs1 = ExpertScales[768];
                float _rcp_2 = approx_rcp(gs1);
                float encode = _rcp_2;
                float _rcp_3 = approx_rcp(6.0f);
                float sixth = _rcp_3;
                #pragma unroll
                for (int item_14 = 0; item_14 < 6; item_14++) {
                    int block = item_14 * 256 + tid;
                    int token_x = block / 384;
                    int kb = block % 384;
                    unsigned int _norm_words_reg_18[8];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 8; _lr++)
                            _norm_words_reg_18[_lr] = _smem_ptr[((token_x * 6152 + kb * 16) / 2) + _lr];
                    }
                    float _norm_words_reg_18_f32[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_norm_words_reg_18_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_18_f32[_pair * 2])[1])
                            : "r"(_norm_words_reg_18[_pair]));
                    }
                    float amax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; i++) {
                        float _fabs_0 = fabsf(_norm_words_reg_18_f32[i]);
                        float _max_4 = max_noftz(amax, _fabs_0);
                        amax = _max_4;
                    }
                    uint8_t _fp8_encode_raw_0;
                    float _fp8_encode_decoded_0;
                    uint16_t _e4m3x2_encode_3;
                    uint32_t _f16x2_encode_3;
                    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_3) : "f"(0.0f), "f"(gs1 * (amax * sixth)));
                    _fp8_encode_raw_0 = (uint8_t)(_e4m3x2_encode_3 & 0x00ffu);
                    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_3) : "h"(_e4m3x2_encode_3));
                    uint16_t _fp8_encode_h0_3 = (uint16_t)(_f16x2_encode_3 & 0xffffu);
                    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_0) : "h"(_fp8_encode_h0_3));
                    float scale = 0.0f;
                    if (_fp8_encode_decoded_0 != 0.0f) {
                        float _rcp_4 = approx_rcp(_fp8_encode_decoded_0 * encode);
                        scale = _rcp_4;
                    }
                    unsigned int lo = 0;
                    unsigned int hi = 0;
                    #pragma unroll
                    for (int i_1 = 0; i_1 < 4; i_1++) {
                        uint32_t _fp4_pair_0;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_0) : "f"(_norm_words_reg_18_f32[2 * i_1] * scale), "f"(_norm_words_reg_18_f32[2 * i_1 + 1] * scale));
                        lo = lo | _fp4_pair_0 << (unsigned int)(8 * i_1);
                        uint32_t _fp4_pair_1;
                        asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_1) : "f"(_norm_words_reg_18_f32[8 + 2 * i_1] * scale), "f"(_norm_words_reg_18_f32[8 + 2 * i_1 + 1] * scale));
                        hi = hi | _fp4_pair_1 << (unsigned int)(8 * i_1);
                    }
                    int byte = kb / 16 * 1024 + token_x * 128 + (kb % 16 / 2 ^ token_x) * 16 + kb % 2 * 8;
                    x_words[byte / 4] = lo;
                    x_words[byte / 4 + 1] = hi;
                    x_scales[token_x * 384 + kb] = _fp8_encode_raw_0;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                #pragma unroll
                for (int word_2 = 0; word_2 < 32; word_2++) {
                    atom_words[word_2 * 256 + tid] = 0;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        mbarrier_arrive(xq_ready_addr);
                    }
                }
                int quarter_6 = warp % 4;
                int column_7 = taddr + (unsigned int)(quarter_6 * 32 << 16);
                if (warp >= 4) {
                    #pragma unroll 1
                    for (int ks_c = 0; ks_c < 24; ks_c++) {
                        int stage_c = ks_c % 6;
                        mbarrier_wait(up_full_addr + (stage_c) * 8, ks_c / 6 % 2);
                        if (warp == 4) {
                        }
                        unsigned int w_words[16];
                        unsigned int x_cols[16];
                        int base_4 = (stage_c * 18432 + 16384) / 4;
                        #pragma unroll
                        for (int cc = 0; cc < 4; cc++) {
                            #pragma unroll
                            for (int jj = 0; jj < 4; jj++) {
                                w_words[4 * jj + cc] = ring_words[base_4 + cc * 128 + lane * 4 + jj];
                                x_cols[4 * jj + cc] = 0;
                            }
                        }
                        if (lane < 4) {
                            #pragma unroll
                            for (int jj_1 = 0; jj_1 < 4; jj_1++) {
                                x_cols[4 * jj_1] = x_scale_words[(lane * 384 + ks_c * 16) / 4 + jj_1];
                            }
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(column_7 + 16 + stage_c * 16), "r"(w_words[0]), "r"(w_words[1]), "r"(w_words[2]), "r"(w_words[3]), "r"(w_words[4]), "r"(w_words[5]), "r"(w_words[6]), "r"(w_words[7]), "r"(w_words[8]), "r"(w_words[9]), "r"(w_words[10]), "r"(w_words[11]), "r"(w_words[12]), "r"(w_words[13]), "r"(w_words[14]), "r"(w_words[15]));
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(column_7 + 112 + stage_c * 16), "r"(x_cols[0]), "r"(x_cols[1]), "r"(x_cols[2]), "r"(x_cols[3]), "r"(x_cols[4]), "r"(x_cols[5]), "r"(x_cols[6]), "r"(x_cols[7]), "r"(x_cols[8]), "r"(x_cols[9]), "r"(x_cols[10]), "r"(x_cols[11]), "r"(x_cols[12]), "r"(x_cols[13]), "r"(x_cols[14]), "r"(x_cols[15]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        if (elect_sync()) {
                            mbarrier_arrive(up_sf_full_addr + (stage_c) * 8);
                        }
                        if (warp == 4) {
                        }
                    }
                } else {
                    int _min_7 = ((quarter_6) < (3) ? (quarter_6) : (3));
                    int slot_c = group_f + 8 * _min_7;
                    int _min_8 = ((slot_c) < (count_f - 1) ? (slot_c) : (count_f - 1));
                    int expert_c = union_ids[_min_8];
                    float sg = ExpertScales[expert_c];
                    float sc1 = ExpertScales[256 + expert_c];
                    float sg_log2e = 1.4426950408889634f * sg;
                    mbarrier_wait(acc_ready_addr, 0);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float _tmem_load_3[8];
                    tmem_ld_x8(&_tmem_load_3[0], taddr + (unsigned int)(quarter_6 * 32 + lane << 16));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    if (quarter_6 < present_f) {
                        #pragma unroll
                        for (int n = 0; n < 4; n++) {
                            float mine = _tmem_load_3[n];
                            float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, mine, 16);
                            float partner = _shfl_xor_14;
                            float t_e = mine * sg_log2e;
                            float _exp2_2 = approx_exp2(-t_e);
                            float _rcp_5 = __frcp_rn(1.0f + _exp2_2);
                            float sig = _rcp_5;
                            float h = partner * sg * (mine * sig);
                            float _fabs_1 = fabsf(h);
                            float amax_h = _fabs_1 * sc1;
                            float _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 1);
                            float _max_5 = max_noftz(amax_h, _shfl_xor_15);
                            amax_h = _max_5;
                            float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 2);
                            float _max_6 = max_noftz(amax_h, _shfl_xor_16);
                            amax_h = _max_6;
                            float _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 4);
                            float _max_7 = max_noftz(amax_h, _shfl_xor_17);
                            amax_h = _max_7;
                            float _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, amax_h, 8);
                            float _max_8 = max_noftz(amax_h, _shfl_xor_18);
                            amax_h = _max_8;
                            uint8_t _fp8_encode_raw_1;
                            float _fp8_encode_decoded_1;
                            uint16_t _e4m3x2_encode_4;
                            uint32_t _f16x2_encode_4;
                            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_encode_4) : "f"(0.0f), "f"(amax_h * 0.1666666716337204f));
                            _fp8_encode_raw_1 = (uint8_t)(_e4m3x2_encode_4 & 0x00ffu);
                            asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_encode_4) : "h"(_e4m3x2_encode_4));
                            uint16_t _fp8_encode_h0_4 = (uint16_t)(_f16x2_encode_4 & 0xffffu);
                            asm volatile("cvt.f32.f16 %0, %1;" : "=f"(_fp8_encode_decoded_1) : "h"(_fp8_encode_h0_4));
                            float inv = 0.0f;
                            if (_fp8_encode_decoded_1 != 0.0f) {
                                float _rcp_6 = __frcp_rn(_fp8_encode_decoded_1);
                                inv = _rcp_6;
                            }
                            float value = h * inv * sc1;
                            float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, value, 1, 32);
                            float neighbour = _shfl_down_0;
                            uint32_t _fp4_pair_2;
                            asm volatile("{\n"             ".reg .b8 byte0;\n"             "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"             "mov.b32 %0, {byte0, 0, 0, 0};\n"             "}\n"             : "=r"(_fp4_pair_2) : "f"(value), "f"(neighbour));
                            unsigned int pair_1 = _fp4_pair_2;
                            int row_p = ((1 + slot_c) * 4 + n) * 144;
                            if (lane < 16 && lane % 2 == 0) {
                                Activation[row_p + 8 * rb_f + lane / 2] = pair_1 & 255;
                            }
                            if (lane == 0) {
                                Activation[row_p + 128 + rb_f] = _fp8_encode_raw_1;
                            }
                        }
                    }
                    asm volatile("barrier.sync 12, 128;" ::: "memory");
                    if (elect_sync()) {
                        mbarrier_arrive(planes_stored_addr);
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 5)) : "memory");
                float total_3[12];
                #pragma unroll
                for (int m_2 = 0; m_2 < 3; m_2++) {
                    #pragma unroll
                    for (int item_15 = 0; item_15 < 4; item_15++) {
                        total_3[m_2 * 4 + item_15] = 0.0f;
                    }
                }
                unsigned int sfb_lo[16];
                unsigned int sfb_hi[16];
                unsigned long long* dn_header = reinterpret_cast<unsigned long long*>(ExpertScales);
                unsigned long long w2_scale_address = dn_header[545];
                unsigned int* w2_scale_words = reinterpret_cast<unsigned int*>(w2_scale_address);
                int row_lo_v = bid * 48 + lane;
                int row_hi_v = row_lo_v + 32;
                int lo_v = (row_lo_v / 128 * 2048 + row_lo_v % 32 * 16 + row_lo_v / 32 % 4 * 4) / 4;
                int hi_v = (row_hi_v / 128 * 2048 + row_hi_v % 32 * 16 + row_hi_v / 32 % 4 * 4) / 4;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    #pragma unroll
                    for (int jj_2 = 0; jj_2 < 4; jj_2++) {
                        sfb_lo[4 * k + jj_2] = 0;
                        sfb_hi[4 * k + jj_2] = 0;
                    }
                    if (count_f > warp + 8 * k) {
                        int expert_k = union_ids[warp + 8 * k] * 24576;
                        #pragma unroll
                        for (int jj_3 = 0; jj_3 < 4; jj_3++) {
                            sfb_lo[4 * k + jj_3] = w2_scale_words[expert_k + lo_v + jj_3 * 128];
                        }
                        if (lane < 16) {
                            #pragma unroll
                            for (int jj_4 = 0; jj_4 < 4; jj_4++) {
                                sfb_hi[4 * k + jj_4] = w2_scale_words[expert_k + hi_v + jj_4 * 128];
                            }
                        }
                    }
                }
                mbarrier_wait(planes_full_addr, 0);
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 6)) : "memory");
                mbarrier_wait(shared_down_full_addr, 0);
                float part[12];
                unsigned int pair_2[4];
                int token_12 = lane % 4;
                int column_8 = warp * 32 + lane / 8 * 8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(pair_2[0]), "=r"(pair_2[1]), "=r"(pair_2[2]), "=r"(pair_2[3])
                    : "r"(plane_words_addr + (unsigned int)((token_12 * 132 + column_8 / 2) * 4))
                    : "memory");
                unsigned int _shared_down_words_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(shared_down_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _shared_down_words_reg_0[_lr] = _smem_ptr[(warp * 2 * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[0]), "=f"(part[1]), "=f"(part[2]), "=f"(part[3])
                    : "r"(_shared_down_words_reg_0[0]), "r"(_shared_down_words_reg_0[1]), "r"(_shared_down_words_reg_0[2]), "r"(_shared_down_words_reg_0[3]), "r"(pair_2[0]), "r"(pair_2[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _shared_down_words_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(shared_down_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _shared_down_words_reg_1[_lr] = _smem_ptr[((16 + warp * 2) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[4]), "=f"(part[(4) + 1]), "=f"(part[(4) + 2]), "=f"(part[(4) + 3])
                    : "r"(_shared_down_words_reg_1[0]), "r"(_shared_down_words_reg_1[1]), "r"(_shared_down_words_reg_1[2]), "r"(_shared_down_words_reg_1[3]), "r"(pair_2[0]), "r"(pair_2[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _shared_down_words_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(shared_down_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _shared_down_words_reg_2[_lr] = _smem_ptr[((32 + warp * 2) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(part[8]), "=f"(part[(8) + 1]), "=f"(part[(8) + 2]), "=f"(part[(8) + 3])
                    : "r"(_shared_down_words_reg_2[0]), "r"(_shared_down_words_reg_2[1]), "r"(_shared_down_words_reg_2[2]), "r"(_shared_down_words_reg_2[3]), "r"(pair_2[0]), "r"(pair_2[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                unsigned int _shared_down_words_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(shared_down_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _shared_down_words_reg_3[_lr] = _smem_ptr[((warp * 2 + 1) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part[0]), "+f"(part[1]), "+f"(part[2]), "+f"(part[3])
                    : "r"(_shared_down_words_reg_3[0]), "r"(_shared_down_words_reg_3[1]), "r"(_shared_down_words_reg_3[2]), "r"(_shared_down_words_reg_3[3]), "r"(pair_2[2]), "r"(pair_2[(2) + 1]));
                unsigned int _shared_down_words_reg_4[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(shared_down_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _shared_down_words_reg_4[_lr] = _smem_ptr[((16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part[4]), "+f"(part[(4) + 1]), "+f"(part[(4) + 2]), "+f"(part[(4) + 3])
                    : "r"(_shared_down_words_reg_4[0]), "r"(_shared_down_words_reg_4[1]), "r"(_shared_down_words_reg_4[2]), "r"(_shared_down_words_reg_4[3]), "r"(pair_2[2]), "r"(pair_2[(2) + 1]));
                unsigned int _shared_down_words_reg_5[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(shared_down_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _shared_down_words_reg_5[_lr] = _smem_ptr[((32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(part[8]), "+f"(part[(8) + 1]), "+f"(part[(8) + 2]), "+f"(part[(8) + 3])
                    : "r"(_shared_down_words_reg_5[0]), "r"(_shared_down_words_reg_5[1]), "r"(_shared_down_words_reg_5[2]), "r"(_shared_down_words_reg_5[3]), "r"(pair_2[2]), "r"(pair_2[(2) + 1]));
                #pragma unroll
                for (int m_3 = 0; m_3 < 3; m_3++) {
                    #pragma unroll
                    for (int item_16 = 0; item_16 < 4; item_16++) {
                        total_3[m_3 * 4 + item_16] = total_3[m_3 * 4 + item_16] + part[m_3 * 4 + item_16];
                    }
                }
                #pragma unroll
                for (int k_1 = 0; k_1 < 4; k_1++) {
                    if (count_f > warp + 8 * k_1) {
                        int u_p = warp + 8 * k_1;
                        int sf_p = u_p % 8;
                        unsigned int token_p[4];
                        #pragma unroll
                        for (int jj_5 = 0; jj_5 < 4; jj_5++) {
                            token_p[jj_5] = 0;
                            if (lane < 4) {
                                token_p[jj_5] = token_scale_words[(u_p * 4 + lane) * 4 + jj_5];
                            }
                        }
                        mbarrier_wait(dn_sf_free_addr + (sf_p) * 8, u_p / 8 % 2 ^ 1);
                        #pragma unroll
                        for (int jj_6 = 0; jj_6 < 4; jj_6++) {
                            sfb_words[sf_p * 512 + jj_6 * 128 + lane * 4] = sfb_lo[4 * k_1 + jj_6];
                            sfb_words[sf_p * 512 + jj_6 * 128 + lane * 4 + 1] = sfb_hi[4 * k_1 + jj_6];
                            if (lane < 4) {
                                sfa_words[sf_p * 16 + jj_6 * 128 + lane * 4] = token_p[jj_6];
                            }
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (elect_sync()) {
                            mbarrier_arrive(dn_sf_full_addr + (sf_p) * 8);
                        }
                    }
                }
                mbarrier_wait(routed_done_addr, 0);
                int group_t = lane / 4;
                if (lane % 4 < 2) {
                    int base_t = warp * 193 + group_t;
                    #pragma unroll
                    for (int m_4 = 0; m_4 < 3; m_4++) {
                        scratch[base_t + lane % 4 * 2 % 4 * 48 + m_4 * 16] = total_3[m_4 * 4];
                        scratch[base_t + (lane % 4 * 2 % 4 + 1) * 48 + m_4 * 16] = total_3[m_4 * 4 + 1];
                        scratch[base_t + lane % 4 * 2 % 4 * 48 + m_4 * 16 + 8] = total_3[m_4 * 4 + 2];
                        scratch[base_t + (lane % 4 * 2 % 4 + 1) * 48 + m_4 * 16 + 8] = total_3[m_4 * 4 + 3];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 192) {
                    float value_o = scratch[tid];
                    #pragma unroll
                    for (int warp_6 = 1; warp_6 < 8; warp_6++) {
                        value_o = value_o + scratch[warp_6 * 193 + tid];
                    }
                    value_o = value_o + scratch[1544 + tid];
                    __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(value_o);
                    local_o[tid] = _cvt_bf16_2;
                    LocalO[tid / 48 * 6144 + bid * 48 + tid % 48] = value_o;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 7)) : "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_16 = atomicAdd(Flags + (432 + bid), 1);
                    }
                }
                if (tid < 224) {
                    int token_0_1 = lane / 8;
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
                            _local_o_words_reg_0[_lr] = _smem_ptr[(token_0_1 * 24 + chunk * 3) + _lr];
                    }
                    unsigned int outgoing[4];
                    outgoing[0] = _local_o_words_reg_0[0] & 16777215 | tag_high;
                    outgoing[1] = _local_o_words_reg_0[0] >> 24 | (_local_o_words_reg_0[1] & 65535) << 8 | tag_high;
                    outgoing[2] = _local_o_words_reg_0[1] >> 16 | (_local_o_words_reg_0[2] & 255) << 16 | tag_high;
                    outgoing[3] = _local_o_words_reg_0[2] >> 8 | tag_high;
                    int offset = source_slot * 131072 + (int)(epoch % 2) * 65536 + bid * 512 + token_0_1 * 128 + chunk * 16;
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
                    if (destination == 4) {
                        base_5 = peer_base4;
                    }
                    if (destination == 5) {
                        base_5 = peer_base5;
                    }
                    if (destination == 6) {
                        base_5 = peer_base6;
                    }
                    if (destination == 7) {
                        base_5 = peer_base7;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_5 + (unsigned long long)offset)), "r"((outgoing)[0]), "r"((outgoing)[1]), "r"((outgoing)[2]), "r"((outgoing)[3]) : "memory");
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 8)) : "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_17 = atomicAdd(Flags + (576 + bid), 1);
                    }
                }
                if (warp == 0) {
                    int token_0_2 = lane / 8;
                    int chunk_1 = lane % 8;
                    int row_1 = token_0_2 * 6144 + bid * 48 + chunk_1 * 6;
                    float residual_1[6];
                    #pragma unroll
                    for (int item_17 = 0; item_17 < 6; item_17++) {
                        residual_1[item_17] = (float)X[row_1 + item_17];
                    }
                    unsigned int _local_o_words_reg_1[3];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 3; _lr++)
                            _local_o_words_reg_1[_lr] = _smem_ptr[(token_0_2 * 24 + chunk_1 * 3) + _lr];
                    }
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
                    if (peer_rank == 4) {
                        base_6 = peer_base4;
                    }
                    if (peer_rank == 5) {
                        base_6 = peer_base5;
                    }
                    if (peer_rank == 6) {
                        base_6 = peer_base6;
                    }
                    if (peer_rank == 7) {
                        base_6 = peer_base7;
                    }
                    unsigned long long mailbox = base_6;
                    unsigned int tag8 = 128 | epoch + 1 & 127;
                    int first_1 = (int)(epoch % 2) * 65536 + bid * 512 + token_0_2 * 128 + chunk_1 * 16;
                    unsigned int incoming[21];
                    unsigned int spins = 0;
                    for (int poll = 0; poll < 1; poll += 0) {
                        spins = spins + 1;
                        uint32_t _sysv_ld_2[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)first_1)) : "memory");
                        uint32_t _sysv_ld_3[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_3[0]), "=r"(_sysv_ld_3[1]), "=r"(_sysv_ld_3[2]), "=r"(_sysv_ld_3[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_1 + 131072))) : "memory");
                        uint32_t _sysv_ld_4[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_4[0]), "=r"(_sysv_ld_4[1]), "=r"(_sysv_ld_4[2]), "=r"(_sysv_ld_4[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_1 + 262144))) : "memory");
                        uint32_t _sysv_ld_5[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_5[0]), "=r"(_sysv_ld_5[1]), "=r"(_sysv_ld_5[2]), "=r"(_sysv_ld_5[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_1 + 393216))) : "memory");
                        uint32_t _sysv_ld_6[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_6[0]), "=r"(_sysv_ld_6[1]), "=r"(_sysv_ld_6[2]), "=r"(_sysv_ld_6[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_1 + 524288))) : "memory");
                        uint32_t _sysv_ld_7[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_7[0]), "=r"(_sysv_ld_7[1]), "=r"(_sysv_ld_7[2]), "=r"(_sysv_ld_7[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_1 + 655360))) : "memory");
                        uint32_t _sysv_ld_8[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_8[0]), "=r"(_sysv_ld_8[1]), "=r"(_sysv_ld_8[2]), "=r"(_sysv_ld_8[3]) : "l"(reinterpret_cast<unsigned int*>(mailbox + (unsigned long long)(first_1 + 786432))) : "memory");
                        unsigned int stale = 0;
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
                        stale = stale | _sysv_ld_7[0] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_7[1] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_7[2] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_7[3] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_8[0] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_8[1] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_8[2] >> 24 ^ tag8;
                        stale = stale | _sysv_ld_8[3] >> 24 ^ tag8;
                        if (chunk_1 == 0 && spins == 1048576) {
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7))), "r"(static_cast<unsigned int>(_sysv_ld_2[0] >> 24)) : "memory");
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + 1))), "r"(static_cast<unsigned int>(_sysv_ld_3[0] >> 24)) : "memory");
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + 2))), "r"(static_cast<unsigned int>(_sysv_ld_4[0] >> 24)) : "memory");
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + 3))), "r"(static_cast<unsigned int>(_sysv_ld_5[0] >> 24)) : "memory");
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + 4))), "r"(static_cast<unsigned int>(_sysv_ld_6[0] >> 24)) : "memory");
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + 5))), "r"(static_cast<unsigned int>(_sysv_ld_7[0] >> 24)) : "memory");
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + 6))), "r"(static_cast<unsigned int>(_sysv_ld_8[0] >> 24)) : "memory");
                        }
                        if (stale == 0) {
                            incoming[0] = _sysv_ld_2[0] & 16777215 | _sysv_ld_2[1] << 24;
                            incoming[1] = _sysv_ld_2[1] >> 8 & 65535 | _sysv_ld_2[2] << 16;
                            incoming[2] = _sysv_ld_2[2] >> 16 & 255 | _sysv_ld_2[3] << 8;
                            incoming[3] = _sysv_ld_3[0] & 16777215 | _sysv_ld_3[1] << 24;
                            incoming[4] = _sysv_ld_3[1] >> 8 & 65535 | _sysv_ld_3[2] << 16;
                            incoming[5] = _sysv_ld_3[2] >> 16 & 255 | _sysv_ld_3[3] << 8;
                            incoming[6] = _sysv_ld_4[0] & 16777215 | _sysv_ld_4[1] << 24;
                            incoming[7] = _sysv_ld_4[1] >> 8 & 65535 | _sysv_ld_4[2] << 16;
                            incoming[8] = _sysv_ld_4[2] >> 16 & 255 | _sysv_ld_4[3] << 8;
                            incoming[9] = _sysv_ld_5[0] & 16777215 | _sysv_ld_5[1] << 24;
                            incoming[10] = _sysv_ld_5[1] >> 8 & 65535 | _sysv_ld_5[2] << 16;
                            incoming[11] = _sysv_ld_5[2] >> 16 & 255 | _sysv_ld_5[3] << 8;
                            incoming[12] = _sysv_ld_6[0] & 16777215 | _sysv_ld_6[1] << 24;
                            incoming[13] = _sysv_ld_6[1] >> 8 & 65535 | _sysv_ld_6[2] << 16;
                            incoming[14] = _sysv_ld_6[2] >> 16 & 255 | _sysv_ld_6[3] << 8;
                            incoming[15] = _sysv_ld_7[0] & 16777215 | _sysv_ld_7[1] << 24;
                            incoming[16] = _sysv_ld_7[1] >> 8 & 65535 | _sysv_ld_7[2] << 16;
                            incoming[17] = _sysv_ld_7[2] >> 16 & 255 | _sysv_ld_7[3] << 8;
                            incoming[18] = _sysv_ld_8[0] & 16777215 | _sysv_ld_8[1] << 24;
                            incoming[19] = _sysv_ld_8[1] >> 8 & 65535 | _sysv_ld_8[2] << 16;
                            incoming[20] = _sysv_ld_8[2] >> 16 & 255 | _sysv_ld_8[3] << 8;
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
                        for (int pair_3 = 0; pair_3 < 3; pair_3++) {
                            words[pair_3] = _local_o_words_reg_1[pair_3];
                        }
                    } else if (peer_rank > 0) {
                        #pragma unroll
                        for (int pair_4 = 0; pair_4 < 3; pair_4++) {
                            words[pair_4] = incoming[pair_4];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_5 = 0; pair_5 < 3; pair_5++) {
                            words[pair_5] = incoming[pair_5];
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
                    unsigned int words_2[3];
                    if (1 == peer_rank) {
                        #pragma unroll
                        for (int pair_6 = 0; pair_6 < 3; pair_6++) {
                            words_2[pair_6] = _local_o_words_reg_1[pair_6];
                        }
                    } else if (peer_rank > 1) {
                        #pragma unroll
                        for (int pair_7 = 0; pair_7 < 3; pair_7++) {
                            words_2[pair_7] = incoming[3 + pair_7];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_8 = 0; pair_8 < 3; pair_8++) {
                            words_2[pair_8] = incoming[pair_8];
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
                    for (int item_20 = 0; item_20 < 6; item_20++) {
                        sums[item_20] = sums[item_20] + words_2_f32[item_20];
                    }
                    unsigned int words_3[3];
                    if (2 == peer_rank) {
                        #pragma unroll
                        for (int pair_9 = 0; pair_9 < 3; pair_9++) {
                            words_3[pair_9] = _local_o_words_reg_1[pair_9];
                        }
                    } else if (peer_rank > 2) {
                        #pragma unroll
                        for (int pair_10 = 0; pair_10 < 3; pair_10++) {
                            words_3[pair_10] = incoming[6 + pair_10];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_11 = 0; pair_11 < 3; pair_11++) {
                            words_3[pair_11] = incoming[3 + pair_11];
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
                    for (int item_21 = 0; item_21 < 6; item_21++) {
                        sums[item_21] = sums[item_21] + words_3_f32[item_21];
                    }
                    unsigned int words_4[3];
                    if (3 == peer_rank) {
                        #pragma unroll
                        for (int pair_12 = 0; pair_12 < 3; pair_12++) {
                            words_4[pair_12] = _local_o_words_reg_1[pair_12];
                        }
                    } else if (peer_rank > 3) {
                        #pragma unroll
                        for (int pair_13 = 0; pair_13 < 3; pair_13++) {
                            words_4[pair_13] = incoming[9 + pair_13];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_14 = 0; pair_14 < 3; pair_14++) {
                            words_4[pair_14] = incoming[6 + pair_14];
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
                    for (int item_22 = 0; item_22 < 6; item_22++) {
                        sums[item_22] = sums[item_22] + words_4_f32[item_22];
                    }
                    unsigned int words_5[3];
                    if (4 == peer_rank) {
                        #pragma unroll
                        for (int pair_15 = 0; pair_15 < 3; pair_15++) {
                            words_5[pair_15] = _local_o_words_reg_1[pair_15];
                        }
                    } else if (peer_rank > 4) {
                        #pragma unroll
                        for (int pair_16 = 0; pair_16 < 3; pair_16++) {
                            words_5[pair_16] = incoming[12 + pair_16];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_17 = 0; pair_17 < 3; pair_17++) {
                            words_5[pair_17] = incoming[9 + pair_17];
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
                    for (int item_23 = 0; item_23 < 6; item_23++) {
                        sums[item_23] = sums[item_23] + words_5_f32[item_23];
                    }
                    unsigned int words_6[3];
                    if (5 == peer_rank) {
                        #pragma unroll
                        for (int pair_18 = 0; pair_18 < 3; pair_18++) {
                            words_6[pair_18] = _local_o_words_reg_1[pair_18];
                        }
                    } else if (peer_rank > 5) {
                        #pragma unroll
                        for (int pair_19 = 0; pair_19 < 3; pair_19++) {
                            words_6[pair_19] = incoming[15 + pair_19];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_20 = 0; pair_20 < 3; pair_20++) {
                            words_6[pair_20] = incoming[12 + pair_20];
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
                    for (int item_24 = 0; item_24 < 6; item_24++) {
                        sums[item_24] = sums[item_24] + words_6_f32[item_24];
                    }
                    unsigned int words_7[3];
                    if (6 == peer_rank) {
                        #pragma unroll
                        for (int pair_21 = 0; pair_21 < 3; pair_21++) {
                            words_7[pair_21] = _local_o_words_reg_1[pair_21];
                        }
                    } else if (peer_rank > 6) {
                        #pragma unroll
                        for (int pair_22 = 0; pair_22 < 3; pair_22++) {
                            words_7[pair_22] = incoming[18 + pair_22];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_23 = 0; pair_23 < 3; pair_23++) {
                            words_7[pair_23] = incoming[15 + pair_23];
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
                    for (int item_25 = 0; item_25 < 6; item_25++) {
                        sums[item_25] = sums[item_25] + words_7_f32[item_25];
                    }
                    unsigned int words_8[3];
                    if (7 == peer_rank) {
                        #pragma unroll
                        for (int pair_24 = 0; pair_24 < 3; pair_24++) {
                            words_8[pair_24] = _local_o_words_reg_1[pair_24];
                        }
                    } else if (peer_rank > 7) {
                        #pragma unroll
                        for (int pair_25 = 0; pair_25 < 3; pair_25++) {
                            words_8[pair_25] = incoming[18 + pair_25];
                        }
                    } else {
                        #pragma unroll
                        for (int pair_26 = 0; pair_26 < 3; pair_26++) {
                            words_8[pair_26] = incoming[18 + pair_26];
                        }
                    }
                    float words_8_f32[6];
                    #pragma unroll
                    for (int _pair = 0; _pair < 3; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_8_f32[_pair * 2])[0]), "=f"((&words_8_f32[_pair * 2])[1])
                            : "r"(words_8[_pair]));
                    }
                    #pragma unroll
                    for (int item_26 = 0; item_26 < 6; item_26++) {
                        sums[item_26] = sums[item_26] + words_8_f32[item_26];
                    }
                    unsigned int reduced_1[3];
                    #pragma unroll
                    for (int _lp = 0; _lp < 3; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sums[_lp*2 + 0], sums[_lp*2+1 + 0]));
                        reduced_1[_lp] = *(uint32_t*)&_bf2;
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
                            : "r"(reduced_1[_pair]));
                    }
                    Final[row_1] = reduced_f32[0] + residual_1[0];
                    Final[row_1 + 1] = reduced_f32[1] + residual_1[1];
                    Final[row_1 + 2] = reduced_f32[2] + residual_1[2];
                    Final[row_1 + 3] = reduced_f32[3] + residual_1[3];
                    Final[row_1 + 4] = reduced_f32[4] + residual_1[4];
                    Final[row_1 + 5] = reduced_f32[5] + residual_1[5];
                    if (chunk_1 == 0) {
                        #pragma unroll
                        for (int packet = 0; packet < 7; packet++) {
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + token_0_2 * 7 + packet))), "r"(static_cast<unsigned int>(epoch + 1)) : "memory");
                        }
                    }
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 9)) : "memory");
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch + 1) * 32 + 10)) : "memory");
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
            if (bid < 128 && warp >= 10 && lane == 0) {
                unsigned long long address_3 = (unsigned long long)Flags + 46916;
                unsigned long long pad_3 = 32768 - (address_3 & 32767) & 32767;
                int calibrated = 11729 + (int)(pad_3 >> 2) + (warp - 10) * 1024 + bid;
                unsigned int _atomic_old_1 = atomicAdd(Flags + calibrated, 0);
                unsigned int warm = _atomic_old_1;
                unsigned long long before = 0;
                if (warm != 4294967295u) {
                    unsigned long long gtimer_0;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0) :: "memory");
                    before = gtimer_0;
                }
                unsigned int _atomic_old_2 = atomicAdd(Flags + calibrated, 0);
                unsigned int timed = _atomic_old_2;
                unsigned long long after = before;
                if (timed != 4294967295u) {
                    unsigned long long gtimer_0_1;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0_1) :: "memory");
                    after = gtimer_0_1;
                }
                copy_ns[warp - 10] = (unsigned int)(after - before);
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            int lane_0 = tid - 256;
            if (bid >= 128) {
                unsigned long long l2_range_policy_0_1;
                asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                    : "=l"(l2_range_policy_0_1) : "l"(SharedUp), "r"(6291456), "r"(6291456));
                #pragma unroll 1
                for (int page_1 = 0; page_1 < 3; page_1++) {
                    int slot_s = page_1 % 3;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(sh_empty_addr + (slot_s) * 8, page_1 / 3 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(sh_full_addr + (slot_s) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_s * 32768)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedUp) + ((unsigned long long)((unsigned long long)((bid - 128) * 12 + page_1) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(sh_full_addr + (slot_s) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                #pragma unroll 1
                for (int page_2 = 3; page_2 < 12; page_2++) {
                    int slot_s_1 = page_2 % 3;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(sh_empty_addr + (slot_s_1) * 8, page_2 / 3 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(sh_full_addr + (slot_s_1) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_s_1 * 32768)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedUp) + ((unsigned long long)((unsigned long long)((bid - 128) * 12 + page_2) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(sh_full_addr + (slot_s_1) * 8), "l"(l2_range_policy_0_1) : "memory");
                        }
                    }
                }
            } else {
                if (lane_0 < 24) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_0 * 16)), "l"(X + (lane_0 / 6 * 6144 + bid * 48 + lane_0 % 6 * 8)));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                unsigned int epoch_1 = epoch_slot[0];
                if (warp == 9) {
                    if (elect_sync()) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 28))), "r"(static_cast<unsigned int>(epoch_1 + 1)) : "memory");
                    }
                }
                if (warp == 8) {
                    if (elect_sync()) {
                        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(reinterpret_cast<uint8_t*>(ExpertScales) + 4096)) : "memory");
                        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)(reinterpret_cast<uint8_t*>(ExpertScales) + 4224)) : "memory");
                    }
                }
                unsigned int latency0 = copy_ns[0];
                unsigned int latency1 = copy_ns[1];
                unsigned long long address_4 = (unsigned long long)Flags + 46916;
                unsigned long long pad_4 = 32768 - (address_4 & 32767) & 32767;
                int polled = 11729 + (int)(pad_4 >> 2) + (int)(latency1 < latency0) * 1024;
                int lane_1 = tid - 256;
                int slot_owned = (int)(lane_1 < 128);
                int _min_0 = ((lane_1) < (127) ? (lane_1) : (127));
                int slot_index = polled + _min_0;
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
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                unsigned long long address_2_1 = (unsigned long long)Flags + 46916;
                unsigned long long pad_3_1 = 32768 - (address_2_1 & 32767) & 32767;
                int lamport_base = 2 * (11729 + (int)(pad_3_1 >> 2)) - polled + (3 + 2 * (int)(epoch_1 % 2)) * 1024;
                unsigned int kept_4[8];
                #pragma unroll 1
                for (int reread = 0; reread < 1; reread += 0) {
                    int present = 1;
                    uint32_t _sysv_ld_0[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_0[0]), "=r"(_sysv_ld_0[1]), "=r"(_sysv_ld_0[2]), "=r"(_sysv_ld_0[3]) : "l"(Flags + (lamport_base + lane_0 * 4)) : "memory");
                    #pragma unroll
                    for (int item_27 = 0; item_27 < 4; item_27++) {
                        kept_4[item_27] = _sysv_ld_0[item_27];
                        present = present & (int)(_sysv_ld_0[item_27] != 0);
                    }
                    uint32_t _sysv_ld_1[4];
                    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_1[0]), "=r"(_sysv_ld_1[1]), "=r"(_sysv_ld_1[2]), "=r"(_sysv_ld_1[3]) : "l"(Flags + (lamport_base + (lane_0 + 128) * 4)) : "memory");
                    #pragma unroll
                    for (int item_28 = 0; item_28 < 4; item_28++) {
                        kept_4[4 + item_28] = _sysv_ld_1[item_28];
                        present = present & (int)(_sysv_ld_1[item_28] != 0);
                    }
                    int _vote_1 = __all_sync(0xFFFFFFFF, present != 0);
                    if (_vote_1 != 0) {
                        break;
                    }
                }
                #pragma unroll
                for (int item_29 = 0; item_29 < 4; item_29++) {
                    logits_words[lane_0 * 4 + item_29] = kept_4[item_29] ^ 2147483648u;
                }
                #pragma unroll
                for (int item_30 = 0; item_30 < 4; item_30++) {
                    logits_words[(lane_0 + 128) * 4 + item_30] = kept_4[4 + item_30] ^ 2147483648u;
                }
                asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 1)) : "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int loader_warp = warp - 8;
                mbarrier_wait(union_full_addr, 0);
                int count_f_1 = union_count[0];
                int group_f_1 = bid / 16;
                int rb_f_1 = bid % 16;
                int _max_0 = (((count_f_1 - group_f_1 + 8 - 1) / 8) > (0) ? ((count_f_1 - group_f_1 + 8 - 1) / 8) : (0));
                int _min_1 = ((_max_0) < (4) ? (_max_0) : (4));
                int present_f_1 = _min_1;
                if (loader_warp < present_f_1) {
                    int up_expert_v = union_ids[group_f_1 + 8 * loader_warp];
                    int up_row_v = 16 * rb_f_1 + lane % 16 + (int)(lane < 16) * 256;
                    int up_scale_v = up_expert_v * 196608 + up_row_v / 128 * 49152 + up_row_v % 32 * 16 + up_row_v / 32 % 4 * 4;
                    unsigned long long* header_words = reinterpret_cast<unsigned long long*>(ExpertScales);
                    unsigned long long w13_scale_address = header_words[544];
                    uint8_t* w13_scales = reinterpret_cast<uint8_t*>(w13_scale_address);
                    int up_scale_dst = 16384 + loader_warp * 512 + lane * 16;
                    #pragma unroll 1
                    for (int ks_v = 0; ks_v < 24; ks_v++) {
                        int stage_v = ks_v % 6;
                        mbarrier_wait(up_free_addr + (stage_v) * 8, ks_v / 6 % 2 ^ 1);
                        if (loader_warp == 0) {
                        }
                        #pragma unroll
                        for (int jj_7 = 0; jj_7 < 4; jj_7++) {
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                                :: "r"(ring_addr + (unsigned int)(stage_v * 18432 + up_scale_dst + jj_7 * 4)), "l"(w13_scales + (up_scale_v + (4 * ks_v + jj_7) * 512)));
                        }
                        asm volatile(
                            "{\n\t"
                            "cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n\t"
                            "}"
                            :: "r"(up_full_addr + (stage_v) * 8) : "memory");
                        __syncwarp();
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_arrive_expect_tx(up_full_addr + (stage_v) * 8, present_f_1 * 4096);
                            }
                        }
                        if (elect_sync()) {
                            asm volatile(
                                "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3}], [%4], %5;"
                                :: "r"(ring_addr + (unsigned int)(stage_v * 18432 + loader_warp * 4096)), "l"(reinterpret_cast<uint8_t*>(ExpertScales) + 4096), "r"(ks_v * 128), "r"(up_expert_v * 512 + 16 * rb_f_1 + ((0) ? 0 : 256)),
                                   "r"(up_full_addr + (stage_v) * 8), "l"(0x12F0000000000000ULL) : "memory");
                            asm volatile(
                                "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3}], [%4], %5;"
                                :: "r"(ring_addr + (unsigned int)(stage_v * 18432 + loader_warp * 4096 + 2048)), "l"(reinterpret_cast<uint8_t*>(ExpertScales) + 4096), "r"(ks_v * 128), "r"(up_expert_v * 512 + 16 * rb_f_1 + ((1) ? 0 : 256)),
                                   "r"(up_full_addr + (stage_v) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        }
                    }
                }
                if (loader_warp == 0) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 4)) : "memory");
                    mbarrier_wait(acc_ready_addr, 0);
                    unsigned long long l2_range_policy_0_2;
                    asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                        : "=l"(l2_range_policy_0_2) : "l"(RoutedDown), "r"(226492416), "r"(226492416));
                    if (warp == 8) {
                        if (elect_sync()) {
                            unsigned long long l2_range_policy_1;
                            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                                : "=l"(l2_range_policy_1) : "l"(SharedDown), "r"(3145728), "r"(3145728));
                            mbarrier_arrive_expect_tx(shared_down_full_addr, 24576);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(shared_down_bytes_addr), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SharedDown) + ((unsigned long long)((unsigned long long)bid * 24576) * (unsigned long long)1))), "r"((uint32_t)(24576)),
                                   "r"(shared_down_full_addr), "l"(l2_range_policy_1) : "memory");
                        }
                    }
                    int _min_2 = ((count_f_1) < (16) ? (count_f_1) : (16));
                    #pragma unroll 1
                    for (int u = 0; u < _min_2; u++) {
                        if (u == 6) {
                            mbarrier_wait(planes_full_addr, 0);
                        }
                        if (warp == 8) {
                            if (elect_sync()) {
                                int ring_r = u % 16;
                                mbarrier_arrive_expect_tx(dn_full_addr + (ring_r) * 8, 6144);
                                asm volatile(
                                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                    " [%0], [%1, {%2, %3}], [%4], %5;"
                                    :: "r"(ring_addr + (unsigned int)(ring_r * 7168)), "l"(reinterpret_cast<uint8_t*>(ExpertScales) + 4224), "r"(0), "r"(union_ids[u] * 6144 + bid * 48),
                                       "r"(dn_full_addr + (ring_r) * 8), "l"(0x12F0000000000000ULL) : "memory");
                            }
                        }
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 7)) : "memory");
                    mbarrier_wait(weights_ready_addr, 0);
                    float total_l[16];
                    #pragma unroll
                    for (int r = 0; r < 16; r++) {
                        total_l[r] = 0.0f;
                    }
                    #pragma unroll 1
                    for (int u_r = 0; u_r < count_f_1; u_r++) {
                        int d_r = u_r % 6;
                        float weight_l = 0.0f;
                        if (lane < 4) {
                            weight_l = slot_weights[u_r * 4 + lane];
                        }
                        mbarrier_wait(d_full_addr + (d_r) * 8, u_r / 6 % 2);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float _tmem_load_0[16];
                        tmem_ld_x16(&_tmem_load_0[0], taddr + (unsigned int)(lane << 16) + (unsigned int)(d_r * 48) + 32);
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int r_1 = 0; r_1 < 16; r_1++) {
                            float _fma_0 = __fmaf_rn(_tmem_load_0[r_1], weight_l, total_l[r_1]);
                            total_l[r_1] = _fma_0;
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_arrive(d_free_addr + (d_r * 2 + u_r / 6 % 2) * 8);
                                if (count_f_1 > u_r + 16) {
                                    int ring_r_1 = (u_r + 16) % 16;
                                    mbarrier_arrive_expect_tx(dn_full_addr + (ring_r_1) * 8, 6144);
                                    asm volatile(
                                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                        " [%0], [%1, {%2, %3}], [%4], %5;"
                                        :: "r"(ring_addr + (unsigned int)(ring_r_1 * 7168)), "l"(reinterpret_cast<uint8_t*>(ExpertScales) + 4224), "r"(0), "r"(union_ids[u_r + 16] * 6144 + bid * 48),
                                           "r"(dn_full_addr + (ring_r_1) * 8), "l"(0x12F0000000000000ULL) : "memory");
                                }
                            }
                        }
                    }
                    if (lane < 4) {
                        #pragma unroll
                        for (int r_2 = 0; r_2 < 16; r_2++) {
                            scratch[1544 + lane * 48 + 32 + r_2] = total_l[r_2];
                        }
                    }
                    __syncwarp();
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_arrive(routed_done_addr);
                        }
                    }
                } else {
                    if (loader_warp == 3) {
                        mbarrier_wait(planes_stored_addr, 0);
                        if (warp == 11) {
                            if (elect_sync()) {
                                asm volatile("fence.release.gpu;" ::: "memory");
                                unsigned long long address_0_1 = (unsigned long long)Flags + 46916;
                                unsigned long long pad_1_2 = 32768 - (address_0_1 & 32767) & 32767;
                                int base_7 = 11729 + (int)(pad_1_2 >> 2) + (256 + bid);
                                unsigned int _atomic_old_3 = atomicAdd(Flags + base_7, 4);
                                unsigned int _atomic_old_4 = atomicAdd(Flags + (base_7 + 1024), 4);
                                unsigned int _atomic_old_5 = atomicAdd(Flags + (11601 + bid), 4);
                                unsigned int _atomic_old_6 = atomicAdd(Flags + (144 + bid), 1);
                            }
                        }
                    }
                    int admit_lane = lane_0 - 32;
                    mbarrier_wait(xq_ready_addr, 0);
                    unsigned int target = epoch_1 * 4 + 4;
                    #pragma unroll 1
                    for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                        int satisfied_1 = 1;
                        int cta = admit_lane % 32;
                        uint32_t _relaxed_ld_1;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Flags + (polled + 256 + cta)) : "memory");
                        unsigned int seen_up = _relaxed_ld_1;
                        satisfied_1 = satisfied_1 & (int)((int)(seen_up - target) >= 0);
                        int cta_0 = admit_lane % 32 + 32;
                        uint32_t _relaxed_ld_2;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Flags + (polled + 256 + cta_0)) : "memory");
                        unsigned int seen_up_1 = _relaxed_ld_2;
                        satisfied_1 = satisfied_1 & (int)((int)(seen_up_1 - target) >= 0);
                        int cta_2 = admit_lane % 32 + 64;
                        uint32_t _relaxed_ld_3;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_3) : "l"(Flags + (polled + 256 + cta_2)) : "memory");
                        unsigned int seen_up_3 = _relaxed_ld_3;
                        satisfied_1 = satisfied_1 & (int)((int)(seen_up_3 - target) >= 0);
                        int cta_4 = admit_lane % 32 + 96;
                        uint32_t _relaxed_ld_4;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_4) : "l"(Flags + (polled + 256 + cta_4)) : "memory");
                        unsigned int seen_up_5 = _relaxed_ld_4;
                        satisfied_1 = satisfied_1 & (int)((int)(seen_up_5 - target) >= 0);
                        unsigned int shared_seen = epoch_1 + 1;
                        if (admit_lane % 32 < 16) {
                            uint32_t _relaxed_ld_5;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_5) : "l"(Flags + (polled + 128 + admit_lane % 32)) : "memory");
                            shared_seen = _relaxed_ld_5;
                        }
                        satisfied_1 = satisfied_1 & (int)((int)(shared_seen - (epoch_1 + 1)) >= 0);
                        int _vote_2 = __all_sync(0xFFFFFFFF, satisfied_1 != 0);
                        if (_vote_2 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    __syncwarp();
                    int token_l = lane / 8;
                    int code_l = lane % 8;
                    int src_code = (loader_warp * 4 + token_l) * 144 + code_l * 16;
                    int dst_code = (loader_warp - 1) * 1024 + token_l * 128 + (code_l ^ token_l) * 16;
                    #pragma unroll 1
                    for (int u_l = loader_warp - 1; u_l < count_f_1; u_l += 3) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(atom_words_addr + (unsigned int)dst_code), "l"(Activation + src_code));
                        src_code = src_code + 1728;
                        dst_code = dst_code + 3072;
                    }
                    #pragma unroll
                    for (int batch_l = 0; batch_l < 2; batch_l++) {
                        int scale_l = admit_lane + batch_l * 96;
                        if (scale_l < count_f_1 * 4) {
                            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                                :: "r"(token_scale_words_addr + (unsigned int)(scale_l * 16)), "l"(Activation + ((4 + scale_l) * 144 + 128)));
                        }
                    }
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(plane_words_addr + (unsigned int)((loader_warp - 1) * 264 * 2) + (unsigned int)(lane * 16)), "l"(SharedActivation + ((loader_warp - 1) * 256 + lane * 8)));
                    if (loader_warp == 1) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(plane_words_addr + 1584 + (unsigned int)(lane * 16)), "l"(SharedActivation + (768 + lane * 8)));
                    }
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 0;");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(planes_full_addr);
                    if (admit_lane == 0) {
                        unsigned int _atomic_old_7 = atomicAdd(Flags + (288 + bid), 1);
                    }
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (720 + bid * 41 + 29 + warp))), "r"(static_cast<unsigned int>((epoch_1 + 1) * 32 + 6)) : "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int u_l_1 = loader_warp; u_l_1 < count_f_1; u_l_1 += 4) {
                        int d_m = u_l_1 % 6;
                        mbarrier_wait(dn_full_addr + (u_l_1 % 16) * 8, u_l_1 / 16 % 2);
                        mbarrier_wait(dn_sf_full_addr + (u_l_1 % 8) * 8, u_l_1 / 8 % 2);
                        if (u_l_1 >= 6) {
                            mbarrier_wait(d_free_addr + (d_m * 2 + (u_l_1 - 6) / 6 % 2) * 8, (u_l_1 - 6) / 12 % 2);
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        if (elect_sync()) {
                            tcgen05_cp_32x128b_warpx4(tmem_dn_sfa + u_l_1 % 6 * 16, make_sf_cp_desc_sbo128(sfa_stage_addr + (unsigned int)(u_l_1 % 8 * 64)));
                            tcgen05_cp_32x128b_warpx4((tmem_dn_sfa + u_l_1 % 6 * 16 + 4), make_sf_cp_desc_sbo128((sfa_stage_addr + (unsigned int)(u_l_1 % 8 * 64) + 512)));
                            tcgen05_cp_32x128b_warpx4((tmem_dn_sfa + u_l_1 % 6 * 16 + 8), make_sf_cp_desc_sbo128((sfa_stage_addr + (unsigned int)(u_l_1 % 8 * 64) + 1024)));
                            tcgen05_cp_32x128b_warpx4((tmem_dn_sfa + u_l_1 % 6 * 16 + 12), make_sf_cp_desc_sbo128((sfa_stage_addr + (unsigned int)(u_l_1 % 8 * 64) + 1536)));
                        }
                        if (elect_sync()) {
                            tcgen05_cp_32x128b_warpx4(tmem_dn_sfb + u_l_1 % 6 * 16, make_sf_cp_desc_sbo128(sfb_stage_addr + (unsigned int)(u_l_1 % 8 * 2048)));
                            tcgen05_cp_32x128b_warpx4((tmem_dn_sfb + u_l_1 % 6 * 16 + 4), make_sf_cp_desc_sbo128((sfb_stage_addr + (unsigned int)(u_l_1 % 8 * 2048) + 512)));
                            tcgen05_cp_32x128b_warpx4((tmem_dn_sfb + u_l_1 % 6 * 16 + 8), make_sf_cp_desc_sbo128((sfb_stage_addr + (unsigned int)(u_l_1 % 8 * 2048) + 1024)));
                            tcgen05_cp_32x128b_warpx4((tmem_dn_sfb + u_l_1 % 6 * 16 + 12), make_sf_cp_desc_sbo128((sfb_stage_addr + (unsigned int)(u_l_1 % 8 * 2048) + 1536)));
                        }
                        int _mma_a_lo_0 = make_warp_uniform((((smem_dn_a_addr) >> 4) & 0x3FFF) + (u_l_1) * 64);
                        int _mma_b_lo_0 = make_warp_uniform((((smem_dn_w_addr) >> 4) & 0x3FFF) + (u_l_1 % 16) * 448);
                        if (elect_sync()) {
                            {
                                uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_0) | ((uint64_t)0x40004040 << 32);
                                uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_0) | ((uint64_t)0x40004040 << 32);

                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m * 48)), a_desc + 0, b_desc + 0,
                                    0x80c0480U, tmem_dn_sfa + u_l_1 % 6 * 16 + 0, tmem_dn_sfb + u_l_1 % 6 * 16 + 0, 0);
                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m * 48)), a_desc + 2, b_desc + 2,
                                    0x80c0480U, tmem_dn_sfa + u_l_1 % 6 * 16 + 4, tmem_dn_sfb + u_l_1 % 6 * 16 + 4, 1);
                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m * 48)), a_desc + 4, b_desc + 4,
                                    0x80c0480U, tmem_dn_sfa + u_l_1 % 6 * 16 + 8, tmem_dn_sfb + u_l_1 % 6 * 16 + 8, 1);
                                tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m * 48)), a_desc + 6, b_desc + 6,
                                    0x80c0480U, tmem_dn_sfa + u_l_1 % 6 * 16 + 12, tmem_dn_sfb + u_l_1 % 6 * 16 + 12, 1);
                            }
                        }
                        elect_commit(d_full_addr + (d_m) * 8);
                    }
                }
            }
        }
    }
    // ---- Role: readout ----
    if (warp == 12) {
        { // readout_main
            if (bid < 128) {
                int lane_o = lane;
                mbarrier_wait(union_full_addr, 0);
                int count_f_2 = union_count[0];
                int group_f_2 = bid / 16;
                int rb_f_2 = bid % 16;
                int _max_2 = (((count_f_2 - group_f_2 + 8 - 1) / 8) > (0) ? ((count_f_2 - group_f_2 + 8 - 1) / 8) : (0));
                int _min_4 = ((_max_2) < (4) ? (_max_2) : (4));
                int present_f_2 = _min_4;
                mbarrier_wait(xq_ready_addr, 0);
                #pragma unroll 1
                for (int ks_o = 1; ks_o < 24; ks_o += 2) {
                    int stage_o = ks_o % 6;
                    mbarrier_wait(up_full_addr + (stage_o) * 8, ks_o / 6 % 2);
                    mbarrier_wait(up_sf_full_addr + (stage_o) * 8, ks_o / 6 % 2);
                    asm volatile("barrier.sync 13, 64;" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int _mma_a_lo_3 = make_warp_uniform((((smem_up_w_addr) >> 4) & 0x3FFF) + (stage_o) * 1152);
                    int _mma_b_lo_3 = make_warp_uniform((((smem_up_x_addr) >> 4) & 0x3FFF) + (ks_o) * 64);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_3) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_3) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 0, b_desc + 0,
                                0x8020480U, tmem_up_w_sf + stage_o * 16 + 0, tmem_up_x_sf + stage_o * 16 + 0, 1);
                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 2, b_desc + 2,
                                0x8020480U, tmem_up_w_sf + stage_o * 16 + 4, tmem_up_x_sf + stage_o * 16 + 4, 1);
                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 4, b_desc + 4,
                                0x8020480U, tmem_up_w_sf + stage_o * 16 + 8, tmem_up_x_sf + stage_o * 16 + 8, 1);
                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 6, b_desc + 6,
                                0x8020480U, tmem_up_w_sf + stage_o * 16 + 12, tmem_up_x_sf + stage_o * 16 + 12, 1);
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (ks_o < 23) {
                        asm volatile("barrier.arrive 14, 64;" ::: "memory");
                    }
                    elect_commit(up_free_addr + (stage_o) * 8);
                }
                elect_commit(acc_ready_addr);
                int _min_5 = ((lane_o) < (count_f_2 - 1) ? (lane_o) : (count_f_2 - 1));
                int expert_w = union_ids[_min_5];
                float down_scale = ExpertScales[512 + expert_w];
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    slot_weights[lane_o * 4 + t] = union_route[lane_o * 4 + t] * down_scale;
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(weights_ready_addr);
                }
                float total_r[32];
                #pragma unroll
                for (int r_3 = 0; r_3 < 32; r_3++) {
                    total_r[r_3] = 0.0f;
                }
                mbarrier_wait(planes_full_addr, 0);
                #pragma unroll 1
                for (int u_o = 0; u_o < count_f_2; u_o++) {
                    int d_o = u_o % 6;
                    float weight_o = 0.0f;
                    if (lane_o < 4) {
                        weight_o = slot_weights[u_o * 4 + lane_o];
                    }
                    mbarrier_wait(d_full_addr + (d_o) * 8, u_o / 6 % 2);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float _tmem_load_1[16];
                    tmem_ld_x16(&_tmem_load_1[0], taddr + (unsigned int)(lane_o << 16) + (unsigned int)(d_o * 48));
                    float _tmem_load_2[16];
                    tmem_ld_x16(&_tmem_load_2[0], taddr + (unsigned int)(lane_o << 16) + (unsigned int)(d_o * 48) + 16);
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    #pragma unroll
                    for (int r_4 = 0; r_4 < 16; r_4++) {
                        float _fma_1 = __fmaf_rn(_tmem_load_1[r_4], weight_o, total_r[r_4]);
                        total_r[r_4] = _fma_1;
                    }
                    #pragma unroll
                    for (int r_5 = 0; r_5 < 16; r_5++) {
                        float _fma_2 = __fmaf_rn(_tmem_load_2[r_5], weight_o, total_r[16 + r_5]);
                        total_r[16 + r_5] = _fma_2;
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (elect_sync()) {
                        mbarrier_arrive(d_free_addr + (d_o * 2 + u_o / 6 % 2) * 8);
                        mbarrier_arrive(dn_sf_free_addr + (u_o % 8) * 8);
                    }
                }
                if (lane_o < 4) {
                    #pragma unroll
                    for (int r_6 = 0; r_6 < 32; r_6++) {
                        scratch[1544 + lane_o * 48 + r_6] = total_r[r_6];
                    }
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(routed_done_addr);
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 13) {
        { // mma_main
            if (bid < 128) {
                mbarrier_wait(union_full_addr, 0);
                int count_f_3 = union_count[0];
                int group_f_3 = bid / 16;
                int rb_f_3 = bid % 16;
                int _max_1 = (((count_f_3 - group_f_3 + 8 - 1) / 8) > (0) ? ((count_f_3 - group_f_3 + 8 - 1) / 8) : (0));
                int _min_3 = ((_max_1) < (4) ? (_max_1) : (4));
                int present_f_3 = _min_3;
                mbarrier_wait(xq_ready_addr, 0);
                #pragma unroll 1
                for (int ks_d = 0; ks_d < 24; ks_d += 2) {
                    int stage_d = ks_d % 6;
                    mbarrier_wait(up_full_addr + (stage_d) * 8, ks_d / 6 % 2);
                    mbarrier_wait(up_sf_full_addr + (stage_d) * 8, ks_d / 6 % 2);
                    if (ks_d > 0) {
                        asm volatile("barrier.sync 14, 64;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int init_d = ((ks_d == 0) ? 1 : 0);
                    int _mma_a_lo_1 = make_warp_uniform((((smem_up_w_addr) >> 4) & 0x3FFF) + (stage_d) * 1152);
                    int _mma_b_lo_1 = make_warp_uniform((((smem_up_x_addr) >> 4) & 0x3FFF) + (ks_d) * 64);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_1) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_1) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 0, b_desc + 0,
                                0x8020480U, tmem_up_w_sf + stage_d * 16 + 0, tmem_up_x_sf + stage_d * 16 + 0, ((init_d) ? 0 : 1));
                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 2, b_desc + 2,
                                0x8020480U, tmem_up_w_sf + stage_d * 16 + 4, tmem_up_x_sf + stage_d * 16 + 4, 1);
                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 4, b_desc + 4,
                                0x8020480U, tmem_up_w_sf + stage_d * 16 + 8, tmem_up_x_sf + stage_d * 16 + 8, 1);
                            tcgen05_mma_mxf4nvf4_bs(tmem_up_acc, a_desc + 6, b_desc + 6,
                                0x8020480U, tmem_up_w_sf + stage_d * 16 + 12, tmem_up_x_sf + stage_d * 16 + 12, 1);
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.arrive 13, 64;" ::: "memory");
                    elect_commit(up_free_addr + (stage_d) * 8);
                }
                elect_commit(acc_ready_addr);
                mbarrier_wait(planes_full_addr, 0);
                #pragma unroll 1
                for (int u_m = 0; u_m < count_f_3; u_m += 4) {
                    int d_m_1 = u_m % 6;
                    mbarrier_wait(dn_full_addr + (u_m % 16) * 8, u_m / 16 % 2);
                    mbarrier_wait(dn_sf_full_addr + (u_m % 8) * 8, u_m / 8 % 2);
                    if (u_m >= 6) {
                        mbarrier_wait(d_free_addr + (d_m_1 * 2 + (u_m - 6) / 6 % 2) * 8, (u_m - 6) / 12 % 2);
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (elect_sync()) {
                        tcgen05_cp_32x128b_warpx4(tmem_dn_sfa + u_m % 6 * 16, make_sf_cp_desc_sbo128(sfa_stage_addr + (unsigned int)(u_m % 8 * 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_dn_sfa + u_m % 6 * 16 + 4), make_sf_cp_desc_sbo128((sfa_stage_addr + (unsigned int)(u_m % 8 * 64) + 512)));
                        tcgen05_cp_32x128b_warpx4((tmem_dn_sfa + u_m % 6 * 16 + 8), make_sf_cp_desc_sbo128((sfa_stage_addr + (unsigned int)(u_m % 8 * 64) + 1024)));
                        tcgen05_cp_32x128b_warpx4((tmem_dn_sfa + u_m % 6 * 16 + 12), make_sf_cp_desc_sbo128((sfa_stage_addr + (unsigned int)(u_m % 8 * 64) + 1536)));
                    }
                    if (elect_sync()) {
                        tcgen05_cp_32x128b_warpx4(tmem_dn_sfb + u_m % 6 * 16, make_sf_cp_desc_sbo128(sfb_stage_addr + (unsigned int)(u_m % 8 * 2048)));
                        tcgen05_cp_32x128b_warpx4((tmem_dn_sfb + u_m % 6 * 16 + 4), make_sf_cp_desc_sbo128((sfb_stage_addr + (unsigned int)(u_m % 8 * 2048) + 512)));
                        tcgen05_cp_32x128b_warpx4((tmem_dn_sfb + u_m % 6 * 16 + 8), make_sf_cp_desc_sbo128((sfb_stage_addr + (unsigned int)(u_m % 8 * 2048) + 1024)));
                        tcgen05_cp_32x128b_warpx4((tmem_dn_sfb + u_m % 6 * 16 + 12), make_sf_cp_desc_sbo128((sfb_stage_addr + (unsigned int)(u_m % 8 * 2048) + 1536)));
                    }
                    int _mma_a_lo_2 = make_warp_uniform((((smem_dn_a_addr) >> 4) & 0x3FFF) + (u_m) * 64);
                    int _mma_b_lo_2 = make_warp_uniform((((smem_dn_w_addr) >> 4) & 0x3FFF) + (u_m % 16) * 448);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_2) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_2) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m_1 * 48)), a_desc + 0, b_desc + 0,
                                0x80c0480U, tmem_dn_sfa + u_m % 6 * 16 + 0, tmem_dn_sfb + u_m % 6 * 16 + 0, 0);
                            tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m_1 * 48)), a_desc + 2, b_desc + 2,
                                0x80c0480U, tmem_dn_sfa + u_m % 6 * 16 + 4, tmem_dn_sfb + u_m % 6 * 16 + 4, 1);
                            tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m_1 * 48)), a_desc + 4, b_desc + 4,
                                0x80c0480U, tmem_dn_sfa + u_m % 6 * 16 + 8, tmem_dn_sfb + u_m % 6 * 16 + 8, 1);
                            tcgen05_mma_mxf4nvf4_bs((tmem_dn_acc + (d_m_1 * 48)), a_desc + 6, b_desc + 6,
                                0x80c0480U, tmem_dn_sfa + u_m % 6 * 16 + 12, tmem_dn_sfb + u_m % 6 * 16 + 12, 1);
                        }
                    }
                    elect_commit(d_full_addr + (d_m_1) * 8);
                }
            }
        }
    }

    // Cleanup
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"

