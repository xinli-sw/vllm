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
#define SMEM_INVERSE4_OFF 228736
#define SMEM_INVERSE4_STAGE_BYTES 16
#define SMEM_INVERSE4_STRIDE 16
#define SMEM_HTDS4_SCRATCH_OFF 222208
#define SMEM_HTDS4_SCRATCH_STAGE_BYTES 6144
#define SMEM_HTDS4_SCRATCH_STRIDE 6144
#define SMEM_HTDS4_LOCAL_OFF 228352
#define SMEM_HTDS4_LOCAL_STAGE_BYTES 384
#define SMEM_HTDS4_LOCAL_STRIDE 384
#define SMEM_HTDS4_LOCAL_WORDS_OFF 228352
#define SMEM_HTDS4_LOCAL_WORDS_STAGE_BYTES 384
#define SMEM_HTDS4_LOCAL_WORDS_STRIDE 384
#define SMEM_HTDS4_INVERSE_OFF 228736
#define SMEM_HTDS4_INVERSE_STAGE_BYTES 16
#define SMEM_HTDS4_INVERSE_STRIDE 16
#define SMEM_TOTAL 228864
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
kernel_glm53_lm_head_top1(__nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ NormWeight, uint8_t* __restrict__ LmHead, float* __restrict__ Logits, unsigned int* __restrict__ Partials, unsigned int* __restrict__ RankRecord, unsigned int* __restrict__ Winner, unsigned int* __restrict__ Done, __nv_bfloat16* __restrict__ NormRows, int* __restrict__ Tokens, int peer_rank, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7, int* __restrict__ SamplingConfig, float* __restrict__ HtdsTable, uint8_t* __restrict__ HtdsPages, float* __restrict__ HtdsGamma, __nv_bfloat16* __restrict__ HtdsOut)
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
    float* inverse4 = reinterpret_cast<float*>(smem_raw + 228736);
    const int inverse4_addr = smem + 228736;
    float* htds4_scratch = reinterpret_cast<float*>(smem_raw + 222208);
    const int htds4_scratch_addr = smem + 222208;
    __nv_bfloat16* htds4_local = reinterpret_cast<__nv_bfloat16*>(smem_raw + 228352);
    const int htds4_local_addr = smem + 228352;
    unsigned int* htds4_local_words = reinterpret_cast<unsigned int*>(smem_raw + 228352);
    const int htds4_local_words_addr = smem + 228352;
    float* htds4_inverse = reinterpret_cast<float*>(smem_raw + 228736);
    const int htds4_inverse_addr = smem + 228736;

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
            unsigned int x_raw[48];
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
            {
                const uint4* _vptr_6 = reinterpret_cast<const uint4*>(X + 6144 + tid * 8);
                uint4* _vdst_6 = reinterpret_cast<uint4*>(&x_raw[12]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_6[_blk] = _vptr_6[_blk];
                }
            }
            {
                const uint4* _vptr_7 = reinterpret_cast<const uint4*>(X + 8192 + tid * 8);
                uint4* _vdst_7 = reinterpret_cast<uint4*>(&x_raw[16]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_7[_blk] = _vptr_7[_blk];
                }
            }
            {
                const uint4* _vptr_8 = reinterpret_cast<const uint4*>(X + 10240 + tid * 8);
                uint4* _vdst_8 = reinterpret_cast<uint4*>(&x_raw[20]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_8[_blk] = _vptr_8[_blk];
                }
            }
            {
                const uint4* _vptr_9 = reinterpret_cast<const uint4*>(X + 12288 + tid * 8);
                uint4* _vdst_9 = reinterpret_cast<uint4*>(&x_raw[24]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_9[_blk] = _vptr_9[_blk];
                }
            }
            {
                const uint4* _vptr_10 = reinterpret_cast<const uint4*>(X + 14336 + tid * 8);
                uint4* _vdst_10 = reinterpret_cast<uint4*>(&x_raw[28]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_10[_blk] = _vptr_10[_blk];
                }
            }
            {
                const uint4* _vptr_11 = reinterpret_cast<const uint4*>(X + 16384 + tid * 8);
                uint4* _vdst_11 = reinterpret_cast<uint4*>(&x_raw[32]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_11[_blk] = _vptr_11[_blk];
                }
            }
            {
                const uint4* _vptr_12 = reinterpret_cast<const uint4*>(X + 18432 + tid * 8);
                uint4* _vdst_12 = reinterpret_cast<uint4*>(&x_raw[36]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_12[_blk] = _vptr_12[_blk];
                }
            }
            {
                const uint4* _vptr_13 = reinterpret_cast<const uint4*>(X + 20480 + tid * 8);
                uint4* _vdst_13 = reinterpret_cast<uint4*>(&x_raw[40]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_13[_blk] = _vptr_13[_blk];
                }
            }
            {
                const uint4* _vptr_14 = reinterpret_cast<const uint4*>(X + 22528 + tid * 8);
                uint4* _vdst_14 = reinterpret_cast<uint4*>(&x_raw[44]);
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vdst_14[_blk] = _vptr_14[_blk];
                }
            }
            float values[96];
            float squares[4];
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
            squares[1] = 0.0f;
            float x_raw_f32_4[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_4[_pair * 2])[0]), "=f"((&x_raw_f32_4[_pair * 2])[1])
                    : "r"(x_raw[12 + _pair]));
            }
            #pragma unroll
            for (int item_3 = 0; item_3 < 8; item_3++) {
                values[24 + item_3] = x_raw_f32_4[item_3];
                float _fma_3 = __fmaf_rn(x_raw_f32_4[item_3], x_raw_f32_4[item_3], squares[1]);
                squares[1] = _fma_3;
            }
            float x_raw_f32_5[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_5[_pair * 2])[0]), "=f"((&x_raw_f32_5[_pair * 2])[1])
                    : "r"(x_raw[16 + _pair]));
            }
            #pragma unroll
            for (int item_4 = 0; item_4 < 8; item_4++) {
                values[24 + (8 + item_4)] = x_raw_f32_5[item_4];
                float _fma_4 = __fmaf_rn(x_raw_f32_5[item_4], x_raw_f32_5[item_4], squares[1]);
                squares[1] = _fma_4;
            }
            float x_raw_f32_6[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_6[_pair * 2])[0]), "=f"((&x_raw_f32_6[_pair * 2])[1])
                    : "r"(x_raw[20 + _pair]));
            }
            #pragma unroll
            for (int item_5 = 0; item_5 < 8; item_5++) {
                values[24 + (16 + item_5)] = x_raw_f32_6[item_5];
                float _fma_5 = __fmaf_rn(x_raw_f32_6[item_5], x_raw_f32_6[item_5], squares[1]);
                squares[1] = _fma_5;
            }
            squares[2] = 0.0f;
            float x_raw_f32_7[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_7[_pair * 2])[0]), "=f"((&x_raw_f32_7[_pair * 2])[1])
                    : "r"(x_raw[24 + _pair]));
            }
            #pragma unroll
            for (int item_6 = 0; item_6 < 8; item_6++) {
                values[48 + item_6] = x_raw_f32_7[item_6];
                float _fma_6 = __fmaf_rn(x_raw_f32_7[item_6], x_raw_f32_7[item_6], squares[2]);
                squares[2] = _fma_6;
            }
            float x_raw_f32_8[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_8[_pair * 2])[0]), "=f"((&x_raw_f32_8[_pair * 2])[1])
                    : "r"(x_raw[28 + _pair]));
            }
            #pragma unroll
            for (int item_7 = 0; item_7 < 8; item_7++) {
                values[48 + (8 + item_7)] = x_raw_f32_8[item_7];
                float _fma_7 = __fmaf_rn(x_raw_f32_8[item_7], x_raw_f32_8[item_7], squares[2]);
                squares[2] = _fma_7;
            }
            float x_raw_f32_9[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_9[_pair * 2])[0]), "=f"((&x_raw_f32_9[_pair * 2])[1])
                    : "r"(x_raw[32 + _pair]));
            }
            #pragma unroll
            for (int item_8 = 0; item_8 < 8; item_8++) {
                values[48 + (16 + item_8)] = x_raw_f32_9[item_8];
                float _fma_8 = __fmaf_rn(x_raw_f32_9[item_8], x_raw_f32_9[item_8], squares[2]);
                squares[2] = _fma_8;
            }
            squares[3] = 0.0f;
            float x_raw_f32_10[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_10[_pair * 2])[0]), "=f"((&x_raw_f32_10[_pair * 2])[1])
                    : "r"(x_raw[36 + _pair]));
            }
            #pragma unroll
            for (int item_9 = 0; item_9 < 8; item_9++) {
                values[72 + item_9] = x_raw_f32_10[item_9];
                float _fma_9 = __fmaf_rn(x_raw_f32_10[item_9], x_raw_f32_10[item_9], squares[3]);
                squares[3] = _fma_9;
            }
            float x_raw_f32_11[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_11[_pair * 2])[0]), "=f"((&x_raw_f32_11[_pair * 2])[1])
                    : "r"(x_raw[40 + _pair]));
            }
            #pragma unroll
            for (int item_10 = 0; item_10 < 8; item_10++) {
                values[72 + (8 + item_10)] = x_raw_f32_11[item_10];
                float _fma_10 = __fmaf_rn(x_raw_f32_11[item_10], x_raw_f32_11[item_10], squares[3]);
                squares[3] = _fma_10;
            }
            float x_raw_f32_12[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    "shl.b32 %0, %2, 16;\n\t"
                    "and.b32 %1, %2, 0xffff0000;\n\t"
                    "}\n"
                    : "=f"((&x_raw_f32_12[_pair * 2])[0]), "=f"((&x_raw_f32_12[_pair * 2])[1])
                    : "r"(x_raw[44 + _pair]));
            }
            #pragma unroll
            for (int item_11 = 0; item_11 < 8; item_11++) {
                values[72 + (16 + item_11)] = x_raw_f32_12[item_11];
                float _fma_11 = __fmaf_rn(x_raw_f32_12[item_11], x_raw_f32_12[item_11], squares[3]);
                squares[3] = _fma_11;
            }
            #pragma unroll
            for (int step = 0; step < 5; step++) {
                float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, squares[0], 16 >> step, 32);
                squares[0] = squares[0] + _shfl_down_0;
                float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, squares[1], 16 >> step, 32);
                squares[1] = squares[1] + _shfl_down_1;
                float _shfl_down_2 = __shfl_down_sync(0xFFFFFFFF, squares[2], 16 >> step, 32);
                squares[2] = squares[2] + _shfl_down_2;
                float _shfl_down_3 = __shfl_down_sync(0xFFFFFFFF, squares[3], 16 >> step, 32);
                squares[3] = squares[3] + _shfl_down_3;
            }
            if (lane == 0) {
                scratch[warp] = squares[0];
                scratch[8 + warp] = squares[1];
                scratch[16 + warp] = squares[2];
                scratch[24 + warp] = squares[3];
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
            for (int item_12 = 0; item_12 < 8; item_12++) {
                row_normalized[item_12] = values[item_12] * inverse * raw_gamma_f32[item_12];
            }
            unsigned int row_packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized[_lp*2 + 0], row_normalized[_lp*2+1 + 0]));
                row_packed[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)(tid * 8 * 2)), "r"(row_packed[0]), "r"(row_packed[1]), "r"(row_packed[2]), "r"(row_packed[3]) : "memory");
            float row_normalized_13[8];
            #pragma unroll
            for (int item_13 = 0; item_13 < 8; item_13++) {
                row_normalized_13[item_13] = values[8 + item_13] * inverse * raw_gamma_0_f32[item_13];
            }
            unsigned int row_packed_14[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_13[_lp*2 + 0], row_normalized_13[_lp*2+1 + 0]));
                row_packed_14[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((2048 + tid * 8) * 2)), "r"(row_packed_14[0]), "r"(row_packed_14[1]), "r"(row_packed_14[2]), "r"(row_packed_14[3]) : "memory");
            float row_normalized_15[8];
            #pragma unroll
            for (int item_14 = 0; item_14 < 8; item_14++) {
                row_normalized_15[item_14] = values[16 + item_14] * inverse * raw_gamma_1_f32[item_14];
            }
            unsigned int row_packed_16[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_15[_lp*2 + 0], row_normalized_15[_lp*2+1 + 0]));
                row_packed_16[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((4096 + tid * 8) * 2)), "r"(row_packed_16[0]), "r"(row_packed_16[1]), "r"(row_packed_16[2]), "r"(row_packed_16[3]) : "memory");
            float total_17 = scratch[8];
            #pragma unroll
            for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                total_17 = total_17 + scratch[8 + warp_2];
            }
            float _fdiv_rn_1 = __fdiv_rn(total_17, 6144.0f);
            float _rsqrt_1 = rsqrtf(_fdiv_rn_1 + 1e-05f);
            float inverse_18 = _rsqrt_1;
            float row_normalized_19[8];
            #pragma unroll
            for (int item_15 = 0; item_15 < 8; item_15++) {
                row_normalized_19[item_15] = values[24 + item_15] * inverse_18 * raw_gamma_f32[item_15];
            }
            unsigned int row_packed_20[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_19[_lp*2 + 0], row_normalized_19[_lp*2+1 + 0]));
                row_packed_20[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((6144 + tid * 8) * 2)), "r"(row_packed_20[0]), "r"(row_packed_20[1]), "r"(row_packed_20[2]), "r"(row_packed_20[3]) : "memory");
            float row_normalized_21[8];
            #pragma unroll
            for (int item_16 = 0; item_16 < 8; item_16++) {
                row_normalized_21[item_16] = values[24 + (8 + item_16)] * inverse_18 * raw_gamma_0_f32[item_16];
            }
            unsigned int row_packed_22[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_21[_lp*2 + 0], row_normalized_21[_lp*2+1 + 0]));
                row_packed_22[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((8192 + tid * 8) * 2)), "r"(row_packed_22[0]), "r"(row_packed_22[1]), "r"(row_packed_22[2]), "r"(row_packed_22[3]) : "memory");
            float row_normalized_23[8];
            #pragma unroll
            for (int item_17 = 0; item_17 < 8; item_17++) {
                row_normalized_23[item_17] = values[24 + (16 + item_17)] * inverse_18 * raw_gamma_1_f32[item_17];
            }
            unsigned int row_packed_24[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_23[_lp*2 + 0], row_normalized_23[_lp*2+1 + 0]));
                row_packed_24[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((10240 + tid * 8) * 2)), "r"(row_packed_24[0]), "r"(row_packed_24[1]), "r"(row_packed_24[2]), "r"(row_packed_24[3]) : "memory");
            float total_25 = scratch[16];
            #pragma unroll
            for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                total_25 = total_25 + scratch[16 + warp_3];
            }
            float _fdiv_rn_2 = __fdiv_rn(total_25, 6144.0f);
            float _rsqrt_2 = rsqrtf(_fdiv_rn_2 + 1e-05f);
            float inverse_26 = _rsqrt_2;
            float row_normalized_27[8];
            #pragma unroll
            for (int item_18 = 0; item_18 < 8; item_18++) {
                row_normalized_27[item_18] = values[48 + item_18] * inverse_26 * raw_gamma_f32[item_18];
            }
            unsigned int row_packed_28[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_27[_lp*2 + 0], row_normalized_27[_lp*2+1 + 0]));
                row_packed_28[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((12288 + tid * 8) * 2)), "r"(row_packed_28[0]), "r"(row_packed_28[1]), "r"(row_packed_28[2]), "r"(row_packed_28[3]) : "memory");
            float row_normalized_29[8];
            #pragma unroll
            for (int item_19 = 0; item_19 < 8; item_19++) {
                row_normalized_29[item_19] = values[48 + (8 + item_19)] * inverse_26 * raw_gamma_0_f32[item_19];
            }
            unsigned int row_packed_30[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_29[_lp*2 + 0], row_normalized_29[_lp*2+1 + 0]));
                row_packed_30[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((14336 + tid * 8) * 2)), "r"(row_packed_30[0]), "r"(row_packed_30[1]), "r"(row_packed_30[2]), "r"(row_packed_30[3]) : "memory");
            float row_normalized_31[8];
            #pragma unroll
            for (int item_20 = 0; item_20 < 8; item_20++) {
                row_normalized_31[item_20] = values[48 + (16 + item_20)] * inverse_26 * raw_gamma_1_f32[item_20];
            }
            unsigned int row_packed_32[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_31[_lp*2 + 0], row_normalized_31[_lp*2+1 + 0]));
                row_packed_32[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((16384 + tid * 8) * 2)), "r"(row_packed_32[0]), "r"(row_packed_32[1]), "r"(row_packed_32[2]), "r"(row_packed_32[3]) : "memory");
            float total_33 = scratch[24];
            #pragma unroll
            for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                total_33 = total_33 + scratch[24 + warp_4];
            }
            float _fdiv_rn_3 = __fdiv_rn(total_33, 6144.0f);
            float _rsqrt_3 = rsqrtf(_fdiv_rn_3 + 1e-05f);
            float inverse_34 = _rsqrt_3;
            float row_normalized_35[8];
            #pragma unroll
            for (int item_21 = 0; item_21 < 8; item_21++) {
                row_normalized_35[item_21] = values[72 + item_21] * inverse_34 * raw_gamma_f32[item_21];
            }
            unsigned int row_packed_36[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_35[_lp*2 + 0], row_normalized_35[_lp*2+1 + 0]));
                row_packed_36[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((18432 + tid * 8) * 2)), "r"(row_packed_36[0]), "r"(row_packed_36[1]), "r"(row_packed_36[2]), "r"(row_packed_36[3]) : "memory");
            float row_normalized_37[8];
            #pragma unroll
            for (int item_22 = 0; item_22 < 8; item_22++) {
                row_normalized_37[item_22] = values[72 + (8 + item_22)] * inverse_34 * raw_gamma_0_f32[item_22];
            }
            unsigned int row_packed_38[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_37[_lp*2 + 0], row_normalized_37[_lp*2+1 + 0]));
                row_packed_38[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((20480 + tid * 8) * 2)), "r"(row_packed_38[0]), "r"(row_packed_38[1]), "r"(row_packed_38[2]), "r"(row_packed_38[3]) : "memory");
            float row_normalized_39[8];
            #pragma unroll
            for (int item_23 = 0; item_23 < 8; item_23++) {
                row_normalized_39[item_23] = values[72 + (16 + item_23)] * inverse_34 * raw_gamma_1_f32[item_23];
            }
            unsigned int row_packed_40[4];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(row_normalized_39[_lp*2 + 0], row_normalized_39[_lp*2+1 + 0]));
                row_packed_40[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(norm_addr + (unsigned int)((22528 + tid * 8) * 2)), "r"(row_packed_40[0]), "r"(row_packed_40[1]), "r"(row_packed_40[2]), "r"(row_packed_40[3]) : "memory");
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            int element = bid * 167 + tid;
            if (tid < 167 && element < 24576) {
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
                #pragma unroll 1
                for (int row = 0; row < 4; row++) {
                    float values_0[24];
                    unsigned int _norm_words_reg_0[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_0[_lr] = _smem_ptr[(row * 3072 + tid * 8 / 2) + _lr];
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
                    for (int item_24 = 0; item_24 < 8; item_24++) {
                        values_0[item_24] = _norm_words_reg_0_f32[item_24];
                    }
                    unsigned int _norm_words_reg_1[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_1[_lr] = _smem_ptr[(row * 3072 + (2048 + tid * 8) / 2) + _lr];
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
                    for (int item_25 = 0; item_25 < 8; item_25++) {
                        values_0[8 + item_25] = _norm_words_reg_1_f32[item_25];
                    }
                    unsigned int _norm_words_reg_2[4];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 4; _lr++)
                            _norm_words_reg_2[_lr] = _smem_ptr[(row * 3072 + (4096 + tid * 8) / 2) + _lr];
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
                    for (int item_26 = 0; item_26 < 8; item_26++) {
                        values_0[16 + item_26] = _norm_words_reg_2_f32[item_26];
                    }
                    float squares_1 = 0.0f;
                    #pragma unroll
                    for (int vector = 0; vector < 3; vector++) {
                        #pragma unroll
                        for (int pair = 0; pair < 4; pair++) {
                            float _fma_12 = __fmaf_rn(values_0[vector * 8 + pair * 2], values_0[vector * 8 + pair * 2], values_0[vector * 8 + pair * 2 + 1] * values_0[vector * 8 + pair * 2 + 1]);
                            float pair_sum = _fma_12;
                            squares_1 = squares_1 + pair_sum;
                        }
                    }
                    #pragma unroll
                    for (int step_1 = 0; step_1 < 5; step_1++) {
                        float _shfl_down_4 = __shfl_down_sync(0xFFFFFFFF, squares_1, 16 >> step_1, 32);
                        squares_1 = squares_1 + _shfl_down_4;
                    }
                    if (lane == 0) {
                        scratch[warp] = squares_1;
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    float total_2 = scratch[0];
                    #pragma unroll
                    for (int warp_5 = 1; warp_5 < 8; warp_5++) {
                        total_2 = total_2 + scratch[warp_5];
                    }
                    float _fdiv_rn_4 = __fdiv_rn(total_2, 6144.0f);
                    float mean = _fdiv_rn_4;
                    float _rsqrt_4 = rsqrtf(mean + 1e-05f);
                    float inverse_3 = _rsqrt_4;
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    float row_inverse4 = inverse_3;
                    if (tid == 0) {
                        inverse4[row] = row_inverse4;
                    }
                }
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
            unsigned int _norm_words_reg_6[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_6[_lr] = _smem_ptr[((6144 + warp * 768 + lane * 8) / 2) + _lr];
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
            unsigned int _norm_words_reg_7[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_7[_lr] = _smem_ptr[((6144 + warp * 768 + 256 + lane * 8) / 2) + _lr];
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
                    _norm_words_reg_8[_lr] = _smem_ptr[((6144 + warp * 768 + 512 + lane * 8) / 2) + _lr];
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
                    _norm_words_reg_9[_lr] = _smem_ptr[((12288 + warp * 768 + lane * 8) / 2) + _lr];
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
                    _norm_words_reg_10[_lr] = _smem_ptr[((12288 + warp * 768 + 256 + lane * 8) / 2) + _lr];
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
            unsigned int _norm_words_reg_11[4];
            {
                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _norm_words_reg_11[_lr] = _smem_ptr[((12288 + warp * 768 + 512 + lane * 8) / 2) + _lr];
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
                    _norm_words_reg_12[_lr] = _smem_ptr[((18432 + warp * 768 + lane * 8) / 2) + _lr];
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
                    _norm_words_reg_13[_lr] = _smem_ptr[((18432 + warp * 768 + 256 + lane * 8) / 2) + _lr];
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
                    _norm_words_reg_14[_lr] = _smem_ptr[((18432 + warp * 768 + 512 + lane * 8) / 2) + _lr];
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
            float2 _f2_0 = make_float2(_norm_words_reg_3_f32[0], _norm_words_reg_6_f32[0]);
            float2 _f2_1 = make_float2(_norm_words_reg_3_f32[1], _norm_words_reg_6_f32[1]);
            float2 _f2_2 = make_float2(_norm_words_reg_3_f32[2], _norm_words_reg_6_f32[2]);
            float2 _f2_3 = make_float2(_norm_words_reg_3_f32[3], _norm_words_reg_6_f32[3]);
            float2 _f2_4 = make_float2(_norm_words_reg_3_f32[4], _norm_words_reg_6_f32[4]);
            float2 _f2_5 = make_float2(_norm_words_reg_3_f32[5], _norm_words_reg_6_f32[5]);
            float2 _f2_6 = make_float2(_norm_words_reg_3_f32[6], _norm_words_reg_6_f32[6]);
            float2 _f2_7 = make_float2(_norm_words_reg_3_f32[7], _norm_words_reg_6_f32[7]);
            float2 _f2_8 = make_float2(_norm_words_reg_4_f32[0], _norm_words_reg_7_f32[0]);
            float2 _f2_9 = make_float2(_norm_words_reg_4_f32[1], _norm_words_reg_7_f32[1]);
            float2 _f2_10 = make_float2(_norm_words_reg_4_f32[2], _norm_words_reg_7_f32[2]);
            float2 _f2_11 = make_float2(_norm_words_reg_4_f32[3], _norm_words_reg_7_f32[3]);
            float2 _f2_12 = make_float2(_norm_words_reg_4_f32[4], _norm_words_reg_7_f32[4]);
            float2 _f2_13 = make_float2(_norm_words_reg_4_f32[5], _norm_words_reg_7_f32[5]);
            float2 _f2_14 = make_float2(_norm_words_reg_4_f32[6], _norm_words_reg_7_f32[6]);
            float2 _f2_15 = make_float2(_norm_words_reg_4_f32[7], _norm_words_reg_7_f32[7]);
            float2 _f2_16 = make_float2(_norm_words_reg_5_f32[0], _norm_words_reg_8_f32[0]);
            float2 _f2_17 = make_float2(_norm_words_reg_5_f32[1], _norm_words_reg_8_f32[1]);
            float2 _f2_18 = make_float2(_norm_words_reg_5_f32[2], _norm_words_reg_8_f32[2]);
            float2 _f2_19 = make_float2(_norm_words_reg_5_f32[3], _norm_words_reg_8_f32[3]);
            float2 _f2_20 = make_float2(_norm_words_reg_5_f32[4], _norm_words_reg_8_f32[4]);
            float2 _f2_21 = make_float2(_norm_words_reg_5_f32[5], _norm_words_reg_8_f32[5]);
            float2 _f2_22 = make_float2(_norm_words_reg_5_f32[6], _norm_words_reg_8_f32[6]);
            float2 _f2_23 = make_float2(_norm_words_reg_5_f32[7], _norm_words_reg_8_f32[7]);
            float2 _f2_24 = make_float2(_norm_words_reg_9_f32[0], _norm_words_reg_12_f32[0]);
            float2 _f2_25 = make_float2(_norm_words_reg_9_f32[1], _norm_words_reg_12_f32[1]);
            float2 _f2_26 = make_float2(_norm_words_reg_9_f32[2], _norm_words_reg_12_f32[2]);
            float2 _f2_27 = make_float2(_norm_words_reg_9_f32[3], _norm_words_reg_12_f32[3]);
            float2 _f2_28 = make_float2(_norm_words_reg_9_f32[4], _norm_words_reg_12_f32[4]);
            float2 _f2_29 = make_float2(_norm_words_reg_9_f32[5], _norm_words_reg_12_f32[5]);
            float2 _f2_30 = make_float2(_norm_words_reg_9_f32[6], _norm_words_reg_12_f32[6]);
            float2 _f2_31 = make_float2(_norm_words_reg_9_f32[7], _norm_words_reg_12_f32[7]);
            float2 _f2_32 = make_float2(_norm_words_reg_10_f32[0], _norm_words_reg_13_f32[0]);
            float2 _f2_33 = make_float2(_norm_words_reg_10_f32[1], _norm_words_reg_13_f32[1]);
            float2 _f2_34 = make_float2(_norm_words_reg_10_f32[2], _norm_words_reg_13_f32[2]);
            float2 _f2_35 = make_float2(_norm_words_reg_10_f32[3], _norm_words_reg_13_f32[3]);
            float2 _f2_36 = make_float2(_norm_words_reg_10_f32[4], _norm_words_reg_13_f32[4]);
            float2 _f2_37 = make_float2(_norm_words_reg_10_f32[5], _norm_words_reg_13_f32[5]);
            float2 _f2_38 = make_float2(_norm_words_reg_10_f32[6], _norm_words_reg_13_f32[6]);
            float2 _f2_39 = make_float2(_norm_words_reg_10_f32[7], _norm_words_reg_13_f32[7]);
            float2 _f2_40 = make_float2(_norm_words_reg_11_f32[0], _norm_words_reg_14_f32[0]);
            float2 _f2_41 = make_float2(_norm_words_reg_11_f32[1], _norm_words_reg_14_f32[1]);
            float2 _f2_42 = make_float2(_norm_words_reg_11_f32[2], _norm_words_reg_14_f32[2]);
            float2 _f2_43 = make_float2(_norm_words_reg_11_f32[3], _norm_words_reg_14_f32[3]);
            float2 _f2_44 = make_float2(_norm_words_reg_11_f32[4], _norm_words_reg_14_f32[4]);
            float2 _f2_45 = make_float2(_norm_words_reg_11_f32[5], _norm_words_reg_14_f32[5]);
            float2 _f2_46 = make_float2(_norm_words_reg_11_f32[6], _norm_words_reg_14_f32[6]);
            float2 _f2_47 = make_float2(_norm_words_reg_11_f32[7], _norm_words_reg_14_f32[7]);
            int first_page = bid * 5624 / 148;
            int pages = (bid + 1) * 5624 / 148 - first_page;
            int processed = pages;
            int compute_static = pages;
            compute_static = pages - (pages - 16) * (int)(pages > 16);
            for (int page = 0; page < 56; page++) {
                if (page == compute_static) {
                    if (bid < 64) {
                        int eh4_column = peer_rank / 2 * 1536;
                        int eh4_token = lane / 4;
                        int eh4_pair = lane % 4;
                        float eh4_inverse = 0.0f;
                        if (eh4_token < 4) {
                            eh4_inverse = htds4_inverse[eh4_token];
                        }
                        float eh4_accum[12];
                        #pragma unroll
                        for (int m = 0; m < 3; m++) {
                            #pragma unroll
                            for (int item_27 = 0; item_27 < 4; item_27++) {
                                eh4_accum[m * 4 + item_27] = 0.0f;
                            }
                        }
                        #pragma unroll 1
                        for (int eh_page = 0; eh_page < 6; eh_page++) {
                            int eh4_slot = (compute_static + eh_page) % 4;
                            mbarrier_wait(ring_full_addr + (eh4_slot) * 8, (compute_static + eh_page) / 4 % 2);
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            int eh4_k = eh4_column + eh_page * 256 + warp * 2 * 16 + eh4_pair * 2;
                            unsigned int b4[2];
                            b4[0] = 0;
                            b4[1] = 0;
                            if (eh4_token < 4) {
                                unsigned int _norm_words_reg_15[1];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 1; _lr++)
                                        _norm_words_reg_15[_lr] = _smem_ptr[(eh4_token * 3072 + eh4_k / 2) + _lr];
                                }
                                float _norm_words_reg_15_f32[2];
                                #pragma unroll
                                for (int _pair = 0; _pair < 1; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        "shl.b32 %0, %2, 16;\n\t"
                                        "and.b32 %1, %2, 0xffff0000;\n\t"
                                        "}\n"
                                        : "=f"((&_norm_words_reg_15_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_15_f32[_pair * 2])[1])
                                        : "r"(_norm_words_reg_15[_pair]));
                                }
                                float _vec_load_0[2];
                                {
                                    float2 _v2_15 = *reinterpret_cast<const float2*>(HtdsGamma + eh4_k);
                                    _vec_load_0[0] = _v2_15.x;
                                    _vec_load_0[0 + 1] = _v2_15.y;
                                }
                                float eh4_scaled[2];
                                #pragma unroll
                                for (int item_28 = 0; item_28 < 2; item_28++) {
                                    eh4_scaled[item_28] = _norm_words_reg_15_f32[item_28] * (_vec_load_0[item_28] * eh4_inverse);
                                }
                                unsigned int eh4_packed[1];
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(eh4_scaled[_lp*2 + 0], eh4_scaled[_lp*2+1 + 0]));
                                    eh4_packed[_lp] = *(uint32_t*)&_bf2;
                                }
                                b4[0] = eh4_packed[0];
                                unsigned int _norm_words_reg_16[1];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 1; _lr++)
                                        _norm_words_reg_16[_lr] = _smem_ptr[(eh4_token * 3072 + eh4_k / 2 + 4) + _lr];
                                }
                                float _norm_words_reg_16_f32[2];
                                #pragma unroll
                                for (int _pair = 0; _pair < 1; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        "shl.b32 %0, %2, 16;\n\t"
                                        "and.b32 %1, %2, 0xffff0000;\n\t"
                                        "}\n"
                                        : "=f"((&_norm_words_reg_16_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_16_f32[_pair * 2])[1])
                                        : "r"(_norm_words_reg_16[_pair]));
                                }
                                float _vec_load_1[2];
                                {
                                    float2 _v2_16 = *reinterpret_cast<const float2*>(HtdsGamma + eh4_k + 8);
                                    _vec_load_1[0] = _v2_16.x;
                                    _vec_load_1[0 + 1] = _v2_16.y;
                                }
                                float eh4_scaled_0[2];
                                #pragma unroll
                                for (int item_29 = 0; item_29 < 2; item_29++) {
                                    eh4_scaled_0[item_29] = _norm_words_reg_16_f32[item_29] * (_vec_load_1[item_29] * eh4_inverse);
                                }
                                unsigned int eh4_packed_1[1];
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(eh4_scaled_0[_lp*2 + 0], eh4_scaled_0[_lp*2+1 + 0]));
                                    eh4_packed_1[_lp] = *(uint32_t*)&_bf2;
                                }
                                b4[1] = eh4_packed_1[0];
                            }
                            unsigned int _ring_u32_reg_0[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_0[_lr] = _smem_ptr[(eh4_slot * 9216 + warp * 2 * 128 + lane * 4) + _lr];
                            }
                            unsigned int a4[4];
                            #pragma unroll
                            for (int item_30 = 0; item_30 < 4; item_30++) {
                                a4[item_30] = _ring_u32_reg_0[item_30];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(eh4_accum[0]), "+f"(eh4_accum[1]), "+f"(eh4_accum[2]), "+f"(eh4_accum[3])
                                : "r"(a4[0]), "r"(a4[1]), "r"(a4[2]), "r"(a4[3]), "r"(b4[0]), "r"(b4[1]));
                            unsigned int _ring_u32_reg_1[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_1[_lr] = _smem_ptr[(eh4_slot * 9216 + (16 + warp * 2) * 128 + lane * 4) + _lr];
                            }
                            unsigned int a4_0[4];
                            #pragma unroll
                            for (int item_31 = 0; item_31 < 4; item_31++) {
                                a4_0[item_31] = _ring_u32_reg_1[item_31];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(eh4_accum[4]), "+f"(eh4_accum[(4) + 1]), "+f"(eh4_accum[(4) + 2]), "+f"(eh4_accum[(4) + 3])
                                : "r"(a4_0[0]), "r"(a4_0[1]), "r"(a4_0[2]), "r"(a4_0[3]), "r"(b4[0]), "r"(b4[1]));
                            unsigned int _ring_u32_reg_2[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_2[_lr] = _smem_ptr[(eh4_slot * 9216 + (32 + warp * 2) * 128 + lane * 4) + _lr];
                            }
                            unsigned int a4_1[4];
                            #pragma unroll
                            for (int item_32 = 0; item_32 < 4; item_32++) {
                                a4_1[item_32] = _ring_u32_reg_2[item_32];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(eh4_accum[8]), "+f"(eh4_accum[(8) + 1]), "+f"(eh4_accum[(8) + 2]), "+f"(eh4_accum[(8) + 3])
                                : "r"(a4_1[0]), "r"(a4_1[1]), "r"(a4_1[2]), "r"(a4_1[3]), "r"(b4[0]), "r"(b4[1]));
                            int eh4_k_2 = eh4_column + eh_page * 256 + (warp * 2 + 1) * 16 + eh4_pair * 2;
                            unsigned int b4_3[2];
                            b4_3[0] = 0;
                            b4_3[1] = 0;
                            if (eh4_token < 4) {
                                unsigned int _norm_words_reg_17[1];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 1; _lr++)
                                        _norm_words_reg_17[_lr] = _smem_ptr[(eh4_token * 3072 + eh4_k_2 / 2) + _lr];
                                }
                                float _norm_words_reg_17_f32[2];
                                #pragma unroll
                                for (int _pair = 0; _pair < 1; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        "shl.b32 %0, %2, 16;\n\t"
                                        "and.b32 %1, %2, 0xffff0000;\n\t"
                                        "}\n"
                                        : "=f"((&_norm_words_reg_17_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_17_f32[_pair * 2])[1])
                                        : "r"(_norm_words_reg_17[_pair]));
                                }
                                float _vec_load_2[2];
                                {
                                    float2 _v2_17 = *reinterpret_cast<const float2*>(HtdsGamma + eh4_k_2);
                                    _vec_load_2[0] = _v2_17.x;
                                    _vec_load_2[0 + 1] = _v2_17.y;
                                }
                                float eh4_scaled_1[2];
                                #pragma unroll
                                for (int item_33 = 0; item_33 < 2; item_33++) {
                                    eh4_scaled_1[item_33] = _norm_words_reg_17_f32[item_33] * (_vec_load_2[item_33] * eh4_inverse);
                                }
                                unsigned int eh4_packed_2[1];
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(eh4_scaled_1[_lp*2 + 0], eh4_scaled_1[_lp*2+1 + 0]));
                                    eh4_packed_2[_lp] = *(uint32_t*)&_bf2;
                                }
                                b4_3[0] = eh4_packed_2[0];
                                unsigned int _norm_words_reg_18[1];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(norm_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 1; _lr++)
                                        _norm_words_reg_18[_lr] = _smem_ptr[(eh4_token * 3072 + eh4_k_2 / 2 + 4) + _lr];
                                }
                                float _norm_words_reg_18_f32[2];
                                #pragma unroll
                                for (int _pair = 0; _pair < 1; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        "shl.b32 %0, %2, 16;\n\t"
                                        "and.b32 %1, %2, 0xffff0000;\n\t"
                                        "}\n"
                                        : "=f"((&_norm_words_reg_18_f32[_pair * 2])[0]), "=f"((&_norm_words_reg_18_f32[_pair * 2])[1])
                                        : "r"(_norm_words_reg_18[_pair]));
                                }
                                float _vec_load_3[2];
                                {
                                    float2 _v2_18 = *reinterpret_cast<const float2*>(HtdsGamma + eh4_k_2 + 8);
                                    _vec_load_3[0] = _v2_18.x;
                                    _vec_load_3[0 + 1] = _v2_18.y;
                                }
                                float eh4_scaled_0_1[2];
                                #pragma unroll
                                for (int item_34 = 0; item_34 < 2; item_34++) {
                                    eh4_scaled_0_1[item_34] = _norm_words_reg_18_f32[item_34] * (_vec_load_3[item_34] * eh4_inverse);
                                }
                                unsigned int eh4_packed_1_1[1];
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(eh4_scaled_0_1[_lp*2 + 0], eh4_scaled_0_1[_lp*2+1 + 0]));
                                    eh4_packed_1_1[_lp] = *(uint32_t*)&_bf2;
                                }
                                b4_3[1] = eh4_packed_1_1[0];
                            }
                            unsigned int _ring_u32_reg_3[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_3[_lr] = _smem_ptr[(eh4_slot * 9216 + (warp * 2 + 1) * 128 + lane * 4) + _lr];
                            }
                            unsigned int a4_4[4];
                            #pragma unroll
                            for (int item_35 = 0; item_35 < 4; item_35++) {
                                a4_4[item_35] = _ring_u32_reg_3[item_35];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(eh4_accum[0]), "+f"(eh4_accum[1]), "+f"(eh4_accum[2]), "+f"(eh4_accum[3])
                                : "r"(a4_4[0]), "r"(a4_4[1]), "r"(a4_4[2]), "r"(a4_4[3]), "r"(b4_3[0]), "r"(b4_3[1]));
                            unsigned int _ring_u32_reg_4[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_4[_lr] = _smem_ptr[(eh4_slot * 9216 + (16 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                            }
                            unsigned int a4_5[4];
                            #pragma unroll
                            for (int item_36 = 0; item_36 < 4; item_36++) {
                                a4_5[item_36] = _ring_u32_reg_4[item_36];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(eh4_accum[4]), "+f"(eh4_accum[(4) + 1]), "+f"(eh4_accum[(4) + 2]), "+f"(eh4_accum[(4) + 3])
                                : "r"(a4_5[0]), "r"(a4_5[1]), "r"(a4_5[2]), "r"(a4_5[3]), "r"(b4_3[0]), "r"(b4_3[1]));
                            unsigned int _ring_u32_reg_5[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_5[_lr] = _smem_ptr[(eh4_slot * 9216 + (32 + warp * 2 + 1) * 128 + lane * 4) + _lr];
                            }
                            unsigned int a4_6[4];
                            #pragma unroll
                            for (int item_37 = 0; item_37 < 4; item_37++) {
                                a4_6[item_37] = _ring_u32_reg_5[item_37];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(eh4_accum[8]), "+f"(eh4_accum[(8) + 1]), "+f"(eh4_accum[(8) + 2]), "+f"(eh4_accum[(8) + 3])
                                : "r"(a4_6[0]), "r"(a4_6[1]), "r"(a4_6[2]), "r"(a4_6[3]), "r"(b4_3[0]), "r"(b4_3[1]));
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(ring_empty_addr + (eh4_slot) * 8);
                        }
                        if (eh4_pair < 2) {
                            #pragma unroll
                            for (int m_1 = 0; m_1 < 3; m_1++) {
                                #pragma unroll
                                for (int column = 0; column < 2; column++) {
                                    int eh4_base = (warp * 4 + eh4_pair * 2 + column) * 48 + m_1 * 16 + eh4_token;
                                    htds4_scratch[eh4_base] = eh4_accum[m_1 * 4 + column];
                                    htds4_scratch[eh4_base + 8] = eh4_accum[m_1 * 4 + (2 + column)];
                                }
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 192) {
                            int eh4_row_token = tid / 48;
                            int eh4_row = tid % 48;
                            float eh4_total = htds4_scratch[eh4_row_token * 48 + eh4_row];
                            #pragma unroll
                            for (int warp_6 = 1; warp_6 < 8; warp_6++) {
                                eh4_total = eh4_total + htds4_scratch[(warp_6 * 4 + eh4_row_token) * 48 + eh4_row];
                            }
                            htds4_local[tid] = eh4_total;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        unsigned int eh4_generation = ticket_slot[0] / 148 + 1;
                        unsigned int eh4_tag = (128 | eh4_generation & 127) << 24;
                        int eh4_parity = (int)(eh4_generation % 2);
                        int eh4_send_token = tid / 64;
                        int eh4_send_rank = tid / 8 % 8;
                        int eh4_send_chunk = tid % 8;
                        unsigned int _htds4_local_words_reg_0[3];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(htds4_local_words);
                            #pragma unroll
                            for (int _lr = 0; _lr < 3; _lr++)
                                _htds4_local_words_reg_0[_lr] = _smem_ptr[(eh4_send_token * 24 + eh4_send_chunk * 3) + _lr];
                        }
                        unsigned int eh4_words[4];
                        eh4_words[0] = _htds4_local_words_reg_0[0] & 16777215 | eh4_tag;
                        eh4_words[1] = _htds4_local_words_reg_0[0] >> 24 | (_htds4_local_words_reg_0[1] & 65535) << 8 | eh4_tag;
                        eh4_words[2] = _htds4_local_words_reg_0[1] >> 16 | (_htds4_local_words_reg_0[2] & 255) << 16 | eh4_tag;
                        eh4_words[3] = _htds4_local_words_reg_0[2] >> 8 | eh4_tag;
                        int eh4_word = ((((eh4_parity * 8 + peer_rank) * 4 + eh4_send_token) * 64 + bid) * 8 + eh4_send_chunk) * 4;
                        unsigned long long base = peer_base0;
                        if (eh4_send_rank == 1) {
                            base = peer_base1;
                        }
                        if (eh4_send_rank == 2) {
                            base = peer_base2;
                        }
                        if (eh4_send_rank == 3) {
                            base = peer_base3;
                        }
                        if (eh4_send_rank == 4) {
                            base = peer_base4;
                        }
                        if (eh4_send_rank == 5) {
                            base = peer_base5;
                        }
                        if (eh4_send_rank == 6) {
                            base = peer_base6;
                        }
                        if (eh4_send_rank == 7) {
                            base = peer_base7;
                        }
                        asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base + (unsigned long long)(4096 + eh4_word * 4))), "r"((eh4_words)[0]), "r"((eh4_words)[1]), "r"((eh4_words)[2]), "r"((eh4_words)[3]) : "memory");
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
                float acc[4];
                acc[0] = 0.0f;
                acc[1] = 0.0f;
                acc[2] = 0.0f;
                acc[3] = 0.0f;
                int word = slot * 9216 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_6[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_6[_lr] = _smem_ptr[(word) + _lr];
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
                float2 _f2_48 = make_float2(acc[0], acc[1]);
                float2 both = _f2_48;
                float2 _f2_49 = make_float2(_ring_u32_reg_6_f32[0], _ring_u32_reg_6_f32[0]);
                both = fma_f32x2_rn_ftz(_f2_0, _f2_49, both);
                float2 _f2_50 = make_float2(_ring_u32_reg_6_f32[1], _ring_u32_reg_6_f32[1]);
                both = fma_f32x2_rn_ftz(_f2_1, _f2_50, both);
                float2 _f2_51 = make_float2(_ring_u32_reg_6_f32[2], _ring_u32_reg_6_f32[2]);
                both = fma_f32x2_rn_ftz(_f2_2, _f2_51, both);
                float2 _f2_52 = make_float2(_ring_u32_reg_6_f32[3], _ring_u32_reg_6_f32[3]);
                both = fma_f32x2_rn_ftz(_f2_3, _f2_52, both);
                float2 _f2_53 = make_float2(_ring_u32_reg_6_f32[4], _ring_u32_reg_6_f32[4]);
                both = fma_f32x2_rn_ftz(_f2_4, _f2_53, both);
                float2 _f2_54 = make_float2(_ring_u32_reg_6_f32[5], _ring_u32_reg_6_f32[5]);
                both = fma_f32x2_rn_ftz(_f2_5, _f2_54, both);
                float2 _f2_55 = make_float2(_ring_u32_reg_6_f32[6], _ring_u32_reg_6_f32[6]);
                both = fma_f32x2_rn_ftz(_f2_6, _f2_55, both);
                float2 _f2_56 = make_float2(_ring_u32_reg_6_f32[7], _ring_u32_reg_6_f32[7]);
                both = fma_f32x2_rn_ftz(_f2_7, _f2_56, both);
                acc[0] = both.x;
                acc[1] = both.y;
                float2 _f2_57 = make_float2(acc[2], acc[3]);
                float2 both_0 = _f2_57;
                float2 _f2_58 = make_float2(_ring_u32_reg_6_f32[0], _ring_u32_reg_6_f32[0]);
                both_0 = fma_f32x2_rn_ftz(_f2_24, _f2_58, both_0);
                float2 _f2_59 = make_float2(_ring_u32_reg_6_f32[1], _ring_u32_reg_6_f32[1]);
                both_0 = fma_f32x2_rn_ftz(_f2_25, _f2_59, both_0);
                float2 _f2_60 = make_float2(_ring_u32_reg_6_f32[2], _ring_u32_reg_6_f32[2]);
                both_0 = fma_f32x2_rn_ftz(_f2_26, _f2_60, both_0);
                float2 _f2_61 = make_float2(_ring_u32_reg_6_f32[3], _ring_u32_reg_6_f32[3]);
                both_0 = fma_f32x2_rn_ftz(_f2_27, _f2_61, both_0);
                float2 _f2_62 = make_float2(_ring_u32_reg_6_f32[4], _ring_u32_reg_6_f32[4]);
                both_0 = fma_f32x2_rn_ftz(_f2_28, _f2_62, both_0);
                float2 _f2_63 = make_float2(_ring_u32_reg_6_f32[5], _ring_u32_reg_6_f32[5]);
                both_0 = fma_f32x2_rn_ftz(_f2_29, _f2_63, both_0);
                float2 _f2_64 = make_float2(_ring_u32_reg_6_f32[6], _ring_u32_reg_6_f32[6]);
                both_0 = fma_f32x2_rn_ftz(_f2_30, _f2_64, both_0);
                float2 _f2_65 = make_float2(_ring_u32_reg_6_f32[7], _ring_u32_reg_6_f32[7]);
                both_0 = fma_f32x2_rn_ftz(_f2_31, _f2_65, both_0);
                acc[2] = both_0.x;
                acc[3] = both_0.y;
                int word_1 = slot * 9216 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_7[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_7[_lr] = _smem_ptr[(word_1) + _lr];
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
                float2 _f2_66 = make_float2(acc[0], acc[1]);
                float2 both_2 = _f2_66;
                float2 _f2_67 = make_float2(_ring_u32_reg_7_f32[0], _ring_u32_reg_7_f32[0]);
                both_2 = fma_f32x2_rn_ftz(_f2_8, _f2_67, both_2);
                float2 _f2_68 = make_float2(_ring_u32_reg_7_f32[1], _ring_u32_reg_7_f32[1]);
                both_2 = fma_f32x2_rn_ftz(_f2_9, _f2_68, both_2);
                float2 _f2_69 = make_float2(_ring_u32_reg_7_f32[2], _ring_u32_reg_7_f32[2]);
                both_2 = fma_f32x2_rn_ftz(_f2_10, _f2_69, both_2);
                float2 _f2_70 = make_float2(_ring_u32_reg_7_f32[3], _ring_u32_reg_7_f32[3]);
                both_2 = fma_f32x2_rn_ftz(_f2_11, _f2_70, both_2);
                float2 _f2_71 = make_float2(_ring_u32_reg_7_f32[4], _ring_u32_reg_7_f32[4]);
                both_2 = fma_f32x2_rn_ftz(_f2_12, _f2_71, both_2);
                float2 _f2_72 = make_float2(_ring_u32_reg_7_f32[5], _ring_u32_reg_7_f32[5]);
                both_2 = fma_f32x2_rn_ftz(_f2_13, _f2_72, both_2);
                float2 _f2_73 = make_float2(_ring_u32_reg_7_f32[6], _ring_u32_reg_7_f32[6]);
                both_2 = fma_f32x2_rn_ftz(_f2_14, _f2_73, both_2);
                float2 _f2_74 = make_float2(_ring_u32_reg_7_f32[7], _ring_u32_reg_7_f32[7]);
                both_2 = fma_f32x2_rn_ftz(_f2_15, _f2_74, both_2);
                acc[0] = both_2.x;
                acc[1] = both_2.y;
                float2 _f2_75 = make_float2(acc[2], acc[3]);
                float2 both_3 = _f2_75;
                float2 _f2_76 = make_float2(_ring_u32_reg_7_f32[0], _ring_u32_reg_7_f32[0]);
                both_3 = fma_f32x2_rn_ftz(_f2_32, _f2_76, both_3);
                float2 _f2_77 = make_float2(_ring_u32_reg_7_f32[1], _ring_u32_reg_7_f32[1]);
                both_3 = fma_f32x2_rn_ftz(_f2_33, _f2_77, both_3);
                float2 _f2_78 = make_float2(_ring_u32_reg_7_f32[2], _ring_u32_reg_7_f32[2]);
                both_3 = fma_f32x2_rn_ftz(_f2_34, _f2_78, both_3);
                float2 _f2_79 = make_float2(_ring_u32_reg_7_f32[3], _ring_u32_reg_7_f32[3]);
                both_3 = fma_f32x2_rn_ftz(_f2_35, _f2_79, both_3);
                float2 _f2_80 = make_float2(_ring_u32_reg_7_f32[4], _ring_u32_reg_7_f32[4]);
                both_3 = fma_f32x2_rn_ftz(_f2_36, _f2_80, both_3);
                float2 _f2_81 = make_float2(_ring_u32_reg_7_f32[5], _ring_u32_reg_7_f32[5]);
                both_3 = fma_f32x2_rn_ftz(_f2_37, _f2_81, both_3);
                float2 _f2_82 = make_float2(_ring_u32_reg_7_f32[6], _ring_u32_reg_7_f32[6]);
                both_3 = fma_f32x2_rn_ftz(_f2_38, _f2_82, both_3);
                float2 _f2_83 = make_float2(_ring_u32_reg_7_f32[7], _ring_u32_reg_7_f32[7]);
                both_3 = fma_f32x2_rn_ftz(_f2_39, _f2_83, both_3);
                acc[2] = both_3.x;
                acc[3] = both_3.y;
                int word_4 = slot * 9216 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_8[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_8[_lr] = _smem_ptr[(word_4) + _lr];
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
                float2 _f2_84 = make_float2(acc[0], acc[1]);
                float2 both_5 = _f2_84;
                float2 _f2_85 = make_float2(_ring_u32_reg_8_f32[0], _ring_u32_reg_8_f32[0]);
                both_5 = fma_f32x2_rn_ftz(_f2_16, _f2_85, both_5);
                float2 _f2_86 = make_float2(_ring_u32_reg_8_f32[1], _ring_u32_reg_8_f32[1]);
                both_5 = fma_f32x2_rn_ftz(_f2_17, _f2_86, both_5);
                float2 _f2_87 = make_float2(_ring_u32_reg_8_f32[2], _ring_u32_reg_8_f32[2]);
                both_5 = fma_f32x2_rn_ftz(_f2_18, _f2_87, both_5);
                float2 _f2_88 = make_float2(_ring_u32_reg_8_f32[3], _ring_u32_reg_8_f32[3]);
                both_5 = fma_f32x2_rn_ftz(_f2_19, _f2_88, both_5);
                float2 _f2_89 = make_float2(_ring_u32_reg_8_f32[4], _ring_u32_reg_8_f32[4]);
                both_5 = fma_f32x2_rn_ftz(_f2_20, _f2_89, both_5);
                float2 _f2_90 = make_float2(_ring_u32_reg_8_f32[5], _ring_u32_reg_8_f32[5]);
                both_5 = fma_f32x2_rn_ftz(_f2_21, _f2_90, both_5);
                float2 _f2_91 = make_float2(_ring_u32_reg_8_f32[6], _ring_u32_reg_8_f32[6]);
                both_5 = fma_f32x2_rn_ftz(_f2_22, _f2_91, both_5);
                float2 _f2_92 = make_float2(_ring_u32_reg_8_f32[7], _ring_u32_reg_8_f32[7]);
                both_5 = fma_f32x2_rn_ftz(_f2_23, _f2_92, both_5);
                acc[0] = both_5.x;
                acc[1] = both_5.y;
                float2 _f2_93 = make_float2(acc[2], acc[3]);
                float2 both_6 = _f2_93;
                float2 _f2_94 = make_float2(_ring_u32_reg_8_f32[0], _ring_u32_reg_8_f32[0]);
                both_6 = fma_f32x2_rn_ftz(_f2_40, _f2_94, both_6);
                float2 _f2_95 = make_float2(_ring_u32_reg_8_f32[1], _ring_u32_reg_8_f32[1]);
                both_6 = fma_f32x2_rn_ftz(_f2_41, _f2_95, both_6);
                float2 _f2_96 = make_float2(_ring_u32_reg_8_f32[2], _ring_u32_reg_8_f32[2]);
                both_6 = fma_f32x2_rn_ftz(_f2_42, _f2_96, both_6);
                float2 _f2_97 = make_float2(_ring_u32_reg_8_f32[3], _ring_u32_reg_8_f32[3]);
                both_6 = fma_f32x2_rn_ftz(_f2_43, _f2_97, both_6);
                float2 _f2_98 = make_float2(_ring_u32_reg_8_f32[4], _ring_u32_reg_8_f32[4]);
                both_6 = fma_f32x2_rn_ftz(_f2_44, _f2_98, both_6);
                float2 _f2_99 = make_float2(_ring_u32_reg_8_f32[5], _ring_u32_reg_8_f32[5]);
                both_6 = fma_f32x2_rn_ftz(_f2_45, _f2_99, both_6);
                float2 _f2_100 = make_float2(_ring_u32_reg_8_f32[6], _ring_u32_reg_8_f32[6]);
                both_6 = fma_f32x2_rn_ftz(_f2_46, _f2_100, both_6);
                float2 _f2_101 = make_float2(_ring_u32_reg_8_f32[7], _ring_u32_reg_8_f32[7]);
                both_6 = fma_f32x2_rn_ftz(_f2_47, _f2_101, both_6);
                acc[2] = both_6.x;
                acc[3] = both_6.y;
                float acc_7[4];
                acc_7[0] = 0.0f;
                acc_7[1] = 0.0f;
                acc_7[2] = 0.0f;
                acc_7[3] = 0.0f;
                int word_8 = slot * 9216 + 3072 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_9[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_9[_lr] = _smem_ptr[(word_8) + _lr];
                }
                float _ring_u32_reg_9_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_9_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_9_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_9[_pair]));
                }
                float2 _f2_102 = make_float2(acc_7[0], acc_7[1]);
                float2 both_9 = _f2_102;
                float2 _f2_103 = make_float2(_ring_u32_reg_9_f32[0], _ring_u32_reg_9_f32[0]);
                both_9 = fma_f32x2_rn_ftz(_f2_0, _f2_103, both_9);
                float2 _f2_104 = make_float2(_ring_u32_reg_9_f32[1], _ring_u32_reg_9_f32[1]);
                both_9 = fma_f32x2_rn_ftz(_f2_1, _f2_104, both_9);
                float2 _f2_105 = make_float2(_ring_u32_reg_9_f32[2], _ring_u32_reg_9_f32[2]);
                both_9 = fma_f32x2_rn_ftz(_f2_2, _f2_105, both_9);
                float2 _f2_106 = make_float2(_ring_u32_reg_9_f32[3], _ring_u32_reg_9_f32[3]);
                both_9 = fma_f32x2_rn_ftz(_f2_3, _f2_106, both_9);
                float2 _f2_107 = make_float2(_ring_u32_reg_9_f32[4], _ring_u32_reg_9_f32[4]);
                both_9 = fma_f32x2_rn_ftz(_f2_4, _f2_107, both_9);
                float2 _f2_108 = make_float2(_ring_u32_reg_9_f32[5], _ring_u32_reg_9_f32[5]);
                both_9 = fma_f32x2_rn_ftz(_f2_5, _f2_108, both_9);
                float2 _f2_109 = make_float2(_ring_u32_reg_9_f32[6], _ring_u32_reg_9_f32[6]);
                both_9 = fma_f32x2_rn_ftz(_f2_6, _f2_109, both_9);
                float2 _f2_110 = make_float2(_ring_u32_reg_9_f32[7], _ring_u32_reg_9_f32[7]);
                both_9 = fma_f32x2_rn_ftz(_f2_7, _f2_110, both_9);
                acc_7[0] = both_9.x;
                acc_7[1] = both_9.y;
                float2 _f2_111 = make_float2(acc_7[2], acc_7[3]);
                float2 both_10 = _f2_111;
                float2 _f2_112 = make_float2(_ring_u32_reg_9_f32[0], _ring_u32_reg_9_f32[0]);
                both_10 = fma_f32x2_rn_ftz(_f2_24, _f2_112, both_10);
                float2 _f2_113 = make_float2(_ring_u32_reg_9_f32[1], _ring_u32_reg_9_f32[1]);
                both_10 = fma_f32x2_rn_ftz(_f2_25, _f2_113, both_10);
                float2 _f2_114 = make_float2(_ring_u32_reg_9_f32[2], _ring_u32_reg_9_f32[2]);
                both_10 = fma_f32x2_rn_ftz(_f2_26, _f2_114, both_10);
                float2 _f2_115 = make_float2(_ring_u32_reg_9_f32[3], _ring_u32_reg_9_f32[3]);
                both_10 = fma_f32x2_rn_ftz(_f2_27, _f2_115, both_10);
                float2 _f2_116 = make_float2(_ring_u32_reg_9_f32[4], _ring_u32_reg_9_f32[4]);
                both_10 = fma_f32x2_rn_ftz(_f2_28, _f2_116, both_10);
                float2 _f2_117 = make_float2(_ring_u32_reg_9_f32[5], _ring_u32_reg_9_f32[5]);
                both_10 = fma_f32x2_rn_ftz(_f2_29, _f2_117, both_10);
                float2 _f2_118 = make_float2(_ring_u32_reg_9_f32[6], _ring_u32_reg_9_f32[6]);
                both_10 = fma_f32x2_rn_ftz(_f2_30, _f2_118, both_10);
                float2 _f2_119 = make_float2(_ring_u32_reg_9_f32[7], _ring_u32_reg_9_f32[7]);
                both_10 = fma_f32x2_rn_ftz(_f2_31, _f2_119, both_10);
                acc_7[2] = both_10.x;
                acc_7[3] = both_10.y;
                int word_11 = slot * 9216 + 3072 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_10[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_10[_lr] = _smem_ptr[(word_11) + _lr];
                }
                float _ring_u32_reg_10_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_10_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_10_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_10[_pair]));
                }
                float2 _f2_120 = make_float2(acc_7[0], acc_7[1]);
                float2 both_12 = _f2_120;
                float2 _f2_121 = make_float2(_ring_u32_reg_10_f32[0], _ring_u32_reg_10_f32[0]);
                both_12 = fma_f32x2_rn_ftz(_f2_8, _f2_121, both_12);
                float2 _f2_122 = make_float2(_ring_u32_reg_10_f32[1], _ring_u32_reg_10_f32[1]);
                both_12 = fma_f32x2_rn_ftz(_f2_9, _f2_122, both_12);
                float2 _f2_123 = make_float2(_ring_u32_reg_10_f32[2], _ring_u32_reg_10_f32[2]);
                both_12 = fma_f32x2_rn_ftz(_f2_10, _f2_123, both_12);
                float2 _f2_124 = make_float2(_ring_u32_reg_10_f32[3], _ring_u32_reg_10_f32[3]);
                both_12 = fma_f32x2_rn_ftz(_f2_11, _f2_124, both_12);
                float2 _f2_125 = make_float2(_ring_u32_reg_10_f32[4], _ring_u32_reg_10_f32[4]);
                both_12 = fma_f32x2_rn_ftz(_f2_12, _f2_125, both_12);
                float2 _f2_126 = make_float2(_ring_u32_reg_10_f32[5], _ring_u32_reg_10_f32[5]);
                both_12 = fma_f32x2_rn_ftz(_f2_13, _f2_126, both_12);
                float2 _f2_127 = make_float2(_ring_u32_reg_10_f32[6], _ring_u32_reg_10_f32[6]);
                both_12 = fma_f32x2_rn_ftz(_f2_14, _f2_127, both_12);
                float2 _f2_128 = make_float2(_ring_u32_reg_10_f32[7], _ring_u32_reg_10_f32[7]);
                both_12 = fma_f32x2_rn_ftz(_f2_15, _f2_128, both_12);
                acc_7[0] = both_12.x;
                acc_7[1] = both_12.y;
                float2 _f2_129 = make_float2(acc_7[2], acc_7[3]);
                float2 both_13 = _f2_129;
                float2 _f2_130 = make_float2(_ring_u32_reg_10_f32[0], _ring_u32_reg_10_f32[0]);
                both_13 = fma_f32x2_rn_ftz(_f2_32, _f2_130, both_13);
                float2 _f2_131 = make_float2(_ring_u32_reg_10_f32[1], _ring_u32_reg_10_f32[1]);
                both_13 = fma_f32x2_rn_ftz(_f2_33, _f2_131, both_13);
                float2 _f2_132 = make_float2(_ring_u32_reg_10_f32[2], _ring_u32_reg_10_f32[2]);
                both_13 = fma_f32x2_rn_ftz(_f2_34, _f2_132, both_13);
                float2 _f2_133 = make_float2(_ring_u32_reg_10_f32[3], _ring_u32_reg_10_f32[3]);
                both_13 = fma_f32x2_rn_ftz(_f2_35, _f2_133, both_13);
                float2 _f2_134 = make_float2(_ring_u32_reg_10_f32[4], _ring_u32_reg_10_f32[4]);
                both_13 = fma_f32x2_rn_ftz(_f2_36, _f2_134, both_13);
                float2 _f2_135 = make_float2(_ring_u32_reg_10_f32[5], _ring_u32_reg_10_f32[5]);
                both_13 = fma_f32x2_rn_ftz(_f2_37, _f2_135, both_13);
                float2 _f2_136 = make_float2(_ring_u32_reg_10_f32[6], _ring_u32_reg_10_f32[6]);
                both_13 = fma_f32x2_rn_ftz(_f2_38, _f2_136, both_13);
                float2 _f2_137 = make_float2(_ring_u32_reg_10_f32[7], _ring_u32_reg_10_f32[7]);
                both_13 = fma_f32x2_rn_ftz(_f2_39, _f2_137, both_13);
                acc_7[2] = both_13.x;
                acc_7[3] = both_13.y;
                int word_14 = slot * 9216 + 3072 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_11[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_11[_lr] = _smem_ptr[(word_14) + _lr];
                }
                float _ring_u32_reg_11_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_11_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_11_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_11[_pair]));
                }
                float2 _f2_138 = make_float2(acc_7[0], acc_7[1]);
                float2 both_15 = _f2_138;
                float2 _f2_139 = make_float2(_ring_u32_reg_11_f32[0], _ring_u32_reg_11_f32[0]);
                both_15 = fma_f32x2_rn_ftz(_f2_16, _f2_139, both_15);
                float2 _f2_140 = make_float2(_ring_u32_reg_11_f32[1], _ring_u32_reg_11_f32[1]);
                both_15 = fma_f32x2_rn_ftz(_f2_17, _f2_140, both_15);
                float2 _f2_141 = make_float2(_ring_u32_reg_11_f32[2], _ring_u32_reg_11_f32[2]);
                both_15 = fma_f32x2_rn_ftz(_f2_18, _f2_141, both_15);
                float2 _f2_142 = make_float2(_ring_u32_reg_11_f32[3], _ring_u32_reg_11_f32[3]);
                both_15 = fma_f32x2_rn_ftz(_f2_19, _f2_142, both_15);
                float2 _f2_143 = make_float2(_ring_u32_reg_11_f32[4], _ring_u32_reg_11_f32[4]);
                both_15 = fma_f32x2_rn_ftz(_f2_20, _f2_143, both_15);
                float2 _f2_144 = make_float2(_ring_u32_reg_11_f32[5], _ring_u32_reg_11_f32[5]);
                both_15 = fma_f32x2_rn_ftz(_f2_21, _f2_144, both_15);
                float2 _f2_145 = make_float2(_ring_u32_reg_11_f32[6], _ring_u32_reg_11_f32[6]);
                both_15 = fma_f32x2_rn_ftz(_f2_22, _f2_145, both_15);
                float2 _f2_146 = make_float2(_ring_u32_reg_11_f32[7], _ring_u32_reg_11_f32[7]);
                both_15 = fma_f32x2_rn_ftz(_f2_23, _f2_146, both_15);
                acc_7[0] = both_15.x;
                acc_7[1] = both_15.y;
                float2 _f2_147 = make_float2(acc_7[2], acc_7[3]);
                float2 both_16 = _f2_147;
                float2 _f2_148 = make_float2(_ring_u32_reg_11_f32[0], _ring_u32_reg_11_f32[0]);
                both_16 = fma_f32x2_rn_ftz(_f2_40, _f2_148, both_16);
                float2 _f2_149 = make_float2(_ring_u32_reg_11_f32[1], _ring_u32_reg_11_f32[1]);
                both_16 = fma_f32x2_rn_ftz(_f2_41, _f2_149, both_16);
                float2 _f2_150 = make_float2(_ring_u32_reg_11_f32[2], _ring_u32_reg_11_f32[2]);
                both_16 = fma_f32x2_rn_ftz(_f2_42, _f2_150, both_16);
                float2 _f2_151 = make_float2(_ring_u32_reg_11_f32[3], _ring_u32_reg_11_f32[3]);
                both_16 = fma_f32x2_rn_ftz(_f2_43, _f2_151, both_16);
                float2 _f2_152 = make_float2(_ring_u32_reg_11_f32[4], _ring_u32_reg_11_f32[4]);
                both_16 = fma_f32x2_rn_ftz(_f2_44, _f2_152, both_16);
                float2 _f2_153 = make_float2(_ring_u32_reg_11_f32[5], _ring_u32_reg_11_f32[5]);
                both_16 = fma_f32x2_rn_ftz(_f2_45, _f2_153, both_16);
                float2 _f2_154 = make_float2(_ring_u32_reg_11_f32[6], _ring_u32_reg_11_f32[6]);
                both_16 = fma_f32x2_rn_ftz(_f2_46, _f2_154, both_16);
                float2 _f2_155 = make_float2(_ring_u32_reg_11_f32[7], _ring_u32_reg_11_f32[7]);
                both_16 = fma_f32x2_rn_ftz(_f2_47, _f2_155, both_16);
                acc_7[2] = both_16.x;
                acc_7[3] = both_16.y;
                float acc_17[4];
                acc_17[0] = 0.0f;
                acc_17[1] = 0.0f;
                acc_17[2] = 0.0f;
                acc_17[3] = 0.0f;
                int word_18 = slot * 9216 + 6144 + (warp * 768 + lane * 8) / 2;
                unsigned int _ring_u32_reg_12[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_12[_lr] = _smem_ptr[(word_18) + _lr];
                }
                float _ring_u32_reg_12_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_12_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_12_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_12[_pair]));
                }
                float2 _f2_156 = make_float2(acc_17[0], acc_17[1]);
                float2 both_19 = _f2_156;
                float2 _f2_157 = make_float2(_ring_u32_reg_12_f32[0], _ring_u32_reg_12_f32[0]);
                both_19 = fma_f32x2_rn_ftz(_f2_0, _f2_157, both_19);
                float2 _f2_158 = make_float2(_ring_u32_reg_12_f32[1], _ring_u32_reg_12_f32[1]);
                both_19 = fma_f32x2_rn_ftz(_f2_1, _f2_158, both_19);
                float2 _f2_159 = make_float2(_ring_u32_reg_12_f32[2], _ring_u32_reg_12_f32[2]);
                both_19 = fma_f32x2_rn_ftz(_f2_2, _f2_159, both_19);
                float2 _f2_160 = make_float2(_ring_u32_reg_12_f32[3], _ring_u32_reg_12_f32[3]);
                both_19 = fma_f32x2_rn_ftz(_f2_3, _f2_160, both_19);
                float2 _f2_161 = make_float2(_ring_u32_reg_12_f32[4], _ring_u32_reg_12_f32[4]);
                both_19 = fma_f32x2_rn_ftz(_f2_4, _f2_161, both_19);
                float2 _f2_162 = make_float2(_ring_u32_reg_12_f32[5], _ring_u32_reg_12_f32[5]);
                both_19 = fma_f32x2_rn_ftz(_f2_5, _f2_162, both_19);
                float2 _f2_163 = make_float2(_ring_u32_reg_12_f32[6], _ring_u32_reg_12_f32[6]);
                both_19 = fma_f32x2_rn_ftz(_f2_6, _f2_163, both_19);
                float2 _f2_164 = make_float2(_ring_u32_reg_12_f32[7], _ring_u32_reg_12_f32[7]);
                both_19 = fma_f32x2_rn_ftz(_f2_7, _f2_164, both_19);
                acc_17[0] = both_19.x;
                acc_17[1] = both_19.y;
                float2 _f2_165 = make_float2(acc_17[2], acc_17[3]);
                float2 both_20 = _f2_165;
                float2 _f2_166 = make_float2(_ring_u32_reg_12_f32[0], _ring_u32_reg_12_f32[0]);
                both_20 = fma_f32x2_rn_ftz(_f2_24, _f2_166, both_20);
                float2 _f2_167 = make_float2(_ring_u32_reg_12_f32[1], _ring_u32_reg_12_f32[1]);
                both_20 = fma_f32x2_rn_ftz(_f2_25, _f2_167, both_20);
                float2 _f2_168 = make_float2(_ring_u32_reg_12_f32[2], _ring_u32_reg_12_f32[2]);
                both_20 = fma_f32x2_rn_ftz(_f2_26, _f2_168, both_20);
                float2 _f2_169 = make_float2(_ring_u32_reg_12_f32[3], _ring_u32_reg_12_f32[3]);
                both_20 = fma_f32x2_rn_ftz(_f2_27, _f2_169, both_20);
                float2 _f2_170 = make_float2(_ring_u32_reg_12_f32[4], _ring_u32_reg_12_f32[4]);
                both_20 = fma_f32x2_rn_ftz(_f2_28, _f2_170, both_20);
                float2 _f2_171 = make_float2(_ring_u32_reg_12_f32[5], _ring_u32_reg_12_f32[5]);
                both_20 = fma_f32x2_rn_ftz(_f2_29, _f2_171, both_20);
                float2 _f2_172 = make_float2(_ring_u32_reg_12_f32[6], _ring_u32_reg_12_f32[6]);
                both_20 = fma_f32x2_rn_ftz(_f2_30, _f2_172, both_20);
                float2 _f2_173 = make_float2(_ring_u32_reg_12_f32[7], _ring_u32_reg_12_f32[7]);
                both_20 = fma_f32x2_rn_ftz(_f2_31, _f2_173, both_20);
                acc_17[2] = both_20.x;
                acc_17[3] = both_20.y;
                int word_21 = slot * 9216 + 6144 + (warp * 768 + 256 + lane * 8) / 2;
                unsigned int _ring_u32_reg_13[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_13[_lr] = _smem_ptr[(word_21) + _lr];
                }
                float _ring_u32_reg_13_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_13_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_13_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_13[_pair]));
                }
                float2 _f2_174 = make_float2(acc_17[0], acc_17[1]);
                float2 both_22 = _f2_174;
                float2 _f2_175 = make_float2(_ring_u32_reg_13_f32[0], _ring_u32_reg_13_f32[0]);
                both_22 = fma_f32x2_rn_ftz(_f2_8, _f2_175, both_22);
                float2 _f2_176 = make_float2(_ring_u32_reg_13_f32[1], _ring_u32_reg_13_f32[1]);
                both_22 = fma_f32x2_rn_ftz(_f2_9, _f2_176, both_22);
                float2 _f2_177 = make_float2(_ring_u32_reg_13_f32[2], _ring_u32_reg_13_f32[2]);
                both_22 = fma_f32x2_rn_ftz(_f2_10, _f2_177, both_22);
                float2 _f2_178 = make_float2(_ring_u32_reg_13_f32[3], _ring_u32_reg_13_f32[3]);
                both_22 = fma_f32x2_rn_ftz(_f2_11, _f2_178, both_22);
                float2 _f2_179 = make_float2(_ring_u32_reg_13_f32[4], _ring_u32_reg_13_f32[4]);
                both_22 = fma_f32x2_rn_ftz(_f2_12, _f2_179, both_22);
                float2 _f2_180 = make_float2(_ring_u32_reg_13_f32[5], _ring_u32_reg_13_f32[5]);
                both_22 = fma_f32x2_rn_ftz(_f2_13, _f2_180, both_22);
                float2 _f2_181 = make_float2(_ring_u32_reg_13_f32[6], _ring_u32_reg_13_f32[6]);
                both_22 = fma_f32x2_rn_ftz(_f2_14, _f2_181, both_22);
                float2 _f2_182 = make_float2(_ring_u32_reg_13_f32[7], _ring_u32_reg_13_f32[7]);
                both_22 = fma_f32x2_rn_ftz(_f2_15, _f2_182, both_22);
                acc_17[0] = both_22.x;
                acc_17[1] = both_22.y;
                float2 _f2_183 = make_float2(acc_17[2], acc_17[3]);
                float2 both_23 = _f2_183;
                float2 _f2_184 = make_float2(_ring_u32_reg_13_f32[0], _ring_u32_reg_13_f32[0]);
                both_23 = fma_f32x2_rn_ftz(_f2_32, _f2_184, both_23);
                float2 _f2_185 = make_float2(_ring_u32_reg_13_f32[1], _ring_u32_reg_13_f32[1]);
                both_23 = fma_f32x2_rn_ftz(_f2_33, _f2_185, both_23);
                float2 _f2_186 = make_float2(_ring_u32_reg_13_f32[2], _ring_u32_reg_13_f32[2]);
                both_23 = fma_f32x2_rn_ftz(_f2_34, _f2_186, both_23);
                float2 _f2_187 = make_float2(_ring_u32_reg_13_f32[3], _ring_u32_reg_13_f32[3]);
                both_23 = fma_f32x2_rn_ftz(_f2_35, _f2_187, both_23);
                float2 _f2_188 = make_float2(_ring_u32_reg_13_f32[4], _ring_u32_reg_13_f32[4]);
                both_23 = fma_f32x2_rn_ftz(_f2_36, _f2_188, both_23);
                float2 _f2_189 = make_float2(_ring_u32_reg_13_f32[5], _ring_u32_reg_13_f32[5]);
                both_23 = fma_f32x2_rn_ftz(_f2_37, _f2_189, both_23);
                float2 _f2_190 = make_float2(_ring_u32_reg_13_f32[6], _ring_u32_reg_13_f32[6]);
                both_23 = fma_f32x2_rn_ftz(_f2_38, _f2_190, both_23);
                float2 _f2_191 = make_float2(_ring_u32_reg_13_f32[7], _ring_u32_reg_13_f32[7]);
                both_23 = fma_f32x2_rn_ftz(_f2_39, _f2_191, both_23);
                acc_17[2] = both_23.x;
                acc_17[3] = both_23.y;
                int word_24 = slot * 9216 + 6144 + (warp * 768 + 512 + lane * 8) / 2;
                unsigned int _ring_u32_reg_14[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _ring_u32_reg_14[_lr] = _smem_ptr[(word_24) + _lr];
                }
                float _ring_u32_reg_14_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_ring_u32_reg_14_f32[_pair * 2])[0]), "=f"((&_ring_u32_reg_14_f32[_pair * 2])[1])
                        : "r"(_ring_u32_reg_14[_pair]));
                }
                float2 _f2_192 = make_float2(acc_17[0], acc_17[1]);
                float2 both_25 = _f2_192;
                float2 _f2_193 = make_float2(_ring_u32_reg_14_f32[0], _ring_u32_reg_14_f32[0]);
                both_25 = fma_f32x2_rn_ftz(_f2_16, _f2_193, both_25);
                float2 _f2_194 = make_float2(_ring_u32_reg_14_f32[1], _ring_u32_reg_14_f32[1]);
                both_25 = fma_f32x2_rn_ftz(_f2_17, _f2_194, both_25);
                float2 _f2_195 = make_float2(_ring_u32_reg_14_f32[2], _ring_u32_reg_14_f32[2]);
                both_25 = fma_f32x2_rn_ftz(_f2_18, _f2_195, both_25);
                float2 _f2_196 = make_float2(_ring_u32_reg_14_f32[3], _ring_u32_reg_14_f32[3]);
                both_25 = fma_f32x2_rn_ftz(_f2_19, _f2_196, both_25);
                float2 _f2_197 = make_float2(_ring_u32_reg_14_f32[4], _ring_u32_reg_14_f32[4]);
                both_25 = fma_f32x2_rn_ftz(_f2_20, _f2_197, both_25);
                float2 _f2_198 = make_float2(_ring_u32_reg_14_f32[5], _ring_u32_reg_14_f32[5]);
                both_25 = fma_f32x2_rn_ftz(_f2_21, _f2_198, both_25);
                float2 _f2_199 = make_float2(_ring_u32_reg_14_f32[6], _ring_u32_reg_14_f32[6]);
                both_25 = fma_f32x2_rn_ftz(_f2_22, _f2_199, both_25);
                float2 _f2_200 = make_float2(_ring_u32_reg_14_f32[7], _ring_u32_reg_14_f32[7]);
                both_25 = fma_f32x2_rn_ftz(_f2_23, _f2_200, both_25);
                acc_17[0] = both_25.x;
                acc_17[1] = both_25.y;
                float2 _f2_201 = make_float2(acc_17[2], acc_17[3]);
                float2 both_26 = _f2_201;
                float2 _f2_202 = make_float2(_ring_u32_reg_14_f32[0], _ring_u32_reg_14_f32[0]);
                both_26 = fma_f32x2_rn_ftz(_f2_40, _f2_202, both_26);
                float2 _f2_203 = make_float2(_ring_u32_reg_14_f32[1], _ring_u32_reg_14_f32[1]);
                both_26 = fma_f32x2_rn_ftz(_f2_41, _f2_203, both_26);
                float2 _f2_204 = make_float2(_ring_u32_reg_14_f32[2], _ring_u32_reg_14_f32[2]);
                both_26 = fma_f32x2_rn_ftz(_f2_42, _f2_204, both_26);
                float2 _f2_205 = make_float2(_ring_u32_reg_14_f32[3], _ring_u32_reg_14_f32[3]);
                both_26 = fma_f32x2_rn_ftz(_f2_43, _f2_205, both_26);
                float2 _f2_206 = make_float2(_ring_u32_reg_14_f32[4], _ring_u32_reg_14_f32[4]);
                both_26 = fma_f32x2_rn_ftz(_f2_44, _f2_206, both_26);
                float2 _f2_207 = make_float2(_ring_u32_reg_14_f32[5], _ring_u32_reg_14_f32[5]);
                both_26 = fma_f32x2_rn_ftz(_f2_45, _f2_207, both_26);
                float2 _f2_208 = make_float2(_ring_u32_reg_14_f32[6], _ring_u32_reg_14_f32[6]);
                both_26 = fma_f32x2_rn_ftz(_f2_46, _f2_208, both_26);
                float2 _f2_209 = make_float2(_ring_u32_reg_14_f32[7], _ring_u32_reg_14_f32[7]);
                both_26 = fma_f32x2_rn_ftz(_f2_47, _f2_209, both_26);
                acc_17[2] = both_26.x;
                acc_17[3] = both_26.y;
                int upper = lane & 16;
                float send = ((upper != 0) ? acc[0] : acc_17[0]);
                float keep = ((upper != 0) ? acc_17[0] : acc[0]);
                float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, send, 16);
                float received = _shfl_xor_0;
                float kept = keep + received;
                int upper_27 = lane & 16;
                float send_28 = ((upper_27 != 0) ? acc[1] : acc_17[1]);
                float keep_29 = ((upper_27 != 0) ? acc_17[1] : acc[1]);
                float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, send_28, 16);
                float received_30 = _shfl_xor_1;
                float kept_31 = keep_29 + received_30;
                int upper_32 = lane & 16;
                float send_33 = ((upper_32 != 0) ? acc[2] : acc_17[2]);
                float keep_34 = ((upper_32 != 0) ? acc_17[2] : acc[2]);
                float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, send_33, 16);
                float received_35 = _shfl_xor_2;
                float kept_36 = keep_34 + received_35;
                int upper_37 = lane & 16;
                float send_38 = ((upper_37 != 0) ? acc[3] : acc_17[3]);
                float keep_39 = ((upper_37 != 0) ? acc_17[3] : acc[3]);
                float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, send_38, 16);
                float received_40 = _shfl_xor_3;
                float kept_41 = keep_39 + received_40;
                float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, acc_7[0], 16);
                float other = _shfl_xor_4;
                float total_42 = acc_7[0] + other;
                float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, acc_7[1], 16);
                float other_43 = _shfl_xor_5;
                float total_44 = acc_7[1] + other_43;
                float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, acc_7[2], 16);
                float other_45 = _shfl_xor_6;
                float total_46 = acc_7[2] + other_45;
                float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, acc_7[3], 16);
                float other_47 = _shfl_xor_7;
                float total_48 = acc_7[3] + other_47;
                int upper_49 = lane & 8;
                float send_50 = ((upper_49 != 0) ? kept : total_42);
                float keep_51 = ((upper_49 != 0) ? total_42 : kept);
                float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, send_50, 8);
                float received_52 = _shfl_xor_8;
                float kept_53 = keep_51 + received_52;
                int upper_54 = lane & 8;
                float send_55 = ((upper_54 != 0) ? kept_31 : total_44);
                float keep_56 = ((upper_54 != 0) ? total_44 : kept_31);
                float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, send_55, 8);
                float received_57 = _shfl_xor_9;
                float kept_58 = keep_56 + received_57;
                int upper_59 = lane & 8;
                float send_60 = ((upper_59 != 0) ? kept_36 : total_46);
                float keep_61 = ((upper_59 != 0) ? total_46 : kept_36);
                float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, send_60, 8);
                float received_62 = _shfl_xor_10;
                float kept_63 = keep_61 + received_62;
                int upper_64 = lane & 8;
                float send_65 = ((upper_64 != 0) ? kept_41 : total_48);
                float keep_66 = ((upper_64 != 0) ? total_48 : kept_41);
                float _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, send_65, 8);
                float received_67 = _shfl_xor_11;
                float kept_68 = keep_66 + received_67;
                int upper_69 = lane & 4;
                float send_70 = ((upper_69 != 0) ? kept_53 : kept_63);
                float keep_71 = ((upper_69 != 0) ? kept_63 : kept_53);
                float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, send_70, 4);
                float received_72 = _shfl_xor_12;
                float kept_73 = keep_71 + received_72;
                int upper_74 = lane & 4;
                float send_75 = ((upper_74 != 0) ? kept_58 : kept_68);
                float keep_76 = ((upper_74 != 0) ? kept_68 : kept_58);
                float _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, send_75, 4);
                float received_77 = _shfl_xor_13;
                float kept_78 = keep_76 + received_77;
                int upper_79 = lane & 2;
                float send_80 = ((upper_79 != 0) ? kept_73 : kept_78);
                float keep_81 = ((upper_79 != 0) ? kept_78 : kept_73);
                float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, send_80, 2);
                float received_82 = _shfl_xor_14;
                float kept_83 = keep_81 + received_82;
                float _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, kept_83, 1);
                float other_84 = _shfl_xor_15;
                float total_85 = kept_83 + other_84;
                int entry = lane >> 1;
                if ((lane & 1) == 0 && entry < 12) {
                    partials[(entry % 4 * 8 + warp) * 168 + page * 3 + entry / 4] = total_85;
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
                int row_1 = first_row + tid;
                if (tid >= pages * 3) {
                    int tail_page = page_ids[tid / 3];
                    row_1 = tail_page * 3 + tid % 3;
                }
                if (row_1 < 19360) {
                    __nv_bfloat16 _cvt_bf16_0 = __float2bfloat16(logit);
                    best = (float)_cvt_bf16_0;
                    Logits[row_1] = best;
                    best_index = row_1;
                }
            }
            float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, best, 16);
            float other_1 = _shfl_xor_16;
            int _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, best_index, 16);
            int other_index = _shfl_xor_17;
            int better = (int)(other_1 > best || other_1 == best && other_index < best_index);
            float new_value = ((better != 0) ? other_1 : best);
            int new_index = ((better != 0) ? other_index : best_index);
            float _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, new_value, 8);
            float other_41 = _shfl_xor_18;
            int _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, new_index, 8);
            int other_index_42 = _shfl_xor_19;
            int better_43 = (int)(other_41 > new_value || other_41 == new_value && other_index_42 < new_index);
            float new_value_44 = ((better_43 != 0) ? other_41 : new_value);
            int new_index_45 = ((better_43 != 0) ? other_index_42 : new_index);
            float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, new_value_44, 4);
            float other_46 = _shfl_xor_20;
            int _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, new_index_45, 4);
            int other_index_47 = _shfl_xor_21;
            int better_48 = (int)(other_46 > new_value_44 || other_46 == new_value_44 && other_index_47 < new_index_45);
            float new_value_49 = ((better_48 != 0) ? other_46 : new_value_44);
            int new_index_50 = ((better_48 != 0) ? other_index_47 : new_index_45);
            float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, new_value_49, 2);
            float other_51 = _shfl_xor_22;
            int _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, new_index_50, 2);
            int other_index_52 = _shfl_xor_23;
            int better_53 = (int)(other_51 > new_value_49 || other_51 == new_value_49 && other_index_52 < new_index_50);
            float new_value_54 = ((better_53 != 0) ? other_51 : new_value_49);
            int new_index_55 = ((better_53 != 0) ? other_index_52 : new_index_50);
            float _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, new_value_54, 1);
            float other_56 = _shfl_xor_24;
            int _shfl_xor_25 = __shfl_xor_sync(0xFFFFFFFF, new_index_55, 1);
            int other_index_57 = _shfl_xor_25;
            int better_58 = (int)(other_56 > new_value_54 || other_56 == new_value_54 && other_index_57 < new_index_55);
            float new_value_59 = ((better_58 != 0) ? other_56 : new_value_54);
            int new_index_60 = ((better_58 != 0) ? other_index_57 : new_index_55);
            best = new_value_59;
            best_index = new_index_60;
            if (lane == 0) {
                scratch[warp * 2] = best;
                scratch_i32[warp * 2 + 1] = best_index;
            }
            float best_61 = -GLM53_INF;
            int best_index_62 = 2147483647;
            if (rows > tid) {
                float logit_1 = partials[1344 + tid];
                logit_1 = logit_1 + partials[1512 + tid];
                logit_1 = logit_1 + partials[1680 + tid];
                logit_1 = logit_1 + partials[1848 + tid];
                logit_1 = logit_1 + partials[2016 + tid];
                logit_1 = logit_1 + partials[2184 + tid];
                logit_1 = logit_1 + partials[2352 + tid];
                logit_1 = logit_1 + partials[2520 + tid];
                int row_2 = first_row + tid;
                if (tid >= pages * 3) {
                    int tail_page_1 = page_ids[tid / 3];
                    row_2 = tail_page_1 * 3 + tid % 3;
                }
                if (row_2 < 19360) {
                    __nv_bfloat16 _cvt_bf16_1 = __float2bfloat16(logit_1);
                    best_61 = (float)_cvt_bf16_1;
                    Logits[19360 + row_2] = best_61;
                    best_index_62 = row_2;
                }
            }
            float _shfl_xor_26 = __shfl_xor_sync(0xFFFFFFFF, best_61, 16);
            float other_63 = _shfl_xor_26;
            int _shfl_xor_27 = __shfl_xor_sync(0xFFFFFFFF, best_index_62, 16);
            int other_index_64 = _shfl_xor_27;
            int better_65 = (int)(other_63 > best_61 || other_63 == best_61 && other_index_64 < best_index_62);
            float new_value_66 = ((better_65 != 0) ? other_63 : best_61);
            int new_index_67 = ((better_65 != 0) ? other_index_64 : best_index_62);
            float _shfl_xor_28 = __shfl_xor_sync(0xFFFFFFFF, new_value_66, 8);
            float other_68 = _shfl_xor_28;
            int _shfl_xor_29 = __shfl_xor_sync(0xFFFFFFFF, new_index_67, 8);
            int other_index_69 = _shfl_xor_29;
            int better_70 = (int)(other_68 > new_value_66 || other_68 == new_value_66 && other_index_69 < new_index_67);
            float new_value_71 = ((better_70 != 0) ? other_68 : new_value_66);
            int new_index_72 = ((better_70 != 0) ? other_index_69 : new_index_67);
            float _shfl_xor_30 = __shfl_xor_sync(0xFFFFFFFF, new_value_71, 4);
            float other_73 = _shfl_xor_30;
            int _shfl_xor_31 = __shfl_xor_sync(0xFFFFFFFF, new_index_72, 4);
            int other_index_74 = _shfl_xor_31;
            int better_75 = (int)(other_73 > new_value_71 || other_73 == new_value_71 && other_index_74 < new_index_72);
            float new_value_76 = ((better_75 != 0) ? other_73 : new_value_71);
            int new_index_77 = ((better_75 != 0) ? other_index_74 : new_index_72);
            float _shfl_xor_32 = __shfl_xor_sync(0xFFFFFFFF, new_value_76, 2);
            float other_78 = _shfl_xor_32;
            int _shfl_xor_33 = __shfl_xor_sync(0xFFFFFFFF, new_index_77, 2);
            int other_index_79 = _shfl_xor_33;
            int better_80 = (int)(other_78 > new_value_76 || other_78 == new_value_76 && other_index_79 < new_index_77);
            float new_value_81 = ((better_80 != 0) ? other_78 : new_value_76);
            int new_index_82 = ((better_80 != 0) ? other_index_79 : new_index_77);
            float _shfl_xor_34 = __shfl_xor_sync(0xFFFFFFFF, new_value_81, 1);
            float other_83 = _shfl_xor_34;
            int _shfl_xor_35 = __shfl_xor_sync(0xFFFFFFFF, new_index_82, 1);
            int other_index_84 = _shfl_xor_35;
            int better_85 = (int)(other_83 > new_value_81 || other_83 == new_value_81 && other_index_84 < new_index_82);
            float new_value_86 = ((better_85 != 0) ? other_83 : new_value_81);
            int new_index_87 = ((better_85 != 0) ? other_index_84 : new_index_82);
            best_61 = new_value_86;
            best_index_62 = new_index_87;
            if (lane == 0) {
                scratch[(8 + warp) * 2] = best_61;
                scratch_i32[(8 + warp) * 2 + 1] = best_index_62;
            }
            float best_88 = -GLM53_INF;
            int best_index_89 = 2147483647;
            if (rows > tid) {
                float logit_2 = partials[2688 + tid];
                logit_2 = logit_2 + partials[2856 + tid];
                logit_2 = logit_2 + partials[3024 + tid];
                logit_2 = logit_2 + partials[3192 + tid];
                logit_2 = logit_2 + partials[3360 + tid];
                logit_2 = logit_2 + partials[3528 + tid];
                logit_2 = logit_2 + partials[3696 + tid];
                logit_2 = logit_2 + partials[3864 + tid];
                int row_3 = first_row + tid;
                if (tid >= pages * 3) {
                    int tail_page_2 = page_ids[tid / 3];
                    row_3 = tail_page_2 * 3 + tid % 3;
                }
                if (row_3 < 19360) {
                    __nv_bfloat16 _cvt_bf16_2 = __float2bfloat16(logit_2);
                    best_88 = (float)_cvt_bf16_2;
                    Logits[38720 + row_3] = best_88;
                    best_index_89 = row_3;
                }
            }
            float _shfl_xor_36 = __shfl_xor_sync(0xFFFFFFFF, best_88, 16);
            float other_90 = _shfl_xor_36;
            int _shfl_xor_37 = __shfl_xor_sync(0xFFFFFFFF, best_index_89, 16);
            int other_index_91 = _shfl_xor_37;
            int better_92 = (int)(other_90 > best_88 || other_90 == best_88 && other_index_91 < best_index_89);
            float new_value_93 = ((better_92 != 0) ? other_90 : best_88);
            int new_index_94 = ((better_92 != 0) ? other_index_91 : best_index_89);
            float _shfl_xor_38 = __shfl_xor_sync(0xFFFFFFFF, new_value_93, 8);
            float other_95 = _shfl_xor_38;
            int _shfl_xor_39 = __shfl_xor_sync(0xFFFFFFFF, new_index_94, 8);
            int other_index_96 = _shfl_xor_39;
            int better_97 = (int)(other_95 > new_value_93 || other_95 == new_value_93 && other_index_96 < new_index_94);
            float new_value_98 = ((better_97 != 0) ? other_95 : new_value_93);
            int new_index_99 = ((better_97 != 0) ? other_index_96 : new_index_94);
            float _shfl_xor_40 = __shfl_xor_sync(0xFFFFFFFF, new_value_98, 4);
            float other_100 = _shfl_xor_40;
            int _shfl_xor_41 = __shfl_xor_sync(0xFFFFFFFF, new_index_99, 4);
            int other_index_101 = _shfl_xor_41;
            int better_102 = (int)(other_100 > new_value_98 || other_100 == new_value_98 && other_index_101 < new_index_99);
            float new_value_103 = ((better_102 != 0) ? other_100 : new_value_98);
            int new_index_104 = ((better_102 != 0) ? other_index_101 : new_index_99);
            float _shfl_xor_42 = __shfl_xor_sync(0xFFFFFFFF, new_value_103, 2);
            float other_105 = _shfl_xor_42;
            int _shfl_xor_43 = __shfl_xor_sync(0xFFFFFFFF, new_index_104, 2);
            int other_index_106 = _shfl_xor_43;
            int better_107 = (int)(other_105 > new_value_103 || other_105 == new_value_103 && other_index_106 < new_index_104);
            float new_value_108 = ((better_107 != 0) ? other_105 : new_value_103);
            int new_index_109 = ((better_107 != 0) ? other_index_106 : new_index_104);
            float _shfl_xor_44 = __shfl_xor_sync(0xFFFFFFFF, new_value_108, 1);
            float other_110 = _shfl_xor_44;
            int _shfl_xor_45 = __shfl_xor_sync(0xFFFFFFFF, new_index_109, 1);
            int other_index_111 = _shfl_xor_45;
            int better_112 = (int)(other_110 > new_value_108 || other_110 == new_value_108 && other_index_111 < new_index_109);
            float new_value_113 = ((better_112 != 0) ? other_110 : new_value_108);
            int new_index_114 = ((better_112 != 0) ? other_index_111 : new_index_109);
            best_88 = new_value_113;
            best_index_89 = new_index_114;
            if (lane == 0) {
                scratch[(16 + warp) * 2] = best_88;
                scratch_i32[(16 + warp) * 2 + 1] = best_index_89;
            }
            float best_115 = -GLM53_INF;
            int best_index_116 = 2147483647;
            if (rows > tid) {
                float logit_3 = partials[4032 + tid];
                logit_3 = logit_3 + partials[4200 + tid];
                logit_3 = logit_3 + partials[4368 + tid];
                logit_3 = logit_3 + partials[4536 + tid];
                logit_3 = logit_3 + partials[4704 + tid];
                logit_3 = logit_3 + partials[4872 + tid];
                logit_3 = logit_3 + partials[5040 + tid];
                logit_3 = logit_3 + partials[5208 + tid];
                int row_4 = first_row + tid;
                if (tid >= pages * 3) {
                    int tail_page_3 = page_ids[tid / 3];
                    row_4 = tail_page_3 * 3 + tid % 3;
                }
                if (row_4 < 19360) {
                    __nv_bfloat16 _cvt_bf16_3 = __float2bfloat16(logit_3);
                    best_115 = (float)_cvt_bf16_3;
                    Logits[58080 + row_4] = best_115;
                    best_index_116 = row_4;
                }
            }
            float _shfl_xor_46 = __shfl_xor_sync(0xFFFFFFFF, best_115, 16);
            float other_117 = _shfl_xor_46;
            int _shfl_xor_47 = __shfl_xor_sync(0xFFFFFFFF, best_index_116, 16);
            int other_index_118 = _shfl_xor_47;
            int better_119 = (int)(other_117 > best_115 || other_117 == best_115 && other_index_118 < best_index_116);
            float new_value_120 = ((better_119 != 0) ? other_117 : best_115);
            int new_index_121 = ((better_119 != 0) ? other_index_118 : best_index_116);
            float _shfl_xor_48 = __shfl_xor_sync(0xFFFFFFFF, new_value_120, 8);
            float other_122 = _shfl_xor_48;
            int _shfl_xor_49 = __shfl_xor_sync(0xFFFFFFFF, new_index_121, 8);
            int other_index_123 = _shfl_xor_49;
            int better_124 = (int)(other_122 > new_value_120 || other_122 == new_value_120 && other_index_123 < new_index_121);
            float new_value_125 = ((better_124 != 0) ? other_122 : new_value_120);
            int new_index_126 = ((better_124 != 0) ? other_index_123 : new_index_121);
            float _shfl_xor_50 = __shfl_xor_sync(0xFFFFFFFF, new_value_125, 4);
            float other_127 = _shfl_xor_50;
            int _shfl_xor_51 = __shfl_xor_sync(0xFFFFFFFF, new_index_126, 4);
            int other_index_128 = _shfl_xor_51;
            int better_129 = (int)(other_127 > new_value_125 || other_127 == new_value_125 && other_index_128 < new_index_126);
            float new_value_130 = ((better_129 != 0) ? other_127 : new_value_125);
            int new_index_131 = ((better_129 != 0) ? other_index_128 : new_index_126);
            float _shfl_xor_52 = __shfl_xor_sync(0xFFFFFFFF, new_value_130, 2);
            float other_132 = _shfl_xor_52;
            int _shfl_xor_53 = __shfl_xor_sync(0xFFFFFFFF, new_index_131, 2);
            int other_index_133 = _shfl_xor_53;
            int better_134 = (int)(other_132 > new_value_130 || other_132 == new_value_130 && other_index_133 < new_index_131);
            float new_value_135 = ((better_134 != 0) ? other_132 : new_value_130);
            int new_index_136 = ((better_134 != 0) ? other_index_133 : new_index_131);
            float _shfl_xor_54 = __shfl_xor_sync(0xFFFFFFFF, new_value_135, 1);
            float other_137 = _shfl_xor_54;
            int _shfl_xor_55 = __shfl_xor_sync(0xFFFFFFFF, new_index_136, 1);
            int other_index_138 = _shfl_xor_55;
            int better_139 = (int)(other_137 > new_value_135 || other_137 == new_value_135 && other_index_138 < new_index_136);
            float new_value_140 = ((better_139 != 0) ? other_137 : new_value_135);
            int new_index_141 = ((better_139 != 0) ? other_index_138 : new_index_136);
            best_115 = new_value_140;
            best_index_116 = new_index_141;
            if (lane == 0) {
                scratch[(24 + warp) * 2] = best_115;
                scratch_i32[(24 + warp) * 2 + 1] = best_index_116;
            }
            asm volatile("barrier.sync 8, 256;" ::: "memory");
            if (tid < 4) {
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
            exchanging = reducing & (int)(warp < 4);
            if (exchanging != 0) {
                unsigned int temperature_bits = (unsigned int)SamplingConfig[0];
                int sampler_k = SamplingConfig[4];
                if (__uint_as_float(temperature_bits) > 0.0f && sampler_k >= 1 && sampler_k <= 256) {
                    exchanging = 0;
                }
            }
            if (exchanging != 0) {
                unsigned int epoch = old / 148;
                unsigned int tag = epoch + 1;
                int parity = (int)(epoch % 2);
                int own_row = warp;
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
                        int record_at = 1 + (own_row * 148 + cta) * 2;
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
                        int record_at_1 = 1 + (own_row * 148 + cta_0) * 2;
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
                        int record_at_2 = 1 + (own_row * 148 + cta_1) * 2;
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
                        int record_at_3 = 1 + (own_row * 148 + cta_2) * 2;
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
                        int record_at_4 = 1 + (own_row * 148 + cta_3) * 2;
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
                float _shfl_xor_56 = __shfl_xor_sync(0xFFFFFFFF, rank_best, 16);
                float other_4_1 = _shfl_xor_56;
                int _shfl_xor_57 = __shfl_xor_sync(0xFFFFFFFF, rank_index, 16);
                int other_index_5_1 = _shfl_xor_57;
                int better_6 = (int)(other_4_1 > rank_best || other_4_1 == rank_best && other_index_5_1 < rank_index);
                float new_value_7 = ((better_6 != 0) ? other_4_1 : rank_best);
                int new_index_8 = ((better_6 != 0) ? other_index_5_1 : rank_index);
                float _shfl_xor_58 = __shfl_xor_sync(0xFFFFFFFF, new_value_7, 8);
                float other_9 = _shfl_xor_58;
                int _shfl_xor_59 = __shfl_xor_sync(0xFFFFFFFF, new_index_8, 8);
                int other_index_10 = _shfl_xor_59;
                int better_11 = (int)(other_9 > new_value_7 || other_9 == new_value_7 && other_index_10 < new_index_8);
                float new_value_12 = ((better_11 != 0) ? other_9 : new_value_7);
                int new_index_13 = ((better_11 != 0) ? other_index_10 : new_index_8);
                float _shfl_xor_60 = __shfl_xor_sync(0xFFFFFFFF, new_value_12, 4);
                float other_14 = _shfl_xor_60;
                int _shfl_xor_61 = __shfl_xor_sync(0xFFFFFFFF, new_index_13, 4);
                int other_index_15 = _shfl_xor_61;
                int better_16 = (int)(other_14 > new_value_12 || other_14 == new_value_12 && other_index_15 < new_index_13);
                float new_value_17 = ((better_16 != 0) ? other_14 : new_value_12);
                int new_index_18 = ((better_16 != 0) ? other_index_15 : new_index_13);
                float _shfl_xor_62 = __shfl_xor_sync(0xFFFFFFFF, new_value_17, 2);
                float other_19 = _shfl_xor_62;
                int _shfl_xor_63 = __shfl_xor_sync(0xFFFFFFFF, new_index_18, 2);
                int other_index_20 = _shfl_xor_63;
                int better_21 = (int)(other_19 > new_value_17 || other_19 == new_value_17 && other_index_20 < new_index_18);
                float new_value_22 = ((better_21 != 0) ? other_19 : new_value_17);
                int new_index_23 = ((better_21 != 0) ? other_index_20 : new_index_18);
                float _shfl_xor_64 = __shfl_xor_sync(0xFFFFFFFF, new_value_22, 1);
                float other_24 = _shfl_xor_64;
                int _shfl_xor_65 = __shfl_xor_sync(0xFFFFFFFF, new_index_23, 1);
                int other_index_25 = _shfl_xor_65;
                int better_26 = (int)(other_24 > new_value_22 || other_24 == new_value_22 && other_index_25 < new_index_23);
                float new_value_27 = ((better_26 != 0) ? other_24 : new_value_22);
                int new_index_28 = ((better_26 != 0) ? other_index_25 : new_index_23);
                unsigned int outgoing[4];
                outgoing[0] = __as_u32(new_value_27);
                outgoing[1] = (unsigned int)(peer_rank * 19360 + new_index_28);
                outgoing[2] = tag;
                outgoing[3] = tag;
                if (lane == 0) {
                    RankRecord[own_row * 4] = outgoing[0];
                    RankRecord[own_row * 4 + 1] = outgoing[1];
                    RankRecord[own_row * 4 + 2] = outgoing[2];
                    RankRecord[own_row * 4 + 3] = outgoing[3];
                }
                int record = ((parity * 8 + peer_rank) * 4 + own_row) * 16;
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
                int source = ((parity * 8 + lane) * 4 + own_row) * 16;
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
                float _shfl_xor_66 = __shfl_xor_sync(0xFFFFFFFF, winner, 16);
                float other_29 = _shfl_xor_66;
                int _shfl_xor_67 = __shfl_xor_sync(0xFFFFFFFF, winner_index, 16);
                int other_index_30 = _shfl_xor_67;
                int better_31 = (int)(other_29 > winner || other_29 == winner && other_index_30 < winner_index);
                float new_value_32 = ((better_31 != 0) ? other_29 : winner);
                int new_index_33 = ((better_31 != 0) ? other_index_30 : winner_index);
                float _shfl_xor_68 = __shfl_xor_sync(0xFFFFFFFF, new_value_32, 8);
                float other_34 = _shfl_xor_68;
                int _shfl_xor_69 = __shfl_xor_sync(0xFFFFFFFF, new_index_33, 8);
                int other_index_35 = _shfl_xor_69;
                int better_36 = (int)(other_34 > new_value_32 || other_34 == new_value_32 && other_index_35 < new_index_33);
                float new_value_37 = ((better_36 != 0) ? other_34 : new_value_32);
                int new_index_38 = ((better_36 != 0) ? other_index_35 : new_index_33);
                float _shfl_xor_70 = __shfl_xor_sync(0xFFFFFFFF, new_value_37, 4);
                float other_39 = _shfl_xor_70;
                int _shfl_xor_71 = __shfl_xor_sync(0xFFFFFFFF, new_index_38, 4);
                int other_index_40 = _shfl_xor_71;
                int better_41 = (int)(other_39 > new_value_37 || other_39 == new_value_37 && other_index_40 < new_index_38);
                float new_value_42 = ((better_41 != 0) ? other_39 : new_value_37);
                int new_index_43 = ((better_41 != 0) ? other_index_40 : new_index_38);
                float _shfl_xor_72 = __shfl_xor_sync(0xFFFFFFFF, new_value_42, 2);
                float other_44 = _shfl_xor_72;
                int _shfl_xor_73 = __shfl_xor_sync(0xFFFFFFFF, new_index_43, 2);
                int other_index_45 = _shfl_xor_73;
                int better_46 = (int)(other_44 > new_value_42 || other_44 == new_value_42 && other_index_45 < new_index_43);
                float new_value_47 = ((better_46 != 0) ? other_44 : new_value_42);
                int new_index_48 = ((better_46 != 0) ? other_index_45 : new_index_43);
                float _shfl_xor_74 = __shfl_xor_sync(0xFFFFFFFF, new_value_47, 1);
                float other_49 = _shfl_xor_74;
                int _shfl_xor_75 = __shfl_xor_sync(0xFFFFFFFF, new_index_48, 1);
                int other_index_50 = _shfl_xor_75;
                int better_51 = (int)(other_49 > new_value_47 || other_49 == new_value_47 && other_index_50 < new_index_48);
                float new_value_52 = ((better_51 != 0) ? other_49 : new_value_47);
                int new_index_53 = ((better_51 != 0) ? other_index_50 : new_index_48);
                winner = new_value_52;
                winner_index = new_index_53;
                if (lane == 0) {
                    Winner[own_row * 2] = __as_u32(winner);
                    Winner[own_row * 2 + 1] = (unsigned int)winner_index;
                    Tokens[own_row] = winner_index;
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
            loader_static = pages_1 - (pages_1 - 16) * (int)(pages_1 > 16);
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
            for (int page_2 = 4; page_2 < loader_static; page_2++) {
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
                int slot_3 = loader_static % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_3) * 8, loader_static / 4 % 2 ^ 1);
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
                int slot_0 = (loader_static + 1) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_0) * 8, (loader_static + 1) / 4 % 2 ^ 1);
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
                int slot_1_1 = (loader_static + 2) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_1_1) * 8, (loader_static + 2) / 4 % 2 ^ 1);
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
                int slot_2_1 = (loader_static + 3) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_2_1) * 8, (loader_static + 3) / 4 % 2 ^ 1);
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
                int slot_3_1 = (loader_static + 4) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_3_1) * 8, (loader_static + 4) / 4 % 2 ^ 1);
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
                int slot_4 = (loader_static + 5) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_4) * 8, (loader_static + 5) / 4 % 2 ^ 1);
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
            for (int page_3 = loader_static; page_3 < pages_1; page_3++) {
                int slot_5 = (page_3 + loader_extra * (int)(loader_static <= page_3)) % 4;
                if (warp == 8) {
                    if (elect_sync()) {
                        mbarrier_wait(ring_empty_addr + (slot_5) * 8, (page_3 + loader_extra * (int)(loader_static <= page_3)) / 4 % 2 ^ 1);
                        unsigned long long l2_range_policy_0_8;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_8) : "l"(LmHead + (unsigned long long)((first_page_1 + page_3) * 36864)), "r"(36864), "r"(36864));
                        mbarrier_arrive_expect_tx(ring_full_addr + (slot_5) * 8, 36864);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(slot_5 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(LmHead) + ((unsigned long long)((first_page_1 + page_3) * 36864) * (unsigned long long)1))), "r"((uint32_t)(36864)),
                               "r"(ring_full_addr + (slot_5) * 8), "l"(l2_range_policy_0_8) : "memory");
                    }
                }
            }
            if (warp == 8) {
                if (elect_sync()) {
                    mbarrier_wait(ticket_full_addr, 0);
                    unsigned int claim_epoch = ticket_slot[0] / 148;
                    int claim_parity = (int)(claim_epoch % 2);
                    if (bid == 0) {
                        asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Done) + (1186 - claim_parity))), "r"(static_cast<unsigned int>(0)) : "memory");
                    }
                    unsigned int _atomic_old_0 = atomicAdd(Done + (1185 + claim_parity), 1);
                    unsigned int claimed = _atomic_old_0;
                    int sequence = pages_1;
                    for (int claim_step = 0; claim_step < 18; claim_step++) {
                        if (claimed >= 830) {
                            break;
                        }
                        int claimed_page = 5624 + (int)claimed;
                        unsigned int next_claim = 830;
                        if (sequence + 1 < 56) {
                            unsigned int _atomic_old_1 = atomicAdd(Done + (1185 + claim_parity), 1);
                            next_claim = _atomic_old_1;
                        }
                        int claim_slot = (sequence + loader_extra * (int)(sequence >= loader_static)) % 4;
                        mbarrier_wait(ring_empty_addr + (claim_slot) * 8, (sequence + loader_extra * (int)(sequence >= loader_static)) / 4 % 2 ^ 1);
                        page_ids[sequence] = claimed_page;
                        unsigned long long l2_range_policy_0_9;
                        asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                            : "=l"(l2_range_policy_0_9) : "l"(LmHead + (unsigned long long)(claimed_page * 36864)), "r"(36864), "r"(36864));
                        mbarrier_arrive_expect_tx(ring_full_addr + (claim_slot) * 8, 36864);
                        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                            "[%0], [%1], %2, [%3], %4;"
                            :: "r"(ring_addr + (unsigned int)(claim_slot * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(LmHead) + ((unsigned long long)(claimed_page * 36864) * (unsigned long long)1))), "r"((uint32_t)(36864)),
                               "r"(ring_full_addr + (claim_slot) * 8), "l"(l2_range_policy_0_9) : "memory");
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

