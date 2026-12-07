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
#define TMEM_NCOLS 512
#define TMEM_SCORE_ACC_OFFSET 0
#define TMEM_SCORE_ACC_NEXT_OFFSET 128
#define TMEM_SCORE_ACC_WS2_OFFSET 256
#define TMEM_SCORE_ACC_WS3_OFFSET 384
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
#define SMEM_RECEIVED_WORDS_STAGE_BYTES 2688
#define SMEM_RECEIVED_WORDS_STRIDE 2688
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
#define SMEM_NORM_STAGE_BYTES 49152
#define SMEM_NORM_STRIDE 49152
#define SMEM_NORM_WORDS_OFF 164864
#define SMEM_NORM_WORDS_STAGE_BYTES 49152
#define SMEM_NORM_WORDS_STRIDE 49152
#define SMEM_ACT_OFF 164864
#define SMEM_ACT_STAGE_BYTES 50176
#define SMEM_ACT_STRIDE 50176
#define SMEM_ACT_WORDS_OFF 164864
#define SMEM_ACT_WORDS_STAGE_BYTES 50176
#define SMEM_ACT_WORDS_STRIDE 50176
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
#define SMEM_GROUP_COUNTS_OFF 156672
#define SMEM_GROUP_COUNTS_STAGE_BYTES 2048
#define SMEM_GROUP_COUNTS_STRIDE 2048
#define SMEM_KEY_SCALES_OFF 158720
#define SMEM_KEY_SCALES_STAGE_BYTES 2048
#define SMEM_KEY_SCALES_STRIDE 2048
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
#define SMEM_LOADER_BOUNDS_OFF 153088
#define SMEM_LOADER_BOUNDS_STAGE_BYTES 128
#define SMEM_LOADER_BOUNDS_STRIDE 128
#define SMEM_SHARD_IN_OFF 18528
#define SMEM_SHARD_IN_STAGE_BYTES 32
#define SMEM_SHARD_IN_STRIDE 32
#define SMEM_ROUND_FIRST_OFF 34304
#define SMEM_ROUND_FIRST_STAGE_BYTES 3648
#define SMEM_ROUND_FIRST_STRIDE 3648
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
#define SMEM_UMMA_KEYS_OFF 119808
#define SMEM_UMMA_KEYS_STAGE_BYTES 32768
#define SMEM_UMMA_KEYS_STRIDE 32768
#define SMEM_UMMA_KEYS_NEXT_OFF 87040
#define SMEM_UMMA_KEYS_NEXT_STAGE_BYTES 32768
#define SMEM_UMMA_KEYS_NEXT_STRIDE 32768
#define SMEM_UMMA_QUERIES_OFF 164864
#define SMEM_UMMA_QUERIES_STAGE_BYTES 32768
#define SMEM_UMMA_QUERIES_STRIDE 32768
#define SMEM_UMMA_KEYS8_OFF 119808
#define SMEM_UMMA_KEYS8_STAGE_BYTES 16384
#define SMEM_UMMA_KEYS8_STRIDE 16384
#define SMEM_UMMA_KEYS8_NEXT_OFF 87040
#define SMEM_UMMA_KEYS8_NEXT_STAGE_BYTES 16384
#define SMEM_UMMA_KEYS8_NEXT_STRIDE 16384
#define SMEM_UMMA_QUERIES8_OFF 164864
#define SMEM_UMMA_QUERIES8_STAGE_BYTES 16384
#define SMEM_UMMA_QUERIES8_STRIDE 16384
#define SMEM_RESCORE_KEYS8_OFF 41984
#define SMEM_RESCORE_KEYS8_STAGE_BYTES 16384
#define SMEM_RESCORE_KEYS8_STRIDE 16384
#define SMEM_WS_TILE1_OFF 103424
#define SMEM_WS_TILE1_STAGE_BYTES 16384
#define SMEM_WS_TILE1_STRIDE 16384
#define SMEM_WS_TILE3_OFF 136192
#define SMEM_WS_TILE3_STAGE_BYTES 16384
#define SMEM_WS_TILE3_STRIDE 16384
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


__device__ __forceinline__ void tcgen05_mma_f8f6f4(
    int taddr, uint64_t a_desc, uint64_t b_desc,
    uint32_t i_desc, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(enable_input_d)
         : "memory");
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


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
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


__device__ __forceinline__ void tmem_ld_x16_wait(float* dst, int addr) {
    tmem_ld_x16(dst, addr);
    asm volatile("tcgen05.wait::ld.sync.aligned;");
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
kernel_glm53_mla_selector(__nv_bfloat16* __restrict__ X, float* __restrict__ GammaX, uint8_t* __restrict__ QakiWeight, uint8_t* __restrict__ WisWeight, float* __restrict__ KeyGamma, float* __restrict__ KeyBias, float* __restrict__ GammaQ, uint8_t* __restrict__ WqbWeight, float* __restrict__ Freq, int* __restrict__ CurPos, __nv_bfloat16* __restrict__ IndexKeyCache, __nv_bfloat16* __restrict__ QA, __nv_bfloat16* __restrict__ RawKey, __nv_bfloat16* __restrict__ HeadWeights, __nv_bfloat16* __restrict__ RawQuery, __nv_bfloat16* __restrict__ IndexQuery, float* __restrict__ Scores, int* __restrict__ SelectedIds, __nv_bfloat16* __restrict__ Final, unsigned int* __restrict__ FullEpoch, unsigned int* __restrict__ Flags, unsigned int* __restrict__ SelectState, int score_stride, unsigned long long peer_base0, unsigned long long peer_base1, unsigned long long peer_base2, unsigned long long peer_base3, unsigned long long peer_base4, unsigned long long peer_base5, unsigned long long peer_base6, unsigned long long peer_base7, unsigned long long selection_base1, unsigned long long selection_base2, unsigned long long selection_base3, unsigned long long selection_base4, unsigned long long selection_base5, unsigned long long selection_base6, unsigned long long selection_base7, int* __restrict__ BlockTable, int* __restrict__ OnlyRow, unsigned int* __restrict__ KvCacheRows, unsigned int* __restrict__ PeCacheRows)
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
    #define mma_done_addr (mbar_base + 72)
    #define ws_full_addr (mbar_base + 88)
    #define ws_empty_addr (mbar_base + 120)
    #define ws_done_addr (mbar_base + 152)
    #define ws_free_addr (mbar_base + 184)
    #define ws_query_addr (mbar_base + 216)
    #define ws_scored_addr (mbar_base + 224)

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
    __nv_bfloat16* act = reinterpret_cast<__nv_bfloat16*>(smem_raw + 164864);
    const int act_addr = smem + 164864;
    unsigned int* act_words = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int act_words_addr = smem + 164864;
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
    unsigned int* group_counts = reinterpret_cast<unsigned int*>(smem_raw + 156672);
    const int group_counts_addr = smem + 156672;
    float* key_scales = reinterpret_cast<float*>(smem_raw + 158720);
    const int key_scales_addr = smem + 158720;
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
    int* loader_bounds = reinterpret_cast<int*>(smem_raw + 153088);
    const int loader_bounds_addr = smem + 153088;
    unsigned int* shard_in = reinterpret_cast<unsigned int*>(smem_raw + 18528);
    const int shard_in_addr = smem + 18528;
    int* round_first = reinterpret_cast<int*>(smem_raw + 34304);
    const int round_first_addr = smem + 34304;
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
    __nv_bfloat16* umma_keys = reinterpret_cast<__nv_bfloat16*>(smem_raw + 119808);
    const int umma_keys_addr = smem + 119808;
    __nv_bfloat16* umma_keys_next = reinterpret_cast<__nv_bfloat16*>(smem_raw + 87040);
    const int umma_keys_next_addr = smem + 87040;
    __nv_bfloat16* umma_queries = reinterpret_cast<__nv_bfloat16*>(smem_raw + 164864);
    const int umma_queries_addr = smem + 164864;
    uint8_t* umma_keys8 = reinterpret_cast<uint8_t*>(smem_raw + 119808);
    const int umma_keys8_addr = smem + 119808;
    uint8_t* umma_keys8_next = reinterpret_cast<uint8_t*>(smem_raw + 87040);
    const int umma_keys8_next_addr = smem + 87040;
    uint8_t* umma_queries8 = reinterpret_cast<uint8_t*>(smem_raw + 164864);
    const int umma_queries8_addr = smem + 164864;
    uint8_t* rescore_keys8 = reinterpret_cast<uint8_t*>(smem_raw + 41984);
    const int rescore_keys8_addr = smem + 41984;
    uint8_t* ws_tile1 = reinterpret_cast<uint8_t*>(smem_raw + 103424);
    const int ws_tile1_addr = smem + 103424;
    uint8_t* ws_tile3 = reinterpret_cast<uint8_t*>(smem_raw + 136192);
    const int ws_tile3_addr = smem + 136192;

    // Mbarrier init (10 pipeline groups, 0 ordered-sequence groups, 29 barriers)
    // Mbarriers at smem_raw[0..232)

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
            // mma_done: 2 barriers, init_count=1
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            // ws_full: 4 barriers, init_count=32
            mbarrier_init(smem + 88, 32);
            mbarrier_init(smem + 96, 32);
            mbarrier_init(smem + 104, 32);
            mbarrier_init(smem + 112, 32);
            // ws_empty: 4 barriers, init_count=1
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            // ws_done: 4 barriers, init_count=1
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            // ws_free: 4 barriers, init_count=256
            mbarrier_init(smem + 184, 256);
            mbarrier_init(smem + 192, 256);
            mbarrier_init(smem + 200, 256);
            mbarrier_init(smem + 208, 256);
            // ws_query: 1 barriers, init_count=1
            mbarrier_init(smem + 216, 1);
            // ws_scored: 1 barriers, init_count=1
            mbarrier_init(smem + 224, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 232);
    if (warp == 0) {
        int _tmem_hold = smem + 232;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_score_acc = taddr;
    const int tmem_score_acc_next = taddr + 128;
    const int tmem_score_acc_ws2 = taddr + 256;
    const int tmem_score_acc_ws3 = taddr + 384;

    // ---- Role: compute ----
    if (warp <= 7) {
        { // compute_main
            if (warp == 0) {
                if (elect_sync()) {
                    {
                        asm volatile("griddepcontrol.wait;" ::: "memory");
                    }
                    if (bid < 70) {
                        mbarrier_arrive_expect_tx(x_full_addr, 49152);
                        cp_async_bulk_gmem2smem(act_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)0 * (unsigned long long)2)), 12288, x_full_addr);
                        cp_async_bulk_gmem2smem(act_addr + 12304, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)6144 * (unsigned long long)2)), 12288, x_full_addr);
                        cp_async_bulk_gmem2smem(act_addr + 24608, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)12288 * (unsigned long long)2)), 12288, x_full_addr);
                        cp_async_bulk_gmem2smem(act_addr + 36912, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(X) + ((unsigned long long)18432 * (unsigned long long)2)), 12288, x_full_addr);
                    }
                }
            }
            {
                asm volatile("setmaxnreg.inc.sync.aligned.u32 208;");
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            int position = CurPos[0];
            if (bid * 256 + tid >= 0 && bid * 256 + tid < 1024 && bid * 256 + tid < ((position + 4 + 64 - 1 >> 6) + 32 - 1) / 32) { asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(BlockTable + ((bid * 256 + tid) * 32)))); }
            int long_context = (int)(position + 4 > 2048);
            unsigned int epoch = 0;
            unsigned int seed_words[4];
            {
                uint32_t _uv4_0_0;
                uint32_t _uv4_0_1;
                uint32_t _uv4_0_2;
                uint32_t _uv4_0_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_uv4_0_0), "=r"(_uv4_0_1), "=r"(_uv4_0_2), "=r"(_uv4_0_3) : "l"((const void*)(SelectState + (264544))) : "memory");
                seed_words[0 + 0] = _uv4_0_0;
                seed_words[0 + 1] = _uv4_0_1;
                seed_words[0 + 2] = _uv4_0_2;
                seed_words[0 + 3] = _uv4_0_3;
            }
            if (bid < 70) {
                float _vec_load_0[8];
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
                        : "=r"(_ldv8_1_0), "=r"(_ldv8_1_1), "=r"(_ldv8_1_2), "=r"(_ldv8_1_3), "=r"(_ldv8_1_4), "=r"(_ldv8_1_5), "=r"(_ldv8_1_6), "=r"(_ldv8_1_7) : "l"((const void*)(GammaX + (tid * 8))) : "memory");
                    _vec_load_0[0 + 0] = __uint_as_float(_ldv8_1_0);
                    _vec_load_0[0 + 1] = __uint_as_float(_ldv8_1_1);
                    _vec_load_0[0 + 2] = __uint_as_float(_ldv8_1_2);
                    _vec_load_0[0 + 3] = __uint_as_float(_ldv8_1_3);
                    _vec_load_0[0 + 4] = __uint_as_float(_ldv8_1_4);
                    _vec_load_0[0 + 5] = __uint_as_float(_ldv8_1_5);
                    _vec_load_0[0 + 6] = __uint_as_float(_ldv8_1_6);
                    _vec_load_0[0 + 7] = __uint_as_float(_ldv8_1_7);
                }
                float _vec_load_1[8];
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
                        : "=r"(_ldv8_2_0), "=r"(_ldv8_2_1), "=r"(_ldv8_2_2), "=r"(_ldv8_2_3), "=r"(_ldv8_2_4), "=r"(_ldv8_2_5), "=r"(_ldv8_2_6), "=r"(_ldv8_2_7) : "l"((const void*)(GammaX + (2048 + tid * 8))) : "memory");
                    _vec_load_1[0 + 0] = __uint_as_float(_ldv8_2_0);
                    _vec_load_1[0 + 1] = __uint_as_float(_ldv8_2_1);
                    _vec_load_1[0 + 2] = __uint_as_float(_ldv8_2_2);
                    _vec_load_1[0 + 3] = __uint_as_float(_ldv8_2_3);
                    _vec_load_1[0 + 4] = __uint_as_float(_ldv8_2_4);
                    _vec_load_1[0 + 5] = __uint_as_float(_ldv8_2_5);
                    _vec_load_1[0 + 6] = __uint_as_float(_ldv8_2_6);
                    _vec_load_1[0 + 7] = __uint_as_float(_ldv8_2_7);
                }
                float _vec_load_2[8];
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
                        : "=r"(_ldv8_3_0), "=r"(_ldv8_3_1), "=r"(_ldv8_3_2), "=r"(_ldv8_3_3), "=r"(_ldv8_3_4), "=r"(_ldv8_3_5), "=r"(_ldv8_3_6), "=r"(_ldv8_3_7) : "l"((const void*)(GammaX + (4096 + tid * 8))) : "memory");
                    _vec_load_2[0 + 0] = __uint_as_float(_ldv8_3_0);
                    _vec_load_2[0 + 1] = __uint_as_float(_ldv8_3_1);
                    _vec_load_2[0 + 2] = __uint_as_float(_ldv8_3_2);
                    _vec_load_2[0 + 3] = __uint_as_float(_ldv8_3_3);
                    _vec_load_2[0 + 4] = __uint_as_float(_ldv8_3_4);
                    _vec_load_2[0 + 5] = __uint_as_float(_ldv8_3_5);
                    _vec_load_2[0 + 6] = __uint_as_float(_ldv8_3_6);
                    _vec_load_2[0 + 7] = __uint_as_float(_ldv8_3_7);
                }
                mbarrier_wait(x_full_addr, 0);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                unsigned int _act_words_reg_0[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_0[_lr] = _smem_ptr[(tid * 8 / 2) + _lr];
                }
                unsigned int _act_words_reg_1[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_1[_lr] = _smem_ptr[((2048 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_2[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_2[_lr] = _smem_ptr[((4096 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_3[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_3[_lr] = _smem_ptr[((6152 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_4[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_4[_lr] = _smem_ptr[((8200 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_5[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_5[_lr] = _smem_ptr[((10248 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_6[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_6[_lr] = _smem_ptr[((12304 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_7[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_7[_lr] = _smem_ptr[((14352 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_8[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_8[_lr] = _smem_ptr[((16400 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_9[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_9[_lr] = _smem_ptr[((18456 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_10[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_10[_lr] = _smem_ptr[((20504 + tid * 8) / 2) + _lr];
                }
                unsigned int _act_words_reg_11[4];
                {
                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++)
                        _act_words_reg_11[_lr] = _smem_ptr[((22552 + tid * 8) / 2) + _lr];
                }
                float values[96];
                float squares[4];
                float inverse[4];
                #pragma unroll
                for (int query = 0; query < 4; query++) {
                    squares[query] = 0.0f;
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
                #pragma unroll
                for (int item = 0; item < 8; item++) {
                    values[item] = _act_words_reg_0_f32[item];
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
                #pragma unroll
                for (int item_1 = 0; item_1 < 8; item_1++) {
                    values[8 + item_1] = _act_words_reg_1_f32[item_1];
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
                #pragma unroll
                for (int item_2 = 0; item_2 < 8; item_2++) {
                    values[16 + item_2] = _act_words_reg_2_f32[item_2];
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
                #pragma unroll
                for (int item_3 = 0; item_3 < 8; item_3++) {
                    values[24 + item_3] = _act_words_reg_3_f32[item_3];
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
                #pragma unroll
                for (int item_4 = 0; item_4 < 8; item_4++) {
                    values[24 + (8 + item_4)] = _act_words_reg_4_f32[item_4];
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
                #pragma unroll
                for (int item_5 = 0; item_5 < 8; item_5++) {
                    values[24 + (16 + item_5)] = _act_words_reg_5_f32[item_5];
                }
                float _act_words_reg_6_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_words_reg_6_f32[_pair * 2])[0]), "=f"((&_act_words_reg_6_f32[_pair * 2])[1])
                        : "r"(_act_words_reg_6[_pair]));
                }
                #pragma unroll
                for (int item_6 = 0; item_6 < 8; item_6++) {
                    values[48 + item_6] = _act_words_reg_6_f32[item_6];
                }
                float _act_words_reg_7_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_words_reg_7_f32[_pair * 2])[0]), "=f"((&_act_words_reg_7_f32[_pair * 2])[1])
                        : "r"(_act_words_reg_7[_pair]));
                }
                #pragma unroll
                for (int item_7 = 0; item_7 < 8; item_7++) {
                    values[48 + (8 + item_7)] = _act_words_reg_7_f32[item_7];
                }
                float _act_words_reg_8_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_words_reg_8_f32[_pair * 2])[0]), "=f"((&_act_words_reg_8_f32[_pair * 2])[1])
                        : "r"(_act_words_reg_8[_pair]));
                }
                #pragma unroll
                for (int item_8 = 0; item_8 < 8; item_8++) {
                    values[48 + (16 + item_8)] = _act_words_reg_8_f32[item_8];
                }
                float _act_words_reg_9_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_words_reg_9_f32[_pair * 2])[0]), "=f"((&_act_words_reg_9_f32[_pair * 2])[1])
                        : "r"(_act_words_reg_9[_pair]));
                }
                #pragma unroll
                for (int item_9 = 0; item_9 < 8; item_9++) {
                    values[72 + item_9] = _act_words_reg_9_f32[item_9];
                }
                float _act_words_reg_10_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_words_reg_10_f32[_pair * 2])[0]), "=f"((&_act_words_reg_10_f32[_pair * 2])[1])
                        : "r"(_act_words_reg_10[_pair]));
                }
                #pragma unroll
                for (int item_10 = 0; item_10 < 8; item_10++) {
                    values[72 + (8 + item_10)] = _act_words_reg_10_f32[item_10];
                }
                float _act_words_reg_11_f32[8];
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        "shl.b32 %0, %2, 16;\n\t"
                        "and.b32 %1, %2, 0xffff0000;\n\t"
                        "}\n"
                        : "=f"((&_act_words_reg_11_f32[_pair * 2])[0]), "=f"((&_act_words_reg_11_f32[_pair * 2])[1])
                        : "r"(_act_words_reg_11[_pair]));
                }
                #pragma unroll
                for (int item_11 = 0; item_11 < 8; item_11++) {
                    values[72 + (16 + item_11)] = _act_words_reg_11_f32[item_11];
                }
                #pragma unroll
                for (int vector = 0; vector < 3; vector++) {
                    #pragma unroll
                    for (int pair = 0; pair < 4; pair++) {
                        #pragma unroll
                        for (int query_1 = 0; query_1 < 4; query_1++) {
                            float _fma_0 = __fmaf_rn(values[query_1 * 24 + (vector * 8 + pair * 2)], values[query_1 * 24 + (vector * 8 + pair * 2)], values[query_1 * 24 + (vector * 8 + pair * 2 + 1)] * values[query_1 * 24 + (vector * 8 + pair * 2 + 1)]);
                            float pair_sum = _fma_0;
                            squares[query_1] = squares[query_1] + pair_sum;
                        }
                    }
                }
                #pragma unroll
                for (int step = 0; step < 5; step++) {
                    #pragma unroll
                    for (int query_2 = 0; query_2 < 4; query_2++) {
                        float _shfl_down_0 = __shfl_down_sync(0xFFFFFFFF, squares[query_2], 16 >> step, 32);
                        squares[query_2] = squares[query_2] + _shfl_down_0;
                    }
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int query_3 = 0; query_3 < 4; query_3++) {
                        scratch[query_3 * 8 + warp] = squares[query_3];
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 4) {
                    float row_total = scratch[tid * 8];
                    #pragma unroll
                    for (int warp_1 = 1; warp_1 < 8; warp_1++) {
                        row_total = row_total + scratch[tid * 8 + warp_1];
                    }
                    float _fdiv_rn_0 = __fdiv_rn(row_total, 6144.0f);
                    float row_mean = _fdiv_rn_0;
                    float _rsqrt_0 = rsqrtf(row_mean + 1e-05f);
                    scratch[32 + tid] = _rsqrt_0;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                #pragma unroll
                for (int query_4 = 0; query_4 < 4; query_4++) {
                    inverse[query_4] = scratch[32 + query_4];
                }
                int column = tid * 8;
                float normalized[32];
                #pragma unroll
                for (int item_12 = 0; item_12 < 8; item_12++) {
                    #pragma unroll
                    for (int query_5 = 0; query_5 < 4; query_5++) {
                        normalized[query_5 * 8 + item_12] = values[query_5 * 24 + item_12] * (_vec_load_0[item_12] * inverse[query_5]);
                    }
                }
                #pragma unroll
                for (int query_6 = 0; query_6 < 4; query_6++) {
                    unsigned int packed[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized + query_6 * 8)[_lp*2 + 0], (normalized + query_6 * 8)[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((query_6 * 6152 + column) * 2)), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                }
                int column_0 = 2048 + tid * 8;
                float normalized_1[32];
                #pragma unroll
                for (int item_13 = 0; item_13 < 8; item_13++) {
                    #pragma unroll
                    for (int query_7 = 0; query_7 < 4; query_7++) {
                        normalized_1[query_7 * 8 + item_13] = values[query_7 * 24 + (8 + item_13)] * (_vec_load_1[item_13] * inverse[query_7]);
                    }
                }
                #pragma unroll
                for (int query_8 = 0; query_8 < 4; query_8++) {
                    unsigned int packed_1[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_1 + query_8 * 8)[_lp*2 + 0], (normalized_1 + query_8 * 8)[_lp*2+1 + 0]));
                        packed_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((query_8 * 6152 + column_0) * 2)), "r"(packed_1[0]), "r"(packed_1[1]), "r"(packed_1[2]), "r"(packed_1[3]) : "memory");
                }
                int column_2 = 4096 + tid * 8;
                float normalized_3[32];
                #pragma unroll
                for (int item_14 = 0; item_14 < 8; item_14++) {
                    #pragma unroll
                    for (int query_9 = 0; query_9 < 4; query_9++) {
                        normalized_3[query_9 * 8 + item_14] = values[query_9 * 24 + (16 + item_14)] * (_vec_load_2[item_14] * inverse[query_9]);
                    }
                }
                #pragma unroll
                for (int query_10 = 0; query_10 < 4; query_10++) {
                    unsigned int packed_2[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_3 + query_10 * 8)[_lp*2 + 0], (normalized_3 + query_10 * 8)[_lp*2+1 + 0]));
                        packed_2[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((query_10 * 6152 + column_2) * 2)), "r"(packed_2[0]), "r"(packed_2[1]), "r"(packed_2[2]), "r"(packed_2[3]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                epoch = epoch_slot[0];
                if (bid < 68) {
                    float accum[8];
                    #pragma unroll
                    for (int m = 0; m < 2; m++) {
                        #pragma unroll
                        for (int item_15 = 0; item_15 < 4; item_15++) {
                            accum[m * 4 + item_15] = 0.0f;
                        }
                    }
                    for (int page = 0; page < 12; page++) {
                        int sequence = page;
                        mbarrier_wait(ring_full_addr + (sequence % 4) * 8, sequence / 4 % 2);
                        if (page == 0) {
                        }
                        if (page == 4) {
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int region = sequence % 4 * 36864;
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
                        int group = lane / 4;
                        int lane_pair = lane % 4;
                        b_even[0] = 0;
                        b_even[1] = 0;
                        if (group < 4) {
                            int kk = k0 + lane_pair * 2;
                            unsigned int _act_words_reg_12[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_12[_lr] = _smem_ptr[(group * 3076 + kk / 2) + _lr];
                            }
                            unsigned int _act_words_reg_13[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_13[_lr] = _smem_ptr[(group * 3076 + kk / 2 + 4) + _lr];
                            }
                            b_even[0] = _act_words_reg_12[0];
                            b_even[1] = _act_words_reg_13[0];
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
                        if (group_0 < 4) {
                            int kk_1 = k0 + 16 + lane_pair_1 * 2;
                            unsigned int _act_words_reg_14[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_14[_lr] = _smem_ptr[(group_0 * 3076 + kk_1 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_15[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_15[_lr] = _smem_ptr[(group_0 * 3076 + kk_1 / 2 + 4) + _lr];
                            }
                            b_odd[0] = _act_words_reg_14[0];
                            b_odd[1] = _act_words_reg_15[0];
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
                        if (group_2 < 4) {
                            int kk_2 = k0 + 32 + lane_pair_3 * 2;
                            unsigned int _act_words_reg_16[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_16[_lr] = _smem_ptr[(group_2 * 3076 + kk_2 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_17[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_17[_lr] = _smem_ptr[(group_2 * 3076 + kk_2 / 2 + 4) + _lr];
                            }
                            b_even[0] = _act_words_reg_16[0];
                            b_even[1] = _act_words_reg_17[0];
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
                        if (group_4 < 4) {
                            int kk_3 = k0 + 48 + lane_pair_5 * 2;
                            unsigned int _act_words_reg_18[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_18[_lr] = _smem_ptr[(group_4 * 3076 + kk_3 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_19[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_19[_lr] = _smem_ptr[(group_4 * 3076 + kk_3 / 2 + 4) + _lr];
                            }
                            b_odd[0] = _act_words_reg_18[0];
                            b_odd[1] = _act_words_reg_19[0];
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
                        if (group_6 < 4) {
                            int kk_4 = k0 + 48 + lane_pair_7 * 2;
                            unsigned int _act_words_reg_20[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_20[_lr] = _smem_ptr[(group_6 * 3076 + kk_4 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_21[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_21[_lr] = _smem_ptr[(group_6 * 3076 + kk_4 / 2 + 4) + _lr];
                            }
                            b_even[0] = _act_words_reg_20[0];
                            b_even[1] = _act_words_reg_21[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                            : "r"(_ring_u32_reg_6[0]), "r"(_ring_u32_reg_6[1]), "r"(_ring_u32_reg_6[2]), "r"(_ring_u32_reg_6[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                            : "r"(_ring_u32_reg_7[0]), "r"(_ring_u32_reg_7[1]), "r"(_ring_u32_reg_7[2]), "r"(_ring_u32_reg_7[3]), "r"(b_odd[0]), "r"(b_odd[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (sequence % 4) * 8);
                    }
                    int group_1 = lane / 4;
                    int lane_pair_2 = lane % 4;
                    if (lane_pair_2 * 2 < 4) {
                        #pragma unroll
                        for (int m_1 = 0; m_1 < 2; m_1++) {
                            int row = m_1 * 16 + group_1;
                            int base = warp * 129 + lane_pair_2 * 2 * 32 + row;
                            scratch[base] = accum[m_1 * 4];
                            scratch[base + 8] = accum[m_1 * 4 + 2];
                            if (lane_pair_2 * 2 + 1 < 4) {
                                scratch[base + 32] = accum[m_1 * 4 + 1];
                                scratch[base + 32 + 8] = accum[m_1 * 4 + 3];
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 128) {
                        float value = scratch[tid];
                        #pragma unroll
                        for (int warp_2 = 1; warp_2 < 8; warp_2++) {
                            value = value + scratch[warp_2 * 129 + tid];
                        }
                        if (bid < 64) {
                            QA[tid / 32 * 2048 + bid * 32 + tid % 32] = value;
                        } else {
                            RawKey[tid / 32 * 128 + (bid - 64) * 32 + tid % 32] = value;
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("fence.release.gpu;" ::: "memory");
                            unsigned int _atomic_old_2 = atomicAdd(Flags + bid, 1);
                        }
                    }
                } else {
                    float accum_1[4];
                    #pragma unroll
                    for (int item_16 = 0; item_16 < 4; item_16++) {
                        accum_1[item_16] = 0.0f;
                    }
                    for (int page_1 = 0; page_1 < 6; page_1++) {
                        mbarrier_wait(ring_full_addr + (page_1 % 4) * 8, page_1 / 4 % 2);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int slot_words_1 = page_1 % 4 * 9216;
                        unsigned int b[2];
                        #pragma unroll
                        for (int frag = 0; frag < 8; frag++) {
                            unsigned int _ring_u32_reg_10[4];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                                #pragma unroll
                                for (int _lr = 0; _lr < 4; _lr++)
                                    _ring_u32_reg_10[_lr] = _smem_ptr[(slot_words_1 + (frag * 8 + warp) * 128 + lane * 4) + _lr];
                            }
                            int group_3 = lane / 4;
                            int lane_pair_4 = lane % 4;
                            b[0] = 0;
                            b[1] = 0;
                            if (group_3 < 4) {
                                int kk_5 = page_1 * 1024 + warp * 128 + frag * 16 + lane_pair_4 * 2;
                                unsigned int _act_words_reg_22[1];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 1; _lr++)
                                        _act_words_reg_22[_lr] = _smem_ptr[(group_3 * 3076 + kk_5 / 2) + _lr];
                                }
                                unsigned int _act_words_reg_23[1];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 1; _lr++)
                                        _act_words_reg_23[_lr] = _smem_ptr[(group_3 * 3076 + kk_5 / 2 + 4) + _lr];
                                }
                                b[0] = _act_words_reg_22[0];
                                b[1] = _act_words_reg_23[0];
                            }
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(accum_1[0]), "+f"(accum_1[1]), "+f"(accum_1[2]), "+f"(accum_1[3])
                                : "r"(_ring_u32_reg_10[0]), "r"(_ring_u32_reg_10[1]), "r"(_ring_u32_reg_10[2]), "r"(_ring_u32_reg_10[3]), "r"(b[0]), "r"(b[1]));
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (page_1 % 4) * 8);
                    }
                    int group_5 = lane / 4;
                    int lane_pair_6 = lane % 4;
                    if (lane_pair_6 * 2 < 4) {
                        #pragma unroll
                        for (int m_2 = 0; m_2 < 1; m_2++) {
                            int row_1 = m_2 * 16 + group_5;
                            int base_1 = warp * 65 + lane_pair_6 * 2 * 16 + row_1;
                            scratch[base_1] = accum_1[m_2 * 4];
                            scratch[base_1 + 8] = accum_1[m_2 * 4 + 2];
                            if (lane_pair_6 * 2 + 1 < 4) {
                                scratch[base_1 + 16] = accum_1[m_2 * 4 + 1];
                                scratch[base_1 + 16 + 8] = accum_1[m_2 * 4 + 3];
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 64) {
                        float value_1 = scratch[tid];
                        #pragma unroll
                        for (int warp_3 = 1; warp_3 < 8; warp_3++) {
                            value_1 = value_1 + scratch[warp_3 * 65 + tid];
                        }
                        HeadWeights[tid / 16 * 32 + (bid - 68) * 16 + tid % 16] = value_1;
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (148 + bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                }
            } else {
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                epoch = epoch_slot[0];
            }
            if (bid < 128) {
                if (long_context != 0) {
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    int wqi_first = 0;
                    if (bid < 68) {
                        wqi_first = 12;
                    }
                    if (bid >= 68 && bid < 70) {
                        wqi_first = 6;
                    }
                    unsigned int raw[16];
                    {
                        const uint4* _vptr_4 = reinterpret_cast<const uint4*>(QA + tid * 8);
                        uint4* _vdst_4 = reinterpret_cast<uint4*>(&raw[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vdst_4[_blk] = _vptr_4[_blk];
                        }
                    }
                    {
                        const uint4* _vptr_5 = reinterpret_cast<const uint4*>(QA + 2048 + tid * 8);
                        uint4* _vdst_5 = reinterpret_cast<uint4*>(&raw[4]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vdst_5[_blk] = _vptr_5[_blk];
                        }
                    }
                    {
                        const uint4* _vptr_6 = reinterpret_cast<const uint4*>(QA + 4096 + tid * 8);
                        uint4* _vdst_6 = reinterpret_cast<uint4*>(&raw[8]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vdst_6[_blk] = _vptr_6[_blk];
                        }
                    }
                    {
                        const uint4* _vptr_7 = reinterpret_cast<const uint4*>(QA + 6144 + tid * 8);
                        uint4* _vdst_7 = reinterpret_cast<uint4*>(&raw[12]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vdst_7[_blk] = _vptr_7[_blk];
                        }
                    }
                    float _vec_load_3[8];
                    {
                        unsigned _ldv8_8_0;
                        unsigned _ldv8_8_1;
                        unsigned _ldv8_8_2;
                        unsigned _ldv8_8_3;
                        unsigned _ldv8_8_4;
                        unsigned _ldv8_8_5;
                        unsigned _ldv8_8_6;
                        unsigned _ldv8_8_7;
                        asm volatile(
                            "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                            : "=r"(_ldv8_8_0), "=r"(_ldv8_8_1), "=r"(_ldv8_8_2), "=r"(_ldv8_8_3), "=r"(_ldv8_8_4), "=r"(_ldv8_8_5), "=r"(_ldv8_8_6), "=r"(_ldv8_8_7) : "l"((const void*)(GammaQ + (tid * 8))) : "memory");
                        _vec_load_3[0 + 0] = __uint_as_float(_ldv8_8_0);
                        _vec_load_3[0 + 1] = __uint_as_float(_ldv8_8_1);
                        _vec_load_3[0 + 2] = __uint_as_float(_ldv8_8_2);
                        _vec_load_3[0 + 3] = __uint_as_float(_ldv8_8_3);
                        _vec_load_3[0 + 4] = __uint_as_float(_ldv8_8_4);
                        _vec_load_3[0 + 5] = __uint_as_float(_ldv8_8_5);
                        _vec_load_3[0 + 6] = __uint_as_float(_ldv8_8_6);
                        _vec_load_3[0 + 7] = __uint_as_float(_ldv8_8_7);
                    }
                    float values_1[32];
                    float squares_1[4];
                    float inverse_1[4];
                    #pragma unroll
                    for (int query_11 = 0; query_11 < 4; query_11++) {
                        squares_1[query_11] = 0.0f;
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
                    for (int item_17 = 0; item_17 < 8; item_17++) {
                        values_1[item_17] = raw_f32[item_17];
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
                    for (int item_18 = 0; item_18 < 8; item_18++) {
                        values_1[8 + item_18] = raw_f32_0[item_18];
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
                    for (int item_19 = 0; item_19 < 8; item_19++) {
                        values_1[16 + item_19] = raw_f32_1[item_19];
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
                            : "r"(raw[12 + _pair]));
                    }
                    #pragma unroll
                    for (int item_20 = 0; item_20 < 8; item_20++) {
                        values_1[24 + item_20] = raw_f32_2[item_20];
                    }
                    #pragma unroll
                    for (int vector_1 = 0; vector_1 < 1; vector_1++) {
                        #pragma unroll
                        for (int pair_1 = 0; pair_1 < 4; pair_1++) {
                            #pragma unroll
                            for (int query_12 = 0; query_12 < 4; query_12++) {
                                float _fma_1 = __fmaf_rn(values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2)], values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2)], values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2 + 1)] * values_1[query_12 * 8 + (vector_1 * 8 + pair_1 * 2 + 1)]);
                                float pair_sum_1 = _fma_1;
                                squares_1[query_12] = squares_1[query_12] + pair_sum_1;
                            }
                        }
                    }
                    #pragma unroll
                    for (int step_1 = 0; step_1 < 5; step_1++) {
                        #pragma unroll
                        for (int query_13 = 0; query_13 < 4; query_13++) {
                            float _shfl_down_1 = __shfl_down_sync(0xFFFFFFFF, squares_1[query_13], 16 >> step_1, 32);
                            squares_1[query_13] = squares_1[query_13] + _shfl_down_1;
                        }
                    }
                    if (lane == 0) {
                        #pragma unroll
                        for (int query_14 = 0; query_14 < 4; query_14++) {
                            scratch[query_14 * 8 + warp] = squares_1[query_14];
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    #pragma unroll
                    for (int query_15 = 0; query_15 < 4; query_15++) {
                        float total = scratch[query_15 * 8];
                        #pragma unroll
                        for (int warp_4 = 1; warp_4 < 8; warp_4++) {
                            total = total + scratch[query_15 * 8 + warp_4];
                        }
                        float _fma_2 = __fmaf_rn(total, 0.00048828125f, 1e-05f);
                        float _rsqrt_1 = rsqrtf(_fma_2);
                        inverse_1[query_15] = _rsqrt_1;
                    }
                    int column_1 = tid * 8;
                    float normalized_2[32];
                    #pragma unroll
                    for (int item_21 = 0; item_21 < 8; item_21++) {
                        #pragma unroll
                        for (int query_16 = 0; query_16 < 4; query_16++) {
                            normalized_2[query_16 * 8 + item_21] = values_1[query_16 * 8 + item_21] * (_vec_load_3[item_21] * inverse_1[query_16]);
                        }
                    }
                    #pragma unroll
                    for (int query_17 = 0; query_17 < 4; query_17++) {
                        unsigned int packed_3[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 4; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((normalized_2 + query_17 * 8)[_lp*2 + 0], (normalized_2 + query_17 * 8)[_lp*2+1 + 0]));
                            packed_3[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(act_addr + (unsigned int)((query_17 * 2056 + column_1) * 2)), "r"(packed_3[0]), "r"(packed_3[1]), "r"(packed_3[2]), "r"(packed_3[3]) : "memory");
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    float accum_2[8];
                    #pragma unroll
                    for (int m_3 = 0; m_3 < 2; m_3++) {
                        #pragma unroll
                        for (int item_22 = 0; item_22 < 4; item_22++) {
                            accum_2[m_3 * 4 + item_22] = 0.0f;
                        }
                    }
                    for (int page_2 = 0; page_2 < 4; page_2++) {
                        int sequence_1 = wqi_first + page_2;
                        mbarrier_wait(ring_full_addr + (sequence_1 % 4) * 8, sequence_1 / 4 % 2);
                        if (page_2 == 0) {
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int region_1 = sequence_1 % 4 * 36864;
                        int slot_words_2 = region_1 / 4;
                        unsigned int b_even_1[2];
                        unsigned int b_odd_1[2];
                        int k0_1 = page_2 * 512 + warp * 64;
                        unsigned int _ring_u32_reg_11[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_11[_lr] = _smem_ptr[(slot_words_2 + warp * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_12[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_12[_lr] = _smem_ptr[(slot_words_2 + (32 + warp) * 128 + lane * 4) + _lr];
                        }
                        int group_7 = lane / 4;
                        int lane_pair_8 = lane % 4;
                        b_even_1[0] = 0;
                        b_even_1[1] = 0;
                        if (group_7 < 4) {
                            int kk_6 = k0_1 + lane_pair_8 * 2;
                            unsigned int _act_words_reg_24[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_24[_lr] = _smem_ptr[(group_7 * 1028 + kk_6 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_25[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_25[_lr] = _smem_ptr[(group_7 * 1028 + kk_6 / 2 + 4) + _lr];
                            }
                            b_even_1[0] = _act_words_reg_24[0];
                            b_even_1[1] = _act_words_reg_25[0];
                        }
                        unsigned int _ring_u32_reg_13[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_13[_lr] = _smem_ptr[(slot_words_2 + (8 + warp) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_14[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_14[_lr] = _smem_ptr[(slot_words_2 + (40 + warp) * 128 + lane * 4) + _lr];
                        }
                        int group_0_1 = lane / 4;
                        int lane_pair_1_1 = lane % 4;
                        b_odd_1[0] = 0;
                        b_odd_1[1] = 0;
                        if (group_0_1 < 4) {
                            int kk_7 = k0_1 + 16 + lane_pair_1_1 * 2;
                            unsigned int _act_words_reg_26[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_26[_lr] = _smem_ptr[(group_0_1 * 1028 + kk_7 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_27[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_27[_lr] = _smem_ptr[(group_0_1 * 1028 + kk_7 / 2 + 4) + _lr];
                            }
                            b_odd_1[0] = _act_words_reg_26[0];
                            b_odd_1[1] = _act_words_reg_27[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_11[0]), "r"(_ring_u32_reg_11[1]), "r"(_ring_u32_reg_11[2]), "r"(_ring_u32_reg_11[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_12[0]), "r"(_ring_u32_reg_12[1]), "r"(_ring_u32_reg_12[2]), "r"(_ring_u32_reg_12[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                        unsigned int _ring_u32_reg_15[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_15[_lr] = _smem_ptr[(slot_words_2 + (16 + warp) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_16[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_16[_lr] = _smem_ptr[(slot_words_2 + (48 + warp) * 128 + lane * 4) + _lr];
                        }
                        int group_2_1 = lane / 4;
                        int lane_pair_3_1 = lane % 4;
                        b_even_1[0] = 0;
                        b_even_1[1] = 0;
                        if (group_2_1 < 4) {
                            int kk_8 = k0_1 + 32 + lane_pair_3_1 * 2;
                            unsigned int _act_words_reg_28[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_28[_lr] = _smem_ptr[(group_2_1 * 1028 + kk_8 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_29[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_29[_lr] = _smem_ptr[(group_2_1 * 1028 + kk_8 / 2 + 4) + _lr];
                            }
                            b_even_1[0] = _act_words_reg_28[0];
                            b_even_1[1] = _act_words_reg_29[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_13[0]), "r"(_ring_u32_reg_13[1]), "r"(_ring_u32_reg_13[2]), "r"(_ring_u32_reg_13[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_14[0]), "r"(_ring_u32_reg_14[1]), "r"(_ring_u32_reg_14[2]), "r"(_ring_u32_reg_14[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                        unsigned int _ring_u32_reg_17[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_17[_lr] = _smem_ptr[(slot_words_2 + (24 + warp) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_18[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_18[_lr] = _smem_ptr[(slot_words_2 + (56 + warp) * 128 + lane * 4) + _lr];
                        }
                        int group_4_1 = lane / 4;
                        int lane_pair_5_1 = lane % 4;
                        b_odd_1[0] = 0;
                        b_odd_1[1] = 0;
                        if (group_4_1 < 4) {
                            int kk_9 = k0_1 + 48 + lane_pair_5_1 * 2;
                            unsigned int _act_words_reg_30[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_30[_lr] = _smem_ptr[(group_4_1 * 1028 + kk_9 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_31[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_31[_lr] = _smem_ptr[(group_4_1 * 1028 + kk_9 / 2 + 4) + _lr];
                            }
                            b_odd_1[0] = _act_words_reg_30[0];
                            b_odd_1[1] = _act_words_reg_31[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_15[0]), "r"(_ring_u32_reg_15[1]), "r"(_ring_u32_reg_15[2]), "r"(_ring_u32_reg_15[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_16[0]), "r"(_ring_u32_reg_16[1]), "r"(_ring_u32_reg_16[2]), "r"(_ring_u32_reg_16[3]), "r"(b_even_1[0]), "r"(b_even_1[1]));
                        unsigned int _ring_u32_reg_19[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_19[_lr] = _smem_ptr[(slot_words_2 + (24 + warp) * 128 + lane * 4) + _lr];
                        }
                        unsigned int _ring_u32_reg_20[4];
                        {
                            const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(ring_u32);
                            #pragma unroll
                            for (int _lr = 0; _lr < 4; _lr++)
                                _ring_u32_reg_20[_lr] = _smem_ptr[(slot_words_2 + (56 + warp) * 128 + lane * 4) + _lr];
                        }
                        int group_6_1 = lane / 4;
                        int lane_pair_7_1 = lane % 4;
                        b_even_1[0] = 0;
                        b_even_1[1] = 0;
                        if (group_6_1 < 4) {
                            int kk_10 = k0_1 + 48 + lane_pair_7_1 * 2;
                            unsigned int _act_words_reg_32[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_32[_lr] = _smem_ptr[(group_6_1 * 1028 + kk_10 / 2) + _lr];
                            }
                            unsigned int _act_words_reg_33[1];
                            {
                                const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(act_words);
                                #pragma unroll
                                for (int _lr = 0; _lr < 1; _lr++)
                                    _act_words_reg_33[_lr] = _smem_ptr[(group_6_1 * 1028 + kk_10 / 2 + 4) + _lr];
                            }
                            b_even_1[0] = _act_words_reg_32[0];
                            b_even_1[1] = _act_words_reg_33[0];
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[0]), "+f"(accum_2[1]), "+f"(accum_2[2]), "+f"(accum_2[3])
                            : "r"(_ring_u32_reg_17[0]), "r"(_ring_u32_reg_17[1]), "r"(_ring_u32_reg_17[2]), "r"(_ring_u32_reg_17[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(accum_2[4]), "+f"(accum_2[(4) + 1]), "+f"(accum_2[(4) + 2]), "+f"(accum_2[(4) + 3])
                            : "r"(_ring_u32_reg_18[0]), "r"(_ring_u32_reg_18[1]), "r"(_ring_u32_reg_18[2]), "r"(_ring_u32_reg_18[3]), "r"(b_odd_1[0]), "r"(b_odd_1[1]));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(ring_empty_addr + (sequence_1 % 4) * 8);
                    }
                    int group_8 = lane / 4;
                    int lane_pair_9 = lane % 4;
                    if (lane_pair_9 * 2 < 4) {
                        #pragma unroll
                        for (int m_4 = 0; m_4 < 2; m_4++) {
                            int row_2 = m_4 * 16 + group_8;
                            int base_2 = warp * 129 + lane_pair_9 * 2 * 32 + row_2;
                            scratch[base_2] = accum_2[m_4 * 4];
                            scratch[base_2 + 8] = accum_2[m_4 * 4 + 2];
                            if (lane_pair_9 * 2 + 1 < 4) {
                                scratch[base_2 + 32] = accum_2[m_4 * 4 + 1];
                                scratch[base_2 + 32 + 8] = accum_2[m_4 * 4 + 3];
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 128) {
                        float value_2 = scratch[tid];
                        #pragma unroll
                        for (int warp_5 = 1; warp_5 < 8; warp_5++) {
                            value_2 = value_2 + scratch[warp_5 * 129 + tid];
                        }
                        RawQuery[tid / 32 * 4096 + bid * 32 + tid % 32] = value_2;
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (444 + bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            if (bid >= 128 && bid < 132) {
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp == 0) {
                    int lane_0 = lane % 16;
                    float value_3[8];
                    #pragma unroll
                    for (int item_23 = 0; item_23 < 8; item_23++) {
                        value_3[item_23] = 0.0f;
                    }
                    if (lane < 16) {
                        float _vec_load_4[8];
                        {
                            const uint4* _vptr_9 = reinterpret_cast<const uint4*>(RawKey + (bid - 128) * 128 + lane_0 * 8);
                            uint4 _vld_9[1];
                            #pragma unroll
                            for (int _blk = 0; _blk < 1; _blk++) {
                                _vld_9[_blk] = _vptr_9[_blk];
                                uint32_t* _vpairs_9 = reinterpret_cast<uint32_t*>(&_vld_9[_blk]);
                                #pragma unroll
                                for (int _pair = 0; _pair < 4; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        "shl.b32 %0, %2, 16;\n\t"
                                        "and.b32 %1, %2, 0xffff0000;\n\t"
                                        "}\n"
                                        : "=f"((&_vec_load_4[0 + _blk * 8 + _pair * 2])[0]), "=f"((&_vec_load_4[0 + _blk * 8 + _pair * 2])[1])
                                        : "r"(_vpairs_9[_pair]));
                                }
                            }
                        }
                        #pragma unroll
                        for (int item_24 = 0; item_24 < 8; item_24++) {
                            value_3[item_24] = _vec_load_4[item_24];
                        }
                    }
                    float total_1 = 0.0f;
                    #pragma unroll
                    for (int item_25 = 0; item_25 < 8; item_25++) {
                        total_1 = total_1 + value_3[item_25];
                    }
                    #pragma unroll
                    for (int step_2 = 0; step_2 < 4; step_2++) {
                        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, total_1, 1 << step_2);
                        total_1 = total_1 + _shfl_xor_0;
                    }
                    float centered[8];
                    #pragma unroll
                    for (int item_26 = 0; item_26 < 8; item_26++) {
                        float _fma_3 = __fmaf_rn(total_1, -0.0078125f, value_3[item_26]);
                        centered[item_26] = _fma_3;
                    }
                    float squares_2 = 0.0f;
                    #pragma unroll
                    for (int item_27 = 0; item_27 < 8; item_27++) {
                        float _fma_4 = __fmaf_rn(centered[item_27], centered[item_27], squares_2);
                        squares_2 = _fma_4;
                    }
                    #pragma unroll
                    for (int step_3 = 0; step_3 < 4; step_3++) {
                        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, squares_2, 1 << step_3);
                        squares_2 = squares_2 + _shfl_xor_1;
                    }
                    float _fma_5 = __fmaf_rn(squares_2, 0.0078125f, 1e-06f);
                    float _rsqrt_2 = rsqrtf(_fma_5);
                    float inverse_2 = _rsqrt_2;
                    float _vec_load_5[8];
                    {
                        unsigned _ldv8_10_0;
                        unsigned _ldv8_10_1;
                        unsigned _ldv8_10_2;
                        unsigned _ldv8_10_3;
                        unsigned _ldv8_10_4;
                        unsigned _ldv8_10_5;
                        unsigned _ldv8_10_6;
                        unsigned _ldv8_10_7;
                        asm volatile(
                            "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                            : "=r"(_ldv8_10_0), "=r"(_ldv8_10_1), "=r"(_ldv8_10_2), "=r"(_ldv8_10_3), "=r"(_ldv8_10_4), "=r"(_ldv8_10_5), "=r"(_ldv8_10_6), "=r"(_ldv8_10_7) : "l"((const void*)(KeyGamma + (lane_0 * 8))) : "memory");
                        _vec_load_5[0 + 0] = __uint_as_float(_ldv8_10_0);
                        _vec_load_5[0 + 1] = __uint_as_float(_ldv8_10_1);
                        _vec_load_5[0 + 2] = __uint_as_float(_ldv8_10_2);
                        _vec_load_5[0 + 3] = __uint_as_float(_ldv8_10_3);
                        _vec_load_5[0 + 4] = __uint_as_float(_ldv8_10_4);
                        _vec_load_5[0 + 5] = __uint_as_float(_ldv8_10_5);
                        _vec_load_5[0 + 6] = __uint_as_float(_ldv8_10_6);
                        _vec_load_5[0 + 7] = __uint_as_float(_ldv8_10_7);
                    }
                    float _vec_load_6[8];
                    {
                        unsigned _ldv8_11_0;
                        unsigned _ldv8_11_1;
                        unsigned _ldv8_11_2;
                        unsigned _ldv8_11_3;
                        unsigned _ldv8_11_4;
                        unsigned _ldv8_11_5;
                        unsigned _ldv8_11_6;
                        unsigned _ldv8_11_7;
                        asm volatile(
                            "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                            : "=r"(_ldv8_11_0), "=r"(_ldv8_11_1), "=r"(_ldv8_11_2), "=r"(_ldv8_11_3), "=r"(_ldv8_11_4), "=r"(_ldv8_11_5), "=r"(_ldv8_11_6), "=r"(_ldv8_11_7) : "l"((const void*)(KeyBias + (lane_0 * 8))) : "memory");
                        _vec_load_6[0 + 0] = __uint_as_float(_ldv8_11_0);
                        _vec_load_6[0 + 1] = __uint_as_float(_ldv8_11_1);
                        _vec_load_6[0 + 2] = __uint_as_float(_ldv8_11_2);
                        _vec_load_6[0 + 3] = __uint_as_float(_ldv8_11_3);
                        _vec_load_6[0 + 4] = __uint_as_float(_ldv8_11_4);
                        _vec_load_6[0 + 5] = __uint_as_float(_ldv8_11_5);
                        _vec_load_6[0 + 6] = __uint_as_float(_ldv8_11_6);
                        _vec_load_6[0 + 7] = __uint_as_float(_ldv8_11_7);
                    }
                    float affine[8];
                    #pragma unroll
                    for (int item_28 = 0; item_28 < 8; item_28++) {
                        float _fma_6 = __fmaf_rn(_vec_load_5[item_28], centered[item_28] * inverse_2, _vec_load_6[item_28]);
                        affine[item_28] = _fma_6;
                    }
                    #pragma unroll
                    for (int item_29 = 0; item_29 < 8; item_29++) {
                        affine[item_29] = (float)(__nv_bfloat16)affine[item_29];
                    }
                    int lane_1 = lane % 16;
                    if (lane < 8) {
                        #pragma unroll
                        for (int pair_2 = 0; pair_2 < 4; pair_2++) {
                            int angle = (bid - 128) * 64 + (lane_1 * 4 + pair_2) * 2;
                            float cosine = Freq[angle];
                            float sine = Freq[angle + 1];
                            float even = affine[2 * pair_2];
                            float odd = affine[2 * pair_2 + 1];
                            float _fma_7 = __fmaf_rn(even, cosine, -(odd * sine));
                            affine[2 * pair_2] = _fma_7;
                            float _fma_8 = __fmaf_rn(even, sine, odd * cosine);
                            affine[2 * pair_2 + 1] = _fma_8;
                        }
                    }
                    #pragma unroll
                    for (int item_30 = 0; item_30 < 8; item_30++) {
                        affine[item_30] = (float)(__nv_bfloat16)affine[item_30];
                    }
                    float amax = 0.0f;
                    #pragma unroll
                    for (int item_31 = 0; item_31 < 8; item_31++) {
                        float _fabs_0 = fabsf(affine[item_31]);
                        float _max_0 = max_noftz(amax, _fabs_0);
                        amax = _max_0;
                    }
                    #pragma unroll
                    for (int step_4 = 0; step_4 < 4; step_4++) {
                        float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, amax, 1 << step_4);
                        float _max_1 = max_noftz(amax, _shfl_xor_2);
                        amax = _max_1;
                    }
                    float key_amax = amax;
                    float _max_2 = max_noftz(key_amax, 0.0001f);
                    float _fdiv_rn_1 = __fdiv_rn(_max_2, 448.0f);
                    unsigned int bits = __as_u32(_fdiv_rn_1);
                    unsigned int exponent = (bits >> 23) + (unsigned int)((bits & 8388607) != 0);
                    float scaled[8];
                    #pragma unroll
                    for (int item_32 = 0; item_32 < 8; item_32++) {
                        scaled[item_32] = affine[item_32] * __uint_as_float(254 - exponent << 23);
                    }
                    unsigned int key_fp8[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(scaled[0]), "f"(scaled[1]),
                                               "f"(scaled[2]), "f"(scaled[3]));
                        key_fp8[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(scaled[4]), "f"(scaled[5]),
                                               "f"(scaled[6]), "f"(scaled[7]));
                        key_fp8[1] = _packed;
                    }
                    int row_3 = CurPos[0] + (bid - 128);
                    if (lane < 16) {
                        reinterpret_cast<unsigned int*>(IndexKeyCache + ((long long)BlockTable[row_3 >> 6] * 4224 + (long long)(row_3 % 64 * 64 + lane_0 * 4)))[0] = key_fp8[0];
                        reinterpret_cast<unsigned int*>(IndexKeyCache + ((long long)BlockTable[row_3 >> 6] * 4224 + (long long)(row_3 % 64 * 64 + lane_0 * 4)))[1] = key_fp8[1];
                    }
                    if (lane == 0) {
                        unsigned int key_scale_byte = __as_u32(__uint_as_float(exponent << 23)) >> 23;
                        reinterpret_cast<float*>(IndexKeyCache + ((long long)BlockTable[row_3 >> 6] * 4224 + (long long)(row_3 % 64 * 2 + 4096)))[0] = __uint_as_float(key_scale_byte | key_scale_byte << 8 | key_scale_byte << 16 | key_scale_byte << 24);
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (296 + bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            if (bid < 128) {
                if (warp == 0) {
                    if (elect_sync()) {
                        unsigned int _atomic_old_3 = atomicAdd(Flags + (592 + bid), 1);
                    }
                }
            }
            if (bid < 144) {
                int parity = (int)(epoch % 2);
                if (long_context != 0) {
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    int first_live = ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128);
                    if (first_live > 73728) {
                        int paged_tile_rows0 = BlockTable[(bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6] * 66 - ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6 << 6);
                        int paged_tile_rows1 = BlockTable[((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6) + 1] * 66 - (((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6) + 1 << 6);
                        int base_3 = umma_keys_addr - 32768;
                        #pragma unroll
                        for (int part = 0; part < 4; part++) {
                            int chunk = tid + part * 256;
                            int row_4 = chunk / 8;
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global.L2::cache_hint [%1], [%2], 16, %3;\n\t"
                                "}"
                                :: "r"((first_live > bid * 128 + row_4) ? 1 : 0), "r"(base_3 + row_4 * 128 + (chunk % 8 ^ row_4 % 8) * 16), "l"(IndexKeyCache + ((unsigned long long)(chunk % 8 * 8) + (unsigned long long)(unsigned int)(((((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + row_4 & 64) == 0) ? paged_tile_rows0 : paged_tile_rows1) + ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + row_4)) * 64)), "l"(0x12F0000000000000ULL));
                        }
                        if (tid < 32) {
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                "}"
                                :: "r"((first_live > bid * 128 + tid * 4) ? 1 : 0), "r"(key_scales_addr + (unsigned int)(tid * 4 * 4)), "l"(IndexKeyCache + ((long long)(((((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4 & 64) == 0) ? paged_tile_rows0 : paged_tile_rows1) + ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4) - ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4 & 63)) * 64 + (long long)(4096 + ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4 & 63) * 2))));
                        }
                        asm volatile("cp.async.commit_group;");
                    } else {
                        int paged_tile_rows0_1 = BlockTable[(bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6] * 66 - ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6 << 6);
                        int paged_tile_rows1_1 = BlockTable[((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6) + 1] * 66 - (((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 >> 6) + 1 << 6);
                        int base_4 = umma_keys_addr;
                        #pragma unroll
                        for (int part_1 = 0; part_1 < 4; part_1++) {
                            int chunk_1 = tid + part_1 * 256;
                            int row_5 = chunk_1 / 8;
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global.L2::cache_hint [%1], [%2], 16, %3;\n\t"
                                "}"
                                :: "r"((first_live > bid * 128 + row_5) ? 1 : 0), "r"(base_4 + row_5 * 128 + (chunk_1 % 8 ^ row_5 % 8) * 16), "l"(IndexKeyCache + ((unsigned long long)(chunk_1 % 8 * 8) + (unsigned long long)(unsigned int)(((((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + row_5 & 64) == 0) ? paged_tile_rows0_1 : paged_tile_rows1_1) + ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + row_5)) * 64)), "l"(0x12F0000000000000ULL));
                        }
                        if (tid < 32) {
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                "}"
                                :: "r"((first_live > bid * 128 + tid * 4) ? 1 : 0), "r"(key_scales_addr + (unsigned int)((256 + tid * 4) * 4)), "l"(IndexKeyCache + ((long long)(((((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4 & 64) == 0) ? paged_tile_rows0_1 : paged_tile_rows1_1) + ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4) - ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4 & 63)) * 64 + (long long)(4096 + ((bid * 128 / 128 * 3 + 1) * 128 + bid * 128 % 128 + tid * 4 & 63) * 2))));
                        }
                        asm volatile("cp.async.commit_group;");
                    }
                    if (tid < 4) {
                        unsigned int values_2[4];
                        unsigned int want = 0;
                        #pragma unroll
                        for (int row_6 = 0; row_6 < 4; row_6++) {
                            unsigned int word = seed_words[row_6];
                            want = want | word & 1;
                            values_2[row_6] = word & 4294967294u;
                        }
                        unsigned int word_1[1];
                        {
                            uint32_t _scalar_bits_12;
                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                : "=r"(_scalar_bits_12) : "l"((const void*)(SelectState + (264544))) : "memory");
                            word_1[0] = (unsigned int)_scalar_bits_12;
                        }
                        unsigned int only_word = word_1[0];
                        want = only_word & 1;
                        values_2[0] = only_word & 4294967294u;
                        #pragma unroll
                        for (int row_7 = 1; row_7 < 4; row_7++) {
                            values_2[row_7] = 0;
                        }
                        #pragma unroll
                        for (int outer = 0; outer < 4; outer++) {
                            #pragma unroll
                            for (int inner = 0; inner < 3 - outer; inner++) {
                                unsigned int _max_3 = ((values_2[inner]) > (values_2[inner + 1]) ? (values_2[inner]) : (values_2[inner + 1]));
                                unsigned int high = _max_3;
                                unsigned int _min_6 = ((values_2[inner]) < (values_2[inner + 1]) ? (values_2[inner]) : (values_2[inner + 1]));
                                unsigned int low = _min_6;
                                values_2[inner] = high;
                                values_2[inner + 1] = low;
                            }
                        }
                        int known = 0;
                        #pragma unroll
                        for (int row_8 = 0; row_8 < 4; row_8++) {
                            known = known + (int)(values_2[row_8] != 0);
                        }
                        unsigned int seed = values_2[0];
                        #pragma unroll
                        for (int count = 2; count < 5; count++) {
                            if (known == count) {
                                seed = (values_2[(count - 1) / 2] >> 1) + (values_2[count / 2] >> 1);
                            }
                        }
                        if (seed > 4194304) {
                            seed = seed - 4194304;
                        }
                        if (want == 0) {
                            seed = 0;
                        }
                        unsigned int seed_0 = seed;
                        if (bid == 0 && tid == 0) {
                            SelectState[264564] = seed_0;
                        }
                        int first = 0;
                        int shift = 20;
                        if (seed_0 != 0) {
                            shift = 15;
                            int centred = (int)(seed_0 >> 15) - 2048;
                            int _max_4 = ((centred / 32 * 32) > (0) ? (centred / 32 * 32) : (0));
                            int _min_7 = ((_max_4) < (126976) ? (_max_4) : (126976));
                            first = _min_7;
                        }
                        coarse_scan[tid] = first;
                        coarse_scan[4 + tid] = shift;
                    }
                    int quad = tid - 224;
                    unsigned int hoist_quad[2];
                    hoist_quad[0] = 0;
                    hoist_quad[1] = 0;
                    if (quad >= 0) {
                        {
                            uint2 _vld_13;
                            asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                : "=r"(_vld_13.x), "=r"(_vld_13.y) : "l"((const void*)(HeadWeights + quad * 4)) : "memory");
                            uint2* _vdst_13 = reinterpret_cast<uint2*>(&hoist_quad[0]);
                            *_vdst_13 = _vld_13;
                        }
                    }
                    #pragma unroll
                    for (int part_2 = 0; part_2 < 64; part_2++) {
                        coarse[part_2 * 256 + tid] = 0;
                    }
                    #pragma unroll
                    for (int part_3 = 0; part_3 < 2; part_3++) {
                        group_counts[part_3 * 256 + tid] = 0;
                    }
                    float hoist_freq[8];
                    #pragma unroll
                    for (int item_33 = 0; item_33 < 8; item_33++) {
                        hoist_freq[item_33] = Freq[tid % 8 * 8 + item_33];
                    }
                    float hoist_freq_0[8];
                    #pragma unroll
                    for (int item_34 = 0; item_34 < 8; item_34++) {
                        hoist_freq_0[item_34] = Freq[64 + tid % 8 * 8 + item_34];
                    }
                    float hoist_freq_1[8];
                    #pragma unroll
                    for (int item_35 = 0; item_35 < 8; item_35++) {
                        hoist_freq_1[item_35] = Freq[128 + tid % 8 * 8 + item_35];
                    }
                    float hoist_freq_2[8];
                    #pragma unroll
                    for (int item_36 = 0; item_36 < 8; item_36++) {
                        hoist_freq_2[item_36] = Freq[192 + tid % 8 * 8 + item_36];
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    int chunk_2 = tid;
                    unsigned int words[4];
                    {
                        const uint4* _vptr_14 = reinterpret_cast<const uint4*>(RawQuery + chunk_2 / 16 * 128 + chunk_2 % 16 * 8);
                        uint4* _vdst_14 = reinterpret_cast<uint4*>(&words[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_14[_blk].x), "=r"(_vdst_14[_blk].y), "=r"(_vdst_14[_blk].z), "=r"(_vdst_14[_blk].w) : "l"((const void*)(_vptr_14 + _blk)) : "memory");
                        }
                    }
                    int chunk_3 = tid + 256;
                    unsigned int words_4[4];
                    {
                        const uint4* _vptr_15 = reinterpret_cast<const uint4*>(RawQuery + chunk_3 / 16 * 128 + chunk_3 % 16 * 8);
                        uint4* _vdst_15 = reinterpret_cast<uint4*>(&words_4[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_15[_blk].x), "=r"(_vdst_15[_blk].y), "=r"(_vdst_15[_blk].z), "=r"(_vdst_15[_blk].w) : "l"((const void*)(_vptr_15 + _blk)) : "memory");
                        }
                    }
                    int chunk_5 = tid + 512;
                    unsigned int words_6[4];
                    {
                        const uint4* _vptr_16 = reinterpret_cast<const uint4*>(RawQuery + chunk_5 / 16 * 128 + chunk_5 % 16 * 8);
                        uint4* _vdst_16 = reinterpret_cast<uint4*>(&words_6[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_16[_blk].x), "=r"(_vdst_16[_blk].y), "=r"(_vdst_16[_blk].z), "=r"(_vdst_16[_blk].w) : "l"((const void*)(_vptr_16 + _blk)) : "memory");
                        }
                    }
                    int chunk_7 = tid + 768;
                    unsigned int words_8[4];
                    {
                        const uint4* _vptr_17 = reinterpret_cast<const uint4*>(RawQuery + chunk_7 / 16 * 128 + chunk_7 % 16 * 8);
                        uint4* _vdst_17 = reinterpret_cast<uint4*>(&words_8[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_17[_blk].x), "=r"(_vdst_17[_blk].y), "=r"(_vdst_17[_blk].z), "=r"(_vdst_17[_blk].w) : "l"((const void*)(_vptr_17 + _blk)) : "memory");
                        }
                    }
                    int chunk_9 = tid + 1024;
                    unsigned int words_10[4];
                    {
                        const uint4* _vptr_18 = reinterpret_cast<const uint4*>(RawQuery + chunk_9 / 16 * 128 + chunk_9 % 16 * 8);
                        uint4* _vdst_18 = reinterpret_cast<uint4*>(&words_10[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_18[_blk].x), "=r"(_vdst_18[_blk].y), "=r"(_vdst_18[_blk].z), "=r"(_vdst_18[_blk].w) : "l"((const void*)(_vptr_18 + _blk)) : "memory");
                        }
                    }
                    int chunk_11 = tid + 1280;
                    unsigned int words_12[4];
                    {
                        const uint4* _vptr_19 = reinterpret_cast<const uint4*>(RawQuery + chunk_11 / 16 * 128 + chunk_11 % 16 * 8);
                        uint4* _vdst_19 = reinterpret_cast<uint4*>(&words_12[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_19[_blk].x), "=r"(_vdst_19[_blk].y), "=r"(_vdst_19[_blk].z), "=r"(_vdst_19[_blk].w) : "l"((const void*)(_vptr_19 + _blk)) : "memory");
                        }
                    }
                    int chunk_13 = tid + 1536;
                    unsigned int words_14[4];
                    {
                        const uint4* _vptr_20 = reinterpret_cast<const uint4*>(RawQuery + chunk_13 / 16 * 128 + chunk_13 % 16 * 8);
                        uint4* _vdst_20 = reinterpret_cast<uint4*>(&words_14[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_20[_blk].x), "=r"(_vdst_20[_blk].y), "=r"(_vdst_20[_blk].z), "=r"(_vdst_20[_blk].w) : "l"((const void*)(_vptr_20 + _blk)) : "memory");
                        }
                    }
                    int chunk_15 = tid + 1792;
                    unsigned int words_16[4];
                    {
                        const uint4* _vptr_21 = reinterpret_cast<const uint4*>(RawQuery + chunk_15 / 16 * 128 + chunk_15 % 16 * 8);
                        uint4* _vdst_21 = reinterpret_cast<uint4*>(&words_16[0]);
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_vdst_21[_blk].x), "=r"(_vdst_21[_blk].y), "=r"(_vdst_21[_blk].z), "=r"(_vdst_21[_blk].w) : "l"((const void*)(_vptr_21 + _blk)) : "memory");
                        }
                    }
                    int weight_quad = tid - 224;
                    if (weight_quad >= 0) {
                        float hoist_quad_f32[4];
                        #pragma unroll
                        for (int _pair = 0; _pair < 2; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&hoist_quad_f32[_pair * 2])[0]), "=f"((&hoist_quad_f32[_pair * 2])[1])
                                : "r"(hoist_quad[_pair]));
                        }
                        #pragma unroll
                        for (int item_37 = 0; item_37 < 4; item_37++) {
                            head_weight[weight_quad * 4 + item_37] = hoist_quad_f32[item_37];
                        }
                    }
                    int chunk_17 = tid;
                    float words_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_f32[_pair * 2])[0]), "=f"((&words_f32[_pair * 2])[1])
                            : "r"(words[_pair]));
                    }
                    float roped[8];
                    #pragma unroll
                    for (int pair_3 = 0; pair_3 < 4; pair_3++) {
                        float rope_even = words_f32[2 * pair_3];
                        float rope_odd = words_f32[2 * pair_3 + 1];
                        float rope_cos = hoist_freq[2 * pair_3];
                        float rope_sin = hoist_freq[2 * pair_3 + 1];
                        float _fma_9 = __fmaf_rn(rope_even, rope_cos, -(rope_odd * rope_sin));
                        roped[2 * pair_3] = _fma_9;
                        float _fma_10 = __fmaf_rn(rope_even, rope_sin, rope_odd * rope_cos);
                        roped[2 * pair_3 + 1] = _fma_10;
                    }
                    unsigned int roped_words[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped[_lp*2 + 0], roped[_lp*2+1 + 0]));
                        roped_words[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_38 = 0; item_38 < 4; item_38++) {
                            words[item_38] = roped_words[item_38];
                        }
                    }
                    float words_f32_18[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_f32_18[_pair * 2])[0]), "=f"((&words_f32_18[_pair * 2])[1])
                            : "r"(words[_pair]));
                    }
                    if (tid / 16 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_f32_18[0 + 0], words_f32_18[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_f32_18[0 + 2], words_f32_18[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_f32_18[0 + 4], words_f32_18[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_f32_18[0 + 6], words_f32_18[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_17 / 16 * 128 + chunk_17 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_f32_19[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_f32_19[_pair * 2])[0]), "=f"((&words_f32_19[_pair * 2])[1])
                            : "r"(words[_pair]));
                    }
                    float amax_1 = 0.0f;
                    #pragma unroll
                    for (int item_39 = 0; item_39 < 8; item_39++) {
                        float _fabs_1 = fabsf(words_f32_19[item_39]);
                        float _max_5 = max_noftz(amax_1, _fabs_1);
                        amax_1 = _max_5;
                    }
                    #pragma unroll
                    for (int step_5 = 0; step_5 < 4; step_5++) {
                        float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, amax_1, 1 << step_5);
                        float _max_6 = max_noftz(amax_1, _shfl_xor_3);
                        amax_1 = _max_6;
                    }
                    float query_amax = amax_1;
                    float _max_7 = max_noftz(query_amax, 1e-10f);
                    unsigned int bits_1 = __as_u32(_max_7 * 0.002232142857142857f);
                    unsigned int exponent_1 = (bits_1 >> 23) + (unsigned int)((bits_1 & 8388607) != 0);
                    float query_scaled[8];
                    #pragma unroll
                    for (int item_40 = 0; item_40 < 8; item_40++) {
                        query_scaled[item_40] = words_f32_19[item_40] * __uint_as_float(254 - exponent_1 << 23);
                    }
                    unsigned int query_packed[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled[0]), "f"(query_scaled[1]),
                                               "f"(query_scaled[2]), "f"(query_scaled[3]));
                        query_packed[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled[4]), "f"(query_scaled[5]),
                                               "f"(query_scaled[6]), "f"(query_scaled[7]));
                        query_packed[1] = _packed;
                    }
                    int query_row = chunk_17 / 16;
                    int query_chunk = chunk_17 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row * 128 + (query_chunk / 2 ^ query_row % 8) * 16 + query_chunk % 2 * 8)), "r"(query_packed[0]), "r"(query_packed[1]) : "memory");
                    if (query_chunk == 0) {
                        q_scales[query_row] = __uint_as_float(exponent_1 << 23);
                    }
                    int chunk_20 = tid + 256;
                    float words_4_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_4_f32[_pair * 2])[0]), "=f"((&words_4_f32[_pair * 2])[1])
                            : "r"(words_4[_pair]));
                    }
                    float roped_21[8];
                    #pragma unroll
                    for (int pair_4 = 0; pair_4 < 4; pair_4++) {
                        float rope_even_1 = words_4_f32[2 * pair_4];
                        float rope_odd_1 = words_4_f32[2 * pair_4 + 1];
                        float rope_cos_1 = hoist_freq[2 * pair_4];
                        float rope_sin_1 = hoist_freq[2 * pair_4 + 1];
                        float _fma_11 = __fmaf_rn(rope_even_1, rope_cos_1, -(rope_odd_1 * rope_sin_1));
                        roped_21[2 * pair_4] = _fma_11;
                        float _fma_12 = __fmaf_rn(rope_even_1, rope_sin_1, rope_odd_1 * rope_cos_1);
                        roped_21[2 * pair_4 + 1] = _fma_12;
                    }
                    unsigned int roped_words_22[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_21[_lp*2 + 0], roped_21[_lp*2+1 + 0]));
                        roped_words_22[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_41 = 0; item_41 < 4; item_41++) {
                            words_4[item_41] = roped_words_22[item_41];
                        }
                    }
                    float words_4_f32_23[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_4_f32_23[_pair * 2])[0]), "=f"((&words_4_f32_23[_pair * 2])[1])
                            : "r"(words_4[_pair]));
                    }
                    if (tid / 16 + 16 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_4_f32_23[0 + 0], words_4_f32_23[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_4_f32_23[0 + 2], words_4_f32_23[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_4_f32_23[0 + 4], words_4_f32_23[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_4_f32_23[0 + 6], words_4_f32_23[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_20 / 16 * 128 + chunk_20 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_4_f32_24[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_4_f32_24[_pair * 2])[0]), "=f"((&words_4_f32_24[_pair * 2])[1])
                            : "r"(words_4[_pair]));
                    }
                    float amax_25 = 0.0f;
                    #pragma unroll
                    for (int item_42 = 0; item_42 < 8; item_42++) {
                        float _fabs_2 = fabsf(words_4_f32_24[item_42]);
                        float _max_8 = max_noftz(amax_25, _fabs_2);
                        amax_25 = _max_8;
                    }
                    #pragma unroll
                    for (int step_6 = 0; step_6 < 4; step_6++) {
                        float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, amax_25, 1 << step_6);
                        float _max_9 = max_noftz(amax_25, _shfl_xor_4);
                        amax_25 = _max_9;
                    }
                    float query_amax_26 = amax_25;
                    float _max_10 = max_noftz(query_amax_26, 1e-10f);
                    unsigned int bits_27 = __as_u32(_max_10 * 0.002232142857142857f);
                    unsigned int exponent_28 = (bits_27 >> 23) + (unsigned int)((bits_27 & 8388607) != 0);
                    float query_scaled_29[8];
                    #pragma unroll
                    for (int item_43 = 0; item_43 < 8; item_43++) {
                        query_scaled_29[item_43] = words_4_f32_24[item_43] * __uint_as_float(254 - exponent_28 << 23);
                    }
                    unsigned int query_packed_30[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_29[0]), "f"(query_scaled_29[1]),
                                               "f"(query_scaled_29[2]), "f"(query_scaled_29[3]));
                        query_packed_30[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_29[4]), "f"(query_scaled_29[5]),
                                               "f"(query_scaled_29[6]), "f"(query_scaled_29[7]));
                        query_packed_30[1] = _packed;
                    }
                    int query_row_31 = chunk_20 / 16;
                    int query_chunk_32 = chunk_20 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_31 * 128 + (query_chunk_32 / 2 ^ query_row_31 % 8) * 16 + query_chunk_32 % 2 * 8)), "r"(query_packed_30[0]), "r"(query_packed_30[1]) : "memory");
                    if (query_chunk_32 == 0) {
                        q_scales[query_row_31] = __uint_as_float(exponent_28 << 23);
                    }
                    int chunk_33 = tid + 512;
                    float words_6_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_6_f32[_pair * 2])[0]), "=f"((&words_6_f32[_pair * 2])[1])
                            : "r"(words_6[_pair]));
                    }
                    float roped_34[8];
                    #pragma unroll
                    for (int pair_5 = 0; pair_5 < 4; pair_5++) {
                        float rope_even_2 = words_6_f32[2 * pair_5];
                        float rope_odd_2 = words_6_f32[2 * pair_5 + 1];
                        float rope_cos_2 = hoist_freq_0[2 * pair_5];
                        float rope_sin_2 = hoist_freq_0[2 * pair_5 + 1];
                        float _fma_13 = __fmaf_rn(rope_even_2, rope_cos_2, -(rope_odd_2 * rope_sin_2));
                        roped_34[2 * pair_5] = _fma_13;
                        float _fma_14 = __fmaf_rn(rope_even_2, rope_sin_2, rope_odd_2 * rope_cos_2);
                        roped_34[2 * pair_5 + 1] = _fma_14;
                    }
                    unsigned int roped_words_35[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_34[_lp*2 + 0], roped_34[_lp*2+1 + 0]));
                        roped_words_35[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_44 = 0; item_44 < 4; item_44++) {
                            words_6[item_44] = roped_words_35[item_44];
                        }
                    }
                    float words_6_f32_36[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_6_f32_36[_pair * 2])[0]), "=f"((&words_6_f32_36[_pair * 2])[1])
                            : "r"(words_6[_pair]));
                    }
                    if (tid / 16 + 32 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_6_f32_36[0 + 0], words_6_f32_36[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_6_f32_36[0 + 2], words_6_f32_36[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_6_f32_36[0 + 4], words_6_f32_36[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_6_f32_36[0 + 6], words_6_f32_36[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_33 / 16 * 128 + chunk_33 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_6_f32_37[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_6_f32_37[_pair * 2])[0]), "=f"((&words_6_f32_37[_pair * 2])[1])
                            : "r"(words_6[_pair]));
                    }
                    float amax_38 = 0.0f;
                    #pragma unroll
                    for (int item_45 = 0; item_45 < 8; item_45++) {
                        float _fabs_3 = fabsf(words_6_f32_37[item_45]);
                        float _max_11 = max_noftz(amax_38, _fabs_3);
                        amax_38 = _max_11;
                    }
                    #pragma unroll
                    for (int step_7 = 0; step_7 < 4; step_7++) {
                        float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, amax_38, 1 << step_7);
                        float _max_12 = max_noftz(amax_38, _shfl_xor_5);
                        amax_38 = _max_12;
                    }
                    float query_amax_39 = amax_38;
                    float _max_13 = max_noftz(query_amax_39, 1e-10f);
                    unsigned int bits_40 = __as_u32(_max_13 * 0.002232142857142857f);
                    unsigned int exponent_41 = (bits_40 >> 23) + (unsigned int)((bits_40 & 8388607) != 0);
                    float query_scaled_42[8];
                    #pragma unroll
                    for (int item_46 = 0; item_46 < 8; item_46++) {
                        query_scaled_42[item_46] = words_6_f32_37[item_46] * __uint_as_float(254 - exponent_41 << 23);
                    }
                    unsigned int query_packed_43[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_42[0]), "f"(query_scaled_42[1]),
                                               "f"(query_scaled_42[2]), "f"(query_scaled_42[3]));
                        query_packed_43[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_42[4]), "f"(query_scaled_42[5]),
                                               "f"(query_scaled_42[6]), "f"(query_scaled_42[7]));
                        query_packed_43[1] = _packed;
                    }
                    int query_row_44 = chunk_33 / 16;
                    int query_chunk_45 = chunk_33 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_44 * 128 + (query_chunk_45 / 2 ^ query_row_44 % 8) * 16 + query_chunk_45 % 2 * 8)), "r"(query_packed_43[0]), "r"(query_packed_43[1]) : "memory");
                    if (query_chunk_45 == 0) {
                        q_scales[query_row_44] = __uint_as_float(exponent_41 << 23);
                    }
                    int chunk_46 = tid + 768;
                    float words_8_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_8_f32[_pair * 2])[0]), "=f"((&words_8_f32[_pair * 2])[1])
                            : "r"(words_8[_pair]));
                    }
                    float roped_47[8];
                    #pragma unroll
                    for (int pair_6 = 0; pair_6 < 4; pair_6++) {
                        float rope_even_3 = words_8_f32[2 * pair_6];
                        float rope_odd_3 = words_8_f32[2 * pair_6 + 1];
                        float rope_cos_3 = hoist_freq_0[2 * pair_6];
                        float rope_sin_3 = hoist_freq_0[2 * pair_6 + 1];
                        float _fma_15 = __fmaf_rn(rope_even_3, rope_cos_3, -(rope_odd_3 * rope_sin_3));
                        roped_47[2 * pair_6] = _fma_15;
                        float _fma_16 = __fmaf_rn(rope_even_3, rope_sin_3, rope_odd_3 * rope_cos_3);
                        roped_47[2 * pair_6 + 1] = _fma_16;
                    }
                    unsigned int roped_words_48[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_47[_lp*2 + 0], roped_47[_lp*2+1 + 0]));
                        roped_words_48[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_47 = 0; item_47 < 4; item_47++) {
                            words_8[item_47] = roped_words_48[item_47];
                        }
                    }
                    float words_8_f32_49[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_8_f32_49[_pair * 2])[0]), "=f"((&words_8_f32_49[_pair * 2])[1])
                            : "r"(words_8[_pair]));
                    }
                    if (tid / 16 + 48 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_8_f32_49[0 + 0], words_8_f32_49[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_8_f32_49[0 + 2], words_8_f32_49[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_8_f32_49[0 + 4], words_8_f32_49[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_8_f32_49[0 + 6], words_8_f32_49[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_46 / 16 * 128 + chunk_46 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_8_f32_50[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_8_f32_50[_pair * 2])[0]), "=f"((&words_8_f32_50[_pair * 2])[1])
                            : "r"(words_8[_pair]));
                    }
                    float amax_51 = 0.0f;
                    #pragma unroll
                    for (int item_48 = 0; item_48 < 8; item_48++) {
                        float _fabs_4 = fabsf(words_8_f32_50[item_48]);
                        float _max_14 = max_noftz(amax_51, _fabs_4);
                        amax_51 = _max_14;
                    }
                    #pragma unroll
                    for (int step_8 = 0; step_8 < 4; step_8++) {
                        float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, amax_51, 1 << step_8);
                        float _max_15 = max_noftz(amax_51, _shfl_xor_6);
                        amax_51 = _max_15;
                    }
                    float query_amax_52 = amax_51;
                    float _max_16 = max_noftz(query_amax_52, 1e-10f);
                    unsigned int bits_53 = __as_u32(_max_16 * 0.002232142857142857f);
                    unsigned int exponent_54 = (bits_53 >> 23) + (unsigned int)((bits_53 & 8388607) != 0);
                    float query_scaled_55[8];
                    #pragma unroll
                    for (int item_49 = 0; item_49 < 8; item_49++) {
                        query_scaled_55[item_49] = words_8_f32_50[item_49] * __uint_as_float(254 - exponent_54 << 23);
                    }
                    unsigned int query_packed_56[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_55[0]), "f"(query_scaled_55[1]),
                                               "f"(query_scaled_55[2]), "f"(query_scaled_55[3]));
                        query_packed_56[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_55[4]), "f"(query_scaled_55[5]),
                                               "f"(query_scaled_55[6]), "f"(query_scaled_55[7]));
                        query_packed_56[1] = _packed;
                    }
                    int query_row_57 = chunk_46 / 16;
                    int query_chunk_58 = chunk_46 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_57 * 128 + (query_chunk_58 / 2 ^ query_row_57 % 8) * 16 + query_chunk_58 % 2 * 8)), "r"(query_packed_56[0]), "r"(query_packed_56[1]) : "memory");
                    if (query_chunk_58 == 0) {
                        q_scales[query_row_57] = __uint_as_float(exponent_54 << 23);
                    }
                    int chunk_59 = tid + 1024;
                    float words_10_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_10_f32[_pair * 2])[0]), "=f"((&words_10_f32[_pair * 2])[1])
                            : "r"(words_10[_pair]));
                    }
                    float roped_60[8];
                    #pragma unroll
                    for (int pair_7 = 0; pair_7 < 4; pair_7++) {
                        float rope_even_4 = words_10_f32[2 * pair_7];
                        float rope_odd_4 = words_10_f32[2 * pair_7 + 1];
                        float rope_cos_4 = hoist_freq_1[2 * pair_7];
                        float rope_sin_4 = hoist_freq_1[2 * pair_7 + 1];
                        float _fma_17 = __fmaf_rn(rope_even_4, rope_cos_4, -(rope_odd_4 * rope_sin_4));
                        roped_60[2 * pair_7] = _fma_17;
                        float _fma_18 = __fmaf_rn(rope_even_4, rope_sin_4, rope_odd_4 * rope_cos_4);
                        roped_60[2 * pair_7 + 1] = _fma_18;
                    }
                    unsigned int roped_words_61[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_60[_lp*2 + 0], roped_60[_lp*2+1 + 0]));
                        roped_words_61[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_50 = 0; item_50 < 4; item_50++) {
                            words_10[item_50] = roped_words_61[item_50];
                        }
                    }
                    float words_10_f32_62[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_10_f32_62[_pair * 2])[0]), "=f"((&words_10_f32_62[_pair * 2])[1])
                            : "r"(words_10[_pair]));
                    }
                    if (tid / 16 + 64 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_10_f32_62[0 + 0], words_10_f32_62[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_10_f32_62[0 + 2], words_10_f32_62[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_10_f32_62[0 + 4], words_10_f32_62[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_10_f32_62[0 + 6], words_10_f32_62[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_59 / 16 * 128 + chunk_59 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_10_f32_63[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_10_f32_63[_pair * 2])[0]), "=f"((&words_10_f32_63[_pair * 2])[1])
                            : "r"(words_10[_pair]));
                    }
                    float amax_64 = 0.0f;
                    #pragma unroll
                    for (int item_51 = 0; item_51 < 8; item_51++) {
                        float _fabs_5 = fabsf(words_10_f32_63[item_51]);
                        float _max_17 = max_noftz(amax_64, _fabs_5);
                        amax_64 = _max_17;
                    }
                    #pragma unroll
                    for (int step_9 = 0; step_9 < 4; step_9++) {
                        float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, amax_64, 1 << step_9);
                        float _max_18 = max_noftz(amax_64, _shfl_xor_7);
                        amax_64 = _max_18;
                    }
                    float query_amax_65 = amax_64;
                    float _max_19 = max_noftz(query_amax_65, 1e-10f);
                    unsigned int bits_66 = __as_u32(_max_19 * 0.002232142857142857f);
                    unsigned int exponent_67 = (bits_66 >> 23) + (unsigned int)((bits_66 & 8388607) != 0);
                    float query_scaled_68[8];
                    #pragma unroll
                    for (int item_52 = 0; item_52 < 8; item_52++) {
                        query_scaled_68[item_52] = words_10_f32_63[item_52] * __uint_as_float(254 - exponent_67 << 23);
                    }
                    unsigned int query_packed_69[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_68[0]), "f"(query_scaled_68[1]),
                                               "f"(query_scaled_68[2]), "f"(query_scaled_68[3]));
                        query_packed_69[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_68[4]), "f"(query_scaled_68[5]),
                                               "f"(query_scaled_68[6]), "f"(query_scaled_68[7]));
                        query_packed_69[1] = _packed;
                    }
                    int query_row_70 = chunk_59 / 16;
                    int query_chunk_71 = chunk_59 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_70 * 128 + (query_chunk_71 / 2 ^ query_row_70 % 8) * 16 + query_chunk_71 % 2 * 8)), "r"(query_packed_69[0]), "r"(query_packed_69[1]) : "memory");
                    if (query_chunk_71 == 0) {
                        q_scales[query_row_70] = __uint_as_float(exponent_67 << 23);
                    }
                    int chunk_72 = tid + 1280;
                    float words_12_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_12_f32[_pair * 2])[0]), "=f"((&words_12_f32[_pair * 2])[1])
                            : "r"(words_12[_pair]));
                    }
                    float roped_73[8];
                    #pragma unroll
                    for (int pair_8 = 0; pair_8 < 4; pair_8++) {
                        float rope_even_5 = words_12_f32[2 * pair_8];
                        float rope_odd_5 = words_12_f32[2 * pair_8 + 1];
                        float rope_cos_5 = hoist_freq_1[2 * pair_8];
                        float rope_sin_5 = hoist_freq_1[2 * pair_8 + 1];
                        float _fma_19 = __fmaf_rn(rope_even_5, rope_cos_5, -(rope_odd_5 * rope_sin_5));
                        roped_73[2 * pair_8] = _fma_19;
                        float _fma_20 = __fmaf_rn(rope_even_5, rope_sin_5, rope_odd_5 * rope_cos_5);
                        roped_73[2 * pair_8 + 1] = _fma_20;
                    }
                    unsigned int roped_words_74[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_73[_lp*2 + 0], roped_73[_lp*2+1 + 0]));
                        roped_words_74[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_53 = 0; item_53 < 4; item_53++) {
                            words_12[item_53] = roped_words_74[item_53];
                        }
                    }
                    float words_12_f32_75[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_12_f32_75[_pair * 2])[0]), "=f"((&words_12_f32_75[_pair * 2])[1])
                            : "r"(words_12[_pair]));
                    }
                    if (tid / 16 + 80 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_12_f32_75[0 + 0], words_12_f32_75[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_12_f32_75[0 + 2], words_12_f32_75[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_12_f32_75[0 + 4], words_12_f32_75[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_12_f32_75[0 + 6], words_12_f32_75[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_72 / 16 * 128 + chunk_72 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_12_f32_76[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_12_f32_76[_pair * 2])[0]), "=f"((&words_12_f32_76[_pair * 2])[1])
                            : "r"(words_12[_pair]));
                    }
                    float amax_77 = 0.0f;
                    #pragma unroll
                    for (int item_54 = 0; item_54 < 8; item_54++) {
                        float _fabs_6 = fabsf(words_12_f32_76[item_54]);
                        float _max_20 = max_noftz(amax_77, _fabs_6);
                        amax_77 = _max_20;
                    }
                    #pragma unroll
                    for (int step_10 = 0; step_10 < 4; step_10++) {
                        float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, amax_77, 1 << step_10);
                        float _max_21 = max_noftz(amax_77, _shfl_xor_8);
                        amax_77 = _max_21;
                    }
                    float query_amax_78 = amax_77;
                    float _max_22 = max_noftz(query_amax_78, 1e-10f);
                    unsigned int bits_79 = __as_u32(_max_22 * 0.002232142857142857f);
                    unsigned int exponent_80 = (bits_79 >> 23) + (unsigned int)((bits_79 & 8388607) != 0);
                    float query_scaled_81[8];
                    #pragma unroll
                    for (int item_55 = 0; item_55 < 8; item_55++) {
                        query_scaled_81[item_55] = words_12_f32_76[item_55] * __uint_as_float(254 - exponent_80 << 23);
                    }
                    unsigned int query_packed_82[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_81[0]), "f"(query_scaled_81[1]),
                                               "f"(query_scaled_81[2]), "f"(query_scaled_81[3]));
                        query_packed_82[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_81[4]), "f"(query_scaled_81[5]),
                                               "f"(query_scaled_81[6]), "f"(query_scaled_81[7]));
                        query_packed_82[1] = _packed;
                    }
                    int query_row_83 = chunk_72 / 16;
                    int query_chunk_84 = chunk_72 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_83 * 128 + (query_chunk_84 / 2 ^ query_row_83 % 8) * 16 + query_chunk_84 % 2 * 8)), "r"(query_packed_82[0]), "r"(query_packed_82[1]) : "memory");
                    if (query_chunk_84 == 0) {
                        q_scales[query_row_83] = __uint_as_float(exponent_80 << 23);
                    }
                    int chunk_85 = tid + 1536;
                    float words_14_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_14_f32[_pair * 2])[0]), "=f"((&words_14_f32[_pair * 2])[1])
                            : "r"(words_14[_pair]));
                    }
                    float roped_86[8];
                    #pragma unroll
                    for (int pair_9 = 0; pair_9 < 4; pair_9++) {
                        float rope_even_6 = words_14_f32[2 * pair_9];
                        float rope_odd_6 = words_14_f32[2 * pair_9 + 1];
                        float rope_cos_6 = hoist_freq_2[2 * pair_9];
                        float rope_sin_6 = hoist_freq_2[2 * pair_9 + 1];
                        float _fma_21 = __fmaf_rn(rope_even_6, rope_cos_6, -(rope_odd_6 * rope_sin_6));
                        roped_86[2 * pair_9] = _fma_21;
                        float _fma_22 = __fmaf_rn(rope_even_6, rope_sin_6, rope_odd_6 * rope_cos_6);
                        roped_86[2 * pair_9 + 1] = _fma_22;
                    }
                    unsigned int roped_words_87[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_86[_lp*2 + 0], roped_86[_lp*2+1 + 0]));
                        roped_words_87[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_56 = 0; item_56 < 4; item_56++) {
                            words_14[item_56] = roped_words_87[item_56];
                        }
                    }
                    float words_14_f32_88[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_14_f32_88[_pair * 2])[0]), "=f"((&words_14_f32_88[_pair * 2])[1])
                            : "r"(words_14[_pair]));
                    }
                    if (tid / 16 + 96 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_14_f32_88[0 + 0], words_14_f32_88[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_14_f32_88[0 + 2], words_14_f32_88[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_14_f32_88[0 + 4], words_14_f32_88[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_14_f32_88[0 + 6], words_14_f32_88[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_85 / 16 * 128 + chunk_85 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_14_f32_89[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_14_f32_89[_pair * 2])[0]), "=f"((&words_14_f32_89[_pair * 2])[1])
                            : "r"(words_14[_pair]));
                    }
                    float amax_90 = 0.0f;
                    #pragma unroll
                    for (int item_57 = 0; item_57 < 8; item_57++) {
                        float _fabs_7 = fabsf(words_14_f32_89[item_57]);
                        float _max_23 = max_noftz(amax_90, _fabs_7);
                        amax_90 = _max_23;
                    }
                    #pragma unroll
                    for (int step_11 = 0; step_11 < 4; step_11++) {
                        float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, amax_90, 1 << step_11);
                        float _max_24 = max_noftz(amax_90, _shfl_xor_9);
                        amax_90 = _max_24;
                    }
                    float query_amax_91 = amax_90;
                    float _max_25 = max_noftz(query_amax_91, 1e-10f);
                    unsigned int bits_92 = __as_u32(_max_25 * 0.002232142857142857f);
                    unsigned int exponent_93 = (bits_92 >> 23) + (unsigned int)((bits_92 & 8388607) != 0);
                    float query_scaled_94[8];
                    #pragma unroll
                    for (int item_58 = 0; item_58 < 8; item_58++) {
                        query_scaled_94[item_58] = words_14_f32_89[item_58] * __uint_as_float(254 - exponent_93 << 23);
                    }
                    unsigned int query_packed_95[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_94[0]), "f"(query_scaled_94[1]),
                                               "f"(query_scaled_94[2]), "f"(query_scaled_94[3]));
                        query_packed_95[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_94[4]), "f"(query_scaled_94[5]),
                                               "f"(query_scaled_94[6]), "f"(query_scaled_94[7]));
                        query_packed_95[1] = _packed;
                    }
                    int query_row_96 = chunk_85 / 16;
                    int query_chunk_97 = chunk_85 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_96 * 128 + (query_chunk_97 / 2 ^ query_row_96 % 8) * 16 + query_chunk_97 % 2 * 8)), "r"(query_packed_95[0]), "r"(query_packed_95[1]) : "memory");
                    if (query_chunk_97 == 0) {
                        q_scales[query_row_96] = __uint_as_float(exponent_93 << 23);
                    }
                    int chunk_98 = tid + 1792;
                    float words_16_f32[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_16_f32[_pair * 2])[0]), "=f"((&words_16_f32[_pair * 2])[1])
                            : "r"(words_16[_pair]));
                    }
                    float roped_99[8];
                    #pragma unroll
                    for (int pair_10 = 0; pair_10 < 4; pair_10++) {
                        float rope_even_7 = words_16_f32[2 * pair_10];
                        float rope_odd_7 = words_16_f32[2 * pair_10 + 1];
                        float rope_cos_7 = hoist_freq_2[2 * pair_10];
                        float rope_sin_7 = hoist_freq_2[2 * pair_10 + 1];
                        float _fma_23 = __fmaf_rn(rope_even_7, rope_cos_7, -(rope_odd_7 * rope_sin_7));
                        roped_99[2 * pair_10] = _fma_23;
                        float _fma_24 = __fmaf_rn(rope_even_7, rope_sin_7, rope_odd_7 * rope_cos_7);
                        roped_99[2 * pair_10 + 1] = _fma_24;
                    }
                    unsigned int roped_words_100[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(roped_99[_lp*2 + 0], roped_99[_lp*2+1 + 0]));
                        roped_words_100[_lp] = *(uint32_t*)&_bf2;
                    }
                    if (tid % 16 < 8) {
                        #pragma unroll
                        for (int item_59 = 0; item_59 < 4; item_59++) {
                            words_16[item_59] = roped_words_100[item_59];
                        }
                    }
                    float words_16_f32_101[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_16_f32_101[_pair * 2])[0]), "=f"((&words_16_f32_101[_pair * 2])[1])
                            : "r"(words_16[_pair]));
                    }
                    if (tid / 16 + 112 == bid) {
                        {
                            __nv_bfloat162 _pk[4];
                            _pk[0] = __floats2bfloat162_rn(words_16_f32_101[0 + 0], words_16_f32_101[0 + 1]);
                            _pk[1] = __floats2bfloat162_rn(words_16_f32_101[0 + 2], words_16_f32_101[0 + 3]);
                            _pk[2] = __floats2bfloat162_rn(words_16_f32_101[0 + 4], words_16_f32_101[0 + 5]);
                            _pk[3] = __floats2bfloat162_rn(words_16_f32_101[0 + 6], words_16_f32_101[0 + 7]);
                            *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(IndexQuery))[chunk_98 / 16 * 128 + chunk_98 % 16 * 8 + 0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                        }
                    }
                    float words_16_f32_102[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&words_16_f32_102[_pair * 2])[0]), "=f"((&words_16_f32_102[_pair * 2])[1])
                            : "r"(words_16[_pair]));
                    }
                    float amax_103 = 0.0f;
                    #pragma unroll
                    for (int item_60 = 0; item_60 < 8; item_60++) {
                        float _fabs_8 = fabsf(words_16_f32_102[item_60]);
                        float _max_26 = max_noftz(amax_103, _fabs_8);
                        amax_103 = _max_26;
                    }
                    #pragma unroll
                    for (int step_12 = 0; step_12 < 4; step_12++) {
                        float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, amax_103, 1 << step_12);
                        float _max_27 = max_noftz(amax_103, _shfl_xor_10);
                        amax_103 = _max_27;
                    }
                    float query_amax_104 = amax_103;
                    float _max_28 = max_noftz(query_amax_104, 1e-10f);
                    unsigned int bits_105 = __as_u32(_max_28 * 0.002232142857142857f);
                    unsigned int exponent_106 = (bits_105 >> 23) + (unsigned int)((bits_105 & 8388607) != 0);
                    float query_scaled_107[8];
                    #pragma unroll
                    for (int item_61 = 0; item_61 < 8; item_61++) {
                        query_scaled_107[item_61] = words_16_f32_102[item_61] * __uint_as_float(254 - exponent_106 << 23);
                    }
                    unsigned int query_packed_108[2];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_107[0]), "f"(query_scaled_107[1]),
                                               "f"(query_scaled_107[2]), "f"(query_scaled_107[3]));
                        query_packed_108[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(query_scaled_107[4]), "f"(query_scaled_107[5]),
                                               "f"(query_scaled_107[6]), "f"(query_scaled_107[7]));
                        query_packed_108[1] = _packed;
                    }
                    int query_row_109 = chunk_98 / 16;
                    int query_chunk_110 = chunk_98 % 16;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(query_words_addr + (unsigned int)(query_row_109 * 128 + (query_chunk_110 / 2 ^ query_row_109 % 8) * 16 + query_chunk_110 % 2 * 8)), "r"(query_packed_108[0]), "r"(query_packed_108[1]) : "memory");
                    if (query_chunk_110 == 0) {
                        q_scales[query_row_109] = __uint_as_float(exponent_106 << 23);
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 128) {
                        head_weight[tid] = head_weight[tid] * q_scales[tid] * 0.08838834764831845f * 0.1767766952966369f;
                    }
                    asm volatile("cp.async.wait_group 0;");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    int position_111 = CurPos[0];
                    int live_max = ((position_111 + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position_111 + 4) / 128 % 3 == 1) * ((position_111 + 4) % 128);
                    int resident = (int)(live_max <= 73728);
                    int first_key = bid * 128;
                    int rounds = 0;
                    if (first_key < live_max) {
                        rounds = (live_max - 1 - first_key) / 18432 + 1;
                    }
                    int row_9 = warp % 4 * 32 + lane;
                    int pair_11 = warp / 4;
                    int first_near = coarse_scan[pair_11 * 2];
                    int first_far = coarse_scan[pair_11 * 2 + 1];
                    int shift_near = coarse_scan[4 + pair_11 * 2];
                    int shift_far = coarse_scan[4 + pair_11 * 2 + 1];
                    int streaming = 1 - resident;
                    int overlap = 0;
                    overlap = streaming;
                    if (warp == 0) {
                        int slot = (0 & 1 + 2 * streaming) + 2 * (1 - streaming);
                        mbarrier_arrive(ws_full_addr + (slot) * 8);
                    }
                    if (warp == 0) {
                        if (elect_sync()) {
                            mbarrier_arrive(ws_query_addr);
                        }
                    }
                    for (int rnd = 0; rnd < rounds; rnd++) {
                        int block = first_key + rnd * 18432;
                        int slot_1 = (rnd & 1 + 2 * streaming) + 2 * (1 - streaming);
                        int score_slot = slot_1;
                        int use = rnd >> 1 + streaming;
                        int score_use = use;
                        mbarrier_wait(ws_full_addr + (score_slot) * 8, score_use & 1);
                        float key_scale = 0.0f;
                        if (live_max > block + row_9) {
                            key_scale = key_scales[score_slot * 128 + row_9];
                            key_scale = __uint_as_float((__as_u32(key_scale) & 255) << 23);
                        }
                        mbarrier_wait(ws_done_addr + (score_slot) * 8, score_use & 1);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float _tmem_load_0[64];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x64.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                            : "=f"(_tmem_load_0[0]), "=f"(_tmem_load_0[1]), "=f"(_tmem_load_0[2]), "=f"(_tmem_load_0[3]), "=f"(_tmem_load_0[4]), "=f"(_tmem_load_0[5]), "=f"(_tmem_load_0[6]), "=f"(_tmem_load_0[7]), "=f"(_tmem_load_0[8]), "=f"(_tmem_load_0[9]), "=f"(_tmem_load_0[10]), "=f"(_tmem_load_0[11]), "=f"(_tmem_load_0[12]), "=f"(_tmem_load_0[13]), "=f"(_tmem_load_0[14]), "=f"(_tmem_load_0[15]), "=f"(_tmem_load_0[16]), "=f"(_tmem_load_0[17]), "=f"(_tmem_load_0[18]), "=f"(_tmem_load_0[19]), "=f"(_tmem_load_0[20]), "=f"(_tmem_load_0[21]), "=f"(_tmem_load_0[22]), "=f"(_tmem_load_0[23]), "=f"(_tmem_load_0[24]), "=f"(_tmem_load_0[25]), "=f"(_tmem_load_0[26]), "=f"(_tmem_load_0[27]), "=f"(_tmem_load_0[28]), "=f"(_tmem_load_0[29]), "=f"(_tmem_load_0[30]), "=f"(_tmem_load_0[31]), "=f"(_tmem_load_0[32]), "=f"(_tmem_load_0[33]), "=f"(_tmem_load_0[34]), "=f"(_tmem_load_0[35]), "=f"(_tmem_load_0[36]), "=f"(_tmem_load_0[37]), "=f"(_tmem_load_0[38]), "=f"(_tmem_load_0[39]), "=f"(_tmem_load_0[40]), "=f"(_tmem_load_0[41]), "=f"(_tmem_load_0[42]), "=f"(_tmem_load_0[43]), "=f"(_tmem_load_0[44]), "=f"(_tmem_load_0[45]), "=f"(_tmem_load_0[46]), "=f"(_tmem_load_0[47]), "=f"(_tmem_load_0[48]), "=f"(_tmem_load_0[49]), "=f"(_tmem_load_0[50]), "=f"(_tmem_load_0[51]), "=f"(_tmem_load_0[52]), "=f"(_tmem_load_0[53]), "=f"(_tmem_load_0[54]), "=f"(_tmem_load_0[55]), "=f"(_tmem_load_0[56]), "=f"(_tmem_load_0[57]), "=f"(_tmem_load_0[58]), "=f"(_tmem_load_0[59]), "=f"(_tmem_load_0[60]), "=f"(_tmem_load_0[61]), "=f"(_tmem_load_0[62]), "=f"(_tmem_load_0[63])
                            : "r"(taddr + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(score_slot * 128) + (unsigned int)(pair_11 * 64)));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(ws_free_addr + (score_slot) * 8);
                        int key = block + row_9;
                        #pragma unroll
                        for (int slot_2 = 0; slot_2 < 2; slot_2++) {
                            int token = pair_11 * 2 + slot_2;
                            int live = ((position_111 + token + 1) * (int)(OnlyRow[0] == token) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position_111 + token + 1) * (int)(OnlyRow[0] == token) / 128 % 3 == 1) * ((position_111 + token + 1) * (int)(OnlyRow[0] == token) % 128);
                            if (token >= 4) {
                                live = 0;
                            }
                            float score = 0.0f;
                            if (live > 0) {
                                float row_chain[4];
                                #pragma unroll
                                for (int lane4 = 0; lane4 < 4; lane4++) {
                                    row_chain[lane4] = 0.0f;
                                }
                                #pragma unroll
                                for (int group_9 = 0; group_9 < 8; group_9++) {
                                    #pragma unroll
                                    for (int lane4_1 = 0; lane4_1 < 4; lane4_1++) {
                                        float row_logit = _tmem_load_0[slot_2 * 32 + group_9 * 4 + lane4_1];
                                        float _fabs_9 = fabsf(row_logit);
                                        float _fma_25 = __fmaf_rn(row_logit + _fabs_9, head_weight[token * 32 + group_9 * 4 + lane4_1], row_chain[lane4_1]);
                                        row_chain[lane4_1] = _fma_25;
                                    }
                                }
                                score = (row_chain[0] + row_chain[2] + (row_chain[1] + row_chain[3])) * 0.5f * key_scale;
                            }
                            unsigned int bits_0 = __as_u32(score);
                            if (bits_0 == 2147483648u) {
                                bits_0 = 0;
                            }
                            unsigned int key_1 = bits_0 | 2147483648u;
                            if ((bits_0 & 2147483648u) != 0) {
                                key_1 = bits_0 ^ 4294967295u;
                            }
                            unsigned int _warp_redux_u32_12;
                            asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_12) : "r"(key_1 * (unsigned int)(key < live)));
                            unsigned int unit_hi = _warp_redux_u32_12;
                            if (lane == 0 && token < 4) {
                                unit_max[(token * 57 + rnd) * 4 + warp % 4] = unit_hi;
                            }
                            if (key < live) {
                                Scores[token * score_stride + ((key / 128 * 3 + 1) * 128 + key % 128)] = score;
                                if (resident != 0) {
                                    stash[(token * 16 + rnd) * 128 + row_9] = score;
                                }
                                int window_first = first_near;
                                int window_shift = shift_near;
                                if (slot_2 == 1) {
                                    window_first = first_far;
                                    window_shift = shift_far;
                                }
                                unsigned int bits_1_1 = __as_u32(score);
                                if (bits_1_1 == 2147483648u) {
                                    bits_1_1 = 0;
                                }
                                unsigned int key_2 = bits_1_1 | 2147483648u;
                                if ((bits_1_1 & 2147483648u) != 0) {
                                    key_2 = bits_1_1 ^ 4294967295u;
                                }
                                int digit = (int)(key_2 >> (unsigned int)window_shift) - window_first;
                                if (digit >= 0) {
                                    unsigned int bits_2 = __as_u32(score);
                                    if (bits_2 == 2147483648u) {
                                        bits_2 = 0;
                                    }
                                    unsigned int key_3 = bits_2 | 2147483648u;
                                    if ((bits_2 & 2147483648u) != 0) {
                                        key_3 = bits_2 ^ 4294967295u;
                                    }
                                    int _min_8 = (((int)(key_3 >> (unsigned int)(window_shift - 1)) - 2 * window_first) < (8191) ? ((int)(key_3 >> (unsigned int)(window_shift - 1)) - 2 * window_first) : (8191));
                                    int fine_half = _min_8;
                                    atomicAdd(&coarse[token * 4096 + (fine_half >> 1)], (unsigned int)1 << (unsigned int)((fine_half & 1) * 16));
                                    int _min_9 = ((digit) < (4095) ? (digit) : (4095));
                                    atomicAdd(&group_counts[token * 128 + _min_9 / 32], 1);
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (warp == 0) {
                        if (elect_sync()) {
                            mbarrier_arrive(ws_scored_addr);
                        }
                    }
                    {
                        #pragma unroll
                        for (int half = 0; half < 2; half++) {
                            int cell = half * 256 + tid;
                            unsigned int cell_count = group_counts[cell];
                            if (cell_count != 0) {
                                atomicAdd(&SelectState[263520 + parity * 4 * 128 + cell], cell_count);
                            }
                            unsigned int _vote_14 = __ballot_sync(0xFFFFFFFF, cell_count != 0);
                            unsigned int pending = _vote_14;
                            for (int _group = 0; _group < 1; _group += 0) {
                                if (pending == 0) {
                                    break;
                                }
                                int _ffs_4 = __ffs(pending);
                                int walk_cell = half * 256 + warp * 32 + _ffs_4 - 1;
                                int walk_token = walk_cell / 128;
                                int walk_group = walk_cell % 128;
                                int walk_bin = walk_group * 32 + lane;
                                unsigned int walk_count = coarse[walk_token * 4096 + walk_bin];
                                int walk_banded = (int)(walk_group >= 56 && walk_group < 80);
                                int walk_publish = (int)(coarse_scan[4 + walk_token] == 20) | walk_banded;
                                if (walk_count != 0 && walk_publish != 0) {
                                    unsigned int walk_upper = walk_count >> 16;
                                    unsigned long long walk_pair = (unsigned long long)walk_upper << 32 | (unsigned long long)((walk_count & 65535) + walk_upper);
                                    atomicAdd(&reinterpret_cast<unsigned long long*>(SelectState + (264566 + ((parity * 4 + walk_token) * 4096 + walk_bin) * 2))[0], walk_pair);
                                }
                                pending = pending & pending - 1;
                            }
                        }
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("red.async.release.global.gpu.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(Flags) + (740 + bid))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
                int direct_now = 0;
                direct_now = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                if (long_context != 0 && direct_now != 0) {
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                } else if (warp == 0) {
                    if (elect_sync()) {
                        atomicAdd(&Flags[884], 1);
                    }
                }
                int direct_now_0 = 0;
                direct_now_0 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                if (long_context != 0 && direct_now_0 != 0 && (int)(((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) > 73728) != 0) {
                    int rounds_1 = 0;
                    if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                        rounds_1 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                    }
                    #pragma unroll
                    for (int part_4 = 0; part_4 < 8; part_4++) {
                        int chunk_4 = tid + part_4 * 256;
                        int token_1 = chunk_4 / 512;
                        int rnd_1 = chunk_4 / 32 % 16;
                        int column_3 = chunk_4 % 32 * 4;
                        asm volatile(
                            "{\n\t"
                            ".reg .pred p;\n\t"
                            "setp.ne.b32 p, %0, 0;\n\t"
                            "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                            "}"
                            :: "r"((token_1 < 4 && rnd_1 < rounds_1) ? 1 : 0), "r"(stash_addr + (unsigned int)(chunk_4 * 16)), "l"(Scores + (token_1 * score_stride + (((rnd_1 * 18432 + bid * 128) / 128 * 3 + 1) * 128 + (rnd_1 * 18432 + bid * 128) % 128) + column_3)));
                    }
                    asm volatile("cp.async.commit_group;");
                }
                if (long_context != 0) {
                    int direct_now_1 = 0;
                    direct_now_1 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                    if (direct_now_1 == 0) {
                        asm volatile("barrier.sync 11, 384;" ::: "memory");
                    }
                    int direct_now_2 = 0;
                    direct_now_2 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                    if (direct_now_2 == 0) {
                        if (bid < 128 && tid < 132) {
                            int token_2 = tid / 33;
                            int item_62 = tid % 33;
                            int state_index = 264566 + ((parity * 4 + token_2) * 4096 + bid * 32 + item_62) * 2;
                            int word_2 = bid * 32 + item_62;
                            if (item_62 == 32) {
                                state_index = 263520 + (parity * 4 + token_2) * 128 + bid;
                                word_2 = 4096 + bid;
                            }
                            unsigned int word_0[1];
                            {
                                uint32_t _scalar_bits_22;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_22) : "l"((const void*)(SelectState + (state_index))) : "memory");
                                word_0[0] = (unsigned int)_scalar_bits_22;
                            }
                            unsigned int value_4 = word_0[0];
                            unsigned long long record = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)value_4;
                            if (item_62 < 32) {
                                unsigned int word_1_1[1];
                                {
                                    uint32_t _scalar_bits_23;
                                    asm volatile("ld.global.cg.b32 %0, [%1];"
                                        : "=r"(_scalar_bits_23) : "l"((const void*)(SelectState + (state_index + 1))) : "memory");
                                    word_1_1[0] = (unsigned int)_scalar_bits_23;
                                }
                                record = (unsigned long long)(epoch + 1 & 16777215) << 40 | (unsigned long long)word_1_1[0] << 20 | (unsigned long long)value_4;
                            }
                            int offset = 2078720 + (((parity * 3 + 1) * 4 + token_2) * 4224 + word_2) * 8;
                            reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + offset))[0] = record;
                            reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + offset))[0] = record;
                        }
                    }
                    {
                        if (tid < 4) {
                            int default_first = coarse_scan[tid];
                            int default_shift = coarse_scan[4 + tid];
                            batch_bounds[tid * 8] = default_first;
                            batch_bounds[tid * 8 + 1] = 0;
                            batch_bounds[tid * 8 + 2] = 1;
                            batch_bounds[tid * 8 + 3] = default_shift;
                            batch_bounds[tid * 8 + 4] = 0;
                            batch_bounds[tid * 8 + 5] = 0;
                            batch_bounds[tid * 8 + 6] = 0;
                            batch_bounds[tid * 8 + 7] = 0;
                        }
                        if (tid == 0) {
                            keep_meta[16] = (int)(position + 4 > 65536);
                        }
                        int direct_now_3 = 0;
                        direct_now_3 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                        int prelisted = direct_now_3;
                        int prelist_near = 0;
                        int prelist_far = 0;
                        if (tid == 0) {
                            keep_meta[17] = 0;
                            keep_meta[18] = 1;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (prelisted != 0) {
                            if (warp >= 4 && warp < 8) {
                                int floor_token = warp - 4;
                                unsigned int floor_sums[4];
                                {
                                    uint32_t _uv4_24_0;
                                    uint32_t _uv4_24_1;
                                    uint32_t _uv4_24_2;
                                    uint32_t _uv4_24_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_uv4_24_0), "=r"(_uv4_24_1), "=r"(_uv4_24_2), "=r"(_uv4_24_3) : "l"((const void*)(SelectState + (263520 + (parity * 4 + floor_token) * 128 + 128 - 4 - lane * 4))) : "memory");
                                    floor_sums[0 + 0] = _uv4_24_0;
                                    floor_sums[0 + 1] = _uv4_24_1;
                                    floor_sums[0 + 2] = _uv4_24_2;
                                    floor_sums[0 + 3] = _uv4_24_3;
                                }
                                int floor_own = 0;
                                #pragma unroll
                                for (int item_63 = 0; item_63 < 4; item_63++) {
                                    floor_own = floor_own + (int)floor_sums[item_63];
                                }
                                int floor_inclusive = floor_own;
                                int _shfl_up_20 = __shfl_up_sync(0xFFFFFFFF, floor_inclusive, 1, 32);
                                int floor_carried = _shfl_up_20;
                                if (lane >= 1) {
                                    floor_inclusive = floor_inclusive + floor_carried;
                                }
                                int _shfl_up_21 = __shfl_up_sync(0xFFFFFFFF, floor_inclusive, 2, 32);
                                int floor_carried_0 = _shfl_up_21;
                                if (lane >= 2) {
                                    floor_inclusive = floor_inclusive + floor_carried_0;
                                }
                                int _shfl_up_22 = __shfl_up_sync(0xFFFFFFFF, floor_inclusive, 4, 32);
                                int floor_carried_1 = _shfl_up_22;
                                if (lane >= 4) {
                                    floor_inclusive = floor_inclusive + floor_carried_1;
                                }
                                int _shfl_up_23 = __shfl_up_sync(0xFFFFFFFF, floor_inclusive, 8, 32);
                                int floor_carried_2 = _shfl_up_23;
                                if (lane >= 8) {
                                    floor_inclusive = floor_inclusive + floor_carried_2;
                                }
                                int _shfl_up_24 = __shfl_up_sync(0xFFFFFFFF, floor_inclusive, 16, 32);
                                int floor_carried_3 = _shfl_up_24;
                                if (lane >= 16) {
                                    floor_inclusive = floor_inclusive + floor_carried_3;
                                }
                                int floor_before = floor_inclusive - floor_own;
                                int floor_group = 0;
                                int floor_group_above = 0;
                                if (floor_before < 2048 && floor_before + floor_own >= 2048) {
                                    int floor_running = floor_before;
                                    int floor_seen = 0;
                                    #pragma unroll
                                    for (int item_64 = 0; item_64 < 4; item_64++) {
                                        int floor_count = (int)floor_sums[3 - item_64];
                                        floor_running = floor_running + floor_count;
                                        if (floor_seen == 0 && floor_running >= 2048) {
                                            floor_group = 127 - lane * 4 - item_64;
                                            floor_group_above = floor_running - floor_count;
                                            floor_seen = 1;
                                        }
                                    }
                                }
                                unsigned int _vote_15 = __ballot_sync(0xFFFFFFFF, floor_before < 2048 && floor_before + floor_own >= 2048);
                                int floor_first = coarse_scan[floor_token];
                                int floor_window_shift = coarse_scan[4 + floor_token];
                                int floor_prefix = 0;
                                int floor_shift = 20;
                                int floor_found = 0;
                                if (_vote_15 != 0) {
                                    int _ffs_5 = __ffs(_vote_15);
                                    int floor_source = _ffs_5 - 1;
                                    int _shfl_15 = __shfl_sync(0xFFFFFFFF, floor_group, floor_source);
                                    floor_group = _shfl_15;
                                    int _shfl_16 = __shfl_sync(0xFFFFFFFF, floor_group_above, floor_source);
                                    floor_group_above = _shfl_16;
                                    int floor_fine = (int)(floor_window_shift == 20) | (int)(floor_group >= 56 && floor_group < 80);
                                    if (floor_fine == 0) {
                                        floor_prefix = floor_first / 32 + floor_group;
                                        floor_found = 1;
                                    }
                                    if (floor_fine != 0) {
                                        int floor_bin = floor_group * 32 + 32 - 1 - lane;
                                        unsigned int floor_value[1];
                                        {
                                            uint32_t _scalar_bits_25;
                                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                                : "=r"(_scalar_bits_25) : "l"((const void*)(SelectState + (264566 + ((parity * 4 + floor_token) * 4096 + floor_bin) * 2))) : "memory");
                                            floor_value[0] = (unsigned int)_scalar_bits_25;
                                        }
                                        int floor_bin_count = (int)floor_value[0];
                                        int floor_bin_inclusive = floor_bin_count;
                                        int _shfl_up_25 = __shfl_up_sync(0xFFFFFFFF, floor_bin_inclusive, 1, 32);
                                        int floor_bin_carried = _shfl_up_25;
                                        if (lane >= 1) {
                                            floor_bin_inclusive = floor_bin_inclusive + floor_bin_carried;
                                        }
                                        int _shfl_up_26 = __shfl_up_sync(0xFFFFFFFF, floor_bin_inclusive, 2, 32);
                                        int floor_bin_carried_0 = _shfl_up_26;
                                        if (lane >= 2) {
                                            floor_bin_inclusive = floor_bin_inclusive + floor_bin_carried_0;
                                        }
                                        int _shfl_up_27 = __shfl_up_sync(0xFFFFFFFF, floor_bin_inclusive, 4, 32);
                                        int floor_bin_carried_1 = _shfl_up_27;
                                        if (lane >= 4) {
                                            floor_bin_inclusive = floor_bin_inclusive + floor_bin_carried_1;
                                        }
                                        int _shfl_up_28 = __shfl_up_sync(0xFFFFFFFF, floor_bin_inclusive, 8, 32);
                                        int floor_bin_carried_2 = _shfl_up_28;
                                        if (lane >= 8) {
                                            floor_bin_inclusive = floor_bin_inclusive + floor_bin_carried_2;
                                        }
                                        int _shfl_up_29 = __shfl_up_sync(0xFFFFFFFF, floor_bin_inclusive, 16, 32);
                                        int floor_bin_carried_3 = _shfl_up_29;
                                        if (lane >= 16) {
                                            floor_bin_inclusive = floor_bin_inclusive + floor_bin_carried_3;
                                        }
                                        int floor_bin_before = floor_group_above + floor_bin_inclusive - floor_bin_count;
                                        unsigned int _vote_16 = __ballot_sync(0xFFFFFFFF, floor_bin_before < 2048 && floor_bin_before + floor_bin_count >= 2048);
                                        if (_vote_16 != 0) {
                                            int _ffs_6 = __ffs(_vote_16);
                                            int floor_lane = _ffs_6 - 1;
                                            int _shfl_17 = __shfl_sync(0xFFFFFFFF, floor_bin, floor_lane);
                                            floor_prefix = floor_first + _shfl_17;
                                            floor_shift = floor_window_shift;
                                            floor_found = 1;
                                        }
                                        if (_vote_16 == 0) {
                                            floor_prefix = floor_first + floor_group * 32;
                                            floor_shift = floor_window_shift;
                                            floor_found = 1;
                                        }
                                    }
                                }
                                if (lane == 0) {
                                    keep_meta[52 + floor_token] = floor_prefix;
                                    keep_meta[56 + floor_token] = floor_shift;
                                    keep_meta[60 + floor_token] = floor_found;
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int listing_half = warp / 4;
                            int listing_key_warp = warp % 4;
                            int listing_lane = tid % 128;
                            unsigned int listing_below = ((unsigned int)1 << (unsigned int)lane) - 1;
                            int rounds_2 = 0;
                            if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                                rounds_2 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                            }
                            int listing_rounds = rounds_2;
                            if ((int)(((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) > 73728) != 0) {
                                asm volatile("cp.async.wait_group 0;");
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                            }
                            int listed_near = 0;
                            int listed_far = 0;
                            int listing_token = listing_half;
                            int listing_prefix = keep_meta[52 + listing_token];
                            unsigned int listing_shift = (unsigned int)keep_meta[56 + listing_token];
                            int listing_live = ((position + listing_token + 1) * (int)(OnlyRow[0] == listing_token) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + listing_token + 1) * (int)(OnlyRow[0] == listing_token) / 128 % 3 == 1) * ((position + listing_token + 1) * (int)(OnlyRow[0] == listing_token) % 128);
                            int listing_long = (int)((position + listing_token + 1) * (int)(OnlyRow[0] == listing_token) > 2048) & (int)(keep_meta[60 + listing_token] != 0);
                            unsigned int listing_hi = 0;
                            if (listing_rounds > lane) {
                                batch_counts[(listing_token * 57 + lane) * 4 + listing_key_warp] = 0;
                                listing_hi = unit_max[(listing_token * 57 + lane) * 4 + listing_key_warp];
                            }
                            int listing_hot = listing_long & (int)(listing_rounds > lane) & (int)(listing_prefix <= (int)(listing_hi >> listing_shift));
                            unsigned int _vote_17 = __ballot_sync(0xFFFFFFFF, listing_hot != 0);
                            unsigned int listing_pending = _vote_17;
                            int listing_kept = 0;
                            #pragma unroll 1
                            for (int _group_1 = 0; _group_1 < 1; _group_1 += 0) {
                                if (listing_pending == 0) {
                                    break;
                                }
                                int _ffs_7 = __ffs(listing_pending);
                                int group_first = _ffs_7 - 1;
                                listing_pending = listing_pending & listing_pending - 1;
                                int member_valid = (int)(listing_pending != 0);
                                int _ffs_8 = __ffs(listing_pending);
                                int _max_29 = ((_ffs_8 - 1) > (group_first) ? (_ffs_8 - 1) : (group_first));
                                int member_round = _max_29;
                                listing_pending = listing_pending & listing_pending - 1;
                                int member_valid_0 = (int)(listing_pending != 0);
                                int _ffs_9 = __ffs(listing_pending);
                                int _max_30 = ((_ffs_9 - 1) > (group_first) ? (_ffs_9 - 1) : (group_first));
                                int member_round_1 = _max_30;
                                listing_pending = listing_pending & listing_pending - 1;
                                int member_valid_2 = (int)(listing_pending != 0);
                                int _ffs_10 = __ffs(listing_pending);
                                int _max_31 = ((_ffs_10 - 1) > (group_first) ? (_ffs_10 - 1) : (group_first));
                                int member_round_3 = _max_31;
                                listing_pending = listing_pending & listing_pending - 1;
                                int unit_index = bid * 128 + listing_lane + group_first * 18432;
                                unsigned int bits_3 = __as_u32(stash[(listing_token * 16 + group_first) * 128 + listing_lane]);
                                if (bits_3 == 2147483648u) {
                                    bits_3 = 0;
                                }
                                unsigned int key_4 = bits_3 | 2147483648u;
                                if ((bits_3 & 2147483648u) != 0) {
                                    key_4 = bits_3 ^ 4294967295u;
                                }
                                unsigned int unit_key = key_4;
                                int unit_keep = 1 & (int)(unit_index < listing_live) & (int)(listing_prefix <= (int)(unit_key >> listing_shift));
                                int unit_index_4 = bid * 128 + listing_lane + member_round * 18432;
                                unsigned int bits_5 = __as_u32(stash[(listing_token * 16 + member_round) * 128 + listing_lane]);
                                if (bits_5 == 2147483648u) {
                                    bits_5 = 0;
                                }
                                unsigned int key_6 = bits_5 | 2147483648u;
                                if ((bits_5 & 2147483648u) != 0) {
                                    key_6 = bits_5 ^ 4294967295u;
                                }
                                unsigned int unit_key_7 = key_6;
                                int unit_keep_8 = member_valid & (int)(unit_index_4 < listing_live) & (int)(listing_prefix <= (int)(unit_key_7 >> listing_shift));
                                int unit_index_9 = bid * 128 + listing_lane + member_round_1 * 18432;
                                unsigned int bits_10 = __as_u32(stash[(listing_token * 16 + member_round_1) * 128 + listing_lane]);
                                if (bits_10 == 2147483648u) {
                                    bits_10 = 0;
                                }
                                unsigned int key_11 = bits_10 | 2147483648u;
                                if ((bits_10 & 2147483648u) != 0) {
                                    key_11 = bits_10 ^ 4294967295u;
                                }
                                unsigned int unit_key_12 = key_11;
                                int unit_keep_13 = member_valid_0 & (int)(unit_index_9 < listing_live) & (int)(listing_prefix <= (int)(unit_key_12 >> listing_shift));
                                int unit_index_14 = bid * 128 + listing_lane + member_round_3 * 18432;
                                unsigned int bits_15 = __as_u32(stash[(listing_token * 16 + member_round_3) * 128 + listing_lane]);
                                if (bits_15 == 2147483648u) {
                                    bits_15 = 0;
                                }
                                unsigned int key_16 = bits_15 | 2147483648u;
                                if ((bits_15 & 2147483648u) != 0) {
                                    key_16 = bits_15 ^ 4294967295u;
                                }
                                unsigned int unit_key_17 = key_16;
                                int unit_keep_18 = member_valid_2 & (int)(unit_index_14 < listing_live) & (int)(listing_prefix <= (int)(unit_key_17 >> listing_shift));
                                unsigned int _vote_18 = __ballot_sync(0xFFFFFFFF, unit_keep != 0);
                                if (unit_keep != 0) {
                                    int _popc_0 = __popc(_vote_18 & listing_below);
                                    int unit_entry = listing_kept + _popc_0;
                                    if (unit_entry < 256) {
                                        int unit_word = (warp * 2 * 256 + unit_entry) * 2;
                                        keep_words[unit_word] = (unsigned int)unit_index;
                                        keep_words[unit_word + 1] = unit_key;
                                    }
                                }
                                int _popc_1 = __popc(_vote_18);
                                listing_kept = listing_kept + _popc_1;
                                unsigned int _vote_19 = __ballot_sync(0xFFFFFFFF, unit_keep_8 != 0);
                                if (unit_keep_8 != 0) {
                                    int _popc_2 = __popc(_vote_19 & listing_below);
                                    int unit_entry_1 = listing_kept + _popc_2;
                                    if (unit_entry_1 < 256) {
                                        int unit_word_1 = (warp * 2 * 256 + unit_entry_1) * 2;
                                        keep_words[unit_word_1] = (unsigned int)unit_index_4;
                                        keep_words[unit_word_1 + 1] = unit_key_7;
                                    }
                                }
                                int _popc_3 = __popc(_vote_19);
                                listing_kept = listing_kept + _popc_3;
                                unsigned int _vote_20 = __ballot_sync(0xFFFFFFFF, unit_keep_13 != 0);
                                if (unit_keep_13 != 0) {
                                    int _popc_4 = __popc(_vote_20 & listing_below);
                                    int unit_entry_2 = listing_kept + _popc_4;
                                    if (unit_entry_2 < 256) {
                                        int unit_word_2 = (warp * 2 * 256 + unit_entry_2) * 2;
                                        keep_words[unit_word_2] = (unsigned int)unit_index_9;
                                        keep_words[unit_word_2 + 1] = unit_key_12;
                                    }
                                }
                                int _popc_5 = __popc(_vote_20);
                                listing_kept = listing_kept + _popc_5;
                                unsigned int _vote_21 = __ballot_sync(0xFFFFFFFF, unit_keep_18 != 0);
                                if (unit_keep_18 != 0) {
                                    int _popc_6 = __popc(_vote_21 & listing_below);
                                    int unit_entry_3 = listing_kept + _popc_6;
                                    if (unit_entry_3 < 256) {
                                        int unit_word_3 = (warp * 2 * 256 + unit_entry_3) * 2;
                                        keep_words[unit_word_3] = (unsigned int)unit_index_14;
                                        keep_words[unit_word_3 + 1] = unit_key_17;
                                    }
                                }
                                int _popc_7 = __popc(_vote_21);
                                listing_kept = listing_kept + _popc_7;
                            }
                            {
                                listed_near = listing_kept;
                            }
                            int listing_token_0 = 2 + listing_half;
                            int listing_prefix_1 = keep_meta[52 + listing_token_0];
                            unsigned int listing_shift_2 = (unsigned int)keep_meta[56 + listing_token_0];
                            int listing_live_3 = ((position + listing_token_0 + 1) * (int)(OnlyRow[0] == listing_token_0) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + listing_token_0 + 1) * (int)(OnlyRow[0] == listing_token_0) / 128 % 3 == 1) * ((position + listing_token_0 + 1) * (int)(OnlyRow[0] == listing_token_0) % 128);
                            int listing_long_4 = (int)((position + listing_token_0 + 1) * (int)(OnlyRow[0] == listing_token_0) > 2048) & (int)(keep_meta[60 + listing_token_0] != 0);
                            unsigned int listing_hi_5 = 0;
                            if (listing_rounds > lane) {
                                batch_counts[(listing_token_0 * 57 + lane) * 4 + listing_key_warp] = 0;
                                listing_hi_5 = unit_max[(listing_token_0 * 57 + lane) * 4 + listing_key_warp];
                            }
                            int listing_hot_6 = listing_long_4 & (int)(listing_rounds > lane) & (int)(listing_prefix_1 <= (int)(listing_hi_5 >> listing_shift_2));
                            unsigned int _vote_22 = __ballot_sync(0xFFFFFFFF, listing_hot_6 != 0);
                            unsigned int listing_pending_7 = _vote_22;
                            int listing_kept_8 = 0;
                            #pragma unroll 1
                            for (int _group_2 = 0; _group_2 < 1; _group_2 += 0) {
                                if (listing_pending_7 == 0) {
                                    break;
                                }
                                int _ffs_11 = __ffs(listing_pending_7);
                                int group_first_1 = _ffs_11 - 1;
                                listing_pending_7 = listing_pending_7 & listing_pending_7 - 1;
                                int member_valid_1 = (int)(listing_pending_7 != 0);
                                int _ffs_12 = __ffs(listing_pending_7);
                                int _max_32 = ((_ffs_12 - 1) > (group_first_1) ? (_ffs_12 - 1) : (group_first_1));
                                int member_round_2 = _max_32;
                                listing_pending_7 = listing_pending_7 & listing_pending_7 - 1;
                                int member_valid_0_1 = (int)(listing_pending_7 != 0);
                                int _ffs_13 = __ffs(listing_pending_7);
                                int _max_33 = ((_ffs_13 - 1) > (group_first_1) ? (_ffs_13 - 1) : (group_first_1));
                                int member_round_1_1 = _max_33;
                                listing_pending_7 = listing_pending_7 & listing_pending_7 - 1;
                                int member_valid_2_1 = (int)(listing_pending_7 != 0);
                                int _ffs_14 = __ffs(listing_pending_7);
                                int _max_34 = ((_ffs_14 - 1) > (group_first_1) ? (_ffs_14 - 1) : (group_first_1));
                                int member_round_3_1 = _max_34;
                                listing_pending_7 = listing_pending_7 & listing_pending_7 - 1;
                                int unit_index_1 = bid * 128 + listing_lane + group_first_1 * 18432;
                                unsigned int bits_4 = __as_u32(stash[(listing_token_0 * 16 + group_first_1) * 128 + listing_lane]);
                                if (bits_4 == 2147483648u) {
                                    bits_4 = 0;
                                }
                                unsigned int key_5 = bits_4 | 2147483648u;
                                if ((bits_4 & 2147483648u) != 0) {
                                    key_5 = bits_4 ^ 4294967295u;
                                }
                                unsigned int unit_key_1 = key_5;
                                int unit_keep_1 = 1 & (int)(unit_index_1 < listing_live_3) & (int)(listing_prefix_1 <= (int)(unit_key_1 >> listing_shift_2));
                                int unit_index_4_1 = bid * 128 + listing_lane + member_round_2 * 18432;
                                unsigned int bits_5_1 = __as_u32(stash[(listing_token_0 * 16 + member_round_2) * 128 + listing_lane]);
                                if (bits_5_1 == 2147483648u) {
                                    bits_5_1 = 0;
                                }
                                unsigned int key_6_1 = bits_5_1 | 2147483648u;
                                if ((bits_5_1 & 2147483648u) != 0) {
                                    key_6_1 = bits_5_1 ^ 4294967295u;
                                }
                                unsigned int unit_key_7_1 = key_6_1;
                                int unit_keep_8_1 = member_valid_1 & (int)(unit_index_4_1 < listing_live_3) & (int)(listing_prefix_1 <= (int)(unit_key_7_1 >> listing_shift_2));
                                int unit_index_9_1 = bid * 128 + listing_lane + member_round_1_1 * 18432;
                                unsigned int bits_10_1 = __as_u32(stash[(listing_token_0 * 16 + member_round_1_1) * 128 + listing_lane]);
                                if (bits_10_1 == 2147483648u) {
                                    bits_10_1 = 0;
                                }
                                unsigned int key_11_1 = bits_10_1 | 2147483648u;
                                if ((bits_10_1 & 2147483648u) != 0) {
                                    key_11_1 = bits_10_1 ^ 4294967295u;
                                }
                                unsigned int unit_key_12_1 = key_11_1;
                                int unit_keep_13_1 = member_valid_0_1 & (int)(unit_index_9_1 < listing_live_3) & (int)(listing_prefix_1 <= (int)(unit_key_12_1 >> listing_shift_2));
                                int unit_index_14_1 = bid * 128 + listing_lane + member_round_3_1 * 18432;
                                unsigned int bits_15_1 = __as_u32(stash[(listing_token_0 * 16 + member_round_3_1) * 128 + listing_lane]);
                                if (bits_15_1 == 2147483648u) {
                                    bits_15_1 = 0;
                                }
                                unsigned int key_16_1 = bits_15_1 | 2147483648u;
                                if ((bits_15_1 & 2147483648u) != 0) {
                                    key_16_1 = bits_15_1 ^ 4294967295u;
                                }
                                unsigned int unit_key_17_1 = key_16_1;
                                int unit_keep_18_1 = member_valid_2_1 & (int)(unit_index_14_1 < listing_live_3) & (int)(listing_prefix_1 <= (int)(unit_key_17_1 >> listing_shift_2));
                                unsigned int _vote_23 = __ballot_sync(0xFFFFFFFF, unit_keep_1 != 0);
                                if (unit_keep_1 != 0) {
                                    int _popc_8 = __popc(_vote_23 & listing_below);
                                    int unit_entry_4 = listing_kept_8 + _popc_8;
                                    if (unit_entry_4 < 256) {
                                        int unit_word_4 = ((warp * 2 + 1) * 256 + unit_entry_4) * 2;
                                        keep_words[unit_word_4] = (unsigned int)unit_index_1;
                                        keep_words[unit_word_4 + 1] = unit_key_1;
                                    }
                                }
                                int _popc_9 = __popc(_vote_23);
                                listing_kept_8 = listing_kept_8 + _popc_9;
                                unsigned int _vote_24 = __ballot_sync(0xFFFFFFFF, unit_keep_8_1 != 0);
                                if (unit_keep_8_1 != 0) {
                                    int _popc_10 = __popc(_vote_24 & listing_below);
                                    int unit_entry_5 = listing_kept_8 + _popc_10;
                                    if (unit_entry_5 < 256) {
                                        int unit_word_5 = ((warp * 2 + 1) * 256 + unit_entry_5) * 2;
                                        keep_words[unit_word_5] = (unsigned int)unit_index_4_1;
                                        keep_words[unit_word_5 + 1] = unit_key_7_1;
                                    }
                                }
                                int _popc_11 = __popc(_vote_24);
                                listing_kept_8 = listing_kept_8 + _popc_11;
                                unsigned int _vote_25 = __ballot_sync(0xFFFFFFFF, unit_keep_13_1 != 0);
                                if (unit_keep_13_1 != 0) {
                                    int _popc_12 = __popc(_vote_25 & listing_below);
                                    int unit_entry_6 = listing_kept_8 + _popc_12;
                                    if (unit_entry_6 < 256) {
                                        int unit_word_6 = ((warp * 2 + 1) * 256 + unit_entry_6) * 2;
                                        keep_words[unit_word_6] = (unsigned int)unit_index_9_1;
                                        keep_words[unit_word_6 + 1] = unit_key_12_1;
                                    }
                                }
                                int _popc_13 = __popc(_vote_25);
                                listing_kept_8 = listing_kept_8 + _popc_13;
                                unsigned int _vote_26 = __ballot_sync(0xFFFFFFFF, unit_keep_18_1 != 0);
                                if (unit_keep_18_1 != 0) {
                                    int _popc_14 = __popc(_vote_26 & listing_below);
                                    int unit_entry_7 = listing_kept_8 + _popc_14;
                                    if (unit_entry_7 < 256) {
                                        int unit_word_7 = ((warp * 2 + 1) * 256 + unit_entry_7) * 2;
                                        keep_words[unit_word_7] = (unsigned int)unit_index_14_1;
                                        keep_words[unit_word_7 + 1] = unit_key_17_1;
                                    }
                                }
                                int _popc_15 = __popc(_vote_26);
                                listing_kept_8 = listing_kept_8 + _popc_15;
                            }
                            {
                                listed_far = listing_kept_8;
                            }
                            if (lane == 0) {
                                keep_meta[warp * 2] = listed_near;
                                keep_meta[warp * 2 + 1] = listed_far;
                                if (listed_near > 256 || listed_far > 256) {
                                    keep_meta[18] = 0;
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            prelist_near = listed_near;
                            prelist_far = listed_far;
                        }
                        if (prelisted == 0) {
                            if (warp < 4) {
                                int shard_token = warp;
                                unsigned int launch_epoch = epoch_slot[0];
                                unsigned int shard_generation = launch_epoch + 1;
                                int shard_first_group = 124 - lane * 4;
                                unsigned int shard_sums[12];
                                {
                                    uint32_t _uv4_26_0;
                                    uint32_t _uv4_26_1;
                                    uint32_t _uv4_26_2;
                                    uint32_t _uv4_26_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_uv4_26_0), "=r"(_uv4_26_1), "=r"(_uv4_26_2), "=r"(_uv4_26_3) : "l"((const void*)(SelectState + (263520 + (parity * 4 + shard_token) * 128 + shard_first_group))) : "memory");
                                    shard_sums[4 + 0] = _uv4_26_0;
                                    shard_sums[4 + 1] = _uv4_26_1;
                                    shard_sums[4 + 2] = _uv4_26_2;
                                    shard_sums[4 + 3] = _uv4_26_3;
                                }
                                for (int _poll = 0; _poll < 1; _poll += 0) {
                                    int hist_ready_bits = 1;
                                    #pragma unroll
                                    for (int item_65 = 0; item_65 < 4; item_65++) {
                                        unsigned long long hist_word = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity * 3 * 4 + shard_token) * 4224 + (4096 + shard_first_group + item_65)) * 8)))[0];
                                        shard_sums[item_65] = (unsigned int)hist_word;
                                        hist_ready_bits = hist_ready_bits & (int)((unsigned int)(hist_word >> 32) == shard_generation);
                                    }
                                    int _vote_27 = __all_sync(0xFFFFFFFF, hist_ready_bits != 0);
                                    if (_vote_27 != 0) {
                                        break;
                                    }
                                }
                                for (int _poll_1 = 0; _poll_1 < 1; _poll_1 += 0) {
                                    int hist_ready_bits_1 = 1;
                                    #pragma unroll
                                    for (int item_66 = 0; item_66 < 4; item_66++) {
                                        unsigned long long hist_word_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity * 3 + 2) * 4 + shard_token) * 4224 + (4096 + shard_first_group + item_66)) * 8)))[0];
                                        shard_sums[8 + item_66] = (unsigned int)hist_word_1;
                                        hist_ready_bits_1 = hist_ready_bits_1 & (int)((unsigned int)(hist_word_1 >> 32) == shard_generation);
                                    }
                                    int _vote_28 = __all_sync(0xFFFFFFFF, hist_ready_bits_1 != 0);
                                    if (_vote_28 != 0) {
                                        break;
                                    }
                                }
                                unsigned int total_sums[4];
                                #pragma unroll
                                for (int item_67 = 0; item_67 < 4; item_67++) {
                                    total_sums[item_67] = shard_sums[item_67];
                                    total_sums[item_67] = total_sums[item_67] + shard_sums[4 + item_67];
                                    total_sums[item_67] = total_sums[item_67] + shard_sums[8 + item_67];
                                }
                                int shard_own = 0;
                                #pragma unroll
                                for (int item_68 = 0; item_68 < 4; item_68++) {
                                    shard_own = shard_own + (int)total_sums[item_68];
                                }
                                int shard_inclusive = shard_own;
                                int _shfl_up_30 = __shfl_up_sync(0xFFFFFFFF, shard_inclusive, 1, 32);
                                int shard_carried = _shfl_up_30;
                                if (lane >= 1) {
                                    shard_inclusive = shard_inclusive + shard_carried;
                                }
                                int _shfl_up_31 = __shfl_up_sync(0xFFFFFFFF, shard_inclusive, 2, 32);
                                int shard_carried_0 = _shfl_up_31;
                                if (lane >= 2) {
                                    shard_inclusive = shard_inclusive + shard_carried_0;
                                }
                                int _shfl_up_32 = __shfl_up_sync(0xFFFFFFFF, shard_inclusive, 4, 32);
                                int shard_carried_1 = _shfl_up_32;
                                if (lane >= 4) {
                                    shard_inclusive = shard_inclusive + shard_carried_1;
                                }
                                int _shfl_up_33 = __shfl_up_sync(0xFFFFFFFF, shard_inclusive, 8, 32);
                                int shard_carried_2 = _shfl_up_33;
                                if (lane >= 8) {
                                    shard_inclusive = shard_inclusive + shard_carried_2;
                                }
                                int _shfl_up_34 = __shfl_up_sync(0xFFFFFFFF, shard_inclusive, 16, 32);
                                int shard_carried_3 = _shfl_up_34;
                                if (lane >= 16) {
                                    shard_inclusive = shard_inclusive + shard_carried_3;
                                }
                                int shard_before = shard_inclusive - shard_own;
                                int shard_group = 0;
                                int shard_group_above = 0;
                                int shard_group_count = 0;
                                if (shard_before < 2048 && shard_before + shard_own >= 2048) {
                                    int shard_running = shard_before;
                                    int shard_found = 0;
                                    #pragma unroll
                                    for (int item_69 = 0; item_69 < 4; item_69++) {
                                        int shard_count = (int)total_sums[3 - item_69];
                                        shard_running = shard_running + shard_count;
                                        if (shard_found == 0 && shard_running >= 2048) {
                                            shard_group = 127 - lane * 4 - item_69;
                                            shard_group_above = shard_running - shard_count;
                                            shard_group_count = shard_count;
                                            shard_found = 1;
                                        }
                                    }
                                }
                                unsigned int _vote_29 = __ballot_sync(0xFFFFFFFF, shard_before < 2048 && shard_before + shard_own >= 2048);
                                int shard_window_first = coarse_scan[shard_token];
                                int shard_window_shift = coarse_scan[4 + shard_token];
                                if (_vote_29 != 0) {
                                    int _ffs_15 = __ffs(_vote_29);
                                    int shard_source_lane = _ffs_15 - 1;
                                    int _shfl_18 = __shfl_sync(0xFFFFFFFF, shard_group, shard_source_lane);
                                    shard_group = _shfl_18;
                                    int _shfl_19 = __shfl_sync(0xFFFFFFFF, shard_group_above, shard_source_lane);
                                    shard_group_above = _shfl_19;
                                    int _shfl_20 = __shfl_sync(0xFFFFFFFF, shard_group_count, shard_source_lane);
                                    shard_group_count = _shfl_20;
                                    int shard_fine = (int)(shard_window_shift == 20) | (int)(shard_group >= 56 && shard_group < 80);
                                    unsigned int rank_above[3];
                                    unsigned int rank_count[3];
                                    unsigned int part_above = 0;
                                    unsigned int part_at = 0;
                                    #pragma unroll
                                    for (int item_70 = 0; item_70 < 4; item_70++) {
                                        int item_group = shard_first_group + item_70;
                                        part_above = part_above + shard_sums[item_70] * (unsigned int)(item_group > shard_group);
                                        part_at = part_at + shard_sums[item_70] * (unsigned int)(item_group == shard_group);
                                    }
                                    unsigned int _warp_redux_u32_13;
                                    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_13) : "r"(part_above));
                                    rank_above[0] = _warp_redux_u32_13;
                                    unsigned int _warp_redux_u32_14;
                                    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_14) : "r"(part_at));
                                    rank_count[0] = _warp_redux_u32_14;
                                    unsigned int part_above_0 = 0;
                                    unsigned int part_at_1 = 0;
                                    #pragma unroll
                                    for (int item_71 = 0; item_71 < 4; item_71++) {
                                        int item_group_1 = shard_first_group + item_71;
                                        part_above_0 = part_above_0 + shard_sums[4 + item_71] * (unsigned int)(item_group_1 > shard_group);
                                        part_at_1 = part_at_1 + shard_sums[4 + item_71] * (unsigned int)(item_group_1 == shard_group);
                                    }
                                    unsigned int _warp_redux_u32_15;
                                    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_15) : "r"(part_above_0));
                                    rank_above[1] = _warp_redux_u32_15;
                                    unsigned int _warp_redux_u32_16;
                                    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_16) : "r"(part_at_1));
                                    rank_count[1] = _warp_redux_u32_16;
                                    unsigned int part_above_2 = 0;
                                    unsigned int part_at_3 = 0;
                                    #pragma unroll
                                    for (int item_72 = 0; item_72 < 4; item_72++) {
                                        int item_group_2 = shard_first_group + item_72;
                                        part_above_2 = part_above_2 + shard_sums[8 + item_72] * (unsigned int)(item_group_2 > shard_group);
                                        part_at_3 = part_at_3 + shard_sums[8 + item_72] * (unsigned int)(item_group_2 == shard_group);
                                    }
                                    unsigned int _warp_redux_u32_17;
                                    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_17) : "r"(part_above_2));
                                    rank_above[2] = _warp_redux_u32_17;
                                    unsigned int _warp_redux_u32_18;
                                    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_18) : "r"(part_at_3));
                                    rank_count[2] = _warp_redux_u32_18;
                                    int bucket_prefix = shard_window_first / 32 + shard_group;
                                    int bucket_above = shard_group_above;
                                    int bucket_end = (int)(shard_group == 127);
                                    int bucket_shift = 20;
                                    int bucket_size = shard_group_count;
                                    if (shard_fine != 0) {
                                        int shard_bin = shard_group * 32 + 32 - 1 - lane;
                                        unsigned int bin_values[3];
                                        {
                                            uint32_t _scalar_bits_27;
                                            asm volatile("ld.global.cg.b32 %0, [%1];"
                                                : "=r"(_scalar_bits_27) : "l"((const void*)(SelectState + (264566 + ((parity * 4 + shard_token) * 4096 + shard_bin) * 2))) : "memory");
                                            bin_values[1] = (unsigned int)_scalar_bits_27;
                                        }
                                        unsigned int bounds_uppers[3];
                                        for (int _poll_2 = 0; _poll_2 < 1; _poll_2 += 0) {
                                            unsigned long long bin_word_polled = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity * 3 * 4 + shard_token) * 4224 + shard_bin) * 8)))[0];
                                            bin_values[0] = (unsigned int)bin_word_polled & 1048575;
                                            bounds_uppers[0] = (unsigned int)(bin_word_polled >> 20) & 1048575;
                                            int _vote_30 = __all_sync(0xFFFFFFFF, (int)((unsigned int)(bin_word_polled >> 40) == (shard_generation & 16777215)) != 0);
                                            if (_vote_30 != 0) {
                                                break;
                                            }
                                        }
                                        for (int _poll_3 = 0; _poll_3 < 1; _poll_3 += 0) {
                                            unsigned long long bin_word_polled_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity * 3 + 2) * 4 + shard_token) * 4224 + shard_bin) * 8)))[0];
                                            bin_values[2] = (unsigned int)bin_word_polled_1 & 1048575;
                                            bounds_uppers[2] = (unsigned int)(bin_word_polled_1 >> 20) & 1048575;
                                            int _vote_31 = __all_sync(0xFFFFFFFF, (int)((unsigned int)(bin_word_polled_1 >> 40) == (shard_generation & 16777215)) != 0);
                                            if (_vote_31 != 0) {
                                                break;
                                            }
                                        }
                                        int shard_bin_count = 0;
                                        shard_bin_count = shard_bin_count + (int)bin_values[0];
                                        shard_bin_count = shard_bin_count + (int)bin_values[1];
                                        shard_bin_count = shard_bin_count + (int)bin_values[2];
                                        int shard_bin_inclusive = shard_bin_count;
                                        int _shfl_up_35 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive, 1, 32);
                                        int shard_bin_carried = _shfl_up_35;
                                        if (lane >= 1) {
                                            shard_bin_inclusive = shard_bin_inclusive + shard_bin_carried;
                                        }
                                        int _shfl_up_36 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive, 2, 32);
                                        int shard_bin_carried_0 = _shfl_up_36;
                                        if (lane >= 2) {
                                            shard_bin_inclusive = shard_bin_inclusive + shard_bin_carried_0;
                                        }
                                        int _shfl_up_37 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive, 4, 32);
                                        int shard_bin_carried_1 = _shfl_up_37;
                                        if (lane >= 4) {
                                            shard_bin_inclusive = shard_bin_inclusive + shard_bin_carried_1;
                                        }
                                        int _shfl_up_38 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive, 8, 32);
                                        int shard_bin_carried_2 = _shfl_up_38;
                                        if (lane >= 8) {
                                            shard_bin_inclusive = shard_bin_inclusive + shard_bin_carried_2;
                                        }
                                        int _shfl_up_39 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive, 16, 32);
                                        int shard_bin_carried_3 = _shfl_up_39;
                                        if (lane >= 16) {
                                            shard_bin_inclusive = shard_bin_inclusive + shard_bin_carried_3;
                                        }
                                        int shard_bin_before = shard_group_above + shard_bin_inclusive - shard_bin_count;
                                        unsigned int _vote_32 = __ballot_sync(0xFFFFFFFF, shard_bin_before < 2048 && shard_bin_before + shard_bin_count >= 2048);
                                        int _ffs_16 = __ffs(_vote_32);
                                        int bin_lane = _ffs_16 - 1;
                                        int _shfl_21 = __shfl_sync(0xFFFFFFFF, shard_bin, bin_lane);
                                        bucket_prefix = shard_window_first + _shfl_21;
                                        int _shfl_22 = __shfl_sync(0xFFFFFFFF, shard_bin_before, bin_lane);
                                        bucket_above = _shfl_22;
                                        int _shfl_23 = __shfl_sync(0xFFFFFFFF, shard_bin, bin_lane);
                                        bucket_end = (int)(shard_window_shift != 20 && _shfl_23 == 4095);
                                        bucket_shift = shard_window_shift;
                                        int _shfl_24 = __shfl_sync(0xFFFFFFFF, shard_bin_count, bin_lane);
                                        bucket_size = _shfl_24;
                                        unsigned int _warp_redux_u32_19;
                                        asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_19) : "r"(bin_values[0] * (unsigned int)(bin_lane > lane)));
                                        rank_above[0] = rank_above[0] + _warp_redux_u32_19;
                                        unsigned int _shfl_25 = __shfl_sync(0xFFFFFFFF, bin_values[0], bin_lane);
                                        rank_count[0] = _shfl_25;
                                        unsigned int _warp_redux_u32_20;
                                        asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_20) : "r"(bin_values[1] * (unsigned int)(bin_lane > lane)));
                                        rank_above[1] = rank_above[1] + _warp_redux_u32_20;
                                        unsigned int _shfl_26 = __shfl_sync(0xFFFFFFFF, bin_values[1], bin_lane);
                                        rank_count[1] = _shfl_26;
                                        unsigned int _warp_redux_u32_21;
                                        asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_21) : "r"(bin_values[2] * (unsigned int)(bin_lane > lane)));
                                        rank_above[2] = rank_above[2] + _warp_redux_u32_21;
                                        unsigned int _shfl_27 = __shfl_sync(0xFFFFFFFF, bin_values[2], bin_lane);
                                        rank_count[2] = _shfl_27;
                                    }
                                    unsigned int first_slot = 0;
                                    unsigned int lower_above = 0;
                                    first_slot = first_slot + rank_count[0];
                                    lower_above = lower_above + rank_above[0];
                                    if (lane == 0) {
                                        batch_bounds[shard_token * 8] = bucket_prefix;
                                        batch_bounds[shard_token * 8 + 1] = bucket_above;
                                        batch_bounds[shard_token * 8 + 2] = bucket_end;
                                        batch_bounds[shard_token * 8 + 3] = bucket_shift;
                                        batch_bounds[shard_token * 8 + 4] = bucket_size;
                                        batch_bounds[shard_token * 8 + 5] = (int)first_slot;
                                        batch_bounds[shard_token * 8 + 6] = (int)rank_count[1];
                                        batch_bounds[shard_token * 8 + 7] = (int)lower_above;
                                    }
                                }
                            }
                        }
                        if (prelisted != 0) {
                            asm volatile("barrier.sync 11, 384;" ::: "memory");
                            if (tid < 32) {
                                batch_bounds[tid] = loader_bounds[tid];
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (tid < 4) {
                            int direct_now_4 = 0;
                            direct_now_4 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                            int pushable_end = batch_bounds[tid * 8 + 2];
                            int pushable_size = batch_bounds[tid * 8 + 4];
                            near_meta[tid] = direct_now_4 & (int)((position + tid + 1) * (int)(OnlyRow[0] == tid) > 2048) & (int)(pushable_end == 0 && pushable_size <= 16240);
                        }
                        if (bid == 0 && tid < 4) {
                            int shard_word = 32800 + tid * 8208 + 160 + parity * 8;
                            int shard_end = batch_bounds[tid * 8 + 2];
                            int shard_above = batch_bounds[tid * 8 + 1];
                            int shard_size = batch_bounds[tid * 8 + 4];
                            int shard_first_slot = batch_bounds[tid * 8 + 5];
                            int shard_count_1 = batch_bounds[tid * 8 + 6];
                            int shard_lower = batch_bounds[tid * 8 + 7];
                            SelectState[shard_word] = (unsigned int)shard_above;
                            int _max_35 = ((shard_size) > (shard_end * 16241) ? (shard_size) : (shard_end * 16241));
                            SelectState[shard_word + 1] = (unsigned int)_max_35;
                            SelectState[shard_word + 2] = (unsigned int)shard_first_slot;
                            SelectState[shard_word + 3] = (unsigned int)shard_count_1;
                            SelectState[shard_word + 4] = (unsigned int)shard_lower;
                            unsigned int launch_epoch_1 = epoch_slot[0];
                            unsigned long long early_tag = (unsigned long long)(launch_epoch_1 + 1) << 32;
                            int _max_36 = ((shard_size) > (shard_end * 16241) ? (shard_size) : (shard_end * 16241));
                            int _min_10 = ((_max_36) < (16241) ? (_max_36) : (16241));
                            int early_size = _min_10;
                            unsigned long long early_bucket = early_tag | (unsigned long long)((unsigned int)shard_above | (unsigned int)early_size << 16);
                            unsigned long long early_slots = early_tag | (unsigned long long)((unsigned int)shard_first_slot & 65535 | ((unsigned int)shard_count_1 & 65535) << 16);
                            reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity * 3 + 1) * 4 + tid) * 4224 * 8)))[0] = early_bucket;
                            reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity * 3 + 1) * 4 + tid) * 4224 + 1) * 8)))[0] = early_slots;
                        }
                        int half_1 = warp / 4;
                        int key_warp = warp % 4;
                        int key_lane = tid % 128;
                        unsigned int lanes_below = ((unsigned int)1 << (unsigned int)lane) - 1;
                        int rounds_3 = 0;
                        if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                            rounds_3 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                        }
                        int rounds_4 = rounds_3;
                        int slow_rounds = rounds_4;
                        int bound_digit[2];
                        unsigned int bound_shift[2];
                        int bound_long[2];
                        int token_3 = half_1;
                        bound_digit[0] = batch_bounds[token_3 * 8];
                        bound_shift[0] = (unsigned int)batch_bounds[token_3 * 8 + 3];
                        int selecting = (int)(token_3 < 4) & (int)((position + token_3 + 1) * (int)(OnlyRow[0] == token_3) > 2048);
                        bound_long[0] = selecting;
                        int token_5 = 2 + half_1;
                        bound_digit[1] = batch_bounds[token_5 * 8];
                        bound_shift[1] = (unsigned int)batch_bounds[token_5 * 8 + 3];
                        int selecting_6 = (int)(token_5 < 4) & (int)((position + token_5 + 1) * (int)(OnlyRow[0] == token_5) > 2048);
                        bound_long[1] = selecting_6;
                        int use_lists = (int)(position + 4 > 65536);
                        int kept_near = 0;
                        int kept_far = 0;
                        if (prelisted != 0) {
                            if (tid < 4) {
                                if ((position + tid + 1) * (int)(OnlyRow[0] == tid) > 2048) {
                                    if (keep_meta[60 + tid] == 0 || batch_bounds[tid * 8 + 4] == 0) {
                                        keep_meta[18] = 0;
                                    }
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int prelist_ok = keep_meta[18];
                            if (tid == 0) {
                                keep_meta[17] = prelist_ok;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            if (prelist_ok != 0) {
                                kept_near = prelist_near;
                                kept_far = prelist_far;
                                slow_rounds = 0;
                            }
                        }
                        for (int _attempt = 0; _attempt < 2; _attempt++) {
                            for (int window = 0; window < slow_rounds; window += 16) {
                                if ((int)(((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) > 73728) != 0) {
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    #pragma unroll
                                    for (int part_5 = 0; part_5 < 8; part_5++) {
                                        int chunk_6 = tid + part_5 * 256;
                                        int token_0 = chunk_6 / 512;
                                        int rnd_2 = window + chunk_6 / 32 % 16;
                                        int column_4 = chunk_6 % 32 * 4;
                                        asm volatile(
                                            "{\n\t"
                                            ".reg .pred p;\n\t"
                                            "setp.ne.b32 p, %0, 0;\n\t"
                                            "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                            "}"
                                            :: "r"((token_0 < 4 && rnd_2 < rounds_4) ? 1 : 0), "r"(stash_addr + (unsigned int)(chunk_6 * 16)), "l"(Scores + (token_0 * score_stride + (((rnd_2 * 18432 + bid * 128) / 128 * 3 + 1) * 128 + (rnd_2 * 18432 + bid * 128) % 128) + column_4)));
                                    }
                                    asm volatile("cp.async.commit_group;");
                                    asm volatile("cp.async.wait_group 0;");
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                }
                                int _min_11 = ((window + 16) < (rounds_4) ? (window + 16) : (rounds_4));
                                int window_end = _min_11;
                                unsigned int largest_near = 0;
                                unsigned int inverted_near = 0;
                                unsigned int largest_far = 0;
                                unsigned int inverted_far = 0;
                                int token_0_1 = half_1;
                                int probe_round = window + lane;
                                unsigned int probe_hi = 0;
                                if (probe_round < window_end) {
                                    probe_hi = unit_max[(token_0_1 * 57 + probe_round) * 4 + key_warp];
                                }
                                int hot = (int)(bound_long[0] != 0) & (int)(probe_round < window_end) & (int)(bound_digit[0] <= (int)(probe_hi >> bound_shift[0]));
                                if (hot == 0 && probe_round < window_end) {
                                    {
                                        batch_counts[(token_0_1 * 57 + probe_round) * 4 + key_warp] = 0;
                                    }
                                    batch_cands[(token_0_1 * 16 + lane) * 4 + key_warp] = 0;
                                }
                                unsigned int _vote_33 = __ballot_sync(0xFFFFFFFF, hot != 0);
                                unsigned int pending_1 = _vote_33;
                                #pragma unroll 1
                                for (int _unit = 0; _unit < 1; _unit += 0) {
                                    if (pending_1 == 0) {
                                        break;
                                    }
                                    int _ffs_17 = __ffs(pending_1);
                                    int rnd_3 = window + _ffs_17 - 1;
                                    pending_1 = pending_1 & pending_1 - 1;
                                    int index = bid * 128 + key_lane + rnd_3 * 18432;
                                    int valid = bound_long[0] & (int)(index < ((position + token_0_1 + 1) * (int)(OnlyRow[0] == token_0_1) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + token_0_1 + 1) * (int)(OnlyRow[0] == token_0_1) / 128 % 3 == 1) * ((position + token_0_1 + 1) * (int)(OnlyRow[0] == token_0_1) % 128));
                                    unsigned int bits_6 = __as_u32(stash[(token_0_1 * 16 + (rnd_3 - window)) * 128 + key_lane]);
                                    if (bits_6 == 2147483648u) {
                                        bits_6 = 0;
                                    }
                                    unsigned int key_7 = bits_6 | 2147483648u;
                                    if ((bits_6 & 2147483648u) != 0) {
                                        key_7 = bits_6 ^ 4294967295u;
                                    }
                                    unsigned int key_0 = key_7;
                                    int bucket = (int)(key_0 >> bound_shift[0]);
                                    int above = valid & (int)(bucket > bound_digit[0]);
                                    int inside = valid & (int)(bucket == bound_digit[0]);
                                    int keep_it = above | inside;
                                    int _vote_34 = __any_sync(0xFFFFFFFF, keep_it != 0);
                                    int count_above = 0;
                                    int count_inside = 0;
                                    if (_vote_34 != 0) {
                                        unsigned int _vote_35 = __ballot_sync(0xFFFFFFFF, above != 0);
                                        unsigned int _vote_36 = __ballot_sync(0xFFFFFFFF, inside != 0);
                                        int _popc_16 = __popc(_vote_35);
                                        count_above = _popc_16;
                                        int _popc_17 = __popc(_vote_36);
                                        count_inside = _popc_17;
                                        if (use_lists != 0) {
                                            int kept_count = kept_near;
                                            if (keep_it != 0) {
                                                int _popc_18 = __popc((_vote_35 | _vote_36) & lanes_below);
                                                int entry_index = kept_count + _popc_18;
                                                if (entry_index < 256) {
                                                    int entry_word = (warp * 2 * 256 + entry_index) * 2;
                                                    keep_words[entry_word] = (unsigned int)index;
                                                    keep_words[entry_word + 1] = key_0;
                                                }
                                            }
                                            {
                                                int _popc_19 = __popc(_vote_35 | _vote_36);
                                                kept_near = kept_near + _popc_19;
                                            }
                                        }
                                        unsigned int kept = (unsigned int)inside;
                                        {
                                            unsigned int _max_37 = ((largest_near) > (key_0 * kept) ? (largest_near) : (key_0 * kept));
                                            largest_near = _max_37;
                                            unsigned int _max_38 = ((inverted_near) > ((key_0 ^ 4294967295u) * kept) ? (inverted_near) : ((key_0 ^ 4294967295u) * kept));
                                            inverted_near = _max_38;
                                        }
                                    }
                                    if (lane == 0) {
                                        {
                                            batch_counts[(token_0_1 * 57 + rnd_3) * 4 + key_warp] = count_above;
                                        }
                                        batch_cands[(token_0_1 * 16 + rnd_3 - window) * 4 + key_warp] = count_inside;
                                    }
                                }
                                int token_1_1 = 2 + half_1;
                                int probe_round_2 = window + lane;
                                unsigned int probe_hi_3 = 0;
                                if (probe_round_2 < window_end) {
                                    probe_hi_3 = unit_max[(token_1_1 * 57 + probe_round_2) * 4 + key_warp];
                                }
                                int hot_4 = (int)(bound_long[1] != 0) & (int)(probe_round_2 < window_end) & (int)(bound_digit[1] <= (int)(probe_hi_3 >> bound_shift[1]));
                                if (hot_4 == 0 && probe_round_2 < window_end) {
                                    {
                                        batch_counts[(token_1_1 * 57 + probe_round_2) * 4 + key_warp] = 0;
                                    }
                                    batch_cands[(token_1_1 * 16 + lane) * 4 + key_warp] = 0;
                                }
                                unsigned int _vote_37 = __ballot_sync(0xFFFFFFFF, hot_4 != 0);
                                unsigned int pending_5 = _vote_37;
                                #pragma unroll 1
                                for (int _unit_1 = 0; _unit_1 < 1; _unit_1 += 0) {
                                    if (pending_5 == 0) {
                                        break;
                                    }
                                    int _ffs_18 = __ffs(pending_5);
                                    int rnd_4 = window + _ffs_18 - 1;
                                    pending_5 = pending_5 & pending_5 - 1;
                                    int index_1 = bid * 128 + key_lane + rnd_4 * 18432;
                                    int valid_1 = bound_long[1] & (int)(index_1 < ((position + token_1_1 + 1) * (int)(OnlyRow[0] == token_1_1) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + token_1_1 + 1) * (int)(OnlyRow[0] == token_1_1) / 128 % 3 == 1) * ((position + token_1_1 + 1) * (int)(OnlyRow[0] == token_1_1) % 128));
                                    unsigned int bits_7 = __as_u32(stash[(token_1_1 * 16 + (rnd_4 - window)) * 128 + key_lane]);
                                    if (bits_7 == 2147483648u) {
                                        bits_7 = 0;
                                    }
                                    unsigned int key_8 = bits_7 | 2147483648u;
                                    if ((bits_7 & 2147483648u) != 0) {
                                        key_8 = bits_7 ^ 4294967295u;
                                    }
                                    unsigned int key_0_1 = key_8;
                                    int bucket_1 = (int)(key_0_1 >> bound_shift[1]);
                                    int above_1 = valid_1 & (int)(bucket_1 > bound_digit[1]);
                                    int inside_1 = valid_1 & (int)(bucket_1 == bound_digit[1]);
                                    int keep_it_1 = above_1 | inside_1;
                                    int _vote_38 = __any_sync(0xFFFFFFFF, keep_it_1 != 0);
                                    int count_above_1 = 0;
                                    int count_inside_1 = 0;
                                    if (_vote_38 != 0) {
                                        unsigned int _vote_39 = __ballot_sync(0xFFFFFFFF, above_1 != 0);
                                        unsigned int _vote_40 = __ballot_sync(0xFFFFFFFF, inside_1 != 0);
                                        int _popc_21 = __popc(_vote_39);
                                        count_above_1 = _popc_21;
                                        int _popc_22 = __popc(_vote_40);
                                        count_inside_1 = _popc_22;
                                        if (use_lists != 0) {
                                            int kept_count_1 = kept_near;
                                            {
                                                kept_count_1 = kept_far;
                                            }
                                            if (keep_it_1 != 0) {
                                                int _popc_23 = __popc((_vote_39 | _vote_40) & lanes_below);
                                                int entry_index_1 = kept_count_1 + _popc_23;
                                                if (entry_index_1 < 256) {
                                                    int entry_word_1 = ((warp * 2 + 1) * 256 + entry_index_1) * 2;
                                                    keep_words[entry_word_1] = (unsigned int)index_1;
                                                    keep_words[entry_word_1 + 1] = key_0_1;
                                                }
                                            }
                                            {
                                                int _popc_25 = __popc(_vote_39 | _vote_40);
                                                kept_far = kept_far + _popc_25;
                                            }
                                        }
                                        unsigned int kept_1 = (unsigned int)inside_1;
                                        {
                                            unsigned int _max_43 = ((largest_far) > (key_0_1 * kept_1) ? (largest_far) : (key_0_1 * kept_1));
                                            largest_far = _max_43;
                                            unsigned int _max_44 = ((inverted_far) > ((key_0_1 ^ 4294967295u) * kept_1) ? (inverted_far) : ((key_0_1 ^ 4294967295u) * kept_1));
                                            inverted_far = _max_44;
                                        }
                                    }
                                    if (lane == 0) {
                                        {
                                            batch_counts[(token_1_1 * 57 + rnd_4) * 4 + key_warp] = count_above_1;
                                        }
                                        batch_cands[(token_1_1 * 16 + rnd_4 - window) * 4 + key_warp] = count_inside_1;
                                    }
                                }
                                int token_6 = half_1;
                                unsigned int largest = largest_near;
                                unsigned int inverted = inverted_near;
                                unsigned int _warp_redux_u32_22;
                                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_22) : "r"(largest));
                                largest = _warp_redux_u32_22;
                                unsigned int _warp_redux_u32_23;
                                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_23) : "r"(inverted));
                                inverted = _warp_redux_u32_23;
                                if (lane == 0 && (largest | inverted) != 0) {
                                    int extremes = 32784 + (parity * 4 + token_6) * 2;
                                    atomicMax(&SelectState[extremes], largest);
                                    atomicMax(&SelectState[extremes + 1], inverted);
                                }
                                int token_7 = 2 + half_1;
                                unsigned int largest_8 = largest_near;
                                unsigned int inverted_9 = inverted_near;
                                {
                                    largest_8 = largest_far;
                                    inverted_9 = inverted_far;
                                }
                                unsigned int _warp_redux_u32_24;
                                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_24) : "r"(largest_8));
                                largest_8 = _warp_redux_u32_24;
                                unsigned int _warp_redux_u32_25;
                                asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_25) : "r"(inverted_9));
                                inverted_9 = _warp_redux_u32_25;
                                if (lane == 0 && (largest_8 | inverted_9) != 0) {
                                    int extremes_1 = 32784 + (parity * 4 + token_7) * 2;
                                    atomicMax(&SelectState[extremes_1], largest_8);
                                    atomicMax(&SelectState[extremes_1 + 1], inverted_9);
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (use_lists == 0) {
                                    if (warp < 4) {
                                        int row_10 = warp * 16 * 4;
                                        int items = (window_end - window) * 4;
                                        int item_73 = lane * 2;
                                        int count_low = 0;
                                        int count_high = 0;
                                        if (item_73 < items) {
                                            count_low = batch_cands[row_10 + item_73];
                                        }
                                        if (items > item_73 + 1) {
                                            count_high = batch_cands[row_10 + item_73 + 1];
                                        }
                                        int pair_count = count_low + count_high;
                                        int reserved = pair_count;
                                        int _shfl_up_40 = __shfl_up_sync(0xFFFFFFFF, reserved, 1, 32);
                                        int carried = _shfl_up_40;
                                        if (lane >= 1) {
                                            reserved = reserved + carried;
                                        }
                                        int _shfl_up_41 = __shfl_up_sync(0xFFFFFFFF, reserved, 2, 32);
                                        int carried_0 = _shfl_up_41;
                                        if (lane >= 2) {
                                            reserved = reserved + carried_0;
                                        }
                                        int _shfl_up_42 = __shfl_up_sync(0xFFFFFFFF, reserved, 4, 32);
                                        int carried_1 = _shfl_up_42;
                                        if (lane >= 4) {
                                            reserved = reserved + carried_1;
                                        }
                                        int _shfl_up_43 = __shfl_up_sync(0xFFFFFFFF, reserved, 8, 32);
                                        int carried_2 = _shfl_up_43;
                                        if (lane >= 8) {
                                            reserved = reserved + carried_2;
                                        }
                                        int _shfl_up_44 = __shfl_up_sync(0xFFFFFFFF, reserved, 16, 32);
                                        int carried_3 = _shfl_up_44;
                                        if (lane >= 16) {
                                            reserved = reserved + carried_3;
                                        }
                                        int _shfl_28 = __shfl_sync(0xFFFFFFFF, reserved, 31);
                                        int total_2 = _shfl_28;
                                        unsigned int base_5 = 0;
                                        if (lane == 0 && total_2 != 0) {
                                            int counter = 32768 + (parity * 4 + warp) * 2 + 1;
                                            unsigned int _atomic_old_4 = atomicAdd(SelectState + counter, total_2);
                                            base_5 = _atomic_old_4;
                                        }
                                        int _shfl_29 = __shfl_sync(0xFFFFFFFF, (int)base_5, 0);
                                        int start = _shfl_29 + reserved - pair_count;
                                        if (item_73 < items) {
                                            batch_first[row_10 + item_73] = start;
                                        }
                                        if (items > item_73 + 1) {
                                            batch_first[row_10 + item_73 + 1] = start + count_low;
                                        }
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    for (int rnd_5 = window; rnd_5 < window_end; rnd_5++) {
                                        int index_2 = bid * 128 + key_lane + rnd_5 * 18432;
                                        int token_2_1 = half_1;
                                        int live_1 = (position + token_2_1 + 1) * (int)(OnlyRow[0] == token_2_1);
                                        int valid_2 = (int)(token_2_1 < 4) & (int)(live_1 > 2048) & (int)(index_2 < (live_1 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_1 / 128 % 3 == 1) * (live_1 % 128));
                                        unsigned int bits_8 = __as_u32(stash[(token_2_1 * 16 + (rnd_5 - window)) * 128 + key_lane]);
                                        if (bits_8 == 2147483648u) {
                                            bits_8 = 0;
                                        }
                                        unsigned int key_9 = bits_8 | 2147483648u;
                                        if ((bits_8 & 2147483648u) != 0) {
                                            key_9 = bits_8 ^ 4294967295u;
                                        }
                                        unsigned int key_3_1 = key_9;
                                        int shift_1 = batch_bounds[token_2_1 * 8 + 3];
                                        int bucket_2 = (int)(key_3_1 >> (unsigned int)shift_1);
                                        int digit_1 = batch_bounds[token_2_1 * 8];
                                        int above_2 = valid_2 & (int)(bucket_2 > digit_1);
                                        int inside_2 = valid_2 & (int)(bucket_2 == digit_1);
                                        unsigned int _vote_41 = __ballot_sync(0xFFFFFFFF, inside_2 != 0);
                                        int _popc_26 = __popc(_vote_41 & lanes_below);
                                        int slot_3 = batch_first[(token_2_1 * 16 + rnd_5 - window) * 4 + key_warp] + _popc_26;
                                        if (inside_2 != 0) {
                                            int pushable_end_1 = batch_bounds[token_2_1 * 8 + 2];
                                            int pushable_size_1 = batch_bounds[token_2_1 * 8 + 4];
                                            if ((int)(pushable_end_1 == 0 && pushable_size_1 <= 16240) != 0) {
                                                int pass_first_slot = batch_bounds[token_2_1 * 8 + 5];
                                                unsigned int launch_epoch_2 = epoch_slot[0];
                                                unsigned long long id_record = (unsigned long long)(launch_epoch_2 + 1) << 32 | (unsigned long long)((index_2 / 128 * 3 + 1) * 128 + index_2 % 128);
                                                unsigned long long key_record = (unsigned long long)(launch_epoch_2 + 1) << 32 | (unsigned long long)key_3_1;
                                                int offset_1 = ((parity * 4 + token_2_1) * 16240 + (pass_first_slot + slot_3)) * 16;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + offset_1))[0] = id_record;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + (offset_1 + 8)))[0] = key_record;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + offset_1))[0] = id_record;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (offset_1 + 8)))[0] = key_record;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + offset_1))[0] = id_record;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + (offset_1 + 8)))[0] = key_record;
                                            }
                                        }
                                        int token_4 = 2 + half_1;
                                        int live_5 = (position + token_4 + 1) * (int)(OnlyRow[0] == token_4);
                                        int valid_6 = (int)(token_4 < 4) & (int)(live_5 > 2048) & (int)(index_2 < (live_5 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_5 / 128 % 3 == 1) * (live_5 % 128));
                                        unsigned int bits_7_1 = __as_u32(stash[(token_4 * 16 + (rnd_5 - window)) * 128 + key_lane]);
                                        if (bits_7_1 == 2147483648u) {
                                            bits_7_1 = 0;
                                        }
                                        unsigned int key_8_1 = bits_7_1 | 2147483648u;
                                        if ((bits_7_1 & 2147483648u) != 0) {
                                            key_8_1 = bits_7_1 ^ 4294967295u;
                                        }
                                        unsigned int key_9_1 = key_8_1;
                                        int shift_10 = batch_bounds[token_4 * 8 + 3];
                                        int bucket_11 = (int)(key_9_1 >> (unsigned int)shift_10);
                                        int digit_12 = batch_bounds[token_4 * 8];
                                        int above_13 = valid_6 & (int)(bucket_11 > digit_12);
                                        int inside_14 = valid_6 & (int)(bucket_11 == digit_12);
                                        unsigned int _vote_42 = __ballot_sync(0xFFFFFFFF, inside_14 != 0);
                                        int _popc_27 = __popc(_vote_42 & lanes_below);
                                        int slot_15 = batch_first[(token_4 * 16 + rnd_5 - window) * 4 + key_warp] + _popc_27;
                                        if (inside_14 != 0) {
                                            int pushable_end_2 = batch_bounds[token_4 * 8 + 2];
                                            int pushable_size_2 = batch_bounds[token_4 * 8 + 4];
                                            if ((int)(pushable_end_2 == 0 && pushable_size_2 <= 16240) != 0) {
                                                int pass_first_slot_1 = batch_bounds[token_4 * 8 + 5];
                                                unsigned int launch_epoch_3 = epoch_slot[0];
                                                unsigned long long id_record_1 = (unsigned long long)(launch_epoch_3 + 1) << 32 | (unsigned long long)((index_2 / 128 * 3 + 1) * 128 + index_2 % 128);
                                                unsigned long long key_record_1 = (unsigned long long)(launch_epoch_3 + 1) << 32 | (unsigned long long)key_9_1;
                                                int offset_2 = ((parity * 4 + token_4) * 16240 + (pass_first_slot_1 + slot_15)) * 16;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + offset_2))[0] = id_record_1;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + (offset_2 + 8)))[0] = key_record_1;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + offset_2))[0] = id_record_1;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (offset_2 + 8)))[0] = key_record_1;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + offset_2))[0] = id_record_1;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + (offset_2 + 8)))[0] = key_record_1;
                                            }
                                        }
                                    }
                                }
                            }
                            if (use_lists == 0) {
                                break;
                            }
                            if (lane == 0) {
                                keep_meta[warp * 2] = kept_near;
                                keep_meta[warp * 2 + 1] = kept_far;
                                if (kept_near > 256 || kept_far > 256) {
                                    keep_meta[16] = 0;
                                }
                            }
                            if (tid < 4) {
                                if ((position + tid + 1) * (int)(OnlyRow[0] == tid) > 2048) {
                                    int bucket_size_1 = batch_bounds[tid * 8 + 4];
                                    if (bucket_size_1 == 0) {
                                        keep_meta[16] = 0;
                                    }
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int usable = keep_meta[16];
                            if (usable != 0) {
                                int key_warp_0 = warp % 4;
                                int half_1_1 = warp / 4;
                                unsigned int lanes_below_2 = ((unsigned int)1 << (unsigned int)lane) - 1;
                                int prelist_counting = keep_meta[17];
                                int token_3_1 = half_1_1;
                                int inside_total = 0;
                                if (token_3_1 < 4) {
                                    int _min_12 = ((keep_meta[warp * 2]) < (256) ? (keep_meta[warp * 2]) : (256));
                                    int length = _min_12;
                                    int prefix = batch_bounds[token_3_1 * 8];
                                    int shift_2 = batch_bounds[token_3_1 * 8 + 3];
                                    #pragma unroll 1
                                    for (int base_6 = 0; base_6 < length; base_6 += 32) {
                                        int present = (int)(length > base_6 + lane);
                                        int index_3 = 0;
                                        unsigned int key_10 = 0;
                                        if (present != 0) {
                                            unsigned int word_3 = keep_words[(warp * 2 * 256 + (base_6 + lane)) * 2];
                                            index_3 = (int)(word_3 & 2147483647);
                                            key_10 = keep_words[(warp * 2 * 256 + (base_6 + lane)) * 2 + 1];
                                        }
                                        int inside_3 = present & (int)((int)(key_10 >> (unsigned int)shift_2) == prefix);
                                        unsigned int _vote_43 = __ballot_sync(0xFFFFFFFF, inside_3 != 0);
                                        int _popc_28 = __popc(_vote_43);
                                        inside_total = inside_total + _popc_28;
                                        if (prelist_counting != 0) {
                                            if (present != 0 && prefix < (int)(key_10 >> (unsigned int)shift_2)) {
                                                atomicAdd(&batch_counts[(token_3_1 * 57 + index_3 / 18432) * 4 + key_warp_0], 1);
                                            }
                                        }
                                    }
                                    if (lane == 0) {
                                        keep_meta[20 + token_3_1 * 4 + key_warp_0] = inside_total;
                                    }
                                }
                                int token_4_1 = 2 + half_1_1;
                                int inside_total_5 = 0;
                                if (token_4_1 < 4) {
                                    int _min_13 = ((keep_meta[warp * 2 + 1]) < (256) ? (keep_meta[warp * 2 + 1]) : (256));
                                    int length_1 = _min_13;
                                    int prefix_1 = batch_bounds[token_4_1 * 8];
                                    int shift_3 = batch_bounds[token_4_1 * 8 + 3];
                                    #pragma unroll 1
                                    for (int base_7 = 0; base_7 < length_1; base_7 += 32) {
                                        int present_1 = (int)(length_1 > base_7 + lane);
                                        int index_4 = 0;
                                        unsigned int key_12 = 0;
                                        if (present_1 != 0) {
                                            unsigned int word_4 = keep_words[((warp * 2 + 1) * 256 + (base_7 + lane)) * 2];
                                            index_4 = (int)(word_4 & 2147483647);
                                            key_12 = keep_words[((warp * 2 + 1) * 256 + (base_7 + lane)) * 2 + 1];
                                        }
                                        int inside_4 = present_1 & (int)((int)(key_12 >> (unsigned int)shift_3) == prefix_1);
                                        unsigned int _vote_44 = __ballot_sync(0xFFFFFFFF, inside_4 != 0);
                                        int _popc_29 = __popc(_vote_44);
                                        inside_total_5 = inside_total_5 + _popc_29;
                                        if (prelist_counting != 0) {
                                            if (present_1 != 0 && prefix_1 < (int)(key_12 >> (unsigned int)shift_3)) {
                                                atomicAdd(&batch_counts[(token_4_1 * 57 + index_4 / 18432) * 4 + key_warp_0], 1);
                                            }
                                        }
                                    }
                                    if (lane == 0) {
                                        keep_meta[20 + token_4_1 * 4 + key_warp_0] = inside_total_5;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (tid < 4) {
                                    if ((position + tid + 1) * (int)(OnlyRow[0] == tid) > 2048) {
                                        int total_3 = 0;
                                        #pragma unroll
                                        for (int warp_6 = 0; warp_6 < 4; warp_6++) {
                                            total_3 = total_3 + keep_meta[20 + tid * 4 + warp_6];
                                        }
                                        unsigned int base_slot = 0;
                                        if (total_3 != 0) {
                                            int counter_1 = 32768 + (parity * 4 + tid) * 2 + 1;
                                            unsigned int _atomic_old_5 = atomicAdd(SelectState + counter_1, total_3);
                                            base_slot = _atomic_old_5;
                                        }
                                        int running = (int)base_slot;
                                        #pragma unroll
                                        for (int warp_7 = 0; warp_7 < 4; warp_7++) {
                                            keep_meta[36 + tid * 4 + warp_7] = running;
                                            running = running + keep_meta[20 + tid * 4 + warp_7];
                                        }
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int token_6_1 = half_1_1;
                                if (token_6_1 < 4) {
                                    int _min_14 = ((keep_meta[warp * 2]) < (256) ? (keep_meta[warp * 2]) : (256));
                                    int length_2 = _min_14;
                                    int prefix_2 = batch_bounds[token_6_1 * 8];
                                    int shift_4 = batch_bounds[token_6_1 * 8 + 3];
                                    int stored = keep_meta[36 + token_6_1 * 4 + key_warp_0];
                                    #pragma unroll 1
                                    for (int base_8 = 0; base_8 < length_2; base_8 += 32) {
                                        int present_2 = (int)(length_2 > base_8 + lane);
                                        int index_5 = 0;
                                        unsigned int key_13 = 0;
                                        if (present_2 != 0) {
                                            unsigned int word_5 = keep_words[(warp * 2 * 256 + (base_8 + lane)) * 2];
                                            index_5 = (int)(word_5 & 2147483647);
                                            key_13 = keep_words[(warp * 2 * 256 + (base_8 + lane)) * 2 + 1];
                                        }
                                        int inside_5 = present_2 & (int)((int)(key_13 >> (unsigned int)shift_4) == prefix_2);
                                        unsigned int _vote_45 = __ballot_sync(0xFFFFFFFF, inside_5 != 0);
                                        if (inside_5 != 0) {
                                            int _popc_30 = __popc(_vote_45 & lanes_below_2);
                                            int candidate_slot = stored + _popc_30;
                                            int pushable_end_3 = batch_bounds[token_6_1 * 8 + 2];
                                            int pushable_size_3 = batch_bounds[token_6_1 * 8 + 4];
                                            if ((int)(pushable_end_3 == 0 && pushable_size_3 <= 16240) != 0) {
                                                int keep_first_slot = batch_bounds[token_6_1 * 8 + 5];
                                                unsigned int launch_epoch_4 = epoch_slot[0];
                                                unsigned long long id_record_2 = (unsigned long long)(launch_epoch_4 + 1) << 32 | (unsigned long long)((index_5 / 128 * 3 + 1) * 128 + index_5 % 128);
                                                unsigned long long key_record_2 = (unsigned long long)(launch_epoch_4 + 1) << 32 | (unsigned long long)key_13;
                                                int offset_3 = ((parity * 4 + token_6_1) * 16240 + (keep_first_slot + candidate_slot)) * 16;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + offset_3))[0] = id_record_2;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + (offset_3 + 8)))[0] = key_record_2;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + offset_3))[0] = id_record_2;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (offset_3 + 8)))[0] = key_record_2;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + offset_3))[0] = id_record_2;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + (offset_3 + 8)))[0] = key_record_2;
                                            }
                                        }
                                        int _popc_31 = __popc(_vote_45);
                                        stored = stored + _popc_31;
                                    }
                                }
                                int token_7_1 = 2 + half_1_1;
                                if (token_7_1 < 4) {
                                    int _min_15 = ((keep_meta[warp * 2 + 1]) < (256) ? (keep_meta[warp * 2 + 1]) : (256));
                                    int length_3 = _min_15;
                                    int prefix_3 = batch_bounds[token_7_1 * 8];
                                    int shift_5 = batch_bounds[token_7_1 * 8 + 3];
                                    int stored_1 = keep_meta[36 + token_7_1 * 4 + key_warp_0];
                                    #pragma unroll 1
                                    for (int base_9 = 0; base_9 < length_3; base_9 += 32) {
                                        int present_3 = (int)(length_3 > base_9 + lane);
                                        int index_6 = 0;
                                        unsigned int key_14 = 0;
                                        if (present_3 != 0) {
                                            unsigned int word_6 = keep_words[((warp * 2 + 1) * 256 + (base_9 + lane)) * 2];
                                            index_6 = (int)(word_6 & 2147483647);
                                            key_14 = keep_words[((warp * 2 + 1) * 256 + (base_9 + lane)) * 2 + 1];
                                        }
                                        int inside_6 = present_3 & (int)((int)(key_14 >> (unsigned int)shift_5) == prefix_3);
                                        unsigned int _vote_46 = __ballot_sync(0xFFFFFFFF, inside_6 != 0);
                                        if (inside_6 != 0) {
                                            int _popc_32 = __popc(_vote_46 & lanes_below_2);
                                            int candidate_slot_1 = stored_1 + _popc_32;
                                            int pushable_end_4 = batch_bounds[token_7_1 * 8 + 2];
                                            int pushable_size_4 = batch_bounds[token_7_1 * 8 + 4];
                                            if ((int)(pushable_end_4 == 0 && pushable_size_4 <= 16240) != 0) {
                                                int keep_first_slot_1 = batch_bounds[token_7_1 * 8 + 5];
                                                unsigned int launch_epoch_5 = epoch_slot[0];
                                                unsigned long long id_record_3 = (unsigned long long)(launch_epoch_5 + 1) << 32 | (unsigned long long)((index_6 / 128 * 3 + 1) * 128 + index_6 % 128);
                                                unsigned long long key_record_3 = (unsigned long long)(launch_epoch_5 + 1) << 32 | (unsigned long long)key_14;
                                                int offset_4 = ((parity * 4 + token_7_1) * 16240 + (keep_first_slot_1 + candidate_slot_1)) * 16;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + offset_4))[0] = id_record_3;
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + (offset_4 + 8)))[0] = key_record_3;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + offset_4))[0] = id_record_3;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (offset_4 + 8)))[0] = key_record_3;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + offset_4))[0] = id_record_3;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + (offset_4 + 8)))[0] = key_record_3;
                                            }
                                        }
                                        int _popc_33 = __popc(_vote_46);
                                        stored_1 = stored_1 + _popc_33;
                                    }
                                }
                                break;
                            }
                            use_lists = 0;
                            slow_rounds = rounds_4;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        if (warp < 4) {
                            int lean_live = (position + warp + 1) * (int)(OnlyRow[0] == warp);
                            if (lean_live > 2048) {
                                int rounds_0 = 0;
                                if (bid * 128 < (lean_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(lean_live / 128 % 3 == 1) * (lean_live % 128)) {
                                    rounds_0 = ((lean_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(lean_live / 128 % 3 == 1) * (lean_live % 128) - 1 - bid * 128) / 18432 + 1;
                                }
                                int lean_rounds = rounds_0;
                                unsigned int lean_total = 0;
                                #pragma unroll
                                for (int lean_half = 0; lean_half < 2; lean_half++) {
                                    int lean_rnd = lane + lean_half * 32;
                                    if (lean_rnd < lean_rounds && lean_rnd < 57) {
                                        #pragma unroll
                                        for (int warp_8 = 0; warp_8 < 4; warp_8++) {
                                            lean_total = lean_total + (unsigned int)batch_counts[(warp * 57 + lean_rnd) * 4 + warp_8];
                                        }
                                    }
                                }
                                unsigned int _warp_redux_u32_26;
                                asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_26) : "r"(lean_total));
                                lean_total = _warp_redux_u32_26;
                                if (lane == 0) {
                                    SelectState[32800 + warp * 8208 + bid] = lean_total;
                                }
                            }
                        }
                        if (bid == 0 && tid < 4) {
                            if ((position + tid + 1) * (int)(OnlyRow[0] == tid) > 2048) {
                                int above_3 = batch_bounds[tid * 8 + 1];
                                int end_bin = batch_bounds[tid * 8 + 2];
                                SelectState[32768 + (parity * 4 + tid) * 2] = (unsigned int)above_3;
                                if (end_bin != 0) {
                                    atomicAdd(&SelectState[32768 + (parity * 4 + tid) * 2 + 1], (unsigned int)16241);
                                }
                            }
                        }
                        int shard_full = 0;
                        int pushable_end_5 = batch_bounds[2];
                        int pushable_size_5 = batch_bounds[4];
                        shard_full = shard_full | (int)((position + 1) * (int)(OnlyRow[0] == 0) > 2048) & 1 - (int)(pushable_end_5 == 0 && pushable_size_5 <= 16240);
                        int pushable_end_7 = batch_bounds[10];
                        int pushable_size_8 = batch_bounds[12];
                        shard_full = shard_full | (int)((position + 1 + 1) * (int)(OnlyRow[0] == 1) > 2048) & 1 - (int)(pushable_end_7 == 0 && pushable_size_8 <= 16240);
                        int pushable_end_9 = batch_bounds[18];
                        int pushable_size_10 = batch_bounds[20];
                        shard_full = shard_full | (int)((position + 2 + 1) * (int)(OnlyRow[0] == 2) > 2048) & 1 - (int)(pushable_end_9 == 0 && pushable_size_10 <= 16240);
                        int pushable_end_11 = batch_bounds[26];
                        int pushable_size_12 = batch_bounds[28];
                        shard_full = shard_full | (int)((position + 3 + 1) * (int)(OnlyRow[0] == 3) > 2048) & 1 - (int)(pushable_end_11 == 0 && pushable_size_12 <= 16240);
                        if (shard_full != 0) {
                            int live_max_1 = position + 4;
                            int blocks = (live_max_1 + 128 - 1) / 128;
                            int foreign = blocks - (blocks - 1 + 3 - 1) / 3;
                            int rounds_0_1 = 0;
                            if (bid * 128 < (live_max_1 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_max_1 / 128 % 3 == 1) * (live_max_1 % 128)) {
                                rounds_0_1 = ((live_max_1 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_max_1 / 128 % 3 == 1) * (live_max_1 % 128) - 1 - bid * 128) / 18432 + 1;
                            }
                            int own_score_rounds = rounds_0_1;
                            int used_phases = own_score_rounds;
                            if ((int)(((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) > 73728) != 0) {
                                used_phases = (own_score_rounds + 1) / 2;
                            }
                            used_phases = 0;
                            int row_11 = warp % 4 * 32 + lane;
                            int pair_12 = warp / 4;
                            for (int foreign_block = bid; foreign_block < foreign; foreign_block += 144) {
                                int other = foreign_block % 2;
                                int owner = other + (int)(other >= 1);
                                int block_1 = (foreign_block / 2 * 3 + owner) * 128;
                                #pragma unroll
                                for (int part_6 = 0; part_6 < 4; part_6++) {
                                    int chunk_8 = tid + part_6 * 256;
                                    int tile_row = chunk_8 / 8;
                                    asm volatile(
                                        "{\n\t"
                                        ".reg .pred p;\n\t"
                                        "setp.ne.b32 p, %0, 0;\n\t"
                                        "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                        "}"
                                        :: "r"((live_max_1 > block_1 + tile_row) ? 1 : 0), "r"(rescore_keys8_addr + (unsigned int)(tile_row * 128) + (unsigned int)((chunk_8 % 8 ^ tile_row % 8) * 16)), "l"(IndexKeyCache + ((long long)BlockTable[block_1 + tile_row >> 6] * 4224 + (long long)((block_1 + tile_row) % 64 * 64) + (long long)(chunk_8 % 8 * 8))));
                                }
                                asm volatile("cp.async.commit_group;");
                                asm volatile("cp.async.wait_group 0;");
                                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (warp == 0) {
                                    if (elect_sync()) {
                                        asm volatile("tcgen05.fence::after_thread_sync;");
                                        int _mma_a_lo_4 = ((rescore_keys8_addr) >> 4) & 0x3FFF;
                                        int _mma_b_lo_4 = ((umma_queries8_addr) >> 4) & 0x3FFF;
                                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_4), "r"(_mma_b_lo_4), "r"(tmem_score_acc), "r"(0));
                                        tcgen05_commit(mma_done_addr);
                                    }
                                }
                                float rescore_scale = 0.0f;
                                if (live_max_1 > block_1 + row_11) {
                                    rescore_scale = reinterpret_cast<float*>(IndexKeyCache + ((long long)BlockTable[block_1 + row_11 >> 6] * 4224 + (long long)((block_1 + row_11) % 64 * 2 + 4096)))[0];
                                    rescore_scale = __uint_as_float((__as_u32(rescore_scale) & 255) << 23);
                                }
                                mbarrier_wait(mma_done_addr, (used_phases + (foreign_block - bid) / 144) % 2);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                float _tmem_load_1[64];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x64.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                                    : "=f"(_tmem_load_1[0]), "=f"(_tmem_load_1[1]), "=f"(_tmem_load_1[2]), "=f"(_tmem_load_1[3]), "=f"(_tmem_load_1[4]), "=f"(_tmem_load_1[5]), "=f"(_tmem_load_1[6]), "=f"(_tmem_load_1[7]), "=f"(_tmem_load_1[8]), "=f"(_tmem_load_1[9]), "=f"(_tmem_load_1[10]), "=f"(_tmem_load_1[11]), "=f"(_tmem_load_1[12]), "=f"(_tmem_load_1[13]), "=f"(_tmem_load_1[14]), "=f"(_tmem_load_1[15]), "=f"(_tmem_load_1[16]), "=f"(_tmem_load_1[17]), "=f"(_tmem_load_1[18]), "=f"(_tmem_load_1[19]), "=f"(_tmem_load_1[20]), "=f"(_tmem_load_1[21]), "=f"(_tmem_load_1[22]), "=f"(_tmem_load_1[23]), "=f"(_tmem_load_1[24]), "=f"(_tmem_load_1[25]), "=f"(_tmem_load_1[26]), "=f"(_tmem_load_1[27]), "=f"(_tmem_load_1[28]), "=f"(_tmem_load_1[29]), "=f"(_tmem_load_1[30]), "=f"(_tmem_load_1[31]), "=f"(_tmem_load_1[32]), "=f"(_tmem_load_1[33]), "=f"(_tmem_load_1[34]), "=f"(_tmem_load_1[35]), "=f"(_tmem_load_1[36]), "=f"(_tmem_load_1[37]), "=f"(_tmem_load_1[38]), "=f"(_tmem_load_1[39]), "=f"(_tmem_load_1[40]), "=f"(_tmem_load_1[41]), "=f"(_tmem_load_1[42]), "=f"(_tmem_load_1[43]), "=f"(_tmem_load_1[44]), "=f"(_tmem_load_1[45]), "=f"(_tmem_load_1[46]), "=f"(_tmem_load_1[47]), "=f"(_tmem_load_1[48]), "=f"(_tmem_load_1[49]), "=f"(_tmem_load_1[50]), "=f"(_tmem_load_1[51]), "=f"(_tmem_load_1[52]), "=f"(_tmem_load_1[53]), "=f"(_tmem_load_1[54]), "=f"(_tmem_load_1[55]), "=f"(_tmem_load_1[56]), "=f"(_tmem_load_1[57]), "=f"(_tmem_load_1[58]), "=f"(_tmem_load_1[59]), "=f"(_tmem_load_1[60]), "=f"(_tmem_load_1[61]), "=f"(_tmem_load_1[62]), "=f"(_tmem_load_1[63])
                                    : "r"(taddr + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(pair_12 * 64)));
                                asm volatile("tcgen05.wait::ld.sync.aligned;");
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                #pragma unroll
                                for (int slot_4 = 0; slot_4 < 2; slot_4++) {
                                    int token_0_2 = pair_12 * 2 + slot_4;
                                    float rescore_chain[4];
                                    #pragma unroll
                                    for (int lane4_2 = 0; lane4_2 < 4; lane4_2++) {
                                        rescore_chain[lane4_2] = 0.0f;
                                    }
                                    #pragma unroll
                                    for (int group_10 = 0; group_10 < 8; group_10++) {
                                        #pragma unroll
                                        for (int lane4_3 = 0; lane4_3 < 4; lane4_3++) {
                                            float rescore_logit = _tmem_load_1[slot_4 * 32 + group_10 * 4 + lane4_3];
                                            float _fabs_10 = fabsf(rescore_logit);
                                            float _fma_26 = __fmaf_rn(rescore_logit + _fabs_10, head_weight[token_0_2 * 32 + group_10 * 4 + lane4_3], rescore_chain[lane4_3]);
                                            rescore_chain[lane4_3] = _fma_26;
                                        }
                                    }
                                    float rescore_score = (rescore_chain[0] + rescore_chain[2] + (rescore_chain[1] + rescore_chain[3])) * 0.5f * rescore_scale;
                                    if (token_0_2 < 4 && block_1 + row_11 < (position + token_0_2 + 1) * (int)(OnlyRow[0] == token_0_2)) {
                                        Scores[token_0_2 * score_stride + block_1 + row_11] = rescore_score;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                            }
                        }
                    }
                }
                int other_1 = 1 - parity;
                int words_1 = 114;
                if (tid < 2 * words_1 && bid * 2 * words_1 + tid < 32768) {
                    SelectState[264566 + 2 * other_1 * 4 * 4096 + bid * 2 * words_1 + tid] = 0;
                }
                if (bid == 0 && tid < 8) {
                    SelectState[32768 + other_1 * 4 * 2 + tid] = 0;
                    {
                        SelectState[32784 + other_1 * 4 * 2 + tid] = 0;
                    }
                }
                {
                    int group_words = 4;
                    if (group_words > tid && bid * group_words + tid < 512) {
                        SelectState[263520 + other_1 * 4 * 128 + bid * group_words + tid] = 0;
                    }
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        asm volatile("fence.release.gpu;" ::: "memory");
                        unsigned int _atomic_old_7 = atomicAdd(Flags + (888 + bid), 1);
                    }
                }
                int direct_now_1_1 = 0;
                direct_now_1_1 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                if (long_context != 0 && direct_now_1_1 != 0) {
                    int lists_used = keep_meta[16];
                    if (lists_used != 0) {
                        if (tid < 16) {
                            int list_token = tid / 4;
                            int list_warp = tid % 4 + 4 * (list_token % 2);
                            int _min_17 = ((keep_meta[list_warp * 2 + list_token / 2]) < (256) ? (keep_meta[list_warp * 2 + list_token / 2]) : (256));
                            int listed = _min_17;
                            int listed_inside = keep_meta[20 + tid];
                            near_meta[4 + tid] = listed - listed_inside;
                            near_meta[20 + tid] = listed_inside;
                            if (keep_meta[17] != 0) {
                                int listed_above = 0;
                                int rounds_5 = 0;
                                if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                                    rounds_5 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                                }
                                #pragma unroll 1
                                for (int listed_round = 0; listed_round < rounds_5; listed_round++) {
                                    listed_above = listed_above + batch_counts[(list_token * 57 + listed_round) * 4 + tid % 4];
                                }
                                near_meta[4 + tid] = listed_above;
                            }
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                    }
                    if (lists_used == 0) {
                        int rounds_6 = 0;
                        if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                            rounds_6 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                        }
                        int direct_rounds = rounds_6;
                        if (tid < 16) {
                            int table_token = tid / 4;
                            int table_warp = tid % 4;
                            int table_above = 0;
                            int table_inside = 0;
                            #pragma unroll 1
                            for (int table_round = 0; table_round < direct_rounds; table_round++) {
                                table_above = table_above + batch_counts[(table_token * 57 + table_round) * 4 + table_warp];
                            }
                            #pragma unroll 1
                            for (int table_round_1 = 0; table_round_1 < direct_rounds; table_round_1++) {
                                table_inside = table_inside + batch_cands[(table_token * 16 + table_round_1) * 4 + table_warp];
                            }
                            near_meta[4 + tid] = table_above;
                            near_meta[20 + tid] = table_inside;
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                    }
                    if (tid < 4) {
                        if (near_meta[tid] != 0) {
                            int total_above = 0;
                            int total_inside = 0;
                            #pragma unroll
                            for (int warp_9 = 0; warp_9 < 4; warp_9++) {
                                total_above = total_above + near_meta[4 + tid * 4 + warp_9];
                                total_inside = total_inside + near_meta[20 + tid * 4 + warp_9];
                            }
                            unsigned long long record_1 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((unsigned int)total_above | (unsigned int)total_inside << 16);
                            int index_7 = 65632 + ((tid * 144 + bid) * 59 + 3) * 2;
                            reinterpret_cast<volatile unsigned long long*>(SelectState + index_7)[0] = record_1;
                        }
                        near_meta[36 + tid] = 0;
                        near_meta[40 + tid] = 0;
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    unsigned long long lower_words[4];
                    for (int _poll_4 = 0; _poll_4 < 1; _poll_4 += 0) {
                        int lower_ready = 1;
                        #pragma unroll
                        for (int token_8 = 0; token_8 < 4; token_8++) {
                            lower_words[token_8] = 0;
                            if (tid < bid && near_meta[token_8] != 0) {
                                int index_8 = 65632 + ((token_8 * 144 + tid) * 59 + 3) * 2;
                                lower_words[token_8] = reinterpret_cast<volatile unsigned long long*>(SelectState + index_8)[0];
                                lower_ready = lower_ready & (int)((unsigned int)(lower_words[token_8] >> 32) == epoch + 1);
                            }
                        }
                        int _vote_49 = __all_sync(0xFFFFFFFF, lower_ready != 0);
                        if (_vote_49 != 0) {
                            break;
                        }
                    }
                    #pragma unroll
                    for (int token_9 = 0; token_9 < 4; token_9++) {
                        unsigned int _warp_redux_u32_27;
                        asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_27) : "r"((unsigned int)lower_words[token_9] & 65535));
                        unsigned int lower_above_1 = _warp_redux_u32_27;
                        unsigned int _warp_redux_u32_28;
                        asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_28) : "r"((unsigned int)lower_words[token_9] >> 16));
                        unsigned int lower_inside = _warp_redux_u32_28;
                        if (lane == 0 && (lower_above_1 | lower_inside) != 0) {
                            atomicAdd(&near_meta[36 + token_9], (int)lower_above_1);
                            atomicAdd(&near_meta[40 + token_9], (int)lower_inside);
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (tid < 16) {
                        int prefix_token = tid / 4;
                        int prefix_warp = tid % 4;
                        int first_above = batch_bounds[prefix_token * 8 + 7] + near_meta[36 + prefix_token];
                        #pragma unroll
                        for (int warp_10 = 0; warp_10 < 3; warp_10++) {
                            if (prefix_warp > warp_10) {
                                first_above = first_above + near_meta[4 + prefix_token * 4 + warp_10];
                            }
                        }
                        near_meta[44 + tid] = first_above;
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    if (lists_used != 0) {
                        int list_key_warp = warp % 4;
                        int list_half = warp / 4;
                        unsigned int list_below = ((unsigned int)1 << (unsigned int)lane) - 1;
                        int list_token_1 = list_half;
                        if (list_token_1 < 4) {
                            if (near_meta[list_token_1] != 0) {
                                int _min_18 = ((keep_meta[warp * 2]) < (256) ? (keep_meta[warp * 2]) : (256));
                                int list_length = _min_18;
                                int list_prefix = batch_bounds[list_token_1 * 8];
                                unsigned int list_shift = (unsigned int)batch_bounds[list_token_1 * 8 + 3];
                                int list_mailbox = ((epoch + 1) % 2 * 4 + (unsigned int)list_token_1) * 2048;
                                int list_slot = near_meta[44 + list_token_1 * 4 + list_key_warp];
                                #pragma unroll 1
                                for (int base_10 = 0; base_10 < list_length; base_10 += 32) {
                                    int present_4 = (int)(list_length > base_10 + lane);
                                    int index_9 = 0;
                                    unsigned int key_15 = 0;
                                    if (present_4 != 0) {
                                        unsigned int word_7 = keep_words[(warp * 2 * 256 + (base_10 + lane)) * 2];
                                        index_9 = (int)(word_7 & 2147483647);
                                        key_15 = keep_words[(warp * 2 * 256 + (base_10 + lane)) * 2 + 1];
                                    }
                                    int list_above = present_4 & (int)(list_prefix < (int)(key_15 >> list_shift));
                                    unsigned int _vote_50 = __ballot_sync(0xFFFFFFFF, list_above != 0);
                                    if (list_above != 0) {
                                        int _popc_37 = __popc(_vote_50 & list_below);
                                        SelectedIds[list_token_1 * 2048 + (list_slot + _popc_37)] = (index_9 / 128 * 3 + 1) * 128 + index_9 % 128;
                                        unsigned long long id_record_4 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((index_9 / 128 * 3 + 1) * 128 + index_9 % 128);
                                        reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(list_mailbox + (list_slot + _popc_37)) * 8)[0] = id_record_4;
                                    }
                                    int _popc_38 = __popc(_vote_50);
                                    list_slot = list_slot + _popc_38;
                                }
                            }
                        }
                        int list_token_0 = 2 + list_half;
                        if (list_token_0 < 4) {
                            if (near_meta[list_token_0] != 0) {
                                int _min_19 = ((keep_meta[warp * 2 + 1]) < (256) ? (keep_meta[warp * 2 + 1]) : (256));
                                int list_length_1 = _min_19;
                                int list_prefix_1 = batch_bounds[list_token_0 * 8];
                                unsigned int list_shift_1 = (unsigned int)batch_bounds[list_token_0 * 8 + 3];
                                int list_mailbox_1 = ((epoch + 1) % 2 * 4 + (unsigned int)list_token_0) * 2048;
                                int list_slot_1 = near_meta[44 + list_token_0 * 4 + list_key_warp];
                                #pragma unroll 1
                                for (int base_11 = 0; base_11 < list_length_1; base_11 += 32) {
                                    int present_5 = (int)(list_length_1 > base_11 + lane);
                                    int index_10 = 0;
                                    unsigned int key_17 = 0;
                                    if (present_5 != 0) {
                                        unsigned int word_8 = keep_words[((warp * 2 + 1) * 256 + (base_11 + lane)) * 2];
                                        index_10 = (int)(word_8 & 2147483647);
                                        key_17 = keep_words[((warp * 2 + 1) * 256 + (base_11 + lane)) * 2 + 1];
                                    }
                                    int list_above_1 = present_5 & (int)(list_prefix_1 < (int)(key_17 >> list_shift_1));
                                    unsigned int _vote_51 = __ballot_sync(0xFFFFFFFF, list_above_1 != 0);
                                    if (list_above_1 != 0) {
                                        int _popc_39 = __popc(_vote_51 & list_below);
                                        SelectedIds[list_token_0 * 2048 + (list_slot_1 + _popc_39)] = (index_10 / 128 * 3 + 1) * 128 + index_10 % 128;
                                        unsigned long long id_record_5 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((index_10 / 128 * 3 + 1) * 128 + index_10 % 128);
                                        reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(list_mailbox_1 + (list_slot_1 + _popc_39)) * 8)[0] = id_record_5;
                                    }
                                    int _popc_40 = __popc(_vote_51);
                                    list_slot_1 = list_slot_1 + _popc_40;
                                }
                            }
                        }
                    }
                    if (lists_used == 0) {
                        int rounds_7 = 0;
                        if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                            rounds_7 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                        }
                        int stash_rounds = rounds_7;
                        if ((int)(((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) > 73728) != 0) {
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            #pragma unroll
                            for (int part_7 = 0; part_7 < 8; part_7++) {
                                int chunk_10 = tid + part_7 * 256;
                                int token_10 = chunk_10 / 512;
                                int rnd_6 = chunk_10 / 32 % 16;
                                int column_5 = chunk_10 % 32 * 4;
                                asm volatile(
                                    "{\n\t"
                                    ".reg .pred p;\n\t"
                                    "setp.ne.b32 p, %0, 0;\n\t"
                                    "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                    "}"
                                    :: "r"((token_10 < 4 && rnd_6 < stash_rounds) ? 1 : 0), "r"(stash_addr + (unsigned int)(chunk_10 * 16)), "l"(Scores + (token_10 * score_stride + (((rnd_6 * 18432 + bid * 128) / 128 * 3 + 1) * 128 + (rnd_6 * 18432 + bid * 128) % 128) + column_5)));
                            }
                            asm volatile("cp.async.commit_group;");
                            asm volatile("cp.async.wait_group 0;");
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                        }
                        int stash_key_warp = warp % 4;
                        int stash_half = warp / 4;
                        int stash_lane = tid % 128;
                        unsigned int stash_below = ((unsigned int)1 << (unsigned int)lane) - 1;
                        int stash_token = stash_half;
                        if (stash_token < 4) {
                            if (near_meta[stash_token] != 0) {
                                int stash_live = ((position + stash_token + 1) * (int)(OnlyRow[0] == stash_token) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + stash_token + 1) * (int)(OnlyRow[0] == stash_token) / 128 % 3 == 1) * ((position + stash_token + 1) * (int)(OnlyRow[0] == stash_token) % 128);
                                int stash_prefix = batch_bounds[stash_token * 8];
                                unsigned int stash_shift = (unsigned int)batch_bounds[stash_token * 8 + 3];
                                int stash_mailbox = ((epoch + 1) % 2 * 4 + (unsigned int)stash_token) * 2048;
                                int stash_slot = near_meta[44 + stash_token * 4 + stash_key_warp];
                                #pragma unroll 1
                                for (int rnd_7 = 0; rnd_7 < stash_rounds; rnd_7++) {
                                    int index_11 = bid * 128 + stash_lane + rnd_7 * 18432;
                                    unsigned int bits_9 = __as_u32(stash[(stash_token * 16 + rnd_7) * 128 + stash_lane]);
                                    if (bits_9 == 2147483648u) {
                                        bits_9 = 0;
                                    }
                                    unsigned int key_18 = bits_9 | 2147483648u;
                                    if ((bits_9 & 2147483648u) != 0) {
                                        key_18 = bits_9 ^ 4294967295u;
                                    }
                                    unsigned int key_0_2 = key_18;
                                    int stash_above = (int)(index_11 < stash_live) & (int)(stash_prefix < (int)(key_0_2 >> stash_shift));
                                    unsigned int _vote_52 = __ballot_sync(0xFFFFFFFF, stash_above != 0);
                                    if (stash_above != 0) {
                                        int _popc_41 = __popc(_vote_52 & stash_below);
                                        SelectedIds[stash_token * 2048 + (stash_slot + _popc_41)] = (index_11 / 128 * 3 + 1) * 128 + index_11 % 128;
                                        unsigned long long id_record_6 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((index_11 / 128 * 3 + 1) * 128 + index_11 % 128);
                                        reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(stash_mailbox + (stash_slot + _popc_41)) * 8)[0] = id_record_6;
                                    }
                                    int _popc_42 = __popc(_vote_52);
                                    stash_slot = stash_slot + _popc_42;
                                }
                            }
                        }
                        int stash_token_0 = 2 + stash_half;
                        if (stash_token_0 < 4) {
                            if (near_meta[stash_token_0] != 0) {
                                int stash_live_1 = ((position + stash_token_0 + 1) * (int)(OnlyRow[0] == stash_token_0) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + stash_token_0 + 1) * (int)(OnlyRow[0] == stash_token_0) / 128 % 3 == 1) * ((position + stash_token_0 + 1) * (int)(OnlyRow[0] == stash_token_0) % 128);
                                int stash_prefix_1 = batch_bounds[stash_token_0 * 8];
                                unsigned int stash_shift_1 = (unsigned int)batch_bounds[stash_token_0 * 8 + 3];
                                int stash_mailbox_1 = ((epoch + 1) % 2 * 4 + (unsigned int)stash_token_0) * 2048;
                                int stash_slot_1 = near_meta[44 + stash_token_0 * 4 + stash_key_warp];
                                #pragma unroll 1
                                for (int rnd_8 = 0; rnd_8 < stash_rounds; rnd_8++) {
                                    int index_12 = bid * 128 + stash_lane + rnd_8 * 18432;
                                    unsigned int bits_11 = __as_u32(stash[(stash_token_0 * 16 + rnd_8) * 128 + stash_lane]);
                                    if (bits_11 == 2147483648u) {
                                        bits_11 = 0;
                                    }
                                    unsigned int key_19 = bits_11 | 2147483648u;
                                    if ((bits_11 & 2147483648u) != 0) {
                                        key_19 = bits_11 ^ 4294967295u;
                                    }
                                    unsigned int key_0_3 = key_19;
                                    int stash_above_1 = (int)(index_12 < stash_live_1) & (int)(stash_prefix_1 < (int)(key_0_3 >> stash_shift_1));
                                    unsigned int _vote_53 = __ballot_sync(0xFFFFFFFF, stash_above_1 != 0);
                                    if (stash_above_1 != 0) {
                                        int _popc_43 = __popc(_vote_53 & stash_below);
                                        SelectedIds[stash_token_0 * 2048 + (stash_slot_1 + _popc_43)] = (index_12 / 128 * 3 + 1) * 128 + index_12 % 128;
                                        unsigned long long id_record_7 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((index_12 / 128 * 3 + 1) * 128 + index_12 % 128);
                                        reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                        reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(stash_mailbox_1 + (stash_slot_1 + _popc_43)) * 8)[0] = id_record_7;
                                    }
                                    int _popc_44 = __popc(_vote_53);
                                    stash_slot_1 = stash_slot_1 + _popc_44;
                                }
                            }
                        }
                    }
                }
                if (long_context != 0) {
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    {
                        unsigned int lanes_below_1 = ((unsigned int)1 << (unsigned int)lane) - 1;
                        int rounds_8 = 0;
                        if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                            rounds_8 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                        }
                        int rounds_0_2 = rounds_8;
                        if (tid < 4) {
                            near_offsets[tid] = (int)(emission[tid * 59 + 2] & 65535);
                        }
                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                        int slow_rounds_1 = rounds_0_2;
                        int lists_ok = keep_meta[16];
                        if (lists_ok != 0) {
                            int key_warp_1 = warp % 4;
                            int half_2 = warp / 4;
                            unsigned int lanes_below_0 = ((unsigned int)1 << (unsigned int)lane) - 1;
                            int rounds_1_1 = 0;
                            if (bid * 128 < ((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128)) {
                                rounds_1_1 = (((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) - 1 - bid * 128) / 18432 + 1;
                            }
                            int rounds_2_1 = rounds_1_1;
                            #pragma unroll 1
                            for (int item_74 = tid; item_74 < 912; item_74 += 256) {
                                if ((1 & (int)(near_meta[item_74 / 228] == 0)) != 0) {
                                    near_counts[item_74] = 0;
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            #pragma unroll 1
                            for (int pair_13 = 0; pair_13 < 2; pair_13++) {
                                int token_11 = pair_13 * 2 + half_2;
                                if (token_11 < 4) {
                                    if ((position + token_11 + 1) * (int)(OnlyRow[0] == token_11) > 2048 && (1 & (int)(near_meta[token_11] == 0)) != 0) {
                                        unsigned int threshold = emission[token_11 * 59];
                                        unsigned int limit = emission[token_11 * 59 + 1];
                                        int _min_20 = ((keep_meta[warp * 2 + pair_13]) < (256) ? (keep_meta[warp * 2 + pair_13]) : (256));
                                        int length_4 = _min_20;
                                        #pragma unroll 1
                                        for (int base_12 = 0; base_12 < length_4; base_12 += 32) {
                                            int present_6 = (int)(length_4 > base_12 + lane);
                                            int index_13 = 0;
                                            unsigned int key_20 = 0;
                                            if (present_6 != 0) {
                                                unsigned int word_9 = keep_words[((warp * 2 + pair_13) * 256 + (base_12 + lane)) * 2];
                                                index_13 = (int)(word_9 & 2147483647);
                                                key_20 = keep_words[((warp * 2 + pair_13) * 256 + (base_12 + lane)) * 2 + 1];
                                            }
                                            int stored_flag = 0;
                                            if (length_4 > base_12 + lane) {
                                                unsigned int word_10 = keep_words[((warp * 2 + pair_13) * 256 + (base_12 + lane)) * 2];
                                                stored_flag = (int)(word_10 >> 31);
                                            }
                                            int exact = (int)(key_20 > threshold) | (int)(key_20 == threshold && limit >= (unsigned int)((index_13 / 128 * 3 + 1) * 128 + index_13 % 128));
                                            int take = exact;
                                            int take_0 = present_6 & take;
                                            if (take_0 != 0) {
                                                atomicAdd(&near_counts[(token_11 * 57 + index_13 / 18432) * 4 + key_warp_1], 1);
                                            }
                                        }
                                    }
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            if (warp < 4) {
                                int lean_token = warp;
                                if ((1 & (int)(near_meta[lean_token] == 0)) != 0) {
                                    int lean_low = 2 * lane;
                                    int lean_counts[8];
                                    int lean_totals[2];
                                    #pragma unroll
                                    for (int lean_half_1 = 0; lean_half_1 < 2; lean_half_1++) {
                                        int lean_round = lean_low + lean_half_1;
                                        int lean_in_block = 0;
                                        #pragma unroll
                                        for (int warp_11 = 0; warp_11 < 4; warp_11++) {
                                            lean_counts[lean_half_1 * 4 + warp_11] = 0;
                                            if (lean_round < rounds_2_1) {
                                                lean_counts[lean_half_1 * 4 + warp_11] = near_counts[(lean_token * 57 + lean_round) * 4 + warp_11];
                                                near_offsets[(lean_token * 57 + lean_round) * 4 + warp_11] = lean_in_block;
                                            }
                                            lean_in_block = lean_in_block + lean_counts[lean_half_1 * 4 + warp_11];
                                        }
                                        lean_totals[lean_half_1] = lean_in_block;
                                    }
                                    int lean_pair = lean_totals[0] + lean_totals[1];
                                    int lean_inclusive = lean_pair;
                                    int _shfl_up_50 = __shfl_up_sync(0xFFFFFFFF, lean_inclusive, 1, 32);
                                    int lean_carried = _shfl_up_50;
                                    if (lane >= 1) {
                                        lean_inclusive = lean_inclusive + lean_carried;
                                    }
                                    int _shfl_up_51 = __shfl_up_sync(0xFFFFFFFF, lean_inclusive, 2, 32);
                                    int lean_carried_0 = _shfl_up_51;
                                    if (lane >= 2) {
                                        lean_inclusive = lean_inclusive + lean_carried_0;
                                    }
                                    int _shfl_up_52 = __shfl_up_sync(0xFFFFFFFF, lean_inclusive, 4, 32);
                                    int lean_carried_1 = _shfl_up_52;
                                    if (lane >= 4) {
                                        lean_inclusive = lean_inclusive + lean_carried_1;
                                    }
                                    int _shfl_up_53 = __shfl_up_sync(0xFFFFFFFF, lean_inclusive, 8, 32);
                                    int lean_carried_2 = _shfl_up_53;
                                    if (lane >= 8) {
                                        lean_inclusive = lean_inclusive + lean_carried_2;
                                    }
                                    int _shfl_up_54 = __shfl_up_sync(0xFFFFFFFF, lean_inclusive, 16, 32);
                                    int lean_carried_3 = _shfl_up_54;
                                    if (lane >= 16) {
                                        lean_inclusive = lean_inclusive + lean_carried_3;
                                    }
                                    int lean_first = (int)(emission[lean_token * 59 + 2] & 65535) + lean_inclusive - lean_pair;
                                    if (lean_low < rounds_2_1) {
                                        round_first[lean_token * 57 + lean_low] = lean_first;
                                    }
                                    if (rounds_2_1 > lean_low + 1) {
                                        round_first[lean_token * 57 + lean_low + 1] = lean_first + lean_totals[0];
                                    }
                                    #pragma unroll
                                    for (int warp_12 = 0; warp_12 < 4; warp_12++) {
                                        int lean_warp_pair = lean_counts[warp_12] + lean_counts[4 + warp_12];
                                        int lean_warp_incl = lean_warp_pair;
                                        int _shfl_up_55 = __shfl_up_sync(0xFFFFFFFF, lean_warp_incl, 1, 32);
                                        int lean_warp_carried = _shfl_up_55;
                                        if (lane >= 1) {
                                            lean_warp_incl = lean_warp_incl + lean_warp_carried;
                                        }
                                        int _shfl_up_56 = __shfl_up_sync(0xFFFFFFFF, lean_warp_incl, 2, 32);
                                        int lean_warp_carried_0 = _shfl_up_56;
                                        if (lane >= 2) {
                                            lean_warp_incl = lean_warp_incl + lean_warp_carried_0;
                                        }
                                        int _shfl_up_57 = __shfl_up_sync(0xFFFFFFFF, lean_warp_incl, 4, 32);
                                        int lean_warp_carried_1 = _shfl_up_57;
                                        if (lane >= 4) {
                                            lean_warp_incl = lean_warp_incl + lean_warp_carried_1;
                                        }
                                        int _shfl_up_58 = __shfl_up_sync(0xFFFFFFFF, lean_warp_incl, 8, 32);
                                        int lean_warp_carried_2 = _shfl_up_58;
                                        if (lane >= 8) {
                                            lean_warp_incl = lean_warp_incl + lean_warp_carried_2;
                                        }
                                        int _shfl_up_59 = __shfl_up_sync(0xFFFFFFFF, lean_warp_incl, 16, 32);
                                        int lean_warp_carried_3 = _shfl_up_59;
                                        if (lane >= 16) {
                                            lean_warp_incl = lean_warp_incl + lean_warp_carried_3;
                                        }
                                        int lean_earlier = lean_warp_incl - lean_warp_pair;
                                        if (lean_low < rounds_2_1) {
                                            near_prefix[(lean_token * 57 + lean_low) * 4 + warp_12] = lean_earlier;
                                        }
                                        if (rounds_2_1 > lean_low + 1) {
                                            near_prefix[(lean_token * 57 + lean_low + 1) * 4 + warp_12] = lean_earlier + lean_counts[warp_12];
                                        }
                                    }
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            #pragma unroll 1
                            for (int pair_14 = 0; pair_14 < 2; pair_14++) {
                                int token_12 = pair_14 * 2 + half_2;
                                if (token_12 < 4) {
                                    if ((position + token_12 + 1) * (int)(OnlyRow[0] == token_12) > 2048 && (1 & (int)(near_meta[token_12] == 0)) != 0) {
                                        unsigned int threshold_1 = emission[token_12 * 59];
                                        unsigned int limit_1 = emission[token_12 * 59 + 1];
                                        int mailbox = ((epoch + 1) % 2 * 4 + (unsigned int)token_12) * 2048;
                                        int _min_21 = ((keep_meta[warp * 2 + pair_14]) < (256) ? (keep_meta[warp * 2 + pair_14]) : (256));
                                        int length_5 = _min_21;
                                        int seen = 0;
                                        #pragma unroll 1
                                        for (int base_13 = 0; base_13 < length_5; base_13 += 32) {
                                            int present_7 = (int)(length_5 > base_13 + lane);
                                            int index_14 = 0;
                                            unsigned int key_21 = 0;
                                            if (present_7 != 0) {
                                                unsigned int word_11 = keep_words[((warp * 2 + pair_14) * 256 + (base_13 + lane)) * 2];
                                                index_14 = (int)(word_11 & 2147483647);
                                                key_21 = keep_words[((warp * 2 + pair_14) * 256 + (base_13 + lane)) * 2 + 1];
                                            }
                                            int stored_flag_1 = 0;
                                            if (length_5 > base_13 + lane) {
                                                unsigned int word_12 = keep_words[((warp * 2 + pair_14) * 256 + (base_13 + lane)) * 2];
                                                stored_flag_1 = (int)(word_12 >> 31);
                                            }
                                            int exact_1 = (int)(key_21 > threshold_1) | (int)(key_21 == threshold_1 && limit_1 >= (unsigned int)((index_14 / 128 * 3 + 1) * 128 + index_14 % 128));
                                            int take_1 = exact_1;
                                            int take_0_1 = present_7 & take_1;
                                            unsigned int _vote_54 = __ballot_sync(0xFFFFFFFF, take_0_1 != 0);
                                            if (take_0_1 != 0) {
                                                int rnd_9 = index_14 / 18432;
                                                int table = (token_12 * 57 + rnd_9) * 4 + key_warp_1;
                                                unsigned int block_record = emission[token_12 * 59 + 2 + rnd_9];
                                                int _popc_45 = __popc(_vote_54 & lanes_below_0);
                                                int own_slot = round_first[token_12 * 57 + rnd_9] + near_offsets[table] + seen + _popc_45 - near_prefix[table];
                                                SelectedIds[token_12 * 2048 + own_slot] = (index_14 / 128 * 3 + 1) * 128 + index_14 % 128;
                                                unsigned long long id_record_8 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((index_14 / 128 * 3 + 1) * 128 + index_14 % 128);
                                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                                reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(mailbox + own_slot) * 8)[0] = id_record_8;
                                            }
                                            int _popc_46 = __popc(_vote_54);
                                            seen = seen + _popc_46;
                                        }
                                    }
                                }
                            }
                            slow_rounds_1 = 0;
                        }
                        for (int window_1 = 0; window_1 < slow_rounds_1; window_1 += 16) {
                            if ((int)(((position + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position + 4) / 128 % 3 == 1) * ((position + 4) % 128) > 73728) != 0) {
                                if (tid == 0) {
                                    coarse_scan[13] = 0;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (tid < 64) {
                                    int check_token = tid / 16;
                                    int check_round = window_1 + tid % 16;
                                    int check_live = (position + check_token + 1) * (int)(OnlyRow[0] == check_token);
                                    int rounds_1_2 = 0;
                                    if (bid * 128 < (check_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(check_live / 128 % 3 == 1) * (check_live % 128)) {
                                        rounds_1_2 = ((check_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(check_live / 128 % 3 == 1) * (check_live % 128) - 1 - bid * 128) / 18432 + 1;
                                    }
                                    if (check_live > 2048 && check_round < rounds_1_2 && (1 & (int)(near_meta[check_token] == 0)) != 0) {
                                        unsigned int check_record = emission[check_token * 59 + 2 + check_round];
                                        check_record = emission[check_token * 59 + 2];
                                        if (check_record >> 16 != 0) {
                                            coarse_scan[13] = 1;
                                        }
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int selected_here = coarse_scan[13];
                                if (selected_here != 0) {
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                    #pragma unroll
                                    for (int part_8 = 0; part_8 < 8; part_8++) {
                                        int chunk_12 = tid + part_8 * 256;
                                        int token_13 = chunk_12 / 512;
                                        int rnd_10 = window_1 + chunk_12 / 32 % 16;
                                        int column_6 = chunk_12 % 32 * 4;
                                        asm volatile(
                                            "{\n\t"
                                            ".reg .pred p;\n\t"
                                            "setp.ne.b32 p, %0, 0;\n\t"
                                            "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                            "}"
                                            :: "r"((token_13 < 4 && rnd_10 < rounds_0_2) ? 1 : 0), "r"(stash_addr + (unsigned int)(chunk_12 * 16)), "l"(Scores + (token_13 * score_stride + (((rnd_10 * 18432 + bid * 128) / 128 * 3 + 1) * 128 + (rnd_10 * 18432 + bid * 128) % 128) + column_6)));
                                    }
                                    asm volatile("cp.async.commit_group;");
                                    asm volatile("cp.async.wait_group 0;");
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                }
                            }
                            int _min_22 = ((rounds_0_2 - window_1) < (16) ? (rounds_0_2 - window_1) : (16));
                            int span = _min_22;
                            for (int count_unit = warp; count_unit < 4 * span; count_unit += 8) {
                                int count_token = count_unit / span;
                                int count_rnd = window_1 + count_unit % span;
                                int count_live = (position + count_token + 1) * (int)(OnlyRow[0] == count_token);
                                int round_count = 0;
                                unsigned int count_record = emission[count_token * 59 + 2];
                                int rounds_1_3 = 0;
                                if (bid * 128 < (count_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(count_live / 128 % 3 == 1) * (count_live % 128)) {
                                    rounds_1_3 = ((count_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(count_live / 128 % 3 == 1) * (count_live % 128) - 1 - bid * 128) / 18432 + 1;
                                }
                                if (count_live > 2048 && count_rnd < rounds_1_3 && (1 & (int)(near_meta[count_token] == 0)) != 0 && count_record >> 16 != 0) {
                                    unsigned int count_threshold = emission[count_token * 59];
                                    unsigned int count_limit = emission[count_token * 59 + 1];
                                    #pragma unroll
                                    for (int count_part = 0; count_part < 4; count_part++) {
                                        int count_index = bid * 128 + count_rnd * 18432 + count_part * 32 + lane;
                                        unsigned int bits_12 = __as_u32(stash[(count_token * 16 + (count_rnd - window_1)) * 128 + (count_part * 32 + lane)]);
                                        if (bits_12 == 2147483648u) {
                                            bits_12 = 0;
                                        }
                                        unsigned int key_22 = bits_12 | 2147483648u;
                                        if ((bits_12 & 2147483648u) != 0) {
                                            key_22 = bits_12 ^ 4294967295u;
                                        }
                                        unsigned int count_key = key_22;
                                        int exact_2 = (int)(count_key > count_threshold) | (int)(count_key == count_threshold && count_limit >= (unsigned int)((count_index / 128 * 3 + 1) * 128 + count_index % 128));
                                        int take_2 = exact_2;
                                        int count_take = (int)(count_index < (count_live / 128 - 1 + 3 - 1) / 3 * 128 + (int)(count_live / 128 % 3 == 1) * (count_live % 128)) & take_2;
                                        unsigned int _vote_55 = __ballot_sync(0xFFFFFFFF, count_take != 0);
                                        int _popc_47 = __popc(_vote_55);
                                        round_count = round_count + _popc_47;
                                    }
                                }
                                if (lane == 0) {
                                    near_counts[(count_token * 57 + count_rnd) * 4] = round_count;
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            if (tid < 4) {
                                int carry = near_offsets[tid];
                                for (int carry_rnd = window_1; carry_rnd < window_1 + span; carry_rnd++) {
                                    round_first[tid * 57 + carry_rnd] = carry;
                                    carry = carry + near_counts[(tid * 57 + carry_rnd) * 4];
                                }
                                near_offsets[tid] = carry;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            for (int unit = warp; unit < 4 * span * 2; unit += 8) {
                                int token_14 = unit / (span * 2);
                                int rnd_11 = window_1 + unit / 2 % span;
                                int half_3 = unit % 2;
                                int live_2 = (position + token_14 + 1) * (int)(OnlyRow[0] == token_14);
                                unsigned int block_record_1 = emission[token_14 * 59 + 2 + rnd_11];
                                block_record_1 = (unsigned int)round_first[token_14 * 57 + rnd_11] | (unsigned int)near_counts[(token_14 * 57 + rnd_11) * 4] << 16;
                                int rounds_1_4 = 0;
                                if (bid * 128 < (live_2 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_2 / 128 % 3 == 1) * (live_2 % 128)) {
                                    rounds_1_4 = ((live_2 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_2 / 128 % 3 == 1) * (live_2 % 128) - 1 - bid * 128) / 18432 + 1;
                                }
                                if (live_2 > 2048 && rnd_11 < rounds_1_4 && block_record_1 >> 16 != 0 && (1 & (int)(near_meta[token_14] == 0)) != 0) {
                                    unsigned int threshold_2 = emission[token_14 * 59];
                                    unsigned int limit_2 = emission[token_14 * 59 + 1];
                                    int mailbox_1 = ((epoch + 1) % 2 * 4 + (unsigned int)token_14) * 2048;
                                    int slot_5 = (int)(block_record_1 & 65535);
                                    #pragma unroll
                                    for (int part_9 = 0; part_9 < 4; part_9++) {
                                        int index_15 = bid * 128 + rnd_11 * 18432 + part_9 * 32 + lane;
                                        unsigned int bits_13 = __as_u32(stash[(token_14 * 16 + (rnd_11 - window_1)) * 128 + (part_9 * 32 + lane)]);
                                        if (bits_13 == 2147483648u) {
                                            bits_13 = 0;
                                        }
                                        unsigned int key_23 = bits_13 | 2147483648u;
                                        if ((bits_13 & 2147483648u) != 0) {
                                            key_23 = bits_13 ^ 4294967295u;
                                        }
                                        unsigned int key_0_4 = key_23;
                                        int exact_3 = (int)(key_0_4 > threshold_2) | (int)(key_0_4 == threshold_2 && limit_2 >= (unsigned int)((index_15 / 128 * 3 + 1) * 128 + index_15 % 128));
                                        int take_3 = exact_3;
                                        int take_1_1 = (int)(index_15 < (live_2 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_2 / 128 % 3 == 1) * (live_2 % 128)) & take_3;
                                        unsigned int _vote_56 = __ballot_sync(0xFFFFFFFF, take_1_1 != 0);
                                        if (take_1_1 != 0 && half_3 == part_9 / 2) {
                                            int _popc_48 = __popc(_vote_56 & lanes_below_1);
                                            int own_slot_1 = slot_5 + _popc_48;
                                            SelectedIds[token_14 * 2048 + own_slot_1] = (index_15 / 128 * 3 + 1) * 128 + index_15 % 128;
                                            unsigned long long id_record_9 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((index_15 / 128 * 3 + 1) * 128 + index_15 % 128);
                                            reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                            reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(mailbox_1 + own_slot_1) * 8)[0] = id_record_9;
                                        }
                                        int _popc_49 = __popc(_vote_56);
                                        slot_5 = slot_5 + _popc_49;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (bid >= 144 && bid < 148) {
                int token_15 = bid - 144;
                if ((position + token_15 + 1) * (int)(OnlyRow[0] == token_15) > 2048) {
                    unsigned int launch_epoch_6 = epoch_slot[0];
                    unsigned int early_generation = launch_epoch_6 + 1;
                    int early_parity = (int)((early_generation - 1) % 2);
                    if (warp == 0) {
                        unsigned long long early_word = 0;
                        for (int _poll_5 = 0; _poll_5 < 1; _poll_5 += 0) {
                            int early_ready = 1;
                            if (lane < 2) {
                                early_word = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((early_parity * 3 + 1) * 4 + token_15) * 4224 + lane) * 8)))[0];
                                early_ready = (int)((unsigned int)(early_word >> 32) == early_generation);
                            }
                            int _vote_58 = __all_sync(0xFFFFFFFF, early_ready != 0);
                            if (_vote_58 != 0) {
                                break;
                            }
                            unsigned long long gtimer_0;
                            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0) :: "memory");
                            unsigned long long backoff_start = gtimer_0;
                            for (int _backoff = 0; _backoff < 1; _backoff += 0) {
                                unsigned long long gtimer_1;
                                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_1) :: "memory");
                                unsigned long long backoff_now = gtimer_1;
                                int _vote_59 = __all_sync(0xFFFFFFFF, backoff_now - backoff_start >= 256);
                                if (_vote_59 != 0) {
                                    break;
                                }
                            }
                        }
                        unsigned int early_low = (unsigned int)early_word;
                        if (lane < 2) {
                            shard_in[4 * lane] = early_low & 65535;
                            shard_in[4 * lane + 1] = early_low >> 16;
                        }
                        if (lane == 2 || lane == 3 || lane == 7) {
                            shard_in[lane] = 0;
                        }
                    }
                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                    {
                        int staged_above = (int)refine_in[0];
                        int staged_candidates = (int)refine_in[1];
                        int full_scan = (int)(staged_candidates > 16240);
                        if (tid == 0) {
                            atomicAdd(&SelectState[264548], 1);
                            if (full_scan != 0) {
                                atomicAdd(&SelectState[264549], 1);
                            }
                        }
                        if (full_scan == 0) {
                            int _min_43 = ((staged_candidates) < (16240) ? (staged_candidates) : (16240));
                            int live_3 = position + token_15 + 1;
                            int blocks_1 = (live_3 + 128 - 1) / 128;
                            int cache_first = (blocks_1 + 3) / 4 * 4;
                            cache_first = 144;
                            unsigned int largest_1 = refine_in[2];
                            unsigned int smallest = refine_in[3] ^ 4294967295u;
                            #pragma unroll
                            for (int part_10 = 0; part_10 < 4; part_10++) {
                                refine_words[32624 + part_10 * 256 + tid] = 0;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            unsigned int launch_epoch_0 = epoch_slot[0];
                            unsigned int candidate_generation = launch_epoch_0 + 1;
                            int candidate_parity = (int)((candidate_generation - 1) % 2);
                            unsigned int largest_key = 0;
                            unsigned int inverted_key = 0;
                            for (int base_14 = 0; base_14 < _min_43; base_14 += 2048) {
                                unsigned long long id_words[8];
                                unsigned long long key_words[8];
                                for (int _poll_6 = 0; _poll_6 < 1; _poll_6 += 0) {
                                    int candidate_ready = 1;
                                    #pragma unroll
                                    for (int item_75 = 0; item_75 < 8; item_75++) {
                                        int poll_slot = base_14 + item_75 * 256 + tid;
                                        id_words[item_75] = 0;
                                        key_words[item_75] = 0;
                                        if (poll_slot < _min_43) {
                                            int record_offset = ((candidate_parity * 4 + token_15) * 16240 + poll_slot) * 16;
                                            id_words[item_75] = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + record_offset))[0];
                                            key_words[item_75] = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (record_offset + 8)))[0];
                                            candidate_ready = candidate_ready & (int)((unsigned int)(id_words[item_75] >> 32) == candidate_generation && (unsigned int)(key_words[item_75] >> 32) == candidate_generation);
                                        }
                                    }
                                    int _vote_71 = __all_sync(0xFFFFFFFF, candidate_ready != 0);
                                    if (_vote_71 != 0) {
                                        break;
                                    }
                                    unsigned long long gtimer_0_1;
                                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_0_1) :: "memory");
                                    unsigned long long backoff_start_1 = gtimer_0_1;
                                    for (int _backoff_1 = 0; _backoff_1 < 1; _backoff_1 += 0) {
                                        unsigned long long gtimer_1_1;
                                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gtimer_1_1) :: "memory");
                                        unsigned long long backoff_now_1 = gtimer_1_1;
                                        int _vote_72 = __all_sync(0xFFFFFFFF, backoff_now_1 - backoff_start_1 >= 256);
                                        if (_vote_72 != 0) {
                                            break;
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int item_76 = 0; item_76 < 8; item_76++) {
                                    int store_slot = base_14 + item_76 * 256 + tid;
                                    if (store_slot < _min_43) {
                                        unsigned int candidate_key = (unsigned int)key_words[item_76];
                                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(refine_words_addr + (unsigned int)((cache_first + store_slot * 2) * 4)), "r"((unsigned int)id_words[item_76]), "r"(candidate_key) : "memory");
                                        atomicAdd(&refine_words[32624 + (int)(candidate_key >> 10 & 1023)], 1);
                                        unsigned int _max_49 = ((largest_key) > (candidate_key) ? (largest_key) : (candidate_key));
                                        largest_key = _max_49;
                                        unsigned int _max_50 = ((inverted_key) > (candidate_key ^ 4294967295u) ? (inverted_key) : (candidate_key ^ 4294967295u));
                                        inverted_key = _max_50;
                                    }
                                }
                            }
                            unsigned int _warp_redux_u32_29;
                            asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_29) : "r"(largest_key));
                            largest_key = _warp_redux_u32_29;
                            unsigned int _warp_redux_u32_30;
                            asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_30) : "r"(inverted_key));
                            inverted_key = _warp_redux_u32_30;
                            if (lane == 0) {
                                atomicMax(&shard_in[2], largest_key);
                                atomicMax(&shard_in[3], inverted_key);
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            largest_1 = shard_in[2];
                            smallest = shard_in[3] ^ 4294967295u;
                            unsigned int threshold_3 = largest_1;
                            int remaining_need = 2048 - staged_above;
                            int ties = _min_43;
                            if (largest_1 != smallest) {
                                int _clz_0 = __clz(largest_1 ^ smallest);
                                int lean_bits = 32 - _clz_0;
                                unsigned int lean_prefix = largest_1 >> (unsigned int)lean_bits;
                                lean_bits = 20;
                                lean_prefix = largest_1 >> 20;
                                #pragma unroll 1
                                for (int lean_pass = 0; lean_pass < 2; lean_pass++) {
                                    if (lean_bits > 0) {
                                        int _min_44 = ((lean_bits) < (10) ? (lean_bits) : (10));
                                        int pass_bits = _min_44;
                                        unsigned int pass_shift = (unsigned int)(lean_bits - pass_bits);
                                        unsigned int pass_mask = ((unsigned int)1 << (unsigned int)pass_bits) - 1;
                                        if (lean_pass != 0) {
                                            #pragma unroll
                                            for (int part_11 = 0; part_11 < 4; part_11++) {
                                                refine_words[32624 + part_11 * 256 + tid] = 0;
                                            }
                                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                                            for (int index_16 = tid; index_16 < _min_43; index_16 += 256) {
                                                unsigned int _refine_words_reg_9[2];
                                                {
                                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                                    #pragma unroll
                                                    for (int _lr = 0; _lr < 2; _lr++)
                                                        _refine_words_reg_9[_lr] = _smem_ptr[(cache_first + index_16 * 2) + _lr];
                                                }
                                                if (_refine_words_reg_9[1] >> (unsigned int)lean_bits == lean_prefix) {
                                                    atomicAdd(&refine_words[32624 + (int)(_refine_words_reg_9[1] >> pass_shift & pass_mask)], 1);
                                                }
                                            }
                                        }
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        int wide_top = 1023 - tid * 4;
                                        int wide_counts[4];
                                        int wide_own = 0;
                                        #pragma unroll
                                        for (int item_77 = 0; item_77 < 4; item_77++) {
                                            wide_counts[item_77] = (int)refine_words[32624 + wide_top - item_77];
                                            wide_own = wide_own + wide_counts[item_77];
                                        }
                                        int inclusive = wide_own;
                                        int _shfl_up_110 = __shfl_up_sync(0xFFFFFFFF, inclusive, 1, 32);
                                        int carried_4 = _shfl_up_110;
                                        if (lane >= 1) {
                                            inclusive = inclusive + carried_4;
                                        }
                                        int _shfl_up_111 = __shfl_up_sync(0xFFFFFFFF, inclusive, 2, 32);
                                        int carried_0_1 = _shfl_up_111;
                                        if (lane >= 2) {
                                            inclusive = inclusive + carried_0_1;
                                        }
                                        int _shfl_up_112 = __shfl_up_sync(0xFFFFFFFF, inclusive, 4, 32);
                                        int carried_1_1 = _shfl_up_112;
                                        if (lane >= 4) {
                                            inclusive = inclusive + carried_1_1;
                                        }
                                        int _shfl_up_113 = __shfl_up_sync(0xFFFFFFFF, inclusive, 8, 32);
                                        int carried_2_1 = _shfl_up_113;
                                        if (lane >= 8) {
                                            inclusive = inclusive + carried_2_1;
                                        }
                                        int _shfl_up_114 = __shfl_up_sync(0xFFFFFFFF, inclusive, 16, 32);
                                        int carried_3_1 = _shfl_up_114;
                                        if (lane >= 16) {
                                            inclusive = inclusive + carried_3_1;
                                        }
                                        if (lane == 31) {
                                            warp_eq[warp] = inclusive;
                                        }
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        int before = 0;
                                        int total_4 = 0;
                                        #pragma unroll
                                        for (int warp_13 = 0; warp_13 < 8; warp_13++) {
                                            int count_1 = warp_eq[warp_13];
                                            if (warp > warp_13) {
                                                before = before + count_1;
                                            }
                                            total_4 = total_4 + count_1;
                                        }
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        if (remaining_need > before + inclusive - wide_own && remaining_need <= before + inclusive - wide_own + wide_own) {
                                            int wide_running = before + inclusive - wide_own;
                                            int wide_found = 0;
                                            #pragma unroll
                                            for (int item_78 = 0; item_78 < 4; item_78++) {
                                                wide_running = wide_running + wide_counts[item_78];
                                                if (wide_found == 0 && wide_running >= remaining_need) {
                                                    control[0] = wide_top - item_78;
                                                    control[1] = wide_running - wide_counts[item_78];
                                                    control[2] = wide_counts[item_78];
                                                    wide_found = 1;
                                                }
                                            }
                                        }
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        int lean_digit = control[0];
                                        int lean_above = control[1];
                                        ties = control[2];
                                        asm volatile("barrier.sync 8, 256;" ::: "memory");
                                        lean_prefix = lean_prefix << (unsigned int)pass_bits | (unsigned int)lean_digit;
                                        remaining_need = remaining_need - lean_above;
                                        lean_bits = lean_bits - pass_bits;
                                        if (lean_pass == 0) {
                                        }
                                    }
                                }
                                threshold_3 = lean_prefix;
                            }
                            unsigned int limit_3 = 4294967295;
                            if (remaining_need < ties) {
                                for (int block_2 = tid; block_2 < blocks_1; block_2 += 256) {
                                    tie_blocks[block_2] = 0;
                                }
                                if (tid < 4) {
                                    tie_bits[tid] = 0;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                for (int index_17 = tid; index_17 < _min_43; index_17 += 256) {
                                    unsigned int _refine_words_reg_10[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_words_reg_10[_lr] = _smem_ptr[(cache_first + index_17 * 2) + _lr];
                                    }
                                    if (_refine_words_reg_10[1] == threshold_3) {
                                        atomicAdd(&tie_blocks[_refine_words_reg_10[0] / 128], 1);
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int span_1 = (blocks_1 + 256 - 1) / 256;
                                int _min_45 = ((tid * span_1) < (blocks_1) ? (tid * span_1) : (blocks_1));
                                int begin = _min_45;
                                int _min_46 = ((begin + span_1) < (blocks_1) ? (begin + span_1) : (blocks_1));
                                int end = _min_46;
                                int own = 0;
                                for (int block_3 = begin; block_3 < end; block_3++) {
                                    own = own + (int)tie_blocks[block_3];
                                }
                                int inclusive_1 = own;
                                int _shfl_up_115 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 1, 32);
                                int carried_5 = _shfl_up_115;
                                if (lane >= 1) {
                                    inclusive_1 = inclusive_1 + carried_5;
                                }
                                int _shfl_up_116 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 2, 32);
                                int carried_0_2 = _shfl_up_116;
                                if (lane >= 2) {
                                    inclusive_1 = inclusive_1 + carried_0_2;
                                }
                                int _shfl_up_117 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 4, 32);
                                int carried_1_2 = _shfl_up_117;
                                if (lane >= 4) {
                                    inclusive_1 = inclusive_1 + carried_1_2;
                                }
                                int _shfl_up_118 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 8, 32);
                                int carried_2_2 = _shfl_up_118;
                                if (lane >= 8) {
                                    inclusive_1 = inclusive_1 + carried_2_2;
                                }
                                int _shfl_up_119 = __shfl_up_sync(0xFFFFFFFF, inclusive_1, 16, 32);
                                int carried_3_2 = _shfl_up_119;
                                if (lane >= 16) {
                                    inclusive_1 = inclusive_1 + carried_3_2;
                                }
                                if (lane == 31) {
                                    warp_eq[warp] = inclusive_1;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int before_1 = 0;
                                int total_5 = 0;
                                #pragma unroll
                                for (int warp_14 = 0; warp_14 < 8; warp_14++) {
                                    int count_2 = warp_eq[warp_14];
                                    if (warp > warp_14) {
                                        before_1 = before_1 + count_2;
                                    }
                                    total_5 = total_5 + count_2;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (remaining_need > before_1 + inclusive_1 - own && remaining_need <= before_1 + inclusive_1 - own + own) {
                                    int running_1 = before_1 + inclusive_1 - own;
                                    int found = 0;
                                    for (int block_4 = begin; block_4 < end; block_4++) {
                                        int count_3 = (int)tie_blocks[block_4];
                                        if (found == 0 && remaining_need <= running_1 + count_3) {
                                            control[0] = block_4;
                                            control[1] = remaining_need - running_1;
                                            found = 1;
                                        }
                                        running_1 = running_1 + count_3;
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int target = control[0];
                                int rank = control[1];
                                for (int index_18 = tid; index_18 < _min_43; index_18 += 256) {
                                    unsigned int _refine_words_reg_11[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_words_reg_11[_lr] = _smem_ptr[(cache_first + index_18 * 2) + _lr];
                                    }
                                    if (_refine_words_reg_11[1] == threshold_3 && (int)_refine_words_reg_11[0] / 128 == target) {
                                        int bit = (int)_refine_words_reg_11[0] % 128;
                                        atomicAdd(&tie_bits[bit / 32], (unsigned int)1 << (unsigned int)(bit % 32));
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int position_in_block = 0;
                                int seen_1 = 0;
                                #pragma unroll
                                for (int word_13 = 0; word_13 < 4; word_13++) {
                                    unsigned int mask = tie_bits[word_13];
                                    #pragma unroll 1
                                    for (int rolled_bit = 0; rolled_bit < 32; rolled_bit++) {
                                        if ((mask >> (unsigned int)rolled_bit & 1) != 0) {
                                            seen_1 = seen_1 + 1;
                                            if (seen_1 == rank) {
                                                position_in_block = word_13 * 32 + rolled_bit;
                                            }
                                        }
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                limit_3 = (unsigned int)(target * 128 + position_in_block);
                            }
                            int direct_now_5 = 0;
                            direct_now_5 = (int)(position + 4 > 65536) & (int)(position + 4 <= 884736);
                            if (direct_now_5 != 0) {
                                int own_first = (int)shard_in[4];
                                int own_count = (int)shard_in[5];
                                int warp_span = (own_count + 256 - 1) / 256 * 32;
                                int _min_47 = ((warp * warp_span) < (own_count) ? (warp * warp_span) : (own_count));
                                int warp_begin = own_first + _min_47;
                                int _min_48 = ((warp * warp_span + warp_span) < (own_count) ? (warp * warp_span + warp_span) : (own_count));
                                int warp_end = own_first + _min_48;
                                unsigned int chunk_below = ((unsigned int)1 << (unsigned int)lane) - 1;
                                int warp_chosen = 0;
                                #pragma unroll 4
                                for (int count_chunk = warp_begin; count_chunk < warp_end; count_chunk += 32) {
                                    int count_index_1 = count_chunk + lane;
                                    int _min_49 = ((count_index_1) < (warp_end - 1) ? (count_index_1) : (warp_end - 1));
                                    unsigned int _refine_words_reg_12[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_words_reg_12[_lr] = _smem_ptr[(cache_first + _min_49 * 2) + _lr];
                                    }
                                    int count_take_1 = (int)(count_index_1 < warp_end) & ((int)(_refine_words_reg_12[1] > threshold_3) | (int)(_refine_words_reg_12[1] == threshold_3 && _refine_words_reg_12[0] <= limit_3));
                                    unsigned int _vote_73 = __ballot_sync(0xFFFFFFFF, count_take_1 != 0);
                                    int _popc_56 = __popc(_vote_73);
                                    warp_chosen = warp_chosen + _popc_56;
                                }
                                int lower_span = (own_first + 256 - 1) / 256 * 32;
                                int _min_50 = ((warp * lower_span) < (own_first) ? (warp * lower_span) : (own_first));
                                int lower_begin = _min_50;
                                int _min_51 = ((warp * lower_span + lower_span) < (own_first) ? (warp * lower_span + lower_span) : (own_first));
                                int lower_end = _min_51;
                                int lower_chosen_warp = 0;
                                #pragma unroll 4
                                for (int lower_chunk = lower_begin; lower_chunk < lower_end; lower_chunk += 32) {
                                    int lower_index = lower_chunk + lane;
                                    int _min_52 = ((lower_index) < (lower_end - 1) ? (lower_index) : (lower_end - 1));
                                    unsigned int _refine_words_reg_13[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_words_reg_13[_lr] = _smem_ptr[(cache_first + _min_52 * 2) + _lr];
                                    }
                                    int lower_take = (int)(lower_index < lower_end) & ((int)(_refine_words_reg_13[1] > threshold_3) | (int)(_refine_words_reg_13[1] == threshold_3 && _refine_words_reg_13[0] <= limit_3));
                                    unsigned int _vote_74 = __ballot_sync(0xFFFFFFFF, lower_take != 0);
                                    int _popc_57 = __popc(_vote_74);
                                    lower_chosen_warp = lower_chosen_warp + _popc_57;
                                }
                                if (lane == 0) {
                                    warp_eq[warp] = warp_chosen + lower_chosen_warp * 65536;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int warps_before = 0;
                                int own_chosen = 0;
                                int lower_chosen = 0;
                                #pragma unroll
                                for (int warp_15 = 0; warp_15 < 8; warp_15++) {
                                    int warp_word = warp_eq[warp_15];
                                    int warp_count = warp_word & 65535;
                                    if (warp > warp_15) {
                                        warps_before = warps_before + warp_count;
                                    }
                                    own_chosen = own_chosen + warp_count;
                                    lower_chosen = lower_chosen + (warp_word >> 16);
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int emit_slot = warps_before + (int)shard_in[0] + lower_chosen;
                                int emit_mailbox = ((epoch + 1) % 2 * 4 + (unsigned int)token_15) * 2048;
                                int stage_slot = warps_before;
                                #pragma unroll 2
                                for (int stage_chunk = warp_begin; stage_chunk < warp_end; stage_chunk += 32) {
                                    int stage_index = stage_chunk + lane;
                                    int _min_53 = ((stage_index) < (warp_end - 1) ? (stage_index) : (warp_end - 1));
                                    unsigned int _refine_words_reg_14[2];
                                    {
                                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                        #pragma unroll
                                        for (int _lr = 0; _lr < 2; _lr++)
                                            _refine_words_reg_14[_lr] = _smem_ptr[(cache_first + _min_53 * 2) + _lr];
                                    }
                                    int stage_take = (int)(stage_index < warp_end) & ((int)(_refine_words_reg_14[1] > threshold_3) | (int)(_refine_words_reg_14[1] == threshold_3 && _refine_words_reg_14[0] <= limit_3));
                                    unsigned int _vote_75 = __ballot_sync(0xFFFFFFFF, stage_take != 0);
                                    if (stage_take != 0) {
                                        int _popc_58 = __popc(_vote_75 & chunk_below);
                                        refine_words[33648 + stage_slot + _popc_58] = _refine_words_reg_14[0];
                                    }
                                    int _popc_59 = __popc(_vote_75);
                                    stage_slot = stage_slot + _popc_59;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int staged_first = emit_slot - warps_before;
                                #pragma unroll 1
                                for (int staged_index = tid; staged_index < own_chosen; staged_index += 256) {
                                    SelectedIds[token_15 * 2048 + (staged_first + staged_index)] = (int)refine_words[33648 + staged_index];
                                    unsigned long long id_record_10 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)(int)refine_words[33648 + staged_index];
                                    reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base3 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base4 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base5 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base6 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                    reinterpret_cast<volatile unsigned long long*>(selection_base7 + (unsigned long long)(emit_mailbox + (staged_first + staged_index)) * 8)[0] = id_record_10;
                                }
                            }
                            asm volatile("barrier.sync 11, 384;" ::: "memory");
                            mbarrier_wait(x_full_addr, 0);
                            unsigned int own_first_word = shard_in[4];
                            unsigned int own_count_word = shard_in[5];
                            int own_first_1 = (int)own_first_word;
                            int own_end = own_first_1 + (int)own_count_word;
                            unsigned int lower_taken = 0;
                            for (int index_19 = tid; index_19 < _min_43; index_19 += 256) {
                                unsigned int _refine_words_reg_15[2];
                                {
                                    const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(refine_words);
                                    #pragma unroll
                                    for (int _lr = 0; _lr < 2; _lr++)
                                        _refine_words_reg_15[_lr] = _smem_ptr[(cache_first + index_19 * 2) + _lr];
                                }
                                int take_4 = (int)(_refine_words_reg_15[1] > threshold_3) | (int)(_refine_words_reg_15[1] == threshold_3 && _refine_words_reg_15[0] <= limit_3);
                                if (take_4 != 0 && own_first_1 <= index_19 && own_end > index_19) {
                                    atomicAdd(&refine_words[(int)(_refine_words_reg_15[0] / 128 / 3 % 144)], 1);
                                }
                                lower_taken = lower_taken + (unsigned int)(take_4 != 0 && own_first_1 > index_19);
                            }
                            unsigned int _warp_redux_u32_31;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_31) : "r"(lower_taken));
                            lower_taken = _warp_redux_u32_31;
                            if (lane == 0 && lower_taken != 0) {
                                atomicAdd(&shard_in[7], lower_taken);
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            if (tid < 144) {
                                unsigned long long record_2 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)threshold_3;
                                int index_20 = 65632 + (token_15 * 144 + tid) * 59 * 2;
                                reinterpret_cast<volatile unsigned long long*>(SelectState + index_20)[0] = record_2;
                                unsigned long long record_0 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)limit_3;
                                int index_1_1 = 65632 + ((token_15 * 144 + tid) * 59 + 1) * 2;
                                reinterpret_cast<volatile unsigned long long*>(SelectState + index_1_1)[0] = record_0;
                            }
                            int cta_count = 0;
                            if (tid < 144) {
                                cta_count = (int)refine_words[tid];
                            }
                            int inclusive_2 = cta_count;
                            int _shfl_up_120 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 1, 32);
                            int carried_6 = _shfl_up_120;
                            if (lane >= 1) {
                                inclusive_2 = inclusive_2 + carried_6;
                            }
                            int _shfl_up_121 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 2, 32);
                            int carried_1_3 = _shfl_up_121;
                            if (lane >= 2) {
                                inclusive_2 = inclusive_2 + carried_1_3;
                            }
                            int _shfl_up_122 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 4, 32);
                            int carried_2_3 = _shfl_up_122;
                            if (lane >= 4) {
                                inclusive_2 = inclusive_2 + carried_2_3;
                            }
                            int _shfl_up_123 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 8, 32);
                            int carried_3_3 = _shfl_up_123;
                            if (lane >= 8) {
                                inclusive_2 = inclusive_2 + carried_3_3;
                            }
                            int _shfl_up_124 = __shfl_up_sync(0xFFFFFFFF, inclusive_2, 16, 32);
                            int carried_4_1 = _shfl_up_124;
                            if (lane >= 16) {
                                inclusive_2 = inclusive_2 + carried_4_1;
                            }
                            if (lane == 31) {
                                warp_eq[warp] = inclusive_2;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int before_2 = 0;
                            int total_6 = 0;
                            #pragma unroll
                            for (int warp_16 = 0; warp_16 < 8; warp_16++) {
                                int count_4 = warp_eq[warp_16];
                                if (warp > warp_16) {
                                    before_2 = before_2 + count_4;
                                }
                                total_6 = total_6 + count_4;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            unsigned int lower_above_word = shard_in[6];
                            unsigned int lower_taken_word = shard_in[7];
                            if (tid < 144) {
                                unsigned long long record_3 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((unsigned int)(before_2 + inclusive_2 - cta_count + (int)(lower_above_word + lower_taken_word)) | (unsigned int)cta_count << 16);
                                int index_21 = 65632 + ((token_15 * 144 + tid) * 59 + 2) * 2;
                                reinterpret_cast<volatile unsigned long long*>(SelectState + index_21)[0] = record_3;
                            }
                            if (tid == 0) {
                                unsigned int word_14[1];
                                {
                                    uint32_t _scalar_bits_28;
                                    asm volatile("ld.global.cg.b32 %0, [%1];"
                                        : "=r"(_scalar_bits_28) : "l"((const void*)(SelectState + (264564))) : "memory");
                                    word_14[0] = (unsigned int)_scalar_bits_28;
                                }
                                unsigned int previous = word_14[0];
                                int parity_1 = (int)((epoch + 1 - 1) % 2);
                                int coarse_bucket = (int)refine_in[1];
                                if (previous != 0 && (int)refine_in[1] <= 8192 && !0) {
                                    int centred_1 = (int)(previous >> 15) - 2048;
                                    int _max_51 = ((centred_1 / 32 * 32) > (0) ? (centred_1 / 32 * 32) : (0));
                                    int _min_54 = ((_max_51) < (126976) ? (_max_51) : (126976));
                                    int _max_52 = ((((int)(threshold_3 >> 15) - _min_54) / 32) > (0) ? (((int)(threshold_3 >> 15) - _min_54) / 32) : (0));
                                    int _min_55 = ((_max_52) < (127) ? (_max_52) : (127));
                                    int group_11 = _min_55;
                                    unsigned int word_0_1[1];
                                    {
                                        uint32_t _scalar_bits_29;
                                        asm volatile("ld.global.cg.b32 %0, [%1];"
                                            : "=r"(_scalar_bits_29) : "l"((const void*)(SelectState + (263520 + (parity_1 * 4 + token_15) * 128 + group_11))) : "memory");
                                        word_0_1[0] = (unsigned int)_scalar_bits_29;
                                    }
                                    unsigned int group_total = word_0_1[0];
                                    unsigned int launch_epoch_1_1 = epoch_slot[0];
                                    unsigned long long polled = 0;
                                    for (int _poll_7 = 0; _poll_7 < 1; _poll_7 += 0) {
                                        polled = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_1 * 3 * 4 + token_15) * 4224 + (4096 + group_11)) * 8)))[0];
                                        if ((unsigned int)(polled >> 32) == launch_epoch_1_1 + 1) {
                                            break;
                                        }
                                    }
                                    group_total = group_total + (unsigned int)polled;
                                    unsigned int launch_epoch_2_1 = epoch_slot[0];
                                    unsigned long long polled_3 = 0;
                                    for (int _poll_8 = 0; _poll_8 < 1; _poll_8 += 0) {
                                        polled_3 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_1 * 3 + 2) * 4 + token_15) * 4224 + (4096 + group_11)) * 8)))[0];
                                        if ((unsigned int)(polled_3 >> 32) == launch_epoch_2_1 + 1) {
                                            break;
                                        }
                                    }
                                    group_total = group_total + (unsigned int)polled_3;
                                    coarse_bucket = (int)group_total;
                                }
                                if (previous == 0 && (int)refine_in[1] <= 8192 && !0) {
                                    unsigned int word_0_2[1];
                                    {
                                        uint32_t _scalar_bits_30;
                                        asm volatile("ld.global.cg.b32 %0, [%1];"
                                            : "=r"(_scalar_bits_30) : "l"((const void*)(SelectState + (264566 + ((parity_1 * 4 + token_15) * 4096 + (int)(threshold_3 >> 20)) * 2))) : "memory");
                                        word_0_2[0] = (unsigned int)_scalar_bits_30;
                                    }
                                    unsigned int bin_total = word_0_2[0];
                                    unsigned int launch_epoch_1_2 = epoch_slot[0];
                                    unsigned long long bin_polled = 0;
                                    for (int _poll_9 = 0; _poll_9 < 1; _poll_9 += 0) {
                                        bin_polled = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_1 * 3 * 4 + token_15) * 4224 + (int)(threshold_3 >> 20)) * 8)))[0];
                                        if ((int)((unsigned int)(bin_polled >> 40) == (launch_epoch_1_2 + 1 & 16777215)) != 0) {
                                            break;
                                        }
                                    }
                                    bin_total = bin_total + ((unsigned int)bin_polled & 1048575);
                                    unsigned int launch_epoch_2_2 = epoch_slot[0];
                                    unsigned long long bin_polled_3 = 0;
                                    for (int _poll_10 = 0; _poll_10 < 1; _poll_10 += 0) {
                                        bin_polled_3 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_1 * 3 + 2) * 4 + token_15) * 4224 + (int)(threshold_3 >> 20)) * 8)))[0];
                                        if ((int)((unsigned int)(bin_polled_3 >> 40) == (launch_epoch_2_2 + 1 & 16777215)) != 0) {
                                            break;
                                        }
                                    }
                                    bin_total = bin_total + ((unsigned int)bin_polled_3 & 1048575);
                                    coarse_bucket = (int)bin_total;
                                }
                                unsigned int next_seed = threshold_3 & 4294967294u;
                                if (coarse_bucket > 8192) {
                                    next_seed = next_seed | 1;
                                }
                                if ((next_seed & 1) == 0 && threshold_3 >= 3254779904u) {
                                    int below = 0;
                                    if (previous == 0) {
                                        int digit_below = (int)(threshold_3 >> 20) - 1;
                                        if (digit_below >= 0) {
                                            unsigned int word_0_3[1];
                                            {
                                                uint32_t _scalar_bits_31;
                                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                                    : "=r"(_scalar_bits_31) : "l"((const void*)(SelectState + (264566 + ((parity_1 * 4 + token_15) * 4096 + digit_below) * 2))) : "memory");
                                                word_0_3[0] = (unsigned int)_scalar_bits_31;
                                            }
                                            unsigned int bin_total_1 = word_0_3[0];
                                            unsigned int launch_epoch_1_3 = epoch_slot[0];
                                            unsigned long long bin_polled_1 = 0;
                                            for (int _poll_11 = 0; _poll_11 < 1; _poll_11 += 0) {
                                                bin_polled_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_1 * 3 * 4 + token_15) * 4224 + digit_below) * 8)))[0];
                                                if ((int)((unsigned int)(bin_polled_1 >> 40) == (launch_epoch_1_3 + 1 & 16777215)) != 0) {
                                                    break;
                                                }
                                            }
                                            bin_total_1 = bin_total_1 + ((unsigned int)bin_polled_1 & 1048575);
                                            unsigned int launch_epoch_2_3 = epoch_slot[0];
                                            unsigned long long bin_polled_3_1 = 0;
                                            for (int _poll_12 = 0; _poll_12 < 1; _poll_12 += 0) {
                                                bin_polled_3_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_1 * 3 + 2) * 4 + token_15) * 4224 + digit_below) * 8)))[0];
                                                if ((int)((unsigned int)(bin_polled_3_1 >> 40) == (launch_epoch_2_3 + 1 & 16777215)) != 0) {
                                                    break;
                                                }
                                            }
                                            bin_total_1 = bin_total_1 + ((unsigned int)bin_polled_3_1 & 1048575);
                                            below = (int)bin_total_1;
                                        }
                                    } else {
                                        int centred_2 = (int)(previous >> 15) - 2048;
                                        int _max_53 = ((centred_2 / 32 * 32) > (0) ? (centred_2 / 32 * 32) : (0));
                                        int _min_56 = ((_max_53) < (126976) ? (_max_53) : (126976));
                                        int group_below = ((int)(threshold_3 >> 15) - _min_56) / 32 - 1;
                                        if (group_below >= 0 && group_below < 127) {
                                            unsigned int word_0_4[1];
                                            {
                                                uint32_t _scalar_bits_32;
                                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                                    : "=r"(_scalar_bits_32) : "l"((const void*)(SelectState + (263520 + (parity_1 * 4 + token_15) * 128 + group_below))) : "memory");
                                                word_0_4[0] = (unsigned int)_scalar_bits_32;
                                            }
                                            unsigned int group_total_1 = word_0_4[0];
                                            unsigned int launch_epoch_1_4 = epoch_slot[0];
                                            unsigned long long polled_1 = 0;
                                            for (int _poll_13 = 0; _poll_13 < 1; _poll_13 += 0) {
                                                polled_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_1 * 3 * 4 + token_15) * 4224 + (4096 + group_below)) * 8)))[0];
                                                if ((unsigned int)(polled_1 >> 32) == launch_epoch_1_4 + 1) {
                                                    break;
                                                }
                                            }
                                            group_total_1 = group_total_1 + (unsigned int)polled_1;
                                            unsigned int launch_epoch_2_4 = epoch_slot[0];
                                            unsigned long long polled_3_1 = 0;
                                            for (int _poll_14 = 0; _poll_14 < 1; _poll_14 += 0) {
                                                polled_3_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_1 * 3 + 2) * 4 + token_15) * 4224 + (4096 + group_below)) * 8)))[0];
                                                if ((unsigned int)(polled_3_1 >> 32) == launch_epoch_2_4 + 1) {
                                                    break;
                                                }
                                            }
                                            group_total_1 = group_total_1 + (unsigned int)polled_3_1;
                                            below = (int)group_total_1;
                                        }
                                    }
                                    if (below > 8192) {
                                        next_seed = next_seed | 1;
                                    }
                                }
                                SelectState[264544] = next_seed;
                            }
                        } else {
                            asm volatile("barrier.sync 11, 384;" ::: "memory");
                            mbarrier_wait(x_full_addr, 0);
                            int count_5 = CurPos[0] + token_15 + 1;
                            int row_12 = token_15 * score_stride;
                            unsigned int prefix_4 = 0;
                            int need = 2048;
                            int coarse_bucket_1 = 0;
                            #pragma unroll 1
                            for (int radix_pass = 0; radix_pass < 4; radix_pass++) {
                                hist[tid] = 0;
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                for (int index_22 = tid; index_22 < count_5; index_22 += 256) {
                                    float value_5[1];
                                    {
                                        uint32_t _scalar_bits_33;
                                        asm volatile("ld.global.cg.b32 %0, [%1];"
                                            : "=r"(_scalar_bits_33) : "l"((const void*)(Scores + (row_12 + index_22))) : "memory");
                                        value_5[0] = __uint_as_float(_scalar_bits_33);
                                    }
                                    unsigned int bits_14 = __as_u32(value_5[0]);
                                    if (bits_14 == 2147483648u) {
                                        bits_14 = 0;
                                    }
                                    unsigned int key_24 = bits_14 | 2147483648u;
                                    if ((bits_14 & 2147483648u) != 0) {
                                        key_24 = bits_14 ^ 4294967295u;
                                    }
                                    unsigned int key_0_5 = key_24;
                                    if (radix_pass == 0) {
                                        atomicAdd(&hist[key_0_5 >> (unsigned int)(24 - 8 * radix_pass) & 255], 1);
                                    } else if (key_0_5 >> (unsigned int)(24 - 8 * radix_pass + 8) == prefix_4) {
                                        atomicAdd(&hist[key_0_5 >> (unsigned int)(24 - 8 * radix_pass) & 255], 1);
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                if (warp == 0) {
                                    int top_bin = 255 - lane * 8;
                                    int counts[8];
                                    int own_1 = 0;
                                    #pragma unroll
                                    for (int item_79 = 0; item_79 < 8; item_79++) {
                                        counts[item_79] = (int)hist[top_bin - item_79];
                                        own_1 = own_1 + counts[item_79];
                                    }
                                    int inclusive_3 = own_1;
                                    int _shfl_up_125 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 1, 32);
                                    int carried_7 = _shfl_up_125;
                                    if (lane >= 1) {
                                        inclusive_3 = inclusive_3 + carried_7;
                                    }
                                    int _shfl_up_126 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 2, 32);
                                    int carried_0_3 = _shfl_up_126;
                                    if (lane >= 2) {
                                        inclusive_3 = inclusive_3 + carried_0_3;
                                    }
                                    int _shfl_up_127 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 4, 32);
                                    int carried_1_4 = _shfl_up_127;
                                    if (lane >= 4) {
                                        inclusive_3 = inclusive_3 + carried_1_4;
                                    }
                                    int _shfl_up_128 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 8, 32);
                                    int carried_2_4 = _shfl_up_128;
                                    if (lane >= 8) {
                                        inclusive_3 = inclusive_3 + carried_2_4;
                                    }
                                    int _shfl_up_129 = __shfl_up_sync(0xFFFFFFFF, inclusive_3, 16, 32);
                                    int carried_3_4 = _shfl_up_129;
                                    if (lane >= 16) {
                                        inclusive_3 = inclusive_3 + carried_3_4;
                                    }
                                    unsigned int _vote_76 = __ballot_sync(0xFFFFFFFF, inclusive_3 >= need);
                                    int _ffs_27 = __ffs(_vote_76);
                                    if (lane == _ffs_27 - 1) {
                                        int running_2 = inclusive_3 - own_1;
                                        int found_1 = 0;
                                        #pragma unroll
                                        for (int item_80 = 0; item_80 < 8; item_80++) {
                                            running_2 = running_2 + counts[item_80];
                                            if (found_1 == 0 && running_2 >= need) {
                                                control[0] = top_bin - item_80;
                                                control[1] = running_2 - counts[item_80];
                                                found_1 = 1;
                                            }
                                        }
                                    }
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int digit_2 = control[0];
                                int above_4 = control[1];
                                prefix_4 = prefix_4 << 8 | (unsigned int)digit_2;
                                need = need - above_4;
                                if (radix_pass == 1) {
                                    if (tid == 0) {
                                        #pragma unroll
                                        for (int nibble = 0; nibble < 16; nibble++) {
                                            coarse_bucket_1 = coarse_bucket_1 + (int)hist[(digit_2 & 240) + nibble];
                                        }
                                    }
                                    asm volatile("barrier.sync 8, 256;" ::: "memory");
                                }
                            }
                            if (tid == 0) {
                                unsigned int word_15[1];
                                {
                                    uint32_t _scalar_bits_34;
                                    asm volatile("ld.global.cg.b32 %0, [%1];"
                                        : "=r"(_scalar_bits_34) : "l"((const void*)(SelectState + (264564))) : "memory");
                                    word_15[0] = (unsigned int)_scalar_bits_34;
                                }
                                unsigned int previous_1 = word_15[0];
                                int parity_2 = (int)((epoch + 1 - 1) % 2);
                                int coarse_bucket_0 = coarse_bucket_1;
                                if (previous_1 != 0 && coarse_bucket_1 <= 8192 && !1) {
                                    int centred_3 = (int)(previous_1 >> 15) - 2048;
                                    int _max_54 = ((centred_3 / 32 * 32) > (0) ? (centred_3 / 32 * 32) : (0));
                                    int _min_57 = ((_max_54) < (126976) ? (_max_54) : (126976));
                                    int _max_55 = ((((int)(prefix_4 >> 15) - _min_57) / 32) > (0) ? (((int)(prefix_4 >> 15) - _min_57) / 32) : (0));
                                    int _min_58 = ((_max_55) < (127) ? (_max_55) : (127));
                                    int group_12 = _min_58;
                                    unsigned int word_0_5[1];
                                    {
                                        uint32_t _scalar_bits_35;
                                        asm volatile("ld.global.cg.b32 %0, [%1];"
                                            : "=r"(_scalar_bits_35) : "l"((const void*)(SelectState + (263520 + (parity_2 * 4 + token_15) * 128 + group_12))) : "memory");
                                        word_0_5[0] = (unsigned int)_scalar_bits_35;
                                    }
                                    unsigned int group_total_2 = word_0_5[0];
                                    unsigned int launch_epoch_1_5 = epoch_slot[0];
                                    unsigned long long polled_2 = 0;
                                    for (int _poll_15 = 0; _poll_15 < 1; _poll_15 += 0) {
                                        polled_2 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_2 * 3 * 4 + token_15) * 4224 + (4096 + group_12)) * 8)))[0];
                                        if ((unsigned int)(polled_2 >> 32) == launch_epoch_1_5 + 1) {
                                            break;
                                        }
                                    }
                                    group_total_2 = group_total_2 + (unsigned int)polled_2;
                                    unsigned int launch_epoch_2_5 = epoch_slot[0];
                                    unsigned long long polled_3_2 = 0;
                                    for (int _poll_16 = 0; _poll_16 < 1; _poll_16 += 0) {
                                        polled_3_2 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_2 * 3 + 2) * 4 + token_15) * 4224 + (4096 + group_12)) * 8)))[0];
                                        if ((unsigned int)(polled_3_2 >> 32) == launch_epoch_2_5 + 1) {
                                            break;
                                        }
                                    }
                                    group_total_2 = group_total_2 + (unsigned int)polled_3_2;
                                    coarse_bucket_0 = (int)group_total_2;
                                }
                                if (previous_1 == 0 && coarse_bucket_1 <= 8192 && !1) {
                                    unsigned int word_0_6[1];
                                    {
                                        uint32_t _scalar_bits_36;
                                        asm volatile("ld.global.cg.b32 %0, [%1];"
                                            : "=r"(_scalar_bits_36) : "l"((const void*)(SelectState + (264566 + ((parity_2 * 4 + token_15) * 4096 + (int)(prefix_4 >> 20)) * 2))) : "memory");
                                        word_0_6[0] = (unsigned int)_scalar_bits_36;
                                    }
                                    unsigned int bin_total_2 = word_0_6[0];
                                    unsigned int launch_epoch_1_6 = epoch_slot[0];
                                    unsigned long long bin_polled_2 = 0;
                                    for (int _poll_17 = 0; _poll_17 < 1; _poll_17 += 0) {
                                        bin_polled_2 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_2 * 3 * 4 + token_15) * 4224 + (int)(prefix_4 >> 20)) * 8)))[0];
                                        if ((int)((unsigned int)(bin_polled_2 >> 40) == (launch_epoch_1_6 + 1 & 16777215)) != 0) {
                                            break;
                                        }
                                    }
                                    bin_total_2 = bin_total_2 + ((unsigned int)bin_polled_2 & 1048575);
                                    unsigned int launch_epoch_2_6 = epoch_slot[0];
                                    unsigned long long bin_polled_3_2 = 0;
                                    for (int _poll_18 = 0; _poll_18 < 1; _poll_18 += 0) {
                                        bin_polled_3_2 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_2 * 3 + 2) * 4 + token_15) * 4224 + (int)(prefix_4 >> 20)) * 8)))[0];
                                        if ((int)((unsigned int)(bin_polled_3_2 >> 40) == (launch_epoch_2_6 + 1 & 16777215)) != 0) {
                                            break;
                                        }
                                    }
                                    bin_total_2 = bin_total_2 + ((unsigned int)bin_polled_3_2 & 1048575);
                                    coarse_bucket_0 = (int)bin_total_2;
                                }
                                unsigned int next_seed_1 = prefix_4 & 4294967294u;
                                if (coarse_bucket_0 > 8192) {
                                    next_seed_1 = next_seed_1 | 1;
                                }
                                if ((next_seed_1 & 1) == 0 && prefix_4 >= 3254779904u) {
                                    int below_1 = 0;
                                    if (previous_1 == 0) {
                                        int digit_below_1 = (int)(prefix_4 >> 20) - 1;
                                        if (digit_below_1 >= 0) {
                                            unsigned int word_0_7[1];
                                            {
                                                uint32_t _scalar_bits_37;
                                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                                    : "=r"(_scalar_bits_37) : "l"((const void*)(SelectState + (264566 + ((parity_2 * 4 + token_15) * 4096 + digit_below_1) * 2))) : "memory");
                                                word_0_7[0] = (unsigned int)_scalar_bits_37;
                                            }
                                            unsigned int bin_total_3 = word_0_7[0];
                                            unsigned int launch_epoch_1_7 = epoch_slot[0];
                                            unsigned long long bin_polled_4 = 0;
                                            for (int _poll_19 = 0; _poll_19 < 1; _poll_19 += 0) {
                                                bin_polled_4 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_2 * 3 * 4 + token_15) * 4224 + digit_below_1) * 8)))[0];
                                                if ((int)((unsigned int)(bin_polled_4 >> 40) == (launch_epoch_1_7 + 1 & 16777215)) != 0) {
                                                    break;
                                                }
                                            }
                                            bin_total_3 = bin_total_3 + ((unsigned int)bin_polled_4 & 1048575);
                                            unsigned int launch_epoch_2_7 = epoch_slot[0];
                                            unsigned long long bin_polled_3_3 = 0;
                                            for (int _poll_20 = 0; _poll_20 < 1; _poll_20 += 0) {
                                                bin_polled_3_3 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_2 * 3 + 2) * 4 + token_15) * 4224 + digit_below_1) * 8)))[0];
                                                if ((int)((unsigned int)(bin_polled_3_3 >> 40) == (launch_epoch_2_7 + 1 & 16777215)) != 0) {
                                                    break;
                                                }
                                            }
                                            bin_total_3 = bin_total_3 + ((unsigned int)bin_polled_3_3 & 1048575);
                                            below_1 = (int)bin_total_3;
                                        }
                                    } else {
                                        int centred_4 = (int)(previous_1 >> 15) - 2048;
                                        int _max_56 = ((centred_4 / 32 * 32) > (0) ? (centred_4 / 32 * 32) : (0));
                                        int _min_59 = ((_max_56) < (126976) ? (_max_56) : (126976));
                                        int group_below_1 = ((int)(prefix_4 >> 15) - _min_59) / 32 - 1;
                                        if (group_below_1 >= 0 && group_below_1 < 127) {
                                            unsigned int word_0_8[1];
                                            {
                                                uint32_t _scalar_bits_38;
                                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                                    : "=r"(_scalar_bits_38) : "l"((const void*)(SelectState + (263520 + (parity_2 * 4 + token_15) * 128 + group_below_1))) : "memory");
                                                word_0_8[0] = (unsigned int)_scalar_bits_38;
                                            }
                                            unsigned int group_total_3 = word_0_8[0];
                                            unsigned int launch_epoch_1_8 = epoch_slot[0];
                                            unsigned long long polled_4 = 0;
                                            for (int _poll_21 = 0; _poll_21 < 1; _poll_21 += 0) {
                                                polled_4 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((parity_2 * 3 * 4 + token_15) * 4224 + (4096 + group_below_1)) * 8)))[0];
                                                if ((unsigned int)(polled_4 >> 32) == launch_epoch_1_8 + 1) {
                                                    break;
                                                }
                                            }
                                            group_total_3 = group_total_3 + (unsigned int)polled_4;
                                            unsigned int launch_epoch_2_8 = epoch_slot[0];
                                            unsigned long long polled_3_3 = 0;
                                            for (int _poll_22 = 0; _poll_22 < 1; _poll_22 += 0) {
                                                polled_3_3 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((parity_2 * 3 + 2) * 4 + token_15) * 4224 + (4096 + group_below_1)) * 8)))[0];
                                                if ((unsigned int)(polled_3_3 >> 32) == launch_epoch_2_8 + 1) {
                                                    break;
                                                }
                                            }
                                            group_total_3 = group_total_3 + (unsigned int)polled_3_3;
                                            below_1 = (int)group_total_3;
                                        }
                                    }
                                    if (below_1 > 8192) {
                                        next_seed_1 = next_seed_1 | 1;
                                    }
                                }
                                SelectState[264544] = next_seed_1;
                            }
                            unsigned int lanes_below_3 = ((unsigned int)1 << (unsigned int)lane) - 1;
                            int ties_seen = 0;
                            int written = 0;
                            int sent_blocks = 0;
                            if (tid < 144) {
                                refine_words[tid] = 0;
                            }
                            if (tid < 2) {
                                shard_in[6 + tid] = 0;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            for (int chunk_14 = 0; chunk_14 < count_5; chunk_14 += 256) {
                                int index_23 = chunk_14 + tid;
                                unsigned int key_25 = 0;
                                if (index_23 < count_5) {
                                    float value_6[1];
                                    {
                                        uint32_t _scalar_bits_39;
                                        asm volatile("ld.global.cg.b32 %0, [%1];"
                                            : "=r"(_scalar_bits_39) : "l"((const void*)(Scores + (row_12 + index_23))) : "memory");
                                        value_6[0] = __uint_as_float(_scalar_bits_39);
                                    }
                                    unsigned int bits_16 = __as_u32(value_6[0]);
                                    if (bits_16 == 2147483648u) {
                                        bits_16 = 0;
                                    }
                                    unsigned int key_0_6 = bits_16 | 2147483648u;
                                    if ((bits_16 & 2147483648u) != 0) {
                                        key_0_6 = bits_16 ^ 4294967295u;
                                    }
                                    key_25 = key_0_6;
                                }
                                int valid_3 = (int)(index_23 < count_5);
                                int tie = valid_3 & (int)(key_25 == prefix_4);
                                int better = valid_3 & (int)(key_25 > prefix_4);
                                unsigned int _vote_77 = __ballot_sync(0xFFFFFFFF, tie != 0);
                                if (lane == 0) {
                                    int _popc_60 = __popc(_vote_77);
                                    warp_eq[warp] = _popc_60;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int ties_before = ties_seen;
                                int chunk_ties = 0;
                                #pragma unroll
                                for (int warp_17 = 0; warp_17 < 8; warp_17++) {
                                    int ties_1 = warp_eq[warp_17];
                                    if (warp > warp_17) {
                                        ties_before = ties_before + ties_1;
                                    }
                                    chunk_ties = chunk_ties + ties_1;
                                }
                                int _popc_61 = __popc(_vote_77 & lanes_below_3);
                                int tie_rank = ties_before + _popc_61;
                                int take_5 = better | tie & (int)(tie_rank < need);
                                if (tie != 0 && tie_rank == need - 1) {
                                    control[3] = index_23;
                                }
                                unsigned int _vote_78 = __ballot_sync(0xFFFFFFFF, take_5 != 0);
                                if (lane == 0) {
                                    int _popc_62 = __popc(_vote_78);
                                    warp_sel[warp] = _popc_62;
                                }
                                asm volatile("barrier.sync 8, 256;" ::: "memory");
                                int slot_6 = written;
                                int chunk_taken = 0;
                                #pragma unroll
                                for (int warp_18 = 0; warp_18 < 8; warp_18++) {
                                    int taken = warp_sel[warp_18];
                                    if (warp > warp_18) {
                                        slot_6 = slot_6 + taken;
                                    }
                                    chunk_taken = chunk_taken + taken;
                                }
                                int scan_owner = index_23 / 128 % 3;
                                if (take_5 != 0 && scan_owner == 1) {
                                    atomicAdd(&refine_words[index_23 / 128 / 3 % 144], 1);
                                }
                                unsigned int _vote_79 = __ballot_sync(0xFFFFFFFF, take_5 != 0 && scan_owner < 1);
                                if (lane == 0 && _vote_79 != 0) {
                                    int _popc_63 = __popc(_vote_79);
                                    atomicAdd(&shard_in[7], (unsigned int)_popc_63);
                                }
                                ties_seen = ties_seen + chunk_ties;
                                written = written + chunk_taken;
                                sent_blocks = (chunk_14 + 256) / 128;
                                if (written >= 2048) {
                                    break;
                                }
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            if (tid < 144) {
                                unsigned long long record_4 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)prefix_4;
                                int index_24 = 65632 + (token_15 * 144 + tid) * 59 * 2;
                                reinterpret_cast<volatile unsigned long long*>(SelectState + index_24)[0] = record_4;
                                unsigned long long record_0_1 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)(unsigned int)control[3];
                                int index_1_2 = 65632 + ((token_15 * 144 + tid) * 59 + 1) * 2;
                                reinterpret_cast<volatile unsigned long long*>(SelectState + index_1_2)[0] = record_0_1;
                            }
                            int cta_count_1 = 0;
                            if (tid < 144) {
                                cta_count_1 = (int)refine_words[tid];
                            }
                            int inclusive_4 = cta_count_1;
                            int _shfl_up_130 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 1, 32);
                            int carried_8 = _shfl_up_130;
                            if (lane >= 1) {
                                inclusive_4 = inclusive_4 + carried_8;
                            }
                            int _shfl_up_131 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 2, 32);
                            int carried_0_4 = _shfl_up_131;
                            if (lane >= 2) {
                                inclusive_4 = inclusive_4 + carried_0_4;
                            }
                            int _shfl_up_132 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 4, 32);
                            int carried_1_5 = _shfl_up_132;
                            if (lane >= 4) {
                                inclusive_4 = inclusive_4 + carried_1_5;
                            }
                            int _shfl_up_133 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 8, 32);
                            int carried_2_5 = _shfl_up_133;
                            if (lane >= 8) {
                                inclusive_4 = inclusive_4 + carried_2_5;
                            }
                            int _shfl_up_134 = __shfl_up_sync(0xFFFFFFFF, inclusive_4, 16, 32);
                            int carried_3_5 = _shfl_up_134;
                            if (lane >= 16) {
                                inclusive_4 = inclusive_4 + carried_3_5;
                            }
                            if (lane == 31) {
                                warp_eq[warp] = inclusive_4;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            int before_3 = 0;
                            int total_7 = 0;
                            #pragma unroll
                            for (int warp_19 = 0; warp_19 < 8; warp_19++) {
                                int count_0 = warp_eq[warp_19];
                                if (warp > warp_19) {
                                    before_3 = before_3 + count_0;
                                }
                                total_7 = total_7 + count_0;
                            }
                            asm volatile("barrier.sync 8, 256;" ::: "memory");
                            unsigned int lower_above_word_1 = shard_in[6];
                            unsigned int lower_taken_word_1 = shard_in[7];
                            if (tid < 144) {
                                unsigned long long record_5 = (unsigned long long)(epoch + 1) << 32 | (unsigned long long)((unsigned int)(before_3 + inclusive_4 - cta_count_1 + (int)(lower_above_word_1 + lower_taken_word_1)) | (unsigned int)cta_count_1 << 16);
                                int index_25 = 65632 + ((token_15 * 144 + tid) * 59 + 2) * 2;
                                reinterpret_cast<volatile unsigned long long*>(SelectState + index_25)[0] = record_5;
                            }
                        }
                    }
                }
                unsigned int launch_epoch_7 = epoch_slot[0];
                unsigned int pull_generation = launch_epoch_7 + 1;
                int pull_parity = (int)(pull_generation % 2);
                int pull_row = CurPos[0] + token_15;
                unsigned long long staging = peer_base1 + (unsigned long long)917504;
                #pragma unroll
                for (int pull_part = 0; pull_part < 2; pull_part++) {
                    int pull_record = pull_part * 256 + tid;
                    int pull_valid = (int)(pull_record < 160);
                    int pull_slot = pull_record + (int)(pull_record >= 128) * 128;
                    int pull_offset = ((pull_parity * 4 + token_15) * 288 + pull_slot) * 8;
                    unsigned long long pull_word = 0;
                    for (int _poll_23 = 0; _poll_23 < 1; _poll_23 += 0) {
                        int pull_ready = 1;
                        if (pull_valid != 0) {
                            pull_word = reinterpret_cast<volatile unsigned long long*>(staging + (unsigned long long)pull_offset)[0];
                            pull_ready = (int)((unsigned int)(pull_word >> 32) == pull_generation);
                        }
                        int _vote_80 = __all_sync(0xFFFFFFFF, pull_ready != 0);
                        if (_vote_80 != 0) {
                            break;
                        }
                    }
                    if (pull_valid != 0) {
                        if (pull_record < 128) {
                            KvCacheRows[(long long)BlockTable[pull_row >> 6] * 9216 + (long long)(pull_row % 64 * 144 + pull_record)] = (unsigned int)pull_word;
                        } else {
                            uint16_t _e4m3x2_f32_0;
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(__uint_as_float((unsigned int)pull_word & 4294901760u)), "f"(__uint_as_float((unsigned int)pull_word << 16)));
                            (reinterpret_cast<uint16_t*>(PeCacheRows) + ((long long)BlockTable[pull_row >> 6] * 18432 + (long long)(pull_row % 64 * 288 + 256 + pull_record) - 128))[0] = _e4m3x2_f32_0;
                        }
                    }
                }
            }
            if (bid < 128) {
                if (tid < 96) {
                    local_o_words[tid] = 0;
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                unsigned int tag_high = (128 | epoch + 1 & 127) << 24;
                int parity_3 = (int)((epoch + 1) % 2);
                if (tid < 224) {
                    int shard_send_token = tid / 56;
                    int packed_peer = tid / 8 % 7;
                    int shard_destination = packed_peer + (int)(packed_peer >= 1);
                    int source_slot = 1 - (int)(shard_destination < 1);
                    int shard_chunk = tid % 8;
                    int shard_first = shard_send_token * 57344 + source_slot * 8192 + parity_3 * 4096 + bid * 32 + shard_chunk * 4;
                    unsigned int shard_words[4];
                    #pragma unroll
                    for (int word_16 = 0; word_16 < 4; word_16++) {
                        shard_words[word_16] = tag_high;
                    }
                    unsigned long long base_15 = peer_base0;
                    if (shard_destination == 1) {
                        base_15 = peer_base1;
                    }
                    if (shard_destination == 2) {
                        base_15 = peer_base2;
                    }
                    if (shard_destination == 3) {
                        base_15 = peer_base3;
                    }
                    if (shard_destination == 4) {
                        base_15 = peer_base4;
                    }
                    if (shard_destination == 5) {
                        base_15 = peer_base5;
                    }
                    if (shard_destination == 6) {
                        base_15 = peer_base6;
                    }
                    if (shard_destination == 7) {
                        base_15 = peer_base7;
                    }
                    asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(reinterpret_cast<unsigned int*>(base_15 + (unsigned long long)(shard_first * 4))), "r"((shard_words)[0]), "r"((shard_words)[1]), "r"((shard_words)[2]), "r"((shard_words)[3]) : "memory");
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int query_18 = warp / 2;
                int copy_item = bid * 256 + tid;
                int copy_token = copy_item / 2048;
                int copy_parity = (int)((epoch + 1) % 2);
                if (copy_token < 4 && (CurPos[0] + copy_token + 1) * (int)(OnlyRow[0] == copy_token) > 2048) {
                    unsigned long long copied = 0;
                    for (int _poll_24 = 0; _poll_24 < 1; _poll_24 += 0) {
                        copied = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)((copy_parity * 4 * 2048 + copy_item) * 8))[0];
                        int _vote_81 = __all_sync(0xFFFFFFFF, (unsigned int)(copied >> 32) == epoch + 1);
                        if (_vote_81 != 0) {
                            break;
                        }
                    }
                    SelectedIds[copy_item] = (int)(unsigned int)copied;
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                if (warp % 2 == 0 && lane < 12 && query_18 < 4) {
                    float shard_sums_1[4];
                    #pragma unroll
                    for (int word_17 = 0; word_17 < 4; word_17++) {
                        shard_sums_1[word_17] = 0.0f;
                    }
                    unsigned int _received_words_reg_0[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_0[_lr] = _smem_ptr[(query_18 * 7 * 24 + lane * 2) + _lr];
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
                    for (int word_18 = 0; word_18 < 4; word_18++) {
                        shard_sums_1[word_18] = shard_sums_1[word_18] + _received_words_reg_0_f32[word_18];
                    }
                    unsigned int _local_o_words_reg_0[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(local_o_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _local_o_words_reg_0[_lr] = _smem_ptr[(query_18 * 24 + lane * 2) + _lr];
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
                    for (int word_19 = 0; word_19 < 4; word_19++) {
                        shard_sums_1[word_19] = shard_sums_1[word_19] + _local_o_words_reg_0_f32[word_19];
                    }
                    unsigned int _received_words_reg_1[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_1[_lr] = _smem_ptr[(query_18 * 7 * 24 + 24 + lane * 2) + _lr];
                    }
                    float _received_words_reg_1_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_received_words_reg_1_f32[_pair * 2])[0]), "=f"((&_received_words_reg_1_f32[_pair * 2])[1])
                            : "r"(_received_words_reg_1[_pair]));
                    }
                    #pragma unroll
                    for (int word_20 = 0; word_20 < 4; word_20++) {
                        shard_sums_1[word_20] = shard_sums_1[word_20] + _received_words_reg_1_f32[word_20];
                    }
                    unsigned int _received_words_reg_2[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_2[_lr] = _smem_ptr[(query_18 * 7 * 24 + 48 + lane * 2) + _lr];
                    }
                    float _received_words_reg_2_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_received_words_reg_2_f32[_pair * 2])[0]), "=f"((&_received_words_reg_2_f32[_pair * 2])[1])
                            : "r"(_received_words_reg_2[_pair]));
                    }
                    #pragma unroll
                    for (int word_21 = 0; word_21 < 4; word_21++) {
                        shard_sums_1[word_21] = shard_sums_1[word_21] + _received_words_reg_2_f32[word_21];
                    }
                    unsigned int _received_words_reg_3[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_3[_lr] = _smem_ptr[(query_18 * 7 * 24 + 72 + lane * 2) + _lr];
                    }
                    float _received_words_reg_3_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_received_words_reg_3_f32[_pair * 2])[0]), "=f"((&_received_words_reg_3_f32[_pair * 2])[1])
                            : "r"(_received_words_reg_3[_pair]));
                    }
                    #pragma unroll
                    for (int word_22 = 0; word_22 < 4; word_22++) {
                        shard_sums_1[word_22] = shard_sums_1[word_22] + _received_words_reg_3_f32[word_22];
                    }
                    unsigned int _received_words_reg_4[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_4[_lr] = _smem_ptr[(query_18 * 7 * 24 + 96 + lane * 2) + _lr];
                    }
                    float _received_words_reg_4_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_received_words_reg_4_f32[_pair * 2])[0]), "=f"((&_received_words_reg_4_f32[_pair * 2])[1])
                            : "r"(_received_words_reg_4[_pair]));
                    }
                    #pragma unroll
                    for (int word_23 = 0; word_23 < 4; word_23++) {
                        shard_sums_1[word_23] = shard_sums_1[word_23] + _received_words_reg_4_f32[word_23];
                    }
                    unsigned int _received_words_reg_5[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_5[_lr] = _smem_ptr[(query_18 * 7 * 24 + 120 + lane * 2) + _lr];
                    }
                    float _received_words_reg_5_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_received_words_reg_5_f32[_pair * 2])[0]), "=f"((&_received_words_reg_5_f32[_pair * 2])[1])
                            : "r"(_received_words_reg_5[_pair]));
                    }
                    #pragma unroll
                    for (int word_24 = 0; word_24 < 4; word_24++) {
                        shard_sums_1[word_24] = shard_sums_1[word_24] + _received_words_reg_5_f32[word_24];
                    }
                    unsigned int _received_words_reg_6[2];
                    {
                        const unsigned int* _smem_ptr = reinterpret_cast<const unsigned int*>(received_words);
                        #pragma unroll
                        for (int _lr = 0; _lr < 2; _lr++)
                            _received_words_reg_6[_lr] = _smem_ptr[(query_18 * 7 * 24 + 144 + lane * 2) + _lr];
                    }
                    float _received_words_reg_6_f32[4];
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        asm volatile(
                            "{\n\t"
                            "shl.b32 %0, %2, 16;\n\t"
                            "and.b32 %1, %2, 0xffff0000;\n\t"
                            "}\n"
                            : "=f"((&_received_words_reg_6_f32[_pair * 2])[0]), "=f"((&_received_words_reg_6_f32[_pair * 2])[1])
                            : "r"(_received_words_reg_6[_pair]));
                    }
                    #pragma unroll
                    for (int word_25 = 0; word_25 < 4; word_25++) {
                        shard_sums_1[word_25] = shard_sums_1[word_25] + _received_words_reg_6_f32[word_25];
                    }
                    unsigned int shard_reduced[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(shard_sums_1[_lp*2 + 0], shard_sums_1[_lp*2+1 + 0]));
                        shard_reduced[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(local_o_words_addr + (unsigned int)((query_18 * 24 + lane * 2) * 4)), "r"(shard_reduced[0]), "r"(shard_reduced[1]) : "memory");
                }
                asm volatile("barrier.sync 8, 256;" ::: "memory");
                if (tid < 48) {
                    #pragma unroll
                    for (int token_16 = 0; token_16 < 4; token_16++) {
                        Final[token_16 * 6144 + bid * 48 + tid] = (float)local_o[token_16 * 48 + tid] + (float)residual[token_16 * 48 + tid];
                    }
                }
            }
            if (warp == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;");
                int _tmem_dealloc_addr = *((volatile int*)tmem_addr_storage);
                asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(_tmem_dealloc_addr), "r"(512));
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 8 && warp <= 11) {
        { // load_main
            {
                asm volatile("setmaxnreg.dec.sync.aligned.u32 88;");
            }
            {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            unsigned long long l2_range_policy_0;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_0) : "l"(QakiWeight), "r"(26738688), "r"(26738688));
            unsigned long long l2_range_policy_1;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_1) : "l"(WisWeight), "r"(393216), "r"(393216));
            unsigned long long l2_range_policy_2;
            asm volatile("createpolicy.range.global.L2::evict_first.L2::evict_unchanged.b64 %0, [%1], %2, %3;"
                : "=l"(l2_range_policy_2) : "l"(WqbWeight), "r"(16777216), "r"(16777216));
            if (bid < 70) {
                for (int page_3 = 0; page_3 < 4; page_3++) {
                    if (bid < 68) {
                        int slot_7 = page_3 % 4;
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_wait(ring_empty_addr + (slot_7) * 8, page_3 / 4 % 2 ^ 1);
                                mbarrier_arrive_expect_tx(ring_full_addr + (slot_7) * 8, 32768);
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_7 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(QakiWeight) + ((unsigned long long)((bid * 12 + page_3) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                       "r"(ring_full_addr + (slot_7) * 8), "l"(l2_range_policy_0) : "memory");
                            }
                        }
                    } else {
                        int slot_8 = page_3 % 4;
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_wait(ring_empty_addr + (slot_8) * 8, page_3 / 4 % 2 ^ 1);
                                mbarrier_arrive_expect_tx(ring_full_addr + (slot_8) * 8, 32768);
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_8 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(WisWeight) + ((unsigned long long)(((bid - 68) * 6 + page_3) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                       "r"(ring_full_addr + (slot_8) * 8), "l"(l2_range_policy_1) : "memory");
                            }
                        }
                    }
                }
            }
            int position_1 = CurPos[0];
            int long_context_1 = (int)(position_1 + 4 > 2048);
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
                if (tid < 280) {
                    int lane_2 = tid - 256;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(residual_addr + (unsigned int)(lane_2 * 16)), "l"(X + (lane_2 / 6 * 6144 + bid * 48 + lane_2 % 6 * 8)));
                }
                asm volatile("cp.async.commit_group;");
            }
            if (bid < 70) {
                if (bid < 68) {
                    for (int page_4 = 4; page_4 < 12; page_4++) {
                        int slot_9 = page_4 % 4;
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_wait(ring_empty_addr + (slot_9) * 8, page_4 / 4 % 2 ^ 1);
                                mbarrier_arrive_expect_tx(ring_full_addr + (slot_9) * 8, 32768);
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_9 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(QakiWeight) + ((unsigned long long)((bid * 12 + page_4) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                       "r"(ring_full_addr + (slot_9) * 8), "l"(l2_range_policy_0) : "memory");
                            }
                        }
                    }
                } else {
                    for (int page_5 = 4; page_5 < 6; page_5++) {
                        int slot_10 = page_5 % 4;
                        if (warp == 8) {
                            if (elect_sync()) {
                                mbarrier_wait(ring_empty_addr + (slot_10) * 8, page_5 / 4 % 2 ^ 1);
                                mbarrier_arrive_expect_tx(ring_full_addr + (slot_10) * 8, 32768);
                                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                    "[%0], [%1], %2, [%3], %4;"
                                    :: "r"(ring_addr + (unsigned int)(slot_10 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(WisWeight) + ((unsigned long long)(((bid - 68) * 6 + page_5) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                       "r"(ring_full_addr + (slot_10) * 8), "l"(l2_range_policy_1) : "memory");
                            }
                        }
                    }
                }
            }
            if (long_context_1 != 0 && bid < 128) {
                int wqi_first_1 = 0;
                if (bid < 68) {
                    wqi_first_1 = 12;
                }
                if (bid >= 68 && bid < 70) {
                    wqi_first_1 = 6;
                }
                for (int page_6 = 0; page_6 < 4; page_6++) {
                    int slot_11 = (wqi_first_1 + page_6) % 4;
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_wait(ring_empty_addr + (slot_11) * 8, (wqi_first_1 + page_6) / 4 % 2 ^ 1);
                            mbarrier_arrive_expect_tx(ring_full_addr + (slot_11) * 8, 32768);
                            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                                "[%0], [%1], %2, [%3], %4;"
                                :: "r"(ring_addr + (unsigned int)(slot_11 * 36864)), "l"(reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(WqbWeight) + ((unsigned long long)((bid * 4 + page_6) * 32768) * (unsigned long long)1))), "r"((uint32_t)(32768)),
                                   "r"(ring_full_addr + (slot_11) * 8), "l"(l2_range_policy_2) : "memory");
                        }
                    }
                }
                int lane_3 = tid - 256;
                int owned = (int)(lane_3 < 64);
                int _min_0 = ((lane_3) < (63) ? (lane_3) : (63));
                int index_26 = _min_0;
                #pragma unroll 1
                for (int poll = 0; poll < 1; poll += 0) {
                    int satisfied = 1;
                    if (owned != 0) {
                        uint32_t _relaxed_ld_0;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_0) : "l"(Flags + index_26) : "memory");
                        unsigned int observed = _relaxed_ld_0;
                        satisfied = (int)(observed >= epoch_1 + 1);
                    }
                    int _vote_0 = __all_sync(0xFFFFFFFF, satisfied != 0);
                    if (_vote_0 != 0) {
                        break;
                    }
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
            }
            if (bid >= 128 && bid < 132) {
                int lane_4 = tid - 256;
                int owned_1 = (int)(lane_4 < 4);
                int _min_1 = ((lane_4) < (3) ? (lane_4) : (3));
                int index_27 = 64 + _min_1;
                #pragma unroll 1
                for (int poll_1 = 0; poll_1 < 1; poll_1 += 0) {
                    int satisfied_1 = 1;
                    if (owned_1 != 0) {
                        uint32_t _relaxed_ld_1;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_1) : "l"(Flags + index_27) : "memory");
                        unsigned int observed_1 = _relaxed_ld_1;
                        satisfied_1 = (int)(observed_1 >= epoch_1 + 1);
                    }
                    int _vote_1 = __all_sync(0xFFFFFFFF, satisfied_1 != 0);
                    if (_vote_1 != 0) {
                        break;
                    }
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
            }
            if (long_context_1 != 0 && bid < 144) {
                {
                    int lane_5 = tid - 256;
                    int owned_2 = (int)(lane_5 < 2);
                    int _min_2 = ((lane_5) < (1) ? (lane_5) : (1));
                    int index_28 = 216 + _min_2;
                    #pragma unroll 1
                    for (int poll_2 = 0; poll_2 < 1; poll_2 += 0) {
                        int satisfied_2 = 1;
                        if (owned_2 != 0) {
                            uint32_t _relaxed_ld_2;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_2) : "l"(Flags + index_28) : "memory");
                            unsigned int observed_2 = _relaxed_ld_2;
                            satisfied_2 = (int)(observed_2 >= epoch_1 + 1);
                        }
                        int _vote_2 = __all_sync(0xFFFFFFFF, satisfied_2 != 0);
                        if (_vote_2 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                }
                int lane_6 = tid - 256;
                int owned_3 = (int)(lane_6 < 4);
                int _min_3 = ((lane_6) < (3) ? (lane_6) : (3));
                int index_29 = 424 + _min_3;
                #pragma unroll 1
                for (int poll_3 = 0; poll_3 < 1; poll_3 += 0) {
                    int satisfied_3 = 1;
                    if (owned_3 != 0) {
                        uint32_t _relaxed_ld_3;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_3) : "l"(Flags + index_29) : "memory");
                        unsigned int observed_3 = _relaxed_ld_3;
                        satisfied_3 = (int)(observed_3 >= epoch_1 + 1);
                    }
                    int _vote_3 = __all_sync(0xFFFFFFFF, satisfied_3 != 0);
                    if (_vote_3 != 0) {
                        break;
                    }
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int lane_0_1 = tid - 256;
                int owned_1_1 = (int)(lane_0_1 < 128);
                int _min_4 = ((lane_0_1) < (127) ? (lane_0_1) : (127));
                int index_2_1 = 444 + _min_4;
                #pragma unroll 1
                for (int poll_4 = 0; poll_4 < 1; poll_4 += 0) {
                    int satisfied_4 = 1;
                    if (owned_1_1 != 0) {
                        uint32_t _relaxed_ld_4;
                        asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_4) : "l"(Flags + index_2_1) : "memory");
                        unsigned int observed_4 = _relaxed_ld_4;
                        satisfied_4 = (int)(observed_4 >= epoch_1 + 1);
                    }
                    int _vote_4 = __all_sync(0xFFFFFFFF, satisfied_4 != 0);
                    if (_vote_4 != 0) {
                        break;
                    }
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                int ws_live = ((position_1 + 4) / 128 - 1 + 3 - 1) / 3 * 128 + (int)((position_1 + 4) / 128 % 3 == 1) * ((position_1 + 4) % 128);
                int ws_first = bid * 128;
                int ws_count = 0;
                if (ws_first < ws_live) {
                    ws_count = (ws_live - 1 - ws_first) / 18432 + 1;
                }
                int ws_streaming = 1 - (int)(ws_live <= 73728);
                if (warp < 11) {
                    for (int ws_round = warp - 7; ws_round < ws_count; ws_round += 3) {
                        if (ws_round >= 2) {
                            mbarrier_wait(ws_query_addr, 0);
                        }
                        int slot_12 = (ws_round & 1 + 2 * ws_streaming) + 2 * (1 - ws_streaming);
                        int produce_slot = slot_12;
                        int paged_tile_rows0_2 = BlockTable[((bid * 128 + ws_round * 18432) / 128 * 3 + 1) * 128 + (bid * 128 + ws_round * 18432) % 128 >> 6] * 66 - (((bid * 128 + ws_round * 18432) / 128 * 3 + 1) * 128 + (bid * 128 + ws_round * 18432) % 128 >> 6 << 6);
                        int paged_tile_rows1_2 = BlockTable[(((bid * 128 + ws_round * 18432) / 128 * 3 + 1) * 128 + (bid * 128 + ws_round * 18432) % 128 >> 6) + 1] * 66 - ((((bid * 128 + ws_round * 18432) / 128 * 3 + 1) * 128 + (bid * 128 + ws_round * 18432) % 128 >> 6) + 1 << 6);
                        if (ws_round >= 2 + 2 * ws_streaming) {
                            int use_1 = ws_round >> 1 + ws_streaming;
                            mbarrier_wait(ws_free_addr + (produce_slot) * 8, use_1 - 1 & 1);
                        }
                        int produce_block = bid * 128 + ws_round * 18432;
                        if (produce_slot == 0) {
                            int ws_base = umma_keys_addr + 4294934528u;
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                "}"
                                :: "r"((ws_live > produce_block + lane * 4) ? 1 : 0), "r"(key_scales_addr + (unsigned int)(lane * 4 * 4)), "l"(IndexKeyCache + ((long long)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4) - ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63)) * 64 + (long long)(4096 + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63) * 2))));
                            for (int part_12 = 0; part_12 < 32; part_12++) {
                                int chunk_16 = lane + part_12 * 32;
                                int row_13 = chunk_16 / 8;
                                asm volatile(
                                    "{\n\t"
                                    ".reg .pred p;\n\t"
                                    "setp.ne.b32 p, %0, 0;\n\t"
                                    "@p cp.async.cg.shared::cta.global.L2::cache_hint [%1], [%2], 16, %3;\n\t"
                                    "}"
                                    :: "r"((ws_live > produce_block + row_13) ? 1 : 0), "r"(ws_base + row_13 * 128 + (chunk_16 % 8 ^ row_13 % 8) * 16), "l"(IndexKeyCache + ((unsigned long long)(chunk_16 % 8 * 8) + (unsigned long long)(unsigned int)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_13 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_13)) * 64)), "l"(0x12F0000000000000ULL));
                            }
                            asm volatile(
                                "{\n\t"
                                "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                                "}"
                                :: "r"(ws_full_addr) : "memory");
                        } else if (produce_slot == 1) {
                            int ws_base_1 = umma_keys_addr + 4294950912u;
                            asm volatile(
                                "{\n\t"
                                ".reg .pred p;\n\t"
                                "setp.ne.b32 p, %0, 0;\n\t"
                                "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                "}"
                                :: "r"((ws_live > produce_block + lane * 4) ? 1 : 0), "r"(key_scales_addr + (unsigned int)((128 + lane * 4) * 4)), "l"(IndexKeyCache + ((long long)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4) - ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63)) * 64 + (long long)(4096 + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63) * 2))));
                            for (int part_13 = 0; part_13 < 32; part_13++) {
                                int chunk_18 = lane + part_13 * 32;
                                int row_14 = chunk_18 / 8;
                                asm volatile(
                                    "{\n\t"
                                    ".reg .pred p;\n\t"
                                    "setp.ne.b32 p, %0, 0;\n\t"
                                    "@p cp.async.cg.shared::cta.global.L2::cache_hint [%1], [%2], 16, %3;\n\t"
                                    "}"
                                    :: "r"((ws_live > produce_block + row_14) ? 1 : 0), "r"(ws_base_1 + row_14 * 128 + (chunk_18 % 8 ^ row_14 % 8) * 16), "l"(IndexKeyCache + ((unsigned long long)(chunk_18 % 8 * 8) + (unsigned long long)(unsigned int)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_14 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_14)) * 64)), "l"(0x12F0000000000000ULL));
                            }
                            asm volatile(
                                "{\n\t"
                                "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                                "}"
                                :: "r"(ws_full_addr + 8) : "memory");
                        } else {
                            if (produce_slot == 2) {
                                int ws_base_2 = umma_keys_addr;
                                asm volatile(
                                    "{\n\t"
                                    ".reg .pred p;\n\t"
                                    "setp.ne.b32 p, %0, 0;\n\t"
                                    "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                    "}"
                                    :: "r"((ws_live > produce_block + lane * 4) ? 1 : 0), "r"(key_scales_addr + (unsigned int)((256 + lane * 4) * 4)), "l"(IndexKeyCache + ((long long)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4) - ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63)) * 64 + (long long)(4096 + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63) * 2))));
                                for (int part_14 = 0; part_14 < 32; part_14++) {
                                    int chunk_19 = lane + part_14 * 32;
                                    int row_15 = chunk_19 / 8;
                                    asm volatile(
                                        "{\n\t"
                                        ".reg .pred p;\n\t"
                                        "setp.ne.b32 p, %0, 0;\n\t"
                                        "@p cp.async.cg.shared::cta.global.L2::cache_hint [%1], [%2], 16, %3;\n\t"
                                        "}"
                                        :: "r"((ws_live > produce_block + row_15) ? 1 : 0), "r"(ws_base_2 + row_15 * 128 + (chunk_19 % 8 ^ row_15 % 8) * 16), "l"(IndexKeyCache + ((unsigned long long)(chunk_19 % 8 * 8) + (unsigned long long)(unsigned int)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_15 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_15)) * 64)), "l"(0x12F0000000000000ULL));
                                }
                                asm volatile(
                                    "{\n\t"
                                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                                    "}"
                                    :: "r"(ws_full_addr + 16) : "memory");
                            } else {
                                int ws_base_3 = umma_keys_addr + 16384;
                                asm volatile(
                                    "{\n\t"
                                    ".reg .pred p;\n\t"
                                    "setp.ne.b32 p, %0, 0;\n\t"
                                    "@p cp.async.cg.shared::cta.global [%1], [%2], 16;\n\t"
                                    "}"
                                    :: "r"((ws_live > produce_block + lane * 4) ? 1 : 0), "r"(key_scales_addr + (unsigned int)((384 + lane * 4) * 4)), "l"(IndexKeyCache + ((long long)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4) - ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63)) * 64 + (long long)(4096 + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + lane * 4 & 63) * 2))));
                                for (int part_15 = 0; part_15 < 32; part_15++) {
                                    int chunk_21 = lane + part_15 * 32;
                                    int row_16 = chunk_21 / 8;
                                    asm volatile(
                                        "{\n\t"
                                        ".reg .pred p;\n\t"
                                        "setp.ne.b32 p, %0, 0;\n\t"
                                        "@p cp.async.cg.shared::cta.global.L2::cache_hint [%1], [%2], 16, %3;\n\t"
                                        "}"
                                        :: "r"((ws_live > produce_block + row_16) ? 1 : 0), "r"(ws_base_3 + row_16 * 128 + (chunk_21 % 8 ^ row_16 % 8) * 16), "l"(IndexKeyCache + ((unsigned long long)(chunk_21 % 8 * 8) + (unsigned long long)(unsigned int)(((((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_16 & 64) == 0) ? paged_tile_rows0_2 : paged_tile_rows1_2) + ((produce_block / 128 * 3 + 1) * 128 + produce_block % 128 + row_16)) * 64)), "l"(0x12F0000000000000ULL));
                                }
                                asm volatile(
                                    "{\n\t"
                                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                                    "}"
                                    :: "r"(ws_full_addr + 24) : "memory");
                            }
                        }
                    }
                }
                if (warp == 11) {
                    if (elect_sync()) {
                        mbarrier_wait(ws_query_addr, 0);
                        for (int mma_round = 0; mma_round < ws_count; mma_round++) {
                            int slot_13 = (mma_round & 1 + 2 * ws_streaming) + 2 * (1 - ws_streaming);
                            int issue_slot = slot_13;
                            int use_2 = mma_round >> 1 + ws_streaming;
                            int issue_use = use_2;
                            mbarrier_wait(ws_full_addr + (issue_slot) * 8, issue_use & 1);
                            if (mma_round >= 2 + 2 * ws_streaming) {
                                mbarrier_wait(ws_free_addr + (issue_slot) * 8, issue_use - 1 & 1);
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            if (issue_slot == 0) {
                                int _mma_a_lo_0 = ((umma_keys8_next_addr) >> 4) & 0x3FFF;
                                int _mma_b_lo_0 = ((umma_queries8_addr) >> 4) & 0x3FFF;
                                asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"(tmem_score_acc), "r"(0));
                            } else if (issue_slot == 1) {
                                int _mma_a_lo_1 = ((ws_tile1_addr) >> 4) & 0x3FFF;
                                int _mma_b_lo_1 = ((umma_queries8_addr) >> 4) & 0x3FFF;
                                asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_1), "r"(_mma_b_lo_1), "r"(tmem_score_acc_next), "r"(0));
                            } else {
                                if (issue_slot == 2) {
                                    int _mma_a_lo_2 = ((umma_keys8_addr) >> 4) & 0x3FFF;
                                    int _mma_b_lo_2 = ((umma_queries8_addr) >> 4) & 0x3FFF;
                                    asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_2), "r"(_mma_b_lo_2), "r"(tmem_score_acc_ws2), "r"(0));
                                } else {
                                    int _mma_a_lo_3 = ((ws_tile3_addr) >> 4) & 0x3FFF;
                                    int _mma_b_lo_3 = ((umma_queries8_addr) >> 4) & 0x3FFF;
                                    asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_3), "r"(_mma_b_lo_3), "r"(tmem_score_acc_ws3), "r"(0));
                                }
                            }
                            tcgen05_commit(ws_done_addr + (issue_slot) * 8);
                            tcgen05_commit(ws_empty_addr + (issue_slot) * 8);
                        }
                    }
                }
                mbarrier_wait(ws_scored_addr, 0);
                int direct_now_6 = 0;
                direct_now_6 = (int)(position_1 + 4 > 65536) & (int)(position_1 + 4 <= 884736);
                if (direct_now_6 != 0) {
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                    if (warp == 8) {
                        if (elect_sync()) {
                            asm volatile("fence.release.gpu;" ::: "memory");
                            unsigned int _atomic_old_1;
                            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                                : "=r"(_atomic_old_1) : "l"(Flags + 884), "r"(static_cast<uint32_t>(1)) : "memory");
                            unsigned int last_old = _atomic_old_1;
                            near_words[124] = (unsigned int)(last_old == 144 * epoch_1 + 144 - 1);
                        }
                    }
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    if (near_words[124] != 0) {
                        if (warp < 12) {
                            unsigned int launch_epoch_8 = epoch_slot[0];
                            unsigned int last_generation = launch_epoch_8 + 1;
                            int last_first_group = 127 - lane;
                            int last_group_base = ((int)(epoch_1 % 2) * 4 + (warp - 8)) * 128 + last_first_group;
                            unsigned int last_sums[4];
                            #pragma unroll
                            for (int item_81 = 0; item_81 < 4; item_81++) {
                                unsigned int word_26[1];
                                {
                                    uint32_t _scalar_bits_0;
                                    asm volatile("ld.global.cg.b32 %0, [%1];"
                                        : "=r"(_scalar_bits_0) : "l"((const void*)(SelectState + (263520 + last_group_base - 32 * item_81))) : "memory");
                                    word_26[0] = (unsigned int)_scalar_bits_0;
                                }
                                last_sums[item_81] = word_26[0];
                            }
                            #pragma unroll
                            for (int item_82 = 0; item_82 < 4; item_82++) {
                                unsigned long long last_record = (unsigned long long)last_generation << 32 | (unsigned long long)last_sums[item_82];
                                int last_offset = 2078720 + ((((int)(epoch_1 % 2) * 3 + 1) * 4 + (warp - 8)) * 4224 + (4096 + last_first_group - 32 * item_82)) * 8;
                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + last_offset))[0] = last_record;
                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + last_offset))[0] = last_record;
                            }
                            int last_band_before = 0;
                            int last_band_found = 0;
                            int last_band_item = 0;
                            int last_band_value = 0;
                            #pragma unroll
                            for (int item_83 = 0; item_83 < 4; item_83++) {
                                unsigned int _warp_redux_u32_0;
                                asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_0) : "r"(last_sums[item_83]));
                                int last_band_total = (int)_warp_redux_u32_0;
                                int last_band_reaches = (int)(last_band_found == 0 && last_band_before + last_band_total >= 683);
                                if (last_band_reaches != 0) {
                                    last_band_found = 1;
                                    last_band_item = item_83;
                                    last_band_value = (int)last_sums[item_83];
                                }
                                if (last_band_found == 0 && last_band_reaches == 0) {
                                    last_band_before = last_band_before + last_band_total;
                                }
                            }
                            int last_inclusive = last_band_value;
                            int _shfl_up_0 = __shfl_up_sync(0xFFFFFFFF, last_inclusive, 1, 32);
                            int last_carried = _shfl_up_0;
                            if (lane >= 1) {
                                last_inclusive = last_inclusive + last_carried;
                            }
                            int _shfl_up_1 = __shfl_up_sync(0xFFFFFFFF, last_inclusive, 2, 32);
                            int last_carried_0 = _shfl_up_1;
                            if (lane >= 2) {
                                last_inclusive = last_inclusive + last_carried_0;
                            }
                            int _shfl_up_2 = __shfl_up_sync(0xFFFFFFFF, last_inclusive, 4, 32);
                            int last_carried_1 = _shfl_up_2;
                            if (lane >= 4) {
                                last_inclusive = last_inclusive + last_carried_1;
                            }
                            int _shfl_up_3 = __shfl_up_sync(0xFFFFFFFF, last_inclusive, 8, 32);
                            int last_carried_2 = _shfl_up_3;
                            if (lane >= 8) {
                                last_inclusive = last_inclusive + last_carried_2;
                            }
                            int _shfl_up_4 = __shfl_up_sync(0xFFFFFFFF, last_inclusive, 16, 32);
                            int last_carried_3 = _shfl_up_4;
                            if (lane >= 16) {
                                last_inclusive = last_inclusive + last_carried_3;
                            }
                            int last_lane_group = last_first_group - 32 * last_band_item;
                            unsigned int _vote_6 = __ballot_sync(0xFFFFFFFF, last_band_found != 0 && last_band_before + last_inclusive - last_band_value < 683 && last_band_before + last_inclusive >= 683);
                            if (_vote_6 != 0) {
                                int _ffs_0 = __ffs(_vote_6);
                                int _shfl_0 = __shfl_sync(0xFFFFFFFF, last_lane_group, _ffs_0 - 1);
                                int last_group = _shfl_0;
                                int last_word = last_group * 32 + 32 - 1 - lane;
                                int last_bin_index = ((int)(epoch_1 % 2) * 4 + (warp - 8)) * 4096 + last_word;
                                unsigned int word_27[1];
                                {
                                    uint32_t _scalar_bits_1;
                                    asm volatile("ld.global.cg.b32 %0, [%1];"
                                        : "=r"(_scalar_bits_1) : "l"((const void*)(SelectState + (264566 + last_bin_index * 2))) : "memory");
                                    word_27[0] = (unsigned int)_scalar_bits_1;
                                }
                                unsigned int last_fine_bin = word_27[0];
                                unsigned int word_0_9[1];
                                {
                                    uint32_t _scalar_bits_2;
                                    asm volatile("ld.global.cg.b32 %0, [%1];"
                                        : "=r"(_scalar_bits_2) : "l"((const void*)(SelectState + (264566 + last_bin_index * 2 + 1))) : "memory");
                                    word_0_9[0] = (unsigned int)_scalar_bits_2;
                                }
                                unsigned long long last_bin_record = (unsigned long long)(last_generation & 16777215) << 40 | (unsigned long long)word_0_9[0] << 20 | (unsigned long long)last_fine_bin;
                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + (2078720 + ((((int)(epoch_1 % 2) * 3 + 1) * 4 + (warp - 8)) * 4224 + last_word) * 8)))[0] = last_bin_record;
                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + (2078720 + ((((int)(epoch_1 % 2) * 3 + 1) * 4 + (warp - 8)) * 4224 + last_word) * 8)))[0] = last_bin_record;
                            }
                        }
                    }
                }
                int lane_3_1 = tid - 256;
                #pragma unroll 1
                for (int _poll_25 = 0; _poll_25 < 1; _poll_25 += 0) {
                    int satisfied_5 = 1;
                    #pragma unroll
                    for (int part_16 = 0; part_16 < 2; part_16++) {
                        if (lane_3_1 + part_16 * 128 < 144) {
                            uint32_t _relaxed_ld_6;
                            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_6) : "l"(Flags + (740 + lane_3_1 + part_16 * 128)) : "memory");
                            unsigned int observed_5 = _relaxed_ld_6;
                            satisfied_5 = satisfied_5 & (int)(observed_5 >= epoch_1 + 1);
                        }
                    }
                    int _vote_7 = __all_sync(0xFFFFFFFF, satisfied_5 != 0);
                    if (_vote_7 != 0) {
                        break;
                    }
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("barrier.sync 9, 128;" ::: "memory");
                asm volatile("fence.acquire.gpu;" ::: "memory");
                int direct_now_4_1 = 0;
                direct_now_4_1 = (int)(position_1 + 4 > 65536) & (int)(position_1 + 4 <= 884736);
                if (long_context_1 == 0 || direct_now_4_1 == 0) {
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
                int direct_now_5_1 = 0;
                direct_now_5_1 = (int)(position_1 + 4 > 65536) & (int)(position_1 + 4 <= 884736);
                if (long_context_1 != 0 && direct_now_5_1 != 0) {
                    if (warp < 12) {
                        int loader_token = warp - 8;
                        if (lane == 0) {
                            loader_bounds[loader_token * 8] = coarse_scan[loader_token];
                            loader_bounds[loader_token * 8 + 1] = 0;
                            loader_bounds[loader_token * 8 + 2] = 1;
                            loader_bounds[loader_token * 8 + 3] = coarse_scan[4 + loader_token];
                            #pragma unroll
                            for (int loader_word = 4; loader_word < 8; loader_word++) {
                                loader_bounds[loader_token * 8 + loader_word] = 0;
                            }
                        }
                        int shard_token_1 = loader_token;
                        unsigned int launch_epoch_9 = epoch_slot[0];
                        unsigned int shard_generation_1 = launch_epoch_9 + 1;
                        int shard_first_group_1 = 127 - lane;
                        unsigned int shard_sums_2[12];
                        #pragma unroll
                        for (int item_84 = 0; item_84 < 4; item_84++) {
                            unsigned int word_28[1];
                            {
                                uint32_t _scalar_bits_3;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_3) : "l"((const void*)(SelectState + (263520 + ((int)(epoch_1 % 2) * 4 + shard_token_1) * 128 + shard_first_group_1 - 32 * item_84))) : "memory");
                                word_28[0] = (unsigned int)_scalar_bits_3;
                            }
                            shard_sums_2[4 + item_84] = word_28[0];
                        }
                        unsigned int cert_bin = 0;
                        unsigned int cert_upper = 0;
                        if (bid < 128) {
                            unsigned int word_29[1];
                            {
                                uint32_t _scalar_bits_4;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_4) : "l"((const void*)(SelectState + (264566 + (((int)(epoch_1 % 2) * 4 + shard_token_1) * 4096 + bid * 32 + lane) * 2))) : "memory");
                                word_29[0] = (unsigned int)_scalar_bits_4;
                            }
                            cert_bin = word_29[0];
                            unsigned int word_0_10[1];
                            {
                                uint32_t _scalar_bits_5;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_5) : "l"((const void*)(SelectState + (264566 + (((int)(epoch_1 % 2) * 4 + shard_token_1) * 4096 + bid * 32 + lane) * 2 + 1))) : "memory");
                                word_0_10[0] = (unsigned int)_scalar_bits_5;
                            }
                            cert_upper = word_0_10[0];
                        }
                        if (bid < 128) {
                            unsigned long long push_record = (unsigned long long)(shard_generation_1 & 16777215) << 40 | (unsigned long long)cert_upper << 20 | (unsigned long long)cert_bin;
                            int push_offset = 2078720 + ((((int)(epoch_1 % 2) * 3 + 1) * 4 + shard_token_1) * 4224 + (bid * 32 + lane)) * 8;
                            reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + push_offset))[0] = push_record;
                            reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + push_offset))[0] = push_record;
                        }
                        if (bid == 0) {
                            #pragma unroll
                            for (int item_85 = 0; item_85 < 4; item_85++) {
                                unsigned long long coalesced_record = (unsigned long long)shard_generation_1 << 32 | (unsigned long long)shard_sums_2[4 + item_85];
                                int coalesced_offset = 2078720 + ((((int)(epoch_1 % 2) * 3 + 1) * 4 + shard_token_1) * 4224 + (4096 + shard_first_group_1 - 32 * item_85)) * 8;
                                reinterpret_cast<volatile unsigned long long*>(peer_base0 + (selection_base1 - peer_base1) + (unsigned long long)(131072 + coalesced_offset))[0] = coalesced_record;
                                reinterpret_cast<volatile unsigned long long*>(selection_base2 + (unsigned long long)(131072 + coalesced_offset))[0] = coalesced_record;
                            }
                        }
                        int pred_band_before = 0;
                        int pred_band_found = 0;
                        int pred_band_item = 0;
                        int pred_band_value = 0;
                        #pragma unroll
                        for (int item_86 = 0; item_86 < 4; item_86++) {
                            unsigned int _warp_redux_u32_1;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_1) : "r"(shard_sums_2[4 + item_86]));
                            int pred_band_total = (int)_warp_redux_u32_1;
                            int pred_band_reaches = (int)(pred_band_found == 0 && pred_band_before + pred_band_total >= 683);
                            if (pred_band_reaches != 0) {
                                pred_band_found = 1;
                                pred_band_item = item_86;
                                pred_band_value = (int)shard_sums_2[4 + item_86];
                            }
                            if (pred_band_found == 0 && pred_band_reaches == 0) {
                                pred_band_before = pred_band_before + pred_band_total;
                            }
                        }
                        int pred_band_inclusive = pred_band_value;
                        int _shfl_up_5 = __shfl_up_sync(0xFFFFFFFF, pred_band_inclusive, 1, 32);
                        int pred_band_carried = _shfl_up_5;
                        if (lane >= 1) {
                            pred_band_inclusive = pred_band_inclusive + pred_band_carried;
                        }
                        int _shfl_up_6 = __shfl_up_sync(0xFFFFFFFF, pred_band_inclusive, 2, 32);
                        int pred_band_carried_0 = _shfl_up_6;
                        if (lane >= 2) {
                            pred_band_inclusive = pred_band_inclusive + pred_band_carried_0;
                        }
                        int _shfl_up_7 = __shfl_up_sync(0xFFFFFFFF, pred_band_inclusive, 4, 32);
                        int pred_band_carried_1 = _shfl_up_7;
                        if (lane >= 4) {
                            pred_band_inclusive = pred_band_inclusive + pred_band_carried_1;
                        }
                        int _shfl_up_8 = __shfl_up_sync(0xFFFFFFFF, pred_band_inclusive, 8, 32);
                        int pred_band_carried_2 = _shfl_up_8;
                        if (lane >= 8) {
                            pred_band_inclusive = pred_band_inclusive + pred_band_carried_2;
                        }
                        int _shfl_up_9 = __shfl_up_sync(0xFFFFFFFF, pred_band_inclusive, 16, 32);
                        int pred_band_carried_3 = _shfl_up_9;
                        if (lane >= 16) {
                            pred_band_inclusive = pred_band_inclusive + pred_band_carried_3;
                        }
                        int pred_lane_group = shard_first_group_1 - 32 * pred_band_item;
                        unsigned int _vote_8 = __ballot_sync(0xFFFFFFFF, pred_band_found != 0 && pred_band_before + pred_band_inclusive - pred_band_value < 683 && pred_band_before + pred_band_inclusive >= 683);
                        int pred_group = -1;
                        if (_vote_8 != 0) {
                            int _ffs_1 = __ffs(_vote_8);
                            int _shfl_1 = __shfl_sync(0xFFFFFFFF, pred_lane_group, _ffs_1 - 1);
                            pred_group = _shfl_1;
                        }
                        int pred_word = -1;
                        unsigned int pred_bins[3];
                        pred_bins[0] = 0;
                        pred_bins[1] = 0;
                        pred_bins[2] = 0;
                        unsigned int pred_uppers[3];
                        pred_uppers[0] = 0;
                        pred_uppers[1] = 0;
                        pred_uppers[2] = 0;
                        if (pred_group >= 0) {
                            pred_word = pred_group * 32 + 32 - 1 - lane;
                            unsigned int pred_pair[2];
                            {
                                const uint2* _ivptr_6 = reinterpret_cast<const uint2*>(SelectState + 264566 + (((int)(epoch_1 % 2) * 4 + shard_token_1) * 4096 + pred_word) * 2);
                                uint2 _ivld_6;
                                asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                    : "=r"(_ivld_6.x), "=r"(_ivld_6.y) : "l"((const void*)(_ivptr_6)) : "memory");
                                pred_pair[0 + 0] = _ivld_6.x;
                                pred_pair[0 + 1] = _ivld_6.y;
                            }
                            pred_bins[1] = pred_pair[0];
                            pred_uppers[1] = pred_pair[1];
                        }
                        for (int _poll_26 = 0; _poll_26 < 1; _poll_26 += 0) {
                            int pair_ready = 1;
                            #pragma unroll
                            for (int item_87 = 0; item_87 < 4; item_87++) {
                                unsigned long long pair_word = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((int)(epoch_1 % 2) * 3 * 4 + shard_token_1) * 4224 + (4096 + shard_first_group_1 + item_87 * ((1) ? -32 : 1))) * 8)))[0];
                                shard_sums_2[item_87] = (unsigned int)pair_word;
                                pair_ready = pair_ready & (int)((unsigned int)(pair_word >> 32) == shard_generation_1);
                            }
                            if (pred_word >= 0) {
                                unsigned long long pair_bin = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((int)(epoch_1 % 2) * 3 * 4 + shard_token_1) * 4224 + pred_word) * 8)))[0];
                                pred_bins[0] = (unsigned int)pair_bin & 1048575;
                                pred_uppers[0] = (unsigned int)(pair_bin >> 20) & 1048575;
                                pair_ready = pair_ready & (int)((unsigned int)(pair_bin >> 40) == (shard_generation_1 & 16777215));
                            }
                            #pragma unroll
                            for (int item_88 = 0; item_88 < 4; item_88++) {
                                unsigned long long pair_word_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((((int)(epoch_1 % 2) * 3 + 2) * 4 + shard_token_1) * 4224 + (4096 + shard_first_group_1 + item_88 * ((1) ? -32 : 1))) * 8)))[0];
                                shard_sums_2[8 + item_88] = (unsigned int)pair_word_1;
                                pair_ready = pair_ready & (int)((unsigned int)(pair_word_1 >> 32) == shard_generation_1);
                            }
                            if (pred_word >= 0) {
                                unsigned long long pair_bin_1 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((((int)(epoch_1 % 2) * 3 + 2) * 4 + shard_token_1) * 4224 + pred_word) * 8)))[0];
                                pred_bins[2] = (unsigned int)pair_bin_1 & 1048575;
                                pred_uppers[2] = (unsigned int)(pair_bin_1 >> 20) & 1048575;
                                pair_ready = pair_ready & (int)((unsigned int)(pair_bin_1 >> 40) == (shard_generation_1 & 16777215));
                            }
                            int _vote_9 = __all_sync(0xFFFFFFFF, pair_ready != 0);
                            if (_vote_9 != 0) {
                                break;
                            }
                        }
                        unsigned int total_sums_1[4];
                        #pragma unroll
                        for (int item_89 = 0; item_89 < 4; item_89++) {
                            total_sums_1[item_89] = shard_sums_2[item_89];
                            total_sums_1[item_89] = total_sums_1[item_89] + shard_sums_2[4 + item_89];
                            total_sums_1[item_89] = total_sums_1[item_89] + shard_sums_2[8 + item_89];
                        }
                        int band_before = 0;
                        int band_found = 0;
                        int band_item = 0;
                        int band_value = 0;
                        #pragma unroll
                        for (int item_90 = 0; item_90 < 4; item_90++) {
                            unsigned int _warp_redux_u32_2;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_2) : "r"(total_sums_1[item_90]));
                            int band_total = (int)_warp_redux_u32_2;
                            int band_reaches = (int)(band_found == 0 && band_before + band_total >= 2048);
                            if (band_reaches != 0) {
                                band_found = 1;
                                band_item = item_90;
                                band_value = (int)total_sums_1[item_90];
                            }
                            if (band_found == 0 && band_reaches == 0) {
                                band_before = band_before + band_total;
                            }
                        }
                        int band_inclusive = band_value;
                        int _shfl_up_10 = __shfl_up_sync(0xFFFFFFFF, band_inclusive, 1, 32);
                        int band_carried = _shfl_up_10;
                        if (lane >= 1) {
                            band_inclusive = band_inclusive + band_carried;
                        }
                        int _shfl_up_11 = __shfl_up_sync(0xFFFFFFFF, band_inclusive, 2, 32);
                        int band_carried_4 = _shfl_up_11;
                        if (lane >= 2) {
                            band_inclusive = band_inclusive + band_carried_4;
                        }
                        int _shfl_up_12 = __shfl_up_sync(0xFFFFFFFF, band_inclusive, 4, 32);
                        int band_carried_5 = _shfl_up_12;
                        if (lane >= 4) {
                            band_inclusive = band_inclusive + band_carried_5;
                        }
                        int _shfl_up_13 = __shfl_up_sync(0xFFFFFFFF, band_inclusive, 8, 32);
                        int band_carried_6 = _shfl_up_13;
                        if (lane >= 8) {
                            band_inclusive = band_inclusive + band_carried_6;
                        }
                        int _shfl_up_14 = __shfl_up_sync(0xFFFFFFFF, band_inclusive, 16, 32);
                        int band_carried_7 = _shfl_up_14;
                        if (lane >= 16) {
                            band_inclusive = band_inclusive + band_carried_7;
                        }
                        int shard_group_1 = shard_first_group_1 - 32 * band_item;
                        int shard_group_above_1 = band_before + band_inclusive - band_value;
                        int shard_group_count_1 = band_value;
                        unsigned int _vote_10 = __ballot_sync(0xFFFFFFFF, band_found != 0 && shard_group_above_1 < 2048 && band_before + band_inclusive >= 2048);
                        int shard_window_first_1 = coarse_scan[shard_token_1];
                        int shard_window_shift_1 = coarse_scan[4 + shard_token_1];
                        if (_vote_10 != 0) {
                            int _ffs_2 = __ffs(_vote_10);
                            int shard_source_lane_1 = _ffs_2 - 1;
                            int _shfl_2 = __shfl_sync(0xFFFFFFFF, shard_group_1, shard_source_lane_1);
                            shard_group_1 = _shfl_2;
                            int _shfl_3 = __shfl_sync(0xFFFFFFFF, shard_group_above_1, shard_source_lane_1);
                            shard_group_above_1 = _shfl_3;
                            int _shfl_4 = __shfl_sync(0xFFFFFFFF, shard_group_count_1, shard_source_lane_1);
                            shard_group_count_1 = _shfl_4;
                            int shard_fine_1 = (int)(shard_window_shift_1 == 20) | (int)(shard_group_1 >= 56 && shard_group_1 < 80);
                            unsigned int rank_above_1[3];
                            unsigned int rank_count_1[3];
                            unsigned int part_above_1 = 0;
                            unsigned int part_at_2 = 0;
                            #pragma unroll
                            for (int item_91 = 0; item_91 < 4; item_91++) {
                                int item_group_3 = shard_first_group_1 + item_91 * ((1) ? -32 : 1);
                                part_above_1 = part_above_1 + shard_sums_2[item_91] * (unsigned int)(item_group_3 > shard_group_1);
                                part_at_2 = part_at_2 + shard_sums_2[item_91] * (unsigned int)(item_group_3 == shard_group_1);
                            }
                            unsigned int _warp_redux_u32_3;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_3) : "r"(part_above_1));
                            rank_above_1[0] = _warp_redux_u32_3;
                            unsigned int _warp_redux_u32_4;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_4) : "r"(part_at_2));
                            rank_count_1[0] = _warp_redux_u32_4;
                            unsigned int part_above_0_1 = 0;
                            unsigned int part_at_1_1 = 0;
                            #pragma unroll
                            for (int item_92 = 0; item_92 < 4; item_92++) {
                                int item_group_4 = shard_first_group_1 + item_92 * ((1) ? -32 : 1);
                                part_above_0_1 = part_above_0_1 + shard_sums_2[4 + item_92] * (unsigned int)(item_group_4 > shard_group_1);
                                part_at_1_1 = part_at_1_1 + shard_sums_2[4 + item_92] * (unsigned int)(item_group_4 == shard_group_1);
                            }
                            unsigned int _warp_redux_u32_5;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_5) : "r"(part_above_0_1));
                            rank_above_1[1] = _warp_redux_u32_5;
                            unsigned int _warp_redux_u32_6;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_6) : "r"(part_at_1_1));
                            rank_count_1[1] = _warp_redux_u32_6;
                            unsigned int part_above_2_1 = 0;
                            unsigned int part_at_3_1 = 0;
                            #pragma unroll
                            for (int item_93 = 0; item_93 < 4; item_93++) {
                                int item_group_5 = shard_first_group_1 + item_93 * ((1) ? -32 : 1);
                                part_above_2_1 = part_above_2_1 + shard_sums_2[8 + item_93] * (unsigned int)(item_group_5 > shard_group_1);
                                part_at_3_1 = part_at_3_1 + shard_sums_2[8 + item_93] * (unsigned int)(item_group_5 == shard_group_1);
                            }
                            unsigned int _warp_redux_u32_7;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_7) : "r"(part_above_2_1));
                            rank_above_1[2] = _warp_redux_u32_7;
                            unsigned int _warp_redux_u32_8;
                            asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_8) : "r"(part_at_3_1));
                            rank_count_1[2] = _warp_redux_u32_8;
                            int bucket_prefix_1 = shard_window_first_1 / 32 + shard_group_1;
                            int bucket_above_1 = shard_group_above_1;
                            int bucket_end_1 = (int)(shard_group_1 == 127);
                            int bucket_shift_1 = 20;
                            int bucket_size_2 = shard_group_count_1;
                            if (shard_fine_1 != 0) {
                                int shard_bin_1 = shard_group_1 * 32 + 32 - 1 - lane;
                                unsigned int bin_values_1[3];
                                bin_values_1[0] = pred_bins[0];
                                bin_values_1[1] = pred_bins[1];
                                bin_values_1[2] = pred_bins[2];
                                unsigned int bin_uppers[3];
                                bin_uppers[0] = pred_uppers[0];
                                bin_uppers[1] = pred_uppers[1];
                                bin_uppers[2] = pred_uppers[2];
                                if (shard_group_1 != pred_group) {
                                    unsigned int bin_pair[2];
                                    {
                                        const uint2* _ivptr_7 = reinterpret_cast<const uint2*>(SelectState + 264566 + (((int)(epoch_1 % 2) * 4 + shard_token_1) * 4096 + shard_bin_1) * 2);
                                        uint2 _ivld_7;
                                        asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                            : "=r"(_ivld_7.x), "=r"(_ivld_7.y) : "l"((const void*)(_ivptr_7)) : "memory");
                                        bin_pair[0 + 0] = _ivld_7.x;
                                        bin_pair[0 + 1] = _ivld_7.y;
                                    }
                                    bin_values_1[1] = bin_pair[0];
                                    bin_uppers[1] = bin_pair[1];
                                    for (int _poll_27 = 0; _poll_27 < 1; _poll_27 += 0) {
                                        int bin_ready = 1;
                                        unsigned long long bin_word_value = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + (((int)(epoch_1 % 2) * 3 * 4 + shard_token_1) * 4224 + shard_bin_1) * 8)))[0];
                                        bin_values_1[0] = (unsigned int)bin_word_value & 1048575;
                                        bin_uppers[0] = (unsigned int)(bin_word_value >> 20) & 1048575;
                                        bin_ready = bin_ready & (int)((unsigned int)(bin_word_value >> 40) == (shard_generation_1 & 16777215));
                                        unsigned long long bin_word_value_0 = reinterpret_cast<volatile unsigned long long*>(selection_base1 + (unsigned long long)(131072 + (2078720 + ((((int)(epoch_1 % 2) * 3 + 2) * 4 + shard_token_1) * 4224 + shard_bin_1) * 8)))[0];
                                        bin_values_1[2] = (unsigned int)bin_word_value_0 & 1048575;
                                        bin_uppers[2] = (unsigned int)(bin_word_value_0 >> 20) & 1048575;
                                        bin_ready = bin_ready & (int)((unsigned int)(bin_word_value_0 >> 40) == (shard_generation_1 & 16777215));
                                        int _vote_11 = __all_sync(0xFFFFFFFF, bin_ready != 0);
                                        if (_vote_11 != 0) {
                                            break;
                                        }
                                    }
                                }
                                int shard_bin_count_1 = 0;
                                shard_bin_count_1 = shard_bin_count_1 + (int)bin_values_1[0];
                                shard_bin_count_1 = shard_bin_count_1 + (int)bin_values_1[1];
                                shard_bin_count_1 = shard_bin_count_1 + (int)bin_values_1[2];
                                int shard_bin_inclusive_1 = shard_bin_count_1;
                                int _shfl_up_15 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive_1, 1, 32);
                                int shard_bin_carried_4 = _shfl_up_15;
                                if (lane >= 1) {
                                    shard_bin_inclusive_1 = shard_bin_inclusive_1 + shard_bin_carried_4;
                                }
                                int _shfl_up_16 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive_1, 2, 32);
                                int shard_bin_carried_0_1 = _shfl_up_16;
                                if (lane >= 2) {
                                    shard_bin_inclusive_1 = shard_bin_inclusive_1 + shard_bin_carried_0_1;
                                }
                                int _shfl_up_17 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive_1, 4, 32);
                                int shard_bin_carried_1_1 = _shfl_up_17;
                                if (lane >= 4) {
                                    shard_bin_inclusive_1 = shard_bin_inclusive_1 + shard_bin_carried_1_1;
                                }
                                int _shfl_up_18 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive_1, 8, 32);
                                int shard_bin_carried_2_1 = _shfl_up_18;
                                if (lane >= 8) {
                                    shard_bin_inclusive_1 = shard_bin_inclusive_1 + shard_bin_carried_2_1;
                                }
                                int _shfl_up_19 = __shfl_up_sync(0xFFFFFFFF, shard_bin_inclusive_1, 16, 32);
                                int shard_bin_carried_3_1 = _shfl_up_19;
                                if (lane >= 16) {
                                    shard_bin_inclusive_1 = shard_bin_inclusive_1 + shard_bin_carried_3_1;
                                }
                                int shard_bin_before_1 = shard_group_above_1 + shard_bin_inclusive_1 - shard_bin_count_1;
                                unsigned int _vote_12 = __ballot_sync(0xFFFFFFFF, shard_bin_before_1 < 2048 && shard_bin_before_1 + shard_bin_count_1 >= 2048);
                                int _ffs_3 = __ffs(_vote_12);
                                int bin_lane_1 = _ffs_3 - 1;
                                int _shfl_5 = __shfl_sync(0xFFFFFFFF, shard_bin_1, bin_lane_1);
                                bucket_prefix_1 = shard_window_first_1 + _shfl_5;
                                int _shfl_6 = __shfl_sync(0xFFFFFFFF, shard_bin_before_1, bin_lane_1);
                                bucket_above_1 = _shfl_6;
                                int _shfl_7 = __shfl_sync(0xFFFFFFFF, shard_bin_1, bin_lane_1);
                                bucket_end_1 = (int)(shard_window_shift_1 != 20 && _shfl_7 == 4095);
                                bucket_shift_1 = shard_window_shift_1;
                                int _shfl_8 = __shfl_sync(0xFFFFFFFF, shard_bin_count_1, bin_lane_1);
                                bucket_size_2 = _shfl_8;
                                unsigned int _warp_redux_u32_9;
                                asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_9) : "r"(bin_values_1[0] * (unsigned int)(bin_lane_1 > lane)));
                                rank_above_1[0] = rank_above_1[0] + _warp_redux_u32_9;
                                unsigned int _shfl_9 = __shfl_sync(0xFFFFFFFF, bin_values_1[0], bin_lane_1);
                                rank_count_1[0] = _shfl_9;
                                unsigned int _warp_redux_u32_10;
                                asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_10) : "r"(bin_values_1[1] * (unsigned int)(bin_lane_1 > lane)));
                                rank_above_1[1] = rank_above_1[1] + _warp_redux_u32_10;
                                unsigned int _shfl_10 = __shfl_sync(0xFFFFFFFF, bin_values_1[1], bin_lane_1);
                                rank_count_1[1] = _shfl_10;
                                unsigned int _warp_redux_u32_11;
                                asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(_warp_redux_u32_11) : "r"(bin_values_1[2] * (unsigned int)(bin_lane_1 > lane)));
                                rank_above_1[2] = rank_above_1[2] + _warp_redux_u32_11;
                                unsigned int _shfl_11 = __shfl_sync(0xFFFFFFFF, bin_values_1[2], bin_lane_1);
                                rank_count_1[2] = _shfl_11;
                                int fine_upper_total = 0;
                                unsigned int fine_rank_upper[3];
                                unsigned int _shfl_12 = __shfl_sync(0xFFFFFFFF, bin_uppers[0], bin_lane_1);
                                fine_rank_upper[0] = _shfl_12;
                                fine_upper_total = fine_upper_total + (int)fine_rank_upper[0];
                                unsigned int _shfl_13 = __shfl_sync(0xFFFFFFFF, bin_uppers[1], bin_lane_1);
                                fine_rank_upper[1] = _shfl_13;
                                fine_upper_total = fine_upper_total + (int)fine_rank_upper[1];
                                unsigned int _shfl_14 = __shfl_sync(0xFFFFFFFF, bin_uppers[2], bin_lane_1);
                                fine_rank_upper[2] = _shfl_14;
                                fine_upper_total = fine_upper_total + (int)fine_rank_upper[2];
                                int fine_take_upper = (int)(bucket_above_1 + fine_upper_total >= 2048);
                                bucket_shift_1 = shard_window_shift_1 - 1;
                                bucket_prefix_1 = 2 * bucket_prefix_1 + fine_take_upper;
                                bucket_end_1 = bucket_end_1 & fine_take_upper;
                                if (fine_take_upper != 0) {
                                    bucket_size_2 = fine_upper_total;
                                    rank_count_1[0] = fine_rank_upper[0];
                                    rank_count_1[1] = fine_rank_upper[1];
                                    rank_count_1[2] = fine_rank_upper[2];
                                }
                                if (fine_take_upper == 0) {
                                    bucket_above_1 = bucket_above_1 + fine_upper_total;
                                    bucket_size_2 = bucket_size_2 - fine_upper_total;
                                    rank_above_1[0] = rank_above_1[0] + fine_rank_upper[0];
                                    rank_count_1[0] = rank_count_1[0] - fine_rank_upper[0];
                                    rank_above_1[1] = rank_above_1[1] + fine_rank_upper[1];
                                    rank_count_1[1] = rank_count_1[1] - fine_rank_upper[1];
                                    rank_above_1[2] = rank_above_1[2] + fine_rank_upper[2];
                                    rank_count_1[2] = rank_count_1[2] - fine_rank_upper[2];
                                }
                            }
                            unsigned int first_slot_1 = 0;
                            unsigned int lower_above_2 = 0;
                            first_slot_1 = first_slot_1 + rank_count_1[0];
                            lower_above_2 = lower_above_2 + rank_above_1[0];
                            if (lane == 0) {
                                loader_bounds[shard_token_1 * 8] = bucket_prefix_1;
                                loader_bounds[shard_token_1 * 8 + 1] = bucket_above_1;
                                loader_bounds[shard_token_1 * 8 + 2] = bucket_end_1;
                                loader_bounds[shard_token_1 * 8 + 3] = bucket_shift_1;
                                loader_bounds[shard_token_1 * 8 + 4] = bucket_size_2;
                                loader_bounds[shard_token_1 * 8 + 5] = (int)first_slot_1;
                                loader_bounds[shard_token_1 * 8 + 6] = (int)rank_count_1[1];
                                loader_bounds[shard_token_1 * 8 + 7] = (int)lower_above_2;
                            }
                        }
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
                int lane_6_1 = tid - 256;
                for (int item_index = lane_6_1; item_index < 236; item_index += 128) {
                    int token_17 = item_index / 59;
                    int item_94 = item_index % 59;
                    int live_4 = (position_1 + token_17 + 1) * (int)(OnlyRow[0] == token_17);
                    int rounds_9 = 0;
                    if (bid * 128 < (live_4 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_4 / 128 % 3 == 1) * (live_4 % 128)) {
                        rounds_9 = ((live_4 / 128 - 1 + 3 - 1) / 3 * 128 + (int)(live_4 / 128 % 3 == 1) * (live_4 % 128) - 1 - bid * 128) / 18432 + 1;
                    }
                    if (live_4 > 2048 && rounds_9 > 0 && item_94 < 3) {
                        int index_0 = 65632 + ((token_17 * 144 + bid) * 59 + item_94) * 2;
                        unsigned long long cta_word = 0;
                        for (int poll_5 = 0; poll_5 < 1; poll_5 += 0) {
                            cta_word = reinterpret_cast<volatile unsigned long long*>(SelectState + index_0)[0];
                            if ((unsigned int)(cta_word >> 32) == epoch_1 + 1) {
                                break;
                            }
                        }
                        emission[item_index] = (unsigned int)cta_word;
                    }
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
            }
            if (bid >= 144 && bid < 148) {
                if ((position_1 + (bid - 144) + 1) * (int)(OnlyRow[0] == bid - 144) > 2048) {
                    int lane_0_2 = tid - 256;
                    #pragma unroll 1
                    for (int _poll_28 = 0; _poll_28 < 1; _poll_28 += 0) {
                        int satisfied_6 = 1;
                        #pragma unroll
                        for (int part_17 = 0; part_17 < 2; part_17++) {
                            if (lane_0_2 + part_17 * 128 < 144) {
                                uint32_t _relaxed_ld_7;
                                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_relaxed_ld_7) : "l"(Flags + (888 + lane_0_2 + part_17 * 128)) : "memory");
                                unsigned int observed_6 = _relaxed_ld_7;
                                satisfied_6 = satisfied_6 & (int)(observed_6 >= epoch_1 + 1);
                            }
                        }
                        int _vote_13 = __all_sync(0xFFFFFFFF, satisfied_6 != 0);
                        if (_vote_13 != 0) {
                            break;
                        }
                    }
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    asm volatile("barrier.sync 9, 128;" ::: "memory");
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                    {
                        int parity_4 = (int)(epoch_1 % 2);
                        int lane_1_1 = tid - 256;
                        if (lane_1_1 == 6) {
                            unsigned int word_30[1];
                            {
                                uint32_t _scalar_bits_8;
                                asm volatile("ld.global.cg.b32 %0, [%1];"
                                    : "=r"(_scalar_bits_8) : "l"((const void*)(SelectState + (32800 + (bid - 144) * 8208 + 160 + parity_4 * 8 + 4))) : "memory");
                                word_30[0] = (unsigned int)_scalar_bits_8;
                            }
                            shard_in[6] = word_30[0];
                        }
                        asm volatile("barrier.sync 9, 128;" ::: "memory");
                        int candidates = (int)refine_in[1];
                        int blocks_2 = (position_1 + (bid - 144) + 1 + 128 - 1) / 128;
                        int cache_first_1 = (blocks_2 + 3) / 4 * 4;
                        cache_first_1 = 144;
                        int candidate_words = 0;
                        if (warp == 8) {
                            if (elect_sync()) {
                                asm volatile("fence.proxy.async;");
                                mbarrier_arrive_expect_tx(x_full_addr, (cache_first_1 + candidate_words) * 4);
                                cp_async_bulk_gmem2smem(refine_words_addr, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SelectState) + ((unsigned long long)(32800 + (bid - 144) * 8208) * (unsigned long long)4)), cache_first_1 * 4, x_full_addr);
                                if (candidate_words > 0) {
                                    cp_async_bulk_gmem2smem(refine_words_addr + (unsigned int)(cache_first_1 * 4), reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(SelectState) + ((unsigned long long)(133600 + (bid - 144) * 16240 * 2) * (unsigned long long)4)), candidate_words * 4, x_full_addr);
                                }
                            }
                        }
                    }
                    asm volatile("barrier.sync 11, 384;" ::: "memory");
                }
            }
            if (bid < 128) {
                asm volatile("cp.async.wait_group 0;");
                int lane_0_3 = tid - 256;
                int parity_5 = (int)((epoch_1 + 1) % 2);
                unsigned long long base_16 = peer_base0;
                {
                    base_16 = peer_base1;
                }
                int item_95 = lane_0_3;
                int item_1_1 = lane_0_3 + 128;
                if (item_1_1 >= 224) {
                    item_1_1 = lane_0_3;
                }
                unsigned int incoming[6];
                asm volatile("barrier.sync 11, 384;" ::: "memory");
                {
                    #pragma unroll 1
                    for (int _poll_29 = 0; _poll_29 < 1; _poll_29 += 0) {
                        uint32_t _sysv_ld_2[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_2[0]), "=r"(_sysv_ld_2[1]), "=r"(_sysv_ld_2[2]), "=r"(_sysv_ld_2[3]) : "l"(reinterpret_cast<unsigned int*>(base_16) + (item_95 / 56 * 57344 + item_95 / 8 % 7 * 8192 + parity_5 * 4096 + bid * 32 + item_95 % 8 * 4)) : "memory");
                        uint32_t _sysv_ld_3[4];
                        asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(_sysv_ld_3[0]), "=r"(_sysv_ld_3[1]), "=r"(_sysv_ld_3[2]), "=r"(_sysv_ld_3[3]) : "l"(reinterpret_cast<unsigned int*>(base_16) + (item_1_1 / 56 * 57344 + item_1_1 / 8 % 7 * 8192 + parity_5 * 4096 + bid * 32 + item_1_1 % 8 * 4)) : "memory");
                        unsigned int stale = 0;
                        stale = stale | _sysv_ld_2[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_2[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_2[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_2[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_3[0] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_3[1] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_3[2] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        stale = stale | _sysv_ld_3[3] >> 24 ^ (128 | epoch_1 + 1 & 127);
                        if (stale == 0) {
                            incoming[0] = _sysv_ld_2[0] & 16777215 | _sysv_ld_2[1] << 24;
                            incoming[1] = _sysv_ld_2[1] >> 8 & 65535 | _sysv_ld_2[2] << 16;
                            incoming[2] = _sysv_ld_2[2] >> 16 & 255 | _sysv_ld_2[3] << 8;
                            incoming[3] = _sysv_ld_3[0] & 16777215 | _sysv_ld_3[1] << 24;
                            incoming[4] = _sysv_ld_3[1] >> 8 & 65535 | _sysv_ld_3[2] << 16;
                            incoming[5] = _sysv_ld_3[2] >> 16 & 255 | _sysv_ld_3[3] << 8;
                            break;
                        }
                    }
                }
                int item_2_1 = lane_0_3;
                if (item_2_1 < 224) {
                    int word_31 = item_2_1 / 8 * 24 + item_2_1 % 8 * 3;
                    #pragma unroll
                    for (int pair_15 = 0; pair_15 < 3; pair_15++) {
                        received_words[word_31 + pair_15] = incoming[pair_15];
                    }
                }
                int item_3_1 = lane_0_3 + 128;
                if (item_3_1 < 224) {
                    int word_32 = item_3_1 / 8 * 24 + item_3_1 % 8 * 3;
                    #pragma unroll
                    for (int pair_16 = 0; pair_16 < 3; pair_16++) {
                        received_words[word_32 + pair_16] = incoming[3 + pair_16];
                    }
                }
                asm volatile("barrier.sync 11, 384;" ::: "memory");
            }
        }
    }

    // Cleanup
}

} // extern "C"

