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
#define THREADS 256
#define USE_PDL 1

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(256) void
kernel_glm53_prologue(int* __restrict__ TokenIds, int* __restrict__ Position, __nv_bfloat16* __restrict__ Embedding, float* __restrict__ RopeTable, __nv_bfloat16* __restrict__ Hidden, float* __restrict__ Freq, int rope_capacity)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (dependency order) ===
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    int query = bid;
    int token = TokenIds[query];
    int position = Position[0];
    if (token < 0 || token >= 154880 || position < 0 || position + 1 > rope_capacity) {
        asm volatile("trap;" ::: "memory");
    }
    float _vec_load_0[8];
    {
        const uint4* _vptr_0 = reinterpret_cast<const uint4*>(Embedding + ((unsigned long long)token * 6144 + (unsigned long long)tid * 8) + 0);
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
        const uint4* _vptr_1 = reinterpret_cast<const uint4*>(Embedding + ((unsigned long long)token * 6144 + (unsigned long long)(256 + tid) * 8) + 0);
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
        const uint4* _vptr_2 = reinterpret_cast<const uint4*>(Embedding + ((unsigned long long)token * 6144 + (unsigned long long)(512 + tid) * 8) + 0);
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
    {
        __nv_bfloat162 _pk[4];
        _pk[0] = __floats2bfloat162_rn(_vec_load_0[0 + 0], _vec_load_0[0 + 1]);
        _pk[1] = __floats2bfloat162_rn(_vec_load_0[0 + 2], _vec_load_0[0 + 3]);
        _pk[2] = __floats2bfloat162_rn(_vec_load_0[0 + 4], _vec_load_0[0 + 5]);
        _pk[3] = __floats2bfloat162_rn(_vec_load_0[0 + 6], _vec_load_0[0 + 7]);
        *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(Hidden + ((unsigned long long)query * 6144 + (unsigned long long)tid * 8)))[0]) = *reinterpret_cast<uint4*>(&_pk[0]);
    }
    {
        __nv_bfloat162 _pk[4];
        _pk[0] = __floats2bfloat162_rn(_vec_load_1[0 + 0], _vec_load_1[0 + 1]);
        _pk[1] = __floats2bfloat162_rn(_vec_load_1[0 + 2], _vec_load_1[0 + 3]);
        _pk[2] = __floats2bfloat162_rn(_vec_load_1[0 + 4], _vec_load_1[0 + 5]);
        _pk[3] = __floats2bfloat162_rn(_vec_load_1[0 + 6], _vec_load_1[0 + 7]);
        *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(Hidden + ((unsigned long long)query * 6144 + (unsigned long long)(256 + tid) * 8)))[0]) = *reinterpret_cast<uint4*>(&_pk[0]);
    }
    {
        __nv_bfloat162 _pk[4];
        _pk[0] = __floats2bfloat162_rn(_vec_load_2[0 + 0], _vec_load_2[0 + 1]);
        _pk[1] = __floats2bfloat162_rn(_vec_load_2[0 + 2], _vec_load_2[0 + 3]);
        _pk[2] = __floats2bfloat162_rn(_vec_load_2[0 + 4], _vec_load_2[0 + 5]);
        _pk[3] = __floats2bfloat162_rn(_vec_load_2[0 + 6], _vec_load_2[0 + 7]);
        *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(Hidden + ((unsigned long long)query * 6144 + (unsigned long long)(512 + tid) * 8)))[0]) = *reinterpret_cast<uint4*>(&_pk[0]);
    }
    if (tid < 16) {
        float _vec_load_3[4];
        {
            float4 _v4 = *reinterpret_cast<const float4*>(RopeTable + ((unsigned long long)(position + query) * 64 + (unsigned long long)tid * 4) + 0);
            _vec_load_3[0 + 0] = _v4.x;
            _vec_load_3[0 + 1] = _v4.y;
            _vec_load_3[0 + 2] = _v4.z;
            _vec_load_3[0 + 3] = _v4.w;
        }
        {
            float4 _v4 = make_float4(_vec_load_3[0 + 0], _vec_load_3[0 + 1], _vec_load_3[0 + 2], _vec_load_3[0 + 3]);
            *reinterpret_cast<float4*>(Freq + ((unsigned long long)query * 64 + (unsigned long long)tid * 4) + 0) = _v4;
        }
    }
}

} // extern "C"

