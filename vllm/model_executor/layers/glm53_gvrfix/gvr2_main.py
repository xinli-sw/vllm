# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Self-sampling GVR top-K decode kernels (CuTe DSL, Blackwell sm_100a; the same
source compiles for sm_103a and Rubin sm_107a — it uses only family-portable
ops, no tcgen05 / block-scaled MMA — and the compile target follows the current
device).

Sample-calibrated threshold ladders for exact single-pass top-K: the kernel
derives its selection threshold from an in-kernel sample of the row itself
(one sample histogram yields a bracketed ladder of candidate thresholds,
resolved and harvested in a single streaming pass); exactness is guaranteed
by count-crossing invariants, never by the estimate; the temporal hint
(pre_idx) survives only as a degenerate-case anchor.

Four kernel families -- sampling-ladder slab/streaming (main),
register-resident (reg), cluster streaming (clus), clustered
register-resident (regclus) -- merged into a single device module;
collision symbols carry a ``__<family>`` suffix.

Provenance: ported near-verbatim from TensorRT-LLM
``tensorrt_llm/_torch/cute_dsl_kernels/blackwell/top_k/gvr_topk_decode_self_sampling.py``
(PR NVIDIA/TensorRT-LLM#17821, commit ed94d4cfbf), plus two register-family
fixes ported verbatim: PR NVIDIA/TensorRT-LLM#18501 (``GvrTopkRegKernel.kern``:
count-crossing enforcement when the histogram total never reaches k,
radix-descent escape, -inf fill-lane bound) and PR NVIDIA/TensorRT-LLM#18625
(an infinite bracket width from a sampled +inf fails the collapse guard;
``GvrTopkRegKernel.kern`` then takes the key-space escape and
``GvrRegClusKernel.kern`` the whole-row ``degen`` fallback, instead of the
collapsed histogram dropping the +inf).  FlashInfer-local changes: module
rename, this note, the ``_persist`` hook that routes the four
``get_compiled*`` builders through FlashInfer's on-disk CuTe-DSL kernel
cache, ``_base_compile_opts`` (explicit ``--gpu-arch`` for the current
device), and the main-family varlen prologue clamping each row's length to
the envelope in launch slot ``n`` instead of the row stride.  Keep future
diffs against upstream mechanical.

GLM-5.3 gvrfix vendoring (vLLM private tree): this file is FlashInfer 0.7.4's
``flashinfer/topk_varlen/kernels/gvr2_topk_decode.py`` cut after the main
family (the shared device units + ``GvrMainKernel`` + ``get_compiled``; the
reg / clus / regclus families are not used here and were dropped). Changes,
each marked ``gvrfix`` inline:
  * ``GvrMainKernel(ladder=True)``: a cooperative retry ladder for the SPLIT
    form (R CTAs per row). Upstream's SPLIT form makes exactly one attempt
    (NATT = 1, and no TSH floor at k > 1024): when the sample rung overshoots
    (count(>= T) < k) the row's last-arriving CTA narrows the WHOLE ROW
    alone (up to 8 key-space passes; 66-120 us at 131K keys, 622 us on a
    real 600K row), and every DP rank waits for it. With the ladder the
    last-arriving CTA posts a per-row verdict instead (DONE or RETRY at a
    lower rung: the sample's rank-2*TGT floor, its rank-8*TGT floor, the
    identity-hint floor GMIN) and all R CTAs re-stream their own slices at
    that rung. Exactness is unchanged (the same count-crossing selection
    over the same staged candidates; the whole-row fallback still closes
    every row the ladder cannot).
  * ``gcap``: per-row slab capacity as a compile-time parameter (the ladder
    workspace uses 65536 entries per row for <= 32 rows, so the lower rungs
    do not overflow the slab).
  * ``_persist``: FlashInfer's on-disk CuTe-DSL cache under its own module
    directory (``glm53_gvrfix_topk``).
"""

import contextlib
import sys

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
from cutlass._mlir.dialects import arith as mlir_arith
from cutlass._mlir.dialects import llvm, nvvm
from cutlass._mlir.dialects import llvm as mlir_llvm
from cutlass._mlir.dialects import math as mlir_math
from cutlass.cute import runtime as _crt
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.smem_allocator import SmemAllocator

# `C.` references throughout resolve against this module itself.
C = sys.modules[__name__]


def _compile_arch_token() -> str:
    """Current compile target, mirroring the persistent cache's arch axis
    (CUTE_DSL_ARCH env override, else the current device's capability).

    Included in the in-process ``_COMPILE_CACHE*`` keys so a heterogeneous
    multi-GPU process (e.g. SM100 + SM103) never serves a callable compiled
    for another architecture — the on-disk cache is arch-namespaced, but
    these dicts sit above it."""
    import os

    env = os.environ.get("CUTE_DSL_ARCH")
    if env:
        return env
    try:
        import torch  # lazy: module stays torch-free at import

        major, minor = torch.cuda.get_device_capability()
        return f"sm{major}{minor}"
    except Exception:  # noqa: BLE001 — no GPU context: single-arch fallback
        return "unknown"


def _base_compile_opts() -> str:
    """Base ``cute.compile`` options for every gvr2 family: the TVM-FFI ABI
    (the persistent cache reloads artifacts through it) plus an explicit
    ``--gpu-arch`` for the CURRENT device. Without the latter the DSL resolves
    its target once per process from device 0 (``detect_gpu_arch``), so in a
    heterogeneous process a kernel compiled while device 1 is current is built
    for device 0's architecture and fails to load
    (cudaErrorNoKernelImageForDevice). ``CUTE_DSL_ARCH`` still wins when set."""
    import os

    opts = "--enable-tvm-ffi"
    if os.environ.get("CUTE_DSL_ARCH"):
        return opts
    try:
        import torch  # lazy: module stays torch-free at import

        major, minor = torch.cuda.get_device_capability()
    except Exception:  # noqa: BLE001 — no GPU context: let the DSL detect
        return opts
    return f"{opts} --gpu-arch sm_{major}{minor}{'a' if major >= 9 else ''}"


def _persist(kernel_name: str, compile_fn):
    """Route a ``cute.compile`` closure through FlashInfer's persistent
    CuTe-DSL kernel cache (one ``gvr2_topk`` module directory shared by all
    four families; artifacts reload via TVM-FFI, so the closures MUST compile
    with ``--enable-tvm-ffi`` — they all do). Falls back to a plain in-process
    compile when the FlashInfer JIT layer is unavailable (standalone use)."""
    # gvrfix: absolute import (this copy lives in vLLM's tree) and a module
    # directory of its own, so the stock gvr2 artifacts are never shadowed
    try:
        from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel
    except ImportError:
        return compile_fn()
    return build_and_load_cute_dsl_kernel(
        "glm53_gvrfix_topk", kernel_name, compile_fn, extra_key_files=(__file__,)
    )


# ===========================================================================
# ==== shared device units =====================================
# ===========================================================================
"""Device-helper library shared by the main / reg / clus / regclus families.

Conventions
-----------
* Crossing-scan helpers write their scalar outputs into an Int32 smem tensor
  `s_res` using the slot map RES_B=0, RES_M=1, RES_ABOVE=2, RES_TOT=3,
  RES_B2=4, RES_B3=5. Slots are written ONLY on a pin.
* Histograms are Int32 smem tensors: adds/scans are bit-identical mod 2^32,
  and totals stay below 2^31 by dispatch domain.
* Warp-0-only helpers (find_cross / scan_cross0 / merge_scan0) contain NO
  barrier; scan_cross and scan_cross_w contain EXACTLY ONE internal barrier;
  gather_hint contains EXACTLY TWO. Do not add or drop any.
* All warp collectives use the full mask FULLM = 0xffffffff.
"""


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
FULLM = 0xFFFFFFFF
NB = 1024  # register-family base bin count
SNB = 256  # streaming-path bin count — MUST stay 256
MAXC = 160  # multi-CTA SPLIT row cap
GCAP = 16384  # per-row slab capacity in int2
QUADC = 96  # O(mc^2) rank gate, streaming/reg
QUADC_CLUS = 288  # clus + gvr_main gate
IDXB = 22  # packed candidate index bits
IDXM = (1 << IDXB) - 1
GVR_WS_OFF_OFF = MAXC * 8  # workspace g_off byte offset
GVR_WS_BUF_OFF = 2048  # workspace g_buf byte offset

# degenerate-hint sentinels (exact-equality flag values)
SENT_LO = -3.0e38
SENT_HI = 3.0e38

# s_res slot map (see module docstring)
RES_B = 0
RES_M = 1
RES_ABOVE = 2
RES_TOT = 3
RES_B2 = 4
RES_B3 = 5
RES_B8 = 6  # gvrfix: the fourth scan_cross0 target (rank-8*TGT crossing bin)


# ---------------------------------------------------------------------------
# float <-> u32 bitcasts
# ---------------------------------------------------------------------------
def u32_of_f32(v):
    """Raw fp32 bits as Uint32 (bit-cast, no conversion)."""
    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, v.ir_value()))


def f32_of_u32(u):
    """Uint32 bit pattern as Float32 (bit-cast)."""
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, u.ir_value()))


def f32_of_i32(i):
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, i.ir_value()))


def i32_of_f32(v):
    return cutlass.Int32(llvm.bitcast(cutlass.Int32.mlir_type, v.ir_value()))


# ---------------------------------------------------------------------------
# fkey / invkey — order-preserving float->u32 radix key.
# fkey:   u ^ (((int32)u >> 31) | 0x80000000)  [arithmetic-shift sign trick,
#         spelled 0 - (u >> 31) on Uint32]
# invkey: (K & 0x80000000) ? K ^ 0x80000000 : ~K   [exact inverse]
# Monotone over all finite floats and +-inf; min identity 0xffffffff, max 0.
# ---------------------------------------------------------------------------
def fkey_bits(u):
    """fkey on raw fp32 bits already held as Uint32."""
    neg = cutlass.Uint32(0) - (u >> cutlass.Uint32(31))  # 0 or 0xFFFFFFFF
    return u ^ (neg | cutlass.Uint32(0x80000000))


def fkey(x):
    """CUDA fkey(float). x: dynamic Float32 -> Uint32 key."""
    return fkey_bits(u32_of_f32(x))


def invkey_bits(K):
    """CUDA invkey without the final bitcast: key -> fp32 bits."""
    s = K >> cutlass.Uint32(31)  # 1 iff key top bit set
    m = (s - cutlass.Uint32(1)) | cutlass.Uint32(0x80000000)
    # s==1 -> m=0x80000000 (K^0x80000000); s==0 -> m=0xFFFFFFFF (~K)
    return K ^ m


def invkey(K):
    """CUDA invkey(uint32). K: dynamic Uint32 key -> Float32."""
    return f32_of_u32(invkey_bits(K))


# ---------------------------------------------------------------------------
# warp redux wrappers. Values passed to the u32 forms MUST be genuine
# cutlass.Uint32 — an Int32 silently lowers to redux.sync.{min,max}.s32.
# ---------------------------------------------------------------------------
def warp_min_u32(v):
    """__reduce_min_sync(FULLM, v) -> redux.sync.min.u32 (single inst)."""
    return cute.arch.warp_redux_sync(v, "min")


def warp_max_u32(v):
    """__reduce_max_sync(FULLM, v) -> redux.sync.max.u32."""
    return cute.arch.warp_redux_sync(v, "max")


def warp_add_u32(v):
    """__reduce_add_sync(FULLM, v) -> redux.sync.add.s32 (bit-identical u32)."""
    return cute.arch.warp_redux_sync(v, "add")


def warp_add_i32(v):
    """__reduce_add_sync on Int32 (scan_cross_w two-redux stage)."""
    return cute.arch.warp_redux_sync(v, "add")


def fmin_f32(a, b):
    """fminf -> native min.f32."""
    return cute.arch.fmin(a, b)


def fmax_f32(a, b):
    """fmaxf -> max.f32."""
    return cute.arch.fmax(a, b)


# ---------------------------------------------------------------------------
# ballot / popc / clz / ffs wrappers
# ---------------------------------------------------------------------------
def ballot(pred):
    """__ballot_sync(FULLM, pred) -> Int32 mask."""
    return cute.arch.vote_ballot_sync(pred)


def popc(x):
    return cute.arch.popc(x)


def clz_i32(x):
    """__clz as Int32."""
    return cutlass.Int32(cute.arch.clz(x))


def ffs_m1(x):
    """__ffs(x) - 1 for x != 0 (bit index of lowest set bit).

    Spelled popc((x & -x) - 1). Caller must guarantee x != 0 (every use is
    inside a mask-walk loop).
    """
    return cutlass.Int32(cute.arch.popc((x & (cutlass.Int32(0) - x)) - cutlass.Int32(1)))


@cute.jit
def hi_bit_or_zero(msk):
    """CUDA `msk ? (31 - __clz(msk)) : 0`."""
    r = cutlass.Int32(0)
    if msk != cutlass.Int32(0):
        r = cutlass.Int32(31) - clz_i32(msk)
    return r


# ---------------------------------------------------------------------------
# warp shfl scans (plus the TWO-interleaved variant gvr_topk_reg needs)
# ---------------------------------------------------------------------------
@cute.jit
def _shfl_up_add(val, lane, offset: cutlass.Constexpr):
    """Inclusive-scan step: val += shfl_up(val, offset) gated lane >= offset.

    Native shfl.sync.up (mask_and_clamp=0, the __shfl_up_sync lowering):
    hardware clamps the source lane, deleting the VIMNMX+VIADD software
    clamp of the previous idx-kind spelling. Lanes < offset receive an
    undefined-but-discarded value (the gate keeps the result identical).
    """
    other = cute.arch.shuffle_sync_up(val, offset, mask_and_clamp=0)
    if lane >= cutlass.Int32(offset):
        val = val + other
    return val


@cute.jit
def _shfl_down_add(val, lane, offset: cutlass.Constexpr):
    """Suffix-scan step: val += shfl_down(val, offset) gated lane+offset < 32.

    Native shfl.sync.down (mask_and_clamp=31 = __shfl_down_sync lowering);
    hardware clamps, gate discards out-of-range lanes as before.
    """
    other = cute.arch.shuffle_sync_down(val, offset, mask_and_clamp=31)
    if lane + cutlass.Int32(offset) < cutlass.Int32(32):
        val = val + other
    return val


@cute.jit
def warp_incl_scan_add(val, lane):
    """5-step inclusive __shfl_up_sync add scan."""
    for o in [1, 2, 4, 8, 16]:
        val = _shfl_up_add(val, lane, o)
    return val


@cute.jit
def warp_incl_scan_add2(v1, v2, lane):
    """TWO interleaved inclusive shfl_up scans.

    Per step o: shfl(v1); gated add; shfl(v2); gated add — the two dependency
    chains interleave so the second scan hides under the first's shfl latency
    exactly as the CUDA dual-scan loop does.
    """
    for o in [1, 2, 4, 8, 16]:
        z1 = cute.arch.shuffle_sync_up(v1, o, mask_and_clamp=0)
        if lane >= cutlass.Int32(o):
            v1 = v1 + z1
        z2 = cute.arch.shuffle_sync_up(v2, o, mask_and_clamp=0)
        if lane >= cutlass.Int32(o):
            v2 = v2 + z2
    return v1, v2


@cute.jit
def warp_suffix_scan_add(val, lane):
    """5-step __shfl_down_sync suffix add scan."""
    for o in [1, 2, 4, 8, 16]:
        val = _shfl_down_add(val, lane, o)
    return val


# ---------------------------------------------------------------------------
# CTA-scope shared-memory atomics (return the OLD value; never sys scope)
# ---------------------------------------------------------------------------
def atomic_add_cta(ptr, val):
    """shared atomicAdd returning old value. ptr: cute Pointer

    (e.g. `s_hist.iterator + bin_idx`), val: Int32.
    """
    return cutlass.Int32(cute.arch.atomic_add(ptr, val, sem="relaxed", scope="cta"))


def atomic_min_cta(ptr, val):
    """shared atomicMin (s_kmin seeds). Unsigned iff val is Uint32."""
    return cute.arch.atomic_min(ptr, val, sem="relaxed", scope="cta")


def atomic_max_cta(ptr, val):
    """shared atomicMax (s_kmax seeds)."""
    return cute.arch.atomic_max(ptr, val, sem="relaxed", scope="cta")


def atomic_or_cta(ptr, val):
    """shared atomicOr (gvr_topk_reg bitmap path)."""
    return cute.arch.atomic_or(ptr, val, sem="relaxed", scope="cta")


# ---------------------------------------------------------------------------
# gpu-scope fences + global u64 atomicAdd (SPLIT slab protocol)
# ---------------------------------------------------------------------------
def threadfence_gpu():
    """__threadfence() == fence.acq_rel.gpu — required on BOTH the release and
    acquire sides of the slab hand-off."""
    cute.arch.fence_acq_rel_gpu()


def atomic_add_u64_gpu(ptr, val):
    """atom.global.add.u64 returning the OLD value (arrival RMW).

    ptr: cute Pointer to an Int64 gmem word; val: cutlass.Int64.
    Packed arrival word: `cutlass.Int64(1 << 32) + cutlass.Int64(myn)`.
    """
    return cutlass.Int64(cute.arch.atomic_add(ptr, val))


# ---------------------------------------------------------------------------
# saturating converts (native ctors emit cvt.rzi.{u32,s32}.f32)
# ---------------------------------------------------------------------------
def f2u_rz(v):
    """__float2uint_rz: saturating (neg/-inf -> 0, huge -> 0xffffffff, NaN -> 0).

    Dynamic values only — host constants raise OverflowError on inf.
    """
    return cutlass.Uint32(v)


def f2s_rz(v):
    """__float2int_rz: saturating (-inf -> INT_MIN, huge -> INT_MAX, NaN -> 0)."""
    return cutlass.Int32(v)


# ---------------------------------------------------------------------------
# L2 prefetch escape hatch
# ---------------------------------------------------------------------------
@dsl_user_op
def _prefetch_l2(gaddr, *, loc=None, ip=None):
    """prefetch.global.L2 [gaddr]; gaddr is a byte address (Int64)."""
    llvm.inline_asm(
        res=None,
        operands_=[gaddr.ir_value(loc=loc, ip=ip)],
        asm_string="prefetch.global.L2 [$0];",
        constraints="l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# global loads: 128-bit ldg (read-only) / plain, scalar forms, and __ldcg
# (L2-direct) vector forms for the slab consume
# ---------------------------------------------------------------------------
def g2r_atom_f32(bits: int, invariant: bool = True):
    """CopyG2ROp atom: bits=128 -> LDG.E.128[.CONSTANT], bits=32 -> scalar."""
    return cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(), cutlass.Float32, num_bits_per_copy=bits, invariant=invariant
    )


def g2r_atom_i32(bits: int, invariant: bool = False):
    return cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=bits, invariant=invariant
    )


@dsl_user_op
def _ld_g_nc_v4_f32(gaddr, *, loc=None, ip=None):
    """Pinned `ld.global.nc.v4.f32` (CUDA `__ldg(const float4*)`).

    The asm boundary pins the four-scalar-f32 shape: NVVM otherwise rewrites
    adjacent 128-bit f32 copy-atom loads into v2.b64 register-pair loads,
    whose even-aligned pair constraint fragments allocation at the
    64-register wall and induces spills."""
    from cutlass._mlir import ir as _ir

    st = _ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = mlir_llvm.inline_asm(
        st,
        [gaddr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(mlir_llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    )


def ld_g_f32x4(copy_atom, base_addr, v_idx, frag):
    """Load float4 #v_idx (16B units) from gmem byte base into frag[0..3].

    base_addr: Int64 byte address; frag: (4,) f32 fragment. Issue ALL batch
    members before consuming any. Pinned-asm form (see _ld_g_nc_v4_f32);
    copy_atom kept for call-site compatibility.
    """
    v0, v1, v2, v3 = _ld_g_nc_v4_f32(base_addr + cutlass.Int64(v_idx) * cutlass.Int64(16))
    frag[0] = v0
    frag[1] = v1
    frag[2] = v2
    frag[3] = v3


def ldg_f32(base_addr, idx):
    """__ldg(X + idx): scalar read-only 4B gather."""
    atom = g2r_atom_f32(32, invariant=True)
    p = cute.make_ptr(
        cutlass.Float32,
        base_addr + cutlass.Int64(idx) * cutlass.Int64(4),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    frag = cute.make_rmem_tensor((1,), cutlass.Float32)
    cute.copy(atom, cute.make_tensor(p, cute.make_layout((1,))), frag)
    return frag[0]


def ld_g_i32(base_addr, idx):
    """plain P[idx] scalar int32 load."""
    p = cute.make_ptr(
        cutlass.Int32,
        base_addr + cutlass.Int64(idx) * cutlass.Int64(4),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    return cutlass.Int32(cute.arch.load(p, cutlass.Int32))


@dsl_user_op
def _ldcg_v2_i32(gaddr, *, loc=None, ip=None):
    """__ldcg on an int2 (8B slab word): ld.global.cg.v2.u32 -> (x, y).

    x = value bits, y = index (workspace g_buf layout).
    gaddr: Int64 byte address, 8B-aligned.
    """
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [gaddr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [0])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [1])),
    )


@dsl_user_op
def _ldcg_v4_i32(gaddr, *, loc=None, ip=None):
    """ld.global.cg.v4.b32 (16B L2-direct load), returns 4 Int32."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [gaddr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(cutlass.Int32(llvm.extractvalue(T.i32(), ret, [i])) for i in range(4))


# ---------------------------------------------------------------------------
# 128-bit shared-memory ld/st (copy-atom spelling) + ulonglong2 read
# ---------------------------------------------------------------------------
def smem_atom_i32_128():
    """CopyUniversalOp atom for ld/st.shared.v4.b32 on Int32 smem."""
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)


def _smem_v4_tensor(base_addr, byte_off):
    """4-elt Int32 smem tensor at 16B-aligned base_addr+byte_off (Int32 addr)."""
    p = cute.make_ptr(cutlass.Int32, base_addr + byte_off, cute.AddressSpace.smem, assumed_align=16)
    return cute.make_tensor(p, cute.make_layout((4,)))


def lds128_i32(copy_atom, base_addr, byte_off, frag):
    """ld.shared.v4.b32 -> frag(4, Int32)."""
    cute.copy(copy_atom, _smem_v4_tensor(base_addr, byte_off), frag)


def sts128_i32(copy_atom, frag, base_addr, byte_off):
    """st.shared.v4.b32 <- frag(4, Int32)."""
    cute.copy(copy_atom, frag, _smem_v4_tensor(base_addr, byte_off))


@dsl_user_op
def _lds_v2_u64(saddr, *, loc=None, ip=None):
    """ulonglong2 16B smem read (quad-rank path): (lo, hi)."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64(), T.i64()]),
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u64 {$0, $1}, [$2];",
        "=l,=l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint64(llvm.extractvalue(T.i64(), ret, [0])),
        cutlass.Uint64(llvm.extractvalue(T.i64(), ret, [1])),
    )


# ---------------------------------------------------------------------------
# DSMEM op set. mapa returns a byte-addressed Int32 in the PEER's shared
# window; offset arithmetic is applied after one mapa per rank.
# ---------------------------------------------------------------------------
@dsl_user_op
def _mapa_shared_cluster(smem_ptr, peer_rank, *, loc=None, ip=None):
    """mapa.shared::cluster of a local smem Pointer -> Int32 peer byte addr."""
    smem_ptr_i32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [smem_ptr_i32, peer_rank.ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mapa_shared_cluster_addr(addr_i32, peer_rank, *, loc=None, ip=None):
    """mapa of a raw Int32 shared-window byte address (already .toint()'d)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [addr_i32.ir_value(loc=loc, ip=ip), peer_rank.ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_cluster_i32(mapped_addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [mapped_addr.ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_cluster_f32(mapped_addr, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [mapped_addr.ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_cluster_v4_u32(mapped_addr, *, loc=None, ip=None):
    """Single-shot remote 16B DSMEM load."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [mapped_addr.ir_value(loc=loc, ip=ip)],
        "ld.shared::cluster.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [0])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [1])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [2])),
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [3])),
    )


@dsl_user_op
def _st_shared_cluster_i32(mapped_addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[mapped_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared::cluster.u32 [$0], $1;",
        constraints="r,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_cluster_f32(mapped_addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        res=None,
        operands_=[mapped_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared::cluster.f32 [$0], $1;",
        constraints="r,f",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_cluster_u64(mapped_addr, val, *, loc=None, ip=None):
    """ONE packed 8B DSMEM candidate push (never split into two 4B stores).

    val = (Uint64(key) << 32) | Uint64(idx_bits).
    """
    llvm.inline_asm(
        res=None,
        operands_=[mapped_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.shared::cluster.u64 [$0], $1;",
        constraints="r,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_shared_cluster_add_i32(mapped_addr, val, *, loc=None, ip=None):
    """Remote CTA smem atomicAdd (cluster scope), returns old value."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [mapped_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "atom.relaxed.cluster.shared::cluster.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# ---------------------------------------------------------------------------
# aligned cluster barrier (cg::cluster.sync() ==
# barrier.cluster.{arrive,wait}.aligned). Writers use the FULL (releasing)
# arrive — cluster_arrive_relaxed has NO release and races DSMEM. Never
# substitute the non-aligned cute.arch forms.
# ---------------------------------------------------------------------------
@dsl_user_op
def _cluster_arrive_aligned(*, loc=None, ip=None):
    nvvm.cluster_arrive(aligned=True, loc=loc, ip=ip)


@dsl_user_op
def _cluster_wait_aligned(*, loc=None, ip=None):
    nvvm.cluster_wait(aligned=True, loc=loc, ip=ip)


@cute.jit
def _cluster_sync_aligned():
    """cg::cluster_group::sync()."""
    _cluster_arrive_aligned()
    _cluster_wait_aligned()


# ===========================================================================
# find_cross<NB_=1024>
# highest bin B with sum_{j>=B} hist[j] >= target; also total, m = hist[B],
# above = sum_{j>B}. Warp-parallel (warp 0 only), bank-conflict free via the
# rotated indexing hist[lane*BPL + ((j+lane) & (BPL-1))] — DO NOT drop it.
# Non-destructive. NO barrier inside.
# Writes s_res[RES_B/RES_M/RES_ABOVE] from the single pinning lane and
# s_res[RES_TOT] from lane 0.
# ===========================================================================
@cute.jit
def find_cross(s_hist, target, tidx, s_res, nb: cutlass.Constexpr):
    BPL = nb // 32  # python int at trace time
    if tidx < cutlass.Int32(32):
        lane = tidx
        # per-lane span sum with rotated bank-skew indexing
        part = cutlass.Int32(0)
        for j in cutlass.range_constexpr(BPL):
            idx = lane * cutlass.Int32(BPL) + ((cutlass.Int32(j) + lane) & cutlass.Int32(BPL - 1))
            part = part + s_hist[idx]
        # 5-step suffix scan: v = sum of part over lanes >= lane
        v = warp_suffix_scan_add(part, lane)
        if lane == cutlass.Int32(0):
            s_res[RES_TOT] = v
        # level 1: highest lane whose suffix still reaches target
        msk = ballot(v >= target)
        L = hi_bit_or_zero(msk)
        aboveL = cute.arch.shuffle_sync(v - part, L)
        # level 2: one bin per lane inside lane L's span
        h = cutlass.Int32(0)
        if lane < cutlass.Int32(BPL):
            h = s_hist[L * cutlass.Int32(BPL) + lane]
        w = warp_suffix_scan_add(h, lane)
        msk2 = ballot((aboveL + w) >= target)
        J = hi_bit_or_zero(msk2)
        if lane == J:  # pinning lane
            s_res[RES_B] = L * cutlass.Int32(BPL) + J
            s_res[RES_M] = h
            s_res[RES_ABOVE] = aboveL + (w - h)


# ===========================================================================
# scan_cross0<NB_, ZERO, TWO, THREE, ADD>
# Warp-0-only vectorized suffix scan (streaming workhorse, NB_=256 at every
# production call site). Contains NO barrier — the caller pays exactly one
# after it. Leaves hist[j] = per-bin OUTPUT CURSOR (count strictly above
# bin j), or ZEROS when zero=True (folds the next phase's histogram clear).
# two/three pin extra crossing bins for target2/target3 into RES_B2/RES_B3.
# addf folds the per-rank bin-offset vector s_addv into the cursors.
# HOLD register guard: NV<=2 holds the span in regs across the scan; wider
# instantiations re-READ their span (no barrier needed — each lane only
# touches its own span).
# ===========================================================================
@cute.jit
def scan_cross0(
    s_hist,
    target,
    tidx,
    s_res,
    target2,
    target3,
    s_addv,
    nb: cutlass.Constexpr,
    zero: cutlass.Constexpr,
    two: cutlass.Constexpr = False,
    three: cutlass.Constexpr = False,
    addf: cutlass.Constexpr = False,
    target4=0,
    four: cutlass.Constexpr = False,
):
    # gvrfix: `four` pins a fourth crossing bin (target4) into s_res[RES_B8]
    BPT = nb // 32  # bins per lane (trace-time int)
    NV = BPT // 4  # 16B vectors per lane
    HOLD = NV <= 2  # register-pressure guard
    if tidx < cutlass.Int32(32):
        lane = tidx
        atom = smem_atom_i32_128()
        hbase = s_hist.iterator.toint()
        # pass 1: span sum via NV uint4 LDS.128
        frags = [cute.make_rmem_tensor((4,), cutlass.Int32) for _ in range(NV)]
        sm = cutlass.Int32(0)
        for q in cutlass.range_constexpr(NV):
            boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
            lds128_i32(atom, hbase, boff, frags[q])
            sm = sm + frags[q][0] + frags[q][1] + frags[q][2] + frags[q][3]
        # 5-step inclusive shfl_up scan
        w = warp_incl_scan_add(sm, lane)
        tot = cute.arch.shuffle_sync(w, cutlass.Int32(31))
        after = tot - w  # bins strictly above my span
        if lane == cutlass.Int32(0):
            s_res[RES_TOT] = tot
        base = lane * cutlass.Int32(BPT)
        # pass 2: descending vector walk
        for q in cutlass.range_constexpr(NV - 1, -1, -1):
            if cutlass.const_expr(HOLD):
                vv = frags[q]
            else:
                vv = cute.make_rmem_tensor((4,), cutlass.Int32)  # re-read span
                boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
                lds128_i32(atom, hbase, boff, vv)
            o4 = cute.make_rmem_tensor((4,), cutlass.Int32)
            for j in cutlass.range_constexpr(3, -1, -1):
                cq = vv[j]
                if cutlass.const_expr(zero):
                    o4[j] = cutlass.Int32(0)
                else:
                    o4[j] = after
                gb = base + cutlass.Int32(4 * q + j)
                cross = cutlass.Int32(0)
                if after < target:
                    if (after + cq) >= target:
                        cross = cutlass.Int32(1)
                    if gb == cutlass.Int32(0):
                        cross = cutlass.Int32(1)
                if cross != cutlass.Int32(0):
                    s_res[RES_B] = gb
                    s_res[RES_ABOVE] = after
                    s_res[RES_M] = cq
                if cutlass.const_expr(two):
                    cross2 = cutlass.Int32(0)
                    if after < target2:
                        if (after + cq) >= target2:
                            cross2 = cutlass.Int32(1)
                        if gb == cutlass.Int32(0):
                            cross2 = cutlass.Int32(1)
                    if cross2 != cutlass.Int32(0):
                        s_res[RES_B2] = gb
                if cutlass.const_expr(three):
                    cross3 = cutlass.Int32(0)
                    if after < target3:
                        if (after + cq) >= target3:
                            cross3 = cutlass.Int32(1)
                        if gb == cutlass.Int32(0):
                            cross3 = cutlass.Int32(1)
                    if cross3 != cutlass.Int32(0):
                        s_res[RES_B3] = gb
                if cutlass.const_expr(four):
                    cross4 = cutlass.Int32(0)
                    if after < target4:
                        if (after + cq) >= target4:
                            cross4 = cutlass.Int32(1)
                        if gb == cutlass.Int32(0):
                            cross4 = cutlass.Int32(1)
                    if cross4 != cutlass.Int32(0):
                        s_res[RES_B8] = gb
                after = after + cq
            if cutlass.const_expr(addf):  # fold per-rank bin offset
                av = cute.make_rmem_tensor((4,), cutlass.Int32)
                aoff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
                lds128_i32(atom, s_addv.iterator.toint(), aoff, av)
                for j in cutlass.range_constexpr(4):
                    o4[j] = o4[j] + av[j]
            boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
            sts128_i32(atom, o4, hbase, boff)


# ===========================================================================
# scan_cross<BLK, NB_, TWO>
# Block-parallel suffix scan over NB_ (<= BLK) bins. Leaves hist[j] = OUTPUT
# CURSOR (count in bins > j) and pins the crossing bin. Warps that hold no
# bin skip the body. EXACTLY ONE internal barrier; the caller pays its usual
# publish barrier after. Used by the gvr_clus whole-row degenerate path.
# ===========================================================================
@cute.jit
def scan_cross(
    s_hist,
    s_ws,
    target,
    tidx,
    s_res,
    target2,
    blk: cutlass.Constexpr,
    nb: cutlass.Constexpr,
    two: cutlass.Constexpr = False,
):
    NWU = nb // 32
    lane = tidx & cutlass.Int32(31)
    wid = tidx >> cutlass.Int32(5)
    c = cutlass.Int32(0)
    w = cutlass.Int32(0)
    if tidx < cutlass.Int32(nb):
        c = s_hist[tidx]
        w = warp_incl_scan_add(c, lane)
        if lane == cutlass.Int32(31):
            s_ws[wid] = w
    cute.arch.barrier()  # the ONE internal barrier
    if tidx < cutlass.Int32(nb):
        v2 = cutlass.Int32(0)
        if lane < cutlass.Int32(NWU):
            v2 = s_ws[lane]
        pre = warp_incl_scan_add(v2, lane)
        tot = cute.arch.shuffle_sync(pre, cutlass.Int32(31))
        off = cute.arch.shuffle_sync(pre - v2, wid)
        after = tot - (off + w)
        if tidx == cutlass.Int32(0):
            s_res[RES_TOT] = tot
        s_hist[tidx] = after  # output cursor
        cross = cutlass.Int32(0)
        if after < target:
            if (after + c) >= target:
                cross = cutlass.Int32(1)
            if tidx == cutlass.Int32(0):
                cross = cutlass.Int32(1)
        if cross != cutlass.Int32(0):
            s_res[RES_B] = tidx
            s_res[RES_ABOVE] = after
            s_res[RES_M] = c
        if cutlass.const_expr(two):
            cross2 = cutlass.Int32(0)
            if after < target2:
                if (after + c) >= target2:
                    cross2 = cutlass.Int32(1)
                if tidx == cutlass.Int32(0):
                    cross2 = cutlass.Int32(1)
            if cross2 != cutlass.Int32(0):
                s_res[RES_B2] = tidx


# ===========================================================================
# scan_cross_w<BLK, NB_>
# Register-path block-parallel suffix scan for NB_ >= BLK: every thread owns
# a private contiguous BPT = NB_/BLK span, so its read->write needs no
# barrier. EXACTLY ONE internal barrier. The second stage is TWO REDUCTIONS,
# not a scan: tot = redux_add(vv), off = redux_add((lane < wid) ? vv : 0) —
# wid is warp-uniform so the masked operand stays convergent.
# ===========================================================================
@cute.jit
def scan_cross_w(s_hist, s_ws, target, tidx, s_res, blk: cutlass.Constexpr, nb: cutlass.Constexpr):
    BPT = nb // blk
    NW = blk // 32
    lane = tidx & cutlass.Int32(31)
    wid = tidx >> cutlass.Int32(5)
    loc = cute.make_rmem_tensor((BPT,), cutlass.Int32)
    base = tidx * cutlass.Int32(BPT)
    sm = cutlass.Int32(0)
    for i in cutlass.range_constexpr(BPT):
        loc[i] = s_hist[base + cutlass.Int32(i)]
        sm = sm + loc[i]
    w = warp_incl_scan_add(sm, lane)
    if lane == cutlass.Int32(31):
        s_ws[wid] = w
    cute.arch.barrier()  # the ONE internal barrier
    vv = cutlass.Int32(0)
    if lane < cutlass.Int32(NW):
        vv = s_ws[lane]
    tot = cutlass.Int32(warp_add_i32(vv))
    sel = cutlass.Int32(0)
    if lane < wid:
        sel = vv
    off = cutlass.Int32(warp_add_i32(sel))
    after = tot - (off + w)
    if tidx == cutlass.Int32(0):
        s_res[RES_TOT] = tot
    for i in cutlass.range_constexpr(BPT - 1, -1, -1):
        cq = loc[i]
        s_hist[base + cutlass.Int32(i)] = after  # per-bin OUTPUT CURSOR
        gb = base + cutlass.Int32(i)
        cross = cutlass.Int32(0)
        if after < target:
            if (after + cq) >= target:
                cross = cutlass.Int32(1)
            if gb == cutlass.Int32(0):
                cross = cutlass.Int32(1)
        if cross != cutlass.Int32(0):
            s_res[RES_B] = gb
            s_res[RES_ABOVE] = after
            s_res[RES_M] = cq
        after = after + cq


# ===========================================================================
# merge_scan0<NB_, CS>
# Warp-0-fused cluster merge + suffix scan: each lane reads its BPT-bin span
# from EVERY rank's hist via 16B DSMEM loads, sums the cluster totals (and
# the r<rank prefix that biases this rank's cursors) in registers, runs the
# suffix scan and writes the biased output cursors straight into mrg. ONE
# caller barrier (the post-scan publish) instead of two, and no hoff[]
# array at all. NO barrier inside.
# rank: this CTA's rank-in-cluster (dynamic Int32); cs: cluster size.
# ===========================================================================
@cute.jit
def merge_scan0(
    s_hist, s_mrg, rank, target, tidx, s_res, nb: cutlass.Constexpr, cs: cutlass.Constexpr
):
    BPT = nb // 32
    NV = BPT // 4
    if tidx < cutlass.Int32(32):
        lane = tidx
        atom = smem_atom_i32_128()
        # one mapa per rank on the hist base, offsets applied after
        mapped = [_mapa_shared_cluster(s_hist.iterator, cutlass.Int32(r)) for r in range(cs)]
        # pass 1: remote v4 accumulation of tot/pre per vector
        tot_r = []  # NV entries of [4 x Int32] cluster totals
        pre_r = []  # NV entries of [4 x Int32] r<rank prefixes
        sm = cutlass.Int32(0)
        for q in cutlass.range_constexpr(NV):
            boff = (lane * cutlass.Int32(BPT) + cutlass.Int32(4 * q)) * cutlass.Int32(4)
            t = [cutlass.Int32(0)] * 4
            p = [cutlass.Int32(0)] * 4
            for r in cutlass.range_constexpr(cs):
                v0, v1, v2, v3 = _ld_shared_cluster_v4_u32(mapped[r] + boff)
                t[0] = t[0] + v0
                t[1] = t[1] + v1
                t[2] = t[2] + v2
                t[3] = t[3] + v3
                if cutlass.Int32(r) < rank:  # predicated adds
                    p[0] = p[0] + v0
                    p[1] = p[1] + v1
                    p[2] = p[2] + v2
                    p[3] = p[3] + v3
            tot_r.append(t)
            pre_r.append(p)
            sm = sm + t[0] + t[1] + t[2] + t[3]
        # inclusive scan + totals
        w = warp_incl_scan_add(sm, lane)
        tt = cute.arch.shuffle_sync(w, cutlass.Int32(31))
        after = tt - w
        if lane == cutlass.Int32(0):
            s_res[RES_TOT] = tt
        base = lane * cutlass.Int32(BPT)
        # descending walk: crossing pin + prefix-biased cursors into mrg
        for q in cutlass.range_constexpr(NV - 1, -1, -1):
            o4 = cute.make_rmem_tensor((4,), cutlass.Int32)
            for j in cutlass.range_constexpr(3, -1, -1):
                cq = tot_r[q][j]
                o4[j] = after + pre_r[q][j]
                gb = base + cutlass.Int32(4 * q + j)
                cross = cutlass.Int32(0)
                if after < target:
                    if (after + cq) >= target:
                        cross = cutlass.Int32(1)
                    if gb == cutlass.Int32(0):
                        cross = cutlass.Int32(1)
                if cross != cutlass.Int32(0):
                    s_res[RES_B] = gb
                    s_res[RES_ABOVE] = after
                    s_res[RES_M] = cq
                after = after + cq
            boff = (lane * cutlass.Int32(NV) + cutlass.Int32(q)) * cutlass.Int32(16)
            sts128_i32(atom, o4, s_mrg.iterator.toint(), boff)


# ===========================================================================
# gather_hint == GVR_GATHER_HINT(GM_, GX_, KPTV)
# LAZY block-wide (min,max) of logits[pre_idx[j]] over all k hint slots, in
# fkey space, returned as floats. Off the hot path by design: two dependent
# memory round trips (k coalesced P[j] words, then k scattered __ldg 4B
# gathers). Contains EXACTLY 2 barriers — call sites must be block-uniform.
# Outputs are block-uniform (every thread computes them).
# NaN-safe degeneracy guard: if !(GM < GX) both become sentinels.
#
# x_addr / p_addr: Int64 byte base addresses of THIS ROW of logits/pre_idx
# (pass `t.iterator.toint() + row * stride_bytes`). s_wmn/s_wmx: Uint32 smem
# tensors of >= blk//32 slots. Returns (gm, gx) Float32.
# Both round trips are issued as predicated flat batches.
# ===========================================================================
@cute.jit
def gather_hint(
    x_addr,
    p_addr,
    k,
    n,
    tidx,
    s_wmn,
    s_wmx,
    blk: cutlass.Constexpr,
    kpt: cutlass.Constexpr,
    identity: cutlass.Constexpr = False,
    base: cutlass.Int32 = 0,
):
    """Hint bracket [GMIN, GMAX] over the k hinted row positions (block-uniform).

    ``base`` (identity mode only): first sampled position. The prefill engines
    read the row from a float4-rounded base, so positions 0..lead-1 are the
    previous request's columns (or unwritten memory); sampling them widens the
    bracket to foreign values / NaN (sentinel fallback) and cost 50% on
    misaligned windows at K=512 — measured, same node, vs the aligned start.
    Every call site passes ``base`` explicitly: a runtime-typed default in a
    jit signature was silently dropped by the 2026-08-10 DSL 4.8.0a0 nightly
    (Rubin container) while the 08-18 nightly honored it.

    ``identity`` (hint-free engines): the hint is the identity sample — row
    positions 0..k-1 — computed in registers, so the k coalesced ``pre_idx``
    loads are compiled out and the bracket is the min/max of the first k row
    values. FlashInfer-local: upstream (TRT-LLM #18410) compiles the whole
    gather out and lets the degenerate-sample / floor-retry paths run with the
    sentinel bracket; the identity gather keeps those paths as tight as the
    hinted engine's (measured: the sentinel form costs up to 5% on the main
    family at wide batches, see the hint-free A/B in the port notes)."""
    NW = blk // 32
    lane = tidx & cutlass.Int32(31)
    # batch A: KPT coalesced pre_idx loads, predicated flat (identity: pv = j)
    pvs = []
    for t in cutlass.range_constexpr(kpt):
        pv = cutlass.Int32(-1)
        j = tidx + cutlass.Int32(t * blk)
        if j < k:
            if cutlass.const_expr(identity):
                pv = j + base
            else:
                pv = ld_g_i32(p_addr, j)
        pvs.append(pv)
    # batch B: KPT scattered read-only gathers, predicated flat
    xs = []
    for t in cutlass.range_constexpr(kpt):
        xv = cutlass.Float32(0.0)
        if cutlass.Uint32(pvs[t]) < cutlass.Uint32(n):  # (unsigned)p < (unsigned)n
            xv = ldg_f32(x_addr, pvs[t])
        xs.append(xv)
    # fold
    glmin = cutlass.Uint32(0xFFFFFFFF)
    glmax = cutlass.Uint32(0)
    for t in cutlass.range_constexpr(kpt):
        if cutlass.Uint32(pvs[t]) < cutlass.Uint32(n):
            u2 = fkey(xs[t])
            if u2 < glmin:
                glmin = u2
            if u2 > glmax:
                glmax = u2
    # warp redux + staging
    glmin = warp_min_u32(glmin)
    glmax = warp_max_u32(glmax)
    if lane == cutlass.Int32(0):
        s_wmn[tidx >> cutlass.Int32(5)] = glmin
        s_wmx[tidx >> cutlass.Int32(5)] = glmax
    cute.arch.barrier()  # barrier 1/2
    # cross-warp redux by EVERY thread — block-uniform outputs
    a2 = cutlass.Uint32(0xFFFFFFFF)
    c2 = cutlass.Uint32(0)
    if lane < cutlass.Int32(NW):
        a2 = s_wmn[lane]
        c2 = s_wmx[lane]
    gm = invkey(warp_min_u32(a2))
    gx = invkey(warp_max_u32(c2))
    # NaN-safe degeneracy guard: !(GM < GX) — NaN compares false
    ok = cutlass.Int32(0)
    if gm < gx:
        ok = cutlass.Int32(1)
    if ok == cutlass.Int32(0):
        gm = cutlass.Float32(SENT_LO)
        gx = cutlass.Float32(SENT_HI)
    cute.arch.barrier()  # barrier 2/2
    return gm, gx


# ===========================================================================
# ==== family: main ============================================
# ===========================================================================
"""gvr_main — streaming self-sampling GVR top-K.

Ctor knobs (compile-time, mirror of the CUDA template params):
    BLK ∈ {1024, 512, 256}, U ∈ {1,2,4,8}, MINB ∈ {1,2,4}, NBS = 256,
    KPT ∈ {1,2,4,8}, SPLIT ∈ {True, False}
Derived constexprs (bit-identical to the CUDA):
    HB=NBS; KBIG=(KPT>=2 && KPT*BLK>=2048); SCPB=(BLK>=1024)?(SPLIT?8192:16384)
    :(KBIG?8192:4096); CMPB=(BLK>=1024)?(KBIG?4096:2048):1024; SHD=!SPLIT;
    VSTG=SPLIT||BLK>=512; PFD=(MINB<=2)?min(U,4):0; PF=PFD>0; NATT=SPLIT?1:3.

Signature (ABI parity with the CUDA form incl. dead SCAP_/CMP_):
    run(logits[b,npad] f32, pre_idx[b,k] i32, out[b,k] i32,
        n, npad, k, SCAP_, CMP_, R, SMP, TGT, Q, SS2, TGT2, ws)
Grid dim3(R, b) native 2-D; block BLK; min_blocks_per_mp=MINB is the
64-register wall; smem via one SmemAllocator blob (all extents compile-time),
dynamic-equivalent region byte-identical to the host dispatch formula:
(SCPB+4)*(VSTG?8:4) + (CMPB+1)*8.

int2 staging convention: an int2 (x=value bits, y=index) is ONE little-endian
Uint64 = (idx << 32) | value_bits, so cbuf2 / g_buf traffic is single u64
ld/st (__ldcg = _ldcg_v2_i32).

Barrier placement mirrors the CUDA source one-for-one (plus exactly 2 inside
each gather_hint expansion); scan_cross0 contains NO internal barrier. Do not
add or drop barriers.
"""


MAXC__main = C.MAXC
GCAP__main = C.GCAP
IDXB__main = C.IDXB
IDXM__main = C.IDXM
QUADC_CLUS__main = C.QUADC_CLUS
WS_BYTES = C.GVR_WS_BUF_OFF + MAXC__main * GCAP__main * 8  # 20,973,568

_NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# single-rounding fma.rn.f32, used at every CUDA fmaf() site: T/Tk/T3 rung
# math, HIC, window terms. (x-T)*SC classify shapes stay plain sub+mul
# (structurally uncontractible).
# ---------------------------------------------------------------------------
@dsl_user_op
def _fmaf(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        mlir_math.fma(
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            fastmath=mlir_arith.FastMathFlags.none,
            loc=loc,
            ip=ip,
        )
    )


def _st_g_u64(addr_i64, val_u64):
    """plain st.global.u64 (slab publish, g_don restore)."""
    p = cute.make_ptr(cutlass.Uint64, addr_i64, cute.AddressSpace.gmem, assumed_align=8)
    t = cute.make_tensor(p, cute.make_layout((1,)))
    t[0] = val_u64


def _st_g_u32(addr_i64, val_i32):
    """plain st.global.u32 (g_off restore)."""
    p = cute.make_ptr(cutlass.Int32, addr_i64, cute.AddressSpace.gmem, assumed_align=4)
    t = cute.make_tensor(p, cute.make_layout((1,)))
    t[0] = val_i32


@dsl_user_op
def _st_s_v2_u32(saddr_i32, lo_u32, hi_u32, *, loc=None, ip=None):
    """st.shared.v2.u32 [saddr], {lo, hi} — the CUDA make_int2 STS.64 spelling.
    Byte-identical to the little-endian u64 pack ((hi << 32) | lo) but keeps
    the two words as independent 32-bit registers, so ptxas can coalesce the
    emission bit-walk's loop-carried (xv, idx) pair straight into the store
    pair."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[
            saddr_i32.ir_value(loc=loc, ip=ip),
            lo_u32.ir_value(loc=loc, ip=ip),
            hi_u32.ir_value(loc=loc, ip=ip),
        ],
        asm_string="st.shared.v2.u32 [$0], {$1, $2};",
        constraints="r,r,r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pin_i64(v, *, loc=None, ip=None):
    """Opaque identity mov.b64: pins a loop-invariant Int64 so NVVM cannot
    rematerialize its defining chain (param ld.const + %ctaid reads + mul/add)
    into every scf region body."""
    return cutlass.Int64(
        mlir_llvm.inline_asm(
            T.i64(),
            [v.ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, $1;",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pin_i32(v, *, loc=None, ip=None):
    """Opaque identity mov.b32 (Int32 twin of _pin_i64)."""
    return cutlass.Int32(
        mlir_llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _ldg_f32_rs(base_addr, idx, sc4):
    """__ldg(X + idx) with the byte stride riding a register.

    Identical to ldg_f32 except `* 4` multiplies a caller-held Int32: the
    row base is uniformized into URx by ptxas, IMAD.WIDE cannot encode an
    immediate stride next to a UR addend, and a constant stride register
    would otherwise be re-materialized inside the survivor walk. The caller
    loads the 4 from smem (LDS results are opaque to ptxas value-tracking;
    asm movs and shfl are not), so the register stays live and the remat
    disappears."""
    atom = C.g2r_atom_f32(32, invariant=True)
    p = cute.make_ptr(
        cutlass.Float32,
        base_addr + cutlass.Int64(idx) * cutlass.Int64(sc4),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    frag = cute.make_rmem_tensor((1,), cutlass.Float32)
    cute.copy(atom, cute.make_tensor(p, cute.make_layout((1,))), frag)
    return frag[0]


@dsl_user_op
def _smem_addr_reg(addr, *, loc=None, ip=None):
    """Pin a CTA-shared 32-bit byte address in ONE register.

    Identity `mov` behind an asm boundary: without it LLVM re-folds the
    `mov.b32 %r, __dynamic_shmem__0` symbol materialisation into EVERY use
    site inside the divergent emission bit-walk (one extra IMAD.MOV per
    survivor). The asm result is not duplicable, so the shared window is
    materialised exactly once. Value-identical: a plain register copy."""
    return cutlass.Int32(
        mlir_llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "mov.u32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_shared_add1(addr, *, loc=None, ip=None):
    """CUDA `atomicAdd(&hist[bin], 1u)` with the result unused.

    `red` (not `atom`) is the result-less spelling — ptxas lowers it to the
    same ATOMS.POPC.INC.32 RZ the CUDA arm emits. Same ordering contract as
    atomic_add_cta (.relaxed scope .cta). Takes the final shared byte
    address as a plain Int32 so ptxas fuses the shl+add into one LEA
    against the pinned `_smem_addr_reg` base."""
    mlir_llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip)],
        asm_string="red.relaxed.cta.shared.add.u32 [$0], 1;",
        constraints="r",
        has_side_effects=True,
        asm_dialect=mlir_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _pt_xf(pre_idx, req, v, ps: int):
    """Paged output: physical KV slot of a VALID (>= 0) column index ``v`` of request
    ``req`` — the paged compiles carry the page table [batch, max_pages] in the pre_idx
    slot (dead in hint-free mode) — as ``page_table[req, v >> ps] * 2**ps + v % 2**ps``.
    ``-1`` pads never pass through here (their writes are separate)."""
    if ps == 0:
        return pre_idx[req, v]
    return (pre_idx[req, v >> cutlass.Int32(ps)] << cutlass.Int32(ps)) | (
        v & cutlass.Int32((1 << ps) - 1)
    )


# ---------------------------------------------------------------------------
# gvrfix: SPLIT-form retry ladder (ladder workspace layout + row protocol)
# ---------------------------------------------------------------------------
# Ladder workspace (its own slab, never the stock gvr2 one):
#   [0, MAXC*8)            g_don: per-row arrival word (count << 32 | total)
#   [MAXC*8, +MAXC*4)      g_off: per-row slab cursor
#   [LAD_CTL_OFF, +16/row) control block: epoch u32, verdict u32,
#                          next-rung threshold f32 bits, next window top f32 bits
#   [LAD_STATS_OFF, ...)   u64 counters (below)
#   [LAD_BUF_OFF, ...)     slab: LAD_MAXROWS rows x LAD_GCAP int2
# The verdict word is epoch << 8 | attempt << 4 | code, posted by the arrival
# that takes the row's count past k (DONE) or by the row's last arrival (RETRY
# with the next rung, or DONE when the ladder is exhausted). Each CTA reads its
# row's stored epoch at kernel start and runs stored + 1 (never 0, so a zeroed
# slab's word cannot match); the CTA that closes the row stores the epoch it
# ran. A launch therefore never mistakes the previous launch's verdict for its
# own, and nothing needs a reset.
LAD_CTL_OFF = 2048
LAD_BUF_OFF = 8192  # control blocks for up to (8192 - 2048) / 16 = 384 rows
LAD_MAXROWS = 74  # upstream's SPLIT form exists only at <= 32 rows (route(): b <= 32); htd's R=2 form
#                   (host.VLLM_GLM53_GVRFIX_R2) adds 33-74 rows (b * 2 <= 148: one wave). The slab grows to
#                   8192 + 74 x 65536 x 8 B = 38.8 MB per (device, stream); rows <= 32 are laid out as before.
LAD_GCAP = 65536
LAD_NATT = 4  # aim rung, rank-2*TGT floor, rank-8*TGT floor, GMIN floor
LAD_DONE = 1
LAD_RETRY = 2
LAD_ABANDON = 3
# Row epochs run 1..LAD_EPM+1 (never 0: a zeroed slab's verdict word, 0, must not
# read as (epoch 0, attempt 0)); (epoch << 8) stays a positive Int32. The slab
# stores the CURRENT epoch; a launch runs stored + 1 (wrapping to 1).
LAD_EPM = 0x3FFFFF
# A waiting CTA gives up after this long (deadlock escape only: the R CTAs of a
# row are not guaranteed co-resident if foreign kernels hold SMs). It then
# CASes ABANDON into the verdict word: the row's deciding CTA sees it and closes
# the row alone (the upstream whole-row path), so the result stays exact.
LAD_TIMEOUT_NS = 2_000_000
LAD_TIMEOUT_CYC = 4_000_000  # the same ~2 ms in SM cycles (2.07 GHz): the waiter's clock
LAD_WS_BYTES = LAD_BUF_OFF + LAD_MAXROWS * LAD_GCAP * 8
RES_LAD = 7  # s_res slot: the ladder verdict broadcast to the CTA
# Per-workspace u64 counters (between g_off and the control blocks):
#   [0..3] rows closed at attempt 0..3, [4] rows closed by the whole-row path,
#   [5] rows closed by the staged-candidate narrowing (crossing bin > CMPB),
#   [6] abandoned ladders (a waiter timed out), [7] slab overflows (total > gcap),
#   [8] late waiters (saw a later attempt's verdict: the RETRY was implied),
#   [9] waiter timeouts (CASed ABANDON), [10] longest verdict wait (SM cycles, max)
LAD_STATS_OFF = 1920
LAD_NSTATS = 16


@dsl_user_op
def _ld_acquire_gpu_i32(gaddr, *, loc=None, ip=None):
    """ld.acquire.gpu.global.u32 (verdict poll)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [gaddr.ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_gpu_i32(gaddr, *, loc=None, ip=None):
    """ld.relaxed.gpu.global.u32 (control-block reads; never a stale L1 line)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [gaddr.ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_cas_gpu_i32(gaddr, cmp, val, *, loc=None, ip=None):
    """atom.acq_rel.gpu.global.cas.b32: returns the old word."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                gaddr.ir_value(loc=loc, ip=ip),
                cmp.ir_value(loc=loc, ip=ip),
                val.ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.cas.b32 $0, [$1], $2, $3;",
            "=r,l,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_i32(gaddr, val, *, loc=None, ip=None):
    """st.release.gpu.global.u32 (the DONE verdict: orders this thread's
    earlier slab-cursor restores before it; no round trip)."""
    llvm.inline_asm(
        res=None,
        operands_=[gaddr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="st.release.gpu.global.u32 [$0], $1;",
        constraints="l,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_add1_gpu_u64(gaddr, *, loc=None, ip=None):
    """red.relaxed.gpu.global.add.u64 [gaddr], 1 (a counter; no round trip)."""
    llvm.inline_asm(
        res=None,
        operands_=[gaddr.ir_value(loc=loc, ip=ip)],
        asm_string="red.relaxed.gpu.global.add.u64 [$0], 1;",
        constraints="l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _clock64(*, loc=None, ip=None):
    """%clock64 (SM cycles; monotonic on the SM, unlike %globaltimer)."""
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %clock64;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_max_gpu_u64(gaddr, val, *, loc=None, ip=None):
    """red.relaxed.gpu.global.max.u64 (a high-water mark; no round trip)."""
    llvm.inline_asm(
        res=None,
        operands_=[gaddr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        asm_string="red.relaxed.gpu.global.max.u64 [$0], $1;",
        constraints="l,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _globaltimer_ns(*, loc=None, ip=None):
    """%globaltimer (ns)."""
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nanosleep(ns, *, loc=None, ip=None):
    """nanosleep.u32 (poll back-off)."""
    llvm.inline_asm(
        res=None,
        operands_=[ns.ir_value(loc=loc, ip=ip)],
        asm_string="nanosleep.u32 $0;",
        constraints="r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _stat_inc(ws_addr, slot: int):
    """stats[slot] += 1 on the ladder workspace (one thread, fire-and-forget)."""
    _red_add1_gpu_u64(ws_addr + cutlass.Int64(LAD_STATS_OFF + 8 * slot))


class GvrMainKernel:
    """gvr_main<BLK, U, MINB, NBS, KPT, SPLIT> — streaming self-sampling GVR."""

    def __init__(
        self,
        blk: int,
        u: int,
        minb: int,
        nbs: int,
        kpt: int,
        split: bool,
        tshg: bool = False,
        varlen: bool = False,
        next_n: int = 1,
        cr_shift: int = 0,
        r_const: int = 1,
        hint_free: bool = False,
        prefill: bool = False,
        prefill_abs: bool = False,
        paged: bool = False,
        page_shift: int = 0,
        pt_smem: int = 0,
        pdl: bool = False,
        ladder: bool = False,
        gcap: int = GCAP,
        dbg: int = 0,
    ):
        assert nbs == 256, "SNB must stay 256"
        assert blk in (256, 512, 1024) and u in (1, 2, 4, 8)
        assert kpt in (1, 2, 4, 8) and minb in (1, 2, 4)
        self.blk = blk
        self.u = u
        self.minb = minb
        self.nbs = nbs
        self.kpt = kpt
        self.split = bool(split)
        # gvrfix: cooperative SPLIT retry ladder (decode varlen, no prefill
        # window) and the per-row slab capacity (compile-time)
        self.ladder = bool(ladder)
        self.gcap = int(gcap)
        self.dbg = int(dbg)
        if self.ladder:
            assert self.split and varlen and not prefill, "the ladder is a SPLIT varlen decode arm"
        self.ws_buf_off = LAD_BUF_OFF if self.ladder else GVR_WS_BUF_OFF
        # programmatic dependent launch: griddepcontrol.wait is the first
        # instruction (before any global read), so the preceding kernel's
        # outputs are complete; only the launch processing overlaps its tail
        self.pdl = bool(pdl)
        # hint-free: gather_hint sites compiled out (sentinel pass-through);
        # upstream PR NVIDIA/TensorRT-LLM#18410
        self.hint_free = bool(hint_free)
        # paged output: valid emitted indices become physical KV slots through the
        # page table carried in the pre_idx slot (hint-free varlen compiles only)
        self.paged = bool(paged)
        self.page_shift = int(page_shift)
        if self.paged:
            assert varlen and hint_free and not prefill, 'paged output needs a hint-free varlen compile'
            assert 0 <= self.page_shift <= 30
        # paged: page-table entries staged in smem per CTA (0 = global read at
        # every emit); staged in the prologue so the emit transform is an smem
        # read instead of a dependent L2 load at the kernel tail
        self.pt_smem = int(pt_smem)
        assert self.pt_smem == 0 or (self.paged and self.pt_smem & (self.pt_smem - 1) == 0)
        # ---- per-row varlen mode (production heuristicTopKDecode contract) --
        # n and the sampling-ladder scalars are re-derived PER ROW inside the
        # kernel from a device kv_lens tensor (route_dynamic formula mirror);
        # the scalar n/SMP/TGT/Q/SS2/TGT2 launch args become dead.  next_n /
        # cr_shift (log2 compressRatio: 0 = DSv3.2, 2 = DSv4) / r_const (the
        # frozen grid.x) are compile-time so their divisions strength-reduce.
        self.varlen = bool(varlen)
        self.next_n = int(next_n)
        self.cr_shift = int(cr_shift)
        self.r_const = int(r_const)
        if self.varlen:
            assert self.next_n >= 1 and self.cr_shift in (0, 2) and self.r_const >= 1
        # prefill: per-row [ks, ke) window riding the kv_lens/pre_idx ABI slots,
        # base rounded down to 16B with the <=3 lead lanes masked, one CTA per
        # row (no SPLIT); every WINDOW edit is const_expr-gated (TRT-LLM #18702
        # port). The one change shared by every varlen compile, decode included,
        # is the block-uniform short-row body skip (`if short == 0:` around
        # P1..degen-B): short rows go straight to the identity epilogue instead
        # of running the zero-work pass. Output is unchanged (that pass wrote
        # nothing).
        self.prefill = bool(prefill)
        # windowed output frame: window-local (column - ks) by default, or the
        # absolute logits column (the flattened-KV slot the DSA indexer's
        # consumer wants, so no separate offset-add launch is needed)
        self.prefill_abs = bool(prefill_abs) and self.prefill
        if self.prefill:
            assert (
                self.varlen
                and self.hint_free
                and self.next_n == 1
                and self.cr_shift == 0
                and not self.split
            )
        # TSH-floor staging arm.  SPLIT-only compile-time key; the CUDA form
        # is a grid-uniform runtime gate over the same predicate
        # (b > 15 && k <= 1024 && n4 <= 32768).  varlen mode compiles the
        # machinery in whenever SPLIT and gates it per row at runtime
        # (tsh_en && n4 <= 32768) — mirroring the CUDA runtime gate.
        if self.varlen:
            self.tshg = bool(split)
        else:
            self.tshg = bool(tshg) and bool(split)
        # derived constexprs (bit-identical to the CUDA)
        self.hb = nbs
        self.kbig = (kpt >= 2) and (kpt * blk >= 2048)
        self.scpb = (8192 if split else 16384) if blk >= 1024 else (8192 if self.kbig else 4096)
        self.cmpb = (4096 if self.kbig else 2048) if blk >= 1024 else 1024
        self.shd = not split
        self.vstg = split or blk >= 512
        self.pfd = (u if u < 4 else 4) if minb <= 2 else 0
        self.pf = self.pfd > 0
        self.natt = (LAD_NATT if self.ladder else 1) if split else 3
        # smem blob byte map: cbuf/cbuf2 alias @0,
        # ck64 @ 4*(VSTG ? 2*(SCPB+4) : SCPB+4), size (CMPB+1)*8
        self.ck_off = 4 * ((2 * (self.scpb + 4)) if self.vstg else (self.scpb + 4))
        assert self.ck_off % 16 == 0, "ck64 must stay 16B aligned (ulonglong2)"
        self.dyn_bytes = self.ck_off + (self.cmpb + 1) * 8
        self.lb = self.nbs.bit_length() - 1  # log2(NBS)=8

    # ------------------------------------------------------------------
    # GVR_EMITC: classify+stage one survivor.
    # Returns pos+1. Branchless trash slot min(pos, SCPB).
    # ------------------------------------------------------------------
    @cute.jit
    def _emitc(self, xv, idx, pos, TF, SC, hb, cb2, s_hist, s_cbuf, s_cbuf2):
        SCPB = self.scpb
        NBS = self.nbs
        if cutlass.const_expr(not self.split):
            bn_u = C.f2u_rz((xv - TF) * SC)  # saturating cvt.rzi
            if bn_u > cutlass.Uint32(NBS - 1):
                bn_u = cutlass.Uint32(NBS - 1)
            bn = cutlass.Int32(bn_u)
            if cutlass.const_expr(self.vstg):
                # result unused -> resultless red off the pinned hist base
                # (no per-site smem-base refold)
                _red_shared_add1(hb + (bn << cutlass.Int32(2)))
            else:
                # VSTG=False tuples sit at the 64-register wall: keep the
                # original spelling, no pinned base here
                C.atomic_add_cta(s_hist.iterator + bn, cutlass.Int32(1))
            if cutlass.const_expr(not self.vstg):
                ps = pos
                if ps > cutlass.Int32(SCPB):
                    ps = cutlass.Int32(SCPB)  # trash slot (IMNMX)
                s_cbuf[ps] = cutlass.Int32(
                    (bn_u << cutlass.Uint32(IDXB__main)) | cutlass.Uint32(idx)
                )
        if cutlass.const_expr(self.vstg):
            ps = pos
            if ps > cutlass.Int32(SCPB):
                ps = cutlass.Int32(SCPB)
            # int2 {value bits, idx} via st.shared.v2.u32 — same bytes as the
            # (idx << 32) | bits u64 pack (+0=bits, +4=idx), but no i64
            # materialization inside the bit-walk; address = one LEA off the
            # pinned cb2 base
            _st_s_v2_u32(cb2 + ps * cutlass.Int32(8), C.u32_of_f32(xv), cutlass.Uint32(idx))
        return pos + cutlass.Int32(1)

    # ------------------------------------------------------------------
    # two-predicate warp-ballot emit step (shared by P6 and both degen
    # emits): q1 winners to out[base1+p] p<cap1, q2 ties to out[base2+p]
    # p<cap2. s_scal[1]=s_o1, s_scal[2]=s_o2.
    # ------------------------------------------------------------------
    @cute.jit
    def _ballot_pair_emit(
        self, p1, p2, idv, base1, cap1, base2, cap2, out_row, s_scal, lane, pre_idx, s_pt
    ):
        n1 = C.ballot(p1 != cutlass.Int32(0))
        n2 = C.ballot(p2 != cutlass.Int32(0))
        b1 = cutlass.Int32(0)
        b2 = cutlass.Int32(0)
        if lane == cutlass.Int32(0):
            if n1 != cutlass.Int32(0):
                b1 = C.atomic_add_cta(s_scal.iterator + 1, cutlass.Int32(C.popc(n1)))
            if n2 != cutlass.Int32(0):
                b2 = C.atomic_add_cta(s_scal.iterator + 2, cutlass.Int32(C.popc(n2)))
        b1 = cute.arch.shuffle_sync(b1, cutlass.Int32(0))
        b2 = cute.arch.shuffle_sync(b2, cutlass.Int32(0))
        lm = cutlass.Int32(cute.arch.lanemask_lt())
        if p1 != cutlass.Int32(0):
            p = b1 + cutlass.Int32(C.popc(n1 & lm))
            if p < cap1:
                out_row[base1 + p] = self._ox(pre_idx, s_pt, idv)
        if p2 != cutlass.Int32(0):
            p = b2 + cutlass.Int32(C.popc(n2 & lm))
            if p < cap2:
                out_row[base2 + p] = self._ox(pre_idx, s_pt, idv)

    # ------------------------------------------------------------------
    # kernel
    # ------------------------------------------------------------------

    # ---- paged output (page table in the pre_idx slot of a hint-free compile) ----
    def _pt_req(self):
        # request of this CTA's row, re-derived from the block index (no live register)
        bx, by, _ = cute.arch.block_idx()
        return by // cutlass.Int32(self.next_n)

    def _ox_g(self, pre_idx, v):
        """Output transform of a valid emitted index (global page-table read)."""
        if self.paged:
            return _pt_xf(pre_idx, self._pt_req(), v, self.page_shift)
        return v

    def _ox(self, pre_idx, s_pt, v):
        """Output transform at the emit sites: smem-staged page table when compiled
        with pt_smem, else the global read."""
        if self.paged and self.pt_smem > 0:
            ps = self.page_shift
            if ps == 0:
                return s_pt[v]
            return (s_pt[v >> cutlass.Int32(ps)] << cutlass.Int32(ps)) | (
                v & cutlass.Int32((1 << ps) - 1)
            )
        return self._ox_g(pre_idx, v)
    @cute.kernel
    def kern(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        n: cutlass.Int32,
        npad: cutlass.Int32,
        k: cutlass.Int32,
        scap_dead: cutlass.Int32,
        cmp_dead: cutlass.Int32,
        R: cutlass.Int32,
        SMP: cutlass.Int32,
        TGT: cutlass.Int32,
        Q: cutlass.Int32,
        SS2: cutlass.Int32,
        TGT2: cutlass.Int32,
        kv_lens: cute.Tensor,
        aim_base: cutlass.Int32,
        sfac: cutlass.Int32,
        amin: cutlass.Int32,
        sd_en: cutlass.Int32,
        tsh_en: cutlass.Int32,
    ):
        BLK = self.blk
        U = self.u
        NBS = self.nbs
        KPT = self.kpt
        SCPB = self.scpb
        CMPB = self.cmpb
        PFD = self.pfd
        NATT = self.natt
        NW = BLK // 32

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()  # 2-D grid (part, row)
        row = by
        part = cutlass.Int32(0)
        if cutlass.const_expr(self.split):
            part = bx
        lane = tidx & cutlass.Int32(31)

        # ================= per-row varlen prologue (varlen mode only) =========
        # Production contract: row r serves request r // next_n with
        # kv_len = kv_lens[r // next_n], n = (kv_len - next_n + r % next_n + 1)
        # >> cr_shift.  The sampling-ladder scalars are then re-derived from
        # this row's n by the EXACT route_dynamic() host formulas (the scalar
        # launch args are dead in this mode, except `n`, which carries the
        # envelope the per-row length is clamped to).  n <= k rows have no runtime
        # `return` in CuTe DSL: they run the body as a zero-work pass
        # (n = 0, TGT = INT_MAX so no rung ever accepts) and the identity/pad
        # emission happens in the epilogue at the end of the kernel.  Every
        # value below is a pure function of `row`, so all R split CTAs of a
        # row (and all threads) compute identical scalars — grid-uniform per
        # row by construction.
        short = cutlass.Int32(0)
        n_row = cutlass.Int32(0)
        tsh_run = cutlass.Int32(1)
        # prefill window offset: lead = ks & 3 low lanes masked, col0 = ks
        # rounded down to a float4 boundary (declared before the dynamic ifs
        # per the scoping rule; stay 0 in every non-prefill compile).
        lead = cutlass.Int32(0)
        col0 = cutlass.Int32(0)
        if cutlass.const_expr(self.varlen):
            if cutlass.const_expr(self.prefill):
                # FlashInfer ABI for the window: the pre_idx slot carries
                # row_starts (ks, compressed column units) and the kv_lens slot
                # keeps its `seq_lens` meaning as the window LENGTH, so the
                # caller never materializes row_ends (upstream #18702 passes
                # ks in kv_lens and ke in pre_idx). The clamps are for memory
                # safety only.
                ks = pre_idx[row]
                nv0 = kv_lens[row]
                if ks < cutlass.Int32(0):
                    ks = cutlass.Int32(0)
                if nv0 < cutlass.Int32(0):
                    nv0 = cutlass.Int32(0)
                ke = ks + nv0
                # ke clamps to the logical envelope `n` (FlashInfer arena-view
                # rule, as in the decode branch below); col0 clamps against the
                # row stride so the rounded-down float4 base stays 16B aligned.
                if ke > n:
                    ke = n
                if ks > ke:
                    ks = ke
                nv = ke - ks
                lead = ks & cutlass.Int32(3)
                col0 = ks - lead
                if col0 > npad - cutlass.Int32(4):
                    col0 = npad - cutlass.Int32(4)
            else:
                req = row // cutlass.Int32(self.next_n)
                rr = row % cutlass.Int32(self.next_n)
                kvl = kv_lens[req]
                nv = (kvl - cutlass.Int32(self.next_n) + rr + cutlass.Int32(1)) >> cutlass.Int32(
                    self.cr_shift
                )
                if nv < cutlass.Int32(0):
                    nv = cutlass.Int32(0)
                # Clamp to the logical envelope carried in the (otherwise dead)
                # `n` launch slot, NOT to the row stride `npad`: on a wider-stride
                # arena view the columns in [n, npad) belong to the arena, never
                # to this row, so an oversized kv_len must not classify them
                # (same clamp the reg / reg_clus / clus varlen prologues apply).
                if nv > n:
                    nv = n
            n_row = nv
            if nv <= k:
                short = cutlass.Int32(1)
                n = cutlass.Int32(0)
                SMP = cutlass.Int32(0)
                SS2 = cutlass.Int32(1)
                # "never accepts" sentinels; 2^30-1 so the TGT*2 scan target
                # stays positive (0x7FFFFFFF would overflow to -2 and flip
                # every tot0 >= TGT*2 gate on the all-zero histogram)
                TGT = cutlass.Int32(0x3FFFFFFF)
                TGT2 = cutlass.Int32(0x3FFFFFFF)
                Q = cutlass.Int32(0)
            if short == cutlass.Int32(0):
                if cutlass.const_expr(self.prefill):
                    # scan extent from the rounded-down base col0 spans the
                    # lead pad plus the real window: [col0, ke) = nv + lead.
                    n = nv + lead
                else:
                    n = nv
                n4v = n >> cutlass.Int32(2)
                # Ladder-scalar baselines only: the real SMP/SS2/TGT/TGT2 are
                # derived by warp0 alone in the block below (bit-identical
                # formulas) and published through s_lad — every thread's local
                # copies here are overwritten by the post-barrier smem read.
                SMP = cutlass.Int32(0)
                SS2 = cutlass.Int32(1)
                TGT = cutlass.Int32(0)
                TGT2 = cutlass.Int32(0)
                if cutlass.const_expr(self.split):
                    Q = (n4v + cutlass.Int32(self.r_const - 1)) // cutlass.Int32(self.r_const)
                else:
                    Q = cutlass.Int32(0)
            # per-row TSH-floor runtime gate (CUDA parity: b>15 && k<=1024 in
            # tsh_en, n4 <= 32768 per row)
            tsh_run = cutlass.Int32(0)
            if tsh_en != cutlass.Int32(0):
                if (n >> cutlass.Int32(2)) <= cutlass.Int32(32768):
                    tsh_run = cutlass.Int32(1)

        # ---- shared memory (one blob, compile-time offsets) ----
        smem = SmemAllocator()
        s_hist = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((self.hb,), order=(0,)), byte_alignment=128
        )
        s_ws = smem.allocate_tensor(  # unused; byte parity  # noqa: F841
            cutlass.Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        s_wmn = smem.allocate_tensor(
            cutlass.Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        s_wmx = smem.allocate_tensor(
            cutlass.Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        # crossing-scan result slots (RES_B/M/ABOVE/TOT/B2/B3)
        s_res = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((8,), order=(0,)), byte_alignment=16
        )
        # scalar block: [0]=s_bufn [1]=s_o1 [2]=s_o2 [3]=s_base
        s_scal = smem.allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
        )
        s_pk = smem.allocate_tensor(
            cutlass.Int64, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=8
        )
        s_tsh = smem.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
        )
        # gvrfix ladder state, kept in smem (the main kernel sits at the
        # 64-register wall; nothing ladder-related stays live in registers
        # across the streaming pass). s_lf: [0] next rung, [1] retry window
        # top, [2] rank-2*TGT floor, [3] rank-8*TGT floor (block-uniform).
        # s_li: [0] the row epoch (read at launch by thread 32).
        s_lf = s_tsh
        s_li = s_res
        if cutlass.const_expr(self.ladder):
            s_lf = smem.allocate_tensor(
                cutlass.Float32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
            )
            s_li = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((2,), order=(0,)), byte_alignment=8
            )
        # STATIC smem word for the walk's byte stride — kept out of the blob
        # so dyn_bytes stays equal to the CUDA dispatch's smem. blk==512 VSTG
        # only.
        if cutlass.const_expr(self.vstg and self.blk == 512):
            s_x4 = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
            )
        s_kmm = smem.allocate_tensor(  # [0]=kmin [1]=kmax
            cutlass.Uint32, cute.make_ordered_layout((2,), order=(0,)), byte_alignment=8
        )
        if cutlass.const_expr(self.varlen):
            # ladder broadcast slots: [0]=SMP [1]=SS2 [2]=TGT [3]=TGT2
            # (static like s_x4, so dyn_bytes keeps CUDA dispatch parity)
            s_lad = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
            )
        if cutlass.const_expr(self.prefill):
            # per-row lead (0..3) broadcast slot: warp0 publishes it under the
            # existing s_lad barrier; every masked-lane site reloads it from
            # smem so no live register is carried on the 64-register arms.
            s_lead = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
            )
            # emit offset from the col0 frame: -lead (window-local) or +col0 (absolute)
            s_ofs = smem.allocate_tensor(
                cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
            )
        blob = smem.allocate_tensor(  # dynamic-equivalent region
            cutlass.Int8, cute.make_ordered_layout((self.dyn_bytes,), order=(0,)), byte_alignment=16
        )
        sbase = blob.iterator.toint()
        s_pt = blob  # placeholder view when the page table is read from global
        # ---- paged: stage this request's page-table row in smem (consumed by the
        # emit sites after the barriers below) ----
        if cutlass.const_expr(self.paged and self.pt_smem > 0):
            s_pt = smem.allocate_tensor(
                cutlass.Int32,
                cute.make_ordered_layout((self.pt_smem,), order=(0,)),
                byte_alignment=16,
            )
            npg = cutlass.Int32(pre_idx.shape[1])
            req_pt = self._pt_req()
            jp = tidx
            while jp < cutlass.Int32(self.pt_smem):
                ent = cutlass.Int32(-1)
                if jp < npg:
                    ent = pre_idx[req_pt, jp]
                s_pt[jp] = ent
                jp = jp + cutlass.Int32(BLK)
        s_cbuf = cute.make_tensor(
            cute.make_ptr(cutlass.Int32, sbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((SCPB + 4,)),
        )
        s_cbuf2 = cute.make_tensor(
            cute.make_ptr(cutlass.Uint64, sbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((SCPB + 4,)),
        )
        ck_addr = sbase + cutlass.Int32(self.ck_off)
        s_ck64 = cute.make_tensor(
            cute.make_ptr(cutlass.Uint64, ck_addr, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((CMPB + 1,)),
        )

        # emission smem bases pinned ONCE, outside the attempt/tile loops
        # (asm identity mov) — LLVM otherwise refolds the shared-window
        # materialisation into every _emitc site inside the divergent
        # bit-walk. VSTG-only: the VSTG=False tuples keep their original
        # spellings untouched (64-register wall).
        hb_pin = cutlass.Int32(0)
        cb2_pin = cutlass.Int32(0)
        if cutlass.const_expr(self.vstg):
            hb_pin = _smem_addr_reg(s_hist.iterator.toint())
            cb2_pin = _smem_addr_reg(s_cbuf2.iterator.toint())
        # park the stride 4 in the dedicated smem word and load it back —
        # the LDS result is opaque to ptxas, so the walk's stride register
        # cannot be re-materialized in-loop (asm-mov and shfl forms are
        # folded by ptxas value-tracking). blk==512 family ONLY: the other
        # arms sit at the 64-register wall. Threads are converged here
        # (kernel prologue), so the one extra barrier is safe.
        x4_pin = cutlass.Int32(4)
        if cutlass.const_expr(self.vstg and self.blk == 512):
            if tidx == cutlass.Int32(0):
                s_x4[0] = cutlass.Int32(4)
            cute.arch.barrier()
            x4_pin = s_x4[0]

        # ---- row bases ----
        row64 = cutlass.Int64(row)
        # _pin_i64: keep the row base a REGISTER across the attempt/tile scf
        # regions (NVVM otherwise re-derives ld.param+%ctaid.y+mul per region)
        if cutlass.const_expr(self.prefill):
            # base rounded down to the col0 float4 boundary (16B aligned since
            # the row base is 16B aligned and col0 is a multiple of 4).
            x_addr = _pin_i64(
                logits.iterator.toint()
                + (row64 * cutlass.Int64(npad) + cutlass.Int64(col0)) * cutlass.Int64(4)
            )
        else:
            x_addr = _pin_i64(
                logits.iterator.toint() + row64 * cutlass.Int64(npad) * cutlass.Int64(4)
            )
        # varlen: pre_idx is REQUEST-level [num_rows/next_n, k] — a request's
        # next_n rows share one hint row (production contract); legacy mode
        # keeps the per-row mapping (next_n == 1 makes them identical).
        # prefill: the pre_idx slot is 1-D row_starts (already consumed in the
        # prologue); the hint pointer is still formed (the identity gather takes
        # it by name and never dereferences it) but points at dead data.
        prow64 = row64
        if cutlass.const_expr(self.varlen):
            prow64 = cutlass.Int64(row // cutlass.Int32(self.next_n))
        p_addr = pre_idx.iterator.toint() + prow64 * cutlass.Int64(k) * cutlass.Int64(4)
        out_row = out[row, None]
        ws_addr = ws.iterator.toint()
        gdon_addr = ws_addr  # slab views
        goff_addr = ws_addr + cutlass.Int64(C.GVR_WS_OFF_OFF)
        gbuf_addr = ws_addr + cutlass.Int64(self.ws_buf_off)  # gvrfix: ladder slab base
        # SPLIT only: row-slab base pinned like x_addr above; the
        # publish/gather/P5/degen consumers spell gbuf_row + i*8 instead of
        # re-deriving gbuf_addr + (row64*GCAP__main + i)*8 per candidate
        # (value-identical by i64 distributivity).
        gbuf_row = cutlass.Int64(0)
        if cutlass.const_expr(self.split):
            gbuf_row = _pin_i64(gbuf_addr + row64 * cutlass.Int64(self.gcap) * cutlass.Int64(8))
        # gvrfix: this row's epoch -> s_li[0]. Thread 32 issues the load here
        # (warp 0 runs the ladder-mirror chain) and parks it in smem after the
        # s_lad barrier, so its latency stays off the critical path. Read
        # before this CTA's first arrival: the row's finisher bumps the epoch
        # only after every CTA of the row has arrived once.
        lad_ep0 = cutlass.Int32(0)
        if cutlass.const_expr(self.ladder):
            if tidx == cutlass.Int32(32):
                lad_ep0 = _ld_relaxed_gpu_i32(
                    ws_addr + cutlass.Int64(LAD_CTL_OFF) + row64 * cutlass.Int64(16)
                )

        n4 = n >> cutlass.Int32(2)
        c0 = cutlass.Int32(0)
        c1 = n4
        if cutlass.const_expr(self.split):
            c0 = part * Q
            c1 = c0 + Q
            if c1 > n4:
                c1 = n4
        tail0 = n4 << cutlass.Int32(2)
        tailn = cutlass.Int32(0)
        if part == cutlass.Int32(0):
            tailn = n - tail0

        if tidx == cutlass.Int32(0):
            s_scal[0] = cutlass.Int32(0)  # s_bufn
            s_res[C.RES_B2] = cutlass.Int32(-1)
            s_res[C.RES_B3] = cutlass.Int32(-1)
            if cutlass.const_expr(self.ladder):
                s_res[RES_B8] = cutlass.Int32(-1)
        if tidx < cutlass.Int32(self.hb):  # HB<=BLK always
            s_hist[tidx] = cutlass.Int32(0)

        # ===== varlen: warp0-only ladder mirror + register-free L2 hints =====
        # The sampling-ladder scalars are a pure function of the row; issuing
        # the mirror chain (runtime divides + isqrt fixups) per thread costs
        # more instructions than the rest of the kernel on 1-row launches.
        # warp0 alone walks the chain and publishes the four derived scalars
        # through s_lad; the other warps spend the wait issuing L2 prefetch
        # hints for this CTA's own P3 slice (register-free, so zero pressure
        # on the 64-register arms — the PRIME-LATE register loads below are
        # untouched and simply hit L2).  Values are bit-identical to the
        # per-thread derivation this replaces.
        if cutlass.const_expr(self.varlen):
            if tidx < cutlass.Int32(32):
                if short == cutlass.Int32(0):
                    # ---- aim ladder (cheap mirror) ----
                    # The ladder scalars steer the sampling rung only —
                    # exactness is schedule-invariant (retry/degen close every
                    # miss), so +-1 drift vs the host double form is allowed.
                    # Serial latency dominates (this chain sits in front of a
                    # barrier): runtime divides become MUFU.RCP multiplies and
                    # the isqrt fixup loops collapse to single steps (the f32
                    # sqrt of an exactly-representable int (6n <= 2^23) is
                    # within 1 of isqrt, so one correction per side suffices).
                    # Q (chunk ownership) stays exact — compile-time divisor.
                    x6 = cutlass.Int32(6) * n
                    ri = cutlass.Int32(cmath.sqrt(cutlass.Float32(x6)))
                    if ri * ri > x6:
                        ri = ri - cutlass.Int32(1)
                    if (ri + cutlass.Int32(1)) * (ri + cutlass.Int32(1)) <= x6:
                        ri = ri + cutlass.Int32(1)
                    r6 = ri
                    if x6 - ri * ri > ri:
                        r6 = ri + cutlass.Int32(1)
                    aim = aim_base
                    if r6 > aim:
                        aim = r6
                    if cutlass.const_expr(self.r_const > 1):
                        if aim < amin:
                            aim = amin
                    scap_c = cutlass.Int32(SCPB)  # SCAP == SCPB for gvr_main (proven identity)
                    if aim > (scap_c >> cutlass.Int32(1)):
                        aim = scap_c >> cutlass.Int32(1)
                    if aim < k:
                        aim = k
                    n4w = n >> cutlass.Int32(2)
                    # pair-sample gate: (n > SCAP or small_dense) and n4 >= 4;
                    # small_dense = k > 1024 and not big and n <= SCAP and n > 2k
                    # (k/big folded into the launch-constant sd_en flag).
                    gate = cutlass.Int32(0)
                    if n > scap_c:
                        gate = cutlass.Int32(1)
                    if sd_en != cutlass.Int32(0):
                        if n <= scap_c:
                            if n > (k << cutlass.Int32(1)):
                                gate = cutlass.Int32(1)
                    if n4w < cutlass.Int32(4):
                        gate = cutlass.Int32(0)
                    if gate != cutlass.Int32(0):
                        # sel = sfac*n // aim via rcp (sfac*n <= 2^24: f32-exact
                        # to the last unit; quotient error < 1 => +-1 drift)
                        sel = cutlass.Int32(
                            cutlass.Float32(sfac * n) * cute.arch.rcp_approx(cutlass.Float32(aim))
                        )
                        if sel < cutlass.Int32(256):
                            sel = cutlass.Int32(256)
                        nh = n >> cutlass.Int32(1)
                        if sel > nh:
                            sel = nh
                        pairs = sel >> cutlass.Int32(3)
                        if pairs < cutlass.Int32(1):
                            pairs = cutlass.Int32(1)
                        half = n4w >> cutlass.Int32(1)
                        if half < cutlass.Int32(1):
                            half = cutlass.Int32(1)
                        if pairs > half:
                            pairs = half
                        SS2 = cutlass.Int32(
                            cutlass.Float32(half) * cute.arch.rcp_approx(cutlass.Float32(pairs))
                        )
                        if SS2 < cutlass.Int32(1):
                            SS2 = cutlass.Int32(1)
                        SMP = cutlass.Int32(
                            cutlass.Float32(half) * cute.arch.rcp_approx(cutlass.Float32(SS2))
                        )
                        # sample-window guard: the P1 gather indexes up to
                        # ~SMP*SS2*2 f32x4 lines; keep SMP*SS2 <= half so the
                        # window never walks past the row (approx error is
                        # bounded by +1, one decrement closes it)
                        if SMP * SS2 > half:
                            SMP = SMP - cutlass.Int32(1)
                        if SMP < cutlass.Int32(1):
                            SMP = cutlass.Int32(1)
                        # TGT/TGT2: i64 products // n -> f32 mul + one rcp(n).
                        # aim/SMP/k/n are all f32-exact here (<= 2^20); the
                        # quotients are <= 8*aim ~ 2^16, so the approx error
                        # stays far below 1 unit — +-1 at worst on the floor.
                        rn_ = cute.arch.rcp_approx(cutlass.Float32(n))
                        smp8f = cutlass.Float32(SMP) * cutlass.Float32(8.0)
                        TGT = cutlass.Int32(cutlass.Float32(aim) * smp8f * rn_)
                        if TGT < cutlass.Int32(1):
                            TGT = cutlass.Int32(1)
                        TGT2 = cutlass.Int32(cutlass.Float32(k) * smp8f * rn_)
                        if TGT2 < cutlass.Int32(1):
                            TGT2 = cutlass.Int32(1)
                if tidx == cutlass.Int32(0):
                    s_lad[0] = SMP
                    s_lad[1] = SS2
                    s_lad[2] = TGT
                    s_lad[3] = TGT2
                    if cutlass.const_expr(self.prefill):
                        s_lead[0] = lead
                        if cutlass.const_expr(self.prefill_abs):
                            s_ofs[0] = col0
                        else:
                            s_ofs[0] = cutlass.Int32(0) - lead
            # Register-free L2 hints for the first U-batch of this CTA's own
            # P3 slice (clamped in-row): the data P3 touches first starts
            # flowing while warp0 walks the chain. Short rows clamp every
            # hint to the row's last line — harmless.
            # prefill: the base is shifted to col0, so clamp within the row's own
            # window [col0, ke) — n4-1 is the last full in-window float4.
            if cutlass.const_expr(self.prefill):
                plim4 = n4 - cutlass.Int32(1)
                if plim4 < cutlass.Int32(0):
                    plim4 = cutlass.Int32(0)
            else:
                plim4 = (npad >> cutlass.Int32(2)) - cutlass.Int32(1)
            for uu in cutlass.range_constexpr(U):
                # NOTE: names must not collide with the PRIME-LATE block's
                # i_/ic — the DSL kills inner-scope names at region exit and
                # a later same-name assignment inside a dynamic `if` trips
                # "is None prior to this if".
                pic = c0 + tidx + cutlass.Int32(uu * BLK)
                if pic >= c1:
                    pic = plim4
                C._prefetch_l2(x_addr + cutlass.Int64(pic) * cutlass.Int64(16))
            cute.arch.barrier()  # publish s_lad (also covers the smem inits)
            SMP = s_lad[0]
            SS2 = s_lad[1]
            TGT = s_lad[2]
            TGT2 = s_lad[3]
            if cutlass.const_expr(self.ladder):
                if tidx == cutlass.Int32(32):
                    s_li[0] = (lad_ep0 & cutlass.Int32(LAD_EPM)) + cutlass.Int32(1)

        # ---- body: skipped outright on varlen short rows (n <= k) ----
        # `short` is a pure function of `row` (block-uniform), so the barriers
        # inside stay converged. Short rows emit identity + (-1) in the epilogue
        # below and pay none of the zero-work pass (upstream runs the pass with
        # n = 0 / TGT sentinel; ~1 us per CTA on B200 at BLK=256).
        if short == cutlass.Int32(0):
            # ============ P1: sample prefetch (hint gather LAZY) =================
            atom128 = C.g2r_atom_f32(128, invariant=True)
            fsa = cute.make_rmem_tensor((4,), cutlass.Float32)
            fsb = cute.make_rmem_tensor((4,), cutlass.Float32)
            shas = cutlass.Int32(0)
            if tidx < SMP:
                shas = cutlass.Int32(1)
            if shas != cutlass.Int32(0):
                p4 = tidx * SS2 * cutlass.Int32(2)
                C.ld_g_f32x4(atom128, x_addr, p4, fsa)
                C.ld_g_f32x4(atom128, x_addr, p4 + cutlass.Int32(1), fsb)
                if cutlass.const_expr(self.prefill):
                    # only thread 0's float4 0 holds the <=3 lead lanes; substitute
                    # lane 3 (a -inf would drive f2s_rz to INT_MIN and index the
                    # sample histogram out of bounds).
                    if tidx == cutlass.Int32(0):
                        ld_ = s_lead[0]
                        for q in cutlass.range_constexpr(3):
                            if cutlass.Int32(q) < ld_:
                                fsa[q] = fsa[3]

            # ============ P2: quantile rung from the sample ======================
            smn = cutlass.Float32(float("inf"))
            smx = cutlass.Float32(float("-inf"))
            if shas != cutlass.Int32(0):
                for t in cutlass.range_constexpr(4):
                    smn = C.fmin_f32(smn, fsa[t])
                    smx = C.fmax_f32(smx, fsa[t])
                for t in cutlass.range_constexpr(4):
                    smn = C.fmin_f32(smn, fsb[t])
                    smx = C.fmax_f32(smx, fsb[t])
            fma_ = cute.make_rmem_tensor((4,), cutlass.Float32)  # strided-tail pair bufs
            fmb_ = cute.make_rmem_tensor((4,), cutlass.Float32)
            j = tidx + cutlass.Int32(BLK)  # strided tail
            while j < SMP:
                p4 = j * SS2 * cutlass.Int32(2)
                C.ld_g_f32x4(atom128, x_addr, p4, fma_)
                C.ld_g_f32x4(atom128, x_addr, p4 + cutlass.Int32(1), fmb_)
                for t in cutlass.range_constexpr(4):
                    smn = C.fmin_f32(smn, fma_[t])
                    smx = C.fmax_f32(smx, fma_[t])
                for t in cutlass.range_constexpr(4):
                    smn = C.fmin_f32(smn, fmb_[t])
                    smx = C.fmax_f32(smx, fmb_[t])
                j = j + cutlass.Int32(BLK)
            a0 = C.warp_min_u32(C.fkey(smn))
            c0m = C.warp_max_u32(C.fkey(smx))
            if lane == cutlass.Int32(0):
                s_wmn[tidx >> cutlass.Int32(5)] = a0
                s_wmx[tidx >> cutlass.Int32(5)] = c0m
            cute.arch.barrier()  # ---- barrier (sample redux publish) ----

            # PRIME-LATE prefetch block: strictly after the barrier.
            # prefill clamps to the last in-window float4 (see plim4 note above).
            if cutlass.const_expr(self.prefill):
                lim4 = n4 - cutlass.Int32(1)
                if lim4 < cutlass.Int32(0):
                    lim4 = cutlass.Int32(0)
            else:
                lim4 = (npad >> cutlass.Int32(2)) - cutlass.Int32(1)
            pf = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(max(PFD, 1))]
            if cutlass.const_expr(self.pf):
                fullsl = cutlass.Int32(0)
                if (c1 - c0) >= cutlass.Int32(BLK * U):
                    fullsl = cutlass.Int32(1)
                if fullsl != cutlass.Int32(0):  # prime, full slice
                    for uu in cutlass.range_constexpr(PFD):
                        C.ld_g_f32x4(atom128, x_addr, c0 + tidx + cutlass.Int32(uu * BLK), pf[uu])
                else:  # clamped prime
                    for uu in cutlass.range_constexpr(PFD):
                        i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                        ic = i_
                        if ic >= c1:
                            ic = lim4
                        C.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
                # asm prefetch site #1: gate (c1-c0)>=2*BLK*U && SMP>=160
                g1 = cutlass.Int32(0)
                if (c1 - c0) >= cutlass.Int32(2 * BLK * U):
                    if SMP >= cutlass.Int32(160):
                        g1 = cutlass.Int32(1)
                if g1 != cutlass.Int32(0):
                    for uu in cutlass.range_constexpr(PFD, U):
                        C._prefetch_l2(
                            x_addr
                            + cutlass.Int64(c0 + tidx + cutlass.Int32(uu * BLK)) * cutlass.Int64(16)
                        )
            if cutlass.const_expr((not self.pf) and (not self.split)):
                fullsl = cutlass.Int32(0)
                if (c1 - c0) >= cutlass.Int32(BLK * U):
                    fullsl = cutlass.Int32(1)
                if fullsl != cutlass.Int32(0):  # prefetch site #2
                    for uu in cutlass.range_constexpr(U):
                        C._prefetch_l2(
                            x_addr
                            + cutlass.Int64(c0 + tidx + cutlass.Int32(uu * BLK)) * cutlass.Int64(16)
                        )
                else:
                    if SMP > cutlass.Int32(0):  # prefetch site #3
                        for uu in cutlass.range_constexpr(U):
                            i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                            ic = i_
                            if ic >= c1:
                                ic = lim4
                            C._prefetch_l2(x_addr + cutlass.Int64(ic) * cutlass.Int64(16))

            # cross-warp sample reduce
            av = cutlass.Uint32(0xFFFFFFFF)
            cv = cutlass.Uint32(0)
            if lane < cutlass.Int32(NW):
                av = s_wmn[lane]
                cv = s_wmx[lane]
            SMIN = C.invkey(C.warp_min_u32(av))
            SMAX = C.invkey(C.warp_max_u32(cv))

            GMIN = cutlass.Float32(C.SENT_LO)  # sentinels
            GMAX = cutlass.Float32(C.SENT_HI)
            T = cutlass.Float32(_NEG_INF)
            HIC = cutlass.Float32(_NEG_INF)
            w = cutlass.Float32(0.0)
            sok = cutlass.Int32(0)
            if SMP > cutlass.Int32(0):
                if SMAX > SMIN:
                    sok = cutlass.Int32(1)
            if sok != cutlass.Int32(0):  # sample histogram
                w = (SMAX - SMIN) * cutlass.Float32(1.0 / 256.0)
                # rcp.approx.ftz.f32 = the CUDA arm's --use_fast_math 1.0f/w
                # (bare MUFU.RCP, no Newton refinement) — bitwise-aligned scale
                sc_s = cute.arch.rcp_approx(w)
                if shas != cutlass.Int32(0):
                    for t in cutlass.range_constexpr(4):
                        bq = C.f2s_rz((fsa[t] - SMIN) * sc_s)
                        if bq > cutlass.Int32(NBS - 1):
                            bq = cutlass.Int32(NBS - 1)
                        C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                    for t in cutlass.range_constexpr(4):
                        bq = C.f2s_rz((fsb[t] - SMIN) * sc_s)
                        if bq > cutlass.Int32(NBS - 1):
                            bq = cutlass.Int32(NBS - 1)
                        C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                j = tidx + cutlass.Int32(BLK)  # tail re-loads
                while j < SMP:
                    p4 = j * SS2 * cutlass.Int32(2)
                    C.ld_g_f32x4(atom128, x_addr, p4, fma_)
                    C.ld_g_f32x4(atom128, x_addr, p4 + cutlass.Int32(1), fmb_)
                    for t in cutlass.range_constexpr(4):
                        bq = C.f2s_rz((fma_[t] - SMIN) * sc_s)
                        if bq > cutlass.Int32(NBS - 1):
                            bq = cutlass.Int32(NBS - 1)
                        C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                    for t in cutlass.range_constexpr(4):
                        bq = C.f2s_rz((fmb_[t] - SMIN) * sc_s)
                        if bq > cutlass.Int32(NBS - 1):
                            bq = cutlass.Int32(NBS - 1)
                        C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                    j = j + cutlass.Int32(BLK)
            cute.arch.barrier()  # ---- barrier (sample histogram) ----
            # triple-target ZERO scan: TGT / TGT2 / 2*TGT
            # (THREE = SHD || gated-SPLIT)
            C.scan_cross0(
                s_hist,
                TGT,
                tidx,
                s_res,
                TGT2,
                TGT * cutlass.Int32(2),
                s_hist,
                nb=NBS,
                zero=True,
                two=True,
                three=(self.shd or self.tshg),
                target4=TGT * cutlass.Int32(8),  # gvrfix: the rank-8*TGT rung
                four=self.ladder,
            )
            cute.arch.barrier()  # ---- barrier (scan publish) ----

            tot0 = s_res[C.RES_TOT]
            b1v = s_res[C.RES_B]
            if sok != cutlass.Int32(0):
                if tot0 >= TGT:
                    T = _fmaf(cutlass.Float32(b1v), w, SMIN)
            Trung = T  # snapshot
            needg = cutlass.Int32(1)  # degenerate sample
            if T > cutlass.Float32(_NEG_INF):
                needg = cutlass.Int32(0)
            if needg != cutlass.Int32(0):
                # prefill: sample from the first in-window lane (base=lead), not
                # the float4-rounded base (short rows never reach here).
                GMIN, GMAX = C.gather_hint(
                    x_addr,
                    p_addr,
                    k,
                    n,
                    tidx,
                    s_wmn,
                    s_wmx,
                    blk=BLK,
                    kpt=KPT,
                    identity=self.hint_free,
                    base=lead,
                )  # 2 barriers inside
                T = GMIN
            if sok != cutlass.Int32(0):  # HIC tighten
                if tot0 >= TGT:
                    b2v = s_res[C.RES_B2]
                    if b2v >= cutlass.Int32(0):
                        Tk = _fmaf(cutlass.Float32(b2v), w, SMIN)
                        anch = T
                        if cutlass.const_expr(not self.split):
                            anch = C.fmin_f32(T, Trung)
                        d_ = C.fmax_f32(Tk - anch, cutlass.Float32(0.0))
                        HIC = C.fmax_f32(
                            _fmaf(cutlass.Float32(4.0), d_, T), _fmaf(cutlass.Float32(8.0), w, T)
                        )
            if cutlass.const_expr(self.shd or self.tshg):  # TSH floor (+gated SPLIT)
                if tidx == cutlass.Int32(0):
                    t5 = cutlass.Float32(_NEG_INF)
                    if sok != cutlass.Int32(0):
                        if tot0 >= TGT * cutlass.Int32(2):
                            b3v = s_res[C.RES_B3]
                            if b3v >= cutlass.Int32(0):
                                if T > GMIN:
                                    T3 = _fmaf(cutlass.Float32(b3v), w, SMIN)
                                    if T3 < T:
                                        t5 = T3
                    s_tsh[0] = t5

            if cutlass.const_expr(self.tshg):
                # TSH-FLOOR STAGING: SPLIT has no retry ladder, so a rung
                # overshoot (count(>=T) < k) used to hand the LAST CTA a
                # single-CTA whole-row narrowing.  Stage at the sample's
                # rank-(2*TGT) floor instead: staged population ~aim -> ~2*aim,
                # and the merged histogram contains the k-crossing whenever
                # count(>=TSH) >= k.  TSH miss falls to GMIN/degen unchanged.
                cute.arch.barrier()
                t5s = s_tsh[0]
                # varlen: per-row runtime gate (tsh_run == 1 always in legacy
                # mode, so legacy codegen semantics are unchanged)
                if tsh_run != cutlass.Int32(0):
                    if t5s > cutlass.Float32(_NEG_INF):
                        if t5s < T:
                            T = t5s

            # gvrfix: the ladder's lower rungs, the same in every CTA of the row
            # (pure functions of the shared sample): the rank-2*TGT floor (TSH)
            # and the rank-8*TGT floor; -inf when the sample does not reach
            # them. Parked in smem (read back only by a deciding CTA).
            if cutlass.const_expr(self.ladder):
                if tidx == cutlass.Int32(0):
                    lt8 = cutlass.Float32(_NEG_INF)
                    if sok != cutlass.Int32(0):
                        if tot0 >= TGT * cutlass.Int32(8):
                            b8v = s_res[RES_B8]
                            if b8v >= cutlass.Int32(0):
                                lt8 = _fmaf(cutlass.Float32(b8v), w, SMIN)
                    s_lf[2] = t5s
                    s_lf[3] = lt8

            # ============ attempt loop — MUST NOT unroll ============
            listN = cutlass.Int32(0)
            above = cutlass.Int32(0)
            m = cutlass.Int32(0)
            need = cutlass.Int32(0)
            B = cutlass.Int32(0)
            SC = cutlass.Float32(1.0)
            TF = T
            complete = cutlass.Int32(0)
            valid = cutlass.Int32(0)
            fromg = cutlass.Int32(0)
            alive = cutlass.Int32(1)

            fr = [
                cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(max(U - PFD, 1))
            ]  # explicit batch
            att = cutlass.Int32(0)
            running = cutlass.Int32(1)
            while running != cutlass.Int32(0):
                # SPLIT never retries (NATT=1) — except the gvrfix ladder, whose
                # retry attempts re-stream every CTA's own slice
                if cutlass.const_expr((not self.split) or self.ladder):
                    if att > cutlass.Int32(0):  # retry reset
                        if cutlass.const_expr(self.pf):
                            # exactness: re-prime pf[] (holds stale roll data)
                            fullsl = cutlass.Int32(0)
                            if (c1 - c0) >= cutlass.Int32(BLK * U):
                                fullsl = cutlass.Int32(1)
                            if fullsl != cutlass.Int32(0):
                                for uu in cutlass.range_constexpr(PFD):
                                    C.ld_g_f32x4(
                                        atom128, x_addr, c0 + tidx + cutlass.Int32(uu * BLK), pf[uu]
                                    )
                            else:
                                for uu in cutlass.range_constexpr(PFD):
                                    i_ = c0 + tidx + cutlass.Int32(uu * BLK)
                                    ic = i_
                                    if ic >= c1:
                                        ic = lim4
                                    C.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
                        if tidx < cutlass.Int32(NBS):
                            s_hist[tidx] = cutlass.Int32(0)
                        if tidx == cutlass.Int32(0):
                            s_scal[0] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (retry reset) ----

                TF = T  # window
                hi = C.fmax_f32(GMAX, T)
                if HIC > T:
                    if HIC < hi:
                        hi = HIC
                if cutlass.const_expr(self.ladder):
                    # gvrfix retry window: [new rung, previous rung). Everything
                    # above the previous rung (fewer than k values) lands in the
                    # top bin, so the k-crossing bin stays narrow.
                    if att > cutlass.Int32(0):
                        hi = s_lf[1]
                WD = (hi - T) * cutlass.Float32(1.0 / 256.0)
                wdok = cutlass.Int32(0)
                if WD > cutlass.Float32(0.0):
                    wdok = cutlass.Int32(1)
                if wdok == cutlass.Int32(0):
                    WD = cutlass.Float32(1e-30)
                # CUDA compiles its own `1.0f / WD` here to a bare MUFU.RCP
                # (approximate); div.rn's dependent rcp+Newton+CALL chain
                # serializes the attempt prologue. blk==512 ONLY: the
                # (256,8,4,·) family keeps the original div.rn spelling below.
                if cutlass.const_expr(self.blk == 512):
                    SC = cute.arch.rcp_approx(WD)
                else:
                    SC = cutlass.Float32(1.0) / WD

                # ---- P3 row pass ----
                span = c1 - c0
                step = cutlass.Int32(BLK * U)
                nFull = cutlass.Int32(0)
                rem = cutlass.Int32(0)
                if span > cutlass.Int32(0):  # peel
                    nFull = span // step
                    rem = span - nFull * step
                # _pin_i32: the isfull peel predicate reads nFull every tile iter;
                # unpinned, NVVM re-derives the whole ld.param+shr/sel div chain
                # at the loop head
                nFull = _pin_i32(nFull)
                nIt = nFull
                if rem > cutlass.Int32(0):
                    nIt = nIt + cutlass.Int32(1)
                # _pin_i32: stop NVVM re-deriving the ceil-div bound (ld.param n +
                # shr/sel chain) inside the tile-loop condition region per iter
                nIt = _pin_i32(nIt)

                it = cutlass.Int32(0)
                while it < nIt:
                    i0 = c0 + it * step + tidx
                    M = cutlass.Int32(0)
                    isfull = cutlass.Int32(0)
                    if it < nFull:
                        isfull = cutlass.Int32(1)
                    if isfull != cutlass.Int32(0):  # full body
                        for uu in cutlass.range_constexpr(PFD, U):
                            C.ld_g_f32x4(atom128, x_addr, i0 + cutlass.Int32(uu * BLK), fr[uu - PFD])
                        for uu in cutlass.range_constexpr(U):
                            if cutlass.const_expr(uu < PFD):
                                vv = pf[uu]
                            else:
                                vv = fr[uu - PFD]
                            for q in cutlass.range_constexpr(4):
                                M = M | (cutlass.Int32(vv[q] >= TF) << cutlass.Int32(uu * 4 + q))
                    else:  # partial body
                        for uu in cutlass.range_constexpr(PFD, U):
                            i_ = i0 + cutlass.Int32(uu * BLK)
                            ic = i_
                            if ic >= c1:
                                ic = lim4  # clamped address
                            C.ld_g_f32x4(atom128, x_addr, ic, fr[uu - PFD])
                        for uu in cutlass.range_constexpr(U):
                            if cutlass.const_expr(uu < PFD):
                                vv = pf[uu]
                            else:
                                vv = fr[uu - PFD]
                            i_ = i0 + cutlass.Int32(uu * BLK)
                            okq = cutlass.Int32(0)
                            if i_ < c1:
                                okq = cutlass.Int32(1)
                            if okq != cutlass.Int32(0):  # ok-gated (+inf-pad escape)
                                for q in cutlass.range_constexpr(4):
                                    M = M | (cutlass.Int32(vv[q] >= TF) << cutlass.Int32(uu * 4 + q))
                    if cutlass.const_expr(self.prefill):
                        # the <=lead lead lanes live only in bits 0..lead-1 of the
                        # i0==0 tile (float4 0, thread 0, part 0); clear them so the
                        # reservation, survivor walk and re-reads never see them.
                        if i0 == cutlass.Int32(0):
                            M = M & (cutlass.Int32(-1) << s_lead[0])
                    # prefetch roll-forward BEFORE reservation/walk
                    if cutlass.const_expr(self.pf):
                        hasnext = cutlass.Int32(0)
                        if it + cutlass.Int32(1) < nIt:
                            hasnext = cutlass.Int32(1)
                        if hasnext != cutlass.Int32(0):
                            j0 = i0 + step
                            infull = cutlass.Int32(0)  # warp-uniform peel
                            if it + cutlass.Int32(1) < nFull:
                                infull = cutlass.Int32(1)
                            if infull != cutlass.Int32(0):
                                for uu in cutlass.range_constexpr(PFD):
                                    C.ld_g_f32x4(atom128, x_addr, j0 + cutlass.Int32(uu * BLK), pf[uu])
                            else:
                                for uu in cutlass.range_constexpr(PFD):
                                    j_ = j0 + cutlass.Int32(uu * BLK)
                                    jc = j_
                                    if jc >= c1:
                                        jc = lim4
                                    C.ld_g_f32x4(atom128, x_addr, jc, pf[uu])
                    # warp-aggregated reservation
                    cnt = cutlass.Int32(C.popc(M))
                    inc = C.warp_incl_scan_add(cnt, lane)
                    bpos = cutlass.Int32(0)
                    if lane == cutlass.Int32(31):
                        if inc != cutlass.Int32(0):
                            bpos = C.atomic_add_cta(s_scal.iterator + 0, inc)
                    pos = cute.arch.shuffle_sync(bpos, cutlass.Int32(31)) + (inc - cnt)
                    # survivor bit-walk, software-pipelined ONE deep;
                    # reload X[idx] — do NOT hold the U float4s (spills)
                    if M != cutlass.Int32(0):
                        bp = C.ffs_m1(M)
                        M = M & (M - cutlass.Int32(1))
                        idx = (
                            (i0 + (bp >> cutlass.Int32(2)) * cutlass.Int32(BLK)) << cutlass.Int32(2)
                        ) + (bp & cutlass.Int32(3))
                        if cutlass.const_expr(self.vstg and self.blk == 512):
                            xv = _ldg_f32_rs(x_addr, idx, x4_pin)
                        else:
                            xv = C.ldg_f32(x_addr, idx)
                        while M != cutlass.Int32(0):
                            bp2 = C.ffs_m1(M)
                            M = M & (M - cutlass.Int32(1))
                            idx2 = (
                                (i0 + (bp2 >> cutlass.Int32(2)) * cutlass.Int32(BLK))
                                << cutlass.Int32(2)
                            ) + (bp2 & cutlass.Int32(3))
                            if cutlass.const_expr(self.vstg and self.blk == 512):
                                xv2 = _ldg_f32_rs(x_addr, idx2, x4_pin)
                            else:
                                xv2 = C.ldg_f32(x_addr, idx2)
                            pos = self._emitc(
                                xv, idx, pos, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                            )
                            idx = idx2
                            xv = xv2
                        pos = self._emitc(
                            xv, idx, pos, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                        )
                    it = it + cutlass.Int32(1)
                # scalar tail, part 0 only
                i = tidx
                while i < tailn:
                    x = C.ldg_f32(x_addr, tail0 + i)
                    if x >= TF:
                        post = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                        post = self._emitc(
                            x, tail0 + i, post, TF, SC, hb_pin, cb2_pin, s_hist, s_cbuf, s_cbuf2
                        )
                    i = i + cutlass.Int32(BLK)
                cute.arch.barrier()  # ---- barrier (row pass) ----
                myn = s_scal[0]

                if cutlass.const_expr(self.split):
                    # ---- SLAB HAND-OFF; exactly ONE attempt ----
                    if tidx == cutlass.Int32(0):
                        pgo = cute.make_ptr(
                            cutlass.Int32,
                            goff_addr + row64 * cutlass.Int64(4),
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        )
                        s_scal[3] = cutlass.Int32(cute.arch.atomic_add(pgo, myn))
                    cute.arch.barrier()  # ---- barrier (slab offset) ----
                    base = s_scal[3]
                    if myn <= cutlass.Int32(SCPB):  # coalesced publish
                        i = tidx
                        while i < myn:
                            p = base + i
                            if p < cutlass.Int32(self.gcap):
                                _st_g_u64(gbuf_row + cutlass.Int64(p) * cutlass.Int64(8), s_cbuf2[i])
                            i = i + cutlass.Int32(BLK)
                    else:  # overflow re-sweep
                        if tidx == cutlass.Int32(0):
                            s_scal[0] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (overflow reset) ----
                        lo2 = c0 << cutlass.Int32(2)
                        hi2 = c1 << cutlass.Int32(2)
                        i = lo2 + tidx
                        while i < hi2:
                            x = C.ldg_f32(x_addr, i)
                            if x >= TF:
                                pq = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                                p = base + pq
                                if p < cutlass.Int32(self.gcap):
                                    _st_g_u64(
                                        gbuf_row + cutlass.Int64(p) * cutlass.Int64(8),
                                        (cutlass.Uint64(cutlass.Uint32(i)) << cutlass.Uint64(32))
                                        | cutlass.Uint64(C.u32_of_f32(x)),
                                    )
                            i = i + cutlass.Int32(BLK)
                        i = tidx  # true tail
                        while i < tailn:
                            x = C.ldg_f32(x_addr, tail0 + i)
                            if x >= TF:
                                pq = C.atomic_add_cta(s_scal.iterator + 0, cutlass.Int32(1))
                                p = base + pq
                                if p < cutlass.Int32(self.gcap):
                                    _st_g_u64(
                                        gbuf_row + cutlass.Int64(p) * cutlass.Int64(8),
                                        (
                                            cutlass.Uint64(cutlass.Uint32(tail0 + i))
                                            << cutlass.Uint64(32)
                                        )
                                        | cutlass.Uint64(C.u32_of_f32(x)),
                                    )
                            i = i + cutlass.Int32(BLK)
                    cute.arch.barrier()  # ---- barrier (slab publish) ----
                    if tidx == cutlass.Int32(0):  # release + RMW
                        C.threadfence_gpu()
                        pdon = cute.make_ptr(
                            cutlass.Int64,
                            gdon_addr + row64 * cutlass.Int64(8),
                            cute.AddressSpace.gmem,
                            assumed_align=8,
                        )
                        s_pk[0] = C.atomic_add_u64_gpu(
                            pdon, cutlass.Int64(1 << 32) + cutlass.Int64(myn)
                        )
                    cute.arch.barrier()  # ---- barrier (arrival word) ----
                    pk = s_pk[0]
                    alive = cutlass.Int32(0)  # last-CTA test
                    if cutlass.Int32(pk >> cutlass.Int64(32)) == R - cutlass.Int32(1):
                        alive = cutlass.Int32(1)
                    # gvrfix: 1 = this row runs another rung (block-uniform)
                    lad_go = cutlass.Int32(0)
                    lad_prev = cutlass.Int32(pk & cutlass.Int64(0xFFFFFFFF))
                    if cutlass.const_expr(self.ladder):
                        if lad_prev < k:
                            if lad_prev + myn >= k:
                                # this arrival took the row's count past k: the
                                # verdict is DONE whatever arrives later, so release
                                # the CTAs waiting on it now (the last CTA still
                                # closes the row and bumps the epoch)
                                if tidx == cutlass.Int32(0):
                                    ctlx = gdon_addr + cutlass.Int64(LAD_CTL_OFF) + row64 * cutlass.Int64(16)
                                    _st_release_gpu_i32(
                                        ctlx + cutlass.Int64(4),
                                        (s_li[0] << cutlass.Int32(8))
                                        | (att << cutlass.Int32(4))
                                        | cutlass.Int32(LAD_DONE),
                                    )
                    if alive != cutlass.Int32(0):
                        C.threadfence_gpu()  # acquire
                        if tidx == cutlass.Int32(0):  # ZERO-RESTORE
                            _st_g_u32(goff_addr + row64 * cutlass.Int64(4), cutlass.Int32(0))
                            _st_g_u64(gdon_addr + row64 * cutlass.Int64(8), cutlass.Uint64(0))
                        total = cutlass.Int32(pk & cutlass.Int64(0xFFFFFFFF)) + myn
                        if cutlass.const_expr(self.ladder):
                            # ---- gvrfix: the row's verdict (this CTA arrived last) ----
                            # An overshoot (count(>= TF) < k) retries at the highest
                            # lower rung: the sample's rank-2*TGT floor, its
                            # rank-8*TGT floor, else the identity-hint floor GMIN
                            # (count(>= GMIN) >= k: the first k row values). A slab
                            # overflow or an exhausted ladder closes the row here
                            # exactly as upstream does (whole-row path alone).
                            lad_cand = cutlass.Float32(_NEG_INF)
                            lad_want = cutlass.Int32(0)
                            if total < k:
                                if att < cutlass.Int32(NATT - 1):
                                    lad_want = cutlass.Int32(1)
                            if lad_want != cutlass.Int32(0):
                                lt2 = s_lf[2]
                                lt8 = s_lf[3]
                                if lt2 < TF:
                                    if lt2 > lad_cand:
                                        lad_cand = lt2
                                if lt8 < TF:
                                    if lt8 > lad_cand:
                                        lad_cand = lt8
                                if lad_cand == cutlass.Float32(_NEG_INF):
                                    # block-uniform: lazy identity gather (2 barriers)
                                    if GMIN == cutlass.Float32(C.SENT_LO):
                                        GMIN, GMAX = C.gather_hint(
                                            x_addr,
                                            p_addr,
                                            k,
                                            n,
                                            tidx,
                                            s_wmn,
                                            s_wmx,
                                            blk=BLK,
                                            kpt=KPT,
                                            identity=self.hint_free,
                                            base=lead,
                                        )
                                    if GMIN < TF:
                                        if GMIN > cutlass.Float32(C.SENT_LO):
                                            lad_cand = GMIN
                                if lad_cand == cutlass.Float32(_NEG_INF):
                                    lad_want = cutlass.Int32(0)
                            if lad_want == cutlass.Int32(0):
                                # DONE: no round trip and no barrier. With
                                # total >= k the crossing arrival has posted it
                                # already; otherwise (an exhausted ladder) post it
                                # here. This CTA closes the row: bump the row epoch.
                                # A concurrent ABANDON needs nothing (its waiter
                                # leaves; the rest read DONE).
                                if tidx == cutlass.Int32(0):
                                    ctl = gdon_addr + cutlass.Int64(LAD_CTL_OFF) + row64 * cutlass.Int64(16)
                                    ep = s_li[0]
                                    if total < k:
                                        _st_release_gpu_i32(
                                            ctl + cutlass.Int64(4),
                                            (ep << cutlass.Int32(8))
                                            | (att << cutlass.Int32(4))
                                            | cutlass.Int32(LAD_DONE),
                                        )
                                    _st_g_u32(ctl, ep)  # the next launch runs ep + 1
                                    if total > cutlass.Int32(self.gcap):
                                        _stat_inc(ws_addr, 7)
                            else:
                                # RETRY: CAS against the word as last seen (a timed-out
                                # waiter may have abandoned this attempt: then close the
                                # row alone, the upstream path)
                                if tidx == cutlass.Int32(0):
                                    ctl = gdon_addr + cutlass.Int64(LAD_CTL_OFF) + row64 * cutlass.Int64(16)
                                    ep = s_li[0]
                                    seen = _ld_relaxed_gpu_i32(ctl + cutlass.Int64(4))
                                    _st_g_u32(ctl + cutlass.Int64(8), C.i32_of_f32(lad_cand))
                                    _st_g_u32(ctl + cutlass.Int64(12), C.i32_of_f32(TF))
                                    C.threadfence_gpu()  # release: restore + rung before the verdict
                                    vnew = (
                                        (ep << cutlass.Int32(8))
                                        | (att << cutlass.Int32(4))
                                        | cutlass.Int32(LAD_RETRY)
                                    )
                                    abandoned = cutlass.Int32(0)
                                    if (seen & cutlass.Int32(-16)) == (vnew & cutlass.Int32(-16)):
                                        abandoned = cutlass.Int32(1)  # ABANDON(ep, att) already there
                                    else:
                                        old = _atom_cas_gpu_i32(ctl + cutlass.Int64(4), seen, vnew)
                                        if old != seen:
                                            abandoned = cutlass.Int32(1)
                                    go = cutlass.Int32(1)
                                    if abandoned != cutlass.Int32(0):
                                        go = cutlass.Int32(0)
                                        _stat_inc(ws_addr, 6)
                                        _st_g_u32(ctl, ep)  # the next launch runs ep + 1
                                    s_res[RES_LAD] = go
                                    s_lf[0] = lad_cand
                                    s_lf[1] = TF
                                cute.arch.barrier()  # ---- barrier (gvrfix verdict) ----
                                lad_go = s_res[RES_LAD]
                        if lad_go == cutlass.Int32(0):
                            if total <= cutlass.Int32(self.gcap):  # one-pass consume
                                listN = total
                                if total > cutlass.Int32(SCPB):
                                    fromg = cutlass.Int32(1)
                                i = tidx
                                while i < listN:
                                    gvx, gvy = C._ldcg_v2_i32(
                                        gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                    )
                                    if fromg == cutlass.Int32(0):
                                        s_cbuf2[i] = (
                                            cutlass.Uint64(cutlass.Uint32(gvy)) << cutlass.Uint64(32)
                                        ) | cutlass.Uint64(cutlass.Uint32(gvx))
                                    bq = C.f2s_rz((C.f32_of_i32(gvx) - TF) * SC)
                                    if bq > cutlass.Int32(NBS - 1):
                                        bq = cutlass.Int32(NBS - 1)
                                    # resultless red off the pinned hist base
                                    _red_shared_add1(hb_pin + (bq << cutlass.Int32(2)))
                                    i = i + cutlass.Int32(BLK)
                                cute.arch.barrier()  # ---- barrier (slab histogram) ----
                                C.scan_cross0(
                                    s_hist,
                                    k,
                                    tidx,
                                    s_res,
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=False,
                                )
                                cute.arch.barrier()  # ---- barrier (scan publish) ----
                                if s_res[C.RES_TOT] >= k:
                                    valid = cutlass.Int32(1)
                                    complete = cutlass.Int32(1)
                                    above = s_res[C.RES_ABOVE]
                                    m = s_res[C.RES_M]
                                    need = k - above
                                    B = s_res[C.RES_B]
                    if cutlass.const_expr(self.ladder):
                        lad_wait = cutlass.Int32(0)
                        if alive == cutlass.Int32(0):
                            if lad_prev + myn < k:
                                lad_wait = cutlass.Int32(1)  # arrived before the crossing
                        if lad_wait != cutlass.Int32(0):
                            # ---- gvrfix: wait for this attempt's verdict ----
                            # Thread 0 polls the row's verdict word for
                            # (epoch, attempt); the rest of the CTA waits at the
                            # barrier. RETRY: re-stream this CTA's slice at the
                            # published rung. DONE / ABANDON: leave.
                            if tidx == cutlass.Int32(0):
                                ctl = gdon_addr + cutlass.Int64(LAD_CTL_OFF) + row64 * cutlass.Int64(16)
                                ep_w = s_li[0]
                                lad_want_w = (ep_w << cutlass.Int32(8)) | (att << cutlass.Int32(4))
                                t_start = _clock64()
                                vv = cutlass.Int32(0)
                                late = cutlass.Int32(0)
                                waiting = cutlass.Int32(1)
                                while waiting != cutlass.Int32(0):
                                    vv = _ld_acquire_gpu_i32(ctl + cutlass.Int64(4))
                                    if (vv & cutlass.Int32(-16)) == lad_want_w:
                                        waiting = cutlass.Int32(0)
                                    elif (vv >> cutlass.Int32(8)) == ep_w:
                                        if ((vv >> cutlass.Int32(4)) & cutlass.Int32(15)) > att:
                                            # a LATER attempt's verdict of this launch:
                                            # this attempt was a RETRY and the row moved
                                            # on before this CTA polled. That later
                                            # attempt cannot close without this CTA's
                                            # arrival, so the published rung is still
                                            # this attempt's: take it.
                                            late = cutlass.Int32(1)
                                            waiting = cutlass.Int32(0)
                                    else:
                                        if _clock64() - t_start > cutlass.Int64(LAD_TIMEOUT_CYC):
                                            # deadlock escape: abandon the ladder for
                                            # this row (its decider closes it alone)
                                            oldw = _atom_cas_gpu_i32(
                                                ctl + cutlass.Int64(4),
                                                vv,
                                                lad_want_w | cutlass.Int32(LAD_ABANDON),
                                            )
                                            if oldw == vv:
                                                vv = lad_want_w | cutlass.Int32(LAD_ABANDON)
                                                waiting = cutlass.Int32(0)
                                                _stat_inc(ws_addr, 9)
                                _red_max_gpu_u64(
                                    ws_addr + cutlass.Int64(LAD_STATS_OFF + 8 * 10), _clock64() - t_start
                                )
                                gow = cutlass.Int32(0)
                                if late != cutlass.Int32(0):
                                    vv = lad_want_w | cutlass.Int32(LAD_RETRY)
                                    _stat_inc(ws_addr, 8)
                                if (vv & cutlass.Int32(15)) == cutlass.Int32(LAD_RETRY):
                                    gow = cutlass.Int32(1)
                                    s_lf[0] = C.f32_of_i32(_ld_relaxed_gpu_i32(ctl + cutlass.Int64(8)))
                                    s_lf[1] = C.f32_of_i32(_ld_relaxed_gpu_i32(ctl + cutlass.Int64(12)))
                                s_res[RES_LAD] = gow
                            cute.arch.barrier()  # ---- barrier (gvrfix verdict wait) ----
                            lad_go = s_res[RES_LAD]
                        if lad_go != cutlass.Int32(0):
                            # next rung (the shared `att += 1` below numbers it;
                            # the window top s_lf[1] is read at the next attempt)
                            T = s_lf[0]
                            alive = cutlass.Int32(0)
                        else:
                            running = cutlass.Int32(0)
                    else:
                        running = cutlass.Int32(0)  # break (NATT==1)
                else:
                    # ---- non-split verify + rung ladder ----
                    C.scan_cross0(
                        s_hist,
                        k,
                        tidx,
                        s_res,
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        s_hist,
                        nb=NBS,
                        zero=False,
                    )
                    cute.arch.barrier()  # ---- barrier (verify scan) ----
                    tot = s_res[C.RES_TOT]
                    acc = cutlass.Int32(0)
                    if tot >= k:
                        acc = cutlass.Int32(1)
                    if acc != cutlass.Int32(0):  # accept
                        valid = cutlass.Int32(1)
                        complete = cutlass.Int32(0)
                        if myn <= cutlass.Int32(SCPB):
                            complete = cutlass.Int32(1)
                        listN = myn
                        above = s_res[C.RES_ABOVE]
                        m = s_res[C.RES_M]
                        need = k - above
                        B = s_res[C.RES_B]
                        running = cutlass.Int32(0)
                    else:
                        if att == cutlass.Int32(NATT - 1):  # ladder exhausted
                            running = cutlass.Int32(0)
                        else:
                            tshtaken = cutlass.Int32(0)  # TSH retry
                            if cutlass.const_expr(self.shd):
                                if att == cutlass.Int32(0):
                                    T5 = s_tsh[0]
                                    if T5 > cutlass.Float32(_NEG_INF):
                                        if T5 < TF:
                                            T = T5
                                            tshtaken = cutlass.Int32(1)
                            if tshtaken != cutlass.Int32(0):
                                cute.arch.barrier()  # ---- barrier (TSH retry) ----
                            else:
                                # LAZY GATHER (sentinel equality flag); skipped on
                                # varlen short rows (bracket unused, see P2 site)
                                if GMIN == cutlass.Float32(C.SENT_LO):
                                    GMIN, GMAX = C.gather_hint(
                                        x_addr,
                                        p_addr,
                                        k,
                                        n,
                                        tidx,
                                        s_wmn,
                                        s_wmx,
                                        blk=BLK,
                                        kpt=KPT,
                                        identity=self.hint_free,
                                        base=lead,
                                    )
                                floorhit = cutlass.Int32(1)
                                if T > GMIN:
                                    floorhit = cutlass.Int32(0)
                                if floorhit != cutlass.Int32(0):
                                    running = cutlass.Int32(0)
                                else:
                                    T = GMIN
                                    cute.arch.barrier()  # ---- barrier (floor retry) ----
                att = att + cutlass.Int32(1)

            # ============ classification ============
            if alive != cutlass.Int32(0):
                whole = cutlass.Int32(0)
                if valid != cutlass.Int32(0):
                    if need >= m:
                        whole = cutlass.Int32(1)
                lim1 = above
                if whole != cutlass.Int32(0):
                    lim1 = above + m
                degen = cutlass.Int32(0)
                if valid == cutlass.Int32(0):
                    degen = cutlass.Int32(1)
                if m > cutlass.Int32(CMPB):
                    degen = cutlass.Int32(1)
                mc = cutlass.Int32(0)
                if degen == cutlass.Int32(0):
                    mc = m
                if cutlass.const_expr(self.ladder):
                    # gvrfix: how this row closed (att was bumped past the last attempt)
                    if tidx == cutlass.Int32(0):
                        if att == cutlass.Int32(1):
                            _stat_inc(ws_addr, 0)
                        if att == cutlass.Int32(2):
                            _stat_inc(ws_addr, 1)
                        if att == cutlass.Int32(3):
                            _stat_inc(ws_addr, 2)
                        if att == cutlass.Int32(4):
                            _stat_inc(ws_addr, 3)
                        if valid == cutlass.Int32(0):
                            _stat_inc(ws_addr, 4)
                        else:
                            if m > cutlass.Int32(CMPB):
                                _stat_inc(ws_addr, 5)

                if degen == cutlass.Int32(0):
                    # ---- P5 cursor emit ----
                    if complete != cutlass.Int32(0):
                        i = tidx
                        while i < listN:
                            idv = cutlass.Int32(0)
                            bq = cutlass.Int32(0)
                            xv = cutlass.Float32(0.0)
                            if cutlass.const_expr(self.vstg):
                                vx = cutlass.Int32(0)
                                vy = cutlass.Int32(0)
                                if cutlass.const_expr(self.split):
                                    if fromg != cutlass.Int32(0):
                                        vx, vy = C._ldcg_v2_i32(
                                            gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                        )
                                    else:
                                        pk64 = s_cbuf2[i]
                                        vx = cutlass.Int32(
                                            cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                else:
                                    pk64 = s_cbuf2[i]
                                    vx = cutlass.Int32(
                                        cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                    )
                                    vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                xv = C.f32_of_i32(vx)
                                idv = vy
                                bq = C.f2s_rz((xv - TF) * SC)
                                if bq > cutlass.Int32(NBS - 1):
                                    bq = cutlass.Int32(NBS - 1)
                            else:
                                wpk = cutlass.Uint32(s_cbuf[i])
                                idv = cutlass.Int32(wpk & cutlass.Uint32(IDXM__main))
                                bq = cutlass.Int32(wpk >> cutlass.Uint32(IDXB__main))
                            if bq >= B:
                                p = C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                                if p < lim1:
                                    # prefill: staged idx are in the col0 frame; the
                                    # local output frame is relative to ks = col0+lead.
                                    if cutlass.const_expr(self.prefill):
                                        out_row[p] = self._ox(pre_idx, s_pt, idv + s_ofs[0])
                                    else:
                                        out_row[p] = self._ox(pre_idx, s_pt, idv)
                                else:
                                    if whole == cutlass.Int32(0):
                                        q2 = p - above
                                        if q2 < cutlass.Int32(CMPB):
                                            if cutlass.const_expr(self.vstg):
                                                kk = C.fkey(xv)
                                            else:
                                                kk = C.fkey(C.ldg_f32(x_addr, idv))
                                            s_ck64[q2] = (
                                                cutlass.Uint64(kk) << cutlass.Uint64(32)
                                            ) | cutlass.Uint64(cutlass.Uint32(idv))
                            i = i + cutlass.Int32(BLK)
                    else:
                        # collect overflow: scalar re-sweep, exact tail remap —
                        # zero extra live registers by design
                        lo2 = c0 << cutlass.Int32(2)
                        hi2 = c1 << cutlass.Int32(2)
                        i0_ = lo2 + tidx
                        while i0_ < hi2 + tailn:
                            i_ = i0_
                            if i0_ >= hi2:
                                i_ = tail0 + (i0_ - hi2)
                            masked = cutlass.Int32(0)
                            if cutlass.const_expr(self.prefill):
                                # skip the <=lead lead lanes (col0-frame positions
                                # 0..lead-1 hold the previous request's finite logits)
                                if i_ < s_lead[0]:
                                    masked = cutlass.Int32(1)
                            if masked == cutlass.Int32(0):
                                x = C.ldg_f32(x_addr, i_)
                                if x >= TF:
                                    bq = C.f2s_rz((x - TF) * SC)
                                    if bq > cutlass.Int32(NBS - 1):
                                        bq = cutlass.Int32(NBS - 1)
                                    if bq >= B:
                                        p = C.atomic_add_cta(s_hist.iterator + bq, cutlass.Int32(1))
                                        if p < lim1:
                                            if cutlass.const_expr(self.prefill):
                                                out_row[p] = self._ox(pre_idx, s_pt, i_ + s_ofs[0])
                                            else:
                                                out_row[p] = self._ox(pre_idx, s_pt, i_)
                                        else:
                                            if whole == cutlass.Int32(0):
                                                q2 = p - above
                                                if q2 < cutlass.Int32(CMPB):
                                                    s_ck64[q2] = (
                                                        cutlass.Uint64(C.fkey(x)) << cutlass.Uint64(32)
                                                    ) | cutlass.Uint64(cutlass.Uint32(i_))
                            i0_ = i0_ + cutlass.Int32(BLK)

                    # ---- P6 refine ----
                    if whole == cutlass.Int32(0):
                        cute.arch.barrier()  # ---- barrier (emit done) ----
                        if mc <= cutlass.Int32(QUADC_CLUS__main):  # O(mc^2) rank
                            mc2 = mc & cutlass.Int32(~1)
                            i = tidx
                            while i < mc:
                                # NOTE: values crossing a dynamic-while region are
                                # re-wrapped SIGNED by the DSL — every u64 compare
                                # must re-assert Uint64 at the USE site.
                                u64v = s_ck64[i]
                                r_ = cutlass.Int32(0)
                                jq = cutlass.Int32(0)
                                while jq < mc2:  # ulonglong2 16B reads
                                    vlo, vhi = C._lds_v2_u64(ck_addr + jq * cutlass.Int32(8))
                                    r_ = (
                                        r_
                                        + cutlass.Int32(vlo > cutlass.Uint64(u64v))
                                        + cutlass.Int32(vhi > cutlass.Uint64(u64v))
                                    )
                                    jq = jq + cutlass.Int32(2)
                                if mc2 < mc:  # odd tail
                                    r_ = r_ + cutlass.Int32(
                                        cutlass.Uint64(s_ck64[mc2]) > cutlass.Uint64(u64v)
                                    )
                                if r_ < need:
                                    idv6 = cutlass.Int32(
                                        cutlass.Uint32(
                                            cutlass.Uint64(u64v) & cutlass.Uint64(0xFFFFFFFF)
                                        )
                                    )
                                    if cutlass.const_expr(self.prefill):
                                        idv6 = idv6 + s_ofs[0]
                                    out_row[above + r_] = self._ox(pre_idx, s_pt, idv6)
                                i = i + cutlass.Int32(BLK)
                        else:
                            # key-space narrowing over ck64
                            if tidx == cutlass.Int32(0):
                                s_kmm[0] = cutlass.Uint32(0xFFFFFFFF)
                                s_kmm[1] = cutlass.Uint32(0)
                            if tidx < cutlass.Int32(NBS):  # cleared ONCE
                                s_hist[tidx] = cutlass.Int32(0)
                            cute.arch.barrier()  # ---- barrier (narrowing init) ----
                            i = tidx
                            while i < mc:
                                kk = cutlass.Uint32(s_ck64[i] >> cutlass.Uint64(32))
                                C.atomic_min_cta(s_kmm.iterator + 0, kk)
                                C.atomic_max_cta(s_kmm.iterator + 1, kk)
                                i = i + cutlass.Int32(BLK)
                            cute.arch.barrier()  # ---- barrier (key range) ----
                            rlo = s_kmm[0]
                            rhi = s_kmm[1]
                            ethr = cutlass.Int64(cutlass.Uint32(rlo))
                            aboveC = cutlass.Int32(0)
                            needC = need
                            mm = mc
                            brk = cutlass.Int32(0)
                            lev = cutlass.Int32(0)
                            while brk == cutlass.Int32(0):  # <=6 levels
                                if needC == mm:
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                    aboveC = aboveC + mm
                                    needC = cutlass.Int32(0)
                                    brk = cutlass.Int32(1)
                                elif cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                    brk = cutlass.Int32(1)
                                elif lev >= cutlass.Int32(6):
                                    ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                    brk = cutlass.Int32(1)
                                else:
                                    d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                    b2_ = cutlass.Int32(32) - C.clz_i32(
                                        cutlass.Int32(d2 | cutlass.Uint32(1))
                                    )
                                    sh2 = b2_ - cutlass.Int32(self.lb)
                                    if sh2 < cutlass.Int32(0):
                                        sh2 = cutlass.Int32(0)
                                    sh2u = cutlass.Uint32(sh2)
                                    i = tidx
                                    while i < mc:  # re-bin
                                        uq = cutlass.Uint32(s_ck64[i] >> cutlass.Uint64(32))
                                        if uq >= cutlass.Uint32(rlo):
                                            if uq <= cutlass.Uint32(rhi):
                                                du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                                if du > cutlass.Uint32(NBS - 1):
                                                    du = cutlass.Uint32(NBS - 1)
                                                C.atomic_add_cta(
                                                    s_hist.iterator + cutlass.Int32(du),
                                                    cutlass.Int32(1),
                                                )
                                        i = i + cutlass.Int32(BLK)
                                    cute.arch.barrier()  # ---- barrier (level hist) ----
                                    C.scan_cross0(
                                        s_hist,
                                        needC,
                                        tidx,
                                        s_res,
                                        cutlass.Int32(0),
                                        cutlass.Int32(0),
                                        s_hist,
                                        nb=NBS,
                                        zero=True,
                                    )
                                    cute.arch.barrier()  # ---- barrier (level scan) ----
                                    aboveC = aboveC + s_res[C.RES_ABOVE]
                                    needC = needC - s_res[C.RES_ABOVE]
                                    mm = s_res[C.RES_M]
                                    sB = s_res[C.RES_B]
                                    nlo = cutlass.Uint32(rlo) + (cutlass.Uint32(sB) << sh2u)
                                    if sB != cutlass.Int32(NBS - 1):
                                        rhi = nlo + ((cutlass.Uint32(1) << sh2u) - cutlass.Uint32(1))
                                    rlo = nlo
                                    lev = lev + cutlass.Int32(1)
                            if tidx == cutlass.Int32(0):
                                s_scal[1] = cutlass.Int32(0)
                                s_scal[2] = cutlass.Int32(0)
                            cute.arch.barrier()  # ---- barrier (emit counters) ----
                            it2 = (mc + cutlass.Int32(BLK - 1)) // cutlass.Int32(BLK)
                            it = cutlass.Int32(0)
                            while it < it2:  # ballot emit
                                i = it * cutlass.Int32(BLK) + tidx
                                p1 = cutlass.Int32(0)
                                p2 = cutlass.Int32(0)
                                idv = cutlass.Int32(0)
                                if i < mc:
                                    w64 = s_ck64[i]
                                    iu = cutlass.Int64(cutlass.Uint32(w64 >> cutlass.Uint64(32)))
                                    idv = cutlass.Int32(
                                        cutlass.Uint32(w64 & cutlass.Uint64(0xFFFFFFFF))
                                    )
                                    if iu > ethr:
                                        p1 = cutlass.Int32(1)
                                    if iu == ethr:
                                        p2 = cutlass.Int32(1)
                                # staged idx are col0-frame; shift to the ks-relative
                                # local output frame (p1=p2=0 for i>=mc, so the -lead
                                # on the idv=0 default is never emitted).
                                if cutlass.const_expr(self.prefill):
                                    idv = idv + s_ofs[0]
                                self._ballot_pair_emit(
                                    p1,
                                    p2,
                                    idv,
                                    above,
                                    aboveC,
                                    above + aboveC,
                                    needC,
                                    out_row,
                                    s_scal,
                                    lane,
                                    pre_idx,
                                    s_pt,
                                )
                                it = it + cutlass.Int32(1)
                else:
                    dga = cutlass.Int32(0)  # gate: valid && complete
                    if valid != cutlass.Int32(0):
                        if complete != cutlass.Int32(0):
                            dga = cutlass.Int32(1)
                    if dga != cutlass.Int32(0):
                        # ---- degen A: narrowing over STAGED candidates ----
                        rlo = cutlass.Uint32(0)
                        rhi = cutlass.Uint32(0xFFFFFFFF)
                        above2 = cutlass.Int32(0)
                        need2 = k
                        m2 = listN
                        ethr = cutlass.Int64(0)
                        tie_m = cutlass.Int32(1)
                        if tidx < cutlass.Int32(NBS):
                            s_hist[tidx] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (degen A init) ----
                        brk = cutlass.Int32(0)
                        lev = cutlass.Int32(0)
                        while brk == cutlass.Int32(0):  # <=8 levels
                            if need2 == m2:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                above2 = above2 + m2
                                need2 = cutlass.Int32(0)
                                tie_m = cutlass.Int32(0)
                                brk = cutlass.Int32(1)
                            elif cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            elif lev >= cutlass.Int32(8):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            else:
                                d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                b2_ = cutlass.Int32(32) - C.clz_i32(
                                    cutlass.Int32(d2 | cutlass.Uint32(1))
                                )
                                sh2 = b2_ - cutlass.Int32(self.lb)
                                if sh2 < cutlass.Int32(0):
                                    sh2 = cutlass.Int32(0)
                                sh2u = cutlass.Uint32(sh2)
                                i = tidx
                                while i < listN:
                                    uq = cutlass.Uint32(0)
                                    if cutlass.const_expr(self.vstg):
                                        vx = cutlass.Int32(0)
                                        vy = cutlass.Int32(0)
                                        if cutlass.const_expr(self.split):
                                            if fromg != cutlass.Int32(0):
                                                vx, vy = C._ldcg_v2_i32(
                                                    gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                                )
                                            else:
                                                pk64 = s_cbuf2[i]
                                                vx = cutlass.Int32(
                                                    cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                                )
                                        else:
                                            pk64 = s_cbuf2[i]
                                            vx = cutlass.Int32(
                                                cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                        uq = C.fkey_bits(cutlass.Uint32(vx))
                                    else:
                                        id0 = cutlass.Int32(
                                            cutlass.Uint32(s_cbuf[i]) & cutlass.Uint32(IDXM__main)
                                        )
                                        uq = C.fkey(C.ldg_f32(x_addr, id0))
                                    if uq >= cutlass.Uint32(rlo):
                                        if uq <= cutlass.Uint32(rhi):
                                            du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                            if du > cutlass.Uint32(NBS - 1):
                                                du = cutlass.Uint32(NBS - 1)
                                            C.atomic_add_cta(
                                                s_hist.iterator + cutlass.Int32(du), cutlass.Int32(1)
                                            )
                                    i = i + cutlass.Int32(BLK)
                                cute.arch.barrier()  # ---- barrier (level hist) ----
                                C.scan_cross0(
                                    s_hist,
                                    need2,
                                    tidx,
                                    s_res,
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=True,
                                )
                                cute.arch.barrier()  # ---- barrier (level scan) ----
                                above2 = above2 + s_res[C.RES_ABOVE]
                                need2 = need2 - s_res[C.RES_ABOVE]
                                m2 = s_res[C.RES_M]
                                sB = s_res[C.RES_B]
                                nlo = cutlass.Uint32(rlo) + (cutlass.Uint32(sB) << sh2u)
                                if sB != cutlass.Int32(NBS - 1):
                                    rhi = nlo + ((cutlass.Uint32(1) << sh2u) - cutlass.Uint32(1))
                                rlo = nlo
                                lev = lev + cutlass.Int32(1)
                        if tidx == cutlass.Int32(0):
                            s_scal[1] = cutlass.Int32(0)
                            s_scal[2] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (emit counters) ----
                        nA = k
                        nT = cutlass.Int32(0)
                        if tie_m != cutlass.Int32(0):
                            nA = above2
                            nT = need2
                        it2 = (listN + cutlass.Int32(BLK - 1)) // cutlass.Int32(BLK)
                        it = cutlass.Int32(0)
                        while it < it2:
                            i = it * cutlass.Int32(BLK) + tidx
                            p1 = cutlass.Int32(0)
                            p2 = cutlass.Int32(0)
                            idv = cutlass.Int32(0)
                            if i < listN:
                                uq = cutlass.Uint32(0)
                                if cutlass.const_expr(self.vstg):
                                    vx = cutlass.Int32(0)
                                    vy = cutlass.Int32(0)
                                    if cutlass.const_expr(self.split):
                                        if fromg != cutlass.Int32(0):
                                            vx, vy = C._ldcg_v2_i32(
                                                gbuf_row + cutlass.Int64(i) * cutlass.Int64(8)
                                            )
                                        else:
                                            pk64 = s_cbuf2[i]
                                            vx = cutlass.Int32(
                                                cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                            )
                                            vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                    else:
                                        pk64 = s_cbuf2[i]
                                        vx = cutlass.Int32(
                                            cutlass.Uint32(pk64 & cutlass.Uint64(0xFFFFFFFF))
                                        )
                                        vy = cutlass.Int32(pk64 >> cutlass.Uint64(32))
                                    uq = C.fkey_bits(cutlass.Uint32(vx))
                                    idv = vy
                                else:
                                    idv = cutlass.Int32(
                                        cutlass.Uint32(s_cbuf[i]) & cutlass.Uint32(IDXM__main)
                                    )
                                    uq = C.fkey(C.ldg_f32(x_addr, idv))
                                iu = cutlass.Int64(uq)
                                if iu > ethr:
                                    p1 = cutlass.Int32(1)
                                if tie_m != cutlass.Int32(0):
                                    if iu == ethr:
                                        p2 = cutlass.Int32(1)
                            # staged idx (already >= lead via the P3 M-mask) -> local
                            # frame; the x_addr re-read above stays in the col0 frame.
                            if cutlass.const_expr(self.prefill):
                                idv = idv + s_ofs[0]
                            self._ballot_pair_emit(
                                p1, p2, idv, cutlass.Int32(0), nA, nA, nT, out_row, s_scal, lane, pre_idx, s_pt
                            )
                            it = it + cutlass.Int32(1)
                    else:
                        # ---- degen B: whole-row narrowing ----
                        rlo = cutlass.Uint32(0)
                        rhi = cutlass.Uint32(0xFFFFFFFF)
                        above2 = cutlass.Int32(0)
                        need2 = k
                        # prefill: the genuine window is [lead, n); the <=lead lead
                        # lanes are excluded from the histogram, the emit and the
                        # candidate count so they never join a tie class.
                        lead_db = cutlass.Int32(0)
                        ofs_db = cutlass.Int32(0)
                        if cutlass.const_expr(self.prefill):
                            lead_db = s_lead[0]
                            ofs_db = s_ofs[0]
                        m2 = n - lead_db
                        ethr = cutlass.Int64(0)
                        tie_m = cutlass.Int32(1)
                        if tidx < cutlass.Int32(NBS):
                            s_hist[tidx] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (degen B init) ----
                        brk = cutlass.Int32(0)
                        lev = cutlass.Int32(0)
                        while brk == cutlass.Int32(0):  # <=8 levels
                            if need2 == m2:
                                ethr = cutlass.Int64(cutlass.Uint32(rlo)) - cutlass.Int64(1)
                                above2 = above2 + m2
                                need2 = cutlass.Int32(0)
                                tie_m = cutlass.Int32(0)
                                brk = cutlass.Int32(1)
                            elif cutlass.Uint32(rlo) >= cutlass.Uint32(rhi):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            elif lev >= cutlass.Int32(8):
                                ethr = cutlass.Int64(cutlass.Uint32(rlo))
                                brk = cutlass.Int32(1)
                            else:
                                d2 = cutlass.Uint32(rhi) - cutlass.Uint32(rlo)
                                b2_ = cutlass.Int32(32) - C.clz_i32(
                                    cutlass.Int32(d2 | cutlass.Uint32(1))
                                )
                                sh2 = b2_ - cutlass.Int32(self.lb)
                                if sh2 < cutlass.Int32(0):
                                    sh2 = cutlass.Int32(0)
                                sh2u = cutlass.Uint32(sh2)
                                i = tidx + lead_db  # prefill: skip lead lanes
                                while i < n:  # whole row (window [lead, n))
                                    uq = C.fkey(C.ldg_f32(x_addr, i))
                                    if uq >= cutlass.Uint32(rlo):
                                        if uq <= cutlass.Uint32(rhi):
                                            du = (uq - cutlass.Uint32(rlo)) >> sh2u
                                            if du > cutlass.Uint32(NBS - 1):
                                                du = cutlass.Uint32(NBS - 1)
                                            C.atomic_add_cta(
                                                s_hist.iterator + cutlass.Int32(du), cutlass.Int32(1)
                                            )
                                    i = i + cutlass.Int32(BLK)
                                cute.arch.barrier()  # ---- barrier (level hist) ----
                                C.scan_cross0(
                                    s_hist,
                                    need2,
                                    tidx,
                                    s_res,
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=True,
                                )
                                cute.arch.barrier()  # ---- barrier (level scan) ----
                                above2 = above2 + s_res[C.RES_ABOVE]
                                need2 = need2 - s_res[C.RES_ABOVE]
                                m2 = s_res[C.RES_M]
                                sB = s_res[C.RES_B]
                                nlo = cutlass.Uint32(rlo) + (cutlass.Uint32(sB) << sh2u)
                                if sB != cutlass.Int32(NBS - 1):
                                    rhi = nlo + ((cutlass.Uint32(1) << sh2u) - cutlass.Uint32(1))
                                rlo = nlo
                                lev = lev + cutlass.Int32(1)
                        if tidx == cutlass.Int32(0):
                            s_scal[1] = cutlass.Int32(0)
                            s_scal[2] = cutlass.Int32(0)
                        cute.arch.barrier()  # ---- barrier (emit counters) ----
                        nA = k
                        nT = cutlass.Int32(0)
                        if tie_m != cutlass.Int32(0):
                            nA = above2
                            nT = need2
                        it2 = (n + cutlass.Int32(BLK - 1)) // cutlass.Int32(BLK)
                        it = cutlass.Int32(0)
                        while it < it2:
                            i = it * cutlass.Int32(BLK) + tidx
                            p1 = cutlass.Int32(0)
                            p2 = cutlass.Int32(0)
                            if i < n:
                                if i >= lead_db:  # prefill: exclude lead lanes
                                    uq = C.fkey(C.ldg_f32(x_addr, i))
                                    iu = cutlass.Int64(uq)
                                    if iu > ethr:
                                        p1 = cutlass.Int32(1)
                                    if tie_m != cutlass.Int32(0):
                                        if iu == ethr:
                                            p2 = cutlass.Int32(1)
                            self._ballot_pair_emit(
                                p1, p2, i + ofs_db, cutlass.Int32(0), nA, nA, nT, out_row, s_scal, lane, pre_idx, s_pt
                            )
                            it = it + cutlass.Int32(1)

        # ---- varlen short-row epilogue (production heuristicTopKDecode
        # convention): every valid position is in the top-K — emit identity
        # indices and pad the tail with -1.  The body above is skipped for
        # these rows (block-uniform `short`, so its barriers stay converged)
        # and nothing was written; only part 0 of a SPLIT row emits.
        if cutlass.const_expr(self.varlen):
            if short != cutlass.Int32(0):
                if part == cutlass.Int32(0):
                    # identity window: + ks in the absolute frame (re-read from
                    # the row_starts slot: short rows skip the body and its
                    # barriers, so no smem publish / live register is needed)
                    ofs_id = cutlass.Int32(0)
                    if cutlass.const_expr(self.prefill_abs):
                        ofs_id = pre_idx[row]
                        if ofs_id < cutlass.Int32(0):
                            ofs_id = cutlass.Int32(0)
                    i = tidx
                    while i < n_row:
                        out_row[i] = self._ox_g(pre_idx, i + ofs_id)
                        i = i + cutlass.Int32(BLK)
                    j = n_row + tidx
                    while j < k:
                        out_row[j] = cutlass.Int32(-1)
                        j = j + cutlass.Int32(BLK)

    # ------------------------------------------------------------------
    # host launcher (grid dim3(R, b); MINB wall via min_blocks_per_mp)
    # ------------------------------------------------------------------
    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        pre_idx: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        n: cutlass.Int32,
        npad: cutlass.Int32,
        k: cutlass.Int32,
        scap_dead: cutlass.Int32,
        cmp_dead: cutlass.Int32,
        R: cutlass.Int32,
        SMP: cutlass.Int32,
        TGT: cutlass.Int32,
        Q: cutlass.Int32,
        SS2: cutlass.Int32,
        TGT2: cutlass.Int32,
        kv_lens: cute.Tensor,
        aim_base: cutlass.Int32,
        sfac: cutlass.Int32,
        amin: cutlass.Int32,
        sd_en: cutlass.Int32,
        tsh_en: cutlass.Int32,
        stream,
    ):
        b = logits.shape[0]
        self.kern(
            logits,
            pre_idx,
            out,
            ws,
            n,
            npad,
            k,
            scap_dead,
            cmp_dead,
            R,
            SMP,
            TGT,
            Q,
            SS2,
            TGT2,
            kv_lens,
            aim_base,
            sfac,
            amin,
            sd_en,
            tsh_en,
        ).launch(
            grid=(R, b, 1),
            block=(self.blk, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.minb,
            use_pdl=self.pdl,
        )


# ---------------------------------------------------------------------------
# compile cache + torch-facing entry
# ---------------------------------------------------------------------------
_COMPILE_CACHE = {}


def get_compiled(
    tpl,
    options_extra: str = "",
    hint_free: bool = False,
    prefill: bool = False,
    prefill_abs: bool = False,
    paged: bool = False,
    page_shift: int = 0,
    pt_smem: int = 0,
    pdl: bool = False,
    ladder: bool = False,
    gcap: int = GCAP,
    dbg: int = 0,
):
    """Compile (or fetch) the gvr_main variant for constexpr tuple
    tpl = (BLK, U, MINB, NBS, KPT, SPLIT, TSHG)                — legacy, or
    tpl = (BLK, U, MINB, NBS, KPT, SPLIT, TSHG, NEXT_N, CR_SHIFT, R_CONST)
    — per-row varlen mode (TSHG slot is ignored: varlen compiles the TSH
    machinery in whenever SPLIT and gates it per row at runtime).
    ``hint_free`` compiles the hint-gather sites out (part of the key).

    ``prefill`` selects the per-row [ks, ke) window mode (TRT-LLM #18702). It
    shares the varlen tuple (next_n=1, cr_shift=0) but has a distinct prologue,
    so it is part of the cache key and the persist name; the compile retypes
    the pre_idx ABI slot to a 1-D align-4 fake (it carries row_starts; the
    kv_lens slot carries the window lengths and ke = ks + len is formed on
    device)."""
    prefill_abs = bool(prefill_abs) and bool(prefill)
    paged = bool(paged)
    if paged and not (hint_free and len(tpl) == 10 and not prefill):
        raise RuntimeError("paged compile requires the hint-free varlen (decode) tuple")
    key = (
        tuple(tpl),
        options_extra,
        bool(hint_free),
        bool(prefill),
        prefill_abs,
        paged,
        int(page_shift) if paged else 0,
        int(pt_smem) if paged else 0,
        bool(pdl),
        bool(ladder),  # gvrfix
        int(gcap),  # gvrfix
        int(dbg),  # gvrfix
        C._compile_arch_token(),
    )
    if prefill and len(tpl) != 10:
        raise RuntimeError("prefill compile requires the varlen tuple")
    hit = _COMPILE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(tpl) == 7:
        blk, u, minb, nbs, kpt, split, tshg = tpl
        kern = GvrMainKernel(
            blk, u, minb, nbs, kpt, bool(split), bool(tshg), hint_free=bool(hint_free), pdl=bool(pdl)
        )
    else:
        blk, u, minb, nbs, kpt, split, tshg, next_n, cr_shift, r_const = tpl
        kern = GvrMainKernel(
            blk,
            u,
            minb,
            nbs,
            kpt,
            bool(split),
            bool(tshg),
            varlen=True,
            next_n=next_n,
            cr_shift=cr_shift,
            r_const=r_const,
            hint_free=bool(hint_free),
            prefill=bool(prefill),
            prefill_abs=prefill_abs,
            paged=paged,
            page_shift=int(page_shift) if paged else 0,
            pt_smem=int(pt_smem) if paged else 0,
            pdl=bool(pdl),
            ladder=bool(ladder),
            gcap=int(gcap),
            dbg=int(dbg),
        )
    r0, c0 = cute.sym_int(), cute.sym_int()
    r1, c1 = cute.sym_int(), cute.sym_int()
    r2, c2 = cute.sym_int(), cute.sym_int()
    w0 = cute.sym_int()
    v0 = cute.sym_int()
    logits_fake = _crt.make_fake_compact_tensor(
        cutlass.Float32, (r0, c0), stride_order=(1, 0), assumed_align=16
    )
    if prefill:
        # pre_idx slot carries row_starts [rows] int32 (4B-aligned per-slab slices).
        pre_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (r1,), stride_order=(0,), assumed_align=4
        )
    elif paged:
        # pre_idx slot carries the page table [batch, max_pages] int32 (any row width)
        pre_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (r1, c1), stride_order=(1, 0), assumed_align=4
        )
    else:
        pre_fake = _crt.make_fake_compact_tensor(
            cutlass.Int32, (r1, c1), stride_order=(1, 0), assumed_align=16
        )
    out_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (r2, c2), stride_order=(1, 0), assumed_align=16
    )
    ws_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (w0,), stride_order=(0,), assumed_align=16
    )
    kv_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (v0,), stride_order=(0,), assumed_align=4
    )
    fake_stream = _crt.make_fake_stream(use_tvm_ffi_env_stream=True)

    def _compile_fn():
        return cute.compile(
            kern,
            logits_fake,
            pre_fake,
            out_fake,
            ws_fake,
            *([cutlass.Int32(0)] * 11),
            kv_fake,
            *([cutlass.Int32(0)] * 5),
            stream=fake_stream,
            options=(_base_compile_opts() + " " + options_extra).strip(),
        )

    name = "main_" + "_".join(str(x) for x in tuple(tpl))
    if options_extra:
        name += "_opt_" + options_extra
    if hint_free:
        name += "_hf"
    if prefill:
        name += "_pf"
        if prefill_abs:
            name += "_abs"
    if paged:
        name += f"_pg{int(page_shift)}"
        if pt_smem:
            name += f"_pts{int(pt_smem)}"
    if pdl:
        name += "_pdl1"
    if ladder:  # gvrfix
        name += f"_lad{LAD_NATT}_g{int(gcap)}"
    if dbg:
        name += f"_dbg{int(dbg)}"
    compiled = C._persist(name, _compile_fn)
    _COMPILE_CACHE[key] = compiled
    return compiled


def workspace_bytes() -> int:
    return WS_BYTES


def run(logits, pre_idx, n: int, out, ws):
    """torch-facing single-call entry: routes (b, n, k) through ct_dispatch,
    asserts the shape lands on gvr_main, launches the matching variant.
    ws: zero-initialised >=20,973,568-B CUDA buffer (reused across launches;
    the kernel restores the zeros it consumes)."""
    try:
        from . import gvr2_topk_host as ct_dispatch
    except ImportError:
        import gvr2_topk_host as ct_dispatch
    b, npad = logits.shape
    k = pre_idx.shape[1]
    r = ct_dispatch.route(b, int(n), npad, k)
    assert r["kernel"] == "main", f"shape routes to {r['kernel']}, not gvr_main"
    assert ws.numel() * ws.element_size() >= WS_BYTES
    rt = r["rt"]
    fn = get_compiled(tuple(r["tpl"]))
    fn(
        logits,
        pre_idx,
        out,
        ws,
        rt["n"],
        rt["npad"],
        rt["k"],
        rt["SCAP_"],
        rt["CMP_"],
        rt["R"],
        rt["SMP"],
        rt["TGT"],
        rt["Q"],
        rt["SS2"],
        rt["TGT2"],
        _legacy_dummy_kv(pre_idx),  # dummy kv_lens (dead in legacy mode)
        0,
        0,
        0,
        0,
        0,
    )
    return r


_LEGACY_DUMMY_KV = {}


def _legacy_dummy_kv(ref):
    """Cached 1-element int32 tensor per device for the dead kv_lens ABI slot
    (avoids a per-call allocator round-trip on the legacy hot path)."""
    d = ref.get_device()
    t = _LEGACY_DUMMY_KV.get(d)
    if t is None:
        t = ref.new_zeros(1)
        _LEGACY_DUMMY_KV[d] = t
    return t
