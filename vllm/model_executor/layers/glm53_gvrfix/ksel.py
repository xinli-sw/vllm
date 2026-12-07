# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 #7: the decode indexer's exact top-2048 across a TP4 KEY split (CuTe DSL, JIT).

Every TP rank of an attention group scores a page-strided quarter of every row's keys (the 64-key pages p with
p % 4 == rank; DeepGEMM paged MQA logits over those pages) into local logits ``[rows, Wq]``. This kernel then
selects, per row, the exact global top-2048 over the four quarters and leaves the same 2048 global key indices in
every rank's output, with two NVLink hops (three when the boundary bin is crowded) instead of moving logits or
2048-entry candidate lists. Strided pages, not contiguous quarters: a row's top-2048 clusters in its recent keys;
a contiguous split put most candidates on the last rank (a measured 4-5 us straggler).

Threshold-first select (find the top-2048 boundary from merged bit histograms, then send only keys at or above it):

* plan: CTAs per row in proportion to the row's length (from ``ctx_len``, the same on every rank), at most
  ``MAX_CTAS`` per row per rank; a row's sources are its CTAs on all four ranks; a source scans a contiguous chunk
  of its rank's (page-strided) keys;
* scan: every source streams its chunk once (vectorized), keeps the order keys in shared memory (the stash) and
  histograms their top 12 bits;
* level 0, one hop: every source publishes its top nonzero 12-bit bins down to its local 2048th key (at most
  ``SPM``); every CTA of the row merges them over the bins every source covers and finds the boundary bin b*, the
  count above it and every source's counts (the group-sum protocol below is the fallback when a source's list is
  cut short);
* level 1, one hop, only when b* holds more than ``CAP`` keys: dense 8-bit sub-histograms of b* from every source;
* levels 1 / 2 by the group protocol (group sums, then the boundary group's bins: two hops each) only while the
  boundary still holds more than ``CAP`` keys (huge exact ties);
* candidate hop: every source sends its keys ABOVE the final prefix (all selected; ``{global key}`` records into
  its slot range of the row's SEL area on every rank) and its keys IN the final prefix (the bucket, at most ``CAP``
  keys: ``{order key}{global key}`` 16-byte records into its slot range of the bucket area);
* finish, on every rank: parts 1.. copy the SEL records into ``out`` (part 0 alone when the row has one CTA); part
  0 radix-selects the exact threshold key ``T`` over the bucket's unresolved bits and appends the bucket keys >= T
  (when more keys equal ``T`` than remain to take, the lowest bucket slots win: the same choice on every rank).
  When all 32 bits are resolved (huge exact ties), the sources write their taken ties (lower sources first)
  straight into the SEL area instead.

Polls are batched: a thread issues all of its slots' loads at once and retries the batch until every record of
this launch has landed (one L2 round trip per try, not one per slot).

Exactness: the selected set is the exact top-2048 of the row's FP32 logits; keys equal to the 2048th value are
taken by source order (lower key ranges first) and, inside a source, in arrival order (as gvr2: a valid top-k, the
tie member is implementation-defined). The logits are DeepGEMM's own per (row, key) values, bit-identical to the
unsplit kernel's.

Records are 64-bit ``{payload, generation}`` words written and read as single 64-bit ``.sys`` accesses (scalar
``.b64``, or the elements of a ``.v2.b64`` vector, each single-copy atomic by the PTX memory model): a record
is valid exactly when it carries this launch's generation, so no flags or fences are needed. The generation is a
per-rank launch counter (every CTA adds one to ``epoch``; the grid is fixed at ``GRID`` CTAs, so a launch's CTAs
agree on ``old // GRID``), equal on every rank because the ranks run the same launches. Every mailbox region a
launch polls is rewritten in that launch, and a rank writes a region in launch ``g + 1`` only after every rank's
CTAs of the row published a later round of launch ``g`` (the candidate area alternates halves by generation).
A poll that waits longer than ``STALL_CYCLES`` traps (a launch-count mismatch between ranks would otherwise hang).
"""

from __future__ import annotations

import os
import threading

import torch

from . import gvr2_main as C

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute import runtime as _crt
from cutlass.utils.smem_allocator import SmemAllocator

WORLD = 4
THREADS = 512
NWARPS = THREADS // 32
GRID = 148  # fixed grid (one CTA per SM, 152 SMs): a launch's CTAs agree on epoch // GRID
MAX_CTAS = 8  # CTAs per row per rank
SRC_MAX = WORLD * MAX_CTAS
ROWS_MAX = 64
TOPK = 2048
BINS = 4096
GROUPS = 128
GROUP_BINS = 32
CAP = 4096  # bucket keys a row may exchange
STASH = 36864  # order keys of a CTA's chunk kept in smem (144 KB); larger chunks re-read the logits
CMP = BINS  # local top-region positions kept (compaction list, in the level-0 histogram's smem)
COMPACT = False
PAGE = 64  # the key split is PAGE-STRIDED: rank r scores the 64-key pages p with p % 4 == r of every row, so the
# recent (hot) keys, where most of a row's top-2048 sits, spread over the 4 ranks (a contiguous quarter put them all on
# the last rank: measured ~2x its candidate traffic and a 4-5 us straggler)  # v8 measured: the compaction pass (~3-4 us on 25K-key chunks) costs more than it saves (~1.4 us)
LEVELS = ((20, 12), (8, 12), (0, 8))  # (shift, digit bits)
STALL_CYCLES = 1 << 35  # ~17 s at 2 GHz: a rank that never arrives (launch-count mismatch) traps instead of hanging
STAMPS = os.environ.get("GLM53_KSEL_STAMPS", "0") == "1"  # diagnostics: CTA 0 phase stamps (%globaltimer)

# mailbox layout (bytes; per rank, identical on every rank)
REC = 8
GREC_LEVEL = ROWS_MAX * SRC_MAX * GROUPS * REC
BREC_LEVEL = ROWS_MAX * SRC_MAX * GROUP_BINS * REC
GREC_OFF = 0
BREC_OFF = GREC_OFF + len(LEVELS) * GREC_LEVEL
SEL_BYTES = TOPK * REC  # per row: 8-byte {global key, gen} records of the keys above the final prefix (+ ties)
BKT_REC = 16  # per bucket key: two 8-byte records {order key, gen} {global key, gen}
CAND_ROW = SEL_BYTES + CAP * BKT_REC
CAND_HALF = ROWS_MAX * CAND_ROW
CAND_OFF = BREC_OFF + len(LEVELS) * BREC_LEVEL
SPM = 128  # sparse level 0: a source publishes at most this many of its top nonzero 12-bit bins
SPM_SHIFT = 7
SP_OFF = CAND_OFF + 2 * CAND_HALF  # the candidate area alternates halves by generation parity
SP_SRC = (1 + SPM) * REC  # per (row, source): a header record, then the bin records
D1_BINS = 256  # dense level 1: the boundary bin's next 8 bits
D1_OFF = SP_OFF + ROWS_MAX * SRC_MAX * SP_SRC
MAILBOX_BYTES = D1_OFF + ROWS_MAX * SRC_MAX * D1_BINS * REC


@dsl_user_op
def _st_b64(addr, v, *, loc=None, ip=None):
    """One 64-bit relaxed .sys store (single-copy atomic)."""
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        asm_string="st.relaxed.sys.global.b64 [$0], $1;",
        constraints="l,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2b64(addr, v0, v1, *, loc=None, ip=None):
    """16 bytes as two 64-bit elements of one vector store (each element single-copy atomic)."""
    llvm.inline_asm(
        res=None,
        operands_=[addr.ir_value(loc=loc, ip=ip), v0.ir_value(loc=loc, ip=ip), v1.ir_value(loc=loc, ip=ip)],
        asm_string="st.relaxed.sys.global.v2.b64 [$0], {$1, $2};",
        constraints="l,l,l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_b64(addr, *, loc=None, ip=None):
    """One 64-bit relaxed .sys load."""
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.relaxed.sys.global.b64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_v2b64(addr, *, loc=None, ip=None):
    """16 bytes as two 64-bit elements (each single-copy atomic)."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64(), T.i64()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v2.b64 {$0, $1}, [$2];",
        "=l,=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int64(llvm.extractvalue(T.i64(), ret, [0])),
        cutlass.Int64(llvm.extractvalue(T.i64(), ret, [1])),
    )


@cute.jit
def _rec(payload, gen):
    """{payload (low word), gen (high word)} packed into one 64-bit record."""
    return (cutlass.Int64(gen) << cutlass.Int64(32)) | cutlass.Int64(cutlass.Uint32(payload))


@cute.jit
def _st_rec(addr, payload, gen):
    _st_b64(addr, _rec(payload, gen))


@dsl_user_op
def _trap(*, loc=None, ip=None):
    llvm.inline_asm(
        res=None, operands_=[], asm_string="trap;", constraints="", has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def _poll(addr, gen):
    """Spin until the record at ``addr`` carries ``gen``; return its payload (trap after STALL_CYCLES)."""
    t0 = C._clock64()
    w = _ld_b64(addr)
    while cutlass.Int32(w >> cutlass.Int64(32)) != gen:
        if C._clock64() - t0 > cutlass.Int64(STALL_CYCLES):
            _trap()
        w = _ld_b64(addr)
    return cutlass.Int32(w & cutlass.Int64(0xFFFFFFFF))


@cute.jit
def _spin(w0, addr, gen):
    """``_poll`` that starts from an already issued load ``w0`` (batched polls)."""
    t0 = C._clock64()
    w = w0
    while cutlass.Int32(w >> cutlass.Int64(32)) != gen:
        if C._clock64() - t0 > cutlass.Int64(STALL_CYCLES):
            _trap()
        w = _ld_b64(addr)
    return cutlass.Int32(w & cutlass.Int64(0xFFFFFFFF))


@cute.jit
def _spin2(w0, w1, addr, gen):
    """``_poll2`` from already issued loads."""
    t0 = C._clock64()
    a = w0
    b = w1
    bad = cutlass.Int32(0)
    if cutlass.Int32(a >> cutlass.Int64(32)) != gen:
        bad = cutlass.Int32(1)
    if cutlass.Int32(b >> cutlass.Int64(32)) != gen:
        bad = cutlass.Int32(1)
    while bad != cutlass.Int32(0):
        if C._clock64() - t0 > cutlass.Int64(STALL_CYCLES):
            _trap()
        a, b = _ld_v2b64(addr)
        bad = cutlass.Int32(0)
        if cutlass.Int32(a >> cutlass.Int64(32)) != gen:
            bad = cutlass.Int32(1)
        if cutlass.Int32(b >> cutlass.Int64(32)) != gen:
            bad = cutlass.Int32(1)
    return cutlass.Int32(a & cutlass.Int64(0xFFFFFFFF)), cutlass.Int32(b & cutlass.Int64(0xFFFFFFFF))


@cute.jit
def _poll2(addr, gen):
    """The 16-byte twin of ``_poll``: both 8-byte halves must carry ``gen``."""
    t0 = C._clock64()
    w0, w1 = _ld_v2b64(addr)
    bad = cutlass.Int32(0)
    if cutlass.Int32(w0 >> cutlass.Int64(32)) != gen:
        bad = cutlass.Int32(1)
    if cutlass.Int32(w1 >> cutlass.Int64(32)) != gen:
        bad = cutlass.Int32(1)
    while bad != cutlass.Int32(0):
        if C._clock64() - t0 > cutlass.Int64(STALL_CYCLES):
            _trap()
        w0, w1 = _ld_v2b64(addr)
        bad = cutlass.Int32(0)
        if cutlass.Int32(w0 >> cutlass.Int64(32)) != gen:
            bad = cutlass.Int32(1)
        if cutlass.Int32(w1 >> cutlass.Int64(32)) != gen:
            bad = cutlass.Int32(1)
    return cutlass.Int32(w0 & cutlass.Int64(0xFFFFFFFF)), cutlass.Int32(w1 & cutlass.Int64(0xFFFFFFFF))


@dsl_user_op
def _ld_s_v4_i32(saddr, *, loc=None, ip=None):
    """ld.shared.v4.u32 at a 16-byte aligned shared byte address."""
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [saddr.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(cutlass.Uint32(llvm.extractvalue(T.i32(), ret, [i])) for i in range(4))


@cute.jit
def _keys4(sn4, sb, x_c0, k4):
    """The 4 order keys at chunk positions 4 k4 .. 4 k4 + 3 (the caller bounds k4 < n4): from the stash for the
    first sn4 float4 units, else re-read from the logits."""
    u0 = cutlass.Uint32(0)
    u1 = cutlass.Uint32(0)
    u2 = cutlass.Uint32(0)
    u3 = cutlass.Uint32(0)
    if k4 < sn4:
        u0, u1, u2, u3 = _ld_s_v4_i32(sb + k4 * cutlass.Int32(16))
    else:
        v4 = C._ld_g_nc_v4_f32(x_c0 + cutlass.Int64(k4) * cutlass.Int64(16))
        u0 = C.fkey(v4[0])
        u1 = C.fkey(v4[1])
        u2 = C.fkey(v4[2])
        u3 = C.fkey(v4[3])
    return u0, u1, u2, u3


@cute.jit
def _gkey(lp, rank):
    """Global key index of this rank's local key ``lp`` (page-strided: local page i is global page 4 i + rank)."""
    return (((lp >> cutlass.Int32(6)) << cutlass.Int32(2)) + rank) * cutlass.Int32(PAGE) + (lp & cutlass.Int32(PAGE - 1))


@cute.jit
def _desc8(h_saddr, tidx, lane, warp, gtot):
    """Thread t owns the 8 bins 4088-8t .. 4095-8t of a 4096-bin smem histogram. Returns their counts (ascending
    bin order), the count and the number of nonzero bins ABOVE them (block-wide, descending bin order), and the
    block totals. One barrier inside; gtot[0:32] is scratch."""
    lo = cutlass.Int32(BINS - 8) - tidx * cutlass.Int32(8)
    a0, a1, a2, a3 = _ld_s_v4_i32(h_saddr + lo * cutlass.Int32(4))
    a4, a5, a6, a7 = _ld_s_v4_i32(h_saddr + (lo + cutlass.Int32(4)) * cutlass.Int32(4))
    av = (cutlass.Int32(a0), cutlass.Int32(a1), cutlass.Int32(a2), cutlass.Int32(a3),
          cutlass.Int32(a4), cutlass.Int32(a5), cutlass.Int32(a6), cutlass.Int32(a7))
    csum = cutlass.Int32(0)
    nz = cutlass.Int32(0)
    for q in cutlass.range_constexpr(8):
        csum = csum + av[q]
        if av[q] != cutlass.Int32(0):
            nz = nz + cutlass.Int32(1)
    ic, iz = C.warp_incl_scan_add2(csum, nz, lane)
    if lane == cutlass.Int32(31):
        gtot[warp] = ic
        gtot[cutlass.Int32(16) + warp] = iz
    cute.arch.barrier()
    tc = cutlass.Int32(0)
    tz = cutlass.Int32(0)
    if lane < cutlass.Int32(NWARPS):
        tc = gtot[lane]
        tz = gtot[cutlass.Int32(16) + lane]
    pc, pz = C.warp_incl_scan_add2(tc, tz, lane)
    wl = warp - cutlass.Int32(1)
    if wl < cutlass.Int32(0):
        wl = cutlass.Int32(0)
    pre_c = cute.arch.shuffle_sync(pc, wl)
    pre_z = cute.arch.shuffle_sync(pz, wl)
    if warp == cutlass.Int32(0):
        pre_c = cutlass.Int32(0)
        pre_z = cutlass.Int32(0)
    tot_c = cute.arch.shuffle_sync(pc, cutlass.Int32(NWARPS - 1))
    tot_z = cute.arch.shuffle_sync(pz, cutlass.Int32(NWARPS - 1))
    return av, lo, csum, pre_c + ic - csum, pre_z + iz - nz, tot_c, tot_z


DBG_SLOTS = 48  # per CTA


@cute.jit
def _stamp(dbg, bid, tidx, slot: cutlass.Constexpr):
    """Diagnostics (GLM53_KSEL_STAMPS=1): every CTA's thread 0 writes %clock64 into dbg[bid * 48 + slot] (a
    %globaltimer read waits behind the thread's outstanding remote stores, so it skews the phases). Slots 47 / 46
    hold %globaltimer at the start / end (cycles -> ns, and the CTAs on one time axis)."""
    if cutlass.const_expr(STAMPS):
        if tidx == cutlass.Int32(0):
            base = bid * cutlass.Int32(DBG_SLOTS)
            if cutlass.const_expr(slot == 0):
                dbg[base + cutlass.Int32(47)] = C._globaltimer_ns()
            dbg[base + cutlass.Int32(slot)] = C._clock64()
            if cutlass.const_expr(slot == 34):
                dbg[base + cutlass.Int32(46)] = C._globaltimer_ns()


class KselKernel:
    """The TP4 key-split exact top-2048 select (module docstring)."""

    def __init__(self):
        self.dyn_bytes = 0

    @cute.kernel
    def kern(
        self,
        logits: cute.Tensor,  # [rows, Wq] f32 (this rank's quarter)
        loc_len: cute.Tensor,  # [rows] i32
        key_base: cute.Tensor,  # [rows] i32: global key of local column 0
        ctx_len: cute.Tensor,  # [rows] i32: the row's global length
        out: cute.Tensor,  # [rows, TOPK] i32
        peers: cute.Tensor,  # [WORLD] i64 mailbox bases
        epoch: cute.Tensor,  # [1] i64 (this rank's launch counter)
        rank: cutlass.Int32,
        rows: cutlass.Int32,
        wq: cutlass.Int32,  # logits row stride (elements)
        dbg: cute.Tensor,  # [64] i64 phase stamps of CTA 0 (diagnostics)
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        _stamp(dbg, bid, tidx, 0)
        lane = tidx & cutlass.Int32(31)
        warp = tidx >> cutlass.Int32(5)

        smem = SmemAllocator()
        hist = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((BINS,), order=(0,)), byte_alignment=128)
        gsrc = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((SRC_MAX * GROUPS,), order=(0,)),
                                    byte_alignment=16)
        gtot = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((GROUPS,), order=(0,)), byte_alignment=16)
        bsrc = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((SRC_MAX * GROUP_BINS,), order=(0,)),
                                    byte_alignment=16)
        s_above = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((SRC_MAX,), order=(0,)),
                                       byte_alignment=16)
        s_in = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((SRC_MAX,), order=(0,)), byte_alignment=16)
        bkeys = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((CAP,), order=(0,)), byte_alignment=16)
        bidx = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((CAP,), order=(0,)), byte_alignment=16)
        scal = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((48,), order=(0,)), byte_alignment=16)
        sp_hdr = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((SRC_MAX,), order=(0,)),
                                      byte_alignment=16)
        stash = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((STASH,), order=(0,)),
                                     byte_alignment=16)
        hb = C._smem_addr_reg(hist.iterator.toint())
        sb = C._smem_addr_reg(stash.iterator.toint())
        kbb = C._smem_addr_reg(bkeys.iterator.toint())

        # ---- launch generation: issued first, published after the first scan ----
        old = cutlass.Int64(0)
        if tidx == cutlass.Int32(0):
            pe = cute.make_ptr(cutlass.Int64, epoch.iterator.toint(), cute.AddressSpace.gmem, assumed_align=8)
            old = C.atomic_add_u64_gpu(pe, cutlass.Int64(1))

        # ---- CTAs per row in proportion to its length (warp 0; the same plan on every rank: it reads ctx_len only) ----
        if warp == cutlass.Int32(0):
            r1_ = lane + cutlass.Int32(32)
            w0 = cutlass.Int32(0)
            w1 = cutlass.Int32(0)
            if lane < rows:
                cc = ctx_len[lane]
                if cc > cutlass.Int32(TOPK):
                    w0 = cc
            if r1_ < rows:
                cc = ctx_len[r1_]
                if cc > cutlass.Int32(TOPK):
                    w1 = cc
            l01 = cutlass.Int32(0)
            if w0 > cutlass.Int32(0):
                l01 = l01 + cutlass.Int32(1)
            if w1 > cutlass.Int32(0):
                l01 = l01 + cutlass.Int32(1)
            nlong = C.warp_add_i32(l01)
            wsum = C.warp_add_i32(w0 + w1)
            avail = cutlass.Int64(cutlass.Int32(GRID) - nlong)
            n0 = cutlass.Int32(0)
            n1 = cutlass.Int32(0)
            if w0 > cutlass.Int32(0):
                n0 = cutlass.Int32(avail * cutlass.Int64(w0) // cutlass.Int64(wsum)) + cutlass.Int32(1)
                if n0 > cutlass.Int32(MAX_CTAS):
                    n0 = cutlass.Int32(MAX_CTAS)
            if w1 > cutlass.Int32(0):
                n1 = cutlass.Int32(avail * cutlass.Int64(w1) // cutlass.Int64(wsum)) + cutlass.Int32(1)
                if n1 > cutlass.Int32(MAX_CTAS):
                    n1 = cutlass.Int32(MAX_CTAS)
            inc0 = C.warp_incl_scan_add(n0, lane)
            inc1 = C.warp_incl_scan_add(n1, lane)
            tot0 = cute.arch.shuffle_sync(inc0, cutlass.Int32(31))
            tot1 = cute.arch.shuffle_sync(inc1, cutlass.Int32(31))
            s0 = inc0 - n0
            s1 = tot0 + inc1 - n1
            if n0 > cutlass.Int32(0):
                if bid >= s0:
                    if bid < s0 + n0:
                        scal[25] = lane
                        scal[26] = bid - s0
                        scal[27] = n0
            if n1 > cutlass.Int32(0):
                if bid >= s1:
                    if bid < s1 + n1:
                        scal[25] = r1_
                        scal[26] = bid - s1
                        scal[27] = n1
            if lane == cutlass.Int32(0):
                if bid >= tot0 + tot1:
                    scal[25] = cutlass.Int32(-1)  # idle CTA
        cute.arch.barrier()
        row = scal[25]
        part = scal[26]
        nct = scal[27]
        if cutlass.const_expr(STAMPS):
            if tidx == cutlass.Int32(0):
                dbg[bid * cutlass.Int32(DBG_SLOTS) + cutlass.Int32(45)] = cutlass.Int64((row << cutlass.Int32(16)) | (part << cutlass.Int32(8)) | nct)
        long_row = cutlass.Int32(0)
        if row >= cutlass.Int32(0):
            long_row = cutlass.Int32(1)
        n_loc = cutlass.Int32(0)
        kbase_row = cutlass.Int32(0)
        if long_row != cutlass.Int32(0):
            n_loc = loc_len[row]
            kbase_row = key_base[row]

        # ---- short rows (ctx <= 2048): identity + -1, by CTA `row` (no exchange; every rank writes its own copy) ----
        if bid < rows:
            cs = ctx_len[bid]
            if cs <= cutlass.Int32(TOPK):
                j = tidx
                while j < cutlass.Int32(TOPK):
                    v = cutlass.Int32(-1)
                    if j < cs:
                        v = j
                    out[bid, j] = v
                    j = j + cutlass.Int32(THREADS)

        if long_row != cutlass.Int32(0):
            nsrc = nct * cutlass.Int32(WORLD)
            src = rank * nct + part
            mbase = peers[rank]
            n = n_loc
            chunk = ((n + nct - cutlass.Int32(1)) // nct + cutlass.Int32(3)) & cutlass.Int32(-4)
            c0 = part * chunk
            if c0 > n:
                c0 = n
            c1 = c0 + chunk
            if c1 > n:
                c1 = n
            cnt = c1 - c0
            n4 = cnt >> cutlass.Int32(2)
            use_stash = cutlass.Int32(0)  # the whole chunk is stashed (compaction positions need it)
            if cnt <= cutlass.Int32(STASH):
                use_stash = cutlass.Int32(1)
            # keys [0, sn) are stashed: an oversized chunk keeps its first STASH keys in smem and re-reads only the rest
            sn = cnt
            if sn > cutlass.Int32(STASH):
                sn = cutlass.Int32(STASH)
            sn4 = sn >> cutlass.Int32(2)
            x_row = logits.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(wq) * cutlass.Int64(4)
            x_c0 = x_row + cutlass.Int64(c0) * cutlass.Int64(4)
            if tidx < cutlass.Int32(SRC_MAX):
                s_above[tidx] = cutlass.Int32(0)
            j = tidx
            while j < cutlass.Int32(BINS):
                hist[j] = cutlass.Int32(0)
                j = j + cutlass.Int32(THREADS)
            if tidx == cutlass.Int32(0):
                scal[6] = cutlass.Int32(TOPK)  # need
                scal[7] = cutlass.Int32(0)  # prefix
                scal[8] = cutlass.Int32(0)  # resolved bits
                scal[13] = cutlass.Int32(0)  # done (bucket small / fully resolved)
                scal[24] = cutlass.Int32(0)  # level 0 resolved by the sparse hop
                scal[37] = cutlass.Int32(-1)  # local boundary bin b_s (unknown)
            cute.arch.barrier()
            _stamp(dbg, bid, tidx, 1)

            # ---- level-0 scan: vectorized loads, keys into the stash, top-12-bit histogram ----
            i = tidx
            # four float4 loads in flight per thread (the chunk is L2-resident, so the scan is latency-bound)
            while i + cutlass.Int32(3 * THREADS) < n4:
                vs = [C._ld_g_nc_v4_f32(x_c0 + cutlass.Int64(i + cutlass.Int32(uu * THREADS)) * cutlass.Int64(16))
                      for uu in range(4)]
                for uu in cutlass.range_constexpr(4):
                    iu = i + cutlass.Int32(uu * THREADS)
                    for q in cutlass.range_constexpr(4):
                        u = C.fkey(vs[uu][q])
                        if iu < sn4:
                            stash[iu * cutlass.Int32(4) + cutlass.Int32(q)] = cutlass.Int32(u)
                        C._red_shared_add1(hb + (cutlass.Int32(u >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                i = i + cutlass.Int32(4 * THREADS)
            while i < n4:
                v4 = C._ld_g_nc_v4_f32(x_c0 + cutlass.Int64(i) * cutlass.Int64(16))
                for q in cutlass.range_constexpr(4):
                    u = C.fkey(v4[q])
                    if i < sn4:
                        stash[i * cutlass.Int32(4) + cutlass.Int32(q)] = cutlass.Int32(u)
                    C._red_shared_add1(hb + (cutlass.Int32(u >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                i = i + cutlass.Int32(THREADS)
            k = n4 * cutlass.Int32(4) + tidx
            while k < cnt:
                u = C.fkey(C.ldg_f32(x_c0, k))
                if k < sn:
                    stash[k] = cutlass.Int32(u)
                C._red_shared_add1(hb + (cutlass.Int32(u >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                k = k + cutlass.Int32(THREADS)
            if tidx == cutlass.Int32(0):
                scal[0] = cutlass.Int32(old // cutlass.Int64(GRID)) + cutlass.Int32(1)
            cute.arch.barrier()
            gen = scal[0]
            _stamp(dbg, bid, tidx, 2)

            # ---- level 0 in one hop: every source publishes its top nonzero bins, down to its local 2048th key ----
            av, lo, csum, cab, zab, tot_c, tot_z = _desc8(hb, tidx, lane, warp, gtot)
            spo = cutlass.Int64(SP_OFF) + (cutlass.Int64(row) * cutlass.Int64(SRC_MAX) + cutlass.Int64(src)) * cutlass.Int64(SP_SRC)
            pos = zab
            cum = cab
            for q in cutlass.range_constexpr(8):
                c_ = av[7 - q]
                b_ = lo + cutlass.Int32(7 - q)
                if c_ != cutlass.Int32(0):
                    if pos < cutlass.Int32(SPM):
                        if cum < cutlass.Int32(TOPK):
                            w_ = _rec(cutlass.Int32((cutlass.Uint32(b_) << cutlass.Uint32(20)) | cutlass.Uint32(c_)), gen)
                            for qq in cutlass.range_constexpr(WORLD):
                                _st_b64(peers[qq] + spo + cutlass.Int64(pos + cutlass.Int32(1)) * cutlass.Int64(REC), w_)
                            last = cutlass.Int32(0)
                            comp = cutlass.Int32(0)
                            kf = b_
                            if cum + c_ >= cutlass.Int32(TOPK):
                                last = cutlass.Int32(1)
                                comp = cutlass.Int32(1)
                                scal[37] = b_  # local boundary bin: every candidate of this source is in a bin >= it
                                scal[38] = cum + c_  # keys in bins >= b_s
                            else:
                                if pos == tot_z - cutlass.Int32(1):
                                    last = cutlass.Int32(1)
                                    comp = cutlass.Int32(1)
                                    kf = cutlass.Int32(0)
                            if pos == cutlass.Int32(SPM - 1):
                                last = cutlass.Int32(1)
                            if last != cutlass.Int32(0):
                                hd = (cutlass.Uint32(comp) << cutlass.Uint32(31)) | (cutlass.Uint32(pos + cutlass.Int32(1)) << cutlass.Uint32(16)) | cutlass.Uint32(kf)
                                w2_ = _rec(cutlass.Int32(hd), gen)
                                for qq in cutlass.range_constexpr(WORLD):
                                    _st_b64(peers[qq] + spo, w2_)
                    pos = pos + cutlass.Int32(1)
                    cum = cum + c_
            if tot_z == cutlass.Int32(0):
                if tidx == cutlass.Int32(0):
                    w2_ = _rec(cutlass.Int32(cutlass.Uint32(1) << cutlass.Uint32(31)), gen)
                    for qq in cutlass.range_constexpr(WORLD):
                        _st_b64(peers[qq] + spo, w2_)
            if tot_c < cutlass.Int32(TOPK):
                if tidx == cutlass.Int32(0):
                    scal[37] = cutlass.Int32(0)
                    scal[38] = tot_c
            if tidx == cutlass.Int32(0):
                scal[39] = cutlass.Int32(-1)  # no compaction list (read after later barriers)
            if cutlass.const_expr(COMPACT):
                cute.arch.barrier()
                # ---- while the hop is in flight: compact this source's local top region (positions of the keys in
                # bins >= b_s, a superset of its candidates since b* >= max_s b_s) into the level-0 histogram's smem ----
                bs_ = scal[37]
                if tidx == cutlass.Int32(0):
                    if use_stash != cutlass.Int32(0):
                        if bs_ >= cutlass.Int32(0):
                            if scal[38] <= cutlass.Int32(CMP):
                                scal[39] = cutlass.Int32(0)
                cute.arch.barrier()
            if cutlass.const_expr(COMPACT):
                if scal[39] >= cutlass.Int32(0):
                    ubs = cutlass.Uint32(bs_)
                    k4 = tidx
                    nst2 = (n4 + cutlass.Int32(THREADS - 1)) // cutlass.Int32(THREADS)
                    st2 = cutlass.Int32(0)
                    while st2 < nst2 + cutlass.Int32(1):
                        k4 = st2 * cutlass.Int32(THREADS) + tidx
                        m0 = cutlass.Int32(0)
                        m1 = cutlass.Int32(0)
                        m2 = cutlass.Int32(0)
                        m3 = cutlass.Int32(0)
                        kf_ = k4 * cutlass.Int32(4)
                        if st2 < nst2:
                            if k4 < n4:
                                v0_, v1_, v2_, v3_ = _ld_s_v4_i32(sb + k4 * cutlass.Int32(16))
                                if (v0_ >> cutlass.Uint32(20)) >= ubs:
                                    m0 = cutlass.Int32(1)
                                if (v1_ >> cutlass.Uint32(20)) >= ubs:
                                    m1 = cutlass.Int32(1)
                                if (v2_ >> cutlass.Uint32(20)) >= ubs:
                                    m2 = cutlass.Int32(1)
                                if (v3_ >> cutlass.Uint32(20)) >= ubs:
                                    m3 = cutlass.Int32(1)
                        else:
                            kf_ = n4 * cutlass.Int32(4) + tidx
                            if kf_ < cnt:
                                if (cutlass.Uint32(stash[kf_]) >> cutlass.Uint32(20)) >= ubs:
                                    m0 = cutlass.Int32(1)
                        nm2 = m0 + m1 + m2 + m3
                        if C.ballot(nm2 != cutlass.Int32(0)) != cutlass.Int32(0):
                            inc2 = C.warp_incl_scan_add(nm2, lane)
                            wb2 = cutlass.Int32(0)
                            if lane == cutlass.Int32(31):
                                if inc2 != cutlass.Int32(0):
                                    wb2 = C.atomic_add_cta(scal.iterator + 39, inc2)
                            wb2 = cute.arch.shuffle_sync(wb2, cutlass.Int32(31))
                            p2 = wb2 + inc2 - nm2
                            if m0 != cutlass.Int32(0):
                                hist[p2] = kf_
                                p2 = p2 + cutlass.Int32(1)
                            if m1 != cutlass.Int32(0):
                                hist[p2] = kf_ + cutlass.Int32(1)
                                p2 = p2 + cutlass.Int32(1)
                            if m2 != cutlass.Int32(0):
                                hist[p2] = kf_ + cutlass.Int32(2)
                                p2 = p2 + cutlass.Int32(1)
                            if m3 != cutlass.Int32(0):
                                hist[p2] = kf_ + cutlass.Int32(3)
                        st2 = st2 + cutlass.Int32(1)
            _stamp(dbg, bid, tidx, 9)
            # headers of every source of the row, then their bin records (this rank's mailbox)
            sprow = cutlass.Int64(SP_OFF) + cutlass.Int64(row) * cutlass.Int64(SRC_MAX) * cutlass.Int64(SP_SRC)
            if tidx < nsrc:
                sp_hdr[tidx] = _poll(mbase + sprow + cutlass.Int64(tidx) * cutlass.Int64(SP_SRC), gen)
            cute.arch.barrier()
            # batched: every try issues all of this thread's slots at once (one round trip), stores the ones landed
            miss_ = cutlass.Int32(1)
            t0p = C._clock64()
            while miss_ != cutlass.Int32(0):
                miss_ = cutlass.Int32(0)
                for u in cutlass.range_constexpr(SRC_MAX * SPM // THREADS):
                    j_ = tidx + cutlass.Int32(u * THREADS)
                    if j_ < nsrc * cutlass.Int32(SPM):
                        sj = j_ >> cutlass.Int32(SPM_SHIFT)
                        ij = j_ & cutlass.Int32(SPM - 1)
                        if ij < ((sp_hdr[sj] >> cutlass.Int32(16)) & cutlass.Int32(0xFF)):
                            w_ = _ld_b64(mbase + sprow + cutlass.Int64(sj) * cutlass.Int64(SP_SRC) + cutlass.Int64(ij + cutlass.Int32(1)) * cutlass.Int64(REC))
                            if cutlass.Int32(w_ >> cutlass.Int64(32)) == gen:
                                gsrc[j_] = cutlass.Int32(w_ & cutlass.Int64(0xFFFFFFFF))
                            else:
                                miss_ = miss_ + cutlass.Int32(1)
                        else:
                            gsrc[j_] = cutlass.Int32(0)
                if C._clock64() - t0p > cutlass.Int64(STALL_CYCLES):
                    _trap()
            if warp == cutlass.Int32(0):
                kf2 = cutlass.Uint32(0)
                if lane < nsrc:
                    kf2 = cutlass.Uint32(sp_hdr[lane] & cutlass.Int32(0xFFF))
                bmax = C.warp_max_u32(kf2)
                if lane == cutlass.Int32(0):
                    scal[28] = cutlass.Int32(bmax)
            j = tidx
            while j < cutlass.Int32(BINS):
                bkeys[j] = cutlass.Int32(0)
                j = j + cutlass.Int32(THREADS)
            cute.arch.barrier()
            _stamp(dbg, bid, tidx, 7)
            # the merged histogram over the bins >= B (every source's counts there are known)
            bB = scal[28]
            j = tidx
            while j < nsrc * cutlass.Int32(SPM):
                e_ = gsrc[j]
                c_ = e_ & cutlass.Int32(0xFFFFF)
                if c_ != cutlass.Int32(0):
                    b_ = cutlass.Int32(cutlass.Uint32(e_) >> cutlass.Uint32(20))
                    if b_ >= bB:
                        C.atomic_add_cta(bkeys.iterator + b_, c_)
                j = j + cutlass.Int32(THREADS)
            cute.arch.barrier()
            av, lo, csum, cab, zab, tot_c, tot_z = _desc8(kbb, tidx, lane, warp, gtot)
            if tot_c >= cutlass.Int32(TOPK):
                if cab < cutlass.Int32(TOPK):
                    if cab + csum >= cutlass.Int32(TOPK):
                        run_ = cab
                        bst = cutlass.Int32(-1)
                        for q in cutlass.range_constexpr(8):
                            c_ = av[7 - q]
                            if bst < cutlass.Int32(0):
                                if run_ + c_ >= cutlass.Int32(TOPK):
                                    bst = lo + cutlass.Int32(7 - q)
                                    scal[29] = bst
                                    scal[30] = run_  # global count above b*
                                    scal[31] = c_  # global count in b* (the bucket)
                                else:
                                    run_ = run_ + c_
            cute.arch.barrier()
            if tot_c >= cutlass.Int32(TOPK):
                bst = scal[29]
                sw = warp
                while sw < nsrc:
                    a_ = cutlass.Int32(0)
                    i_ = cutlass.Int32(0)
                    for h_ in cutlass.range_constexpr(SPM // 32):
                        e_ = gsrc[sw * cutlass.Int32(SPM) + lane + cutlass.Int32(32 * h_)]
                        c_ = e_ & cutlass.Int32(0xFFFFF)
                        b_ = cutlass.Int32(cutlass.Uint32(e_) >> cutlass.Uint32(20))
                        if c_ != cutlass.Int32(0):
                            if b_ > bst:
                                a_ = a_ + c_
                            if b_ == bst:
                                i_ = i_ + c_
                    a_ = C.warp_add_i32(a_)
                    i_ = C.warp_add_i32(i_)
                    if lane == cutlass.Int32(0):
                        s_above[sw] = a_
                        s_in[sw] = i_
                    sw = sw + cutlass.Int32(NWARPS)
                if tidx == cutlass.Int32(0):
                    scal[6] = cutlass.Int32(TOPK) - scal[30]
                    scal[7] = bst
                    scal[8] = cutlass.Int32(12)
                    scal[5] = scal[31]
                    if scal[31] <= cutlass.Int32(CAP):
                        scal[13] = cutlass.Int32(1)
                    scal[24] = cutlass.Int32(1)
            cute.arch.barrier()
            _stamp(dbg, bid, tidx, 8)

            # ---- dense level 1, one hop: a boundary bin holding more than CAP keys is split by its next 8 bits ----
            if scal[24] != cutlass.Int32(0):
                if scal[5] > cutlass.Int32(CAP):
                    bst0 = cutlass.Uint32(scal[7])
                    needd = scal[6]
                    j = tidx
                    while j < cutlass.Int32(D1_BINS):
                        bsrc[j] = cutlass.Int32(0)
                        j = j + cutlass.Int32(THREADS)
                    cute.arch.barrier()
                    bsb = C._smem_addr_reg(bsrc.iterator.toint())
                    ncomp1 = scal[39]
                    if ncomp1 >= cutlass.Int32(0):
                        j = tidx
                        while j < ncomp1:
                            ku = cutlass.Uint32(stash[hist[j]])
                            if (ku >> cutlass.Uint32(20)) == bst0:
                                C._red_shared_add1(bsb + (cutlass.Int32((ku >> cutlass.Uint32(12)) & cutlass.Uint32(255)) << cutlass.Int32(2)))
                            j = j + cutlass.Int32(THREADS)
                    else:
                        k4 = tidx
                        while k4 < n4:
                            u0, u1, u2, u3 = _keys4(sn4, sb, x_c0, k4)
                            for q in cutlass.range_constexpr(4):
                                uq = u0
                                if cutlass.const_expr(q == 1):
                                    uq = u1
                                if cutlass.const_expr(q == 2):
                                    uq = u2
                                if cutlass.const_expr(q == 3):
                                    uq = u3
                                if (uq >> cutlass.Uint32(20)) == bst0:
                                    C._red_shared_add1(bsb + (cutlass.Int32((uq >> cutlass.Uint32(12)) & cutlass.Uint32(255)) << cutlass.Int32(2)))
                            k4 = k4 + cutlass.Int32(THREADS)
                        k = n4 * cutlass.Int32(4) + tidx
                        while k < cnt:
                            u = cutlass.Uint32(0)
                            if k < sn:
                                u = cutlass.Uint32(stash[k])
                            else:
                                u = C.fkey(C.ldg_f32(x_c0, k))
                            if (u >> cutlass.Uint32(20)) == bst0:
                                C._red_shared_add1(bsb + (cutlass.Int32((u >> cutlass.Uint32(12)) & cutlass.Uint32(255)) << cutlass.Int32(2)))
                            k = k + cutlass.Int32(THREADS)
                    cute.arch.barrier()
                    d1row = cutlass.Int64(D1_OFF) + cutlass.Int64(row) * cutlass.Int64(SRC_MAX * D1_BINS * REC)
                    if tidx < cutlass.Int32(D1_BINS):
                        w_ = _rec(bsrc[tidx], gen)
                        for qq in cutlass.range_constexpr(WORLD):
                            _st_b64(peers[qq] + d1row + cutlass.Int64(src * cutlass.Int32(D1_BINS) + tidx) * cutlass.Int64(REC), w_)
                    # global sub-bin totals (thread t < 256: sub-bin t over the row's sources; batched loads)
                    if tidx < cutlass.Int32(D1_BINS):
                        tot1 = cutlass.Int32(0)
                        miss_ = cutlass.Int32(1)
                        t0p = C._clock64()
                        while miss_ != cutlass.Int32(0):
                            miss_ = cutlass.Int32(0)
                            acc_ = cutlass.Int32(0)
                            for s_ in cutlass.range_constexpr(SRC_MAX):
                                if cutlass.Int32(s_) < nsrc:
                                    w_ = _ld_b64(mbase + d1row + cutlass.Int64(s_ * D1_BINS + tidx) * cutlass.Int64(REC))
                                    if cutlass.Int32(w_ >> cutlass.Int64(32)) == gen:
                                        acc_ = acc_ + cutlass.Int32(w_ & cutlass.Int64(0xFFFFFFFF))
                                    else:
                                        miss_ = miss_ + cutlass.Int32(1)
                            tot1 = acc_
                            if C._clock64() - t0p > cutlass.Int64(STALL_CYCLES):
                                _trap()
                        bsrc[D1_BINS + tidx] = tot1
                    cute.arch.barrier()
                    # b1*: the highest sub-bin whose suffix count reaches need (warp 0, 8 sub-bins a lane, descending)
                    if warp == cutlass.Int32(0):
                        s8 = cutlass.Int32(0)
                        for q in cutlass.range_constexpr(8):
                            s8 = s8 + bsrc[D1_BINS + 255 - lane * 8 - q]
                        incl = C.warp_incl_scan_add(s8, lane)
                        before = incl - s8
                        if before < needd:
                            if incl >= needd:
                                run_ = before
                                b1f = cutlass.Int32(-1)
                                for q in cutlass.range_constexpr(8):
                                    dq = cutlass.Int32(255) - lane * cutlass.Int32(8) - cutlass.Int32(q)
                                    cq = bsrc[D1_BINS + dq]
                                    if b1f < cutlass.Int32(0):
                                        if run_ + cq >= needd:
                                            b1f = dq
                                            scal[44] = dq
                                            scal[45] = run_
                                            scal[46] = cq
                                        else:
                                            run_ = run_ + cq
                    cute.arch.barrier()
                    b1 = scal[44]
                    in1 = scal[46]
                    if in1 <= cutlass.Int32(CAP):
                        # commit: every source's counts above / in the sub-bin (its records, already valid here)
                        sw = warp
                        while sw < nsrc:
                            a_ = cutlass.Int32(0)
                            i_ = cutlass.Int32(0)
                            for q in cutlass.range_constexpr(8):
                                dq = lane * cutlass.Int32(8) + cutlass.Int32(q)
                                cq = cutlass.Int32(_ld_b64(mbase + d1row + cutlass.Int64(sw * cutlass.Int32(D1_BINS) + dq) * cutlass.Int64(REC)) & cutlass.Int64(0xFFFFFFFF))
                                if dq > b1:
                                    a_ = a_ + cq
                                if dq == b1:
                                    i_ = i_ + cq
                            a_ = C.warp_add_i32(a_)
                            i_ = C.warp_add_i32(i_)
                            if lane == cutlass.Int32(0):
                                s_above[sw] = s_above[sw] + a_
                                s_in[sw] = i_
                            sw = sw + cutlass.Int32(NWARPS)
                        if tidx == cutlass.Int32(0):
                            scal[6] = needd - scal[45]
                            scal[7] = cutlass.Int32((bst0 << cutlass.Uint32(8)) | cutlass.Uint32(b1))
                            scal[8] = cutlass.Int32(20)
                            scal[5] = in1
                            scal[13] = cutlass.Int32(1)
                    cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 10)

            for lv in cutlass.range_constexpr(len(LEVELS)):
                shift, dbits = LEVELS[lv]
                nb = 1 << dbits
                ng = nb // GROUP_BINS
                go = cutlass.Int32(0)
                if scal[13] == cutlass.Int32(0):
                    go = cutlass.Int32(1)
                if cutlass.const_expr(lv == 0):
                    if scal[24] != cutlass.Int32(0):
                        go = cutlass.Int32(0)
                if go != cutlass.Int32(0):
                    prefix = scal[7]
                    plen = scal[8]
                    if cutlass.const_expr(lv == 0):
                        j = tidx
                        while j < cutlass.Int32(BINS):
                            hist[j] = cutlass.Int32(0)
                            j = j + cutlass.Int32(THREADS)
                        cute.arch.barrier()
                        k4 = tidx
                        while k4 < n4:
                            u0, u1, u2, u3 = _keys4(sn4, sb, x_c0, k4)
                            C._red_shared_add1(hb + (cutlass.Int32(u0 >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                            C._red_shared_add1(hb + (cutlass.Int32(u1 >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                            C._red_shared_add1(hb + (cutlass.Int32(u2 >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                            C._red_shared_add1(hb + (cutlass.Int32(u3 >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                            k4 = k4 + cutlass.Int32(THREADS)
                        k = n4 * cutlass.Int32(4) + tidx
                        while k < cnt:
                            u = cutlass.Uint32(0)
                            if k < sn:
                                u = cutlass.Uint32(stash[k])
                            else:
                                u = C.fkey(C.ldg_f32(x_c0, k))
                            C._red_shared_add1(hb + (cutlass.Int32(u >> cutlass.Uint32(20)) << cutlass.Int32(2)))
                            k = k + cutlass.Int32(THREADS)
                        cute.arch.barrier()
                    if cutlass.const_expr(lv > 0):
                        # histogram of this level's digit over the keys matching the prefix
                        j = tidx
                        while j < cutlass.Int32(nb):
                            hist[j] = cutlass.Int32(0)
                            j = j + cutlass.Int32(THREADS)
                        cute.arch.barrier()
                        # 4 keys per thread per step (stash: one 16-byte smem load; else a float4 load), then the tail
                        k4 = tidx
                        while k4 < n4:
                            u0, u1, u2, u3 = _keys4(sn4, sb, x_c0, k4)
                            for q in cutlass.range_constexpr(4):
                                uq = u0
                                if cutlass.const_expr(q == 1):
                                    uq = u1
                                if cutlass.const_expr(q == 2):
                                    uq = u2
                                if cutlass.const_expr(q == 3):
                                    uq = u3
                                if cutlass.Int32(uq >> cutlass.Uint32(shift + dbits)) == prefix:
                                    d = cutlass.Int32((uq >> cutlass.Uint32(shift)) & cutlass.Uint32(nb - 1))
                                    C._red_shared_add1(hb + (d << cutlass.Int32(2)))
                            k4 = k4 + cutlass.Int32(THREADS)
                        k = n4 * cutlass.Int32(4) + tidx
                        while k < cnt:
                            u = cutlass.Uint32(0)
                            if k < sn:
                                u = cutlass.Uint32(stash[k])
                            else:
                                u = C.fkey(C.ldg_f32(x_c0, k))
                            if cutlass.Int32(u >> cutlass.Uint32(shift + dbits)) == prefix:
                                d = cutlass.Int32((u >> cutlass.Uint32(shift)) & cutlass.Uint32(nb - 1))
                                C._red_shared_add1(hb + (d << cutlass.Int32(2)))
                            k = k + cutlass.Int32(THREADS)
                        cute.arch.barrier()
                    # ---- hop A: group sums to every rank ----
                    if tidx < cutlass.Int32(ng):
                        gs = cutlass.Int32(0)
                        for b in cutlass.range_constexpr(GROUP_BINS):
                            gs = gs + hist[tidx * cutlass.Int32(GROUP_BINS) + cutlass.Int32(b)]
                        off = cutlass.Int64(GREC_OFF + lv * GREC_LEVEL) + (
                            cutlass.Int64(row) * cutlass.Int64(SRC_MAX * GROUPS)
                            + cutlass.Int64(src) * cutlass.Int64(GROUPS)
                            + cutlass.Int64(tidx)
                        ) * cutlass.Int64(REC)
                        for q in cutlass.range_constexpr(WORLD):
                            _st_rec(peers[q] + off, gs, gen)
                    # poll every source's group sums (this rank's mailbox)
                    j = tidx
                    while j < nsrc * cutlass.Int32(ng):
                        sj = j // cutlass.Int32(ng)
                        gj = j - sj * cutlass.Int32(ng)
                        off2 = cutlass.Int64(GREC_OFF + lv * GREC_LEVEL) + (
                            cutlass.Int64(row) * cutlass.Int64(SRC_MAX * GROUPS)
                            + cutlass.Int64(sj) * cutlass.Int64(GROUPS)
                            + cutlass.Int64(gj)
                        ) * cutlass.Int64(REC)
                        gsrc[sj * cutlass.Int32(GROUPS) + gj] = _poll(mbase + off2, gen)
                        j = j + cutlass.Int32(THREADS)
                    cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 3 + lv * 8)
                    # group totals: warp w sums groups w, w + 16, ...; lanes over sources
                    gq = warp
                    while gq < cutlass.Int32(ng):
                        tv = cutlass.Int32(0)
                        if lane < nsrc:
                            tv = gsrc[lane * cutlass.Int32(GROUPS) + gq]
                        tv = C.warp_add_i32(tv)
                        if lane == cutlass.Int32(0):
                            gtot[gq] = tv
                        gq = gq + cutlass.Int32(NWARPS)
                    cute.arch.barrier()
                    # boundary group (warp 0): highest g with sum_{g' >= g} >= need
                    need = scal[6]
                    if warp == cutlass.Int32(0):
                        per = (ng + 31) // 32
                        part_sum = cutlass.Int32(0)
                        for jj in cutlass.range_constexpr(per):
                            gidx = cutlass.Int32(ng - 1) - (lane * cutlass.Int32(per) + cutlass.Int32(jj))
                            if gidx >= cutlass.Int32(0):
                                part_sum = part_sum + gtot[gidx]
                        incl = C.warp_incl_scan_add(part_sum, lane)
                        before = incl - part_sum
                        hit = cutlass.Int32(0)
                        if before < need:
                            if incl >= need:
                                hit = cutlass.Int32(1)
                        if hit != cutlass.Int32(0):
                            run_ = before
                            gb = cutlass.Int32(-1)
                            for jj in cutlass.range_constexpr(per):
                                gidx = cutlass.Int32(ng - 1) - (lane * cutlass.Int32(per) + cutlass.Int32(jj))
                                if gidx >= cutlass.Int32(0):
                                    if gb < cutlass.Int32(0):
                                        if run_ + gtot[gidx] >= need:
                                            gb = gidx
                                        else:
                                            run_ = run_ + gtot[gidx]
                            scal[1] = gb
                            scal[2] = run_  # global count in groups above gb
                    cute.arch.barrier()
                    gb = scal[1]
                    # ---- hop B: this source's 32 bins of the boundary group ----
                    if tidx < cutlass.Int32(GROUP_BINS):
                        off3 = cutlass.Int64(BREC_OFF + lv * BREC_LEVEL) + (
                            cutlass.Int64(row) * cutlass.Int64(SRC_MAX * GROUP_BINS)
                            + cutlass.Int64(src) * cutlass.Int64(GROUP_BINS)
                            + cutlass.Int64(tidx)
                        ) * cutlass.Int64(REC)
                        hv = hist[gb * cutlass.Int32(GROUP_BINS) + tidx]
                        for q in cutlass.range_constexpr(WORLD):
                            _st_rec(peers[q] + off3, hv, gen)
                    j = tidx
                    while j < nsrc * cutlass.Int32(GROUP_BINS):
                        sj = j // cutlass.Int32(GROUP_BINS)
                        bj = j - sj * cutlass.Int32(GROUP_BINS)
                        off4 = cutlass.Int64(BREC_OFF + lv * BREC_LEVEL) + (
                            cutlass.Int64(row) * cutlass.Int64(SRC_MAX * GROUP_BINS)
                            + cutlass.Int64(sj) * cutlass.Int64(GROUP_BINS)
                            + cutlass.Int64(bj)
                        ) * cutlass.Int64(REC)
                        bsrc[sj * cutlass.Int32(GROUP_BINS) + bj] = _poll(mbase + off4, gen)
                        j = j + cutlass.Int32(THREADS)
                    cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 4 + lv * 8)
                    # boundary bin (warp 0): lane = bin; totals over sources
                    if warp == cutlass.Int32(0):
                        bt_ = cutlass.Int32(0)
                        s3 = cutlass.Int32(0)
                        while s3 < nsrc:
                            bt_ = bt_ + bsrc[s3 * cutlass.Int32(GROUP_BINS) + lane]
                            s3 = s3 + cutlass.Int32(1)
                        suf = C.warp_suffix_scan_add(bt_, lane)  # sum over bins >= lane
                        above_g = scal[2]
                        hit2 = cutlass.Int32(0)
                        if above_g + suf - bt_ < need:
                            if above_g + suf >= need:
                                hit2 = cutlass.Int32(1)
                        if hit2 != cutlass.Int32(0):
                            scal[3] = lane  # boundary bin
                            scal[4] = above_g + suf - bt_  # global count above the boundary digit
                            scal[5] = bt_  # global count in the boundary digit (the bucket)
                    cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 5 + lv * 8)
                    jb = scal[3]
                    # per source (a warp each): keys above the boundary digit at this level, keys in it
                    sw = warp
                    while sw < nsrc:
                        a_ = cutlass.Int32(0)
                        g2 = gb + cutlass.Int32(1) + lane
                        while g2 < cutlass.Int32(ng):
                            a_ = a_ + gsrc[sw * cutlass.Int32(GROUPS) + g2]
                            g2 = g2 + cutlass.Int32(32)
                        if lane > jb:
                            a_ = a_ + bsrc[sw * cutlass.Int32(GROUP_BINS) + lane]
                        a_ = C.warp_add_i32(a_)
                        if lane == cutlass.Int32(0):
                            s_above[sw] = s_above[sw] + a_
                            s_in[sw] = bsrc[sw * cutlass.Int32(GROUP_BINS) + jb]
                        sw = sw + cutlass.Int32(NWARPS)
                    if tidx == cutlass.Int32(0):
                        dsel = gb * cutlass.Int32(GROUP_BINS) + jb
                        scal[6] = need - scal[4]
                        scal[7] = (prefix << cutlass.Int32(dbits)) | dsel
                        scal[8] = plen + cutlass.Int32(dbits)
                        if scal[5] <= cutlass.Int32(CAP):
                            scal[13] = cutlass.Int32(1)
                    cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 6 + lv * 8)

            # ---- candidates: keys above the final prefix are selected (SEL slots); keys in it form the bucket ----
            _stamp(dbg, bid, tidx, 30)
            if cutlass.const_expr(STAMPS):
                if tidx == cutlass.Int32(0):
                    dbg[bid * cutlass.Int32(DBG_SLOTS) + cutlass.Int32(44)] = cutlass.Int64((scal[5] << cutlass.Int32(12)) | (scal[8] << cutlass.Int32(4)) | scal[24])
                    dbg[bid * cutlass.Int32(DBG_SLOTS) + cutlass.Int32(43)] = cutlass.Int64(cnt)
            need = scal[6]
            plen = scal[8]
            bucket = scal[5]
            prefix = cutlass.Uint32(scal[7])
            ntop = cutlass.Int32(TOPK) - need  # global count above the final prefix (all selected)
            full = cutlass.Int32(0)  # all 32 bits resolved: the bucket is ties of T, taken by source order
            if plen >= cutlass.Int32(32):
                full = cutlass.Int32(1)
            rshift = cutlass.Uint32(32) - cutlass.Uint32(plen)
            if warp == cutlass.Int32(0):
                va = cutlass.Int32(0)
                vb = cutlass.Int32(0)
                if lane < src:
                    va = s_above[lane]
                    vb = s_in[lane]
                ab = C.warp_add_i32(va)
                bb = C.warp_add_i32(vb)
                if lane == cutlass.Int32(0):
                    tk = need - bb
                    if tk < cutlass.Int32(0):
                        tk = cutlass.Int32(0)
                    if tk > s_in[src]:
                        tk = s_in[src]
                    tb0 = bb
                    if tb0 > need:
                        tb0 = need
                    scal[11] = ab  # this source's first SEL slot
                    scal[12] = bb  # its first bucket slot
                    scal[16] = tk  # fully resolved: the ties it takes ...
                    scal[17] = tb0  # ... after the ties of the lower sources
                    scal[20] = cutlass.Int32(0)  # above cursor
                    scal[21] = cutlass.Int32(0)  # bucket cursor
                    scal[23] = cutlass.Int32(0)  # finisher's output cursor
            cute.arch.barrier()
            ab = scal[11]
            bb = scal[12]
            mytake = scal[16]
            tb0 = scal[17]
            half = cutlass.Int64(CAND_OFF) + cutlass.Int64(gen & cutlass.Int32(1)) * cutlass.Int64(CAND_HALF)
            rsel = half + cutlass.Int64(row) * cutlass.Int64(CAND_ROW)
            rbkt = rsel + cutlass.Int64(SEL_BYTES)
            kb = kbase_row + c0  # (unused by the page-strided layout: see _gkey)
            ncomp = scal[39]
            use_cmp = cutlass.Int32(0)
            if ncomp >= cutlass.Int32(0):
                if plen <= cutlass.Int32(20):
                    if scal[24] != cutlass.Int32(0):
                        use_cmp = cutlass.Int32(1)
            nst = (n4 + cutlass.Int32(THREADS - 1)) // cutlass.Int32(THREADS)
            if use_cmp != cutlass.Int32(0):
                # only the compacted local top region (positions into the stash), one key a thread a step
                nstc = (ncomp + cutlass.Int32(THREADS - 1)) // cutlass.Int32(THREADS)
                stc = cutlass.Int32(0)
                while stc < nstc:
                    jc = stc * cutlass.Int32(THREADS) + tidx
                    uq = cutlass.Uint32(0)
                    pk = cutlass.Int32(0)
                    na = cutlass.Int32(0)
                    nb_ = cutlass.Int32(0)
                    if jc < ncomp:
                        pk = hist[jc]
                        uq = cutlass.Uint32(stash[pk])
                        hq = uq >> rshift
                        if hq > prefix:
                            na = cutlass.Int32(1)
                        if hq == prefix:
                            nb_ = cutlass.Int32(1)
                    anyb = C.ballot((na + nb_) != cutlass.Int32(0))
                    if anyb != cutlass.Int32(0):
                        inca, incb = C.warp_incl_scan_add2(na, nb_, lane)
                        wa = cutlass.Int32(0)
                        wb = cutlass.Int32(0)
                        if lane == cutlass.Int32(31):
                            if inca != cutlass.Int32(0):
                                wa = C.atomic_add_cta(scal.iterator + 20, inca)
                            if incb != cutlass.Int32(0):
                                wb = C.atomic_add_cta(scal.iterator + 21, incb)
                        wa = cute.arch.shuffle_sync(wa, cutlass.Int32(31))
                        wb = cute.arch.shuffle_sync(wb, cutlass.Int32(31))
                        gi = _gkey(c0 + pk, rank)
                        if na != cutlass.Int32(0):
                            gsrc[wa + inca - na] = gi
                        if nb_ != cutlass.Int32(0):
                            pb = wb + incb - nb_
                            if full != cutlass.Int32(0):
                                if pb < mytake:
                                    bidx[pb] = gi
                            else:
                                bkeys[pb] = cutlass.Int32(uq)
                                bidx[pb] = gi
                    stc = stc + cutlass.Int32(1)
                nst = cutlass.Int32(-1)  # the full scan below runs no step
            # an oversized chunk re-reads its keys past the stash (steps from sn4 / THREADS on: STASH / 4 is a
            # multiple of THREADS): four steps an iteration, their float4 loads in flight together
            s_split = nst
            if sn4 < n4:
                s_split = sn4 // cutlass.Int32(THREADS)
            sg = s_split
            while sg < nst:
                k4s = [sg * cutlass.Int32(THREADS) + tidx + cutlass.Int32(uu * THREADS) for uu in range(4)]
                kcs = []
                for uu in cutlass.range_constexpr(4):
                    kc = k4s[uu]
                    if kc >= n4:
                        kc = n4 - cutlass.Int32(1)  # clamped (valid address; the unit is not counted)
                    kcs.append(kc)
                vs = [C._ld_g_nc_v4_f32(x_c0 + cutlass.Int64(kcs[uu]) * cutlass.Int64(16)) for uu in range(4)]
                us_ = [[C.fkey(vs[uu][q]) for q in range(4)] for uu in range(4)]
                na = cutlass.Int32(0)
                nb_ = cutlass.Int32(0)
                for uu in cutlass.range_constexpr(4):
                    if k4s[uu] < n4:
                        for q in cutlass.range_constexpr(4):
                            hq = us_[uu][q] >> rshift
                            if hq > prefix:
                                na = na + cutlass.Int32(1)
                            if hq == prefix:
                                nb_ = nb_ + cutlass.Int32(1)
                anyb = C.ballot((na + nb_) != cutlass.Int32(0))
                if anyb != cutlass.Int32(0):
                    inca, incb = C.warp_incl_scan_add2(na, nb_, lane)
                    wa = cutlass.Int32(0)
                    wb = cutlass.Int32(0)
                    if lane == cutlass.Int32(31):
                        if inca != cutlass.Int32(0):
                            wa = C.atomic_add_cta(scal.iterator + 20, inca)
                        if incb != cutlass.Int32(0):
                            wb = C.atomic_add_cta(scal.iterator + 21, incb)
                    wa = cute.arch.shuffle_sync(wa, cutlass.Int32(31))
                    wb = cute.arch.shuffle_sync(wb, cutlass.Int32(31))
                    pa = wa + inca - na
                    pb = wb + incb - nb_
                    for uu in cutlass.range_constexpr(4):
                        if k4s[uu] < n4:
                            for q in cutlass.range_constexpr(4):
                                uq = us_[uu][q]
                                hq = uq >> rshift
                                gi = _gkey(c0 + k4s[uu] * cutlass.Int32(4) + cutlass.Int32(q), rank)
                                if hq > prefix:
                                    gsrc[pa] = gi  # staged: this source's above keys
                                    pa = pa + cutlass.Int32(1)
                                if hq == prefix:
                                    if full != cutlass.Int32(0):
                                        if pb < mytake:
                                            bidx[pb] = gi  # staged: the ties it takes
                                    else:
                                        bkeys[pb] = cutlass.Int32(uq)  # staged: its bucket keys
                                        bidx[pb] = gi
                                    pb = pb + cutlass.Int32(1)
                sg = sg + cutlass.Int32(4)
            # the stash steps [0, s_split) and the tail step (nst)
            it_ = cutlass.Int32(0)
            while it_ < s_split + cutlass.Int32(1):
                st_ = it_
                if it_ >= s_split:
                    st_ = nst
                k4 = st_ * cutlass.Int32(THREADS) + tidx
                ua = cutlass.Uint32(0)
                ub = cutlass.Uint32(0)
                uc = cutlass.Uint32(0)
                ud = cutlass.Uint32(0)
                valid = cutlass.Int32(0)  # keys this thread holds this step (4, or 1 in the tail)
                kfirst = k4 * cutlass.Int32(4)
                if st_ < nst:
                    if k4 < n4:
                        ua, ub, uc, ud = _keys4(sn4, sb, x_c0, k4)
                        valid = cutlass.Int32(4)
                else:
                    kfirst = n4 * cutlass.Int32(4) + tidx
                    if kfirst < cnt:
                        if kfirst < sn:
                            ua = cutlass.Uint32(stash[kfirst])
                        else:
                            ua = C.fkey(C.ldg_f32(x_c0, kfirst))
                        valid = cutlass.Int32(1)
                na = cutlass.Int32(0)
                nb_ = cutlass.Int32(0)
                for q in cutlass.range_constexpr(4):
                    uq = ua
                    if cutlass.const_expr(q == 1):
                        uq = ub
                    if cutlass.const_expr(q == 2):
                        uq = uc
                    if cutlass.const_expr(q == 3):
                        uq = ud
                    if cutlass.Int32(q) < valid:
                        hq = uq >> rshift
                        if hq > prefix:
                            na = na + cutlass.Int32(1)
                        if hq == prefix:
                            nb_ = nb_ + cutlass.Int32(1)
                anyb = C.ballot((na + nb_) != cutlass.Int32(0))
                if anyb != cutlass.Int32(0):
                    inca, incb = C.warp_incl_scan_add2(na, nb_, lane)
                    wa = cutlass.Int32(0)
                    wb = cutlass.Int32(0)
                    if lane == cutlass.Int32(31):
                        if inca != cutlass.Int32(0):
                            wa = C.atomic_add_cta(scal.iterator + 20, inca)
                        if incb != cutlass.Int32(0):
                            wb = C.atomic_add_cta(scal.iterator + 21, incb)
                    wa = cute.arch.shuffle_sync(wa, cutlass.Int32(31))
                    wb = cute.arch.shuffle_sync(wb, cutlass.Int32(31))
                    pa = wa + inca - na
                    pb = wb + incb - nb_
                    for q in cutlass.range_constexpr(4):
                        uq = ua
                        if cutlass.const_expr(q == 1):
                            uq = ub
                        if cutlass.const_expr(q == 2):
                            uq = uc
                        if cutlass.const_expr(q == 3):
                            uq = ud
                        if cutlass.Int32(q) < valid:
                            hq = uq >> rshift
                            gi = _gkey(c0 + kfirst + cutlass.Int32(q), rank)
                            if hq > prefix:
                                gsrc[pa] = gi  # staged: this source's above keys
                                pa = pa + cutlass.Int32(1)
                            if hq == prefix:
                                if full != cutlass.Int32(0):
                                    if pb < mytake:
                                        bidx[pb] = gi  # staged: the ties it takes
                                else:
                                    bkeys[pb] = cutlass.Int32(uq)  # staged: its bucket keys
                                    bidx[pb] = gi
                                pb = pb + cutlass.Int32(1)
                it_ = it_ + cutlass.Int32(1)
            _stamp(dbg, bid, tidx, 35)
            cute.arch.barrier()
            # write the staged candidates to every rank as contiguous runs (coalesced lines, not scattered words)
            na_tot = scal[20]
            nb_tot = scal[21]
            j = tidx
            while j < na_tot:
                w_ = _rec(gsrc[j], gen)
                off = rsel + cutlass.Int64(ab + j) * cutlass.Int64(REC)
                for qq in cutlass.range_constexpr(WORLD):
                    _st_b64(peers[qq] + off, w_)
                j = j + cutlass.Int32(THREADS)
            if full != cutlass.Int32(0):
                nt_ = nb_tot
                if nt_ > mytake:
                    nt_ = mytake
                j = tidx
                while j < nt_:
                    w_ = _rec(bidx[j], gen)
                    off = rsel + cutlass.Int64(ntop + tb0 + j) * cutlass.Int64(REC)
                    for qq in cutlass.range_constexpr(WORLD):
                        _st_b64(peers[qq] + off, w_)
                    j = j + cutlass.Int32(THREADS)
            else:
                j = tidx
                while j < nb_tot:
                    w0 = _rec(bkeys[j], gen)
                    w1 = _rec(bidx[j], gen)
                    off = rbkt + cutlass.Int64(bb + j) * cutlass.Int64(BKT_REC)
                    for qq in cutlass.range_constexpr(WORLD):
                        _st_v2b64(peers[qq] + off, w0, w1)
                    j = j + cutlass.Int32(THREADS)
            _stamp(dbg, bid, tidx, 36)
            cute.arch.barrier()

            # ---- finish (every rank): out[row] = the SEL keys + the bucket keys >= T (ties by slot order) ----
            _stamp(dbg, bid, tidx, 31)
            if full != cutlass.Int32(0):
                # the 2048 SEL records are the row's selection: the parts copy a share each
                share = (cutlass.Int32(TOPK) + nct - cutlass.Int32(1)) // nct
                j1 = part * share + share
                if j1 > cutlass.Int32(TOPK):
                    j1 = cutlass.Int32(TOPK)
                j = part * share + tidx
                while j < j1:
                    out[row, j] = _poll(mbase + rsel + cutlass.Int64(j) * cutlass.Int64(REC), gen)
                    j = j + cutlass.Int32(THREADS)
            else:
                # SEL[0, ntop) -> out[row, 0, ntop): parts 1 .. nct-1 share it (part 0 alone when nct == 1)
                np_ = nct - cutlass.Int32(1)
                cp_ = part - cutlass.Int32(1)
                if nct == cutlass.Int32(1):
                    np_ = cutlass.Int32(1)
                    cp_ = cutlass.Int32(0)
                if cp_ >= cutlass.Int32(0):
                    share = (ntop + np_ - cutlass.Int32(1)) // np_
                    j0 = cp_ * share
                    j1 = j0 + share
                    if j1 > ntop:
                        j1 = ntop
                    # batched (<= 2048 slots: 4 a thread), whole-batch retries
                    miss_ = cutlass.Int32(1)
                    t0p = C._clock64()
                    while miss_ != cutlass.Int32(0):
                        miss_ = cutlass.Int32(0)
                        for u in cutlass.range_constexpr(TOPK // THREADS):
                            jj = j0 + tidx + cutlass.Int32(u * THREADS)
                            if jj < j1:
                                w_ = _ld_b64(mbase + rsel + cutlass.Int64(jj) * cutlass.Int64(REC))
                                if cutlass.Int32(w_ >> cutlass.Int64(32)) == gen:
                                    out[row, jj] = cutlass.Int32(w_ & cutlass.Int64(0xFFFFFFFF))
                                else:
                                    miss_ = miss_ + cutlass.Int32(1)
                        if C._clock64() - t0p > cutlass.Int64(STALL_CYCLES):
                            _trap()
                if part == cutlass.Int32(0):
                    # part 0: the bucket -> the exact threshold T -> the selected bucket keys into out[row, ntop, 2048)
                    # batched (<= CAP slots: 8 a thread), whole-batch retries
                    miss_ = cutlass.Int32(1)
                    t0p = C._clock64()
                    while miss_ != cutlass.Int32(0):
                        miss_ = cutlass.Int32(0)
                        for u in cutlass.range_constexpr(CAP // THREADS):
                            jj = tidx + cutlass.Int32(u * THREADS)
                            if jj < bucket:
                                x0_, x1_ = _ld_v2b64(mbase + rbkt + cutlass.Int64(jj) * cutlass.Int64(BKT_REC))
                                okk = cutlass.Int32(1)
                                if cutlass.Int32(x0_ >> cutlass.Int64(32)) != gen:
                                    okk = cutlass.Int32(0)
                                if cutlass.Int32(x1_ >> cutlass.Int64(32)) != gen:
                                    okk = cutlass.Int32(0)
                                if okk != cutlass.Int32(0):
                                    bkeys[jj] = cutlass.Int32(x0_ & cutlass.Int64(0xFFFFFFFF))
                                    bidx[jj] = cutlass.Int32(x1_ & cutlass.Int64(0xFFFFFFFF))
                                else:
                                    miss_ = miss_ + cutlass.Int32(1)
                        if C._clock64() - t0p > cutlass.Int64(STALL_CYCLES):
                            _trap()
                    cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 32)
                    # radix select of the need-th largest bucket key over the unresolved low bits (<= 10 bits a pass)
                    rem = cutlass.Int32(32) - plen
                    pfx = prefix
                    pbits = plen
                    needb = need
                    while rem > cutlass.Int32(0):
                        step = cutlass.Int32(10)
                        if rem < step:
                            step = rem
                        sh = rem - step
                        nbin = cutlass.Int32(1) << step
                        j = tidx
                        while j < nbin:
                            hist[j] = cutlass.Int32(0)
                            j = j + cutlass.Int32(THREADS)
                        cute.arch.barrier()
                        hsh = cutlass.Uint32(32) - cutlass.Uint32(pbits)
                        j = tidx
                        while j < bucket:
                            ku = cutlass.Uint32(bkeys[j])
                            if (ku >> hsh) == pfx:
                                dd = cutlass.Int32((ku >> cutlass.Uint32(sh)) & cutlass.Uint32(nbin - cutlass.Int32(1)))
                                C._red_shared_add1(hb + (dd << cutlass.Int32(2)))
                            j = j + cutlass.Int32(THREADS)
                        cute.arch.barrier()
                        # block-wide descending search: thread t owns bins nbin-1-2t, nbin-2-2t
                        b_hi = nbin - cutlass.Int32(1) - tidx * cutlass.Int32(2)
                        h0 = cutlass.Int32(0)
                        h1 = cutlass.Int32(0)
                        if b_hi >= cutlass.Int32(0):
                            h0 = hist[b_hi]
                        if b_hi >= cutlass.Int32(1):
                            h1 = hist[b_hi - cutlass.Int32(1)]
                        s_t = h0 + h1
                        incl = C.warp_incl_scan_add(s_t, lane)
                        if lane == cutlass.Int32(31):
                            gtot[warp] = incl
                        cute.arch.barrier()
                        pre = cutlass.Int32(0)
                        w2 = cutlass.Int32(0)
                        while w2 < warp:
                            pre = pre + gtot[w2]
                            w2 = w2 + cutlass.Int32(1)
                        before = pre + incl - s_t
                        if before < needb:
                            if before + s_t >= needb:
                                if before + h0 >= needb:
                                    scal[14] = b_hi
                                    scal[15] = before
                                    scal[22] = h0
                                else:
                                    scal[14] = b_hi - cutlass.Int32(1)
                                    scal[15] = before + h0
                                    scal[22] = h1
                        cute.arch.barrier()
                        needb = needb - scal[15]
                        pfx = (pfx << cutlass.Uint32(step)) | cutlass.Uint32(scal[14])
                        pbits = pbits + step
                        rem = rem - step
                        cute.arch.barrier()
                    _stamp(dbg, bid, tidx, 33)
                    tkey = pfx
                    eqn = scal[22]  # bucket keys equal to T
                    lm = cutlass.Int32(cute.arch.lanemask_lt())
                    nch = (bucket + cutlass.Int32(THREADS - 1)) // cutlass.Int32(THREADS)
                    if needb == eqn:
                        # every key >= T is selected (no tie cut: the common case)
                        ch = cutlass.Int32(0)
                        while ch < nch:
                            j = ch * cutlass.Int32(THREADS) + tidx
                            sel = cutlass.Int32(0)
                            if j < bucket:
                                if cutlass.Uint32(bkeys[j]) >= tkey:
                                    sel = cutlass.Int32(1)
                            bm = C.ballot(sel != cutlass.Int32(0))
                            if bm != cutlass.Int32(0):
                                wbase = cutlass.Int32(0)
                                if lane == cutlass.Int32(0):
                                    wbase = C.atomic_add_cta(scal.iterator + 23, C.popc(bm))
                                wbase = cute.arch.shuffle_sync(wbase, cutlass.Int32(0))
                                if sel != cutlass.Int32(0):
                                    out[row, ntop + wbase + C.popc(bm & lm)] = bidx[j]
                            ch = ch + cutlass.Int32(1)
                    else:
                        # ties at T beyond the ones to take: take them by slot order (the same on every rank)
                        run_t = cutlass.Int32(0)
                        ch = cutlass.Int32(0)
                        while ch < nch:
                            j = ch * cutlass.Int32(THREADS) + tidx
                            isg = cutlass.Int32(0)
                            ise = cutlass.Int32(0)
                            if j < bucket:
                                ku = cutlass.Uint32(bkeys[j])
                                if ku > tkey:
                                    isg = cutlass.Int32(1)
                                if ku == tkey:
                                    ise = cutlass.Int32(1)
                            em = C.ballot(ise != cutlass.Int32(0))
                            if lane == cutlass.Int32(0):
                                gtot[warp] = C.popc(em)
                            cute.arch.barrier()
                            pre = cutlass.Int32(0)
                            tot = cutlass.Int32(0)
                            w2 = cutlass.Int32(0)
                            while w2 < cutlass.Int32(NWARPS):
                                if w2 < warp:
                                    pre = pre + gtot[w2]
                                tot = tot + gtot[w2]
                                w2 = w2 + cutlass.Int32(1)
                            sel = isg
                            if ise != cutlass.Int32(0):
                                if run_t + pre + C.popc(em & lm) < needb:
                                    sel = cutlass.Int32(1)
                            bm = C.ballot(sel != cutlass.Int32(0))
                            if bm != cutlass.Int32(0):
                                wbase = cutlass.Int32(0)
                                if lane == cutlass.Int32(0):
                                    wbase = C.atomic_add_cta(scal.iterator + 23, C.popc(bm))
                                wbase = cute.arch.shuffle_sync(wbase, cutlass.Int32(0))
                                if sel != cutlass.Int32(0):
                                    out[row, ntop + wbase + C.popc(bm & lm)] = bidx[j]
                            run_t = run_t + tot
                            cute.arch.barrier()
                            ch = ch + cutlass.Int32(1)
            _stamp(dbg, bid, tidx, 34)

    @cute.jit
    def __call__(self, logits, loc_len, key_base, ctx_len, out, peers, epoch, rank, rows, wq, dbg, stream):
        self.kern(logits, loc_len, key_base, ctx_len, out, peers, epoch, rank, rows, wq, dbg).launch(
            grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream
        )


_COMPILED = {}
_LOCK = threading.Lock()


def _persist(kernel_name: str, compile_fn):
    """FlashInfer's persistent CuTe-DSL cache, keyed on this file and the shared device units (gvr2_main)."""
    try:
        from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel
    except ImportError:
        return compile_fn()
    return build_and_load_cute_dsl_kernel(
        "glm53_gvrfix_ksel", kernel_name, compile_fn, extra_key_files=(__file__, C.__file__)
    )


def get_compiled():
    key = C._compile_arch_token()
    hit = _COMPILED.get(key)
    if hit is not None:
        return hit
    with _LOCK:
        hit = _COMPILED.get(key)
        if hit is not None:
            return hit
        kern = KselKernel()
        r0, c0_ = cute.sym_int(), cute.sym_int()
        r1 = cute.sym_int()
        r2, c2 = cute.sym_int(), cute.sym_int()
        lg = _crt.make_fake_compact_tensor(cutlass.Float32, (r0, c0_), stride_order=(1, 0), assumed_align=16)
        ll = _crt.make_fake_compact_tensor(cutlass.Int32, (r1,), stride_order=(0,), assumed_align=4)
        kb = _crt.make_fake_compact_tensor(cutlass.Int32, (r1,), stride_order=(0,), assumed_align=4)
        cl = _crt.make_fake_compact_tensor(cutlass.Int32, (r1,), stride_order=(0,), assumed_align=4)
        ot = _crt.make_fake_compact_tensor(cutlass.Int32, (r2, c2), stride_order=(1, 0), assumed_align=16)
        pr = _crt.make_fake_compact_tensor(cutlass.Int64, (WORLD,), stride_order=(0,), assumed_align=8)
        ep = _crt.make_fake_compact_tensor(cutlass.Int64, (1,), stride_order=(0,), assumed_align=8)
        db = _crt.make_fake_compact_tensor(cutlass.Int64, (GRID * DBG_SLOTS,), stride_order=(0,), assumed_align=8)
        st = _crt.make_fake_stream(use_tvm_ffi_env_stream=True)

        def _fn():
            return cute.compile(kern, lg, ll, kb, cl, ot, pr, ep, cutlass.Int32(0), cutlass.Int32(0),
                                cutlass.Int32(0), db, stream=st, options=C._base_compile_opts())

        fn = _persist("ksel" + ("_st" if STAMPS else ""), _fn)
        _COMPILED[key] = fn
        return fn


class KselComm:
    """The TP group's symmetric mailbox + this rank's launch counter."""

    def __init__(self, cpu_group, device: torch.device):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.rank = dist.get_rank(group=cpu_group)
        self.world = dist.get_world_size(group=cpu_group)
        assert self.world == WORLD, f"ksel is a TP{WORLD} select"
        buf = symm_mem.empty(MAILBOX_BYTES, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(buf, cpu_group.group_name)
        ptrs = [handle.get_buffer(r, (MAILBOX_BYTES,), torch.uint8, storage_offset=0).data_ptr()
                for r in range(self.world)]
        buf.zero_()
        self.peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
        self.epoch = torch.zeros(1, dtype=torch.int64, device=device)
        self.dbg = torch.zeros(GRID * DBG_SLOTS, dtype=torch.int64, device=device)
        self._buf, self._handle = buf, handle
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def select(self, logits, loc_len, key_base, ctx_len, out):
        """out[rows, 2048] = the exact global top-2048 key indices of every row (identity + -1 for short rows)."""
        rows = logits.shape[0]
        assert 1 <= rows <= ROWS_MAX and out.shape[1] == TOPK
        fn = get_compiled()
        fn(logits, loc_len, key_base, ctx_len, out, self.peers, self.epoch, self.rank, rows, logits.stride(0),
           self.dbg)
