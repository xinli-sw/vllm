# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer (https://github.com/flashinfer-ai/flashinfer),
# Copyright (c) 2023-2026 by FlashInfer team, licensed under the Apache License 2.0.
"""GLM-5.3 MID decode: q_a/kv_a GEMM with the TP all-gather folded into its epilogue.

The sequence-parallel decode step computes q_a/kv_a (+ indexer wk) on each TP rank's own
rows and all-gathers the result with vLLM's MNNVL Lamport all-gather (multicast store of
every 16-byte pack into stage `epochs[0]` of all ranks' buffers, then a polling read).
That costs a separate kernel after the GEMM (~4.2 us per layer at MID L7) plus the PDL
handoff into fused_norm_rope. Here the GEMM's epilogue writes its BF16 output tile
straight into the Lamport stage with the same multicast store (and the same sanitize of
the 0x80000000 sentinel word), and fused_norm_rope reads the stage with polling loads
(`common/kernels.py`, POLL mode), so the all-gather kernel disappears.

The GEMM is FlashInfer 0.7.4's cp.async warp split-K kernel (`dense_bf16_gemm_warp_splitk`,
the decode table's `fi_warp` tactic for q_a at <= 16 rows per rank), copied verbatim: same
grid, CTAs, shared memory, PDL wait/trigger points and FP32 reduction order, so the BF16
values are bit-identical to the stock kernel's output. Additions:
  - B-loader warps, after their loads and the PDL trigger: clean this rank's dirty stage
    ((stage + 2) % 3, `epochs[2 + dirty]` packs) to the sentinel, as the all-gather kernel
    does (after the PDL wait, so every earlier reader of that stage has finished).
  - epilogue warp: stage the BF16 tile in shared memory (the partials buffer, already
    consumed), then multicast-store it pack by pack to
    `mc + (stage * stage_packs + rank * rows * N / 8 + row * N / 8 + col / 8) * 16`.
  - the local output store is optional (off in the push path: nothing reads it).
The epoch advance belongs to the consumer (fused_norm_rope's last program), so a reader can
never see the stage index move under it.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch as _torch
from cutlass import Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.cute.runtime import from_dlpack

from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as fiw

WarpSplitKTactic = fiw.WarpSplitKTactic
validate_tactic = fiw.validate_tactic
_COMPUTE_WARPS = fiw._COMPUTE_WARPS
_A_LOADER_WARPS = fiw._A_LOADER_WARPS
_MAX_M = fiw._MAX_M


def _asm(ret, args, text, cons):
    return llvm.inline_asm(ret, args, text, cons, has_side_effects=True,
                           is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _ld_volatile_u32(addr, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr.ir_value(loc=loc, ip=ip)],
                              "ld.volatile.global.u32 $0, [$1];", "=r,l"))


@dsl_user_op
def _ld_stage(addr, *, loc=None, ip=None):
    # epochs[0] is a uint32 epoch; the stage is epoch % 3 (as in the all-gather kernel).
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr.ir_value(loc=loc, ip=ip)],
                              "{ .reg .b32 e; ld.volatile.global.u32 e, [$1]; rem.u32 $0, e, 3; }",
                              "=r,l"))


@dsl_user_op
def _st_sentinel16(addr, *, loc=None, ip=None):
    _asm(None, [addr.ir_value(loc=loc, ip=ip)],
         "{ .reg .b32 s; mov.b32 s, 0x80000000; st.global.v4.b32 [$0], {s, s, s, s}; }", "l")


@dsl_user_op
def _st_shared_bf16(saddr, value, *, loc=None, ip=None):
    # cvt.rn.bf16.f32 = the stock epilogue's FP32 -> BF16 conversion (round to nearest even).
    _asm(None, [saddr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
         "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.b16 [$0], h; }", "r,f")


@dsl_user_op
def _push_pack(saddr, maddr, *, loc=None, ip=None):
    # One 16-byte pack from shared memory to all ranks (multicast), with the all-gather's
    # sanitize: a word equal to the sentinel 0x80000000 (+0.0, -0.0) is stored as 0.
    _asm(None, [saddr.ir_value(loc=loc, ip=ip), maddr.ir_value(loc=loc, ip=ip)],
         "{ .reg .b32 a, b, c, d; .reg .pred p;"
         " ld.shared.v4.b32 {a, b, c, d}, [$0];"
         " setp.eq.b32 p, a, 0x80000000; selp.b32 a, 0, a, p;"
         " setp.eq.b32 p, b, 0x80000000; selp.b32 b, 0, b, p;"
         " setp.eq.b32 p, c, 0x80000000; selp.b32 c, 0, c, p;"
         " setp.eq.b32 p, d, 0x80000000; selp.b32 d, 0, d, p;"
         " multimem.st.relaxed.sys.global.v4.f32 [$1], {a, b, c, d}; }", "r,l")


@dsl_user_op
def _bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {bar_id}, {count};", "")


@dsl_user_op
def _bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {bar_id}, {count};", "")


@dsl_user_op
def _sync_warp(*, loc=None, ip=None):
    _asm(None, [], "bar.warp.sync 0xffffffff;", "")


class QaPushWarpSplitKKernel(fiw.CpAsyncWarpSplitKKernel):
    def __init__(self, tactic: WarpSplitKTactic, use_pdl: bool, store_local: bool) -> None:
        super().__init__(tactic, use_pdl, False)
        self.store_local = store_local
        # + the 16-byte stage slot (and its alignment): still one CTA per SM, as the stock kernel
        self.smem_bytes = self.smem_bytes + 64

    @cute.experimental.jit
    def __call__(self, weight, activation, output, mc_base: cutlass.Int64, local_base: cutlass.Int64,
                 epochs_addr: cutlass.Int64, rank: cutlass.Int32, stage_packs: cutlass.Int32,
                 rows_total: cutlass.Int32, stream: _cuda.CUstream):
        sA_layout = fiw._make_smem_layout(weight.element_type, self.output_tile, self.k_tile, self.stages)
        sB_layout = fiw._make_smem_layout(activation.element_type, self.token_tile, self.k_tile,
                                          self.stages)
        tiled_mma = cute.make_tiled_mma(
            fiw.warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, fiw._MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight, activation, output, mc_base, local_base, epochs_addr, rank, stage_packs,
            rows_total, sA_layout, sB_layout, tiled_mma
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        output: cute.Tensor,
        mc_base: cutlass.Int64,
        local_base: cutlass.Int64,
        epochs_addr: cutlass.Int64,
        rank: cutlass.Int32,
        stage_packs: cutlass.Int32,
        rows_total: cutlass.Int32,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        # --- FlashInfer CpAsyncWarpSplitKKernel.kernel, verbatim except the marked parts ---
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024)
        sB = cute_ext.allocate(activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024)
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // fiw._MAILBOX_GROUP_VALUES
        ) * fiw._MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages),
                                         alignment=8)
        bar_empty_arr = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages),
                                          alignment=8)
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        # the Lamport stage, read by the B loaders after the PDL wait and BEFORE the PDL
        # trigger (the dependent fused_norm_rope advances the epoch once it has read it), handed
        # to the epilogue warp through shared memory + named barrier 2.
        stage_slot = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16)
        stage_bar_count = self.b_loader_warps * 32 + 32

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            fiw._issue_weight_tile(sA, weight, tidx, output_tile_idx, 0, 0, cutlass.Int64(0),
                                   self.output_tile, self.k_tile, False)
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = fiw._l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                fiw._issue_weight_tile(sA, weight, tidx, output_tile_idx, k_tile, stage, weight_policy,
                                       self.output_tile, self.k_tile, True)
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            # stage + dirty size before any trigger (see stage_slot above)
            cur = _ld_stage(epochs_addr)
            dirty = (cur + 2) % 3
            dirty_size = _ld_volatile_u32(epochs_addr + cutlass.Int64(4) * cutlass.Int64(2 + dirty))
            if local_tid == 0:
                stage_slot[0] = cur
            _bar_arrive(2, stage_bar_count)
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            # clean this rank's dirty Lamport stage (after the PDL wait above: every
            # earlier reader of that stage has completed), spread over all CTAs' B loaders.
            grid_x, grid_y, _ = cute.arch.grid_dim()
            cta = output_tile_idx + token_tile_idx * grid_x
            step = grid_x * grid_y * b_loader_threads
            dirty_base = local_base + cutlass.Int64(dirty) * cutlass.Int64(stage_packs) * cutlass.Int64(16)
            for idx in cutlass.range(cta * b_loader_threads + local_tid, dirty_size, step, unroll=1):
                _st_sentinel16(dirty_base + cutlass.Int64(idx) * cutlass.Int64(16))
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.output_tile, self.token_tile)),
                                        cutlass.Float32)
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * fiw._MMA_SHAPE[2])
            m_iters = self.output_tile // fiw._MMA_SHAPE[0]
            n_iters = self.token_tile // fiw._MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(fiw._a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile)
                      for phase in range(k_phases))
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(fiw._b_pair_offset(lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile)
                      for pair in range(k_phases // 2))
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(fiw._ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(fiw._ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                shape=fiw._MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                )
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * fiw._MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[compute_warp * partial_stride + fiw._partial_offset(feature, token, self.token_tile)] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        if warp_idx == self.compute_warp_base:
            final_acc = cute.make_rmem_tensor(cute.make_layout(values_per_lane), cutlass.Float32)
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = cutlass.Float32(0)
                for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = total + partials[peer * partial_stride + fiw._partial_offset(feature, token, self.token_tile)]
                final_acc[value] = total

            output_base = output_tile_idx * self.output_tile
            token_base = token_tile_idx * self.token_tile
            if const_expr(self.store_local):
                for value in cutlass.range_constexpr(values_per_lane):
                    linear = value * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    if token_base + token < cute.size(output, mode=[0]):
                        output[token_base + token, output_base + feature] = final_acc[value].to(output.element_type)

            # multicast the BF16 tile into the Lamport stage of every rank.
            m_rows = cute.size(activation, mode=[0])
            row_packs = cute.size(weight, mode=[0]) // 8
            tile_packs = self.output_tile // 8
            n_packs = self.token_tile * tile_packs
            _bar_sync(2, stage_bar_count)
            stage_cur = stage_slot[0]
            staging = partials.iterator.toint()
            _sync_warp()  # every lane's partials reads are done before the staging overwrites them
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                _st_shared_bf16(staging + (token * self.output_tile + feature) * 2, final_acc[value])
            _sync_warp()
            rank_base = (cutlass.Int64(stage_cur) * cutlass.Int64(stage_packs)
                         + cutlass.Int64(rank) * cutlass.Int64(m_rows) * cutlass.Int64(row_packs))
            for it in cutlass.range_constexpr((n_packs + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE):
                pack = it * cute.arch.WARP_SIZE + lane_idx
                tok = pack // tile_packs
                fp = pack % tile_packs
                # Only rows some rank reads are pushed (rank * M + row < rows_total): every pack that
                # lands in a stage is then observed by its readers before the stage is cleaned again.
                if pack < n_packs:
                    if token_base + tok < m_rows:
                        if rank * m_rows + token_base + tok < rows_total:
                            dst = rank_base + cutlass.Int64(token_base + tok) * cutlass.Int64(row_packs) + cutlass.Int64(
                                output_tile_idx * tile_packs + fp)
                            _push_pack(staging + (tok * self.output_tile + fp * 8) * 2, mc_base + dst * cutlass.Int64(16))


def _from_dlpack(tensor: _torch.Tensor, *, dynamic_m: bool = False):
    tensor = from_dlpack(tensor.detach(), assumed_align=32)
    if dynamic_m:
        tensor = tensor.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
    return tensor


@functools.cache
def _compile(device_index: int, dtype, n: int, k: int, tactic: WarpSplitKTactic, use_pdl: bool,
             store_local: bool):
    with _torch.cuda.device(device_index):
        return cute_ext.compile(
            QaPushWarpSplitKKernel(tactic, use_pdl, store_local),
            _from_dlpack(_torch.empty((n, k), device="cuda", dtype=dtype)),
            _from_dlpack(_torch.empty((_MAX_M, k), device="cuda", dtype=dtype), dynamic_m=True),
            _from_dlpack(_torch.empty((_MAX_M, n), device="cuda", dtype=dtype), dynamic_m=True),
            cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), cutlass.Int32(0), cutlass.Int32(0),
            cutlass.Int32(0), _cuda.CUstream(_torch.cuda.current_stream().cuda_stream),
        )


def run_qa_push(a: _torch.Tensor, b: _torch.Tensor, out: _torch.Tensor | None, pdl: bool,
                tactic: WarpSplitKTactic, mc_base: int, local_base: int, epochs_addr: int,
                rank: int, stage_packs: int, rows_total: int) -> None:
    """a [M, K] @ b [K, N] (b = weight.T), M <= 32 rows of this rank. Multicast-stores the
    BF16 result rows (rank * M + row < rows_total) into Lamport stage epochs[0] at rank slot
    `rank` (M * N / 8 packs per rank); also writes `out` [M, N] when given. Cleans the
    dirty stage. Never advances the epoch (the reader does)."""
    m, k = a.shape
    n = b.shape[1]
    assert a.dtype == b.dtype == _torch.bfloat16 and a.stride() == (k, 1) and b.stride() == (1, k)
    assert a.data_ptr() % 32 == 0 and b.data_ptr() % 32 == 0
    if out is not None:
        assert out.shape == (m, n) and out.stride() == (n, 1) and out.dtype == a.dtype
    validate_tactic(tactic, m, n, k)
    assert n % 8 == 0 and tactic.output_tile % 8 == 0
    dev = a.device.index
    with _torch.cuda.device(a.device):
        compiled = _compile(dev, a.dtype, n, k, tactic, pdl, out is not None)
        dummy = out if out is not None else _dummy_out(dev, a.dtype, n)
        compiled(
            _from_dlpack(b.T),
            _from_dlpack(a, dynamic_m=True),
            _from_dlpack(dummy, dynamic_m=True),
            cutlass.Int64(mc_base), cutlass.Int64(local_base), cutlass.Int64(epochs_addr),
            cutlass.Int32(rank), cutlass.Int32(stage_packs), cutlass.Int32(rows_total),
            _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream),
        )


@functools.cache
def _dummy_out(dev: int, dtype, n: int) -> _torch.Tensor:
    # Never written (store_local is a compile-time False); one row keeps the signature.
    return _torch.empty((1, n), device=f"cuda:{dev}", dtype=dtype)




# ---------------------------------------------------------------------------------------------
# 17-32 rows per rank (MID L10-L16 at TP4): the decode table's `fi_splitk` q_a, FlashInfer's
# cluster split-K tcgen05 kernel (dense_bf16_gemm_sm100_splitk), with the same push. Verbatim
# except: the PDL trigger moves from the A-DMA warp (it fires before the PDL wait there) to the
# B-DMA warp after its wait and the stage read; the B-DMA warp cleans the dirty stage after its
# loads; the owner CTA's epilogue stages the reduced BF16 tile in shared memory and multicasts it.
# ---------------------------------------------------------------------------------------------
from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as fisk  # noqa: E402

SplitKTactic = fisk.SplitKTactic


class QaPushSplitKKernel(fisk.SplitKDenseGemmKernel):
    def __init__(self, *, tactic, use_pdl: bool, arch: str) -> None:
        super().__init__(tactic=tactic, use_pdl=use_pdl, has_bias=False, arch=arch)
        assert self.split_k > 1, "the push stages its tile in the split-K mailbox region"
        self.stage_bar_count = 32 + self.epilog_threads

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, mc_base: cutlass.Int64,
                 local_base: cutlass.Int64, epochs_addr: cutlass.Int64, rank: cutlass.Int32,
                 stage_packs: cutlass.Int32, rows_total: cutlass.Int32, stream: _cuda.CUstream):
        self.kernel(a, b, c, c, mc_base, local_base, epochs_addr, rank, stage_packs, rows_total).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(fisk.utils.get_smem_capacity_in_bytes(self.arch)),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
               mc_base: cutlass.Int64, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
               rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_total: cutlass.Int32):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = fisk.sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype,
            fisk.utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            fisk.utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype, self.cta_group, self.mma_tiler_mn)
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        sA = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               fisk.sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=fisk._AB_BUFFER_ALIGN_BYTES)
        sB = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               fisk.sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=fisk._AB_BUFFER_ALIGN_BYTES)
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)
        def _bar(n):
            return cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n),
                                     alignment=fisk._MBARRIER_BYTES).iterator
        bar_full = _bar(stages)
        bar_empty = _bar(stages)
        bar_tma_epilog = _bar(1)
        bar_mma_epilog = _bar(1)
        bar_tmem_alloc = _bar(1)
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
                                          alignment=fisk._TMEM_POINTER_BYTES).iterator
        mailbox = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                    cute.make_layout(self.mailbox_elements),
                                    alignment=fisk._MAILBOX_ALIGN_BYTES)
        bar_reduce = _bar(1)
        # stage slot + BF16 staging tile ([token][feature]: the Lamport row layout)
        stage_slot = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16)
        staging = cute_ext.allocate(mC.element_type, cute.AddressSpace.smem,
                                    cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                                    alignment=128)
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()
        if warp_idx == 0:
            self.push_dma_warp(bar_full, bar_empty,
                               cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)), sA,
                               cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                               k_tile_start, k_tile_count, True, local_base, epochs_addr, stage_packs,
                               stage_slot)
        elif warp_idx == 1:
            self.push_dma_warp(bar_full, bar_empty,
                               cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)), sB,
                               cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                               k_tile_start, k_tile_count, False, local_base, epochs_addr, stage_packs,
                               stage_slot)
        elif warp_idx == 2:
            self.mma_warp(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                          tmem_base_ptr, acc_layout, self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                          k_tile_count)
        elif warp_idx >= 4:
            self.push_epilog_warp(bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                                  cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                                  cute.arch.thread_idx()[0] - 128, mC.element_type,
                                  fisk.utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank,
                                  staging, stage_slot, mc_base, rank, stage_packs, rows_total,
                                  cute.size(mC, mode=[0]), cute.size(mC, mode=[1]), bidx, n_idx)

    @cute.experimental.jit
    def push_dma_warp(self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
                      cta_v_map: cute.Layout, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
                      is_a: cutlass.Constexpr, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
                      stage_packs: cutlass.Int32, stage_slot):
        stages = self.num_ab_stage
        lane = cute.arch.lane_idx()
        dirty = cutlass.Int32(0)
        dirty_size = cutlass.Int32(0)
        if cutlass.const_expr(not is_a):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            # stage before the trigger; hand it to the epilogue (named barrier 2)
            cur = _ld_stage(epochs_addr)
            dirty = (cur + 2) % 3
            dirty_size = _ld_volatile_u32(epochs_addr + cutlass.Int64(4) * cutlass.Int64(2 + dirty))
            if lane == 0:
                stage_slot[0] = cur
            _bar_arrive(2, self.stage_bar_count)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))))
            cute_ext.tma_load(g_tile[None, None, k_tile_start + k_tile], s_tile[None, None, None, stage],
                              (bar_full + stage).value, cta_v_map=cta_v_map,
                              tma_operation_type=self.tma_op, update_expect_tx=False)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(not is_a):
            # clean this rank's dirty stage, spread over every CTA's B-DMA warp
            grid_x, grid_y, grid_z = cute.arch.grid_dim()
            bx, by, bz = cute.arch.block_idx()
            cta = bx + by * grid_x
            step = grid_x * grid_y * 32
            dirty_base = local_base + cutlass.Int64(dirty) * cutlass.Int64(stage_packs) * cutlass.Int64(16)
            for idx in cutlass.range(cta * 32 + lane, dirty_size, step, unroll=1):
                _st_sentinel16(dirty_base + cutlass.Int64(idx) * cutlass.Int64(16))
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def push_epilog_warp(self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                         gD_tile: cute.Tensor, epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr,
                         d_layout: cutlass.Constexpr, mailbox, bar_reduce, split_rank: cutlass.Int32,
                         staging, stage_slot, mc_base: cutlass.Int64, rank: cutlass.Int32,
                         stage_packs: cutlass.Int32, rows_total: cutlass.Int32, n_feat: cutlass.Int32,
                         m_tok: cutlass.Int32, bidx: cutlass.Int32, n_idx: cutlass.Int32):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        fisk._tcgen05_fence(before=False)
        acc_view = cute.make_tensor(cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
                                    acc_layout)[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            fisk.sm100_utils.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype,
                                              self.acc_dtype, epi_tile, False),
            acc_view)
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        fisk._tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        fisk._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
        values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
        if split_rank != fisk.OWNER_RANK:
            for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                fisk._store_shared_remote_v4(
                    rAcc[value_idx], rAcc[value_idx + 1], rAcc[value_idx + 2], rAcc[value_idx + 3],
                    mailbox.iterator + (split_rank - Int32(1)) * values_per_peer
                    + epi_tid * values_per_thread + value_idx,
                    bar_reduce, Int32(fisk.OWNER_RANK))
            _bar_sync(2, self.stage_bar_count)
        else:
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
            fisk._mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
            for peer in cutlass.range_constexpr(self.split_k - 1):
                for value_idx in cutlass.range_constexpr(values_per_thread):
                    rAcc[value_idx] = rAcc[value_idx] + mailbox[peer * values_per_peer
                                                                + epi_tid * values_per_thread + value_idx]
            rD.store(rAcc.load().to(c_dtype))
            # BF16 tile -> shared [token][feature], then multicast 16-byte packs
            cute_ext.partition_and_copy(thr_t2r, rD, staging)
            _bar_sync(3, self.epilog_threads)
            _bar_sync(2, self.stage_bar_count)
            stage_cur = stage_slot[0]
            row_packs = n_feat // 8
            tile_packs = self.cta_m // 8
            n_packs = self.cta_n * tile_packs
            sbase = staging.iterator.toint()
            rank_base = (cutlass.Int64(stage_cur) * cutlass.Int64(stage_packs)
                         + cutlass.Int64(rank) * cutlass.Int64(m_tok) * cutlass.Int64(row_packs))
            for it in cutlass.range_constexpr((n_packs + self.epilog_threads - 1) // self.epilog_threads):
                pack = it * self.epilog_threads + epi_tid
                tok = pack // tile_packs
                fp = pack % tile_packs
                gtok = n_idx * self.cta_n + tok
                col_pack = bidx * tile_packs + fp
                if pack < n_packs:
                    if gtok < m_tok:
                        # the last feature tile may be partial (N 2784 = 43.5 x 64)
                        if col_pack < row_packs:
                            if rank * m_tok + gtok < rows_total:
                                dst = rank_base + cutlass.Int64(gtok) * cutlass.Int64(row_packs) + cutlass.Int64(col_pack)
                                _push_pack(sbase + (tok * self.cta_m + fp * 8) * 2, mc_base + dst * cutlass.Int64(16))


@cute.experimental.jit
def _splitk_push_call(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
                      mc_base: cutlass.Int64, local_base: cutlass.Int64, epochs_addr: cutlass.Int64,
                      rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_total: cutlass.Int32,
                      stream: _cuda.CUstream):
    gemm_op(cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
            cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
            cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
            mc_base, local_base, epochs_addr, rank, stage_packs, rows_total, stream)


@functools.cache
def _compile_splitk(device_index: int, dtype, tactic, use_pdl: bool, leading_dims: tuple):
    with _torch.cuda.device(device_index):
        rep = fisk._make_compile_repr_tensors(dtype, False, *leading_dims)
        return cute_ext.compile(
            _splitk_push_call,
            QaPushSplitKKernel(tactic=tactic, use_pdl=use_pdl, arch=fisk._arch(device_index)),
            *rep[:3], cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), cutlass.Int32(0),
            cutlass.Int32(0), cutlass.Int32(0), _cuda.CUstream(_torch.cuda.current_stream().cuda_stream))


def run_qa_push_splitk(a: _torch.Tensor, b: _torch.Tensor, pdl: bool, tactic, mc_base: int, local_base: int,
                       epochs_addr: int, rank: int, stage_packs: int, rows_total: int) -> None:
    """run_qa_push for the fi_splitk tactic (17-32 rows per rank)."""
    m, k = a.shape
    n = b.shape[1]
    assert a.dtype == b.dtype == _torch.bfloat16 and a.stride() == (k, 1) and b.stride() == (1, k)
    assert n % 8 == 0 and tactic.split_k > 1
    # the output tensor only gives the kernel its shape/layout (never written)
    c = _torch.empty((m, n), dtype=a.dtype, device=a.device)
    fisk.validate_tactic(tactic, *fisk._validate_runtime_tensors(a, b, None, c),
                         smem_capacity=fisk._smem_capacity_bytes(a.get_device()))
    with _torch.cuda.device(a.device):
        tensors = fisk._to_cute_swap(a, b, c, None)
        compiled = _compile_splitk(a.get_device(), a.dtype, tactic, pdl, tensors[4])
        compiled(*tensors[:3], cutlass.Int64(mc_base), cutlass.Int64(local_base), cutlass.Int64(epochs_addr),
                 cutlass.Int32(rank), cutlass.Int32(stage_packs), cutlass.Int32(rows_total),
                 _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream))


__all__ = ["SplitKTactic", "WarpSplitKTactic", "run_qa_push", "run_qa_push_splitk", "validate_tactic"]
