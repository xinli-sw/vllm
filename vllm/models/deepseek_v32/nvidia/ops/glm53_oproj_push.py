# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer (https://github.com/flashinfer-ai/flashinfer),
# Copyright (c) 2023-2026 by FlashInfer team, licensed under the Apache License 2.0.
"""GLM-5.3 MID decode: o_proj GEMM with the TP reduce-scatter push folded into its epilogue.

On the sequence-parallel TP path the post-attention o_proj output (every row of the TP group) is
reduce-scattered, added to the residual and RMS-normed by one NVRTC kernel (ops/glm53_rs_norm.py)
that waits for o_proj, reads its output, pushes each shard to its owner rank's Lamport RS buffer,
polls, reduces, adds and norms. Here the o_proj epilogue stores its BF16 tile straight into the
owner ranks' current RS stage (sanitized 16-byte packs, slot `rank`, rows of shard d at peer d,
the SP padding rows as zeros), and the RS kernel runs in `pushed` mode (no PDL wait, no push).

The GEMM is FlashInfer 0.7.4's TGV kernel (tgv_gemm_cute_ext, the decode table's o_proj tactic
t21 / t23), copied: same tiles, CTAs, pipeline, FP32 accumulation and BF16 rounding (bit-identical
values). Changes: the PDL trigger moves from the A-DMA warp (before the PDL wait) to the B-DMA
warp after its wait and the RS stage read (handed to the epilogue through shared memory + named
barrier 2); the epilogue stages the tile in shared memory and pushes packs instead of storing.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch as _torch
from cutlass import Int32
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack

from flashinfer.gemm.kernels import tgv_gemm_cute_ext as fitgv

from .glm53_qa_push import _asm, _bar_arrive, _bar_sync, _ld_stage
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def _push_pack_unicast(saddr, gaddr, pad, *, loc=None, ip=None):
    # One 16-byte pack from shared memory to a (peer) global address, sentinel words sanitized to
    # 0 as the RS push does; pad >= 0 (row - in_rows) stores a zero pack (SP padding rows).
    _asm(None, [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip),
                pad.ir_value(loc=loc, ip=ip)],
         "{ .reg .b32 a, b, c, d; .reg .pred p, z;"
         " setp.ge.s32 z, $2, 0;"
         " ld.shared.v4.b32 {a, b, c, d}, [$0];"
         " setp.eq.b32 p, a, 0x80000000; selp.b32 a, 0, a, p;"
         " setp.eq.b32 p, b, 0x80000000; selp.b32 b, 0, b, p;"
         " setp.eq.b32 p, c, 0x80000000; selp.b32 c, 0, c, p;"
         " setp.eq.b32 p, d, 0x80000000; selp.b32 d, 0, d, p;"
         " @z mov.b32 a, 0; @z mov.b32 b, 0; @z mov.b32 c, 0; @z mov.b32 d, 0;"
         " st.global.v4.b32 [$1], {a, b, c, d}; }", "r,l,r")


ROW_PACKS = 6144 // 8  # RS rows are 6144 BF16


class OprojPushTgvKernel(fitgv.TgvGemmCuteExtKernel):
    def __init__(self, *, cta_m: int, cta_n: int, num_ab_stage: int, use_2cta: bool, use_pdl: bool,
                 arch: str) -> None:
        super().__init__(acc_dtype=cutlass.Float32, cta_m=cta_m, cta_n=cta_n, cta_k=fitgv._TGV_CUTE_EXT_CTA_K,
                         num_ab_stage=num_ab_stage, use_2cta=use_2cta, use_pdl=use_pdl, has_bias=False,
                         arch=arch)
        self.stage_bar_count = 32 + 128

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, peers: cute.Tensor,
                 epochs_addr: cutlass.Int64, rank: cutlass.Int32, stage_packs: cutlass.Int32,
                 rows_per_rank: cutlass.Int32, in_rows: cutlass.Int32, stream: _cuda.CUstream):
        grid = cute.round_up((cute.ceil_div(c.layout.shape[0], self.cta_m),
                              cute.ceil_div(c.layout.shape[1], self.cta_n), c.layout.shape[2]),
                             self.cluster_shape)
        self.kernel(a, b, c, peers, epochs_addr, rank, stage_packs, rows_per_rank, in_rows).launch(
            grid=grid, block=(self.threads_per_cta, 1, 1), cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_capacity), stream=stream, use_pdl=self.pdl_launch)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, peers: cute.Tensor,
               epochs_addr: cutlass.Int64, rank: cutlass.Int32, stage_packs: cutlass.Int32,
               rows_per_rank: cutlass.Int32, in_rows: cutlass.Int32):
        DMA_Stage = self.num_ab_stage
        sm100_utils = fitgv.sm100_utils
        utils = fitgv.utils
        a_major = utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = utils.LayoutEnum.from_tensor(mB).mma_major_mode()
        ab_dtype = mA.element_type
        c_dtype = mC.element_type
        d_layout = utils.LayoutEnum.from_tensor(mC)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(ab_dtype, ab_dtype, a_major, b_major, self.acc_dtype,
                                                       self.cta_group, self.mma_tiler_mn)
        num_mma_ctas = cute.size(tiled_mma.thr_id.shape)
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = self.cta_k // mma_inst_shape_k
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_tiler_mk = (self.cta_m, self.cta_k)
        b_tiler_nk = (self.cta_n // num_mma_ctas, self.cta_k)
        c_tiler_mn = (self.cta_m, self.cta_n)
        bidx, bidy, bidz = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        leader_rank = cutlass.Int32(0)
        if cutlass.const_expr(self.use_2cta):
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader = cta_rank_in_cluster == 0
        else:
            cta_rank_in_cluster = leader_rank
            is_leader = cutlass.Boolean(True)
        sA = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, DMA_Stage),
                               alignment=1024)
        sB = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, DMA_Stage),
                               alignment=1024)
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)

        def _bar(n):
            return cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n), alignment=8).iterator
        bar_full = _bar(DMA_Stage)
        bar_empty = _bar(DMA_Stage)
        bar_tma_epilog = _bar(1)
        bar_mma_epilog = _bar(1)
        bar_tmem_alloc = _bar(1)
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
                                          alignment=4).iterator
        # RS stage slot + BF16 staging tile [token][feature]
        stage_slot = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16)
        staging = cute_ext.allocate(c_dtype, cute.AddressSpace.smem,
                                    cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                                    alignment=128)
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_full + i, 2 * num_mma_ctas)
                for i in range(DMA_Stage):
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 32 + 128)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()
        k_tile_count = cute.ceil_div(cute.size(mA, mode=[1]), self.cta_k)
        a_cta_v_map = cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A")
        b_cta_v_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
        gA_tile = cute.local_tile(mA, a_tiler_mk, (bidx, None, bidz))
        if cutlass.const_expr(self.use_2cta):
            gB_n_idx = bidy * num_mma_ctas + cta_rank_in_cluster
        else:
            gB_n_idx = bidy
        gB_tile = cute.local_tile(mB, b_tiler_nk, (gB_n_idx, None, bidz))
        gD_tile = cute.local_tile(mC, c_tiler_mn, (bidx, bidy, bidz))
        if cutlass.const_expr(self.use_2cta):
            cute.arch.cluster_wait()
        if warp_idx == 0:
            self.push_dma_a_warp(bar_full, bar_empty, leader_rank, gA_tile, sA, a_cta_v_map, k_tile_count)
        elif warp_idx == 1:
            self.push_dma_b_warp(bar_full, bar_empty, leader_rank, gB_tile, sB, b_cta_v_map, k_tile_count,
                                 epochs_addr, stage_slot)
        elif warp_idx == 2:
            self.mma_warp(is_leader, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                          tmem_base_ptr, acc_layout, mma_inst_tile_k, k_tile_count)
        elif warp_idx >= 4:
            self.push_epilog_warp(bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, gD_tile, tidx - 128,
                                  c_dtype, d_layout, staging, stage_slot, peers, rank, stage_packs,
                                  rows_per_rank, in_rows, bidx, bidy)

    @cute.experimental.jit
    def push_dma_a_warp(self, bar_full, bar_empty, leader_rank: cutlass.Int32, gA_tile: cute.Tensor,
                        sA: cute.Tensor, a_cta_v_map: cute.Layout, k_tile_count: cutlass.Int32):
        # FlashInfer's dma_a_warp without its PDL trigger (moved to the B-DMA warp)
        DMA_Stage = self.num_ab_stage
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage, cute.size_in_bytes(sA.element_type, cute.slice_(sA.layout, (None, None, None, 0))),
                    peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None)
            cute_ext.tma_load(gA_tile[None, None, k_tile], sA[None, None, None, stage], (bar_full + stage).value,
                              cta_v_map=a_cta_v_map, tma_operation_type=self.tma_op, update_expect_tx=False)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1
        for k_tile in cutlass.range(DMA_Stage, unroll=1):
            stage = (k_tile + k_tile_count) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def push_dma_b_warp(self, bar_full, bar_empty, leader_rank: cutlass.Int32, gB_tile: cute.Tensor,
                        sB: cute.Tensor, b_cta_v_map: cute.Layout, k_tile_count: cutlass.Int32,
                        epochs_addr: cutlass.Int64, stage_slot):
        DMA_Stage = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # the RS stage before the trigger (the dependent RS kernel advances the epoch)
        cur = _ld_stage(epochs_addr)
        if cute.arch.lane_idx() == 0:
            stage_slot[0] = cur
        _bar_arrive(2, self.stage_bar_count)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage, cute.size_in_bytes(sB.element_type, cute.slice_(sB.layout, (None, None, None, 0))),
                    peer_cta_rank_in_cluster=leader_rank if self.use_2cta else None)
            cute_ext.tma_load(gB_tile[None, None, k_tile], sB[None, None, None, stage], (bar_full + stage).value,
                              cta_v_map=b_cta_v_map, tma_operation_type=self.tma_op, update_expect_tx=False)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1
        for k_tile in cutlass.range(DMA_Stage, unroll=1):
            stage = (k_tile + k_tile_count) % DMA_Stage
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == (DMA_Stage - 1):
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def push_epilog_warp(self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                         gD_tile: cute.Tensor, epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr,
                         d_layout: cutlass.Constexpr, staging, stage_slot, peers: cute.Tensor,
                         rank: cutlass.Int32, stage_packs: cutlass.Int32, rows_per_rank: cutlass.Int32,
                         in_rows: cutlass.Int32, bidx: cutlass.Int32, bidy: cutlass.Int32):
        sm100_utils = fitgv.sm100_utils
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_view = cute.make_tensor(tmem_ptr, acc_layout)[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        copy_atom_t2r = sm100_utils.get_tmem_load_op((self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype,
                                                     self.acc_dtype, epi_tile, self.use_2cta)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(copy_atom_t2r, acc_view)
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        rD.store(rAcc.load().to(c_dtype))
        # tile -> shared [token][feature], then 16-byte packs to the owner ranks' RS stage
        cute_ext.partition_and_copy(thr_t2r, rD, staging)
        _bar_sync(3, 128)
        _bar_sync(2, self.stage_bar_count)
        stage_cur = stage_slot[0]
        tile_packs = self.cta_m // 8
        n_packs = self.cta_n * tile_packs
        sbase = staging.iterator.toint()
        size_per_rank = rows_per_rank * ROW_PACKS
        total_rows = rows_per_rank * 4
        for it in cutlass.range_constexpr((n_packs + 127) // 128):
            pack = it * 128 + epi_tid
            tok = pack // tile_packs
            fp = pack % tile_packs
            row = bidy * self.cta_n + tok
            col_pack = bidx * tile_packs + fp
            if pack < n_packs:
                if row < total_rows:
                    if col_pack < ROW_PACKS:
                        d = row // rows_per_rank
                        pbase = peers[d]
                        dst = (cutlass.Int64(stage_cur) * cutlass.Int64(stage_packs)
                               + cutlass.Int64(rank) * cutlass.Int64(size_per_rank)
                               + cutlass.Int64(row - d * rows_per_rank) * cutlass.Int64(ROW_PACKS)
                               + cutlass.Int64(col_pack))
                        _push_pack_unicast(sbase + (tok * self.cta_m + fp * 8) * 2,
                                           pbase + dst * cutlass.Int64(16), row - in_rows)


@functools.cache
def _compile(device_index: int, tactic: int, use_pdl: bool, leading: tuple):
    cta_m, cta_n, stages, use_2cta = fitgv._resolve_tactic(tactic)
    with _torch.cuda.device(device_index):
        gemm = OprojPushTgvKernel(cta_m=cta_m, cta_n=cta_n, num_ab_stage=stages, use_2cta=use_2cta,
                                  use_pdl=use_pdl, arch="sm_100")
        a_, b_, c_, _ = fitgv._make_compile_repr_tensors(_torch.bfloat16, False, *leading)
        peers = from_dlpack(_torch.zeros(4, dtype=_torch.int64, device="cuda"), assumed_align=16)
        return cute_ext.compile(_oproj_push_call, gemm, a_, b_, c_, peers, cutlass.Int64(0), cutlass.Int32(0),
                                cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), fitgv.make_fake_stream())


@cute.experimental.jit
def _oproj_push_call(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor,
                     peers: cute.Tensor, epochs_addr: cutlass.Int64, rank: cutlass.Int32,
                     stage_packs: cutlass.Int32, rows_per_rank: cutlass.Int32, in_rows: cutlass.Int32,
                     stream: _cuda.CUstream):
    gemm_op(cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
            cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
            cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
            peers, epochs_addr, rank, stage_packs, rows_per_rank, in_rows, stream)


def run_oproj_push(x: _torch.Tensor, w_t: _torch.Tensor, tactic: int, pdl: bool, peers: _torch.Tensor,
                   epochs_rs_addr: int, rank: int, stage_packs: int, rows_per_rank: int) -> None:
    """x [M, K] @ w_t [K, 6144] (TP rows of the group, M <= 4 * rows_per_rank): every row's BF16 output
    goes to its owner rank's current RS stage at slot `rank` (rows >= M up to 4 * rows_per_rank as
    zeros); nothing is written locally. Pair with LamportRsNorm(..., pushed=True)."""
    m, k = x.shape
    n = w_t.shape[1]
    assert n == 6144 and x.dtype == w_t.dtype == _torch.bfloat16 and x.is_contiguous()
    assert m <= 4 * rows_per_rank and peers.dtype == _torch.int64 and peers.numel() == 4
    out = _torch.empty((m, n), dtype=x.dtype, device=x.device)  # layout only (never written)
    a_, b_, c_, _, leading = fitgv._to_cute_swap(x, w_t, out, None)
    with _torch.cuda.device(x.device):
        compiled = _compile(x.get_device(), int(tactic), bool(pdl), leading)
        compiled(a_, b_, c_, from_dlpack(peers, assumed_align=16), cutlass.Int64(epochs_rs_addr),
                 cutlass.Int32(rank), cutlass.Int32(stage_packs), cutlass.Int32(rows_per_rank), cutlass.Int32(m),
                 _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream))


__all__ = ["run_oproj_push"]
