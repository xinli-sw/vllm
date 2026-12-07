# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# The persistent GEMM is derived from FlashInfer 0.7.4 flashinfer/gemm/kernels/bmm_fp8_blackwell.py
# (PersistentDenseGemmKernel, BSD-3-Clause) and epilogue_utils.py epilogue_tma_store_scaled (Apache-2.0).
# Adapted from FlashInfer (https://github.com/flashinfer-ai/flashinfer),
# Copyright (c) 2023-2026 by FlashInfer team, licensed under the Apache License 2.0.
#
# The notice of the BSD-3-Clause code (PersistentDenseGemmKernel) follows.
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""VLLM_GLM53_PGLUE qpack: the absorbed-MLA query for PREFILL rows (P trays, 64 heads) without the
BF16 round trip.

Stock: ``ql_nope = bmm(q_nope, W_UK_T)`` (cuBLAS, BF16 out: 64 KB/token written) then ``fused_q`` reads it back
(64 KB/token) and packs ``mqa[t, h, :512] = e4m3(f32(ql_nope) * (1 / q_scale))``, plus the RoPE'd q_pe in
``mqa[t, h, 512:]`` and the indexer query. Here:

* ``UkqPrefillGemm``: a persistent warp-specialized tcgen05 BMM (TMA loads, 2 TMEM accumulator stages, TMA-store
  epilogue) whose epilogue rounds the FP32 accumulator to BF16 (the cuBLAS output value), scales by 1 / q_scale and
  converts to E4M3 straight into ``mqa[:, :, :512]``. FP32 accumulation in K order over K = 16 MMA steps, as the
  vendored decode kernel that matches cuBLAS bit for bit;
* ``FusedQRopeKernel``: fused_q's CuTe kernel minus the NoPE pack (RoPE'd q_pe -> ``mqa[:, :, 512:]`` and, on indexer
  layers, the indexer query), the same per-element code.

Exactness is checked by a kernel test (mqa / index_q_fp8 / index_weights_out byte-equal to the
stock pair on real weights at 1K-16K rows).
"""

from __future__ import annotations

import functools
from typing import Literal, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import Int32
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils.gemm.sm100 import (
    epilogue_smem_copy_and_partition,
    epilogue_tmem_copy_and_partition,
    transform_partitioned_tensor_layout,
)
from cutlass.utils.static_persistent_tile_scheduler import StaticPersistentTileScheduler

from .fused_q_cutedsl import FusedQKernel, _make_fake_tensor


def _compute_stages(tiled_mma, mma_tiler_mnk, a_dtype, b_dtype, c_dtype, smem_capacity, occupancy, c_smem_layout):
    """(ACC stages, A/B stages, C stages) for the TMA-store epilogue (bmm_fp8_blackwell._compute_stages)."""
    num_acc_stage = 2
    num_c_stage = 2
    a_one = utils.sm100.make_smem_layout_a(tiled_mma, mma_tiler_mnk, a_dtype, 1)
    b_one = utils.sm100.make_smem_layout_b(tiled_mma, mma_tiler_mnk, b_dtype, 1)
    ab_bytes_per_stage = cute.size_in_bytes(a_dtype, a_one) + cute.size_in_bytes(b_dtype, b_one)
    mbar_helpers_bytes = 1024
    c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout)
    c_bytes = c_bytes_per_stage * num_c_stage
    num_ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)) // ab_bytes_per_stage
    num_c_stage += (
        smem_capacity - occupancy * ab_bytes_per_stage * num_ab_stage - occupancy * (mbar_helpers_bytes + c_bytes)
    ) // (occupancy * c_bytes_per_stage)
    return num_acc_stage, num_ab_stage, num_c_stage


class UkqPrefillGemm:
    """C[m, n, l] = e4m3(f32(bf16(sum_k A[m, k, l] B[n, k, l])) * (1 / q_scale)): FlashInfer's persistent dense
    BMM (bmm_fp8_blackwell.PersistentDenseGemmKernel, TMA-store epilogue) with BF16 operands and the stock
    W_UK + fused_q output rounding in the epilogue."""

    def __init__(
        self,
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        swizzle_size: int = 1,
        raster_along: Literal["m", "n"] = "m",
        use_tma_store: bool = True,
        epi_n: int = 64,
        l_fastest: bool = False,
        epi_warps: int = 4,
    ):
        self.acc_dtype = cutlass.Float32
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along = raster_along
        self.mma_tiler_mn = mma_tiler_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        # TMA store: the stock CUTLASS epilogue (smem staging, two named barriers per subtile); direct: every
        # epilogue thread stores its own row segments (16-byte vectors, rows predicated on M) with no smem round trip.
        self.use_tma_store = use_tma_store
        self.epi_n = epi_n
        # l_fastest: work tiles ordered (l, n, m) little-endian, i.e. consecutive tiles = the same token tile of
        # consecutive heads, so concurrent CTAs read whole q rows (32 KB per token) instead of one head's 384 B of
        # every token (DRAM row-buffer locality); the CUTLASS scheduler then runs over a flattened 1-D tile space.
        self.l_fastest = l_fastest
        self.arch = "sm_100"
        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE
        self.occupancy = 1
        # epi_warps 8 (direct-store epilogue only): two warpgroups over the same 128 TMEM lanes, each converting and
        # storing every other column subtile (the epilogue, not the MMA, bounds this K = 192 GEMM).
        assert epi_warps == 4 or (epi_warps == 8 and not use_tma_store), epi_warps
        self.epi_warps = epi_warps
        self.epilogue_warp_id = tuple(range(epi_warps))
        self.mma_warp_id = epi_warps
        self.tma_warp_id = epi_warps + 1
        self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, *self.epilogue_warp_id))
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3

    def _create_tiled_mma(self):
        return utils.sm100.make_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )

    def _setup_attributes(self):
        tiled_mma = self._create_tiled_mma()
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        if cutlass.const_expr(self.use_tma_store):
            self.epi_tile = utils.sm100.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk, self.use_2cta_instrs, self.c_layout, self.c_dtype
            )
        else:
            self.epi_tile = (self.cta_tile_shape_mnk[0], self.epi_n)
        c_smem_layout = utils.sm100.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)
        self.smem_capacity = utils.get_smem_capacity_in_bytes()
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = _compute_stages(
            tiled_mma, self.mma_tiler, self.a_dtype, self.b_dtype, self.c_dtype, self.smem_capacity,
            self.occupancy, c_smem_layout,
        )
        if cutlass.const_expr(not self.use_tma_store):
            # no C staging: give its shared memory back to the A/B pipeline
            self.num_c_stage = 0
            a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one)
            self.num_ab_stage = (self.smem_capacity - 1024) // ab_bytes
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.c_smem_layout_staged = None
        if cutlass.const_expr(self.use_tma_store):
            self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=self.arch)

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, q_scale: cute.Tensor,
                 max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        tiled_mma = self._create_tiled_mma()
        self._setup_attributes()
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size
        tma_atom_c = None
        tma_tensor_c = c
        if cutlass.const_expr(self.use_tma_store):
            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
            )
        c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        num_n_tiles = Int32(num_ctas_mnl[1])
        num_l = Int32(num_ctas_mnl[2])
        if cutlass.const_expr(self.l_fastest):
            # whole MMA tiles (2-CTA: CTA pairs) over (m, n, l), each pair = one cluster of the flattened space
            num_mma_m = (num_ctas_mnl[0] + atom_thr_size - 1) // atom_thr_size
            sched_shape = (num_mma_m * atom_thr_size * num_ctas_mnl[1] * num_ctas_mnl[2], 1, 1)
        else:
            sched_shape = num_ctas_mnl
        self.tile_sched_params = utils.PersistentTileSchedulerParams(
            sched_shape, (*self.cluster_shape_mn, 1), self.swizzle_size, self.raster_along == "m"
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(self.tile_sched_params, max_active_clusters)
        self.kernel(
            tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c,
            self.cluster_layout_vmnk, self.a_smem_layout_staged, self.b_smem_layout_staged,
            self.c_smem_layout_staged, self.epi_tile, self.tile_sched_params, q_scale, num_n_tiles, num_l,
        ).launch(grid=grid, block=[self.threads_per_cta, 1, 1], cluster=(*self.cluster_shape_mn, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        q_scale: cute.Tensor,
        num_n_tiles: Int32,
        num_l: Int32,
    ):
        # fused_q: inv_scale = 1.0 / q_scale[0]; nope = e4m3(f32(bf16) * inv_scale)
        inv_scale = 1.0 / q_scale[0]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(self.use_tma_store):
                cpasync.prefetch_descriptor(tma_atom_c)
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem_dealloc_barrier = None
        if cutlass.const_expr(not self.use_tma_store):
            tmem_dealloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_dealloc_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
            )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = smem.allocate_tensor(element_type=self.a_dtype, layout=a_smem_layout_staged.outer, byte_alignment=128,
                                  swizzle=a_smem_layout_staged.inner)
        sB = smem.allocate_tensor(element_type=self.b_dtype, layout=b_smem_layout_staged.outer, byte_alignment=128,
                                  swizzle=b_smem_layout_staged.inner)
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        k_tile_cnt = cute.size(gA_mkl, mode=[3])
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, block_in_cluster_coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, block_in_cluster_coord_vmnk[1], b_cta_layout, cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if warp_idx == self.tma_warp_id:
            # the operands are produced by the preceding kernels (q_b GEMM): wait for them
            cute.arch.griddepcontrol_wait()
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            while work_tile.is_valid_tile:
                mma_tile_coord_mnl = self._tile_coord(work_tile.tile_idx, tiled_mma, num_n_tiles, num_l)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]
                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()
                for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                    cute.copy(tma_atom_a, tAgA_slice[(None, handle.count)], tAsA[(None, handle.index)],
                              tma_bar_ptr=handle.barrier, mcast_mask=a_full_mcast_mask)
                    cute.copy(tma_atom_b, tBgB_slice[(None, handle.count)], tBsB[(None, handle.index)],
                              tma_bar_ptr=handle.barrier, mcast_mask=b_full_mcast_mask)
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = ab_producer.try_acquire()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            while work_tile.is_valid_tile:
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer.reset()
                peek_ab_full_status = cutlass.Boolean(1)
                if is_leader_cta:
                    peek_ab_full_status = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        tile_crd = (None, None, None, handle.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                        handle.release()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_full_status = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        sC = None
        if cutlass.const_expr(self.use_tma_store):
            sC = smem.allocate_tensor(element_type=self.c_dtype, layout=c_smem_layout_staged.outer,
                                      byte_alignment=128, swizzle=c_smem_layout_staged.inner)
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            if cutlass.const_expr(self.use_tma_store):
                self.epilogue(tidx, warp_idx, acc_pipeline, tiled_mma, tma_atom_c, tCtAcc_base, sC, tCgC, epi_tile,
                              tile_sched, inv_scale, num_n_tiles, num_l)
            else:
                cC = cute.make_identity_tensor(mC_mnl.shape)
                gcC = cute.local_tile(cC, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
                tCcC = thr_mma.partition_C(gcC)
                self.epilogue_direct(tidx % 128, tidx // 128, acc_pipeline, tiled_mma, tCtAcc_base, tCgC, tCcC, mC_mnl,
                                     epi_tile, tile_sched, tmem_dealloc_barrier, inv_scale, num_n_tiles, num_l)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.jit
    def _tile_coord(self, tile_idx, tiled_mma: cute.TiledMma, num_n_tiles: Int32, num_l: Int32):
        """(m, n, l) MMA-tile coordinate of a scheduler work tile (flattened 1-D space when l_fastest)."""
        if cutlass.const_expr(self.l_fastest):
            lin = tile_idx[0] // cute.size(tiled_mma.thr_id.shape)
            l_idx = lin % num_l
            rest = lin // num_l
            return (rest // num_n_tiles, rest % num_n_tiles, l_idx)
        else:
            return (tile_idx[0] // cute.size(tiled_mma.thr_id.shape), tile_idx[1], tile_idx[2])

    @cute.jit
    def epilogue(self, epi_tidx: Int32, warp_idx: Int32, acc_pipeline, tiled_mma: cute.TiledMma,
                 tma_atom_c: cute.CopyAtom, tCtAcc_base: cute.Tensor, sC: cute.Tensor, tCgC_base: cute.Tensor,
                 epi_tile: cute.Tile, tile_sched: StaticPersistentTileScheduler, inv_scale: Float32,
                 num_n_tiles: Int32, num_l: Int32):
        """epilogue_utils.epilogue_tma_store_scaled with the stock rounding: e4m3(f32(bf16(acc)) * inv_scale)."""
        tCgC = transform_partitioned_tensor_layout(tCgC_base)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self, epi_tidx, tCtAcc, tCgC, epi_tile, self.use_2cta_instrs
        )
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
            self, tiled_copy_t2r, tTR_rC, epi_tidx, sC
        )
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
            tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(tCgC_epi, 0, 2)
        )
        acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id))
        c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.num_c_stage, producer_group=c_producer_group)
        epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            mma_tile_coord_mnl = self._tile_coord(work_tile.tile_idx, tiled_mma, num_n_tiles, num_l)
            bSG_gC = bSG_gC_partitioned[(None, None, None, *mma_tile_coord_mnl)]
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
            acc_pipeline.consumer_wait(acc_consumer_state)
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
            bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
            subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
            num_prev_subtiles = tile_sched.num_tiles_executed * subtile_cnt
            for subtile_idx in range(subtile_cnt):
                tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                # stock: cuBLAS rounds the FP32 accumulator to BF16; fused_q then e4m3(f32(bf16) * (1 / q_scale))
                acc_vec = (acc_vec.to(BFloat16).to(Float32) * inv_scale).to(self.c_dtype)
                tRS_rC.store(acc_vec)
                c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                cute.arch.fence_proxy("async.shared", space="cta")
                epilog_sync_barrier.arrive_and_wait()
                if warp_idx == self.epilogue_warp_id[0]:
                    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
                    c_pipeline.producer_commit()
                    c_pipeline.producer_acquire()
                epilog_sync_barrier.arrive_and_wait()
            epilog_sync_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        c_pipeline.producer_tail()

    @cute.jit
    def epilogue_direct(self, epi_tidx: Int32, warp_group: Int32, acc_pipeline, tiled_mma: cute.TiledMma,
                        tCtAcc_base: cute.Tensor, tCgC_base: cute.Tensor, tCcC_base: cute.Tensor, mC_mnl: cute.Tensor,
                        epi_tile: cute.Tile, tile_sched: StaticPersistentTileScheduler, tmem_dealloc_barrier,
                        inv_scale: Float32, num_n_tiles: Int32, num_l: Int32):
        """epilogue_utils.epilogue_scaled (direct stores, rows predicated on M) with the stock rounding."""
        from cutlass.cute.nvgpu.common import CacheEvictionPriority
        from cutlass.cutlass_dsl import Boolean

        tCgC = transform_partitioned_tensor_layout(tCgC_base)
        tCtAcc = transform_partitioned_tensor_layout(tCtAcc_base)
        tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
            self, epi_tidx, tCtAcc, tCgC, epi_tile, self.use_2cta_instrs
        )
        gC_epi = cute.flat_divide(tCgC, epi_tile)
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
        tTR_gC_partitioned = thr_copy_t2r.partition_D(gC_epi)
        wg = warp_group
        tTR_rC = cute.make_rmem_tensor(tTR_gC_partitioned[(None, None, None, 0, 0, 0, 0, 0)].shape, self.c_dtype)
        mclD = cute.max_common_layout(tTR_rC.layout, tTR_gC_partitioned[(None, None, None, 0, 0, 0, 0, 0)].layout)
        num_bits_per_copy = min(tTR_gC_partitioned.iterator.alignment * 8, cute.size(mclD) * self.c_dtype.width, 128)
        simt_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.c_dtype, num_bits_per_copy=num_bits_per_copy,
                                        l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE)
        tCcC = transform_partitioned_tensor_layout(tCcC_base)
        cC_epi = cute.flat_divide(tCcC, epi_tile)
        tTR_cC_partitioned = thr_copy_t2r.partition_D(cC_epi)
        acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            tile_sched.advance_to_next_work()
            next_work_tile = tile_sched.get_current_work()
            mma_tile_coord_mnl = self._tile_coord(work_tile.tile_idx, tiled_mma, num_n_tiles, num_l)
            tTR_gC = tTR_gC_partitioned[(None, None, None, None, None, *mma_tile_coord_mnl)]
            tTR_cC = tTR_cC_partitioned[(None, None, None, None, None, *mma_tile_coord_mnl)]
            tTR_cC = cute.group_modes(tTR_cC, 3, cute.rank(tTR_cC))
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
            acc_pipeline.consumer_wait(acc_consumer_state)
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
            tTR_gC = cute.group_modes(tTR_gC, 3, cute.rank(tTR_gC))
            subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
            n_wg = self.epi_warps // 4
            for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                if subtile_idx % n_wg == wg:
                    tTR_gC_subtile = tTR_gC[(None, None, None, subtile_idx)]
                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                    if subtile_idx >= subtile_cnt - n_wg:
                        # this warpgroup's last subtile of the tile: release its share of the accumulator stage
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                    acc_vec = tTR_rAcc.load()
                    acc_vec = (acc_vec.to(BFloat16).to(Float32) * inv_scale).to(self.c_dtype)
                    tTR_rC.store(acc_vec)
                    tTR_cC_subtile = tTR_cC[(None, None, None, subtile_idx)]
                    pred_C_shape = (1, *tTR_cC_subtile.shape[1:])
                    pred_C = cute.make_rmem_tensor(pred_C_shape, Boolean)
                    for m_idx in range(tTR_cC_subtile.shape[1]):
                        for n_idx in range(tTR_cC_subtile.shape[2]):
                            vector_first_coord = tTR_cC_subtile[(0, m_idx, n_idx)]
                            pred_C[(0, m_idx, n_idx)] = cute.elem_less(vector_first_coord, mC_mnl.shape)
                    cute.copy(simt_atom, tTR_rC, tTR_gC_subtile, pred=pred_C)
            acc_consumer_state.advance()
            work_tile = next_work_tile
        tmem_dealloc_barrier.arrive_and_wait()


@cute.jit
def _bmm(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, q_scale: cute.Tensor,
         max_active_clusters: cutlass.Constexpr, stream: cuda.CUstream):
    """a (l, m, k), b (l, k, n), c (l, m, n) -> the kernel's (m, k, l), (n, k, l), (m, n, l)."""
    a = cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0]))
    b = cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0]))
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(a, b, c, q_scale, max_active_clusters, stream)


#: (mma_tiler_mn, cluster_shape_mn, use_2cta_instrs, swizzle, raster[, use_tma_store, epi_n])
DEFAULT_CONFIG = ((256, 256), (2, 1), True, 1, "m")


def _fake3(dtype, divisibility):
    """(l, m, k)-style 3-D fake tensor: symbolic shape and outer strides, unit inner stride."""
    shape = (cute.sym_int(), cute.sym_int(), cute.sym_int())
    stride = (cute.sym_int64(divisibility=divisibility), cute.sym_int64(divisibility=divisibility), 1)
    return cute.runtime.make_fake_tensor(dtype, shape, stride, assumed_align=16)


@functools.cache
def _compiled(config: tuple):
    tiler, cluster, two_cta, swizzle, raster = config[:5]
    tma_store = config[5] if len(config) > 5 else True
    epi_n = config[6] if len(config) > 6 else 64
    l_fastest = config[7] if len(config) > 7 else False
    epi_warps = config[8] if len(config) > 8 else 4
    gemm = UkqPrefillGemm(two_cta, tiler, cluster, swizzle, raster, tma_store, epi_n, l_fastest, epi_warps)
    a = _fake3(BFloat16, 8)
    b = _fake3(BFloat16, 8)
    c = _fake3(cutlass.Float8E4M3FN, 16)
    qs = cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    max_active = utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
    return cute.compile(_bmm, gemm, a, b, c, qs, max_active, stream, options="--enable-tvm-ffi")


def run_gemm(q_nope: torch.Tensor, w_uk_t: torch.Tensor, mqa: torch.Tensor, q_scale: torch.Tensor,
             config: tuple = DEFAULT_CONFIG) -> None:
    """mqa[:, :, :512] = e4m3(bf16(q_nope @ W_UK_T) / q_scale). q_nope [T, H, 192] (unit inner stride), w_uk_t
    [H, 192, 512] (unit inner stride), mqa [T, H, 576] float8_e4m3fn."""
    a = q_nope.transpose(0, 1)  # (l, m, k)
    c = mqa[:, :, : w_uk_t.shape[2]].transpose(0, 1)  # (l, m, n)
    _compiled(config)(a, w_uk_t, c, q_scale.view(1))


# ----------------------------------------------------------------------------------- RoPE / indexer part
class FusedQRopeKernel(FusedQKernel):
    """fused_q_cutedsl's kernel without the NoPE pack: mqa[t, h, 512:576] = e4m3(rope(q_pe) / q_scale) (+ the indexer
    query on indexer layers), the per-element code of FusedQKernel.mqa verbatim (only the NoPE load / convert / store
    is dropped)."""

    @cute.jit
    def mqa(self, positions: cute.Tensor, q_pe: cute.Tensor, q_pe_rope_cache: cute.Tensor, ql_nope: cute.Tensor,
            q_scale: cute.Tensor, mqa_output: cute.Tensor, token_id, group_id):
        tid, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.make_warp_uniform(tid // 32)
        lane_id = tid % 32
        head_id = group_id * self.num_warps + warp_id
        cute.arch.griddepcontrol_wait()
        pos = positions[token_id]
        inv_scale = 1.0 / q_scale[0]
        from cutlass import Float8E4M3FN, Uint8, Uint16, Uint32

        from vllm.cute_utils import cvt

        cp_op = cute.nvgpu.CopyUniversalOp()
        cp_4B = cute.make_copy_atom(cp_op, Uint32, num_bits_per_copy=32)
        cp_2B = cute.make_copy_atom(cp_op, Uint8, num_bits_per_copy=16)
        rQ_rope_bf16 = cute.make_rmem_tensor(2, BFloat16)
        src_q_rope = cute.local_tile(q_pe[token_id, head_id, None], (2,), (lane_id,))
        cute.copy(cp_4B, src_q_rope, rQ_rope_bf16)
        rCos_raw = q_pe_rope_cache[pos, 0 + lane_id]
        rSin_raw = q_pe_rope_cache[pos, 32 + lane_id]
        rQ_rope_f32 = cvt.bf16x2_to_fp32x2(rQ_rope_bf16)
        rCos = rCos_raw.to(Float32)
        rSin = rSin_raw.to(Float32)
        r0 = (rQ_rope_f32[0] * rCos - rQ_rope_f32[1] * rSin) * inv_scale
        r1 = (rQ_rope_f32[1] * rCos + rQ_rope_f32[0] * rSin) * inv_scale
        cute.arch.griddepcontrol_launch_dependents()
        rQ_rope_f8 = cute.make_rmem_tensor(2, Float8E4M3FN)
        cute.recast_tensor(rQ_rope_f8, Uint16)[0] = cvt.fp32x2_to_fp8x2(r0, r1)
        dst_Q_rope = cute.local_tile(mqa_output[token_id, head_id, None], (2,), (256 + lane_id,))
        cute.copy(cp_2B, rQ_rope_f8, dst_Q_rope)


@functools.cache
def _compiled_rope(num_heads: int, rope_type, idx_dim: int, num_idx_heads: int, idx_rope_type, idx_weights_type,
                   index_rope_interleave: bool):
    from cutlass import Float8E4M3FN, Int64

    num_tokens = cute.sym_int()
    max_pos = cute.sym_int()
    positions = _make_fake_tensor(Int64, (num_tokens,), divisibility=1)
    q_pe = _make_fake_tensor(BFloat16, (num_tokens, num_heads, 64), divisibility=16)
    rope_cache = _make_fake_tensor(rope_type, (max_pos, 64), divisibility=8)
    # the NoPE source is never read: its own symbolic dims, a [1, 1, 512] dummy at run time
    ql_nope = _make_fake_tensor(BFloat16, (cute.sym_int(), cute.sym_int(), 512), divisibility=16)
    q_scale = _make_fake_tensor(Float32, (1,), divisibility=4)
    mqa_output = _make_fake_tensor(Float8E4M3FN, (num_tokens, num_heads, 576), divisibility=16)
    if idx_rope_type is not None:
        index_q = _make_fake_tensor(BFloat16, (num_tokens, num_idx_heads, idx_dim), divisibility=16)
        index_rope_cache = _make_fake_tensor(idx_rope_type, (max_pos, 64), divisibility=8)
        index_weights = _make_fake_tensor(idx_weights_type, (num_tokens, num_idx_heads), divisibility=8)
        index_q_fp8 = _make_fake_tensor(Float8E4M3FN, (num_tokens, num_idx_heads, idx_dim), divisibility=16)
        index_weights_out = _make_fake_tensor(Float32, (num_tokens, num_idx_heads), divisibility=4)
    else:
        index_q = index_rope_cache = index_q_fp8 = None
        index_weights = index_weights_out = None
    kernel = FusedQRopeKernel(64, 512, num_heads, idx_dim, num_idx_heads, index_rope_interleave)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(kernel, positions, q_pe, rope_cache, ql_nope, q_scale, mqa_output, index_q,
                        index_rope_cache, index_weights, index_q_fp8, index_weights_out, Float32(0.0), stream,
                        options="--enable-tvm-ffi")


@functools.cache
def _dummy_nope(device_index: int) -> torch.Tensor:
    return torch.zeros(1, 1, 512, dtype=torch.bfloat16, device=f"cuda:{device_index}")


def run_rope(positions, q_pe, rope_cache, q_scale, mqa, idx_q=None, idx_rope_cache=None, idx_weights=None,
             idx_weights_softmax_scale=0.0, idx_weights_head_scale=0.0, idx_q_fp8=None, idx_weights_out=None,
             index_rope_interleave=True) -> None:
    """fused_q_cutedsl(..., quantize_mqa=True) minus the NoPE pack (writes mqa[:, :, 512:] and the indexer outputs)."""
    from vllm.cute_utils import _TORCH_TO_CUTE_DTYPE

    has_indexer = idx_q is not None
    num_heads = q_pe.shape[1]
    if has_indexer:
        idx_dim, num_idx_heads = idx_q.shape[2], idx_q.shape[1]
        idx_rope_type = _TORCH_TO_CUTE_DTYPE[idx_rope_cache.dtype]
        idx_weights_type = _TORCH_TO_CUTE_DTYPE[idx_weights.dtype]
    else:
        idx_dim = num_idx_heads = 0
        idx_rope_type = idx_weights_type = None
        idx_q = idx_rope_cache = idx_weights = idx_q_fp8 = idx_weights_out = None
    fn = _compiled_rope(num_heads, _TORCH_TO_CUTE_DTYPE[rope_cache.dtype], idx_dim, num_idx_heads, idx_rope_type,
                        idx_weights_type, bool(index_rope_interleave))
    fn(positions, q_pe, rope_cache, _dummy_nope(q_pe.get_device()), q_scale.view(1), mqa, idx_q, idx_rope_cache,
       idx_weights, idx_q_fp8, idx_weights_out, float(idx_weights_softmax_scale * idx_weights_head_scale))
