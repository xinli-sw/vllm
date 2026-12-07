# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""kdraft: fewer small kernels around the MTP drafter (GLM-5.3 HT decode step).

At DEP16 L16 K3 the drafter tail is ~1.82 ms per step on the slowest rank, of which
~0.2 ms is tiny bookkeeping kernels (1.5-3 us each plus launch gaps) on the critical
path (from a profile of that step). This module folds some of them, bit for bit:

* ``num_drafted_verified`` (K3a): the model runner's per-request drafted / verified
  counts for the async output (7 torch ops: gather, ``!= -1``, sum, diff, sub,
  minimum) as one Triton kernel.

Switch ``VLLM_KDRAFT_GLUE``: ``auto`` / ``1`` (default) on, ``0`` off (stock ops),
``ab`` lock-step A/B (arm 1 on), ``verify`` both paths, stock result returned,
mismatches counted on device and logged.

* D6a ``VLLM_KDRAFT_DRAFT_M1`` (default ``0`` until gated; ``1`` / ``ab``): mtail's M1
  finalize hook (moe_finalize: real receive rows only, the stock finalize's FMA order,
  written straight into the combine input) on the BF16 MTP draft MoE, which otherwise
  runs FlashInfer's finalize over every receive slot plus a copy of its result into the
  combine buffer (draft finalize 6.4-11.3 us + DtoD 2.2-3.5 us per pass at HT L16).
"""

from __future__ import annotations

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV = "VLLM_KDRAFT_GLUE"
_FEATURE = "kdraft_glue"


@functools.cache
def mode() -> str:
    raw = os.environ.get(ENV, "auto").strip().lower() or "auto"
    if raw in ("auto", "1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab", "verify"):
        logger.warning("%s=%s not understood; on", ENV, raw)
        raw = "1"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", ENV)
            raw = "1"
    logger.info("kdraft glue folds (%s): %s", ENV, raw)
    return raw


def active() -> bool:
    m = mode()
    if m in ("1", "verify"):
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


# --------------------------------------------------------------------------- K3a
@triton.jit
def _num_drafted_verified_kernel(
    draft_ptr,
    draft_stride,
    num_slots,
    idx_ptr,
    cu_ptr,
    nd_ptr,
    nv_ptr,
    num_bonus,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per request i:
    #   d = draft_tokens[idx_mapping[i]] (torch index semantics: -1 = last row)
    #   num_drafted = sum(d != -1)
    #   num_verified = min(cu_num_logits[i + 1] - cu_num_logits[i] - num_bonus, num_drafted)
    i = tl.program_id(0)
    row = tl.load(idx_ptr + i).to(tl.int64)
    row = tl.where(row < 0, row + num_slots, row)
    k = tl.arange(0, BLOCK_K)
    d = tl.load(draft_ptr + row * draft_stride + k, mask=k < K, other=-1)
    nd = tl.sum((d != -1).to(tl.int64), axis=0)
    c0 = tl.load(cu_ptr + i).to(tl.int64)
    c1 = tl.load(cu_ptr + i + 1).to(tl.int64)
    nif = c1 - c0 - num_bonus
    nv = tl.minimum(nif, nd)
    tl.store(nd_ptr + i, nd)
    tl.store(nv_ptr + i, nv)


def _num_drafted_verified_stock(
    draft_tokens_all: torch.Tensor,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    draft_tokens = draft_tokens_all[idx_mapping]
    # -1 marks a draft slot without a draft token.
    num_drafted = (draft_tokens != -1).sum(dim=-1)
    num_in_forward = cu_num_logits.diff() - num_bonus_tokens
    num_verified = torch.minimum(num_in_forward, num_drafted)
    return num_drafted, num_verified


class _Counters:
    """VLLM_KDRAFT_GLUE=verify: device-side (checked, differing) counters."""

    def __init__(self) -> None:
        self.buf: torch.Tensor | None = None
        self.calls = 0

    def add(self, fast: tuple[torch.Tensor, ...], stock: tuple[torch.Tensor, ...]) -> None:
        if self.buf is None:
            self.buf = torch.zeros(2, dtype=torch.int64, device=fast[0].device)
        for f, s in zip(fast, stock):
            self.buf[0] += f.numel()
            self.buf[1] += (f.to(torch.int64) != s.to(torch.int64)).sum()
        self.calls += 1
        if self.calls % 2000 == 0:
            vals = self.buf.tolist()
            logger.info(
                "[kdraft-glue-verify] num_drafted/verified: %d values checked, %d differ",
                vals[0],
                vals[1],
            )


_counters = _Counters()


def num_drafted_verified(
    draft_tokens_all: torch.Tensor,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-request (num_drafted, num_verified) as the model runner's stock ops
    compute them; int64 values identical to the stock path's."""
    if not active():
        return _num_drafted_verified_stock(
            draft_tokens_all, idx_mapping, cu_num_logits, num_bonus_tokens
        )
    n = idx_mapping.shape[0]
    k = draft_tokens_all.shape[1]
    nd = torch.empty(n, dtype=torch.int64, device=idx_mapping.device)
    nv = torch.empty(n, dtype=torch.int64, device=idx_mapping.device)
    if n > 0:
        assert draft_tokens_all.stride(1) == 1
        _num_drafted_verified_kernel[(n,)](
            draft_tokens_all,
            draft_tokens_all.stride(0),
            draft_tokens_all.shape[0],
            idx_mapping,
            cu_num_logits,
            nd,
            nv,
            num_bonus_tokens,
            K=k,
            BLOCK_K=max(2, triton.next_power_of_2(k)),
            num_warps=1,
        )
    if mode() == "verify":
        stock = _num_drafted_verified_stock(
            draft_tokens_all, idx_mapping, cu_num_logits, num_bonus_tokens
        )
        _counters.add((nd, nv), stock)
        return stock
    return nd, nv


# --------------------------------------------------------------------------- D6a
DRAFT_M1_ENV = "VLLM_KDRAFT_DRAFT_M1"
_DRAFT_M1_FEATURE = "kdraft_draft_m1"


@functools.cache
def draft_m1_mode() -> str:
    raw = os.environ.get(DRAFT_M1_ENV, "0").strip().lower() or "0"
    if raw in ("auto", "1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab"):
        logger.warning("%s=%s not understood; off", DRAFT_M1_ENV, raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            # The draft MoE runs inside the drafter's FULL graphs, captured per arm.
            lab.register(_DRAFT_M1_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", DRAFT_M1_ENV)
            raw = "1"
    if raw != "0":
        logger.info("kdraft D6a: M1 finalize hook on the BF16 MTP draft MoE: %s", raw)
    return raw


def draft_m1_active() -> bool:
    m = draft_m1_mode()
    if m == "1":
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


_draft_m1_logged = False


def install_draft_m1(layers) -> None:
    """Point the draft layer's BF16 experts at M1's finalize hook (or back to stock).
    Called once per draft forward; under capture the choice is baked into each arm's
    drafter graphs."""
    global _draft_m1_logged
    if draft_m1_mode() == "0":
        return
    from vllm.models.deepseek_v32.nvidia.ops import moe_finalize

    enable = draft_m1_active()
    target = moe_finalize.hook if enable else None
    n = 0
    for layer in layers:
        experts = moe_finalize._experts_of(layer, allow_bf16=True)
        if experts is not None:
            n += 1
            if experts.post_gemm2_hook is not target:
                experts.post_gemm2_hook = target
    if not _draft_m1_logged:
        _draft_m1_logged = True
        logger.info(
            "kdraft D6a engaged: M1 finalize hook on %d draft MoE layer(s) (%s, arm-dependent=%s)",
            n,
            draft_m1_mode(),
            draft_m1_mode() == "ab",
        )


# --------------------------------------------------------------------------- bundle 2 (G1/G3/G4)
GLUE2_ENV = "VLLM_KDRAFT_GLUE2"
_GLUE2_FEATURE = "kdraft_glue2"


@functools.cache
def glue2_mode() -> str:
    """kdraft bundle 2 (``VLLM_KDRAFT_GLUE2``, default ``0`` until gated; ``1`` / ``ab``):
    G3 the draft prefill's epilogue (draft token, carried hidden row, positions, sampling
    keys: 1 strided copy + 3 DtoD) as one Triton kernel; G4 update_draft_inputs copies
    the carried hidden row over (request, 1024-column block) programs instead of one
    program per request; G1 the MTP top-k compaction inside the draft prefill graph
    (it ran eagerly between the prefill and decode graphs). All bit-exact copies."""
    raw = os.environ.get(GLUE2_ENV, "0").strip().lower() or "0"
    if raw in ("auto", "1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab"):
        logger.warning("%s=%s not understood; off", GLUE2_ENV, raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_GLUE2_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", GLUE2_ENV)
            raw = "1"
    if raw != "0":
        logger.info("kdraft bundle 2 glue folds (G1 / G3 / G4): %s", raw)
    return raw


def glue2_active() -> bool:
    m = glue2_mode()
    if m == "1":
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


@triton.jit
def _prefill_epilogue_kernel(
    draft_ptr,
    out_draft_ptr,
    out_draft_stride,
    hid_src_ptr,
    hid_src_stride,
    hid_dst_ptr,
    hid_dst_stride,
    hidden_size,
    pos_src_ptr,
    pos_dst_ptr,
    key_src_ptr,
    key_dst_ptr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    m = offs < hidden_size
    h = tl.load(hid_src_ptr + r * hid_src_stride + offs, mask=m)
    tl.store(hid_dst_ptr + r * hid_dst_stride + offs, h, mask=m)
    if b == 0:
        tl.store(out_draft_ptr + r * out_draft_stride, tl.load(draft_ptr + r))
        tl.store(pos_dst_ptr + r, tl.load(pos_src_ptr + r))
        tl.store(key_dst_ptr + r, tl.load(key_src_ptr + r))


_g3_logged = False


def prefill_epilogue(
    draft: torch.Tensor,
    out_draft_tokens: torch.Tensor,
    num_reqs: int,
    hidden_src: torch.Tensor | None,
    hidden_dst: torch.Tensor,
    positions_src: torch.Tensor,
    positions_dst: torch.Tensor,
    keys_src: torch.Tensor,
    keys_dst: torch.Tensor,
) -> bool:
    """G3: out_draft_tokens[:n, 0] = draft; hidden_dst[:n] = hidden_src;
    positions_dst[:n] = positions_src; keys_dst[:n] = keys_src, in one kernel.
    False (caller runs the stock copies) when the layout does not fit."""
    global _g3_logged
    if not glue2_active() or hidden_src is None:
        return False
    n = num_reqs
    if (
        n <= 0
        or draft.dim() != 1
        or draft.shape[0] < n
        or draft.dtype != out_draft_tokens.dtype
        or out_draft_tokens.stride(1) != 1
        or hidden_src.dim() != 2
        or hidden_src.shape[0] < n
        or hidden_src.dtype != hidden_dst.dtype
        or hidden_src.shape[1] != hidden_dst.shape[1]
        or hidden_src.stride(1) != 1
        or hidden_dst.stride(1) != 1
        or positions_src.dtype != positions_dst.dtype
        or keys_src.dtype != keys_dst.dtype
        or not draft.is_contiguous()
        or not positions_src.is_contiguous()
        or not keys_src.is_contiguous()
    ):
        return False
    h = hidden_src.shape[1]
    block = 1024
    _prefill_epilogue_kernel[(n, triton.cdiv(h, block))](
        draft,
        out_draft_tokens,
        out_draft_tokens.stride(0),
        hidden_src,
        hidden_src.stride(0),
        hidden_dst,
        hidden_dst.stride(0),
        h,
        positions_src,
        positions_dst,
        keys_src,
        keys_dst,
        BLOCK=block,
        num_warps=4,
    )
    if not _g3_logged:
        _g3_logged = True
        logger.info("kdraft G3 engaged: draft prefill epilogue in one kernel (%d rows)", n)
    return True


# --------------------------------------------------------------------------- bundle 3 (G5/G6/G7)
GLUE3_ENV = "VLLM_KDRAFT_GLUE3"
_GLUE3_FEATURE = "kdraft_glue3"


@functools.cache
def glue3_mode() -> str:
    """kdraft bundle 3 (``VLLM_KDRAFT_GLUE3``, default ``0`` until gated; ``1`` / ``ab``):
    G5 the draft layer's shared + routed add folded into its final norm (mtail M4's add3
    kernel; TP 1); G6 the DVP draft head's slice argmax with 4096-column blocks and 8
    warps (same first-max rule); G7 the draft prefill's position gather and +1 key in one
    kernel. All bit-exact."""
    raw = os.environ.get(GLUE3_ENV, "0").strip().lower() or "0"
    if raw in ("auto", "1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab"):
        logger.warning("%s=%s not understood; off", GLUE3_ENV, raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_GLUE3_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", GLUE3_ENV)
            raw = "1"
    if raw != "0":
        logger.info("kdraft bundle 3 glue folds (G5 / G6 / G7): %s", raw)
    return raw


def glue3_active() -> bool:
    m = glue3_mode()
    if m == "1":
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


@triton.jit
def _gather_pos_kernel(pos_ptr, idx_ptr, out_pos_ptr, out_key_ptr):
    r = tl.program_id(0)
    p = tl.load(pos_ptr + tl.load(idx_ptr + r))
    tl.store(out_pos_ptr + r, p)
    tl.store(out_key_ptr + r, p + 1)


def gather_positions(
    positions: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """G7: (positions[indices], positions[indices] + 1) in one kernel, or None."""
    if not glue3_active():
        return None
    if (
        positions.dim() != 1
        or indices.dim() != 1
        or positions.dtype != torch.int64
        or indices.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or not indices.is_contiguous()
    ):
        return None
    n = indices.shape[0]
    out_pos = torch.empty(n, dtype=positions.dtype, device=positions.device)
    out_key = torch.empty(n, dtype=positions.dtype, device=positions.device)
    if n > 0:
        _gather_pos_kernel[(n,)](positions, indices, out_pos, out_key, num_warps=1)
    return out_pos, out_key
