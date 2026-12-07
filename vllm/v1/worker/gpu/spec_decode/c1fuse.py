# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""c1fuse: the one-request (c1) MTP verify tail in two Triton launches, bit for bit.

For a pure decode step of one request with K draft tokens (1 + K logits rows), standard verification and one-hot
(greedy) drafts, the stock model runner launches nine small kernels after the target head's logits:

  gather_draft_sampled, ``cu_num_logits - 0`` (the verify chunk), _compute_local_logits_stats, _rejection,
  _resample, _insert_resampled, get_num_sampled_and_rejected, num_drafted_verified (kdraft K3a), post_update

(~35 us per step on the critical path at TP8x2, profile kprofB). ``launch_verify`` does the same work in two:

- L1 ``_c1fuse_decide_kernel``, one program per (non-bonus row, 8192-block): the stock
  ``_compute_local_logits_stats_kernel`` body (same block size and warps, so the same reduction order); the last
  program to finish (a ticket) runs the stock ``_rejection_kernel`` decisions from those stats (same helpers, same
  RNG draw ``tl_rand32(seed, pos)``; every decision-free load issued first), ``get_num_sampled_and_rejected`` and
  ``num_drafted_verified``;
- L2 ``_c1fuse_finish_kernel``, one program per 1024-block: the stock ``_resample_kernel`` body for the one rejected /
  bonus row (same block, warps, noise stream ``(seed, pos, token)``); the last program runs the stock
  ``_insert_resampled_kernel`` combine and ``post_update`` (num_computed_tokens, last_sampled_tokens, total_len,
  all_token_ids, output_bin_counts).

Every value the stock path produces (sampled tokens, num_sampled, num_rejected, drafted / verified counts and the
request-state updates) comes out identical: same inputs, same arithmetic, same order; reductions that are order-free
(max / argmax with lowest-index ties) are combined the same way. Covered (else the stock path runs, unchanged): one
request, 1 + K rows, standard verification (synthetic or real acceptance), no draft logits (greedy drafting), stock
sampling params (temperature 0 or 1, no top-k / top-p / min-p / penalties / bias / bad words / processors), no
logprobs, no grammar, no masked vocab, no watermark / trace replay / FLy / block / adaptive verification, fp32
Gumbel, no batch sharding / PCP / PP / DP vocab-parallel head.

Switch ``VLLM_GLM53_C1FUSE``: ``0`` (default) stock; ``1`` on; ``ab`` lock-step A/B (arm 1 on); ``check`` the fused
kernel runs DRY (no state writes) next to the stock path every eligible step and the outputs are compared on device
(``[c1fuse-check]`` log lines every ``VLLM_GLM53_C1FUSE_CHECK_EVERY`` checks, default 512); ``VLLM_GLM53_C1FUSE_DUMP``
= directory: save the first ``VLLM_GLM53_C1FUSE_DUMP_N`` (default 64) eligible steps' inputs (logits + scalars) for
the offline bitwise test.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import _load_ptr
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_logprobs_and_logsumexp,
    _compute_global_target_argmax,
    _compute_max_and_sumexp,
)

logger = init_logger(__name__)

ENV = "VLLM_GLM53_C1FUSE"
_FEATURE = "c1fuse"
_DIGEST = bool(os.environ.get("VLLM_GLM53_C1FUSE_DIGEST", ""))

# The stock kernels' block sizes (rejection_sampler_utils.rejection_sample): the stats use 8192-wide vocab blocks,
# the resample 1024-wide ones. Both run with Triton's default 4 warps; so does this kernel, so each block's
# reduction compiles to the same order.
STATS_BLOCK = tl.constexpr(8192)
RESAMPLE_BLOCK = tl.constexpr(1024)
_STATS_BLOCK = 8192
_RESAMPLE_BLOCK = 1024
NUM_WARPS = 4


@functools.cache
def mode() -> str:
    raw = os.environ.get(ENV, "0").strip().lower() or "0"
    if raw in ("1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab", "check"):
        logger.warning("%s=%s not understood; off", ENV, raw)
        raw = "0"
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
    if raw != "0":
        logger.info("c1fuse: one-kernel c1 verify tail: %s", raw)
    return raw


def active() -> bool:
    m = mode()
    if m == "1":
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


# --------------------------------------------------------------------------- kernel
@triton.jit
def _draft_token(t, input_ids_ptr, positions_ptr, prefill_len, NUM_LOGITS: tl.constexpr):
    """stock _gather_draft_sampled_kernel for logits row ``t`` of the one request (logits row t = token t, local
    position t, the request's own prefill_len): (token or -1, pos)."""
    valid = t < NUM_LOGITS
    token_id = tl.load(input_ids_ptr + t, mask=valid, other=0)
    pos = tl.load(positions_ptr + t, mask=valid, other=0)
    is_placeholder = (t > 0) & (pos - t < prefill_len)
    token_id = tl.where(is_placeholder, -1, token_id)
    return token_id, pos


@triton.jit(do_not_specialize=["nb8_rt"])
def _c1fuse_stats_kernel(
    logits_ptr,
    logits_stride,
    vocab_size,
    stat_max_ptr,
    stat_sum_ptr,
    stat_arg_ptr,
    nb8_rt,
    NB8: tl.constexpr,
    GREEDY: tl.constexpr,
):
    """L1: per-8192-block target stats of rows 0..K-1 (stock _compute_local_logits_stats_kernel; the bonus row K
    is skipped as there)."""
    pid = tl.program_id(0)
    row = pid // NB8
    blk = pid % NB8
    block_offsets = blk * STATS_BLOCK + tl.arange(0, STATS_BLOCK)
    mask = block_offsets < vocab_size
    target_logits = tl.load(
        logits_ptr + row.to(tl.int64) * logits_stride + block_offsets,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)
    if GREEDY:
        value, idx = tl.max(target_logits, axis=0, return_indices=True)
        tl.store(stat_arg_ptr + row * nb8_rt + blk, blk * STATS_BLOCK + idx)
        tl.store(stat_max_ptr + row * nb8_rt + blk, value)
    else:
        target_max, target_sumexp = _compute_max_and_sumexp(target_logits)
        tl.store(stat_max_ptr + row * nb8_rt + blk, target_max)
        tl.store(stat_sum_ptr + row * nb8_rt + blk, target_sumexp)


@triton.jit
def _decide(
    logits_ptr,
    logits_stride,
    input_ids_ptr,
    positions_ptr,
    synthetic_rates_ptr,
    stat_max_ptr,
    stat_sum_ptr,
    stat_arg_ptr,
    nb8_rt,
    req_state_idx,
    seed,
    prefill_len,
    K: tl.constexpr,
    PAD8: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SYNTHETIC: tl.constexpr,
    GREEDY: tl.constexpr,
):
    """stock _rejection_kernel (standard verification, no draft logits, FLy off) for the one request: every
    decision-free value first (per draft position: token, validity, uniform draw, target log-prob / argmax from the
    stock helpers), then the stock decision loop on registers. Returns (accepted length, tokens [BLOCK_R])."""
    r = tl.arange(0, BLOCK_R)
    temp = tl.full((), 0.0 if GREEDY else 1.0, tl.float32)
    rate_v = tl.zeros([BLOCK_R], dtype=tl.float32)
    if SYNTHETIC:
        rate_v = tl.load(synthetic_rates_ptr + r, mask=r < K, other=0.0)
    d_v = tl.zeros([BLOCK_R], dtype=tl.int64)
    valid_v = r < 0
    u_v = tl.zeros([BLOCK_R], dtype=tl.float32)
    lp_v = tl.zeros([BLOCK_R], dtype=tl.float32)
    am_v = tl.zeros([BLOCK_R], dtype=tl.int64)
    for i in tl.static_range(K):
        draft_sampled, _unused_pos = _draft_token(i + 1, input_ids_ptr, positions_ptr, prefill_len, K + 1)
        draft_sampled = draft_sampled.to(tl.int64)
        is_valid_draft = draft_sampled >= 0
        draft_sampled = tl.maximum(0, draft_sampled)
        _unused_tok, pos = _draft_token(i, input_ids_ptr, positions_ptr, prefill_len, K + 1)
        u = tl_rand32(seed, pos, includes_zero=False)
        if GREEDY:
            target_argmax = _compute_global_target_argmax(
                stat_max_ptr,
                nb8_rt,
                stat_arg_ptr,
                nb8_rt,
                i,
                nb8_rt,
                PAD8,
            )
            am_v = tl.where(r == i, target_argmax, am_v)
        else:
            target_logprob, draft_logprob, _t_lse, _d_lse = _compute_global_logprobs_and_logsumexp(
                draft_sampled,
                is_valid_draft,
                i,
                req_state_idx,
                i,
                temp,
                logits_ptr,
                logits_stride,
                stat_max_ptr,
                nb8_rt,
                stat_sum_ptr,
                nb8_rt,
                None,
                0,
                0,
                None,
                None,
                0,
                None,
                0,
                nb8_rt,
                PAD8,
                False,
            )
            # one-hot draft: draft_logprob == 0.0; the stock test is target_logprob > log(u) + draft_logprob
            lp_v = tl.where(r == i, target_logprob - draft_logprob, lp_v)
        d_v = tl.where(r == i, draft_sampled, d_v)
        valid_v = tl.where(r == i, is_valid_draft, valid_v)
        u_v = tl.where(r == i, u, u_v)

    toks = tl.zeros([BLOCK_R], dtype=tl.int64)
    accepted_length = tl.zeros((), tl.int64)
    verifying = True
    for i in tl.static_range(K):
        sel = r == i
        draft_sampled = tl.sum(tl.where(sel, d_v, 0), axis=0)
        is_valid_draft = tl.sum(tl.where(sel, valid_v.to(tl.int32), 0), axis=0) != 0
        if not GREEDY:
            verifying &= is_valid_draft
        if verifying:
            u = tl.sum(tl.where(sel, u_v, 0.0), axis=0)
            target_argmax = tl.full((), 0, tl.int64)
            accepted = False
            if GREEDY:
                target_argmax = tl.sum(tl.where(sel, am_v, 0), axis=0)
                if SYNTHETIC:
                    rate = tl.sum(tl.where(sel, rate_v, 0.0), axis=0)
                    accepted = u < rate
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
            else:
                if SYNTHETIC:
                    rate = tl.sum(tl.where(sel, rate_v, 0.0), axis=0)
                    accepted = u < rate
                else:
                    target_logprob = tl.sum(tl.where(sel, lp_v, 0.0), axis=0)
                    accepted = target_logprob > tl.log(u) + 0.0
            verifying = accepted
            accepted_length += accepted
            tok = target_argmax if GREEDY and not accepted else draft_sampled
            toks = tl.where(sel, tok, toks)
    return accepted_length, toks


@triton.jit(do_not_specialize=["prefill_len", "nb8_rt", "nb1_rt", "slot", "query_len", "max_num_reqs"])
def _c1fuse_finish_kernel(
    logits_ptr,
    logits_stride,
    vocab_size,
    input_ids_ptr,
    positions_ptr,
    seq_lens_ptr,
    seed_ptr,
    synthetic_rates_ptr,
    draft_tokens_all_ptr,
    draft_tokens_stride,
    num_bonus,
    # post_update state
    num_computed_ptr,
    last_sampled_ptr,
    total_len_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    # outputs
    sampled_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    num_drafted_ptr,
    num_verified_ptr,
    dry_state_ptr,
    # scratch
    stat_max_ptr,
    stat_sum_ptr,
    stat_arg_ptr,
    res_max_ptr,
    res_arg_ptr,
    dec_ptr,
    ticket_ptr,
    # pre-draft fold (PREDRAFT): the MTP speculator's propose() prep for this batch
    temp_ptr,
    spec_temp_ptr,
    spec_seed_ptr,
    spec_idx_ptr,
    spec_last_idx_ptr,
    spec_step_ptr,
    spec_ids_ptr,
    spec_pos_ptr,
    spec_qsl_ptr,
    spec_seq_lens_ptr,
    next_prefill_tokens_ptr,
    hid_src_ptr,
    hid_dst_ptr,
    hid_numel,
    max_num_reqs,
    nb8_rt,
    nb1_rt,
    slot,
    prefill_len,
    query_len,
    K: tl.constexpr,
    NB1: tl.constexpr,
    PAD8: tl.constexpr,
    PAD1: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SYNTHETIC: tl.constexpr,
    GREEDY: tl.constexpr,
    DRY: tl.constexpr,
    PREDRAFT: tl.constexpr,
    MAXR_PAD: tl.constexpr,
    HID_BLOCK: tl.constexpr,
):
    """L2, one program per 1024-block: the stock decisions (every program, same values), the stock resample of the
    rejected / bonus row for this block; then the last program: the stock _insert_resampled combine,
    get_num_sampled_and_rejected, num_drafted_verified and post_update."""
    blk = tl.program_id(0)
    req_state_idx = tl.full((), 0, tl.int64) + slot
    seed = tl.load(seed_ptr + req_state_idx)
    block = blk * RESAMPLE_BLOCK + tl.arange(0, RESAMPLE_BLOCK)
    mask = block < vocab_size
    # this block of every row (the rejected / bonus row is known only after the decisions)
    rows_logits = tl.load(
        logits_ptr + tl.arange(0, BLOCK_R)[:, None].to(tl.int64) * logits_stride + block[None, :],
        mask=(tl.arange(0, BLOCK_R)[:, None] < K + 1) & mask[None, :],
        other=float("-inf"),
    )
    accepted_length, toks = _decide(
        logits_ptr,
        logits_stride,
        input_ids_ptr,
        positions_ptr,
        synthetic_rates_ptr,
        stat_max_ptr,
        stat_sum_ptr,
        stat_arg_ptr,
        nb8_rt,
        req_state_idx,
        seed,
        prefill_len,
        K,
        PAD8,
        BLOCK_R,
        SYNTHETIC,
        GREEDY,
    )
    is_bonus = accepted_length == K
    skip = GREEDY and not is_bonus
    if not skip:
        # stock _resample_kernel (one-hot draft, no watermark / masked-block skip) for row accepted_length
        rejected_draft_token, _unused_rpos = _draft_token(
            accepted_length + 1, input_ids_ptr, positions_ptr, prefill_len, K + 1
        )
        rejected_draft_token = tl.where(is_bonus, 0, rejected_draft_token)
        is_valid_rejected_draft = rejected_draft_token >= 0
        # the row's values, bit for bit (select on the fp32 bit pattern: -0.0 and NaN payloads survive)
        sel_row = tl.arange(0, BLOCK_R)[:, None] == accepted_length
        row_bits = rows_logits.to(tl.float32).to(tl.int32, bitcast=True)
        target_logits = tl.sum(tl.where(sel_row, row_bits, 0), axis=0).to(tl.float32, bitcast=True)
        if is_bonus or not is_valid_rejected_draft:
            residual_logits = target_logits
        else:
            residual_logits = tl.where(
                block != rejected_draft_token,
                target_logits,
                float("-inf"),
            ).to(tl.float32)
        # gumbel_block_argmax (no logits cache) = gumbel_noised_argmax at the row's (seed, pos), APPLY_TEMPERATURE off
        _unused_rtok, pos_g = _draft_token(accepted_length, input_ids_ptr, positions_ptr, prefill_len, K + 1)
        temp_g = tl.full((), 0.0 if GREEDY else 1.0, tl.float32)
        value, idx = gumbel_noised_argmax(
            residual_logits,
            block,
            mask,
            seed,
            pos_g,
            temp_g,
            IS_DRAFTING=False,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
        tl.store(res_arg_ptr + blk, blk * RESAMPLE_BLOCK + idx)
        tl.store(res_max_ptr + blk, value)

    if PREDRAFT:
        # propose(): self.hidden_states[:num_tokens_padded].copy_(hidden_states), spread over the programs
        hoffs = blk * HID_BLOCK + tl.arange(0, HID_BLOCK)
        hmask = hoffs < hid_numel
        tl.store(hid_dst_ptr + hoffs, tl.load(hid_src_ptr + hoffs, mask=hmask), mask=hmask)

    # reads for the last program that need nothing from the other programs
    r = tl.arange(0, BLOCK_R)
    seq_len = tl.load(seq_lens_ptr)
    dtok = tl.load(draft_tokens_all_ptr + req_state_idx * draft_tokens_stride + r, mask=r < K, other=-1)
    total_len = tl.load(total_len_ptr + req_state_idx)
    num_computed = tl.load(num_computed_ptr + req_state_idx)

    tl.debug_barrier()
    ticket = tl.atomic_add(ticket_ptr, 1, sem="acq_rel", scope="gpu")
    if ticket == NB1 - 1:
        tl.debug_barrier()
        tl.store(ticket_ptr, 0)
        # stock _insert_resampled_kernel (num_sampled = accepted length on entry, then + 1)
        if not skip:
            blocks = tl.arange(0, PAD1)
            bmask = blocks < nb1_rt
            resampled_local_max = tl.load(res_max_ptr + blocks, mask=bmask, other=float("-inf"))
            resampled_local_max = tl.where(
                resampled_local_max != resampled_local_max,
                float("-inf"),
                resampled_local_max,
            )
            resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)
            resampled = tl.load(res_arg_ptr + resampled_max_block_idx)
            toks = tl.where(r == accepted_length, resampled, toks)
        num_sampled = accepted_length + 1
        # stock get_num_sampled_and_rejected (one request)
        is_chunked_prefilling = seq_len < prefill_len
        num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
        num_rejected = tl.where(is_chunked_prefilling, 0, (K + 1) - num_sampled)
        # kdraft K3a num_drafted_verified (this step's drafts, before the drafter overwrites them)
        nd = tl.sum((dtok != -1).to(tl.int64), axis=0)
        nv = tl.minimum((K + 1) - num_bonus, nd)
        tl.store(sampled_ptr + r, toks, mask=r < K + 1)
        tl.store(num_sampled_ptr, num_sampled.to(tl.int32))
        tl.store(num_rejected_ptr, num_rejected.to(tl.int32))
        tl.store(num_drafted_ptr, nd)
        tl.store(num_verified_ptr, nv)
        tl.store(dec_ptr, accepted_length)
        # stock post_update (one request, no draft_tokens arg)
        computed_delta = query_len - num_rejected
        last_tok = tl.sum(tl.where(r == num_sampled - 1, toks, 0), axis=0)
        if DRY:
            tl.store(dry_state_ptr, (num_computed + computed_delta).to(tl.int64))
            tl.store(dry_state_ptr + 1, (total_len + num_sampled).to(tl.int64))
            tl.store(dry_state_ptr + 2, tl.where(num_sampled > 0, last_tok, -1).to(tl.int64))
            tl.store(dry_state_ptr + 3, accepted_length)
        else:
            if num_sampled > 0:
                tl.store(last_sampled_ptr + req_state_idx, last_tok)
                tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)
            live = r < num_sampled
            tl.store(
                all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len + r,
                toks,
                mask=live,
            )
            if output_bin_counts_ptr is not None:
                # sequential count + 1 per sampled token == count + its multiplicity among the sampled tokens
                c2 = tl.arange(0, BLOCK_R)
                same = (toks[:, None] == toks[None, :]) & (c2[None, :] < num_sampled)
                mult = tl.sum(same.to(tl.int32), axis=1)
                bin_ptr = output_bin_counts_ptr + req_state_idx * output_bin_counts_stride + toks
                count = tl.load(bin_ptr, mask=live, other=0)
                tl.store(bin_ptr, count + mult, mask=live)
            if computed_delta != 0:
                tl.store(num_computed_ptr + req_state_idx, num_computed + computed_delta)
            if PREDRAFT:
                # propose(): _copy_request_inputs (temperature / seeds from the sampler, idx_mapping, -1 padding)
                m = tl.arange(0, MAXR_PAD)
                mm = m < max_num_reqs
                tl.store(spec_temp_ptr + m, tl.load(temp_ptr + m, mask=mm), mask=mm)
                tl.store(spec_seed_ptr + m, tl.load(seed_ptr + m, mask=mm), mask=mm)
                tl.store(spec_idx_ptr + m, tl.where(m == 0, req_state_idx, -1), mask=mm)
                # propose(): prepare_prefill_inputs (stock _prepare_prefill_inputs_kernel, one request at query 0)
                draft_query_len = query_len - num_rejected
                if num_sampled > 0:
                    next_token = last_tok.to(tl.int32)
                else:
                    next_token = tl.load(next_prefill_tokens_ptr + req_state_idx)
                shift = (r >= 1) & (r < draft_query_len)
                ids = tl.load(input_ids_ptr + r, mask=shift, other=0)
                tl.store(spec_ids_ptr + r - 1, ids, mask=shift)
                last_token_index = draft_query_len - 1
                tl.store(spec_last_idx_ptr, last_token_index)
                tl.store(spec_ids_ptr + last_token_index, next_token)
                pmask = r < draft_query_len
                tl.store(spec_pos_ptr + r, tl.load(positions_ptr + r, mask=pmask), mask=pmask)
                tl.store(spec_qsl_ptr, 0)
                tl.store(spec_seq_lens_ptr, seq_len)
                tl.store(spec_step_ptr, 0)
                tl.store(spec_qsl_ptr + 1 + m, query_len, mask=m < max_num_reqs)
                tl.store(spec_seq_lens_ptr + m, 0, mask=(m >= 1) & mm)
                tl.store(spec_last_idx_ptr + m, 0, mask=(m >= 1) & mm)


# --------------------------------------------------------------------------- launcher
class _Scratch:
    def __init__(self, k: int, nb8: int, nb1: int, device: torch.device) -> None:
        self.stat_max = torch.empty(k, nb8, dtype=torch.float32, device=device)
        self.stat_sum = torch.empty(k, nb8, dtype=torch.float32, device=device)
        self.stat_arg = torch.empty(k, nb8, dtype=torch.int64, device=device)
        self.res_max = torch.empty(nb1, dtype=torch.float32, device=device)
        self.res_arg = torch.empty(nb1, dtype=torch.int64, device=device)
        self.dec = torch.zeros(4, dtype=torch.int64, device=device)
        self.ticket2 = torch.zeros(1, dtype=torch.int32, device=device)
        self.dry_state = torch.zeros(4, dtype=torch.int64, device=device)


_scratch: dict[tuple, _Scratch] = {}


def _get_scratch(k: int, nb8: int, nb1: int, device: torch.device) -> _Scratch:
    key = (k, nb8, nb1, str(device))
    s = _scratch.get(key)
    if s is None:
        s = _scratch[key] = _Scratch(k, nb8, nb1, device)
    return s


def launch_verify(
    *,
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    slot: int,
    temperature: float,
    seeds: torch.Tensor,
    prefill_len: int,
    synthetic_rates: torch.Tensor | None,
    draft_tokens_all: torch.Tensor,
    num_bonus: int,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    total_len: torch.Tensor,
    all_token_ids: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    num_speculative_steps: int,
    dry: bool = False,
    temperatures: torch.Tensor | None = None,
    predraft: dict | None = None,
    compile_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The verify tail of ONE request whose logits rows are its tokens 0..K (cu_num_logits = query_start_loc =
    [0, K + 1], one request-state slot): two launches. Returns (sampled [1, K + 1] int64, num_sampled [1] int32,
    num_rejected [1] int32, num_drafted [1] int64, num_verified [1] int64), with post_update applied (unless
    ``dry``: then ``scratch.dry_state`` holds the would-be num_computed, total_len, last_sampled, accepted length).
    ``temperature`` / ``prefill_len``: the slot's host values (the same the stock kernels read); ``seeds``: the
    sampling states' per-slot seeds (read on device as the stock kernels do: int64)."""
    k = num_speculative_steps
    num_logits, vocab_size = logits.shape
    assert num_logits == k + 1 and logits.stride(-1) == 1
    assert draft_tokens_all.stride(1) == 1 and draft_tokens_all.shape[1] == k
    assert temperature in (0.0, 1.0)
    device = logits.device
    nb8 = triton.cdiv(vocab_size, _STATS_BLOCK)
    nb1 = triton.cdiv(vocab_size, _RESAMPLE_BLOCK)
    s = _get_scratch(k, nb8, nb1, device)
    sampled = torch.empty(1, k + 1, dtype=torch.int64, device=device)
    num_sampled = torch.empty(1, dtype=torch.int32, device=device)
    num_rejected = torch.empty(1, dtype=torch.int32, device=device)
    num_drafted = torch.empty(1, dtype=torch.int64, device=device)
    num_verified = torch.empty(1, dtype=torch.int64, device=device)
    block_r = max(2, triton.next_power_of_2(k + 1))
    greedy = temperature == 0.0
    stats_fn = _c1fuse_stats_kernel.warmup if compile_only else _c1fuse_stats_kernel[(k * nb8,)]
    finish_fn = _c1fuse_finish_kernel.warmup if compile_only else _c1fuse_finish_kernel[(nb1,)]
    extra = {"grid": (1,)} if compile_only else {}
    stats_fn(
        logits,
        logits.stride(0),
        vocab_size,
        s.stat_max,
        s.stat_sum,
        s.stat_arg,
        nb8,
        NB8=nb8,
        GREEDY=greedy,
        num_warps=NUM_WARPS,
        **extra,
    )
    pd = predraft if (predraft is not None and not dry) else None
    hid_block = 1024
    if pd is not None:
        hid_src = pd["hidden_src"]
        hid_dst = pd["hidden_dst"]
        hid_numel = hid_src.numel()
        assert hid_src.is_contiguous() and hid_dst.is_contiguous() and hid_numel <= nb1 * hid_block
        maxr = int(pd["max_num_reqs"])
    else:
        hid_src = hid_dst = None
        hid_numel = 0
        maxr = 1
    finish_fn(
        logits,
        logits.stride(0),
        vocab_size,
        input_ids,
        positions,
        seq_lens,
        seeds,
        synthetic_rates,
        draft_tokens_all,
        draft_tokens_all.stride(0),
        num_bonus,
        num_computed_tokens,
        last_sampled_tokens,
        total_len,
        all_token_ids,
        all_token_ids.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0) if output_bin_counts is not None else 0,
        sampled,
        num_sampled,
        num_rejected,
        num_drafted,
        num_verified,
        s.dry_state,
        s.stat_max,
        s.stat_sum,
        s.stat_arg,
        s.res_max,
        s.res_arg,
        s.dec,
        s.ticket2,
        temperatures if pd is not None else None,
        pd["spec_temperature"] if pd is not None else None,
        pd["spec_seeds"] if pd is not None else None,
        pd["spec_idx_mapping"] if pd is not None else None,
        pd["last_token_indices"] if pd is not None else None,
        pd["current_draft_step"] if pd is not None else None,
        pd["draft_input_ids"] if pd is not None else None,
        pd["draft_positions"] if pd is not None else None,
        pd["draft_query_start_loc"] if pd is not None else None,
        pd["draft_seq_lens"] if pd is not None else None,
        pd["next_prefill_tokens"] if pd is not None else None,
        hid_src,
        hid_dst,
        hid_numel,
        maxr,
        nb8,
        nb1,
        slot,
        prefill_len,
        k + 1,
        K=k,
        NB1=nb1,
        PAD8=triton.next_power_of_2(nb8),
        PAD1=triton.next_power_of_2(nb1),
        BLOCK_R=block_r,
        SYNTHETIC=synthetic_rates is not None,
        GREEDY=greedy,
        DRY=dry,
        PREDRAFT=pd is not None,
        MAXR_PAD=max(2, triton.next_power_of_2(maxr + 1)),
        HID_BLOCK=hid_block,
        num_warps=NUM_WARPS,
        **extra,
    )
    return sampled, num_sampled, num_rejected, num_drafted, num_verified


def scratch_for(k: int, vocab_size: int, device: torch.device) -> _Scratch:
    return _get_scratch(
        k, triton.cdiv(vocab_size, _STATS_BLOCK), triton.cdiv(vocab_size, _RESAMPLE_BLOCK), device
    )


# --------------------------------------------------------------------------- model runner side
class Step:
    """One eligible verify step. ``fused``: the kernel did the work (skip the stock sampler, num_drafted_verified and
    post_update). Else (check mode) ``sampler_output`` holds the STOCK rejection sampler's output on the same
    logits, and the DRY kernel's results wait in ``dry`` for ``after_postprocess``."""

    __slots__ = ("fused", "sampler_output", "num_drafted", "num_verified", "dry", "slot")

    def __init__(self) -> None:
        self.fused = False
        self.sampler_output = None
        self.num_drafted = None
        self.num_verified = None
        self.dry = None
        self.slot = 0


class _Check:
    def __init__(self, device: torch.device) -> None:
        # [checked steps, steps with any mismatch, token mismatches, count mismatches, state mismatches, acc 0..K]
        self.buf = torch.zeros(16, dtype=torch.int64, device=device)
        self.calls = 0
        self.every = max(1, int(os.environ.get("VLLM_GLM53_C1FUSE_CHECK_EVERY", "512")))


_check: _Check | None = None
_dumped = 0
_counts: dict[str, int] = {}


def _count(key: str) -> None:
    """Engaged vs stock-verify steps by reason; one log line every VLLM_GLM53_C1FUSE_COUNT_EVERY steps (2048)."""
    _counts[key] = _counts.get(key, 0) + 1
    n = sum(_counts.values())
    if n % int(os.environ.get("VLLM_GLM53_C1FUSE_COUNT_EVERY", "2048")) == 0:
        logger.info("[c1fuse-count] %d verify steps: %s", n, ", ".join(f"{k} {v}" for k, v in sorted(_counts.items())))
_logged_engaged = False
_ineligible_logged: set[str] = set()


def _why_not(runner, input_batch, grammar_output) -> str | None:
    """Host-only eligibility (numpy / Python attributes; no device reads)."""
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    rs = runner.rejection_sampler
    k = runner.num_speculative_steps
    if rs is None or runner.speculator is None or type(rs) is not RejectionSampler:
        return "no stock rejection sampler"
    if input_batch.num_reqs != 1 or input_batch.num_draft_tokens != k or k < 1:
        return None if input_batch.num_reqs != 1 else "draft count"
    if (
        int(input_batch.cu_num_logits_np[0]) != 0
        or int(input_batch.cu_num_logits_np[-1]) != k + 1
        or input_batch.logits_indices.shape[0] != k + 1
        or int(input_batch.query_start_loc_np[0]) != 0
        or int(input_batch.query_start_loc_np[1]) != k + 1
        or int(input_batch.idx_mapping_np[0]) < 0
    ):
        return "logits rows"
    if grammar_output is not None or runner.masked_token_ids is not None:
        return "grammar / masked vocab"
    if (
        runner.batch_sharder is not None
        or runner.pcp_manager is not None
        or runner.pp_handler is not None
        or runner._dvp_active()
    ):
        return "sharded / PCP / PP / DVP"
    if (
        rs.use_block_verification
        or rs.fly_window_size
        or rs.watermark_key is not None
        or rs.enable_adaptive_verification
    ):
        return "non-standard verification"
    s = runner.sampler
    if s is None or s.trace_replay_state is not None or s.return_sampling_mask or s.compute_nans or s.use_fp64_gumbel:
        return "sampler mode"
    if runner.speculator.draft_logits is not None:
        return "draft logits (probabilistic drafting)"
    idx_np = input_batch.idx_mapping_np
    if bool(np.any(s.needs_logits_processing[idx_np])) or bool(np.any(s.may_mask_logits[idx_np])):
        return "sampling params / processors"
    if s.get_logprobs_dims(idx_np) is not None:
        return "logprobs"
    temp = float(s.sampling_states.temperature.np[idx_np[0]])
    if temp != 0.0 and temp != 1.0:
        return "temperature"
    return ""


@functools.cache
def predraft_on() -> bool:
    """``VLLM_GLM53_C1FUSE_PREDRAFT`` (default 1): the verify kernel also does the MTP speculator's pre-draft prep."""
    return os.environ.get("VLLM_GLM53_C1FUSE_PREDRAFT", "1") == "1"


def _predraft(runner, spec, hidden_states: torch.Tensor, input_batch, k: int) -> dict | None:
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator
    from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states

    if not predraft_on() or not isinstance(spec, TargetDependentARSpeculator):
        return None
    if getattr(spec, "pcp_manager", None) is not None or getattr(spec, "method", "mtp") == "eagle3":
        return None
    if input_batch.num_tokens_after_padding != k + 1:
        return None
    src = get_drafter_hidden_states(runner.model, hidden_states)
    if src.shape[0] != k + 1 or not src.is_contiguous() or src.dtype != spec.hidden_states.dtype:
        return None
    return dict(
        hidden_src=src,
        hidden_dst=spec.hidden_states[: k + 1],
        spec_temperature=spec.temperature,
        spec_seeds=spec.seeds,
        spec_idx_mapping=spec.idx_mapping,
        last_token_indices=spec.last_token_indices,
        current_draft_step=spec.current_draft_step,
        draft_input_ids=spec.input_buffers.input_ids,
        draft_positions=spec.input_buffers.positions,
        draft_query_start_loc=spec.input_buffers.query_start_loc,
        draft_seq_lens=spec.input_buffers.seq_lens,
        next_prefill_tokens=runner.req_states.next_prefill_tokens,
        max_num_reqs=spec.max_num_reqs,
    )


def begin(runner, hidden_states: torch.Tensor, input_batch, grammar_output) -> Step | None:
    """Called by ``GPUModelRunner.sample_tokens`` in place of ``self.sample`` when ``mode() != '0'``. Returns None
    when the step is not eligible (or the A/B arm is stock): the stock path runs unchanged."""
    global _check, _dumped, _logged_engaged
    m = mode()
    if m == "0" or (m == "ab" and not active()):
        return None
    why = _why_not(runner, input_batch, grammar_output)
    _count("multi-request or no drafts" if why is None else (why or "engaged"))
    if why is None:
        return None
    if why:
        if why not in _ineligible_logged:
            _ineligible_logged.add(why)
            sl = int(input_batch.idx_mapping_np[0])
            ss = runner.sampler.sampling_states if runner.sampler is not None else None
            detail = ""
            if ss is not None:
                detail = (
                    f"temperature {float(ss.temperature.np[sl])} top_p {float(ss.top_p.np[sl])} "
                    f"top_k {int(ss.top_k.np[sl])} min_p {float(ss.min_p.np[sl])} "
                    f"needs_processing {bool(runner.sampler.needs_logits_processing[sl])} "
                    f"may_mask {bool(runner.sampler.may_mask_logits[sl])} "
                    f"logprobs {runner.sampler.get_logprobs_dims(input_batch.idx_mapping_np)} "
                    f"penalty {bool(runner.sampler.penalties_state.use_penalty[sl])}"
                )
            logger.info("c1fuse: stock verify for this step shape (%s) %s", why, detail)
        return None
    k = runner.num_speculative_steps
    if prep_active() and hidden_states.shape[0] == k + 1 and input_batch.num_tokens == k + 1:
        # D: the logits rows are rows 0..K (one request, cu_num_logits [0, K + 1], query [0, K + 1]): the same
        # values as the gather, read in place.
        sample_hidden_states = hidden_states[: k + 1]
        if prep_mode() == "check":
            _prep_hidden_check(sample_hidden_states, hidden_states[input_batch.logits_indices])
    else:
        sample_hidden_states = hidden_states[input_batch.logits_indices]
    logits = runner.model_state.compute_sample_logits(sample_hidden_states)
    if _DIGEST:
        digest_step(input_batch, logits)
    s = runner.sampler
    rs = runner.rejection_sampler
    st = Step()
    st.slot = int(input_batch.idx_mapping_np[0])
    slot = st.slot
    kw = dict(
        logits=logits,
        input_ids=input_batch.input_ids,
        positions=input_batch.positions,
        seq_lens=input_batch.seq_lens,
        slot=slot,
        temperature=float(s.sampling_states.temperature.np[slot]),
        seeds=s.sampling_states.seeds.gpu,
        prefill_len=int(s.req_states.prefill_len.np[slot]),
        synthetic_rates=rs.synthetic_conditional_rates,
        draft_tokens_all=runner.req_states.draft_tokens,
        num_bonus=runner.model_state.num_new_sampled_tokens_per_step,
        num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
        last_sampled_tokens=runner.req_states.last_sampled_tokens,
        total_len=runner.req_states.total_len.gpu,
        all_token_ids=runner.req_states.all_token_ids.gpu,
        output_bin_counts=s.penalties_state.output_bin_counts,
        num_speculative_steps=k,
        temperatures=s.sampling_states.temperature.gpu,
    )
    spec = runner.speculator
    spec.c1fuse_prepped = None
    pd = _predraft(runner, spec, hidden_states, input_batch, k) if m != "check" else None
    if pd is not None:
        kw["predraft"] = pd
    dump_dir = os.environ.get("VLLM_GLM53_C1FUSE_DUMP", "")
    if dump_dir and _dumped < int(os.environ.get("VLLM_GLM53_C1FUSE_DUMP_N", "64")):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if rank == 0:
            os.makedirs(dump_dir, exist_ok=True)
            rows = input_batch.logits_indices
            torch.save(
                {
                    "logits": logits.detach().to("cpu"),
                    "draft": input_batch.input_ids[rows][1:].tolist(),
                    "pos0": int(input_batch.positions[rows][0]),
                    "temperature": float(s.sampling_states.temperature.np[st.slot]),
                },
                os.path.join(dump_dir, f"step{_dumped:04d}.pt"),
            )
        _dumped += 1
    if m == "check":
        out = launch_verify(**kw, dry=True)
        st.dry = (out, scratch_for(k, logits.shape[1], logits.device).dry_state.clone())
        st.sampler_output = rs(logits, input_batch, None)
        return st
    sampled, num_sampled, num_rejected, nd, nv = launch_verify(**kw)
    if pd is not None:
        spec.c1fuse_prepped = input_batch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    st.fused = True
    st.sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
    st.num_drafted = nd
    st.num_verified = nv
    if not _logged_engaged:
        _logged_engaged = True
        logger.info("c1fuse engaged: two-launch verify tail (K=%d, mode %s)", k, m)
    return st


def after_postprocess(runner, st: Step, input_batch, num_drafted, num_verified) -> None:
    """Check mode, after the stock post_update: compare the DRY kernel's results with the stock ones on device."""
    global _check
    if st.dry is None:
        return
    (d_sampled, d_ns, d_nr, d_nd, d_nv), dry_state = st.dry
    so = st.sampler_output
    dev = d_sampled.device
    if _check is None:
        _check = _Check(dev)
    k = runner.num_speculative_steps
    ns = so.num_sampled.view(-1)[:1].to(torch.int64)
    pos = torch.arange(k + 1, device=dev)
    tok_bad = ((d_sampled.view(-1) != so.sampled_token_ids.view(-1)[: k + 1].to(torch.int64)) & (pos < ns)).any()
    cnt_bad = (
        (d_ns.view(-1).to(torch.int64) != ns).any()
        | (d_nr.view(-1).to(torch.int64) != so.num_rejected.view(-1)[:1].to(torch.int64)).any()
        | (d_nd.view(-1) != num_drafted.view(-1)[:1].to(torch.int64)).any()
        | (d_nv.view(-1) != num_verified.view(-1)[:1].to(torch.int64)).any()
    )
    slot = st.slot
    rq = runner.req_states
    st_bad = (
        (rq.num_computed_tokens.gpu[slot].view(-1)[:1].to(torch.int64) != dry_state[0]).any()
        | (rq.total_len.gpu[slot].view(-1)[:1].to(torch.int64) != dry_state[1]).any()
        | ((ns > 0) & (rq.last_sampled_tokens[slot].view(-1)[:1].to(torch.int64) != dry_state[2])).any()
    )
    b = _check.buf
    b[0] += 1
    b[1] += (tok_bad | cnt_bad | st_bad).to(torch.int64)
    b[2] += tok_bad.to(torch.int64)
    b[3] += cnt_bad.to(torch.int64)
    b[4] += st_bad.to(torch.int64)
    b[5:].index_add_(0, dry_state[3:4].clamp(0, 10), torch.ones(1, dtype=torch.int64, device=dev))
    _check.calls += 1
    if _check.calls % _check.every == 0:
        v = b.tolist()
        logger.info(
            "[c1fuse-check] steps %d, mismatching %d (tokens %d, counts %d, state %d); accepted-length hist %s",
            v[0], v[1], v[2], v[3], v[4], v[5 : 5 + k + 1],
        )


# --------------------------------------------------------------------------- B2: steady-state upload elision
class _Uploads:
    """``prepare_inputs`` of a one-request decode step with drafts uploads idx_mapping, cu_num_logits and
    query_start_loc (three copy-engine transfers, ~19 us of GPU time with their gaps at TP8x2), fills is_padding and
    launches expand_idx_mapping, although none of their values change from one decode step to the next. When this
    step's host values equal those of the last real upload and nothing else wrote the buffers since (a dummy run or
    a capture invalidates), the previous device tensors already hold exactly these values: reuse them."""

    def __init__(self) -> None:
        self.key = None
        self.tensors = None  # (idx_mapping, cu_num_logits, expanded_idx_mapping, expanded_local_pos)
        self.hits = 0
        self.check_buf = None
        self.checks = 0

    def invalidate(self) -> None:
        self.key = None
        self.tensors = None


_uploads = _Uploads()


def uploads_invalidate() -> None:
    _uploads.invalidate()


def upload_key(runner, scheduler_output, batch_req_state, batch_desc, num_tokens, num_tokens_after_padding):
    """(key, reuse): key = the host values that determine the four uploads, or None when not a one-request decode
    step with drafts; reuse = the cached device tensors if this step may reuse them (c1fuse on for this arm)."""
    if mode() == "0":
        return None, None
    if (
        len(batch_req_state.req_ids) != 1
        or not scheduler_output.scheduled_spec_decode_tokens
        or batch_req_state.has_prefill
        or runner.adaptive_verification is not None
        or runner.pcp_manager is not None
        or batch_req_state.num_draft_tokens_np is None
    ):
        return None, None
    key = (
        int(num_tokens),
        int(num_tokens_after_padding),
        tuple(int(x) for x in batch_req_state.idx_mapping_np),
        tuple(int(x) for x in batch_req_state.num_scheduled_tokens),
        tuple(int(x) for x in batch_req_state.num_draft_tokens_np),
        int(batch_desc.num_reqs or 1),
        int(runner.max_num_reqs),
    )
    if _uploads.key == key and _uploads.tensors is not None and (mode() in ("1", "check") or active()):
        return key, _uploads.tensors
    return key, None


def upload_store(key, idx_mapping, cu_num_logits, expanded_idx_mapping, expanded_local_pos) -> None:
    if key is None:
        _uploads.invalidate()
        return
    _uploads.key = key
    _uploads.tensors = (idx_mapping, cu_num_logits, expanded_idx_mapping, expanded_local_pos)


def upload_check(cached, fresh, qsl_before, qsl_after, pad_before, pad_after) -> None:
    """check mode: the stock uploads ran; count any difference from what the elision would have kept."""
    u = _uploads
    dev = fresh[0].device
    if u.check_buf is None:
        u.check_buf = torch.zeros(2, dtype=torch.int64, device=dev)
    bad = torch.zeros((), dtype=torch.bool, device=dev)
    for a, b in zip(cached, fresh):
        bad |= (a.shape != b.shape) or bool(a.dtype != b.dtype) or (a != b).any()
    bad |= (qsl_before != qsl_after).any() | (pad_before != pad_after).any()
    u.check_buf[0] += 1
    u.check_buf[1] += bad.to(torch.int64)
    u.checks += 1
    if u.checks % 512 == 0:
        v = u.check_buf.tolist()
        logger.info("[c1fuse-upload-check] steps %d, would-be-elided uploads differing %d", v[0], v[1])


# --------------------------------------------------------------------------- C: dead attention metadata (c1v S2 + S3)
META_ENV = "VLLM_GLM53_C1FUSE_META"
_META_FEATURE = "c1fuse_meta"


@functools.cache
def meta_mode() -> str:
    """``VLLM_GLM53_C1FUSE_META``: ``0`` (default) stock; ``1`` skip the dead builders; ``ab`` lock-step A/B (arm 1
    skips); ``poison`` audit: per request, the flag file ``VLLM_GLM53_C1FUSE_POISON_FILE`` says ``0`` build (stock),
    ``1`` skip and poison the skipped outputs, ``2`` skip.

    On a pure decode step of one request that replays the c1v FULL 4-row target graph with the attention stage (S2) on
    every layer and whose draft prefill replays S3's FULL 4-row graph, no kernel reads what the indexer and sparse-MLA
    metadata builders compute on the GPU for that step: S2 / S3 take only the common block table, the slot mappings,
    the positions and the KV / index caches. Those builders' device work (the per-token indexer decode rows, the
    DeepGEMM paged-MQA schedule and its copy, the row-split plan's upload + local rows + schedule, the sparse-MLA
    token -> request map) is then skipped; the host-side objects (the metadata views, ksplit's graph decision) are
    built as before. The skipped work is kept (``meta_flush``) and runs if a stock consumer appears in the same step
    (an eager draft prefill)."""
    raw = os.environ.get(META_ENV, "0").strip().lower() or "0"
    if raw in ("1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab", "poison"):
        logger.warning("%s=%s not understood; off", META_ENV, raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_META_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", META_ENV)
            raw = "1"
    if raw != "0":
        logger.info("c1fuse: dead attention metadata of the c1v graphs: %s", raw)
    return raw


class _Meta:
    def __init__(self) -> None:
        self.skip = False  # inside this step's target prepare_attn, on a skipped step
        self.poison = False  # ... and the audit poisons the skipped outputs
        self.skip_last = False  # this step's decision (kept after prepare_attn, for the audit digest)
        self.poison_last = False
        self.deferred: list = []  # the skipped device work of the current step (meta_flush)
        self.counts: dict[str, int] = {}
        self.flushes = 0
        self.req = None
        self.flag = "0"
        self.sched_rows: dict[int, int] = {}  # indexer builder id -> DeepGEMM schedule rows


_meta = _Meta()


def _meta_count(key: str) -> None:
    c = _meta.counts
    c[key] = c.get(key, 0) + 1
    n = sum(c.values())
    if n % int(os.environ.get("VLLM_GLM53_C1FUSE_COUNT_EVERY", "2048")) == 0:
        logger.info("[c1fuse-meta] %d steps: %s; flushed %d", n, ", ".join(f"{k} {v}" for k, v in sorted(c.items())),
                    _meta.flushes)


def _meta_why_not(runner, scheduler_output, batch_req_state, batch_desc, dp_sync_state) -> str:
    """Host-only: '' when this step's target metadata may skip the dead builders, else the reason."""
    from vllm.config import CUDAGraphMode
    from vllm.models.deepseek_v32.nvidia import c1v
    from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR

    ctx = c1v._CTX
    k = runner.num_speculative_steps
    if ctx is None or k + 1 != c1v.ROWS:
        return "no c1v context"
    if batch_desc.cg_mode != CUDAGraphMode.FULL or int(batch_desc.num_tokens) != c1v.ROWS or batch_desc.num_ubatches > 1:
        return "not the FULL 4-row graph"
    if (
        batch_req_state is None
        or len(batch_req_state.req_ids) != 1
        or batch_req_state.has_prefill
        or not scheduler_output.scheduled_spec_decode_tokens
        or batch_req_state.num_draft_tokens_np is None
        or int(batch_req_state.num_draft_tokens_np[0]) != k
    ):
        return "not a one-request decode with drafts"
    skip_drafts = dp_sync_state.skip_drafts if dp_sync_state is not None else scheduler_output.skip_drafts
    if skip_drafts or int(scheduler_output.num_spec_tokens_to_schedule) != k:
        return "partial propose"
    if (
        runner.kv_connector is not NO_OP_KV_CONNECTOR
        or runner.dcp_size > 1
        or runner.pcp_manager is not None
        or runner.adaptive_verification is not None
        or runner.speculator is None
        or not getattr(runner.speculator, "can_reuse_target_attn_metadata", False)
    ):
        return "connector / DCP / PCP / adaptive / drafter metadata"
    if c1v.layer_filter() != (0, 1 << 30) or "attn" not in ctx.built or ctx.draft is None or "draft" not in ctx.built:
        return "c1v attention or draft stage not built on every layer"
    if not (ctx.stage_on("attn") and ctx.stage_on("draft")):
        return "c1v A/B arm with a stock stage"
    return ""


def meta_begin(runner, scheduler_output, batch_req_state, batch_desc, dp_sync_state, dummy_run: bool) -> bool:
    """execute_model, before the target's prepare_attn (every forward): decide this step; clears the last step's
    deferred work. Returns whether the dead builders skip (``meta_end`` after prepare_attn)."""
    _meta.deferred.clear()
    _meta.skip = _meta.poison = _meta.skip_last = _meta.poison_last = False
    m = meta_mode()
    if m == "0" or dummy_run:
        return False
    why = _meta_why_not(runner, scheduler_output, batch_req_state, batch_desc, dp_sync_state)
    if why:
        _meta_count(why)
        return False
    if m == "ab":
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is not None and lab.current_arm() != 1:
            _meta_count("A/B arm 0")
            return False
    if m == "poison":
        req = batch_req_state.req_ids[0]
        if req != _meta.req:
            _meta.req = req
            path = os.environ.get("VLLM_GLM53_C1FUSE_POISON_FILE", "")
            try:
                with open(path) as f:
                    _meta.flag = f.read().strip() or "0"
            except OSError:
                _meta.flag = "0"
        if _meta.flag not in ("1", "2"):
            _meta_count("audit build")
            return False
        _meta.poison = _meta.flag == "1"
    _meta.skip = _meta.skip_last = True
    _meta.poison_last = _meta.poison
    _meta_count("skipped" if not _meta.poison else "skipped + poisoned")
    return True


def meta_end() -> None:
    _meta.skip = False


def meta_skip() -> bool:
    """Read by the indexer and sparse-MLA metadata builders (inside the target's prepare_attn only)."""
    return _meta.skip


def meta_poison() -> bool:
    return _meta.skip and _meta.poison


def meta_defer(fn) -> None:
    _meta.deferred.append(fn)


def meta_flush() -> None:
    """A stock consumer of this step's target metadata is about to run (an eager draft prefill): do the skipped work
    now, in order."""
    if not _meta.deferred:
        return
    fns, _meta.deferred = _meta.deferred, []
    for fn in fns:
        fn()
    _meta.flushes += 1
    if _meta.flushes <= 3 or _meta.flushes % 100 == 0:
        logger.info("c1fuse meta: flushed the skipped metadata for a stock consumer (#%d)", _meta.flushes)


def meta_sched_rows(builder, rows: int | None = None) -> int | None:
    """The indexer builder's DeepGEMM schedule row count, recorded at each real build (the skipped step's view)."""
    if rows is not None:
        _meta.sched_rows[id(builder)] = rows
    return _meta.sched_rows.get(id(builder))


# --------------------------------------------------------------------------- D: one-request decode prep, one launch
PREP_ENV = "VLLM_GLM53_C1FUSE_PREP"
_PREP_FEATURE = "c1fuse_prep"


@functools.cache
def prep_mode() -> str:
    """``VLLM_GLM53_C1FUSE_PREP``: ``0`` (default) stock; ``1`` on; ``ab`` lock-step A/B (arm 1 on); ``check`` the
    fused kernel runs first, then the stock kernels overwrite its outputs and both are compared on device
    (``[c1fuse-prep-check]``).

    On a B2 steady-state step (one request, 1 + K tokens, upload values equal to the last real upload), the stock
    model runner launches prepare_pos_seq_lens, combine_sampled_and_draft_tokens, gather_block_tables and
    compute_slot_mappings back to back (four small kernels, ~12 us of GPU time with their gaps at TP8x2). One
    program of ``_c1prep_kernel`` does the request's work of all four with the host's (B2-verified) constants,
    the other programs write the slot-mapping padding: the same values into the same buffers (integer arithmetic,
    bit for bit)."""
    raw = os.environ.get(PREP_ENV, "0").strip().lower() or "0"
    if raw in ("1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab", "check"):
        logger.warning("%s=%s not understood; off", PREP_ENV, raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_PREP_FEATURE)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", PREP_ENV)
            raw = "1"
    if raw != "0":
        logger.info("c1fuse: one-launch one-request decode prep: %s", raw)
    return raw


@triton.jit(
    do_not_specialize=[
        "slot", "seq_lens_len", "draft_stride", "num_blocks_stride", "slot_map_stride", "max_num_tokens"
    ]
)
def _c1prep_kernel(
    nct_ptr,
    slot,
    pos_ptr,
    seq_lens_ptr,
    seq_lens_len,
    input_ids_ptr,
    last_sampled_ptr,
    prefill_len_ptr,
    draft_ptr,
    draft_stride,
    logits_idx_ptr,
    src_bt_ptrs,
    dst_bt_ptrs,
    bt_strides,
    num_blocks_ptr,
    num_blocks_stride,
    block_sizes_ptr,
    mapping_enabled_ptr,
    slot_map_ptr,
    slot_map_stride,
    max_num_tokens,
    put_src_ptr,
    QLEN: tl.constexpr,
    NUM_LOGITS: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PAD_ID: tl.constexpr,
    ROWS_BLOCK: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    HAS_PUT: tl.constexpr = False,
    PUT_K: tl.constexpr = 1,
):
    """Program 0: stock _prepare_pos_seq_lens_kernel (request 0 + seq_lens padding), _combine_sampled_and_draft_tokens
    (NUM_NEW_SAMPLED_TOKENS 1), _gather_block_tables_kernel (row 0, no sliding window) and the request's
    _compute_slot_mappings_kernel tokens (CP 1); program p > 0: slot-mapping padding chunk p - 1 of
    [QLEN, max_num_tokens) for every group (the stock kernel's last program)."""
    pid = tl.program_id(0)
    if pid > 0:
        off = QLEN + (pid - 1) * PAD_BLOCK + tl.arange(0, PAD_BLOCK)
        for g in tl.static_range(NUM_GROUPS):
            tl.store(slot_map_ptr + g * slot_map_stride + off, PAD_ID, mask=off < max_num_tokens)
        return
    j = tl.arange(0, ROWS_BLOCK)
    if HAS_PUT:
        # the last step's post-propose ``req_states.draft_tokens[idx_mapping] = draft_tokens`` (one request, deferred
        # here): the speculator's row into the request's row, before anything reads it
        pmask = j < PUT_K
        tl.store(draft_ptr + slot * draft_stride + j, tl.load(put_src_ptr + j, mask=pmask), mask=pmask)
        tl.debug_barrier()
    nct = tl.load(nct_ptr + slot)
    # prepare_pos_seq_lens: positions of the request's tokens, seq_len, zero the rest of seq_lens.
    tl.store(pos_ptr + j, nct + j, mask=j < QLEN)
    seq_len = nct + QLEN
    tl.store(seq_lens_ptr, seq_len)
    for i in tl.range(1, seq_lens_len, ROWS_BLOCK):
        blk = i + j
        tl.store(seq_lens_ptr + blk, 0, mask=blk < seq_lens_len)
    # combine_sampled_and_draft_tokens
    logits_start = QLEN - NUM_LOGITS
    tl.store(logits_idx_ptr + j, logits_start + j, mask=j < NUM_LOGITS)
    prefill_len = tl.load(prefill_len_ptr + slot)
    if seq_len > prefill_len:
        first_logit_seq_pos = seq_len - NUM_LOGITS
        if first_logit_seq_pos >= prefill_len:
            tl.store(input_ids_ptr + logits_start, tl.load(last_sampled_ptr + slot))
        if NUM_DRAFT > 0:
            dmask = j < NUM_DRAFT
            d = tl.load(draft_ptr + slot * draft_stride + j, mask=dmask)
            tl.store(input_ids_ptr + QLEN - NUM_DRAFT + j, d, mask=dmask)
    # gather_block_tables (row 0) + compute_slot_mappings (the request's tokens), per group
    for g in tl.static_range(NUM_GROUPS):
        stride = tl.load(bt_strides + g)
        src_row = _load_ptr(src_bt_ptrs + g, tl.int32) + slot * stride
        dst_row = _load_ptr(dst_bt_ptrs + g, tl.int32)
        nb = tl.load(num_blocks_ptr + g * num_blocks_stride + slot)
        for i in tl.range(0, nb, 1024):
            o = i + tl.arange(0, 1024)
            tl.store(dst_row + o, tl.load(src_row + o, mask=o < nb, other=0), mask=o < nb)
        bs = tl.load(block_sizes_ptr + g)
        enabled = tl.load(mapping_enabled_ptr + g)
        p = (nct + j).to(tl.int64)
        bidx = tl.where(enabled, p // bs, 0)
        boff = p % bs
        bnum = tl.load(src_row + bidx, mask=j < QLEN, other=0)
        sid = bnum * bs + boff
        sid = tl.where(enabled, sid, PAD_ID)
        tl.store(slot_map_ptr + g * slot_map_stride + j, sid, mask=j < QLEN)


class _Prep:
    def __init__(self) -> None:
        self.done = False  # prepare_inputs ran the fused kernel: prepare_attn returns the views (no launches)
        self.pending_put = None  # (slot, speculator draft rows [1, K]) deferred from the last propose
        self.put_snap = None  # check mode: the values the stock index_put would have written
        self.check = None  # check mode: snapshot of the fused outputs, compared after prepare_attn
        self.counts: dict[str, int] = {}
        self.check_buf = None
        self.checks = 0
        self.every = max(1, int(os.environ.get("VLLM_GLM53_C1FUSE_CHECK_EVERY", "512")))


_prep = _Prep()


def _prep_count(key: str) -> None:
    c = _prep.counts
    c[key] = c.get(key, 0) + 1
    n = sum(c.values())
    if n % int(os.environ.get("VLLM_GLM53_C1FUSE_COUNT_EVERY", "2048")) == 0:
        logger.info("[c1fuse-prep] %d B2 steps: %s", n, ", ".join(f"{k} {v}" for k, v in sorted(c.items())))


def _prep_why_not(runner, batch_req_state, num_tokens, num_tokens_after_padding, num_reqs_padded,
                  total_num_logits, total_num_draft) -> str:
    bt = runner.block_tables
    k = runner.num_speculative_steps
    if (
        num_tokens != num_tokens_after_padding
        or num_reqs_padded != 1
        or len(batch_req_state.req_ids) != 1
        or total_num_draft != k
        or total_num_logits != k + 1
        or num_tokens != k + 1
        or runner.model_state.num_new_sampled_tokens_per_step != 1
    ):
        return "shape"
    if (
        runner.pcp_manager is not None
        or runner.adaptive_verification is not None
        or runner.fast_prefill is not None
        or runner.model_config.rswa_window is not None
        or bt.num_kv_cache_groups == 0
        or bt.cp_size != 1
        or bt.has_sliding_window_groups
        or bt._num_dirty_rows > 1
        or bt.redirect_writes_to_null_block
    ):
        return "layout"
    return ""


def prep_begin(runner, batch_req_state, num_tokens, num_tokens_after_padding, num_reqs_padded, total_num_logits,
               total_num_draft) -> torch.Tensor | None:
    """prepare_inputs on a B2 reuse step, in place of prepare_pos_seq_lens + combine_sampled_and_draft_tokens:
    returns logits_indices when the fused kernel did the work (prepare_attn then launches nothing), else None
    (stock). Check mode launches it, snapshots its outputs and returns None (the stock kernels overwrite)."""
    _prep.done = False
    _prep.check = None
    m = prep_mode()
    if m == "0":
        return None
    if m == "ab":
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is not None and lab.current_arm() != 1:
            _prep_count("A/B arm 0")
            return None
    why = _prep_why_not(runner, batch_req_state, num_tokens, num_tokens_after_padding, num_reqs_padded,
                        total_num_logits, total_num_draft)
    if why:
        _prep_count(why)
        return None
    ib = runner.input_buffers
    slot = int(batch_req_state.idx_mapping_np[0])
    put = _prep.pending_put
    if put is not None and put[0] != slot:
        flush_draft_put(runner)
        put = None
    _prep.pending_put = None
    logits_indices = torch.empty(total_num_logits, dtype=torch.int64, device=ib.input_ids.device)
    _launch_prep(runner, slot, num_tokens, total_num_logits, total_num_draft, logits_indices,
                 put_src=None if put is None else put[1])
    if m == "check":
        bt = runner.block_tables
        rows = [t[0].clone() for t in bt.input_block_tables]
        _prep.check = (
            ib.positions[:num_tokens].clone(),
            ib.seq_lens.clone(),
            ib.input_ids[:num_tokens].clone(),
            logits_indices,
            rows,
            bt.slot_mappings.clone(),
        )
        _prep_count("checked")
        return None
    _prep.done = True
    _prep_count("fused")
    return logits_indices


def _launch_prep(runner, slot: int, num_tokens: int, total_num_logits: int, total_num_draft: int,
                 logits_indices: torch.Tensor, compile_only: bool = False, put_src: torch.Tensor | None = None) -> None:
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    bt = runner.block_tables
    ib = runner.input_buffers
    rq = runner.req_states
    sm = bt.slot_mappings
    max_num_tokens = int(sm.shape[1])
    pad_programs = triton.cdiv(max(max_num_tokens - num_tokens, 0), 1024)
    fn = _c1prep_kernel.warmup if compile_only else _c1prep_kernel[(1 + pad_programs,)]
    extra = {"grid": (1,)} if compile_only else {}
    fn(
        rq.num_computed_tokens.gpu,
        slot,
        ib.positions,
        ib.seq_lens,
        ib.seq_lens.shape[0],
        ib.input_ids,
        rq.last_sampled_tokens,
        rq.prefill_len.gpu,
        rq.draft_tokens,
        rq.draft_tokens.stride(0),
        logits_indices,
        bt.block_table_ptrs,
        bt.input_block_table_ptrs,
        bt.block_table_strides,
        bt.num_blocks.gpu,
        bt.num_blocks.gpu.stride(0),
        bt.block_sizes_tensor,
        bt.slot_mapping_enabled,
        sm,
        sm.stride(0),
        max_num_tokens,
        put_src if put_src is not None else logits_indices,
        QLEN=num_tokens,
        NUM_LOGITS=total_num_logits,
        NUM_DRAFT=total_num_draft,
        NUM_GROUPS=bt.num_kv_cache_groups,
        PAD_ID=PAD_SLOT_ID,
        ROWS_BLOCK=max(16, triton.next_power_of_2(num_tokens)),
        PAD_BLOCK=1024,
        HAS_PUT=put_src is not None,
        PUT_K=rq.draft_tokens.shape[1],
        **extra,
    )


def defer_draft_put(runner, input_batch, draft_tokens: torch.Tensor) -> bool:
    """After propose, in place of ``req_states.draft_tokens[idx_mapping] = draft_tokens`` (one request, D on): the
    next step's prep kernel does the copy (or ``flush_draft_put`` before any other reader)."""
    spec = runner.speculator
    if (
        not prep_active()
        or input_batch.num_reqs != 1
        or spec is None
        or getattr(spec, "draft_tokens", None) is None
        or draft_tokens.dim() != 2
        or draft_tokens.shape[0] != 1
        or draft_tokens.shape[1] != runner.req_states.draft_tokens.shape[1]
        or draft_tokens.data_ptr() != spec.draft_tokens.data_ptr()
        or not draft_tokens.is_contiguous()
        or runner.pp_handler is not None
        or runner.pcp_manager is not None
        or runner.adaptive_verification is not None
        or input_batch.has_structured_output_reqs
    ):
        flush_draft_put(runner)
        return False
    flush_draft_put(runner)
    _prep.pending_put = (int(input_batch.idx_mapping_np[0]), draft_tokens)
    if prep_mode() == "check":
        _prep.put_snap = (int(input_batch.idx_mapping_np[0]), draft_tokens.clone())
    return True


def flush_draft_put(runner) -> None:
    """Run a deferred draft-token put now (the same values the stock index_put writes)."""
    put = _prep.pending_put
    if put is None:
        return
    _prep.pending_put = None
    runner.req_states.draft_tokens[put[0]].copy_(put[1][0])
    _prep_count("put flushed")


def draft_put_begin(runner, scheduler_output, dummy_run: bool) -> None:
    """Start of execute_model: keep a deferred put only for a pure continuation of the same single request (new,
    finished or preempted requests may reuse or zero its slot first)."""
    if _prep.pending_put is None:
        return
    if (
        dummy_run
        or scheduler_output.scheduled_new_reqs
        or scheduler_output.finished_req_ids
        or scheduler_output.preempted_req_ids
        or len(scheduler_output.num_scheduled_tokens) != 1
    ):
        flush_draft_put(runner)


def prep_attn(runner, input_batch):
    """prepare_attn: the fused kernel already gathered row 0 and wrote the slot mappings: the stock views."""
    if not _prep.done:
        return None
    _prep.done = False
    bt = runner.block_tables
    bt._num_dirty_rows = input_batch.num_reqs
    n = input_batch.num_reqs_after_padding
    return (
        tuple(t[:n] for t in bt.input_block_tables),
        bt.slot_mappings[:, : input_batch.num_tokens_after_padding],
    )


def _prep_hidden_check(view: torch.Tensor, gathered: torch.Tensor) -> None:
    """check mode: the in-place logits rows against the stock gather (bit patterns)."""
    if _prep.check_buf is None:
        _prep.check_buf = torch.zeros(8, dtype=torch.int64, device=view.device)
    bits = {1: torch.int8, 2: torch.int16, 4: torch.int32}[view.element_size()]
    _prep.check_buf[6] += 1
    if view.shape != gathered.shape:
        _prep.check_buf[7] += 1
    else:
        _prep.check_buf[7] += (view.contiguous().view(bits) != gathered.contiguous().view(bits)).any().to(torch.int64)


def prep_check(runner, input_batch, logits_indices) -> None:
    """check mode, after the stock prepare_attn: compare the fused kernel's snapshot with the stock results."""
    snap = _prep.check
    _prep.check = None
    if snap is None:
        return
    pos, seq_lens, ids, li, rows, sm = snap
    bt = runner.block_tables
    ib = runner.input_buffers
    n = pos.shape[0]
    dev = pos.device
    if _prep.check_buf is None:
        _prep.check_buf = torch.zeros(8, dtype=torch.int64, device=dev)
    b = _prep.check_buf
    bad_pos = (pos != ib.positions[:n]).any() | (seq_lens != ib.seq_lens).any()
    bad_ids = (ids != ib.input_ids[:n]).any() | (li != logits_indices).any()
    bad_bt = torch.zeros((), dtype=torch.bool, device=dev)
    for r, t in zip(rows, bt.input_block_tables):
        bad_bt |= (r != t[0]).any()
    bad_sm = (sm != bt.slot_mappings).any()
    snap_put = _prep.put_snap
    _prep.put_snap = None
    if snap_put is not None:
        bad_sm = bad_sm | (runner.req_states.draft_tokens[snap_put[0]] != snap_put[1][0]).any()
    b[0] += 1
    b[1] += (bad_pos | bad_ids | bad_bt | bad_sm).to(torch.int64)
    b[2] += bad_pos.to(torch.int64)
    b[3] += bad_ids.to(torch.int64)
    b[4] += bad_bt.to(torch.int64)
    b[5] += bad_sm.to(torch.int64)
    _prep.checks += 1
    if _prep.checks % _prep.every == 0:
        v = b.tolist()
        logger.info("[c1fuse-prep-check] steps %d, differing %d (pos/seq_lens %d, ids/logits_indices %d, "
                    "block table %d, slot mappings / draft put %d); logits rows in place %d steps, differing %d",
                    v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])


def prep_active() -> bool:
    m = prep_mode()
    if m in ("1", "check"):
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def skip_draft_gather(runner, input_batch) -> bool:
    """After propose: ``req_states.draft_tokens[idx_mapping]`` re-reads what was just written; without structured
    outputs or PP its values are unused (set_draft_tokens records only the width). With D on: skip the gather."""
    return (
        runner.pp_handler is None
        and not input_batch.has_structured_output_reqs
        and runner.speculator is not None
        and prep_active()
    )


# --------------------------------------------------------------------------- E: index-key completion off the critical path
KEYS_ENV = "VLLM_GLM53_C1FUSE_KEYS"
_KEYS_FEATURE = "c1fuse_keys"


@functools.cache
def keys_mode() -> str:
    """``VLLM_GLM53_C1FUSE_KEYS``: ``0`` (default) S2's index-key completion stays the last launch of the captured
    4-row target graph; ``1`` it leaves the graph and runs on a side stream after each replay, joined before the next
    step's first GPU work; ``ab`` lock-step A/B (arm 1 async; the target FULL graphs are captured per arm); ``check``
    = async + every ``VLLM_GLM53_C1FUSE_KEYS_CHECK_EVERY`` (256) c1v steps every rank digests the step's four rows of
    every full layer's indexer cache and the TP group compares the digests (``[c1fuse-keys-check]``).

    The completion (``c1v/keys.py``) copies the step's index keys from rank 0 into the non-selector ranks' replicas,
    which only stock steps read (prefill, eager); at the end of the graph it holds ranks 3-7 ~30 us past ranks 1-2
    (it waits for rank 0's flag, then copies over NVLink), and the head GEMM + all-gather wait for the slowest rank
    (kprofB 262K: graph end after the last MoE +4.2 us on ranks 1-2, +13.4 on rank 0, +32..35 on ranks 3-7). Same
    kernel, same arguments, same step-tagged flag protocol; the join keeps rank 0's staging rewrite (next step) after
    every non-selector rank's copy, as in the graph."""
    raw = os.environ.get(KEYS_ENV, "0").strip().lower() or "0"
    if raw in ("1", "on"):
        raw = "1"
    elif raw in ("0", "off"):
        raw = "0"
    if raw not in ("0", "1", "ab", "check"):
        logger.warning("%s=%s not understood; off", KEYS_ENV, raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_KEYS_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", KEYS_ENV)
            raw = "1"
    if raw != "0":
        logger.info("c1fuse: S2 index-key completion off the target graph: %s", raw)
    return raw


def _keys_arm_on() -> bool:
    m = keys_mode()
    if m == "0":
        return False
    if m != "ab":
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


class _Keys:
    def __init__(self) -> None:
        self.obj = None  # the target's IndexKeyCompletion whose launch the capture deferred (ranks with a launch)
        self.launch = None
        self.layers: list[int] = []
        self.pos = None
        self.table = None
        self.stream = None
        self.ev_graph = None
        self.ev_done = None
        self.pending = False
        self.steps = 0  # async c1v replays (every rank, launch or not)
        self.checks = 0
        self.bad = 0
        self.logged = False


_keys = _Keys()


def keys_defer(obj, launch, caches, table, pos) -> bool:
    """``IndexKeyCompletion.run`` inside the FULL capture: True = do not record the launch; it runs after replays."""
    if getattr(obj, "prefix", "") != "attn.keys" or not torch.cuda.is_current_stream_capturing():
        return False
    if not _keys_arm_on():
        return False
    _keys.obj, _keys.launch = obj, launch
    _keys.layers, _keys.table, _keys.pos = list(obj.full_layers), table, pos
    if not _keys.logged:
        _keys.logged = True
        logger.info("c1fuse E: S2 index-key completion (mode %d, %d full layers) runs after the target graph on a "
                    "side stream", obj.mode, len(obj.full_layers))
    return True


def _keys_replay_on(batch_desc) -> bool:
    from vllm.config import CUDAGraphMode
    from vllm.models.deepseek_v32.nvidia import c1v

    if batch_desc.cg_mode != CUDAGraphMode.FULL or int(batch_desc.num_tokens) != c1v.ROWS:
        return False
    ctx = c1v._CTX
    if ctx is None or getattr(ctx, "attn_shared", None) is None or not ctx.stage_on("attn"):
        return False
    return _keys_arm_on()


def keys_after_replay(batch_desc) -> None:
    """execute_model, right after the target FULL graph replay: the deferred completion on the side stream."""
    if keys_mode() == "0" or not _keys_replay_on(batch_desc):
        return
    _keys.steps += 1
    _keys.pending = True
    if _keys.launch is None:
        return  # selector ranks 1 .. D-1: no completion launch (as in the graph)
    main = torch.cuda.current_stream()
    if _keys.stream is None:
        # High priority: the single CTA is scheduled as soon as an SM frees (rank 0's flag gates ranks 3-7).
        _keys.stream = torch.cuda.Stream(device=main.device, priority=-1)
        _keys.ev_graph = torch.cuda.Event()
        _keys.ev_done = torch.cuda.Event()
    _keys.ev_graph.record(main)
    _keys.stream.wait_event(_keys.ev_graph)
    _keys.obj.launch(_keys.launch, _keys.stream.cuda_stream)
    _keys.ev_done.record(_keys.stream)


def keys_join() -> None:
    """Start of execute_model (every forward, dummy runs too): the next GPU work waits for the last completion."""
    if not _keys.pending:
        return
    _keys.pending = False
    if _keys.ev_done is not None and _keys.launch is not None:
        torch.cuda.current_stream().wait_event(_keys.ev_done)
    if keys_mode() == "check":
        every = max(1, int(os.environ.get("VLLM_GLM53_C1FUSE_KEYS_CHECK_EVERY", "256")))
        if _keys.steps % every == 0:
            _keys_check()


def _keys_check() -> None:
    """check mode (collective over the TP CPU group): digest the last step's four rows of every full layer's indexer
    cache on every rank; the replicas must be identical. Also reports the completion's bounded-wait timeouts."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v32.nvidia import c1v

    torch.cuda.synchronize()
    ctx = c1v._CTX
    digest, timeouts = 0, 0
    try:
        sh = ctx.attn_shared
        keys_obj = sh.keys
        layers = list(keys_obj.full_layers)
        timeouts = int(keys_obj.epoch[1].item())
        p0 = int(sh.pos.view(-1)[0].item())
        table_addr = int(sh.last_table.data_ptr()) if sh.last_table is not None else 0
        bt = None
        rb = None
        for t in _keys_block_tables():
            if int(t.data_ptr()) == table_addr:
                bt = t
                break
        if bt is not None:
            rb = [int(bt[(p0 + i) >> 6].item()) for i in range(4)]
        acc = 0
        if rb is not None:
            for li in layers:
                kv = ctx.attn[li].layer.self_attn.indexer.k_cache.kv_cache
                kv = kv.view(torch.uint8).view(kv.shape[0], -1)
                for i in range(4):
                    off = (p0 + i) & 63
                    row = torch.cat([kv[rb[i], off * 128 : off * 128 + 128], kv[rb[i], 8192 + off * 4 : 8196 + off * 4]])
                    w = torch.arange(1, row.numel() + 1, device=row.device, dtype=torch.int64)
                    acc = (acc * 1000003 + int((row.to(torch.int64) * w).sum())) % (1 << 61)
        digest = acc if rb is not None else -1
    except Exception as e:  # noqa: BLE001 - the collective below must still run on every rank
        logger.warning("c1fuse E keys check: %s", e)
        digest = -2
    out: list = [None] * get_tp_group().world_size
    dist.all_gather_object(out, (digest, timeouts), group=get_tp_group().cpu_group)
    _keys.checks += 1
    digests = {o[0] for o in out}
    if len(digests) != 1 or -1 in digests or -2 in digests:
        _keys.bad += 1
    if get_tp_group().rank_in_group == 0:
        logger.info("[c1fuse-keys-check] %d checks (%d async steps), replicas differing %d; timeouts per rank %s",
                    _keys.checks, _keys.steps, _keys.bad, [o[1] for o in out])


_KEYS_TABLES: list = []


def keys_register_block_tables(tables) -> None:
    """The runner's input block tables (the keys check finds the step's row 0 among them)."""
    _KEYS_TABLES.clear()
    _KEYS_TABLES.extend(t[0] for t in tables)


def _keys_block_tables():
    return _KEYS_TABLES


# --------------------------------------------------------------------------- audit digest
_digest_n = 0


def digest_step(input_batch, logits: torch.Tensor) -> None:
    """``VLLM_GLM53_C1FUSE_DIGEST`` = file: rank 0 appends ``req step meta digest`` per fused verify step (the
    target logits' bits, position-weighted; one device sync per step: audit runs only)."""
    global _digest_n
    path = os.environ.get("VLLM_GLM53_C1FUSE_DIGEST", "")
    if not path:
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank != 0:
        return
    if logits.dtype == torch.float32:
        bits = logits.contiguous().view(torch.int32).to(torch.int64)
    else:
        bits = logits.contiguous().view(torch.int16).to(torch.int64)
    w = torch.arange(1, bits.numel() + 1, device=bits.device, dtype=torch.int64).view(bits.shape)
    d1 = int((bits * w).sum())
    d2 = int(bits.sum())
    tok = input_batch.input_ids[: logits.shape[0]].tolist()
    pos0 = int(input_batch.positions[0])
    _digest_n += 1
    with open(path, "a") as f:
        f.write(f"{input_batch.req_ids[0]} {pos0} {int(_meta.skip_last)} {int(_meta.poison_last)} {d1} {d2} "
                f"{','.join(str(t) for t in tok)}\n")


# --------------------------------------------------------------------------- JIT warmup
_warmed = False


def warmup(runner) -> None:
    """Compile (no launch) both kernels for temperature 0 and 1 with this server's argument types, so the first
    eligible step does not JIT (a ~1 s stall). Called at the end of the model runner's capture, on every rank."""
    global _warmed
    if _warmed or mode() == "0":
        return
    _warmed = True
    rs, s, spec = runner.rejection_sampler, runner.sampler, runner.speculator
    if rs is None or s is None or spec is None:
        return
    try:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

        k = runner.num_speculative_steps
        lm = runner.model
        vocab = runner.vocab_size
        head = getattr(getattr(lm, "lm_head", None), "num_embeddings_padded", vocab)
        dev = runner.device
        logits = torch.empty(k + 1, max(head, vocab), dtype=runner.model_config.dtype, device=dev)[:, :vocab]
        ib = runner.input_buffers
        hidden = torch.empty(k + 1, spec.hidden_states.shape[1], dtype=spec.hidden_states.dtype, device=dev) if (
            isinstance(spec, TargetDependentARSpeculator)) else None
        for temp in (0.0, 1.0):
            kw = dict(
                logits=logits,
                input_ids=ib.input_ids[: k + 1],
                positions=ib.positions[: k + 1],
                seq_lens=ib.seq_lens[:1],
                slot=0,
                temperature=temp,
                seeds=s.sampling_states.seeds.gpu,
                prefill_len=0,
                synthetic_rates=rs.synthetic_conditional_rates,
                draft_tokens_all=runner.req_states.draft_tokens,
                num_bonus=runner.model_state.num_new_sampled_tokens_per_step,
                num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
                last_sampled_tokens=runner.req_states.last_sampled_tokens,
                total_len=runner.req_states.total_len.gpu,
                all_token_ids=runner.req_states.all_token_ids.gpu,
                output_bin_counts=s.penalties_state.output_bin_counts,
                num_speculative_steps=k,
                temperatures=s.sampling_states.temperature.gpu,
                compile_only=True,
            )
            launch_verify(**kw)
            if hidden is not None and predraft_on():
                kw["predraft"] = dict(
                    hidden_src=hidden,
                    hidden_dst=spec.hidden_states[: k + 1],
                    spec_temperature=spec.temperature,
                    spec_seeds=spec.seeds,
                    spec_idx_mapping=spec.idx_mapping,
                    last_token_indices=spec.last_token_indices,
                    current_draft_step=spec.current_draft_step,
                    draft_input_ids=spec.input_buffers.input_ids,
                    draft_positions=spec.input_buffers.positions,
                    draft_query_start_loc=spec.input_buffers.query_start_loc,
                    draft_seq_lens=spec.input_buffers.seq_lens,
                    next_prefill_tokens=runner.req_states.next_prefill_tokens,
                    max_num_reqs=spec.max_num_reqs,
                )
                launch_verify(**kw)
        if prep_mode() != "0" and runner.block_tables.num_kv_cache_groups > 0:
            li = torch.empty(k + 1, dtype=torch.int64, device=dev)
            _launch_prep(runner, 0, k + 1, k + 1, k, li, compile_only=True)
            _launch_prep(runner, 0, k + 1, k + 1, k, li, compile_only=True,
                         put_src=torch.empty(1, k, dtype=torch.int64, device=dev))
        logger.info("c1fuse: kernels compiled at start-up (temperature 0 / 1, pre-draft %s, prep %s)", predraft_on(),
                    prep_mode())
    except Exception as e:  # noqa: BLE001 - a failed warmup only costs the first step's compile
        logger.warning("c1fuse: start-up compile skipped (%s); the first eligible step compiles", e)
