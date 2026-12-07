# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-parallel LM head over the data-parallel group.

With DP attention and an EP MoE (e.g. DEP16 = DP16 attention x EP16 MoE, or
DP8 x TP4 attention groups with an EP32 MoE) every DP rank keeps the whole LM
head of its TP rank and reads it at every logits evaluation: the target verify
and each MTP draft step, i.e. K + 1 times per decode step. DP ranks of an MoE
model step in lock step (idle ranks run dummy batches), so the head can be
split over the DP group instead:

* every DP rank keeps only 1/dp of its TP vocab shard;
* the rows to evaluate are all-gathered over the DP group;
* each rank computes the logits of every DP rank's rows on its vocab slice;
* full-logits callers (verify, probabilistic drafts) get their own rows back
  with an all-to-all; greedy drafts (``get_top_tokens``) only exchange
  (max, argmax) pairs per row.

The math is the stock head's: the same BF16 GEMM per logit (only the GEMM's N
changes), and argmax ties resolve to the lowest vocab id as in the stock
vocab-parallel argmax. Under TP > 1 the result is this TP rank's vocab shard,
which the caller gathers over TP as before.

Every DP rank must evaluate the head the same number of times with the same
row counts. Callers pass the per-rank row counts with ``dvp_rows(counts)``,
computed from values that are identical on every rank (the DP sync's
``num_tokens_across_dp`` or a captured CUDA-graph size), and idle DP ranks
join the verify evaluation from their dummy batch (see the model runner).

``VLLM_DP_VOCAB_PARALLEL_HEAD``: unset/``auto`` (default) enables it for
lock-step DP attention (TP 1) with an EP MoE and speculative decoding when the
head qualifies (unquantized, no bias, no LoRA/added vocab, no PP/PCP/DBO/FT);
``1`` forces it (and raises if it cannot apply); ``0`` disables it; ``ab``
alternates the stock head (arm 0) and this head (arm 1) on the lock-step A/B
schedule of ``vllm.v1.worker.gpu.lockstep_ab`` for in-server A/B runs.

The full TP-shard weight is kept by default: rank-local head evaluations
(prompt logprobs, which only some ranks run) use the stock path on it under
``dvp_bypass()``. ``VLLM_DP_VOCAB_PARALLEL_HEAD_FREE_FULL=1`` frees it
(+(dp-1)/dp of the head for the KV cache) and makes those calls fail.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

ENV_NAME = "VLLM_DP_VOCAB_PARALLEL_HEAD"
FREE_FULL_ENV = "VLLM_DP_VOCAB_PARALLEL_HEAD_FREE_FULL"

# Per-rank row counts of the head evaluation in flight, set by `dvp_rows`.
_ROWS: list[int] | None = None
# Rank-local head evaluations in flight (stock path), set by `dvp_bypass`.
_BYPASS = False
# Largest per-rank row count of any head evaluation (max_num_seqs x (K + 1)), set
# by `enable_dp_vocab_parallel_head`; sizes the fast communicator's buffers.
_MAX_ROWS = 0
# dvp: the verify head's logits return through the fast communicator's
# all-to-all (direct NVLink stores into the final layout) when it has one.
A2A_ENV = "VLLM_DVP_A2A"


def requested_mode() -> str:
    """'auto', 'off', 'on' or 'ab' from VLLM_DP_VOCAB_PARALLEL_HEAD."""
    value = os.environ.get(ENV_NAME, "auto").strip().lower()
    if value in ("", "auto"):
        return "auto"
    if value in ("0", "off", "false", "no"):
        return "off"
    if value in ("1", "on", "true", "yes"):
        return "on"
    if value == "ab":
        return "ab"
    raise ValueError(f"{ENV_NAME}={value!r}: expected auto, 0, 1 or ab")


def auto_disabled_reason(vllm_config) -> str | None:
    """Why the default (auto) mode leaves the head alone, or None to enable.

    Auto mode covers the shapes where the split is known exact and every DP
    rank evaluates the head in lock step: DP attention (DP > 1) of an MoE model
    with expert parallelism (DP engines step together, idle ranks run dummy
    batches) and speculative decoding (the drafter's K heads + the verify).
    """
    parallel_config = vllm_config.parallel_config
    model_config = vllm_config.model_config
    if parallel_config.data_parallel_size <= 1:
        return "data_parallel_size is 1"
    if model_config is None or not model_config.is_moe:
        return "not an MoE model (DP ranks are independent)"
    if not parallel_config.enable_expert_parallel:
        return "expert parallelism is off"
    if vllm_config.speculative_config is None:
        return "no speculative decoding"
    if parallel_config.tensor_parallel_size > 1:
        # DP x TP attention groups (MID shapes) split the TP vocab shard
        # further; enable explicitly (=1) until measured there.
        return "TP > 1 (not yet validated; use VLLM_DP_VOCAB_PARALLEL_HEAD=1)"
    if parallel_config.pipeline_parallel_size > 1:
        return "pipeline parallelism"
    if parallel_config.prefill_context_parallel_size > 1:
        return "prefill context parallelism"
    if parallel_config.use_ubatching:
        return "micro-batching (DBO)"
    if parallel_config.enable_batch_sharded_sampling:
        return "batch-sharded sampling"
    if getattr(parallel_config, "enable_fault_tolerance", False):
        return "fault tolerance"
    if getattr(parallel_config, "enable_elastic_ep", False):
        return "elastic EP"
    if vllm_config.lora_config is not None:
        return "LoRA"
    return None


@contextmanager
def dvp_rows(counts: list[int] | None) -> Iterator[None]:
    """Declare the per-DP-rank row counts of the head evaluations inside.

    `counts[r]` must be the same on every rank and at least the number of
    rows rank r evaluates. None leaves the current setting unchanged.
    """
    global _ROWS
    if counts is None:
        yield
        return
    prev = _ROWS
    _ROWS = counts
    try:
        yield
    finally:
        _ROWS = prev


@contextmanager
def dvp_bypass() -> Iterator[None]:
    """Evaluate the head rank-locally with the stock path (needs the full
    weight): for calls that not every DP rank makes, e.g. prompt logprobs."""
    global _BYPASS
    prev = _BYPASS
    _BYPASS = True
    try:
        yield
    finally:
        _BYPASS = prev


def capped_counts(num_tokens_across_dp: torch.Tensor | None, cap: int) -> list[int] | None:
    """Row counts bounded by each rank's token count and a static cap."""
    if num_tokens_across_dp is None:
        return None
    return [min(int(n), cap) for n in num_tokens_across_dp.tolist()]


def uniform_counts(num_rows: int, dp_size: int) -> list[int]:
    return [num_rows] * dp_size


def _current_rows() -> list[int]:
    if _ROWS is None:
        raise RuntimeError(
            "The DP vocab-parallel LM head was called without row counts "
            f"(dvp_rows). Every DP rank must evaluate the head together; this "
            f"call site is not supported with {ENV_NAME} (e.g. prompt logprobs)."
        )
    return _ROWS


class DPVocabParallelHead:
    """Splits a (TP-sharded) ParallelLMHead over the DP group.

    Attached to the head module as `lm_head.dp_vocab_parallel`; the
    LogitsProcessor routes through it while `active` is True.
    """

    def __init__(
        self,
        lm_head: torch.nn.Module,
        dp_group: GroupCoordinator,
        keep_full_weight: bool,
        arm_fn: Callable[[], int] | None = None,
    ):
        self.group = dp_group
        self.dp_size = dp_group.world_size
        self.dp_rank = dp_group.rank_in_group
        self.keep_full_weight = keep_full_weight
        # Returns the lock-step A/B arm (1 = this head); None = always on.
        self._arm_fn = arm_fn

        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )

        weight = lm_head.weight
        assert weight.dim() == 2, weight.shape
        # A quant config that excludes the head (e.g. ModelOpt's) hands out
        # UnquantizedLinearMethod; either way the weight is a plain [V, H].
        quant_method = getattr(lm_head, "quant_method", None)
        if not isinstance(
            quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ) or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"{ENV_NAME} supports only an unquantized LM head, got "
                f"{type(quant_method).__name__} {weight.dtype}"
            )
        if getattr(lm_head, "bias", None) is not None:
            raise ValueError(f"{ENV_NAME} does not support an LM head bias")
        shard = lm_head.shard_indices
        if shard.num_added_elements_padded != 0:
            raise ValueError(f"{ENV_NAME} does not support added (LoRA) vocab")
        self.tp_rows = weight.shape[0]
        self.hidden_size = weight.shape[1]
        self.slice_rows = -(-self.tp_rows // self.dp_size)
        start = self.dp_rank * self.slice_rows
        end = min(start + self.slice_rows, self.tp_rows)
        self.slice_start = start
        # Vocab ids of this TP shard's original (unpadded) entries, relative to
        # the shard; columns past it are padding and never win the argmax.
        self.shard_vocab_start = shard.org_vocab_start_index
        self.shard_org_rows = shard.num_org_elements

        if end - start == self.slice_rows:
            slice_w = weight.data[start:end]
        else:
            # Last slice of a vocab that does not divide: pad with zero rows so
            # every rank exchanges equal-width slices.
            slice_w = weight.data.new_zeros(self.slice_rows, self.hidden_size)
            if end > start:
                slice_w[: end - start] = weight.data[start:end]
        if keep_full_weight:
            # A/B mode: a view (or the padded copy) next to the full weight.
            self.weight_slice = slice_w
        else:
            self.weight_slice = slice_w.clone() if slice_w.is_contiguous() else slice_w
            # Drop the full TP shard; the stock path can no longer run.
            lm_head.weight.data = self.weight_slice
            # A skinny-GEMM plan picked for the full shape does not fit.
            if getattr(lm_head, "use_skinny_gemm", False):
                lm_head.use_skinny_gemm = False
        if not self.weight_slice.is_contiguous():
            self.weight_slice = self.weight_slice.contiguous()

        self._pynccl = getattr(dp_group.device_communicator, "pynccl_comm", None)
        if self._pynccl is not None and (
            not self._pynccl.available or self._pynccl.disabled
        ):
            self._pynccl = None
        # mtail D3: Lamport all-gathers + Triton argmax (VLLM_DVP_FAST_COMM).
        from vllm.model_executor.layers import dvp_fast

        self._fast_comm = (
            dvp_fast.make_dp_comm(
                dp_group,
                max_rows=_MAX_ROWS,
                hidden=self.hidden_size,
                vocab_cols=self.dp_size * self.slice_rows,
            )
            if dvp_fast.mode() != "0"
            else None
        )
        self._fast_a2a = (
            self._fast_comm is not None
            and hasattr(self._fast_comm, "all_to_all_rows")
            and os.environ.get(A2A_ENV, "1").strip() != "0"
        )
        logger.info(
            "DP vocab-parallel LM head: dp %d, TP-shard rows %d -> %d per rank "
            "(rows %d..%d), %s full weight",
            self.dp_size,
            self.tp_rows,
            self.slice_rows,
            start,
            end,
            "keeping" if keep_full_weight else "freed",
        )

    @property
    def active(self) -> bool:
        if self._arm_fn is None:
            return True
        return self._arm_fn() == 1

    def _fast(self) -> bool:
        if self._fast_comm is None:
            return False
        from vllm.model_executor.layers import dvp_fast

        return dvp_fast.active()

    def _fast_gather_rows(
        self, hidden_states: torch.Tensor, maxc: int
    ) -> torch.Tensor | None:
        """This rank's rows padded to `maxc`, all-gathered over DP with the
        Lamport all-gather: [dp * maxc, H] (rank j's rows at j * maxc), or None."""
        from vllm.model_executor.layers import dvp_fast

        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        num_rows = hidden_states.shape[0]
        if num_rows > maxc:
            return None
        if num_rows < maxc:
            hidden_states = torch.nn.functional.pad(
                hidden_states, (0, 0, 0, maxc - num_rows)
            )
        return dvp_fast.all_gather0(self._fast_comm, hidden_states)

    def _v3_active(self) -> bool:
        comm = self._fast_comm
        return (
            comm is not None
            and hasattr(comm, "v3_active")
            and comm.v3_active()
        )

    def _v3_gather_rows(
        self, hidden_states: torch.Tensor, maxc: int
    ) -> torch.Tensor | None:
        """`_fast_gather_rows` on the v3 transport (kdraft2), or None."""
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        num_rows = hidden_states.shape[0]
        if num_rows > maxc:
            return None
        if num_rows < maxc:
            hidden_states = torch.nn.functional.pad(
                hidden_states, (0, 0, 0, maxc - num_rows)
            )
        x = hidden_states.contiguous()
        if x.numel() * x.element_size() < self._fast_comm.v3_min_bytes:
            return None
        return self._fast_comm.all_gather_v3(x)

    # ------------------------------------------------------------------ comm
    def _all_gather_rows(self, rows: torch.Tensor, counts: list[int]) -> torch.Tensor:
        rows = rows.contiguous()
        comm = self.group.device_communicator
        if all(c == counts[0] for c in counts):
            return comm.all_gather(rows, dim=0)
        return comm.all_gatherv(rows, dim=0, sizes=counts)

    def _all_to_all_rows(
        self, send: torch.Tensor, send_counts: list[int], recv_rows: int
    ) -> torch.Tensor:
        """send[sum(send_counts), C], rows of rank j in its block -> rank j;
        returns [dp, recv_rows, C], block j from rank j."""
        send = send.contiguous()
        recv = send.new_empty(self.dp_size * recv_rows, *send.shape[1:])
        recv_counts = [recv_rows] * self.dp_size
        if self._pynccl is not None:
            self._pynccl.all_to_all_single(recv, send, recv_counts, send_counts)
        else:
            torch.distributed.all_to_all_single(
                recv,
                send,
                output_split_sizes=recv_counts,
                input_split_sizes=send_counts,
                group=self.group.device_group,
            )
        return recv.view(self.dp_size, recv_rows, *send.shape[1:])

    def _local_logits(
        self,
        hidden_states: torch.Tensor,
        apply_slice: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        counts: list[int],
    ) -> torch.Tensor:
        """Logits of every DP rank's rows on this rank's vocab slice:
        [sum(counts), slice_rows], rows grouped by source rank."""
        num_rows = hidden_states.shape[0]
        own = counts[self.dp_rank]
        if num_rows > own:
            raise RuntimeError(
                f"DP vocab-parallel head: {num_rows} rows on DP rank "
                f"{self.dp_rank} exceed the agreed count {own} ({counts})"
            )
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        if num_rows < own:
            pad = hidden_states.new_zeros(own - num_rows, self.hidden_size)
            hidden_states = torch.cat([hidden_states, pad], dim=0)
        gathered = self._all_gather_rows(hidden_states, counts)
        return apply_slice(gathered, self.weight_slice)

    # ----------------------------------------------------------------- calls
    def logits(
        self,
        hidden_states: torch.Tensor,
        apply_slice: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """This rank's rows, logits over this TP rank's whole vocab shard:
        [rows, tp_rows] (padding columns included, as the stock head)."""
        counts = _current_rows()
        num_rows = hidden_states.shape[0]
        own = counts[self.dp_rank]
        if sum(counts) == 0:
            return hidden_states.new_empty(0, self.tp_rows)
        fast_full = None
        if self._fast() and num_rows <= own:
            # Rows padded to the largest count and Lamport-gathered; the logits
            # go back with a uniform all-to-all (padding rows are dropped).
            maxc = max(counts)
            # kdraft2 DVP v3 (VLLM_DVP_COMM_V): the verify head's row gather and
            # logits all-to-all on bulk copies with completion counters, both
            # zero copy (views of the receive stages, consumed before this
            # channel's next call: every rank runs the draft heads' collectives
            # in between). Draft heads keep v1 (faster below ~1 MB).
            v3 = self._v3_active()
            gathered = (
                self._v3_gather_rows(hidden_states, maxc) if v3 else None
            )
            if gathered is None:
                v3 = False
                gathered = self._fast_gather_rows(hidden_states, maxc)
            if gathered is not None:
                local = apply_slice(gathered, self.weight_slice)
                full = None
                if self._fast_a2a and v3:
                    full = self._fast_comm.all_to_all_v3(local, maxc)
                if full is None and self._fast_a2a:
                    full = self._fast_comm.all_to_all_rows(local, maxc)
                if full is None:
                    recv = self._all_to_all_rows(local, [maxc] * self.dp_size, maxc)
                    full = recv.permute(1, 0, 2).reshape(
                        maxc, self.dp_size * self.slice_rows
                    )
                fast_full = full[:num_rows, : self.tp_rows]
                from vllm.model_executor.layers import dvp_fast

                if dvp_fast.mode() != "verify":
                    return fast_full
        local = self._local_logits(hidden_states, apply_slice, counts)
        recv = self._all_to_all_rows(local, counts, own)  # [dp, own, slice]
        full = recv.permute(1, 0, 2).reshape(own, self.dp_size * self.slice_rows)
        stock = full[:num_rows, : self.tp_rows]
        if fast_full is not None:
            from vllm.model_executor.layers import dvp_fast

            dvp_fast.verifier.logits(fast_full, stock)
            dvp_fast.verifier.maybe_log()
        return stock

    def top_tokens(
        self,
        hidden_states: torch.Tensor,
        apply_slice: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        transform: Callable[[torch.Tensor], torch.Tensor] | None,
        vocab_cutoff: int,
        force_stock: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-row (max value fp32, global vocab id fp32) over this TP rank's
        shard, for this rank's rows: two [rows] tensors.

        `vocab_cutoff` = number of valid vocab ids of the processor (ids >= it
        never win), as `LogitsProcessor._mask_outside_vocab`.
        """
        counts = _current_rows()
        num_rows = hidden_states.shape[0]
        own = counts[self.dp_rank]
        if sum(counts) == 0:
            empty = hidden_states.new_empty(0, dtype=torch.float32)
            return empty, empty
        if not force_stock and transform is None and self._fast() and num_rows <= own:
            pair = self._fast_top_tokens(
                hidden_states, apply_slice, counts, vocab_cutoff
            )
            if pair is not None:
                return pair[:, 0], pair[:, 1]
        local = self._local_logits(hidden_states, apply_slice, counts)
        if transform is not None:
            local = transform(local)
        # Valid columns of this slice: original entries of the TP shard below
        # the processor's vocab cutoff.
        valid = min(self.shard_org_rows, vocab_cutoff - self.shard_vocab_start)
        valid_cols = max(0, min(self.slice_rows, valid - self.slice_start))
        if valid_cols < self.slice_rows:
            local[:, valid_cols:] = -float("inf")
        max_vals, max_idx = local.max(dim=-1)
        ids = max_idx + (self.shard_vocab_start + self.slice_start)
        # fp32 holds vocab ids exactly (< 2**24), as the stock TP reduction.
        pairs = torch.stack([max_vals.float(), ids.float()], dim=-1)
        recv = self._all_to_all_rows(pairs, counts, own)  # [dp, own, 2]
        # The first maximum is the lowest DP slice, i.e. the lowest vocab id.
        best = recv[:, :, 0].argmax(dim=0, keepdim=True)  # [1, own]
        vals = recv[:, :, 0].gather(0, best).squeeze(0)
        ids = recv[:, :, 1].gather(0, best).squeeze(0)
        return vals[:num_rows], ids[:num_rows]


def _fast_top_tokens_impl(
    self: DPVocabParallelHead,
    hidden_states: torch.Tensor,
    apply_slice: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    counts: list[int],
    vocab_cutoff: int,
    ids_only: bool = False,
) -> torch.Tensor | None:
    """`top_tokens` with Lamport all-gathers and Triton argmax (mtail D3):
    rows all-gathered (padded to the largest count), slice GEMM, per-row first
    max over the slice, every row's pair all-gathered over DP, then (largest
    value, lowest id) over the DP slices for this rank's rows."""
    from vllm.model_executor.layers import dvp_fast

    num_rows = hidden_states.shape[0]
    maxc = max(counts)
    gathered = self._fast_gather_rows(hidden_states, maxc)
    if gathered is None:
        return None
    local = apply_slice(gathered, self.weight_slice)  # [dp * maxc, slice]
    valid = min(self.shard_org_rows, vocab_cutoff - self.shard_vocab_start)
    valid_cols = max(0, min(self.slice_rows, valid - self.slice_start))
    pairs = dvp_fast.slice_argmax(
        local, valid_cols, self.shard_vocab_start + self.slice_start
    )  # [dp * maxc, 2]
    pairs_all = dvp_fast.all_gather0(self._fast_comm, pairs)  # [dp * dp * maxc, 2]
    if pairs_all is None:
        return None
    # [num_rows, 2] fp32 (value, id): this TP shard's best for this rank's rows;
    # ids_only (kdraft, TP 1): int64 ids [num_rows] straight from the reduction
    # (the same values as pairs[:, 1].to(int64): ids < 2**24 are exact in fp32).
    return dvp_fast.pair_reduce(
        pairs_all,
        self.dp_size,
        self.dp_size * maxc * 2,
        self.dp_rank * maxc,
        num_rows,
        out_pairs=not ids_only,
    )


DPVocabParallelHead._fast_top_tokens = _fast_top_tokens_impl


def fast_top_pairs(
    dvp: DPVocabParallelHead,
    hidden_states: torch.Tensor,
    apply_slice: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    vocab_cutoff: int,
    ids_only: bool = False,
) -> torch.Tensor | None:
    """[rows, 2] fp32 (value, id) of this TP shard via the fast path (mtail D3),
    or None when it does not apply (the caller then uses `top_tokens`).
    ids_only: int64 ids [rows] instead (TP 1, where the shard is the whole vocab)."""
    if not dvp._fast():
        return None
    counts = _current_rows()
    if sum(counts) == 0 or hidden_states.shape[0] > counts[dvp.dp_rank]:
        return None
    return dvp._fast_top_tokens(
        hidden_states, apply_slice, counts, vocab_cutoff, ids_only=ids_only
    )


def get_dvp(lm_head: torch.nn.Module) -> DPVocabParallelHead | None:
    dvp = getattr(lm_head, "dp_vocab_parallel", None)
    if dvp is None or not dvp.active:
        return None
    if _BYPASS:
        if not dvp.keep_full_weight:
            raise RuntimeError(
                f"A rank-local LM head evaluation (e.g. prompt logprobs) needs the "
                f"full head; unset {FREE_FULL_ENV}."
            )
        return None
    return dvp


def _lm_heads(model: torch.nn.Module) -> list[torch.nn.Module]:
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    seen: dict[int, torch.nn.Module] = {}
    for module in model.modules():
        if isinstance(module, ParallelLMHead):
            seen.setdefault(id(module), module)
    return list(seen.values())


def enable_dp_vocab_parallel_head(
    target_model: torch.nn.Module,
    draft_model: torch.nn.Module | None,
    vllm_config,
    mode: str,
    arm_fn: Callable[[], int] | None,
) -> list[DPVocabParallelHead]:
    """Split every LM head of the target (and drafter) over the DP group.

    Heads tied to an input embedding are left alone (the embedding needs the
    full table). Returns the installed head states.
    """
    from vllm.distributed.parallel_state import get_dp_group

    parallel_config = vllm_config.parallel_config
    if parallel_config.data_parallel_size <= 1:
        logger.warning("%s ignored: data_parallel_size is 1", ENV_NAME)
        return []
    if parallel_config.enable_batch_sharded_sampling:
        raise ValueError(f"{ENV_NAME} is incompatible with batch-sharded sampling")
    if parallel_config.pipeline_parallel_size > 1:
        raise ValueError(f"{ENV_NAME} does not support pipeline parallelism")

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    models = [target_model] + ([draft_model] if draft_model is not None else [])
    embed_ptrs = set()
    for model in models:
        for module in model.modules():
            is_input_embedding = isinstance(module, torch.nn.Embedding) or (
                isinstance(module, VocabParallelEmbedding)
                and not isinstance(module, ParallelLMHead)
            )
            w = getattr(module, "weight", None)
            if is_input_embedding and isinstance(w, torch.Tensor):
                embed_ptrs.add(w.data_ptr())
    heads: list[torch.nn.Module] = []
    for model in models:
        for head in _lm_heads(model):
            if head not in heads:
                heads.append(head)
    installed = []
    dp_group = get_dp_group()
    global _MAX_ROWS
    spec = vllm_config.speculative_config
    k = getattr(spec, "num_speculative_tokens", 0) or 0
    _MAX_ROWS = vllm_config.scheduler_config.max_num_seqs * (k + 1)
    keep_full = mode == "ab" or os.environ.get(FREE_FULL_ENV, "0") != "1"
    for head in heads:
        if getattr(head, "dp_vocab_parallel", None) is not None:
            installed.append(head.dp_vocab_parallel)
            continue
        if head.weight.data_ptr() in embed_ptrs:
            logger.warning(
                "%s: skipping an LM head tied to an input embedding", ENV_NAME
            )
            continue
        try:
            dvp = DPVocabParallelHead(
                head, dp_group, keep_full_weight=keep_full, arm_fn=arm_fn
            )
        except ValueError as e:
            if mode != "auto":
                raise
            logger.info("%s (auto) not applied: %s", ENV_NAME, e)
            continue
        head.dp_vocab_parallel = dvp
        installed.append(dvp)
    if any(not d.keep_full_weight for d in installed):
        torch.accelerator.empty_cache()
    return installed
