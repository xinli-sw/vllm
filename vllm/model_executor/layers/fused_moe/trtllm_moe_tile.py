# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode token-tile rule for trtllm-gen FP4 routed MoE.

FlashInfer's autotuner picks the trtllm-gen MoE tactic (token tile N and kernel
config) per num_tokens bucket by profiling synthetic, uniformly routed inputs.
Real MoE routing is heavy-tailed: in a decode step the hottest local experts
receive several times the mean rows, and the receiving rank holding them sets
the end of the EP combine for every rank. A tile tuned for the uniform mean
(N = 8 or 16 tokens at MID decode) makes a hot expert take many token tiles,
each re-reading the expert's weight tile. N = 32 costs cold experts nothing
measurable, since weight streaming bounds them.

Rule: for expert-parallel NVFP4 trtllm-gen MoE calls whose mean routed rows per expert
(num_tokens * top_k / num_experts) lies in [7, 32], use token tile 32 with the
kernel's default config (tactic ``[32, -1]``). Other calls keep the
autotuner's choice: prefill chunks above the range, small decode batches below
it, and calls where the autotuner already picked a tile of 32 or more (its
config is kept, e.g. HT DEP16 L12).

num_tokens is the MoE input's row count, the same quantity the autotuner
buckets on. Behind the one-sided EP dispatch it includes padding rows
(ep_size x max tokens per source rank). MID DP8xTP4 EP32 L3 therefore sees 192
rows, a mean of 6.0, and stays excluded by design: under uniform routing its
MoE section was 2.2 us worse.

Evidence:
- bit-identical outputs across tactics;
- inside the range, better or neutral even under uniform routing;
- below it, worse under uniform routing (trtllm-gen's finalize slows down
  after a tile-32 FC2);
- in-server lock-step A/B: MID K6 L8 -0.20 ms/step, HT DEP16 K3
  L7 -0.66 ms/step.

VLLM_TRTLLM_MOE_TILE:
  auto  the rule (default)
  0     stock autotuner choice
  32    the rule (same as auto)
  ab    lock-step A/B (arm 0 stock, arm 1 the rule); the target model's FULL
        graphs are captured per arm
"""

from __future__ import annotations

import functools
import os

from vllm.logger import init_logger

logger = init_logger(__name__)

_FEATURE = "moetile"
_OP = "flashinfer::trtllm_fp4_block_scale_moe"
_TILE = 32
_MIN_MEAN_ROWS = 7.0
_MAX_MEAN_ROWS = 32.0
_installed = False
_logged_rows: set[int] = set()


@functools.cache
def _mode() -> str:
    raw = os.environ.get("VLLM_TRTLLM_MOE_TILE", "auto").strip().lower() or "auto"
    if raw == "auto":
        raw = "32"
    if raw not in ("0", "32", "ab"):
        logger.warning("VLLM_TRTLLM_MOE_TILE=%s not understood; rule on (32)", raw)
        raw = "32"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_TRTLLM_MOE_TILE=ab needs lockstep_ab; using the rule (32)")
            raw = "32"
    if raw != "0":
        _install()
        logger.info(
            "trtllm-gen MoE decode tile rule: %s (tile %d when %g <= mean rows per expert <= %g)",
            raw,
            _TILE,
            _MIN_MEAN_ROWS,
            _MAX_MEAN_ROWS,
        )
    return raw


def register() -> None:
    """Resolve the mode once, at model build time (registers the A/B feature)."""
    _mode()


def _active() -> bool:
    mode = _mode()
    if mode == "32":
        return True
    if mode != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def rule_tactic(num_tokens: int, top_k: int, num_experts: int) -> list[int] | None:
    """The tactic the rule picks for one call, or None to keep the autotuner's."""
    if num_tokens <= 0 or num_experts <= 0:
        return None
    mean_rows = num_tokens * top_k / num_experts
    if mean_rows < _MIN_MEAN_ROWS or mean_rows > _MAX_MEAN_ROWS:
        return None
    return [_TILE, -1]


def _tactic_for_call(inputs, kwargs) -> list[int] | None:
    try:
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

        hidden = inputs[MoeRunnerInputs.idx("hidden_states")]
        topk_ids = inputs[MoeRunnerInputs.idx("topk_ids")]
    except (ImportError, AttributeError, IndexError, KeyError, ValueError):
        return None
    if hidden is None:
        return None
    top_k = int(topk_ids.shape[-1]) if topk_ids is not None and topk_ids.dim() == 2 else 8
    num_experts = int(kwargs.get("num_experts") or 0)
    # Scope: expert-parallel layers (fewer local than global experts), the
    # receive-side shapes the evidence covers. TP-sharded MoE keeps the tuner.
    w1 = kwargs.get("gemm1_weights")
    if w1 is None or int(w1.shape[0]) >= num_experts:
        return None
    return rule_tactic(int(hidden.shape[0]), top_k, num_experts)


def _tuned_tile_at_least(tactic, tile: int) -> bool:
    """True when the autotuner already picked a token tile >= `tile`: keep its config."""
    try:
        return tactic != -1 and int(tactic[0]) >= tile
    except (TypeError, IndexError, ValueError):
        return False


def _log_selection(inputs, kwargs, tuned, forced) -> None:
    """Once per MoE input row count: the rule's choice and the tuner's."""
    try:
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

        rows = int(inputs[MoeRunnerInputs.idx("hidden_states")].shape[0])
        topk_ids = inputs[MoeRunnerInputs.idx("topk_ids")]
        top_k = int(topk_ids.shape[-1]) if topk_ids is not None and topk_ids.dim() == 2 else 8
    except (ImportError, AttributeError, IndexError, KeyError, ValueError):
        return
    if rows in _logged_rows:
        return
    _logged_rows.add(rows)
    num_experts = int(kwargs.get("num_experts") or 0)
    logger.info(
        "trtllm-gen MoE tile rule: rows=%d top_k=%d experts=%d mean rows/expert=%.2f -> tactic %s "
        "(autotuner: %s)",
        rows,
        top_k,
        num_experts,
        rows * top_k / max(1, num_experts),
        list(forced),
        tuned if tuned == -1 else list(tuned),
    )


def _install() -> None:
    global _installed
    if _installed:
        return
    import flashinfer.autotuner.autotuner as fi_autotuner

    original = fi_autotuner.AutoTuner.choose_one

    def choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs):
        # Tuning and the tuner's cache behave as stock; only the returned tactic changes.
        runner, tactic = original(self, custom_op, runners, tuning_config, inputs, **kwargs)
        if custom_op == _OP and _active() and not _tuned_tile_at_least(tactic, _TILE):
            forced = _tactic_for_call(inputs, kwargs)
            if forced is not None:
                _log_selection(inputs, kwargs, tactic, forced)
                return runners[0], forced
        return runner, tactic

    fi_autotuner.AutoTuner.choose_one = choose_one
    _installed = True
