# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize the routed MoE input on the shared-expert stream (`VLLM_MOE_AUX_QUANT`).

In decode, the routed pre-dispatch chain (router GEMM -> top-k -> input quant ->
dispatch prepare) is on the critical path of every MoE layer, while the shared
experts run beside it on the aux stream with tens of microseconds of slack. The
input quantization does not depend on the router, so it can run first on the
aux stream (before the shared experts), concurrently with the router GEMM and
top-k; the dispatch prepare waits on its event instead of launching it. This
also starts the shared experts' GEMMs a little later, so the router GEMM sees
less SM contention. Same kernel, same inputs: bit-identical.

Applies to prepare/finalize classes with a `prequant` slot (the one-sided
all-to-all). Modes: ``1`` on (default), ``0`` off, ``ab`` lock-step in-server A/B
(arm 1 on; `vllm.v1.worker.gpu.lockstep_ab`, FULL graphs captured per arm).
"""

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_FEATURE = "auxq"


@functools.cache
def _mode() -> str:
    raw = os.environ.get("VLLM_MOE_AUX_QUANT", "1").strip().lower() or "1"
    if raw not in ("0", "1", "ab"):
        logger.warning("VLLM_MOE_AUX_QUANT=%s not understood; on", raw)
        return "1"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_MOE_AUX_QUANT=ab needs lockstep_ab; on")
            return "1"
    if raw == "ab":
        logger.info("MoE routed input quantized on the shared-expert stream: ab")
    return raw


def register() -> None:
    _mode()


def active() -> bool:
    mode = _mode()
    if mode != "ab":
        return mode == "1"
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def make_pre_fn(prepare_finalize, fused_experts, hidden_states: torch.Tensor):
    """Return a pre_fn for SharedExperts.maybe_forward_async that quantizes
    `hidden_states` exactly as the prepare would and hands the result to it, or
    None when the prepare cannot take a pre-quantized input."""
    if not hasattr(prepare_finalize, "prequant"):
        return None
    qc = getattr(fused_experts, "quant_config", None)
    if (
        qc is None
        or getattr(fused_experts, "expects_unquantized_inputs", True)
        or qc.quant_dtype != "nvfp4"
        or qc.a1_gscale is None
    ):
        return None
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input

    def pre_fn(aux_stream: torch.cuda.Stream) -> None:
        q, sf = moe_kernel_quantize_input(
            hidden_states,
            qc.a1_gscale,
            qc.quant_dtype,
            qc.per_act_token_quant,
            qc.block_shape,
            is_scale_swizzled=False,  # as the one-sided prepare: swizzle after comm
            mx_alignment=qc.mx_alignment,
        )
        done = torch.cuda.Event()
        done.record(aux_stream)
        prepare_finalize.prequant = (hidden_states, q, sf, done)

    return pre_fn
