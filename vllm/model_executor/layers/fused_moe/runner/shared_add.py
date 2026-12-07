# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Leave a MoE layer's `shared + routed` add to its consumer (`VLLM_GLM53_FOLD_SHARED_ADD`).

A model whose next op is a fused residual add + RMSNorm can take the shared and
routed outputs separately and add them inside that norm kernel, saving one
launch per MoE layer on the critical path. The model opts a layer in by setting
`MoERunner.fold_shared_add = True`; the runner then returns a
`SharedAddPending(routed, shared)` (only for decode-sized calls whose final
reduction is a no-op) and the consumer must accept it (`materialize()` gives the
stock tensor).

Modes: ``auto`` (default) on when the model runs at TP 1 (DEP decode, where the
fused kernel is bit-identical to the stock add + PDL norm), off at TP > 1 (the
sequence-parallel path's stock C++ norm sums squares in another order: opt in with
``1`` after a logprob check); ``0`` off; ``1`` on; ``ab`` lock-step in-server A/B
(arm 1 folds; `vllm.v1.worker.gpu.lockstep_ab`, FULL graphs captured per arm).
"""

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

FOLD_MAX_TOKENS = 64
_FEATURE = "shadd"


class SharedAddPending(tuple):
    """(routed, shared): the MoE output before its shared-expert add."""

    __slots__ = ()

    def __new__(cls, routed: torch.Tensor, shared: torch.Tensor):
        return super().__new__(cls, (routed, shared))

    @property
    def routed(self) -> torch.Tensor:
        return self[0]

    @property
    def shared(self) -> torch.Tensor:
        return self[1]

    @property
    def shape(self) -> torch.Size:
        return self[0].shape

    def materialize(self) -> torch.Tensor:
        # The stock order of the runner: shared_output + fused_output.
        return self[1] + self[0]


def materialize(x):
    return x.materialize() if isinstance(x, SharedAddPending) else x


def pglue_add3_on(rows: int) -> bool:
    """pkern3 N1 (VLLM_GLM53_PGLUE names add3): also fold prefill-sized calls (> FOLD_MAX_TOKENS rows, eager);
    the consumer's add + RMSNorm is then the exact C++-order kernel (glm53_pglue.add3_rms_norm)."""
    raw = os.environ.get("VLLM_GLM53_PGLUE", "")
    if not raw or raw == "0":
        return False
    from vllm.models.deepseek_v32.nvidia.ops import glm53_pglue

    return glm53_pglue.on("add3", rows)


@functools.cache
def _mode() -> str:
    raw = os.environ.get("VLLM_GLM53_FOLD_SHARED_ADD", "auto").strip().lower() or "auto"
    if raw not in ("auto", "0", "1", "ab", "verify"):
        logger.warning("VLLM_GLM53_FOLD_SHARED_ADD=%s not understood; auto", raw)
        raw = "auto"
    if raw == "auto":
        return raw
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_GLM53_FOLD_SHARED_ADD=ab needs lockstep_ab; on")
            return "1"
    if raw != "0":
        logger.info("MoE shared-expert add folded into the next norm: %s", raw)
    return raw


def _sp_pdl_norm_on() -> bool:
    """mtail M4: at TP > 1 the sequence-parallel input norm is the PDL Triton
    add + RMSNorm when the GLM-5.3 decode table is on (not in its A/B mode) and
    VLLM_GLM53_PDL_NORM is not 0; the fold is then bit-identical (verified at
    MID DP8xTP4: 0 of ~190K rows per rank differ)."""
    try:
        from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm
    except ImportError:
        return False
    return (
        glm53_decode_gemm.requested_mode() == "1"
        and os.environ.get("VLLM_GLM53_PDL_NORM", "1") != "0"
    )


def register(tp_size: int = 1) -> bool:
    """Resolve the mode at model build time; True if the model should opt its
    MoE layers in (``auto``: at TP 1, and at TP > 1 when the SP input norm is
    the PDL Triton one, where the fold is bit-exact)."""
    mode = _mode()
    if mode == "auto":
        on = tp_size == 1 or _sp_pdl_norm_on()
        if on:
            logger.info(
                "MoE shared-expert add folded into the next norm: auto (TP %d)", tp_size
            )
        return on
    return mode != "0"


def active() -> bool:
    mode = _mode()
    if mode != "ab":
        return mode in ("1", "auto", "verify")
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


class _Verifier:
    """VLLM_GLM53_FOLD_SHARED_ADD=verify (mtail M4 gate): every fold also runs the
    stock path (shared + routed, then the add + RMSNorm the layer would run) on
    copies and counts rows whose output or new residual differ in any bit.
    Device-side counters; logged from eager calls (run with --enforce-eager)."""

    def __init__(self) -> None:
        self.buf: torch.Tensor | None = None  # [rows checked, rows differing, max |d| x 1e6]
        self.calls = 0

    def check(self, out, res, ref_out, ref_res) -> None:
        if self.buf is None:
            self.buf = torch.zeros(3, dtype=torch.int64, device=out.device)
        b = self.buf
        b[0] += out.shape[0]
        bad = (out.view(torch.int16) != ref_out.view(torch.int16)).any(dim=-1) | (
            res.view(torch.int16) != ref_res.view(torch.int16)
        ).any(dim=-1)
        b[1] += bad.sum()
        d = (out.float() - ref_out.float()).abs().amax() * 1e6
        b[2] = torch.maximum(b[2], d.to(torch.int64))
        self.calls += 1
        if self.calls % 500 == 0 and not torch.cuda.is_current_stream_capturing():
            checked, diff, maxd = self.buf.tolist()
            logger.info(
                "[shadd-verify] calls %d rows checked %d, differing %d, max|d| %.3g",
                self.calls, checked, diff, maxd / 1e6,
            )


verifier = _Verifier()
