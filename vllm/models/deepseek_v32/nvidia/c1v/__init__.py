# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 one-request (c1) decode stages on GB300: specialized NVFP4 decode kernels as ordinary vLLM kernels.

vLLM keeps the runtime: the scheduler, Model Runner V2, its FULL CUDA graphs, the MTP speculator, the LM head, the
sampler and the rejection sampler. Inside vLLM's FULL CUDA graph capture of a pure decode step of one request
(``1 + K`` rows; four at MTP K = 3) a decoder layer may run a *stage* on a fused kernel instead of its stock modules.
The kernels are specialized GLM-5.3 NVFP4 GB300 c1 kernels, compiled at start by NVRTC from the generated CUDA in
``ops/glm53_c1`` (the cubins match the recorded digests byte for byte) and launched on vLLM's stream, so the capture records
them into vLLM's own graph. Every other forward (prefill, mixed, eager, memory profiling, other row counts) runs the
stock layers.

Stages (``VLLM_GLM53_C1V_STAGES``, comma list; default ``moe``):

- ``moe`` (S1): layers 3-77 run ``fused_moe_q4_nvfp4``: post-attention RMSNorm, router (sigmoid + correction bias,
  top-8), the routed NVFP4 experts read in place from vLLM's ``flashinfer_cutlass`` tensors, the BF16 shared expert,
  the TP exchange through a peer-memory mailbox and the residual add, in one kernel:
  ``final = BF16(allreduce(routed + shared) + x)`` with ``x`` the reduced residual stream after attention. The next
  layer then starts from ``(final, residual=None)``: a plain input RMSNorm, as after the embedding.

Switch: ``VLLM_GLM53_C1V=1``. Requirements (checked when the stages are built): SM103, TP 4 or 8 over the whole world
(TP8 = two trays), ``--moe-backend flashinfer_cutlass``, no sequence-parallel decode.
"""

import os

import torch

ROWS = 4  # one request at MTP K = 3: the q4 builds


def enabled() -> bool:
    return os.environ.get("VLLM_GLM53_C1V", "0") == "1"


def strict() -> bool:
    """``VLLM_GLM53_C1V_STRICT=1``: fail at boot unless every listed stage builds on every rank and the FULL capture of
    the 4-row decode step records every listed target stage (no silent stock fallback)."""

    return os.environ.get("VLLM_GLM53_C1V_STRICT", "0") == "1"


#: Stages that are not part of this release: the fused target head (S4). Listing it in ``VLLM_GLM53_C1V_STAGES``
#: fails the boot; the supported stages are dense, moe, attn and draft.
UNSUPPORTED_STAGES = frozenset({"head"})


def stages() -> frozenset[str]:
    raw = os.environ.get("VLLM_GLM53_C1V_STAGES", "moe")
    listed = frozenset(s.strip() for s in raw.split(",") if s.strip())
    # GLM-5.3 c1fuse dev: VLLM_GLM53_C1V_ALLOW_HEAD=1 admits the S4 peer-push head for in-server A/Bs.
    blocked = UNSUPPORTED_STAGES - (
        {"head"} if os.environ.get("VLLM_GLM53_C1V_ALLOW_HEAD", "0") == "1" else set()
    )
    unsupported = sorted(listed & blocked)
    if unsupported:
        raise RuntimeError(
            f"GLM-5.3 c1v: VLLM_GLM53_C1V_STAGES={raw!r} lists {', '.join(unsupported)}: not supported in this release "
            "(supported stages: dense, moe, attn, draft)"
        )
    return listed


def layer_filter() -> tuple[int, int]:
    """``VLLM_GLM53_C1V_LAYERS=a-b``: only layers a..b (inclusive) run kernel stages (bisection aid)."""

    raw = os.environ.get("VLLM_GLM53_C1V_LAYERS", "")
    if not raw:
        return (0, 1 << 30)
    lo, _, hi = raw.partition("-")
    return (int(lo), int(hi or lo))


def capturing_full_decode(num_tokens: int) -> bool:
    """True inside vLLM's FULL CUDA graph capture of a ``ROWS``-token pure decode step."""

    if num_tokens != ROWS or not torch.cuda.is_current_stream_capturing():
        return False
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    return get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL


_LOGGED_OFF = False


def log_off_once() -> None:
    """One boot-log line saying the c1 stages are not engaged (release check for the non-c1 rows)."""

    global _LOGGED_OFF
    if not _LOGGED_OFF:
        _LOGGED_OFF = True
        from vllm.logger import init_logger

        init_logger(__name__).info("GLM-5.3 c1v: off (VLLM_GLM53_C1V unset): stock decode layers only")


# ---- S3 (MTP drafter): the draft model registers itself; the executor context is published when built.
_DRAFT_MODEL = None
_CTX = None


def register_draft_model(model) -> None:
    """``DeepseekV32MTP.__init__``: the draft model the S3 stage binds (weakly held)."""

    import weakref

    global _DRAFT_MODEL
    _DRAFT_MODEL = weakref.ref(model)


def draft_model():
    return _DRAFT_MODEL() if _DRAFT_MODEL is not None else None


def publish_context(ctx) -> None:
    global _CTX
    _CTX = ctx


def capturing_full(num_tokens: int, rows: tuple[int, ...]) -> bool:
    """True inside vLLM's FULL CUDA graph capture of a step with ``num_tokens`` in ``rows``."""

    if num_tokens not in rows or not torch.cuda.is_current_stream_capturing():
        return False
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    return get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL


def draft_forward(mtp, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor):
    """S3: the MTP forward inside the draft FULL captures (``(logits_hidden, feedback_hidden)``), else None."""

    ctx = _CTX
    stage = getattr(ctx, "draft", None) if ctx is not None else None
    if stage is None:
        return None
    stage.pending = None
    n = int(input_ids.shape[0])
    if not capturing_full(n, (ROWS, 1)) or not ctx.stage_on("draft"):
        return None
    # dglue hand-over (persistent speculator buffers): draft_tokens and the device max_model_len.
    stage.spec_draft_tokens = getattr(mtp, "c1v_draft_tokens", None)
    stage.spec_mml = getattr(mtp, "c1v_max_model_len", None)
    if n == ROWS:
        lti = getattr(mtp, "c1v_last_token_indices", None)
        if lti is None:
            return _draft_miss(ctx, "the speculator did not hand over last_token_indices")
        out = stage.prefill(input_ids, positions, hidden, lti)
        out = out.expand(ROWS, out.shape[-1])
        stage.end_capture("prefill")
    else:
        step = getattr(mtp, "c1v_draft_step", None)
        if step not in (1, 2):
            return _draft_miss(ctx, f"one-row draft capture without a draft step index ({step!r})")
        out = stage.step(step, input_ids, positions, hidden)
        stage.end_capture(f"step{step}")
    return out, out


def owns(mtp, n: int, mode) -> bool:
    """S3 dglue: inside the FULL draft capture being recorded (``n`` rows, runtime ``mode``) the draft stage engages
    and owns the propose's bookkeeping (draft tokens, the steps' inputs): the speculator records no stock
    bookkeeping there. Same engagement test as ``draft_forward``; False in check mode (stock stays the reference)."""

    ctx = _CTX
    stage = getattr(ctx, "draft", None) if ctx is not None else None
    if stage is None or n not in (ROWS, 1) or not torch.cuda.is_current_stream_capturing():
        return False
    from vllm.config import CUDAGraphMode

    if mode != CUDAGraphMode.FULL or not ctx.stage_on("draft") or not stage.owns_bookkeeping():
        return False
    if getattr(mtp, "c1v_draft_tokens", None) is None or getattr(mtp, "c1v_max_model_len", None) is None:
        return False
    return n == 1 or getattr(mtp, "c1v_last_token_indices", None) is not None


def owns_runtime(prefill_desc) -> bool:
    """S3 dglue, eager side of a propose (after the draft-prefill replay): this propose's draft prefill was the stage's
    FULL 4-row graph in an arm where the stage owns the bookkeeping, so the stock work between the two draft graphs
    (top-k compaction, ``_prepare_decode_inputs``) has no reader when the draft steps replay their FULL graph."""

    ctx = _CTX
    stage = getattr(ctx, "draft", None) if ctx is not None else None
    if stage is None or not ctx.stage_on("draft") or not stage.owns_bookkeeping():
        return False
    from vllm.config import CUDAGraphMode

    return (getattr(prefill_desc, "cg_mode", None) == CUDAGraphMode.FULL
            and int(getattr(prefill_desc, "num_tokens", 0)) == ROWS)


_FLUSH_LOGGED = False


def glue_flush(spec, num_reqs: int) -> None:
    """S3 dglue: the draft prefill replayed the stage's graph (stock epilogue not run) but this propose's draft steps
    run outside their FULL graph: write the stock epilogue's values now (draft token 0 is already in place). Not
    reached in serving (a one-request decode always has its FULL draft-step graph); STRICT refuses it."""

    global _FLUSH_LOGGED
    if strict():
        raise RuntimeError("GLM-5.3 c1v STRICT: draft steps outside their FULL graph after the S3 (dglue) prefill")
    if not _FLUSH_LOGGED:
        _FLUSH_LOGGED = True
        from vllm.logger import init_logger

        init_logger(__name__).warning("GLM-5.3 c1v draft (dglue): eager draft steps after the stage's prefill graph; "
                                      "flushing the stock prefill epilogue")
    lti = spec.last_token_indices[:num_reqs]
    positions = spec.input_buffers.positions[lti]
    spec.input_buffers.positions[:num_reqs] = positions
    spec.sample_src_positions[:num_reqs] = positions + 1
    spec.hidden_states[:num_reqs] = _CTX.draft.prefill_row()


def step_done(col: int) -> None:
    """Check mode with dglue: the speculator wrote draft_tokens[:, col] (inside the same graph)."""

    ctx = _CTX
    stage = getattr(ctx, "draft", None) if ctx is not None else None
    if stage is not None and torch.cuda.is_current_stream_capturing() and ctx.stage_on("draft"):
        stage.step_done(col)


def _draft_miss(ctx, why: str):
    """A FULL draft capture the S3 stage should have engaged but cannot: STRICT raises, else stock (logged once)."""

    if strict():
        raise RuntimeError(f"GLM-5.3 c1v STRICT: draft (S3) not engaged in a FULL draft capture on {ctx.topology} "
                           f"rank {ctx.rank}: {why}")
    if not getattr(ctx, "_draft_miss_logged", False):
        ctx._draft_miss_logged = True
        from vllm.logger import init_logger

        init_logger(__name__).warning("GLM-5.3 c1v draft (S3): a FULL draft capture runs stock: %s", why)
    return None


def take_draft():
    """S3: the draft token the MTP forward just recorded (``sample_draft`` inside the same capture), else None."""

    ctx = _CTX
    stage = getattr(ctx, "draft", None) if ctx is not None else None
    if stage is None or not torch.cuda.is_current_stream_capturing():
        return None
    return stage.take()


# ---- S4 (target head): the causal LM registers itself; compute_logits asks the stage first.
_LM = None


def register_lm(model) -> None:
    import weakref

    global _LM
    _LM = weakref.ref(model)


def lm_model():
    return _LM() if _LM is not None else None


def head_logits(hidden_states: torch.Tensor) -> torch.Tensor | None:
    ctx = _CTX
    stage = getattr(ctx, "head", None) if ctx is not None else None
    if stage is None or hidden_states.dim() != 2 or not ctx.stage_on("head"):
        return None
    return stage.logits(hidden_states)


_PARTIAL_PROPOSES = 0


def lockstep_propose(k: int, configured: int) -> bool:
    """S3: whether a propose with ``k`` draft steps (``configured`` = the speculative config's K) must run its draft
    prefill eagerly (stock). S3's draft-step kernels (the anchored MLA workers) poll for the selection generation S3's
    draft-prefill kernels (the catch-up selector) published, each side counting its own launches. vLLM's skip-drafting
    proposes with K=0 in a step whose drafts no request can use (the step that samples a request's last token) and
    still replays the draft-prefill graph, alone: the step kernels fall one generation behind, and after two such
    proposes the next sparse draft step polls a slot already overwritten and spins forever. So any propose with fewer
    draft steps than configured runs no S3 kernel at all (its draft prefill eager; its draft steps then follow
    ``decode_graph_ok``)."""

    ctx = _CTX
    if ctx is None or getattr(ctx, "draft", None) is None or k == configured:
        return False
    global _PARTIAL_PROPOSES
    _PARTIAL_PROPOSES += 1
    if _PARTIAL_PROPOSES <= 3 or _PARTIAL_PROPOSES % 100 == 0:
        from vllm.logger import init_logger

        init_logger(__name__).info("GLM-5.3 c1v S3: propose #%d with %d of %d draft steps runs its draft prefill "
                                   "eagerly (stock; keeps S3's draft-prefill and draft-step kernels in lock step)",
                                   _PARTIAL_PROPOSES, k, configured)
    return True


def decode_graph_ok(prefill_desc) -> bool:
    """S3: the FULL draft-step graph carries S3's anchored workers, which read the selection S3's draft-prefill graph
    published in the same propose. It may replay only when this propose's draft prefill was that FULL 4-row graph
    (or when S3 is not engaged in this step's graphs: off, or the stock A/B arm); else the draft steps run eagerly."""

    ctx = _CTX
    if ctx is None or getattr(ctx, "draft", None) is None:
        return True
    ctx.draft.report()
    ctx.draft.digest(prefill_desc)
    if not ctx.stage_on("draft"):
        return True
    from vllm.config import CUDAGraphMode

    return (getattr(prefill_desc, "cg_mode", None) == CUDAGraphMode.FULL
            and int(getattr(prefill_desc, "num_tokens", 0)) == ROWS)
