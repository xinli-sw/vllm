# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the c1 stages once per rank (the model's first eager forward: after the weights are processed, before the
memory profile and the CUDA graph captures) and hand them to the decoder layers of the captured decode steps."""

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger

import collections

from . import layer_filter, stages, strict
from .arena import PeerMailboxes

logger = init_logger(__name__)


class C1vContext:
    def __init__(self, model) -> None:
        from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

        from ..glm53_c1 import topology

        tp = get_tensor_model_parallel_world_size()
        if tp not in (4, 8):
            raise RuntimeError(f"GLM-5.3 c1v stages serve TP4 or TP8, not TP{tp}")
        if torch.distributed.get_world_size() != tp:
            raise RuntimeError("GLM-5.3 c1v stages need TP over the whole world (no DP / PP)")
        topology.select(tp)
        self.topology = "tp4" if tp == 4 else "tp8x2"
        self.rank = get_tensor_model_parallel_rank()
        self.world = tp
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.keepalive: list = []
        self.stages = stages()
        self.moe: dict[int, object] = {}
        # STRICT bookkeeping: stages that built here, launches recorded in the current FULL capture, and stages this
        # configuration declines on purpose (logged at boot; e.g. the draft stage under probabilistic drafting).
        self.built: set[str] = set()
        self.declined: dict[str, str] = {}
        self.capture_launches: collections.Counter = collections.Counter()
        self.engaged_logged = False
        self.attn: dict[int, object] = {}
        # VLLM_GLM53_C1V_AB=attn[,moe]: in-server lock-step A/B of those stages (arm 1 = stage on; both arms' FULL
        # graphs are captured and alternate on the same step on every rank: vllm/v1/worker/gpu/lockstep_ab.py).
        import os

        self.ab_stages = frozenset(
            s.strip() for s in os.environ.get("VLLM_GLM53_C1V_AB", "").split(",") if s.strip()
        ) & self.stages
        self._ab = None
        if self.ab_stages:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            self._ab = get_lockstep_ab()
            if self._ab is not None:
                # The draft-graph levers (S3 pseudo-stages) change only the drafter's graphs, which are captured per arm
                # whenever an A/B is on; the target's FULL graphs only for a target stage under the A/B.
                from .draft import LEVERS

                self._ab.register("glm53_c1v_" + "_".join(sorted(self.ab_stages)),
                                  target_graphs=bool(self.ab_stages - {"draft", *LEVERS}))
        self.attn_shared = None
        lo, hi = layer_filter()
        slices: list[tuple[str, int]] = []
        attn_groups: list[list[int]] = []
        if "attn" in self.stages:
            from . import attn

            # Whole selection groups only: a shared layer reads its full layer's selection mailbox.
            attn_groups = [g for g in attn.selection_groups(model) if lo <= g[0] and g[-1] <= hi]
            self.attn_shared = attn.AttnShared(self, model, [i for g in attn_groups for i in g])
            slices += attn.mailbox_slices(attn_groups)
        moe_layers: list[int] = []
        if "moe" in self.stages:
            from . import moe

            moe.load(self)
            moe_layers = [
                i for i, layer in enumerate(model.layers)
                if lo <= i <= hi and isinstance(getattr(layer, "mlp", None), DeepseekV2MoE)
                and moe.routed_experts_module(layer.mlp).w13_weight.dtype == torch.uint8
            ]
            slices += moe.mailbox_slices(self.moe_constants, moe_layers)
        dense_layers: list[int] = []
        if "dense" in self.stages:
            from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP

            from . import dense

            dense.load(self)
            dense_layers = [
                i for i, layer in enumerate(model.layers)
                if lo <= i <= hi and isinstance(getattr(layer, "mlp", None), DeepseekV2MLP)
            ]
            slices += dense.mailbox_slices(self.dense_constants, dense_layers)
        # S3 (VLLM_GLM53_C1V_STAGES=...,draft): the MTP drafter's stage over the registered draft model.
        self.draft = None
        draft_mtp = None
        if "draft" in self.stages:
            from . import draft, draft_model

            draft_mtp = draft_model()
            why = "no MTP draft model registered" if draft_mtp is None else draft.supported(self, draft_mtp)
            if why is not None:
                logger.warning("GLM-5.3 c1v draft (S3) off: %s; the stock drafter runs", why)
                self.declined["draft"] = why
                draft_mtp = None
                for name in sorted(set(draft.LEVERS) & set(self.stages)):
                    self.declined[name] = "the draft stage is off"
            else:
                slices += draft.mailbox_slices(self)
                for name in sorted((set(draft.LEVERS) & set(self.stages)) - draft.levers_wanted(self)):
                    self.declined[name] = "a TP8x2 build (not validated at TP4)"
                    logger.warning("GLM-5.3 c1v draft (S3) %s off: %s", name, self.declined[name])
        else:
            from .draft import LEVERS

            for name in sorted(set(LEVERS) & set(self.stages)):
                self.declined[name] = "the draft stage is not listed"
        self.mailboxes = PeerMailboxes(get_tp_group().cpu_group, self.device, slices)
        if self.attn_shared is not None:
            from .attn import AttnStage

            self.attn_shared.attach(attn_groups)
            for g in attn_groups:
                for i in g:
                    self.attn[i] = AttnStage(self, i, model.layers[i], g[0])
            if self.attn and self.attn_shared.keys_ok:
                self.mark_built("attn")
        if "moe" in self.stages:
            from .moe import MoEStage

            for i in moe_layers:
                self.moe[i] = MoEStage(self, i, model.layers[i])
        if dense_layers:
            # The FFN slot (``layer._c1v_moe``) takes the dense stage on layers 0-2: same h -> h' contract.
            from pathlib import Path

            from vllm.config import get_current_vllm_config

            from ..glm53_c1.checkpoint import CheckpointReader
            from .dense import DenseStage

            reader = CheckpointReader(Path(get_current_vllm_config().model_config.model), device=self.device)
            for i in dense_layers:
                self.moe[i] = DenseStage(self, i, reader)
        if moe_layers:
            self.mark_built("moe")
        if dense_layers:
            self.mark_built("dense")
        self.last_target_layer = max(self.moe) if self.moe else None
        if draft_mtp is not None:
            from .draft import DraftStage

            self.draft = DraftStage(self, draft_mtp)
            self.mark_built("draft")
        # S4 (VLLM_GLM53_C1V_STAGES=...,head): the target logits through peer memory (stock sampler).
        self.head = None
        if "head" in self.stages:
            from . import lm_model

            lm = lm_model()
            if lm is None:
                logger.warning("GLM-5.3 c1v head (S4) off: no causal LM registered")
            else:
                from .head import HeadStage

                self.head = HeadStage(self, lm)
                self.mark_built("head")
        torch.cuda.synchronize(self.device)
        logger.info(
            "GLM-5.3 c1v: stages %s built on %s rank %d: MoE layers %s..%s (%d), dense layers %s, attention layers "
            "%s..%s (%d), mailboxes %.1f MB",
            sorted(self.stages), self.topology, self.rank,
            moe_layers[0] if moe_layers else "-", moe_layers[-1] if moe_layers else "-", len(moe_layers),
            dense_layers, min(self.attn) if self.attn else "-", max(self.attn) if self.attn else "-", len(self.attn),
            self.mailboxes.total / 2**20,
        )

    def stage_on(self, name: str) -> bool:
        """False only in the A/B's arm 0 for a stage under ``VLLM_GLM53_C1V_AB`` (decided at capture)."""

        if name not in self.ab_stages or self._ab is None:
            return True
        return self._ab.current_arm() == 1

    def attn_stage(self, idx: int):
        return self.attn.get(idx) if self.attn and self.stage_on("attn") else None

    def attn_finish(self) -> None:
        """After the last layer (inside the capture): the attention stage's index-key completion; a no-op without it."""

        if self.attn_shared is not None and self.attn and self.stage_on("attn"):
            self.attn_shared.finish(self.attn)
            if self.last_target_layer is None and torch.cuda.is_current_stream_capturing():
                # No MoE stage to close the target capture's STRICT check: do it after the last layer.
                self.end_target_capture()

    def attn_step(self, positions: torch.Tensor) -> None:
        """Per-step inputs of the attention stage (inside the capture, before layer 0); a no-op without it."""

        if self.attn_shared is not None and self.attn and self.stage_on("attn"):
            self.attn_shared.step(positions)


    # ---- STRICT mode (VLLM_GLM53_C1V_STRICT=1) -------------------------------------------------------------
    # Stage owners call mark_built(name) when their stage built on this rank and count(name) for every launch they
    # record inside a FULL capture; the target forward's last stage launch calls end_target_capture().

    TARGET_STAGES = frozenset({"moe", "dense", "attn"})

    def mark_built(self, name: str) -> None:
        self.built.add(name)

    def count(self, name: str) -> None:
        if torch.cuda.is_current_stream_capturing():
            self.capture_launches[name] += 1

    def check_built(self) -> None:
        missing = sorted(set(self.stages) - self.built - set(self.declined))
        if missing and strict():
            raise RuntimeError(f"GLM-5.3 c1v STRICT: stages {missing} did not build on {self.topology} rank {self.rank}")
        if missing:
            logger.warning("GLM-5.3 c1v: stages %s did not build on rank %d: stock layers there", missing, self.rank)
        if strict():
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
            mode = getattr(cfg.compilation_config, "cudagraph_mode", None)
            has_full = bool(getattr(mode, "has_full_cudagraphs", lambda: False)())
            if not has_full:
                raise RuntimeError(f"GLM-5.3 c1v STRICT: cudagraph_mode {mode} has no FULL decode graphs")

    def end_target_capture(self) -> None:
        """At the last target-stage launch of a FULL 4-row capture: every listed target stage must have launched."""

        # Under the lock-step A/B (VLLM_GLM53_C1V_AB), a stage of ab_stages is off in arm 0's capture by design.
        want = sorted(name for name in set(self.stages) & self.TARGET_STAGES if self.stage_on(name))
        seen = {name: self.capture_launches.get(name, 0) for name in want}
        self.capture_launches.clear()
        absent = [name for name, n in seen.items() if n == 0]
        if absent and strict():
            raise RuntimeError(f"GLM-5.3 c1v STRICT: the FULL 4-row capture recorded no {absent} launches "
                               f"on {self.topology} rank {self.rank} ({seen})")
        if not self.engaged_logged:
            self.engaged_logged = True
            logger.info("GLM-5.3 c1v: engaged stages %s in the FULL 4-row decode graph on %s rank %d (launches %s)",
                        sorted(n for n, k in seen.items() if k > 0), self.topology, self.rank, seen)


def build(model) -> C1vContext:
    from . import publish_context

    ctx = C1vContext(model)
    ctx.check_built()
    publish_context(ctx)
    return ctx
