# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S1: the MoE stage on the four-token NVFP4 fused MoE kernel (``fused_moe_q4_nvfp4``).

One launch per MoE layer: RMSNorm(x) with the post-attention gamma, the router (BF16 weights, FP32 logits, sigmoid
+ correction bias, top-8 with vLLM's routed scaling), the routed NVFP4 experts read in place from vLLM's
``flashinfer_cutlass`` tensors (``glm53_c1.experts``: the 1.25 KB per-layer header with the scale table and TMA
descriptors), the BF16 shared expert (``glm53_c1.ffn_pages.shared_pages``), the TP exchange through each rank's
mailbox slice and the residual add: ``final = BF16(allreduce(routed + shared) + x)`` (``fused_moe_reference``).
The kernel's state (``full_epoch``, ``flags``) is per layer and persists across steps; every TP rank runs the same
launches in the same order (one FULL graph replay per step), which is what its exchange protocol needs.
"""

import json
from pathlib import Path

import torch

from vllm.logger import init_logger

from . import ROWS

logger = init_logger(__name__)

ENTRY = "glm53_c1.fused_moe_q4_nvfp4_local"


def _record(topology: str) -> dict:
    ops = Path(__file__).resolve().parent.parent / "ops" / "glm53_c1"
    facts = json.loads((ops / f"kernels_{topology}.json").read_text())
    for key, rec in facts["kernels"].items():
        if rec.get("served") and rec["family"] == "fused_moe" and "q4_nvfp4" in rec["name"]:
            return {"key": key, **rec}
    raise RuntimeError(f"no served q4 NVFP4 fused MoE record for {topology}")


def _constants(rec: dict) -> dict[str, int]:
    out = {}
    for item in rec.get("host_constants", []):
        if isinstance(item, (list, tuple)) and len(item) == 3:
            try:
                out[item[1]] = int(item[2])
            except (TypeError, ValueError):
                pass
    return out


class MoEStage:
    """One MoE layer's kernel stage (weights in place, its own scratch and protocol state)."""

    def __init__(self, ctx, layer_idx: int, layer) -> None:
        from ..glm53_c1.checkpoint import Bf16ExpertShard
        from ..glm53_c1.experts import materialize_experts
        from ..glm53_c1.experts_nvfp4 import EXTRAS
        from ..glm53_c1.ffn_pages import shared_pages

        c = ctx.moe_constants
        dev = ctx.device
        mlp = layer.mlp
        experts = routed_experts_module(mlp)
        extras = {n: getattr(experts, n) for n in EXTRAS}
        views = materialize_experts(
            layer_idx, experts.w13_weight, experts.w13_weight_scale, experts.w2_weight,
            experts.w2_weight_scale, extras,
        ).kernel_inputs()
        gate_up = mlp.shared_experts.gate_up_proj.weight
        rows = gate_up.shape[0] // 2
        shared_up, shared_down = shared_pages(
            Bf16ExpertShard(gate=gate_up[:rows], up=gate_up[rows:], down=mlp.shared_experts.down_proj.weight)
        )
        self.layer_idx = layer_idx
        self.inputs = [
            layer.post_attention_layernorm.weight.data.to(torch.bfloat16).contiguous(),
            mlp.gate.weight.data.to(torch.bfloat16).contiguous(),
            mlp.gate.e_score_correction_bias.data.float().contiguous(),
            views["routed_up"], views["routed_down"],
            shared_up.to(dev), shared_down.to(dev),
            views["expert_scales"],
        ]
        q, e, k = c["kQ"], c["kExperts"], c["kTopK"]
        self.full_epoch = torch.zeros(1, dtype=torch.int32, device=dev)
        self.flags = torch.zeros(c["kFlagWords"], dtype=torch.int32, device=dev)
        self.results = [
            torch.zeros(q, e, dtype=torch.float32, device=dev),                       # router_logits
            torch.zeros(c["kPlanes"], q, c["kPlaneBytes"], dtype=torch.uint8, device=dev),  # activation
            torch.zeros(q, c["kShard"], dtype=torch.bfloat16, device=dev),            # shared_activation
            torch.zeros(q, k, dtype=torch.int32, device=dev),                         # route_ids
            torch.zeros(q, k, dtype=torch.float32, device=dev),                       # route_weights
            torch.zeros(q, c["kHidden"], dtype=torch.bfloat16, device=dev),           # local_o
            torch.zeros(q, c["kHidden"], dtype=torch.bfloat16, device=dev),           # final
        ]
        self.final = self.results[-1]
        self.mailbox = f"moe.{layer_idx}"
        self.ctx = ctx

    def run(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: BF16 ``[ROWS, hidden]``, the reduced residual stream after attention. Returns ``final``."""

        from ..ops.glm53_c1.prepare import Call, TensorSpec

        ctx = self.ctx
        assert x.shape == (ROWS, ctx.moe_constants["kHidden"]) and x.dtype == torch.bfloat16
        x = x.contiguous()
        nbytes = ctx.moe_constants["kMailboxBytes"]
        # The preparer sizes a mailbox as 4 bytes x element count (peer_bases.h TensorBytes).
        peers = [TensorSpec((nbytes // 4,), addr, 4) for addr in ctx.mailboxes.peers(self.mailbox)]
        call = Call(
            tensors=[x, *self.inputs, self.full_epoch, self.flags, *peers, *self.results],
            scalars=[ctx.rank],
        )
        launch = ctx.moe_kernel.prepare(ENTRY, call)
        ctx.keepalive.append(launch)
        from .launch import launch_on_stream, pdl_enabled

        launch_on_stream(ctx.moe_kernel, launch, torch.cuda.current_stream().cuda_stream, pdl=pdl_enabled())
        ctx.count("moe")
        if self.layer_idx == ctx.last_target_layer and torch.cuda.is_current_stream_capturing():
            ctx.end_target_capture()
        return self.final


def routed_experts_module(mlp):
    """The module that holds vLLM's routed expert tensors (``w13_weight`` ...): the MoE runner's
    ``routed_experts`` in this vLLM, the FusedMoE layer itself in others."""

    experts = mlp.experts
    for cand in (experts, getattr(experts, "routed_experts", None)):
        if cand is not None and hasattr(cand, "w13_weight"):
            return cand
    for mod in experts.modules():
        if hasattr(mod, "w13_weight"):
            return mod
    raise RuntimeError(f"{type(experts).__name__}: no module with w13_weight")


def mailbox_slices(constants: dict[str, int], layers: list[int]) -> list[tuple[str, int]]:
    return [(f"moe.{i}", constants["kMailboxBytes"]) for i in layers]


def load(ctx) -> None:
    """Compile / load the kernel and read its constants (rank-local)."""

    from ..ops.glm53_c1 import load_kernel

    rec = _record(ctx.topology)
    ctx.moe_constants = _constants(rec)
    ctx.moe_kernel = load_kernel(ctx.topology, rec["key"], device=ctx.device.index)
    logger.info("GLM-5.3 c1v: MoE stage kernel %s (%s), constants %s", rec["name"], rec["key"][:12],
                {k: ctx.moe_constants.get(k) for k in ("kQ", "kShard", "kFlagWords", "kMailboxBytes", "kGridCtas")})
