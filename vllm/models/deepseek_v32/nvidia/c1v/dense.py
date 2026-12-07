# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S1 dense part: layers 0-2's FP8 W8A8 SwiGLU FFN on the fused four-token kernel (``dense_ffn_q4_w8a8``).

Same contract as the MoE stage: ``x`` = the reduced residual stream after attention, BF16 ``[4, 6144]``; one launch
does the post-attention RMSNorm, the W8A8 gate/up and down projections, the TP exchange through each rank's mailbox
slice and the residual add, and returns ``final``. The weight pages come from the checkpoint through the
readers (``glm53_c1.checkpoint.dense_ffn``: the checkpoint's per-tensor FP8 weights and scales; vLLM's loaded FP8
linears may be requantized to one merged scale, so they are not reused). Stage name ``dense``.
"""

import json
from pathlib import Path

import torch

from vllm.logger import init_logger

from . import ROWS

logger = init_logger(__name__)

ENTRY = "glm53_c1.dense_ffn_q4_local"


def _record(topology: str) -> dict:
    ops = Path(__file__).resolve().parent.parent / "ops" / "glm53_c1"
    facts = json.loads((ops / f"kernels_{topology}.json").read_text())
    for key, rec in facts["kernels"].items():
        if rec.get("served") and rec["family"] == "dense_ffn":
            return {"key": key, **rec}
    raise RuntimeError(f"no served dense FFN record for {topology}")


def load(ctx) -> None:
    from ..ops.glm53_c1 import load_kernel
    from .moe import _constants

    rec = _record(ctx.topology)
    ctx.dense_constants = _constants(rec)
    ctx.dense_kernel = load_kernel(ctx.topology, rec["key"], device=ctx.device.index)
    logger.info("GLM-5.3 c1v: dense stage kernel %s (%s)", rec["name"], rec["key"][:12])


def mailbox_slices(constants: dict[str, int], layers: list[int]) -> list[tuple[str, int]]:
    return [(f"dense.{i}", constants["kMailboxBytes"]) for i in layers]


class DenseStage:
    def __init__(self, ctx, layer_idx: int, reader) -> None:
        from ..glm53_c1.checkpoint import dense_ffn

        c = ctx.dense_constants
        dev = ctx.device
        packed, _ = dense_ffn(reader, layer_idx, ctx.rank)
        self.inputs = [
            packed["gamma"].to(dev).contiguous(),
            packed["dense_up"].to(dev).contiguous(),
            packed["dense_down"].to(dev).contiguous(),
            packed["act_inv_scales"].to(dev).float().contiguous(),
        ]
        self.full_epoch = torch.zeros(1, dtype=torch.int32, device=dev)
        self.flags = torch.zeros(c["kFlagWords"], dtype=torch.int32, device=dev)
        q, h = c["kQ"], c["kHidden"]
        self.results = [
            torch.zeros(q, c["kIntermediate"], dtype=torch.bfloat16, device=dev),  # activation
            torch.zeros(q, h, dtype=torch.bfloat16, device=dev),                   # local_o
            torch.zeros(q, h, dtype=torch.bfloat16, device=dev),                   # final
        ]
        self.final = self.results[-1]
        self.mailbox = f"dense.{layer_idx}"
        self.ctx = ctx

    def run(self, x: torch.Tensor) -> torch.Tensor:
        from ..ops.glm53_c1.prepare import Call, TensorSpec
        from .launch import launch_on_stream, pdl_enabled

        ctx = self.ctx
        c = ctx.dense_constants
        assert x.shape == (ROWS, c["kHidden"]) and x.dtype == torch.bfloat16
        x = x.contiguous()
        nbytes = c["kMailboxBytes"]
        peers = [TensorSpec((nbytes // 4,), addr, 4) for addr in ctx.mailboxes.peers(self.mailbox)]
        call = Call(tensors=[x, *self.inputs, self.full_epoch, self.flags, *peers, *self.results],
                    scalars=[ctx.rank])
        launch = ctx.dense_kernel.prepare(ENTRY, call)
        launch_on_stream(ctx.dense_kernel, launch, torch.cuda.current_stream().cuda_stream, pdl=pdl_enabled())
        ctx.count("dense")
        return self.final
