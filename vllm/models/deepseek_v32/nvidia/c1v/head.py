# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S4: the target LM head's logits through peer memory into vLLM's stock sampler.

The stock head runs its GEMM into this rank's ``[rows, V / TP]`` shard, gathers the shards with an NCCL ring
all-gather and moves the rank dimension into the vocabulary. Here the same GEMM (``torch.mm``, BF16 out, as the stock
head) writes the shard into a peer-mapped buffer, one Triton push stores it into every rank's full ``[rows, V]``
buffer over NVLink and one flag barrier makes every shard visible: vLLM's in-tree ``PeerPushedLogits``
(``vllm/models/minimax_m3/nvidia/specialized_decode/peer_logits.py``). The logits are bitwise the stock head's (the
same GEMM, a byte copy instead of the all-gather), so vLLM's stock rejection sampler (and plain sampler) keeps every
semantic: temperature, top-k / top-p, logprobs, penalties, probabilistic drafting. Rows up to ``MAX_ROWS`` (one
request's verify rows); larger batches take the stock head.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAX_ROWS = 4  # one request at MTP K = 3


class HeadStage:
    def __init__(self, ctx, lm) -> None:
        from vllm.models.minimax_m3.nvidia.specialized_decode.peer_logits import (
            peer_logits,
            peer_logits_unsupported,
        )

        reason = peer_logits_unsupported(lm.lm_head, lm.logits_processor)
        if reason:
            raise RuntimeError(f"the target head cannot use peer logits: {reason}")
        self.peer = peer_logits(lm.lm_head, lm.logits_processor, MAX_ROWS, "glm53_c1v_target_logits")
        self.peer.warm_up()  # collective: every rank, same order, outside graph capture

        logger.info("GLM-5.3 c1v head (S4): target logits through peer memory (rows <= %d) on rank %d", MAX_ROWS,
                    ctx.rank)

        import os

        self.lm = lm
        self.check = os.environ.get("VLLM_GLM53_C1V_HEAD_CHECK", "0") == "1"
        self.check_buf = None
        self.check_calls = 0

    def logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if torch.cuda.is_current_stream_capturing():
            return None
        out = self.peer(hidden_states)
        if self.check and out is not None:
            self._check(hidden_states, out)
        return out

    def _check(self, hidden_states: torch.Tensor, out: torch.Tensor) -> None:
        """Dev (VLLM_GLM53_C1V_HEAD_CHECK=1): the stock head (GEMM + NCCL all-gather) on the same rows; count
        differing logits bit patterns on device, log every 512 calls (a collective: every rank checks every call)."""
        lp = self.lm.logits_processor
        stock = lp._get_logits(hidden_states, self.lm.lm_head, None)
        if self.check_buf is None:
            self.check_buf = torch.zeros(2, dtype=torch.int64, device=out.device)
        a = out[: stock.shape[0], : stock.shape[1]]
        self.check_buf[0] += a.numel()
        bits = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        self.check_buf[1] += (a.contiguous().view(bits) != stock.contiguous().view(bits)).sum()
        self.check_calls += 1
        if self.check_calls % 512 == 0:
            v = self.check_buf.tolist()
            logger.info("[c1v-head-check] %d calls, %d logits compared, %d differ", self.check_calls, v[0], v[1])
