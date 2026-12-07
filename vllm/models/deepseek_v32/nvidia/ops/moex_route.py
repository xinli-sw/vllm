# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""moex (b1): the trtllm-gen routing of the target NVFP4 MoE layers as a prepared metadata slot.

The routed MoE (`trtllm_fp4_block_scale_routed_moe`) normally runs its routing kernel
(routingIndicesCluster: per-expert histogram, tile offsets, permutation, CTA map) after the dispatch has
landed the receive rows; it sits on the critical path between the dispatch and FC1 (MID L8: dispatch end
-> FC1 start 4.2-4.6 us per layer, ~0.33 ms/step). With `routing_metadata=` the op skips that kernel and
runs its expert body from a slot the caller populated.

`VLLM_MOEX_ROUTE=<arm0>[:<arm1>]` (default off), each arm one of:
  ``stock``  the op routes itself (today's path).
  ``fi``     FlashInfer's populate kernel builds the slot from the receive rows, then the op's body runs
             from it (exact; prices the metadata path itself).
  ``lean``   moex's one-CTA routing kernel (``csrc/moex_route.cu``) builds the slot (exact: same counts,
             tiles and CTA maps; the row order within an expert may differ, which no output depends on).
Two values register a lock-step A/B feature (per-arm target graphs).

The slot's tile must be the one the autotuner chose for the call (otherwise the body runs that tile's
default config), so the tile is learned per batch size from the tactic of an ordinary (stock-routed) eager
call: every eager call routes itself and refreshes it; captured calls use the learned slot.
"""

from __future__ import annotations

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENV = "VLLM_MOEX_ROUTE"
_FEATURE = "moex_route"
_ARMS = ("stock", "fi", "lean")
_OP = "flashinfer::trtllm_fp4_block_scale_moe"
_LAST_TACTIC: list = [None]
_MAX_ROWS = 2048  # receive rows of the calls that keep a slot (FlashInfer's multi-tile metadata limit)
_MAX_SIZES = 64


@functools.cache
def mode() -> tuple[str, str] | None:
    raw = os.environ.get(_ENV, "").strip().lower()
    if raw in ("", "0", "off"):
        return None
    parts = raw.split(":")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in _ARMS for p in parts):
        raise ValueError(f"{_ENV}={raw!r}: expected <arm>[:<arm>] with arms in {_ARMS}")
    arms = (parts[0], parts[1])
    if arms[0] != arms[1]:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is None:
            raise ValueError(f"{_ENV}={raw}: an A/B needs the lock-step A/B controller")
        lab.register(_FEATURE, target_graphs=True)
    _watch_tactics()
    logger.info("moex (b1) routing metadata: arms %s", arms)
    if "lean" in arms:
        _lean_module()  # build now, never inside a CUDA-graph capture
    return arms


@functools.cache
def _lean_module():
    """JIT-build csrc/moex_route.cu with FlashInfer's toolchain (module name carries the source hash)."""
    import hashlib
    from pathlib import Path

    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    src = Path(__file__).parent / "csrc" / "moex_route.cu"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"moex_route_{digest}",
        [src],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


def _current() -> str:
    arms = mode()
    assert arms is not None
    if arms[0] == arms[1]:
        return arms[0]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return arms[1] if lab is None or lab.current_arm() == 1 else arms[0]


@functools.cache
def _watch_tactics() -> None:
    """Record the tactic FlashInfer's autotuner picks for each routed FP4 MoE call."""
    from flashinfer import autotuner

    orig = autotuner.AutoTuner.choose_one

    def choose_one(self, custom_op, *args, **kwargs):
        res = orig(self, custom_op, *args, **kwargs)
        if custom_op == _OP:
            _LAST_TACTIC[0] = res[1]
        return res

    autotuner.AutoTuner.choose_one = choose_one


class _Learned:
    __slots__ = ("tile", "meta", "slot")

    def __init__(self, tile: int, meta, slot) -> None:
        self.tile = tile
        self.meta = meta
        self.slot = slot


class RouteHook:
    """Per-process routing-metadata state, shared by the target layers (they run one after another on
    the same stream, and each consumes its slot before the next layer populates it)."""

    def __init__(self, experts) -> None:
        cfg = experts.moe_config
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.experts_per_token)
        self.num_local = int(cfg.num_local_experts)
        self.local_offset = int(cfg.moe_parallel_config.ep_rank) * self.num_local
        self.learned: dict[int, _Learned | None] = {}
        self._logged: set = set()

    def _populate(self, meta, topk_ids, topk_weights) -> None:
        from flashinfer.fused_moe import populate_trtllm_moe_routing_metadata_

        populate_trtllm_moe_routing_metadata_(meta, topk_ids, topk_weights)

    def slot(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
        """The prepared slot for this call, or None (the op routes itself, then `learn`)."""
        if not torch.cuda.is_current_stream_capturing():
            return None  # eager: route inside the op and refresh the learned tile
        arm = _current()
        if arm == "stock":
            return None
        m = int(topk_ids.shape[0])
        got = self.learned.get(m)
        if (m, arm) not in self._logged:
            self._logged.add((m, arm))
            logger.info("moex (b1): captured %d rows, arm %s: %s", m, arm,
                        "stock routing (no learned tile)" if got is None else f"slot tile {got.tile}")
        if got is None:
            return None
        if arm == "fi" or (arm == "lean" and not self._lean(got, topk_ids, topk_weights)):
            self._populate(got.meta, topk_ids, topk_weights)
        return got.slot

    def _lean(self, got: "_Learned", topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> bool:
        s = got.slot
        if (
            not topk_ids.is_contiguous()
            or not topk_weights.is_contiguous()
            or topk_ids.dtype != torch.int32
            or topk_weights.dtype != s.expert_weights.dtype
            or topk_ids.numel() > 8192
            or self.num_local > 32  # the kernel's shared counters (DEP4 has 64 local experts)
        ):
            return False
        _lean_module().moex_lean_route(
            topk_ids,
            topk_weights,
            s.total_num_padded_tokens,
            s.expanded_idx_to_permuted_idx,
            s.permuted_idx_to_token_idx,
            s.expert_weights,
            s.num_tokens_per_expert,
            s.cta_idx_xy_to_batch_idx,
            s.cta_idx_xy_to_mn_limit,
            s.num_non_exiting_ctas,
            self.top_k,
            self.local_offset,
            self.num_local,
            got.tile,
            True,
        )
        return True

    def learn(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> None:
        """After an ordinary (self-routed) eager call: keep a slot with the tile it ran."""
        if torch.cuda.is_current_stream_capturing():
            return
        tactic = _LAST_TACTIC[0]
        m = int(topk_ids.shape[0])
        if m not in self.learned and (m > _MAX_ROWS or len(self.learned) >= _MAX_SIZES):
            return  # bounded: decode-sized calls only (eager prefill sizes vary)
        if tactic is None or isinstance(tactic, int) or m == 0:
            if m not in self.learned:
                logger.info("moex (b1): %d rows: tactic %s, stock routing", m, tactic)
            self.learned[m] = None
            return
        tile = int(tactic[0])
        got = self.learned.get(m)
        if got is None or got.tile != tile:
            from flashinfer.fused_moe import trtllm_moe_allocate_routing_metadata_multi_tile
            from flashinfer.tllm_enums import RoutingInputMode

            try:
                meta = trtllm_moe_allocate_routing_metadata_multi_tile(
                    topk_ids,
                    num_experts=self.num_experts,
                    top_k=self.top_k,
                    local_expert_offset=self.local_offset,
                    num_local_experts=self.num_local,
                    tile_ns=(tile,),
                    routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                    topk_weights=topk_weights,
                )
            except RuntimeError as e:  # a size the fused metadata path does not take: stock routing
                logger.warning_once("moex (b1): no routing slot for %d rows (%s)", m, str(e)[:120])
                self.learned[m] = None
                return
            got = _Learned(tile, meta, meta.slots[0])
            self.learned[m] = got


_HOOK: list = [None]


def install(layers) -> None:
    """Point the target MoE layers' trtllm NVFP4 experts at the shared routing hook (once)."""
    from . import moe_finalize

    for layer in layers:
        experts = moe_finalize._experts_of(layer)
        if experts is None or getattr(experts, "routing_metadata_hook", None) is not None:
            continue
        if _HOOK[0] is None:
            _HOOK[0] = RouteHook(experts)
        experts.routing_metadata_hook = _HOOK[0]
