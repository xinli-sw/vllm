# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed import get_ep_group
from vllm.distributed.device_communicators.all2all import (
    FlashInferNVLinkOneSidedManager,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.utils.flashinfer import nvfp4_block_scale_interleave

if TYPE_CHECKING:
    from flashinfer.fused_moe import QuantFormat


LAMPORT_ENV = "VLLM_ONE_SIDED_LAMPORT"


def lamport_mode() -> str:
    """``auto`` (default: FlashInfer picks the Lamport transport for the steps it
    can carry), ``0`` (fence transport always) or ``ab`` (lock-step A/B: arm 0
    fence, arm 1 auto)."""
    value = os.environ.get(LAMPORT_ENV, "auto").strip().lower()
    if value in ("", "auto", "1", "on", "true"):
        return "auto"
    if value in ("0", "off", "false", "no"):
        return "off"
    if value == "ab":
        return "ab"
    raise ValueError(f"{LAMPORT_ENV}={value!r}: expected auto, 0 or ab")


def _lamport_off_this_step() -> bool:
    mode = lamport_mode()
    if mode == "off":
        return True
    if mode == "ab":
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        ab = get_lockstep_ab()
        return ab is None or ab.current_arm() == 0
    return False


logger = init_logger(__name__)

DRAFT_INSTANCE_ENV = "VLLM_ONE_SIDED_DRAFT_INSTANCE"
_DRAFT_FEATURE = "draft_a2a"


def draft_instance_mode() -> str:
    """mtail D4: ``auto`` (default: ``1`` at TP > 1, measured at MID DP8xTP4;
    ``0`` at TP 1 until measured alone at HT), ``0`` (every layer shares one
    instance), ``1`` (a layer whose dispatch format differs from the shared
    instance's - for GLM-5.3 the BF16 MTP draft MoE - gets its own
    decode-sized instance in its own format, so its steps take FlashInfer's
    Lamport transport), ``ab`` (lock-step A/B: arm 0 shared instance, arm 1
    own instance), ``verify``."""
    value = os.environ.get(DRAFT_INSTANCE_ENV, "auto").strip().lower()
    if value == "auto":
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size

            value = "1" if get_tensor_model_parallel_world_size() > 1 else "0"
        except Exception:  # noqa: BLE001 - no TP group yet
            value = "0"
    if value in ("", "0", "off", "false", "no"):
        return "0"
    if value in ("1", "on", "true", "yes"):
        return "1"
    if value in ("ab", "verify"):
        return value
    raise ValueError(f"{DRAFT_INSTANCE_ENV}={value!r}: expected 0, 1, ab or verify")


def _draft_instance_this_step() -> bool:
    mode = draft_instance_mode()
    if mode in ("1", "verify"):
        return True
    if mode != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def get_local_sizes() -> list[int] | None:
    dp_metadata = get_forward_context().dp_metadata
    if dp_metadata is None:  # PCP with DP=1
        return None
    return dp_metadata.get_chunk_sizes_across_dp_rank()


class FlashInferNVLinkOneSidedPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """FlashInfer implementation using the MoE EP communication wrapper."""

    all2all_manager: FlashInferNVLinkOneSidedManager

    # (input, quantized input, scales, ready event) computed on the shared-expert
    # stream by the MoE runner (runner/aux_quant.py); consumed by the next prepare.
    prequant = None
    # moex (a1 full, target layers only): a callable(prepare_finalize, output, fused_expert_output)
    # that replaces this step's combine and returns True, and a callable run before each dispatch.
    moex_combine = None
    moex_before_dispatch = None
    # frecv (target layers only): a callable(prepare_finalize, communication, x, x_sf, topk_ids,
    # topk_weights, tokens_per_rank) that runs this step's dispatch and returns the received rows, or None.
    moex_dispatch = None

    def __init__(
        self,
        max_num_tokens: int,
        top_k: int,
        num_experts: int,
        hidden_size: int,
        dispatch_format: "QuantFormat | None" = None,
        extra_payload_bytes_per_token: int = 0,
        num_dispatchers: int = 1,
    ):
        super().__init__()
        self.max_num_tokens = max_num_tokens
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.num_dispatchers_ = num_dispatchers

        device_communicator = get_ep_group().device_communicator
        assert device_communicator is not None
        get_manager = getattr(device_communicator, "get_all2all_manager", None)
        all2all_manager = (
            get_manager("flashinfer_nvlink_one_sided")
            if get_manager is not None
            else device_communicator.all2all_manager
        )
        assert isinstance(all2all_manager, FlashInferNVLinkOneSidedManager)
        self.all2all_manager = all2all_manager
        self.all2all_manager.initialize(
            max_num_tokens=self.max_num_tokens,
            top_k=self.top_k,
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            dispatch_format=dispatch_format,
            extra_payload_bytes_per_token=extra_payload_bytes_per_token,
        )
        # mtail D4: own decode-sized instance for a layer whose payload format the
        # shared instance does not carry (the BF16 MTP draft MoE next to NVFP4
        # target layers); steps beyond its capacity keep the shared instance.
        self._own_comm = None
        self._own_max_tokens = 0
        self._step_comm = None
        shared_format = self.all2all_manager.get_communication().params.dispatch_format
        if draft_instance_mode() != "0" and dispatch_format != shared_format:
            self._own_max_tokens = int(
                os.environ.get("VLLM_ONE_SIDED_DRAFT_MAX_TOKENS", "64")
            )
            self._own_comm = self.all2all_manager.make_extra_instance(
                max_num_tokens=self._own_max_tokens,
                top_k=self.top_k,
                num_experts=self.num_experts,
                hidden_size=self.hidden_size,
                dispatch_format=dispatch_format,
            )
            logger.info_once(
                "mtail D4: own one-sided A2A instance for the %s draft MoE "
                "(shared instance %s; <= %d tokens per step; %s=%s)",
                str(dispatch_format),
                str(shared_format),
                self._own_max_tokens,
                DRAFT_INSTANCE_ENV,
                draft_instance_mode(),
            )
            if draft_instance_mode() == "ab":
                from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

                ab = get_lockstep_ab()
                if ab is not None:
                    ab.register(_DRAFT_FEATURE)
        # frecv: its MNNVL landing rows, allocated at the first layer (collective, every EP rank alike).
        if os.environ.get("VLLM_FRECV", "auto").strip().lower() not in ("0", "off"):
            from vllm.models.deepseek_v32.nvidia.ops import frecv

            frecv.ensure_buffers(self, hidden_size, top_k)

    def _communication(self):
        """The instance of the step in flight (chosen in prepare)."""
        if self._step_comm is not None:
            return self._step_comm
        return self.all2all_manager.get_communication()

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def max_num_tokens_per_rank(self) -> int | None:
        return None

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return True

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def allocate_fused_expert_output(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> torch.Tensor | None:
        # Combine reads one reduced row per received token straight from the
        # workspace, which is sized for 16-bit rows.
        if not isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            return None
        if dtype not in (torch.bfloat16, torch.float16):
            return None
        communication = self._communication()
        buffer = communication.get_combine_input_buffer(dtype)
        if tuple(buffer.shape) != tuple(shape) or buffer.device != device:
            return None
        return buffer

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1.mul_(topk_weights.to(a1.dtype))

        global_num_tokens_cpu = get_local_sizes()
        self.runtime_max_tokens_per_rank = (
            max(global_num_tokens_cpu)
            if global_num_tokens_cpu is not None
            else a1.shape[0]
        )

        pq = self.prequant
        self.prequant = None
        if self.moex_before_dispatch is not None:
            self.moex_before_dispatch(self)
        if defer_input_quant:
            dispatch_x, dispatch_x_sf = a1, None
        elif pq is not None and pq[0] is a1 and not apply_router_weight_on_input:
            # Quantized on the shared-expert stream from this same input.
            _, dispatch_x, dispatch_x_sf, ready = pq
            stream = torch.cuda.current_stream()
            stream.wait_event(ready)
            dispatch_x.record_stream(stream)
            if dispatch_x_sf is not None:
                dispatch_x_sf.record_stream(stream)
        else:
            dispatch_x, dispatch_x_sf = moe_kernel_quantize_input(
                a1,
                quant_config.a1_gscale,
                quant_config.quant_dtype,
                quant_config.per_act_token_quant,
                quant_config.block_shape,
                is_scale_swizzled=False,  # delay swizzle to after comm
                mx_alignment=quant_config.mx_alignment,
            )

        self._step_comm = None
        if (
            self._own_comm is not None
            and self.runtime_max_tokens_per_rank <= self._own_max_tokens
            and _draft_instance_this_step()
        ):
            self._step_comm = self._own_comm
        communication = self._communication()
        received = None
        if self.moex_dispatch is not None and not _lamport_off_this_step():
            received = self.moex_dispatch(
                self,
                communication,
                dispatch_x,
                dispatch_x_sf,
                topk_ids,
                topk_weights,
                self.runtime_max_tokens_per_rank,
            )
        if received is not None:
            pass
        elif _lamport_off_this_step():
            # Fence transport for this step (A/B arm 0 or VLLM_ONE_SIDED_LAMPORT=0):
            # FlashInfer takes the Lamport transport only for steps of at most
            # lamport_max_tokens tokens per rank. Same value on every rank.
            saved = communication.lamport_max_tokens
            communication.lamport_max_tokens = 0
            try:
                received = communication.dispatch(
                    dispatch_x,
                    topk_ids,
                    topk_weights,
                    hidden_states_scale=dispatch_x_sf,
                    runtime_max_tokens_per_rank=self.runtime_max_tokens_per_rank,
                )
            finally:
                communication.lamport_max_tokens = saved
        else:
            received = communication.dispatch(
                dispatch_x,
                topk_ids,
                topk_weights,
                hidden_states_scale=dispatch_x_sf,
                runtime_max_tokens_per_rank=self.runtime_max_tokens_per_rank,
            )
        if (
            self._step_comm is not None
            and draft_instance_mode() == "verify"
            and recv_x_sf_is_none(received)
        ):
            self._verify_dispatch(
                dispatch_x, topk_ids, topk_weights, dispatch_x_sf, received
            )
        recv_x_sf = received.hidden_states_scale
        if recv_x_sf is not None:
            x_sf_width = recv_x_sf.shape[-1]
            # Apply scale interleaving only for CUTLASS (not TRT-LLM)
            if quant_config.quant_dtype == "nvfp4" and quant_config.is_scale_swizzled:
                recv_x_sf = recv_x_sf.view(-1, x_sf_width)
                recv_x_sf = recv_x_sf.view(torch.uint8)
                recv_x_sf = nvfp4_block_scale_interleave(recv_x_sf)
            recv_x_sf = recv_x_sf.view(-1, x_sf_width)
        return (
            received.hidden_states,
            recv_x_sf,
            None,
            received.topk_ids,
            received.topk_weights,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        if self.moex_combine is not None and self.moex_combine(
            self, output, fused_expert_output
        ):
            return
        communication = self._communication()
        rnd = getattr(communication, "_round", None)
        if rnd and rnd.get("frecv"):
            raise RuntimeError("frecv: a frecv round must be combined by moex a1f")
        if self._step_comm is not None and draft_instance_mode() == "verify":
            # Feed the shared combine the expert outputs in the SHARED dispatch's
            # receive layout (rows matched by content in _verify_dispatch).
            perm = getattr(self, "_verify_perm", None)
            src = fused_expert_output
            n = 0 if perm is None else perm.shape[0]
            if 0 < n <= src.shape[0]:
                head = src[:n][perm]
                src = torch.cat([head, src[n:]]) if src.shape[0] > n else head
            shared_out = torch.empty_like(output)
            self.all2all_manager.get_communication().combine(
                src.contiguous().clone(), output=shared_out
            )
        else:
            shared_out = None
        communication.combine(
            fused_expert_output,
            output=output,
        )
        if shared_out is not None:
            _verify_count("draft_combine own vs shared", output, shared_out)



def recv_x_sf_is_none(received) -> bool:
    return received.hidden_states_scale is None


def _verify_count(
    name: str, a: torch.Tensor, b: torch.Tensor, rows_mask: torch.Tensor | None = None
) -> None:
    """mtail D4 verify: device counters [rows checked, rows differing in any bit]
    (CUDA-graph safe: no host sync, fixed shapes)."""
    from vllm.model_executor.layers import dvp_fast

    t = dvp_fast.verifier.extra.get(name)
    if t is None:
        t = torch.zeros(2, dtype=torch.int64, device=a.device)
        dvp_fast.verifier.extra[name] = t
    rows = a.shape[0] if a.dim() > 0 else 1
    a2 = a.reshape(rows, -1)
    b2 = b.reshape(rows, -1)
    if a2.dtype in (torch.bfloat16, torch.float16):
        a2, b2 = a2.view(torch.int16), b2.view(torch.int16)
    elif a2.dtype == torch.float32:
        a2, b2 = a2.view(torch.int32), b2.view(torch.int32)
    bad = (a2 != b2).any(dim=-1)
    if rows_mask is None:
        t[0] += rows
        t[1] += bad.sum()
    else:
        t[0] += rows_mask.sum()
        t[1] += (bad & rows_mask).sum()


def _verify_dispatch_impl(self, dispatch_x, topk_ids, topk_weights, dispatch_x_sf, received):
    """Dispatch the same step through the shared instance (fence path for this
    format) and compare what arrives with the own instance's receive."""
    shared = self.all2all_manager.get_communication()
    ref = shared.dispatch(
        dispatch_x,
        topk_ids,
        topk_weights,
        hidden_states_scale=dispatch_x_sf,
        runtime_max_tokens_per_rank=self.runtime_max_tokens_per_rank,
    )
    ids = received.topk_ids
    rid = ref.topk_ids
    # Only real receive rows are compared (padding rows of either buffer are
    # not read by the experts beyond their -1 ids).
    real = (ids >= 0).any(dim=-1) | (rid >= 0).any(dim=-1)
    # The two transports may place the same received row at different slots
    # (the fence path assigns slots in arrival order), so rows are matched by
    # content: a 64-bit hash of the row's bits, padding rows sorted last.
    rows = received.hidden_states.shape[0]
    x_own = received.hidden_states.reshape(rows, -1)
    x_sh = ref.hidden_states.reshape(rows, -1)
    if x_own.dtype in (torch.bfloat16, torch.float16):
        b_own, b_sh = x_own.view(torch.int16), x_sh.view(torch.int16)
    else:
        b_own, b_sh = x_own.view(torch.uint8), x_sh.view(torch.uint8)
    hw = _hash_weights(b_own.shape[1], b_own.device)
    big = torch.iinfo(torch.int64).max
    h_own = (b_own.to(torch.int64) * hw).sum(dim=-1)
    h_sh = (b_sh.to(torch.int64) * hw).sum(dim=-1)
    h_own = torch.where((ids >= 0).any(dim=-1), h_own, big)
    h_sh = torch.where((rid >= 0).any(dim=-1), h_sh, big)
    hs_own, i_own = torch.sort(h_own)
    hs_sh, i_sh = torch.sort(h_sh)
    real_sorted = hs_sh != big
    _verify_count(
        "draft_dispatch row set (sorted hashes) own vs shared",
        hs_own,
        hs_sh,
        real_sorted | (hs_own != big),
    )
    # perm[j] = own row holding shared row j's content
    perm = torch.empty_like(i_sh)
    perm[i_sh] = i_own
    self._verify_perm = perm
    real_sh = (rid >= 0).any(dim=-1)
    _verify_count("draft_dispatch ids own(matched) vs shared", ids[perm], rid, real_sh)
    _verify_count(
        "draft_dispatch weights own(matched) vs shared",
        received.topk_weights[perm],
        ref.topk_weights,
        real_sh,
    )
    _verify_count(
        "draft_dispatch slot positions differ (informational)", ids, rid, real
    )
    # The shared instance's combine must follow its own dispatch in finalize.


FlashInferNVLinkOneSidedPrepareAndFinalize._verify_dispatch = _verify_dispatch_impl

def _hash_weights(n: int, device) -> torch.Tensor:
    # Recomputed per call on device (graph-safe, no state shared across graphs):
    # odd 64-bit multipliers from a Weyl sequence (int64 arithmetic wraps).
    i = torch.arange(n, device=device, dtype=torch.int64)
    return (i * -7046029254386353131 + 7240739780546808700) | 1
