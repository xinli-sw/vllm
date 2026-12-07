# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import os
import typing
from collections.abc import Callable, Iterable

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_embed_norm import (
    fused_embed_eh_norm,
    has_full_vocab_on_rank,
    make_input_embedding,
)
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2MixtureOfExperts,
    DeepseekV2MoE,
    get_spec_layer_idx_from_weight_name,
)
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.deepseek_v32.common.kernels import fused_eh_norm
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)

from . import glm53_decode_gemm
from .glm52_low_latency_gemm import (
    build_glm52_plan,
    enable_glm52_low_latency_gemm,
    run_glm52_plan,
)
from .model import DeepseekV32DecoderLayer


logger = init_logger(__name__)

_EH_SPLIT_ENV = "VLLM_MTAIL_EH_SPLIT"


@functools.cache
def _eh_split_mode() -> str:
    """mtail D2: ``auto`` (default: on; it only acts under sequence-parallel
    MoE at TP > 1), ``0``, ``1`` or ``ab``. With sequence-parallel MoE (MID
    TP4), the MTP eh_proj (a replicated 12288 -> 6144 nn.Linear, 151 MB read by
    every TP rank per draft pass) runs column-split over TP: each rank computes
    its quarter of the output columns for all rows (38 MB), the parts are
    gathered with the TP group's custom (Lamport) all-gather and this rank's
    sequence-parallel rows are assembled. Reduction order of the GEMM may
    differ (Q2; GSM8K x2 gate-mtail-1); rows and columns are the stock ones."""
    raw = os.environ.get(_EH_SPLIT_ENV, "auto").strip().lower() or "auto"
    if raw == "auto":
        raw = "1"
    if raw not in ("0", "1", "ab"):
        return "0"
    if raw == "ab":
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is None:
            return "1"
        lab.register("eh_split")
    if raw != "0":
        logger.info(
            "mtail D2: MTP eh_proj column-split over TP under sequence-parallel "
            "MoE: %s",
            raw,
        )
    return raw


def _eh_split_active() -> bool:
    mode = _eh_split_mode()
    if mode == "1":
        return True
    if mode != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def _eh_proj_split(weight: torch.Tensor, x_full: torch.Tensor) -> torch.Tensor | None:
    """This TP rank's sequence-parallel rows of `x_full @ weight.T`, computed
    column-split over TP (see `_eh_split_mode`). None to fall back."""
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )

    tp = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    out_features = weight.shape[0]
    comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
    if tp <= 1 or out_features % tp or comm is None or comm.disabled:
        return None
    part_cols = out_features // tp
    num_rows = x_full.shape[0]
    pad = (-num_rows) % tp
    part = torch.nn.functional.linear(
        x_full, weight[rank * part_cols : (rank + 1) * part_cols]
    )
    if pad:
        part = torch.nn.functional.pad(part, (0, 0, 0, pad))
    gathered = comm.custom_all_gather(part.contiguous())  # [tp * rows_p, part_cols]
    if gathered is None:
        return None
    rows_p = num_rows + pad
    chunk = rows_p // tp
    mine = gathered.view(tp, rows_p, part_cols)[:, rank * chunk : (rank + 1) * chunk]
    return mine.permute(1, 0, 2).reshape(chunk, out_features)


class DeepseekV32MultiTokenPredictorLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        quant_config = vllm_config.quant_config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        # The draft hf_config reports deepseek_mtp; the target keeps glm_moe_dsa.
        self._eh_plan = (
            build_glm52_plan(self.eh_proj.weight, vllm_config.model_config.dtype)
            if vllm_config.model_config.hf_config.model_type == "glm_moe_dsa"
            else None
        )
        self._eh_decode_plan = (
            glm53_decode_gemm.build_plan(self.eh_proj.weight)
            if vllm_config.model_config.hf_config.model_type == "glm_moe_dsa"
            else None
        )

        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            topk_indices_buffer,
            get_sparse_mla_index_group_max_rows(vllm_config),
        )
        self.shared_head = SharedHead(
            config=config, prefix=prefix, quant_config=quant_config
        )
        self.mtp_block = DeepseekV32DecoderLayer(
            vllm_config,
            prefix,
            config=config,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )
        # kdraft G5: let the draft MoE hand its shared + routed add to the final
        # norm (mtail M4's add3 kernel) at TP 1 without sequence parallelism.
        self._kdraft_fold = False
        from vllm.v1.worker.gpu.spec_decode import kdraft_glue

        if (
            kdraft_glue.glue3_mode() != "0"
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and not self.mtp_block.use_sequence_parallel
        ):
            from vllm.model_executor.layers.fused_moe.runner import shared_add as _sa
            from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE as _Moe

            mlp = getattr(self.mtp_block, "mlp", None)
            if (
                isinstance(mlp, _Moe)
                and mlp.experts is not None
                and _sa.register(1)
            ):
                mlp.experts.fold_shared_add = True
                self._kdraft_fold = True

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        embed_table: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> torch.Tensor:
        # Fused zero pos-0 + enorm(embeds) + hnorm(prev) + cat -> [N, 2H]. With a
        # replicated table the caller passes ``embed_table`` so the embedding
        # lookup is folded in too (fused_embed_eh_norm); otherwise the embeds are
        # precomputed and go through the model-local fused_eh_norm.
        if embed_table is not None:
            eh_input = fused_embed_eh_norm(
                positions,
                input_ids,
                embed_table,
                previous_hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
            )
        else:
            assert inputs_embeds is not None
            eh_input = fused_eh_norm(
                positions,
                inputs_embeds,
                previous_hidden_states,
                self.enorm.weight,
                self.hnorm.weight,
                self.enorm.variance_epsilon,
            )
        is_sequence_parallel = self.mtp_block.use_sequence_parallel
        hidden_states = None
        if is_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, eh_input
                )
            if _eh_split_active():
                hidden_states = _eh_proj_split(self.eh_proj.weight, eh_input)
            if hidden_states is None:
                eh_input = sp_shard(eh_input)
        if hidden_states is None:
            hidden_states = run_glm52_plan(
                self._eh_plan, eh_input, self.eh_proj.weight
            )
        if hidden_states is None:
            hidden_states = glm53_decode_gemm.run(
                self._eh_decode_plan, eh_input, self.eh_proj.weight
            )
        if hidden_states is None:
            hidden_states = self.eh_proj(eh_input)
        # kdraft D6a (VLLM_KDRAFT_DRAFT_M1): M1's finalize hook on the BF16 draft MoE.
        from vllm.v1.worker.gpu.spec_decode import kdraft_glue

        kdraft_glue.install_draft_m1([self.mtp_block])
        hidden_states, residual = self.mtp_block(
            positions=positions, hidden_states=hidden_states, residual=None
        )
        # Recycle the POST-final-norm hidden into the next draft step. The
        # residual-add is fused into the final RMSNorm so it is computed
        # exactly once, and the result is returned for both tuple positions:
        # the draft-logits hidden (compute_logits applies the LM head only) and
        # the recycled previous_hidden_states. Recycling the pre-final-norm
        # hidden mismatches the draft model's hnorm and lowers MTP acceptance;
        # post-norm recycle matches deepseek_mtp.py (PR #45895). The speculator
        # recognizes the tuple form with an isinstance check.
        if is_sequence_parallel:
            hidden_states, _ = self.shared_head.norm(hidden_states, residual)
            hidden_states = sp_all_gather(hidden_states)[: positions.shape[0]]
        else:
            from vllm.model_executor.layers.fused_moe.runner import shared_add as _sa

            folded = None
            if isinstance(hidden_states, _sa.SharedAddPending):
                # kdraft G5 (the runner only returns a pending add when opted in).
                if kdraft_glue.glue3_active():
                    from .model import _add3_rms_norm

                    folded = _add3_rms_norm(
                        hidden_states, residual, self.shared_head.norm
                    )
                if folded is None:
                    hidden_states = hidden_states.materialize()
            if folded is not None:
                hidden_states = folded[0]
            else:
                # The MoE output is left un-reduced; fuse its all-reduce into the
                # final norm, as the main model does at layer boundaries.
                hidden_states, _ = fused_allreduce_rms_norm(
                    hidden_states, residual, self.shared_head.norm
                )
        return hidden_states, hidden_states


class DeepseekV32MultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): DeepseekV32MultiTokenPredictorLayer(
                    vllm_config, f"{prefix}.layers.{idx}"
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = make_input_embedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
        )
        # A full on-rank table lets the eh_norm fusion fold in the embedding gather.
        self.replicated_embed = has_full_vocab_on_rank(self.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def set_skip_topk(self, skip: bool):
        # index_share_for_mtp_iteration: step 0 computes top-k, steps 1+ reuse.
        for layer in self.layers.values():
            self_attn = getattr(layer.mtp_block, "self_attn", None)
            if self_attn is not None and hasattr(self_attn, "skip_topk"):
                self_attn.skip_topk = skip

    def compact_topk_indices(self, slot_ids: torch.Tensor):
        """Gather the top-k index rows at `slot_ids` to the front of the buffer."""
        num_slots = slot_ids.numel()
        for layer in self.layers.values():
            self_attn = getattr(layer.mtp_block, "self_attn", None)
            if self_attn is not None and hasattr(self_attn, "topk_indices_buffer"):
                topk_indices_buffer = self_attn.topk_indices_buffer
                topk_indices_buffer[:num_slots] = topk_indices_buffer[slot_ids]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # With a replicated table, defer the embedding gather to fused_eh_norm
        # (folded into the enorm/hnorm/cat launch); otherwise gather it here.
        embed_table = None
        if inputs_embeds is None:
            if self.replicated_embed:
                embed_table = self.embed_tokens.weight
            else:
                inputs_embeds = self.embed_tokens(input_ids)
        current_step_idx = spec_step_idx % self.num_mtp_layers
        return self.layers[str(self.mtp_start_layer_idx + current_step_idx)](
            input_ids,
            positions,
            previous_hidden_states,
            inputs_embeds,
            embed_table,
            current_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[str(self.mtp_start_layer_idx + current_step_idx)]
        # hidden_states is already post-final-norm (produced in the layer
        # forward and recycled as-is); apply the LM head only, without a
        # second RMSNorm.
        return self.logits_processor(mtp_layer.shared_head.head, hidden_states)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """Greedy draft token ids via per-rank argmax over the vocab shard.

        Saves the full-vocab all-gather `compute_logits` does; same tokens.
        Name is fixed by the protocol the proposer probes for
        (`use_local_argmax_reduction`).
        """
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[str(self.mtp_start_layer_idx + current_step_idx)]
        return self.logits_processor.get_top_tokens(
            mtp_layer.shared_head.head, hidden_states
        )


class DeepseekV32MTP(nn.Module, DeepseekV2MixtureOfExperts, SupportsPP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = DeepseekV32MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if self.config.model_type == "glm_moe_dsa":
            enable_glm52_low_latency_gemm(self, vllm_config.model_config.dtype)
        self.set_moe_parameters()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], self.config.hidden_size
        )
        # GLM-5.3 c1v S3 (VLLM_GLM53_C1V=1 with the "draft" stage): the speculator sets these (its persistent
        # last_token_indices buffer; the Python index of the draft step being recorded) and the stage runs the
        # forward + greedy head inside the draft FULL captures.
        self.c1v_last_token_indices: torch.Tensor | None = None
        self.c1v_draft_step: int | None = None
        # S3 dglue (pseudo-stage dglue): the speculator's draft_tokens and device max_model_len, which the stage's
        # own bookkeeping writes / reads inside its draft graphs.
        self.c1v_draft_tokens: torch.Tensor | None = None
        self.c1v_max_model_len: torch.Tensor | None = None
        from . import c1v

        if c1v.enabled():
            c1v.register_draft_model(self)

    def c1v_decode_graph_ok(self, prefill_desc) -> bool:
        """GLM-5.3 c1v S3: whether this propose's FULL draft-step graph may replay (see c1v.decode_graph_ok)."""
        from . import c1v

        return c1v.decode_graph_ok(prefill_desc) if c1v.enabled() else True

    def c1v_lockstep_propose(self, k: int, configured: int) -> bool:
        """GLM-5.3 c1v S3: whether a propose with ``k`` of ``configured`` draft steps runs its draft prefill eagerly
        (see c1v.lockstep_propose)."""
        from . import c1v

        return c1v.lockstep_propose(k, configured) if c1v.enabled() else False

    def c1v_take_draft(self) -> torch.Tensor | None:
        """GLM-5.3 c1v S3: the draft token of the forward just recorded (``sample_draft``), else None."""
        from . import c1v

        return c1v.take_draft() if c1v.enabled() else None

    def c1v_owns(self, num_tokens: int, cudagraph_runtime_mode) -> bool:
        """GLM-5.3 c1v S3 dglue: the draft stage owns this FULL draft capture's bookkeeping (see c1v.owns)."""
        from . import c1v

        return c1v.owns(self, num_tokens, cudagraph_runtime_mode) if c1v.enabled() else False

    def c1v_owns_runtime(self, prefill_desc) -> bool:
        """GLM-5.3 c1v S3 dglue: this propose's draft prefill was the stage's owning graph (see c1v.owns_runtime)."""
        from . import c1v

        return c1v.owns_runtime(prefill_desc) if c1v.enabled() else False

    def c1v_glue_flush(self, speculator, num_reqs: int) -> None:
        """GLM-5.3 c1v S3 dglue: the stock prefill epilogue, eagerly (see c1v.glue_flush)."""
        from . import c1v

        c1v.glue_flush(speculator, num_reqs)

    def c1v_step_done(self, col: int) -> None:
        """GLM-5.3 c1v S3 (check mode): the speculator wrote draft_tokens[:, col] (see c1v.step_done)."""
        from . import c1v

        if c1v.enabled():
            c1v.step_done(col)

    def set_moe_parameters(self):
        self.num_moe_layers = self.config.num_nextn_predict_layers
        self.num_expert_groups = self.config.n_group
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers.values():
            mlp = layer.mtp_block.mlp
            if isinstance(mlp, DeepseekV2MoE):
                example_moe = mlp
                self.moe_mlp_layers.append(mlp)
                self.moe_layers.append(mlp.experts)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        from . import c1v

        if c1v.enabled() and input_ids is not None:
            out = c1v.draft_forward(self, input_ids, positions, hidden_states)
            if out is not None:
                return out
        return self.model(
            input_ids, positions, hidden_states, inputs_embeds, spec_step_idx
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.model.compute_logits(hidden_states, spec_step_idx)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """See `DeepseekV32MultiTokenPredictor.get_top_tokens`."""
        return self.model.get_top_tokens(hidden_states, spec_step_idx)

    def _rewrite_spec_layer_name(self, spec_layer: int, name: str) -> str:
        spec_layer_weight_names = [
            "embed_tokens",
            "enorm",
            "hnorm",
            "eh_proj",
            "shared_head",
        ]
        shared_weight_names = ["embed_tokens"]
        spec_layer_weight = False
        shared_weight = False
        for weight_name in spec_layer_weight_names:
            if weight_name in name:
                spec_layer_weight = True
                if weight_name in shared_weight_names:
                    shared_weight = True
                break
        if not spec_layer_weight:
            name = name.replace(
                f"model.layers.{spec_layer}.", f"model.layers.{spec_layer}.mtp_block."
            )
        elif shared_weight:
            name = name.replace(f"model.layers.{spec_layer}.", "model.")
        return name

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return (
            get_spec_layer_idx_from_weight_name(self.config, name) is None
            and "embed_tokens" not in name
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("fused_qkv_a_proj", "q_a_proj", 0),
            ("fused_qkv_a_proj", "kv_a_proj_with_mqa", 1),
        ]
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name or self.is_unused_checkpoint_weight(name):
                continue
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is None:
                # A tied top-level embed_tokens has no spec layer to rewrite
                # from; the draft needs its own copy under PP.
                param = params_dict.get(name) if "embed_tokens" in name else None
                if param is not None:
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue
            name = self._rewrite_spec_layer_name(spec_layer, name)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if (
                    param_name == "fused_qkv_a_proj"
                ) and name_mapped not in params_dict:
                    continue
                else:
                    name = name_mapped
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                num_chunks = 1

                for _ in range(num_chunks):
                    chunk_name = name
                    weight_to_load = loaded_weight

                    is_expert_weight = False
                    for mapping in expert_params_mapping:
                        param_name, weight_name, expert_id, shard_id = mapping  # type: ignore[assignment]
                        if weight_name not in chunk_name:
                            continue
                        is_expert_weight = True
                        name_mapped = chunk_name.replace(weight_name, param_name)
                        param = params_dict[name_mapped]
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        success = weight_loader(
                            param,
                            weight_to_load,
                            name_mapped,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            name = name_mapped
                            break
                    else:
                        if is_expert_weight:
                            continue
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        name = maybe_remap_kv_scale_name(name, params_dict)  # type: ignore[assignment]
                        if name is None:
                            continue
                        if (
                            spec_layer != self.model.mtp_start_layer_idx
                            and ".layers" not in name
                        ):
                            continue
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params
