# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, ClassVar, cast

import torch
import torch.nn as nn
from transformers import DeepseekV2Config, DeepseekV3Config

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_tp_group
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sparse_attn_indexer import (
    SparseAttnIndexer,
    fuse_indexer_wk_weights_proj,
    init_indexer_wk_weights_proj,
    sparse_attn_indexer,
)
from vllm.model_executor.models.deepseek_v2 import (
    DeepSeekV2FusedQkvAProjLinear,
    DeepseekV32IndexerCache,
    yarn_get_mscale,
)
from vllm.model_executor.models.utils import (
    compute_skip_topk_layers,
    extract_layer_index,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.models.deepseek_v32.common.kernels import fused_norm_rope, fused_q
from vllm.platforms import current_platform
from vllm.v1.attention.ops.pcp import (
    finalize_mla_pcp_decode,
    maybe_gather_mla_latent_cache_inputs,
)
from vllm.v1.attention.ops.shardq import shard_q, unshard_out
from vllm.v1.kv_cache_interface import is_quantized_kv_cache



def _wait_kv_layer_load(layer_name: str) -> None:
    """glm53/d8fix: the KV connector's per-layer load wait for this layer.

    prestore D8 copies a same-step host-tier restore layer by layer and orders
    each layer's reads after its copy through wait_for_layer_load(), which the
    stock attention ops call from @maybe_transfer_kv_layer. This fused GLM-5.3
    path never goes through those ops, so without this call the forward waited
    for the stage's first layer only and read the other restored layers
    unordered (correct only while the copies happened to stay ahead). Called at
    the top of the eager indexer + attention region, before this layer's
    indexer cache and KV are read; a no-op without connector metadata (CUDA
    graph capture, no KV transfer) and for connectors without layered loads.
    """
    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
        return
    connector = get_kv_transfer_group()
    if connector.has_connector_metadata():
        connector.wait_for_layer_load(layer_name)


def _glm53_active() -> bool:
    if not current_platform.is_cuda():
        return False
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

    return glm53_decode_gemm.active()


def _glm53_run(plan, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

    return glm53_decode_gemm.run(plan, x, w)


def _glm53_bmm_uk(q_nope_t: torch.Tensor, w_uk_t: torch.Tensor) -> torch.Tensor | None:
    if not current_platform.is_cuda():
        return None
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

    return glm53_decode_gemm.bmm_uk(q_nope_t, w_uk_t)


def _glm53_uk_qpack(attn, positions, q_nope, q_pe, index_q, index_weights, has_indexer,
                    softmax_scale, head_scale):
    """W_UK + FP8 query pack in one kernel (gemm4 B1), or None (stock W_UK + fused_q)."""
    if not current_platform.is_cuda():
        return None
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

    return glm53_decode_gemm.uk_qpack(attn, positions, q_nope, q_pe, index_q, index_weights,
                                      has_indexer, softmax_scale, head_scale)


def _glm53_pglue_qpack(attn, positions, q_nope, q_pe, index_q, index_weights, has_indexer,
                       softmax_scale, head_scale):
    """pkern3 Q1: (index_q_fp8, index_weights_out, mqa_q) for prefill rows, or None (stock W_UK bmm + fused_q)."""
    import os

    raw = os.environ.get("VLLM_GLM53_PGLUE", "")
    if not raw or raw == "0" or not current_platform.is_cuda():
        return None
    from vllm.models.deepseek_v32.nvidia.ops import glm53_pglue

    if not glm53_pglue.on("qpack", q_nope.shape[0]):
        return None
    return glm53_pglue.qpack(attn, positions, q_nope, q_pe, index_q, index_weights, has_indexer,
                             softmax_scale, head_scale)


def _glm53_qa_push(attn, x: torch.Tensor, num_tokens: int) -> dict | None:
    if not _glm53_active():
        return None
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

    return glm53_decode_gemm.qa_push(attn, x, num_tokens)


def _glm53_bmm_uv(x: torch.Tensor, w_uv: torch.Tensor, out: torch.Tensor) -> bool:
    if not current_platform.is_cuda():
        return False
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

    return glm53_decode_gemm.bmm_uv(x, w_uv, out)


def _kproj2_hyg_begin(attn, prepare_mqa_query: bool, attn_metadata) -> object | None:
    """kproj2 L2 hygiene for this forward (side-stream discard of dead scratch / o_proj weight prefetch), or None.
    Pure-decode TP1 target layers with an FP8 query only (VLLM_GLM53_L2HYG, default off)."""
    if (
        not current_platform.is_cuda()
        or not prepare_mqa_query
        or not attn._fp8_query
        or getattr(attn, "_glm53_is_mtp_layer", True)
        or attn_metadata is None
        or attn._use_sparse_mha(attn_metadata)
    ):
        return None
    from vllm.models.deepseek_v32.nvidia.ops import glm53_l2hyg

    if not glm53_l2hyg.active(attn.num_local_heads):
        return None
    return glm53_l2hyg.Hygiene(torch.device("cuda", torch.cuda.current_device()))


if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder,
    )


class DeepseekV32Indexer(nn.Module):
    indexer_cache_cls = DeepseekV32IndexerCache

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        hidden_size: int,
        q_lora_rank: int,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig | None,
        topk_indices_buffer: torch.Tensor | None,
        prefix: str = "",
    ):
        super().__init__()
        self.topk_tokens = config.index_topk
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.q_lora_rank = q_lora_rank

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.head_dim * self.n_head,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )

        # wk + weights_proj run as one BF16 GEMM (wk_weights_proj)
        init_indexer_wk_weights_proj(self, hidden_size, quant_config, prefix)
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)
        self.softmax_scale = self.head_dim**-0.5

        self.scale_fmt = "ue8m0"
        self.quant_block_size = 128
        self.topk_indices_buffer = topk_indices_buffer

        assert cache_config is not None, "DeepSeek V3.2 indexer requires cache_config"
        self.k_cache = type(self).indexer_cache_cls(
            head_dim=self.head_dim + self.head_dim // self.quant_block_size * 4,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.prefix = prefix

        from vllm.v1.attention.backends.mla.indexer import (
            get_max_prefill_buffer_size,
        )

        self.max_total_seq_len = get_max_prefill_buffer_size(vllm_config)
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
        )

    def process_weights_after_loading(self) -> None:
        fuse_indexer_wk_weights_proj(self)


class DeepseekV32Attention(MLAAttention):
    indexer: "DeepseekV32Indexer | None"
    indexer_cls: "type[DeepseekV32Indexer]" = DeepseekV32Indexer
    supports_pcp_dcp: ClassVar[bool] = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: DeepseekV2Config | DeepseekV3Config,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        attn_backend: "type | None" = None,
        index_group_builder: "SparseMLAIndexGroupBuilder | None" = None,
    ) -> None:
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config

        hidden_size = config.hidden_size
        qk_nope_head_dim = config.qk_nope_head_dim
        qk_rope_head_dim = config.qk_rope_head_dim
        v_head_dim = config.v_head_dim
        q_lora_rank = config.q_lora_rank
        kv_lora_rank = config.kv_lora_rank
        num_heads = config.num_attention_heads

        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        num_local_heads = num_heads // tp_size
        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        scaling = qk_head_dim**-0.5
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)

        # DSA checkpoints may use plain ("default") or yarn-scaled RoPE.
        if config.rope_parameters["rope_type"] != "default":
            config.rope_parameters["rope_type"] = (
                "deepseek_llama_scaling"
                if config.rope_parameters.get("attention_factor") == 1.0
                else "deepseek_yarn"
            )
        if config.rope_parameters["rope_type"] == "deepseek_yarn":
            mscale_all_dim = config.rope_parameters.get("mscale_all_dim", False)
            scaling_factor = config.rope_parameters["factor"]
            mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
            scaling = scaling * mscale * mscale

        layer_id = extract_layer_index(prefix)
        skip_topk = layer_id in compute_skip_topk_layers(config)

        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        is_mtp_layer = num_hidden_layers is not None and layer_id >= num_hidden_layers

        kv_b_proj = ColumnParallelLinear(
            kv_lora_rank,
            num_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        indexer = None
        if not skip_topk or is_mtp_layer:
            indexer = type(self).indexer_cls(
                vllm_config,
                config,
                hidden_size,
                q_lora_rank,
                quant_config,
                cache_config,
                topk_indices_buffer,
                prefix=f"{prefix}.indexer",
            )
            # GLM-5.3 dattn4: target layers may split the decode indexer over TP.
            from vllm.model_executor.layers import glm53_idxsplit, glm53_ksplit

            if glm53_idxsplit.enabled() or glm53_ksplit.enabled():
                glm53_idxsplit.register_indexer(
                    indexer.k_cache.prefix, eligible=not is_mtp_layer
                )
                glm53_idxsplit.register_ab()
                glm53_ksplit.register_ab()

        super().__init__(
            num_heads=num_local_heads,
            scale=scaling,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            kv_b_proj=kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            use_sparse=True,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
            attn_backend=attn_backend,
            # MTP draft steps reuse each token slot's top-k, which ShardQ's
            # compact per-rank layout would break.
            shardq_eligible=not is_mtp_layer,
        )

        self.num_local_heads = num_local_heads
        self.qk_head_dim = qk_head_dim
        self.indexer = indexer
        self._glm53_is_mtp_layer = is_mtp_layer
        self.topk_indices_buffer = topk_indices_buffer

        parallel_config = vllm_config.parallel_config
        self.sequence_parallel_moe = (
            current_platform.is_cuda() and parallel_config.use_sequence_parallel_moe
        )

        self.skip_topk = False
        enable_short_prefill_scoring_skip = (
            not is_mtp_layer
            and not skip_topk
            and not self.use_pcp
            and current_platform.is_cuda_alike()
            and self.supports_dense_mha_prefill
        )
        self._dense_mha_metadata_layer_name = (
            self.layer_name if enable_short_prefill_scoring_skip else ""
        )

        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)
        self._fp8_query = fp8_attention and self.impl.supports_quant_query_input
        self._fp8_kv_needs_view = fp8_attention and not self.kv_cache_dtype.endswith(
            "_ds_mla"
        )

        self._index_rope_interleave = getattr(config, "indexer_rope_interleave", False)

        # Remaining MLA projections (registered on this module).
        self.fused_qkv_a_proj = DeepSeekV2FusedQkvAProjLinear(
            hidden_size,
            [q_lora_rank, kv_lora_rank + qk_rope_head_dim],
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        self.q_a_layernorm = RMSNorm(q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            q_lora_rank,
            num_heads * qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=config.rms_norm_eps)

        self.o_proj = RowParallelLinear(
            num_heads * v_head_dim,
            hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=False,
        )
        # Lightning indexer uses its own RoPE; interleave maps to non-NeoX.
        self.indexer_rope_emb = get_rope(
            qk_rope_head_dim,
            max_position=max_position_embeddings,
            rope_parameters=config.rope_parameters,
            is_neox_style=not getattr(config, "indexer_rope_interleave", False),
        )

    def _should_prepare_mqa_query(
        self,
        attn_metadata: "MLACommonMetadata | None",
        cudagraph_runtime_mode: CUDAGraphMode,
    ) -> bool:
        return (
            attn_metadata is None
            or not self._use_sparse_mha(attn_metadata)
            or cudagraph_runtime_mode == CUDAGraphMode.FULL
            or torch.cuda.is_current_stream_capturing()
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if current_platform.is_cuda():
            # GLM-5.3 on GB300: o_proj at TP1 gets a non-power-of-2 row stride (DRAM).
            from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

            glm53_decode_gemm.pad_linear_weight(self.o_proj)
            # kproj2: register the L2-hygiene lock-step feature before graph capture (no-op unless =ab)
            from vllm.models.deepseek_v32.nvidia.ops import glm53_l2hyg

            glm53_l2hyg.mode()
        # `finalize_model_weights` skips the children of a layer with a quant
        # method (here a KV-cache one, e.g. ModelOpt), so fuse the indexer here
        if self.indexer is not None:
            self.indexer.process_weights_after_loading()
            if current_platform.is_cuda():
                # GLM-5.3 on GB300: one GEMM for q_a/kv_a + indexer wk.
                from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

                glm53_decode_gemm.fuse_a_projections(self)
                glm53_decode_gemm.fuse_b_projections(self)

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # GLM-5.3 MID decode: the q_a GEMM's epilogue writes the all-gathered
        # rows into the Lamport stage and fused_norm_rope polls it; None = stock below.
        lam = None
        if self.sequence_parallel_moe or hidden_states.shape[0] < positions.shape[0]:
            lam = _glm53_qa_push(self, hidden_states, positions.shape[0])
        # Captured: A-projections (+ indexer A-GEMM on indexer layers).
        fused_a = getattr(self, "glm53_a_fused", None)
        fused_out = None
        if lam is not None:
            # [num_tokens, N] view of stage 0: shapes only (the kernel picks the stage).
            n_a = lam["n_a"]
            qkv_lora = lam["view"][:, :n_a]
            kw = lam["view"][:, n_a:] if lam["view"].shape[1] > n_a else None
        elif (
            fused_a is not None
            and self.indexer is not None
            and not self.skip_topk
            and _glm53_active()
        ):
            # One GEMM over the concatenated [q_a/kv_a; indexer wk] rows.
            fused_w, fused_plan, n_a = fused_a
            fused_out = _glm53_run(fused_plan, hidden_states, fused_w)
            if fused_out is None:
                fused_out = torch.nn.functional.linear(hidden_states, fused_w)
            qkv_lora, kw = fused_out[:, :n_a], fused_out[:, n_a:]
        else:
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            if self.indexer is not None and not self.skip_topk:
                kw = self.indexer.wk_weights_proj(hidden_states)[0]
            else:
                kw = None

        # SP-MoE also shards one-token batches, whose row counts are equal.
        if lam is not None:
            pass
        elif self.sequence_parallel_moe or hidden_states.shape[0] < positions.shape[0]:
            # Gather the smaller replicated projections, keeping TP weights intact.
            if fused_out is not None:
                projected = fused_out
            else:
                projected = (
                    qkv_lora if kw is None else torch.cat((qkv_lora, kw), dim=-1)
                )
            projected = sp_all_gather(projected.contiguous())[: positions.shape[0]]
            if kw is None:
                qkv_lora = projected
            else:
                qkv_lora, kw = projected.split(
                    [qkv_lora.shape[-1], kw.shape[-1]], dim=-1
                )

        q_c, kv_c, k_pe = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        if kw is not None:
            assert self.indexer is not None
            index_k = kw[:, : self.indexer.head_dim]
            index_weights = kw[:, self.indexer.head_dim :]
            if lam is not None:
                # fused_norm_rope copies the indexer weights out of the Lamport stage.
                index_weights = torch.empty(
                    index_weights.shape, dtype=index_weights.dtype, device=index_weights.device
                )
                lam["iw_out"] = index_weights
        else:
            index_k = None
            index_weights = None

        num_tokens = qkv_lora.shape[0]
        output = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        forward_context = get_forward_context()
        slot_mapping = forward_context.slot_mapping
        assert isinstance(slot_mapping, dict)
        mla_slot = slot_mapping.get(self.layer_name)
        indexer_slot = (
            slot_mapping.get(self.indexer.k_cache.prefix)
            if self.indexer is not None
            else None
        )
        hisparse_cache = self.hisparse_cache
        layer_attn_metadata, _, _, _ = get_attention_context(self.layer_name)
        self.impl.prepare_for_batch(layer_attn_metadata)

        prepare_mqa_query = self._should_prepare_mqa_query(
            layer_attn_metadata, forward_context.cudagraph_runtime_mode
        )
        if self.indexer is not None and not self.skip_topk:
            has_indexer = True
            indexer_k_norm_w = self.indexer.k_norm.weight
            indexer_k_norm_bias = self.indexer.k_norm.bias
            indexer_k_norm_eps = self.indexer.k_norm.eps
            indexer_k_rope_cos_sin_cache = self.indexer_rope_emb.cos_sin_cache
            indexer_cache_shuffled = self.indexer.k_cache.uses_shuffled_layout
            indexer_k_cache = None if self.use_pcp else self.indexer.k_cache.kv_cache
            index_k_out = torch.empty_like(index_k) if self.use_pcp else None
            indexer_softmax_scale = self.indexer.softmax_scale
            indexer_n_head_scale = self.indexer.n_head**-0.5
        else:
            has_indexer = False
            indexer_k_norm_w = None
            indexer_k_norm_bias = None
            indexer_k_norm_eps = 1e-6
            indexer_k_rope_cos_sin_cache = None
            indexer_k_cache = None
            indexer_cache_shuffled = False
            index_k_out = None
            indexer_softmax_scale = 0.0
            indexer_n_head_scale = 0.0

        if forward_context.attn_metadata is None or self.use_pcp:
            mla_kv_cache = None
            mla_k_scale = None
            indexer_k_cache = None
            mla_slot = None
            indexer_slot = None
        else:
            mla_kv_cache = None if hisparse_cache is not None else self.kv_cache
            mla_k_scale = self._k_scale

        kv_c_out = torch.empty_like(kv_c)
        k_pe_out = torch.empty_like(k_pe)
        q_c = fused_norm_rope(
            positions,
            q_c,
            self.q_a_layernorm.weight,
            self.q_a_layernorm.variance_epsilon,
            kv_c,
            self.kv_a_layernorm.weight,
            self.kv_a_layernorm.variance_epsilon,
            k_pe,
            self.rotary_emb.cos_sin_cache,
            index_k,
            indexer_k_norm_w,
            indexer_k_norm_bias,
            indexer_k_norm_eps,
            indexer_k_rope_cos_sin_cache,
            self.topk_indices_buffer,
            slot_mapping=mla_slot,
            indexer_slot_mapping=indexer_slot,
            indexer_k_cache=indexer_k_cache,
            indexer_cache_shuffled=indexer_cache_shuffled,
            mla_kv_cache=mla_kv_cache,
            mla_kv_cache_dtype=self.kv_cache_dtype,
            mla_k_scale=mla_k_scale,
            skip_scale=self._k_scale_float == 1.0,
            has_indexer=has_indexer,
            index_rope_interleave=self._index_rope_interleave,
            kv_c_out=kv_c_out,
            k_pe_out=k_pe_out,
            index_k_out=index_k_out,
            lamport=lam,
        )

        if hisparse_cache is not None and mla_slot is not None:
            self.update_kv_cache(
                kv_c_out,
                k_pe_out,
                self.kv_cache,
                mla_slot,
                layer_attn_metadata,
                self.kv_cache_dtype,
                self._k_scale,
            )

        fused_b = getattr(self, "glm53_b_fused", None)
        index_q_rows = None
        # kproj2: per-forward scratch that is dead once the MLA has run (discarded from L2 when enabled)
        self._kproj2_hyg = None
        hyg = _kproj2_hyg_begin(self, prepare_mqa_query, layer_attn_metadata)
        if (
            fused_b is not None
            and self.indexer is not None
            and not self.skip_topk
            and _glm53_active()
        ):
            # One GEMM over the concatenated [q_b; indexer wq_b] rows.
            fused_bw, fused_bplan, n_q = fused_b
            out_b = _glm53_run(fused_bplan, q_c, fused_bw)
            if out_b is None:
                out_b = torch.nn.functional.linear(q_c, fused_bw)
            q = out_b[:, :n_q].view(-1, self.num_local_heads, self.qk_head_dim)
            index_q_rows = out_b[:, n_q:]
            q_store = out_b
        else:
            q_store = self.q_b_proj(q_c)[0]
            q = q_store.view(-1, self.num_local_heads, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        if self.indexer is not None and not self.skip_topk:
            index_q = (
                index_q_rows
                if index_q_rows is not None
                else self.indexer.wq_b(q_c)[0]
            )
            index_q = index_q.view(-1, self.indexer.n_head, self.indexer.head_dim)
        else:
            index_q = None

        # GLM-5.3 MID decode: W_UK and the FP8 query pack in one kernel (bit-identical).
        # uk_qpack sets _glm53_fmha_pdl = False when the fmha must launch without PDL.
        self._glm53_fmha_pdl = None
        packed = (
            _glm53_uk_qpack(self, positions, q_nope, q_pe, index_q, index_weights,
                            has_indexer, indexer_softmax_scale, indexer_n_head_scale)
            if prepare_mqa_query and self._fp8_query
            else None
        )
        if packed is None and prepare_mqa_query and self._fp8_query:
            # pkern3 Q1 (VLLM_GLM53_PGLUE qpack, prefill rows): W_UK GEMM with the FP8 pack in its epilogue + the
            # RoPE / indexer pack; bit-identical to bmm + fused_q (None = stock below).
            packed = _glm53_pglue_qpack(self, positions, q_nope, q_pe, index_q, index_weights, has_indexer,
                                        indexer_softmax_scale, indexer_n_head_scale)
        if packed is not None:
            index_q_fp8, index_weights_out, mqa_q = packed
            ql_nope = q_nope  # unused on the FP8-query path
        else:
            if prepare_mqa_query:
                ql_nope_t = _glm53_bmm_uk(q_nope.transpose(0, 1), self.W_UK_T)
                if ql_nope_t is None:
                    ql_nope_t = torch.bmm(q_nope.transpose(0, 1), self.W_UK_T)
                ql_nope = ql_nope_t.transpose(0, 1)
            else:
                ql_nope = q_nope

            index_q_fp8, index_weights_out, mqa_q = fused_q(
                positions,
                q_pe,
                self.rotary_emb.cos_sin_cache,
                index_q,
                self.indexer_rope_emb.cos_sin_cache if has_indexer else None,
                ql_nope,
                self._q_scale,
                index_weights,
                indexer_softmax_scale,
                indexer_n_head_scale,
                has_indexer=has_indexer,
                index_rope_interleave=self._index_rope_interleave,
                quantize_mqa=self._fp8_query and prepare_mqa_query,
            )
            if hyg is not None and ql_nope is not q_nope and mqa_q.dtype != q_pe.dtype:
                # all dead once the MLA has read the FP8 query (decode, FP8 query path)
                self._kproj2_hyg = (hyg, [q_store, ql_nope, mqa_q, index_q_fp8, index_weights_out])

        self._sparse_indexer_and_attn(
            positions,
            q_c,
            q_nope,
            q_pe,
            index_q_fp8,
            index_k_out,
            index_weights_out,
            kv_c_out,
            k_pe_out,
            ql_nope,
            mqa_q,
            output,
        )
        # kproj2: the side-stream hygiene work is joined right after o_proj (o_proj never waits on it)
        hyg_state, self._kproj2_hyg = self._kproj2_hyg, None
        # o_proj stores its rows into the RS stage (the decoder layer set the context).
        rs_ctx = getattr(self, "_kattn_rs_ctx", None)
        self._kattn_rs_pushed = False
        if rs_ctx is not None and _glm53_active():
            from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

            if glm53_decode_gemm.oproj_push(self, output, rs_ctx):
                self._kattn_rs_pushed = True
                if hyg_state is not None:
                    hyg_state[0].join()
                return rs_ctx["dummy"]
        out = self.o_proj(output)[0]
        if hyg_state is not None:
            hyg_state[0].join()
        return out

    @eager_break_during_capture
    def _sparse_indexer_and_attn(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        kv_c: torch.Tensor | None,
        k_pe: torch.Tensor | None,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        # glm53/d8fix: order this layer's reads after its restore copy (see
        # _wait_kv_layer_load); inside the eager region, so it also runs on replay.
        _wait_kv_layer_load(self.layer_name)
        if self.indexer is not None and not self.skip_topk:
            assert index_q_fp8 is not None
            assert index_weights_out is not None
            if self.use_pcp:
                assert index_k is not None
            sparse_attn_indexer(
                q_c,
                self.indexer.k_cache.prefix,
                self.indexer.k_cache.kv_cache,
                index_q_fp8,
                None,
                index_k,
                index_weights_out,
                self.indexer.quant_block_size,
                self.indexer.scale_fmt,
                self.indexer.topk_tokens,
                self.indexer.head_dim,
                self.indexer.max_model_len,
                self.indexer.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=not self.use_pcp,
                use_pcp=self.use_pcp,
                pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                dense_mha_metadata_layer_name=self._dense_mha_metadata_layer_name,
                dcp_rank=(
                    self.dcp_manager.group.rank_in_group
                    if self.dcp_manager is not None
                    else 0
                ),
                dcp_world_size=(
                    self._vllm_config.parallel_config.decode_context_parallel_size
                ),
                cp_kv_cache_interleave_size=(
                    self._vllm_config.parallel_config.cp_kv_cache_interleave_size
                ),
                skip_topk_buffer_clear=True,
                topk_backend=self.indexer.indexer_op.topk_backend,
                logits_dtype=self.indexer.indexer_op.logits_dtype,
            )
        self.impl.record_logical_topk_ready()  # type: ignore[attr-defined]

        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            self.layer_name
        )
        if attn_metadata is None:
            output.zero_()
            return
        attn_metadata = cast("MLACommonMetadata", attn_metadata)
        self.impl.prepare_for_batch(attn_metadata)

        if self.use_pcp:
            assert kv_c is not None and k_pe is not None
            kv_for_cache, kpe_for_cache, cache_slot_mapping = (
                maybe_gather_mla_latent_cache_inputs(
                    kv_c,
                    k_pe.unsqueeze(1),
                    layer_slot_mapping,
                    attn_metadata.num_decode_tokens,
                    True,
                    pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                )
            )
            self.impl.do_kv_cache_update(  # type: ignore[attr-defined]
                kv_for_cache,
                kpe_for_cache,
                kv_cache,
                cache_slot_mapping,
                self.kv_cache_dtype,
                self._k_scale,
                self._k_scale_float == 1.0
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"),
            )

        num_actual = attn_metadata.num_actual_tokens  # type: ignore[attr-defined]
        if num_actual == 0:
            output.zero_()
            return

        if self._use_sparse_mha(attn_metadata):
            assert kv_c is not None and k_pe is not None
            mha_q_pe = (
                self.rotary_emb(positions, q_pe)[0]
                if mqa_q.dtype != q_pe.dtype
                else mqa_q
            )
            mha_q = torch.cat((q_nope, mha_q_pe), dim=-1)
            self.forward_impl(
                mha_q,
                kv_c,
                k_pe.unsqueeze(1),
                kv_cache,
                attn_metadata,
                output,
            )
            return

        if self._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())
        if self._fp8_query:
            # FlashInfer sparse: single packed fp8 query.
            mqa_q_arg: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = mqa_q[
                :num_actual
            ]
        else:
            mqa_q_arg = (ql_nope[:num_actual], mqa_q[:num_actual])

        shardq = attn_metadata.shardq
        mqa_metadata = attn_metadata
        if self.use_pcp and self.impl.dcp_world_size > self.impl.pcp_world_size:
            if isinstance(mqa_q_arg, tuple):
                mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
            mqa_q_arg = get_tp_group().all_gather(mqa_q_arg, dim=1)
        elif not self.use_pcp and self.impl.dcp_world_size > 1:
            assert self.dcp_manager is not None
            if isinstance(mqa_q_arg, tuple):
                mqa_q_arg = torch.cat(mqa_q_arg, dim=-1)
            assert self.dcp_manager.query_gather is not None
            mqa_q_arg = self.dcp_manager.query_gather(mqa_q_arg)
        hyg_state = getattr(self, "_kproj2_hyg", None)
        if hyg_state is not None and (shardq is not None or self.impl.dcp_world_size > 1 or self.use_pcp):
            hyg_state = self._kproj2_hyg = None
        if hyg_state is not None:
            from vllm.models.deepseek_v32.nvidia.ops import glm53_l2hyg

            if glm53_l2hyg.pf_frac() > 0:
                # o_proj weights into L2 while the MLA runs (paced: kmla's gathers are DRAM-latency bound)
                n_pf = hyg_state[0].prefetch_rows(self.o_proj.weight, glm53_l2hyg.pf_frac(),
                                                  glm53_l2hyg.pf_ctas())
                glm53_l2hyg.note("pf", "GLM-5.3 kproj2 L2 hygiene: o_proj weight prefetch %.1f MB per layer "
                                       "during the MLA (%d CTAs)", n_pf / 1e6, glm53_l2hyg.pf_ctas())
        if shardq is not None:
            decode_q, mqa_q_arg = shard_q(mqa_q_arg, shardq)
            decode_out = None
            if decode_q.shape[0]:
                # Decode tokens attend head-sharded.
                decode_out, _ = self.impl.forward_mqa(  # type: ignore[attr-defined]
                    decode_q, kv_cache, attn_metadata, self
                )
            mqa_metadata = shardq.attn_metadata
        attn_out, lse = self.impl.forward_mqa(  # type: ignore[attr-defined]
            mqa_q_arg, kv_cache, mqa_metadata, self
        )
        if hyg_state is not None:
            from vllm.model_executor.layers import glm53_kmla
            from vllm.models.deepseek_v32.nvidia.ops import glm53_l2hyg

            # dead after the MLA: q_b output, ql_nope, the FP8 query (+ indexer query), kmla's split workspace
            n_d = hyg_state[0].discard(hyg_state[1] + [glm53_kmla.last_workspace()], ctas=glm53_l2hyg.disc_ctas())
            glm53_l2hyg.note("disc1", "GLM-5.3 kproj2 L2 hygiene: %.1f MB of dead attention scratch discarded "
                                      "after the MLA (%d rows)", n_d / 1e6, attn_out.shape[0])
        if shardq is not None:
            attn_out = unshard_out(attn_out, shardq, decode_out)

        if self.impl.dcp_world_size > 1:
            assert lse is not None and self.dcp_manager is not None
            seq_lens: torch.Tensor | None
            query_start_loc: torch.Tensor | None
            if self.use_pcp:
                decode_metadata = getattr(attn_metadata, "decode", None)
                if decode_metadata is not None:
                    seq_lens = decode_metadata.seq_lens
                else:
                    all_seq_lens = cast(
                        torch.Tensor,
                        attn_metadata.seq_lens,  # type: ignore[attr-defined]
                    )
                    seq_lens = all_seq_lens[: attn_metadata.num_decodes]
                query_start_loc = attn_metadata.query_start_loc[
                    : attn_metadata.num_decodes + 1
                ]
            else:
                # The backend emits (0, -inf) for empty local shards, so no
                # PCP-only empty-shard metadata is needed.
                seq_lens = None
                query_start_loc = None
            # Under PCP+DCP the prefill rows attended over the gathered KV, so
            # only the decode rows carry an LSE and take part in the merge.
            num_merge_rows = lse.shape[0]
            if num_merge_rows == attn_out.shape[0]:
                attn_out = self.dcp_manager.combine(
                    attn_out,
                    lse,
                    seq_lens=seq_lens,  # type: ignore[arg-type]
                    query_start_loc=query_start_loc,  # type: ignore[arg-type]
                )
            elif num_merge_rows > 0:
                attn_out[:num_merge_rows] = self.dcp_manager.combine(
                    attn_out[:num_merge_rows],
                    lse,
                    seq_lens=seq_lens,  # type: ignore[arg-type]
                    query_start_loc=query_start_loc,  # type: ignore[arg-type]
                )
            if self.use_pcp:
                attn_out = finalize_mla_pcp_decode(attn_out, self.num_heads)

        # NOTE(woosuk): While the below does not need to be in the eager region,
        # we put it here to avoid copying the attention output. Move this back to the
        # captured region once forward_mqa supports `out` argument.
        x = attn_out.view(
            num_actual, self.num_local_heads, self.kv_lora_rank
        ).transpose(0, 1)
        out = (
            output[:num_actual]
            .view(num_actual, self.num_local_heads, self.v_head_dim)
            .transpose(0, 1)
        )
        if not _glm53_bmm_uv(x, self.W_UV, out):
            torch.bmm(x, self.W_UV, out=out)
        if hyg_state is not None:
            from vllm.models.deepseek_v32.nvidia.ops import glm53_l2hyg

            # the MLA output is dead once W_UV has read it; keep it referenced until the join after o_proj
            hyg_state[0].discard([attn_out], ctas=glm53_l2hyg.disc_ctas())
            hyg_state[1].append(attn_out)
        if self.use_pcp and num_actual < output.shape[0]:
            output[num_actual:].zero_()
