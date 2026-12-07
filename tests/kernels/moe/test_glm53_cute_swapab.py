# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-row calls on the CuTe swap-AB MoE path (VLLM_GLM53_CUTE_SWAPAB).

A zero-row MoE call (an EP rank that received nothing, an empty eager call)
must not raise: it returns an empty result and launches nothing, the
semantics FusedMoEKernel intends for an empty problem. Under `=only` there are
no trtllm-gen weights to fall back to, and the trtllm-gen call itself rejects
zero rows, so the experts return early. Checked under `=1` and `=only`, for
finalized and unfinalized calls, with a CUDA profiler asserting that no
kernel runs.
"""

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from tests.kernels.moe.test_trtllm_nvfp4_moe import _make_trtllm_fp4_moe_kernel
from tests.kernels.moe.utils import make_test_quant_config
from tests.kernels.quantization.nvfp4_utils import convert_swizzled_to_linear
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import glm53_cute_swapab
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
    TrtLlmNvFp4ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    prepare_static_weights_for_trtllm_fp4_moe,
    reorder_w1w3_to_w3w1,
)

E, N, K, TOPK = 32, 1024, 1024, 8


@pytest.fixture
def cute_mode(monkeypatch):
    def set_mode(mode: str) -> None:
        monkeypatch.setenv("VLLM_GLM53_CUTE_SWAPAB", mode)
        for fn in (glm53_cute_swapab.mode, glm53_cute_swapab.epilogue, glm53_cute_swapab._pdl):
            fn.cache_clear()

    yield set_mode
    for fn in (glm53_cute_swapab.mode, glm53_cute_swapab.epilogue, glm53_cute_swapab._pdl):
        fn.cache_clear()


def _build():
    dtype = torch.bfloat16
    w1_q, w2_q, quant_config = make_test_quant_config(
        E, N, K, in_dtype=dtype, quant_dtype="nvfp4", block_shape=None,
        per_act_token_quant=False, make_gate=True, is_scale_swizzled=False,
    )
    w1_scale = torch.stack([convert_swizzled_to_linear(s, w1_q.size(1), K, 16) for s in quant_config.w1_scale])
    w2_scale = torch.stack([convert_swizzled_to_linear(s, w2_q.size(1), N, 16) for s in quant_config.w2_scale])
    w1_q, w1_scale = reorder_w1w3_to_w3w1(w1_q.clone(), w1_scale)
    w1_q, w1_scale, w2_q, w2_scale = prepare_static_weights_for_trtllm_fp4_moe(
        w1_q, w2_q, w1_scale, w2_scale, hidden_size=K, intermediate_size=N, num_experts=E,
        is_gated_activation=True,
    )
    quant_config._w1.scale = w1_scale
    quant_config._w2.scale = w2_scale
    moe_config = FusedMoEConfig(
        num_experts=E, experts_per_token=TOPK, hidden_dim=K, intermediate_size=N,
        num_local_experts=E, num_logical_experts=E, activation=MoEActivation.SILU, device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(), in_dtype=dtype,
        routing_method=RoutingMethodType.TopK, max_num_tokens=64,
    )
    kernel = _make_trtllm_fp4_moe_kernel(moe_config, quant_config)
    experts = kernel.fused_experts
    assert isinstance(experts, TrtLlmNvFp4ExpertsModular)
    # A CuTe-enabled layer. Zero-row calls must not read the CuTe weights, so an
    # empty dict stands in for them (any access would raise KeyError).
    experts._glm53_cute = {}
    return kernel, experts, w1_q, w2_q


def _zero_row_inputs():
    dev = "cuda"
    return dict(
        hidden_states=torch.empty((0, K // 2), dtype=torch.uint8, device=dev),
        a1q_scale=torch.empty((0, K // 16), dtype=torch.float8_e4m3fn, device=dev),
        topk_weights=torch.empty((0, TOPK), dtype=torch.float32, device=dev),
        topk_ids=torch.empty((0, TOPK), dtype=torch.int32, device=dev),
    )


def _cuda_kernels(prof) -> list[str]:
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


@pytest.mark.parametrize("mode", ["1", "only"])
@pytest.mark.parametrize("finalized", [True, False])
@torch.inference_mode()
def test_zero_rows_return_empty_without_launch(mode: str, finalized: bool, cute_mode):
    cute_mode(mode)
    with set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        kernel, experts, w1_q, w2_q = _build()
        x = _zero_row_inputs()
        output = (
            torch.empty((0, experts.hidden_dim_unpadded), dtype=torch.bfloat16, device="cuda")
            if finalized
            else None
        )
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            res = experts._invoke_kernel(
                output, x["hidden_states"], w1_q, w2_q, x["topk_weights"], x["topk_ids"],
                MoEActivation.SILU, E, x["a1q_scale"],
            )
            torch.cuda.synchronize()
        assert _cuda_kernels(prof) == []
        if finalized:
            assert res is None
            assert output.shape == (0, experts.hidden_dim_unpadded)
        else:
            assert isinstance(res, UnfinalizedMoEOutput)
            assert res.gemm2_permuted.shape == (0, experts.moe_config.hidden_dim)
            assert res.gemm2_permuted.dtype == torch.bfloat16
            assert res.expert_weights.shape == (0, TOPK)
            assert res.expanded_idx_to_permuted_idx.shape == (0, TOPK)
            assert res.expanded_idx_to_permuted_idx.dtype == torch.int32


@pytest.mark.parametrize("mode", ["1", "only"])
@torch.inference_mode()
def test_zero_rows_public_apply(mode: str, cute_mode):
    """`apply` with zero rows: no raise, no launch, the [0, H] output untouched.

    (Stock gives no reference here: its trtllm-gen call rejects zero rows, and
    FusedMoEKernel's own empty-problem return builds a [0, H/2] output for
    packed NVFP4 inputs that its finalize then rejects.)
    """
    cute_mode(mode)
    with set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        kernel, experts, w1_q, w2_q = _build()
        x = _zero_row_inputs()
        output = torch.empty((0, experts.hidden_dim_unpadded), dtype=torch.bfloat16, device="cuda")
        empty_ws = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            res = experts.apply(
                output=output, hidden_states=x["hidden_states"], w1=w1_q, w2=w2_q,
                topk_weights=x["topk_weights"], topk_ids=x["topk_ids"],
                activation=MoEActivation.SILU, global_num_experts=E, expert_map=None,
                a1q_scale=x["a1q_scale"], a2_scale=None, workspace13=empty_ws,
                workspace2=empty_ws, expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )
            torch.cuda.synchronize()
        assert _cuda_kernels(prof) == []
        assert res is None
        assert output.shape == (0, experts.hidden_dim_unpadded)


@torch.inference_mode()
def test_only_mode_still_refuses_per_token_scales(cute_mode):
    """The one remaining refusal under `=only`: per-token activation scales."""
    cute_mode("only")
    with set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        kernel, experts, w1_q, w2_q = _build()
        experts.per_token_activation = True  # expects_unquantized_inputs
        hidden = torch.randn((4, K), dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros((4, TOPK), dtype=torch.int32, device="cuda")
        wts = torch.full((4, TOPK), 1.0 / TOPK, dtype=torch.float32, device="cuda")
        out = torch.empty((4, experts.hidden_dim_unpadded), dtype=torch.bfloat16, device="cuda")
        with pytest.raises(RuntimeError, match="per-token"):
            experts._invoke_kernel(out, hidden, w1_q, w2_q, wts, ids, MoEActivation.SILU, E, None)
