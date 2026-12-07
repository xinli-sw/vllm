# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 GB300 decode GEMM table (glm53_decode_gemm): every planned (N, K, M)
matches F.linear up to summation order, and the absorbed-MLA BMM kernels are
bitwise equal to torch.bmm."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability((10, 3)),
    reason="GLM-5.3 decode GEMM table is measured on SM103 (GB300)",
)


@pytest.fixture(autouse=True)
def _enable(monkeypatch):
    monkeypatch.setenv("VLLM_GLM53_DECODE_GEMM", "1")


@pytest.mark.parametrize(
    "n,k",
    [(2624, 6144), (2784, 6144), (160, 6144), (4096, 2048), (16384, 2048),
     (20480, 2048), (6144, 16384), (6144, 12288), (6144, 4096)],
)
def test_table_matches_linear(n: int, k: int):
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm as g

    torch.manual_seed(0)
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    plan = g.build_plan(w)
    if plan is None:
        pytest.skip("no table rows for this shape")
    for m in sorted(plan):
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        out = g.run(plan, x, w)
        assert out is not None
        ref = F.linear(x, w)
        r64 = x.double() @ w.double().T
        scale = r64.abs().max()
        err = (out.double() - r64).abs().max() / scale
        err_ref = (ref.double() - r64).abs().max() / scale
        # same accuracy as cuBLAS against FP64: only the summation order differs
        assert err <= 1.5 * err_ref + 1e-6, (m, err.item(), err_ref.item())


@pytest.mark.parametrize("heads", [64, 16])
@pytest.mark.parametrize("m", [1, 7, 8, 16, 31, 32, 48, 64])
def test_bmm_bitwise(heads: int, m: int):
    from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm as g

    torch.manual_seed(0)
    nope, v, lora = 192, 256, 512
    kvb = (torch.randn(heads * (nope + v), lora, device="cuda") * 0.05).to(
        torch.bfloat16
    )
    w_uk, w_uv = kvb.T.view(lora, heads, nope + v).split([nope, v], dim=-1)
    w_uk_t, w_uv = w_uk.permute(1, 2, 0), w_uv.transpose(0, 1)
    q = torch.randn(m, heads, nope + 64, device="cuda").to(torch.bfloat16)
    q_nope_t = q[..., :nope].transpose(0, 1)
    out = g.bmm_uk(q_nope_t, w_uk_t)
    assert out is not None
    assert torch.equal(out, torch.bmm(q_nope_t, w_uk_t))
    x = torch.randn(m, heads * lora, device="cuda").to(torch.bfloat16)
    x = x.view(m, heads, lora).transpose(0, 1)
    o = torch.empty(m, heads * v, device="cuda", dtype=torch.bfloat16)
    o_ref = torch.empty_like(o)
    assert g.bmm_uv(x, w_uv, o.view(m, heads, v).transpose(0, 1))
    torch.bmm(x, w_uv, out=o_ref.view(m, heads, v).transpose(0, 1))
    assert torch.equal(o, o_ref)
