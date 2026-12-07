# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 gvrfix: FlashInfer gvr2's SPLIT-form decode top-k with a cooperative
retry ladder (vendored from FlashInfer 0.7.4, JIT CuTe DSL; no compiled vLLM
extension). Entry: `host.run_varlen_ladder`; vLLM backend name `gvr2_ladder`
(`VLLM_GLM53_DATTN_TOPK=gvr2_ladder`, `VLLM_GLM53_IDXSPLIT_TOPK=gvrfix`)."""
