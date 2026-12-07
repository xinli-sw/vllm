# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 c1 decode: model state (weight cache, expert views, cycle state, handoff, sampler words, acceptance).

The vLLM-native home of the GLM-5.3 c1 decode model state. The kernels
live in ``vllm/models/deepseek_v32/nvidia/ops/glm53_c1`` and the runtime (worker, connector, cycle executor) in
``vllm/v1/worker/glm53_c1``. Select the tensor-parallel topology first (:func:`topology.select`); every other module
reads it at import, so this package imports none of them eagerly.
"""
