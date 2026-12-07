# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# GLM-5.3 NVFP4 on GB300: vLLM's public CUDA 13.5 image of the upstream commit this branch is
# based on, with this branch's vllm/ tree copied over the installed vllm package.
#
# The branch changes only Python and CUDA sources that are compiled at run time, so the
# image's compiled extensions (and its _version.py) stay as they are.
#
# Build from the root of this repository, on an arm64 host or with buildx:
#   docker build --platform linux/arm64 -f examples/glm-53-gb300-agentx/Dockerfile \
#     -t glm53-gb300-example:$(git rev-parse --short=10 HEAD) .
ARG BASE_IMAGE=vllm/vllm-openai:cu135-nightly-c2cc003c5b644095cabcd5212d2967546ce344f8
FROM ${BASE_IMAGE}

COPY vllm /tmp/branch-vllm
RUN set -eux; \
    dest="$(python3 -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"; \
    cp -a /tmp/branch-vllm/. "${dest}/"; \
    rm -rf /tmp/branch-vllm; \
    test -f "${dest}/models/deepseek_v32/nvidia/glm53_decode_gemm.py"
