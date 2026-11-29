#!/bin/bash
# One stage of build_from_source.sh, run as root in the image being built, with this
# checkout mounted read-only at /mnt and build scratch at /srv (existing, empty
# directories: Pyxis cannot save an image with a bind-mount point it had to create).
# The steps and pins are
# those of docker/Dockerfile (target vllm-openai) with the arguments of vLLM's release job
# "Build release image - aarch64 - Rubin CUDA 13.4": INSTALL_RUBIN_PRERELEASE=true,
# INSTALL_KV_CONNECTORS=true, BUILD_NIXL=true, Triton from source, NCCL 2.32.3. As in
# the Dockerfile, the compiled parts are built in the release job's build image (the
# PyTorch manylinux builder: glibc 2.28, GCC 13) and installed into an Ubuntu 24.04 image.
#
#   builder  in the build image: the Dockerfile's base stage (Python 3.12 in /opt/venv,
#            PyTorch, requirements/cuda.txt and the build requirements)
#   wheels   in the builder: vLLM (with its Rust parts and DeepGEMM), DeepEP, Triton and
#            NIXL with its UCX, as the csrc-build and extensions-build stages build them;
#            the wheels go to /srv
#   system   in the CUDA image: Python 3.12, uv and the system packages
#   python   PyTorch (requirements/rubin-prerelease.txt) and requirements/cuda.txt
#   install  the wheels, then the KV connectors, as the vllm-base and vllm-openai-base
#            stages install them
set -euxo pipefail
STAGE=$1
export DEBIAN_FRONTEND=noninteractive
export UV_HTTP_TIMEOUT=500 UV_INDEX_STRATEGY=unsafe-best-match UV_LINK_MODE=copy
export UV_CACHE_DIR=/srv/uv-cache PIP_CACHE_DIR=/srv/pip-cache
export UV_OVERRIDE=/etc/uv-overrides.txt
# Resolve to the release image's versions (see the file). uv reads this for every
# install; the calls that pass their own -c pass it again, as -c replaces it.
export UV_CONSTRAINT=/mnt/examples/vr_k3/image/release-constraints.txt
TORCH_NIGHTLY=https://download.pytorch.org/whl/nightly/cu134
JOBS=${MAX_JOBS:-$(($(nproc) / 4))}
RUBIN=(--prerelease=allow --index-strategy unsafe-first-match)

# A writable copy of the checkout: the build edits requirements/ and writes build dirs.
checkout() {
  rm -rf /srv/src && cp -a /mnt /srv/src && cd /srv/src
}

# PyTorch (Rubin prerelease nightly) and requirements/cuda.txt, as the Dockerfile's base
# stage installs them: the prerelease pins, cuda.txt without its torch pins, the
# prerelease pins again.
torch_and_cuda_requirements() {
  uv pip install "$@" "${RUBIN[@]}" -r requirements/rubin-prerelease.txt
  sed -Ei '/^[[:space:]]*(torch|torchvision|torchaudio)[[:space:]]*==/Id' requirements/cuda.txt
  uv pip install "$@" -r requirements/cuda.txt
  uv pip install "$@" "${RUBIN[@]}" -r requirements/rubin-prerelease.txt
}

# The Python the builder stages use, as the Dockerfile's ENV sets it.
venv() {
  export VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
}

builder() {
  [ -x /opt/python/cp312-cp312/bin/python3.12 ] ||
    { echo "expected the PyTorch manylinux build image" >&2; exit 1; }
  dnf install -y --setopt=install_weak_deps=False \
    ccache git curl sudo elfutils-devel rdma-core-devel \
    make perl-core zlib-devel autoconf automake libtool
  dnf clean all
  rm -rf /var/cache/dnf
  /opt/python/cp312-cp312/bin/python3.12 -m pip install -c "$UV_CONSTRAINT" uv
  ln -sf /opt/python/cp312-cp312/bin/uv /usr/local/bin/uv
  echo "nvidia-nccl-cu13==2.32.3" > /etc/uv-overrides.txt
  uv venv --seed /opt/venv --python /opt/python/cp312-cp312/bin/python3.12
  rm -f /usr/bin/python3 /usr/bin/python3-config /usr/bin/pip
  ln -sf /opt/venv/bin/python3 /usr/bin/python3
  ln -sf /opt/venv/bin/python3-config /usr/bin/python3-config
  ln -sf /opt/venv/bin/pip /usr/bin/pip
  venv
  checkout
  # glibc 2.28 cannot use tilelang's aarch64 wheel; it builds from source, and Cython 3.3
  # rejects its limited-API setting.
  printf 'cython<3.3\n' > /srv/build-constraints.txt
  UV_BUILD_CONSTRAINT=/srv/build-constraints.txt torch_and_cuda_requirements
  python3 tools/use_existing_torch.py --prefix
  uv pip install -r requirements/build/cuda.txt -r requirements/build/rust.txt
}

# Run a network-heavy build step up to 3 times: GitHub sometimes refuses anonymous clones
# from a busy shared address ("could not read Username for 'https://github.com'").
retry() {
  local n
  for n in 1 2 3; do
    "$@" && return 0
    echo "attempt $n of '$*' failed" >&2
    [ "$n" = 3 ] || sleep 120
  done
  return 1
}

build_vllm() {
  rm -rf /srv/dist && TORCH_CUDA_ARCH_LIST="10.0" MAX_JOBS=$JOBS NVCC_THREADS=4 VLLM_TARGET_DEVICE=cuda \
    VLLM_DOCKER_BUILD_CONTEXT=1 python3 setup.py bdist_wheel --dist-dir=/srv/dist \
    --py-limited-api=cp38
}

build_deepep() {
  rm -rf /srv/ep && TORCH_CUDA_ARCH_LIST='9.0a 10.0a' \
    bash tools/ep_kernels/install_python_libraries.sh --workspace /srv/ep --mode wheel
}

build_triton() {
  # TARGETARCH is the Docker build argument the script reads.
  rm -rf /srv/triton && TARGETARCH=$(uname -m | sed 's/aarch64/arm64/; s/x86_64/amd64/') \
    TRITON_WORKSPACE=/srv/triton MAX_JOBS=$JOBS \
    TRITON_INSTALL_FROM_SOURCE_REPO=https://github.com/triton-lang/triton.git \
    TRITON_INSTALL_FROM_SOURCE_REVISION=3f6e41132b5edf639bfb872ad73d4688765e08b8 \
    TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas \
    bash tools/build_triton_from_source.sh
}

build_nixl() {
  # The script builds the UCX that NIXL bundles from UCX's v1.23.x branch, which moves;
  # pin the commit the release image's UCX reports (the branch head on 2026-10-15).
  rm -rf /srv/nixl-dist && mkdir -p /srv/nixl-dist &&
    UCX_REF=579d935cbbacd9a667ac43b23d52d05fb408bc4d \
      NIXL_REQUIREMENTS_FILE=requirements/kv_connectors.txt WHEELS_CACHE_HOME=/srv/nixl-dist \
      MAX_JOBS=$JOBS python3 tools/build_nixl_with_torch215_for_rubin.py \
      --skip-system-deps --build-only
}

wheels() {
  venv
  checkout
  export HOME=/srv/home CCACHE_DIR=/srv/ccache TRITON_HOME=/srv/triton-home
  export UV_PYTHON_INSTALL_DIR=/srv/uv-python GIT_TERMINAL_PROMPT=0
  # CMake's fetched dependencies, kept across attempts so a retry fetches only what failed.
  export FETCHCONTENT_BASE_DIR=/srv/deps
  : "${VLLM_VERSION_OVERRIDE:?set by build_from_source.sh}"
  export SETUPTOOLS_SCM_PRETEND_VERSION=$VLLM_VERSION_OVERRIDE
  mkdir -p "$HOME"
  git config --global --add safe.directory '*'
  python3 tools/use_existing_torch.py --prefix
  # Rust parts (vllm-rs, _rust_*.so): setup.py ships the artifacts this leaves in the tree.
  retry bash tools/build_rust.sh
  # The vLLM wheel: C++/CUDA extensions, DeepGEMM's _C for each supported Python.
  DEEPGEMM_PYTHON_INTERPRETERS=$(DEEPGEMM_VENV_PREFIX=/srv/dgenv retry tools/setup_deepgemm_pythons.sh)
  export DEEPGEMM_PYTHON_INTERPRETERS
  # From here on, uv builds use /opt/venv's Python (with its setuptools and torch), not the
  # uv-managed interpreters just installed for DeepGEMM.
  export UV_PYTHON=/opt/venv/bin/python3
  retry build_vllm
  # DeepEP, as the extensions-build stage builds it.
  retry build_deepep
  # Triton 3.8 from source: its bundled ptxas cannot assemble SM107; use CUDA 13.4's.
  retry build_triton
  # NIXL and its EP extension, built against the installed PyTorch.
  retry build_nixl
  ls -la /srv/dist /srv/ep/dist /srv/triton/dist /srv/nixl-dist
}

system() {
  [ "${CUDA_VERSION:-}" = 13.4.1 ] || { echo "expected the CUDA 13.4.1 image" >&2; exit 1; }
  apt-get update -y
  apt-get install -y --no-install-recommends \
    software-properties-common curl sudo ffmpeg libsm6 libxext6 libgl1 \
    python3.12 python3.12-dev python3.12-venv libibverbs-dev libnuma-dev numactl \
    git ccache make perl patch rdma-core ibverbs-providers librdmacm-dev \
    libelf-dev libdw-dev zlib1g-dev autoconf automake libtool pkg-config
  rm -rf /var/lib/apt/lists/*
  update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1
  update-alternatives --set python3 /usr/bin/python3.12
  ln -sf /usr/bin/python3.12-config /usr/bin/python3-config
  rm -f /usr/lib/python3.12/EXTERNALLY-MANAGED
  curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12
  python3 -m pip install -c "$UV_CONSTRAINT" uv
  echo "nvidia-nccl-cu13==2.32.3" > /etc/uv-overrides.txt
  # Environment of the release image (enroot reads /etc/environment at container start).
  cat >> /etc/environment <<'EOF'
CUDA_HOME=/usr/local/cuda
UV_HTTP_TIMEOUT=500
UV_INDEX_STRATEGY=unsafe-best-match
UV_LINK_MODE=copy
UV_OVERRIDE=/etc/uv-overrides.txt
VLLM_ENABLE_CUDA_COMPATIBILITY=0
TORCH_CUDA_ARCH_LIST=8.0 8.7 8.9 9.0 10.0 11.0 12.0
VLLM_USAGE_SOURCE=production-docker-image
EOF
}

python_deps() {
  checkout
  torch_and_cuda_requirements --system
  flashinfer download-kernels
  bash tools/install_gdrcopy.sh Ubuntu24_04 12.8 aarch64
  uv pip install --system accelerate 'modelscope<1.38' 'timm>=1.0.17' \
    'runai-model-streamer[s3,gcs,azure]>=0.15.7'
}

install() {
  checkout
  # vllm-base: vLLM, its vllm-rs command, DeepEP.
  uv pip install --system /srv/dist/vllm-*.whl --extra-index-url "$TORCH_NIGHTLY"
  ln -sf "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/vllm/vllm-rs" \
    /usr/local/bin/vllm-rs
  uv pip install --system /srv/ep/dist/*.whl
  # vllm-openai-base: KV connectors, Rubin pins again, Triton and NIXL from source.
  uv pip freeze --system | grep -E \
    '^(torch|torchaudio|torchvision|triton|cuda-bindings|cuda-python|cuda-toolkit)==' \
    > /srv/kv-constraints.txt
  uv pip install --system -c /srv/kv-constraints.txt -c "$UV_CONSTRAINT" \
    -r requirements/kv_connectors.txt --no-build
  mooncake=$(python3 -c "import importlib.metadata as m; print(m.version('mooncake-transfer-engine'))")
  uv pip uninstall --system mooncake-transfer-engine
  uv pip install --system -c /srv/kv-constraints.txt -c "$UV_CONSTRAINT" \
    "mooncake-transfer-engine-cuda13==${mooncake}"
  uv pip install --system "${RUBIN[@]}" -r requirements/rubin-prerelease.txt
  TRITON_SYSTEM_PTXAS_PATH=/usr/local/cuda/bin/ptxas TRITON_EXPECTED_PTXAS_VERSION=13.4 \
    bash tools/install_triton_from_source.sh /srv/triton/dist /srv/triton/dist/wheel.sha256
  uv pip uninstall --system nixl nixl-cu12 nixl-cu13
  uv pip install --system --no-deps /srv/nixl-dist/*.whl
  python3 -c "import vllm, torch, triton; print(vllm.__version__, torch.__version__, triton.__version__)"
  uv pip freeze --system > /srv/freeze-install.txt
}

case "$STAGE" in
  builder) builder ;;
  wheels) wheels ;;
  system) system ;;
  python) python_deps ;;
  install) install ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
