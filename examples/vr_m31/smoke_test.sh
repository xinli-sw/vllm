#!/bin/bash
# One-node check of a MiniMax-M3.1 VR image before spending a rack on it:
#   - device, torch, CUDA and vLLM versions; the image's provenance
#   - imports of the MiniMax-M3 model, the Dynamo frontend and worker, Mooncake's store
#     and NIXL, on a VR GPU
#   - the unit tests this branch adds or changes relative to image/UPSTREAM; they
#     download small public models. They need this branch's vLLM, so for a STOCK=1
#     image pass TESTS=none.
#
# Usage (Slurm + Pyxis), from the root of this checkout, which must be on storage every
# node sees (the job mounts it and runs git on the compute node):
#   sbatch -N1 --exclusive --gpus-per-node=4 -t 02:00:00 \
#     -A <SLURM_ACCOUNT> -p <SLURM_PARTITION> \
#     --export=ALL,IMAGE=<IMAGE_DIR>/vllm-m31-vr-branch-<sha>.sqsh,OUT=<SMOKE_DIR> \
#     examples/vr_m31/smoke_test.sh
# Leave out --gpus-per-node=4 where the nodes define no GPU GRES.
# Optional: TESTS="tests/... tests/..." to run only those test files; TESTS=none skips them.
# Results: $OUT/smoke.log, $OUT/pytest.log and $OUT/junit.xml.
set -eo pipefail
: "${IMAGE:?}" "${OUT:?}"
# sbatch runs a copy of this script; find the checkout from the submit directory.
SRC=${SRC:-$(git -C "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" rev-parse --show-toplevel)}
UPSTREAM=$(cat "$SRC/examples/vr_m31/image/UPSTREAM")
if [ -z "$TESTS" ]; then
  TESTS=$(git -C "$SRC" diff --name-only --diff-filter=AMR "$UPSTREAM" HEAD -- tests \
    | grep '/test_.*\.py$' | tr '\n' ' ')
fi
[ "$TESTS" = none ] && TESTS=
export TESTS
mkdir -p "$OUT"
# The script runs inside the container; it expands its own variables there.
# shellcheck disable=SC2016
srun --ntasks=1 --container-image="$IMAGE" --container-writable \
  --container-mounts="$SRC:/src:ro,$OUT:/out" --no-container-mount-home \
  --container-env=TESTS bash -c '
set -eo pipefail
exec > >(tee /out/smoke.log) 2>&1
export VLLM_CACHE_ROOT=/tmp/vllm-cache HF_HUB_OFFLINE=1
cat /opt/vr_m31/provenance/BUILD
python3 - <<EOF
import importlib.metadata as md
import torch
print("device", torch.cuda.get_device_name(), "cc", torch.cuda.get_device_capability(),
      "torch", torch.__version__, "cuda", torch.version.cuda)
import vllm
print("vllm", vllm.__version__, vllm.__file__)
import vllm.models.minimax_m3.nvidia.model  # noqa: F401
import vllm.models.minimax_m3.common.dspark  # noqa: F401
import dynamo.frontend.main, dynamo.vllm.main  # noqa: F401,E401
from mooncake.store import MooncakeDistributedStore  # noqa: F401
import nixl  # noqa: F401
for pkg in ("ai-dynamo", "ai-dynamo-runtime", "mooncake-transfer-engine-cuda13", "nixl",
            "flashinfer-python", "deep-ep"):
    try:
        print(pkg, md.version(pkg))
    except md.PackageNotFoundError:
        print(pkg, "not installed")
print("imports ok")
EOF
python3 /opt/vr_m31/bin/egm_provider.py --help > /dev/null && echo "egm provider ok"
if [ -z "$TESTS" ]; then echo "no unit tests to run"; exit 0; fi
# Test from a copy so that "import vllm" is the installed, compiled package, not /src/vllm.
mkdir -p /tmp/t && cp -r /src/tests /src/pyproject.toml /tmp/t/ && cd /tmp/t
python3 -m pip install -q --break-system-packages tblib 2>&1 | grep -v notice || true
HF_HUB_OFFLINE=0 HF_HOME=/out/hf python3 -m pytest -q -p no:cacheprovider \
  --continue-on-collection-errors -rfE --junitxml=/out/junit.xml $TESTS > /out/pytest.log 2>&1 \
  && echo "unit tests passed" || { tail -30 /out/pytest.log; exit 1; }
tail -1 /out/pytest.log
'
