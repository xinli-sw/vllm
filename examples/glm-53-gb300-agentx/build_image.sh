#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Build the GLM-5.3 NVFP4 GB300 image of this branch as an enroot squash file, with
# Pyxis, in one Slurm job step on a compute node. It is the image of this folder's
# Dockerfile (use that one where you build with docker):
#   1. pull vLLM's public CUDA 13.5 nightly image of the upstream commit this branch is
#      based on (BASE_IMAGE, by tag; the script prints the tag's digest),
#   2. copy this checkout's vllm/ tree, as committed at HEAD, over the installed vllm
#      package (cp -a). The branch changes only Python sources and CUDA sources that are
#      compiled at run time, so the image's compiled extensions (.so files) and its
#      _version.py stay as they are,
#   3. save the container as <IMAGE_DIR>/glm53-gb300-<short sha of HEAD>.sqsh.
# The build container gets no GPU, so the saved image carries no host driver files.
#
# Usage (on a Slurm login node with Pyxis and enroot; needs git):
#   bash build_image.sh --account <SLURM_ACCOUNT> --partition <SLURM_PARTITION> \
#     --image-dir <IMAGE_DIR> [--gpus-per-node 4] [--time 01:00:00]
# The options can also be given as SLURM_ACCOUNT, SLURM_PARTITION, IMAGE_DIR,
# GPUS_PER_NODE and TIME. Pass --gpus-per-node where the partition refuses a job that
# requests no GPUs. BASE_IMAGE overrides the base image.
# Prints IMAGE=<name>: pass that name to run_point.py --image (or run_all.sh).
set -eo pipefail

BASE_IMAGE=${BASE_IMAGE:-vllm/vllm-openai:cu135-nightly-c2cc003c5b644095cabcd5212d2967546ce344f8}
TIME=${TIME:-01:00:00}
while [ $# -gt 0 ]; do
  case $1 in
    --account) SLURM_ACCOUNT=$2; shift 2 ;;
    --partition) SLURM_PARTITION=$2; shift 2 ;;
    --image-dir) IMAGE_DIR=$2; shift 2 ;;
    --gpus-per-node) GPUS_PER_NODE=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;
    -h|--help) sed -n '4,25p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
: "${SLURM_ACCOUNT:?pass --account}" "${SLURM_PARTITION:?pass --partition}" "${IMAGE_DIR:?pass --image-dir}"

SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SHA=$(git -C "$SRC" rev-parse --short=10 HEAD)
NAME=glm53-gb300-$SHA
OUT=$IMAGE_DIR/$NAME.sqsh
STAGE=$IMAGE_DIR/.build/$NAME
if [ -n "$(git -C "$SRC" status --porcelain -- vllm)" ]; then
  echo "note: vllm/ has uncommitted changes; the image gets vllm/ as committed at HEAD ($SHA)" >&2
fi

# The digest of the base tag on Docker Hub (for the record; enroot pulls by tag).
DIGEST=
case $BASE_IMAGE in
  vllm/vllm-openai:*)
    DIGEST=$(python3 - "${BASE_IMAGE#vllm/vllm-openai:}" <<'EOF' 2>/dev/null || true
import json, sys, urllib.request
url = f"https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/{sys.argv[1]}"
with urllib.request.urlopen(url, timeout=30) as response:
    print(json.load(response).get("digest", ""))
EOF
)
    ;;
esac
echo "BASE_IMAGE=$BASE_IMAGE"
echo "BASE_DIGEST=${DIGEST:-unknown (could not query Docker Hub)}"
echo "branch commit $(git -C "$SRC" rev-parse HEAD) -> $OUT"

# Stage vllm/ as committed at HEAD (no untracked files, no local build products) and
# the script that runs inside the base image.
rm -rf "$STAGE" && mkdir -p "$STAGE"
git -C "$SRC" archive --format=tar HEAD vllm > "$STAGE/vllm.tar"
cat > "$STAGE/BUILD" <<EOF
IMAGE=$NAME
BASE_IMAGE=$BASE_IMAGE
BASE_DIGEST=$DIGEST
VLLM_COMMIT=$(git -C "$SRC" rev-parse HEAD)
BUILT=$(date -u +%FT%TZ)
EOF
cat > "$STAGE/layer.sh" <<'EOF'
#!/bin/bash
# Runs inside the base image as root: copy the branch's vllm/ over the installed package.
set -euo pipefail
PKG=$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))')
echo "installed vllm package: $PKG"
python3 -c 'import vllm; print("base vllm", vllm.__version__)'
mkdir -p /tmp/branch && tar xf /mnt/vllm.tar -C /tmp/branch
echo "files in the branch's vllm/: $(find /tmp/branch/vllm -type f | wc -l)"
cp -a /tmp/branch/vllm/. "$PKG/"
rm -rf /tmp/branch
test -f "$PKG/models/deepseek_v32/nvidia/glm53_decode_gemm.py"
mkdir -p /opt/glm53-gb300 && cp /mnt/BUILD /opt/glm53-gb300/BUILD
python3 -c 'import vllm; print("image vllm", vllm.__version__)'
echo LAYER_OK
EOF

mkdir -p "$IMAGE_DIR"
rm -f "$OUT"
export NVIDIA_VISIBLE_DEVICES=void
# Pyxis saves the container even when layer.sh fails; remove that image then.
srun -N1 --ntasks=1 --exclusive -A "$SLURM_ACCOUNT" -p "$SLURM_PARTITION" -t "$TIME" \
  ${GPUS_PER_NODE:+--gpus-per-node="$GPUS_PER_NODE"} -J glm53-gb300-image \
  --container-image="$BASE_IMAGE" --container-remap-root --container-writable \
  --no-container-mount-home --container-env=NVIDIA_VISIBLE_DEVICES \
  --container-mounts="$STAGE:/mnt:ro" --container-save="$OUT" \
  bash /mnt/layer.sh || { rm -f "$OUT"; echo "the build step failed; see above" >&2; exit 1; }
# srun succeeds even when Pyxis fails to save the image.
[ -s "$OUT" ] || { echo "no image saved at $OUT" >&2; exit 1; }
cp "$STAGE/BUILD" "$IMAGE_DIR/$NAME.build"
ls -la "$OUT"
echo "IMAGE=$NAME"
