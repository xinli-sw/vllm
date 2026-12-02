#!/bin/bash
# Build the MiniMax-M3.1-Flash Vera Rubin serving image from this vLLM checkout.
#
# This branch is upstream vLLM (the commit in image/UPSTREAM) plus MiniMax-M3.1 commits.
# vLLM's release pipeline (.buildkite/release-pipeline.yaml) runs for commits merged to
# main; on its nightly builds (NIGHTLY=1), the job "Build release image - aarch64 -
# Rubin CUDA 13.5" builds this repository's docker/Dockerfile and pushes
# public.ecr.aws/q9t5s3a7/vllm-release-repo:<commit>-aarch64-cu135. image/UPSTREAM is a
# commit with such an image. The image is built in one job on a compute node:
#   1. start from that image (BASE_IMAGE),
#   2. check that its vLLM is the upstream snapshot, then patch in this branch's vllm/
#      changes (skipped with STOCK=1, for a baseline of upstream vLLM alone; with
#      OVERLAY=0 the base's vLLM must already be this branch),
#   3. add the serving layer staged by image/stage_layer.py: Dynamo 1.5.0 and the
#      Mooncake EGM provider under /opt/vr_m31.
#
# Usage (on a Slurm login node with Pyxis; needs git, python3 and patch):
#   SLURM_ACCOUNT=<SLURM_ACCOUNT> SLURM_PARTITION=<SLURM_PARTITION> OUT_DIR=<IMAGE_DIR> \
#     bash examples/vr_m31/build_image.sh
# Optional: BASE_IMAGE (an enroot image URI or .sqsh), STOCK=1, OVERLAY (default 1),
#           WORK_DIR (staging, default $OUT_DIR/.build), TIME (job time limit, default
#           01:00:00), JOB_NAME (Slurm job name), JOBID (run the step in this existing
#           allocation instead of a new job).
# Prints IMAGE=<name>; the image is $OUT_DIR/<name>.sqsh.
set -eo pipefail
: "${OUT_DIR:?set OUT_DIR}"
SRC=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
HERE=$SRC/examples/vr_m31
OVERLAY=${OVERLAY:-1}
STOCK=${STOCK:-0}

if [ -n "$(git -C "$SRC" status --porcelain -- vllm examples/vr_m31/image)" ]; then
  echo "uncommitted changes under vllm/ or examples/vr_m31/image/; commit them first" >&2
  exit 1
fi
UPSTREAM=$(cat "$HERE/image/UPSTREAM")
git -C "$SRC" merge-base --is-ancestor "$UPSTREAM" HEAD || {
  echo "this checkout does not contain the upstream commit $UPSTREAM (image/UPSTREAM)" >&2
  exit 1
}
BASE_IMAGE=${BASE_IMAGE:-public.ecr.aws#q9t5s3a7/vllm-release-repo:${UPSTREAM}-aarch64-cu135}
HEAD_SHA=$(git -C "$SRC" rev-parse HEAD)
if [ "$STOCK" = 1 ]; then
  TAG=vllm-m31-vr-stock-${UPSTREAM:0:7}
elif [ "$OVERLAY" = 1 ]; then
  TAG=vllm-m31-vr-branch-${HEAD_SHA:0:7}
else
  TAG=vllm-m31-vr-source-${HEAD_SHA:0:7}
fi
W=${WORK_DIR:-$OUT_DIR/.build}/$TAG
OUT=$OUT_DIR/$TAG.sqsh
echo "base=$BASE_IMAGE branch=$HEAD_SHA upstream=$UPSTREAM stock=$STOCK overlay=$OVERLAY -> $OUT"

echo "[1/2] stage this branch's vllm/ changes and the serving layer in $W"
rm -rf "$W" && mkdir -p "$W/stage/overlay" "$W/stage/snapshot"
if [ "$STOCK" = 1 ]; then
  : > "$W/stage/deleted"
  : > "$W/changed"
else
  git -C "$SRC" diff --name-only --diff-filter=D "$UPSTREAM" HEAD -- vllm > "$W/stage/deleted"
  git -C "$SRC" diff --name-only --diff-filter=AMR "$UPSTREAM" HEAD -- vllm > "$W/changed"
fi
(cd "$SRC" && tar cf - -T "$W/changed") | tar xf - -C "$W/stage/overlay"
git -C "$SRC" archive "$UPSTREAM" vllm | tar x -C "$W/stage/snapshot"
python3 "$HERE/image/stage_layer.py" "$W/stage/layer"
cp "$HERE/image/layer.sh" "$W/stage/"
cat > "$W/stage/layer/opt/provenance/BUILD" <<EOF
IMG=$TAG
BASE_IMAGE=$BASE_IMAGE
VLLM_REPO=$(git -C "$SRC" remote get-url origin 2>/dev/null || echo unknown)
VLLM_COMMIT=$HEAD_SHA
VLLM_UPSTREAM=$UPSTREAM
STOCK=$STOCK
OVERLAY=$OVERLAY
CHANGED_FILES=$(wc -l < "$W/changed")
DELETED_FILES=$(wc -l < "$W/stage/deleted")
BUILT=$(date -u +%FT%TZ)
EOF

echo "[2/2] apply the layer on a compute node and save the image"
mkdir -p "$OUT_DIR"
rm -f "$OUT"
if [ -n "$JOBID" ]; then
  where=(--jobid="$JOBID" --overlap -N1 -n1)
else
  : "${SLURM_ACCOUNT:?}" "${SLURM_PARTITION:?}"
  where=(-N1 --ntasks=1 --exclusive -A "$SLURM_ACCOUNT" -p "$SLURM_PARTITION" -t "${TIME:-01:00:00}")
fi
# No GPU for the build container, so that the saved image carries no host driver files.
export OVERLAY NVIDIA_VISIBLE_DEVICES=void
# Pyxis saves the container even when layer.sh fails; remove that image.
srun "${where[@]}" ${JOB_NAME:+-J "$JOB_NAME"} \
  --container-image="$BASE_IMAGE" --container-remap-root --container-writable \
  --no-container-mount-home --container-env=OVERLAY,NVIDIA_VISIBLE_DEVICES \
  --container-mounts="$W/stage:/mnt:ro" \
  --container-save="$OUT" \
  bash /mnt/layer.sh || { rm -f "$OUT"; echo "the layer job failed; see above" >&2; exit 1; }
# srun succeeds even when Pyxis fails to save the image.
[ -s "$OUT" ] || { echo "no image saved at $OUT" >&2; exit 1; }
ls -la "$OUT"
echo "IMAGE=$TAG"
