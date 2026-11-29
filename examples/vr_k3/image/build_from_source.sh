#!/bin/bash
# Build, from this checkout, the vLLM aarch64 CUDA 13.4 release image that build_image.sh
# starts from, for when that public image is not available.
#
# vLLM's release job "Build release image - aarch64 - Rubin CUDA 13.4"
# (.buildkite/release-pipeline.yaml) builds it with Docker from docker/Dockerfile (target
# vllm-openai). This script runs the same steps with the same pins (requirements/
# rubin-prerelease.txt, cuda.txt, kv_connectors.txt; Triton, NIXL and DeepEP from source;
# NCCL 2.32.3) in Pyxis containers on one compute node. As in the Dockerfile, the compiled
# parts are built in the release job's build image, the public PyTorch manylinux builder,
# and installed into the public nvidia/cuda:13.4.1-devel-ubuntu24.04 image. vLLM is
# compiled from this checkout for compute capability 10.0, the SM100 family that VR GPUs
# run. The stages (see source.sh) save their images or wheels under the work directory,
# so a failed stage can be rerun with START=<stage> (builder, wheels, system, python,
# install), which also reruns the stages after it.
#
# Usage, from the repository root (about 45 minutes on a VR NVL72 node):
#   sbatch -N1 --exclusive -t 02:30:00 -A <SLURM_ACCOUNT> -p <SLURM_PARTITION> \
#     --export=ALL,OUT_DIR=<IMAGE_DIR> examples/vr_k3/image/build_from_source.sh
# Then add this branch's Kimi-K3 layer to it:
#   BASE_IMAGE=<IMAGE_DIR>/vllm-source-base-<sha>.sqsh OVERLAY=0 SLURM_ACCOUNT=... \
#     SLURM_PARTITION=... OUT_DIR=<IMAGE_DIR> bash examples/vr_k3/build_image.sh
# Optional: WORK_DIR (build scratch, default $OUT_DIR/.build/source), MAX_JOBS.
set -eo pipefail
: "${OUT_DIR:?set OUT_DIR}"
# sbatch runs a copy of this script; find the checkout from the submit directory.
SRC=$(git -C "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" rev-parse --show-toplevel)
HEAD_SHA=$(git -C "$SRC" rev-parse HEAD)
# The branch carries no release tags, so name the build after the version vLLM's release
# image reports for the upstream commit, plus this commit.
export VLLM_VERSION_OVERRIDE=0.32.0rc1.dev190+g3f1bcfd82.k3vr.${HEAD_SHA:0:7}.cu134
# The release job builds on pytorch/manylinuxaarch64-builder:cuda13.4, a tag that moves;
# this is the image it named when the release image was built (2026-10-15).
BUILD_IMAGE=pytorch/manylinuxaarch64-builder:cuda13.4-9db57817b83b2c8c8c224e23680e2734f8d14d68
RUNTIME_IMAGE=nvidia/cuda:13.4.1-devel-ubuntu24.04
WORK=${WORK_DIR:-$OUT_DIR/.build/source}
STAGES=$WORK/stages
mkdir -p "$STAGES" "$WORK/scratch"
names=(builder wheels system python install)
images=("$BUILD_IMAGE" "$STAGES/builder.sqsh" "$RUNTIME_IMAGE" "$STAGES/system.sqsh" \
  "$STAGES/python.sqsh")
# The wheels stage leaves its output in the scratch directory, not in its image.
saves=(1 0 1 1 1)
start=${START:-builder}
run=0
# No GPU for the build containers, so that the saved images carry no host driver files.
export NVIDIA_VISIBLE_DEVICES=void
for i in "${!names[@]}"; do
  stage=${names[$i]}
  [ "$stage" = "$start" ] && run=1
  [ "$run" = 1 ] || continue
  echo "=== stage $stage from ${images[$i]} ($(date -u +%FT%TZ))"
  save=()
  if [ "${saves[$i]}" = 1 ]; then
    rm -f "$STAGES/$stage.sqsh"
    save=(--container-save="$STAGES/$stage.sqsh")
  fi
  # Pyxis saves the container even when the stage fails; remove that image.
  srun --ntasks=1 --container-image="${images[$i]}" --container-remap-root \
    --container-writable --no-container-mount-home --container-env=NVIDIA_VISIBLE_DEVICES \
    --container-mounts="$SRC:/mnt:ro,$WORK/scratch:/srv" "${save[@]}" \
    env MAX_JOBS="${MAX_JOBS:-}" VLLM_VERSION_OVERRIDE="$VLLM_VERSION_OVERRIDE" \
    bash /mnt/examples/vr_k3/image/source.sh "$stage" ||
    { rm -f "$STAGES/$stage.sqsh"; echo "stage $stage failed; see above" >&2; exit 1; }
  # srun succeeds even when Pyxis fails to save the image.
  [ "${saves[$i]}" = 0 ] || [ -s "$STAGES/$stage.sqsh" ] ||
    { echo "stage $stage: no image saved" >&2; exit 1; }
done
[ "$run" = 1 ] || { echo "unknown START=$start" >&2; exit 2; }
OUT=$OUT_DIR/vllm-source-base-${HEAD_SHA:0:7}.sqsh
mv "$STAGES/install.sqsh" "$OUT"
ls -la "$OUT"
echo "BASE_IMAGE=$OUT"
