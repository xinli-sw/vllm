#!/bin/bash
# Submit the six MiniMax-M3.1-Flash VR AgentX points (one Slurm job each, 1 to 4 nodes)
# with one image.
#
# Usage:
#   INFX_DIR=<INFX_DIR> M31VR_WORK=<WORK_DIR> \
#     bash examples/vr_m31/run_pareto.sh vllm-m31-vr-branch-<sha> [TAG [run_point.py options]]
# The image name resolves to <cluster squash dir>/<name>.sqsh (see the cluster record).
# TAG labels the series in summarize.py: "stock" for an image whose name contains
# -stock-, else "branch". Further options go to every run_point.py call.
# The six points use runners 0 to 5: run one series at a time.
# Watch progress with examples/vr_m31/status.sh; results land in $M31VR_WORK/runs/*/.
set -eo pipefail
: "${INFX_DIR:?}" "${M31VR_WORK:?}"
IMAGE=${1:?image name}
case $IMAGE in
  *-stock-*) TAG=${2:-stock} ;;
  *) TAG=${2:-branch} ;;
esac
shift $(( $# < 2 ? $# : 2 ))
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$INFX_DIR/.venv/bin/python

runner=0
for point in \
  agg-tp8-c8 \
  agg-tp2-c10 \
  agg-tp4-c14 \
  disagg-1pdep2-1ddep8-c126 \
  disagg-1pdep2-1ddep8-c240 \
  disagg-4pdep2-1ddep8-c640; do
  "$PY" "$HERE/run_point.py" "$point" --image "$IMAGE" --tag "$TAG" --runner "$runner" "$@"
  runner=$((runner + 1))
done
