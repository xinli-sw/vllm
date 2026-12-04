#!/bin/bash
# Submit every point of one MiniMax-M3.1-Flash GB300 AgentX series (one Slurm job per
# point, 1 to 9 nodes).
#
# Usage:
#   INFX_DIR=<INFX_DIR> M31VR_WORK=<GB300_WORK_DIR> \
#     bash examples/gb300_m31/run_series.sh SERIES [IMAGE [run_point.py options]]
# SERIES and the points it runs:
#   published          c4 c18 c260 c340 c590 c950  the published image, its recipes
#   published_hostmem  c260 c340 c590 c950         the same, Mooncake store in host memory
#   branch             c4 c18 c260 c340 c590 c950  IMAGE: this branch's image (required)
#   stock              c18                          vLLM's release image of the upstream commit
# IMAGE overrides the series' image. The points use runners 0 to 5: run one series at
# a time. Watch progress with examples/vr_m31/status.sh; results land in
# $M31VR_WORK/runs/*/.
set -eo pipefail
: "${INFX_DIR:?}" "${M31VR_WORK:?}"
SERIES=${1:?series: published, published_hostmem, branch or stock}
IMAGE=$2
shift $(( $# < 2 ? $# : 2 ))
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$INFX_DIR/.venv/bin/python

case $SERIES in
  published|branch) POINTS="c4 c18 c260 c340 c590 c950" ;;
  published_hostmem) POINTS="c260 c340 c590 c950" ;;
  stock) POINTS="c18" ;;
  *) echo "unknown series $SERIES" >&2; exit 1 ;;
esac
runner=0
for point in $POINTS; do
  "$PY" "$HERE/run_point.py" "$SERIES" "$point" ${IMAGE:+--image "$IMAGE"} \
    --runner "$runner" "$@"
  runner=$((runner + 1))
done
