#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Run the nine GLM-5.3 GB300 AgentX points: first the two aggregated points (1 and 2
# nodes), then, once their launchers have exited, the seven disaggregated points (11 to
# 14 nodes each, 84 nodes in all). Each point is one Slurm job on its own runner, so
# the points of a group are queued together and Slurm starts them as nodes free up.
#
# Usage:
#   INFX_DIR=<INFX_DIR> GLM53_WORK=<WORK_DIR> bash run_all.sh IMAGE [agg|disagg|all]
# IMAGE is the name build_image.sh printed (IMAGE=glm53-gb300-<sha>). The default group
# is all. This script waits in the foreground between the groups (run it in tmux or
# screen, on the host where the launchers run); the launchers themselves are detached.
# Watch progress with status.sh, and compare with summarize.py "$GLM53_WORK/runs".
set -eo pipefail
: "${INFX_DIR:?set INFX_DIR to the inferencex-e2e directory of InferenceX}"
: "${GLM53_WORK:?set GLM53_WORK to the work directory}"
IMAGE=${1:?usage: run_all.sh IMAGE [agg|disagg|all]}
GROUP=${2:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$INFX_DIR/.venv/bin/python
AGG="c1-tp8 c1-tp4"
DISAGG="c48 c112 c140 c150 c312 c544 c704"

launch() {
  # Launch each point on its own runner; print the run directories.
  local runner=0 point
  for point in "$@"; do
    "$PY" "$HERE/run_point.py" "$point" --image "$IMAGE" --runner "$runner"
    runner=$((runner + 1))
  done
}

wait_for() {
  # Wait until the launchers of these run directories have exited.
  local run pid
  for run in "$@"; do
    pid=$(cut -d: -f2 "$run/launch.pid")
    while kill -0 "$pid" 2>/dev/null; do sleep 60; done
    echo "finished: $run"
  done
}

case $GROUP in
  agg) launch $AGG ;;
  disagg) launch $DISAGG ;;
  all)
    runs=()
    while read -r run; do runs+=("$run"); done < <(launch $AGG)
    printf '%s\n' "${runs[@]}"
    [ "${#runs[@]}" -eq 2 ] || { echo "an aggregated point did not launch" >&2; exit 1; }
    echo "waiting for the aggregated points before the disaggregated ones"
    wait_for "${runs[@]}"
    launch $DISAGG
    ;;
  *) echo "unknown group $GROUP (agg, disagg or all)" >&2; exit 1 ;;
esac
