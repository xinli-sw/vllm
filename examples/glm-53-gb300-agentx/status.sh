#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Print one line per run that run_point.py launched: the run, its Slurm job and job
# state, the phase its logs show, whether its launcher still follows it, and how many
# AgentX result files the launcher has collected.
#
# The launcher column says launcher-up or launcher-exited when the launcher ran on this
# host, and "check on <host>" when it ran on another host (run this script there). It
# says NO-COLLECTOR when the launcher has exited while its job is still pending or
# running: nobody will collect that job's results, so cancel the job and launch the
# point again.
#
# Usage: GLM53_WORK=<WORK_DIR> bash status.sh
K=${GLM53_WORK:-.}
HOST=$(hostname)
for R in "$K"/runs/*/; do
  [ -d "$R" ] || continue
  R=${R%/}
  name=$(basename "$R")
  job=$(grep -o '"slurm_job_id": "[0-9]*"' "$R/launch.log" 2>/dev/null | grep -o '[0-9]*' | tail -1)
  if [ -z "$job" ]; then
    err=$(grep -m1 ERROR "$R/launch.log" 2>/dev/null | cut -c1-80)
    printf "%-34s %-8s %s\n" "$name" no-job "${err:-not submitted yet}"
    continue
  fi
  state=$(sacct -j "$job" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
  log=
  for f in "$R"/srt-slurm-2*/outputs/"$job"/logs/sweep_"$job".log "$R"/LOGS/sweep_"$job".log; do
    [ -f "$f" ] && { log=$f; break; }
  done
  phase=queued
  if [ -n "$log" ]; then
    phase=starting
    grep -q "Server is healthy" "$log" && phase=healthy
    grep -q "Starting benchmark" "$log" && phase=benchmark
    grep -q "Sweep failed\|Benchmark failed" "$log" && phase=FAILED
    grep -q "Sweep completed\|completed successfully" "$log" && phase=done
  fi
  # launch.pid is HOST:PID.
  pid=$(cat "$R/launch.pid" 2>/dev/null)
  where=${pid%%:*}
  pid=${pid##*:}
  if [ "$where" != "$HOST" ]; then
    alive="check on $where"
  elif kill -0 "$pid" 2>/dev/null; then
    alive=launcher-up
  else
    case $state in
      PENDING|RUNNING|CONFIGURING|REQUEUED) alive=NO-COLLECTOR ;;
      *) alive=launcher-exited ;;
    esac
  fi
  res=0
  for f in "$R"/*_conc*.json; do
    case ${f##*/} in agg_*|al_gate_*) ;; *) [ -f "$f" ] && res=$((res + 1)) ;; esac
  done
  printf "%-34s %-8s %-10s %-9s %-16s results=%s\n" "$name" "$job" "${state:-?}" "$phase" "$alive" "$res"
done
