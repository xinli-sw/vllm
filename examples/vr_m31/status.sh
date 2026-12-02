#!/bin/bash
# One line per launched point (run_point.py): run, Slurm job and state, phase from the
# logs, whether the launcher still follows it, and result files collected.
# The launcher column is launcher-up or launcher-exited when the launcher ran on this
# host, "check on <host>" when it ran on another one (run this there), and NO-COLLECTOR
# when the launcher has exited while its job is still pending or running: nobody will
# collect that job's results, so cancel it and launch the point again.
# Usage: M31VR_WORK=<WORK_DIR> bash examples/vr_m31/status.sh
K=${M31VR_WORK:-.}
HOST=$(hostname)
for R in "$K"/runs/*/; do
  [ -d "$R" ] || continue
  R=${R%/}
  job=$(grep -o '"slurm_job_id": "[0-9]*"' "$R/launch.log" 2>/dev/null | grep -o '[0-9]*' | tail -1)
  [ -z "$job" ] && { echo "$(basename "$R") no-job $(grep -m1 ERROR "$R/launch.log" | cut -c1-80)"; continue; }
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
    grep -q "Sweep completed\|completed successfully" "$log" && phase="done"
  fi
  # launch.pid is HOST:PID (older runs: PID alone, on this host).
  pid=$(cat "$R/launch.pid" 2>/dev/null)
  where=$HOST
  case $pid in *:*) where=${pid%%:*}; pid=${pid##*:} ;; esac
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
  printf "%-62s %-8s %-10s %-9s %s results=%s\n" "$(basename "$R" | cut -c1-62)" "$job" "$state" "$phase" "$alive" "$res"
done
