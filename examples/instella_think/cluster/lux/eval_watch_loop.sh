#!/bin/bash
# eval_watch.sh on a schedule, for as long as a training run is queued or running: run it on the
# login node (nohup) next to a training job whose spec has OFFLINE_EVALS=1, so every scheduled
# checkpoint gets its own eval job while training goes on.
#
#   EVAL_EVERY=40 nohup examples/instella_think/cluster/lux/eval_watch_loop.sh <SAVE_DIR> <JOBID[,JOBID...]> \
#       EVAL_MODE=offline [VAR=VALUE ...] > ~/logs/eval-watch-<tag>.log 2>&1 &
#
# JOBIDs: the training job and any chained jobs; the loop runs a pass every WATCH_INTERVAL_S
# (default 600) while one of them is in squeue, then a last pass and exits. The VAR=VALUE args go
# to eval_watch.sh (and from there into each eval job's spec).
set -uo pipefail
LUX_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SAVE_DIR="${1:?usage: eval_watch_loop.sh <SAVE_DIR> <JOBID[,JOBID...]> [VAR=VALUE ...]}"
JOBS="${2:?usage: eval_watch_loop.sh <SAVE_DIR> <JOBID[,JOBID...]> [VAR=VALUE ...]}"
shift 2
say() { echo "[$(date '+%F %T')] $*"; }
# 0: a training job is still queued or running; 1: none is; a failing squeue (busy controller) is
# retried rather than read as "training finished".
alive() {
   local out tries=0
   until out="$(squeue -h -j "${JOBS}" -o %i 2>/dev/null)"; do
      tries=$((tries + 1))
      # squeue also fails for job ids the controller no longer knows; sacct then says whether they ended.
      if [ "${tries}" -ge 5 ]; then
         [ -n "$(sacct -n -X -j "${JOBS}" -o State 2>/dev/null | grep -E 'PENDING|RUNNING|REQUEUED|SUSPENDED')" ] && return 0
         return 1
      fi
      say "squeue failed; retrying in 60 s"; sleep 60
   done
   [ -n "${out}" ]
}
say "watching ${SAVE_DIR} while ${JOBS} is queued or running (every ${WATCH_INTERVAL_S:-600} s); args: $*"
while alive; do
   bash "${LUX_DIR}/eval_watch.sh" "${SAVE_DIR}" "$@" 2>&1 | sed "s/^/  /"
   sleep "${WATCH_INTERVAL_S:-600}"
done
say "training jobs ${JOBS} are gone; last pass"
bash "${LUX_DIR}/eval_watch.sh" "${SAVE_DIR}" "$@" 2>&1 | sed "s/^/  /"
say "done"
