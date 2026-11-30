#!/bin/bash
# A "GPU slot": one job holding one GPU and running a queue of processes on it (several run_local
# runs and/or the roles of a big run). S-tier self-play is CPU/launch bound and leaves most of an
# H200 idle, so a slot packs several runs; with AF_MPS=1 a private CUDA MPS daemon lets their
# kernels run concurrently (~30% more aggregate throughput than time-slicing, docs/results/bench_h200.md).
# Usage: AF_MPS=1 sbatch [--cpus-per-task=N] [--time=T] scripts/slurm/pack.sbatch <spec-file>
#
# Spec file, one process per line:   <run_dir> <threads> [after=<dir>[,<dir>...]] <command ...>
#   `{threads}` in the command is replaced by <threads>; blank lines and `#` comments are ignored.
#   A line starts once every `after=` run dir has DONE; lines whose run_dir has DONE or FAILED are
#   skipped. The spec is re-read every 30 s: appended lines start without restarting the slot.
#   To change a running line, edit it and `touch <run_dir>/STOP`: the run's processes checkpoint and
#   exit, then the edited line starts (it never runs next to the old process).
# Stop / walltime: on SIGUSR1 (sbatch --signal, or `scancel --signal=USR1 --batch <jobid>`) every
#   running process gets a STOP file in its run dir (polled every 5 s by run_local/roles) plus a
#   forwarded SIGUSR1 (in one smoke-test process some library had replaced the Python handler),
#   checkpoints and exits 3. The job then resubmits itself with the same options if the spec still
#   has unfinished lines (up to AF_MAX_CHAIN times).
# A process exiting 3 or killed by a signal is restarted (it resumes); 0 is final for this job; any
#   other code marks its run_dir FAILED (delete the file to retry) and stops the run's other processes.
# Every 20 min the oldest self-play shards of the slot's runs are deleted, keeping the newest
#   AF_KEEP_SAMPLES (default 30M ~ 2 GB) per run (scripts/prune_shards.py); 0 disables.
#SBATCH --job-name=af-pack
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SPEC=$1
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
mkdir -p logs
TIMELIMIT=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
log() { echo "[pack $(date '+%m-%d %H:%M:%S')] $*"; }
log "job $SLURM_JOB_ID $(hostname) gpu=$CUDA_VISIBLE_DEVICES cpus=$SLURM_CPUS_PER_TASK time=$TIMELIMIT spec=$SPEC chain=${AF_CHAIN:-0}"
if [ "${AF_MPS:-0}" = "1" ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/af-mps-$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/af-mps-$SLURM_JOB_ID/log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && log "MPS daemon started"
fi

declare -A PID_OF DIR_OF CMD_OF FINISHED   # key = md5 of "<run_dir>|<command>" (commands contain ] and quotes)
STOPPING=0
N=0
PENDING=0   # lines not DONE/FAILED and not finished in this job, as of the last scan

deps_done() {  # $1 = comma-separated run dirs
  local d deps
  IFS=',' read -ra deps <<< "$1"
  for d in "${deps[@]}"; do [ -e "$d/DONE" ] || return 1; done
  return 0
}

scan() {  # count unfinished lines; unless stopping, start every startable one
  local dir threads rest after cmd key tag i k
  local -a L_DIR=() L_AFTER=() L_CMD=() L_KEY=()
  local -A IN_SPEC=() BUSY=()
  while read -r dir threads rest; do
    [ -z "${dir:-}" ] && continue
    case "$dir" in \#*) continue ;; esac
    after=""
    if [[ "$rest" == after=* ]]; then after=${rest%% *}; after=${after#after=}; rest=${rest#* }; fi
    cmd=${rest//\{threads\}/$threads}
    key=$(printf '%s|%s' "$dir" "$cmd" | md5sum | cut -c1-16)
    L_DIR+=("$dir"); L_AFTER+=("$after"); L_CMD+=("$cmd"); L_KEY+=("$key"); IN_SPEC[$key]=1
  done < "$SPEC"
  # A run dir is busy while one of its processes runs a line that left the spec (edited: the new
  # line waits until the old process exits, e.g. after `touch <run_dir>/STOP`) or is being stopped.
  for k in "${!PID_OF[@]}"; do
    if [ -z "${IN_SPEC[$k]:-}" ] || [ -e "${DIR_OF[$k]}/STOP" ]; then BUSY[${DIR_OF[$k]}]=1; fi
  done
  PENDING=0
  for i in "${!L_KEY[@]}"; do
    dir=${L_DIR[$i]}; after=${L_AFTER[$i]}; cmd=${L_CMD[$i]}; key=${L_KEY[$i]}
    if [ -e "$dir/DONE" ] || [ -e "$dir/FAILED" ] || [ -n "${FINISHED[$key]:-}" ]; then continue; fi
    PENDING=$((PENDING + 1))
    [ -n "${PID_OF[$key]:-}" ] && continue
    [ "$STOPPING" = 1 ] && continue
    [ -n "${BUSY[$dir]:-}" ] && continue
    if [ -n "$after" ] && ! deps_done "$after"; then continue; fi
    mkdir -p "$dir"; rm -f "$dir/STOP"
    N=$((N + 1)); tag="$(basename "$dir")-$N"
    bash -c "exec $cmd" < /dev/null > "logs/${SLURM_JOB_ID}-${tag}.log" 2>&1 &
    PID_OF[$key]=$!; DIR_OF[$key]=$dir; CMD_OF[$key]=$cmd
    log "start $tag (pid $!): $cmd"
  done
}

stop_dir() {  # ask every running process of one run dir to checkpoint and exit
  local k
  touch "$1/STOP"
  for k in "${!PID_OF[@]}"; do [ "${DIR_OF[$k]}" = "$1" ] && kill -USR1 "${PID_OF[$k]}" 2>/dev/null; done
}

reap() {  # collect exited processes
  local key pid c
  for key in "${!PID_OF[@]}"; do
    pid=${PID_OF[$key]}
    kill -0 "$pid" 2>/dev/null && continue
    wait "$pid"; c=$?
    unset "PID_OF[$key]"
    log "exit $c: ${CMD_OF[$key]}"
    case $c in
      0) FINISHED[$key]=1 ;;
      3|129|13[0-9]|1[4-9][0-9]|2[0-9][0-9]) ;;   # resubmit request / killed by a signal: restart (resume)
      *) echo "exit $c in job $SLURM_JOB_ID: ${CMD_OF[$key]}" > "${DIR_OF[$key]}/FAILED"; log "FAILED: ${DIR_OF[$key]}"
         stop_dir "${DIR_OF[$key]}" ;;   # e.g. self-play must not go on with a dead trainer's model
    esac
  done
}

on_signal() {
  log "signal: STOP files + USR1 to ${#PID_OF[@]} processes"
  STOPPING=1
  local key
  for key in "${!PID_OF[@]}"; do touch "${DIR_OF[$key]}/STOP"; kill -USR1 "${PID_OF[$key]}" 2>/dev/null; done
}
trap on_signal USR1 TERM

PRUNER=
if [ "${AF_KEEP_SAMPLES:-30000000}" != "0" ]; then
  ( while sleep 1200; do
      dirs=$(grep -vE '^[[:space:]]*(#|$)' "$SPEC" | awk '{print $1}' | sort -u | tr '\n' ' ')
      python scripts/prune_shards.py $dirs --keep-samples "${AF_KEEP_SAMPLES:-30000000}"
    done ) &
  PRUNER=$!
fi

while true; do
  reap
  scan
  if [ "${#PID_OF[@]}" -eq 0 ]; then
    [ "$STOPPING" = 1 ] && break
    if [ "$PENDING" -eq 0 ]; then log "every line is DONE/FAILED"; else log "$PENDING line(s) wait on runs that cannot finish"; fi
    break
  fi
  sleep 30 & wait $!   # `wait` returns at once when the trap fires
done

[ -n "$PRUNER" ] && kill "$PRUNER" 2>/dev/null
for key in "${!DIR_OF[@]}"; do rm -f "${DIR_OF[$key]}/STOP"; done
[ "${AF_MPS:-0}" = "1" ] && echo quit | nvidia-cuda-mps-control
RESUBMIT=0
if [ "$STOPPING" = 1 ]; then
  FINISHED=()   # the next job restarts every line that is not DONE/FAILED
  scan          # STOPPING=1: only counts
  [ "$PENDING" -gt 0 ] && RESUBMIT=1
fi
if [ "$RESUBMIT" -eq 1 ] && [ "${AF_CHAIN:-0}" -lt "${AF_MAX_CHAIN:-30}" ]; then
  export AF_CHAIN=$(( ${AF_CHAIN:-0} + 1 ))
  sbatch --dependency=afterany:$SLURM_JOB_ID --export=ALL --job-name="$SLURM_JOB_NAME" \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" --mem="${SLURM_MEM_PER_NODE}M" --time="$TIMELIMIT" "$0" "$SPEC"
fi
log "finished (resubmit=$RESUBMIT)"
