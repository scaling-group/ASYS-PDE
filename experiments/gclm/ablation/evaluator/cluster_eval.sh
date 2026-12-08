#!/usr/bin/env bash
# Run one EvE evaluation step as a single-core PBS job on the PBS cluster and wait for it.
#
# usage: cluster_eval.sh <arm> <walltime HH:MM:SS> <timeout-seconds> <remote command>
# The remote command sees SOLVER (copy of the candidate's solver/), LOG (returned
# to EVE_EVAL_LOG_ROOT), WORK (kept on the PBS cluster only) and CODE (the run's pinned
# source tree, uploaded once by launch.sh). Both ablation arms use this wrapper,
# so the scorer runs on the same nodes, queue and thread count.
set -uo pipefail
ARM=$1; WALL=$2; LIMIT=$3; CMD=$4
HOST=${ABLATION_HOST:?Set ABLATION_HOST to the PBS login host}
BASE=${ABLATION_BASE:?Set ABLATION_BASE to an absolute path on the cluster}
QUEUE=${ABLATION_QUEUE:?Set ABLATION_QUEUE to the PBS submission queue}
# Set ABLATION_PROJECT to <project> for a queue that requires a PBS account.
printf -v QSUB 'qsub -q %q' "$QUEUE"
if [ -n "${ABLATION_PROJECT:-}" ]; then
  printf -v QSUB '%s -P %q' "$QSUB" "$ABLATION_PROJECT"
fi
RUN=${ABLATION_RUN:?ABLATION_RUN must name the run}
CODE=$BASE/code/$RUN
LOCAL_LOG=${EVE_EVAL_LOG_ROOT:?}
mkdir -p "$LOCAL_LOG"
ID=$(date +%Y%m%d-%H%M%S)-$(basename "${EVE_WORKSPACE_ROOT:?}")-$RANDOM
REMOTE=$BASE/runs/$RUN/evals/$ID
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60 "$HOST")
# Retry transient network or DNS outages for up to about eight hours.
retry() { local i; for i in $(seq 1 320); do "$@" && return 0; sleep 90; done; return 1; }

retry "${SSH[@]}" "mkdir -p $REMOTE/log $REMOTE/solver" || { echo "ssh failed" >&2; exit 1; }
retry rsync -aK --exclude __pycache__ "${EVE_SOLVER_ROOT:?}/" "$HOST:$REMOTE/solver/" || exit 1
JOB=$(mktemp)
cat > "$JOB" <<PBS
#!/bin/bash
#PBS -N asys-probe-ablation-$ARM
#PBS -j oe
#PBS -o $REMOTE/job.out
source $BASE/envs/ablation/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ASYS_SEED=${ASYS_SEED:-0} CODE=$CODE SOLVER=$REMOTE/solver LOG=$REMOTE/log WORK=$REMOTE/work
cd $REMOTE
echo "start \$(date -Is) host \$(hostname) job \$PBS_JOBID"
/usr/bin/time -v -o $REMOTE/log/process-cost.txt timeout --signal=KILL ${LIMIT}s bash -c '$CMD'
echo "exit \$? at \$(date -Is)"
touch $REMOTE/DONE
PBS
retry rsync -aK "$JOB" "$HOST:$REMOTE/job.pbs" || exit 1
rm -f "$JOB"
# Idempotent submit: the job id is recorded in SUBMITTED on the PBS cluster, so a retry
# after a dropped connection reads it back instead of submitting twice.
submit() { JOBID=$("${SSH[@]}" "cd $REMOTE && { test -s SUBMITTED || $QSUB -l select=1:ncpus=1:mem=8gb -l walltime=$WALL -v OWNER=ablation job.pbs | tail -1 > SUBMITTED; } && cat SUBMITTED") && [ -n "$JOBID" ]; }
retry submit || JOBID="ssh failed"
case "$JOBID" in *[0-9]*.*) ;; *) echo "qsub failed: $JOBID" >&2; exit 1;; esac
printf '{"job": "%s", "remote": "%s", "arm": "%s", "submitted": "%s"}\n' "$JOBID" "$REMOTE" "$ARM" "$(date +%Y-%m-%dT%H:%M:%S%z)" > "$LOCAL_LOG/remote_job.json"
echo "submitted $JOBID -> $REMOTE"
# PBS puts a job on system hold (state H) after repeated node start failures;
# such a job never runs, so resubmit the same job script (at most 3 times).
RESUBMITS=0
while true; do
  sleep 60
  state=$("${SSH[@]}" "test -f $REMOTE/DONE && echo DONE || (qstat -x $JOBID 2>/dev/null | tail -1 | awk '{print \$5}')" 2>/dev/null) || continue
  [ "$state" = DONE ] && break
  [ "$state" = F ] && break
  if [ "$state" = H ] && [ "$RESUBMITS" -lt 3 ]; then
    NEW=$("${SSH[@]}" "cd $REMOTE && test ! -f DONE && $QSUB -l select=1:ncpus=1:mem=8gb -l walltime=$WALL -v OWNER=ablation job.pbs" | tail -1)
    case "$NEW" in *[0-9]*.*) ;; *) continue;; esac
    "${SSH[@]}" "qdel $JOBID; mkdir -p $REMOTE/log; echo '{\"held_job\": \"$JOBID\", \"resubmitted_as\": \"$NEW\"}' >> $REMOTE/log/resubmitted.json" || true
    echo "job $JOBID held by PBS; resubmitted as $NEW" >&2
    JOBID=$NEW; RESUBMITS=$((RESUBMITS + 1))
  fi
done
sleep 5
retry rsync -aK "$HOST:$REMOTE/log/" "$LOCAL_LOG/" || true
retry rsync -aK "$HOST:$REMOTE/job.out" "$LOCAL_LOG/job.out" || true
pbsrecord() { "${SSH[@]}" "qstat -xf $JOBID | grep -E 'resources_used|exec_host|queue =|Exit_status|stime|mtime'" > "$LOCAL_LOG/pbs_resources.txt" 2>/dev/null; }
retry pbsrecord || true
test -f "$LOCAL_LOG/score.yaml" || { echo "no score.yaml returned" >&2; exit 1; }
