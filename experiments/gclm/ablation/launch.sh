#!/usr/bin/env bash
# Launch one arm of the agent-driven gCLM comparison.
#
# usage: scripts/ablation/launch.sh <asys|symbolic> <run-label> [hydra overrides...]
# Uploads the committed source tree (git HEAD) to the PBS cluster, then starts
# the EvE coordinator locally. Each evaluation runs as a single-core PBS job
# through scripts/ablation/cluster_eval.sh.
set -euo pipefail
ARM=$1; RUN=$2; shift 2
HOST=${ABLATION_HOST:?Set ABLATION_HOST to the PBS login host}
BASE=${ABLATION_BASE:?Set ABLATION_BASE to an absolute path on the cluster}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
if ! git diff --quiet HEAD -- baseline configs scripts src; then
  echo "Commit the source before launching; the run pins git HEAD." >&2; exit 1
fi
if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ "${ABLATION_UPLOAD_ONLY:-0}" != 1 ]; then
  echo "Set CLAUDE_CODE_OAUTH_TOKEN to the account both arms run on." >&2; exit 1
fi
if [ "${ABLATION_UPLOAD_ONLY:-0}" != 1 ]; then
  : "${ABLATION_QUEUE:?Set ABLATION_QUEUE to the PBS submission queue}"
fi
COMMIT=$(git rev-parse HEAD)
CODE=$BASE/code/$RUN
ssh -o BatchMode=yes "$HOST" "test ! -e $CODE" || { echo "$CODE already exists" >&2; exit 1; }
ssh -o BatchMode=yes "$HOST" "mkdir -p $CODE"
git archive "$COMMIT" baseline configs scripts | ssh -o BatchMode=yes "$HOST" "tar -x -C $CODE"
ssh -o BatchMode=yes "$HOST" "ln -s $BASE/sigs_assets/assets $CODE/baseline/gclm/sigs_upstream/assets && echo $COMMIT > $CODE/COMMIT"
export ABLATION_RUN=$RUN
mkdir -p .runs/ablation
echo "$(date +%Y-%m-%dT%H:%M:%S%z) arm=$ARM run=$RUN commit=$COMMIT overrides=$*" >> .runs/ablation/launches.log
if [ "${ABLATION_UPLOAD_ONLY:-0}" = 1 ]; then echo "uploaded $COMMIT to $CODE"; exit 0; fi
# Run roots live outside any git checkout: Claude Code otherwise shows the
# workers this repository's status and commit log, and the workspace would sit
# beneath the other arm's code.
RUNS=${ABLATION_RUNS:-$HOME/eve-ablation-runs}
mkdir -p "$RUNS"
if git -C "$RUNS" rev-parse --git-dir >/dev/null 2>&1; then
  echo "$RUNS is inside a git checkout" >&2; exit 1
fi
# Rollout processes inherit this environment: keep their numerical libraries
# single-threaded on the shared coordinator host (local_governor.py caps how
# many of them run at once; the same limits apply to both arms).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
# Start the runner with the project interpreter directly: a worker's
# `pkill -f run.py` once matched the "run python" of `uv run python ...` and
# killed concurrent runs (workers may no longer do that, but keep the command
# line free of such strings anyway).
exec .venv/bin/python -m scaling_evolve.algorithms.eve.runner \
  --config-name="asys-gclm-ablation-$ARM" label="$RUN" \
  "run_root=$RUNS/\${application.name}/\${run_id}" "$@"
