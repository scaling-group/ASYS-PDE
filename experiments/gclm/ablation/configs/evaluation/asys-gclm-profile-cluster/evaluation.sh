#!/usr/bin/env bash
# Same command and 1500 s cap as configs/eve/evaluation/asys-gclm-profile, on the PBS cluster.
set -euo pipefail
mkdir -p "${EVE_EVAL_LOG_ROOT:?}"
printf '%s\n' '{"score":-1000000000.0,"physics":-1000000000.0,"normalization":-1000000000.0,"refinement":-1000000000.0,"summary":"evaluation interrupted"}' > "$EVE_EVAL_LOG_ROOT/score.yaml"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
exec "$REPO/scripts/ablation/cluster_eval.sh" asys 00:45:00 1500 \
  'python $SOLVER/asys_eval.py --log $LOG'
