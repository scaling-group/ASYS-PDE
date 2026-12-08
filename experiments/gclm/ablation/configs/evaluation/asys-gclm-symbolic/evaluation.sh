#!/usr/bin/env bash
# One cold SIGS/FEX search for solver_config.yaml, scored by the ASYS gCLM
# public assessment (baseline/gclm/coordinated/evaluate_config.py), on the PBS cluster.
set -euo pipefail
mkdir -p "${EVE_EVAL_LOG_ROOT:?}"
printf '%s\n' '{"score":-1000000000.0,"physics":-1000000000.0,"normalization":-1000000000.0,"refinement":-1000000000.0,"summary":"evaluation interrupted"}' > "$EVE_EVAL_LOG_ROOT/score.yaml"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
exec "$REPO/scripts/ablation/cluster_eval.sh" symbolic 02:30:00 7200 \
  'python $CODE/baseline/gclm/coordinated/evaluate_config.py --config $SOLVER/solver_config.yaml --budget $SOLVER/budget.json --log $LOG --work $WORK'
