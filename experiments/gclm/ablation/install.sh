#!/usr/bin/env bash
# Put the ablation files where the EvE runner and the evaluation steps expect them,
# and apply the rollout guard. Run once from the repository root on a clean checkout.
#   configs/        -> configs/eve/
#   evaluator/      -> baseline/gclm/coordinated/  (cluster_eval.sh -> scripts/ablation/cluster_eval.sh)
#   locks/, accounting/, launch.sh -> scripts/ablation/
#   locks/workspace_guard.patch    -> applied to src/scaling_evolve/providers/agent/
set -euo pipefail
HERE=experiments/gclm/ablation
[ -d "$HERE" ] || { echo "run from the repository root" >&2; exit 1; }
git apply "$HERE/locks/workspace_guard.patch"
(cd "$HERE/configs" && find . -type f) | while read -r f; do
  mkdir -p "configs/eve/$(dirname "$f")"; cp "$HERE/configs/$f" "configs/eve/$f"
done
mkdir -p baseline/gclm/coordinated/sigs_shadow scripts/ablation
for f in coarse_budget coordinate evaluate_config fex_arm posthoc sigs_arm spec; do
  cp "$HERE/evaluator/$f.py" baseline/gclm/coordinated/
done
cp "$HERE"/evaluator/sigs_shadow/*.py baseline/gclm/coordinated/sigs_shadow/
cp "$HERE/evaluator/cluster_eval.sh" scripts/ablation/cluster_eval.sh
cp "$HERE/locks/local_governor.py" "$HERE"/accounting/*.py "$HERE/launch.sh" scripts/ablation/
echo "installed; see $HERE/README.md for the run commands"
