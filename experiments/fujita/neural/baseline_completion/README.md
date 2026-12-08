# Fujita float64 CPU PINN completion

The original 24 CPU final fits used time-based Adam and L-BFGS and all
ended at `training_time`. This run replays their original final seeds,
selected architecture, validation points and float64 CPU model. It uses
the explicit schedule used for the longer GPU Fujita run, with 200,000
Adam updates, cosine learning-rate decay and 16 RAR-D refreshes during
Adam. The default L-BFGS limit is 20,000 updates, with early stopping
after 50 consecutive updates leave the parameters unchanged. The original
final fits stored selected parameters without Adam moments or the complete
adaptive state, so this is a new training trajectory on the original CPU
finalists.

The production CPU replay used the early-stop condition without the
20,000-update limit. The audit compares the validation minima through
220,000 total updates with the full-trajectory minima. The stopped
checkpoints were exported with their actual update counts and the
`post_recipe_lbfgs_stop` receipt. Post-hoc scoring uses the retained
best state after residual-only reselection.

Per-step equation loss, causal epsilon and gradient-balance weights are
recorded in `history.jsonl`. Checkpoints keep optimizer, samples, counters,
best state and validation history. Use the same output directory to
continue after interruption. In each of the three original groups, pick
the smallest validation equation loss among all eight completed fits.
Only the scorer reads the reference field.

```bash
python train_cpu.py --source ../strong/states/run1/run.json \
  --finalist final-02 --out /path/to/fujita/finalists/run1/final-02
python select_finalists.py --root /path/to/fujita --output selection.json
```

Pass the three selected output directories to `../strong/score.py --runs`.
The originally selected trajectories are under `<scratch>/fujita/run{1,2,3}/`
and all remaining trajectories are under `<scratch>/fujita/finalists/` in
the PBS cluster archive.

## Recipe-cap audit

The three groups select `final-05`, `final-06` and `final-07` by the
minimum validation loss through 220,000 total updates and by the
full-trajectory minimum. All three selected states were saved inside the
recipe limit. Across all 24 fits, 21 recipe-limited best states survive
in the rolling archives. The three others (`run1/final-06`,
`run1/final-08`, `run3/final-03`) retain the corresponding validation
values and have saved best weights from after the limit.

The rolling checkpoint was written at update 220,000 for the 23 fits
that reached it and subsequently replaced. Those 23 retain the scalar
validation at that update. The final that stopped naturally after
7,197 L-BFGS updates never reached the cap. The two natural stops retain
their selected weights. The exact validation readings and PBS job
provenance are in [the cap audit](cap_audit.json).

## Post-hoc readout

| Run | Original → reselected final | Selected update | Matched → replay trajectory error | Matched → replay final-time error | Replay training CPU-h |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `final-01` → `final-05` | 201,000 | 4.014% → 2.015% | 20.84% → 10.56% | 419.62 |
| 2 | `final-02` → `final-06` | 199,000 | 5.756% → 2.302% | 23.62% → 7.39% | 486.01 |
| 3 | `final-07` → `final-07` | 176,000 | 6.586% → 1.472% | 24.00% → 3.72% | 486.55 |
| Median | | | 5.756% → 2.015% | 23.62% → 7.39% | |

The score used the same reference bank as the 3.98 h matched comparison.
The 24 replay fits consumed 1,392.19 CPU-h across 39 PBS segments. This is
actual consumption, including the L-BFGS work beyond the recipe limit.
Export and post-hoc scoring consumed another 44 and 14 CPU seconds.
[The exact readout](results.json) includes both conditions and all PBS receipts.
