# Allen–Cahn specialized PINN completion

The three original selected final fits are `final-4` for seed 2026110401,
`final-5` for 2026110411 and `final-0` for 2026110421. They finished
3,184, 3,328 and 3,345 Adam updates, respectively, and were stopped by time
in L-BFGS. The continuation restores the original float64 model from
`last_complete.pt` and replays its batch hash and loss. L-BFGS starts
with fresh memory on that first continuation. Subsequent PBS segments
restore the actual optimizer state.

L-BFGS uses the original objective and line search, and stops after
50 unchanged parameter updates or a best-loss improvement of at most
1e-4 relative over 200 updates. The lowest training loss selects the
state. Only the post-hoc scorer opens the 262-time, 384-square trajectory
reference with the original 1e-12 regularizer.

```bash
python continue_fit.py --source /path/to/original/final-4 --out /path/to/ac/run1
python score.py --reference /path/to/etdrk4-n384.npz \
  --runs /path/to/ac/run1 /path/to/ac/run2 /path/to/ac/run3 --output score.json
```

The original states, history and fit receipts are under
`<scratch>/pinn-e2e-20261113/ac-e2e/runs/` on the PBS cluster.
New histories and endpoint receipts are `history.jsonl` and `result.json`
under `<scratch>/ac/run{1,2,3}/`.

## Completed fits

| Original selected fit | Added L-BFGS updates | Matched 3.5 h field error | Completed field error | Added training CPU-h |
| --- | ---: | ---: | ---: | ---: |
| Run 1, `final-4` | 37,394 | 0.08185% | 0.08680% | 17.35 |
| Run 2, `final-5` | 40,257 | 0.11551% | 0.03931% | 19.62 |
| Run 3, `final-0` | 24,865 | 0.05572% | 0.08224% | 15.56 |
| Median | | 0.08185% | 0.08224% | |

All three fits stopped at the 200-update relative training-loss plateau after
one PBS walltime continuation each. Each finished with a lower training loss.
Full-trajectory field error fell in run 2 and rose in runs 1 and 3. Both median
errors round to 0.082%. The 14-scalar formula gives 0.79814% on the same
reference bank.

[The results](results.json) give the exact metrics and compute receipts. The extra
training total was 52.53 CPU-h. Scoring all three took another 0.12 CPU-h. The
complete per-time scores remain in
`<scratch>/ac/score.json` alongside the three fit histories.
