# SIGS/FEX terminal completion audit

`ablation.json` records the stop, updates and final-fifth progress of
the two terminal fits for every finished symbolic evaluation recovered
from the PBS cluster. The official set consists of the 72 workspaces identified
by the release and one original seed evaluation in each of the six
runs. The remaining 14 recovery records are retained for provenance.

All 78 official evaluations used FEX. In v0, 39 of 78 terminal fits
stopped at the time cap. In v1, 51 of 78 did. The three reported v1
winners reached 13,134, 20,000 and 20,000 updates. All 78 coarse searches
hit their planned allowance, with 14 improving their best coarse loss
in the last quarter. That allowance and the two-terminal pool define
the original matched-budget condition.

The completion condition replays every time-limited official terminal
from its own original coarse state using the archived objective and
20,000-update Adam schedule. Candidates that already reached the schedule
end retain their original state. Independent public residuals select
the terminal and the run winner before reference error is computed.

The audit sources are `<scratch>/ablation/runs/{v0,v1}-symbolic-s*/evals/`.
Terminal replays store `checkpoint.pt`, `history.jsonl` and `result.json`
under `<scratch>/fex-terminal/`. For scripts that read these receipts,
pass `--archive-root` for `<scratch>`. The root can contain links to the
original folders at `ablation/runs/` and `fex-terminal/`. If those folders
contain job directories with their original PBS server suffix, pass that
suffix without the leading dot via `--pbs-server`.

## Original tail-capable cohort

The four published runs were recovered from the PBS cluster archive of
`gclm-corrective-20261017`. Their terminal states and scheduler provenance
are summarized in `cohort.json`. All 16 fits reached 20,000 updates with
`stage_limits`, in 417–947 seconds per fit. SIGS used all 100 configured
CMA generations in each seed and FEX used all 500 configured batches in
each seed. The enclosing time limits did not terminate those searches.
Each selected formula's SHA-256 matches the corresponding source record
in `experiments/gclm/cohort/source.json`. The published reference
errors of 0.0119% and 0.00851% correspond to completed schedules.

## Extended coarse-search sensitivity

`sensitivity_manifest.json` locks three configurations per original
ablation run by the archived matched public score. The rank-3 tie in
`v0-symbolic-s1` follows release ledger order. Each entry binds the
original worker specification and YAML by SHA-256. Of the 18 distinct
FEX configurations, 17 have solver seed 0, and `v1-symbolic-s1` rank 3
has solver seed 1.

Run each configuration cold with the original controller, proposal
fitter and solver seed. The coarse search receives 7,200 seconds and
retains four candidates. Each candidate runs 20,000 terminal Adam
updates. The coarse stage checkpoints its controller, optimizer, RNG
and pool at each batch boundary. The terminal stage checkpoints its
optimizer every 100 accepted updates. Both retain complete committed
histories across PBS walltime segments.

```bash
python fex_sensitivity.py --manifest sensitivity_manifest.json \
  --code /path/to/archived/ablation/code/v1-symbolic-s0 \
  --archive-root /path/to/staged/archive \
  --root /path/to/fex-sensitivity case v1-symbolic-s0-r1
```

The archived runs are under `<scratch>/fex-sensitivity/`.
Each case's `attempts.jsonl` records proposal fits and `controller.jsonl`
records controller updates. Four `terminal/terminal-NN/history.jsonl`
files record terminal loss and β. The final comparison uses the common
assessor's PDE residual RMS and the original reference readout, after
the residual-based winners have been selected. It gives the matched
budget, completed terminal and extended coarse-search results side by
side for all six runs. This is a sensitivity comparison of the 18
prespecified configurations.

The PBS cluster smoke and production jobs entered the free CPU queue after
the completed-terminal post-hoc gate. Admission accounts for PBS CPU
consumed plus active segment reservations against 100 CPU-hours.

For a new PBS submission, set `BL_CASE` to the case key, `smoke`, or
`report`. Pass `FEX_ARCHIVE_ROOT`, `FEX_CODE_ROOT` and `FEX_OUTPUT_ROOT`
in the job environment, and set `FEX_DEPLOY_DIR` if the runner and manifest
are outside the submission directory. `FEX_PYTHON` and `FEX_PBS_SERVER`
can select the Python executable and archived PBS job suffix. For `report`,
set `FEX_TERMINAL_COMPLETED` to the completed-terminal selection JSON and
`FEX_REFERENCES` to the gCLM reference-bank directory containing `fine/`.

## Completed-terminal results

All 90 interrupted terminal fits reached 20,000 Adam updates in 12 PBS
batches. Each replay reproduced its archived loss at the original cutoff
update exactly. The batches used 31.52 CPU-h, and the two-level public-score
reselection and reference readout in job `1624207` used 0.058 CPU-h.

| Run | Matched public loss | Completed public loss | Matched relative profile L² error | Completed relative profile L² error |
| --- | ---: | ---: | ---: | ---: |
| v0-s0 | 8.235e-11 | 8.165e-11 | 0.00078595% | 0.00070724% |
| v0-s1 | 3.652e-12 | 3.652e-12 | 0.00072611% | 0.00072509% |
| v0-s2 | 3.604e-12 | 3.580e-12 | 0.00038732% | 0.00038404% |
| v1-s0 | 1.910e-12 | 1.258e-12 | 0.00027174% | 0.00037734% |
| v1-s1 | 3.655e-12 | 3.655e-12 | 0.00072530% | 0.00072530% |
| v1-s2 | 3.655e-12 | 3.655e-12 | 0.00072530% | 0.00072530% |

Public loss is the negative of the selection score. In v1-s0 the winner
changed and public loss decreased by 34.1%, while the reference profile
error increased by 38.9%. The v1-s1 winner workspace changed under an exact
public-score tie, with identical reported profile and β errors. The other
four run winners stayed the same. [The exact scores and receipts](terminal_completion.json)
retain all 78 candidate selections and link the 90 replay endpoints.

## Extended coarse-search results

All 18 configurations reached the 7,200 s coarse allowance with four
retained states each, and all 72 terminal fits reached 20,000 updates.
The implementations reserve the next proposal's full time allowance
before starting it, giving observed coarse elapsed times of
7,170.04–7,171.61 s. The 18 fits used 56.15 PBS CPU-h. Including the
smoke and post-hoc scorer gives 56.17 CPU-h, all on the free serial queue.

Each table cell lists the winning configuration's common PDE residual
RMS and its post-hoc relative profile L² error. The final column gives
the extended winner's rank in the original matched condition and the
actual PBS CPU time for all three extended runs in that row.

| Run | Matched budget | Completed terminal | Extended coarse search | Extended winner's matched rank | Extended CPU-h |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0-s0 | 9.0745e-6 / 0.00078595% | 9.0360e-6 / 0.00070724% | 3.1565e-6 / 0.00051741% | 2 | 10.093 |
| v0-s1 | 1.9111e-6 / 0.00072611% | 1.9109e-6 / 0.00072509% | 2.0468e-6 / 0.00067787% | 2 | 8.933 |
| v0-s2 | 1.8985e-6 / 0.00038732% | 1.8920e-6 / 0.00038404% | 5.9831e-6 / 0.00188200% | 1 | 8.646 |
| v1-s0 | 1.3821e-6 / 0.00027174% | 1.1217e-6 / 0.00037734% | 1.1217e-6 / 0.00037734% | 2 | 10.188 |
| v1-s1 | 1.9118e-6 / 0.00072530% | 1.9118e-6 / 0.00072530% | 9.6876e-7 / 0.00041044% | 3 | 8.829 |
| v1-s2 | 1.9118e-6 / 0.00072530% | 1.9118e-6 / 0.00072530% | 3.2090e-6 / 0.00095456% | 1 | 9.457 |

Relative to terminal completion, the extended search lowered residual
RMS in v0-s0 and v1-s1, raised it in v0-s1, v0-s2 and v1-s2, and gave the
exact same readout in v1-s0. The winning configuration changed in four
of six runs relative to matched and in three relative to terminal
completion. These are sensitivity results for the three configurations
chosen in advance per run. The original matched comparison retains
its original budgets and candidate set.

[Scores and receipts](sensitivity_results.json) record all three
conditions, absolute β errors, the winning workspaces, all 72 terminal
stops, and per-configuration PBS accounting. The full archived report includes
the full assessments. Job `1632641` produced that report using the
same post-hoc reference as the matched and completed conditions.
