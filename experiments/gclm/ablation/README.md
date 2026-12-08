# Agent-driven gCLM comparison: coordinator + ASYS vs coordinator + SIGS/FEX

The same EvE loop, worker model and budget drive two arms on the real-line gCLM
self-similar profile at `a = 0.25`. They differ only in what a worker's candidate is:

- **ASYS arm** (`asys-gclm-ablation-asys`): the worker writes an explicit model
  (`model.py`) for the released `asys-gclm-profile` task, scored by the released ASYS
  evaluator.
- **SIGS/FEX arm** (`asys-gclm-ablation-symbolic`): the worker writes only a
  `solver_config.yaml` that configures one cold SIGS or FEX search (coordinate,
  grammar, depth, search allowance, ...). `configs/application/asys-gclm-symbolic/FEEDABLE.md`
  lists what the worker may set; `evaluator/spec.py` rejects anything outside that
  closed schema. The terminal fit, normalization, replay check and public score are
  byte-identical to the ASYS evaluator.

The candidate is scored by the PDE residual (public score) only. Reference profiles
are read after a run has ended, by `evaluator/posthoc.py`, for the errors reported
below.

## Matched settings (both arms)

| | |
| --- | --- |
| Worker driver | Claude Code, `claude-opus-5-5`, reasoning effort medium (`configs/driver/asys_claude.yaml`) |
| Loop | 6 iterations × 2 workers in parallel, one solver example and one optimizer example per worker |
| Rollout time cap | 3,600 s; at the cap the partial workspace is evaluated |
| Evaluation | one single-core cluster job per candidate (ASYS 1,500 s cap; SIGS/FEX one search with 1,800 s coarse phase + 2 terminals, 7,200 s cap) |
| Seeds | 3 per arm (`ASYS_SEED=0,1,2`) |
| Local computation | counted for both arms and capped by the same rule (below) |

## Two rounds

- **v0 (online)**: rollouts could use web search. Six runs, Nov 21.
- **v1 (offline, the reported condition)**: three locks (below) active, local CPU
  measured, same limits for both arms. Six runs, Nov 21–22.

## Locks and the local governor (v1)

1. **No web tools.** The driver runs with `web_search: disabled`; Claude Code is
   started with `WebSearch` and `WebFetch` disallowed.
2. **Workspace guard** (`locks/workspace_guard.patch`, a pre-tool hook for every
   rollout). It refuses:
   - network access in Bash or in written code (curl/wget/HTTP clients/URLs/sockets);
   - `Edit`, `Write` and `MultiEdit` outside the rollout's own workspace.
     For file reads, searches and Bash path checks, the scope is the run's
     `solver_workspaces/` directory, which allows reads of sibling rollouts
     and excludes the other arm, the repository and the reference banks.
     The hook also allows access to the rollout's own Claude session and
     background-task output;
   - name- or pattern-based process kills, and SIGSTOP/SIGCONT sent by a rollout.

   In the SIGS/FEX arm, EvE's post-rollout `application.editable.files` boundary
   check permits changes only to `solver_config.yaml`, the sole candidate file
   consumed by `evaluator/evaluate_config.py`.
3. **Local governor** (`locks/local_governor.py`). The workers' own experiments
   run on the coordinator host (Apple M4 Pro, 12 cores, 24 GB). The governor
   applies one rule to both arms:
   - every rollout process is reniced;
   - each workspace may have at most one compute process running;
   - at most `--total` run across all workspaces, oldest first;
   - the rest are held with SIGSTOP and resumed as slots free.

   A workspace with no running process is logged as *starved*. `--total` was 8 at
   the start of v1 and 4 from the third iteration on, when the shared host ran low
   on memory. To keep every rollout supplied, the seed-2 pair (both arms) was paused
   at a checkpoint and resumed with `resume_from` once another seed had finished.
   Four rollouts were interrupted by the pause; they were archived on resume and
   are not part of the runs.

Accounting:
- `accounting/local_cpu.py` samples the local CPU per workspace; the totals are
  lower bounds.
- `accounting/gov_pause.py` reports, per rollout, the seconds the governor held
  processes back and the seconds the workspace was starved.

### Limitations

Both v1 arms kept the immutable prompts' instructions about live literature
search. The driver and guard enforced the offline restriction at the tool level.
The recorded network requests were denied, including the delegated arXiv request
described in the audit below. Workers could still draw on model prior knowledge.

## Results

Best candidate of each run by public score; errors after the run against the fine
reference (relative L2 on 257 logarithmic radii from 1e-3 to 1e3, and |Δβ| against
β = 0.6845136212). Ranges are over the three seeds.

| | ASYS v0 (online) | ASYS v1 (offline) | SIGS/FEX v0 (online) | SIGS/FEX v1 (offline) |
| --- | --- | --- | --- | --- |
| Best relative L2 | 1.1e-10 – 1.7e-10 | 1.3e-10 – 4.2e-10 | 3.9e-6 – 7.9e-6 | 2.7e-6 – 7.3e-6 |
| Best \|Δβ\| | 1.3e-11 – 2.0e-11 | 8e-12 – 1.7e-11 | 3.4e-7 – 9.6e-7 | 2.3e-7 – 9.6e-7 |
| Model cost per run, list-price equivalent (USD) | 27 – 36 (94.30 total) | 28 – 35 (97.39 total) | 10 – 12 (31.54 total) | 10 – 12 (32.62 total) |
| Cluster evaluation CPU per run (h) | 2.1 – 3.4 | 2.7 – 3.8 | 12.6 – 13.2 | 13.1 – 13.4 |
| Local CPU per run (h) | not fully measured | 5.2 – 6.4 | ≈ 0 | 0.01 – 0.03 |
| Rollouts at the 3,600 s cap | 7 / 34 | 9 / 36 | 0 / 36 | 0 / 36 |
| Web tool calls per run | 3 – 6 | 0 | 3 – 5 | 0 |

The ASYS v0 time-cap denominator counts the non-starter rollout rows retained in
[`runs.json`](results/runs.json): 12 for s0, 11 for s1 and 11 for s2r. The latter
is the replacement for the original seed-2 run interrupted by a cluster hold.
The accounting lists timeouts archived on resume under
`pause_interrupted_rollouts`, outside the time-cap counts.

- **Accuracy and compute.** Offline, the ASYS arm stays about four orders of
  magnitude more accurate. Per run, it uses 2.7–3.8 h of cluster evaluation CPU
  and 5.2–6.4 h of sampled local CPU on the coordinator host, against 13.1–13.4 h
  of cluster CPU for SIGS/FEX. Its model cost is about three times higher.
- **Online vs offline.** The accuracy gap persists in v1 with web access disabled.
  The recorded v0 web calls concern the gCLM self-similarity literature and FEX
  implementation details.
- **Model cost.** Reported costs are API list-price equivalents computed from
  each rollout's native session token usage (including time-capped rollouts) at
  published per-token rates: offline ASYS totals `$97.39` (`$34.83`, `$27.92`,
  `$34.65`) against `$32.62` (`$11.36`, `$11.54`, `$9.72`) for SIGS/FEX. The
  earlier least-squares estimate for time-capped rollouts (`$84.50` for offline
  ASYS) is retained in `runs.json` as `model_cost_usd` +
  `model_cost_est_capped_usd` for reference. Cluster CPU excludes the seed
  (starter) evaluation.
- **Identical SIGS/FEX scores.** In v1, SIGS/FEX seeds 1 and 2 reached the same best
  score to all digits. Their grammars differed, but both workers fixed the FEX seed
  to 0 and both selected the same additive depth-2 tree.

Per run and per rollout:
- `results/summary.md`: the run table, plus every rollout that hit the cap, was held
  by the governor or lies on the best candidate's lineage;
- `results/runs.json`: all fields (including `list_price_cost_usd` and
  `cluster_cpu_h` / `cluster_cpu_s`);
- `accounting/summarize.py` builds the base `runs.json` and `summary.md` from
  the per-run tallies, post-hoc readouts, local-CPU and governor records, and
  rollout audit.

### Starvation, time caps and the best candidates (v1)

- From the start of per-rollout starvation logging, early in the third iteration,
  no ASYS rollout was starved. One SIGS/FEX rollout was starved for 8 s (3% of its
  wall time).
- For the 14 ASYS rollouts that ran before that point there is a proxy. The share
  of wall time not spent on local CPU has a median of 0.25, against 0.29 for the
  22 later rollouts that were known not to be starved. This shows no sign of
  starvation.
- The seconds the governor held extra processes back (typically 60–90% of an ASYS
  rollout's wall time) come from the one-process-per-workspace rule. A process of
  the workspace was running throughout.
- Nine ASYS rollouts hit the 3,600 s cap. One of them submitted an unresolved
  partial model, the only unqualified candidate in v1.
- Three of the nine lie on the lineage of their run's best candidate (traced
  through each workspace's `solver_examples`). None of the three was starved: two
  were measured at 0 s, and the third ran before logging started and was held for
  at most 319 s, under 10% of its wall time. They used the full hour while
  computing. The two capped rollouts from the higher-contention second iteration
  are outside the best candidates' lineages.

### Rollout audit (v1, every Claude Code stream including capped rollouts)

`accounting/offline_audit.py` produces `results/rollout_audit.json`, which also
covers v0 for comparison.

- **Released audit.** In v1, the JSON records zero web tool calls and four
  network-related guard denials, all in ASYS (2, 1 and 1 across seeds 0, 1 and 2).
  Its command matches show two direct arXiv API requests via curl. The
  denial counts group results by reason.
- **Transcript review.** The other two recorded denials were local diagnostic
  commands flagged as network access. A seed-0 worker also delegated a
  literature search. The Agent call returned a report from memory after a
  third arXiv curl was blocked in the child transcript, outside the released
  audit's rollout-stream glob. Together, these correspond to the manuscript's
  three refused network attempts: the two direct arXiv curl requests and the
  delegated search.
- **Prior knowledge and β.** Transcript review found a worker recalling the
  Lushnikov–Silantyev–Siegel arXiv identifier. A parent of the seed-0 best
  candidate cited the paper's complex-singularity analysis when choosing a
  representation. The review traced the precise β values to in-run computation
  or public diagnostics from earlier candidates. These are transcript
  observations. The released audit counts tool calls and denials.
- **Other refusals.** Per run, ASYS rollouts had 36–47 refusals and SIGS/FEX
  rollouts 5–7:
  - mostly "path outside the workspace", often a `/` inside a grep or sed pattern;
  - 7–18 process-kill attempts (ASYS, counts 18, 7 and 14 by seed);
  - 2–6 SIGSTOP/SIGCONT attempts (ASYS).

### Infrastructure losses (v1)

| | ASYS s0 | ASYS s1 | ASYS s2 | SIGS/FEX s0 | SIGS/FEX s1 | SIGS/FEX s2 |
| --- | --- | --- | --- | --- | --- | --- |
| Rollouts at the time cap | 2 | 4 | 3 | 0 | 0 | 0 |
| Rollouts interrupted by the pair pause (archived) | 0 | 0 | 2 | 0 | 0 | 2 |
| Unqualified candidates | 0 | 0 | 1 (capped) | 0 | 0 | 0 |
| Starved seconds (logged) | 0 | 0 | 0 | 8 | 0 | 0 |
| Cluster job holds / resubmits / failures in the runner output | 0 | 0 | 0 | 0 | 0 | 0 |

## Reproducing

From the repository root on a disposable checkout:

```bash
uv sync --python 3.13 --extra baseline
bash experiments/gclm/ablation/install.sh   # configs, evaluator, guard patch, scripts in place
git add baseline configs scripts src
git commit -m "Install gCLM ablation runtime for replay"
```

`install.sh` places the files where the runs had them:
- `configs/` → `configs/eve/`;
- `evaluator/` → `baseline/gclm/coordinated/`;
- the scripts → `scripts/ablation/`;
- the guard patch → `src/scaling_evolve/providers/agent/`.

`scripts/ablation/launch.sh` uploads the committed source tree.
`scripts/ablation/cluster_eval.sh` submits evaluations to PBS. Export
`ABLATION_HOST` as the SSH login host, `ABLATION_BASE` as an absolute path
without spaces on cluster scratch, and `ABLATION_QUEUE` as the PBS submission
queue. If the queue requires a project account, set
`ABLATION_PROJECT='<project>'` with your project ID. Provision
`envs/ablation/` and `sigs_assets/assets/` under the cluster base and use a
base with the six run labels available under `code/`.

Export `ABLATION_RUNS` as an absolute path outside the Git checkout on the
coordinator host and set the worker token. The loop below starts fresh v1 runs
with a four-process governor. The historical run used the governor schedule
and checkpoint pauses described above.

```bash
mkdir -p "$ABLATION_RUNS/posthoc" .runs/ablation
.venv/bin/python scripts/ablation/local_governor.py --runs "$ABLATION_RUNS" --log "$ABLATION_RUNS/governor.log" --per-workspace 1 --total 4 --nice 15 &
.venv/bin/python scripts/ablation/local_cpu.py --runs "$ABLATION_RUNS" --out "$ABLATION_RUNS/local_cpu.json" &

# one run per arm and seed (CLAUDE_CODE_OAUTH_TOKEN set for the worker account)
for i in 0 1 2; do
  for arm in asys symbolic; do
    label="v1-$arm-s$i"
    ASYS_SEED=$i scripts/ablation/launch.sh "$arm" "$label" \
      loop.max_iterations=6 loop.n_workers_phase2=2 loop.n_parallel_phase2=2 \
      > ".runs/ablation/$label.out" 2>&1 &
  done
done
```

After the runs finish, set `run_root`, `label` and `evals_dir` for each run.
The last path points to the run's collected cluster `evals/`. `posthoc.py`
reads the archived fixed-point banks in
[`experiments/gclm/assessment_reference/`](../assessment_reference/); see the
[gCLM README](../README.md) for how they relate to regenerated banks.

```bash
.venv/bin/python scripts/ablation/tally.py "$run_root" --json "$ABLATION_RUNS/$label.tally.json"
.venv/bin/python baseline/gclm/coordinated/posthoc.py --evals "$evals_dir" --references experiments/gclm/assessment_reference --out "$ABLATION_RUNS/posthoc/$label.json"
```

With all six completed run paths set in the Bash array `run_roots`, collect the
combined accounting.

```bash
.venv/bin/python scripts/ablation/gov_pause.py "$ABLATION_RUNS/governor.log" --json "$ABLATION_RUNS/gov_pause.json" --outs .runs/ablation/v1-*.out
.venv/bin/python scripts/ablation/offline_audit.py "${run_roots[@]}" --json "$ABLATION_RUNS/offline_audit.json"
.venv/bin/python scripts/ablation/summarize.py --runs "$ABLATION_RUNS" --outs .runs/ablation --posthoc "$ABLATION_RUNS/posthoc" \
  --labels v1-{asys,symbolic}-s{0,1,2} --md "$ABLATION_RUNS/summary.md" --json "$ABLATION_RUNS/summary.json"
```

`FEEDABLE.md` preserves the draft presented to the workers. The runtime schema
in `evaluator/spec.py` accepts SIGS `focused_rounds` as an integer from 0 to 10
and `cma_sigma` as a real number from `1e-3` to `10.0`. In
`evaluator/coordinate.py`, coordinate expressions can use `pi` and have a
200-character limit in addition to the 16-node cap. The origin q-derivative
is checked at `beta = 1.0`. The sampled value and shape checks use all seven
`CHECK_BETAS`.
