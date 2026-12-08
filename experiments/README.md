# Manuscript constructions and comparisons

These directories supply saved mathematical constructions, numerical controls
and assessment recipes for the current ASYS manuscript. They complement the
fresh search setups in `configs/eve/`. A new stochastic search is not expected
to return the same programs or sequence of revisions.

## Saved constructions

The links below open the original mathematical source and fitted states.
Each study's README explains the representation and how to assess it.

| Study | Construction files |
| --- | --- |
| [gCLM](gclm/) | [Selected H3 expression and state](gclm/selected/); [other ASYS outcomes and SIGS/FEX comparisons](gclm/cohort/) |
| [Transient Fujita](fujita/) | [Local and uniform response formulas, with fitted states](fujita/selected/) |
| [Periodic NLS](nonlinear_schrodinger/) | [Prescribed response construction](nonlinear_schrodinger/model.py) and [settings](nonlinear_schrodinger/config.json); no fitted state is needed |
| [Allen–Cahn](allen_cahn/) | [Original 14- and 12-scalar formulas and states](allen_cahn/selected/) |
| [Keller–Segel](keller_segel/) | [Gaussian, unchanged-family continuation, reweighted, L4 and L4/L8 fields and states](keller_segel/selected/) |
| [Waiting profile](waiting_profile/) | [Expression](waiting_profile/model.py) and [18-coefficient state](waiting_profile/state_dict.pt) |
| [Stationary Fujita](fujita_stationary/) | [Expression](fujita_stationary/model.py), [38-coefficient state](fujita_stationary/state_dict.pt) and [printed coefficients](fujita_stationary/coefficients.json) |
| [Graveleau](graveleau/) | [Full 24-scalar pressure construction and state](graveleau/selected/) |
| [Hamilton–Jacobi](hj_inverse/) | [Polynomial](hj_inverse/polynomial/) and [exponential](hj_inverse/exponential/) time-basis sources and fitted states |

## Comparisons and supporting studies

The `neural/` directories contain the manuscript's PINN baselines: the code
that tuned and fitted them, and frozen states for the matched-time runs
(`gclm/neural/`, `fujita/neural/strong/`, `allen_cahn/neural/`), the GPU
Fujita runs (`fujita/neural/strong_gpu/`), and the standard jaxpi runs
(`*/neural/standard_pinn/`). The extended continuation checks
(`fujita/neural/baseline_completion/`, `allen_cahn/neural/baseline_completion/`,
`../baseline/gclm/completion_audit/`) and the offline agent-driven gCLM
comparison (`gclm/ablation/`) include code, configurations, per-run ledgers,
and post-hoc readouts. For Fujita, `fujita/neural/standard/` is an earlier
record that the paper does not report. The comparison models are assessed
alongside the saved expressions and are not inputs to new ASYS searches.

| Comparison | Included artifacts |
| --- | --- |
| [gCLM PINN baseline](gclm/neural/) | Three end-to-end runs (1,139–12,674 fitted scalars), with [driver and model](../baseline/gclm/pinn/); [assessment commands](gclm/README.md#end-to-end-pinn-baseline) |
| [Agent-driven gCLM comparison](gclm/ablation/) | Offline three-seed comparison (ASYS vs. SIGS/FEX under the same loop), locks, and per-rollout ledgers |
| [gCLM FEX completion audit](../baseline/gclm/completion_audit/) | Terminal-completion and budget-sensitivity audit for the agent-driven SIGS/FEX winners |
| [Fujita PINN baseline (CPU)](fujita/neural/strong/) | The paper's specialized Fujita PINN (causal weighting, adaptive sampling): three matched-time CPU runs (6,371–25,027 fitted scalars) and driver; [full-CPU completion & cap audit](fujita/neural/baseline_completion/) |
| [Fujita PINN baseline (GPU)](fujita/neural/strong_gpu/) | Three A40 runs of the same specialized Fujita pipeline trained to a fixed step schedule (frozen states and readout); [assessment commands](fujita/README.md#the-same-pinn-on-a-gpu-trained-to-the-end-of-a-fixed-step-schedule) |
| [Fujita standard PINN record](fujita/neural/standard/) | Earlier end-to-end runs (3,299 fitted scalars), kept as a record and not reported in the paper; [assessment commands](fujita/README.md#record-standard-end-to-end-pinn-not-reported-in-the-paper) |
| [Allen–Cahn PINN baseline](allen_cahn/neural/) | Three matched-time end-to-end runs (12,801–21,121 fitted scalars) and their driver; [plateau continuation audit](allen_cahn/neural/baseline_completion/) |
| [Standard PINN (jaxpi) baselines](../baseline/standard_pinn/) | Uniform float32 jaxpi-recipe runs with frozen final states and readouts for [gCLM](gclm/neural/standard_pinn/), [Fujita](fujita/neural/standard_pinn/), [Allen–Cahn](allen_cahn/neural/standard_pinn/), [Keller–Segel](keller_segel/neural/standard_pinn/) and [NLS](nonlinear_schrodinger/neural/standard_pinn/) |
| [gCLM matched coordinates](gclm/matched_coordinates/) | Four fits comparing shape families and coefficient coordinates |
| [gCLM Levenberg–Marquardt refits](gclm/lm_refit/) | Twelve saved programs refitted with a second-order optimizer, with both fits' readouts |
| [gCLM tail coefficients](gclm/cohort_tail.py) | Exact tail readout of the five saved ASYS profiles |
| [gCLM literature use](gclm/LITERATURE_USE.md) | Summary of the evidence on literature use in the five searches |
| [Fujita response swaps](fujita/response_swap/) | Initial, local-fit and uniform-fit coefficients applied to both response definitions |
| [Fourth harmonic](allen_cahn/fourth_harmonic/) | All PDE/curvature cases, contours, source and refinement readout |
| [Single-session controls](single_session/) | All six fitted gCLM/Fujita outputs |
| [Waiting-profile derivation](waiting_profile/derivation/) | Exact logarithmic recurrence and high-precision checks |

## Assessment

Each study README identifies its model/state, metric, units and commands.
`expected.json` files contain saved measurements, not tolerances that a new
search must meet. Reference generators use the existing scientific solvers;
their large field banks are generated separately. These commands assess the
specified states without refitting.

Use the repository environment (`uv sync`; `uv sync --extra baseline` for the
high-precision tail derivations). Run commands from the repository root.
Outputs go to paths supplied on the command line. Check the delivered files
with `sha256sum -c experiments/SHA256SUMS`. Source origins and portability
changes are summarized in [SOURCES.md](SOURCES.md).

Archived run records use placeholders such as `<scratch>`, `<job-tmp>`,
`<pbs-server>` and `<compute-node-a>` for site-specific provenance. Use
the saved state directories and reference paths in the commands below each
study's description.

Cluster CPU computations ran on dual-socket nodes with Intel Xeon Platinum
8452Y (2 × 36 cores) or Intel Xeon Gold 6438N (2 × 32 cores) processors and
512 GB of memory; GPU computations used NVIDIA A40 GPUs hosted on 8452Y nodes.

The saved states support assessment of the manuscript's constructions. They
remain separate from fresh worker tasks and their reusable initializations.
