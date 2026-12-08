# Sources and portability

The selected model definitions and serialized states retain their recovered
bytes. Assessment entry points load those states without fitting. Printed
stationary Fujita coefficients and the standalone Graveleau component derivation
accompany their full fitted constructions. `SHA256SUMS` covers the delivered
files, including sources, configurations, measurements and states.

| Material | Source |
| --- | --- |
| gCLM H3 | [Selected expression and state](gclm/selected/), recovered from development commit `b4853df536511c4de65c4167e0a8c49cb54ae083` and independently matched to the original H3 packet |
| gCLM selected cohort | Selected-terminal archive below: five ASYS outcomes H1–H5 and SIGS-0/1 terminal-02/03, FEX-0/1 terminal-02/00; original sources, normalization and states |
| gCLM matched-coordinate fits | Original matched-coordinate `source/`, four `results/` arms and reference definitions from the gCLM study packet |
| Allen–Cahn 14/12-scalar formulas | `allen-cahn-frozen-official-20261031.zip`, candidates `solver_51e8e238b607` and `solver_ac866023528b` |
| Fujita local/uniform formulas | Fujita archive below: `paper300/arms/{L,U}/` |
| End-to-end PINN baselines | [gCLM](gclm/neural/), [Fujita standard record](fujita/neural/standard/) and [Allen–Cahn](allen_cahn/neural/) matched-time runs: code that ran, run records, frozen states and readouts, from development commit `1ff448cdf139c111d752082bbc05c2bc5a365dcf`; extended plateau continuation code and readouts are in [Allen–Cahn completion](allen_cahn/neural/baseline_completion/) |
| Fujita PINN baseline (the paper's) | [Driver, fitter, model, run records, frozen states and readout](fujita/neural/strong/) for the matched-time CPU runs, from development commit `130ccdee24475517bb61c5633a6bf5d37a985936`; [GPU fixed-schedule runs and frozen states](fujita/neural/strong_gpu/); full-CPU replay code, cap audit and readouts in [Fujita completion](fujita/neural/baseline_completion/) |
| Standard PINN (jaxpi) baselines | Uniform PyTorch jaxpi port ([`baseline/standard_pinn/pinn.py`](../baseline/standard_pinn/pinn.py)), training scripts, frozen final states and post-hoc readouts for [gCLM](gclm/neural/standard_pinn/), [Fujita](fujita/neural/standard_pinn/), [Allen–Cahn](allen_cahn/neural/standard_pinn/), [Keller–Segel](keller_segel/neural/standard_pinn/) and [NLS](nonlinear_schrodinger/neural/standard_pinn/) |
| Agent-driven gCLM comparison | [Configs, locks, accounting scripts, and per-rollout ledgers](gclm/ablation/) and [FEX terminal-completion / budget-sensitivity audit](../baseline/gclm/completion_audit/) |
| gCLM Levenberg–Marquardt refits | [Fitter, scorer and twelve refitted states](gclm/lm_refit/), from development commit `2822a9c0c89b612f6d89a33bce27cb7af5a75855`; the Adam states are the released H1–H5, matched-coordinate and single-session states |
| gCLM tail coefficients of Runs 1–5 | [Exact readout](gclm/cohort_tail.py) of the released H1–H5 states; no new fitting |
| gCLM literature use | [Summary](gclm/LITERATURE_USE.md) of a read-only examination of the five searches' records |
| Fujita response swaps | [Two response definitions](fujita/selected/) and [initial/local-fit/uniform-fit states](fujita/response_swap/), recovered from development commit `b4853df536511c4de65c4167e0a8c49cb54ae083` |
| NLS prescribed response | Source/config bundle below, `nls/solver_fbffd848c079/application/`; prescribed settings and assessment definitions from the NLS/stationary Fujita supplement archive |
| Keller–Segel | Original-artifact packet below: Gaussian `solver_cfc3a9238a37`, reweighted `solver_2d869f3858ea`, Laguerre-four `solver_e4da6f5b83fa`; selected-terminal archive: unchanged-family continuation `solver_86044623685f`, L4/L8 `solver_27f90b2ff9f5` and original assessment records |
| Waiting profile | Original-artifact packet: `solver_cc8cce87c7bf`, frozen evaluator, exact recurrence and high-precision asymptotic analysis |
| Stationary Fujita | Manuscript working source listing (commit `338ea467189200748ce768e5d9af2b3fc6788786`); original `solver_33c01b8f547c` state and 11,001-node residual assessment from the HJ/Graveleau/Fujita archive below; original reference generator from the original-artifact packet |
| Graveleau | HJ/Graveleau/Fujita archive: iteration-37 `solver_cff4079e5ca7`, full 24-scalar source/state, original field and contraction readouts |
| Hamilton–Jacobi | Source/config bundle, paired `solver_207f33402100` and `solver_21476c1baa1a` definitions; HJ/Graveleau/Fujita archive: exact selected states, frozen readouts, reference arrays and generation recipes |
| Single-session controls | [All six evaluated applications, states and readouts](single_session/), recovered from development commit `b4853df536511c4de65c4167e0a8c49cb54ae083` |
| Fourth-harmonic experiment | [Sources, measurements and readout](allen_cahn/fourth_harmonic/), recovered from development commit `edc2e966050b7a8d0d70953f9b1e322688ab26ad` and checked against `ac-fourth-harmonic-test-20261105.zip` |

The following hashes identify the recovered archives. They are provenance
records; the release contains the scientific files needed by each study rather
than requiring these archives at runtime.

| Archive | SHA256 |
| --- | --- |
| `allen-cahn-frozen-official-20261031.zip` | `7f5aa55dc539e70a4f39b9eb036bfd2460fb02aedd07a40c1eac874019bf0247` |
| Fujita: `fujita-neural-density-review/portable-evidence.zip` | `2c6173c147a5a3e0d36341bc2d25a64cd1eff1ca888e9d7f33f42acaae447f56` |
| `methods-recovered-20261104/source-config-bundle.zip` | `450163a66236ac324e4be6f3428b5716426e4419ebfda94bc98999763d3a2ec4` |
| `nls-stationary-fujita-supplement-evidence-20261029.zip` | `62e5a984cd73103a8249c80ad6f0e3a43af6cfaa01206b9fa1a15f2e090cd00f` |
| `asys-local-originals-20261106.zip` | `a7447fa603d67c6f2f96510667fb92d4d96dbb1bcf10cbfb0ea855ba66a993b9` |
| `ac-fourth-harmonic-test-20261105.zip` | `f0647eb9a2f45e540f908cd490a146142c90192360478409877d35d984900189` |
| `HJ-Graveleau-stationary-Fujita-originals.zip` | `1b14dbf5850fc70ae9d2b7a7b5349fc880a8c79a205b50ab247046237240f02c` |
| `gCLM-selected-terminals-KS-controls-originals.zip` | `c5c8277fcafadbd2fe2277f7c91d95075a9084e2a7a6d49ee025ba3c6ac63277` |

Portable entry points use relative source paths and explicit output paths.
Scheduler requirements and machine-specific launch records have been removed.
The PINN drivers and fitters retain their original objectives, sampling seeds,
optimizer schedules, selection rules and time accounting. The Fujita drivers
moved into `fujita/neural/standard/` and `fujita/neural/strong/`, with their
import paths adjusted. The
Allen–Cahn and Fujita PINN readouts are part of each study's `evaluate.py`,
using the same metric functions. Run records omit absolute paths, host names
and scheduler fields. The gCLM PINN runs are numbered as in the manuscript;
their seeds are in each `run.json`. The Levenberg–Marquardt programs are staged
from the released sources; the single-session programs use the shared task
evaluator, whose fitting kernel differs from their original copy only in a
docstring.

Assessment code retains each study's norm, grid and reference convention.
NumPy integration calls use `trapezoid`. Stationary Fujita's portable residual
diagnostic independently differentiates the recovered expression on its original
11,001-node residual mesh; its reference-profile comparison uses a separate
14,001-node grid. The Hamilton–Jacobi reference array belongs to researcher
assessment and is separate from worker observations. Large reference banks and
complete diffuse-field snapshots are generated separately using the supplied
scientific solvers.
