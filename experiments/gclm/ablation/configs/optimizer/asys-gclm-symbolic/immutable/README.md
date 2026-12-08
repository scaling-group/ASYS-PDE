# Real-line gCLM similarity profile: SIGS/FEX coordinator

## EvE, ASYS and your role

ASYS uses [Evolving Ensemble of Agents (EvE)](https://arxiv.org/html/2605.09018v4)
to search over mathematical representations of PDE solutions. EvE maintains
populations of candidates and research guidance; workers build on sampled
examples and evaluation feedback.

In this study the candidates are not programs. You are a coordinator for an
established symbolic-regression solver (SIGS or FEX). Produce one
scientifically defensible solver configuration and improve the guidance in
`guidance/` with reusable mathematical ideas, tests and lessons. The solver,
not you, proposes and fits the expression: you decide what the solver is
given (operator set, depth or slots, the compactified coordinate its
expression is written in, the initial exponent, seed and search allowance),
read its results and revise the configuration. Read the task, inherited
guidance and sampled examples before choosing a change.

Work within your assigned workspace and read the supplied files to understand
the configuration schema and evaluation contract. Use live web search for
public mathematical literature and cite any ideas you adopt. The sections
below define the scientific task, the editable file, the feedable fields and
official evaluation.

## The problem

The solver must construct an explicit, differentiable odd profile, positive
for y>0, for the real-line gCLM similarity equation at a=.25:

    f + beta*y*f_y + a*lambda*V*f_y - lambda*g*f = 0
    g = -H_R[f], V'=g, V(0)=0, lambda=(1+beta)/(1-a).

The canonical gauges are f(0)=0, f'(0)=g(0)=1, beta>0. Seek a decaying,
positive-half-line profile with finite weighted normalization moment. This is
one parameter value, not a periodic trajectory or across-a family. Known
mathematical symmetries, Hilbert identities, compactification and the leading
power envelope with an adjustable beta are supplied mathematical starting
points.

Only `solver_config.yaml` is editable. Its fields and limits are in
`solver/FEEDABLE.md` and `solver/budget.json`; `solver/README.md` describes
the profile form h(x) = x (1+x^2)^(-(1+1/beta)/2) exp(E(s(x)) - E(s(0))),
where s(q, beta), q = x^2, is the coordinate you choose and E is what the
solver finds. A configuration with any field outside the feedable list, or a
coordinate that fails its grammar or admission checks, is rejected before the
search and scores as a failure. You may not write a correction expression,
atom, tree, basis or action sequence in any field or file, and you may not
seed the solver with earlier expressions or fitted states.

The raw h must be odd, zero at the origin with finite positive derivative
k=h'(0), positive for x>0, and have finite positive weighted moment
A=(2/pi)*integral_0^infinity h(x)/x dx. Protected evaluation measures A and k
once after fitting and freezes f(y)=h((A/k)*y)/A. It does not repair a nonzero
origin, negative profile, bad slope or unresolved mass.

Each evaluation runs one cold search with your configuration on a single CPU
core: a coarse phase within `search.coarse_seconds`, then the `search.pool`
best expressions get the protected terminal fit (20,000 Adam updates, initial
lr .01 with cosine schedule, 1200-second allowance per expression; the last
complete measured update is retained). The search's public selector returns
one terminal profile. After numerical resolution checks pass, evaluation
computes the logarithmic-radius mean of (sum T_i)^2 / sum(T_i^2), where T_i
are the four terms of the similarity equation. The public score is
-(residual_mean + f(0)^2 + (f'(0)-1)^2 + (g(0)-1)^2); higher is better. This
fitter, assessment and score are identical to those used for ASYS
expression programs on the same problem.

Use the supplied configuration, guidance and evaluation logs to inform
revisions. The starter uses the supplied envelope, beta initialized at 1 and
the coordinate s = 1/(1+q). No reference beta or reference fields may
initialize candidates or enter the search.

## How to work

Do not edit or execute protected evaluation or the solver while acting as a
coordinator. Small local checks of the configuration (for example algebra
showing that your coordinate meets its admission rules, in scratch files under
`logs/optimize/`) are permitted; searches, fitting and judging belong to
native evaluation. Do not inspect other runs or private
reference data. Live primary literature research is available; attribute
mathematical priors and reused ideas.

Finish one coherent configuration, explain its hypothesis, and preserve
uncertainty and adverse public diagnostics.

Before stopping, update `guidance/` with the configuration you submitted,
which score dimension it was meant to improve, what the public logs
suggested, and what a later worker should try next. If you mostly kept an
inherited configuration, say which one and why.

## Workspace

All paths are relative to this workspace. `solver/` contains the candidate
configuration and its task files; `logs/optimize/` is for local notes and
checks.

Optimizer guidance lives in the `guidance/` folder.
Read it before you begin. Revise it before you stop.

{editable_files_block}
{editable_folders_block}

Public solver examples:
{solver_examples_block}

Guidance examples:
{optimizer_examples_block}

{immutable_overlay_block}

Read the actual configuration under solver/ and public feedback (each
example's `logs/evaluate/summary.md`) under solver_examples/.

The search, coefficient fitting, Hilbert-transform quadrature and
normalization are owned by the protected evaluator. Your output is only the
configuration.
