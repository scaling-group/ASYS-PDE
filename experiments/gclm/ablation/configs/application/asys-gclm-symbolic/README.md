# Real-line gCLM similarity profile: SIGS/FEX configuration

Configure a symbolic-regression search (SIGS or FEX) that constructs an
explicit, differentiable odd positive profile for the real-line gCLM
similarity equation at a=.25:

    f + beta*y*f_y + a*lambda*V*f_y - lambda*g*f = 0
    g = -H_R[f], V'=g, V(0)=0, lambda=(1+beta)/(1-a).

The canonical gauges are f(0)=0, f'(0)=g(0)=1, beta>0. Seek a decaying,
positive-half-line profile with finite weighted normalization moment. This is
one parameter value, not a periodic trajectory or across-a family. Known
mathematical symmetries, Hilbert identities, compactification and the leading
power envelope with an adjustable beta are supplied priors, not discoveries.

Only `solver_config.yaml` is editable. It is not a program: it names the
solver and the inputs the solver is given (its operator set, depth or slot
count, the compactified coordinate its expression is written in, the initial
exponent, the seed and the search allowance). The solver itself proposes and
fits the expression. The allowed fields and their limits are in
`FEEDABLE.md` and `budget.json`; anything else is rejected before the search
starts and scores as a failure. You may not write a correction expression,
atom, tree or action sequence anywhere.

Every candidate profile has the form

    h(x) = x * (1+x^2)^(-(1+1/beta)/2) * exp(E(s(x)) - E(s(0)))

where s is your coordinate (a fixed function of q = x^2 and beta, equal to 1 at
the origin and decreasing to 0) and E is the expression the solver finds.
FEX writes E as a depth-d tree in z = 1 - 2s with unary nodes a*op(.)+b;
SIGS writes E as a sum of `slots` atoms in s, drawn from its stored library
and its pretrained latent decoder. The starter uses s = 1/(1+q), as in the
ASYS starter.

Evaluation runs one cold search with your configuration: a coarse phase of
short fits within `search.coarse_seconds`, then the `search.pool` best
expressions get the protected terminal fit (20,000 Adam updates, initial lr
.01 with cosine schedule, 1200-second allowance; the last complete measured
update is retained). The search's own public selector picks one terminal
profile; protected evaluation measures A and k once and freezes
f(y)=h((A/k)*y)/A, checks replay and runs the public assessment. Public
ranking is minus the qualified score at a=.25: the logarithmic-radius mean of
(sum T_i)^2 / sum(T_i^2) over the four equation terms plus the gauge errors.
This fitter, assessment and score are identical to those of the ASYS gCLM
evaluator. No reference beta or reference fields enter the search or the
score.

Each candidate's public log (`logs/evaluate/`) contains `summary.md` (the
selected expression, its beta, the public assessment and the search ledger),
`search.json`, `public.json`, `spec.json` and the PBS resource record.
