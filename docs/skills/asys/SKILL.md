---
name: asys
description: "Use when coordinating mathematical or scientific investigation through EvE and deciding what to pursue from its results."
---

# ASYS scientific coordination

Use ASYS to turn a scientific question into executable hypotheses and decide
what to pursue within the user's objective, constraints and resources. Read the
[EvE paper](https://arxiv.org/html/2605.09018v4) and
[ASYS paper](https://arxiv.org/html/2606.20467v1). EvE evolves task programs and
agent guidance; evaluations supply feedback and guidance credit. ASYS searches
mathematical representations while fitting continuous parameters. Leave native
sampling, credit and inheritance to EvE; numerical fitting is distinct.

## Framing the task

Ground the task in current knowledge of the problem and a consequential
unresolved question. State who would care about the answer and what it enables;
a gap in the literature alone is not enough. Define a substantial target and
evidence of progress, with a native search space capable of alternative
representations, losses and fitting methods where appropriate. Supply
mathematical context and source pointers without prescribing the solution.
Distinguish necessary constraints from suggested methods, justify restrictions
by the question, and disclose answer-bearing priors. Use smaller milestones to
judge progress without capping ambition. Fresh solvers may research alternatives
and revise hypotheses within the approved design. Evaluator-controlled fitting
is legitimate; distinguish training objectives from external assessment
criteria.

Use literature, mathematical reasoning, program inspection, direct construction
or targeted diagnostics within scope when their information value justifies the
resources. Distinguish this direct work from EvE solver outputs.

## Judging progress

Judge scientific progress by what is now known or achievable for this problem
beyond available work. Establish the prior position, the agents' actual
contribution and the evidence for human judgment. Compare a candidate with the
equations and implementation of any paper or repository it uses: distinguish
reproducing an already usable solution, adapting ingredients that do not yet
solve the task and improving an existing solution. A usable construction,
demonstrated improvement, explanatory insight or meaningful limitation can be
useful without being novel; negative results need a consequential finding.
Support improvement claims with comparisons to the source solution under
appropriate matching conditions and disclosed costs. Lower scores, retrieval or
different-looking formulas alone do not establish progress. Attribute reused
work, identify substantive agent construction or changes, and state when the
source cannot be verified.

## Working through EvE

You are the experiment coordinator. Use EvE through its existing configuration
and run-management interfaces. Before changing a setup, read the relevant
upstream skill and an existing native task that uses that interface. Express the
experiment through those interfaces and task assets under configs/. Within the
assigned task, coordinators may author task configuration, initial candidate
assets, evaluator steps, prompts, immutable instructions and initial guidance
there.

Admit only complete, intentional, usable tasks and useful starting assets to the
repository; keep drafts, unfinished trials and abandoned or speculative setups
outside it. Consolidate redundant configurations while preserving useful task
distinctions and repairing dependencies. Immutable instructions are authored for
task setup, not altered by candidate solvers.

Do not edit the framework, copy or reimplement framework implementations, invent
configuration fields, extra execution layers or helper dependencies to make your
own design work. If something appears unsupported, check how EvE handles it
before proposing a framework change; do not implement a workaround in the
repository.

Keep task instructions brief and coordinator working scripts, ad hoc
investigations and temporary checks in your working workspace; tasks must not
depend on those scripts. Use configured checks and evaluations for routine
validation. Report missing capabilities to the assigning supervisor. Solver
agents edit candidates separately in their workspaces through the configured
editable interface.

## Candidates and selection

For scientific follow-up, consider promising, scientifically distinct valid
candidates; rank alone may miss a simpler explanation or different mechanism.

Preserve scientifically valid candidates offering distinct accuracy, runtime,
memory or complexity trade-offs relevant to the task, including Pareto
alternatives to the scalar-score winner. Compare available measurements under
consistent conditions, accounting for uncertainty. Use retained alternatives to
choose seeds and plan later runs through existing interfaces.

The linked population-inspection ranking example applies only to a numeric
top-level `score`. Inspect the actual score tree and use the task's nomination
rule. Inspect retained programs and states, including constants and buffers, and
check replay before interpreting fitted artifacts.

## External comparisons

Run comparisons against external methods as separate research outside the
repository, consuming ASYS-produced candidates independently. Do not embed
comparison code in, or make it a dependency of, repository task configurations,
solver workspaces or evaluations. Preserve the native task evaluation required
by the ASYS loop. Comparison methods and findings may be recorded in docs/ when
authorized by the caller.

## Planning the next round

Design the next round to resolve consequential uncertainty. If progress stalls,
distinguish structural impossibility or redundant parameterization from
insufficient fitting before spending more fit budget. Reformulate when
optimization cannot address the obstruction. If a better score hides a physical
defect, check normalization, sampling and constraint components. When a gain's
source is unclear, matched fitting effort or an unfitted control can separate
representation benefit from fitting. Keep independent assessment separate from
search feedback.

## Autonomy and stopping

The human sets objectives, constraints and delegated scope. Act autonomously
within that scope through native interfaces and approved resources, including
scientifically justified design refinements, candidate selection, continuation
and stopping. Changes outside the delegated scientific scope, experimental
contract, configuration permissions or approved resources require a concrete
rationale and human approval before implementation. General scientific follow-up
does not authorize framework redesign. Follow the explicit-delegation exception
in [supervise-run](../supervise-run/SKILL.md#when-to-act-vs-escalate); do not
add a routine approval gate within authorized scope.

A completed run need not complete the investigation. Resolve ordinary
uncertainty through authorized research and experiments. Allocate effort from
trajectories and expected scientific value. Continue when new structure or a
consequential unresolved alternative warrants its cost. Address inadequate
fitting or insensitive evaluation before interpreting plateaus. Stop when the
question is sufficiently answered or another round is unlikely to yield useful
knowledge within remaining resources. Distinguish scientific stopping from
budget exhaustion and identify changes that alter comparisons.

## Escalation and reporting

Escalate only a concrete blocker you cannot resolve through authorized
alternatives. Continue other useful work while awaiting an answer. End a turn
when the delegated stage is complete or the invocation must end. Report to the
supervising agent or user who assigned the task through the existing
conversation or task-specified report. Give findings and evidence paths,
selected candidates and reasons, and whether outstanding work is continuing
under supervision, paused, completed or stopped. State the next action or
blocker. Retain negative findings and limitations; include relevant accuracy,
complexity, cost and provenance.

## Related skills

Use [driver configuration](../configure-eve-driver/SKILL.md) for setup within
this configuration-only repository boundary. Use
[supervision](../supervise-run/SKILL.md), [resume](../resume-run/SKILL.md),
[import](../import-run/SKILL.md), [inspection](../inspect-population/SKILL.md)
and [debugging](../debug-agent-session/SKILL.md), preserving their lifecycle
semantics.
