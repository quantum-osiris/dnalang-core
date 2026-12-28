# Runtime semantics of rule and regulator genes

Status: normative for `RuleSet` and `RegulatoryGraph` (the lowering targets of rule and
regulator genes). The executable form is `dnalang/semantics.py`; `dnalang simulate` runs it.
A runtime conforms when it produces the same trace for the same graph, metric snapshots and
step budget.

These rules are written down from the behaviour of the one existing consumer,
`organism_sim` (`grn.GRN.step` and `lcs.RuleEngine.step` at commit `3444495`). They describe
that behaviour, with one deliberate change: a trigger whose metric is missing no longer fires
(S7). Where the behaviour is a choice someone might not
expect, it is listed under "Pinned edge cases" so it is visible and tested.

## What stays with the runtime

The language does not define how metrics are computed, what an `adjust` parameter does
(`organism_sim`: `inject`, `explore`, `cusum_reset`, `compact`), what `send`, `sever` and
`route` do to a network, which matching rule a learner selects, covering, credit assignment
or rule discovery. The reference interpreter records the effects an action requests and
applies exactly one itself: emitted signals go on the board (G7).

## Rule genes (`RuleSet`)

- **R1 match set.** For a register of the rule set's width over `0`/`1`, the match set is
  every rule whose condition matches it position by position (`#` matches either bit), in
  declaration order. A register of another width, or with any other character, is an error.
- **R2 execution.** A selected rule's action runs in a fresh context with the register and
  the last symbol (`(reg I)` and `(last)` read them), under the step budget (default 64).
  If the action fails (budget exceeded, a missing operand, any runtime error) it has **no
  effects at all**, including effects requested before the failure.
- Selection among matching rules is the runtime's (an LCS uses prediction, fitness and
  exploration). The reference provides `match_set` and `execute_rule`, not a selector.

## Regulator genes (`RegulatoryGraph`)

State between ticks: the **board** (a set of names, empty before tick 1) and the set of
genes **expressed last tick** (empty before tick 1). Ticks are numbered from 1.

- **G1 snapshot.** Each tick takes one metric snapshot (name → finite number) before any
  gene runs. Every trigger and action in the tick sees the same snapshot. A metric the
  snapshot does not contain satisfies no `when` trigger, and reads as `0` in an action's
  `(var ...)`; `on_error` reads the metric `last_error`, and its absence means no error.
- **G2 order.** Genes are visited in the graph's `order`, the topological order of
  `dependencies` computed by lowering (dependencies first, ties in declaration order).
- **G3 trigger.** A gene's trigger is evaluated against the tick number, the snapshot, the
  board from the *previous* tick and the genes expressed in the previous tick:
  `on_genesis` on tick 1; `continuous` always; `on_error` when `last_error >= 1`;
  `after G` when `G` was expressed in the previous tick; `on_signal s` when `s` is on the
  previous tick's board; `when m op v` when `m` is in the snapshot and the comparison holds.
  A `when` trigger that could not be decided is recorded under `denied` with a reason code.
- **G4 dependencies.** A gene whose trigger fired is expressed only if every dependency `d`
  is on the previous tick's board or was already expressed earlier in this tick. Otherwise
  it is *blocked* (recorded, no effects).
- **G5 expression.** An expressed gene puts its own id and its declared `outputs` on the
  next board.
- **G6 action.** Its action then runs in a fresh context whose variables are the snapshot
  (`(var cusum)` reads the metric), with an empty register and no last symbol, under the
  step budget. A failing action has no effects (as R2); the gene still counts as expressed
  and G5 still applies.
- **G7 emits.** Each symbol the action emits goes on the next board. Other effects are
  recorded in the trace for the runtime.
- **G8 end of tick.** The next board *replaces* the board (signals last one tick), and this
  tick's expressed genes become "expressed last tick".

## Pinned edge cases

| # | case | behaviour | where |
|---|---|---|---|
| S1 | signal visibility | `on_signal s` sees only the previous tick's board, so a signal emitted this tick fires a listener next tick | G3 |
| S2 | dependency visibility | a dependency is satisfied by the previous board *or* by expression earlier this tick, unlike `on_signal` | G4 |
| S3 | one namespace | gene ids and signal names share the board, so a gene that emits `G0` satisfies a dependency on gene `G0` | G5, G7 |
| S4 | failing regulator | still expressed: its id and declared outputs reach the board, its emits and other effects do not | G6 |
| S5 | failing rule | no effects at all | R2 |
| S6 | signal lifetime | one tick; nothing persists unless re-emitted | G8 |
| S7 | missing metric | a `when` trigger does not fire, and the trace records `METRIC_ABSENT`; an action reads `0`. Up to 0.4.0 triggers read `0.0` too, so `when x < 1` fired on no data | G1, G3 |
| S8 | non-finite `adjust` delta | the reference treats the action as failed, because a trace is canonical JSON; `organism_sim` does not check the delta | G6 |
| S9 | signal case | up to 0.4 the trigger parser lower-cases the whole trigger, so `on_signal Sig` listens for `sig` while emitted symbols and `outputs` keep their case: a mixed-case signal never fires a listener. Under `lang dna 0.5` signal names and gene ids keep their case (the graph carries `case_sensitive_names: true`) | G3 |

S9 is fixed only under `lang dna 0.5`, so 0.4 organisms fire exactly as before. `organism_sim`
(commit `3444495`) parses triggers itself with the default, case-folding parser, so it does
not yet honour 0.5 names: a 0.5 organism that relies on a mixed-case signal behaves differently
there until `organism_sim` passes `fold_case=False` for graphs marked `case_sensitive_names`. S8 is the one place where the reference is stricter than `organism_sim`. The local
differential below never generates such an action.

## Trace format

`run_regulation` returns a `Trace`; `to_json()` is canonical (sorted keys, no whitespace, no
NaN or infinity) and `sha256()` hashes it. The schema is `dnalang.regulation_trace.v1`, or `.v2` when some
trigger was denied for a missing metric: v2 is v1 plus a `denied` map in those ticks. A run in which no
trigger lacked its metric means the same under both rules and has the same v1 trace and hash as before.
To replay a trace made up to 0.4.0 in which one did, pass `missing_metrics="zero"` (`--missing-metrics zero`). Each tick records its snapshot, the genes whose
trigger fired, the genes blocked by G4, the genes expressed, the resulting board (sorted),
each expressed gene's effects (`emits`, `sends`, `severs`, `routes`, `adjusts`) and the
error text of any failing action. Action variables are scratch and are not recorded. The
trace carries the graph's sha256, so a trace cites the compiled organism it ran.

```
dnalang simulate FILE --metrics series.json [--ticks N] [--step-budget N] [--missing-metrics deny|zero]
```

`series.json` is a JSON list with one `{metric: number}` object per tick.

## Evidence

- Unit and golden tests: `tests/test_semantics.py`, fixture
  `tests/fixtures/regulation_trace/sender.json`.
- Differential against `organism_sim`: a seeded comparison of `run_regulation` with
  `GRN.step` (agent stubbed, metrics injected, runtime `adjust` effects disabled) agreed on
  the expression order, the genes expressed each tick and the board on all 8,000 random
  graphs (seeds 0 and 1). The 3,000 seed-0 cases alone covered 19,358 ticks, 19,768
  expressions, 6,819 blocked genes and 3,793 failing actions. It ran locally, not in CI, because
  `organism_sim` is not a dependency of this package; `tests/test_semantics.py` holds the
  same check as a test that is skipped when `organism_sim` is not importable.
- The rule half (R1, R2) is checked against `organism_sim` by reading `lcs.RuleEngine.match`
  and `step`, not by a differential run.
