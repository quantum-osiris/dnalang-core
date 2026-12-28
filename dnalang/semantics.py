"""Reference semantics for rule and regulator genes.

The language lowers rule genes to a ``RuleSet`` and regulator genes to a
``RegulatoryGraph`` (``rules_ir``). This module fixes what those targets *mean*, as a
small deterministic reference interpreter with no runtime dependencies. It is the
executable form of the rules in ``docs/SEMANTICS.md``; a runtime (for example
``organism_sim``) conforms when it produces the same trace for the same inputs.

What it deliberately does not define: how a runtime computes its metrics, what an
``adjust`` parameter does, which matching rule a learner selects, covering, credit
assignment or rule discovery. Those stay with the runtime. The reference records the
effects an action requests (emits, sends, severs, routes, adjusts) and applies only one
of them itself: emitted signals go on the signal board.

Everything here is pure: the same graph, metrics and options give the same trace, and
the trace has a canonical JSON form and a sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Union

from .action_dsl import Context, Interpreter, matches, parse_sexpr
from .regulation import MISSING_METRICS
from .rules_ir import Rule, RuleSet, RegulatoryGraph

TRACE_SCHEMA = "dnalang.regulation_trace.v1"
# v2 is v1 plus a "denied" map in each tick where a trigger could not be decided because its metric
# was absent. A run in which that never happens means the same under both, and stays v1.
TRACE_SCHEMA_V2 = "dnalang.regulation_trace.v2"
DEFAULT_STEP_BUDGET = 64

MetricsSource = Union[Sequence[Mapping[str, float]],
                      Callable[[int, Optional["TickRecord"]], Mapping[str, float]]]


class SemanticsError(ValueError):
    """Bad input to the reference interpreter (not a failing action, which is recorded)."""


def _effects(ctx: Context) -> Dict[str, Any]:
    return {"emits": list(ctx.emits),
            "sends": [[t, s] for t, s in ctx.sends],
            "severs": list(ctx.severs),
            "routes": list(ctx.routes),
            "adjusts": {k: ctx.adjusts[k] for k in sorted(ctx.adjusts)}}


def _empty_effects() -> Dict[str, Any]:
    return _effects(Context())


def _run(action: str, ctx: Context, budget: int):
    """Run one action. Returns (effects, error). On any error the action has no effects."""
    try:
        Interpreter(budget).run(parse_sexpr(action), ctx)
    except Exception as e:  # BudgetExceeded, DSLError, bad operand: all are runtime failures
        return _empty_effects(), f"{type(e).__name__}: {e}"
    bad = sorted(k for k, v in ctx.adjusts.items() if not math.isfinite(v))
    if bad:   # G6/R2: a trace is canonical JSON, which has no inf or nan
        return _empty_effects(), f"NonFiniteAdjust: {', '.join(bad)}"
    return _effects(ctx), None


# ── rule genes ─────────────────────────────────────────────────────────────────

def _check_register(rs: RuleSet, register: str) -> None:
    if len(register) != rs.width:
        raise SemanticsError(f"register has width {len(register)}, rule set has width {rs.width}")
    if any(c not in "01" for c in register):
        raise SemanticsError(f"register {register!r} must be over 0/1")


def match_set(rs: RuleSet, register: str) -> List[Rule]:
    """R1: the rules whose condition matches *register*, in declaration order."""
    _check_register(rs, register)
    return [r for r in rs.rules if matches(r.condition, register)]


def execute_rule(rule: Rule, register: str, last: str = "",
                 step_budget: int = DEFAULT_STEP_BUDGET) -> Dict[str, Any]:
    """R2: run a selected rule's action against *register* and *last*.

    Returns ``{"rule": id, "effects": {...}, "error": str | None}``. A failing action
    (step budget, unknown op at run time, bad operand) has no effects."""
    eff, err = _run(rule.action, Context(register=register, last=last), step_budget)
    return {"rule": rule.id, "effects": eff, "error": err}


# ── regulator genes ────────────────────────────────────────────────────────────

@dataclass
class TickRecord:
    tick: int
    metrics: Dict[str, float]
    fired: List[str]                 # trigger true, in expression order
    blocked: List[str]               # trigger true but a dependency was missing
    expressed: List[str]             # in expression order
    board: List[str]                 # board visible to the next tick, sorted
    effects: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)
    denied: Dict[str, str] = field(default_factory=dict)      # gene id -> reason code (G3)

    def to_dict(self) -> Dict[str, Any]:
        d = {"tick": self.tick, "metrics": dict(self.metrics), "fired": list(self.fired),
             "blocked": list(self.blocked), "expressed": list(self.expressed),
             "board": list(self.board), "effects": self.effects, "errors": self.errors}
        if self.denied:
            d["denied"] = dict(self.denied)
        return d


@dataclass
class Trace:
    organism: str
    graph_sha256: str
    step_budget: int
    ticks: List[TickRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        schema = TRACE_SCHEMA_V2 if any(t.denied for t in self.ticks) else TRACE_SCHEMA
        return {"schema": schema, "organism": self.organism,
                "graph_sha256": self.graph_sha256, "step_budget": self.step_budget,
                "ticks": [t.to_dict() for t in self.ticks]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def expressed(self) -> List[List[str]]:
        return [t.expressed for t in self.ticks]


def _metrics(raw: Mapping[str, float], tick: int) -> Dict[str, float]:
    if not isinstance(raw, Mapping):
        raise SemanticsError(f"tick {tick}: metrics must be a mapping, got {type(raw).__name__}")
    out: Dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise SemanticsError(f"tick {tick}: metric names must be strings, got {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SemanticsError(f"tick {tick}: metric {k!r} must be a number, got {v!r}")
        f = float(v)
        if not math.isfinite(f):
            raise SemanticsError(f"tick {tick}: metric {k!r} is not finite")
        out[k] = f
    return {k: out[k] for k in sorted(out)}


def run_regulation(graph: RegulatoryGraph, metrics: MetricsSource, ticks: Optional[int] = None,
                   *, step_budget: int = DEFAULT_STEP_BUDGET, missing_metrics: str = "deny") -> Trace:
    """Run a regulatory graph for a number of ticks under the rules G1-G8 of SEMANTICS.md.

    *metrics* is either a sequence with one mapping per tick (then *ticks* defaults to its
    length) or a callable ``f(tick, previous_record_or_None) -> mapping`` for closed-loop
    use, in which case *ticks* is required. Each mapping is that tick's metric snapshot.

    A ``when`` trigger whose metric the snapshot lacks does not fire, and the tick records why
    under ``denied``. ``missing_metrics="zero"`` replays the reading up to 0.4.0 (absent = 0.0)."""
    if missing_metrics not in MISSING_METRICS:
        raise SemanticsError(f"missing_metrics must be one of {MISSING_METRICS}, got {missing_metrics!r}")
    if callable(metrics):
        if ticks is None:
            raise SemanticsError("ticks is required when metrics is a callable")
        source = metrics
    else:
        seq = list(metrics)
        if ticks is None:
            ticks = len(seq)
        if ticks > len(seq):
            raise SemanticsError(f"{ticks} ticks requested but metrics cover {len(seq)}")

        def source(t: int, _prev: Optional[TickRecord]) -> Mapping[str, float]:
            return seq[t - 1]
    if ticks < 0:
        raise SemanticsError("ticks must be >= 0")
    if step_budget < 1:
        raise SemanticsError("step_budget must be >= 1")

    by_id = {r.id: r for r in graph.regulators}
    if sorted(graph.order) != sorted(by_id) or len(graph.order) != len(by_id):
        raise SemanticsError("graph.order must list every regulator id exactly once")
    for pos, gid in enumerate(graph.order):
        for d in by_id[gid].dependencies:
            if d not in by_id:
                raise SemanticsError(f"regulator {gid!r} depends on unknown gene {d!r}")
            if graph.order.index(d) > pos:
                raise SemanticsError(f"graph.order is not topological: {d!r} after {gid!r}")
    triggers = {gid: graph.trigger(r) for gid, r in by_id.items()}

    trace = Trace(graph.organism, graph.sha256(), step_budget)
    board: Set[str] = set()
    expressed_last: Set[str] = set()
    prev: Optional[TickRecord] = None
    for tick in range(1, ticks + 1):
        m = _metrics(source(tick, prev), tick)                              # G1
        board_next: Set[str] = set()
        fired: List[str] = []
        blocked: List[str] = []
        expressed: List[str] = []
        rec = TickRecord(tick, m, fired, blocked, expressed, [])
        for gid in graph.order:                                             # G2
            r = by_id[gid]
            verdict = triggers[gid].decide(tick, m, board, expressed_last,  # G3
                                           missing_metrics=missing_metrics)
            if verdict.denied:
                rec.denied[gid] = verdict.denied
            if not verdict.fires:
                continue
            fired.append(gid)
            if any(d not in board and d not in expressed for d in r.dependencies):  # G4
                blocked.append(gid)
                continue
            expressed.append(gid)                                           # G5
            board_next.add(gid)
            board_next.update(r.outputs)
            eff, err = _run(r.action, Context(register="", vars=dict(m)), step_budget)  # G6
            rec.effects[gid] = eff
            if err is not None:
                rec.errors[gid] = err
            board_next.update(eff["emits"])                                 # G7
        board = board_next                                                  # G8
        expressed_last = set(expressed)
        rec.board = sorted(board)
        trace.ticks.append(rec)
        prev = rec
    return trace


__all__ = ["TRACE_SCHEMA", "TRACE_SCHEMA_V2", "DEFAULT_STEP_BUDGET", "SemanticsError", "match_set", "execute_rule",
           "TickRecord", "Trace", "run_regulation"]
