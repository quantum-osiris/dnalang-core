"""Trigger grammar for regulatory genes.

    on_genesis | continuous | on_error | after <gene_id> | on_signal <name>
    | when <metric> (< | <= | > | >= | ==) <number>

Metric names are declared by the runtime that executes the organism (``meta { metrics:
[...] }`` may declare them for static checking); the language only fixes the syntax and
the evaluation rule.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, NamedTuple, Optional, Set

OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
       ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}
_WHEN = re.compile(r"^when\s+([a-z_][a-z0-9_]*)\s*(<=|>=|==|<|>)\s*(-?[0-9.]+(?:e-?\d+)?)$")
KINDS = ("genesis", "continuous", "error", "after", "signal", "when")

# What a `when` trigger does with a metric the runtime did not supply, or supplied as something
# other than a finite number. "deny" (the default): the trigger does not fire. "zero": the reading
# up to 0.4.0, where a missing metric counted as 0.0 and so satisfied `when x < 1`; it exists to
# replay traces made then.
MISSING_METRICS = ("deny", "zero")
METRIC_ABSENT, METRIC_INVALID = "METRIC_ABSENT", "METRIC_INVALID"


class TriggerDecision(NamedTuple):
    fires: bool
    denied: Optional[str] = None       # METRIC_ABSENT | METRIC_INVALID when that is why it did not fire


@dataclass
class Trigger:
    kind: str
    ref: Optional[str] = None
    op: Optional[str] = None
    value: float = 0.0

    @classmethod
    def parse(cls, text: str, *, fold_case: bool = True) -> "Trigger":
        """Parse a trigger. Keywords and ``when`` metrics are case-insensitive; the gene id
        after ``after`` is kept exactly as written. By default a signal name is lower-cased,
        so ``on_signal Sig`` listens for ``sig`` (the behaviour up to ``lang dna 0.4``); with
        ``fold_case=False`` (``lang dna 0.5``) signal names keep their case too.

        Up to 0.4.0 the default also upper-cased the id, so ``after g0`` could only ever mean
        ``G0``. ``rules_ir.lower_regulation`` still resolves a 0.4 file that way when the
        upper-case id exists, so graphs that lowered before keep their bytes."""
        raw = " ".join(text.strip().split())
        t = raw.lower()
        head, _, rest = raw.partition(" ")
        if head.lower() == "after" and rest:
            return cls("after", ref=rest)
        if not fold_case and head.lower() == "on_signal" and rest:
            return cls("signal", ref=rest)
        if t in ("on_genesis", "genesis"):
            return cls("genesis")
        if t in ("continuous", "on_tick", "always"):
            return cls("continuous")
        if t == "on_error":
            return cls("error")
        if t.startswith("on_signal "):
            return cls("signal", ref=t.split(None, 1)[1].strip())
        m = _WHEN.match(t)
        if m:
            return cls("when", ref=m.group(1), op=m.group(2), value=float(m.group(3)))
        raise ValueError(f"unknown trigger {text!r}")

    def render(self) -> str:
        return {"genesis": "on_genesis", "continuous": "continuous", "error": "on_error",
                "after": f"after {self.ref}", "signal": f"on_signal {self.ref}",
                "when": f"when {self.ref} {self.op} {self.value:g}"}[self.kind]

    def decide(self, tick: int, metrics: Mapping[str, Any], board: Set[str],
               expressed_last: Set[str], *, missing_metrics: str = "deny") -> TriggerDecision:
        """Whether the trigger fires, and the reason code when a metric it needs is unusable.

        A trigger that compares a metric is never satisfied by data that is not there. See
        ``MISSING_METRICS`` for the other mode."""
        if missing_metrics not in MISSING_METRICS:
            raise ValueError(f"missing_metrics must be one of {MISSING_METRICS}, got {missing_metrics!r}")
        if self.kind == "genesis":
            return TriggerDecision(tick == 1)
        if self.kind == "continuous":
            return TriggerDecision(True)
        if self.kind == "after":
            return TriggerDecision(self.ref in expressed_last)
        if self.kind == "signal":
            return TriggerDecision(self.ref in board)
        # `on_error` is a comparison too, but a runtime that reports no `last_error` has reported
        # no error, so an absent value there is an ordinary "no" and not a denial.
        name, op, bound = ("last_error", ">=", 1.0) if self.kind == "error" else (self.ref, self.op, self.value)
        if missing_metrics == "zero":
            return TriggerDecision(OPS[op](metrics.get(name, 0.0), bound))
        value = metrics.get(name)
        if value is None:
            return TriggerDecision(False, None if self.kind == "error" else METRIC_ABSENT)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return TriggerDecision(False, METRIC_INVALID)
        return TriggerDecision(OPS[op](value, bound))

    def fires(self, tick: int, metrics: Dict[str, float], board: Set[str],
              expressed_last: Set[str], *, missing_metrics: str = "deny") -> bool:
        return self.decide(tick, metrics, board, expressed_last, missing_metrics=missing_metrics).fires


__all__ = ["Trigger", "TriggerDecision", "OPS", "KINDS", "MISSING_METRICS", "METRIC_ABSENT",
           "METRIC_INVALID"]
