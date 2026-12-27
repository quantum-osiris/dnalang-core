"""Lowering to the canonical plan, dnalang.plan.v1.

A plan is its RFC 8785 bytes, made by the `rfc8785` package, and its identity is their sha256. Two sources
that say the same thing give the same bytes: declaration order, comments, layout and the unit a duration is
written in all disappear here. That is why the digest of the source text cannot be in the plan; `Plan` carries it
beside the bytes instead, and the plan holds the digest of its own normalized declarations."""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional

from . import syntax as S
from .check import TypedSystem

PLAN_SCHEMA = "dnalang.plan.v1"


def canonical(obj: Any) -> bytes:
    import rfc8785
    return rfc8785.dumps(obj)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compiler_version() -> str:
    from .. import __version__
    return f"dnalang {__version__}"


def encode_value(kind: str, value: Any) -> Dict[str, Any]:
    """A typed value in plan form. Integers travel as decimal text and durations as a reduced fraction of
    seconds, so neither is limited by what a JSON number can hold."""
    if kind == "Int":
        return {"type": "Int", "value": str(value)}
    if kind == "Duration":
        f = Fraction(value)
        return {"type": "Duration", "seconds": {"num": str(f.numerator), "den": str(f.denominator)}}
    if kind == "Bytes":
        return {"type": "Bytes", "base64": base64.b64encode(value).decode("ascii")}
    return {"type": kind, "value": value}


@dataclass(frozen=True)
class Plan:
    """Canonical bytes. `data()` parses a fresh copy each time, so nothing a caller does to it reaches the plan."""
    canonical: bytes
    source_text_sha256: str           # of the text this was compiled from; not part of the plan's identity

    @property
    def sha256(self) -> str:
        return digest(self.canonical)

    def data(self) -> Dict[str, Any]:
        return json.loads(self.canonical)


def lower_system(typed: TypedSystem, *, contracts: Optional[Mapping[str, bytes]] = None) -> Plan:
    """Lower a checked system. `contracts` may give the bytes of contract documents by contract string; the
    plan then binds each document's digest as well as the string's. Lowering reads no files itself."""
    if not isinstance(typed, TypedSystem) or not typed.checked:
        raise TypeError("lower_system takes the typed system that check_system returns")
    s = typed.ast
    unused = set(contracts or {}) - {b.contract for b in s.bindings}
    if unused:
        raise ValueError(f"no binding uses contract {sorted(unused)[0]!r}")
    body = {
        "types": _by_id({"id": t.name, "fields": _by_id({"id": f.name, "type": str(f.type)} for f in t.fields)}
                        for t in s.types),
        "components": _by_id(_component(c, typed) for c in s.components),
        "bindings": _by_id(_binding(b, s, contracts or {}) for b in s.bindings),
        "workflows": _by_id({"id": w.name, "steps": _by_id(_step(w, st, typed) for st in w.steps)} for w in s.workflows),
        "grants": _by_id({"id": g.name, "principal": g.principal, "action": g.action, "capability": str(g.resource),
                          "resource": typed.resources[g.resource.parts], "effect": g.effect} for g in s.grants),
        "invariants": _by_id({"id": i.name, "assert": _predicate(i.predicate, typed)} for i in s.invariants),
    }
    plan = {
        "schema": PLAN_SCHEMA,
        "source": {"system": s.name, "language": S.LANGUAGE, "language_sha256": S.LANGUAGE_SHA256,
                   "declarations_sha256": digest(canonical({"system": s.name, **body}))},
        **body,
        # What is known at this point, and no more: the text passed its static checks.
        "verification": {"status": "STATIC_CHECKS_PASSED", "diagnostics": [],
                         "invariants": [{"id": i["id"], "outcome": "NOT_EVALUATED"} for i in body["invariants"]]},
    }
    return Plan(canonical(plan), s.source_sha256)


def _by_id(items) -> List[dict]:
    return sorted(items, key=lambda d: d["id"])


def _component(c: S.Component, typed: TypedSystem) -> dict:
    return {
        "id": c.name, "kind": c.kinds[0],
        "ports": _by_id({"id": f"{c.name}.{p.name}", "direction": p.direction, "type": str(p.type)} for p in c.ports),
        "operations": _by_id({"id": f"{c.name}.{o.name}", "returns": str(o.returns),
                              "params": [{"id": p.name, "type": str(p.type)} for p in o.params]} for o in c.operations),
        "capabilities": _by_id({"id": f"{c.name}.{k.name}", "effect": k.effect, "resource": typed.resources[(c.name, k.name)]}
                               for k in c.capabilities),
    }


def _binding(b: S.Binding, s: S.System, contracts: Mapping[str, bytes]) -> dict:
    port = next(p for c in s.components if c.name == b.source.parts[0] for p in c.ports if p.name == b.source.parts[1])
    document = contracts.get(b.contract)
    return {"id": b.name, "from": str(b.source), "to": str(b.target), "type": str(port.type),
            "contract": {"id": b.contract, "id_sha256": digest(b.contract.encode("utf-8")),
                         "document_sha256": None if document is None else digest(document)}}


def _step(w: S.Workflow, s: S.Step, typed: TypedSystem) -> dict:
    inputs = []
    for i in s.inputs:
        key = (w.name, s.name, i.name)
        if isinstance(i.value, S.Literal):
            value = encode_value(i.value.type, i.value.value)
        else:
            ref = typed.refs[key]
            value = {"type": typed.input_types[key], "step": ref.step, "path": list(ref.path)}
        inputs.append({"id": i.name, "value": value})
    return {"id": s.name, "call": str(s.calls[0]), "inputs": _by_id(inputs), "on_failure": s.on_failure[0],
            "requires": sorted({str(n) for n in s.requires[0]}), "after": sorted({str(n) for n in s.after[0]})}


def _predicate(p: S.Predicate, typed: TypedSystem) -> dict:
    if isinstance(p, S.Logic):
        return {"op": p.op, "of": [_predicate(q, typed) for q in p.of]}

    def operand(x: S.Operand) -> dict:
        if isinstance(x, S.Literal):
            return encode_value(x.type, x.value)
        return {"fact": str(x), "type": typed.fact_types[str(x)]}
    return {"op": p.op, "left": operand(p.left), "right": operand(p.right)}
