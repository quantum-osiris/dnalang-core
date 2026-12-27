"""Deterministic authorization of a plan. The default is deny, and every deny says why with a stable code."""
from __future__ import annotations

import json
import operator
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from .plan import PLAN_SCHEMA, Plan, canonical, compiler_version, digest, encode_value
from .syntax import EFFECTS

AUTHORIZATION_SCHEMA = "dnalang.authorization.v1"
DRY_RUN, GOVERNED = "dry_run", "governed"
MAX_BITS = 13_000        # of a number given as a fact; some Python versions refuse to print longer ones, others do not
TRUE, FALSE, INDETERMINATE = "TRUE", "FALSE", "INDETERMINATE"

# Reason codes. They are part of the contract: a code may be added, but not renamed or given a new meaning.
REASONS = {
    "ALLOWED": "every step's capabilities are granted, nothing denies them, and every invariant is true",
    "PRINCIPAL_MISSING": "no principal was named",
    "PLAN_HAS_NO_STEPS": "the plan asks for nothing, so there is nothing to allow",
    "CALL_HAS_NO_CAPABILITY": "a step calls an operation on which no capability is declared, so no grant could cover it",
    "GRANT_MISSING": "no grant covers a required capability",
    "GRANT_FOR_OTHER_PLAN": "the only matching grant is bound to a different plan hash",
    "GRANT_DENIED": "a matching grant denies a required capability",
    "GRANT_MALFORMED": "an external grant lacks a field or has one of the wrong type",
    "GRANT_UNAUTHENTICATED": "an external grant was not confirmed by the caller's authenticator",
    "FACTS_MALFORMED": "the facts are not a mapping from names to values",
    "INVARIANT_FALSE": "an invariant does not hold",
    "INVARIANT_INDETERMINATE": "an invariant needs a fact that is missing or has another type",
}


@dataclass(frozen=True)
class ExternalGrant:
    """A grant made outside the specification, bound to one plan. `proof` is for the authenticator alone."""
    principal: str
    action: str
    capability: str                   # Component.capability
    effect: str                       # allow | deny
    plan_sha256: str
    issuer: str
    proof: Any = None

    def well_formed(self) -> bool:
        return (all(_text(v) for v in (self.principal, self.action, self.capability, self.effect,
                                                       self.plan_sha256, self.issuer))
                and self.action in EFFECTS and self.effect in ("allow", "deny"))


@dataclass(frozen=True)
class Authorization:
    """A decision as canonical bytes. It is a record of what was decided from which inputs, not a credential."""
    canonical: bytes

    @property
    def sha256(self) -> str:
        return digest(self.canonical)

    def data(self) -> Dict[str, Any]:
        return json.loads(self.canonical)

    @property
    def allowed(self) -> bool:
        return self.data()["allow"] is True

    @property
    def reasons(self) -> List[Tuple[str, str]]:
        return [(r["code"], r["subject"]) for r in self.data()["reasons"]]


def authorize(plan: Plan, principal: str, *, facts: Optional[Mapping[str, Any]] = None,
              grants: Iterable[ExternalGrant] = (), authenticate: Optional[Callable[[ExternalGrant], bool]] = None,
              mode: str = DRY_RUN) -> Authorization:
    """Decide whether `principal` may run `plan`.

    In "dry_run" mode the grants written in the specification count. In "governed" mode an allow must come from an
    external grant that `authenticate` confirmed; a deny in the specification still denies. Without an
    authenticator no external grant is authentic. A malformed or unauthenticated grant denies the whole request.

    Facts are str, int, bool, bytes, or Fraction (a duration in seconds). A fact of any other type, a float
    included, counts as missing."""
    if mode not in (DRY_RUN, GOVERNED):
        raise ValueError(f"mode must be '{DRY_RUN}' or '{GOVERNED}', got {mode!r}")
    if not isinstance(plan, Plan):
        raise TypeError("authorize takes the Plan that lower_system returns")
    p, sha = plan.data(), plan.sha256
    reasons = set()

    if not _text(principal):
        principal = ""
        reasons.add(("PRINCIPAL_MISSING", ""))

    # grants: (principal, action, capability, resource, plan hash) must all match
    effects: Dict[str, set] = {}
    elsewhere = set()
    caps = {k["id"]: k for c in p["components"] for k in c["capabilities"]}
    for g in p["grants"]:
        k = caps[g["capability"]]
        if g["principal"] == principal and (g["action"], g["resource"]) == (k["effect"], k["resource"]):
            if g["effect"] == "deny" or mode == DRY_RUN:
                effects.setdefault(g["capability"], set()).add(g["effect"])
    recorded = []
    for g in grants:
        if not isinstance(g, ExternalGrant) or not g.well_formed():
            reasons.add(("GRANT_MALFORMED", ""))
            continue
        claims = {k: getattr(g, k) for k in ("principal", "action", "capability", "effect", "plan_sha256", "issuer")}
        if not _authentic(authenticate, g):
            reasons.add(("GRANT_UNAUTHENTICATED", g.capability))
            continue
        recorded.append(claims)
        k = caps.get(g.capability)
        if k and g.principal == principal and g.action == k["effect"]:
            if g.plan_sha256 == sha:
                effects.setdefault(g.capability, set()).add(g.effect)
            elif g.effect == "allow":
                elsewhere.add(g.capability)

    steps = [(w["id"], s) for w in p["workflows"] for s in w["steps"]]
    if not steps:
        reasons.add(("PLAN_HAS_NO_STEPS", ""))
    covered = {k["resource"] for k in caps.values()}
    for w, s in steps:
        if s["call"] not in covered:
            reasons.add(("CALL_HAS_NO_CAPABILITY", f"{w}.{s['id']}"))
    for cap in {c for _, s in steps for c in s["requires"]}:
        got = effects.get(cap, set())
        if "deny" in got:
            reasons.add(("GRANT_DENIED", cap))
        elif "allow" not in got:
            reasons.add(("GRANT_FOR_OTHER_PLAN" if cap in elsewhere else "GRANT_MISSING", cap))

    known: Dict[str, dict] = {}
    if facts is not None and not isinstance(facts, Mapping):
        reasons.add(("FACTS_MALFORMED", ""))
        facts = None
    wanted = {name for i in p["invariants"] for name in _facts(i["assert"])}
    for name in wanted & set(facts or {}):
        encoded = encode_fact(facts[name])
        if encoded is not None:
            known[name] = encoded
    outcomes = []
    for i in p["invariants"]:
        outcome = INDETERMINATE if _unknown(i["assert"], known) else TRUE if _holds(i["assert"], known) else FALSE
        outcomes.append({"id": i["id"], "outcome": outcome})
        if outcome != TRUE:
            reasons.add((f"INVARIANT_{outcome}", i["id"]))

    decision = {
        "schema": AUTHORIZATION_SCHEMA, "allow": not reasons, "mode": mode, "principal": principal,
        "plan_schema": PLAN_SCHEMA, "plan_sha256": sha, "compiler": compiler_version(),
        "reasons": [{"code": c, "subject": x} for c, x in sorted(reasons or {("ALLOWED", "")})],
        "invariants": outcomes, "facts": known, "external_grants": sorted(recorded, key=canonical),
    }
    return Authorization(canonical(decision))


def _text(value: Any) -> bool:
    """Whether a value is non-empty text that has a UTF-8 form."""
    try:
        return isinstance(value, str) and bool(value.encode("utf-8"))
    except UnicodeEncodeError:
        return False


def _authentic(authenticate: Optional[Callable], g: ExternalGrant) -> bool:
    try:
        return authenticate is not None and authenticate(g) is True
    except Exception:
        return False


def encode_fact(value: Any) -> Optional[dict]:
    """A fact in plan form, or None for a value that is not one of the fact types."""
    for kind, t in (("Bool", bool), ("Int", int), ("Duration", Fraction), ("Bytes", bytes), ("String", str)):
        if isinstance(value, t):                          # bool before int: a bool is an int in Python
            if kind in ("Int", "Duration") and max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
                return None
            return encode_value(kind, value) if kind != "String" or not value or _text(value) else None
    return None


# ── invariants ────────────────────────────────────────────────────────────────

_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _leaves(p: dict) -> Iterable[dict]:
    if "of" in p:
        for q in p["of"]:
            yield from _leaves(q)
    else:
        yield p


def _facts(p: dict) -> Iterable[str]:
    return (x["fact"] for leaf in _leaves(p) for x in (leaf["left"], leaf["right"]) if "fact" in x)


def _operands(leaf: dict, known: Dict[str, dict]) -> Tuple[Optional[dict], Optional[dict]]:
    return tuple(known.get(x["fact"]) if "fact" in x else x for x in (leaf["left"], leaf["right"]))


def _unknown(p: dict, known: Dict[str, dict]) -> bool:
    """Whether any comparison lacks a usable operand. One is enough: `any(true, unknown)` is not taken as true,
    because an invariant that was only partly evaluated has not been checked."""
    for leaf in _leaves(p):
        a, b = _operands(leaf, known)
        if a is None or b is None or a["type"] != b["type"]:
            return True
        if leaf["op"] not in ("==", "!=") and a["type"] not in ("Int", "Duration"):
            return True
    return False


def _number(x: dict) -> Any:
    if x["type"] == "Int":
        return int(x["value"])
    if x["type"] == "Duration":
        return Fraction(int(x["seconds"]["num"]), int(x["seconds"]["den"]))
    return x.get("value", x.get("base64"))


def _holds(p: dict, known: Dict[str, dict]) -> bool:
    if p["op"] == "not":
        return not _holds(p["of"][0], known)
    if p["op"] in ("all", "any"):
        return (all if p["op"] == "all" else any)(_holds(q, known) for q in p["of"])
    a, b = _operands(p, known)
    return _OPS[p["op"]](_number(a), _number(b))
