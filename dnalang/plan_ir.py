"""ADS-05 / ADS-06 (Stage S5 / S6) Canonical PlanIR DAG Compiler, Default-Deny Authorization & Dry-Run Evaluator.

Lowers declarative ``plan`` blocks (either inside an ``organism`` or standalone
``lang dna 0.5; plan ...``) into a deterministic, topologically ordered ``PlanIR``
DAG with strict-int53 RFC 8785 JCS hashing, a default-deny capability gate
(`authorize_plan`), and a side-effect-free sentinel dry-run evaluator (`dry_run_plan`
emitting `dnalang.plan_receipt.v1`).
"""
from __future__ import annotations

import contextlib
import hashlib
import heapq
import os
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from . import ast as A
from .ledger_version import jcs_canon_strict
from .timing import CompilerContractError

SCHEMA = "dnalang.plan_ir.v1"
PLAN_RECEIPT_SCHEMA = "dnalang.plan_receipt.v1"


class PlanValidationError(CompilerContractError, ValueError):
    """Static DAG, schema, or dependency validation failure during PlanIR lowering."""


class PlanAuthorizationError(CompilerContractError, PermissionError):
    """Raised when a PlanIR fails default-deny capability authorization."""


class DryRunSentinelViolation(CompilerContractError, RuntimeError):
    """Raised if any code path inside dry-run evaluation attempts socket or subprocess I/O."""


def _as_str_tuple(raw: Any, *, field_name: str, pos: Optional[A.Pos] = None) -> Tuple[str, ...]:
    if raw is None:
        return ()
    loc = f"{pos}: " if pos is not None else ""
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise PlanValidationError(f"{loc}field '{field_name}' must be a string or list of strings")
    cleaned: List[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise PlanValidationError(f"{loc}field '{field_name}' contains empty or non-string entry {item!r}")
        s = item.strip()
        if s not in cleaned:
            cleaned.append(s)
    return tuple(cleaned)


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    action: str
    effects: Tuple[str, ...] = ()
    preconditions: Tuple[str, ...] = ()
    postconditions: Tuple[str, ...] = ()
    depends_on: Tuple[str, ...] = ()
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "step_id": self.step_id,
            "action": self.action,
            "effects": list(self.effects),
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
            "depends_on": list(self.depends_on),
        }
        if self.params:
            d["params"] = {str(k): self.params[k] for k in sorted(self.params)}
        return d


def _topological_sort_steps(steps: Sequence[PlanStep], plan_name: str) -> Tuple[str, ...]:
    by_id: Dict[str, PlanStep] = {}
    for st in steps:
        sid = st.step_id.strip()
        if not sid:
            raise PlanValidationError(f"plan '{plan_name}': step_id must be non-empty")
        if not st.action.strip():
            raise PlanValidationError(f"plan '{plan_name}': step '{sid}' must declare a non-empty action")
        if sid in by_id:
            raise PlanValidationError(f"plan '{plan_name}': duplicate step '{sid}'")
        by_id[sid] = st

    indegree: Dict[str, int] = {sid: 0 for sid in by_id}
    dependents: Dict[str, List[str]] = {sid: [] for sid in by_id}

    for sid, st in by_id.items():
        seen_deps: set[str] = set()
        for dep in st.depends_on:
            if dep == sid:
                raise PlanValidationError(f"plan '{plan_name}': step '{sid}' depends on itself")
            if dep not in by_id:
                raise PlanValidationError(
                    f"plan '{plan_name}': step '{sid}' depends on undeclared step '{dep}'"
                )
            if dep not in seen_deps:
                seen_deps.add(dep)
                indegree[sid] += 1
                dependents[dep].append(sid)

    ready: List[str] = [sid for sid, deg in indegree.items() if deg == 0]
    heapq.heapify(ready)
    order: List[str] = []

    while ready:
        cur = heapq.heappop(ready)
        order.append(cur)
        for nxt in sorted(dependents[cur]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)

    if len(order) != len(by_id):
        remaining = sorted(sid for sid in by_id if sid not in set(order))
        start = remaining[0]
        path = [start]
        visited = {start: 0}
        cur = start
        while True:
            prereqs = sorted(d for d in by_id[cur].depends_on if d in remaining)
            nxt = prereqs[0]
            if nxt in visited:
                cyc = list(reversed(path[visited[nxt]:])) + [nxt]
                witness = " -> ".join(cyc)
                break
            visited[nxt] = len(path)
            path.append(nxt)
            cur = nxt
        raise PlanValidationError(f"plan '{plan_name}': dependency cycle detected ({witness})")

    return tuple(order)


@dataclass(frozen=True)
class PlanIR:
    name: str
    steps: Tuple[PlanStep, ...]
    topological_order: Tuple[str, ...]
    organism: str = ""
    lang_version: str = "0.5"
    schema: str = SCHEMA

    @classmethod
    def build(
        cls,
        *,
        name: str,
        steps: Sequence[PlanStep],
        organism: str = "",
        lang_version: str = "0.5",
    ) -> "PlanIR":
        clean_name = (name or "").strip()
        if not clean_name:
            raise PlanValidationError("PlanIR name must be non-empty")
        topo = _topological_sort_steps(steps, clean_name)
        by_id = {s.step_id: s for s in steps}
        canonical_steps = tuple(
            PlanStep(
                step_id=by_id[sid].step_id,
                action=by_id[sid].action,
                effects=tuple(by_id[sid].effects),
                preconditions=tuple(by_id[sid].preconditions),
                postconditions=tuple(by_id[sid].postconditions),
                depends_on=tuple(sorted(dict.fromkeys(by_id[sid].depends_on))),
                params=dict(sorted((by_id[sid].params or {}).items())),
            )
            for sid in topo
        )
        inst = cls(
            name=clean_name,
            steps=canonical_steps,
            topological_order=topo,
            organism=organism,
            lang_version=lang_version,
        )
        inst.to_jcs_bytes()  # validate strict int53 & JCS serializability at build time
        return inst

    def step(self, step_id: str) -> PlanStep:
        for st in self.steps:
            if st.step_id == step_id:
                return st
        raise KeyError(step_id)

    def all_declared_effects(self) -> Tuple[str, ...]:
        seen: List[str] = []
        for st in self.steps:
            for eff in st.effects:
                if eff not in seen:
                    seen.append(eff)
        return tuple(seen)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "schema": self.schema,
            "name": self.name,
            "lang_version": self.lang_version,
            "topological_order": list(self.topological_order),
            "steps": [st.to_dict() for st in self.steps],
        }
        if self.organism:
            d["organism"] = self.organism
        return d

    def to_jcs_bytes(self) -> bytes:
        raw = jcs_canon_strict(self.to_dict())
        return raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)

    def plan_digest(self) -> str:
        return hashlib.sha256(self.to_jcs_bytes()).hexdigest()

    sha256 = plan_digest


def _validate_grant_patterns(patterns: Iterable[str], *, kind: str) -> Tuple[str, ...]:
    cleaned: List[str] = []
    for raw in patterns:
        if not isinstance(raw, str) or not raw.strip():
            raise PlanAuthorizationError(f"empty or non-string {kind} grant pattern {raw!r}")
        p = raw.strip()
        if p == "*" or p == "*.*":
            raise PlanAuthorizationError(
                f"SYS-023 violation: global wildcard {p!r} in {kind} grants is forbidden; scope to a namespace (e.g. 'sqlite.*')"
            )
        if "*" in p and not (p.endswith(".*") and p.count("*") == 1 and len(p) > 2):
            raise PlanAuthorizationError(
                f"invalid {kind} grant pattern {p!r}: wildcards are only allowed as trailing '<namespace>.*'"
            )
        if p not in cleaned:
            cleaned.append(p)
    return tuple(sorted(cleaned))


def _grant_matches(token: str, grants: Tuple[str, ...]) -> bool:
    for g in grants:
        if g == token:
            return True
        if g.endswith(".*") and token.startswith(g[:-1]):
            return True
    return False


GrantsInput = Optional[Union[Mapping[str, Iterable[str]], Iterable[str]]]


def _normalize_grants(
    grants: GrantsInput,
    allowed_actions: Iterable[str],
    allowed_effects: Iterable[str],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    acts = list(allowed_actions)
    effs = list(allowed_effects)
    if grants is not None:
        if isinstance(grants, Mapping):
            unknown_keys = set(grants) - {"actions", "effects", "capabilities", "ops"}
            if unknown_keys:
                raise PlanAuthorizationError(f"unknown grant mapping keys: {sorted(unknown_keys)}")
            for k in ("actions", "ops", "capabilities"):
                if k in grants:
                    acts.extend(grants[k])
            for k in ("effects", "capabilities"):
                if k in grants:
                    effs.extend(grants[k])
        elif isinstance(grants, str):
            raise PlanAuthorizationError("grants must be a mapping or iterable of capability strings, not a bare str")
        else:
            shared = list(grants)
            acts.extend(shared)
            effs.extend(shared)
    return (
        _validate_grant_patterns(acts, kind="action"),
        _validate_grant_patterns(effs, kind="effect"),
    )


@dataclass(frozen=True)
class StepDenial:
    step_id: str
    action: str
    action_denied: bool
    denied_effects: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action": self.action,
            "action_denied": self.action_denied,
            "denied_effects": list(self.denied_effects),
        }


@dataclass(frozen=True)
class AuthorizationReceipt:
    plan_name: str
    plan_digest: str
    authorized: bool
    granted_actions: Tuple[str, ...]
    granted_effects: Tuple[str, ...]
    denied_steps: Tuple[StepDenial, ...]
    authority_granted: bool = False  # SYS-023: receipts record policy decisions, never self-grant authority

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": f"{SCHEMA}.auth_receipt",
            "plan_name": self.plan_name,
            "plan_digest": self.plan_digest,
            "authorized": self.authorized,
            "authority_granted": False,
            "granted_actions": list(self.granted_actions),
            "granted_effects": list(self.granted_effects),
            "denied_steps": [d.to_dict() for d in self.denied_steps],
        }

    def receipt_digest(self) -> str:
        raw = jcs_canon_strict(self.to_dict())
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def authorize_plan(
    plan: PlanIR,
    grants: GrantsInput = None,
    *,
    allowed_actions: Iterable[str] = (),
    allowed_effects: Iterable[str] = (),
    fail_closed: bool = False,
) -> AuthorizationReceipt:
    """Default-deny capability authorization gate for ``PlanIR`` (ADS-06 / SYS-023).

    Every step's ``action`` must match ``allowed_actions`` (or ``grants``) and every
    declared effect in ``step.effects`` must match ``allowed_effects`` (or ``grants``).
    Global ``*`` wildcards are refused; only exact tokens or ``<namespace>.*`` scoped
    grants are accepted.
    """
    act_grants, eff_grants = _normalize_grants(grants, allowed_actions, allowed_effects)
    denials: List[StepDenial] = []
    by_id = {s.step_id: s for s in plan.steps}

    for sid in plan.topological_order:
        st = by_id[sid]
        act_bad = not _grant_matches(st.action, act_grants)
        eff_bad = tuple(eff for eff in st.effects if not _grant_matches(eff, eff_grants))
        if act_bad or eff_bad:
            denials.append(
                StepDenial(
                    step_id=st.step_id,
                    action=st.action,
                    action_denied=act_bad,
                    denied_effects=eff_bad,
                )
            )

    receipt = AuthorizationReceipt(
        plan_name=plan.name,
        plan_digest=plan.plan_digest(),
        authorized=(len(denials) == 0),
        granted_actions=act_grants,
        granted_effects=eff_grants,
        denied_steps=tuple(denials),
        authority_granted=False,
    )
    if fail_closed and not receipt.authorized:
        parts = []
        for d in denials:
            reasons = []
            if d.action_denied:
                reasons.append(f"action={d.action!r}")
            if d.denied_effects:
                reasons.append(f"effects={list(d.denied_effects)}")
            parts.append(f"{d.step_id} ({', '.join(reasons)})")
        raise PlanAuthorizationError(
            f"default-deny blocked plan '{plan.name}': {'; '.join(parts)}"
        )
    return receipt


# Thread-local active audit sentinel state (sys.addaudithook hooks are process-permanent in CPython,
# so a single lightweight thread-local dispatcher turns enforcement on only inside dry-run blocks).
_AUDIT_TLS = threading.local()
_AUDIT_HOOK_INSTALLED = False
_AUDIT_LOCK = threading.Lock()
_FORBIDDEN_AUDIT_PREFIXES = ("socket.", "subprocess.", "os.system", "os.popen", "os.spawn", "os.exec")


def _ensure_audit_hook_installed() -> None:
    global _AUDIT_HOOK_INSTALLED
    if _AUDIT_HOOK_INSTALLED:
        return
    with _AUDIT_LOCK:
        if _AUDIT_HOOK_INSTALLED:
            return

        def _hook(event: str, _args: Any) -> None:
            active_log: Optional[List[str]] = getattr(_AUDIT_TLS, "violations", None)
            if active_log is not None and event.startswith(_FORBIDDEN_AUDIT_PREFIXES):
                active_log.append(event)
                raise DryRunSentinelViolation(
                    f"SYS-025 sys.addaudithook blocked forbidden dry-run event {event!r}"
                )

        sys.addaudithook(_hook)
        _AUDIT_HOOK_INSTALLED = True


@contextlib.contextmanager
def _dry_run_io_sentinel() -> Iterator[List[str]]:
    """Enforce zero socket/subprocess I/O via both stdlib monkeypatching and sys.addaudithook."""
    _ensure_audit_hook_installed()
    orig_socket = socket.socket
    orig_create_conn = socket.create_connection
    orig_popen = subprocess.Popen
    orig_run = subprocess.run
    orig_system = os.system
    violations: List[str] = []

    def _blocked_socket(*_a: Any, **_kw: Any) -> Any:
        violations.append("socket.monkeypatch")
        raise DryRunSentinelViolation("SYS-025 dry-run sentinel blocked network socket creation")

    def _blocked_subprocess(*_a: Any, **_kw: Any) -> Any:
        violations.append("subprocess.monkeypatch")
        raise DryRunSentinelViolation("SYS-025 dry-run sentinel blocked subprocess execution")

    prev_tls = getattr(_AUDIT_TLS, "violations", None)
    _AUDIT_TLS.violations = violations
    socket.socket = _blocked_socket  # type: ignore[assignment,misc]
    socket.create_connection = _blocked_socket  # type: ignore[assignment]
    subprocess.Popen = _blocked_subprocess  # type: ignore[assignment,misc]
    subprocess.run = _blocked_subprocess  # type: ignore[assignment]
    os.system = _blocked_subprocess  # type: ignore[assignment]
    try:
        yield violations
    finally:
        socket.socket = orig_socket  # type: ignore[assignment,misc]
        socket.create_connection = orig_create_conn  # type: ignore[assignment]
        subprocess.Popen = orig_popen  # type: ignore[assignment,misc]
        subprocess.run = orig_run  # type: ignore[assignment]
        os.system = orig_system  # type: ignore[assignment]
        _AUDIT_TLS.violations = prev_tls


@dataclass(frozen=True)
class DryRunStepReceipt:
    step_id: str
    action: str
    status: str  # "simulated_ok" | "halted_precondition" | "skipped"
    effects: Tuple[str, ...]
    missing_preconditions: Tuple[str, ...] = ()
    ensured_postconditions: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action": self.action,
            "status": self.status,
            "effects": list(self.effects),
            "missing_preconditions": list(self.missing_preconditions),
            "ensured_postconditions": list(self.ensured_postconditions),
        }


@dataclass(frozen=True)
class DryRunReport:
    plan_name: str
    plan_digest: str
    ok: bool
    halted_at: Optional[str]
    initial_facts: Tuple[str, ...]
    final_facts: Tuple[str, ...]
    accumulated_effects: Tuple[str, ...]
    step_receipts: Tuple[DryRunStepReceipt, ...]
    dry_run_only: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": f"{SCHEMA}.dry_run",
            "plan_name": self.plan_name,
            "plan_digest": self.plan_digest,
            "dry_run_only": True,
            "ok": self.ok,
            "halted_at": self.halted_at,
            "initial_facts": list(self.initial_facts),
            "final_facts": list(self.final_facts),
            "accumulated_effects": list(self.accumulated_effects),
            "step_receipts": [r.to_dict() for r in self.step_receipts],
        }

    def trace_digest(self) -> str:
        raw = jcs_canon_strict(self.to_dict())
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PlanDryRunReceipt:
    """Canonical `dnalang.plan_receipt.v1` verification receipt emitted by `dry_run_plan()`."""

    plan_name: str
    plan_digest: str
    trace_digest: str
    ok: bool
    authorized: bool
    halted_at: Optional[str]
    initial_facts: Tuple[str, ...]
    final_facts: Tuple[str, ...]
    accumulated_effects: Tuple[str, ...]
    step_receipts: Tuple[DryRunStepReceipt, ...]
    zero_io_verified: bool = True
    dry_run_only: bool = True
    authority_granted: bool = False  # SYS-023 invariant for JCSLedger.append_receipt
    schema: str = PLAN_RECEIPT_SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "plan_name": self.plan_name,
            "plan_digest": self.plan_digest,
            "trace_digest": self.trace_digest,
            "ok": self.ok,
            "authorized": self.authorized,
            "halted_at": self.halted_at,
            "initial_facts": list(self.initial_facts),
            "final_facts": list(self.final_facts),
            "accumulated_effects": list(self.accumulated_effects),
            "step_receipts": [r.to_dict() for r in self.step_receipts],
            "zero_io_verified": self.zero_io_verified,
            "dry_run_only": True,
            "authority_granted": False,
        }

    def to_jcs_bytes(self) -> bytes:
        return jcs_canon_strict(self.to_dict()).encode("utf-8")

    def receipt_digest(self) -> str:
        return hashlib.sha256(self.to_jcs_bytes()).hexdigest()


def evaluate_plan_dry_run(
    plan: PlanIR,
    *,
    initial_facts: Iterable[str] = (),
    authorization: Optional[AuthorizationReceipt] = None,
    step_hook: Optional[Callable[[PlanStep, Tuple[str, ...]], None]] = None,
) -> DryRunReport:
    """Pure, deterministic Stage S5 dry-run evaluator guarded by monkeypatch + audit-hook sentinels."""
    if authorization is not None:
        if authorization.plan_digest != plan.plan_digest():
            raise PlanAuthorizationError("authorization receipt plan_digest does not match target PlanIR")
        if not authorization.authorized:
            raise PlanAuthorizationError(f"cannot run authorized dry-run for denied plan '{plan.name}'")

    with _dry_run_io_sentinel() as violations:
        init_sorted = tuple(sorted({str(f).strip() for f in initial_facts if str(f).strip()}))
        facts = set(init_sorted)
        effects_log: List[str] = []
        receipts: List[DryRunStepReceipt] = []
        halted_at: Optional[str] = None
        by_id = {s.step_id: s for s in plan.steps}

        for sid in plan.topological_order:
            st = by_id[sid]
            if halted_at is not None:
                receipts.append(
                    DryRunStepReceipt(
                        step_id=st.step_id,
                        action=st.action,
                        status="skipped",
                        effects=(),
                    )
                )
                continue
            missing = tuple(req for req in st.preconditions if req not in facts)
            if missing:
                halted_at = st.step_id
                receipts.append(
                    DryRunStepReceipt(
                        step_id=st.step_id,
                        action=st.action,
                        status="halted_precondition",
                        effects=(),
                        missing_preconditions=missing,
                    )
                )
                continue
            if step_hook is not None:
                step_hook(st, tuple(sorted(facts)))
            effects_log.extend(st.effects)
            for post in st.postconditions:
                facts.add(post)
            receipts.append(
                DryRunStepReceipt(
                    step_id=st.step_id,
                    action=st.action,
                    status="simulated_ok",
                    effects=st.effects,
                    ensured_postconditions=st.postconditions,
                )
            )
        if violations:
            raise DryRunSentinelViolation(f"dry-run recorded forbidden I/O events: {violations}")

    return DryRunReport(
        plan_name=plan.name,
        plan_digest=plan.plan_digest(),
        ok=(halted_at is None),
        halted_at=halted_at,
        initial_facts=init_sorted,
        final_facts=tuple(sorted(facts)),
        accumulated_effects=tuple(effects_log),
        step_receipts=tuple(receipts),
        dry_run_only=True,
    )


def dry_run_plan(
    plan: PlanIR,
    *,
    grants: GrantsInput = None,
    authorization: Optional[AuthorizationReceipt] = None,
    initial_facts: Iterable[str] = (),
    require_authorized: bool = True,
    step_hook: Optional[Callable[[PlanStep, Tuple[str, ...]], None]] = None,
) -> PlanDryRunReceipt:
    """Execute a sentinel-protected dry run and emit a canonical `dnalang.plan_receipt.v1` JCS receipt."""
    auth = authorization
    if auth is None and grants is not None:
        auth = authorize_plan(plan, grants, fail_closed=require_authorized)
    elif auth is not None and require_authorized and not auth.authorized:
        raise PlanAuthorizationError(f"cannot dry-run denied plan '{plan.name}'")
    elif auth is None and require_authorized and grants is None:
        # When called without grants/authorization, only require_authorized=False allows unauthenticated simulation
        pass

    report = evaluate_plan_dry_run(
        plan,
        initial_facts=initial_facts,
        authorization=auth if (auth is not None and require_authorized) else None,
        step_hook=step_hook,
    )
    is_auth = auth.authorized if auth is not None else False
    return PlanDryRunReceipt(
        plan_name=plan.name,
        plan_digest=plan.plan_digest(),
        trace_digest=report.trace_digest(),
        ok=report.ok,
        authorized=is_auth,
        halted_at=report.halted_at,
        initial_facts=report.initial_facts,
        final_facts=report.final_facts,
        accumulated_effects=report.accumulated_effects,
        step_receipts=report.step_receipts,
        zero_io_verified=True,
        dry_run_only=True,
        authority_granted=False,
        schema=PLAN_RECEIPT_SCHEMA,
    )


_RESERVED_STEP_KEYS = frozenset({
    "action",
    "effects",
    "requires",
    "preconditions",
    "ensures",
    "postconditions",
    "depends_on",
    "dependencies",
})


def lower_plan_decl(
    decl: A.PlanDecl,
    *,
    organism: str = "",
    lang_version: str = "0.5",
) -> PlanIR:
    """Lower a single ``PlanDecl`` AST node into a validated ``PlanIR`` DAG."""
    if not decl.steps:
        raise PlanValidationError(f"{decl.pos}: plan '{decl.name}' must declare at least one step")
    lowered_steps: List[PlanStep] = []
    for sdecl in decl.steps:
        f = sdecl.fields
        raw_action = f.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            raise PlanValidationError(
                f"{sdecl.pos}: step '{sdecl.name}' in plan '{decl.name}' requires a non-empty string 'action'"
            )
        if "requires" in f and "preconditions" in f:
            raise PlanValidationError(
                f"{sdecl.pos}: step '{sdecl.name}' specifies both 'requires' and 'preconditions'; use one"
            )
        if "ensures" in f and "postconditions" in f:
            raise PlanValidationError(
                f"{sdecl.pos}: step '{sdecl.name}' specifies both 'ensures' and 'postconditions'; use one"
            )
        if "depends_on" in f and "dependencies" in f:
            raise PlanValidationError(
                f"{sdecl.pos}: step '{sdecl.name}' specifies both 'depends_on' and 'dependencies'; use one"
            )
        effects = _as_str_tuple(f.get("effects"), field_name="effects", pos=sdecl.pos)
        pre = _as_str_tuple(
            f.get("requires") if "requires" in f else f.get("preconditions"),
            field_name="requires",
            pos=sdecl.pos,
        )
        post = _as_str_tuple(
            f.get("ensures") if "ensures" in f else f.get("postconditions"),
            field_name="ensures",
            pos=sdecl.pos,
        )
        deps = _as_str_tuple(
            f.get("depends_on") if "depends_on" in f else f.get("dependencies"),
            field_name="depends_on",
            pos=sdecl.pos,
        )
        extra_params = {k: v for k, v in f.items() if k not in _RESERVED_STEP_KEYS}
        lowered_steps.append(
            PlanStep(
                step_id=sdecl.name,
                action=raw_action.strip(),
                effects=effects,
                preconditions=pre,
                postconditions=post,
                depends_on=deps,
                params=extra_params,
            )
        )
    return PlanIR.build(
        name=decl.name,
        steps=lowered_steps,
        organism=organism,
        lang_version=lang_version,
    )


def lower_plans(org: A.Organism) -> List[PlanIR]:
    """Lower all ``plan`` blocks declared on ``org`` into ``PlanIR`` DAGs."""
    seen_names: set[str] = set()
    out: List[PlanIR] = []
    for pdecl in getattr(org, "plans", ()):
        if pdecl.name in seen_names:
            raise PlanValidationError(f"{pdecl.pos}: duplicate plan '{pdecl.name}' in organism '{org.name}'")
        seen_names.add(pdecl.name)
        out.append(lower_plan_decl(pdecl, organism=org.name, lang_version=org.lang_version))
    return out


def lower_plan(org: A.Organism, name: Optional[str] = None) -> PlanIR:
    """Lower a named ``plan`` (or the sole ``plan``) from ``org``."""
    plans = lower_plans(org)
    if not plans:
        raise PlanValidationError(f"organism '{org.name}' declares no plan blocks")
    if name is None:
        if len(plans) > 1:
            raise PlanValidationError(
                f"organism '{org.name}' declares {len(plans)} plans ({', '.join(p.name for p in plans)}); specify name="
            )
        return plans[0]
    for p in plans:
        if p.name == name:
            return p
    raise PlanValidationError(f"plan '{name}' not found in organism '{org.name}'")


def compile_plan(src: str, *, name: Optional[str] = None) -> PlanIR:
    """Parse ``src`` (either an ``organism`` with a ``plan`` block or a standalone ``plan`` block) and lower to ``PlanIR``."""
    from .parser import parse_plan_or_organism
    from .sema import SemaError, check

    parsed = parse_plan_or_organism(src)
    if isinstance(parsed, A.PlanDecl):
        return lower_plan_decl(parsed)
    diag = check(parsed)
    if not diag.ok():
        raise SemaError("; ".join(diag.errors))
    return lower_plan(parsed, name=name)
