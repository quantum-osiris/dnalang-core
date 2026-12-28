"""Preparing a plan and running it dry.

A dry run asks an adapter what it would have called, in dependency order, and writes a receipt. While the adapter
runs, an audit hook refuses everything Python reports about the outside world: files, sockets, processes, new threads,
SQLite, ctypes and so on. The policy is deny by default, so an event this module has never heard of is refused too.
It sees what goes through Python's audit events. It does not see native code that makes system calls of its own,
writes to a descriptor that is already open (print, for one), or a clock being read; receipts hold nothing an adapter
could have taken from a clock, since all it returns is whether the simulated call succeeded."""
from __future__ import annotations

import _thread
import heapq
import json
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Protocol, Tuple

from .authorize import AUTHORIZATION_SCHEMA, Authorization
from .plan import PLAN_SCHEMA, Plan, canonical, compiler_version, digest

RECEIPT_SCHEMA = "dnalang.dry_run_receipt.v1"
ADAPTER_CONTRACT = "dnalang.adapter.local_dry_run.v1"

# Audit events of ordinary computation. Nothing here reaches outside the interpreter.
ALLOWED_EVENTS = frozenset({
    "builtins.id", "code.__new__", "compile", "exec", "function.__new__", "object.__delattr__", "object.__getattr__",
    "object.__setattr__", "sys._getframe", "sys._getframemodulename",
})


class Rejected(ValueError):
    """A plan that may not be prepared or run. `code` is stable."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


class SentinelViolation(RuntimeError):
    """The adapter tried to reach outside the dry run. There is no receipt for such a run."""

    def __init__(self, events: List[str]):
        self.events = events
        super().__init__(f"dry run stopped: the adapter caused {', '.join(events)}")


class Adapter(Protocol):
    contract: str

    def simulate(self, call: Dict[str, Any]) -> bool: ...     # whether the simulated call succeeded


class LocalDryRunAdapter:
    """Records the calls it is asked for, in memory. `fail` names steps ("workflow.step") to report as failed."""
    contract = ADAPTER_CONTRACT

    def __init__(self, fail: Iterable[str] = ()):
        self.fail, self.calls = frozenset(fail), []

    def simulate(self, call: Dict[str, Any]) -> bool:
        self.calls.append(call)
        return f"{call['workflow']}.{call['step']}" not in self.fail


@dataclass(frozen=True)
class PreparedPlan:
    plan: Plan
    authorization: Authorization
    contract: str
    order: Tuple[Tuple[str, Tuple[str, ...]], ...]       # workflow -> its steps in the order they run


@dataclass(frozen=True)
class Receipt:
    canonical: bytes

    @property
    def sha256(self) -> str:
        return digest(self.canonical)

    def data(self) -> Dict[str, Any]:
        return json.loads(self.canonical)


def schedule(steps: List[dict]) -> Tuple[str, ...]:
    """Kahn's algorithm with the ready steps taken in name order, so the order depends on the plan alone."""
    waiting = {s["id"]: len(s["after"]) for s in steps}
    then: Dict[str, List[str]] = {s["id"]: [] for s in steps}
    for s in steps:
        for a in s["after"]:
            then[a].append(s["id"])
    ready = [i for i, n in waiting.items() if n == 0]
    heapq.heapify(ready)
    out = []
    while ready:
        i = heapq.heappop(ready)
        out.append(i)
        for t in then[i]:
            waiting[t] -= 1
            if waiting[t] == 0:
                heapq.heappush(ready, t)
    if len(out) != len(steps):
        raise Rejected("PLAN_NOT_SCHEDULABLE", "the plan's steps wait for each other")
    return tuple(out)


def _check_binding(plan: Plan, authorization: Authorization) -> None:
    a = authorization.data()
    if a["schema"] != AUTHORIZATION_SCHEMA or a["plan_schema"] != PLAN_SCHEMA:
        raise Rejected("SCHEMA_MISMATCH", "the authorization is not for this plan format")
    if a["plan_sha256"] != plan.sha256:
        raise Rejected("PLAN_HASH_MISMATCH", "the authorization is for another plan")
    if a["compiler"] != compiler_version():
        raise Rejected("COMPILER_MISMATCH", f"the authorization was made by {a['compiler']}")
    if a["allow"] is not True:
        raise Rejected("NOT_AUTHORIZED", "; ".join(f"{r['code']} {r['subject']}".strip() for r in a["reasons"]))


def prepare(plan: Plan, authorization: Authorization, adapter: Any = LocalDryRunAdapter) -> PreparedPlan:
    """Check that the authorization allows exactly this plan and that the adapter speaks a contract this version
    knows, and fix the order of the steps. Changes nothing."""
    _check_binding(plan, authorization)
    contract = getattr(adapter, "contract", None)
    if contract != ADAPTER_CONTRACT:
        raise Rejected("ADAPTER_CONTRACT_UNKNOWN", f"expected {ADAPTER_CONTRACT}, got {contract!r}")
    return PreparedPlan(plan, authorization, contract, tuple((w["id"], schedule(w["steps"])) for w in plan.data()["workflows"]))


def dry_run(prepared: PreparedPlan, adapter: Any = None) -> Receipt:
    """Simulate a prepared plan and return its receipt. A step whose simulated call fails stops every step that
    depends on it; steps that do not depend on it still run. The receipt is a function of the plan, the
    authorization and which steps the adapter reported as failed."""
    adapter = LocalDryRunAdapter() if adapter is None else adapter
    fresh = prepare(prepared.plan, prepared.authorization, adapter)      # not trusted: worked out again
    if fresh != prepared:
        raise Rejected("PREPARED_PLAN_MISMATCH", "the prepared plan is not what prepare returns for its parts")
    workflows = []
    for w, (_, order) in zip(prepared.plan.data()["workflows"], prepared.order):
        steps, stopped, rows = {s["id"]: s for s in w["steps"]}, set(), []
        for i in order:
            s = steps[i]
            if stopped & set(s["after"]):
                status = "SKIPPED"
            else:
                with _sentinels() as events:
                    ok = adapter.simulate({"workflow": w["id"], "step": i, "call": s["call"], "inputs": s["inputs"]})
                if events:                                                # also when the adapter swallowed the refusal
                    raise SentinelViolation(events)
                if ok is not True and ok is not False:
                    raise Rejected("ADAPTER_RESULT_INVALID", f"simulate returned {type(ok).__name__}, not a bool")
                status = "SIMULATED" if ok else "SIMULATED_FAILURE"
            if status != "SIMULATED":
                stopped.add(i)
            rows.append({"id": i, "call": s["call"], "status": status})
        workflows.append({"id": w["id"], "outcome": "ABORTED" if stopped else "COMPLETED", "steps": rows})
    decision = prepared.authorization.data()
    return Receipt(canonical({
        "schema": RECEIPT_SCHEMA, "label": "SIMULATED", "hardware": False, "executed": False,
        "plan_schema": PLAN_SCHEMA, "plan_sha256": prepared.plan.sha256,
        "authorization_sha256": prepared.authorization.sha256, "authorization_mode": decision["mode"],
        "principal": decision["principal"], "invariants": decision["invariants"],
        "compiler": compiler_version(), "adapter_contract": prepared.contract,
        "side_effects_allowed": [], "workflows": workflows,
    }))


# ── sentinels ─────────────────────────────────────────────────────────────────

_watch = threading.local()
_hooked = threading.Lock()


def _hook(event: str, args: tuple) -> None:
    events = getattr(_watch, "events", None)
    if events is not None and event not in ALLOWED_EVENTS:
        events.append(event)
        raise PermissionError(f"{event} is not allowed in a dry run")


def _report_new_threads() -> None:
    """Python 3.12 began to report the start of a thread. Before it, a thread started by an adapter would leave the
    watched thread unseen, so give the older versions the same event."""
    start = _thread.start_new_thread

    def start_new_thread(function, args, *kwargs):
        sys.audit("_thread.start_new_thread", function, args, *kwargs)
        return start(function, args, *kwargs)
    _thread.start_new_thread = threading._start_new_thread = start_new_thread


@contextmanager
def _sentinels():
    """Refuse outside effects on this thread. Python cannot remove an audit hook, so the hook is added once, by the
    first dry run in the process, and does nothing outside this block."""
    if _hooked.acquire(blocking=False):                  # never released: it records that the hook is in place
        if sys.version_info < (3, 12):
            _report_new_threads()
        sys.addaudithook(_hook)
    _watch.events = events = []
    try:
        yield events
    except Exception:                                    # the refusal, or whatever the adapter made of it
        if not events:
            raise
    finally:
        _watch.events = None
