"""`dnalang system check | plan | dry-run`. Output goes to stdout; nothing else is written."""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict

from .authorize import authorize
from .check import check_system
from .dryrun import LocalDryRunAdapter, Rejected, dry_run, prepare
from .plan import lower_system
from .syntax import SystemSyntaxError, parse_system, tokenize


def add_parser(sub) -> None:
    p = sub.add_parser("system", help="system-v1 specifications: check, plan, dry-run")
    actions = p.add_subparsers(dest="action", required=True)
    for name in ("check", "plan", "dry-run"):
        q = actions.add_parser(name)
        q.add_argument("file")
        if name != "check":
            q.add_argument("--contract", action="append", default=[], metavar="ID=PATH",
                           help="bind the bytes of a contract document into the plan")
        if name == "dry-run":
            q.add_argument("--principal", required=True)
            q.add_argument("--facts", help='JSON object of facts; write a duration as {"duration": "300s"}')
            q.add_argument("--fail", action="append", default=[], metavar="WORKFLOW.STEP",
                           help="simulate a failure of this step")


def _unique(pairs) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"key {k!r} is given twice")
        out[k] = v
    return out


def _no_float(text: str):
    raise ValueError(f"{text} is not a whole number; facts have no floating-point values")


def read_facts(text: str) -> Dict[str, Any]:
    raw = json.loads(text, object_pairs_hook=_unique, parse_float=_no_float, parse_constant=_no_float)
    if not isinstance(raw, dict):
        raise ValueError("facts must be a JSON object")
    out: Dict[str, Any] = {}
    for name, v in raw.items():
        if isinstance(v, dict) and set(v) == {"duration"} and isinstance(v["duration"], str):
            toks = tokenize(v["duration"])
            if len(toks) != 2 or toks[0].kind != "DURATION":
                raise ValueError(f"fact {name!r}: {v['duration']!r} is not a duration such as 300s")
            v = Fraction(toks[0].value)
        elif not isinstance(v, (str, int, bool)):
            raise ValueError(f"fact {name!r} must be a string, a whole number, true, false or a duration")
        out[name] = v
    return out


def _show(obj: Any) -> None:
    print(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False))


def run(a) -> int:
    """0: valid, or allowed and completed. 1: invalid, denied, or a simulated step failed."""
    try:
        result = check_system(parse_system(Path(a.file).read_text(encoding="utf-8")))
        for d in result.diagnostics:
            print(f"error: {d}")
        if result.typed is None:
            return 1
        if a.action == "check":
            print("ok")
            return 0
        contracts = {}
        for item in a.contract:
            name, eq, path = item.partition("=")
            if not eq:
                sys.exit(f"error: --contract takes ID=PATH, got {item!r}")
            contracts[name] = Path(path).read_bytes()
        plan = lower_system(result.typed, contracts=contracts)
        if a.action == "plan":
            _show(plan.data())
            print(f"// plan_sha256 {plan.sha256}")
            return 0
        facts = read_facts(Path(a.facts).read_text(encoding="utf-8")) if a.facts else {}
        decision = authorize(plan, a.principal, facts=facts)
        if not decision.allowed:
            _show(decision.data())
            print(f"// denied; authorization_sha256 {decision.sha256}")
            return 1
        receipt = dry_run(prepare(plan, decision), LocalDryRunAdapter(a.fail))
        _show(receipt.data())
        print(f"// SIMULATED; nothing was executed; receipt_sha256 {receipt.sha256}")
        return 0 if all(w["outcome"] == "COMPLETED" for w in receipt.data()["workflows"]) else 1
    except (SystemSyntaxError, Rejected, ValueError, OSError) as e:
        sys.exit(f"error: {e}")
