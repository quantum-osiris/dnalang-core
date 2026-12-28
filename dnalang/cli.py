"""dnalang CLI: parse | check | types | lower | qasm | run | rules | regulation | simulate | ir | verify-ledger | trace-lineage | system"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import Ledger, check, lower, parse
from .lexer import LexError
from .parser import ParseError
from .sema import SemaError
from .timing import CompilerContractError


def _load(path: str):
    try:
        return parse(Path(path).read_text())
    except (LexError, ParseError) as e:
        sys.exit(f"error: {e}")


def _invariance(org, max_qubits: int) -> int:
    """0: every angle parameter can move the outcomes · 1: one cannot (abort the sweep) ·
    2: the audit could not certify (not run, or a verdict SymPy could not prove)."""
    from .invariance import audit
    r = audit(org, max_qubits=max_qubits)
    for f in r.findings:
        tag = {"invariant": "error: ", "undetermined": "warning: "}.get(f.verdict, "")
        print(f"{tag}invariance: {f.param}: {f.verdict} ({f.proof})")
    for n in r.not_audited:
        print(f"note: invariance: {n} not audited")
    if r.skipped:
        print(f"warning: invariance audit not run: {r.skipped}"); return 2
    if r.invariant():
        print("error: sweeping an invariant parameter measures nothing; classify it as a mathematical identity")
        return 1
    return 2 if r.undetermined() else 0


# Optional dependency (top-level import name) -> the extra that installs it. The core needs none of them.
OPTIONAL_EXTRAS = {"numpy": "qiskit", "qiskit": "qiskit", "qiskit_aer": "sim", "qiskit_ibm_runtime": "ibm",
                   "networkx": "ibm", "scipy": "qkernel", "sympy": "sym", "openqasm3": "qasm3", "antlr4": "qasm3"}
COMMAND_EXTRAS = {"run": "sim"}


def main(argv=None):
    try:
        return _main(argv)
    except ModuleNotFoundError as e:
        root = (e.name or "").split(".")[0]
        if root not in OPTIONAL_EXTRAS:
            raise
        cmd = (sys.argv[1:] if argv is None else list(argv))[:1]
        extra = COMMAND_EXTRAS.get(cmd[0] if cmd else "", OPTIONAL_EXTRAS[root])
        sys.exit(f"error: this command needs the optional dependency {root!r}, which is not installed; "
                 f"install it with: pip install 'dnalang[{extra}]'")


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="dnalang")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("parse", "check", "types", "lower", "qasm", "run", "rules", "regulation", "simulate", "ir"):
        p = sub.add_parser(name); p.add_argument("file")
        if name == "simulate":
            p.add_argument("--metrics", required=True,
                           help="JSON file: a list with one {metric: number} object per tick")
            p.add_argument("--ticks", type=int)
            p.add_argument("--step-budget", type=int, default=64)
            p.add_argument("--missing-metrics", choices=("deny", "zero"), default="deny",
                           help="a trigger whose metric is missing: deny (does not fire) or zero (reads 0.0, as up to 0.4.0)")
        if name == "run":
            p.add_argument("--shots", type=int, default=1024); p.add_argument("--seed", type=int)
        if name == "qasm":
            p.add_argument("--dt")
            p.add_argument("--timing-policy", choices=("exact", "quantize"), default="exact")
            p.add_argument("--require-dt", action="store_true")
        if name == "check":
            p.add_argument("--invariance", action="store_true",
                           help="symbolic audit: flag angle parameters no outcome can depend on (needs sympy)")
            p.add_argument("--max-qubits", type=int, default=8)
    v = sub.add_parser("verify-ledger"); v.add_argument("path")
    t = sub.add_parser("trace-lineage"); t.add_argument("path"); t.add_argument("genome"); t.add_argument("--run")
    lc = sub.add_parser("lcid"); lc.add_argument("file"); lc.add_argument("--expect"); lc.add_argument("--ledger"); lc.add_argument("--no-dd-parity", action="store_true")
    pc = sub.add_parser("pcid"); pc.add_argument("file"); pc.add_argument("--backend", default="aer_simulator")
    pc.add_argument("--layout"); pc.add_argument("--dt"); pc.add_argument("--timing-policy", choices=("exact", "quantize"), default="exact")
    pc.add_argument("--require-dt", action="store_true"); pc.add_argument("--native-gates")
    pc.add_argument("--calibration-sha256"); pc.add_argument("--calibration-captured-at")
    pc.add_argument("--expect-lcid"); pc.add_argument("--expect-pcid"); pc.add_argument("--qasm-out")
    pc.add_argument("--ledger"); pc.add_argument("--no-dd-parity", action="store_true")
    pc.add_argument("--placement-decision", help="bind an experimental placement decision JSON (emits pcid.v2)")
    from .system_v1.cli import add_parser as add_system_parser
    add_system_parser(sub)
    qr = sub.add_parser("quarantine"); qr.add_argument("target"); qr.add_argument("--quarantine-root"); qr.add_argument("--ledger"); qr.add_argument("--no-dd-parity", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "system":
        from .system_v1.cli import run
        return run(a)
    if a.cmd in ("lcid", "pcid", "quarantine"):
        import json as _json
        from dataclasses import asdict

        from .lcid import CalibrationSnapshot, LCIDCanonicalizationError, PCIDVerificationError
        from .lcid import compute_and_verify_lcid, lower_and_verify_pcid
        from .ledger_version import JCSLedger, append_receipt
        from .quarantine import QuarantineError, inspect_quarantine_payload, stage_and_inspect_quarantine_tree
        led = JCSLedger(Path(a.ledger)) if a.ledger else None
        dd = not a.no_dd_parity

        def emit(obj) -> None:
            print(_json.dumps(asdict(obj), sort_keys=True, indent=2, ensure_ascii=False))

        try:
            if a.cmd == "quarantine":
                tgt = Path(a.target)
                if tgt.is_dir():
                    rep = stage_and_inspect_quarantine_tree(
                        tgt, quarantine_root=Path(a.quarantine_root) if a.quarantine_root else None,
                        ledger=led, enforce_dd_parity=dd)
                    emit(rep)
                    return 0 if rep.admissible else 1
                if tgt.is_symlink() or not tgt.is_file():
                    sys.exit(f"error: quarantine target must be a regular file or directory: {a.target}")
                rec = inspect_quarantine_payload(tgt.read_bytes(), source_label=tgt.name, enforce_dd_parity=dd)
                if led is not None:
                    append_receipt(led, "ARTIFACT_QUARANTINED", rec)
                emit(rec)
                return 0 if rec.admissible else 1
            src = Path(a.file).read_bytes()
            org = _load(a.file)
            if a.cmd == "lcid":
                rec = compute_and_verify_lcid(org, expected_lcid=a.expect, source_bytes=src, enforce_dd_parity=dd)
                if led is not None:
                    append_receipt(led, "LCID_VERIFIED" if a.expect else "LCID_COMPUTED", rec)
                emit(rec)
                return 0 if rec.verified else 1
            cal = None
            if a.calibration_sha256 or a.calibration_captured_at:
                cal = CalibrationSnapshot(a.calibration_sha256 or "", a.calibration_captured_at or "")
            qasm, rec = lower_and_verify_pcid(
                org, backend_name=a.backend,
                layout=[int(x) for x in a.layout.split(",")] if a.layout else None,
                dt=a.dt, timing_policy=a.timing_policy, require_dt=a.require_dt,
                native_gates=a.native_gates.split(",") if a.native_gates else None,
                calibration=cal, expected_lcid=a.expect_lcid, expected_pcid=a.expect_pcid,
                enforce_dd_parity=dd,
                placement_decision=(json.loads(Path(a.placement_decision).read_text(encoding="utf-8"))
                                    if a.placement_decision else None))
            if a.qasm_out:
                Path(a.qasm_out).write_text(qasm, encoding="utf-8")
            if led is not None:
                append_receipt(led, "PHYSICAL_LOWERING_VERIFIED", rec)
            emit(rec)
            return 0 if rec.verified else 1
        except (LCIDCanonicalizationError, PCIDVerificationError, QuarantineError, CompilerContractError,
                LexError, ParseError, SemaError) as e:
            sys.exit(f"error: {e}")

    if a.cmd == "trace-lineage":
        from .evolve.lineage import trace
        if not Path(a.path).is_file():          # Ledger() would create an empty file at a mistyped path
            sys.exit(f"error: no ledger at {a.path}")
        try:
            path = trace(Ledger(Path(a.path)), a.genome, a.run)
        except ValueError as e:
            sys.exit(f"error: {e}")
        for e in path:
            fit = "-" if e["fitness"] is None else f"{e['fitness']:.4f}"
            print(f"gen {e['generation']:>3}  {e['operator']:<12} fitness {fit:>7}  {e['genome']}"
                  + (f"  <- {' + '.join(e['parents'])}" if e["parents"] else "")
                  + (f"  circuit {e['circuit_sha256'][:16]}" if e.get("circuit_sha256") else ""))
        return 0
    if a.cmd == "verify-ledger":
        from .ledger_version import JCSLedger
        bad = JCSLedger(Path(a.path)).verify()
        print("ledger OK" if bad is None else f"ledger BROKEN: {bad}"); return 0 if bad is None else 1
    org = _load(a.file)
    if a.cmd == "parse":
        print(f"organism {org.name}: {len(org.genes)} circuit genes, {len(org.rules)} rule genes, "
              f"{len(org.regulators)} regulator genes, {len(org.genome)} instances, meta={org.meta}"); return 0
    if a.cmd == "types":
        from .typecheck import typecheck
        rep = typecheck(org)
        print(json.dumps(rep.to_dict(), indent=1, sort_keys=True, ensure_ascii=False))
        for i in rep.issues:
            print("error:", i, file=sys.stderr)
        return 0 if rep.ok else 1
    d = check(org)
    for w in d.warnings: print("warning:", w)
    for e in d.errors: print("error:", e)
    if a.cmd == "check" and d.ok() and a.invariance:
        return _invariance(org, a.max_qubits)
    if a.cmd == "check" or d.errors:
        return 0 if d.ok() else 1
    if a.cmd == "simulate":
        from .rules_ir import LowerError, lower_regulation
        from .semantics import SemanticsError, run_regulation
        try:
            graph = lower_regulation(org)
            series = json.loads(Path(a.metrics).read_text())
            if not isinstance(series, list):
                raise SemanticsError("--metrics must hold a JSON list of objects")
            trace = run_regulation(graph, series, a.ticks, step_budget=a.step_budget,
                                   missing_metrics=a.missing_metrics)
        except (LowerError, SemanticsError, ValueError, OSError) as e:
            sys.exit(f"error: {e}")
        print(json.dumps(trace.to_dict(), indent=1, sort_keys=True)); print(f"// sha256 {trace.sha256()}"); return 0
    if a.cmd in ("rules", "regulation", "ir"):
        from .rules_ir import LowerError, lower_all
        try:
            t = lower_all(org)
        except (LowerError, SemaError) as e:
            sys.exit(f"error: {e}")
        if a.cmd == "ir":
            print(json.dumps({k: (v.to_dict() if v is not None and k != "circuit" else
                                  ({"n_qubits": v.n_qubits, "ops": len(v.ops), "sha256": v.sha256()} if v is not None else None))
                              for k, v in t.items()}, indent=1)); return 0
        v = t[a.cmd]
        if v is None:
            sys.exit(f"error: organism has no {a.cmd} target")
        print(json.dumps(v.to_dict(), indent=1)); print(f"// sha256 {v.sha256()}"); return 0
    try:
        circ = lower(org)
    except SemaError as e:
        sys.exit(f"error: {e}")
    if a.cmd == "lower":
        print(f"{circ.n_qubits} qubits, {circ.n_cbits} cbits, {len(circ.ops)} ops, depth {circ.depth()}, 2q {circ.two_qubit_count()}, sha256 {circ.sha256()[:16]}")
        for o in circ.ops: print(" ", o.name, list(o.qubits), list(o.params) if o.params else "", f"{o.duration_s*1e9:.1f}ns" if o.duration_s else "", f"-> c{o.cbit}" if o.cbit is not None else "")
        return 0
    if a.cmd == "qasm":
        try:
            print(circ.to_qasm3(a.dt, timing_policy=a.timing_policy, require_dt=a.require_dt), end="")
        except CompilerContractError as e:
            sys.exit(f"error: {e}")
        return 0
    if a.cmd == "run":
        from .backends import aer
        counts = aer.run([circ], shots=a.shots, seed=a.seed)[0]
        print(json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1])), indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
