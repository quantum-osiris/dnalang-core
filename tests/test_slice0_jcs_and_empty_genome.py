"""Phase 1 Slice 0 additive regressions: empty-genome lowering, historical nanosecond ledger
backward compatibility vs. strict_int53 cross-runtime JCS, broken rfc8785 stub detection,
reserved envelope key protection, and Termux no-os.link invariant."""
from __future__ import annotations

import ast as py_ast
from pathlib import Path
import sys
import types

import pytest

from dnalang import (
    JCS_VERSION,
    JCSLedger,
    Ledger,
    LedgerIntegrityError,
    MAX_SAFE_INT,
    Trigger,
    append_versioned,
    jcs_canon,
    jcs_canon_strict,
    lower,
    parse,
)
from dnalang.action_dsl import DSLError, parse_sexpr, validate
from dnalang.regulation import METRIC_ABSENT


def test_empty_genome_plan_organism_lowers_cleanly() -> None:
    org = parse('lang dna 0.5; organism PlanOnly { plan P { step s1 { action: "noop" } } }')
    circ = lower(org)
    assert circ.n_qubits == 0
    assert circ.n_cbits == 0
    assert circ.ops == []


def test_historical_ledger_verify_accepts_nanosecond_timestamps_while_strict_int53_rejects(
    tmp_path: Path,
) -> None:
    ns_ts = 1_798_400_000_123_456_789  # > 2^53 - 1 (9007199254740991)
    assert ns_ts > MAX_SAFE_INT

    # Historical base Ledger (v1/v2) records with nanosecond integers remain 100% verifiable
    led_path = tmp_path / "runs.jsonl"
    base = Ledger(led_path)
    base.append("qpu_result", {"ts_ns": ns_ts, "job_id": "hist-001"})
    append_versioned(base, "qpu_metric", {"ts_ns": ns_ts, "shots": 4096}, version=2)
    assert base.verify() is None
    assert JCSLedger(led_path).verify() is None

    # Cross-runtime JCS schemas (strict_int53=True / jcs_canon_strict) enforce ±(2^53 - 1)
    assert jcs_canon_strict({"ok": MAX_SAFE_INT, "min": -MAX_SAFE_INT}) == (
        f'{{"min":{-MAX_SAFE_INT},"ok":{MAX_SAFE_INT}}}'
    )
    for unsafe in (MAX_SAFE_INT + 1, -(MAX_SAFE_INT + 1), ns_ts):
        with pytest.raises(LedgerIntegrityError, match="safe integer bound"):
            jcs_canon({"ts_ns": unsafe}, strict_int53=True)
        with pytest.raises(LedgerIntegrityError, match="safe integer bound"):
            jcs_canon_strict({"nested": [unsafe]})


def test_jcs_ledger_rejects_reserved_envelope_clobbering(tmp_path: Path) -> None:
    led = JCSLedger(tmp_path / "jcs.jsonl")
    for reserved in ("prev", "ts", "kind", "hash"):
        with pytest.raises(LedgerIntegrityError, match="reserved ledger envelope"):
            led.append("EVT", {reserved: "forged"})
        with pytest.raises(LedgerIntegrityError, match="reserved ledger envelope"):
            append_versioned(led, "EVT", {reserved: "forged"}, version=JCS_VERSION)


def test_jcs_canon_rejects_broken_rfc8785_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_no_dumps = types.ModuleType("rfc8785")
    monkeypatch.setitem(sys.modules, "rfc8785", stub_no_dumps)
    with pytest.raises(LedgerIntegrityError, match="missing callable dumps"):
        jcs_canon({"a": 1})

    stub_unsorted = types.ModuleType("rfc8785")
    stub_unsorted.dumps = lambda _obj: b'{"b":1,"a":0}'  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rfc8785", stub_unsorted)
    with pytest.raises(LedgerIntegrityError, match="unexpected probe output"):
        jcs_canon({"a": 1})


def test_behavioral_tightening_missing_metric_and_action_dsl_fail_closed() -> None:
    # Explicit guardrail check: missing-metric triggers do NOT fire, and action_dsl validate() fails closed
    trig = Trigger.parse("when fidelity < 0.95")
    assert trig.fires(1, {}, set(), set()) is False
    assert trig.decide(1, {}, set(), set()).denied == METRIC_ABSENT

    with pytest.raises(DSLError):
        validate(parse_sexpr("(emit)"))
    with pytest.raises(DSLError):
        validate(parse_sexpr("(adjust gain not_a_number)"))


def test_termux_portability_zero_os_link_calls_in_dnalang() -> None:
    pkg_root = Path(__file__).resolve().parents[1] / "dnalang"
    offenders = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        tree = py_ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in py_ast.walk(tree):
            if isinstance(node, py_ast.Attribute) and node.attr == "link":
                if isinstance(node.value, py_ast.Name) and node.value.id == "os":
                    offenders.append(f"{py_file.relative_to(pkg_root)}:{node.lineno}")
    assert offenders == [], f"Android/Termux forbids os.link; found in: {offenders}"
