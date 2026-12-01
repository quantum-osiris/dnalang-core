"""LCID / PCID: canonical bytes, semantic sensitivity, invariance, DD-parity claims, PCID binding."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest
import rfc8785

from dnalang import (
    CalibrationSnapshot, JCSLedger, LCIDCanonicalizationError, PCIDVerificationError,
    analyze_dd_parity, append_receipt, compute_and_verify_lcid, exact_angle, lcid_of,
    lower_and_verify_pcid, parse, project_logical_organism, verify_pcid_artifact,
)

EX = Path(__file__).resolve().parent.parent / "examples"
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "lcid_golden.json"


def org(body: str, genome: str = "g() @ [0, 1];", name: str = "T", meta: str = "", fitness: str = "") -> object:
    return parse(f"organism {name} {{ {meta} gene g() on a, b {{ {body} }} genome {{ {genome} }} {fitness} }}")


BELL = "helix a; bond a, b; cleave a -> ca; cleave b -> cb;"


def test_canonical_bytes_match_hand_written_oracle() -> None:
    # Written by hand from the normative schema, not produced by the implementation.
    expected = (b'{"n_cbits":2,"n_qubits":2,"ops":['
                b'{"kind":"gate","name":"h","params":[],"qubits":[0]},'
                b'{"kind":"gate","name":"cx","params":[],"qubits":[0,1]},'
                b'{"cbit":0,"kind":"measure","qubits":[0]},'
                b'{"cbit":1,"kind":"measure","qubits":[1]}],"schema":"osiris.dnalang.lcid.v1"}')
    lcid, data = lcid_of(org(BELL))
    assert data == expected
    assert lcid == hashlib.sha256(expected).hexdigest()


def test_golden_fixtures_for_examples() -> None:
    """Pinned LCIDs; the same file is checked on Node Alpha (ARM64 Termux) by scripts/cross_substrate_lcid.sh."""
    golden = json.loads(GOLDEN.read_text())
    for name, want in golden["lcids"].items():
        assert lcid_of(parse((EX / name).read_text()))[0] == want, name


def test_volatile_metadata_excluded() -> None:
    a = lcid_of(org(BELL))[0]
    assert lcid_of(org(BELL, name="Other", meta='meta { node: "alpha", window: 3 }', fitness="fitness f;"))[0] == a
    assert lcid_of(org("helix  a ;\n\n bond a,b; cleave a -> x; cleave b -> y;"))[0] == a  # whitespace, cbit names


def test_policy_flag_does_not_change_identity() -> None:
    o = org("wait(100ns) a; echo(X) a; wait(100ns) a; cleave a -> c; cleave b -> d;")
    assert compute_and_verify_lcid(o).lcid == compute_and_verify_lcid(o, enforce_dd_parity=False).lcid


@pytest.mark.parametrize("variant", [
    "bond a, b; helix a; cleave a -> ca; cleave b -> cb;",              # gate order
    "helix a; bond b, a; cleave a -> ca; cleave b -> cb;",              # control/target swap
    "helix a; bond a, b; cleave b -> cb; cleave a -> ca;",              # measurement mapping
    "helix a; cz a, b; cleave a -> ca; cleave b -> cb;",                # different 2Q gate
    "helix a; bond a, b; wait(1ns) a; cleave a -> ca; cleave b -> cb;", # timing
    "helix a; bond a, b; cleave a -> ca;",                              # dropped measurement
])
def test_semantic_mutations_change_lcid(variant: str) -> None:
    assert lcid_of(org(variant))[0] != lcid_of(org(BELL))[0]


def test_register_assignment_changes_lcid() -> None:
    assert lcid_of(org(BELL, genome="g() @ [1, 0];"))[0] != lcid_of(org(BELL))[0]


def test_angles_exact_no_folding_no_rounding() -> None:
    base = lcid_of(org("rz(0) a; cleave a -> c;"))[0]
    assert lcid_of(org("rz(-0.0) a; cleave a -> c;"))[0] == base            # -0 == +0: provably same operator
    assert lcid_of(org("rz(2 * pi()) a; cleave a -> c;"))[0] != base        # not folded mod 2pi
    near = lcid_of(org("rz(0.1) a; cleave a -> c;"))[0]
    assert lcid_of(org("rz(0.1 + 0.0000000000001) a; cleave a -> c;"))[0] != near  # not rounded
    assert exact_angle(0.1) == (0.1).hex()
    with pytest.raises(LCIDCanonicalizationError):
        exact_angle(float("nan"))


def test_duration_units_are_exact_rationals() -> None:
    a = lcid_of(org("wait(160ns) a; cleave a -> c;"))[0]
    assert lcid_of(org("wait(0.16us) a; cleave a -> c;"))[0] == a            # same exact value
    assert lcid_of(org("wait(0.00016ms) a; cleave a -> c;"))[0] == a
    doc = project_logical_organism(org("wait(1us / 3) a; cleave a -> c;"))
    assert doc["ops"][0]["duration_s"] == "1/3000000"


def test_invalid_programs_emit_no_lcid() -> None:
    with pytest.raises(LCIDCanonicalizationError, match="EMPTY_LOGICAL_GENOME"):
        lcid_of(org("barrier a, b;"))
    with pytest.raises(Exception):
        lcid_of(org("helix q9;"))                                         # undeclared port
    with pytest.raises(LCIDCanonicalizationError, match="same qubit"):
        lcid_of(org(BELL, genome="g() @ [0, 0];"))


def test_unknown_statement_rejected() -> None:
    o = org(BELL)

    class Teleport:
        qubits = ["a"]
    o.genes[0].body.append(Teleport())
    with pytest.raises(LCIDCanonicalizationError, match="AST_UNKNOWN_NODE"):
        project_logical_organism(o)


def test_source_digest_is_separate_from_lcid() -> None:
    src = (EX / "bell.dna").read_bytes()
    r = compute_and_verify_lcid(parse(src.decode()), source_bytes=src)
    assert r.source_sha256 == hashlib.sha256(src).hexdigest() != r.lcid
    assert r.authority_granted is False


# ---------------------------------------------------------------- DD parity
@pytest.mark.parametrize("body,ok,code", [
    ("echo(X) a; echo(X) a; cleave a -> c;", True, None),
    ("echo(X) a; cleave a -> c;", False, "DD_ODD_PARITY"),
    ("echo(X) a; echo(Y) a; cleave a -> c;", False, "DD_PRODUCT_NOT_IDENTITY"),  # even but X*Y ~ Z
    ("echo(X) a; echo(Y) a; echo(X) a; echo(Y) a; cleave a -> c;", True, None),  # XY4: (XY)^2 ~ I
    ("echo(X) a; echo(X) b; echo(X) a; cleave a -> c;", False, "DD_ODD_PARITY"),  # per-port
])
def test_dd_parity_claims(body: str, ok: bool, code) -> None:
    rep = analyze_dd_parity(project_logical_organism(org(body)))
    assert rep.ok is ok
    assert "SEQUENCE_INVARIANT_ONLY" in rep.claim and "not a noise-suppression" in rep.claim
    if code:
        assert any(code in v for v in rep.violations)


def test_dd_reports_interleaved_gates_not_identity_proof() -> None:
    rep = analyze_dd_parity(project_logical_organism(org("echo(X) a; rx(0.3) a; echo(X) a; cleave a -> c;")))
    assert rep.ok and rep.qubits[0].interleaved_gates == 1


def test_dd_ideal_identity_checked_independently_with_matrices() -> None:
    import numpy as np
    X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]])
    for seq, want in (("XYXY", True), ("XY", False), ("XX", True), ("XYYX", True)):
        U = np.eye(2)
        for s in seq:
            U = (X if s == "X" else Y) @ U
        is_id = bool(abs(abs(np.trace(U)) - 2) < 1e-12)           # identity up to global phase
        body = " ".join(f"echo({s}) a;" for s in seq) + " cleave a -> c;"
        assert analyze_dd_parity(project_logical_organism(org(body))).ok is want is is_id


def test_dd_enforced_vs_disabled() -> None:
    o = org("echo(X) a; cleave a -> c;")
    assert compute_and_verify_lcid(o).verified is False
    r = compute_and_verify_lcid(o, enforce_dd_parity=False)
    assert r.verified is True and r.dd_ok is False and r.dd_policy == "disabled"


def test_dd_example_xy4x2_passes() -> None:
    assert compute_and_verify_lcid(parse((EX / "dd_staggered_xy4.dna").read_text())).verified


# ---------------------------------------------------------------- PCID
CAL = CalibrationSnapshot("a" * 64, "2026-12-01T17:25:00Z")


def test_pcid_binds_artifact_and_verifies_offline(tmp_path: Path) -> None:
    o = parse((EX / "bell.dna").read_text())
    qasm, r = lower_and_verify_pcid(o)
    assert r.provenance_tier == "SIMULATED" and r.authority_granted is False
    assert verify_pcid_artifact(r, qasm)
    assert not verify_pcid_artifact(r, qasm.replace("cx", "cz"))
    led = JCSLedger(tmp_path / "l")
    append_receipt(led, "PHYSICAL_LOWERING_VERIFIED", r)
    assert led.verify() is None


def test_lcid_stable_pcid_changes_with_physical_choices() -> None:
    o = parse((EX / "bell.dna").read_text())
    _, base = lower_and_verify_pcid(o, backend_name="ibm_fez", calibration=CAL)
    variants = [
        dict(backend_name="ibm_kingston", calibration=CAL),
        dict(backend_name="ibm_fez", calibration=CalibrationSnapshot("b" * 64, CAL.captured_at)),
        dict(backend_name="ibm_fez", calibration=CalibrationSnapshot(CAL.sha256, "2026-12-02T00:00:00Z")),
        dict(backend_name="ibm_fez", calibration=CAL, layout=[5, 6]),
        dict(backend_name="ibm_fez", calibration=CAL, native_gates=["h", "cx", "rz", "sx", "x"]),
        dict(backend_name="ibm_fez", calibration=CAL, gene_barriers=False),
    ]
    for kw in variants:
        _, r = lower_and_verify_pcid(o, **kw)
        assert r.lcid == base.lcid
        assert r.pcid != base.pcid, kw


def test_pcid_fail_closed() -> None:
    o = parse((EX / "bell.dna").read_text())
    with pytest.raises(PCIDVerificationError, match="CALIBRATION_REQUIRED"):
        lower_and_verify_pcid(o, backend_name="ibm_fez")
    with pytest.raises(PCIDVerificationError, match="UNSUPPORTED_TARGET_INSTRUCTION"):
        lower_and_verify_pcid(o, backend_name="ibm_fez", calibration=CAL, native_gates=["cz", "rz", "sx", "x"])
    with pytest.raises(PCIDVerificationError, match="LCID_NOT_VERIFIED"):
        lower_and_verify_pcid(o, expected_lcid="0" * 64)
    with pytest.raises(PCIDVerificationError, match="LAYOUT_DUPLICATE"):
        lower_and_verify_pcid(o, layout=[3, 3])
    with pytest.raises(PCIDVerificationError, match="CALIBRATION_DIGEST"):
        lower_and_verify_pcid(o, backend_name="ibm_fez", calibration=CalibrationSnapshot("zz", CAL.captured_at))
    with pytest.raises(PCIDVerificationError, match="DT_FLOAT"):
        lower_and_verify_pcid(o, dt=2.2e-10)


def test_simulation_never_needs_calibration_and_measure_map_follows_layout() -> None:
    o = parse((EX / "bell.dna").read_text())
    _, r = lower_and_verify_pcid(o, backend_name="aer_simulator", layout=[7, 3])
    assert r.manifest["calibration"] is None
    assert r.manifest["measure_map"] == [[7, 0], [3, 1]]


def test_census_tripwire_catches_dropped_measure(monkeypatch) -> None:
    from dnalang import qc_ir
    orig = qc_ir.Circuit.to_qasm3
    monkeypatch.setattr(qc_ir.Circuit, "to_qasm3",
                        lambda self, *a, **k: "\n".join(ln for ln in orig(self, *a, **k).splitlines() if "measure" not in ln))
    with pytest.raises(PCIDVerificationError, match="CENSUS_MEASURE"):
        lower_and_verify_pcid(parse((EX / "bell.dna").read_text()))


def test_receipts_are_float_free() -> None:
    _, r = lower_and_verify_pcid(parse((EX / "dd_staggered_xy4.dna").read_text()), dt=Fraction(2, 9_000_000_000),
                                 timing_policy="quantize")

    def walk(v):
        assert not isinstance(v, float)
        if isinstance(v, dict):
            [walk(x) for x in v.values()]
        if isinstance(v, (list, tuple)):
            [walk(x) for x in v]
    from dataclasses import asdict
    walk(asdict(r))
    rfc8785.dumps(asdict(r))
