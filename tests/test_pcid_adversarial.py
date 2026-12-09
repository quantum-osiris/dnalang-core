"""WP-04 adversarial audit of PCID v2 binding (S117-R1 section 3).

Every forged decision below has its `decision_id` recomputed, so it passes a self-hash check. Each case shows
which deterministic check rejects it: at lowering, or at the verification level that needs the evidence the
attacker cannot forge (the circuit, trusted capability and calibration documents, policy parameters, a trusted
time, a trusted PCID anchor). No case and no input reaches EXECUTION_AUTHORIZED.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import rfc8785

from dnalang import placement as P
from dnalang.lcid import (
    CalibrationSnapshot,
    LCIDCanonicalizationError,
    PCIDVerificationError,
    lower_and_verify_pcid,
    sha256_hex,
    verify_pcid_artifact,
    verify_pcid_placement,
)
from dnalang.lower import lower
from dnalang.parser import parse
from dnalang.pcid_assess import LEVELS, assess_pcid, assess_receipt

HERE = Path(__file__).resolve().parent
EX = HERE.parent / "examples"
GOLDEN = json.loads((HERE / "fixtures" / "pcid_v1_golden.json").read_text(encoding="utf-8"))
CAP = {"schema": P.CAPABILITY_SCHEMA, "backend": "toy7", "n_qubits": 7,
       "coupling": [[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], "native_gates": ["cz", "rz", "sx", "x", "h", "cx"]}
CAP_SHA = P.digest(CAP)
FRESH = {"schema": P.CALIBRATION_SCHEMA, "backend": "toy7", "captured_at": "2026-12-08T11:00:00Z",
         "properties_updated_at": "2026-12-08T10:30:00Z",
         "two_qubit_error": [[0, 1, 0.001], [1, 2, 0.003], [2, 3, 0.003], [2, 5, 0.003], [3, 4, 0.010],
                             [5, 6, 0.020]],
         "readout_error": [[q, 0.01] for q in range(7)], "sx_error": [[q, 0.0003] for q in range(7)]}
CAL = CalibrationSnapshot("a" * 64, "2026-12-08T11:00:00Z")
AS_OF = "2026-12-08T12:05:00Z"
TRUSTED = dict(capability=CAP, fresh=FRESH, as_of=AS_OF)


def _bell():
    return parse((EX / "bell.dna").read_text())


def _decision(**kw):
    args = dict(capability=CAP, interaction=[(0, 1)], n_logical=2, strategy="fresh_calibration",
                decision_time="2026-12-08T12:00:00Z", fresh=FRESH, required_gates=["cx", "h"], enable=True)
    args.update(kw)
    return P.select_placement(**args)


GENUINE = _decision()


def _rehash(doc):
    doc = {k: v for k, v in doc.items() if k != "decision_id"}
    doc["decision_id"] = P.digest(doc)
    return doc


def forge(*edits):
    """Apply (path, value) edits to a copy of the genuine decision and recompute its digest."""
    d = copy.deepcopy(GENUINE)
    for path, value in edits:
        t = d
        for k in path[:-1]:
            t = t[k]
        t[path[-1]] = value
    return _rehash(d)


def select(layout):
    """A forger who also rewrites the ranking so the selection is its own top entry."""
    return (["decision", "selected"], list(layout)), (["decision", "ranked"], [{"layout": list(layout), "score": 1.0}])


def low(decision, **kw):
    return lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=decision, **kw)


def forged_manifest(decision):
    """What an attacker with the pre-WP-04 binder (no circuit, claims or hardware checks) could have recorded."""
    qasm, r = low(GENUINE)
    m = copy.deepcopy(r.manifest)
    m["layout"] = list(decision["decision"]["selected"])
    m["placement"] = {"decision_id": decision["decision_id"], "experimental": True, "schema": P.SCHEMA,
                      "strategy": decision["strategy"], "strategy_validated": False}
    return qasm, m, sha256_hex(rfc8785.dumps(m))


def status(a, level):
    return a.levels[level]["status"]


# --------------------------------------------------------------------------------------------- the genuine path

def test_genuine_decision_reaches_hardware_level_and_never_authorization():
    qasm, r = low(GENUINE, capability=CAP)
    a = assess_receipt(r, qasm, decision=GENUINE, **TRUSTED)
    assert a.highest == "HARDWARE_CONSTRAINTS_VERIFIED", a.levels
    assert status(a, "EXECUTION_AUTHORIZED") == "NOT_GRANTED" and a.authority_granted is False
    assert a.anchored is False and "CONSISTENT_ONLY" in a.levels["DIGEST_VERIFIED"]["reason"]
    anchored = assess_receipt(r, qasm, decision=GENUINE, trusted_pcid=r.pcid, **TRUSTED)
    assert anchored.anchored is True and anchored.highest == "HARDWARE_CONSTRAINTS_VERIFIED"
    # the IR may be given instead of re-reading the artifact
    circ = lower(_bell())
    assert assess_receipt(r, qasm, decision=GENUINE, circuit=circ, **TRUSTED).highest == a.highest


def test_levels_need_their_evidence():
    qasm, r = low(GENUINE)
    assert assess_pcid(r.manifest).highest == "STRUCTURALLY_VALID"
    a = assess_receipt(r, qasm)
    assert a.highest == "DIGEST_VERIFIED" and status(a, "PLACEMENT_BOUND") == "NOT_EVALUATED"
    b = assess_receipt(r, qasm, decision=GENUINE)
    assert b.highest == "PLACEMENT_BOUND" and status(b, "DECISION_REPLAYED") == "NOT_EVALUATED"
    c = assess_receipt(r, qasm, decision=GENUINE, capability=CAP, fresh=FRESH)
    assert c.highest == "DECISION_REPLAYED"
    assert c.levels["HARDWARE_CONSTRAINTS_VERIFIED"]["reason"].startswith("TRUSTED_TIME_REQUIRED")


def test_v1_goldens_keep_verifying_and_placement_levels_do_not_apply():
    for name, g in sorted(GOLDEN["cases"].items()):
        kw = dict(g["kwargs"])
        if "calibration" in kw:
            kw["calibration"] = CalibrationSnapshot(**kw["calibration"])
        qasm, r = lower_and_verify_pcid(parse((EX / g["example"]).read_text()), **kw)
        assert r.pcid == g["pcid"], name
        a = assess_receipt(r, qasm)
        assert a.highest == "DIGEST_VERIFIED", (name, a.levels)
        assert status(a, "PLACEMENT_BOUND") == status(a, "DECISION_REPLAYED") == "NOT_APPLICABLE"


# --------------------------------------------------------------------------------------------- rejected at lowering

@pytest.mark.parametrize("name, decision, code", [
    ("different circuit, same width", forge((["interaction"], [])), "PLACEMENT_CIRCUIT_MISMATCH"),
    ("interaction graph differs", forge((["interaction"], [[0, 1], [1, 2]]), (["n_logical"], 2)),
     "PLACEMENT_CIRCUIT_MISMATCH"),
    ("required gates differ", forge((["required_gates"], ["h"])), "PLACEMENT_GATES_MISMATCH"),
    ("capability digest omitted", forge((["inputs", "capability_sha256"], None)), "PLACEMENT_CAPABILITY_OMITTED"),
    ("unknown strategy", forge((["strategy"], "oracle"), (["decision", "strategy"], "oracle")),
     "PLACEMENT_STRATEGY_UNKNOWN"),
    ("experimental falsely denied", forge((["experimental"], False)), "PLACEMENT_FALSE_CLAIM"),
    ("strategy falsely validated", forge((["strategy_validated"], True)), "PLACEMENT_FALSE_CLAIM"),
    ("production validation falsely asserted", forge((["validated_for_production"], True)),
     "PLACEMENT_FALSE_CLAIM"),
    ("selection not its own top candidate", forge((["decision", "selected"], [5, 6])),
     "PLACEMENT_RANKING_INCONSISTENT"),
    ("authority asserted", forge((["authority_granted"], True)), "PLACEMENT_AUTHORITY"),
    ("unknown placement schema", forge((["schema"], "osiris.dnalang.placement.v9")), "PLACEMENT_SCHEMA"),
    ("malformed: decision is a list", forge((["decision"], ["SELECTED"])), "PLACEMENT_MALFORMED"),
    ("malformed: inputs is a list", forge((["inputs"], [1, 2])), "PLACEMENT_MALFORMED"),
    ("malformed: interaction edge types", forge((["interaction"], [[0, "1"]])), "PLACEMENT_MALFORMED"),
    ("malformed: required_gates not a list", forge((["required_gates"], "cx")), "PLACEMENT_MALFORMED"),
])
def test_forged_decisions_rejected_at_lowering(name, decision, code):
    with pytest.raises(PCIDVerificationError, match=code):
        low(decision)
    qasm, r = low(GENUINE)
    ok, why = verify_pcid_placement(r.manifest, decision)            # never raises, whatever the input
    assert ok is False and isinstance(why, str)


@pytest.mark.parametrize("selected", [[-1, 0], ["0", "1"]])
def test_negative_or_non_integer_qubits_rejected(selected):
    with pytest.raises((PCIDVerificationError, LCIDCanonicalizationError)):
        low(forge(*select(selected)))


@pytest.mark.parametrize("name, edits, violation", [
    ("coupling violation", select([0, 6]), "EDGE_NOT_COUPLED"),
    ("out-of-range physical qubit", select([0, 99]), "QUBIT_OUT_OF_RANGE"),
    ("selected layout not eligible", select([4, 6]), "EDGE_NOT_COUPLED"),
])
def test_hardware_violations_rejected_when_lowering_has_the_capability(name, edits, violation):
    d = forge(*edits)
    with pytest.raises(PCIDVerificationError, match=violation):
        low(d, capability=CAP)


def test_capability_document_must_match_the_named_digest():
    with pytest.raises(PCIDVerificationError, match="CAPABILITY_DIGEST"):
        low(GENUINE, capability=CAP, backend_capability_sha256="b" * 64)
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_CAPABILITY_MISMATCH"):
        low(forge((["inputs", "capability_sha256"], "b" * 64)), capability=CAP)


# --------------------------------------------------------------------------------------------- caught by graded levels

@pytest.mark.parametrize("name, edits, replay_reason, hardware_reason", [
    ("coupling violation", select([0, 6]), "DECISION_NOT_REPRODUCED", "EDGE_NOT_COUPLED"),
    ("out-of-range physical qubit", select([0, 99]), "DECISION_NOT_REPRODUCED", "QUBIT_OUT_OF_RANGE"),
    ("selected layout not eligible", select([4, 6]), "DECISION_NOT_REPRODUCED", "EDGE_NOT_COUPLED"),
    ("fabricated ranking on a coupled layout", select([5, 6]), "DECISION_NOT_REPRODUCED", None),
    ("capability digest substituted", [(["inputs", "capability_sha256"], "b" * 64)],
     "INPUT_DIGEST_MISMATCH:capability_sha256", "CAPABILITY_DIGEST_MISMATCH"),
    ("calibration substituted", [(["inputs", "fresh_calibration_sha256"], "c" * 64)],
     "INPUT_DIGEST_MISMATCH:fresh_calibration_sha256", "CALIBRATION_SUBSTITUTED"),
    ("stale calibration hidden behind a later decision time", [(["decision_time"], "2026-12-09T12:00:00Z")],
     "DECISION_NOT_REPRODUCED", None),
    ("stale calibration hidden behind looser parameters",
     [(["decision_time"], "2026-12-09T12:00:00Z"), (["params", "max_fresh_age_s"], 10**9)],
     "PARAMS_NOT_POLICY", None),
])
def test_self_consistent_forgeries_fail_replay_or_hardware(name, edits, replay_reason, hardware_reason):
    d = forge(*edits)
    qasm, m, pcid = forged_manifest(d)
    a = assess_pcid(m, pcid=pcid, qasm_text=qasm, decision=d, **TRUSTED)
    assert status(a, "DIGEST_VERIFIED") == "PASS" and a.anchored is False   # self-consistent, as designed
    assert status(a, "DECISION_REPLAYED") == "FAIL" and replay_reason in a.levels["DECISION_REPLAYED"]["reason"], \
        a.levels
    if hardware_reason:
        assert status(a, "HARDWARE_CONSTRAINTS_VERIFIED") == "FAIL"
        assert hardware_reason in a.levels["HARDWARE_CONSTRAINTS_VERIFIED"]["reason"], a.levels
    assert a.highest in ("DIGEST_VERIFIED", "PLACEMENT_BOUND")
    assert status(a, "EXECUTION_AUTHORIZED") == "NOT_GRANTED"


def test_stale_at_time_of_use():
    qasm, r = low(GENUINE, capability=CAP)
    a = assess_receipt(r, qasm, decision=GENUINE, capability=CAP, fresh=FRESH, as_of="2026-12-09T12:00:00Z")
    assert status(a, "DECISION_REPLAYED") == "PASS"
    assert a.levels["HARDWARE_CONSTRAINTS_VERIFIED"]["reason"].startswith("STALE")
    future = assess_receipt(r, qasm, decision=GENUINE, capability=CAP, fresh=FRESH, as_of="2026-12-07T00:00:00Z")
    assert future.levels["HARDWARE_CONSTRAINTS_VERIFIED"]["reason"].startswith("TIMESTAMP_IN_FUTURE")


def test_decision_for_another_circuit_fails_placement_binding_offline():
    ghz_like = forge((["interaction"], []))           # same width, no two-qubit gates: not the Bell circuit
    qasm, m, pcid = forged_manifest(ghz_like)
    a = assess_pcid(m, pcid=pcid, qasm_text=qasm, decision=ghz_like, **TRUSTED)
    assert status(a, "PLACEMENT_BOUND") == "FAIL" and "PLACEMENT_CIRCUIT_MISMATCH" in \
        a.levels["PLACEMENT_BOUND"]["reason"]
    other = lower(parse("organism O { gene g() on a, b { helix a; helix b; cleave a -> x; cleave b -> y; } "
                        "genome { g() @ [0, 1]; } }"))
    b = assess_pcid(m, pcid=pcid, qasm_text=qasm, decision=GENUINE, circuit=other, **TRUSTED)
    assert "CIRCUIT_IS_NOT_THE_ONE_THE_MANIFEST_NAMES" in b.levels["PLACEMENT_BOUND"]["reason"]


def test_pcid_replaced_together_with_its_manifest():
    """A digest cannot authenticate: replacing manifest and PCID together passes DIGEST_VERIFIED unanchored and
    `verify_pcid_artifact`. An independent anchor, or the hardware level, exposes it."""
    qasm, genuine = low(GENUINE, capability=CAP)
    d = forge(*select([4, 6]))
    _, m, pcid = forged_manifest(d)
    forged_receipt = type(genuine)(**{**genuine.__dict__, "manifest": m, "pcid": pcid})
    assert verify_pcid_artifact(forged_receipt, qasm) is True        # documented limitation of a digest
    a = assess_pcid(m, pcid=pcid, qasm_text=qasm, decision=d, trusted_pcid=genuine.pcid, **TRUSTED)
    assert a.levels["DIGEST_VERIFIED"] == {"status": "FAIL", "reason": "PCID_DIFFERS_FROM_TRUSTED_ANCHOR"}
    b = assess_pcid(m, pcid=pcid, qasm_text=qasm, decision=d, **TRUSTED)
    assert b.anchored is False and status(b, "HARDWARE_CONSTRAINTS_VERIFIED") == "FAIL"


@pytest.mark.parametrize("old, new", [("cx q[0], q[1];", "cx q[0],q[1];"), ("cx q[0], q[1];", "ctrl @ x q[0], q[1];"),
                                      ("h q[0];", "h q[0];\nif (c[0]) x q[1];"), ("cx q[0], q[1];", "cx q[0], q[9];")])
def test_non_canonical_artifact_with_recomputed_digests_fails(old, new):
    """An attacker who rewrites the artifact (hiding a two-qubit gate from a naive reader) and recomputes every
    digest still fails: only the exact canonical emitter form is read."""
    qasm, r = low(GENUINE, capability=CAP)
    text = qasm.replace(old, new)
    assert text != qasm
    m = copy.deepcopy(r.manifest)
    m["artifacts"]["qasm3_sha256"] = sha256_hex(text.encode("utf-8"))
    a = assess_pcid(m, pcid=sha256_hex(rfc8785.dumps(m)), qasm_text=text, decision=GENUINE, **TRUSTED)
    assert status(a, "DIGEST_VERIFIED") == "PASS" and status(a, "PLACEMENT_BOUND") == "FAIL", a.levels
    assert status(a, "HARDWARE_CONSTRAINTS_VERIFIED") == "FAIL" and a.highest == "DIGEST_VERIFIED"


def test_v1_without_capability_digest_cannot_reach_hardware_level():
    qasm, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[0, 1])
    a = assess_receipt(r, qasm, **TRUSTED)
    assert a.levels["HARDWARE_CONSTRAINTS_VERIFIED"]["reason"].startswith("CAPABILITY_DIGEST_OMITTED")
    qasm2, r2 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[0, 1], capability=CAP)
    assert assess_receipt(r2, qasm2, **TRUSTED).highest == "HARDWARE_CONSTRAINTS_VERIFIED"
    qasm3, r3 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[0, 6],
                                      backend_capability_sha256=CAP_SHA)
    assert "EDGE_NOT_COUPLED" in assess_receipt(r3, qasm3, **TRUSTED).levels["HARDWARE_CONSTRAINTS_VERIFIED"]["reason"]


@pytest.mark.parametrize("bad", [
    {"schema": "osiris.dnalang.pcid.v3"}, {"layout": [-1, 0]}, {"layout": "01"}, {"backend": []}, {"artifacts": None},
])
def test_malformed_or_unknown_manifests_fail_structurally(bad):
    qasm, r = low(GENUINE)
    m = {**r.manifest, **bad}
    a = assess_pcid(m, pcid=sha256_hex(rfc8785.dumps(m)), qasm_text=qasm, decision=GENUINE, **TRUSTED)
    assert status(a, "STRUCTURALLY_VALID") == "FAIL" and a.highest is None
    assert assess_pcid([], pcid="0" * 64).highest is None


def test_no_input_reaches_execution_authorized():
    qasm, r = low(GENUINE, capability=CAP)
    for kw in ({}, dict(decision=GENUINE, trusted_pcid=r.pcid, **TRUSTED)):
        a = assess_receipt(r, qasm, **kw)
        assert a.levels["EXECUTION_AUTHORIZED"]["status"] == "NOT_GRANTED" and a.authority_granted is False
        assert a.to_dict()["authority_granted"] is False and list(a.levels) == list(LEVELS)
