"""PCID v2: opt-in binding of an experimental placement decision; v1 unchanged; unknown versions fail closed."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import rfc8785

from dnalang import placement as P
from dnalang.lcid import (
    PCID_SCHEMA,
    PCID_SCHEMA_V2,
    CalibrationSnapshot,
    PCIDVerificationError,
    lower_and_verify_pcid,
    sha256_hex,
    verify_pcid_artifact,
    verify_pcid_manifest,
    verify_pcid_placement,
)
from dnalang.parser import parse

HERE = Path(__file__).resolve().parent
EX = HERE.parent / "examples"
GOLDEN = json.loads((HERE / "fixtures" / "pcid_v1_golden.json").read_text(encoding="utf-8"))
CAL = CalibrationSnapshot("a" * 64, "2026-12-01T17:25:00Z")

CAP = {"schema": P.CAPABILITY_SCHEMA, "backend": "toy7", "n_qubits": 7,
       "coupling": [[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], "native_gates": ["cz", "rz", "sx", "x"]}
FRESH = {"schema": P.CALIBRATION_SCHEMA, "backend": "toy7", "captured_at": "2026-12-08T11:00:00Z",
         "properties_updated_at": "2026-12-08T10:30:00Z",
         "two_qubit_error": [[0, 1, 0.001], [1, 2, 0.003], [2, 3, 0.003], [2, 5, 0.003], [3, 4, 0.010],
                             [5, 6, 0.020]],
         "readout_error": [[q, 0.01] for q in range(7)], "sx_error": [[q, 0.0003] for q in range(7)]}


def _bell():
    return parse((EX / "bell.dna").read_text())


def _decision(**kw):
    args = dict(capability=CAP, interaction=[(0, 1)], n_logical=2, strategy="fresh_calibration",
                decision_time="2026-12-08T12:00:00Z", fresh=FRESH, enable=True)
    args.update(kw)
    return P.select_placement(**args)


def _rehash(doc):
    doc = {k: v for k, v in doc.items() if k != "decision_id"}
    doc["decision_id"] = P.digest(doc)
    return doc


# ------------------------------------------------------------------ v1 compatibility

@pytest.mark.parametrize("case", sorted(GOLDEN["cases"]))
def test_v1_golden_manifests_still_verify(case):
    g = GOLDEN["cases"][case]
    assert verify_pcid_manifest(g["manifest"]) == (True, "PCID_V1_OK")
    assert sha256_hex(rfc8785.dumps(g["manifest"])) == g["pcid"]


@pytest.mark.parametrize("case", sorted(GOLDEN["cases"]))
def test_v1_emission_unchanged_without_placement(case):
    g = GOLDEN["cases"][case]
    kw = dict(g["kwargs"])
    if "calibration" in kw:
        kw["calibration"] = CalibrationSnapshot(**kw["calibration"])
    qasm, r = lower_and_verify_pcid(parse((EX / g["example"]).read_text()), **kw)
    assert r.pcid_schema == PCID_SCHEMA and "placement" not in r.manifest
    assert r.qasm3_sha256 == g["qasm3_sha256"]
    frozen = copy.deepcopy(g["manifest"])
    frozen["compiler"]["version"] = r.manifest["compiler"]["version"]
    assert r.manifest == frozen
    if r.manifest["compiler"]["version"] == g["manifest"]["compiler"]["version"]:
        assert r.pcid == g["pcid"]
    assert verify_pcid_artifact(r, qasm)


# ------------------------------------------------------------------ v2 binding

def test_v2_binds_decision_and_takes_its_layout():
    d = _decision()
    assert d["decision"]["status"] == "SELECTED" and d["decision"]["selected"] == [0, 1]
    qasm, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=d)
    assert r.pcid_schema == PCID_SCHEMA_V2 == r.manifest["schema"]
    assert r.manifest["layout"] == [0, 1]
    assert r.manifest["placement"] == {"decision_id": d["decision_id"], "experimental": True,
                                       "schema": P.SCHEMA, "strategy": "fresh_calibration",
                                       "strategy_validated": False}
    assert r.authority_granted is False
    assert verify_pcid_artifact(r, qasm)
    assert verify_pcid_placement(r.manifest, d) == (True, "PCID_PLACEMENT_BOUND")
    _, v1 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[0, 1])
    assert v1.lcid == r.lcid and v1.pcid != r.pcid and v1.qasm3_sha256 == r.qasm3_sha256


@pytest.mark.parametrize("mutate, code", [
    (lambda d: {**d, "decision_id": "0" * 64}, "PLACEMENT_INTEGRITY"),
    (lambda d: {**d, "strategy": "echo"}, "PLACEMENT_INTEGRITY"),
    (lambda d: {**d, "schema": "osiris.dnalang.placement.v0"}, "PLACEMENT_SCHEMA"),
    (lambda d: _rehash({**d, "authority_granted": True}), "PLACEMENT_AUTHORITY"),
    (lambda d: _rehash({**d, "decision": {**d["decision"], "status": "ABSTAINED", "selected": None}}),
     "PLACEMENT_NOT_SELECTED"),
    (lambda d: _rehash({**d, "n_logical": 3}), "PLACEMENT_ARITY"),
    (lambda d: _rehash({**d, "backend": "ibm_fez"}), "PLACEMENT_BACKEND_MISMATCH"),
])
def test_v2_fails_closed_on_bad_decision(mutate, code):
    with pytest.raises(PCIDVerificationError, match=code):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=mutate(_decision()))


def test_v2_explicit_layout_must_equal_selection_and_capability_must_match():
    d = _decision()
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_LAYOUT_MISMATCH"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[1, 2], placement_decision=d)
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_CAPABILITY_MISMATCH"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=d,
                              backend_capability_sha256="b" * 64)
    _, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[0, 1], placement_decision=d,
                                 backend_capability_sha256=d["inputs"]["capability_sha256"])
    assert r.manifest["placement"]["decision_id"] == d["decision_id"]


def test_abstention_cannot_be_bound():
    d = _decision(fresh={**FRESH, "two_qubit_error": [[a, b, 0.003] for a, b, _ in FRESH["two_qubit_error"]]})
    assert d["decision"]["status"] == "ABSTAINED"
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_NOT_SELECTED"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=d)


# ------------------------------------------------------------------ verifiers fail closed

def test_unknown_or_malformed_schema_fails_closed():
    qasm, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=_decision())
    v3 = {**r.manifest, "schema": "osiris.dnalang.pcid.v3"}
    assert verify_pcid_manifest(v3)[0] is False
    assert verify_pcid_manifest({**r.manifest, "lcid_schema": "osiris.dnalang.lcid.v9"})[0] is False
    v1_with_placement = {**r.manifest, "schema": PCID_SCHEMA}
    assert verify_pcid_manifest(v1_with_placement) == (False, "PCID_V1_HAS_PLACEMENT")
    v2_without = {k: v for k, v in r.manifest.items() if k != "placement"}
    assert verify_pcid_manifest(v2_without) == (False, "PCID_V2_PLACEMENT_INVALID")
    for bad in ({**r.manifest["placement"], "decision_id": "XYZ"},
                {**r.manifest["placement"], "experimental": "yes"},
                {**r.manifest["placement"], "extra": 1}):
        assert verify_pcid_manifest({**r.manifest, "placement": bad})[0] is False
    # a self-consistent forged receipt with an unknown schema is still rejected
    forged_manifest = {**v3}
    forged = type(r)(**{**r.__dict__, "manifest": forged_manifest, "pcid_schema": "osiris.dnalang.pcid.v3",
                        "pcid": sha256_hex(rfc8785.dumps(forged_manifest))})
    assert verify_pcid_artifact(forged, qasm) is False
    mislabeled = type(r)(**{**r.__dict__, "pcid_schema": PCID_SCHEMA})
    assert verify_pcid_artifact(mislabeled, qasm) is False


def test_offline_placement_audit_detects_swapped_decision():
    d = _decision()
    _, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=d)
    other = _decision(decision_time="2026-12-08T12:30:00Z")
    assert other["decision_id"] != d["decision_id"]
    assert verify_pcid_placement(r.manifest, other) == (False, "PCID_PLACEMENT_BLOCK_MISMATCH")
    _, v1 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, layout=[0, 1])
    assert verify_pcid_placement(v1.manifest, d) == (False, "PCID_NOT_PLACEMENT_BOUND")
