"""hybrid_outlier_veto: regime-switching placement (calibration vs echo) bound into pcid.v2.

The veto screen fires on a >3-sigma (robust MAD) or >5% absolute readout excursion -- the Q7-style
31.12% TLS spike from OSIRIS-ECHO-FEZ-CONFIRM Window 2 -- and switches ranking from fresh macro
calibration to measured echo returns ("outlier-only pruning"). Thresholds live in the decision's
`params`, so `pcid_assess.assess_pcid` replays the veto deterministically (DECISION_REPLAYED) instead
of failing with PARAMS_NOT_POLICY. pcid.v1 emission without a placement input is byte-identical.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from dnalang import placement as P
from dnalang.lcid import (
    PCID_SCHEMA,
    PCID_SCHEMA_V2,
    CalibrationSnapshot,
    PCIDVerificationError,
    lower_and_verify_pcid,
    verify_pcid_artifact,
    verify_pcid_placement,
)
from dnalang.parser import parse
from dnalang.pcid_assess import assess_receipt

HERE = Path(__file__).resolve().parent
EX = HERE.parent / "examples"
NOW = "2026-12-08T12:00:00Z"
AS_OF = "2026-12-08T12:05:00Z"
CAL = CalibrationSnapshot("a" * 64, "2026-12-08T11:00:00Z")

CAP = {"schema": P.CAPABILITY_SCHEMA, "backend": "toy7", "n_qubits": 7,
       "coupling": [[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]],
       "native_gates": ["cz", "rz", "sx", "x", "h", "cx"]}

TWO_Q = [[0, 1, 0.001], [1, 2, 0.003], [2, 3, 0.003], [3, 4, 0.010], [2, 5, 0.003], [5, 6, 0.020]]


def _cal(captured, updated, readout):
    return {"schema": P.CALIBRATION_SCHEMA, "backend": "toy7", "captured_at": captured,
            "properties_updated_at": updated, "two_qubit_error": TWO_Q,
            "readout_error": [[q, e] for q, e in sorted(readout.items())],
            "sx_error": [[q, 0.0003] for q in range(7)]}


FRESH = _cal("2026-12-08T11:00:00Z", "2026-12-08T10:30:00Z", {q: 0.01 for q in range(7)})
FROZEN = _cal("2026-12-07T11:00:00Z", "2026-12-07T10:30:00Z", {q: 0.01 for q in range(7)})
# Window-2-style spike: q5 readout error 31.12% vs 1% everywhere else.
FRESH_SPIKE = _cal("2026-12-08T11:00:00Z", "2026-12-08T10:30:00Z",
                   {**{q: 0.01 for q in range(7)}, 5: 0.3112})

PAIRS = [(0, 1), (1, 2), (2, 3), (2, 5), (3, 4), (5, 6)]


def _echo(returns, shots=512, measured="2026-12-08T11:30:00Z"):
    return {"schema": P.ECHO_SCHEMA, "backend": "toy7", "measured_at": measured, "shots": shots,
            "returns": [[list(k), v] for k, v in returns]}


# Echo measured the spike: the arm touching q5 is fine, everything else is mediocre.
ECHO_VETO = _echo([((0, 1), 0.50), ((1, 2), 0.50), ((2, 3), 0.50), ((2, 5), 0.60), ((3, 4), 0.50),
                   ((5, 6), 0.90)])
ECHO_FLAT = _echo([(k, 0.80) for k in PAIRS])
ECHO_TAMPERED = _echo([((0, 1), 0.51), ((1, 2), 0.50), ((2, 3), 0.50), ((2, 5), 0.60), ((3, 4), 0.50),
                       ((5, 6), 0.90)])


def _bell():
    return parse((EX / "bell.dna").read_text())


def _dec(**kw):
    args = dict(capability=CAP, interaction=[(0, 1)], n_logical=2, strategy="hybrid_outlier_veto",
                decision_time=NOW, required_gates=["cx", "h"], fresh=FRESH, frozen=FROZEN,
                frozen_sha256=P.digest(FROZEN), enable=True)
    args.update(kw)
    return P.select_placement(**args)


def _request(**kw):
    req = {"strategy": "hybrid_outlier_veto", "decision_time": NOW, "fresh": FRESH_SPIKE,
           "frozen": FROZEN, "echo": ECHO_VETO}
    req.update(kw)
    return req


# ------------------------------------------------------------------ the screen and the regime switch

def test_no_outlier_ranks_by_calibration_and_records_thresholds_in_params():
    d = _dec()
    dec = d["decision"]
    assert dec["status"] == "SELECTED" and dec["selected"] == [0, 1]      # best two-qubit arm
    veto = dec["evidence"]["veto"]
    assert veto["triggered"] is False and veto["outliers"] == []
    assert veto["method"] == "fresh_vs_frozen_readout"
    assert d["params"]["outlier_sigma"] == 3.0 and d["params"]["outlier_abs"] == 0.05
    assert dec["confidence"] == "UNQUANTIFIED"
    assert d["experimental"] is True and d["authority_granted"] is False


def test_outlier_veto_prunes_calibration_and_ranks_by_echo():
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    dec = d["decision"]
    veto = dec["evidence"]["veto"]
    assert veto["triggered"] is True and veto["outliers"] == [5]
    assert dec["status"] == "SELECTED" and dec["selected"] == [5, 6]      # echo top, not calibration top
    assert dec["confidence"] == "BINOMIAL_SE" and all("se" in row for row in dec["ranked"])
    assert d["baseline"]["strategy"] == "fresh_calibration"
    assert d["baseline"]["selected"] == [0, 1] and d["baseline"]["agrees"] is False


def test_peer_screen_used_when_no_frozen_snapshot():
    d = _dec(fresh=FRESH_SPIKE, frozen=None, frozen_sha256=None, echo=ECHO_VETO)
    veto = d["decision"]["evidence"]["veto"]
    assert veto["method"] == "peer_readout_excursion" and veto["outliers"] == [5]


def test_veto_preserves_top_not_separated_abstention():
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_FLAT)
    dec = d["decision"]
    assert dec["status"] == "ABSTAINED" and dec["reason"] == "TOP_NOT_SEPARATED" and dec["selected"] is None
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_NOT_SELECTED"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=d)


def test_veto_without_echo_evidence_abstains():
    d = _dec(fresh=FRESH_SPIKE, echo=None)
    assert d["decision"]["status"] == "ABSTAINED" and d["decision"]["reason"] == "NO_ECHO_EVIDENCE"


def test_stale_fresh_calibration_abstains():
    d = _dec(decision_time="2026-12-09T06:00:01Z")
    assert d["decision"]["status"] == "ABSTAINED" and d["decision"]["reason"] == "CALIBRATION_STALE"


# ------------------------------------------------------------------ wiring into lower_and_verify_pcid

def test_placement_request_wires_veto_into_lowering_and_emits_v2():
    qasm, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                                    placement_request=_request())
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    assert r.pcid_schema == PCID_SCHEMA_V2 == r.manifest["schema"]
    assert r.manifest["layout"] == [5, 6]
    assert r.manifest["placement"] == {"decision_id": d["decision_id"], "experimental": True, "schema": P.SCHEMA,
                                       "strategy": "hybrid_outlier_veto", "strategy_validated": False}
    assert r.authority_granted is False
    assert verify_pcid_artifact(r, qasm)
    assert verify_pcid_placement(r.manifest, d) == (True, "PCID_PLACEMENT_BOUND")


def test_no_placement_input_still_emits_byte_identical_v1():
    qasm1, r1 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL)
    qasm2, r2 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_request=None)
    assert r1.pcid_schema == PCID_SCHEMA and "placement" not in r1.manifest
    assert (r1.pcid, r1.qasm3_sha256) == (r2.pcid, r2.qasm3_sha256) and qasm1 == qasm2


def test_placement_request_fails_closed():
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_BOTH"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_decision=d,
                              placement_request=_request())
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_REQUEST_NEEDS_CAPABILITY"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, placement_request=_request())
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_REQUEST"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                              placement_request={"strategy": "hybrid_outlier_veto"})
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_REQUEST"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                              placement_request=_request(strategy="echo_veto_magic"))
    with pytest.raises(PCIDVerificationError, match="PLACEMENT_NOT_SELECTED"):
        lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                              placement_request=_request(echo=ECHO_FLAT))


# ------------------------------------------------------------------ pcid_assess replay (SYS-021 contract)

def test_assess_pcid_replays_veto_decision_under_policy_params():
    qasm, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                                    placement_request=_request())
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    a = assess_receipt(r, qasm, decision=d, capability=CAP, fresh=FRESH_SPIKE, frozen=FROZEN, echo=ECHO_VETO,
                       as_of=AS_OF)
    assert a.passed("PLACEMENT_BOUND")
    assert a.levels["DECISION_REPLAYED"] == {"status": "PASS", "reason": "REPLAYED"}
    assert a.highest == "HARDWARE_CONSTRAINTS_VERIFIED", a.levels
    assert a.levels["EXECUTION_AUTHORIZED"]["status"] == "NOT_GRANTED" and a.authority_granted is False


def test_assess_replay_rejects_substituted_echo_and_off_policy_params():
    qasm, r = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                                    placement_request=_request())
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    a = assess_receipt(r, qasm, decision=d, capability=CAP, fresh=FRESH_SPIKE, frozen=FROZEN,
                       echo=ECHO_TAMPERED, as_of=AS_OF)
    assert a.levels["DECISION_REPLAYED"]["status"] == "FAIL"
    assert "INPUT_DIGEST_MISMATCH:echo_evidence_sha256" in a.levels["DECISION_REPLAYED"]["reason"]
    # a decision made with non-policy thresholds binds fine but cannot be replayed under the verifier's policy
    qasm2, r2 = lower_and_verify_pcid(_bell(), backend_name="toy7", calibration=CAL, capability=CAP,
                                      placement_request=_request(params={"outlier_abs": 0.9}))
    off_policy = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO, params={"outlier_abs": 0.9})
    assert r2.manifest["placement"]["decision_id"] == off_policy["decision_id"]
    b = assess_receipt(r2, qasm2, decision=off_policy, capability=CAP, fresh=FRESH_SPIKE, frozen=FROZEN,
                       echo=ECHO_VETO, as_of=AS_OF)
    assert b.passed("PLACEMENT_BOUND")
    assert b.levels["DECISION_REPLAYED"]["status"] == "FAIL"
    assert b.levels["DECISION_REPLAYED"]["reason"].startswith("PARAMS_NOT_POLICY")


def test_replay_placement_reproduces_veto_decision_byte_for_byte():
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    assert P.replay_placement(d, capability=CAP, fresh=FRESH_SPIKE, frozen=FROZEN, echo=ECHO_VETO) == \
        (True, "REPLAYED")


# ------------------------------------------------------------------ MAD == 0 degeneracy guard

def test_zero_mad_does_not_trip_sigma_branch_on_sub_abs_epsilon():
    # All-identical quantized readouts -> MAD == 0 -> robust scale == 0.0. The sigma branch is
    # short-circuited by the `scale > 0.0` guard, so a sub-outlier_abs float epsilon must NOT veto.
    eps = 1e-7
    fresh = _cal("2026-12-08T11:00:00Z", "2026-12-08T10:30:00Z",
                 {**{q: 0.01 for q in range(7)}, 5: 0.01 + eps})
    d = _dec(fresh=fresh, echo=ECHO_VETO)
    veto = d["decision"]["evidence"]["veto"]
    assert veto["robust_scale"] == 0.0
    assert veto["triggered"] is False and veto["outliers"] == []
    assert d["decision"]["status"] == "SELECTED" and d["decision"]["selected"] == [0, 1]


def test_zero_mad_still_trips_abs_branch_on_real_spike():
    # Same degenerate pool, but one genuine >5% excursion: the absolute branch must still fire.
    d = _dec(fresh=FRESH_SPIKE, echo=ECHO_VETO)
    veto = d["decision"]["evidence"]["veto"]
    assert veto["robust_scale"] == 0.0
    assert veto["triggered"] is True and veto["outliers"] == [5]
