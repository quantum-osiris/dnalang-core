"""Experimental evidence-aware placement: hard constraints, freshness, abstention, baseline, replay, drift."""
from __future__ import annotations

import copy

import pytest

import dnalang
from dnalang import placement as P
from dnalang.placement import PlacementError

# Toy device: a degree-3 hub (2) with three two-qubit arms: 0-1-2, 2-3-4, 2-5-6.
CAP = {"schema": P.CAPABILITY_SCHEMA, "backend": "toy7", "n_qubits": 7,
       "coupling": [[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], "native_gates": ["cz", "rz", "sx", "x"]}
# Logical T5 interaction used by the echo study: 0-1, 1-2, 2-3, 2-4.
T5 = [(0, 1), (1, 2), (2, 3), (2, 4)]
NOW = "2026-12-08T12:00:00Z"


def cal(captured="2026-12-08T11:00:00Z", updated="2026-12-08T10:30:00Z", outer=None, readout=None):
    outer = outer or {(0, 1): 0.004, (3, 4): 0.010, (5, 6): 0.020}
    two = {(1, 2): 0.003, (2, 3): 0.003, (2, 5): 0.003, **outer}
    ro = readout or {q: 0.01 for q in range(7)}
    return {"schema": P.CALIBRATION_SCHEMA, "backend": "toy7", "captured_at": captured,
            "properties_updated_at": updated, "two_qubit_error": [[a, b, e] for (a, b), e in sorted(two.items())],
            "readout_error": [[q, e] for q, e in sorted(ro.items())], "sx_error": [[q, 0.0003] for q in range(7)]}


def echo(returns, shots=1024, measured="2026-12-08T11:30:00Z"):
    return {"schema": P.ECHO_SCHEMA, "backend": "toy7", "measured_at": measured, "shots": shots,
            "returns": [[list(k), v] for k, v in sorted(returns.items())]}


def sel(**kw):
    base = dict(capability=CAP, interaction=T5, n_logical=5, decision_time=NOW, enable=True)
    base.update(kw)
    return P.select_placement(**base)


def test_disabled_by_default_and_not_exported(monkeypatch):
    monkeypatch.delenv(P.ENABLE_ENV, raising=False)
    with pytest.raises(PlacementError, match="EXPERIMENTAL_DISABLED"):
        P.select_placement(capability=CAP, interaction=T5, n_logical=5, strategy="topology", decision_time=NOW)
    monkeypatch.setenv(P.ENABLE_ENV, "1")
    assert P.select_placement(capability=CAP, interaction=T5, n_logical=5, strategy="topology",
                              decision_time=NOW)["experimental"] is True
    assert not hasattr(dnalang, "select_placement")


def test_enumeration_respects_coupling_and_is_deterministic():
    cap = P.Capability(CAP)
    lays, truncated = P.enumerate_layouts(cap, T5, 5, 100)
    assert not truncated and len(lays) == 6
    assert lays == sorted(lays) and all(lay[2] == 2 for lay in lays)
    assert all(P.check_layout(cap, T5, 5, lay) == [] for lay in lays)
    assert P.enumerate_layouts(cap, T5, 5, 2) == (lays[:2], True)


def test_hard_constraints_reject_proposed_layouts():
    cap = P.Capability(CAP)
    assert P.check_layout(cap, T5, 5, [0, 1, 2, 4, 5]) == ["EDGE_NOT_COUPLED:2-3->2-4"]
    assert P.check_layout(cap, T5, 5, [0, 1, 2, 2, 5]) == ["LAYOUT_DUPLICATE"]
    assert P.check_layout(cap, T5, 5, [0, 1, 2]) == ["LAYOUT_ARITY:3!=5"]
    m = sel(strategy="fresh_calibration", fresh=cal(), candidates=[[0, 1, 2, 4, 5], [0, 1, 2, 3, 5]])
    assert m["candidates"]["rejected"] == [{"layout": [0, 1, 2, 4, 5], "violations": ["EDGE_NOT_COUPLED:2-3->2-4"]}]
    assert [r["layout"] for r in m["decision"]["ranked"]] == [[0, 1, 2, 3, 5]]
    with pytest.raises(PlacementError, match="UNSUPPORTED_TARGET_INSTRUCTION"):
        sel(strategy="topology", required_gates=["ecr"])


def test_fresh_calibration_selects_and_handles_relabelings():
    m = sel(strategy="fresh_calibration", fresh=cal())
    d = m["decision"]
    assert d["status"] == "SELECTED" and d["selected"] == [0, 1, 2, 3, 5]
    assert d["same_qubit_set_alternatives"] == 1 and set(d["rival"]) == {1, 2, 3, 4, 5}
    assert m["authority_granted"] is False and m["validated_for_production"] is False


def test_freshness_gates_abstain():
    stale = sel(strategy="fresh_calibration", fresh=cal(captured="2026-12-07T11:00:00Z", updated="2026-12-07T10:00:00Z"))
    assert (stale["decision"]["status"], stale["decision"]["reason"]) == ("ABSTAINED", "CALIBRATION_STALE")
    future = sel(strategy="fresh_calibration", fresh=cal(captured="2026-12-08T13:00:00Z"))
    assert future["decision"]["reason"] == "CALIBRATION_FROM_FUTURE"
    late = sel(strategy="fresh_calibration", fresh=cal(updated="2026-12-08T11:30:00Z"))
    assert late["decision"]["reason"] == "CALIBRATION_PROPERTIES_AFTER_CAPTURE"
    missing = sel(strategy="fresh_calibration")
    assert missing["decision"]["reason"] == "NO_FRESH_CALIBRATION"


def test_frozen_calibration_requires_pin_and_records_age():
    old = cal(captured="2026-11-24T13:46:12Z", updated="2026-11-24T13:00:00Z")
    with pytest.raises(PlacementError, match="FROZEN_PIN_MISMATCH"):
        sel(strategy="frozen_calibration", frozen=old, frozen_sha256="0" * 64)
    m = sel(strategy="frozen_calibration", frozen=old, frozen_sha256=P.digest(old))
    assert m["decision"]["status"] == "SELECTED"
    assert m["decision"]["evidence"]["frozen_calibration_age_s"] > 13 * 86400


def test_topology_ties_abstain():
    m = sel(strategy="topology")
    assert (m["decision"]["status"], m["decision"]["reason"]) == ("ABSTAINED", "TOP_TIED")


def test_echo_abstains_unless_separated():
    a, b, c = (0, 1, 2, 3, 5), (4, 3, 2, 1, 5), (6, 5, 2, 1, 3)
    close = sel(strategy="echo", echo=echo({a: 0.90, b: 0.89, c: 0.60}))
    assert (close["decision"]["status"], close["decision"]["reason"]) == ("ABSTAINED", "TOP_NOT_SEPARATED")
    clear = sel(strategy="echo", echo=echo({a: 0.95, b: 0.80, c: 0.60}))
    assert clear["decision"]["selected"] == list(a) and clear["decision"]["confidence"] == "BINOMIAL_SE"
    reasons = {r["reason"] for r in clear["decision"]["ineligible"]}
    assert reasons == {"NO_ECHO_MEASUREMENT"}
    stale = sel(strategy="echo", echo=echo({a: 0.95, b: 0.8}, measured="2026-12-07T00:00:00Z"))
    assert stale["decision"]["reason"] == "ECHO_STALE"


def test_hybrid_and_baseline_comparison():
    a, b, c = (0, 1, 2, 3, 5), (4, 3, 2, 1, 5), (6, 5, 2, 1, 3)
    m = sel(strategy="hybrid", fresh=cal(), echo=echo({a: 0.70, b: 0.95, c: 0.60}))
    assert m["strategy_validated"] is False
    assert m["baseline"]["strategy"] == "fresh_calibration"
    assert m["baseline"]["selected"] == list(a)
    e = sel(strategy="echo", fresh=cal(), echo=echo({a: 0.70, b: 0.95, c: 0.60}))
    assert e["decision"]["selected"] == list(b)
    assert e["baseline"]["agrees"] is False
    assert e["baseline"]["selected_rank_under_baseline"] == 3
    assert e["baseline"]["baseline_rank_under_strategy"] == 2


def test_manifest_is_canonical_and_replayable():
    a, b, c = (0, 1, 2, 3, 5), (4, 3, 2, 1, 5), (6, 5, 2, 1, 3)
    fresh, ev = cal(), echo({a: 0.95, b: 0.80, c: 0.60})
    m1 = sel(strategy="echo", fresh=fresh, echo=ev)
    m2 = sel(strategy="echo", fresh=copy.deepcopy(fresh), echo=copy.deepcopy(ev))
    assert m1 == m2 and len(m1["decision_id"]) == 64
    assert P.replay_placement(m1, capability=CAP, fresh=fresh, echo=ev) == (True, "REPLAYED")
    tampered = copy.deepcopy(m1)
    tampered["decision"]["selected"] = list(b)
    assert P.replay_placement(tampered, capability=CAP, fresh=fresh, echo=ev) == (False, "MANIFEST_HASH_MISMATCH")
    other = echo({a: 0.95, b: 0.81, c: 0.60})
    assert P.replay_placement(m1, capability=CAP, fresh=fresh, echo=other)[1] == "INPUT_DIGEST_MISMATCH:echo_evidence_sha256"
    supplied = sel(strategy="fresh_calibration", fresh=fresh, candidates=[[0, 1, 2, 4, 5], list(c), list(a)])
    assert P.replay_placement(supplied, capability=CAP, fresh=fresh) == (True, "REPLAYED")


def test_calibration_drift():
    same = P.calibration_drift(cal(), cal(captured="2026-12-08T11:30:00Z"), capability=CAP, interaction=T5, n_logical=5)
    assert same["spearman"] == pytest.approx(1.0) and same["drifted"] is False and same["interval_s"] == 1800
    flipped = cal(captured="2026-12-08T11:30:00Z", outer={(0, 1): 0.030, (3, 4): 0.010, (5, 6): 0.004})
    d = P.calibration_drift(cal(), flipped, capability=CAP, interaction=T5, n_logical=5)
    assert d["top_changed"] and d["drifted"] and d["old_top_rank_in_new"] > 1
    assert d["max_abs_change"]["two_qubit"] == pytest.approx(0.026)
