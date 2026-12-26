"""Phase C T1.2 tests: additive compositional verifier.

Covers dense rank-2k windows, the 156Q Clifford tableau, fail-closed cutwidth,
wire-arity mismatch, unverified subcircuits (measure in window), angle drift,
and RFC 8785 JCS certificate determinism + tamper detection. Existing
semantic_verify.py / conformance.py callers are untouched (additive module).
"""

from __future__ import annotations

import pytest

from dnalang.qc_ir import Circuit, Op
from dnalang import compositional_verify as cv


def test_cx_equals_h_cz_h_dense_window():
    before = Circuit(2, 0, ops=[Op("cx", (0, 1))], name="b")
    after = Circuit(2, 0, ops=[Op("h", (1,)), Op("cz", (0, 1)), Op("h", (1,))], name="a")
    res = cv.verify_compositional(before, after)
    assert res.verified, res.status
    assert res.certificate["schema"] == "osiris.dnalang.verification_cert.v1"


def test_sx_squared_equals_x():
    before = Circuit(1, 0, ops=[Op("x", (0,))], name="b")
    after = Circuit(1, 0, ops=[Op("sx", (0,)), Op("sx", (0,))], name="a")
    res = cv.verify_compositional(before, after)
    assert res.verified, res.status


def test_rzz_self_inverse():
    before = Circuit(2, 0, ops=[], name="b")
    after = Circuit(2, 0, ops=[Op("rzz", (0, 1), (0.7,)), Op("rzz", (0, 1), (-0.7,))], name="a")
    res = cv.verify_compositional(before, after)
    assert res.verified, res.status


def test_identical_circuits_fully_peeled():
    ops = [Op("h", (0,)), Op("cx", (0, 1)), Op("rz", (1,), (0.3,))]
    res = cv.verify_compositional(Circuit(2, 0, ops=ops, name="b"),
                                  Circuit(2, 0, ops=ops, name="a"))
    assert res.verified and res.status == "VERIFIED_EQUIVALENT"
    assert res.windows == []  # everything peeled; nothing left to verify


def test_156q_clifford_spanning_tree_via_tableau():
    n = 156
    before = Circuit(n, 0, ops=[Op("h", (0,))] + [Op("cx", (q, q + 1)) for q in range(n - 1)], name="b")
    after_ops = [Op("h", (0,))]
    for q in range(n - 1):
        after_ops += [Op("h", (q + 1,)), Op("cz", (q, q + 1)), Op("h", (q + 1,))]
    after = Circuit(n, 0, ops=after_ops, name="a")
    res = cv.verify_compositional(before, after, max_window_qubits=8)
    assert res.verified, res.status
    assert res.tier_used == "CLIFFORD_TABLEAU"
    assert res.peak_matrix_bytes == 2 * n * n * 2  # 97,344 bytes at 156Q


def test_nonclifford_wide_lightcone_fails_closed_cutwidth():
    n = 12
    before_ops = [Op("rz", (q,), (0.1 * q,)) for q in range(n)] + [Op("cx", (q, q + 1)) for q in range(n - 1)]
    # Completely different wide non-Clifford circuit: no common prefix/suffix,
    # so the residual miter stays one connected 12-qubit lightcone (> cap 8).
    after_ops = [Op("rx", (q,), (0.2,)) for q in range(n)] + [
        Op("cx", (q, q + 1)) for q in reversed(range(n - 1))]
    res = cv.verify_compositional(Circuit(n, 0, ops=before_ops, name="b"),
                                  Circuit(n, 0, ops=after_ops, name="a"),
                                  max_window_qubits=8)
    assert not res.verified
    assert res.status == "CUTWIDTH_EXCEEDED"
    assert res.peak_matrix_bytes == 0  # zero dense allocation on the fail-closed path


def test_drift_isolated_to_small_window_by_peeling():
    """Peeling isolates a single drifted op into a 1Q window — and catches it."""
    n = 12
    before_ops = [Op("rz", (q,), (0.1 * q,)) for q in range(n)] + [Op("cx", (q, q + 1)) for q in range(n - 1)]
    after_ops = list(before_ops)
    after_ops[5] = Op("rz", (5,), (0.1 * 5 + 0.01,))
    res = cv.verify_compositional(Circuit(n, 0, ops=before_ops, name="b"),
                                  Circuit(n, 0, ops=after_ops, name="a"),
                                  max_window_qubits=8)
    assert not res.verified
    assert res.status == "INEQUIVALENT_SUBCIRCUIT"
    assert res.windows[0].component_qubits == (5,)


def test_angle_drift_detected_dense():
    before = Circuit(1, 0, ops=[Op("rz", (0,), (0.5,))], name="b")
    after = Circuit(1, 0, ops=[Op("rz", (0,), (0.501,))], name="a")
    res = cv.verify_compositional(before, after)
    assert not res.verified
    assert res.status == "INEQUIVALENT_SUBCIRCUIT"


def test_wire_arity_mismatch_fails_closed():
    res = cv.verify_compositional(Circuit(2, 0, ops=[], name="b"),
                                  Circuit(3, 0, ops=[], name="a"))
    assert not res.verified
    assert res.status == "WIRE_ARITY_MISMATCH"


def test_measure_in_residual_fails_closed_unverified():
    before = Circuit(1, 2, ops=[Op("h", (0,)), Op("measure", (0,), cbit=0)], name="b")
    after = Circuit(1, 2, ops=[Op("h", (0,)), Op("measure", (0,), cbit=1)], name="a")
    res = cv.verify_compositional(before, after)
    assert not res.verified
    assert res.status == "UNVERIFIED_SUBCIRCUIT"


def test_certificate_deterministic_and_tamper_evident():
    before = Circuit(2, 0, ops=[Op("cx", (0, 1))], name="b")
    after = Circuit(2, 0, ops=[Op("h", (1,)), Op("cz", (0, 1)), Op("h", (1,))], name="a")
    r1 = cv.verify_compositional(before, after)
    r2 = cv.verify_compositional(before, after)
    assert r1.certificate["cert_sha256"] == r2.certificate["cert_sha256"]  # JCS deterministic
    assert cv.verify_certificate_digest(r1.certificate) is True
    tampered = dict(r1.certificate)
    tampered["status"] = "VERIFIED_EQUIVALENT_TAMPERED"
    assert cv.verify_certificate_digest(tampered) is False  # fail closed on tamper


def test_parent_cert_chain_recorded():
    before = Circuit(1, 0, ops=[Op("x", (0,))], name="b")
    after = Circuit(1, 0, ops=[Op("sx", (0,)), Op("sx", (0,))], name="a")
    res = cv.verify_compositional(before, after, parent_cert_sha256="ab" * 32)
    assert res.certificate["parent_cert_sha256"] == "ab" * 32
    assert cv.verify_certificate_digest(res.certificate) is True
