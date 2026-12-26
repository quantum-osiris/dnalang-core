"""Phase C T2 tests: CloudSimulatorProvider — offline-only, discriminated
receipts, hardened JobCard binding, adversarial replay/substitution battery.
Zero network calls and zero credit spend in every test.

Assessment response (turn 6): mock contract correctness, authorization
correctness, and computational correctness are verified SEPARATELY:
- mock receipts are always tagged QUARANTINED_MOCK / DRY_RUN (never promoted);
- Pauli expectations in mock mode are COMPUTED on a local qualified simulator
  (value_source="local-pennylane-fixture") or explicitly null placeholders —
  never fabricated numbers presented as results;
- JobCards bind circuit/provider/target/shots/mode/budget/expiry and enforce
  persistent single-use nonces across provider instances.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest

from dnalang.qc_ir import Circuit, Op
from dnalang.backends.cloud_sim import (
    BITSTRING_COUNTS,
    DEVICES,
    DRY_RUN,
    LIVE,
    PAULI_EXPECTATION,
    QUARANTINED_MOCK,
    CloudSimulatorProvider,
    JobCard,
    circuit_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bell() -> Circuit:
    return Circuit(2, 2, ops=[Op("h", (0,)), Op("cx", (0, 1))], name="bell")


def _card(circ: Circuit, device: str = "cpu", shots: Optional[int] = 1024,
          budget: float = 1.0, mode: str = BITSTRING_COUNTS, **kw) -> JobCard:
    return JobCard(device, shots, budget, mode, circuit_sha256=circuit_sha256(circ), **kw)


def test_device_matrix_modes():
    assert set(DEVICES) == {"cpu", "gpu", "mps.cpu", "mps.gpu", "pps.cpu"}
    assert DEVICES["cpu"]["measurement_mode"] == BITSTRING_COUNTS
    assert DEVICES["pps.cpu"]["measurement_mode"] == PAULI_EXPECTATION
    assert DEVICES["pps.cpu"]["max_qubits"] == 192


def test_dry_run_makes_no_counts_and_tags_clearly():
    provider = CloudSimulatorProvider()
    receipt = provider.run(_bell(), "cpu", shots=256, mode=DRY_RUN)
    assert receipt["execution_tag"] == DRY_RUN
    assert receipt["evidence_class"] == DRY_RUN
    assert receipt["hardware"] is False
    assert receipt["counts"] is None
    assert receipt["estimate"]["evidence_class"] == "ESTIMATE"


def test_mock_bitstring_counts_shot_conservation():
    provider = CloudSimulatorProvider()
    receipt = provider.run(_bell(), "cpu", shots=1000, mode=QUARANTINED_MOCK, seed=5)
    assert receipt["execution_tag"] == QUARANTINED_MOCK
    assert receipt["evidence_class"] == QUARANTINED_MOCK
    assert receipt["hardware"] is False
    assert receipt["shot_conservation"] == {"sum_counts": 1000, "shots": 1000, "match": True}
    assert sum(receipt["counts"].values()) == 1000
    assert len(receipt["counts_sha256"]) == 64


def test_mock_pauli_expectation_computes_real_fixture_values():
    """Assessment fix: <Z1> for H(0),Z(1) on |00> is +1.0 physically; the mock
    must compute it on a local simulator (labeled), not emit a fabricated 0.0."""
    pytest.importorskip("pennylane")
    provider = CloudSimulatorProvider()
    circ = Circuit(2, 0, ops=[Op("h", (0,)), Op("z", (1,))], name="obs")
    receipt = provider.run(circ, "pps.cpu", mode=QUARANTINED_MOCK, seed=1)
    assert receipt["measurement_mode"] == PAULI_EXPECTATION
    assert receipt["shots"] is None
    assert receipt["counts"] is None
    assert receipt["hardware"] is False
    assert receipt["execution_tag"] == QUARANTINED_MOCK  # never promoted
    term = receipt["observables"][0]
    assert term["pauli"] == "Z" and term["qubits"] == [1]
    assert term["value_source"] == "local-pennylane-fixture"
    assert term["expectation"] == pytest.approx(1.0, abs=1e-9)  # physical <Z1> = +1
    assert "NOT a cloud execution" in receipt["fixture_note"]
    assert receipt["pauli_weight_truncation"] == {"max_weight": 2, "threshold": 1e-5}


def test_mock_expectation_matches_independent_qiskit_statevector():
    """Independent engine cross-check (Qiskit little-endian Pauli strings:
    rightmost char acts on qubit 0, so 'IZ' = Z on qubit 0, 'ZI' = Z on qubit 1)."""
    pytest.importorskip("pennylane")
    qiskit = pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, Pauli
    provider = CloudSimulatorProvider()
    circ = Circuit(2, 0, ops=[Op("h", (0,)), Op("z", (1,))], name="obs")
    receipt = provider.run(circ, "pps.cpu", mode=QUARANTINED_MOCK, seed=1)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.z(1)
    sv = Statevector(qc)
    z0 = sv.expectation_value(Pauli("IZ")).real  # Z on qubit 0
    z1 = sv.expectation_value(Pauli("ZI")).real  # Z on qubit 1
    assert z0 == pytest.approx(0.0, abs=1e-9)
    assert z1 == pytest.approx(1.0, abs=1e-9)
    assert receipt["observables"][0]["expectation"] == pytest.approx(z1, abs=1e-9)


def test_mock_expectation_null_placeholder_when_no_local_simulator():
    code = (
        "import sys\n"
        "sys.modules['pennylane'] = None\n"
        "from dnalang.backends.cloud_sim import CloudSimulatorProvider\n"
        "from dnalang.qc_ir import Circuit, Op\n"
        "p = CloudSimulatorProvider()\n"
        "circ = Circuit(2, 0, ops=[Op('h', (0,)), Op('z', (1,))], name='obs')\n"
        "r = p.run(circ, 'pps.cpu', mode='QUARANTINED_MOCK', seed=1)\n"
        "t = r['observables'][0]\n"
        "assert t['expectation'] is None, t\n"
        "assert t['value_source'] == 'synthetic-placeholder', t\n"
        "assert 'placeholder' in r['fixture_note']\n"
        "assert r['shots'] is None and r['counts'] is None and r['hardware'] is False\n"
        "print('PLACEHOLDER_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PLACEHOLDER_OK" in proc.stdout


def test_live_fails_closed_without_allow_live():
    provider = CloudSimulatorProvider(token="dummy", allow_live=False)
    with pytest.raises(RuntimeError, match="allow_live=False"):
        provider.run(_bell(), "cpu", mode=LIVE, job_card=_card(_bell()))


def test_live_fails_closed_without_credentials():
    provider = CloudSimulatorProvider(token=None, allow_live=True)
    with pytest.raises(RuntimeError, match="credentials"):
        provider.run(_bell(), "cpu", mode=LIVE, job_card=_card(_bell()))


def test_live_requires_job_card_then_operator_gate_and_single_use():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    circ = _bell()
    with pytest.raises(RuntimeError, match="JobCard"):
        provider.run(circ, "cpu", mode=LIVE)  # no card
    card = _card(circ)
    with pytest.raises(RuntimeError, match="operator-gated"):
        provider.run(circ, "cpu", mode=LIVE, job_card=card)
    with pytest.raises(RuntimeError, match="single-use"):
        card.authorize()


def test_job_card_target_and_budget_mismatch_refused():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    circ = _bell()
    with pytest.raises(RuntimeError, match="target"):
        provider.run(circ, "cpu", mode=LIVE, job_card=_card(circ, device="gpu"))
    est = provider.estimate(circ, "gpu")
    assert est["estimated_cost_usd"] > 0
    with pytest.raises(RuntimeError, match="exceeds"):
        provider.run(circ, "gpu", mode=LIVE,
                     job_card=_card(circ, device="gpu", budget=0.0))


def test_adversarial_circuit_substitution_refused():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    bell = _bell()
    other = Circuit(2, 2, ops=[Op("x", (0,))], name="other")
    card = _card(bell)  # bound to bell digest
    with pytest.raises(RuntimeError, match="circuit substitution"):
        provider.run(other, "cpu", mode=LIVE, job_card=card)


def test_adversarial_measurement_mode_substitution_refused():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    circ = Circuit(2, 0, ops=[Op("z", (1,))], name="obs")
    card = _card(circ, device="pps.cpu", shots=None, mode=BITSTRING_COUNTS)  # wrong mode
    with pytest.raises(RuntimeError, match="mode substitution"):
        provider.run(circ, "pps.cpu", mode=LIVE, job_card=card)


def test_adversarial_shots_substitution_refused():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    circ = _bell()
    card = _card(circ, shots=100)
    with pytest.raises(RuntimeError, match="shots substitution"):
        provider.run(circ, "cpu", shots=200, mode=LIVE, job_card=card)


def test_adversarial_expired_card_refused():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    circ = _bell()
    card = _card(circ, ttl_seconds=-1.0)
    with pytest.raises(RuntimeError, match="expired"):
        provider.run(circ, "cpu", mode=LIVE, job_card=card)


def test_adversarial_missing_circuit_binding_refused():
    provider = CloudSimulatorProvider(token="dummy", allow_live=True)
    circ = _bell()
    card = JobCard("cpu", 1024, 1.0, BITSTRING_COUNTS)  # circuit_sha256=""
    with pytest.raises(RuntimeError, match="must bind circuit_sha256"):
        provider.run(circ, "cpu", mode=LIVE, job_card=card)


def test_adversarial_replay_across_restart_via_persistent_registry(tmp_path):
    """Reconstructed JobCard + new provider instance + same registry file must
    not replay the consumed nonce (persistent single-use)."""
    registry = tmp_path / "nonces.json"
    circ = _bell()
    p1 = CloudSimulatorProvider(token="dummy", allow_live=True, nonce_registry_path=registry)
    card = _card(circ)
    with pytest.raises(RuntimeError, match="operator-gated"):
        p1.run(circ, "cpu", mode=LIVE, job_card=card)
    assert registry.is_file()
    # Simulate restart: brand-new provider, reconstructed card with SAME nonce.
    p2 = CloudSimulatorProvider(token="dummy", allow_live=True, nonce_registry_path=registry)
    replay = JobCard("cpu", 1024, 1.0, BITSTRING_COUNTS,
                     circuit_sha256=circuit_sha256(circ), nonce=card.nonce)
    with pytest.raises(RuntimeError, match="replay"):
        p2.run(circ, "cpu", mode=LIVE, job_card=replay)


def test_width_ceiling_fail_closed():
    provider = CloudSimulatorProvider()
    wide = Circuit(40, 0, ops=[Op("h", (0,))], name="wide")
    with pytest.raises(ValueError, match="ceiling"):
        provider.estimate(wide, "cpu")


def test_sdk_gating_fails_closed_with_clear_message():
    code = (
        "import sys\n"
        "sys.modules['bluequbit'] = None\n"
        "from dnalang.backends.cloud_sim import CloudSimulatorProvider, JobCard, BITSTRING_COUNTS, circuit_sha256\n"
        "from dnalang.qc_ir import Circuit, Op\n"
        "p = CloudSimulatorProvider(token='dummy', allow_live=True)\n"
        "circ = Circuit(1, 0, ops=[Op('h', (0,))], name='c')\n"
        "card = JobCard('cpu', 1024, 1.0, BITSTRING_COUNTS, circuit_sha256=circuit_sha256(circ))\n"
        "try:\n"
        "    p.run(circ, 'cpu', mode='LIVE', job_card=card)\n"
        "    print('NO_RAISE')\n"
        "except ImportError as e:\n"
        "    assert \"pip install 'dnalang[bluequbit]'\" in str(e), str(e)\n"
        "    print('FAIL_CLOSED_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FAIL_CLOSED_OK" in proc.stdout
    assert "NO_RAISE" not in proc.stdout


def test_offline_modes_need_no_sdk_and_no_network():
    import inspect
    from dnalang.backends import cloud_sim
    src = inspect.getsource(cloud_sim)
    assert "urllib" not in src and "requests" not in src and "socket" not in src
    code = (
        "import sys\n"
        "sys.modules['bluequbit'] = None\n"
        "from dnalang.backends.cloud_sim import CloudSimulatorProvider\n"
        "from dnalang.qc_ir import Circuit, Op\n"
        "p = CloudSimulatorProvider()\n"
        "circ = Circuit(1, 0, ops=[Op('h', (0,))], name='c')\n"
        "r = p.run(circ, 'cpu', shots=16, mode='QUARANTINED_MOCK')\n"
        "assert r['shot_conservation']['match']\n"
        "print('OFFLINE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OFFLINE_OK" in proc.stdout


def test_discover_physical_qpu_refusal_and_endianness_canary():
    provider = CloudSimulatorProvider()
    catalog = provider.discover()
    assert set(catalog) == set(DEVICES)
    assert all(spec["hardware"] is False for spec in catalog.values())

    for qpu_target in ("quantum", "ibm_fez", "ionq_aria", "quantinuum_h2"):
        with pytest.raises(ValueError, match="refuses physical QPU target"):
            provider.estimate(_bell(), qpu_target)

    canary = provider.endianness_canary()
    assert canary["verified"] is True
    assert canary["expected_bitstring"] == "001"
    assert canary["endianness"] == "little_endian_q0_lsb"
