"""Phase C T1.1 tests: PennyLane backend lowers qc_ir.Circuit deterministically
to native PennyLane ops (no pennylane-qiskit), labels outputs SIMULATION, and
fails closed when the extra is missing or feed-forward is requested.

Parity is checked against the independent Aer backend (TVD bound on sampled
distributions) — two independent engines, not a converter round-trip.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from dnalang.qc_ir import Circuit, Op

pl = pytest.importorskip("pennylane")
from dnalang.backends import pennylane as pl_backend
from dnalang.backends import aer as aer_backend


def _tvd(counts_a: dict, counts_b: dict, shots: int) -> float:
    keys = set(counts_a) | set(counts_b)
    return 0.5 * sum(
        abs(counts_a.get(k, 0) / shots - counts_b.get(k, 0) / shots) for k in keys
    )


def _pl_to_qiskit_order(counts: dict) -> dict:
    """PennyLane counts keys are wire-0-leftmost; Qiskit is c0-rightmost."""
    return {k[::-1]: v for k, v in counts.items()}


def test_bell_state_parity_with_aer_and_labeling():
    circ = Circuit(2, 2, ops=[
        Op("h", (0,)), Op("cx", (0, 1)),
        Op("measure", (0,), cbit=0), Op("measure", (1,), cbit=1),
    ], name="bell")
    rec = pl_backend.run([circ], shots=4096, seed=42)[0]
    assert rec["evidence_class"] == "SIMULATION"
    assert rec["hardware"] is False
    assert rec["shot_conservation"]["match"] is True
    assert rec["shot_conservation"]["sum_counts"] == 4096
    assert "pennylane" in rec["engine"] and "default.qubit" in rec["engine"]
    assert len(rec["counts_sha256"]) == 64
    assert rec["terminal_measurements"] == [
        {"qubit": 0, "cbit": 0}, {"qubit": 1, "cbit": 1}]
    # Bell: only 00 and 11 (wire order symmetric, so no reversal ambiguity here)
    assert set(rec["counts"]) <= {"00", "11"}
    aer_counts = aer_backend.run([circ], shots=4096, seed=42)[0]
    assert _tvd(_pl_to_qiskit_order(rec["counts"]), aer_counts, 4096) < 0.05


def test_rx_pi_flips_qubit_deterministically():
    circ = Circuit(1, 1, ops=[Op("rx", (0,), (math.pi,))], name="flip")
    rec = pl_backend.run([circ], shots=256, seed=7)[0]
    assert rec["counts"] == {"1": 256}


def test_mixed_circuit_parity_with_aer():
    circ = Circuit(3, 3, ops=[
        Op("h", (0,)), Op("rx", (1,), (0.3,)), Op("ry", (2,), (0.7,)),
        Op("cx", (0, 1)), Op("cz", (1, 2)), Op("rz", (2,), (0.5,)),
        Op("swap", (0, 2)), Op("rzz", (0, 1), (0.4,)), Op("x", (1,)),
        Op("measure", (0,), cbit=0), Op("measure", (1,), cbit=1), Op("measure", (2,), cbit=2),
    ], name="mixed")
    rec = pl_backend.run([circ], shots=4096, seed=123)[0]
    aer_counts = aer_backend.run([circ], shots=4096, seed=123)[0]
    assert rec["shot_conservation"]["match"] is True
    assert _tvd(_pl_to_qiskit_order(rec["counts"]), aer_counts, 4096) < 0.05


def test_same_seed_same_counts_deterministic():
    circ = Circuit(2, 2, ops=[Op("h", (0,)), Op("cx", (0, 1))], name="bell")
    a = pl_backend.run([circ], shots=512, seed=99)[0]["counts"]
    b = pl_backend.run([circ], shots=512, seed=99)[0]["counts"]
    assert a == b


def test_fail_closed_when_pennylane_missing():
    code = (
        "import sys\n"
        "sys.modules['pennylane'] = None\n"
        "from dnalang.qc_ir import Circuit, Op\n"
        "from dnalang.backends import pennylane as plb\n"
        "circ = Circuit(1, 1, ops=[Op('h', (0,))], name='c')\n"
        "try:\n"
        "    plb.run([circ], shots=8)\n"
        "    print('NO_RAISE')\n"
        "except ImportError as e:\n"
        "    assert \"pip install 'dnalang[pennylane]'\" in str(e), str(e)\n"
        "    print('FAIL_CLOSED_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FAIL_CLOSED_OK" in proc.stdout
    assert "NO_RAISE" not in proc.stdout


def test_mid_circuit_measure_fails_closed():
    # measure on wire 0 followed by a later op on the SAME wire = feed-forward
    circ = Circuit(2, 2, ops=[Op("h", (0,)), Op("measure", (0,), cbit=0), Op("x", (0,))], name="ff")
    with pytest.raises(ValueError, match="feed-forward"):
        pl_backend.run([circ], shots=16, seed=1)


def test_delay_and_barrier_are_recorded_noops():
    circ = Circuit(1, 1, ops=[Op("barrier", (0,)), Op("delay", (0,), duration_s=1e-6), Op("x", (0,))], name="noop")
    rec = pl_backend.run([circ], shots=64, seed=3)[0]
    assert rec["noop_ops_skipped"] == ["barrier", "delay"]
    assert rec["counts"] == {"1": 64}
