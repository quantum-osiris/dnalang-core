"""PennyLane backend (Phase C, T1.1).

Deterministic lowering from :class:`dnalang.qc_ir.Circuit` IR to native
PennyLane operations on ``default.qubit`` — deliberately NOT via a
pennylane-qiskit converter, so this backend provides an independent
cross-framework verification path against the Aer backend and the pure-Python
reference simulators.

Contract:
- ``pennylane`` is an optional extra, imported lazily through
  :func:`dnalang.optional_deps.require` — importing this module never requires
  PennyLane, and invoking :func:`run` without it fails closed with a clear
  ``pip install 'dnalang[pennylane]'`` message.
- All outputs are labeled ``evidence_class="SIMULATION"``, ``hardware=False``.
  This backend never emits hardware receipts.
- Mid-circuit ``measure`` ops (feed-forward) are not supported in v1 and fail
  closed with an explicit error; ``delay``/``barrier`` are no-ops on the
  noiseless ``default.qubit`` device and are recorded as such.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

from ..qc_ir import Circuit, Op
from ..optional_deps import require

_NOOP_OPS = frozenset({"delay", "barrier"})


def _apply_op(qml: Any, op: Op) -> None:
    """Apply one IR op as a native PennyLane operation (deterministic mapping)."""
    name = op.name
    q = list(op.qubits)
    if name == "h":
        qml.Hadamard(wires=q[0])
    elif name == "x":
        qml.PauliX(wires=q[0])
    elif name == "y":
        qml.PauliY(wires=q[0])
    elif name == "z":
        qml.PauliZ(wires=q[0])
    elif name == "s":
        qml.S(wires=q[0])
    elif name == "t":
        qml.T(wires=q[0])
    elif name == "sx":
        qml.SX(wires=q[0])
    elif name == "rx":
        qml.RX(float(op.params[0]), wires=q[0])
    elif name == "ry":
        qml.RY(float(op.params[0]), wires=q[0])
    elif name == "rz":
        qml.RZ(float(op.params[0]), wires=q[0])
    elif name == "cx":
        qml.CNOT(wires=q)
    elif name == "cz":
        qml.CZ(wires=q)
    elif name == "swap":
        qml.SWAP(wires=q)
    elif name == "rzz":
        qml.PauliRot(float(op.params[0]), "ZZ", wires=q)
    elif name in _NOOP_OPS:
        return  # no-op on noiseless default.qubit; recorded in run() metadata
    elif name == "measure":
        raise ValueError(
            "mid-circuit 'measure' (feed-forward) is not supported by the "
            "PennyLane backend v1; export via to_qasm3() or fail closed"
        )
    else:
        raise ValueError(f"unsupported gate {name!r} in PennyLane backend")


def _terminal_measures(circuit: Circuit) -> List[Op]:
    """Return measure ops that are terminal on their wire; fail closed otherwise.

    A measure is terminal when no later op touches its qubit. Non-terminal
    measures imply classical feed-forward, which backend v1 does not support.
    Terminal measures are no-ops for sampling (counts sample every wire) and
    are recorded in the run metadata with their cbit mapping.
    """
    terminal: List[Op] = []
    ops = circuit.ops
    for idx, op in enumerate(ops):
        if op.name != "measure":
            continue
        wire = op.qubits[0]
        if any(later.name != "measure" and wire in later.qubits for later in ops[idx + 1:]):
            raise ValueError(
                "mid-circuit 'measure' (feed-forward) is not supported by the "
                "PennyLane backend v1; export via to_qasm3() or fail closed"
            )
        terminal.append(op)
    return terminal


def lower(circuit: Circuit, shots: int, seed: Optional[int] = None) -> Any:
    """Lower a validated Circuit to a PennyLane QNode returning bitstring counts.

    Deterministic: same circuit + same seed ⇒ same counts on default.qubit.
    Terminal measure ops are recorded, not applied (counts sample all wires).
    """
    qml = require("pennylane", "pennylane")
    circuit.validate()
    _terminal_measures(circuit)  # fail closed on feed-forward
    dev = qml.device("default.qubit", wires=circuit.n_qubits, shots=shots, seed=seed)
    ops = [op for op in circuit.ops if op.name not in _NOOP_OPS and op.name != "measure"]

    @qml.qnode(dev)
    def node() -> Any:
        for op in ops:
            _apply_op(qml, op)
        return qml.counts(wires=list(range(circuit.n_qubits)))

    return node


def run(circuits: List[Circuit], shots: int = 1024, seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """Execute circuits on default.qubit; returns SIMULATION-labeled count records.

    Each record carries shot conservation (sum(counts) == shots), the engine
    version, the seed, and a SHA-256 of the canonical counts for receipt chaining.
    """
    qml = require("pennylane", "pennylane")
    records: List[Dict[str, Any]] = []
    for circuit in circuits:
        terminal = _terminal_measures(circuit)
        node = lower(circuit, shots=shots, seed=seed)
        raw = node()
        counts = {str(k): int(v) for k, v in dict(raw).items()}
        total = sum(counts.values())
        records.append({
            "circuit": circuit.name,
            "engine": f"pennylane {qml.__version__} default.qubit",
            "evidence_class": "SIMULATION",
            "hardware": False,
            "shots": shots,
            "seed": seed,
            "counts": counts,
            "shot_conservation": {"sum_counts": total, "shots": shots, "match": total == shots},
            "counts_sha256": hashlib.sha256(
                json.dumps(counts, sort_keys=True).encode("utf-8")).hexdigest(),
            "noop_ops_skipped": sorted({op.name for op in circuit.ops if op.name in _NOOP_OPS}),
            "terminal_measurements": [
                {"qubit": op.qubits[0], "cbit": op.cbit} for op in terminal
            ],
        })
    return records
