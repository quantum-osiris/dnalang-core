"""Compiler output checked against the research library's ideal reference distributions.

research_library/evidence/ideal_results.json holds 141 zero-noise output distributions, produced
by the library's own small interpreter (research_library/reference.py), which does not use this
compiler. Each test here compiles one of those circuit sources with dnalang's real parser and
lowering, exports it through `Circuit.to_qiskit()`, takes the exact statevector, and compares the
outcome probabilities with the library's reference.

Scope, as the library's README states it: the references assume terminal measurement of every
qubit, little-endian outcome strings and ideal (no-op) waits and barriers. Passing here means the
compiler's gate lowering agrees with an independent ideal interpreter on these circuits. It is not
timing, scheduling, noise or hardware qualification. The two programs under
research_library/programs/ have no reference distribution and are not covered.

research_library/ is read only here; nothing in it is changed by these tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dnalang import lower, parse

LIB = Path(__file__).resolve().parent.parent / "research_library"
REFERENCES = LIB / "evidence" / "ideal_results.json"
REFERENCE_DIRS = ("original", "advanced", "expert")
EXPECTED_REFERENCES = 141  # the count the library's README states

# Largest allowed difference in any single outcome probability. Both sides are exact statevector
# simulations in double precision, so only rounding separates them.
ATOL = 1e-9

# Circuits the current compiler is known not to parse or lower, each with the reason. A circuit
# listed here must still fail (strict xfail), so a fix shows up; a circuit that fails and is not
# listed fails the suite. The list is empty because every reference circuit compiles at the time
# this test was added.
KNOWN_UNSUPPORTED: dict[str, str] = {}

# Lowered ops that carry no unitary action in the ideal reference: waits and barriers are no-ops
# there, and measurement is terminal (checked before simulation).
NON_UNITARY = {"measure", "barrier", "delay"}


def _load_references() -> list[dict]:
    return json.loads(REFERENCES.read_text())


_REFS = _load_references()


def _params():
    for ref in _REFS:
        marks = []
        if ref["path"] in KNOWN_UNSUPPORTED:
            marks.append(pytest.mark.xfail(reason=KNOWN_UNSUPPORTED[ref["path"]], strict=True))
        yield pytest.param(ref, id=ref["path"], marks=marks)


def _compile(source: Path):
    return lower(parse(source.read_text()))


def test_reference_set_matches_the_library_sources():
    paths = [r["path"] for r in _REFS]
    assert len(paths) == EXPECTED_REFERENCES
    assert len(set(paths)) == len(paths), "duplicate reference paths"
    on_disk = sorted(
        str(p.relative_to(LIB)) for d in REFERENCE_DIRS for p in (LIB / d).glob("*.dna")
    )
    assert sorted(paths) == on_disk, "references and circuit sources do not list the same files"
    stale = [
        r["path"]
        for r in _REFS
        if hashlib.sha256((LIB / r["path"]).read_bytes()).hexdigest() != r["sha256"]
    ]
    assert not stale, f"source changed since its reference was generated: {stale}"
    for path in KNOWN_UNSUPPORTED:
        assert path in paths, f"KNOWN_UNSUPPORTED names a circuit with no reference: {path}"


def _terminal_measurement_map(circ) -> dict[int, int]:
    """Return {qubit: cbit}, failing if the circuit breaks the reference's measurement model."""
    measured: dict[int, int] = {}
    for op in circ.ops:
        if op.name == "measure":
            (q,) = op.qubits
            assert q not in measured, f"qubit {q} measured twice"
            measured[q] = op.cbit
        elif op.name not in ("barrier", "delay"):
            reused = set(op.qubits) & set(measured)
            assert not reused, f"{op.name} acts on already-measured qubit(s) {sorted(reused)}"
    assert set(measured) == set(range(circ.n_qubits)), "not every qubit is measured"
    assert sorted(measured.values()) == list(range(circ.n_cbits)), "measure map is not a bijection"
    return measured


@pytest.mark.parametrize("ref", list(_params()))
def test_compiled_distribution_matches_reference(ref):
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    circ = _compile(LIB / ref["path"])
    assert circ.n_qubits == ref["qubits"]
    measure_map = _terminal_measurement_map(circ)

    exported = circ.to_qiskit()
    unitary_part = QuantumCircuit(exported.num_qubits)
    for inst in exported.data:
        if inst.operation.name in NON_UNITARY:
            continue
        unitary_part.append(inst.operation, [exported.find_bit(q).index for q in inst.qubits])
    probs = Statevector.from_instruction(unitary_part).probabilities()

    # Outcome strings are indexed by qubit (bit q of the integer is qubit q). With an identity
    # measure map this is also the classical register order; otherwise it is the qubit order the
    # reference uses.
    reference = {int(k, 2): v for k, v in ref["distribution"].items()}
    worst = max(range(len(probs)), key=lambda i: abs(probs[i] - reference.get(i, 0.0)))
    diff = abs(probs[worst] - reference.get(worst, 0.0))
    n = circ.n_qubits
    assert diff <= ATOL, (
        f"outcome {worst:0{n}b}: compiled {probs[worst]:.12f}, reference "
        f"{reference.get(worst, 0.0):.12f} (measure map {measure_map})"
    )
