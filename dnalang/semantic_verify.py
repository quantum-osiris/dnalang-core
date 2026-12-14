"""Formal & Numerical Semantic Verification Engine for DNA-Lang Quantum Circuits (F05).

Implements pure-Python complex linear algebra, Choi-Jamiolkowski superoperator verification,
GF(2) symplectic stabilizer algebra, Clifford Pauli-frame fault-propagation analysis, and
RFC 8785 Merkle-chained local rewrite certificate replay.

Operates cleanly under the lightweight core (zero top-level heavy imports; works even when
`numpy`, `scipy`, `qiskit`, `sympy`, and `networkx` are blocked).
"""
from __future__ import annotations

import cmath
import hashlib
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import rfc8785

from .qc_ir import ONE_Q, TWO_Q, Circuit, Op

SCHEMA = "osiris.dnalang.verification_cert.v1"
Verdict = Literal["VERIFIED", "REJECTED", "UNKNOWN"]
ComplexMatrix = List[List[complex]]
ComplexVector = List[complex]


def _jcs_sanitize(value: Any) -> Any:
    """Recursively normalize Python values into finite RFC 8785 JCS-serializable structures."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            safe_none: Optional[float] = None
            return safe_none
        return 0.0 if value == 0.0 else value
    if isinstance(value, complex):
        return {"re": _jcs_sanitize(value.real), "im": _jcs_sanitize(value.imag)}
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(k): _jcs_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jcs_sanitize(x) for x in value]
    return str(value)


@dataclass(frozen=True)
class VerificationCertificate:
    """Tamper-evident RFC 8785 semantic verification certificate."""

    schema: str
    check_kind: str
    verdict: Verdict
    metric_name: str
    metric_value: Optional[float]
    tolerance: float
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        clean_metric = _jcs_sanitize(self.metric_value)
        clean_tol = _jcs_sanitize(self.tolerance)
        return {
            "schema": str(self.schema),
            "check_kind": str(self.check_kind),
            "verdict": str(self.verdict),
            "metric_name": str(self.metric_name),
            "metric_value": clean_metric,
            "tolerance": 0.0 if clean_tol is None else float(clean_tol),
            "details": _jcs_sanitize(self.details),
            "execution_class": "CLASSICAL_SIMULATOR",
            "hardware": False,
            "authority_granted": False,
        }

    def jcs_bytes(self) -> bytes:
        return rfc8785.dumps(self.to_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.jcs_bytes()).hexdigest()


def _cert(
    check_kind: str,
    verdict: Verdict,
    metric_name: str,
    metric_value: Optional[float],
    tolerance: float,
    details: Dict[str, Any],
) -> VerificationCertificate:
    safe_val: Optional[float] = None
    if metric_value is not None and math.isfinite(float(metric_value)):
        safe_val = 0.0 if float(metric_value) == 0.0 else float(metric_value)
    return VerificationCertificate(
        schema=SCHEMA,
        check_kind=check_kind,
        verdict=verdict,
        metric_name=metric_name,
        metric_value=safe_val,
        tolerance=float(tolerance),
        details=details,
    )


# ---------------------------------------------------------------------------
# Pure-Python Single-Qubit Matrices & Statevector / Unitary Simulators (<= 8Q)
# ---------------------------------------------------------------------------

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def single_qubit_gate_matrix(name: str, params: Sequence[float] = ()) -> Tuple[Tuple[complex, complex], Tuple[complex, complex]]:
    """Return exact 2x2 unitary matrix for a supported 1Q gate."""
    if name == "h":
        s = complex(_INV_SQRT2, 0.0)
        return ((s, s), (s, -s))
    if name == "x":
        return ((0j, 1.0 + 0j), (1.0 + 0j, 0j))
    if name == "y":
        return ((0j, -1j), (1j, 0j))
    if name == "z":
        return ((1.0 + 0j, 0j), (0j, -1.0 + 0j))
    if name == "s":
        return ((1.0 + 0j, 0j), (0j, 1j))
    if name == "t":
        return ((1.0 + 0j, 0j), (0j, cmath.exp(1j * math.pi / 4.0)))
    if name == "sx":
        return ((0.5 + 0.5j, 0.5 - 0.5j), (0.5 - 0.5j, 0.5 + 0.5j))
    if name == "rx":
        half = float(params[0]) / 2.0
        c = complex(math.cos(half), 0.0)
        is_ = -1j * math.sin(half)
        return ((c, is_), (is_, c))
    if name == "ry":
        half = float(params[0]) / 2.0
        c = complex(math.cos(half), 0.0)
        sn = complex(math.sin(half), 0.0)
        return ((c, -sn), (sn, c))
    if name == "rz":
        half = float(params[0]) / 2.0
        return ((cmath.exp(-1j * half), 0j), (0j, cmath.exp(1j * half)))
    raise ValueError(f"Unsupported single-qubit gate {name!r}")


def _apply_op_to_statevector(vec: ComplexVector, n_qubits: int, op: Op) -> Tuple[bool, Optional[str]]:
    """Mutate `vec` in-place under `op` (qubit 0 = MSB). Returns `(ok, error_reason)`."""
    ok_reason: Optional[str] = None
    if op.name in ("barrier", "delay"):
        return True, ok_reason
    if op.name not in ONE_Q and op.name not in TWO_Q:
        return False, f"non_unitary_op:{op.name}"

    dim = 1 << n_qubits
    if op.name in ONE_Q:
        q = op.qubits[0]
        bit = 1 << (n_qubits - 1 - q)
        (g00, g01), (g10, g11) = single_qubit_gate_matrix(op.name, op.params)
        step = bit << 1
        for base in range(0, dim, step):
            for offset in range(bit):
                i0 = base + offset
                i1 = i0 | bit
                a0 = vec[i0]
                a1 = vec[i1]
                vec[i0] = g00 * a0 + g01 * a1
                vec[i1] = g10 * a0 + g11 * a1
        return True, ok_reason

    q0, q1 = op.qubits
    b0 = 1 << (n_qubits - 1 - q0)
    b1 = 1 << (n_qubits - 1 - q1)
    if op.name == "cx":
        for idx in range(dim):
            if (idx & b0) and not (idx & b1):
                partner = idx | b1
                vec[idx], vec[partner] = vec[partner], vec[idx]
        return True, ok_reason
    if op.name == "cz":
        mask = b0 | b1
        for idx in range(dim):
            if (idx & mask) == mask:
                vec[idx] = -vec[idx]
        return True, ok_reason
    if op.name == "swap":
        for idx in range(dim):
            if not (idx & b0) and (idx & b1):
                partner = (idx | b0) & ~b1
                vec[idx], vec[partner] = vec[partner], vec[idx]
        return True, ok_reason
    if op.name == "rzz":
        half = float(op.params[0]) / 2.0
        same_ph = cmath.exp(-1j * half)
        diff_ph = cmath.exp(1j * half)
        for idx in range(dim):
            s0 = 1 if (idx & b0) else 0
            s1 = 1 if (idx & b1) else 0
            vec[idx] *= same_ph if (s0 == s1) else diff_ph
        return True, ok_reason

    return False, f"unsupported_two_qubit_op:{op.name}"


def simulate_statevector(
    circ: Circuit,
    *,
    max_qubits: int = 8,
) -> Tuple[str, Optional[ComplexVector], Optional[str]]:
    """Simulate `circ` from |0...0> in pure Python. Returns `(status, statevector, reason)`."""
    circ.validate()
    if circ.n_qubits > max_qubits:
        none_vec: Optional[ComplexVector] = None
        return "UNKNOWN", none_vec, f"n_qubits={circ.n_qubits} exceeds max_qubits={max_qubits}"
    for op in circ.ops:
        if op.name not in ONE_Q and op.name not in TWO_Q and op.name not in ("barrier", "delay"):
            none_vec2: Optional[ComplexVector] = None
            return "UNKNOWN", none_vec2, f"non_unitary_operation:{op.name}"

    dim = 1 << circ.n_qubits
    vec: ComplexVector = [0j] * dim
    vec[0] = 1.0 + 0j
    for op in circ.ops:
        ok, err = _apply_op_to_statevector(vec, circ.n_qubits, op)
        if not ok:
            none_vec3: Optional[ComplexVector] = None
            return "UNKNOWN", none_vec3, err
    ok_none: Optional[str] = None
    return "OK", vec, ok_none


def simulate_unitary(
    circ: Circuit,
    *,
    max_qubits: int = 6,
) -> Tuple[str, Optional[ComplexMatrix], Optional[str]]:
    """Construct full 2^n x 2^n unitary matrix for `circ` in pure Python."""
    circ.validate()
    if circ.n_qubits > max_qubits:
        none_mat: Optional[ComplexMatrix] = None
        return "UNKNOWN", none_mat, f"n_qubits={circ.n_qubits} exceeds max_qubits={max_qubits}"
    for op in circ.ops:
        if op.name not in ONE_Q and op.name not in TWO_Q and op.name not in ("barrier", "delay"):
            none_mat2: Optional[ComplexMatrix] = None
            return "UNKNOWN", none_mat2, f"non_unitary_operation:{op.name}"

    n_q = circ.n_qubits
    dim = 1 << n_q
    mat: ComplexMatrix = [[1.0 + 0j if r == c else 0j for c in range(dim)] for r in range(dim)]

    for op in circ.ops:
        if op.name in ("barrier", "delay"):
            continue
        if op.name in ONE_Q:
            q = op.qubits[0]
            bit = 1 << (n_q - 1 - q)
            (g00, g01), (g10, g11) = single_qubit_gate_matrix(op.name, op.params)
            step = bit << 1
            for base in range(0, dim, step):
                for offset in range(bit):
                    r0 = base + offset
                    r1 = r0 | bit
                    row0 = mat[r0]
                    row1 = mat[r1]
                    mat[r0] = [g00 * a + g01 * b for a, b in zip(row0, row1)]
                    mat[r1] = [g10 * a + g11 * b for a, b in zip(row0, row1)]
        elif op.name == "cx":
            b0 = 1 << (n_q - 1 - op.qubits[0])
            b1 = 1 << (n_q - 1 - op.qubits[1])
            for r in range(dim):
                if (r & b0) and not (r & b1):
                    rp = r | b1
                    mat[r], mat[rp] = mat[rp], mat[r]
        elif op.name == "cz":
            mask = (1 << (n_q - 1 - op.qubits[0])) | (1 << (n_q - 1 - op.qubits[1]))
            for r in range(dim):
                if (r & mask) == mask:
                    mat[r] = [-v for v in mat[r]]
        elif op.name == "swap":
            b0 = 1 << (n_q - 1 - op.qubits[0])
            b1 = 1 << (n_q - 1 - op.qubits[1])
            for r in range(dim):
                if not (r & b0) and (r & b1):
                    rp = (r | b0) & ~b1
                    mat[r], mat[rp] = mat[rp], mat[r]
        elif op.name == "rzz":
            b0 = 1 << (n_q - 1 - op.qubits[0])
            b1 = 1 << (n_q - 1 - op.qubits[1])
            half = float(op.params[0]) / 2.0
            same_ph = cmath.exp(-1j * half)
            diff_ph = cmath.exp(1j * half)
            for r in range(dim):
                ph = same_ph if (bool(r & b0) == bool(r & b1)) else diff_ph
                mat[r] = [ph * v for v in mat[r]]

    ok_none: Optional[str] = None
    return "OK", mat, ok_none


# ---------------------------------------------------------------------------
# Mode (a): Unitary Equivalence
# ---------------------------------------------------------------------------

def verify_unitary_equivalence(
    circ_a: Circuit,
    circ_b: Circuit,
    *,
    max_qubits: int = 6,
    tol: float = 1e-9,
) -> VerificationCertificate:
    """Global-phase-invariant unitary equivalence check |Tr(U_A^dagger U_B)| / 2^n >= 1 - tol."""
    circ_a.validate()
    circ_b.validate()
    st_a, u_a, err_a = simulate_unitary(circ_a, max_qubits=max_qubits)
    if st_a != "OK" or u_a is None:
        return _cert(
            "unitary_equivalence",
            "UNKNOWN",
            "process_overlap",
            None,
            tol,
            {"reason": err_a or "simulation_unavailable", "circuit": "circ_a", "n_qubits": circ_a.n_qubits},
        )
    st_b, u_b, err_b = simulate_unitary(circ_b, max_qubits=max_qubits)
    if st_b != "OK" or u_b is None:
        return _cert(
            "unitary_equivalence",
            "UNKNOWN",
            "process_overlap",
            None,
            tol,
            {"reason": err_b or "simulation_unavailable", "circuit": "circ_b", "n_qubits": circ_b.n_qubits},
        )

    if circ_a.n_qubits != circ_b.n_qubits:
        return _cert(
            "unitary_equivalence",
            "REJECTED",
            "process_overlap",
            0.0,
            tol,
            {
                "reason": "qubit_count_mismatch",
                "n_qubits_a": circ_a.n_qubits,
                "n_qubits_b": circ_b.n_qubits,
            },
        )

    dim = 1 << circ_a.n_qubits
    trace_inner = 0j
    for row_a, row_b in zip(u_a, u_b):
        for va, vb in zip(row_a, row_b):
            trace_inner += va.conjugate() * vb
    overlap = abs(trace_inner) / float(dim)
    verdict: Verdict = "VERIFIED" if overlap >= 1.0 - tol else "REJECTED"
    return _cert(
        "unitary_equivalence",
        verdict,
        "process_overlap",
        overlap,
        tol,
        {
            "n_qubits": circ_a.n_qubits,
            "dim": dim,
            "circ_a_sha256": circ_a.sha256(),
            "circ_b_sha256": circ_b.sha256(),
        },
    )


# ---------------------------------------------------------------------------
# Mode (b): State Preparation Equivalence
# ---------------------------------------------------------------------------

def verify_state_preparation(
    circ_a: Circuit,
    circ_b: Circuit,
    *,
    max_qubits: int = 8,
    tol: float = 1e-9,
) -> VerificationCertificate:
    """Verify state-preparation equivalence |<psi_A | psi_B>|^2 >= 1 - tol from |0...0>."""
    circ_a.validate()
    circ_b.validate()
    st_a, psi_a, err_a = simulate_statevector(circ_a, max_qubits=max_qubits)
    if st_a != "OK" or psi_a is None:
        return _cert(
            "state_preparation",
            "UNKNOWN",
            "state_fidelity",
            None,
            tol,
            {"reason": err_a or "simulation_unavailable", "circuit": "circ_a", "n_qubits": circ_a.n_qubits},
        )
    st_b, psi_b, err_b = simulate_statevector(circ_b, max_qubits=max_qubits)
    if st_b != "OK" or psi_b is None:
        return _cert(
            "state_preparation",
            "UNKNOWN",
            "state_fidelity",
            None,
            tol,
            {"reason": err_b or "simulation_unavailable", "circuit": "circ_b", "n_qubits": circ_b.n_qubits},
        )

    if circ_a.n_qubits != circ_b.n_qubits:
        return _cert(
            "state_preparation",
            "REJECTED",
            "state_fidelity",
            0.0,
            tol,
            {
                "reason": "qubit_count_mismatch",
                "n_qubits_a": circ_a.n_qubits,
                "n_qubits_b": circ_b.n_qubits,
            },
        )

    inner = sum(a.conjugate() * b for a, b in zip(psi_a, psi_b))
    fidelity = (inner.real * inner.real) + (inner.imag * inner.imag)
    verdict: Verdict = "VERIFIED" if fidelity >= 1.0 - tol else "REJECTED"
    return _cert(
        "state_preparation",
        verdict,
        "state_fidelity",
        fidelity,
        tol,
        {
            "n_qubits": circ_a.n_qubits,
            "circ_a_sha256": circ_a.sha256(),
            "circ_b_sha256": circ_b.sha256(),
        },
    )


# ---------------------------------------------------------------------------
# Mode (c) & (d): CPTP Quantum Channels & Classical-Quantum Instruments
# ---------------------------------------------------------------------------

def _coerce_matrix(mat: Any, dim: int) -> Optional[ComplexMatrix]:
    try:
        rows = [[complex(x) for x in row] for row in mat]
    except TypeError:
        bad_mat: Optional[ComplexMatrix] = None
        return bad_mat
    if len(rows) != dim or any(len(r) != dim for r in rows):
        bad_dim: Optional[ComplexMatrix] = None
        return bad_dim
    return rows


def _completeness_frobenius_error(kraus_list: Sequence[ComplexMatrix], dim: int) -> float:
    """Compute || sum_k K_k^dagger K_k - I_d ||_F."""
    acc = [[0j for _ in range(dim)] for _ in range(dim)]
    for k_mat in kraus_list:
        for i in range(dim):
            for j in range(dim):
                s = 0j
                for r in range(dim):
                    s += k_mat[r][i].conjugate() * k_mat[r][j]
                acc[i][j] += s
    sq_err = 0.0
    for i in range(dim):
        for j in range(dim):
            diff = acc[i][j] - (1.0 + 0j if i == j else 0j)
            sq_err += diff.real * diff.real + diff.imag * diff.imag
    return math.sqrt(sq_err)


def _choi_matrix(kraus_list: Sequence[ComplexMatrix], dim: int) -> ComplexMatrix:
    """Construct d^2 x d^2 Choi matrix Lambda(E) = sum_{i,j} |i><j| (x) E(|i><j|)."""
    d2 = dim * dim
    choi = [[0j for _ in range(d2)] for _ in range(d2)]
    for k_mat in kraus_list:
        # vec[i * dim + r] = K[r][i]
        vec = [k_mat[r][i] for i in range(dim) for r in range(dim)]
        for a in range(d2):
            va = vec[a]
            if va == 0j:
                continue
            row = choi[a]
            for b in range(d2):
                row[b] += va * vec[b].conjugate()
    return choi


def _frobenius_distance(mat_a: ComplexMatrix, mat_b: ComplexMatrix) -> float:
    sq = 0.0
    for row_a, row_b in zip(mat_a, mat_b):
        for a, b in zip(row_a, row_b):
            d = a - b
            sq += d.real * d.real + d.imag * d.imag
    return math.sqrt(sq)


def verify_quantum_channel_equivalence(
    kraus_a: Sequence[Any],
    kraus_b: Sequence[Any],
    n_qubits: int,
    *,
    max_qubits: int = 3,
    tol: float = 1e-8,
) -> VerificationCertificate:
    """Verify CPTP completeness and Choi-matrix equivalence ||Lambda_A - Lambda_B||_F <= tol."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        return _cert(
            "quantum_channel_equivalence",
            "REJECTED",
            "choi_frobenius_distance",
            None,
            tol,
            {"reason": "invalid_n_qubits", "n_qubits": n_qubits},
        )
    if n_qubits > max_qubits:
        return _cert(
            "quantum_channel_equivalence",
            "UNKNOWN",
            "choi_frobenius_distance",
            None,
            tol,
            {"reason": "exceeds_max_qubits", "n_qubits": n_qubits, "max_qubits": max_qubits},
        )

    dim = 1 << n_qubits
    if not kraus_a or not kraus_b:
        return _cert(
            "quantum_channel_equivalence",
            "REJECTED",
            "choi_frobenius_distance",
            None,
            tol,
            {"reason": "empty_kraus_operators"},
        )

    mats_a: List[ComplexMatrix] = []
    for k in kraus_a:
        cm = _coerce_matrix(k, dim)
        if cm is None:
            return _cert(
                "quantum_channel_equivalence",
                "REJECTED",
                "choi_frobenius_distance",
                None,
                tol,
                {"reason": "invalid_kraus_dimension_a", "expected_dim": dim},
            )
        mats_a.append(cm)

    mats_b: List[ComplexMatrix] = []
    for k in kraus_b:
        cm = _coerce_matrix(k, dim)
        if cm is None:
            return _cert(
                "quantum_channel_equivalence",
                "REJECTED",
                "choi_frobenius_distance",
                None,
                tol,
                {"reason": "invalid_kraus_dimension_b", "expected_dim": dim},
            )
        mats_b.append(cm)

    comp_a = _completeness_frobenius_error(mats_a, dim)
    comp_b = _completeness_frobenius_error(mats_b, dim)
    if comp_a > tol or comp_b > tol:
        return _cert(
            "quantum_channel_equivalence",
            "REJECTED",
            "choi_frobenius_distance",
            max(comp_a, comp_b),
            tol,
            {
                "reason": "not_cptp",
                "completeness_error_a": comp_a,
                "completeness_error_b": comp_b,
            },
        )

    choi_a = _choi_matrix(mats_a, dim)
    choi_b = _choi_matrix(mats_b, dim)
    dist = _frobenius_distance(choi_a, choi_b)
    verdict: Verdict = "VERIFIED" if dist <= tol else "REJECTED"
    return _cert(
        "quantum_channel_equivalence",
        verdict,
        "choi_frobenius_distance",
        dist,
        tol,
        {
            "n_qubits": n_qubits,
            "kraus_rank_a": len(mats_a),
            "kraus_rank_b": len(mats_b),
            "completeness_error_a": comp_a,
            "completeness_error_b": comp_b,
        },
    )


def verify_cq_instrument_equivalence(
    instrument_a: Mapping[str, Sequence[Any]],
    instrument_b: Mapping[str, Sequence[Any]],
    n_qubits: int,
    *,
    max_qubits: int = 3,
    tol: float = 1e-8,
) -> VerificationCertificate:
    """Verify classical-quantum instrument TP completeness and per-outcome Choi equivalence."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        return _cert(
            "cq_instrument_equivalence",
            "REJECTED",
            "max_outcome_choi_distance",
            None,
            tol,
            {"reason": "invalid_n_qubits", "n_qubits": n_qubits},
        )
    if n_qubits > max_qubits:
        return _cert(
            "cq_instrument_equivalence",
            "UNKNOWN",
            "max_outcome_choi_distance",
            None,
            tol,
            {"reason": "exceeds_max_qubits", "n_qubits": n_qubits, "max_qubits": max_qubits},
        )
    if not instrument_a or not instrument_b:
        return _cert(
            "cq_instrument_equivalence",
            "REJECTED",
            "max_outcome_choi_distance",
            None,
            tol,
            {"reason": "empty_instrument"},
        )

    dim = 1 << n_qubits
    parsed_a: Dict[str, List[ComplexMatrix]] = {}
    all_a: List[ComplexMatrix] = []
    for outcome, ops in instrument_a.items():
        key = str(outcome)
        parsed_a[key] = []
        for k in ops:
            cm = _coerce_matrix(k, dim)
            if cm is None:
                return _cert(
                    "cq_instrument_equivalence",
                    "REJECTED",
                    "max_outcome_choi_distance",
                    None,
                    tol,
                    {"reason": "invalid_kraus_dimension_a", "outcome": key},
                )
            parsed_a[key].append(cm)
            all_a.append(cm)

    parsed_b: Dict[str, List[ComplexMatrix]] = {}
    all_b: List[ComplexMatrix] = []
    for outcome, ops in instrument_b.items():
        key = str(outcome)
        parsed_b[key] = []
        for k in ops:
            cm = _coerce_matrix(k, dim)
            if cm is None:
                return _cert(
                    "cq_instrument_equivalence",
                    "REJECTED",
                    "max_outcome_choi_distance",
                    None,
                    tol,
                    {"reason": "invalid_kraus_dimension_b", "outcome": key},
                )
            parsed_b[key].append(cm)
            all_b.append(cm)

    comp_a = _completeness_frobenius_error(all_a, dim)
    comp_b = _completeness_frobenius_error(all_b, dim)
    if comp_a > tol or comp_b > tol:
        return _cert(
            "cq_instrument_equivalence",
            "REJECTED",
            "max_outcome_choi_distance",
            max(comp_a, comp_b),
            tol,
            {
                "reason": "instrument_not_trace_preserving",
                "completeness_error_a": comp_a,
                "completeness_error_b": comp_b,
            },
        )

    all_outcomes = sorted(set(parsed_a.keys()) | set(parsed_b.keys()))
    per_outcome_dist: Dict[str, float] = {}
    for outcome in all_outcomes:
        choi_a = _choi_matrix(parsed_a.get(outcome, []), dim)
        choi_b = _choi_matrix(parsed_b.get(outcome, []), dim)
        per_outcome_dist[outcome] = _frobenius_distance(choi_a, choi_b)

    max_dist = max(per_outcome_dist.values()) if per_outcome_dist else 0.0
    verdict: Verdict = "VERIFIED" if max_dist <= tol else "REJECTED"
    return _cert(
        "cq_instrument_equivalence",
        verdict,
        "max_outcome_choi_distance",
        max_dist,
        tol,
        {
            "n_qubits": n_qubits,
            "outcomes": all_outcomes,
            "per_outcome_choi_distance": per_outcome_dist,
            "completeness_error_a": comp_a,
            "completeness_error_b": comp_b,
        },
    )


# ---------------------------------------------------------------------------
# Mode (e) & (f): GF(2) Stabilizer Codespace & Clifford Fault Propagation
# ---------------------------------------------------------------------------

# Single-qubit Pauli multiplication phase table in units of i^p (p mod 4)
# Encoding: I=(0,0), X=(1,0), Z=(0,1), Y=(1,1)
_PAULI_MUL_PHASE: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {
    ((0, 0), (0, 0)): 0, ((0, 0), (1, 0)): 0, ((0, 0), (0, 1)): 0, ((0, 0), (1, 1)): 0,
    ((1, 0), (0, 0)): 0, ((0, 1), (0, 0)): 0, ((1, 1), (0, 0)): 0,
    ((1, 0), (1, 0)): 0, ((0, 1), (0, 1)): 0, ((1, 1), (1, 1)): 0,
    ((1, 0), (1, 1)): 1, ((1, 1), (1, 0)): 3,  # X*Y = +iZ, Y*X = -iZ
    ((1, 1), (0, 1)): 1, ((0, 1), (1, 1)): 3,  # Y*Z = +iX, Z*Y = -iX
    ((0, 1), (1, 0)): 1, ((1, 0), (0, 1)): 3,  # Z*X = +iY, X*Z = -iY
}


def _parse_signed_pauli(raw: str) -> Tuple[int, int, int, int]:
    """Parse '[+-]?[IXYZ]+' into `(n_qubits, x_mask, z_mask, phase_mod4)`.

    Bit position `(n_qubits - 1 - q)` corresponds to qubit `q` (character index `q`).
    """
    s = raw.strip().upper()
    if not s:
        raise ValueError("Empty Pauli string")
    phase = 0
    if s[0] == "+":
        s = s[1:]
    elif s[0] == "-":
        phase = 2
        s = s[1:]
    if not s:
        raise ValueError(f"Pauli string {raw!r} has sign without operators")

    n = len(s)
    x_mask = 0
    z_mask = 0
    for q, ch in enumerate(s):
        bit = 1 << (n - 1 - q)
        if ch == "I":
            x_mask |= 0
        elif ch == "X":
            x_mask |= bit
        elif ch == "Z":
            z_mask |= bit
        elif ch == "Y":
            x_mask |= bit
            z_mask |= bit
        else:
            raise ValueError(f"Invalid Pauli character {ch!r} in {raw!r}")
    return n, x_mask, z_mask, phase


def _symplectic_commutes(x1: int, z1: int, x2: int, z2: int) -> bool:
    """Return True iff two n-qubit Paulis commute over GF(2)."""
    ip = ((x1 & z2).bit_count() + (z1 & x2).bit_count()) & 1
    return ip == 0


def _pauli_multiply(n_qubits: int, a: Tuple[int, int, int], b: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Exact n-qubit signed Pauli multiplication returning `(x_mask, z_mask, phase_mod4)`."""
    xa, za, pa = a
    xb, zb, pb = b
    ph = (pa + pb) & 3
    for q in range(n_qubits):
        shift = n_qubits - 1 - q
        p1 = ((xa >> shift) & 1, (za >> shift) & 1)
        p2 = ((xb >> shift) & 1, (zb >> shift) & 1)
        ph = (ph + _PAULI_MUL_PHASE[(p1, p2)]) & 3
    return (xa ^ xb, za ^ zb, ph)


def _stabilizer_gaussian_elimination(
    n_qubits: int,
    generators: Sequence[Tuple[int, int, int]],
) -> Tuple[int, bool, List[Tuple[int, int, int]]]:
    """GF(2) Gaussian elimination with exact Pauli phase tracking.

    Returns `(rank, has_minus_identity, basis_rows)`.
    """
    rows = list(generators)
    m = len(rows)
    piv_row = 0
    has_minus_id = False

    for col in range(2 * n_qubits):
        is_x = col < n_qubits
        bit = 1 << (n_qubits - 1 - (col if is_x else col - n_qubits))
        found = -1
        for r in range(piv_row, m):
            mask = rows[r][0] if is_x else rows[r][1]
            if mask & bit:
                found = r
                break
        if found == -1:
            continue
        if found != piv_row:
            rows[piv_row], rows[found] = rows[found], rows[piv_row]
        for r in range(m):
            if r != piv_row:
                mask = rows[r][0] if is_x else rows[r][1]
                if mask & bit:
                    rows[r] = _pauli_multiply(n_qubits, rows[r], rows[piv_row])
                    if rows[r][0] == 0 and rows[r][1] == 0 and rows[r][2] == 2:
                        has_minus_id = True
        piv_row += 1

    for r in range(piv_row, m):
        if rows[r][0] == 0 and rows[r][1] == 0 and rows[r][2] == 2:
            has_minus_id = True

    return piv_row, has_minus_id, rows[:piv_row]


def _in_gf2_span(n_qubits: int, basis_rows: Sequence[Tuple[int, int, int]], x: int, z: int) -> bool:
    """Return True iff unsigned Pauli `(x, z)` lies in the GF(2) span of reduced `basis_rows`."""
    cx, cz = x, z
    for bx, bz, _ in basis_rows:
        # Find leading bit of (bx, bz)
        if bx != 0:
            lead = 1 << (bx.bit_length() - 1)
            if cx & lead:
                cx ^= bx
                cz ^= bz
        elif bz != 0:
            lead = 1 << (bz.bit_length() - 1)
            if cz & lead:
                cx ^= bx
                cz ^= bz
    return cx == 0 and cz == 0


def _compute_code_distance(
    n_qubits: int,
    stab_rows: Sequence[Tuple[int, int, int]],
    basis_rows: Sequence[Tuple[int, int, int]],
    k_logical: int,
) -> int:
    """Compute exact minimum weight of C(S) \\ S (for n <= 9 up to weight 5, else up to weight 3)."""
    if k_logical <= 0:
        # Stabilizer state (k=0): return minimum non-trivial stabilizer weight
        min_w = n_qubits
        for x, z, _ in stab_rows:
            w = (x | z).bit_count()
            if 0 < w < min_w:
                min_w = w
        return min_w

    max_search_weight = min(n_qubits, 5 if n_qubits <= 9 else 3)
    single_paulis = ((1, 0), (0, 1), (1, 1))  # X, Z, Y

    for w in range(1, max_search_weight + 1):
        for sites in itertools.combinations(range(n_qubits), w):
            shifts = [n_qubits - 1 - q for q in sites]
            for choices in itertools.product(single_paulis, repeat=w):
                xm = 0
                zm = 0
                for sh, (px, pz) in zip(shifts, choices):
                    if px:
                        xm |= 1 << sh
                    if pz:
                        zm |= 1 << sh
                if all(_symplectic_commutes(xm, zm, sx, sz) for sx, sz, _ in stab_rows):
                    if not _in_gf2_span(n_qubits, basis_rows, xm, zm):
                        return w
    return max_search_weight + 1


def _apply_signed_pauli_to_state(
    vec: ComplexVector,
    n_qubits: int,
    x_mask: int,
    z_mask: int,
    phase_mod4: int,
) -> ComplexVector:
    """Compute `(i^phase_mod4 * P) |vec>` for signed n-qubit Pauli `(x_mask, z_mask, phase_mod4)`."""
    dim = 1 << n_qubits
    global_sign = (1.0 + 0j, 1j, -1.0 + 0j, -1j)[phase_mod4 & 3]
    y_mask = x_mask & z_mask
    y_count = y_mask.bit_count()
    # On |idx>, P_q |b> gives:
    #   X: |1-b>, factor 1
    #   Z: |b>,   factor (-1)^b
    #   Y: |1-b>, factor i * (-1)^b
    i_pow_y = (1.0 + 0j, 1j, -1.0 + 0j, -1j)[y_count & 3]
    pref = global_sign * i_pow_y
    out: ComplexVector = [0j] * dim
    for idx, amp in enumerate(vec):
        if amp == 0j:
            continue
        out_idx = idx ^ x_mask
        neg = (idx & z_mask).bit_count() & 1
        out[out_idx] = (-pref * amp) if neg else (pref * amp)
    return out


def verify_stabilizer_codespace(
    stabilizers: Sequence[str],
    logical_x: Sequence[str],
    logical_z: Sequence[str],
    encoder: Optional[Circuit] = None,
    *,
    max_encoder_qubits: int = 7,
    tol: float = 1e-8,
) -> VerificationCertificate:
    """Verify GF(2) stabilizer group, logical commutation algebra, distance, and optional encoder."""
    if not stabilizers:
        return _cert(
            "stabilizer_codespace",
            "REJECTED",
            "code_distance",
            None,
            tol,
            {"reason": "empty_stabilizers"},
        )

    try:
        parsed_stabs = [_parse_signed_pauli(s) for s in stabilizers]
        parsed_lx = [_parse_signed_pauli(s) for s in logical_x]
        parsed_lz = [_parse_signed_pauli(s) for s in logical_z]
    except ValueError as exc:
        return _cert(
            "stabilizer_codespace",
            "REJECTED",
            "code_distance",
            None,
            tol,
            {"reason": "invalid_pauli_string", "error": str(exc)},
        )

    n_qubits = parsed_stabs[0][0]
    if any(p[0] != n_qubits for p in itertools.chain(parsed_stabs, parsed_lx, parsed_lz)):
        return _cert(
            "stabilizer_codespace",
            "REJECTED",
            "code_distance",
            None,
            tol,
            {"reason": "inconsistent_pauli_length"},
        )
    if len(parsed_lx) != len(parsed_lz):
        return _cert(
            "stabilizer_codespace",
            "REJECTED",
            "code_distance",
            None,
            tol,
            {"reason": "logical_x_z_count_mismatch", "n_lx": len(parsed_lx), "n_lz": len(parsed_lz)},
        )

    stab_rows = [(x, z, ph) for _, x, z, ph in parsed_stabs]
    lx_rows = [(x, z, ph) for _, x, z, ph in parsed_lx]
    lz_rows = [(x, z, ph) for _, x, z, ph in parsed_lz]
    k_logical = len(lx_rows)

    # 1. Pairwise stabilizer commutation
    for i in range(len(stab_rows)):
        for j in range(i + 1, len(stab_rows)):
            if not _symplectic_commutes(stab_rows[i][0], stab_rows[i][1], stab_rows[j][0], stab_rows[j][1]):
                return _cert(
                    "stabilizer_codespace",
                    "REJECTED",
                    "code_distance",
                    0.0,
                    tol,
                    {"reason": "non_commuting_stabilizers", "pair": [i, j]},
                )

    # 2. Independence / rank == n - k and -I not in S
    rank, has_minus_id, basis_rows = _stabilizer_gaussian_elimination(n_qubits, stab_rows)
    if has_minus_id:
        return _cert(
            "stabilizer_codespace",
            "REJECTED",
            "code_distance",
            0.0,
            tol,
            {"reason": "minus_identity_in_stabilizer_group"},
        )
    if rank != len(stab_rows) or rank != n_qubits - k_logical:
        return _cert(
            "stabilizer_codespace",
            "REJECTED",
            "code_distance",
            0.0,
            tol,
            {
                "reason": "invalid_stabilizer_rank",
                "rank": rank,
                "num_generators": len(stab_rows),
                "expected_rank": n_qubits - k_logical,
            },
        )

    # 3. Logical operators commute with stabilizers and are outside S
    for label, l_rows in (("logical_x", lx_rows), ("logical_z", lz_rows)):
        for idx, (lx, lz, _) in enumerate(l_rows):
            for s_idx, (sx, sz, _) in enumerate(stab_rows):
                if not _symplectic_commutes(lx, lz, sx, sz):
                    return _cert(
                        "stabilizer_codespace",
                        "REJECTED",
                        "code_distance",
                        0.0,
                        tol,
                        {"reason": f"{label}_anticommutes_with_stabilizer", "logical_index": idx, "stab_index": s_idx},
                    )
            if _in_gf2_span(n_qubits, basis_rows, lx, lz):
                return _cert(
                    "stabilizer_codespace",
                    "REJECTED",
                    "code_distance",
                    0.0,
                    tol,
                    {"reason": f"{label}_in_stabilizer_group", "logical_index": idx},
                )

    # 4. Canonical logical algebra: [X_i, X_j]=0, [Z_i, Z_j]=0, [X_i, Z_j]=0 (i!=j), {X_i, Z_i}=0
    for i in range(k_logical):
        for j in range(k_logical):
            if not _symplectic_commutes(lx_rows[i][0], lx_rows[i][1], lx_rows[j][0], lx_rows[j][1]):
                return _cert(
                    "stabilizer_codespace",
                    "REJECTED",
                    "code_distance",
                    0.0,
                    tol,
                    {"reason": "logical_x_pair_anticommutes", "pair": [i, j]},
                )
            if not _symplectic_commutes(lz_rows[i][0], lz_rows[i][1], lz_rows[j][0], lz_rows[j][1]):
                return _cert(
                    "stabilizer_codespace",
                    "REJECTED",
                    "code_distance",
                    0.0,
                    tol,
                    {"reason": "logical_z_pair_anticommutes", "pair": [i, j]},
                )
            comm_xz = _symplectic_commutes(lx_rows[i][0], lx_rows[i][1], lz_rows[j][0], lz_rows[j][1])
            if i == j and comm_xz:
                return _cert(
                    "stabilizer_codespace",
                    "REJECTED",
                    "code_distance",
                    0.0,
                    tol,
                    {"reason": "logical_xz_fail_to_anticommute", "logical_index": i},
                )
            if i != j and not comm_xz:
                return _cert(
                    "stabilizer_codespace",
                    "REJECTED",
                    "code_distance",
                    0.0,
                    tol,
                    {"reason": "distinct_logical_xz_anticommute", "pair": [i, j]},
                )

    # 5. Exact single-Pauli & low-weight fault distance analysis
    distance = _compute_code_distance(n_qubits, stab_rows, basis_rows, k_logical)
    proj_expectation: Optional[float] = None

    # 6. Optional encoder circuit codespace projector verification <psi_0 | P_C | psi_0> == 1
    if encoder is not None:
        encoder.validate()
        if encoder.n_qubits > max_encoder_qubits:
            return _cert(
                "stabilizer_codespace",
                "UNKNOWN",
                "projector_expectation",
                None,
                tol,
                {
                    "reason": "encoder_exceeds_max_qubits",
                    "encoder_qubits": encoder.n_qubits,
                    "max_encoder_qubits": max_encoder_qubits,
                    "code_distance": distance,
                },
            )
        if encoder.n_qubits != n_qubits:
            return _cert(
                "stabilizer_codespace",
                "REJECTED",
                "projector_expectation",
                0.0,
                tol,
                {"reason": "encoder_qubit_mismatch", "encoder_qubits": encoder.n_qubits, "code_qubits": n_qubits},
            )
        st, psi0, err = simulate_statevector(encoder, max_qubits=max_encoder_qubits)
        if st != "OK" or psi0 is None:
            return _cert(
                "stabilizer_codespace",
                "UNKNOWN",
                "projector_expectation",
                None,
                tol,
                {"reason": err or "encoder_simulation_unavailable"},
            )
        projected = list(psi0)
        for sx, sz, sph in stab_rows:
            g_psi = _apply_signed_pauli_to_state(projected, n_qubits, sx, sz, sph)
            projected = [0.5 * (a + b) for a, b in zip(projected, g_psi)]
        proj_expectation = sum(a.real * a.real + a.imag * a.imag for a in projected)
        if abs(proj_expectation - 1.0) > tol:
            return _cert(
                "stabilizer_codespace",
                "REJECTED",
                "projector_expectation",
                proj_expectation,
                tol,
                {
                    "reason": "encoder_outside_codespace",
                    "n_qubits": n_qubits,
                    "k_logical": k_logical,
                    "code_distance": distance,
                },
            )

    metric_name = "projector_expectation" if proj_expectation is not None else "code_distance"
    metric_val = proj_expectation if proj_expectation is not None else float(distance)
    return _cert(
        "stabilizer_codespace",
        "VERIFIED",
        metric_name,
        metric_val,
        tol,
        {
            "n_qubits": n_qubits,
            "k_logical": k_logical,
            "stabilizer_rank": rank,
            "code_distance": distance,
            "detects_single_pauli": distance >= 2,
            "corrects_single_pauli": distance >= 3,
            "projector_expectation": proj_expectation,
        },
    )


def _clifford_quarter_turns(theta: float, tol: float = 1e-8) -> Optional[int]:
    """If `theta` is an integer multiple of pi/2 within `tol`, return `k mod 4`, else None."""
    ratio = theta / (math.pi / 2.0)
    nearest = round(ratio)
    if abs(ratio - nearest) > tol:
        not_clifford: Optional[int] = None
        return not_clifford
    return int(nearest) & 3


def _propagate_pauli_frame_step(
    op: Op,
    x_vec: List[int],
    z_vec: List[int],
) -> Tuple[bool, Optional[str]]:
    """Propagate Pauli frame `(x_vec, z_vec)` across one Clifford `op` in-place."""
    ok_none: Optional[str] = None
    if op.name in ("barrier", "delay", "x", "y", "z"):
        return True, ok_none
    if op.name == "measure":
        q = op.qubits[0]
        x_vec[q] = 0
        z_vec[q] = 0
        return True, ok_none
    if op.name == "h":
        q = op.qubits[0]
        x_vec[q], z_vec[q] = z_vec[q], x_vec[q]
        return True, ok_none
    if op.name == "s":
        q = op.qubits[0]
        z_vec[q] ^= x_vec[q]
        return True, ok_none
    if op.name == "sx":
        q = op.qubits[0]
        x_vec[q] ^= z_vec[q]
        return True, ok_none
    if op.name == "cx":
        c, t = op.qubits
        x_vec[t] ^= x_vec[c]
        z_vec[c] ^= z_vec[t]
        return True, ok_none
    if op.name == "cz":
        a, b = op.qubits
        z_vec[b] ^= x_vec[a]
        z_vec[a] ^= x_vec[b]
        return True, ok_none
    if op.name == "swap":
        a, b = op.qubits
        x_vec[a], x_vec[b] = x_vec[b], x_vec[a]
        z_vec[a], z_vec[b] = z_vec[b], z_vec[a]
        return True, ok_none
    if op.name in ("rx", "ry", "rz"):
        q = op.qubits[0]
        k = _clifford_quarter_turns(float(op.params[0]))
        if k is None:
            return False, f"non_clifford_angle:{op.name}({op.params[0]})"
        if k in (1, 3):
            if op.name == "rz":
                z_vec[q] ^= x_vec[q]
            elif op.name == "rx":
                x_vec[q] ^= z_vec[q]
            else:
                x_vec[q], z_vec[q] = z_vec[q], x_vec[q]
        return True, ok_none
    if op.name == "rzz":
        a, b = op.qubits
        k = _clifford_quarter_turns(float(op.params[0]))
        if k is None:
            return False, f"non_clifford_angle:rzz({op.params[0]})"
        if k in (1, 3):
            xa, xb = x_vec[a], x_vec[b]
            z_vec[a] ^= xa ^ xb
            z_vec[b] ^= xa ^ xb
        return True, ok_none
    return False, f"non_clifford_gate:{op.name}"


def _enumerate_stabilizer_group_masks(
    basis_rows: Sequence[Tuple[int, int, int]],
) -> List[Tuple[int, int]]:
    """Enumerate `(x_mask, z_mask)` for all elements in the stabilizer group (exact for rank <= 12)."""
    group: List[Tuple[int, int]] = [(0, 0)]
    for bx, bz, _ in basis_rows[:12]:
        group.extend([(gx ^ bx, gz ^ bz) for gx, gz in list(group)])
    return group


def _format_pauli_mask(n_qubits: int, x_mask: int, z_mask: int) -> str:
    chars: List[str] = []
    for q in range(n_qubits):
        sh = n_qubits - 1 - q
        xb = (x_mask >> sh) & 1
        zb = (z_mask >> sh) & 1
        if xb and zb:
            chars.append("Y")
        elif xb:
            chars.append("X")
        elif zb:
            chars.append("Z")
        else:
            chars.append("I")
    return "".join(chars)


def verify_fault_propagation(
    circ: Circuit,
    stabilizers: Sequence[str],
    max_weight_in: int = 1,
) -> VerificationCertificate:
    """Track Clifford Pauli-frame propagation of weight <= `max_weight_in` faults to detect hook errors."""
    circ.validate()
    if not stabilizers:
        return _cert(
            "fault_propagation",
            "REJECTED",
            "max_propagated_data_weight",
            None,
            0.0,
            {"reason": "empty_stabilizers"},
        )
    if isinstance(max_weight_in, bool) or not isinstance(max_weight_in, int) or max_weight_in < 1:
        return _cert(
            "fault_propagation",
            "REJECTED",
            "max_propagated_data_weight",
            None,
            0.0,
            {"reason": "invalid_max_weight_in", "max_weight_in": max_weight_in},
        )

    try:
        parsed_stabs = [_parse_signed_pauli(s) for s in stabilizers]
    except ValueError as exc:
        return _cert(
            "fault_propagation",
            "REJECTED",
            "max_propagated_data_weight",
            None,
            0.0,
            {"reason": "invalid_pauli_string", "error": str(exc)},
        )

    n_stab = parsed_stabs[0][0]
    if any(p[0] != n_stab for p in parsed_stabs) or n_stab > circ.n_qubits:
        return _cert(
            "fault_propagation",
            "REJECTED",
            "max_propagated_data_weight",
            None,
            0.0,
            {"reason": "stabilizer_qubit_mismatch", "n_stab": n_stab, "circuit_qubits": circ.n_qubits},
        )

    # Identify data qubits vs ancilla qubits
    if n_stab < circ.n_qubits:
        data_qubits = list(range(n_stab))
        stab_rows = [(x, z, ph) for _, x, z, ph in parsed_stabs]
    else:
        measured_qs = {op.qubits[0] for op in circ.ops if op.name == "measure"}
        active_stab_qs = [
            q for q in range(n_stab)
            if any(((x | z) >> (n_stab - 1 - q)) & 1 for _, x, z, _ in parsed_stabs)
        ]
        if active_stab_qs and len(active_stab_qs) < n_stab and (set(range(n_stab)) - set(active_stab_qs)) <= measured_qs:
            data_qubits = active_stab_qs
            n_data = len(data_qubits)
            stab_rows = []
            for _, x_full, z_full, ph in parsed_stabs:
                xm = 0
                zm = 0
                for idx_d, dq in enumerate(data_qubits):
                    sh_full = n_stab - 1 - dq
                    sh_d = n_data - 1 - idx_d
                    if (x_full >> sh_full) & 1:
                        xm |= 1 << sh_d
                    if (z_full >> sh_full) & 1:
                        zm |= 1 << sh_d
                stab_rows.append((xm, zm, ph))
        else:
            data_qubits = list(range(n_stab))
            stab_rows = [(x, z, ph) for _, x, z, ph in parsed_stabs]

    n_data = len(data_qubits)
    rank, has_minus_id, basis_rows = _stabilizer_gaussian_elimination(n_data, stab_rows)
    if has_minus_id:
        return _cert(
            "fault_propagation",
            "REJECTED",
            "max_propagated_data_weight",
            None,
            0.0,
            {"reason": "minus_identity_in_stabilizers"},
        )
    k_logical = n_data - rank
    distance = _compute_code_distance(n_data, stab_rows, basis_rows, k_logical)
    correctable_budget = max(0, (distance - 1) // 2)

    # Verify all circuit ops are Clifford before fault enumeration
    probe_x = [0] * circ.n_qubits
    probe_z = [0] * circ.n_qubits
    for idx_op, op in enumerate(circ.ops):
        ok, err = _propagate_pauli_frame_step(op, probe_x, probe_z)
        if not ok:
            return _cert(
                "fault_propagation",
                "UNKNOWN",
                "max_propagated_data_weight",
                None,
                float(correctable_budget),
                {"reason": err or "non_clifford_circuit", "op_index": idx_op, "op": op.name},
            )

    stab_group_masks = _enumerate_stabilizer_group_masks(basis_rows)

    # Build elementary single-wire fault injection points: `(start_op_index, qubit, px, pz, label)`
    # start_op_index is the first op AFTER the fault occurs (0 = input fault before op 0).
    elementary_sites: List[Tuple[int, int]] = [(0, q) for q in range(circ.n_qubits)]
    for idx_op, op in enumerate(circ.ops):
        if op.name not in ("barrier", "measure"):
            for q in op.qubits:
                elementary_sites.append((idx_op + 1, q))

    single_paulis = (("X", 1, 0), ("Y", 1, 1), ("Z", 0, 1))
    max_reduced_weight = 0
    hook_witness: Optional[Dict[str, Any]] = None
    scenarios_checked = 0

    for w_in in range(1, max_weight_in + 1):
        for site_combo in itertools.combinations(range(len(elementary_sites)), w_in):
            coords = [elementary_sites[i] for i in site_combo]
            # Distinct fault locations
            for pauli_combo in itertools.product(single_paulis, repeat=w_in):
                scenarios_checked += 1
                inject_at: Dict[int, List[Tuple[int, int, int]]] = {}
                for (start_idx, q), (_, px, pz) in zip(coords, pauli_combo):
                    inject_at.setdefault(start_idx, []).append((q, px, pz))

                x_vec = [0] * circ.n_qubits
                z_vec = [0] * circ.n_qubits
                for q, px, pz in inject_at.get(0, ()):
                    x_vec[q] ^= px
                    z_vec[q] ^= pz

                for idx_op, op in enumerate(circ.ops):
                    _propagate_pauli_frame_step(op, x_vec, z_vec)
                    for q, px, pz in inject_at.get(idx_op + 1, ()):
                        x_vec[q] ^= px
                        z_vec[q] ^= pz

                # Project onto data qubits and compute stabilizer-coset minimum weight
                dx_mask = 0
                dz_mask = 0
                for idx_d, dq in enumerate(data_qubits):
                    sh = n_data - 1 - idx_d
                    if x_vec[dq]:
                        dx_mask |= 1 << sh
                    if z_vec[dq]:
                        dz_mask |= 1 << sh

                reduced_w = min(
                    ((dx_mask ^ gx) | (dz_mask ^ gz)).bit_count()
                    for gx, gz in stab_group_masks
                )
                if reduced_w > max_reduced_weight:
                    max_reduced_weight = reduced_w
                    if reduced_w > correctable_budget and hook_witness is None:
                        hook_witness = {
                            "faults": [
                                {"after_op": st_i - 1, "qubit": fq, "pauli": pname}
                                for (st_i, fq), (pname, _, _) in zip(coords, pauli_combo)
                            ],
                            "propagated_data_pauli": _format_pauli_mask(n_data, dx_mask, dz_mask),
                            "stabilizer_reduced_weight": reduced_w,
                            "correctable_budget": correctable_budget,
                        }

    verdict: Verdict = "VERIFIED" if max_reduced_weight <= correctable_budget else "REJECTED"
    return _cert(
        "fault_propagation",
        verdict,
        "max_propagated_data_weight",
        float(max_reduced_weight),
        float(correctable_budget),
        {
            "data_qubits": data_qubits,
            "code_distance": distance,
            "correctable_weight_budget": correctable_budget,
            "max_weight_in": max_weight_in,
            "scenarios_checked": scenarios_checked,
            "hook_error_witness": hook_witness,
        },
    )


# ---------------------------------------------------------------------------
# Mode (g): Local Rewrite Certificate Replay & RFC 8785 Merkle Tree
# ---------------------------------------------------------------------------

def _coerce_op(item: Any) -> Op:
    if isinstance(item, Op):
        return Op(
            name=item.name,
            qubits=tuple(item.qubits),
            params=tuple(item.params),
            duration_s=item.duration_s,
            cbit=item.cbit,
            duration_exact_s=item.duration_exact_s,
        )
    if isinstance(item, Mapping):
        dur_exact = (
            Fraction(str(item["duration_exact_s"]))
            if item.get("duration_exact_s") is not None
            else None
        )
        return Op(
            name=str(item["name"]),
            qubits=tuple(int(q) for q in item["qubits"]),
            params=tuple(float(p) for p in item.get("params", ())),
            duration_s=float(item["duration_s"]) if item.get("duration_s") is not None else None,
            cbit=int(item["cbit"]) if item.get("cbit") is not None else None,
            duration_exact_s=dur_exact,
        )
    raise ValueError(f"Unsupported replacement op representation {item!r}")


def _jcs_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Compute deterministic binary Merkle root over RFC 8785 domain-separated nodes."""
    if not leaf_hashes:
        return hashlib.sha256(rfc8785.dumps({"merkle_empty": True})).hexdigest()
    layer = list(leaf_hashes)
    while len(layer) > 1:
        nxt: List[str] = []
        idx = 0
        while idx < len(layer):
            left = layer[idx]
            right = layer[idx + 1] if (idx + 1) < len(layer) else left
            node_bytes = rfc8785.dumps({"left": left, "right": right})
            nxt.append(hashlib.sha256(node_bytes).hexdigest())
            idx += 2
        layer = nxt
    return layer[0]


def replay_local_rewrite_certificates(
    initial_circ: Circuit,
    rewrites: Sequence[Dict[str, Any]],
    final_circ: Circuit,
    *,
    max_window_qubits: int = 5,
    tol: float = 1e-9,
) -> VerificationCertificate:
    """Replay bounded-support local circuit rewrites, verify each window, and compute JCS Merkle root."""
    initial_circ.validate()
    final_circ.validate()

    if initial_circ.n_qubits != final_circ.n_qubits or initial_circ.n_cbits != final_circ.n_cbits:
        return _cert(
            "local_rewrite_replay",
            "REJECTED",
            "min_window_overlap",
            0.0,
            tol,
            {"reason": "register_signature_mismatch"},
        )

    current_ops: List[Op] = [_coerce_op(o) for o in initial_circ.ops]
    leaf_hashes: List[str] = []
    step_summaries: List[Dict[str, Any]] = []
    min_overlap = 1.0

    for step_idx, rw in enumerate(rewrites):
        if "start_idx" not in rw or "end_idx" not in rw or "replacement_ops" not in rw:
            return _cert(
                "local_rewrite_replay",
                "REJECTED",
                "min_window_overlap",
                0.0,
                tol,
                {"reason": "malformed_rewrite_step", "step": step_idx},
            )
        start_idx = int(rw["start_idx"])
        end_idx = int(rw["end_idx"])
        if not (0 <= start_idx <= end_idx <= len(current_ops)):
            return _cert(
                "local_rewrite_replay",
                "REJECTED",
                "min_window_overlap",
                0.0,
                tol,
                {
                    "reason": "slice_bounds_out_of_range",
                    "step": step_idx,
                    "start_idx": start_idx,
                    "end_idx": end_idx,
                    "op_count": len(current_ops),
                },
            )

        try:
            repl_ops = [_coerce_op(o) for o in rw["replacement_ops"]]
        except (ValueError, KeyError, TypeError) as exc:
            return _cert(
                "local_rewrite_replay",
                "REJECTED",
                "min_window_overlap",
                0.0,
                tol,
                {"reason": "invalid_replacement_op", "step": step_idx, "error": str(exc)},
            )

        orig_slice = current_ops[start_idx:end_idx]
        active_set: Set[int] = set()
        for o in itertools.chain(orig_slice, repl_ops):
            for q in o.qubits:
                if q < 0 or q >= initial_circ.n_qubits:
                    return _cert(
                        "local_rewrite_replay",
                        "REJECTED",
                        "min_window_overlap",
                        0.0,
                        tol,
                        {"reason": "qubit_out_of_range_in_window", "step": step_idx, "qubit": q},
                    )
                active_set.add(q)

        active_qubits = sorted(active_set)
        if len(active_qubits) > max_window_qubits:
            return _cert(
                "local_rewrite_replay",
                "UNKNOWN",
                "min_window_overlap",
                None,
                tol,
                {
                    "reason": "window_exceeds_max_qubits",
                    "step": step_idx,
                    "active_qubits": active_qubits,
                    "max_window_qubits": max_window_qubits,
                },
            )

        if active_qubits:
            q_map = {phys_q: local_i for local_i, phys_q in enumerate(active_qubits)}
            local_n = len(active_qubits)
            local_before = Circuit(
                n_qubits=local_n,
                n_cbits=initial_circ.n_cbits,
                ops=[
                    Op(
                        name=o.name,
                        qubits=tuple(q_map[q] for q in o.qubits),
                        params=o.params,
                        duration_s=o.duration_s,
                        cbit=o.cbit,
                        duration_exact_s=o.duration_exact_s,
                    )
                    for o in orig_slice
                ],
                name=f"step_{step_idx}_before",
            )
            local_after = Circuit(
                n_qubits=local_n,
                n_cbits=initial_circ.n_cbits,
                ops=[
                    Op(
                        name=o.name,
                        qubits=tuple(q_map[q] for q in o.qubits),
                        params=o.params,
                        duration_s=o.duration_s,
                        cbit=o.cbit,
                        duration_exact_s=o.duration_exact_s,
                    )
                    for o in repl_ops
                ],
                name=f"step_{step_idx}_after",
            )
            step_cert = verify_unitary_equivalence(
                local_before,
                local_after,
                max_qubits=max_window_qubits,
                tol=tol,
            )
            if step_cert.verdict != "VERIFIED":
                return _cert(
                    "local_rewrite_replay",
                    step_cert.verdict,
                    "min_window_overlap",
                    step_cert.metric_value,
                    tol,
                    {
                        "reason": "window_equivalence_failed",
                        "failed_step": step_idx,
                        "active_qubits": active_qubits,
                        "step_certificate": step_cert.to_dict(),
                    },
                )
            step_overlap = float(step_cert.metric_value or 1.0)
            before_sha = local_before.sha256()
            after_sha = local_after.sha256()
            step_cert_sha = step_cert.sha256()
        else:
            step_overlap = 1.0
            before_sha = hashlib.sha256(b"[]").hexdigest()
            after_sha = before_sha
            step_cert_sha = before_sha

        min_overlap = min(min_overlap, step_overlap)
        leaf_payload = {
            "step_index": step_idx,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "active_qubits": active_qubits,
            "before_slice_sha256": before_sha,
            "after_slice_sha256": after_sha,
            "step_cert_sha256": step_cert_sha,
            "overlap": step_overlap,
        }
        leaf_sha = hashlib.sha256(rfc8785.dumps(leaf_payload)).hexdigest()
        leaf_hashes.append(leaf_sha)
        step_summaries.append({**leaf_payload, "leaf_sha256": leaf_sha})

        current_ops = current_ops[:start_idx] + repl_ops + current_ops[end_idx:]

    replayed_circ = Circuit(
        n_qubits=initial_circ.n_qubits,
        n_cbits=initial_circ.n_cbits,
        ops=current_ops,
        name=final_circ.name,
    ).validate()

    if replayed_circ.canonical() != final_circ.canonical():
        return _cert(
            "local_rewrite_replay",
            "REJECTED",
            "min_window_overlap",
            min_overlap,
            tol,
            {
                "reason": "final_circuit_mismatch",
                "replayed_sha256": replayed_circ.sha256(),
                "expected_final_sha256": final_circ.sha256(),
                "steps_replayed": len(rewrites),
            },
        )

    merkle_root = _jcs_merkle_root(leaf_hashes)
    return _cert(
        "local_rewrite_replay",
        "VERIFIED",
        "min_window_overlap",
        min_overlap,
        tol,
        {
            "steps_verified": len(rewrites),
            "merkle_root": merkle_root,
            "leaf_hashes": leaf_hashes,
            "steps": step_summaries,
            "initial_circuit_sha256": initial_circ.sha256(),
            "final_circuit_sha256": final_circ.sha256(),
        },
    )
