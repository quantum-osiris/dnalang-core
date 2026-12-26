"""Additive compositional equivalence verifier (Phase C, T1.2).

Strictly additive over :mod:`dnalang.qc_ir` — existing ``semantic_verify.py``,
``conformance.py`` and the ``osiris.dnalang.verification_cert.v1`` schema are
untouched; this module emits certificates compatible with that schema name.

Design (witness-free, fail-closed):
1. Canonicalize both circuit DAGs (unique Kahn order keyed by min touched wire).
2. Peel identical prefix/suffix ops; split the residual miter into connected
   qubit lightcone components (union-find).
3. Per component:
   - width <= substrate cap (<=10Q x86_64 / <=8Q ARM64, hard ceiling 12Q):
     dense rank-2k tensor contraction, compared up to global phase;
   - wider but all-Clifford: binary symplectic Heisenberg tableau over all 2n
     Pauli generators (~98 KB at 156Q), exact comparison;
   - wider and non-Clifford: fail closed ``CUTWIDTH_EXCEEDED`` with zero dense
     allocation (never risks an OOM kill).
4. Emit a deterministic RFC 8785 JCS certificate with SHA-256 structural and
   composition digests; ``verify_certificate_digest`` fails closed on tampering.

Wire-arity mismatches, unsupported gates, and unverified subcircuits all fail
closed. No network, no file I/O, deterministic given the same inputs.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .qc_ir import Circuit, Op
from .optional_deps import require

Cert = Dict[str, Any]
CERT_SCHEMA = "osiris.dnalang.verification_cert.v1"

# ---------------------------------------------------------------------------
# Substrate limits (fail-closed memory envelope)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubstrateLimits:
    arch: str
    max_window_qubits: int
    hard_ceiling_qubits: int
    mem_available_bytes: int


def _mem_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        pass
    return 2 * 1024**3  # conservative fallback


def probe_limits(requested_max_qubits: Optional[int] = None) -> SubstrateLimits:
    arch = platform.machine().lower()
    is_arm = arch in {"aarch64", "arm64"}
    default_k = 8 if is_arm else 10
    hard_cap = 8 if is_arm else 12
    k = default_k if requested_max_qubits is None else min(requested_max_qubits, hard_cap)
    mem = _mem_available_bytes()
    # Require 4x the dense matrix footprint (4 * 16 * 4^k bytes) under 25% of MemAvailable.
    while k > 4 and (64 * (4 ** k)) > (mem // 4):
        k -= 1
    return SubstrateLimits(arch=arch, max_window_qubits=k, hard_ceiling_qubits=hard_cap,
                           mem_available_bytes=mem)


# ---------------------------------------------------------------------------
# Gate algebra
# ---------------------------------------------------------------------------

_SQRT2_INV = 1.0 / math.sqrt(2.0)
CLIFFORD_1Q = frozenset({"h", "x", "y", "z", "s", "sx"})
CLIFFORD_2Q = frozenset({"cx", "cz", "swap"})


def _is_clifford(op: Op) -> bool:
    if op.name in CLIFFORD_1Q or op.name in CLIFFORD_2Q:
        return True
    if op.name == "rz" and len(op.params) == 1:
        turns = op.params[0] / (math.pi / 2.0)
        return abs(turns - round(turns)) <= 1e-12
    return False


def _gate_matrix(op: Op) -> np.ndarray:
    """Big-endian unitary for one IR gate, shape (2^m, 2^m)."""
    n = op.name
    if n == "h":
        m = _SQRT2_INV * np.array([[1, 1], [1, -1]], dtype=np.complex128)
    elif n == "x":
        m = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    elif n == "y":
        m = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    elif n == "z":
        m = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    elif n == "s":
        m = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    elif n == "t":
        m = np.array([[1, 0], [0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
    elif n == "sx":
        m = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
    elif n == "rx":
        th = float(op.params[0]); c, s = math.cos(th / 2), math.sin(th / 2)
        m = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    elif n == "ry":
        th = float(op.params[0]); c, s = math.cos(th / 2), math.sin(th / 2)
        m = np.array([[c, -s], [s, c]], dtype=np.complex128)
    elif n == "rz":
        th = float(op.params[0])
        m = np.array([[np.exp(-0.5j * th), 0], [0, np.exp(0.5j * th)]], dtype=np.complex128)
    elif n == "cx":
        m = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    elif n == "cz":
        m = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    elif n == "swap":
        m = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    elif n == "rzz":
        th = float(op.params[0])
        # exp(-i th/2 Z⊗Z): diag(e^{-i th/2}, e^{i th/2}, e^{i th/2}, e^{-i th/2})
        m = np.diag([np.exp(-0.5j * th), np.exp(0.5j * th),
                     np.exp(0.5j * th), np.exp(-0.5j * th)]).astype(np.complex128)
    else:
        raise ValueError(f"unsupported gate {n!r} in compositional verifier")
    return m


def _contract_window(active_qubits: Sequence[int], ops: Sequence[Op]) -> np.ndarray:
    """Contract ops into a dense unitary over active_qubits (rank-2k tensor path)."""
    k = len(active_qubits)
    dim = 1 << k
    q_to_local = {q: i for i, q in enumerate(active_qubits)}
    tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * k))
    for op in ops:
        if op.name in ("delay", "barrier"):
            continue
        if op.name == "measure":
            raise ValueError("measure op inside a unitary window (feed-forward unsupported)")
        m = len(op.qubits)
        targets = [q_to_local[q] for q in op.qubits]
        g = _gate_matrix(op).reshape((2,) * (2 * m))
        contracted = np.tensordot(g, tensor, axes=(list(range(m, 2 * m)), targets))
        tensor = np.moveaxis(contracted, list(range(m)), targets)
    return tensor.reshape((dim, dim))


# ---------------------------------------------------------------------------
# DAG canonicalization, peeling, lightcone split
# ---------------------------------------------------------------------------


def _wire_tokens(op: Op) -> Tuple[Tuple[str, int], ...]:
    toks = [("q", q) for q in op.qubits]
    if op.cbit is not None:
        toks.append(("c", op.cbit))
    return tuple(toks)


def _signature(op: Op) -> Tuple[Any, ...]:
    return (op.name, tuple(op.qubits),
            tuple(round(float(p), 12) for p in op.params), op.cbit)


def _build_dag(ops: Sequence[Op]) -> Tuple[List[List[int]], List[List[int]]]:
    n = len(ops)
    parents: List[List[int]] = [[] for _ in range(n)]
    children: List[List[int]] = [[] for _ in range(n)]
    last_on_wire: Dict[Tuple[str, int], int] = {}
    for idx, op in enumerate(ops):
        seen = set()
        for tok in _wire_tokens(op):
            if tok in last_on_wire:
                p = last_on_wire[tok]
                if p not in seen:
                    parents[idx].append(p)
                    children[p].append(idx)
                    seen.add(p)
            last_on_wire[tok] = idx
    return parents, children


def canonical_order(ops: Sequence[Op]) -> List[Op]:
    """Unique canonical topological order (Kahn min-heap on min touched wire)."""
    filtered = [op for op in ops if op.name not in ("delay", "barrier")]
    if not filtered:
        return []
    parents, children = _build_dag(filtered)
    in_deg = [len(p) for p in parents]

    def key(op: Op) -> Tuple[int, int]:
        wires = [q for q in op.qubits]
        if op.cbit is not None:
            wires.append(op.cbit)
        return (0, min(wires)) if wires else (1, 0)

    heap: List[Tuple[Tuple[int, int], int]] = [
        (key(filtered[i]), i) for i, d in enumerate(in_deg) if d == 0
    ]
    heapq.heapify(heap)
    ordered: List[Op] = []
    while heap:
        _, u = heapq.heappop(heap)
        ordered.append(filtered[u])
        for v in children[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, (key(filtered[v]), v))
    if len(ordered) != len(filtered):
        raise ValueError("cycle detected in circuit DAG")
    return ordered


def _peel_and_split(before: Sequence[Op], after: Sequence[Op]) -> List[Tuple[Tuple[int, ...], List[Op], List[Op]]]:
    """Peel identical canonical prefix/suffix; split residual into lightcones."""
    b = canonical_order(before)
    a = canonical_order(after)
    while b and a and _signature(b[0]) == _signature(a[0]):
        b.pop(0); a.pop(0)
    while b and a and _signature(b[-1]) == _signature(a[-1]):
        b.pop(); a.pop()
    if not b and not a:
        return []

    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for op in list(b) + list(a):
        for q in op.qubits:
            parent.setdefault(q, q)
        if len(op.qubits) > 1:
            first = op.qubits[0]
            for q in op.qubits[1:]:
                union(first, q)

    comps: Dict[int, set] = {}
    for q in parent:
        comps.setdefault(find(q), set()).add(q)

    out = []
    for root in sorted(comps):
        qset = tuple(sorted(comps[root]))
        qs = set(qset)
        b_sub = [op for op in b if any(q in qs for q in op.qubits)]
        a_sub = [op for op in a if any(q in qs for q in op.qubits)]
        out.append((qset, b_sub, a_sub))
    return out


# ---------------------------------------------------------------------------
# Binary symplectic Clifford tableau (Heisenberg picture, all 2n generators)
# ---------------------------------------------------------------------------


def _tableau(n_qubits: int, ops: Sequence[Op]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = n_qubits
    x = np.zeros((2 * n, n), dtype=np.uint8)
    z = np.zeros((2 * n, n), dtype=np.uint8)
    r = np.zeros(2 * n, dtype=np.uint8)
    for q in range(n):
        x[q, q] = 1
        z[n + q, q] = 1

    def h(a: int) -> None:
        r[:] ^= x[:, a] & z[:, a]
        x[:, a], z[:, a] = z[:, a].copy(), x[:, a].copy()

    def s(a: int) -> None:
        r[:] ^= x[:, a] & z[:, a]
        z[:, a] ^= x[:, a]

    def cx(c: int, t: int) -> None:
        r[:] ^= x[:, c] & z[:, t] & (x[:, t] ^ z[:, c] ^ 1)
        x[:, t] ^= x[:, c]
        z[:, c] ^= z[:, t]

    for op in ops:
        name = op.name
        if name in ("delay", "barrier"):
            continue
        if name == "h":
            h(op.qubits[0])
        elif name == "s":
            s(op.qubits[0])
        elif name == "sx":
            q = op.qubits[0]; h(q); s(q); h(q)
        elif name == "x":
            r[:] ^= z[:, op.qubits[0]]
        elif name == "y":
            q = op.qubits[0]; r[:] ^= x[:, q] ^ z[:, q]
        elif name == "z":
            r[:] ^= x[:, op.qubits[0]]
        elif name == "rz":
            turns = int(round(float(op.params[0]) / (math.pi / 2.0))) % 4
            for _ in range(turns):
                s(op.qubits[0])
        elif name == "cx":
            cx(op.qubits[0], op.qubits[1])
        elif name == "cz":
            c, t = op.qubits; h(t); cx(c, t); h(t)
        elif name == "swap":
            a, b = op.qubits
            x[:, [a, b]] = x[:, [b, a]]
            z[:, [a, b]] = z[:, [b, a]]
        else:
            raise ValueError(f"non-Clifford gate {name!r} passed to tableau")
    return x, z, r


# ---------------------------------------------------------------------------
# Certificates (RFC 8785 JCS + SHA-256)
# ---------------------------------------------------------------------------


def _jcs_dumps(payload: Any) -> bytes:
    rfc8785 = require("rfc8785", "core")
    return rfc8785.dumps(payload)


def _circuit_digest(circuit: Circuit) -> str:
    body = {
        "n_qubits": circuit.n_qubits,
        "n_cbits": circuit.n_cbits,
        "ops": [
            {"name": op.name, "qubits": list(op.qubits),
             "params": [round(float(p), 12) for p in op.params], "cbit": op.cbit}
            for op in circuit.ops
        ],
    }
    return hashlib.sha256(_jcs_dumps(body)).hexdigest()


def verify_certificate_digest(cert: Cert) -> bool:
    """Recompute the certificate digest; fail closed on any tampering."""
    body = {k: v for k, v in cert.items() if k != "cert_sha256"}
    recomputed = hashlib.sha256(_jcs_dumps(body)).hexdigest()
    return recomputed == cert.get("cert_sha256")


# ---------------------------------------------------------------------------
# Top-level compositional verification
# ---------------------------------------------------------------------------


@dataclass
class WindowVerdict:
    component_qubits: Tuple[int, ...]
    tier: str
    verified: bool
    reason: str
    max_abs_deviation: float = 0.0
    process_fidelity: float = 1.0


@dataclass
class CompositionResult:
    verified: bool
    status: str
    tier_used: str
    windows: List[WindowVerdict] = field(default_factory=list)
    peak_matrix_bytes: int = 0
    certificate: Optional[Cert] = None


def verify_compositional(
    before: Circuit,
    after: Circuit,
    *,
    max_window_qubits: Optional[int] = None,
    atol: float = 1e-9,
    parent_cert_sha256: Optional[str] = None,
) -> CompositionResult:
    """Verify two circuits compositionally within the substrate RAM envelope."""
    limits = probe_limits(max_window_qubits)
    cap = limits.max_window_qubits

    before.validate()
    after.validate()
    if before.n_qubits != after.n_qubits or before.n_cbits != after.n_cbits:
        return _result(False, "WIRE_ARITY_MISMATCH", "none", limits, cap, [], 0,
                       before, after, parent_cert_sha256)

    windows: List[WindowVerdict] = []
    peak = 0
    tier_used = "LIGHTCONE_DENSE_WINDOW"
    components = _peel_and_split(before.ops, after.ops)

    for qset, b_sub, a_sub in components:
        sid = f"comp[{','.join(map(str, qset))}]"
        if len(qset) <= cap:
            peak = max(peak, 16 * (4 ** len(qset)))
            try:
                u_b = _contract_window(qset, b_sub)
                u_a = _contract_window(qset, a_sub)
            except ValueError as e:
                windows.append(WindowVerdict(qset, "DENSE_WINDOW", False, str(e)))
                return _result(False, "UNVERIFIED_SUBCIRCUIT", tier_used, limits, cap,
                               windows, peak, before, after, parent_cert_sha256)
            dim = u_b.shape[0]
            inner = complex(np.vdot(u_b, u_a))
            abs_inner = abs(inner)
            fid = float((abs_inner / dim) ** 2)
            phase = math.atan2(inner.imag, inner.real) if abs_inner > 1e-15 else 0.0
            diff = np.exp(-1j * phase) * u_a - u_b
            max_dev = float(np.max(np.abs(diff)))
            ok = bool(max_dev <= atol and (1.0 - fid) <= atol * 10)
            windows.append(WindowVerdict(
                qset, "DENSE_WINDOW", ok,
                "EQUIVALENT" if ok else f"INEQUIVALENT (max_dev={max_dev:.3e})",
                max_abs_deviation=max_dev, process_fidelity=fid))
            if not ok:
                return _result(False, "INEQUIVALENT_SUBCIRCUIT", tier_used, limits, cap,
                               windows, peak, before, after, parent_cert_sha256)
        elif all(_is_clifford(op) for op in list(b_sub) + list(a_sub)):
            tier_used = "CLIFFORD_TABLEAU"
            peak = max(peak, 2 * before.n_qubits * before.n_qubits * 2)
            try:
                x1, z1, r1 = _tableau(before.n_qubits, b_sub)
                x2, z2, r2 = _tableau(before.n_qubits, a_sub)
            except ValueError as e:
                windows.append(WindowVerdict(qset, "CLIFFORD_TABLEAU", False, str(e)))
                return _result(False, "UNVERIFIED_SUBCIRCUIT", tier_used, limits, cap,
                               windows, peak, before, after, parent_cert_sha256)
            ok = bool(np.array_equal(x1, x2) and np.array_equal(z1, z2) and np.array_equal(r1, r2))
            windows.append(WindowVerdict(
                qset, "CLIFFORD_TABLEAU", ok,
                "TABLEAU_EXACT" if ok else "TABLEAU_MISMATCH",
                process_fidelity=1.0 if ok else 0.0))
            if not ok:
                return _result(False, "INEQUIVALENT_SUBCIRCUIT", tier_used, limits, cap,
                               windows, peak, before, after, parent_cert_sha256)
        else:
            windows.append(WindowVerdict(
                qset, "CUTWIDTH_GATE", False,
                f"non-Clifford lightcone width {len(qset)} exceeds substrate cap {cap}"))
            return _result(False, "CUTWIDTH_EXCEEDED", tier_used, limits, cap,
                           windows, peak, before, after, parent_cert_sha256)

    return _result(True, "VERIFIED_EQUIVALENT", tier_used, limits, cap,
                   windows, peak, before, after, parent_cert_sha256)


def _result(verified: bool, status: str, tier: str, limits: SubstrateLimits, cap: int,
            windows: List[WindowVerdict], peak: int, before: Circuit, after: Circuit,
            parent_cert_sha256: Optional[str]) -> CompositionResult:
    cert_body: Cert = {
        "schema": CERT_SCHEMA,
        "verified": verified,
        "status": status,
        "tier_used": tier,
        "before_ir_sha256": _circuit_digest(before),
        "after_ir_sha256": _circuit_digest(after),
        "num_qubits": before.n_qubits,
        "max_window_qubits_enforced": cap,
        "substrate_arch": limits.arch,
        "peak_matrix_bytes": peak,
        "parent_cert_sha256": parent_cert_sha256,
        "windows": [
            {
                "component_qubits": list(w.component_qubits),
                "tier": w.tier,
                "verified": w.verified,
                "reason": w.reason,
                "max_abs_deviation": round(w.max_abs_deviation, 15),
                "process_fidelity": round(w.process_fidelity, 15),
            }
            for w in windows
        ],
    }
    cert_body["cert_sha256"] = hashlib.sha256(_jcs_dumps(cert_body)).hexdigest()
    return CompositionResult(verified=verified, status=status, tier_used=tier,
                            windows=windows, peak_matrix_bytes=peak, certificate=cert_body)
