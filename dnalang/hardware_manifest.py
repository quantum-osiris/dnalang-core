"""Versioned Hardware Environment Manifest, Calibrated Placement, and Conditional Idle-Window DD (F03).

Provides deterministic, RFC 8785 JCS-canonicalized hardware calibration manifests grounded in
superconducting tunable-coupler Heron r2 device physics, connected calibrated subgraph selection,
rooted minimum-error spanning-tree synthesis, and cost-benefit-gated XY4 dynamical decoupling over
exact rational `Fraction` schedules.

All modeling is classical (`execution_class="CLASSICAL_SIMULATOR"`, `hardware=False`,
`authority_granted=False`) and uses only Python stdlib + `rfc8785` at module import time.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import rfc8785

from .qc_ir import ONE_Q, TWO_Q, Circuit, Op
from .timing import CompilerContractError, canonical_duration_str, coerce_exact_seconds

SCHEMA = "osiris.dnalang.hardware_env.v1"
_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
_EDGE_KEY_RE = re.compile(r"^(\d+)_(\d+)$")
_NS_TO_S = Fraction(1, 1_000_000_000)


class HardwareManifestError(CompilerContractError):
    """Raised when a HardwareEnvironmentManifest or placement request violates physical invariants."""


def edge_key(u: int, v: int) -> str:
    """Canonical undirected edge key 'u_v' with u < v."""
    a, b = (int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))
    if a == b:
        raise HardwareManifestError(f"Self-loop edge ({a}, {b}) is not permitted")
    return f"{a}_{b}"


def parse_edge_key(key: str) -> Tuple[int, int]:
    """Parse canonical 'u_v' edge key and enforce u < v."""
    m = _EDGE_KEY_RE.match(str(key))
    if m is None:
        raise HardwareManifestError(f"Invalid edge key {key!r}; expected 'u_v' with non-negative integers")
    u, v = int(m.group(1)), int(m.group(2))
    if u >= v:
        raise HardwareManifestError(f"Edge key {key!r} must satisfy u < v")
    return u, v


def _clean_float(val: Any, label: str, *, low: float = 0.0, high: Optional[float] = None,
                 strict_low: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise HardwareManifestError(f"{label} must be numeric, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise HardwareManifestError(f"{label} must be finite, got {val!r}")
    if (f <= low if strict_low else f < low):
        cmp_op = ">" if strict_low else ">="
        raise HardwareManifestError(f"{label} must be {cmp_op} {low}, got {f!r}")
    if high is not None and f > high:
        raise HardwareManifestError(f"{label} must be <= {high}, got {f!r}")
    return 0.0 if f == 0.0 else f


@dataclass(frozen=True)
class HardwareEnvironmentManifest:
    """Immutable, JCS-canonicalizable physical hardware calibration and capability manifest."""

    backend_name: str
    manifest_version: str
    calibration_timestamp: str
    n_qubits: int
    coupling_edges: Tuple[Tuple[int, int], ...]
    native_gates: Tuple[str, ...]
    qubit_1q_errors: Dict[int, float]
    entangling_gate_errors: Dict[str, float]
    t1_us: Dict[int, float]
    t2_us: Dict[int, float]
    measurement_errors: Dict[int, float]
    reset_errors: Dict[int, float]
    operation_durations_ns: Dict[str, float]
    dt_ns: float
    dynamic_capabilities: Dict[str, Any]
    residual_zz_hz: Dict[str, float]

    def validate(self) -> "HardwareEnvironmentManifest":
        """Validate physical, structural, and JCS-finiteness invariants."""
        if not isinstance(self.backend_name, str) or not self.backend_name.strip():
            raise HardwareManifestError("backend_name must be a non-empty string")
        if not isinstance(self.manifest_version, str) or not self.manifest_version.strip():
            raise HardwareManifestError("manifest_version must be a non-empty string")
        if not isinstance(self.calibration_timestamp, str) or not _UTC_ISO_RE.match(self.calibration_timestamp):
            raise HardwareManifestError(
                f"calibration_timestamp must be ISO-8601 UTC ending in 'Z', got {self.calibration_timestamp!r}"
            )
        if isinstance(self.n_qubits, bool) or not isinstance(self.n_qubits, int) or self.n_qubits < 1:
            raise HardwareManifestError(f"n_qubits must be an integer >= 1, got {self.n_qubits!r}")

        _clean_float(self.dt_ns, "dt_ns", low=0.0, strict_low=True)

        if not self.native_gates:
            raise HardwareManifestError("native_gates must be non-empty")
        for g in self.native_gates:
            if not isinstance(g, str) or not g.strip():
                raise HardwareManifestError(f"Invalid gate name {g!r} in native_gates")

        seen_edges: Set[Tuple[int, int]] = set()
        for pair in self.coupling_edges:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise HardwareManifestError(f"Coupling edge {pair!r} must be a 2-tuple (u, v)")
            u, v = pair
            if (
                isinstance(u, bool) or isinstance(v, bool)
                or not isinstance(u, int) or not isinstance(v, int)
                or not (0 <= u < v < self.n_qubits)
            ):
                raise HardwareManifestError(
                    f"Coupling edge {pair!r} must satisfy 0 <= u < v < {self.n_qubits}"
                )
            if (u, v) in seen_edges:
                raise HardwareManifestError(f"Duplicate coupling edge {(u, v)!r}")
            seen_edges.add((u, v))

        expected_qubits = set(range(self.n_qubits))
        for field_name, table, hi, strict_lo in (
            ("qubit_1q_errors", self.qubit_1q_errors, 1.0, False),
            ("measurement_errors", self.measurement_errors, 1.0, False),
            ("reset_errors", self.reset_errors, 1.0, False),
            ("t1_us", self.t1_us, None, True),
            ("t2_us", self.t2_us, None, True),
        ):
            if set(table.keys()) != expected_qubits:
                raise HardwareManifestError(
                    f"{field_name} must cover all qubits 0..{self.n_qubits - 1}"
                )
            for q, val in table.items():
                if isinstance(q, bool) or not isinstance(q, int):
                    raise HardwareManifestError(f"{field_name} key {q!r} must be int")
                _clean_float(val, f"{field_name}[{q}]", low=0.0, high=hi, strict_low=strict_lo)

        for q in range(self.n_qubits):
            if self.t2_us[q] > 2.0 * self.t1_us[q] + 1e-9:
                raise HardwareManifestError(
                    f"Physical violation on qubit {q}: T2 ({self.t2_us[q]} us) > 2*T1 ({2.0 * self.t1_us[q]} us)"
                )

        for k, err in self.entangling_gate_errors.items():
            u, v = parse_edge_key(k)
            if (u, v) not in seen_edges:
                raise HardwareManifestError(f"entangling_gate_errors key {k!r} is not in coupling_edges")
            _clean_float(err, f"entangling_gate_errors[{k}]", low=0.0, high=1.0)
        for u, v in seen_edges:
            ek = edge_key(u, v)
            if ek not in self.entangling_gate_errors:
                raise HardwareManifestError(f"Missing entangling_gate_errors entry for coupled edge {ek!r}")

        for k, zz in self.residual_zz_hz.items():
            u, v = parse_edge_key(k)
            if not (0 <= u < v < self.n_qubits):
                raise HardwareManifestError(f"residual_zz_hz key {k!r} out of qubit range")
            _clean_float(zz, f"residual_zz_hz[{k}]", low=0.0)

        if not self.operation_durations_ns:
            raise HardwareManifestError("operation_durations_ns must be non-empty")
        for op_name, dur in self.operation_durations_ns.items():
            if not isinstance(op_name, str) or not op_name:
                raise HardwareManifestError(f"Invalid op name {op_name!r} in operation_durations_ns")
            _clean_float(dur, f"operation_durations_ns[{op_name}]", low=0.0)

        for req_bool in ("mid_circuit_measure", "reset"):
            if not isinstance(self.dynamic_capabilities.get(req_bool), bool):
                raise HardwareManifestError(f"dynamic_capabilities[{req_bool!r}] must be a bool")
        _clean_float(
            self.dynamic_capabilities.get("feed_forward_latency_ns"),
            "dynamic_capabilities['feed_forward_latency_ns']",
            low=0.0,
        )
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to an RFC 8785 JCS-compatible dictionary with string object keys."""
        self.validate()
        return {
            "schema": SCHEMA,
            "execution_class": "CLASSICAL_SIMULATOR",
            "hardware": False,
            "authority_granted": False,
            "backend_name": self.backend_name,
            "manifest_version": self.manifest_version,
            "calibration_timestamp": self.calibration_timestamp,
            "n_qubits": self.n_qubits,
            "coupling_edges": [[u, v] for u, v in sorted(self.coupling_edges)],
            "native_gates": list(self.native_gates),
            "qubit_1q_errors": {str(q): float(self.qubit_1q_errors[q]) for q in range(self.n_qubits)},
            "entangling_gate_errors": {
                k: float(self.entangling_gate_errors[k]) for k in sorted(self.entangling_gate_errors)
            },
            "t1_us": {str(q): float(self.t1_us[q]) for q in range(self.n_qubits)},
            "t2_us": {str(q): float(self.t2_us[q]) for q in range(self.n_qubits)},
            "measurement_errors": {str(q): float(self.measurement_errors[q]) for q in range(self.n_qubits)},
            "reset_errors": {str(q): float(self.reset_errors[q]) for q in range(self.n_qubits)},
            "operation_durations_ns": {
                k: float(self.operation_durations_ns[k]) for k in sorted(self.operation_durations_ns)
            },
            "dt_ns": float(self.dt_ns),
            "dynamic_capabilities": {
                "mid_circuit_measure": bool(self.dynamic_capabilities["mid_circuit_measure"]),
                "reset": bool(self.dynamic_capabilities["reset"]),
                "feed_forward_latency_ns": float(self.dynamic_capabilities["feed_forward_latency_ns"]),
            },
            "residual_zz_hz": {k: float(self.residual_zz_hz[k]) for k in sorted(self.residual_zz_hz)},
        }

    def jcs_bytes(self) -> bytes:
        """Canonical RFC 8785 JCS byte representation."""
        return rfc8785.dumps(self.to_dict())

    def sha256(self) -> str:
        """SHA-256 hex digest of RFC 8785 canonical bytes."""
        return hashlib.sha256(self.jcs_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "HardwareEnvironmentManifest":
        """Reconstruct and validate a HardwareEnvironmentManifest from `.to_dict()` output."""
        if doc.get("schema") not in (None, SCHEMA):
            raise HardwareManifestError(f"Expected schema {SCHEMA!r}, got {doc.get('schema')!r}")
        edges = tuple(
            sorted((min(int(a), int(b)), max(int(a), int(b))) for a, b in doc["coupling_edges"])
        )
        inst = cls(
            backend_name=str(doc["backend_name"]),
            manifest_version=str(doc["manifest_version"]),
            calibration_timestamp=str(doc["calibration_timestamp"]),
            n_qubits=int(doc["n_qubits"]),
            coupling_edges=edges,
            native_gates=tuple(str(g) for g in doc["native_gates"]),
            qubit_1q_errors={int(k): float(v) for k, v in doc["qubit_1q_errors"].items()},
            entangling_gate_errors={str(k): float(v) for k, v in doc["entangling_gate_errors"].items()},
            t1_us={int(k): float(v) for k, v in doc["t1_us"].items()},
            t2_us={int(k): float(v) for k, v in doc["t2_us"].items()},
            measurement_errors={int(k): float(v) for k, v in doc["measurement_errors"].items()},
            reset_errors={int(k): float(v) for k, v in doc["reset_errors"].items()},
            operation_durations_ns={str(k): float(v) for k, v in doc["operation_durations_ns"].items()},
            dt_ns=float(doc["dt_ns"]),
            dynamic_capabilities=dict(doc["dynamic_capabilities"]),
            residual_zz_hz={str(k): float(v) for k, v in doc["residual_zz_hz"].items()},
        )
        return inst.validate()


# ---------------------------------------------------------------------------
# Heavy-hex topology & Heron r2 calibrated environment presets
# ---------------------------------------------------------------------------

def _heavy_hex_ribbon_edges(n_qubits: int) -> Tuple[Tuple[int, int], ...]:
    """Deterministic heavy-hex-style low-degree (max degree <= 3) lattice on `n_qubits`."""
    if n_qubits < 2:
        return ()
    edges: Set[Tuple[int, int]] = set()
    if n_qubits < 8:
        for i in range(n_qubits - 1):
            edges.add((i, i + 1))
        return tuple(sorted(edges))

    row_len = n_qubits // 2
    # Upper rail 0 .. row_len-1 and lower rail row_len .. 2*row_len-1
    for i in range(row_len - 1):
        edges.add((i, i + 1))
        edges.add((row_len + i, row_len + i + 1))
    # Heavy-hex bridge rungs every 3 sites (max degree <= 3 everywhere)
    for i in range(0, row_len, 3):
        edges.add((i, row_len + i))
    # Attach odd trailing qubit if n_qubits is odd
    if 2 * row_len < n_qubits:
        last = n_qubits - 1
        edges.add((2 * row_len - 1, last))
    return tuple(sorted(edges))


def _heron_durations_ns() -> Dict[str, float]:
    return {
        "rz": 0.0,
        "sx": 32.0,
        "x": 32.0,
        "y": 32.0,
        "h": 32.0,
        "s": 32.0,
        "t": 32.0,
        "rx": 32.0,
        "ry": 32.0,
        "cz": 68.0,
        "cx": 132.0,
        "rzz": 136.0,
        "swap": 204.0,
        "measure": 1200.0,
        "reset": 1520.0,
    }


def heron_kingston_env(n_qubits: int = 24) -> HardwareEnvironmentManifest:
    """Calibrated Heron r2 preset modeled after `ibm_kingston` (low ZZ, high coherence)."""
    edges = _heavy_hex_ribbon_edges(n_qubits)
    q1_err: Dict[int, float] = {}
    t1: Dict[int, float] = {}
    t2: Dict[int, float] = {}
    meas: Dict[int, float] = {}
    rst: Dict[int, float] = {}
    for q in range(n_qubits):
        mod = ((q * 7 + 3) % 11) / 10.0  # deterministic spatial variation in [0, 1]
        q1_err[q] = round(1.5e-4 + 0.7e-4 * mod, 7)
        t1_val = round(265.0 + 75.0 * (1.0 - 0.5 * mod), 2)
        t2_val = round(min(2.0 * t1_val - 5.0, 195.0 + 65.0 * (1.0 - 0.6 * mod)), 2)
        t1[q] = t1_val
        t2[q] = t2_val
        meas[q] = round(6.2e-3 + 3.4e-3 * mod, 6)
        rst[q] = round(1.0e-2 + 4.0e-3 * mod, 6)

    e2_err: Dict[str, float] = {}
    zz_map: Dict[str, float] = {}
    for idx, (u, v) in enumerate(edges):
        ek = edge_key(u, v)
        emod = ((idx * 5 + u + v) % 9) / 8.0
        e2_err[ek] = round(1.55e-3 + 0.85e-3 * emod, 6)
        zz_map[ek] = round(1400.0 + 2600.0 * emod, 2)

    return HardwareEnvironmentManifest(
        backend_name="ibm_kingston_sim_cal",
        manifest_version="heron_r2.kingston.2026.1",
        calibration_timestamp="2026-12-01T06:00:00Z",
        n_qubits=n_qubits,
        coupling_edges=edges,
        native_gates=("cz", "sx", "x", "rz"),
        qubit_1q_errors=q1_err,
        entangling_gate_errors=e2_err,
        t1_us=t1,
        t2_us=t2,
        measurement_errors=meas,
        reset_errors=rst,
        operation_durations_ns=_heron_durations_ns(),
        dt_ns=4.0,
        dynamic_capabilities={
            "mid_circuit_measure": True,
            "reset": True,
            "feed_forward_latency_ns": 600.0,
        },
        residual_zz_hz=zz_map,
    ).validate()


def heron_fez_env(n_qubits: int = 24) -> HardwareEnvironmentManifest:
    """Calibrated Heron r2 preset modeled after `ibm_fez` (moderate static ZZ crosstalk)."""
    edges = _heavy_hex_ribbon_edges(n_qubits)
    q1_err: Dict[int, float] = {}
    t1: Dict[int, float] = {}
    t2: Dict[int, float] = {}
    meas: Dict[int, float] = {}
    rst: Dict[int, float] = {}
    for q in range(n_qubits):
        mod = ((q * 5 + 2) % 13) / 12.0
        q1_err[q] = round(2.0e-4 + 1.1e-4 * mod, 7)
        t1_val = round(195.0 + 70.0 * (1.0 - 0.55 * mod), 2)
        t2_val = round(min(2.0 * t1_val - 5.0, 115.0 + 68.0 * (1.0 - 0.65 * mod)), 2)
        t1[q] = t1_val
        t2[q] = t2_val
        meas[q] = round(8.8e-3 + 5.5e-3 * mod, 6)
        rst[q] = round(1.3e-2 + 6.0e-3 * mod, 6)

    e2_err: Dict[str, float] = {}
    zz_map: Dict[str, float] = {}
    for idx, (u, v) in enumerate(edges):
        ek = edge_key(u, v)
        emod = ((idx * 7 + 3 * u + v) % 11) / 10.0
        e2_err[ek] = round(2.1e-3 + 1.3e-3 * emod, 6)
        zz_map[ek] = round(9500.0 + 18500.0 * emod, 2)

    return HardwareEnvironmentManifest(
        backend_name="ibm_fez_sim_cal",
        manifest_version="heron_r2.fez.2026.1",
        calibration_timestamp="2026-12-01T08:00:00Z",
        n_qubits=n_qubits,
        coupling_edges=edges,
        native_gates=("cz", "sx", "x", "rz"),
        qubit_1q_errors=q1_err,
        entangling_gate_errors=e2_err,
        t1_us=t1,
        t2_us=t2,
        measurement_errors=meas,
        reset_errors=rst,
        operation_durations_ns=_heron_durations_ns(),
        dt_ns=4.0,
        dynamic_capabilities={
            "mid_circuit_measure": True,
            "reset": True,
            "feed_forward_latency_ns": 640.0,
        },
        residual_zz_hz=zz_map,
    ).validate()


def heron_marrakesh_hotspot_env(n_qubits: int = 24) -> HardwareEnvironmentManifest:
    """Calibrated Heron r2 preset modeling a localized TLS/coupler & readout hotspot on qubits {1, 2, 3}."""
    base = heron_fez_env(n_qubits=n_qubits)
    q1_err = dict(base.qubit_1q_errors)
    t1 = dict(base.t1_us)
    t2 = dict(base.t2_us)
    meas = dict(base.measurement_errors)
    rst = dict(base.reset_errors)
    e2_err = dict(base.entangling_gate_errors)
    zz_map = dict(base.residual_zz_hz)

    hotspot_qubits = [q for q in (1, 2, 3) if q < n_qubits]
    for q in hotspot_qubits:
        q1_err[q] = 3.8e-3
        t1[q] = 42.0
        t2[q] = 16.5
        meas[q] = 0.185
        rst[q] = 0.095

    for u, v in base.coupling_edges:
        ek = edge_key(u, v)
        if u in hotspot_qubits or v in hotspot_qubits:
            e2_err[ek] = 0.092 if (u in hotspot_qubits and v in hotspot_qubits) else 0.064
            zz_map[ek] = 92000.0

    return HardwareEnvironmentManifest(
        backend_name="ibm_marrakesh_hotspot_sim_cal",
        manifest_version="heron_r2.marrakesh.hotspot.2026.1",
        calibration_timestamp="2026-12-01T10:00:00Z",
        n_qubits=n_qubits,
        coupling_edges=base.coupling_edges,
        native_gates=base.native_gates,
        qubit_1q_errors=q1_err,
        entangling_gate_errors=e2_err,
        t1_us=t1,
        t2_us=t2,
        measurement_errors=meas,
        reset_errors=rst,
        operation_durations_ns=dict(base.operation_durations_ns),
        dt_ns=base.dt_ns,
        dynamic_capabilities=dict(base.dynamic_capabilities),
        residual_zz_hz=zz_map,
    ).validate()


def drifted_calibration_env(
    base_env: HardwareEnvironmentManifest,
    seed: int,
    drift_scale: float = 0.25,
) -> HardwareEnvironmentManifest:
    """Synthesize a deterministic held-out drifted calibration snapshot from `base_env`."""
    base_env.validate()
    scale = _clean_float(drift_scale, "drift_scale", low=0.0, high=2.0)
    rng = random.Random(int(seed))

    def _drift(val: float, *, lo: float, hi: float) -> float:
        factor = math.exp(rng.gauss(0.0, scale))
        return round(min(hi, max(lo, val * factor)), 8)

    q1_err = {q: _drift(v, lo=1e-6, hi=0.25) for q, v in base_env.qubit_1q_errors.items()}
    t1 = {q: round(_drift(v, lo=5.0, hi=1000.0), 3) for q, v in base_env.t1_us.items()}
    t2: Dict[int, float] = {}
    for q, v in base_env.t2_us.items():
        raw_t2 = _drift(v, lo=2.5, hi=2.0 * t1[q] - 0.1)
        t2[q] = round(min(2.0 * t1[q] - 0.05, raw_t2), 3)

    meas = {q: _drift(v, lo=1e-5, hi=0.45) for q, v in base_env.measurement_errors.items()}
    rst = {q: _drift(v, lo=1e-5, hi=0.45) for q, v in base_env.reset_errors.items()}
    e2_err = {k: _drift(v, lo=1e-5, hi=0.35) for k, v in base_env.entangling_gate_errors.items()}
    zz_map = {k: round(_drift(max(v, 10.0), lo=0.0, hi=250000.0), 3) for k, v in base_env.residual_zz_hz.items()}

    # Inject a realistic localized TLS drift spike when drift_scale >= 0.15
    if scale >= 0.15 and base_env.n_qubits >= 4:
        tls_q = rng.randrange(base_env.n_qubits)
        meas[tls_q] = round(min(0.35, meas[tls_q] * (1.0 + 3.5 * scale) + 0.04 * scale), 6)
        t2[tls_q] = round(max(4.0, min(t2[tls_q] * 0.45, 2.0 * t1[tls_q] - 0.05)), 3)
        for u, v in base_env.coupling_edges:
            if u == tls_q or v == tls_q:
                ek = edge_key(u, v)
                e2_err[ek] = round(min(0.25, e2_err[ek] * (1.0 + 6.0 * scale) + 0.025 * scale), 6)

    return HardwareEnvironmentManifest(
        backend_name=base_env.backend_name,
        manifest_version=f"{base_env.manifest_version}+drift.s{int(seed)}",
        calibration_timestamp=base_env.calibration_timestamp,
        n_qubits=base_env.n_qubits,
        coupling_edges=base_env.coupling_edges,
        native_gates=base_env.native_gates,
        qubit_1q_errors=q1_err,
        entangling_gate_errors=e2_err,
        t1_us=t1,
        t2_us=t2,
        measurement_errors=meas,
        reset_errors=rst,
        operation_durations_ns=dict(base_env.operation_durations_ns),
        dt_ns=base_env.dt_ns,
        dynamic_capabilities=dict(base_env.dynamic_capabilities),
        residual_zz_hz=zz_map,
    ).validate()


# ---------------------------------------------------------------------------
# Calibrated Subgraph Placement & Minimum-Error Spanning Tree Synthesis
# ---------------------------------------------------------------------------

FAULTED_2Q_THRESHOLD = 0.045
FAULTED_READOUT_THRESHOLD = 0.10
FAULTED_T2_THRESHOLD_US = 30.0


def _build_adjacency(env: HardwareEnvironmentManifest) -> Dict[int, List[int]]:
    adj: Dict[int, List[int]] = {q: [] for q in range(env.n_qubits)}
    for u, v in env.coupling_edges:
        adj[u].append(v)
        adj[v].append(u)
    for q in adj:
        adj[q].sort()
    return adj


def _qubit_penalty(env: HardwareEnvironmentManifest, q: int) -> float:
    e1 = env.qubit_1q_errors[q]
    ro = env.measurement_errors[q]
    coh = (1.0 / env.t1_us[q]) + (1.5 / env.t2_us[q])
    outlier = 0.0
    if ro >= FAULTED_READOUT_THRESHOLD:
        outlier += 10.0 + 25.0 * ro
    if env.t2_us[q] < FAULTED_T2_THRESHOLD_US:
        outlier += 5.0 + (FAULTED_T2_THRESHOLD_US - env.t2_us[q]) * 0.2
    return 20.0 * e1 + 5.0 * ro + 1.2 * coh + outlier


def _edge_penalty(env: HardwareEnvironmentManifest, u: int, v: int) -> float:
    ek = edge_key(u, v)
    e2 = env.entangling_gate_errors[ek]
    zz = env.residual_zz_hz.get(ek, 0.0)
    outlier = 25.0 + 100.0 * e2 if e2 >= FAULTED_2Q_THRESHOLD else 0.0
    return 18.0 * e2 + 0.02 * (zz / 10000.0) + outlier


def _subgraph_composite_penalty(env: HardwareEnvironmentManifest, nodes: Tuple[int, ...]) -> float:
    node_set = set(nodes)
    node_cost = sum(_qubit_penalty(env, q) for q in nodes)
    if len(nodes) <= 1:
        return node_cost

    # Kruskal MST over induced edges of `nodes`
    induced_edges: List[Tuple[float, int, int]] = []
    for u, v in env.coupling_edges:
        if u in node_set and v in node_set:
            induced_edges.append((_edge_penalty(env, u, v), u, v))
    induced_edges.sort()

    parent = {q: q for q in nodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mst_cost = 0.0
    mst_edges = 0
    for w, u, v in induced_edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            mst_cost += w
            mst_edges += 1
            if mst_edges == len(nodes) - 1:
                break
    if mst_edges != len(nodes) - 1:
        return float("inf")
    return node_cost + mst_cost


def select_calibrated_subgraph(env: HardwareEnvironmentManifest, k_qubits: int) -> List[int]:
    """Deterministically select a connected `k_qubits` physical placement minimizing calibrated error."""
    env.validate()
    if isinstance(k_qubits, bool) or not isinstance(k_qubits, int) or not (1 <= k_qubits <= env.n_qubits):
        raise HardwareManifestError(f"k_qubits must be an int in [1, {env.n_qubits}], got {k_qubits!r}")

    if k_qubits == 1:
        best_q = min(range(env.n_qubits), key=lambda q: (_qubit_penalty(env, q), q))
        return [best_q]

    adj = _build_adjacency(env)
    min_node_pen = min(_qubit_penalty(env, q) for q in range(env.n_qubits))
    min_edge_pen = (
        min(_edge_penalty(env, u, v) for u, v in env.coupling_edges)
        if env.coupling_edges
        else float("inf")
    )
    if not math.isfinite(min_edge_pen):
        raise HardwareManifestError(f"Backend {env.backend_name!r} has no coupling edges for k={k_qubits}")

    best_score = float("inf")
    best_tuple: Optional[Tuple[int, ...]] = None
    evaluated_count = 0
    max_exact_evals = 25000

    # Seed best_score greedily from every starting node first for tight branch-and-bound pruning
    for start in range(env.n_qubits):
        chosen = [start]
        chosen_set = {start}
        while len(chosen) < k_qubits:
            frontier: List[Tuple[float, int]] = []
            for u in chosen:
                for v in adj[u]:
                    if v not in chosen_set:
                        frontier.append((_qubit_penalty(env, v) + _edge_penalty(env, u, v), v))
            if not frontier:
                break
            frontier.sort()
            nxt = frontier[0][1]
            chosen.append(nxt)
            chosen_set.add(nxt)
        if len(chosen) == k_qubits:
            cand = tuple(sorted(chosen))
            sc = _subgraph_composite_penalty(env, cand)
            if (sc, cand) < (best_score, best_tuple or cand):
                best_score = sc
                best_tuple = cand

    if best_tuple is None:
        raise HardwareManifestError(
            f"No connected {k_qubits}-qubit subgraph exists on {env.backend_name!r}"
        )

    # Exact Redelmeier canonical connected-subgraph search with branch-and-bound
    def _expand(sub: Set[int], ext: List[int], min_root: int, partial_node_cost: float) -> int:
        nonlocal best_score, best_tuple, evaluated_count
        if evaluated_count >= max_exact_evals:
            return evaluated_count
        rem = k_qubits - len(sub)
        if rem == 0:
            evaluated_count += 1
            cand = tuple(sorted(sub))
            sc = _subgraph_composite_penalty(env, cand)
            if (sc, cand) < (best_score, best_tuple):  # type: ignore[operator]
                best_score = sc
                best_tuple = cand
            return evaluated_count

        # Admissible lower bound: remaining nodes + minimum (k-1) tree edges
        lb = partial_node_cost + rem * min_node_pen + (k_qubits - 1) * min_edge_pen * 0.5
        if lb > best_score + 1e-12:
            return evaluated_count

        ext_ordered = sorted(ext, key=lambda q: (_qubit_penalty(env, q), q))
        for idx, v in enumerate(ext_ordered):
            new_sub = set(sub)
            new_sub.add(v)
            forbidden = set(ext_ordered[: idx + 1]) | sub
            new_ext = [x for x in ext_ordered[idx + 1 :]]
            for nb in adj[v]:
                if nb > min_root and nb not in forbidden and nb not in new_ext:
                    new_ext.append(nb)
            _expand(new_sub, new_ext, min_root, partial_node_cost + _qubit_penalty(env, v))
        return evaluated_count

    roots_by_quality = sorted(range(env.n_qubits), key=lambda q: (_qubit_penalty(env, q), q))
    for r in roots_by_quality:
        initial_ext = [nb for nb in adj[r] if nb > r]
        _expand({r}, initial_ext, r, _qubit_penalty(env, r))

    return list(best_tuple)


def _schedule_rooted_tree(
    env: HardwareEnvironmentManifest,
    root: int,
    undirected_tree_edges: Sequence[Tuple[int, int]],
    nodes: Sequence[int],
) -> Dict[str, Any]:
    """Orient `undirected_tree_edges` away from `root` and schedule parallel 2Q broadcast layers."""
    tree_adj: Dict[int, List[int]] = {q: [] for q in nodes}
    for u, v in undirected_tree_edges:
        tree_adj[u].append(v)
        tree_adj[v].append(u)

    children: Dict[int, List[int]] = {q: [] for q in nodes}
    parent_of: Dict[int, Optional[int]] = {root: None}
    order = [root]
    idx = 0
    while idx < len(order):
        curr = order[idx]
        idx += 1
        for nb in sorted(tree_adj[curr]):
            if nb not in parent_of:
                parent_of[nb] = curr
                children[curr].append(nb)
                order.append(nb)

    subtree_height: Dict[int, int] = {}
    for q in reversed(order):
        subtree_height[q] = 0 if not children[q] else 1 + max(subtree_height[c] for c in children[q])

    # Sort each node's children heaviest-subtree-first (optimal broadcast tree makespan ordering)
    for q in nodes:
        children[q].sort(key=lambda c: (-subtree_height[c], _edge_penalty(env, q, c), c))

    prep_ns = float(env.operation_durations_ns.get("h", env.operation_durations_ns.get("sx", 32.0)))
    two_q_gate = "cz" if "cz" in env.native_gates else "cx"
    two_q_ns = float(env.operation_durations_ns.get(two_q_gate, 68.0))

    ready_layer: Dict[int, int] = {root: 0}
    ready_ns: Dict[int, float] = {root: prep_ns}
    scheduled_edges: List[Tuple[int, float, int, int]] = []

    for u in order:
        cur_layer = ready_layer[u]
        cur_t = ready_ns[u]
        for v in children[u]:
            start_layer = cur_layer + 1
            start_t = cur_t
            end_t = start_t + two_q_ns
            cur_layer = start_layer
            cur_t = end_t
            ready_layer[u] = cur_layer
            ready_ns[u] = cur_t
            ready_layer[v] = start_layer
            ready_ns[v] = end_t
            scheduled_edges.append((start_layer, start_t, u, v))

    scheduled_edges.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    directed_edges = [(u, v) for _, _, u, v in scheduled_edges]
    critical_depth = max((item[0] for item in scheduled_edges), default=0)
    total_duration_ns = max(ready_ns.values()) if ready_ns else 0.0

    # Expected state-prep / tree-entanglement fidelity combining 1Q prep, 2Q gates, and T1/T2 decay
    fid = 1.0 - env.qubit_1q_errors[root]
    for u, v in directed_edges:
        fid *= 1.0 - env.entangling_gate_errors[edge_key(u, v)]
    dur_us = total_duration_ns * 1e-3
    for q in nodes:
        decay = math.exp(-0.5 * dur_us / env.t1_us[q] - 0.5 * dur_us / env.t2_us[q])
        fid *= decay
    fid = min(1.0, max(0.0, fid))

    return {
        "root": root,
        "edges": directed_edges,
        "expected_fidelity": round(fid, 10),
        "critical_depth": critical_depth,
        "scheduled_duration_ns": round(total_duration_ns, 6),
    }


def synthesize_calibrated_spanning_tree(
    env: HardwareEnvironmentManifest,
    physical_qubits: Sequence[int],
) -> Dict[str, Any]:
    """Synthesize a deterministic minimum-error rooted spanning tree over `physical_qubits`."""
    env.validate()
    nodes = [int(q) for q in physical_qubits]
    if not nodes:
        raise HardwareManifestError("physical_qubits must be non-empty")
    if len(set(nodes)) != len(nodes):
        raise HardwareManifestError(f"Duplicate physical qubits in {nodes!r}")
    for q in nodes:
        if not (0 <= q < env.n_qubits):
            raise HardwareManifestError(f"Physical qubit {q} out of range [0, {env.n_qubits})")

    if len(nodes) == 1:
        q0 = nodes[0]
        prep_ns = float(env.operation_durations_ns.get("h", env.operation_durations_ns.get("sx", 32.0)))
        fid = max(0.0, min(1.0, 1.0 - env.qubit_1q_errors[q0]))
        return {
            "root": q0,
            "edges": [],
            "expected_fidelity": round(fid, 10),
            "critical_depth": 0,
            "scheduled_duration_ns": round(prep_ns, 6),
        }

    node_set = set(nodes)
    induced_edges: List[Tuple[int, int, float]] = []
    adj: Dict[int, List[int]] = {q: [] for q in nodes}
    for u, v in env.coupling_edges:
        if u in node_set and v in node_set:
            ek = edge_key(u, v)
            err = min(0.999999, max(0.0, env.entangling_gate_errors[ek]))
            weight = -math.log(1.0 - err) + 1e-6 * (env.residual_zz_hz.get(ek, 0.0) / 10000.0)
            induced_edges.append((u, v, weight))
            adj[u].append(v)
            adj[v].append(u)

    # Candidate spanning trees:
    # 1. Global minimum-error spanning tree (Kruskal on -log(1 - e_2q))
    # 2. Per-root shortest-path / BFS-weighted shallow trees (trading slight 2Q difference for lower depth)
    candidate_trees: List[Tuple[Tuple[int, int], ...]] = []

    kruskal_sorted = sorted(induced_edges, key=lambda item: (item[2], item[0], item[1]))
    parent = {q: q for q in nodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mst: List[Tuple[int, int]] = []
    for u, v, _ in kruskal_sorted:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            mst.append((u, v))
    if len(mst) != len(nodes) - 1:
        raise HardwareManifestError(
            f"Induced subgraph on physical_qubits={nodes!r} is disconnected on {env.backend_name!r}"
        )
    candidate_trees.append(tuple(sorted(mst)))

    edge_weight_lookup = {(u, v): w for u, v, w in induced_edges}
    edge_weight_lookup.update({(v, u): w for u, v, w in induced_edges})
    for r in sorted(nodes):
        dist: Dict[int, Tuple[int, float]] = {r: (0, 0.0)}
        pred: Dict[int, int] = {}
        unvisited = set(nodes)
        while unvisited:
            reachable = [q for q in unvisited if q in dist]
            if not reachable:
                break
            u = min(reachable, key=lambda q: (dist[q][0], dist[q][1], q))
            unvisited.remove(u)
            d_hops, d_w = dist[u]
            for nb in sorted(adj[u]):
                if nb in unvisited:
                    cand_cost = (d_hops + 1, d_w + edge_weight_lookup[(u, nb)])
                    if nb not in dist or cand_cost < dist[nb]:
                        dist[nb] = cand_cost
                        pred[nb] = u
        if len(pred) == len(nodes) - 1:
            bfs_tree = tuple(sorted((min(q, p), max(q, p)) for q, p in pred.items()))
            if bfs_tree not in candidate_trees:
                candidate_trees.append(bfs_tree)

    best_plan: Optional[Dict[str, Any]] = None
    best_key: Optional[Tuple[float, int, float, int]] = None
    for tree_edges in candidate_trees:
        for r in sorted(nodes):
            plan = _schedule_rooted_tree(env, r, tree_edges, sorted(nodes))
            key = (
                -plan["expected_fidelity"],
                plan["critical_depth"],
                plan["scheduled_duration_ns"],
                plan["root"],
            )
            if best_key is None or key < best_key:
                best_key = key
                best_plan = plan

    assert best_plan is not None
    return best_plan


# ---------------------------------------------------------------------------
# Conditional Idle-Window XY4 Dynamical Decoupling Pass
# ---------------------------------------------------------------------------

def _op_duration_exact_s(op: Op, env: HardwareEnvironmentManifest) -> Fraction:
    if op.name == "delay":
        assert op.duration_exact_s is not None
        return op.duration_exact_s
    if op.name == "barrier":
        return Fraction(0, 1)
    if op.name in env.operation_durations_ns:
        dur_ns = env.operation_durations_ns[op.name]
    elif op.name == "rz":
        dur_ns = 0.0
    elif op.name in ONE_Q:
        dur_ns = env.operation_durations_ns.get("sx", 32.0)
    elif op.name in TWO_Q:
        dur_ns = env.operation_durations_ns.get("cz", 68.0)
    elif op.name == "measure":
        dur_ns = env.operation_durations_ns.get("measure", 1200.0)
    else:
        dur_ns = 32.0
    return coerce_exact_seconds(dur_ns) * _NS_TO_S


def model_idle_window_dd_tradeoff(
    env: HardwareEnvironmentManifest,
    qubit: int,
    duration_s: Fraction,
) -> Dict[str, Any]:
    """Evaluate T2 + ZZ dephasing savings vs 4-pulse 1Q gate error cost for one idle window."""
    t_s = float(duration_s)
    t_us = t_s * 1e6
    pulse_ns = env.operation_durations_ns.get("x", env.operation_durations_ns.get("sx", 32.0))
    pulse_s = coerce_exact_seconds(pulse_ns) * _NS_TO_S
    four_pulses_s = 4 * pulse_s

    t1 = env.t1_us[qubit]
    t2 = env.t2_us[qubit]
    t2_dd = min(2.0 * t1, 3.0 * t2)

    # Low-frequency / Ramsey T2 dephasing vs echo-extended T2_dd residual decoherence
    free_t2_err = 0.5 * (1.0 - math.exp(-t_us / t2))
    dd_t2_err = 0.5 * (1.0 - math.exp(-t_us / t2_dd))
    t2_saved = max(0.0, free_t2_err - dd_t2_err)

    # Coherent static ZZ phase accumulation from coupled neighbors
    zz_free_err = 0.0
    for u, v in env.coupling_edges:
        if u == qubit or v == qubit:
            zz_hz = env.residual_zz_hz.get(edge_key(u, v), 0.0)
            zz_free_err += math.sin(math.pi * zz_hz * t_s) ** 2
    zz_saved = 0.85 * min(1.0, zz_free_err)

    dephasing_saved = t2_saved + zz_saved
    one_q_err = env.qubit_1q_errors[qubit]
    if "x" not in env.native_gates and "sx" in env.native_gates:
        one_q_err = 2.0 * one_q_err
    pulse_cost = 4.0 * one_q_err
    net_reduction = dephasing_saved - pulse_cost

    fits_pulses = duration_s > four_pulses_s
    should_insert = bool(fits_pulses and net_reduction > 0.0)
    if not fits_pulses:
        reason = "WINDOW_TOO_SHORT_FOR_4_PULSES"
    elif should_insert:
        reason = "DEPHASING_SAVINGS_EXCEED_PULSE_COST"
    else:
        reason = "PULSE_ERROR_EXCEEDS_DEPHASING_SAVINGS"

    return {
        "qubit": qubit,
        "duration_s": canonical_duration_str(duration_s),
        "duration_ns": round(float(duration_s * 1_000_000_000), 6),
        "dephasing_error_saved": round(dephasing_saved, 9),
        "pulse_error_cost": round(pulse_cost, 9),
        "net_error_reduction": round(net_reduction, 9),
        "inserted_dd": should_insert,
        "reason": reason,
        "pulse_duration_s": pulse_s,
    }


def _xy4_delay_slots_exact(rem_s: Fraction, dt_s: Fraction) -> Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]:
    """Split `rem_s` into 5 symmetric XY4 delay slots (tau/2, tau, tau, tau, tau/2) summing to `rem_s`.

    When `rem_s` is an exact integer number of `dt_s` ticks (>= 8 ticks), snap the 5 slots to
    symmetric integer multiples of `dt_s` summing identically to `rem_s` so hardware `dt` resolution
    passes under `policy="exact"`. Otherwise use exact rationals `(rem_s/8, rem_s/4, ...)`.
    """
    tick_ratio = rem_s / dt_s
    if tick_ratio.denominator == 1 and tick_ratio.numerator >= 8:
        total_ticks = int(tick_ratio.numerator)
        q8, rem8 = divmod(total_ticks, 8)
        # Base symmetric distribution: (q8, 2*q8, 2*q8, 2*q8, q8) sums to 8*q8.
        # Distribute rem8 in {0..7} symmetrically while keeping every slot > 0.
        t1 = q8 + (1 if rem8 >= 6 else 0)
        t5 = q8 + (1 if rem8 >= 7 else 0)
        leftover = total_ticks - (t1 + t5)
        b3, r3 = divmod(leftover, 3)
        t2 = b3 + (1 if r3 >= 2 else 0)
        t3 = b3 + (1 if r3 >= 1 else 0)
        t4 = leftover - (t2 + t3)
        return (t1 * dt_s, t2 * dt_s, t3 * dt_s, t4 * dt_s, t5 * dt_s)
    return (
        rem_s * Fraction(1, 8),
        rem_s * Fraction(1, 4),
        rem_s * Fraction(1, 4),
        rem_s * Fraction(1, 4),
        rem_s * Fraction(1, 8),
    )


def _emit_xy4_ops(
    qubit: int,
    window_s: Fraction,
    pulse_s: Fraction,
    dt_s: Fraction,
    *,
    direct_y: bool,
) -> List[Op]:
    """Emit native XY4 sequence whose pulses + exact rational delays sum to `window_s`."""
    rem_s = window_s - 4 * pulse_s
    d1, d2, d3, d4, d5 = _xy4_delay_slots_exact(rem_s, dt_s)

    def _y_ops() -> List[Op]:
        if direct_y:
            return [Op("y", (qubit,))]
        # R_z(+pi/2) * X * R_z(-pi/2) == Y identically (left-to-right op application)
        return [
            Op("rz", (qubit,), (-math.pi / 2.0,)),
            Op("x", (qubit,)),
            Op("rz", (qubit,), (math.pi / 2.0,)),
        ]

    seq: List[Op] = []
    if d1 > 0:
        seq.append(Op("delay", (qubit,), duration_exact_s=d1))
    seq.append(Op("x", (qubit,)))
    if d2 > 0:
        seq.append(Op("delay", (qubit,), duration_exact_s=d2))
    seq.extend(_y_ops())
    if d3 > 0:
        seq.append(Op("delay", (qubit,), duration_exact_s=d3))
    seq.append(Op("x", (qubit,)))
    if d4 > 0:
        seq.append(Op("delay", (qubit,), duration_exact_s=d4))
    seq.extend(_y_ops())
    if d5 > 0:
        seq.append(Op("delay", (qubit,), duration_exact_s=d5))
    return seq


def optimize_idle_windows_dd(
    circ: Circuit,
    env: HardwareEnvironmentManifest,
) -> Tuple[Circuit, Dict[str, Any]]:
    """Schedule `circ` on `env`, identify per-qubit idle windows, and conditionally insert XY4 DD.

    Inserts native XY4 (`x`, `y` when `y` is native, else virtual-Z conjugated `rz(-pi/2); x; rz(pi/2)`)
    plus exact `Fraction` delays ONLY in windows where modeled `T2 + ZZ` dephasing reduction exceeds
    the 4-pulse single-qubit error cost.
    """
    circ.validate()
    env.validate()
    if circ.n_qubits > env.n_qubits:
        raise HardwareManifestError(
            f"Circuit uses {circ.n_qubits} qubits, exceeding manifest capacity {env.n_qubits}"
        )

    dt_s = coerce_exact_seconds(env.dt_ns) * _NS_TO_S
    direct_y = "y" in env.native_gates
    avail_t: List[Fraction] = [Fraction(0, 1) for _ in range(circ.n_qubits)]
    active_started: List[bool] = [False for _ in range(circ.n_qubits)]
    measured_done: List[bool] = [False for _ in range(circ.n_qubits)]

    new_ops: List[Op] = []
    windows_report: List[Dict[str, Any]] = []
    scheduled_ops: List[Dict[str, Any]] = []

    for idx, op in enumerate(circ.ops):
        op_dur = _op_duration_exact_s(op, env)

        if op.name == "delay":
            q = op.qubits[0]
            start_t = avail_t[q]
            end_t = start_t + op_dur
            tradeoff = model_idle_window_dd_tradeoff(env, q, op_dur)
            pulse_s: Fraction = tradeoff.pop("pulse_duration_s")
            tradeoff["kind"] = "explicit_delay"
            tradeoff["op_index"] = idx
            tradeoff["start_ns"] = round(float(start_t * 1_000_000_000), 6)
            tradeoff["end_ns"] = round(float(end_t * 1_000_000_000), 6)
            windows_report.append(tradeoff)
            if tradeoff["inserted_dd"]:
                new_ops.extend(_emit_xy4_ops(q, op_dur, pulse_s, dt_s, direct_y=direct_y))
            else:
                new_ops.append(Op("delay", (q,), duration_exact_s=op_dur))
            avail_t[q] = end_t
            scheduled_ops.append({
                "op_index": idx,
                "name": op.name,
                "qubits": list(op.qubits),
                "start_ns": tradeoff["start_ns"],
                "end_ns": tradeoff["end_ns"],
            })
            continue

        start_t = max(avail_t[q] for q in op.qubits)
        # Check implicit structural idle gaps on already-initialized qubits participating in multi-qubit sync
        for q in op.qubits:
            gap_s = start_t - avail_t[q]
            if gap_s > 0 and active_started[q] and not measured_done[q]:
                tradeoff = model_idle_window_dd_tradeoff(env, q, gap_s)
                pulse_s = tradeoff.pop("pulse_duration_s")
                tradeoff["kind"] = "structural_slack"
                tradeoff["op_index"] = idx
                tradeoff["start_ns"] = round(float(avail_t[q] * 1_000_000_000), 6)
                tradeoff["end_ns"] = round(float(start_t * 1_000_000_000), 6)
                windows_report.append(tradeoff)
                if tradeoff["inserted_dd"]:
                    new_ops.extend(_emit_xy4_ops(q, gap_s, pulse_s, dt_s, direct_y=direct_y))
            avail_t[q] = start_t

        end_t = start_t + op_dur
        for q in op.qubits:
            avail_t[q] = end_t
            if op.name != "barrier":
                active_started[q] = True
            if op.name == "measure":
                measured_done[q] = True

        new_ops.append(
            Op(
                name=op.name,
                qubits=op.qubits,
                params=op.params,
                duration_s=op.duration_s,
                cbit=op.cbit,
                duration_exact_s=op.duration_exact_s,
            )
        )
        scheduled_ops.append({
            "op_index": idx,
            "name": op.name,
            "qubits": list(op.qubits),
            "start_ns": round(float(start_t * 1_000_000_000), 6),
            "end_ns": round(float(end_t * 1_000_000_000), 6),
        })

    out_circ = Circuit(
        n_qubits=circ.n_qubits,
        n_cbits=circ.n_cbits,
        ops=new_ops,
        name=f"{circ.name}_dd",
    ).validate()

    inserted_count = sum(1 for w in windows_report if w["inserted_dd"])
    skipped_count = len(windows_report) - inserted_count
    total_saved = round(
        sum(w["net_error_reduction"] for w in windows_report if w["inserted_dd"]),
        9,
    )
    makespan_ns = round(float(max(avail_t, default=Fraction(0, 1)) * 1_000_000_000), 6)

    summary: Dict[str, Any] = {
        "schema": "osiris.dnalang.idle_dd_report.v1",
        "backend_name": env.backend_name,
        "manifest_sha256": env.sha256(),
        "native_y_synthesis": "direct_y" if direct_y else "rz_conjugated_x",
        "makespan_ns": makespan_ns,
        "windows_analyzed_count": len(windows_report),
        "inserted_windows_count": inserted_count,
        "skipped_windows_count": skipped_count,
        "total_net_error_reduction": total_saved,
        "windows": windows_report,
        "scheduled_ops": scheduled_ops,
        "execution_class": "CLASSICAL_SIMULATOR",
        "hardware": False,
        "authority_granted": False,
    }
    return out_circ, summary
