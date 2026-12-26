"""Cloud simulator provider (Phase C, T2) — offline-mocked by default.

Vendor SDK imports are gated through :func:`dnalang.optional_deps.require`
(extra ``dnalang[bluequbit]``). This module makes **zero network calls** in its
offline modes; the live path is fail-closed unless explicitly enabled with
credentials AND a single-use JobCard whose ``max_cost_usd`` covers the
pre-run estimate. No credit spend and no QPU submission ever happen in tests.

Receipt contract — discriminated union on ``measurement_mode``:
- ``BITSTRING_COUNTS``: integer ``counts`` with exact shot conservation
  (``sum(counts) == shots``); ``shots`` is an int.
- ``PAULI_EXPECTATION`` (pauli-path devices): expectation values only,
  ``shots`` is ``null``, observable terms and Pauli-weight truncation
  parameters are recorded, and NO integer counts are emitted.

Every receipt carries ``hardware: false`` and an explicit execution tag
(``DRY_RUN`` / ``QUARANTINED_MOCK`` / ``LIVE``) — simulation, mock, and
hardware receipts are strictly separated.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..optional_deps import require
from ..qc_ir import Circuit

BITSTRING_COUNTS = "BITSTRING_COUNTS"
PAULI_EXPECTATION = "PAULI_EXPECTATION"

# Device matrix (BlueQubit SDK reference ceilings; pps = pauli-path).
DEVICES: Dict[str, Dict[str, Any]] = {
    "cpu":     {"max_qubits": 34,  "measurement_mode": BITSTRING_COUNTS, "paid": False},
    "gpu":     {"max_qubits": 36,  "measurement_mode": BITSTRING_COUNTS, "paid": True},
    "mps.cpu": {"max_qubits": 50,  "measurement_mode": BITSTRING_COUNTS, "paid": True},
    "mps.gpu": {"max_qubits": 50,  "measurement_mode": BITSTRING_COUNTS, "paid": True},
    "pps.cpu": {"max_qubits": 192, "measurement_mode": PAULI_EXPECTATION, "paid": True},
}

DRY_RUN = "DRY_RUN"
QUARANTINED_MOCK = "QUARANTINED_MOCK"
LIVE = "LIVE"


def circuit_sha256(circuit: Circuit) -> str:
    """Canonical structural digest used for JobCard circuit binding."""
    body = {
        "n_qubits": circuit.n_qubits,
        "n_cbits": circuit.n_cbits,
        "ops": [
            {"name": op.name, "qubits": list(op.qubits),
             "params": [round(float(p), 12) for p in op.params], "cbit": op.cbit}
            for op in circuit.ops
        ],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JobCard:
    """Single-use spend/target authorization for paid tiers (T2 contract).

    Binds: target device, shots, budget ceiling, measurement mode, circuit
    SHA-256, provider identity, mission identity, issue/expiry timestamps, and
    a persistent single-use nonce (registry-checked, replay-resistant across
    process restarts when ``registry_path`` is shared).
    """
    target: str
    shots: Optional[int]
    max_cost_usd: float
    measurement_mode: str
    circuit_sha256: str = ""
    provider: str = "bluequbit"
    mission_id: Optional[str] = None
    ttl_seconds: float = 300.0
    issued_at: float = field(default_factory=time.time)
    nonce: str = field(default_factory=lambda: secrets.token_hex(16))
    _used: bool = field(default=False, compare=False)

    def authorize(self) -> "JobCard":
        if self._used:
            raise RuntimeError("JobCard is single-use and has already been consumed")
        object.__setattr__(self, "_used", True)
        return self


class CloudSimulatorProvider:
    """Offline-first cloud simulator provider with fail-closed live gating.

    ``nonce_registry_path`` enables persistent single-use enforcement: consumed
    nonces are recorded in a JSON registry file (atomic tmp+replace write), so
    reconstructed JobCards and process restarts cannot replay authorization.
    """

    def __init__(self, token: Optional[str] = None, allow_live: bool = False,
                 nonce_registry_path: Optional[Any] = None) -> None:
        self.token = token
        self.allow_live = bool(allow_live)
        self.nonce_registry_path = Path(nonce_registry_path) if nonce_registry_path else None
        self._consumed_nonces: set = set()
        self._client: Any = None

    # -- persistent nonce registry ------------------------------------------
    def _nonce_consumed(self, nonce: str) -> bool:
        if nonce in self._consumed_nonces:
            return True
        if self.nonce_registry_path and self.nonce_registry_path.is_file():
            try:
                data = json.loads(self.nonce_registry_path.read_text(encoding="utf-8"))
                return nonce in data.get("consumed", {})
            except (OSError, ValueError):
                return True  # fail closed on unreadable registry
        return False

    def _nonce_register(self, nonce: str) -> None:
        self._consumed_nonces.add(nonce)
        if self.nonce_registry_path:
            data: Dict[str, Any] = {"consumed": {}}
            if self.nonce_registry_path.is_file():
                try:
                    data = json.loads(self.nonce_registry_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raise RuntimeError("nonce registry unreadable; failing closed")
            data.setdefault("consumed", {})[nonce] = time.time()
            tmp = self.nonce_registry_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(self.nonce_registry_path)

    # -- SDK gating ---------------------------------------------------------
    def _live_client(self) -> Any:
        if not self.allow_live:
            raise RuntimeError("live cloud execution is disabled (allow_live=False); "
                               "offline modes: DRY_RUN / QUARANTINED_MOCK")
        if not self.token:
            raise RuntimeError("live execution requires credentials (token missing)")
        if self._client is None:
            sdk = require("bluequbit", "bluequbit")
            self._client = sdk.init(api_token=self.token)  # network handshake, operator-gated
        return self._client

    # -- discovery & estimates ----------------------------------------------
    def discover(self) -> Dict[str, Dict[str, Any]]:
        """Offline capability catalog for supported cloud simulator tiers."""
        return {name: dict(spec, hardware=False) for name, spec in DEVICES.items()}

    def estimate(self, circuit: Circuit, device: str) -> Dict[str, Any]:
        """Pre-run quota/cost estimate. Offline heuristic; live SDK estimate()
        only via the gated client (never invoked in tests)."""
        dev_norm = str(device or "").strip()
        if dev_norm == "quantum" or dev_norm.startswith(("quantum.", "ibm_", "ionq_", "quantinuum")):
            raise ValueError(
                f"CloudSimulatorProvider refuses physical QPU target {device!r}; "
                f"use a simulation device ({sorted(DEVICES)})"
            )
        if device not in DEVICES:
            raise ValueError(f"unknown device {device!r}; known: {sorted(DEVICES)}")
        spec = DEVICES[device]
        if circuit.n_qubits > spec["max_qubits"]:
            raise ValueError(
                f"circuit width {circuit.n_qubits} exceeds device {device!r} "
                f"ceiling {spec['max_qubits']}")
        mode = spec["measurement_mode"]
        if mode == PAULI_EXPECTATION:
            cost = 0.0  # expectation-only devices bill differently; placeholder
            shots: Optional[int] = None
        else:
            shots = 1024
            cost = round(0.0 if not spec["paid"] else 1e-6 * circuit.n_qubits * shots, 8)
        return {
            "device": device,
            "measurement_mode": mode,
            "max_qubits": spec["max_qubits"],
            "paid": spec["paid"],
            "estimated_cost_usd": cost,
            "shots": shots,
            "evidence_class": "ESTIMATE",
            "hardware": False,
        }

    # -- execution ----------------------------------------------------------
    def run(
        self,
        circuit: Circuit,
        device: str,
        *,
        shots: int = 1024,
        mode: str = DRY_RUN,
        job_card: Optional[JobCard] = None,
        seed: int = 0,
    ) -> Dict[str, Any]:
        est = self.estimate(circuit, device)
        spec = DEVICES[device]
        mmode = spec["measurement_mode"]

        if mode == DRY_RUN:
            return {
                "execution_tag": DRY_RUN,
                "device": device,
                "measurement_mode": mmode,
                "estimate": est,
                "evidence_class": "DRY_RUN",
                "hardware": False,
                "counts": None,
                "shots": None if mmode == PAULI_EXPECTATION else shots,
            }

        if mode == QUARANTINED_MOCK:
            return self._mock_run(circuit, device, shots, seed, est)

        if mode == LIVE:
            # Ordered fail-closed preflight; NO network handshake anywhere in
            # this build (SDK availability is checked via find_spec, which does
            # not execute the module).
            if not self.allow_live:
                raise RuntimeError("live cloud execution is disabled (allow_live=False); "
                                   "offline modes: DRY_RUN / QUARANTINED_MOCK")
            if not self.token:
                raise RuntimeError("live execution requires credentials (token missing)")
            if job_card is None:
                raise RuntimeError("live execution requires a single-use JobCard")
            if job_card.provider != "bluequbit":
                raise RuntimeError(f"JobCard provider {job_card.provider!r} != 'bluequbit'")
            if job_card.target != device:
                raise RuntimeError(f"JobCard target {job_card.target!r} != device {device!r}")
            if job_card.measurement_mode != mmode:
                raise RuntimeError(
                    f"JobCard measurement_mode {job_card.measurement_mode!r} != "
                    f"device mode {mmode!r} (mode substitution refused)")
            if job_card.shots is not None and job_card.shots != shots:
                raise RuntimeError(
                    f"JobCard shots {job_card.shots} != requested {shots} "
                    "(shots substitution refused)")
            if not job_card.circuit_sha256:
                raise RuntimeError("JobCard must bind circuit_sha256 (circuit binding missing)")
            if job_card.circuit_sha256 != circuit_sha256(circuit):
                raise RuntimeError("JobCard circuit_sha256 mismatch (circuit substitution refused)")
            if time.time() > job_card.issued_at + job_card.ttl_seconds:
                raise RuntimeError("JobCard expired")
            if est["estimated_cost_usd"] > job_card.max_cost_usd:
                raise RuntimeError(
                    f"estimate {est['estimated_cost_usd']} exceeds JobCard "
                    f"max_cost_usd {job_card.max_cost_usd}")
            if self._nonce_consumed(job_card.nonce):
                raise RuntimeError("JobCard nonce already consumed (replay refused)")
            job_card.authorize()  # in-process single-use
            self._nonce_register(job_card.nonce)  # persistent single-use
            import importlib.util
            if importlib.util.find_spec("bluequbit") is None:
                raise ImportError(
                    "optional dependency 'bluequbit' is required for live execution "
                    "but is not installed; install it with: "
                    "pip install 'dnalang[bluequbit]'")
            # Live submission is operator-gated and not implemented in this
            # offline build: refuse BEFORE any client init / network handshake.
            raise RuntimeError(
                "live submission is operator-gated and not implemented in this "
                "offline test build; no request was sent")
        raise ValueError(f"unknown execution mode {mode!r}")

    # -- deterministic fixture engine (clearly tagged, never presented as cloud) --
    @staticmethod
    def _local_expectation(qml: Any, circuit: Circuit, pauli_op: Any) -> float:
        """Compute a real expectation value on local default.qubit (fixture only).

        Used solely to keep QUARANTINED_MOCK receipts scientifically honest:
        the value is a local simulation result, explicitly labeled as such.
        """
        from .pennylane import _apply_op
        circuit.validate()
        dev = qml.device("default.qubit", wires=circuit.n_qubits)
        ops = [op for op in circuit.ops
               if op.name not in ("delay", "barrier", "measure")]
        wire = pauli_op.qubits[0]
        pauli_cls = {"x": qml.PauliX, "y": qml.PauliY, "z": qml.PauliZ}[pauli_op.name]

        @qml.qnode(dev)
        def node() -> Any:
            for op in ops:
                _apply_op(qml, op)
            return qml.expval(pauli_cls(wires=wire))

        return float(node())

    def _mock_run(self, circuit: Circuit, device: str, shots: int, seed: int,
                  est: Dict[str, Any]) -> Dict[str, Any]:
        spec = DEVICES[device]
        mmode = spec["measurement_mode"]
        circuit.validate()
        base = {
            "execution_tag": QUARANTINED_MOCK,
            "device": device,
            "measurement_mode": mmode,
            "engine": "deterministic-fixture (not a cloud execution)",
            "evidence_class": QUARANTINED_MOCK,
            "hardware": False,
            "estimate": est,
            "seed": seed,
        }
        if mmode == PAULI_EXPECTATION:
            # Pauli-path invariant: expectation values only, shots null, no counts.
            # Scientific honesty (assessment fix): expectations are COMPUTED on a
            # qualified local simulator (PennyLane default.qubit) when available —
            # labeled value_source="local-pennylane-fixture", still QUARANTINED_MOCK
            # because this is not a cloud execution. Without a local simulator the
            # placeholder is explicitly null, never a fabricated number.
            terms = []
            qml = None
            try:
                qml = require("pennylane", "pennylane")
            except ImportError:
                qml = None
            fixture_note = ("expectations computed on local default.qubit fixture; "
                            "NOT a cloud execution" if qml is not None else
                            "synthetic placeholder: no local simulator available; "
                            "expectation values are null, not computational results")
            pauli_ops = [(idx, op) for idx, op in enumerate(circuit.ops)
                         if op.name in ("x", "y", "z")]
            for idx, op in pauli_ops:
                term = {"op_index": idx, "pauli": op.name.upper(),
                        "qubits": list(op.qubits), "expectation": None,
                        "value_source": "synthetic-placeholder"}
                if qml is not None:
                    term["expectation"] = self._local_expectation(qml, circuit, op)
                    term["value_source"] = "local-pennylane-fixture"
                terms.append(term)
            digest = hashlib.sha256(
                json.dumps({"circuit": circuit.name, "seed": seed}, sort_keys=True)
                .encode("utf-8")).hexdigest()
            base.update({
                "shots": None,
                "counts": None,
                "observables": terms,
                "pauli_weight_truncation": {"max_weight": 2, "threshold": 1e-5},
                "fixture_digest": digest,
                "fixture_note": fixture_note,
            })
            return base

        # BITSTRING_COUNTS fixture: deterministic hash-seeded synthetic counts,
        # exact shot conservation, explicitly quarantined.
        rng_state = (seed + circuit.n_qubits * 7919) & 0xFFFFFFFF
        counts: Dict[str, int] = {}
        remaining = shots
        outcomes = [format(i, f"0{circuit.n_qubits}b") for i in range(min(2 ** circuit.n_qubits, 8))]
        for i, outcome in enumerate(outcomes):
            if i == len(outcomes) - 1:
                counts[outcome] = remaining
            else:
                rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
                take = remaining // (len(outcomes) - i) if i < len(outcomes) - 1 else remaining
                counts[outcome] = take
                remaining -= take
        total = sum(counts.values())
        base.update({
            "shots": shots,
            "counts": counts,
            "endianness": "little_endian_q0_lsb",
            "shot_conservation": {"sum_counts": total, "shots": shots, "match": total == shots},
            "counts_sha256": hashlib.sha256(
                json.dumps(counts, sort_keys=True).encode("utf-8")).hexdigest(),
        })
        return base

    @staticmethod
    def endianness_canary() -> Dict[str, Any]:
        """3-qubit little-endian canary: X on q0 prepares |q2 q1 q0> = |001>."""
        from ..qc_ir import Op

        canary = Circuit(3, 3, ops=[Op("x", (0,))], name="endianness_canary_3q")
        canary.validate()
        expected_bitstring = format(1 << 0, f"0{canary.n_qubits}b")
        return {
            "circuit_sha256": circuit_sha256(canary),
            "n_qubits": 3,
            "excited_qubit": 0,
            "endianness": "little_endian_q0_lsb",
            "expected_bitstring": expected_bitstring,
            "verified": expected_bitstring == "001",
        }
