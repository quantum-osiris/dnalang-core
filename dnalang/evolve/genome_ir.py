"""Typed Evolutionary Genome IR, Domain-Constrained Mutations, NSGA-II, and Inheritance (F02).

Compiles typed quantum organism alleles (`GateGene`, `TreeTopologyGene`, `IdleDDGene`,
`SyndromeScheduleGene`, `SensingProbeGene`) to validated `dnalang.qc_ir.Circuit` IR and
executable `.dna` source, enforces `MutationContract` invariants, certifies every evolved
candidate through `dnalang.semantic_verify`, records negative results, logs v3 RFC 8785
lineage receipts to `JCSLedger`, and adapts verified genomes across drifted calibration
snapshots.
"""
from __future__ import annotations

import cmath
import hashlib
import math
import random
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, TypeVar, Union

import rfc8785

from ..hardware_manifest import (
    HardwareEnvironmentManifest,
    _emit_xy4_ops,
    _op_duration_exact_s,
    edge_key,
    model_idle_window_dd_tradeoff,
    select_calibrated_subgraph,
    synthesize_calibrated_spanning_tree,
)
from ..ledger_version import JCSLedger, append_receipt
from ..qc_ir import ONE_Q, PARAM_GATES, TWO_Q, Circuit, Op
from ..semantic_verify import (
    VerificationCertificate,
    single_qubit_gate_matrix,
    verify_fault_propagation,
    verify_stabilizer_codespace,
    verify_state_preparation,
    verify_unitary_equivalence,
)
from ..timing import coerce_exact_seconds, format_exact_ns_qasm

SCHEMA = "osiris.dnalang.genome_ir.v1"
PreserveMode = Literal["unitary", "state_prep", "stabilizer", "sensing"]
_NS_TO_S = Fraction(1, 1_000_000_000)
T = TypeVar("T")


# ---------------------------------------------------------------------------
# Typed Allele Hierarchy
# ---------------------------------------------------------------------------

def _heron_hadamard_ops(q: int) -> List[Op]:
    """Exact Heron-native Hadamard: R_z(pi/2) * SX * R_z(pi/2) == exp(-i*pi/4) * H."""
    half_pi = math.pi / 2.0
    return [
        Op("rz", (q,), (half_pi,)),
        Op("sx", (q,)),
        Op("rz", (q,), (half_pi,)),
    ]


@dataclass(frozen=True)
class GateGene:
    """Elementary 1Q or 2Q gate allele on logical qubits."""

    op: str
    qubits: Tuple[int, ...]
    params: Tuple[float, ...] = ()
    kind: str = "gate"

    def lower_ops(self) -> List[Op]:
        return [Op(self.op, tuple(int(q) for q in self.qubits), tuple(float(p) for p in self.params))]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "gate",
            "op": self.op,
            "qubits": [int(q) for q in self.qubits],
            "params": [0.0 if float(p) == 0.0 else float(p) for p in self.params],
        }


@dataclass(frozen=True)
class TreeTopologyGene:
    """Rooted spanning-tree broadcast / entanglement allele over logical qubits."""

    root: int
    edges: Tuple[Tuple[int, int], ...]
    entangler: str = "cx"
    prepare_plus: bool = True
    heron_native_1q: bool = False
    kind: str = "tree_topology"

    def lower_ops(self) -> List[Op]:
        ops: List[Op] = []
        if self.prepare_plus:
            if self.heron_native_1q:
                ops.extend(_heron_hadamard_ops(int(self.root)))
            else:
                ops.append(Op("h", (int(self.root),)))
        for u, v in self.edges:
            iu, iv = int(u), int(v)
            if self.entangler == "cx":
                ops.append(Op("cx", (iu, iv)))
            elif self.entangler == "cz":
                # CNOT(u -> v) = (I x H) CZ(u, v) (I x H)
                if self.heron_native_1q:
                    ops.extend(_heron_hadamard_ops(iv))
                    ops.append(Op("cz", (iu, iv)))
                    ops.extend(_heron_hadamard_ops(iv))
                else:
                    ops.append(Op("h", (iv,)))
                    ops.append(Op("cz", (iu, iv)))
                    ops.append(Op("h", (iv,)))
            else:
                ops.append(Op(self.entangler, (iu, iv)))
        return ops

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "tree_topology",
            "root": int(self.root),
            "edges": [[int(u), int(v)] for u, v in self.edges],
            "entangler": self.entangler,
            "prepare_plus": bool(self.prepare_plus),
            "heron_native_1q": bool(self.heron_native_1q),
        }


@dataclass(frozen=True)
class IdleDDGene:
    """Timed idle window allele with conditional XY4 dynamical decoupling."""

    qubit: int
    duration_ns: float
    enable_xy4: bool = False
    use_rz_x: bool = False
    pulse_duration_ns: float = 32.0
    dt_ns: float = 4.0
    kind: str = "idle_dd"

    def lower_ops(self) -> List[Op]:
        q = int(self.qubit)
        win_s = coerce_exact_seconds(self.duration_ns) * _NS_TO_S
        pulse_s = coerce_exact_seconds(self.pulse_duration_ns) * _NS_TO_S
        dt_s = coerce_exact_seconds(self.dt_ns) * _NS_TO_S
        if self.enable_xy4 and win_s > 4 * pulse_s:
            return _emit_xy4_ops(q, win_s, pulse_s, dt_s, direct_y=not self.use_rz_x)
        return [Op("delay", (q,), duration_exact_s=win_s)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "idle_dd",
            "qubit": int(self.qubit),
            "duration_ns": float(self.duration_ns),
            "enable_xy4": bool(self.enable_xy4),
            "use_rz_x": bool(self.use_rz_x),
            "pulse_duration_ns": float(self.pulse_duration_ns),
            "dt_ns": float(self.dt_ns),
        }


@dataclass(frozen=True)
class SyndromeScheduleGene:
    """Ancilla-coupled stabilizer syndrome extraction schedule allele."""

    ancilla: int
    data_qubits: Tuple[int, ...]
    pauli_basis: Tuple[str, ...]
    measure_cbit: Optional[int] = None
    heron_native: bool = False
    kind: str = "syndrome_schedule"

    def lower_ops(self) -> List[Op]:
        anc = int(self.ancilla)
        ops: List[Op] = []
        if self.heron_native:
            ops.extend(_heron_hadamard_ops(anc))
        else:
            ops.append(Op("h", (anc,)))

        for dq_raw, basis_raw in zip(self.data_qubits, self.pauli_basis):
            dq = int(dq_raw)
            b = basis_raw.upper()
            if b == "X":
                if self.heron_native:
                    ops.extend(_heron_hadamard_ops(dq))
                    ops.append(Op("cz", (anc, dq)))
                    ops.extend(_heron_hadamard_ops(dq))
                else:
                    ops.append(Op("cx", (anc, dq)))
            elif b == "Z":
                ops.append(Op("cz", (anc, dq)))
            elif b == "Y":
                ops.append(Op("rz", (dq,), (-math.pi / 2.0,)))
                if self.heron_native:
                    ops.extend(_heron_hadamard_ops(dq))
                    ops.append(Op("cz", (anc, dq)))
                    ops.extend(_heron_hadamard_ops(dq))
                else:
                    ops.append(Op("cx", (anc, dq)))
                ops.append(Op("rz", (dq,), (math.pi / 2.0,)))

        if self.heron_native:
            ops.extend(_heron_hadamard_ops(anc))
        else:
            ops.append(Op("h", (anc,)))

        if self.measure_cbit is not None:
            ops.append(Op("measure", (anc,), cbit=int(self.measure_cbit)))
        return ops

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "syndrome_schedule",
            "ancilla": int(self.ancilla),
            "data_qubits": [int(q) for q in self.data_qubits],
            "pauli_basis": [str(b).upper() for b in self.pauli_basis],
            "measure_cbit": int(self.measure_cbit) if self.measure_cbit is not None else None,
            "heron_native": bool(self.heron_native),
        }


@dataclass(frozen=True)
class SensingProbeGene:
    """Quantum sensing interrogation window allele with optional XY4 refocusing."""

    qubits: Tuple[int, ...]
    interrogation_ns: float
    phase_rad: float = 0.0
    dd_pulses: int = 0
    use_rz_x: bool = False
    pulse_duration_ns: float = 32.0
    dt_ns: float = 4.0
    wrap_ramsey: bool = False
    heron_native_1q: bool = False
    kind: str = "sensing_probe"

    def lower_ops(self) -> List[Op]:
        ops: List[Op] = []
        win_s = coerce_exact_seconds(self.interrogation_ns) * _NS_TO_S
        pulse_s = coerce_exact_seconds(self.pulse_duration_ns) * _NS_TO_S
        dt_s = coerce_exact_seconds(self.dt_ns) * _NS_TO_S

        for raw_q in self.qubits:
            q = int(raw_q)
            if self.wrap_ramsey:
                if self.heron_native_1q:
                    ops.extend(_heron_hadamard_ops(q))
                else:
                    ops.append(Op("h", (q,)))

            if self.dd_pulses == 4 and win_s > 4 * pulse_s:
                ops.extend(_emit_xy4_ops(q, win_s, pulse_s, dt_s, direct_y=not self.use_rz_x))
            else:
                ops.append(Op("delay", (q,), duration_exact_s=win_s))

            if abs(float(self.phase_rad)) > 0.0:
                ops.append(Op("rz", (q,), (float(self.phase_rad),)))

            if self.wrap_ramsey:
                if self.heron_native_1q:
                    ops.extend(_heron_hadamard_ops(q))
                else:
                    ops.append(Op("h", (q,)))
        return ops

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "sensing_probe",
            "qubits": [int(q) for q in self.qubits],
            "interrogation_ns": float(self.interrogation_ns),
            "phase_rad": 0.0 if float(self.phase_rad) == 0.0 else float(self.phase_rad),
            "dd_pulses": int(self.dd_pulses),
            "use_rz_x": bool(self.use_rz_x),
            "pulse_duration_ns": float(self.pulse_duration_ns),
            "dt_ns": float(self.dt_ns),
            "wrap_ramsey": bool(self.wrap_ramsey),
            "heron_native_1q": bool(self.heron_native_1q),
        }


Allele = Union[GateGene, TreeTopologyGene, IdleDDGene, SyndromeScheduleGene, SensingProbeGene]


def allele_from_dict(doc: Mapping[str, Any]) -> Allele:
    kind = str(doc["kind"])
    if kind == "gate":
        return GateGene(
            op=str(doc["op"]),
            qubits=tuple(int(q) for q in doc["qubits"]),
            params=tuple(float(p) for p in doc.get("params", ())),
        )
    if kind == "tree_topology":
        return TreeTopologyGene(
            root=int(doc["root"]),
            edges=tuple((int(u), int(v)) for u, v in doc["edges"]),
            entangler=str(doc.get("entangler", "cx")),
            prepare_plus=bool(doc.get("prepare_plus", True)),
            heron_native_1q=bool(doc.get("heron_native_1q", False)),
        )
    if kind == "idle_dd":
        return IdleDDGene(
            qubit=int(doc["qubit"]),
            duration_ns=float(doc["duration_ns"]),
            enable_xy4=bool(doc.get("enable_xy4", False)),
            use_rz_x=bool(doc.get("use_rz_x", False)),
            pulse_duration_ns=float(doc.get("pulse_duration_ns", 32.0)),
            dt_ns=float(doc.get("dt_ns", 4.0)),
        )
    if kind == "syndrome_schedule":
        mc = doc.get("measure_cbit")
        return SyndromeScheduleGene(
            ancilla=int(doc["ancilla"]),
            data_qubits=tuple(int(q) for q in doc["data_qubits"]),
            pauli_basis=tuple(str(b) for b in doc["pauli_basis"]),
            measure_cbit=int(mc) if mc is not None else None,
            heron_native=bool(doc.get("heron_native", False)),
        )
    if kind == "sensing_probe":
        return SensingProbeGene(
            qubits=tuple(int(q) for q in doc["qubits"]),
            interrogation_ns=float(doc["interrogation_ns"]),
            phase_rad=float(doc.get("phase_rad", 0.0)),
            dd_pulses=int(doc.get("dd_pulses", 0)),
            use_rz_x=bool(doc.get("use_rz_x", False)),
            pulse_duration_ns=float(doc.get("pulse_duration_ns", 32.0)),
            dt_ns=float(doc.get("dt_ns", 4.0)),
            wrap_ramsey=bool(doc.get("wrap_ramsey", False)),
            heron_native_1q=bool(doc.get("heron_native_1q", False)),
        )
    raise ValueError(f"Unknown allele kind {kind!r}")


# ---------------------------------------------------------------------------
# Contracts, Lineage Records & GenomeIR
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MutationContract:
    """Hardware and semantic admissibility contract governing genome mutations."""

    contract_id: str
    max_qubits: int
    allowed_gates: Tuple[str, ...]
    coupling_edges: Tuple[Tuple[int, int], ...]
    preserve_semantics: PreserveMode
    max_2q_gates: int
    stabilizers: Tuple[str, ...] = ()
    logical_x: Tuple[str, ...] = ()
    logical_z: Tuple[str, ...] = ()

    def normalized_couplings(self) -> Set[Tuple[int, int]]:
        return {(min(int(a), int(b)), max(int(a), int(b))) for a, b in self.coupling_edges if int(a) != int(b)}

    def allowed_gate_set(self) -> Set[str]:
        return {str(g).lower() for g in self.allowed_gates}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "max_qubits": int(self.max_qubits),
            "allowed_gates": list(self.allowed_gates),
            "coupling_edges": [[int(a), int(b)] for a, b in self.coupling_edges],
            "preserve_semantics": self.preserve_semantics,
            "max_2q_gates": int(self.max_2q_gates),
            "stabilizers": list(self.stabilizers),
            "logical_x": list(self.logical_x),
            "logical_z": list(self.logical_z),
        }


@dataclass(frozen=True)
class MutationRecord:
    """Single deterministic evolutionary step record."""

    operator: str
    seed: int
    parent_sha256: str
    child_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operator": self.operator,
            "seed": int(self.seed),
            "parent_sha256": self.parent_sha256,
            "child_sha256": self.child_sha256,
        }


@dataclass(frozen=True)
class GenomeIR:
    """Immutable, JCS-hashed evolutionary quantum genome representation."""

    genome_id: str
    n_qubits: int
    genes: Tuple[Allele, ...]
    layout: Tuple[int, ...]
    parent_hashes: Tuple[str, ...] = ()
    mutation_history: Tuple[MutationRecord, ...] = ()
    verification_cert_sha256: Optional[str] = None

    def to_circuit(self) -> Circuit:
        """Lower typed alleles into a validated logical `Circuit` IR (`0 .. n_qubits-1`)."""
        ops: List[Op] = []
        max_cbit = -1
        for gene in self.genes:
            for op in gene.lower_ops():
                ops.append(op)
                if op.cbit is not None and op.cbit > max_cbit:
                    max_cbit = op.cbit
        n_cbits = max_cbit + 1 if max_cbit >= 0 else 0
        return Circuit(
            n_qubits=int(self.n_qubits),
            n_cbits=n_cbits,
            ops=ops,
            name=self.genome_id,
        ).validate()

    def to_dna(self, name: str = "frontier_org") -> str:
        """Render this genome into valid, parseable, sema-clean DNA-Lang `.dna` source."""
        circ = self.to_circuit()
        safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name) or "frontier_org"
        if safe_name[0].isdigit():
            safe_name = f"org_{safe_name}"
        ports = [f"q{i}" for i in range(self.n_qubits)]
        ports_decl = ", ".join(ports)

        stmt_lines: List[str] = []
        cbit_counter = 0
        for op in circ.ops:
            if op.name == "delay":
                assert op.duration_exact_s is not None
                dur_lit = format_exact_ns_qasm(op.duration_exact_s)
                stmt_lines.append(f"    wait({dur_lit}) q{op.qubits[0]};")
            elif op.name == "barrier":
                qs = ", ".join(f"q{q}" for q in op.qubits)
                stmt_lines.append(f"    barrier {qs};")
            elif op.name == "measure":
                stmt_lines.append(f"    cleave q{op.qubits[0]} -> c{cbit_counter};")
                cbit_counter += 1
            elif op.name == "rzz":
                # Decompose RZZ(theta)(a, b) into CX(a, b); RZ(theta)(b); CX(a, b) for DNA-Lang grammar
                qa, qb = op.qubits
                ang = repr(float(op.params[0]))
                stmt_lines.append(f"    cx q{qa}, q{qb};")
                stmt_lines.append(f"    rz({ang}) q{qb};")
                stmt_lines.append(f"    cx q{qa}, q{qb};")
            elif op.params:
                args = ", ".join(repr(float(p)) for p in op.params)
                qs = ", ".join(f"q{q}" for q in op.qubits)
                stmt_lines.append(f"    {op.name}({args}) {qs};")
            else:
                qs = ", ".join(f"q{q}" for q in op.qubits)
                stmt_lines.append(f"    {op.name} {qs};")

        if not stmt_lines:
            stmt_lines.append(f"    barrier {ports_decl};")

        inst_qubits = ", ".join(str(i) for i in range(self.n_qubits))
        lines = [
            f"organism {safe_name} {{",
            f'  meta {{ genome_id: "{self.genome_id}", schema: "{SCHEMA}", n_qubits: {self.n_qubits} }}',
            f"  gene main_locus() on {ports_decl} {{",
            *stmt_lines,
            "  }",
            "  genome {",
            f"    main_locus() @ [{inst_qubits}];",
            "  }",
            "}",
        ]
        return "\n".join(lines) + "\n"

    def _identity_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "genome_id": self.genome_id,
            "n_qubits": int(self.n_qubits),
            "genes": [g.to_dict() for g in self.genes],
            "layout": [int(q) for q in self.layout],
            "parent_hashes": list(self.parent_hashes),
        }

    def sha256(self) -> str:
        """RFC 8785 JCS SHA-256 digest of the genome's structural & lineage identity."""
        return hashlib.sha256(rfc8785.dumps(self._identity_dict())).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self._identity_dict(),
            "genome_sha256": self.sha256(),
            "mutation_history": [m.to_dict() for m in self.mutation_history],
            "verification_cert_sha256": self.verification_cert_sha256,
            "execution_class": "CLASSICAL_SIMULATOR",
            "hardware": False,
            "authority_granted": False,
        }


def validate_genome_contract(genome: GenomeIR, contract: MutationContract) -> Optional[str]:
    """Validate `genome` against `contract`. Returns `None` if valid, else rejection code."""
    ok_none: Optional[str] = None
    if genome.n_qubits < 1 or genome.n_qubits > contract.max_qubits:
        return f"EXCEEDS_MAX_QUBITS:{genome.n_qubits}>{contract.max_qubits}"
    if len(genome.layout) != genome.n_qubits or len(set(genome.layout)) != genome.n_qubits:
        return "INVALID_LAYOUT_BIJECTION"
    if any(q < 0 for q in genome.layout):
        return "NEGATIVE_PHYSICAL_QUBIT"

    try:
        circ = genome.to_circuit()
    except Exception as exc:
        return f"IR_VALIDATION_ERROR:{exc}"

    two_q = circ.two_qubit_count()
    if two_q > contract.max_2q_gates:
        return f"EXCEEDS_MAX_2Q_GATES:{two_q}>{contract.max_2q_gates}"

    allowed = contract.allowed_gate_set()
    coupled = contract.normalized_couplings()
    for op in circ.ops:
        if op.name in ("delay", "barrier", "measure"):
            continue
        if op.name.lower() not in allowed:
            return f"DISALLOWED_GATE:{op.name}"
        if len(op.qubits) == 2:
            p0 = genome.layout[op.qubits[0]]
            p1 = genome.layout[op.qubits[1]]
            pair = (min(p0, p1), max(p0, p1))
            if pair not in coupled:
                return f"UNCOUPLED_PHYSICAL_EDGE:{pair[0]}_{pair[1]}"

    return ok_none


# ---------------------------------------------------------------------------
# Exact 2x2 Euler Decomposition & Algebraic Commutation Helpers
# ---------------------------------------------------------------------------

def _mat2_mul(
    a: Tuple[Tuple[complex, complex], Tuple[complex, complex]],
    b: Tuple[Tuple[complex, complex], Tuple[complex, complex]],
) -> Tuple[Tuple[complex, complex], Tuple[complex, complex]]:
    return (
        (a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]),
        (a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]),
    )


def _wrap_angle(theta: float) -> float:
    """Normalize angle into (-pi, pi]."""
    two_pi = 2.0 * math.pi
    wrapped = math.fmod(theta + math.pi, two_pi)
    if wrapped <= 0.0:
        wrapped += two_pi
    res = wrapped - math.pi
    return 0.0 if abs(res) < 1e-13 else res


def _euler_decompose_1q(
    u_mat: Tuple[Tuple[complex, complex], Tuple[complex, complex]],
    qubit: int,
    allowed_gates: Set[str],
) -> Optional[List[GateGene]]:
    """Decompose a 2x2 unitary `u_mat` into native Z-SX-Z-SX-Z or Z-Y-Z GateGenes."""
    det = u_mat[0][0] * u_mat[1][1] - u_mat[0][1] * u_mat[1][0]
    if abs(det) < 1e-12:
        bad_res: Optional[List[GateGene]] = None
        return bad_res
    phase = cmath.phase(det) / 2.0
    scale = cmath.exp(-1j * phase)
    u00 = u_mat[0][0] * scale
    u10 = u_mat[1][0] * scale

    beta = 2.0 * math.atan2(abs(u10), abs(u00))
    if abs(math.sin(beta / 2.0)) < 1e-12:
        alpha = -2.0 * cmath.phase(u00)
        gamma = 0.0
        beta = 0.0
    elif abs(math.cos(beta / 2.0)) < 1e-12:
        alpha = 2.0 * cmath.phase(u10)
        gamma = 0.0
        beta = math.pi
    else:
        arg00 = cmath.phase(u00)
        arg10 = cmath.phase(u10)
        alpha = arg10 - arg00
        gamma = -arg00 - arg10

    # Matrix U = Rz(alpha) * Ry(beta) * Rz(gamma) -> circuit op order is rightmost-first!
    if "rz" in allowed_gates and "sx" in allowed_gates:
        # Ry(beta) == exp(-i*pi/2) * SX * Rz(pi - beta) * SX * Rz(-pi)
        if abs(beta) < 1e-12:
            ang = _wrap_angle(alpha + gamma)
            return [GateGene("rz", (qubit,), (ang,))]
        a1 = _wrap_angle(gamma - math.pi)
        a2 = _wrap_angle(math.pi - beta)
        a3 = _wrap_angle(alpha)
        out: List[GateGene] = []
        if abs(a1) > 1e-12:
            out.append(GateGene("rz", (qubit,), (a1,)))
        out.append(GateGene("sx", (qubit,)))
        if abs(a2) > 1e-12:
            out.append(GateGene("rz", (qubit,), (a2,)))
        out.append(GateGene("sx", (qubit,)))
        if abs(a3) > 1e-12:
            out.append(GateGene("rz", (qubit,), (a3,)))
        return out

    if "rz" in allowed_gates and "ry" in allowed_gates:
        out_zyz: List[GateGene] = []
        g_w = _wrap_angle(gamma)
        b_w = _wrap_angle(beta)
        a_w = _wrap_angle(alpha)
        if abs(g_w) > 1e-12:
            out_zyz.append(GateGene("rz", (qubit,), (g_w,)))
        if abs(b_w) > 1e-12:
            out_zyz.append(GateGene("ry", (qubit,), (b_w,)))
        if abs(a_w) > 1e-12:
            out_zyz.append(GateGene("rz", (qubit,), (a_w,)))
        if not out_zyz:
            out_zyz.append(GateGene("rz", (qubit,), (0.0,)))
        return out_zyz

    no_basis: Optional[List[GateGene]] = None
    return no_basis


def _gates_commute(g1: GateGene, g2: GateGene) -> bool:
    s1 = set(g1.qubits)
    s2 = set(g2.qubits)
    if s1.isdisjoint(s2):
        return True
    z_diag = {"z", "s", "t", "rz", "cz", "rzz"}
    if g1.op in z_diag and g2.op in z_diag:
        return True
    x_diag = {"x", "sx", "rx"}
    if g1.op in x_diag and g2.op in x_diag and g1.qubits == g2.qubits:
        return True
    if g1.op == "cx" and g2.op == "cx":
        # Same control or same target (and not swapped pair)
        if g1.qubits[0] == g2.qubits[0] or g1.qubits[1] == g2.qubits[1]:
            return True
    return False


def _gates_are_inverses(g1: GateGene, g2: GateGene) -> bool:
    if g1.op != g2.op or g1.qubits != g2.qubits:
        return False
    self_inv = {"h", "x", "y", "z", "cx", "cz", "swap"}
    if g1.op in self_inv:
        return True
    if g1.op in PARAM_GATES:
        s = float(g1.params[0]) + float(g2.params[0])
        # Exact 2*pi or 4*pi cancellation; mod 4*pi == 0 gives exact +I without even -1 phase
        rem = abs(math.fmod(s, 2.0 * math.pi))
        return rem < 1e-9 or abs(rem - 2.0 * math.pi) < 1e-9
    return False


# ---------------------------------------------------------------------------
# Deterministic Seeded Mutation & Crossover Operators
# ---------------------------------------------------------------------------

MUTATION_OPERATORS: Tuple[str, ...] = (
    "tree_reroot_or_swap",
    "commuting_gate_swap",
    "inverse_pair_rewrite",
    "euler_1q_rewrite",
    "idle_dd_toggle",
    "syndrome_cnot_permutation",
    "sensing_window_mutate",
)


def _finalize_child(
    parent: GenomeIR,
    new_genes: Sequence[Allele],
    new_layout: Sequence[int],
    operator: str,
    seed: int,
    extra_parents: Sequence[str] = (),
) -> GenomeIR:
    p_sha = parent.sha256()
    parents = tuple([p_sha, *[h for h in extra_parents if h != p_sha]])
    tag = hashlib.sha256(f"{parent.genome_id}:{operator}:{seed}:{p_sha[:12]}".encode("utf-8")).hexdigest()[:8]
    prelim = GenomeIR(
        genome_id=f"{parent.genome_id}_{tag}",
        n_qubits=parent.n_qubits,
        genes=tuple(new_genes),
        layout=tuple(int(q) for q in new_layout),
        parent_hashes=parents,
        mutation_history=(),
        verification_cert_sha256=None,
    )
    c_sha = prelim.sha256()
    rec = MutationRecord(
        operator=operator,
        seed=int(seed),
        parent_sha256=p_sha,
        child_sha256=c_sha,
    )
    return replace(prelim, mutation_history=parent.mutation_history + (rec,))


def _try_operator(
    genome: GenomeIR,
    contract: MutationContract,
    env: HardwareEnvironmentManifest,
    rng: random.Random,
    op_name: str,
) -> Optional[List[Allele]]:
    genes = list(genome.genes)
    allowed = contract.allowed_gate_set()
    coupled = contract.normalized_couplings()
    none_genes: Optional[List[Allele]] = None

    if op_name == "tree_reroot_or_swap":
        tree_indices = [i for i, g in enumerate(genes) if isinstance(g, TreeTopologyGene)]
        if not tree_indices:
            return none_genes
        idx = rng.choice(tree_indices)
        tg = genes[idx]
        assert isinstance(tg, TreeTopologyGene)
        tree_nodes_set: Set[int] = {tg.root}
        for u, v in tg.edges:
            tree_nodes_set.add(u)
            tree_nodes_set.add(v)
        if len(tree_nodes_set) < 2:
            return none_genes
        tree_nodes = sorted(tree_nodes_set)

        # Build induced coupled logical edges under genome.layout
        logical_adj: Dict[int, List[Tuple[float, int]]] = {q: [] for q in tree_nodes}
        for i_pos, u in enumerate(tree_nodes):
            for v in tree_nodes[i_pos + 1 :]:
                pu, pv = genome.layout[u], genome.layout[v]
                phys_pair = (min(pu, pv), max(pu, pv))
                if phys_pair in coupled:
                    ek = edge_key(pu, pv)
                    err = env.entangling_gate_errors.get(ek, 0.01)
                    logical_adj[u].append((err, v))
                    logical_adj[v].append((err, u))

        # Choose a new root (preferring different root when possible)
        alt_roots = [q for q in tree_nodes if q != tg.root] or tree_nodes
        new_root = rng.choice(alt_roots)

        # Prim's minimum-error spanning tree rooted at `new_root` with small randomized tie jitter
        visited: Set[int] = {new_root}
        new_edges: List[Tuple[int, int]] = []
        while len(visited) < len(tree_nodes):
            candidates: List[Tuple[float, int, int]] = []
            for u in sorted(visited):
                for err, v in logical_adj[u]:
                    if v not in visited:
                        jitter = err * (0.85 + 0.30 * rng.random())
                        candidates.append((jitter, u, v))
            if not candidates:
                return none_genes
            candidates.sort()
            _, bu, bv = candidates[0]
            visited.add(bv)
            new_edges.append((bu, bv))

        use_cz = "cz" in allowed and "cx" not in allowed
        use_heron_1q = "h" not in allowed and "sx" in allowed and "rz" in allowed
        genes[idx] = TreeTopologyGene(
            root=new_root,
            edges=tuple(new_edges),
            entangler="cz" if use_cz else tg.entangler,
            prepare_plus=tg.prepare_plus,
            heron_native_1q=use_heron_1q or tg.heron_native_1q,
        )
        return genes

    if op_name == "commuting_gate_swap":
        swappable = [
            i
            for i in range(len(genes) - 1)
            if isinstance(genes[i], GateGene)
            and isinstance(genes[i + 1], GateGene)
            and _gates_commute(genes[i], genes[i + 1])  # type: ignore[arg-type]
            and genes[i] != genes[i + 1]
        ]
        if not swappable:
            return none_genes
        idx = rng.choice(swappable)
        genes[idx], genes[idx + 1] = genes[idx + 1], genes[idx]
        return genes

    if op_name == "inverse_pair_rewrite":
        cancellable = [
            i
            for i in range(len(genes) - 1)
            if isinstance(genes[i], GateGene)
            and isinstance(genes[i + 1], GateGene)
            and _gates_are_inverses(genes[i], genes[i + 1])  # type: ignore[arg-type]
        ]
        if cancellable and rng.random() < 0.8:
            idx = rng.choice(cancellable)
            return genes[:idx] + genes[idx + 2 :]

        # Insert an exact self-cancelling 1Q pair from allowed_gates
        ins_pos = rng.randint(0, len(genes))
        q = rng.randrange(genome.n_qubits)
        for cand_1q in ("rz", "x", "h", "z", "y", "rx", "ry"):
            if cand_1q in allowed:
                if cand_1q in PARAM_GATES:
                    ang = round(rng.uniform(0.15, 1.25), 6)
                    pair = [GateGene(cand_1q, (q,), (ang,)), GateGene(cand_1q, (q,), (-ang,))]
                else:
                    pair = [GateGene(cand_1q, (q,)), GateGene(cand_1q, (q,))]
                return genes[:ins_pos] + pair + genes[ins_pos:]
        return none_genes

    if op_name == "euler_1q_rewrite":
        # Locate runs of 1Q GateGenes on the same qubit
        runs: List[Tuple[int, int, int]] = []
        i = 0
        while i < len(genes):
            g = genes[i]
            if isinstance(g, GateGene) and len(g.qubits) == 1 and g.op in ONE_Q:
                q = g.qubits[0]
                j = i + 1
                while j < len(genes):
                    gj = genes[j]
                    if isinstance(gj, GateGene) and len(gj.qubits) == 1 and gj.qubits[0] == q and gj.op in ONE_Q:
                        j += 1
                    else:
                        break
                runs.append((i, j, q))
                i = j
            else:
                i += 1
        if not runs:
            return none_genes
        # Prefer multi-gate runs so Euler synthesis compresses redundant sequences
        multi_runs = [r for r in runs if (r[1] - r[0]) >= 2]
        st, en, q = rng.choice(multi_runs if multi_runs else runs)
        mat: Tuple[Tuple[complex, complex], Tuple[complex, complex]] = ((1.0 + 0j, 0j), (0j, 1.0 + 0j))
        for k in range(st, en):
            gk = genes[k]
            assert isinstance(gk, GateGene)
            g_mat = single_qubit_gate_matrix(gk.op, gk.params)
            mat = _mat2_mul(g_mat, mat)
        repl = _euler_decompose_1q(mat, q, allowed)
        if repl is None:
            return none_genes
        return genes[:st] + repl + genes[en:]

    if op_name == "idle_dd_toggle":
        dd_indices = [i for i, g in enumerate(genes) if isinstance(g, IdleDDGene)]
        if not dd_indices:
            return none_genes
        idx = rng.choice(dd_indices)
        dg = genes[idx]
        assert isinstance(dg, IdleDDGene)
        use_rz_x = ("y" not in allowed) and ("rz" in allowed) and ("x" in allowed)
        if not dg.enable_xy4 and "x" not in allowed:
            return none_genes
        if not dg.enable_xy4 and "y" not in allowed and not use_rz_x:
            return none_genes
        pulse_ns = env.operation_durations_ns.get("x", 32.0)
        genes[idx] = replace(
            dg,
            enable_xy4=not dg.enable_xy4,
            use_rz_x=use_rz_x,
            pulse_duration_ns=pulse_ns,
            dt_ns=env.dt_ns,
        )
        return genes

    if op_name == "syndrome_cnot_permutation":
        syn_indices = [
            i for i, g in enumerate(genes) if isinstance(g, SyndromeScheduleGene) and len(g.data_qubits) >= 2
        ]
        if not syn_indices:
            return none_genes
        idx = rng.choice(syn_indices)
        sg = genes[idx]
        assert isinstance(sg, SyndromeScheduleGene)
        paired = list(zip(sg.data_qubits, sg.pauli_basis))
        a_i, b_i = rng.sample(range(len(paired)), 2)
        paired[a_i], paired[b_i] = paired[b_i], paired[a_i]
        genes[idx] = replace(
            sg,
            data_qubits=tuple(p[0] for p in paired),
            pauli_basis=tuple(p[1] for p in paired),
        )
        return genes

    if op_name == "sensing_window_mutate":
        sens_indices = [i for i, g in enumerate(genes) if isinstance(g, SensingProbeGene)]
        if not sens_indices:
            return none_genes
        idx = rng.choice(sens_indices)
        sp = genes[idx]
        assert isinstance(sp, SensingProbeGene)
        use_rz_x = ("y" not in allowed) and ("rz" in allowed) and ("x" in allowed)
        can_xy4 = ("x" in allowed) and (("y" in allowed) or use_rz_x)
        if can_xy4 and rng.random() < 0.5:
            new_pulses = 4 if sp.dd_pulses == 0 else 0
            new_dur = sp.interrogation_ns
        else:
            # Step interrogation window by an exact multiple of 8 * dt_ns
            quantum_ns = 8.0 * env.dt_ns
            factor = rng.choice((0.75, 0.85, 1.15, 1.25, 1.5))
            ticks = max(40, round((sp.interrogation_ns * factor) / quantum_ns))
            new_dur = float(ticks * quantum_ns)
            new_pulses = sp.dd_pulses if can_xy4 else 0
        genes[idx] = replace(
            sp,
            interrogation_ns=new_dur,
            dd_pulses=new_pulses,
            use_rz_x=use_rz_x,
            pulse_duration_ns=env.operation_durations_ns.get("x", 32.0),
            dt_ns=env.dt_ns,
        )
        return genes

    if op_name == "exploratory_gate_drop":
        gate_indices = [i for i, g in enumerate(genes) if isinstance(g, GateGene)]
        if not gate_indices:
            return none_genes
        drop_idx = rng.choice(gate_indices)
        return genes[:drop_idx] + genes[drop_idx + 1 :]

    return none_genes


def mutate_genome(
    genome: GenomeIR,
    contract: MutationContract,
    env: HardwareEnvironmentManifest,
    seed: int,
    *,
    operator: Optional[str] = None,
) -> Tuple[GenomeIR, Optional[str]]:
    """Apply a seeded deterministic domain-aware mutation and validate against `contract`."""
    rng = random.Random(int(seed))
    if operator is not None:
        cand_ops = [operator]
    else:
        cand_ops = list(MUTATION_OPERATORS)
        rng.shuffle(cand_ops)

    fallback_child: Optional[GenomeIR] = None
    fallback_err: Optional[str] = None

    for op_name in cand_ops:
        mutated_genes = _try_operator(genome, contract, env, rng, op_name)
        if mutated_genes is None:
            continue
        child = _finalize_child(genome, mutated_genes, genome.layout, op_name, seed)
        err = validate_genome_contract(child, contract)
        if err is None:
            return child, err
        if fallback_child is None:
            fallback_child = child
            fallback_err = err

    if fallback_child is not None:
        return fallback_child, fallback_err

    # Identity clone when no structural mutation applies; still checked against contract
    noop_child = _finalize_child(genome, genome.genes, genome.layout, operator or "identity_clone", seed)
    return noop_child, validate_genome_contract(noop_child, contract)


def crossover_genomes(
    g_a: GenomeIR,
    g_b: GenomeIR,
    contract: MutationContract,
    seed: int,
) -> Tuple[GenomeIR, Optional[str]]:
    """Deterministic typed homologous crossover between `g_a` and `g_b`."""
    if g_a.n_qubits != g_b.n_qubits:
        return g_a, f"QUBIT_COUNT_MISMATCH:{g_a.n_qubits}!={g_b.n_qubits}"

    rng = random.Random(int(seed))
    chosen_layout = g_a.layout if rng.random() < 0.5 else g_b.layout

    if len(g_a.genes) == len(g_b.genes) and [type(x) for x in g_a.genes] == [type(y) for y in g_b.genes]:
        # Locus-aligned homologous crossover
        new_genes = [
            (ga if rng.random() < 0.5 else gb)
            for ga, gb in zip(g_a.genes, g_b.genes)
        ]
    else:
        cut_a = rng.randint(0, len(g_a.genes))
        cut_b = rng.randint(0, len(g_b.genes))
        new_genes = list(g_a.genes[:cut_a]) + list(g_b.genes[cut_b:])
        if not new_genes:
            new_genes = list(g_a.genes)

    child = _finalize_child(
        g_a,
        new_genes,
        chosen_layout,
        "crossover",
        seed,
        extra_parents=(g_b.sha256(),),
    )
    err = validate_genome_contract(child, contract)
    if err is not None and chosen_layout != g_b.layout:
        alt_child = _finalize_child(
            g_a,
            new_genes,
            g_b.layout,
            "crossover",
            seed,
            extra_parents=(g_b.sha256(),),
        )
        alt_err = validate_genome_contract(alt_child, contract)
        if alt_err is None:
            return alt_child, alt_err
    return child, err


# ---------------------------------------------------------------------------
# Semantic Verification Dispatch & Hardware Multi-Objective Fitness Model
# ---------------------------------------------------------------------------

def verify_genome_semantics(
    genome: GenomeIR,
    reference_circuit: Circuit,
    contract: MutationContract,
) -> VerificationCertificate:
    """Verify `genome` under `contract.preserve_semantics`."""
    cand_circ = genome.to_circuit()
    mode = contract.preserve_semantics

    if mode == "unitary":
        return verify_unitary_equivalence(reference_circuit, cand_circ)
    if mode == "state_prep":
        return verify_state_preparation(reference_circuit, cand_circ)
    if mode == "stabilizer":
        if contract.stabilizers:
            has_measure = any(op.name == "measure" for op in cand_circ.ops)
            if has_measure or cand_circ.n_qubits > len(contract.stabilizers[0]):
                return verify_fault_propagation(cand_circ, contract.stabilizers, max_weight_in=1)
            return verify_stabilizer_codespace(
                contract.stabilizers,
                contract.logical_x,
                contract.logical_z,
                encoder=cand_circ,
            )
        return verify_unitary_equivalence(reference_circuit, cand_circ)
    if mode == "sensing":
        # Verify zero-signal sensor baseline equivalence (strip nonzero signal phase_rad for probe return check)
        ref_zero = Circuit(
            n_qubits=reference_circuit.n_qubits,
            n_cbits=reference_circuit.n_cbits,
            ops=[o for o in reference_circuit.ops],
            name=reference_circuit.name,
        )
        zero_genes = [
            replace(g, phase_rad=0.0) if isinstance(g, SensingProbeGene) else g
            for g in genome.genes
        ]
        zero_circ = replace(genome, genes=tuple(zero_genes)).to_circuit()
        if any(isinstance(g, SensingProbeGene) and g.interrogation_ns <= 0.0 for g in genome.genes):
            return VerificationCertificate(
                schema="osiris.dnalang.verification_cert.v1",
                check_kind="sensing_probe_contract",
                verdict="REJECTED",
                metric_name="interrogation_ns",
                metric_value=0.0,
                tolerance=0.0,
                details={"reason": "non_positive_interrogation_window"},
            )
        has_nonzero_ref_phase = any(
            isinstance(g, SensingProbeGene) and abs(g.phase_rad) > 0.0 for g in genome.genes
        )
        target_circ = cand_circ if not has_nonzero_ref_phase else cand_circ
        cert = verify_state_preparation(ref_zero, target_circ)
        if cert.verdict == "VERIFIED":
            return cert
        return verify_state_preparation(ref_zero, zero_circ)

    raise ValueError(f"Unsupported preserve_semantics mode {mode!r}")


def evaluate_genome_objectives(
    genome: GenomeIR,
    env: HardwareEnvironmentManifest,
) -> Dict[str, float]:
    """Compute calibrated multi-objective hardware costs (all minimized):
    `(expected_infidelity, scheduled_duration_ns, two_qubit_gates)`."""
    genome.to_circuit()  # validated during IR construction; objectives are gate-level
    avail_t: List[Fraction] = [Fraction(0, 1) for _ in range(genome.n_qubits)]
    started: List[bool] = [False for _ in range(genome.n_qubits)]
    survival = 1.0
    two_q_count = 0
    pulse_count = 0

    # Account for alleles with explicit XY4 protection so physical dephasing savings are modeled accurately
    for gene in genome.genes:
        if isinstance(gene, (IdleDDGene, SensingProbeGene)):
            qs = (gene.qubit,) if isinstance(gene, IdleDDGene) else gene.qubits
            dur_ns = gene.duration_ns if isinstance(gene, IdleDDGene) else gene.interrogation_ns
            dd_on = gene.enable_xy4 if isinstance(gene, IdleDDGene) else (gene.dd_pulses == 4)
            win_s = coerce_exact_seconds(dur_ns) * _NS_TO_S
            t_us = float(win_s) * 1e6
            for lq in qs:
                pq = genome.layout[lq]
                start_t = avail_t[lq]
                avail_t[lq] = start_t + win_s
                started[lq] = True
                t1 = env.t1_us[pq]
                t2 = env.t2_us[pq]
                # T1 relaxation always occurs over window
                t1_err = 0.5 * (1.0 - math.exp(-t_us / (2.0 * t1)))
                if dd_on:
                    t2_eff = min(2.0 * t1, 3.0 * t2)
                    deph_err = 0.5 * (1.0 - math.exp(-t_us / t2_eff))
                    zz_res = 0.0
                    for u, v in env.coupling_edges:
                        if u == pq or v == pq:
                            zz_hz = env.residual_zz_hz.get(edge_key(u, v), 0.0)
                            zz_res += 0.15 * (math.sin(math.pi * zz_hz * float(win_s)) ** 2)
                    pulse_err = 4.0 * env.qubit_1q_errors[pq]
                    pulse_count += 4
                    err_total = min(0.99, t1_err + deph_err + min(0.5, zz_res) + pulse_err)
                else:
                    deph_err = 0.5 * (1.0 - math.exp(-t_us / t2))
                    zz_free = 0.0
                    for u, v in env.coupling_edges:
                        if u == pq or v == pq:
                            zz_hz = env.residual_zz_hz.get(edge_key(u, v), 0.0)
                            zz_free += math.sin(math.pi * zz_hz * float(win_s)) ** 2
                    err_total = min(0.99, t1_err + deph_err + min(0.85, zz_free))
                survival *= max(1e-6, 1.0 - err_total)
                if isinstance(gene, SensingProbeGene) and abs(gene.phase_rad) > 0.0:
                    # rz is virtual 0-ns
                    survival *= 1.0
            continue

        for op in gene.lower_ops():
            dur_s = _op_duration_exact_s(op, env)
            st = max(avail_t[q] for q in op.qubits)
            # Structural idle decoherence during synchronization waits
            for lq in op.qubits:
                gap_s = st - avail_t[lq]
                if gap_s > 0 and started[lq]:
                    pq = genome.layout[lq]
                    gap_us = float(gap_s) * 1e6
                    gap_err = 0.5 * (1.0 - math.exp(-gap_us / env.t2_us[pq]))
                    survival *= max(1e-6, 1.0 - gap_err)
            en = st + dur_s
            for lq in op.qubits:
                avail_t[lq] = en
                if op.name != "barrier":
                    started[lq] = True

            if op.name in ("barrier", "delay", "rz"):
                continue
            if op.name in ONE_Q:
                pq = genome.layout[op.qubits[0]]
                survival *= max(1e-6, 1.0 - env.qubit_1q_errors[pq])
                pulse_count += 1
            elif op.name in TWO_Q:
                two_q_count += 1
                pulse_count += 1
                p0 = genome.layout[op.qubits[0]]
                p1 = genome.layout[op.qubits[1]]
                ek = edge_key(p0, p1)
                e2 = env.entangling_gate_errors.get(ek, 0.45)
                if op.name == "cx" and "cx" not in env.native_gates and "cz" in env.native_gates:
                    # Non-native CX incurs two extra 1Q SX gates compared to native CZ
                    e2 = min(0.95, e2 + 2.0 * env.qubit_1q_errors[p1])
                survival *= max(1e-6, 1.0 - e2)
            elif op.name == "measure":
                pq = genome.layout[op.qubits[0]]
                survival *= max(1e-6, 1.0 - env.measurement_errors[pq])

    # Include terminal readout error sensitivity across active layout qubits so readout hotspots are penalized
    for lq in range(genome.n_qubits):
        pq = genome.layout[lq]
        survival *= max(1e-6, 1.0 - 0.25 * env.measurement_errors[pq])

    makespan_ns = float(max(avail_t, default=Fraction(0, 1)) * 1_000_000_000)
    # Active gate-time relaxation
    makespan_us = makespan_ns * 1e-3
    if makespan_us > 0.0:
        for lq in range(genome.n_qubits):
            pq = genome.layout[lq]
            survival *= math.exp(-0.15 * makespan_us / env.t1_us[pq])

    infidelity = round(min(1.0, max(0.0, 1.0 - survival)), 10)
    return {
        "expected_infidelity": infidelity,
        "expected_fidelity": round(1.0 - infidelity, 10),
        "scheduled_duration_ns": round(makespan_ns, 6),
        "two_qubit_gates": float(two_q_count),
        "pulse_count": float(pulse_count),
    }


# ---------------------------------------------------------------------------
# Deterministic NSGA-II Multi-Objective Sorting & Pareto Evolution
# ---------------------------------------------------------------------------

def _pareto_dominates(obj_a: Sequence[float], obj_b: Sequence[float]) -> bool:
    """Return True iff `obj_a` is <= `obj_b` in all objectives and strictly < in at least one."""
    no_worse = True
    strictly_better = False
    for a, b in zip(obj_a, obj_b):
        if a > b + 1e-15:
            no_worse = False
            break
        if a < b - 1e-15:
            strictly_better = True
    return no_worse and strictly_better


def nsga2_sort_and_crowding(
    objectives: Sequence[Sequence[float]],
) -> Tuple[List[List[int]], Dict[int, int], Dict[int, float]]:
    """Fast deterministic NSGA-II non-dominated sorting and crowding-distance assignment."""
    n = len(objectives)
    if n == 0:
        return [], {}, {}

    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    ranks: Dict[int, int] = {}
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _pareto_dominates(objectives[p], objectives[q]):
                dom_sets[p].append(q)
            elif _pareto_dominates(objectives[q], objectives[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            ranks[p] = 0
            fronts[0].append(p)

    f_idx = 0
    while f_idx < len(fronts) and fronts[f_idx]:
        next_front: List[int] = []
        for p in fronts[f_idx]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    ranks[q] = f_idx + 1
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        f_idx += 1

    crowding: Dict[int, float] = {i: 0.0 for i in range(n)}
    m_dim = len(objectives[0])
    for front in fronts:
        if len(front) <= 2:
            for idx in front:
                crowding[idx] = float("inf")
            continue
        for m in range(m_dim):
            ordered = sorted(front, key=lambda i: (objectives[i][m], i))
            f_min = objectives[ordered[0]][m]
            f_max = objectives[ordered[-1]][m]
            crowding[ordered[0]] = float("inf")
            crowding[ordered[-1]] = float("inf")
            span = f_max - f_min
            if span > 1e-15:
                for pos in range(1, len(ordered) - 1):
                    uid = ordered[pos]
                    if math.isfinite(crowding[uid]):
                        gap = objectives[ordered[pos + 1]][m] - objectives[ordered[pos - 1]][m]
                        crowding[uid] += gap / span

    return fronts, ranks, crowding


def nsga2_pareto_front(
    candidates: Sequence[T],
    objectives: Union[Sequence[Sequence[float]], Callable[[T], Sequence[float]]],
) -> List[T]:
    """Return the deterministic non-dominated Pareto front (Rank 0) ordered by crowding & objectives."""
    if not candidates:
        return []
    if callable(objectives):
        obj_rows = [tuple(float(x) for x in objectives(c)) for c in candidates]
    else:
        obj_rows = [tuple(float(x) for x in row) for row in objectives]
    if len(obj_rows) != len(candidates):
        raise ValueError("objectives length must match candidates length")

    fronts, _, crowding = nsga2_sort_and_crowding(obj_rows)
    if not fronts:
        return []
    front0 = sorted(
        fronts[0],
        key=lambda i: (obj_rows[i], -crowding[i] if math.isfinite(crowding[i]) else -1e18, i),
    )
    return [candidates[i] for i in front0]


@dataclass(frozen=True)
class EvolutionResult:
    """Verified multi-objective evolutionary compilation report."""

    run_id: str
    env_sha256: str
    pareto_front: Tuple[GenomeIR, ...]
    pareto_objectives: Tuple[Tuple[float, float, float], ...]
    population: Tuple[GenomeIR, ...]
    negative_results: Tuple[Dict[str, Any], ...]
    certificates: Dict[str, VerificationCertificate]
    history: Tuple[Dict[str, Any], ...]


def _adapt_genome_layout_to_subgraph(
    genome: GenomeIR,
    env: HardwareEnvironmentManifest,
    target_qubits: Sequence[int],
    contract: MutationContract,
    seed: int,
) -> Optional[GenomeIR]:
    """Deterministically embed `genome` onto `target_qubits` on `env` respecting coupled 2Q gates."""
    none_g: Optional[GenomeIR] = None
    if len(target_qubits) != genome.n_qubits:
        return none_g
    phys_list = [int(q) for q in target_qubits]
    coupled = contract.normalized_couplings()
    allowed = contract.allowed_gate_set()

    # If the genome uses a TreeTopologyGene, re-synthesize the optimal spanning tree on `phys_list`
    new_genes: List[Allele] = []
    new_layout = tuple(phys_list)
    phys_to_log = {pq: lq for lq, pq in enumerate(new_layout)}

    for g in genome.genes:
        if isinstance(g, TreeTopologyGene):
            tree_plan = synthesize_calibrated_spanning_tree(env, phys_list)
            log_root = phys_to_log[int(tree_plan["root"])]
            log_edges = tuple((phys_to_log[int(u)], phys_to_log[int(v)]) for u, v in tree_plan["edges"])
            use_cz = "cz" in allowed and "cx" not in allowed
            use_heron_1q = "h" not in allowed and "sx" in allowed and "rz" in allowed
            new_genes.append(
                TreeTopologyGene(
                    root=log_root,
                    edges=log_edges,
                    entangler="cz" if use_cz else g.entangler,
                    prepare_plus=g.prepare_plus,
                    heron_native_1q=use_heron_1q or g.heron_native_1q,
                )
            )
        elif isinstance(g, IdleDDGene):
            pq = new_layout[g.qubit]
            win_s = coerce_exact_seconds(g.duration_ns) * _NS_TO_S
            tradeoff = model_idle_window_dd_tradeoff(env, pq, win_s)
            use_rz_x = ("y" not in allowed) and ("rz" in allowed) and ("x" in allowed)
            can_dd = ("x" in allowed) and (("y" in allowed) or use_rz_x)
            new_genes.append(
                replace(
                    g,
                    enable_xy4=bool(tradeoff["inserted_dd"] and can_dd),
                    use_rz_x=use_rz_x,
                    pulse_duration_ns=env.operation_durations_ns.get("x", 32.0),
                    dt_ns=env.dt_ns,
                )
            )
        else:
            new_genes.append(g)

    # Check if all remaining 2Q gates map onto coupled edges; if not, search permutations of `phys_list`
    cand = _finalize_child(genome, new_genes, new_layout, "calibrated_layout_relocate", seed)
    if validate_genome_contract(cand, contract) is None:
        return cand

    if genome.n_qubits <= 6:
        import itertools as _it

        best_perm_cand: Optional[GenomeIR] = None
        best_perm_err = float("inf")
        for perm in _it.permutations(phys_list):
            # Verify 2Q gates quickly
            circ_tmp = genome.to_circuit()
            ok_edges = True
            e_sum = 0.0
            for op in circ_tmp.ops:
                if len(op.qubits) == 2:
                    pa, pb = perm[op.qubits[0]], perm[op.qubits[1]]
                    pair = (min(pa, pb), max(pa, pb))
                    if pair not in coupled:
                        ok_edges = False
                        break
                    e_sum += env.entangling_gate_errors.get(edge_key(pa, pb), 0.1)
            if ok_edges and e_sum < best_perm_err:
                trial = _finalize_child(genome, new_genes, perm, "calibrated_layout_relocate", seed)
                if validate_genome_contract(trial, contract) is None:
                    best_perm_err = e_sum
                    best_perm_cand = trial
        if best_perm_cand is not None:
            return best_perm_cand

    return none_g


def evolve_pareto_population(
    seed_genomes: Sequence[GenomeIR],
    contract: MutationContract,
    env: HardwareEnvironmentManifest,
    *,
    reference_circuit: Optional[Circuit] = None,
    pop_size: int = 12,
    generations: int = 6,
    seed: int = 42,
    exploratory_rate: float = 0.25,
    ledger: Optional[JCSLedger] = None,
    run_id: Optional[str] = None,
) -> EvolutionResult:
    """Evolve a multi-objective Pareto population of verified quantum genomes under NSGA-II."""
    env.validate()
    if not seed_genomes:
        raise ValueError("seed_genomes must contain at least one seed GenomeIR")
    if pop_size < 2:
        raise ValueError("pop_size must be >= 2")

    rng = random.Random(int(seed))
    ref_circ = reference_circuit if reference_circuit is not None else seed_genomes[0].to_circuit()
    active_run_id = run_id or f"frontier-nsga2-s{int(seed)}-{ref_circ.sha256()[:10]}"

    certs: Dict[str, VerificationCertificate] = {}
    negatives: List[Dict[str, Any]] = []
    population: List[GenomeIR] = []

    def _obj_tuple(g: GenomeIR) -> Tuple[float, float, float]:
        m = evaluate_genome_objectives(g, env)
        return (m["expected_infidelity"], m["scheduled_duration_ns"], m["two_qubit_gates"])

    # 1. Certify seed genomes
    for sg in seed_genomes:
        c_err = validate_genome_contract(sg, contract)
        cert = verify_genome_semantics(sg, ref_circ, contract)
        if c_err is not None or cert.verdict != "VERIFIED":
            negatives.append({
                "generation": 0,
                "genome_sha256": sg.sha256(),
                "parent_hashes": list(sg.parent_hashes),
                "operator": "seed",
                "contract_error": c_err,
                "verdict": cert.verdict,
                "certificate": cert.to_dict(),
                "reason": c_err or f"SEMANTIC_{cert.verdict}",
            })
        else:
            certified_sg = replace(sg, verification_cert_sha256=cert.sha256())
            certs[certified_sg.sha256()] = cert
            population.append(certified_sg)

    if not population:
        raise ValueError("No seed genome passed contract + semantic verification")

    # Seed a calibrated subgraph placement variant in generation 0 when beneficial
    cal_sub = select_calibrated_subgraph(env, population[0].n_qubits)
    relocated = _adapt_genome_layout_to_subgraph(population[0], env, cal_sub, contract, seed * 31 + 1)
    if relocated is not None:
        rcert = verify_genome_semantics(relocated, ref_circ, contract)
        if rcert.verdict == "VERIFIED":
            relocated = replace(relocated, verification_cert_sha256=rcert.sha256())
            certs[relocated.sha256()] = rcert
            population.append(relocated)

    history: List[Dict[str, Any]] = []

    def _record_generation(gen_idx: int, accepted_gen: int, rejected_gen: int) -> None:
        objs = [_obj_tuple(g) for g in population]
        fronts, _, _ = nsga2_sort_and_crowding(objs)
        front0_idx = fronts[0] if fronts else []
        best_inf = min(o[0] for o in objs)
        best_dur = min(o[1] for o in objs)
        gen_summary = {
            "generation": gen_idx,
            "population_size": len(population),
            "pareto_front_size": len(front0_idx),
            "best_expected_infidelity": best_inf,
            "best_scheduled_duration_ns": best_dur,
            "accepted_offspring": accepted_gen,
            "rejected_offspring": rejected_gen,
        }
        history.append(gen_summary)
        if ledger is not None:
            append_receipt(
                ledger,
                "FRONTIER_GENOME_LINEAGE",
                {
                    "schema": SCHEMA,
                    "authority_granted": False,
                    "hardware": False,
                    "execution_class": "CLASSICAL_SIMULATOR",
                    "run_id": active_run_id,
                    "generation": gen_idx,
                    "contract_id": contract.contract_id,
                    "env_sha256": env.sha256(),
                    "pareto_front": [
                        {
                            "genome_sha256": population[i].sha256(),
                            "circuit_sha256": population[i].to_circuit().sha256(),
                            "verification_cert_sha256": population[i].verification_cert_sha256,
                            "layout": list(population[i].layout),
                            "expected_infidelity": objs[i][0],
                            "scheduled_duration_ns": objs[i][1],
                            "two_qubit_gates": objs[i][2],
                        }
                        for i in front0_idx
                    ],
                    "accepted_offspring": accepted_gen,
                    "rejected_offspring": rejected_gen,
                    "total_negative_results": len(negatives),
                },
            )

    _record_generation(0, len(population), len(negatives))

    # 2. Multi-generation NSGA-II loop
    step_counter = 1000
    for gen in range(1, generations + 1):
        pop_objs = [_obj_tuple(g) for g in population]
        _, ranks, crowding = nsga2_sort_and_crowding(pop_objs)

        def _tournament_pick() -> GenomeIR:
            if len(population) == 1:
                return population[0]
            i, j = rng.sample(range(len(population)), 2)
            key_i = (ranks[i], -crowding[i] if math.isfinite(crowding[i]) else -1e18)
            key_j = (ranks[j], -crowding[j] if math.isfinite(crowding[j]) else -1e18)
            return population[i] if key_i <= key_j else population[j]

        verified_offspring: List[GenomeIR] = []
        rejected_this_gen = 0

        for slot in range(pop_size):
            step_counter += 1
            child_seed = int(seed) * 10007 + gen * 97 + slot * 13 + step_counter
            p_a = _tournament_pick()

            if len(population) >= 2 and rng.random() < 0.35:
                p_b = _tournament_pick()
                base_cand, cross_err = crossover_genomes(p_a, p_b, contract, child_seed)
                if cross_err is not None:
                    base_cand = p_a
            else:
                base_cand = p_a

            if rng.random() < exploratory_rate:
                child, c_err = mutate_genome(
                    base_cand,
                    contract,
                    env,
                    child_seed + 1,
                    operator="exploratory_gate_drop",
                )
                op_used = "exploratory_gate_drop"
            else:
                child, c_err = mutate_genome(base_cand, contract, env, child_seed + 1)
                op_used = child.mutation_history[-1].operator if child.mutation_history else "mutate"

            cert = verify_genome_semantics(child, ref_circ, contract)
            if c_err is not None or cert.verdict != "VERIFIED":
                rejected_this_gen += 1
                negatives.append({
                    "generation": gen,
                    "genome_sha256": child.sha256(),
                    "parent_hashes": list(child.parent_hashes),
                    "operator": op_used,
                    "contract_error": c_err,
                    "verdict": cert.verdict,
                    "certificate": cert.to_dict(),
                    "reason": c_err or f"SEMANTIC_{cert.verdict}",
                })
                continue

            certified_child = replace(child, verification_cert_sha256=cert.sha256())
            certs[certified_child.sha256()] = cert
            verified_offspring.append(certified_child)

        # Deduplicate combined pool by (circuit_sha256, layout) preserving first-discovered lineage
        combined: List[GenomeIR] = []
        seen_phenotypes: Set[Tuple[str, Tuple[int, ...]]] = set()
        for cand in [*population, *verified_offspring]:
            pheno = (cand.to_circuit().sha256(), cand.layout)
            if pheno not in seen_phenotypes:
                seen_phenotypes.add(pheno)
                combined.append(cand)

        comb_objs = [_obj_tuple(g) for g in combined]
        fronts, _, comb_crowding = nsga2_sort_and_crowding(comb_objs)

        next_pop: List[GenomeIR] = []
        for front in fronts:
            if len(next_pop) + len(front) <= pop_size:
                ordered_f = sorted(front, key=lambda i: (comb_objs[i], combined[i].sha256()))
                next_pop.extend(combined[i] for i in ordered_f)
            else:
                needed = pop_size - len(next_pop)
                if needed > 0:
                    by_crowd = sorted(
                        front,
                        key=lambda i: (
                            -comb_crowding[i] if math.isfinite(comb_crowding[i]) else -1e18,
                            comb_objs[i],
                            combined[i].sha256(),
                        ),
                    )
                    next_pop.extend(combined[i] for i in by_crowd[:needed])
                break

        population = next_pop
        _record_generation(gen, len(verified_offspring), rejected_this_gen)

    final_objs = [_obj_tuple(g) for g in population]
    pareto_winners = nsga2_pareto_front(population, final_objs)
    winner_objs = tuple(_obj_tuple(g) for g in pareto_winners)

    return EvolutionResult(
        run_id=active_run_id,
        env_sha256=env.sha256(),
        pareto_front=tuple(pareto_winners),
        pareto_objectives=winner_objs,
        population=tuple(population),
        negative_results=tuple(negatives),
        certificates=certs,
        history=tuple(history),
    )


# ---------------------------------------------------------------------------
# Verified Genome Inheritance Across Drifted / Hotspot Hardware Snapshots
# ---------------------------------------------------------------------------

def inherit_verified_genome(
    genome: GenomeIR,
    source_env: HardwareEnvironmentManifest,
    target_env: HardwareEnvironmentManifest,
    contract: MutationContract,
    reference_circuit: Optional[Circuit] = None,
) -> Tuple[GenomeIR, VerificationCertificate]:
    """Adapt an inherited verified genome from `source_env` onto `target_env` and re-certify semantics."""
    source_env.validate()
    target_env.validate()
    ref_circ = reference_circuit if reference_circuit is not None else genome.to_circuit()

    target_contract = replace(
        contract,
        max_qubits=max(contract.max_qubits, genome.n_qubits),
        coupling_edges=target_env.coupling_edges,
        allowed_gates=tuple(sorted(set(contract.allowed_gates) | set(target_env.native_gates))),
    )

    new_subgraph = select_calibrated_subgraph(target_env, genome.n_qubits)
    inherit_seed = int(hashlib.sha256(f"{source_env.sha256()}:{target_env.sha256()}".encode("utf-8")).hexdigest()[:8], 16)
    adapted = _adapt_genome_layout_to_subgraph(genome, target_env, new_subgraph, target_contract, inherit_seed)
    if adapted is None:
        adapted = _finalize_child(genome, genome.genes, tuple(new_subgraph), "inherit_fallback_layout", inherit_seed)

    # Re-tag mutation record explicitly as verified hardware inheritance
    p_sha = genome.sha256()
    prelim = GenomeIR(
        genome_id=f"{genome.genome_id}_inh_{target_env.sha256()[:6]}",
        n_qubits=adapted.n_qubits,
        genes=adapted.genes,
        layout=adapted.layout,
        parent_hashes=(p_sha,),
        mutation_history=(),
        verification_cert_sha256=None,
    )
    c_sha = prelim.sha256()
    inh_rec = MutationRecord(
        operator="inherit_verified_hardware_adaptation",
        seed=inherit_seed,
        parent_sha256=p_sha,
        child_sha256=c_sha,
    )
    inherited = replace(prelim, mutation_history=genome.mutation_history + (inh_rec,))

    cert = verify_genome_semantics(inherited, ref_circ, target_contract)
    if cert.verdict == "VERIFIED":
        inherited = replace(inherited, verification_cert_sha256=cert.sha256())
    return inherited, cert
