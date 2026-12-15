"""Logical Circuit ID (LCID) and Physical Compilation ID (PCID) for DNA-Lang organisms.

    LCID = SHA256(RFC8785(A_L))    A_L = versioned logical projection (schema LCID_SCHEMA)
    PCID = SHA256(RFC8785(A_P))    A_P = physical compilation manifest bound to the LCID

Normative rules (see docs/SYS-021-LCID-PCID.md):

* Canonicalization is the pinned `rfc8785` library. Nothing here serializes JSON by hand.
* RFC 8785 canonicalization is *not* semantic normalization. The projection applies exactly
  one semantic normalization: IEEE-754 `-0.0` -> `+0.0` for gate angles (equal reals, so the
  operator is identical). Angles are never folded modulo 2*pi and never rounded; they are
  recorded exactly as `float.hex()` of the evaluated IEEE-754 double. Expression evaluation
  uses only + - * / sqrt pi phi, all correctly rounded under IEEE-754, so the bytes are
  substrate-independent.
* Durations are exact rationals (`canonical_duration_str`), never floats.
* Excluded from A_L (do not affect the executed circuit): source positions, `meta`, the
  organism name, `fitness`, KV genes, validation policy flags, backend/layout/dt.
* Every statement type is projected explicitly; an unknown statement type is rejected.
* Validation (sema.check + projection rules) happens before any LCID is emitted.

DD parity is a *separate* verification claim (`analyze_dd_parity`), reported with an explicit
claim level. Even Echo parity is a declared sequence invariant; it is not evidence of
error cancellation, and the ideal echo-Pauli product is computed independently because an
even count with mixed axes (e.g. X then Y) is *not* the identity even ideally.

A PCID is compilation evidence only: `authority_granted` is always False.

PCID schema versions. `osiris.dnalang.pcid.v1` is emitted whenever no placement decision is bound, and
its bytes are unchanged. `osiris.dnalang.pcid.v2` is emitted only when a caller binds an experimental
placement decision (`dnalang.placement`). Its manifest then carries a `placement` block whose `decision_id`
commits to the whole decision document. The decision must be intact, SELECTED, for the same backend and
logical width, and its selected layout must be the compiled layout. Hard hardware constraints were already
applied by the placement module, and the binding never relaxes them. Verifiers accept exactly v1 and v2;
any other schema fails closed.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import rfc8785

from . import ast as A
from .lower import lower
from .qc_ir import ONE_Q, TWO_Q, Circuit
from .sema import SemaError, TypedValue, check, eval_typed_expr
from .timing import canonical_duration_str, coerce_exact_seconds

LCID_SCHEMA = "osiris.dnalang.lcid.v1"
PCID_SCHEMA = "osiris.dnalang.pcid.v1"          # emitted when no placement decision is bound (unchanged)
PCID_SCHEMA_V2 = "osiris.dnalang.pcid.v2"       # emitted only when a placement decision is bound
SUPPORTED_PCID_SCHEMAS = (PCID_SCHEMA, PCID_SCHEMA_V2)
JCS_SAFE_INT_MAX = 2**53 - 1
SUPPORTED_GATES = frozenset(ONE_Q | TWO_Q)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SIMULATED_BACKENDS_EXACT = frozenset({"aer_simulator", "statevector", "stabilizer", "syntax_checker", "offline"})
_SIMULATED_BACKEND_PREFIXES = ("aer_", "fake_", "bluequbit", "statevector_", "stim")

_QASM3_MEASURE_RE = re.compile(r"(?m)^\s*(?:measure\s+q\[\d+\]\s*->\s*c\[\d+\]|c\[\d+\]\s*=\s*measure\s+q\[\d+\])\s*;")
_QASM3_TWOQ_RE = re.compile(r"(?m)^\s*(?:cx|cz|swap|rzz(?:\([^)]*\))?)\s+q\[\d+\]\s*,\s*q\[\d+\]\s*;")
_QASM3_DELAY_RE = re.compile(r"(?m)^\s*delay\[[^\]]+\]\s+q\[\d+\]\s*;")


class LCIDCanonicalizationError(SemaError):
    """Fail-closed rejection during AST validation / logical projection."""


class PCIDVerificationError(SemaError):
    """Fail-closed rejection during physical lowering / manifest binding."""


# --------------------------------------------------------------------------- helpers
def _int(val: Any, label: str, *, nonneg: bool = True) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise LCIDCanonicalizationError(f"[INT_TYPE] {label} must be int, got {type(val).__name__}")
    if abs(val) > JCS_SAFE_INT_MAX:
        raise LCIDCanonicalizationError(f"[INT_RANGE] {label}={val} exceeds +/-(2**53-1)")
    if nonneg and val < 0:
        raise LCIDCanonicalizationError(f"[INT_NEGATIVE] {label}={val} must be >= 0")
    return val


def exact_angle(value: Any) -> str:
    """Exact, substrate-independent angle token: `float.hex()` of the IEEE-754 double.

    Only `-0.0` is normalized (to `0x0.0p+0`). No modular folding, no rounding.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LCIDCanonicalizationError(f"[ANGLE_TYPE] angle must be numeric, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise LCIDCanonicalizationError(f"[ANGLE_NONFINITE] non-finite angle {value!r}")
    if f == 0.0:
        f = 0.0
    return f.hex()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _norm_digest(d: str) -> str:
    return d.strip().lower().removeprefix("sha256:")


# --------------------------------------------------------------------------- A_L
def project_logical_organism(org: A.Organism) -> Dict[str, Any]:
    """Validated, versioned logical projection A_L of an organism's executable genome."""
    if not isinstance(org, A.Organism):
        raise LCIDCanonicalizationError(f"[AST_TYPE] expected dnalang.ast.Organism, got {type(org).__name__}")
    diag = check(org)
    if not diag.ok():
        raise LCIDCanonicalizationError("[SEMA] " + "; ".join(diag.errors))

    genes = {g.name: g for g in org.genes}
    ops: List[Dict[str, Any]] = []
    cbit = 0
    max_q = -1
    for inst in org.genome:
        if not isinstance(inst, A.GeneInstance):
            raise LCIDCanonicalizationError(f"[AST_UNKNOWN_NODE] genome entry {type(inst).__name__}")
        gene = genes[inst.gene]
        env: Dict[str, TypedValue] = {p.name: eval_typed_expr(a, {}) for p, a in zip(gene.params, inst.args)}
        phys = [_int(q, "genome qubit") for q in inst.qubits]
        if len(set(phys)) != len(phys):
            raise LCIDCanonicalizationError(f"[QUBIT_ALIAS] instance of '{inst.gene}' maps two ports to one qubit {phys}")
        max_q = max([max_q, *phys])
        port = dict(zip(gene.ports, phys))

        for s in gene.body:
            if isinstance(s, A.Gate):
                name = s.op.lower()
                if name not in SUPPORTED_GATES:
                    raise LCIDCanonicalizationError(f"[GATE_UNSUPPORTED] '{s.op}'")
                params = []
                for a in s.args:
                    tv = eval_typed_expr(a, env)
                    if tv.dim == "duration":
                        raise LCIDCanonicalizationError(f"[GATE_PARAM_DIM] duration passed as angle to '{name}'")
                    params.append(exact_angle(tv.value))
                ops.append({"kind": "gate", "name": name, "params": params, "qubits": [port[q] for q in s.qubits]})
            elif isinstance(s, A.Wait):
                tv = eval_typed_expr(s.duration, env)
                ex = tv.exact if tv.exact is not None else coerce_exact_seconds(tv.value)
                if ex < 0:
                    raise LCIDCanonicalizationError(f"[WAIT_NEGATIVE] duration {ex}")
                ops.append({"duration_s": canonical_duration_str(ex), "kind": "wait",
                            "qubits": [port[q] for q in s.qubits]})
            elif isinstance(s, A.Echo):
                axis = s.pauli.upper()
                if axis not in ("X", "Y"):
                    raise LCIDCanonicalizationError(f"[ECHO_AXIS] unsupported echo axis '{s.pauli}'")
                ops.append({"axis": axis, "kind": "echo", "qubits": [port[q] for q in s.qubits]})
            elif isinstance(s, A.Measure):
                ops.append({"cbit": cbit, "kind": "measure", "qubits": [port[s.qubit]]})
                cbit += 1
            elif isinstance(s, A.Barrier):
                ops.append({"kind": "barrier", "qubits": [port[q] for q in s.qubits]})
            else:
                raise LCIDCanonicalizationError(f"[AST_UNKNOWN_NODE] statement type {type(s).__name__}")

    if not any(o["kind"] != "barrier" for o in ops):
        raise LCIDCanonicalizationError("[EMPTY_LOGICAL_GENOME] no executable circuit operations")
    return {"n_cbits": cbit, "n_qubits": max_q + 1, "ops": ops, "schema": LCID_SCHEMA}


def lcid_of(org: A.Organism) -> Tuple[str, bytes]:
    doc = project_logical_organism(org)
    data = rfc8785.dumps(doc)
    return sha256_hex(data), data


# --------------------------------------------------------------------------- DD parity
_PAULI_MUL = {  # (a, b) -> product a*b up to phase
    ("I", "I"): "I", ("I", "X"): "X", ("I", "Y"): "Y", ("I", "Z"): "Z",
    ("X", "I"): "X", ("X", "X"): "I", ("X", "Y"): "Z", ("X", "Z"): "Y",
    ("Y", "I"): "Y", ("Y", "X"): "Z", ("Y", "Y"): "I", ("Y", "Z"): "X",
    ("Z", "I"): "Z", ("Z", "X"): "Y", ("Z", "Y"): "X", ("Z", "Z"): "I",
}


@dataclass(frozen=True)
class DDQubitReport:
    qubit: int
    echo_count: int
    axes: Tuple[str, ...]
    even_parity: bool
    echo_product: str          # ideal product of the echo pulses alone, up to global phase
    interleaved_gates: int     # non-echo gates between first and last echo on this qubit


@dataclass(frozen=True)
class DDParityReport:
    ok: bool
    claim: str                 # what an ok=True result does and does not establish
    qubits: Tuple[DDQubitReport, ...]
    violations: Tuple[str, ...]


DD_CLAIM = ("SEQUENCE_INVARIANT_ONLY: even echo count and identity echo-Pauli product per qubit. "
            "Not an ideal-unitary proof when gates interleave the echoes; not a noise-suppression "
            "or hardware-efficacy claim.")


def analyze_dd_parity(doc: Mapping[str, Any]) -> DDParityReport:
    """Per-qubit echo parity + ideal echo-Pauli product over a logical projection."""
    per: Dict[int, Dict[str, Any]] = {}
    for idx, op in enumerate(doc["ops"]):
        for q in op["qubits"]:
            r = per.setdefault(q, {"axes": [], "first": None, "last": None, "gate_idx": []})
            if op["kind"] == "echo":
                r["axes"].append(op["axis"])
                r["first"] = idx if r["first"] is None else r["first"]
                r["last"] = idx
            elif op["kind"] == "gate":
                r["gate_idx"].append(idx)
    reports, violations = [], []
    for q in sorted(per):
        r = per[q]
        if not r["axes"]:
            continue
        prod = "I"
        for ax in r["axes"]:
            prod = _PAULI_MUL[(prod, ax)]
        inter = sum(1 for i in r["gate_idx"] if r["first"] < i < r["last"])
        even = len(r["axes"]) % 2 == 0
        reports.append(DDQubitReport(q, len(r["axes"]), tuple(r["axes"]), even, prod, inter))
        if not even:
            violations.append(f"[DD_ODD_PARITY] qubit {q}: {len(r['axes'])} echo pulses")
        elif prod != "I":
            violations.append(f"[DD_PRODUCT_NOT_IDENTITY] qubit {q}: echo product {prod} ({''.join(r['axes'])})")
    return DDParityReport(not violations, DD_CLAIM, tuple(reports), tuple(violations))


# --------------------------------------------------------------------------- LCID receipt
@dataclass(frozen=True)
class LCIDReceipt:
    verified: bool
    authority_granted: bool
    reason: str
    lcid: str
    expected_lcid: Optional[str]
    lcid_schema: str
    canonical_bytes_len: int
    source_sha256: Optional[str]           # identity of the source text, distinct from the LCID
    dd_policy: str                         # "enforced" | "disabled"
    dd_ok: Optional[bool]
    dd_violations: Tuple[str, ...]
    canonicalizer: str


def _canonicalizer_id() -> str:
    import importlib.metadata as md
    return f"rfc8785=={md.version('rfc8785')}"


def compute_and_verify_lcid(
    org: A.Organism,
    *,
    expected_lcid: Optional[str] = None,
    source_bytes: Optional[bytes] = None,
    enforce_dd_parity: bool = True,
) -> LCIDReceipt:
    """Validate, project and hash; compare against `expected_lcid` when given.

    Raises LCIDCanonicalizationError for invalid programs (no LCID is emitted for them).
    A DD-parity violation under the enforced policy yields verified=False.
    """
    doc = project_logical_organism(org)
    data = rfc8785.dumps(doc)
    lcid = sha256_hex(data)
    dd = analyze_dd_parity(doc)
    verified, reason = True, "LCID_COMPUTED"
    if expected_lcid is not None:
        verified = lcid == _norm_digest(expected_lcid)
        reason = "LCID_MATCH" if verified else "LCID_MISMATCH"
    if enforce_dd_parity and not dd.ok:
        verified, reason = False, "DD_PARITY_VIOLATION"
    return LCIDReceipt(
        verified=verified, authority_granted=False, reason=reason, lcid=lcid,
        expected_lcid=_norm_digest(expected_lcid) if expected_lcid is not None else None,
        lcid_schema=LCID_SCHEMA, canonical_bytes_len=len(data),
        source_sha256=sha256_hex(source_bytes) if source_bytes is not None else None,
        dd_policy="enforced" if enforce_dd_parity else "disabled",
        dd_ok=dd.ok, dd_violations=dd.violations, canonicalizer=_canonicalizer_id(),
    )


# --------------------------------------------------------------------------- PCID
@dataclass(frozen=True)
class CalibrationSnapshot:
    sha256: str            # digest of the exact calibration/properties document used
    captured_at: str       # ISO-8601 UTC, e.g. 2026-12-01T17:25:00Z


@dataclass(frozen=True)
class PCIDLoweringReceipt:
    verified: bool
    authority_granted: bool
    reason: str
    lcid: str
    pcid: str
    expected_pcid: Optional[str]
    pcid_schema: str
    provenance_tier: str                    # SIMULATED | HARDWARE_TARGET (never "attested")
    backend_name: str
    qasm3_sha256: str
    circuit_ir_sha256: str
    submission_payload_sha256: Optional[str]
    manifest: Dict[str, Any] = field(default_factory=dict)


def is_simulated_backend(name: str) -> bool:
    b = name.strip().lower()
    return b in _SIMULATED_BACKENDS_EXACT or b.startswith(_SIMULATED_BACKEND_PREFIXES)


def _validate_layout(layout: Optional[Sequence[int]], n_qubits: int) -> List[int]:
    if layout is None:
        return list(range(n_qubits))
    out = [_int(q, "layout qubit") for q in layout]
    if len(out) != n_qubits:
        raise PCIDVerificationError(f"[LAYOUT_ARITY] {n_qubits} logical qubits, layout has {len(out)}")
    if len(set(out)) != len(out):
        raise PCIDVerificationError(f"[LAYOUT_DUPLICATE] {out}")
    return out


def _validate_calibration(cal: Optional[CalibrationSnapshot], hardware: bool) -> Optional[Dict[str, str]]:
    if cal is None:
        if hardware:
            raise PCIDVerificationError("[CALIBRATION_REQUIRED] hardware targets require a calibration snapshot digest")
        return None
    sha = _norm_digest(cal.sha256)
    if not _HEX64.match(sha):
        raise PCIDVerificationError("[CALIBRATION_DIGEST] calibration sha256 must be 64 hex chars")
    if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$", cal.captured_at):
        raise PCIDVerificationError("[CALIBRATION_TIMESTAMP] captured_at must be ISO-8601 UTC with 'Z'")
    datetime.strptime(cal.captured_at[:19], "%Y-%m-%dT%H:%M:%S")
    return {"captured_at": cal.captured_at, "sha256": sha}


def circuit_interaction(circ: Circuit) -> List[List[int]]:
    """The logical two-qubit interaction graph of `circ`, as `placement` normalises it: sorted unique [a, b], a < b."""
    return [list(e) for e in sorted({(min(o.qubits), max(o.qubits)) for o in circ.ops if o.name in TWO_Q})]


def circuit_gates(circ: Circuit) -> List[str]:
    """Sorted gate names `circ` uses (measure, delay and barrier are not gates)."""
    return sorted({o.name for o in circ.ops if o.name not in ("measure", "delay", "barrier")})


def _placement_claims(decision: Any) -> Tuple[Dict[str, Any], List[int]]:
    """Type and invariant checks on a decision document that hold for every decision `select_placement` can emit.

    A recomputed `decision_id` proves only that the document is consistent with itself. These checks reject the
    claims an honest selector never makes (unknown strategy, `experimental: false`, a validated strategy, a
    missing capability digest, a selection that is not its own top-ranked layout) and malformed nested types,
    so they fail as `PCIDVerificationError` instead of escaping as `AttributeError`."""
    from .placement import SCHEMA as PLACEMENT_SCHEMA
    from .placement import STRATEGIES, digest

    if not isinstance(decision, Mapping) or decision.get("schema") != PLACEMENT_SCHEMA:
        raise PCIDVerificationError(f"[PLACEMENT_SCHEMA] expected a {PLACEMENT_SCHEMA} decision document")
    did = decision.get("decision_id")
    body = {k: v for k, v in decision.items() if k != "decision_id"}
    try:
        ok = isinstance(did, str) and bool(_HEX64.match(did)) and digest(body) == did
    except Exception as exc:                     # noqa: BLE001 - an undigestable document is not intact
        raise PCIDVerificationError(f"[PLACEMENT_INTEGRITY] decision document cannot be digested: {exc}") from exc
    if not ok:
        raise PCIDVerificationError("[PLACEMENT_INTEGRITY] decision_id does not match the decision document")
    if decision.get("authority_granted") is not False:
        raise PCIDVerificationError("[PLACEMENT_AUTHORITY] a placement decision never grants authority")
    dec, inputs = decision.get("decision"), decision.get("inputs")
    if not isinstance(dec, Mapping) or not isinstance(inputs, Mapping):
        raise PCIDVerificationError("[PLACEMENT_MALFORMED] 'decision' and 'inputs' must be objects")
    selected = dec.get("selected")
    if dec.get("status") != "SELECTED" or not isinstance(selected, list):
        raise PCIDVerificationError(f"[PLACEMENT_NOT_SELECTED] decision status {dec.get('status')!r}: "
                                    f"{dec.get('reason')!r}; an abstention cannot be bound")
    if decision.get("strategy") not in STRATEGIES or dec.get("strategy") != decision.get("strategy"):
        raise PCIDVerificationError(f"[PLACEMENT_STRATEGY_UNKNOWN] {decision.get('strategy')!r} is not one of "
                                    f"{STRATEGIES}")
    if (decision.get("experimental") is not True or decision.get("strategy_validated") is not False
            or decision.get("validated_for_production") is not False):
        raise PCIDVerificationError("[PLACEMENT_FALSE_CLAIM] every placement decision is experimental and "
                                    "unvalidated; this document claims otherwise")
    cap = inputs.get("capability_sha256")
    if not isinstance(cap, str) or not _HEX64.match(cap):
        raise PCIDVerificationError("[PLACEMENT_CAPABILITY_OMITTED] the decision does not name the capability "
                                    "document it was made against")
    chosen = [_int(q, "placement qubit") for q in selected]
    ranked = dec.get("ranked")
    if (not isinstance(ranked, list) or not ranked or not isinstance(ranked[0], Mapping)
            or ranked[0].get("layout") != chosen):
        raise PCIDVerificationError("[PLACEMENT_RANKING_INCONSISTENT] the selected layout is not the decision's "
                                    "top-ranked layout")
    for key in ("interaction", "required_gates"):
        if not isinstance(decision.get(key), list):
            raise PCIDVerificationError(f"[PLACEMENT_MALFORMED] '{key}' must be a list")
    if not all(isinstance(e, list) and len(e) == 2 and all(isinstance(q, int) and not isinstance(q, bool)
                                                           for q in e) for e in decision["interaction"]):
        raise PCIDVerificationError("[PLACEMENT_MALFORMED] 'interaction' must be a list of [int, int] edges")
    if not all(isinstance(g, str) for g in decision["required_gates"]):
        raise PCIDVerificationError("[PLACEMENT_MALFORMED] 'required_gates' must be a list of strings")
    return dict(decision), chosen


def _bind_placement(decision: Mapping[str, Any], layout: Optional[Sequence[int]], n_qubits: int,
                    backend_name: str, capability_sha256: Optional[str],
                    circ: Optional[Circuit] = None) -> Tuple[List[int], Dict[str, Any]]:
    """Check an experimental placement decision against this compilation; return (layout, placement block).

    With `circ`, the decision must have been made for this circuit: same interaction graph, and its required gate
    set (when it names one) equal to the gates the circuit uses."""
    from .placement import SCHEMA as PLACEMENT_SCHEMA

    doc, chosen = _placement_claims(decision)
    if doc.get("n_logical") != n_qubits:
        raise PCIDVerificationError(f"[PLACEMENT_ARITY] decision is for {doc.get('n_logical')} logical "
                                    f"qubits, circuit has {n_qubits}")
    if doc.get("backend") != backend_name:
        raise PCIDVerificationError(f"[PLACEMENT_BACKEND_MISMATCH] decision backend {doc.get('backend')!r} "
                                    f"!= {backend_name!r}")
    if capability_sha256 is not None and doc["inputs"]["capability_sha256"] != capability_sha256:
        raise PCIDVerificationError("[PLACEMENT_CAPABILITY_MISMATCH] decision was made against a different "
                                    "capability document")
    if circ is not None:
        if doc["interaction"] != circuit_interaction(circ):
            raise PCIDVerificationError(f"[PLACEMENT_CIRCUIT_MISMATCH] decision interaction {doc['interaction']} "
                                        f"!= circuit interaction {circuit_interaction(circ)}")
        if doc["required_gates"] and doc["required_gates"] != circuit_gates(circ):
            raise PCIDVerificationError(f"[PLACEMENT_GATES_MISMATCH] decision checked gates "
                                        f"{doc['required_gates']}, circuit uses {circuit_gates(circ)}")
    if layout is not None and [_int(q, "layout qubit") for q in layout] != chosen:
        raise PCIDVerificationError(f"[PLACEMENT_LAYOUT_MISMATCH] layout {list(layout)} != selected {chosen}")
    block = {"decision_id": doc["decision_id"], "experimental": True, "schema": PLACEMENT_SCHEMA,
             "strategy": doc["strategy"], "strategy_validated": False}
    return chosen, block


def check_hardware_constraints(capability: Mapping[str, Any], circ: Circuit, layout: Sequence[int]) -> List[str]:
    """Deterministic checks of a layout and gate set against a capability document the verifier trusts."""
    from .placement import Capability, PlacementError, check_layout

    try:
        cap = Capability(capability)
    except (PlacementError, KeyError, TypeError, ValueError) as exc:
        return [f"CAPABILITY_INVALID:{exc}"]
    lay = [int(q) for q in layout]
    out = check_layout(cap, [tuple(e) for e in circuit_interaction(circ)], circ.n_qubits, lay)
    out += [f"GATE_NOT_NATIVE:{g}" for g in circuit_gates(circ) if g not in cap.native_gates]
    return out


def verify_pcid_manifest(manifest: Mapping[str, Any]) -> Tuple[bool, str]:
    """Structural check of a PCID manifest by schema version; unknown versions fail closed."""
    schema = manifest.get("schema") if isinstance(manifest, Mapping) else None
    if schema not in SUPPORTED_PCID_SCHEMAS:
        return False, f"PCID_SCHEMA_UNSUPPORTED:{schema!r}"
    if manifest.get("lcid_schema") != LCID_SCHEMA:
        return False, "PCID_LCID_SCHEMA_UNSUPPORTED"
    if schema == PCID_SCHEMA:
        return (False, "PCID_V1_HAS_PLACEMENT") if "placement" in manifest else (True, "PCID_V1_OK")
    from .placement import SCHEMA as PLACEMENT_SCHEMA

    pl = manifest.get("placement")
    if (not isinstance(pl, Mapping) or set(pl) != {"decision_id", "experimental", "schema", "strategy",
                                                   "strategy_validated"}
            or not isinstance(pl.get("decision_id"), str) or not _HEX64.match(pl["decision_id"])
            or pl.get("schema") != PLACEMENT_SCHEMA or not isinstance(pl.get("experimental"), bool)
            or not isinstance(pl.get("strategy_validated"), bool) or not isinstance(pl.get("strategy"), str)):
        return False, "PCID_V2_PLACEMENT_INVALID"
    return True, "PCID_V2_OK"


def verify_pcid_placement(manifest: Mapping[str, Any], decision: Mapping[str, Any]) -> Tuple[bool, str]:
    """Offline audit: a v2 manifest is bound to exactly this intact placement decision and its layout."""
    ok, why = verify_pcid_manifest(manifest)
    if not ok:
        return False, why
    if manifest["schema"] != PCID_SCHEMA_V2:
        return False, "PCID_NOT_PLACEMENT_BOUND"
    try:
        chosen, block = _bind_placement(decision, manifest.get("layout"), len(manifest.get("layout") or []),
                                        (manifest.get("backend") or {}).get("name", ""),
                                        (manifest.get("backend") or {}).get("capability_sha256"))
    except (PCIDVerificationError, LCIDCanonicalizationError) as exc:
        return False, str(exc)
    except Exception as exc:                     # noqa: BLE001 - malformed input never escapes an audit
        return False, f"[PLACEMENT_MALFORMED] {type(exc).__name__}: {exc}"
    if chosen != manifest.get("layout") or block != manifest["placement"]:
        return False, "PCID_PLACEMENT_BLOCK_MISMATCH"
    return True, "PCID_PLACEMENT_BOUND"


def lower_and_verify_pcid(
    org: A.Organism,
    *,
    backend_name: str = "aer_simulator",
    layout: Optional[Sequence[int]] = None,
    dt: Optional[Union[Fraction, Decimal, int, str]] = None,
    timing_policy: str = "exact",
    require_dt: bool = False,
    gene_barriers: bool = True,
    calibration: Optional[CalibrationSnapshot] = None,
    backend_capability_sha256: Optional[str] = None,
    native_gates: Optional[Sequence[str]] = None,
    submission_payload: Optional[bytes] = None,
    expected_lcid: Optional[str] = None,
    expected_pcid: Optional[str] = None,
    enforce_dd_parity: bool = True,
    placement_decision: Optional[Mapping[str, Any]] = None,
    placement_request: Optional[Mapping[str, Any]] = None,
    capability: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, PCIDLoweringReceipt]:
    """Lower to OpenQASM 3 and bind the artifact into a PCID manifest.

    With `placement_decision` (an intact, SELECTED `dnalang.placement` decision) the manifest is
    `pcid.v2` and records the decision id; the layout is the decision's selected layout, and an
    explicit `layout` must equal it. With `placement_request` (an opt-in mapping naming `strategy` and
    `decision_time`, plus optional `fresh` / `frozen` / `echo` evidence documents and `candidates`,
    `baseline`, `params`, `required_gates`) the decision is computed here by
    `dnalang.placement.select_placement` against the `capability` document — for example
    `strategy="hybrid_outlier_veto"` — and bound exactly like `placement_decision`; the request never
    reads the clock, so `decision_time` is required. Without either, the manifest is `pcid.v1`,
    byte-for-byte as before.

    Fails closed on: LCID mismatch, DD violation (when enforced), missing calibration for a
    hardware target, gates outside `native_gates`, and any census mismatch between the IR
    and the emitted QASM (dropped measurement, injected 2Q op, delay count drift).
    Compilation evidence only; never execution authority.
    """
    from . import __version__ as dnalang_version

    lr = compute_and_verify_lcid(org, expected_lcid=expected_lcid, enforce_dd_parity=enforce_dd_parity)
    if not lr.verified:
        raise PCIDVerificationError(f"[LCID_NOT_VERIFIED] {lr.reason}: {lr.lcid} {list(lr.dd_violations)}")
    if isinstance(dt, float):
        raise PCIDVerificationError("[DT_FLOAT] pass dt as an exact Fraction/Decimal/str, not float")

    hardware = not is_simulated_backend(backend_name)
    cal = _validate_calibration(calibration, hardware)
    cap = _norm_digest(backend_capability_sha256) if backend_capability_sha256 else None
    if cap is not None and not _HEX64.match(cap):
        raise PCIDVerificationError("[CAPABILITY_DIGEST] must be 64 hex chars")

    if capability is not None:
        from .placement import digest as _cap_digest

        cap_doc_sha = _cap_digest(capability)
        if cap is not None and cap != cap_doc_sha:
            raise PCIDVerificationError("[CAPABILITY_DIGEST] backend_capability_sha256 is not the digest of the "
                                        "capability document")
        cap = cap_doc_sha
    circ: Circuit = lower(org, gene_barriers=gene_barriers)
    if placement_decision is not None and placement_request is not None:
        raise PCIDVerificationError("[PLACEMENT_BOTH] pass placement_decision or placement_request, not both")
    if placement_request is not None:
        from . import placement as _P

        if capability is None:
            raise PCIDVerificationError("[PLACEMENT_REQUEST_NEEDS_CAPABILITY] a placement request needs the "
                                        "capability document")
        req = dict(placement_request)
        for key in ("strategy", "decision_time"):
            if not isinstance(req.get(key), str):
                raise PCIDVerificationError(f"[PLACEMENT_REQUEST] {key!r} must be a string in the request")
        frozen_doc = req.get("frozen")
        frozen_pin = req.get("frozen_sha256")
        if frozen_doc is not None and frozen_pin is None:
            frozen_pin = _P.digest(frozen_doc)
        try:
            placement_decision = _P.select_placement(
                capability=capability, interaction=circuit_interaction(circ), n_logical=circ.n_qubits,
                strategy=req["strategy"], decision_time=req["decision_time"],
                candidates=req.get("candidates"),
                required_gates=req.get("required_gates") or circuit_gates(circ),
                fresh=req.get("fresh"), frozen=frozen_doc, frozen_sha256=frozen_pin,
                echo=req.get("echo"), baseline=req.get("baseline"), params=req.get("params"), enable=True)
        except _P.PlacementError as exc:
            raise PCIDVerificationError(f"[PLACEMENT_REQUEST] {exc}") from exc
    placement_block: Optional[Dict[str, Any]] = None
    if placement_decision is not None:
        layout, placement_block = _bind_placement(placement_decision, layout, circ.n_qubits,
                                                  backend_name.strip(), cap, circ)
    phys_layout = _validate_layout(layout, circ.n_qubits)
    if capability is not None:
        violations = check_hardware_constraints(capability, circ, phys_layout)
        if violations:
            raise PCIDVerificationError(f"[HARDWARE_CONSTRAINT] {violations}")

    used = sorted({o.name for o in circ.ops if o.name not in ("measure", "delay", "barrier")})
    if native_gates is not None:
        native = sorted({g.lower() for g in native_gates})
        missing = [g for g in used if g not in native]
        if missing:
            raise PCIDVerificationError(f"[UNSUPPORTED_TARGET_INSTRUCTION] {missing} not in native set {native}")
    else:
        native = None

    quantized: List[Dict[str, Any]] = []
    dt_str: Optional[str] = None
    if dt is not None or require_dt:
        rep = circ.resolve_timing(dt, policy=timing_policy)
        dt_str = canonical_duration_str(rep.dt_s)
        quantized = [{"adjustment_s": canonical_duration_str(r.adjustment_s), "op_index": r.op_index,
                      "requested_s": canonical_duration_str(r.requested_duration_s), "ticks": r.ticks}
                     for r in rep.records]

    qasm = circ.to_qasm3(dt, timing_policy=timing_policy, require_dt=require_dt)
    exp_meas = circ.count("measure")
    exp_2q = sum(1 for o in circ.ops if o.name in TWO_Q)
    if len(_QASM3_MEASURE_RE.findall(qasm)) != exp_meas:
        raise PCIDVerificationError("[CENSUS_MEASURE] emitted QASM measurement count differs from IR")
    if len(_QASM3_TWOQ_RE.findall(qasm)) != exp_2q:
        raise PCIDVerificationError("[CENSUS_2Q] emitted QASM two-qubit count differs from IR")
    if len(_QASM3_DELAY_RE.findall(qasm)) != circ.count("delay"):
        raise PCIDVerificationError("[CENSUS_DELAY] emitted QASM delay count differs from IR")

    measure_map = [[phys_layout[o.qubits[0]], o.cbit] for o in circ.ops if o.name == "measure"]
    qasm_sha = sha256_hex(qasm.encode("utf-8"))
    tier = "HARDWARE_TARGET" if hardware else "SIMULATED"
    manifest: Dict[str, Any] = {
        "backend": {"capability_sha256": cap, "name": backend_name.strip(), "native_gates": native},
        "calibration": cal,
        "compiler": {"name": "dnalang", "passes": ["lower"] + (["gene_barriers"] if gene_barriers else []),
                     "version": dnalang_version},
        "artifacts": {"circuit_ir_sha256": circ.sha256(), "qasm3_sha256": qasm_sha,
                      "submission_payload_sha256": sha256_hex(submission_payload) if submission_payload else None},
        "lcid": lr.lcid,
        "lcid_schema": LCID_SCHEMA,
        "layout": phys_layout,
        "measure_map": measure_map,
        "provenance_tier": tier,
        "schema": PCID_SCHEMA,
        "timing": {"dt_s": dt_str, "policy": timing_policy, "quantized_delays": quantized},
    }
    if placement_block is not None:
        manifest["placement"] = placement_block
        manifest["schema"] = PCID_SCHEMA_V2
    pcid = sha256_hex(rfc8785.dumps(manifest))
    verified, reason = True, "PCID_COMPUTED"
    if expected_pcid is not None:
        verified = pcid == _norm_digest(expected_pcid)
        reason = "PCID_MATCH" if verified else "PCID_MISMATCH"
    return qasm, PCIDLoweringReceipt(
        verified=verified, authority_granted=False, reason=reason, lcid=lr.lcid, pcid=pcid,
        expected_pcid=_norm_digest(expected_pcid) if expected_pcid is not None else None,
        pcid_schema=manifest["schema"], provenance_tier=tier, backend_name=backend_name.strip(),
        qasm3_sha256=qasm_sha, circuit_ir_sha256=manifest["artifacts"]["circuit_ir_sha256"],
        submission_payload_sha256=manifest["artifacts"]["submission_payload_sha256"], manifest=manifest,
    )


def verify_pcid_artifact(receipt: PCIDLoweringReceipt, qasm_text: str) -> bool:
    """Offline check: the stored artifact matches the receipt and the receipt matches its PCID.

    Fails closed on an unsupported or malformed manifest schema (see `verify_pcid_manifest`)."""
    ok, _ = verify_pcid_manifest(receipt.manifest)
    if not ok or receipt.pcid_schema != receipt.manifest.get("schema"):
        return False
    if sha256_hex(qasm_text.encode("utf-8")) != receipt.qasm3_sha256:
        return False
    if receipt.manifest.get("artifacts", {}).get("qasm3_sha256") != receipt.qasm3_sha256:
        return False
    return sha256_hex(rfc8785.dumps(receipt.manifest)) == receipt.pcid
