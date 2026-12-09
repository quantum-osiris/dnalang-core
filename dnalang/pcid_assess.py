"""Graded verification of PCID evidence (S117 WP-04). The levels say exactly what a check has established.

A valid RFC 8785 digest proves that a manifest is consistent with one particular preimage. It does **not**
prove authenticity, trusted origin, hardware eligibility, current calibration, a valid ranking, authorization
or the physical placement that actually ran. `assess_pcid` therefore reports separate levels, each of which
needs evidence the previous ones do not have:

| level | what it adds | needs |
|---|---|---|
| `STRUCTURALLY_VALID` | known schema, well-typed fields | the manifest |
| `DIGEST_VERIFIED` | the PCID is the digest of the manifest; the artifact is the one the manifest names | the PCID and the emitted text |
| `PLACEMENT_BOUND` | (v2) the manifest names an intact decision made for this circuit, whose claims an honest selector could make | the decision and the circuit (or the emitted text) |
| `DECISION_REPLAYED` | (v2) recomputing the decision from trusted inputs under the policy parameters gives the same document | the trusted capability and evidence documents |
| `HARDWARE_CONSTRAINTS_VERIFIED` | the layout and gates satisfy the trusted capability; calibration was fresh at a trusted time | the trusted capability, a trusted time |
| `EXECUTION_AUTHORIZED` | never granted here | an execution grant evaluated by governance (SYS-021); an experimental placement cannot satisfy it |

`DIGEST_VERIFIED` is reported with `anchored`. That is true only when the PCID equals a value the verifier
obtained independently (`trusted_pcid`, for example from a ledger entry). Without an anchor, an attacker who
replaces the manifest and its expected PCID together passes this level, so the level alone proves nothing
about origin.

Placement levels are `NOT_APPLICABLE` for `pcid.v1`. `highest` is the last level reached with every earlier level
either passed or not applicable. No input to this function can produce `EXECUTION_AUTHORIZED`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Tuple

import rfc8785

from .lcid import (
    _HEX64,
    PCID_SCHEMA_V2,
    LCIDCanonicalizationError,
    PCIDLoweringReceipt,
    PCIDVerificationError,
    _bind_placement,
    check_hardware_constraints,
    circuit_gates,
    circuit_interaction,
    sha256_hex,
    verify_pcid_manifest,
)
from .qc_ir import Circuit

LEVELS: Tuple[str, ...] = ("STRUCTURALLY_VALID", "DIGEST_VERIFIED", "PLACEMENT_BOUND", "DECISION_REPLAYED",
                           "HARDWARE_CONSTRAINTS_VERIFIED", "EXECUTION_AUTHORIZED")
PASS, FAIL, NA, NOT_EVALUATED, NOT_GRANTED = "PASS", "FAIL", "NOT_APPLICABLE", "NOT_EVALUATED", "NOT_GRANTED"


@dataclass
class PCIDAssessment:
    levels: Dict[str, Dict[str, str]] = field(default_factory=dict)
    highest: Optional[str] = None
    anchored: bool = False
    authority_granted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"levels": self.levels, "highest": self.highest, "anchored": self.anchored,
                "authority_granted": False}

    def passed(self, level: str) -> bool:
        return self.levels.get(level, {}).get("status") == PASS


class _Circuitish:
    """Interaction and gates read back from emitted OpenQASM 3 (logical indices) when no IR is supplied."""

    def __init__(self, n_qubits: int, ops: List[Tuple[str, Tuple[int, ...]]]):
        self.n_qubits = n_qubits
        self.ops = [type("O", (), {"name": n, "qubits": q})() for n, q in ops]


_HEADER = ("OPENQASM 3.0;", 'include "stdgates.inc";')
_QREG = re.compile(r"^qubit\[(\d+)\] q;$")
_CREG = re.compile(r"^bit\[(\d+)\] c;$")
_OPERANDS = r"(q\[\d+\](?:, q\[\d+\])*)"
_GATE = re.compile(r"^([a-z]+)(?:\(([^()]*)\))? " + _OPERANDS + ";$")
_MEASURE = re.compile(r"^c\[\d+\] = measure q\[(\d+)\];$")
_BARRIER = re.compile(r"^barrier " + _OPERANDS + ";$")
_DELAY = re.compile(r"^delay\[[0-9.]+(?:ns|dt)\] q\[(\d+)\];$")


def _circuit_from_text(qasm_text: str) -> Any:
    """Read gates and qubits from text in the exact canonical form `Circuit.to_qasm3` emits.

    The artifact's bytes are bound by its digest, so any line outside that form (a different spelling, a
    modifier, control flow, an unknown gate) means the artifact is not canonical emitter output: fail closed."""
    from .lcid import SUPPORTED_GATES

    lines = qasm_text.split("\n")
    if lines[-1] != "" or tuple(lines[:2]) != _HEADER:
        raise ValueError("NOT_CANONICAL_HEADER")
    mq, mc = _QREG.match(lines[2] if len(lines) > 2 else ""), _CREG.match(lines[3] if len(lines) > 3 else "")
    if not mq or not mc:
        raise ValueError("NOT_CANONICAL_DECLARATIONS")
    nq = int(mq.group(1))
    ops: List[Tuple[str, Tuple[int, ...]]] = []
    for i, ln in enumerate(lines[4:-1], start=5):
        if m := _MEASURE.match(ln):
            ops.append(("measure", (int(m.group(1)),)))
        elif m := _BARRIER.match(ln):
            ops.append(("barrier", tuple(int(x) for x in re.findall(r"\d+", m.group(1)))))
        elif m := _DELAY.match(ln):
            ops.append(("delay", (int(m.group(1)),)))
        elif (m := _GATE.match(ln)) and m.group(1) in SUPPORTED_GATES:
            qs = tuple(int(x) for x in re.findall(r"\d+", m.group(3)))
            ops.append((m.group(1), qs))
        else:
            raise ValueError(f"NOT_CANONICAL_LINE_{i}")
        if any(q >= nq for q in ops[-1][1]):
            raise ValueError(f"QUBIT_OUT_OF_DECLARED_RANGE_LINE_{i}")
    return _Circuitish(nq, ops)


def _bad(circ: Any) -> bool:
    return isinstance(circ, str) and (circ == "MISMATCH" or circ.startswith("UNREADABLE"))


def _utc(s: Any) -> Optional[datetime]:
    if not isinstance(s, str) or not s.endswith("Z"):
        return None
    try:
        return datetime.fromisoformat(s[:-1] + "+00:00")
    except ValueError:
        return None


def assess_pcid(
    manifest: Mapping[str, Any],
    *,
    pcid: Optional[str] = None,
    qasm_text: Optional[str] = None,
    circuit: Optional[Circuit] = None,
    decision: Optional[Mapping[str, Any]] = None,
    trusted_pcid: Optional[str] = None,
    capability: Optional[Mapping[str, Any]] = None,
    fresh: Optional[Mapping[str, Any]] = None,
    frozen: Optional[Mapping[str, Any]] = None,
    echo: Optional[Mapping[str, Any]] = None,
    policy_params: Optional[Mapping[str, Any]] = None,
    as_of: Optional[str] = None,
    max_calibration_age_s: Optional[int] = None,
) -> PCIDAssessment:
    """Grade a PCID manifest. Inputs named `trusted_*`, `capability`, `fresh`, `frozen`, `echo` and `as_of` must
    come from the verifier, never from the evidence being checked."""
    from . import placement as P

    out = PCIDAssessment()
    lv = out.levels

    def put(level: str, status: str, reason: str) -> None:
        lv[level] = {"status": status, "reason": reason}

    # STRUCTURALLY_VALID
    try:
        ok, why = verify_pcid_manifest(manifest)
        if ok and not (isinstance(manifest.get("layout"), list)
                       and all(isinstance(q, int) and not isinstance(q, bool) and q >= 0 for q in manifest["layout"])
                       and isinstance(manifest.get("backend"), Mapping)
                       and isinstance(manifest.get("artifacts"), Mapping)):
            ok, why = False, "PCID_FIELDS_MALFORMED"
    except Exception as exc:                     # noqa: BLE001 - malformed input never escapes
        ok, why = False, f"PCID_MALFORMED:{type(exc).__name__}"
    put("STRUCTURALLY_VALID", PASS if ok else FAIL, why)
    if not ok:
        return _finish(out)
    v2 = manifest["schema"] == PCID_SCHEMA_V2

    # DIGEST_VERIFIED
    digest = sha256_hex(rfc8785.dumps(manifest))
    if pcid is None or qasm_text is None:
        put("DIGEST_VERIFIED", NOT_EVALUATED, "needs the PCID and the emitted artifact text")
    elif digest != pcid.lower():
        put("DIGEST_VERIFIED", FAIL, "PCID_IS_NOT_THE_MANIFEST_DIGEST")
    elif sha256_hex(qasm_text.encode("utf-8")) != manifest["artifacts"].get("qasm3_sha256"):
        put("DIGEST_VERIFIED", FAIL, "ARTIFACT_IS_NOT_THE_ONE_THE_MANIFEST_NAMES")
    elif trusted_pcid is not None and trusted_pcid.lower() != digest:
        put("DIGEST_VERIFIED", FAIL, "PCID_DIFFERS_FROM_TRUSTED_ANCHOR")
    else:
        out.anchored = trusted_pcid is not None
        put("DIGEST_VERIFIED", PASS, "ANCHORED" if out.anchored else
            "CONSISTENT_ONLY: no independent anchor; a replaced manifest with a recomputed PCID would also pass")

    # the circuit this evidence is about
    circ: Any = None
    if circuit is not None:
        circ = circuit if circuit.sha256() == manifest["artifacts"].get("circuit_ir_sha256") else "MISMATCH"
    elif qasm_text is not None and lv["DIGEST_VERIFIED"]["status"] == PASS:
        try:
            circ = _circuit_from_text(qasm_text)
        except Exception as exc:                 # noqa: BLE001 - unreadable artifact, or openqasm3 missing
            circ = f"UNREADABLE:{exc}"

    # PLACEMENT_BOUND / DECISION_REPLAYED (v2 only)
    if not v2:
        put("PLACEMENT_BOUND", NA, "pcid.v1 has no placement decision")
        put("DECISION_REPLAYED", NA, "pcid.v1 has no placement decision")
    elif decision is None:
        put("PLACEMENT_BOUND", NOT_EVALUATED, "needs the placement decision document")
        put("DECISION_REPLAYED", NOT_EVALUATED, "needs the placement decision document")
    elif not hasattr(circ, "ops"):
        put("PLACEMENT_BOUND", FAIL if _bad(circ) else NOT_EVALUATED,
            "CIRCUIT_IS_NOT_THE_ONE_THE_MANIFEST_NAMES" if circ == "MISMATCH"
            else f"ARTIFACT_{circ}" if _bad(circ) else "needs the circuit or the verified artifact text")
        put("DECISION_REPLAYED", NOT_EVALUATED, "placement not bound")
    else:
        try:
            chosen, block = _bind_placement(decision, manifest["layout"], len(manifest["layout"]),
                                            str(manifest["backend"].get("name", "")),
                                            manifest["backend"].get("capability_sha256"), circ)
            bound = chosen == manifest["layout"] and block == manifest.get("placement")
            put("PLACEMENT_BOUND", PASS if bound else FAIL, "BOUND" if bound else "PLACEMENT_BLOCK_MISMATCH")
        except (PCIDVerificationError, LCIDCanonicalizationError) as exc:
            put("PLACEMENT_BOUND", FAIL, str(exc))
        except Exception as exc:                 # noqa: BLE001
            put("PLACEMENT_BOUND", FAIL, f"[PLACEMENT_MALFORMED] {type(exc).__name__}: {exc}")
        _replay(out, decision, capability, fresh, frozen, echo, policy_params, put, P)

    # HARDWARE_CONSTRAINTS_VERIFIED
    _hardware(out, manifest, decision if v2 else None, circ, capability, fresh, as_of, max_calibration_age_s, put, P)

    # EXECUTION_AUTHORIZED: never from evidence
    reason = "PCID evidence never authorizes execution; a SYS-021 execution grant is evaluated by governance"
    if v2:
        reason += "; an experimental placement decision cannot satisfy it"
    put("EXECUTION_AUTHORIZED", NOT_GRANTED, reason)
    return _finish(out)


def _replay(out: PCIDAssessment, decision: Mapping[str, Any], capability: Optional[Mapping[str, Any]],
            fresh: Any, frozen: Any, echo: Any, policy_params: Optional[Mapping[str, Any]], put: Any, P: Any) -> None:
    if out.levels["PLACEMENT_BOUND"]["status"] != PASS:
        put("DECISION_REPLAYED", NOT_EVALUATED, "placement not bound")
        return
    if capability is None:
        put("DECISION_REPLAYED", NOT_EVALUATED, "needs the trusted capability (and evidence) documents")
        return
    policy = {**P.DEFAULT_PARAMS, **(policy_params or {})}
    policy["weights"] = {**P.DEFAULT_PARAMS["weights"], **dict(policy.get("weights", {}))}
    if decision.get("params") != policy:
        put("DECISION_REPLAYED", FAIL, "PARAMS_NOT_POLICY: the decision used parameters other than the "
                                       "verifier's policy (for example a longer calibration age limit)")
        return
    try:
        ok, why = P.replay_placement(decision, capability=capability, fresh=fresh, frozen=frozen, echo=echo)
    except Exception as exc:                     # noqa: BLE001 - a decision that cannot be recomputed is not replayed
        ok, why = False, f"REPLAY_ERROR:{type(exc).__name__}: {exc}"
    put("DECISION_REPLAYED", PASS if ok else FAIL, why)


def _hardware(out: PCIDAssessment, manifest: Mapping[str, Any], decision: Optional[Mapping[str, Any]], circ: Any,
              capability: Optional[Mapping[str, Any]], fresh: Optional[Mapping[str, Any]], as_of: Optional[str],
              max_age: Optional[int], put: Any, P: Any) -> None:
    L = "HARDWARE_CONSTRAINTS_VERIFIED"
    if capability is None:
        put(L, NOT_EVALUATED, "needs the trusted capability document")
        return
    if not hasattr(circ, "ops"):
        put(L, FAIL if _bad(circ) else NOT_EVALUATED,
            f"CIRCUIT:{circ}" if _bad(circ) else "needs the circuit or the verified artifact text")
        return
    try:
        cap_sha = P.digest(capability)
    except Exception as exc:                     # noqa: BLE001
        put(L, FAIL, f"CAPABILITY_INVALID:{type(exc).__name__}")
        return
    named = manifest["backend"].get("capability_sha256")
    if named is None and isinstance(decision, Mapping) and isinstance(decision.get("inputs"), Mapping):
        named = decision["inputs"].get("capability_sha256")      # bound through the decision_id
    if not isinstance(named, str) or not _HEX64.match(named):
        put(L, FAIL, "CAPABILITY_DIGEST_OMITTED: the evidence does not name a capability document")
        return
    if named != cap_sha:
        put(L, FAIL, "CAPABILITY_DIGEST_MISMATCH: the evidence names a different capability document")
        return
    if capability.get("backend") != manifest["backend"].get("name"):
        put(L, FAIL, "BACKEND_MISMATCH")
        return
    violations = check_hardware_constraints(capability, circ, manifest["layout"])
    if violations:
        put(L, FAIL, f"VIOLATIONS:{violations}")
        return
    if manifest.get("provenance_tier") == "HARDWARE_TARGET" or decision is not None:
        now = _utc(as_of)
        if now is None:
            put(L, FAIL, "TRUSTED_TIME_REQUIRED: calibration freshness needs a verifier-supplied as_of (UTC, Z)")
            return
        limit = timedelta(seconds=int(max_age if max_age is not None else P.DEFAULT_PARAMS["max_fresh_age_s"]))
        skew = timedelta(seconds=int(P.DEFAULT_PARAMS["max_future_skew_s"]))
        stamps = []
        cal = manifest.get("calibration")
        if isinstance(cal, Mapping):
            stamps.append(("pcid calibration", cal.get("captured_at")))
        if decision is not None:
            stamps.append(("decision_time", decision.get("decision_time")))
            if fresh is not None:
                if P.digest(fresh) != (decision.get("inputs") or {}).get("fresh_calibration_sha256"):
                    put(L, FAIL, "CALIBRATION_SUBSTITUTED: the trusted calibration is not the one the decision used")
                    return
                stamps.append(("fresh calibration", fresh.get("captured_at")))
        if manifest.get("provenance_tier") == "HARDWARE_TARGET" and not isinstance(cal, Mapping):
            put(L, FAIL, "CALIBRATION_REQUIRED")
            return
        for label, stamp in stamps:
            t = _utc(stamp)
            if t is None:
                put(L, FAIL, f"TIMESTAMP_INVALID:{label}")
                return
            if t > now + skew:
                put(L, FAIL, f"TIMESTAMP_IN_FUTURE:{label}")
                return
            if now - t > limit:
                put(L, FAIL, f"STALE:{label} is {int((now - t).total_seconds())} s old at as_of")
                return
    put(L, PASS, "LAYOUT_COUPLED_GATES_NATIVE_CALIBRATION_FRESH")


def _finish(out: PCIDAssessment) -> PCIDAssessment:
    for level in LEVELS[:-1]:
        out.levels.setdefault(level, {"status": NOT_EVALUATED, "reason": "an earlier level failed"})
    out.levels.setdefault("EXECUTION_AUTHORIZED", {"status": NOT_GRANTED, "reason": "PCID evidence never "
                                                   "authorizes execution"})
    highest = None
    for level in LEVELS:
        st = out.levels[level]["status"]
        if st == PASS:
            highest = level
        elif st != NA:
            break
    out.highest = highest
    out.authority_granted = False
    return out


def assess_receipt(receipt: PCIDLoweringReceipt, qasm_text: str, **kw: Any) -> PCIDAssessment:
    """`assess_pcid` for a lowering receipt and its emitted text."""
    if receipt.pcid_schema != receipt.manifest.get("schema"):
        a = PCIDAssessment()
        a.levels["STRUCTURALLY_VALID"] = {"status": FAIL, "reason": "RECEIPT_SCHEMA_LABEL_MISMATCH"}
        return _finish(a)
    return assess_pcid(receipt.manifest, pcid=receipt.pcid, qasm_text=qasm_text, **kw)


__all__ = ["LEVELS", "PCIDAssessment", "assess_pcid", "assess_receipt", "circuit_gates", "circuit_interaction"]
