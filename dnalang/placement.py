"""Evidence-aware qubit placement for DNA-Lang lowering. EXPERIMENTAL and disabled by default.

Chooses a physical layout for a logical interaction graph and records why, in a canonical manifest that can be
replayed. Nothing here is wired into `lower_and_verify_pcid`; its default layout is unchanged. A caller who opts in
passes a selected layout to it explicitly.

Rules this module keeps:

* Hard constraints come first. Every candidate (enumerated, supplied, or proposed by a model) goes through
  `check_layout` against the backend capability contract. No strategy can score, rank or return a layout that fails
  them, and gates the backend does not support stop the whole placement.
* Evidence must be fresh enough for its strategy, or the strategy abstains. Times are compared with an explicit
  `decision_time`; the module never reads the clock, so a decision can be replayed byte for byte.
* A strategy that cannot separate its top candidate from the best candidate on a different set of physical qubits
  abstains instead of guessing. The echo strategy uses the binomial standard error of the measured returns; the
  calibration and topology strategies have no uncertainty estimate and abstain only on ties. Relabelings of the
  same qubits are ordered by score, then lexicographically.
* Every decision is compared with a baseline strategy and carries `authority_granted: false`. A placement is
  compilation evidence, never permission to run anything.

Strategies: `topology`, `fresh_calibration`, `frozen_calibration`, `echo`, `hybrid`, `hybrid_outlier_veto`.
The calibration score
reuses the a priori weights preregistered for OSIRIS-ECHO-FEZ-CONFIRM (two-qubit 16, readout 5, SX 20); they were not
fitted. `hybrid` (equal-weight mean of echo and fresh-calibration rank percentiles) is an untested design and is
marked `validated: false`. `hybrid_outlier_veto` is the regime-switching variant: it ranks by fresh macro
calibration unless a deterministic readout outlier screen (>`outlier_sigma` robust sigmas or >`outlier_abs`
absolute excursion, against the frozen snapshot when one is supplied, else against the peer median) fires, in
which case the calibration ranking is vetoed ("outlier-only pruning") and measured echo returns rank instead.
The screen thresholds live in `params`, so a replay under the verifier's policy recomputes the veto exactly.
None of these strategies is validated for production use; ECHO-FEZ-CONFIRM is one
processor and one protocol, and its six windows must not be reused to validate a ranker shaped by them.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import rfc8785

from .timing import CompilerContractError

SCHEMA = "osiris.dnalang.placement.v1"
CAPABILITY_SCHEMA = "osiris.dnalang.capability.v1"
CALIBRATION_SCHEMA = "osiris.dnalang.calibration.v1"
ECHO_SCHEMA = "osiris.dnalang.echo_evidence.v1"
ENABLE_ENV = "DNALANG_EXPERIMENTAL_PLACEMENT"
STRATEGIES = ("topology", "fresh_calibration", "frozen_calibration", "echo", "hybrid", "hybrid_outlier_veto")
DEFAULT_PARAMS: Dict[str, Any] = {
    "weights": {"readout": 5, "sx": 20, "two_qubit": 16},
    "max_fresh_age_s": 21600,
    "max_echo_age_s": 21600,
    "max_future_skew_s": 300,
    "z": 1.96,
    "min_score_margin": 1e-12,
    "max_candidates": 10000,
    "outlier_sigma": 3.0,
    "outlier_abs": 0.05,
}
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")

Layout = Tuple[int, ...]
Edge = Tuple[int, int]


class PlacementError(CompilerContractError):
    """Fail-closed placement contract violation (bad input, integrity failure, or feature disabled)."""


# --------------------------------------------------------------------------- input documents

def digest(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(rfc8785.dumps(doc)).hexdigest()


def _utc(s: str, label: str) -> datetime:
    if not isinstance(s, str) or not _UTC_RE.match(s):
        raise PlacementError(f"[TIMESTAMP] {label} must be ISO-8601 UTC ending in 'Z', got {s!r}")
    return datetime.fromisoformat(s[:-1]).replace(tzinfo=timezone.utc)


def _edge(a: int, b: int) -> Edge:
    return (a, b) if a <= b else (b, a)


def _check_schema(doc: Mapping[str, Any], schema: str) -> None:
    if doc.get("schema") != schema:
        raise PlacementError(f"[SCHEMA] expected {schema}, got {doc.get('schema')!r}")


def _finite_rate(x: Any, label: str) -> float:
    v = float(x)
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise PlacementError(f"[RATE_RANGE] {label} must be in [0, 1], got {x!r}")
    return v


class Capability:
    """Backend capability contract: qubit count, undirected coupling map, native gate set."""

    def __init__(self, doc: Mapping[str, Any]):
        _check_schema(doc, CAPABILITY_SCHEMA)
        self.doc = doc
        self.sha256 = digest(doc)
        self.backend = str(doc["backend"])
        self.n_qubits = int(doc["n_qubits"])
        self.native_gates = frozenset(str(g).lower() for g in doc["native_gates"])
        self.edges = frozenset(_edge(int(a), int(b)) for a, b in doc["coupling"])
        if any(a == b or not (0 <= a < self.n_qubits and 0 <= b < self.n_qubits) for a, b in self.edges):
            raise PlacementError("[COUPLING] coupling map has a self-loop or an out-of-range qubit")
        self.neighbours: Dict[int, List[int]] = {q: [] for q in range(self.n_qubits)}
        for a, b in sorted(self.edges):
            self.neighbours[a].append(b)
            self.neighbours[b].append(a)


class Calibration:
    def __init__(self, doc: Mapping[str, Any], cap: Capability):
        _check_schema(doc, CALIBRATION_SCHEMA)
        if doc.get("backend") != cap.backend:
            raise PlacementError(f"[BACKEND_MISMATCH] calibration is for {doc.get('backend')!r}, not {cap.backend!r}")
        self.doc = doc
        self.sha256 = digest(doc)
        self.captured_at = _utc(doc["captured_at"], "calibration captured_at")
        self.properties_updated_at = _utc(doc["properties_updated_at"], "calibration properties_updated_at")
        self.two_q = {_edge(int(a), int(b)): _finite_rate(e, "two_qubit_error") for a, b, e in doc["two_qubit_error"]}
        self.readout = {int(q): _finite_rate(e, "readout_error") for q, e in doc["readout_error"]}
        self.sx = {int(q): _finite_rate(e, "sx_error") for q, e in doc["sx_error"]}


class EchoEvidence:
    def __init__(self, doc: Mapping[str, Any], cap: Capability):
        _check_schema(doc, ECHO_SCHEMA)
        if doc.get("backend") != cap.backend:
            raise PlacementError(f"[BACKEND_MISMATCH] echo evidence is for {doc.get('backend')!r}, not {cap.backend!r}")
        self.doc = doc
        self.sha256 = digest(doc)
        self.measured_at = _utc(doc["measured_at"], "echo measured_at")
        self.shots = int(doc["shots"])
        if self.shots <= 0:
            raise PlacementError("[ECHO_SHOTS] shots must be positive")
        self.returns = {tuple(int(q) for q in lay): _finite_rate(p, "echo return") for lay, p in doc["returns"]}


# --------------------------------------------------------------------------- hard constraints

def check_layout(cap: Capability, interaction: Sequence[Edge], n_logical: int, layout: Sequence[int]) -> List[str]:
    """Deterministic hardware checks. Returns the violations; an empty list means the layout is admissible."""
    out: List[str] = []
    lay = [int(q) for q in layout]
    if len(lay) != n_logical:
        return [f"LAYOUT_ARITY:{len(lay)}!={n_logical}"]
    if len(set(lay)) != len(lay):
        out.append("LAYOUT_DUPLICATE")
    out += [f"QUBIT_OUT_OF_RANGE:{q}" for q in lay if not 0 <= q < cap.n_qubits]
    if out:
        return out
    for i, j in interaction:
        if _edge(lay[i], lay[j]) not in cap.edges:
            out.append(f"EDGE_NOT_COUPLED:{i}-{j}->{lay[i]}-{lay[j]}")
    return out


def _normalise_interaction(interaction: Iterable[Sequence[int]], n_logical: int) -> List[Edge]:
    edges = sorted({_edge(int(a), int(b)) for a, b in interaction})
    if any(a == b or not (0 <= a < n_logical and 0 <= b < n_logical) for a, b in edges):
        raise PlacementError("[INTERACTION] interaction graph has a self-loop or an out-of-range logical qubit")
    return edges


def enumerate_layouts(cap: Capability, interaction: Sequence[Edge], n_logical: int,
                      max_candidates: int) -> Tuple[List[Layout], bool]:
    """All injective maps whose interaction edges land on coupled pairs, in a fixed order; capped."""
    adj: Dict[int, List[int]] = {i: [] for i in range(n_logical)}
    for a, b in interaction:
        adj[a].append(b)
        adj[b].append(a)
    out: List[Layout] = []
    cur: List[int] = []

    def extend() -> bool:
        i = len(cur)
        if i == n_logical:
            out.append(tuple(cur))
            return len(out) >= max_candidates
        placed = [j for j in adj[i] if j < i]
        pool = cap.neighbours[cur[placed[0]]] if placed else range(cap.n_qubits)
        for q in sorted(pool):
            if q in cur or any(_edge(q, cur[j]) not in cap.edges for j in placed):
                continue
            cur.append(q)
            stop = extend()
            cur.pop()
            if stop:
                return True
        return False

    truncated = extend()
    return out, truncated


# --------------------------------------------------------------------------- scores

def _topology_score(cap: Capability, lay: Layout) -> float:
    inside = set(lay)
    return -float(sum(1 for q in lay for n in cap.neighbours[q] if n not in inside))


def _calibration_score(cal: Calibration, interaction: Sequence[Edge], lay: Layout,
                       weights: Mapping[str, Any]) -> Optional[float]:
    try:
        two = [cal.two_q[_edge(lay[i], lay[j])] for i, j in interaction]
        ro = [cal.readout[q] for q in lay]
        sx = [cal.sx[q] for q in lay]
    except KeyError:
        return None
    two_mean = sum(two) / len(two) if two else 0.0
    return -(weights["two_qubit"] * two_mean + weights["readout"] * sum(ro) / len(ro) + weights["sx"] * sum(sx) / len(sx))


def _echo_se(p: float, shots: int) -> float:
    q = min(max(p, 0.5 / shots), 1.0 - 0.5 / shots)
    return math.sqrt(q * (1.0 - q) / shots)


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _outlier_screen(fresh: Calibration, frozen: Optional[Calibration],
                    params: Mapping[str, Any]) -> Dict[str, Any]:
    """Deterministic intra-cycle readout outlier screen for `hybrid_outlier_veto`.

    An excursion trips when it exceeds `outlier_abs` (absolute rate) or `outlier_sigma` robust sigmas
    (1.4826 * MAD of the excursions). Against a frozen snapshot the excursion is |fresh - frozen| per qubit;
    without one it is the positive deviation from the peer median. Only the readout channel is screened (the
    TLS-spike channel seen in OSIRIS-ECHO-FEZ-CONFIRM Window 2). The thresholds live in `params`, so a replay
    under the verifier's policy recomputes this screen exactly."""
    sigma = float(params["outlier_sigma"])
    abs_thr = float(params["outlier_abs"])
    if frozen is not None:
        exc = {q: abs(v - frozen.readout[q]) for q, v in fresh.readout.items() if q in frozen.readout}
        method = "fresh_vs_frozen_readout"
    else:
        vals = [fresh.readout[q] for q in sorted(fresh.readout)]
        base = _median(vals) if vals else 0.0
        exc = {q: max(0.0, v - base) for q, v in fresh.readout.items()}
        method = "peer_readout_excursion"
    ev = list(exc.values())
    med = _median(ev) if ev else 0.0
    scale = 1.4826 * (_median([abs(v - med) for v in ev]) if ev else 0.0)
    outliers = sorted(q for q, e in exc.items() if e > abs_thr or (scale > 0.0 and e > sigma * scale))
    return {"triggered": bool(outliers), "method": method, "outliers": outliers, "n_screened": len(exc),
            "max_excursion": round(max(ev), 12) if ev else 0.0, "robust_scale": round(scale, 12)}


def _rank_percentiles(scores: Mapping[Layout, float]) -> Dict[Layout, float]:
    """Average-rank percentile in [0, 1], higher score -> higher percentile; ties share the mean rank."""
    order = sorted(scores, key=lambda k: (scores[k], k))
    n = len(order)
    out: Dict[Layout, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        pct = ((i + j) / 2.0) / (n - 1) if n > 1 else 1.0
        for k in range(i, j + 1):
            out[order[k]] = pct
        i = j + 1
    return out


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 2:
        return None
    keys = [(i,) for i in range(len(x))]
    rx = _rank_percentiles(dict(zip(keys, x)))
    ry = _rank_percentiles(dict(zip(keys, y)))
    a, b = [rx[k] for k in keys], [ry[k] for k in keys]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sab = sum((u - ma) * (v - mb) for u, v in zip(a, b))
    saa = sum((u - ma) ** 2 for u in a)
    sbb = sum((v - mb) ** 2 for v in b)
    return None if saa == 0 or sbb == 0 else sab / math.sqrt(saa * sbb)


# --------------------------------------------------------------------------- strategy evaluation

def _age_check(name: str, at: datetime, decision: datetime, max_age: Optional[float], skew: float) -> Optional[str]:
    age = (decision - at).total_seconds()
    if age < -skew:
        return f"{name}_FROM_FUTURE"
    if max_age is not None and age > max_age:
        return f"{name}_STALE"
    return None


def _evaluate(strategy: str, cands: Sequence[Layout], ctx: Dict[str, Any]) -> Dict[str, Any]:
    cap: Capability = ctx["cap"]
    inter: List[Edge] = ctx["interaction"]
    params = ctx["params"]
    decision: datetime = ctx["decision_time"]
    skew = float(params["max_future_skew_s"])
    scores: Dict[Layout, float] = {}
    se: Dict[Layout, float] = {}
    ineligible: Dict[Layout, str] = {}
    evidence: Dict[str, Any] = {}
    vetoed = False

    def abstain(reason: str) -> Dict[str, Any]:
        return {"strategy": strategy, "status": "ABSTAINED", "reason": reason, "selected": None,
                "ranked": [], "ineligible": [], "evidence": evidence, "confidence": None}

    if strategy == "topology":
        scores = {c: _topology_score(cap, c) for c in cands}
    elif strategy in ("fresh_calibration", "frozen_calibration", "hybrid"):
        key = "frozen" if strategy == "frozen_calibration" else "fresh"
        cal: Optional[Calibration] = ctx.get(key)
        if cal is None:
            return abstain(f"NO_{key.upper()}_CALIBRATION")
        age = (decision - cal.captured_at).total_seconds()
        evidence[f"{key}_calibration_age_s"] = age
        bad = _age_check("CALIBRATION", cal.captured_at, decision,
                         None if key == "frozen" else float(params["max_fresh_age_s"]), skew)
        if bad is None and (cal.properties_updated_at - cal.captured_at).total_seconds() > skew:
            bad = "CALIBRATION_PROPERTIES_AFTER_CAPTURE"
        if bad:
            return abstain(bad)
        for c in cands:
            s = _calibration_score(cal, inter, c, params["weights"])
            if s is None:
                ineligible[c] = "MISSING_CALIBRATION"
            else:
                scores[c] = s
    if strategy == "hybrid_outlier_veto":
        fresh_cal: Optional[Calibration] = ctx.get("fresh")
        if fresh_cal is None:
            return abstain("NO_FRESH_CALIBRATION")
        evidence["fresh_calibration_age_s"] = (decision - fresh_cal.captured_at).total_seconds()
        bad = _age_check("CALIBRATION", fresh_cal.captured_at, decision, float(params["max_fresh_age_s"]), skew)
        if bad is None and (fresh_cal.properties_updated_at - fresh_cal.captured_at).total_seconds() > skew:
            bad = "CALIBRATION_PROPERTIES_AFTER_CAPTURE"
        if bad:
            return abstain(bad)
        veto = _outlier_screen(fresh_cal, ctx.get("frozen"), params)
        evidence["veto"] = veto
        if not veto["triggered"]:
            for c in cands:
                s = _calibration_score(fresh_cal, inter, c, params["weights"])
                if s is None:
                    ineligible[c] = "MISSING_CALIBRATION"
                else:
                    scores[c] = s
        else:
            vetoed = True
            echo_v: Optional[EchoEvidence] = ctx.get("echo")
            if echo_v is None:
                return abstain("NO_ECHO_EVIDENCE")
            evidence["echo_age_s"] = (decision - echo_v.measured_at).total_seconds()
            bad = _age_check("ECHO", echo_v.measured_at, decision, float(params["max_echo_age_s"]), skew)
            if bad:
                return abstain(bad)
            for c in cands:
                if c in echo_v.returns:
                    scores[c] = echo_v.returns[c]
                    se[c] = _echo_se(echo_v.returns[c], echo_v.shots)
                else:
                    ineligible[c] = "NO_ECHO_MEASUREMENT"
    if strategy in ("echo", "hybrid"):
        echo: Optional[EchoEvidence] = ctx.get("echo")
        if echo is None:
            return abstain("NO_ECHO_EVIDENCE")
        evidence["echo_age_s"] = (decision - echo.measured_at).total_seconds()
        bad = _age_check("ECHO", echo.measured_at, decision, float(params["max_echo_age_s"]), skew)
        if bad:
            return abstain(bad)
        echo_scores = {c: echo.returns[c] for c in cands if c in echo.returns}
        for c in cands:
            if c not in echo.returns and c not in ineligible:
                ineligible[c] = "NO_ECHO_MEASUREMENT"
        if strategy == "echo":
            scores = echo_scores
            se = {c: _echo_se(p, echo.shots) for c, p in scores.items()}
        else:
            both = [c for c in cands if c in scores and c in echo_scores]
            for c in list(scores):
                if c not in echo_scores:
                    scores.pop(c)
            if len(both) < 2:
                return abstain("HYBRID_NEEDS_TWO_JOINTLY_ELIGIBLE")
            pe = _rank_percentiles({c: echo_scores[c] for c in both})
            pc = _rank_percentiles({c: scores[c] for c in both})
            scores = {c: (pe[c] + pc[c]) / 2.0 for c in both}

    ranked = sorted(scores, key=lambda c: (-scores[c], c))
    binomial = strategy == "echo" or vetoed
    result: Dict[str, Any] = {
        "strategy": strategy,
        "ranked": [{"layout": list(c), "score": round(scores[c], 12),
                    **({"se": round(se[c], 12)} if c in se else {})} for c in ranked],
        "ineligible": [{"layout": list(c), "reason": r} for c, r in sorted(ineligible.items())],
        "evidence": evidence,
        "confidence": "BINOMIAL_SE" if binomial else "UNQUANTIFIED",
    }
    if not ranked:
        return {**result, "status": "ABSTAINED", "reason": "NO_ELIGIBLE_CANDIDATES", "selected": None}
    if len(ranked) == 1:
        return {**result, "status": "SELECTED", "reason": "SOLE_ELIGIBLE_CANDIDATE", "selected": list(ranked[0])}
    # Relabelings of the same physical qubits are not rival placements: they are ordered by score, then
    # lexicographically. Abstention compares the top candidate with the best one on a different qubit set.
    top = ranked[0]
    rival = next((c for c in ranked[1:] if frozenset(c) != frozenset(top)), None)
    result["same_qubit_set_alternatives"] = sum(1 for c in ranked[1:] if frozenset(c) == frozenset(top))
    if rival is None:
        return {**result, "status": "SELECTED", "reason": "NO_RIVAL_QUBIT_SET", "selected": list(top)}
    gap = scores[top] - scores[rival]
    result["rival"] = list(rival)
    result["top_gap"] = round(gap, 12)
    if binomial:
        need = float(params["z"]) * math.sqrt(se[top] ** 2 + se[rival] ** 2)
        result["required_gap"] = round(need, 12)
        if gap <= need:
            return {**result, "status": "ABSTAINED", "reason": "TOP_NOT_SEPARATED", "selected": None}
    elif gap <= float(params["min_score_margin"]):
        return {**result, "status": "ABSTAINED", "reason": "TOP_TIED", "selected": None}
    return {**result, "status": "SELECTED", "reason": "TOP_SEPARATED", "selected": list(top)}


def _rank_of(decision: Mapping[str, Any], layout: Optional[Sequence[int]]) -> Optional[int]:
    if layout is None:
        return None
    for i, row in enumerate(decision["ranked"]):
        if row["layout"] == list(layout):
            return i + 1
    return None


# --------------------------------------------------------------------------- public entry points

def _enabled(enable: bool) -> None:
    if not (enable or os.environ.get(ENABLE_ENV) == "1"):
        raise PlacementError(f"[EXPERIMENTAL_DISABLED] evidence-aware placement is off; pass enable=True or set "
                             f"{ENABLE_ENV}=1")


def select_placement(*, capability: Mapping[str, Any], interaction: Iterable[Sequence[int]], n_logical: int,
                     strategy: str, decision_time: str, candidates: Optional[Sequence[Sequence[int]]] = None,
                     required_gates: Sequence[str] = (), fresh: Optional[Mapping[str, Any]] = None,
                     frozen: Optional[Mapping[str, Any]] = None, frozen_sha256: Optional[str] = None,
                     echo: Optional[Mapping[str, Any]] = None, baseline: Optional[str] = None,
                     params: Optional[Mapping[str, Any]] = None, enable: bool = False) -> Dict[str, Any]:
    """Rank admissible layouts under `strategy`, compare with `baseline`, and return a canonical manifest.

    The manifest's `decision_id` is the SHA-256 of its RFC 8785 bytes without that field.
    """
    _enabled(enable)
    if strategy not in STRATEGIES:
        raise PlacementError(f"[STRATEGY] unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    cap = Capability(capability)
    p = {**DEFAULT_PARAMS, **(params or {})}
    p["weights"] = {**DEFAULT_PARAMS["weights"], **dict(p["weights"])}
    inter = _normalise_interaction(interaction, int(n_logical))
    unsupported = sorted({g.lower() for g in required_gates} - cap.native_gates)
    if unsupported:
        raise PlacementError(f"[UNSUPPORTED_TARGET_INSTRUCTION] {unsupported} not in native set {sorted(cap.native_gates)}")
    when = _utc(decision_time, "decision_time")
    fresh_cal = Calibration(fresh, cap) if fresh is not None else None
    frozen_cal = None
    if frozen is not None:
        frozen_cal = Calibration(frozen, cap)
        if frozen_sha256 is None or frozen_cal.sha256 != frozen_sha256.lower():
            raise PlacementError("[FROZEN_PIN_MISMATCH] frozen calibration must be pinned by its sha256 digest")
    echo_ev = EchoEvidence(echo, cap) if echo is not None else None
    base = baseline or ("fresh_calibration" if fresh_cal is not None and strategy != "fresh_calibration" else "topology")
    if base not in STRATEGIES:
        raise PlacementError(f"[STRATEGY] unknown baseline {base!r}")

    rejected: List[Dict[str, Any]] = []
    if candidates is None:
        cands, truncated = enumerate_layouts(cap, inter, int(n_logical), int(p["max_candidates"]))
        source = "enumerated"
    else:
        cands, truncated, source = [], False, "supplied"
        for c in candidates:
            lay = tuple(int(q) for q in c)
            violations = check_layout(cap, inter, int(n_logical), lay)
            if violations:
                rejected.append({"layout": list(lay), "violations": violations})
            elif lay not in cands:
                cands.append(lay)
        cands.sort()
    ctx = {"cap": cap, "interaction": inter, "params": p, "decision_time": when,
           "fresh": fresh_cal, "frozen": frozen_cal, "echo": echo_ev}
    decision = _evaluate(strategy, cands, ctx)
    base_dec = decision if base == strategy else _evaluate(base, cands, ctx)
    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "experimental": True,
        "authority_granted": False,
        "validated_for_production": False,
        "strategy": strategy,
        "strategy_validated": False,
        "decision_time": decision_time,
        "params": p,
        "inputs": {
            "capability_sha256": cap.sha256,
            "fresh_calibration_sha256": fresh_cal.sha256 if fresh_cal else None,
            "frozen_calibration_sha256": frozen_cal.sha256 if frozen_cal else None,
            "echo_evidence_sha256": echo_ev.sha256 if echo_ev else None,
        },
        "backend": cap.backend,
        "n_logical": int(n_logical),
        "interaction": [list(e) for e in inter],
        "required_gates": sorted({g.lower() for g in required_gates}),
        "candidates": {"source": source, "count": len(cands), "truncated": truncated, "rejected": rejected,
                       **({"supplied": [list(c) for c in cands]} if source == "supplied" else {})},
        "decision": decision,
        "baseline": {
            "strategy": base, "status": base_dec["status"], "reason": base_dec["reason"],
            "selected": base_dec["selected"],
            "agrees": (decision["selected"] == base_dec["selected"]
                       if decision["selected"] is not None and base_dec["selected"] is not None else None),
            "selected_rank_under_baseline": _rank_of(base_dec, decision["selected"]),
            "baseline_rank_under_strategy": _rank_of(decision, base_dec["selected"]),
        },
    }
    manifest["decision_id"] = digest(manifest)
    return manifest


def replay_placement(manifest: Mapping[str, Any], *, capability: Mapping[str, Any],
                     fresh: Optional[Mapping[str, Any]] = None, frozen: Optional[Mapping[str, Any]] = None,
                     echo: Optional[Mapping[str, Any]] = None) -> Tuple[bool, str]:
    """Recompute a recorded decision from its inputs. Returns (ok, reason)."""
    body = {k: v for k, v in manifest.items() if k != "decision_id"}
    if digest(body) != manifest.get("decision_id"):
        return False, "MANIFEST_HASH_MISMATCH"
    given = {"capability_sha256": digest(capability), "fresh_calibration_sha256": digest(fresh) if fresh else None,
             "frozen_calibration_sha256": digest(frozen) if frozen else None,
             "echo_evidence_sha256": digest(echo) if echo else None}
    for k, v in given.items():
        if manifest["inputs"].get(k) != v:
            return False, f"INPUT_DIGEST_MISMATCH:{k}"
    cands = manifest["candidates"]
    again = select_placement(
        capability=capability, interaction=manifest["interaction"], n_logical=manifest["n_logical"],
        strategy=manifest["strategy"], decision_time=manifest["decision_time"],
        candidates=(cands["supplied"] + [r["layout"] for r in cands["rejected"]]) if cands["source"] == "supplied" else None,
        required_gates=manifest["required_gates"], fresh=fresh, frozen=frozen,
        frozen_sha256=manifest["inputs"]["frozen_calibration_sha256"], echo=echo,
        baseline=manifest["baseline"]["strategy"], params=manifest["params"], enable=True)
    if again["decision_id"] != manifest["decision_id"]:
        return False, "DECISION_NOT_REPRODUCED"
    return True, "REPLAYED"


def calibration_drift(old: Mapping[str, Any], new: Mapping[str, Any], *, capability: Mapping[str, Any],
                      interaction: Iterable[Sequence[int]], n_logical: int,
                      candidates: Optional[Sequence[Sequence[int]]] = None,
                      weights: Optional[Mapping[str, Any]] = None, rho_threshold: float = 0.8) -> Dict[str, Any]:
    """Compare how two calibration snapshots rank the same candidates.

    `rho_threshold` is an operating default, not a validated cut-off.
    """
    cap = Capability(capability)
    a, b = Calibration(old, cap), Calibration(new, cap)
    inter = _normalise_interaction(interaction, int(n_logical))
    w = {**DEFAULT_PARAMS["weights"], **dict(weights or {})}
    if candidates is None:
        cands, _ = enumerate_layouts(cap, inter, int(n_logical), int(DEFAULT_PARAMS["max_candidates"]))
    else:
        cands = sorted({tuple(int(q) for q in c) for c in candidates if not check_layout(cap, inter, int(n_logical), c)})
    sa = {c: _calibration_score(a, inter, c, w) for c in cands}
    sb = {c: _calibration_score(b, inter, c, w) for c in cands}
    both = [c for c in cands if sa[c] is not None and sb[c] is not None]
    if len(both) < 2:
        raise PlacementError("[DRIFT] need at least two candidates covered by both snapshots")
    rho = spearman([sa[c] for c in both], [sb[c] for c in both])
    top_a = min(both, key=lambda c: (-sa[c], c))
    top_b = min(both, key=lambda c: (-sb[c], c))
    rank_b = sorted(both, key=lambda c: (-sb[c], c))
    changes = {
        "two_qubit": max((abs(b.two_q[k] - v) for k, v in a.two_q.items() if k in b.two_q), default=0.0),
        "readout": max((abs(b.readout[k] - v) for k, v in a.readout.items() if k in b.readout), default=0.0),
        "sx": max((abs(b.sx[k] - v) for k, v in a.sx.items() if k in b.sx), default=0.0),
    }
    return {
        "old_sha256": a.sha256, "new_sha256": b.sha256,
        "interval_s": (b.captured_at - a.captured_at).total_seconds(),
        "candidates": len(both), "spearman": None if rho is None else round(rho, 12),
        "old_top": list(top_a), "new_top": list(top_b), "top_changed": top_a != top_b,
        "old_top_rank_in_new": rank_b.index(top_a) + 1,
        "max_abs_change": {k: round(v, 12) for k, v in changes.items()},
        "rho_threshold": rho_threshold,
        "drifted": top_a != top_b or rho is None or rho < rho_threshold,
    }
