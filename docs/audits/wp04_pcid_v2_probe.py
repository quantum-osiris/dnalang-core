"""WP-04 adversarial probe against dnalang-core origin/main (27498aae): forged, re-hashed placement decisions."""
# ruff: noqa: E402  (a standalone probe: it puts the repository on sys.path before importing it)
import copy
import json
import sys
from pathlib import Path
import rfc8785
REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from dnalang import placement as P
from dnalang.lcid import CalibrationSnapshot, lower_and_verify_pcid, verify_pcid_placement, verify_pcid_artifact, sha256_hex
from dnalang.parser import parse

CAP = {"schema": P.CAPABILITY_SCHEMA, "backend": "toy7", "n_qubits": 7,
       "coupling": [[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]], "native_gates": ["cz", "rz", "sx", "x"]}
FRESH = {"schema": P.CALIBRATION_SCHEMA, "backend": "toy7", "captured_at": "2026-12-08T11:00:00Z",
         "properties_updated_at": "2026-12-08T10:30:00Z",
         "two_qubit_error": [[0, 1, 0.001], [1, 2, 0.003], [2, 3, 0.003], [2, 5, 0.003], [3, 4, 0.010], [5, 6, 0.020]],
         "readout_error": [[q, 0.01] for q in range(7)], "sx_error": [[q, 0.0003] for q in range(7)]}
BELL = parse((REPO / "examples" / "bell.dna").read_text())
CAPSHA = P.digest(CAP)
CAL = CalibrationSnapshot("a" * 64, "2026-12-01T17:25:00Z")
base = P.select_placement(capability=CAP, interaction=[(0, 1)], n_logical=2, strategy="fresh_calibration",
                          decision_time="2026-12-08T12:00:00Z", fresh=FRESH, enable=True)

def rehash(d):
    d = {k: v for k, v in d.items() if k != "decision_id"}; d["decision_id"] = P.digest(d); return d

def forge(fn):
    d = copy.deepcopy(base); fn(d); return rehash(d)

def S(path, val):
    def f(d):
        t = d
        for k in path[:-1]: t = t[k]
        t[path[-1]] = val
    return f

cases = {
 "control_genuine": lambda d: None,
 "coupling_violation": S(["decision", "selected"], [0, 6]),
 "different_circuit_same_width": S(["interaction"], []),
 "required_gates_differ": S(["required_gates"], ["h"]),
 "interaction_differs": S(["interaction"], [[0, 1], [1, 0]]),
 "capability_digest_omitted": S(["inputs", "capability_sha256"], None),
 "capability_digest_substituted": S(["inputs", "capability_sha256"], "b" * 64),
 "calibration_substituted": S(["inputs", "fresh_calibration_sha256"], "c" * 64),
 "calibration_stale": S(["decision_time"], "2027-06-01T00:00:00Z"),
 "unknown_strategy": S(["strategy"], "oracle"),
 "experimental_false": S(["experimental"], False),
 "production_validated_true": S(["validated_for_production"], True),
 "strategy_validated_true": S(["strategy_validated"], True),
 "selected_not_candidate": S(["decision", "selected"], [5, 6]),
 "ranking_fabricated": S(["decision", "ranking"], [{"layout": [5, 6], "score": 1e9}]),
 "negative_qubit": S(["decision", "selected"], [-1, 0]),
 "out_of_range_qubit": S(["decision", "selected"], [0, 99]),
 "malformed_decision_list": S(["decision"], ["SELECTED"]),
 "malformed_inputs_list": S(["inputs"], [1, 2]),
 "malformed_selected_str": S(["decision", "selected"], ["0", "1"]),
 "unknown_placement_schema": S(["schema"], "osiris.dnalang.placement.v9"),
 "authority_granted": S(["authority_granted"], True),
}
out = {}
for name, fn in cases.items():
    dec = forge(fn)
    row = {}
    # (a) lowering with the caller-supplied capability digest, (b) lowering without it
    for label, cap in (("lower_with_cap_sha", CAPSHA), ("lower_without_cap_sha", None)):
        try:
            sel = dec.get("decision") if isinstance(dec.get("decision"), dict) else {}
            lay = sel.get("selected") if isinstance(sel, dict) else None
            _, rec = lower_and_verify_pcid(BELL, backend_name="toy7", placement_decision=dec, calibration=CAL,
                                           backend_capability_sha256=cap)
            row[label] = "ACCEPTED"
            man = rec.manifest
            row["recorded_placement"] = man.get("placement")
            row["recorded_layout"] = man.get("layout")
        except Exception as e:
            row[label] = f"REJECTED {type(e).__name__}: {str(e)[:90]}"
    # (c) offline audit of a genuine manifest against the forged decision
    try:
        _, genuine = lower_and_verify_pcid(BELL, backend_name="toy7", placement_decision=base, backend_capability_sha256=CAPSHA, calibration=CAL)
        ok, why = verify_pcid_placement(genuine.manifest, dec)
        row["offline_audit_vs_genuine_manifest"] = f"{ok} {why[:80]}"
    except Exception as e:
        row["offline_audit_vs_genuine_manifest"] = f"CRASH {type(e).__name__}: {e}"
    out[name] = row
# expected PCID replaced together with its manifest
_, rec = lower_and_verify_pcid(BELL, backend_name="toy7", placement_decision=base, backend_capability_sha256=CAPSHA, calibration=CAL)
qasm, _ = lower_and_verify_pcid(BELL, backend_name="toy7", placement_decision=base, backend_capability_sha256=CAPSHA, calibration=CAL)
import dataclasses  # noqa: E402
m2 = copy.deepcopy(rec.manifest); m2["layout"] = [5, 6]
rec2 = dataclasses.replace(rec, manifest=m2, pcid=sha256_hex(rfc8785.dumps(m2)))
out["expected_pcid_replaced_with_manifest"] = {"verify_pcid_artifact": verify_pcid_artifact(rec2, qasm),
                                               "note": "layout [5,6] is not coupled on toy7"}
print(json.dumps(out, indent=1))
