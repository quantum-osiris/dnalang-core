# WP-04: adversarial audit of PCID v2 placement binding

- **Audited:** dnalang-core `origin/main` 27498aae (PR #7), functions `_bind_placement`,
  `verify_pcid_manifest`, `verify_pcid_placement`, `verify_pcid_artifact` and `lower_and_verify_pcid`.
- **Probe:** `docs/audits/wp04_pcid_v2_probe.py`. Each case edits a genuine decision and recomputes its
  `decision_id`, so every forged document passes a self-hash check. The case is then lowered for the Bell
  example on a 7-qubit toy backend, with the correct capability digest supplied.

**Invariant.** A valid RFC 8785 digest proves consistency with one preimage. It does not prove
authenticity, origin, hardware eligibility, current calibration, a valid ranking, authorization or the
placement that actually ran.

**Finding (before).** The binding trusted assertions inside the self-hashed decision. Lowering **accepted 14
of 22 forged cases**. In those cases the PCID recorded `experimental: false`, `strategy_validated: true` or
an unknown strategy exactly as forged, and compiled to an uncoupled layout or to qubit 99 of a 7-qubit
device. Two malformed documents escaped as `AttributeError`, also from the offline audit
`verify_pcid_placement`. A manifest replaced together with its expected PCID passes `verify_pcid_artifact`;
that is inherent to a digest and is now addressed by anchoring and the hardware level.

**Lowering, before and after:**

| forged case | before (27498aae) | after | caught at (when not at lowering) |
|---|---|---|---|
| control genuine | **ACCEPTED** | **ACCEPTED** |  |
| coupling violation | **ACCEPTED** | rejected `PLACEMENT_RANKING_INCONSISTENT` |  |
| different circuit same width | **ACCEPTED** | rejected `PLACEMENT_CIRCUIT_MISMATCH` |  |
| required gates differ | **ACCEPTED** | rejected `PLACEMENT_GATES_MISMATCH` |  |
| interaction differs | **ACCEPTED** | rejected `PLACEMENT_CIRCUIT_MISMATCH` |  |
| capability digest omitted | rejected `PLACEMENT_CAPABILITY_MISMATCH` | rejected `PLACEMENT_CAPABILITY_OMITTED` |  |
| capability digest substituted | rejected `PLACEMENT_CAPABILITY_MISMATCH` | rejected `PLACEMENT_CAPABILITY_MISMATCH` |  |
| calibration substituted | **ACCEPTED** | **ACCEPTED** | `DECISION_REPLAYED` (`INPUT_DIGEST_MISMATCH`), `HARDWARE_CONSTRAINTS_VERIFIED` (`CALIBRATION_SUBSTITUTED`) |
| calibration stale | **ACCEPTED** | **ACCEPTED** | `DECISION_REPLAYED` (`DECISION_NOT_REPRODUCED` / `PARAMS_NOT_POLICY`), `HARDWARE_CONSTRAINTS_VERIFIED` (`STALE`) |
| unknown strategy | **ACCEPTED** | rejected `PLACEMENT_STRATEGY_UNKNOWN` |  |
| experimental false | **ACCEPTED** | rejected `PLACEMENT_FALSE_CLAIM` |  |
| production validated true | **ACCEPTED** | rejected `PLACEMENT_FALSE_CLAIM` |  |
| strategy validated true | **ACCEPTED** | rejected `PLACEMENT_FALSE_CLAIM` |  |
| selected not candidate | **ACCEPTED** | rejected `PLACEMENT_RANKING_INCONSISTENT` |  |
| ranking fabricated | **ACCEPTED** | **ACCEPTED** | `DECISION_REPLAYED` (`DECISION_NOT_REPRODUCED`) |
| negative qubit | rejected `INT_NEGATIVE` | rejected `INT_NEGATIVE` |  |
| out of range qubit | **ACCEPTED** | rejected `PLACEMENT_RANKING_INCONSISTENT` |  |
| malformed decision list | rejected `AttributeError` | rejected `PLACEMENT_MALFORMED` |  |
| malformed inputs list | rejected `AttributeError` | rejected `PLACEMENT_MALFORMED` |  |
| malformed selected str | rejected `INT_TYPE` | rejected `INT_TYPE` |  |
| unknown placement schema | rejected `PLACEMENT_SCHEMA` | rejected `PLACEMENT_SCHEMA` |  |
| authority granted | rejected `PLACEMENT_AUTHORITY` | rejected `PLACEMENT_AUTHORITY` |  |

The probe's naive forgeries change `selected` without rewriting the ranking, so `PLACEMENT_RANKING_INCONSISTENT`
rejects them first. A forger who also rewrites the ranking gets past that check. Lowering then rejects the
layout when it is given the capability document (`HARDWARE_CONSTRAINT`). Otherwise `DECISION_REPLAYED` and
`HARDWARE_CONSTRAINTS_VERIFIED` reject it. `tests/test_pcid_adversarial.py` covers each of these
self-consistent forgeries, the non-canonical artifact rewrites and the replaced manifest+PCID case.

**Fix summary.**

- `_placement_claims`: claims, types and ranking self-consistency.
- Circuit binding: interaction graph and gate set.
- Optional trusted `capability=` document at lowering.
- `dnalang.pcid_assess`: graded levels, see SYS-021 §5.2.

No hash preimage changed, and genuine decisions bind exactly as before.
