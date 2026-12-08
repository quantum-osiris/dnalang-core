# Evidence-aware placement (experimental, off by default)

`dnalang/placement.py` chooses a physical layout for a logical interaction graph. It records every decision in a
canonical manifest that can be replayed.

- **Status:** PROPOSED / EXPERIMENTAL. No strategy is validated for production use.
- **Not wired in:** the module is not part of the package's top-level exports. `lower_and_verify_pcid` keeps its
  default trivial layout. A caller who opts in passes a selected layout to it as `layout=`.

## Turning it on

Pass `enable=True` to `select_placement`, or set `DNALANG_EXPERIMENTAL_PLACEMENT=1`. Without either, the call
raises `PlacementError("[EXPERIMENTAL_DISABLED] …")`.

## Inputs

Each input is a plain JSON document. Its SHA-256 is computed over its RFC 8785 bytes.

| schema | contents |
|---|---|
| `osiris.dnalang.capability.v1` | backend name, qubit count, undirected coupling map, native gates |
| `osiris.dnalang.calibration.v1` | backend, `captured_at`, `properties_updated_at`, two-qubit, readout and SX error rates |
| `osiris.dnalang.echo_evidence.v1` | backend, `measured_at`, shots, measured echo return per layout |

## Decision procedure

1. **Hard constraints first.** Every candidate goes through `check_layout`, whether it was enumerated, supplied
   by the caller, or proposed by a model. The check covers arity, distinct qubits, range, and every interaction
   edge landing on a coupled pair. Rejected candidates are listed with their violations and are never scored.
   Required gates outside the native set stop the placement.
2. **Freshness.** Fresh calibration and echo evidence must be no older than `max_fresh_age_s` /
   `max_echo_age_s` (default 6 h) at `decision_time`. They must not be dated in the future. Calibration
   properties must not post-date the capture. Frozen calibration may be of any age, but it must be pinned by its
   digest. Any failure makes the strategy abstain.
3. **Score.**

   | strategy | score |
   |---|---|
   | `topology` | minus the number of couplings leaving the chosen qubits |
   | `fresh_calibration`, `frozen_calibration` | −(16·mean two-qubit error + 5·mean readout error + 20·mean SX error) |
   | `echo` | measured return, with binomial standard error |
   | `hybrid` | mean of echo and fresh-calibration rank percentiles |

   The calibration weights are the a priori weights preregistered for OSIRIS-ECHO-FEZ-CONFIRM; they were not
   fitted. `hybrid` is untested and is marked `strategy_validated: false`.
4. **Select or abstain.** The top candidate is compared with the best candidate on a *different* set of physical
   qubits; relabelings of the same qubits are ordered by score, then lexicographically.
   - **Echo:** abstains unless the gap exceeds z·√(se₁² + se₂²), with z = 1.96 by default.
   - **Other strategies:** they have no uncertainty estimate, so they abstain only on a tie.
5. **Compare with a baseline.** The default baseline is `fresh_calibration` when fresh calibration is supplied,
   otherwise `topology`. The manifest records whether the two agree and where each choice ranks under the other.
6. **Record.** The manifest carries:
   - `experimental: true`, `authority_granted: false` and `validated_for_production: false`;
   - the input digests and all parameters;
   - `decision_id`, the SHA-256 of the manifest's RFC 8785 bytes.

   `replay_placement` recomputes a decision from the same inputs. It reports `MANIFEST_HASH_MISMATCH`,
   `INPUT_DIGEST_MISMATCH:<input>` or `DECISION_NOT_REPRODUCED`.

`calibration_drift(old, new, …)` reports four things about the same candidates under two snapshots:

- the Spearman correlation of their scores;
- whether the top candidate changed;
- the old top candidate's rank in the new snapshot;
- the largest change in each error component.

Its `rho_threshold` (0.8) is an operating default, not a validated cut-off.

## Evidence status and what is needed before promotion

- **ECHO-FEZ-CONFIRM** (ibm_fez, six windows, one protocol) found an echo probe ranked 10 placements better than
  fresh calibration (protocol-specific SUPPORTED). The Student-t interval includes 0, and the comparison with
  frozen calibration was INCONCLUSIVE. There is no replication on another processor.
- **Do not reuse those six windows.** Do not use them to choose weights, thresholds or the hybrid rule and then
  claim validation on them.
- **Promotion requires** a new preregistered, held-out study on fresh windows, preferably on a second processor
  (see osiris-cli `experiments/calibration_aging/DESIGN_PROPOSAL.md`), and an independent review.
- **Not implemented:**
  - adapters that build calibration documents from live backend properties (they need network access and
    credentials, so they belong to the caller);
  - a link from a decision to the PCID manifest;
  - any hardware run of this code.
