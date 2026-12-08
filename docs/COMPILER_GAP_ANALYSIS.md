# DNA-Lang compiler gap analysis (2026-12-08)

- **Scope:** lowering from DNA-Lang (`dnalang-core`) to the execution targets OSIRIS uses.
- **Source of each claim:** the code at `dnalang-core` `origin/main` `7a0e543` plus this branch, `osiris-cli`
  `origin/main` `63c4c072`, and the packages installed on Node Beta.
- **Nothing here was run on hardware.**

Status labels:

| label | meaning |
|---|---|
| **IMPLEMENTED+TESTED** | code exists and an offline test exercises it |
| **IMPLEMENTED** | code exists, but no test covers the path named |
| **PROPOSED** | designed or recommended, not built |
| **UNAVAILABLE** | no code path exists |
| **NOT VERIFIED** | not checked in this analysis |

| target | status | where | gap |
|---|---|---|---|
| OpenQASM 3 | IMPLEMENTED+TESTED | `qc_ir.Circuit.to_qasm3`, `backends/qasm3.emit`, `lcid.lower_and_verify_pcid` (census checks on measurements, two-qubit gates and delays); tests `test_lcid_pcid`, `test_sprint1_compiler_timing_contract`, `test_conformance` | No round-trip parse of the emitted text with an independent OpenQASM 3 parser (`openqasm3` and `qiskit_qasm3_import` are installed on Beta). PROPOSED: a conformance test that parses every example's output. |
| Qiskit `QuantumCircuit` | IMPLEMENTED+TESTED | `Circuit.to_qiskit`, `backends/aer.run`; tests `test_simulation`, `test_invariance` | `qiskit>=1.3` is a hard dependency, even for QASM 3 emission. Whether it installs on Node Alpha (Termux aarch64) is NOT VERIFIED. PROPOSED: make qiskit optional for parse/sema/QASM 3. |
| IBM Runtime (SamplerV2) | IMPLEMENTED; submit ordering IMPLEMENTED+TESTED offline (`test_ibm_submit_ordering`) | `backends/ibm.py`: `transpile_fixed` (trivial layout, `optimization_level=0`), `submit`, `fetch` | Hardware submission is not exercised in CI, by design. The layout is caller-supplied. Placement now exists as an experiment (below), not wired in. |
| Qubit placement | EXPERIMENTAL (this branch), IMPLEMENTED+TESTED offline | `dnalang/placement.py`, `tests/test_placement.py`, `docs/EXPERIMENTAL_PLACEMENT.md` | Off by default; no strategy validated. Adapters from live calibration data: PROPOSED. |
| PCID compilation evidence | IMPLEMENTED+TESTED | `lcid.lower_and_verify_pcid`, `verify_pcid_artifact` | Records `layout` but not *why* it was chosen. PROPOSED: optional `placement_decision_id` field, as a schema bump (`pcid.v2`) so existing PCIDs stay valid. |
| TKET / Quantinuum OpenQASM 2 | UNAVAILABLE from dnalang-core. IMPLEMENTED+TESTED in osiris-cli for QASM 3/QASM 2/Guppy sources | osiris-cli `providers/tket_wrapper.py` (`compile_for_quantinuum`, `lower_qasm3_to_quantinuum_qasm2`); tests `test_tket_and_quantinuum_nexus.py` | osiris-cli has a second, minimal DNA-Lang front end (`_lower_dnalang_minimal`) that bypasses dnalang-core parsing, semantic checks, LCID and DD parity. PROPOSED: route DNA-Lang through `dnalang-core` QASM 3 into `lower_qasm3_to_quantinuum_qasm2`, then retire the minimal parser once its tests pass on the new path. |
| QCCD (H2 / Helios) | SIMULATOR only, in osiris-cli | `providers/local_qccd.py` (offline trajectory emulator), `quantinuum_gate.py` (static gatekeeping, HQC cost, Ed25519 receipts) | Reachable from DNA-Lang only via the minimal parser above. No transport-aware (ion shuttling) scheduling. |
| Guppy | UNAVAILABLE from DNA-Lang | osiris-cli parses `@guppy` source statically (`local_qccd.parse_guppy_ast`); `guppylang` is installed on Beta but not imported by library code | DNA-Lang → Guppy: PROPOSED; it needs a mapping for genes, classical control and measurement feed-forward. |
| HUGR | UNAVAILABLE | — | Would follow a Guppy path; `hugr` is installed on Beta only. |
| Selene | NOT VERIFIED | osiris-cli `experiments/qcup_prep` ports, tested by `test_guppy_selene_ports.py` | This analysis did not confirm whether those tests invoke `selene_sim` or a local stand-in. |

## Recommended order (each step is its own PR with offline tests)

1. Parse round-trip test for the OpenQASM 3 output.
2. dnalang-core QASM 3 → osiris-cli TKET path, with parity tests against `_lower_dnalang_minimal`, then retire
   the duplicate front end.
3. Optional qiskit dependency, so parse, sema, LCID and QASM 3 run on Node Alpha.
4. `pcid.v2` with an optional `placement_decision_id`.
5. Guppy/HUGR lowering design note before any code.
