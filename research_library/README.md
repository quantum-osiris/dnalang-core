# dna::}{::lang research library — qualification candidate v1
Offline, no provider calls. 45 byte-unique original sources (43 circuits, 2 experimental programs), 40 previous generated candidates and 58 new expert candidates. 141 ideal circuit references. Originals preserved byte-for-byte. No production compiler invoked.

## Reproduce
Python 3 with NumPy installed: `python verify.py`. `python reference.py` emits ideal reference distributions. `python audit_archive.py /path/to/dnalang-quantum-corpus-v1.0.zip` emits decoded legacy register histograms. Do not run archived submission scripts. Reference parser is a limited observed-syntax interpreter, not a complete grammar or security validator; it assumes terminal measurement per qubit, little-endian indexing, ideal zero-noise waits and barriers. It does not validate scheduling or compiler register mapping. Reference replay is not independent compiler qualification.

## Research families
- Bell XX/YY/ZZ certification and product controls, including historical faulty preparation equivalent on zero input.
- GHZ chain/star/binary-tree topology equivalence (logical, not hardware layout).
- Repetition d=3,5,7 single-round coherent syndrome extraction, injected X errors. Not dynamic QEC or logical suppression demonstration.
- Conditional ZZ Ramsey X/Y readout at four angles and two spectator preparations.
- Prior Strang, inverse echo and Floquet candidates retained.
- NP01 rate = -ln(P(all zero)+P(all one))/6, not single-state return. NP02 demodulated initial-state autocorrelation.
- DD ideal reference does not establish physical timing or noise suppression.

## Evidence
44 analytic checks pass; 141 reference distributions generated. Archive v5 manifest 80/80 matches. Legacy manifest 107/108 matches; sole mismatch is checksum file self-entry. 102/103 legacy result files decoded; one unsupported structure quarantined. 273 register arrays, 466944 register-shot observations (not unique circuit shots). No hardware fidelity inferred. Legacy NumPy header bug and population/fidelity confusion are separate defects. Preserve raw archives; never overwrite historical analyses.

## Integration and next sprint
Use existing HORUS AGILE backlog and runtime. Lab explorer imports circuit sources and reference metadata, marks ideal-only, invalidates results on edit; THOTH uses held-out mutations of these cases; EQD compares actual compiler outputs with independent references, not worker assertions. First qualify actual parser and OpenQASM/Qiskit/TKET lowering, measurement maps and timing. Then add dynamic QEC with reset and decoder, qLDPC parity-check matrices and detector models, BT2T group representation and leakage tests, Hayden–Preskill recovery with matched controls. No unsupported syntax invented for those future families.
Experimental contracts must bind source/compiler digests, backend, schedule, randomized block, seed, estimator, multiplicity, and decision rule before acquisition. No hardware authorization included. Historical reports are research leads, not re-certified claims. SCI-BENCH-1 reported 50/50 seeded defects detected, not general scientific reliability; use unseen mutations and matched baselines. E2 failed adaptive-policy superiority to fixed stagger; E3 pilot does not establish cross-device generalization.
