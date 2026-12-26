# Prospective dna::}{::lang research library

This set adds 116 strict 0.5 circuit genomes. Each source has a frozen compiler IR and OpenQASM 3 export. All archived numerical comparisons used a local ideal simulator. Hardware, calibrations, target timings and a pulse scheduler remain unverified. The schedule in the archived build file is a plan only.

## Discover and verify from the repository root

Use Python 3.10+ with the core package dependencies installed. This is a checkout resource. The standalone compiler wheel and the original v1 library index stay unchanged.

```sh
python -m research_library.prospective
python -m research_library.prospective --program P5
python -m research_library.prospective --verify --case P4_a20_X
python -m pytest -q tests/test_prospective_library.py
```

The default lists all cases as JSON. Either filter selects displayed rows only. The command verifies SHA-256 for the canonical manifest, build, plan, prior comparison report and all 348 circuit files before returning any cases. An unlisted circuit, missing record, link redirection, digest mismatch or unknown requested case causes a nonzero exit. `--verify` additionally recompiles every circuit with the local working compiler and compares source language version, diagnostics, logical ID and emitted bytes. This step does not invoke a simulator or provider. A matching output establishes conformance on these fixtures only.

From Python, `from research_library.prospective import catalog` exposes `catalog(verify=True)`. Paths are relative to `research_library/`. A direct source check is `python -m dnalang.cli check research_library/prospective/P6/P6_plus_Z.dna`.

## Coverage and controls

| Program | Cases | Controls and boundary |
|---|---:|---|
| P4 | 82 | Angles 41.843° through 61.843° in 0.5° increments, XX and YY. Index a20 targets 51.843°. A phase and its inverse surround an 8 µs idle. The ideal circuit has no angular preference. A target experiment must retain distinct physical frame changes. |
| P5 | 9 | Eight sites, idle, synchronous and staggered XY4×2 at 8, 16 and 32 µs. Logical gaps assume instantaneous pulses. Validate pulse widths, legal ticks and common windows separately. |
| P6 | 25 | GHZ-18 plus Z and 18 equatorial settings, with minus, zero and one controls in X and Z. The test requires coherence. Population alone cannot certify entanglement. Bound assignment bias and calibration uncertainty before interpreting hardware data. |

Read [plan.md](plan.md) for the original local protocol. Each genotype uses identity wire binding and final qᵢ → cᵢ measurements. Displayed bitstrings run from cₙ₋₁ to c₀. The [build record](build.json) supplies exact filenames, digests, logical resource counts and planned block order. The [historical verification record](verification.json) compares raw and optimized ideal circuits with analytical states. Its checks describe that earlier run. The integration tests independently verify exact outputs, readout ordering, frame angles, pulse positions and file integrity. The upstream 141-reference test continues to cover only its original source groups.

## Provenance

* Source release `dna-research-circuits-116.zip`, SHA-256 `5672c3d954b3400c9cc128f38d7610508575bd0b7fc0ecf6d44bf4099d13a42a`. Candidate files preserve the bytes under `06_EXPERT_CIRCUIT_LIBRARY/`. The build, plan and verification files preserve the bytes under `06_research_programs/prospective/`.
* Compiler [65a5e5a](https://github.com/quantum-osiris/dnalang-core/tree/65a5e5a007220a8487790ec35a6f55fa21a47919), package 0.4.0, Git subtree `545f920b57d8152de0baced35c48d63a393d5735`. This is the producing revision. Recompilation uses the current checkout.
* [manifest.json](manifest.json) uses RFC 8785 canonical bytes and has SHA-256 `8e4dd097ba9d365585c7df0ef209c42c5c588e2ed55d43e37eb42c5744f4cc7b`. Its paths, exact file digests, LCIDs, wire maps, dimensions, compiler depth and CX counts apply to the unoptimized circuits. The compiler's IR canonicalizer rounds angles to 12 decimal places, so check the source and emitted QASM digests as well. Integrity is relative to the reviewed release and loader. These hashes do not attest a device run.
* Preserve this snapshot when proposing changes. Use a new version for altered sources, regenerate both compiler outputs and independently review new references. An edited source cannot inherit the archived result.
