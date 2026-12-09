# Lightweight compiler core (S117 WP-03)

`pip install dnalang` installs the compiler core and one dependency: `rfc8785`, which is a pure-Python wheel
(`py3-none-any`). numpy, scipy, Qiskit, SymPy and networkx are optional extras.

## What is in the core

- Parsing, semantic checks and lowering: `parse`, `check`, `lower`.
- OpenQASM 3 emission and the exact timing contract.
- LCID and PCID (v1 and v2) with their verifiers.
- Experimental placement decisions (`dnalang.placement`).
- The ledgers and quarantine.
- Rule and regulation targets.
- These CLI subcommands: `parse`, `check`, `lower`, `qasm`, `ir`, `lcid`, `pcid`, `verify-ledger`,
  `trace-lineage` and `quarantine`. All of them were run in the isolated install below.

## Extras

| extra | adds | needed for |
|---|---|---|
| `qiskit` | numpy, Qiskit | `Circuit.to_qiskit`, transpilation, `dnalang.conformance` |
| `sim` | numpy, Qiskit, Aer | `dnalang run` |
| `ibm` | numpy, Qiskit, IBM runtime, networkx | IBM backends |
| `qkernel` | numpy, scipy | `dnalang.qkernel`, `dnalang.metrics`, `dnalang.evolve.surrogate` |
| `sym` | SymPy | `dnalang check --invariance` (without it, the audit reports that it did not run) |
| `qasm3` | `openqasm3[parser]` (pure Python, with the ANTLR runtime) | `dnalang.qasm3_roundtrip`, the exact round-trip check against the reference grammar, without Qiskit |
| `all` | all of the above | |
| `dev` | test tools plus the heavy stack | the full test suite |

When a command needs an extra that is missing, it fails with exit 1 and names the extra, for example
`pip install 'dnalang[sim]'`. It does not print a traceback.

**Change in behaviour.** Before this change, a plain `pip install dnalang` also installed numpy and Qiskit. Code
that used `to_qiskit` or `dnalang run` after a plain install now needs the matching extra. osiris-cli pins dnalang
by commit, so it is unaffected until that pin moves.

## Evidence

| check | where | result |
|---|---|---|
| Wheel built with `pip wheel --no-deps .`, then installed into a fresh venv with dependency resolution | Node Beta, x86_64, CPython 3.14.4, 2026-12-09 | only `dnalang 0.4.0` and `rfc8785 0.1.4` installed. `dnalang parse`, `check`, `lower`, `qasm`, `ir`, `lcid`, `pcid`, `lcid --ledger`, `verify-ledger` and `quarantine` exit 0. `trace-lineage` runs and reports a missing genome as its domain error. `dnalang run` exits 1 and names `dnalang[sim]`. |
| `tests/test_lightweight_core.py`, which blocks the heavy packages on the meta path in a fresh `-I` interpreter | Node Beta; CI `test` job | every example compiles, and LCID and PCID v1/v2 run. The Bell PCID equals the frozen v1 golden. No heavy module is loaded. |
| Wheel installed as `dnalang[qasm3]` into a fresh venv | Node Beta, x86_64, CPython 3.14.4, 2026-12-09 | installed exactly `dnalang`, `rfc8785`, `openqasm3 1.0.2` and `antlr4-python3-runtime 4.13.2`. `check_roundtrip` passes on every example, and `qasm3_roundtrip.run(50, seed=20261209)` gives 0 failures with no heavy module loaded. To make that possible, `dnalang.conformance` now imports numpy only inside the reference-unitary functions; `random_program` needs none. |
| CI job `core-light`: `pip install .` on Python 3.10 and 3.12, a check that no heavy package is installed, then the CLI and the test above; then the same with `.[qasm3]` | GitHub-hosted runners | runs on every PR |

## ARM64 and Termux

**NOT_RUN.** Nothing here was executed on aarch64. Both wheels in the core install are `py3-none-any`, so the
install has no compiled code and no architecture-specific step. That is an inference from the wheel tags, not a
measurement. No claim is made about Termux or Android: the interpreter, `pip` and the filesystem there are
untested.

To verify on Node Alpha:

```
pip install <dnalang wheel>
python -c "import importlib.util as u; print([m for m in ('numpy','qiskit') if u.find_spec(m)])"
dnalang pcid examples/bell.dna
```

The second command must print `[]`. The PCID must equal the `bell.dna` entry in `tests/fixtures/pcid_v1_golden.json`.
