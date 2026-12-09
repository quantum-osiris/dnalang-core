# OpenQASM 3: the subset dnalang emits, and how it is checked

dnalang emits a **small, fixed subset** of OpenQASM 3. It does **not** claim conformance to the full
OpenQASM 3 language. The checker `dnalang.qasm3_roundtrip` reads emitted text back with the reference
`openqasm3` parser (pure Python, no Qiskit) and requires it to say exactly what the IR says. Any statement or
expression outside this subset is reported as `UNSUPPORTED_*`, not interpreted.

## Emitted subset

| construct | emitted form | read back as |
|---|---|---|
| header | `OPENQASM 3.0;` and `include "stdgates.inc";` | any other include is `UNSUPPORTED_INCLUDE` |
| registers | exactly one `qubit[n] q;` and one `bit[m] c;` | sizes compared with the IR; other names, extra registers or initializers are `UNSUPPORTED_DECLARATION` |
| gates | `h x y z s t sx rx ry rz cx cz swap rzz` applied to `q[i]` | name and operands compared exactly |
| gate angles | Python `repr(float)`, which round-trips binary64 | compared bit for bit with `float.hex` (`-0.0` differs from `0.0`) |
| measurement | `c[j] = measure q[i];` | qubit and target bit compared exactly |
| barrier | `barrier q[i], ...;` | operands compared exactly |
| delay, physical units | `delay[<exact decimal>ns] q[i];` | the literal is re-read as a `Fraction`, never through float, and compared exactly |
| delay, ticks | `delay[<int>dt] q[i];` when a `dt` is given | compared with the tick counts `resolve_timing` recorded |

## Not emitted, rejected by the checker

These are rejected: gate modifiers (`ctrl @`, `inv @`, `pow @`), gate and subroutine definitions,
`if`/`while`/`for` and other classical control flow, `reset`, mid-circuit feed-forward, duration expressions
(`delay[1000ns / 3]`), `stretch`, `box`, timing instructions other than `delay`, `input`/`output`
declarations, pulse-level `cal`/`defcal`, arrays, and any classical arithmetic.

Feed-forward and other dynamic-circuit features are **not part of the dnalang IR**. A future version that adds
them must extend both the emitter and the checker before it may claim them.

## Exactness rules

- A delay whose duration has no exact decimal literal (its denominator in seconds has a prime factor other
  than 2 and 5, for example `1us / 3`) is **refused** without `dt`, never rounded. With a `dt` that divides it, it
  is emitted as exact ticks. With `timing_policy="quantize"`, it is rounded nearest-tick, ties up, and the
  requested, resolved and signed-error values are recorded and bound into PCID evidence. See
  [`COMPILER_TIMING_CONTRACT.md`](COMPILER_TIMING_CONTRACT.md) §2.1–2.2.
- The checker compares **values**: `delay[1us]` and `delay[1000ns]` read back equal. Byte identity of an
  emitted artifact is a separate check: the PCID binds `qasm3_sha256`, and `verify_pcid_artifact` rejects a
  rewritten file even when its values are equal.

## Evidence

`tests/test_qasm3_exact_timing.py` covers the following:

- terminating and non-terminating durations;
- integer and non-integer `dt`;
- quantization and its tie boundaries;
- zero, negative, large (3600 s) and small (1 fs) durations;
- delay order, measurement mapping and register declarations;
- last-ulp and signed-zero angles;
- unknown instructions and dynamic constructs;
- modified, dropped and injected statements;
- 300 seeded random programs and 400 seeded random timing circuits;
- random single-character mutations;
- the CLI.

`python -m dnalang.qasm3_roundtrip -n N --seed S` reruns the random round trip.
