# dna::}{::lang typing rules (stage S3)

Status: **describes current behavior.** These rules state, as typing judgments, what `dnalang/sema.py`
already enforces on expressions by evaluating them. `dnalang/typecheck.py` implements them without
evaluating anything, and `tests/test_typecheck.py` checks that both agree, including on randomly
generated expressions. Nothing here adds or removes an accepted program.

Run it with `dnalang types FILE`: it prints the typed AST as JSON (schema `dnalang.typed_ast.v1`) and
exits 1 if a rule is violated, naming the rule and the source position.

## 1. Scope

- **Typed:** expressions in circuit-gene bodies (gate arguments, `wait` durations) and in genome instance
  arguments.
- **Not typed here:** key-value (rule and regulator) genes. Their `condition`, `action` and `trigger`
  values are strings checked by the closed action DSL and the trigger grammar (`rules_ir.py`,
  `regulation.py`).
- **Left to sema (value-level):** division by an expression whose value is 0, non-finite values,
  negative durations, and whether an `int` argument is a whole number.
- **Structural checks stay in sema too:** gate arity, ports, measurement targets, genome bindings, DD
  parity.

## 2. Types

```
τ ::= Scalar      dimensionless real: angles, ints, plain numbers
    | Duration    a time, in exact rational seconds
    | Zero        the unitless literal 0
```

`Zero` exists because `0` combines with either dimension (`0 + T`, `T - 0`). Unary minus is parsed as
`0 - e`, so `-e` has the type of `e`.

Parameter types inside a gene body (Γ maps each parameter to one of these):

| declared | Γ(x) |
|---|---|
| `angle` | Scalar |
| `int` | Scalar |
| `duration` | Duration |

## 3. Expression rules (judgment Γ ⊢ e : τ)

**T-NUM**: a numeric literal with a unit (`ns us ms s`) has type Duration. A unitless literal whose exact
value is 0 has type Zero. Any other unitless literal has type Scalar.

**T-PARAM**: if x : τ is in Γ, then Γ ⊢ x : τ. An unknown name is an error.

**T-ADD** (for `+` and `-`): if Γ ⊢ a : Zero then a ± b has the type of b. If Γ ⊢ b : Zero, or both sides
have the same type, then a ± b has the type of a. Scalar ± Duration is an error.

**T-MUL**: Duration × Duration is an error. If either side is Duration, the product is Duration.
Otherwise, if either side is Zero, the product is Zero. Otherwise it is Scalar.

**T-DIV**: a divisor of type Zero is an error. Duration ÷ Duration and Zero ÷ Duration are Scalar.
Scalar ÷ Duration is an error. Otherwise a ÷ b has the type of a.

**T-CALL**: `pi()` and `phi()` take no arguments and `sqrt(e)` takes one. Each argument must not be
Duration. The result is Scalar. An unknown function or a wrong argument count is an error.

## 4. Statement and instance rules

**T-GATE**: every argument of a gate must not be Duration. Gates take angles.

**T-WAIT**: the argument of `wait` must be Duration or Zero.

**T-INST**: a genome instance argument is typed with an empty Γ. It must be Duration or Zero for a
`duration` parameter, and must not be Duration for an `angle` or `int` parameter.

## 5. Agreement with sema

| rule | sema message for the same input |
|---|---|
| T-PARAM | `unknown parameter 'x'` |
| T-ADD | `dimension mismatch in '+'` (or `'-'`) |
| T-MUL | `dimension error: cannot multiply two durations` |
| T-DIV | `division by zero`; `dimension error: cannot divide scalar by duration` |
| T-CALL | `unknown function`; `wrong argument count`; `requires dimensionless argument, got duration` |
| T-GATE | `gate 'rz' expects angle parameter, got duration` |
| T-WAIT | `wait requires a duration expression (ns/us/ms/s), got scalar` |
| T-INST | `parameter 'T' requires a duration unit`; `... expects an angle, got duration`; `... must be an integer, got duration` |

One known divergence: sema gives a function call whose value is exactly 0.0 (for example `sqrt(0)`) the
Zero dimension, because it decides dimensions from values. This pass types every call as Scalar. So
`sqrt(0) + 1us` passes sema and fails T-ADD here. The test suite pins this case. Whether sema should
follow the syntactic rule is an open decision.

## 6. What comes next (proposed)

- Run `typecheck` inside `check` under `lang dna 0.5;`, so a strict file fails on a typing rule
  before any evaluation.
- Extend Γ and the rules to the declarative constructs of later stages (S4 onward), using the same
  rule-naming scheme.
