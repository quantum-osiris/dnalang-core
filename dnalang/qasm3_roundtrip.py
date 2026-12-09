"""Exact OpenQASM 3 round-trip conformance, read back with the reference `openqasm3` parser (no Qiskit).

`conformance.check_circuit` asks whether Qiskit accepts the emitted text and whether the unitaries agree
to a tolerance. This module asks a stricter question: does the text say *exactly* what the IR says?

- **Grammar:** the text parses under the reference OpenQASM 3 grammar (`openqasm3`, independent of Qiskit's
  importer).
- **Shape:** there is one `qubit[n] q;` and one `bit[m] c;` with the IR's sizes.
- **Sequence:** the statements, read in order, give the IR op sequence, with the following compared exactly:
  - gate names and qubit operands;
  - every angle, **bit for bit** (`float.hex`, so `-0.0` and the last ulp count);
  - measurement targets;
  - barrier operands;
  - delays as **exact rationals**: physical units are re-read from the literal text, never via float, and
    `dt` delays must equal the tick counts `resolve_timing` recorded.
- **Fail-closed:** any statement kind or expression the emitter does not produce is reported as
  `UNSUPPORTED_*`. There is no tolerance and no approximation anywhere.

Needs only `openqasm3`, which is pure Python, so it can run on hosts without Qiskit or SciPy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .qc_ir import Circuit

_UNIT_S = {"ns": Fraction(1, 10**9), "us": Fraction(1, 10**6), "µs": Fraction(1, 10**6),
           "ms": Fraction(1, 10**3), "s": Fraction(1)}
_DELAY_LITERAL = re.compile(r"^\s*delay\[\s*([0-9.eE+-]+)\s*(ns|us|µs|ms|s|dt)\s*\]")


@dataclass(frozen=True)
class RtOp:
    name: str
    qubits: Tuple[int, ...]
    params: Tuple[str, ...] = ()          # float.hex of each angle
    cbit: Optional[int] = None
    duration_s: Optional[Fraction] = None
    ticks: Optional[int] = None


def _index(node: Any, reg: str, where: str) -> int:
    from openqasm3 import ast as Q

    if (not isinstance(node, Q.IndexedIdentifier) or node.name.name != reg or len(node.indices) != 1
            or len(node.indices[0]) != 1 or not isinstance(node.indices[0][0], Q.IntegerLiteral)):
        raise ValueError(f"UNSUPPORTED_OPERAND at {where}: expected {reg}[<int>]")
    return int(node.indices[0][0].value)


def _angle(expr: Any, where: str) -> float:
    from openqasm3 import ast as Q

    if isinstance(expr, Q.FloatLiteral):
        return float(expr.value)
    if isinstance(expr, Q.IntegerLiteral):
        return float(expr.value)
    if isinstance(expr, Q.UnaryExpression) and expr.op.name == "-" and isinstance(
            expr.expression, (Q.FloatLiteral, Q.IntegerLiteral)):
        return -float(expr.expression.value)
    raise ValueError(f"UNSUPPORTED_EXPRESSION at {where}: {type(expr).__name__}")


def parse_qasm3_exact(text: str) -> Tuple[int, int, List[RtOp]]:
    """Read emitted OpenQASM 3 back into (n_qubits, n_cbits, ops); raises ValueError on anything unsupported."""
    import openqasm3
    from openqasm3 import ast as Q

    prog = openqasm3.parse(text)
    lines = text.split("\n")
    nq = nc = None
    ops: List[RtOp] = []
    for st in prog.statements:
        where = f"line {st.span.start_line}"
        if isinstance(st, Q.Include):
            if st.filename != "stdgates.inc":
                raise ValueError(f"UNSUPPORTED_INCLUDE at {where}: {st.filename}")
        elif isinstance(st, Q.QubitDeclaration):
            if nq is not None or st.qubit.name != "q" or not isinstance(st.size, Q.IntegerLiteral):
                raise ValueError(f"UNSUPPORTED_DECLARATION at {where}")
            nq = int(st.size.value)
        elif isinstance(st, Q.ClassicalDeclaration):
            t = st.type
            if (nc is not None or st.identifier.name != "c" or not isinstance(t, Q.BitType)
                    or not isinstance(t.size, Q.IntegerLiteral) or st.init_expression is not None):
                raise ValueError(f"UNSUPPORTED_DECLARATION at {where}")
            nc = int(t.size.value)
        elif isinstance(st, Q.QuantumGate):
            if st.modifiers:
                raise ValueError(f"UNSUPPORTED_MODIFIER at {where}")
            ops.append(RtOp(st.name.name, tuple(_index(x, "q", where) for x in st.qubits),
                            tuple(_angle(a, where).hex() for a in st.arguments)))
        elif isinstance(st, Q.QuantumMeasurementStatement):
            ops.append(RtOp("measure", (_index(st.measure.qubit, "q", where),),
                            cbit=_index(st.target, "c", where)))
        elif isinstance(st, Q.QuantumBarrier):
            ops.append(RtOp("barrier", tuple(_index(x, "q", where) for x in st.qubits)))
        elif isinstance(st, Q.DelayInstruction):
            m = _DELAY_LITERAL.match(lines[st.span.start_line - 1])
            if m is None or not isinstance(st.duration, Q.DurationLiteral):
                raise ValueError(f"UNSUPPORTED_DURATION at {where}")
            value, unit = Fraction(Decimal(m.group(1))), m.group(2)
            if float(value) != float(st.duration.value) or unit != st.duration.unit.name:
                raise ValueError(f"DURATION_LEXING_DISAGREES at {where}")
            qs = tuple(_index(x, "q", where) for x in st.qubits)
            if unit == "dt":
                if value.denominator != 1:
                    raise ValueError(f"NON_INTEGER_TICKS at {where}: {m.group(1)}dt")
                ops.append(RtOp("delay", qs, ticks=int(value)))
            else:
                ops.append(RtOp("delay", qs, duration_s=value * _UNIT_S[unit]))
        else:
            raise ValueError(f"UNSUPPORTED_STATEMENT at {where}: {type(st).__name__}")
    if nq is None or nc is None:
        raise ValueError("MISSING_DECLARATION: expected qubit[n] q; and bit[m] c;")
    return nq, nc, ops


def expected_ops(circ: Circuit, ticks_by_op: Optional[Dict[int, int]] = None) -> List[RtOp]:
    out: List[RtOp] = []
    for i, o in enumerate(circ.ops):
        if o.name == "measure":
            out.append(RtOp("measure", tuple(o.qubits), cbit=o.cbit))
        elif o.name == "barrier":
            out.append(RtOp("barrier", tuple(o.qubits)))
        elif o.name == "delay":
            if ticks_by_op is not None and i in ticks_by_op:
                out.append(RtOp("delay", tuple(o.qubits), ticks=ticks_by_op[i]))
            else:
                out.append(RtOp("delay", tuple(o.qubits), duration_s=o.duration_exact_s))
        else:
            out.append(RtOp(o.name, tuple(o.qubits), tuple(float(p).hex() for p in o.params)))
    return out


def compare_text(text: str, circ: Circuit, ticks_by_op: Optional[Dict[int, int]] = None) -> List[str]:
    """Problems with `text` as an exact rendering of `circ` (empty list = exact round trip)."""
    try:
        nq, nc, got = parse_qasm3_exact(text)
    except Exception as e:                       # noqa: BLE001 - any rejection is a finding
        return [f"{type(e).__name__}: {e}"]
    problems: List[str] = []
    if (nq, nc) != (circ.n_qubits, circ.n_cbits):
        problems.append(f"SHAPE: text {nq}q/{nc}c, IR {circ.n_qubits}q/{circ.n_cbits}c")
    want = expected_ops(circ, ticks_by_op)
    if len(got) != len(want):
        problems.append(f"OP_COUNT: text {len(got)}, IR {len(want)}")
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            problems.append(f"OP_{i}: text {g} != IR {w}")
            if len(problems) >= 10:
                break
    return problems


def check_roundtrip(circ: Circuit, dt: Optional[Union[Fraction, Decimal, int, str]] = None,
                    timing_policy: str = "exact") -> List[str]:
    """Emit `circ` (optionally with dt timing) and check the text reads back exactly."""
    try:
        text = circ.to_qasm3(dt, timing_policy=timing_policy) if dt is not None else circ.to_qasm3()
    except Exception as e:                       # noqa: BLE001 - emission refusal is reported, not hidden
        return [f"EMIT_REFUSED: {type(e).__name__}: {e}"]
    ticks = None
    if dt is not None:
        ticks = {r.op_index: r.ticks for r in circ.resolve_timing(dt, policy=timing_policy).records}
    return compare_text(text, circ, ticks)


def run(programs: int, seed: int = 0) -> Dict[str, Any]:
    """Round-trip the conformance generator's random programs; returns counts and the first failures."""
    from .conformance import random_program
    from .lower import lower
    from .parser import parse

    failures: List[Dict[str, Any]] = []
    for k in range(programs):
        src, _ = random_program(seed + k)
        probs = check_roundtrip(lower(parse(src)))
        if probs:
            failures.append({"seed": seed + k, "problems": probs[:3]})
    return {"programs": programs, "seed": seed, "failures": len(failures), "first_failures": failures[:5]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep = run(a.n, a.seed)
    print(json.dumps(rep, indent=2))
    return 0 if rep["failures"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
