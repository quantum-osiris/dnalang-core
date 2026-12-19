"""Static type checking for dnalang expressions (stage S3): a typed AST and named typing rules.

This is a second, independent reading of the expression rules that `sema.py` enforces by
evaluating. It does not evaluate anything: it assigns each expression a type from the rules in
docs/TYPING.md and reports a violation by rule name and source position. Nothing here changes
parsing, checking, lowering or hashes; `sema.check` remains the gate that `lower` uses.

Types (docs/TYPING.md section 2):

    Scalar    a dimensionless real (angles, ints, plain numbers)
    Duration  a time in seconds (a literal with a unit ns/us/ms/s, or a `duration` parameter)
    Zero      the unitless literal 0; it combines with either of the other two

Scope, stated rather than hidden:
  * Only circuit genes and genome instance arguments carry typed expressions. Key-value (rule and
    regulator) genes hold strings in the closed action DSL and trigger grammar; they are not typed
    here.
  * Value-level checks stay in sema: division by an expression that evaluates to 0, non-finite
    values, negative durations, integrality of `int` arguments.
  * One known divergence: sema gives a function call whose value is exactly 0.0 (for example
    `sqrt(0)`) the Zero dimension; this pass types every call Scalar. tests/test_typecheck.py
    pins the divergence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional

from . import ast as A

SCALAR, DURATION, ZERO = "Scalar", "Duration", "Zero"

# function -> number of arguments (all functions take Scalar arguments and return Scalar)
FUNCTIONS = {"pi": 0, "phi": 0, "sqrt": 1}

# declared parameter type -> type of the parameter inside the gene body (rule T-PARAM)
PARAM_TYPES = {"angle": SCALAR, "int": SCALAR, "duration": DURATION}


@dataclass(frozen=True)
class TypingIssue:
    rule: str          # the rule of docs/TYPING.md that was violated, e.g. "T-ADD"
    pos: A.Pos
    message: str

    def __str__(self) -> str:
        return f"{self.pos}: {self.rule}: {self.message}"


@dataclass
class TypeReport:
    organism: str
    lang_version: str
    issues: List[TypingIssue] = field(default_factory=list)
    genes: List[dict] = field(default_factory=list)
    instances: List[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        """The typed AST as plain data (sorted keys when dumped), for fixtures and the CLI."""
        return {
            "schema": "dnalang.typed_ast.v1",
            "organism": self.organism,
            "lang_version": self.lang_version,
            "ok": self.ok,
            "issues": [{"rule": i.rule, "pos": str(i.pos), "message": i.message} for i in self.issues],
            "genes": self.genes,
            "instances": self.instances,
        }


class _Fail(Exception):
    def __init__(self, issue: TypingIssue):
        self.issue = issue


def render(e: A.Expr) -> str:
    """Canonical text of an expression: exact rationals, explicit parentheses, seconds for durations."""
    if isinstance(e, A.Const):
        ex = e.exact if e.exact is not None else Fraction(e.value).limit_denominator()
        return f"{ex} s" if e.dim == "duration" else str(ex)
    if isinstance(e, A.ParamRef):
        return e.name
    if isinstance(e, A.BinOp):
        return f"({render(e.left)} {e.op} {render(e.right)})"
    if isinstance(e, A.Call):
        return f"{e.name}({', '.join(render(a) for a in e.args)})"
    raise TypeError(f"not an expression: {e!r}")


def type_of(e: A.Expr, env: Dict[str, str]) -> str:
    """The type of `e` under `env` (parameter name -> type), or raise _Fail naming the rule."""
    if isinstance(e, A.Const):                                    # T-NUM
        if e.dim == "duration":
            return DURATION
        return ZERO if (e.exact is not None and e.exact == 0) or e.value == 0 else SCALAR
    if isinstance(e, A.ParamRef):                                 # T-PARAM
        if e.name not in env:
            raise _Fail(TypingIssue("T-PARAM", e.pos, f"unknown parameter '{e.name}'"))
        return env[e.name]
    if isinstance(e, A.Call):                                     # T-CALL
        if e.name not in FUNCTIONS:
            raise _Fail(TypingIssue("T-CALL", e.pos, f"unknown function '{e.name}'"))
        if len(e.args) != FUNCTIONS[e.name]:
            raise _Fail(TypingIssue("T-CALL", e.pos, f"'{e.name}' takes {FUNCTIONS[e.name]} argument(s), "
                                                     f"got {len(e.args)}"))
        for a in e.args:
            if type_of(a, env) == DURATION:
                raise _Fail(TypingIssue("T-CALL", e.pos, f"'{e.name}' takes a dimensionless argument, "
                                                         "got Duration"))
        return SCALAR
    if isinstance(e, A.BinOp):
        a, b = type_of(e.left, env), type_of(e.right, env)
        if e.op in "+-":                                          # T-ADD (also binary and unary minus)
            if a == ZERO:
                return b
            if b == ZERO or a == b:
                return a
            raise _Fail(TypingIssue("T-ADD", e.pos, f"cannot combine {a} and {b} with '{e.op}'"))
        if e.op == "*":                                           # T-MUL
            if a == DURATION and b == DURATION:
                raise _Fail(TypingIssue("T-MUL", e.pos, "cannot multiply two durations"))
            if DURATION in (a, b):
                return DURATION
            return ZERO if ZERO in (a, b) else SCALAR
        if e.op == "/":                                           # T-DIV
            if b == ZERO:
                raise _Fail(TypingIssue("T-DIV", e.pos, "division by the literal zero"))
            if b == DURATION:
                if a in (DURATION, ZERO):
                    return SCALAR
                raise _Fail(TypingIssue("T-DIV", e.pos, f"cannot divide {a} by Duration"))
            return a                                              # Duration/Scalar, Zero/Scalar, Scalar/Scalar
    raise TypeError(f"not an expression: {e!r}")


def _typed(e: A.Expr, env: Dict[str, str], issues: List[TypingIssue]) -> dict:
    try:
        return {"expr": render(e), "type": type_of(e, env)}
    except _Fail as f:
        issues.append(f.issue)
        return {"expr": render(e), "type": None}


def typecheck(org: A.Organism) -> TypeReport:
    """Type every expression in the organism's circuit genes and genome instances."""
    rep = TypeReport(org.name, getattr(org, "lang_version", "0.4"))
    genes = {g.name: g for g in org.genes}
    for g in org.genes:
        env = {p.name: PARAM_TYPES[p.type] for p in g.params}
        stmts = []
        for s in g.body:
            if isinstance(s, A.Gate):                             # T-GATE
                args = []
                for a in s.args:
                    t = _typed(a, env, rep.issues)
                    if t["type"] == DURATION:
                        rep.issues.append(TypingIssue("T-GATE", getattr(a, "pos", s.pos),
                                                      f"gate '{s.op}' takes an angle, got Duration"))
                    args.append(t)
                stmts.append({"kind": "gate", "op": s.op, "args": args, "qubits": list(s.qubits)})
            elif isinstance(s, A.Wait):                           # T-WAIT
                t = _typed(s.duration, env, rep.issues)
                if t["type"] == SCALAR:
                    rep.issues.append(TypingIssue("T-WAIT", getattr(s.duration, "pos", s.pos),
                                                  "wait takes a Duration, got Scalar"))
                stmts.append({"kind": "wait", "duration": t, "qubits": list(s.qubits)})
            elif isinstance(s, A.Echo):
                stmts.append({"kind": "echo", "pauli": s.pauli, "qubits": list(s.qubits)})
            elif isinstance(s, A.Measure):
                stmts.append({"kind": "measure", "qubit": s.qubit, "cbit": s.cbit})
            elif isinstance(s, A.Barrier):
                stmts.append({"kind": "barrier", "qubits": list(s.qubits)})
        rep.genes.append({"name": g.name, "params": [{"name": p.name, "declared": p.type,
                                                      "type": PARAM_TYPES[p.type]} for p in g.params],
                          "ports": list(g.ports), "body": stmts})
    for inst in org.genome:                                       # T-INST
        g = genes.get(inst.gene)
        args = []
        for i, a in enumerate(inst.args):
            t = _typed(a, {}, rep.issues)
            p: Optional[A.Param] = g.params[i] if g is not None and i < len(g.params) else None
            if p is not None and t["type"] is not None:
                want = PARAM_TYPES[p.type]
                if want == DURATION and t["type"] == SCALAR:
                    rep.issues.append(TypingIssue("T-INST", getattr(a, "pos", inst.pos),
                                                  f"parameter '{p.name}' takes a Duration, got Scalar"))
                elif want == SCALAR and t["type"] == DURATION:
                    rep.issues.append(TypingIssue("T-INST", getattr(a, "pos", inst.pos),
                                                  f"parameter '{p.name}' ({p.type}) takes a Scalar, got Duration"))
            args.append(dict(t, param=p.name if p is not None else None))
        rep.instances.append({"gene": inst.gene, "args": args, "qubits": list(inst.qubits)})
    return rep
