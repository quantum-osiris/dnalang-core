"""Pre-execution invariance audit: can a sweep over this parameter measure anything at all?

Before shots are spent sweeping a circuit parameter, check whether the outcome distribution
depends on it. Each angle argument of the genome is kept exact and symbolic (``pi()``,
``sqrt``, decimal constants as rationals), the noiseless statevector is computed in SymPy,
and every measured-outcome probability is differentiated with respect to the parameter. If
dP/dθ is identically zero for every outcome, no metric computed from counts can move when θ
is swept, on any device, and a "peak" in such a sweep is noise: a mathematical identity, not
physics (governance directive 1).

That derivative is taken in exact arithmetic, but a circuit is lowered to float64 angles, and
float64 does not cancel the way exact numbers do: ``t + 0.3 - 0.1 - 0.2 - t`` is exactly 0, yet
at t = 1e15 it lowers to -0.125 rad. So an "invariant" verdict is given only if it also holds for
the angles ``lower`` emits. An argument that lowering computes without rounding (θ times a power
of two) is modelled as it is; any other argument that involves θ becomes an unknown of its own,
and the outcomes must not depend on that unknown either. A constant argument whose float64 value
is more than ``ANGLE_TOL`` away from its exact value is audited at the float64 value. When the
exact identity holds but the lowered angles break it, the verdict is "undetermined" and the proof
names a θ at which the outcomes move and by how much. Lowering itself is not changed by any of this.

The case this exists for: RY(θ) applied to both halves of a Bell pair leaves |Φ+⟩ unchanged,
so the θ_lock = 51.843° sweep measured nothing (retracted).

Scope, stated rather than hidden:
  * noiseless and unitary. A delay is the identity, so duration parameters are reported as
    not audited: whatever they do happens only under noise. Integer parameters are discrete
    and are not audited either.
  * measurements must be terminal (no gate on a qubit after it is measured).
  * a constant angle's ordinary rounding (at most ``ANGLE_TOL`` rad) is ignored, and θ is assumed to be
    far from the overflow and underflow limits of float64.
  * the symbolic statevector is exponential in the number of qubits, so circuits larger than
    ``max_qubits`` are not audited.
  * a parameter shared by several genome instances is audited once tied (every instance
    moves together, as a sweep usually does) and once per instance.

Requires SymPy: ``pip install 'dnalang[sym]'``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import ast as A
from .sema import SemaError, TypedValue, check, eval_typed_expr
from .timing import coerce_exact_seconds

# Generic angles (radians) at which a derivative is evaluated before any simplification is
# attempted. A nonzero value at any of them proves dependence; fixed for reproducibility.
SCREEN_POINTS = ("0.37", "1.13", "2.29", "3.71", "4.43", "5.81", "6.07")
ZERO = 1e-20          # |dP/dθ| below this, evaluated to 30 digits, counts as zero at that point
ANGLE_TOL = 1e-9      # rad; a constant angle whose float64 value is further than this from exact is not exact
# Where the lowered angles are evaluated when exact and float64 arithmetic may disagree: ordinary sweep
# values, then magnitudes at which float64 has fewer and fewer digits left for the constants.
WITNESS_POINTS = (0.37, 1.13, 2.29, 3.71, 1e3, 1e6, 1e9, 1e12, 1e15)


@dataclass
class Finding:
    param: str        # gene.param, with the instance or "all instances" when a gene repeats
    verdict: str      # "invariant" | "depends" | "undetermined"
    proof: str        # how the verdict was reached


@dataclass
class Audit:
    n_qubits: int = 0
    findings: List[Finding] = field(default_factory=list)
    not_audited: List[str] = field(default_factory=list)
    skipped: Optional[str] = None      # why the audit could not run at all

    def invariant(self) -> List[Finding]:
        return [f for f in self.findings if f.verdict == "invariant"]

    def undetermined(self) -> List[Finding]:
        return [f for f in self.findings if f.verdict == "undetermined"]


class _Skip(Exception):
    pass


def _exact(e: A.Expr, env: Dict[str, object]):
    """Exact SymPy value of an expression (``sema.eval_expr`` evaluates to floats)."""
    import sympy as sp
    if isinstance(e, A.Const):
        return sp.Rational(repr(float(e.value)))
    if isinstance(e, A.ParamRef):
        return env[e.name]
    if isinstance(e, A.BinOp):
        a, b = _exact(e.left, env), _exact(e.right, env)
        if e.op == "+": return a + b
        if e.op == "-": return a - b
        if e.op == "*": return a * b
        if e.op == "/": return a / b
    if isinstance(e, A.Call):
        args = [_exact(x, env) for x in e.args]
        if e.name == "pi": return sp.pi
        if e.name == "phi": return (1 + sp.sqrt(5)) / 2
        if e.name == "sqrt": return sp.sqrt(*args)
    raise SemaError(f"unhandled expression {e!r}")


def _matrix(name: str, args: list):
    import sympy as sp
    j, half = sp.I, sp.Rational(1, 2)
    if name in ("rx", "ry"):
        c, s = sp.cos(args[0] * half), sp.sin(args[0] * half)
        return ((c, -j * s), (-j * s, c)) if name == "rx" else ((c, -s), (s, c))
    if name == "rz":
        return ((sp.exp(-j * args[0] * half), 0), (0, sp.exp(j * args[0] * half)))
    r = 1 / sp.sqrt(2)
    return {
        "h": ((r, r), (r, -r)), "x": ((0, 1), (1, 0)), "y": ((0, -j), (j, 0)),
        "z": ((1, 0), (0, -1)), "s": ((1, 0), (0, j)), "t": ((1, 0), (0, sp.exp(j * sp.pi / 4))),
        "sx": ((half * (1 + j), half * (1 - j)), (half * (1 - j), half * (1 + j))),
    }[name]


# ── what lowering computes for an argument, as a function of θ ────────────────
#
# A shape is ("const", float, dim) or ("scaled", k, base): k * base with k a signed power of two, so the
# product is exact in float64. ``base`` is "theta", or a key for an expression that float64 rounds.

def _pow2(x: float) -> bool:
    return x != 0 and math.isfinite(x) and abs(math.frexp(x)[0]) == 0.5


class _Lowered:
    """The arguments lowering computes, in symbols: "theta" is θ, and every expression float64 rounds gets
    a symbol of its own. ``rounded`` keeps those expressions so that they can be evaluated."""

    def __init__(self, theta):
        self.symbols: dict = {"theta": theta}
        self.rounded: dict = {}              # key -> (expression, env, swept)

    def arg(self, e: A.Expr, env: Dict[str, TypedValue], swept: set):
        import sympy as sp
        shape = _shape(e, env, swept, self.rounded)
        if shape[0] == "const":
            return sp.Rational(shape[1])
        if shape[2] not in self.symbols:
            self.symbols[shape[2]] = sp.Symbol(f"phi{len(self.symbols)}", real=True)
        return sp.Rational(shape[1]) * self.symbols[shape[2]]


def _involves(e: A.Expr, swept: set) -> bool:
    return any(isinstance(n, A.ParamRef) and n.name in swept for n in _walk(e))


def _shape(e: A.Expr, env: Dict[str, TypedValue], swept: set, rounded: dict):
    """The shape of ``e`` where the parameters in ``swept`` are θ and ``env`` holds the others as lowering
    has them. Each rounded expression is entered in ``rounded`` as key -> (expression, env, swept)."""
    if not _involves(e, swept):
        v = eval_typed_expr(e, env)
        return ("const", v.value, v.dim)
    if isinstance(e, A.ParamRef):
        return ("scaled", 1.0, "theta")
    args = [e.left, e.right] if isinstance(e, A.BinOp) else list(e.args)
    parts = [_shape(a, env, swept, rounded) for a in args]
    op = e.op if isinstance(e, A.BinOp) else e.name
    if isinstance(e, A.BinOp):
        a, b = parts
        ka, kb = (p[1] for p in parts)
        if a[0] == b[0] == "const" and not (op == "/" and kb == 0):       # θ cancelled inside an operand
            return ("const", {"+": ka + kb, "-": ka - kb, "*": ka * kb}[op] if op != "/" else ka / kb, "scalar")
        if op in "+-":
            sign = 1.0 if op == "+" else -1.0
            if b[0] == "const" and kb == 0:
                return a
            if a[0] == "const" and ka == 0:
                return ("scaled", sign * kb, b[2])
            if a[0] == b[0] == "scaled" and a[2] == b[2]:
                k = ka + sign * kb
                if k == 0:
                    return ("const", 0.0, "zero")
                if _pow2(k):
                    return ("scaled", k, a[2])
        elif op == "*":
            for (c, x) in ((a, b), (b, a)):
                if c[0] == "const" and c[1] == 0:
                    return ("const", 0.0, "zero")
                if c[0] == "const" and _pow2(c[1]) and x[0] == "scaled":
                    return ("scaled", c[1] * x[1], x[2])
        elif op == "/" and b[0] == "const" and _pow2(kb) and a[0] == "scaled":
            return ("scaled", ka / kb, a[2])
        if op in "+*":
            parts = sorted(parts, key=repr)           # float64 + and * commute
    key = (op, *parts)
    rounded.setdefault(key, (e, env, swept))
    return ("scaled", 1.0, key)


def _walk(e: A.Expr):
    yield e
    for c in ((e.left, e.right) if isinstance(e, A.BinOp) else e.args if isinstance(e, A.Call) else ()):
        yield from _walk(c)


def _lowered_at(rounded: dict, x: float) -> Optional[Dict[tuple, float]]:
    """The float64 value of every rounded expression at θ = x, by the code that lowers them; None where
    the program cannot be lowered (a division by zero, the root of a negative number, an overflow)."""
    out = {}
    theta = TypedValue(x, coerce_exact_seconds(x), "scalar")
    for key, (e, env, swept) in rounded.items():
        try:
            out[key] = eval_typed_expr(e, {**env, **{n: theta for n in swept}}).value
        except (SemaError, OverflowError):
            return None
        if not math.isfinite(out[key]):
            return None
    return out


def _ops(org: A.Organism, bind: Dict[Tuple[int, str], object], lowered: Optional[_Lowered] = None) -> list:
    """The genome as (gate, qubits, exact args); ``bind`` overrides (instance, param) values.
    Waits and barriers are dropped: on a noiseless statevector both are the identity. With ``lowered``,
    arguments that involve a bound parameter are the ones lowering computes."""
    import sympy as sp
    genes = {g.name: g for g in org.genes}
    ops = []

    def arg(a: A.Expr, env: dict, tenv: Dict[str, TypedValue], swept: set):
        if not _involves(a, swept):
            exact, emitted = _exact(a, env), eval_typed_expr(a, tenv).value
            return exact if abs(float(sp.N(exact, 30)) - emitted) <= ANGLE_TOL else sp.Rational(emitted)
        return _exact(a, env) if lowered is None else lowered.arg(a, tenv, swept)

    for k, inst in enumerate(org.genome):
        g = genes[inst.gene]
        env = {p.name: bind[(k, p.name)] if (k, p.name) in bind else _exact(a, {})
               for p, a in zip(g.params, inst.args)}
        tenv = {p.name: eval_typed_expr(a, {}) for p, a in zip(g.params, inst.args)}
        swept = {p.name for p in g.params if (k, p.name) in bind}
        port = dict(zip(g.ports, inst.qubits))
        for s in g.body:
            if isinstance(s, A.Gate):
                ops.append((s.op, tuple(port[q] for q in s.qubits), [arg(a, env, tenv, swept) for a in s.args]))
            elif isinstance(s, A.Echo):
                ops += [(s.pauli.lower(), (port[q],), []) for q in s.qubits]
            elif isinstance(s, A.Measure):
                ops.append(("measure", (port[s.qubit],), []))
    return ops


def _distribution(ops: list, qubits: List[int]) -> dict:
    """Exact outcome probabilities of the measured qubits (all qubits if none is measured)."""
    import sympy as sp
    pos = {q: i for i, q in enumerate(qubits)}
    dim = 1 << len(qubits)
    psi = [sp.Integer(0)] * dim
    psi[0] = sp.Integer(1)
    measured: List[int] = []
    for name, qs, args in ops:
        if name == "measure":
            measured.append(pos[qs[0]])
            continue
        if any(pos[q] in measured for q in qs):
            raise _Skip(f"'{name}' acts on qubit {qs[0]} after it is measured (mid-circuit measurement)")
        b = [1 << pos[q] for q in qs]
        if name == "cx":
            for i in range(dim):
                if i & b[0] and not i & b[1]:
                    psi[i], psi[i | b[1]] = psi[i | b[1]], psi[i]
        elif name == "cz":
            for i in range(dim):
                if i & b[0] and i & b[1]:
                    psi[i] = -psi[i]
        elif name == "swap":
            for i in range(dim):
                if i & b[0] and not i & b[1]:
                    j = (i ^ b[0]) | b[1]
                    psi[i], psi[j] = psi[j], psi[i]
        else:
            (m00, m01), (m10, m11) = _matrix(name, args)
            for i in range(dim):
                if not i & b[0]:
                    a0, a1 = psi[i], psi[i | b[0]]
                    psi[i], psi[i | b[0]] = m00 * a0 + m01 * a1, m10 * a0 + m11 * a1
    keep = measured or list(range(len(qubits)))
    probs: dict = {}
    for i, amp in enumerate(psi):
        if amp != 0:
            key = tuple((i >> m) & 1 for m in keep)
            probs[key] = probs.get(key, 0) + sp.expand(amp * sp.conjugate(amp))
    return probs


def _verdict(probs: dict, theta) -> Tuple[str, str]:
    """Whether any outcome depends on ``theta``. Other free symbols are unknowns: a dependence at any value
    of them counts, and invariance must hold at every value."""
    import sympy as sp
    others = sorted({s for p in probs.values() for s in sp.sympify(p).free_symbols} - {theta}, key=str)
    generic = {s: sp.Rational(97 * i + 41, 89 + i) for i, s in enumerate(others, 1)}
    derivs = [(k, sp.diff(p, theta)) for k, p in probs.items()]
    derivs = [(k, dp) for k, dp in derivs if dp != 0]
    if not derivs:
        return "invariant", "dP/dθ is exactly 0 for every outcome"
    for key, dp in derivs:
        for x in SCREEN_POINTS:
            v = complex(dp.subs({theta: sp.Rational(x), **generic}).evalf(30))
            if abs(v) > ZERO:
                bits = "".join(map(str, key))
                return "depends", f"dP({bits})/dθ = {v.real:.3g} at θ = {x}"
    for key, dp in derivs:
        if sp.simplify(dp) == 0:
            continue
        same = dp.equals(0)
        if same is False:
            return "depends", f"dP({''.join(map(str, key))})/dθ is not identically 0"
        if same is None:
            return "undetermined", (f"dP/dθ vanished at {len(SCREEN_POINTS)} points "
                                    "but SymPy could not prove it is 0")
    return "invariant", "dP/dθ simplifies to 0 for every outcome"


def _audit_one(org: A.Organism, at: List[Tuple[int, str]], qubits: List[int], theta) -> Tuple[str, str]:
    """The verdict for sweeping the given (instance, param) slots together."""
    import sympy as sp
    bind = {slot: theta for slot in at}
    exact_ops = _ops(org, bind)
    verdict, proof = _verdict(_distribution(exact_ops, qubits), theta)
    lowered = _Lowered(theta)
    ops = _ops(org, bind, lowered)
    if all(sp.expand(a - b) == 0 for (_, _, xs), (_, _, ys) in zip(exact_ops, ops) for a, b in zip(xs, ys)):
        return verdict, proof                       # lowering computes these very angles

    # Float64 rounds an argument. First the values lowering really emits, at each witness θ.
    points = []
    for x in WITNESS_POINTS:
        emitted = _lowered_at(lowered.rounded, x)
        if emitted is not None:
            points.append((x, {theta: sp.Rational(x), **{sym: sp.Rational(emitted[key])
                                                         for key, sym in lowered.symbols.items() if key != "theta"}}))
    if verdict == "depends":
        angles = {tuple(sp.sympify(a).subs(values) for _, _, xs in ops for a in xs) for _, values in points}
        if len(angles) != 1:
            return verdict, proof
        return "undetermined", ("the outcomes depend on θ in exact arithmetic, but the lowered float64 angles were the "
                                f"same at every θ tried, from {points[0][0]:g} to {points[-1][0]:g}")
    probs = _distribution(ops, qubits)
    if all(_verdict(probs, s)[0] == "invariant" for s in lowered.symbols.values()):
        return "invariant", "dP/dθ is 0 for every outcome, however float64 rounds the lowered angles"

    moved, first = (0.0, None, None), None
    for x, values in points:
        now = {k: float(sp.re(sp.sympify(p).subs(values).evalf(30))) for k, p in probs.items()}
        first = first or (x, now)
        for k, p in now.items():
            if abs(p - first[1][k]) > moved[0]:
                moved = (abs(p - first[1][k]), x, k)
    if moved[0] > ANGLE_TOL:
        bits = "".join(map(str, moved[2]))
        return "undetermined", (f"dP/dθ is 0 in exact arithmetic, but not for the float64 angles this circuit lowers to: "
                                f"P({bits}) moves by {moved[0]:.3g} between θ = {first[0]:g} and θ = {moved[1]:g}")
    return "undetermined", ("dP/dθ is 0 in exact arithmetic, but float64 rounds the lowered angles and it could not be "
                            "proven that they still cancel")


def audit(org: A.Organism, *, max_qubits: int = 8) -> Audit:
    """Audit every angle parameter of the genome; see the module docstring for the scope."""
    try:
        import sympy as sp
    except ImportError:
        return Audit(skipped="SymPy is not installed (pip install 'dnalang[sym]')")
    diag = check(org)
    if not diag.ok():
        raise SemaError("; ".join(diag.errors))
    genes = {g.name: g for g in org.genes}
    qubits = sorted({q for inst in org.genome for q in inst.qubits})
    out = Audit(n_qubits=len(qubits))
    slots: Dict[Tuple[str, str], List[int]] = {}
    for k, inst in enumerate(org.genome):
        for p in genes[inst.gene].params:
            if p.type == "angle":
                slots.setdefault((inst.gene, p.name), []).append(k)
            else:
                why = "a delay is the identity without noise" if p.type == "duration" else "discrete"
                note = f"{inst.gene}.{p.name} ({p.type}: {why})"
                if note not in out.not_audited:
                    out.not_audited.append(note)
    if not slots:
        return out
    if len(qubits) > max_qubits:
        out.skipped = f"{len(qubits)} qubits > max_qubits={max_qubits} (the symbolic statevector is exponential)"
        return out
    theta = sp.Symbol("theta", real=True)
    runs = []
    for (gene, p), ks in slots.items():
        if len(ks) > 1:
            runs.append((f"{gene}.{p} (all {len(ks)} instances)", p, ks))
        runs += [(f"{gene}.{p}" + (f" (instance {k})" if len(ks) > 1 else ""), p, [k]) for k in ks]
    for label, p, ks in runs:
        try:
            verdict, proof = _audit_one(org, [(k, p) for k in ks], qubits, theta)
        except _Skip as e:
            out.skipped = str(e)
            out.findings = []
            return out
        out.findings.append(Finding(label, verdict, proof))
    return out
