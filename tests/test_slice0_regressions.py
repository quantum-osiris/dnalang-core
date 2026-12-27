"""Permanent regressions for the six boundary defects reproduced in the 2026-12-19 audit of 2f3789ff.

Each defect has the audit's own case first, then the cases around it. The hash fixtures at the end hold what
the repairs must not move: circuit bytes, rule and regulation hashes, and ledger preimages.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from dnalang import Ledger, check, lower, parse
from dnalang.action_dsl import (EXPR_OPS, EXPRESSIONS, OPS, STATEMENTS, Context, DSLError, Interpreter,
                                parse_sexpr, run_action, to_sexpr, validate)
from dnalang.evolve.loop import GAConfig, InfeasibleSpace, evolve
from dnalang.evolve.space import DDSpace
from dnalang.ledger import LedgerIntegrityError
from dnalang.ledger_version import JCSLedger, append_versioned
from dnalang.regulation import METRIC_ABSENT, METRIC_INVALID, Trigger
from dnalang.rules_ir import LowerError, lower_regulation, lower_rules
from dnalang.semantics import run_regulation

REPO = Path(__file__).resolve().parents[1]


# ── P0-1: the invariance audit and the lowered circuit use one arithmetic ─────

def ramsey(angle, value="0.2"):
    return parse("organism X { gene g(t: angle) on q { helix q; twist(%s) q; helix q; cleave q -> c; } "
                 "genome { g(%s) @ [0]; } }" % (angle, value))


def pair(first, second):
    return parse("organism X { gene g(t: angle) on a, b { helix a; bond a, b; fold(%s) a; fold(%s) b; "
                 "cleave a -> c; cleave b -> d; } genome { g(0.2) @ [0, 1]; } }" % (first, second))


def verdict(org):
    pytest.importorskip("sympy")
    from dnalang.invariance import audit
    (f,) = audit(org).findings
    return f


def rz(org):
    (op,) = [o for o in lower(org).ops if o.name == "rz"]
    return op.params[0]


def test_p0_1_cancelled_angle_is_not_certified_invariant():
    expr = "t + 0.3 - 0.1 - 0.2 - t"
    high, low = rz(ramsey(expr, "1000000000000000")), rz(ramsey(expr, "0.2"))
    assert (high, low) == (-0.125, 0.0)                       # lowering is not changed by the repair
    moved = abs(math.sin(high / 2) ** 2 - math.sin(low / 2) ** 2)
    assert moved == pytest.approx(0.003901166385335473, abs=1e-15)
    for value in ("0.2", "1000000000000000"):
        f = verdict(ramsey(expr, value))
        assert f.verdict == "undetermined" and "moves by 0.0039" in f.proof


def test_p0_1_cli_does_not_report_an_identity_it_cannot_certify(tmp_path, capsys):
    pytest.importorskip("sympy")
    from dnalang.cli import main
    f = tmp_path / "x.dna"
    f.write_text("organism X { gene g(t: angle) on q { helix q; twist(t + 0.3 - t) q; helix q; cleave q -> c; } "
                 "genome { g(0.2) @ [0]; } }")
    assert main(["check", str(f), "--invariance"]) == 2        # could not certify; 1 would mean "an identity"
    assert "undetermined" in capsys.readouterr().out


@pytest.mark.parametrize("expr", ["t - t", "2*t/2 - t", "t*3 - 3*t", "0*t", "t*4 - 2*t - 2*t"])
def test_p0_1_cancellations_float64_does_exactly_stay_invariant(expr):
    assert verdict(ramsey(expr)).verdict == "invariant"


@pytest.mark.parametrize("a,b", [("t", "t"), ("t*pi()/180", "t*pi()/180"), ("pi()*t", "t*pi()"), ("t/3", "t/3")])
def test_p0_1_equal_angles_stay_invariant_however_they_are_rounded(a, b):
    assert verdict(pair(a, b)).verdict == "invariant"


@pytest.mark.parametrize("expr,want", [("t", "depends"), ("t/3", "depends"), ("sqrt(t)", "depends"),
                                       ("(0.3 - 0.1 - 0.2)*t", "undetermined"), ("t + 0.3 - t", "undetermined")])
def test_p0_1_related_expressions(expr, want):
    assert verdict(ramsey(expr)).verdict == want


def test_p0_1_two_angles_that_round_differently_are_not_certified():
    assert verdict(pair("t*3/3", "t")).verdict == "undetermined"


def test_p0_1_a_constant_float64_gets_wrong_is_audited_at_its_lowered_value():
    pytest.importorskip("sympy")
    import sympy as sp

    from dnalang.invariance import _ops
    org = ramsey("1000000000000000 + 0.3 - 1000000000000000 + 0*t")
    (arg,) = [a[0] for name, _, a in _ops(ramsey("1000000000000000 + 0.3 - 1000000000000000"), {}) if name == "rz"]
    assert arg == sp.Rational(1, 4) and rz(org) == 0.25        # not 3/10


def test_p0_1_model_matches_lowering_on_random_expressions():
    """The model of an argument, evaluated at a value of the parameter, is the number lowering emits."""
    pytest.importorskip("sympy")
    import sympy as sp

    from dnalang.invariance import _Lowered, _lowered_at
    from dnalang.sema import TypedValue
    rng = random.Random(20261219)

    def expr(depth):
        if depth == 0 or rng.random() < 0.2:
            return rng.choice(["t", "t", "0.1", "0.3", "2", "0.5", "3", "0", "pi()"])
        return f"({expr(depth - 1)} {rng.choice('+-*')} {expr(depth - 1)})" if rng.random() < 0.8 \
            else f"({expr(depth - 1)} / {rng.choice(['2', '3', '0.25'])})"

    checked = 0
    for _ in range(400):
        text = expr(3)
        if "t" not in text:
            continue
        gate = next(s for s in ramsey(text).genes[0].body if getattr(s, "op", "") == "rz")
        theta = sp.Symbol("theta", real=True)
        low = _Lowered(theta)
        model = sp.sympify(low.arg(gate.args[0], {"t": TypedValue.from_scalar(1.0)}, {"t"}))
        for x in ("0.37", "1000000.0", "1000000000000000"):
            want = rz(ramsey(text, x))
            emitted = _lowered_at(low.rounded, float(x))
            values = {s: sp.Rational(float(x) if k == "theta" else emitted[k]) for k, s in low.symbols.items()}
            assert model.subs(values) == sp.Rational(want), (text, x)
            checked += 1
    assert checked > 600


# ── P0-2: a missing or invalid metric never satisfies a trigger ───────────────

def test_p0_2_missing_metric_does_not_fire():
    t = Trigger.parse("when x < 1")
    assert t.fires(2, {}, set(), set()) is False
    assert t.fires(2, {"x": 2.0}, set(), set()) is False and t.fires(2, {"x": 0.5}, set(), set()) is True
    assert t.decide(2, {}, set(), set()).denied == METRIC_ABSENT


@pytest.mark.parametrize("op", ["<", "<=", "==", ">=", ">"])
@pytest.mark.parametrize("value,why", [(None, METRIC_ABSENT), (float("nan"), METRIC_INVALID), (float("inf"), METRIC_INVALID),
                                       (-float("inf"), METRIC_INVALID), (True, METRIC_INVALID), ("0", METRIC_INVALID)])
def test_p0_2_no_operator_is_satisfied_by_unusable_data(op, value, why):
    for bound in (-1, 0, 1):
        d = Trigger.parse(f"when x {op} {bound}").decide(1, {"x": value}, set(), set())
        assert d == (False, why)


def test_p0_2_error_trigger_and_the_replay_mode():
    assert not Trigger.parse("on_error").fires(1, {}, set(), set())
    assert Trigger.parse("on_error").decide(1, {"last_error": float("inf")}, set(), set()) == (False, METRIC_INVALID)
    assert Trigger.parse("when x < 1").fires(1, {}, set(), set(), missing_metrics="zero")
    with pytest.raises(ValueError, match="missing_metrics"):
        Trigger.parse("continuous").fires(1, {}, set(), set(), missing_metrics="")


REGULATOR = 'organism r {{ gene a {{ id: "{id}", trigger: "{trigger}", action: "(emit x)" }} }}'


def test_p0_2_simulate_cli(tmp_path, capsys):
    from dnalang.cli import main
    dna, series = tmp_path / "r.dna", tmp_path / "m.json"
    dna.write_text(REGULATOR.format(id="A", trigger="when load < 1"))
    series.write_text("[{}]")

    def trace(*extra):
        assert main(["simulate", str(dna), "--metrics", str(series), *extra]) == 0
        return json.loads(capsys.readouterr().out.rsplit("// sha256", 1)[0])
    new, old = trace(), trace("--missing-metrics", "zero")
    assert new["ticks"][0]["expressed"] == [] and new["ticks"][0]["denied"] == {"A": METRIC_ABSENT}
    assert old["ticks"][0]["expressed"] == ["A"] and "denied" not in old["ticks"][0]
    assert (new["schema"], old["schema"]) == ("dnalang.regulation_trace.v2", "dnalang.regulation_trace.v1")


# ── P0-3: concurrent writers never fork the chain ─────────────────────────────

def _writer(path, kind, start, n):
    ledger = (JCSLedger if kind == "jcs" else Ledger)(Path(path))
    start.wait(60)
    for k in range(n):
        if kind == "jcs":
            append_versioned(ledger, "w", {"k": k}, version=3)
        else:
            ledger.append("w", {"k": k})


@pytest.mark.parametrize("kinds", [["base"] * 4, ["base", "jcs", "base", "jcs"]], ids=["base", "mixed"])
def test_p0_3_processes_appending_at_once_keep_one_chain(tmp_path, kinds):
    ctx = multiprocessing.get_context("spawn")
    path, start, n = tmp_path / "runs.jsonl", ctx.Barrier(len(kinds)), 25
    ps = [ctx.Process(target=_writer, args=(str(path), kind, start, n)) for kind in kinds]
    for p in ps:
        p.start()
    for p in ps:
        p.join(120)
    assert [p.exitcode for p in ps] == [0] * len(kinds)
    assert JCSLedger(path).verify() is None and len(list(JCSLedger(path))) == len(kinds) * n
    if "jcs" not in kinds:
        assert Ledger(path).verify() is None


def test_p0_3_two_instances_that_would_read_the_same_tip(tmp_path, monkeypatch):
    """The audit's probe: hold one writer between reading the tip and writing, and start another."""
    import threading
    path = tmp_path / "runs.jsonl"
    first, second = Ledger(path), Ledger(path)
    read, go = threading.Event(), threading.Event()
    tip = first._last_hash

    def slow_tip():
        h = tip()
        read.set()
        go.wait(10)
        return h
    monkeypatch.setattr(first, "_last_hash", slow_tip)
    a = threading.Thread(target=lambda: first.append("a", {}))
    b = threading.Thread(target=lambda: second.append("b", {}))
    a.start()
    assert read.wait(10)
    b.start()
    b.join(0.3)
    assert b.is_alive() and list(second) == []                # the second writer waits for the whole append
    go.set()
    a.join(10)
    b.join(10)
    assert second.verify() is None and [e["kind"] for e in second] == ["a", "b"]


def test_p0_3_torn_tail_is_refused_and_left_as_it_was(tmp_path):
    L = Ledger(tmp_path / "runs.jsonl")
    L.append("a", {"n": 1})
    whole = L.path.read_bytes()
    for torn in (whole[:-1], whole + b'{"kind":"b"'):
        L.path.write_bytes(torn)
        with pytest.raises(LedgerIntegrityError, match="no trailing newline"):
            L.append("b", {})
        assert L.path.read_bytes() == torn


def test_p0_3_a_record_that_cannot_be_written_whole_is_taken_back(tmp_path, monkeypatch):
    import dnalang.ledger as mod
    L = Ledger(tmp_path / "runs.jsonl")
    L.append("a", {"n": 1})
    before, real, calls = L.path.read_bytes(), mod.os.write, []

    def full_disk(fd, data):
        calls.append(1)
        if len(calls) > 1:
            raise OSError(28, "No space left on device")
        return real(fd, bytes(data)[:7])
    monkeypatch.setattr(mod.os, "write", full_disk)
    with pytest.raises(OSError, match="No space"):
        L.append("b", {})
    monkeypatch.undo()
    assert L.path.read_bytes() == before
    L.append("b", {})
    assert L.verify() is None


# ── P1-1: every operator's operands are checked before anything runs ──────────

def test_p1_1_missing_operand_is_a_diagnostic_not_a_crash():
    with pytest.raises(DSLError, match=r"'emit' takes 1 operand\(s\), got 0 \(at column 1 of the action\)"):
        validate(parse_sexpr("(emit)"))
    with pytest.raises(DSLError):
        run_action("(emit)", "01")
    assert run_action("(emit ok)", "01").emits == ["ok"]


GOOD = {"stmt": "(emit s)", "expr": "(last)", "name": "n", "num": "0.5", "index": "1", "addend": "(reg 0)"}


def program(op, args):
    text = f"({' '.join([op, *args])})"
    return text if op in OPS else f"(emit {text})"


@pytest.mark.parametrize("op", OPS + EXPR_OPS)
def test_p1_1_arity_of_every_operator(op):
    kinds, rest, least = {**STATEMENTS, **EXPRESSIONS}[op]
    most = len(kinds)
    for n in range(0, most + 3):
        args = [GOOD[kinds[i] if i < most else rest or "expr"] for i in range(n)]
        text = program(op, args)
        if least <= n and (rest is not None or n <= most):
            validate(parse_sexpr(text))
            run_action(text, "01", last="1")                   # what validates does not fail for its operands
        else:
            with pytest.raises(DSLError, match=rf"'{op}' takes"):
                validate(parse_sexpr(text))


@pytest.mark.parametrize("text,why", [
    ("emit", "expected a statement"), ("3", "expected a statement"), ("()", "empty node"),
    ("(eq 1 1)", "'eq' is not a statement"), ("(emit (emit x))", "'emit' is not an expression"),
    ("(seq (emit a) b)", "expected a statement"), ("(if 1 2)", "expected a statement"),
    ("(adjust p x)", "operand 2 must be a number"), ("(adjust p (reg 0))", "operand 2 must be a number"),
    ("(emit (reg x))", "operand 1 must be a whole number"), ("(emit (reg 1.5))", "operand 1 must be a whole number"),
    ("(emit (reg inf))", "operand 1 must be a whole number"), ("(set (last) 1)", "operand 1 must be a name"),
    ("(emit (add x 1))", "operand 1 must be a number or an expression"), ("(launch)", "unknown op 'launch'"),
    ("((emit x))", "unknown op"),
])
def test_p1_1_operand_kinds(text, why):
    with pytest.raises(DSLError, match=why.replace("(", r"\(")):
        validate(parse_sexpr(text))


def test_p1_1_diagnostic_is_located_in_the_file_and_in_the_action():
    org = parse('organism r {\n  gene a { condition: "0", action: "(seq (emit a) (send b))" }\n}')
    with pytest.raises(LowerError, match=r"^2:8: gene 'a' action: 'send' takes 2 operand\(s\), got 1 \(at column 15 of the action\)$"):
        lower_rules(org)
    with pytest.raises(DSLError) as e:
        validate(["seq", ["emit"]])                            # built as lists: no text, so no column
    assert e.value.offset is None and "column" not in str(e.value)


def test_p1_1_whatever_validates_runs_without_a_missing_operand():
    rng, ran = random.Random(7), 0
    atoms = ["a", "1", "0.5", "x", "-2", "inf"]

    def tree(depth):
        if depth == 0 or rng.random() < 0.25:
            return rng.choice(atoms)
        return "(" + " ".join([rng.choice(OPS + EXPR_OPS)] + [tree(depth - 1) for _ in range(rng.randint(0, 3))]) + ")"
    for _ in range(20_000):
        node = parse_sexpr(tree(3))
        try:
            validate(node)
        except DSLError:
            continue
        try:
            Interpreter(64).run(node, Context(register="0110", last="1"))
            ran += 1
        except ValueError as e:                                # a value only known at run time, e.g. (add (var..)) of text
            assert not isinstance(e, DSLError), to_sexpr(node)
    assert ran > 200


# ── P1-2: `after` keeps the case of the gene id ───────────────────────────────

IDS = """organism o {
  gene x { id: "%s", trigger: "on_genesis", action: "(emit x)" }
  gene y { id: "%s", trigger: "continuous", action: "(emit y)" }
  gene z { id: "Z", trigger: "%s", action: "(emit z)" }
}"""


def test_p1_2_lowercase_ids_lower_and_fire():
    assert Trigger.parse("after g0").ref == "g0" and Trigger.parse("AFTER  g0").ref == "g0"
    org = parse(IDS % ("g0", "g1", "after g0"))
    assert check(org).ok() and check(org).warnings == []
    gr = lower_regulation(org)
    assert gr.regulators[2].trigger == "after g0"
    assert run_regulation(gr, [{}, {}, {}]).expressed() == [["g0", "g1"], ["g1", "Z"], ["g1"]]


@pytest.mark.parametrize("a,b,ref,bound", [
    ("G0", "G1", "after g0", "after G0"),       # lowered before the repair: keeps its meaning and its bytes
    ("G0", "g0", "after g0", "after G0"),       # both exist: 0.4 always meant G0, and `check` now says so
    ("geneA", "genea", "after geneA", "after geneA"),
])
def test_p1_2_what_0_4_files_already_meant(a, b, ref, bound):
    org = parse(IDS % (a, b, ref))
    assert lower_regulation(org).regulators[2].trigger == bound
    assert any("refers to 'G0', not 'g0'" in w for w in check(org).warnings) is (b == "g0")
    strict = parse("lang dna 0.5;\n" + IDS % (a, b, ref))
    if ref[6:] in (a, b):
        assert lower_regulation(strict).regulators[2].trigger == ref and check(strict).warnings == []


def test_p1_2_unknown_ids_are_still_errors():
    with pytest.raises(LowerError, match="unknown gene 'g7'"):
        lower_regulation(parse(IDS % ("g0", "g1", "after g7")))


# ── P1-3: population sampling is bounded ──────────────────────────────────────

class Never(DDSpace):
    def screen(self, g):
        return f"refused offset {g['offset']}"


def test_p1_3_infeasible_space_ends_in_a_separate_process():
    """In a subprocess with a deadline, because on failure this never returns."""
    code = textwrap.dedent("""
        import sys; sys.path[:0] = sys.argv[1:]
        from dnalang.evolve.loop import GAConfig, evolve
        from dnalang.evolve.space import DDSpace
        class Never(DDSpace):
            def screen(self, g): return "refused"
        try:
            evolve(Never(), lambda g: 0.0, GAConfig(pop_size=1, generations=0))
        except ValueError as e:
            print(type(e).__name__)
    """)
    r = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True, timeout=60)
    assert r.stdout.strip() == "InfeasibleSpace", r.stderr[-500:]


def test_p1_3_the_diagnostic_is_deterministic_and_says_why():
    def attempt():
        with pytest.raises(InfeasibleSpace) as e:
            evolve(Never(), lambda g: 0.0, GAConfig(pop_size=3, generations=0, max_rejections=50))
        return e.value
    a, b = attempt(), attempt()
    assert str(a) == str(b) and (a.have, a.need, a.tries, len(a.reasons)) == (0, 3, 50, 3)
    assert all(r.startswith("refused offset") for r in a.reasons)


def test_p1_3_later_generations_that_cannot_be_filled():
    class OnlyFirst(DDSpace):
        def mutate(self, g, rng, rate=0.12):
            return {**super().mutate(g, rng, rate), "bred": True}

        def screen(self, g):
            return "bred genomes are refused" if g.get("bred") else super().screen(g)
    base = dict(pop_size=6, seed=3)
    with pytest.raises(InfeasibleSpace, match="generation 1: 0 of the 1 genomes needed.*bred genomes are refused"):
        evolve(OnlyFirst(), lambda g: 0.0, GAConfig(generations=1, elite=0, **base))
    with pytest.raises(InfeasibleSpace, match="generation 1: 2 of the 3 genomes needed"):
        evolve(OnlyFirst(), lambda g: 0.0, GAConfig(generations=2, elite=2, **base))
    assert len(evolve(OnlyFirst(), lambda g: 0.0, GAConfig(generations=1, elite=2, **base)).population) == 2


def test_p1_3_configuration_errors_and_feasible_searches():
    sp = DDSpace(n_qubits=4, K=8)
    for bad in (dict(pop_size=0), dict(max_rejections=0), dict(tournament=9, pop_size=4),
                dict(tournament=0, pop_size=4)):
        with pytest.raises(ValueError):
            evolve(sp, lambda g: 0.0, GAConfig(**{"generations": 1, "elite": 1, **bad}))
    seeds = list(sp.baselines().values())
    assert evolve(sp, lambda g: 0.0, GAConfig(pop_size=2, generations=2, elite=2, tournament=3), seeds=seeds[:2]).population

    # the same draws, in the same order, as the unbounded loop made
    rng, want = random.Random(5), []
    while len(want) < 12:
        g = sp.sample(rng)
        if sp.screen(g) is None:
            want.append(g)
    assert evolve(sp, lambda g: 0.0, GAConfig(pop_size=12, generations=0, seed=5)).population == want


# ── what the repairs must not move ────────────────────────────────────────────

def test_hashes_frozen_at_65a5e5a():
    """tests/fixtures/slice0_frozen_hashes.json was written by main at 65a5e5a, before any repair."""
    from dnalang.lcid import compute_and_verify_lcid, lower_and_verify_pcid
    frozen = json.loads((REPO / "tests" / "fixtures" / "slice0_frozen_hashes.json").read_text())
    assert len(frozen["circuits"]) >= 100 and len(frozen["kv"]) >= 5
    for name, want in frozen["circuits"].items():
        org = parse((REPO / name).read_text(encoding="utf-8"))
        circ = lower(org)
        got = {"circuit": circ.sha256(), "lcid": compute_and_verify_lcid(org).lcid}
        if "pcid" in want:
            got["pcid"] = lower_and_verify_pcid(org)[1].pcid
        assert got == want, name
    for src, want in frozen["kv"].items():
        org = parse(src)
        got = {"rules": lower_rules(org).sha256() if org.rules else None,
               "regulation": lower_regulation(org).sha256() if org.regulators else None}
        assert got == want, src
