"""Stage S3: the static type checker (dnalang/typecheck.py) against docs/TYPING.md and against sema.

* Golden typed ASTs for every example, plus hand-checked types.
* One failing program per rule, each also rejected by sema.check.
* A seeded differential test: random expressions typed by the checker and evaluated by sema must
  agree on the dimension, or both reject, except for value-level cases the rules leave to sema.
* The one known divergence (a call whose value is 0.0) is pinned.
Offline; imports only the parser, sema and the type checker.
"""
from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from dnalang.lexer import tokenize
from dnalang.parser import Parser, parse
from dnalang.sema import SemaError, TypedValue, check, eval_typed_expr
from dnalang.typecheck import DURATION, SCALAR, ZERO, _Fail, type_of, typecheck

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "typed_ast"
EXAMPLES = sorted((ROOT / "examples").glob("*.dna"))


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------- examples and golden fixtures


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_typecheck_and_match_golden(path):
    rep = typecheck(parse(path.read_text(encoding="utf-8")))
    assert rep.ok, [str(i) for i in rep.issues]
    golden = GOLDEN / (path.stem + ".json")
    assert golden.read_text(encoding="utf-8") == _dump(rep.to_dict())


def test_hand_checked_types_in_examples():
    dd = typecheck(parse((ROOT / "examples" / "dd_staggered_xy4.dna").read_text(encoding="utf-8")))
    xy4 = dd.genes[0]
    assert xy4["params"] == [{"name": "T", "declared": "duration", "type": DURATION}]
    first_wait = next(s for s in xy4["body"] if s["kind"] == "wait")
    assert first_wait["duration"] == {"expr": "(T / 16)", "type": DURATION}
    assert dd.instances[0]["args"] == [{"expr": "1/62500 s", "type": DURATION, "param": "T"}]

    ghz = typecheck(parse((ROOT / "examples" / "ghz.dna").read_text(encoding="utf-8")))
    readout = ghz.genes[1]
    assert readout["body"][0] == {"kind": "gate", "op": "rz", "args": [{"expr": "(0 - phi)", "type": SCALAR}],
                                  "qubits": ["q"]}
    assert ghz.instances[1]["args"] == [{"expr": "(pi() / 4)", "type": SCALAR, "param": "phi"}]


def test_key_value_only_organism_has_nothing_to_type():
    rep = typecheck(parse('organism R { gene r { condition: "01", action: "(emit a)" } }'))
    assert rep.ok and rep.genes == [] and rep.instances == []


# --------------------------------------------------------------------------- one violation per rule

GENE = "organism A {{ gene g({params}) on q {{ {body} }} genome {{ g({args}) @ [0]; }} }}"

VIOLATIONS = [
    ("T-PARAM", GENE.format(params="", body="rz(theta) q;", args="")),
    ("T-ADD", GENE.format(params="T: duration", body="rz(1) q; wait(T + 1) q;", args="16us")),
    ("T-MUL", GENE.format(params="T: duration", body="wait(T * T) q;", args="16us")),
    ("T-DIV", GENE.format(params="", body="rz(1 / 0) q;", args="")),
    ("T-DIV", GENE.format(params="T: duration", body="rz(1 / T) q;", args="16us")),
    ("T-CALL", GENE.format(params="", body="rz(tau()) q;", args="")),
    ("T-CALL", GENE.format(params="", body="rz(sqrt(1, 2)) q;", args="")),
    ("T-CALL", GENE.format(params="T: duration", body="rz(sqrt(T)) q;", args="16us")),
    ("T-GATE", GENE.format(params="T: duration", body="rz(T) q;", args="16us")),
    ("T-WAIT", GENE.format(params="a: angle", body="wait(a) q;", args="1")),
    ("T-INST", GENE.format(params="T: duration", body="wait(T) q;", args="16")),
    ("T-INST", GENE.format(params="a: angle", body="rz(a) q;", args="5ns")),
    ("T-INST", GENE.format(params="n: int", body="h q;", args="5ns")),
]


@pytest.mark.parametrize("rule,src", VIOLATIONS, ids=[f"{r}-{i}" for i, (r, _) in enumerate(VIOLATIONS)])
def test_each_rule_rejects_and_sema_agrees(rule, src):
    org = parse(src)
    rep = typecheck(org)
    assert [i.rule for i in rep.issues][:1] == [rule], [str(i) for i in rep.issues]
    assert str(rep.issues[0]).split(": ")[0].count(":") == 1      # line:col
    assert not check(org).ok()


def test_rules_document_names_every_rule_the_checker_uses():
    doc = (ROOT / "docs" / "TYPING.md").read_text(encoding="utf-8")
    for rule in {r for r, _ in VIOLATIONS} | {"T-NUM"}:
        assert f"**{rule}**" in doc, rule


# --------------------------------------------------------------------------- differential test against sema

PARAMS = {"T": ("duration", DURATION), "U": ("duration", DURATION), "a": ("angle", SCALAR), "n": ("int", SCALAR)}
LEAVES = ["0", "1", "2.5", "3", "16us", "250ns", "1ms", "T", "U", "a", "n", "pi()", "phi()", "sqrt(2)", "sqrt(a)"]
SEMA_ENV = {
    "T": TypedValue.from_duration(Fraction(1, 1_000_000)), "U": TypedValue.from_duration(Fraction(1, 1_000_000)),
    "a": TypedValue(1.0, Fraction(1), "scalar"), "n": TypedValue(1.0, Fraction(1), "scalar"),
}
DIM = {"scalar": SCALAR, "duration": DURATION, "zero": ZERO}
VALUE_LEVEL = ("division by zero", "domain error")


def _random_expr(rng: random.Random, depth: int) -> str:
    if depth == 0 or rng.random() < 0.3:
        return rng.choice(LEAVES)
    r = rng.random()
    if r < 0.15:
        return f"-{_random_expr(rng, depth - 1)}"
    if r < 0.25:
        return f"({_random_expr(rng, depth - 1)})"
    op = rng.choice("+-*/")
    return f"{_random_expr(rng, depth - 1)} {op} {_random_expr(rng, depth - 1)}"


def _expr(text: str):
    p = Parser(tokenize(text))
    e = p.expr()
    assert p.cur.kind == "EOF", text
    return e


def test_differential_against_sema_on_random_expressions():
    rng = random.Random(20261219)
    env = {k: t for k, (_, t) in PARAMS.items()}
    compared = agreed_errors = 0
    for _ in range(4000):
        text = _random_expr(rng, 4)
        e = _expr(text)
        try:
            sema_dim, sema_err = DIM[eval_typed_expr(e, SEMA_ENV).dim], None
        except SemaError as err:
            sema_dim, sema_err = None, str(err)
        try:
            ours, our_err = type_of(e, env), None
        except _Fail as f:
            ours, our_err = None, f.issue
        if sema_err is not None and any(v in sema_err for v in VALUE_LEVEL) and our_err is None:
            continue                                   # value-level: left to sema by design
        if our_err is not None and our_err.rule == "T-DIV" and sema_err is not None and "division by zero" in sema_err:
            agreed_errors += 1
            continue
        assert (sema_err is None) == (our_err is None), (text, sema_err, our_err)
        if sema_err is None:
            assert ours == sema_dim, (text, ours, sema_dim)
            compared += 1
        else:
            agreed_errors += 1
    assert compared > 1000 and agreed_errors > 500, (compared, agreed_errors)


def test_pinned_divergence_call_with_value_zero():
    e = _expr("sqrt(0) + 1us")
    assert DIM[eval_typed_expr(e, {}).dim] == DURATION           # sema: sqrt(0) is Zero by value
    with pytest.raises(_Fail) as info:                            # rules: every call is Scalar
        type_of(e, {})
    assert info.value.issue.rule == "T-ADD"


# --------------------------------------------------------------------------- CLI


def test_cli_types_prints_typed_ast_and_exit_codes(tmp_path, capsys):
    from dnalang.cli import main
    good = tmp_path / "good.dna"
    good.write_text("organism A { gene g(a: angle) on q { rz(a) q; } genome { g(pi()/2) @ [0]; } }", encoding="utf-8")
    assert main(["types", str(good)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == "dnalang.typed_ast.v1" and out["ok"] is True
    assert out["instances"][0]["args"][0]["type"] == SCALAR
    bad = tmp_path / "bad.dna"
    bad.write_text("organism A { gene g(a: angle) on q { rz(a) q; } genome { g(5ns) @ [0]; } }", encoding="utf-8")
    assert main(["types", str(bad)]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["issues"][0]["rule"] == "T-INST"
    assert "T-INST" in captured.err
