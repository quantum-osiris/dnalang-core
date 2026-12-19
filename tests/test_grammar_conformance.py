"""Grammar conformance: docs/grammar/dnalang.ebnf against the lexer and parser.

Two kinds of test:

* Drift: the keyword, gate-name, unit and symbol productions in the EBNF file must list exactly
  the tables the lexer and parser use, so the grammar cannot fall out of step with the code.
* Corpus: small programs that must be accepted (with the parsed result checked) or rejected
  (with the error class and message checked). The "pinned" cases record behavior listed as an
  open ambiguity in the EBNF file. They describe the code as it is, not a design decision;
  changing one is a language change and should update the EBNF file and this test together.

Offline and lightweight: imports only the parser, lexer and sema.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from dnalang import lexer as L
from dnalang import parser as P
from dnalang.lexer import LexError
from dnalang.parser import ParseError, parse
from dnalang.sema import check
from dnalang.timing import TimingError

ROOT = Path(__file__).resolve().parents[1]
EBNF = ROOT / "docs" / "grammar" / "dnalang.ebnf"


def _strip_comments(text: str) -> str:
    return re.sub(r"\(\*.*?\*\)", "", text, flags=re.S)


def _alternatives(name: str) -> list[str]:
    """The quoted terminals of a production made only of '"a" | "b" | ...'."""
    body = _strip_comments(EBNF.read_text(encoding="utf-8"))
    # the right-hand side ends at the first ';' that is not inside a quoted terminal
    m = re.search(rf'^\s*{re.escape(name)}\s*=((?:"[^"]*"|[^";])*);', body, flags=re.M)
    assert m, f"production {name!r} not found in {EBNF.name}"
    rhs = m.group(1)
    terms = re.findall(r'"([^"]*)"', rhs)
    leftover = re.sub(r'"[^"]*"', "", rhs).replace("|", "").strip()
    assert leftover == "", f"production {name!r} has non-terminal content: {leftover!r}"
    return terms


def _wrap(gene_body: str = "h q;", genome: str = "g() @ [0];", extra: str = "") -> str:
    return f"organism A {{ {extra} gene g() on q {{ {gene_body} }} genome {{ {genome} }} }}"


# --------------------------------------------------------------------------- drift


def test_ebnf_file_exists_and_names_the_language():
    text = EBNF.read_text(encoding="utf-8")
    assert "dna::}{::lang" in text
    assert "Dynamic Negentropic Autopoietic - Language" in text


def test_keyword_production_matches_lexer():
    terms = _alternatives("keyword")
    assert len(terms) == len(set(terms)), "duplicate keyword in EBNF"
    assert set(terms) == set(L.KEYWORDS)


def test_gate_name_production_matches_lexer_aliases():
    terms = _alternatives("gate_name")
    assert len(terms) == len(set(terms)), "duplicate gate name in EBNF"
    assert set(terms) == set(L.GATE_ALIASES)


def test_unit_production_matches_parser_and_lexer():
    terms = set(_alternatives("unit"))
    assert terms == set(P._UNIT)
    # the lexer's own check: every listed unit lexes, a neighbour does not
    for u in terms:
        assert L.tokenize(f"5{u}")[0].text == f"5{u}"
    with pytest.raises(LexError, match="unknown unit"):
        L.tokenize("5sec")


def test_symbol_production_matches_lexer():
    terms = _alternatives("symbol")
    assert len(terms) == len(set(terms))
    assert set(terms) == set(L.SYMBOLS)


# --------------------------------------------------------------------------- accept


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.dna")), ids=lambda p: p.name)
def test_every_example_parses_and_checks(path):
    org = parse(path.read_text(encoding="utf-8"))
    d = check(org)
    assert d.ok(), d.errors


def test_keywords_are_case_insensitive():
    org = parse("ORGANISM A { GENE g() ON q { h q; } GENOME { g() @ [0]; } }")
    assert org.name == "A" and [g.name for g in org.genes] == ["g"]


def test_identifiers_keep_case():
    org = parse("organism MyOrg { gene MyGene() on Q { h Q; } genome { MyGene() @ [0]; } }")
    assert org.name == "MyOrg" and org.genes[0].ports == ["Q"]


def test_gate_aliases_lower_to_canonical_ops():
    src = _wrap("helix a; bond a, b; twist(1) a; fold(1) a; splice(1) a;", "g() @ [0, 1];")
    src = src.replace("on q", "on a, b")
    org = parse(src)
    assert [s.op for s in org.genes[0].body] == ["h", "cx", "rz", "ry", "rx"]


def test_comments_are_ignored():
    org = parse("// line\norganism A { /* block\n spanning */ gene g() on q { h q; } genome { g() @ [0]; } }")
    assert org.name == "A"


def test_fitness_semicolon_is_optional():
    org = parse("organism A { gene g() on q { h q; } genome { g() @ [0]; } fitness f }")
    assert org.fitness == "f"
    org = parse("organism A { gene g() on q { h q; } genome { g() @ [0]; } fitness f; }")
    assert org.fitness == "f"


def test_block_keys_may_be_keywords_and_values_may_be_bare_identifiers():
    org = parse(_wrap(extra="meta { metrics: [fidelity], mode: fast, on: true }"))
    assert org.meta == {"metrics": ["fidelity"], "mode": "fast", "on": True}


def test_dna_and_metrics_sections_are_kept():
    org = parse(_wrap(extra='dna { codon: "ATG" } metrics { target: 0.9 }'))
    assert org.sections == {"dna": {"codon": "ATG"}, "metrics": {"target": 0.9}}


def test_kv_gene_selected_by_brace_after_name():
    org = parse('organism R { gene r1 { condition: "01#", action: "(emit a)" } }')
    assert not org.genes and org.kv_genes[0].kind == "rule"


def test_kv_genes_allowed_inside_genome():
    org = parse('organism R { genome { gene r1 { trigger: "on_genesis", action: "(emit a)" } } }')
    assert org.kv_genes[0].kind == "regulator" and org.genome == []


def test_items_in_any_order():
    org = parse("organism A { genome { g() @ [0]; } fitness f; gene g() on q { h q; } meta { k: 1 } }")
    assert check(org).ok()


def test_duration_units_are_exact():
    org = parse(_wrap("wait(1000ns) q; wait(1us) q; wait(0.001ms) q; wait(0.000001s) q;"))
    assert len({s.duration.exact for s in org.genes[0].body}) == 1


def test_expression_precedence_and_unary_minus():
    org = parse(_wrap("rz(-1 + 2 * 3 / (4 - 2)) q;"))
    from dnalang.sema import eval_expr
    assert eval_expr(org.genes[0].body[0].args[0], {}) == 2.0


def test_echo_pulse_case_insensitive():
    org = parse(_wrap("echo(x) q; echo(X) q;"))
    assert [s.pauli for s in org.genes[0].body] == ["X", "X"]


# --------------------------------------------------------------------------- reject

REJECT = [
    # (id, source, exception, message fragment)
    ("two-organisms",
     "organism A { gene g() on q { h q; } genome { g() @ [0]; } } organism B { genome { } }",
     ParseError, "expected EOF"),
    ("no-genome", "organism A { gene g() on q { h q; } }", ParseError, "has no genome block"),
    ("duplicate-genome", "organism A { gene g() on q { h q; } genome { g() @ [0]; } genome { } }",
     ParseError, "duplicate genome block"),
    ("unknown-item", "organism A { foo { } genome { } }", ParseError, "expected meta, gene, genome or fitness"),
    ("uppercase-gate", _wrap("H q;"), ParseError, "expected a statement"),
    ("bad-param-type", "organism A { gene g(t: float) on q { h q; } genome { g(1) @ [0]; } }",
     ParseError, "parameter type must be angle, duration or int"),
    ("missing-on", "organism A { gene g() q { h q; } genome { g() @ [0]; } }", ParseError, "expected 'on'"),
    ("echo-z", _wrap("echo(Z) q;"), ParseError, "echo pulse must be X or Y"),
    ("missing-semicolon", _wrap("h q"), ParseError, "expected ;"),
    ("circuit-gene-in-genome", "organism A { genome { gene g() on q { h q; } } }", ParseError, "expected {"),
    ("duration-qubit-index", _wrap(genome="g() @ [1us];"), ParseError, "expected an integer"),
    ("fractional-qubit-index", _wrap(genome="g() @ [1.5];"), ParseError, "expected an integer"),
    ("unknown-unit", _wrap("wait(5sec) q;"), LexError, "unknown unit 'sec'"),
    ("unterminated-string", 'organism A { meta { s: "abc } genome { } }', LexError, "unterminated string"),
    ("newline-in-string", 'organism A { meta { s: "a\nb" } genome { } }', LexError, "newline in string"),
    ("unterminated-comment", "organism A { /* never closed", LexError, "unterminated block comment"),
    ("bad-character", "organism A { # }", LexError, "unexpected character '#'"),
    ("lone-gt", _wrap("cleave q > c;"), LexError, "unexpected character '>'"),
]


@pytest.mark.parametrize("src,exc,frag", [r[1:] for r in REJECT], ids=[r[0] for r in REJECT])
def test_rejected(src, exc, frag):
    with pytest.raises(exc) as info:
        parse(src)
    assert frag in str(info.value)


def test_parse_errors_carry_line_and_column():
    with pytest.raises(ParseError, match=r"^2:5: "):
        parse("organism A {\n    bogus }")


# --------------------------------------------------------------------------- pinned ambiguities
# Current behavior listed under "Open ambiguities" in docs/grammar/dnalang.ebnf. Not endorsed.


def test_pinned_A1_second_meta_block_replaces_first():
    org = parse(_wrap(extra="meta { a: 1 } meta { b: 2 }"))
    assert org.meta == {"b": 2.0}


def test_pinned_A2_repeated_key_last_wins():
    assert parse(_wrap(extra="meta { a: 1, a: 2 }")).meta == {"a": 2.0}
    org = parse('organism R { gene r { condition: "01", condition: "10", action: "(emit a)" } }')
    assert org.kv_genes[0].fields == {"condition": "10", "action": "(emit a)"}


def test_pinned_A3_last_fitness_wins():
    org = parse("organism A { gene g() on q { h q; } genome { g() @ [0]; } fitness a; fitness b; }")
    assert org.fitness == "b"


def test_pinned_A4_list_commas_optional():
    assert parse(_wrap(extra="meta { l: [1 2 3], m: [1, 2,] }")).meta == {"l": [1.0, 2.0, 3.0], "m": [1.0, 2.0]}


@pytest.mark.parametrize("numeral", ["1.2.3", "1e"])
def test_pinned_A5_invalid_numeral_is_timing_error_without_position(numeral):
    with pytest.raises(TimingError) as info:
        parse(_wrap(f"rz({numeral}) q;"))
    assert not re.match(r"^\d+:\d+:", str(info.value))


def test_pinned_A7_no_string_escapes():
    with pytest.raises(LexError, match="unterminated string"):
        parse('organism A { meta { s: "a\\"b" } genome { } }')


def test_pinned_A8_non_ascii_identifier_accepted():
    assert parse("organism Å { gene g() on q { h q; } genome { g() @ [0]; } }").name == "Å"


def test_pinned_A9_qubit_index_with_zero_fraction():
    assert parse(_wrap(genome="g() @ [1.0];")).genome[0].qubits == [1]
