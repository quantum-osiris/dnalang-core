"""Stage S2: the optional `lang dna X.Y;` pragma.

A file without a pragma is version 0.4 and must parse exactly as before. `lang dna 0.5;` turns the
cases that 0.4 accepts with a warning (ambiguities A1-A4 in docs/grammar/dnalang.ebnf) into
ParseErrors carrying the same warning code. Offline; imports only the parser, sema and lower.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from dnalang import lower
from dnalang.parser import DEFAULT_VERSION, STRICT_VERSIONS, SUPPORTED_VERSIONS, ParseError, parse
from dnalang.sema import check

ROOT = Path(__file__).resolve().parents[1]
BODY = "organism A {{ {extra} gene g() on q {{ h q; cleave q -> c; }} genome {{ g() @ [0]; }} }}"


def _src(extra: str = "", pragma: str = "") -> str:
    return pragma + BODY.format(extra=extra)


def test_version_tables():
    assert DEFAULT_VERSION == "0.4"
    assert SUPPORTED_VERSIONS == ("0.4", "0.5")
    assert STRICT_VERSIONS == ("0.5",)


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.dna")), ids=lambda p: p.name)
def test_examples_without_pragma_are_version_0_4_and_unchanged(path):
    src = path.read_text(encoding="utf-8")
    org = parse(src)
    assert org.lang_version == "0.4"
    assert check(org).ok()
    # the same example under an explicit 0.5 pragma lowers to the same circuit
    strict = parse("lang dna 0.5;\n" + src)
    assert strict.lang_version == "0.5"
    assert lower(strict).sha256() == lower(org).sha256()


def test_explicit_0_4_is_the_same_as_no_pragma():
    noisy = "meta { a: 1, a: 2 }"
    a, b = parse(_src(noisy)), parse(_src(noisy, "lang dna 0.4;"))
    assert a.lang_version == b.lang_version == "0.4"
    assert a.meta == b.meta == {"a": 2.0}
    assert [w.split(": ", 2)[1] for w in a.parse_warnings] == ["duplicate-key"]
    assert [w.split(": ", 2)[1] for w in b.parse_warnings] == ["duplicate-key"]


@pytest.mark.parametrize("extra,code", [
    ("meta { a: 1 } meta { b: 2 }", "duplicate-meta"),
    ("dna { a: 1 } dna { b: 2 }", "duplicate-section"),
    ("meta { a: 1, a: 2 }", "duplicate-key"),
    ("fitness a; fitness b;", "duplicate-fitness"),
    ("meta { l: [1 2] }", "list-missing-comma"),
])
def test_0_5_turns_each_warning_into_a_located_error(extra, code):
    parse(_src(extra))                                    # 0.4: accepted (with a warning)
    with pytest.raises(ParseError) as info:
        parse(_src(extra, "lang dna 0.5; "))
    msg = str(info.value)
    assert f": {code}: " in msg and "an error under 'lang dna 0.5'" in msg
    assert msg.split(": ", 1)[0].count(":") == 1          # starts with line:col


def test_0_5_rejects_a_repeated_key_in_a_kv_gene():
    with pytest.raises(ParseError, match="duplicate-key"):
        parse('lang dna 0.5; organism R { gene r { condition: "01", condition: "10", action: "(emit a)" } }')


def test_0_5_clean_file_parses_with_no_warnings():
    org = parse(_src('meta { a: 1, l: [1, 2,] } fitness f;', "lang dna 0.5;"))
    assert org.lang_version == "0.5" and org.parse_warnings == [] and check(org).ok()


def test_pragma_is_case_insensitive_like_keywords():
    assert parse(_src(pragma="LANG DNA 0.5;")).lang_version == "0.5"


@pytest.mark.parametrize("pragma,frag", [
    ("lang dna 0.9;", "unsupported language version 0.9"),
    ("lang dna 1;", "expected a language version"),
    ("lang dna 0.5.1;", "expected a language version"),
    ("lang dna 5us;", "expected a language version"),
    ("lang dna 0.5", "expected ;"),
    ("lang 0.5;", "expected 'dna' after 'lang'"),
])
def test_malformed_pragmas_are_parse_errors(pragma, frag):
    with pytest.raises(ParseError, match=frag):
        parse(_src(pragma=pragma + " "))


def test_pragma_only_at_the_start():
    with pytest.raises(ParseError, match="expected EOF"):
        parse(_src() + " lang dna 0.5;")


def test_lang_is_still_an_ordinary_identifier():
    org = parse("organism lang { meta { lang: 1 } gene lang() on lang { h lang; } genome { lang() @ [0]; } }")
    assert org.name == "lang" and org.meta == {"lang": 1.0} and org.genes[0].ports == ["lang"]
    assert org.lang_version == "0.4"


def test_lang_without_dna_is_rejected_where_an_organism_was_expected():
    # before S2 a leading identifier was already an error ("expected 'organism'"); it still is one
    with pytest.raises(ParseError):
        parse("lang { }")


# --------------------------------------------------------------------------- strict lexing under 0.5 (A7-A9)
from dnalang.lexer import LexError  # noqa: E402
from dnalang.parser import _declared_version  # noqa: E402

CYRILLIC_A = "\u0430"   # looks like Latin "a"


@pytest.mark.parametrize("src", [
    f"organism Alph{CYRILLIC_A} {{ gene g() on q {{ h q; }} genome {{ g() @ [0]; }} }}",
    f"organism A {{ gene g{CYRILLIC_A}() on q {{ h q; }} genome {{ g{CYRILLIC_A}() @ [0]; }} }}",
    f"organism A {{ meta {{ c{CYRILLIC_A}pability: 1 }} gene g() on q {{ h q; }} genome {{ g() @ [0]; }} }}",
    "organism A { gene g() on q { rz(\u0661) q; } genome { g() @ [0]; } }",          # Arabic-Indic digit one
])
def test_A8_0_5_rejects_non_ascii_identifiers_and_numerals(src):
    parse(src)                                            # 0.4: accepted, as pinned in the conformance suite
    with pytest.raises(LexError, match=r"^1:\d+: non-ASCII character .* strict language version"):
        parse("lang dna 0.5; " + src)


def test_A8_0_5_still_allows_any_character_in_strings_and_comments():
    org = parse("lang dna 0.5;\n// caf\u00e9 \u0430\norganism A { meta { note: \"\u00e9\u0430\" } "
                "gene g() on q { h q; } genome { g() @ [0]; } }")
    assert org.meta == {"note": "\u00e9\u0430"}


def test_A7_0_5_string_escapes():
    org = parse('lang dna 0.5; organism A { meta { s: "a\\"b\\\\c\\n\\t\\u00e9" } '
                'gene g() on q { h q; } genome { g() @ [0]; } }')
    assert org.meta["s"] == 'a"b\\c\n\t\u00e9'


@pytest.mark.parametrize("bad,frag", [("\\q", "unknown escape"), ("\\u12", "four hex digits"),
                                      ("\\u12zz", "four hex digits")])
def test_A7_0_5_rejects_unknown_or_short_escapes(bad, frag):
    with pytest.raises(LexError, match=frag):
        parse(f'lang dna 0.5; organism A {{ meta {{ s: "{bad}" }} gene g() on q {{ h q; }} genome {{ g() @ [0]; }} }}')


def test_A7_0_4_backslash_is_still_an_ordinary_character():
    org = parse('organism A { meta { s: "a\\nb" } gene g() on q { h q; } genome { g() @ [0]; } }')
    assert org.meta["s"] == "a\\nb"


@pytest.mark.parametrize("qi", ["1.0", "1e0", "1.", "01.0"])
def test_A9_0_5_qubit_index_must_be_a_plain_integer(qi):
    src = f"organism A {{ gene g() on q {{ h q; }} genome {{ g() @ [{qi}]; }} }}"
    assert parse(src).genome[0].qubits == [1]              # 0.4: accepted
    with pytest.raises(ParseError, match="qubit index must be a plain integer"):
        parse("lang dna 0.5; " + src)


def test_A9_0_5_plain_integers_still_parse():
    assert parse("lang dna 0.5; organism A { gene g() on a, b { h a; } genome { g() @ [3, 10]; } }"
                 ).genome[0].qubits == [3, 10]


def test_pragma_is_found_after_leading_comments():
    src = "// header\n/* block\ncomment */\nlang dna 0.5;\norganism A { gene g\u0430() on q { h q; } genome { g\u0430() @ [0]; } }"
    assert _declared_version(src) == "0.5"
    with pytest.raises(LexError, match="non-ASCII"):
        parse(src)


def test_declared_version_reads_only_the_pragma():
    assert _declared_version("organism A { }") is None
    assert _declared_version('lang dna 0.4; organism A { meta { s: "unterminated } }') == "0.4"
    assert _declared_version("lang dna") is None
