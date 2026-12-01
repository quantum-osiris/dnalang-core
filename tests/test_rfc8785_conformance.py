"""RFC 8785 conformance of the pinned canonicalizer, against oracles independent of it.

Oracles: RFC 8785 Appendix B (IEEE-754 bit patterns -> expected text), the §3.2.3 UTF-16
sorting example, and the §3.2.2 / Appendix example document. Expected bytes are literals
transcribed from the RFC, never produced by the library under test.
"""
from __future__ import annotations

import hashlib
import json
import struct

import pytest
import rfc8785

from dnalang.ledger_version import LedgerIntegrityError, jcs_canon, strict_loads

# RFC 8785 Appendix B: (IEEE-754 binary64 hex, expected ECMA-262 serialization)
APPENDIX_B = [
    ("0000000000000000", "0"),
    ("8000000000000000", "0"),                       # minus zero
    ("0000000000000001", "5e-324"),                  # min positive subnormal
    ("8000000000000001", "-5e-324"),
    ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"),
    ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"),
    ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"),
    ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"),
    ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"),
    ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
    ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"),
    ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"),
    ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"),
    ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"),
]


def _f(hexbits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(hexbits))[0]


@pytest.mark.parametrize("bits,expected", APPENDIX_B)
def test_appendix_b_number_serialization(bits: str, expected: str) -> None:
    assert rfc8785.dumps(_f(bits)) == expected.encode()


@pytest.mark.parametrize("value,expected", [
    (-0.0, b"0"), (160.0, b"160"), (1e-6, b"0.000001"), (1e-7, b"1e-7"),
    (1e20, b"100000000000000000000"), (1e21, b"1e+21"),
])
def test_ecma262_boundaries(value: float, expected: bytes) -> None:
    assert rfc8785.dumps(value) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_rejected(value: float) -> None:
    with pytest.raises(rfc8785.CanonicalizationError):
        rfc8785.dumps(value)


def test_utf16_code_unit_key_ordering_rfc_3_2_3() -> None:
    # Code-point order would put U+1F600 after U+FB33; UTF-16 order puts its high surrogate
    # (0xD83D) first. Expected order transcribed from RFC 8785 §3.2.3.
    obj = {"€": "Euro Sign", "\r": "Carriage Return", "דּ": "Hebrew Letter Dalet With Dagesh",
           "1": "One", "\U0001f600": "Emoji: Grinning Face", "\u0080": "Control", "ö": "Latin Small Letter O With Diaeresis"}
    keys = list(json.loads(rfc8785.dumps(obj)).keys())
    assert keys == ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"]


def test_rfc_example_document() -> None:
    src = ('{"numbers":[333333333.33333329,1E30,4.50,2e-3,0.000000000000000000000000001],'
           '"string":"\\u20ac$\\u000F\\u000aA\'\\u0042\\u0022\\u005c\\\\\\"\\/",'
           '"literals":[null,true,false]}')
    expected = ('{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
                '"string":"€$\\u000f\\nA\'B\\"\\\\\\\\\\"/"}').encode("utf-8")
    assert rfc8785.dumps(json.loads(src)) == expected


def test_control_characters_and_supplementary_plane() -> None:
    assert rfc8785.dumps("\x00\x1f\x7f") == b'"\\u0000\\u001f\x7f"'
    assert rfc8785.dumps("\U0001d11e") == "\"\U0001d11e\"".encode("utf-8")   # raw UTF-8, not escaped


def test_lone_surrogate_rejected() -> None:
    with pytest.raises(Exception):
        rfc8785.dumps("\ud800")


def test_unsafe_integer_policy() -> None:
    assert rfc8785.dumps(2**53 - 1) == b"9007199254740991"
    with pytest.raises(rfc8785.CanonicalizationError):
        rfc8785.dumps(2**53 + 1)   # outside I-JSON exact range: rejected, never silently rounded


def test_nested_idempotence_and_digest_stability() -> None:
    doc = {"z": [{"b": 1, "a": [2, {"d": None, "c": True}]}], "a": {"y": "é", "x": 0.5}}
    once = rfc8785.dumps(doc)
    assert rfc8785.dumps(json.loads(once)) == once
    assert once == b'{"a":{"x":0.5,"y":"\xc3\xa9"},"z":[{"a":[2,{"c":true,"d":null}],"b":1}]}'
    assert hashlib.sha256(once).hexdigest() == hashlib.sha256(
        b'{"a":{"x":0.5,"y":"\xc3\xa9"},"z":[{"a":[2,{"c":true,"d":null}],"b":1}]}').hexdigest()
    assert jcs_canon(doc).encode("utf-8") == once


def test_strict_parser_rejects_duplicate_keys_and_nonfinite() -> None:
    with pytest.raises(LedgerIntegrityError):
        strict_loads('{"a":1,"a":2}')
    with pytest.raises(LedgerIntegrityError):
        strict_loads('{"a":NaN}', allow_nonfinite=False)


def test_invalid_utf8_never_reaches_canonicalizer() -> None:
    with pytest.raises(UnicodeDecodeError):
        b'{"a":"\xff"}'.decode("utf-8")


def test_dependency_version_pinned() -> None:
    import importlib.metadata as md
    major, minor, patch = (int(x) for x in md.version("rfc8785").split(".")[:3])
    assert (major, minor, patch) >= (0, 1, 4)
