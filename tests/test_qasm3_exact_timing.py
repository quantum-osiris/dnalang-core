"""WP-01: exact OpenQASM 3 timing and an exact round trip (S117-R1 section 4).

The oracle is `dnalang.qasm3_roundtrip`. It reads emitted text with the reference `openqasm3` parser and
re-reads duration literals as exact rationals. It does not import the emitter's formatting code (checked below).
"""
from __future__ import annotations

import inspect
import random
import re
import subprocess
import sys
from fractions import Fraction

import pytest

pytest.importorskip("openqasm3")

import dnalang.qasm3_roundtrip as rt  # noqa: E402
from dnalang import parse  # noqa: E402
from dnalang.lcid import lower_and_verify_pcid, verify_pcid_artifact  # noqa: E402
from dnalang.qc_ir import Circuit, Op  # noqa: E402
from dnalang.timing import (  # noqa: E402
    QUANTIZE_ROUNDING,
    CompilerContractError,
    TimingError,
    exact_qiskit_delay,
    format_exact_ns_qasm,
    resolve_delay_ticks,
)

S, US, NS, FS = Fraction(1), Fraction(1, 10**6), Fraction(1, 10**9), Fraction(1, 10**15)
IBM_DT = Fraction(2, 9) * NS  # a non-integer dt in ns, as on IBM Heron


def circ(*ops: Op, nq: int = 3, nc: int = 3) -> Circuit:
    return Circuit(nq, nc, list(ops), name="t")


def delay(q: int, d: Fraction) -> Op:
    return Op("delay", (q,), duration_exact_s=d)


def mixed() -> Circuit:
    return circ(Op("h", (0,)), delay(0, US), Op("rz", (1,), params=(0.1,)), delay(1, 250 * NS),
                Op("cx", (0, 1)), Op("rz", (2,), params=(-0.0,)), Op("barrier", (0, 1, 2)),
                Op("measure", (1,), cbit=0), Op("measure", (0,), cbit=2))


def test_oracle_does_not_share_the_emitters_formatting_code():
    src = inspect.getsource(rt)
    for forbidden in ("from .timing", "canonical_duration_str", "format_exact_ns_qasm", "exact_qiskit_delay"):
        assert forbidden not in src, forbidden


# --- exact emission ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("d,text", [
    (US, "1000ns"), (NS / 8, "0.125ns"), (NS / 1024, "0.0009765625ns"), (3600 * S, "3600000000000ns"),
    (FS, "0.000001ns"), (Fraction(0), "0ns"), (Fraction(7, 20) * NS, "0.35ns"),
])
def test_terminating_durations_emit_exactly_and_read_back_exactly(d, text):
    assert format_exact_ns_qasm(d) == text
    c = circ(delay(0, d))
    assert f"delay[{text}] q[0];" in c.to_qasm3()
    assert rt.check_roundtrip(c) == []


@pytest.mark.parametrize("d", [US / 3, NS / 7, Fraction(1, 3) * S, IBM_DT])
def test_nonterminating_durations_are_refused_not_approximated(d):
    with pytest.raises(TimingError, match="no exact OpenQASM 3 physical-unit literal"):
        format_exact_ns_qasm(d)
    c = circ(delay(0, d))
    with pytest.raises(TimingError):
        c.to_qasm3()
    assert rt.check_roundtrip(c)[0].startswith("EMIT_REFUSED: TimingError")
    assert "333.3333333333333ns" not in str(rt.check_roundtrip(circ(delay(0, US / 3))))


def test_nonterminating_duration_is_exact_in_ticks_when_dt_divides_it():
    c = circ(delay(0, US / 3), delay(1, 2 * US / 3))
    assert "delay[1dt] q[0];" in c.to_qasm3(dt=US / 3) and "delay[2dt] q[1];" in c.to_qasm3(dt=US / 3)
    assert rt.check_roundtrip(c, dt=US / 3) == []


def test_integer_dt_exact_and_inexact():
    c = circ(delay(0, US))
    assert "delay[1000dt] q[0];" in c.to_qasm3(dt="1ns") and rt.check_roundtrip(c, dt="1ns") == []
    with pytest.raises(TimingError, match="not an exact integer multiple"):
        circ(delay(0, US / 3)).to_qasm3(dt="1ns")


def test_noninteger_dt_exact_and_inexact():
    assert "delay[4500dt] q[0];" in circ(delay(0, US)).to_qasm3(dt=IBM_DT)
    assert rt.check_roundtrip(circ(delay(0, US), delay(1, 100 * NS)), dt=IBM_DT) == []
    with pytest.raises(TimingError):
        circ(delay(0, NS)).to_qasm3(dt=IBM_DT)  # 4.5 ticks


# --- explicit quantization -----------------------------------------------------------------------------------------

def test_quantization_records_requested_ticks_resolved_and_signed_error():
    assert QUANTIZE_ROUNDING == "nearest_tick_ties_up"
    r = resolve_delay_ticks(US / 3, dt=NS, policy="quantize")
    assert (r.requested_duration_s, r.ticks, r.effective_duration_s) == (US / 3, 333, 333 * NS)
    assert r.adjustment_s == r.effective_duration_s - r.requested_duration_s == -NS / 3
    c = circ(delay(0, US / 3))
    assert "delay[333dt] q[0];" in c.to_qasm3(dt="1ns", timing_policy="quantize")
    assert rt.check_roundtrip(c, dt="1ns", timing_policy="quantize") == []


@pytest.mark.parametrize("d,dt,ticks", [
    (3 * NS, 2 * NS, 2),             # exactly half: ties up
    (3 * NS - FS, 2 * NS, 1),        # just below half
    (3 * NS + FS, 2 * NS, 2),        # just above half
    (4 * NS, 2 * NS, 2),             # exact multiple, zero error
    (NS, IBM_DT, 5),                 # 4.5 ticks of a non-integer dt: ties up
    (Fraction(0), 2 * NS, 0),
])
def test_quantization_boundaries(d, dt, ticks):
    r = resolve_delay_ticks(d, dt=dt, policy="quantize")
    assert r.ticks == ticks and r.adjustment_s == ticks * dt - d
    assert abs(r.adjustment_s) <= dt / 2


def test_quantization_is_bound_into_pcid_evidence():
    src = ("organism Q { gene g() on q { helix q; wait(15ns) q; wait(1us / 3) q; cleave q -> c; } "
           "genome { g() @ [0]; } }")
    _, rec = lower_and_verify_pcid(parse(src), dt="4ns", timing_policy="quantize")
    t = rec.manifest["timing"]
    assert t["policy"] == "quantize" and t["dt_s"] == "0.000000004"
    by_req = {q["requested_s"]: q for q in t["quantized_delays"]}
    assert by_req["0.000000015"]["ticks"] == 4 and by_req["0.000000015"]["adjustment_s"] == "0.000000001"
    third = by_req["1/3000000"]
    assert third["ticks"] == 83 and Fraction(third["adjustment_s"]) == 83 * 4 * NS - US / 3
    _, rec2 = lower_and_verify_pcid(parse(src), dt="2ns", timing_policy="quantize")
    assert rec2.pcid != rec.pcid
    with pytest.raises(TimingError):
        lower_and_verify_pcid(parse(src))  # no dt: 1us/3 has no exact literal


def test_zero_and_negative_durations():
    assert rt.check_roundtrip(circ(delay(0, Fraction(0)))) == []
    assert "delay[0dt] q[0];" in circ(delay(0, Fraction(0))).to_qasm3(dt="1ns")
    for fn in (format_exact_ns_qasm, exact_qiskit_delay):
        with pytest.raises(TimingError, match="non-negative"):
            fn(-NS)
    with pytest.raises(TimingError):
        resolve_delay_ticks(-NS, dt="1ns")
    with pytest.raises(CompilerContractError):
        circ(delay(0, -NS)).to_qasm3()


def test_float_durations_are_not_accepted_by_the_exact_formatters():
    for fn in (format_exact_ns_qasm, exact_qiskit_delay):
        with pytest.raises(TimingError, match="exact Fraction"):
            fn(1e-6)


@pytest.mark.parametrize("d,want", [(US, (1, "us")), (1500 * NS, (1500, "ns")), (NS / 8, (125, "ps")),
                                    (2 * S, (2, "s")), (Fraction(0), (0, "s"))])
def test_qiskit_delays_are_integers_in_an_exact_unit(d, want):
    assert exact_qiskit_delay(d) == want


def test_qiskit_delay_refuses_sub_picosecond_or_nonterminating():
    for d in (US / 3, NS / 1024):
        with pytest.raises(TimingError, match="picoseconds"):
            exact_qiskit_delay(d)
    pytest.importorskip("qiskit")
    qc = circ(delay(0, US), delay(1, NS / 8)).to_qiskit()
    assert [(i.operation.duration, i.operation.unit) for i in qc.data] == [(1, "us"), (125, "ps")]
    with pytest.raises(TimingError):
        circ(delay(0, US / 3)).to_qiskit()


# --- structure: ordering, measurement, registers, parameters -----------------------------------------------------

def test_mixed_circuit_round_trips_exactly():
    assert rt.check_roundtrip(mixed()) == []
    assert rt.check_roundtrip(mixed(), dt="1ns") == []


def _mutate(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.mark.parametrize("old,new,expect", [
    ("delay[1000ns] q[0];\n", "", "OP_COUNT"),                                        # dropped
    ("cx q[0], q[1];\n", "cx q[0], q[1];\nx q[2];\n", "OP_COUNT"),                     # injected
    ("delay[250ns] q[1];", "delay[250.5ns] q[1];", "OP_3"),                           # modified duration
    ("c[0] = measure q[1];", "c[1] = measure q[1];", "OP_7"),                         # measurement target
    ("c[0] = measure q[1];", "c[0] = measure q[2];", "OP_7"),                         # measured qubit
    ("qubit[3] q;", "qubit[4] q;", "SHAPE"),                                          # register size
    ("bit[3] c;", "bit[3] c;\nbit[1] d;", "UNSUPPORTED_DECLARATION"),                 # extra register
    ("qubit[3] q;", "qubit[3] r;", "UNSUPPORTED_DECLARATION"),                        # renamed register
    ("rz(0.1) q[1];", "rz(0.10000000000000002) q[1];", "OP_2"),                       # last ulp of an angle
    ("rz(-0.0) q[2];", "rz(0.0) q[2];", "OP_5"),                                      # sign of zero
    ("h q[0];", "foo q[0];", "OP_0"),                                                 # unknown instruction
    ("h q[0];", "ctrl @ x q[0], q[1];", "UNSUPPORTED_MODIFIER"),
    ("h q[0];", "gate foo a { x a; }\nh q[0];", "UNSUPPORTED_STATEMENT"),
    ("h q[0];", "h q[0];\nif (c[0]) x q[0];", "UNSUPPORTED_STATEMENT"),               # dynamic: feed-forward
    ("h q[0];", "h q[0];\nreset q[0];", "UNSUPPORTED_STATEMENT"),
    ("delay[1000ns] q[0];", "delay[3000ns / 3] q[0];", "UNSUPPORTED_DURATION"),       # duration expression
    ('include "stdgates.inc";', 'include "other.inc";', "UNSUPPORTED_INCLUDE"),
])
def test_modified_emitted_text_is_detected(old, new, expect):
    text = mixed().to_qasm3()
    problems = rt.compare_text(_mutate(text, old, new), mixed())
    assert problems and any(expect in p for p in problems), problems


def test_reordered_delays_are_detected():
    c = circ(delay(0, US), delay(1, 2 * US), Op("cx", (0, 1)))
    lines = c.to_qasm3().split("\n")
    i, j = lines.index("delay[1000ns] q[0];"), lines.index("delay[2000ns] q[1];")
    lines[i], lines[j] = lines[j], lines[i]
    assert any(p.startswith("OP_0") for p in rt.compare_text("\n".join(lines), c))


def test_equal_value_in_another_unit_reads_back_equal_but_changes_the_bound_artifact():
    """The oracle compares values: `1us` equals `1000ns`. The PCID binds the exact bytes, so a rewritten
    artifact with the same values still fails `verify_pcid_artifact`."""
    src = "organism U { gene g() on q { helix q; wait(1us) q; cleave q -> c; } genome { g() @ [0]; } }"
    qasm, rec = lower_and_verify_pcid(parse(src))
    rewritten = qasm.replace("delay[1000ns]", "delay[1us]")
    assert rewritten != qasm and verify_pcid_artifact(rec, qasm)
    assert not verify_pcid_artifact(rec, rewritten)


# --- seeded randomized conformance and mutation ------------------------------------------------------------------

def test_seeded_random_programs_round_trip_exactly():
    rep = rt.run(300, seed=20261209)
    assert rep["failures"] == 0, rep["first_failures"]


def _random_duration(rng: random.Random) -> Fraction:
    den = rng.choice([1, 2, 3, 4, 5, 7, 8, 9, 10, 16, 25, 1000, 1024])
    return Fraction(rng.randint(0, 5000), den) * NS


def _terminating(d: Fraction) -> bool:
    den = d.denominator
    for p in (2, 5):
        while den % p == 0:
            den //= p
    return den == 1


def test_seeded_random_timing_is_exact_or_refused_never_approximate():
    rng = random.Random(20261209)
    for _ in range(400):
        ds = [_random_duration(rng) for _ in range(rng.randint(1, 4))]
        c = circ(*[delay(rng.randrange(3), d) for d in ds], Op("measure", (0,), cbit=0))
        probs = rt.check_roundtrip(c)
        if all(_terminating(d) for d in ds):
            assert probs == [], (ds, probs)
        else:
            assert len(probs) == 1 and probs[0].startswith("EMIT_REFUSED: TimingError"), (ds, probs)
        assert rt.check_roundtrip(c, dt="1ns", timing_policy="quantize") == []
        rep = c.resolve_timing("1ns", policy="quantize")
        for r in rep.records:
            assert r.effective_duration_s == r.ticks * NS and abs(r.adjustment_s) <= NS / 2


_NUM = re.compile(r"\d")


def test_random_single_character_mutations_are_detected_or_equivalent():
    """Every one-digit change, dropped line or duplicated line in emitted text either is detected or reads back
    as the same exact program (for example a digit change inside a dropped trailing zero cannot occur, so the
    'equivalent' branch is expected to be rare)."""
    from dnalang.conformance import random_program
    from dnalang.lower import lower

    rng = random.Random(7)
    detected = equivalent = 0
    for k in range(60):
        c = lower(parse(random_program(1000 + k)[0]))
        text = c.to_qasm3()
        body = [i for i, ln in enumerate(text.split("\n")) if ln and not ln.startswith(("OPENQASM", "include"))]
        for _ in range(5):
            lines = text.split("\n")
            kind = rng.choice(("digit", "drop", "dup"))
            i = rng.choice(body)
            if kind == "digit":
                spots = [m.start() for m in _NUM.finditer(lines[i])]
                if not spots:
                    continue
                s = rng.choice(spots)
                lines[i] = lines[i][:s] + str((int(lines[i][s]) + rng.randint(1, 9)) % 10) + lines[i][s + 1:]
            elif kind == "drop":
                del lines[i]
            else:
                lines.insert(i, lines[i])
            mutated = "\n".join(lines)
            if mutated == text:
                continue
            if rt.compare_text(mutated, c):
                detected += 1
            else:
                try:
                    same = rt.parse_qasm3_exact(mutated) == rt.parse_qasm3_exact(text)
                except ValueError:
                    same = False
                assert same, (k, kind, mutated)
                equivalent += 1
    assert detected > 200 and equivalent <= detected // 20


# --- packaging and CLI smoke ----------------------------------------------------------------------------------------

def test_cli_refuses_nonterminating_delay_and_emits_ticks_with_dt(tmp_path):
    f = tmp_path / "third.dna"
    f.write_text("organism T { gene g() on q { helix q; wait(1us / 3) q; cleave q -> c; } genome { g() @ [0]; } }\n",
                 encoding="utf-8")
    bad = subprocess.run([sys.executable, "-m", "dnalang.cli", "qasm", str(f)], capture_output=True, text=True)
    assert bad.returncode != 0 and "no exact OpenQASM 3 physical-unit literal" in bad.stderr
    ok = subprocess.run([sys.executable, "-m", "dnalang.cli", "qasm", str(f), "--dt", "1ns", "--timing-policy",
                         "quantize"], capture_output=True, text=True)
    assert ok.returncode == 0 and "delay[333dt] q[0];" in ok.stdout


def test_roundtrip_module_cli_smoke():
    r = subprocess.run([sys.executable, "-m", "dnalang.qasm3_roundtrip", "-n", "40", "--seed", "11"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and '"failures": 0' in r.stdout
