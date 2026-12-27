"""Reference semantics for rule and regulator genes (docs/SEMANTICS.md): rules R1-R2 and
G1-G8, the pinned edge cases S1-S9, the trace format, the simulate CLI and an optional
differential against organism_sim."""
import json
import random
from pathlib import Path

import pytest

from dnalang import parse, run_regulation
from dnalang.cli import main
from dnalang.rules_ir import RegulatoryGraph, Regulator, lower_regulation, lower_rules
from dnalang.semantics import TRACE_SCHEMA, TRACE_SCHEMA_V2, SemanticsError, execute_rule, match_set

FIX = Path(__file__).parent / "fixtures" / "regulation_trace"

SENDER = """
organism sender {
  meta { metrics: ["cusum"] }
  gene detect { id: "G0", trigger: "when cusum > 8", action: "(emit shift)", outputs: ["alarm"] }
  gene inject { id: "G1", trigger: "on_signal shift", action: "(seq (adjust inject 40) (adjust cusum_reset 1))",
                dependencies: ["G0"] }
  gene boost  { id: "G2", trigger: "after G1", action: "(adjust explore 0.8)" }
}
"""
SENDER_SERIES = [{"cusum": 1}, {"cusum": 9}, {"cusum": 0}, {"cusum": 0}, {"cusum": 0}]


def graph(src):
    return lower_regulation(parse(src))


FAILS = "(emit (add (last) 1))"      # a valid program that fails when it runs: there is no last symbol to add


def org(*genes):
    return "organism t {\n" + "\n".join(genes) + "\n}"


def _list(xs):
    return "[" + ", ".join(f'"{x}"' for x in xs) + "]"


def g(gid, trigger, action="(emit x)", deps=(), outs=()):
    q = _list
    return (f'gene n{gid} {{ id: "{gid}", trigger: "{trigger}", action: "{action}", '
            f"dependencies: {q(deps)}, outputs: {q(outs)} }}")


# ── regulators ────────────────────────────────────────────────────────────────

def test_sender_trace_matches_golden_fixture():
    t = run_regulation(graph(SENDER), SENDER_SERIES)
    assert t.expressed() == [[], ["G0"], ["G1"], ["G2"], []]
    golden = json.loads((FIX / "sender.json").read_text())
    assert t.to_dict() == golden
    assert t.sha256() == run_regulation(graph(SENDER), SENDER_SERIES).sha256()   # deterministic
    assert t.to_dict()["schema"] == TRACE_SCHEMA and t.graph_sha256 == graph(SENDER).sha256()


def test_g1_snapshot_feeds_triggers_and_action_vars():
    t = run_regulation(graph(org(g("G0", "continuous", "(if (eq (var tick) 2) (emit two) (emit other))"))),
                       [{"tick": 1}, {"tick": 2}])
    assert [r.effects["G0"]["emits"] for r in t.ticks] == [["other"], ["two"]]


def test_g3_genesis_continuous_error_when():
    src = org(g("A", "on_genesis"), g("B", "continuous"), g("C", "on_error"), g("D", "when load >= 2"))
    t = run_regulation(graph(src), [{"last_error": 1.0, "load": 2}, {"load": 1}, {"last_error": 0.5, "load": 3}])
    assert t.expressed() == [["A", "B", "C", "D"], ["B"], ["B", "D"]]


def test_g4_dependency_blocks_and_same_tick_satisfaction():
    src = org(g("A", "when go > 0"), g("B", "continuous", deps=["A"]))
    t = run_regulation(graph(src), [{"go": 1}, {"go": 0}, {"go": 0}])
    # tick 1: A expressed earlier this tick satisfies B; tick 2: A is on the previous board; tick 3: blocked
    assert t.expressed() == [["A", "B"], ["B"], []]
    assert t.ticks[2].fired == ["B"] and t.ticks[2].blocked == ["B"]


def test_g2_order_is_topological_not_declaration():
    src = org(g("B", "continuous", deps=["A"]), g("A", "continuous"))
    t = run_regulation(graph(src), [{}])
    assert t.expressed() == [["A", "B"]]


def test_s1_signal_seen_next_tick_and_s6_lifetime_one_tick():
    src = org(g("A", "on_genesis", "(emit s)"), g("B", "on_signal s"))
    t = run_regulation(graph(src), [{}, {}, {}])
    assert t.expressed() == [["A"], ["B"], []]
    assert t.ticks[0].board == ["A", "s"] and t.ticks[1].board == ["B", "x"] and t.ticks[2].board == []


def test_s3_gene_ids_and_signals_share_the_board():
    # G9 never fires, but A emits the symbol "G9", which satisfies B's dependency on gene G9
    src = org(g("A", "on_genesis", "(emit G9)"), g("G9", "on_signal never"), g("B", "continuous", deps=["G9"]))
    t = run_regulation(graph(src), [{}, {}])
    assert t.expressed() == [["A"], ["B"]] and t.ticks[1].blocked == []


def test_s9_on_signal_names_are_case_folded():
    src = org(g("A", "on_genesis", "(seq (emit Sig) (emit low))"), g("B", "on_signal Sig"), g("C", "on_signal low"))
    t = run_regulation(graph(src), [{}, {}])
    assert graph(src).regulators[1].trigger == "on_signal sig"
    assert t.expressed() == [["A"], ["C"]]          # "Sig" on the board never matches "sig"


def test_s4_failing_regulator_keeps_id_and_outputs_but_no_effects():
    busy = "(seq " + " ".join(["(emit z)"] * 70) + ")"
    src = org(g("A", "on_genesis", busy, outs=["declared"]), g("B", "on_genesis", FAILS))
    t = run_regulation(graph(src), [{}])
    r = t.ticks[0]
    assert r.expressed == ["A", "B"] and r.board == ["A", "B", "declared"]
    assert r.effects["A"]["emits"] == [] and r.errors["A"].startswith("BudgetExceeded")
    assert "B" in r.errors
    tight = run_regulation(graph(org(g("A", "on_genesis", "(seq (emit a) (emit b))"))), [{}], step_budget=3)
    assert tight.ticks[0].errors and tight.ticks[0].board == ["A"]


STRICT_CASE = """lang dna 0.5;
organism t {
  gene na { id: "A", trigger: "on_genesis", action: "(seq (emit Sig) (emit low))" }
  gene nb { id: "B", trigger: "On_Signal Sig", action: "(emit x)" }
  gene nc { id: "C", trigger: "on_signal sig", action: "(emit x)" }
  gene nd { id: "g4", trigger: "continuous", action: "(emit x)" }
  gene ne { id: "E", trigger: "after g4", action: "(emit x)" }
}
"""


def test_s9_fixed_under_lang_dna_0_5():
    gr = graph(STRICT_CASE)
    assert gr.case_sensitive_names and gr.to_dict()["case_sensitive_names"] is True
    assert [r.trigger for r in gr.regulators[1:3]] == ["on_signal Sig", "on_signal sig"]
    t = run_regulation(gr, [{}, {}])
    assert t.expressed() == [["A", "g4"], ["B", "g4", "E"]]   # "Sig" fires B only; lowercase id works with after


def test_s9_0_4_graphs_keep_their_canonical_form():
    gr = graph(SENDER)
    assert gr.case_sensitive_names is False and "case_sensitive_names" not in gr.to_dict()
    loose = graph(STRICT_CASE.replace("lang dna 0.5;", ""))   # 0.4: 'after g4' finds g4 when there is no G4
    assert loose.regulators[4].trigger == "after g4" and "case_sensitive_names" not in loose.to_dict()
    with pytest.raises(Exception, match="unknown gene 'G4'"):
        graph(STRICT_CASE.replace('"after g4"', '"after G4"'))  # 0.5 refs are exact


def test_s7_missing_metric_denies_the_trigger_and_reads_zero_in_actions():
    gr = graph(org(g("A", "when ghost == 0", "(if (var ghost) (emit y) (emit n))"),
                   g("B", "continuous", "(if (var ghost) (emit y) (emit n))")))
    t = run_regulation(gr, [{}])
    assert t.expressed() == [["B"]] and t.ticks[0].denied == {"A": "METRIC_ABSENT"}
    assert t.ticks[0].effects["B"]["emits"] == ["n"]
    assert t.to_dict()["schema"] == TRACE_SCHEMA_V2 and t.to_dict()["ticks"][0]["denied"] == {"A": "METRIC_ABSENT"}
    old = run_regulation(gr, [{}], missing_metrics="zero")      # the reading up to 0.4.0, on request
    assert old.ticks[0].effects["A"]["emits"] == ["n"] and old.to_dict()["schema"] == TRACE_SCHEMA
    with pytest.raises(SemanticsError, match="missing_metrics"):
        run_regulation(gr, [{}], missing_metrics="maybe")


def test_s8_non_finite_adjust_is_a_failure():
    t = run_regulation(graph(org(g("A", "on_genesis", "(seq (emit e) (adjust explore inf))"))), [{}])
    assert t.ticks[0].errors["A"].startswith("NonFiniteAdjust") and t.ticks[0].board == ["A"]
    json.loads(t.to_json())


def test_effects_recorded_for_the_runtime():
    act = "(seq (send * hi) (sever peer) (route peer2) (adjust explore 0.25) (adjust explore 0.25))"
    eff = run_regulation(graph(org(g("A", "on_genesis", act))), [{}]).ticks[0].effects["A"]
    assert eff == {"emits": [], "sends": [["*", "hi"]], "severs": ["peer"], "routes": ["peer2"],
                   "adjusts": {"explore": 0.5}}


def test_callable_metrics_closed_loop():
    src = org(g("A", "when level > 2", "(emit high)"))

    def feed(tick, prev):
        return {"level": tick + (10 if prev and "high" in prev.board else 0)}
    t = run_regulation(graph(src), feed, 4)
    assert t.expressed() == [[], [], ["A"], ["A"]]
    assert [r.metrics["level"] for r in t.ticks] == [1.0, 2.0, 3.0, 14.0]


@pytest.mark.parametrize("series,ticks,msg", [
    ([{"x": float("nan")}], None, "not finite"),
    ([{"x": "1"}], None, "must be a number"),
    ([{"x": True}], None, "must be a number"),
    ([[1, 2]], None, "must be a mapping"),
    ([{}], 2, "metrics cover 1"),
])
def test_bad_inputs(series, ticks, msg):
    with pytest.raises(SemanticsError, match=msg):
        run_regulation(graph(org(g("A", "continuous"))), series, ticks)


def test_bad_graphs_and_options():
    with pytest.raises(SemanticsError, match="ticks is required"):
        run_regulation(graph(org(g("A", "continuous"))), lambda t, p: {})
    with pytest.raises(SemanticsError, match="step_budget"):
        run_regulation(graph(org(g("A", "continuous"))), [{}], step_budget=0)
    a = Regulator("A", "a", "continuous", "(emit x)")
    b = Regulator("B", "b", "continuous", "(emit y)", dependencies=["A"])
    with pytest.raises(SemanticsError, match="not topological"):
        run_regulation(RegulatoryGraph("t", [a, b], ["B", "A"]), [{}])
    with pytest.raises(SemanticsError, match="exactly once"):
        run_regulation(RegulatoryGraph("t", [a, b], ["A"]), [{}])


# ── rules ─────────────────────────────────────────────────────────────────────

RULES = org('gene r0 { id: "R0", condition: "0#", action: "(if (reg 1) (emit one) (emit zero))" }',
            'gene r1 { id: "R1", condition: "01", action: "(emit (last))" }',
            'gene r2 { id: "R2", condition: "1#", action: "(seq (emit a) ' + FAILS + ')" }')


def test_r1_match_set_in_declaration_order():
    rs = lower_rules(parse(RULES))
    assert [r.id for r in match_set(rs, "01")] == ["R0", "R1"]
    assert [r.id for r in match_set(rs, "00")] == ["R0"]
    assert [r.id for r in match_set(rs, "11")] == ["R2"]
    for bad in ("0", "011", "0#", "0x"):
        with pytest.raises(SemanticsError):
            match_set(rs, bad)


def test_r2_execution_reads_register_and_last_and_fails_whole():
    rs = lower_rules(parse(RULES))
    r0, r1, r2 = rs.rules
    assert execute_rule(r0, "01")["effects"]["emits"] == ["one"]
    assert execute_rule(r1, "01", last="s3")["effects"]["emits"] == ["s3"]
    out = execute_rule(r2, "10")
    assert out["effects"]["emits"] == [] and out["error"]          # S5: (emit a) is discarded too


# ── CLI ───────────────────────────────────────────────────────────────────────

def test_simulate_cli(tmp_path, capsys):
    f = tmp_path / "s.dna"; f.write_text(SENDER)
    m = tmp_path / "m.json"; m.write_text(json.dumps(SENDER_SERIES))
    assert main(["simulate", str(f), "--metrics", str(m)]) == 0
    out = capsys.readouterr().out
    body, sha = out.rsplit("// sha256 ", 1)
    assert json.loads(body) == json.loads((FIX / "sender.json").read_text())
    assert sha.strip() == run_regulation(graph(SENDER), SENDER_SERIES).sha256()
    m.write_text('{"cusum": 1}')
    with pytest.raises(SystemExit, match="JSON list"):
        main(["simulate", str(f), "--metrics", str(m)])


# ── optional differential against the consumer ───────────────────────────────

def test_differential_against_organism_sim():
    grn_mod = pytest.importorskip("organism_sim.grn")
    from types import SimpleNamespace

    from organism_sim.spec import Gene, Genome
    rng = random.Random(7)
    actions = ["(emit a)", "(emit G0)", "(seq (emit c) (adjust explore 0.5))", FAILS,
               "(if (var cusum) (emit hot))", "(seq " + " ".join(["(emit z)"] * 70) + ")"]
    for _ in range(300):
        n = rng.randint(1, 5)
        ids = [f"G{i}" for i in range(n)]
        genes = []
        for i, gid in enumerate(ids):
            trig = rng.choice(["on_genesis", "continuous", "on_error", f"after {rng.choice(ids)}",
                               f"on_signal {rng.choice(['a', 'c', 'hot', rng.choice(ids)])}",
                               f"when cusum {rng.choice(['<', '>=', '=='])} {rng.choice([0, 1, 3])}"])
            deps = sorted(set(rng.sample(ids[:i], rng.randint(0, min(2, i)))))
            genes.append((gid, trig, rng.choice(actions), deps, sorted(set(rng.sample(["a", "c"], rng.randint(0, 1))))))
        rng.shuffle(genes)
        gr = graph(org(*[g(*x) for x in genes]))
        series = [{"cusum": rng.choice([0, 1, 3]), "last_error": rng.choice([0.0, 1.0])}
                  for _ in range(rng.randint(1, 8))]
        ref = [(r.expressed, r.board) for r in run_regulation(gr, series).ticks]
        agent = SimpleNamespace(engine=SimpleNamespace(p=SimpleNamespace(p_explore=0.1)),
                                organism=SimpleNamespace(state=SimpleNamespace(noise_rate=0, entropy_bits=0)))
        sim = grn_mod.GRN(Genome(genes=[Gene(id=i, name=i, trigger=t, action=a, dependencies=d, outputs=o)
                                        for i, t, a, d, o in genes]), agent)
        sim._apply = lambda adjusts: None
        got = []
        for m in series:
            sim.metrics = lambda m=m: dict(m)
            got.append((sim.step(), sorted(sim.board)))
        assert sim.order == gr.order and got == ref
