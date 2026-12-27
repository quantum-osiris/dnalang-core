"""system-v1: the exit gates of slices 1 and 2.

Slice 1: the same meaning gives the same canonical plan and hash; invalid input never gives a plan.
Slice 2: replay gives the same decisions and receipts; every deny has a stable code; a dry run reaches nothing
outside itself.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path

import pytest

from dnalang.cli import main
from dnalang.system_v1 import (ExternalGrant, LocalDryRunAdapter, Plan, Rejected, SentinelViolation, SystemSyntaxError,
                               authorize, check_system, compile_system, dry_run, lower_system, parse_system, prepare)
from dnalang.system_v1.authorize import REASONS
from dnalang.system_v1.cli import read_facts
from dnalang.system_v1.syntax import GRAMMAR, tokenize

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "system_v1" / "replication_audit.system"
SOURCE = EXAMPLE.read_text(encoding="utf-8")
FACTS = read_facts(EXAMPLE.with_suffix(".facts.json").read_text(encoding="utf-8"))
FIX = REPO / "tests" / "fixtures" / "system_v1"


def codes(source):
    r = check_system(parse_system(source))
    assert (r.typed is None) == bool(r.diagnostics)
    return [d.code for d in r.diagnostics]


def swap(old, new, source=SOURCE):
    assert source.count(old) == 1, (source.count(old), old)
    return source.replace(old, new)


# ── slice 1: the plan ─────────────────────────────────────────────────────────

def test_golden_plan():
    plan = compile_system(SOURCE)
    assert plan.canonical == (FIX / "replication_audit.plan.json").read_bytes()
    assert plan.sha256 == "c4c7e0fdee5ebbac4bd70985fbc7931417878df9d828764a0945053808f4ef40"
    d = plan.data()
    assert d["schema"] == "dnalang.plan.v1" and d["verification"]["status"] == "STATIC_CHECKS_PASSED"
    assert {i["outcome"] for i in d["verification"]["invariants"]} == {"NOT_EVALUATED"}
    assert plan.source_text_sha256 == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert plan.source_text_sha256.encode() not in plan.canonical


def test_plan_bytes_are_rfc8785_and_changing_a_copy_changes_nothing():
    import rfc8785
    plan = compile_system(SOURCE)
    assert rfc8785.dumps(json.loads(plan.canonical)) == plan.canonical
    before = plan.sha256
    plan.data()["grants"].clear()
    assert plan.sha256 == before and plan.data()["grants"]


def blocks(source):
    """The example cut into top-level declarations, and each `{ ... }` body into its members."""
    toks = [t.text if t.kind != "STRING" else json.dumps(t.text, ensure_ascii=False) for t in tokenize(source)][:-1]

    def members(ts):
        out, cur, depth = [], [], 0
        for i, t in enumerate(ts):
            cur.append(t)
            depth += (t in "{([") - (t in "})]") if len(t) == 1 else 0
            ends_block = t == "}" and depth == 0 and ts[i + 1:i + 2] != [";"]
            if (t == ";" and depth == 0) or ends_block:
                out.append(cur)
                cur = []
        assert not cur
        return out
    return toks[:5], members(toks[5:-1])


def shuffled(rng):
    """The same system with declarations, members and steps in another order, and other layout and keyword case."""
    head, decls = blocks(SOURCE)

    def mix(tokens):
        kind = tokens[0]
        if kind in ("component", "workflow", "step", "type"):
            a = tokens.index("{")
            b = len(tokens) - 1 - tokens[::-1].index("}")
            inner = blocks("x x x x {" + " ".join(tokens[a + 1:b]) + "}")[1]
            rng.shuffle(inner)
            # a record's members start with a field name, every other member with a keyword
            tokens = tokens[:a + 1] + [t for m in inner for t in (m if kind == "type" else mix(m))] + tokens[b:]
        return [tokens[0].upper() if rng.random() < 0.5 else tokens[0], *tokens[1:]]
    rng.shuffle(decls)
    text = ""
    for t in head + [t for d in decls for t in mix(d)] + ["}"]:
        text += t + rng.choice([" ", "\n", "\t", " /* note */ ", " // note\n"])
    return text


def test_permuted_declarations_give_the_same_plan_and_receipt():
    rng, want = random.Random(1), compile_system(SOURCE)
    receipt = run(want)
    texts = {shuffled(rng) for _ in range(150)}
    assert len(texts) == 150
    for text in texts:
        plan = compile_system(text)
        assert plan.canonical == want.canonical and plan.source_text_sha256 != want.source_text_sha256
    assert run(plan).canonical == receipt.canonical


@pytest.mark.parametrize("old,new", [
    ("90s", "90000ms"), ("[Store.read_batches]", "[Store.read_batches, Store.read_batches]"),
    ("on load;", "on Store.load;"), ('"replication audit"', '"replication\\u0020audit"'),
])
def test_other_spellings_of_the_same_thing(old, new):
    assert compile_system(swap(old, new)).sha256 == compile_system(SOURCE).sha256


@pytest.mark.parametrize("old,new", [
    ("90s", "91s"), ("limit: 1000", "limit: 1001"), ("version v1 {", "version v1 { type T = { };"), ("ReplicationAudit", "Replicationaudit"),
    ('kind: "verifier"', 'kind: "Verifier"'), ("replication.batch.v1", "replication.batch.v2"),
    ('"replication audit"', '"replication audit "'), (">= 1000", "> 1000"),
    ("resource: Store.read_batches;  effect: allow", "resource: Store.read_batches;  effect: deny"),
])
def test_a_change_in_meaning_changes_the_hash(old, new):
    assert compile_system(swap(old, new)).sha256 != compile_system(SOURCE).sha256


def test_names_keep_their_case_and_keywords_are_not_reserved():
    src = """SYSTEM s Version V1 {
      type t = { a: Int; A: Int; };
      type T = { list: list[t]; };
      component input { Kind: "k"; port output: OUTPUT T; operation kind(on: Int) -> T; capability read: Read on kind; }
      workflow step { Step call { Call: input.kind; input on: -3; Requires: [input.read]; After: []; On_Failure: Abort; } }
    }"""
    d = compile_system(src).data()
    assert [t["id"] for t in d["types"]] == ["T", "t"] and [f["id"] for f in d["types"][1]["fields"]] == ["A", "a"]
    assert d["workflows"][0]["steps"][0]["inputs"][0]["value"] == {"type": "Int", "value": "-3"}
    assert codes(src.replace("Call: input.kind", "Call: input.Kind")) == ["UNKNOWN_REFERENCE"]


def test_numbers_are_exact():
    big = 2 ** 200 + 1
    d = compile_system(swap("limit: 1000", f"limit: {big}")).data()
    assert str(big) in json.dumps(d)
    d = compile_system(swap("90s", "1500ms")).data()
    assert {"num": "3", "den": "2"} in [i["value"].get("seconds") for s in d["workflows"][0]["steps"] for i in s["inputs"]]


def test_contract_documents_are_bound_when_given():
    typed = check_system(parse_system(SOURCE)).typed
    a, b = lower_system(typed), lower_system(typed, contracts={"replication.batch.v1": b"{}"})
    first = {x["id"]: x["contract"] for x in b.data()["bindings"]}["batch_feed"]
    assert first["document_sha256"] == hashlib.sha256(b"{}").hexdigest() and a.sha256 != b.sha256
    assert {x["contract"]["document_sha256"] for x in a.data()["bindings"]} == {None}
    with pytest.raises(ValueError, match="no binding uses contract"):
        lower_system(typed, contracts={"other": b""})


def test_the_grammar_file_is_the_grammar_in_the_code():
    text = (REPO / "docs" / "grammar" / "system-v1.ebnf").read_text(encoding="utf-8")
    assert re.sub(r"\(\*.*?\*\)\s*", "", text, count=1, flags=re.S) == GRAMMAR


# ── slice 1: invalid input never gives a plan ─────────────────────────────────

BAD = [
    # names
    ("type Report =", "type Batch =", "DUPLICATE_NAME"), ("component Verifier", "component Store", "DUPLICATE_NAME"),
    ("passed: Bool", "batch: Bool", "DUPLICATE_NAME"), ("port reports: input Report;", "port load: input Report;", "DUPLICATE_NAME"),
    ("step save", "step load", "DUPLICATE_NAME"), ("grant may_verify", "grant may_read", "DUPLICATE_NAME"),
    ("invariant fresh", "invariant enough_shots", "DUPLICATE_NAME"), ("limit: Int", "limit: Int, limit: Int", "DUPLICATE_NAME"),
    ("input limit: 1000;", "input limit: 1000; input limit: 1000;", "DUPLICATE_NAME"),
    ("type Report =", "type string = { }; type Report =", "RESERVED_NAME"),
    # types
    ("shots: Int; window", "shots: Integer; window", "UNKNOWN_TYPE"), ("shots: Int; window", "shots: int; window", "UNKNOWN_TYPE"),
    ("findings: list[String]", "findings: list[Finding]", "UNKNOWN_TYPE"),
    ("batch_id: String;", "batch_id: String; r: Report;", "RECURSIVE_TYPE"),
    # components, ports, bindings
    ('kind: "verifier";', "", "MEMBER_COUNT"), ('kind: "verifier";', 'kind: "a"; kind: "b";', "MEMBER_COUNT"),
    ('kind: "verifier";', 'kind: "";', "EMPTY_STRING"), ('"replication.batch.v1"', '""', "EMPTY_STRING"),
    ("to: Verifier.batches", "to: Verifier.reports", "DIRECTION_MISMATCH"), ("from: Store.batches", "from: Store.reports", "DIRECTION_MISMATCH"),
    ("to: Verifier.batches", "to: Store.reports", "TYPE_MISMATCH"), ("to: Verifier.batches", "to: Verifier.verify", "UNKNOWN_REFERENCE"),
    ("on load;", "on verify;", "UNKNOWN_REFERENCE"), ("on load;", "on Verifier.verify;", "UNKNOWN_REFERENCE"),
    # steps
    ("call: Store.load;", "call: Store.fetch;", "UNKNOWN_REFERENCE"), ("call: Store.load;", "call: Store.batches;", "UNKNOWN_REFERENCE"),
    ("call: Store.load;", "", "MEMBER_COUNT"), ("after: [];", "", "MEMBER_COUNT"), ("after: [];", "after: []; after: [];", "MEMBER_COUNT"),
    ("requires: [Store.read_batches];", "", "MEMBER_COUNT"), ("after: []; on_failure: abort;", "after: [];", "MEMBER_COUNT"),
    ("input limit: 1000;", "", "INPUT_MISSING"), ("input limit: 1000;", "input Limit: 1000;", "INPUT_UNKNOWN"),
    ("input limit: 1000;", 'input limit: "1000";', "TYPE_MISMATCH"), ("input limit: 1000;", "input limit: 1000s;", "TYPE_MISMATCH"),
    ("input limit: 1000;", "input limit: true;", "TYPE_MISMATCH"), ("input shots: load.shots;", "input shots: load.window;", "TYPE_MISMATCH"),
    ("input shots: load.shots;", "input shots: load.shot;", "UNKNOWN_REFERENCE"), ("input batch: load;", "input batch: loaded;", "UNKNOWN_REFERENCE"),
    ("input batch: load;", "input batch: save;", "UNSCHEDULED_REFERENCE"), ("input limit: 1000;", "input limit: load.shots;", "UNSCHEDULED_REFERENCE"),
    ("after: [];", "after: [save];", "DEPENDENCY_CYCLE"), ("after: [];", "after: [load];", "DEPENDENCY_CYCLE"),
    ("after: [];", "after: [ghost];", "UNKNOWN_REFERENCE"),
    # capabilities and grants
    ("requires: [Verifier.run_checks]", "requires: [Verifier.run]", "UNKNOWN_REFERENCE"),
    ("requires: [Verifier.run_checks]", "requires: []", "CAPABILITY_NOT_REQUIRED"),
    ("requires: [Verifier.run_checks]", "requires: [Store.read_batches]", "CAPABILITY_NOT_REQUIRED"),
    ("resource: Verifier.run_checks", "resource: Verifier.verify", "UNKNOWN_REFERENCE"), ("action: execute", "action: admin", "GRANT_ACTION_MISMATCH"),
    ('grant may_read   { principal: "auditor"', 'grant may_read { principal: ""', "EMPTY_STRING"),
    # invariants
    ("env.shots >= 1000", "env.shots >= 1000 ; } invariant more { assert: env.shots < 3s", "TYPE_MISMATCH"),
    ("env.shots >= 1000", '1 == "1"', "TYPE_MISMATCH"), ("env.shots >= 1000", 'env.shots >= "1000"', "TYPE_MISMATCH"),
    ("env.shots >= 1000", "env.ok < true", "TYPE_MISMATCH"),
]


@pytest.mark.parametrize("old,new,code", BAD, ids=[f"{c}-{i}" for i, (_, _, c) in enumerate(BAD)])
def test_static_errors(old, new, code):
    found = codes(swap(old, new))
    assert code in found
    with pytest.raises(ValueError, match=code):
        compile_system(swap(old, new))


SYNTAX = [
    ("system ReplicationAudit", "ReplicationAudit", "expected 'system'"), ("version v1", "version v2", "expected 'v1'"),
    ("limit: 1000", "limit: 1.5", "decimal literals"), ("90s", "90m", "unknown unit 'm'"), ("90s", "1.5s", "decimal literals"),
    ("invariant fresh", "invariant true", "cannot be a name"), ("on_failure: abort; }\n    step verify", "on_failure: retry; }\n step verify", "expected 'abort'"),
    ("all(env.age", "all(", "expected"), ("env.shots >= 1000", "env.shots", "expected a comparison"), ("env.shots >= 1000", "all()", "expected a value"),
    ('"replication audit"', '"replication\naudit"', "unterminated string"), ('"replication audit"', '"\\q"', "unknown escape"),
    ('"replication audit"', '"\\ud83d"', "surrogate"), ("system Rep", "/* system Rep", "unterminated block comment"),
    ("version v1 {", "version v1 { service s { }", "expected 'type'"), ("version v1 {", "version v1 { workflow w { }", "has no step"),
    ("component Store", "component Störe", "unexpected character 'ö'"), ("effect: allow; }\n\n", "effect: maybe; }\n\n", "expected 'allow' or 'deny'"),
]


@pytest.mark.parametrize("old,new,why", SYNTAX, ids=[str(i) for i in range(len(SYNTAX))])
def test_syntax_errors_have_a_position(old, new, why):
    with pytest.raises(SystemSyntaxError, match=re.escape(why)) as e:
        parse_system(swap(old, new))
    assert re.match(r"^\d+:\d+: ", str(e.value))


def test_diagnostics_are_complete_ordered_and_located():
    r = check_system(parse_system(swap("limit: 1000", 'limit: "x"', swap("90s", "9", swap("version v1 {", "version v1 { type T = { a: Q; };")))))
    assert [d.code for d in r.diagnostics] == ["UNKNOWN_TYPE", "TYPE_MISMATCH", "TYPE_MISMATCH"]
    line = next(i for i, text in enumerate(SOURCE.splitlines(), 1) if "input limit" in text)
    assert r.diagnostics[1].pos.line == line


def test_a_system_that_failed_its_checks_cannot_be_lowered():
    with pytest.raises(TypeError):
        lower_system(parse_system(SOURCE))
    with pytest.raises(TypeError):
        lower_system(check_system(parse_system(swap("after: [];", "after: [load];"))).typed)


def test_records_may_hold_themselves_through_a_list():
    assert codes("system s version v1 { type T = { kids: list[T]; }; }") == []
    assert codes("system s version v1 { type A = { b: B; }; type B = { a: A; }; }") == ["RECURSIVE_TYPE"]


def test_nesting_is_bounded():
    deep = "system s version v1 { invariant i { assert: " + "not(" * 5000 + "a == 1" + ")" * 5000 + "; } }"
    with pytest.raises(SystemSyntaxError, match="nested more than"):
        parse_system(deep)
    with pytest.raises(SystemSyntaxError, match="nested more than"):
        parse_system("system s version v1 { type T = { f: " + "list[" * 5000 + "Int" + "]" * 5000 + "; }; }")


def test_long_dependency_chains_do_not_recurse():
    steps = [f"step s{i:05} {{ call: C.op; requires: [C.cap]; after: [{f's{i - 1:05}' if i else ''}]; on_failure: abort; }}" for i in range(1500)]
    src = 'system s version v1 { component C { kind: "k"; operation op() -> Bool; capability cap: read on op; } workflow w { %s } }'
    assert len(compile_system(src % " ".join(steps)).data()["workflows"][0]["steps"]) == 1500
    assert codes(src % " ".join([steps[0].replace("after: []", "after: [s01499]"), *steps[1:]])).count("DEPENDENCY_CYCLE") == 1


def test_damaged_sources_give_a_diagnostic_or_a_plan_and_nothing_else():
    """Token-level damage: whatever comes out, it is a syntax error, a list of diagnostics, or a well-formed plan."""
    rng = random.Random(20261227)
    toks = [t.text if t.kind != "STRING" else json.dumps(t.text) for t in tokenize(SOURCE)][:-1]
    pool = sorted(set(toks)) + ["0", "-1", "3s", "true", '""', "zz", "==", "not", "list"]
    seen = {"syntax": 0, "check": 0, "plan": 0}
    for _ in range(4000):
        ts = list(toks)
        for _ in range(rng.choice([1, 1, 2, 3])):
            i = rng.randrange(len(ts))
            kind = rng.randrange(4)
            if kind == 0:
                del ts[i]
            elif kind == 1:
                ts[i] = rng.choice(pool)
            elif kind == 2:
                ts.insert(i, rng.choice(pool))
            else:
                j = rng.randrange(len(ts))
                ts[i], ts[j] = ts[j], ts[i]
        try:
            r = check_system(parse_system(" ".join(ts)))
        except SystemSyntaxError:
            seen["syntax"] += 1
            continue
        if r.typed is None:
            assert r.diagnostics
            seen["check"] += 1
        else:
            plan = lower_system(r.typed)
            authorize(plan, "auditor", facts=FACTS)
            seen["plan"] += 1
    assert min(seen.values()) > 50, seen


# ── slice 2: authorization ────────────────────────────────────────────────────

def run(plan, adapter=None, principal="auditor", facts=FACTS, **kw):
    return dry_run(prepare(plan, authorize(plan, principal, facts=facts, **kw)), adapter)


def reason(source=SOURCE, principal="auditor", facts=FACTS, **kw):
    return authorize(compile_system(source), principal, facts=facts, **kw).reasons


def external(plan, **kw):
    base = dict(principal="auditor", effect="allow", plan_sha256=plan.sha256, issuer="owner")
    caps = {"Store.read_batches": "read", "Verifier.run_checks": "execute", "Store.write_reports": "write"}
    return [ExternalGrant(**{**base, "action": a, "capability": c, **kw}) for c, a in caps.items()]


def yes(grant):
    return True


def test_default_is_deny_and_the_specification_can_allow_a_dry_run():
    assert reason() == [("ALLOWED", "")]
    ungranted = re.sub(r"\n  grant .*", "", SOURCE)
    assert reason(ungranted) == [("GRANT_MISSING", c) for c in ("Store.read_batches", "Store.write_reports", "Verifier.run_checks")]
    assert reason(principal="Auditor")[0][0] == "GRANT_MISSING"
    assert ("PRINCIPAL_MISSING", "") in reason(principal="") and ("PRINCIPAL_MISSING", "") in reason(principal=None)


@pytest.mark.parametrize("allow,deny,other_deny", list(itertools.product([False, True], repeat=3)))
def test_truth_table_for_one_capability(allow, deny, other_deny):
    src = re.sub(r"\n  grant may_verify.*", "", SOURCE)
    grants = [("a", "auditor", "allow")] * allow + [("d", "auditor", "deny")] * deny + [("o", "eve", "deny")] * other_deny
    text = "".join(f'grant {n} {{ principal: "{p}"; action: execute; resource: Verifier.run_checks; effect: {e}; }}' for n, p, e in grants)
    want = "GRANT_DENIED" if deny else "ALLOWED" if allow else "GRANT_MISSING"
    assert [c for c, _ in reason(swap("version v1 {", "version v1 { " + text, src))] == [want]


def test_governed_mode_needs_authenticated_grants_for_this_plan():
    plan = compile_system(SOURCE)

    def why(grants=(), authenticate=None):
        return {c for c, _ in authorize(plan, "auditor", facts=FACTS, grants=grants, authenticate=authenticate, mode="governed").reasons}
    assert why() == {"GRANT_MISSING"}                                    # the specification cannot grant itself this
    assert why(external(plan), yes) == {"ALLOWED"}
    assert why(external(plan)) == {"GRANT_UNAUTHENTICATED", "GRANT_MISSING"}
    assert why(external(plan), lambda g: 1) == {"GRANT_UNAUTHENTICATED", "GRANT_MISSING"}       # only True is a yes
    assert why(external(plan), lambda g: 1 / 0) == {"GRANT_UNAUTHENTICATED", "GRANT_MISSING"}
    assert why(external(plan, plan_sha256="0" * 64), yes) == {"GRANT_FOR_OTHER_PLAN"}
    assert why(external(plan, principal="eve"), yes) == {"GRANT_MISSING"}
    assert why(external(plan, action="admin"), yes) == {"GRANT_MISSING"}
    assert why(external(plan) + external(plan, effect="deny")[:1], yes) == {"GRANT_DENIED"}
    assert why(external(plan) + external(plan, effect="deny", plan_sha256="0" * 64), yes) == {"ALLOWED"}


def test_a_deny_in_the_specification_holds_in_governed_mode():
    plan = compile_system(swap("resource: Store.write_reports; effect: allow", "resource: Store.write_reports; effect: deny"))
    d = authorize(plan, "auditor", facts=FACTS, grants=external(plan), authenticate=yes, mode="governed")
    assert d.reasons == [("GRANT_DENIED", "Store.write_reports")]


@pytest.mark.parametrize("bad", [None, {}, "grant"])
def test_malformed_grants_deny_even_when_the_rest_would_allow(bad):
    assert reason(grants=[bad], authenticate=yes) == [("GRANT_MALFORMED", "")]


@pytest.mark.parametrize("field,value", [("principal", ""), ("principal", 7), ("action", "own"), ("effect", "ALLOW"), ("plan_sha256", None),
                                         ("issuer", ""), ("capability", "\ud800")])
def test_malformed_grant_fields_deny(field, value):
    plan = compile_system(SOURCE)
    assert authorize(plan, "auditor", facts=FACTS, grants=external(plan, **{field: value}), authenticate=yes).reasons == [("GRANT_MALFORMED", "")]


def test_a_call_no_capability_covers_is_denied():
    src = swap("    capability run_checks: execute on verify;\n", "", swap("requires: [Verifier.run_checks]", "requires: []"))
    assert reason(re.sub(r"\n  grant may_verify.*", "", src)) == [("CALL_HAS_NO_CAPABILITY", "audit.verify")]


def test_a_plan_without_steps_is_denied():
    assert authorize(compile_system("system s version v1 { }"), "auditor").reasons == [("PLAN_HAS_NO_STEPS", "")]


@pytest.mark.parametrize("shots,want", [
    (1000, []), (999, ["INVARIANT_FALSE"]), (None, ["INVARIANT_INDETERMINATE"]), (True, ["INVARIANT_INDETERMINATE"]),
    ("4096", ["INVARIANT_INDETERMINATE"]), (4096.0, ["INVARIANT_INDETERMINATE"]), (Fraction(4096), ["INVARIANT_INDETERMINATE"]),
    (float("nan"), ["INVARIANT_INDETERMINATE"]), (10 ** 5000, ["INVARIANT_INDETERMINATE"]),
], ids=["enough", "too-few", "absent", "bool", "string", "float", "duration", "nan", "too-long"])
def test_missing_and_mistyped_facts_never_satisfy_an_invariant(shots, want):
    facts = {k: v for k, v in {**FACTS, "env.shots": shots}.items() if v is not None}
    assert [c for c, _ in reason(facts=facts)] == (want or ["ALLOWED"])


def test_a_partly_unknown_invariant_is_not_true():
    def outcome(predicate, facts):
        d = authorize(compile_system(f"system s version v1 {{ invariant i {{ assert: {predicate}; }} }}"), "p", facts=facts)
        return d.data()["invariants"][0]["outcome"]
    assert outcome("any(a == 1, b == 1)", {"a": 1}) == "INDETERMINATE"
    assert outcome("all(a == 1, b == 1)", {"a": 2}) == "INDETERMINATE"
    assert outcome("not(b == 1)", {}) == "INDETERMINATE"
    assert outcome("any(a == 1, b == 1)", {"a": 1, "b": 2}) == "TRUE"
    assert outcome("not(all(a == 1, b == 1))", {"a": 1, "b": 2}) == "TRUE"
    assert outcome("a == b", {"a": "x", "b": "x"}) == "TRUE" and outcome("a < b", {"a": "x", "b": "y"}) == "INDETERMINATE"
    assert outcome("a <= 1ms", {"a": Fraction(1, 1000)}) == "TRUE" and outcome("a == b", {"a": 1, "b": True}) == "INDETERMINATE"
    assert outcome("a != b", {"a": b"x", "b": b"y"}) == "TRUE" and outcome('a != "x"', {"a": ""}) == "TRUE"
    assert outcome("a == 1", [("a", 1)]) == "INDETERMINATE"


def test_every_reason_is_documented_and_listed():
    text = (REPO / "docs" / "SYSTEM_V1.md").read_text(encoding="utf-8")
    assert all(f"`{code}`" in text for code in REASONS)
    used = set(re.findall(r'"((?:GRANT|PLAN|PRINCIPAL|CALL|FACTS)_[A-Z_]+|ALLOWED)"', (REPO / "dnalang/system_v1/authorize.py").read_text(encoding="utf-8")))
    assert used | {"INVARIANT_FALSE", "INVARIANT_INDETERMINATE"} == set(REASONS)


# ── slice 2: the dry run ──────────────────────────────────────────────────────

def test_receipt_says_what_happened_and_what_did_not():
    plan, adapter = compile_system(SOURCE), LocalDryRunAdapter()
    decision = authorize(plan, "auditor", facts=FACTS)
    r = dry_run(prepare(plan, decision), adapter).data()
    assert (r["label"], r["hardware"], r["executed"]) == ("SIMULATED", False, False)
    assert r["plan_sha256"] == plan.sha256 and r["authorization_sha256"] == decision.sha256
    assert r["adapter_contract"] == "dnalang.adapter.local_dry_run.v1" and r["compiler"].startswith("dnalang ")
    assert [c["step"] for c in adapter.calls] == ["load", "verify", "save"]
    assert adapter.calls[1]["inputs"][1] == {"id": "shots", "value": {"type": "Int", "step": "load", "path": ["shots"]}}


REPLAY = textwrap.dedent("""
    import sys; sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from dnalang.system_v1 import authorize, compile_system, dry_run, prepare
    from dnalang.system_v1.cli import read_facts
    p = Path(sys.argv[1]) / "examples/system_v1/replication_audit.system"
    plan = compile_system(p.read_text(encoding="utf-8"))
    d = authorize(plan, "auditor", facts=read_facts(p.with_suffix(".facts.json").read_text(encoding="utf-8")))
    print(plan.sha256, d.sha256, dry_run(prepare(plan, d)).sha256)
""")


def test_replay_in_other_processes_gives_the_same_hashes():
    plan = compile_system(SOURCE)
    decision = authorize(plan, "auditor", facts=FACTS)
    want = [plan.sha256, decision.sha256, dry_run(prepare(plan, decision)).sha256]
    for seed in ("0", "1", "4242"):
        r = subprocess.run([sys.executable, "-c", REPLAY, str(REPO)], capture_output=True, text=True, timeout=120,
                           env={"PYTHONHASHSEED": seed, "PATH": "", "PYTHONPATH": ":".join(p for p in sys.path if "site-packages" in p)})
        assert r.stdout.split() == want, r.stderr[-800:]


DIAMOND = """system d version v1 {
  component C { kind: "k"; operation op() -> Bool; capability cap: execute on op; }
  workflow w { %s }
  grant g { principal: "p"; action: execute; resource: C.cap; effect: allow; }
}""" % " ".join(f"step {n} {{ call: C.op; requires: [C.cap]; after: [{a}]; on_failure: abort; }}"
                for n, a in (("z", ""), ("b", "a"), ("a", ""), ("d", "b, c"), ("c", "a"), ("e", "d")))


def test_schedule_is_by_dependency_then_name():
    r = run(compile_system(DIAMOND), principal="p").data()
    assert [s["id"] for s in r["workflows"][0]["steps"]] == ["a", "b", "c", "d", "e", "z"]


def test_a_failure_stops_every_dependent_and_nothing_else():
    adapter = LocalDryRunAdapter(fail=["w.b"])
    w = run(compile_system(DIAMOND), adapter, principal="p").data()["workflows"][0]
    assert {s["id"]: s["status"] for s in w["steps"]} == {
        "a": "SIMULATED", "b": "SIMULATED_FAILURE", "c": "SIMULATED", "d": "SKIPPED", "e": "SKIPPED", "z": "SIMULATED"}
    assert w["outcome"] == "ABORTED" and [c["step"] for c in adapter.calls] == ["a", "b", "c", "z"]


def test_prepare_takes_only_an_allow_for_this_exact_plan():
    plan, other = compile_system(SOURCE), compile_system(swap("90s", "91s"))
    ok = authorize(plan, "auditor", facts=FACTS)
    for args, code in (((other, ok), "PLAN_HASH_MISMATCH"), ((plan, authorize(plan, "eve", facts=FACTS)), "NOT_AUTHORIZED"),
                       ((plan, ok, object()), "ADAPTER_CONTRACT_UNKNOWN")):
        with pytest.raises(Rejected) as e:
            prepare(*args)
        assert e.value.code == code
    swapped = prepare(plan, ok).__class__(other, ok, "dnalang.adapter.local_dry_run.v1", ())
    with pytest.raises(Rejected, match="PLAN_HASH_MISMATCH"):
        dry_run(swapped)
    reordered = prepare(plan, ok).__class__(plan, ok, "dnalang.adapter.local_dry_run.v1", (("audit", ("save", "verify", "load")),))
    with pytest.raises(Rejected, match="PREPARED_PLAN_MISMATCH"):
        dry_run(reordered)
    with pytest.raises(TypeError):
        authorize(plan.data(), "auditor")
    assert isinstance(plan, Plan)


def _open_read(p): open(p).read()
def _open_write(p): open(p, "w")
def _remove(p): __import__("os").remove(p)
def _mkdir(p): __import__("os").mkdir(str(p) + "d")
def _socket(p): __import__("socket").socket()
def _lookup(p): __import__("socket").getaddrinfo("localhost", 80)
def _process(p): subprocess.Popen([sys.executable, "-c", ""])
def _shell(p): __import__("os").system("true")
def _thread(p): __import__("threading").Thread(target=print).start()
def _sqlite(p): __import__("sqlite3").connect(":memory:")
def _listdir(p): __import__("os").listdir(".")
def _environ(p): __import__("os").putenv("A", "B")


@pytest.mark.parametrize("effect", [_open_read, _open_write, _remove, _mkdir, _socket, _lookup, _process, _shell, _thread, _sqlite, _listdir, _environ])
@pytest.mark.parametrize("hide", [False, True], ids=["raises", "swallowed"])
def test_an_adapter_that_reaches_outside_gets_no_receipt(tmp_path, effect, hide):
    import sqlite3  # noqa: F401  (imported now: importing opens files)
    target = tmp_path / "f"
    target.write_text("kept")

    class Leaky(LocalDryRunAdapter):
        def simulate(self, call):
            try:
                effect(target)
            except Exception as e:
                if not hide:
                    raise RuntimeError("wrapped") from e
            return True
    plan = compile_system(SOURCE)
    if effect is _environ and sys.version_info < (3, 9):
        pytest.skip("os.putenv has no audit event")
    with pytest.raises(SentinelViolation) as e:
        run(plan, Leaky())
    assert e.value.events and target.read_text() == "kept" and list(tmp_path.iterdir()) == [target]
    run(plan)                                                   # and the process is usable again
    assert subprocess.run([sys.executable, "-c", ""]).returncode == 0


def test_an_adapter_error_is_an_error_and_its_result_must_be_a_bool():
    class Broken(LocalDryRunAdapter):
        def simulate(self, call):
            raise KeyError("mine")

    class Vague(LocalDryRunAdapter):
        def simulate(self, call):
            return "ok"
    with pytest.raises(KeyError, match="mine"):
        run(compile_system(SOURCE), Broken())
    with pytest.raises(Rejected, match="ADAPTER_RESULT_INVALID"):
        run(compile_system(SOURCE), Vague())


def test_compiling_and_authorizing_reach_nothing_outside_either():
    from dnalang.system_v1.dryrun import _sentinels
    run(compile_system(SOURCE))                                 # everything imported
    with _sentinels() as events:
        plan = compile_system(SOURCE)
        authorize(plan, "auditor", facts=FACTS)
    assert events == []


# ── the command line, and what this module leaves alone ───────────────────────

def test_cli(tmp_path, capsys):
    ok = [str(EXAMPLE)]
    facts = ["--facts", str(EXAMPLE.with_suffix(".facts.json"))]
    assert main(["system", "check", *ok]) == 0 and capsys.readouterr().out == "ok\n"
    assert main(["system", "plan", *ok]) == 0
    body, sha = capsys.readouterr().out.rsplit("// plan_sha256 ", 1)
    assert json.loads(body) == compile_system(SOURCE).data() and sha.strip() == compile_system(SOURCE).sha256
    assert main(["system", "dry-run", *ok, "--principal", "auditor", *facts]) == 0
    assert "SIMULATED; nothing was executed" in capsys.readouterr().out
    assert main(["system", "dry-run", *ok, "--principal", "auditor", *facts, "--fail", "audit.load"]) == 1
    assert capsys.readouterr().out.count('"SKIPPED"') == 2
    assert main(["system", "dry-run", *ok, "--principal", "eve", *facts]) == 1 and "GRANT_MISSING" in capsys.readouterr().out
    bad = tmp_path / "bad.system"
    bad.write_text(swap("after: [];", "after: [load];"))
    assert main(["system", "check", str(bad)]) == 1 and "DEPENDENCY_CYCLE" in capsys.readouterr().out
    doc = tmp_path / "doc.json"
    doc.write_bytes(b"{}")
    assert main(["system", "plan", *ok, "--contract", f"replication.batch.v1={doc}"]) == 0
    assert hashlib.sha256(b"{}").hexdigest() in capsys.readouterr().out
    bad.write_text("system")
    with pytest.raises(SystemExit, match="expected a name"):
        main(["system", "plan", str(bad)])


@pytest.mark.parametrize("text,why", [('{"a": 1, "a": 2}', "given twice"), ('{"a": 1.0}', "not a whole number"), ('{"a": NaN}', "not a whole number"),
                                      ('{"a": null}', "must be"), ('{"a": {"duration": "5"}}', "not a duration"), ("[]", "JSON object")])
def test_facts_file(text, why):
    with pytest.raises(ValueError, match=why):
        read_facts(text)


def test_organisms_are_untouched_by_system_v1():
    from dnalang import parse
    from dnalang.lexer import LexError
    with pytest.raises(LexError):
        parse(SOURCE)
    with pytest.raises(SystemSyntaxError):
        parse_system((REPO / "examples" / "bell.dna").read_text(encoding="utf-8"))
