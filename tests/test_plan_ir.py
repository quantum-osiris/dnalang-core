"""ADS-05 / ADS-06 PlanIR DAG compiler, default-deny authorization, and sentinel dry-run tests."""
from __future__ import annotations

import socket
import subprocess

import pytest
import rfc8785

from dnalang import (
    MAX_SAFE_INT,
    PLAN_IR_SCHEMA,
    PLAN_RECEIPT_SCHEMA,
    DryRunSentinelViolation,
    JCSLedger,
    LedgerIntegrityError,
    PlanAuthorizationError,
    PlanIR,
    PlanStep,
    PlanValidationError,
    append_receipt,
    authorize_plan,
    check,
    compile_plan,
    dry_run_plan,
    evaluate_plan_dry_run,
    lower,
    lower_plan,
    parse,
)


def test_plan_block_inside_organism_lowers_to_canonical_plan_ir_dag() -> None:
    src = """
    lang dna 0.5;
    organism SchemaDeploy {
        meta { owner: "horus" }
        plan MigrateV2 {
            step verify_post {
                action: "sqlite.verify_schema_v2",
                effects: ["db.read", "receipt.emit"],
                requires: ["schema_v2_applied"],
                ensures: ["schema_v2_verified"],
                depends_on: ["apply_ddl"],
            }
            step backup_snapshot {
                action: "sqlite.snapshot",
                effects: ["fs.write"],
                requires: ["db_online"],
                ensures: ["backup_ready"],
            }
            step apply_ddl {
                action: "sqlite.migrate_up",
                effects: ["db.write", "ledger.append"],
                requires: ["backup_ready", "schema_v1_hash_ok"],
                ensures: ["schema_v2_applied"],
                depends_on: ["backup_snapshot"],
            }
        }
    }
    """
    org = parse(src)
    diag = check(org)
    assert diag.ok(), diag.errors

    plan = lower_plan(org)
    assert plan.schema == PLAN_IR_SCHEMA
    assert plan.name == "MigrateV2"
    assert plan.organism == "SchemaDeploy"
    assert plan.lang_version == "0.5"
    assert plan.topological_order == ("backup_snapshot", "apply_ddl", "verify_post")
    assert plan.all_declared_effects() == ("fs.write", "db.write", "ledger.append", "db.read", "receipt.emit")
    assert plan.to_jcs_bytes() == rfc8785.dumps(plan.to_dict())
    assert len(plan.plan_digest()) == 64


def test_plan_ir_jcs_digest_is_invariant_to_step_declaration_order() -> None:
    src_a = """
    lang dna 0.5;
    plan Deploy {
        step a { action: "init", ensures: ["a_done"] }
        step b { action: "build", requires: ["a_done"], ensures: ["b_done"], depends_on: ["a"] }
        step c { action: "audit", requires: ["a_done"], ensures: ["c_done"], depends_on: ["a"] }
        step d { action: "ship", requires: ["b_done", "c_done"], depends_on: ["c", "b"] }
    }
    """
    src_b = """
    lang dna 0.5;
    plan Deploy {
        step d { action: "ship", requires: ["b_done", "c_done"], depends_on: ["b", "c"] }
        step c { action: "audit", requires: ["a_done"], ensures: ["c_done"], depends_on: ["a"] }
        step b { action: "build", requires: ["a_done"], ensures: ["b_done"], depends_on: ["a"] }
        step a { action: "init", ensures: ["a_done"] }
    }
    """
    pa = compile_plan(src_a)
    pb = compile_plan(src_b)
    assert pa.topological_order == ("a", "b", "c", "d")
    assert pb.topological_order == ("a", "b", "c", "d")
    assert pa.plan_digest() == pb.plan_digest()


def test_plan_ir_rejects_cycles_self_deps_duplicates_and_undeclared_steps() -> None:
    cyc_src = """
    organism BadCycle {
        plan Cyc {
            step s1 { action: "a", depends_on: ["s3"] }
            step s2 { action: "b", depends_on: ["s1"] }
            step s3 { action: "c", depends_on: ["s2"] }
        }
    }
    """
    org_cyc = parse(cyc_src)
    diag = check(org_cyc)
    assert not diag.ok()
    assert any("dependency cycle detected" in err for err in diag.errors)

    with pytest.raises(PlanValidationError, match="undeclared step 'ghost'"):
        compile_plan('plan Missing { step s1 { action: "run", depends_on: ["ghost"] } }')

    with pytest.raises(PlanValidationError, match="depends on itself"):
        compile_plan('plan SelfDep { step s1 { action: "run", depends_on: ["s1"] } }')

    with pytest.raises(PlanValidationError, match="duplicate step 's1'"):
        compile_plan('plan Dup { step s1 { action: "a" } step s1 { action: "b" } }')


def test_plan_ir_enforces_strict_int53_on_params() -> None:
    with pytest.raises(LedgerIntegrityError, match="safe integer bound"):
        PlanIR.build(
            name="UnsafeIntPlan",
            steps=[PlanStep(step_id="s1", action="noop", params={"ns": MAX_SAFE_INT + 1})],
        )


def test_dry_run_evaluator_propagates_postconditions_and_halts_on_missing_precondition() -> None:
    plan = PlanIR.build(
        name="QuantumWorkflow",
        steps=[
            PlanStep(
                step_id="calibrate",
                action="qpu.read_calibration",
                effects=("qpu.describe",),
                preconditions=("backend_online",),
                postconditions=("calibration_fresh",),
            ),
            PlanStep(
                step_id="compile_circuit",
                action="dnalang.lower_pcid",
                effects=("compiler.emit_pcid",),
                preconditions=("calibration_fresh", "lcid_verified"),
                postconditions=("pcid_ready",),
                depends_on=("calibrate",),
            ),
            PlanStep(
                step_id="record_ledger",
                action="ledger.write_ahead",
                effects=("ledger.append",),
                preconditions=("pcid_ready",),
                postconditions=("wal_committed",),
                depends_on=("compile_circuit",),
            ),
        ],
    )

    halted = evaluate_plan_dry_run(plan, initial_facts=["backend_online"])
    assert not halted.ok
    assert halted.dry_run_only is True
    assert halted.halted_at == "compile_circuit"
    assert [r.status for r in halted.step_receipts] == ["simulated_ok", "halted_precondition", "skipped"]
    assert halted.step_receipts[1].missing_preconditions == ("lcid_verified",)
    assert halted.accumulated_effects == ("qpu.describe",)

    ok_run = evaluate_plan_dry_run(plan, initial_facts=["lcid_verified", "backend_online"])
    assert ok_run.ok
    assert ok_run.halted_at is None
    assert [r.status for r in ok_run.step_receipts] == ["simulated_ok", "simulated_ok", "simulated_ok"]
    assert ok_run.accumulated_effects == ("qpu.describe", "compiler.emit_pcid", "ledger.append")
    assert "wal_committed" in ok_run.final_facts
    assert ok_run.trace_digest() == evaluate_plan_dry_run(plan, initial_facts=["backend_online", "lcid_verified"]).trace_digest()


def test_hybrid_circuit_and_plan_organism_preserves_v04_circuit_lowering() -> None:
    src = """
    organism HybridBell {
        gene bell() on a, b {
            helix a;
            bond a, b;
        }
        genome {
            bell() @ [0, 1];
        }
        plan ExecuteBell {
            step preflight { action: "check_heron", ensures: ["heron_ok"] }
            step dispatch  { action: "run_lcid", requires: ["heron_ok"], effects: ["qpu.submit"], depends_on: ["preflight"] }
        }
    }
    """
    org = parse(src)
    circ = lower(org)
    assert circ.n_qubits == 2
    plan = lower_plan(org, "ExecuteBell")
    assert plan.topological_order == ("preflight", "dispatch")


def test_default_deny_authorize_plan_and_plan_receipt_v1(tmp_path) -> None:
    plan = compile_plan(
        """
        lang dna 0.5;
        plan MigrateSchema {
            step snap { action: "sqlite.snapshot", effects: ["fs.write"], ensures: ["snap_ok"] }
            step ddl  { action: "sqlite.migrate", effects: ["db.write", "ledger.append"], requires: ["snap_ok"], depends_on: ["snap"] }
        }
        """
    )

    # 1. Default-deny with empty grants blocks every step
    denied = authorize_plan(plan)
    assert denied.authorized is False
    assert denied.authority_granted is False
    assert len(denied.denied_steps) == 2

    # 2. Partial grants fail closed when fail_closed=True or via dry_run_plan
    with pytest.raises(PlanAuthorizationError, match="default-deny blocked"):
        authorize_plan(plan, {"actions": ["sqlite.*"], "effects": ["fs.write"]}, fail_closed=True)
    with pytest.raises(PlanAuthorizationError, match="default-deny blocked"):
        dry_run_plan(plan, grants={"actions": ["sqlite.*"], "effects": ["fs.write"]})

    # 3. Global '*' wildcard grants are rejected (SYS-023)
    with pytest.raises(PlanAuthorizationError, match="global wildcard"):
        authorize_plan(plan, ["*"])

    # 4. Scoped grants pass authorization and emit canonical `dnalang.plan_receipt.v1`
    grants = {"actions": ["sqlite.*"], "effects": ["fs.write", "db.*", "ledger.append"]}
    auth = authorize_plan(plan, grants, fail_closed=True)
    assert auth.authorized is True
    assert auth.authority_granted is False

    receipt = dry_run_plan(plan, grants=grants)
    assert receipt.schema == PLAN_RECEIPT_SCHEMA
    assert receipt.ok is True
    assert receipt.authorized is True
    assert receipt.zero_io_verified is True
    assert receipt.dry_run_only is True
    assert receipt.authority_granted is False
    assert receipt.to_jcs_bytes() == rfc8785.dumps(receipt.to_dict())
    assert len(receipt.receipt_digest()) == 64

    # 5. Appends cleanly as a v3 JCS receipt in JCSLedger
    led = JCSLedger(tmp_path / "plan_receipts.jsonl")
    e1 = append_receipt(led, "PLAN_AUTHORIZED", auth.to_dict())
    e2 = append_receipt(led, "PLAN_DRY_RUN_COMPLETED", receipt.to_dict())
    assert e1["v"] == 3 and e2["v"] == 3
    assert led.verify() is None


def test_dry_run_plan_sentinels_and_audit_hooks_block_socket_and_subprocess() -> None:
    plan = compile_plan('lang dna 0.5; plan EscapeProbe { step s1 { action: "probe.run" } }')
    orig_socket = socket.socket

    # 1. Monkeypatch sentinel blocks standard socket.socket()
    with pytest.raises(DryRunSentinelViolation):
        dry_run_plan(
            plan,
            grants={"actions": ["probe.run"]},
            step_hook=lambda _st, _facts: socket.socket(socket.AF_INET, socket.SOCK_STREAM),
        )

    # 2. Even if code captured the C-level original `orig_socket` before monkeypatching,
    # sys.addaudithook ("socket.__new__") STILL catches and blocks it!
    with pytest.raises(DryRunSentinelViolation, match="socket"):
        dry_run_plan(
            plan,
            grants={"actions": ["probe.run"]},
            step_hook=lambda _st, _facts: orig_socket(socket.AF_INET, socket.SOCK_DGRAM),
        )

    # 3. Subprocess execution is blocked
    with pytest.raises(DryRunSentinelViolation):
        dry_run_plan(
            plan,
            grants={"actions": ["probe.run"]},
            step_hook=lambda _st, _facts: subprocess.run(["true"], check=False),
        )

    # 4. Outside dry_run_plan, socket creation works normally
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.close()
