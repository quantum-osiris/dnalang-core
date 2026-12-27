"""End-to-end verification suite for F02 (GenomeIR / NSGA-II), F03 (HardwareManifest / DD), and F05 (SemanticVerify)."""
from __future__ import annotations

import cmath
import importlib
import importlib.abc
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest
import rfc8785

from dnalang import JCS_VERSION, JCSLedger, check, lower, parse
from dnalang.evolve import (
    MUTATION_OPERATORS,
    SCHEMA as GENOME_SCHEMA,
    GateGene,
    GenomeIR,
    IdleDDGene,
    MutationContract,
    SensingProbeGene,
    SyndromeScheduleGene,
    TreeTopologyGene,
    allele_from_dict,
    crossover_genomes,
    evaluate_genome_objectives,
    evolve_pareto_population,
    inherit_verified_genome,
    mutate_genome,
    nsga2_pareto_front,
    verify_genome_semantics,
)
from dnalang.hardware_manifest import (
    SCHEMA as HW_SCHEMA,
    HardwareEnvironmentManifest,
    HardwareManifestError,
    drifted_calibration_env,
    heron_fez_env,
    heron_kingston_env,
    heron_marrakesh_hotspot_env,
    optimize_idle_windows_dd,
    select_calibrated_subgraph,
    synthesize_calibrated_spanning_tree,
)
from dnalang.qc_ir import Circuit, Op
from dnalang.semantic_verify import (
    SCHEMA as CERT_SCHEMA,
    replay_local_rewrite_certificates,
    verify_cq_instrument_equivalence,
    verify_fault_propagation,
    verify_quantum_channel_equivalence,
    verify_stabilizer_codespace,
    verify_state_preparation,
    verify_unitary_equivalence,
)


# ---------------------------------------------------------------------------
# 1. F03: HardwareEnvironmentManifest, Placement, Tree Synthesis, & Idle DD
# ---------------------------------------------------------------------------

def test_hardware_manifest_jcs_roundtrip_and_validation() -> None:
    kingston = heron_kingston_env(24)
    fez = heron_fez_env(24)
    marrakesh = heron_marrakesh_hotspot_env(24)

    for env in (kingston, fez, marrakesh):
        d = env.to_dict()
        assert d["schema"] == HW_SCHEMA
        assert d["execution_class"] == "CLASSICAL_SIMULATOR"
        assert d["hardware"] is False
        assert d["authority_granted"] is False
        assert env.jcs_bytes() == rfc8785.dumps(d)
        rebuilt = HardwareEnvironmentManifest.from_dict(d)
        assert rebuilt.sha256() == env.sha256()

    drifted_a = drifted_calibration_env(fez, seed=101, drift_scale=0.25)
    drifted_b = drifted_calibration_env(fez, seed=101, drift_scale=0.25)
    drifted_c = drifted_calibration_env(fez, seed=202, drift_scale=0.25)
    assert drifted_a.sha256() == drifted_b.sha256()
    assert drifted_a.sha256() != fez.sha256()
    assert drifted_a.sha256() != drifted_c.sha256()

    # Physical violation T2 > 2 * T1 must fail validation
    bad_dict = kingston.to_dict()
    bad_dict["t1_us"]["0"] = 50.0
    bad_dict["t2_us"]["0"] = 120.0
    with pytest.raises(HardwareManifestError):
        HardwareEnvironmentManifest.from_dict(bad_dict)


def test_calibrated_subgraph_avoids_marrakesh_hotspot_and_synthesizes_tree() -> None:
    env = heron_marrakesh_hotspot_env(24)
    chosen = select_calibrated_subgraph(env, k_qubits=4)
    assert len(chosen) == 4
    # Hotspot sits on {1, 2, 3}; calibrated subgraph selector must route around it
    assert set(chosen).isdisjoint({1, 2, 3})

    tree = synthesize_calibrated_spanning_tree(env, chosen)
    assert tree["root"] in chosen
    assert len(tree["edges"]) == 3
    assert 0.95 < tree["expected_fidelity"] <= 1.0
    assert 1 <= tree["critical_depth"] <= 3
    assert tree["scheduled_duration_ns"] > 0.0

    # Compare against spanning tree forced onto the faulted hotspot [0, 1, 2, 3]
    hotspot_tree = synthesize_calibrated_spanning_tree(env, [0, 1, 2, 3])
    assert tree["expected_fidelity"] > hotspot_tree["expected_fidelity"] + 0.15


def test_optimize_idle_windows_dd_skips_shallow_and_protects_long_windows() -> None:
    env = heron_fez_env(12)

    # Shallow 160 ns delay: 4-pulse error (~9.6e-4) > dephasing saved -> skip DD
    shallow = Circuit(
        n_qubits=2,
        n_cbits=0,
        ops=[
            Op("sx", (0,)),
            Op("delay", (0,), duration_exact_s=Fraction(160, 1_000_000_000)),
            Op("cz", (0, 1)),
        ],
        name="shallow_wait",
    )
    shallow_opt, shallow_rep = optimize_idle_windows_dd(shallow, env)
    assert shallow_rep["inserted_windows_count"] == 0
    assert shallow_rep["skipped_windows_count"] >= 1
    assert shallow_opt.count("x") == 0

    # Long 12 us memory/sensing window: T2 + ZZ dephasing savings >> 4-pulse cost -> insert native XY4
    long_mem = Circuit(
        n_qubits=2,
        n_cbits=0,
        ops=[
            Op("sx", (0,)),
            Op("delay", (0,), duration_exact_s=Fraction(12_000, 1_000_000_000)),
            Op("cz", (0, 1)),
        ],
        name="long_memory",
    )
    long_opt, long_rep = optimize_idle_windows_dd(long_mem, env)
    assert long_rep["inserted_windows_count"] == 1
    assert long_rep["native_y_synthesis"] == "rz_conjugated_x"
    assert long_rep["total_net_error_reduction"] > 0.01
    # All inserted gates belong to Heron native set ("cz", "sx", "x", "rz")
    for op in long_opt.ops:
        if op.name != "delay":
            assert op.name in set(env.native_gates)

    # Exact Fraction delays + 4*32ns pulses equal original 12000ns window and resolve cleanly onto 4ns dt
    delay_sum_s = sum((o.duration_exact_s for o in long_opt.ops if o.name == "delay"), Fraction(0, 1))
    pulse_sum_s = Fraction(4 * 32, 1_000_000_000)
    assert delay_sum_s + pulse_sum_s == Fraction(12_000, 1_000_000_000)
    timing_rep = long_opt.resolve_timing("4ns", policy="exact")
    assert timing_rep.adjusted_count == 0

    # Ideal unitary of XY4-protected circuit matches unprotected circuit up to global phase -1
    u_cert = verify_unitary_equivalence(long_mem, long_opt)
    assert u_cert.verdict == "VERIFIED"
    assert u_cert.metric_value is not None and u_cert.metric_value > 1.0 - 1e-12


def test_optimize_idle_windows_dd_detects_implicit_structural_slack() -> None:
    env = heron_fez_env(12)
    # Qubit 0 is prepared in |+>, then waits implicitly while qubits 1 & 2 undergo 8 mid-circuit/cascade ops
    # (8 * 1200ns = 9600ns structural slack on qubit 0 before barrier/CZ(0, 1))
    ops = [Op("sx", (0,)), Op("sx", (1,))]
    for _ in range(150):
        ops.append(Op("cz", (1, 2)))  # 150 * 68ns = 10,200 ns slack on qubit 0
    ops.append(Op("cz", (0, 1)))
    structural_circ = Circuit(n_qubits=3, n_cbits=0, ops=ops, name="structural_slack_test")

    opt_circ, rep = optimize_idle_windows_dd(structural_circ, env)
    slack_wins = [w for w in rep["windows"] if w["kind"] == "structural_slack" and w["qubit"] == 0]
    assert len(slack_wins) == 1
    assert slack_wins[0]["inserted_dd"] is True
    assert slack_wins[0]["duration_ns"] == pytest.approx(10200.0)
    assert verify_unitary_equivalence(structural_circ, opt_circ).verdict == "VERIFIED"


def test_verification_certificate_jcs_handles_nonfinite_and_complex_details() -> None:
    from dnalang.semantic_verify import VerificationCertificate

    cert = VerificationCertificate(
        schema=CERT_SCHEMA,
        check_kind="custom_numeric_edge",
        verdict="UNKNOWN",
        metric_name="raw_score",
        metric_value=float("nan"),
        tolerance=-0.0,
        details={"inf_val": float("inf"), "amp": 0.5 - 0.25j, "null_val": None},
    )
    d = cert.to_dict()
    assert d["metric_value"] is None
    assert d["tolerance"] == 0.0
    assert d["details"]["inf_val"] is None
    assert d["details"]["amp"] == {"re": 0.5, "im": -0.25}
    assert len(cert.sha256()) == 64


# ---------------------------------------------------------------------------
# 2. F05: All 7 Semantic Verification Modes (VERIFIED / REJECTED / UNKNOWN)
# ---------------------------------------------------------------------------

def test_mode_a_and_b_unitary_and_state_prep_equivalence() -> None:
    # Tree A: chain 0->1->2->3
    tree_a = Circuit(
        n_qubits=4,
        n_cbits=0,
        ops=[Op("h", (0,)), Op("cx", (0, 1)), Op("cx", (1, 2)), Op("cx", (2, 3))],
    )
    # Tree B: star/rerooted from qubit 2 in Heron native gates ("cz", "sx", "rz")
    half_pi = math.pi / 2.0

    def heron_h(q: int) -> list[Op]:
        return [Op("rz", (q,), (half_pi,)), Op("sx", (q,)), Op("rz", (q,), (half_pi,))]

    def heron_cx(c: int, t: int) -> list[Op]:
        return [*heron_h(t), Op("cz", (c, t)), *heron_h(t)]

    tree_b_heron_same_unitary = Circuit(
        n_qubits=4,
        n_cbits=0,
        ops=[*heron_h(0), *heron_cx(0, 1), *heron_cx(1, 2), *heron_cx(2, 3)],
    )
    cert_u_ok = verify_unitary_equivalence(tree_a, tree_b_heron_same_unitary)
    assert cert_u_ok.schema == CERT_SCHEMA
    assert cert_u_ok.verdict == "VERIFIED"
    assert len(cert_u_ok.sha256()) == 64

    # Rerooted tree from qubit 2: prepares identical 4Q GHZ state from |0000>, but different full unitary
    tree_rerooted = Circuit(
        n_qubits=4,
        n_cbits=0,
        ops=[Op("h", (2,)), Op("cx", (2, 1)), Op("cx", (2, 3)), Op("cx", (1, 0))],
    )
    assert verify_state_preparation(tree_a, tree_rerooted).verdict == "VERIFIED"
    assert verify_unitary_equivalence(tree_a, tree_rerooted).verdict == "REJECTED"

    # Broken disconnected state prep -> REJECTED
    broken_prep = Circuit(n_qubits=4, n_cbits=0, ops=[Op("h", (0,)), Op("cx", (0, 1)), Op("cx", (1, 2))])
    assert verify_state_preparation(tree_a, broken_prep).verdict == "REJECTED"

    # > max_qubits and non-unitary measure -> UNKNOWN
    too_wide = Circuit(n_qubits=9, n_cbits=0, ops=[Op("h", (0,))])
    assert verify_unitary_equivalence(too_wide, too_wide, max_qubits=6).verdict == "UNKNOWN"
    assert verify_state_preparation(too_wide, too_wide, max_qubits=8).verdict == "UNKNOWN"

    with_meas = Circuit(n_qubits=2, n_cbits=1, ops=[Op("h", (0,)), Op("measure", (0,), cbit=0)])
    assert verify_unitary_equivalence(with_meas, with_meas).verdict == "UNKNOWN"


def test_mode_c_and_d_quantum_channel_and_cq_instrument() -> None:
    # Amplitude damping channel (gamma = 0.2) in two unitarily related Kraus bases
    gamma = 0.2
    k0 = [[1.0 + 0j, 0j], [0j, math.sqrt(1.0 - gamma) + 0j]]
    k1 = [[0j, math.sqrt(gamma) + 0j], [0j, 0j]]

    # Unitary mixing F_0 = (K_0 + i K_1)/sqrt(2), F_1 = (K_0 - i K_1)/sqrt(2)
    s = 1.0 / math.sqrt(2.0)
    f0 = [[s * (k0[r][c] + 1j * k1[r][c]) for c in range(2)] for r in range(2)]
    f1 = [[s * (k0[r][c] - 1j * k1[r][c]) for c in range(2)] for r in range(2)]

    c_ok = verify_quantum_channel_equivalence([k0, k1], [f0, f1], n_qubits=1)
    assert c_ok.verdict == "VERIFIED"
    assert c_ok.metric_value is not None and c_ok.metric_value < 1e-12

    # Different damping rate -> REJECTED; non-CPTP -> REJECTED; n_qubits > max_qubits -> UNKNOWN
    k0_other = [[1.0 + 0j, 0j], [0j, math.sqrt(0.6) + 0j]]
    k1_other = [[0j, math.sqrt(0.4) + 0j], [0j, 0j]]
    assert verify_quantum_channel_equivalence([k0, k1], [k0_other, k1_other], n_qubits=1).verdict == "REJECTED"
    assert verify_quantum_channel_equivalence([k0], [k0], n_qubits=1).verdict == "REJECTED"
    assert verify_quantum_channel_equivalence([k0, k1], [f0, f1], n_qubits=4, max_qubits=3).verdict == "UNKNOWN"

    # Classical-quantum Z-measurement instrument with global phase / split Kraus operators
    p0 = [[1.0 + 0j, 0j], [0j, 0j]]
    p1 = [[0j, 0j], [0j, 1.0 + 0j]]
    p0_a = [[cmath.exp(0.4j) * math.sqrt(0.3), 0j], [0j, 0j]]
    p0_b = [[cmath.exp(-0.7j) * math.sqrt(0.7), 0j], [0j, 0j]]

    inst_a = {"0": [p0], "1": [p1]}
    inst_b = {"0": [p0_a, p0_b], "1": [p1]}
    inst_x = {
        "0": [[[0.5, 0.5], [0.5, 0.5]]],
        "1": [[[0.5, -0.5], [-0.5, 0.5]]],
    }
    assert verify_cq_instrument_equivalence(inst_a, inst_b, n_qubits=1).verdict == "VERIFIED"
    assert verify_cq_instrument_equivalence(inst_a, inst_x, n_qubits=1).verdict == "REJECTED"
    assert verify_cq_instrument_equivalence({"0": [p0]}, {"0": [p0]}, n_qubits=1).verdict == "REJECTED"
    assert verify_cq_instrument_equivalence(inst_a, inst_b, n_qubits=4, max_qubits=3).verdict == "UNKNOWN"


def test_mode_e_and_f_stabilizer_codespace_and_hook_fault_propagation() -> None:
    # [[5, 1, 3]] perfect code algebraic verification
    stabs_5 = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    cert_5 = verify_stabilizer_codespace(stabs_5, logical_x=["XXXXX"], logical_z=["ZZZZZ"])
    assert cert_5.verdict == "VERIFIED"
    assert cert_5.details["code_distance"] == 3
    assert cert_5.details["corrects_single_pauli"] is True

    # 3-qubit repetition code + explicit encoder circuit projector check <psi_0|P_C|psi_0> == 1
    enc_3 = Circuit(n_qubits=3, n_cbits=0, ops=[Op("h", (0,)), Op("cx", (0, 1)), Op("cx", (0, 2))])
    cert_enc = verify_stabilizer_codespace(["ZZI", "IZZ"], logical_x=["XXX"], logical_z=["ZII"], encoder=enc_3)
    assert cert_enc.verdict == "VERIFIED"
    assert cert_enc.metric_value is not None and abs(cert_enc.metric_value - 1.0) < 1e-9

    # Faulty encoder flipping bit 2 outside +1 stabilizer subspace -> REJECTED
    bad_enc_3 = Circuit(n_qubits=3, n_cbits=0, ops=[Op("x", (2,))])
    assert verify_stabilizer_codespace(["ZZI", "IZZ"], ["XXX"], ["ZII"], encoder=bad_enc_3).verdict == "REJECTED"
    # -I in stabilizer group -> REJECTED
    assert verify_stabilizer_codespace(["ZZ", "-ZZ"], [], []).verdict == "REJECTED"
    # Encoder exceeding max_encoder_qubits on valid 8-qubit repetition code -> UNKNOWN
    rep8_stabs = [f"{'I' * i}ZZ{'I' * (6 - i)}" for i in range(7)]
    wide_enc = Circuit(n_qubits=8, n_cbits=0, ops=[Op("h", (0,))])
    assert (
        verify_stabilizer_codespace(
            rep8_stabs,
            ["X" * 8],
            ["Z" + "I" * 7],
            encoder=wide_enc,
            max_encoder_qubits=7,
        ).verdict
        == "UNKNOWN"
    )

    # Steane [[7, 1, 3]] code fault-propagation check
    steane_stabs = [
        "XXXXIII",
        "XXIIXXI",
        "XIXIXIX",
        "ZZZZIII",
        "ZZIIZZI",
        "ZIZIZIZ",
    ]
    # Transversal single-qubit Clifford layer on data qubits 0..6 -> fault-tolerant (VERIFIED, max weight 1)
    transversal_h = Circuit(n_qubits=7, n_cbits=0, ops=[Op("h", (q,)) for q in range(7)])
    ft_ok = verify_fault_propagation(transversal_h, steane_stabs, max_weight_in=1)
    assert ft_ok.verdict == "VERIFIED"
    assert ft_ok.metric_value == 1.0

    # Unflagged single-ancilla extraction of weight-4 stabilizer XXXXIII on ancilla qubit 7:
    # A single X fault on qubit 7 after CX(7, 1) propagates to X_2 X_3 (reduced weight 2 > 1 -> HOOK ERROR!)
    bare_syndrome = Circuit(
        n_qubits=8,
        n_cbits=1,
        ops=[
            Op("h", (7,)),
            Op("cx", (7, 0)),
            Op("cx", (7, 1)),
            Op("cx", (7, 2)),
            Op("cx", (7, 3)),
            Op("h", (7,)),
            Op("measure", (7,), cbit=0),
        ],
    )
    hook_cert = verify_fault_propagation(bare_syndrome, steane_stabs, max_weight_in=1)
    assert hook_cert.verdict == "REJECTED"
    assert hook_cert.metric_value is not None and hook_cert.metric_value >= 2.0
    assert hook_cert.details["hook_error_witness"] is not None

    # Non-Clifford gate in fault propagation -> UNKNOWN
    non_cliff = Circuit(n_qubits=7, n_cbits=0, ops=[Op("t", (0,))])
    assert verify_fault_propagation(non_cliff, steane_stabs).verdict == "UNKNOWN"


def test_mode_g_local_rewrite_certificate_replay_at_20_qubits() -> None:
    # 20-qubit circuit (far larger than full unitary simulation) verified via bounded <=5Q local rewrites
    init_ops = [
        Op("h", (0,)),
        Op("x", (5,)),
        Op("x", (5,)),          # slice [1:3] cancels to []
        Op("cx", (10, 11)),
        Op("h", (18,)),
    ]
    initial = Circuit(n_qubits=20, n_cbits=0, ops=init_ops, name="wide20_init")

    half_pi = math.pi / 2.0
    heron_h18 = [Op("rz", (18,), (half_pi,)), Op("sx", (18,)), Op("rz", (18,), (half_pi,))]
    final = Circuit(
        n_qubits=20,
        n_cbits=0,
        ops=[Op("h", (0,)), Op("cx", (10, 11)), *heron_h18],
        name="wide20_final",
    )

    rewrites = [
        {"start_idx": 1, "end_idx": 3, "replacement_ops": []},
        {"start_idx": 2, "end_idx": 3, "replacement_ops": heron_h18},
    ]
    cert = replay_local_rewrite_certificates(initial, rewrites, final, max_window_qubits=5)
    assert cert.verdict == "VERIFIED"
    assert cert.details["steps_verified"] == 2
    assert len(cert.details["merkle_root"]) == 64

    # Bad replacement op -> REJECTED
    bad_rewrites = [{"start_idx": 1, "end_idx": 3, "replacement_ops": [Op("z", (5,))]}]
    assert replay_local_rewrite_certificates(initial, bad_rewrites, final).verdict == "REJECTED"

    # Window exceeding max_window_qubits -> UNKNOWN
    six_q_slice = [Op("x", (q,)) for q in range(6)]
    c6 = Circuit(n_qubits=10, n_cbits=0, ops=six_q_slice)
    over_win = [{"start_idx": 0, "end_idx": 6, "replacement_ops": six_q_slice}]
    assert replay_local_rewrite_certificates(c6, over_win, c6, max_window_qubits=5).verdict == "UNKNOWN"


# ---------------------------------------------------------------------------
# 3. F02: GenomeIR, All 7 Mutation Operators, NSGA-II vs Random, & Inheritance
# ---------------------------------------------------------------------------

def test_genome_ir_alleles_dna_lowering_and_all_7_operators() -> None:
    env = heron_fez_env(12)
    contract = MutationContract(
        contract_id="all-ops-contract",
        max_qubits=6,
        allowed_gates=("cz", "cx", "sx", "x", "y", "h", "rz", "ry"),
        coupling_edges=env.coupling_edges,
        preserve_semantics="state_prep",
        max_2q_gates=16,
    )

    # Physical qubit 3 on 12Q heavy-hex is a degree-3 junction coupled to {2, 4, 9}, and 1-2 is coupled.
    # Layout maps logical (0, 1, 2, 3, 4) -> physical (1, 2, 4, 9, 3) so ancilla=4 couples to (1, 2, 3).
    rich_genome = GenomeIR(
        genome_id="rich_org",
        n_qubits=5,
        genes=(
            TreeTopologyGene(root=4, edges=((4, 1), (1, 0), (4, 2), (4, 3)), entangler="cx", prepare_plus=True),
            GateGene("h", (0,)),
            GateGene("h", (0,)),               # inverse pair + 1Q Euler run
            GateGene("rz", (1,), (0.25,)),
            GateGene("rz", (2,), (0.50,)),     # disjoint commuting gates
            IdleDDGene(qubit=0, duration_ns=8000.0, enable_xy4=False),
            SyndromeScheduleGene(ancilla=4, data_qubits=(1, 2, 3), pauli_basis=("Z", "Z", "Z")),
            SensingProbeGene(qubits=(0,), interrogation_ns=4000.0, phase_rad=0.0, dd_pulses=0),
        ),
        layout=(1, 2, 4, 9, 3),
    )

    assert rich_genome.to_dict()["schema"] == GENOME_SCHEMA
    for g in rich_genome.genes:
        assert allele_from_dict(g.to_dict()) == g

    dna_src = rich_genome.to_dna("FrontierTestOrg")
    parsed_org = parse(dna_src)
    diag = check(parsed_org)
    assert diag.ok(), diag.errors
    lowered_circ = lower(parsed_org, gene_barriers=False)
    assert lowered_circ.n_qubits == rich_genome.n_qubits

    # Exercise all 7 deterministic mutation operators + crossover
    assert len(MUTATION_OPERATORS) == 7
    for idx, op_name in enumerate(MUTATION_OPERATORS):
        m1, err1 = mutate_genome(rich_genome, contract, env, seed=500 + idx, operator=op_name)
        m2, err2 = mutate_genome(rich_genome, contract, env, seed=500 + idx, operator=op_name)
        assert err1 is None and err2 is None
        assert m1.sha256() == m2.sha256()
        assert m1.mutation_history[-1].operator == op_name
        assert m1.mutation_history[-1].parent_sha256 == rich_genome.sha256()
        assert m1.mutation_history[-1].child_sha256 == m1.sha256()

    child_a, _ = mutate_genome(rich_genome, contract, env, seed=701, operator="idle_dd_toggle")
    child_b, _ = mutate_genome(rich_genome, contract, env, seed=702, operator="inverse_pair_rewrite")
    crossed, cross_err = crossover_genomes(child_a, child_b, contract, seed=909)
    assert cross_err is None
    assert set(crossed.parent_hashes) == {child_a.sha256(), child_b.sha256()}


def test_individual_operator_unitary_preservation_and_contract_violations() -> None:
    from dnalang.evolve import validate_genome_contract

    env = heron_fez_env(12)
    u_contract = MutationContract(
        contract_id="unitary-strict",
        max_qubits=5,
        allowed_gates=("cz", "cx", "sx", "x", "h", "rz"),
        coupling_edges=env.coupling_edges,
        preserve_semantics="unitary",
        max_2q_gates=12,
    )
    g_u = GenomeIR(
        genome_id="unitary_test_org",
        n_qubits=5,
        genes=(
            GateGene("h", (0,)),
            GateGene("s", (0,)) if False else GateGene("rz", (0,), (0.7,)),
            GateGene("sx", (0,)),
            GateGene("rz", (0,), (0.3,)),
            GateGene("x", (1,)),
            GateGene("x", (1,)),
            GateGene("rz", (1,), (0.2,)),
            GateGene("rz", (2,), (0.4,)),
            IdleDDGene(qubit=0, duration_ns=6000.0, enable_xy4=False, use_rz_x=True),
            SyndromeScheduleGene(ancilla=4, data_qubits=(1, 2, 3), pauli_basis=("X", "Z", "X")),
        ),
        layout=(1, 2, 4, 9, 3),
    )
    base_circ = g_u.to_circuit()
    for op_name in (
        "commuting_gate_swap",
        "inverse_pair_rewrite",
        "euler_1q_rewrite",
        "idle_dd_toggle",
        "syndrome_cnot_permutation",
    ):
        mut, err = mutate_genome(g_u, u_contract, env, seed=333, operator=op_name)
        assert err is None, (op_name, err)
        cert = verify_unitary_equivalence(base_circ, mut.to_circuit())
        assert cert.verdict == "VERIFIED", (op_name, cert)

    # Contract violation checks: disallowed gate, uncoupled edge, max 2Q budget
    tight_2q = MutationContract("c_2q", 5, ("cx", "cz", "h", "x", "sx", "rz"), env.coupling_edges, "unitary", max_2q_gates=1)
    assert "EXCEEDS_MAX_2Q_GATES" in (validate_genome_contract(g_u, tight_2q) or "")
    bad_layout_g = GenomeIR("bad_lay", 2, (GateGene("cx", (0, 1)),), layout=(0, 5))
    assert "UNCOUPLED_PHYSICAL_EDGE" in (validate_genome_contract(bad_layout_g, u_contract) or "")
    bad_gate_g = GenomeIR("bad_gate", 2, (GateGene("swap", (0, 1)),), layout=(0, 1))
    assert "DISALLOWED_GATE" in (validate_genome_contract(bad_gate_g, u_contract) or "")


def test_nsga2_pareto_evolution_beats_seed_and_random_and_logs_jcs_v3(tmp_path: Path) -> None:
    env = heron_marrakesh_hotspot_env(24)
    contract = MutationContract(
        contract_id="heron-ghz-memory-v1",
        max_qubits=4,
        allowed_gates=("cz", "cx", "sx", "x", "h", "rz"),
        coupling_edges=env.coupling_edges,
        preserve_semantics="state_prep",
        max_2q_gates=10,
    )

    # Initial seed placed directly on the faulted hotspot [0, 1, 2, 3], with redundant inverse pairs
    # and an unprotected 12 us memory window
    seed_genome = GenomeIR(
        genome_id="hotspot_seed",
        n_qubits=4,
        genes=(
            TreeTopologyGene(root=0, edges=((0, 1), (1, 2), (2, 3)), entangler="cx", prepare_plus=True),
            GateGene("x", (0,)),
            GateGene("x", (0,)),
            GateGene("h", (1,)),
            GateGene("h", (1,)),
            IdleDDGene(qubit=0, duration_ns=12000.0, enable_xy4=False, use_rz_x=True),
        ),
        layout=(0, 1, 2, 3),
    )
    ref_circ = Circuit(
        n_qubits=4,
        n_cbits=0,
        ops=[Op("h", (0,)), Op("cx", (0, 1)), Op("cx", (1, 2)), Op("cx", (2, 3))],
    )

    ledger_path = tmp_path / "frontier_lineage_v3.jsonl"
    jcs_ledger = JCSLedger(ledger_path)

    evo = evolve_pareto_population(
        seed_genomes=[seed_genome],
        contract=contract,
        env=env,
        reference_circuit=ref_circ,
        pop_size=10,
        generations=6,
        seed=2026,
        exploratory_rate=0.30,
        ledger=jcs_ledger,
    )

    # 1. Ledger v3 RFC 8785 verification
    assert jcs_ledger.verify() is None
    records = list(jcs_ledger)
    assert len(records) == 7  # gen 0 + 6 evolved generations
    assert all(r["v"] == JCS_VERSION and r["authority_granted"] is False and r["hardware"] is False for r in records)

    # 2. Semantic verification invariant: every Pareto winner is VERIFIED; invalid ones sit in negative_results
    assert len(evo.pareto_front) >= 1
    assert len(evo.negative_results) >= 1
    for winner in evo.pareto_front:
        cert = verify_genome_semantics(winner, ref_circ, contract)
        assert cert.verdict == "VERIFIED"
        assert winner.verification_cert_sha256 == cert.sha256()

    # 3. Objective improvement over initial seed AND budget-matched unguided random search baseline
    seed_infidelity = evaluate_genome_objectives(seed_genome, env)["expected_infidelity"]
    best_evolved_infidelity = min(o[0] for o in evo.pareto_objectives)
    assert best_evolved_infidelity < seed_infidelity * 0.45

    # Unguided random circuit search with equal evaluation budget (60 random 4Q circuits on [0,1,2,3])
    rng = random.Random(2026)
    random_verified_best = 1.0
    for r_i in range(60):
        r_genes = [
            GateGene(rng.choice(("h", "x", "sx")), (rng.randrange(4),))
            for _ in range(4)
        ] + [
            GateGene("cx", edge) for edge in ((0, 1), (1, 2), (2, 3))
        ]
        rg = GenomeIR(f"rand_{r_i}", 4, tuple(r_genes), (0, 1, 2, 3))
        if verify_genome_semantics(rg, ref_circ, contract).verdict == "VERIFIED":
            random_verified_best = min(
                random_verified_best,
                evaluate_genome_objectives(rg, env)["expected_infidelity"],
            )
    assert best_evolved_infidelity < random_verified_best

    # Verify standalone nsga2_pareto_front helper
    toy_cands = ["a", "b", "c"]
    toy_objs = [(0.10, 200.0), (0.20, 100.0), (0.25, 250.0)]
    assert set(nsga2_pareto_front(toy_cands, toy_objs)) == {"a", "b"}


def test_inherit_verified_genome_across_hotspot_and_drifted_environments() -> None:
    src_env = heron_kingston_env(24)
    hotspot_env = heron_marrakesh_hotspot_env(24)
    drifted_env = drifted_calibration_env(heron_fez_env(24), seed=77, drift_scale=0.30)

    ref_circ = Circuit(
        n_qubits=4,
        n_cbits=0,
        ops=[Op("h", (0,)), Op("cx", (0, 1)), Op("cx", (1, 2)), Op("cx", (2, 3))],
    )
    contract = MutationContract(
        contract_id="inherit-ghz-4q",
        max_qubits=4,
        allowed_gates=("cz", "sx", "x", "rz"),
        coupling_edges=src_env.coupling_edges,
        preserve_semantics="state_prep",
        max_2q_gates=8,
    )
    source_genome = GenomeIR(
        genome_id="kingston_verified_4q",
        n_qubits=4,
        genes=(
            TreeTopologyGene(
                root=0,
                edges=((0, 1), (1, 2), (2, 3)),
                entangler="cz",
                prepare_plus=True,
                heron_native_1q=True,
            ),
            IdleDDGene(qubit=0, duration_ns=10000.0, enable_xy4=False, use_rz_x=True),
        ),
        layout=(0, 1, 2, 3),
    )
    assert verify_genome_semantics(source_genome, ref_circ, contract).verdict == "VERIFIED"

    # 1. Inherit onto hotspot device: must relocate off {1, 2, 3}, enable XY4 DD, and re-verify
    inh_hot, cert_hot = inherit_verified_genome(source_genome, src_env, hotspot_env, contract, ref_circ)
    assert cert_hot.verdict == "VERIFIED"
    assert inh_hot.verification_cert_sha256 == cert_hot.sha256()
    assert set(inh_hot.layout).isdisjoint({1, 2, 3})

    stale_on_hotspot = evaluate_genome_objectives(source_genome, hotspot_env)["expected_infidelity"]
    adapted_on_hotspot = evaluate_genome_objectives(inh_hot, hotspot_env)["expected_infidelity"]
    assert adapted_on_hotspot < stale_on_hotspot * 0.35

    # 2. Inherit onto held-out drifted calibration snapshot
    inh_drift, cert_drift = inherit_verified_genome(source_genome, src_env, drifted_env, contract, ref_circ)
    assert cert_drift.verdict == "VERIFIED"
    assert inh_drift.parent_hashes == (source_genome.sha256(),)


def test_frontier_modules_operate_under_lightweight_core_blocker() -> None:
    """Prove hardware_manifest, semantic_verify, and genome_ir work with numpy/scipy/qiskit blocked."""
    blocked_roots = ("numpy", "scipy", "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "sympy", "networkx")

    class _BlockHeavyFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path=None, target=None):
            if fullname.split(".")[0] in blocked_roots:
                raise ModuleNotFoundError(f"Blocked heavy dependency {fullname!r}", name=fullname)
            no_spec = None
            return no_spec

    saved_modules = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k.split(".")[0] in blocked_roots
    }
    finder = _BlockHeavyFinder()
    sys.meta_path.insert(0, finder)
    try:
        import dnalang.evolve as ev_pkg
        import dnalang.evolve.genome_ir as gir_mod
        import dnalang.hardware_manifest as hm_mod
        import dnalang.semantic_verify as sv_mod

        importlib.reload(hm_mod)
        importlib.reload(sv_mod)
        importlib.reload(gir_mod)
        importlib.reload(ev_pkg)

        env = hm_mod.heron_kingston_env(10)
        c1 = Circuit(n_qubits=2, n_cbits=0, ops=[Op("h", (0,)), Op("cx", (0, 1))])
        c2 = Circuit(n_qubits=2, n_cbits=0, ops=[Op("h", (1,)), Op("cx", (1, 0))])
        cert = sv_mod.verify_state_preparation(c1, c2)
        assert cert.verdict == "VERIFIED"
        sub = hm_mod.select_calibrated_subgraph(env, 2)
        assert len(sub) == 2
        leaked = [m for m in sys.modules if m.split(".")[0] in blocked_roots]
        assert leaked == []
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(saved_modules)


def test_ads05_canonical_plan_ir_compiler_and_jcs_ledger_integration(tmp_path: Path) -> None:
    from dnalang import compile_plan, evaluate_plan_dry_run

    plan = compile_plan(
        """
        lang dna 0.5;
        organism FrontierPlanOrg {
            plan HeronCalibrationSweep {
                step verify_pcid {
                    action: "pcid.verify_manifest",
                    effects: ["compiler.verify", "ledger.append"],
                    requires: ["pcid_emitted"],
                    ensures: ["pcid_verified"],
                    depends_on: ["lower_circuit"],
                }
                step probe_backend {
                    action: "heron.fetch_calibration",
                    effects: ["qpu.describe"],
                    requires: ["heron_reachable"],
                    ensures: ["calibration_ready"],
                }
                step lower_circuit {
                    action: "dnalang.lower_calibrated",
                    effects: ["compiler.emit_pcid"],
                    requires: ["calibration_ready"],
                    ensures: ["pcid_emitted"],
                    depends_on: ["probe_backend"],
                }
            }
        }
        """
    )
    assert plan.topological_order == ("probe_backend", "lower_circuit", "verify_pcid")
    report = evaluate_plan_dry_run(plan, initial_facts=["heron_reachable"])
    assert report.ok and report.dry_run_only
    assert "pcid_verified" in report.final_facts

    ledger = JCSLedger(tmp_path / "ads05_plan.jsonl")
    ledger.append("ads05_plan_dry_run", {"plan_digest": plan.plan_digest(), "trace_digest": report.trace_digest()})
    assert ledger.verify() is None
