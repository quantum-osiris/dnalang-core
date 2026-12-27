"""Analytical DD filter-function identities, 1/f + static-ZZ suppression, and SciPy-free
Álvarez-Suter TLS Lorentzian peak recovery tests for ``dnalang.dd``.

Verifies Guardrail 5 requirements:
  (a) Analytical Hahn-echo F(omega * tau) = 8 * sin^4(omega * tau / 4) and even-N CPMG / XY4
      filter-function identities across both pure-Python and optional-NumPy paths, bound to
      canonical ``dnalang.qc_ir.Circuit`` lowered schedules.
  (b) Monotonic suppression of low-frequency 1/f dephasing (FreeIdle > Hahn > CPMG-2 > XY4 > XY8)
      and staggered-XY4 cancellation of static-ZZ crosstalk (OSIRIS v5.3.0 E4 / examples/dd_staggered_xy4.dna).
  (c) SciPy-free synthetic Lorentzian TLS peak recovery via ``AlvarezSuterCombInverter`` +
      damped Levenberg-Marquardt fitting and passband-detuned ``per_qubit_psd`` DD ranking.
"""
from __future__ import annotations

import ast as py_ast
import math
from pathlib import Path
from typing import List

import pytest

from dnalang import lower, parse
from dnalang.dd import (
    AlvarezSuterCombInverter,
    AnalyticalFilterScorer,
    ConditionalZZRamseyTrace,
    CouplingTopology,
    CpmgCombPoint,
    CpmgCombTrace,
    DephasingPSDModel,
    PsdSpectroscopyCalibrator,
    SpectralGridConfig,
    SpectroscopyTrace,
    TlsLorentzianPeak,
    ZZCrosstalkModel,
    build_cpmg_comb_circuits,
    build_cpmg_switching_profile,
    build_spectroscopy_circuits,
    evaluate_filter_function,
    extract_dd_windows,
)

REPO = Path(__file__).resolve().parents[1]


def test_dd_subpackage_is_100_percent_scipy_free() -> None:
    dd_dir = REPO / "dnalang" / "dd"
    for py_file in sorted(dd_dir.glob("*.py")):
        tree = py_ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in py_ast.walk(tree):
            if isinstance(node, py_ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("scipy"), f"scipy imported in {py_file}"
            elif isinstance(node, py_ast.ImportFrom) and node.module:
                assert not node.module.startswith("scipy"), f"scipy imported in {py_file}"


@pytest.mark.parametrize("pure_python", [False, True], ids=["auto_numpy", "pure_python"])
def test_hahn_echo_and_cpmg_xy4_analytical_filter_identities(pure_python: bool) -> None:
    tau = 16.0e-6  # 16 us window
    dt_s = 0.25e-9
    cfg = SpectralGridConfig.for_substrate(dt_seconds=dt_s)
    omegas = [2.0 * math.pi * (10.0 ** (2.0 + 5.0 * k / 199.0)) for k in range(200)]

    # 1. Hahn echo lowered from canonical dna::}{::lang circuit (with barriers around pi-pulse)
    hahn_circ = build_spectroscopy_circuits(0, [int(round(tau / dt_s))], mode="hahn_echo", dt_seconds=dt_s)[0]
    wins = extract_dd_windows(hahn_circ, grid_cfg=cfg)
    assert len(wins) == 1 and math.isclose(wins[0].duration_s, tau, rel_tol=1e-12)

    f_hahn = evaluate_filter_function(wins[0].qubit_profiles[0], omegas, force_pure_python=pure_python)
    for w, got in zip(omegas, f_hahn):
        want = 8.0 * (math.sin(0.25 * w * tau) ** 4)
        assert math.isclose(got, want, rel_tol=1e-11, abs_tol=1e-13), f"Hahn mismatch at w={w}: {got} vs {want}"

    # 2. Even-N CPMG / XY4 filter identity: F_N(w*tau) = 8 * sin^4(w*tau/(4N)) * sin^2(w*tau/2) / cos^2(w*tau/(2N))
    for n_pulses in (2, 4, 8):
        prof = build_cpmg_switching_profile(n_pulses, tau)
        f_vals = evaluate_filter_function(prof, omegas, force_pure_python=pure_python)
        for w, got in zip(omegas, f_vals):
            x = w * tau / (2.0 * n_pulses)
            cos_x = math.cos(x)
            if abs(cos_x) < 1e-7:
                want = 2.0 * (n_pulses ** 2)
            else:
                want = 8.0 * (math.sin(0.5 * x) ** 4) * ((math.sin(0.5 * w * tau) ** 2) / (cos_x ** 2))
            assert math.isclose(got, want, rel_tol=1e-10, abs_tol=1e-12)

        # Fundamental passband peak at omega_0 = pi * N / tau equals 2 * N^2
        w_pass = math.pi * n_pulses / tau
        (f_peak,) = evaluate_filter_function(prof, [w_pass], force_pure_python=pure_python)
        assert math.isclose(f_peak, 2.0 * (n_pulses ** 2), rel_tol=1e-11)

    # 3. Lowered XY4 circuit (echo(X), echo(Y), echo(X), echo(Y)) matches analytical N=4 CPMG toggling profile
    xy4_org = parse(
        """
        lang dna 0.5;
        organism XY4Single {
            gene xy4(T: duration) on q {
                helix q;
                wait(T/8) q; echo(X) q;
                wait(T/4) q; echo(Y) q;
                wait(T/4) q; echo(X) q;
                wait(T/4) q; echo(Y) q;
                wait(T/8) q;
                helix q;
                cleave q -> c;
            }
            genome { xy4(16us) @ [0]; }
        }
        """
    )
    xy4_wins = extract_dd_windows(lower(xy4_org), grid_cfg=cfg)
    assert len(xy4_wins) == 1
    f_xy4_circ = evaluate_filter_function(xy4_wins[0].qubit_profiles[0], omegas, force_pure_python=pure_python)
    f_cpmg4 = evaluate_filter_function(build_cpmg_switching_profile(4, tau), omegas, force_pure_python=pure_python)
    assert f_xy4_circ == pytest.approx(f_cpmg4, rel=1e-11, abs=1e-13)


def test_monotonic_1f_suppression_and_staggered_zz_crosstalk_cancellation() -> None:
    dt_s = 0.25e-9
    tau_ticks = int(round(16.0e-6 / dt_s))  # 64000 dt = 16 us (divisible by 16dt)
    cfg = SpectralGridConfig.for_substrate(dt_seconds=dt_s)

    pure_1f_psd = DephasingPSDModel(
        amplitude_1f=(2.0 * math.pi * 20.0e3) ** 2,
        alpha=1.0,
        omega_ir_rad_s=2.0 * math.pi * 1.0,
        sigma_ou_rad_s=0.0,
        tau_c_s=50.0e-6,
        white_floor_rad2_s=0.0,
    )
    scorer_1q = AnalyticalFilterScorer(
        dephasing_psd=pure_1f_psd,
        zz_model=ZZCrosstalkModel(default_j_static_rad_s=0.0, amplitude_zz_1f=0.0),
        grid_cfg=cfg,
        default_echo_error=0.0,
    )

    free_circ = build_spectroscopy_circuits(0, [tau_ticks], mode="ramsey", dt_seconds=dt_s)[0]
    hahn_circ = build_spectroscopy_circuits(0, [tau_ticks], mode="hahn_echo", dt_seconds=dt_s)[0]
    cpmg2_circ = build_cpmg_comb_circuits(0, [(2, tau_ticks // 4)], dt_seconds=dt_s)[0]
    cpmg4_circ = build_cpmg_comb_circuits(0, [(4, tau_ticks // 8)], dt_seconds=dt_s)[0]
    cpmg8_circ = build_cpmg_comb_circuits(0, [(8, tau_ticks // 16)], dt_seconds=dt_s)[0]

    chi_free = scorer_1q.score_circuit(free_circ).chi_1f_total
    chi_hahn = scorer_1q.score_circuit(hahn_circ).chi_1f_total
    chi_c2 = scorer_1q.score_circuit(cpmg2_circ).chi_1f_total
    chi_c4 = scorer_1q.score_circuit(cpmg4_circ).chi_1f_total
    chi_c8 = scorer_1q.score_circuit(cpmg8_circ).chi_1f_total

    # Monotonic suppression of low-frequency 1/f dephasing with increasing pulse density
    assert chi_free > chi_hahn > chi_c2 > chi_c4 > chi_c8 > 0.0

    # OSIRIS v5.3.0 E4: Staggered XY4 vs Synchronous XY4 on a 4-qubit linear chain with 35 kHz static ZZ
    stag_src = (REPO / "examples" / "dd_staggered_xy4.dna").read_text(encoding="utf-8")
    sync_src = stag_src.replace("xy4x2_stag(16us)", "xy4x2(16us)")
    stag_circ = lower(parse(stag_src))
    sync_circ = lower(parse(sync_src))

    scorer_4q = AnalyticalFilterScorer(
        dephasing_psd=pure_1f_psd,
        zz_model=ZZCrosstalkModel(
            default_j_static_rad_s=2.0 * math.pi * 35.0e3,
            amplitude_zz_1f=(2.0 * math.pi * 3.5e3) ** 2,
        ),
        grid_cfg=cfg,
        coupling=CouplingTopology.linear_chain(4),
    )

    rep_stag = scorer_4q.score_circuit(stag_circ)
    rep_sync = scorer_4q.score_circuit(sync_circ)

    # Synchronous XY4 flips adjacent qubits simultaneously -> s_i(t)*s_j(t) == +1 -> full DC ZZ leakage (1.0)
    assert all(math.isclose(v, 1.0, abs_tol=1e-9) for v in rep_sync.dc_zz_leakage_per_edge.values())
    # Staggered XY4 shifts odd sites by half a slot -> s_i(t)*s_j(t) averages to 0 -> zero DC static-ZZ leakage
    assert all(math.isclose(v, 0.0, abs_tol=1e-9) for v in rep_stag.dc_zz_leakage_per_edge.values())
    assert rep_stag.chi_zz_total < 0.02 * rep_sync.chi_zz_total
    assert rep_stag.coherence_retention > rep_sync.coherence_retention
    assert rep_stag.composite_pre_score > rep_sync.composite_pre_score


@pytest.mark.parametrize("pure_python", [False, True], ids=["auto_numpy", "pure_python"])
def test_synthetic_lorentzian_tls_peak_recovery_and_collision_avoidance(pure_python: bool) -> None:
    # True underlying environment on q[0]: smooth 1/f + OU floor + discrete TLS defect at 420 kHz
    f_tls_true_hz = 420.0e3
    true_tls = TlsLorentzianPeak(
        omega_0_rad_s=2.0 * math.pi * f_tls_true_hz,
        coupling_g_rad_s=2.0 * math.pi * 22.0e3,
        linewidth_gamma_rad_s=2.0 * math.pi * 28.0e3,
    )
    true_psd = DephasingPSDModel(
        amplitude_1f=(2.0 * math.pi * 10.0e3) ** 2,
        alpha=1.0,
        omega_ir_rad_s=2.0 * math.pi * 1.0,
        sigma_ou_rad_s=2.0 * math.pi * 3.5e3,
        tau_c_s=30.0e-6,
        white_floor_rad2_s=1.0e-8,
        tls_peaks=(true_tls,),
    )

    # Synthesize Ramsey & Hahn-echo time-domain traces
    delays = tuple(0.5e-6 + k * 2.0e-6 for k in range(18))
    detuning = 2.0 * math.pi * 180.0e3
    from dnalang.dd.calibrate_psd import _closed_form_chi_hahn_echo, _closed_form_chi_ramsey

    ramsey_sig = tuple(
        0.5
        + 0.48
        * math.exp(
            -_closed_form_chi_ramsey(
                t,
                true_psd.amplitude_1f,
                true_psd.omega_ir_rad_s,
                true_psd.sigma_ou_rad_s,
                true_psd.tau_c_s,
                true_psd.white_floor_rad2_s,
            )
        )
        * math.cos(detuning * t)
        for t in delays
    )
    echo_sig = tuple(
        0.5
        + 0.48
        * math.exp(
            -_closed_form_chi_hahn_echo(
                t,
                true_psd.amplitude_1f,
                true_psd.sigma_ou_rad_s,
                true_psd.tau_c_s,
                true_psd.white_floor_rad2_s,
            )
        )
        for t in delays
    )
    ramsey_tr = SpectroscopyTrace(qubit=0, delays_s=delays, signal=ramsey_sig, detuning_rad_s=detuning)
    echo_tr = SpectroscopyTrace(qubit=0, delays_s=delays, signal=echo_sig)

    # Synthesize CPMG-N harmonic comb across 120 kHz .. 900 kHz using exact forward comb rates
    probe_freqs_hz = [120e3 + k * 35e3 for k in range(23)]
    comb_pts: List[CpmgCombPoint] = []
    n_comb = 8
    for f_hz in probe_freqs_hz:
        w0 = 2.0 * math.pi * f_hz
        total_t = math.pi * n_comb / w0
        rate = AlvarezSuterCombInverter.forward_comb_rate(w0, true_psd.evaluate_point, max_odd_harmonics=15)
        coh = max(1e-3, min(0.9999, math.exp(-rate * total_t)))
        comb_pts.append(CpmgCombPoint(num_pulses=n_comb, total_duration_s=total_t, coherence=coh))
    comb_tr = CpmgCombTrace(qubit=0, points=tuple(comb_pts))

    # Also synthesize spectator-conditional ZZ Ramsey trace (J_static / 2pi = 40 kHz)
    # Sample at 0.6 us steps (Nyquist = 833 kHz >> w_s0 / 2pi = 260 kHz)
    zz_delays = tuple(0.2e-6 + k * 0.6e-6 for k in range(28))
    j_true = 2.0 * math.pi * 40.0e3
    w_s0 = detuning + 2.0 * j_true
    w_s1 = detuning - 2.0 * j_true
    zz_s0 = SpectroscopyTrace(
        qubit=0,
        delays_s=zz_delays,
        signal=tuple(0.5 + 0.47 * math.exp(-(t / 22e-6) ** 2) * math.cos(w_s0 * t) for t in zz_delays),
        quadrature_y=tuple(0.47 * math.exp(-(t / 22e-6) ** 2) * math.sin(w_s0 * t) for t in zz_delays),
        detuning_rad_s=detuning,
    )
    zz_s1 = SpectroscopyTrace(
        qubit=0,
        delays_s=zz_delays,
        signal=tuple(0.5 + 0.47 * math.exp(-(t / 22e-6) ** 2) * math.cos(w_s1 * t) for t in zz_delays),
        quadrature_y=tuple(0.47 * math.exp(-(t / 22e-6) ** 2) * math.sin(w_s1 * t) for t in zz_delays),
        detuning_rad_s=detuning,
    )
    zz_cond = ConditionalZZRamseyTrace(
        target_qubit=0, spectator_qubit=1, trace_spectator_0=zz_s0, trace_spectator_1=zz_s1
    )

    calibrator = PsdSpectroscopyCalibrator(force_pure_python=pure_python)
    bundle = calibrator.calibrate({0: (ramsey_tr, echo_tr)}, zz_traces=[zz_cond], cpmg_combs={0: comb_tr})

    # Verify TLS peak frequency recovery within 6% and comb reconstruction R^2 > 0.94
    psd_q0 = bundle.per_qubit_psd[0]
    assert len(psd_q0.tls_peaks) >= 1
    closest_pk = min(psd_q0.tls_peaks, key=lambda pk: abs(pk.omega_0_rad_s / (2.0 * math.pi) - f_tls_true_hz))
    recovered_hz = closest_pk.omega_0_rad_s / (2.0 * math.pi)
    assert abs(recovered_hz - f_tls_true_hz) / f_tls_true_hz < 0.06, f"recovered TLS={recovered_hz / 1e3:.1f} kHz"
    assert bundle.cpmg_spectra[0].comb_reconstruction_r2 > 0.94
    assert abs(bundle.edge_j_static_hz[(0, 1)] - 40.0e3) < 4.0e3

    # Verify passband collision avoidance: at fixed T = 9.5238 us (N=8 -> f_0 = N / (2T) = 420 kHz),
    # CPMG-8 collides head-on with the 420 kHz TLS peak, whereas detuned CPMG-4 (f_0 = 210 kHz) avoids it!
    dt_s = 0.25e-9
    t_total = n_comb / (2.0 * f_tls_true_hz)  # ~9.5238 us
    total_ticks = int(round(t_total / dt_s))
    collide_c8 = build_cpmg_comb_circuits(0, [(8, total_ticks // 16)], dt_seconds=dt_s)[0]
    detuned_c4 = build_cpmg_comb_circuits(0, [(4, total_ticks // 8)], dt_seconds=dt_s)[0]

    scorer = bundle.build_scorer(dt_seconds=dt_s, force_pure_python=pure_python)
    rep_collide = scorer.score_circuit(collide_c8)
    rep_detuned = scorer.score_circuit(detuned_c4)
    assert rep_detuned.chi_1f_per_qubit[0] < rep_collide.chi_1f_per_qubit[0]
    assert rep_detuned.composite_pre_score > rep_collide.composite_pre_score
