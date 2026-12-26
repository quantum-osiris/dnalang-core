"""Phase C T1.3 tests: DecoderProvider — BB [[72,12,6]] rank proof, BP+OSD-CS
correction, repetition-code hook, determinism, logical residuals, Monte Carlo
shot conservation, and fail-closed external decoder gating.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from dnalang.qec_decoders import (
    DecoderProvider,
    build_bivariate_bicycle_72_12_6,
    build_repetition_code,
    css_logical_operators,
    external_decoder,
    gf2_rank,
    monte_carlo,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bb_72_12_6_structure_and_rank_proof():
    hx, hz = build_bivariate_bicycle_72_12_6()
    assert hx.shape == (36, 72)
    assert hz.shape == (36, 72)
    assert not np.any((hx @ hz.T) % 2 != 0), "CSS orthogonality"
    assert gf2_rank(hx) == 30
    assert gf2_rank(hz) == 30
    k = hx.shape[1] - gf2_rank(hx) - gf2_rank(hz)
    assert k == 12  # [[72, 12, 6]]


def test_bb_logical_operators_k12():
    hx, hz = build_bivariate_bicycle_72_12_6()
    lx, lz = css_logical_operators(hx, hz)
    assert lx.shape[0] == 12
    assert lz.shape[0] == 12


def test_zero_syndrome_zero_correction():
    hx, _ = build_bivariate_bicycle_72_12_6()
    provider = DecoderProvider(hx, seed=1)
    res = provider.decode(np.zeros(36, dtype=np.uint8))
    assert res.weight == 0
    assert res.syndrome_residual_ok
    assert res.bp_converged and res.bp_iterations == 0


def test_single_error_corrected_exactly_on_bb():
    hx, _ = build_bivariate_bicycle_72_12_6()
    provider = DecoderProvider(hx, channel_probs=0.01, seed=2)
    for j in (0, 17, 35, 71):
        error = np.zeros(72, dtype=np.uint8)
        error[j] = 1
        syndrome = (hx @ error) % 2
        res = provider.decode(syndrome, error=error)
        assert res.syndrome_residual_ok
        assert np.array_equal(res.correction, error), f"qubit {j}"
        assert res.weight == 1


def test_weight_two_error_within_distance_decodes():
    hx, _ = build_bivariate_bicycle_72_12_6()
    provider = DecoderProvider(hx, channel_probs=0.01, osd_order=12, seed=3)
    error = np.zeros(72, dtype=np.uint8)
    error[3] = 1
    error[40] = 1
    syndrome = (hx @ error) % 2
    res = provider.decode(syndrome, error=error)
    assert res.syndrome_residual_ok  # decoder found a valid syndrome solution


def test_repetition_code_hook():
    h = build_repetition_code(5)
    assert h.shape == (4, 5)
    provider = DecoderProvider(h, channel_probs=0.05, seed=4)
    error = np.zeros(5, dtype=np.uint8)
    error[2] = 1
    res = provider.decode((h @ error) % 2, error=error)
    assert res.syndrome_residual_ok
    assert np.array_equal(res.correction, error)


def test_determinism_and_parameter_recording():
    hx, _ = build_bivariate_bicycle_72_12_6()
    p1 = DecoderProvider(hx, channel_probs=0.02, max_iter=20, damping=0.1, osd_order=6, seed=42)
    p2 = DecoderProvider(hx, channel_probs=0.02, max_iter=20, damping=0.1, osd_order=6, seed=42)
    assert p1.parameters == p2.parameters
    assert p1.parameters["decoder"] == "BP+OSD-CS"
    assert p1.parameters["max_iter"] == 20
    assert p1.parameters["seed"] == 42
    error = np.zeros(72, dtype=np.uint8)
    error[10] = 1
    error[50] = 1
    s = (hx @ error) % 2
    assert np.array_equal(p1.decode(s).correction, p2.decode(s).correction)


def test_monte_carlo_shot_conservation():
    h = build_repetition_code(5)
    provider = DecoderProvider(h, channel_probs=0.05, seed=5)
    report = monte_carlo(provider, p=0.05, shots=200, seed=11)
    assert report["trials"] == 200
    assert report["shot_conservation"] == {"trials": 200, "shots": 200, "match": True}
    assert 0 <= report["decode_failures"] <= 200
    assert 0 <= report["logical_flips"] <= 200
    assert report["parameters"]["seed"] == 5


def test_monte_carlo_deterministic_given_seed():
    h = build_repetition_code(5)
    provider = DecoderProvider(h, channel_probs=0.05, seed=5)
    a = monte_carlo(provider, p=0.05, shots=100, seed=7)
    b = monte_carlo(provider, p=0.05, shots=100, seed=7)
    assert a["decode_failures"] == b["decode_failures"]
    assert a["logical_flips"] == b["logical_flips"]


def test_logical_residual_check_with_logical_basis():
    hx, hz = build_bivariate_bicycle_72_12_6()
    _, lz = css_logical_operators(hx, hz)
    provider = DecoderProvider(hx, hz=hz, logical_z=lz, channel_probs=0.01, seed=6)
    error = np.zeros(72, dtype=np.uint8)
    error[0] = 1
    res = provider.decode((hx @ error) % 2, error=error)
    assert res.logical_flip is False  # corrected exactly ⇒ no residual logical


def test_external_decoder_gating_fails_closed():
    code = (
        "import sys\n"
        "sys.modules['stim'] = None\n"
        "from dnalang.qec_decoders import external_decoder\n"
        "try:\n"
        "    external_decoder('stim', 'stim')\n"
        "    print('NO_RAISE')\n"
        "except ImportError as e:\n"
        "    assert \"pip install 'dnalang[stim]'\" in str(e), str(e)\n"
        "    print('FAIL_CLOSED_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FAIL_CLOSED_OK" in proc.stdout
    assert "NO_RAISE" not in proc.stdout


def test_external_decoder_loads_when_available():
    pytest.importorskip("stim")
    mod = external_decoder("stim", "stim")
    assert mod is not None
