"""SciPy-free Ramsey, Hahn-echo, ZZ-Ramsey, and Álvarez-Suter CPMG-N TLS comb calibrator.

Uses a pure-Python / optional-NumPy damped Levenberg-Marquardt solver and projected
Gauss-Seidel NNLS with second-difference Tikhonov smoothing to reconstruct S_phi(omega)
and resolve discrete TLS Lorentzian fluctuator resonances without requiring SciPy.
"""
from __future__ import annotations

from fractions import Fraction
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..lower import lower
from ..parser import parse
from ..qc_ir import Circuit
from ..sema import SemaError, check
from ..substrate import NodeSubstrateContext, probe_node_substrate
from ..timing import coerce_exact_seconds, format_exact_ns_qasm
from .filter_function import (
    AnalyticalFilterScorer,
    CouplingTopology,
    DephasingPSDModel,
    SpectralGridConfig,
    TlsLorentzianPeak,
    ZZCrosstalkModel,
    _optional_numpy,
    build_cpmg_switching_profile,
)

EULER_GAMMA = 0.5772156649015329


class CalibrationError(ValueError):
    """Raised when empirical spectroscopy traces or CPMG combs are malformed."""


def shannon_entropy_bits(counts: Mapping[str, int]) -> float:
    """Pure-stdlib Shannon entropy H(P) in bits for a bitstring counts histogram."""
    total = float(sum(v for v in counts.values() if v > 0))
    if total <= 0.0:
        return 0.0
    h = 0.0
    for v in counts.values():
        if v > 0:
            p = float(v) / total
            h -= p * math.log2(p)
    return h


def wasserstein2_1d_counts(
    counts_a: Mapping[str, int],
    counts_b: Mapping[str, int],
    *,
    num_cbits: Optional[int] = None,
) -> float:
    """Pure-stdlib normalized 1D Wasserstein-2 distance on [0, 1] over integer bitstring indices."""
    tot_a = float(sum(v for v in counts_a.values() if v > 0))
    tot_b = float(sum(v for v in counts_b.values() if v > 0))
    if tot_a <= 0.0 or tot_b <= 0.0:
        return 0.0

    all_keys = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    if not all_keys:
        return 0.0
    if num_cbits is None:
        num_cbits = max(1, max(len(k.replace(" ", "")) for k in all_keys))
    max_idx = float(max(1, (1 << num_cbits) - 1))

    pts_a = sorted((int(k.replace(" ", ""), 2) / max_idx, float(v) / tot_a) for k, v in counts_a.items() if v > 0)
    pts_b = sorted((int(k.replace(" ", ""), 2) / max_idx, float(v) / tot_b) for k, v in counts_b.items() if v > 0)

    ia, ib = 0, 0
    rem_a = pts_a[0][1]
    rem_b = pts_b[0][1]
    w2_sq = 0.0
    while ia < len(pts_a) and ib < len(pts_b):
        mass = min(rem_a, rem_b)
        diff = pts_a[ia][0] - pts_b[ib][0]
        w2_sq += mass * (diff * diff)
        rem_a -= mass
        rem_b -= mass
        if rem_a <= 1e-15:
            ia += 1
            if ia < len(pts_a):
                rem_a = pts_a[ia][1]
        if rem_b <= 1e-15:
            ib += 1
            if ib < len(pts_b):
                rem_b = pts_b[ib][1]
    return math.sqrt(max(0.0, w2_sq))


@dataclass(frozen=True)
class SpectroscopyTrace:
    """Time-domain Ramsey or Hahn-echo trace sampled at delays_s."""

    qubit: int
    delays_s: Tuple[float, ...]
    signal: Tuple[float, ...]
    quadrature_y: Optional[Tuple[float, ...]] = None
    detuning_rad_s: float = 0.0
    t1_s: Optional[float] = None
    replicate_counts_pairs: Optional[Tuple[Tuple[Dict[str, int], Dict[str, int]], ...]] = None

    def __post_init__(self) -> None:
        if len(self.delays_s) != len(self.signal) or len(self.delays_s) < 4:
            raise CalibrationError(
                f"SpectroscopyTrace on q[{self.qubit}] requires >= 4 matching (delay, signal) points; "
                f"got {len(self.delays_s)} delays and {len(self.signal)} values."
            )
        if any(t < 0.0 for t in self.delays_s):
            raise CalibrationError("SpectroscopyTrace delays_s must be non-negative.")
        if self.quadrature_y is not None and len(self.quadrature_y) != len(self.signal):
            raise CalibrationError("quadrature_y length must match signal length.")


@dataclass(frozen=True)
class ConditionalZZRamseyTrace:
    """Paired Ramsey traces on target_qubit with spectator_qubit prepared in |0> vs |1>."""

    target_qubit: int
    spectator_qubit: int
    trace_spectator_0: SpectroscopyTrace
    trace_spectator_1: SpectroscopyTrace

    @property
    def edge(self) -> Tuple[int, int]:
        return (
            min(self.target_qubit, self.spectator_qubit),
            max(self.target_qubit, self.spectator_qubit),
        )


@dataclass(frozen=True)
class CpmgCombPoint:
    """Single CPMG-N probe measurement with even pulse count N >= 2."""

    num_pulses: int
    total_duration_s: float
    coherence: float
    replicate_a_counts: Optional[Dict[str, int]] = None
    replicate_b_counts: Optional[Dict[str, int]] = None

    def __post_init__(self) -> None:
        if self.num_pulses < 2 or (self.num_pulses % 2) != 0:
            raise CalibrationError(
                f"CPMG-N requires an even pulse count N >= 2 to preserve DD parity; got N={self.num_pulses}."
            )
        if self.total_duration_s <= 0.0:
            raise CalibrationError("total_duration_s must be strictly positive.")

    @property
    def fundamental_omega_rad_s(self) -> float:
        return math.pi * float(self.num_pulses) / self.total_duration_s


@dataclass(frozen=True)
class CpmgCombTrace:
    """Collection of CPMG-N harmonic comb probes on a single physical qubit."""

    qubit: int
    points: Tuple[CpmgCombPoint, ...]
    t1_s: Optional[float] = None
    readout_baseline_visibility: float = 1.0

    def __post_init__(self) -> None:
        if len(self.points) < 4:
            raise CalibrationError(
                f"CpmgCombTrace on q[{self.qubit}] requires >= 4 frequency probe points."
            )


@dataclass(frozen=True)
class NonParametricPsdSpectrum:
    """Reconstructed S_phi(omega) spectrum from Álvarez-Suter CPMG-N comb inversion."""

    qubit: int
    omega_grid_rad_s: Tuple[float, ...]
    reconstructed_psd_rad2_s: Tuple[float, ...]
    parametric_bg_psd_rad2_s: Tuple[float, ...]
    excess_residual_psd_rad2_s: Tuple[float, ...]
    resolved_tls_peaks: Tuple[TlsLorentzianPeak, ...]
    comb_reconstruction_r2: float
    mean_comb_w2: float
    mean_comb_entropy_bits: float


@dataclass(frozen=True)
class TraceFitDiagnostics:
    r_squared: float
    rmse: float
    fitted_t2_star_s: float
    fitted_t2_echo_s: float
    fitted_detuning_rad_s: float
    mean_replicate_w2: float
    mean_shannon_entropy_bits: float
    num_tls_peaks_resolved: int = 0
    comb_r_squared: Optional[float] = None


@dataclass(frozen=True)
class CalibrationBundle:
    substrate: NodeSubstrateContext
    dephasing_psd: DephasingPSDModel
    zz_model: ZZCrosstalkModel
    per_qubit_psd: Dict[int, DephasingPSDModel]
    qubit_diagnostics: Dict[int, TraceFitDiagnostics]
    edge_j_static_hz: Dict[Tuple[int, int], float]
    cpmg_spectra: Dict[int, NonParametricPsdSpectrum] = field(default_factory=dict)
    calibration_elapsed_s: float = 0.0

    def build_scorer(
        self,
        *,
        coupling: Optional[CouplingTopology] = None,
        dt_seconds: float = 2.222222222222222e-10,
        finite_pi_pulse_dt: int = 0,
        per_qubit_echo_error: Optional[Mapping[int, float]] = None,
        bottleneck_weight: float = 0.25,
        force_pure_python: bool = False,
    ) -> AnalyticalFilterScorer:
        grid_cfg = SpectralGridConfig.for_substrate(
            self.substrate,
            dt_seconds=dt_seconds,
            finite_pi_pulse_dt=finite_pi_pulse_dt,
        )
        return AnalyticalFilterScorer(
            dephasing_psd=self.dephasing_psd,
            per_qubit_psd=self.per_qubit_psd,
            per_qubit_echo_error=per_qubit_echo_error,
            zz_model=self.zz_model,
            grid_cfg=grid_cfg,
            coupling=coupling,
            bottleneck_weight=bottleneck_weight,
            force_pure_python=force_pure_python,
        )

    def to_ledger_payload(self) -> Dict[str, Any]:
        return {
            "substrate_node": self.substrate.node_id,
            "calibration_elapsed_s": round(self.calibration_elapsed_s, 6),
            "aggregate_dephasing_psd": {
                "amplitude_1f": self.dephasing_psd.amplitude_1f,
                "alpha": self.dephasing_psd.alpha,
                "omega_ir_rad_s": self.dephasing_psd.omega_ir_rad_s,
                "sigma_ou_rad_s": self.dephasing_psd.sigma_ou_rad_s,
                "tau_c_s": self.dephasing_psd.tau_c_s,
                "white_floor_rad2_s": self.dephasing_psd.white_floor_rad2_s,
                "tls_peaks": [
                    {
                        "freq_khz": round(pk.omega_0_rad_s / (2.0 * math.pi * 1e3), 3),
                        "coupling_khz": round(pk.coupling_g_rad_s / (2.0 * math.pi * 1e3), 3),
                        "linewidth_khz": round(pk.linewidth_gamma_rad_s / (2.0 * math.pi * 1e3), 3),
                    }
                    for pk in self.dephasing_psd.tls_peaks
                ],
            },
            "zz_crosstalk_model": {
                "default_j_static_rad_s": self.zz_model.default_j_static_rad_s,
                "amplitude_zz_1f": self.zz_model.amplitude_zz_1f,
                "edge_j_static_hz": {
                    f"{u}-{v}": round(hz, 3) for (u, v), hz in sorted(self.edge_j_static_hz.items())
                },
            },
            "qubit_diagnostics": {
                str(q): {
                    "r_squared": round(diag.r_squared, 6),
                    "rmse": round(diag.rmse, 6),
                    "t2_star_us": round(diag.fitted_t2_star_s * 1e6, 3),
                    "t2_echo_us": round(diag.fitted_t2_echo_s * 1e6, 3),
                    "num_tls_peaks_resolved": diag.num_tls_peaks_resolved,
                    "comb_r_squared": (
                        round(diag.comb_r_squared, 6) if diag.comb_r_squared is not None else None
                    ),
                    "mean_replicate_w2": round(diag.mean_replicate_w2, 6),
                    "mean_shannon_entropy_bits": round(diag.mean_shannon_entropy_bits, 6),
                }
                for q, diag in sorted(self.qubit_diagnostics.items())
            },
        }


def _solve_linear_system(
    mat: List[List[float]],
    rhs: List[float],
    *,
    force_pure_python: bool = False,
) -> List[float]:
    n = len(rhs)
    np = _optional_numpy(force_pure_python=force_pure_python)
    if np is not None:
        arr_a = np.asarray(mat, dtype=np.float64)
        arr_b = np.asarray(rhs, dtype=np.float64)
        try:
            sol = np.linalg.solve(arr_a, arr_b)
            return [float(x) for x in sol.tolist()]
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(arr_a, arr_b, rcond=None)
            return [float(x) for x in sol.tolist()]

    aug = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-18:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r != col and abs(aug[r][col]) > 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def levenberg_marquardt_fit(
    residual_fn: Callable[[Sequence[float]], List[float]],
    theta0: Sequence[float],
    bounds: Sequence[Tuple[float, float]],
    *,
    max_iter: int = 80,
    tol: float = 1e-9,
    force_pure_python: bool = False,
) -> Tuple[List[float], float]:
    """SciPy-free box-projected damped Levenberg-Marquardt least-squares solver."""
    p = len(theta0)
    theta = [max(bounds[j][0], min(bounds[j][1], float(theta0[j]))) for j in range(p)]
    res = residual_fn(theta)
    cost = 0.5 * sum(r * r for r in res)
    lam = 1e-3

    for _ in range(max_iter):
        n_obs = len(res)
        jac: List[List[float]] = [[0.0] * p for _ in range(n_obs)]

        for j in range(p):
            step = max(1e-8, 1e-5 * max(1.0, abs(theta[j])))
            t_plus = list(theta)
            t_plus[j] = min(bounds[j][1], theta[j] + step)
            actual_step = t_plus[j] - theta[j]
            if abs(actual_step) < 1e-14:
                t_minus = list(theta)
                t_minus[j] = max(bounds[j][0], theta[j] - step)
                actual_step = theta[j] - t_minus[j]
                if abs(actual_step) < 1e-14:
                    continue
                r_minus = residual_fn(t_minus)
                for i in range(n_obs):
                    jac[i][j] = (res[i] - r_minus[i]) / actual_step
            else:
                r_plus = residual_fn(t_plus)
                for i in range(n_obs):
                    jac[i][j] = (r_plus[i] - res[i]) / actual_step

        jtj = [[0.0] * p for _ in range(p)]
        neg_jtr = [0.0] * p
        for j in range(p):
            neg_jtr[j] = -sum(jac[i][j] * res[i] for i in range(n_obs))
            for k in range(j, p):
                val = sum(jac[i][j] * jac[i][k] for i in range(n_obs))
                jtj[j][k] = val
                jtj[k][j] = val

        for j in range(p):
            jtj[j][j] += lam * (jtj[j][j] + 1.0)

        delta = _solve_linear_system(jtj, neg_jtr, force_pure_python=force_pure_python)
        candidate = [
            max(bounds[j][0], min(bounds[j][1], theta[j] + delta[j]))
            for j in range(p)
        ]
        cand_res = residual_fn(candidate)
        cand_cost = 0.5 * sum(r * r for r in cand_res)

        if cand_cost < cost:
            rel_improve = (cost - cand_cost) / max(1.0, cost)
            theta = candidate
            res = cand_res
            cost = cand_cost
            lam = max(1e-9, lam * 0.35)
            if rel_improve < tol:
                break
        else:
            lam = min(1e8, lam * 4.0)

    return theta, cost


def _closed_form_chi_ramsey(
    tau: float,
    amp_1f: float,
    omega_ir: float,
    sigma_ou: float,
    tau_c: float,
    s_white: float,
) -> float:
    if tau <= 0.0:
        return 0.0
    log_factor = max(0.25, math.log(1.0 / max(1e-9, omega_ir * tau)) + 1.5 - EULER_GAMMA)
    chi_1f = (amp_1f * (tau * tau) / math.pi) * log_factor
    x = tau / max(1e-12, tau_c)
    if x < 1e-4:
        chi_ou = 0.5 * (sigma_ou * tau) ** 2
    else:
        chi_ou = (sigma_ou * tau_c) ** 2 * (x - 1.0 + math.exp(-x))
    chi_white = 0.5 * s_white * tau
    return max(0.0, chi_1f + chi_ou + chi_white)


def _closed_form_chi_hahn_echo(
    tau: float,
    amp_1f: float,
    sigma_ou: float,
    tau_c: float,
    s_white: float,
) -> float:
    if tau <= 0.0:
        return 0.0
    chi_1f = (math.log(2.0) / math.pi) * amp_1f * (tau * tau)
    x = tau / max(1e-12, tau_c)
    if x < 1e-3:
        chi_ou = (sigma_ou * tau_c) ** 2 * ((x ** 3) / 12.0)
    else:
        chi_ou = (sigma_ou * tau_c) ** 2 * (
            x - 3.0 + 4.0 * math.exp(-0.5 * x) - math.exp(-x)
        )
    chi_white = 0.5 * s_white * tau
    return max(0.0, chi_1f + chi_ou + chi_white)


def _estimate_dominant_frequency(
    delays_s: Sequence[float],
    centered_signal: Sequence[float],
    quadrature_y: Optional[Sequence[float]] = None,
    hint_rad_s: float = 0.0,
) -> Tuple[float, float]:
    span = max(delays_s) - min(delays_s)
    if span <= 0.0:
        return hint_rad_s, 0.0

    min_dt = min(
        (delays_s[i + 1] - delays_s[i] for i in range(len(delays_s) - 1) if delays_s[i + 1] > delays_s[i]),
        default=span / max(1, len(delays_s)),
    )
    nyquist_omega = math.pi / max(1e-12, min_dt)
    omega_hi = min(nyquist_omega, max(abs(hint_rad_s) * 2.5, 8.0 * 2.0 * math.pi / span))

    n_grid = 160
    best_power = -1.0
    best_omega = abs(hint_rad_s)
    best_phase = 0.0

    candidates = [0.0] + [omega_hi * (k / float(n_grid)) for k in range(1, n_grid + 1)]
    if abs(hint_rad_s) > 0.0:
        candidates.append(abs(hint_rad_s))

    for w in candidates:
        c_sum = sum(y * math.cos(w * t) for t, y in zip(delays_s, centered_signal))
        s_sum = sum(y * math.sin(w * t) for t, y in zip(delays_s, centered_signal))
        pwr = c_sum * c_sum + s_sum * s_sum
        if pwr > best_power:
            best_power = pwr
            best_omega = w
            best_phase = math.atan2(-s_sum, c_sum)

    if quadrature_y is not None and best_omega > 0.0:
        mean_y = sum(quadrature_y) / float(len(quadrature_y))
        yc = [v - mean_y for v in quadrature_y]
        pos_corr = sum(
            xc * math.cos(best_omega * t + best_phase) + yv * math.sin(best_omega * t + best_phase)
            for t, xc, yv in zip(delays_s, centered_signal, yc)
        )
        neg_corr = sum(
            xc * math.cos(-best_omega * t + best_phase) + yv * math.sin(-best_omega * t + best_phase)
            for t, xc, yv in zip(delays_s, centered_signal, yc)
        )
        if neg_corr > pos_corr:
            best_omega = -best_omega

    return best_omega, best_phase


def fit_ramsey_or_echo_envelope(
    trace: SpectroscopyTrace,
    *,
    oscillating: bool = True,
    force_pure_python: bool = False,
) -> Tuple[float, float, float, float, float, float, float]:
    y_min, y_max = min(trace.signal), max(trace.signal)
    is_prob_scale = (y_min >= -0.05 and y_max <= 1.05 and (y_max + y_min) > 0.35)
    offset0 = 0.5 * (y_max + y_min) if oscillating else (0.5 if is_prob_scale else 0.0)
    vis0 = max(0.05, 0.5 * (y_max - y_min) if oscillating else abs(trace.signal[0] - offset0))

    centered = [v - offset0 for v in trace.signal]
    if oscillating:
        omega0, phi0 = _estimate_dominant_frequency(
            trace.delays_s,
            centered,
            quadrature_y=trace.quadrature_y,
            hint_rad_s=trace.detuning_rad_s,
        )
    else:
        omega0, phi0 = 0.0, (0.0 if trace.signal[0] >= offset0 else math.pi)

    half_target = 0.37 * vis0
    char_t = trace.delays_s[-1]
    for t, yc in zip(trace.delays_s, centered):
        if abs(yc) < half_target and t > 0.0:
            char_t = max(t, trace.delays_s[1] if len(trace.delays_s) > 1 else t)
            break

    gamma1_0 = 0.25 / max(1e-9, char_t)
    gamma2_0 = 0.85 / max(1e-9, char_t)

    max_span = max(1e-9, max(trace.delays_s))
    min_rate = 1.0e-2 / max_span
    min_pos_t = min((t for t in trace.delays_s if t > 0.0), default=max_span)
    max_rate = 50.0 / max(1e-9, min_pos_t)

    if oscillating:
        theta0 = [offset0, vis0, gamma1_0, gamma2_0, omega0, phi0]
        bounds = [
            (-1.2, 1.2),
            (0.01, 1.5),
            (0.0, max_rate),
            (min_rate, max_rate),
            (-1e9, 1e9),
            (-math.pi, math.pi),
        ]

        def _res_osc(p: Sequence[float]) -> List[float]:
            off, vis, g1, g2, w, ph = p
            return [
                (off + vis * math.exp(-g1 * t - (g2 * t) ** 2) * math.cos(w * t + ph)) - y
                for t, y in zip(trace.delays_s, trace.signal)
            ]

        opt, _ = levenberg_marquardt_fit(
            _res_osc, theta0, bounds, force_pure_python=force_pure_python
        )
        off, vis, g1, g2, w, ph = opt
    else:
        sgn = 1.0 if trace.signal[0] >= offset0 else -1.0
        theta0 = [offset0, vis0, gamma1_0, gamma2_0]
        bounds = [(-1.2, 1.2), (0.01, 1.5), (0.0, max_rate), (min_rate, max_rate)]

        def _res_decay(p: Sequence[float]) -> List[float]:
            off, vis, g1, g2 = p
            return [
                (off + sgn * vis * math.exp(-g1 * t - (g2 * t) ** 2)) - y
                for t, y in zip(trace.delays_s, trace.signal)
            ]

        opt, _ = levenberg_marquardt_fit(
            _res_decay, theta0, bounds, force_pure_python=force_pure_python
        )
        off, vis, g1, g2 = opt
        w, ph = 0.0, (0.0 if sgn > 0 else math.pi)

    preds = [
        off + vis * math.exp(-g1 * t - (g2 * t) ** 2) * math.cos(w * t + ph)
        for t in trace.delays_s
    ]
    mean_y = sum(trace.signal) / float(len(trace.signal))
    ss_res = sum((yp - y) ** 2 for yp, y in zip(preds, trace.signal))
    ss_tot = max(1e-15, sum((y - mean_y) ** 2 for y in trace.signal))
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    return off, vis, g1, g2, w, ph, r2


def _characteristic_1_over_e_time(gamma_1: float, gamma_2: float) -> float:
    if gamma_2 <= 1e-15:
        return 1.0 / max(1e-12, gamma_1)
    disc = gamma_1 * gamma_1 + 4.0 * (gamma_2 * gamma_2)
    return (-gamma_1 + math.sqrt(disc)) / (2.0 * gamma_2 * gamma_2)


def _audit_trace_replicates(trace: SpectroscopyTrace) -> Tuple[float, float]:
    if not trace.replicate_counts_pairs:
        entropies: List[float] = []
        for val in trace.signal:
            p1 = max(1e-6, min(1.0 - 1e-6, val if 0.0 <= val <= 1.0 else 0.5 * (val + 1.0)))
            p0 = 1.0 - p1
            entropies.append(-(p0 * math.log2(p0) + p1 * math.log2(p1)))
        return 0.0, sum(entropies) / float(len(entropies))

    w2_vals: List[float] = []
    h_vals: List[float] = []
    for rep_a, rep_b in trace.replicate_counts_pairs:
        w2_vals.append(wasserstein2_1d_counts(rep_a, rep_b))
        merged = dict(rep_a)
        for k, v in rep_b.items():
            merged[k] = merged.get(k, 0) + v
        h_vals.append(shannon_entropy_bits(merged))
    return (
        sum(w2_vals) / float(max(1, len(w2_vals))),
        sum(h_vals) / float(max(1, len(h_vals))),
    )


class AlvarezSuterCombInverter:
    """Reconstructs S_phi(omega) across probed CPMG-N fundamental frequencies
    omega_m = pi * N_m / T_m by inverting the odd-harmonic frequency-comb matrix
    and fitting discrete TLS Lorentzians above the smooth 1/f + OU background.
    """

    def __init__(
        self,
        *,
        max_odd_harmonics: int = 9,
        tikhonov_reg: float = 1e-3,
        tls_prominence_ratio: float = 0.30,
        max_tls_peaks: int = 4,
        substrate: Optional[NodeSubstrateContext] = None,
        force_pure_python: bool = False,
    ) -> None:
        self.max_odd_harmonics = max(1, max_odd_harmonics)
        self.tikhonov_reg = max(0.0, tikhonov_reg)
        self.tls_prominence_ratio = max(0.05, tls_prominence_ratio)
        self.max_tls_peaks = max(1, max_tls_peaks)
        self.substrate = substrate or probe_node_substrate()
        self.force_pure_python = force_pure_python

    @staticmethod
    def forward_comb_rate(
        omega_0_rad_s: float,
        psd_eval_fn: Callable[[float], float],
        max_odd_harmonics: int = 15,
    ) -> float:
        inv_pi2 = 4.0 / (math.pi * math.pi)
        rate = 0.0
        for k in range(1, max_odd_harmonics + 1):
            odd = float(2 * k - 1)
            rate += (inv_pi2 / (odd * odd)) * psd_eval_fn(odd * omega_0_rad_s)
        return rate

    def _audit_comb_replicates(self, comb: CpmgCombTrace) -> Tuple[float, float]:
        w2_list: List[float] = []
        h_list: List[float] = []
        for pt in comb.points:
            if pt.replicate_a_counts and pt.replicate_b_counts:
                w2_list.append(wasserstein2_1d_counts(pt.replicate_a_counts, pt.replicate_b_counts))
                merged = dict(pt.replicate_a_counts)
                for k, v in pt.replicate_b_counts.items():
                    merged[k] = merged.get(k, 0) + v
                h_list.append(shannon_entropy_bits(merged))
            else:
                p_surv = max(1e-6, min(1.0 - 1e-6, 0.5 * (1.0 + max(0.0, min(1.0, pt.coherence)))))
                p_err = 1.0 - p_surv
                h_list.append(-(p_surv * math.log2(p_surv) + p_err * math.log2(p_err)))
        mean_w2 = sum(w2_list) / float(len(w2_list)) if w2_list else 0.0
        mean_h = sum(h_list) / float(max(1, len(h_list)))
        return mean_w2, mean_h

    def invert_comb_spectrum(
        self,
        comb: CpmgCombTrace,
        parametric_bg: DephasingPSDModel,
    ) -> Tuple[DephasingPSDModel, NonParametricPsdSpectrum]:
        t1_s = comb.t1_s
        gamma_t1 = (1.0 / (2.0 * t1_s)) if (t1_s is not None and t1_s > 0.0) else 0.0
        vis_scale = max(0.05, comb.readout_baseline_visibility)

        sorted_pts = sorted(comb.points, key=lambda p: p.fundamental_omega_rad_s)
        omega_bins: List[float] = []
        rate_bins: List[float] = []
        bucket_w: List[float] = []
        bucket_r: List[float] = []

        for pt in sorted_pts:
            w0 = pt.fundamental_omega_rad_s
            norm_coh = max(1e-4, min(0.999999, pt.coherence / vis_scale))
            chi_val = -math.log(norm_coh)
            measured_rate = max(0.0, (chi_val / pt.total_duration_s) - gamma_t1)

            if not bucket_w or abs(w0 - bucket_w[-1]) <= 0.005 * bucket_w[-1]:
                bucket_w.append(w0)
                bucket_r.append(measured_rate)
            else:
                omega_bins.append(sum(bucket_w) / float(len(bucket_w)))
                rate_bins.append(sum(bucket_r) / float(len(bucket_r)))
                bucket_w = [w0]
                bucket_r = [measured_rate]

        if bucket_w:
            omega_bins.append(sum(bucket_w) / float(len(bucket_w)))
            rate_bins.append(sum(bucket_r) / float(len(bucket_r)))

        m_grid = len(omega_bins)
        if m_grid < 4:
            raise CalibrationError(
                f"At least 4 distinct CPMG fundamental frequencies are required; got {m_grid}."
            )

        inv_pi2 = 4.0 / (math.pi * math.pi)
        a_mat: List[List[float]] = [[0.0] * m_grid for _ in range(m_grid)]
        rhs_b: List[float] = [0.0] * m_grid
        w_max = omega_bins[-1]

        for i in range(m_grid):
            w_fund = omega_bins[i]
            uv_tail_rate = 0.0
            for k in range(1, self.max_odd_harmonics + 1):
                odd = float(2 * k - 1)
                w_harm = odd * w_fund
                weight = inv_pi2 / (odd * odd)
                if k == 1:
                    a_mat[i][i] += weight
                    continue
                if w_harm > w_max:
                    uv_tail_rate += weight * parametric_bg.evaluate_background(w_harm)
                else:
                    lo = i
                    hi = m_grid - 1
                    while lo + 1 < hi:
                        mid = (lo + hi) // 2
                        if omega_bins[mid] <= w_harm:
                            lo = mid
                        else:
                            hi = mid
                    denom = max(1e-12, omega_bins[hi] - omega_bins[lo])
                    alpha_interp = max(0.0, min(1.0, (w_harm - omega_bins[lo]) / denom))
                    a_mat[i][lo] += weight * (1.0 - alpha_interp)
                    a_mat[i][hi] += weight * alpha_interp

            covered_weight = sum(
                inv_pi2 / float((2 * k - 1) ** 2) for k in range(1, self.max_odd_harmonics + 1)
            )
            rem_weight = max(0.0, 0.5 - covered_weight)
            uv_tail_rate += rem_weight * parametric_bg.white_floor_rad2_s
            rhs_b[i] = max(0.0, rate_bins[i] - uv_tail_rate)

        s_est = [0.0] * m_grid
        for i in range(m_grid - 1, -1, -1):
            upper_sum = sum(a_mat[i][j] * s_est[j] for j in range(i + 1, m_grid))
            diag = max(1e-12, a_mat[i][i])
            s_est[i] = max(0.0, (rhs_b[i] - upper_sum) / diag)

        ata = [[0.0] * m_grid for _ in range(m_grid)]
        atb = [0.0] * m_grid
        for r in range(m_grid):
            atb[r] = sum(a_mat[i][r] * rhs_b[i] for i in range(m_grid))
            for c in range(r, m_grid):
                val = sum(a_mat[i][r] * a_mat[i][c] for i in range(m_grid))
                ata[r][c] = val
                ata[c][r] = val

        if self.tikhonov_reg > 0.0 and m_grid >= 3:
            reg_scale = self.tikhonov_reg * (inv_pi2 ** 2)
            for idx in range(1, m_grid - 1):
                stencil = ((idx - 1, -1.0), (idx, 2.0), (idx + 1, -1.0))
                for r_i, w_r in stencil:
                    for c_i, w_c in stencil:
                        ata[r_i][c_i] += reg_scale * w_r * w_c

        is_edge = "ALPHA" in self.substrate.node_id.upper() or getattr(self.substrate, "is_termux", False)
        gs_iters = 60 if is_edge else 120
        for _ in range(gs_iters):
            max_shift = 0.0
            for r in range(m_grid):
                off_diag = sum(ata[r][c] * s_est[c] for c in range(m_grid) if c != r)
                updated = max(0.0, (atb[r] - off_diag) / max(1e-15, ata[r][r]))
                max_shift = max(max_shift, abs(updated - s_est[r]))
                s_est[r] = updated
            if max_shift < 1e-9:
                break

        pred_rates = [sum(a_mat[i][j] * s_est[j] for j in range(m_grid)) for i in range(m_grid)]
        mean_rhs = sum(rhs_b) / float(m_grid)
        ss_res = sum((pr - ob) ** 2 for pr, ob in zip(pred_rates, rhs_b))
        ss_tot = max(1e-18, sum((ob - mean_rhs) ** 2 for ob in rhs_b))
        comb_r2 = max(0.0, 1.0 - ss_res / ss_tot)

        bg_vec = [parametric_bg.evaluate_background(w) for w in omega_bins]
        excess_vec = [max(0.0, s_val - bg_val) for s_val, bg_val in zip(s_est, bg_vec)]
        tls_peaks = self._extract_tls_lorentzians(omega_bins, bg_vec, excess_vec)

        enriched_model = DephasingPSDModel(
            amplitude_1f=parametric_bg.amplitude_1f,
            alpha=parametric_bg.alpha,
            omega_ir_rad_s=parametric_bg.omega_ir_rad_s,
            sigma_ou_rad_s=parametric_bg.sigma_ou_rad_s,
            tau_c_s=parametric_bg.tau_c_s,
            white_floor_rad2_s=parametric_bg.white_floor_rad2_s,
            tls_peaks=tls_peaks,
        )

        mean_w2, mean_h = self._audit_comb_replicates(comb)
        spectrum = NonParametricPsdSpectrum(
            qubit=comb.qubit,
            omega_grid_rad_s=tuple(omega_bins),
            reconstructed_psd_rad2_s=tuple(s_est),
            parametric_bg_psd_rad2_s=tuple(bg_vec),
            excess_residual_psd_rad2_s=tuple(excess_vec),
            resolved_tls_peaks=tls_peaks,
            comb_reconstruction_r2=comb_r2,
            mean_comb_w2=mean_w2,
            mean_comb_entropy_bits=mean_h,
        )
        return enriched_model, spectrum

    def _extract_tls_lorentzians(
        self,
        omega_bins: Sequence[float],
        bg_vec: Sequence[float],
        excess_vec: Sequence[float],
    ) -> Tuple[TlsLorentzianPeak, ...]:
        m = len(omega_bins)
        if m < 4:
            return ()

        sorted_ex = sorted(excess_vec)
        median_ex = sorted_ex[m // 2]
        candidate_indices: List[int] = []
        for idx in range(m):
            left_v = excess_vec[idx - 1] if idx > 0 else -1.0
            right_v = excess_vec[idx + 1] if idx + 1 < m else -1.0
            is_local_max = (excess_vec[idx] >= left_v) and (excess_vec[idx] >= right_v)
            min_prominence = max(3.0 * median_ex, self.tls_prominence_ratio * bg_vec[idx])
            if is_local_max and excess_vec[idx] > min_prominence and excess_vec[idx] > 1.0:
                candidate_indices.append(idx)

        if not candidate_indices:
            return ()

        candidate_indices.sort(key=lambda idx: excess_vec[idx], reverse=True)
        selected_seeds: List[Tuple[float, float, float]] = []
        for idx in candidate_indices:
            w_pk = omega_bins[idx]
            if any(abs(w_pk - s[0]) < 0.12 * max(w_pk, s[0]) for s in selected_seeds):
                continue
            peak_height = excess_vec[idx]
            half_h = 0.5 * peak_height
            l_idx = idx
            while l_idx > 0 and excess_vec[l_idx] > half_h:
                l_idx -= 1
            r_idx = idx
            while r_idx + 1 < m and excess_vec[r_idx] > half_h:
                r_idx += 1

            grid_step = (omega_bins[min(m - 1, idx + 1)] - omega_bins[max(0, idx - 1)]) * 0.5
            est_gamma = max(0.5 * grid_step, 0.5 * (omega_bins[r_idx] - omega_bins[l_idx]))
            est_g = math.sqrt(max(1.0, 0.5 * peak_height * est_gamma))
            selected_seeds.append((w_pk, est_g, est_gamma))
            if len(selected_seeds) >= self.max_tls_peaks:
                break

        theta0: List[float] = []
        bounds: List[Tuple[float, float]] = []
        w_lo, w_hi = omega_bins[0] * 0.85, omega_bins[-1] * 1.15
        min_dw = min((omega_bins[i + 1] - omega_bins[i] for i in range(m - 1)), default=omega_bins[0] * 0.05)

        for w_pk, g_pk, gam_pk in selected_seeds:
            theta0.extend([math.log(w_pk), math.log(g_pk), math.log(gam_pk)])
            bounds.extend(
                [
                    (math.log(max(1.0, w_lo)), math.log(w_hi)),
                    (math.log(1.0), math.log(2.0 * math.pi * 5.0e6)),
                    (math.log(max(1.0, 0.20 * min_dw)), math.log(0.5 * (w_hi - w_lo))),
                ]
            )

        n_peaks = len(selected_seeds)

        def _tls_residuals(p: Sequence[float]) -> List[float]:
            peaks = [
                TlsLorentzianPeak(
                    omega_0_rad_s=math.exp(p[3 * k]),
                    coupling_g_rad_s=math.exp(p[3 * k + 1]),
                    linewidth_gamma_rad_s=math.exp(p[3 * k + 2]),
                )
                for k in range(n_peaks)
            ]
            return [
                sum(pk.evaluate_point(w) for pk in peaks) - ex
                for w, ex in zip(omega_bins, excess_vec)
            ]

        is_edge = "ALPHA" in self.substrate.node_id.upper() or getattr(self.substrate, "is_termux", False)
        iters = 45 if is_edge else 80
        opt, _ = levenberg_marquardt_fit(
            _tls_residuals, theta0, bounds, max_iter=iters, force_pure_python=self.force_pure_python
        )
        fitted_peaks = [
            TlsLorentzianPeak(
                omega_0_rad_s=math.exp(opt[3 * k]),
                coupling_g_rad_s=math.exp(opt[3 * k + 1]),
                linewidth_gamma_rad_s=math.exp(opt[3 * k + 2]),
            )
            for k in range(n_peaks)
        ]
        fitted_peaks.sort(key=lambda pk: pk.omega_0_rad_s)
        return tuple(fitted_peaks)


class PsdSpectroscopyCalibrator:
    """Fits parametric DephasingPSDModel (1/f + OU + white) from Ramsey & Hahn echo,
    resolves discrete TLS Lorentzian peaks from CPMG-N harmonic comb spectroscopy,
    and fits ZZCrosstalkModel from spectator-conditional ZZ Ramsey traces.
    """

    def __init__(
        self,
        *,
        substrate: Optional[NodeSubstrateContext] = None,
        omega_ir_rad_s: float = 2.0 * math.pi * 1.0,
        comb_inverter: Optional[AlvarezSuterCombInverter] = None,
        force_pure_python: bool = False,
    ) -> None:
        self.substrate = substrate or probe_node_substrate()
        self.omega_ir_rad_s = omega_ir_rad_s
        self.force_pure_python = force_pure_python
        self.grid_cfg = SpectralGridConfig.for_substrate(self.substrate)
        self.comb_inverter = comb_inverter or AlvarezSuterCombInverter(
            substrate=self.substrate, force_pure_python=force_pure_python
        )

    def fit_single_qubit_psd(
        self,
        ramsey_trace: SpectroscopyTrace,
        echo_trace: SpectroscopyTrace,
        cpmg_comb: Optional[CpmgCombTrace] = None,
    ) -> Tuple[DephasingPSDModel, TraceFitDiagnostics, Optional[NonParametricPsdSpectrum]]:
        if ramsey_trace.qubit != echo_trace.qubit:
            raise CalibrationError(
                f"Qubit mismatch between Ramsey (q[{ramsey_trace.qubit}]) and Hahn echo (q[{echo_trace.qubit}])."
            )
        if cpmg_comb is not None and cpmg_comb.qubit != ramsey_trace.qubit:
            raise CalibrationError(
                f"Qubit mismatch between Ramsey (q[{ramsey_trace.qubit}]) and CPMG comb (q[{cpmg_comb.qubit}])."
            )

        oscillating_flag = (
            abs(ramsey_trace.detuning_rad_s) > 0.0
            or any(v < 0.15 for v in ramsey_trace.signal)
        )
        off_r, vis_r, g1_r, g2_r, w_r, ph_r, _ = fit_ramsey_or_echo_envelope(
            ramsey_trace, oscillating=oscillating_flag, force_pure_python=self.force_pure_python
        )
        off_e, vis_e, g1_e, g2_e, _, ph_e, _ = fit_ramsey_or_echo_envelope(
            echo_trace, oscillating=False, force_pure_python=self.force_pure_python
        )

        t2_star = _characteristic_1_over_e_time(g1_r, g2_r)
        t2_echo = _characteristic_1_over_e_time(g1_e, g2_e)

        t1_s = echo_trace.t1_s or ramsey_trace.t1_s
        gamma_t1 = (1.0 / (2.0 * t1_s)) if (t1_s is not None and t1_s > 0.0) else 0.0

        amp_1f_seed = max(
            (2.0 * math.pi * 200.0) ** 2,
            (math.pi / math.log(2.0)) * (g2_e ** 2) * 0.75,
        )
        s_white_seed = max(1e-10, 2.0 * max(0.0, min(g1_r, g1_e) - gamma_t1))
        tau_c_seed = max(2.0e-6, min(200.0e-6, 0.6 * t2_echo))
        excess_quad = max(0.0, g2_e ** 2 - (math.log(2.0) / math.pi) * amp_1f_seed)
        sigma_ou_seed = max(2.0 * math.pi * 200.0, math.sqrt(excess_quad) * 1.5)

        sgn_e = math.cos(ph_e)
        theta0 = [
            math.log(amp_1f_seed),
            math.log(sigma_ou_seed),
            math.log(tau_c_seed),
            math.log(s_white_seed),
            off_r,
            vis_r,
            w_r,
            ph_r,
            off_e,
            vis_e,
        ]
        bounds = [
            (math.log((2.0 * math.pi * 10.0) ** 2), math.log((2.0 * math.pi * 5.0e5) ** 2)),
            (math.log(2.0 * math.pi * 10.0), math.log(2.0 * math.pi * 2.5e5)),
            (math.log(0.2e-6), math.log(5.0e-3)),
            (math.log(1e-12), math.log(1e7)),
            (-1.2, 1.2),
            (0.02, 1.5),
            (-1e9, 1e9),
            (-math.pi, math.pi),
            (-1.2, 1.2),
            (0.02, 1.5),
        ]

        is_edge = "ALPHA" in self.substrate.node_id.upper() or getattr(self.substrate, "is_termux", False)
        lm_iters = 50 if is_edge else 90

        def _joint_residuals(p: Sequence[float]) -> List[float]:
            amp_1f = math.exp(p[0])
            sig_ou = math.exp(p[1])
            tau_c = math.exp(p[2])
            s_wh = math.exp(p[3])
            o_r, v_r, wr, phr, o_e, v_e = p[4], p[5], p[6], p[7], p[8], p[9]

            res_vec: List[float] = []
            for t, y_obs in zip(ramsey_trace.delays_s, ramsey_trace.signal):
                chi_r = _closed_form_chi_ramsey(
                    t, amp_1f, self.omega_ir_rad_s, sig_ou, tau_c, s_wh
                ) + gamma_t1 * t
                y_hat = o_r + v_r * math.exp(-chi_r) * math.cos(wr * t + phr)
                res_vec.append(y_hat - y_obs)

            for t, y_obs in zip(echo_trace.delays_s, echo_trace.signal):
                chi_e = _closed_form_chi_hahn_echo(
                    t, amp_1f, sig_ou, tau_c, s_wh
                ) + gamma_t1 * t
                y_hat = o_e + sgn_e * v_e * math.exp(-chi_e)
                res_vec.append(y_hat - y_obs)
            return res_vec

        opt, _ = levenberg_marquardt_fit(
            _joint_residuals, theta0, bounds, max_iter=lm_iters, force_pure_python=self.force_pure_python
        )

        psd_model = DephasingPSDModel(
            amplitude_1f=math.exp(opt[0]),
            alpha=1.0,
            omega_ir_rad_s=self.omega_ir_rad_s,
            sigma_ou_rad_s=math.exp(opt[1]),
            tau_c_s=math.exp(opt[2]),
            white_floor_rad2_s=math.exp(opt[3]),
        )

        final_res = _joint_residuals(opt)
        all_obs = list(ramsey_trace.signal) + list(echo_trace.signal)
        mean_obs = sum(all_obs) / float(len(all_obs))
        ss_res = sum(r * r for r in final_res)
        ss_tot = max(1e-15, sum((y - mean_obs) ** 2 for y in all_obs))
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        rmse = math.sqrt(ss_res / float(len(all_obs)))

        w2_r, h_r = _audit_trace_replicates(ramsey_trace)
        w2_e, h_e = _audit_trace_replicates(echo_trace)
        w2_samples = [w2_r, w2_e]
        h_samples = [h_r, h_e]

        comb_spectrum: Optional[NonParametricPsdSpectrum] = None
        if cpmg_comb is not None:
            psd_model, comb_spectrum = self.comb_inverter.invert_comb_spectrum(
                cpmg_comb, psd_model
            )
            w2_samples.append(comb_spectrum.mean_comb_w2)
            h_samples.append(comb_spectrum.mean_comb_entropy_bits)

        diagnostics = TraceFitDiagnostics(
            r_squared=r2,
            rmse=rmse,
            fitted_t2_star_s=t2_star,
            fitted_t2_echo_s=t2_echo,
            fitted_detuning_rad_s=opt[6],
            mean_replicate_w2=sum(w2_samples) / float(len(w2_samples)),
            mean_shannon_entropy_bits=sum(h_samples) / float(len(h_samples)),
            num_tls_peaks_resolved=len(psd_model.tls_peaks),
            comb_r_squared=(comb_spectrum.comb_reconstruction_r2 if comb_spectrum else None),
        )
        return psd_model, diagnostics, comb_spectrum

    def fit_zz_crosstalk_edge(
        self,
        zz_trace: ConditionalZZRamseyTrace,
        *,
        baseline_target_psd: Optional[DephasingPSDModel] = None,
    ) -> Tuple[Tuple[int, int], float, float]:
        _, _, _, g2_0, w0, _, _ = fit_ramsey_or_echo_envelope(
            zz_trace.trace_spectator_0, oscillating=True, force_pure_python=self.force_pure_python
        )
        _, _, _, g2_1, w1, _, _ = fit_ramsey_or_echo_envelope(
            zz_trace.trace_spectator_1, oscillating=True, force_pure_python=self.force_pure_python
        )

        has_signed = (
            zz_trace.trace_spectator_0.quadrature_y is not None
            and zz_trace.trace_spectator_1.quadrature_y is not None
        )
        detuning_hint = abs(zz_trace.trace_spectator_0.detuning_rad_s)

        if has_signed:
            j_static = 0.25 * (w0 - w1)
        elif detuning_hint > 0.0 and abs(0.5 * (abs(w0) + abs(w1)) - detuning_hint) < 0.45 * detuning_hint:
            j_static = 0.25 * abs(abs(w0) - abs(w1))
        else:
            diff_est = 0.25 * abs(abs(w0) - abs(w1))
            sym_est = 0.25 * (abs(w0) + abs(w1))
            j_static = diff_est if diff_est > 0.15 * sym_est else sym_est

        mean_g2_sq = 0.5 * (g2_0 * g2_0 + g2_1 * g2_1)
        ref_tau = max(1e-7, 0.5 * max(zz_trace.trace_spectator_0.delays_s))
        log_factor = max(
            0.5, math.log(1.0 / max(1e-9, self.omega_ir_rad_s * ref_tau)) + 1.5 - EULER_GAMMA
        )
        base_g2_sq = 0.0
        if baseline_target_psd is not None:
            base_g2_sq = (baseline_target_psd.amplitude_1f / math.pi) * log_factor
        excess_g2_sq = max((2.0 * math.pi * 250.0) ** 2 / math.pi, mean_g2_sq - base_g2_sq)
        amp_zz_1f = (math.pi / log_factor) * excess_g2_sq
        return zz_trace.edge, j_static, amp_zz_1f

    def calibrate(
        self,
        qubit_traces: Mapping[int, Tuple[SpectroscopyTrace, SpectroscopyTrace]],
        zz_traces: Sequence[ConditionalZZRamseyTrace] = (),
        cpmg_combs: Optional[Mapping[int, CpmgCombTrace]] = None,
    ) -> CalibrationBundle:
        if not qubit_traces:
            raise CalibrationError("qubit_traces must contain at least one (ramsey, echo) pair.")

        t0 = time.monotonic()
        per_qubit_psd: Dict[int, DephasingPSDModel] = {}
        diagnostics: Dict[int, TraceFitDiagnostics] = {}
        cpmg_spectra: Dict[int, NonParametricPsdSpectrum] = {}

        for q, (ram_tr, echo_tr) in sorted(qubit_traces.items()):
            comb_q = cpmg_combs.get(q) if cpmg_combs else None
            psd_q, diag_q, spec_q = self.fit_single_qubit_psd(ram_tr, echo_tr, cpmg_comb=comb_q)
            per_qubit_psd[q] = psd_q
            diagnostics[q] = diag_q
            if spec_q is not None:
                cpmg_spectra[q] = spec_q

        n_q = float(len(per_qubit_psd))
        agg_amp_1f = sum(m.amplitude_1f for m in per_qubit_psd.values()) / n_q
        agg_sig_ou = sum(m.sigma_ou_rad_s for m in per_qubit_psd.values()) / n_q
        agg_tau_c = math.exp(sum(math.log(m.tau_c_s) for m in per_qubit_psd.values()) / n_q)
        agg_white = sum(m.white_floor_rad2_s for m in per_qubit_psd.values()) / n_q

        merged_tls: List[TlsLorentzianPeak] = []
        for m in per_qubit_psd.values():
            for pk in m.tls_peaks:
                if not any(abs(pk.omega_0_rad_s - ex.omega_0_rad_s) < 0.08 * ex.omega_0_rad_s for ex in merged_tls):
                    merged_tls.append(pk)
        merged_tls.sort(key=lambda pk: pk.omega_0_rad_s)

        aggregate_psd = DephasingPSDModel(
            amplitude_1f=agg_amp_1f,
            alpha=1.0,
            omega_ir_rad_s=self.omega_ir_rad_s,
            sigma_ou_rad_s=agg_sig_ou,
            tau_c_s=agg_tau_c,
            white_floor_rad2_s=agg_white,
            tls_peaks=tuple(merged_tls),
        )

        edge_j_rad_s: Dict[Tuple[int, int], float] = {}
        edge_j_hz: Dict[Tuple[int, int], float] = {}
        amp_zz_samples: List[float] = []
        for zz_tr in zz_traces:
            base_psd = per_qubit_psd.get(zz_tr.target_qubit)
            edge, j_rad, amp_zz = self.fit_zz_crosstalk_edge(zz_tr, baseline_target_psd=base_psd)
            edge_j_rad_s[edge] = j_rad
            edge_j_hz[edge] = j_rad / (2.0 * math.pi)
            amp_zz_samples.append(amp_zz)

        default_j = (
            sum(abs(v) for v in edge_j_rad_s.values()) / float(len(edge_j_rad_s))
            if edge_j_rad_s
            else (2.0 * math.pi * 35.0e3)
        )
        default_amp_zz = (
            sum(amp_zz_samples) / float(len(amp_zz_samples))
            if amp_zz_samples
            else (2.0 * math.pi * 3.5e3) ** 2
        )
        zz_model = ZZCrosstalkModel(
            default_j_static_rad_s=default_j,
            edge_j_static_rad_s=edge_j_rad_s,
            amplitude_zz_1f=default_amp_zz,
            alpha_zz=1.0,
            omega_ir_rad_s=self.omega_ir_rad_s,
        )
        return CalibrationBundle(
            substrate=self.substrate,
            dephasing_psd=aggregate_psd,
            zz_model=zz_model,
            per_qubit_psd=per_qubit_psd,
            qubit_diagnostics=diagnostics,
            edge_j_static_hz=edge_j_hz,
            cpmg_spectra=cpmg_spectra,
            calibration_elapsed_s=max(1e-6, time.monotonic() - t0),
        )


def _ticks_to_dna_duration_literal(ticks: int, dt_exact_s: Fraction) -> str:
    """Render an exact `ticks * dt` duration as a canonical `ns` literal accepted by `parser.py`."""
    return format_exact_ns_qasm(Fraction(ticks) * dt_exact_s)


def build_cpmg_comb_circuits(
    qubit: int,
    schedule_specs: Sequence[Tuple[int, int]],
    *,
    echo_axis: str = "Y",
    dt_seconds: float = 0.25e-9,
    dt_alignment: int = 16,
) -> List[Circuit]:
    """Compiles even-N CPMG-N harmonic comb circuits through canonical ``parse -> check -> lower``
    so every probe satisfies ``sema.py`` DD echo parity (zero warnings) and 16dt alignment.
    """
    axis = echo_axis.upper()
    if axis not in ("X", "Y"):
        raise CalibrationError(f"CPMG echo_axis must be 'X' or 'Y'; got {echo_axis!r}")

    dt_exact = coerce_exact_seconds(dt_seconds)
    circuits: List[Circuit] = []
    for idx, (num_pulses, raw_half_dt) in enumerate(schedule_specs):
        if num_pulses < 2 or (num_pulses % 2) != 0:
            raise CalibrationError(f"CPMG-N schedule requires even num_pulses >= 2; got {num_pulses}")
        half_dt = max(dt_alignment, int(round(raw_half_dt / dt_alignment)) * dt_alignment)
        full_dt = 2 * half_dt
        half_lit = _ticks_to_dna_duration_literal(half_dt, dt_exact)
        full_lit = _ticks_to_dna_duration_literal(full_dt, dt_exact)

        dd_lines: List[str] = [f"wait({half_lit}) q0;", f"echo({axis}) q0;"]
        for _ in range(num_pulses - 1):
            dd_lines.append(f"wait({full_lit}) q0;")
            dd_lines.append(f"echo({axis}) q0;")
        dd_lines.append(f"wait({half_lit}) q0;")
        dd_body = "\n                ".join(dd_lines)

        src = f"""
        lang dna 0.5;
        organism CalCPMG_q{qubit}_N{num_pulses}_{half_dt}dt_{idx} {{
            gene cpmg_comb() on q0 {{
                helix q0;
                barrier q0;
                {dd_body}
                barrier q0;
                helix q0;
                cleave q0 -> c0;
            }}
            genome {{ cpmg_comb() @ [{qubit}]; }}
        }}
        """
        org = parse(src)
        diag = check(org)
        if not diag.ok() or diag.warnings:
            raise SemaError(f"CPMG comb circuit failed sema/parity: errors={diag.errors}, warnings={diag.warnings}")
        circuits.append(lower(org))
    return circuits


def build_spectroscopy_circuits(
    qubit: int,
    delays_dt: Sequence[int],
    *,
    detuning_rad_per_dt: float = 0.0,
    spectator_qubit: Optional[int] = None,
    spectator_state: int = 0,
    mode: str = "ramsey",
    dt_seconds: float = 0.25e-9,
    dt_alignment: int = 16,
) -> List[Circuit]:
    """Compiles Ramsey, Hahn-echo, and conditional ZZ-Ramsey circuits via canonical ``parse -> lower``."""
    dt_exact = coerce_exact_seconds(dt_seconds)
    circuits: List[Circuit] = []

    for idx, raw_dt in enumerate(delays_dt):
        aligned_dt = max(dt_alignment, int(round(raw_dt / dt_alignment)) * dt_alignment)
        phase = detuning_rad_per_dt * float(aligned_dt)

        if mode == "ramsey":
            dur_lit = _ticks_to_dna_duration_literal(aligned_dt, dt_exact)
            src = f"""
            lang dna 0.5;
            organism CalRamsey_q{qubit}_{idx} {{
                gene ramsey(phi_det: angle, tau: duration) on q0 {{
                    helix q0;
                    wait(tau) q0;
                    twist(phi_det) q0;
                    helix q0;
                    cleave q0 -> c0;
                }}
                genome {{ ramsey({phase:.10f}, {dur_lit}) @ [{qubit}]; }}
            }}
            """
        elif mode == "hahn_echo":
            half_dt = max(dt_alignment, int(round((0.5 * aligned_dt) / dt_alignment)) * dt_alignment)
            half_lit = _ticks_to_dna_duration_literal(half_dt, dt_exact)
            src = f"""
            lang dna 0.5;
            organism CalHahn_q{qubit}_{idx} {{
                gene hahn(tau_half: duration) on q0 {{
                    helix q0;
                    wait(tau_half) q0;
                    barrier q0;
                    rx(pi()) q0;
                    barrier q0;
                    wait(tau_half) q0;
                    helix q0;
                    cleave q0 -> c0;
                }}
                genome {{ hahn({half_lit}) @ [{qubit}]; }}
            }}
            """
        elif mode == "zz_ramsey":
            if spectator_qubit is None:
                raise CalibrationError("spectator_qubit is required for mode='zz_ramsey'.")
            dur_lit = _ticks_to_dna_duration_literal(aligned_dt, dt_exact)
            prep_spec = "x q1;" if spectator_state == 1 else "rz(0.0) q1;"
            reset_spec = "x q1;" if spectator_state == 1 else "rz(0.0) q1;"
            src = f"""
            lang dna 0.5;
            organism CalZZ_q{qubit}_s{spectator_qubit}_{spectator_state}_{idx} {{
                gene zz_ram(phi_det: angle, tau: duration) on q0, q1 {{
                    {prep_spec}
                    helix q0;
                    barrier q0, q1;
                    wait(tau) q0, q1;
                    barrier q0, q1;
                    twist(phi_det) q0;
                    helix q0;
                    {reset_spec}
                    cleave q0 -> c0;
                    cleave q1 -> c1;
                }}
                genome {{ zz_ram({phase:.10f}, {dur_lit}) @ [{qubit}, {spectator_qubit}]; }}
            }}
            """
        else:
            raise CalibrationError(f"Unsupported spectroscopy mode: {mode!r}")

        circuits.append(lower(parse(src)))
    return circuits
