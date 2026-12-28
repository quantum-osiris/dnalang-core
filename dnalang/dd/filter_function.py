"""Analytical toggling-frame filter-function evaluator and wire-heterogeneous DD pre-scorer.

Bound directly to canonical ``dnalang.qc_ir.Circuit`` timing and gate schedules with
100% SciPy-free pure-Python evaluation and an optional lazy NumPy fast-path (never
imported eagerly at module load time so ``dnalang`` lightweight core imports stay
zero-third-party on Termux ARM64).

Filter-function convention:
    y_tilde(omega) = int_0^T s(t) exp(i * omega * t) dt
    F(omega)       = 0.5 * |omega * y_tilde(omega)|^2
For a single Hahn echo on [0, tau] (pi-pulse at tau/2):
    F_Hahn(omega * tau) = 8 * sin^4(omega * tau / 4)
Dephasing exponent:
    chi = int_0^inf (d_omega / pi) * S_phi(omega) * F(omega) / omega^2
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..qc_ir import Circuit, Op
from ..substrate import NodeSubstrateContext, probe_node_substrate
from ..timing import coerce_exact_seconds, resolve_delay_ticks


def _optional_numpy(*, force_pure_python: bool = False) -> Any:
    """Lazy optional NumPy accessor; returns None when unavailable or disabled."""
    if force_pure_python:
        return None
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError:
        return None


@dataclass(frozen=True)
class CouplingTopology:
    """Undirected physical coupling graph for ZZ crosstalk evaluation."""

    edges: Tuple[Tuple[int, int], ...]

    @classmethod
    def from_edges(cls, edges: Iterable[Tuple[int, int]]) -> "CouplingTopology":
        norm: Set[Tuple[int, int]] = set()
        for u, v in edges:
            if u != v:
                norm.add((min(int(u), int(v)), max(int(u), int(v))))
        return cls(edges=tuple(sorted(norm)))

    @classmethod
    def linear_chain(cls, n_qubits: int) -> "CouplingTopology":
        return cls.from_edges((i, i + 1) for i in range(max(0, n_qubits - 1)))

    @property
    def undirected_edges(self) -> Tuple[Tuple[int, int], ...]:
        return self.edges


@dataclass(frozen=True)
class SpectralGridConfig:
    """Hardware-aware quadrature grid respecting OSIRIS dual-substrate horizons."""

    substrate: NodeSubstrateContext
    num_freq_points: int
    omega_min_rad_s: float
    omega_max_rad_s: float
    dt_seconds: float = 2.222222222222222e-10  # 2/9 ns (4.5 GHz Heron/Eagle dt)
    finite_pi_pulse_dt: int = 0                # 0 = ideal instantaneous; >0 = finite echo width
    quantize_policy: str = "quantize"          # "quantize" | "exact"

    @classmethod
    def for_substrate(
        cls,
        substrate: Optional[NodeSubstrateContext] = None,
        *,
        dt_seconds: float = 2.222222222222222e-10,
        finite_pi_pulse_dt: int = 0,
        quantize_policy: str = "quantize",
    ) -> "SpectralGridConfig":
        ctx = substrate or probe_node_substrate()
        if "ALPHA" in ctx.node_id.upper() or getattr(ctx, "is_termux", False):
            return cls(
                substrate=ctx,
                num_freq_points=192,
                omega_min_rad_s=2.0 * math.pi * 1.0e2,
                omega_max_rad_s=2.0 * math.pi * 2.0e8,
                dt_seconds=dt_seconds,
                finite_pi_pulse_dt=finite_pi_pulse_dt,
                quantize_policy=quantize_policy,
            )
        return cls(
            substrate=ctx,
            num_freq_points=512,
            omega_min_rad_s=2.0 * math.pi * 1.0e1,
            omega_max_rad_s=2.0 * math.pi * 5.0e8,
            dt_seconds=dt_seconds,
            finite_pi_pulse_dt=finite_pi_pulse_dt,
            quantize_policy=quantize_policy,
        )

    def log_omega_grid(self) -> List[float]:
        log_min = math.log(self.omega_min_rad_s)
        log_max = math.log(self.omega_max_rad_s)
        if self.num_freq_points <= 1:
            return [self.omega_min_rad_s]
        step = (log_max - log_min) / float(self.num_freq_points - 1)
        return [math.exp(log_min + k * step) for k in range(self.num_freq_points)]


@dataclass(frozen=True)
class TlsLorentzianPeak:
    """Discrete coherent/telegraphic TLS fluctuator resonance in S_phi(omega)."""

    omega_0_rad_s: float
    coupling_g_rad_s: float
    linewidth_gamma_rad_s: float

    def evaluate_point(self, omega: float) -> float:
        num = 2.0 * (self.coupling_g_rad_s ** 2) * self.linewidth_gamma_rad_s
        g2 = self.linewidth_gamma_rad_s ** 2
        d_minus = g2 + (omega - self.omega_0_rad_s) ** 2
        d_plus = g2 + (omega + self.omega_0_rad_s) ** 2
        return num / d_minus + num / d_plus


@dataclass(frozen=True)
class DephasingPSDModel:
    """One-sided longitudinal dephasing PSD S_phi(omega) [rad^2/s]:
    1/f^alpha + Ornstein-Uhlenbeck + white floor + discrete TLS Lorentzian peaks.
    """

    amplitude_1f: float = (2.0 * math.pi * 12.0e3) ** 2
    alpha: float = 1.0
    omega_ir_rad_s: float = 2.0 * math.pi * 1.0
    sigma_ou_rad_s: float = 2.0 * math.pi * 4.0e3
    tau_c_s: float = 25.0e-6
    white_floor_rad2_s: float = 2.0e-9
    tls_peaks: Tuple[TlsLorentzianPeak, ...] = field(default_factory=tuple)

    def evaluate_background(self, omega: float) -> float:
        term_1f = self.amplitude_1f / (omega ** self.alpha + self.omega_ir_rad_s ** self.alpha)
        wt = omega * self.tau_c_s
        term_ou = (2.0 * (self.sigma_ou_rad_s ** 2) * self.tau_c_s) / (1.0 + wt * wt)
        return term_1f + term_ou + self.white_floor_rad2_s

    def evaluate_point(self, omega: float) -> float:
        base = self.evaluate_background(omega)
        if not self.tls_peaks:
            return base
        return base + sum(pk.evaluate_point(omega) for pk in self.tls_peaks)


@dataclass(frozen=True)
class ZZCrosstalkModel:
    """Static + fluctuating parasitic ZZ coupling on coupled transmon edges."""

    default_j_static_rad_s: float = 2.0 * math.pi * 35.0e3
    edge_j_static_rad_s: Mapping[Tuple[int, int], float] = field(default_factory=dict)
    amplitude_zz_1f: float = (2.0 * math.pi * 3.5e3) ** 2
    alpha_zz: float = 1.0
    omega_ir_rad_s: float = 2.0 * math.pi * 1.0

    def j_static_for_edge(self, q0: int, q1: int) -> float:
        edge = (min(q0, q1), max(q0, q1))
        return self.edge_j_static_rad_s.get(edge, self.default_j_static_rad_s)

    def evaluate_dynamic_psd(self, omega: float) -> float:
        return self.amplitude_zz_1f / (omega ** self.alpha_zz + self.omega_ir_rad_s ** self.alpha_zz)


@dataclass(frozen=True)
class PiecewiseSwitchingProfile:
    """Piecewise-constant switching function s(t) in {+1, -1} on [0, T]."""

    knots_s: Tuple[float, ...]
    signs: Tuple[int, ...]

    @property
    def duration_s(self) -> float:
        return self.knots_s[-1] if self.knots_s else 0.0

    def dc_average(self) -> float:
        total_t = self.duration_s
        if total_t <= 0.0:
            return 0.0
        return abs(self.signed_integral_s()) / total_t

    def signed_integral_s(self) -> float:
        return sum(
            s * (self.knots_s[k + 1] - self.knots_s[k])
            for k, s in enumerate(self.signs)
        )


@dataclass(frozen=True)
class DDWindowSegment:
    """Contiguous multi-qubit DD idle segment extracted from canonical ``Circuit``."""

    window_index: int
    duration_dt: int
    duration_s: float
    qubit_profiles: Dict[int, PiecewiseSwitchingProfile]
    zz_edge_profiles: Dict[Tuple[int, int], PiecewiseSwitchingProfile]
    echo_counts_per_qubit: Dict[int, int] = field(default_factory=dict)


def _is_pi_inversion_op(op: Op) -> bool:
    name = op.name.lower()
    if name in ("x", "y"):
        return True
    if name in ("rx", "ry") and op.params:
        ratio = abs(float(op.params[0])) / math.pi
        nearest_odd = 2 * round((ratio - 1.0) / 2.0) + 1
        return abs(ratio - nearest_odd) < 1e-6
    return False


def _is_window_boundary_op(op: Op) -> bool:
    name = op.name.lower()
    if name in ("h", "sx", "cx", "cz", "swap", "rzz", "measure"):
        return True
    if name in ("rx", "ry") and not _is_pi_inversion_op(op):
        return True
    return False


def _compress_intervals(intervals: Sequence[Tuple[float, float, int]]) -> PiecewiseSwitchingProfile:
    merged: List[Tuple[float, float, int]] = []
    for t0, t1, sgn in intervals:
        if (t1 - t0) <= 1e-18:
            continue
        if merged and merged[-1][2] == sgn and abs(merged[-1][1] - t0) <= 1e-15:
            prev_t0, _, _ = merged[-1]
            merged[-1] = (prev_t0, t1, sgn)
        else:
            merged.append((t0, t1, sgn))

    if not merged:
        return PiecewiseSwitchingProfile(knots_s=(0.0,), signs=())

    knots = [merged[0][0]] + [seg[1] for seg in merged]
    signs = [seg[2] for seg in merged]
    return PiecewiseSwitchingProfile(knots_s=tuple(knots), signs=tuple(signs))


def build_cpmg_switching_profile(num_pulses: int, total_duration_s: float) -> PiecewiseSwitchingProfile:
    """Constructs the exact toggling-frame switching profile s_N(t) on [0, T] for
    a CPMG-N sequence (N >= 1; N=1 is Hahn echo) with pi-pulses at t_j = ((2j - 1)/(2N)) * T.
    """
    if num_pulses < 1:
        raise ValueError(f"CPMG-N switching profile requires num_pulses >= 1, got {num_pulses}")
    if total_duration_s <= 0.0:
        raise ValueError(f"total_duration_s must be positive, got {total_duration_s}")

    knots: List[float] = [0.0]
    signs: List[int] = []
    cur_sign = 1
    for j in range(1, num_pulses + 1):
        t_pulse = (float(2 * j - 1) / float(2 * num_pulses)) * total_duration_s
        knots.append(t_pulse)
        signs.append(cur_sign)
        cur_sign = -cur_sign
    knots.append(total_duration_s)
    signs.append(cur_sign)
    return PiecewiseSwitchingProfile(knots_s=tuple(knots), signs=tuple(signs))


def multiply_switching_profiles(
    prof_a: PiecewiseSwitchingProfile,
    prof_b: PiecewiseSwitchingProfile,
) -> PiecewiseSwitchingProfile:
    total_t = min(prof_a.duration_s, prof_b.duration_s)
    if total_t <= 0.0 or not prof_a.signs or not prof_b.signs:
        return PiecewiseSwitchingProfile(knots_s=(0.0,), signs=())

    raw_knots = sorted(set(prof_a.knots_s).union(prof_b.knots_s))
    clipped = [t for t in raw_knots if 0.0 <= t <= total_t + 1e-15]

    ia, ib = 0, 0
    joint_intervals: List[Tuple[float, float, int]] = []
    for k in range(len(clipped) - 1):
        t0, t1 = clipped[k], clipped[k + 1]
        if (t1 - t0) <= 1e-18:
            continue
        mid = 0.5 * (t0 + t1)
        while ia + 1 < len(prof_a.signs) and prof_a.knots_s[ia + 1] <= mid:
            ia += 1
        while ib + 1 < len(prof_b.signs) and prof_b.knots_s[ib + 1] <= mid:
            ib += 1
        joint_intervals.append((t0, t1, prof_a.signs[ia] * prof_b.signs[ib]))

    return _compress_intervals(joint_intervals)


def _active_qubits_of(circuit: Circuit) -> List[int]:
    used = sorted({q for op in circuit.ops for q in op.qubits})
    if used:
        return used
    return list(range(circuit.n_qubits))


def _delay_ticks_of(op: Op, dt_exact: Fraction, policy: str) -> int:
    exact_d = op.duration_exact_s if op.duration_exact_s is not None else coerce_exact_seconds(op.duration_s or 0.0)
    rec = resolve_delay_ticks(exact_d, dt=dt_exact, policy=policy)
    return int(rec.ticks)


def extract_dd_windows(
    circuit: Circuit,
    *,
    coupling: Optional[CouplingTopology] = None,
    grid_cfg: Optional[SpectralGridConfig] = None,
) -> List[DDWindowSegment]:
    """Segments a canonical ``dnalang.qc_ir.Circuit`` into contiguous DD idle windows,
    extracting single-qubit s_i(t), coupled-edge s_ij^(ZZ)(t), and per-wire echo counts.
    """
    cfg = grid_cfg or SpectralGridConfig.for_substrate()
    dt_exact = coerce_exact_seconds(cfg.dt_seconds)
    active_qubits = _active_qubits_of(circuit)
    if not active_qubits:
        return []

    if coupling is not None:
        active_set = set(active_qubits)
        coupled_edges = sorted(
            (u, v) for (u, v) in coupling.undirected_edges if u in active_set and v in active_set
        )
    else:
        coupled_edges = [
            (active_qubits[i], active_qubits[j])
            for i in range(len(active_qubits))
            for j in range(i + 1, len(active_qubits))
        ]

    windows: List[DDWindowSegment] = []
    wire_time_dt: Dict[int, int] = {q: 0 for q in active_qubits}
    wire_sign: Dict[int, int] = {q: 1 for q in active_qubits}
    wire_intervals_dt: Dict[int, List[Tuple[int, int, int]]] = {q: [] for q in active_qubits}
    wire_echo_counts: Dict[int, int] = {q: 0 for q in active_qubits}
    wire_in_dd: Dict[int, bool] = {q: False for q in active_qubits}
    completed_wire_windows: Dict[int, List[Tuple[int, List[Tuple[int, int, int]], int]]] = {
        q: [] for q in active_qubits
    }

    def _flush_wires(targets: Iterable[int]) -> None:
        for q in targets:
            if q not in wire_in_dd or not wire_in_dd[q]:
                continue
            dur_q = wire_time_dt[q]
            if dur_q > 0 or wire_echo_counts[q] > 0:
                completed_wire_windows[q].append(
                    (dur_q, list(wire_intervals_dt[q]), wire_echo_counts[q])
                )
            wire_time_dt[q] = 0
            wire_sign[q] = 1
            wire_intervals_dt[q] = []
            wire_echo_counts[q] = 0
            wire_in_dd[q] = False

    for op in circuit.ops:
        name = op.name.lower()
        if name == "delay":
            dur = _delay_ticks_of(op, dt_exact, cfg.quantize_policy)
            for q in op.qubits:
                wire_in_dd[q] = True
                t0 = wire_time_dt[q]
                wire_intervals_dt[q].append((t0, t0 + dur, wire_sign[q]))
                wire_time_dt[q] = t0 + dur

        elif _is_pi_inversion_op(op):
            q = op.qubits[0]
            wire_in_dd[q] = True
            wire_echo_counts[q] = wire_echo_counts.get(q, 0) + 1
            if cfg.finite_pi_pulse_dt > 0:
                half = cfg.finite_pi_pulse_dt // 2
                rem = cfg.finite_pi_pulse_dt - half
                t0 = wire_time_dt[q]
                if half > 0:
                    wire_intervals_dt[q].append((t0, t0 + half, wire_sign[q]))
                wire_sign[q] = -wire_sign[q]
                if rem > 0:
                    wire_intervals_dt[q].append((t0 + half, t0 + half + rem, wire_sign[q]))
                wire_time_dt[q] = t0 + cfg.finite_pi_pulse_dt
            else:
                wire_sign[q] = -wire_sign[q]

        elif name == "barrier":
            # Align wires that are currently at the same open window index without
            # resetting toggling-frame phase accumulation.
            target_qs = [q for q in op.qubits if wire_in_dd.get(q, False)]
            if len(target_qs) > 1:
                idx_set = {len(completed_wire_windows[q]) for q in target_qs}
                if len(idx_set) == 1:
                    sync_dt = max(wire_time_dt[q] for q in target_qs)
                    for q in target_qs:
                        if wire_time_dt[q] < sync_dt:
                            wire_intervals_dt[q].append((wire_time_dt[q], sync_dt, wire_sign[q]))
                            wire_time_dt[q] = sync_dt

        elif name in ("z", "rz", "s", "t"):
            continue

        elif _is_window_boundary_op(op):
            _flush_wires(op.qubits)

    _flush_wires(active_qubits)

    num_windows = max((len(v) for v in completed_wire_windows.values()), default=0)
    for w_idx in range(num_windows):
        max_dt = max(
            (
                completed_wire_windows[q][w_idx][0]
                for q in active_qubits
                if w_idx < len(completed_wire_windows[q])
            ),
            default=0,
        )
        if max_dt <= 0:
            continue

        qubit_profiles: Dict[int, PiecewiseSwitchingProfile] = {}
        echo_counts_win: Dict[int, int] = {}
        for q in active_qubits:
            if w_idx < len(completed_wire_windows[q]):
                dur_q, segs_q, echoes_q = completed_wire_windows[q][w_idx]
                q_segs = list(segs_q)
                final_sgn = q_segs[-1][2] if q_segs else (1 if echoes_q % 2 == 0 else -1)
                if dur_q < max_dt:
                    q_segs.append((dur_q, max_dt, final_sgn))
                echo_counts_win[q] = echoes_q
            else:
                q_segs = [(0, max_dt, 1)]
                echo_counts_win[q] = 0
            scaled_segs = [
                (t0 * cfg.dt_seconds, t1 * cfg.dt_seconds, sgn)
                for (t0, t1, sgn) in q_segs
            ]
            qubit_profiles[q] = _compress_intervals(scaled_segs)

        zz_profiles: Dict[Tuple[int, int], PiecewiseSwitchingProfile] = {}
        for u, v in coupled_edges:
            zz_profiles[(u, v)] = multiply_switching_profiles(
                qubit_profiles[u], qubit_profiles[v]
            )

        windows.append(
            DDWindowSegment(
                window_index=len(windows),
                duration_dt=max_dt,
                duration_s=max_dt * cfg.dt_seconds,
                qubit_profiles=qubit_profiles,
                zz_edge_profiles=zz_profiles,
                echo_counts_per_qubit=echo_counts_win,
            )
        )
    return windows


def evaluate_filter_function(
    profile: PiecewiseSwitchingProfile,
    omega_rad_s: Sequence[float],
    *,
    force_pure_python: bool = False,
) -> List[float]:
    """Computes exact analytical filter function F(omega) = 0.5 * |omega * y_tilde(omega)|^2."""
    if not profile.signs or not omega_rad_s:
        return [0.0 for _ in omega_rad_s]

    np = _optional_numpy(force_pure_python=force_pure_python)
    if np is not None:
        w = np.asarray(omega_rad_s, dtype=np.float64)[:, None]
        knots = np.asarray(profile.knots_s, dtype=np.float64)[None, :]
        signs = np.asarray(profile.signs, dtype=np.float64)[None, :]
        phases = np.exp(1j * w * knots)
        diffs = phases[:, 1:] - phases[:, :-1]
        y_tilde = np.sum(signs * diffs, axis=1)
        f_vals = 0.5 * (np.real(y_tilde) ** 2 + np.imag(y_tilde) ** 2)
        return [float(x) for x in f_vals.tolist()]

    knots_py = profile.knots_s
    signs_py = profile.signs
    out: List[float] = []
    for w in omega_rad_s:
        re_sum = 0.0
        im_sum = 0.0
        c_prev = math.cos(w * knots_py[0])
        s_prev = math.sin(w * knots_py[0])
        for k, sgn in enumerate(signs_py):
            c_nxt = math.cos(w * knots_py[k + 1])
            s_nxt = math.sin(w * knots_py[k + 1])
            re_sum += sgn * (c_nxt - c_prev)
            im_sum += sgn * (s_nxt - s_prev)
            c_prev, s_prev = c_nxt, s_nxt
        out.append(0.5 * (re_sum * re_sum + im_sum * im_sum))
    return out


def _log_grid_dephasing_integral(
    omega_grid: Sequence[float],
    psd_values: Sequence[float],
    f_values: Sequence[float],
    *,
    force_pure_python: bool = False,
) -> float:
    if len(omega_grid) < 2:
        return 0.0

    np = _optional_numpy(force_pure_python=force_pure_python)
    if np is not None:
        w = np.asarray(omega_grid, dtype=np.float64)
        s = np.asarray(psd_values, dtype=np.float64)
        f = np.asarray(f_values, dtype=np.float64)
        integrand = s * (f / w)
        du = np.diff(np.log(w))
        integral = float(np.sum(0.5 * (integrand[:-1] + integrand[1:]) * du))
        return max(0.0, integral / math.pi)

    total = 0.0
    for k in range(len(omega_grid) - 1):
        w0, w1 = omega_grid[k], omega_grid[k + 1]
        du = math.log(w1 / w0)
        g0 = psd_values[k] * (f_values[k] / w0)
        g1 = psd_values[k + 1] * (f_values[k + 1] / w1)
        total += 0.5 * (g0 + g1) * du
    return max(0.0, total / math.pi)


@dataclass(frozen=True)
class FilterFunctionScoreReport:
    circuit_name: str
    circuit_sha256: str
    substrate_node: str
    num_dd_windows: int
    total_dd_duration_s: float
    chi_1f_per_qubit: Dict[int, float]
    chi_free_per_qubit: Dict[int, float]
    coherence_per_qubit: Dict[int, float]
    extension_per_qubit: Dict[int, float]
    echo_pulses_per_qubit: Dict[int, int]
    tls_peaks_per_qubit: Dict[int, int]
    chi_zz_per_edge: Dict[Tuple[int, int], float]
    dc_1f_leakage_per_qubit: Dict[int, float]
    dc_zz_leakage_per_edge: Dict[Tuple[int, int], float]
    chi_1f_total: float
    chi_zz_total: float
    chi_free_total: float
    coherence_retention: float
    worst_qubit: Optional[int]
    worst_qubit_coherence: float
    coherence_extension_factor: float
    predicted_w2_surrogate: float
    predicted_entropy_retention: float
    composite_pre_score: float


class AnalyticalFilterScorer:
    """Evaluates analytical 1/f + OU + discrete TLS and ZZ crosstalk filter functions
    directly on canonical ``dnalang.qc_ir.Circuit`` instances.
    """

    def __init__(
        self,
        *,
        dephasing_psd: Optional[DephasingPSDModel] = None,
        per_qubit_psd: Optional[Mapping[int, DephasingPSDModel]] = None,
        per_qubit_echo_error: Optional[Mapping[int, float]] = None,
        default_echo_error: float = 0.0025,
        zz_model: Optional[ZZCrosstalkModel] = None,
        grid_cfg: Optional[SpectralGridConfig] = None,
        coupling: Optional[CouplingTopology] = None,
        bottleneck_weight: float = 0.25,
        force_pure_python: bool = False,
    ) -> None:
        self.dephasing_psd = dephasing_psd or DephasingPSDModel()
        self.per_qubit_psd: Dict[int, DephasingPSDModel] = (
            dict(per_qubit_psd) if per_qubit_psd is not None else {}
        )
        self.per_qubit_echo_error: Dict[int, float] = (
            dict(per_qubit_echo_error) if per_qubit_echo_error is not None else {}
        )
        self.default_echo_error = max(0.0, default_echo_error)
        self.zz_model = zz_model or ZZCrosstalkModel()
        self.grid_cfg = grid_cfg or SpectralGridConfig.for_substrate()
        self.coupling = coupling
        self.bottleneck_weight = max(0.0, min(0.60, bottleneck_weight))
        self.force_pure_python = force_pure_python

        self._omega_grid = self.grid_cfg.log_omega_grid()
        self._default_psd_vec = [self.dephasing_psd.evaluate_point(w) for w in self._omega_grid]
        self._per_qubit_psd_vecs: Dict[int, List[float]] = {
            q: [model.evaluate_point(w) for w in self._omega_grid]
            for q, model in self.per_qubit_psd.items()
        }
        self._psd_zz_vec = [self.zz_model.evaluate_dynamic_psd(w) for w in self._omega_grid]

    @property
    def omega_grid(self) -> Tuple[float, ...]:
        return tuple(self._omega_grid)

    def psd_model_for_qubit(self, qubit: int) -> DephasingPSDModel:
        return self.per_qubit_psd.get(qubit, self.dephasing_psd)

    def psd_vector_for_qubit(self, qubit: int) -> Sequence[float]:
        return self._per_qubit_psd_vecs.get(qubit, self._default_psd_vec)

    def _effective_echo_penalty(
        self,
        echo_counts: Mapping[int, int],
        chi_free_per_qubit: Mapping[int, float],
    ) -> float:
        if not echo_counts:
            return 0.0
        penalty = 0.0
        for q, count in echo_counts.items():
            if count <= 0:
                continue
            base_err = self.per_qubit_echo_error.get(q, self.default_echo_error)
            q_model = self.psd_model_for_qubit(q)
            chi_free_q = chi_free_per_qubit.get(q, 0.0)
            tls_urgency = 0.25 if q_model.tls_peaks else 0.0
            noise_urgency = min(0.50, 0.35 * math.tanh(chi_free_q) + tls_urgency)
            penalty += float(count) * base_err * (1.0 - noise_urgency)
        return penalty

    def score_circuit(self, circuit: Circuit) -> FilterFunctionScoreReport:
        windows = extract_dd_windows(
            circuit,
            coupling=self.coupling,
            grid_cfg=self.grid_cfg,
        )
        active_qubits = _active_qubits_of(circuit)
        chi_1f_q: Dict[int, float] = {q: 0.0 for q in active_qubits}
        chi_free_q: Dict[int, float] = {q: 0.0 for q in active_qubits}
        dc_1f_q: Dict[int, float] = {q: 0.0 for q in active_qubits}
        echo_counts_q: Dict[int, int] = {q: 0 for q in active_qubits}
        tls_count_q: Dict[int, int] = {
            q: len(self.psd_model_for_qubit(q).tls_peaks) for q in active_qubits
        }

        chi_zz_e: Dict[Tuple[int, int], float] = {}
        dc_zz_e: Dict[Tuple[int, int], float] = {}
        chi_free_zz_total = 0.0
        total_dd_s = 0.0

        for win in windows:
            total_dd_s += win.duration_s
            free_prof = PiecewiseSwitchingProfile(knots_s=(0.0, win.duration_s), signs=(1,))
            f_free = evaluate_filter_function(
                free_prof, self._omega_grid, force_pure_python=self.force_pure_python
            )
            chi_free_dyn_zz = _log_grid_dephasing_integral(
                self._omega_grid, self._psd_zz_vec, f_free, force_pure_python=self.force_pure_python
            )

            for q, cnt in win.echo_counts_per_qubit.items():
                echo_counts_q[q] = echo_counts_q.get(q, 0) + cnt

            for q, q_prof in win.qubit_profiles.items():
                psd_q_vec = self.psd_vector_for_qubit(q)
                f_q = evaluate_filter_function(
                    q_prof, self._omega_grid, force_pure_python=self.force_pure_python
                )
                chi_1f_q[q] += _log_grid_dephasing_integral(
                    self._omega_grid, psd_q_vec, f_q, force_pure_python=self.force_pure_python
                )
                chi_free_q[q] += _log_grid_dephasing_integral(
                    self._omega_grid, psd_q_vec, f_free, force_pure_python=self.force_pure_python
                )
                dc_1f_q[q] += q_prof.dc_average() * win.duration_s

            for edge, zz_prof in win.zz_edge_profiles.items():
                j_static = self.zz_model.j_static_for_edge(edge[0], edge[1])
                static_phase_rad = 2.0 * j_static * zz_prof.signed_integral_s()
                chi_static_zz = 0.5 * (static_phase_rad * static_phase_rad)

                f_zz = evaluate_filter_function(
                    zz_prof, self._omega_grid, force_pure_python=self.force_pure_python
                )
                chi_dyn_zz = _log_grid_dephasing_integral(
                    self._omega_grid, self._psd_zz_vec, f_zz, force_pure_python=self.force_pure_python
                )

                chi_zz_e[edge] = chi_zz_e.get(edge, 0.0) + chi_static_zz + chi_dyn_zz
                dc_zz_e[edge] = dc_zz_e.get(edge, 0.0) + zz_prof.dc_average() * win.duration_s

                free_static_phase = 2.0 * j_static * win.duration_s
                chi_free_zz_total += 0.5 * (free_static_phase * free_static_phase) + chi_free_dyn_zz

        total_echo_pulses = sum(echo_counts_q.values())
        if total_echo_pulses == 0:
            for op in circuit.ops:
                if _is_pi_inversion_op(op) and op.qubits:
                    q0 = op.qubits[0]
                    echo_counts_q[q0] = echo_counts_q.get(q0, 0) + 1
            total_echo_pulses = sum(echo_counts_q.values())

        norm_t = max(1e-15, total_dd_s)
        dc_1f_norm = {q: val / norm_t for q, val in dc_1f_q.items()}
        dc_zz_norm = {e: val / norm_t for e, val in dc_zz_e.items()}

        coherence_q: Dict[int, float] = {
            q: (math.exp(-chi_1f_q[q]) if total_dd_s > 0.0 else 1.0)
            for q in active_qubits
        }
        extension_q: Dict[int, float] = {
            q: (chi_free_q[q] / max(1e-15, chi_1f_q[q]) if total_dd_s > 0.0 else 1.0)
            for q in active_qubits
        }

        worst_qubit: Optional[int] = None
        worst_qubit_coh = 1.0
        if coherence_q:
            worst_qubit = min(coherence_q, key=lambda q: coherence_q[q])
            worst_qubit_coh = coherence_q[worst_qubit]

        chi_1f_tot = sum(chi_1f_q.values())
        chi_zz_tot = sum(chi_zz_e.values())
        chi_tot = chi_1f_tot + chi_zz_tot
        chi_free_tot = sum(chi_free_q.values()) + chi_free_zz_total

        coherence_w = math.exp(-chi_tot) if total_dd_s > 0.0 else 1.0
        extension_r = (chi_free_tot / max(1e-15, chi_tot)) if total_dd_s > 0.0 else 1.0

        weighted_dc_leaks: List[float] = []
        for q, leak in dc_1f_norm.items():
            noise_scale = 1.0 + min(2.0, chi_free_q.get(q, 0.0))
            weighted_dc_leaks.append(min(1.0, leak * noise_scale))
        weighted_dc_leaks.extend(dc_zz_norm.values())
        mean_dc_leak = (
            sum(weighted_dc_leaks) / float(len(weighted_dc_leaks))
            if weighted_dc_leaks
            else 0.0
        )

        effective_coh = (
            (1.0 - self.bottleneck_weight) * coherence_w
            + self.bottleneck_weight * worst_qubit_coh
            if self.per_qubit_psd
            else coherence_w
        )

        predicted_w2 = min(1.0, 0.65 * (1.0 - effective_coh) + 0.35 * mean_dc_leak)
        predicted_entropy_ret = coherence_w

        echo_overhead = (
            self._effective_echo_penalty(echo_counts_q, chi_free_q)
            if self.per_qubit_psd
            else (self.default_echo_error * float(total_echo_pulses))
        )
        two_q_overhead = 0.0080 * float(circuit.two_qubit_count())

        composite = (
            0.55 * effective_coh
            + 0.30 * (1.0 - predicted_w2)
            + 0.15 * math.tanh(math.log1p(extension_r) / 4.0)
            - echo_overhead
            - two_q_overhead
        )

        return FilterFunctionScoreReport(
            circuit_name=circuit.name,
            circuit_sha256=circuit.sha256(),
            substrate_node=self.grid_cfg.substrate.node_id,
            num_dd_windows=len(windows),
            total_dd_duration_s=total_dd_s,
            chi_1f_per_qubit=chi_1f_q,
            chi_free_per_qubit=chi_free_q,
            coherence_per_qubit=coherence_q,
            extension_per_qubit=extension_q,
            echo_pulses_per_qubit=echo_counts_q,
            tls_peaks_per_qubit=tls_count_q,
            chi_zz_per_edge=chi_zz_e,
            dc_1f_leakage_per_qubit=dc_1f_norm,
            dc_zz_leakage_per_edge=dc_zz_norm,
            chi_1f_total=chi_1f_tot,
            chi_zz_total=chi_zz_tot,
            chi_free_total=chi_free_tot,
            coherence_retention=coherence_w,
            worst_qubit=worst_qubit,
            worst_qubit_coherence=worst_qubit_coh,
            coherence_extension_factor=extension_r,
            predicted_w2_surrogate=predicted_w2,
            predicted_entropy_retention=predicted_entropy_ret,
            composite_pre_score=composite,
        )

    def rank_candidates(
        self,
        candidates: Sequence[Circuit],
        *,
        top_k: Optional[int] = None,
    ) -> List[Tuple[Circuit, FilterFunctionScoreReport]]:
        scored = [(qc, self.score_circuit(qc)) for qc in candidates]
        scored.sort(key=lambda pair: pair[1].composite_pre_score, reverse=True)
        return scored[:top_k] if top_k is not None else scored
