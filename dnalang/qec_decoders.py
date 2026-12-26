"""Vendor-neutral QEC decoder provider (Phase C, T1.3).

Pure-NumPy BP+OSD-CS (belief propagation + ordered-statistics decoding with
combination sweep) over GF(2), ported from the audited osiris-cli reference
(``experiments/qcup_prep/hqc_and_bposd_prep.py``) and decoupled from all
HQC/Quantinuum estimator code. Includes the Bravyi et al. (2024)
[[72, 12, 6]] bivariate-bicycle qLDPC code (HX shape (36, 72), k = 12 GF(2)
rank proof), a repetition-code hook, logical-residual checks, and a seeded
Monte Carlo driver with shot conservation.

``numpy`` and optional external decoders (e.g. ``stim``) are gated through
:func:`dnalang.optional_deps.require` — importing :mod:`dnalang` never requires
them, and invoking this module without them fails closed with a clear message.
Deterministic given (parameters, seed). No network, no file I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .optional_deps import require

np = require("numpy", "qiskit")  # compute substrate; extra per dnalang.cli.OPTIONAL_EXTRAS


# ---------------------------------------------------------------------------
# GF(2) linear algebra
# ---------------------------------------------------------------------------


def gf2_rank(matrix: Any) -> int:
    """Exact rank of a binary matrix over GF(2)."""
    a = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    rows, cols = a.shape
    r = 0
    for c in range(cols):
        pivots = np.nonzero(a[r:, c])[0]
        if pivots.size == 0:
            continue
        piv = r + int(pivots[0])
        if piv != r:
            a[[r, piv]] = a[[piv, r]]
        for rr in np.nonzero(a[:, c])[0]:
            if rr != r:
                a[rr] ^= a[r]
        r += 1
        if r == rows:
            break
    return r


def gf2_nullspace(h_mat: Any) -> Any:
    """Basis rows for ker(H) over GF(2)."""
    a = (np.asarray(h_mat, dtype=np.uint8) & 1).copy()
    rows, cols = a.shape
    pivot_cols: List[int] = []
    r = 0
    for c in range(cols):
        pivots = np.nonzero(a[r:, c])[0]
        if pivots.size == 0:
            continue
        piv = r + int(pivots[0])
        if piv != r:
            a[[r, piv]] = a[[piv, r]]
        for rr in np.nonzero(a[:, c])[0]:
            if rr != r:
                a[rr] ^= a[r]
        pivot_cols.append(c)
        r += 1
        if r == rows:
            break
    free_cols = [c for c in range(cols) if c not in pivot_cols]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for pr, pc in enumerate(pivot_cols):
            if a[pr, fc]:
                basis[idx, pc] = 1
    return basis


def css_logical_operators(hx: Any, hz: Any) -> Tuple[Any, Any]:
    """Logical X (ker(HZ) \\ rowspace(HX)) and logical Z (ker(HX) \\ rowspace(HZ)) bases."""
    hx = np.asarray(hx, dtype=np.uint8) & 1
    hz = np.asarray(hz, dtype=np.uint8) & 1
    if np.any((hx @ hz.T) % 2 != 0):
        raise ValueError("CSS orthogonality violated: HX @ HZ^T != 0 mod 2")

    def quotient_basis(ker_basis: Any, stab_rows: Any) -> Any:
        cur = (stab_rows.astype(np.uint8) & 1).copy()
        cur_rank = gf2_rank(cur)
        logicals: List[Any] = []
        for cand in ker_basis:
            trial = np.vstack([cur, cand[None, :]]) if cur.size else cand[None, :]
            nr = gf2_rank(trial)
            if nr > cur_rank:
                cur = trial
                cur_rank = nr
                logicals.append(cand.copy())
        return np.array(logicals, dtype=np.uint8)

    lz = quotient_basis(gf2_nullspace(hx), hz)
    lx = quotient_basis(gf2_nullspace(hz), hx)
    return lx, lz


# ---------------------------------------------------------------------------
# Code constructors
# ---------------------------------------------------------------------------


def build_bivariate_bicycle_72_12_6() -> Tuple[Any, Any]:
    """Bravyi et al. (2024) [[72, 12, 6]] weight-6 bivariate bicycle code on Z_6 x Z_6.

    A(x, y) = x^3 + y + y^2, B(x, y) = y^3 + x + x^2; HX = [A | B], HZ = [B^T | A^T].
    Returns (hx, hz), each shape (36, 72); gf2_rank == 30 ⇒ k = 72 - 2*30 = 12.
    """
    def shift(size: int, power: int) -> Any:
        m = np.zeros((size, size), dtype=np.uint8)
        for i in range(size):
            m[i, (i + power) % size] = 1
        return m

    l_dim, m_dim = 6, 6
    ix = np.eye(l_dim, dtype=np.uint8)
    iy = np.eye(m_dim, dtype=np.uint8)
    x = np.kron(shift(l_dim, 1), iy).astype(np.uint8)
    y = np.kron(ix, shift(m_dim, 1)).astype(np.uint8)
    x2 = (x @ x) % 2
    x3 = (x2 @ x) % 2
    y2 = (y @ y) % 2
    y3 = (y2 @ y) % 2
    a_poly = (x3 ^ y ^ y2).astype(np.uint8)
    b_poly = (y3 ^ x ^ x2).astype(np.uint8)
    hx = np.hstack([a_poly, b_poly]).astype(np.uint8)
    hz = np.hstack([b_poly.T, a_poly.T]).astype(np.uint8)
    return hx, hz


def build_repetition_code(distance: int) -> Any:
    """Classical repetition-code parity-check matrix, shape (d-1, d)."""
    if distance < 2:
        raise ValueError("repetition code distance must be >= 2")
    h = np.zeros((distance - 1, distance), dtype=np.uint8)
    for i in range(distance - 1):
        h[i, i] = 1
        h[i, i + 1] = 1
    return h


# ---------------------------------------------------------------------------
# BP + OSD-CS decoder (faithful port of the audited reference)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BPOSDResult:
    correction: Any
    bp_converged: bool
    bp_iterations: int
    used_osd: bool
    weight: int


def decode_bp_osd(
    h_mat: Any,
    syndrome: Any,
    channel_probs: Union[Any, float] = 0.01,
    max_iter: int = 30,
    damping: float = 0.20,
    osd_order: int = 12,
) -> BPOSDResult:
    """Log-domain damped sum-product BP + combination-sweep OSD over GF(2)."""
    h = (np.asarray(h_mat, dtype=np.uint8) & 1)
    s = (np.asarray(syndrome, dtype=np.uint8) & 1).reshape(-1)
    m_checks, n_vars = h.shape
    if s.shape[0] != m_checks:
        raise ValueError(f"Syndrome length {s.shape[0]} != number of checks {m_checks}")
    if np.all(s == 0):
        return BPOSDResult(np.zeros(n_vars, dtype=np.uint8), True, 0, False, 0)

    if np.ndim(channel_probs) == 0:
        p = np.full(n_vars, float(channel_probs), dtype=np.float64)
    else:
        p = np.asarray(channel_probs, dtype=np.float64).reshape(n_vars)
    p = np.clip(p, 1e-12, 0.499999)
    llr0 = np.log((1.0 - p) / p)

    check_nbrs = [np.nonzero(h[i])[0] for i in range(m_checks)]
    var_nbrs = [np.nonzero(h[:, j])[0] for j in range(n_vars)]
    m_cv = np.zeros((m_checks, n_vars), dtype=np.float64)
    m_vc = np.zeros((m_checks, n_vars), dtype=np.float64)
    for j in range(n_vars):
        m_vc[var_nbrs[j], j] = llr0[j]

    posterior_llr = llr0.copy()
    bp_cand: Optional[Any] = None
    bp_conv_iter = max_iter

    for it in range(1, max_iter + 1):
        for i in range(m_checks):
            nbrs = check_nbrs[i]
            if nbrs.size == 0:
                continue
            t_vals = np.tanh(0.5 * np.clip(m_vc[i, nbrs], -30.0, 30.0))
            t_vals = np.where(np.abs(t_vals) < 1e-15, 1e-15, t_vals)
            sign_s = -1.0 if s[i] else 1.0
            total_prod = sign_s * float(np.prod(t_vals))
            for k_loc, j in enumerate(nbrs):
                extrinsic = np.clip(total_prod / float(t_vals[k_loc]), -0.999999999999, 0.999999999999)
                m_cv[i, j] = 2.0 * math.atanh(extrinsic)
        for j in range(n_vars):
            checks = var_nbrs[j]
            total_llr = llr0[j] + float(np.sum(m_cv[checks, j]))
            posterior_llr[j] = total_llr
            for i in checks:
                new_msg = total_llr - m_cv[i, j]
                m_vc[i, j] = (1.0 - damping) * new_msg + damping * m_vc[i, j]
        e_hat = (posterior_llr < 0.0).astype(np.uint8)
        if np.array_equal((h @ e_hat) % 2, s):
            bp_cand = e_hat.copy()
            bp_conv_iter = it
            if int(e_hat.sum()) <= 1:
                return BPOSDResult(bp_cand, True, it, False, int(bp_cand.sum()))
            break

    # OSD-CS over reliability-ordered columns
    col_order = np.argsort(posterior_llr)
    h_perm = h[:, col_order].copy()
    aug = np.hstack([h_perm, s[:, None]]).astype(np.uint8)
    pivot_cols: List[int] = []
    r = 0
    for c in range(n_vars):
        pivots = np.nonzero(aug[r:, c])[0]
        if pivots.size == 0:
            continue
        piv = r + int(pivots[0])
        if piv != r:
            aug[[r, piv]] = aug[[piv, r]]
        for rr in np.nonzero(aug[:, c])[0]:
            if rr != r:
                aug[rr] ^= aug[r]
        pivot_cols.append(c)
        r += 1
        if r == m_checks:
            break
    rhs_piv = aug[:r, n_vars].copy()
    free_cols = [c for c in range(n_vars) if c not in pivot_cols]
    dep = aug[:r, free_cols] if free_cols else np.zeros((r, 0), dtype=np.uint8)
    prior_cost_perm = llr0[col_order]

    def eval_free_assignment(active_free_indices: Sequence[int]) -> Any:
        e_perm = np.zeros(n_vars, dtype=np.uint8)
        piv_vals = rhs_piv.copy()
        for f_idx in active_free_indices:
            fc = free_cols[f_idx]
            e_perm[fc] = 1
            piv_vals ^= dep[:, f_idx]
        for p_idx, pc in enumerate(pivot_cols):
            e_perm[pc] = piv_vals[p_idx]
        return e_perm

    best_perm = eval_free_assignment(())
    best_nll = float(np.dot(best_perm, prior_cost_perm))
    k_sweep1 = min(len(free_cols), max(0, osd_order))
    k_sweep2 = min(len(free_cols), min(8, max(0, osd_order)))
    candidates: List[Tuple[int, ...]] = [(i,) for i in range(k_sweep1)]
    for i in range(k_sweep2):
        for j in range(i + 1, k_sweep2):
            candidates.append((i, j))
    for active in candidates:
        cand_perm = eval_free_assignment(active)
        nll = float(np.dot(cand_perm, prior_cost_perm))
        if nll < best_nll - 1e-12:
            best_perm = cand_perm
            best_nll = nll

    e_osd = np.zeros(n_vars, dtype=np.uint8)
    e_osd[col_order] = best_perm
    if bp_cand is not None:
        bp_nll = float(np.dot(bp_cand, llr0))
        if bp_nll <= best_nll + 1e-12:
            return BPOSDResult(bp_cand, True, bp_conv_iter, False, int(bp_cand.sum()))
        return BPOSDResult(e_osd, True, bp_conv_iter, True, int(e_osd.sum()))
    return BPOSDResult(e_osd, False, max_iter, True, int(e_osd.sum()))


# ---------------------------------------------------------------------------
# DecoderProvider interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodeResult:
    correction: Any
    syndrome_residual_ok: bool
    bp_converged: bool
    bp_iterations: int
    used_osd: bool
    weight: int
    logical_flip: Optional[bool]


class DecoderProvider:
    """Deterministic offline syndrome decoder with recorded parameters.

    Wraps BP+OSD-CS for a CSS code (HX, optional HZ + logical-Z basis for
    logical-residual checks). All decoding is offline and deterministic given
    (parameters, syndrome); ``seed`` is recorded for Monte Carlo drivers.
    """

    def __init__(
        self,
        hx: Any,
        *,
        hz: Any = None,
        logical_z: Any = None,
        channel_probs: Union[Any, float] = 0.01,
        max_iter: int = 30,
        damping: float = 0.20,
        osd_order: int = 12,
        seed: int = 0,
    ) -> None:
        self.hx = np.asarray(hx, dtype=np.uint8) & 1
        self.hz = None if hz is None else (np.asarray(hz, dtype=np.uint8) & 1)
        if self.hz is not None and np.any((self.hx @ self.hz.T) % 2 != 0):
            raise ValueError("CSS orthogonality violated: HX @ HZ^T != 0 mod 2")
        self.logical_z = None if logical_z is None else (np.asarray(logical_z, dtype=np.uint8) & 1)
        self.channel_probs = channel_probs
        self.max_iter = int(max_iter)
        self.damping = float(damping)
        self.osd_order = int(osd_order)
        self.seed = int(seed)
        self.parameters: Dict[str, Any] = {
            "decoder": "BP+OSD-CS",
            "n_checks": int(self.hx.shape[0]),
            "n_variables": int(self.hx.shape[1]),
            "channel_probs": channel_probs if np.ndim(channel_probs) == 0 else "per-variable",
            "max_iter": self.max_iter,
            "damping": self.damping,
            "osd_order": self.osd_order,
            "seed": self.seed,
            "has_logical_z_basis": self.logical_z is not None,
        }

    def decode(self, syndrome: Any, error: Any = None) -> DecodeResult:
        """Decode one syndrome; optional ground-truth ``error`` enables the
        logical-residual check (conservative: residual anticommutes with any
        logical-Z representative ⇒ nontrivial logical class)."""
        s = np.asarray(syndrome, dtype=np.uint8) & 1
        res = decode_bp_osd(self.hx, s, self.channel_probs, self.max_iter,
                            self.damping, self.osd_order)
        residual_ok = bool(np.array_equal((self.hx @ res.correction) % 2, s.reshape(-1)))
        logical_flip: Optional[bool] = None
        if error is not None and self.logical_z is not None and self.logical_z.size:
            e_prime = (np.asarray(error, dtype=np.uint8) & 1) ^ res.correction
            logical_flip = bool(np.any((e_prime @ self.logical_z.T) % 2 != 0))
        return DecodeResult(
            correction=res.correction,
            syndrome_residual_ok=residual_ok,
            bp_converged=res.bp_converged,
            bp_iterations=res.bp_iterations,
            used_osd=res.used_osd,
            weight=res.weight,
            logical_flip=logical_flip,
        )

    def decode_batch(self, syndromes: Sequence[Any]) -> List[DecodeResult]:
        return [self.decode(s) for s in syndromes]


def external_decoder(module: str, extra: str) -> Any:
    """Load an optional external decoder SDK, fail-closed with a clear message.

    Example: ``external_decoder("stim", "stim")`` → ``pip install 'dnalang[stim]'``
    when absent. Never imported at module load.
    """
    return require(module, extra)


# ---------------------------------------------------------------------------
# Seeded Monte Carlo driver with shot conservation
# ---------------------------------------------------------------------------


def monte_carlo(
    provider: DecoderProvider,
    *,
    p: float,
    shots: int,
    seed: int,
) -> Dict[str, Any]:
    """Sample ``shots`` i.i.d. error patterns, decode each, count residuals.

    Shot conservation: trials == shots and every trial produces exactly one
    DecodeResult. Logical flips are counted only when the provider carries a
    logical-Z basis and ground-truth errors are available.
    """
    if shots <= 0:
        raise ValueError("shots must be positive")
    rng = np.random.default_rng(seed)
    n = provider.hx.shape[1]
    errors = (rng.random((shots, n)) < p).astype(np.uint8)
    syndromes = (errors @ provider.hx.T) % 2
    results = [provider.decode(s, error=e) for s, e in zip(syndromes, errors)]
    decode_failures = sum(1 for r in results if not r.syndrome_residual_ok)
    logical_flips = sum(1 for r in results if r.logical_flip)
    return {
        "decoder": provider.parameters["decoder"],
        "p": p,
        "shots": shots,
        "seed": seed,
        "trials": len(results),
        "shot_conservation": {"trials": len(results), "shots": shots,
                              "match": len(results) == shots},
        "decode_failures": decode_failures,
        "logical_flips": logical_flips,
        "mean_bp_iterations": (sum(r.bp_iterations for r in results) / len(results)
                               if results else 0.0),
        "osd_used_fraction": (sum(1 for r in results if r.used_osd) / len(results)
                              if results else 0.0),
        "parameters": provider.parameters,
    }
