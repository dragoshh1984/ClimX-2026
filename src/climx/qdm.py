"""Quantile delta mapping of donor-year daily fields (the quantile family's renderer).

For donor year d rendered as target year t, cell c, month m, variable v: each donor day's value x
has rank position p in its month; it is moved by the model's predicted change of that quantile,
interpolated between quantile levels (flat beyond the outermost levels):
  temperatures:  x' = x + [Qhat_t(p) - Qhat_d(p)]                 (K)
  precipitation: x' = expm1(log1p(x) + [Qhat_t(p) - Qhat_d(p)])   (Qhat in log1p(mm/day) space)
Both Qhat come from the same model, so its bias cancels; only its forcing response moves the field.
Afterwards tasmax >= tas >= tasmin is enforced. Day sequences (spells, ordering) are the donor's.
"""
from __future__ import annotations

import numpy as np

from .members import ALL_VARS, MONTH_OF_DOY


def interp_levels(p: np.ndarray, levels: np.ndarray, D: np.ndarray) -> np.ndarray:
    """p (T, n, C) positions in (0, 1); D (T, L, C) deltas at `levels` -> (T, n, C)."""
    L = len(levels)
    seg = np.clip(np.searchsorted(levels, p) - 1, 0, L - 2)
    lo, hi = levels[seg], levels[seg + 1]
    w = np.clip((p - lo) / (hi - lo), 0.0, 1.0)
    d0 = np.take_along_axis(D, seg, axis=1)
    d1 = np.take_along_axis(D, seg + 1, axis=1)
    return d0 * (1 - w) + d1 * w


def interp_matrix(n: int, levels: np.ndarray) -> np.ndarray:
    """(n, L) weights interpolating level values to the n rank positions (r + 0.5) / n, flat beyond
    the outermost levels (identical to interp_levels at those positions)."""
    p = (np.arange(n) + 0.5) / n
    L = len(levels)
    seg = np.clip(np.searchsorted(levels, p) - 1, 0, L - 2)
    w = np.clip((p - levels[seg]) / (levels[seg + 1] - levels[seg]), 0.0, 1.0)
    W = np.zeros((n, L))
    W[np.arange(n), seg] = 1 - w
    W[np.arange(n), seg + 1] += w
    return W


def map_month(x: np.ndarray, delta: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """x (T, n, C) donor days of one month; delta (T, L, C) -> per-day shift (T, n, C).
    Positions only take n distinct values, so the deltas are interpolated to those n positions once
    (a small matrix product) and each day gathers its own rank's value."""
    n = x.shape[1]
    rank = np.argsort(np.argsort(x, axis=1, kind="stable"), axis=1, kind="stable")
    dn = np.einsum("pl,tlc->tpc", interp_matrix(n, levels).astype(delta.dtype), delta)
    return np.take_along_axis(dn, rank, axis=1)


def month_blend() -> tuple[np.ndarray, np.ndarray]:
    """Per day of year: (neighbour month (365,), weight a (365,)) for piecewise-linear interpolation of a
    monthly quantity between month centres (cyclic): value(d) = (1 - a) v[m(d)] + a v[nb(d)]."""
    doy = np.arange(365, dtype=np.float64)
    centre = np.array([doy[MONTH_OF_DOY == m].mean() for m in range(12)])
    nb, a = np.empty(365, int), np.empty(365)
    for d in range(365):
        m = MONTH_OF_DOY[d]
        j = (m - 1) % 12 if d < centre[m] else (m + 1) % 12
        cj = centre[j] + (365.0 if j < m and d >= centre[m] else 0.0) - (365.0 if j > m and d < centre[m] else 0.0)
        nb[d], a[d] = j, abs(d - centre[m]) / abs(cj - centre[m])
    return nb, a


_NB, _A = month_blend()


def wet_adjust(y: np.ndarray, donor: np.ndarray, dfrac: np.ndarray, u: np.ndarray, thr: float = 1.0) -> np.ndarray:
    """Explicit wet-day occurrence for one month. y (T, n, C) QDM-mapped pr (mm/day); donor (T, n, C) the donor's
    pr; dfrac (T, C) model change of the wet-day fraction (target - donor); u (T, C) uniforms for stochastic
    rounding. Target wet count = donor count + dfrac * n. The lightest wet days are dried (-> 0), or the wettest
    non-wet days are wetted (-> max(thr, the month's 10th-percentile wet amount)), until y has that count."""
    n = y.shape[1]
    k_t = np.clip(np.floor((donor >= thr).sum(axis=1) + dfrac * n + u), 0, n).astype(int)        # (T, C)
    wet = y >= thr
    k_q = wet.sum(axis=1)
    need_dry, need_wet = np.maximum(k_q - k_t, 0), np.maximum(k_t - k_q, 0)
    out = y.copy()
    if need_dry.any():
        rank = np.argsort(np.argsort(np.where(wet, y, np.inf), axis=1, kind="stable"), axis=1, kind="stable")
        out[wet & (rank < need_dry[:, None])] = 0.0
    if need_wet.any():
        rank = np.argsort(np.argsort(np.where(wet, np.inf, -y), axis=1, kind="stable"), axis=1, kind="stable")
        light = np.nanquantile(np.where(wet, y, np.nan), 0.1, axis=1) if wet.any() else np.full(k_q.shape, thr)
        light = np.maximum(np.nan_to_num(light, nan=thr), thr)                                     # (T, C)
        sel = ~wet & (rank < need_wet[:, None])
        out = np.where(sel, np.broadcast_to(light[:, None], y.shape), out)
    return out


def render_qdm(days: dict[str, np.ndarray], q_target: np.ndarray, q_donor: np.ndarray,
               temp_levels: np.ndarray, pr_levels: np.ndarray, doy: bool = False,
               wet: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """days: var -> (T, 365, C) donor fields; q_*: (T, 12, 4, L, C) model-space quantiles.
    doy: the quantile change varies smoothly with day of year (piecewise-linear between month centres, at the
    day's rank position within its month) instead of stepping at month boundaries.
    wet: (dfrac (T, 12, C) model change of the monthly wet-day fraction, u (T, 12, C) uniforms) -> explicit
    occurrence after the intensity mapping (wet_adjust)."""
    delta = q_target - q_donor
    out = {}
    for vi, v in enumerate(ALL_VARS):
        x = days[v].astype(np.float32)
        lev = pr_levels if v == "pr" else temp_levels
        base = np.log1p(np.maximum(x, 0.0)) if v == "pr" else x
        y = np.empty_like(base)
        for m in range(12):
            sel = MONTH_OF_DOY == m
            xm = x[:, sel]
            if not doy:
                y[:, sel] = base[:, sel] + map_month(xm, delta[:, m, vi], lev)
                continue
            n = xm.shape[1]
            rank = np.argsort(np.argsort(xm, axis=1, kind="stable"), axis=1, kind="stable")
            Wn = interp_matrix(n, lev).astype(delta.dtype)
            own = np.take_along_axis(np.einsum("pl,tlc->tpc", Wn, delta[:, m, vi]), rank, axis=1)
            a = _A[sel].astype(delta.dtype)[None, :, None]
            nbs = _NB[sel]
            mix = np.zeros_like(own)
            for j in np.unique(nbs):
                dj = np.take_along_axis(np.einsum("pl,tlc->tpc", Wn, delta[:, j, vi]), rank, axis=1)
                mix += np.where((nbs == j)[None, :, None], dj, 0.0)
            y[:, sel] = base[:, sel] + (1 - a) * own + a * mix
        if v == "pr":
            y = np.maximum(np.expm1(y), 0.0)
            if wet is not None:
                for m in range(12):
                    sel = MONTH_OF_DOY == m
                    y[:, sel] = wet_adjust(y[:, sel], x[:, sel], wet[0][:, m], wet[1][:, m])
            out[v] = y.astype(np.float32)
        else:
            out[v] = y.astype(np.float32)
    out["tasmax"] = np.maximum(out["tasmax"], out["tas"])
    out["tasmin"] = np.minimum(out["tasmin"], out["tas"])
    return out


LN2 = float(np.log(2.0))   # 1 mm/day in log1p space
W_MIN = 0.05   # below this wet fraction the 7 pr levels cannot place it (only 0.95 / 0.99 wet): leave amounts unmapped


def wet_fraction(Q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Q (T, L, C) monthly pr quantiles in log1p space at `levels` -> implied fraction of days >= 1 mm (T, C):
    1 - p*, p* = the level where Q crosses log1p(1) (linear between levels, linear extrapolation below the first,
    clipped to [0, levels[0]]); 0 where even the top level is < 1 mm."""
    above = Q >= LN2
    k = np.argmax(above, axis=1)                                          # first level >= 1 mm
    any_ = above.any(axis=1)
    k0 = np.clip(k - 1, 0, len(levels) - 2)
    k1 = k0 + 1
    q0 = np.take_along_axis(Q, k0[:, None], 1)[:, 0]
    q1 = np.take_along_axis(Q, k1[:, None], 1)[:, 0]
    l0, l1 = levels[k0], levels[k1]
    p = l0 + (LN2 - q0) * (l1 - l0) / np.maximum(q1 - q0, 1e-6)
    p = np.where(k == 0, np.clip(p, 0.0, levels[0]), np.clip(p, l0, l1))
    return np.where(any_, 1.0 - p, 0.0)


def map_wet_intensity(pr: np.ndarray, q_target: np.ndarray, q_gen: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Occurrence-preserving intensity QDM (wgen v12). pr (T, 365, C) mm/day of one realization; q_* (T, 12, L, C)
    monthly pr quantiles in log1p space (target forced response, generator expectation). Dry days (< 1 mm) are
    unchanged and wet days stay >= 1 mm. A wet day with wet-day rank u in its month (among that month's wet days)
    sits at full-distribution level p = 1 - w (1 - u) under each side's wet fraction w (wet_fraction), so it is
    moved by Qt(1 - w_t (1 - u)) - Qg(1 - w_g (1 - u)): an intensity change at equal wet-day rank, not a
    frequency difference read as intensity (the dry-cell SDII bias of v2-v6 and the residual of v9-v10).
    No change where either side's wet fraction is < W_MIN."""
    out = pr.astype(np.float32).copy()
    for m in range(12):
        sel = MONTH_OF_DOY == m
        x = pr[:, sel].astype(np.float64)                                    # (T, n, C)
        wet = x >= 1.0
        nw = wet.sum(1)                                                      # (T, C)
        key = np.where(wet, x, -np.inf)
        rk = np.argsort(np.argsort(key, axis=1, kind="stable"), axis=1, kind="stable")   # dry days rank first
        n = x.shape[1]
        u = (rk - (n - nw)[:, None] + 0.5) / np.maximum(nw, 1)[:, None]      # wet-day rank in (0, 1)
        Qt, Qg = q_target[:, m].astype(np.float64), q_gen[:, m].astype(np.float64)
        wt, wg = wet_fraction(Qt, levels), wet_fraction(Qg, levels)
        ok = (wt >= W_MIN) & (wg >= W_MIN)
        pt = 1.0 - wt[:, None] * (1.0 - u)
        pg = 1.0 - wg[:, None] * (1.0 - u)
        d = interp_levels(np.clip(pt, 0, 1), levels, Qt) - interp_levels(np.clip(pg, 0, 1), levels, Qg)
        y = np.maximum(np.expm1(np.log1p(x) + d), 1.0)
        out[:, sel] = np.where(wet & ok[:, None], y, x).astype(np.float32)
    return out
