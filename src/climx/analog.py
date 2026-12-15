"""Native GMST-analog daily-weather emulator: our from-scratch reimplementation of the STRUCTURE of arsen123's
public "v7" design (Kaggle notebook climx-native-gmst-analog-emulator, session-9 monthly-rain candidate).
Nothing of his code is imported or executed; this module re-derives each step on our stride-4 land cache.

Structure (all fits on the fold's training rows only: historical 1932-2014 + the two training SSPs):
  GMT     two-timescale (5 / 200 y) linear response to ERF-like GHG forcing and global SO2 emission, ridge 1e-3.
          Pool and target years are both placed on this FORCED GMT axis (no weather noise on the axis).
          Target gets the shared post-2014 residual (mean training-SSP residual, decaying e^(-t/3)).
  extra   SO2 forcing (2-y memory) orthogonalised against forced GMT on training rows: a second predictor.
  temps   per cell / calendar month: monthly mean ~ a + b*G (+ e*extra), log monthly std ~ G (slope clipped
          +-0.2), interpolated to days. Donor day x -> mu_s + t_shrink*shift + (x - mu_s)*exp(bs*dG) - centre.
  pr      per cell / month (+-30-day window) quantiles at 8 levels ~ a + b*G (+ c*extra), linear in mm/day;
          multiplicative quantile-delta mapping of each donor day toward a share q_strength of the target
          change, mapping blended between neighbouring months with triangle weights (daily mapping, never indices).
  donors  per target year K members: a same-calendar-year share round(K*s0*e^(-t/tau_s)) from the training SSPs,
          the rest the K-nsame nearest pool years on forced GMT, replicated with Laplace weights e^(-|dG|/w_tau)
          (largest-remainder integer counts). Deterministic given the forcing.
  centre  a share of the drawn pool's mean anomaly vs the fitted forced state is removed (temps: monthly means;
          pr: the source quantiles).
Indices are computed per realization from the daily fields and averaged unweighted (rules 1-4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .members import ALL_VARS, MONTH_OF_DOY, TEMP_VARS

MONTH_LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MID = np.cumsum(MONTH_LEN) - MONTH_LEN / 2          # month centres in day units (0.5-based like arsen)
PR_LEVELS = np.array([0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995])
PR_EPS = 0.1                                         # mm/day, ratio guard in the pr quantile mapping
PR_HALF_WINDOW = 30                                  # +-30-day window for the monthly pr quantiles
STD_SLOPE_CLIP = 0.2
N_HIST = 165                                         # 1850-2014 rows of every combined series
N_FUT = 86                                           # 2015-2100


# ------------------------------------------------------------------ calendar helpers
def month_to_day_matrix() -> np.ndarray:
    """(365, 12) periodic linear interpolation weights between month centres: daily = W @ monthly."""
    x = np.r_[MID[-1] - 365, MID, MID[0] + 365]
    xx = np.arange(365) + 0.5
    j = np.searchsorted(x, xx) - 1
    w = (xx - x[j]) / (x[j + 1] - x[j])
    W = np.zeros((365, 14))
    W[np.arange(365), j] = 1 - w
    W[np.arange(365), j + 1] += w
    # padded columns: 0 -> December, 13 -> January
    out = W[:, 1:13].copy()
    out[:, 11] += W[:, 0]
    out[:, 0] += W[:, 13]
    return out


def month_triangle_weights() -> np.ndarray:
    """(12, 365) weights blending each month's pr mapping into the days between its neighbours; sums to 1 per day."""
    days = np.arange(365) + 0.5
    w = np.zeros((12, 365))
    for m in range(12):
        mid = MID[m]
        left = MID[m - 1] if m else MID[-1] - 365
        right = MID[m + 1] if m + 1 < 12 else MID[0] + 365
        dd = (days - mid + 182.5) % 365 - 182.5
        w[m] = np.clip(np.where(dd < 0, 1 + dd / (mid - left), 1 - dd / (right - mid)), 0, 1)
    if not np.allclose(w.sum(0), 1.0):
        raise AssertionError("month triangle weights do not sum to 1")
    return w


# ------------------------------------------------------------------ forcing -> GMT
def erf_components(f: dict[str, np.ndarray]) -> np.ndarray:
    """(T, 2): GHG effective-forcing proxy (W m-2, relative to the first year) and global SO2 emission / 1e9.
    f: combined 1850->end forcing (TD.combined_forcing keys; CO2 via lnCO2 in ppm, CH4/N2O ppb, CFCs ppt)."""
    co2, ch4, n2o = np.exp(f["lnCO2"]), f["CH4"], f["N2O"]
    cfc11, cfc12 = f["CFC11eq"], f["CFC12"]
    ghg = (5.35 * np.log(co2 / co2[0]) + 0.036 * (np.sqrt(ch4) - np.sqrt(ch4[0]))
           + 0.12 * (np.sqrt(n2o) - np.sqrt(n2o[0])) + 0.00025 * (cfc11 - cfc11[0]) + 0.00032 * (cfc12 - cfc12[0]))
    return np.stack([ghg, f["gSO2"] / 1e9], axis=1)


def conv(x: np.ndarray, tau: float) -> np.ndarray:
    """One-box exponential memory along axis 0, starting from zero."""
    a = np.exp(-1.0 / tau)
    y = np.zeros_like(x, dtype=np.float64)
    acc = np.zeros_like(x[0], dtype=np.float64)
    for i in range(len(x)):
        acc = a * acc + (1 - a) * x[i]
        y[i] = acc
    return y


def gmt_design(f: dict[str, np.ndarray], taus: tuple[float, ...]) -> np.ndarray:
    E = erf_components(f)
    return np.concatenate([np.ones((len(E), 1))] + [conv(E, t) for t in taus], axis=1)


@dataclass
class GmtFit:
    beta: np.ndarray
    g: dict[str, np.ndarray]        # forced GMT, full 251-y combined series per key
    train_rmse: float


def fit_gmt(forc: dict[str, dict[str, np.ndarray]], gmt: dict[str, np.ndarray], train: list[str],
            keys: list[str], taus: tuple[float, ...] = (5.0, 200.0), ridge: float = 1e-3) -> GmtFit:
    """Ridge fit of annual GMT on the two-timescale design; rows = hist 1850-2014 once + training SSP years."""
    X = [gmt_design(forc[train[0]], taus)[:N_HIST]] + [gmt_design(forc[s], taus)[N_HIST:] for s in train]
    Y = [gmt[train[0]][:N_HIST]] + [gmt[s][N_HIST:] for s in train]
    X, Y = np.concatenate(X), np.concatenate(Y)
    beta = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ Y)
    g = {k: gmt_design(forc[k], taus) @ beta for k in keys}
    return GmtFit(beta, g, float(np.sqrt(np.mean((X @ beta - Y) ** 2))))


def gaussian_smooth_1d(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter with 'nearest' edges (scipy-free; truncate at 4 sigma)."""
    if sigma <= 0:
        return x.copy()
    r = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    xp = np.r_[np.full(r, x[0]), x, np.full(r, x[-1])]
    return np.convolve(xp, k, mode="valid")


def shared_residual(gmt: dict[str, np.ndarray], g: dict[str, np.ndarray], train: list[str],
                    sigma: float = 1.0) -> np.ndarray:
    """(86,) mean training-SSP residual (actual - forced GMT) for 2015-2100, smoothed: the shared branch state."""
    r = np.mean([gmt[s][N_HIST:] - g[s][N_HIST:] for s in train], axis=0)
    return gaussian_smooth_1d(r, sigma)


def so2_extra(forc: dict[str, dict[str, np.ndarray]], g: dict[str, np.ndarray], train_rows: list[tuple[str, np.ndarray]],
              keys: list[str], tau: float = 2.0) -> dict[str, np.ndarray]:
    """Global SO2 forcing with tau-year memory, orthogonalised against forced GMT (and a constant) on training rows.
    Returns the full 251-y series per key."""
    e = {k: conv(erf_components(forc[k])[:, 1], tau) for k in keys}
    gg = np.concatenate([g[k][u] for k, u in train_rows])
    ee = np.concatenate([e[k][u] for k, u in train_rows])
    B = np.linalg.lstsq(np.c_[np.ones_like(gg), gg], ee, rcond=None)[0]
    return {k: e[k] - B[0] - B[1] * g[k] for k in keys}


# ------------------------------------------------------------------ per-year statistics of the daily fields
def year_stats(daily: dict[str, np.ndarray], cell_chunk: int = 1024) -> dict[str, np.ndarray]:
    """daily: var -> (Y, 365, C) (temps K, pr mm/day). Returns
    mean_<v>, std_<v> (Y, 12, C) calendar-month mean/std for the temperatures and
    q_pr (Y, 12, L, C) quantiles of pr over a +-30-day window centred on each month (wrapping within the year)."""
    Y, _, C = daily["tas"].shape
    out = {f"{s}_{v}": np.empty((Y, 12, C), np.float32) for v in TEMP_VARS for s in ("mean", "std")}
    out["q_pr"] = np.empty((Y, 12, len(PR_LEVELS), C), np.float32)
    windows = [np.arange(int(m) - PR_HALF_WINDOW, int(m) + PR_HALF_WINDOW + 1) % 365 for m in MID]
    for c0 in range(0, C, cell_chunk):
        c1 = min(c0 + cell_chunk, C)
        for v in TEMP_VARS:
            x = np.asarray(daily[v][:, :, c0:c1], dtype=np.float64)
            for m in range(12):
                xm = x[:, MONTH_OF_DOY == m]
                out[f"mean_{v}"][:, m, c0:c1] = xm.mean(1)
                out[f"std_{v}"][:, m, c0:c1] = xm.std(1)
        x = np.asarray(daily["pr"][:, :, c0:c1], dtype=np.float32)
        for m, d in enumerate(windows):
            out["q_pr"][:, m, :, c0:c1] = np.quantile(x[:, d], PR_LEVELS, axis=1).transpose(1, 0, 2)
    return out


# ------------------------------------------------------------------ forced-response fits
def slope_fit(y: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-element OLS y[r] = a + b*g[r]; y (R, ...), g (R,)."""
    gc = g - g.mean()
    ym = y.mean(0)
    b = np.tensordot(gc, y - ym[None], axes=(0, 0)) / float(gc @ gc)
    return ym - b * g.mean(), b


def univariate_slope(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-element slope of y on a zero-mean predictor z (already orthogonal to 1 and G on these rows)."""
    return np.tensordot(z, y - y.mean(0)[None], axes=(0, 0)) / float(z @ z)


@dataclass
class TempPattern:
    a: np.ndarray    # (12, C) monthly-mean intercept
    b: np.ndarray    # (12, C) monthly-mean slope on forced GMT
    bs: np.ndarray   # (12, C) log-std slope on forced GMT, clipped
    e: np.ndarray    # (12, C) monthly-mean slope on the SO2 extra predictor (unscaled)


def fit_temp_patterns(mean: np.ndarray, std: np.ndarray, g: np.ndarray, z: np.ndarray) -> TempPattern:
    """mean/std (R, 12, C) on training rows, g (R,) forced GMT, z (R,) orthogonalised SO2."""
    a, b = slope_fit(mean.astype(np.float64), g)
    _, bs = slope_fit(np.log(np.maximum(std.astype(np.float64), 1e-4)), g)
    return TempPattern(a, b, np.clip(bs, -STD_SLOPE_CLIP, STD_SLOPE_CLIP), univariate_slope(mean.astype(np.float64), z))


@dataclass
class PrQuantPattern:
    a: np.ndarray    # (12, L, C)
    b: np.ndarray    # (12, L, C)
    c: np.ndarray    # (12, L, C) slope on the SO2 extra predictor (unscaled)


def fit_pr_quantiles(q: np.ndarray, g: np.ndarray, z: np.ndarray) -> PrQuantPattern:
    q = q.astype(np.float64)
    a, b = slope_fit(q, g)
    return PrQuantPattern(a, b, univariate_slope(q, z))


# ------------------------------------------------------------------ donor selection
def largest_remainder(w: np.ndarray, total: int) -> np.ndarray:
    raw = w / w.sum() * total
    cnt = np.floor(raw).astype(int)
    rem = total - int(cnt.sum())
    if rem > 0:
        cnt[np.argsort(raw - cnt, kind="stable")[::-1][:rem]] += 1
    return cnt


def select_donors(cand_g: np.ndarray, cand_year: np.ndarray, cand_ssp: np.ndarray, target_g: np.ndarray,
                  target_years: np.ndarray, K: int, same_share: float, same_tau: float,
                  w_tau: float) -> tuple[np.ndarray, np.ndarray]:
    """(T, K) candidate indices per target year and (T,) number of same-year members.
    Same-calendar-year training-SSP years fill round(K*same_share*e^(-t/same_tau)) slots (split evenly, in
    order); the remaining slots replicate the K-nsame nearest other candidates on forced GMT with Laplace
    weights e^(-|dG|/w_tau) (w_tau <= 0: each once)."""
    T = len(target_g)
    idx = np.empty((T, K), np.int64)
    nsame_t = np.zeros(T, np.int64)
    for t in range(T):
        same = np.flatnonzero(cand_ssp & (cand_year == target_years[t]))
        nsame = int(round(K * same_share * np.exp(-t / same_tau))) if same_tau > 0 else 0
        if nsame > 0 and len(same) == 0:
            raise ValueError(f"target year {target_years[t]}: no same-year donor for {nsame} slots")
        d = np.abs(cand_g - target_g[t])
        order = np.argsort(d, kind="stable")
        near = order[~np.isin(order, same)][:K - nsame]
        if len(near) < K - nsame:
            raise ValueError(f"pool of {len(cand_g)} too small for K={K}")
        if w_tau > 0 and len(near):
            near = np.repeat(near, largest_remainder(np.exp(-d[near] / w_tau), K - nsame))
        same_part = np.repeat(same, int(np.ceil(nsame / max(len(same), 1))))[:nsame]
        idx[t] = np.r_[same_part, near]
        nsame_t[t] = nsame
    return idx, nsame_t


# ------------------------------------------------------------------ rendering (one realization, a cell chunk)
def interp_knots(x: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Piecewise-linear ky(x), constant beyond the end knots. x (T, D, C); kx, ky (T, L, C), kx non-decreasing."""
    L = kx.shape[1]
    i = (x[:, :, None, :] > kx[:, None, :, :]).sum(2).clip(1, L - 1)          # (T, D, C) = searchsorted-left
    x0 = np.take_along_axis(kx, i - 1, axis=1)
    x1 = np.take_along_axis(kx, i, axis=1)
    y0 = np.take_along_axis(ky, i - 1, axis=1)
    y1 = np.take_along_axis(ky, i, axis=1)
    w = np.clip((x - x0) / np.maximum(x1 - x0, 1e-6), 0, 1)
    return y0 + w * (y1 - y0)


def render_temps(x: np.ndarray, mu_s: np.ndarray, shift: np.ndarray, ratio: np.ndarray, corr: np.ndarray,
                 t_shrink: float) -> np.ndarray:
    """All (T, 365, C): donor days -> target days (location-scale about the donor's forced monthly mean)."""
    return mu_s + t_shrink * shift + (x - mu_s) * ratio - corr


def render_pr(x: np.ndarray, qs: np.ndarray, qt: np.ndarray, tri: np.ndarray | None) -> np.ndarray:
    """x (T, 365, C) donor pr (mm/day); qs/qt (T, 12, L, C) source/target quantiles per month.
    Multiplicative QDM; tri (12, 365) month blending weights, or None for hard calendar-month blocks."""
    qs = np.maximum.accumulate(np.maximum(qs, 0), axis=2)
    r = (np.maximum(qt, 0) + PR_EPS) / (qs + PR_EPS)
    out = np.zeros_like(x)
    for m in range(12):
        if tri is None:
            sel = np.flatnonzero(MONTH_OF_DOY == m)
            out[:, sel] = x[:, sel] * interp_knots(x[:, sel], qs[:, m], r[:, m])
        else:
            sel = np.flatnonzero(tri[m] > 0)
            xx = x[:, sel]
            out[:, sel] += xx * interp_knots(xx, qs[:, m], r[:, m]) * tri[m, sel][None, :, None]
    return out


__all__ = ["ALL_VARS", "fit_gmt", "shared_residual", "so2_extra", "year_stats", "fit_temp_patterns",
           "fit_pr_quantiles", "select_donors", "render_temps", "render_pr", "month_to_day_matrix",
           "month_triangle_weights"]
