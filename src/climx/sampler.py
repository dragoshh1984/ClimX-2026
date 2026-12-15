"""One compliant emulator: forcing-dependent donor-year sampling + deterministic field adjustment.

Ruling 757634: drawing whole training years of weather with probabilities that depend on the forcing,
then adjusting them deterministically, counts as a SINGLE emulator. Every realization below is one
draw of that emulator; the submission is the unweighted mean of per-realization indices.

  pool        every (series, year) of the training data: historical 1850-2014 + each training SSP 2015-2100
  p(c | t)    sampling probabilities over the pool for target year t, from forcings only
              (GMT-match kNN or kernel, aerosol-pattern similarity, trellis posterior, early-year rule)
  draw        stratified draws per year (each candidate of a uniform K-set used exactly once when N=K)
  adjust      pattern-scaled residual GMT (+ optional local SO2) delta on temperatures, ratio on pr
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .members import ALL_VARS, PR_FLOOR, TEMP_VARS, FoldContext, Spec, matched_years
from .trellis import SHIFTS, decode, emission_loglik


@dataclass
class Pool:
    key: list[str]          # (n,) series key
    u: np.ndarray           # (n,) year index into the combined 1850->2100 series
    g: np.ndarray           # (n,) smoothed true GMT anomaly
    so2: np.ndarray         # (n, C) standardized local SO2
    cal_year: np.ndarray    # (n,)
    ssp: np.ndarray         # (n,) bool, True for SSP-period entries


def build_pool(ctx: FoldContext, so2_by_key: dict[str, np.ndarray]) -> Pool:
    key, u = [], []
    for y in range(ctx.n_hist):
        key.append(ctx.train[0]); u.append(y)
    for k in ctx.train:
        for y in range(ctx.n_hist, len(ctx.gsm[k])):
            key.append(k); u.append(y)
    u = np.array(u)
    g = np.array([ctx.gsm[k][y] for k, y in zip(key, u)])
    so2 = np.stack([so2_by_key[k][y] for k, y in zip(key, u)])
    return Pool(key, u, g, so2, 1850 + u, u >= ctx.n_hist)


def _normalize(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1, keepdims=True)
    if (s <= 0).any():
        raise ValueError("empty sampling distribution for some target year")
    return p / s


def knn_probs(pool: Pool, ghat: np.ndarray, k: int) -> np.ndarray:
    d = np.abs(pool.g[None] - ghat[:, None])
    p = np.zeros_like(d)
    np.put_along_axis(p, np.argsort(d, axis=1)[:, :k], 1.0, axis=1)
    return _normalize(p)


def kernel_probs(pool: Pool, ghat: np.ndarray, h: float) -> np.ndarray:
    return _normalize(np.exp(-0.5 * ((pool.g[None] - ghat[:, None]) / h) ** 2))


def aerosol_reweight(p: np.ndarray, pool: Pool, so2_target: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Down-weight candidates whose local-SO2 pattern differs from the target year's. The scale is the
    p-weighted mean distance per target year, so the reweighting is relative (no fitted constant)."""
    D = ((pool.so2[None] - so2_target[:, None]) ** 2).mean(axis=2)          # (T, n)
    scale = (p * D).sum(axis=1, keepdims=True) + 1e-12
    return _normalize(p * np.exp(-strength * D / scale))


def trellis_probs(ctx: FoldContext, pool: Pool, expected: np.ndarray, scale: np.ndarray,
                  window: int = 4) -> tuple[np.ndarray, dict]:
    """Per training SSP: ROGII drift trellis posterior over shifts away from the GMT-matched year,
    shrunk toward the match by omega, blurred by +-window years, mixed equally across SSPs."""
    index = {(k, int(y)): i for i, (k, y) in enumerate(zip(pool.key, pool.u))}
    T = len(ctx.ghat)
    p = np.zeros((T, len(pool.u)))
    info = {}
    for d in ctx.train:
        ref = np.concatenate([ctx.clim[d]["tas"].mean(1), ctx.clim[d]["pr"].mean(1)], axis=1) / scale
        u0 = matched_years(ctx, d)
        dec = decode(emission_loglik(expected, ref, u0))
        post = dec["omega"] * dec["posterior"]
        post[:, SHIFTS == 0] += 1 - dec["omega"]
        n_years = len(ctx.gsm[d])
        for j, s in enumerate(SHIFTS):
            for w in range(-window, window + 1):
                u = np.clip(u0 + s + w, 0, n_years - 1)
                for t in range(T):
                    y = int(u[t])
                    i = index[(ctx.train[0], y)] if y < ctx.n_hist else index[(d, y)]
                    p[t, i] += post[t, j] / (2 * window + 1)
        info[d] = {"omega": dec["omega"], "gap": dec["gap"],
                   "posterior_mean_abs_mean": float(np.abs(dec["posterior_mean"]).mean())}
    return _normalize(p), info


def early_year_rule(p: np.ndarray, pool: Pool, target_years: np.ndarray, frac: float,
                    last: int = 2017) -> np.ndarray:
    """2015-2017: move `frac` of the mass to the same calendar year of the training SSPs (shared 2015
    start state, ruling 757634)."""
    if frac <= 0:
        return p
    p = p.copy()
    for t, y in enumerate(target_years):
        if y > last:
            break
        same = (pool.cal_year == y) & pool.ssp
        if same.any():
            p[t] = (1 - frac) * p[t] + frac * same / same.sum()
    return p


def draw(p: np.ndarray, n_real: int, seed: int) -> np.ndarray:
    """(n_real, T) pool indices. Stratified per year; strata assigned to realizations by a random
    permutation per year so no realization is systematically 'the nearest'."""
    rng = np.random.default_rng(seed)
    T = p.shape[0]
    out = np.empty((n_real, T), dtype=int)
    cdf = np.cumsum(p, axis=1)
    for t in range(T):
        q = (np.arange(n_real) + rng.random()) / n_real
        picks = np.minimum(np.searchsorted(cdf[t], q * cdf[t, -1]), p.shape[1] - 1)
        out[:, t] = picks[rng.permutation(n_real)]
    return out


def specs_from_draws(ctx: FoldContext, pool: Pool, draws: np.ndarray, aerosol_adjust: bool) -> list[Spec]:
    pat = ctx.pat_aer if aerosol_adjust else ctx.pat_gmt
    specs = []
    for row in draws:
        keys = [pool.key[i] for i in row]
        u = pool.u[row]
        dg = (ctx.ghat - pool.g[row])[:, None, None]                               # (T,1,1)
        delta = {v: pat[v][1][None] * dg for v in ALL_VARS}                         # (T,12,C)
        if aerosol_adjust:
            da = (ctx.so2_target - pool.so2[row])[:, None, :]                       # (T,1,C)
            delta = {v: delta[v] + pat[v][2][None] * da for v in ALL_VARS}
        clim_pr = np.stack([ctx.clim[k]["pr"][y] for k, y in zip(keys, u)])
        add = np.stack([delta[v] for v in TEMP_VARS]).astype(np.float32)
        mult = np.clip(1 + delta["pr"] / np.maximum(clim_pr, PR_FLOOR), 0.5, 2.0).astype(np.float32)
        specs.append(Spec(keys, u, add, mult))
    return specs


def specs_from_split_draws(ctx: FoldContext, pool: Pool, draws_t: np.ndarray,
                           draws_p: np.ndarray) -> list[Spec]:
    """Field-level combination inside ONE emulator: realization r takes its temperature fields from
    donor draws_t[r] and its precipitation from donor draws_p[r], each with its own pattern-scaled
    residual-GMT adjustment. Allowed by ruling 757704 (fields may come from different generators)."""
    if draws_t.shape != draws_p.shape:
        raise ValueError("temperature and precipitation draws must have the same shape")
    temp = specs_from_draws(ctx, pool, draws_t, aerosol_adjust=False)
    prec = specs_from_draws(ctx, pool, draws_p, aerosol_adjust=False)
    return [Spec(t.src_key, t.src_u, t.add, p.mult, pr_key=p.src_key, pr_u=p.src_u)
            for t, p in zip(temp, prec)]


# ---------------------------------------------------------------- shared-start anchors (fitted)
def _std_anomalies(series: np.ndarray, win: int = 21) -> np.ndarray:
    """(Y, C) index series -> per-cell standardized anomalies about a centered running mean."""
    from .emulate import running_mean
    a = series.astype(np.float64) - running_mean(series.astype(np.float64), win, 0)
    sd = a.std(axis=0)
    return np.where(sd > 1e-9, a / np.maximum(sd, 1e-9), 0.0)


def anchor_correlations(index_by_ssp: dict[str, dict[str, np.ndarray]], n_years: int = 20,
                        null_gap: int = 3) -> dict:
    """Year-t cross-scenario agreement of detrended index anomalies, pooled over indices and cells.

    rho[t] = sum z_A z_B / sqrt(sum z_A^2 sum z_B^2) over all (index, cell), averaged over scenario pairs.
    The null pairs year t of A with year t' of B, |t - t'| >= null_gap (same marginal statistics, no
    shared start), which measures the chance spatial correlation from a few large-scale modes."""
    keys = sorted(index_by_ssp)
    if len(keys) < 2:
        raise ValueError("need at least two training scenarios to estimate anchor correlations")
    z = {s: np.concatenate([_std_anomalies(a) for a in index_by_ssp[s].values()], axis=1) for s in keys}

    def corr(x: np.ndarray, y: np.ndarray) -> float:
        return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
    rho = np.array([np.mean([corr(z[a][t], z[b][t]) for a, b in pairs]) for t in range(n_years)])
    null = [corr(z[a][t], z[b][u]) for a, b in pairs for t in range(n_years) for u in range(n_years)
            if abs(t - u) >= null_gap]
    return {"rho": rho, "null_mean": float(np.mean(null)), "null_sd": float(np.std(null)),
            "n_pairs": len(pairs)}


def fit_anchor_decay(rho: np.ndarray) -> tuple[float, float]:
    """Least-squares fit rho_t = rho0 * r**t, rho0 in [0, 1], r in [0, 0.99] (grid over r, closed form rho0)."""
    t = np.arange(len(rho))
    best = (np.inf, 0.0, 0.0)
    for r in np.linspace(0.0, 0.99, 100):
        b = r ** t
        rho0 = float(np.clip((b * rho).sum() / (b * b).sum(), 0.0, 1.0))
        sse = float(((rho - rho0 * b) ** 2).sum())
        if sse < best[0]:
            best = (sse, rho0, float(r))
    return best[1], best[2]


def anchor_fracs(rho0: float, r: float, m: int, null_sd: float, n_years: int = 20) -> np.ndarray:
    """Optimal share of draws on the m same-year donors: f = m rho / (1 + (m - 1) rho).

    Derivation: predictor mu + f * bbar, where bbar is the mean anomaly of m exchangeable same-year
    donors with pairwise and truth correlation rho; MSE(f) = s2 (1 - 2 f rho + f^2 (1 + (m-1) rho) / m).
    Years whose fitted rho is below 2 null sd (not distinguishable from chance) get f = 0."""
    rho_t = rho0 * r ** np.arange(n_years)
    f = m * rho_t / (1 + (m - 1) * rho_t)
    return np.where(rho_t > 2 * null_sd, np.clip(f, 0.0, 1.0), 0.0)


def anchor_rule(p: np.ndarray, pool: Pool, target_years: np.ndarray, fracs: np.ndarray) -> np.ndarray:
    """Per-year version of early_year_rule: target year index t moves fracs[t] of its mass onto the
    same calendar year of the training SSPs."""
    p = p.copy()
    for t, f in enumerate(fracs):
        if f <= 0:
            continue
        same = (pool.cal_year == target_years[t]) & pool.ssp
        if not same.any():
            raise ValueError(f"no same-year donors for {target_years[t]}")
        p[t] = (1 - f) * p[t] + f * same / same.sum()
    return p
