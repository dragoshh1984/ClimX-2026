"""Parametric stochastic weather generator conditioned on emulated global temperature (guide catalog rank 5;
MESMER/Richardson-type). Per cell, independently: the indices are univariate per variable and computed per
cell, so cross-variable and spatial coherence do not change the expected index (they only matter for a
single realization's maps).

Temperatures (tas, tasmax, tasmin), each:
    x(y, d) = mu(d, G_y) + sd(d, G_y) * Qz_m(Phi(g(y, d)))
    mu, |residual| : 3 harmonics of day of year, each coefficient linear in G (14 regressors, least squares)
    Qz_m           : empirical quantile function of the standardized residual, per calendar month (its tails)
    g              : unit-variance Gaussian AR(3) per season, Yule-Walker on the normal scores
Precipitation:
    occurrence (pr >= 1 mm/day): 2-state Markov chain, p01 and p11 per month linear in G (weighted LS)
    wet amount: log(pr) = mu_m(G) + sd_m * Qa_m(Phi(a)),  a = AR(1) Gaussian along consecutive wet days
    dry days: the cell-month mean of sub-1 mm amounts (keeps Rx5day's drizzle contribution)
G = the fold's emulated GMT (two-box), the same input as pangolin's donor kernel. Everything is fitted on the
fold's training rows only (historical + training SSPs).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from .members import MONTH_OF_DOY

TEMPS = ("tas", "tasmax", "tasmin")
SEASON_OF_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])   # DJF, MAM, JJA, SON
P_GRID = ndtr(np.linspace(-3.9, 3.9, 157))                         # quantile grid (normal-score spacing)
WET = 1.0
N_AR = 3


def _design(g: np.ndarray) -> np.ndarray:
    """(Y*365, 14): harmonics (1, cos/sin k=1..3) and the same times G, row-major (year, day)."""
    d = np.arange(365) * 2 * np.pi / 365
    h = np.stack([np.ones(365)] + [f(k * d) for k in (1, 2, 3) for f in (np.cos, np.sin)], axis=1)  # (365, 7)
    H = np.tile(h, (len(g), 1))
    return np.concatenate([H, H * np.repeat(g, 365)[:, None]], axis=1)


def _normal_scores(z: np.ndarray, month: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z (N, C) -> Gaussian scores per calendar month and cell, plus the quantile table Q (12, P, C)."""
    out = np.empty_like(z)
    Q = np.empty((12, len(P_GRID), z.shape[1]), np.float32)
    for m in range(12):
        sel = month == m
        zm = z[sel]
        r = np.argsort(np.argsort(zm, axis=0, kind="stable"), axis=0, kind="stable")
        out[sel] = ndtri((r + 0.5) / len(zm))
        Q[m] = np.quantile(zm, P_GRID, axis=0)
    return out, Q


TAU_SLOW = 30.0   # days, the slow intra-annual component (blocking / soil-moisture memory)


def _yule_walker_from(rho: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """rho (p+1, C) autocorrelations at lags 0..p -> AR(p) phi (p, C), innovation sd (C,)."""
    C = rho.shape[1]
    R = np.empty((C, p, p))
    for i in range(p):
        for j in range(p):
            R[:, i, j] = rho[abs(i - j)]
    f = np.linalg.solve(R + 1e-6 * np.eye(p), rho[1:].T[..., None])[..., 0]
    return f.T, np.sqrt(np.clip(1 - np.sum(f * rho[1:].T, axis=1), 0.02, 1.0))


def _persistence(gs: np.ndarray, season_t: np.ndarray, p: int) -> dict[str, np.ndarray]:
    """Three Gaussian components, g = sqrt(wy) Y + sqrt(1 - wy) (sqrt(ws) S + sqrt(1 - ws) F):
    Y yearly AR(1) across years (constant within a year), S daily AR(1) with tau = TAU_SLOW, F AR(p) per season.
    gs (Y, 365, C) normal scores. wy from the variance of annual means beyond what daily persistence explains;
    ws (per season) from the within-year lag-20 autocorrelation; F fitted to the remaining lag-1..p correlation."""
    Yn, T, C = gs.shape
    ym = gs.mean(axis=1)                                                  # (Y, C)
    w = gs - ym[:, None]                                                  # within-year anomalies
    lags = np.arange(1, 61)
    var_w = np.mean(w * w, axis=(0, 1))
    rho_w = np.array([np.mean(w[:, k:] * w[:, :-k], axis=(0, 1)) for k in lags]) / var_w  # (60, C)
    from_daily = (1 + 2 * np.sum(np.clip(rho_w, 0, None) * (1 - lags[:, None] / 365), axis=0)) / 365
    wy = np.clip((ym.var(axis=0) - from_daily) / np.maximum(1 - from_daily, 1e-3), 0.0, 0.5)
    ry = np.clip(np.mean((ym[1:] - ym.mean(0)) * (ym[:-1] - ym.mean(0)), axis=0) / np.maximum(ym.var(axis=0), 1e-9), 0.0, 0.9)
    phi, isd, ws = np.zeros((4, p, C)), np.ones((4, C)), np.zeros((4, C))
    for s in range(4):
        days = np.flatnonzero(season_t == s)
        rho = {}
        for k in list(range(p + 1)) + [20]:
            d = days[days >= k]
            rho[k] = np.mean(w[:, d] * w[:, d - k], axis=(0, 1)) / np.maximum(np.mean(w[:, d] ** 2, axis=(0, 1)), 1e-9)
        ws[s] = np.clip(rho[20] / np.exp(-20 / TAU_SLOW), 0.0, 0.6)
        rf = np.stack([np.ones(C)] + [(rho[k] - ws[s] * np.exp(-k / TAU_SLOW)) / np.maximum(1 - ws[s], 1e-3)
                                      for k in range(1, p + 1)])
        phi[s], isd[s] = _yule_walker_from(np.clip(rf, -0.99, 0.99), p)
    return {"phi": phi.astype(np.float32), "isd": isd.astype(np.float32), "ws": ws.astype(np.float32),
            "wy": wy.astype(np.float32), "ry": ry.astype(np.float32)}


def _wls_line(rate: np.ndarray, wt: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per (month, cell): weighted least squares rate ~ a + b g over years. rate, wt (Y, 12, C); g (Y,)."""
    w = wt + 1e-9
    gw = (w * g[:, None, None]).sum(0) / w.sum(0)
    rw = (w * rate).sum(0) / w.sum(0)
    b = (w * (g[:, None, None] - gw) * (rate - rw)).sum(0) / np.maximum((w * (g[:, None, None] - gw) ** 2).sum(0), 1e-9)
    return (rw - b * gw).astype(np.float32), b.astype(np.float32)


AMAX_FACTOR = 1.5   # generated daily precipitation <= 1.5 x the cell's training maximum of that calendar month


def add_amax(model: "WGen", pr_rows: list[np.ndarray]) -> None:
    """Attach the training monthly maximum of pr (12, C) to a model fitted before the cap existed.
    pr_rows: the same training rows the model was fitted on, each (Y, 365, C) mm/day."""
    amax = np.zeros((12, pr_rows[0].shape[2]), np.float32)
    for a in pr_rows:
        for m in range(12):
            np.maximum(amax[m], np.asarray(a[:, MONTH_OF_DOY == m]).max(axis=(0, 1)), out=amax[m])
    model.pr["amax"] = amax


# v16 sub-1 mm amounts. R95p's threshold is the 1961-1990 day-of-year 95th percentile of ALL days, so in arid cells it
# is below 1 mm and real drizzle days exceed it; a constant per-month drizzle never does (probe 2026-11-27, SSP1-2.6
# held out, hist wet fraction < 0.5 %: R95p truth 10.2, v15 1.7, pangolin 11.0; 325 of the 415 cells < 2 % are EAN).
DQ_K = 32   # dry-day amount quantiles per (month, cell), at levels (k + 0.5) / DQ_K


def add_drizzle(model: "WGen", pr_rows: list[np.ndarray]) -> None:
    """Attach model.pr["dq"] (12, DQ_K, C) float32: quantiles of the training dry-day (< WET) amounts per month and
    cell; cells never dry in a month get 0. pr_rows: the training rows, each (Y, 365, C) mm/day."""
    lv = (np.arange(DQ_K) + 0.5) / DQ_K
    C = pr_rows[0].shape[2]
    dq = np.zeros((12, DQ_K, C), np.float32)
    for m in range(12):
        sel = MONTH_OF_DOY == m
        x = np.concatenate([np.asarray(a[:, sel], np.float32).reshape(-1, C) for a in pr_rows])
        x[x >= WET] = np.nan
        dq[m] = np.clip(np.nan_to_num(np.nanquantile(x, lv, axis=0)), 0.0, WET)
    model.pr["dq"] = dq


RL_BINS = np.array([1, 2, 3, 4, 6, 9, 14, 21, 31, 46, 10 ** 9])  # run length >= RL_BINS[i] -> bin i
RL_NB = len(RL_BINS) - 1


def _rl_bin(run: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(RL_BINS, run, side="right") - 1, 0, RL_NB - 1)


def add_runlength(model: "WGen", pr_rows: list[np.ndarray], g_rows: list[np.ndarray]) -> None:
    """v4 occurrence: run-length (semi-Markov) chain. p(wet tomorrow | today wet?, length of the current run, month),
    pooled over the training rows (12, 2*RL_NB, C); forcing enters as the logit shift of the fitted first-order
    lines at G relative to the training mean G (see simulate). Probe 2026-11-26 (300 hist cells): annual CDD
    48.5 (order-1) / 52.4 (run-length) vs 54.3 observed; CWD 11.2 / 11.8 vs 11.8.
    pr_rows: the training rows the model was fitted on, each (Y, 365, C) mm/day; g_rows: their G (Y,)."""
    C = pr_rows[0].shape[2]
    n = np.zeros((12, 2 * RL_NB, C)); k = np.zeros_like(n)
    for a in pr_rows:
        w = np.asarray(a) >= WET
        Y = w.shape[0]
        flat = w.reshape(Y * 365, C)
        run = np.ones(C, np.int64)
        cols = np.arange(C)
        mon = np.tile(MONTH_OF_DOY, Y)
        for t in range(1, Y * 365):
            st = flat[t - 1].astype(np.int64) * RL_NB + _rl_bin(run)
            m = mon[t]
            n[m, st, cols] += 1.0             # one entry per cell: plain fancy-index add is exact
            k[m, st, cols] += flat[t]
            run = np.where(flat[t] == flat[t - 1], run + 1, 1)
    p = np.where(n >= 5, k / np.maximum(n, 1), np.nan)
    for s in range(2 * RL_NB):          # sparse bins inherit the previous (shorter) bin of the same branch
        if s % RL_NB:
            p[:, s] = np.where(np.isnan(p[:, s]), p[:, s - 1], p[:, s])
    for s in range(2 * RL_NB):          # still empty (bin 0 never visited): the branch's pooled first-order rate
        br = slice(0, RL_NB) if s < RL_NB else slice(RL_NB, 2 * RL_NB)
        pooled = k[:, br].sum(1) / np.maximum(n[:, br].sum(1), 1)
        p[:, s] = np.where(np.isnan(p[:, s]), pooled, p[:, s])
    model.pr["rl"] = np.clip(p, 0.005, 0.995).astype(np.float32)
    # v13: the unclipped table, clipped at simulate time by rl_floor. The 0.005 floor breaks long dry seasons: a run of
    # 100+ dry days with an observed 0/n wet rate still gets 0.5%/day, so CDD came out ~10 days short in NES, SAM, SAH,
    # ARP, WSAF. Probe 2026-11-27 (300 longest-CDD hist cells): CDD 148.5 (0.005) / 160.7 (1e-4) vs 161.6 observed.
    model.pr["rl_raw"] = p.astype(np.float32)
    model.pr["rl_gbar"] = np.full((1, C), float(np.concatenate(g_rows).mean()), np.float32)


def add_pr_sdg(model: "WGen", pr_rows: list[np.ndarray], g_rows: list[np.ndarray]) -> None:
    """v14: the wet-day log-amount spread follows G. Per (month, cell): yearly RMS of the residual from the fitted mu(G)
    line, WLS line on G (weights = wet days - 1), stored relative to its value at the training mean G, so the pooled
    sd and the standardized shape Q stay as fitted: sd(G) = sd * max(1 + b_rel (G - gbar), 0.5).
    Probe 2026-11-27 (1500 cells, training rows of the ssp126 fold): over SSP1-2.6's late-early dG the annual wet-day
    log-amount mean rises +0.005..+0.012 but q99 +0.022..+0.032 (by wet-fraction quintile); the residual spread rises
    +0.7..+1.5 %. A mean-only line gives q99 the mean's change (R95p trend +7.6 vs truth +36 in the wettest fifth).
    Spell-bank scores (add_spellbank) were built with the constant sd and are not rebuilt."""
    pp = model.pr
    C = pp["sd"].shape[1]
    g = np.concatenate(g_rows).astype(np.float64)
    num = np.zeros((len(g), 12, C)); cnt = np.zeros((len(g), 12, C))
    y0 = 0
    for a in pr_rows:
        Y = a.shape[0]
        for m in range(12):
            sel = MONTH_OF_DOY == m
            x = np.asarray(a[:, sel], np.float64)
            wet = x >= WET
            r = np.log(np.maximum(x, WET)) - (pp["mu"][0][m] + pp["mu"][1][m] * g[y0:y0 + Y, None, None])
            num[y0:y0 + Y, m] = np.where(wet, r * r, 0.0).sum(1)
            cnt[y0:y0 + Y, m] = wet.sum(1)
        y0 += Y
    ysd = np.sqrt(num / np.maximum(cnt, 1))
    w = np.maximum(cnt - 1, 0)
    a0, b = _wls_line(ysd, w, g)
    gbar = ((w * g[:, None, None]).sum(0) / np.maximum(w.sum(0), 1e-9)).astype(np.float32)   # (12, C)
    at = a0 + b * gbar
    pp["sdg_b"] = np.where(at > 0.05, b / np.maximum(at, 1e-6), 0.0).astype(np.float32)
    pp["sdg_gbar"] = gbar


# v5 wet-amount model: spell bank. Per cell, season and spell length (1..16 exact, bin 16 = >= 17 days), SB_K
# normal-score sequences of real training wet spells (reservoir sample). A simulated spell copies one sequence of its
# own length, so within-spell dependence (heavy days clustering, position in the spell, tail dependence) is the
# observed one; days 17+ of a long spell continue as AR(1). Probe 2026-11-27 (300 hist cells, observed occurrence):
# annual Rx5day 58.9 (AR(1), v1-v4) / 62.3 (bank) vs 62.7 observed; SDII and R10mm unchanged.
SB_K = 32
SB_NB = 17
SB_LEN = np.array(list(range(1, 17)) + [16])
SB_OFF = np.concatenate([[0], np.cumsum(SB_K * SB_LEN)[:-1]])     # row offset of each length bin inside a season
SB_SEASON = int(SB_K * SB_LEN.sum())                              # rows per season


def _amount_scores(pr: np.ndarray, g: np.ndarray, pp: dict) -> np.ndarray:
    """(Y, 365, C) mm/day -> the normal scores the simulator would need to reproduce the wet amounts: invert
    log(pr) = mu(G) + sd * Q(Phi(a)) through the fitted monthly quantile function. Dry days -> 0."""
    Y, _, C = pr.shape
    out = np.zeros(pr.shape, np.float32)
    ps = ndtri(P_GRID)
    for m in range(12):
        sel = MONTH_OF_DOY == m
        x = pr[:, sel]
        r = (np.log(np.maximum(x, WET)) - (pp["mu"][0][m] + pp["mu"][1][m] * g[:, None, None])) / pp["sd"][m]
        z = np.zeros(x.shape, np.float32)
        for c in range(C):
            q = np.maximum.accumulate(pp["Q"][m][:, c])
            z[..., c] = np.interp(r[..., c], q, ps)
        out[:, sel] = np.where(x >= WET, z, 0.0)
    return out


def add_spellbank(model: "WGen", pr_rows: list[np.ndarray], g_rows: list[np.ndarray], seed: int = 0) -> None:
    """Attach model.pr["sb"] (4 * SB_SEASON, C) float16. pr_rows / g_rows: the training rows the model was fitted
    on, each (Y, 365, C) mm/day with its G (Y,); spells may cross year ends inside a row, not between rows."""
    rng = np.random.default_rng(seed)
    pp = model.pr
    C = pr_rows[0].shape[2]
    cols = np.arange(C)
    bank = np.zeros((4 * SB_SEASON, C), np.float32)
    cnt = np.zeros((4, SB_NB, C), np.int64)
    for a, g in zip(pr_rows, g_rows):
        x = np.asarray(a, np.float32)
        Y = x.shape[0]
        z = _amount_scores(x, np.asarray(g, np.float64), pp).reshape(Y * 365, C)
        w = (x >= WET).reshape(Y * 365, C)
        seas = SEASON_OF_MONTH[np.tile(MONTH_OF_DOY, Y)]
        run = np.zeros(C, np.int64)
        for t in range(Y * 365 + 1):
            wt = w[t] if t < Y * 365 else np.zeros(C, bool)
            end = (run > 0) & ~wt
            if end.any():
                c = cols[end]
                L = run[end]
                st = t - L
                s = seas[st]
                b = np.minimum(L, SB_NB) - 1
                n = cnt[s, b, c] + 1
                cnt[s, b, c] = n
                slot = np.where(n <= SB_K, n - 1, rng.integers(0, np.iinfo(np.int64).max, len(n)) % n)
                keep = slot < SB_K
                c, L, st, s, b, slot = c[keep], L[keep], st[keep], s[keep], b[keep], slot[keep]
                base = s * SB_SEASON + SB_OFF[b] + slot * SB_LEN[b]
                for j in range(16):
                    k = L > j
                    if not k.any():
                        break
                    bank[base[k] + j, c[k]] = z[st[k] + j, c[k]]
            run = np.where(wt, run + 1, 0)
    rho = pp["rho"]
    for s in range(4):
        for b in range(SB_NB - 1, -1, -1):
            lb = SB_LEN[b]
            o = s * SB_SEASON + SB_OFF[b]
            n = np.minimum(cnt[s, b], SB_K)
            empty = n == 0
            if empty.any():
                if b == SB_NB - 1:      # no >= 17-day spell in this cell-season: AR(1) sequences with the fitted rho
                    e = rng.standard_normal((SB_K, lb, C)).astype(np.float32)
                    for j in range(1, lb):
                        e[:, j] = rho[s] * e[:, j - 1] + np.sqrt(1 - rho[s] ** 2) * e[:, j]
                    src = e
                else:                   # no spell of exactly this length: the first lb days of the next-longer bin
                    ob = s * SB_SEASON + SB_OFF[b + 1]
                    src = bank[ob:ob + SB_K * SB_LEN[b + 1]].reshape(SB_K, SB_LEN[b + 1], C)[:, :lb]
                blk = bank[o:o + SB_K * lb].reshape(SB_K, lb, C)
                blk[:, :, empty] = src[:, :, empty]
                n = np.where(empty, SB_K, n)
            part = n < SB_K             # fewer than SB_K spells seen: fill the free slots by resampling seen ones
            if part.any():
                blk = bank[o:o + SB_K * lb].reshape(SB_K, lb, C)
                for k in range(SB_K):
                    fill = part & (k >= n)
                    if fill.any():
                        pick = rng.integers(0, np.iinfo(np.int64).max, C) % np.maximum(n, 1)
                        blk[k, :, fill] = blk[pick[fill], :, cols[fill]]
    model.pr["sb"] = bank.astype(np.float16)


def add_tcorr(model: "WGen", temp_rows: list[dict[str, np.ndarray]], g_rows: list[np.ndarray]) -> None:
    """v6: cross-variable correlation of the temperature residuals. v1-v5 simulated tas, tasmax and tasmin
    independently and then clipped tasmax >= tas >= tasmin; check 2026-11-27 (300 cells): 27 % of days clipped,
    daily-anomaly corr tas-tasmax 0.39 (observed 0.95), tasmax-tasmin 0.13 (0.82), DTR 7.7 vs 5.6 K.
    Fits the lag-0 correlation of the standardized residuals z_v = (x_v - mu_v(G)) / sd_v(G) per season and cell and
    stores Cholesky factors: model.temp["L"] (4, 3, 3, C) per season, model.temp["Ly"] (3, 3, C) all-year (for the
    yearly / slow components). temp_rows: [{v: (Y, 365, C)}] the training rows, g_rows: their G (Y,)."""
    C = temp_rows[0]["tas"].shape[2]
    S = np.zeros((4, 3, 3, C)); n = np.zeros(4)
    season_d = SEASON_OF_MONTH[MONTH_OF_DOY]
    for f, g in zip(temp_rows, g_rows):
        X = _design(np.asarray(g, np.float64))
        z = []
        for v in TEMPS:
            P = model.temp[v]
            y = np.asarray(f[v], np.float64).reshape(-1, C)
            sd = np.maximum(X @ P["acoef"], 0.05) * np.sqrt(np.pi / 2)
            z.append(((y - X @ P["coef"]) / sd).reshape(-1, 365, C))
        for se in range(4):
            sel = season_d == se
            zz = [a[:, sel].reshape(-1, C) for a in z]
            for i in range(3):
                for j in range(3):
                    S[se, i, j] += (zz[i] * zz[j]).sum(0)
            n[se] += zz[0].shape[0]
        del z
    def chol(cov: np.ndarray) -> np.ndarray:          # (3, 3, C) covariance -> (3, 3, C) Cholesky of the correlation
        d = np.sqrt(np.maximum(np.einsum("iic->ic", cov), 1e-9))
        r = cov / (d[:, None] * d[None, :])
        r = 0.99 * r + 0.01 * np.eye(3)[..., None]
        return np.linalg.cholesky(r.transpose(2, 0, 1)).transpose(1, 2, 0)
    model.temp["L"] = np.stack([chol(S[se] / n[se]) for se in range(4)]).astype(np.float32)
    model.temp["Ly"] = chol(S.sum(0) / n.sum()).astype(np.float32)


def build_zbank(model: "WGen", temp_rows: list[dict[str, np.ndarray]], g_rows: list[np.ndarray],
                out: np.ndarray) -> None:
    """v8: write the training years' standardized temperature residuals z_v = (x_v - mu_v(G)) / sd_v(G) into
    out (3, sum Y, 365, C) (float16 memmap), rows in temp_rows order, variables in TEMPS order."""
    y0 = 0
    for f, g in zip(temp_rows, g_rows):
        X = _design(np.asarray(g, np.float64))
        Y = len(g)
        for i, v in enumerate(TEMPS):
            P = model.temp[v]
            y = np.asarray(f[v], np.float64).reshape(-1, out.shape[-1])
            sd = np.maximum(X @ P["acoef"], 0.05) * np.sqrt(np.pi / 2)
            out[i, y0:y0 + Y] = ((y - X @ P["coef"]) / sd).reshape(Y, 365, -1).astype(np.float16)
        y0 += Y


def sanitize(model: "WGen") -> int:
    """Models fitted before 2026-11-26 07:40 have NaN pr spread in months with no wet training day (nanstd of an
    empty set); the generator still draws rare wet days there (p01 >= 0.005), which made those days NaN.
    Replace with the 0.05 floor the fit uses. Returns the number of entries fixed; idempotent."""
    sd = model.pr["sd"]
    bad = ~np.isfinite(sd)
    sd[bad] = 0.05
    return int(bad.sum())


@dataclass
class WGen:
    temp: dict          # var -> {"coef": (14, C), "acoef": (14, C), "Q": (12, P, C), "phi": (4, p, C), "isd": (4, C)}
    pr: dict            # "p01"/"p11": (a, b) each (12, C); "mu": (a, b); "sd": (12, C); "Q": (12, P, C);
                        # "rho": (4, C); "drizzle": (12, C); "amax": (12, C) training monthly max (wet-amount cap)

    @classmethod
    def fit(cls, series: list[tuple[dict[str, np.ndarray], np.ndarray]]) -> "WGen":
        """series: [(fields var -> (Y, 365, C), G (Y,)), ...] training rows."""
        month = np.tile(MONTH_OF_DOY, sum(len(g) for _, g in series))
        season_t = SEASON_OF_MONTH[MONTH_OF_DOY]
        g_all = np.concatenate([g for _, g in series])
        X = _design(g_all)
        XtX_inv_Xt = np.linalg.solve(X.T @ X, X.T)                                      # (14, N)
        temp = {}
        for v in TEMPS:
            y = np.concatenate([f[v].reshape(-1, f[v].shape[-1]) for f, _ in series]).astype(np.float64)
            coef = XtX_inv_Xt @ y
            e = y - X @ coef
            acoef = XtX_inv_Xt @ np.abs(e)
            sd = np.maximum(X @ acoef, 0.05) * np.sqrt(np.pi / 2)
            z = (e / sd).astype(np.float32)
            gs, Q = _normal_scores(z, month)
            temp[v] = {"coef": coef.astype(np.float32), "acoef": acoef.astype(np.float32), "Q": Q,
                       **_persistence(gs.reshape(-1, 365, gs.shape[1]), season_t, N_AR)}
            del y, e, z, gs
        pr = np.concatenate([f["pr"] for f, _ in series]).astype(np.float32)          # (Y, 365, C)
        wet = pr >= WET
        Y, _, C = pr.shape
        prev = np.concatenate([wet[:, :1], wet[:, :-1]], axis=1)
        n0 = np.zeros((Y, 12, C)); n01 = np.zeros_like(n0); n1 = np.zeros_like(n0); n11 = np.zeros_like(n0)
        for m in range(12):
            sel = MONTH_OF_DOY == m
            n0[:, m] = (~prev[:, sel]).sum(1); n01[:, m] = (~prev[:, sel] & wet[:, sel]).sum(1)
            n1[:, m] = prev[:, sel].sum(1); n11[:, m] = (prev[:, sel] & wet[:, sel]).sum(1)
        p01 = _wls_line(n01 / np.maximum(n0, 1), n0, g_all)
        p11 = _wls_line(n11 / np.maximum(n1, 1), n1, g_all)
        lw = np.where(wet, np.log(np.maximum(pr, WET)), np.nan)
        cnt = np.zeros((Y, 12, C)); mlog = np.zeros_like(cnt); driz = np.zeros((12, C))
        for m in range(12):
            sel = MONTH_OF_DOY == m
            cnt[:, m] = wet[:, sel].sum(1)
            mlog[:, m] = np.nan_to_num(np.nanmean(lw[:, sel], axis=1))
            dz = np.where(~wet[:, sel], pr[:, sel], np.nan)
            driz[m] = np.nan_to_num(np.nanmean(dz, axis=(0, 1)))
        mu = _wls_line(mlog, cnt, g_all)
        za = np.full(pr.shape, np.nan, np.float32)
        sd_m = np.zeros((12, C), np.float32)
        Qa = np.zeros((12, len(P_GRID), C), np.float32)
        ga = np.zeros(pr.shape, np.float32)
        for m in range(12):
            sel = MONTH_OF_DOY == m
            r = lw[:, sel] - (mu[0][m] + mu[1][m] * g_all[:, None, None])               # (Y, nd, C)
            sd_m[m] = np.maximum(np.nan_to_num(np.nanstd(r, axis=(0, 1)), nan=0.05), 0.05)  # never-wet months: no residuals
            r = r / sd_m[m]
            za[:, sel] = r
            flat = r.reshape(-1, C)
            Qa[m] = np.nan_to_num(np.nanquantile(flat, P_GRID, axis=0))
            rk = np.argsort(np.argsort(np.where(np.isnan(flat), np.inf, flat), axis=0, kind="stable"), axis=0, kind="stable")
            nv = np.maximum((~np.isnan(flat)).sum(0), 1)
            ga[:, sel] = np.where(np.isnan(flat), 0.0, ndtri(np.clip((rk + 0.5) / nv, 1e-6, 1 - 1e-6))).reshape(r.shape)
        both = wet[:, 1:] & wet[:, :-1]
        rho = np.zeros((4, C), np.float32)
        season = SEASON_OF_MONTH[MONTH_OF_DOY[1:]]
        for s in range(4):
            sel = season == s
            b = both[:, sel]
            num = (ga[:, 1:][:, sel] * ga[:, :-1][:, sel] * b).sum((0, 1))
            rho[s] = np.clip(num / np.maximum(b.sum((0, 1)), 1), 0.0, 0.95)
        amax = np.stack([pr[:, MONTH_OF_DOY == m].max(axis=(0, 1)) for m in range(12)]).astype(np.float32)
        return cls(temp, {"p01": p01, "p11": p11, "mu": mu, "sd": sd_m, "Q": Qa, "rho": rho, "drizzle": driz,
                          "amax": amax})

    def simulate(self, g: np.ndarray, rng: np.random.Generator, n_rep: int = 1,
                 occ: str = "markov", amt: str = "ar1", tcorr: bool = False,
                 zbank: np.ndarray | None = None, zpick: np.ndarray | None = None,
                 antithetic: bool = False, rl_floor: float = 0.005,
                 pr_sdg: bool = False, drizzle: str = "mean") -> list[dict[str, np.ndarray]]:
        """g (Y,) GMT of the target years -> n_rep realizations, each var -> (Y, 365, C) float32.
        occ: "markov" (first-order chain, v1-v3) or "runlength" (v4, needs add_runlength); same random streams.
        amt: "ar1" (AR(1) normal scores along consecutive wet days, v1-v4) or "bank" (v5 spell bank, needs
        add_spellbank); the bank's draws come after every other stream, so occurrence is unchanged.
        tcorr: v6, the three temperatures' random streams are correlated (add_tcorr) instead of independent.
        zbank: v8, (3, Ytr, 365, C) standardized training residuals (build_zbank): each simulated year copies one
        whole training year's joint (tas, tasmax, tasmin) anomaly sequence, rescaled by mu(G), sd(G) of the target
        year (replaces the AR(3) temperature processes; overrides tcorr).
        zpick: v10, (Y, n_rep) bank-year indices chosen by the caller (stratified: without replacement across all
        realizations of a target year) instead of iid draws.
        rl_floor: v13, run-length probabilities are clipped to [rl_floor, 1 - rl_floor] (0.005 = v4-v12, uses the
        stored table; any other value needs pr["rl_raw"]).
        pr_sdg: v14, wet-day log-amount spread sd(G) (add_pr_sdg) instead of the constant per-month sd.
        drizzle: "mean" (v1-v15, dry days = the cell-month mean sub-1 mm amount) or "draw" (v16, iid draws from the
        training dry-day amount quantiles, add_drizzle).
        antithetic: v10, realizations r and r + n_rep/2 use mirrored precipitation draws (u -> 1 - u, eps -> -eps,
        bank slot k -> SB_K - 1 - k); every realization is still a draw of the same generator."""
        Y = len(g)
        C = self.pr["sd"].shape[1]
        X = _design(g)
        T = Y * 365
        month = np.tile(MONTH_OF_DOY, Y)
        season = SEASON_OF_MONTH[month]
        out = [dict() for _ in range(n_rep)]
        if zbank is not None:
            pick = rng.integers(0, zbank.shape[1], (Y, n_rep)) if zpick is None else zpick
            for i, v in enumerate(TEMPS):
                P = self.temp[v]
                mu, sd = X @ P["coef"], np.maximum(X @ P["acoef"], 0.05) * np.sqrt(np.pi / 2)    # (T, C)
                zr = zbank[i][pick].astype(np.float32)                                         # (Y, R, 365, C)
                for r in range(n_rep):
                    out[r][v] = (mu + sd * zr[:, r].reshape(T, C)).reshape(Y, 365, C).astype(np.float32)
                del zr
        elif tcorr:
            self._temps_joint(X, g, rng, n_rep, month, season, out)
        for v in (() if (tcorr or zbank is not None) else TEMPS):
            P = self.temp[v]
            mu, sd = X @ P["coef"], np.maximum(X @ P["acoef"], 0.05) * np.sqrt(np.pi / 2)    # (T, C)
            gs = np.zeros((T, n_rep, C), np.float32)
            hist = np.zeros((N_AR, n_rep, C), np.float32)
            eps = rng.standard_normal((T, n_rep, C), dtype=np.float32)
            eps_s = rng.standard_normal((T, n_rep, C), dtype=np.float32)
            phi, isd, ws = P["phi"], P["isd"], P["ws"]
            a_s = np.float32(np.exp(-1 / TAU_SLOW))
            slow = rng.standard_normal((n_rep, C), dtype=np.float32)
            yr = np.zeros((Y, n_rep, C), np.float32)
            yr[0] = rng.standard_normal((n_rep, C), dtype=np.float32)
            for y in range(1, Y):
                yr[y] = P["ry"] * yr[y - 1] + np.sqrt(1 - P["ry"] ** 2) * rng.standard_normal((n_rep, C), dtype=np.float32)
            for t in range(T):
                s = season[t]
                x = isd[s] * eps[t]
                for k in range(N_AR):
                    x = x + phi[s, k] * hist[k]
                hist = np.roll(hist, 1, axis=0)
                hist[0] = x
                slow = a_s * slow + np.sqrt(1 - a_s ** 2) * eps_s[t]
                gs[t] = np.sqrt(ws[s]) * slow + np.sqrt(1 - ws[s]) * x
            gs = np.sqrt(P["wy"]) * np.repeat(yr, 365, axis=0) + np.sqrt(1 - P["wy"]) * gs
            z = _quantile_map(gs, month, P["Q"])
            for r in range(n_rep):
                out[r][v] = (mu + sd * z[:, r]).reshape(Y, 365, C).astype(np.float32)
        pp = self.pr
        gm = np.repeat(g, 365)
        p01 = np.clip(pp["p01"][0][month] + pp["p01"][1][month] * gm[:, None], 0.005, 0.995)
        p11 = np.clip(pp["p11"][0][month] + pp["p11"][1][month] * gm[:, None], 0.005, 0.995)
        u = rng.random((T, n_rep, C), dtype=np.float32)
        eps = rng.standard_normal((T, n_rep, C), dtype=np.float32)
        if antithetic:
            if n_rep % 2:
                raise ValueError("antithetic=True needs an even n_rep")
            h = n_rep // 2
            u[:, h:] = 1.0 - u[:, :h]
            eps[:, h:] = -eps[:, :h]
        wet = np.zeros((T, n_rep, C), bool)
        ga = np.zeros((T, n_rep, C), np.float32)
        state = u[0] < p01[0]
        a = eps[0]
        if occ == "runlength":
            if "rl" not in pp:
                raise ValueError("occ='runlength' needs WGen.pr['rl'] (add_runlength)")
            if rl_floor == 0.005:
                rl_tab = pp["rl"]
            elif "rl_raw" in pp:
                rl_tab = np.clip(pp["rl_raw"], rl_floor, 1 - rl_floor)
            else:
                raise ValueError("rl_floor != 0.005 needs WGen.pr['rl_raw'] (rebuild with add_runlength)")
            lg = lambda q: np.log(q / (1 - q))  # noqa: E731
            gbar = pp["rl_gbar"][0]                                              # (C,)
            p01b = np.clip(pp["p01"][0] + pp["p01"][1] * gbar, 0.005, 0.995)   # (12, C) at the training mean G
            p11b = np.clip(pp["p11"][0] + pp["p11"][1] * gbar, 0.005, 0.995)
            run = np.ones((n_rep, C), np.int64)
            cols = np.arange(C)
        elif occ != "markov":
            raise ValueError(f"unknown occ {occ!r}")
        for t in range(T):
            if t and occ == "runlength":
                m = month[t]
                st = state.astype(np.int64) * RL_NB + _rl_bin(run)                      # (n_rep, C)
                base = rl_tab[m][st, cols]
                shift = np.where(state, lg(p11[t]) - lg(p11b[m]), lg(p01[t]) - lg(p01b[m]))
                newstate = u[t] < 1.0 / (1.0 + np.exp(-(lg(base) + shift)))
                run = np.where(newstate == state, run + 1, 1)
            elif t:
                newstate = u[t] < np.where(state, p11[t], p01[t])
            if t:
                rho = pp["rho"][season[t]]
                a = np.where(state & newstate, rho * a + np.sqrt(1 - rho ** 2) * eps[t], eps[t])
                state = newstate
            wet[t], ga[t] = state, a
        if amt == "bank":
            ga = self._bank_scores(wet, ga, eps, season, rng, antithetic)
        elif amt != "ar1":
            raise ValueError(f"unknown amt {amt!r}")
        za = _quantile_map(ga, month, pp["Q"])
        mu = pp["mu"][0][month] + pp["mu"][1][month] * gm[:, None]
        # Cap wet-day amounts at AMAX_FACTOR x the cell's training maximum for the month: the log-amount line can
        # extrapolate badly in rarely-wet cells, and an uncapped exp overflowed to inf (NaN Rx5day/R95p/SDII).
        if "amax" not in pp:
            raise ValueError("WGen.pr has no 'amax' (training monthly max); refit or call add_amax()")
        lcap = np.log(np.maximum(AMAX_FACTOR * pp["amax"][month], WET))[:, None]
        sdt = pp["sd"][month]                                                            # (T, C)
        if pr_sdg:
            if "sdg_b" not in pp:
                raise ValueError("pr_sdg needs WGen.pr['sdg_b'] (add_pr_sdg)")
            sdt = sdt * np.maximum(1.0 + pp["sdg_b"][month] * (gm[:, None] - pp["sdg_gbar"][month]), 0.5)
        amount = np.maximum(np.exp(np.minimum(mu[:, None] + sdt[:, None] * za, lcap)), WET)
        prf = np.where(wet, amount, pp["drizzle"][month][:, None]).astype(np.float32)
        if drizzle == "draw":   # v16: iid draws from the dry-day amount quantiles; last stream, others unchanged
            if "dq" not in pp:
                raise ValueError("drizzle='draw' needs WGen.pr['dq'] (add_drizzle)")
            cols = np.arange(C)
            for m in range(12):
                sel = month == m
                k = rng.integers(0, DQ_K, (int(sel.sum()), n_rep, C), dtype=np.uint8)
                prf[sel] = np.where(wet[sel], prf[sel], pp["dq"][m][k, cols])
        elif drizzle != "mean":
            raise ValueError(f"unknown drizzle {drizzle!r}")
        for r in range(n_rep):
            out[r]["pr"] = prf[:, r].reshape(Y, 365, C)
            out[r]["tasmax"] = np.maximum(out[r]["tasmax"], out[r]["tas"])
            out[r]["tasmin"] = np.minimum(out[r]["tasmin"], out[r]["tas"])
        return out


    def _temps_joint(self, X: np.ndarray, g: np.ndarray, rng: np.random.Generator, n_rep: int,
                     month: np.ndarray, season: np.ndarray, out: list[dict]) -> None:
        """v6: the per-variable AR(3) + slow + yearly normal-score processes of v1-v5, with every innovation mixed
        across (tas, tasmax, tasmin) by the fitted Cholesky factor (per season for daily streams, all-year for the
        slow start and the yearly component)."""
        if "L" not in self.temp:
            raise ValueError("tcorr=True needs WGen.temp['L'] (add_tcorr)")
        Y, T = len(g), len(month)
        C = self.temp["L"].shape[-1]
        L, Ly = self.temp["L"], self.temp["Ly"]
        mix = lambda Lm, e: np.einsum("ijc,jrc->irc", Lm, e)  # noqa: E731  (3,3,C) x (3,R,C)
        Ps = [self.temp[v] for v in TEMPS]
        a_s = np.float32(np.exp(-1 / TAU_SLOW))
        yr = np.zeros((3, Y, n_rep, C), np.float32)
        yr[:, 0] = mix(Ly, rng.standard_normal((3, n_rep, C), dtype=np.float32))
        for y in range(1, Y):
            e = mix(Ly, rng.standard_normal((3, n_rep, C), dtype=np.float32))
            for i, P in enumerate(Ps):
                yr[i, y] = P["ry"] * yr[i, y - 1] + np.sqrt(1 - P["ry"] ** 2) * e[i]
        slow = mix(Ly, rng.standard_normal((3, n_rep, C), dtype=np.float32))
        hist = np.zeros((3, N_AR, n_rep, C), np.float32)
        gs = np.zeros((3, T, n_rep, C), np.float32)
        for t in range(T):
            s = season[t]
            e = mix(L[s], rng.standard_normal((3, n_rep, C), dtype=np.float32))
            es = mix(L[s], rng.standard_normal((3, n_rep, C), dtype=np.float32))
            for i, P in enumerate(Ps):
                x = P["isd"][s] * e[i]
                for k in range(N_AR):
                    x = x + P["phi"][s, k] * hist[i, k]
                hist[i] = np.roll(hist[i], 1, axis=0)
                hist[i, 0] = x
                slow[i] = a_s * slow[i] + np.sqrt(1 - a_s ** 2) * es[i]
                gs[i, t] = np.sqrt(P["ws"][s]) * slow[i] + np.sqrt(1 - P["ws"][s]) * x
        for i, (v, P) in enumerate(zip(TEMPS, Ps)):
            mu, sd = X @ P["coef"], np.maximum(X @ P["acoef"], 0.05) * np.sqrt(np.pi / 2)
            gv = np.sqrt(P["wy"]) * np.repeat(yr[i], 365, axis=0) + np.sqrt(1 - P["wy"]) * gs[i]
            z = _quantile_map(gv, month, P["Q"])
            for r in range(n_rep):
                out[r][v] = (mu + sd * z[:, r]).reshape(Y, 365, C).astype(np.float32)
            del gv, z
        del gs

    def _bank_scores(self, wet: np.ndarray, ga: np.ndarray, eps: np.ndarray, season: np.ndarray,
                     rng: np.random.Generator, antithetic: bool = False) -> np.ndarray:
        """v5: wet-day normal scores copied from the spell bank, one bank sequence per simulated spell (chosen by
        the spell's season at its start and its full length); days 17+ continue as AR(1). wet/ga/eps (T, R, C)."""
        if "sb" not in self.pr:
            raise ValueError("amt='bank' needs WGen.pr['sb'] (add_spellbank)")
        sb = self.pr["sb"]
        rho = self.pr["rho"]
        T, R, C = wet.shape
        rem = np.zeros((T, R, C), np.int16)                 # days left in the current spell, including today
        nxt = np.zeros((R, C), np.int32)
        for t in range(T - 1, -1, -1):
            nxt = np.where(wet[t], nxt + 1, 0)
            rem[t] = nxt
        cols = np.broadcast_to(np.arange(C), (R, C))
        out = np.zeros_like(ga)
        pos = np.zeros((R, C), np.int32)
        base = np.zeros((R, C), np.int64)
        lim = np.zeros((R, C), np.int32)
        prev = np.zeros((R, C), np.float32)
        for t in range(T):
            w = wet[t]
            start = w & (pos == 0)
            if start.any():
                b = np.minimum(rem[t].astype(np.int64), SB_NB) - 1
                k = rng.integers(0, SB_K, (R, C))
                if antithetic:
                    k[R // 2:] = SB_K - 1 - k[:R // 2]
                nb = season[t] * SB_SEASON + SB_OFF[b] + k * SB_LEN[b]
                base = np.where(start, nb, base)
                lim = np.where(start, SB_LEN[b], lim)
            pos = np.where(w, pos + 1, 0)
            inb = w & (pos <= lim)
            v = sb[np.where(inb, base + pos - 1, 0), cols].astype(np.float32)
            r = rho[season[t]]
            ar = r * prev + np.sqrt(1 - r ** 2) * eps[t]
            x = np.where(inb, v, np.where(w, ar, 0.0)).astype(np.float32)
            out[t] = x
            prev = x
        return out


def _quantile_map(gs: np.ndarray, month: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """gs (T, R, C) Gaussian -> values through Q (12, P, C), linear between grid points, clamped at the ends."""
    out = np.empty_like(gs)
    C = gs.shape[2]
    cols = np.arange(C)
    for m in range(12):
        sel = month == m
        p = ndtr(gs[sel]).reshape(-1, C)
        i = np.clip(np.searchsorted(P_GRID, p) - 1, 0, len(P_GRID) - 2)
        w = np.clip((p - P_GRID[i]) / (P_GRID[i + 1] - P_GRID[i]), 0.0, 1.0)
        q0, q1 = Q[m][i, cols], Q[m][i + 1, cols]
        out[sel] = (q0 * (1 - w) + q1 * w).reshape(out[sel].shape)
    return out


def _cells(tree, sl: slice):
    if isinstance(tree, dict):
        return {k: _cells(v, sl) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_cells(v, sl) for v in tree)
    return tree[..., sl]


def _cat(trees: list):
    t0 = trees[0]
    if isinstance(t0, dict):
        return {k: _cat([t[k] for t in trees]) for k in t0}
    if isinstance(t0, tuple):
        return tuple(_cat([t[i] for t in trees]) for i in range(len(t0)))
    return np.concatenate(trees, axis=-1)


def subset(model: WGen, c0: int, c1: int) -> WGen:
    return WGen(_cells(model.temp, slice(c0, c1)), _cells(model.pr, slice(c0, c1)))


def concat(models: list[WGen]) -> WGen:
    return WGen(_cat([m.temp for m in models]), _cat([m.pr for m in models]))
