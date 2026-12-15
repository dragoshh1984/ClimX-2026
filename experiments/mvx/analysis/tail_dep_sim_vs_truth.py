"""Lag-1 tail dependence of daily anomalies: mvx simulation (daily_dump_c*.npz from --dump-daily) vs the true
held-out fold, same cells, same years.

Anomaly = field minus the per-cell, per-day-of-year mean (over years and realizations of that source), minus the
centred 31-day running mean of what is left (removes forced trends and slow drifts, so both sources are compared on
day-to-day weather only). Each realization of the simulation is treated as its own series.

lambda(q) = P(next day in the q-tail | today in the q-tail), tail thresholds from that cell's own anomalies, pooled
over seasons DJF / JJA. A linear-Gaussian process gives the Gaussian value at the same lag-1 correlation, so the
column "gauss" is printed for each source as the reference.

Usage: uv run python experiments/mvx/analysis/tail_dep_sim_vs_truth.py <run_dir> [--fold ssp126]
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal, norm

QS = (0.05, 0.02, 0.01)
SEASONS = {"DJF": np.r_[334:365, 0:59], "JJA": np.r_[151:243]}
TESTS = (("tasmin", False), ("tasmax", True), ("tas", False), ("tas", True), ("pr", True))
RHO_GRID = np.linspace(-0.99, 0.99, 199)
GAUSS = {q: np.array([multivariate_normal(cov=[[1, r], [r, 1]]).cdf([norm.ppf(q)] * 2) / q for r in RHO_GRID])
         for q in QS}


def anomalies(x: np.ndarray) -> np.ndarray:
    """x (Y, 365, S) -> anomalies (Y*365, S): minus day-of-year mean, minus centred 31-day running mean."""
    a = (x - x.mean((0, 2), keepdims=True)).reshape(-1, x.shape[2]).astype(np.float64)
    k = np.ones(31) / 31
    return a - np.apply_along_axis(lambda s: np.convolve(s, k, mode="same"), 0, a)


def lam_stats(a: np.ndarray, upper: bool) -> np.ndarray:
    """a (T, S) anomalies of one cell (S series) -> (season, q, [obs, gauss])."""
    T = a.shape[0]
    doy = np.arange(T) % 365
    out = np.zeros((len(SEASONS), len(QS), 2))
    for si, days in enumerate(SEASONS.values()):
        t = np.flatnonzero(np.isin(doy, days))
        t = t[(t >= 16) & (t < T - 16)]                       # running-mean edges
        x, y = a[t - 1], a[t]
        if upper:
            x, y = -x, -y
        rho = np.mean([np.corrcoef(x[:, s], y[:, s])[0, 1] for s in range(a.shape[1])])
        for qi, q in enumerate(QS):
            thr = np.quantile(a[t] * (-1 if upper else 1), q, axis=0)
            m = x < thr
            out[si, qi] = ((y < thr)[m].mean() if m.any() else np.nan, np.interp(rho, RHO_GRID, GAUSS[q]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fold", default="ssp126")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    args = ap.parse_args()
    files = sorted(glob.glob(str(args.run_dir / "daily_dump_c*.npz")))
    if not files:
        raise FileNotFoundError(f"no daily_dump_c*.npz in {args.run_dir}")
    truth = {v: np.load(args.cache / f"daily_{args.fold}_{v}.npy", mmap_mode="r") for v, _ in TESTS}
    res = {(v, up, src): [] for v, up in TESTS for src in ("sim", "truth")}
    for f in files:
        z = np.load(f)
        cols = z["cols"]
        for v, up in TESTS:
            sim = z[v]                                         # (Y, 365, K, C)
            for ci, col in enumerate(cols):
                s_a = anomalies(sim[:, :, :, ci])
                t_a = anomalies(np.asarray(truth[v][:, :, col])[:, :, None])
                if v == "pr" and (np.asarray(truth[v][:, :, col]) > 1.0).mean() < 0.2:   # wet day > 1 mm/day (cache pr is mm/day)
                    continue                                   # too few wet days for a heavy-rain tail
                res[(v, up, "sim")].append(lam_stats(s_a, up))
                res[(v, up, "truth")].append(lam_stats(t_a, up))
    print(f"{len(files)} dump files; lag-1 tail persistence lambda(q) = P(tomorrow in tail | today in tail)")
    print("var tail season | q: truth (gauss@truth rho) | sim (gauss@sim rho) | sim/truth   [mean over cells, ±2 s.e.]")
    for v, up in TESTS:
        tr, si = np.array(res[(v, up, "truth")]), np.array(res[(v, up, "sim")])
        n = len(tr)
        for sidx, sname in enumerate(SEASONS):
            line = f"{v:6s} {'hot/wet' if up else 'cold':7s} {sname} n={n:3d} "
            for qi, q in enumerate(QS):
                t_o, s_o = tr[:, sidx, qi, 0], si[:, sidx, qi, 0]
                d = s_o - t_o
                line += (f"| {q:.2f}: {np.nanmean(t_o):.3f} ({np.nanmean(tr[:, sidx, qi, 1]):.3f}) "
                         f"{np.nanmean(s_o):.3f} ({np.nanmean(si[:, sidx, qi, 1]):.3f}) "
                         f"Δ{np.nanmean(d):+.3f}±{2 * np.nanstd(d) / np.sqrt(n):.3f} ")
            print(line)


if __name__ == "__main__":
    main()
