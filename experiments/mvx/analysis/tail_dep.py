"""Empirical tail dependence of mvx training latents vs the Gaussian-copula value at the same correlation.

lambda_L(q) = P(V < q | U < q), lambda_U(q) = P(V > 1-q | U > 1-q), U, V = per-cell ranks / (n+1).
Gaussian reference: Phi2(a, a; rho) / q with a = Phi^-1(q), rho = Pearson corr of the normal scores.
Control: V replaced by the same series with its years permuted (keeps day-of-year, breaks the pairing).
Usage: uv run python tail_dep.py <latent_cache_dir> [cell_step]
"""
from __future__ import annotations

import glob
import sys

import numpy as np
from scipy.stats import multivariate_normal, norm

QS = (0.05, 0.02, 0.01)
SEASONS = {"DJF": np.r_[334:365, 0:59], "JJA": np.r_[151:243], "ALL": np.arange(365)}
RHO_GRID = np.linspace(-0.99, 0.99, 199)
GAUSS = {q: np.array([multivariate_normal(cov=[[1, r], [r, 1]]).cdf([norm.ppf(q)] * 2) / q for r in RHO_GRID])
         for q in QS}


def ranks(x: np.ndarray) -> np.ndarray:
    return (x.argsort(0).argsort(0) + 1.0) / (len(x) + 1.0)


def lam(u: np.ndarray, v: np.ndarray, q: float, upper: bool) -> float:
    if upper:
        u, v = 1 - u, 1 - v
    m = u < q
    return float((v[m] < q).mean()) if m.any() else np.nan


def stats(x: np.ndarray, y: np.ndarray, upper: bool, rng: np.random.Generator) -> np.ndarray:
    """(len(QS), 3): observed, Gaussian-implied, year-permuted control."""
    u, v = ranks(x), ranks(y)
    rho = np.corrcoef(norm.ppf(u), norm.ppf(v))[0, 1]
    nyr = len(y) // SEASON_LEN
    perm = rng.permutation(nyr)
    vs = v[: nyr * SEASON_LEN].reshape(nyr, SEASON_LEN)[perm].ravel()
    us = u[: nyr * SEASON_LEN]
    out = np.zeros((len(QS), 3))
    for i, q in enumerate(QS):
        out[i] = (lam(u, v, q, upper), np.interp(rho, RHO_GRID, GAUSS[q]), lam(us, vs, q, upper))
    return out


VARS = {"tas": 0, "tasmax": 1, "tasmin": 2, "pr": 3}
PAIRS_ALL = [  # (name, var a, var b, lag, upper, on innovations)
    ("tas~tasmin same-day", "tas", "tasmin", 0, False, False),
    ("tas~tasmax same-day", "tas", "tasmax", 0, True, False),
    ("tasmax~tasmin same-day L", "tasmax", "tasmin", 0, False, False),
    ("tasmax~tasmin same-day U", "tasmax", "tasmin", 0, True, False),
    ("tasmin lag1 cold", "tasmin", "tasmin", 1, False, False),
    ("tasmax lag1 hot", "tasmax", "tasmax", 1, True, False),
    ("tas lag1 cold", "tas", "tas", 1, False, False),
    ("pr lag1 wet-heavy", "pr", "pr", 1, True, False),
    ("tasmin innov lag1 cold", "tasmin", "tasmin", 1, False, True),
    ("tasmax innov lag1 hot", "tasmax", "tasmax", 1, True, True),
    ("tas~tasmin innov same-day", "tas", "tasmin", 0, False, True),

]
PAIRS = [p for p in PAIRS_ALL if "lag1" in p[0] and "innov" not in p[0]]


def main() -> None:
    global SEASON_LEN, HP
    HP = len(sys.argv) > 3 and sys.argv[3] == "hp"
    d, step = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
    rng = np.random.default_rng(0)
    res = {(p[0], s): [] for p in PAIRS for s in SEASONS}
    for f in sorted(glob.glob(f"{d}/*.npz")):
        z = np.load(f)
        zz = np.concatenate([z["z_hist"], z["z_ssp370"]])          # (T, 4, c), T = years * 365
        if HP:   # remove the centred 31-day running mean (slow drifts / imperfect deseasonalisation)
            k = np.ones(31) / 31
            zz = zz - np.apply_along_axis(lambda x: np.convolve(x, k, mode="same"), 0, zz.astype(np.float64))
        dry = np.concatenate([z["d_hist"], z["d_ssp370"]])
        T = len(zz)
        doy = np.arange(T) % 365
        for c in range(0, zz.shape[2], step):
            if dry[:, c].mean() > 0.8:   # pr tails need enough wet days
                wet_ok = False
            else:
                wet_ok = True
            for name, a, b, lag, upper, innov in PAIRS:
                if "pr" in (a, b) and not wet_ok:
                    continue
                xa, xb = zz[:, VARS[a], c].astype(np.float64), zz[:, VARS[b], c].astype(np.float64)
                if innov:   # AR(1) innovations per variable
                    for arr_name in ("xa", "xb"):
                        arr = xa if arr_name == "xa" else xb
                        r = np.corrcoef(arr[1:], arr[:-1])[0, 1]
                        e = np.r_[np.nan, arr[1:] - r * arr[:-1]]
                        if arr_name == "xa":
                            xa = e
                        else:
                            xb = e
                for sname, days in SEASONS.items():
                    t = np.flatnonzero(np.isin(doy, days))
                    t = t[(t - lag >= 1)]
                    SEASON_LEN = len(days)
                    x, y = xa[t - lag], xb[t]
                    ok = np.isfinite(x) & np.isfinite(y)
                    res[(name, sname)].append(stats(x[ok], y[ok], upper, rng))
    print(f"cells per pair ~{len(res[(PAIRS[0][0], 'ALL')])} (step {step}); columns: obs / gauss / ratio / "
          f"permuted-control obs; mean over cells, +- 2 s.e. on the ratio")
    for name, *_ in PAIRS:
        for sname in SEASONS:
            a = np.array(res[(name, sname)])
            if not len(a):
                continue
            line = f"{name:28s} {sname}: "
            for i, q in enumerate(QS):
                o, g, c = a[:, i, 0], a[:, i, 1], a[:, i, 2]
                ratio = np.nanmean(o) / np.nanmean(g)
                se = np.nanstd(o / np.maximum(g, 1e-6)) / np.sqrt(len(o))
                line += f"| q={q:.2f} {np.nanmean(o):.3f}/{np.nanmean(g):.3f} x{ratio:.2f}±{2 * se:.2f} ctl {np.nanmean(c):.3f} "
            print(line)


if __name__ == "__main__":
    main()
