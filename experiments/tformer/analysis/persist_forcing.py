"""Gate for the `reverse` persistence idea: does day-to-day structure change with forcing, and does it depend on the
scenario beyond the warming level that the donor kernel already matches?

Per (scenario, year, land cell) from the cached TRUE daily fields (outputs/tformer/cache, 6963 land cells):
  r1_tx, r1_tn : lag-1 autocorrelation of tasmax / tasmin anomalies from that year's monthly means
  pww, pdd     : P(wet | wet), P(dry | dry), wet = pr >= 1 mm/day
Forcing level per scenario-year: area-weighted land-mean annual tas, 21-y smoothed (analysis proxy for GMT).

Reports:
  (a) region-equal mean of each statistic, 2081-2100 minus 1995-2014, per SSP, with the noise of a 20-y mean;
  (b) per cell, pooled linear fit of the statistic on forcing level over all SSP years; scenario-dependence at matched
      level = per-cell mean residual of each SSP, summarised as the region-equal mean and the RMS over cells,
      compared against a control where scenario labels are shuffled within 10-year blocks of matched level.
Analysis only; produces no submission values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CACHE = Path("outputs/tformer/cache")
SSPS = ("ssp126", "ssp370", "ssp585")
N_HIST = 165
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
STATS = ("r1_tx", "r1_tn", "pww", "pdd")


def year_stats(tx: np.ndarray, tn: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """(365, C) each -> (4, C)."""
    out = []
    for a in (tx, tn):
        a = a.astype(np.float64)
        mm = np.stack([a[MONTH == m].mean(0) for m in range(12)])[MONTH]
        d = a - mm
        num = (d[1:] * d[:-1]).sum(0)
        den = np.sqrt((d[1:] ** 2).sum(0) * (d[:-1] ** 2).sum(0))
        out.append(num / np.maximum(den, 1e-12))
    wet = pr >= 1.0
    w0, w1 = wet[:-1], wet[1:]
    out.append((w0 & w1).sum(0) / np.maximum(w0.sum(0), 1))
    out.append((~w0 & ~w1).sum(0) / np.maximum((~w0).sum(0), 1))
    return np.stack(out)


def smooth(x: np.ndarray, w: int = 21) -> np.ndarray:
    h = w // 2
    p = np.pad(x, (h, h), mode="edge")
    return np.convolve(p, np.ones(w) / w, mode="valid")


def main() -> None:
    z = np.load(CACHE / "cells.npz")
    region, coslat = z["region"].astype(int), z["coslat"]
    regs = np.unique(region)
    wcell = np.zeros(len(region))
    for r in regs:
        m = region == r
        wcell[m] = coslat[m] / coslat[m].sum()
    wcell /= wcell.sum()
    S, lev = {}, {}
    hist_series = None
    for key in ("hist",) + SSPS:
        f = lambda v: np.load(CACHE / f"daily_{key}_{v}.npy" if key != "hist" else CACHE / f"daily_hist_{v}.npy", mmap_mode="r")  # noqa: E731
        tx, tn, pr, tas = f("tasmax"), f("tasmin"), f("pr"), f("tas")
        n = tx.shape[0]
        S[key] = np.stack([year_stats(np.asarray(tx[u]), np.asarray(tn[u]), np.asarray(pr[u])) for u in range(n)])
        lev[key] = np.array([float((np.asarray(tas[u]).mean(0) * wcell).sum()) for u in range(n)])
        print(f"{key}: {n} years", file=sys.stderr, flush=True)
    # forcing level: hist + each SSP concatenated, smoothed, anomaly vs 1995-2014
    level = {}
    for s in SSPS:
        full = smooth(np.concatenate([lev["hist"], lev[s]]))
        level[s] = full - full[N_HIST - 20:N_HIST].mean()
    level_hist = level[SSPS[0]][:N_HIST]
    res = {"a_late_minus_base": {}, "b_matched_level": {}}
    base = S["hist"][N_HIST - 20:N_HIST]                                              # (20, 4, C)
    for s in SSPS:
        late = S[s][-20:]
        d = ((late.mean(0) - base.mean(0)) * wcell).sum(-1)                           # (4,)
        yr = (S[s] * wcell).sum(-1)                                                   # (86, 4) region-equal series
        noise = np.sqrt(2) * yr[:20].std(0) / np.sqrt(20)
        res["a_late_minus_base"][s] = {k: [round(float(d[i]), 4), round(float(noise[i]), 4)] for i, k in enumerate(STATS)}
    # (b) pooled per-cell fit on level over SSP years (2015-2100), residual means per SSP
    X = np.concatenate([level[s][N_HIST:] for s in SSPS])                             # (258,)
    Y = np.concatenate([S[s] for s in SSPS])                                          # (258, 4, C)
    lab = np.repeat(np.arange(3), 86)
    A = np.stack([np.ones_like(X), X], 1)
    coef, *_ = np.linalg.lstsq(A, Y.reshape(len(X), -1), rcond=None)
    resid = (Y.reshape(len(X), -1) - A @ coef).reshape(Y.shape)
    slope = coef[1].reshape(4, -1)
    rng = np.random.default_rng(0)
    order = np.argsort(X)

    def scen_dep(lb: np.ndarray) -> np.ndarray:
        m = np.stack([resid[lb == j].mean(0) for j in range(3)])                     # (3, 4, C)
        return np.sqrt((m ** 2 * wcell).sum(-1)).mean(0)                               # (4,) RMS over cells, mean over SSPs

    real = scen_dep(lab)
    ctrl = []
    for _ in range(20):
        lb = lab.copy()
        for b0 in range(0, len(X), 30):                                                # shuffle within level-matched blocks
            idx = order[b0:b0 + 30]
            lb[idx] = rng.permutation(lb[idx])
        ctrl.append(scen_dep(lb))
    ctrl = np.array(ctrl)
    for i, k in enumerate(STATS):
        res["b_matched_level"][k] = {
            "slope_per_K_region_mean": round(float((slope[i] * wcell).sum()), 4),
            "slope_frac_cells_abs_t_gt3": None,
            "scenario_rms_real": round(float(real[i]), 4),
            "scenario_rms_ctrl_mean_sd": [round(float(ctrl[:, i].mean()), 4), round(float(ctrl[:, i].std()), 4)]}
    res["level_late"] = {s: round(float(level[s][-20:].mean()), 3) for s in SSPS}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
