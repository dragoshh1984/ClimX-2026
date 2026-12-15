"""Per-cell Rx5day climatology error of a run vs a control run, against each cell's true wet-day persistence.

Tests whether a region-pooled memory model imposes average persistence: then (err_run - err_ctrl) should fall with
the cell's true persistence (too-wet 5-day totals where real persistence is weak, too-dry where it is strong).
err = mean over years of (pred - truth) Rx5day. Persistence = lag-1 correlation of log1p(pr) over wet-wet day pairs
of the held-out truth (cache pr, mm/day), and P(wet | wet).
Usage: uv run python experiments/mvx/analysis/rx5_err_vs_persistence.py <run_dir> <ctrl_dir> [--fold ssp126]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("ctrl", type=Path)
    ap.add_argument("--fold", default="ssp126")
    a = ap.parse_args()
    land_idx = np.load("outputs/tformer/cache/cells.npz")["land_idx"]
    truth = np.load(f"outputs/roggi/full_loso/truth_{a.fold}_stride4.npz")["Rx5day"].astype(np.float64)
    zr, zc = np.load(a.run / "pred_land_subset.npz"), np.load(a.ctrl / "pred_land_subset.npz")
    if not np.array_equal(zr["idx"], zc["idx"]):
        raise ValueError("run and control cover different cells")
    idx = zr["idx"]
    flat = land_idx[idx]
    t = truth[:, flat]
    er, ec = (zr["Rx5day"] - t).mean(0), (zc["Rx5day"] - t).mean(0)
    pr = np.load(f"outputs/tformer/cache/daily_{a.fold}_pr.npy", mmap_mode="r")
    rho, pww, keep = np.full(len(idx), np.nan), np.full(len(idx), np.nan), np.zeros(len(idx), bool)
    for i, c in enumerate(idx):
        x = np.asarray(pr[:, :, c], np.float64).ravel()
        w = x >= 1.0
        if w.mean() < 0.1:
            continue
        ww = w[1:] & w[:-1]
        rho[i] = np.corrcoef(np.log1p(x[:-1][ww]), np.log1p(x[1:][ww]))[0, 1]
        pww[i] = ww.sum() / max(w[:-1].sum(), 1)
        keep[i] = True
    d = er - ec
    print(f"cells {len(idx)}, wet enough {keep.sum()}; Rx5day clim err sd run {er.std():.2f} ctrl {ec.std():.2f}; "
          f"sd(run - ctrl) {d.std():.2f}")
    for nm, v in (("wet-wet lag-1 corr", rho), ("P(wet|wet)", pww)):
        r1 = spearmanr(v[keep], d[keep])
        r2 = spearmanr(v[keep], er[keep])
        r3 = spearmanr(v[keep], ec[keep])
        print(f"  {nm:20s} Spearman with (run - ctrl) {r1.statistic:+.3f} (p {r1.pvalue:.1e}) | with run err "
              f"{r2.statistic:+.3f} | with ctrl err {r3.statistic:+.3f}")
    q = np.nanquantile(rho[keep], [0, 1 / 3, 2 / 3, 1])
    for lo, hi in zip(q[:-1], q[1:]):
        m = keep & (rho >= lo) & (rho <= hi)
        print(f"  persistence tercile [{lo:.2f}, {hi:.2f}] n={m.sum()}: mean err run {er[m].mean():+.2f} ctrl "
              f"{ec[m].mean():+.2f} mm")


if __name__ == "__main__":
    main()
