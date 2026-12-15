"""ANALYSIS ONLY — does the emulator reproduce the per-cell CHANGE in daily variability? Compare, per cell, the
truth's change in day-to-day sd (2071-2100 vs 2015-2034, seasonal cycle removed) with the simulation's (gmtsm21
daily dumps, 16 realizations, every 8th land cell, held-out folds). Also correlate the mismatch with the arm's
late index residual (combined+kappa pred vs truth) for TXx/TNn/WSDI/CSDI/SU/FD, with a shuffled-cell control."""
import numpy as np
from pathlib import Path

cache = Path("outputs/tformer/cache")
land = np.load(cache / "cells.npz")["land_idx"]
E, L = slice(0, 20), slice(56, 86)
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
rng = np.random.default_rng(0)

def anom_sd(x: np.ndarray) -> np.ndarray:
    """x (Y, 365, ..., C) -> (C,) sd after removing the window's day-of-year mean (realizations pooled)."""
    a = x - x.mean(0, keepdims=True)
    return a.reshape(-1, a.shape[-1]).std(0)

for s, arm in (("ssp126", "ampscmx"), ("ssp370", "ampscm")):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{s}_on_{s}_step8_k16")
    pred, truth = np.load(RUN.format(arm, s, s)), np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz")
    for v, idx in (("tasmax", ("TXx", "SU", "WSDI")), ("tasmin", ("TNn", "FD", "CSDI"))):
        sims, cols = [], []
        for f in sorted(d.glob("daily_dump_c*.npz")):
            z = np.load(f); sims.append(np.concatenate([z[v][E], z[v][L]])); cols.append(z["cols"])
        sim = np.concatenate(sims, -1); cols = np.concatenate(cols)
        tru = np.load(cache / f"daily_{s}_{v}.npy", mmap_mode="r")
        tE = np.stack([np.asarray(tru[u])[..., cols] for u in range(0, 20)])
        tL = np.stack([np.asarray(tru[u])[..., cols] for u in range(56, 86)])
        # split-year control: variance change from ODD late years, index residual from EVEN late years (shared
        # truth noise cannot couple them; only a forced, persistent mismatch can)
        dt = anom_sd(tL[1::2]) - anom_sd(tE)
        ds = anom_sd(sim[20:][1::2]) - anom_sd(sim[:20])
        slope = float(np.polyfit(dt, ds, 1)[0])
        print(f"{s} {v}: sd change truth mean {dt.mean():+.3f} K, sim {ds.mean():+.3f} K; spatial r {np.corrcoef(dt, ds)[0, 1]:.2f}, "
              f"slope sim~truth {slope:.2f}", flush=True)
        mis = dt - ds
        for k in idx:
            r = (truth[k][L][0::2] - pred[k][L][0::2]).mean(0)[land[cols]]
            ok = np.isfinite(r)
            c = np.corrcoef(mis[ok], r[ok])[0, 1]
            ctrl = np.mean([abs(np.corrcoef(rng.permutation(mis[ok]), r[ok])[0, 1]) for _ in range(50)])
            print(f"    {k:5s} corr(var mismatch, late index residual) {c:+.2f} (shuffled |r| {ctrl:.2f})", flush=True)
