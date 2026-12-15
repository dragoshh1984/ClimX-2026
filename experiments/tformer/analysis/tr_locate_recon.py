"""ANALYSIS ONLY (in-sample recon variant of tr_locate.py: fold model reconstructing one of its TRAINING SSPs) — where does the slow TR/SU rise in threshold-onset cells come from? gmtsm21 daily dumps (held-out
fold, 16 real., every 8th land cell) vs truth daily. Onset cells: truth 2015-44 TR in [1, 60) d/yr (tasmin) or SU in
[1, 10) (tasmax). Late (2071-2100) minus early (2015-44) change, truth vs sim, in: mean, q50/q90/q98 of the warmest
3 months' daily values, and the frequency above the threshold (TR 20 C, SU 25 C)."""
import numpy as np
from pathlib import Path
cache = Path("outputs/tformer/cache")
land = np.load(cache / "cells.npz")["land_idx"]
E, L = slice(0, 30), slice(56, 86)
for f_, s in (("ssp126", "ssp370"), ("ssp126", "ssp585"), ("ssp370", "ssp126"), ("ssp370", "ssp585"), ("ssp585", "ssp126"), ("ssp585", "ssp370")):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{f_}_on_{s}_step8_k16")
    truth_idx = np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz")
    for v, idx, thr, lo, hi in (("tasmin", "TR", 293.15, 1, 60), ("tasmax", "SU", 298.15, 1, 10)):
        sims, cols = [], []
        for f in sorted(d.glob("daily_dump_c*.npz")):
            z = np.load(f); sims.append(z[v]); cols.append(z["cols"])
        sim = np.concatenate(sims, -1); cols = np.concatenate(cols)                # (86, 365, 16, C)
        early = truth_idx[idx][E][:, land[cols]].mean(0)
        sel = (early >= lo) & (early < hi)
        tru = np.load(cache / f"daily_{s}_{v}.npy", mmap_mode="r")
        tr = np.stack([np.asarray(tru[u])[..., cols[sel]] for u in range(86)])     # (86, 365, Cs)
        sm = sim[..., sel]
        # warmest 3 calendar months per cell from the truth's early climatology
        mon = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:365]
        clim = np.stack([tr[E][:, mon == m].mean((0, 1)) for m in range(12)])       # (12, Cs)
        top3 = np.argsort(-clim, 0)[:3]                                            # (3, Cs)
        def stats(x, win, has_r):
            out = []
            for c in range(x.shape[-1]):
                days = np.isin(mon, top3[:, c])
                vals = (x[win][:, days, :, c] if has_r else x[win][:, days, c]).ravel()
                out.append([vals.mean(), *np.quantile(vals, [0.5, 0.9, 0.98]), (vals > thr).mean()])
            return np.array(out)                                                   # (Cs, 5)
        dt = stats(tr, L, False) - stats(tr, E, False)
        ds = stats(sm, L, True) - stats(sm, E, True)
        names = ("mean", "q50", "q90", "q98", f"P(>{thr - 273.15:.0f}C)")
        print(f"model {f_} recon {s} {idx} onset cells {sel.sum()}: " + " | ".join(
            f"{n} truth {a:+.3f} sim {b:+.3f}" for n, a, b in zip(names, dt.mean(0), ds.mean(0))), flush=True)
