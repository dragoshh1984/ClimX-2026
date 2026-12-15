"""ANALYSIS ONLY — CSDI excess in rare-cold-spell cells: too many cold days (tail level) or too much clustering?
Uses the qshift daily dumps (gmtsm21, 16 realizations, every 8th land cell) vs truth daily fields. Per cell:
(i) frequency of tasmin < tn10, (ii) share of those days inside >= 6-day runs, (iii) CSDI-like days/yr."""
import sys
import numpy as np
from pathlib import Path

def runs6(b: np.ndarray) -> np.ndarray:
    """b (..., D) bool -> (..., D) bool: day belongs to a run of >= 6 consecutive True days."""
    out = np.zeros_like(b)
    D = b.shape[-1]
    run = np.zeros(b.shape[:-1], int)
    for d in range(D):
        run = np.where(b[..., d], run + 1, 0)
        full = run >= 6
        out[..., d] |= full
        for k in range(1, 6):   # back-fill the first 5 days of a run that just reached 6
            m = run == 6
            if d - k >= 0:
                out[..., d - k] |= m
    return out

cache = Path("outputs/tformer/cache")
land = np.load(cache / "cells.npz")["land_idx"]
thr = np.load("outputs/roggi/full_loso/thr_stride4.npz")["tn10"]                 # (365, 13824)
for s in ("ssp126", "ssp370"):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{s}_on_{s}_step8_k16")
    sims, cols = [], []
    for f in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(f); sims.append(z["tasmin"]); cols.append(z["cols"])
    sim = np.concatenate(sims, -1); cols = np.concatenate(cols)                   # (86, 365, 16, C)
    tru = np.load(cache / f"daily_{s}_tasmin.npy", mmap_mode="r")
    tru = np.stack([np.asarray(tru[u])[..., cols] for u in range(86)])            # (86, 365, C) expected
    if tru.shape[1] != 365:
        raise SystemExit(f"unexpected truth shape {tru.shape}")
    tn10 = thr[:, land[cols]]                                                     # (365, C)
    print(s, "units check sim/truth/tn10 mean", float(sim.mean()), float(tru.mean()), float(tn10.mean()), flush=True)
    bt = tru < tn10[None]                                                         # (86, 365, C)
    bs = sim < tn10[None, :, None]                                                # (86, 365, 16, C)
    # select rare cells on the first half of years, measure on the second half (no selection-on-noise bias)
    rsel = runs6(np.moveaxis(bt[:43], 1, -1)).sum(-1).mean(0)
    bt, bs = bt[43:], bs[43:]
    ft, fs = bt.mean((0, 1)), bs.mean((0, 1, 2))
    rt = runs6(np.moveaxis(bt, 1, -1))                                            # (86, C, 365)
    rs = runs6(np.moveaxis(bs, 1, -1))                                            # (86, 16, C, 365)
    ct, cs = rt.sum(-1).mean(0), rs.sum(-1).mean((0, 1))                          # days/yr in >=6-d cold runs
    sh_t = rt.sum((0, 2)) / np.maximum(bt.sum((0, 1)), 1)
    sh_s = rs.sum((0, 1, 3)) / np.maximum(bs.sum((0, 1, 2)), 1)
    rare = rsel < 0.5
    print(f"  cells {len(cols)}, rare (truth 2015-57 CSDI-like < 0.5 d/yr; stats on 2058-2100): {rare.sum()}", flush=True)
    for lab, m in (("rare", rare), ("other", ~rare)):
        print(f"  {lab:5s} freq<tn10 truth {ft[m].mean():.4f} sim {fs[m].mean():.4f} | share in 6-d runs truth "
              f"{sh_t[m].mean():.3f} sim {sh_s[m].mean():.3f} | CSDI-like d/yr truth {ct[m].mean():.2f} sim {cs[m].mean():.2f}",
              flush=True)
