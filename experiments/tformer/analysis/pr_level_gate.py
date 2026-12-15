"""ANALYSIS ONLY — Gate #0 for a rain-LEVEL correction. pr_err_decomp.py: the per-cell 86-y LEVEL error of the rain indices
is worth +0.010..+0.014 per index. Is it a systematic rendering bias (same in-sample, learnable from training recons) or
the truth's own sampling noise? Per cell (dump cells), 86-y mean of: R10mm-like count (pr >= 10), Rx1day (annual max),
longest dry spell (pr < 1), wet-day mean intensity. Error = sim (realization mean of per-realization stats) − truth.
Correlate the error map of each in-sample recon with the held-out error map; cell-shuffle control."""
import numpy as np
from pathlib import Path
cache = Path("outputs/tformer/cache")
cw_all = np.load(cache / "cells.npz")["coslat"]
def longest_run(b):                                   # b (..., 365) bool -> longest run of True along last axis
    best = np.zeros(b.shape[:-1], np.int32); cur = np.zeros_like(best)
    for d in range(b.shape[-1]):
        cur = np.where(b[..., d], cur + 1, 0); best = np.maximum(best, cur)
    return best
def stats(pr):                                        # pr (86, 365, [R,] C) -> dict of (C,) 86-y mean stats
    x = np.moveaxis(pr, 1, -1)                        # (86, [R,] C, 365)
    wet = x >= 1.0
    out = {"r10": (x >= 10).sum(-1), "rx1": x.max(-1), "cdd": longest_run(~wet),
           "sdii": np.where(wet.sum(-1) > 0, (x * wet).sum(-1) / np.maximum(wet.sum(-1), 1), 0)}
    return {k: v.reshape(86, -1, v.shape[-1]).mean((0, 1)) if v.ndim == 3 else v.mean(0) for k, v in out.items()}
def err(fold, target):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{fold}_on_{target}_step8_k16")
    sims, cols = [], []
    for f in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(f); sims.append(z["pr"].astype(np.float32)); cols.append(z["cols"])
    sim = np.concatenate(sims, -1); cols = np.concatenate(cols)
    tru = np.load(cache / f"daily_{target}_pr.npy", mmap_mode="r")[:, :, cols].astype(np.float32)
    s, t = stats(sim), stats(tru)
    return {k: s[k] - t[k] for k in s}, {k: t[k] for k in t}, cols
rng = np.random.default_rng(0)
for fold in ("ssp126", "ssp370", "ssp585"):
    held, tlev, cols = err(fold, fold)
    cw = cw_all[cols]
    def wc(a, b):
        a = a - np.average(a, weights=cw); b = b - np.average(b, weights=cw)
        return float(np.average(a * b, weights=cw) / np.sqrt(np.average(a * a, weights=cw) * np.average(b * b, weights=cw)))
    for t in [s for s in ("ssp126", "ssp370", "ssp585") if s != fold]:
        rec, _, c2 = err(fold, t)
        assert (c2 == cols).all()
        row = []
        for k in held:
            r = wc(rec[k], held[k]); ctl = np.std([wc(rng.permutation(rec[k]), held[k]) for _ in range(30)])
            rel = float(np.sqrt(np.average(held[k] ** 2, weights=cw)) / np.sqrt(np.average((tlev[k] - np.average(tlev[k], weights=cw)) ** 2, weights=cw)))
            row.append(f"{k} r {r:+.2f} (sd {ctl:.2f}, held rms err/spatial sd {rel:.2f})")
        print(f"fold {fold} ← recon {t}: " + " | ".join(row), flush=True)
