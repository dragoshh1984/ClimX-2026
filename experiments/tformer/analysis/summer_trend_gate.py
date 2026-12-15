"""ANALYSIS ONLY — Gate #0 for a per-cell summer-warming correction. Per cell (every 8th cache cell), error of the
late-minus-early (2071-2100 vs 2015-44) change of warmest-3-month mean tasmax, sim − truth. Does the error map of a
fold model's IN-SAMPLE recon of a training SSP predict the error map on the HELD-OUT fold? Cell-shuffled control."""
import numpy as np
from pathlib import Path
cache = Path("outputs/tformer/cache")
E, L = slice(0, 30), slice(56, 86)
mon = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:365]
cw_all = np.load(cache / "cells.npz")["coslat"]
def err_map(fold, target):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{fold}_on_{target}_step8_k16")
    sims, cols = [], []
    for f in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(f); sims.append(z["tasmax"].mean(2)); cols.append(z["cols"])   # realization mean (86, 365, c)
    sim = np.concatenate(sims, -1); cols = np.concatenate(cols)
    tru = np.load(cache / f"daily_{target}_tasmax.npy", mmap_mode="r")[:, :, cols].astype(np.float64)
    clim = np.stack([tru[E][:, mon == m].mean((0, 1)) for m in range(12)])          # (12, C)
    top = np.argsort(-clim, 0)[:3]
    mask = (mon[:, None] == top[0]) | (mon[:, None] == top[1]) | (mon[:, None] == top[2])   # (365, C)
    def ch(x):
        s = (x * mask).sum(1) / mask.sum(0)                                           # (86, C)
        return s[L].mean(0) - s[E].mean(0)
    return ch(sim) - ch(tru), cols
rng = np.random.default_rng(0)
for fold in ("ssp126", "ssp370", "ssp585"):
    held, cols = err_map(fold, fold)
    cw = cw_all[cols]
    for t in [s for s in ("ssp126", "ssp370", "ssp585") if s != fold]:
        rec, c2 = err_map(fold, t)
        assert (c2 == cols).all()
        def wc(a, b):
            a = a - np.average(a, weights=cw); b = b - np.average(b, weights=cw)
            return float(np.average(a * b, weights=cw) / np.sqrt(np.average(a * a, weights=cw) * np.average(b * b, weights=cw)))
        r = wc(rec, held); ctl = [wc(rng.permutation(rec), held) for _ in range(50)]
        beta = float(np.average(rec * held, weights=cw) / np.average(rec * rec, weights=cw))
        print(f"fold {fold} held-out err mean {np.average(held, weights=cw):+.3f} K | recon {t} err mean "
              f"{np.average(rec, weights=cw):+.3f} K | cell corr {r:+.2f} (shuffle sd {np.std(ctl):.2f}) | slope {beta:+.2f}", flush=True)
