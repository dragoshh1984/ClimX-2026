"""ANALYSIS ONLY — gate for option 3 (new rain-occurrence generator). Per cell (stride-8 dump cells), 86-y mean of wet-day
frequency (pr >= 1 mm), P(wet | wet yesterday) p11 and P(wet | dry yesterday) p01. Compare held-out truth with
(a) the submitted pipeline's rendering (dump, 16 realizations) and (b) a pooled forcing model: per cell, annual stat
regressed on annual GMT (coslat mean of tas over the dump cells) across ALL training years (hist + 2 training SSPs),
predicted at the held-out run's GMT (true GMT: an upper bound for the gate). If (b) is not closer to truth than (a),
an occurrence generator built on (b) has nothing to add."""
import numpy as np
from pathlib import Path
cache = Path("outputs/tformer/cache")
cw_all = np.load(cache / "cells.npz")["coslat"]
SSPS = ("ssp126", "ssp370", "ssp585")
def ystats(pr):                                       # (Y, 365, C) -> (3, Y, C): freq, p11, p01
    w = pr >= 1.0
    a, b = w[:, :-1], w[:, 1:]
    freq = w.mean(1)
    p11 = (a & b).sum(1) / np.maximum(a.sum(1), 1)
    p01 = (~a & b).sum(1) / np.maximum((~a).sum(1), 1)
    return np.stack([freq, p11, p01])
def gmt(key, cols, cw):
    t = np.load(cache / f"daily_{key}_tas.npy", mmap_mode="r")
    return np.array([np.average(np.asarray(t[y][:, cols]).mean(0), weights=cw) for y in range(t.shape[0])])
for fold in SSPS:
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{fold}_on_{fold}_step8_k16")
    sims, cols = [], []
    for f in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(f); cols.append(z["cols"])
        s = z["pr"]                                   # (86, 365, R, c)
        sims.append(np.mean([ystats(s[:, :, r]) for r in range(s.shape[2])], 0))
    cols = np.concatenate(cols); sim = np.concatenate(sims, -1).mean(1)        # (3, C)
    cw = cw_all[cols]
    tru_y = ystats(np.load(cache / f"daily_{fold}_pr.npy", mmap_mode="r")[:, :, cols]); tru = tru_y.mean(1)
    g_out = gmt(fold, cols, cw)
    Xs, Ys = [], []
    for k in ["hist"] + [s for s in SSPS if s != fold]:
        Ys.append(ystats(np.load(cache / f"daily_{k}_pr.npy", mmap_mode="r")[:, :, cols])); Xs.append(gmt(k, cols, cw))
    X = np.concatenate(Xs); Y = np.concatenate(Ys, 1)                          # (3, N, C)
    A = np.stack([np.ones_like(X), X, X ** 2], 1)
    coef = np.linalg.lstsq(A, Y.transpose(1, 0, 2).reshape(len(X), -1), rcond=None)[0]
    Ao = np.stack([np.ones_like(g_out), g_out, g_out ** 2], 1)
    pool = (Ao @ coef).reshape(86, 3, -1).mean(0)                              # (3, C)
    rms = lambda e: float(np.sqrt(np.average(e ** 2, weights=cw)))
    out = []
    for i, n in enumerate(("freq", "p11", "p01")):
        out.append(f"{n}: rms(sim−truth) {rms(sim[i] - tru[i]):.4f}  rms(pool−truth) {rms(pool[i] - tru[i]):.4f}  "
                   f"rms(sim−pool) {rms(sim[i] - pool[i]):.4f}  mean bias sim {np.average(sim[i] - tru[i], weights=cw):+.4f}")
    print(f"== {fold} ({len(cols)} cells)\n  " + "\n  ".join(out), flush=True)
