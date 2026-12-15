"""ANALYSIS ONLY. Branch-point memory with an independent predictor: does the HISTORICAL run's last-decade per-cell
anomaly (vs a forced fit in GMT) predict each SSP's early-decade anomaly? Controls: earlier hist windows, late SSP."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import run_roggi as R
P = R.prepare(Path("data/lite"))
C = "outputs/tformer/cache/"
cw = np.load(C + "cells.npz")["coslat"]
SSPS = ("ssp126", "ssp370", "ssp585")
def llsmooth(x, half=10):
    n = len(x); out = np.empty(n)
    for t in range(n):
        s = np.arange(max(0, t - half), min(n, t + half + 1))
        X = np.stack([np.ones(len(s)), s - t], 1)
        out[t] = (np.linalg.pinv(X)[0] * x[s]).sum()
    return out
hg = np.asarray(P["hist_gmt"], float)
def wcorr(a, b):
    a = a - np.average(a, weights=cw); b = b - np.average(b, weights=cw)
    return float(np.average(a * b, weights=cw) / np.sqrt(np.average(a * a, weights=cw) * np.average(b * b, weights=cw)))
for var, red in (("tas", "mean"), ("tasmin", "min"), ("tasmax", "max"), ("pr", "mean")):
    H = np.load(C + f"daily_hist_{var}.npy", mmap_mode="r")
    f = (lambda a: a.mean(1)) if red == "mean" else ((lambda a: a.min(1)) if red == "min" else (lambda a: a.max(1)))
    yh = np.stack([f(np.asarray(H[i:i + 15], np.float64)) for i in range(0, 165, 15)]).reshape(165, -1) if False else \
        np.concatenate([f(np.asarray(H[i:i + 15], np.float64)) for i in range(0, 165, 15)])
    ys = {s: f(np.load(C + f"daily_{s}_{var}.npy").astype(np.float64)) for s in SSPS}
    G = {s: llsmooth(np.concatenate([hg, np.asarray(P["gmt_raw"][s], float)[-86:]])) for s in SSPS}
    # pooled per-cell quadratic in G over hist + 3 SSPs
    Xh = np.stack([np.ones(165), G["ssp126"][:165], G["ssp126"][:165] ** 2], 1)
    X = [Xh] + [np.stack([np.ones(86), G[s][165:], G[s][165:] ** 2], 1) for s in SSPS]
    Y = [yh] + [ys[s] for s in SSPS]
    coef, *_ = np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)
    rh = yh - Xh @ coef
    rs = {s: ys[s] - X[i + 1] @ coef for i, s in enumerate(SSPS)}
    preds = {"hist2005-14": rh[155:165].mean(0), "hist1995-04": rh[145:155].mean(0), "ctl hist1975-84": rh[125:135].mean(0),
             "ctl hist1935-44": rh[85:95].mean(0)}
    wins = {"2015-24": slice(0, 10), "2025-34": slice(10, 20), "2035-49": slice(20, 35), "2071-00": slice(56, 86)}
    print(f"== {var} annual {red}")
    for pn, pm in preds.items():
        row = []
        for wn, sl in wins.items():
            row.append(f"{wn}:" + "/".join(f"{wcorr(pm, rs[s][sl].mean(0)):+.2f}" for s in SSPS))
        print(f"  {pn:16s}", "  ".join(row))
