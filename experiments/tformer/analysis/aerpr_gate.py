"""ANALYSIS ONLY — F5 (`_aerpr`) falsifier. Does the historical run's last-decade pr residual (vs a pooled per-cell
quadratic in smoothed GMT; same as where_score/histtail.py) predict the ARM's early-SSP pr error (sim - truth annual mean
pr, 2015-34)? Sim = held-out qshift dump (gmtsm21 base, 16 realizations, every 8th cache cell). |r| < 0.1 => the arm's
aerosol features already carry the pattern. Controls: earlier hist windows, and the late-century error."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import run_roggi as R
P = R.prepare(Path("data/lite"))
C = "outputs/tformer/cache/"
cw_all = np.load(C + "cells.npz")["coslat"]
SSPS = ("ssp126", "ssp370", "ssp585")
def llsmooth(x, half=10):
    n = len(x); out = np.empty(n)
    for t in range(n):
        s = np.arange(max(0, t - half), min(n, t + half + 1))
        X = np.stack([np.ones(len(s)), s - t], 1)
        out[t] = (np.linalg.pinv(X)[0] * x[s]).sum()
    return out
hg = np.asarray(P["hist_gmt"], float)
H = np.load(C + "daily_hist_pr.npy", mmap_mode="r")
yh = np.concatenate([np.asarray(H[i:i + 15], np.float64).mean(1) for i in range(0, 165, 15)])
ys = {s: np.load(C + f"daily_{s}_pr.npy", mmap_mode="r").mean(1).astype(np.float64) for s in SSPS}
G = {s: llsmooth(np.concatenate([hg, np.asarray(P["gmt_raw"][s], float)[-86:]])) for s in SSPS}
Xh = np.stack([np.ones(165), G["ssp126"][:165], G["ssp126"][:165] ** 2], 1)
X = [Xh] + [np.stack([np.ones(86), G[s][165:], G[s][165:] ** 2], 1) for s in SSPS]
coef, *_ = np.linalg.lstsq(np.concatenate(X), np.concatenate([yh] + [ys[s] for s in SSPS]), rcond=None)
rh = yh - Xh @ coef
preds = {"hist2005-14": rh[155:165].mean(0), "hist1995-04": rh[145:155].mean(0), "ctl hist1935-44": rh[85:95].mean(0)}
for s in SSPS:
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{s}_on_{s}_step8_k16")
    cols, sim = [], []
    for f in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(f); cols.append(z["cols"]); sim.append(z["pr"].astype(np.float64).mean((1, 2)))   # (86, c)
    cols = np.concatenate(cols); sim = np.concatenate(sim, 1)
    err = sim - ys[s][:, cols]
    cw = cw_all[cols]
    def wcorr(a, b):
        a = a - np.average(a, weights=cw); b = b - np.average(b, weights=cw)
        return float(np.average(a * b, weights=cw) / np.sqrt(np.average(a * a, weights=cw) * np.average(b * b, weights=cw)))
    out = []
    for pn, pm in preds.items():
        out.append(f"{pn}: early {wcorr(pm[cols], err[:20].mean(0)):+.2f} late {wcorr(pm[cols], err[56:].mean(0)):+.2f}")
    print(f"{s} (cells {len(cols)}) | " + " | ".join(out), flush=True)
