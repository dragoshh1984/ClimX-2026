"""Residual of a linear AR(5) on the mvx latents, conditional on yesterday's state bin: mean, sd, skew, and the
share of next days still in the same 2% tail, observed vs what a Gaussian residual with the bin's own mean/sd gives."""
import glob, sys
import numpy as np
from scipy.stats import norm, skew
d, step = sys.argv[1], int(sys.argv[2])
SEAS = {"DJF": np.r_[334:365, 0:59], "JJA": np.r_[151:243]}
BINS = [(0, .02), (.02, .1), (.1, .9), (.9, .98), (.98, 1)]
acc = {}
for fpath in sorted(glob.glob(f"{d}/*.npz")):
    z = np.load(fpath); zz = np.concatenate([z["z_hist"], z["z_ssp370"]]).astype(np.float64)
    T = len(zz); doy = np.arange(T) % 365
    for c in range(0, zz.shape[2], step):
        for vi, vn in ((0, "tas"), (1, "tasmax"), (2, "tasmin")):
            x = zz[:, vi, c]
            for sn, days in SEAS.items():
                t = np.flatnonzero(np.isin(doy, days)); t = t[t >= 5]
                L = np.stack([np.ones(len(t))] + [x[t - k] for k in range(1, 6)], 1); y = x[t]
                pred = L @ np.linalg.lstsq(L, y, rcond=None)[0]; r = y - pred
                s0 = r.std()
                qy = np.quantile(x[t - 1], [b for bb in BINS for b in bb])
                lo_thr, hi_thr = np.quantile(y, .02), np.quantile(y, .98)
                for i, (a, b) in enumerate(BINS):
                    m = (x[t - 1] >= np.quantile(x[t - 1], a)) & (x[t - 1] <= np.quantile(x[t - 1], b))
                    rr = r[m]
                    if i == 0:   # stay in the cold 2% tomorrow: observed vs Gaussian(pred, bin sd)
                        obs = (y[m] < lo_thr).mean(); gau = norm.cdf((lo_thr - pred[m]) / s0).mean()
                    elif i == 4:
                        obs = (y[m] > hi_thr).mean(); gau = norm.sf((hi_thr - pred[m]) / s0).mean()
                    else:
                        obs = gau = np.nan
                    acc.setdefault((vn, sn, i), []).append((rr.mean() / s0, rr.std() / s0, skew(rr), obs, gau))
print("var season state-bin | resid mean/sd0 | sd/sd0 | skew | P(stay in 2% tail) obs vs Gaussian-homosked.")
for (vn, sn, i), v in acc.items():
    a = np.nanmean(np.array(v), 0)
    print(f"{vn:6s} {sn} {str(BINS[i]):12s} | {a[0]:+.3f} | {a[1]:.3f} | {a[2]:+.2f} | {a[3]:.3f} vs {a[4]:.3f}")
