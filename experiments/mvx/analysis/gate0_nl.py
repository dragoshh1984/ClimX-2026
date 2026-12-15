"""Gate #0 proxy: does a nonlinear lag term explain the residual of a linear AR(5) on the mvx latents?
Per cell, season, variable: r = z_t - linear AR(5) fit; f = z_{t-1}|z_{t-1}| orthogonalised against lags 1..5.
Report corr(r, f), shuffled-f control, and mean residual when z_{t-1} is in its 2% tails."""
import glob, sys
import numpy as np
d, step = sys.argv[1], int(sys.argv[2])
SEAS = {"DJF": np.r_[334:365, 0:59], "JJA": np.r_[151:243]}
rng = np.random.default_rng(0)
out = {}
for fpath in sorted(glob.glob(f"{d}/*.npz")):
    z = np.load(fpath); zz = np.concatenate([z["z_hist"], z["z_ssp370"]]).astype(np.float64)
    T = len(zz); doy = np.arange(T) % 365
    for c in range(0, zz.shape[2], step):
        for vi, vn in ((0, "tas"), (1, "tasmax"), (2, "tasmin"), (3, "pr")):
            x = zz[:, vi, c]
            for sn, days in SEAS.items():
                t = np.flatnonzero(np.isin(doy, days)); t = t[t >= 5]
                L = np.stack([np.ones(len(t))] + [x[t - k] for k in range(1, 6)], 1)
                y = x[t]
                r = y - L @ np.linalg.lstsq(L, y, rcond=None)[0]
                f = x[t - 1] * np.abs(x[t - 1]); f = f - L @ np.linalg.lstsq(L, f, rcond=None)[0]
                b = (f @ r) / (f @ f)
                rc = np.corrcoef(r, f)[0, 1]; ctl = np.corrcoef(r, rng.permutation(f))[0, 1]
                lo, hi = x[t - 1] < np.quantile(x[t - 1], 0.02), x[t - 1] > np.quantile(x[t - 1], 0.98)
                r2 = 1 - ((r - b * f) ** 2).sum() / (r ** 2).sum()
                out.setdefault((vn, sn), []).append((rc, ctl, r[lo].mean(), r[hi].mean(), b, r2))
print("var season | corr(resid, nl) mean ± 2se | shuffled | mean resid after cold-2% / hot-2% day | beta | R2 gain (%)")
for k, v in out.items():
    a = np.array(v); n = len(a)
    print(f"{k[0]:6s} {k[1]} n={n} | {a[:,0].mean():+.4f} ± {2*a[:,0].std()/np.sqrt(n):.4f} | {a[:,1].mean():+.4f} ± {2*a[:,1].std()/np.sqrt(n):.4f}"
          f" | {a[:,2].mean():+.3f} / {a[:,3].mean():+.3f} | {a[:,4].mean():+.4f} | {100*a[:,5].mean():.3f}")
