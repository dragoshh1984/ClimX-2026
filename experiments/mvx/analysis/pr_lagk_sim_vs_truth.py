"""Heavy-rain persistence at lags 1..5 and 5-day-total tail, sim (dump) vs truth, wet-enough cells."""
import sys, glob, numpy as np
truth = np.load("outputs/tformer/cache/daily_ssp126_pr.npy", mmap_mode="r")
Q = 0.01
for d in sys.argv[1:]:
    res = []
    for f in sorted(glob.glob(d + "/daily_dump_c*.npz")):
        z = np.load(f); cols = z["cols"]; sim = z["pr"]
        for ci, col in enumerate(cols):
            t = np.asarray(truth[:, :, col]).reshape(-1, 1).astype(np.float64)
            if (t > 1.0).mean() < 0.2: continue
            s = sim[:, :, :, ci].reshape(-1, sim.shape[2]).astype(np.float64)
            row = []
            for x in (t, s):
                thr = np.quantile(x, 1 - Q, axis=0)
                h = x > thr
                lam = [np.mean([(h[k:, j] & h[:-k, j]).sum() / max(h[:-k, j].sum(), 1) for j in range(x.shape[1])]) for k in range(1, 6)]
                c5 = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0); r5 = c5[5:] - c5[:-5]
                yr = r5[: (len(r5) // 365) * 365].reshape(-1, 365, x.shape[1]).max(1)   # annual max 5-day total
                row.append(lam + [yr.mean() / x.mean()])
            res.append(row)
    r = np.array(res)
    print(d.split("/")[-2][-45:], f"n={len(r)}")
    print("  lam lag1..5 truth", np.round(r[:, 0, :5].mean(0), 3), "| sim", np.round(r[:, 1, :5].mean(0), 3))
    print("  Rx5day/mean-daily  truth %.2f sim %.2f (ratio %.3f)" % (r[:, 0, 5].mean(), r[:, 1, 5].mean(), (r[:, 1, 5] / r[:, 0, 5]).mean()))
