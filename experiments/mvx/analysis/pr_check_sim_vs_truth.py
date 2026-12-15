import sys, glob, numpy as np
sys.path.insert(0, "experiments/mvx/analysis")
from tail_dep_sim_vs_truth import anomalies
truth = np.load("outputs/tformer/cache/daily_ssp126_pr.npy", mmap_mode="r")
for d in sys.argv[1:]:
    fs = sorted(glob.glob(d + "/daily_dump_c*.npz"))
    pass
    st = {k: [] for k in ("lag1", "lag3", "wet", "mean", "p99", "spell")}
    def stats(x):   # x (Y, 365, S)
        a = anomalies(x)
        l1 = np.mean([np.corrcoef(a[1:, s], a[:-1, s])[0, 1] for s in range(a.shape[1])])
        l3 = np.mean([np.corrcoef(a[3:, s], a[:-3, s])[0, 1] for s in range(a.shape[1])])
        w = x > 1.0
        ww = w.reshape(-1, x.shape[2]); pww = (ww[1:] & ww[:-1]).sum() / max(ww[:-1].sum(), 1)
        return l1, l3, w.mean(), x[w].mean(), np.quantile(x[w], 0.99), pww
    rows = []
    for f in fs:
      z = np.load(f); cols = z["cols"]; sim = z["pr"]
      for ci, col in enumerate(cols):
        t = np.asarray(truth[:, :, col])[:, :, None]
        if (t > 1.0).mean() < 0.2: continue
        rows.append((stats(t), stats(sim[:, :, :, ci])))
    r = np.array(rows)  # (n, 2, 6)
    print(d.split("/")[-2][-40:] if "mvx" in d else d[-20:], f"n={len(r)}")
    for k, nm in enumerate(("lag1", "lag3", "wetfrac", "wet mean", "wet p99", "P(wet|wet)")):
        print(f"  {nm:10s} truth {r[:,0,k].mean():.3f} sim {r[:,1,k].mean():.3f}")
