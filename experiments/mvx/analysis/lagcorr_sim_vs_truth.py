import glob, sys, numpy as np
sys.path.insert(0, "experiments/mvx/analysis")
from tail_dep_sim_vs_truth import anomalies, SEASONS
D = sys.argv[1]
tr = {v: np.load(f"outputs/tformer/cache/daily_ssp126_{v}.npy", mmap_mode="r") for v in ("tas", "tasmax", "tasmin")}
acc = {}
for f in sorted(glob.glob(f"{D}/daily_dump_c*.npz")):
    z = np.load(f)
    for v in tr:
        for ci, col in enumerate(z["cols"]):
            for src, a in (("sim", anomalies(z[v][:, :, :, ci])), ("truth", anomalies(np.asarray(tr[v][:, :, col])[:, :, None]))):
                doy = np.arange(len(a)) % 365
                for sn, days in SEASONS.items():
                    t = np.flatnonzero(np.isin(doy, days)); t = t[(t >= 16) & (t < len(a) - 16)]
                    for lag in (1, 3):
                        r = np.mean([np.corrcoef(a[t - lag, s], a[t, s])[0, 1] for s in range(a.shape[1])])
                        acc.setdefault((v, sn, lag, src), []).append(r)
for v in tr:
    for sn in SEASONS:
        print(v, sn, " ".join(f"lag{l}: truth {np.mean(acc[(v,sn,l,'truth')]):.3f} sim {np.mean(acc[(v,sn,l,'sim')]):.3f}" for l in (1, 3)))
