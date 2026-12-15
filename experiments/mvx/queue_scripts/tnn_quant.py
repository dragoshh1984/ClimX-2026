# Diagnostic: NH (>=30N) DJF daily tasmin quantiles, sim vs truth, on the in-sample SSP3-7.0 recon dumps.
import glob
import sys
import numpy as np
c = np.load("outputs/tformer/cache/cells.npz"); lat = c["lat"]
truth = np.load("outputs/tformer/cache/daily_ssp370_tasmin.npy", mmap_mode="r")
djf = np.r_[0:59, 334:365]
P = [0.5, 2, 10, 50, 90]
for tag in sys.argv[1:]:
    D = f"outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_stat_mc3_oyd05_txd_{tag}_ptl_n20_cal364_s0/ssp126_on_ssp370_stride8"
    files = sorted(glob.glob(D + "/daily_dump_c*.npz"))
    cols = np.concatenate([np.load(f)["cols"] for f in files])
    sim = np.concatenate([np.load(f)["tasmin"] for f in files], -1).astype(float)[:, djf]   # (86, 90, 2, C)
    t = np.asarray(truth[:, :, cols], float)[:, djf]
    m = lat[cols] >= 30
    for per, ys in (("2015-39", slice(0, 25)), ("2075-00", slice(61, 86))):
        qs = np.percentile(sim[ys][..., m].reshape(-1, m.sum()), P, axis=0)
        qt = np.percentile(t[ys][..., m].reshape(-1, m.sum()), P, axis=0)
        # lag-1 autocorrelation of DJF daily anomalies (pooled), sim vs truth
        print(f"{tag:10s} {per} NH>=30N DJF tasmin sim-truth (K) at p" + " ".join(f"{p:g}:{d:+.2f}" for p, d in zip(P, (qs - qt).mean(1))))
