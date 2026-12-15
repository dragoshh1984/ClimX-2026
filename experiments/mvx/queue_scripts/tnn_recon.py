# Diagnostic only: on the in-sample SSP3-7.0 reconstruction dumps (2 realizations/cell, daily tasmin), is the
# Northern annual-minimum tasmin (TNn proxy, no calendar subtleties) already too cold? -> dynamics vs forced delta.
import glob
import sys
import numpy as np
c = np.load("outputs/tformer/cache/cells.npz"); lat = c["lat"]
truth = np.load("outputs/tformer/cache/daily_ssp370_tasmin.npy", mmap_mode="r")
for tag in sys.argv[1:]:
    D = f"outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_stat_mc3_oyd05_txd_{tag}_ptl_n20_cal364_s0/ssp126_on_ssp370_stride8"
    files = sorted(glob.glob(D + "/daily_dump_c*.npz"))
    cols = np.concatenate([np.load(f)["cols"] for f in files])
    sim = np.concatenate([np.load(f)["tasmin"] for f in files], -1).astype(float)      # (86, 365, 2, C)
    t = np.asarray(truth[:, :, cols], float)                                          # (86, 365, C)
    smin, tmin = sim.min(1).mean(1), t.min(1)                                         # (86, C)
    sdj = sim[:, np.r_[0:59, 334:365]].std((1, 2)).mean(0); tdj = t[:, np.r_[0:59, 334:365]].std(1).mean(0)
    for a, b in ((30, 50), (50, 65), (65, 90), (-90, -30), (-30, 30)):
        m = (lat[cols] >= a) & (lat[cols] < b)
        e = (smin - tmin)[:, m]
        print(f"{tag:10s} {a:4d}..{b:3d} n {m.sum():3d}  annual-min tasmin err {e.mean():+.2f} K (early {e[:25].mean():+.2f} late {e[61:].mean():+.2f})"
              f"  DJF daily sd sim/truth {np.median(sdj[m] / tdj[m]):.3f}")
