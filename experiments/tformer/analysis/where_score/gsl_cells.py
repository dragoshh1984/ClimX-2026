import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
T = {f: np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")["GSL"].astype(np.float64) for f in TAG}
lat = np.repeat(MF.LATS, 72)
for f in TAG:
    p = np.load(RUN.format(TAG[f], f, f))["GSL"].astype(np.float64); t = T[f]
    nn, v = MF.cell_nnse(t, p)
    bad = v & (nn < -0.3) & (t.std(0) < 0.2)
    others = [s for s in TAG if s != f]
    const_tr = np.all([T[s].std(0) < 0.2 for s in others], 0)
    print(f, "cells", bad.sum(), "truth vals", np.unique(t[:, bad]).round(1)[:6], "truth 2100", np.unique(t[-1, bad]),
          "pred mean (yrs<2100) med", np.median(p[:-1, bad].mean(0)).round(3), "pred min", p[:, bad].min().round(1),
          "pred 2100 med", np.median(p[-1, bad]).round(2), "train-truth const too", const_tr[bad].mean().round(2),
          "lats", np.unique(np.round(lat[bad])).astype(int)[:12])
    allc = v & (t.std(0) < 0.2) & MF.land(np.arange(0, 288, 4))
    print("   all near-const valid land cells", allc.sum(), "median nNSE there", np.nanmedian(nn[allc]).round(3),
          "share<0", (nn[allc] < 0).mean().round(2))
