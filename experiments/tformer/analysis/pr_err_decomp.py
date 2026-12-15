"""ANALYSIS ONLY (oracle swaps on index maps, never a submission operation). For the submitted arm's precipitation indices
and CSDI: how much score would each error component be worth? Per cell, split pred and truth into 86-y LEVEL, SLOW
(21-y running mean minus level) and FAST (remainder). Swap one component of the prediction for the truth's and rescore.
Level/slow gains = what a better generator could at most buy; fast = truth's unpredictable year-to-year part."""
import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
cols = np.arange(0, 288, 4)
IDX = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm", "CSDI")
def parts(a, w=21):
    lev = a.mean(0)
    k = np.ones(w) / w
    sm = np.apply_along_axis(lambda x: np.convolve(np.pad(x, w // 2, mode="edge"), k, "valid"), 0, a)
    return lev, sm - lev, a - sm
for f in ("ssp126", "ssp370", "ssp585"):
    z = np.load(RUN.format(TAG[f], f, f)); T = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
    out = []
    for k in IDX:
        t = T[k].astype(np.float64); p = z[k].astype(np.float64)
        pl, ps, pf = parts(p); tl, ts, tf = parts(t)
        def sc(x):
            nn, v = MF.cell_nnse(t, x); return MF.region_score(nn, v, cols)
        b = sc(p)
        out.append(f"{k}: base {b:+.4f} | +level {sc(tl + ps + pf) - b:+.4f} | +slow {sc(pl + ts + pf) - b:+.4f} | "
                   f"fast→0 {sc(pl + ps) - b:+.4f} | +level+slow {sc(tl + ts + pf) - b:+.4f}")
    print("==", f); print("\n".join("  " + o for o in out), flush=True)
