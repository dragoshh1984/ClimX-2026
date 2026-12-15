"""ANALYSIS ONLY. Cost of strongly negative cells: score if per-cell nNSE floored at 0 (oracle, never a submission op)."""
import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
from climx.indices import INDEX_ORDER
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
cols = np.arange(0, 288, 4)
for f in TAG:
    z = np.load(RUN.format(TAG[f], f, f)); T = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
    tot = 0; parts = []
    for k in INDEX_ORDER:
        t = T[k].astype(np.float64); p = z[k].astype(np.float64)
        nn, v = MF.cell_nnse(t, p)
        base = MF.region_score(nn, v, cols)
        fl = MF.region_score(np.where(nn < -0.3, 0, nn), v, cols)
        neg = v & (nn < -0.3)
        land = MF.land(cols)
        # characterise: truth sd and |mean error|/sd in those cells
        sd = t.std(0); me = (t - p).mean(0)
        desc = f"n={int((neg & land).sum())}" + (f" med|bias|/sd={np.median(np.abs(me[neg])/sd[neg]):.2f} med sd={np.median(sd[neg]):.3g}" if neg.any() else "")
        parts.append(f"{k}:{fl-base:+.4f}({desc})"); tot += (fl - base) / 15
    print(f, f"floor(<-0.3 -> 0) mean gain {tot:+.4f}"); print("   " + "\n   ".join(parts))
