import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
cols = np.arange(0, 288, 4)
land = MF.land(cols); mask = MF.MASK[:, cols].ravel() >= 0
lat = np.repeat(MF.LATS, 72)
f = "ssp370"
z = np.load(RUN.format("ampscm", f, f)); T = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
t, p = T["GSL"], z["GSL"]
sat = (t[:-1] == 365).all(0) & (t[-1] == 364)
print("scored-mask cells", mask.sum(), "land", land.sum(), "sat&mask", (sat & mask).sum(), "sat&land", (sat & land).sum())
m = sat & land
print("land sat: pred2100 pct", np.percentile(p[-1, m], [5, 25, 50, 75, 95]), "pred<2100 mean pct", np.percentile(p[:-1, m].mean(0), [5, 50, 95]).round(3))
print("ocean sat pred2100 pct", np.percentile(p[-1, sat & ~land], [5, 50, 95]))
nn, v = MF.cell_nnse(t, p)
print("land sat nNSE pct", np.nanpercentile(nn[m], [5, 25, 50, 75, 95]).round(3))
# other count indices in 2100 for land cells with 0 values etc: TR saturated
for k in ("TR", "SU"):
    tk, pk = T[k], z[k]; s = (tk[:-1] == 365).all(0) & (tk[-1] == 364) & land
    print(k, "land sat", s.sum(), "pred2100 pct", np.percentile(pk[-1, s], [5, 50, 95]) if s.any() else None)
