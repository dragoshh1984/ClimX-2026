import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
lat = np.repeat(MF.LATS, 72)
cols = np.arange(0, 288, 4)
for f in TAG:
    z = np.load(RUN.format(TAG[f], f, f)); t = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")["GSL"]
    p = z["GSL"]
    sat = (t[:-1] == 365).all(0) & (t[-1] == 364)
    nn, v = MF.cell_nnse(t, p)
    print(f, "saturated cells", sat.sum(), "pred2100 values", np.percentile(p[-1, sat], [5, 50, 95]).round(2),
          "pred<2100 mean pct", np.percentile(p[:-1, sat].mean(0), [5, 50, 95]).round(3))
    for name, m in (("NH", sat & (lat > 0)), ("SH", sat & (lat < 0))):
        print("   ", name, m.sum(), "pred2100 med", np.median(p[-1, m]) if m.any() else None,
              "nNSE med", np.nanmedian(nn[m]).round(3) if m.any() else None, "share nNSE<0", (nn[m] < 0).mean().round(2) if m.any() else None)
    # counterfactual (ANALYSIS ONLY): cells sat -> exact truth; region score delta for GSL
    q = p.copy(); q[:, sat] = t[:, sat]
    n2, v2 = MF.cell_nnse(t, q)
    print("    GSL score", round(MF.region_score(nn, v, cols), 4), "-> sat cells exact", round(MF.region_score(n2, v2, cols), 4))
    for k in ("FD", "SU", "ID", "TR"):
        tk, pk = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")[k], z[k]
        for val in (365, 0):
            pass
        satk = (tk[:-1] == 365).all(0) & (tk[-1] == 364)
        n1, v1 = MF.cell_nnse(tk, pk); qk = pk.copy(); qk[:, satk] = tk[:, satk]; n3, v3 = MF.cell_nnse(tk, qk)
        print("   ", k, "sat cells", satk.sum(), "score", round(MF.region_score(n1, v1, cols), 4), "->", round(MF.region_score(n3, v3, cols), 4))
