"""ANALYSIS ONLY (index-map scaling is never a submission operation). Would a different amplitude of the predicted
per-cell TEMPORAL ANOMALY (pred - its 86-y mean) lower MSE? Global beta per index; and an SNR split by cell."""
import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
from climx.indices import INDEX_ORDER
SSPS = ("ssp126", "ssp370", "ssp585")
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
cols = np.arange(0, 288, 4)
betas = [0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5]
for f in SSPS:
    z = np.load(RUN.format(TAG[f], f, f)); T = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
    print("==", f)
    for k in INDEX_ORDER:
        t = T[k].astype(np.float64); p = z[k].astype(np.float64)
        m = p.mean(0); a = p - m
        snr = a.std(0) / max(1e-9, 1.0)
        row = []
        for b in betas:
            nn, v = MF.cell_nnse(t, m + b * a); row.append(MF.region_score(nn, v, cols))
        # level oracle-free test: replace level by truth's first-20y mean? (not done). Low-SNR cells: anomaly sd / truth sd
        ratio = a.std(0) / np.maximum(t.std(0), 1e-9)
        lo = ratio < np.nanpercentile(ratio[t.var(0) > 1e-6], 33)
        nn0, v = MF.cell_nnse(t, p); nn1, _ = MF.cell_nnse(t, m + 0.0 * a)
        print(f"{k:6s}", " ".join(f"{b}:{s:+.4f}" for b, s in zip(betas, row)),
              f"| lowSNR-third: anom kept {MF.region_score(nn0, v & lo, cols):+.4f} anom dropped {MF.region_score(nn1, v & lo, cols):+.4f}")
