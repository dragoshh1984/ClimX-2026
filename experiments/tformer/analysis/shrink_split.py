"""ANALYSIS ONLY (index-map scaling is never a submission operation). Where does the ~0.8x optimum for pr indices /
CSDI come from? Split the arm's predicted temporal anomaly into a slow part (21-y running mean of the anomaly) and the
year-to-year residual, and scale each separately: pred' = mean + bs * slow + bf * fast."""
import sys
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
SSPS = ("ssp126", "ssp370", "ssp585")
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
cols = np.arange(0, 288, 4)
IDX = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm", "CSDI", "TXx", "SU")
def smooth(a, w=21):
    k = np.ones(w) / w; pad = np.pad(a, ((w // 2, w // 2), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda x: np.convolve(x, k, mode="valid"), 0, pad)
grid = [0.0, 0.5, 0.8, 1.0, 1.2]
for f in SSPS:
    z = np.load(RUN.format(TAG[f], f, f)); T = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
    print("==", f, flush=True)
    for k in IDX:
        t = T[k].astype(np.float64); p = z[k].astype(np.float64)
        m = p.mean(0); a = p - m; s = smooth(a); r = a - s
        def sc(bs, bf):
            nn, v = MF.cell_nnse(t, m + bs * s + bf * r); return MF.region_score(nn, v, cols)
        base = sc(1, 1)
        slow = {b: sc(b, 1) - base for b in grid}
        fast = {b: sc(1, b) - base for b in grid}
        bs_, bf_ = max(slow, key=slow.get), max(fast, key=fast.get)
        print(f"  {k:6s} base {base:+.4f} | scale slow: best {bs_} ({slow[bs_]:+.4f}) | scale yr-to-yr: best {bf_} ({fast[bf_]:+.4f})"
              f" | sd fast/slow {r.std():.3f}/{s.std():.3f}", flush=True)
