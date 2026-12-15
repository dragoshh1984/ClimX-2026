"""Q-01 (ANALYSIS ONLY — index-map post-processing breaks rules 1/2; never submit): how much would smoothing v13's
index maps in time, or fitting a per-cell polynomial in year, gain locally? Sizes whether the LB top is reachable in-rules."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
ROOT = Path("/home/babi/projects/ClimX-2026")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import full_loso as FL, run_tformer as RT
from climx.indices import INDEX_ORDER
A = ROOT / "outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0"
cols = np.arange(0, 288, 4)
hard = np.zeros(RT.MFN_CELLS, bool)
hard[json.loads((ROOT / "experiments/roggi/hard_cells_full_stride4.json").read_text())["cells_flat"]] = True
t = np.arange(84.0); t = (t - t.mean()) / t.std()
def keep_edges(v, mid):  # 2015 (anchor) and 2100 (364-day year) kept as is; only interior years smoothed
    o = v.copy(); o[1:-1] = mid; return o
def poly(y, d):
    X = np.vander(t, d + 1)
    return X @ np.linalg.lstsq(X, y, rcond=None)[0]
out = {}
for f in ("ssp126", "ssp370", "ssp585"):
    truth = dict(np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz"))
    a = np.load(A / f / f"pred_{f}.npz"); base = {k: a[k].astype(np.float64) for k in INDEX_ORDER}
    variants = {"v13": base}
    for w in (5, 11, 21):
        variants[f"runmean{w}"] = {k: keep_edges(v, uniform_filter1d(v[1:-1], w, axis=0, mode="nearest")) for k, v in base.items()}
    for d in (1, 2, 3):
        variants[f"poly{d}"] = {k: keep_edges(v, poly(v[1:-1], d)) for k, v in base.items()}
    out[f] = {}
    for n, p in variants.items():
        sc, _ = FL.score(p, truth, cols, hard)
        out[f][n] = sc["score"]
    print(f, " ".join(f"{n}:{v:.5f}({v-out[f]['v13']:+.5f})" for n, v in out[f].items()), flush=True)
json.dump(out, open("/home/babi/projects/ClimX-2026/experiments/research/q01_gap_edges.json", "w"), indent=1)
