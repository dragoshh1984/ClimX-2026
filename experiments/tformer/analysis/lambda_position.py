"""Where does a prediction sit between two bracketing scenarios? Analysis only (no index post-processing)."""
import numpy as np, sys, pandas as pd
sys.path[:0] = ["scripts", "src"]
import run_tformer as RT
from climx import metric_full as MF
IDX = ["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","SDII","R10mm"]
land = (MF.MASK[:, ::4] >= 0).ravel()
T = {f: np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz") for f in ["ssp126", "ssp370", "ssp585"]}
run = sys.argv[2] if len(sys.argv) > 2 else "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscm_cal364_s0"
P = np.load(f"outputs/tformer/runs/{run}/ssp370/pred_ssp370.npz")
sub = pd.read_parquet(sys.argv[1])
def lm(a): return np.nanmean(np.asarray(a, float)[:, land], 1)      # land mean per year (86,)
def dec(x): return x[56:].mean()                                    # 2071-2100 mean
print("A) LOSO check: held-out SSP3-7.0 sits between SSP1-2.6 and SSP5-8.5. lambda = (x-126)/(585-126), 2071-2100 land mean")
print(f"{'index':7s} {'true':>6s} {'pred':>6s}")
for k in IDX:
    a, b = dec(lm(T["ssp126"][k])), dec(lm(T["ssp585"][k]))
    if abs(b - a) < 1e-6 * max(1, abs(a)): continue
    pk = P[k] if P[k].shape[1] == land.size else None
    if pk is None: print(k, "pred shape", P[k].shape); continue
    print(f"{k:7s} {(dec(lm(T['ssp370'][k]))-a)/(b-a):6.3f} {(dec(lm(pk))-a)/(b-a):6.3f}")
print("\nB) Submission SSP2-4.5: lambda = (x-126)/(370-126), 2071-2100 land mean")
rows = np.arange(192)[:, None] * 288 + np.arange(0, 288, 4)[None, :]
for k in IDX:
    v = sub[k].to_numpy().reshape(86, 55296)[:, rows.ravel()]
    a, b = dec(lm(T["ssp126"][k])), dec(lm(T["ssp370"][k]))
    print(f"{k:7s} {(dec(lm(v))-a)/(b-a):6.3f}")

print("\nC) ANALYSIS-ONLY oracle bound on the ssp370 fold: stretch only the smoothed forced change (keep year-to-year wiggles) of each temperature index by one global factor g")
cols = np.arange(0, 288, 4)
def score(truth, pred):
    nn, val = MF.cell_nnse(truth, pred.astype(np.float64)); return MF.region_score(nn, val, cols)
for k in ["TXx","TNn","SU","TR","FD","ID","WSDI","GSL"]:
    base = T["ssp126"][k].astype(float); tr = T["ssp370"][k]; pr = P[k].astype(float)
    # anchor = 126 truth's 21-y smoothed per-cell climatology (forced part), stretch pred's departure from it
    from scipy.ndimage import uniform_filter1d
    anc = uniform_filter1d(base, 21, axis=0, mode="nearest")
    s0 = score(tr, pr)
    sp = uniform_filter1d(pr, 21, axis=0, mode="nearest")
    out = [f"{g}:{score(tr, anc + g * (sp - anc) + (pr - sp)) - s0:+.4f}" for g in (1.05, 1.1, 1.15)]
    print(f"{k:5s} base {s0:.4f}  " + " ".join(out))
