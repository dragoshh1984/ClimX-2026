# Diagnostic only (never used on submissions): split each run's error vs truth into the slow part (quadratic in year)
# and the year-to-year part, as fractions of the truth's variance, median over land cells.
import sys; sys.path.insert(0, "scripts")
import numpy as np, json
from pathlib import Path
FULL = Path("outputs/roggi/full_loso")
truth = dict(np.load(FULL / "truth_ssp126_stride4.npz"))
runs = {"ref": "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0", "v5": "wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_n337_cal364_s0"}
Z = {k: dict(np.load(f"outputs/tformer/runs/{v}/ssp126/pred_ssp126.npz")) for k, v in runs.items()}
LAND = (Z["v5"]["TXx"] != Z["ref"]["TXx"]).any(0)
print("land cells", LAND.sum())
sc = {k: json.load(open(f"outputs/tformer/runs/{v}/ssp126/score_ssp126.json"))["per_index"] for k, v in runs.items()}
yr = np.arange(86); X = np.stack([np.ones(86), yr, yr ** 2], 1); H = X @ np.linalg.pinv(X)
print(f"{'idx':7} {'score ref/v5':>14} | {'slow err ref/v5':>16} | {'fast err ref/v5':>16} | {'pred fast sd/truth sd ref/v5':>28}")
for ix in truth:
    t = truth[ix].astype(float); m = np.isfinite(t).all(0) & (t.std(0) > 1e-6) & LAND
    t = t[:, m]; vt = t.var(0)
    row = []
    for k in ["ref", "v5"]:
        p = Z[k][ix][:, m].astype(float); e = p - t
        es = H @ e; ef = e - es
        pf = p - H @ p
        row.append((np.median((es ** 2).mean(0) / vt), np.median((ef ** 2).mean(0) / vt), np.median(pf.std(0) / np.sqrt(vt))))
    print(f"{ix:7} {sc['ref'][ix]:+.3f}/{sc['v5'][ix]:+.3f} | {row[0][0]:.3f}/{row[1][0]:.3f}        | {row[0][1]:.3f}/{row[1][1]:.3f}        | {row[0][2]:.3f}/{row[1][2]:.3f}")
print("\nslow(v5) - slow(ref) in truth sd; by quintile of the cell's mean truth index")
for ix in ["FD", "SU", "TXx", "TNn", "CSDI", "SDII", "R95p", "CDD", "Rx5day", "GSL"]:
    t = truth[ix].astype(float); m = np.isfinite(t).all(0) & (t.std(0) > 1e-6) & LAND; t = t[:, m]; sd = t.std(0)
    d = H @ (Z["v5"][ix][:, m] - Z["ref"][ix][:, m]) / sd
    dm = d.mean(0); dtr = d[-20:].mean(0) - d[:20].mean(0)
    q = np.quantile(t.mean(0), [.2, .4, .6, .8]); b = np.searchsorted(q, t.mean(0))
    print(f"{ix:5} mean-shift med {np.median(dm):+.2f} |.| {np.median(abs(dm)):.2f}  trend-diff(late-early) med {np.median(dtr):+.2f} |.| {np.median(abs(dtr)):.2f}  |shift| by quintile",
          " ".join(f"{np.median(abs(dm[b == k])):.2f}" for k in range(5)))
