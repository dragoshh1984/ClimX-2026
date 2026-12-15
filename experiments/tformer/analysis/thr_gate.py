"""ANALYSIS ONLY — F4 (`_thr`) falsifier. QDM matches 7 monthly quantile levels and interpolates linearly between them.
Does that interpolation, applied to TRUTH's own monthly quantiles (best case for the model), reproduce truth's annual
threshold-crossing counts (FD tasmin<0C, ID tasmax<0C, SU tasmax>25C, TR tasmin>20C, R10mm pr>=10mm)?
Tails outside the outer levels are pinned to the month's actual min/max (oracle tails), so only the interior
interpolation error is measured. Reports, over cells where the count varies: bias, and variance of the 21-y smoothed
(LF) error relative to the LF variance of the true count."""
import sys
import numpy as np
sys.path.insert(0, "src")
from climx import tformer_data as TD
from climx.members import MONTH_OF_DOY
K0 = 273.15
SPEC = {"FD": ("tasmin", "<", K0), "ID": ("tasmax", "<", K0), "SU": ("tasmax", ">", K0 + 25),
        "TR": ("tasmin", ">", K0 + 20), "R10mm": ("pr", ">=", 10.0)}
def smooth(a, w=21):
    k = np.ones(w) / w
    return np.apply_along_axis(lambda x: np.convolve(np.pad(x, w // 2, mode="edge"), k, "valid"), 0, a)
for scen in ("ssp370", "ssp126"):
    cells = np.arange(0, 6963, 7)
    for name, (v, op, thr) in SPEC.items():
        x = np.load(f"outputs/tformer/cache/daily_{scen}_{v}.npy", mmap_mode="r")[:, :, cells].astype(np.float64)
        lev = TD.PR_LEVELS if v == "pr" else TD.TEMP_LEVELS
        true_c = np.zeros((86, len(cells))); interp_c = np.zeros_like(true_c)
        for m in range(12):
            d = x[:, MONTH_OF_DOY == m]                                  # (86, nd, C)
            nd = d.shape[1]
            q = np.quantile(d, lev, axis=1)                              # (L, 86, C)
            qq = np.concatenate([d.min(1)[None], q, d.max(1)[None]])     # oracle tails
            pp = np.concatenate([[0.0], lev, [1.0]])
            # CDF at thr by linear interpolation in quantile space, per (year, cell)
            below = (qq < thr).sum(0)                                    # number of knots below thr
            i = np.clip(below - 1, 0, len(pp) - 2)
            q0 = np.take_along_axis(qq, i[None], 0)[0]; q1 = np.take_along_axis(qq, (i + 1)[None], 0)[0]
            f = np.where(q1 > q0, (thr - q0) / np.where(q1 > q0, q1 - q0, 1), 0.0)
            cdf = np.clip(pp[i] + np.clip(f, 0, 1) * (pp[i + 1] - pp[i]), 0, 1)
            cdf = np.where(below == 0, 0.0, np.where(below == len(pp), 1.0, cdf))
            interp_c += nd * (cdf if op == "<" else 1 - cdf)
            true_c += (d < thr).sum(1) if op == "<" else ((d > thr).sum(1) if op == ">" else (d >= thr).sum(1))
        ok = true_c.std(0) > 0.5
        e = interp_c - true_c
        lf_e, lf_t = smooth(e[:, ok]), smooth(true_c[:, ok] - true_c[:, ok].mean(0))
        print(f"{scen} {name:5s} cells {ok.sum():4d} | mean count {true_c[:, ok].mean():6.1f} d | bias {e[:, ok].mean():+.2f} d"
              f" (|bias|/sd_y {np.median(np.abs(e[:, ok].mean(0)) / true_c[:, ok].std(0)):.2f})"
              f" | LF err var / LF true var {np.median(lf_e.var(0) / np.maximum(lf_t.var(0), 1e-9)):.3f}"
              f" | yr err sd / yr sd {np.median(e[:, ok].std(0) / true_c[:, ok].std(0)):.2f}", flush=True)
