"""ANALYSIS ONLY — occurrence trend: land-mean (cells equal) annual wet-day frequency (pr >= 1 mm) of seqgen runs vs the
held-out truth (true dailies, read for this diagnostic only). Reports the 2071-2100 minus 2015-2044 change and the rms
of the 11-y smoothed difference. Usage: occ_trend.py <run dir> [...] --folds ssp126,ssp370,ssp585"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--folds", default="ssp126,ssp370,ssp585")
    a = ap.parse_args()
    z = np.load(ROOT / "experiments/seqgen/analysis/counts.npz")
    k = np.ones(11) / 11
    for f in a.folds.split(","):
        c = z[f"c_{f}"].sum(1)                                  # (86, 4, C)
        tr = ((c[:, 1] + c[:, 3]) / np.maximum(c[:, 0] + c[:, 2], 1)).mean(1)
        d_tr = tr[-30:].mean() - tr[:30].mean()
        line = f"{f} truth wet-frac {tr.mean():.4f} change {d_tr:+.4f}"
        for r in a.runs:
            sj = r / f / f"score_{f}.json"
            if not sj.exists():
                continue
            w = np.array(json.loads(sj.read_text()).get("wet_frac_year", []))
            if w.size != 86:
                line += f" | {r.name[:40]}: no per-year wet fraction"
                continue
            dd = np.convolve(w - tr, k, mode="valid")
            line += (f" | {r.name.replace('seqgen_lap1.5_k160_', '')[:48]}: {w.mean():.4f} change "
                     f"{w[-30:].mean() - w[:30].mean():+.4f}, rms smoothed diff {np.sqrt(np.mean(dd ** 2)):.4f}")
        print(line)


if __name__ == "__main__":
    main()
