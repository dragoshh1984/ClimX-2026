"""Precipitation-side comparison: seqgen run(s) vs idxfit v10 and analog v3a, per fold.

Every seqgen prediction already carries v10's temperature indices, so its total score IS the hybrid
"v10 temperature + seqgen precipitation". The control hybrid "v10 temperature + v3a precipitation" is assembled here
column-wise (field-level combination; no weights) and scored with the same fold scorer.

Per precipitation index and prediction: nNSE (region score), and the error split of experiments/idxfit's spell
diagnosis (fractions of the truth's variance, stride-4 cells): 86-y mean bias, linear-trend error, rest; plus the
prediction's own detrended year-to-year variance ("roughness") and 2 cov(pred, truth) of the detrended parts.
Usage: uv run python experiments/seqgen/analysis/compare.py <seqgen run dir> [...] --folds ssp126,ssp370,ssp585
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import full_loso as FL  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

PR = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
V10 = ROOT / ("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3"
              "_pen10_n729_gmtsm21_cal364_s0")
V3A = ROOT / "outputs/tformer/runs/analog_lap1.5_n160_ms_same0.1-4_gtb21_cal364_s0"
t_ = np.arange(86) - 42.5


def split(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    e = p - y
    mb = e.mean(0)
    sl = (t_[:, None] * (e - mb)).sum(0) / (t_ ** 2).sum()
    rest = e - mb - sl * t_[:, None]

    def detr(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(0)
        return a - t_[:, None] * (t_[:, None] * a).sum(0) / (t_ ** 2).sum()

    pd, yd = detr(p), detr(y)
    v = y.var(0).mean() + 1e-12
    return {"bias": float((mb ** 2).mean() / v), "trend": float(((sl * t_[:, None]) ** 2).mean() / v),
            "rest": float((rest ** 2).mean() / v), "rough": float((pd ** 2).mean() / v),
            "2cov": float(2 * (pd * yd).mean() / v),
            "bias_sd_median_abs": float(np.median(np.abs(mb) / np.sqrt(y.var(0) + 1e-12)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--folds", default="ssp126")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ref", type=Path, default=None, help="reference idxfit run (e.g. v13): scored as is, and for each "
                    "run the field-level hybrid <ref> temperatures + <run> precipitation (ocean cells are the same pangolin "
                    "fill in all these files)")
    a = ap.parse_args()
    cols = np.arange(0, 288, 4)
    hard = np.zeros(RT.MFN_CELLS, bool)
    hard[json.loads((ROOT / "experiments/roggi/hard_cells_full_stride4.json").read_text())["cells_flat"]] = True
    land_idx = np.load(ROOT / "outputs/tformer/cache/cells.npz")["land_idx"]
    res = {}
    for f in a.folds.split(","):
        truth = dict(np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz"))
        v10, v3a = np.load(V10 / f / f"pred_{f}.npz"), np.load(V3A / f / f"pred_{f}.npz")
        preds = {"v10": {k: v10[k] for k in INDEX_ORDER},
                 "v10T+v3aP": {k: (v3a[k] if k in PR else v10[k]) for k in INDEX_ORDER}}
        ref = None
        if a.ref is not None:
            zr = np.load(a.ref / f / f"pred_{f}.npz")
            ref = {k: zr[k] for k in INDEX_ORDER}
            preds["REF " + a.ref.name] = ref
        for r in a.runs:
            z = np.load(r / f / f"pred_{f}.npz")
            preds[r.name] = {k: z[k] for k in INDEX_ORDER}
            if ref is not None:
                preds["REF-T + " + r.name + " P"] = {k: (z[k] if k in PR else ref[k]) for k in INDEX_ORDER}
        res[f] = {}
        for name, p in preds.items():
            sc, _ = FL.score(p, truth, cols, hard)
            row = {"score": sc["score"], "hard": sc["hard"], "typical": sc["typical"],
                   "pr6": float(np.mean([sc["per_index"][k] for k in PR])),
                   "per_index": {k: sc["per_index"][k] for k in PR}}
            for k in PR:
                y = np.asarray(truth[k], np.float64)[:, land_idx]
                q = np.asarray(p[k], np.float64)[:, land_idx]
                ok = np.isfinite(y).all(0) & np.isfinite(q).all(0)
                row[f"split_{k}"] = split(q[:, ok], y[:, ok])
            res[f][name] = row
            print(f"{f} {name[:90]:90s} score {row['score']:.5f} (hard {row['hard']:.4f} typ {row['typical']:.4f}) "
                  f"pr6 {row['pr6']:+.5f} | " + " ".join(f"{k} {row['per_index'][k]:+.4f}" for k in PR), flush=True)
            print("    split (bias/trend/rest/rough, |bias| sd median): " + "  ".join(
                f"{k} {row[f'split_{k}']['bias']:.4f}/{row[f'split_{k}']['trend']:.4f}/{row[f'split_{k}']['rest']:.4f}/"
                f"{row[f'split_{k}']['rough']:.4f},{row[f'split_{k}']['bias_sd_median_abs']:.2f}" for k in PR), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
