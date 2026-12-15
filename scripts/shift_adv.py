"""Adversarial validation of the forcing space (covariate-shift diagnostic; uses forcings only, never targets).

For each LOSO fold and for the real deployment (train = hist + 3 SSPs, test = SSP2-4.5): a logistic domain
classifier on per-year forcing features (src/climx/shift.global_features) separates training years from the
target scenario's 2015-2100 years. Reports in-sample and 5-block CV AUC (0.5 = target inside the training
distribution), effective sample size of the density-ratio weights at alpha 0.5 / 1, the most up-weighted training
years, and per-target-year nearest-training-year distance in standardized feature space.
Writes experiments/tformer/SHIFT_ADV.md and outputs/tformer/shift/adv.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
from climx import shift as SH  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.emulate import GmtEmulator  # noqa: E402

FEATS = ("Ghat", "dGhat/dt", "lnCO2", "gSO2", "gBC", "gOM")


def fold_features(P: dict, target: str, full_cache: Path) -> tuple[np.ndarray, np.ndarray, list, dict]:
    train = [s for s in R.SSPS if s != target]
    emu = GmtEmulator(fast=2.0, slow=1000.0).fit(
        [(P["forc"][train[0]], P["gmt_raw"][train[0]], np.arange(251) < R.N_HIST)]
        + [(P["forc"][s], P["gmt_raw"][s], np.arange(251) >= R.N_HIST) for s in train])
    feats = {k: SH.global_features(np.asarray(emu.predict(P["forc"][k])), TD.combined_forcing(full_cache, k))
             for k in train + [target]}
    rows = TD.train_rows(train)
    return np.stack([feats[k][u] for k, u in rows]), feats[target][R.N_HIST:], rows, feats


def main() -> None:
    P = R.prepare(Path("data/lite"))
    fc = Path("data/full_cache")
    res, md = {}, ["# Adversarial validation of the forcing space (covariate-shift diagnostic, forcings only)", "",
                   "Classifier: L2 logistic on " + ", ".join(FEATS) + " per year. AUC 0.5 = target years look like training "
                   "years; 1 = fully separable. ESS = effective number of training rows under the density-ratio weights "
                   "(of 337). Distance = nearest training year in standardized feature space (training-row sd units).", "",
                   "| target | AUC | CV AUC | ESS α=0.5 | ESS α=1 | top-weighted training years (α=1) | NN distance median / max (year) |",
                   "|---|---|---|---|---|---|---|"]
    for target in list(R.SSPS) + [R.TEST]:
        Xtr, Xte, rows, _ = fold_features(P, target, fc)
        w, info = SH.density_ratio(Xtr, Xte)
        _, ess05 = SH.temper(w, 0.5)
        w1, ess1 = SH.temper(w, 1.0)
        top = np.argsort(-w1)[:5]
        mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-9)
        d = np.sqrt((((Xte - mu) / sd)[:, None] - ((Xtr - mu) / sd)[None]) ** 2).sum(-1)
        nn = d.min(1)
        far = int(np.argmax(nn))
        res[target] = {**info, "ess_a05": ess05, "ess_a1": ess1, "nn_median": float(np.median(nn)),
                       "nn_max": float(nn.max()), "nn_max_year": 2015 + far,
                       "top": [f"{rows[i][0] if rows[i][1] >= R.N_HIST else 'hist'}:{1850 + rows[i][1]} ({w1[i]:.1f})" for i in top]}
        r = res[target]
        md.append(f"| {target}{' (deployment)' if target == R.TEST else ''} | {r['auc']:.3f} | {r['auc_cv']:.3f} | "
                  f"{ess05:.0f} | {ess1:.0f} | {', '.join(r['top'])} | {r['nn_median']:.2f} / {r['nn_max']:.2f} ({r['nn_max_year']}) |")
        print(md[-1])
    Path("outputs/tformer/shift").mkdir(parents=True, exist_ok=True)
    Path("outputs/tformer/shift/adv.json").write_text(json.dumps(res, indent=1))
    Path("experiments/tformer/SHIFT_ADV.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
