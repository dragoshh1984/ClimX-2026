"""Paired seed check (in-sample ssp370 recon, never the held-out fold): tail Optuna trial 34 vs the combo2 setting.

Same seeds for both settings (100..104), so the per-seed difference cancels the realization noise both share.
Prints per-seed objectives, the mean paired difference and its standard error; writes
outputs/mvx/optuna/tail_paired.json. Decision rule (NEXT_STEPS): held-out run of trial 34 only if gain > 2 se.
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import mvx_optuna as O  # noqa: E402

SETTINGS = {"combo2": {"p0": 0.98, "scale": 1.0, "K": 90, "hmult": 1.0},
            "trial34": {"p0": 0.9842272324419221, "scale": 0.8665835845380276, "K": 90, "hmult": 1.092867957321723}}
SEEDS = range(100, 105)


def run_seed(seed: int) -> dict:
    return {k: O.tail_eval(**p, seed=seed)["objective_terms_mean"] for k, p in SETTINGS.items()}


if __name__ == "__main__":
    O.tail_load()
    with mp.get_context("fork").Pool(len(SEEDS)) as pool:
        res = dict(zip(SEEDS, pool.map(run_seed, SEEDS)))
    d = np.array([r["trial34"] - r["combo2"] for r in res.values()])
    for s, r in res.items():
        print(f"seed {s}: combo2 {r['combo2']:.4f}  trial34 {r['trial34']:.4f}  diff {r['trial34'] - r['combo2']:+.4f}")
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"mean diff (trial34 - combo2) {d.mean():+.4f}  se {se:.4f}  -> gain/se {-d.mean() / se:.2f} (lower is better)")
    Path("outputs/mvx/optuna/tail_paired.json").write_text(json.dumps(
        {"settings": SETTINGS, "per_seed": res, "mean_diff": float(d.mean()), "se": float(se)}, indent=1))
