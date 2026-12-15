"""Score `run_distemu.py --cell-stride k` diagnostic runs on their cell subset, next to a reference run on the SAME cells.

Per index: region-wise nNSE restricted to the subset (metric_full.region_score with `cells`), the per-cell std and
median |.| of the time-mean error (forced-level / climatology error), and the 2015-2029 mean bias.

Usage:
  uv run python scripts/distemu_diag.py --fold ssp126 outputs/smoke_runs/distemu_diag/<name>/ssp126_stride8 [...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climx import metric_full as MF  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

REF = "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0"


def stats(pred: dict, truth: dict, flat: np.ndarray, cells_mask: np.ndarray, cols: np.ndarray) -> dict:
    out = {}
    for k in INDEX_ORDER:
        t = truth[k][:, flat].astype(np.float64)
        p = pred[k].astype(np.float64)
        full_t = truth[k].astype(np.float64)
        full_p = full_t.copy()
        full_p[:, flat] = p
        nn, valid = MF.cell_nnse(full_t, full_p)
        err = (p - t).mean(0)
        out[k] = {"score": MF.region_score(nn, valid, cols, cells_mask), "clim_sd": float(err.std()),
                  "clim_med": float(np.median(np.abs(err))), "early_bias": float((p - t)[:15].mean()),
                  "max_abs_clim": float(np.abs(err).max())}
    out["mean"] = {"score": float(np.mean([out[k]["score"] for k in INDEX_ORDER]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--ref", default=REF, help="reference run on the same fold, or 'none' (e.g. train-SSP recon)")
    args = ap.parse_args()
    land_idx = np.load("outputs/tformer/cache/cells.npz")["land_idx"]
    truth = dict(np.load(f"outputs/roggi/full_loso/truth_{args.fold}_stride4.npz"))
    refp = None if args.ref == "none" else np.load(f"outputs/tformer/runs/{args.ref}/{args.fold}/pred_{args.fold}.npz")
    cols = np.arange(0, 288, 4)
    rows = []
    for run in args.runs:
        z = np.load(run / "pred_land_subset.npz")
        flat = land_idx[z["idx"]]
        mask = np.zeros(truth["TXx"].shape[1], bool)
        mask[flat] = True
        s = stats({k: z[k] for k in INDEX_ORDER}, truth, flat, mask, cols)
        r = stats({k: (refp[k][:, flat] if refp is not None else truth[k][:, flat]) for k in INDEX_ORDER},
                  truth, flat, mask, cols)   # ref 'none' -> the truth itself (score 1, errors 0)
        rows.append((run.parent.name, len(flat), s, r))
    for name, n, s, r in rows:
        print(f"\n{name}  ({n} cells)  mean score {s['mean']['score']:.4f}  ref {r['mean']['score']:.4f}  "
              f"delta {s['mean']['score'] - r['mean']['score']:+.4f}")
        print(f"  {'index':7s} {'score':>8s} {'ref':>8s} {'clim_sd':>9s} {'ref':>8s} {'clim_med':>9s} {'ref':>8s} "
              f"{'early':>8s} {'ref':>8s} {'max|clim|':>10s}")
        for k in INDEX_ORDER:
            a, b = s[k], r[k]
            print(f"  {k:7s} {a['score']:8.4f} {b['score']:8.4f} {a['clim_sd']:9.3f} {b['clim_sd']:8.3f} "
                  f"{a['clim_med']:9.3f} {b['clim_med']:8.3f} {a['early_bias']:8.3f} {b['early_bias']:8.3f} "
                  f"{a['max_abs_clim']:10.2f}")


if __name__ == "__main__":
    main()
