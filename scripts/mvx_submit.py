"""Assemble the full-res SSP2-4.5 submission of one mvx solution from its four longitude-phase runs.

Each phase is `run_mvx.py eval --fold ssp245 --cache <phase cache>` (outputs/tformer/cache = phase 0,
cache_p1..3 built by `tformer_prep.py --lon-offset k`), writing outputs/mvx/submit/<name>/<cache>/pred_ssp245.npz:
(86, C) per index (per-realization indices, unweighted mean over realizations of this one emulator) + i_lat, j_lon.
The four phases together cover every AR6 land cell (the scored set) exactly once.
Cells outside the AR6 land mask are never scored; they are copied from --base (an earlier submission file), as
scripts/tformer_submit.py does.

Usage: uv run python scripts/mvx_submit.py <name> [--base <submission.parquet>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climx import metric_full as MF  # noqa: E402

N_LAT, N_LON, N_YEARS = 192, 288, 86
PHASES = ("cache", "cache_p1", "cache_p2", "cache_p3")
BASE = Path("outputs/tformer/submit/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0/"
            "submission_pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", type=Path, default=BASE)
    args = ap.parse_args()
    root = Path("outputs/mvx/submit") / args.name
    base = pd.read_parquet(args.base)
    cols = [c for c in base.columns if c != "row_id"]
    n_rows = N_YEARS * N_LAT * N_LON
    if len(base) != n_rows or not (base["row_id"].to_numpy() == np.arange(n_rows)).all():
        raise ValueError("base submission has the wrong rows")
    grid = {k: base[k].to_numpy().reshape(N_YEARS, N_LAT, N_LON).copy() for k in cols}
    filled = np.zeros((N_LAT, N_LON), np.int64)
    for ph in PHASES:
        z = np.load(root / ph / "pred_ssp245.npz")
        i_lat, j_lon = z["i_lat"], z["j_lon"]
        for k in cols:
            if z[k].shape != (N_YEARS, len(i_lat)):
                raise ValueError(f"{ph} {k}: shape {z[k].shape}")
            grid[k][:, i_lat, j_lon] = z[k]
        np.add.at(filled, (i_lat, j_lon), 1)
    land = MF.MASK >= 0
    if (filled[land] != 1).any() or filled[~land].any():
        raise ValueError(f"phase coverage wrong: land cells filled {np.unique(filled[land])}, ocean {filled[~land].sum()}")
    print(f"{land.sum()} land cells from mvx, {(~land).sum()} unscored cells from {args.base.name}")
    df = pd.DataFrame({"row_id": np.arange(n_rows, dtype=np.int64),
                       **{k: grid[k].astype(np.float64).ravel() for k in cols}})
    if not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError("non-finite values")
    m = np.broadcast_to(land, (N_YEARS, N_LAT, N_LON)).ravel()
    for k in cols:
        a, b = df[k].to_numpy()[m], base[k].to_numpy()[m]
        print(f"  {k:7s} land mean {a.mean():9.3f} (base {b.mean():9.3f})  corr {np.corrcoef(a, b)[0, 1]:.4f}")
    if not (240 < df["TXx"].mean() < 320 and 200 < df["TNn"].mean() < 300):
        raise ValueError("TXx/TNn not in Kelvin")
    path = root / f"submission_{args.name}.parquet"
    df.to_parquet(path, index=False)
    print(f"wrote {path} rows={len(df)}")


if __name__ == "__main__":
    main()
