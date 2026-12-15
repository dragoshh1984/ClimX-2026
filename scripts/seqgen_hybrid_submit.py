"""Assemble and verify the field-level hybrid SSP2-4.5 submission: idxfit temperatures + seqgen precipitation.
Does NOT upload.

Field-level combination (CLAUDE.md rule 4): every temperature index (TXx, TNn, SU, TR, FD, ID, WSDI, CSDI, GSL) depends
only on the temperature fields and every precipitation index (Rx5day, CDD, CWD, R95p, R10mm, SDII) only on the
precipitation field. So "realization r = idxfit temperatures r + seqgen precipitation r", indices per realization and
then the realization mean, gives exactly the idxfit file's temperature columns and seqgen's realization-mean
precipitation columns, whatever the pairing of realizations. No weights, no per-index choice: all 6 pr columns come
from seqgen, all 9 temperature columns from idxfit.

Land cells: the six pr columns are replaced by seqgen's renders of the four longitude phases
(`run_seqgen.py submit --cache outputs/tformer/cache{,_p1,_p2,_p3}`). Ocean cells (never scored) keep the base file's
values, i.e. the idxfit emulator's own ocean renders (base = the `_allcells` file).

Usage:
  uv run python scripts/seqgen_hybrid_submit.py --seqgen <run name under outputs/seqgen/submit> --base <parquet>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_LAT, N_LON, N_YEARS = 192, 288, 86
N_ROWS = N_YEARS * N_LAT * N_LON   # 4,755,456
SUB_COLUMNS = ("TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "Rx5day", "CDD", "CWD",
               "R95p", "R10mm", "SDII")
PR = ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")
PHASES = ("cache", "cache_p1", "cache_p2", "cache_p3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqgen", required=True, help="run name under outputs/seqgen/submit")
    ap.add_argument("--base", type=Path, required=True, help="idxfit submission parquet (all cells) giving the "
                    "temperature columns and the ocean cells")
    ap.add_argument("--root", type=Path, default=Path("outputs/seqgen/submit"))
    args = ap.parse_args()
    run = args.root / args.seqgen
    base = pd.read_parquet(args.base)
    if len(base) != N_ROWS or not np.array_equal(base["row_id"].to_numpy(), np.arange(N_ROWS)):
        raise ValueError(f"{args.base}: unexpected rows / row order")
    if list(base.columns) != ["row_id", *SUB_COLUMNS]:
        raise ValueError(f"{args.base}: columns {list(base.columns)}")
    grid = {k: base[k].to_numpy(np.float64).reshape(N_YEARS, N_LAT, N_LON).copy() for k in PR}
    land = np.zeros((N_LAT, N_LON), bool)
    for ph, cname in enumerate(PHASES):
        path = run / cname / "pred_land.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing phase: {path}")
        z = np.load(path)
        i, j = z["i_lat"], z["j_lon"]
        cells = np.load(Path("outputs/tformer") / cname / "cells.npz")
        if not (np.array_equal(i, cells["i_lat"]) and np.array_equal(j, cells["j_lon"])):
            raise ValueError(f"{path}: cells differ from outputs/tformer/{cname}/cells.npz (smoke run?)")
        if not (j % 4 == ph).all() or land[i, j].any():
            raise ValueError(f"{path}: cells are not longitude phase {ph}, or overlap another phase")
        land[i, j] = True
        for k in PR:
            if z[k].shape != (N_YEARS, len(i)) or not np.isfinite(z[k]).all():
                raise ValueError(f"{path}: {k} has shape {z[k].shape} or non-finite values")
            grid[k][:, i, j] = z[k]
    df = base.copy()
    for k in PR:
        df[k] = grid[k].ravel()
    vals = df[list(SUB_COLUMNS)].to_numpy()
    if len(df) != N_ROWS or not np.isfinite(vals).all():
        raise ValueError("submission has wrong length or non-finite values")
    if not (240 < df["TXx"].mean() < 320 and 200 < df["TNn"].mean() < 300):
        raise ValueError("TXx / TNn not in Kelvin")
    for y, i, j in ((0, 150, 10), (40, 100, 200), (85, 60, 77)):
        rid = y * N_LAT * N_LON + i * N_LON + j
        if df["row_id"].iloc[rid] != rid or df["Rx5day"].iloc[rid] != grid["Rx5day"][y, i, j]:
            raise ValueError("row order check failed")
    lm = np.broadcast_to(land[None], (N_YEARS, N_LAT, N_LON)).ravel()
    report = {"rows": int(len(df)), "columns_n": len(SUB_COLUMNS), "land_cells_from_seqgen": int(land.sum()),
              "base": str(args.base), "seqgen": str(run), "columns": {}}
    for k in SUB_COLUMNS:
        a, b = df[k].to_numpy()[lm], base[k].to_numpy()[lm]
        c = float(np.corrcoef(a, b)[0, 1])
        same_ocean = bool(np.array_equal(df[k].to_numpy()[~lm], base[k].to_numpy()[~lm]))
        report["columns"][k] = {"land_mean": float(a.mean()), "base_land_mean": float(b.mean()), "land_corr_with_base": c,
                                "land_mean_abs_diff": float(np.abs(a - b).mean()), "ocean_identical_to_base": same_ocean,
                                "min": float(df[k].min()), "max": float(df[k].max())}
        print(f"  {k:7s} land mean {a.mean():9.3f} (base {b.mean():9.3f})  corr {c:.4f}  mean |diff| {np.abs(a - b).mean():.4f}"
              f"  min {df[k].min():9.3f} max {df[k].max():9.3f}  ocean = base: {same_ocean}")
        if k in PR and c < 0.9:
            raise ValueError(f"{k}: land correlation {c:.3f} with the base (row order or units?)")
        if k not in PR and c != 1.0 and not np.array_equal(a, b):
            raise ValueError(f"{k}: temperature column changed")
    out = run / f"submission_{args.seqgen}_hybrid.parquet"
    df.to_parquet(out, index=False)
    (run / "submission_check_hybrid.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out}: {len(df)} rows x {len(SUB_COLUMNS)} indices + row_id; pr on {int(land.sum())} land cells "
          f"from seqgen, temperatures and ocean from {args.base.name}. NOT uploaded.")


if __name__ == "__main__":
    main()
