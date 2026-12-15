"""Assemble and verify the SSP2-4.5 submission of one idxfit configuration. Does NOT upload.

The deployment emulator (`run_idxfit.py --mode submit --fold ssp245`, all three SSPs train) is rendered once per
longitude phase of the full grid (tformer caches `cache`, `cache_p1`, `cache_p2`, `cache_p3`: the land cells with
j_lon % 4 == phase). This script places the four `pred_land.npz` on the 192 x 288 grid, fills the ocean cells
(never scored) from pangolin's submission, and checks row count, row order, finiteness and Kelvin units.

`--ocean`: the ocean cells come from the SAME emulator instead (rendered on the caches of
scripts/idxfit_ocean_cache.py, `outputs/idxfit/ocean_p0..3`): no value of the file is taken from another model.
Written next to the default file as `submission_<name>_allcells.parquet`.

Usage:
  uv run python scripts/idxfit_submit.py --name <run name under outputs/idxfit/submit>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_LAT, N_LON, N_YEARS = 192, 288, 86
SUB_COLUMNS = ("TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "Rx5day", "CDD", "CWD",
               "R95p", "R10mm", "SDII")
PHASES = ("cache", "cache_p1", "cache_p2", "cache_p3")
OCEAN_PHASES = ("ocean_p0", "ocean_p1", "ocean_p2", "ocean_p3")
PANGOLIN = Path("outputs/roggi/full/pangolin_s0_n243/submission_pangolin.parquet")
N_ROWS = N_YEARS * N_LAT * N_LON   # 4,755,456


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", type=Path, default=Path("outputs/idxfit/submit"))
    ap.add_argument("--compare", type=Path, default=None, help="another submission parquet to compare with "
                    "(land mean, correlation, mean absolute difference per index; also an independent row-order check)")
    ap.add_argument("--ocean", action="store_true",
                    help="ocean cells from this emulator's own renders on outputs/idxfit/ocean_p0..3 (never from "
                         "pangolin); output submission_<name>_allcells.parquet")
    args = ap.parse_args()
    run = args.root / args.name
    ref = pd.read_parquet(PANGOLIN)
    if len(ref) != N_ROWS or not np.array_equal(ref["row_id"].to_numpy(), np.arange(N_ROWS)):
        raise ValueError(f"{PANGOLIN}: unexpected rows / row order")
    grid = {k: ref[k].to_numpy(np.float64).reshape(N_YEARS, N_LAT, N_LON).copy() for k in SUB_COLUMNS}
    land = np.zeros((N_LAT, N_LON), bool)
    for ph, cname in enumerate(PHASES):
        path = run / cname / "pred_land.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing phase: {path}")
        z = np.load(path)
        i, j = z["i_lat"], z["j_lon"]
        cells = np.load(Path("outputs/tformer") / cname / "cells.npz")
        if len(i) != len(cells["i_lat"]):
            raise ValueError(f"{path}: {len(i)} cells, cache has {len(cells['i_lat'])} (smoke run?)")
        if not (j % 4 == ph).all() or land[i, j].any():
            raise ValueError(f"{path}: cells are not longitude phase {ph}, or overlap another phase")
        land[i, j] = True
        for k in SUB_COLUMNS:
            if z[k].shape != (N_YEARS, len(i)):
                raise ValueError(f"{path}: {k} has shape {z[k].shape}")
            grid[k][:, i, j] = z[k]
    if args.ocean:
        ocean = np.zeros((N_LAT, N_LON), bool)
        for ph, cname in enumerate(OCEAN_PHASES):
            path = run / cname / "pred_land.npz"
            if not path.exists():
                raise FileNotFoundError(f"missing ocean phase: {path}")
            z = np.load(path)
            i, j = z["i_lat"], z["j_lon"]
            cells = np.load(Path("outputs/idxfit") / cname / "cells.npz")
            if len(i) != len(cells["i_lat"]) or not (np.array_equal(i, cells["i_lat"]) and np.array_equal(j, cells["j_lon"])):
                raise ValueError(f"{path}: cells do not match outputs/idxfit/{cname}/cells.npz")
            if not (j % 4 == ph).all() or land[i, j].any() or ocean[i, j].any():
                raise ValueError(f"{path}: cells are not longitude phase {ph}, or overlap land / another phase")
            ocean[i, j] = True
            for k in SUB_COLUMNS:
                if z[k].shape != (N_YEARS, len(i)):
                    raise ValueError(f"{path}: {k} has shape {z[k].shape}")
                grid[k][:, i, j] = z[k]
        if not (land | ocean).all() or (land & ocean).any():
            raise ValueError(f"land + ocean renders cover {int((land | ocean).sum())} of {N_LAT * N_LON} cells")
    df = pd.DataFrame({"row_id": np.arange(N_ROWS, dtype=np.int64), **{k: grid[k].ravel() for k in SUB_COLUMNS}})
    vals = df[list(SUB_COLUMNS)].to_numpy()
    if len(df) != N_ROWS or not np.isfinite(vals).all():
        raise ValueError("submission has wrong length or non-finite values")
    if not (240 < df["TXx"].mean() < 320 and 200 < df["TNn"].mean() < 300):
        raise ValueError("TXx / TNn not in Kelvin")
    # row order: row_id = (year - 2015) * 55296 + i_lat * 288 + j_lon; spot-check three cells against the grid
    for y, i, j in ((0, 150, 10), (40, 100, 200), (85, 60, 77)):
        rid = y * N_LAT * N_LON + i * N_LON + j
        if df["TXx"].iloc[rid] != grid["TXx"][y, i, j]:
            raise ValueError("row order check failed")
    lm = np.broadcast_to(land[None], (N_YEARS, N_LAT, N_LON)).ravel()
    report = {"rows": int(len(df)), "land_cells": int(land.sum()), "columns": {}}
    for k in SUB_COLUMNS:
        a, b = df[k].to_numpy()[lm], ref[k].to_numpy()[lm]
        report["columns"][k] = {"land_mean": float(a.mean()), "pangolin_land_mean": float(b.mean()),
                                "land_corr_with_pangolin": float(np.corrcoef(a, b)[0, 1]),
                                "min": float(df[k].min()), "max": float(df[k].max())}
        print(f"  {k:7s} land mean {a.mean():9.3f} (pangolin {b.mean():9.3f})  corr {report['columns'][k]['land_corr_with_pangolin']:.4f}"
              f"  min {df[k].min():9.3f} max {df[k].max():9.3f}")
    if args.compare is not None:
        cmp_ = pd.read_parquet(args.compare)
        if len(cmp_) != N_ROWS or not np.array_equal(cmp_["row_id"].to_numpy(), np.arange(N_ROWS)):
            raise ValueError(f"{args.compare}: unexpected rows / row order")
        report["compare"] = {"file": str(args.compare), "columns": {}}
        for k in SUB_COLUMNS:
            a, b = df[k].to_numpy()[lm], cmp_[k].to_numpy()[lm]
            c = float(np.corrcoef(a, b)[0, 1])
            report["compare"]["columns"][k] = {"land_mean": float(a.mean()), "other_land_mean": float(b.mean()),
                                               "land_corr": c, "land_mean_abs_diff": float(np.abs(a - b).mean())}
            print(f"  vs compare {k:7s} land mean {a.mean():9.3f} / {b.mean():9.3f}  corr {c:.4f}  "
                  f"mean |diff| {np.abs(a - b).mean():.4f}")
            if c < 0.9:
                raise ValueError(f"{k}: land correlation {c:.3f} with {args.compare} (row order or units?)")
    tag = "_allcells" if args.ocean else ""
    if args.ocean:
        om = np.broadcast_to(ocean[None], (N_YEARS, N_LAT, N_LON)).ravel()
        report["ocean_cells"] = int(ocean.sum())
        report["ocean"] = {k: {"min": float(df[k].to_numpy()[om].min()), "mean": float(df[k].to_numpy()[om].mean()),
                               "max": float(df[k].to_numpy()[om].max())} for k in SUB_COLUMNS}
        for k in SUB_COLUMNS:
            print(f"  ocean {k:7s} min {report['ocean'][k]['min']:9.3f} mean {report['ocean'][k]['mean']:9.3f} max {report['ocean'][k]['max']:9.3f}")
    out = run / f"submission_{args.name}{tag}.parquet"
    df.to_parquet(out, index=False)
    (run / f"submission_check{tag}.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out}: {len(df)} rows, {int(land.sum())} land cells from idxfit, ocean from "
          f"{'idxfit (' + str(int(ocean.sum())) + ' cells)' if args.ocean else 'pangolin'}. NOT uploaded.")


if __name__ == "__main__":
    main()
