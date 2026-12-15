"""Daily-field cache for the OCEAN cells of one longitude phase, in the layout of scripts/tformer_prep.py, so that
`run_idxfit.py --mode submit --cache <this cache>` renders the unscored ocean cells with the same generator as the
land cells (no index values copied from another model into a submission).

Cells: AR6 mask < 0 on the stride-4 grid of longitude phase --lon-offset (the complement of tformer_prep's land set).
Ocean cells have no AR6 region; `region` holds a pseudo-region = 100 + 15-degree latitude band, which run_idxfit
only uses as a grouping label (cell weights, pooled-response embedding).

Writes to --out (default outputs/idxfit/ocean_p<offset>):
  cells.npz, daily_{hist,ssp126,ssp370,ssp585}_{var}.npy, local_{key}.npz, statics.npz   as tformer_prep.py
  thr_cells.npz   (365, C) tx90 / tn10 / pr95 from the cache's own 1961-1990 historical dailies (as run_mvx.deploy_thr)
No qstats files (only the `--warp qd` temperature option reads them).

Usage: uv run python scripts/idxfit_ocean_cache.py --lon-offset 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import tformer_prep as TP  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx.indices import base_thresholds  # noqa: E402
from climx.members import ALL_VARS, MONTH_OF_DOY  # noqa: E402
from full_submit import HIST_FILES, year_grid  # noqa: E402


def ocean_cells(lon_offset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = np.arange(lon_offset, TP.N_LON, TP.STRIDE)
    idx = np.flatnonzero(~MF.land(cols))
    i_lat, jj = idx // len(cols), idx % len(cols)
    return idx, i_lat, cols[jj]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--lon-offset", type=int, required=True, choices=range(TP.STRIDE))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or Path(f"outputs/idxfit/ocean_p{args.lon_offset}")
    out.mkdir(parents=True, exist_ok=True)
    cal = json.loads((args.cache / "calendar.json").read_text())
    idx, i_lat, j_lon = ocean_cells(args.lon_offset)
    lat, lon = MF.LATS[i_lat], j_lon * 1.25
    if (MF.MASK[i_lat, j_lon] >= 0).any():
        raise ValueError("land cell in the ocean subset")
    region = (100 + np.clip((lat + 90.0) // 15.0, 0, 11)).astype(np.int16)
    # key name `land_idx` kept: run_tformer.Fold reads it as "position in the stride-4 grid of this phase"
    np.savez(out / "cells.npz", land_idx=idx, lat=lat, lon=lon, region=region,
             coslat=np.cos(np.deg2rad(lat)), i_lat=i_lat, j_lon=j_lon)
    TP.log(f"{len(idx)} ocean cells of {MF.NLAT * TP.N_LON // TP.STRIDE} stride-{TP.STRIDE} cells (phase {args.lon_offset}), "
           f"{len(np.unique(region))} latitude-band pseudo-regions")

    sources = {"hist": [(f, cal[f]) for f in HIST_FILES]} | {s: [(f"train_{s}", cal[f"train_{s}"])] for s in TP.SSPS}
    for key, files in sources.items():
        for v in ALL_VARS:
            dst = out / f"daily_{key}_{v}.npy"
            if dst.exists():
                continue
            flat = np.concatenate([TP.load_land(args.cache, f, v, i_lat, j_lon) for f, _ in files])
            year = np.concatenate([np.array(c["year"]) for _, c in files])
            doy = np.concatenate([np.array(c["doy"]) for _, c in files])
            np.save(dst, year_grid(flat, year, doy))
            TP.log(f"daily {key}/{v} done")

    for key in ("historical",) + TP.SSPS + ("ssp245",):
        z = np.load(args.cache / f"forcing_{key}.npz")
        np.savez(out / f"local_{key}.npz", **{k: z[k][:, i_lat, j_lon] for k in ("so2", "bc", "om")})
    TP.log("local forcings done")

    g = {v: np.load(out / f"daily_hist_{v}.npy", mmap_mode="r") for v in ALL_VARS}
    h = {v: g[v][:51] for v in ALL_VARS}   # statics from 1850-1900, as tformer_prep.py
    tas_m = np.stack([h["tas"][:, MONTH_OF_DOY == m].mean(axis=(0, 1)) for m in range(12)])
    statics = np.stack([
        h["tas"].mean(axis=(0, 1)) - 273.15,
        np.log1p(h["pr"].mean(axis=(0, 1))),
        (h["tasmax"] - h["tasmin"]).mean(axis=(0, 1)),
        tas_m.max(0) - tas_m.min(0),
        (h["pr"] >= 1.0).mean(axis=(0, 1)),
        h["tas"].std(axis=(0, 1)),
    ], axis=1).astype(np.float32)
    np.savez(out / "statics.npz", x=statics,
             names=np.array(["tas_C", "log1p_pr", "dtr", "seas_amp", "wet_frac", "tas_sd"]))
    TP.log("statics done")

    if not (out / "thr_cells.npz").exists():
        us = np.arange(1961 - 1850, 1991 - 1850)
        daily = {v: np.asarray(g[v][us], np.float64).reshape(len(us) * 365, -1) for v in ("tasmax", "tasmin", "pr")}
        thr = base_thresholds(daily, np.repeat(us + 1850, 365), np.tile(np.arange(1, 366), len(us)))
        np.savez(out / "thr_cells.npz", **{k: v.astype(np.float32) for k, v in thr.items()})
        TP.log("thresholds done")
    for v in ALL_VARS:
        if not np.isfinite(np.asarray(g[v][-1])).all():
            raise ValueError(f"non-finite daily values in {v}")
    TP.log(f"ocean cache ready: {out}")


if __name__ == "__main__":
    main()
