"""Build the training cache for the transformer solutions (both families, all query variants).

Cells: the land cells (AR6 mask >= 0) of the stride-4 LOSO grid used by scripts/full_loso.py
(192 rows x 72 columns, lat-major index s = i_lat * 72 + j_lon // 4). Ocean cells are never scored.

Writes to --out (default outputs/tformer/cache):
  cells.npz              land_idx (C,) positions in the 13 824-cell stride-4 grid, lat, lon (deg),
                         region (AR6 id), coslat
  daily_{key}_{var}.npy  (Y, 365, C) float32, key in hist (1850-2014), ssp126, ssp370, ssp585;
                         tas/tasmax/tasmin in K, pr in mm/day
  qstats_{key}.npy       (Y, 12, 4, L, C) float32 per-month empirical quantiles of the daily values,
                         vars (tas, tasmax, tasmin, pr), levels TEMP_LEVELS / PR_LEVELS
  local_{key}.npz        so2, bc, om (Y, C) local annual emissions at each land cell, key in
                         historical, ssp126, ssp370, ssp585, ssp245
  statics.npz            per-cell features from the 1850-1900 historical run only (fold-independent)

Usage: uv run python scripts/tformer_prep.py [--cache data/full_cache] [--out outputs/tformer/cache]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import metric_full as MF  # noqa: E402
from climx.members import ALL_VARS, MONTH_OF_DOY  # noqa: E402
from climx.tformer_data import PR_LEVELS, QLEVEL_TAG, TEMP_LEVELS  # noqa: E402
from full_submit import HIST_FILES, year_grid  # noqa: E402

N_LON, N_BANDS, BAND_ROWS, STRIDE = 288, 16, 12, 4
SSPS = ("ssp126", "ssp370", "ssp585")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def land_cells(lon_offset: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = np.arange(lon_offset, N_LON, STRIDE)
    land = MF.land(cols)
    idx = np.flatnonzero(land)
    i_lat, jj = idx // len(cols), idx % len(cols)
    return idx, i_lat, cols[jj]


def load_land(cache: Path, fname: str, var: str, i_lat: np.ndarray, j_lon: np.ndarray) -> np.ndarray:
    mm = np.load(cache / f"{fname}_{var}.f32", mmap_mode="r")
    parts = []
    for b in range(N_BANDS):
        sel = (i_lat // BAND_ROWS) == b
        if sel.any():
            cols_in_band = (i_lat[sel] % BAND_ROWS) * N_LON + j_lon[sel]
            parts.append(np.asarray(mm[b][:, cols_in_band]))
    return np.concatenate(parts, axis=1)


def month_quantiles(g: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """(Y, 365, C) -> (Y, 12, L, C)."""
    out = np.empty((g.shape[0], 12, len(levels), g.shape[2]), dtype=np.float32)
    for m in range(12):
        out[:, m] = np.quantile(g[:, MONTH_OF_DOY == m], levels, axis=1).transpose(1, 0, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--lon-offset", type=int, default=0, choices=range(STRIDE),
                    help="longitude phase of the stride-4 grid (0 = the LOSO cache; 1-3 complete the full-res land "
                         "set for a submission)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cal = json.loads((args.cache / "calendar.json").read_text())
    idx, i_lat, j_lon = land_cells(args.lon_offset)
    lat, lon = MF.LATS[i_lat], j_lon * 1.25
    region = MF.MASK[i_lat, j_lon].astype(np.int16)
    if (region < 0).any():
        raise ValueError("non-land cell in land subset")
    np.savez(args.out / "cells.npz", land_idx=idx, lat=lat, lon=lon, region=region,
             coslat=np.cos(np.deg2rad(lat)), i_lat=i_lat, j_lon=j_lon)
    log(f"{len(idx)} land cells of {MF.NLAT * N_LON // STRIDE} stride-{STRIDE} cells, "
        f"{len(np.unique(region))} AR6 regions")

    sources = {"hist": [(f, cal[f]) for f in HIST_FILES]} | {s: [(f"train_{s}", cal[f"train_{s}"])] for s in SSPS}
    for key, files in sources.items():
        for v in ALL_VARS:
            dst = args.out / f"daily_{key}_{v}.npy"
            if dst.exists():
                continue
            flat = np.concatenate([load_land(args.cache, f, v, i_lat, j_lon) for f, _ in files])
            year = np.concatenate([np.array(c["year"]) for _, c in files])
            doy = np.concatenate([np.array(c["doy"]) for _, c in files])
            np.save(dst, year_grid(flat, year, doy))
            log(f"daily {key}/{v} done")
        qdst = args.out / f"qstats_{key}{QLEVEL_TAG}.npy"
        if not qdst.exists():
            q = []
            for v in ALL_VARS:
                g = np.load(args.out / f"daily_{key}_{v}.npy", mmap_mode="r")
                q.append(month_quantiles(np.asarray(g), PR_LEVELS if v == "pr" else TEMP_LEVELS))
            np.save(qdst, np.stack(q, axis=2))  # (Y, 12, 4, L, C)
            log(f"qstats {key} done")

    for key in ("historical",) + SSPS + ("ssp245",):
        z = np.load(args.cache / f"forcing_{key}.npz")
        np.savez(args.out / f"local_{key}.npz", **{k: z[k][:, i_lat, j_lon] for k in ("so2", "bc", "om")})
    log("local forcings done")

    # fold-independent statics from 1850-1900 of the historical run (always training data)
    g = {v: np.load(args.out / f"daily_hist_{v}.npy", mmap_mode="r")[:51] for v in ALL_VARS}
    tas_m = np.stack([g["tas"][:, MONTH_OF_DOY == m].mean(axis=(0, 1)) for m in range(12)])  # (12, C)
    statics = np.stack([
        g["tas"].mean(axis=(0, 1)) - 273.15,
        np.log1p(g["pr"].mean(axis=(0, 1))),
        (g["tasmax"] - g["tasmin"]).mean(axis=(0, 1)),
        tas_m.max(0) - tas_m.min(0),
        (g["pr"] >= 1.0).mean(axis=(0, 1)),
        g["tas"].std(axis=(0, 1)),
    ], axis=1).astype(np.float32)
    np.savez(args.out / "statics.npz", x=statics,
             names=np.array(["tas_C", "log1p_pr", "dtr", "seas_amp", "wet_frac", "tas_sd"]))
    log("statics done")


if __name__ == "__main__":
    main()
