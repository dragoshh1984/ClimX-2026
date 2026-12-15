"""Build the full stride-4 daily cache (land AND ocean) for the mvx cloud layer.

Same source and same day-grid logic as scripts/tformer_prep.py (which keeps only the 6963 land cells), but for
all 13 824 cells of the stride-4 grid: 192 latitude rows x 72 longitude columns, j_lon = 0, 4, ..., 284,
lat-major index s = i_lat * 72 + j_lon // 4.

Writes to --out (default outputs/mvx/cache_full):
  cells.npz              i_lat, j_lon, lat, lon (deg), land (bool), region (AR6 id, -1 = ocean), coslat,
                         land_pos (C_land,) positions of the land cells in this grid, in the same order as
                         outputs/tformer/cache/cells.npz (so daily_full[..., land_pos] == tformer daily)
  daily_{key}_{var}.npy  (Y, 365, 13824) float32, key in hist (1850-2014), ssp126, ssp370, ssp585;
                         tas/tasmax/tasmin in K, pr in mm/day. Missing calendar days are filled with the
                         previous day (full_submit.year_grid), identical to the tformer cache.

Usage: uv run python scripts/mvx_cache_full.py [--keys hist ssp126 ...] [--vars tas pr ...] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import metric_full as MF  # noqa: E402
from climx.members import ALL_VARS  # noqa: E402
from full_submit import HIST_FILES, year_grid  # noqa: E402

N_LON, N_BANDS, BAND_ROWS, STRIDE = 288, 16, 12, 4
N_COLS = N_LON // STRIDE
SOURCES = {"hist": list(HIST_FILES), "ssp126": ["train_ssp126"], "ssp370": ["train_ssp370"],
           "ssp585": ["train_ssp585"]}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def band_columns() -> np.ndarray:
    """Columns of one (T, 12*288) band that belong to the stride-4 grid, row-major (row, j_lon)."""
    rows, cols = np.meshgrid(np.arange(BAND_ROWS), np.arange(0, N_LON, STRIDE), indexing="ij")
    return (rows * N_LON + cols).ravel()


def load_full(cache: Path, fname: str, var: str) -> np.ndarray:
    mm = np.load(cache / f"{fname}_{var}.f32", mmap_mode="r")
    if mm.shape[0] != N_BANDS or mm.shape[2] != BAND_ROWS * N_LON:
        raise ValueError(f"unexpected band layout {mm.shape} in {fname}_{var}")
    cols = band_columns()
    out = np.empty((mm.shape[1], N_BANDS * len(cols)), dtype=np.float32)
    for b in range(N_BANDS):
        out[:, b * len(cols):(b + 1) * len(cols)] = mm[b][:, cols]
    return out


def build_one(cache: Path, out: Path, key: str, var: str) -> str:
    dst = out / f"daily_{key}_{var}.npy"
    if dst.exists():
        return f"{key}/{var} exists"
    t0 = time.time()
    cal = json.loads((cache / "calendar.json").read_text())
    files = SOURCES[key]
    flat = np.concatenate([load_full(cache, f, var) for f in files])
    year = np.concatenate([np.array(cal[f]["year"]) for f in files])
    doy = np.concatenate([np.array(cal[f]["doy"]) for f in files])
    grid = year_grid(flat, year, doy)
    del flat
    tmp = out / f"daily_{key}_{var}.tmp.npy"
    np.save(tmp, grid)
    tmp.rename(dst)
    return f"{key}/{var} {grid.shape} {time.time() - t0:.0f}s"


def write_cells(out: Path, tformer_cells: Path) -> None:
    i_lat, jj = np.divmod(np.arange(MF.NLAT * N_COLS), N_COLS)
    j_lon = jj * STRIDE
    region = MF.MASK[i_lat, j_lon].astype(np.int16)
    land = region >= 0
    lat = MF.LATS[i_lat]
    land_pos = np.flatnonzero(land)
    if tformer_cells.exists():
        ref = np.load(tformer_cells)
        if not np.array_equal(ref["land_idx"], land_pos):
            raise ValueError("land ordering differs from the tformer cache")
    np.savez(out / "cells.npz", i_lat=i_lat, j_lon=j_lon, lat=lat, lon=j_lon * 1.25, land=land, region=region,
             coslat=np.cos(np.deg2rad(lat)), land_pos=land_pos)
    log(f"cells: {len(land)} cells, {land.sum()} land")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/mvx/cache_full"))
    ap.add_argument("--tformer-cells", type=Path, default=Path("outputs/tformer/cache/cells.npz"))
    ap.add_argument("--keys", nargs="+", default=list(SOURCES))
    ap.add_argument("--vars", nargs="+", default=list(ALL_VARS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_cells(args.out, args.tformer_cells)
    jobs = [(k, v) for k in args.keys for v in args.vars]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(build_one, [args.cache] * len(jobs), [args.out] * len(jobs), *zip(*jobs)):
            log(msg)


if __name__ == "__main__":
    main()
