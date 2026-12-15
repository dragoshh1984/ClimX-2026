"""Extract every provided forcing at full resolution (192x288) into small per-scenario npz files.

The current pipeline reads forcings from the lite files only (12x18). The transformer solutions use
all distinct inputs, so this writes, per scenario key:
  years                   (Y,)
  CO2 ppm, CH4 ppb, N2O ppb, CFC11eq ppt, CFC12 ppt     (Y,) global annual
  so2, bc, om             (Y, 192, 288) annual-mean local emission maps, float32
                          so2 = SO2 + SO4_PR (SO4_PR is exactly 0.026 x SO2, a duplicate)
                          bc  = BC_AX + BC_N (BC_N is ~9 x BC_AX, a duplicate)
  gSO2, gBC, gOM          (Y,) cos-lat weighted global means of the maps above
Keys: historical (1850-2014, from hist_train_1932_2014, which carries the full historical forcing),
ssp126, ssp370, ssp585, ssp245 (2015-2100).

Usage: uv run python scripts/full_forcing_convert.py [--src data/full] [--dst data/full_cache] [--workers 5]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import netCDF4 as nc
import numpy as np

PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_"
FILES = {"historical": "hist_train_1932_2014", "ssp126": "train_ssp126", "ssp370": "train_ssp370",
         "ssp585": "train_ssp585", "ssp245": "test_forcings_ssp245"}
GHG = {"CO2": ("CO2_LBC", 1e6), "CH4": ("CH4_LBC", 1e9), "N2O": ("N2O_LBC", 1e9),
       "CFC11eq": ("CFC11eq_LBC", 1e12), "CFC12": ("CF2CL2_LBC", 1e12)}
MAPS = {"so2": ("SO2", "SO4_PR"), "bc": ("BC_AX", "BC_N"), "om": ("OM_NI",)}


def annual_map(job: tuple[Path, str, str]) -> tuple[str, str, np.ndarray]:
    src, key, var = job
    ds = nc.Dataset(src / f"{PREFIX}{FILES[key]}.nc")
    v = ds[var]
    if v.dimensions != ("forcing_scenario", "time_month", "lat", "lon"):
        raise ValueError(f"{key}/{var}: unexpected dims {v.dimensions}")
    n_m = v.shape[1]
    if n_m % 12:
        raise ValueError(f"{key}/{var}: {n_m} months is not whole years")
    out = np.zeros((n_m // 12,) + v.shape[2:], dtype=np.float64)
    for m in range(n_m):
        out[m // 12] += np.asarray(v[0, m], dtype=np.float64)
    ds.close()
    return key, var, (out / 12).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/full"))
    ap.add_argument("--dst", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    todo = [k for k in FILES if not (args.dst / f"forcing_{k}.npz").exists()]
    raw_vars = [v for parts in MAPS.values() for v in parts]
    jobs = [(args.src, k, v) for k in todo for v in raw_vars]
    maps: dict[str, dict[str, np.ndarray]] = {k: {} for k in todo}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for key, var, a in pool.imap_unordered(annual_map, jobs):
            maps[key][var] = a
            print(f"{key}/{var} {a.shape}", flush=True)
    for key in todo:
        ds = nc.Dataset(args.src / f"{PREFIX}{FILES[key]}.nc")
        lat = np.asarray(ds["lat"][:], dtype=np.float64)
        if lat[0] > lat[-1]:
            raise ValueError(f"{key}: latitude descending")
        out = {name: np.asarray(ds[v][0], dtype=np.float64) * s for name, (v, s) in GHG.items()}
        n_y = len(out["CO2"])
        first_year = 1850 if key == "historical" else 2015
        out["years"] = np.arange(first_year, first_year + n_y)
        ds.close()
        w = np.repeat(np.cos(np.deg2rad(lat))[:, None], 288, axis=1)
        for name, parts in MAPS.items():
            m = sum(maps[key][p] for p in parts)
            if m.shape[0] != n_y:
                raise ValueError(f"{key}/{name}: {m.shape[0]} map years vs {n_y} GHG years")
            out[name] = m.astype(np.float32)
            out["g" + name.upper()] = (m * w).sum(axis=(1, 2)) / w.sum()
        np.savez(args.dst / f"forcing_{key}.npz", **out)
        print(f"wrote forcing_{key}.npz ({n_y} years)", flush=True)


if __name__ == "__main__":
    main()
