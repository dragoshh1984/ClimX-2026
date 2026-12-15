"""Monthly-mean sea-level pressure (psl) of the full-resolution ClimX training NetCDFs, 2x2 block-averaged.

For the C-31 dynamical-adjustment arm of idxfit (`_dynadj<k>`): training runs only (hist + the three SSPs); psl is
never needed at prediction time. Output per file: data/full_cache/psl_monthly_<file>.npy, float32
(years, 12, 96, 144) in hPa, latitude ascending as in the source; months from the calendar's day-of-year
(ClimX 365-day calendar, 2014 / 2100 have 364 days: the last month just has one day fewer).

Usage: uv run python scripts/psl_monthly_convert.py [--src data/full] [--dst data/full_cache] [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import netCDF4 as nc
import numpy as np

PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_"
FILES = ("hist_train_1850_1931", "hist_train_1932_2014", "train_ssp126", "train_ssp370", "train_ssp585")
MONTH_STARTS = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365])


def convert(job: tuple[Path, Path, str, list[int], list[int]]) -> str:
    src, dst, fname, years, doys = job
    out = dst / f"psl_monthly_{fname}.npy"
    if out.exists():
        return f"skip {out.name}"
    ds = nc.Dataset(src / f"{PREFIX}{fname}.nc")
    v = ds["psl"]
    if v.dimensions != ("forcing_scenario", "time", "lat", "lon") or v.shape[2:] != (192, 288):
        raise ValueError(f"{fname}/psl: unexpected layout {v.dimensions} {v.shape}")
    yr, doy = np.asarray(years), np.asarray(doys) - 1
    if len(yr) != v.shape[1]:
        raise ValueError(f"{fname}: calendar has {len(yr)} days, psl {v.shape[1]}")
    month = np.searchsorted(MONTH_STARTS, doy, side="right") - 1
    uy = np.unique(yr)
    acc = np.zeros((len(uy), 12, 96, 144), np.float64)
    cnt = np.zeros((len(uy), 12), np.int64)
    for t0 in range(0, len(yr), 365):
        t1 = min(t0 + 365, len(yr))
        a = np.asarray(v[0, t0:t1], dtype=np.float32).reshape(t1 - t0, 96, 2, 144, 2).mean((2, 4)) / 100.0   # Pa -> hPa
        yi, mi = np.searchsorted(uy, yr[t0:t1]), month[t0:t1]
        np.add.at(acc, (yi, mi), a)
        np.add.at(cnt, (yi, mi), 1)
    ds.close()
    if (cnt == 0).any():
        raise ValueError(f"{fname}: empty months {np.argwhere(cnt == 0)[:5]}")
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, (acc / cnt[:, :, None, None]).astype(np.float32))
    tmp.rename(out)
    return f"done {out.name} years {uy[0]}-{uy[-1]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/full"))
    ap.add_argument("--dst", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    cal = json.loads((args.dst / "calendar.json").read_text())
    jobs = [(args.src, args.dst, f, cal[f]["year"], cal[f]["doy"]) for f in FILES]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(convert, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
