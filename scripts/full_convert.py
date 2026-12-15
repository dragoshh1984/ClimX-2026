"""One-pass conversion of the full-resolution ClimX NetCDFs to band-major float32 memmaps.

The full files are chunked one day per chunk (time=1, 192x288, zlib). Reading a latitude band would
decompress every day once per band, so instead each (file, variable) is decoded once and written as
(N_BANDS, T, BAND_CELLS) float32, so later per-band processing reads contiguous blocks.
pr is converted to mm/day. Calendar (year, day-of-year) is saved per file.

Usage: uv run python scripts/full_convert.py [--src data/full] [--dst data/full_cache] [--workers 10]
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
VARS = ("tas", "tasmax", "tasmin", "pr")
N_LAT, N_LON, N_BANDS = 192, 288, 16
BAND_CELLS = (N_LAT // N_BANDS) * N_LON
BLOCK = 365


def convert(job: tuple[Path, Path, str, str]) -> str:
    src, dst, fname, var = job
    out = dst / f"{fname}_{var}.f32"
    done = dst / f"{fname}_{var}.done"
    if done.exists():
        return f"skip {out.name}"
    ds = nc.Dataset(src / f"{PREFIX}{fname}.nc")
    v = ds[var]
    if v.dimensions != ("forcing_scenario", "time", "lat", "lon") or v.shape[2:] != (N_LAT, N_LON):
        raise ValueError(f"{fname}/{var}: unexpected layout {v.dimensions} {v.shape}")
    n_t = v.shape[1]
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(N_BANDS, n_t, BAND_CELLS))
    for t0 in range(0, n_t, BLOCK):
        t1 = min(t0 + BLOCK, n_t)
        a = np.asarray(v[0, t0:t1], dtype=np.float32)
        if var == "pr":
            a = a * np.float32(86400.0)
        mm[:, t0:t1, :] = a.reshape(t1 - t0, N_BANDS, BAND_CELLS).transpose(1, 0, 2)
    mm.flush()
    del mm
    ds.close()
    done.write_text("ok")
    return f"done {out.name}"


def calendar(src: Path, dst: Path, fname: str) -> dict:
    ds = nc.Dataset(src / f"{PREFIX}{fname}.nc")
    t = nc.num2date(ds["time"][:], ds["time"].units, ds["time"].calendar)
    lat = np.asarray(ds["lat"][:])
    out = {"year": [x.year for x in t], "doy": [x.dayofyr for x in t], "lat_first": float(lat[0]),
           "lat_last": float(lat[-1]), "lon_first": float(ds["lon"][0])}
    ds.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/full"))
    ap.add_argument("--dst", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    cal = {f: calendar(args.src, args.dst, f) for f in FILES}
    for f, c in cal.items():
        if c["lat_first"] > c["lat_last"]:
            raise ValueError(f"{f}: latitude descending; submission order needs ascending")
    (args.dst / "calendar.json").write_text(json.dumps(cal))
    jobs = [(args.src, args.dst, f, v) for f in FILES for v in VARS]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(convert, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
