"""Regrid a public global DEM (ETOPO 2022, ruling 766102) to the NorESM2-MM 192x288 scoring grid.

Per grid box (lat bounds = midpoints between the official LATS, clipped at +-90; lon box = lon +- 0.625 deg),
cos(lat)-area-weighted over the DEM pixels whose centres fall inside the box:
  elev_mean      mean surface height with ocean (z < 0) set to 0 (an orography-like cell mean)
  elev_land_mean mean over land pixels (z >= 0) only, 0 where the box has no land pixel
  elev_std       sub-grid std over land pixels (roughness), 0 where no land
  elev_range     max - min over land pixels, 0 where no land
  frac_gt1000    fraction of the box's land pixels above 1000 m
  frac_gt2000    fraction of the box's land pixels above 2000 m
  land_frac_dem  fraction of the box's pixels with z >= 0 (DEM-derived, NOT the model's sftlf)
Writes the full (192, 288) maps and the stride-4 LOSO layout (cell = i_lat * 72 + j_lon // 4, 13824 cells).
The DEM file is read as data only (netCDF4); nothing downloaded is executed."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climx import metric_full as MF  # noqa: E402

FEATURES = ("elev_mean", "elev_land_mean", "elev_std", "elev_range", "frac_gt1000", "frac_gt2000", "land_frac_dem")


def box_index(lat_px: np.ndarray, lon_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid-box row of each pixel latitude and column of each pixel longitude (lon in -180..180)."""
    lat_edges = np.concatenate([[-90.0], 0.5 * (MF.LATS[1:] + MF.LATS[:-1]), [90.0]])
    i = np.clip(np.searchsorted(lat_edges, lat_px, side="right") - 1, 0, MF.NLAT - 1)
    dlon = 360.0 / MF.NLON
    j = np.floor(((lon_px % 360.0) + 0.5 * dlon) / dlon).astype(np.int64) % MF.NLON
    return i.astype(np.int64), j


def regrid(dem: Path, row_chunk: int = 600) -> dict[str, np.ndarray]:
    nc = netCDF4.Dataset(dem)
    z_var = nc.variables["z"]
    lat_px = np.asarray(nc.variables["lat"][:], dtype=np.float64)
    lon_px = np.asarray(nc.variables["lon"][:], dtype=np.float64)
    if z_var.shape != (lat_px.size, lon_px.size):
        raise ValueError(f"unexpected z shape {z_var.shape} for lat {lat_px.size} lon {lon_px.size}")
    i_px, j_px = box_index(lat_px, lon_px)
    n = MF.NLAT * MF.NLON
    acc = {k: np.zeros(n) for k in ("w", "w_land", "s_mean0", "s_land", "s2_land", "s_gt1000", "s_gt2000")}
    zmax, zmin = np.full(n, -np.inf), np.full(n, np.inf)
    for r0 in range(0, lat_px.size, row_chunk):
        r1 = min(r0 + row_chunk, lat_px.size)
        z = np.asarray(z_var[r0:r1, :], dtype=np.float64)
        if np.ma.isMaskedArray(z) or not np.isfinite(z).all():
            raise ValueError(f"missing / non-finite DEM values in rows {r0}:{r1}")
        w = np.repeat(np.cos(np.deg2rad(lat_px[r0:r1]))[:, None], lon_px.size, 1).ravel()
        cell = (i_px[r0:r1, None] * MF.NLON + j_px[None, :]).ravel()
        zf = z.ravel()
        land = zf >= 0
        acc["w"] += np.bincount(cell, w, n)
        acc["s_mean0"] += np.bincount(cell, w * np.maximum(zf, 0.0), n)
        wl = w * land
        acc["w_land"] += np.bincount(cell, wl, n)
        acc["s_land"] += np.bincount(cell, wl * zf, n)
        acc["s2_land"] += np.bincount(cell, wl * zf * zf, n)
        acc["s_gt1000"] += np.bincount(cell, wl * (zf > 1000), n)
        acc["s_gt2000"] += np.bincount(cell, wl * (zf > 2000), n)
        np.maximum.at(zmax, cell[land], zf[land])
        np.minimum.at(zmin, cell[land], zf[land])
    nc.close()
    if (acc["w"] <= 0).any():
        raise ValueError(f"{int((acc['w'] <= 0).sum())} grid boxes received no DEM pixel")
    wl = np.maximum(acc["w_land"], 1e-300)
    has_land = acc["w_land"] > 0
    land_mean = np.where(has_land, acc["s_land"] / wl, 0.0)
    var = np.where(has_land, acc["s2_land"] / wl - land_mean ** 2, 0.0)
    out = {
        "elev_mean": acc["s_mean0"] / acc["w"],
        "elev_land_mean": land_mean,
        "elev_std": np.sqrt(np.maximum(var, 0.0)),
        "elev_range": np.where(has_land, zmax - zmin, 0.0),
        "frac_gt1000": np.where(has_land, acc["s_gt1000"] / wl, 0.0),
        "frac_gt2000": np.where(has_land, acc["s_gt2000"] / wl, 0.0),
        "land_frac_dem": acc["w_land"] / acc["w"],
    }
    return {k: v.reshape(MF.NLAT, MF.NLON).astype(np.float32) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dem", type=Path, default=Path("data/external/elevation/ETOPO_2022_v1_60s_N90W180_surface.nc"))
    ap.add_argument("--out", type=Path, default=Path("data/external/elevation"))
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    maps = regrid(args.dem)
    lon = np.arange(MF.NLON) * 360.0 / MF.NLON
    np.savez(args.out / "elev_noresm192x288.npz", lat=MF.LATS, lon=lon, **maps)
    cols = np.arange(0, MF.NLON, args.stride)
    sub = {k: v[:, cols].ravel() for k, v in maps.items()}
    np.savez(args.out / f"elev_noresm_stride{args.stride}.npz", lat=np.repeat(MF.LATS, len(cols)),
             lon=np.tile(lon[cols], MF.NLAT), land_ar6=MF.land(cols), **sub)
    land = MF.MASK >= 0
    for k, v in maps.items():
        print(f"{k:15s} AR6-land: mean {v[land].mean():8.2f} p50 {np.median(v[land]):8.2f} max {v[land].max():8.2f}"
              f" | ocean-mask mean {v[~land].mean():8.2f}")


if __name__ == "__main__":
    main()
