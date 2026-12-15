"""Loading the ClimX Kaggle *lite* files (12x18 grid) into plain NumPy arrays.

Conventions (all arrays are float64 unless noted):
  daily[var]      (T, 12, 18)   tas/tasmax/tasmin in K, pr in mm/day
  year, doy, month (T,)          calendar of each day (noleap; month 0..11)
  annual forcing  (Y,)           lnCO2, CH4 (ppb), N2O (ppb), gSO2, gBC   (global, annual)
  local forcing   (Y, 12, 18)    SO2 (+SO4_PR) and BC (BC_AX+BC_N) emissions, annual mean
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
DAILY_VARS = ("tas", "tasmax", "tasmin", "pr")
SECONDS_PER_DAY = 86400.0
MONTH_LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


@dataclass
class Scenario:
    name: str
    years: np.ndarray                       # (Y,) int calendar years
    forcing: dict[str, np.ndarray]          # global annual (Y,)
    local: dict[str, np.ndarray]            # (Y, 12, 18)
    daily: dict[str, np.ndarray] = field(default_factory=dict)  # empty for the test scenario
    day_year: np.ndarray | None = None      # (T,) calendar year per day
    day_doy: np.ndarray | None = None       # (T,) 1..365
    day_month: np.ndarray | None = None     # (T,) 0..11
    gmt: np.ndarray | None = None           # (Y,) annual global-mean tas (K), cos-lat weighted

    @property
    def has_targets(self) -> bool:
        return bool(self.daily)


def _strip(ds: xr.Dataset) -> xr.Dataset:
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds.drop_vars("forcing_scenario", errors="ignore")


def cos_weights(lat: np.ndarray, nlon: int) -> np.ndarray:
    return np.repeat(np.cos(np.deg2rad(lat))[:, None], nlon, axis=1)


def _forcings(ds: xr.Dataset, lat: np.ndarray) -> tuple[dict, dict, np.ndarray]:
    years = np.array([t.year for t in ds["time_year"].values])
    n_years = len(years)
    w = cos_weights(lat, ds.sizes["lon"])
    glob = {
        "lnCO2": np.log(ds["CO2_LBC"].values.astype(float).ravel() * 1e6),
        "CH4": ds["CH4_LBC"].values.astype(float).ravel() * 1e9,
        "N2O": ds["N2O_LBC"].values.astype(float).ravel() * 1e9,
    }

    def annual(var: str) -> np.ndarray:
        a = ds[var].values.astype(float)  # (months, lat, lon)
        if a.shape[0] != n_years * 12:
            raise ValueError(f"{var}: {a.shape[0]} months for {n_years} years")
        return a.reshape(n_years, 12, *a.shape[1:]).mean(axis=1)

    so2 = annual("SO2") + annual("SO4_PR")
    bc = annual("BC_AX") + annual("BC_N")
    glob["gSO2"] = (so2 * w).sum(axis=(1, 2)) / w.sum()
    glob["gBC"] = (bc * w).sum(axis=(1, 2)) / w.sum()
    local = {"SO2": so2, "BC": bc}
    return glob, local, years


def _attach_daily(sc: Scenario, ds: xr.Dataset, lat: np.ndarray) -> None:
    times = ds["time"].values
    sc.day_year = np.array([t.year for t in times])
    sc.day_doy = np.array([t.dayofyr for t in times])
    month_of_doy = np.repeat(np.arange(12), MONTH_LEN)
    sc.day_month = month_of_doy[np.clip(sc.day_doy - 1, 0, 364)]
    for v in DAILY_VARS:
        a = ds[v].values.astype(np.float64)
        sc.daily[v] = a * SECONDS_PER_DAY if v == "pr" else a
    w = cos_weights(lat, ds.sizes["lon"])
    yrs = sc.years
    gm = np.empty(len(yrs))
    for k, y in enumerate(yrs):
        sel = sc.day_year == y
        gm[k] = (sc.daily["tas"][sel].mean(axis=0) * w).sum() / w.sum()
    sc.gmt = gm


def load_lite(data_dir: Path) -> tuple[dict[str, Scenario], np.ndarray, np.ndarray]:
    """Returns scenarios {historical, ssp126, ssp370, ssp585, ssp245}, lat, lon."""
    arch = Path(data_dir) / "archive"
    if not arch.is_dir():
        raise FileNotFoundError(f"expected lite files under {arch}")
    h_a = _strip(xr.open_dataset(arch / f"{PREFIX}hist_train_1850_1931.nc"))
    h_b = _strip(xr.open_dataset(arch / f"{PREFIX}hist_train_1932_2014.nc"))
    lat = h_b["lat"].values.astype(float)
    lon = h_b["lon"].values.astype(float)

    out: dict[str, Scenario] = {}
    glob, local, years = _forcings(h_b, lat)  # both hist files carry the full 1850-2014 forcing series
    hist = Scenario("historical", years, glob, local)
    _attach_daily(hist, xr.concat([h_a[list(DAILY_VARS)], h_b[list(DAILY_VARS)]], dim="time"), lat)
    out["historical"] = hist

    for name in ("ssp126", "ssp370", "ssp585"):
        ds = _strip(xr.open_dataset(arch / f"{PREFIX}train_{name}.nc"))
        glob, local, years = _forcings(ds, lat)
        sc = Scenario(name, years, glob, local)
        _attach_daily(sc, ds, lat)
        out[name] = sc

    ds = _strip(xr.open_dataset(arch / f"{PREFIX}test_forcings_ssp245.nc"))
    glob, local, years = _forcings(ds, lat)
    out["ssp245"] = Scenario("ssp245", years, glob, local)
    return out, lat, lon


def monthly_means(sc: Scenario) -> dict[str, np.ndarray]:
    """(Y, 12, 12, 18) monthly means per daily variable."""
    n_years = len(sc.years)
    key = (sc.day_year - sc.years[0]) * 12 + sc.day_month
    counts = np.bincount(key, minlength=n_years * 12).astype(float)
    if (counts == 0).any():
        raise ValueError(f"{sc.name}: empty (year, month) bins")
    out = {}
    for v, a in sc.daily.items():
        flat = a.reshape(a.shape[0], -1)
        sums = np.zeros((n_years * 12, flat.shape[1]))
        np.add.at(sums, key, flat)
        out[v] = (sums / counts[:, None]).reshape(n_years, 12, *a.shape[1:])
    return out


def to_year_grid(sc: Scenario) -> dict[str, np.ndarray]:
    """Daily fields as (Y, 365, cells) float32. Missing days (the files drop Dec 31 of their last year)
    are filled by repeating the previous day — used only for *resampling*, never for truth indices."""
    n_years = len(sc.years)
    yi = sc.day_year - sc.years[0]
    di = sc.day_doy - 1
    out = {}
    for v, a in sc.daily.items():
        flat = a.reshape(a.shape[0], -1).astype(np.float32)
        g = np.full((n_years, 365, flat.shape[1]), np.nan, dtype=np.float32)
        g[yi, di] = flat
        for d in range(1, 365):
            miss = np.isnan(g[:, d, 0])
            g[miss, d] = g[miss, d - 1]
        if np.isnan(g).any():
            raise ValueError(f"{sc.name}/{v}: unfilled days (first day of a year missing?)")
        out[v] = g
    return out
