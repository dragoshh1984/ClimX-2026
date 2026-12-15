"""Inputs, targets and normalizations for the transformer solutions (see experiments/tformer/README.md).

Year axis: every series key is a combined 1850->2100 timeline of 251 years (historical 1850-2014 shared
by all keys, then that key's SSP). Row (key, u) = year u of key; u < 165 is historical.

Global tokens (30 per year): 10 signals x {raw, 4-y memory, 100-y memory}
  Ghat (fold GMT emulator), F_ghg (W m-2), lnCO2, CH4, N2O, CFC11eq, CFC12, gSO2, gBC, gOM
Local features (6 per year and cell): log-scaled so2, bc, om local emissions x {raw, 4-y memory}
Every input the organizers provide enters, with the exact duplicates folded in (SO4_PR into SO2,
BC_N into BC; see scripts/full_forcing_convert.py).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

from .emulate import _exp_filter
from .members import ALL_VARS, MONTH_OF_DOY

# Monthly quantile levels of the forced-distribution model. The default 7-level set is the one every cached run
# uses. CLIMX_QLEVELS selects another set at import time (cache files and run names get the `_<set>` tag):
#   lv15  finer body and tails (temps 0.005..0.995, pr 0.2..0.999) for the levels arm.
LEVEL_SETS = {
    "": (np.array([0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]),
         np.array([0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99])),
    "lv15": (np.array([0.005, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.995]),
             np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 0.999])),
}
QLEVEL_SET = os.environ.get("CLIMX_QLEVELS", "")
if QLEVEL_SET not in LEVEL_SETS:
    raise ValueError(f"CLIMX_QLEVELS={QLEVEL_SET!r} not in {sorted(LEVEL_SETS)}")
TEMP_LEVELS, PR_LEVELS = LEVEL_SETS[QLEVEL_SET]
QLEVEL_TAG = f"_{QLEVEL_SET}" if QLEVEL_SET else ""
N_HIST, N_ALL = 165, 251
SIGNALS = ("Ghat", "F_ghg", "lnCO2", "CH4", "N2O", "CFC11eq", "CFC12", "gSO2", "gBC", "gOM")
TAUS = (4.0, 100.0)
LOCAL = ("so2", "bc", "om")
PR_WET, PR_DRIZZLE = 1.0, 0.1   # mm/day: ETCCDI wet-day threshold, and the dry/drizzle split
GEN_BASE_YEARS = 51              # 1850-1900 baseline for the generator's daily normalization


def ghg_forcing(co2: np.ndarray, ch4: np.ndarray, n2o: np.ndarray) -> np.ndarray:
    return (5.35 * np.log(co2 / 278.0) + 0.036 * (np.sqrt(ch4) - np.sqrt(722.0))
            + 0.12 * (np.sqrt(n2o) - np.sqrt(270.0)))


def combined_forcing(full_cache: Path, key: str) -> dict[str, np.ndarray]:
    """key in ssp126/ssp370/ssp585/ssp245 -> signal -> (251,) global annual series."""
    h = np.load(full_cache / "forcing_historical.npz")
    s = np.load(full_cache / f"forcing_{key}.npz")
    cat = lambda k: np.concatenate([h[k], s[k]]).astype(np.float64)  # noqa: E731
    out = {"lnCO2": np.log(cat("CO2")), "CH4": cat("CH4"), "N2O": cat("N2O"), "CFC11eq": cat("CFC11eq"),
           "CFC12": cat("CFC12"), "gSO2": cat("gSO2"), "gBC": cat("gBC"), "gOM": cat("gOM")}
    out["F_ghg"] = ghg_forcing(cat("CO2"), out["CH4"], out["N2O"])
    if len(out["lnCO2"]) != N_ALL:
        raise ValueError(f"{key}: {len(out['lnCO2'])} years, expected {N_ALL}")
    return out


def global_tokens(forc: dict[str, np.ndarray], ghat: np.ndarray) -> np.ndarray:
    """(251, 30) raw token values, before normalization."""
    sig = {**forc, "Ghat": ghat}
    cols = []
    for name in SIGNALS:
        x = np.asarray(sig[name], dtype=np.float64)
        cols += [x] + [_exp_filter(x, t) for t in TAUS]
    return np.stack(cols, axis=1).astype(np.float32)


def local_tokens(cache: Path, key: str, scale: dict[str, float]) -> np.ndarray:
    """(251, C, 6): log(1 + emission / training-mean emission), raw and 4-y memory."""
    h = np.load(cache / "local_historical.npz")
    s = np.load(cache / f"local_{key}.npz")
    feats = []
    for name in LOCAL:
        x = np.log1p(np.concatenate([h[name], s[name]]).astype(np.float64) / scale[name])
        feats += [x, _exp_filter(x, TAUS[0])]
    return np.stack(feats, axis=2).astype(np.float32)


def local_scale(cache: Path, train: list[str]) -> dict[str, float]:
    h = np.load(cache / "local_historical.npz")
    out = {}
    for name in LOCAL:
        vals = [h[name]] + [np.load(cache / f"local_{s}.npz")[name] for s in train]
        out[name] = float(max(np.mean(np.concatenate([v.ravel() for v in vals])), 1e-30))
    return out


def train_rows(train: list[str]) -> list[tuple[str, int]]:
    """(key, u) rows of the training data: historical once (under train[0]) + each training SSP."""
    return [(train[0], u) for u in range(N_HIST)] + [(s, u) for s in train for u in range(N_HIST, N_ALL)]


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, axis: int | tuple[int, ...] = 0) -> "Standardizer":
        return cls(x.mean(axis=axis, keepdims=True), np.maximum(x.std(axis=axis, keepdims=True), 1e-6))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def region_weights(region: np.ndarray, coslat: np.ndarray) -> np.ndarray:
    """Per-cell loss weight mirroring the metric: cos-lat within a region, every region equal total.
    Normalized to mean 1 over cells."""
    w = np.zeros(len(region))
    for r in np.unique(region):
        m = region == r
        w[m] = coslat[m] / coslat[m].sum()
    return (w / w.mean()).astype(np.float32)


# ------------------------------------------------------------------ quantile family targets
def q_transform(q: np.ndarray) -> np.ndarray:
    """(.., 4, L, C) raw quantiles -> model space: temperatures in K, pr as log1p(mm/day)."""
    out = q.astype(np.float32).copy()
    out[..., 3, :, :] = np.log1p(np.maximum(out[..., 3, :, :], 0.0))
    return out


@dataclass
class QNorm:
    base: np.ndarray    # (12, 4, L, C) historical mean, model space
    scale: np.ndarray   # (1, 4, L, C)

    def encode(self, q_model: np.ndarray) -> np.ndarray:
        return ((q_model - self.base) / self.scale).astype(np.float32)

    def decode(self, y: np.ndarray) -> np.ndarray:
        q = y * self.scale + self.base
        return np.sort(q, axis=-2)  # keep quantiles monotone per (month, var, cell)


def fit_qnorm(q_hist_model: np.ndarray, q_train_model: np.ndarray) -> QNorm:
    """q_*: (rows, 12, 4, L, C) in model space. base = historical mean (always training data);
    scale = sd over training rows and months of the anomaly, per (var, level, cell)."""
    base = q_hist_model.mean(axis=0)
    a = q_train_model - base[None]
    scale = np.maximum(a.std(axis=(0, 1)), 1e-3)[None]
    return QNorm(base.astype(np.float32), scale.astype(np.float32))


# ------------------------------------------------------------------ generator family transforms
def _smooth_doy(x: np.ndarray, half: int = 15) -> np.ndarray:
    """(365, C) circular running mean over +-half days."""
    k = 2 * half + 1
    pad = np.concatenate([x[-half:], x, x[:half]])
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), pad]), axis=0)
    return (c[k:] - c[:-k]) / k


@dataclass
class GenNorm:
    """Per-cell, per-day-of-year baselines from 1850-1900 (historical, so fold-independent)."""
    tas_mu: np.ndarray   # (365, C)
    tas_sd: np.ndarray
    hi_mu: np.ndarray    # log(tasmax - tas)
    hi_sd: np.ndarray
    lo_mu: np.ndarray    # log(tas - tasmin)
    lo_sd: np.ndarray
    wet_mu: np.ndarray   # (12, C) log(pr) on wet days
    wet_sd: np.ndarray


DTR_FLOOR = 0.05  # K


def fit_gen_norm(hist: dict[str, np.ndarray]) -> GenNorm:
    """hist: var -> (Y, 365, C) historical daily fields; uses the first GEN_BASE_YEARS years."""
    g = {v: np.asarray(hist[v][:GEN_BASE_YEARS], dtype=np.float64) for v in ALL_VARS}
    hi = np.log(np.maximum(g["tasmax"] - g["tas"], DTR_FLOOR))
    lo = np.log(np.maximum(g["tas"] - g["tasmin"], DTR_FLOOR))

    def mu_sd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = _smooth_doy(x.mean(axis=0))
        sd = np.sqrt(_smooth_doy(((x - mu[None]) ** 2).mean(axis=0)))
        return mu.astype(np.float32), np.maximum(sd, 0.05).astype(np.float32)
    tas_mu, tas_sd = mu_sd(g["tas"])
    hi_mu, hi_sd = mu_sd(hi)
    lo_mu, lo_sd = mu_sd(lo)
    pr = g["pr"]
    wet_mu = np.zeros((12, pr.shape[2]), np.float32)
    wet_sd = np.ones((12, pr.shape[2]), np.float32)
    for m in range(12):
        x = pr[:, MONTH_OF_DOY == m]
        lw = np.where(x >= PR_WET, np.log(np.maximum(x, PR_WET)), np.nan)
        n = np.isfinite(lw).sum(axis=(0, 1))
        mu = np.where(n >= 5, np.nanmean(np.where(n >= 5, lw, 0.0), axis=(0, 1)), np.log(5.0))
        sd = np.where(n >= 5, np.nanstd(np.where(n >= 5, lw, 0.0), axis=(0, 1)), 1.0)
        wet_mu[m], wet_sd[m] = mu, np.maximum(sd, 0.1)
    return GenNorm(tas_mu, tas_sd, hi_mu, hi_sd, lo_mu, lo_sd, wet_mu, wet_sd)


def gen_encode(day: dict[str, np.ndarray], gn: GenNorm, cells: np.ndarray) -> dict[str, np.ndarray]:
    """day: var -> (N, 365) for N (row, cell) sequences; cells: (N,) cell index into the norm arrays.
    Returns model-space targets: z (N, 365, 3) temperatures, cat (N, 365) in {0 dry, 1 drizzle, 2 wet},
    wet_z / drz_z (N, 365) amounts (0 where not applicable)."""
    tas, tx, tn, pr = (day[v].astype(np.float64) for v in ALL_VARS)
    zt = (tas - gn.tas_mu[:, cells].T) / gn.tas_sd[:, cells].T
    zh = (np.log(np.maximum(tx - tas, DTR_FLOOR)) - gn.hi_mu[:, cells].T) / gn.hi_sd[:, cells].T
    zl = (np.log(np.maximum(tas - tn, DTR_FLOOR)) - gn.lo_mu[:, cells].T) / gn.lo_sd[:, cells].T
    cat = np.where(pr >= PR_WET, 2, np.where(pr >= PR_DRIZZLE, 1, 0))
    m_mu = gn.wet_mu[MONTH_OF_DOY][:, cells].T
    m_sd = gn.wet_sd[MONTH_OF_DOY][:, cells].T
    wet_z = np.where(cat == 2, (np.log(np.maximum(pr, PR_WET)) - m_mu) / m_sd, 0.0)
    frac = np.clip((pr - PR_DRIZZLE) / (PR_WET - PR_DRIZZLE), 1e-3, 1 - 1e-3)
    drz_z = np.where(cat == 1, np.log(frac / (1 - frac)), 0.0)
    return {"z": np.stack([zt, zh, zl], axis=2).astype(np.float32), "cat": cat.astype(np.int64),
            "wet_z": wet_z.astype(np.float32), "drz_z": drz_z.astype(np.float32)}


def gen_decode(z: np.ndarray, cat: np.ndarray, wet_z: np.ndarray, drz_z: np.ndarray, gn: GenNorm,
               cells: np.ndarray) -> dict[str, np.ndarray]:
    """Inverse of gen_encode. Inputs (N, 365[, 3]); returns var -> (N, 365) physical daily fields."""
    tas = z[..., 0] * gn.tas_sd[:, cells].T + gn.tas_mu[:, cells].T
    tx = tas + np.exp(z[..., 1] * gn.hi_sd[:, cells].T + gn.hi_mu[:, cells].T)
    tn = tas - np.exp(z[..., 2] * gn.lo_sd[:, cells].T + gn.lo_mu[:, cells].T)
    m_mu = gn.wet_mu[MONTH_OF_DOY][:, cells].T
    m_sd = gn.wet_sd[MONTH_OF_DOY][:, cells].T
    wet = np.maximum(np.exp(wet_z * m_sd + m_mu), PR_WET)
    drz = PR_DRIZZLE + (PR_WET - PR_DRIZZLE) / (1 + np.exp(-drz_z))
    pr = np.where(cat == 2, wet, np.where(cat == 1, np.minimum(drz, PR_WET - 1e-3), 0.0))
    return {"tas": tas.astype(np.float32), "tasmax": tx.astype(np.float32),
            "tasmin": tn.astype(np.float32), "pr": pr.astype(np.float32)}
