"""Full-resolution (192x288) region-wise nNSE, same math as the official IPL-UV/ClimX rnNSE.py.

The AR6 mask and latitudes are the official RLE literals (ar6_full_mask.json, parsed with
ast.literal_eval from rnNSE.py, never executed). `cols` restricts scoring to a subset of longitude
columns (LOSO runs on a longitude-subsampled grid to save compute); with all columns the result is
the official metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_RAW = json.loads((Path(__file__).parent / "ar6_full_mask.json").read_text())
NLAT, NLON = int(_RAW["nlat"]), int(_RAW["nlon"])
LATS = np.array(_RAW["lats"], dtype=np.float64)
MASK = np.repeat(np.array([v for v, _ in _RAW["rle"]], dtype=np.int16),
                 np.array([c for _, c in _RAW["rle"]], dtype=np.int32)).reshape(NLAT, NLON)
VAR_EPS = 1e-6


def cell_nnse(truth: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """truth, pred: (Y, cells). Returns (nNSE with NaN where invalid, valid mask)."""
    if truth.shape != pred.shape:
        raise ValueError(f"shape mismatch {truth.shape} vs {pred.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("non-finite prediction")
    t, p = truth.astype(np.float64), pred.astype(np.float64)
    var = t.var(axis=0)
    mse = ((t - p) ** 2).mean(axis=0)
    valid = var > VAR_EPS
    r2 = np.where(valid, 1 - mse / np.maximum(var, VAR_EPS), np.nan)
    return np.where(valid, r2 / (2 - r2), np.nan), valid


def region_score(nnse: np.ndarray, valid: np.ndarray, cols: np.ndarray, cells: np.ndarray | None = None) -> float:
    """nnse, valid: (NLAT * len(cols),) lat-major over the selected longitude columns."""
    mask = MASK[:, cols].ravel()
    w = np.repeat(np.cos(np.deg2rad(LATS)), len(cols))
    keep = valid if cells is None else valid & cells
    regs = []
    for rc in np.unique(mask[mask >= 0]):
        m = (mask == rc) & keep
        if w[m].sum() < 1e-12:
            continue
        regs.append(float((nnse[m] * w[m]).sum() / w[m].sum()))
    return float(np.mean(regs)) if regs else float("nan")


def cohort_mean(values: np.ndarray, cols: np.ndarray, cells: np.ndarray) -> float:
    """cos-lat weighted mean over a cohort of land cells (no region equalisation), NaNs skipped."""
    w = np.repeat(np.cos(np.deg2rad(LATS)), len(cols))
    m = cells & np.isfinite(values)
    return float((values[m] * w[m]).sum() / w[m].sum()) if w[m].sum() > 0 else float("nan")


def land(cols: np.ndarray) -> np.ndarray:
    return MASK[:, cols].ravel() >= 0
