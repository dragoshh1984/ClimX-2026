"""Lite-grid analogue of the official region-wise nNSE (IPL-UV/ClimX rnNSE.py).

Same math as the official scorer (valid cells: Var_t(truth) > 1e-6, ddof=0; cell nNSE = R2/(2-R2);
cos-lat weighted within AR6 region; regions equal; indices equal). Only the grid differs: AR6 regions
are assigned per 16x16 lite block by majority vote (blocks >= 50% land). This is a LOCAL PROXY — its
offset to the real full-resolution leaderboard metric is unknown until a submission is scored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_MASK = np.array(json.loads((Path(__file__).parent / "ar6_lite_mask.json").read_text())["lite_mask"])
VAR_EPS = 1e-6


def lite_mask() -> np.ndarray:
    return _MASK.copy()


def cell_nnse(truth: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """truth, pred: (Y, 12, 18). Returns (nnse map with NaN where invalid, valid mask)."""
    if truth.shape != pred.shape:
        raise ValueError(f"shape mismatch {truth.shape} vs {pred.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("non-finite prediction")
    var = truth.var(axis=0)
    mse = ((truth - pred) ** 2).mean(axis=0)
    valid = var > VAR_EPS
    r2 = np.where(valid, 1 - mse / np.maximum(var, VAR_EPS), np.nan)
    return np.where(valid, r2 / (2 - r2), np.nan), valid


def region_score(nnse: np.ndarray, valid: np.ndarray, lat: np.ndarray, cells: np.ndarray | None = None) -> float:
    w = np.repeat(np.cos(np.deg2rad(lat))[:, None], _MASK.shape[1], axis=1)
    keep = valid if cells is None else valid & cells
    regs = []
    for rc in np.unique(_MASK[_MASK >= 0]):
        m = (_MASK == rc) & keep
        if w[m].sum() < 1e-12:
            continue
        regs.append(float((nnse[m] * w[m]).sum() / w[m].sum()))
    return float(np.mean(regs)) if regs else float("nan")


def cohort_mean(nnse: np.ndarray, valid: np.ndarray, lat: np.ndarray, cells: np.ndarray) -> float:
    """cos-lat weighted mean cell nNSE over a cohort of cells (no region equalisation)."""
    w = np.repeat(np.cos(np.deg2rad(lat))[:, None], _MASK.shape[1], axis=1)
    m = valid & cells
    return float((nnse[m] * w[m]).sum() / w[m].sum()) if w[m].sum() > 0 else float("nan")


def score_all(truth: dict[str, np.ndarray], pred: dict[str, np.ndarray], lat: np.ndarray) -> dict:
    per_index, cells = {}, {}
    for k in truth:
        nn, valid = cell_nnse(truth[k], pred[k])
        per_index[k] = region_score(nn, valid, lat)
        cells[k] = (nn, valid)
    return {"score": float(np.mean(list(per_index.values()))), "per_index": per_index, "cells": cells}
