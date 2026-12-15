"""Smooth forced-response pieces shared by the members: GMT emulator and per-cell pattern regression.

GMT emulator: annual global-mean tas regressed on two exponentially-filtered forcing proxies
(GHG radiative-forcing approximation, global SO2 emission) at a fast (4 y) and slow (100 y) timescale —
a linear two-box energy-balance response. Fit on historical + training SSPs only.

Pattern regression: per cell, per calendar month, per variable, monthly mean = a + b*GMT + g*localSO2.
"""
from __future__ import annotations

import numpy as np

FAST_TAU, SLOW_TAU = 4.0, 100.0


def running_mean(x: np.ndarray, k: int, axis: int = 0) -> np.ndarray:
    """Centered running mean with shrinking windows at the edges (no padding bias)."""
    x = np.moveaxis(np.asarray(x, dtype=np.float64), axis, 0)
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
    n = x.shape[0]
    h = k // 2
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) + h + 1, 0, n)
    out = (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    return np.moveaxis(out, 0, axis)


def ghg_forcing(f: dict[str, np.ndarray]) -> np.ndarray:
    """Myhre-style simplified forcing (W m-2) from lnCO2 (ppm), CH4 (ppb), N2O (ppb)."""
    return (5.35 * (f["lnCO2"] - np.log(278.0))
            + 0.036 * (np.sqrt(f["CH4"]) - np.sqrt(722.0))
            + 0.12 * (np.sqrt(f["N2O"]) - np.sqrt(270.0)))


def _exp_filter(x: np.ndarray, tau: float) -> np.ndarray:
    y = np.empty_like(x)
    acc = x[0]
    for t, v in enumerate(x):
        acc = acc + (v - acc) / tau
        y[t] = acc
    return y


def gmt_design(f: dict[str, np.ndarray], so2_scale: float, fast: float = FAST_TAU,
               slow: float = SLOW_TAU, mid: float | None = None) -> np.ndarray:
    """(Y, 5) design over a FULL 1850->end forcing series; (Y, 7) with a third (mid) timescale box."""
    g = ghg_forcing(f)
    a = f["gSO2"] / so2_scale
    taus = (fast, slow) if mid is None else (fast, mid, slow)
    return np.stack([np.ones_like(g)] + [_exp_filter(g, t) for t in taus] + [_exp_filter(a, t) for t in taus],
                    axis=1)


class GmtEmulator:
    def __init__(self, ridge: float = 1e-3, fast: float = FAST_TAU, slow: float = SLOW_TAU,
                 mid: float | None = None) -> None:
        self.ridge = ridge
        self.fast, self.slow, self.mid = fast, slow, mid
        self.coef: np.ndarray | None = None
        self.so2_scale: float | None = None

    def fit(self, series: list[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]) -> "GmtEmulator":
        """series: (full forcing dict, gmt values, row mask selecting which years to fit on)."""
        self.so2_scale = float(np.mean(np.concatenate([f["gSO2"] for f, _, _ in series])))
        X = np.concatenate([gmt_design(f, self.so2_scale, self.fast, self.slow, self.mid)[m] for f, _, m in series])
        y = np.concatenate([g[m] for _, g, m in series])
        reg = self.ridge * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        self.coef = np.linalg.solve(X.T @ X + reg, X.T @ y)
        self.train_rmse = float(np.sqrt(np.mean((X @ self.coef - y) ** 2)))
        return self

    def predict(self, f: dict[str, np.ndarray]) -> np.ndarray:
        if self.coef is None or self.so2_scale is None:
            raise RuntimeError("GmtEmulator not fitted")
        return gmt_design(f, self.so2_scale, self.fast, self.slow, self.mid) @ self.coef


def gmt_parts(emu: GmtEmulator, f: dict[str, np.ndarray]) -> np.ndarray:
    """(Y, n_boxes) per-timescale parts of the emulated GMT, fastest box first: box k = c_ghg,k * EF(F_ghg, tau_k)
    + c_so2,k * EF(SO2, tau_k). Ghat = intercept + parts.sum(axis=1)."""
    if emu.coef is None or emu.so2_scale is None:
        raise RuntimeError("GmtEmulator not fitted")
    d = gmt_design(f, emu.so2_scale, emu.fast, emu.slow, emu.mid)
    n = (d.shape[1] - 1) // 2
    return np.stack([d[:, 1 + k] * emu.coef[1 + k] + d[:, 1 + n + k] * emu.coef[1 + n + k] for k in range(n)], axis=1)


def fit_patterns(mm: list[np.ndarray], gmt: list[np.ndarray], so2: list[np.ndarray] | None) -> np.ndarray:
    """Per-cell least squares. mm: list of (Y, 12, C) monthly means; gmt: list of (Y,); so2: list of (Y, C)
    standardized local SO2, or None for a GMT-only fit. Returns coef (P, 12, C) with P = 2 or 3."""
    Y = np.concatenate(mm)                     # (N, 12, C)
    G = np.concatenate(gmt)
    n_cells = Y.shape[2]
    p = 2 if so2 is None else 3
    coef = np.empty((p, 12, n_cells))
    A = None if so2 is None else np.concatenate(so2)
    for c in range(n_cells):
        cols = [np.ones_like(G), G] + ([] if A is None else [A[:, c]])
        X = np.stack(cols, axis=1)
        sol, *_ = np.linalg.lstsq(X, Y[:, :, c], rcond=None)
        coef[:, :, c] = sol
    return coef


def apply_patterns(coef: np.ndarray, gmt: np.ndarray, so2: np.ndarray | None) -> np.ndarray:
    """(Y, 12, C) monthly means from coef (P, 12, C)."""
    out = coef[0][None] + gmt[:, None, None] * coef[1][None]
    if coef.shape[0] == 3:
        if so2 is None:
            raise ValueError("aerosol pattern needs so2")
        out = out + so2[:, None, :] * coef[2][None]
    return out
