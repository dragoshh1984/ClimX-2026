"""Small fold-wide daily-field fixes for the qshift render (applied before the indices; competition rule 2).

Both are fitted on the fold model's in-sample reconstructions of its TRAINING SSPs (scripts/qshift_dump.py
--target <train SSP>, the target run's own years excluded from the donor pool) against that run's truth, and
applied with one fold-wide parameter set (per-cell maps did not transfer, JOURNAL 2026-12-02 14:40).

- `api`  (name `_dfapi`): dry-day tasmax responds to the antecedent precipitation index (API, k = 0.95) with a
  per-month slope. The fix adds delta_m * z_api to tasmax on dry days (pr < 1 mm/day), where z_api is the API
  standardized per cell and month over that series' dry days and delta_m = mean over cells of
  (truth slope - sim slope).
- `zero0` (name `_dfzero0`, v2): the `zero` map with delta(0) = 0 (shape only, no value crosses 0 degC).
- `zero` (name `_dfzero`): near-0 degC density. A pooled quantile map sim -> truth of (T - 273.15) over the
  near-freezing cells, restricted to |T - 273.15| < W and tapered to zero at +-W (removes the pooled level and
  stretch so only the local shape remains), for tasmax and tasmin separately.

Arrays: fields dict var -> (T, 365, c) (one realization) for apply; dumps var -> (Y, 365, K, c) for fit.
"""
from __future__ import annotations

import numpy as np

T0C = 273.15
PR_WET = 1.0
API_K = 0.95
ZERO_W = 4.0
ZERO_GRID = np.round(np.arange(-ZERO_W, ZERO_W + 1e-9, 0.05), 4)
MONTH_OF_DOY = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


# ------------------------------------------------------------------ API
def api_series(pr: np.ndarray, k: float = API_K) -> np.ndarray:
    """pr (N_days, ...) -> API (N_days, ...): api[t] = k * (api[t-1] + pr[t-1]), api[0] = 0."""
    pr = np.asarray(pr, np.float64)
    out = np.zeros_like(pr)
    for t in range(1, len(pr)):
        out[t] = k * (out[t - 1] + pr[t - 1])
    return out


def _api_z_anom(tx: np.ndarray, pr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tx, pr (Y, 365, c) one series -> (z, y, dry) (Y, 365, c): z = API standardized per cell and month over dry
    days; y = tasmax minus its year-month mean minus the within-month day-of-year climatology shape."""
    Y = tx.shape[0]
    api = api_series(pr.reshape(Y * 365, -1)).reshape(pr.shape)
    dry = pr < PR_WET
    tx = np.asarray(tx, np.float64)
    doy_clim = tx.mean(0, keepdims=True)                                          # (1, 365, c)
    z = np.zeros_like(api)
    y = np.empty_like(tx)
    for m in range(12):
        sel = MONTH_OF_DOY == m
        a, d = api[:, sel], dry[:, sel]
        n = np.maximum(d.sum((0, 1)), 1)
        mu = np.where(d, a, 0).sum((0, 1)) / n
        sd = np.sqrt(np.where(d, (a - mu) ** 2, 0).sum((0, 1)) / n)
        z[:, sel] = np.where(d, (a - mu) / np.maximum(sd, 1e-6), 0.0)
        ym = tx[:, sel].mean(1, keepdims=True)                                     # (Y, 1, c)
        dc = doy_clim[:, sel] - doy_clim[:, sel].mean(1, keepdims=True)
        y[:, sel] = tx[:, sel] - ym - dc
    return z, y, dry


def api_slopes(tx: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """tx, pr (Y, 365, K, c) -> (12, c) dry-day slope of y on z, pooled over the K series."""
    num = np.zeros((12, tx.shape[-1]))
    den = np.zeros((12, tx.shape[-1]))
    for r in range(tx.shape[2]):
        z, y, dry = _api_z_anom(tx[:, :, r], pr[:, :, r])
        for m in range(12):
            sel = MONTH_OF_DOY == m
            zz, yy, dd = z[:, sel], y[:, sel], dry[:, sel]
            num[m] += np.where(dd, zz * yy, 0).sum((0, 1))
            den[m] += np.where(dd, zz * zz, 0).sum((0, 1))
    return num / np.maximum(den, 1e-9)


def api_apply(fields: dict[str, np.ndarray], delta: np.ndarray) -> dict[str, np.ndarray]:
    """fields var -> (T, 365, c); delta (12,) K per sd of API. Returns new tasmax (>= tas)."""
    z, _, dry = _api_z_anom(fields["tasmax"], fields["pr"])
    add = delta[MONTH_OF_DOY][None, :, None] * z * dry
    out = dict(fields)
    out["tasmax"] = np.maximum(fields["tasmax"] + add.astype(fields["tasmax"].dtype), fields["tas"])
    return out


# ------------------------------------------------------------------ near-0 degC
def near_freezing(truth_tx: np.ndarray) -> np.ndarray:
    """truth tasmax (Y, 365, c) -> (c,) bool: > 10 % of days within 3 degC of 0 degC (same as the daily gate)."""
    return (np.abs(truth_tx - T0C) < 3).mean((0, 1)) > 0.10


def zero_delta(sim: np.ndarray, tru: np.ndarray, n_q: int = 2001) -> np.ndarray:
    """Pooled quantile map sim -> truth, as delta(x) on ZERO_GRID (degC), tapered to 0 at +-ZERO_W.
    sim, tru: 1-D arrays of temperatures (K) pooled over near-freezing cells."""
    p = np.linspace(0, 1, n_q)
    qs = np.quantile(np.asarray(sim, np.float64) - T0C, p)
    qt = np.quantile(np.asarray(tru, np.float64) - T0C, p)
    fs = np.interp(ZERO_GRID, qs, p)
    d = np.interp(fs, p, qt) - ZERO_GRID
    d = d - np.interp(ZERO_GRID, [-ZERO_W, ZERO_W], [d[0], d[-1]])
    k = np.ones(5) / 5                                                             # 0.25 degC box smoothing
    d = np.convolve(np.pad(d, 2, mode="edge"), k, mode="valid")
    d[0] = d[-1] = 0.0
    return d


def zero_pin0(d: np.ndarray) -> np.ndarray:
    """v2 (`_dfzero0`): remove the level at 0 degC so delta(0) = 0 (and delta(+-W) = 0). With a monotone map, no
    value crosses 0 degC, so FD / ID cannot change; only the density shape near 0 does. v1 shifted values by
    -0.06 / -0.10 K at 0 degC and added +1.5 / +1.2 FD / ID days per year on held-out SSP1-2.6 (JOURNAL 2026-12-02)."""
    return d - np.interp(ZERO_GRID, [-ZERO_W, 0.0, ZERO_W], [0.0, float(np.interp(0.0, ZERO_GRID, d)), 0.0])


def zero_apply(fields: dict[str, np.ndarray], deltas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map tasmax / tasmin through x + delta(x) inside the window, then keep tasmin <= tas <= tasmax."""
    out = dict(fields)
    for v, d in deltas.items():
        x = fields[v] - T0C
        inside = np.abs(x) < ZERO_W
        out[v] = np.where(inside, fields[v] + np.interp(x, ZERO_GRID, d), fields[v]).astype(fields[v].dtype)
    out["tasmax"] = np.maximum(out["tasmax"], fields["tas"])
    out["tasmin"] = np.minimum(out["tasmin"], fields["tas"])
    return out
