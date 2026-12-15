"""NumPy re-implementation of the 15 ClimX indices (official: IPL-UV/ClimX src/indices_xclim.py).

Inputs: daily tas/tasmax/tasmin in K, pr in mm/day, arrays (T, ...cells).
Outputs: dict index -> (Y, ...cells). TXx/TNn are returned in K (as the official scorer's truth).
Percentile indices (WSDI, CSDI, R95p) use day-of-year thresholds from the 1961-1990 historical
base period with a 5-day window (official default). Known approximation: GSL edge handling.
"""
from __future__ import annotations

import numpy as np

INDEX_ORDER = ("FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI",
               "Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")


def doy_percentile(x: np.ndarray, doy: np.ndarray, q: float, window: int = 5) -> np.ndarray:
    """(365, cells) day-of-year percentile over a +-window//2 day window (xclim percentile_doy analogue)."""
    out = np.empty((365,) + x.shape[1:])
    h = window // 2
    for d in range(1, 366):
        near = [((d - 1 + k) % 365) + 1 for k in range(-h, h + 1)]
        out[d - 1] = np.percentile(x[np.isin(doy, near)], q, axis=0, method="median_unbiased")
    return out


def base_thresholds(daily: dict[str, np.ndarray], year: np.ndarray, doy: np.ndarray) -> dict[str, np.ndarray]:
    sel = (year >= 1961) & (year <= 1990)
    return {"tx90": doy_percentile(daily["tasmax"][sel], doy[sel], 90),
            "tn10": doy_percentile(daily["tasmin"][sel], doy[sel], 10),
            "pr95": doy_percentile(daily["pr"][sel], doy[sel], 95)}


def _longest_run(b: np.ndarray) -> np.ndarray:
    cur = np.zeros(b.shape[1:])
    best = np.zeros(b.shape[1:])
    for t in range(b.shape[0]):
        cur = np.where(b[t], cur + 1, 0)
        np.maximum(best, cur, out=best)
    return best


def _windowed_run_count(b: np.ndarray, w: int) -> np.ndarray:
    total = np.zeros(b.shape[1:])
    cur = np.zeros(b.shape[1:])
    for t in range(b.shape[0]):
        ended = (~b[t]) & (cur >= w)
        total += np.where(ended, cur, 0)
        cur = np.where(b[t], cur + 1, 0)
    return total + np.where(cur >= w, cur, 0)


def _first_run_start(b: np.ndarray, start: int, w: int = 6) -> np.ndarray:
    res = np.full(b.shape[1:], -1)
    cur = np.zeros(b.shape[1:])
    for t in range(start, b.shape[0]):
        cur = np.where(b[t], cur + 1, 0)
        res = np.where((cur >= w) & (res < 0), t - w + 1, res)
    return res


def _gsl(tas_c: np.ndarray, mid: int = 181) -> np.ndarray:
    s = _first_run_start(tas_c > 5, 0)
    e = _first_run_start(tas_c < 5, mid)
    e = np.where(e < 0, tas_c.shape[0], e)
    return np.where((s >= 0) & (s < mid), np.maximum(e - s, 0), 0).astype(float)


def annual_indices(daily: dict[str, np.ndarray], year: np.ndarray, doy: np.ndarray,
                   thr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tx, tn, tg, pr = (daily[v] for v in ("tasmax", "tasmin", "tas", "pr"))
    c = np.cumsum(np.concatenate([np.zeros((1,) + pr.shape[1:]), pr]), axis=0)
    pr5 = np.full_like(pr, -np.inf)
    pr5[4:] = c[5:] - c[:-5]
    out: dict[str, list] = {k: [] for k in INDEX_ORDER}
    for y in np.unique(year):
        m = year == y
        d = doy[m] - 1
        txm, tnm, prm = tx[m], tn[m], pr[m]
        out["FD"].append((tnm < 273.15).sum(0))
        out["SU"].append((txm > 298.15).sum(0))
        out["ID"].append((txm < 273.15).sum(0))
        out["TR"].append((tnm > 293.15).sum(0))
        out["GSL"].append(_gsl(tg[m] - 273.15))
        out["TXx"].append(txm.max(0))
        out["TNn"].append(tnm.min(0))
        out["WSDI"].append(_windowed_run_count(txm > thr["tx90"][d], 6))
        out["CSDI"].append(_windowed_run_count(tnm < thr["tn10"][d], 6))
        out["Rx5day"].append(pr5[m].max(0))
        out["CDD"].append(_longest_run(prm < 1))
        out["CWD"].append(_longest_run(prm >= 1))
        out["R95p"].append(np.where(prm > thr["pr95"][d], prm, 0).sum(0))
        wet = prm >= 1
        n = wet.sum(0)
        out["SDII"].append(np.where(n > 0, np.where(wet, prm, 0).sum(0) / np.maximum(n, 1), 0))
        out["R10mm"].append((prm >= 10).sum(0))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
