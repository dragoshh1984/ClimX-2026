"""mvx layer 4 — the "cloud": advected, growing/decaying score anomalies on the full stride-4 grid.

Model (per variable v, all 13 824 cells of the 192 x 72 stride-4 grid, ocean included):

    z_{t+1}(x) = g(x) * z_t(x - u(x) dt) + h(x) * z_t(x) + sigma(x) * eps_t(x)

  h(x) z_t(x) is an optional local-persistence term (CloudConfig.local_term, default on; off = the agreed pure
  advective form). Without it the regression residual stays correlated with the local z_t(x), and a simulator with
  independent eps loses that part of the per-cell persistence (measured: lag-1 autocorrelation too low).

  z       latent score map (standard-normal-ish per cell), lat-major s = i_lat * 72 + j_lon // 4
  (u, v)  flow in GRID UNITS per day: u = longitude columns/day (eastward +, 1 col = 5 deg), v = latitude rows/day
          (northward +, 1 row = 0.9424 deg). Shared by all variables, estimated from `flow_vars` (default tas).
  g       growth/decay of the advected anomaly (regression slope of z_{t+1} on the advected z_t)
  sigma   genesis: residual std of that regression
  eps     unit-variance spatially smooth noise: white noise filtered with a row-wise Gaussian kernel in latitude
          then a per-row circular Gaussian kernel in longitude; widths fitted so the lag-1 neighbour correlation
          of eps matches the regression residuals (per row, per window, per variable)

Every parameter is constant inside a time-pooling WINDOW of days of year (knob `window`):
  fw<d>      rolling +-d days, centres every `step` days (default fw15, step 5);
             fw<d>@c1,c2,... only those centre doys (analysis; other doys use the nearest centre)
  fs         seasons DJF / MAM / JJA / SON
  fsr        seasons, and one flow / g / sigma per pooling region (AR6 region on land, 30 x 60 deg box on ocean)
  fm<n>      blocks of n consecutive months (12 % n == 0)
Aliases: season = fs, season-region = fsr, months<n> = fm<n>.

Estimation (fit on the fold's TRAINING series only):
  1. flow: for each integer displacement (dr, dc) in the search box, the lagged correlation
     corr(z_{t+1}(x), z_t(x - (dr, dc))) pooled over all day pairs of the window, box-smoothed in space; argmax and
     a per-axis parabolic sub-cell refinement. Longitude is periodic; latitude displacements that leave the grid
     are invalid (correlation 0). Anisotropy is handled by searching in grid units with separate ranges.
  2. g, h, sigma: least squares of z_{t+1} on the bilinearly advected z_t (semi-Lagrangian departure point,
     periodic in longitude, clamped at the poles) and on the local z_t, using each window's own flow;
     g, h >= 0, g + h <= G_MAX (tiny ridge for the near-collinear small-displacement case).
  3. eps widths from the lag-1 east/north correlation of the regression residuals (second pass).

Day pairs are (t, t+1) inside a calendar year (Dec 31 -> Jan 1 is not used); a pair whose two maps are identical
(a calendar gap filled with the previous day in the cache) is skipped.

Score space: `fit` takes whatever full-grid score arrays it is given (layer-1 scores when available). This module
also provides `anomaly_scores`, a stand-in used until layer 1 covers the full grid:
  tas, up = tasmax - tas, dn = tas - tasmin: (x - 11-y running mean of the cell's annual mean, per series)
      minus a day-of-year mean, divided by a day-of-year std (both circular +-15-day running means of the
      per-doy moments over the training rows)
  pr: per cell and calendar month, Phi^-1 of the mid-rank among the pooled training days; dry days
      (pr < PR_WET mm/day) get the censored-Gaussian conditional mean E[Z | Z < Phi^-1(p_dry)].
"""
from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.special import ndtri

from .data import MONTH_LEN

N_ROWS, N_COLS = 192, 72
N_CELLS = N_ROWS * N_COLS
DLAT_DEG, DLON_DEG = 180.0 / (N_ROWS - 1), 5.0
N_DOY, N_PAIR = 365, 364
G_MAX = 0.99
PR_WET = 0.1  # mm/day, wet/dry split of the stand-in pr score
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_LEN)
SEASON_OF_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])  # DJF, MAM, JJA, SON
SCORE_VARS = ("tas", "up", "dn", "pr")


# ----------------------------------------------------------------------------------------------- config / params
@dataclass
class CloudConfig:
    window: str = "fw15"
    step: int = 5                       # spacing of rolling-window centres, days
    col_range: tuple[int, int] = (-3, 4)    # integer longitude displacements searched (cols/day), inclusive
    row_range: tuple[int, int] = (-5, 5)    # integer latitude displacements searched (rows/day), inclusive
    smooth_rows: int = 3                # half-width of the box smoothing of the correlation surface, rows
    smooth_cols: int = 1                # same, columns
    flow_vars: tuple[str, ...] = ("tas",)
    no_flow: bool = False               # u = v = 0 (pure per-cell AR(1) with spatial noise) — the ablation
    local_term: bool = True             # add h(x) * z_t(x) (local persistence) next to the advected term
    workers: int = 6


@dataclass
class CloudParams:
    vars: tuple[str, ...]
    window_of_doy: np.ndarray           # (365,) int, window used when stepping FROM day-of-year d (0-based)
    members: np.ndarray                 # (W, 364) bool, pair-doys pooled into each window
    u: np.ndarray                       # (W, N) cols/day, eastward +
    v: np.ndarray                       # (W, N) rows/day, northward +
    g: dict[str, np.ndarray]            # var -> (W, N)
    sigma: dict[str, np.ndarray]        # var -> (W, N)
    s_lat: dict[str, np.ndarray]        # var -> (W, N_ROWS) eps kernel std, rows
    s_lon: dict[str, np.ndarray]        # var -> (W, N_ROWS) eps kernel std, cols
    meta: dict = field(default_factory=dict)
    h: dict[str, np.ndarray] = field(default_factory=dict)   # var -> (W, N) local-persistence coefficient
    _cache: dict = field(default_factory=dict, repr=False)

    def save(self, path: Path) -> None:
        arr = {"window_of_doy": self.window_of_doy, "members": self.members, "u": self.u, "v": self.v}
        for name in ("g", "h", "sigma", "s_lat", "s_lon"):
            for var, a in getattr(self, name).items():
                arr[f"{name}__{var}"] = a
        np.savez_compressed(path, meta=json.dumps(self.meta | {"vars": list(self.vars)}), **arr)

    @classmethod
    def load(cls, path: Path) -> "CloudParams":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        vars_ = tuple(meta["vars"])
        get = lambda n: {v: z[f"{n}__{v}"] for v in vars_}  # noqa: E731
        h = {v: z[f"h__{v}"] if f"h__{v}" in z else np.zeros_like(z[f"g__{v}"]) for v in vars_}
        return cls(vars_, z["window_of_doy"], z["members"], z["u"], z["v"], get("g"), get("sigma"),
                   get("s_lat"), get("s_lon"), meta, h=h)


def flow_units(u: np.ndarray, v: np.ndarray) -> dict[str, np.ndarray]:
    """Grid-unit flow (…, N) -> deg lon/day, deg lat/day and m/s (zonal, meridional)."""
    lat = np.deg2rad(cell_lat())
    m_per_deg = 111_195.0
    ulon, vlat = u * DLON_DEG, v * DLAT_DEG
    return {"deg_lon_per_day": ulon, "deg_lat_per_day": vlat,
            "u_ms": ulon * m_per_deg * np.cos(lat) / 86400.0, "v_ms": vlat * m_per_deg / 86400.0}


def cell_lat() -> np.ndarray:
    return np.repeat(-90.0 + DLAT_DEG * np.arange(N_ROWS), N_COLS)


def cell_lon() -> np.ndarray:
    return np.tile(DLON_DEG * np.arange(N_COLS), N_ROWS)


# ----------------------------------------------------------------------------------------------- windows
def make_windows(spec: str, step: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """-> members (W, 364) bool over pair-doys, window_of_doy (365,), pool_by_region."""
    s = {"season": "fs", "season-region": "fsr"}.get(spec, spec)
    if s.startswith("months"):
        s = "fm" + s[len("months"):]
    doy = np.arange(N_DOY)
    if s.startswith("fw"):
        body, _, cen = s[2:].partition("@")
        half = int(body)
        centres = np.array([int(c) for c in cen.split(",")]) if cen else np.arange(0, N_DOY, step)
        dist = np.abs(doy[None, :] - centres[:, None])
        dist = np.minimum(dist, N_DOY - dist)
        members = dist[:, :N_PAIR] <= half
        return members, np.argmin(dist, axis=0), False
    if s in ("fs", "fsr"):
        lab = SEASON_OF_MONTH[MONTH_OF_DOY]
        return np.stack([lab[:N_PAIR] == k for k in range(4)]), lab, s == "fsr"
    if s.startswith("fm"):
        n = int(s[2:])
        if 12 % n:
            raise ValueError(f"months block {n} does not divide 12")
        lab = MONTH_OF_DOY // n
        return np.stack([lab[:N_PAIR] == k for k in range(12 // n)]), lab, False
    raise ValueError(f"unknown flow window '{spec}'")


def pool_ids(region: np.ndarray) -> np.ndarray:
    """AR6 region id on land, 30 x 60 deg box (id >= 1000) on ocean."""
    lat, lon = cell_lat(), cell_lon()
    box = 1000 + np.minimum((lat + 90) // 30, 5).astype(int) * 6 + (lon // 60).astype(int)
    return np.where(region >= 0, region, box)


def _pool_mean(a: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """(…, N) -> (…, N) mean over cells sharing an id."""
    uniq, inv = np.unique(ids, return_inverse=True)
    flat = a.reshape(-1, a.shape[-1])
    out = np.zeros((flat.shape[0], len(uniq)))
    for k in range(flat.shape[0]):
        out[k] = np.bincount(inv, flat[k], len(uniq))
    out /= np.bincount(inv, minlength=len(uniq))
    return out[:, inv].reshape(a.shape).astype(a.dtype)


# ----------------------------------------------------------------------------------------------- stand-in scores
def _doy_smooth(a: np.ndarray, half: int = 15) -> np.ndarray:
    """(365, N) -> circular +-half-day running mean. Positive inputs stay positive (unlike a harmonic fit, which
    goes negative for sea-ice / Antarctic cells whose day-to-day variance changes ~1000x over the year)."""
    k = np.ones(2 * half + 1) / (2 * half + 1)
    return ndimage.convolve1d(a, k, axis=0, mode="wrap").astype(np.float32)


def _running_mean(a: np.ndarray, half: int = 5) -> np.ndarray:
    """(Y, N) -> centred running mean over +-half years, truncated at the series ends."""
    c = np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0, dtype=np.float64)])
    y = np.arange(a.shape[0])
    lo, hi = np.maximum(y - half, 0), np.minimum(y + half + 1, a.shape[0])
    return ((c[hi] - c[lo]) / (hi - lo)[:, None]).astype(np.float32)


def _annual_mean(path: Path, chunk: int = 8) -> np.ndarray:
    mm = np.load(path, mmap_mode="r")
    return np.concatenate([np.asarray(mm[y:y + chunk]).mean(axis=1) for y in range(0, mm.shape[0], chunk)])


def _raw_var(cache: Path, key: str, var: str, years: np.ndarray, low: bool) -> np.ndarray:
    """Daily field of a score variable for the selected years; low=True removes the 11-y running annual mean."""
    def load(v: str) -> tuple[np.ndarray, np.ndarray | None]:
        p = cache / f"daily_{key}_{v}.npy"
        lf = _running_mean(_annual_mean(p))[years] if low else None
        return np.asarray(np.load(p, mmap_mode="r")[years]), lf
    if var in ("tas", "pr", "tasmax", "tasmin"):     # tasmax / tasmin: stand-ins of the _txd latent slots
        x, lf = load(var)
    else:
        a, la = load("tasmax" if var == "up" else "tas")
        b, lb = load("tas" if var == "up" else "tasmin")
        x = a - b
        lf = None if la is None else la - lb
        del a, b
    if lf is not None:
        x -= lf[:, None, :]
    return x


def anomaly_scores(cache: Path, keys: dict[str, np.ndarray], train_keys: list[str], vars_: tuple[str, ...] = SCORE_VARS,
                   ) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Stand-in latent scores. keys: series key -> selected year indices. Transform statistics (day-of-year
    climatology/std, pr ranks) come from `train_keys` only; other keys (diagnostics) are transformed with the
    training day-of-year climatology but their OWN low-frequency mean and their OWN pr ranks (oracle marginals —
    acceptable only for dynamics diagnostics, never for scoring).
    -> scores[var][key] (Y_k, 365, N) float32, meta."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for var in vars_:
        x = {k: _raw_var(cache, k, var, yrs, low=var != "pr") for k, yrs in keys.items()}
        if var == "pr":
            out[var] = {k: _pr_scores(a) for k, a in x.items()}
            continue
        tr = np.concatenate([x[k] for k in train_keys])
        mean = _doy_smooth(tr.mean(axis=0, dtype=np.float64))
        sd = np.sqrt(np.maximum(_doy_smooth(((tr - mean) ** 2).mean(axis=0, dtype=np.float64)), 1e-8))
        del tr
        out[var] = {k: ((a - mean) / sd).astype(np.float32) for k, a in x.items()}
    meta = {"score": "stand-in anomaly scores (mvx_cloud.anomaly_scores)", "pr_wet": PR_WET,
            "years": {k: [int(y) for y in v] for k, v in keys.items()}, "train_keys": train_keys}
    return out, meta


def _pr_scores(x: np.ndarray) -> np.ndarray:
    """(Y, 365, N) pr -> censored-Gaussian mid-rank scores per cell and calendar month (pooled over years)."""
    z = np.empty_like(x)
    for m in range(12):
        d = np.flatnonzero(MONTH_OF_DOY == m)
        vals = x[:, d].reshape(-1, x.shape[2])
        n = vals.shape[0]
        rank = np.empty(vals.shape, dtype=np.float32)
        np.put_along_axis(rank, np.argsort(vals, axis=0, kind="stable"),
                          np.arange(n, dtype=np.float32)[:, None], axis=0)
        zz = ndtri((rank + 0.5) / n).astype(np.float32)
        dry = vals < PR_WET
        p_dry = np.clip(dry.mean(axis=0), 1e-6, 1 - 1e-6)
        c = ndtri(p_dry)
        cond = (-np.exp(-0.5 * c ** 2) / np.sqrt(2 * np.pi) / p_dry).astype(np.float32)
        zz = np.where(dry, cond[None, :], zz)
        z[:, d] = zz.reshape(x.shape[0], len(d), x.shape[2])
    return z


# ----------------------------------------------------------------------------------------------- fitting
_G: dict = {}  # fork-shared read-only state for worker processes


def _pair_ok(z: np.ndarray) -> np.ndarray:
    """(Y, 365, N) -> (Y, 364) False where day t+1 is an exact copy of day t (filled calendar gap)."""
    return ~np.all(z[:, 1:] == z[:, :-1], axis=2)


def _shift_grid(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[..., r, c] = a[..., r - dr, (c - dc) % 72]; rows that leave the grid are 0. a: (..., 192, 72)."""
    out = np.zeros_like(a)
    src = np.roll(a, dc, axis=-1)
    if dr >= 0:
        out[..., dr:, :] = src[..., :N_ROWS - dr, :]
    else:
        out[..., :dr, :] = src[..., -dr:, :]
    return out


def _shift_task(shift: tuple[int, int]) -> np.ndarray:
    """Window sums over pairs of z_{t+1}(x) * z_t(x - shift), summed over flow vars and series -> (W, N)."""
    dr, dc = shift
    need = np.flatnonzero(_G["members"].any(axis=0))       # pair-doys used by at least one window
    acc = np.zeros((len(need), N_CELLS), dtype=np.float64)
    for z, ok in _G["flow_series"]:
        for y0 in range(0, z.shape[0], 4):
            zt = z[y0:y0 + 4, need].reshape(-1, len(need), N_ROWS, N_COLS)
            zt1 = z[y0:y0 + 4, need + 1] * ok[y0:y0 + 4, need, None]
            acc += (zt1 * _shift_grid(zt, dr, dc).reshape(zt1.shape)).sum(axis=0)
    return (_G["members"][:, need].astype(np.float64) @ acc).astype(np.float32)


def _bilinear(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Departure-point bilinear interpolation weights: (N,) flow -> idx (N, 4), w (N, 4)."""
    r = np.repeat(np.arange(N_ROWS), N_COLS) - v
    c = np.tile(np.arange(N_COLS), N_ROWS) - u
    r = np.clip(r, 0, N_ROWS - 1)
    r0 = np.minimum(np.floor(r).astype(int), N_ROWS - 2)
    c0 = np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    c0m, c1m = c0 % N_COLS, (c0 + 1) % N_COLS
    idx = np.stack([r0 * N_COLS + c0m, r0 * N_COLS + c1m, (r0 + 1) * N_COLS + c0m, (r0 + 1) * N_COLS + c1m], 1)
    w = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], 1)
    return idx, w.astype(np.float32)


def advect(z: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """z (..., N) -> z at the departure points."""
    return np.einsum("...nk,nk->...n", z[..., idx], w)


def _east(a: np.ndarray) -> np.ndarray:
    return np.roll(a.reshape(*a.shape[:-1], N_ROWS, N_COLS), -1, axis=-1).reshape(a.shape)


def _north(a: np.ndarray) -> np.ndarray:
    """Value of the next row up; the top row gets 0 (dropped later)."""
    b = a.reshape(*a.shape[:-1], N_ROWS, N_COLS)
    out = np.zeros_like(b)
    out[..., :-1, :] = b[..., 1:, :]
    return out.reshape(a.shape)


def _window_pairs(var: str, w_i: int):
    """Yield (advected z_t, local z_t, z_{t+1}) as float64 (n_pairs, N) for every valid pair-doy of window w_i."""
    idx, wts = _G["interp"][w_i]
    for z, ok in _G["reg_series"][var]:
        for d in np.flatnonzero(_G["members"][w_i]):
            m = ok[:, d]
            if m.any():
                loc = z[m, d]
                yield advect(loc, idx, wts).astype(np.float64), loc.astype(np.float64), z[m, d + 1].astype(np.float64)


def _moments_task(args: tuple[str, int]) -> dict[str, np.ndarray]:
    """Pass A: normal-equation moments of z_{t+1} on (advected, local) z_t over one window's pairs."""
    acc = {k: np.zeros(N_CELLS) for k in ("xx", "xl", "ll", "xy", "ly", "yy", "n")}
    for x, loc, y in _window_pairs(*args):
        acc["xx"] += (x * x).sum(0); acc["xl"] += (x * loc).sum(0); acc["ll"] += (loc * loc).sum(0)
        acc["xy"] += (x * y).sum(0); acc["ly"] += (loc * y).sum(0); acc["yy"] += (y * y).sum(0)
        acc["n"] += x.shape[0]
    return acc


def _residual_task(args: tuple[str, int]) -> dict[str, np.ndarray]:
    """Pass B: residual second moments and lag-1 east / north residual cross-moments, per cell."""
    var, w_i = args
    g, h = _G["coef"][var][w_i]
    acc = {k: np.zeros(N_CELLS) for k in ("rr", "re", "rn")}
    for x, loc, y in _window_pairs(var, w_i):
        r = y - g * x - h * loc
        acc["rr"] += (r * r).sum(0); acc["re"] += (r * _east(r)).sum(0); acc["rn"] += (r * _north(r)).sum(0)
    return acc


def _solve_coef(acc: dict[str, np.ndarray], local: bool) -> tuple[np.ndarray, np.ndarray]:
    """Least squares y ~ g x + h l per cell, g, h >= 0 (one-sided fallbacks), g + h <= G_MAX."""
    eps = 1e-9
    g1 = acc["xy"] / np.maximum(acc["xx"], eps)
    if not local:
        return np.clip(g1, 0.0, G_MAX), np.zeros_like(g1)
    lam = 1e-4 * (acc["xx"] + acc["ll"])
    a, b, c = acc["xx"] + lam, acc["xl"], acc["ll"] + lam
    det = np.maximum(a * c - b * b, eps)
    g = (c * acc["xy"] - b * acc["ly"]) / det
    h = (a * acc["ly"] - b * acc["xy"]) / det
    h1 = acc["ly"] / np.maximum(acc["ll"], eps)
    g, h = np.where(g < 0, 0.0, g), np.where(g < 0, h1, h)
    g, h = np.where(h < 0, g1, g), np.where(h < 0, 0.0, h)
    g, h = np.maximum(g, 0.0), np.maximum(h, 0.0)
    tot = g + h
    scale = np.where(tot > G_MAX, G_MAX / np.maximum(tot, eps), 1.0)
    return g * scale, h * scale


def _subpixel(cm: np.ndarray, c0: np.ndarray, cp: np.ndarray) -> np.ndarray:
    den = cm - 2 * c0 + cp
    off = np.where(den < 0, 0.5 * (cm - cp) / np.where(den < 0, den, -1), 0.0)
    return np.clip(off, -0.5, 0.5)


def _fit_flow(cfg: CloudConfig, flow_series, members: np.ndarray, pool: np.ndarray | None,
              ) -> tuple[np.ndarray, np.ndarray, dict]:
    W = members.shape[0]
    if cfg.no_flow:
        return np.zeros((W, N_CELLS), np.float32), np.zeros((W, N_CELLS), np.float32), {"no_flow": True}
    rows = np.arange(cfg.row_range[0], cfg.row_range[1] + 1)
    cols = np.arange(cfg.col_range[0], cfg.col_range[1] + 1)
    shifts = [(int(r), int(c)) for r in rows for c in cols]
    _G["flow_series"], _G["members"] = flow_series, members
    with mp.get_context("fork").Pool(cfg.workers) as pool_:
        P = np.stack(pool_.map(_shift_task, shifts))                  # (S, W, N)
    A = np.zeros((N_PAIR, N_CELLS)); B = np.zeros((N_PAIR, N_CELLS))
    for z, ok in flow_series:
        okf = ok[:, :, None]
        A += ((z[:, 1:].astype(np.float64) ** 2) * okf).sum(0)
        B += ((z[:, :N_PAIR].astype(np.float64) ** 2) * okf).sum(0)
    Aw, Bw = members @ A, members @ B                                  # (W, N)
    C = np.empty_like(P)
    for k, (dr, dc) in enumerate(shifts):
        Bs = _shift_grid(Bw.reshape(W, N_ROWS, N_COLS), dr, dc).reshape(W, N_CELLS)
        den = np.sqrt(Aw * Bs)
        C[k] = np.where(den > 0, P[k] / np.where(den > 0, den, 1), 0.0)
    C = ndimage.uniform_filter(C.reshape(len(shifts), W, N_ROWS, N_COLS),
                               size=(1, 1, 2 * cfg.smooth_rows + 1, 2 * cfg.smooth_cols + 1),
                               mode=("nearest", "nearest", "nearest", "wrap")).reshape(C.shape)
    if pool is not None:
        C = _pool_mean(C, pool)
    C = C.reshape(len(rows), len(cols), W, N_CELLS)
    flat = C.reshape(-1, W, N_CELLS).argmax(axis=0)
    ir, ic = np.divmod(flat, len(cols))
    wi, ni = np.arange(W)[:, None], np.arange(N_CELLS)[None, :]
    take = lambda a, b: C[a, b, wi, ni]  # noqa: E731
    c0 = take(ir, ic)
    du = _subpixel(take(ir, np.maximum(ic - 1, 0)), c0, take(ir, np.minimum(ic + 1, len(cols) - 1)))
    dv = _subpixel(take(np.maximum(ir - 1, 0), ic), c0, take(np.minimum(ir + 1, len(rows) - 1), ic))
    edge_c = (ic == 0) | (ic == len(cols) - 1)
    edge_r = (ir == 0) | (ir == len(rows) - 1)
    du = np.where(edge_c, 0.0, du); dv = np.where(edge_r, 0.0, dv)
    u = (cols[ic] + du).astype(np.float32)
    v = (rows[ir] + dv).astype(np.float32)
    info = {"frac_at_col_edge": float(edge_c.mean()), "frac_at_row_edge": float(edge_r.mean()),
            "peak_corr_median": float(np.median(c0)), "n_shifts": len(shifts)}
    return u, v, info


# --- spatial noise kernels
_S_GRID = np.linspace(0.0, 12.0, 481)


def _kernel(s: float, half: int) -> np.ndarray:
    k = np.arange(-half, half + 1)
    w = np.exp(-0.5 * (k / s) ** 2) if s > 1e-3 else (k == 0).astype(float)
    return w / np.sqrt((w ** 2).sum())


def _rho_of_s(s: float) -> float:
    w = _kernel(s, 40)
    return float((w[:-1] * w[1:]).sum())


_RHO_GRID = np.array([_rho_of_s(s) for s in _S_GRID])


def _s_from_rho(rho: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(rho, 0.0, _RHO_GRID[-1]), _RHO_GRID, _S_GRID).astype(np.float32)


def _noise_ops(s_lat: np.ndarray, s_lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row std arrays -> latitude mixing matrix (192, 192) and longitude filter spectra (192, 37)."""
    M = np.zeros((N_ROWS, N_ROWS))
    for r in range(N_ROWS):
        half = int(min(np.ceil(4 * s_lat[r]), N_ROWS - 1))
        k = np.arange(-half, half + 1)
        rr = r + k
        ok = (rr >= 0) & (rr < N_ROWS)
        w = np.exp(-0.5 * (k / s_lat[r]) ** 2) if s_lat[r] > 1e-3 else (k == 0).astype(float)
        w = w[ok]
        M[r, rr[ok]] = w / np.sqrt((w ** 2).sum())
    K = np.zeros((N_ROWS, N_COLS))
    for r in range(N_ROWS):
        half = int(min(np.ceil(4 * s_lon[r]), N_COLS // 2 - 1))
        w = _kernel(float(s_lon[r]), half)
        K[r, np.arange(-half, half + 1) % N_COLS] = w
    return M.astype(np.float32), np.fft.rfft(K, axis=1)


def fit(scores: dict[str, list[np.ndarray]], region: np.ndarray, cfg: CloudConfig | None = None,
        meta: dict | None = None) -> CloudParams:
    """scores: var -> list over TRAINING series of (Y, 365, 13824) float32 full-grid score arrays.
    region: (13824,) AR6 id, -1 on ocean (used by fsr pooling)."""
    cfg = cfg or CloudConfig()
    for var, ser in scores.items():
        for a in ser:
            if a.ndim != 3 or a.shape[1:] != (N_DOY, N_CELLS):
                raise ValueError(f"{var}: expected (Y, 365, {N_CELLS}), got {a.shape}")
    members, wod, by_region = make_windows(cfg.window, cfg.step)
    pool = pool_ids(region) if by_region else None
    oks = [_pair_ok(a) for a in scores[cfg.flow_vars[0]]]
    flow_series = [(scores[fv][i], oks[i]) for fv in cfg.flow_vars for i in range(len(oks))]
    u, v, flow_info = _fit_flow(cfg, flow_series, members, pool)
    if pool is not None:
        u, v = _pool_mean(u, pool), _pool_mean(v, pool)

    W = members.shape[0]
    _G["interp"] = [_bilinear(u[w], v[w]) for w in range(W)]
    _G["members"] = members
    _G["reg_series"] = {var: list(zip(ser, oks)) for var, ser in scores.items()}
    tasks = [(var, w) for var in scores for w in range(W)]
    local = cfg.local_term and not cfg.no_flow
    with mp.get_context("fork").Pool(cfg.workers) as pool_:
        res = pool_.map(_moments_task, tasks)
    g, h, sigma, s_lat, s_lon = {}, {}, {}, {}, {}
    for var in scores:
        acc = {k: np.stack([r[k] for (vv, _), r in zip(tasks, res) if vv == var]) for k in res[0]}
        if pool is not None:
            acc = {k: _pool_mean(a, pool) for k, a in acc.items()}
        gg, hh = _solve_coef(acc, local)
        sse = (acc["yy"] - 2 * gg * acc["xy"] - 2 * hh * acc["ly"] + gg ** 2 * acc["xx"]
               + 2 * gg * hh * acc["xl"] + hh ** 2 * acc["ll"])
        sigma[var] = np.sqrt(np.maximum(sse, 0.0) / np.maximum(acc["n"], 1)).astype(np.float32)
        g[var], h[var] = gg.astype(np.float32), hh.astype(np.float32)
    _G["coef"] = {var: [(g[var][w], h[var][w]) for w in range(W)] for var in scores}
    with mp.get_context("fork").Pool(cfg.workers) as pool_:
        res = pool_.map(_residual_task, tasks)
    for var in scores:
        acc = {k: np.stack([r[k] for (vv, _), r in zip(tasks, res) if vv == var]) for k in res[0]}
        rr = acc["rr"].reshape(W, N_ROWS, N_COLS)
        rho_e = acc["re"].reshape(W, N_ROWS, N_COLS).sum(-1) / np.maximum(rr.sum(-1), 1e-12)
        rr_row = rr.sum(-1)
        rho_n = np.zeros((W, N_ROWS))
        rho_n[:, :-1] = acc["rn"].reshape(W, N_ROWS, N_COLS).sum(-1)[:, :-1] / np.maximum(
            np.sqrt(rr_row[:, :-1] * rr_row[:, 1:]), 1e-12)
        rho_n[:, -1] = rho_n[:, -2]
        s_lon[var], s_lat[var] = _s_from_rho(rho_e), _s_from_rho(rho_n)
    _G.clear()
    meta = dict(meta or {}) | {"cfg": {k: (list(x) if isinstance(x, tuple) else x) for k, x in vars(cfg).items()},
                               "flow": flow_info}
    return CloudParams(tuple(scores), wod, members, u, v, g, sigma, s_lat, s_lon, meta, h=h)


# ----------------------------------------------------------------------------------------------- use
def _ops(params: CloudParams, var: str, w: int):
    key = (var, w)
    if key not in params._cache:
        idx, wts = _bilinear(params.u[w], params.v[w])
        M, Kf = _noise_ops(params.s_lat[var][w], params.s_lon[var][w])
        params._cache[key] = (idx, wts, M, Kf)
    return params._cache[key]


def expert(state: dict[str, np.ndarray], params: CloudParams, doy: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Tomorrow's per-cell Gaussian given today's full-grid score map(s).
    state: var -> (..., 13824) scores of day-of-year `doy` (0-based). -> var -> (mean, var), same shapes."""
    w = int(params.window_of_doy[doy])
    out = {}
    for var, z in state.items():
        idx, wts, _, _ = _ops(params, var, w)
        hh = params.h[var][w] if var in params.h else 0.0
        out[var] = (params.g[var][w] * advect(z, idx, wts) + hh * z,
                    np.broadcast_to(params.sigma[var][w] ** 2, z.shape))
    return out


def spatial_noise(params: CloudParams, var: str, doy: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 13824) unit-variance smooth noise for the window of `doy`."""
    _, _, M, Kf = _ops(params, var, int(params.window_of_doy[doy]))
    white = rng.standard_normal((n, N_ROWS, N_COLS)).astype(np.float32)
    lat_mixed = np.einsum("ij,njc->nic", M, white)
    eps = np.fft.irfft(np.fft.rfft(lat_mixed, axis=-1) * Kf[None], n=N_COLS, axis=-1)
    return eps.reshape(n, N_CELLS).astype(np.float32)


def step(state: dict[str, np.ndarray], params: CloudParams, doy: int, rng: np.random.Generator,
         ) -> dict[str, np.ndarray]:
    """One day forward: state var -> (R, 13824) at day-of-year `doy` -> the maps at doy + 1."""
    w = int(params.window_of_doy[doy])
    nxt = {}
    for var, z in state.items():
        z2 = np.atleast_2d(z)
        mean, _ = expert({var: z2}, params, doy)[var]
        eps = spatial_noise(params, var, doy, z2.shape[0], rng)
        nxt[var] = (mean + params.sigma[var][w] * eps).astype(np.float32).reshape(z.shape)
    return nxt


def simulate(state: dict[str, np.ndarray], params: CloudParams, doy0: int, n_days: int,
             rng: np.random.Generator) -> dict[str, np.ndarray]:
    """-> var -> (n_days + 1, R, 13824), day 0 = the initial state; doy wraps at 365."""
    out = {v: np.empty((n_days + 1,) + np.atleast_2d(z).shape, np.float32) for v, z in state.items()}
    cur = {v: np.atleast_2d(z).astype(np.float32) for v, z in state.items()}
    for v in cur:
        out[v][0] = cur[v]
    for t in range(n_days):
        cur = step(cur, params, (doy0 + t) % N_DOY, rng)
        for v in cur:
            out[v][t + 1] = cur[v]
    return out
