"""Per-cell, per-day distributional emulator (`distemu`): forced daily distributions + value replacement.

Model (per land cell c, day-of-year window centre k, quantile level l; fitted on a fold's TRAINING rows only):
  temperature   Q_v(l | k, c, x) = coef . [1, z(x)]          v in tas, tasmax - tas, tas - tasmin (or tasmax, tasmin)
  wet fraction  w(k, c, x)       = coef . [1, z(x)]          share of days with pr >= 1 mm/day
  intensity     I(l | k, c, x)   = coef . [1, z(x)]          log1p(pr) quantiles among wet days
z(x) = standardized forcing predictors of a year (default Ghat, Ghat^2; src/climx/shift.py codes). Targets are
empirical quantiles of the days pooled over a +-W-day cyclic window and a block of consecutive years (block-mean
predictors), so the tail levels (0.5 % / 99.5 %) are estimable; the fit is per-(k, c) weighted ridge (intensity
rows weighted by their wet-day count). Parameters at window centres every `step` days are interpolated linearly
in day of year.

Rendering ("value replacement"): a historical source day x (year y, day d) gets its position in the reference
distribution (the model at year y's own forcing; or the pooled 1961-2014 empirical distribution) and is replaced by
the target year's quantile at that position; beyond the outermost levels the excess over the edge quantile is
carried additively. Precipitation: a source day's position in the full (dry + wet) reference distribution,
p = 1 - w_ref + w_ref * u (wet, u = intensity position) or (1 - w_ref) * v (dry, v = rank among the month's dry
days, random ties), is wet in the target iff p > 1 - w_tgt, with intensity position (p - 1 + w_tgt) / w_tgt.
So the wet-day count follows the target wet fraction and intensities follow the target intensity quantiles.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

LN2 = float(np.log(2.0))   # log1p(1 mm/day)
N_DOY = 365


def probit_levels(n: int, tail: float = 0.005) -> np.ndarray:
    """n quantile levels equally spaced in normal-score space from `tail` to 1 - `tail` (dense in the tails)."""
    if n < 3:
        raise ValueError("need >= 3 levels")
    return norm.cdf(np.linspace(norm.ppf(tail), norm.ppf(1.0 - tail), n))


@dataclass(frozen=True)
class DoyGrid:
    centres: np.ndarray   # (K,) 0-based day of year of each window centre
    win: np.ndarray       # (K, 2h+1) cyclic day indices of each window
    lo: np.ndarray        # (365,) index of the centre at or before each day (cyclic)
    hi: np.ndarray        # (365,) next centre
    a: np.ndarray         # (365,) weight of `hi`

    @classmethod
    def build(cls, step: int, half: int) -> "DoyGrid":
        if N_DOY % step:
            raise ValueError(f"doy step {step} must divide {N_DOY}")
        centres = np.arange(0, N_DOY, step)
        win = (centres[:, None] + np.arange(-half, half + 1)[None]) % N_DOY
        d = np.arange(N_DOY)
        lo = d // step
        return cls(centres, win, lo, (lo + 1) % len(centres), ((d - centres[lo]) / step).astype(np.float32))

    def to_days(self, q: np.ndarray, axis: int) -> np.ndarray:
        """Linear (cyclic) interpolation of a per-centre quantity along `axis` (length K) to 365 days."""
        a = self.a.reshape((-1,) + (1,) * (q.ndim - axis - 1))
        return (1 - a) * np.take(q, self.lo, axis=axis) + a * np.take(q, self.hi, axis=axis)


def make_blocks(start: int, stop: int, size: int) -> list[np.ndarray]:
    """Consecutive year blocks covering [start, stop); a short last block is merged into the previous one."""
    edges = list(range(start, stop, size))
    blocks = [np.arange(e, min(e + size, stop)) for e in edges]
    if len(blocks) > 1 and len(blocks[-1]) < size:
        last = blocks.pop()
        blocks[-1] = np.concatenate([blocks[-1], last])
    return blocks


def sorted_quantiles(s: np.ndarray, n: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Hazen quantiles from samples sorted along axis -2 with the n valid ones first (padding after).
    s (..., S, C); n (..., C) valid counts -> (..., L, C). Entries with n == 0 are garbage (caller weights them 0)."""
    nn = np.maximum(n, 1).astype(np.float64)[..., None, :]
    pos = np.clip(nn * levels[:, None] - 0.5, 0.0, nn - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, (nn - 1).astype(np.int64))
    f = (pos - i0).astype(np.float32)
    v0 = np.take_along_axis(s, i0, axis=-2)
    v1 = np.take_along_axis(s, i1, axis=-2)
    with np.errstate(invalid="ignore"):   # inf padding * 0 where n == 0
        return (1 - f) * v0 + f * v1


def window_samples(x: np.ndarray, years: np.ndarray, grid: DoyGrid) -> np.ndarray:
    """x (Y, 365, C), the block's year indices -> (K, len(years) * (2h+1), C) pooled window samples."""
    w = x[years][:, grid.win]                                      # (b, K, 2h+1, C)
    return w.transpose(1, 0, 2, 3).reshape(len(grid.centres), -1, x.shape[-1])


def value_stats(x: np.ndarray, blocks: list[np.ndarray], grid: DoyGrid, levels: np.ndarray) -> np.ndarray:
    """Per block, window centre and cell: empirical quantiles of all pooled days -> (nb, K, L, C)."""
    out = []
    for b in blocks:
        s = np.sort(window_samples(x, b, grid), axis=1)
        n = np.full((s.shape[0], s.shape[2]), s.shape[1])
        out.append(sorted_quantiles(s, n, levels))
    return np.stack(out)


def wet_stats(pr: np.ndarray, blocks: list[np.ndarray], grid: DoyGrid, levels: np.ndarray,
              thr: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per block / centre / cell: wet fraction (nb, K, C), wet-day count (nb, K, C) and log1p intensity quantiles
    among wet days (nb, K, L, C; garbage where the count is 0)."""
    fr, cnt, q = [], [], []
    for b in blocks:
        s = window_samples(pr, b, grid)
        wet = s >= thr
        k = wet.sum(axis=1)
        srt = np.sort(np.where(wet, np.log1p(s), np.inf), axis=1)
        fr.append(k / s.shape[1])
        cnt.append(k)
        q.append(sorted_quantiles(srt, k, levels))
    return np.stack(fr).astype(np.float32), np.stack(cnt), np.stack(q)


def design(Z: np.ndarray) -> np.ndarray:
    """(R, C, p) standardized predictors -> (R, C, p+1) with the intercept first."""
    return np.concatenate([np.ones(Z.shape[:2] + (1,), Z.dtype), Z], axis=2)


def wls_fit(Z: np.ndarray, Y: np.ndarray, W: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Weighted ridge per (centre, cell). Z (R, C, p) standardized; Y (R, K, L, C); W (R, K, C) row weights;
    pen (p+1,) penalty per design column, relative to the summed weight. Returns coef (K, C, p+1, L)."""
    D = design(Z).astype(np.float64)
    W = W.astype(np.float64)
    Y = np.where(W[:, :, None, :] > 0, Y, 0.0).astype(np.float64)
    G = np.einsum("rkc,rci,rcj->kcij", W, D, D)
    G += (W.sum(0)[..., None, None] * np.diag(pen)[None, None]) + 1e-9 * np.eye(len(pen))[None, None]
    H = np.einsum("rkc,rci,rklc->kcil", W, D, Y)
    return np.linalg.solve(G, H).astype(np.float32)


def wls_predict(coef: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """coef (K, C, q, L), Z (T, C, p) -> (T, K, L, C)."""
    return np.einsum("tci,kcil->tklc", design(Z).astype(np.float32), coef)


def positions(x: np.ndarray, q_day: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position of each value in its per-day quantile grid. x (Y, 365, C); q_day (Y, 365, L, C) sorted along L.
    Returns seg (uint8, lower level index in [0, L-2]), frac (in [0, 1]) and the additive excess beyond the
    outermost levels (0 inside)."""
    L = q_day.shape[2]
    cnt = (x[:, :, None, :] >= q_day).sum(axis=2)
    seg = np.clip(cnt - 1, 0, L - 2)
    q0 = np.take_along_axis(q_day, seg[:, :, None], axis=2)[:, :, 0]
    q1 = np.take_along_axis(q_day, seg[:, :, None] + 1, axis=2)[:, :, 0]
    frac = np.clip((x - q0) / np.maximum(q1 - q0, 1e-6), 0.0, 1.0)
    excess = np.where(cnt == 0, x - q_day[:, :, 0], np.where(cnt == L, x - q_day[:, :, -1], 0.0))
    return seg.astype(np.uint8), frac.astype(np.float32), excess.astype(np.float32)


class CentreGather:
    """Evaluate target quantiles Q (T, K, L, C) at per-day positions (seg, frac), linear in day of year between
    window centres, via flat-index gathers."""

    def __init__(self, q: np.ndarray, grid: DoyGrid):
        T, K, L, C = q.shape
        self.flat, self.L, self.C = np.ascontiguousarray(q).ravel(), L, C
        t = np.arange(T)[:, None, None]
        cc = np.arange(C)[None, None, :]
        self.base_lo = ((t * K + grid.lo[None, :, None]) * L) * C + cc           # (T, 365, C)
        self.base_hi = ((t * K + grid.hi[None, :, None]) * L) * C + cc
        self.a = grid.a[None, :, None]

    def __call__(self, seg: np.ndarray, frac: np.ndarray) -> np.ndarray:
        s = seg.astype(np.int64) * self.C
        out = np.zeros(seg.shape, np.float32)
        for base, wt in ((self.base_lo, 1 - self.a), (self.base_hi, self.a)):
            i = base + s
            out += wt * ((1 - frac) * self.flat[i] + frac * self.flat[i + self.C])
        return out


def level_position(u: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions u in [0, 1] -> (seg, frac) on the fixed level grid (flat beyond the outermost levels)."""
    seg = np.clip(np.searchsorted(levels, u) - 1, 0, len(levels) - 2)
    frac = np.clip((u - levels[seg]) / (levels[seg + 1] - levels[seg]), 0.0, 1.0)
    return seg.astype(np.uint8), frac.astype(np.float32)


def dry_rank(pr: np.ndarray, month_of_doy: np.ndarray, rng: np.random.Generator, thr: float = 1.0) -> np.ndarray:
    """Position v in (0, 1) of each dry day (pr < thr) among its calendar month's dry days of the same year
    (random tie-breaks); 0 for wet days. pr (Y, 365, C). Randomized PIT, v = (rank + U) / n_dry, so v is exactly
    uniform: with (rank + 0.5) / n_dry no day passes a wetting threshold above 1 - 1 / (2 n_dry), which lost about
    half of small wet-fraction increases (smoke recon: +0.0031 rendered vs +0.0077 modelled)."""
    v = np.zeros(pr.shape, np.float32)
    for m in range(12):
        sel = month_of_doy == m
        x = pr[:, sel].astype(np.float64)
        dry = x < thr
        key = np.where(dry, x + 1e-7 * rng.random(x.shape), np.inf)
        rk = np.argsort(np.argsort(key, axis=1, kind="stable"), axis=1, kind="stable")
        nd = np.maximum(dry.sum(axis=1, keepdims=True), 1)
        v[:, sel] = np.where(dry, (rk + rng.random(x.shape)) / nd, 0.0)
    return v
