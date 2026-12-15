"""`_mkv`: Markov wet/dry-occurrence generator for precipitation (option 3, 2026-12-05).

Donor days carry the wet/dry sequences of the specific training years they were drawn from (finite-pool noise). This
generator replaces the rendered occurrence with a first-order Markov chain whose transition probabilities
P(wet | dry yesterday) = p01 and P(wet | wet yesterday) = p11 come from a pooled model: per cell and month, linear in
the fold's emulated GMT (Ghat), fitted by weighted least squares on ALL training years (historical + training SSPs).

The chain is driven by the rendered field itself so spatial coherence survives: within each (year, month, cell) the
rendered day's pr rank gives a uniform u (dry days in random order below the wet ones), and the day is wet iff
u > 1 - p(state yesterday). Days wet in both chains keep their rendered amount;
newly wet days draw a random quantile of the rendered month's wet amounts. Operates on daily fields, before the indices (rule 2).
"""
import numpy as np

from .members import MONTH_OF_DOY

WET_THR = 1.0  # mm/day, ETCCDI wet-day threshold


def transition_counts(pr: np.ndarray) -> np.ndarray:
    """pr (365, C) one year -> (4, 12, C) counts per month: [n_prev_dry, n_dry->wet, n_prev_wet, n_wet->wet].
    The transition into day d is assigned to day d's month."""
    w = pr >= WET_THR
    a, b = w[:-1], w[1:]
    mon = MONTH_OF_DOY[1:365]
    out = np.zeros((4, 12, pr.shape[1]), dtype=np.float64)
    for m in range(12):
        s = mon == m
        aa, bb = a[s], b[s]
        out[0, m] = (~aa).sum(0)
        out[1, m] = (~aa & bb).sum(0)
        out[2, m] = aa.sum(0)
        out[3, m] = (aa & bb).sum(0)
    return out


class OccFit:
    """Weighted LS of p01 and p11 on Ghat per (month, cell); weights = number of transitions observed."""

    def __init__(self, n_cells: int):
        z = lambda: np.zeros((2, 12, n_cells))  # noqa: E731 - stat (p01, p11) x month x cell
        self.sw, self.swx, self.swxx, self.swy, self.swxy = z(), z(), z(), z(), z()
        self.n_years = 0

    def add_year(self, pr: np.ndarray, g: float) -> None:
        c = transition_counts(pr)
        w = np.stack([c[0], c[2]])
        k = np.stack([c[1], c[3]])          # successes; y = k / w, so w*y = k
        self.sw += w
        self.swx += w * g
        self.swxx += w * g * g
        self.swy += k
        self.swxy += k * g
        self.n_years += 1

    def coef(self) -> tuple[np.ndarray, np.ndarray]:
        """(a, b) each (2, 12, C): p = a + b * Ghat for (p01, p11)."""
        den = self.sw * self.swxx - self.swx ** 2
        ok = den > 1e-9 * np.maximum(self.sw, 1) ** 2
        b = np.where(ok, (self.sw * self.swxy - self.swx * self.swy) / np.where(ok, den, 1), 0.0)
        a = np.where(self.sw > 0, (self.swy - b * self.swx) / np.maximum(self.sw, 1e-12), 0.0)
        return a.astype(np.float32), b.astype(np.float32)

    def predict(self, g: np.ndarray, clip: tuple[float, float] = (0.005, 0.995)) -> tuple[np.ndarray, np.ndarray]:
        """g (T,) -> p01, p11 each (T, 12, C) float32. Cells/months with no transitions fall back to the pooled rate."""
        den = self.sw * self.swxx - self.swx ** 2
        ok = den > 1e-9 * np.maximum(self.sw, 1) ** 2
        b = np.where(ok, (self.sw * self.swxy - self.swx * self.swy) / np.where(ok, den, 1), 0.0)
        a = np.where(self.sw > 0, (self.swy - b * self.swx) / np.maximum(self.sw, 1e-12), 0.0)
        p = a[:, None] + b[:, None] * g[None, :, None, None]          # (2, T, 12, C)
        p = np.clip(p, *clip).astype(np.float32)
        return p[0], p[1]


def _quantile_sorted(amt: np.ndarray, n: np.ndarray, q: np.ndarray) -> np.ndarray:
    """amt (T, L, C) ascending with the first n[t, c] entries valid; q (T, D, C) in (0, 1) -> interpolated amounts
    (T, D, C) with positions q * n - 0.5 (identity when D == n and q are the mid-ranks). WET_THR where n == 0."""
    nn = n[:, None, :]
    pos = np.clip(q * nn - 0.5, 0, np.maximum(nn - 1, 0))
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, np.maximum(nn - 1, 0))
    f = (pos - lo).astype(np.float32)
    a_lo, a_hi = np.take_along_axis(amt, lo, axis=1), np.take_along_axis(amt, hi, axis=1)
    with np.errstate(invalid="ignore"):
        val = a_lo + f * (a_hi - a_lo)
    return np.where((nn == 0) | ~np.isfinite(val), WET_THR, val).astype(np.float32)


def mkv_apply(pr: np.ndarray, p01: np.ndarray, p11: np.ndarray, rng: np.random.Generator,
              delta: bool = False) -> tuple[np.ndarray, dict]:
    """pr (T, 365, C) rendered mm/day; p01, p11 (T, 12, C) target transition probabilities. Returns the regenerated pr
    and counters. The new chain is a maximal coupling with the rendered one: while both chains are in the same state,
    the rendered transition is kept with probability min(1, p / p_hat) (wet) or min(1, (1 - p) / (1 - p_hat)) (dry),
    p_hat being the rendered (year, month, cell) transition rate, else flipped; once they differ, the new chain draws
    from p. When the targets equal the rendered rates the field is returned unchanged.
    delta=True (`_mkvd`): p11 is a CHANGE (pooled model at the target's Ghat minus at the donor year's Ghat) added to the
    rendered persistence, wet fraction held at the rendered (QDM-mapped) value; the donor year's own variability is kept."""
    T, D, C = pr.shape
    wet0 = pr >= WET_THR
    cnt = np.stack([transition_counts(pr[t]) for t in range(T)])              # (T, 4, 12, C)
    if delta:
        ph01 = (cnt[:, 1] + 0.5) / (cnt[:, 0] + 1.0)
        ph11 = (cnt[:, 3] + 0.5) / (cnt[:, 2] + 1.0)
        # persistence change only: the rendered wet fraction (already mapped to the forced quantiles by QDM) is held
        # fixed, pi = p01 / (1 - p11 + p01), so p01 follows from the shifted p11; the p01 argument is unused
        pi = ph01 / (1.0 - ph11 + ph01)
        p11 = np.clip(ph11 + p11, 0.0, 0.995).astype(np.float32)
        p01 = np.clip(pi * (1.0 - p11) / np.maximum(1.0 - pi, 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        ph01 = (cnt[:, 1] + p01) / (cnt[:, 0] + 1.0)                         # one pseudo-transition at the target
        ph11 = (cnt[:, 3] + p11) / (cnt[:, 2] + 1.0)
    bounds = [np.flatnonzero(MONTH_OF_DOY[:D] == m) for m in range(12)]
    s = np.empty_like(wet0)
    s[:, 0] = wet0[:, 0]
    for d in range(1, D):
        m = MONTH_OF_DOY[d]
        prev, dprev, dcur = s[:, d - 1], wet0[:, d - 1], wet0[:, d]
        p = np.where(prev, p11[:, m], p01[:, m])
        ph = np.where(dprev, ph11[:, m], ph01[:, m])
        r = rng.random((T, C), dtype=np.float32)
        keep = np.where(dcur, r < p / np.maximum(ph, 1e-6), r < (1 - p) / np.maximum(1 - ph, 1e-6))
        coupled = np.where(keep, dcur, ~dcur)
        s[:, d] = np.where(prev == dprev, coupled, r < p)
    out = np.where(pr < WET_THR, pr, 0.0).astype(np.float32)   # keep sub-threshold drizzle on days that were dry
    out[s] = 0.0
    # amounts: days wet in both chains keep their rendered amount; newly wet days draw a random quantile of the
    # month's rendered wet amounts (the cell-year's when the month has none) -> intensity distribution unbiased
    keep_w = s & wet0
    out[keep_w] = pr[keep_w]
    year_amt = np.sort(np.where(wet0, pr, np.inf), axis=1)                    # (T, 365, C) fallback pool
    n_year = wet0.sum(1)                                                       # (T, C)
    n_fallback = 0
    for idx in bounds:
        d0, d1 = idx[0], idx[-1] + 1
        add = s[:, d0:d1] & ~wet0[:, d0:d1]
        if not add.any():
            continue
        q = rng.random(add.shape, dtype=np.float32)
        n_old = wet0[:, d0:d1].sum(1)
        val = _quantile_sorted(np.sort(np.where(wet0[:, d0:d1], pr[:, d0:d1], np.inf), axis=1), n_old, q)
        use_year = (n_old == 0)[:, None] & add
        if use_year.any():
            n_fallback += int(use_year.sum())
            val = np.where(use_year, _quantile_sorted(year_amt, n_year, q), val)
        seg = out[:, d0:d1]
        seg[add] = val[add]
        out[:, d0:d1] = seg
    info = {"wet_frac_in": float(wet0.mean()), "wet_frac_out": float(s.mean()),
            "flipped": float((s != wet0).mean()), "fallback_days": n_fallback}
    return out, info


def edge_apply(pr: np.ndarray, f_tgt: np.ndarray, rng: np.random.Generator,
               add_only: bool = False) -> tuple[np.ndarray, dict]:
    """`_mkve` (v2): per (month, cell) LEVEL correction of the wet-day fraction toward the pooled model, keeping the
    rendered year-to-year occurrence. pr (T, 365, C); f_tgt (T, 12, C) pooled wet fraction at the target's Ghat.
    delta(m, c) = mean_t f_tgt - mean_t rendered fraction; each (year, month, cell) gains/loses round(delta * n_days + u)
    wet days, edited only at wet-spell edges: added days are dry days adjacent to a wet day (a dry spell shortens by
    one at its end, never splits), removed days are the first/last day of a wet spell (lightest first). Added days draw
    a random quantile from the lower half of the month's wet amounts (edge days are light).
    add_only (`_mkva`, v3): never remove wet days (removals merge dry spells and moved CDD in v2)."""
    T, D, C = pr.shape
    wet = pr >= WET_THR
    out = pr.copy()
    bounds = [np.flatnonzero(MONTH_OF_DOY[:D] == m) for m in range(12)]
    n_add = n_rem = 0
    for m, idx in enumerate(bounds):
        d0, d1 = idx[0], idx[-1] + 1
        nd = d1 - d0
        w = wet[:, d0:d1]
        delta = f_tgt[:, m].mean(0) - w.mean((0, 1))                              # (C,)
        k = np.floor(delta[None] * nd + rng.random((T, C))).astype(np.int64)      # (T, C) wet-day change
        # neighbours within the whole year (edges may look across the month boundary)
        prev = np.concatenate([wet[:, :1] & False, wet[:, :-1]], 1)[:, d0:d1]
        nxt = np.concatenate([wet[:, 1:], wet[:, :1] & False], 1)[:, d0:d1]
        add_ok = ~w & (prev | nxt)
        rem_ok = w & ~(prev & nxt)                                                 # spell start/end, not interior
        r = rng.random((T, nd, C), dtype=np.float32)
        # adds: random order among candidates; removes: lightest first (amount + tiny jitter)
        key_add = np.where(add_ok, r, np.inf)
        key_rem = np.where(rem_ok, pr[:, d0:d1] + 1e-3 * r, np.inf)
        rk_add = np.argsort(np.argsort(key_add, axis=1), axis=1)
        rk_rem = np.argsort(np.argsort(key_rem, axis=1), axis=1)
        do_add = add_ok & (rk_add < np.maximum(k, 0)[:, None])
        do_rem = rem_ok & (rk_rem < np.maximum(-k, 0)[:, None]) & (not add_only)
        amt = np.sort(np.where(w, pr[:, d0:d1], np.inf), axis=1)
        n_w = w.sum(1)
        q = 0.5 * rng.random((T, nd, C), dtype=np.float32)                         # lower half of the wet amounts
        val = _quantile_sorted(amt, n_w, q)
        seg = out[:, d0:d1]
        seg[do_add] = np.maximum(val[do_add], WET_THR)
        seg[do_rem] = 0.0
        out[:, d0:d1] = seg
        n_add += int(do_add.sum())
        n_rem += int(do_rem.sum())
    info = {"wet_frac_in": float(wet.mean()), "wet_frac_out": float((out >= WET_THR).mean()),
            "added": n_add / wet.size, "removed": n_rem / wet.size}
    return out, info
