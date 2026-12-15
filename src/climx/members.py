"""Daily-field generators ("members") for the ROGII-style aside, and the realization renderer.

A *realization* is 86 target years of daily tas/tasmax/tasmin/pr, each target year copied from one
source (donor) year of a training series, plus optional additive (temperature) / multiplicative (pr)
monthly adjustments. Indices are computed per realization and a member's prediction is the UNWEIGHTED
mean over its realizations — the only index operation the rules allow.

Members (fixed roles so the gate sees the same columns in every fold and at test time):
  donor_a / donor_b : GMT-matched time-shift from the 1st / 2nd closest training SSP (+ pattern-scaled
                      residual-GMT adjustment), 9 realizations = matched year +-4
  donor_pool        : 9 nearest-GMT years pooled across all training series
  pscale            : pattern-scaled monthly means (GMT + local SO2) + pooled donor anomalies
  pscale_noaer      : same without the local aerosol term
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import MONTH_LEN
from .indices import annual_indices

MEMBERS = ("donor_a", "donor_b", "donor_pool", "pscale", "pscale_noaer")
TEMP_VARS = ("tas", "tasmax", "tasmin")
ALL_VARS = TEMP_VARS + ("pr",)
N_REAL = 9
HALF = N_REAL // 2
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_LEN)
PR_FLOOR = 0.05  # mm/day, guards ratio adjustments in dry months


@dataclass
class Spec:
    """One realization: per target year, a (series key, year index) source + monthly adjustments."""
    src_key: list[str]                 # (n_target,)
    src_u: np.ndarray                  # (n_target,) year index into the combined 1850->2100 series
    add: np.ndarray | None             # (3, n_target, 12, C) additive temperature adjustment, K
    mult: np.ndarray | None            # (n_target, 12, C) multiplicative pr adjustment
    pr_key: list[str] | None = None    # optional separate pr source (field-level combination); None = same
    pr_u: np.ndarray | None = None


@dataclass
class FoldContext:
    target: str
    train: list[str]                   # training SSP names (donor series keys)
    ghat: np.ndarray                   # (n_target,) emulated GMT of the target, 2015-2100
    so2_target: np.ndarray             # (n_target, C) standardized local SO2 of the target
    gsm: dict[str, np.ndarray]         # key -> (251,) smoothed true GMT of combined series
    clim: dict[str, dict[str, np.ndarray]]   # key -> var -> (251, 12, C) 11-y smoothed monthly means
    pat_aer: dict[str, np.ndarray]     # var -> (3, 12, C)
    pat_gmt: dict[str, np.ndarray]     # var -> (2, 12, C)
    donor_order: list[str]             # training SSPs by closeness of GMT trajectory
    n_hist: int                        # 165


# ---------------------------------------------------------------- rendering (runs in worker processes)
_SERIES: dict[str, dict[str, np.ndarray]] = {}
_THR: dict[str, np.ndarray] = {}
_TARGET_YEARS: np.ndarray = np.arange(2015, 2101)


def install_worker_state(series: dict, thr: dict, target_years: np.ndarray) -> None:
    """Set module globals BEFORE forking the pool so workers share them copy-on-write."""
    global _SERIES, _THR, _TARGET_YEARS
    _SERIES, _THR, _TARGET_YEARS = series, thr, target_years


def render(spec: Spec, extra_add: np.ndarray | None = None,
           extra_mult: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n_t = len(spec.src_u)
    out = {}
    for vi, v in enumerate(ALL_VARS):
        keys, us = (spec.pr_key, spec.pr_u) if (v == "pr" and spec.pr_key is not None) else (spec.src_key, spec.src_u)
        days = np.stack([_SERIES[k][v][u] for k, u in zip(keys, us)])  # (n_t, 365, C)
        if v == "pr":
            m = np.ones((n_t, 12, days.shape[2]), dtype=np.float32)
            if spec.mult is not None:
                m = m * spec.mult
            if extra_mult is not None:
                m = m * extra_mult
            days = days * m[:, MONTH_OF_DOY, :]
        else:
            a = np.zeros((n_t, 12, days.shape[2]), dtype=np.float32)
            if spec.add is not None:
                a = a + spec.add[vi]
            if extra_add is not None:
                a = a + extra_add[vi]
            days = days + a[:, MONTH_OF_DOY, :]
        out[v] = days.astype(np.float32)
    return out


def realization_outputs(args: tuple[Spec, np.ndarray | None, np.ndarray | None]) -> tuple[dict, dict]:
    spec, extra_add, extra_mult = args
    fields = render(spec, extra_add, extra_mult)
    n_t = len(spec.src_u)
    year = np.repeat(_TARGET_YEARS[:n_t], 365)
    doy = np.tile(np.arange(1, 366), n_t)
    flat = {v: a.reshape(n_t * 365, -1) for v, a in fields.items()}
    idx = annual_indices(flat, year, doy, _THR)
    mm = {}
    for v, a in fields.items():
        sums = np.zeros((n_t, 12, a.shape[2]))
        np.add.at(sums, (slice(None), MONTH_OF_DOY), a)
        mm[v] = (sums / MONTH_LEN[None, :, None]).astype(np.float32)
    return {k: v.astype(np.float32) for k, v in idx.items()}, mm


# ---------------------------------------------------------------- member specs
def _gmt_adjust(ctx: FoldContext, key: str, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pattern-scaled correction for the residual GMT gap between target year and donor year."""
    dg = (ctx.ghat - ctx.gsm[key][u])[:, None, None]                     # (n_t, 1, 1)
    add = np.stack([ctx.pat_gmt[v][1][None] * dg for v in TEMP_VARS]).astype(np.float32)
    clim_pr = np.maximum(ctx.clim[key]["pr"][u], PR_FLOOR)
    mult = np.clip(1 + ctx.pat_gmt["pr"][1][None] * dg / clim_pr, 0.5, 2.0).astype(np.float32)
    return add, mult


def matched_years(ctx: FoldContext, key: str) -> np.ndarray:
    """u0(t): donor year whose smoothed GMT is closest to the target's emulated GMT."""
    return np.abs(ctx.gsm[key][None, :] - ctx.ghat[:, None]).argmin(axis=1)


def donor_specs(ctx: FoldContext, key: str, center_shift: np.ndarray | None = None) -> list[Spec]:
    u0 = matched_years(ctx, key)
    if center_shift is not None:
        u0 = u0 + center_shift
    n_years = len(ctx.gsm[key])
    specs = []
    for k in range(-HALF, HALF + 1):
        u = np.clip(u0 + k, 0, n_years - 1)
        add, mult = _gmt_adjust(ctx, key, u)
        specs.append(Spec([key] * len(u), u, add, mult))
    return specs


def pool_candidates(ctx: FoldContext) -> list[tuple[str, int]]:
    cands = [(ctx.train[0], u) for u in range(ctx.n_hist)]
    for key in ctx.train:
        cands += [(key, u) for u in range(ctx.n_hist, len(ctx.gsm[key]))]
    return cands


def pool_nearest(ctx: FoldContext) -> list[list[tuple[str, int]]]:
    """For each target year, the N_REAL pooled (series, year) sources closest in smoothed GMT."""
    cands = pool_candidates(ctx)
    g = np.array([ctx.gsm[k][u] for k, u in cands])
    order = np.argsort(np.abs(g[None, :] - ctx.ghat[:, None]), axis=1)[:, :N_REAL]
    return [[cands[j] for j in row] for row in order]


def pool_specs(ctx: FoldContext) -> list[Spec]:
    near = pool_nearest(ctx)
    specs = []
    for k in range(N_REAL):
        keys = [row[k][0] for row in near]
        u = np.array([row[k][1] for row in near])
        adds, mults = [], []
        for t, (key, ut) in enumerate(zip(keys, u)):
            a, m = _gmt_adjust(_one_year(ctx, t), key, np.array([ut]))
            adds.append(a[:, 0])
            mults.append(m[0])
        specs.append(Spec(keys, u, np.stack(adds, axis=1), np.stack(mults)))
    return specs


def _one_year(ctx: FoldContext, t: int) -> FoldContext:
    """View of ctx with ghat restricted to target year t (for per-year adjustments)."""
    return FoldContext(ctx.target, ctx.train, ctx.ghat[t:t + 1], ctx.so2_target[t:t + 1], ctx.gsm,
                       ctx.clim, ctx.pat_aer, ctx.pat_gmt, ctx.donor_order, ctx.n_hist)


def pscale_means(ctx: FoldContext, with_aerosol: bool) -> dict[str, np.ndarray]:
    """(n_t, 12, C) pattern-scaled monthly means for the target."""
    from .emulate import apply_patterns
    out = {}
    for v in ALL_VARS:
        if with_aerosol:
            out[v] = apply_patterns(ctx.pat_aer[v], ctx.ghat, ctx.so2_target)
        else:
            out[v] = apply_patterns(ctx.pat_gmt[v], ctx.ghat, None)
    out["pr"] = np.maximum(out["pr"], 0.0)
    return out


def pscale_specs(ctx: FoldContext, with_aerosol: bool) -> list[Spec]:
    mu = pscale_means(ctx, with_aerosol)
    near = pool_nearest(ctx)
    specs = []
    for k in range(N_REAL):
        keys = [row[k][0] for row in near]
        u = np.array([row[k][1] for row in near])
        clim = {v: np.stack([ctx.clim[key][v][ut] for key, ut in zip(keys, u)]) for v in ALL_VARS}
        add = np.stack([mu[v] - clim[v] for v in TEMP_VARS]).astype(np.float32)
        mult = np.clip(mu["pr"] / np.maximum(clim["pr"], PR_FLOOR), 0.0, 3.0).astype(np.float32)
        specs.append(Spec(keys, u, add, mult))
    return specs


def member_specs(ctx: FoldContext) -> dict[str, list[Spec]]:
    return {
        "donor_a": donor_specs(ctx, ctx.donor_order[0]),
        "donor_b": donor_specs(ctx, ctx.donor_order[1]),
        "donor_pool": pool_specs(ctx),
        "pscale": pscale_specs(ctx, with_aerosol=True),
        "pscale_noaer": pscale_specs(ctx, with_aerosol=False),
    }
