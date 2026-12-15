"""`seqgen`: forcing-conditioned semi-Markov precipitation generator from real days (src/climx/seqgen.py), scored on
full-resolution LOSO (stride-4 land cells) as the precipitation side of a field-level hybrid.

Leave-one-scenario-out: fold = held-out SSP; the bank (historical 1933-2014 + the two training SSPs), the donor-year
kernel, the forced amount map and the transition tilt use training rows only. The held-out run's daily fields are never
loaded; its truth indices are read only to score.

The generator emits daily precipitation only. The six precipitation indices are computed from its fields (same
definitions as climx.indices.annual_indices; verified by --mode verify); the nine temperature indices are taken from
idxfit v10's fold prediction (--temps), i.e. the scored prediction IS the field-level hybrid "temperature fields
from v10, precipitation fields from seqgen". No weights, no per-index choice: all precipitation indices come from one
precipitation field, all temperature indices from one temperature field.

Run name: seqgen_lap<w>_k<K>[_reg][_tilt][_qd<s>x<e>]_tr<tries>_n<R>_gtb21_Tv10_cal364_s<seed>
  lap<w>, k<K>   donor-year kernel of the analog arm: Laplace e^(-|dG|/w) over the K nearest bank years
  reg / regst    successor candidates restricted to bank years of the realization-year's wet-year regime (tercile
                 of the cell's annual wet-day count; regime drawn per realization-year from a kernel-drawn year)
  cont<p>        real-block continuation: with probability p the next day is the real next bank day when the
                 bank's own state there equals the simulated state (mean block <= 1/(1-p) days)
  anc            shared-start anchor (analog arm's share 0.6 e^(-t/1.5)): that share of realizations starts on
                 1 Jan 2015 of a training SSP and follows its real sequence until the realization's anchor ends
  tilt           forced logit tilt of P(wet | yesterday) per AR6 region x season x yesterday class (training rows)
  qa<s>x<e>      the same quantile map on EVERY day (days cross 1 mm: forced wet-frequency change on every day)
  tiltp          persistence-only tilt: r1 = p11 - p01 moves by its forced slope (region x season, training rows)
                 at fixed wet frequency, as additive shifts -pi b dG (after dry) / (1 - pi) b dG (after wet);
                 frequency-neutral, so it does not double-count the qa map's frequency change
  tilt...c       tilt also applied at block continuations (continue with prob ratio / rmax, else jump)
  qd<s>x<e>      wet-day quantile map of the analog arm, strength s, SO2 term scale e; qd0 = none
  tr<tries>      rejection tries for the kernel / tilt acceptance
  n<R>           realizations; gtb21 = two-box GMT emulator fitted to 21-y GMT (analog v3a's); Tv10 = temperature
                 indices from idxfit v10 (n729 s0); cal364 = 2100 has 364 days

v4 (--axis v10): seqgen_v10ax_bank1950_h<h>kwarp_ampmsb[_tilt..][_cont<p>][_anc]_prqd<s>[c<c>]x<e>_tr<t>_n<R>_gmtsm21_Tv10_cal364_s<seed>
  v10ax          idxfit v10's donor forcing axis (v10_axis): bank from 1950, gmtsm21 features, h<h>kwarp
                 warp-size kernel, ampmsb amplitude, v10's prqd map on every day (see v10_axis)

Usage:
  uv run python scripts/run_seqgen.py eval --fold ssp126 --n-real 32 [--reg] [--tilt] [--smoke]
  uv run python scripts/run_seqgen.py verify       # pr-index code vs climx.indices on true data (300 cells)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_analog as RA  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import analog as A  # noqa: E402
from climx import seqgen as SG  # noqa: E402
from climx.indices import INDEX_ORDER, annual_indices  # noqa: E402
from climx.members import MONTH_OF_DOY  # noqa: E402

SSPS = RA.SSPS
N_HIST = A.N_HIST
DEFAULT_CACHE = Path("outputs/tformer/cache")
CACHE = DEFAULT_CACHE


def set_cache(cache: Path) -> None:
    """submit: point the daily / cell / threshold reads at another longitude phase's land cache; the analog stats get a
    per-cache directory (their file names carry no cell set)."""
    global CACHE
    CACHE = cache
    if cache != DEFAULT_CACHE:
        RA.STATS_CACHE = Path("outputs/analog") / cache.name
COUNTS = Path("experiments/seqgen/analysis/counts.npz")    # per-year transition counts of the TRUE dailies
V10 = Path("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3"
           "_pen10_n729_gmtsm21_cal364_s0")
log = RT.log


SEASON_DAYS = [np.flatnonzero(MONTH_OF_DOY[:364] // 3 == q) for q in range(4)]   # JFM / AMJ / JAS / OND (364-day safe)


def detrend_seasons(a: np.ndarray) -> np.ndarray:
    """(T*4, X) seasonal series -> anomalies: per season of year, remove each column's linear trend over the years."""
    out = np.empty_like(a, dtype=np.float64)
    ty = np.arange(a.shape[0] // 4, dtype=np.float64)
    ty -= ty.mean()
    for q in range(4):
        v = a[q::4].astype(np.float64)
        v = v - v.mean(0)
        out[q::4] = v - ty[:, None] * (ty[:, None] * v).sum(0) / (ty ** 2).sum()
    return out


def seasonal_lag1_sums(seas: np.ndarray) -> dict:
    """Pooled lag-1 (season k -> k+1) sums of the detrended seasonal pr anomalies, per season pair k."""
    an = detrend_seasons(seas)
    return {"xy": (an[:-1] * an[1:]).sum(1).tolist(), "xx": (an[:-1] ** 2).sum(1).tolist(),
            "yy": (an[1:] ** 2).sum(1).tolist()}


def seasonal_lag1_report(parts: list[dict], Gt: np.ndarray, fold: str, n: int) -> dict:
    """Lag-1 seasonal pr anomaly correlation of the realizations (pooled over cells and the logged lanes) and of the
    truth (the scored scenario's real dailies on the same cells), overall and per target-GMT tercile."""
    def corr(xy, xx, yy, m):
        return float(xy[m].sum() / np.sqrt(xx[m].sum() * yy[m].sum()))
    xy, xx, yy = (np.sum([np.asarray(p[k]) for p in parts], 0) for k in ("xy", "xx", "yy"))
    yr = np.arange(len(xy)) // 4
    edges = np.quantile(Gt, [1 / 3, 2 / 3])
    bins = {"low": Gt[yr] <= edges[0], "mid": (Gt[yr] > edges[0]) & (Gt[yr] <= edges[1]), "high": Gt[yr] > edges[1]}
    out = {"sim": corr(xy, xx, yy, np.ones(len(xy), bool)), "sim_by_gmt": {b: corr(xy, xx, yy, m) for b, m in bins.items()},
           "gmt_edges": [float(e) for e in edges]}
    f = CACHE / f"daily_{fold}_pr.npy"
    if f.exists():
        a = np.load(f, mmap_mode="r")
        tr = np.stack([np.asarray(a[t][SEASON_DAYS[q]][:, :n], np.float64).mean(0)
                       for t in range(A.N_FUT) for q in range(4)])
        s = seasonal_lag1_sums(tr)
        txy, txx, tyy = (np.asarray(s[k]) for k in ("xy", "xx", "yy"))
        out["truth"] = corr(txy, txx, tyy, np.ones(len(txy), bool))
        out["truth_by_gmt"] = {b: corr(txy, txx, tyy, m) for b, m in bins.items()}
    return out


def season_state(segments: list, cand_g: np.ndarray, cand_ex: np.ndarray, n: int, region: np.ndarray,
                 block_months: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """`m<s>`: per bank year and block, the region-mean pr and tas anomaly against the forced expectation at the
    donor's own forcing (per block, region and variable: residual of a linear fit on [1, G, EX] over the bank years),
    standardized. Returns (anom, prev, compact region index per cell, info); prev[y, b] is the anomaly of the block
    preceding block b in year y's own timeline (NaN when that year is not in the bank)."""
    nb = 12 // block_months
    blk = MONTH_OF_DOY[:365] // block_months
    regs = np.unique(region)
    ridx = np.searchsorted(regs, region)
    oh = np.zeros((n, len(regs)))
    oh[np.arange(n), ridx] = 1.0
    oh /= oh.sum(0, keepdims=True)
    NBY = len(cand_g)
    raw = np.full((NBY, nb, len(regs), 2), np.nan)
    first = np.zeros(NBY, bool)
    for key, u0, u1, i0 in segments:
        first[i0] = True
        for vi, v in enumerate(("pr", "tas")):
            a = np.load(CACHE / f"daily_{key}_{v}.npy", mmap_mode="r")
            for j, u in enumerate(range(u0, u1)):
                x = np.asarray(a[u, :, :n], np.float64)                        # (365, n)
                bm = np.stack([x[blk == q].mean(0) for q in range(nb)])        # (nb, n)
                raw[i0 + j, :, :, vi] = bm @ oh
    X = np.stack([np.ones(NBY), cand_g, cand_ex], 1)
    coef, *_ = np.linalg.lstsq(X, raw.reshape(NBY, -1), rcond=None)
    res = raw.reshape(NBY, -1) - X @ coef
    anom = (res / res.std(0, keepdims=True)).reshape(raw.shape)
    prev = np.full_like(anom, np.nan)
    prev[:, 1:] = anom[:, :-1]
    prev[1:, 0] = np.where(first[1:, None, None], np.nan, anom[:-1, nb - 1])
    lag = [float(np.corrcoef(anom[:, q, :, 0].ravel(), prev[:, q, :, 0].ravel())[0, 1]) for q in range(1, nb)]
    info = {"n_regions": int(len(regs)), "bank_years": int(NBY),
            "bank_region_pr_lag1_by_block": [round(c, 3) for c in lag],
            "bank_region_tas_lag1_by_block": [round(float(np.corrcoef(anom[:, q, :, 1].ravel(), prev[:, q, :, 1].ravel())[0, 1]), 3)
                                              for q in range(1, nb)]}
    return anom, prev, ridx, info


def blk_drift_hist(diags: list[dict]) -> dict:
    """`dw`: days lanes waited past the block start before switching donor (summed histogram, median, p90, max)."""
    n = max(len(d["blk_drift"]) for d in diags)
    h = np.zeros(n, np.int64)
    for d in diags:
        h[:len(d["blk_drift"])] += np.asarray(d["blk_drift"], np.int64)
    if h.sum() == 0:
        return {}
    c = np.cumsum(h) / h.sum()
    return {"n": int(h.sum()), "median": int(np.searchsorted(c, 0.5)), "p90": int(np.searchsorted(c, 0.9)),
            "max": int(np.flatnonzero(h).max()), "share_at_cap": float(h[-1] / h.sum()) if n > 1 else 0.0,
            "hist": h.tolist()}


def run_name(a: argparse.Namespace) -> str:
    if a.axis == "v10":
        s = f"seqgen_v10ax_bank1950_h{a.h:g}kwarp_ampmsb"
        if a.tilt:
            s += "_tilt" + ("p" if a.tilt_mode == "persist" else "") + ("c" if a.tilt_cont else "")
        s += f"_cont{a.cont:g}" if a.cont > 0 else ""
        s += "_anc" if a.anchor else ""
        s += f"_prqd{a.q_strength:g}" + (f"c{a.pr_center:g}" if a.pr_center > 0 else "") + f"x{a.pr_extra:g}"
        return s + f"_tr{a.tries}_n{a.n_real}_gmtsm21_Tv10_cal364_s{a.seed}"
    s = f"seqgen_lap{a.w_tau:g}_k{a.k}"
    s += ("_regst" if a.strat else "_reg") if a.reg else ""
    if a.tilt:
        s += "_tilt" + ("p" if a.tilt_mode == "persist" else "") + ("c" if a.tilt_cont else "")
    s += f"_cont{a.cont:g}" if a.cont > 0 else ""
    s += "_mon" if a.month_donor else ""
    s += f"_blk{a.block_months}" if a.block_months else ""
    s += ("sdl" if a.strat_latin else "sd") if a.strat_donor else ""
    s += f"s{a.block_shift}" if a.block_shift else ""
    s += (f"m{a.season_memory:g}" + ("p" if a.memory_vars == "pr" else "")
          + (f"q{a.memory_spell:g}" if a.memory_spell < 1 else "")) if a.season_memory > 0 else ""
    s += "dw" if a.block_defer else ""
    s += f"a{a.amount_ar:g}" if a.amount_ar > 0 else ""
    s += f"r{a.block_perm_rho:g}" if a.block_perm_rho > 0 else ""
    s += (("_ancv10" if a.anchor_rule == "v10" else "_anc") + ("f" if a.anchor_follow else "") + ("r" if a.anchor_real else "")) if a.anchor else ""
    s += (f"_{'qh' if a.hybrid else 'qa' if a.allday else 'qd'}{a.q_strength:g}x{a.pr_extra:g}" + (f"xl{a.cross_level:g}" if a.cross_level > 0 else "")) if a.q_strength > 0 else "_qd0"
    s = s.replace(f"x{a.pr_extra:g}", f"c{a.pr_center:g}x{a.pr_extra:g}") if a.pr_center > 0 else s
    s += f"_tr{a.tries}_n{a.n_real}_gtb21_Tv10_cal364_s{a.seed}"
    return s + (f"_only{a.train.replace(',', '-')}" if a.train else "")


def analog_ns(a: argparse.Namespace) -> argparse.Namespace:
    """The analog arm's forcing-state knobs (v3a: two-box GMT on the 21-y smoothed GMT). Its donor schedule (idx) is
    not used by seqgen; k is capped at 160 so a larger seqgen kernel K (up to the whole bank) does not fail there."""
    return argparse.Namespace(gmt="twobox-sm21", gmt_taus=(5.0, 200.0), resid_tau=3.0, full_cache=a.full_cache,
                              hist_from=1950 if a.axis == "v10" else 1933, k=min(a.k, 160), same_share=0.6, same_tau=1.5, w_tau=a.w_tau)


def kernel_weights(cand_g: np.ndarray, Gt: np.ndarray, K: int, w_tau: float) -> np.ndarray:
    """(T, NBY): Laplace weights over the K nearest bank years per target year, row max 1."""
    T, N = len(Gt), len(cand_g)
    W = np.zeros((T, N))
    for t in range(T):
        d = np.abs(cand_g - Gt[t])
        near = np.argsort(d, kind="stable")[:K]
        W[t, near] = np.exp(-d[near] / w_tau)
        W[t] /= W[t].max()
    return W


def fit_beta(train: list[str], S: dict, region: np.ndarray) -> np.ndarray:
    """(4 seasons, 2 yesterday dry/wet, C) logit slope of P(wet today) on forced GMT, per AR6 region, from the
    training rows only (historical 1950-2014 + training SSPs) of the cached true transition counts."""
    z = np.load(COUNTS)
    g_of = {}
    for i, (k, u) in enumerate(zip(S["cand_key"], S["cand_u"])):
        g_of[(k, int(u))] = S["cand_g"][i]
    rows, gs = [], []
    for k in ["hist"] + train:
        c = z[f"c_{k}"][..., :len(region)]                       # (Y, 4 seasons, 4, C); smoke: first cells
        us = range(100, N_HIST) if k == "hist" else range(N_HIST, N_HIST + c.shape[0])
        rows.append(c)
        gs.append([g_of[(k, u)] for u in us])
    c = np.concatenate(rows).astype(np.float64)
    g = np.concatenate(gs)
    regs = np.unique(region)
    onehot = (region[:, None] == regs[None]).astype(np.float64)
    creg = c @ onehot                                            # (N, 4, 4, Rg)
    beta_r = np.zeros((4, 2, len(regs)))
    for yw in (0, 1):
        n_prev = creg[:, :, 2 * yw].reshape(len(g), -1)
        n_wet = creg[:, :, 2 * yw + 1].reshape(len(g), -1)
        beta_r[:, yw] = SG.logit_tilt_fit(n_prev, n_wet, g).reshape(4, len(regs))
    ridx = np.searchsorted(regs, region)
    return beta_r[:, :, ridx].astype(np.float32)


def fit_persist(train: list[str], S: dict, region: np.ndarray) -> np.ndarray:
    """(4 seasons, 2 yesterday dry/wet, C) additive forced slope of P(wet today) per K that moves r1 = p11 - p01 by its
    fitted slope b at fixed wet frequency pi: dp01 = -pi b, dp11 = (1 - pi) b. Per AR6 region, training rows only."""
    z = np.load(COUNTS)
    g_of = {(k, int(u)): S["cand_g"][i] for i, (k, u) in enumerate(zip(S["cand_key"], S["cand_u"]))}
    rows, gs = [], []
    # the counts are on the phase-0 cells; another phase (submit) pools them per region with the phase-0 regions
    reg_c = region if CACHE == DEFAULT_CACHE else np.load(DEFAULT_CACHE / "cells.npz")["region"].astype(int)
    for k in ["hist"] + train:
        c = z[f"c_{k}"][..., :len(reg_c)]
        us = range(100, N_HIST) if k == "hist" else range(N_HIST, N_HIST + c.shape[0])
        rows.append(c)
        gs.append([g_of[(k, u)] for u in us])
    regs = np.unique(reg_c)
    if not np.isin(region, regs).all():
        raise ValueError("cells in regions without transition counts")
    onehot = (reg_c[:, None] == regs[None]).astype(np.float64)
    c = np.concatenate(rows).astype(np.float64) @ onehot                # (N, 4, 4, Rg)
    g = np.concatenate(gs)
    n0, n01, n1, n11 = (c[:, :, i] for i in range(4))
    p01, p11 = n01 / np.maximum(n0, 1), n11 / np.maximum(n1, 1)
    pi = (n01 + n11) / np.maximum(n0 + n1, 1)
    r1 = p11 - p01
    gc = g - g.mean()
    b = (gc[:, None, None] * (r1 - r1.mean(0))).sum(0) / (gc ** 2).sum()  # (4, Rg)
    pim = pi.mean(0)
    out = np.stack([-pim * b, (1 - pim) * b], axis=1)                    # (4, 2, Rg)
    log(f"  persistence tilt: median |b_r1| {np.median(np.abs(b)):.4f}/K, pi {np.median(pim):.3f}")
    return out[:, :, np.searchsorted(regs, region)].astype(np.float32)


# ------------------------------------------------------------------ v5: idxfit v10's anchor rule
def v10_anchor(train: list[str], n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """`ancv10`: idxfit v10's shared-start anchor (run_idxfit.render, ANCHOR "month"), training SSPs only.
    Annual share f_t: the training SSPs' year-t cross-scenario correlation of detrended index anomalies (all 15 indices,
    stride-4 truth files, as v10) -> decay fit rho0 r^t -> f_t = m rho_t / (1 + (m - 1) rho_t), 0 below 2 null sd.
    Month splice of 2015: month-m cross-scenario correlation of the training SSPs' monthly-mean temperature anomalies
    (tas / tasmax / tasmin, land cells, detrended and standardized over 2015-2039) -> decay fit -> F_m =
    max(f_0, m rho_m / (1 + (m - 1) rho_m)); conditional extra share g_m = (F_m - f_0) / (1 - f_0)."""
    import torch

    from climx import idxfit as IX
    from climx import sampler as PS

    if len(train) < 2:
        raise ValueError("ancv10 needs two training SSPs")
    truth = {s: dict(np.load(RT.FULL_LOSO / f"truth_{s}_stride4.npz")) for s in train}
    c = PS.anchor_correlations({s: {k: np.asarray(truth[s][k], np.float64) for k in INDEX_ORDER} for s in train})
    rho0, rr = PS.fit_anchor_decay(c["rho"])
    fr = PS.anchor_fracs(rho0, rr, len(train), c["null_sd"])
    share = np.zeros(A.N_FUT)
    share[:len(fr)] = fr
    zs = []
    for s in train:
        w_ = torch.cat([IX.monthly_mean(torch.as_tensor(np.asarray(
            np.load(CACHE / f"daily_{s}_{v}.npy", mmap_mode="r")[:25, :, :n], dtype=np.float32)))
            for v in IX.TEMP_VARS], dim=2).double()                                            # (25, 12, 3C)
        tt = (torch.arange(25, dtype=torch.float64) - 12)[:, None, None]
        w_ = w_ - w_.mean(0)
        w_ = w_ - tt * (tt * w_).sum(0) / (tt ** 2).sum()
        zs.append(w_[0] / w_.std(0).clamp_min(1e-6))
    pairs = [(a_, b_) for i_, a_ in enumerate(zs) for b_ in zs[i_ + 1:]]
    rho_m = np.mean([[float((a_[m] * b_[m]).sum() / ((a_[m] ** 2).sum() * (b_[m] ** 2).sum()).sqrt())
                      for m in range(12)] for a_, b_ in pairs], axis=0)
    m0, mr = PS.fit_anchor_decay(rho_m)
    rfit = m0 * mr ** np.arange(12)
    f0 = float(share[0])
    f_mon = np.maximum(f0, np.clip(len(train) * rfit / (1 + (len(train) - 1) * rfit), 0.0, 1.0))
    g_mon = (f_mon - f0) / max(1.0 - f0, 1e-9)
    info = {"rho": [round(float(x), 4) for x in c["rho"][:6]], "null_sd": c["null_sd"], "rho0": rho0, "r": rr,
            "fracs": [round(float(x), 4) for x in share[:8]],
            "fixed_rule": [round(float(0.6 * np.exp(-t / 1.5)), 4) for t in range(8)],
            "rho_month": [round(float(x), 3) for x in rho_m], "month_extra_share": [round(float(x), 3) for x in g_mon]}
    return share, g_mon, info


# ------------------------------------------------------------------ v4: idxfit v10's donor forcing axis
V10_SPEC = "g+g2+gslow+co2+gaer+aer"
PRQ_LEVELS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)      # run_idxfit.PRQ_LEVELS (the cached windowed quantiles)


def v10_axis(fold: str, train: list[str], cand_key: list[str], cand_u: np.ndarray, n: int, smoke: bool,
             full_cache: Path, h: float, q_strength: float, pr_center: float, pr_extra: float) -> dict:
    """`v10ax` (v4): idxfit v10's donor forcing axis, rebuilt on the CPU from v10's own training-only fit of this fold.
      features   v10's 13 shift predictors (spec g+g2+gslow+co2+gaer+aer) with the two-box Ghat fitted to the 21-y GMT
                 (gmtsm21), standardized on the fold's training rows (run_idxfit.build_ctx)
      amplitude  target features scaled about their 2015-2080 mean by v10's `_ampmsb` amplitude (amp_ms.json of the
                 fold: inner tasks on the training SSPs only)
      kernel     `h<h>kwarp`: Gaussian in the warp size a donor year needs (run_idxfit.warp_kernel), with v10's fitted
                 mean-response coefficients A (warp.pt) and the residual sd of the training monthly means
      amount map v10's prqd: windowed pr quantiles per month (8 levels) as lines in the standardized Ghat on
                 historical 1850-2014 + training rows, + the orthogonalized global-SO2 term (x<e>); donor side
                 a + b g_donor (+ centring), target side (1-s)(a + b g_donor) + s(a + b g_target) + e c z_target
                 (v10's `x`: the aerosol term on the target side only), applied to every donor day (run_idxfit.precip)
    Returns kernel (T, NBY) row max 1, QF (NBY, 12, L, C), TG (T, 12, L, C), PC (T, 12, L, C) or None, the bank's
    and the target's Ghat (K, amplitude-scaled target) for the transition tilt, and diagnostics."""
    import torch

    import run_roggi as R
    from climx import idxfit as IX
    from climx import tformer_data as TD

    if sorted(train) != sorted(s for s in SSPS if s != fold):
        raise ValueError("--axis v10 uses v10's fold fit: the training set must be the outer fold's two SSPs")
    RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"
    cpu = torch.device("cpu")
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(fold, CACHE, full_cache, P, cpu, smoke)
    if F.n_cells != n:
        raise ValueError(f"v10 axis: {F.n_cells} cells vs seqgen {n}")
    raw = RT.shift_X(F, V10_SPEC)
    rows = TD.train_rows(F.train)
    xr = np.stack([raw[k][u] for k, u in rows])
    mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
    phi = {k: ((v - mu) / sd).astype(np.float32) for k, v in raw.items()}            # (251, C, K)
    del raw, xr
    key_of = lambda k: F.train[0] if k == "hist" else k  # noqa: E731
    bank_phi = np.stack([phi[key_of(k)][u] for k, u in zip(cand_key, cand_u)])      # (NBY, C, K)
    amp = json.loads((V10 / fold / "amp_ms.json").read_text())["amp"]
    pt = phi[fold][N_HIST:]
    mid = pt[:66].mean(0, keepdims=True)
    phi_t = (mid + amp * (pt - mid)).astype(np.float32)                              # (86, C, K)
    # --- kernel (run_idxfit.warp_kernel, KERNEL "warp")
    wsd = torch.load(V10 / fold / "warp.pt", map_location="cpu", weights_only=False)
    grp = wsd["group"].long()[:n]
    fit_keys = ["hist"] + F.train
    fit_x = torch.as_tensor(np.concatenate([phi[F.train[0]][:N_HIST]] + [phi[k][N_HIST:] for k in F.train]))
    wc = F.w / F.w.sum()
    d2 = torch.zeros(86, len(cand_u), dtype=torch.float64)
    for i, v in enumerate(IX.TEMP_VARS):
        a = (wsd["A"][i][:, :n] + wsd["Ar"][i][:, grp]).float()                      # (12, C, K)
        mm = []
        for seg in fit_keys:
            src = np.load(CACHE / f"daily_{seg}_{v}.npy", mmap_mode="r")
            for c0 in range(0, src.shape[0], 32):
                mm.append(IX.monthly_mean(torch.as_tensor(np.asarray(src[c0:c0 + 32, :, :n], dtype=np.float32))))
        mm = torch.cat(mm)                                                           # (R, 12, C)
        res = mm - torch.einsum("rck,mck->rmc", fit_x, a)
        wt = (torch.as_tensor(wc, dtype=torch.float32)[None] / res.var(0).clamp_min(1e-4)).sqrt()
        st = (torch.einsum("tck,mck->tmc", torch.as_tensor(phi_t), a) * wt[None]).flatten(1).double()
        sb = (torch.einsum("bck,mck->bmc", torch.as_tensor(bank_phi), a) * wt[None]).flatten(1).double()
        d2 += (st ** 2).sum(1)[:, None] + (sb ** 2).sum(1)[None, :] - 2 * st @ sb.T
        del mm, res
    d2 = (d2.clamp_min(0) / 36).numpy()
    kern = np.exp(-0.5 * d2 / h ** 2)
    kern /= kern.max(1, keepdims=True)
    # --- prqd amount map (run_idxfit.fit_prqd / precip / render centring)
    qseg = {s: np.load(Path("outputs/idxfit/_prq") / f"prq_{CACHE.name}_{s}.npy", mmap_mode="r") for s in fit_keys}
    q = np.concatenate([np.asarray(qseg[s][..., :n]) for s in fit_keys]).astype(np.float64)   # (R, 12, L, C)
    g = fit_x[:, :, 0].double().numpy()
    gc = g - g.mean(0)
    qm = q.mean(0)
    b = np.einsum("rc,rmlc->mlc", gc, q - qm[None]) / np.maximum((gc ** 2).sum(0), 1e-9)
    a0 = qm - b * g.mean(0)[None, None]
    xcol = V10_SPEC.split("+").index("gaer")
    x = fit_x[:, :, xcol].double().numpy()
    zb = (gc * (x - x.mean(0))).sum(0) / np.maximum((gc ** 2).sum(0), 1e-9)
    za = x.mean(0) - zb * g.mean(0)
    z = x - za[None] - zb[None] * g
    cz = np.einsum("rc,rmlc->mlc", z, q - qm[None]) / np.maximum((z ** 2).sum(0), 1e-9)
    del q
    gs, gt = bank_phi[:, :, 0].astype(np.float64), phi_t[:, :, 0].astype(np.float64)
    zt = phi_t[:, :, xcol] - za[None] - zb[None] * gt
    QF = (a0[None] + b[None] * gs[:, None, None]).astype(np.float32)                 # (NBY, 12, L, C)
    TG = (q_strength * (a0[None] + b[None] * gt[:, None, None]) + pr_extra * cz[None] * zt[:, None, None]).astype(np.float32)
    PC = None
    if pr_center > 0:
        bq = np.stack([np.asarray(qseg[k][u if k == "hist" else u - N_HIST][..., :n]) for k, u in zip(cand_key, cand_u)])
        wn = kern / kern.sum(1, keepdims=True)
        avg = np.tensordot(wn, bq, axes=(1, 0))                                       # (T, 12, L, C)
        gm = wn @ gs
        zm = wn @ bank_phi[:, :, xcol] - za[None] - zb[None] * gm
        fitm = a0[None] + b[None] * gm[:, None, None] + pr_extra * cz[None] * zm[:, None, None]
        PC = (pr_center * (avg - fitm)).astype(np.float32)
        del bq, avg, fitm
    neff = kern.sum(1) ** 2 / (kern ** 2).sum(1)
    info = {"amp": amp, "h": h, "kernel_neff_year_mean": float(neff.mean()), "kernel_neff_2100": float(neff[-1]),
            "warp_dmin_mean": float(np.sqrt(d2.min(1)).mean()),
            "pr_corr_mean_abs": float(np.abs(PC).mean()) if PC is not None else 0.0}
    g_bank = np.array([F.ghat[key_of(k)][u] for k, u in zip(cand_key, cand_u)])
    gT = F.ghat[fold][N_HIST:]
    gT = gT[:66].mean() + amp * (gT - gT[:66].mean())
    wn = kern / kern.sum(1, keepdims=True)
    info["donor_g_minus_target_K"] = [float(v) for v in (wn @ g_bank - gT)[::10]]
    return dict(kern=kern, QF=QF, TG=TG, PC=PC, g_bank=g_bank, g_target=gT, info=info, one_minus_s=1.0 - q_strength)


AR_CLIP = 3.0   # `a<rho>`: per-lane season scale factor kept in [1/AR_CLIP, AR_CLIP]


def amount_ar_shift(rng: np.random.Generator, x: np.ndarray, carry: dict, zprev: np.ndarray | None, rho: float,
                    cc: int, R: int, stats: dict) -> np.ndarray:
    """`a<rho>`: in place on x (365, cc*R), season by season (JFM/AMJ/JAS/OND = the blk3 blocks). The lanes of one cell
    share the target year's forcing, so their seasonal totals sample that cell's forced distribution: rank -> z, AR(1)
    mix with the previous season's shifted z, map back to the lanes' empirical quantile and scale the lane's
    non-anchored days. Returns the last season's shifted z (carried into next year's JFM)."""
    from scipy.special import ndtr, ndtri
    u_mid = (np.arange(R) + 0.5) / R
    z_of_rank = ndtri(u_mid)
    keep = np.ones(x.shape, bool)
    if "anc_day" in carry:
        n_a = min(len(x), len(carry["anc_day"]))
        keep[:n_a] = ~carry["anc_day"][:n_a]
    for q in range(4):
        dd = SEASON_DAYS[q]
        S = x[dd].sum(0).reshape(cc, R).astype(np.float64)
        order = np.lexsort((rng.random(S.shape), S), axis=1)                        # ties (dry seasons) at random
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(R)[None].repeat(cc, 0), axis=1)
        z = z_of_rank[rank]
        zn = z if zprev is None else rho * zprev + np.sqrt(1 - rho * rho) * z
        Ss = np.take_along_axis(S, order, axis=1)                                   # sorted totals per cell
        pos = np.clip(ndtr(zn) * R - 0.5, 0, R - 1)                                  # fractional sorted position
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, R - 1)
        w = pos - lo
        St = (1 - w) * np.take_along_axis(Ss, lo, 1) + w * np.take_along_axis(Ss, hi, 1)
        f = np.where(S > 0, St / np.where(S > 0, S, 1.0), 1.0)
        fc = np.clip(f, 1 / AR_CLIP, AR_CLIP)
        stats["n"] += f.size
        stats["clip"] += int((fc != f).sum())
        stats["logf2"] += float((np.log(fc) ** 2).sum())
        xs = x[dd]
        x[dd] = np.where(keep[dd], xs * fc.reshape(1, -1).astype(x.dtype), xs)
        zprev = zn
    return zprev


# ------------------------------------------------------------------ worker
_W: dict = {}


def _task(c0c1: tuple[int, int]) -> tuple[int, int, dict[str, np.ndarray], dict]:
    c0, c1 = c0c1
    W = _W
    t0 = time.time()
    segs, y0s = [], []
    for key, u0, u1, cid0 in W["segments"]:
        a = np.load(CACHE / f"daily_{key}_pr.npy", mmap_mode="r")
        segs.append(np.asarray(a[u0:u1, :, c0:c1], dtype=np.float32))
        y0s.append(cid0)
    b = SG.build_bank(segs, y0s, [True] * len(segs))
    seg_start = np.zeros(len(b.year), bool)
    pos = 0
    for x in segs:
        seg_start[pos] = True
        pos += x.shape[0] * 365
    pst = SG.pre_state(b, seg_start)
    tp, tr, fb = SG.build_tables(b, pst, W["spec"].use_regime)
    beta = W["beta"][..., c0:c1] if W["beta"] is not None else None
    fwet = SG.successor_wet_fraction(b, tp) if beta is not None else None
    cc, R = c1 - c0, W["spec"].n_real
    L = cc * R
    cell = np.repeat(np.arange(cc), R)
    rng = np.random.default_rng([W["seed"], c0])
    if W["q_strength"] > 0 and W.get("v10") is None:
        QS1, QB, QC = W["qs1"][..., c0:c1], W["qb"][..., c0:c1], W["qc"][..., c0:c1]  # (NBY,12,Lk,cc), (12,Lk,cc) x2
        PC = W["pr_corr"][..., c0:c1] if W["pr_corr"] is not None else None             # (T, 12, Lk, cc)
    pr95 = W["pr95"][:, c0:c1]
    acc = {k: np.zeros((A.N_FUT, cc)) for k in SG.PR_INDICES}
    carry: dict = {}
    if W.get("mem_reg") is not None:
        carry["mem_reg"] = W["mem_reg"][c0:c1]
    rk = min(R, 4)                                                   # lanes per cell logged for the seasonal memory
    lane_log = (np.arange(cc)[:, None] * R + np.arange(rk)[None]).ravel()
    seas = np.zeros((A.N_FUT * 4, lane_log.size))
    prev4 = None
    wet_frac = np.zeros(A.N_FUT)
    wtab = SG.wet_amount_table(b) if W["cross_level"] > 0 else None
    n_cross = 0
    forced_year = np.zeros(A.N_FUT)
    zprev = None                                                     # `a<rho>`: last season's shifted lane z (cc, R)
    a_stats = {"n": 0, "clip": 0, "logf2": 0.0}
    for t in range(A.N_FUT):
        f0_, d0_ = carry.get("forced", 0), carry.get("draws", 0)
        e = SG.simulate_year(rng, b, tp, tr, fb, W["spec"], t, carry, beta, fwet, pst)   # (365, L)
        x = b.pr[e, cell[None, :]]                                                   # (365, L)
        if W.get("v10") is not None:
            # v4: v10's prqd map on every donor day > 0 (run_idxfit.precip), knots of the day's donor year y
            V = W["v10"]
            wsel = x > 0
            if wsel.any():
                y = b.year[e[wsel]]
                mi = np.broadcast_to(MONTH_OF_DOY[:, None], e.shape)[wsel]
                ci = np.broadcast_to(cell[None, :], e.shape)[wsel]
                cg = ci + c0                                                                # full-array cell index
                qf = V["QF"][y, mi, :, cg]                                                  # (Nw, L)
                qs = qf + V["PC"][t][mi, :, cg] if V["PC"] is not None else qf
                qt = V["one_minus_s"] * qf + V["TG"][t][mi, :, cg]
                x[wsel] = SG.allday_qdm(x[wsel], qs, qt)
        elif W["q_strength"] > 0:
            # donor-side knots a + b g_y + c ex_y (QS1); target side a + b (g_y + q (G_t - g_y)) + c EX_t; wet days only
            wsel = (x > 0) if (W["allday"] or W["hybrid"]) else (x >= SG.WET_THR)
            if W["anchor_real"]:
                wsel &= ~carry["anc_day"][:len(x)]
            if wsel.any():
                y = b.year[e[wsel]]
                mi = np.broadcast_to(MONTH_OF_DOY[:, None], e.shape)[wsel]
                ci = np.broadcast_to(cell[None, :], e.shape)[wsel]
                qs0 = QS1[y, mi, :, ci]                                                  # (Nw, Lk)
                dG = (W["Gt"][t] - W["g_bank"][y])[:, None]
                dE = (W["EXt"][t] - W["ex_bank"][y])[:, None]
                qt = qs0 + W["q_strength"] * QB[mi, :, ci] * dG + QC[mi, :, ci] * dE
                qs = qs0 + PC[t][mi, :, ci] if PC is not None else qs0                   # centring: donor side only
                if W["hybrid"]:
                    # `qh`: wet days keep the wet-day map (stay wet), sub-1 mm days the all-day map (may turn wet)
                    xs_ = x[wsel]
                    x[wsel] = np.where(xs_ >= SG.WET_THR, SG.wet_qdm(xs_, qs, qt), SG.allday_qdm(xs_, qs, qt))
                else:
                    x0_ = x[wsel]
                    y_ = (SG.allday_qdm if W["allday"] else SG.wet_qdm)(x0_, qs, qt)
                    if W["cross_level"] > 0 and W["allday"]:
                        # `xl<l>`: days lifted over 1 mm take a real low wet-day amount (then the wet-day map)
                        cr = (x0_ < SG.WET_THR) & (y_ >= SG.WET_THR)
                        if cr.any():
                            xn = SG.cross_amounts(rng, wtab, ci[cr], b.doy[e[wsel][cr]], W["cross_level"])
                            y_[cr] = SG.wet_qdm(xn, qs[cr], qt[cr])
                            n_cross += int(cr.sum())
                    x[wsel] = y_
        n_days = 364 if t == A.N_FUT - 1 else 365
        if W["amount_ar"] > 0:
            zprev = amount_ar_shift(rng, x, carry, zprev, W["amount_ar"], cc, R, a_stats)
        for q in range(4):
            seas[t * 4 + q] = x[SEASON_DAYS[q]][:, lane_log].mean(0)
        prm = x[:n_days]
        ind = SG.pr_indices_year(prm, prev4, np.repeat(pr95[:n_days], R, axis=1))
        prev4 = x[n_days - 4:n_days]
        for k in SG.PR_INDICES:
            acc[k][t] = ind[k].reshape(cc, R).mean(1)
        wet_frac[t] = float((prm >= 1).mean())
        forced_year[t] = (carry.get("forced", 0) - f0_) / max(carry.get("draws", 0) - d0_, 1)
    diag = {"sec": time.time() - t0, "wet_frac_mean": float(wet_frac.mean()), "wet_frac_year": wet_frac, "forced_year": forced_year, "n_cells": cc, "cross_share": n_cross / (A.N_FUT * 365 * L),
            "forced_accept_share": float(carry.get("forced", 0) / max(carry.get("draws", 1), 1)),
            "cont_share": float(carry.get("cont", 0) / (A.N_FUT * 365 * L)),
            "cont_broken_share": float(carry.get("cont_broken", 0) / (A.N_FUT * 365 * L)),
            "anc_mismatch_share": float(carry.get("anc_mismatch", 0) / max(carry.get("anc_days", 0), 1)),
            "mon_land_share": float(carry.get("mon_start", 0) / max(carry.get("mon_try", 0), 1)),
            "blk_match_share": float(carry.get("blk_match", 0) / max(carry.get("mon_try", 0), 1)),
            "blk_drift": carry.get("blk_drift", np.zeros(1, np.int64)).tolist(),
            "mem_kernel_mass": float(carry.get("mem_eff", 0.0) / max(carry.get("mem_n", 0), 1)),
            "mem_spell_match": float(carry.get("mem_spell_match", 0.0) / max(carry.get("mem_n", 0), 1)),
            "seas_lag1": seasonal_lag1_sums(seas),
            "amount_ar_clip_share": a_stats["clip"] / max(a_stats["n"], 1),
            "amount_ar_rms_logf": float(np.sqrt(a_stats["logf2"] / max(a_stats["n"], 1)))}
    return c0, c1, acc, diag


def cmd_eval(args: argparse.Namespace, out: Path) -> None:
    t0 = time.time()
    fold = args.fold
    train = args.train.split(",") if args.train else [s for s in SSPS if s != fold]
    if fold in train:
        raise ValueError("the scored scenario must not be in the training set")
    z = np.load(CACHE / "cells.npz")
    n_all = len(z["land_idx"])
    n = 300 if args.smoke else n_all
    F = RA.AnalogFold(fold, train, z["land_idx"][:n], n)
    S = RA.forcing_state(analog_ns(args), fold, train)
    cand_key, cand_u, cand_g, cand_ex = S["cand_key"], S["cand_u"], S["cand_g"], S["cand_ex"]
    Gt, EXt = S["Gt"], S["EXt"]
    # bank segments in candidate order: hist 1933-2014, then each training SSP 2015-2100
    segments, i = [], 0
    for key in ["hist"] + train:
        us = [u for k, u in zip(cand_key, cand_u) if k == key]
        if us != list(range(us[0], us[-1] + 1)):
            raise ValueError(f"bank segment {key} is not contiguous")
        u0 = us[0] if key == "hist" else us[0] - N_HIST
        segments.append((key, u0, u0 + len(us), i))
        i += len(us)
    if i != len(cand_g):
        raise ValueError("bank / candidate mismatch")
    ax = None
    if args.axis == "v10":
        ax = v10_axis(fold, train, cand_key, cand_u, n, args.smoke, args.full_cache, args.h, args.q_strength,
                      args.pr_center, args.pr_extra)
        kern = ax["kern"]
        cand_g, Gt = ax["g_bank"], ax["g_target"]          # gmtsm21 Ghat (K) for the transition tilt
        S = dict(S, cand_g=cand_g)
        log(f"  v10 axis: {json.dumps(ax['info'])}")
    else:
        kern = kernel_weights(cand_g, Gt, args.k, args.w_tau)
    spec = SG.SimSpec(n_real=args.n_real, kernel=kern, kcdf=np.cumsum(kern, axis=1), max_tries=args.tries,
                      use_regime=args.reg, g_bank=cand_g, g_target=Gt, strat=args.strat,
                      p_cont=args.cont)
    spec.anchor_follow = args.anchor_follow
    spec.month_donor = args.month_donor
    spec.block_months = args.block_months
    spec.strat_donor = args.strat_donor
    spec.strat_latin = args.strat_latin
    if args.strat_latin and not (args.strat_donor and args.block_months and not args.month_donor):
        raise ValueError("--strat-latin needs --strat-donor and --block-months (without --month-donor)")
    spec.block_shift = args.block_shift
    if args.season_memory > 0:
        if not args.block_months or args.month_donor or args.block_defer:
            raise ValueError("--season-memory needs --block-months (without --month-donor / --block-defer)")
        spec.mem_sigma = args.season_memory
        spec.mem_spell = args.memory_spell
        spec.mem_anom, spec.mem_prev, mem_reg, mem_info = season_state(segments, cand_g, cand_ex, n,
                                                                        z["region"][:n].astype(int), args.block_months)
        if args.memory_vars == "pr":
            spec.mem_anom[..., 1] = 0.0                     # pr-only state: the tas coordinate drops out of the distance
            spec.mem_prev[..., 1] = np.where(np.isfinite(spec.mem_prev[..., 0]), 0.0, np.nan)
        log(f"  season memory ({args.memory_vars}): {json.dumps(mem_info)}")
    spec.block_defer = args.block_defer
    spec.perm_rho = args.block_perm_rho
    if args.block_perm_rho > 0 and (not args.block_months or args.month_donor or args.block_defer or args.season_memory > 0):
        raise ValueError("--block-perm-rho needs plain blk<n> (no mon, dw or season memory)")
    if args.block_defer and not args.block_months:
        raise ValueError("--block-defer needs --block-months")
    if args.block_shift and not args.block_months:
        raise ValueError("--block-shift needs --block-months")
    if args.strat_donor and not (args.month_donor or args.block_months):
        raise ValueError("--strat-donor needs --month-donor or --block-months")
    if args.anchor and args.anchor_rule == "v10":
        spec.anchor_share, spec.anchor_month, anc_info = v10_anchor(train, n)
        spec.anchor_start = np.array([sg[3] * 365 for sg in segments if sg[0] != "hist"], np.int64)
        log(f"  v10 anchor rule: {json.dumps(anc_info)}")
    elif args.anchor:
        spec.anchor_share = 0.6 * np.exp(-np.arange(A.N_FUT) / 1.5)
        spec.anchor_start = np.array([sg[3] * 365 for sg in segments if sg[0] != "hist"], np.int64)
    beta = None
    if args.tilt:
        beta = (fit_beta if args.tilt_mode == "logit" else fit_persist)(train, S, z["region"][:n].astype(int))
        spec.tilt_mode = "logit" if args.tilt_mode == "logit" else "add"
        spec.tilt_cont = args.tilt_cont
    if beta is not None:
        log(f"  tilt beta (logit/K): median |b| dry-yesterday {np.median(np.abs(beta[:, 0])):.3f}, "
            f"wet-yesterday {np.median(np.abs(beta[:, 1])):.3f}")
    # forced wet-day amount map (analog arm's quantile lines; training rows only)
    qs1 = qb = qc = pr_corr = None
    if args.q_strength > 0 and ax is None:
        stats = {k: RA.key_stats(CACHE, k, n, n_all) for k in ["hist"] + train}
        stack = np.stack([RA.row_of(k, u, stats, "q_pr") for k, u in S["fit_rows"]])
        Q = A.fit_pr_quantiles(stack, S["g_rows"], S["z_rows"])
        del stack
        qb, qc = Q.b.astype(np.float32), (Q.c * args.pr_extra).astype(np.float32)          # (12, Lk, C)
        if args.pr_center > 0:
            # v10 / analog centring: share of the kernel pool's own pr-quantile anomaly vs the fitted lines at the
            # pool's mean forcing, added to the donor-side quantiles (finite-pool residual removed at field level)
            qy = np.stack([RA.row_of(k, u, stats, "q_pr") for k, u in zip(cand_key, cand_u)]).astype(np.float32)
            wn = kern / kern.sum(1, keepdims=True)                                             # (T, NBY)
            gm, em = wn @ cand_g, wn @ cand_ex
            pool = np.tensordot(wn.astype(np.float32), qy, axes=(1, 0))                        # (T, 12, Lk, C)
            fit = (Q.a.astype(np.float32)[None] + qb[None] * gm[:, None, None, None].astype(np.float32)
                   + qc[None] * em[:, None, None, None].astype(np.float32))
            pr_corr = (args.pr_center * (pool - fit)).astype(np.float32)
            del qy, pool, fit
            log(f"  pr centring: mean |correction| {np.abs(pr_corr).mean():.3f} mm/day")
        del stats
        qs1 = (Q.a.astype(np.float32)[None] + qb[None] * cand_g[:, None, None, None].astype(np.float32)
               + qc[None] * cand_ex[:, None, None, None].astype(np.float32))           # (NBY, 12, Lk, C)
    if args.cmd == "submit":
        zt = np.load(CACHE / "thr_cells.npz")
        thr, truth = {k: zt[k][:, :n] for k in zt.files}, None
    else:
        thr, truth = RT.load_truth_thr(F)
    _W.update(mem_reg=mem_reg if args.season_memory > 0 else None)
    _W.update(segments=segments, spec=spec, beta=beta, seed=args.seed, q_strength=args.q_strength,
              qs1=qs1, qb=qb, qc=qc, pr_corr=pr_corr, allday=args.allday, Gt=Gt.astype(np.float32), EXt=EXt.astype(np.float32), g_bank=cand_g.astype(np.float32),
              ex_bank=cand_ex.astype(np.float32), pr95=thr["pr95"], v10=ax, anchor_real=args.anchor_real, hybrid=args.hybrid, cross_level=args.cross_level,
              amount_ar=args.amount_ar)
    log(f"  setup {time.time() - t0:.0f}s: bank {len(cand_g)} years, kernel neff/yr "
        f"{np.mean(kern.sum(1) ** 2 / (kern ** 2).sum(1)):.0f}, Gt 2015/2100 {Gt[0]:.2f}/{Gt[-1]:.2f}")
    per = max(16, 16384 // args.n_real)
    tasks = [(c0, min(c0 + per, n)) for c0 in range(0, n, per)]
    land_pr = {k: np.zeros((A.N_FUT, n), np.float32) for k in SG.PR_INDICES}
    diags = []
    with mp.get_context("fork").Pool(args.workers) as wp:
        for done, (c0, c1, acc, dg) in enumerate(wp.imap_unordered(_task, tasks), 1):
            for k in SG.PR_INDICES:
                land_pr[k][:, c0:c1] = acc[k]
            diags.append(dg)
            if done % max(1, len(tasks) // 10) == 0:
                log(f"  {done}/{len(tasks)} chunks ({time.time() - t0:.0f}s; chunk {dg['sec']:.0f}s)")
    _W.clear()
    if args.cmd == "submit":
        zc = np.load(CACHE / "cells.npz")
        np.savez(out / "pred_land.npz", i_lat=zc["i_lat"][:n], j_lon=zc["j_lon"][:n], **land_pr)
        (out / "submit_info.json").write_text(json.dumps({
            "pipeline": "seqgen (pr indices only; temperatures come from the paired idxfit emulator)",
            "cache": str(CACHE), "n_cells": n, "n_real": args.n_real, "sec": time.time() - t0,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "cmd"},
            "mon_land_share": float(np.mean([d["mon_land_share"] for d in diags])),
            "cont_share": float(np.mean([d["cont_share"] for d in diags]))}, indent=1))
        log(f"  wrote {out / 'pred_land.npz'}: {n} cells, {len(SG.PR_INDICES)} pr indices ({time.time() - t0:.0f}s)")
        return
    v10 = np.load(V10 / fold / f"pred_{fold}.npz")
    land_pred = {k: (land_pr[k] if k in SG.PR_INDICES else v10[k][:, F.land_idx].astype(np.float32))
                 for k in INDEX_ORDER}
    info = {"pipeline": "seqgen", "v10_axis": None if ax is None else ax["info"], "temps_from": str(V10), "n_real": args.n_real,
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "cmd"},
            "wet_frac_mean": float(np.mean([d["wet_frac_mean"] for d in diags])),
            "wet_frac_year": (sum(d["wet_frac_year"] * d["n_cells"] for d in diags) / n).tolist(),
            "forced_share_year": (sum(d["forced_year"] * d["n_cells"] for d in diags) / n).tolist(),
            "cross_share": float(np.mean([d["cross_share"] for d in diags])),
            "chunk_sec_mean": float(np.mean([d["sec"] for d in diags])),
            "forced_accept_share": float(np.mean([d["forced_accept_share"] for d in diags])),
            "cont_share": float(np.mean([d["cont_share"] for d in diags])),
            "cont_broken_share": float(np.mean([d["cont_broken_share"] for d in diags])),
            "anc_mismatch_share": float(np.mean([d["anc_mismatch_share"] for d in diags])),
            "mon_land_share": float(np.mean([d["mon_land_share"] for d in diags])),
            "blk_match_share": float(np.mean([d["blk_match_share"] for d in diags])),
            "blk_drift_hist": blk_drift_hist(diags),
            "mem_kernel_mass": float(np.mean([d["mem_kernel_mass"] for d in diags])),
            "mem_spell_match": float(np.mean([d["mem_spell_match"] for d in diags])),
            "amount_ar_clip_share": float(np.mean([d["amount_ar_clip_share"] for d in diags])),
            "amount_ar_rms_logf": float(np.mean([d["amount_ar_rms_logf"] for d in diags])),
            "seasonal_lag1": seasonal_lag1_report([d["seas_lag1"] for d in diags], Gt, fold, n)}
    log(f"  seasonal lag-1 pr anomaly corr: {json.dumps(info['seasonal_lag1'])}")
    if args.amount_ar > 0:
        log(f"  amount-AR: rms log factor {info['amount_ar_rms_logf']:.4f}, clipped share {info['amount_ar_clip_share']:.5f}")
    RT.score_and_save(F, out, land_pred, info, truth, t0)
    sc = json.loads((out / f"score_{fold}.json").read_text())
    pr6 = np.mean([sc["per_index"][k] for k in SG.PR_INDICES])
    log(f"  pr-6 mean {pr6:+.5f}: " + " ".join(f"{k} {sc['per_index'][k]:+.4f}" for k in SG.PR_INDICES))


def cmd_verify(args: argparse.Namespace) -> None:
    """pr-index code on TRUE SSP1-2.6 dailies (300 cells, all 86 years) vs climx.indices.annual_indices and the stored
    truth file (exact ETCCDI definitions incl. Rx5day across year ends and the 364-day 2100)."""
    z = np.load(CACHE / "cells.npz")
    li = z["land_idx"][:300]
    thr = {k: v[:, li] for k, v in np.load(RT.FULL_LOSO / "thr_stride4.npz").items()}
    a = np.load(CACHE / "daily_ssp126_pr.npy", mmap_mode="r")
    x = np.asarray(a[:, :, :300], dtype=np.float32)                   # (86, 365, 300)
    mine = {k: [] for k in SG.PR_INDICES}
    prev4 = None
    for t in range(86):
        nd = 364 if t == 85 else 365
        ind = SG.pr_indices_year(x[t, :nd], prev4, thr["pr95"][:nd])
        prev4 = x[t, nd - 4:nd]
        for k in SG.PR_INDICES:
            mine[k].append(ind[k])
    flat = x.reshape(-1, 300)
    year = np.repeat(np.arange(2015, 2101), 365)
    doy = np.tile(np.arange(1, 366), 86)
    keep = ~((year == 2100) & (doy == 365))
    fake = np.full((keep.sum(), 300), 280.0, np.float32)
    ref = annual_indices({"tas": fake, "tasmax": fake, "tasmin": fake, "pr": flat[keep]}, year[keep], doy[keep], thr)
    truth = np.load(RT.FULL_LOSO / "truth_ssp126_stride4.npz")
    for k in SG.PR_INDICES:
        m = np.asarray(mine[k])
        tt = truth[k][:, li]
        log(f"verify {k}: max|mine - annual_indices| {np.abs(m - ref[k]).max():.2e}, "
            f"max|mine - truth file| {np.nanmax(np.abs(m - tt)):.2e} (rel {np.nanmax(np.abs(m - tt) / np.maximum(np.abs(tt), 1)):.1e})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "verify", "submit"])
    ap.add_argument("--fold", choices=list(SSPS) + ["ssp245"], default="ssp126")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="submit: tformer land cache of one longitude "
                    "phase (outputs/tformer/cache, cache_p1, cache_p2, cache_p3)")
    ap.add_argument("--n-real", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--k", type=int, default=160, help="kernel: K nearest bank years")
    ap.add_argument("--w-tau", type=float, default=1.5, help="kernel: Laplace scale (K)")
    ap.add_argument("--reg", action="store_true", help="wet-year regime restriction of successor candidates")
    ap.add_argument("--strat", action="store_true", help="stratify the regime draw across realizations")
    ap.add_argument("--cont", type=float, default=0.0, help="real-block continuation probability")
    ap.add_argument("--anchor", action="store_true", help="shared-start anchor on the training SSPs' 2015")
    ap.add_argument("--anchor-follow", action="store_true", help="anchored lanes follow the real sequence without the "
                    "state match (name anc...f)")
    ap.add_argument("--anchor-real", action="store_true", help="anchored lane-days keep their real amounts (no amount "
                    "map; v10 renders its anchored 2015 from the whole donor year; name anc...r)")
    ap.add_argument("--anchor-rule", choices=["fixed", "v10"], default="fixed", help="--anchor share: fixed "
                    "0.6 e^(-t/1.5) (name anc) or idxfit v10's fitted rule + 2015 month splice (name ancv10)")
    ap.add_argument("--block-months", type=int, default=0, choices=[0, 1, 2, 3, 4, 6, 12], help="whole real blocks of n months "
                    "(sequence + amounts) from kernel donor years, no state match at the block start; name blk<n>")
    ap.add_argument("--block-defer", action="store_true", help="`dw`: each lane switches to its new block donor at the end "
                    "of its current dry spell (landing on a wet donor day), not at the block start")
    ap.add_argument("--season-memory", type=float, default=0.0, help="`m<s>` (blk): donor weight = forcing kernel x "
                    "Gaussian (width s, sd units) on the distance between the candidate's preceding-block forced anomaly "
                    "(region pr, tas) and the anomaly of the block the lane just followed")
    ap.add_argument("--memory-spell", type=float, default=1.0, help="with --season-memory: candidates whose real "
                    "pre-state at the landing day differs from the lane's state get this weight factor (name q<r>)")
    ap.add_argument("--block-perm-rho", type=float, default=0.0, help="`r<rho>` (blk): at each block start the cell's "
                    "drawn donor years are reassigned among its lanes by a Gaussian rank copula (AR(1) rho on the lane's "
                    "block-total rank); donor set, amounts and kernel untouched")
    ap.add_argument("--amount-ar", type=float, default=0.0, help="`a<rho>`: cell-level AR(1) season memory on amounts. "
                    "Per cell and 3-month season, each lane's seasonal total is ranked among the cell's R lanes (its "
                    "forced distribution), z = Phi^-1(rank); z' = rho z'_prev + sqrt(1-rho^2) z; the lane's non-anchored "
                    "days are scaled so its total moves to the lanes' quantile at Phi(z'). Donors are untouched")
    ap.add_argument("--memory-vars", choices=["prtas", "pr"], default="prtas", help="--season-memory state: region pr "
                    "and tas anomaly (default) or pr only (name m<s>p)")
    ap.add_argument("--block-shift", type=int, default=0, help="`s<k>`: blk landing day shifted by up to k days so the "
                    "donor's real pre-state matches the lane's state")
    ap.add_argument("--strat-latin", action="store_true", help="`sdl`: Latin square of the stratified blk donor draws "
                    "over lanes x blocks of a year (each lane's blocks spread over the kernel CDF)")
    ap.add_argument("--strat-donor", action="store_true", help="`sd`: stratify the mon / blk donor-year draws across "
                    "the R realizations of each cell")
    ap.add_argument("--month-donor", action="store_true", help="each month a lane follows one real month of a kernel-drawn "
                    "donor year (state-matched landing at the month start); name mon")
    ap.add_argument("--cross-level", type=float, default=0.0, help="qa: days lifted over 1 mm take a real wet-day "
                    "amount from the lowest <l> fraction of the bank's wet days (cell, 15-day bin); name xl<l>")
    ap.add_argument("--hybrid", action="store_true", help="map: wet days by the wet-day map (stay wet), sub-1 mm days "
                    "by the all-day map (may turn wet); name qh")
    ap.add_argument("--allday", action="store_true", help="quantile map on every day (name qa) instead of wet days")
    ap.add_argument("--tilt-mode", choices=["logit", "persist"], default="logit")
    ap.add_argument("--tilt-cont", action="store_true", help="tilt also at block continuations")
    ap.add_argument("--pr-center", type=float, default=0.0, help="share of the pool's pr-quantile anomaly removed "
                    "(v10 / analog c0.5); name qa<s>c<c>x<e>")
    ap.add_argument("--train", default="", help="inner task: comma list of training SSPs (bank, fits); --fold is "
                    "then a TRAINING scenario of the outer fold, scored for hyperparameter choice only "
                    "(outputs/seqgen/inner, name suffix _only<ssps>)")
    ap.add_argument("--tilt", action="store_true", help="forced logit tilt of the wet/dry transitions")
    ap.add_argument("--q-strength", type=float, default=0.8, help="wet-day quantile-map strength (0 = none)")
    ap.add_argument("--pr-extra", type=float, default=0.3, help="SO2 term scale of the quantile map")
    ap.add_argument("--axis", choices=["gtb21", "v10"], default="gtb21", help="donor forcing axis: the analog arm's "
                    "(gtb21 Laplace kernel + analog quantile lines) or idxfit v10's (gmtsm21 features, h<h>kwarp "
                    "kernel, ampmsb amplitude, prqd map on every day; name seqgen_v10ax_...)")
    ap.add_argument("--h", type=float, default=1.0, help="--axis v10: warp-kernel bandwidth (residual-sd units)")
    ap.add_argument("--tries", type=int, default=8, help="rejection tries per day")
    args = ap.parse_args()
    if args.cmd == "verify":
        cmd_verify(args)
        return
    RT.CAL364 = True
    if args.cmd == "submit":
        # deployment: fold ssp245, all three SSPs in the bank and the fits; one longitude phase per call; pr indices only
        if args.fold != "ssp245" or args.train:
            raise ValueError("submit renders --fold ssp245 with every SSP in training (no --train)")
        set_cache(args.cache)
        out = Path("outputs/smoke_runs/seqgen/submit" if args.smoke else "outputs/seqgen/submit") / run_name(args) / args.cache.name
        out.mkdir(parents=True, exist_ok=True)
        log(f"submit {out}: train {list(SSPS)} + hist, cache {args.cache}, workers {args.workers}")
        cmd_eval(args, out)
        return
    if args.fold == "ssp245" or args.cache != DEFAULT_CACHE:
        raise ValueError("ssp245 / other caches are deployment only: use the submit command")
    root = (Path("outputs/smoke_runs/seqgen") if args.smoke else
            Path("outputs/seqgen/inner") if args.train else Path("outputs/seqgen/runs"))
    out = root / run_name(args) / args.fold
    out.mkdir(parents=True, exist_ok=True)
    log(f"eval {out}: train {[s for s in SSPS if s != args.fold]} + hist, workers {args.workers}")
    cmd_eval(args, out)


if __name__ == "__main__":
    main()
