"""`analog` pipeline: native GMST-analog daily-weather emulator, our reimplementation of the STRUCTURE of arsen123's
public v7 design (session-9 monthly-rain candidate), evaluated on full-resolution LOSO (stride-4 land cells).
Algorithm: src/climx/analog.py. Separate from the qshift / pangolin_qdm pipeline (no shared quantile model).

Leave-one-scenario-out: fold = held-out SSP; historical + the two other SSPs are the only rows any fit or the
donor pool touches. The held-out run's daily fields are never loaded; its truth indices are read only to score.
Deterministic: the donor schedule is a function of the forcing, so --seed changes nothing but the name.

Run name codes (default = arsen v7 values; a code appears only when its knob differs, except the first three):
  analog            this pipeline
  lap<w>            Laplace donor weights e^(-|dG|/w) over the K-nsame nearest pool years (w in K)   [1.5]
  n<K>              members per target year                                                          [160]
  ms | mb           pr QDM mapping blended between months with triangle weights (ms) or hard month blocks (mb)
  same<s>-<tau>     same-calendar-year training-SSP share s*e^(-t/tau) of the K members              [0.6-1.5]
  ts<x>             temperature forced-shift shrink                                                  [0.9]
  qs<x>             pr quantile-change strength                                                      [0.8]
  ctr<t>-<p>        donor-pool centring share, temperatures-pr                                       [0.5-0.5]
  so2<t>-<p>        SO2 extra-predictor scale, temperatures-pr                                       [0.5-0.3]
  rt<tau>           decay (y) of the shared post-2014 GMT residual added to the target; rt0 = none   [3]
  hf<year>          first historical year in the donor pool                                          [1933]
  gt<f>-<s>         GMT response timescales (y)                                                      [5-200]
  cal364            2100 rendered with 364 days (always on)
  s<seed>

Usage:
  uv run python scripts/run_analog.py eval --fold ssp126 [--smoke] [--workers 8] [--seed 0]
  --smoke: 300 cells into outputs/smoke_runs/analog (plumbing only; the score is mostly pangolin's fill)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import analog as A  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402
from climx.members import ALL_VARS, TEMP_VARS  # noqa: E402

SSPS = R.SSPS
N_HIST, N_ALL = A.N_HIST, 251
FIT_HIST_FROM = 1932          # first historical year in every forced-response fit (arsen's native hist start)
STATS_CACHE = Path("outputs/analog/cache")
log = RT.log


@dataclass
class AnalogFold:
    """The subset of run_tformer.Fold that load_truth_thr / score_and_save use."""
    fold: str
    train: list[str]
    land_idx: np.ndarray
    n_cells: int


def run_name(a: argparse.Namespace) -> str:
    s = f"analog_lap{a.w_tau:g}_n{a.k}_{'mb' if a.hard_months else 'ms'}"
    if (a.same_share, a.same_tau) != (0.6, 1.5):
        s += f"_same{a.same_share:g}-{a.same_tau:g}"
    if a.t_shrink != 0.9:
        s += f"_ts{a.t_shrink:g}"
    if a.q_strength != 0.8:
        s += f"_qs{a.q_strength:g}"
    if (a.center, a.pr_center) != (0.5, 0.5):
        s += f"_ctr{a.center:g}-{a.pr_center:g}"
    if (a.extra, a.pr_extra) != (0.5, 0.3):
        s += f"_so2{a.extra:g}-{a.pr_extra:g}"
    if a.resid_tau != 3.0:
        s += f"_rt{a.resid_tau:g}"
    if a.hist_from != 1933:
        s += f"_hf{a.hist_from}"
    if a.gmt_taus != (5.0, 200.0):
        s += f"_gt{'-'.join(f'{t:g}' for t in a.gmt_taus)}"
    if a.gmt != "arsen":
        s += {"arsen-sm21": "_gsm21", "twobox-sm21": "_gtb21"}[a.gmt]
    return s + f"_cal364_s{a.seed}"


# ------------------------------------------------------------------ data
def load_daily(cache: Path, key: str) -> dict[str, np.ndarray]:
    """var -> (Y, 365, C_all) memmap; key 'hist' (1850-2014) or a TRAINING SSP (2015-2100)."""
    return {v: np.load(cache / f"daily_{key}_{v}.npy", mmap_mode="r") for v in ALL_VARS}


def key_stats(cache: Path, key: str, n: int, n_all: int) -> dict[str, np.ndarray]:
    """Per-year monthly stats of one training key's daily fields (fold-independent; cached for the full cell set)."""
    f = STATS_CACHE / f"stats_{key}.npz"
    if n == n_all and f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    st = A.year_stats({v: a[:, :, :n] for v, a in load_daily(cache, key).items()})
    if n == n_all:
        STATS_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, **st)
        tmp.rename(f)
    log(f"  stats {key}: {n} cells ({time.time() - t0:.0f}s)")
    return st


def row_of(key: str, u: int, stats: dict[str, dict[str, np.ndarray]], name: str) -> np.ndarray:
    return stats[key][name][u if key == "hist" else u - N_HIST]


# ------------------------------------------------------------------ worker
_W: dict = {}


def _task(args: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Realization r on cell chunk [c0, c1): render 86 target years from their donors, return indices (86, c)."""
    r, c0, c1 = args
    W = _W
    j = W["idx"][:, r]                                         # (86,) candidate index per target year
    keys, us = [W["cand_key"][i] for i in j], W["cand_u"][j]
    gs, exs = W["cand_g"][j], W["cand_ex"][j]                  # (86,) float64
    dG = W["Gt"] - gs
    col = lambda a: a[None, :, c0:c1]  # noqa: E731  (365, C) float32 daily pattern -> (1, 365, c)
    sc = lambda a: np.asarray(a, np.float32)[:, None, None]  # noqa: E731  (86,) -> (86, 1, 1), float32 temporaries
    fields = {}
    for v in ALL_VARS:
        if W.get("pr_only") and v in TEMP_VARS:   # search mode: temperature indices are not scored
            fields[v] = np.zeros((len(j), 365, c1 - c0), np.float32)
            continue
        x = np.stack([np.asarray(W["daily"][k][v][u if k == "hist" else u - N_HIST][:, c0:c1]) for k, u in zip(keys, us)])
        if v in TEMP_VARS:
            P = W["tp"][v]
            mu_s = col(P["a"]) + col(P["b"]) * sc(gs) + col(P["e"]) * sc(exs)
            shift = col(P["b"]) * sc(dG) + col(P["e"]) * sc(W["EXt"] - exs)
            ratio = np.exp(col(P["bs"]) * sc(dG))
            corr = np.einsum("dm,tmc->tdc", W["M2D"], W["corr"][v][:, :, c0:c1])
            fields[v] = A.render_temps(x, mu_s, shift, ratio, corr, W["t_shrink"]).astype(np.float32)
        else:
            Q = W["qp"]
            a, b, c = Q.a[None, ..., c0:c1], Q.b[None, ..., c0:c1], Q.c[None, ..., c0:c1]
            s4 = lambda z: z[:, None, None, None]  # noqa: E731
            qs = a + b * s4(gs) + c * s4(exs) + W["pr_corr"][..., c0:c1]
            qt = a + b * s4(gs + W["q_strength"] * dG) + c * s4(W["EXt"])
            fields[v] = A.render_pr(x.astype(np.float64), qs, qt, W["tri"]).astype(np.float32)
    fields["tasmax"] = np.maximum(fields["tasmax"], fields["tas"])
    fields["tasmin"] = np.minimum(fields["tasmin"], fields["tas"])
    return RT._indices(fields, {k: a[:, c0:c1] for k, a in W["thr"].items()})


# ------------------------------------------------------------------ eval
def forcing_state(args: argparse.Namespace, fold: str, train: list[str]) -> dict:
    """Cell-independent state: forced GMT, target GMT, SO2 extra predictor, fit rows and the donor schedule.
    Uses training rows only; `fold` contributes its forcing (the target), never its fields."""
    t0 = time.time()
    keys_f = train + [fold]
    # --- forced GMT (training rows only), target GMT with the shared branch residual
    P = R.prepare(Path("data/lite"))
    forc = {k: TD.combined_forcing(args.full_cache, k) for k in keys_f}
    if args.gmt == "twobox-sm21":   # our Ghat: pangolin's GMT emulator fitted to the 21-y smoothed GMT
        T = RT.TAUS
        emu = RT.GmtEmulator(fast=T[0], slow=T[-1], mid=T[1] if len(T) == 3 else None).fit(
            [(P["forc"][train[0]], P["gsm"][train[0]], np.arange(len(P["gsm"][train[0]])) < N_HIST)]
            + [(P["forc"][s], P["gsm"][s], np.arange(len(P["gsm"][s])) >= N_HIST) for s in train])
        g = {k: np.asarray(emu.predict(P["forc"][k]), dtype=np.float64) for k in keys_f}
    else:           # arsen's forcing ridge, fitted to annual GMT (v7) or to the 21-y smoothed GMT
        target = P["gsm"] if args.gmt == "arsen-sm21" else P["gmt_raw"]
        g = A.fit_gmt(forc, target, train, keys_f, tuple(args.gmt_taus)).g
    if not all(len(g[k]) == N_ALL for k in keys_f):
        raise ValueError(f"GMT length mismatch: { {k: len(g[k]) for k in keys_f} } vs {N_ALL}")
    gmt_rmse = float(np.sqrt(np.mean(np.concatenate([(g[s] - P["gmt_raw"][s])[N_HIST:] for s in train]) ** 2)))
    resid = A.shared_residual(P["gmt_raw"], g, train) if args.resid_tau > 0 else np.zeros(A.N_FUT)
    decay = np.exp(-np.arange(A.N_FUT) / args.resid_tau) if args.resid_tau > 0 else np.zeros(A.N_FUT)
    Gt = g[fold][N_HIST:] + resid * decay
    gk = lambda k, u: g[train[0] if k == "hist" else k][u]  # noqa: E731

    # --- SO2 extra predictor, orthogonal to forced GMT on the training rows
    u_fit_hist = np.arange(FIT_HIST_FROM - 1850, N_HIST)
    fit_rows_forc = [(train[0], u_fit_hist)] + [(s, np.arange(N_HIST, N_ALL)) for s in train]
    ex = A.so2_extra(forc, g, fit_rows_forc, keys_f)
    exk = lambda k, u: ex[train[0] if k == "hist" else k][u]  # noqa: E731
    EXt = ex[fold][N_HIST:]

    fit_rows = [("hist", int(u)) for u in u_fit_hist] + [(s, u) for s in train for u in range(N_HIST, N_ALL)]
    g_rows = np.array([gk(k, u) for k, u in fit_rows])
    z_rows = np.array([exk(k, u) for k, u in fit_rows])
    # --- donor pool and per-year member schedule
    cand = [("hist", u) for u in range(args.hist_from - 1850, N_HIST)] + [(s, u) for s in train for u in range(N_HIST, N_ALL)]
    cand_key = [k for k, _ in cand]
    cand_u = np.array([u for _, u in cand])
    cand_g = np.array([gk(k, u) for k, u in cand])
    cand_ex = np.array([exk(k, u) for k, u in cand])
    cand_ssp = np.array([k != "hist" for k in cand_key])
    years = np.arange(2015, 2101)
    idx, nsame = A.select_donors(cand_g, 1850 + cand_u, cand_ssp, Gt, years, args.k, args.same_share,
                                 args.same_tau, args.w_tau)

    log(f"  forcing state ({time.time() - t0:.0f}s): GMT train-SSP rmse vs annual {gmt_rmse:.3f} K, "
        f"Gt 2015/2050/2100 {Gt[0]:.2f}/{Gt[35]:.2f}/{Gt[85]:.2f}")
    return dict(P=P, gmt_rmse=gmt_rmse, resid=resid, Gt=Gt, EXt=EXt, fit_rows=fit_rows, g_rows=g_rows, z_rows=z_rows,
                cand=cand, cand_key=cand_key, cand_u=cand_u, cand_g=cand_g, cand_ex=cand_ex, idx=idx, nsame=nsame)


def fit_render(args: argparse.Namespace, S: dict, stats: dict, daily: dict, thr: dict, n: int,
               t0: float, pr_only: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-cell forced-response fits (training rows only), donor-pool centring and rendering of args.k realizations
    on n cells. stats: key -> year_stats; daily: key -> var -> (Y, 365, n); thr: base-period thresholds (.., n).
    Returns the realization-mean indices (86, n) and the per-year unique-donor counts. pr_only (search mode) skips the
    temperature rendering: temperature indices come out as zeros-field values and must not be used."""
    fit_rows, g_rows, z_rows, Gt, EXt = S["fit_rows"], S["g_rows"], S["z_rows"], S["Gt"], S["EXt"]
    cand_key, cand_u, cand_g, cand_ex, idx, nsame = (S[k] for k in ("cand_key", "cand_u", "cand_g", "cand_ex", "idx", "nsame"))
    gmt_rmse = S["gmt_rmse"]
    # --- forced-response fits (training rows only)
    stack = lambda name: np.stack([row_of(k, u, stats, name) for k, u in fit_rows])  # noqa: E731
    tpat = {v: A.fit_temp_patterns(stack(f"mean_{v}"), stack(f"std_{v}"), g_rows, z_rows) for v in TEMP_VARS}
    qpat = A.fit_pr_quantiles(stack("q_pr"), g_rows, z_rows)
    qpat = A.PrQuantPattern(qpat.a, qpat.b, qpat.c * args.pr_extra)
    log(f"  fits on {len(fit_rows)} training rows ({time.time() - t0:.0f}s); GMT train-SSP rmse vs annual {gmt_rmse:.3f} K, "
        f"Gt 2015/2050/2100 {Gt[0]:.2f}/{Gt[35]:.2f}/{Gt[85]:.2f}")

    # --- donor-pool centring (finite-pool residual vs the fitted forced state, removed at field level)
    corr = {v: np.zeros((A.N_FUT, 12, n), np.float32) for v in TEMP_VARS}
    pr_corr = np.zeros((A.N_FUT, 12, len(A.PR_LEVELS), n), np.float32)
    for t in range(A.N_FUT):
        near = idx[t, nsame[t]:]
        gm, em = cand_g[near].mean(), cand_ex[near].mean()
        if args.center:
            for v in TEMP_VARS:
                avg = np.mean([row_of(cand_key[i], cand_u[i], stats, f"mean_{v}") for i in near], axis=0)
                P_ = tpat[v]
                corr[v][t] = args.center * (avg - (P_.a + P_.b * gm + args.extra * P_.e * em))
        if args.pr_center:
            avg = np.mean([row_of(cand_key[i], cand_u[i], stats, "q_pr") for i in near], axis=0)
            pr_corr[t] = args.pr_center * (avg - (qpat.a + qpat.b * gm + qpat.c * em))
    M2D = A.month_to_day_matrix()
    daily_pat = {v: {"a": M2D @ p.a, "b": M2D @ p.b, "bs": M2D @ p.bs, "e": M2D @ (p.e * args.extra)}
                 for v, p in tpat.items()}
    daily_pat = {v: {k: a.astype(np.float32) for k, a in d.items()} for v, d in daily_pat.items()}
    uniq = np.array([len(np.unique(r)) for r in idx])
    log(f"  donors: pool {len(S['cand'])}, K {args.k}, same-year slots 2015-2020 {nsame[:6].tolist()}, "
        f"unique donors/year mean {uniq.mean():.0f} (min {uniq.min()}), |centre| tas {np.abs(corr['tas']).mean():.3f} K "
        f"pr-q {np.abs(pr_corr).mean():.3f} mm/d ({time.time() - t0:.0f}s)")

    # --- render: every realization = one 86-year sequence of donor years (column r of the schedule)
    stats.clear()
    _W.update(idx=idx, cand_key=cand_key, cand_u=cand_u, cand_g=cand_g, cand_ex=cand_ex, Gt=Gt, EXt=EXt,
              daily=daily, tp=daily_pat, qp=qpat,
              corr=corr, pr_corr=pr_corr, M2D=M2D.astype(np.float32), t_shrink=args.t_shrink,
              q_strength=args.q_strength, tri=None if args.hard_months else A.month_triangle_weights(), thr=thr,
              pr_only=pr_only)
    acc = {k: np.zeros((A.N_FUT, n)) for k in INDEX_ORDER}
    chunk = 512
    tasks = [(r, c0, min(c0 + chunk, n)) for r in range(args.k) for c0 in range(0, n, chunk)]
    done = 0
    with mp.get_context("fork").Pool(args.workers) as wp:
        for (r, c0, c1), res in zip(tasks, wp.imap(_task, tasks, chunksize=2)):
            for k in INDEX_ORDER:
                acc[k][:, c0:c1] += res[k]
            done += 1
            if done % max(1, len(tasks) // 10) == 0:
                log(f"  {done}/{len(tasks)} tasks ({time.time() - t0:.0f}s)")
    _W.clear()
    land_pred = {k: (a / args.k).astype(np.float32) for k, a in acc.items()}
    return land_pred, uniq


def cmd_eval(args: argparse.Namespace, out: Path) -> None:
    t0 = time.time()
    train = [s for s in SSPS if s != args.fold]
    z = np.load(args.cache / "cells.npz")
    n_all = len(z["land_idx"])
    n = 300 if args.smoke else n_all
    F = AnalogFold(args.fold, train, z["land_idx"][:n], n)
    S = forcing_state(args, args.fold, train)
    P, gmt_rmse, resid, Gt = S["P"], S["gmt_rmse"], S["resid"], S["Gt"]
    cand, nsame = S["cand"], S["nsame"]
    stats = {k: key_stats(args.cache, k, n, n_all) for k in ["hist"] + train}
    thr, truth = RT.load_truth_thr(F)
    land_pred, uniq = fit_render(args, S, stats, {k: load_daily(args.cache, k) for k in ["hist"] + train}, thr, n, t0)
    info = {"pipeline": "analog", "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()
                                             if k not in ("cmd", "cache", "full_cache", "workers")},
            "n_real": args.k, "deterministic": True, "gmt_train_rmse": gmt_rmse, "gmt": args.gmt,
            "gt_2015_2050_2100": [float(Gt[0]), float(Gt[35]), float(Gt[85])],
            "shared_resid_2015": float(resid[0]), "same_slots_2015_2024": nsame[:10].tolist(),
            "unique_donors_per_year_mean": float(uniq.mean()), "pool_size": len(cand)}
    if args.fold in P["gsm"]:   # diagnostic only (held-out truth GMT is never fitted on)
        info["gt_rmse_vs_heldout_gsm21"] = float(np.sqrt(np.mean((Gt - P["gsm"][args.fold][N_HIST:]) ** 2)))
    RT.score_and_save(F, out, land_pred, info, truth, t0)


def add_args(ap: argparse.ArgumentParser) -> None:
    """Pipeline knobs shared by LOSO eval and the SSP2-4.5 submission (scripts/analog_submit.py)."""
    ap.add_argument("--seed", type=int, default=0, help="name only: the pipeline is deterministic")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--k", type=int, default=160, help="members per target year")
    ap.add_argument("--w-tau", type=float, default=1.5, help="Laplace donor-weight scale (K); <=0 = equal weights")
    ap.add_argument("--same-share", type=float, default=0.6, help="same-calendar-year member share at 2015")
    ap.add_argument("--same-tau", type=float, default=1.5, help="decay (y) of the same-year share; <=0 = none")
    ap.add_argument("--t-shrink", type=float, default=0.9, help="share of the forced temperature shift applied")
    ap.add_argument("--q-strength", type=float, default=0.8, help="share of the forced pr quantile change applied")
    ap.add_argument("--center", type=float, default=0.5, help="temperature donor-pool centring share")
    ap.add_argument("--pr-center", type=float, default=0.5, help="pr donor-pool centring share")
    ap.add_argument("--extra", type=float, default=0.5, help="scale of the SO2 extra term on temperatures")
    ap.add_argument("--pr-extra", type=float, default=0.3, help="scale of the SO2 extra term on pr quantiles")
    ap.add_argument("--resid-tau", type=float, default=3.0, help="decay (y) of the shared GMT residual; 0 = none")
    ap.add_argument("--gmt", choices=["arsen", "arsen-sm21", "twobox-sm21"], default="arsen",
                    help="GMT model: arsen's forcing ridge on annual GMT (v7), the same ridge fitted to the 21-y "
                         "smoothed GMT (_gsm21), or our two-box Ghat fitted to it (_gtb21)")
    ap.add_argument("--hist-from", type=int, default=1933, help="first historical year in the donor pool")
    ap.add_argument("--gmt-taus", type=float, nargs=2, default=(5.0, 200.0), metavar=("FAST", "SLOW"))
    ap.add_argument("--hard-months", action="store_true", help="pr QDM in hard calendar-month blocks (name mb)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval"])
    ap.add_argument("--fold", choices=list(SSPS), required=True)
    add_args(ap)
    args = ap.parse_args()
    args.gmt_taus = tuple(args.gmt_taus)
    if not 1850 <= args.hist_from <= 2014:
        raise ValueError("--hist-from must be within 1850-2014")
    RT.CAL364 = True
    root = Path("outputs/smoke_runs/analog") if args.smoke else Path("outputs/tformer/runs")
    out = root / run_name(args) / args.fold
    out.mkdir(parents=True, exist_ok=True)
    log(f"eval {out}: train {[s for s in SSPS if s != args.fold]} + hist, workers {args.workers}")
    cmd_eval(args, out)


if __name__ == "__main__":
    main()
