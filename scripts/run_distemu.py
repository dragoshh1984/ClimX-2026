"""`distemu`: per-cell, per-day distributional emulator with value replacement (src/climx/distemu.py).

The organizer-approved design of forum thread 748292: each land cell's DAILY distribution is a function of forcing
(temperature quantiles, wet-day probability, wet-day intensity quantiles, all smooth in day of year); every
historical year 1961-2014 becomes one realization by mapping its days through the target year's distribution at
their position in the reference distribution. One emulator: indices per realization, unweighted mean (rules 1-4).
No donor deltas, no network. Different from the qdm family (additive monthly 7-level deltas on GMT-kernel donors).

Fold protocol: leave-one-scenario-out over ssp126/ssp370/ssp585; the forced model and Ghat are fitted on the fold's
training rows only (historical + the two training SSPs). The held-out SSP's fields are never read; its indices are
used only by the scorer (run_tformer.score_and_save -> outputs/tformer/runs/<name>/<fold>/score_<fold>.json).

Run name  distemu_q<L>_w<W>_<spec>_hist<Y0>[_d<S>][_b<B>][_lam<l>][_txdir][_refpool|_refblk][_pmb<n>][_pcap<c>]_gmtsm21_cal364_s<seed>
  q<L>      quantile levels, probit-spaced 0.5 % .. 99.5 % (temperatures and wet-day intensity)
  w<W>      day-of-year window half-width (days pooled: 2W + 1 per year)
  <spec>    forcing predictors, shift.py codes joined by '-' (g = Ghat, g2 = Ghat^2, aer = local aerosol, ...)
  hist<Y0>  source/realization years Y0..2014 (one realization each)
  d<S>      window-centre spacing in days (default 5; parameters linear in doy between centres)
  b<B>      years pooled per training block (default 5; block-mean predictors)
  lam<l>    ridge strength on the non-Ghat predictors, relative to the row weight (default 0.1)
  txdir     tasmax / tasmin mapped directly, then clamped around tas (default: half-ranges tasmax-tas, tas-tasmin)
  refpool   reference = pooled empirical Y0-2014 distribution (default: the model at the source year's forcing)
  refblk    reference = empirical distribution of the source year's own centred block of years (v2; pr intensity
            pooled over the source years)
  pmb<n>    v2 intensity guard: forced slope only with >= n valid wet blocks (>= n//3 in the SSPs), else identity
  pcap<c>   v2 intensity guard: |forced change of log1p intensity| <= c per level
  gmtsm21   Ghat emulator fitted to the 21-y running-mean GMT (run_tformer --gmt-target sm21)
  cal364    2100 rendered with 364 days

Usage:
  uv run python scripts/run_distemu.py eval --fold ssp126 [--smoke] [--workers 8] [--seed 0]
  uv run python scripts/run_distemu.py eval --fold ssp126 --target ssp370 --smoke   # ANALYSIS: reconstruct a
      training SSP (in-sample) and compare its wet-day fraction / TXx climatology with the truth
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import distemu as DE  # noqa: E402
from climx import shift as SH  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402
from climx.members import ALL_VARS, MONTH_OF_DOY  # noqa: E402

N_HIST, N_FUT = R.N_HIST, 86
DEFAULT_STEP, DEFAULT_BLOCK, DEFAULT_LAM = 5, 5, 0.1
log = RT.log


def run_name(a: argparse.Namespace) -> str:
    name = f"distemu_q{a.levels}_w{a.window}_{a.spec.replace('+', '-')}_hist{a.hist_start}"
    name += f"_d{a.doy_step}" if a.doy_step != DEFAULT_STEP else ""
    name += f"_b{a.block}" if a.block != DEFAULT_BLOCK else ""
    name += f"_lam{a.lam:g}" if a.lam != DEFAULT_LAM else ""
    name += "_txdir" if a.tx == "direct" else ""
    name += {"model": "", "pooled": "_refpool", "block": "_refblk"}[a.ref]
    name += f"_pmb{a.pr_min_blocks}" if a.pr_min_blocks > 0 else ""
    name += f"_pcap{a.pr_cap:g}" if a.pr_cap > 0 else ""
    return name + f"_gmtsm21_cal364_s{a.seed}"


# ------------------------------------------------------------------ worker (one chunk of land cells)
_W: dict = {}


def _model_vars(d: dict[str, np.ndarray], tx: str) -> dict[str, np.ndarray]:
    if tx == "dtr":
        return {"tas": d["tas"], "up": d["tasmax"] - d["tas"], "dn": d["tas"] - d["tasmin"]}
    return {"tas": d["tas"], "tasmax": d["tasmax"], "tasmin": d["tasmin"]}


def _cells(idx: np.ndarray) -> slice | np.ndarray:
    return slice(int(idx[0]), int(idx[-1]) + 1) if np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)) else idx


def _chunk_task(idx: np.ndarray) -> dict:
    t_start = time.time()
    st = _fit(idx)
    t_fit = time.time() - t_start
    out = _render(st)
    out.update(idx=idx, sec_fit=t_fit, sec_render=time.time() - t_start - t_fit)
    return out


def _fit(idx: np.ndarray) -> dict:
    """Fit the forced model for the cells `idx` and position the source days; returns the render state."""
    cs = _cells(idx)
    cfg, grid, lev = _W["cfg"], _W["grid"], _W["levels"]
    L = len(lev)
    ld = lambda f: np.asarray(np.load(_W["cache"] / f, mmap_mode="r")[..., cs], np.float32)  # noqa: E731
    hist = {v: ld(f"daily_hist_{v}.npy") for v in ALL_VARS}
    ssp = {s: {v: ld(f"daily_{s}_{v}.npy") for v in ALL_VARS} for s in _W["train"]}
    Z = {k: z[:, cs] for k, z in _W["Z"].items()}
    # training blocks: (source series, year indices into it, rows of the 251-y timeline)
    blocks = [("hist", b, b) for b in DE.make_blocks(0, N_HIST, cfg["block"])]
    blocks += [(s, b, b + N_HIST) for s in _W["train"] for b in DE.make_blocks(0, N_FUT, cfg["block"])]
    zkey = lambda src: _W["train"][0] if src == "hist" else src  # noqa: E731
    Zb = np.stack([Z[zkey(src)][u].mean(0) for src, _, u in blocks])            # (nb, C, p)
    Zt = Z[_W["target"]][N_HIST:]                                                # (86, C, p)
    ref = _W["ref_u"]
    Zr = Z[_W["train"][0]][ref]                                                  # (Nr, C, p)
    pen = np.r_[0.0, 1e-6, np.full(Zb.shape[2] - 1, cfg["lam"])]
    series = lambda src, v: hist[v] if src == "hist" else ssp[src][v]  # noqa: E731
    resid = {}

    def fit_values(get) -> tuple[np.ndarray, np.ndarray]:
        Y = np.concatenate([DE.value_stats(get(src), [yi], grid, lev) for src, yi, _ in blocks])
        coef = DE.wls_fit(Zb, Y, np.ones(Y.shape[:2] + Y.shape[3:], np.float32), pen)
        return coef, Y

    # ref=block: each source year's own centred block of years (same size as the training blocks), clipped to
    # the historical run -> the empirical reference has the same definition as the regression targets
    hb = cfg["block"] // 2
    own_blocks = [np.arange(max(0, u - hb), min(N_HIST, max(0, u - hb) + cfg["block"])) for u in ref]
    own_blocks = [b if len(b) == cfg["block"] else np.arange(N_HIST - cfg["block"], N_HIST) for b in own_blocks]

    def ref_q(coef: np.ndarray, pooled_src: np.ndarray, hist_full: np.ndarray, floor: float | None) -> np.ndarray:
        if cfg["ref"] == "block":
            q = DE.value_stats(hist_full, own_blocks, grid, lev)
        elif cfg["ref"] == "pooled":
            q = DE.value_stats(pooled_src, [np.arange(len(ref))], grid, lev)
            q = np.broadcast_to(q, (len(ref),) + q.shape[1:])
        else:
            q = np.sort(DE.wls_predict(coef, Zr), axis=2)
        return q if floor is None else np.maximum(q, floor)

    def day_positions(x: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = [np.empty(x.shape, np.uint8), np.empty(x.shape, np.float32), np.empty(x.shape, np.float32)]
        for y0 in range(0, len(x), 9):
            sl = slice(y0, y0 + 9)
            for o, r in zip(out, DE.positions(x[sl], grid.to_days(q[sl], axis=1))):
                o[sl] = r
        return tuple(out)

    # ---- temperatures
    temp = {}
    mv = {"hist": _model_vars(hist, cfg["tx"]), **{s: _model_vars(ssp[s], cfg["tx"]) for s in _W["train"]}}
    hist_mv = mv["hist"]
    for v in hist_mv:
        coef, Y = fit_values(lambda src, v=v: mv[src][v])
        resid[v] = (float(((DE.wls_predict(coef, Zb) - Y) ** 2).sum()), int(Y.size))
        floor = 0.0 if v in ("up", "dn") else None
        qt = np.sort(DE.wls_predict(coef, Zt), axis=2)
        qt = qt if floor is None else np.maximum(qt, floor)
        xr = hist_mv[v][ref]
        temp[v] = (DE.CentreGather(qt, grid), *day_positions(xr, ref_q(coef, xr, hist_mv[v], floor)))
    # ---- precipitation: wet fraction + wet-day intensity
    fr, cnt, qi = [], [], []
    for src, yi, _ in blocks:
        a, b, c = DE.wet_stats(series(src, "pr"), [yi], grid, lev)
        fr.append(a), cnt.append(b), qi.append(c)
    fr, cnt, qi = np.concatenate(fr), np.concatenate(cnt), np.concatenate(qi)
    coef_w = DE.wls_fit(Zb, fr[:, :, None, :], np.ones_like(fr), pen)
    resid["wetfrac"] = (float(((DE.wls_predict(coef_w, Zb)[:, :, 0] - fr) ** 2).sum()), int(fr.size))
    wts = np.where(cnt >= cfg["kmin"], cnt, 0).astype(np.float32)
    coef_i = DE.wls_fit(Zb, qi, wts, pen)
    few = (wts > 0).sum(0) < Zb.shape[2] + 3                                     # (K, C): too few wet blocks
    if cfg["pr_min_blocks"] > 0:
        # v2 guard: a forced intensity slope needs enough valid blocks AND enough of them in the SSP period; v1's
        # rule let 4-10 early-historical dry-season blocks (no Ghat spread) extrapolate to 1e5 mm/day
        is_ssp = np.array([src != "hist" for src, _, _ in blocks])
        few |= (wts > 0).sum(0) < cfg["pr_min_blocks"]
        few |= (wts[is_ssp] > 0).sum(0) < max(1, cfg["pr_min_blocks"] // 3)
    if few.any():   # slopes 0 -> target = reference intensity quantiles (identity mapping of wet amounts)
        wsum = np.maximum(wts.sum(0), 1e-9)
        mean = np.einsum("rkc,rklc->kcl", wts, np.where(wts[:, :, None] > 0, qi, 0.0)) / wsum[..., None]
        mean = np.where(wts.sum(0)[..., None] > 0, mean, DE.LN2)
        kk, cc = np.nonzero(few)
        coef_i[kk, cc] = 0.0
        coef_i[kk, cc, 0] = mean[kk, cc]
    ok = wts > 0
    pi = DE.wls_predict(coef_i, Zb)
    resid["intensity"] = (float(np.where(ok[:, :, None], (pi - qi) ** 2, 0.0).sum()), int(ok.sum() * L))
    wt_day = np.clip(DE.wls_predict(coef_w, Zt)[:, :, 0], 0.0, 1.0)
    wt_day = grid.to_days(wt_day, axis=1)                                        # (86, 365, C)
    qi_t = np.sort(DE.wls_predict(coef_i, Zt), axis=2)
    if cfg["pr_cap"] > 0:   # v2 guard: forced change of log intensity vs the source-period model within +-cap
        q_mid = np.sort(DE.wls_predict(coef_i, Zr.mean(0, keepdims=True)), axis=2)
        qi_t = q_mid + np.clip(qi_t - q_mid, -cfg["pr_cap"], cfg["pr_cap"])
    qi_t = np.maximum(qi_t, DE.LN2)
    gi = DE.CentreGather(qi_t, grid)
    xp = hist["pr"][ref]
    wet_src = xp >= 1.0
    if cfg["ref"] == "block":
        # wet fraction from the source year's own block; intensity pooled over all source years (a 5-y block can
        # hold a single wet day in a dry-season window, which would put it at the top level)
        wr = np.concatenate([DE.wet_stats(hist["pr"], [b], grid, lev)[0] for b in own_blocks])
        _, _, q_ref = DE.wet_stats(xp, [np.arange(len(ref))], grid, lev)
        q_ref = np.broadcast_to(q_ref, (len(ref),) + q_ref.shape[1:])
    elif cfg["ref"] == "pooled":
        f_ref, _, q_ref = DE.wet_stats(xp, [np.arange(len(ref))], grid, lev)
        wr = np.broadcast_to(f_ref, (len(ref),) + f_ref.shape[1:])
        q_ref = np.broadcast_to(q_ref, (len(ref),) + q_ref.shape[1:])
    else:
        wr = DE.wls_predict(coef_w, Zr)[:, :, 0]
        q_ref = np.sort(DE.wls_predict(coef_i, Zr), axis=2)
    wr = np.clip(grid.to_days(wr, axis=1), 0.0, 1.0)
    seg, frac, exc = day_positions(np.log1p(xp), np.maximum(q_ref, DE.LN2))
    u = (lev[seg] + frac * (lev[seg.astype(np.int64) + 1] - lev[seg])).astype(np.float32)
    v = DE.dry_rank(xp, MONTH_OF_DOY, np.random.default_rng([cfg["seed"], int(idx[0])]))
    p_full = np.where(wet_src, 1 - wr + wr * u, (1 - wr) * v).astype(np.float32)
    exc = np.where(wet_src, exc, 0.0).astype(np.float32)
    return {"idx": idx, "temp": temp, "wt_day": wt_day, "gi": gi, "xp": xp, "wet_src": wet_src, "p_full": p_full,
            "exc": exc, "resid": resid, "debug": {"wts": wts, "qi": qi, "coef_i": coef_i, "qi_t": qi_t, "q_ref": q_ref,
                                                  "few": few, "cnt": cnt}}


def _render(st: dict) -> dict:
    """Realization r maps source year ref[(r + t) % Nr] to target year t; indices per realization, summed."""
    cfg, lev, ref = _W["cfg"], _W["levels"], _W["ref_u"]
    temp, wt_day, gi, xp, wet_src, p_full, exc = (st[k] for k in ("temp", "wt_day", "gi", "xp", "wet_src", "p_full", "exc"))
    n = len(st["idx"])
    thr = {k: a[:, _cells(st["idx"])] for k, a in _W["thr"].items()}
    acc = {k: np.zeros((N_FUT, n)) for k in INDEX_ORDER}
    wet_acc = np.zeros((N_FUT, n))
    t = np.arange(N_FUT)
    for r in range(len(ref)):
        ys = (r + t) % len(ref)
        val = {v: g(sg[ys], fr_[ys]) + ex[ys] for v, (g, sg, fr_, ex) in temp.items()}
        tas = val["tas"]
        if cfg["tx"] == "dtr":
            tx, tn = tas + np.maximum(val["up"], 0.0), tas - np.maximum(val["dn"], 0.0)
        else:
            tx, tn = np.maximum(val["tasmax"], tas), np.minimum(val["tasmin"], tas)
        p = p_full[ys]
        wet_t = p > 1.0 - wt_day
        ut = np.clip((p - 1.0 + wt_day) / np.maximum(wt_day, 1e-6), 0.0, 1.0)
        sg, fq = DE.level_position(ut, lev)
        ylog = gi(sg, fq) + exc[ys]
        ws = wet_src[ys]
        pr = np.where(wet_t, np.maximum(np.expm1(ylog), 1.0), np.where(ws, 0.0, xp[ys])).astype(np.float32)
        fields = {"tas": tas, "tasmax": tx, "tasmin": tn, "pr": pr}
        for k, a in RT._indices(fields, thr).items():
            acc[k] += a
        wet_acc += (pr >= 1.0).mean(axis=1)
    return {"acc": acc, "wet": wet_acc, "resid": st["resid"], "n_real": len(ref)}


# ------------------------------------------------------------------ main
def recon_report(F: RT.Fold, target: str, land_pred: dict, wet: np.ndarray, truth: dict, ref_u: np.ndarray) -> dict:
    """ANALYSIS (target is a TRAINING SSP, in-sample): emulated vs true wet-day fraction and TXx climatology."""
    n = F.n_cells
    ld = lambda f: np.load(F.cache / f, mmap_mode="r")[..., :n]  # noqa: E731
    wet_true = (np.asarray(ld(f"daily_{target}_pr.npy")) >= 1.0).mean(axis=1)            # (86, n)
    wet_hist = (np.asarray(ld("daily_hist_pr.npy")[ref_u]) >= 1.0).mean(axis=(0, 1))       # (n,)
    tx_true = truth[target]["TXx"][:, F.land_idx]
    tx_hist = np.asarray(ld("daily_hist_tasmax.npy")[ref_u]).max(axis=1).mean(0)
    late = slice(N_FUT - 30, N_FUT)

    def cmp(emu: np.ndarray, tru: np.ndarray, base: np.ndarray) -> dict:
        de, dt = emu[late].mean(0) - base, tru[late].mean(0) - base
        return {"emu_mean": float(emu.mean()), "true_mean": float(tru.mean()),
                "clim_bias": float((emu.mean(0) - tru.mean(0)).mean()),
                "clim_rmse": float(np.sqrt(((emu.mean(0) - tru.mean(0)) ** 2).mean())),
                "late_change_emu": float(de.mean()), "late_change_true": float(dt.mean()),
                "late_change_corr": float(np.corrcoef(de, dt)[0, 1]),
                "late_change_rmse": float(np.sqrt(((de - dt) ** 2).mean()))}
    return {"target": target, "wetfrac": cmp(wet, wet_true, wet_hist), "TXx_K": cmp(land_pred["TXx"], tx_true, tx_hist),
            "note": "late = 2071-2100 minus the source years' mean; truth is ONE realization (its internal variability is in the rmse)"}


def setup(args: argparse.Namespace) -> tuple[RT.Fold, str, str, dict]:
    """Fold, run name, target key, truth; fills the worker globals _W."""
    RT.CAL364 = True
    RT.GMT_TARGET = "gsm"
    RT.GMT_TAG += "_gmtsm21"
    SH.parse_spec(args.spec)
    if not 1850 <= args.hist_start <= 2014:
        raise ValueError("--hist-start must be in 1850..2014")
    name = run_name(args)
    target = args.target or args.fold
    if args.target and (args.target == args.fold or args.target not in R.SSPS):
        raise ValueError("--target (analysis) must be one of the fold's TRAINING SSPs")
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, args.cache, args.full_cache, P, torch.device("cpu"), args.smoke)
    if target != args.fold and target not in F.train:
        raise AssertionError("target leak guard")
    X = RT.shift_X(F, args.spec)
    xm, xs = SH.standardization(np.stack([X[k][u] for k, u in TD.train_rows(F.train)]))
    Z = {k: ((x - xm) / xs).astype(np.float32) for k, x in X.items() if k in F.train or k == target}
    if "g2" in args.spec.split("+"):
        zr = np.stack([Z[k][u, 0] for k, u in TD.train_rows(F.train)])
        i_g2 = SH.parse_spec(args.spec).index("g2")
        r2 = np.corrcoef(zr[:, 0], zr[:, i_g2])[0, 1] ** 2
        log(f"  g2 vs g on training rows: R^2 {r2:.4f} (unique variance share {1 - r2:.4f}); lam {args.lam:g}")
    del X
    thr, truth = RT.load_truth_thr(F)
    ref_u = np.arange(args.hist_start - 1850, N_HIST)
    levels = DE.probit_levels(args.levels)
    grid = DE.DoyGrid.build(args.doy_step, args.window)
    cfg = {"block": args.block, "lam": args.lam, "tx": args.tx, "ref": args.ref, "kmin": args.kmin, "seed": args.seed,
           "pr_min_blocks": args.pr_min_blocks, "pr_cap": args.pr_cap}
    _W.update(cfg=cfg, grid=grid, levels=levels, cache=args.cache, train=F.train, target=target, Z=Z,
              ref_u=ref_u, thr=thr)
    return F, name, target, truth


def cmd_eval(args: argparse.Namespace) -> None:
    t0 = time.time()
    F, name, target, truth = setup(args)
    ref_u, levels, grid, cfg = _W["ref_u"], _W["levels"], _W["grid"], dict(_W["cfg"])
    if args.cell_stride > 1:
        out = (Path("outputs/smoke_runs/distemu_diag") / name
               / f"{args.fold}{f'_on_{target}' if args.target else ''}_stride{args.cell_stride}")
    elif args.target:
        root = Path("outputs/smoke_runs/distemu_recon") if args.smoke else Path("outputs/tformer/analysis/distemu_recon")
        out = root / name / f"{args.fold}_on_{target}"
    else:
        out = (Path("outputs/smoke_runs/distemu") if args.smoke else Path("outputs/tformer/runs")) / name / args.fold
    out.mkdir(parents=True, exist_ok=True)
    n = F.n_cells
    chunk = max(16, min(args.chunk, math.ceil(n / args.workers)))
    if args.cell_stride > 1:   # ANALYSIS: every k-th land cell (all regions), scored on those cells only
        sub = np.arange(0, n, args.cell_stride)
        chunk = max(16, min(args.chunk, math.ceil(len(sub) / args.workers)))
        tasks = [sub[i:i + chunk] for i in range(0, len(sub), chunk)]
    else:
        tasks = [np.arange(c0, min(c0 + chunk, n)) for c0 in range(0, n, chunk)]
    log(f"{name} {args.fold} -> target {target}: {n} cells, {len(tasks)} chunks of {chunk}, {len(ref_u)} realizations, "
        f"L={len(levels)} K={len(grid.centres)} train={F.train}")
    acc = {k: np.zeros((N_FUT, n)) for k in INDEX_ORDER}
    wet = np.zeros((N_FUT, n))
    resid: dict[str, list[float]] = {}
    with mp.get_context("fork").Pool(args.workers) as wp:
        for i, res in enumerate(wp.imap_unordered(_chunk_task, tasks)):
            sl = res["idx"]
            for k in INDEX_ORDER:
                acc[k][:, sl] = res["acc"][k] / res["n_real"]
            wet[:, sl] = res["wet"] / res["n_real"]
            for k, (ss, cnt) in res["resid"].items():
                a = resid.setdefault(k, [0.0, 0])
                a[0] += ss
                a[1] += cnt
            el = time.time() - t0
            log(f"  chunk {i + 1}/{len(tasks)} done: fit {res['sec_fit']:.0f}s render {res['sec_render']:.0f}s ({el:.0f}s, eta {el / (i + 1) * (len(tasks) - i - 1):.0f}s)")
    _W.clear()
    land_pred = {k: a.astype(np.float32) for k, a in acc.items()}
    info = {"distemu": {**cfg, "levels": args.levels, "window": args.window, "doy_step": args.doy_step,
                        "spec": args.spec, "hist_start": args.hist_start, "target": target},
            "n_real": len(ref_u),
            "fit_rmse_insample": {k: math.sqrt(s / max(c, 1)) for k, (s, c) in resid.items()},
            "wetfrac_mean_emu": float(wet.mean())}
    log(f"  in-sample block-quantile rmse: " + " ".join(f"{k}:{v:.4f}" for k, v in info["fit_rmse_insample"].items()))
    if args.cell_stride > 1:
        sub = np.concatenate(tasks)
        np.savez_compressed(out / "pred_land_subset.npz", idx=sub, **{k: v[:, sub] for k, v in land_pred.items()})
        (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
        log(f"  wrote {out} ({len(sub)} cells); score with scripts/distemu_diag.py")
        return
    if target != args.fold:
        rep = recon_report(F, target, land_pred, wet, truth, ref_u)
        info["recon"] = rep
        log(f"  RECON {target} wet-day fraction: {json.dumps(rep['wetfrac'])}")
        log(f"  RECON {target} TXx (K): {json.dumps(rep['TXx_K'])}")
        RT.score_and_save(types.SimpleNamespace(fold=target, land_idx=F.land_idx), out, land_pred, info, truth, t0)
        return
    RT.score_and_save(F, out, land_pred, info, truth, t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval"])
    ap.add_argument("--fold", choices=list(R.SSPS), required=True)
    ap.add_argument("--target", choices=list(R.SSPS), default=None,
                    help="ANALYSIS ONLY: render this TRAINING SSP instead of the held-out one (in-sample sanity check)")
    ap.add_argument("--smoke", action="store_true", help="300 cells, outputs/smoke_runs (plumbing; score not comparable)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="dry-day tie-breaks only")
    ap.add_argument("--levels", type=int, default=31, help="probit-spaced quantile levels 0.5 %% .. 99.5 %%")
    ap.add_argument("--window", type=int, default=15, help="doy window half-width (days)")
    ap.add_argument("--doy-step", type=int, default=DEFAULT_STEP, help="window-centre spacing (days, divides 365)")
    ap.add_argument("--block", type=int, default=DEFAULT_BLOCK, help="years pooled per training block")
    ap.add_argument("--spec", default="g+g2", help="forcing predictors (src/climx/shift.py codes, '+'-joined)")
    ap.add_argument("--lam", type=float, default=DEFAULT_LAM, help="ridge strength on the non-Ghat predictors")
    ap.add_argument("--hist-start", type=int, default=1961, help="source years hist-start..2014, one realization each")
    ap.add_argument("--tx", choices=["dtr", "direct"], default="dtr")
    ap.add_argument("--ref", choices=["model", "pooled", "block"], default="model",
                    help="reference distribution of a source day: the model at its year's forcing (v1), the pooled "
                         "source-period sample, or its own centred block of years (v2: same definition as the targets)")
    ap.add_argument("--kmin", type=int, default=10, help="min wet days for a block's intensity quantiles to count")
    ap.add_argument("--pr-min-blocks", type=int, default=0,
                    help="v2 intensity guard: min valid blocks (and //3 SSP blocks) for a forced slope; 0 = v1 rule")
    ap.add_argument("--pr-cap", type=float, default=0.0,
                    help="v2 intensity guard: max |forced change| of log1p intensity per level; 0 = off (v1)")
    ap.add_argument("--cell-stride", type=int, default=1,
                    help="ANALYSIS: run every k-th land cell only, write outputs/smoke_runs/distemu_diag (no score)")
    ap.add_argument("--chunk", type=int, default=128, help="land cells per worker task")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    cmd_eval(ap.parse_args())


if __name__ == "__main__":
    main()
