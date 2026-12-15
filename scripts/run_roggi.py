"""ROGII-style aside on ClimX (lite 12x18 grid): members -> shrinkage gate -> residual corrector -> drift trellis.

Validation: leave-one-scenario-out (LOSO) over ssp126/ssp370/ssp585, historical always in training.
Local proxy metric: lite-grid rnNSE (src/climx/metric.py). Test pass: SSP2-4.5 with all three SSPs.

Arms (rare-animal names, see experiments/roggi/JOURNAL.md):
  equal_mean  unweighted mean of the 5 members                    (baseline)
  vaquita     convex NNLS stack                                   (gate at lam=0)
  kakapo      shrinkage gate, lam=0.25, beta=2                    (ROGII gate)
  saola       kakapo + field-level residual corrector             (ROGII corrector 1 analogue)
  numbat      kakapo + donor drift trellis                        (ROGII corrector 2 analogue)
  aye-aye     kakapo + corrector + drift trellis                  (full ROGII chain)

Usage: uv run python scripts/run_roggi.py [--data data/lite] [--out outputs/roggi] [--workers 10]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import members as M  # noqa: E402
from climx.data import load_lite, monthly_means, to_year_grid  # noqa: E402
from climx.emulate import GmtEmulator, fit_patterns, running_mean  # noqa: E402
from climx.gate import (BETA, LAM, Gate, cell_nmse, convex_nnls, descriptors, mix)  # noqa: E402
from climx.indices import INDEX_ORDER, annual_indices, base_thresholds  # noqa: E402
from climx.metric import cell_nnse, cohort_mean, lite_mask, region_score  # noqa: E402
from climx.trellis import decode, emission_loglik  # noqa: E402

SSPS = ("ssp126", "ssp370", "ssp585")
TEST = "ssp245"
N_HIST = 165
ERR_EPS = 1e-3
C1_RIDGE = 10.0
SHAPE = (12, 18)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ data prep
def prepare(data_dir: Path) -> dict:
    sc, lat, lon = load_lite(data_dir)
    hist = sc["historical"]
    n_cells = SHAPE[0] * SHAPE[1]
    flat = lambda a: a.reshape(a.shape[0], -1)  # noqa: E731

    hist_daily = {v: flat(a) for v, a in hist.daily.items()}
    thr = base_thresholds(hist_daily, hist.day_year, hist.day_doy)
    hist_idx = annual_indices(hist_daily, hist.day_year, hist.day_doy, thr)
    g_pi = float(hist.gmt[:51].mean())  # 1850-1900 reference

    hist_grid = to_year_grid(hist)
    hist_mm = {v: a.reshape(N_HIST, 12, n_cells) for v, a in monthly_means(hist).items()}
    series, gsm, clim, gmt_raw, so2, forc, truth_idx, truth_mm = {}, {}, {}, {}, {}, {}, {}, {}
    so2_all = np.concatenate([flat(hist.local["SO2"])] + [flat(sc[s].local["SO2"]) for s in SSPS + (TEST,)])
    so2_mu, so2_sd = float(so2_all.mean()), float(so2_all.std())
    for s in SSPS + (TEST,):
        f = {k: np.concatenate([hist.forcing[k], sc[s].forcing[k]]) for k in hist.forcing}
        forc[s] = f
        so2[s] = (np.concatenate([flat(hist.local["SO2"]), flat(sc[s].local["SO2"])]) - so2_mu) / so2_sd
        if s == TEST:
            continue
        g = to_year_grid(sc[s])
        series[s] = {v: np.concatenate([hist_grid[v], g[v]]) for v in M.ALL_VARS}
        gmt_raw[s] = np.concatenate([hist.gmt, sc[s].gmt]) - g_pi
        gsm[s] = running_mean(gmt_raw[s], 21)
        mm = {v: np.concatenate([hist_mm[v], a.reshape(-1, 12, n_cells)]) for v, a in monthly_means(sc[s]).items()}
        clim[s] = {v: running_mean(a, 11).astype(np.float32) for v, a in mm.items()}
        truth_mm[s] = {v: a[N_HIST:] for v, a in mm.items()}
        d = {v: flat(a) for v, a in sc[s].daily.items()}
        truth_idx[s] = annual_indices(d, sc[s].day_year, sc[s].day_doy, thr)

    # label-free per-cell scales and statics (historical only)
    sigma = {k: np.maximum(hist_idx[k][-50:].std(axis=0), 1e-2) for k in INDEX_ORDER}
    ann = {v: hist_mm[v].mean(axis=1) for v in ("tas", "pr")}
    ann_sd = {v: np.maximum((ann[v] - running_mean(ann[v], 11)).std(axis=0), 1e-3) for v in ann}
    mask = lite_mask().ravel()
    lat_c = np.repeat(lat, SHAPE[1])
    static = np.column_stack([lat_c, np.abs(lat_c), ann["tas"][-30:].mean(0), ann["pr"][-30:].mean(0),
                              ann_sd["tas"], ann_sd["pr"], (mask >= 0).astype(float)])
    return dict(lat=lat, lon=lon, thr=thr, series=series, gsm=gsm, clim=clim, gmt_raw=gmt_raw, so2=so2,
                forc=forc, truth_idx=truth_idx, truth_mm=truth_mm, sigma=sigma, static=static,
                ann_sd=ann_sd, mask=mask, hist_gmt=hist.gmt - g_pi)


def fold_context(P: dict, target: str, train: list[str],
                 taus: tuple[float, ...] = (4.0, 100.0)) -> tuple[M.FoldContext, dict]:
    # taus = (fast, slow) two-box, or (fast, mid, slow) three-box
    if len(taus) not in (2, 3):
        raise ValueError(f"taus must have 2 or 3 entries, got {taus}")
    emu = GmtEmulator(fast=taus[0], slow=taus[-1], mid=taus[1] if len(taus) == 3 else None).fit(
        [(P["forc"][train[0]], P["gmt_raw"][train[0]], np.arange(251) < N_HIST)]
        + [(P["forc"][s], P["gmt_raw"][s], np.arange(251) >= N_HIST) for s in train])
    ghat = emu.predict(P["forc"][target])[N_HIST:]
    rows = [(train[0], slice(0, N_HIST))] + [(s, slice(N_HIST, 251)) for s in train]
    mm_rows = {v: [] for v in M.ALL_VARS}
    for s, sl in rows:
        for v in M.ALL_VARS:
            # fit on the 11-y smoothed monthly climatology: forced response, not weather
            mm_rows[v].append(P["clim"][s][v][sl])
    g_rows = [P["gsm"][s][sl] for s, sl in rows]
    a_rows = [P["so2"][s][sl] for s, sl in rows]
    pat_aer = {v: fit_patterns(mm_rows[v], g_rows, a_rows) for v in M.ALL_VARS}
    pat_gmt = {v: fit_patterns(mm_rows[v], g_rows, None) for v in M.ALL_VARS}
    order = sorted(train, key=lambda s: float(np.abs(P["gsm"][s][N_HIST:] - ghat).mean()))
    ctx = M.FoldContext(target, list(train), ghat, P["so2"][target][N_HIST:], P["gsm"], P["clim"],
                        pat_aer, pat_gmt, order, N_HIST)
    info = {"gmt_emulator_train_rmse": emu.train_rmse, "donor_order": order,
            "ghat_2100": float(ghat[-1])}
    if target in P["gmt_raw"]:
        info["gmt_emulator_heldout_rmse_vs_smoothed"] = float(
            np.sqrt(np.mean((ghat - P["gsm"][target][N_HIST:]) ** 2)))
    return ctx, info


# ------------------------------------------------------------------ rendering with cache
def run_member(pool, cache: Path, tag: str, specs: list[M.Spec], extra_add=None, extra_mult=None) -> dict:
    f = cache / f"{tag}.npz"
    if f.exists():
        z = np.load(f)
        return {"idx": {k: z[f"idx_{k}"] for k in INDEX_ORDER}, "mm": {v: z[f"mm_{v}"] for v in M.ALL_VARS}}
    outs = pool.map(M.realization_outputs, [(s, extra_add, extra_mult) for s in specs])
    idx = {k: np.mean([o[0][k] for o in outs], axis=0) for k in INDEX_ORDER}
    mm = {v: np.mean([o[1][v] for o in outs], axis=0) for v in M.ALL_VARS}
    np.savez_compressed(f, **{f"idx_{k}": a for k, a in idx.items()}, **{f"mm_{v}": a for v, a in mm.items()})
    return {"idx": idx, "mm": mm}


# ------------------------------------------------------------------ scoring
def score(pred: dict, truth: dict, lat: np.ndarray, hard: np.ndarray | None) -> dict:
    per_index, cell_maps = {}, []
    for k in INDEX_ORDER:
        nn, valid = cell_nnse(truth[k].reshape(-1, *SHAPE), pred[k].reshape(-1, *SHAPE))
        per_index[k] = region_score(nn, valid, lat)
        cell_maps.append(np.where(valid, nn, np.nan))
    cell_mean = np.nanmean(np.stack(cell_maps), axis=0)  # (12, 18) mean over indices
    out = {"score": float(np.mean(list(per_index.values()))), "per_index": per_index,
           "cell_mean": cell_mean}
    if hard is not None:
        land = lite_mask() >= 0
        valid = np.isfinite(cell_mean)
        cm = np.nan_to_num(cell_mean)
        out["hard"] = cohort_mean(cm, valid, lat, hard & land)
        out["typical"] = cohort_mean(cm, valid, lat, (~hard) & land)
    return out


# ------------------------------------------------------------------ corrector 1 (field-level residual)
def c1_design(ghat: np.ndarray, so2: np.ndarray) -> np.ndarray:
    """(T, C, 3): intercept, GMT, local SO2."""
    T, C = so2.shape
    return np.stack([np.ones((T, C)), np.repeat(ghat[:, None], C, 1), so2], axis=2)


def c1_fit(blocks: list[tuple[np.ndarray, dict]]) -> dict[str, np.ndarray]:
    """blocks: (design (T,C,3), residual var -> (T,12,C)). Per-cell, per-month ridge on the
    11-y smoothed residual. Returns var -> coef (3, 12, C)."""
    X = np.concatenate([b[0] for b in blocks])               # (N, C, 3)
    coefs = {}
    for v in M.ALL_VARS:
        R = np.concatenate([running_mean(b[1][v], 11) for b in blocks])   # (N, 12, C)
        C = X.shape[1]
        coef = np.empty((3, 12, C))
        reg = C1_RIDGE * np.diag([0.0, 1.0, 1.0])
        for c in range(C):
            Xc = X[:, c, :]
            coef[:, :, c] = np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ R[:, :, c])
        coefs[v] = coef
    return coefs


def c1_extras(coefs: dict, design: np.ndarray, mix_pr_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = {v: np.einsum("tcp,pmc->tmc", design, coefs[v]) for v in M.ALL_VARS}
    add = np.stack([pred[v] for v in M.TEMP_VARS]).astype(np.float32)
    mult = np.clip(1 + pred["pr"] / np.maximum(mix_pr_mm, M.PR_FLOOR), 0.5, 2.0).astype(np.float32)
    return add, mult


def mix_mm(outs: dict, W: np.ndarray, members: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {v: sum(W[None, None, :, i] * outs[m]["mm"][v] for i, m in enumerate(members))
            for v in M.ALL_VARS}


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lite"))
    ap.add_argument("--out", type=Path, default=Path("outputs/roggi"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--hard-cells", type=Path, default=Path("experiments/roggi/hard_cells.json"))
    args = ap.parse_args()
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    log("loading lite data")
    P = prepare(args.data)
    lat = P["lat"]
    mem = M.MEMBERS
    M.install_worker_state(P["series"], P["thr"], np.arange(2015, 2101))
    pool = mp.get_context("fork").Pool(args.workers)

    folds = list(SSPS) + [TEST]
    ctxs, infos, outs = {}, {}, {}
    for f in folds:
        train = [s for s in SSPS if s != f]
        ctxs[f], infos[f] = fold_context(P, f, train)
        log(f"{f}: train={train} donors={infos[f]['donor_order']} ghat2100={infos[f]['ghat_2100']:.2f}K "
            f"emu_rmse={infos[f]['gmt_emulator_train_rmse']:.3f}")
        specs = M.member_specs(ctxs[f])
        outs[f] = {}
        for m in mem:
            outs[f][m] = run_member(pool, cache, f"{f}_{m}_base", specs[m])
        log(f"{f}: members rendered")

    truth = P["truth_idx"]
    # -------- hard cohort: frozen from the pscale reference run
    if not args.hard_cells.exists():
        ref = np.nanmean([score(outs[f]["pscale"]["idx"], truth[f], lat, None)["cell_mean"] for f in SSPS], axis=0)
        land = lite_mask() >= 0
        vals = np.where(land, ref, np.inf)
        n_hard = int(round(0.1 * land.sum()))
        hard_flat = np.argsort(vals.ravel())[:n_hard]
        args.hard_cells.parent.mkdir(parents=True, exist_ok=True)
        args.hard_cells.write_text(json.dumps({"reference": "pscale member, LOSO mean cell nNSE over indices",
                                               "cells_flat": sorted(int(i) for i in hard_flat)}))
    hard = np.zeros(SHAPE[0] * SHAPE[1], bool)
    hard[json.loads(args.hard_cells.read_text())["cells_flat"]] = True
    hard = hard.reshape(SHAPE)

    results: dict = {"folds": {}, "info": infos, "constants": {"lam": LAM, "beta": BETA, "n_real": M.N_REAL}}

    def record(arm: str, f: str, pred: dict) -> None:
        if f == TEST:
            np.savez_compressed(args.out / f"test_{TEST}_lite_{arm}.npz", **pred)
            return
        s = score(pred, truth[f], lat, hard)
        results["folds"].setdefault(arm, {})[f] = {k: v for k, v in s.items() if k != "cell_mean"}
        results.setdefault("cell_mean", {}).setdefault(arm, {})[f] = s["cell_mean"].tolist()

    member_idx = {f: {m: outs[f][m]["idx"] for m in mem} for f in folds}
    for f in folds:
        for m in mem:
            record(f"member:{m}", f, member_idx[f][m])
        record("equal_mean", f, mix(member_idx[f], mem, np.full(len(mem), 1 / len(mem))))

    # -------- gate (cross-fold: regressors for fold f trained on the other CV folds)
    metric_cells = P["mask"] >= 0
    desc = {f: descriptors(member_idx[f], mem, P["sigma"], P["static"]) for f in folds}
    logerr = {f: np.column_stack([np.log(cell_nmse(member_idx[f][m], truth[f]) + ERR_EPS) for m in mem])
              for f in SSPS}
    W, gates = {}, {}
    for f in folds:
        others = [g for g in SSPS if g != f]
        rows = [g for g in others]
        cells_ok = {g: metric_cells & np.isfinite(logerr[g]).all(axis=1) for g in rows}
        w_star = convex_nnls([(member_idx[g], truth[g], P["sigma"], cells_ok[g]) for g in rows], mem)
        X = np.concatenate([desc[g][cells_ok[g]] for g in rows])
        y = np.concatenate([logerr[g][cells_ok[g]] for g in rows])
        gates[f] = Gate(mem).fit(X, y, w_star)
        W[f] = gates[f].weights(desc[f])
        record("vaquita", f, mix(member_idx[f], mem, w_star))
        record("kakapo", f, mix(member_idx[f], mem, W[f]))
        for lam in (0.5, 1.0):
            record(f"diag:gate_lam{lam}", f, mix(member_idx[f], mem, gates[f].weights(desc[f], lam=lam)))
        results.setdefault("w_star", {})[f] = dict(zip(mem, map(float, w_star)))
        results.setdefault("gate_train_rmse", {})[f] = dict(zip(mem, gates[f].train_rmse))
        if f in SSPS:
            e_hat = gates[f].predicted_log_error(desc[f])[metric_cells]
            e_true = logerr[f][metric_cells]
            ok = np.isfinite(e_true).all(axis=1)
            results.setdefault("gate_error_corr", {})[f] = {
                m: float(np.corrcoef(e_hat[ok, i], e_true[ok, i])[0, 1]) for i, m in enumerate(mem)}
    log("gate done")

    # -------- corrector 1: field-level residual on the kakapo mixture
    design = {f: c1_design(ctxs[f].ghat, ctxs[f].so2_target) for f in folds}
    mixmm = {f: mix_mm(outs[f], W[f], mem) for f in folds}
    resid = {f: {v: P["truth_mm"][f][v] - mixmm[f][v] for v in M.ALL_VARS} for f in SSPS}
    extras = {}
    for f in folds:
        coefs = c1_fit([(design[g], resid[g]) for g in SSPS if g != f])
        extras[f] = c1_extras(coefs, design[f], mixmm[f]["pr"])
    specs_all = {f: M.member_specs(ctxs[f]) for f in folds}
    outs_c1 = {f: {m: run_member(pool, cache, f"{f}_{m}_c1", specs_all[f][m], *extras[f]) for m in mem}
               for f in folds}
    for f in folds:
        record("saola", f, mix({m: outs_c1[f][m]["idx"] for m in mem}, mem, W[f]))
    log("corrector 1 done")

    # -------- corrector 2: drift trellis on the donor members
    trellis_info = {}
    for f in folds:
        ctx = ctxs[f]
        mu = M.pscale_means(ctx, with_aerosol=True)
        scale = np.concatenate([P["ann_sd"]["tas"], P["ann_sd"]["pr"]])
        expected = np.concatenate([mu["tas"].mean(1), mu["pr"].mean(1)], axis=1) / scale
        trel = {}
        for role, key in (("donor_a", ctx.donor_order[0]), ("donor_b", ctx.donor_order[1])):
            ref = np.concatenate([ctx.clim[key]["tas"].mean(1), ctx.clim[key]["pr"].mean(1)], axis=1) / scale
            d = decode(emission_loglik(expected, ref, M.matched_years(ctx, key)))
            trel[role] = d
            sp = M.donor_specs(ctx, key, center_shift=d["shift"])
            outs[f][f"{role}_drift"] = run_member(pool, cache, f"{f}_{role}_drift", sp)
            outs_c1[f][f"{role}_drift"] = run_member(pool, cache, f"{f}_{role}_c1drift", sp, *extras[f])
        trellis_info[f] = {r: {"gap": d["gap"], "omega": d["omega"],
                               "shift_mean": float(d["shift"].mean()), "shift_absmax": int(np.abs(d["shift"]).max()),
                               "posterior_mean": np.round(d["posterior_mean"], 2).tolist()}
                           for r, d in trel.items()}
        swap = lambda o: {m: o[f"{m}_drift"]["idx"] if m in ("donor_a", "donor_b") else o[m]["idx"] for m in mem}  # noqa: E731
        record("numbat", f, mix(swap(outs[f]), mem, W[f]))
        record("aye-aye", f, mix(swap(outs_c1[f]), mem, W[f]))
    results["trellis"] = trellis_info
    log("corrector 2 done")
    pool.close()

    # -------- summary
    summ = {}
    for arm, per in results["folds"].items():
        sc = [per[f]["score"] for f in SSPS]
        summ[arm] = {"mean": float(np.mean(sc)), "std": float(np.std(sc)), **{f: per[f]["score"] for f in SSPS},
                     "hard": float(np.mean([per[f]["hard"] for f in SSPS])),
                     "typical": float(np.mean([per[f]["typical"] for f in SSPS]))}
    results["summary"] = summ
    (args.out / "results.json").write_text(json.dumps(results, default=float))
    for arm, s in summ.items():
        log(f"{arm:24s} mean={s['mean']:.4f} ±{s['std']:.4f}  126={s['ssp126']:.4f} 370={s['ssp370']:.4f} "
            f"585={s['ssp585']:.4f}  hard={s['hard']:.4f} typical={s['typical']:.4f}")


if __name__ == "__main__":
    main()
