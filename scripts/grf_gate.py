"""G-01 gate (CPU, analysis): does the Green's-function forced-response engine (src/climx/greens.py) predict the
held-out scenario's forced monthly means better than idxfit v13?

Per LOSO fold (held-out ssp126 / ssp370 / ssp585; historical always in training), per variable (tas, tasmax, tasmin):
  target   the held-out run's 21-y centred running mean of its monthly means, 2015-2100 (the smooth21 oracle target;
           it still contains the run's own decadal internal variability, so no forcing-only model can reach 0)
  grf      greens.py engine; tau set, agent set, ridge lam and regional pooling chosen on the two inner tasks
           (fit historical + one training SSP, score the other training SSP's smooth21 target); held-out never used
  v13      v13's forced trajectory: monthly mean of clim0 + A . phi_target(amp) from the saved warp.pt (the mean the warp
           moves every donor to); checked against the measured ensemble mean of v9 (`--oracle` run) by `v13check`
  gmt      naive control: per-cell OLS of the monthly mean on Ghat (v13's emulated GMT, gmtsm21)
  insample ANALYSIS ONLY: the chosen grf config refitted with the held-out run included (a floor for this model class)
Metric: RMSE (K) over land cells (region-equal cos-lat weights, = the scorer's cell weights), months and years;
also on annual means. frac = 1 - MSE(engine) / MSE(v13).

Usage:
  uv run python scripts/grf_gate.py cache                  # monthly-mean cache outputs/grf/mm/ (once)
  uv run python scripts/grf_gate.py v13 [--check]          # v13 analytic trajectories -> outputs/grf/v13/
  uv run python scripts/grf_gate.py gate [--tag T] [--grid small|full]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import greens as GR  # noqa: E402

SSPS = ("ssp126", "ssp370", "ssp585")
TVARS = ("tas", "tasmax", "tasmin")
CACHE = Path("outputs/tformer/cache")
FULL = Path("data/full_cache")
OUT = Path("outputs/grf")
V13 = Path("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2"
           "_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0")
V9_ORACLE = Path("outputs/idxfit/oracle/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_pen10_n243_gmtsm21"
                 "_cal364_s0_ORACLEsm21")
SPEC = "g+g2+gslow+co2+gaer+aer"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ data
def mm_path(seg: str, v: str) -> Path:
    return OUT / "mm" / f"mm_{seg}_{v}.npy"


def build_cache(vars_: tuple[str, ...]) -> None:
    import torch
    from climx import idxfit as IX
    (OUT / "mm").mkdir(parents=True, exist_ok=True)
    for seg in ("hist",) + SSPS:
        for v in vars_:
            p = mm_path(seg, v)
            if p.exists():
                continue
            src = np.load(CACHE / f"daily_{seg}_{v}.npy", mmap_mode="r")
            parts = [IX.monthly_mean(torch.as_tensor(np.asarray(src[c:c + 16]))).numpy() for c in range(0, src.shape[0], 16)]
            np.save(p, np.concatenate(parts).astype(np.float32))
            log(f"  cached {p}")


def load_mm(seg: str, v: str) -> np.ndarray:
    return np.load(mm_path(seg, v))


def cells() -> tuple[np.ndarray, np.ndarray]:
    z = np.load(CACHE / "cells.npz")
    region = z["region"].astype(np.int64)
    w = np.zeros(len(region))
    for r in np.unique(region):
        m = region == r
        w[m] = z["coslat"][m] / z["coslat"][m].sum()
    return w / w.sum(), np.unique(region, return_inverse=True)[1]


def series(seg_list: list[str], v: str) -> np.ndarray:
    """Fit rows: historical (165) + each SSP's 2015-2100 (86), (N, 12, C)."""
    return np.concatenate([load_mm("hist", v)] + [load_mm(s, v) for s in seg_list])


def target(key: str, v: str) -> np.ndarray:
    return GR.smooth_target(load_mm("hist", v), load_mm(key, v), 10)


def rmse(pred: np.ndarray, tgt: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(86, 12, C) -> (monthly RMSE, annual-mean RMSE), cell-weighted."""
    e = pred - tgt
    mon = float(np.sqrt(((e ** 2).mean((0, 1)) * w).sum()))
    ann = float(np.sqrt(((e.mean(1) ** 2).mean(0) * w).sum()))
    return mon, ann


# ------------------------------------------------------------------ v13 analytic trajectory
def v13_traj(fold: str, run: Path, amp_file: str = "amp_ms.json") -> dict[str, np.ndarray]:
    """(86, 12, C) per temperature variable: monthly mean of clim0 + (A + Ar[group]) . phi_target(amp)."""
    import torch
    import run_roggi as R
    import run_tformer as RT
    from climx import idxfit as IX
    from climx import tformer_data as TD
    RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"   # as run_idxfit.main
    global _P
    if "_P" not in globals():
        _P = R.prepare(Path("data/lite"))
    F = RT.Fold(fold, CACHE, FULL, _P, torch.device("cpu"), False)
    raw = RT.shift_X(F, SPEC)
    rows = TD.train_rows(F.train)
    xr = np.stack([raw[k][u] for k, u in rows])
    mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
    phi = (raw[fold][GR.N_HIST:] - mu) / sd                                  # (86, C, K)
    amp = json.loads((run / fold / amp_file).read_text())["amp"]
    mid = phi[:66].mean(0, keepdims=True)
    phi = mid + amp * (phi - mid)
    W = torch.load(run / fold / "warp.pt", map_location="cpu")
    A = (W["A"] + W["Ar"][:, :, W["group"]]).numpy().astype(np.float64)    # (3, 12, C, K)
    # level: the bank's mean monthly residual (bank = historical 1950-2014 + training SSPs, as build_ctx with
    # --bank-start 1950). clim0 itself is a 31-day circular smooth whose monthly means miss the seasonal curvature;
    # the warp keeps that part in each donor's anomaly, so the ensemble mean sits at the bank-mean residual level.
    b0 = 1950 - 1850
    bank_rows = [(F.train[0], u) for u in range(b0, GR.N_HIST)] + [(s, u) for s in F.train for u in range(GR.N_HIST, GR.N_ALL)]
    phi_b = np.stack([(raw[k][u] - mu) / sd for k, u in bank_rows])          # (Nb, C, K)
    out = {}
    for i, v in enumerate(IX.TEMP_VARS):
        mm_b = np.concatenate([load_mm("hist", v)[b0:]] + [load_mm(s, v) for s in F.train]).astype(np.float64)
        lev = (mm_b - np.einsum("mck,yck->ymc", A[i], phi_b)).mean(0)        # (12, C)
        out[v] = lev[None] + np.einsum("mck,yck->ymc", A[i], phi)
        out[v + "_clim0"] = IX.monthly_mean(W["clim0"][i:i + 1]).numpy().astype(np.float64)[0][None] + np.einsum("mck,yck->ymc", A[i], phi)
    out["_ghat"] = F.ghat
    out["_amp"] = amp
    return out


def cmd_v13(check: bool) -> None:
    (OUT / "v13").mkdir(parents=True, exist_ok=True)
    w, _ = cells()
    for fold in SSPS:
        tr = v13_traj(fold, V13)
        np.savez(OUT / "v13" / f"{fold}.npz", **{v: tr[v].astype(np.float32) for v in TVARS},
                 ghat=np.concatenate([tr["_ghat"][k][None] for k in SSPS]), keys=np.array(SSPS), amp=tr["_amp"])
        msg = ", ".join(f"{v} {rmse(tr[v], target(fold, v), w)[0]:.4f}" for v in TVARS)
        log(f"v13 {fold} amp {tr['_amp']:.3f}: RMSE vs smooth21 {msg}")
        if check:
            # v9: analytic trajectory vs the ensemble's measured monthly means (= smoothed truth - oracle_correction)
            t9 = v13_traj(fold, V9_ORACLE)
            oc = np.load(V9_ORACLE / fold / "oracle_correction.npz")
            for v in TVARS:
                tg = target(fold, v)
                ens = tg - oc[v].astype(np.float64)
                log(f"  v9 check {fold} {v}: RMSE analytic-vs-ensemble {rmse(t9[v], ens, w)[0]:.4f} (clim0 level "
                    f"{rmse(t9[v + '_clim0'], ens, w)[0]:.4f}); vs smooth21: ensemble {rmse(ens, tg, w)[0]:.4f}, analytic "
                    f"{rmse(t9[v], tg, w)[0]:.4f} (clim0 level {rmse(t9[v + '_clim0'], tg, w)[0]:.4f})")


# ------------------------------------------------------------------ engine
GRIDS = {
    "small": dict(taus=[(1, 4, 30, 200), (1, 8, 60), (2, 20, 200), (1, 4, 30)],
                  agents=[("ghg", "so2"), ("co2", "nonco2", "so2"), ("ghg", "so2e0", "so2e1", "so2e2"),
                          ("ghg", "so2e0", "so2e1", "so2e2", "bc", "om")],
                  lam=[0.001, 0.01, 0.1, 1.0], pool=[0.0, 0.1, 1.0]),
    "full": dict(taus=[(1, 4, 30, 200), (1, 8, 60), (2, 20, 200), (1, 4, 30), (1, 4, 15, 60, 200), (4, 100), (1, 30)],
                 agents=[("ghg", "so2"), ("co2", "nonco2", "so2"), ("ghg", "so2", "bc", "om"),
                         ("ghg", "so2e0", "so2e1", "so2e2"), ("co2", "nonco2", "so2e0", "so2e1", "so2e2"),
                         ("ghg", "so2e0", "so2e1", "so2e2", "bc", "om"), ("ghg", "so2e0", "so2e1", "so2e2", "so2e3", "so2e4")],
                 lam=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], pool=[0.0, 0.03, 0.1, 0.3, 1.0, 3.0]),
}


def rows_x(agents: dict[str, dict[str, np.ndarray]], segs: list[str], names, taus) -> np.ndarray:
    d = {k: GR.design(agents[k], list(names), taus) for k in segs}
    return np.concatenate([d[segs[0]][:GR.N_HIST]] + [d[s][GR.N_HIST:] for s in segs])


def engine_predict(agents, fit_segs: list[str], pred_key: str, y: np.ndarray, names, taus, lam, pool, group, w_col):
    """Fit on historical + fit_segs rows (y: (N, 12*C)), predict pred_key 2015-2100 -> (86, 12*C)."""
    x = rows_x(agents, fit_segs, names, taus)
    m = GR.fit_ridge(x, y, lam, pool, group, w_col)
    return m.predict(GR.design(agents[pred_key], list(names), taus)[GR.N_HIST:])


GRIDS_V3 = {
    "small": dict(taus=[(2, 1000), (1, 4, 30, 200), (2, 20, 200), (4, 100), (1, 8, 60)],
                  agents=[("ghg", "so2"), ("co2", "nonco2", "so2")], lam1=[0.0],
                  mode=["agents", "sum"], lam=[0.0, 0.01, 0.1], pool=[0.0, 0.3, 1.0, 3.0]),
    # v3b: stage 1 restricted to Ghat's own two-agent structure (GHG incl. halocarbons, SO2), unpenalized
    "ghg2": dict(taus=[(2, 1000), (1, 4, 30, 200), (2, 20, 200), (4, 100)], agents=[("ghg", "so2")], lam1=[0.0],
                 mode=["agents", "sum"], lam=[0.0, 0.003, 0.01, 0.03, 0.1], pool=[0.0, 0.3, 1.0, 3.0]),
}


def load_gsm() -> dict[str, np.ndarray]:
    """21-y smoothed annual GMT of each run (1850-2100), as v13's Ghat emulator target (run_roggi.prepare)."""
    import run_roggi as R
    P = R.prepare(Path("data/lite"))
    return {k: np.asarray(P["gsm"][k], np.float64) for k in SSPS}


def v3_predict(agents, gsm, fit_segs, pred_key, y, taus, names, lam1, mode, lam, pool, group, w_col):
    comp = GR.gmt_components({k: agents[k] for k in set(fit_segs) | {pred_key}}, fit_segs, gsm, list(names), taus, lam1)
    x = np.concatenate([GR.cell_design(comp[fit_segs[0]][:GR.N_HIST], mode)]
                       + [GR.cell_design(comp[s][GR.N_HIST:], mode) for s in fit_segs])
    m = GR.fit_ridge(x, y, lam, pool, group, w_col)
    return m.predict(GR.cell_design(comp[pred_key][GR.N_HIST:], mode))


def cmd_gate(tag: str, grid_name: str, vars_: tuple[str, ...], engine: str = "v1") -> None:
    if engine == "v3":
        return cmd_gate_v3(tag, grid_name, vars_)
    w, region = cells()
    n_c = len(w)
    group = (np.arange(12)[:, None] * (region.max() + 1) + region[None]).ravel()      # (month, region) per column
    w_col = np.tile(w, 12)
    grid = GRIDS[grid_name]
    max_eof = 5
    res = {"tag": tag, "grid": grid_name, "folds": {}}
    for fold in SSPS:
        train = [s for s in SSPS if s != fold]
        basis = GR.fold_basis(FULL, train, max_eof)
        agents = {k: GR.agent_series(FULL, k, basis) for k in SSPS}
        v13 = np.load(OUT / "v13" / f"{fold}.npz")
        ghat = {k: v13["ghat"][i] for i, k in enumerate(v13["keys"])}
        fres = res["folds"][fold] = {}
        for v in vars_:
            t0 = time.time()
            ymm = {s: load_mm(s, v).reshape(-1, 12 * n_c).astype(np.float64) for s in ("hist",) + SSPS}
            tgt = {s: target(s, v) for s in SSPS}

            def ys(segs):
                return np.concatenate([ymm["hist"]] + [ymm[s] for s in segs])

            # inner selection: fit hist + one training SSP, score the other's smooth21 target
            scores = []
            y_inner = {s: ys([s]) for s in train}
            for taus, names, lam, pool in itertools.product(grid["taus"], grid["agents"], grid["lam"], grid["pool"]):
                mse = []
                for a, b in ((train[0], train[1]), (train[1], train[0])):
                    p = engine_predict(agents, [a], b, y_inner[a], names, taus, lam, pool, group, w_col)
                    mse.append(rmse(p.reshape(86, 12, n_c), tgt[b], w)[0] ** 2)
                scores.append((float(np.mean(mse)), taus, names, lam, pool, mse))
            scores.sort(key=lambda r: r[0])
            best = scores[0]
            _, taus, names, lam, pool, _ = best
            # final fit on historical + both training SSPs
            pred = engine_predict(agents, train, fold, ys(train), names, taus, lam, pool, group, w_col).reshape(86, 12, n_c)
            # analysis-only floor: the same config with the held-out run in the fit
            pin = engine_predict(agents, list(SSPS), fold, ys(list(SSPS)), names, taus, lam, pool, group, w_col).reshape(86, 12, n_c)
            # naive control: per-cell OLS on Ghat
            xg = np.concatenate([ghat[train[0]][:GR.N_HIST]] + [ghat[s][GR.N_HIST:] for s in train])[:, None]
            mg = GR.fit_ridge(xg, ys(train), 0.0)
            pg = mg.predict(ghat[fold][GR.N_HIST:, None]).reshape(86, 12, n_c)
            pv = v13[v].astype(np.float64)
            tg = tgt[fold]
            r = {"grf": rmse(pred, tg, w), "v13": rmse(pv, tg, w), "gmt": rmse(pg, tg, w), "insample": rmse(pin, tg, w)}
            frac = {k: 1 - r[k][0] ** 2 / r["v13"][0] ** 2 for k in ("grf", "gmt", "insample")}
            frac_ann = {k: 1 - r[k][1] ** 2 / r["v13"][1] ** 2 for k in ("grf", "gmt", "insample")}
            fres[v] = {"rmse_mon": {k: x[0] for k, x in r.items()}, "rmse_ann": {k: x[1] for k, x in r.items()},
                       "frac_v13_removed_mon": frac, "frac_v13_removed_ann": frac_ann,
                       "chosen": {"taus": list(taus), "agents": list(names), "lam": lam, "pool": pool,
                                  "inner_mse": best[5]},
                       "inner_top5": [{"mse": s[0], "taus": list(s[1]), "agents": list(s[2]), "lam": s[3], "pool": s[4]}
                                      for s in scores[:5]]}
            np.save(OUT / f"pred_{tag}_{fold}_{v}.npy", pred.astype(np.float32))
            log(f"{fold} {v}: RMSE mon grf {r['grf'][0]:.4f} v13 {r['v13'][0]:.4f} gmt {r['gmt'][0]:.4f} insample "
                f"{r['insample'][0]:.4f} | ann {r['grf'][1]:.4f} / {r['v13'][1]:.4f} / {r['gmt'][1]:.4f} / {r['insample'][1]:.4f}"
                f" | frac removed {frac['grf']:+.3f} | chosen taus {taus} {names} lam {lam} pool {pool} ({time.time() - t0:.0f}s)")
    (OUT / f"gate_{tag}.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT / f'gate_{tag}.json'}")


def cmd_gate_v3(tag: str, grid_name: str, vars_: tuple[str, ...]) -> None:
    """v3: GRF fitted to GMT (stage 1), per-cell x month loadings on its agent components (stage 2); every knob
    chosen on the two inner tasks."""
    w, region = cells()
    n_c = len(w)
    group = (np.arange(12)[:, None] * (region.max() + 1) + region[None]).ravel()
    w_col = np.tile(w, 12)
    grid = GRIDS_V3[grid_name]
    gsm = load_gsm()
    agents = {k: GR.agent_series(FULL, k, None) for k in SSPS}
    res = {"tag": tag, "engine": "v3", "grid": grid_name, "folds": {}}
    for fold in SSPS:
        train = [s for s in SSPS if s != fold]
        v13 = np.load(OUT / "v13" / f"{fold}.npz")
        ghat = {k: v13["ghat"][i] for i, k in enumerate(v13["keys"])}
        fres = res["folds"][fold] = {}
        for v in vars_:
            t0 = time.time()
            ymm = {s: load_mm(s, v).reshape(-1, 12 * n_c).astype(np.float64) for s in ("hist",) + SSPS}
            tgt = {s: target(s, v) for s in SSPS}
            ys = lambda segs: np.concatenate([ymm["hist"]] + [ymm[s] for s in segs])  # noqa: E731
            scores = []
            for taus, names, lam1, mode, lam, pool in itertools.product(grid["taus"], grid["agents"], grid["lam1"],
                                                                        grid["mode"], grid["lam"], grid["pool"]):
                mse = [rmse(v3_predict(agents, gsm, [a], b, ys([a]), taus, names, lam1, mode, lam, pool, group, w_col)
                            .reshape(86, 12, n_c), tgt[b], w)[0] ** 2
                       for a, b in ((train[0], train[1]), (train[1], train[0]))]
                scores.append((float(np.mean(mse)), taus, names, lam1, mode, lam, pool, mse))
            scores.sort(key=lambda r: r[0])
            best = scores[0]
            cfg = best[1:7]
            pred = v3_predict(agents, gsm, train, fold, ys(train), *cfg, group, w_col).reshape(86, 12, n_c)
            pin = v3_predict(agents, gsm, list(SSPS), fold, ys(list(SSPS)), *cfg, group, w_col).reshape(86, 12, n_c)
            xg = np.concatenate([ghat[train[0]][:GR.N_HIST]] + [ghat[s][GR.N_HIST:] for s in train])[:, None]
            pg = GR.fit_ridge(xg, ys(train), 0.0).predict(ghat[fold][GR.N_HIST:, None]).reshape(86, 12, n_c)
            pv = v13[v].astype(np.float64)
            tg = tgt[fold]
            r = {"grf": rmse(pred, tg, w), "v13": rmse(pv, tg, w), "gmt": rmse(pg, tg, w), "insample": rmse(pin, tg, w)}
            frac = {k: 1 - r[k][0] ** 2 / r["v13"][0] ** 2 for k in ("grf", "gmt", "insample")}
            frac_ann = {k: 1 - r[k][1] ** 2 / r["v13"][1] ** 2 for k in ("grf", "gmt", "insample")}
            fres[v] = {"rmse_mon": {k: x[0] for k, x in r.items()}, "rmse_ann": {k: x[1] for k, x in r.items()},
                       "frac_v13_removed_mon": frac, "frac_v13_removed_ann": frac_ann,
                       "chosen": {"taus": list(cfg[0]), "agents": list(cfg[1]), "lam1": cfg[2], "mode": cfg[3],
                                  "lam": cfg[4], "pool": cfg[5], "inner_mse": best[7]},
                       "inner_top5": [{"mse": q[0], "cfg": [list(q[1]), list(q[2])] + list(q[3:7])} for q in scores[:5]]}
            np.save(OUT / f"pred_{tag}_{fold}_{v}.npy", pred.astype(np.float32))
            log(f"{fold} {v}: RMSE mon grf {r['grf'][0]:.4f} v13 {r['v13'][0]:.4f} gmt {r['gmt'][0]:.4f} insample "
                f"{r['insample'][0]:.4f} | ann {r['grf'][1]:.4f} / {r['v13'][1]:.4f} / {r['gmt'][1]:.4f} / {r['insample'][1]:.4f}"
                f" | frac removed {frac['grf']:+.3f} | chosen {cfg} ({time.time() - t0:.0f}s)")
    (OUT / f"gate_{tag}.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT / f'gate_{tag}.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "v13", "gate"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--grid", default="small", choices=sorted(set(GRIDS) | set(GRIDS_V3)))
    ap.add_argument("--vars", default="tas,tasmax,tasmin")
    ap.add_argument("--engine", default="v1", choices=["v1", "v3"])
    a = ap.parse_args()
    vars_ = tuple(a.vars.split(","))
    if a.cmd == "cache":
        build_cache(TVARS + ("pr",))
    elif a.cmd == "v13":
        cmd_v13(a.check)
    else:
        cmd_gate(a.tag, a.grid, vars_, a.engine)


if __name__ == "__main__":
    main()
