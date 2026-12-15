"""Fit the mvx cloud (layer 4) on one fold's training rows and write smoke-scale diagnostics.

Outputs (outputs/mvx/):
  cloud_params_<fold>_<window>.npz       fitted CloudParams (and the no-flow ablation, *_noflow.npz)
  cloud_fields_<fold>.npz                u, v (grid units, deg/day, m/s), g, sigma for a winter (doy 14) and a summer
                                         (doy 195) window — for drawing the learned arrows
  cloud_diag_<fold>_<window>.json        flow at probe cells, g/sigma distributions, one-step skill (train and
                                         held-out fold, cloud vs no-flow), simulated-vs-real persistence / blob stats
Scores are the stand-in anomaly scores (mvx_cloud.anomaly_scores) — layer 1 is not used here.

Usage: uv run python scripts/mvx_cloud_diag.py --fold ssp126 [--window fw15] [--year-stride 4] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import mvx_cloud as MC  # noqa: E402

SSPS = ("ssp126", "ssp370", "ssp585")
PROBES = [  # name, lat, lon (deg E)
    ("N_Atlantic_45N_40W", 45.0, 320.0), ("N_Pacific_40N_170E", 40.0, 170.0), ("Europe_50N_10E", 50.0, 10.0),
    ("US_Midwest_40N_90W", 40.0, 270.0), ("S_Ocean_50S_0E", -50.0, 0.0), ("S_Indian_45S_80E", -45.0, 80.0),
    ("Trop_Pacific_10N_160W", 10.0, 200.0), ("Sahel_15N_0E", 15.0, 0.0),
]
DOY_WINTER, DOY_SUMMER = 14, 195


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def probe_cell(lat: float, lon: float) -> int:
    r = int(round((lat + 90) / MC.DLAT_DEG))
    return r * MC.N_COLS + int(round(lon / MC.DLON_DEG)) % MC.N_COLS


def one_step_r2(params: MC.CloudParams, series: list[np.ndarray], var: str, mask: np.ndarray) -> float:
    """1 - SSE/SST of the cloud expert mean for z_{t+1}, pooled over pairs and the masked cells."""
    sse = sst = 0.0
    for z in series:
        ok = MC._pair_ok(z)
        for d in range(MC.N_PAIR):
            m = ok[:, d]
            mean, _ = params_expert(params, z[m, d], var, d)
            y = z[m, d + 1]
            sse += float(((y - mean)[:, mask] ** 2).sum())
            sst += float((y[:, mask] ** 2).sum())
    return 1.0 - sse / sst


def params_expert(params: MC.CloudParams, z: np.ndarray, var: str, doy: int):
    return MC.expert({var: z}, params, doy)[var]


def run_lengths(x: np.ndarray) -> np.ndarray:
    """x (T, N) bool -> lengths of all True runs (pooled over cells)."""
    pad = np.zeros((1, x.shape[1]), bool)
    d = np.diff(np.concatenate([pad, x, pad]).astype(np.int8), axis=0)
    starts, ends = np.nonzero(d.T == 1), np.nonzero(d.T == -1)
    return ends[1] - starts[1]


def blob_stats(z: np.ndarray, area: np.ndarray, thr: float = 1.0, min_cells: int = 5) -> dict:
    """z (T, N) one 365-day sequence -> blob area (1e6 km2) and overlap-tracked lifetime (days) of z > thr."""
    T = z.shape[0]
    labs, nl = [], []
    st = np.ones((3, 3), bool)
    for t in range(T):
        lab, n = ndimage.label((z[t] > thr).reshape(MC.N_ROWS, MC.N_COLS), structure=st)
        lab = lab.ravel()
        sizes = np.bincount(lab, minlength=n + 1)
        small = sizes < min_cells
        small[0] = True
        lab = np.where(small[lab], 0, lab)
        labs.append(lab); nl.append(n)
    areas = []
    life = [None] * T
    has_pred = [np.zeros(n + 1, bool) for n in nl]
    for t in range(T - 1, -1, -1):
        lab = labs[t]
        a = np.bincount(lab, area, minlength=nl[t] + 1)
        cnt = np.bincount(lab, minlength=nl[t] + 1)
        valid = (cnt > 0); valid[0] = False
        areas.extend(a[valid].tolist())
        lt = np.zeros(nl[t] + 1)
        lt[valid] = 1
        if t + 1 < T:
            both = (lab > 0) & (labs[t + 1] > 0)
            if both.any():
                pairs = np.unique(lab[both].astype(np.int64) * 100000 + labs[t + 1][both])
                src, dst = pairs // 100000, pairs % 100000
                has_pred[t + 1][dst] = True
                np.maximum.at(lt, src, 1 + life[t + 1][dst])
        life[t] = lt
    starts = []
    for t in range(T):
        cnt = np.bincount(labs[t], minlength=nl[t] + 1)
        valid = cnt > 0; valid[0] = False
        sel = valid & ~has_pred[t]
        if t > 0:
            starts.extend(life[t][sel].tolist())
    starts = np.array(starts) if starts else np.array([np.nan])
    return {"area_mean": float(np.mean(areas)) if areas else float("nan"), "n_blobs_per_day": len(areas) / T,
            "life_mean": float(np.mean(starts)), "life_p90": float(np.percentile(starts, 90)),
            "life_ge5_frac": float(np.mean(starts >= 5))}


def seq_stats(seqs: list[np.ndarray], land: np.ndarray, area: np.ndarray) -> dict:
    """seqs: list of (365, N) score sequences -> persistence / variance / spell / blob statistics."""
    out: dict = {}
    for lag in (1, 2, 5):
        num = sum((s[lag:] * s[:-lag]).sum(0) for s in seqs)
        den = np.sqrt(sum((s[lag:] ** 2).sum(0) for s in seqs) * sum((s[:-lag] ** 2).sum(0) for s in seqs))
        ac = num / den
        out[f"ac{lag}_land"], out[f"ac{lag}_ocean"] = float(ac[land].mean()), float(ac[~land].mean())
        if lag == 1:
            out["_ac1_map"] = ac
    var = sum((s ** 2).sum(0) for s in seqs) / sum(s.shape[0] for s in seqs)
    out["var_land"], out["var_ocean"] = float(var[land].mean()), float(var[~land].mean())
    for nm, m in (("land", land), ("ocean", ~land)):
        rl = np.concatenate([run_lengths(s[:, m] > 1.0) for s in seqs])
        out[f"spell_gt1_mean_{nm}"] = float(rl.mean())
        out[f"spell_gt1_p90_{nm}"] = float(np.percentile(rl, 90))
    zz = np.stack(seqs).reshape(-1, MC.N_ROWS, MC.N_COLS)
    e = (zz * np.roll(zz, -1, axis=-1)).mean() / (zz ** 2).mean()
    nrt = (zz[:, 1:] * zz[:, :-1]).mean() / (zz ** 2).mean()
    out["spatial_corr_east"], out["spatial_corr_north"] = float(e), float(nrt)
    bl = [blob_stats(s, area) for s in seqs]
    out["blob"] = {k: float(np.nanmean([b[k] for b in bl])) for k in bl[0]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="ssp126", choices=SSPS)
    ap.add_argument("--cache", type=Path, default=Path("outputs/mvx/cache_full"))
    ap.add_argument("--out", type=Path, default=Path("outputs/mvx"))
    ap.add_argument("--window", default="fw15")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--year-stride", type=int, default=4)
    ap.add_argument("--vars", nargs="+", default=list(MC.SCORE_VARS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sim-real", type=int, default=4)
    ap.add_argument("--sim-years", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-local", action="store_true", help="pure advective form (no h * z_t(x) term)")
    args = ap.parse_args()
    tag = f"{args.fold}_{args.window}" + ("_pure" if args.no_local else "")
    t0 = time.time()
    train = ["hist"] + [s for s in SSPS if s != args.fold]
    n_years = {"hist": 165} | {s: 86 for s in SSPS}
    keys = {k: np.arange(0, n_years[k], args.year_stride) for k in train + [args.fold]}
    cells = np.load(args.cache / "cells.npz")
    land, region = cells["land"], cells["region"]
    area = cells["coslat"] * (111.195 * MC.DLAT_DEG) * (111.195 * MC.DLON_DEG) / 1e6  # 1e6 km2 per cell

    scores, smeta = MC.anomaly_scores(args.cache, keys, train, tuple(args.vars))
    log(f"scores ready ({time.time() - t0:.0f}s): " + ", ".join(f"{k}:{len(v)}y" for k, v in keys.items()))
    tr = {v: [scores[v][k] for k in train] for v in args.vars}
    held = {v: [scores[v][args.fold]] for v in args.vars}

    cfg = MC.CloudConfig(window=args.window, step=args.step, workers=args.workers, local_term=not args.no_local)
    params = MC.fit(tr, region, cfg, meta=smeta | {"fold": args.fold})
    log(f"cloud fitted ({time.time() - t0:.0f}s) flow info {params.meta['flow']}")
    params.save(args.out / f"cloud_params_{tag}.npz")
    p0 = MC.fit(tr, region, MC.CloudConfig(window=args.window, step=args.step, workers=args.workers, no_flow=True),
                meta=smeta | {"fold": args.fold})
    p0.save(args.out / f"cloud_params_{args.fold}_{args.window}_noflow.npz")
    log(f"no-flow ablation fitted ({time.time() - t0:.0f}s)")

    diag: dict = {"fold": args.fold, "window": args.window, "local_term": not args.no_local, "train": train, "year_stride": args.year_stride,
                  "score": smeta["score"], "flow_info": params.meta["flow"], "probes": {}}
    for nm, lat, lon in PROBES:
        c = probe_cell(lat, lon)
        rec = {"land": bool(land[c])}
        for mon, doy in (("jan", DOY_WINTER), ("jul", DOY_SUMMER)):
            w = int(params.window_of_doy[doy])
            fu = MC.flow_units(params.u[w], params.v[w])
            rec[mon] = {"deg_lon_per_day": round(float(fu["deg_lon_per_day"][c]), 2),
                        "deg_lat_per_day": round(float(fu["deg_lat_per_day"][c]), 2),
                        "u_ms": round(float(fu["u_ms"][c]), 1), "v_ms": round(float(fu["v_ms"][c]), 1),
                        "g_tas": round(float(params.g["tas"][w, c]), 3),
                        "h_tas": round(float(params.h["tas"][w, c]), 3),
                        "sigma_tas": round(float(params.sigma["tas"][w, c]), 3)}
        diag["probes"][nm] = rec
    # zonal-mean flow by latitude band (deg lon/day), both windows
    lat = MC.cell_lat()
    diag["zonal_mean_deg_lon_per_day"] = {}
    for mon, doy in (("jan", DOY_WINTER), ("jul", DOY_SUMMER)):
        w = int(params.window_of_doy[doy])
        ulon = params.u[w] * MC.DLON_DEG
        diag["zonal_mean_deg_lon_per_day"][mon] = {
            f"{b0:+d}..{b0 + 15:+d}": round(float(ulon[(lat >= b0) & (lat < b0 + 15)].mean()), 2)
            for b0 in range(-75, 75, 15)}
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    diag["g_quantiles"] = {v: {nm: np.round(np.quantile(params.g[v][:, m], q), 3).tolist()
                               for nm, m in (("land", land), ("ocean", ~land))} for v in args.vars}
    diag["h_quantiles"] = {v: {nm: np.round(np.quantile(params.h[v][:, m], q), 3).tolist()
                               for nm, m in (("land", land), ("ocean", ~land))} for v in args.vars}
    diag["g_noflow_quantiles"] = {v: {nm: np.round(np.quantile(p0.g[v][:, m], q), 3).tolist()
                                      for nm, m in (("land", land), ("ocean", ~land))} for v in args.vars}
    diag["sigma_quantiles"] = {v: {nm: np.round(np.quantile(params.sigma[v][:, m], q), 3).tolist()
                                   for nm, m in (("land", land), ("ocean", ~land))} for v in args.vars}
    diag["eps_kernel_std_median"] = {v: {"lat_rows": float(np.median(params.s_lat[v])),
                                         "lon_cols": float(np.median(params.s_lon[v]))} for v in args.vars}
    log(f"computing one-step skill ({time.time() - t0:.0f}s)")
    diag["one_step_r2"] = {}
    for v in args.vars:
        diag["one_step_r2"][v] = {
            f"{split}_{model}_{nm}": round(one_step_r2(p, ser[v], v, m), 4)
            for split, ser in (("train", tr), ("heldout", held)) for model, p in (("cloud", params), ("noflow", p0))
            for nm, m in (("land", land),)}
    log(f"one-step skill {diag['one_step_r2']} ({time.time() - t0:.0f}s)")

    # simulation vs real
    rng = np.random.default_rng(args.seed)
    hist = {v: scores[v]["hist"] for v in args.vars}
    starts = rng.choice(hist["tas"].shape[0], args.sim_real, replace=False)
    sims = {}
    for nm, p in (("cloud", params), ("noflow", p0)):
        traj = MC.simulate({v: hist[v][starts, 0] for v in args.vars}, p, 0, MC.N_DOY * args.sim_years - 1,
                           np.random.default_rng(args.seed + 1))
        sims[nm] = traj
        log(f"simulated {nm} ({time.time() - t0:.0f}s)")
    diag["sim"] = {}
    for v in args.vars:
        real_seqs = [a[y] for a in tr[v] for y in range(a.shape[0])][: args.sim_real * args.sim_years]
        rs = seq_stats(real_seqs, land, area)
        rec = {"real": {k: x for k, x in rs.items() if not k.startswith("_")}}
        for nm, traj in sims.items():
            seqs = [traj[v][y * MC.N_DOY:(y + 1) * MC.N_DOY, r] for r in range(args.sim_real)
                    for y in range(args.sim_years)]
            ss = seq_stats(seqs, land, area)
            rec[nm] = {k: x for k, x in ss.items() if not k.startswith("_")}
            rec[nm]["ac1_map_corr_vs_real"] = float(np.corrcoef(ss["_ac1_map"], rs["_ac1_map"])[0, 1])
        diag["sim"][v] = rec
    out_json = args.out / f"cloud_diag_{tag}.json"
    out_json.write_text(json.dumps(diag, indent=1))

    fields = {"lat": MC.cell_lat().reshape(MC.N_ROWS, MC.N_COLS), "lon": MC.cell_lon().reshape(MC.N_ROWS, MC.N_COLS),
              "land": land.reshape(MC.N_ROWS, MC.N_COLS)}
    for sea, doy in (("winter_jan", DOY_WINTER), ("summer_jul", DOY_SUMMER)):
        w = int(params.window_of_doy[doy])
        fields[f"{sea}_doys"] = np.flatnonzero(params.members[w])
        fu = MC.flow_units(params.u[w], params.v[w])
        for k, a in ({"u_cols_per_day": params.u[w], "v_rows_per_day": params.v[w]} | fu).items():
            fields[f"{sea}_{k}"] = a.reshape(MC.N_ROWS, MC.N_COLS)
        for v in args.vars:
            fields[f"{sea}_g_{v}"] = params.g[v][w].reshape(MC.N_ROWS, MC.N_COLS)
            fields[f"{sea}_h_{v}"] = params.h[v][w].reshape(MC.N_ROWS, MC.N_COLS)
            fields[f"{sea}_sigma_{v}"] = params.sigma[v][w].reshape(MC.N_ROWS, MC.N_COLS)
    np.savez_compressed(args.out / f"cloud_fields_{tag}.npz", **fields)
    log(f"done ({time.time() - t0:.0f}s): {out_json}")


if __name__ == "__main__":
    main()
