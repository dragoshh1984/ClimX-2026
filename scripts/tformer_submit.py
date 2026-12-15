"""Full-resolution SSP2-4.5 submission for one transformer solution (see experiments/tformer/README.md).

Deployment model: `run_tformer.py train --fold ssp245 --epochs E` (all three SSPs, E = mean of the
LOSO folds' E*). It runs on the stride-4 land cells; the queries are functions of position, AR6 region
and per-cell statics, so here they are evaluated on every full-res land cell, band by band.

qdm family: pangolin's exact submission draws (outputs/roggi/full/pangolin_s0_n243/draws.json, 243
           realizations) with each donor day quantile-delta-mapped to SSP2-4.5 forcing.
gen family: 81 realizations sampled from the generator.
Ocean cells (never scored) are copied from pangolin's submission bands. Indices per realization,
unweighted mean over realizations of this one emulator.

Usage:
  uv run python scripts/tformer_submit.py --family qdm --variant region [--bands 0-15] [--workers 24]
  uv run python scripts/tformer_submit.py --family qdm --variant region --assemble-only
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import full_submit as FS  # noqa: E402
import run_roggi as R  # noqa: E402
import run_sampler as RS  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import members as M  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.emulate import _exp_filter  # noqa: E402
from climx.indices import INDEX_ORDER, base_thresholds  # noqa: E402
from climx import sampler as S  # noqa: E402
from climx import shift as SH  # noqa: E402
from climx.tformer import GenModel, QuantileModel, fourier_pos  # noqa: E402
from tformer_prep import month_quantiles  # noqa: E402

PANGOLIN_DIR = Path("outputs/roggi/full/pangolin_s0_n243")
N_HIST, N_FUT = R.N_HIST, 86


class BandCells:
    """Duck-types the parts of run_tformer.Fold used by predict_q / the generator: tokens from the
    deployment Fold (global), cell tensors and local features for the band's land cells."""

    def __init__(self, F: "RT.Fold", lat: np.ndarray, lon: np.ndarray, region: np.ndarray,
                 statics: np.ndarray, local: dict[str, np.ndarray]):
        self.device, self.tok, self.n_cells, self.ghat = F.device, F.tok, len(lat), F.ghat
        self.loc = {k: F.loc_std(v) for k, v in local.items()}
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=F.device)  # noqa: E731
        self.cells = {"lat": t(lat), "lon": t(lon), "region": t(region, torch.long), "stat": t(F.stat_std(statics))}
        self.cells["pos"] = fourier_pos(self.cells["lat"], self.cells["lon"])

    cell_subset = RT.Fold.cell_subset
    batch_inputs = RT.Fold.batch_inputs


def band_statics(hist: dict[str, np.ndarray]) -> np.ndarray:
    """Same features as tformer_prep.py statics, from 1850-1900 of the historical run. hist: (Y,365,C)."""
    g = {v: hist[v][:51].astype(np.float64) for v in M.ALL_VARS}
    tas_m = np.stack([g["tas"][:, M.MONTH_OF_DOY == m].mean(axis=(0, 1)) for m in range(12)])
    return np.stack([g["tas"].mean(axis=(0, 1)) - 273.15, np.log1p(g["pr"].mean(axis=(0, 1))),
                     (g["tasmax"] - g["tasmin"]).mean(axis=(0, 1)), tas_m.max(0) - tas_m.min(0),
                     (g["pr"] >= 1.0).mean(axis=(0, 1)), g["tas"].std(axis=(0, 1))], axis=1).astype(np.float32)


def band_local(full_cache: Path, keys: list[str], i_lat: np.ndarray, j_lon: np.ndarray,
               scale: dict[str, float]) -> dict[str, np.ndarray]:
    """Same features as tformer_data.local_tokens: key -> (251, C, 6), before standardization."""
    h = np.load(full_cache / "forcing_historical.npz")
    out = {}
    for k in keys:
        s = np.load(full_cache / f"forcing_{k}.npz")
        feats = []
        for name in TD.LOCAL:
            x = np.concatenate([h[name][:, i_lat, j_lon], s[name][:, i_lat, j_lon]]).astype(np.float64)
            x = np.log1p(x / scale[name])
            feats += [x, _exp_filter(x, TD.TAUS[0])]
        out[k] = np.stack(feats, axis=2).astype(np.float32)
    return out


def band_qstats(series: dict, key: str, sl: slice) -> np.ndarray:
    q = [month_quantiles(series[key][v][sl], TD.PR_LEVELS if v == "pr" else TD.TEMP_LEVELS) for v in M.ALL_VARS]
    return TD.q_transform(np.stack(q, axis=2))


def band_shift_qhat(series: dict, F: "RT.Fold", local: dict[str, np.ndarray], shift: dict,
                    cells: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
    """Shift-model quantiles for the band: ridge fitted on the deployment training rows (hist + 3 SSPs) with the
    LOSO-chosen lambda and the global predictor standardization (see main). Auxiliary codes: global ones (and gfs) come
    precomputed in shift["aux"]; per-cell map codes are evaluated at the band's cells (full-grid i_lat, j_lon) with the
    eval cell set's normalisers, so they equal what the LOSO eval would compute at those cells."""
    n = local[R.TEST].shape[1]
    aux = {k: dict(shift["aux"][k]) for k in F.keys}
    if shift["percell"]:
        pc = RT.aer_map_features(F, shift["percell"], cells=cells, norms=shift["norms"])
        for k in F.keys:
            aux[k].update(pc[k])
    X = {k: SH.raw_predictors(shift["spec"], F.ghat[k], shift["forc"][k], local[k], None, aux[k]) for k in F.keys}
    hist = band_qstats(series, F.train[0], slice(0, N_HIST))
    Y = np.concatenate([hist] + [band_qstats(series, s, slice(N_HIST, None)) for s in F.train])
    rows = TD.train_rows(F.train)
    Xr = np.stack([X[k][u] for k, u in rows])
    model = SH.Ridge.fit(Xr, Y.reshape(len(rows), -1, n), shift["lam"], shift["scale"])
    L = len(TD.TEMP_LEVELS)
    return {k: np.sort(model.predict(X[k]).reshape(251, 12, 4, L, n), axis=-2) for k in F.keys}


def band_qnorm(series: dict, train: list[str], ghat: dict | None = None) -> tuple[TD.QNorm, dict | None]:
    """QNorm (and, for _resid arms, the linear pattern A + B*Ghat) for the band's cells, fitted exactly
    like run_tformer.QData on the deployment training rows."""
    def qstats(key: str, sl: slice) -> np.ndarray:
        q = [month_quantiles(series[key][v][sl], TD.PR_LEVELS if v == "pr" else TD.TEMP_LEVELS) for v in M.ALL_VARS]
        return TD.q_transform(np.stack(q, axis=2))
    hist = qstats(train[0], slice(0, N_HIST))
    Y = np.concatenate([hist] + [qstats(s, slice(N_HIST, None)) for s in train])
    if ghat is None:
        return TD.fit_qnorm(hist, Y), None
    rows = TD.train_rows(train)
    g = np.array([ghat[k][u] for k, u in rows])
    lin = RT.fit_lin(Y, g)
    Y -= lin["A"][None] + g.astype(np.float32)[:, None, None, None, None] * lin["B"][None]
    return TD.QNorm(np.zeros_like(hist[0]), np.maximum(Y.std(axis=(0, 1)), 1e-3)[None]), lin


def parse_draws() -> tuple[list[list[str]], np.ndarray]:
    d = json.loads((PANGOLIN_DIR / "draws.json").read_text())
    if d["cfg"] != RT.PANGOLIN or d["n_real"] != RT.PANGOLIN["n"]:
        raise ValueError(f"pangolin draws cfg mismatch: {d['cfg']}")
    keys = [[x.split(":")[0] for x in row] for row in d["draws"]]
    us = np.array([[int(x.split(":")[1]) - 1850 for x in row] for row in d["draws"]])
    return keys, us


def deploy_draws(P: dict, taus: tuple[float, ...], anchor_truth: Path, n: int | None = None
                 ) -> tuple[list[list[str]], np.ndarray]:
    """Pangolin's donor draws rebuilt for a non-default GMT emulator, with the same recipe as full_submit.py
    (kernel h in Ghat over the deployment pool, shared-start anchor fitted on the 3 training SSPs, seed 0).
    With taus = (2, 1000) and n = None this reproduces draws.json exactly (checked in main). n = realization count
    (`--n-real`, same recipe and seed, as run_tformer.py --n-real does on the LOSO folds)."""
    cfg = dict(RT.PANGOLIN, taus=list(taus))
    if n is not None:
        cfg["n"] = n
    lite_ctx, _ = R.fold_context(P, R.TEST, list(R.SSPS), taus)
    pool = S.build_pool(lite_ctx, P["so2"])
    p, _ = RS.arm_probs(cfg, lite_ctx, pool, P)
    tr = {s: dict(np.load(anchor_truth / f"truth_{s}_stride4.npz")) for s in R.SSPS}
    c = S.anchor_correlations(tr)
    rho0, r = S.fit_anchor_decay(c["rho"])
    fr = S.anchor_fracs(rho0, r, len(R.SSPS), c["null_sd"])
    fracs = np.zeros(86)
    fracs[:len(fr)] = fr
    p = S.anchor_rule(p, pool, np.arange(2015, 2101), fracs)
    d = S.draw(p, cfg["n"], 0)
    return [[pool.key[i] for i in row] for row in d.tolist()], np.array([[int(pool.u[i]) for i in row] for row in d.tolist()])


def run_band(band: int, args, F: "RT.Fold", model, hp: dict, cal: dict, draws) -> dict[str, np.ndarray]:
    rows = np.arange(band * 12, band * 12 + 12)
    mask = MF.MASK[rows]                                    # (12, 288)
    land = np.flatnonzero(mask.ravel() >= 0)                # column positions within the band
    i_lat, j_lon = rows[land // 288], land % 288
    series, hist_flat, hcal = FS.band_inputs(args.full_cache, cal, band)
    thr = {k: v[:, land] for k, v in base_thresholds(hist_flat, hcal["year"], hcal["doy"]).items()}
    del hist_flat
    series = {s: {v: np.ascontiguousarray(a[..., land]) for v, a in d.items()} for s, d in series.items()}
    hist = {v: series[R.SSPS[0]][v][:N_HIST] for v in M.ALL_VARS}
    keys = list(R.SSPS) + [R.TEST]
    B = BandCells(F, MF.LATS[i_lat], j_lon * 1.25, mask.ravel()[land].astype(np.int64), band_statics(hist),
                  band_local(args.full_cache, keys, i_lat, j_lon, F.loc_scale))
    n = len(land)
    acc = {k: np.zeros((N_FUT, n)) for k in INDEX_ORDER}
    if args.family == "qdm":
        if args.shift:
            qhat = band_shift_qhat(series, F, band_local(args.full_cache, keys, i_lat, j_lon, F.loc_scale), model,
                                   (i_lat, j_lon))
            if args.amp:   # `_ampdg[T]`: global kappa_v(dGhat), fitted once on the eval cell set (cached), applied here
                qhat, _ = RT.amp_adjust(F, args.shift, qhat, args.shift_lam, temp_only=args.amp_vars == "temp")
            if args.ampsc:  # `_ampsc[m]`: kappa_v(level) from leave-one-training-SSP-out tasks on the eval cells (cached)
                qhat, _ = RT.ampsc_adjust(F, args.shift, qhat, args.shift_lam, anchor=args.ampsc_anchor,
                                              region=args.ampsc_region, extrap=args.ampsc_extrap,
                                              index=args.ampsc_index)
        else:
            qnorm, lin = band_qnorm(series, F.train, F.ghat if args.resid else None)
            qhat = {R.SSPS[0]: RT.predict_q(model, B, qnorm, R.SSPS[0], range(251), lin)}
            for s in list(R.SSPS[1:]) + [R.TEST]:
                qhat[s] = RT.predict_q(model, B, qnorm, s, range(N_HIST, 251), lin)
                qhat[s][:N_HIST] = qhat[R.SSPS[0]][:N_HIST]
        dkeys, dus = draws
        RT._W.update(keys=dkeys, us=dus, hist=hist, ssp={s: {v: series[s][v][N_HIST:] for v in M.ALL_VARS}
                                                        for s in R.SSPS},
                     qhat=qhat, target=R.TEST, thr=thr)
        chunk = 256
        tasks = [(r, c0, min(c0 + chunk, n)) for r in range(len(dkeys)) for c0 in range(0, n, chunk)]
        with mp.get_context("fork").Pool(args.workers) as wp:
            for (r, c0, c1), idx in zip(tasks, wp.imap(RT._qdm_task, tasks, chunksize=4)):
                for k in INDEX_ORDER:
                    acc[k][:, c0:c1] += idx[k]
        RT._W.clear()
        n_real = len(dkeys)
    else:
        gn = TD.fit_gen_norm(hist)
        years = list(range(N_HIST, 251))
        cs, hs = [], []
        with torch.no_grad():
            for c0 in range(0, n, 1024):
                idx = np.arange(c0, min(c0 + 1024, n))
                tok, loc = B.batch_inputs([(R.TEST, u) for u in years], idx)
                c, h0 = model.condition(tok, loc, B.cell_subset(idx))
                cs.append(c)
                hs.append(h0)
            c_all = torch.cat(cs, 1).reshape(-1, cs[0].shape[-1])
            h_all = torch.cat(hs, 1).reshape(-1, hs[0].shape[-1])
            cells_flat = np.tile(np.arange(n), len(years))
            gen = torch.Generator(device=F.device).manual_seed(args.seed + band)
            n_real = hp["n_real"]
            bounds = np.linspace(0, n, 9).astype(int)
            with mp.get_context("fork").Pool(args.workers) as wp:
                pending = []
                for r in range(n_real):
                    parts = []
                    for s0 in range(0, len(cells_flat), hp["sample_chunk"]):
                        smp = model.sample(c_all[s0:s0 + hp["sample_chunk"]], h_all[s0:s0 + hp["sample_chunk"]], gen)
                        parts.append({k: v.cpu().numpy() for k, v in smp.items()})
                    smp = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                    f = TD.gen_decode(smp["z"], smp["cat"], smp["wet_z"], smp["drz_z"], gn, cells_flat)
                    f = {v: a.reshape(len(years), n, 365).transpose(0, 2, 1) for v, a in f.items()}
                    for b0, b1 in zip(bounds[:-1], bounds[1:]):
                        pending.append(((b0, b1), wp.apply_async(RT._gen_task, (
                            ({v: np.ascontiguousarray(a[..., b0:b1]) for v, a in f.items()},
                             {k: a[:, b0:b1] for k, a in thr.items()}),))))
                    while len(pending) > 24:
                        (b0, b1), res = pending.pop(0)
                        for k, v in res.get().items():
                            acc[k][:, b0:b1] += v
                for (b0, b1), res in pending:
                    for k, v in res.get().items():
                        acc[k][:, b0:b1] += v
    base = np.load(PANGOLIN_DIR / f"band_{band:02d}.npz")
    out = {k: base[k].astype(np.float32).copy() for k in INDEX_ORDER}
    for k in INDEX_ORDER:
        out[k][:, land] = (acc[k] / n_real).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["qdm", "gen"], required=True)
    ap.add_argument("--variant", choices=["region", "anchor", "cell", "hier"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--bands", default="0-15")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--resid", action="store_true", help="qdm _resid arm")
    ap.add_argument("--smoke", action="store_true", help="plumbing: smoke deployment model, 3 realizations")
    ap.add_argument("--shift", default=None, help="qdm: ridge forced-response model spec (no network), e.g. "
                    "'g+g2+gslow+co2+gaer+aer'; run pangolin_qdm_shift_<spec>")
    ap.add_argument("--shift-lam", type=float, default=None,
                    help="ridge strength for the deployment fit; required with --shift (take it from the LOSO folds)")
    ap.add_argument("--n-real", type=int, default=None,
                    help="realization count (`_n<R>`); draws rebuilt with pangolin's recipe at n=R, seed 0")
    ap.add_argument("--cal364", action="store_true", help="2100 rendered with 364 days (the ClimX calendar)")
    ap.add_argument("--amp", action="store_true", help="as in run_tformer.py: response-amplitude kappa(dGhat) on the "
                    "SSP2-4.5 quantiles; deployment tasks = hist-late + leave-one-training-SSP-out (needs --shift)")
    ap.add_argument("--amp-vars", default="all", choices=["all", "temp"], help="temp = `_ampdgT` (pr kappa = 1)")
    ap.add_argument("--ampsc-region", action="store_true",
                    help="with --ampsc: kappa per AR6 region, shrunk to the global kappa (name suffix r)")
    ap.add_argument("--ampsc", action="store_true", help="as in run_tformer.py: scenario-level temperature amplitude "
                    "kappa_v(forcing level); deployment tasks = each training SSP validated by a fit on the other two")
    ap.add_argument("--ampsc-anchor", default="base", choices=["base", "mid"], help="mid = `_ampscm`")
    ap.add_argument("--ampsc-index", choices=["level", "rate"], default="level",
                    help="as in run_tformer.py: interpolate task kappa by level or late-century Ghat rate (suffix R)")
    ap.add_argument("--ampsc-extrap", action="store_true",
                    help="as in run_tformer.py: linear kappa extrapolation outside the task range (suffix x)")
    ap.add_argument("--gmt-taus", default=None,
                    help="GMT emulator box timescales as in run_tformer.py (e.g. 2,20,1000); Ghat for the shift "
                         "predictors AND the donor kernel (draws rebuilt, not read from draws.json); name gets _gmt3box..")
    ap.add_argument("--render", default="", help="qdm renderer options as in run_tformer.py: doy, wet (wet needs --shift)")
    ap.add_argument("--gmt-target", choices=["raw", "sm21"], default="raw",
                    help="as in run_tformer.py: fit the Ghat emulator to the 21-y running-mean GMT (name gets _gmtsm21); "
                         "donor draws unchanged")
    args = ap.parse_args()
    RT.CAL364 = args.cal364
    name = RT.run_name(args.family, args.variant, args.seed, args.resid)
    if args.shift:
        if args.family != "qdm" or args.shift_lam is None:
            raise ValueError("--shift needs --family qdm and --shift-lam")
        name = f"pangolin_qdm_shift_{args.shift.replace('+', '-')}_s{args.seed}"
    suffix = "".join(f"_{o}" for o in sorted(filter(None, args.render.split(","))))
    if args.gmt_taus:
        RT.TAUS = tuple(float(t) for t in args.gmt_taus.split(","))
        if len(RT.TAUS) not in (2, 3):
            raise ValueError("--gmt-taus takes 2 or 3 timescales")
        RT.GMT_TAG = f"_gmt{len(RT.TAUS)}box{'-'.join(f'{t:g}' for t in RT.TAUS)}"
    if args.gmt_target == "sm21":
        RT.GMT_TARGET = "gsm"
        RT.GMT_TAG += "_gmtsm21"
    suffix += RT.GMT_TAG
    suffix += f"_n{args.n_real}" if args.n_real else ""       # `_n<R>`: realization count (as run_tformer.py)
    if args.amp and not args.shift:
        raise ValueError("--amp needs --shift")
    suffix += ("_ampdgT" if args.amp_vars == "temp" else "_ampdg") if args.amp else ""
    if args.ampsc_region and not args.ampsc:
        raise ValueError("--ampsc-region needs --ampsc")
    if args.ampsc and not args.shift:
        raise ValueError("--ampsc needs --shift")
    suffix += ("_ampscm" if args.ampsc_anchor == "mid" else "_ampsc") if args.ampsc else ""
    suffix += "r" if args.ampsc_region else ""
    suffix += "R" if args.ampsc_index == "rate" else ""      # `_ampscmR`: kappa indexed by the Ghat rate
    suffix += "x" if args.ampsc_extrap else ""               # `_ampscmx`: linear kappa extrapolation   # `_ampscmr`: per-AR6-region kappa, shrunk to the global one
    suffix += "_cal364" if args.cal364 else ""
    if suffix:
        name = name[:name.rindex("_s")] + suffix + name[name.rindex("_s"):]
    if args.render:
        raise NotImplementedError("--render in the submission path: band-level wet-day model not built yet")
    root = Path("outputs/smoke_runs/tformer") if args.smoke else Path("outputs/tformer")
    run_dir = root / ("" if args.smoke else "runs") / name / R.TEST
    out_dir = root / "submit" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.assemble_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        P = R.prepare(Path("data/lite"))
        F = RT.Fold(R.TEST, args.cache, args.full_cache, P, device, smoke=args.smoke)
        if args.shift:
            # global (stride-4 land cells, deployment training rows) predictor standardization, as in LOSO eval
            Xg = RT.shift_X(F, args.shift)
            scale = SH.standardization(np.stack([Xg[k][u] for k, u in TD.train_rows(F.train)]))
            codes = SH.parse_spec(args.shift)
            if "rg" in codes:
                raise NotImplementedError("shift code 'rg' in the submission path")
            percell = [c for c in codes if c in RT.NORM_CODES or c == "ombc"]
            glob = RT.aer_map_features(F, [c for c in codes if c in SH.MAP_CODES and c not in percell])
            aux = {k: dict(glob[k]) for k in F.keys}
            if "gfs" in codes:
                for k in F.keys:
                    aux[k]["gfs"] = RT.gmt_parts(F.emu, F.forc_emu[k])
            model = {"spec": args.shift, "lam": args.shift_lam, "scale": scale, "aux": aux, "percell": percell,
                     "norms": RT.aer_map_norms(F, percell),
                     "forc": {k: TD.combined_forcing(args.full_cache, k) for k in F.keys}}
            RT.log(f"shift aux: global {sorted(set(aux[R.TEST]))}, per-cell {percell}, norms {model['norms']}")
            hp, ck = dict(RT.DEFAULTS["qdm"]), {"e_star": f"shift lam={args.shift_lam}"}
            del Xg
        else:
            ck = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
            hp = ck["hp"]
            kw = F.model_kwargs(args.variant, hp)
            model = (QuantileModel(len(TD.TEMP_LEVELS), **kw) if args.family == "qdm"
                     else GenModel(d_cond=hp["d_cond"], hidden=hp["hidden"], **kw)).to(device)
            model.load_state_dict(ck["state"])
            model.eval()
        if args.smoke:
            hp["n_real"] = 2
        cal = json.loads((args.full_cache / "calendar.json").read_text())
        draws = parse_draws() if args.family == "qdm" else None
        if draws is not None and args.gmt_taus:
            # recipe check: the rebuild with pangolin's own taus must reproduce its stored draws
            chk = deploy_draws(P, tuple(float(t) for t in RT.PANGOLIN["taus"]), Path("outputs/roggi/full_loso"))
            if chk[0] != draws[0] or not np.array_equal(chk[1], draws[1]):
                raise ValueError("deploy_draws does not reproduce pangolin draws.json; recipe drifted")
            draws = deploy_draws(P, RT.TAUS, Path("outputs/roggi/full_loso"))
            RT.log(f"donor draws rebuilt with GMT taus {RT.TAUS}")
        if draws is not None and args.n_real:
            chk = deploy_draws(P, tuple(float(t) for t in RT.PANGOLIN["taus"]), Path("outputs/roggi/full_loso"))
            if chk[0] != draws[0] or not np.array_equal(chk[1], draws[1]):
                raise ValueError("deploy_draws does not reproduce pangolin draws.json; recipe drifted")
            draws = deploy_draws(P, RT.TAUS, Path("outputs/roggi/full_loso"), n=args.n_real)
            RT.log(f"donor draws rebuilt with n_real {args.n_real} (recipe check passed)")
        if args.smoke and draws is not None:
            draws = (draws[0][:3], draws[1][:3])
        RT.log(f"{name}: deployment model E={ck['e_star']}, writing {out_dir}")
        for band in FS.parse_bands(args.bands):
            f = out_dir / f"band_{band:02d}.npz"
            if f.exists():
                continue
            t0 = time.time()
            np.savez_compressed(f, **run_band(band, args, F, model, hp, cal, draws))
            RT.log(f"band {band:02d} done in {time.time() - t0:.0f}s")
    missing = [b for b in range(FS.N_BANDS) if not (out_dir / f"band_{b:02d}.npz").exists()]
    if missing:
        RT.log(f"bands still missing: {missing}; not assembling")
        return
    import pandas as pd
    bands = [np.load(out_dir / f"band_{b:02d}.npz") for b in range(FS.N_BANDS)]
    cols = {k: np.concatenate([b[k] for b in bands], axis=1).astype(np.float64).ravel() for k in FS.SUB_COLUMNS}
    n_rows = 86 * FS.N_LAT * FS.N_LON
    df = pd.DataFrame({"row_id": np.arange(n_rows, dtype=np.int64), **cols})
    if len(df) != n_rows or not np.isfinite(df[list(FS.SUB_COLUMNS)].to_numpy()).all():
        raise ValueError("submission has wrong length or non-finite values")
    ref = pd.read_parquet(PANGOLIN_DIR / "submission_pangolin.parquet")
    for k in FS.SUB_COLUMNS:
        a, b = df[k].to_numpy(), ref[k].to_numpy()
        RT.log(f"  {k:7s} mean {a.mean():9.3f} (pangolin {b.mean():9.3f})  corr {np.corrcoef(a, b)[0, 1]:.4f}")
    if not (240 < df["TXx"].mean() < 320 and 200 < df["TNn"].mean() < 300):
        raise ValueError("TXx/TNn not in Kelvin")
    path = out_dir / f"submission_{name}.parquet"
    df.to_parquet(path, index=False)
    RT.log(f"wrote {path} rows={len(df)}")


if __name__ == "__main__":
    main()
