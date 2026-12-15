"""Full-resolution SSP2-4.5 submission for a compliant sampler arm (default: kouprey).

kouprey = ONE emulator: donor (series, year) drawn with probabilities from the forcings only
(Gaussian GMT kernel h=0.6 K around the two-box emulated GMT with taus (2, 1000) y; 2015-2017 put half
their mass on the same calendar year of the training SSPs), then a deterministic pattern-scaled
residual-GMT adjustment per cell and month. 81 draws; indices per draw (NumPy port of the official
15); submission = unweighted mean over the 81 draws.

Draws are global (they depend only on global GMT), so they are computed once on the lite data and
reused for every latitude band of the full grid.

Usage:
  uv run python scripts/full_convert.py                        # once, ~20-40 min
  uv run python scripts/full_submit.py [--arm kouprey] [--workers 8] [--bands 0-15]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_sampler as RS  # noqa: E402
from climx import members as M  # noqa: E402
from climx import sampler as S  # noqa: E402
from climx.emulate import running_mean  # noqa: E402
from climx.indices import INDEX_ORDER, base_thresholds  # noqa: E402

N_BANDS, BAND_CELLS = 16, 12 * 288
N_LAT, N_LON = 192, 288
HIST_FILES = ("hist_train_1850_1931", "hist_train_1932_2014")
SUB_COLUMNS = ("TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "Rx5day", "CDD", "CWD",
               "R95p", "R10mm", "SDII")
MONTH_OF_DOY = M.MONTH_OF_DOY


def year_grid(a: np.ndarray, year: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """(T, C) -> (Y, 365, C), filling missing days with the previous day (resampling only)."""
    y0 = year.min()
    g = np.full((year.max() - y0 + 1, 365, a.shape[1]), np.nan, dtype=np.float32)
    g[year - y0, doy - 1] = a
    for d in range(1, 365):
        miss = np.isnan(g[:, d, 0])
        g[miss, d] = g[miss, d - 1]
    if np.isnan(g).any():
        raise ValueError("unfilled days in year grid")
    return g


def band_inputs(cache: Path, cal: dict, band: int) -> tuple[dict, dict, dict]:
    """Returns series (key -> var -> (251,365,C)), hist flat daily (var -> (T,C)), hist calendar."""
    load = lambda f, v: np.load(cache / f"{f}_{v}.f32", mmap_mode="r")[band]  # noqa: E731
    h_year = np.array(cal[HIST_FILES[0]]["year"] + cal[HIST_FILES[1]]["year"])
    h_doy = np.array(cal[HIST_FILES[0]]["doy"] + cal[HIST_FILES[1]]["doy"])
    hist_flat = {v: np.concatenate([np.asarray(load(f, v)) for f in HIST_FILES]) for v in M.ALL_VARS}
    hist_grid = {v: year_grid(a, h_year, h_doy) for v, a in hist_flat.items()}
    series = {}
    for s in R.SSPS:
        fname = f"train_{s}"
        y, d = np.array(cal[fname]["year"]), np.array(cal[fname]["doy"])
        series[s] = {v: np.concatenate([hist_grid[v], year_grid(np.asarray(load(fname, v)), y, d)])
                     for v in M.ALL_VARS}
    return series, hist_flat, {"year": h_year, "doy": h_doy}


def band_context(lite_ctx: M.FoldContext, series: dict) -> M.FoldContext:
    """Full-res per-cell climatology and GMT pattern slopes for one band; global quantities from lite."""
    clim = {}
    for s, sv in series.items():
        clim[s] = {}
        for v, g in sv.items():
            mm = np.stack([g[:, MONTH_OF_DOY == m].mean(axis=1) for m in range(12)], axis=1)  # (251,12,C)
            clim[s][v] = running_mean(mm, 11).astype(np.float32)
    rows = [(R.SSPS[0], slice(0, R.N_HIST))] + [(s, slice(R.N_HIST, 251)) for s in R.SSPS]
    G = np.concatenate([lite_ctx.gsm[s][sl] for s, sl in rows])
    X = np.stack([np.ones_like(G), G], axis=1)
    pat = {}
    for v in M.ALL_VARS:
        Y = np.concatenate([clim[s][v][sl] for s, sl in rows])                      # (N,12,C)
        coef, *_ = np.linalg.lstsq(X, Y.reshape(len(G), -1), rcond=None)
        pat[v] = coef.reshape(2, 12, -1)
    return M.FoldContext(lite_ctx.target, lite_ctx.train, lite_ctx.ghat, lite_ctx.so2_target,
                         lite_ctx.gsm, clim, pat, pat, lite_ctx.donor_order, lite_ctx.n_hist)


def parse_bands(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="kouprey")
    ap.add_argument("--arm-cfg", default='{"probs":"kernel","h":0.6,"n":81,"early":0.5,"taus":[2,1000]}')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-real", type=int, default=None, help="override draw count (smoke tests)")
    ap.add_argument("--cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/roggi/full"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bands", default="0-15")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--anchor-truth", type=Path, default=Path("outputs/roggi/full_loso"),
                    help="training-SSP full-res truth indices (stride-4 cells) used to fit the shared-start anchor")
    ap.add_argument("--early-years", type=int, default=0,
                    help="recompute only the first K years; later years copied from --compose-base-dir after "
                         "asserting the draws for those years are identical")
    ap.add_argument("--compose-base-dir", type=Path, default=None)
    args = ap.parse_args()
    cfg = json.loads(args.arm_cfg)
    n_real = args.n_real or cfg["n"]
    out_dir = args.out / f"{args.arm}_s{args.seed}_n{n_real}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = json.loads((args.cache / "calendar.json").read_text())

    P = R.prepare(Path("data/lite"))
    taus = tuple(cfg.get("taus", (4.0, 100.0)))
    lite_ctx, info = R.fold_context(P, R.TEST, list(R.SSPS), taus)
    pool = S.build_pool(lite_ctx, P["so2"])
    p, pinfo = RS.arm_probs(cfg, lite_ctx, pool, P)
    if cfg.get("anchor") == "fitted":  # shared-start anchor fitted on all three training SSPs (m = 3)
        if cfg.get("early"):
            raise ValueError("use either 'early' or 'anchor', not both")
        tr = {s: dict(np.load(args.anchor_truth / f"truth_{s}_stride4.npz")) for s in R.SSPS}
        c = S.anchor_correlations(tr)
        rho0, r = S.fit_anchor_decay(c["rho"])
        fr = S.anchor_fracs(rho0, r, len(R.SSPS), c["null_sd"])
        fracs = np.zeros(86)
        fracs[:len(fr)] = fr
        p = S.anchor_rule(p, pool, np.arange(2015, 2101), fracs)
        pinfo["anchor"] = {"rho": c["rho"][:5].tolist(), "null_sd": c["null_sd"], "rho0": rho0, "r": r,
                           "fracs": fr[:5].tolist()}
        R.log(f"anchor: {pinfo['anchor']}")
    draws = S.draw(p, n_real, args.seed)
    draws_pr = None
    if "pr_h" in cfg:  # separate, wider GMT kernel for the precipitation donor (field-level combination)
        p_pr, _ = RS.arm_probs({**cfg, "h": cfg["pr_h"]}, lite_ctx, pool, P)
        draws_pr = S.draw(p_pr, n_real, args.seed + 1000)
    (out_dir / "draws.json").write_text(json.dumps({
        "cfg": cfg, "seed": args.seed, "n_real": n_real, "emulator": info, "probs_info": pinfo,
        "draws": [[f"{pool.key[i]}:{1850 + int(pool.u[i])}" for i in row] for row in draws.tolist()],
        "draws_pr": None if draws_pr is None else
        [[f"{pool.key[i]}:{1850 + int(pool.u[i])}" for i in row] for row in draws_pr.tolist()]}))

    K = args.early_years
    if K:
        base = json.loads((args.compose_base_dir / "draws.json").read_text())
        mine = [[f"{pool.key[i]}:{1850 + int(pool.u[i])}" for i in row] for row in draws.tolist()]
        if base["n_real"] != n_real or [row[K:] for row in base["draws"]] != [row[K:] for row in mine]:
            raise ValueError("base draws differ after the early years; cannot compose")
        if draws_pr is not None or base.get("draws_pr") is not None:
            raise ValueError("early-year composition not implemented for split pr draws")
        R.log(f"composing: years >= {2015 + K} from {args.compose_base_dir} (draws verified identical)")
    if not args.assemble_only:
        for band in parse_bands(args.bands):
            f = out_dir / f"band_{band:02d}.npz"
            if f.exists():
                continue
            t0 = time.time()
            series, hist_flat, hcal = band_inputs(args.cache, cal, band)
            thr = base_thresholds(hist_flat, hcal["year"], hcal["doy"])
            del hist_flat
            ctx = band_context(lite_ctx, series)
            d_run = draws
            if K:
                ctx = dataclasses.replace(ctx, ghat=ctx.ghat[:K], so2_target=ctx.so2_target[:K])
                d_run = draws[:, :K]
            specs = (S.specs_from_draws(ctx, pool, d_run, aerosol_adjust=False) if draws_pr is None
                     else S.specs_from_split_draws(ctx, pool, d_run, draws_pr))
            M.install_worker_state(series, thr, np.arange(2015, 2101))
            with mp.get_context("fork").Pool(args.workers) as wp:
                acc = {k: np.zeros((d_run.shape[1], BAND_CELLS)) for k in INDEX_ORDER}
                for idx, _ in wp.imap_unordered(M.realization_outputs, [(s, None, None) for s in specs]):
                    for k in INDEX_ORDER:
                        acc[k] += idx[k]
            out = {k: (a / n_real).astype(np.float32) for k, a in acc.items()}
            if K:
                zb = np.load(args.compose_base_dir / f"band_{band:02d}.npz")
                out = {k: np.concatenate([out[k], zb[k][K:]]) for k in INDEX_ORDER}
            np.savez_compressed(f, **out)
            R.log(f"band {band:02d} done in {time.time() - t0:.0f}s")
            del series, specs

    missing = [b for b in range(N_BANDS) if not (out_dir / f"band_{b:02d}.npz").exists()]
    if missing:
        R.log(f"bands still missing: {missing}; not assembling")
        return
    import pandas as pd
    bands = [np.load(out_dir / f"band_{b:02d}.npz") for b in range(N_BANDS)]
    cols = {k: np.concatenate([b[k] for b in bands], axis=1).astype(np.float64).ravel() for k in SUB_COLUMNS}
    n_rows = 86 * N_LAT * N_LON
    df = pd.DataFrame({"row_id": np.arange(n_rows, dtype=np.int64), **cols})
    if len(df) != n_rows or not np.isfinite(df[list(SUB_COLUMNS)].to_numpy()).all():
        raise ValueError("submission has wrong length or non-finite values")
    path = out_dir / f"submission_{args.arm}.parquet"
    df.to_parquet(path, index=False)
    R.log(f"wrote {path} rows={len(df)}")


if __name__ == "__main__":
    main()
