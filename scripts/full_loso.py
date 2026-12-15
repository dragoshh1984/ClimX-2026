"""Full-resolution LOSO for compliant sampler arms (the honest proxy the lite grid could not give).

Why: the lite grid is 16x16 block means, so lite LOSO (kouprey 0.131) overstated the leaderboard
(0.044). This runs the same single-emulator pipeline as scripts/full_submit.py, but with one training
SSP held out, on full-resolution cells, scored with the official AR6 mask (src/climx/metric_full.py).

Compute: every `--lon-stride`-th longitude column (default 4 -> 72 of 288 columns, all 192 rows,
13 824 cells). Region scores use the same subset; this is an unbiased-ish estimate of the full metric,
not the metric itself. Data are loaded once into memory (~35 GB at stride 4), cells are processed in
chunks by a forked worker pool.

Fold-awareness: draws come from the lite fold context (GMT emulator + pool from training SSPs only);
full-res GMT pattern slopes are refitted per fold from training SSPs only; the held-out SSP is used
only for truth indices.

Usage:
  uv run python scripts/full_loso.py --arms '{"kouprey": {"probs":"kernel","h":0.6,"n":81,"early":0.5,"taus":[2,1000]}}'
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

import run_roggi as R  # noqa: E402
import run_sampler as RS  # noqa: E402
from climx import members as M  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx import sampler as S  # noqa: E402
from climx.emulate import running_mean  # noqa: E402
from climx.indices import INDEX_ORDER, annual_indices, base_thresholds  # noqa: E402
from full_submit import HIST_FILES, N_BANDS, N_LON, year_grid  # noqa: E402

BAND_ROWS = 12
MONTH_OF_DOY = M.MONTH_OF_DOY


class Joined:
    """Year-indexed view of hist (165,365,C) + one SSP (86,365,C) without concatenating copies."""

    def __init__(self, hist: np.ndarray, ssp: np.ndarray):
        self.hist, self.ssp = hist, ssp

    def __getitem__(self, u: int) -> np.ndarray:
        u = int(u)
        return self.hist[u] if u < R.N_HIST else self.ssp[u - R.N_HIST]

    def chunk(self, c0: int, c1: int) -> "Joined":
        return Joined(self.hist[:, :, c0:c1], self.ssp[:, :, c0:c1])


# ------------------------------------------------------------------ loading
def load_subsampled(cache: Path, fname: str, var: str, cols_in_band: np.ndarray) -> np.ndarray:
    mm = np.load(cache / f"{fname}_{var}.f32", mmap_mode="r")
    return np.concatenate([np.asarray(mm[b][:, cols_in_band]) for b in range(N_BANDS)], axis=1)


_TRUTH_SRC: dict = {}


def _truth_chunk(c: tuple[int, int]) -> dict[str, np.ndarray]:
    c0, c1 = c
    d = {v: a[:, c0:c1] for v, a in _TRUTH_SRC["daily"].items()}
    thr = {k: a[:, c0:c1] for k, a in _TRUTH_SRC["thr"].items()}
    return annual_indices(d, _TRUTH_SRC["year"], _TRUTH_SRC["doy"], thr)


def _thr_chunk(c: tuple[int, int]) -> dict[str, np.ndarray]:
    c0, c1 = c
    d = {v: a[:, c0:c1] for v, a in _TRUTH_SRC["daily"].items()}
    return base_thresholds(d, _TRUTH_SRC["year"], _TRUTH_SRC["doy"])


def prepare_full(cache: Path, stride: int, workers: int, chunks: list[tuple[int, int]], out: Path) -> dict:
    cal = json.loads((cache / "calendar.json").read_text())
    cols_in_band = np.array([r * N_LON + j for r in range(BAND_ROWS) for j in range(0, N_LON, stride)])
    h_year = np.array(cal[HIST_FILES[0]]["year"] + cal[HIST_FILES[1]]["year"])
    h_doy = np.array(cal[HIST_FILES[0]]["doy"] + cal[HIST_FILES[1]]["doy"])
    hist_grid, thr, truth = {}, None, {}
    hist_flat = {}
    t0 = time.time()
    for v in M.ALL_VARS:
        hist_flat[v] = np.concatenate([load_subsampled(cache, f, v, cols_in_band) for f in HIST_FILES])
    R.log(f"hist loaded {hist_flat['tas'].shape} in {time.time() - t0:.0f}s")
    thr_file = out / f"thr_stride{stride}.npz"
    if thr_file.exists():
        z = np.load(thr_file)
        thr = {k: z[k] for k in z.files}
    else:
        sel = (h_year >= 1961) & (h_year <= 1990)
        _TRUTH_SRC.update(daily={v: a[sel] for v, a in hist_flat.items()}, year=h_year[sel], doy=h_doy[sel])
        with mp.get_context("fork").Pool(workers) as wp:
            parts = wp.map(_thr_chunk, chunks)
        thr = {k: np.concatenate([p[k] for p in parts], axis=1).astype(np.float32) for k in parts[0]}
        np.savez(thr_file, **thr)
        _TRUTH_SRC.clear()
    R.log(f"thresholds ready ({time.time() - t0:.0f}s)")
    for v in M.ALL_VARS:
        hist_grid[v] = year_grid(hist_flat[v], h_year, h_doy)
    del hist_flat
    ssp_grid = {}
    for s in R.SSPS:
        fname = f"train_{s}"
        y, d = np.array(cal[fname]["year"]), np.array(cal[fname]["doy"])
        flat = {v: load_subsampled(cache, fname, v, cols_in_band) for v in M.ALL_VARS}
        tf = out / f"truth_{s}_stride{stride}.npz"
        if tf.exists():
            z = np.load(tf)
            truth[s] = {k: z[k] for k in INDEX_ORDER}
        else:
            _TRUTH_SRC.update(daily=flat, year=y, doy=d, thr=thr)
            with mp.get_context("fork").Pool(workers) as wp:
                parts = wp.map(_truth_chunk, chunks)
            truth[s] = {k: np.concatenate([p[k] for p in parts], axis=1).astype(np.float32) for k in INDEX_ORDER}
            np.savez_compressed(tf, **truth[s])
            _TRUTH_SRC.clear()
        ssp_grid[s] = {v: year_grid(a, y, d) for v, a in flat.items()}
        del flat
        R.log(f"{s} loaded + truth ready ({time.time() - t0:.0f}s)")
    series = {s: {v: Joined(hist_grid[v], ssp_grid[s][v]) for v in M.ALL_VARS} for s in R.SSPS}
    # per-key 11-y smoothed monthly climatology (fold-independent: each key's own series)
    hist_mm = {v: np.stack([hist_grid[v][:, MONTH_OF_DOY == m].mean(axis=1) for m in range(12)], axis=1)
               for v in M.ALL_VARS}
    clim = {}
    for s in R.SSPS:
        clim[s] = {}
        for v in M.ALL_VARS:
            ssp_mm = np.stack([ssp_grid[s][v][:, MONTH_OF_DOY == m].mean(axis=1) for m in range(12)], axis=1)
            clim[s][v] = running_mean(np.concatenate([hist_mm[v], ssp_mm]), 11).astype(np.float32)
    R.log(f"climatology ready ({time.time() - t0:.0f}s)")
    cols = np.arange(0, N_LON, stride)
    return dict(series=series, thr=thr, truth=truth, clim=clim, cols=cols)


def fold_patterns(F: dict, lite_ctx: M.FoldContext) -> dict[str, np.ndarray]:
    """GMT-only pattern slopes (2, 12, C) from TRAINING keys of this fold only."""
    train = lite_ctx.train
    rows = [(train[0], slice(0, R.N_HIST))] + [(s, slice(R.N_HIST, 251)) for s in train]
    G = np.concatenate([lite_ctx.gsm[s][sl] for s, sl in rows])
    X = np.stack([np.ones_like(G), G], axis=1)
    pat = {}
    for v in M.ALL_VARS:
        Y = np.concatenate([F["clim"][s][v][sl] for s, sl in rows])
        coef, *_ = np.linalg.lstsq(X, Y.reshape(len(G), -1), rcond=None)
        pat[v] = coef.reshape(2, 12, -1).astype(np.float32)
    return pat


# ------------------------------------------------------------------ one arm x fold
def predict(F: dict, lite_ctx: M.FoldContext, pool: S.Pool, draws: np.ndarray, pat: dict,
            chunks: list[tuple[int, int]], workers: int,
            draws_pr: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n_cells = F["thr"]["tx90"].shape[1]
    n_t = draws.shape[1]  # < 86 when only the first years are recomputed (--early-years)
    acc = {k: np.zeros((n_t, n_cells)) for k in INDEX_ORDER}
    for c0, c1 in chunks:
        series = {s: {v: j.chunk(c0, c1) for v, j in sv.items()} for s, sv in F["series"].items()}
        thr = {k: a[:, c0:c1] for k, a in F["thr"].items()}
        clim = {s: {v: a[:, :, c0:c1] for v, a in cv.items()} for s, cv in F["clim"].items()}
        p = {v: a[:, :, c0:c1] for v, a in pat.items()}
        ctx = M.FoldContext(lite_ctx.target, lite_ctx.train, lite_ctx.ghat[:n_t], lite_ctx.so2_target[:n_t],
                            lite_ctx.gsm, clim, p, p, lite_ctx.donor_order, lite_ctx.n_hist)
        specs = (S.specs_from_draws(ctx, pool, draws, aerosol_adjust=False) if draws_pr is None
                 else S.specs_from_split_draws(ctx, pool, draws, draws_pr))
        M.install_worker_state(series, thr, np.arange(2015, 2101))
        with mp.get_context("fork").Pool(workers) as wp:
            for idx, _ in wp.imap_unordered(M.realization_outputs, [(s, None, None) for s in specs]):
                for k in INDEX_ORDER:
                    acc[k][:, c0:c1] += idx[k]
    return {k: (a / len(draws)).astype(np.float32) for k, a in acc.items()}


def arm_draws(cfg: dict, lite_ctx: M.FoldContext, pool: S.Pool, P: dict, F: dict,
              seed: int, tilt: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Draws for one arm and fold. `anchor: "fitted"` replaces the flat early-year rule by per-year
    shares fitted on the fold's TRAINING scenarios only (sampler.anchor_correlations)."""
    if cfg.get("anchor") == "fitted" and cfg.get("early"):
        raise ValueError("use either 'early' or 'anchor', not both")
    p, info = RS.arm_probs(cfg, lite_ctx, pool, P)
    if tilt is not None:  # covariate-shift importance weights per pool row, applied to the GMT kernel part
        p = p * tilt[None]
        p = p / p.sum(axis=1, keepdims=True)
    if cfg.get("anchor") == "fitted":
        c = S.anchor_correlations({s: F["truth"][s] for s in lite_ctx.train})
        rho0, r = S.fit_anchor_decay(c["rho"])
        fr = S.anchor_fracs(rho0, r, len(lite_ctx.train), c["null_sd"])
        fracs = np.zeros(86)
        fracs[:len(fr)] = fr
        p = S.anchor_rule(p, pool, np.arange(2015, 2101), fracs)
        info["anchor"] = {"rho": c["rho"][:5].tolist(), "null_sd": c["null_sd"], "rho0": rho0, "r": r,
                          "fracs": fr[:5].tolist()}
    draws = S.draw(p, cfg["n"], seed)
    draws_pr = None
    if "pr_h" in cfg:  # separate, wider GMT kernel for the precipitation donor
        p_pr, _ = RS.arm_probs({**cfg, "h": cfg["pr_h"]}, lite_ctx, pool, P)
        draws_pr = S.draw(p_pr, cfg["n"], seed + 1000)
    return draws, draws_pr, info


def score(pred: dict, truth: dict, cols: np.ndarray, hard: np.ndarray | None) -> dict:
    per_index, maps = {}, []
    for k in INDEX_ORDER:
        nn, valid = MF.cell_nnse(truth[k], pred[k])
        per_index[k] = MF.region_score(nn, valid, cols)
        maps.append(nn)
    cell_mean = np.nanmean(np.stack(maps), axis=0)
    out = {"score": float(np.mean(list(per_index.values()))), "per_index": per_index}
    land = MF.land(cols)
    if hard is not None:
        out["hard"] = MF.cohort_mean(cell_mean, cols, hard & land)
        out["typical"] = MF.cohort_mean(cell_mean, cols, (~hard) & land)
    return out, cell_mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="JSON dict name -> sampler cfg (see run_sampler.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", default=",".join(R.SSPS))
    ap.add_argument("--lon-stride", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=864)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/roggi/full_loso"))
    ap.add_argument("--hard-from", default="kouprey", help="arm whose fold-mean cell map freezes the hard cohort")
    ap.add_argument("--early-years", type=int, default=0,
                    help="recompute only the first K target years; later years are copied from --compose-base, "
                         "after asserting the draws for those years are identical")
    ap.add_argument("--compose-base", default=None)
    ap.add_argument("--base-seed", type=int, default=None,
                    help="seed of the compose base (default: --seed). With a different seed the later years "
                         "come from another seed's draws: a paired check of the early-year effect, not an exact arm")
    args = ap.parse_args()
    arms = json.loads(args.arms)
    folds = args.folds.split(",")
    args.out.mkdir(parents=True, exist_ok=True)
    n_cells = MF.NLAT * len(range(0, N_LON, args.lon_stride))
    chunks = [(c, min(c + args.chunk, n_cells)) for c in range(0, n_cells, args.chunk)]

    P = R.prepare(Path("data/lite"))
    F = prepare_full(args.cache, args.lon_stride, args.workers, chunks, args.out)
    cols = F["cols"]
    hard_file = Path(f"experiments/roggi/hard_cells_full_stride{args.lon_stride}.json")
    hard = None
    if hard_file.exists():
        hard = np.zeros(n_cells, bool)
        hard[json.loads(hard_file.read_text())["cells_flat"]] = True

    res_path = args.out / f"results_stride{args.lon_stride}.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    for name, cfg in arms.items():
        tag = f"{name}@s{args.seed}"
        t0 = time.time()
        per, maps = {}, []
        for f in folds:
            pred_file = args.out / f"pred_{f}_{name}_s{args.seed}_stride{args.lon_stride}.npz"
            lite_ctx, info = R.fold_context(P, f, [s for s in R.SSPS if s != f], tuple(cfg.get("taus", (4.0, 100.0))))
            if pred_file.exists():
                z = np.load(pred_file)
                pred = {k: z[k] for k in INDEX_ORDER}
            else:
                pool = S.build_pool(lite_ctx, P["so2"])
                draws, draws_pr, pinfo = arm_draws(cfg, lite_ctx, pool, P, F, args.seed)
                if "anchor" in pinfo:
                    R.log(f"  {tag} {f} anchor: {pinfo['anchor']}")
                K = args.early_years
                if K:
                    bseed = args.seed if args.base_seed is None else args.base_seed
                    base_cfg = results[f"{args.compose_base}@s{bseed}"]["cfg"]
                    if {k: v for k, v in base_cfg.items() if k not in ("early", "anchor")} != \
                            {k: v for k, v in cfg.items() if k not in ("early", "anchor")}:
                        raise ValueError("compose base must differ from the arm only in early/anchor")
                    bd, _, _ = arm_draws(base_cfg, lite_ctx, pool, P, F, args.seed)
                    if bseed == args.seed and not np.array_equal(bd[:, K:], draws[:, K:]):
                        raise ValueError("draws after the early years differ from the base; cannot compose")
                    head = predict(F, lite_ctx, pool, draws[:, :K], fold_patterns(F, lite_ctx), chunks,
                                   args.workers, None if draws_pr is None else draws_pr[:, :K])
                    zb = np.load(args.out / f"pred_{f}_{args.compose_base}_s{bseed}_stride{args.lon_stride}.npz")
                    pred = {k: np.concatenate([head[k], zb[k][K:]]) for k in INDEX_ORDER}
                else:
                    pred = predict(F, lite_ctx, pool, draws, fold_patterns(F, lite_ctx), chunks, args.workers,
                                   draws_pr)
                np.savez_compressed(pred_file, **pred)
            s, cm = score(pred, F["truth"][f], cols, hard)
            maps.append(cm)
            per[f] = s
            R.log(f"  {tag} {f}: {s['score']:.4f} ({time.time() - t0:.0f}s)")
        if hard is None and name == args.hard_from and len(folds) == 3:
            fold_mean = np.nanmean(np.stack(maps), axis=0)
            land = MF.land(cols) & np.isfinite(fold_mean)
            idx_land = np.flatnonzero(land)
            worst = idx_land[np.argsort(fold_mean[idx_land])[: max(1, len(idx_land) // 10)]]
            hard_file.write_text(json.dumps({"source": f"{tag} full-res LOSO stride {args.lon_stride}, "
                                             "worst-decile land cells by fold-mean index-mean nNSE",
                                             "cells_flat": sorted(int(i) for i in worst)}))
            hard = np.zeros(n_cells, bool)
            hard[worst] = True
            for f in folds:  # rescore with the cohort now frozen
                z = np.load(args.out / f"pred_{f}_{name}_s{args.seed}_stride{args.lon_stride}.npz")
                per[f], _ = score({k: z[k] for k in INDEX_ORDER}, F["truth"][f], cols, hard)
        sc = [per[f]["score"] for f in folds]
        results[tag] = {"cfg": cfg, "seed": args.seed, "folds": per, "mean": float(np.mean(sc)),
                        "std": float(np.std(sc)),
                        "hard": float(np.mean([per[f].get("hard", np.nan) for f in folds])),
                        "typical": float(np.mean([per[f].get("typical", np.nan) for f in folds]))}
        res_path.write_text(json.dumps(results, default=float, indent=1))
        r = results[tag]
        R.log(f"{tag:18s} mean={r['mean']:.4f} ±{r['std']:.4f}  "
              + " ".join(f"{f[3:]}={per[f]['score']:.4f}" for f in folds)
              + f"  hard={r['hard']:.4f} typ={r['typical']:.4f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
