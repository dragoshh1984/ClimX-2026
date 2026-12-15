"""ANALYSIS ONLY (uses held-out truth; never a submission path): three CPU diagnostics of the qshift forced-response
model (research items 5, 8, 2 of experiments/research/SYNTHESIS.md), all on the current best arm's shift model
(spec g+g2+gslow+co2+gaer+aer, Ghat fitted to the 21-y GMT = `_gmtsm21`), per LOSO fold, in model-space quantiles.

  timing   Error split pattern vs timing (Wells 2023). Per cell and variable, annual mean over months and levels of
           pred and of the true forced response (21-y smoothed truth), 2015-2080. Share of the MSE removed by fitting,
           per cell: an offset; offset + amplitude (y ~ b + a*p); offset + lag (y(t) ~ b + p(t - tau), |tau| <= 20 y);
           offset + amplitude + lag. Cross-fold correlation of the fitted per-cell amplitude and lag maps (a structural
           per-cell property repeats across scenarios; a fit to the truth's noise does not), with a within-latitude-band
           cell-permutation control.
  rank     Reduced-rank truncation of the coefficient maps B (C, p, E): weighted SVD over cells of B scaled per target
           column, keep k spatial components, intercept re-centred (A_k = A + zbar (B - B_k)); held-out error vs the
           true forced response with the SHIFT_DIAG estimator; captured = 1 - err / err(g).
  bcgate   Gate #0 for porting a per-cell static correction (`_bc`) to qshift: the fold model's in-sample error map
           on each TRAINING SSP (time mean 2015-2100 of pred - raw truth quantiles) vs its held-out error map (pred -
           true forced response), correlated across cells per variable, with a within-latitude-band permutation control;
           plus the held-out error left after subtracting w * the mean training-SSP map (w = 0.5, 1).
           Index level (cross-fold, caveat: each fold's model saw the other folds' truth): correlation of the per-cell
           time-mean index error maps of the scored LOSO runs between folds.

Writes outputs/tformer/shift/analysis_<what>.json and prints markdown tables.
Usage: uv run python scripts/shift_analysis.py [--what timing,rank,bcgate] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
import shift_diag as SD  # noqa: E402
from climx import shift as SH  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

SPEC = "g+g2+gslow+co2+gaer+aer"
BEST_RUN = "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0"
VARS = ("tas", "tasmax", "tasmin", "pr")
N_S = 251 - R.N_HIST
WIN = 66          # 2015-2080 evaluation window of the timing split (lags reach 20 y back into the historical rows)
LAGS = np.arange(-20, 21)
OUT = Path("outputs/tformer/shift")


def wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float((x * w).sum() / w.sum())


def wcorr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    a, b = a - wmean(a, w), b - wmean(b, w)
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum() + 1e-30))


def band_perm(lat: np.ndarray, rng: np.random.Generator, width: float = 10.0) -> np.ndarray:
    """Cell permutation within latitude bands (keeps the zonal structure, breaks the regional pattern)."""
    perm = np.arange(len(lat))
    band = np.floor((lat + 90) / width).astype(int)
    for b in np.unique(band):
        idx = np.where(band == b)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def var_mean(q: np.ndarray, n_cells: int) -> np.ndarray:
    """(T, E, C) model-space quantiles -> (T, 4, C) mean over months and levels per variable."""
    return q.reshape(q.shape[0], 12, 4, -1, n_cells).mean(axis=(1, 3))


def load_fold(fold: str, smoke: bool, P: dict):
    F = RT.Fold(fold, Path("outputs/tformer/cache"), Path("data/full_cache"), P, torch.device("cpu"), smoke)
    Q = RT.QData(F, resid=False)
    X = RT.shift_X(F, SPEC)
    model, info = RT.shift_model_cached(F, Q, X, f"q_{SPEC}{RT.GMT_TAG}{TD.QLEVEL_TAG}")
    truth21 = SD.truth_smooth21(Q, fold)
    return F, Q, X, model, info, truth21


# ------------------------------------------------------------------ (a) timing vs pattern
def timing_split(F, X, model, truth21) -> dict:
    p_all = var_mean(model.predict(X[F.fold]), F.n_cells)               # (251, 4, C)
    y = var_mean(truth21, F.n_cells)[:WIN]                              # (WIN, 4, C)
    t0 = R.N_HIST
    p0 = p_all[t0:t0 + WIN]
    mse = ((p0 - y) ** 2).mean(0)                                       # (4, C)

    def resid_offset(p):
        d = (y - y.mean(0)) - (p - p.mean(0))
        return (d ** 2).mean(0)

    def resid_amp(p):
        pc, yc = p - p.mean(0), y - y.mean(0)
        a = (pc * yc).sum(0) / np.maximum((pc * pc).sum(0), 1e-12)
        return ((yc - a * pc) ** 2).mean(0), a

    off = resid_offset(p0)
    amp, a0 = resid_amp(p0)
    lag_best = np.full(mse.shape, np.inf)
    lagamp_best = np.full(mse.shape, np.inf)
    tau = np.zeros(mse.shape)
    for L in LAGS:
        pl = p_all[t0 - L:t0 - L + WIN]
        r1 = resid_offset(pl)
        r2, _ = resid_amp(pl)
        better = r1 < lag_best
        tau = np.where(better, L, tau)
        lag_best = np.minimum(lag_best, r1)
        lagamp_best = np.minimum(lagamp_best, r2)
    w = F.w
    out = {}
    for i, v in enumerate(VARS):
        tot = wmean(mse[i], w)
        out[v] = {"mse": tot, "share_offset": 1 - wmean(off[i], w) / tot, "share_off_amp": 1 - wmean(amp[i], w) / tot,
                  "share_off_lag": 1 - wmean(lag_best[i], w) / tot,
                  "share_off_amp_lag": 1 - wmean(lagamp_best[i], w) / tot,
                  "amp_median": float(np.median(a0[i])), "lag_median": float(np.median(tau[i])),
                  "lag_abs_mean": wmean(np.abs(tau[i]), w)}
    return {"summary": out, "amp_map": a0, "lag_map": tau}


# ------------------------------------------------------------------ (b) reduced rank
def rank_truncation(F, Q, X, model, truth21, ks: list[int]) -> dict:
    rows = TD.train_rows(F.train)
    Xr, Yr = RT.shift_rows(F, Q, X, rows)
    sd = np.maximum(Yr.std(axis=0), 1e-3)                               # (E, C)
    Z = (Xr - model.xm) / model.xs
    zbar = Z.mean(axis=0)                                               # (C, p)
    B = model.B.astype(np.float64)                                      # (C, p, E)
    n_c, p, n_e = B.shape
    col_sd = sd.mean(axis=1)                                            # (E,)
    sw = np.sqrt(F.w.astype(np.float64))[:, None]
    M = (B / col_sd[None, None, :]).reshape(n_c, p * n_e) * sw
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    Xf = X[F.fold][R.N_HIST:]
    out = {"sv_share": (S ** 2 / (S ** 2).sum())[:max(ks)].tolist(), "err": {}}
    for k in ks + [len(S)]:
        Mk = (U[:, :k] * S[:k]) @ Vt[:k]
        Bk = (Mk / sw).reshape(n_c, p, n_e) * col_sd[None, None, :]
        Ak = model.A + np.einsum("cp,cpe->ec", zbar, B - Bk)
        mk = SH.Ridge(model.xm, model.xs, Ak.astype(np.float32), Bk.astype(np.float32), model.lam)
        e = SH.weighted_err(mk.predict(Xf), truth21, sd, F.w)
        out["err"][str(k if k < len(S) else "full")] = float(e.mean())
    return out


# ------------------------------------------------------------------ (c) bc gate
def bc_gate(F, Q, X, model, truth21, rng: np.random.Generator) -> dict:
    rows = TD.train_rows(F.train)
    _, Yr = RT.shift_rows(F, Q, X, rows)
    sd = np.maximum(Yr.std(axis=0), 1e-3)                               # (E, C)
    held = ((model.predict(X[F.fold][R.N_HIST:]) - truth21) / sd[None]).mean(0)   # (E, C) standardized
    maps = {}
    for s in F.train:
        y = np.stack([Q.raw(s, u) for u in range(R.N_HIST, TD.N_ALL)]).reshape(N_S, -1, F.n_cells)
        maps[s] = ((model.predict(X[s][R.N_HIST:]) - y) / sd[None]).mean(0)
    tr_mean = np.mean([maps[s] for s in F.train], axis=0)
    hv = held.reshape(12, 4, -1, F.n_cells)
    out = {}
    perms = [band_perm(F.lat, rng) for _ in range(20)]
    for i, v in enumerate(VARS):
        h = hv[:, i].mean(axis=(0, 1))
        r = {}
        for s in F.train + ["mean"]:
            m = (tr_mean if s == "mean" else maps[s]).reshape(12, 4, -1, F.n_cells)[:, i].mean(axis=(0, 1))
            r[f"corr_{s}"] = wcorr(m, h, F.w)
            if s == "mean":
                r["corr_ctl_abs_max"] = max(abs(wcorr(m[pp], h, F.w)) for pp in perms)
        # full-E error left after subtracting w * training map (per element, not per var mean)
        hs = hv[:, i]
        ms = tr_mean.reshape(12, 4, -1, F.n_cells)[:, i]
        wv = F.w[None, None]
        base = float((hs ** 2 * wv).mean() / F.w.mean())
        for wt in (0.5, 1.0):
            r[f"mse_left_w{wt}"] = float(((hs - wt * ms) ** 2 * wv).mean() / F.w.mean()) / base
        r["held_bias_sq_share"] = base
        out[v] = r
    return out


def index_cross_fold(rng: np.random.Generator) -> dict:
    """Per-cell time-mean index error maps of the best run's LOSO predictions, correlated between folds (land cells)."""
    runs = Path("outputs/tformer/runs") / BEST_RUN
    land = np.load("outputs/tformer/cache/cells.npz")
    flat = land["land_idx"]
    lat = land["lat"]
    w = land["coslat"].astype(np.float64)
    err = {}
    for f in R.SSPS:
        pred = np.load(runs / f / f"pred_{f}.npz")
        truth = np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz")
        err[f] = {}
        for k in INDEX_ORDER:
            t = truth[k][:, flat].astype(np.float64)
            d = pred[k][:, flat].astype(np.float64) - t
            s = np.nanstd(t, axis=0)
            err[f][k] = np.nanmean(d, axis=0) / np.maximum(s, 1e-6)
    out = {}
    for k in INDEX_ORDER:
        r = {}
        for a, b in (("ssp126", "ssp370"), ("ssp126", "ssp585"), ("ssp370", "ssp585")):
            x, y = err[a][k], err[b][k]
            ok = np.isfinite(x) & np.isfinite(y)
            r[f"{a[3:]}-{b[3:]}"] = wcorr(x[ok], y[ok], w[ok])
        x, y = err["ssp126"][k], 0.5 * (err["ssp370"][k] + err["ssp585"][k])
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, wk = x[ok], y[ok], w[ok]
        r["126-mean"] = wcorr(x, y, wk)
        r["ctl_abs_max"] = max(abs(wcorr(x[band_perm(lat[ok], rng)], y, wk)) for _ in range(20))
        r["bias_rms_126"] = float(np.sqrt(np.mean(x ** 2)))
        out[k] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="timing,rank,bcgate")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    what = args.what.split(",")
    RT.GMT_TARGET = "gsm"
    RT.GMT_TAG += "_gmtsm21"
    P = R.prepare(Path("data/lite"))
    rng = np.random.default_rng(0)
    res: dict = {w: {} for w in what}
    lagmaps, ampmaps = {}, {}
    ks = [1, 2, 3, 5, 10, 20, 50, 100, 200]
    lat_ref = w_ref = None
    for fold in R.SSPS:
        F, Q, X, model, info, truth21 = load_fold(fold, args.smoke, P)
        lat_ref, w_ref = F.lat, F.w
        RT.log(f"{fold}: model lam {info['lam']}")
        if "timing" in what:
            t = timing_split(F, X, model, truth21)
            res["timing"][fold] = t["summary"]
            lagmaps[fold], ampmaps[fold] = t["lag_map"], t["amp_map"]
            RT.log(f"  timing {json.dumps({v: {k: round(x, 3) for k, x in d.items()} for v, d in t['summary'].items()})}")
        if "rank" in what:
            g_model, _ = RT.shift_fit(F, Q, RT.shift_X(F, "g"), lam=0.0)
            sd = np.maximum(RT.shift_rows(F, Q, X, TD.train_rows(F.train))[1].std(axis=0), 1e-3)
            err_g = float(SH.weighted_err(g_model.predict(RT.shift_X(F, "g")[fold][R.N_HIST:]), truth21, sd, F.w).mean())
            r = rank_truncation(F, Q, X, model, truth21, ks)
            r["err_g"] = err_g
            r["captured"] = {k: 1 - e / err_g for k, e in r["err"].items()}
            res["rank"][fold] = r
            RT.log(f"  rank captured {json.dumps({k: round(v, 4) for k, v in r['captured'].items()})}")
            # same truncation on the plain pattern-scaling model (g only)
            rg = rank_truncation(F, Q, RT.shift_X(F, "g"), g_model, truth21, ks)
            res["rank"][fold]["captured_g_only"] = {k: 1 - e / err_g for k, e in rg["err"].items()}
            RT.log(f"  rank (g only) captured {json.dumps({k: round(v, 4) for k, v in res['rank'][fold]['captured_g_only'].items()})}")
        if "bcgate" in what:
            res["bcgate"][fold] = bc_gate(F, Q, X, model, truth21, rng)
            RT.log(f"  bcgate {json.dumps(res['bcgate'][fold])}")
        del F, Q, X, model, truth21
    if "timing" in what:
        cons = {}
        for i, v in enumerate(VARS):
            c = {}
            for a, b in (("ssp126", "ssp370"), ("ssp126", "ssp585"), ("ssp370", "ssp585")):
                c[f"lag_{a[3:]}-{b[3:]}"] = wcorr(lagmaps[a][i], lagmaps[b][i], w_ref)
                c[f"amp_{a[3:]}-{b[3:]}"] = wcorr(ampmaps[a][i], ampmaps[b][i], w_ref)
            perms = [band_perm(lat_ref, rng) for _ in range(20)]
            c["lag_ctl_abs_max"] = max(abs(wcorr(lagmaps["ssp126"][i][pp], lagmaps["ssp370"][i], w_ref)) for pp in perms)
            c["amp_ctl_abs_max"] = max(abs(wcorr(ampmaps["ssp126"][i][pp], ampmaps["ssp370"][i], w_ref)) for pp in perms)
            cons[v] = c
        res["timing"]["cross_fold"] = cons
        RT.log(f"timing cross-fold {json.dumps(cons)}")
    if "bcgate" in what and not args.smoke:
        res["bcgate"]["index_cross_fold"] = index_cross_fold(rng)
        RT.log(f"bcgate index cross-fold {json.dumps(res['bcgate']['index_cross_fold'])}")
    out = Path("outputs/smoke_runs/shift") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    for w in what:
        (out / f"analysis_{w}.json").write_text(json.dumps(res[w], indent=1, default=float))
    RT.log(f"wrote {out}/analysis_*.json")


if __name__ == "__main__":
    main()
