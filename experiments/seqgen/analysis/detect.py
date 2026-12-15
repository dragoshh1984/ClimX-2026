"""ANALYSIS ONLY — is the forced change of wet/dry persistence detectable, and is it something the existing donor
pipelines cannot already produce?

Wet = pr >= 1 mm/day (ETCCDI). Per (scenario-year, season, land cell) from the cached TRUE daily pr
(outputs/tformer/cache, 6963 stride-4 land cells): first-order transition counts. Rows: historical 1950-2014 and the
three SSPs 2015-2100. Forcing level per year: 21-y smoothed true GMT (P["gsm"]).

A first-order two-state chain is fixed by two numbers. We use
  pi = wet-day frequency,   r1 = p11 - p01 (lag-1 autocorrelation of the wet/dry indicator)
because a monotone amount map (the quantile maps in v10 and the analog arm) moves pi but has no handle on r1:
r1 is "persistence at fixed frequency" and is the part only a sequence model can change.

Reports (per AR6 region, counts pooled over the region's cells, region-equal summaries):
  (1) slope of pi, r1 on GMT over all rows, with z from the year-residual sd (lag-1 autocorrelation corrected);
      the same with GMT shuffled in 20-y blocks as a null.
  (2) score relevance: forced change of r1 between 1.0 K and the SSP5-8.5 2081-2100 level, converted into the
      implied change of log mean dry-spell length at fixed pi (dlnLd = dr1 / (1 - r1)), relative to the
      interannual sd of log CDD (truth, same region): if the ratio is << 0.1 sd, a model that ignores it loses < 0.01 sd²
      of nNSE on CDD.
  (3) pathway at equal warming: per region, mean residual (from the pooled fit) of each SSP's years inside the GMT
      window covered by all three SSPs, against the residual sd / sqrt(n_eff).
  (4) Gate #0 against idxfit v10 (fold predictions): per cell, CDD / CWD error of v10 in the last 30 years minus
      the first 30 years (trend error) regressed on the r1-implied log-spell change predicted from the fold's
      TRAINING scenarios only, with a cell-shuffle control.
Writes experiments/seqgen/analysis/detect.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_roggi as R  # noqa: E402

CACHE = ROOT / "outputs/tformer/cache"
OUT = ROOT / "experiments/seqgen/analysis"
SSPS = ("ssp126", "ssp370", "ssp585")
N_HIST, H0 = 165, 100                       # historical rows used: 1950-2014
SEASON_OF_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])     # DJF MAM JJA SON
DOY_SEASON = SEASON_OF_MONTH[np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])]
V10 = ROOT / ("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3"
              "_pen10_n729_gmtsm21_cal364_s0")


def year_counts(pr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pr (365, C) -> counts (4 seasons, 4: n_prev_dry, n_dry_wet, n_prev_wet, n_wet_wet, C), CDD (C,), CWD (C,)."""
    w = pr >= 1.0
    a, b = w[:-1], w[1:]
    s = DOY_SEASON[1:]
    out = np.zeros((4, 4, w.shape[1]), np.float32)
    for k in range(4):
        m = s == k
        aa, bb = a[m], b[m]
        out[k] = np.stack([(~aa).sum(0), (~aa & bb).sum(0), aa.sum(0), (aa & bb).sum(0)])
    run_d = np.zeros(w.shape[1], np.int32)
    run_w = np.zeros(w.shape[1], np.int32)
    cdd = np.zeros(w.shape[1], np.int32)
    cwd = np.zeros(w.shape[1], np.int32)
    for d in range(w.shape[0]):
        run_d = np.where(w[d], 0, run_d + 1)
        run_w = np.where(w[d], run_w + 1, 0)
        np.maximum(cdd, run_d, out=cdd)
        np.maximum(cwd, run_w, out=cwd)
    return out, cdd, cwd


def load_counts() -> dict:
    f = OUT / "counts.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    res = {}
    for key in ("hist",) + SSPS:
        pr = np.load(CACHE / f"daily_{key}_pr.npy", mmap_mode="r")
        ys = range(H0, N_HIST) if key == "hist" else range(pr.shape[0])
        cs, cd, cw = zip(*(year_counts(np.asarray(pr[u])) for u in ys))
        res[f"c_{key}"], res[f"cdd_{key}"], res[f"cwd_{key}"] = np.stack(cs), np.stack(cd), np.stack(cw)
        print(f"{key}: {len(ys)} years", file=sys.stderr, flush=True)
    np.savez_compressed(f, **res)
    return res


def pi_r1(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """c (..., 4, X) counts -> pi, r1 (..., X)."""
    n0, n01, n1, n11 = (c[..., i, :] for i in range(4))
    p01 = n01 / np.maximum(n0, 1)
    p11 = n11 / np.maximum(n1, 1)
    return (n01 + n11) / np.maximum(n0 + n1, 1), p11 - p01


def ols_z(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y (N, X), x (N,) -> slope, z with an AR(1)-corrected effective sample size of the residuals."""
    xc = x - x.mean()
    b = (xc[:, None] * (y - y.mean(0))).sum(0) / (xc ** 2).sum()
    e = y - y.mean(0) - xc[:, None] * b
    rho = np.clip((e[1:] * e[:-1]).sum(0) / np.maximum((e ** 2).sum(0), 1e-12), 0, 0.95)
    n_eff = len(x) * (1 - rho) / (1 + rho)
    se = np.sqrt((e ** 2).sum(0) / (len(x) - 2) / (xc ** 2).sum() * len(x) / n_eff)
    return b, b / np.maximum(se, 1e-12)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE / "cells.npz")
    region = z["region"].astype(int)
    regs = np.unique(region)
    onehot = (region[:, None] == regs[None]).astype(np.float32)       # (C, Rg)
    P = R.prepare(ROOT / "data/lite")
    g = {"hist": P["gsm"]["ssp126"][H0:N_HIST]} | {s: P["gsm"][s][N_HIST:] for s in SSPS}
    D = load_counts()
    keys = ("hist",) + SSPS
    creg = {k: D[f"c_{k}"] @ onehot for k in keys}                    # (Y, 4 seasons, 4, Rg)
    # annual counts too (season axis summed)
    rows_c = np.concatenate([creg[k] for k in keys])                  # (N, 4, 4, Rg)
    rows_g = np.concatenate([g[k] for k in keys])
    rows_lab = np.concatenate([np.full(len(g[k]), i) for i, k in enumerate(keys)])
    res: dict = {"n_rows": int(len(rows_g)), "regions": int(len(regs))}

    # (1) forced slopes and nulls
    rng = np.random.default_rng(0)
    seasons = ("DJF", "MAM", "JJA", "SON", "ANN")
    pr_all = {}
    for si, sname in enumerate(seasons):
        c = rows_c.sum(1) if sname == "ANN" else rows_c[:, si]
        pi, r1 = pi_r1(c)
        pr_all[sname] = (pi, r1)
        out = {}
        for nm, y in (("pi", pi), ("r1", r1)):
            b, zz = ols_z(y, rows_g)
            nulls = []
            for _ in range(50):                                        # GMT shuffled in 20-y blocks within each run
                gp = rows_g.copy()
                for lab in range(len(keys)):
                    ix = np.flatnonzero(rows_lab == lab)
                    blocks = [ix[i:i + 20] for i in range(0, len(ix), 20)]
                    perm = rng.permutation(len(blocks))
                    gp[ix] = np.concatenate([rows_g[blocks[p]] for p in perm])
                nulls.append(np.mean(np.abs(ols_z(y, gp)[1]) > 3))
            out[nm] = {"slope_per_K_median_abs": float(np.median(np.abs(b))),
                       "slope_per_K_region_mean": float(b.mean()),
                       "frac_regions_abs_z_gt3": float(np.mean(np.abs(zz) > 3)),
                       "null_frac_abs_z_gt3_mean": float(np.mean(nulls)),
                       "top5": sorted([(int(regs[i]), round(float(b[i]), 4), round(float(zz[i]), 1))
                                       for i in np.argsort(-np.abs(zz))[:5]], key=lambda t: -abs(t[2]))}
        res.setdefault("slopes", {})[sname] = out
        print(sname, json.dumps(out), file=sys.stderr, flush=True)

    # (2) score relevance: forced r1 change 1.0 K -> SSP5-8.5 2081-2100 level, as log dry-spell change / sd(log CDD)
    pi, r1 = pr_all["ANN"]
    b_r1, z_r1 = ols_z(r1, rows_g)
    b_pi, _ = ols_z(pi, rows_g)
    g_late = float(g["ssp585"][-20:].mean())
    dG = g_late - 1.0
    r1_bar = r1.mean(0)
    dln_ld_persist = b_r1 * dG / (1 - r1_bar)                          # at fixed pi
    p01_bar = (pi * (1 - r1)).mean(0)
    dln_ld_total = -np.log(np.maximum((pi.mean(0) + b_pi * dG) * (1 - (r1_bar + b_r1 * dG)), 1e-4) / p01_bar)
    cdd_reg = {k: (D[f"cdd_{k}"] @ onehot) / onehot.sum(0) for k in keys}
    lcdd = np.log(np.maximum(np.concatenate([D[f"cdd_{k}"] for k in SSPS]), 1))       # (258, C)
    sd_lcdd_cell = np.concatenate([lcdd[i * 86:(i + 1) * 86] - lcdd[i * 86:(i + 1) * 86].mean(0)
                                   for i in range(3)]).std(0)          # interannual sd of log CDD per cell
    sd_lcdd = (sd_lcdd_cell @ onehot) / onehot.sum(0)
    ratio = dln_ld_persist / sd_lcdd
    res["relevance"] = {
        "g_late_ssp585": g_late, "dG": dG,
        "dln_dryspell_from_r1_median_abs": float(np.median(np.abs(dln_ld_persist))),
        "dln_dryspell_total_median_abs": float(np.median(np.abs(dln_ld_total))),
        "sd_log_cdd_cell_median": float(np.median(sd_lcdd)),
        "ratio_r1_part_to_sd_median_abs": float(np.median(np.abs(ratio))),
        "ratio_r1_part_to_sd_max_abs": float(np.max(np.abs(ratio))),
        "nnse_cost_if_ignored_mean_sd2_late": float(np.mean(ratio ** 2)),
        "per_region": {int(regs[i]): [round(float(b_r1[i]), 4), round(float(z_r1[i]), 1),
                                      round(float(dln_ld_persist[i]), 3), round(float(ratio[i]), 2)]
                       for i in np.argsort(-np.abs(ratio))[:12]}}
    print("relevance", json.dumps(res["relevance"]), file=sys.stderr, flush=True)

    # (3) pathway at equal warming: window covered by all three SSPs
    lo, hi = 1.0, 1.35
    for nm, y in (("pi", pi), ("r1", r1)):
        A = np.stack([np.ones_like(rows_g), rows_g], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        e = y - A @ coef
        out = {}
        for i, s in enumerate(SSPS):
            m = (rows_lab == i + 1) & (rows_g >= lo) & (rows_g <= hi)
            n = int(m.sum())
            rho = np.clip(np.mean([np.corrcoef(e[m][1:, j], e[m][:-1, j])[0, 1] for j in range(e.shape[1])]), 0, 0.9)
            se = e[m].std(0) / np.sqrt(n * (1 - rho) / (1 + rho))
            zz = e[m].mean(0) / se
            out[s] = {"n_years": n, "frac_regions_abs_z_gt3": float(np.mean(np.abs(zz) > 3)),
                      "rms_z": float(np.sqrt(np.mean(zz ** 2)))}
        res.setdefault("pathway_window_1.0_1.35K", {})[nm] = out
    print("pathway", json.dumps(res["pathway_window_1.0_1.35K"]), file=sys.stderr, flush=True)

    # (4) Gate #0 on v10: trend error of CDD / CWD per cell vs the r1-implied change predicted from training rows only
    land_idx = z["land_idx"]
    gate = {}
    for fold in SSPS:
        tr = [i for i, k in enumerate(keys) if k != fold]
        msk = np.isin(rows_lab, tr)
        # per-cell r1 slope from training rows (cell level, annual)
        cc = np.concatenate([D[f"c_{k}"] for k in keys if k != fold]).sum(1)          # (N, 4, C)
        gg = np.concatenate([g[k] for k in keys if k != fold])
        pi_c, r1_c = pi_r1(cc)
        b_c, _ = ols_z(r1_c, gg)
        dg_fold = float(g[fold][-30:].mean() - g[fold][:30].mean())
        sig = b_c * dg_fold / (1 - r1_c.mean(0))                                       # predicted dln(spell)
        pv = np.load(V10 / fold / f"pred_{fold}.npz")
        tv = np.load(ROOT / f"outputs/roggi/full_loso/truth_{fold}_stride4.npz")
        out = {}
        for idx, sgn in (("CDD", 1.0), ("CWD", 1.0)):   # higher r1 at fixed pi lengthens both
            p, t = pv[idx][:, land_idx], tv[idx][:, land_idx]
            lvl = np.maximum(t.mean(0), 1.0)
            err = ((t[-30:] - p[-30:]).mean(0) - (t[:30] - p[:30]).mean(0)) / lvl     # relative trend error
            x = sgn * sig
            ok = np.isfinite(err) & np.isfinite(x)
            r = float(np.corrcoef(err[ok], x[ok])[0, 1])
            ctrl = [float(np.corrcoef(err[ok], rng.permutation(x[ok]))[0, 1]) for _ in range(200)]
            # regional version (region means of both)
            er = (np.where(ok, err, 0) @ onehot) / (ok.astype(float) @ onehot)
            xr = (np.where(ok, x, 0) @ onehot) / (ok.astype(float) @ onehot)
            ctrl_r = [float(np.corrcoef(er, rng.permutation(xr))[0, 1]) for _ in range(500)]
            out[idx] = {"r_cell": r, "ctrl_sd": float(np.std(ctrl)), "r_region": float(np.corrcoef(er, xr)[0, 1]),
                        "ctrl_sd_region": float(np.std(ctrl_r)),
                        "rms_rel_trend_err": float(np.sqrt(np.mean(err[ok] ** 2))),
                        "rms_signal": float(np.sqrt(np.mean(x[ok] ** 2)))}
        gate[fold] = out | {"dG_late_minus_early": dg_fold}
        print("gate", fold, json.dumps(gate[fold]), file=sys.stderr, flush=True)
    res["gate0_v10"] = gate
    (OUT / "detect.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
