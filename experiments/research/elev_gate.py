"""Gate #0 for the public-elevation cell descriptor (ruling 766102, ETOPO 2022): does elevation explain v13's held-out
index error? Analysis only (the cross-fold bias correction below is a sizing tool, never a submission method: rule 2).

Per fold and index, on the scored land cells (AR6 mask, valid), three error maps:
  bias  = mean_t(pred - truth) / sd_t(truth)                    signed, in interannual-sd units
  trend = (slope(pred) - slope(truth)) * 85 / sd_t(truth)       signed, 2015->2100 trend difference in sd units
  loss  = 1 - nNSE(cell)                                         the metric's own cell loss
Weighted least squares (cos-lat weights) on
  E = elevation block (log1p mean, log1p std, log1p range, frac>1000 m, frac>2000 m [+ E x near-threshold])
  B = baseline descriptors the pooled response already sees (position Fourier features + the 6 standardized statics)
Statistics: R2(E) alone and dR2 = R2(B+E) - R2(B). Controls (N_CTRL draws each): E permuted within AR6 region, and E
rolled by a random longitude shift (>= 45 deg). z = (true - control mean) / control sd; 'pass' = true above every
draw of BOTH controls.
Score-unit sizing (in-fold oracle upper bound, sd-unit fit): elev_gate_oracle.py. A raw-unit / cross-fold bias transfer
was tried first and removed: raw units wreck near-zero-variance cells (FD in the tropics), and the bias pattern does
not transfer between folds (every map, controls included, lost 0.02-0.08)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/babi/projects/ClimX-2026")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import full_loso as FL  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402
from climx.poolresp import cell_descriptors  # noqa: E402

V13 = ROOT / ("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_"
              "prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0")
ELEV = ROOT / "data/external/elevation/elev_noresm_stride4.npz"
OUT = ROOT / "experiments/research/elev_gate.json"
FOLDS = ("ssp126", "ssp370", "ssp585")
THR_IDX = {"FD": 365, "ID": 365, "SU": 365, "TR": 365, "GSL": 365}   # day-count indices with a hard threshold
N_CTRL = 30
COLS = np.arange(0, 288, 4)
LAND = MF.land(COLS)
LI = np.flatnonzero(LAND)
RNG = np.random.default_rng(0)


def elev_block(z: dict, idx: np.ndarray) -> np.ndarray:
    f = [np.log1p(z["elev_mean"]), np.log1p(z["elev_std"]), np.log1p(z["elev_range"]), z["frac_gt1000"], z["frac_gt2000"]]
    x = np.stack([a[idx] for a in f], 1).astype(np.float64)
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-9)


def wls_r2(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    xa = np.column_stack([np.ones(len(y)), x])
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(xa * sw[:, None], y * sw, rcond=None)[0]
    r = y - xa @ beta
    ybar = (w * y).sum() / w.sum()
    return 1.0 - (w * r * r).sum() / (w * (y - ybar) ** 2).sum()


def stats(y: np.ndarray, w: np.ndarray, base: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    return wls_r2(e, y, w), wls_r2(np.column_stack([base, e]), y, w) - wls_r2(base, y, w)


def controls(e_land: np.ndarray, region: np.ndarray, e_grid_fn) -> list[tuple[str, np.ndarray]]:
    out = []
    for _ in range(N_CTRL):
        perm = np.arange(len(e_land))
        for r in np.unique(region):
            m = np.flatnonzero(region == r)
            perm[m] = RNG.permutation(m)
        out.append(("region_shuffle", e_land[perm]))
    for _ in range(N_CTRL):
        out.append(("lon_roll", e_grid_fn(int(RNG.integers(9, 64)))))
    return out


def main() -> None:
    z = dict(np.load(ELEV))
    cz = np.load(ROOT / "outputs/tformer/cache/cells.npz")
    if not np.array_equal(cz["land_idx"], LI):
        raise ValueError("tformer cache land cells differ from the AR6 land mask")
    region = cz["region"].astype(int)
    base = cell_descriptors(cz["lat"], cz["lon"], np.load(ROOT / "outputs/tformer/cache/statics.npz")["x"]).astype(np.float64)
    w = cz["coslat"].astype(np.float64)
    e_true = elev_block(z, LI)

    def e_roll(shift: int) -> np.ndarray:
        g = {k: np.roll(np.asarray(v).reshape(MF.NLAT, len(COLS)), shift, axis=1).ravel() for k, v in z.items()
             if k in ("elev_mean", "elev_std", "elev_range", "frac_gt1000", "frac_gt2000")}
        return elev_block(g, LI)

    ctrl = controls(e_true, region, e_roll)
    res: dict = {"n_ctrl": N_CTRL, "folds": {}}
    errs = {}
    for f in FOLDS:
        truth = dict(np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz"))
        pred = dict(np.load(V13 / f / f"pred_{f}.npz"))
        yrs = np.arange(86, dtype=np.float64) - 42.5
        fold_res = {}
        loss_maps = []
        errs[f] = {}
        for k in INDEX_ORDER:
            t, p = truth[k][:, LI].astype(np.float64), pred[k][:, LI].astype(np.float64)
            sd = t.std(0)
            nn, valid = MF.cell_nnse(t, p)
            ok = valid & np.isfinite(nn)
            sdv = np.where(ok, sd, 1.0)
            bias_raw = (p - t).mean(0)
            slope = lambda a: (yrs[:, None] * (a - a.mean(0))).sum(0) / (yrs ** 2).sum()  # noqa: E731
            tgt = {"bias": bias_raw / sdv, "trend": (slope(p) - slope(t)) * 85 / sdv, "loss": 1 - nn}
            errs[f][k] = {"bias_raw": bias_raw, "ok": ok}
            loss_maps.append(np.where(ok, 1 - nn, np.nan))
            e_t, b_k, c_k = e_true, base, ctrl
            if k in THR_IDX:
                # near-threshold cells: the truth's mean day count neither ~0 nor saturated (5%-95% of the year)
                mt = t.mean(0) / THR_IDX[k]
                near = ((mt > 0.05) & (mt < 0.95)).astype(np.float64)
                b_k = np.column_stack([base, near])
                e_t = np.column_stack([e_true, e_true * near[:, None]])
                c_k = [(n_, np.column_stack([e_, e_ * near[:, None]])) for n_, e_ in ctrl]
            row = {}
            for name, y in tgt.items():
                y_, w_, b_, et_ = y[ok], w[ok], b_k[ok], e_t[ok]
                r2, dr2 = stats(y_, w_, b_, et_)
                cs = {"region_shuffle": [], "lon_roll": []}
                for cn, ce in c_k:
                    cs[cn].append(stats(y_, w_, b_, ce[ok]))
                row[name] = {"r2": r2, "dr2": dr2}
                for cn, v in cs.items():
                    v = np.array(v)
                    row[name][cn] = {"r2_mean": float(v[:, 0].mean()), "r2_max": float(v[:, 0].max()),
                                     "dr2_mean": float(v[:, 1].mean()), "dr2_max": float(v[:, 1].max()),
                                     "z_r2": float((r2 - v[:, 0].mean()) / max(v[:, 0].std(), 1e-12)),
                                     "z_dr2": float((dr2 - v[:, 1].mean()) / max(v[:, 1].std(), 1e-12))}
                row[name]["pass_dr2"] = bool(all(dr2 > row[name][cn]["dr2_max"] for cn in cs))
                row[name]["pass_r2"] = bool(all(r2 > row[name][cn]["r2_max"] for cn in cs))
            fold_res[k] = row
            print(f, k, " ".join(f"{n}: R2 {row[n]['r2']:.3f} dR2 {row[n]['dr2']:.4f} "
                                  f"(ctrl dR2 rs {row[n]['region_shuffle']['dr2_mean']:.4f}/{row[n]['region_shuffle']['dr2_max']:.4f} "
                                  f"roll {row[n]['lon_roll']['dr2_mean']:.4f}/{row[n]['lon_roll']['dr2_max']:.4f}) "
                                  f"{'P' if row[n]['pass_dr2'] else '-'}" for n in tgt), flush=True)
        # the cell-mean loss over the 15 indices (what the hard / typical cohorts are built from)
        y = np.nanmean(np.stack(loss_maps), 0)
        ok = np.isfinite(y)
        r2, dr2 = stats(y[ok], w[ok], base[ok], e_true[ok])
        cv = np.array([stats(y[ok], w[ok], base[ok], ce[ok]) for _, ce in ctrl])
        fold_res["_cellmean_loss"] = {"r2": r2, "dr2": dr2, "ctrl_r2_max": float(cv[:, 0].max()),
                                      "ctrl_dr2_max": float(cv[:, 1].max()), "ctrl_dr2_mean": float(cv[:, 1].mean())}
        print(f, "cell-mean loss", fold_res["_cellmean_loss"], flush=True)
        res["folds"][f] = fold_res

    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
