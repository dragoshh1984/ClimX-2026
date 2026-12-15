"""ANALYSIS ONLY — why does seqgen under-reproduce the SSP3-7.0 wet-frequency trend (+0.0005 vs truth +0.0019)?

Per AR6 region, annual wet-day frequency (pr >= 1 mm) from the cached TRUE transition counts. Outer fold SSP3-7.0:
training rows = historical 1950-2014 + SSP1-2.6 + SSP5-8.5. Fit per region on training rows only:
  (G)    pi = a + b G
  (G+X)  pi = a + b G + c X     (X = seqgen's SO2 extra predictor, orthogonal to G on training rows)
and predict SSP3-7.0's change 2071-2100 minus 2015-2044 (forced G / X from the analog forcing state, fold ssp370).
Compare with the truth change per region (region-equal mean and correlation across regions), and with the land-mean
seqgen v2 change (+0.0005). If (G+X) reproduces the truth change but (G) does not, the aerosol term is the missing
piece for occurrence; if neither does, the change is not a function of these predictors on training rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_analog as RA  # noqa: E402
import run_seqgen as RS  # noqa: E402

N_HIST = 165


def main() -> None:
    fold = "ssp370"
    train = ["ssp126", "ssp585"]
    a = argparse.Namespace(k=160, w_tau=1.5, full_cache=Path("data/full_cache"))
    S = RA.forcing_state(RS.analog_ns(a), fold, train)
    z = np.load(ROOT / "experiments/seqgen/analysis/counts.npz")
    cells = np.load(ROOT / "outputs/tformer/cache/cells.npz")
    region = cells["region"].astype(int)
    regs = np.unique(region)
    onehot = (region[:, None] == regs[None]).astype(np.float64)
    gx = {(k, int(u)): (g, x) for k, u, g, x in zip(S["cand_key"], S["cand_u"], S["cand_g"], S["cand_ex"])}

    def pi_rows(key: str) -> np.ndarray:
        c = z[f"c_{key}"].sum(1).astype(np.float64) @ onehot            # (Y, 4, Rg)
        return (c[:, 1] + c[:, 3]) / np.maximum(c[:, 0] + c[:, 2], 1)   # (Y, Rg)

    Y, G, X = [], [], []
    for k in ["hist"] + train:
        p = pi_rows(k)
        us = range(100, N_HIST) if k == "hist" else range(N_HIST, N_HIST + p.shape[0])
        Y.append(p)
        G += [gx[(k, u)][0] for u in us]
        X += [gx[(k, u)][1] for u in us]
    Y, G, X = np.concatenate(Y), np.array(G), np.array(X)
    tr = pi_rows(fold)
    d_true = tr[-30:].mean(0) - tr[:30].mean(0)
    Gt, EXt = S["Gt"], S["EXt"]
    dG = Gt[-30:].mean() - Gt[:30].mean()
    dX = EXt[-30:].mean() - EXt[:30].mean()
    ncell = onehot.sum(0)
    out = {"dG_fold": float(dG), "dX_fold": float(dX), "truth_change_region_mean": float(d_true.mean()),
           "truth_change_cell_weighted": float((d_true * ncell).sum() / ncell.sum())}
    for name, cols in (("G", [G]), ("G+X", [G, X])):
        A = np.stack([np.ones_like(G)] + cols, 1)
        coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
        d_pred = coef[1] * dG + (coef[2] * dX if len(cols) == 2 else 0)
        ncell = onehot.sum(0)
        out[name] = {"pred_change_region_mean": float(d_pred.mean()),
                     "pred_change_cell_weighted": float((d_pred * ncell).sum() / ncell.sum()),
                     "corr_regions": float(np.corrcoef(d_pred, d_true)[0, 1]),
                     "rmse_regions": float(np.sqrt(np.mean((d_pred - d_true) ** 2)))}
        if len(cols) == 2:
            out[name]["x_part_region_mean"] = float((coef[2] * dX).mean())
    # noise reference: the same change measured between two 30-y windows has sampling sd ~ sd_year * sqrt(2/30)
    sd = (tr - tr.mean(0)).std(0)
    out["noise_sd_region_median"] = float(np.median(sd * np.sqrt(2 / 30)))
    print(json.dumps(out, indent=1))
    (ROOT / "experiments/seqgen/analysis/wetfreq370.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
