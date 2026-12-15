"""Why seqgen's pr loses to v13 on held-out SSP1-2.6 (no new generation).

(1) per-cell error split vs v13: per cell and pr index, MSE / truth variance = bias^2 + trend^2 + rest (rest =
    residual after the mean and the linear trend), and the per-cell nNSE difference attributed to each component
    (first-order: d nNSE = f'(e) de, f(e) = (1 - e) / (1 + e)); region-equal means.
(2) anchor years: detrended rough / 2cov of 2015-17 vs the rest, per fold.
(3) kernel mass: for each target year, the kernel's weighted-mean donor forcing vs the target's, and the weight share on
    each bank segment (hist / training SSPs), by 30-y window.
Usage: uv run python experiments/seqgen/analysis/ssp126diag.py --run <seqgen run> --ref <idxfit run> [--out f.json]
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

PR = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
t_ = np.arange(86) - 42.5


def detr(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(0)
    return a - t_[:, None] * (t_[:, None] * a).sum(0) / (t_ ** 2).sum()


def split_cells(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    v = np.maximum(y.var(0), 1e-12)
    e = p - y
    mb = e.mean(0)
    sl = (t_[:, None] * (e - mb)).sum(0) / (t_ ** 2).sum()
    rest = e - mb - sl * t_[:, None]
    return {"bias": mb ** 2 / v, "trend": (sl ** 2) * (t_ ** 2).mean() / v, "rest": (rest ** 2).mean(0) / v}


def region_mean(x: np.ndarray, region: np.ndarray, w: np.ndarray) -> float:
    return float(np.mean([np.average(x[region == r], weights=w[region == r]) for r in np.unique(region)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    cells = np.load(ROOT / "outputs/tformer/cache/cells.npz")
    li, region, w = cells["land_idx"], cells["region"].astype(int), cells["coslat"]
    res = {}
    # (1)
    f = "ssp126"
    truth = np.load(ROOT / f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
    P, Q = np.load(a.run / f / f"pred_{f}.npz"), np.load(a.ref / f / f"pred_{f}.npz")
    res["split_ssp126"] = {}
    for k in PR:
        y = np.asarray(truth[k], float)[:, li]
        sp, sq = split_cells(np.asarray(P[k], float)[:, li], y), split_cells(np.asarray(Q[k], float)[:, li], y)
        ok = np.isfinite(y).all(0) & (y.var(0) > 1e-12)
        ep, eq = sum(sp.values()), sum(sq.values())
        fprime = -2 / (1 + 0.5 * (ep + eq)) ** 2
        row = {"dnnse_total": region_mean(((1 - ep) / (1 + ep) - (1 - eq) / (1 + eq))[ok], region[ok], w[ok])}
        for c in ("bias", "trend", "rest"):
            row[f"{c}_seqgen"] = region_mean(sp[c][ok], region[ok], w[ok])
            row[f"{c}_v13"] = region_mean(sq[c][ok], region[ok], w[ok])
            row[f"dnnse_from_{c}"] = region_mean((fprime * (sp[c] - sq[c]))[ok], region[ok], w[ok])
        res["split_ssp126"][k] = row
        print(f"{k:7s} dnNSE {row['dnnse_total']:+.5f} = bias {row['dnnse_from_bias']:+.5f} trend "
              f"{row['dnnse_from_trend']:+.5f} rest {row['dnnse_from_rest']:+.5f} | bias {row['bias_seqgen']:.4f}/"
              f"{row['bias_v13']:.4f} trend {row['trend_seqgen']:.4f}/{row['trend_v13']:.4f} rest "
              f"{row['rest_seqgen']:.4f}/{row['rest_v13']:.4f}")
    m = {c: float(np.mean([res["split_ssp126"][k][c] for k in PR]))
         for c in ("dnnse_total", "dnnse_from_bias", "dnnse_from_trend", "dnnse_from_rest")}
    res["split_ssp126_pr6"] = m
    print("pr-6", {c: round(v, 5) for c, v in m.items()})
    # (2)
    res["anchor"] = {}
    for f in ("ssp126", "ssp370", "ssp585"):
        truth = np.load(ROOT / f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
        P, Q = np.load(a.run / f / f"pred_{f}.npz"), np.load(a.ref / f / f"pred_{f}.npz")
        out = {}
        for nm, Z in (("seqgen", P), ("v13", Q)):
            cov, rough = np.zeros(86), np.zeros(86)
            for k in PR:
                y = np.asarray(truth[k], float)[:, li]
                p = np.asarray(Z[k], float)[:, li]
                v = y.var(0).mean()
                yd, pd = detr(y), detr(p)
                cov += 2 * (pd * yd).mean(1) / v / 86 / 6
                rough += (pd ** 2).mean(1) / v / 86 / 6
            out[nm] = {"rough_2015_17": float(rough[:3].sum()), "2cov_2015_17": float(cov[:3].sum()),
                       "rough_rest": float(rough[3:].sum()), "2cov_rest": float(cov[3:].sum())}
        res["anchor"][f] = out
        print(f, " ".join(f"{nm}: 15-17 rough {o['rough_2015_17']:.5f} 2cov {o['2cov_2015_17']:.5f} | rest rough "
                          f"{o['rough_rest']:.5f} 2cov {o['2cov_rest']:.5f};" for nm, o in out.items()))
    # (3)
    res["kernel"] = {}
    for f in ("ssp126", "ssp370", "ssp585"):
        train = [s for s in RS.SSPS if s != f]
        ns = argparse.Namespace(axis="gtb21", k=160, w_tau=1.5, full_cache=Path("data/full_cache"))
        S = RA.forcing_state(RS.analog_ns(ns), f, train)
        key, cg, Gt = np.array(S["cand_key"]), S["cand_g"], S["Gt"]
        W = RS.kernel_weights(cg, Gt, 160, 1.5)
        Wn = W / W.sum(1, keepdims=True)
        gm = Wn @ cg
        row = {}
        for wn, sl in (("2015-44", slice(0, 30)), ("2043-72", slice(28, 58)), ("2071-2100", slice(56, 86))):
            row[wn] = {"Gt": float(Gt[sl].mean()), "donor_G_mean": float(gm[sl].mean()),
                       "donor_G_sd": float(np.sqrt((Wn[sl] * (cg[None] - gm[sl, None]) ** 2).sum(1)).mean()),
                       "share": {s: float(Wn[sl][:, key == s].sum(1).mean()) for s in ["hist"] + train}}
        res["kernel"][f] = row
        print(f, " | ".join(f"{wn}: Gt {r['Gt']:.2f} donor {r['donor_G_mean']:.2f}±{r['donor_G_sd']:.2f} "
                            + " ".join(f"{s} {v:.2f}" for s, v in r["share"].items()) for wn, r in row.items()))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
