"""Decompose seqgen's year-to-year roughness of the R-mean pr index maps (no new generation).

(a) kernel-mean path: A[t, c] = sum_y W[t, y] I[y, c] / sum_y W[t, y], the expected index under the donor-year kernel,
    with I the bank years' own pr indices (raw bank dailies: no amount map, no tilt, no anchors);
(b) residual: pred - A.
For each, 'rough' = mean detrended variance / truth variance (as compare.py), plus the detrended covariance with the
truth (2cov; positive = signal, not noise). Also scores alternative smoothings of the kernel path (time taper of W
across target years; GMT smoothing of the kernel coordinate) as diagnostics of what (a) would become.
Usage: uv run python experiments/seqgen/analysis/roughdecomp.py --fold ssp370 --run <seqgen run dir> [--ref <idxfit run>]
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

import run_seqgen as RS  # noqa: E402
import run_analog as RA  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import seqgen as SG  # noqa: E402

t_ = np.arange(86) - 42.5


def detr(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(0)
    return a - t_[:, None] * (t_[:, None] * a).sum(0) / (t_ ** 2).sum()


def bank_indices(cand_key: list, cand_u: np.ndarray, pr95: np.ndarray) -> dict[str, np.ndarray]:
    """(NBY, C) pr indices of every bank year in candidate order (Rx5day carries the previous year's last 4 days)."""
    out = {k: [] for k in SG.PR_INDICES}
    cache = {}
    for key, u in zip(cand_key, cand_u):
        if key not in cache:
            cache[key] = np.load(RS.CACHE / f"daily_{key}_pr.npy", mmap_mode="r")
        a = cache[key]
        ti = int(u) if key == "hist" else int(u) - RS.N_HIST
        nd = 364 if (key != "hist" and ti == 85) else 365
        x = np.asarray(a[ti, :nd], np.float32)
        prev4 = np.asarray(a[ti - 1, 361:365], np.float32) if ti > 0 else None
        ind = SG.pr_indices_year(x, prev4, pr95[:nd])
        for k in SG.PR_INDICES:
            out[k].append(np.asarray(ind[k], np.float64))
    return {k: np.stack(v) for k, v in out.items()}


def stats(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    v = y.var(0).mean() + 1e-12
    pd, yd = detr(p), detr(y)
    return {"rough": float((pd ** 2).mean() / v), "2cov": float(2 * (pd * yd).mean() / v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--k", type=int, default=160)
    ap.add_argument("--w-tau", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    f = a.fold
    train = [s for s in RS.SSPS if s != f]
    z = np.load(RS.CACHE / "cells.npz")
    li = z["land_idx"]
    ns = argparse.Namespace(axis="gtb21", k=a.k, w_tau=a.w_tau, full_cache=Path("data/full_cache"))
    S = RA.forcing_state(RS.analog_ns(ns), f, train)
    cand_key, cand_u, cand_g, Gt = list(S["cand_key"]), np.asarray(S["cand_u"]), S["cand_g"], S["Gt"]
    W = RS.kernel_weights(cand_g, Gt, a.k, a.w_tau)                       # (86, NBY)
    thr = np.load(RT.FULL_LOSO / "thr_stride4.npz")["pr95"][:, li]
    I = bank_indices(cand_key, cand_u, thr)
    truth = np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz")
    pred = np.load(a.run / f / f"pred_{f}.npz")
    ref = np.load(a.ref / f / f"pred_{f}.npz") if a.ref else None

    def kmean(Wm: np.ndarray, k: str) -> np.ndarray:
        return (Wm @ I[k]) / Wm.sum(1, keepdims=True)

    # alternatives: (i) weights tapered across target years (Gaussian, sd 3 / 5 y); (ii) kernel on GMT smoothed 11 y
    def taper(sd: float) -> np.ndarray:
        g = np.exp(-0.5 * ((np.arange(86)[:, None] - np.arange(86)[None]) / sd) ** 2)
        return (g / g.sum(1, keepdims=True)) @ W
    Gs = np.convolve(np.pad(Gt, 5, mode="edge"), np.ones(11) / 11, mode="valid")
    alts = {"W": W, "taper3": taper(3.0), "taper5": taper(5.0), "Gsm11": RS.kernel_weights(cand_g, Gs, a.k, a.w_tau)}
    res = {"fold": f, "run": a.run.name, "per_index": {}}
    for k in SG.PR_INDICES:
        y = np.asarray(truth[k], np.float64)[:, li]
        p = np.asarray(pred[k], np.float64)[:, li]
        A = kmean(W, k)
        ok = np.isfinite(y).all(0) & np.isfinite(p).all(0) & np.isfinite(A).all(0)
        row = {"pred": stats(p[:, ok], y[:, ok]), "kernel_path_a": stats(A[:, ok], y[:, ok]),
               "residual_b": stats((p - A)[:, ok], y[:, ok]),
               "corr_detr_pred_vs_a": float(np.corrcoef(detr(p[:, ok]).ravel(), detr(A[:, ok]).ravel())[0, 1])}
        for nm, Wm in alts.items():
            if nm != "W":
                row["kernel_path_" + nm] = stats(kmean(Wm, k)[:, ok], y[:, ok])
        if ref is not None:
            row["ref"] = stats(np.asarray(ref[k], np.float64)[:, li][:, ok], y[:, ok])
        res["per_index"][k] = row
    keys = ["pred", "kernel_path_a", "residual_b", "kernel_path_taper3", "kernel_path_taper5", "kernel_path_Gsm11"] + (
        ["ref"] if ref is not None else [])
    res["pr6_mean"] = {q: {s: float(np.mean([res["per_index"][k][q][s] for k in SG.PR_INDICES])) for s in ("rough", "2cov")}
                       for q in keys}
    res["pr6_mean"]["corr_detr_pred_vs_a"] = float(np.mean([res["per_index"][k]["corr_detr_pred_vs_a"] for k in SG.PR_INDICES]))
    print(json.dumps(res["pr6_mean"], indent=1))
    for k in SG.PR_INDICES:
        r = res["per_index"][k]
        print(k, " ".join(f"{q} {r[q]['rough']:.4f}/{r[q]['2cov']:+.4f}" for q in keys))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
