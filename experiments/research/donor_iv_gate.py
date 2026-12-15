"""Gate #0 for the donor-year internal-variability leak (analysis, CPU; coordinator request 2026-12-13).

v13's ensemble monthly mean = forced trajectory F_t (clim level + A.phi_t(amp)) + D_t, where
D_t = sum_b p_tb r_b is the kernel-weighted mean of the donor years' own residuals r_b = donor monthly mean minus
v13's fitted forced value (bank = historical 1950-2014 + training SSPs; p = v13's warp kernel, h = 1, normalized per
target year; the 2015 monthly anchor and Monte-Carlo noise are ignored).
Target y = held-out 21-y smoothed truth - F_t. Pooled slope beta = <y, D> / <D, D> (region-equal cell weights).
Removing D changes the MSE vs smooth21 by -|D|^2 (1 - 2 beta): it helps when beta < 0.5 (D is mostly noise).
Controls (D built from anomalies that cannot share the target's IV): `shift` = each run's residuals circularly
shifted by half its bank segment; `swap` = the two training SSPs' residual segments exchanged.
Variants: `raw` residuals, `lp11` = their 11-y centred running mean within each run (the part a fix would remove).
Also N_eff = 1 / sum_b p_tb^2 (effective distinct donor years) per target year.

Usage (repo root): uv run python experiments/research/donor_iv_gate.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")
import grf_gate as G  # noqa: E402
import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import greens as GR  # noqa: E402
from climx import tformer_data as TD  # noqa: E402

RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"
TV = ("tas", "tasmax", "tasmin")
B0 = 100          # bank starts 1950
H = 1.0
OUT = Path("outputs/grf/donor_iv_gate.json")


def runmean_seg(x: np.ndarray, seg: np.ndarray, k: int = 11) -> np.ndarray:
    out = np.empty_like(x)
    for s in np.unique(seg):
        m = seg == s
        out[m] = _rm(x[m], k)
    return out


def _rm(x: np.ndarray, k: int) -> np.ndarray:
    n, h = len(x), k // 2
    cs = np.concatenate([np.zeros_like(x[:1]), x.cumsum(0)])
    ix = np.arange(n)
    lo, hi = np.clip(ix - h, 0, n), np.clip(ix + h + 1, 0, n)
    return (cs[hi] - cs[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def main() -> None:
    P = R.prepare(Path("data/lite"))
    w, _ = G.cells()
    res = {}
    for fold in G.SSPS:
        F = RT.Fold(fold, G.CACHE, G.FULL, P, torch.device("cpu"), False)
        raw = RT.shift_X(F, G.SPEC)
        rows = TD.train_rows(F.train)
        xr = np.stack([raw[k][u] for k, u in rows])
        mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
        phi = {k: (v - mu) / sd for k, v in raw.items()}
        amp = json.loads((G.V13 / fold / "amp_ms.json").read_text())["amp"]
        pt = phi[fold][GR.N_HIST:]
        mid = pt[:66].mean(0, keepdims=True)
        pt = mid + amp * (pt - mid)                                                      # (86, C, K)
        W = torch.load(G.V13 / fold / "warp.pt", map_location="cpu")
        A = (W["A"] + W["Ar"][:, :, W["group"]]).numpy().astype(np.float64)              # (3, 12, C, K)
        brows = [(F.train[0], u) for u in range(B0, GR.N_HIST)] + [(s, u) for s in F.train for u in range(GR.N_HIST, GR.N_ALL)]
        bseg = np.array([0] * (GR.N_HIST - B0) + [1] * 86 + [2] * 86)
        pb = np.stack([phi[k][u] for k, u in brows])                                     # (Nb, C, K)
        fx = np.concatenate([phi[F.train[0]][:GR.N_HIST]] + [phi[s][GR.N_HIST:] for s in F.train])
        d2 = np.zeros((86, len(brows)))
        resid, traj = {}, {}
        for i, v in enumerate(TV):
            fm = np.concatenate([G.load_mm("hist", v)] + [G.load_mm(s, v) for s in F.train]).astype(np.float64)
            r_fit = fm - np.einsum("rck,mck->rmc", fx, A[i])
            wt = np.sqrt(w[None] / np.maximum(r_fit.var(0), 1e-4))                       # (12, C); w sums to 1
            st = (np.einsum("tck,mck->tmc", pt, A[i]) * wt).reshape(86, -1)
            sb = (np.einsum("bck,mck->bmc", pb, A[i]) * wt).reshape(len(brows), -1)
            d2 += (st ** 2).sum(1)[:, None] + (sb ** 2).sum(1)[None] - 2 * st @ sb.T
            mb = np.concatenate([G.load_mm("hist", v)[B0:]] + [G.load_mm(s, v) for s in F.train]).astype(np.float64)
            rb = mb - np.einsum("bck,mck->bmc", pb, A[i])
            lev = rb.mean(0)
            resid[v] = rb - lev                                                           # (Nb, 12, C)
            traj[v] = lev[None] + np.einsum("tck,mck->tmc", pt, A[i])
        hsweep = {}
        for hh in (0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 1e9):
            ph = np.exp(-0.5 * np.clip(d2, 0, None) / 36 / hh ** 2)
            ph /= ph.sum(1, keepdims=True)
            hsweep[hh] = ph
        p = hsweep[H]
        neff = 1.0 / (p ** 2).sum(1)
        fres = {"neff_q": [float(q) for q in np.quantile(neff, [0, 0.1, 0.5, 0.9, 1])],
                "neff_by_20y": [float(neff[i:i + 20].mean()) for i in range(0, 86, 20)], "vars": {}}
        # control index maps
        n_h = GR.N_HIST - B0
        shift_idx = np.concatenate([(np.arange(n_h) + n_h // 2) % n_h,
                                    n_h + (np.arange(86) + 43) % 86, n_h + 86 + (np.arange(86) + 43) % 86])
        swap_idx = np.concatenate([np.arange(n_h), n_h + 86 + np.arange(86), n_h + np.arange(86)])
        for v in TV:
            y = G.target(fold, v) - traj[v]
            lp = runmean_seg(resid[v], bseg, 11)
            out = {}
            for name, r in (("raw", resid[v]), ("lp11", lp), ("raw_shift", resid[v][shift_idx]),
                            ("raw_swap", resid[v][swap_idx]), ("lp11_shift", lp[shift_idx]), ("lp11_swap", lp[swap_idx])):
                D = np.einsum("tb,bmc->tmc", p, r)
                dd = float(((D ** 2).mean((0, 1)) * w).sum())
                yd = float(((y * D).mean((0, 1)) * w).sum())
                e_an = float(((y ** 2).mean((0, 1)) * w).sum())
                e_ens = float((((D - y) ** 2).mean((0, 1)) * w).sum())
                beta = yd / max(dd, 1e-12)
                out[name] = {"beta": beta, "rms_D": dd ** 0.5, "mse_forced": e_an, "mse_forced_plus_D": e_ens,
                             "frac_mse_removed_by_dropping_D": (e_ens - e_an) / e_ens}
            # mean-level h sweep (analysis): MSE of F + D_h vs smooth21, h = donor-kernel width used for the mean only
            out["h_sweep_mse"] = {str(hh): float((((np.einsum("tb,bmc->tmc", ph, resid[v]) - y) ** 2).mean((0, 1)) * w).sum())
                                  for hh, ph in hsweep.items()}
            out["h_sweep_mse"]["none"] = float(((y ** 2).mean((0, 1)) * w).sum())
            fres["vars"][v] = out
            print(f"{fold} {v} h-sweep MSE: " + " ".join(f"{k}:{x:.4f}" for k, x in out["h_sweep_mse"].items()), flush=True)
            print(f"{fold} {v}: N_eff median {np.median(neff):.1f} (min {neff.min():.1f}); "
                  + " | ".join(f"{k} beta {o['beta']:+.2f} rmsD {o['rms_D']:.3f} gain {o['frac_mse_removed_by_dropping_D']:+.3f}"
                               for k, o in out.items() if k != "h_sweep_mse"), flush=True)
        res[fold] = fres
        print(f"{fold}: N_eff by 20 y {['%.1f' % x for x in fres['neff_by_20y']]}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
