"""Gate #0b for the public-elevation descriptor: does elevation predict where v13's pooled forced response
(`_resppoolshr`) is most wrong? Analysis only. Rebuilds exactly v13's monthly-mean temperature response per fold
(spec g+g2+gslow+co2+gaer+aer, pen 10, Ghat unpenalized, the poolshr cfg v13 chose on its inner tasks) from the
moment-fit rows only (no weather bank), checks it against v13's saved warp.A, then per land cell:
  d_cp      RMS over (var, year, month) of [per-cell ridge - shared net] predicted change on the held-out forcing
  err_shr   held-out RMSE (K) of v13's (shrunk) response vs the 21-y smoothed truth change
  gain      err_cell - err_shr (where pooling helps (+) / hurts (-))
  bias_shr  signed mean error (K) of v13's response change, averaged over vars / months / 2050-2100
and regresses each on the elevation block with the controls of elev_gate.py."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/babi/projects/ClimX-2026")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "experiments/research")]
import elev_gate as EG  # noqa: E402
import run_idxfit as IF  # noqa: E402
import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import idxfit as IX  # noqa: E402
from climx import poolresp as PRS  # noqa: E402
from climx import tformer_data as TD  # noqa: E402

SPEC, PEN = "g+g2+gslow+co2+gaer+aer", 10.0
OUT = ROOT / "experiments/research/elev_respgate.json"
MAPS = Path("/tmp/claude-1000/s/462485433618/scratchpad/elev_respgate_maps_{}.npz")   # per-fold map cache (throwaway)


def fold_maps(fold: str, P: dict, dev: torch.device) -> dict[str, np.ndarray]:
    F = RT.Fold(fold, ROOT / "outputs/tformer/cache", ROOT / "data/full_cache", P, dev, False)
    raw = RT.shift_X(F, SPEC)
    xr = np.stack([raw[k][u] for k, u in TD.train_rows(F.train)])
    mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
    phi = {k: torch.as_tensor((v - mu) / sd, dtype=torch.float32, device=dev) for k, v in raw.items()}
    rows = TD.train_rows(F.train)
    fit_x = torch.stack([phi[k][u] for k, u in rows])
    ys = []
    for v in IX.TEMP_VARS:
        parts = []
        for seg in ["hist"] + list(F.train):
            src = np.load(F.cache / f"daily_{seg}_{v}.npy", mmap_mode="r")
            for c0 in range(0, src.shape[0], 32):
                parts.append(IX.monthly_mean(torch.as_tensor(np.asarray(src[c0:c0 + 32, :, :F.n_cells]), device=dev).float()))
        ys.append(torch.cat(parts))
    if ys[0].shape[0] != fit_x.shape[0]:
        raise ValueError(f"fit rows {fit_x.shape[0]} vs monthly-mean rows {ys[0].shape[0]}")
    n_k = fit_x.shape[2]
    pen = torch.full((n_k,), PEN, device=dev)
    pen[0] = 0.0
    a_cell = torch.stack([IX.ridge_per_cell(fit_x, y, pen) for y in ys])
    chosen = json.loads((EG.V13 / fold / "resp_inner.json").read_text())["chosen"]
    cfg = next(c for c in IF.RESP_GRID if c.tag() == chosen)
    cfg.seed = 0
    desc = torch.as_tensor(PRS.cell_descriptors(F.lat, F.lon, np.load(F.cache / "statics.npz")["x"][:F.n_cells]), device=dev)
    region = torch.as_tensor(np.unique(F.region, return_inverse=True)[1], dtype=torch.long, device=dev)
    w_cell = torch.as_tensor(F.w / F.w.sum(), dtype=torch.float32, device=dev)
    st = PRS.suff_stats(fit_x, ys, pen)
    with torch.enable_grad():
        a_pool, inf = PRS.fit_pooled(st, desc, region, w_cell, cfg)
    a_shr = PRS.shrink_to_prior(st, a_pool, pen, cfg.shrink)
    a_v13 = torch.load(EG.V13 / fold / "warp.pt", map_location=dev, weights_only=False)["A"].float()
    rel = float((a_shr - a_v13).norm() / a_v13.norm())
    print(f"{fold}: cfg {chosen}, |A_shr - v13 warp.A| / |warp.A| = {rel:.4f}; "
          f"|A_cell - v13| rel = {float((a_cell - a_v13).norm() / a_v13.norm()):.4f}", flush=True)
    xbar, ybar = fit_x.mean(0), torch.stack([y.mean(0) for y in ys])
    dx = phi[fold][IF.N_HIST:] - xbar[None]                                         # (86, C, K)
    tru = torch.stack([IF.smooth_truth_mm(F, fold, v, 10, dev) for v in IX.TEMP_VARS]) - ybar[:, None]   # (3, 86, 12, C)
    sig = {n: torch.einsum("vmck,tck->vtmc", a, dx) for n, a in (("cell", a_cell), ("pool", a_pool), ("shr", a_shr))}
    err = {n: (s - tru).pow(2).mean((0, 1, 2)).sqrt() for n, s in sig.items()}
    out = {"d_cp": (sig["cell"] - sig["pool"]).pow(2).mean((0, 1, 2)).sqrt(),
           "err_shr": err["shr"], "gain": err["cell"] - err["shr"],
           "bias_shr": (sig["shr"] - tru)[:, 35:].mean((0, 1, 2))}
    res = {k: v.cpu().numpy().astype(np.float64) for k, v in out.items()}
    res["_check_rel_vs_v13"] = rel
    res["_rmse"] = {n: float((w_cell * e.pow(2)).sum().sqrt()) for n, e in err.items()}
    return res


def main() -> None:
    torch.manual_seed(0)
    if len(sys.argv) > 1 and sys.argv[1] == "--maps-only":   # build the per-fold maps (no elevation needed yet)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 6 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"
        P = R.prepare(ROOT / "data/lite")
        for f in EG.FOLDS:
            m = fold_maps(f, P, dev)
            np.savez(str(MAPS).format(f), **{k: (json.dumps(v) if k == "_rmse" else v) for k, v in m.items()})
            print(f, m["_rmse"], flush=True)
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, 6 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"   # as run_idxfit main
    P = R.prepare(ROOT / "data/lite")
    z = dict(np.load(EG.ELEV))
    cz = np.load(ROOT / "outputs/tformer/cache/cells.npz")
    region = cz["region"].astype(int)
    base = PRS.cell_descriptors(cz["lat"], cz["lon"], np.load(ROOT / "outputs/tformer/cache/statics.npz")["x"]).astype(np.float64)
    w = cz["coslat"].astype(np.float64)
    e_true = EG.elev_block(z, EG.LI)

    def e_roll(shift: int) -> np.ndarray:
        g = {k: np.roll(np.asarray(v).reshape(EG.MF.NLAT, len(EG.COLS)), shift, axis=1).ravel() for k, v in z.items()
             if k in ("elev_mean", "elev_std", "elev_range", "frac_gt1000", "frac_gt2000")}
        return EG.elev_block(g, EG.LI)

    ctrl = EG.controls(e_true, region, e_roll)
    res = {}
    for f in EG.FOLDS:
        mp = Path(str(MAPS).format(f))
        if mp.exists():
            zm = np.load(mp)
            m = {k: (float(zm[k]) if k == "_check_rel_vs_v13" else zm[k]) for k in zm.files if k != "_rmse"}
            m["_rmse"] = json.loads(str(zm["_rmse"]))
        else:
            m = fold_maps(f, P, dev)
            np.savez(mp, **{k: (json.dumps(v) if k == "_rmse" else v) for k, v in m.items()})
        res[f] = {"check_rel_vs_v13": m.pop("_check_rel_vs_v13"), "rmse": m.pop("_rmse")}
        for name, y in m.items():
            r2, dr2 = EG.stats(y, w, base, e_true)
            cs = {cn: np.array([EG.stats(y, w, base, ce) for n_, ce in ctrl if n_ == cn]) for cn in ("region_shuffle", "lon_roll")}
            row = {"r2": r2, "dr2": dr2}
            for cn, v in cs.items():
                row[cn] = {"r2_mean": float(v[:, 0].mean()), "r2_max": float(v[:, 0].max()),
                           "dr2_mean": float(v[:, 1].mean()), "dr2_max": float(v[:, 1].max())}
            row["pass_dr2"] = bool(all(dr2 > row[cn]["dr2_max"] for cn in cs))
            row["pass_r2"] = bool(all(r2 > row[cn]["r2_max"] for cn in cs))
            # direction: correlation of the target with log1p(sub-grid std) (roughness), cos-lat weighted
            rough = e_true[:, 1]
            row["corr_rough"] = float(np.cov(y, rough, aweights=w)[0, 1] / np.sqrt(np.cov(y, aweights=w) * np.cov(rough, aweights=w)))
            res[f][name] = row
            print(f, name, f"R2 {r2:.3f} (ctrl max rs {row['region_shuffle']['r2_max']:.3f} roll {row['lon_roll']['r2_max']:.3f}) "
                  f"dR2 {dr2:.4f} (ctrl max rs {row['region_shuffle']['dr2_max']:.4f} roll {row['lon_roll']['dr2_max']:.4f}) "
                  f"corr_rough {row['corr_rough']:+.3f} {'PASS' if row['pass_dr2'] else '-'}", flush=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
