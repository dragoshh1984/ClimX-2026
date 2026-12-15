"""Gate #0 for the IV-leak arms of idxfit (B-01 `_gnu`, B-06 `_rbw`, C-31 `_dynadj`), before any held-out render.

Per held-out fold, field level (monthly-mean tas / tasmax / tasmin, 2015-2100, all land cells of the harness):
  pred_v13(t)  = sum_b k_tb [ y_b + amp * a_v13 . (x_t - x_b) ]          linear stand-in for v13's rendered ensemble mean
                 (bank rows b = hist 1950+ and training-SSP years, Gaussian GMT kernel h = 1 K on Ghat; amp = v13's
                 amp_ms.json of the fold; a = v13's mean response, --resp poolshr with the fold's v13 configuration)
  e(t)         = 21-y smoothed held-out truth - pred_v13(t)               v13's error map
  D(t)         = amp * (a_variant - a_v13) . (x_t - sum_b k_tb x_b)       the change the variant induces
Statistic: weighted (region-equal cos-lat cell weights) least-squares slope of e on D over (t, var, month, cell),
the same on the 2015-2100 time-mean (bias map), and dMSE% = 100 (|e|^2 - |e - D|^2) / |e|^2.
Slope > 0: the variant moves the prediction toward the truth. Controls rerun the variant with a broken nuisance:
  _gnu / _dynadj: (a) series / psl shifted by 40 y circularly within each run, (b) taken from a different run (the two
  training SSPs swapped, hist time-reversed);  _rbw: (a) the same weights permuted over rows, (b) n_run^+s (reversed).
Pass = slope > 0 and above both controls on >= 2 of 3 folds. Held-out truth enters e only; every fit is training-only.

Usage: uv run python scripts/idxfit_ivgate.py --fold ssp126 [--arms gnu,gnus21,rbw,dynadj3] --out outputs/idxfit/ivgate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_idxfit as RI  # noqa: E402
import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import idxfit as IX  # noqa: E402
from climx import poolresp as PRS  # noqa: E402
from climx import tformer_data as TD  # noqa: E402

V13 = Path("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0")
SPEC, PEN, BANK0, H = "g+g2+gslow+co2+gaer+aer", 10.0, 1950, 1.0
log = RI.log


def light_ctx(F: RT.Fold, device: torch.device) -> RI.Ctx:
    """The moment-fit part of run_idxfit.build_ctx (features, monthly means of the three temperatures); no bank."""
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)  # noqa: E731
    raw = RT.shift_X(F, SPEC)
    rows = TD.train_rows(F.train)
    xr = np.stack([raw[k][u] for k, u in rows])
    mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
    phi = {k: t((v - mu) / sd) for k, v in raw.items()}
    segs = ["hist"] + list(F.train)
    fit_mm = {}
    for v in IX.TEMP_VARS:
        parts = []
        for seg in segs:
            src = np.load(F.cache / f"daily_{seg}_{v}.npy", mmap_mode="r")
            for c0 in range(0, src.shape[0], 32):
                parts.append(IX.monthly_mean(t(src[c0:c0 + 32, :, :F.n_cells])))
        fit_mm[v] = torch.cat(parts)
    fit_seg = np.concatenate([np.zeros(R.N_HIST, int)] + [np.full(86, i + 1) for i in range(len(F.train))])
    fit_u = np.concatenate([np.arange(R.N_HIST)] + [np.arange(R.N_HIST, RI.N_ALL)] * len(F.train))
    key_of = lambda s: F.train[0] if s == 0 else F.train[s - 1]  # noqa: E731
    fit_x = torch.stack([phi[key_of(s)][u] for s, u in zip(fit_seg, fit_u)])
    return RI.Ctx(F=F, device=device, phi=phi, bank={}, bank_seg=np.zeros(0, int), bank_u=np.zeros(0, int),
                  bank_g=torch.zeros(0), bank_phi=torch.zeros(0), bank_truth={}, bank_wn={}, fit_x=fit_x, fit_seg=fit_seg,
                  fit_mm=fit_mm, thr={}, truth={}, w_cell=t(F.w / F.w.sum()), segs=segs, fit_u=fit_u)


def shift_rows(a, seg: np.ndarray, mode: str):
    """Control transforms of a per-fit-row array (numpy or torch, rows first): 'shift' = circular 40-y shift within
    each run; 'swap' = the two training SSPs exchanged, hist time-reversed."""
    idx = np.arange(len(seg))
    for sg in np.unique(seg):
        ii = np.flatnonzero(seg == sg)
        if mode == "shift":
            idx[ii] = np.roll(ii, 40)
        elif mode == "swap":
            idx[ii] = ii[::-1] if sg == 0 else np.flatnonzero(seg == (2 if sg == 1 else 1))
        else:
            raise ValueError(mode)
    return a[idx] if isinstance(a, np.ndarray) else a[torch.as_tensor(idx, device=a.device)]


def reset_globals() -> None:
    RI.GMT_NU, RI.RUN_BAL, RI.RUN_BAL_CTRL, RI.DYNADJ = 0.0, 0.0, "", None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=list(R.SSPS), required=True)
    ap.add_argument("--arms", default="gnu,gnus21,rbw,dynadj3")
    ap.add_argument("--gnu-l", type=float, default=0.01, help="nuisance ridge for the gate (near-free: largest effect)")
    ap.add_argument("--out", type=Path, default=Path("outputs/idxfit/ivgate"))
    ap.add_argument("--gpu-gb", type=float, default=8.0)
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, Path("outputs/tformer/cache"), Path("data/full_cache"), P, device, False)
    ctx = light_ctx(F, device)
    log(f"light ctx: {F.n_cells} cells, {ctx.fit_x.shape[0]} fit rows")
    cfg_tag = json.loads((V13 / args.fold / "resp_inner.json").read_text())["chosen"]
    cfg = next(c for c in RI.RESP_GRID if c.tag() == cfg_tag)
    cfg.seed = 0
    RI.RESP = {"cfg": cfg}
    amp = json.loads((V13 / args.fold / "amp_ms.json").read_text())["amp"]
    n_k = ctx.fit_x.shape[2]
    pen = torch.full((n_k,), PEN, device=device)
    pen[0] = 0.0
    fr = torch.as_tensor(np.arange(ctx.fit_x.shape[0]), device=device)
    # kernel anchor over the bank rows (hist 1950+ and the training SSPs)
    key_of = lambda s: F.train[0] if s == 0 else F.train[s - 1]  # noqa: E731
    bank = np.flatnonzero((ctx.fit_seg > 0) | (ctx.fit_u >= BANK0 - 1850))
    g_b = np.array([F.ghat[key_of(ctx.fit_seg[i])][ctx.fit_u[i]] for i in bank])
    g_t = F.ghat[args.fold][R.N_HIST:]
    kmat = np.exp(-0.5 * ((g_t[:, None] - g_b[None]) / H) ** 2)
    kmat = torch.as_tensor(kmat / kmat.sum(1, keepdims=True), dtype=torch.float32, device=device)      # (86, Nb)
    bt = torch.as_tensor(bank, device=device)
    x_t = ctx.phi[args.fold][R.N_HIST:]                                                                  # (86, C, K)
    dx = x_t - torch.einsum("tb,bck->tck", kmat, ctx.fit_x[bt])
    dx_mean = x_t - ctx.fit_x.mean(0, keepdim=True)
    w = ctx.w_cell
    truth = torch.stack([RI.smooth_truth_mm(F, args.fold, v, 10, device) for v in IX.TEMP_VARS])     # (3, 86, 12, C)

    reset_globals()
    a0 = RI.mean_response(ctx, fr, pen)                                                                 # (3, 12, C, K)
    ybar_k = torch.stack([torch.einsum("tb,bmc->tmc", kmat, ctx.fit_mm[v][bt]) for v in IX.TEMP_VARS])  # (3, 86, 12, C)
    pred0 = ybar_k + amp * torch.einsum("vmck,tck->vtmc", a0, dx)
    e = truth - pred0
    e_bias = e.mean(1)
    rms0 = float((w * e.pow(2).mean((0, 1, 2))).sum().sqrt())
    log(f"v13 linear stand-in: weighted rms error {rms0:.4f} K, bias-map rms {float((w * e_bias.pow(2).mean((0, 1))).sum().sqrt()):.4f} K")

    def stats(a1: torch.Tensor) -> dict:
        out = {}
        for anchor, d_x in (("kernel", dx), ("mean", dx_mean)):
            d = amp * torch.einsum("vmck,tck->vtmc", a1 - a0, d_x)
            ee = e if anchor == "kernel" else truth - (ybar_k + amp * torch.einsum("vmck,tck->vtmc", a0, dx_mean))
            num, den = float((w * (ee * d).sum((0, 1, 2))).sum()), float((w * d.pow(2).sum((0, 1, 2))).sum())
            e2 = float((w * ee.pow(2).sum((0, 1, 2))).sum())
            r2 = float((w * (ee - d).pow(2).sum((0, 1, 2))).sum())
            eb, db = ee.mean(1), d.mean(1)
            nb, dbb = float((w * (eb * db).sum((0, 1))).sum()), float((w * db.pow(2).sum((0, 1))).sum())
            eb2, rb2 = float((w * eb.pow(2).sum((0, 1))).sum()), float((w * (eb - db).pow(2).sum((0, 1))).sum())
            out[anchor] = {"slope": num / max(den, 1e-30), "corr": num / max(np.sqrt(den * e2), 1e-30),
                           "dmse_pct": 100 * (e2 - r2) / e2, "rms_d": float(np.sqrt(den / (3 * 86 * 12))),
                           "slope_bias": nb / max(dbb, 1e-30), "dmse_bias_pct": 100 * (eb2 - rb2) / eb2}
        return out

    res: dict = {"fold": args.fold, "amp": amp, "cfg": cfg_tag, "rms_v13_linear": rms0, "arms": {}}
    full_cache = Path("data/full_cache")
    for arm in args.arms.split(","):
        reset_globals()
        rows = {}
        if arm.startswith("gnu"):
            sm = int(arm[4:]) if arm.startswith("gnus") else 0
            nu = RI.gmt_nuisance(ctx, full_cache, sm)
            RI.GMT_NU = args.gnu_l
            res.setdefault("overlap", {})[arm] = lfeofs1_overlap(ctx, fr, pen, nu)
            log(f"  overlap with _lfeofs k=1 PC: {res['overlap'][arm]}")
            for ctrl, series in (("variant", nu), ("ctrl_shift40", shift_rows(nu, ctx.fit_seg, "shift")),
                                 ("ctrl_otherrun", shift_rows(nu, ctx.fit_seg, "swap"))):
                ctx.fit_nu = series
                rows[ctrl] = stats(RI.mean_response(ctx, fr, pen))
        elif arm.startswith("rbw"):
            RI.RUN_BAL = float(arm[3:] or 1)
            for ctrl, mode in (("variant", ""), ("ctrl_perm", "perm"), ("ctrl_rev", "rev")):
                RI.RUN_BAL_CTRL = mode
                rows[ctrl] = stats(RI.mean_response(ctx, fr, pen))
        elif arm.startswith("dynadj"):
            RI.DYNADJ = {"k": int(arm[6:]), "s": 1.0}
            psl, ctx.psl_w = RI.load_fit_psl(ctx, full_cache)
            for ctrl, series in (("variant", psl), ("ctrl_shift40", shift_rows(psl, ctx.fit_seg, "shift")),
                                 ("ctrl_otherrun", shift_rows(psl, ctx.fit_seg, "swap"))):
                ctx.fit_psl = series
                inf: dict = {}
                rows[ctrl] = stats(RI.mean_response(ctx, fr, pen, info=inf))
                rows[ctrl]["dynadj"] = inf.get("dynadj")
            ctx.fit_psl = psl
            inf = {}
            ys = [ctx.fit_mm[v] for v in IX.TEMP_VARS]
            RI.dyn_adjust(ctx, fr, ys, pen, inf, shuffle_ctrl=True)
            rows["r2_block_shuffled"] = inf["dynadj"]
        else:
            raise ValueError(arm)
        k = rows["variant"]["kernel"]["slope"]
        ctrls = [c for c in rows if c.startswith("ctrl")]
        rows["pass"] = bool(k > 0 and all(k > rows[c]["kernel"]["slope"] for c in ctrls))
        res["arms"][arm] = rows
        log(f"  {arm}: " + "; ".join(f"{c} slope {rows[c]['kernel']['slope']:+.3f} (bias {rows[c]['kernel']['slope_bias']:+.3f}, "
                                     f"dMSE {rows[c]['kernel']['dmse_pct']:+.3f}%, rms D {rows[c]['kernel']['rms_d']:.4f} K)"
                                     for c in ["variant"] + ctrls) + f" -> pass {rows['pass']}")
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"gate_{args.fold}.json").write_text(json.dumps(res, indent=1))
    reset_globals()
    log(f"done ({time.time() - t0:.0f}s)")


def lfeofs1_overlap(ctx: RI.Ctx, fr: torch.Tensor, pen: torch.Tensor, nu: np.ndarray) -> dict:
    """Correlation over the fit rows of the nuisance with the `_lfeofs` k=1 PC (lf_eof_clean v2: SSP-residual uncentred
    mode, Ghat-orthogonal within each run), recomputed here exactly as in lf_eof_clean steps 1-4."""
    seg = ctx.fit_seg
    x = ctx.fit_x[fr]
    lps = []
    for v in IX.TEMP_VARS:
        y = ctx.fit_mm[v][fr]
        b = IX.ridge_per_cell(x, y, pen)
        r = (y - y.mean(0, keepdim=True)) - torch.einsum("rck,mck->rmc", x - x.mean(0, keepdim=True), b)
        lps.append(RI.lowpass_rows(r.double(), seg).mean(1))
    z = sum(lps) / len(lps)                                                                      # (R, C)
    gx = x[:, :, 0].double()
    for sg in np.unique(seg):
        ii = torch.as_tensor(np.flatnonzero(seg == sg), device=z.device)
        gc = gx[ii] - gx[ii].mean(0, keepdim=True)
        beta = (gc * (z[ii] - z[ii].mean(0, keepdim=True))).sum(0) / gc.pow(2).sum(0).clamp_min(1e-12)
        z[ii] = z[ii] - beta * gc
    sw = ctx.w_cell.double().clamp_min(0).sqrt()
    zh = z[torch.as_tensor(np.flatnonzero(seg != 0), device=z.device)] * sw
    _, _, vt = torch.linalg.svd(zh, full_matrices=False)
    pc = ((z * sw) @ vt[0]).cpu().numpy()
    ssp = seg != 0
    return {"corr_all_rows": float(np.corrcoef(pc, nu)[0, 1]), "corr_ssp_rows": float(np.corrcoef(pc[ssp], nu[ssp])[0, 1])}


if __name__ == "__main__":
    main()
