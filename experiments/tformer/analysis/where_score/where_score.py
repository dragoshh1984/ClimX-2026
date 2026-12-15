"""ANALYSIS ONLY. Where does the remaining score live? Oracle predictions built from truth are diagnostics, never
submission values. Smoother W: local-linear fit over a 21-y window (unbiased for linear trends at the edges)."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")
from climx import metric_full as MF
from climx.indices import INDEX_ORDER

SSPS = ("ssp126", "ssp370", "ssp585")
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s{}/{}/pred_{}.npz"
ARMTAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
cols = np.arange(0, 288, 4)
n = 86


def smoother(half: int, loo: bool) -> np.ndarray:
    W = np.zeros((n, n))
    for t in range(n):
        s = np.arange(max(0, t - half), min(n, t + half + 1))
        if loo:
            s = s[s != t]
        X = np.stack([np.ones(len(s)), s - t], 1)
        W[t, s] = np.linalg.pinv(X)[0]
    return W


W = smoother(10, False)
Wl = smoother(10, True)
trWW = np.trace(W.T @ W) / n
IW = np.eye(n) - W
trII = np.trace(IW.T @ IW) / n


def sc(pred, truth):
    out = {}
    for k in INDEX_ORDER:
        nn, valid = MF.cell_nnse(truth[k], pred[k])
        out[k] = MF.region_score(nn, valid, cols)
    out["mean"] = float(np.mean([out[k] for k in INDEX_ORDER]))
    return out


def rmean(x, valid):
    return MF.region_score(x, valid, cols)


truth = {s: {k: np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz")[k].astype(np.float64) for k in INDEX_ORDER}
         for s in SSPS}
res = {}
for f in SSPS:
    z = np.load(RUN.format(ARMTAG[f], 0, f, f))
    arm = {k: z[k].astype(np.float64) for k in INDEX_ORDER}
    p1 = Path(RUN.format(ARMTAG[f], 1, f, f))
    if not p1.exists():
        p1 = Path(RUN.format("ampscm", 1, f, f))
    arm1 = {k: np.load(p1)[k].astype(np.float64) for k in INDEX_ORDER} if p1.exists() else None
    T = truth[f]
    preds = {
        "arm": arm,
        "arm_smooth(W arm; R->inf proxy)": {k: W @ arm[k] for k in INDEX_ORDER},
        "oracle_truthLF_LOO(Wloo T)": {k: Wl @ T[k] for k in INDEX_ORDER},
        "oracle_truthLF(W T)": {k: W @ T[k] for k in INDEX_ORDER},
        "oracle_fixLF(W T + arm_hf)": {k: W @ T[k] + IW @ arm[k] for k in INDEX_ORDER},
        "oracle_perfectHF(W arm + T_hf)": {k: W @ arm[k] + IW @ T[k] for k in INDEX_ORDER},
    }
    r = {name: sc(p, T) for name, p in preds.items()}
    # MSE decomposition in r2 units (per cell divided by truth var, region-averaged)
    dec = {}
    for k in INDEX_ORDER:
        t, p = T[k], arm[k]
        var = t.var(0)
        valid = var > MF.VAR_EPS
        v = np.maximum(var, MF.VAR_EPS)
        e = t - p
        lf = ((W @ e) ** 2).mean(0) / v
        hf = ((IW @ e) ** 2).mean(0) / v
        sig2 = ((IW @ e) ** 2).mean(0) / trII  # white-noise estimate of residual variance
        lf_white = sig2 * trWW / v
        bias = (e.mean(0) ** 2) / v
        thf = IW @ t
        ahf = IW @ p
        corr_hf = (thf * ahf).sum(0) / np.sqrt((thf ** 2).sum(0) * (ahf ** 2).sum(0) + 1e-30)
        varratio_hf = (ahf ** 2).mean(0) / np.maximum((thf ** 2).mean(0), 1e-30)
        tlf = W @ t
        trend_share = ((tlf - tlf.mean(0)) ** 2).mean(0) / v
        d = {"mse_lf": rmean(lf, valid), "mse_lf_whiteexp": rmean(lf_white, valid), "mse_hf": rmean(hf, valid),
             "bias2": rmean(bias, valid), "truth_LF_share_of_var": rmean(trend_share, valid),
             "corr_hf(arm,truth)": rmean(np.where(valid, corr_hf, 0), valid),
             "var_hf arm/truth": rmean(np.where(valid, varratio_hf, 0), valid)}
        if arm1 is not None:
            a1 = IW @ arm1[k]
            d["corr_hf(s0,s1)"] = rmean(np.where(valid, (ahf * a1).sum(0) / np.sqrt((ahf ** 2).sum(0) * (a1 ** 2).sum(0) + 1e-30), 0), valid)
        dec[k] = {kk: round(vv, 4) for kk, vv in d.items()}
    res[f] = {"scores": {nm: {k: round(v, 4) for k, v in s.items()} for nm, s in r.items()}, "decomp": dec}
    print(f, {nm: round(s["mean"], 4) for nm, s in r.items()}, flush=True)

# shared interannual (year) signal across SSPs: corr of truth hf per cell between scenario pairs
shared = {}
for k in INDEX_ORDER:
    hf = {s: IW @ truth[s][k] for s in SSPS}
    cc, cg = [], []
    for a, b in (("ssp126", "ssp370"), ("ssp126", "ssp585"), ("ssp370", "ssp585")):
        x, y = hf[a], hf[b]
        valid = (x.var(0) > 1e-9) & (y.var(0) > 1e-9)
        c = (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0) + 1e-30)
        cc.append(rmean(np.where(valid, c, 0), valid))
        # spatial-mean year series (land, cos-weighted) correlation: a global year effect (solar cycle, etc.)
        land = MF.land(cols)
        w = np.repeat(np.cos(np.deg2rad(MF.LATS)), len(cols)) * land * valid
        xs, ys = x @ w / w.sum(), y @ w / w.sum()
        cg.append(float(np.corrcoef(xs, ys)[0, 1]))
    shared[k] = {"cell_corr_pairs": [round(v, 3) for v in cc], "landmean_corr_pairs": [round(v, 3) for v in cg]}
res["shared_hf"] = shared
res["notes"] = {"trWW": trWW, "trII": trII}
Path("/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/ana2/where_score.json").write_text(json.dumps(res, indent=1))
for f in SSPS:
    print("\n==", f)
    names = list(res[f]["scores"])
    print("idx   " + " | ".join(nm[:14] for nm in names))
    for k in INDEX_ORDER + ["mean"]:
        print(f"{k:6s}" + " | ".join(f"{res[f]['scores'][nm][k]:+.4f}        " for nm in names))
    print("decomp (r2 units): mse_lf, lf_white_expected, mse_hf, bias2, truthLFshare, corr_hf, varhf_ratio, corr_hf_s0s1")
    for k in INDEX_ORDER:
        print(k, res[f]["decomp"][k])
print("\nshared hf across SSP pairs (126-370,126-585,370-585)")
for k in INDEX_ORDER:
    print(k, shared[k])
