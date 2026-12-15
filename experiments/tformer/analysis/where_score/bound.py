"""ANALYSIS ONLY. Perfect-forced bound: remove the EXCESS low-frequency residual (over white / AR1-red expectation)
from the arm MSE per cell and rescore. Also: which years carry the arm's interannual (hf) skill."""
import sys, json
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as MF
from climx.indices import INDEX_ORDER
exec(open("/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/ana2/smooth_lib.py").read())
SSPS = ("ssp126", "ssp370", "ssp585")
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
cols = np.arange(0, 288, 4)
# lookup: AR1 rho -> (lag1 autocorr of IW x, tr(W C W')/n, tr(IW C IW')/n)
rhos = np.linspace(-0.3, 0.95, 126)
lut = []
for r in rhos:
    C = r ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    H = IW @ C @ IW.T
    lag1 = np.mean([H[t, t + 1] / np.sqrt(H[t, t] * H[t + 1, t + 1]) for t in range(n - 1)])
    lut.append((lag1, np.trace(W @ C @ W.T) / n, np.trace(H) / n))
lut = np.array(lut)
order = np.argsort(lut[:, 0])
def nnse_from(mse, var):
    valid = var > MF.VAR_EPS
    r2 = np.where(valid, 1 - mse / np.maximum(var, MF.VAR_EPS), np.nan)
    return np.where(valid, r2 / (2 - r2), np.nan), valid
out = {}
for f in SSPS:
    z = np.load(RUN.format(TAG[f], f, f))
    t_all = np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
    o = {}
    yrs = np.zeros(n)
    for k in INDEX_ORDER:
        t = t_all[k].astype(np.float64); p = z[k].astype(np.float64)
        var = t.var(0); e = t - p
        mse = (e ** 2).mean(0)
        lf = ((W @ e) ** 2).mean(0); h = IW @ e; hf = (h ** 2).mean(0)
        s2w = hf / trII
        ex_w = np.maximum(lf - s2w * trWW, 0)
        lag1 = (h[1:] * h[:-1]).sum(0) / np.maximum((h ** 2).sum(0), 1e-30)
        idx = np.clip(np.interp(lag1, lut[order, 0], np.arange(len(rhos))[order]), 0, len(rhos) - 1).astype(int)
        s2r = hf / lut[idx, 2]
        ex_r = np.maximum(lf - s2r * lut[idx, 1], 0)
        sc = {}
        for nm, m in (("arm", mse), ("perfF_white", mse - ex_w), ("perfF_red", mse - ex_r)):
            nn, valid = nnse_from(m, var); sc[nm] = MF.region_score(nn, valid, cols)
        sc["rho_med"] = float(np.nanmedian(rhos[idx][var > 1e-6]))
        o[k] = {a: round(b, 4) for a, b in sc.items()}
        if k in ("FD", "SU", "ID", "TR", "GSL"):
            th = IW @ t; ah = IW @ p
            valid = var > 1e-6
            gain = ((th ** 2) - (th - ah) ** 2)[:, valid] / var[valid]
            yrs += gain.mean(1)
    for nm in ("arm", "perfF_white", "perfF_red"):
        o[nm] = round(float(np.mean([o[k][nm] for k in INDEX_ORDER])), 4)
    top = np.argsort(-yrs)[:6]
    o["hf_skill_top_years"] = [(int(2015 + i), round(float(yrs[i]), 3)) for i in top]
    o["hf_skill_total"] = round(float(yrs.sum()), 3)
    out[f] = o
    print(f, o["arm"], o["perfF_white"], o["perfF_red"], o["hf_skill_top_years"], o["hf_skill_total"], flush=True)
    for k in INDEX_ORDER: print("  ", k, o[k])
json.dump(out, open("/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/ana2/bound.json", "w"), indent=1)
