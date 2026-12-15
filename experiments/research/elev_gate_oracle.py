"""In-fold ORACLE upper bound (analysis only): subtract the elevation-shaped part of v13's per-cell bias and trend
error (in units of each cell's truth sd, Ethr: + near-threshold interaction for FD/SU/ID/TR/GSL), fitted on the SAME held-out fold, rescore. True E vs region-shuffle / lon-roll controls."""
import sys, json
import numpy as np
sys.path[:0] = ["/home/babi/projects/ClimX-2026/experiments/research"]
import elev_gate as EG  # noqa: E402
z = dict(np.load(EG.ELEV)); cz = np.load(EG.ROOT / "outputs/tformer/cache/cells.npz")
w = cz["coslat"].astype(float); region = cz["region"].astype(int)
e_true = EG.elev_block(z, EG.LI)
def e_roll(s):
    g = {k: np.roll(np.asarray(v).reshape(EG.MF.NLAT, 72), s, axis=1).ravel() for k, v in z.items() if k in ("elev_mean","elev_std","elev_range","frac_gt1000","frac_gt2000")}
    return EG.elev_block(g, EG.LI)
ctrl = EG.controls(e_true, region, e_roll)
ctrl = [c for c in ctrl if c[0] == "region_shuffle"][:5] + [c for c in ctrl if c[0] == "lon_roll"][:5]
yrs = np.arange(86.) - 42.5
def fix(pred, truth, e0, base=None, thr=False):
    out = {k: v.astype(np.float64).copy() for k, v in pred.items()}
    for k in EG.INDEX_ORDER:
        t, p = truth[k][:, EG.LI].astype(float), pred[k][:, EG.LI].astype(float)
        bias = (p - t).mean(0)
        sl = lambda a: (yrs[:, None] * (a - a.mean(0))).sum(0) / (yrs**2).sum()
        tr = sl(p) - sl(t)
        sd = t.std(0); ok = sd > 1e-3
        e = e0
        if thr and k in EG.THR_IDX:
            mt = t.mean(0) / 365; near = ((mt > 0.05) & (mt < 0.95)).astype(float)
            e = np.column_stack([e0, e0 * near[:, None], near])
        corr = np.zeros_like(p)
        for y, shape in ((bias / np.where(ok, sd, 1), np.ones(86)), (tr / np.where(ok, sd, 1), yrs)):
            X = np.column_stack([np.ones(len(y)), e]) if base is None else np.column_stack([np.ones(len(y)), base, e])
            sw = np.sqrt(w)
            beta = np.linalg.lstsq((X * sw[:, None])[ok], (y * sw)[ok], rcond=None)[0]
            part = e @ beta[-e.shape[1]:]
            part -= (w * part * ok).sum() / (w * ok).sum()
            corr += shape[:, None] * (np.where(ok, sd, 0) * part)[None]
        out[k][:, EG.LI] -= corr
    return out
base = EG.cell_descriptors(cz["lat"], cz["lon"], np.load(EG.ROOT / "outputs/tformer/cache/statics.npz")["x"]).astype(float)
res = {}
for f in EG.FOLDS:
    truth = dict(np.load(EG.RT.FULL_LOSO / f"truth_{f}_stride4.npz")); pred = dict(np.load(EG.V13 / f / f"pred_{f}.npz"))
    s0 = EG.FL.score(pred, truth, EG.COLS, None)[0]["score"]
    r = {"v13": s0}
    for lab, b, th in (("E", None, False), ("Ethr", None, True)):
        r[lab] = EG.FL.score(fix(pred, truth, e_true, b, th), truth, EG.COLS, None)[0]["score"] - s0
        cs = [EG.FL.score(fix(pred, truth, ce, b, th), truth, EG.COLS, None)[0]["score"] - s0 for _, ce in ctrl]
        r[lab + "_ctrl_rs"], r[lab + "_ctrl_roll"] = cs[:5], cs[5:]
    res[f] = r
    print(f, json.dumps({k: (round(v, 5) if isinstance(v, float) else [round(x, 5) for x in v]) for k, v in r.items()}), flush=True)
json.dump(res, open("/home/babi/projects/ClimX-2026/experiments/research/elev_gate_oracle.json", "w"), indent=1)
