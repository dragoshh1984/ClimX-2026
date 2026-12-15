"""Probe v4: anomaly(z)-year bank + forcing-conditioned location-scale marginals; stride-4 subset of land cells,
own region-nNSE scorer (validated: truth->1.0) with sampling-noise correction (R->inf). BLAS fits, 4 workers."""
import sys, time, json, os
sys.path.insert(0, "scripts")
import numpy as np
import multiprocessing as mp

SP = "/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad"
fold = sys.argv[1]; R = int(sys.argv[2]); STRIDE = int(sys.argv[3])
VARIANTS = sys.argv[4].split(",")
VARS = ("tas", "tasmax", "tasmin", "pr")
cache = f"{SP}/cache_{fold}_s{STRIDE}.npz"
from eval_harness import load_fold, indices
t0 = time.time()
if not os.path.exists(cache):
    D = load_fold(fold)
    sel = np.arange(0, D.n_cells, STRIDE)
    rows = [("historical", 1850 + i) for i in range(165)] + [(s, 2015 + i) for s in D.train for i in range(86)]
    k0 = D.train[0]
    g_rows = np.array([np.asarray(D.ghat[k0 if s == "historical" else s])[y - 1850] for s, y in rows])
    X = {v: np.stack([(D.hist[v][y - 1850] if s == "historical" else D.ssp[s][v][y - 2015])[:, sel] for s, y in rows]).astype(np.float32) for v in VARS}
    land = D._F.land_idx[sel]
    np.savez(cache, **{f"X_{v}": X[v] for v in VARS}, g_rows=g_rows, g_tgt=np.asarray(D.ghat[fold])[165:],
             rows=np.array([f"{s}:{y}" for s, y in rows]), train=np.array(D.train),
             lat=D.lat[sel], region=D.region[sel], **{f"thr_{k}": a[:, sel] for k, a in D._thr.items()},
             **{f"truth_{k}": np.asarray(v)[:, land] for k, v in D._truth[fold].items()})
    del D, X
Z_ = np.load(cache)
rows = list(Z_["rows"]); train = list(Z_["train"]); g_rows = Z_["g_rows"]; g_tgt = Z_["g_tgt"]
lat = Z_["lat"]; reg = Z_["region"]; thr = {k[4:]: Z_[k] for k in Z_.files if k.startswith("thr_")}
truth = {k[6:]: Z_[k] for k in Z_.files if k.startswith("truth_")}
X = {v: Z_[f"X_{v}"].astype(np.float64) for v in VARS}
X["pr"] = np.log(X["pr"] + 0.1)
XMAX = X["pr"].max(axis=(0, 1)) + np.log(1.5)  # cap generated log-pr at 1.5x the cell maximum seen in training
N, _, C = X["tas"].shape
print(f"loaded N={N} C={C} {time.time()-t0:.0f}s", flush=True)

d = np.arange(365); w = 2 * np.pi * d / 365
H = np.stack([np.ones(365)] + [f(k * w) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)

def covs(g, kind):
    c = [np.ones_like(g)]
    if kind in ("g", "g2"): c.append(g)
    if kind == "g2": c.append(g ** 2)
    return np.stack(c, 1)  # (n,P)

def design(g, kind, K):
    cv = covs(g, kind)
    return np.einsum("dk,np->ndkp", H[:, :K], cv).reshape(len(g) * 365, -1)

def fit(Y, M):
    A = M.T @ M; b = M.T @ Y.reshape(M.shape[0], -1)
    return np.linalg.solve(A, b)

def build(kind, scale):
    M7 = design(g_rows, kind, 7); M5 = design(g_rows, kind if scale else "static", 5)
    P, Zb = {}, {}
    for v in VARS:
        bm = fit(X[v], M7)
        r = X[v] - (M7 @ bm).reshape(N, 365, C)
        bs = fit(r ** 2, M5)
        s2 = np.maximum((M5 @ bs).reshape(N, 365, C), 1e-3 * r.var(axis=(0, 1)))
        Zb[v] = (r / np.sqrt(s2)).astype(np.float32)
        P[v] = ("ls", bm, bs)
    return P, Zb


LEV = np.concatenate([[0.005, 0.01, 0.025], np.arange(0.05, 0.951, 0.05), [0.975, 0.99, 0.995]])
J = len(LEV)
MONTH = np.minimum((np.arange(365) // 30.42).astype(int), 11)
NB = 6
order = np.argsort(g_rows); bins = np.array_split(order, NB)
gb = np.array([g_rows[b].mean() for b in bins])

def qfit(r):
    """r (N,365,C) residual -> knots coefficients a,b (12,C,J): q_j(g) = a + b g (binned quantiles, LS in g)."""
    a = np.empty((12, C, J)); b = np.empty((12, C, J))
    Gm = np.stack([np.ones(NB), gb], 1)
    for m in range(12):
        dm = MONTH == m
        Q = np.stack([np.quantile(r[bi][:, dm].reshape(-1, C), LEV, axis=0).T for bi in bins])  # (NB,C,J)
        coef = np.linalg.lstsq(Gm, Q.reshape(NB, -1), rcond=None)[0].reshape(2, C, J)
        a[m], b[m] = coef
    return a, b

def knots(a, b, g):  # -> (365,C,J) monotone knots at forcing g
    k = a[MONTH] + b[MONTH] * g
    return np.sort(k, axis=-1)

def pit(x, k):
    """x (365,C), k (365,C,J) -> (u index-space position in [0,J-1], excess below/above edges)."""
    i = (x[..., None] >= k).sum(-1)                      # 0..J
    lo = np.clip(i - 1, 0, J - 2)
    kl = np.take_along_axis(k, lo[..., None], -1)[..., 0]; kh = np.take_along_axis(k, (lo + 1)[..., None], -1)[..., 0]
    frac = np.clip((x - kl) / np.maximum(kh - kl, 1e-9), 0, 1)
    pos = lo + frac
    exc = np.where(i == 0, x - k[..., 0], np.where(i == J, x - k[..., -1], 0.0))
    return pos.astype(np.float32), exc.astype(np.float32)

def ipit(pos, exc, k):
    lo = np.clip(np.floor(pos).astype(int), 0, J - 2); frac = pos - lo
    kl = np.take_along_axis(k, lo[..., None], -1)[..., 0]; kh = np.take_along_axis(k, (lo + 1)[..., None], -1)[..., 0]
    return kl + frac * (kh - kl) + exc

def build_q(qvars):
    M7 = design(g_rows, "g", 7)
    P, Zb = {}, {}
    for v in VARS:
        bm = fit(X[v], M7)
        r = X[v] - (M7 @ bm).reshape(N, 365, C)
        if v in qvars:
            a, b = qfit(r)
            pos = np.empty((N, 365, C), np.float32); exc = np.empty((N, 365, C), np.float32)
            for n in range(N):
                pos[n], exc[n] = pit(r[n], knots(a, b, g_rows[n]))
            P[v] = ("q", bm, a, b); Zb[v] = (pos, exc)
            rt = ipit(pos[100], exc[100], knots(a, b, g_rows[100])) - r[100]
            print(f"  qmap {v}: roundtrip max|err| {np.abs(rt).max():.2e}; pos mean {pos.mean() / (J - 1):.3f}", flush=True)
        else:
            M5 = design(g_rows, "g", 5); bs = fit(r ** 2, M5)
            s2 = np.maximum((M5 @ bs).reshape(N, 365, C), 1e-3 * r.var(axis=(0, 1)))
            P[v] = ("ls", bm, bs); Zb[v] = (r / np.sqrt(s2)).astype(np.float32)
    return P, Zb

def realize(seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, 86)
    for t in range(IC):
        idx[t] = rows.index(f"{train[rng.integers(len(train))]}:{2015 + t}")
    M7 = design(g_tgt, KIND, 7); M5 = design(g_tgt, KIND if SCALE else "static", 5)
    f = {}
    for v in VARS:
        if P[v][0] == "q":
            _, bm, a, b = P[v]; pos, exc = Zb[v]
            mu = (design(g_tgt, "g", 7) @ bm).reshape(86, 365, C)
            x = np.stack([mu[t] + ipit(pos[idx[t]], exc[idx[t]], knots(a, b, g_tgt[t])) for t in range(86)])
        else:
            _, bm, bs = P[v]
            x = (M7 @ bm).reshape(86, 365, C) + np.sqrt(np.maximum((M5 @ bs).reshape(86, 365, C), 1e-6)) * Zb[v][idx]
        f[v] = (np.maximum(np.exp(np.minimum(x, XMAX)) - 0.1, 0) if v == "pr" else x).astype(np.float32)
    ix = indices(f, thr=thr)
    return {k: np.asarray(a, np.float64) for k, a in ix.items()}

wlat = np.cos(np.deg2rad(lat))
def myscore(pred, s2R=None):
    per = {}
    for k, T in truth.items():
        var = T.var(0); ok = var > 1e-6
        mse = ((pred[k] - T) ** 2).mean(0) - (0 if s2R is None else s2R[k].mean(0))
        nn = (1 - mse / np.where(ok, var, 1)); nn = nn / (2 - nn)
        per[k] = float(np.mean([np.average(nn[(reg == g) & ok], weights=wlat[(reg == g) & ok])
                                for g in np.unique(reg) if ((reg == g) & ok).any()]))
    return float(np.mean(list(per.values()))), per

out = {}
for name in VARIANTS:
    t = time.time()
    KIND = {"static": "static"}.get(name.split("_")[0], name.split("_")[0])  # static | g | g2
    SCALE = "scale" in name
    IC = int(name.split("ic")[1]) if "_ic" in name else 0
    if name.startswith("qmap"):
        KIND, SCALE = "g", True
        P, Zb = build_q(("tas", "tasmax", "tasmin", "pr") if name.startswith("qmap_all") else ("pr",))
        diag = float("nan")
    else:
        P, Zb = build(KIND, SCALE)
        zm = Zb["tas"].mean(1); diag = float(np.mean([np.corrcoef(g_rows, zm[:, c])[0, 1] for c in range(0, C, 7)]))
    with mp.get_context("fork").Pool(4) as pool:
        ixs = pool.map(realize, range(R))
    mean = {k: np.mean([a[k] for a in ixs], 0) for k in ixs[0]}
    s2R = {k: np.var([a[k] for a in ixs], 0, ddof=1) / R for k in ixs[0]}
    sc, per = myscore(mean); si, peri = myscore(mean, s2R)
    out[name] = dict(score=sc, score_Rinf=si, per=per, per_Rinf=peri, corr_g_zmean_tas=diag)
    print(f"{name} {fold} R={R} score {sc:.4f} R->inf {si:.4f} corr(g,annual z_tas) {diag:.3f} {time.time()-t:.0f}s | "
          + " ".join(f"{k}:{v:.3f}" for k, v in peri.items()), flush=True)
    json.dump(out, open(f"{SP}/p5_{fold}.json", "w"), indent=1)
    del P, Zb
