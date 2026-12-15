# G-01 v2 driver (analysis): run from the repo root, `uv run python experiments/research/grf_v2_pattern.py tas global`
# v2 pattern-GRF: agent time shapes from the global (or AR6-regional) mean, per-cell loadings. Inner-selected.
import sys, itertools, numpy as np, time
sys.path.insert(0,'scripts'); sys.path.insert(0,'src')
import grf_gate as G
from climx import greens as GR
w, region = G.cells(); n_c=len(w); n_r=region.max()+1
group = (np.arange(12)[:, None] * n_r + region[None]).ravel(); w_col=np.tile(w,12)
V = sys.argv[1] if len(sys.argv)>1 else 'tas'
LEVEL = sys.argv[2] if len(sys.argv)>2 else 'global'
TAUS=[(1,4,30,200),(1,4,30),(2,20,200),(1,8,60),(4,100),(2,1000)]
AG=[('ghg','so2'),('co2','nonco2','so2'),('ghg','so2','bc')]
LAM1=[0.001,0.01]; LAM2=[0.0,0.01,0.1]; POOL=[0.0,1.0]
def grp_mean(y):   # y (N,12,C) -> global (N,1) or region (N,R) annual means, region-equal / cos-lat weights
    a = y.mean(1)
    if LEVEL=='global': return (a*w).sum(-1,keepdims=True)
    return np.stack([(a[:,region==r]*w[region==r]).sum(-1)/w[region==r].sum() for r in range(n_r)],1)
def predict(agents, fit, key, y3, taus, names, lam1, lam2, pool):
    xa = {k: GR.design(agents[k], list(names), taus) for k in set(fit)|{key}}
    xr = np.concatenate([xa[fit[0]][:165]]+[xa[s][165:] for s in fit])
    comp = GR.agent_components(xr, grp_mean(y3), lam1, len(names), len(taus), xa)   # key -> (251,G,A)
    def cellx(k, rows):
        c = comp[k][rows]                         # (n,G,A)
        return c[:,0,:] if LEVEL=='global' else c[:, region, :]   # (n,A) or (n,C,A)
    rows_fit = [(fit[0], slice(0,165))]+[(s, slice(165,251)) for s in fit]
    Y = y3.reshape(len(y3),-1)
    if LEVEL=='global':
        x = np.concatenate([cellx(k,sl) for k,sl in rows_fit])
        m = GR.fit_ridge(x, Y, lam2, pool, group, w_col)
        return m.predict(cellx(key, slice(165,251))).reshape(86,12,n_c)
    # regional: per-cell design differs -> per-cell 2-3 col OLS/ridge (no pooling, vectorized)
    x = np.concatenate([cellx(k,sl) for k,sl in rows_fit])          # (N,C,A)
    xt = cellx(key, slice(165,251))
    mu, sd = x.mean(0), x.std(0)+1e-12
    xs=(x-mu)/sd; xts=(xt-mu)/sd; N=len(x)
    y = y3 - y3.mean(0)                                              # (N,12,C)
    Gm = np.einsum('nca,ncb->cab', xs, xs) + N*lam2*np.eye(xs.shape[2])[None]
    b = np.einsum('nca,nmc->cma', xs, y)
    B = np.linalg.solve(Gm[:,None], b[...,None])[...,0]           # (C,12,A)
    return y3.mean(0)[None] + np.einsum('yca,cma->ymc', xts, B)
for fold in G.SSPS:
    t0=time.time()
    train=[s for s in G.SSPS if s!=fold]
    agents = {k: GR.agent_series(G.FULL, k, None) for k in G.SSPS}
    mm = {s: G.load_mm(s,V).astype(float) for s in ('hist',)+G.SSPS}
    ys = lambda segs: np.concatenate([mm['hist']]+[mm[s] for s in segs])
    tgt = {s: G.target(s,V) for s in G.SSPS}
    sc=[]
    pools = POOL if LEVEL=='global' else [0.0]
    for taus,names,l1,l2,pool in itertools.product(TAUS,AG,LAM1,LAM2,pools):
        e=[G.rmse(predict(agents,[a],b,ys([a]),taus,names,l1,l2,pool),tgt[b],w)[0]**2 for a,b in ((train[0],train[1]),(train[1],train[0]))]
        sc.append((np.mean(e),taus,names,l1,l2,pool))
    sc.sort(key=lambda r:r[0]); best=sc[0]
    p = predict(agents,train,fold,ys(train),*best[1:])
    v13=np.load(f'outputs/grf/v13/{fold}.npz')[V].astype(float)
    r=G.rmse(p,tgt[fold],w); rv=G.rmse(v13,tgt[fold],w)
    np.save(f'outputs/grf/pred_v2{LEVEL[0]}_{fold}_{V}.npy', p.astype(np.float32))
    print(f"{fold} {V} v2-{LEVEL}: grf {r[0]:.4f}/{r[1]:.4f} v13 {rv[0]:.4f}/{rv[1]:.4f} frac {1-r[0]**2/rv[0]**2:+.3f} chosen {best[1:]} ({time.time()-t0:.0f}s)", flush=True)
