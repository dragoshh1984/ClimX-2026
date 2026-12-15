# G-01 v4 driver (analysis, amp sweep on tas): run from the repo root, `uv run python experiments/research/grf_v4_ghatswap.py`
# v4 (analysis): v13's per-cell feature ridge (g,g2,gslow,co2,gaer,aer; Ghat unpenalized, pen 10), level from bank 1950+,
# amp 1; Ghat = v13's emulator vs the GRF GMT (ghg incl. halocarbons + so2, taus 2/1000, fitted on gsm, unpenalized).
import sys, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0,'scripts'); sys.path.insert(0,'src')
import grf_gate as G, run_roggi as R, run_tformer as RT
from climx import greens as GR, tformer_data as TD, idxfit as IX
RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"
P = R.prepare(Path('data/lite')); w,_ = G.cells()
gsm = {k: np.asarray(P['gsm'][k],float) for k in G.SSPS}
agents = {k: GR.agent_series(G.FULL, k, None) for k in G.SSPS}
TAUS=(2,1000); NAMES=('ghg','so2')
def fit_pred(F, fold, ghat_over, v, amps=(1.0,)):
    if ghat_over is not None: F.ghat = ghat_over
    raw = RT.shift_X(F, G.SPEC)
    rows = TD.train_rows(F.train)
    xr = np.stack([raw[k][u] for k, u in rows]); mu, sd = xr.mean(axis=(0,1)), np.maximum(xr.std(axis=(0,1)),1e-9)
    x = torch.as_tensor((xr-mu)/sd, dtype=torch.float32)
    y = torch.as_tensor(np.concatenate([G.load_mm('hist',v)]+[G.load_mm(s,v) for s in F.train]))
    pen = torch.full((x.shape[2],),10.0); pen[0]=0
    A = IX.ridge_per_cell(x, y, pen).numpy().astype(float)          # (12,C,K)
    b0=100; brows=[(F.train[0],u) for u in range(b0,165)]+[(s,u) for s in F.train for u in range(165,251)]
    pb=np.stack([(raw[k][u]-mu)/sd for k,u in brows])
    mmb=np.concatenate([G.load_mm('hist',v)[b0:]]+[G.load_mm(s,v) for s in F.train]).astype(float)
    lev=(mmb-np.einsum('mck,yck->ymc',A,pb)).mean(0)
    ph=(raw[fold][165:]-mu)/sd; mid=ph[:66].mean(0,keepdims=True)
    return [lev[None]+np.einsum('mck,yck->ymc',A,mid+a*(ph-mid)) for a in amps]
for fold in G.SSPS:
    train=[s for s in G.SSPS if s!=fold]
    F = RT.Fold(fold, G.CACHE, G.FULL, P, torch.device('cpu'), False)
    gh0 = dict(F.ghat)
    comp = GR.gmt_components(agents, train, gsm, list(NAMES), TAUS, 0.0)
    # GRF GMT with the intercept: refit level to the training rows' mean of gsm
    s_all = {k: comp[k].sum(1) for k in G.SSPS}
    yr = np.concatenate([gsm[train[0]][:165]]+[gsm[s][165:] for s in train]); xr_ = np.concatenate([s_all[train[0]][:165]]+[s_all[s][165:] for s in train])
    c0 = yr.mean()-xr_.mean(); ggrf={k: s_all[k]+c0 for k in G.SSPS}
    out=[]
    for v in ('tas',):
        tg=G.target(fold,v); v13=np.load(f'outputs/grf/v13/{fold}.npz')[v].astype(float)
        AMPS=(0.7,0.8,0.9,1.0)
        pa=fit_pred(F,fold,dict(gh0),v,AMPS); pb_=fit_pred(F,fold,ggrf,v,AMPS)
        out.append(f"{v}: v13 {G.rmse(v13,tg,w)[0]:.4f} | Ghat " + " ".join(f"a{a}:{G.rmse(q,tg,w)[0]:.4f}" for a,q in zip(AMPS,pa)) + " | GRF " + " ".join(f"a{a}:{G.rmse(q,tg,w)[0]:.4f}" for a,q in zip(AMPS,pb_)))
    print(fold, ' || '.join(out), flush=True)
