"""ANALYSIS ONLY — is the per-cell daily-variability-change error a FORCED (predictable) model error?
`_bc`-gate design: within a fold, the error map (truth − sim change in daily sd, 2071-2100 vs 2015-34) of a
TRAINING-scenario rendering (donors exclude that scenario) vs the error map of the held-out scenario. Different
scenarios, so the truth's internal noise is independent; shuffled-cell control."""
import numpy as np
from pathlib import Path

cache = Path("outputs/tformer/cache")
E, L = slice(0, 20), slice(56, 86)
rng = np.random.default_rng(0)

def anom_sd(x):
    a = x - x.mean(0, keepdims=True)
    return a.reshape(-1, a.shape[-1]).std(0)

def err_map(fold, target, v):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{fold}_on_{target}_step8_k16")
    sims, cols = [], []
    for f in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(f); sims.append(np.concatenate([z[v][E], z[v][L]])); cols.append(z["cols"])
    sim = np.concatenate(sims, -1); cols = np.concatenate(cols)
    tru = np.load(cache / f"daily_{target}_{v}.npy", mmap_mode="r")
    tE = np.stack([np.asarray(tru[u])[..., cols] for u in range(0, 20)])
    tL = np.stack([np.asarray(tru[u])[..., cols] for u in range(56, 86)])
    return (anom_sd(tL) - anom_sd(tE)) - (anom_sd(sim[20:]) - anom_sd(sim[:20]))

for fold, trains in (("ssp126", ("ssp370", "ssp585")), ("ssp370", ("ssp126", "ssp585")), ("ssp585", ("ssp126", "ssp370"))):
    for v in ("tasmin", "tasmax"):
        h = err_map(fold, fold, v)
        for t in trains:
            m = err_map(fold, t, v)
            r = np.corrcoef(m, h)[0, 1]
            ctrl = np.mean([abs(np.corrcoef(rng.permutation(m), h)[0, 1]) for _ in range(50)])
            print(f"fold {fold} {v}: recon {t} vs held-out error map r {r:+.2f} (shuffled |r| {ctrl:.2f})", flush=True)
