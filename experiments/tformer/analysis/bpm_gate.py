"""Gate for `_bpm` (analysis only): do the three SSP truth runs share a per-cell anomaly early (branch-point memory)?
Residual = truth index − pooled per-cell quadratic in true gsm (fit on all 3 SSPs). Correlate per-cell window-mean
residual maps between SSP pairs, early (2015-34) vs controls (2041-60, 2081-2100)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import run_roggi as R
from climx.indices import INDEX_ORDER
P = R.prepare(Path("data/lite"))
S = ("ssp126", "ssp370", "ssp585")
land = np.load("outputs/tformer/cache/cells.npz")["land_idx"]
T = {s: dict(np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz")) for s in S}
g = {s: np.asarray(P["gsm"][s], float)[-86:] for s in S}
X = np.concatenate([np.stack([np.ones(86), g[s], g[s] ** 2], 1) for s in S])
W = {"2015-34": slice(0, 20), "2041-60": slice(26, 46), "2081-2100": slice(66, 86)}
for k in INDEX_ORDER:
    Y = np.concatenate([T[s][k][:, land] for s in S]).astype(float)
    ok = np.isfinite(Y).all(0) & (Y.std(0) > 1e-6)
    c, *_ = np.linalg.lstsq(X, Y[:, ok], rcond=None)
    res = {s: (T[s][k][:, land][:, ok] - (np.stack([np.ones(86), g[s], g[s] ** 2], 1) @ c)) for s in S}
    row = []
    for wn, w in W.items():
        m = {s: res[s][w].mean(0) for s in S}
        r = np.mean([np.corrcoef(m[a], m[b])[0, 1] for a, b in (("ssp126", "ssp370"), ("ssp126", "ssp585"), ("ssp370", "ssp585"))])
        row.append(f"{wn} {r:+.2f}")
    print(f"{k:6s} " + " | ".join(row), flush=True)
