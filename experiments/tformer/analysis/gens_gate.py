import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import run_roggi as R
from climx.indices import INDEX_ORDER
P = R.prepare(Path("data/lite")); S = ("ssp126", "ssp370", "ssp585")
land = np.load("outputs/tformer/cache/cells.npz")["land_idx"]
T = {s: dict(np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz")) for s in S}
g = {s: np.asarray(P["gsm"][s], float)[-86:] for s in S}
X = np.concatenate([np.stack([np.ones(86), g[s], g[s] ** 2], 1) for s in S])
SIG2 = 0.13 ** 2   # largest per-fold rms of Ghat - true21 (0.083-0.128 K)
for k in INDEX_ORDER:
    Y = np.concatenate([T[s][k][:, land] for s in S]).astype(float)
    ok = np.isfinite(Y).all(0)
    c, *_ = np.linalg.lstsq(X, Y[:, ok], rcond=None)
    shift = np.abs(c[2]) * SIG2                       # Jensen shift of the mean index
    sd = np.concatenate([T[s][k][:, land][:, ok] for s in S]).std(0)
    print(f"{k:6s} median |shift| {np.median(shift):.4f}  p95 {np.quantile(shift, .95):.4f}  as frac of interannual sd: median {np.median(shift / np.maximum(sd, 1e-6)):.4f}")
