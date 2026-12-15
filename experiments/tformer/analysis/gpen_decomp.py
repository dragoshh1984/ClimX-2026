"""ANALYSIS ONLY — `_gpen` gate: which ridge predictor groups drive the forced temperature change in the training-only
kappa tasks (fold ssp370: fit hist+ssp585 -> validate ssp126 (kappa ~0.86), fit hist+ssp126 -> validate ssp585)?
Per group: contribution to the predicted 2061-80 minus 2005-14 change (tas, months/levels averaged, land-weighted),
vs the truth's 21-y smoothed change. The group that over-delivers at low forcing is the candidate for its own penalty."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "scripts")
import run_tformer as T
import run_roggi as R
from climx import shift as SH
from climx import tformer_data as TD

SPEC = "g+g2+gslow+co2+gaer+aer+gfs+fpr+aerb+ghgsep+ods+ccn+easo2+hfc+so2c+twg+ombc+ch4"
LAM = 30.0
T.GMT_TARGET, T.GMT_TAG = "gsm", "_gmtsm21"
T.CAL364 = True
P = R.prepare(Path("data/lite"))
F = T.Fold("ssp370", Path("outputs/tformer/cache"), Path("data/full_cache"), P, torch.device("cpu"), False)
codes = SH.parse_spec(SPEC)
# column count per code from prefix specs
X = T.shift_X(F, SPEC)
widths, prev = [], 0
for i in range(1, len(codes) + 1):
    p = T.shift_X(F, "+".join(codes[:i]))[F.train[0]].shape[-1] if i < len(codes) else X[F.train[0]].shape[-1]
    widths.append(p - prev); prev = p
groups = [(c, w) for c, w in zip(codes, widths)]
print("groups", groups, flush=True)
Q = T.QData(F, resid=False)
a = F.train[0]
hist = [(a, u) for u in range(R.N_HIST)]
w = F.w / F.w.sum()
L = len(TD.TEMP_LEVELS)
B, LATE = T.AMPSC_BASE, T.AMPSC_LATE
hb = np.stack([Q.raw(a, u) for u in range(R.N_HIST)])[B].mean(0).reshape(12, 4, L, F.n_cells)
for v in F.train:
    fit = [k for k in F.train if k != v]
    Xf, Yf = T.shift_rows(F, Q, X, hist + [r for k in fit for r in T.ssp_rows(k)])
    m = SH.Ridge.fit(Xf, Yf, LAM)
    del Xf, Yf
    Z = (X[v] - m.xm) / m.xs                                          # (251, C, p)
    dZ = Z[LATE].mean(0) - Z[B].mean(0)                               # (C, p)
    Bm = m.B.reshape(F.n_cells, -1, 12, 4, L)[:, :, :, 0].mean(axis=(2, 3))  # tas, months/levels mean -> (C, p)
    contrib = dZ * Bm                                                 # (C, p)
    ser = np.stack([Q.raw(v, u) for u in range(TD.N_ALL)])
    sm = T.smooth_years(ser, 21).reshape(TD.N_ALL, 12, 4, L, F.n_cells)
    dy = (sm[LATE].mean(0) - hb)[:, 0].mean(axis=(0, 1))              # (C,) truth smoothed tas change
    pred = m.predict(X[v]).reshape(TD.N_ALL, 12, 4, L, F.n_cells)
    dp = (pred[LATE].mean(0) - pred[B].mean(0))[:, 0].mean(axis=(0, 1))
    i0 = 0
    print(f"\n{'+'.join(fit)} -> {v}: truth dtas {float(w @ dy):+.3f}, pred {float(w @ dp):+.3f}, "
          f"sum of contributions {float(w @ contrib.sum(1)):+.3f}", flush=True)
    for c, wd in groups:
        s = float(w @ contrib[:, i0:i0 + wd].sum(1)); i0 += wd
        print(f"  {c:7s} {s:+.3f}", flush=True)
    del m, ser, sm, pred
