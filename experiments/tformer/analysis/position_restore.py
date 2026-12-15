"""ANALYSIS ONLY (never applied to a submission; CLAUDE.md rule 2). Question: the amplitude shrink (`_ampscm`, kappa~0.9)
wins locally but pulls predictions toward the low scenario. Would restoring the shrink's REGIONAL-MEAN part (keeping
the per-cell shrink) score better? P = P_amp + a * R(P_noamp - P_amp), R = per-year cos-lat region mean over land.
If yes, the field-level version is: kappa applied only to the within-region deviation of the forced response."""
import json, sys
import numpy as np
sys.path[:0] = ["scripts", "src"]
import run_tformer as RT
from climx import metric_full as MF

COLS = np.arange(0, 288, 4)
MASK = MF.MASK[:, COLS].ravel()
W = np.repeat(np.cos(np.deg2rad(MF.LATS)), len(COLS))
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL"]
BASE = "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21"
RUNS = {"ssp126": ("_ampscmx", ""), "ssp370": ("_ampscm", ""), "ssp585": ("_ampscmx", "")}

def regmean(x):
    out = np.zeros_like(x)
    for rc in np.unique(MASK[MASK >= 0]):
        m = MASK == rc
        out[:, m] = ((x[:, m] * W[m]).sum(1) / W[m].sum())[:, None]
    return out

def score(t, p):
    nn, val = MF.cell_nnse(t, p); return MF.region_score(nn, val, COLS)

tot = {a: [] for a in (0.0, 0.5, 1.0)}
for f, (amp, _) in RUNS.items():
    tr = np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz")
    pa = np.load(f"outputs/tformer/runs/{BASE}{amp}_cal364_s0/{f}/pred_{f}.npz")
    p0 = np.load(f"outputs/tformer/runs/{BASE}_cal364_s0/{f}/pred_{f}.npz")
    line = []
    for a in tot:
        s = 0.0
        for k in TEMP:
            A, Z = pa[k].astype(float), p0[k].astype(float)
            s += score(tr[k], A + a * regmean(Z - A)) / 15
        tot[a].append(s); line.append(f"a={a}: {s:.5f}")
    s0 = sum(score(tr[k], p0[k].astype(float)) for k in TEMP) / 15
    print(f"{f}: temperature part (sum/15)  no-amp {s0:.5f}  " + "  ".join(line), flush=True)
for a, v in tot.items():
    print(f"a={a}: mean over folds {np.mean(v):.5f}  (Δ vs a=0: {np.mean(v) - np.mean(tot[0.0]):+.5f})")
