"""ANALYSIS ONLY (2026-12-05, user go): is any of the submitted arm's held-out error systematic across the 3 LOSO folds?
Part A (index maps, stride-4 columns): per index and cell, standardized 86-y bias b_f = mean_t(pred - truth) / sd_t(truth).
  - r(b_f, mean of the other two folds' b) per index, with a cell-shuffle control;
  - share of cells with the same sign on all 3 folds and |b| > 0.25 on each (independent-noise expectation ~ 2/8 x P(|b|>0.25)^3);
  - transfer ceiling: rescore fold f after subtracting the other two folds' mean bias (x sd_t of fold f's truth) from
    its predictions. This is only a measurement of how much a cross-fold-learned per-cell correction COULD carry;
    a real arm would have to apply it to the daily fields (rule 2), never to index maps.
Part B (texture, stride-8 dump cells): per cell, lag-1 autocorrelation of daily tasmax anomalies (vs the year-month
  mean), wet-after-wet probability p11 (pr >= 1 mm), and corr(tasmax anomaly, wet day). Error sim - truth per fold,
  cross-fold correlation as in Part A, and error size vs the spread of the truth statistic across the 3 runs."""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "src")
from climx import metric_full as MF
from climx.members import MONTH_OF_DOY

FOLDS = ("ssp126", "ssp370", "ssp585")
TAG = {"ssp126": "ampscmx", "ssp370": "ampscm", "ssp585": "ampscmx"}
RUN = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
cols = np.arange(0, 288, 4)
land = MF.land(cols)
w = np.repeat(np.cos(np.deg2rad(MF.LATS)), len(cols))
rng = np.random.default_rng(0)

def wcorr(a, b, m):
    a, b, ww = a[m], b[m], w[m]
    a = a - np.average(a, weights=ww); b = b - np.average(b, weights=ww)
    return float(np.average(a * b, weights=ww) / np.sqrt(np.average(a * a, weights=ww) * np.average(b * b, weights=ww)))

P = {f: np.load(RUN.format(TAG[f], f, f)) for f in FOLDS}
T = {f: np.load(f"outputs/roggi/full_loso/truth_{f}_stride4.npz") for f in FOLDS}
idx = list(P["ssp126"].keys())
print("== Part A: standardized 86-y bias, cross-fold transfer")
print(f"{'index':7s} {'r126':>6s} {'r370':>6s} {'r585':>6s} {'ctl sd':>6s} {'same3':>6s} {'null':>6s} | gain if other-fold bias removed 126/370/585")
tot_gain = np.zeros(3)
for k in idx:
    b, sd = {}, {}
    for f in FOLDS:
        t, p = T[f][k].astype(np.float64), P[f][k].astype(np.float64)
        sd[f] = t.std(0)
        ok = sd[f] > 1e-9
        b[f] = np.where(ok, (p - t).mean(0) / np.where(ok, sd[f], 1), np.nan)
    m = land & np.all([np.isfinite(b[f]) for f in FOLDS], 0)
    rs, gains = [], []
    for i, f in enumerate(FOLDS):
        other = np.mean([b[g] for g in FOLDS if g != f], 0)
        rs.append(wcorr(b[f], other, m))
        t, p = T[f][k].astype(np.float64), P[f][k].astype(np.float64)
        corr = np.where(m, np.nan_to_num(other) * sd[f], 0.0)
        s0 = MF.region_score(*MF.cell_nnse(t, p), cols)
        s1 = MF.region_score(*MF.cell_nnse(t, p - corr[None]), cols)
        gains.append(s1 - s0)
    ctl = np.std([wcorr(rng.permutation(b["ssp126"][m]), np.mean([b["ssp370"], b["ssp585"]], 0)[m], np.ones(m.sum(), bool)) if False else
                  float(np.corrcoef(rng.permutation(b["ssp126"][m]), np.mean([b["ssp370"], b["ssp585"]], 0)[m])[0, 1]) for _ in range(20)])
    big = np.all([np.abs(b[f]) > 0.25 for f in FOLDS], 0) & m
    same = big & (np.all([b[f] > 0 for f in FOLDS], 0) | np.all([b[f] < 0 for f in FOLDS], 0))
    pbig = np.mean([np.mean(np.abs(b[f][m]) > 0.25) for f in FOLDS])
    tot_gain += np.array(gains) / len(idx)
    print(f"{k:7s} {rs[0]:+6.2f} {rs[1]:+6.2f} {rs[2]:+6.2f} {ctl:6.2f} {same.sum() / m.sum():6.3f} {0.25 * pbig ** 3:6.3f} | "
          + " ".join(f"{g:+.4f}" for g in gains), flush=True)
print(f"mean over indices of the transfer gain per fold (≈ score change): {np.round(tot_gain, 4).tolist()}", flush=True)

print("\n== Part B: weather texture (stride-8 dump cells, 16 realizations)")
cache = Path("outputs/tformer/cache")
def texture(tx, pr):                                   # (86, 365, C) each -> (3, C)
    anom = tx.copy()
    for m_ in range(12):
        s = MONTH_OF_DOY == m_
        anom[:, s] -= anom[:, s].mean(1, keepdims=True)
    a0, a1 = anom[:, :-1].reshape(-1, anom.shape[-1]), anom[:, 1:].reshape(-1, anom.shape[-1])
    ac = (a0 * a1).mean(0) / np.sqrt((a0 ** 2).mean(0) * (a1 ** 2).mean(0))
    wet = pr >= 1.0
    ww, wn = wet[:, :-1], wet[:, 1:]
    p11 = (ww & wn).sum((0, 1)) / np.maximum(ww.sum((0, 1)), 1)
    wf = wet.reshape(-1, wet.shape[-1]).astype(np.float64); af = anom.reshape(-1, anom.shape[-1])
    wf -= wf.mean(0); cwt = (wf * af).mean(0) / np.sqrt((wf ** 2).mean(0) * (af ** 2).mean(0) + 1e-12)
    return np.stack([ac, p11, cwt])
err, tru_all, cw = {}, {}, None
for f in FOLDS:
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{f}_on_{f}_step8_k16")
    sims, cl = [], []
    for fn in sorted(d.glob("daily_dump_c*.npz")):
        z = np.load(fn); cl.append(z["cols"])
        sims.append(np.mean([texture(z["tasmax"][:, :, r], z["pr"][:, :, r]) for r in range(z["pr"].shape[2])], 0))
    cl = np.concatenate(cl); sim = np.concatenate(sims, -1)
    tx = np.load(cache / f"daily_{f}_tasmax.npy", mmap_mode="r")[:, :, cl].astype(np.float32)
    pr = np.load(cache / f"daily_{f}_pr.npy", mmap_mode="r")[:, :, cl].astype(np.float32)
    tru = texture(tx, pr)
    err[f], tru_all[f] = sim - tru, tru
    if cw is None:
        cw = np.load(cache / "cells.npz")["coslat"][cl]
names = ("tasmax lag-1 autocorr", "wet-after-wet p11", "corr(tasmax anom, wet)")
def wc(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a, b, ww = a[m], b[m], cw[m]
    a = a - np.average(a, weights=ww); b = b - np.average(b, weights=ww)
    return float(np.average(a * b, weights=ww) / np.sqrt(np.average(a * a, weights=ww) * np.average(b * b, weights=ww)))
for i, n in enumerate(names):
    rs = [wc(err[f][i], np.mean([err[g][i] for g in FOLDS if g != f], 0)) for f in FOLDS]
    rms = [float(np.sqrt(np.average(err[f][i] ** 2, weights=cw))) for f in FOLDS]
    bias = [float(np.average(err[f][i], weights=cw)) for f in FOLDS]
    spread = float(np.sqrt(np.average(np.var([tru_all[f][i] for f in FOLDS], 0), weights=cw)))
    print(f"{n:24s} cross-fold r {' '.join(f'{r:+.2f}' for r in rs)} | rms err {' '.join(f'{x:.4f}' for x in rms)} | "
          f"mean bias {' '.join(f'{x:+.4f}' for x in bias)} | truth spread across runs {spread:.4f}", flush=True)
