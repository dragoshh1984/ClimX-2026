"""G-01 `_grfg` render diagnosis: per-index and per-AR6-region score delta of an idxfit run vs v13 on one fold.
Region delta = contribution to the fold score (mean over 15 indices of the mean over regions), summed over indices.
Usage (repo root): uv run python experiments/research/grf_render_diag.py <fold> [run_dir_name]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from climx import metric_full as MF  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

AR6 = ("GIC NWN NEN WNA CNA ENA NCA SCA CAR NWS NSA NES SAM SWS SES SSA NEU WCE EEU MED SAH WAF CAF NEAF SEAF WSAF ESAF "
       "MDG RAR WSB ESB RFE WCA ECA TIB EAS ARP SAS SEA NAU CAU EAU SAU NZ EAN WAN").split()
RUNS = Path("outputs/idxfit/runs")
V13 = "idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0"
GRFG = V13.replace("_gslfloor_", "_gslfloor_grfg_")
fold = sys.argv[1]
arm = sys.argv[2] if len(sys.argv) > 2 else GRFG
cols = np.arange(0, 288, 4)
truth = np.load(f"outputs/roggi/full_loso/truth_{fold}_stride4.npz")
pa, pb = np.load(RUNS / arm / fold / f"pred_{fold}.npz"), np.load(RUNS / V13 / fold / f"pred_{fold}.npz")
mask = MF.MASK[:, cols].ravel()
w = np.repeat(np.cos(np.deg2rad(MF.LATS)), len(cols))
regs = [r for r in np.unique(mask[mask >= 0])]
dreg = np.zeros(len(regs))
print(f"{fold}: score arm {json.load(open(RUNS / arm / fold / f'score_{fold}.json'))['score']:.5f} "
      f"v13 {json.load(open(RUNS / V13 / fold / f'score_{fold}.json'))['score']:.5f} "
      f"(amp arm {json.load(open(RUNS / arm / fold / f'score_{fold}.json'))['amp']:.3f})")
line = []
for k in INDEX_ORDER:
    t = np.asarray(truth[k])
    na, va = MF.cell_nnse(t, pa[k])
    nb, vb = MF.cell_nnse(t, pb[k])
    ri = []
    for j, rc in enumerate(regs):
        m = (mask == rc) & va & vb
        if w[m].sum() < 1e-12:
            ri.append(0.0)
            continue
        ri.append(float(((na[m] - nb[m]) * w[m]).sum() / w[m].sum()))
    ri = np.array(ri)
    dreg += ri / len(regs) / len(INDEX_ORDER)
    line.append(f"{k} {ri.mean():+.4f}")
print("per index (region-mean nNSE delta): " + ", ".join(line))
o = np.argsort(dreg)
name = lambda j: AR6[regs[j]] if regs[j] < len(AR6) else str(regs[j])  # noqa: E731
print("regions hurt most: " + ", ".join(f"{name(j)} {dreg[j]*1e4:+.1f}e-4" for j in o[:6]))
print("regions helped most: " + ", ".join(f"{name(j)} {dreg[j]*1e4:+.1f}e-4" for j in o[::-1][:6]))
print(f"regions worse {int((dreg < 0).sum())}/{len(regs)}; sum {dreg.sum():+.5f}")
