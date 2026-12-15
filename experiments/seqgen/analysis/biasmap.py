"""ANALYSIS ONLY — where does seqgen v2 (R 729) lose to v10 on SDII / R95p, SSP5-8.5? Per cell: 86-y mean error and
late-minus-early (2071-2100 minus 2015-2044) trend error, in units of the truth's interannual sd. Per AR6 region
(cells equal within region): mean signed error of each, and the squared-error difference v2 - v10. Also by
quintile of the cell's wet-day frequency (driest first)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AR6 = ["GIC", "NWN", "NEN", "WNA", "CNA", "ENA", "NCA", "SCA", "CAR", "NWS", "NSA", "NES", "SAM", "SWS", "SES", "SSA",
       "NEU", "WCE", "EEU", "MED", "SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "RAR", "WSB", "ESB", "RFE",
       "WCA", "ECA", "TIB", "EAS", "ARP", "SAS", "SEA", "NAU", "CAU", "EAU", "SAU", "NZ", "EAN", "WAN"]
f = "ssp585"
V2 = ROOT / "outputs/seqgen/runs/seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0"
V10 = ROOT / ("outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3"
              "_pen10_n729_gmtsm21_cal364_s0")
cells = np.load(ROOT / "outputs/tformer/cache/cells.npz")
li, region = cells["land_idx"], cells["region"].astype(int)
truth = np.load(ROOT / f"outputs/roggi/full_loso/truth_{f}_stride4.npz")
p2, p10 = np.load(V2 / f / f"pred_{f}.npz"), np.load(V10 / f / f"pred_{f}.npz")
cnt = np.load(ROOT / "experiments/seqgen/analysis/counts.npz")[f"c_{f}"].sum(1)
wf = ((cnt[:, 1] + cnt[:, 3]) / np.maximum(cnt[:, 0] + cnt[:, 2], 1)).mean(0)
out = {}
for k in ("SDII", "R95p", "R10mm"):
    y = np.asarray(truth[k], float)[:, li]
    sd = y.std(0) + 1e-9
    res = {}
    for nm, p in (("v2", p2), ("v10", p10)):
        e = np.asarray(p[k], float)[:, li] - y
        res[nm] = (e.mean(0) / sd, ((e[-30:].mean(0) - e[:30].mean(0)) / sd))
    ok = np.isfinite(res["v2"][0]) & np.isfinite(res["v10"][0])
    d_sq = (res["v2"][0] ** 2 - res["v10"][0] ** 2)        # bias-squared difference per cell (sd^2 units)
    d_tr = (res["v2"][1] ** 2 - res["v10"][1] ** 2) / 4    # trend part, rough weight
    rows = []
    for r in np.unique(region):
        m = ok & (region == r)
        rows.append((AR6[r], float(res["v2"][0][m].mean()), float(res["v10"][0][m].mean()),
                     float(res["v2"][1][m].mean()), float(res["v10"][1][m].mean()), float((d_sq + d_tr)[m].mean())))
    rows.sort(key=lambda t: -t[5])
    q = np.quantile(wf[ok], [0.2, 0.4, 0.6, 0.8])
    qi = np.searchsorted(q, wf)
    quint = [(int(i), float(res["v2"][0][ok & (qi == i)].mean()), float(res["v10"][0][ok & (qi == i)].mean()),
              float(res["v2"][1][ok & (qi == i)].mean()), float(res["v10"][1][ok & (qi == i)].mean())) for i in range(5)]
    out[k] = {"global_mean_bias_v2_v10": [float(res["v2"][0][ok].mean()), float(res["v10"][0][ok].mean())],
              "global_mean_trend_err_v2_v10": [float(res["v2"][1][ok].mean()), float(res["v10"][1][ok].mean())],
              "corr_bias_v2_v10": float(np.corrcoef(res["v2"][0][ok], res["v10"][0][ok])[0, 1]),
              "worst_regions(name,bias v2,bias v10,trend v2,trend v10,excess)": [tuple(round(x, 3) if isinstance(x, float) else x for x in t) for t in rows[:8]],
              "best_regions": [tuple(round(x, 3) if isinstance(x, float) else x for x in t) for t in rows[-4:]],
              "wetfreq_quintiles(i,bias v2,bias v10,trend v2,trend v10)": [tuple(round(x, 3) if isinstance(x, float) else x for x in t) for t in quint]}
print(json.dumps(out, indent=1))
(ROOT / "experiments/seqgen/analysis/biasmap_ssp585.json").write_text(json.dumps(out, indent=1))
