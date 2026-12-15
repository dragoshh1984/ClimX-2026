"""CDD (and CWD) bias diagnosis: sign, place, and growth with forcing.

For each run and held-out fold (stride-4 land cells, AR6 regions equal-weighted):
  - signed bias pred - truth over 2015-2100, in days and in units of the truth's interannual sd;
  - the same per 30-y window (2015-44 / 2043-72 / 2071-2100) -> does it grow with GMT?
  - per region: signed bias vs the truth's climatological CDD (dry subtropics have long CDD, monsoon / wet regions short);
  - the cell-level correlation of the late-minus-early bias change with the truth's late-minus-early CDD change.
Usage: uv run python experiments/seqgen/analysis/cdddiag.py --fold ssp370 <run dir> [...] [--out file.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AR6 = ["GIC", "NWN", "NEN", "WNA", "CNA", "ENA", "NCA", "SCA", "CAR", "NWS", "NSA", "NES", "SAM", "SWS", "SES", "SSA",
       "NEU", "WCE", "EEU", "MED", "SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "RAR", "WSB", "ESB", "RFE",
       "WCA", "ECA", "TIB", "EAS", "ARP", "SAS", "SEA", "NAU", "CAU", "EAU", "SAU", "NZ", "EAN", "WAN"]
WIN = {"2015-44": slice(0, 30), "2043-72": slice(28, 58), "2071-2100": slice(56, 86)}


def region_mean(x: np.ndarray, region: np.ndarray) -> float:
    return float(np.mean([x[region == r].mean() for r in np.unique(region)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--index", default="CDD")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    cells = np.load(ROOT / "outputs/tformer/cache/cells.npz")
    li, region = cells["land_idx"], cells["region"].astype(int)
    k, f = a.index, a.fold
    y = np.asarray(np.load(ROOT / f"outputs/roggi/full_loso/truth_{f}_stride4.npz")[k], float)[:, li]
    ok = np.isfinite(y).all(0)
    sd = y.std(0) + 1e-6
    clim = y.mean(0)
    dy = y[56:].mean(0) - y[:30].mean(0)
    # dry-climate classes by the truth's own climatological index (terciles over cells)
    q1, q2 = np.quantile(clim[ok], [1 / 3, 2 / 3])
    cls = {"short (wet/monsoon)": clim <= q1, "mid": (clim > q1) & (clim <= q2), "long (dry)": clim > q2}
    res = {"fold": f, "index": k, "truth_region_mean": region_mean(clim[ok], region[ok]),
           "truth_late_minus_early": region_mean(dy[ok], region[ok]), "tercile_edges": [float(q1), float(q2)], "runs": {}}
    for r in a.runs:
        p = np.asarray(np.load(r / f / f"pred_{f}.npz")[k], float)[:, li]
        m = ok & np.isfinite(p).all(0)
        e = p - y
        row = {"bias_days": region_mean(e.mean(0)[m], region[m]),
               "bias_sd": region_mean((e.mean(0) / sd)[m], region[m]),
               "bias_days_by_window": {w: region_mean(e[s].mean(0)[m], region[m]) for w, s in WIN.items()},
               "bias_sd_by_window": {w: region_mean((e[s].mean(0) / sd)[m], region[m]) for w, s in WIN.items()},
               "pred_late_minus_early": region_mean((p[56:].mean(0) - p[:30].mean(0))[m], region[m]),
               "bias_sd_by_class": {c: float((e.mean(0) / sd)[m & msk].mean()) for c, msk in cls.items()},
               "bias_sd_by_class_late_minus_early": {
                   c: float(((e[56:].mean(0) - e[:30].mean(0)) / sd)[m & msk].mean()) for c, msk in cls.items()}}
        de = e[56:].mean(0) - e[:30].mean(0)
        row["corr_bias_change_vs_truth_change"] = float(np.corrcoef(de[m], dy[m])[0, 1])
        reg = []
        for g in np.unique(region[m]):
            mm = m & (region == g)
            reg.append((AR6[g], round(float(clim[mm].mean()), 1), round(float((e.mean(0) / sd)[mm].mean()), 3),
                        round(float(((e[56:].mean(0) - e[:30].mean(0)) / sd)[mm].mean()), 3)))
        reg.sort(key=lambda t: t[2])
        row["regions_most_negative(name,truth clim,bias sd,bias change sd)"] = reg[:8]
        row["regions_most_positive"] = reg[-6:]
        cl = np.array([t[1] for t in reg]); bs = np.array([t[2] for t in reg])
        row["corr_region_bias_vs_truth_clim"] = float(np.corrcoef(cl, bs)[0, 1])
        res["runs"][r.name] = row
        print(f"{f} {k} {r.name[:70]}\n  bias {row['bias_days']:+.2f} d ({row['bias_sd']:+.3f} sd); by window (sd) "
              + " ".join(f"{w} {v:+.3f}" for w, v in row["bias_sd_by_window"].items())
              + f"\n  late-early: truth {res['truth_late_minus_early']:+.2f} d, pred {row['pred_late_minus_early']:+.2f} d;"
              f" corr(bias change, truth change) {row['corr_bias_change_vs_truth_change']:+.2f}"
              f"\n  by truth-clim tercile (bias sd | late-early bias change sd): "
              + " ".join(f"{c} {row['bias_sd_by_class'][c]:+.3f}|{row['bias_sd_by_class_late_minus_early'][c]:+.3f}"
                         for c in cls)
              + f"\n  corr(region bias, truth clim) {row['corr_region_bias_vs_truth_clim']:+.2f}; most negative "
              + ", ".join(f"{t[0]}({t[1]}d {t[2]:+.2f}/{t[3]:+.2f})" for t in reg[:6])
              + "; most positive " + ", ".join(f"{t[0]}({t[1]}d {t[2]:+.2f}/{t[3]:+.2f})" for t in reg[-4:]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
