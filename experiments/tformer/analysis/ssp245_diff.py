"""ANALYSIS ONLY (explains, never selects — rule 6) — where do our SSP2-4.5 submission files differ?
For a pair A -> B of built submission dirs (16 band npz files, 86 y x 55296 cells per index): per index, the land
mean change B − A per period, and the per-cell RMS change relative to the per-cell interannual sd of A ("how much of a
year-to-year swing the change is"), plus the same per AR6 region (top movers). LB values are quoted for context only."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from climx import metric_full as M
from climx.indices import INDEX_ORDER

ROOT = Path("outputs/tformer/submit")
P = {"0-2015-44": slice(0, 30), "1-2045-74": slice(30, 60), "2-2075-2100": slice(60, 86)}

def load(name: str) -> dict[str, np.ndarray]:
    bands = [np.load(ROOT / name / f"band_{b:02d}.npz") for b in range(16)]
    return {k: np.concatenate([z[k] for z in bands], axis=1).astype(np.float64) for k in INDEX_ORDER}

def compare(a: str, b: str) -> dict:
    A, B = load(a), load(b)
    mask = M.MASK.ravel()
    land = mask >= 0
    w = np.repeat(np.cos(np.deg2rad(M.LATS)), M.NLON)
    out = {}
    for k in INDEX_ORDER:
        d = B[k] - A[k]
        sd = A[k].std(0)
        ok = land & (sd > 1e-6) & np.isfinite(d).all(0)
        rel = np.sqrt((d[:, ok] ** 2).mean(0)) / sd[ok]
        per = {p: float((d[s][:, ok].mean(0) * w[ok]).sum() / w[ok].sum()) for p, s in P.items()}
        reg = {}
        for rc in np.unique(mask[ok]):
            m = mask[ok] == rc
            reg[int(rc)] = float(np.median(rel[m]))
        top = sorted(reg.items(), key=lambda x: -x[1])[:5]
        out[k] = {"mean_change_by_period": per, "median_rel_rms": float(np.median(rel)),
                  "top_regions_rel_rms": top}
    return out

if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    res = compare(a, b)
    print(f"{a}\n  -> {b}")
    print(f"{'index':7s} {'2015-44':>9s} {'2045-74':>9s} {'2075-00':>9s}  rel-RMS  top AR6 regions (median rel-RMS)")
    for k, r in res.items():
        p = r["mean_change_by_period"]
        print(f"{k:7s} " + " ".join(f"{v:+9.3f}" for v in p.values()) + f"  {r['median_rel_rms']:.3f}   "
              + " ".join(f"{rc}:{v:.2f}" for rc, v in r["top_regions_rel_rms"]))
    out = Path("experiments/tformer/analysis/ssp245_diff")
    out.mkdir(exist_ok=True)
    (out / f"{a[:60]}__TO__{b[:60]}.json").write_text(json.dumps({"a": a, "b": b, "res": res}, indent=1))
