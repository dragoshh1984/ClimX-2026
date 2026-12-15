"""ANALYSIS ONLY (rule 1: never submission values). Per-cell index-on-GMT LOSO ceiling: fit each index per cell as
a quadratic in the TRUE 21-y smoothed GMT over the two training SSPs (2015-2100), predict the held-out SSP, score per
index with the full-res stride-4 metric, compare with the combined arm per index. Shows which indices our daily fields
lose relative to a forced-mean-only predictor (it has zero interannual variability, so it is not a ceiling where
year-to-year skill matters)."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import full_loso as FL
import run_roggi as R
from climx.indices import INDEX_ORDER

P = R.prepare(Path("data/lite"))
SSPS = ("ssp126", "ssp370", "ssp585")
truth = {s: dict(np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz")) for s in SSPS}
g = {s: np.asarray(P["gsm"][s], np.float64)[-86:] for s in SSPS}
cols = np.arange(0, 288, 4)
hard = np.zeros(truth["ssp126"]["FD"].shape[1], bool)
hard[json.loads(Path("experiments/roggi/hard_cells_full_stride4.json").read_text())["cells_flat"]] = True
ARM = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/score_{}.json"
res = {}
for f in SSPS:
    tr = [s for s in SSPS if s != f]
    X = np.concatenate([np.stack([np.ones(86), g[s], g[s] ** 2], 1) for s in tr])
    Xf = np.stack([np.ones(86), g[f], g[f] ** 2], 1)
    pred = {}
    for k in INDEX_ORDER:
        Y = np.concatenate([truth[s][k] for s in tr]).astype(np.float64)
        Y = np.nan_to_num(Y, nan=np.nanmean(Y) if np.isfinite(Y).any() else 0.0)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        pred[k] = (Xf @ coef).astype(np.float32)
    sc, _ = FL.score(pred, truth[f], cols, hard)
    arm = json.load(open(ARM.format("ampscm" if f == "ssp370" else "ampscmx", f, f)))
    res[f] = {"ceiling": sc["score"], "arm": arm["score"],
              "per_index": {k: (round(sc["per_index"][k], 4), round(arm["per_index"][k], 4)) for k in INDEX_ORDER}}
    print(f, f"ceiling {sc['score']:.4f} arm {arm['score']:.4f}", flush=True)
    print("  " + " ".join(f"{k} {c:+.3f}/{a:+.3f}" for k, (c, a) in res[f]["per_index"].items()), flush=True)
Path("experiments/tformer/analysis/idx_ceiling.json").write_text(json.dumps(res, indent=1))
