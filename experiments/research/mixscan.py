"""Constant-share realization mixture of two pipelines (ruling 757704): index mean of the mixture = s*A + (1-s)*B exactly
(indices are per realization, then an unweighted mean over all realizations). Analysis only on saved LOSO index maps."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/home/babi/projects/ClimX-2026")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import full_loso as FL, run_tformer as RT
from climx.indices import INDEX_ORDER
PR = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
A = ROOT / "outputs/idxfit/runs/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0"
B = ROOT / "outputs/seqgen/runs/seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0"
cols = np.arange(0, 288, 4)
hard = np.zeros(RT.MFN_CELLS, bool)
hard[json.loads((ROOT / "experiments/roggi/hard_cells_full_stride4.json").read_text())["cells_flat"]] = True
S = np.round(np.arange(0, 1.0001, 0.1), 2)
res = {}
for f in ("ssp126", "ssp370", "ssp585"):
    truth = dict(np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz"))
    a, b = np.load(A / f / f"pred_{f}.npz"), np.load(B / f / f"pred_{f}.npz")
    res[f] = {}
    for mode in ("all", "prOnly"):          # prOnly: mixture of v13 with hybrid (v13 T + blk3sd P)
        rows = []
        for s in S:
            p = {k: (s * a[k] + (1 - s) * b[k]) if (mode == "all" or k in PR) else a[k] for k in INDEX_ORDER}
            sc, _ = FL.score(p, truth, cols, hard)
            rows.append(sc["score"])
        res[f][mode] = rows
        print(f, mode, " ".join(f"{s:.1f}:{v:.5f}" for s, v in zip(S, rows)), flush=True)
for mode in ("all", "prOnly"):
    loo = []
    for f in res:
        others = [g for g in res if g != f]
        k = int(np.argmax(np.mean([res[g][mode] for g in others], 0)))
        loo.append((f, S[k], res[f][mode][k], res[f][mode][-1]))
    print(mode, "LOO-chosen share (s=v13 share):", [(f, s, round(v - v13, 6)) for f, s, v, v13 in loo],
          "mean gain", round(np.mean([v - v13 for _, _, v, v13 in loo]), 6))
json.dump({"S": S.tolist(), "res": res}, open("/tmp/claude-1000/s/462485433618/scratchpad/mixscan.json", "w"))
