"""ANALYSIS ONLY — F2 `_lsb` gate: does the per-cell error TREND (late − early error) of threshold indices depend
on the cell's cold/warm state in a way that repeats on all three folds? Bin by the cell's 2015-44 truth FD level
(cold) and TR level (warm); controls: cell shuffle and spatial-block (10x10 stride-4 cells) shuffle."""
import numpy as np
land = np.load("outputs/tformer/cache/cells.npz")
L, I, J = land["land_idx"], land["i_lat"], land["j_lon"]
R = "outputs/tformer/runs/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_{}_cal364_s0/{}/pred_{}.npz"
rng = np.random.default_rng(0)
blk = (I // 10) * 1000 + (J // 10)
for idx, state, edges in (("FD", "FD", [0, 5, 30, 90, 180, 366]), ("TNn", "FD", [0, 5, 30, 90, 180, 366]),
                          ("TR", "TR", [0, 1, 10, 60, 150, 366]), ("SU", "TR", [0, 1, 10, 60, 150, 366])):
    print(f"{idx} binned by early {state}  bins {edges}")
    for s, arm in (("ssp126", "ampscmx"), ("ssp370", "ampscm"), ("ssp585", "ampscmx")):
        t, p = np.load(f"outputs/roggi/full_loso/truth_{s}_stride4.npz"), np.load(R.format(arm, s, s))
        e = (p[idx] - t[idx])[:, L]
        tr = e[56:].mean(0) - e[:30].mean(0)
        st = t[state][:30, L].mean(0)
        b = np.digitize(st, edges[1:-1])
        def binned(x):
            return np.array([np.nanmean(x[b == k]) if (b == k).sum() > 20 else np.nan for k in range(len(edges) - 1)])
        real = binned(tr)
        cs = np.std([binned(rng.permutation(tr)) for _ in range(50)], 0)
        ub = np.unique(blk); bs = []
        for _ in range(50):
            perm = dict(zip(ub, rng.permutation(ub)))
            src = {k: np.where(blk == k)[0] for k in ub}
            sh = np.empty_like(tr)
            for k in ub:   # move whole blocks: give block k the values of block perm[k] (resampled to size)
                v = tr[src[perm[k]]]; sh[src[k]] = rng.choice(v, len(src[k]))
            bs.append(binned(sh))
        bsd = np.nanstd(bs, 0)
        print(f"  {s}: " + " ".join(f"{r:+.2f}" for r in real) + "  | cell-shuffle sd " + " ".join(f"{x:.2f}" for x in cs)
              + "  | block-shuffle sd " + " ".join(f"{x:.2f}" for x in bsd), flush=True)
