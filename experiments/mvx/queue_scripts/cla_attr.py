"""Does the per-cell cloud mean error explain hybv2's per-cell index-climatology shift vs combo2?
R^2 of regressing (hybv2 - combo2) climatology per cell on the 4 seasonal biases of the relevant slot (+ shuffled control)."""
import sys, numpy as np
D = "outputs/smoke_runs/mvx_diag/"
h = np.load(D + "mvx_hyb_llp_qse_xq_pqsnk90i_stat_fw15_mc3_oyd05_txd_ptl_clt_cy4_n100_cal364_s0/ssp126_stride8/pred_land_subset.npz")
c = np.load(D + "mvx_reg_llp_qse_pqsnk90i_stat_mc3_oyd05_txd_ptl_n100_cal364_s0/ssp126_stride8/pred_land_subset.npz")
b = np.load(sys.argv[1])
bias = b["bias"]                                    # (NS, NV, n)
assert np.array_equal(h["idx"], c["idx"])
rng = np.random.default_rng(0)
def r2(X, y):
    X = np.c_[np.ones(len(y)), X]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
for k, slot in (("SU", 1), ("ID", 1), ("TXx", 1), ("WSDI", 1), ("FD", 2), ("TR", 2), ("TNn", 2), ("CSDI", 2)):
    dy = (h[k] - c[k]).mean(0)
    X = np.c_[bias[:, slot].T, bias[:, 0].T]          # slot's 4 seasons + tas's 4 seasons
    sh = np.mean([r2(X[rng.permutation(len(dy))], dy) for _ in range(20)])
    print(f"{k:5s} sd(hyb-combo2 clim) {dy.std():.3f} mean {dy.mean():+.3f} | R2 on cloud bias {r2(X, dy):.3f} (shuffled {sh:.3f})"
          f" | corr with annual slot bias {np.corrcoef(bias[:, slot].mean(0), dy)[0, 1]:+.2f}")
