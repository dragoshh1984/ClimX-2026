# Diagnostic only: interannual sd of seasonal means (quadratic-detrended per cell) sim vs truth, ssp370 recon dumps.
import numpy as np, glob, sys
D = "outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_stat_mc3_oyd05_txd_{}_ptl_n20_cal364_s0/ssp126_on_ssp370_stride8"
runs = {"tcpl (no tilt)": "tcpl", "tcpl+ty v1": "tcpl_ty", "tcpln+ty2": "tcpln_ty2"}
SEAS = {"DJF": np.r_[0:59, 334:365], "MAM": np.r_[59:151], "JJA": np.r_[151:243], "SON": np.r_[243:334], "ANN": np.r_[0:365]}
yr = np.arange(86.); X = np.stack([np.ones(86), yr, yr ** 2], 1); R = np.eye(86) - X @ np.linalg.pinv(X)
def iav(a):  # a: (86, 365, C) -> {season: (C,) sd of detrended seasonal mean}
    return {s: (R @ a[:, d].mean(1)).std(0) for s, d in SEAS.items()}
truth = {v: np.load(f"outputs/tformer/cache/daily_ssp370_{v}.npy", mmap_mode="r") for v in ["tas", "tasmax", "tasmin"]}
first = True
for lab, tag in runs.items():
    files = sorted(glob.glob(D.format(tag) + "/daily_dump_c*.npz"))
    if first:
        cols = np.concatenate([np.load(f)["cols"] for f in files]); print("cells", len(cols), "max col", cols.max())
        T = {v: iav(np.asarray(truth[v][:, :, cols], np.float64)) for v in truth}; first = False
    out = {}
    for v in ["tas", "tasmax", "tasmin"]:
        sims = [np.concatenate([np.load(f)[v][:, :, r] for f in files], -1).astype(np.float64) for r in range(2)]
        I = [iav(x) for x in sims]
        out[v] = {s: np.median(0.5 * (I[0][s] + I[1][s]) / T[v][s]) for s in SEAS}
    print(f"\n{lab}: median over cells of sim/truth interannual sd of seasonal means")
    for v, d in out.items(): print(f"  {v:7s} " + "  ".join(f"{s} {x:.2f}" for s, x in d.items()))
