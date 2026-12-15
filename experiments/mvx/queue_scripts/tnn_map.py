# Diagnostic only: where does mvx's TNn climatology error sit, vs gmtsm21, on the stride-8 SSP1-2.6 subset.
import sys
import numpy as np
sys.path.insert(0, "scripts")
import distemu_diag as DD  # noqa: E402
RUN = "outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_stat_mc3_oyd05_txd_tcpln_ptl_n100_cal364_s0/ssp126_stride8"
c = np.load("outputs/tformer/cache/cells.npz")
land_idx, lat = c["land_idx"], c["lat"]
truth = np.load("outputs/roggi/full_loso/truth_ssp126_stride4.npz")["TNn"].astype(float)
ref = np.load(f"outputs/tformer/runs/{DD.REF}/ssp126/pred_ssp126.npz")["TNn"].astype(float)
z = np.load(f"{RUN}/pred_land_subset.npz")
cols = z["idx"]; flat = land_idx[cols]; la = lat[cols]
t, p, r = truth[:, flat], z["TNn"].astype(float), ref[:, flat]
em, er = (p - t).mean(0), (r - t).mean(0)                     # per-cell climatology error (K)
tsd = t.std(0)
print(f"cells {len(cols)}  mvx clim err mean {em.mean():+.2f} sd {em.std():.2f} | gmtsm21 mean {er.mean():+.2f} sd {er.std():.2f} (K)")
print(f"corr(mvx err, gmtsm21 err) {np.corrcoef(em, er)[0, 1]:.2f}")
bands = [(-90, -30), (-30, 0), (0, 30), (30, 50), (50, 65), (65, 90)]
print("lat band     n   mvx mean  |mvx| med   ref mean  |ref| med   truth TNn mean  interann sd")
for a, b in bands:
    m = (la >= a) & (la < b)
    if m.sum():
        print(f"{a:4d}..{b:3d} {m.sum():4d}   {em[m].mean():+7.2f}   {np.median(abs(em[m])):7.2f}   {er[m].mean():+7.2f}   "
              f"{np.median(abs(er[m])):7.2f}   {t[:, m].mean():9.1f}   {np.median(tsd[m]):7.2f}")
mt = t.mean(0); q = np.quantile(mt, [.2, .4, .6, .8]); b = np.searchsorted(q, mt)
print("by quintile of truth TNn climatology (coldest first): mvx mean err / gmtsm21 mean err")
print("  " + "  ".join(f"q{k}: {em[b == k].mean():+.2f}/{er[b == k].mean():+.2f}" for k in range(5)))
nh = la >= 30
for lab, ys in (("2015-2039", slice(0, 25)), ("2040-2074", slice(25, 61)), ("2075-2100", slice(61, 86))):
    print(f"NH>=30 {lab}: mvx err {(p - t)[ys][:, nh].mean():+.2f}  gmtsm21 err {(r - t)[ys][:, nh].mean():+.2f} K")
