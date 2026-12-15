"""ANALYSIS ONLY — are the arm's realizations independent? Per cell, correlation ACROSS realizations of the annual
wet-day count and annual max daily pr (detrended by the 21-y running mean). Independent realizations -> ~0; shared
donor years -> > 0, which averaging over realizations cannot remove."""
import numpy as np
from pathlib import Path
for s in ("ssp126", "ssp370"):
    d = Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{s}_on_{s}_step8_k16")
    z = np.load(sorted(d.glob("daily_dump_c*.npz"))[0])
    pr = z["pr"][:, :, :, :200].astype(np.float64)                    # (86, 365, 16, 200 cells)
    for name, x in (("wet days", (pr >= 1.0).sum(1)), ("max daily pr", pr.max(1)), ("tasmax annual max", z["tasmax"][:, :, :, :200].max(1))):
        x = x - x.mean(0, keepdims=True)
        k = np.ones(21) / 21
        sm = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 10, mode="edge"), k, "valid"), 0, x)
        r = x - sm                                                      # (86, 16, C) year-to-year part
        rs = []
        for c in range(r.shape[-1]):
            cm = np.corrcoef(r[:, :, c].T); iu = np.triu_indices(16, 1); rs.append(np.nanmean(cm[iu]))
        print(f"{s} {name:18s} mean cross-realization corr of year-to-year anomalies: {np.nanmean(rs):+.3f}", flush=True)
