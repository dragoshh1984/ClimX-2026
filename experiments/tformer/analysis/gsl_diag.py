"""ANALYSIS ONLY (2026-12-05): why is GSL fold-commonly too short? Dump cells (stride 8, 16 realizations, gmtsm21 arm),
truth from the cached daily tas. Per fold: GSL / start day / end day bias (sim mean over realizations - truth), standardized
by the truth's interannual sd; tas bias and day-to-day lag-1 autocorrelation in spring (Mar-May) and autumn (Sep-Nov);
how much of the GSL bias is Jensen (mean of GSL over realizations vs GSL of a typical realization) is not separable here,
so we also compute GSL from the truth's own 3 runs as a reference for the realization spread."""
import sys, glob
import numpy as np
sys.path.insert(0, "src")
from climx.indices import _first_run_start
from climx.members import MONTH_OF_DOY

def start_end(tc):                          # tc (365, C) in degC -> start, end (C,), GSL
    mid = 181
    s = _first_run_start(tc > 5, 0); e = _first_run_start(tc < 5, mid)
    e = np.where(e < 0, tc.shape[0], e)
    ok = (s >= 0) & (s < mid)
    return np.where(ok, s, np.nan), np.where(ok, e, np.nan), np.where(ok, np.maximum(e - s, 0), 0.0)

def lag1(a):                                # a (Y, D, C) anomalies -> (C,)
    x0, x1 = a[:, :-1].reshape(-1, a.shape[-1]), a[:, 1:].reshape(-1, a.shape[-1])
    return (x0 * x1).mean(0) / np.sqrt((x0 ** 2).mean(0) * (x1 ** 2).mean(0))

SPR, AUT = np.isin(MONTH_OF_DOY, [2, 3, 4]), np.isin(MONTH_OF_DOY, [8, 9, 10])
for f in ("ssp126", "ssp370", "ssp585"):
    files = sorted(glob.glob(f"outputs/smoke_runs/qshift_dump/gmtsm21_{f}_on_{f}_step8_k16/daily_dump_c*.npz"))
    cl = np.concatenate([np.load(p)["cols"] for p in files])
    sim = np.concatenate([np.load(p)["tas"] for p in files], -1).astype(np.float64) - 273.15   # (86,365,R,C)
    tru = np.load(f"outputs/tformer/cache/daily_{f}_tas.npy", mmap_mode="r")[:, :, cl].astype(np.float64) - 273.15
    Y, D, R, C = sim.shape
    T = [np.stack(v) for v in zip(*[start_end(tru[y]) for y in range(Y)])]                       # each (Y, C)
    S = [np.stack([np.stack(v) for v in zip(*[start_end(sim[y, :, r]) for y in range(Y)])]) for r in range(R)]
    S = [np.stack([s[i] for s in S]) for i in range(3)]                                             # each (R, Y, C)
    gsl_t, gsl_s = T[2], S[2].mean(0)
    sd = gsl_t.std(0); m = sd > 1e-6
    print(f"== {f}: {m.sum()} cells with variable GSL")
    b = (gsl_s - gsl_t).mean(0)
    print(f"  GSL bias (days): mean {b[m].mean():+.2f}  standardized {np.mean(b[m] / sd[m]):+.3f}  "
          f"| realization sd {S[2].std(0)[:, m].mean():.1f} vs truth interannual sd {sd[m].mean():.1f}")
    for i, n in ((0, "start"), (1, "end")):
        bt = np.nanmean(S[i], 0) - T[i]
        print(f"  {n:5s} bias (days, sim - truth): mean {np.nanmean(bt[:, m]):+.2f} | median over cells "
              f"{np.nanmedian(np.nanmean(bt[:, m], 0)):+.2f} | share of cells late {np.mean(np.nanmean(bt[:, m], 0) > 0):.2f}")
    # how often a season is missing (0 GSL) in sim vs truth
    print(f"  years with no season: truth {np.mean(gsl_t[:, m] == 0):.3f}  sim {np.mean(S[2][:, :, m] == 0):.3f}  "
          f"| season never ends (GSL to Dec 31): truth {np.mean(T[1][:, m] == D):.3f}  sim {np.mean(S[1][:, :, m] == D):.3f}")
    for name, sel in (("spring", SPR), ("autumn", AUT)):
        tb = (sim[:, sel].mean((0, 1, 2)) - tru[:, sel].mean((0, 1)))
        def anom(x): return x - x.mean(1, keepdims=True)
        l_t = lag1(anom(tru[:, sel])); l_s = np.mean([lag1(anom(sim[:, sel, r])) for r in range(R)], 0)
        sd_t = anom(tru[:, sel]).std((0, 1)); sd_s = np.mean([anom(sim[:, sel, r]).std((0, 1)) for r in range(R)], 0)
        print(f"  {name}: tas bias {tb[m].mean():+.3f} K | lag-1 autocorr sim {l_s[m].mean():.3f} vs truth {l_t[m].mean():.3f} "
              f"| day-to-day sd sim {sd_s[m].mean():.2f} vs truth {sd_t[m].mean():.2f} K", flush=True)
