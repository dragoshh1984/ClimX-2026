"""ANALYSIS ONLY: daily-field gates on qshift (gmtsm21) dumps from scripts/qshift_dump.py, sim vs truth
(outputs/tformer/cache daily_<ssp>_*.npy, same cells). Adapted from the mvx gate scripts (wet_temp, api_gate, zero_pin).

  wet    per cell x season (DJF, JJA): wet (pr >= 1 mm) minus dry mean of tas anomaly (vs the cell's mean over all
         days of that season), tasmax - tas, tas - tasmin; medians over cells, sim vs truth, and corr over cells
  api    slope of dry-day tasmax anomaly on the standardized antecedent precipitation index API_t = sum_i k^i pr_{t-i}
         (k = 0.95), JJA and DJF, per cell; medians and corr
  zero   near-freezing cells (> 10 % of the dumped years' days with |tasmax| < 3 °C in truth): tasmax density in ±4 °C
         (sim vs truth) and peak location; per-cell DJF share of days below 0 °C (tasmax, tasmin), sim - truth
  offset per-cell, per-var (tas/tasmax/tasmin), per-season: time-mean daily offset sim - truth on the held-out dump
         vs the in-sample (training-SSP recon) dump(s): corr over cells, within-10°-lat-band permutation control;
         share of held-out offset^2 left after subtracting w * recon offset (w = 0.5, 1); also the FD/ID-type share
         errors (DJF share below 0 °C) held-out vs recon
  warm   does the per-cell offset depend on warming: per cell, regress the yearly offset (sim - truth, annual mean of
         tas / tasmax / tasmin) on the cell's forced-warming proxy (21-y running mean of the sim's annual-mean tas);
         median slope and the share of cells with |t| > 2

Usage: uv run python scripts/qshift_daily_gates.py --heldout DUMPDIR [--recon DUMPDIR,...] [--what wet,api,zero,offset,warm]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

CACHE = Path("outputs/tformer/cache")
VARS = ("tas", "tasmax", "tasmin", "pr")
MO = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
SEASONS = {"DJF": [11, 0, 1], "JJA": [5, 6, 7]}
T0C = 273.15


def load_dump(d: str) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    fs = sorted(glob.glob(f"{d}/daily_dump_c*.npz"))
    if not fs:
        raise FileNotFoundError(f"no daily_dump_c*.npz in {d}")
    cols = np.concatenate([np.load(f)["cols"] for f in fs])
    sim = {v: np.concatenate([np.load(f)[v] for f in fs], -1) for v in VARS}      # (Y, 365, K, c)
    meta = json.loads((Path(d) / "meta.json").read_text())
    return sim, cols, meta


def load_truth(target: str, cols: np.ndarray) -> dict[str, np.ndarray]:
    return {v: np.asarray(np.load(CACHE / f"daily_{target}_{v}.npy", mmap_mode="r")[:, :, cols], np.float32)[:, :, None]
            for v in VARS}


def band_perm(lat: np.ndarray, rng: np.random.Generator, width: float = 10.0) -> np.ndarray:
    perm = np.arange(len(lat))
    band = np.floor((lat + 90) / width).astype(int)
    for b in np.unique(band):
        idx = np.where(band == b)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def wet_stats(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tas, tx, tn, pr = (d[v] for v in VARS)
    out = {}
    for s, ms in SEASONS.items():
        sel = np.isin(MO, ms)
        w = pr[:, sel] >= 1.0
        ts = tas[:, sel]
        clim = ts.mean(axis=(0, 1, 2), keepdims=True, dtype=np.float64)
        for name, x in (("tas", ts - clim), ("up", (tx - tas)[:, sel]), ("dn", (tas - tn)[:, sel])):
            dw = np.where(w, x, np.nan)
            dd = np.where(~w, x, np.nan)
            with np.errstate(all="ignore"):
                out[f"{s}_{name}"] = np.nanmean(dw, (0, 1, 2), dtype=np.float64) - np.nanmean(dd, (0, 1, 2), dtype=np.float64)
    return out


def api_slopes(d: dict[str, np.ndarray], k: float = 0.95) -> dict[str, np.ndarray]:
    tx, pr = d["tasmax"].astype(np.float64), d["pr"].astype(np.float64)
    Y = tx.shape[0]
    txf, prf = tx.reshape(Y * 365, *tx.shape[2:]), pr.reshape(Y * 365, *pr.shape[2:])
    api = np.zeros_like(prf)
    for t in range(1, len(prf)):
        api[t] = k * api[t - 1] + k * prf[t - 1]
    mof = np.tile(MO, Y)
    out = {}
    for s, ms in SEASONS.items():
        sel = np.isin(mof, ms) & (np.arange(len(prf)) > 60)
        dry = prf[sel] < 1.0
        x, y = api[sel], txf[sel]
        x = (x - x.mean(0)) / (x.std(0) + 1e-9)
        y = y - y.mean(0)
        x, y = np.where(dry, x, np.nan), np.where(dry, y, np.nan)
        with np.errstate(all="ignore"):
            out[s] = np.nanmean(x * y, (0, 1)) / np.nanmean(x * x, (0, 1))
    return out


def djf_below0(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    sel = np.isin(MO, SEASONS["DJF"])
    return {v: (d[v][:, sel] < T0C).mean(axis=(0, 1, 2), dtype=np.float64) for v in ("tasmax", "tasmin")}


def offsets(sim: dict[str, np.ndarray], tru: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """(var, season or 'ann') -> per-cell time-mean offset sim - truth (K)."""
    out = {}
    for v in ("tas", "tasmax", "tasmin"):
        out[f"{v}_ann"] = sim[v].mean(axis=(0, 1, 2), dtype=np.float64) - tru[v].mean(axis=(0, 1, 2), dtype=np.float64)
        for s, ms in SEASONS.items():
            sel = np.isin(MO, ms)
            out[f"{v}_{s}"] = (sim[v][:, sel].mean(axis=(0, 1, 2), dtype=np.float64)
                               - tru[v][:, sel].mean(axis=(0, 1, 2), dtype=np.float64))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--recon", default="")
    ap.add_argument("--what", default="wet,api,zero,offset,warm")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    what = args.what.split(",")
    rng = np.random.default_rng(0)
    sim, cols, meta = load_dump(args.heldout)
    tru = load_truth(meta["target"], cols)
    Y = min(sim["tas"].shape[0], tru["tas"].shape[0])
    sim, tru = {v: a[:Y] for v, a in sim.items()}, {v: a[:Y] for v, a in tru.items()}
    lat = np.load(CACHE / "cells.npz")["lat"][cols]
    res: dict = {"heldout": args.heldout, "target": meta["target"], "n_cells": int(len(cols)),
                 "n_real": int(sim["tas"].shape[2])}
    print(f"held-out dump {args.heldout}: {len(cols)} cells, K={sim['tas'].shape[2]}, years {Y}")
    if "wet" in what:
        a, b = wet_stats(tru), wet_stats(sim)
        res["wet"] = {k: {"truth_median": float(np.nanmedian(a[k])), "sim_median": float(np.nanmedian(b[k])),
                          "corr": corr(a[k], b[k])} for k in a}
        print("wet-minus-dry (K):", json.dumps(res["wet"], indent=None))
    if "api" in what:
        a, b = api_slopes(tru), api_slopes(sim)
        res["api"] = {s: {"truth_median": float(np.nanmedian(a[s])), "sim_median": float(np.nanmedian(b[s])),
                          "corr": corr(a[s], b[s])} for s in a}
        print("API slope (K/sd):", json.dumps(res["api"]))
    if "zero" in what:
        Htx = tru["tasmax"][..., 0, :] - T0C
        near = (np.abs(Htx) < 3).mean((0, 1)) > 0.10
        bins = np.arange(-4, 4.01, 0.5)
        ctr = (bins[1:] + bins[:-1]) / 2
        dt = np.histogram(Htx[:, :, near].ravel(), bins)[0].astype(float)
        ds = np.histogram((sim["tasmax"][:, :, :, near] - T0C).ravel(), bins)[0].astype(float)
        dt, ds = dt / dt.sum(), ds / ds.sum()
        a, b = djf_below0(tru), djf_below0(sim)
        res["zero"] = {"near_cells": int(near.sum()), "bins": ctr.tolist(), "dens_truth": dt.tolist(),
                       "dens_sim": ds.tolist(), "peak_truth": float(ctr[np.argmax(dt)]), "peak_sim": float(ctr[np.argmax(ds)]),
                       "djf_below0": {v: {"mean_err": float(np.mean(b[v] - a[v])),
                                          "mean_abs_err": float(np.mean(np.abs(b[v] - a[v]))),
                                          "mean_abs_err_near": float(np.mean(np.abs(b[v] - a[v])[near]))} for v in a}}
        print("0C:", json.dumps({k: v for k, v in res["zero"].items() if k not in ("bins",)}))
    off_h = offsets(sim, tru)
    if "offset" in what and args.recon:
        rec = []
        for d in args.recon.split(","):
            s2, c2, m2 = load_dump(d)
            if not np.array_equal(c2, cols):
                raise ValueError(f"recon dump {d} has different cells")
            t2 = load_truth(m2["target"], c2)
            y2 = min(s2["tas"].shape[0], t2["tas"].shape[0])
            s2, t2 = {v: a[:y2] for v, a in s2.items()}, {v: a[:y2] for v, a in t2.items()}
            rec.append({"off": offsets(s2, t2), "b0": {v: djf_below0(s2)[v] - djf_below0(t2)[v] for v in ("tasmax", "tasmin")},
                        "target": m2["target"]})
            del s2, t2
        r = {}
        for k, h in off_h.items():
            m = np.mean([x["off"][k] for x in rec], axis=0)
            row = {"corr": corr(m, h), "ctl_abs_max": max(abs(corr(m[band_perm(lat, rng)], h)) for _ in range(20)),
                   "rms_heldout": float(np.sqrt(np.mean(h ** 2))), "rms_recon": float(np.sqrt(np.mean(m ** 2)))}
            for i, x in enumerate(rec):
                row[f"corr_{x['target']}"] = corr(x["off"][k], h)
            for w in (0.5, 1.0):
                row[f"left_w{w}"] = float(np.mean((h - w * m) ** 2) / np.mean(h ** 2))
            r[k] = row
        hb = {v: djf_below0(sim)[v] - djf_below0(tru)[v] for v in ("tasmax", "tasmin")}
        for v in ("tasmax", "tasmin"):
            m = np.mean([x["b0"][v] for x in rec], axis=0)
            r[f"djf_below0_{v}"] = {"corr": corr(m, hb[v]),
                                    "ctl_abs_max": max(abs(corr(m[band_perm(lat, rng)], hb[v])) for _ in range(20)),
                                    "left_w1": float(np.mean((hb[v] - m) ** 2) / np.mean(hb[v] ** 2))}
        res["offset"] = r
        print("offset transfer:", json.dumps(r))
    if "warm" in what:
        r = {}
        # forced-warming proxy: 21-y running mean of the sim's annual-mean tas (raw annual sim tas would put the sim's
        # own weather noise on both sides of the regression and bias the slope upward)
        ann = sim["tas"].mean(axis=(1, 2), dtype=np.float64)                  # (Y, c)
        cs = np.concatenate([np.zeros((1, ann.shape[1])), np.cumsum(ann, 0)])
        lo, hi = np.clip(np.arange(len(ann)) - 10, 0, len(ann)), np.clip(np.arange(len(ann)) + 11, 0, len(ann))
        x = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
        for v in ("tas", "tasmax", "tasmin"):
            y = sim[v].mean(axis=(1, 2), dtype=np.float64) - tru[v][:, :, 0].mean(axis=1, dtype=np.float64)            # (Y, c) yearly offset
            xc, yc = x - x.mean(0), y - y.mean(0)
            b = (xc * yc).sum(0) / (xc * xc).sum(0)
            resid = yc - b * xc
            se = np.sqrt((resid ** 2).sum(0) / (len(x) - 2) / (xc * xc).sum(0))
            r[v] = {"median_slope_K_per_K": float(np.median(b)), "share_abs_t_gt2": float(np.mean(np.abs(b / se) > 2)),
                    "mean_offset": float(y.mean()), "rms_offset": float(np.sqrt(np.mean(y.mean(0) ** 2)))}
        res["warm"] = r
        print("offset vs warming:", json.dumps(r))
    out = args.out or Path(args.heldout) / "daily_gates.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
