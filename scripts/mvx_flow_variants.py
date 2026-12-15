"""ANALYSIS ONLY — the cloud flow (u, v, g, h, sigma) measured separately in each scenario x period, compared with the
pooled fold estimate. Reads held-out scenario data; nothing here may feed a fit used for scoring.

Variants: hist 1955-1984, hist 1985-2014; ssp126/ssp370/ssp585 x 2015-2044, 2071-2100 (all years), each also fitted
on odd and even years (split-half noise floor). Windows: fw15 centred on doy 15 (jan) and 195 (jul), local term on,
flow from tas. Scores: stand-in anomaly_scores with the day-of-year climatology pooled over ALL loaded rows (incl.
held-out) and each scenario's own low-frequency mean / pr ranks. "ours" = outputs/mvx/cloud_params_ssp126_fw15.npz.

Outputs: outputs/mvx/flow_variants.npz, outputs/mvx/flow_variants_summary.json
Usage: uv run python scripts/mvx_flow_variants.py [--workers 6]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import mvx_cloud as MC  # noqa: E402

PERIODS = {"hist_1955-1984": ("hist", 1955, 1850), "hist_1985-2014": ("hist", 1985, 1850)} | {
    f"{s}_{y0}-{y0 + 29}": (s, y0, 2015) for s in ("ssp126", "ssp370", "ssp585") for y0 in (2015, 2071)}
WINDOWS = {"jan": 15, "jul": 195}
PROBES = [("N_Atlantic_45N_40W", 45.0, 320.0), ("N_Pacific_40N_170E", 40.0, 170.0), ("S_Ocean_50S_0E", -50.0, 0.0),
          ("Europe_50N_10E", 50.0, 10.0), ("Sahel_15N_0E", 15.0, 0.0)]
FIELDS = ("u_cols", "v_rows", "g_tas", "h_tas", "sigma_tas", "g_pr", "h_pr", "sigma_pr", "u_ms")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fields_of(p: MC.CloudParams, doy: int) -> dict[str, np.ndarray]:
    w = int(p.window_of_doy[doy])
    out = {"u_cols": p.u[w], "v_rows": p.v[w], "u_ms": MC.flow_units(p.u[w], p.v[w])["u_ms"]}
    for v in ("tas", "pr"):
        out |= {f"g_{v}": p.g[v][w], f"h_{v}": p.h[v][w], f"sigma_{v}": p.sigma[v][w]}
    return out


def rms(a: np.ndarray, m: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a[m] ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("outputs/mvx/cache_full"))
    ap.add_argument("--out", type=Path, default=Path("outputs/mvx"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    keys: dict[str, list[int]] = {}
    for key, y0, base in PERIODS.values():
        keys.setdefault(key, []).extend(range(y0 - base, y0 - base + 30))
    keys_arr = {k: np.array(sorted(v)) for k, v in keys.items()}
    scores, _ = MC.anomaly_scores(args.cache, keys_arr, list(keys_arr), ("tas", "pr"))
    log(f"scores ready ({time.time() - t0:.0f}s)")
    region = np.load(args.cache / "cells.npz")["region"]
    cfg = MC.CloudConfig(window="fw15@" + ",".join(str(d) for d in WINDOWS.values()), workers=args.workers)

    fits: dict[str, dict[str, dict[str, np.ndarray]]] = {}   # variant -> split -> {win_field: map}
    for name, (key, y0, base) in PERIODS.items():
        pos = np.searchsorted(keys_arr[key], np.arange(y0 - base, y0 - base + 30))
        for split, sel in (("all", pos), ("odd", pos[1::2]), ("even", pos[0::2])):
            p = MC.fit({v: [scores[v][key][sel]] for v in ("tas", "pr")}, region, cfg)
            fits.setdefault(name, {})[split] = {f"{wn}_{f}": a for wn, doy in WINDOWS.items()
                                                for f, a in fields_of(p, doy).items()}
            log(f"{name} {split} ({time.time() - t0:.0f}s)")
    ours = MC.CloudParams.load(args.out / "cloud_params_ssp126_fw15.npz")
    fits["ours_pooled_fold_ssp126"] = {"all": {f"{wn}_{f}": a for wn, doy in WINDOWS.items()
                                               for f, a in fields_of(ours, doy).items()}}

    lat = MC.cell_lat()
    masks = {"storm_30_60": (np.abs(lat) >= 30) & (np.abs(lat) <= 60), "all": np.ones_like(lat, bool)}
    # u in deg lon/day, v in deg lat/day for all RMS numbers
    scale = {"u": MC.DLON_DEG, "v": MC.DLAT_DEG, "g": 1.0}
    fkey = {"u": "u_cols", "v": "v_rows", "g": "g_tas"}
    noise = {}
    for name in PERIODS:
        f = fits[name]
        noise[name] = {wn: {q: {mn: rms(scale[q] * (f["odd"][f"{wn}_{fkey[q]}"] - f["even"][f"{wn}_{fkey[q]}"]), m)
                                for mn, m in masks.items()} for q in scale} for wn in WINDOWS}
    pairs = [("ssp585_2071-2100", "hist_1985-2014"), ("ssp126_2071-2100", "ssp585_2071-2100"),
             ("ssp370_2071-2100", "hist_1985-2014"), ("ssp126_2071-2100", "hist_1985-2014"),
             ("hist_1985-2014", "hist_1955-1984"), ("ssp585_2071-2100", "ssp585_2015-2044"),
             ("ssp126_2015-2044", "ssp585_2015-2044")] + [("ours_pooled_fold_ssp126", n) for n in PERIODS]
    signal = {}
    for a, b in pairs:
        rec = {}
        for wn in WINDOWS:
            for q in scale:
                d = scale[q] * (fits[a]["all"][f"{wn}_{fkey[q]}"] - fits[b]["all"][f"{wn}_{fkey[q]}"])
                for mn, m in masks.items():
                    s = rms(d, m)
                    # noise RMS of a difference of two 30-y estimates: each has sd ~ RMS(odd-even)/2
                    nz = [noise[x][wn][q][mn] for x in (a, b) if x in noise]
                    n_ab = float(np.sqrt(sum(x ** 2 for x in nz) * (2 / len(nz))) / 2)
                    rec[f"{wn}_{q}_{mn}"] = {"rms": round(s, 4), "noise": round(n_ab, 4), "ratio": round(s / n_ab, 2)}
        signal[f"{a} - {b}"] = rec
    probes = {}
    for pn, la, lo in PROBES:
        c = int(round((la + 90) / MC.DLAT_DEG)) * MC.N_COLS + int(round(lo / MC.DLON_DEG)) % MC.N_COLS
        probes[pn] = {name: {wn: {"deg_lon_per_day": round(float(f["all"][f"{wn}_u_cols"][c] * MC.DLON_DEG), 2),
                                  "g_tas": round(float(f["all"][f"{wn}_g_tas"][c]), 3)} for wn in WINDOWS}
                      for name, f in fits.items()}
    summary = {"note": "ANALYSIS ONLY: per-scenario fits read held-out scenario data; never feed scoring fits.",
               "units": "u deg lon/day, v deg lat/day, g dimensionless; noise = expected RMS of a difference of "
                        "two 30-y estimates = sqrt(nA^2 + nB^2)/2 with n = RMS(odd - even)",
               "split_half_rms": noise, "signal": signal, "probes": probes}
    (args.out / "flow_variants_summary.json").write_text(json.dumps(summary, indent=1))
    arr = {"lat": lat.reshape(MC.N_ROWS, MC.N_COLS), "lon": MC.cell_lon().reshape(MC.N_ROWS, MC.N_COLS)}
    for name, f in fits.items():
        for split, d in f.items():
            if split != "all" and name != "ssp585_2071-2100":
                continue
            sfx = "" if split == "all" else f"_{split}"
            for k, a in d.items():
                wn, fld = k.split("_", 1)
                arr[f"{name}{sfx}_{wn}_{fld}"] = a.reshape(MC.N_ROWS, MC.N_COLS)
    np.savez_compressed(args.out / "flow_variants.npz", **arr)
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
