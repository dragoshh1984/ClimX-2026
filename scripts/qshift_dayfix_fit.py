"""Fit the fold-wide daily-field fixes (src/climx/dayfix.py) on a fold model's in-sample recon dumps.

    uv run python scripts/qshift_dayfix_fit.py --fold ssp126 \
        --recon outputs/smoke_runs/qshift_dump/gmtsm21_ssp126_on_ssp370_step8_k16,...on_ssp585_step8_k16 \
        [--heldout outputs/smoke_runs/qshift_dump/gmtsm21_ssp126_on_ssp126_step8_k16]

Writes outputs/tformer/shift/dayfix_<fold>.npz (api_delta (12,), zero_tasmax / zero_tasmin on dayfix.ZERO_GRID).
Recon dumps must belong to the fold's model and target its TRAINING SSPs (checked from meta.json).
--heldout is a REPORT ONLY check (gate statistics before / after the fix on the held-out dump); nothing is fitted on it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qshift_daily_gates as G  # noqa: E402
from climx import dayfix as DF  # noqa: E402


def load(d: str) -> tuple[dict, dict, dict]:
    s, c, m = G.load_dump(d)
    t = G.load_truth(m["target"], c)
    y = min(s["tas"].shape[0], t["tas"].shape[0])
    return {v: a[:y] for v, a in s.items()}, {v: a[:y] for v, a in t.items()}, m


def stats(sim: dict, tru: dict, near: np.ndarray) -> dict:
    a = DF.api_slopes(tru["tasmax"], tru["pr"])
    b = DF.api_slopes(sim["tasmax"], sim["pr"])
    out = {"api_slope_truth_mean": a.mean(1).round(4).tolist(), "api_slope_sim_mean": b.mean(1).round(4).tolist()}
    bins = np.arange(-4, 4.01, 0.5)
    for v in ("tasmax", "tasmin"):
        dt = np.histogram(tru[v][..., near] - DF.T0C, bins)[0].astype(float)
        ds = np.histogram(sim[v][..., near] - DF.T0C, bins)[0].astype(float)
        out[f"{v}_peak_dens_truth"] = float((dt / dt.sum()).max())
        out[f"{v}_peak_dens_sim"] = float((ds / ds.sum()).max())
        out[f"{v}_dens_l1"] = float(np.abs(dt / dt.sum() - ds / ds.sum()).sum())
    return out


def apply_dump(sim: dict, api_delta: np.ndarray | None, zero: dict | None) -> dict:
    out = {v: a.copy() for v, a in sim.items()}
    for r in range(sim["tas"].shape[2]):
        f = {v: a[:, :, r] for v, a in out.items()}
        if api_delta is not None:
            f = DF.api_apply(f, api_delta)
        if zero is not None:
            f = DF.zero_apply(f, zero)
        for v in out:
            out[v][:, :, r] = f[v]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    deltas, zt, zn, diag = [], {"tasmax": [], "tasmin": []}, None, {}
    for d in args.recon.split(","):
        sim, tru, m = load(d)
        if m["fold"] != args.fold or m["target"] == args.fold or not m.get("donor_pool_excludes_target"):
            raise ValueError(f"{d}: need a recon of a training SSP by the {args.fold} model (meta {m})")
        near = DF.near_freezing(tru["tasmax"][:, :, 0])
        a = DF.api_slopes(tru["tasmax"], tru["pr"])
        b = DF.api_slopes(sim["tasmax"], sim["pr"])
        deltas.append((a - b).mean(1))
        for v in zt:
            zt[v].append(DF.zero_delta(sim[v][..., near].ravel(), tru[v][..., near].ravel()))
        diag[m["target"]] = {"n_near": int(near.sum()), "api_delta": deltas[-1].round(4).tolist(),
                             **{f"zero_{v}_maxabs": float(np.abs(zt[v][-1]).max()) for v in zt}}
        print(m["target"], json.dumps(diag[m["target"]]))
        del sim, tru
    api_delta = np.mean(deltas, 0)
    zero = {v: np.mean(x, 0) for v, x in zt.items()}
    out = args.out or Path(f"outputs/tformer/shift/dayfix_{args.fold}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, api_delta=api_delta, zero_tasmax=zero["tasmax"], zero_tasmin=zero["tasmin"], grid=DF.ZERO_GRID,
             recon=np.array(args.recon), diag=np.array(json.dumps(diag)))
    print(f"api_delta (K/sd per month) {np.round(api_delta, 4).tolist()}")
    for v in zero:
        i = np.argmax(np.abs(zero[v]))
        print(f"zero {v}: max |delta| {abs(zero[v][i]):.3f} K at {DF.ZERO_GRID[i]:+.2f} degC; "
              f"delta(-1,-0.5,0,0.5,1) {np.interp([-1, -0.5, 0, 0.5, 1], DF.ZERO_GRID, zero[v]).round(3).tolist()}")
    print(f"wrote {out}")
    if args.heldout:
        sim, tru, m = load(args.heldout)
        if m["target"] != args.fold:
            raise ValueError("--heldout must be the fold's own held-out dump")
        near = DF.near_freezing(tru["tasmax"][:, :, 0])
        rep = {"base": stats(sim, tru, near),
               "api": stats(apply_dump(sim, api_delta, None), tru, near),
               "zero": stats(apply_dump(sim, None, zero), tru, near)}
        print("REPORT ONLY held-out check:", json.dumps(rep))
        (out.parent / f"dayfix_{args.fold}_heldout_check.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
