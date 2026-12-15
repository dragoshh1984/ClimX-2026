"""Daily-field dump of the qshift renderer (pangolin donors + QDM onto the shift model's forced quantiles) for a cell
subset and a few realizations, for daily-level gates (wet-state temperature, antecedent-precip, 0 °C pinning, per-cell
offset transfer). Same model and donor rule as `run_tformer.py eval --shift <spec> --gmt-target sm21` (seed 0 draws,
first --n-real realizations of the n=243 stratified draw).

--target = the fold (held-out, as scored) or one of the fold's TRAINING SSPs (in-sample recon with the fold's model).
For a training target, the donor pool excludes that SSP's own years (otherwise a donor would be the target year
itself); the kernel is renormalized over the remaining pool (historical + the other training SSP).

Writes <out>/daily_dump_c<i>.npz: tas, tasmax, tasmin, pr (86, 365, K, c) float32, cols = indices into the cache's
cell list (outputs/tformer/cache/cells.npz), plus meta.json.
--bc-collect (use with a TRAINING --target and --cell-step 1): instead of dumping fields, write the `_qbc` correction
<out>/qbc_delta.npz: delta (12, 3 bands, 3 vars, C) = 86-y mean of truth - sim band stats (mvx.bc_band_stats: per month
mean of the coldest 10 % / all / warmest 10 % days of tas, tasmax, tasmin; sim = mean over realizations).
Usage: uv run python scripts/qshift_dump.py --fold ssp126 [--target ssp370] [--cell-step 8] [--n-real 16]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import full_loso as FL  # noqa: E402
import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import members as M  # noqa: E402
from climx import sampler as S  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.qdm import render_qdm  # noqa: E402

SPEC = "g+g2+gslow+co2+gaer+aer"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=list(R.SSPS))
    ap.add_argument("--target", default=None)
    ap.add_argument("--spec", default=SPEC)
    ap.add_argument("--cell-step", type=int, default=8)
    ap.add_argument("--n-real", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bc-collect", action="store_true")
    args = ap.parse_args()
    target = args.target or args.fold
    RT.GMT_TARGET = "gsm"
    RT.GMT_TAG += "_gmtsm21"
    out = args.out or Path(f"outputs/smoke_runs/qshift_dump/gmtsm21_{args.fold}_on_{target}_step{args.cell_step}_k{args.n_real}")
    out.mkdir(parents=True, exist_ok=True)
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, Path("outputs/tformer/cache"), Path("data/full_cache"), P, torch.device("cpu"), False)
    if target != F.fold and target not in F.train:
        raise ValueError(f"target {target} is neither the fold nor one of its training SSPs {F.train}")
    qhat, _ = RT.shift_qhat(F, args.spec)
    lite_ctx, _ = R.fold_context(P, target, F.train, RT.TAUS)
    pool = S.build_pool(lite_ctx, P["so2"])
    cfg = dict(RT.PANGOLIN, n=243)
    _, truth = RT.load_truth_thr(F)
    p, _ = FL.RS.arm_probs(cfg, lite_ctx, pool, P)
    c = S.anchor_correlations({s: truth[s] for s in lite_ctx.train})
    rho0, r = S.fit_anchor_decay(c["rho"])
    fr = S.anchor_fracs(rho0, r, len(lite_ctx.train), c["null_sd"])
    fracs = np.zeros(86)
    fracs[:len(fr)] = fr
    p = S.anchor_rule(p, pool, np.arange(2015, 2101), fracs)
    if target != F.fold:
        own = np.array([k == target and s for k, s in zip(pool.key, pool.ssp)])
        p[:, own] = 0.0
        p = p / p.sum(axis=1, keepdims=True)
    draws = S.draw(p, 243, 0)[:args.n_real]
    cols = np.arange(0, F.n_cells, args.cell_step)
    ld = lambda f: np.load(F.cache / f, mmap_mode="r")  # noqa: E731
    hist = {v: ld(f"daily_hist_{v}.npy") for v in M.ALL_VARS}
    ssp = {s: {v: ld(f"daily_{s}_{v}.npy") for v in M.ALL_VARS} for s in R.SSPS}
    t0 = time.time()
    if args.bc_collect:
        if target == F.fold:
            raise ValueError("--bc-collect is in-sample recon: --target must be a training SSP of the fold")
        from climx.mvx import BC_VARS, bc_band_stats  # noqa: PLC0415 - lazy: only this mode needs mvx.py
        delta = np.zeros((12, 3, len(BC_VARS), len(cols)))
        for c0 in range(0, len(cols), args.chunk):
            cc = cols[c0:c0 + args.chunk]
            j = slice(c0, c0 + len(cc))
            qt = qhat[target][R.N_HIST:][..., cc]
            tr = {v: np.asarray(ssp[target][v][:, :, cc]) for v in BC_VARS}
            for t in range(86):
                for vi, v in enumerate(BC_VARS):
                    delta[:, :, vi, j] += bc_band_stats(tr[v][t]) / 86
            for row in draws:
                keys, us = [pool.key[i] for i in row], pool.u[row]
                days = {v: np.stack([np.asarray(hist[v][u][:, cc] if u < R.N_HIST else ssp[k][v][u - R.N_HIST][:, cc])
                                     for k, u in zip(keys, us)]) for v in M.ALL_VARS}
                qd = np.stack([qhat[k][u][..., cc] for k, u in zip(keys, us)])
                fields = render_qdm(days, qt, qd, TD.TEMP_LEVELS, TD.PR_LEVELS)
                for t in range(86):
                    for vi, v in enumerate(BC_VARS):
                        delta[:, :, vi, j] -= bc_band_stats(fields[v][t]) / (86 * len(draws))
            RT.log(f"  bc-collect cells {c0}-{c0 + len(cc)} ({time.time() - t0:.0f}s)")
        np.savez(out / "qbc_delta.npz", delta=delta.astype(np.float32), cols=cols)
        (out / "meta.json").write_text(json.dumps({"fold": args.fold, "target": target, "spec": args.spec,
                                                   "cell_step": args.cell_step, "n_real": len(draws), "bc_collect": True,
                                                   "rms_delta_K": float(np.sqrt((delta ** 2).mean()))}, indent=1))
        RT.log(f"wrote {out}/qbc_delta.npz (rms {np.sqrt((delta ** 2).mean()):.3f} K)")
        return
    for ci, c0 in enumerate(range(0, len(cols), args.chunk)):
        cc = cols[c0:c0 + args.chunk]
        acc = {v: np.empty((86, 365, len(draws), len(cc)), np.float32) for v in M.ALL_VARS}
        qt = qhat[target][R.N_HIST:][..., cc]
        for ri, row in enumerate(draws):
            keys, us = [pool.key[i] for i in row], pool.u[row]
            days = {v: np.stack([np.asarray(hist[v][u][:, cc] if u < R.N_HIST else ssp[k][v][u - R.N_HIST][:, cc])
                                 for k, u in zip(keys, us)]) for v in M.ALL_VARS}
            qd = np.stack([qhat[k][u][..., cc] for k, u in zip(keys, us)])
            fields = render_qdm(days, qt, qd, TD.TEMP_LEVELS, TD.PR_LEVELS)
            for v in M.ALL_VARS:
                acc[v][:, :, ri] = fields[v]
        np.savez(out / f"daily_dump_c{ci:03d}.npz", cols=cc, **acc)
        RT.log(f"  chunk {ci}: {len(cc)} cells ({time.time() - t0:.0f}s)")
    (out / "meta.json").write_text(json.dumps({"fold": args.fold, "target": target, "spec": args.spec,
                                               "cell_step": args.cell_step, "n_real": len(draws), "gmt": "sm21",
                                               "donor_pool_excludes_target": target != F.fold}, indent=1))
    RT.log(f"wrote {out}")


if __name__ == "__main__":
    main()
