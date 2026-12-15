"""LOSO eval of the parametric stochastic weather generator (src/climx/wgen.py; guide catalog rank 5).

Fits the generator on the fold's training rows at the stride-4 land cells (cached per fold), simulates
--n-real independent realizations of the held-out SSP 2015-2100 from the fold's emulated GMT, computes the
official indices per realization and cell chunk, averages them (unweighted), and scores exactly like
run_tformer.py eval (same truth, thresholds, ocean fill, hard cohort). Fields are rendered on the data's
calendar (2100 has 364 days) unless --cal365.

Run name: wgen_ar3_markov[_cal364]_s<seed>  (ar3 = Gaussian-copula AR(3) temperatures, markov = 2-state wet/dry
chain with AR(1) amounts; drift of every parameter linear in Ghat).

Usage: uv run python scripts/run_wgen.py --fold ssp370 [--n-real 120] [--workers 14] [--smoke]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import wgen as WG  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402
from climx import members as M  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.qdm import map_wet_intensity, render_qdm  # noqa: E402
import tformer_prep as TP  # noqa: E402

_W: dict = {}


def fit_model(F: "RT.Fold", G: "RT.GData", chunk: int = 1000) -> WG.WGen:
    t0 = time.time()
    parts = []
    for c0 in range(0, F.n_cells, chunk):
        sl = slice(c0, min(c0 + chunk, F.n_cells))
        series = [({v: np.asarray(G.hist[v][..., sl]) for v in G.hist}, F.ghat[F.train[0]][:R.N_HIST])]
        series += [({v: np.asarray(G.ssp[s][v][..., sl]) for v in G.ssp[s]}, F.ghat[s][R.N_HIST:]) for s in F.train]
        parts.append(WG.WGen.fit(series))
        RT.log(f"  fit cells {sl.start}-{sl.stop} ({time.time() - t0:.0f}s)")
    return WG.concat(parts)


def _month_q(f: dict[str, np.ndarray]) -> np.ndarray:
    """One realization var -> (86, 365, c) -> model-space monthly quantiles (86, 12, 4, L, c)."""
    q = np.stack([TP.month_quantiles(np.asarray(f[v]), TD.PR_LEVELS if v == "pr" else TD.TEMP_LEVELS)
                  for v in M.ALL_VARS], axis=2)
    return TD.q_transform(q)


def _qstat_task(args: tuple[int, int, int, int]) -> np.ndarray:
    """Pass 1 of --qdm-target: summed model-space monthly quantiles over the batch's realizations, and the summed
    squares of the pr ones (86, 12, L, c) for the across-realization variance (--pr-jensen)."""
    b, n_rep, c0, c1 = args
    m = WG.subset(_W["model"], c0, c1)
    sims = m.simulate(_W["g"], np.random.default_rng([_W["seed"], b, c0]), n_rep=n_rep, occ=_W["occ"], amt=_W["amt"], tcorr=_W["tcorr"],
                      zbank=None if _W["zbank"] is None else np.asarray(_W["zbank"][..., c0:c1]),
                      zpick=None if _W["zperm"] is None else _W["zperm"][:, b * _W["rep_batch"]:b * _W["rep_batch"] + n_rep],
                      antithetic=_W["anti"], rl_floor=_W["rl_floor"], pr_sdg=_W["pr_sdg"], drizzle=_W["qstat_drizzle"])
    qs = [_month_q(f) for f in sims]
    return sum(qs), sum(q[:, :, 3].astype(np.float64) ** 2 for q in qs)


def _task(args: tuple[int, int, int, int]) -> dict[str, np.ndarray]:
    b, n_rep, c0, c1 = args
    m = WG.subset(_W["model"], c0, c1)
    sims = m.simulate(_W["g"], np.random.default_rng([_W["seed"], b, c0]), n_rep=n_rep, occ=_W["occ"], amt=_W["amt"], tcorr=_W["tcorr"],
                      zbank=None if _W["zbank"] is None else np.asarray(_W["zbank"][..., c0:c1]),
                      zpick=None if _W["zperm"] is None else _W["zperm"][:, b * _W["rep_batch"]:b * _W["rep_batch"] + n_rep],
                      antithetic=_W["anti"], rl_floor=_W["rl_floor"], pr_sdg=_W["pr_sdg"], drizzle=_W["drizzle"])  # = pass 1 seeds
    thr = {k: a[:, c0:c1] for k, a in _W["thr"].items()}
    acc = None
    for f in sims:
        if _W.get("q_target") is not None:
            # move the generator's expected monthly quantiles onto the forced-response targets; each
            # realization keeps its own anomaly around the generator's expectation
            g = render_qdm(f, _W["q_target"][..., c0:c1], _W["q_wgen"][..., c0:c1], TD.TEMP_LEVELS, TD.PR_LEVELS)
            if _W["qdm_temps_only"]:   # v7: keep the generator's own precipitation (QDM pr biased dry cells' SDII)
                g["pr"] = f["pr"]
            elif _W["qdm_pr_cond"]:    # v12: intensity change at equal wet-day rank, occurrence kept
                g["pr"] = map_wet_intensity(f["pr"], _W["q_target"][:, :, 3, :, c0:c1], _W["q_wgen"][:, :, 3, :, c0:c1],
                                            TD.PR_LEVELS)
            elif _W["qdm_pr_wet"]:     # v9: generator's occurrence kept; wet days' amounts follow the mapping, stay >= 1 mm
                g["pr"] = np.where(f["pr"] >= WG.WET, np.maximum(g["pr"], WG.WET), f["pr"]).astype(np.float32)
            f = g
        idx = RT._indices(f, thr)
        acc = idx if acc is None else {k: acc[k] + idx[k] for k in acc}
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=list(R.SSPS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-real", type=int, default=120)
    ap.add_argument("--rep-batch", type=int, default=15)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--cal365", action="store_true", help="old behaviour: pad 2100 to 365 days")
    ap.add_argument("--qdm-target", default=None,
                    help="v2: map the generator's expected monthly quantiles onto this shift spec's forced quantiles "
                         "(e.g. g+g2+gslow+co2+gaer+aer); two passes with identical seeds; name gets _qdmshift")
    ap.add_argument("--occ", choices=["markov", "runlength"], default="markov",
                    help="precipitation occurrence: first-order Markov (v1-v3) or run-length chain (v4; name gets _rl)")
    ap.add_argument("--amt", choices=["ar1", "bank"], default="ar1",
                    help="wet amounts: AR(1) along consecutive wet days (v1-v4) or the spell bank (v5; name gets _sb)")
    ap.add_argument("--tcorr", action="store_true",
                    help="v6: correlated tas/tasmax/tasmin random streams (add_tcorr; name gets _tc)")
    ap.add_argument("--qdm-temps-only", action="store_true",
                    help="v7: apply --qdm-target to tas/tasmax/tasmin only, precipitation stays the generator's (name: _qdmshiftT)")
    ap.add_argument("--temp-bank", action="store_true",
                    help="v8: temperatures copy whole training years' standardized anomalies (build_zbank; name gets _tb)")
    ap.add_argument("--qdm-pr-wet", action="store_true",
                    help="v9: QDM on temperatures and on wet-day precipitation amounts only: pr levels where the target or "
                         "the generator quantile is < 1 mm get no shift, dry days stay dry, wet days stay wet (name: _qdmshiftW)")
    ap.add_argument("--strat", action="store_true",
                    help="v10: with --temp-bank, each target year's realizations use distinct bank years (without "
                         "replacement, shared across cell chunks; name gets _st)")
    ap.add_argument("--anti", action="store_true",
                    help="v10: antithetic precipitation pairs inside each realization batch (needs an even --rep-batch; name gets _av)")
    ap.add_argument("--qdm-pr-cond", action="store_true",
                    help="v12: QDM on temperatures; precipitation keeps the generator's occurrence and maps wet-day "
                         "intensities at equal wet-day rank (map_wet_intensity; name: _qdmshiftC)")
    ap.add_argument("--rl-floor", type=float, default=0.005,
                    help="v13: clip the run-length occurrence probabilities to [f, 1-f] instead of 0.005 "
                         "(needs --occ runlength; name gets _rlf<f>)")
    ap.add_argument("--pr-sdg", action="store_true",
                    help="v14: wet-day log-amount spread linear in G (add_pr_sdg; name gets _sg)")
    ap.add_argument("--bank-kernel", type=float, default=0.0,
                    help="v15: with --strat, each target year's bank years are drawn with replacement (as pangolin's donors) with "
                         "probability ~ exp(-(G_bank - G_target)^2 / 2h^2) (pangolin's donor kernel, h = 0.6) instead of "
                         "the uniform permutation (name gets _bk<h>)")
    ap.add_argument("--pr-jensen", type=float, default=0.0,
                    help="v20, with --qdm-target: add the lognormal mean correction (s_t^2 - s_g^2)/2 to the pr target quantiles, "
                         "clipped to +-this value (log1p); 0 = off (name: _jc<cap>)")
    ap.add_argument("--pr-jensen-min", type=float, default=None,
                    help="v21: lower clip of the --pr-jensen correction instead of -cap (0 = only raise; v20 negative corrections "
                         "dried mid-wet cells, SDII wf 0.15-0.5 -0.02 -> -0.07 sd) (name: m<value> after _jc<cap>)")
    ap.add_argument("--bank-systematic", action="store_true",
                    help="v22, with --bank-kernel: systematic (stratified) draw of the bank years from the kernel instead of iid "
                         "with replacement (less Monte Carlo noise in the realization mean) (name: s after _bk<h>)")
    ap.add_argument("--wet-margin", type=int, default=0,
                    help="v18, with --qdm-pr-wet: also leave the first N pr levels above a dry level unshifted (the boundary "
                         "level mixes a wet-fraction difference into the intensity shift: semi-arid SDII +0.30 sd vs raw +0.03) "
                         "(name: _wm<N>)")
    ap.add_argument("--qstat-drizzle-mean", action="store_true",
                    help="v17: the generator's expected quantiles (QDM q_wgen) use the mean drizzle (= v15) while the rendered "
                         "realizations keep --drizzle-draw; drawn drizzle raised the boundary pr quantile and shifted wet "
                         "amounts (v16 SDII/R10mm loss) (name: _dzm)")
    ap.add_argument("--drizzle-draw", action="store_true",
                    help="v16: dry days (< 1 mm) draw iid from the training dry-day amount quantiles (add_drizzle) instead of "
                         "the cell-month mean; R95p's all-day threshold is < 1 mm in arid cells (name gets _dz)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    args = ap.parse_args()
    if args.qdm_temps_only and not args.qdm_target:
        ap.error("--qdm-temps-only needs --qdm-target")
    if args.qdm_pr_cond and (args.qdm_pr_wet or args.qdm_temps_only or not args.qdm_target):
        ap.error("--qdm-pr-cond needs --qdm-target and excludes --qdm-pr-wet / --qdm-temps-only")
    if args.strat and not args.temp_bank:
        ap.error("--strat needs --temp-bank")
    if args.anti and args.rep_batch % 2:
        ap.error("--anti needs an even --rep-batch")
    if args.qdm_pr_wet and (args.qdm_temps_only or not args.qdm_target):
        ap.error("--qdm-pr-wet needs --qdm-target and excludes --qdm-temps-only")
    RT.CAL364 = not args.cal365
    name = (f"wgen_ar3_markov{'_rl' if args.occ == 'runlength' else ''}{'_sb' if args.amt == 'bank' else ''}{'_tc' if args.tcorr else ''}{'_tb' if args.temp_bank else ''}{'_st' if args.strat else ''}{'_av' if args.anti else ''}{('_qdmshiftT' if args.qdm_temps_only else '_qdmshiftW' if args.qdm_pr_wet else '_qdmshiftC' if args.qdm_pr_cond else '_qdmshift') if args.qdm_target else ''}{f'_rlf{args.rl_floor:g}' if args.rl_floor != 0.005 else ''}{'_sg' if args.pr_sdg else ''}{f'_bk{args.bank_kernel:g}' if args.bank_kernel > 0 else ''}{'s' if args.bank_kernel > 0 and args.bank_systematic else ''}{'_dz' if args.drizzle_draw else ''}{'m' if args.drizzle_draw and args.qstat_drizzle_mean else ''}{f'_wm{args.wet_margin}' if args.wet_margin else ''}{f'_jc{args.pr_jensen:g}' if args.pr_jensen else ''}{f'm{args.pr_jensen_min:g}' if args.pr_jensen and args.pr_jensen_min is not None else ''}{f'_n{args.n_real}' if args.n_real != 120 else ''}"
            f"{'' if args.cal365 else '_cal364'}_s{args.seed}")
    root = Path("outputs/smoke_runs/tformer") if args.smoke else Path("outputs/tformer/runs")
    out = root / name / args.fold
    out.mkdir(parents=True, exist_ok=True)
    n_real = 4 if args.smoke else args.n_real
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, args.cache, args.full_cache, P, torch.device("cpu"), args.smoke)
    t0 = time.time()
    mpath = (Path("outputs/smoke_runs/wgen") if args.smoke else Path("outputs/tformer/wgen")) / f"model_{args.fold}_n{F.n_cells}.pkl"
    if mpath.exists():
        model = pickle.loads(mpath.read_bytes())
        if "amax" not in model.pr:  # fitted before the wet-amount cap: attach the training monthly max, re-cache
            ld = lambda k: np.load(args.cache / f"daily_{k}_pr.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
            WG.add_amax(model, [ld("hist")] + [ld(s) for s in F.train])
            mpath.write_bytes(pickle.dumps(model))
            RT.log(f"  attached amax to cached model {mpath}")
        n_fix = WG.sanitize(model)
        if n_fix:
            mpath.write_bytes(pickle.dumps(model))
            RT.log(f"  sanitized {n_fix} non-finite pr spread entries (never-wet months) in {mpath}")
    else:
        model = fit_model(F, RT.GData(F))
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_bytes(pickle.dumps(model))
    if args.bank_kernel > 0 and not args.strat:
        raise SystemExit("--bank-kernel needs --strat")
    if args.rl_floor != 0.005 and args.occ != "runlength":
        raise SystemExit("--rl-floor needs --occ runlength")
    if args.occ == "runlength" and ("rl" not in model.pr or (args.rl_floor != 0.005 and "rl_raw" not in model.pr)):
        ld = lambda k: np.load(args.cache / f"daily_{k}_pr.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
        g_rows = [F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train]
        WG.add_runlength(model, [ld("hist")] + [ld(s) for s in F.train], g_rows)
        mpath.write_bytes(pickle.dumps(model))
        RT.log(f"  attached run-length occurrence chain to {mpath} ({time.time() - t0:.0f}s)")
    if args.pr_sdg and "sdg_b" not in model.pr:
        t1 = time.time()
        ld = lambda k: np.load(args.cache / f"daily_{k}_pr.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
        g_rows = [F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train]
        WG.add_pr_sdg(model, [ld("hist")] + [ld(s) for s in F.train], g_rows)
        mpath.write_bytes(pickle.dumps(model))
        RT.log(f"  attached G-dependent wet-amount spread to {mpath} ({time.time() - t1:.0f}s)")
    if args.drizzle_draw and "dq" not in model.pr:
        t1 = time.time()
        ld = lambda k: np.load(args.cache / f"daily_{k}_pr.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
        WG.add_drizzle(model, [ld("hist")] + [ld(s) for s in F.train])
        mpath.write_bytes(pickle.dumps(model))
        RT.log(f"  attached dry-day amount quantiles to {mpath} ({time.time() - t1:.0f}s)")
    if args.amt == "bank" and "sb" not in model.pr:
        t1 = time.time()
        ld = lambda k: np.load(args.cache / f"daily_{k}_pr.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
        g_rows = [F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train]
        WG.add_spellbank(model, [ld("hist")] + [ld(s) for s in F.train], g_rows)
        mpath.write_bytes(pickle.dumps(model))
        RT.log(f"  attached spell bank to {mpath} ({time.time() - t1:.0f}s)")
    if args.tcorr and "L" not in model.temp:
        t1 = time.time()
        ldt = lambda k, v: np.load(args.cache / f"daily_{k}_{v}.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
        g_rows = [F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train]
        rows = [{v: ldt(k, v) for v in WG.TEMPS} for k in ["hist"] + list(F.train)]
        WG.add_tcorr(model, rows, g_rows)
        mpath.write_bytes(pickle.dumps(model))
        RT.log(f"  attached temperature correlation to {mpath} ({time.time() - t1:.0f}s); "
               f"median corr tas-tasmax {np.median(model.temp['Ly'][1, 0]):.2f}")
    for k, v in model.pr.items():   # fail early on any other non-finite parameter
        for a in (v if isinstance(v, (tuple, list)) else [v]):
            if not np.isfinite(np.asarray(a)).all():
                raise ValueError(f"non-finite wgen pr parameter {k!r} in {mpath}")
    RT.log(f"{name} {args.fold}: generator ready ({time.time() - t0:.0f}s), {F.n_cells} cells, {n_real} realizations")
    zbank = None
    if args.temp_bank:
        zpath = mpath.with_name(f"zbank_{args.fold}_n{F.n_cells}.npy")
        if not zpath.exists():
            t1 = time.time()
            ldt = lambda k, v: np.load(args.cache / f"daily_{k}_{v}.npy", mmap_mode="r")[..., :F.n_cells]  # noqa: E731
            g_rows = [F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train]
            rows = [{v: ldt(k, v) for v in WG.TEMPS} for k in ["hist"] + list(F.train)]
            tmp = zpath.with_suffix(".tmp.npy")
            zb = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                           shape=(3, sum(len(g) for g in g_rows), 365, F.n_cells))
            WG.build_zbank(model, rows, g_rows, zb)
            zb.flush(); del zb
            tmp.rename(zpath)
            RT.log(f"  built temperature year bank {zpath} ({time.time() - t1:.0f}s)")
        zbank = np.load(zpath, mmap_mode="r")
    zperm = None
    if args.strat:
        ytr = zbank.shape[1]
        if n_real > ytr:
            raise ValueError(f"--strat needs n_real <= {ytr} bank years")
        prng = np.random.default_rng([args.seed, 7919])
        if args.bank_kernel > 0:
            g_bank = np.concatenate([F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train])  # zbank row order
            if len(g_bank) != ytr:
                raise ValueError(f"bank G rows {len(g_bank)} != zbank years {ytr}")
            gt = F.ghat[F.fold][R.N_HIST:]
            zperm = np.empty((86, n_real), np.int64)
            for t in range(86):
                w = np.exp(-0.5 * ((g_bank - gt[t]) / args.bank_kernel) ** 2)
                if args.bank_systematic:   # v22: systematic draw from the kernel (as pangolin's sampler.draw), random order
                    cdf = np.cumsum(w / w.sum())
                    q = (np.arange(n_real) + prng.random()) / n_real
                    zperm[t] = np.minimum(np.searchsorted(cdf, q * cdf[-1]), ytr - 1)[prng.permutation(n_real)]
                else:
                    zperm[t] = prng.choice(ytr, n_real, replace=True, p=w / w.sum())
            RT.log(f"  bank kernel h={args.bank_kernel}: mean |G_bank - G_target| "
                   f"{np.abs(g_bank[zperm] - gt[:, None]).mean():.3f} K (uniform {np.abs(g_bank[None] - gt[:, None]).mean():.3f})")
        else:
            zperm = np.stack([prng.permutation(ytr)[:n_real] for _ in range(86)])     # (86 target years, n_real)
    thr, truth = RT.load_truth_thr(F)
    _W.update(model=model, g=F.ghat[F.fold][R.N_HIST:], thr=thr, seed=args.seed, occ=args.occ, amt=args.amt, tcorr=args.tcorr, zbank=zbank, qdm_temps_only=args.qdm_temps_only, qdm_pr_wet=args.qdm_pr_wet, qdm_pr_cond=args.qdm_pr_cond, anti=args.anti, rl_floor=args.rl_floor, pr_sdg=args.pr_sdg, drizzle="draw" if args.drizzle_draw else "mean",
              qstat_drizzle="mean" if args.qstat_drizzle_mean or not args.drizzle_draw else "draw", rep_batch=args.rep_batch,
              zperm=zperm)
    chunk = 512
    batches = [(b, min(args.rep_batch, n_real - b * args.rep_batch)) for b in range(-(-n_real // args.rep_batch))]
    tasks = [(b, nr, c0, min(c0 + chunk, F.n_cells)) for b, nr in batches for c0 in range(0, F.n_cells, chunk)]
    if args.qdm_target:
        qhat, qinfo = RT.shift_qhat(F, args.qdm_target)
        L = len(TD.TEMP_LEVELS)
        qw = np.zeros((86, 12, 4, L, F.n_cells), np.float64)
        qw2 = np.zeros((86, 12, L, F.n_cells), np.float64)
        with mp.get_context("fork").Pool(args.workers) as wp:
            for (b, nr, c0, c1), (q, q2) in zip(tasks, wp.imap(_qstat_task, tasks)):
                qw[..., c0:c1] += q
                qw2[..., c0:c1] += q2
        _W.update(q_target=qhat[F.fold][R.N_HIST:].astype(np.float32), q_wgen=(qw / n_real).astype(np.float32))
        if args.qdm_pr_wet:   # no pr shift at levels where either side is dry (model space log1p: 1 mm = log 2)
            dry = (_W["q_target"][:, :, 3] < np.log(2.0)) | (_W["q_wgen"][:, :, 3] < np.log(2.0))
            for _ in range(args.wet_margin):   # v18: also leave the first wet level(s) above a dry one unshifted
                dry = dry | np.concatenate([np.zeros_like(dry[:, :, :1]), dry[:, :, :-1]], axis=2)
            _W["q_target"][:, :, 3] = np.where(dry, _W["q_wgen"][:, :, 3], _W["q_target"][:, :, 3])
            RT.log(f"  qdm-pr-wet: {dry.mean():.1%} of (year, month, level, cell) pr quantiles left unshifted (dry)")
        if args.pr_jensen:   # v20: the log1p shift matches the target's mean log quantile; with a narrower generator
            # spread that gives a lower mean in mm (lognormal: E = exp(mu + s^2/2)). Add (s_t^2 - s_g^2)/2, s_t^2 = the
            # training rows' residual variance around the shift fit, s_g^2 = the generator's across-realization variance.
            Q = RT.QData(F, resid=False)
            r2 = np.zeros((12, L, F.n_cells), np.float64)
            rows = TD.train_rows(F.train)
            for k, u in rows:
                r2 += (Q.raw(k, u)[:, 3].astype(np.float64) - qhat[k][u][:, 3]) ** 2
            s_t2 = r2 / len(rows)
            mw = qw[:, :, 3] / n_real
            s_g2 = np.maximum(qw2 / n_real - mw ** 2, 0.0).mean(axis=0)                      # (12, L, C)
            jc = np.clip(0.5 * (s_t2 - s_g2), -args.pr_jensen if args.pr_jensen_min is None else args.pr_jensen_min, args.pr_jensen).astype(np.float32)
            keep = ~dry if args.qdm_pr_wet else np.ones(_W["q_target"][:, :, 3].shape, bool)
            _W["q_target"][:, :, 3] = np.where(keep, _W["q_target"][:, :, 3] + jc[None], _W["q_target"][:, :, 3])
            RT.log(f"  pr-jensen: s_t {np.sqrt(s_t2).mean():.3f}, s_g {np.sqrt(s_g2).mean():.3f}, correction mean "
                   f"{jc.mean():+.4f} (|.| {np.abs(jc).mean():.4f}, at cap {(np.abs(jc) >= args.pr_jensen).mean():.1%}) log1p")
        RT.log(f"  qdm-target {args.qdm_target}: lam {qinfo['lam']}, generator expected quantiles ready "
               f"({time.time() - t0:.0f}s); mean |target - generator| temps "
               f"{float(np.abs(_W['q_target'][:, :, :3] - _W['q_wgen'][:, :, :3]).mean()):.3f} K")
    acc = {k: np.zeros((86, F.n_cells)) for k in INDEX_ORDER}
    with mp.get_context("fork").Pool(args.workers) as wp:
        for i, ((b, nr, c0, c1), idx) in enumerate(zip(tasks, wp.imap(_task, tasks))):
            for k in INDEX_ORDER:
                acc[k][:, c0:c1] += idx[k]
            if i % 20 == 0:
                RT.log(f"  task {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)")
    land_pred = {k: (a / n_real).astype(np.float32) for k, a in acc.items()}
    RT.score_and_save(F, out, land_pred, {"n_real": n_real, "cal364": RT.CAL364, "model": str(mpath),
                                          "qdm_target": args.qdm_target}, truth, t0)


if __name__ == "__main__":
    main()
