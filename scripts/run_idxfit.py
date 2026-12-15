"""idxfit: score-trained warp emulator on the full-resolution LOSO harness (stride-4 land cells).

Pipeline (src/climx/idxfit.py, experiments/idxfit/PLAN.md): bank of real training years drawn with a GMT
kernel -> parametric per-cell x month warp to the target forcing -> exact indices per realization ->
unweighted mean. The warp starts at a moment fit and is trained through the indices on the training
scenarios. Everything runs on one GPU. Scoring is run_tformer.score_and_save (same scorer, hard cohort and
ocean fill as every run in experiments/tformer/LEADERBOARD.md).

Modes
  final   fit on historical + both training SSPs, render the held-out fold, score      -> runs/<name>/<fold>/
          (--amp x first runs the inner tasks to choose the response amplitude)
  inner   the two training-only tasks (fit on historical + one training SSP, score the other) at the
          epochs in --score-epochs; this is where epochs / kernel / amplitude are chosen -> runs/<name>/<fold>/inner.json
  verify  torch index code vs climx.indices.annual_indices on one rendered realization

Run names (experiments/idxfit/README.md has the table):
  idxfit_<spec>_bank<y0>_h<h>_<mom|ix<E>>[_lr<a>][_tau<t>][_wd<w>][_amp<k>][_pen<l>]_n<R>_gmtsm21_cal364_s<seed>

Usage
  uv run python scripts/run_idxfit.py --mode final --fold ssp126 --epochs 0
  uv run python scripts/run_idxfit.py --mode inner --fold ssp126 --epochs 20 --score-epochs 0,5,10,20
  --smoke: 300 cells, 3 realizations, outputs/smoke_runs/idxfit (plumbing only)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import full_loso as FL  # noqa: E402
import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import analog as AN  # noqa: E402
from climx import idxfit as IX  # noqa: E402
from climx import poolresp as PRS  # noqa: E402
from climx import sampler as PS  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx import tdep as TQ  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

N_HIST, N_ALL = R.N_HIST, TD.N_ALL
ALL_VARS = IX.TEMP_VARS + ("pr",)
HARD_COHORT = Path("experiments/roggi/hard_cells_full_stride4.json")
LOG_PR_EPS = 0.05      # mm/day added inside the log of monthly-mean pr for the moment fit
FIT_CELL_BLOCKS = 8    # the moment fit handles the cells in this many blocks (GPU memory)
RENDER_CHUNK = 11      # target years warped at once in render (GPU memory)
DRAW_G: dict | None = None   # --draw-g: {"mode", "gsm", "P"}
ORACLE: dict | None = None   # --oracle (analysis only): see main(); never set for results or submissions
PR_GRID = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)   # mm/day thresholds of the precipitation oracle
ORACLE_PR_CODE = {"both": "pr", "freq": "prfq", "int": "prin"}   # --oracle-pr-parts -> run-dir suffix


def oracle_pr_combos(args) -> list[tuple[str, int]]:
    """(part, window) pairs of the split precipitation oracle (N-04); [("both", --oracle-win)] by default."""
    parts = [p.strip() for p in args.oracle_pr_parts.split(",") if p.strip()]
    wins = [int(w) for w in args.oracle_pr_wins.split(",") if w.strip()] or [args.oracle_win]
    if not parts or any(p not in ORACLE_PR_CODE for p in parts) or any(w < 1 or w % 2 == 0 for w in wins):
        raise ValueError(f"--oracle-pr-parts {args.oracle_pr_parts!r} / --oracle-pr-wins {args.oracle_pr_wins!r}: "
                         f"parts from {sorted(ORACLE_PR_CODE)}, odd windows")
    if (parts != ["both"] or args.oracle_pr_wins) and not (args.oracle and args.oracle_kind == "pr"):
        raise ValueError("--oracle-pr-parts / --oracle-pr-wins need --oracle --oracle-kind pr")
    return [(p, w) for w in wins for p in parts]
PRQD: dict | None = None   # --pr-warp qd: fitted precipitation quantile lines (set by fit_warp)
TILT = 0.0              # --tilt: balanced-donor tilt with this effective-donor-years floor (0 = off)
ANCHOR = "off"          # --anchor: shared-start anchor on the early target years (off / year / month)
GSL_FLOOR = False      # --gsl-floor: tas floored just above 5 C in cells whose GSL is saturated in every training-SSP year
DTRAER = 0.0           # --dtr-aer s: annual DTR correction toward a [g, lnCO2, gSO2] regression (0 = off)
SPEC = ""              # the run's --spec (feature columns for --dtr-aer)
DTR_MODE = "cell"      # --dtr-aer-mode: cell (v1, per-cell OLS minus the warp) / reg (v2, regional EB-shrunk aerosol term) /
                       # res (v3: reg fitted on the warp-residual DTR, target gSO2 clipped to the training range) / restn (v3, tasmin half only) /
                       # warp (v4: the warp's own per-cell aerosol DTR coefficients replaced by their AR6-region means, targets tapered)
                       # own (v5: DTR as its own response, per AR6 region on [1, g, lnCO2, gSO2], replacing the warp's implied DTR)
DTR_TAPER = 0.25       # v4 / v5 taper width
LF_EOF = 0             # --lf-eof k (error-budget formulation 2): remove k low-frequency internal modes from the response-fit targets (0 = off)
LF_EOF_SRC = "hist"    # --lf-eof-src hist|ssp: v1 modes from the hist run; v2 from the SSP runs, residual orthogonal to Ghat within each run
LF_EOF_S = 1.0         # --lf-eof-s: fraction of the mode fit removed (v2)
SCEN_NU_WARM = False   # --scen-nu-warm: apply the _scnu response only in each cell's 6 warmest months (v13 response elsewhere)
SCEN_NU = 0.0          # --scen-nu L (error-budget formulation 1): per-training-SSP intercept columns in the monthly-mean response fit, ridge L (0 = off)
GMT_NU = 0.0           # --gmt-nu L (B-01): training run's realized GMT minus forced Ghat as a nuisance column of the monthly-mean response fit, ridge L (0 = off)
RUN_BAL = 0.0          # --run-bal s (B-06): monthly-mean response fit rows weighted by n_run^-s (1 = every run contributes equally; 0 = off)
RUN_BAL_CTRL = ""      # gate controls only (scripts/idxfit_ivgate.py): "perm" = the same weights permuted over rows, "rev" = n_run^+s
DYNADJ: dict | None = None   # --dynadj k (C-31): {"k", "s"} remove the psl-circulation part of the response-fit targets (training rows only)
DTR_PEN = 0.0          # --dtr-pen L (probe #2 v6): own ridge strength for the DTR part of the monthly-mean response (0 = same as --pen) (standardized gSO2 units) beyond the training range
SUTR_FLOOR = False     # --sutr-floor: tasmax / tasmin floored just above 25 / 20 C in cells whose SU / TR is saturated likewise
BANK_THIN = 0          # --bank-thin N: donors only from bank years with year % N == 0 (density experiment)
TAIL_TNC = False       # --tail-tnc: own cold-tail slope for tasmin only (name _tailtnc)
KERNEL = "g"           # donor kernel: "g" = emulated GMT, "warp" = predicted warp size (--kernel)
RESP: dict | None = None  # --resp pool: {"cfg": PRS.PoolCfg} (set in main)
TDEP: dict | None = None  # --t-warp qd / --t-pers ar: forcing-dependent shape / persistence (fit_tdep, climx.tdep)
IC_YEARS = 10          # training: same-calendar-year rows of other SSPs are excluded for 2015..2014+IC_YEARS


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def n_days_of(u: np.ndarray) -> np.ndarray:
    """Real days of row u (year 1850 + u): 2014 and 2100 have 364 in the ClimX calendar."""
    return np.where((u == N_HIST - 1) | (u == N_ALL - 1), 364, 365)


class QBank:
    """One bank variable stored as int16 (half the GPU memory of float32); indexing decodes to float32.
    Temperatures: (K - 260) * 200, resolution 0.005 K, range 96-424 K. Precipitation: log1p(mm/day) * 4000,
    relative resolution 2.5e-4, up to ~3600 mm/day. `--bank-q` (name bank<y0>q)."""

    def __init__(self, shape: tuple[int, int, int], device: torch.device, is_pr: bool):
        self.q = torch.empty(shape, dtype=torch.int16, device=device)
        self.is_pr, self.shape = is_pr, shape

    def __setitem__(self, idx, x: torch.Tensor) -> None:
        y = torch.log1p(x.clamp_min(0)) * 4000.0 if self.is_pr else (x - 260.0) * 200.0
        if float(y.abs().max()) > 32767:
            raise ValueError("value outside the int16 bank range")
        self.q[idx] = y.round().to(torch.int16)

    def __getitem__(self, idx) -> torch.Tensor:
        y = self.q[idx].float()
        return torch.expm1(y / 4000.0) if self.is_pr else y / 200.0 + 260.0


@dataclass
class Ctx:
    F: RT.Fold
    device: torch.device
    phi: dict[str, torch.Tensor]                 # key -> (251, C, K) standardized features
    bank: dict                                   # var -> (Nb, 365, C) tensor, or QBank (int16) with the same indexing
    bank_seg: np.ndarray                         # (Nb,) 0 = historical, 1.. = index into F.train + 1
    bank_u: np.ndarray                           # (Nb,) row (year - 1850)
    bank_g: torch.Tensor                         # (Nb,) emulated GMT of the bank year
    bank_phi: torch.Tensor                       # (Nb, C, K)
    bank_truth: dict[str, torch.Tensor]          # index -> (Nb, C) the bank year's own true index
    bank_wn: dict[str, torch.Tensor]             # index -> (Nb, C) valid / (segment variance + floor)
    fit_x: torch.Tensor                          # (Rfit, C, K) features of the moment-fit rows
    fit_seg: np.ndarray                          # (Rfit,)
    fit_mm: dict[str, torch.Tensor]              # var -> (Rfit, 12, C) monthly means (pr: log(mean + eps))
    thr: dict[str, torch.Tensor]
    truth: dict[str, dict[str, np.ndarray]]
    w_cell: torch.Tensor                         # (C,) region-equal cos-lat weights, sum 1
    segs: list[str] = field(default_factory=list)  # segment names: ["hist", train0, train1]
    fit_u: np.ndarray | None = None              # (Rfit,) year index (0..250) of each moment-fit row
    fit_nu: np.ndarray | None = None             # (Rfit,) `_gnu`: realized GMT minus forced Ghat of each moment-fit row's own run
    fit_psl: torch.Tensor | None = None          # (Rfit, 12, P) `_dynadj`: monthly-mean psl (hPa) of each moment-fit row, coarse grid
    psl_w: torch.Tensor | None = None            # (P,) `_dynadj`: cos-lat weights of the psl grid, sum 1
    t_cut: int = 0                               # --inner-t: training-SSP rows with year index >= t_cut are invisible (0 = off)

    def use_mask(self, keys: list[str], seg: np.ndarray) -> np.ndarray:
        ids = [0] + [self.segs.index(k) for k in keys]
        m = np.isin(seg, ids)
        if self.t_cut:
            # `--inner-t`: every fit / bank row selection goes through here, so truncation is enforced in one place
            if seg is self.fit_seg:
                u = self.fit_u
            elif seg is self.bank_seg:
                u = self.bank_u
            else:
                raise ValueError("use_mask under --inner-t needs ctx.fit_seg or ctx.bank_seg")
            m &= (seg == 0) | (u < self.t_cut)
        return m

    def seg_keep(self, keys: list[str]) -> np.ndarray:
        """Row mask over a concatenation of FULL per-segment arrays (hist 165 + 86 per key, in ["hist"] + keys order)."""
        if not self.t_cut:
            return np.ones(N_HIST + 86 * len(keys), bool)
        return np.concatenate([np.ones(N_HIST, bool)] + [np.arange(N_HIST, N_ALL) < self.t_cut for _ in keys])


def var_weights(idx: torch.Tensor) -> torch.Tensor:
    """(Y, C) index series of one scenario segment -> (Y, C) loss weights valid / (var + floor): the metric's
    per-cell 1 / truth variance, zero where the metric masks the cell (var <= 1e-6), with the 25th percentile
    of the valid variances as a floor so near-constant cells do not dominate the gradient."""
    var = idx.var(dim=0, unbiased=False)
    valid = var > 1e-6
    floor = torch.quantile(var[valid], 0.25) if bool(valid.any()) else var.new_tensor(1.0)
    return (valid / (var + floor))[None].expand_as(idx)


GHG_SEP_COLS = 2   # sqrt CH4, sqrt N2O


def ghg_sep_extend(F: RT.Fold, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`--ghg-sep`: append sqrt(CH4) and sqrt(N2O) (global annual concentrations, shapes as the reference family's
    `ghgsep` code) as the LAST two feature columns, so CH4 / N2O get responses separate from lnCO2 (already in `co2`).
    Appending keeps every existing column index (gaer / co2 lookups) unchanged."""
    out = {}
    for k, v in raw.items():
        forc = TD.combined_forcing(F.full_cache, k)
        extra = np.stack([np.sqrt(forc["CH4"]), np.sqrt(forc["N2O"])], axis=-1)            # (251, 2)
        if extra.shape[0] != v.shape[0]:
            raise ValueError(f"--ghg-sep {k}: forcing has {extra.shape[0]} years, features {v.shape[0]}")
        out[k] = np.concatenate([v, np.broadcast_to(extra[:, None, :], (v.shape[0], v.shape[1], GHG_SEP_COLS))], axis=-1)
    return out


def ghg_sep_scale(sd: np.ndarray, mult: float) -> np.ndarray:
    """`--ghg-sep m`: the two GHG columns are standardized, then divided by sqrt(m). A ridge penalty lam on the
    standardized column becomes lam * m on the original one (beta' = sqrt(m) beta), so m multiplies the penalty of those
    columns in every ridge / pooled fit that uses the features, without touching their penalty plumbing. The columns are
    strongly collinear with lnCO2, hence the shrinkage; m is chosen on rendered inner tasks."""
    if not mult > 0:
        raise ValueError(f"--ghg-sep needs a penalty multiplier > 0, got {mult}")
    out = sd.copy()
    out[..., -GHG_SEP_COLS:] = out[..., -GHG_SEP_COLS:] * math.sqrt(mult)
    return out


def build_ctx(args, F: RT.Fold, device: torch.device) -> Ctx:
    n = F.n_cells
    t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    # features: the shift model's raw predictors, standardized on the fold's training rows
    raw = RT.shift_X(F, args.spec)
    if args.ghg_sep is not None:
        raw = ghg_sep_extend(F, raw)
    rows = TD.train_rows(F.train)
    xr = np.stack([raw[k][u] for k, u in rows])
    mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
    if args.ghg_sep is not None:
        sd = ghg_sep_scale(sd, args.ghg_sep)
    phi = {k: t((v - mu) / sd) for k, v in raw.items()}
    segs = ["hist"] + list(F.train)
    b0 = args.bank_start - 1850
    if not 0 <= b0 < N_HIST:
        raise ValueError(f"--bank-start {args.bank_start} outside 1850-2014")
    n_bank = (N_HIST - b0) + 86 * len(F.train)
    bank_t = {v: (QBank((n_bank, 365, n), device, v == "pr") if args.bank_q else torch.empty(n_bank, 365, n, device=device))
              for v in ALL_VARS}   # filled in place (GPU memory)
    fit_mm: dict[str, list[torch.Tensor]] = {v: [] for v in ALL_VARS}
    pos = 0
    for si, seg in enumerate(segs):
        y0 = b0 if si == 0 else 0
        for v in ALL_VARS:
            src = np.load(F.cache / f"daily_{seg}_{v}.npy", mmap_mode="r")
            for c0 in range(0, src.shape[0], 32):
                a = t(src[c0:c0 + 32, :, :n])
                mm = IX.monthly_mean(a)
                fit_mm[v].append(torch.log(mm + LOG_PR_EPS) if v == "pr" else mm)
                lo = max(c0, y0)
                if lo < c0 + len(a):
                    bank_t[v][pos + lo - y0: pos + c0 + len(a) - y0] = a[lo - c0:]
                del a
        pos += (N_HIST - b0) if si == 0 else 86
        log(f"  loaded {seg}")
    bank_seg = np.concatenate([np.zeros(N_HIST - b0, int)] + [np.full(86, i + 1) for i in range(len(F.train))])
    bank_u = np.concatenate([np.arange(b0, N_HIST)] + [np.arange(N_HIST, N_ALL)] * len(F.train))
    key_of = lambda s: F.train[0] if s == 0 else F.train[s - 1]  # noqa: E731
    bank_g = t(np.array([F.ghat[key_of(s)][u] for s, u in zip(bank_seg, bank_u)]))
    bank_phi = torch.stack([phi[key_of(s)][u] for s, u in zip(bank_seg, bank_u)])
    fit_seg = np.concatenate([np.zeros(N_HIST, int)] + [np.full(86, i + 1) for i in range(len(F.train))])
    fit_u = np.concatenate([np.arange(N_HIST)] + [np.arange(N_HIST, N_ALL)] * len(F.train))
    fit_x = torch.stack([phi[key_of(s)][u] for s, u in zip(fit_seg, fit_u)])

    deploy = F.fold == "ssp245"
    if deploy:   # no truth files for this cell set / scenario: thresholds from the cache, indices computed below
        zt = np.load(F.cache / "thr_cells.npz")
        thr_np, truth = {k: zt[k] for k in zt.files}, {}
    else:
        thr_np, truth = RT.load_truth_thr(F)
    thr = {k: t(v[:, :n]) for k, v in thr_np.items()}
    # the bank years' own indices: SSP rows from the scorer's truth files, historical rows computed here
    # (deployment fold: all rows computed here, and `truth` holds the training SSPs' computed indices on the land cells)
    own_rows = np.arange(n_bank) if deploy else np.flatnonzero(bank_seg == 0)
    nd_h = torch.as_tensor(n_days_of(bank_u[own_rows]), device=device)
    chunks: list[dict[str, torch.Tensor]] = []
    seg_blocks = [c for si in np.unique(bank_seg[own_rows])     # per segment (consecutive years), chunked: GPU memory
                  for c in torch.as_tensor(np.flatnonzero(bank_seg[own_rows] == si), device=device).split(RENDER_CHUNK)]
    for c in seg_blocks:
        hr = torch.as_tensor(own_rows, device=device)[c]
        part = IX.hard_temp_indices(bank_t["tasmax"][hr], bank_t["tasmin"][hr], bank_t["tas"][hr], thr, nd_h[c])
        part.update(IX.hard_pr_indices(bank_t["pr"][hr], thr, nd_h[c], continuous=True))
        chunks.append(part)
    own_idx = {k: torch.cat([q[k] for q in chunks]) for k in chunks[0]}
    del chunks
    bank_truth, bank_wn = {}, {}
    for k in INDEX_ORDER:
        if deploy:
            parts = [own_idx[k][torch.as_tensor(np.flatnonzero(bank_seg == si), device=device)] for si in range(len(segs))]
        else:
            parts = [own_idx[k]] + [t(truth[s][k][:, F.land_idx]) for s in F.train]
        bank_truth[k], bank_wn[k] = torch.cat(parts), torch.cat([var_weights(p) for p in parts])
        if deploy:
            for si, sname in enumerate(segs[1:], start=1):
                truth.setdefault(sname, {})[k] = parts[si].cpu().numpy()
    w_cell = t(F.w / F.w.sum())
    return Ctx(F=F, device=device, phi=phi, bank=bank_t, bank_seg=bank_seg, bank_u=bank_u, bank_g=bank_g,
               bank_phi=bank_phi, bank_truth=bank_truth, bank_wn=bank_wn, fit_x=fit_x, fit_seg=fit_seg,
               fit_mm={v: torch.cat(x) for v, x in fit_mm.items()}, thr=thr, truth=truth, w_cell=w_cell, segs=segs,
               fit_u=fit_u, t_cut=(N_HIST + args.inner_t - 2015 + 1) if args.inner_t else 0)


# ------------------------------------------------------------------ moment fit (the starting point)
@torch.no_grad()
def fit_moments(ctx: Ctx, keys: list[str], pen_extra: float, asym: bool, level: str, tail: bool = False,
                pool: float | None = None, pen_s: float | None = None, pool_shape: float | None = None) -> IX.Warp:
    """Warp initialised from monthly-mean / log-std ridge fits on historical + `keys`.
    The first feature (Ghat) is unpenalized, the others carry `pen_extra` (relative to the row count)."""
    n_c, n_k = ctx.F.n_cells, ctx.fit_x.shape[2]
    pen = torch.full((n_k,), pen_extra, device=ctx.device)
    pen[0] = 0.0
    # scale / tail-slope fits: same penalties unless --pen-s sets one for ALL their features (Ghat included)
    pen_sc = pen if pen_s is None else torch.full((n_k,), pen_s, device=ctx.device)
    fr = torch.as_tensor(np.flatnonzero(ctx.use_mask(keys, ctx.fit_seg)), device=ctx.device)
    br = torch.as_tensor(np.flatnonzero(ctx.use_mask(keys, ctx.bank_seg)), device=ctx.device)
    region = torch.as_tensor(np.unique(ctx.F.region, return_inverse=True)[1], dtype=torch.long, device=ctx.device)
    if pool_shape is None:
        shape_fit = lambda y: IX.ridge_per_cell(phi_b, y, pen_sc)  # noqa: E731
    else:
        # `_poolsh<p>`: anomaly-scale / tail-slope responses shared by the cells of an AR6 region (penalty p)
        shape_fit = lambda y: IX.pooled_ridge(phi_b, y, torch.full_like(pen, pool_shape), region)[:, region]  # noqa: E731
    a_pool = None
    if pool is None:
        a = mean_response(ctx, fr, pen)
    else:
        # `_pool<p>`: mean-response coefficients shared per AR6 region (penalty p) + shrunk per-cell deviations
        fits = [IX.hier_ridge(ctx.fit_x[fr], ctx.fit_mm[v][fr], pen, region, torch.full_like(pen, pool))
                for v in IX.TEMP_VARS]
        a, a_pool = torch.stack([f[0] for f in fits]), torch.stack([f[1] for f in fits])
        a_eff = a + a_pool[:, :, region]
    clim0 = torch.empty(3, 365, n_c, device=ctx.device)
    s = torch.empty((2 if asym else 1,) + tuple(a.shape), device=ctx.device)
    t_fit = torch.zeros((2,) + tuple(a.shape), device=ctx.device)
    sd0 = torch.ones(3, 12, n_c, device=ctx.device)
    moy = torch.as_tensor(IX.MONTH_OF_DOY, device=ctx.device)
    phi_b = ctx.bank_phi[br]
    # cells in blocks (GPU memory); the region-pooled shape fit needs all cells of a region at once
    n_blk = 1 if pool_shape is not None else FIT_CELL_BLOCKS
    blocks = [c for c in torch.arange(n_c, device=ctx.device).tensor_split(n_blk) if len(c)]
    log_l0 = torch.empty(12, n_c, device=ctx.device)
    for cs in blocks:
        lo, hi = int(cs[0]), int(cs[-1]) + 1
        phi_c = phi_b[:, lo:hi]
        fit_c = (lambda y: IX.ridge_per_cell(phi_c, y, pen_sc)) if pool_shape is None else shape_fit  # noqa: E731
        for i, v in enumerate(IX.TEMP_VARS):
            a_c = (a[i] if a_pool is None else a_eff[i])[:, lo:hi]
            resid = ctx.bank[v][(br, slice(None), slice(lo, hi))] - torch.einsum("mck,bck->bmc", a_c, phi_c)[:, moy]
            clim0[i, :, lo:hi] = IX.circular_smooth(resid.mean(0), 31)
            resid -= clim0[i, :, lo:hi]
            if tail:
                # knots at +-1 anomaly sd of the cell-month; S from the clipped core, T from the mean tail excess
                sd_c = IX.monthly_rms(resid).pow(2).mean(0).sqrt().clamp_min(0.05)
                sd0[i, :, lo:hi] = sd_c
                core = torch.maximum(torch.minimum(resid, sd_c[moy]), -sd_c[moy])
                s[0, i, :, lo:hi] = fit_c(torch.log(IX.monthly_rms(core).clamp_min(0.05)))
                del core
                for ti, side in enumerate((1, -1)):
                    exc = IX.monthly_excess(resid, sd_c, side)
                    t_fit[ti, i, :, lo:hi] = fit_c(torch.log(exc + 0.02 * sd_c))
            else:
                for hi_, side in enumerate((1, -1) if asym else (0,)):
                    s[hi_, i, :, lo:hi] = fit_c(torch.log(IX.monthly_rms(resid, side).clamp_min(0.05)))
                if TAIL_TNC and v == "tasmin":
                    # `_tailtnc`: the body keeps the ordinary scale fit; days colder than -1 anomaly sd of the cell-month
                    # get their own forcing response, fitted like `_tail` on the mean excess below the knot
                    sd_c = IX.monthly_rms(resid).pow(2).mean(0).sqrt().clamp_min(0.05)
                    sd0[i, :, lo:hi] = sd_c
                    t_fit[1, i, :, lo:hi] = fit_c(torch.log(IX.monthly_excess(resid, sd_c, -1) + 0.02 * sd_c))
            del resid
        pr = ctx.bank["pr"][(br, slice(None), slice(lo, hi))]
        wet = pr >= 1
        for m in range(12):
            sl = slice(IX.MONTH_STARTS[m], IX.MONTH_STARTS[m + 1])
            cnt = wet[:, sl].sum((0, 1))
            tot = torch.where(wet[:, sl], pr[:, sl].clamp_min(1.0).log(), torch.zeros_like(pr[:, sl])).sum((0, 1))
            log_l0[m, lo:hi] = torch.where(cnt >= 5, tot / cnt.clamp_min(1), torch.full_like(tot, math.log(3.0)))
        del pr, wet
    group = torch.zeros(n_c, dtype=torch.long, device=ctx.device)
    if level in ("region", "both") or a_pool is not None:
        group = region
    if TAIL_TNC:
        if asym or tail:
            raise ValueError("_tailtnc is not combined with asym / tail")
        i_tn = IX.TEMP_VARS.index("tasmin")
        t_cold = t_fit[1, i_tn].clone()
        t_fit = s[0][None].repeat(2, 1, 1, 1, 1)      # tail slopes = body slopes: the map is the ordinary one ...
        t_fit[1, i_tn] = t_cold                        # ... except below the cold knot of tasmin
    warp = IX.Warp(n_c, n_k, clim0, log_l0, group, asym, sd0 if (tail or TAIL_TNC) else None)
    warp.cold_cap = TAIL_TNC == "b"
    warp.A.copy_(a)
    warp.S.copy_(s)
    warp.T.copy_(t_fit)
    if a_pool is not None:
        warp.Ar.copy_(a_pool)
    warp.P.copy_(IX.ridge_per_cell(ctx.fit_x[fr], ctx.fit_mm["pr"][fr], pen))
    torch.cuda.empty_cache()
    return warp


@torch.no_grad()
def mean_response(ctx: Ctx, fr: torch.Tensor, pen: torch.Tensor, cfg: "PRS.PoolCfg | None" = None,
                  info: dict | None = None) -> torch.Tensor:
    """(3, 12, C, K) monthly-mean temperature response coefficients from the moment-fit rows `fr`.
    Default: per-cell ridge. `--resp pool` (global RESP, or an explicit cfg): one coefficient net shared by all cells
    (climx.poolresp), trained on the same rows' per-cell sufficient statistics."""
    cfg = cfg if cfg is not None else (RESP["cfg"] if RESP is not None else None)
    x = ctx.fit_x[fr]
    n_k = x.shape[2]
    if SCEN_NU:
        # `_scnu<L>`: one nuisance intercept per training SSP run (hist is the reference level). Each single-member run's own
        # slow internal anomaly (its 86-y mean) is absorbed there instead of leaking into the forcing coefficients
        # (co2 / gaer / aer / gslow separate the scenarios). Dropped at prediction time (coefficients [:n_k] only).
        if DTR_PEN:
            raise ValueError("--scen-nu and --dtr-pen are not combined")
        seg = ctx.fit_seg[fr.cpu().numpy()]
        ssps = [s for s in np.unique(seg) if s != 0]
        if not ssps:
            raise ValueError("--scen-nu: no SSP rows in the fit")
        # indicators standardized to unit variance over the fit rows, so L (and poolshr's lam) are on the features' scale
        ind = np.stack([(seg == s).astype(np.float64) for s in ssps], 1)
        ind = torch.as_tensor((ind / ind.std(0, keepdims=True)).astype(np.float32), device=x.device)              # (R, S)
        x = torch.cat([x, ind[:, None, :].expand(-1, x.shape[1], -1)], 2)
        pen = torch.cat([pen, torch.full((len(ssps),), SCEN_NU, device=pen.device, dtype=pen.dtype)])
    if GMT_NU:
        # `_gnu<L>` / `_gnus<W>x<L>` (B-01): the run's own global internal variability (realized GMT minus the forced fit,
        # optionally W-y smoothed within the run) as one nuisance column with a per-cell coefficient; dropped at prediction
        # time (coefficients [:n_k] only), i.e. set to 0 for the target. Standardized over the fit rows (L on the features' scale).
        if ctx.fit_nu is None:
            raise ValueError("--gmt-nu needs ctx.fit_nu (gmt_nuisance)")
        nu = ctx.fit_nu[fr.cpu().numpy()].astype(np.float64)
        nu = (nu - nu.mean()) / max(nu.std(), 1e-9)
        x = torch.cat([x, torch.as_tensor(nu.astype(np.float32), device=x.device)[:, None, None].expand(-1, x.shape[1], 1)], 2)
        pen = torch.cat([pen, torch.full((1,), GMT_NU, device=pen.device, dtype=pen.dtype)])
    w_row = run_weights(ctx.fit_seg[fr.cpu().numpy()], x.device) if RUN_BAL else None
    ys = [ctx.fit_mm[v][fr] for v in IX.TEMP_VARS]
    if DYNADJ:
        ys = dyn_adjust(ctx, fr, ys, pen[:n_k], info)
    if LF_EOF:
        ys = lf_eof_clean(ctx, fr, ctx.fit_x[fr], ys, pen[:n_k], LF_EOF, info)
    pen_d = None
    if DTR_PEN:
        # `_dtrpen<L>` (probe #2 v6): the tasmax / tasmin fit re-parameterized as mean M = (tx + tn) / 2 and DTR D = tx - tn,
        # each with its own ridge strength. Linear ridge => M keeps exactly the current fit; D is refitted with the
        # non-Ghat penalties scaled to L (Ghat stays unpenalized, as for every response).
        pen_d = torch.where(pen > 0, torch.full_like(pen, DTR_PEN), pen)
    warm = None
    if SCEN_NU and SCEN_NU_WARM:
        # `_scnuw<L>`: per cell, the 6 months with the warmest training-mean tas take the nuisance-cleaned response,
        # the other 6 keep the plain fit (the scnu / DTR arms gain on warm-season indices and lose on cold-season ones)
        mt = ys[0].mean(0)                                                                         # (12, C)
        warm = mt >= mt.sort(0).values[6:7]                                                        # top 6 of 12
    if cfg is None:
        a = torch.stack([IX.ridge_per_cell(x, y, pen, w_row) for y in ys])[..., :n_k].contiguous()
        if warm is not None:
            a0 = torch.stack([IX.ridge_per_cell(ctx.fit_x[fr], y, pen[:n_k]) for y in ys])
            a = torch.where(warm[None, :, :, None], a, a0)
        if pen_d is not None:
            d = IX.ridge_per_cell(ctx.fit_x[fr], ctx.fit_mm["tasmax"][fr] - ctx.fit_mm["tasmin"][fr], pen_d)
            m = 0.5 * (a[1] + a[2])
            a[1], a[2] = m + 0.5 * d, m - 0.5 * d
        return a
    desc, region = pool_inputs(ctx)
    st = PRS.suff_stats(ctx.fit_x[fr], ys, pen[:n_k], w=w_row)
    with torch.enable_grad():
        a, inf = PRS.fit_pooled(st, desc, region, ctx.w_cell, cfg)
    log(f"  pooled response {inf['cfg']}: loss {inf['loss']:.5f} vs per-cell ridge {inf['ridge_floor']:.5f}, "
        f"R2 of the Ghat coefficient vs per-cell {inf['r2_ghat_vs_cell']:.3f}, {inf['n_params']} parameters")
    if pen_d is not None and not cfg.shrink:
        raise ValueError("--dtr-pen needs the per-cell ridge or --resp poolshr (a pure shared model has no per-cell DTR fit)")
    if cfg.shrink:
        # `s<lam>`: per-cell deviations from the shared model, shrunk toward it (a hierarchical prior, not a rank cut)
        prior = a
        a0 = PRS.shrink_to_prior(st, prior, pen[:n_k], cfg.shrink) if warm is not None else None
        if x.shape[2] > n_k:   # shrink with the nuisance columns (_scnu / _gnu) in the per-cell fit; their prior mean is 0
            del st
            st = PRS.suff_stats(x, ys, pen, w=w_row)
            prior = torch.cat([prior, torch.zeros(*prior.shape[:-1], x.shape[2] - n_k, device=prior.device, dtype=prior.dtype)], -1)
        a = PRS.shrink_to_prior(st, prior, pen, cfg.shrink)[..., :n_k].contiguous()
        if a0 is not None:
            a = torch.where(warm[None, :, :, None], a, a0)
            log(f"  scnu warm-months only: {int(warm.sum())} of {warm.numel()} cell-months take the nuisance-cleaned response")
            del a0
        if pen_d is not None:
            st_d = PRS.Stats(G=st.G, b=(st.b[1] - st.b[2])[None], s2=st.s2[:1], clim=st.clim[:1], sd=st.sd[:1], n_rows=st.n_rows)
            d = PRS.shrink_to_prior(st_d, (prior[1] - prior[2])[None], pen_d, cfg.shrink)[0]
            m = 0.5 * (a[1] + a[2])
            a[1], a[2] = m + 0.5 * d, m - 0.5 * d
        inf["cfg"] = cfg.tag()
    if info is not None:
        info.update(inf)
    del st
    torch.cuda.empty_cache()   # the net's activations otherwise stay reserved next to the bank (shared GPU)
    return a


def run_weights(seg: np.ndarray, device: torch.device) -> torch.Tensor:
    """`_rbw<s>` (B-06): (R,) row weights n_run^-s with mean 1 over the rows, n_run = the row count of the row's run
    segment (hist 165, each SSP 86): s = 1 gives every run the same total weight (hist is ~49% of the rows otherwise).
    RUN_BAL_CTRL (gate controls only): "perm" permutes the same weights over the rows (seeded), "rev" uses n_run^+s."""
    _, inv, cnt = np.unique(seg, return_inverse=True, return_counts=True)
    w = cnt[inv].astype(np.float64) ** (RUN_BAL if RUN_BAL_CTRL == "rev" else -RUN_BAL)
    if RUN_BAL_CTRL == "perm":
        w = np.random.default_rng(12345).permutation(w)
    elif RUN_BAL_CTRL not in ("", "rev"):
        raise ValueError(f"RUN_BAL_CTRL {RUN_BAL_CTRL!r}")
    return torch.as_tensor(w / w.mean(), dtype=torch.float32, device=device)


GMT_FULL_FILES = {"hist": ("hist_train_1850_1931", "hist_train_1932_2014"), "ssp126": ("train_ssp126",),
                  "ssp370": ("train_ssp370",), "ssp585": ("train_ssp585",)}


def gmt_full(full_cache: Path) -> dict[str, np.ndarray]:
    """Annual cos-lat weighted global-mean tas (K) of the FULL-resolution training runs (data/full_cache band memmaps;
    hist 165 years, each SSP 86), cached in <full_cache>/gmt_full.npz. Training data only."""
    path = full_cache / "gmt_full.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    cal = json.loads((full_cache / "calendar.json").read_text())
    lat = np.linspace(-90.0, 90.0, 192)          # NorESM2-MM 192-row grid, ascending (calendar.json lat_first / lat_last)
    out = {}
    for run, files in GMT_FULL_FILES.items():
        parts = []
        for fn in files:
            if abs(cal[fn]["lat_first"] + 90) > 1e-6 or abs(cal[fn]["lat_last"] - 90) > 1e-6:
                raise ValueError(f"{fn}: unexpected latitude range")
            a = np.load(full_cache / f"{fn}_tas.f32", mmap_mode="r")                    # (16, T, 12 * 288)
            n_b, n_t, n_bc = a.shape
            wl = np.cos(np.deg2rad(lat)).reshape(n_b, n_bc // 288)                     # (16, 12)
            w = np.repeat(wl, 288, axis=1)                                             # (16, 3456)
            daily = np.zeros(n_t)
            for b in range(n_b):
                daily += np.asarray(a[b], np.float64) @ w[b]
            daily /= w.sum()
            yr = np.asarray(cal[fn]["year"])
            uy = np.unique(yr)
            parts.append(np.array([daily[yr == y].mean() for y in uy]))
        out[run] = np.concatenate(parts)
    np.savez(path, **out)
    return out


def gmt_nuisance(ctx: Ctx, full_cache: Path, sm: int) -> np.ndarray:
    """`_gnu` (B-01): (Rfit,) per moment-fit row, the row's own run's realized annual GMT minus its forced fit
    alpha + beta * Ghat (affine fit over the fold's training rows: removes the full-resolution vs emulator-target level
    and scale mismatch), optionally smoothed with a centred `sm`-year running mean within each run (truncated edges)."""
    F = ctx.F
    g = gmt_full(full_cache)
    key_of = lambda s: F.train[0] if s == 0 else F.train[s - 1]  # noqa: E731
    real = np.array([g["hist"][u] if s == 0 else g[ctx.segs[s]][u - N_HIST] for s, u in zip(ctx.fit_seg, ctx.fit_u)])
    gh = np.array([F.ghat[key_of(s)][u] for s, u in zip(ctx.fit_seg, ctx.fit_u)])
    beta, alpha = np.polyfit(gh, real, 1)
    nu = real - (alpha + beta * gh)
    if sm:
        out = np.empty_like(nu)
        for sg in np.unique(ctx.fit_seg):
            idx = np.flatnonzero(ctx.fit_seg == sg)
            n = len(idx)
            cs = np.concatenate([[0.0], np.cumsum(nu[idx])])
            lo, hi = np.clip(np.arange(n) - sm // 2, 0, n), np.clip(np.arange(n) + sm // 2 + 1, 0, n)
            out[idx] = (cs[hi] - cs[lo]) / (hi - lo)
        nu = out
    log(f"  gmt nuisance (sm {sm}): forced fit {alpha:+.3f} + {beta:.3f} Ghat; nu sd per run "
        + ", ".join(f"{ctx.segs[s]} {nu[ctx.fit_seg == s].std():.3f}" for s in np.unique(ctx.fit_seg)) + " K")
    return nu


PSL_COARSE = 2   # data/full_cache/psl_monthly_* are 96 x 144 (2x2 of the model grid); a further 2x2 here -> 48 x 72


def load_fit_psl(ctx: Ctx, full_cache: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """`_dynadj` (C-31): (Rfit, 12, P) monthly-mean psl of each moment-fit row (scripts/psl_monthly_convert.py; training
    runs only) and (P,) cos-lat weights, sum 1."""
    runs = {}
    for run, files in GMT_FULL_FILES.items():
        a = np.concatenate([np.load(full_cache / f"psl_monthly_{fn}.npy") for fn in files])          # (Y, 12, 96, 144)
        y_, m_, la, lo = a.shape
        runs[run] = a.reshape(y_, m_, la // PSL_COARSE, PSL_COARSE, lo // PSL_COARSE, PSL_COARSE).mean((3, 5)).reshape(y_, m_, -1)
    rows = np.stack([runs["hist"][u] if s == 0 else runs[ctx.segs[s]][u - N_HIST] for s, u in zip(ctx.fit_seg, ctx.fit_u)])
    lat96 = np.linspace(-90.0, 90.0, 192).reshape(96, 2).mean(1)
    latc = lat96.reshape(-1, PSL_COARSE).mean(1)
    w = np.repeat(np.cos(np.deg2rad(latc)), 144 // PSL_COARSE)
    return (torch.as_tensor(rows.astype(np.float32), device=ctx.device),
            torch.as_tensor((w / w.sum()).astype(np.float32), device=ctx.device))


SEASON_OF_MONTH = (0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0)   # DJF, MAM, JJA, SON (December with Jan / Feb)


@torch.no_grad()
def dyn_adjust(ctx: Ctx, fr: torch.Tensor, ys: list[torch.Tensor], pen: torch.Tensor, info: dict | None = None,
               shuffle_ctrl: bool = False) -> list[torch.Tensor]:
    """`_dynadj<k>[x<s>]` (C-31, dynamical adjustment; training rows only, psl is never used at prediction time):
      1. psl forced fit: per month x grid point, ridge of the monthly-mean psl on the cell-mean forcing features (same
         penalties as the response) over the fit rows; residual = circulation anomaly;
      2. per season (DJF / MAM / JJA / SON, its 3 months pooled), the k leading cos-lat weighted EOFs of the residual psl;
         PCs per row and month = projection of that month's residual on its season's modes;
      3. temperature residual of a first-pass per-cell ridge (same features / penalties), per variable x month x cell,
         regressed on that month's k PCs (least squares); s times the fitted circulation part is subtracted from the
         monthly-mean targets before the response fit.
    Logs (and stores in info) the weighted R2 of the residual on the PCs, annual and on the 21-y low-pass residual,
    with a 10-y block-shuffled PC control."""
    k, s_frac = int(DYNADJ["k"]), float(DYNADJ.get("s", 1.0))
    if ctx.fit_psl is None:
        raise ValueError("--dynadj needs ctx.fit_psl (load_fit_psl)")
    rows = fr.cpu().numpy()
    seg = ctx.fit_seg[rows]
    xg = ctx.fit_x[fr].mean(1)                                                                   # (R, K) global basis
    p = ctx.fit_psl[fr]                                                                          # (R, 12, P)
    n_r, _, n_p = p.shape
    bp = IX.ridge_per_cell(xg[:, None, :].expand(-1, n_p, -1), p, pen)                          # (12, P, K)
    xgc = (xg - xg.mean(0, keepdim=True))
    rp = (p - p.mean(0, keepdim=True)) - torch.einsum("rk,mpk->rmp", xgc, bp)                   # (R, 12, P)
    sw = ctx.psl_w.clamp_min(0).sqrt()
    pcs = torch.empty(n_r, 12, k, device=p.device)
    frac = []
    for sn in range(4):
        ms = [m for m in range(12) if SEASON_OF_MONTH[m] == sn]
        z = (rp[:, ms] * sw).reshape(-1, n_p).double()
        _, sv, vt = torch.linalg.svd(z - z.mean(0, keepdim=True), full_matrices=False)
        frac.append(float((sv[:k] ** 2).sum() / (sv ** 2).sum()))
        for m in ms:
            pcs[:, m] = ((rp[:, m] * sw).double() @ vt[:k].T).float()
    pcs = pcs / pcs.std(0, keepdim=True).clamp_min(1e-9)
    if shuffle_ctrl:   # control: 10-y blocks of PCs permuted within each run (same marginal, broken year alignment)
        rng = np.random.default_rng(777)
        perm = np.arange(n_r)
        for sg in np.unique(seg):
            idx = np.flatnonzero(seg == sg)
            blocks = [idx[i:i + 10] for i in range(0, len(idx), 10)]
            perm[idx] = np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])[:len(idx)]
        pcs = pcs[torch.as_tensor(perm, device=pcs.device)]
    out, r2a, r2l = [], [], []
    w = ctx.w_cell.double()
    for y in ys:
        b = IX.ridge_per_cell(ctx.fit_x[fr], y, pen)
        xc = ctx.fit_x[fr] - ctx.fit_x[fr].mean(0, keepdim=True)
        r = (y - y.mean(0, keepdim=True)) - torch.einsum("rck,mck->rmc", xc, b)                 # (R, 12, C)
        del b, xc
        pm = pcs.permute(1, 0, 2).double()                                                      # (12, R, k)
        gram = pm.transpose(1, 2) @ pm + 1e-6 * torch.eye(k, device=pm.device, dtype=pm.dtype)
        beta = torch.linalg.solve(gram, pm.transpose(1, 2) @ r.permute(1, 0, 2).double())      # (12, k, C)
        fit = (pm @ beta).permute(1, 0, 2)                                                      # (R, 12, C)
        r64 = r.double()
        r2a.append(float(1 - (w * (r64 - fit).pow(2).sum((0, 1))).sum() / (w * r64.pow(2).sum((0, 1))).sum()))
        lp_r, lp_f = lowpass_rows(r64, seg), lowpass_rows(fit, seg)
        r2l.append(float(1 - (w * (lp_r - lp_f).pow(2).sum((0, 1))).sum() / (w * lp_r.pow(2).sum((0, 1))).sum()))
        out.append((y.double() - s_frac * fit).to(y.dtype))
        del r, r64, fit, lp_r, lp_f
    log(f"  dynadj k={k} s={s_frac:g}{' SHUFFLED' if shuffle_ctrl else ''}: psl modes explain {', '.join(f'{f:.2f}' for f in frac)} "
        f"(DJF/MAM/JJA/SON) of residual psl; R2 of temperature residual on PCs (tas/tasmax/tasmin) annual "
        f"{', '.join(f'{v:.3f}' for v in r2a)}, 21-y low-pass {', '.join(f'{v:.3f}' for v in r2l)}")
    if info is not None:
        info["dynadj"] = {"k": k, "s": s_frac, "psl_frac": frac, "r2": r2a, "r2_lowpass": r2l, "shuffled": shuffle_ctrl}
    return out


def lowpass_rows(r: torch.Tensor, seg: np.ndarray, hw: int = 10) -> torch.Tensor:
    """Centred (2 hw + 1)-y running mean along rows within each run segment (truncated edges); r (R, ...)."""
    lp = torch.empty_like(r)
    for sg in np.unique(seg):
        idx = torch.as_tensor(np.flatnonzero(seg == sg), device=r.device)
        rs = r[idx]
        cs = torch.cat([torch.zeros_like(rs[:1]), torch.cumsum(rs, 0)])
        n = len(idx)
        lo, hi = np.clip(np.arange(n) - hw, 0, n), np.clip(np.arange(n) + hw + 1, 0, n)
        lp[idx] = (cs[hi] - cs[lo]) / torch.as_tensor(hi - lo, device=r.device, dtype=r.dtype).view(-1, *([1] * (r.dim() - 1)))
    return lp


def lf_eof_clean(ctx: Ctx, fr: torch.Tensor, x: torch.Tensor, ys: list[torch.Tensor], pen: torch.Tensor, k: int,
                 info: dict | None = None) -> list[torch.Tensor]:
    """`_lfeof<k>` (error-budget formulation 2): remove the k leading low-frequency INTERNAL modes from the monthly-mean
    targets before the response fit, so each single-member run's slow internal anomalies do not leak into the forcing
    coefficients. Training rows only:
      1. residual of a first-pass per-cell ridge (same features and penalties), per variable x month x cell;
      2. 21-y running mean of the residual within each run segment (hist, each SSP), edges with the truncated window;
      3. modes = leading EOFs (sqrt w_cell weighted) of the HIST segment's annual low-pass residual (mean over vars, months);
      4. every run's PCs = projection of its annual low-pass residual on the modes; per variable x month x cell, the
         low-pass residual's loading on the PCs (least squares) times the PCs is subtracted from the target."""
    seg = ctx.fit_seg[fr.cpu().numpy()]
    lps = []
    for y in ys:
        b = IX.ridge_per_cell(x, y, pen)                                                         # (12, C, K)
        r = (y - y.mean(0, keepdim=True)) - torch.einsum("rck,mck->rmc", x - x.mean(0, keepdim=True), b)
        lp = torch.empty_like(r)
        for sg in np.unique(seg):
            idx = np.flatnonzero(seg == sg)
            rs = r[torch.as_tensor(idx, device=r.device)]
            cs = torch.cat([torch.zeros_like(rs[:1]), torch.cumsum(rs.double(), 0)])
            n = len(idx)
            lo = np.clip(np.arange(n) - 10, 0, n); hi = np.clip(np.arange(n) + 11, 0, n)
            m = (cs[hi] - cs[lo]) / torch.as_tensor(hi - lo, device=r.device, dtype=torch.float64)[:, None, None]
            lp[torch.as_tensor(idx, device=r.device)] = m.to(r.dtype)
        lps.append(lp)
        del r, b
    z = sum(lp.double().mean(1) for lp in lps) / len(lps)                                     # (R, C) annual
    if LF_EOF_SRC == "ssp":
        # v2: within each run, project the annual low-pass residual off that run's (centred) Ghat per cell, so a slow
        # misfit that tracks warming is kept out of the modes; the run's own mean anomaly stays in
        gx = x[:, :, 0].double()
        for sg in np.unique(seg):
            ii = torch.as_tensor(np.flatnonzero(seg == sg), device=z.device)
            gc = gx[ii] - gx[ii].mean(0, keepdim=True)
            beta = (gc * (z[ii] - z[ii].mean(0, keepdim=True))).sum(0) / gc.pow(2).sum(0).clamp_min(1e-12)
            z[ii] = z[ii] - beta * gc
        src = np.flatnonzero(seg != 0)
    else:
        src = np.flatnonzero(seg == 0)
    sw = ctx.w_cell.double().clamp_min(0).sqrt()
    zh = z[torch.as_tensor(src, device=z.device)] * sw
    if zh.shape[0] < k + 1:
        raise ValueError(f"--lf-eof {k}: only {zh.shape[0]} source rows ({LF_EOF_SRC})")
    # v1 (hist) centres the modes on the hist mean; v2 (ssp) keeps each run's mean anomaly (uncentred SVD)
    _, sv, vt = torch.linalg.svd(zh - zh.mean(0, keepdim=True) if LF_EOF_SRC == "hist" else zh, full_matrices=False)
    pcs = (z * sw) @ vt[:k].T                                                                   # (R, k)
    frac = float((sv[:k] ** 2).sum() / (sv ** 2).sum())
    gram_inv = torch.linalg.inv(pcs.T @ pcs)
    out = []
    removed = []
    proj = (pcs @ gram_inv).T                                                                   # (k, R) float64
    pcs32, proj32 = pcs.to(ys[0].dtype), proj.to(ys[0].dtype)
    while lps:   # cell blocks in y's dtype: no full-size float64 copies (the GPU cap is shared with the bank)
        y, lp = ys[len(out)], lps.pop(0)
        o = torch.empty_like(y)
        ss = 0.0
        for c0 in range(0, y.shape[2], 1024):
            cs = slice(c0, c0 + 1024)
            fit = torch.einsum("rk,kmc->rmc", pcs32, torch.einsum("kr,rmc->kmc", proj32, lp[:, :, cs]))
            ss += float(fit.double().pow(2).sum())
            o[:, :, cs] = y[:, :, cs] - LF_EOF_S * fit
            del fit
        removed.append(math.sqrt(ss / y.numel()))
        out.append(o)
        del lp
    log(f"  lf-eof k={k} src={LF_EOF_SRC} s={LF_EOF_S:g}: source low-pass modes explain {frac:.3f} of the source annual low-pass residual variance; "
        f"rms removed per variable {', '.join(f'{v:.3f}' for v in removed)} K")
    if info is not None:
        info["lf_eof"] = {"k": k, "src": LF_EOF_SRC, "s": LF_EOF_S, "frac": frac, "rms_removed": removed}
    return out


def pool_inputs(ctx: Ctx) -> tuple[torch.Tensor, torch.Tensor]:
    F = ctx.F
    st = np.load(F.cache / "statics.npz")["x"][:F.n_cells]
    desc = torch.as_tensor(PRS.cell_descriptors(F.lat, F.lon, st), device=ctx.device)
    region = torch.as_tensor(np.unique(F.region, return_inverse=True)[1], dtype=torch.long, device=ctx.device)
    return desc, region


RESP_GRIDS = {   # candidates chosen on the two training-only inner tasks (never on the held-out fold)
    # `_resppool`: the shared model alone
    "pool": tuple(PRS.PoolCfg(hidden=h, layers=l, region_emb=8, pen=p) for h, l, p in
                  ((128, 2, 1.0), (128, 2, 3.0), (128, 2, 10.0), (256, 3, 1.0))),
    # `_resppoolshr`: per-cell coefficients shrunk toward the shared model (prior weight lam)
    "poolshr": tuple(PRS.PoolCfg(hidden=128, layers=2, region_emb=8, pen=3.0, shrink=lam) for lam in (0.1, 0.3, 1.0, 3.0)),
}
RESP_GRID = RESP_GRIDS["pool"] + RESP_GRIDS["poolshr"]


@torch.no_grad()
def resp_inner(ctx: Ctx, pen_cell: float, grid=RESP_GRIDS["pool"], hard: np.ndarray | None = None) -> dict:
    """Inner leave-one-training-scenario-out for the mean response: fit on historical + one training SSP, predict the
    other SSP's monthly means 2015-2100 (fit-row mean + coef.(x - fit-row mean)), error against its 21-y smoothed
    truth. RMSE in K, region-equal cell weights, the three temperatures; also at the best scalar amplitude of the
    change since the fit rows' mean (what the amplitude rule can repair). The per-cell ridge is the reference."""
    F, dev = ctx.F, ctx.device
    n_k = ctx.fit_x.shape[2]
    pen = torch.full((n_k,), pen_cell, device=dev)
    pen[0] = 0.0
    w = ctx.w_cell
    hard_t = None if hard is None else torch.as_tensor(hard, device=dev)
    tasks = [(F.train[0], F.train[1]), (F.train[1], F.train[0])] if len(F.train) == 2 else \
        [("+".join(k for k in F.train if k != va), va) for va in F.train]
    truth = {va: torch.stack([smooth_truth_mm(F, va, v, 10, dev) for v in IX.TEMP_VARS]) for _, va in tasks}  # (3, 86, 12, C)
    cands = [("cell", None)] + [(c.tag(), c) for c in grid]
    out: dict = {"tasks": [], "summary": {}}
    for tr, va in tasks:
        fr = torch.as_tensor(np.flatnonzero(ctx.use_mask(tr.split("+"), ctx.fit_seg)), device=dev)
        xbar = ctx.fit_x[fr].mean(0)                                              # (C, K)
        ybar = torch.stack([ctx.fit_mm[v][fr].mean(0) for v in IX.TEMP_VARS])      # (3, 12, C)
        dx = ctx.phi[va][N_HIST:] - xbar[None]                                     # (86, C, K)
        for name, cfg in cands:
            inf: dict = {}
            a = mean_response(ctx, fr, pen, cfg, inf) if cfg is not None else \
                torch.stack([IX.ridge_per_cell(ctx.fit_x[fr], ctx.fit_mm[v][fr], pen) for v in IX.TEMP_VARS])
            sig = torch.einsum("vmck,tck->vtmc", a, dx)                           # predicted change (3, 86, 12, C)
            tru = truth[va] - ybar[:, None]
            amp = float((w * sig * tru).sum() / (w * sig * sig).sum())
            row = {"fit": tr, "val": va, "resp": name, "amp_best": amp, "fit_info": {k: v for k, v in inf.items() if k != "curve"}}
            for lab, s_ in (("raw", sig), ("bestamp", amp * sig)):
                e2 = (s_ - tru).pow(2).mean((0, 1, 2))                             # (C,)
                row[f"rmse_{lab}"] = float((w * e2).sum().sqrt())
                if hard_t is not None:
                    row[f"rmse_{lab}_hard"] = float((w * e2 * hard_t).sum().div((w * hard_t).sum()).sqrt())
                    row[f"rmse_{lab}_typ"] = float((w * e2 * ~hard_t).sum().div((w * ~hard_t).sum()).sqrt())
            out["tasks"].append(row)
            log(f"  resp inner {tr}->{va} {name}: rmse {row['rmse_raw']:.4f} K (hard {row.get('rmse_raw_hard', float('nan')):.4f}), "
                f"best amp {amp:.3f} -> {row['rmse_bestamp']:.4f} K")
    for name, _ in cands:
        rs = [r for r in out["tasks"] if r["resp"] == name]
        out["summary"][name] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k.startswith("rmse") or k == "amp_best"}
    pooled = [n for n, c in cands if c is not None]
    out["chosen"] = min(pooled, key=lambda n: out["summary"][n]["rmse_raw"]) if pooled else None
    return out


# ------------------------------------------------------------------ index-loss training
def kernel(g_t: torch.Tensor, g_b: torch.Tensor, h: float, neff_min: float = 0.0) -> torch.Tensor:
    """(T, B) Gaussian weights in emulated GMT. neff_min > 0: per target year the width is widened (x1.25 steps,
    up to 8 K) until the effective number of bank years 1 / sum(p^2) reaches neff_min (adaptive kernel, `_ne<N>`)."""
    d2 = (g_t[:, None] - g_b[None, :]) ** 2
    w = torch.exp(-0.5 * d2 / h ** 2)
    if neff_min > 0:
        hy = torch.full_like(g_t, h)
        for _ in range(12):
            p = w / w.sum(1, keepdim=True).clamp_min(1e-30)
            low = (1.0 / (p ** 2).sum(1)) < neff_min
            if not bool(low.any()):
                break
            hy = torch.where(low, hy * 1.25, hy)
            w = torch.exp(-0.5 * d2 / hy[:, None] ** 2)
    return w


@torch.no_grad()
def fit_qd(ctx: Ctx, keys: list[str], pen_extra: float, level_set: str) -> tuple[torch.Tensor, np.ndarray]:
    """`qd` warp: per-cell ridge of the within-month temperature quantiles (tformer cache `qstats_*`, the same
    statistics the quantile family fits) on the features, rows = historical + `keys`; Ghat unpenalized.
    Returns Bq (3, L, 12, C, K) and the quantile levels (L,)."""
    n, n_k = ctx.F.n_cells, ctx.fit_x.shape[2]
    levels = TD.LEVEL_SETS[level_set][0]
    tag = f"_{level_set}" if level_set else ""
    pen = torch.full((n_k,), pen_extra, device=ctx.device)
    pen[0] = 0.0
    fr = torch.as_tensor(np.flatnonzero(ctx.use_mask(keys, ctx.fit_seg)), device=ctx.device)
    q = [np.load(ctx.F.cache / f"qstats_{seg}{tag}.npy", mmap_mode="r") for seg in ["hist"] + keys]
    if q[0].shape[3] != len(levels) or q[0].shape[0] != N_HIST:
        raise ValueError(f"qstats_hist{tag}.npy {q[0].shape} does not match {len(levels)} levels / {N_HIST} years")
    bq = torch.empty(3, len(levels), 12, n, n_k, device=ctx.device)
    for i, v in enumerate(IX.TEMP_VARS):
        vi = ALL_VARS.index(v)   # qstats variable axis is in members.ALL_VARS order = this module's ALL_VARS
        for li in range(len(levels)):
            y = torch.as_tensor(np.concatenate([np.asarray(a[:, :, vi, li, :n]) for a in q]), device=ctx.device)
            bq[i, li] = IX.ridge_per_cell(ctx.fit_x[fr], y, pen)
    return bq, levels


PRQ_LEVELS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)   # the levels of the analog arm's precipitation pattern
PRQ_EPS = 0.1                                               # mm/day, ratio guard


def pr_window_quantiles(F: RT.Fold, seg: str, dev: torch.device) -> torch.Tensor:
    """(Y, 12, L, C) quantiles of the daily precipitation of segment `seg` over a +-30-day window around each calendar
    month (wrapping inside the year), one set per year. Cached under outputs/idxfit/_prq/."""
    path = Path("outputs/idxfit/_prq") / f"prq_{F.cache.name}_{seg}.npy"
    if path.exists():
        return torch.as_tensor(np.load(path), device=dev)
    src = np.load(F.cache / f"daily_{seg}_pr.npy", mmap_mode="r")
    lev = torch.tensor(PRQ_LEVELS, device=dev)
    out = torch.empty(src.shape[0], 12, len(PRQ_LEVELS), F.n_cells, device=dev)
    for y0 in range(0, src.shape[0], 16):
        x = torch.as_tensor(np.asarray(src[y0:y0 + 16, :, :F.n_cells]), device=dev).float()
        for m in range(12):
            d = torch.arange(int(IX.MONTH_STARTS[m]) - 30, int(IX.MONTH_STARTS[m + 1]) + 30, device=dev) % 365
            out[y0:y0 + 16, m] = torch.quantile(x[:, d], lev, dim=1).permute(1, 0, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out.cpu().numpy())
    return out


def fit_prqd(ctx: Ctx, keys: list[str], xcol: int | None = None, prior: bool = True) -> dict:
    """`prqd` precipitation warp (the analog arm's formulation inside idxfit): per cell, month and level the windowed
    quantile (mm/day) is a straight line in the first feature (standardized emulated GMT), fitted by least squares on
    historical + `keys` rows. Returns intercept and slope, each (12, L, C)."""
    # fitted on the CPU: the (R, 12, L, C) quantile stack and its temporaries are ~0.6 GB each (shared GPU)
    q = torch.cat([pr_window_quantiles(ctx.F, seg, torch.device("cpu")) for seg in ["hist"] + keys])   # rows of fit_x for these keys
    q = q[torch.as_tensor(ctx.seg_keep(keys))]                                                  # --inner-t truncation
    fr = torch.as_tensor(np.flatnonzero(ctx.use_mask(keys, ctx.fit_seg)), device=ctx.device)
    if len(fr) != q.shape[0]:
        raise ValueError(f"prqd: {len(fr)} fit rows but {q.shape[0]} years of quantiles")
    g = ctx.fit_x[fr][:, :, 0].cpu()                                                             # (R, C)
    gc = g - g.mean(0, keepdim=True)
    qm = q.mean(0)
    b = torch.einsum("rc,rmlc->mlc", gc, q - qm[None]) / (gc ** 2).sum(0).clamp_min(1e-9)
    out = {"a": qm - b * g.mean(0)[None, None], "b": b}
    out["rvar"] = (q - qm[None] - b[None] * gc[:, None, None]).var(0)                            # (12, L, C) residual interannual variance
    if xcol is not None:
        # `x<scale>`: second predictor as in the analog arm (its SO2 term): feature column xcol, made orthogonal to 1
        # and GMT on the fit rows per cell, then a univariate slope of the quantiles on it.
        x = ctx.fit_x[fr][:, :, xcol].cpu()
        zb = (gc * (x - x.mean(0, keepdim=True))).sum(0) / (gc ** 2).sum(0).clamp_min(1e-9)       # (C,)
        za = x.mean(0) - zb * g.mean(0)
        z = x - za[None] - zb[None] * g
        out.update(za=za, zb=zb, c=torch.einsum("rc,rmlc->mlc", z, q - qm[None]) / (z ** 2).sum(0).clamp_min(1e-9))
        out["szz"] = (z ** 2).sum(0)
    # sufficient statistics kept for the pooled prior (`_prqpool`): sum of squares of the centred GMT, mean quantile
    out.update(sxx=(gc ** 2).sum(0), qm=qm, gbar=g.mean(0), n_rows=torch.tensor(float(len(fr))))
    out = {k: v.to(ctx.device) for k, v in out.items()}
    if prior and PRQP is not None:
        out = prq_apply(out, prq_net(ctx, out), PRQP["lam"], PRQP.get("kappa", 0.0),
                        PRQP.get("rho0", 0.0), target_dg(ctx, ctx.F.fold) if PRQP.get("rho0") else None)
    return out


PRQP: dict | None = None   # --prq-prior pool: {"cfg": PRS.PoolCfg, "lam": float} (set in main)
PRQP_CFG = PRS.PoolCfg(hidden=128, layers=2, region_emb=8, steps=2000)
PRQP_LAMS = (0.03, 0.1, 0.3, 1.0, 3.0)
PRQP_SIG_LAMS = (0.1, 0.3, 1.0, 3.0)      # `_prqpoolsig` grid: prior weight x significance scale kappa
PRQP_SIG_KAPPAS = (1.0, 4.0, 16.0)
PRQP_SW_LAMS = (0.3, 1.0)                 # `_prqpoolsw` grid: prior weight x switch point rho0
PRQP_SW_RHOS = (0.1, 0.3, 1.0, 3.0)
PS_CFG_SEEDED = lambda seed: PRS.PoolCfg(hidden=PRQP_CFG.hidden, layers=PRQP_CFG.layers, region_emb=PRQP_CFG.region_emb,  # noqa: E731
                                         steps=PRQP_CFG.steps, seed=seed)   # inner-task grid of the prior weight (relative to the row count)


@torch.no_grad()
def prq_net(ctx: Ctx, out: dict, cfg: "PRS.PoolCfg | None" = None) -> dict:
    """`_prqpool`: one net shared by all cells fitted to the per-cell precipitation-quantile slopes (GMT slope b and,
    if present, the aerosol slope c), in units relative to the cell's mean quantile (floored at 0.1 mm/day), each
    slope weighted by its precision (sum of squares of its predictor / residual variance, clipped at the 99th
    percentile). Inputs: cell descriptors, AR6 region, month, level, log mean quantile, log relative residual sd."""
    cfg = cfg or (PRQP["cfg"] if PRQP is not None else PRQP_CFG)
    desc, region = pool_inputs(ctx)
    qs = out["qm"].clamp_min(0.1)                                                            # (12, L, C)
    rv = out["rvar"].clamp_min(1e-4)
    zc = lambda t: (t - t.mean()) / t.std().clamp_min(1e-6)  # noqa: E731
    extra = torch.stack([zc(qs.log()), zc((rv.sqrt() / qs).log())], -1)                    # (12, L, C, 2)
    names = ["b"] + (["c"] if "c" in out else [])
    ss = {"b": out["sxx"], "c": out.get("szz")}
    target = torch.stack([out[k] / qs for k in names], -1)
    weight = torch.stack([ss[k][None, None] * qs ** 2 / rv for k in names], -1)
    weight = torch.minimum(weight, torch.quantile(weight.flatten()[::7], 0.99))
    levels = torch.tensor(PRQ_LEVELS, device=ctx.device)
    with torch.enable_grad():
        rel = PRS.fit_slope_prior(target, weight, desc, region, levels, extra, cfg)
    res = {k: rel[..., i] * qs for i, k in enumerate(names)}
    wm = lambda a, b_: float((weight[..., 0] * (a - b_) ** 2).sum() / weight[..., 0].sum())  # noqa: E731
    log(f"  pr prior net: weighted MS of b (relative) cell vs 0 {wm(target[..., 0], 0 * target[..., 0]):.4g}, "
        f"cell vs net {wm(target[..., 0], rel[..., 0]):.4g}")
    torch.cuda.empty_cache()
    return res


def target_dg(ctx: Ctx, key: str) -> torch.Tensor:
    """(C,) |change of the standardized GMT feature| of scenario `key`: 2061-2080 mean minus 2005-2014 mean."""
    g = ctx.phi[key][:, :, 0]
    return (g[N_HIST + 46:N_HIST + 66].mean(0) - g[N_HIST - 10:N_HIST].mean(0)).abs()


def prq_apply(out: dict, net: dict, lam: float, kappa: float = 0.0, rho0: float = 0.0,
              dg: torch.Tensor | None = None) -> dict:
    """Per-cell slopes shrunk toward the net: b = (Sxx b_cell + lam R m) / (Sxx + lam R) (same for c with Szz);
    lam = inf gives the prior alone, 0 the per-cell fit. Prior mean m = b_net (`_prqpool`), or with kappa > 0
    (`_prqpoolsig`, signal-dependent) m = b_net t^2 / (t^2 + kappa), t = the per-cell slope's t statistic
    (b_cell / sqrt(rvar / Sxx)): a slope the cell's own data cannot tell from zero is pulled toward zero, a significant
    one toward the net. The intercept follows (a = mean quantile - b gbar); the residual variance `rvar`
    (donor-kernel weights of `pd<h>`) stays the per-cell one."""
    o = dict(out)
    r = float(out["n_rows"])
    for k, sk in (("b", "sxx"), ("c", "szz")):
        if k not in out:
            continue
        m = net[k]
        if rho0 > 0:
            # `_prqpoolsw`: switched by the TARGET's signal. rho = |net slope x the target's GMT change| / interannual sd
            # of the quantile: a small predicted change pulls toward zero, a large one toward the net (v1).
            # (the aerosol slope c takes the same switch as b)
            rho2 = (net["b"] * dg[None, None] / out["rvar"].clamp_min(1e-8).sqrt()).pow(2)
            m = m * rho2 / (rho2 + rho0 ** 2)
        if kappa > 0:
            t2 = out[k].pow(2) * out[sk][None, None] / out["rvar"].clamp_min(1e-8)
            m = m * t2 / (t2 + kappa)
        if math.isinf(lam):
            o[k] = m.clone()
        else:
            o[k] = (out[sk][None, None] * out[k] + lam * r * m) / (out[sk][None, None] + lam * r)
    o["a"] = out["qm"] - o["b"] * out["gbar"][None, None]
    return o


@torch.no_grad()
def prq_inner(ctx: Ctx, args, hard: np.ndarray) -> dict:
    """Inner leave-one-training-scenario-out for the precipitation prior weight: fit the quantile lines on historical +
    one training SSP, predict the other's windowed-quantile change since 2005-2014 (years 2015-2100, share
    --pr-strength, aerosol term at --pr-extra) and compare with its 21-y smoothed truth; mean square error weighted by
    region-equal cell weight / the quantile's interannual variance. lam 0 = per-cell (v10/v11), inf = net alone."""
    F, dev = ctx.F, ctx.device
    if len(F.train) != 2:
        raise ValueError("prq_inner runs on LOSO folds (two training SSPs); give --prq-lam for deployment")
    xcol = args.spec.split("+").index("gaer") if args.pr_extra else None
    st = args.pr_strength if args.pr_strength is not None else 0.8
    cpu = torch.device("cpu")
    qh = pr_window_quantiles(F, "hist", cpu)[-10:]
    hard_t = torch.as_tensor(hard, device=dev)
    if args.prq_prior == "pool":
        cands = [(0.0, 0.0)] + [(l_, 0.0) for l_ in PRQP_LAMS + (math.inf,)]
    elif args.prq_prior == "poolsig":
        cands = [(0.0, 0.0), (0.3, 0.0)] + [(l_, k_) for l_ in PRQP_SIG_LAMS for k_ in PRQP_SIG_KAPPAS]
    else:   # poolsw: second entry is the switch point rho0 (target-signal / sd)
        cands = [(0.0, 0.0), (0.3, 0.0)] + [(l_, r_) for l_ in PRQP_SW_LAMS for r_ in PRQP_SW_RHOS]
    sw = args.prq_prior == "poolsw"
    key = lambda lk: f"{lk[0]:g}" + ((("r" if sw else "k") + f"{lk[1]:g}") if lk[1] else "")  # noqa: E731
    res: dict = {"tasks": [], "summary": {}}
    for tr, va in ((F.train[0], F.train[1]), (F.train[1], F.train[0])):
        base = fit_prqd(ctx, [tr], xcol, prior=False)
        net = prq_net(ctx, base)
        qv = torch.cat([qh, pr_window_quantiles(F, va, cpu)])                                    # (96, 12, L, C)
        cs = torch.cat([torch.zeros_like(qv[:1]), qv.cumsum(0)])
        ix = torch.arange(96)
        lo_, hi_ = (ix - 10).clamp(0, 96), (ix + 11).clamp(0, 96)
        tru = (((cs[hi_] - cs[lo_]) / (hi_ - lo_)[:, None, None, None])[10:] - qh.mean(0)).to(dev)  # (86, 12, L, C)
        var = (qv - qv.mean(0)).pow(2).mean(0).clamp_min(1e-4).to(dev)
        del cs, qv
        phi = ctx.phi[va]
        g = phi[:, :, 0]
        dg = g[N_HIST:] - g[N_HIST - 10:N_HIST].mean(0)                                          # (86, C)
        if xcol is not None:
            z = phi[:, :, xcol] - base["za"][None] - base["zb"][None] * g
            dz = z[N_HIST:] - z[N_HIST - 10:N_HIST].mean(0)
        w = ctx.w_cell[None, None] / var                                                         # (12, L, C)
        dg_va = target_dg(ctx, va)
        for lam, kap in cands:
            o = prq_apply(base, net, lam, 0.0, kap, dg_va) if sw else prq_apply(base, net, lam, kap)
            e_c = torch.zeros(F.n_cells, device=dev, dtype=torch.float64)
            for y0 in range(0, 86, 11):
                pred = o["b"][None] * dg[y0:y0 + 11, None, None]
                if xcol is not None:
                    pred = pred + args.pr_extra * o["c"][None] * dz[y0:y0 + 11, None, None]
                e_c += (w[None] * (st * pred - tru[y0:y0 + 11]).pow(2)).sum((0, 1, 2)).double()
            e_c /= 86 * 12 * len(PRQ_LEVELS)
            row = {"fit": tr, "val": va, "lam": lam, "kappa": kap, "key": key((lam, kap)), "mse": float(e_c.sum()),
                   "mse_hard": float(e_c[hard_t].sum() / ctx.w_cell[hard_t].sum()),
                   "mse_typ": float(e_c[~hard_t].sum() / ctx.w_cell[~hard_t].sum())}
            res["tasks"].append(row)
            log(f"  prq inner {tr}->{va} {key((lam, kap))}: mse {row['mse']:.5f} (hard {row['mse_hard']:.5f}, typ {row['mse_typ']:.5f})")
        del tru, var
    for lk in cands:
        rs = [r for r in res["tasks"] if r["key"] == key(lk)]
        res["summary"][key(lk)] = {k: float(np.mean([r[k] for r in rs])) for k in ("mse", "mse_hard", "mse_typ")}
    pick = [lk for lk in cands if lk != (0.0, 0.0) and (args.prq_prior == "pool" or lk[1] > 0)]
    res["ranking"] = sorted(res["summary"], key=lambda n: res["summary"][n]["mse"])
    res["chosen"] = list(min(pick, key=lambda lk: res["summary"][key(lk)]["mse"]))
    return res


def pr_strength_from_slope(ctx: Ctx, F: RT.Fold) -> dict:
    """`_prqdms`: share of the fitted precipitation-quantile change to apply, from the training scenarios only.
    Each inner task fits the quantile lines on historical + one training scenario and regresses the other's true
    change (windowed quantiles, 21-y smoothed, since 2005-2014, years 2015-2080) on the predicted one, pooled over
    cells, months and levels with weights w_cell / interannual variance. The two slopes are joined by a straight line
    in scenario level (2061-2080 mean Ghat minus 2005-2014) and read at the target's level; clipped to 0-1.
    Deployment (three training scenarios): each is predicted from the other two, the bracketing pair gives the line."""
    dev = ctx.device
    level_of = lambda g: float(g[N_HIST + 46:N_HIST + 66].mean() - g[N_HIST - 10:N_HIST].mean())  # noqa: E731
    qh = pr_window_quantiles(F, "hist", dev)[-10:]
    tasks = [(F.train[0], F.train[1]), (F.train[1], F.train[0])] if len(F.train) == 2 else \
        [("+".join(k for k in F.train if k != va), va) for va in F.train]
    pts = []
    for tr, va in tasks:
        fit = fit_prqd(ctx, tr.split("+"))
        qv = torch.cat([qh, pr_window_quantiles(F, va, dev)])                                   # (96, 12, L, C)
        cs = torch.cat([torch.zeros_like(qv[:1]), qv.cumsum(0)])
        ix = torch.arange(96, device=dev)
        lo_, hi_ = (ix - 10).clamp(0, 96), (ix + 11).clamp(0, 96)
        tru = ((cs[hi_] - cs[lo_]) / (hi_ - lo_)[:, None, None, None])[10:76] - qh.mean(0)      # (66, 12, L, C)
        var = (qv - qv.mean(0)).pow(2).mean(0).clamp_min(1e-4)
        del cs
        g = ctx.phi[va][:, :, 0]                                                                # (251, C)
        dg = g[N_HIST:N_HIST + 66] - g[N_HIST - 10:N_HIST].mean(0)                              # (66, C)
        w = ctx.w_cell[None, None] / var
        num = den = 0.0
        for y0 in range(0, 66, 11):
            pred = fit["b"][None] * dg[y0:y0 + 11, None, None]
            num += float((w * pred * tru[y0:y0 + 11]).sum().double())
            den += float((w * pred * pred).sum().double())
        pts.append({"fit": tr, "val": va, "level": level_of(F.ghat[va]), "strength": num / den})
        del tru, qv, var
    lt = level_of(F.ghat[F.fold])
    order_ = np.argsort([q["level"] for q in pts])
    lv_s = [pts[i]["level"] for i in order_]
    hi_i = int(np.clip(np.searchsorted(lv_s, lt), 1, len(pts) - 1))
    i0, i1 = int(order_[hi_i - 1]), int(order_[hi_i])
    raw = pts[i0]["strength"] + (pts[i1]["strength"] - pts[i0]["strength"]) / (pts[i1]["level"] - pts[i0]["level"]) * (lt - pts[i0]["level"])
    return {"tasks": pts, "target_level": lt, "strength_unclipped": float(raw), "strength": float(np.clip(raw, 0.0, 1.0))}


def precip(warp: IX.Warp, prb: torch.Tensor, phi_t: torch.Tensor, phi_b: torch.Tensor,
           corr: torch.Tensor | None = None) -> torch.Tensor:
    """Precipitation of the donor days prb (B, 365, C) moved to the target forcing. Default: the moment warp. With PRQD:
    multiplicative quantile-delta map — the fitted quantiles at the donor's and at the target's GMT give a ratio per
    level, a share PRQD['strength'] of the change is applied, and each donor day is multiplied by the ratio
    interpolated at its own amount between the donor-side quantiles (daily amounts only, never indices)."""
    if PRQD is None:
        return warp.precip(prb, phi_t, phi_b)
    a, b, st = PRQD["a"], PRQD["b"], PRQD["strength"]
    gs, gt = phi_b[:, :, 0], phi_t[:, :, 0]                                                      # (B, C)
    xs = PRQD.get("extra")
    if xs:
        zs = phi_b[:, :, PRQD["xcol"]] - PRQD["za"][None] - PRQD["zb"][None] * gs
        zt = phi_t[:, :, PRQD["xcol"]] - PRQD["za"][None] - PRQD["zb"][None] * gt
    else:
        xs = None
    tri = PRQD.get("tri")                                                                        # (12, 365) or None
    out = torch.zeros_like(prb) if tri is not None else torch.empty_like(prb)
    for m in range(12):
        sl = slice(int(IX.MONTH_STARTS[m]), int(IX.MONTH_STARTS[m + 1])) if tri is None else torch.nonzero(tri[m] > 0)[:, 0]
        qf = a[m][None] + b[m][None] * gs[:, None]                                               # fitted, donor side
        if xs is not None and PRQD.get("extra_donor"):                                           # `xd`: aerosol term on the donor side too
            qf = qf + xs * PRQD["c"][m][None] * zs[:, None]
            qs = (qf if corr is None else qf + corr[:, m]).clamp_min(0).cummax(1).values
            qf = qf - xs * PRQD["c"][m][None] * zs[:, None]
        else:
            # NOTE `x` (v10 as scored): the donor-side quantiles carry no aerosol term; the target side gets the full
            # term at the target's own anomaly. Kept as is so that v10 stays reproducible.
            qs = (qf if corr is None else qf + corr[:, m]).clamp_min(0).cummax(1).values         # (B, L, C), monotone
        qt = qf + st * (a[m][None] + b[m][None] * gt[:, None] - qf)                              # share st of the change
        if xs is not None:                                                                       # second predictor: full change
            qf = qf + xs * PRQD["c"][m][None] * zs[:, None]
            qt = qt + xs * PRQD["c"][m][None] * zt[:, None]
        qt = qt.clamp_min(0)
        r = (qt + PRQ_EPS) / (qs + PRQ_EPS)
        xm = prb[:, sl].permute(0, 2, 1).contiguous()                                            # (B, C, D)
        qk, rk = qs.permute(0, 2, 1).contiguous(), r.permute(0, 2, 1)                            # (B, C, L)
        i1 = torch.searchsorted(qk, xm).clamp(1, qk.shape[-1] - 1)
        q0, q1 = qk.gather(-1, i1 - 1), qk.gather(-1, i1)
        r0, r1 = rk.gather(-1, i1 - 1), rk.gather(-1, i1)
        w = ((xm - q0) / (q1 - q0).clamp_min(1e-6)).clamp(0.0, 1.0)                              # flat outside the knots
        y = (xm * (r0 + w * (r1 - r0))).permute(0, 2, 1)
        if tri is None:
            out[:, sl] = y
        else:                                                                                    # `t`: triangle blend of neighbouring months' maps
            out[:, sl] += y * tri[m, sl][None, :, None]
    return out


def fit_warp(ctx: Ctx, keys: list[str], args) -> IX.Warp:
    """Moment fit (always: precipitation, and the temperatures of the `mom` warp) + the `qd` temperatures if asked."""
    global PRQD
    PRQD = None
    if args.pr_warp == "qd":
        xcol = args.spec.split("+").index("gaer") if args.pr_extra else None       # first gaer column = global SO2
        PRQD = dict(fit_prqd(ctx, keys, xcol), strength=args.pr_strength, center=args.pr_center, extra=args.pr_extra, xcol=xcol,
                    extra_donor=args.pr_extra_donor, draw_h=args.pr_draw_h,
                    tri=torch.as_tensor(AN.month_triangle_weights(), dtype=torch.float32, device=ctx.device) if args.pr_tri else None)
    warp = fit_moments(ctx, keys, args.pen, args.asym, args.level, args.tail, args.pool, args.pen_s, args.pool_shape)
    if args.warp == "qd":
        warp.set_qd(*fit_qd(ctx, keys, args.pen, args.qd_levels))
    fit_tdep(ctx, keys, args, warp)
    return warp


@torch.no_grad()
def fit_tdep(ctx: Ctx, keys: list[str], args, warp: IX.Warp | None = None) -> None:
    """`--t-warp qd` / `--t-pers ar` (climx.tdep): per cell, month and temperature variable, the standardized window
    quantiles (shape) and / or the within-month lag-1 autocorrelation (persistence) of the daily anomalies as ridge
    lines in the features (same rows and penalties as the mean response: historical + `keys`, Ghat unpenalized).
    Fitted on the CPU (shared GPU); the coefficients go to the GPU. Sets the global TDEP (None when both are off)."""
    global TDEP
    TDEP = None
    if args.t_warp == "off" and args.t_pers == "off" and not args.t_iav:
        return
    region = torch.as_tensor(np.unique(ctx.F.region, return_inverse=True)[1], dtype=torch.long)
    n, n_k = ctx.F.n_cells, ctx.fit_x.shape[2]
    pen = torch.full((n_k,), args.pen, dtype=torch.float32)
    pen[0] = 0.0
    fr = np.flatnonzero(ctx.use_mask(keys, ctx.fit_seg))
    x = ctx.fit_x[torch.as_tensor(fr, device=ctx.device)].cpu()                               # (R, C, K)
    segs = [s for s in ctx.segs if s == "hist" or s in keys]                                   # fit_seg row order
    n_lev = len(TQ.TQ_LEVELS)
    bz = torch.zeros(3, 12, n_lev, n, n_k) if args.t_warp in ("qd", "qdp") else None
    br = torch.zeros(3, 12, n, n_k) if args.t_pers == "ar" else None
    rbar = torch.zeros(3, 12, n)
    for i, v in enumerate(IX.TEMP_VARS):
        st = np.concatenate([np.asarray(TQ.seg_stats(ctx.F.cache, s, v)[:, :, :, :n]) for s in segs])   # (R, 12, S, C)
        if st.shape[0] != len(fr):
            raise ValueError(f"tdep: {len(fr)} fit rows but {st.shape[0]} years of window statistics")
        if bz is not None:
            y = torch.as_tensor(st[:, :, TQ.I_Z0:TQ.I_R1]).reshape(len(fr), 12 * n_lev, n)
            if args.t_warp == "qdp":
                # `_tqdp`: per-cell lines shrunk toward the AR6-region pooled lines with prior weight lam (TQ.solve_shrunk)
                sst = TQ.cell_suff(x, y)
                bz[i] = TQ.solve_shrunk(sst, pen.double(), args.t_lam_val, TQ.pooled_prior(sst, pen, region)).float().view(12, n_lev, n, n_k)
                del sst
            else:
                bz[i] = IX.ridge_per_cell(x, y, pen).view(12, n_lev, n, n_k)
        y1 = torch.as_tensor(st[:, :, TQ.I_R1])                                                 # (R, 12, C)
        rbar[i] = y1.mean(0)
        if br is not None:
            br[i] = IX.ridge_per_cell(x, y1, pen)
        del st
    dev = ctx.device
    TDEP = {"bz": None if bz is None else bz.to(dev), "br": None if br is None else br.to(dev), "rbar": rbar.to(dev),
            "s_shape": args.t_strength, "s_pers": args.t_pers_strength, "acc": None,
            "ds_iav": fit_tdep_iav(ctx, fr, warp, pen.to(ctx.device), args.t_iav, args.t_iav_pool,
                                   segs if args.t_iav_win else None) if args.t_iav else None,
            "d_edge": args.t_edge, "edge": None,
            "bins": tdep_bins_parse(args.t_bins) if args.t_bins else None,
            "vars": tdep_vars_parse(args.t_vars) if args.t_vars else None,
            "wmat": {m: TQ.interp_matrix(m, TQ.TQ_LEVELS, dev) for m in (28, 30, 31)}}
    torch.cuda.empty_cache()


@torch.no_grad()
def fit_tdep_iav(ctx: Ctx, fr: np.ndarray, warp: IX.Warp, pen: torch.Tensor, strength: float,
                 pool: bool = False, win_segs: list[str] | None = None) -> torch.Tensor:
    """`--t-iav`: (3, 12, C, K) extra log-scale response of the donor month's mean anomaly, s * (S_month - S).
    S_month = half the per-cell ridge slope of log(residual^2 + 1e-3 K^2) of the monthly means (fit rows `fr`,
    residual of the mean response A); S = v11's within-month anomaly scale (warp.coef_s). For Gaussian residuals the
    log-square has a constant bias only, so the slope is the log-variance slope."""
    if warp is None:
        raise ValueError("--t-iav needs the fitted warp")
    rows = torch.as_tensor(fr, device=ctx.device)
    x = ctx.fit_x[rows]
    out = []
    for i, v in enumerate(IX.TEMP_VARS):
        a = warp.coef_a(i)
        y = ctx.fit_mm[v][rows] - torch.einsum("rck,mck->rmc", x, a)
        y = y - y.mean(0, keepdim=True)
        if win_segs is not None:
            # `_tiavw`: GMT-only OLS slopes of the log 21-y window variance of the monthly-mean residual (interannual) and
            # of the yearly log within-window daily sd (TQ stats), both on the standardized Ghat column; the difference
            # goes into the Ghat column only
            g = x[:, :, 0].cpu().double()                                                       # (R, C)
            gc = g - g.mean(0)
            sxx = gc.pow(2).sum(0)
            lv = TQ.window_logvar(y.cpu(), ctx.fit_seg[fr])                                     # (R, 12, C)
            b_iav = 0.5 * torch.einsum("rc,rmc->mc", gc, lv - lv.mean(0)) / sxx
            ld = torch.as_tensor(np.concatenate([np.asarray(TQ.seg_stats(ctx.F.cache, s_, v)[:, :, TQ.I_LOGSD, :ctx.F.n_cells])
                                                 for s_ in win_segs])).double()
            b_d = torch.einsum("rc,rmc->mc", gc, ld - ld.mean(0)) / sxx
            dsv = torch.zeros(12, ctx.F.n_cells, x.shape[2], device=ctx.device)
            dsv[:, :, 0] = (strength * (b_iav - b_d)).float().to(ctx.device)
            out.append(dsv)
            continue
        sm = 0.5 * IX.ridge_per_cell(x, torch.log(y.pow(2) + 1e-3), pen)
        out.append(strength * (sm - warp.coef_s(0, i)))
    ds = torch.stack(out)                                                                       # (3, 12, C, K)
    if pool:
        # `_tiavr`: the per-cell difference replaced by its mean over the cells of the AR6 region (noise / sqrt(cells))
        region = torch.as_tensor(np.unique(ctx.F.region, return_inverse=True)[1], dtype=torch.long, device=ctx.device)
        n_g = int(region.max()) + 1
        tot = torch.zeros(3, 12, n_g, ds.shape[-1], device=ctx.device).index_add_(2, region, ds)
        ds = (tot / torch.bincount(region, minlength=n_g).clamp_min(1)[None, None, :, None])[:, :, region]
    return ds


def iav_scale(warp: IX.Warp, i: int, x: torch.Tensor, phi_t: torch.Tensor, d: torch.Tensor,
              edge: torch.Tensor | None = None) -> torch.Tensor:
    """x (B, 365, C) warped temperature variable i -> the same with each month's mean anomaly about the target's forced
    monthly mean (clim0 + A.phi_t, month means) scaled by exp(TDEP['ds_iav'][i].d); within-month days unchanged."""
    f = torch.exp(torch.einsum("mck,bck->bmc", TDEP["ds_iav"][i], d) * (1.0 if edge is None else edge[:, None, None])) - 1.0
    return x + (f * iav_anom(warp, i, x, phi_t))[:, warp.moy]


def iav_anom(warp: IX.Warp, i: int, x: torch.Tensor, phi_t: torch.Tensor) -> torch.Tensor:
    """(B, 12, C) monthly means of x minus the target's forced monthly mean (clim0 + A.phi_t)."""
    ms = TQ.MONTH_STARTS
    forced = torch.stack([warp.clim0[i][ms[m]:ms[m + 1]].mean(0) for m in range(12)])[None] \
        + torch.einsum("mck,bck->bmc", warp.coef_a(i), phi_t)
    return torch.stack([x[:, ms[m]:ms[m + 1]].mean(1) for m in range(12)], 1) - forced


TDEP_VAR_CODES = {"tx": "tasmax", "tn": "tasmin", "tg": "tas"}


def tdep_vars_parse(spec: str) -> set[str]:
    """`--t-vars "tn[,tg,tx]"` -> the temperature variables the tdep maps act on (others keep warp.temps output)."""
    codes = [c.strip() for c in spec.split(",") if c.strip()]
    bad = [c for c in codes if c not in TDEP_VAR_CODES]
    if bad or not codes:
        raise ValueError(f"--t-vars {spec!r}: codes must be among {sorted(TDEP_VAR_CODES)}")
    return {TDEP_VAR_CODES[c] for c in codes}


def tdep_bins_parse(spec: str) -> tuple[np.ndarray, np.ndarray]:
    """`--t-bins "e1[,e2]:s0,s1[,s2]"` -> (edges, strengths); len(strengths) = len(edges) + 1, edges increasing."""
    e_txt, s_txt = spec.split(":")
    edges = np.array([float(v) for v in e_txt.split(",")])
    strengths = np.array([float(v) for v in s_txt.split(",")])
    if len(strengths) != len(edges) + 1 or np.any(np.diff(edges) <= 0):
        raise ValueError(f"--t-bins {spec!r}: need increasing edges and one more strength than edges")
    return edges, strengths


def tdep_edge(p: np.ndarray, h: float, dev: torch.device) -> None:
    """`_te<d0>`: from the warp-kernel weights p (86, B) = exp(-0.5 d^2 / h^2) (own years already excluded), the nearest
    donor's distance d_min per target year and the factor clip(d_min / d0 - 1, 0, 1) (d0 = 0: 1) -> TDEP['edge']."""
    dmin = np.sqrt(np.maximum(-2.0 * h ** 2 * np.log(np.maximum(p.max(1), 1e-300)), 0.0))
    if TDEP.get("bins") is not None:
        # `_tb`: piecewise-constant factor (multiplies --t-strength) by nearest-donor distance bin
        edges, strengths = TDEP["bins"]
        f = strengths[np.digitize(dmin, edges)]
        TDEP["edge"] = torch.as_tensor(f, dtype=torch.float32, device=dev)
        TDEP["dmin"] = dmin
        log(f"    tdep bins {edges.tolist()} strengths {strengths.tolist()}: d_min quantiles 10/50/90/max "
            f"{np.quantile(dmin, 0.1):.3f} / {np.median(dmin):.3f} / {np.quantile(dmin, 0.9):.3f} / {dmin.max():.3f}; "
            f"years per bin {np.bincount(np.digitize(dmin, edges), minlength=len(strengths)).tolist()}")
        return
    d0 = TDEP["d_edge"]
    f = np.ones(86) if d0 == 0 else np.clip(dmin / d0 - 1.0, 0.0, 1.0)
    TDEP["edge"] = torch.as_tensor(f, dtype=torch.float32, device=dev)
    TDEP["dmin"] = dmin
    log(f"    tdep edge d0 {d0:g}: d_min quantiles 10/50/90/max {np.quantile(dmin, 0.1):.3f} / {np.median(dmin):.3f} / "
        f"{np.quantile(dmin, 0.9):.3f} / {dmin.max():.3f}; factor mean {f.mean():.3f}, years > 0: {int((f > 0).sum())}")


TQDP_LAMS = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, math.inf)


@torch.no_grad()
def tqdp_inner(ctx: Ctx, args) -> dict:
    """`_tqdp` prior weight on the training-only inner tasks: fit the shape lines on historical + one training SSP (two
    in deployment), predict the other SSP's standardized window-quantile change 2015-2100 (coef . (phi - fit-row mean))
    and compare with its 21-y smoothed truth minus the fit-row mean; squared error weighted by region-equal cell weight /
    the per-cell residual variance, summed over variables, months and levels. lam 0 = per-cell (`_tqd`), inf = pooled."""
    F = ctx.F
    n, n_k = F.n_cells, ctx.fit_x.shape[2]
    pen = torch.full((n_k,), args.pen, dtype=torch.float64)
    pen[0] = 0.0
    region = torch.as_tensor(np.unique(F.region, return_inverse=True)[1], dtype=torch.long)
    w = ctx.w_cell.cpu().double()
    tasks = [(F.train[0], F.train[1]), (F.train[1], F.train[0])] if len(F.train) == 2 else \
        [("+".join(k for k in F.train if k != va), va) for va in F.train]
    res: dict = {"tasks": [], "summary": {}}
    n_lev = len(TQ.TQ_LEVELS)
    for tr, va in tasks:
        keys = tr.split("+")
        fr = np.flatnonzero(ctx.use_mask(keys, ctx.fit_seg))
        x = ctx.fit_x[torch.as_tensor(fr, device=ctx.device)].cpu()
        segs = [s_ for s_ in ctx.segs if s_ == "hist" or s_ in keys]
        dx = (ctx.phi[va][N_HIST:].cpu().double() - x.double().mean(0))                            # (86, C, K)
        err = {lam: 0.0 for lam in TQDP_LAMS}
        for v in IX.TEMP_VARS:
            st = np.concatenate([np.asarray(TQ.seg_stats(F.cache, s_, v)[:, :, TQ.I_Z0:TQ.I_R1, :n]) for s_ in segs])
            y = torch.as_tensor(st).reshape(len(fr), 12 * n_lev, n)
            sst = TQ.cell_suff(x, y)
            prior = TQ.pooled_prior(sst, pen, region)
            rv = TQ.resid_var(sst, TQ.solve_shrunk(sst, pen, 0.0))                                 # (M, C)
            sv = np.concatenate([np.asarray(TQ.seg_stats(F.cache, "hist", v)[-10:, :, TQ.I_Z0:TQ.I_R1, :n]),
                                 np.asarray(TQ.seg_stats(F.cache, va, v)[:, :, TQ.I_Z0:TQ.I_R1, :n])])
            sv = torch.as_tensor(sv).double().reshape(96, 12 * n_lev, n)
            cs = torch.cat([torch.zeros_like(sv[:1]), sv.cumsum(0)])
            ix = torch.arange(96)
            lo_, hi_ = (ix - 10).clamp(0, 96), (ix + 11).clamp(0, 96)
            tru = ((cs[hi_] - cs[lo_]) / (hi_ - lo_)[:, None, None].double())[10:] - sst["ybar"][None]   # (86, M, C)
            del cs, sv, st, y
            for lam in TQDP_LAMS:
                coef = TQ.solve_shrunk(sst, pen, lam, prior)                                        # (M, C, K)
                pred = torch.einsum("mck,tck->tmc", coef, dx)
                err[lam] += float(((pred - tru).pow(2).mean(0) / rv * w[None]).sum())
            del sst, prior, tru
        for lam in TQDP_LAMS:
            res["tasks"].append({"fit": tr, "val": va, "lam": lam, "err": err[lam] / (3 * 12 * n_lev)})
            log(f"  tqdp inner {tr}->{va} lam {lam:g}: err {err[lam] / (3 * 12 * n_lev):.5f}")
    for lam in TQDP_LAMS:
        res["summary"][f"{lam:g}"] = float(np.mean([r["err"] for r in res["tasks"] if r["lam"] == lam]))
    res["chosen"] = min(TQDP_LAMS, key=lambda l_: res["summary"][f"{l_:g}"])
    return res


def temps_tdep(warp: IX.Warp, xb: dict[str, torch.Tensor], phi_t: torch.Tensor, phi_b: torch.Tensor,
               dyn: torch.Tensor | None = None, gain: torch.Tensor | None = None,
               years: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """warp.temps followed by the `--t-pers` AR filter and the `--t-warp qd` shape map (each month keeps its mean and
    sd), then tasmax >= tas >= tasmin. Without TDEP this is warp.temps unchanged. `years` (chunk rows of the 86 target
    years): with TDEP['acc'] set, the within-month skewness / lag-1 r before and after are accumulated (diagnostic)."""
    tx, tn, tg = warp.temps(xb, phi_t, phi_b, dyn, gain)
    if TDEP is None:
        return tx, tn, tg
    d = phi_t - phi_b
    out = {"tas": tg, "tasmax": tx, "tasmin": tn}
    acc = TDEP["acc"] if years is not None else None
    edge = None
    if TDEP["edge"] is not None:   # `_te<d0>`: per target-year factor from the nearest-donor warp distance (tdep_edge)
        edge = TDEP["edge"][years] if years is not None else TDEP["edge"][:1].expand(d.shape[0])
    for i, v in enumerate(IX.TEMP_VARS):
        if TDEP.get("vars") is not None and v not in TDEP["vars"]:   # `_tv`: variable not selected, left as warped
            continue
        x0 = out[v]
        y = x0
        if TDEP["ds_iav"] is not None:
            y = iav_scale(warp, i, y, phi_t, d, edge)
            if acc is not None:
                acc[v]["iav0"][years] += iav_anom(warp, i, x0, phi_t).pow(2)
                acc[v]["iav1"][years] += iav_anom(warp, i, y, phi_t).pow(2)
        if TDEP["br"] is not None:
            dr = torch.einsum("mck,bck->bmc", TDEP["br"][i], d)                                 # (B, 12, C)
            c = TDEP["s_pers"] * dr / (1 - TDEP["rbar"][i][None].pow(2)).clamp_min(0.1)
            y = TQ.ar_filter(y, c.clamp(-0.5, 0.5))
        if TDEP["bz"] is not None:
            dz = torch.einsum("mlck,bck->bmlc", TDEP["bz"][i], d)                               # (B, 12, L, C)
            y = TQ.shape_map(y, dz, TDEP["s_shape"] if edge is None else TDEP["s_shape"] * edge[:, None, None], TDEP["wmat"])
        if acc is not None:
            sk0, r0 = TQ.month_moments(x0)
            sk1, r1 = TQ.month_moments(y)
            acc[v]["skew"][years] += sk1
            acc[v]["dskew"][years] += sk1 - sk0
            acc[v]["r1"][years] += r1
            acc[v]["dr1"][years] += r1 - r0
        out[v] = y
    tg = out["tas"]
    return torch.maximum(out["tasmax"], tg), torch.minimum(out["tasmin"], tg), tg


@torch.no_grad()
def pr_kernel(ctx: Ctx, phi_t: torch.Tensor, rows: np.ndarray, h: float) -> torch.Tensor:
    """`pd<h>`: (T, B) Gaussian weights for precipitation's OWN donor years, in the size of the precipitation warp a
    donor needs: region-weighted RMS over cells, months and quantile levels of the fitted quantile shift between the
    target's and the donor's forcing (GMT line, plus the aerosol term if used), in units of the residual interannual
    sd of that windowed quantile. Spell lengths and multi-day totals come from the donor's own day sequence and
    cannot be warped, so precipitation wants many donors that need little warp, not the donors temperature wants."""
    dev = ctx.device
    br = torch.as_tensor(rows, device=dev)
    a_, b_ = PRQD["a"], PRQD["b"]
    wt = (ctx.w_cell[None, None] / PRQD["rvar"].clamp_min(1e-4)).sqrt()                          # (12, L, C)
    xs = PRQD.get("extra")

    def shift(phi: torch.Tensor, m: int) -> torch.Tensor:                                        # (N, L*C) weighted fitted quantiles
        q = b_[m][None] * phi[:, None, :, 0]
        if xs:
            z = phi[:, :, PRQD["xcol"]] - PRQD["za"][None] - PRQD["zb"][None] * phi[:, :, 0]
            q = q + xs * PRQD["c"][m][None] * z[:, None]
        return (q * wt[m][None]).flatten(1).double()

    d2 = torch.zeros(phi_t.shape[0], len(rows), dtype=torch.float64, device=dev)
    for m in range(12):
        st, sb = shift(phi_t, m), shift(ctx.bank_phi[br], m)
        d2 += (st ** 2).sum(1)[:, None] + (sb ** 2).sum(1)[None, :] - 2 * st @ sb.T
    d2 = d2.clamp_min(0) / (12 * a_.shape[1])
    return torch.exp(-0.5 * d2 / h ** 2).float()


@torch.no_grad()
def warp_kernel(ctx: Ctx, warp: IX.Warp, phi_t: torch.Tensor, rows: np.ndarray, keys: list[str], h: float) -> torch.Tensor:
    """`_kwarp`: (T, B) Gaussian weights in the size of the warp a donor year needs, instead of in GMT alone.
    Distance = region-weighted RMS over cells, months and the three temperatures of the predicted monthly-mean
    shift A.(phi_target - phi_donor), in units of the cell-month's residual interannual sd (moment-fit rows of
    `keys`). It sees every forcing feature, so a donor with the right GMT but another aerosol state is far."""
    dev = ctx.device
    fr = torch.as_tensor(np.flatnonzero(ctx.use_mask(keys, ctx.fit_seg)), device=dev)
    br = torch.as_tensor(rows, device=dev)
    d2 = torch.zeros(phi_t.shape[0], len(rows), dtype=torch.float64, device=dev)
    for i, v in enumerate(IX.TEMP_VARS):
        a = warp.coef_a(i)                                                       # (12, C, K)
        res = ctx.fit_mm[v][fr] - torch.einsum("rck,mck->rmc", ctx.fit_x[fr], a)
        wt = (ctx.w_cell[None] / res.var(0).clamp_min(1e-4)).sqrt()              # (12, C)
        st = (torch.einsum("tck,mck->tmc", phi_t, a) * wt[None]).flatten(1).double()
        sb = (torch.einsum("bck,mck->bmc", ctx.bank_phi[br], a) * wt[None]).flatten(1).double()
        d2 += (st ** 2).sum(1)[:, None] + (sb ** 2).sum(1)[None, :] - 2 * st @ sb.T
    d2 = d2.clamp_min(0) / (3 * 12)   # w_cell sums to 1 -> mean over variables and months, weighted over cells
    if KERNEL == "warpx":
        # `_kwarpx`: distance counted from the nearest donor of each target year, so the kernel keeps its bandwidth
        # where the bank does not reach the target (extrapolation) instead of collapsing onto the few nearest years
        d = d2.sqrt()
        d2 = (d - d.min(1, keepdim=True).values) ** 2
    if KERNEL == "warpn":
        # `_kwarpn`: bandwidth per target year h_t = h / sqrt(1 + (d_min / h)^2): broad (h) where a donor year
        # needs almost no warp, i.e. the bank brackets the target, and narrowing toward the nearest years as the
        # nearest donor gets far (edge of the bank). No extra parameter.
        dmin2 = d2.min(1, keepdim=True).values
        return torch.exp(-0.5 * d2 * (1 + dmin2 / h ** 2) / h ** 2).float()
    return torch.exp(-0.5 * d2 / h ** 2).float()


MEAN_H_GRID = (1.0, 1.25, 1.5, 2.0, 3.0)


@torch.no_grad()
def kernel_mean(ctx: Ctx, warp: IX.Warp, key: str, keys: list[str], amp: float, h: float,
                local_linear: bool = False, ll_lambda: float = 0.0) -> dict[str, torch.Tensor]:
    """`_mh`: (86, 12, C) per temperature variable, the donor-kernel-weighted warped monthly mean
    sum_b p_tb (mm_b + A.(phi_t - phi_b)) = the moment warp's ensemble monthly mean up to Monte-Carlo noise and the
    2015 anchor; p = the warp kernel of width h over the bank rows of `keys`, normalized per target year.
    local_linear (`_mhll`): p replaced by the local-linear equivalent weights in the scalar coordinate z = the warp's
    predicted global-mean annual tas (A_tas.phi, cell-weighted, month-mean), so the donor residual level is the intercept
    of a p-weighted linear fit on z_b - z_t (removes the first-order one-sided bias where the bank stops short of z_t)."""
    dev = ctx.device
    rows = np.flatnonzero(ctx.use_mask(keys, ctx.bank_seg))
    phi_t = target_phi(ctx, key, amp)
    p = warp_kernel(ctx, warp, phi_t, rows, keys, h).double()
    p = p / p.sum(1, keepdim=True).clamp_min(1e-300)
    if local_linear:
        a0 = warp.coef_a(0).double()
        w = ctx.w_cell.double()
        zt = (torch.einsum("tck,mck->tmc", phi_t.double(), a0) * w).sum(-1).mean(1)
        zb = (torch.einsum("bck,mck->bmc", ctx.bank_phi[torch.as_tensor(rows, device=dev)].double(), a0) * w).sum(-1).mean(1)
        u = zb[None, :] - zt[:, None]                                            # (T, B), K
        s1, s2 = (p * u).sum(1, keepdim=True), (p * u * u).sum(1, keepdim=True)
        # ll_lambda (`_mhllr`, K^2): ridge on the slope, shrinking it toward 0 (lambda -> inf: local-constant at h)
        p = p * (s2 + ll_lambda - u * s1) / (s2 + ll_lambda - s1 ** 2).clamp_min(1e-12)   # sums to 1
    p = p.float()
    fit_index = {(int(s_), int(u_)): i for i, (s_, u_) in enumerate(zip(ctx.fit_seg, ctx.fit_u))}
    fr = torch.as_tensor([fit_index[(int(ctx.bank_seg[b]), int(ctx.bank_u[b]))] for b in rows], device=dev)
    pb = ctx.bank_phi[torch.as_tensor(rows, device=dev)]
    out = {}
    for i, v in enumerate(IX.TEMP_VARS):
        a = warp.coef_a(i)
        r = ctx.fit_mm[v][fr] - torch.einsum("bck,mck->bmc", pb, a)          # donor monthly residual about A.phi_b
        out[v] = torch.einsum("tb,bmc->tmc", p, r) + torch.einsum("tck,mck->tmc", phi_t, a)
    return out


def mean_h_inner(ctx: Ctx, args) -> dict:
    """`_mhauto`: the mean-level kernel width from the training-only inner tasks (fit historical + one training SSP,
    predict the other; deployment: leave one SSP out): weighted MSE of kernel_mean (amp 1) against the validation
    SSP's 21-y smoothed monthly means, summed over the 3 temperatures, mean over tasks; grid MEAN_H_GRID."""
    F = ctx.F
    tasks = [([F.train[0]], F.train[1]), ([F.train[1]], F.train[0])] if len(F.train) == 2 else \
        [([k for k in F.train if k != va], va) for va in F.train]
    err = {h: 0.0 for h in MEAN_H_GRID}
    per_task = []
    # fit_warp re-fits the module globals PRQD (precipitation quantile lines) and TDEP; this runs AFTER the final warp,
    # so the final fit's globals are restored afterwards (otherwise the held-out render uses an inner task's pr fit)
    global PRQD, TDEP
    saved = (PRQD, TDEP)
    try:
        for trs, va in tasks:
            warp = fit_warp(ctx, trs, args)
            tru = {v: smooth_truth_mm(F, va, v, 10, ctx.device) for v in IX.TEMP_VARS}
            row = {}
            for h in MEAN_H_GRID:
                km = kernel_mean(ctx, warp, va, trs, 1.0, h)
                e = sum(float(((km[v] - tru[v]) ** 2 * ctx.w_cell).sum(-1).mean()) for v in IX.TEMP_VARS)
                row[str(h)] = e
                err[h] += e / len(tasks)
            per_task.append({"fit": "+".join(trs), "val": va, "mse": row})
            del warp
            torch.cuda.empty_cache()
    finally:
        PRQD, TDEP = saved
    chosen = min(err, key=err.get)
    return {"grid": list(MEAN_H_GRID), "mse_mean": {str(h): e for h, e in err.items()}, "tasks": per_task, "chosen": chosen}


MEAN_HG_D0_GRID = (0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, float("inf"))


@torch.no_grad()
def kernel_dmin(ctx: Ctx, warp: IX.Warp, key: str, keys: list[str], amp: float) -> np.ndarray:
    """`_mhg`: (86,) nearest-donor distance d_min per target year in the `_kwarp` metric (residual-sd units), as `_te`:
    from the h = 1 kernel exp(-0.5 d^2) over the bank rows of `keys` (held-out / validation years are not in the bank)."""
    if KERNEL != "warp":
        raise ValueError(f"--mean-hg needs --kernel warp (d_min is read off the plain warp kernel), got {KERNEL!r}")
    rows = np.flatnonzero(ctx.use_mask(keys, ctx.bank_seg))
    p = warp_kernel(ctx, warp, target_phi(ctx, key, amp), rows, keys, 1.0).double().cpu().numpy()
    return np.sqrt(np.maximum(-2.0 * np.log(np.maximum(p.max(1), 1e-300)), 0.0))


def mean_hg_gate(dmin: np.ndarray, d0: float) -> np.ndarray:
    """`_mhg`: 1 where the nearest donor is within d0 (the bank brackets the target), linear to 0 at 2 d0, 0 beyond."""
    return np.ones_like(dmin) if not np.isfinite(d0) else np.clip(2.0 - dmin / d0, 0.0, 1.0)


def mean_hg_inner(ctx: Ctx, args) -> dict:
    """`_mhgauto`: (H2, d0) from the training-only inner tasks (same tasks and loss as `_mhauto`): prediction
    k_1 + g_t (k_H2 - k_1), g_t = mean_hg_gate(d_min_t, d0); grid MEAN_H_GRID x MEAN_HG_D0_GRID (d0 = inf is `_mh`)."""
    F = ctx.F
    tasks = [([F.train[0]], F.train[1]), ([F.train[1]], F.train[0])] if len(F.train) == 2 else \
        [([k for k in F.train if k != va], va) for va in F.train]
    grid = [(h2, d0) for h2 in MEAN_H_GRID for d0 in MEAN_HG_D0_GRID]
    err = {g: 0.0 for g in grid}
    per_task = []
    # fit_warp re-fits the module globals PRQD and TDEP; restore the final fit's globals afterwards (see mean_h_inner)
    global PRQD, TDEP
    saved = (PRQD, TDEP)
    try:
        for trs, va in tasks:
            warp = fit_warp(ctx, trs, args)
            tru = {v: smooth_truth_mm(F, va, v, 10, ctx.device) for v in IX.TEMP_VARS}
            dmin = kernel_dmin(ctx, warp, va, trs, 1.0)
            k1 = kernel_mean(ctx, warp, va, trs, 1.0, args.h)
            row = {}
            for h2 in MEAN_H_GRID:
                kh = kernel_mean(ctx, warp, va, trs, 1.0, h2)
                for d0 in MEAN_HG_D0_GRID:
                    g = torch.as_tensor(mean_hg_gate(dmin, d0), dtype=torch.float32, device=ctx.device)[:, None, None]
                    e = sum(float(((k1[v] + g * (kh[v] - k1[v]) - tru[v]) ** 2 * ctx.w_cell).sum(-1).mean())
                            for v in IX.TEMP_VARS)
                    row[f"{h2:g}/{d0:g}"] = e
                    err[(h2, d0)] += e / len(tasks)
            per_task.append({"fit": "+".join(trs), "val": va, "mse": row,
                             "dmin_q10_50_90_max": np.quantile(dmin, [0.1, 0.5, 0.9, 1.0]).round(4).tolist()})
            del warp
            torch.cuda.empty_cache()
    finally:
        PRQD, TDEP = saved
    chosen = min(err, key=err.get)
    return {"h2_grid": list(MEAN_H_GRID), "d0_grid": [f"{d:g}" for d in MEAN_HG_D0_GRID],
            "mse_mean": {f"{h2:g}/{d0:g}": e for (h2, d0), e in err.items()}, "tasks": per_task,
            "chosen": {"h2": chosen[0], "d0": f"{chosen[1]:g}"}}


MEAN_HLL_GRID = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


def mean_hll_inner(ctx: Ctx, args) -> dict:
    """`_mhllauto`: width H2 of the local-linear kernel mean from the training-only inner tasks (same tasks and loss as
    `_mhauto`); candidates: none (v13, local-constant at --h) and local-linear at each H2 in MEAN_HLL_GRID."""
    F = ctx.F
    tasks = [([F.train[0]], F.train[1]), ([F.train[1]], F.train[0])] if len(F.train) == 2 else \
        [([k for k in F.train if k != va], va) for va in F.train]
    cands = ["none"] + [f"{h2:g}" for h2 in MEAN_HLL_GRID]
    err = {c: 0.0 for c in cands}
    per_task = []
    # fit_warp re-fits the module globals PRQD and TDEP; restore the final fit's globals afterwards (see mean_h_inner)
    global PRQD, TDEP
    saved = (PRQD, TDEP)
    try:
        for trs, va in tasks:
            warp = fit_warp(ctx, trs, args)
            tru = {v: smooth_truth_mm(F, va, v, 10, ctx.device) for v in IX.TEMP_VARS}
            row = {}
            for c in cands:
                km = kernel_mean(ctx, warp, va, trs, 1.0, args.h) if c == "none" else \
                    kernel_mean(ctx, warp, va, trs, 1.0, float(c), local_linear=True)
                e = sum(float(((km[v] - tru[v]) ** 2 * ctx.w_cell).sum(-1).mean()) for v in IX.TEMP_VARS)
                row[c] = e
                err[c] += e / len(tasks)
            per_task.append({"fit": "+".join(trs), "val": va, "mse": row})
            del warp
            torch.cuda.empty_cache()
    finally:
        PRQD, TDEP = saved
    chosen = min(err, key=err.get)
    return {"candidates": cands, "mse_mean": err, "tasks": per_task, "chosen": chosen}


MEAN_HLLR_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0)
# `_lw` (2026-12-13): the inner MSE fell monotonically up to lambda = 1 (grid edge) on all 3 folds; lambda -> inf is the
# local-constant mean at H2 (`_mhauto`), so the optimum may lie in (1, inf)
MEAN_HLLR_LAMBDAS_WIDE = (0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)


def mean_hllr_inner(ctx: Ctx, args) -> dict:
    """`_mhllrauto`: (H2, lambda) of the ridge-shrunk local-linear kernel mean from the training-only inner tasks (same
    tasks and loss as `_mhauto`); candidates: none (v13) and MEAN_H_GRID x MEAN_HLLR_LAMBDAS (lambda in K^2 on the
    slope in z = warp-predicted global-mean annual tas)."""
    F = ctx.F
    tasks = [([F.train[0]], F.train[1]), ([F.train[1]], F.train[0])] if len(F.train) == 2 else \
        [([k for k in F.train if k != va], va) for va in F.train]
    lams = MEAN_HLLR_LAMBDAS_WIDE if args.mean_hllr_wide else MEAN_HLLR_LAMBDAS
    cands = ["none"] + [f"{h2:g}/{lam:g}" for h2 in MEAN_H_GRID for lam in lams]
    err = {c: 0.0 for c in cands}
    per_task = []
    # fit_warp re-fits the module globals PRQD and TDEP; restore the final fit's globals afterwards (see mean_h_inner)
    global PRQD, TDEP
    saved = (PRQD, TDEP)
    try:
        for trs, va in tasks:
            warp = fit_warp(ctx, trs, args)
            tru = {v: smooth_truth_mm(F, va, v, 10, ctx.device) for v in IX.TEMP_VARS}
            row = {}
            for c in cands:
                if c == "none":
                    km = kernel_mean(ctx, warp, va, trs, 1.0, args.h)
                else:
                    h2, lam = (float(x) for x in c.split("/"))
                    km = kernel_mean(ctx, warp, va, trs, 1.0, h2, local_linear=True, ll_lambda=lam)
                e = sum(float(((km[v] - tru[v]) ** 2 * ctx.w_cell).sum(-1).mean()) for v in IX.TEMP_VARS)
                row[c] = e
                err[c] += e / len(tasks)
            per_task.append({"fit": "+".join(trs), "val": va, "mse": row})
            del warp
            torch.cuda.empty_cache()
    finally:
        PRQD, TDEP = saved
    chosen = min(err, key=err.get)
    return {"candidates": cands, "mse_mean": err, "tasks": per_task, "chosen": chosen}


def ustat_loss(ctx: Ctx, warp: IX.Warp, phi_t: torch.Tensor, y: dict[str, torch.Tensor],
               wn: dict[str, torch.Tensor], n_days: torch.Tensor, b: torch.Tensor,
               tau: float) -> tuple[torch.Tensor, dict[str, float]]:
    """Unbiased estimate of sum_cells w * (E_bank[index] - truth)^2 / var, mean over temperature indices.
    b (B, 2): two independent bank draws per target; the product of their errors has the squared bias of
    the bank mean as expectation (no variance term that would reward shrinking the weather)."""
    flat = b.reshape(-1)
    xb = {v: ctx.bank[v][flat] for v in IX.TEMP_VARS}
    tx, tn, tg = warp.temps(xb, phi_t.repeat_interleave(2, dim=0), ctx.bank_phi[flat])
    idx = IX.ste_temp_indices(tx, tn, tg, ctx.thr, n_days.repeat_interleave(2), tau)
    parts, total = {}, 0.0
    for k in IX.TEMP_INDICES:
        d = idx[k].view(b.shape[0], 2, -1) - y[k][:, None]
        lk = ((d[:, 0] * d[:, 1] * wn[k]).mean(0) * ctx.w_cell).sum()
        parts[k] = float(lk.detach())
        total = total + lk
    return total / len(IX.TEMP_INDICES), parts


def train(ctx: Ctx, warp: IX.Warp, keys: list[str], args, curves: Path, tag: str, val_key: str | None,
          on_epoch: Callable[[int], None] | None = None) -> None:
    """Adam on A and S through the indices. Targets = the bank years themselves (their own true indices);
    each is rendered from two other bank years drawn by the GMT kernel."""
    dev = ctx.device
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    rows = torch.as_tensor(np.flatnonzero(ctx.use_mask(keys, ctx.bank_seg)), device=dev)
    seg, u = ctx.bank_seg[rows.cpu().numpy()], ctx.bank_u[rows.cpu().numpy()]
    w = kernel(ctx.bank_g[rows], ctx.bank_g[rows], args.h, args.neff_min)
    excl = (seg[:, None] == seg[None, :]) & (np.abs(u[:, None] - u[None, :]) <= 2)
    excl |= (u[:, None] == u[None, :]) & (u[:, None] >= N_HIST) & (u[:, None] < N_HIST + IC_YEARS)
    w = w.masked_fill(torch.as_tensor(excl, device=dev), 0.0) + 1e-12
    nd = torch.as_tensor(n_days_of(ctx.bank_u), device=dev)
    a0, s0 = warp.A.detach().clone(), warp.S.detach().clone()
    pa = ([warp.A] if args.level in ("cell", "both") else []) + ([warp.Ar] if args.level != "cell" else [])
    ps = ([warp.S] if args.level in ("cell", "both") else []) + ([warp.Sr] if args.level != "cell" else [])
    if warp.tail:
        ps += ([warp.T] if args.level in ("cell", "both") else []) + ([warp.Tr] if args.level != "cell" else [])
    opt = torch.optim.Adam([{"params": pa, "lr": args.lr}, {"params": ps, "lr": args.lr * args.lr_s_ratio}])
    steps = args.epochs * math.ceil(len(rows) / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    if val_key is not None:
        vy = {k: torch.as_tensor(ctx.truth[val_key][k][:, ctx.F.land_idx], device=dev) for k in IX.TEMP_INDICES}
        vwn = {k: var_weights(p) for k, p in vy.items()}
        vu = np.arange(N_HIST, N_ALL)
        vw = kernel(torch.as_tensor(ctx.F.ghat[val_key][vu], dtype=torch.float32, device=dev), ctx.bank_g[rows], args.h, args.neff_min)
        vnd = torch.as_tensor(n_days_of(vu), device=dev)

    @torch.no_grad()
    def val_loss() -> tuple[float, dict[str, float]]:
        g2 = torch.Generator(device=dev).manual_seed(12345)
        tot, parts = 0.0, {k: 0.0 for k in IX.TEMP_INDICES}
        for rep in range(args.val_reps):
            for c in torch.arange(86, device=dev).split(args.batch):
                b = rows[torch.multinomial(vw[c], 2, replacement=False, generator=g2)]
                loss, p = ustat_loss(ctx, warp, ctx.phi[val_key][N_HIST:][c], {k: v[c] for k, v in vy.items()},
                                     {k: v[c] for k, v in vwn.items()}, vnd[c], b, args.tau)
                tot += float(loss) * len(c) / 86 / args.val_reps
                for k in parts:
                    parts[k] += p[k] * len(c) / 86 / args.val_reps
        return tot, parts

    def record(ep: int, tr: float | None, tr_parts: dict | None, sec: float) -> None:
        rec = {"task": tag, "epoch": ep, "train_loss": tr, "train_parts": tr_parts, "sec": sec,
               "dA_rms": float((warp.A.detach() - a0).pow(2).mean().sqrt()),
               "dS_rms": float((warp.S.detach() - s0).pow(2).mean().sqrt()),
               "Ar_rms": float(warp.Ar.detach().pow(2).mean().sqrt()), "Sr_rms": float(warp.Sr.detach().pow(2).mean().sqrt())}
        if val_key is not None:
            rec["val_loss"], rec["val_parts"] = val_loss()
        with curves.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  [{tag}] epoch {ep}: train {tr if tr is None else round(tr, 5)} val {rec.get('val_loss')} "
            f"dA {rec['dA_rms']:.4f} dS {rec['dS_rms']:.4f} Ar {rec['Ar_rms']:.4f} Sr {rec['Sr_rms']:.4f} ({sec:.0f}s)")
        if on_epoch is not None:
            on_epoch(ep)

    t0 = time.time()
    record(0, None, None, 0.0)
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(rows), device=dev, generator=gen)
        tot, parts = 0.0, {k: 0.0 for k in IX.TEMP_INDICES}
        for c in perm.split(args.batch):
            b = rows[torch.multinomial(w[c], 2, replacement=False, generator=gen)]
            t_rows = rows[c]
            loss, p = ustat_loss(ctx, warp, ctx.bank_phi[t_rows], {k: ctx.bank_truth[k][t_rows] for k in IX.TEMP_INDICES},
                                 {k: ctx.bank_wn[k][t_rows] for k in IX.TEMP_INDICES}, nd[t_rows], b, args.tau)
            reg = args.wd * ((warp.A - a0).pow(2).mean() + 100.0 * (warp.S - s0).pow(2).mean())
            opt.zero_grad(set_to_none=True)
            (loss + reg).backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(c) / len(rows)
            for k in parts:
                parts[k] += p[k] * len(c) / len(rows)
        if not math.isfinite(tot):
            raise RuntimeError(f"non-finite training loss at epoch {ep}")
        record(ep, tot, parts, time.time() - t0)


# ------------------------------------------------------------------ rendering and scoring
def target_phi(ctx: Ctx, key: str, amp: float) -> torch.Tensor:
    """(86, C, K) target features. amp != 1 scales them about the target's own 2015-2080 mean
    (response amplitude, the pipeline's analogue of qshift's `_ampscm`)."""
    p = ctx.phi[key][N_HIST:]
    if amp == 1.0:
        return p
    mid = p[:66].mean(0, keepdim=True)
    return mid + amp * (p - mid)   # amp 0 broadcasts to the constant 2015-2080 mean


@torch.no_grad()
def dtr_term(ctx: Ctx, warp: IX.Warp, key: str, rows: np.ndarray, amp: float, gain: torch.Tensor | None,
             dyn: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    """`_dtraer<s>` (forcing probe #2, DTR-only form): per cell, an OLS of the annual-mean tasmax and tasmin of the bank rows
    (training data of this render only) on [1, g, lnCO2, gSO2] -- the forcing set that separates the GHG and aerosol
    effects on the diurnal range -- predicts each target year's change from the 2015-2034 mean. Returns the predicted
    change of DTR = tasmax - tasmin minus the warp's own implied DTR change (A.phi with the render's amp / gain), (86, C).
    The mean warming level is left to the warp (the two disagree on it by up to 1.5 K in the inner tasks)."""
    if DTR_MODE in ("reg", "res", "restn"):
        return dtr_term_reg(ctx, key, rows, warp if DTR_MODE != "reg" else None)
    dev = ctx.device
    codes = SPEC.split("+")
    if any(c not in ("g", "g2", "gslow", "co2") for c in codes[:codes.index("gaer")]) or "co2" not in codes:
        raise ValueError(f"--dtr-aer needs a spec with g, co2, gaer and only one-column codes before gaer, got {SPEC!r}")
    cols = [0, codes.index("co2"), codes.index("gaer")]          # g, lnCO2, first gaer column = gSO2 (standardized)
    nd_b = torch.as_tensor(n_days_of(ctx.bank_u[rows]), device=dev)
    ann = {v: [] for v in ("tasmax", "tasmin")}
    for blk in torch.as_tensor(rows, device=dev).split(16):
        valid = (torch.arange(365, device=dev)[None, :] < nd_b[:len(blk)][:, None]).float()[:, :, None]
        nd_b = nd_b[len(blk):]
        for v in ann:
            ann[v].append((ctx.bank[v][blk] * valid).sum(1) / valid.sum(1))
    Xb = torch.cat([torch.ones(len(rows), ctx.bank_phi.shape[1], 1, device=dev),
                    ctx.bank_phi[torch.as_tensor(rows, device=dev)][:, :, cols]], 2).double()       # (B, C, 4)
    G = torch.einsum("bcp,bcq->cpq", Xb, Xb)
    p_t = ctx.phi[key][N_HIST:][:, :, cols].double()                                                 # unscaled target forcing
    X_t = torch.cat([torch.ones(86, p_t.shape[1], 1, device=dev, dtype=torch.float64), p_t], 2)
    phi_t = target_phi(ctx, key, amp)
    w_m = torch.as_tensor(np.diff(IX.MONTH_STARTS) / 365.0, device=dev, dtype=torch.float32)       # month weights
    out = []
    for i, v in ((1, "tasmax"), (2, "tasmin")):
        y = torch.cat(ann[v]).double()                                                               # (B, C)
        beta = torch.linalg.solve(G, torch.einsum("bcp,bc->cp", Xb, y)[..., None])[..., 0]          # (C, 4)
        cand = torch.einsum("tcp,cp->tc", X_t, beta).float()
        a = warp.coef_a(i)                                                                           # (12, C, K)
        m = torch.einsum("mck,tck->tmc", a, phi_t)
        if gain is not None:
            m = m + gain[i][None] * torch.einsum("mck,tck->tmc", a, dyn)
        impl = (m * w_m[None, :, None]).sum(1)                                                       # (86, C)
        cand, impl = cand - cand[:20].mean(0), impl - impl[:20].mean(0)
        out.append(cand - impl)
    d_dtr = out[0] - out[1]
    info = {"dtr_late_mean_K": float(d_dtr[66:].mean()), "dtr_late_abs_mean_K": float(d_dtr[66:].mean(0).abs().mean())}
    return d_dtr, info


@torch.no_grad()
def dtr_term_reg(ctx: Ctx, key: str, rows: np.ndarray, warp: IX.Warp | None = None) -> tuple[torch.Tensor, dict]:
    """`_dtraerr<s>` (probe #2 v2): the aerosol term alone. Per AR6 region, an OLS of the region-mean annual DTR of the
    bank rows (training data of this render only) on [1, g, lnCO2, gSO2]; the gSO2 slopes are shrunk toward their
    precision-weighted global mean by empirical Bayes (method-of-moments between-region variance, AR(1)-inflated
    standard errors), closed form. Returns beta_SO2[region] x (gSO2_t - its 2015-2034 mean), (86, C).
    v3 (warp given, `_dtraerx` / `_dtraerxn`): the regression target is the bank DTR minus the warp's own implied DTR
    (A.phi_bank of tasmax minus tasmin), so beta is only what the warp's features miss; and the target's gSO2 is clipped
    to the bank rows' range before the change is taken (no extrapolation of the linear aerosol term)."""
    dev = ctx.device
    codes = SPEC.split("+")
    if any(c not in ("g", "g2", "gslow", "co2") for c in codes[:codes.index("gaer")]) or "co2" not in codes:
        raise ValueError(f"--dtr-aer needs a spec with g, co2, gaer and only one-column codes before gaer, got {SPEC!r}")
    cols = [0, codes.index("co2"), codes.index("gaer")]
    nd_b = n_days_of(ctx.bank_u[rows])
    reg = np.unique(ctx.F.region, return_inverse=True)[1]
    n_g = int(reg.max()) + 1
    w_m = torch.as_tensor(np.diff(IX.MONTH_STARTS) / 365.0, device=dev, dtype=torch.float64)
    reg_t = torch.as_tensor(reg, dtype=torch.long, device=dev)
    cnt = torch.zeros(n_g, dtype=torch.float64, device=dev).index_add_(0, reg_t, torch.ones(len(reg), dtype=torch.float64, device=dev))
    Y = []
    for i0 in range(0, len(rows), 16):
        blk = torch.as_tensor(rows[i0:i0 + 16], device=dev)
        valid = (torch.arange(365, device=dev)[None, :] < torch.as_tensor(nd_b[i0:i0 + 16], device=dev)[:, None]).double()[:, :, None]
        d = ((ctx.bank["tasmax"][blk] - ctx.bank["tasmin"][blk]).double() * valid).sum(1) / valid.sum(1)   # (b, C)
        if warp is not None:
            ph = ctx.bank_phi[blk]                                                                        # (b, C, K)
            imp = torch.einsum("mck,bck->bmc", warp.coef_a(1) - warp.coef_a(2), ph).double()             # (b, 12, C)
            d = d - (imp * w_m[None, :, None]).sum(1)
        Y.append(torch.zeros(len(blk), n_g, dtype=torch.float64, device=dev).index_add_(1, reg_t, d) / cnt)
    Y = torch.cat(Y).cpu().numpy()                                                                     # (B, G)
    # bank rows ordered by segment then year: the residual lag-1 r is computed within each segment
    X = np.column_stack([np.ones(len(rows)), ctx.bank_phi[torch.as_tensor(rows, device=dev)][:, 0, cols].double().cpu().numpy()])
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y
    E = Y - X @ B
    seg = ctx.bank_seg[rows]
    same = seg[1:] == seg[:-1]
    r1 = np.clip(np.array([np.corrcoef(E[1:, j][same], E[:-1, j][same])[0, 1] for j in range(n_g)]), 0.0, 0.95)
    se2 = (E ** 2).sum(0) / (len(X) - X.shape[1]) * (1 + r1) / (1 - r1) * XtXi[3, 3]
    b = B[3]
    bg = float((b / se2).sum() / (1 / se2).sum())
    tau2 = max(float(np.var(b) - np.mean(se2)), 0.0)
    lam = se2 / (tau2 + se2) if tau2 > 0 else np.ones(n_g)
    bs = lam * bg + (1 - lam) * b
    a_t = ctx.phi[key][N_HIST:][:, 0, cols[2]].double()
    n_clip = 0
    if warp is not None:
        lo, hi = float(X[:, 3].min()), float(X[:, 3].max())
        n_clip = int(((a_t < lo) | (a_t > hi)).sum())
        a_t = a_t.clamp(lo, hi)
    da = a_t - a_t[:20].mean()
    out = (da[:, None] * torch.as_tensor(bs[reg], device=dev)[None]).float()                          # (86, C)
    info = {"mode": DTR_MODE, "years_clipped": n_clip, "beta_global": bg, "tau2": tau2, "shrink_median": float(np.median(lam)),
            "beta_p10_p90": np.quantile(bs, [0.1, 0.9]).tolist(), "dtr_late_mean_K": float(out[66:].mean()),
            "dtr_late_abs_mean_K": float(out[66:].mean(0).abs().mean())}
    return out, info


@torch.no_grad()
def dtr_warp_setup(ctx: Ctx, warp: IX.Warp, key: str, rows: np.ndarray, amp: float) -> dict:
    """`_dtraerw<s>` (probe #2 v4): inside the warp's mean shift A.(phi_t - phi_b), the aerosol part of the DTR response
    (tasmax minus tasmin coefficient on every aerosol feature: the 3 global gaer columns and the 6 local aer tokens; month
    mean, per cell) is replaced by its AR6-region mean (pooled over the region's cells), and the target's aerosol
    features entering it are tapered softly beyond the bank rows' per-cell range: g~ = edge -/+ w tanh(|g - edge| / w).
    The per-cell mean-temperature part and every non-aerosol coefficient are unchanged. The gSO2 column alone carries
    only 0.002-0.005 K of late-century DTR change in v13's warps, hence all aerosol columns.
    Returns what the render loop needs for the extra shift +-1/2 s sum_k [d_r (g~_t - g_b) - d_c (g_t - g_b)]."""
    dev = ctx.device
    codes = SPEC.split("+")
    width = {"gaer": 3, "aer": 6}
    if any(c not in ("g", "g2", "gslow", "co2", "gaer", "aer") for c in codes) or "gaer" not in codes:
        raise ValueError(f"--dtr-aer-mode warp supports specs of g/g2/gslow/co2/gaer/aer only, got {SPEC!r}")
    cols, pos = [], 0
    for c in codes:
        w_ = width.get(c, 1)
        if c in width:
            cols += list(range(pos, pos + w_))
        pos += w_
    cols_t = torch.as_tensor(cols, device=dev)
    d_c = (warp.coef_a(1)[:, :, cols_t] - warp.coef_a(2)[:, :, cols_t]).float().mean(0)                 # (C, k) month mean
    reg = torch.as_tensor(np.unique(ctx.F.region, return_inverse=True)[1], dtype=torch.long, device=dev)
    n_g = int(reg.max()) + 1
    cnt = torch.zeros(n_g, device=dev).index_add_(0, reg, torch.ones(len(reg), device=dev))
    d_r = (torch.zeros(n_g, len(cols), device=dev).index_add_(0, reg, d_c) / cnt[:, None])[reg]          # (C, k)
    gb = ctx.bank_phi[torch.as_tensor(rows, device=dev)][:, :, cols_t].float()                           # (B, C, k)
    lo, hi = gb.min(0).values, gb.max(0).values
    g_t = target_phi(ctx, key, amp)[:, :, cols_t].float()                                                # (86, C, k)
    w = DTR_TAPER
    g_tt = torch.where(g_t < lo, lo - w * torch.tanh((lo - g_t) / w), torch.where(g_t > hi, hi + w * torch.tanh((g_t - hi) / w), g_t))
    gbar = gb.mean(0)
    full = ((g_tt - gbar) * d_r[None]).sum(2) - ((g_t - gbar) * d_c[None]).sum(2)                         # (86, C) vs bank-mean donor
    ch = full[66:].mean(0) - full[:20].mean(0)
    info = {"mode": "warp", "n_aer_cols": len(cols), "cells_years_tapered_frac": float(((g_t < lo) | (g_t > hi)).any(2).float().mean()),
            "taper_w": w, "dc_abs_mean": float(d_c.abs().mean()), "dc_minus_dr_abs_mean": float((d_c - d_r).abs().mean()),
            "approx_late_change_abs_K": float(ch.abs().mean()), "approx_late_change_mean_K": float(ch.mean())}
    return {"cols": cols_t, "d_c": d_c, "d_r": d_r, "g_t": g_t, "g_tt": g_tt, "info": info}


@torch.no_grad()
def dtr_own_setup(ctx: Ctx, warp: IX.Warp, key: str, rows: np.ndarray, amp: float) -> dict:
    """`_dtraero<s>` (probe #2 v5): DTR as its own fitted response. Per AR6 region, an OLS of the region-mean annual DTR
    of the bank rows (training data of this render only) on [1, g, lnCO2, gSO2], with the target's gSO2 tapered beyond
    the bank range (edge -/+ w tanh(|g - edge| / w)). It replaces the DTR response the warp implies through its tasmax /
    tasmin fits on all features, (A_tx - A_tn).phi (month mean): extra shift per target year t and donor b
    +-1/2 s [beta_r.(x~_t - x_b) - (d_imp(phi_t) - d_imp(phi_b))]."""
    dev = ctx.device
    codes = SPEC.split("+")
    if any(c not in ("g", "g2", "gslow", "co2") for c in codes[:codes.index("gaer")]) or "co2" not in codes:
        raise ValueError(f"--dtr-aer-mode own needs a spec with g, co2, gaer and only one-column codes before gaer, got {SPEC!r}")
    cols = torch.as_tensor([0, codes.index("co2"), codes.index("gaer")], device=dev)
    reg_np = np.unique(ctx.F.region, return_inverse=True)[1]
    reg = torch.as_tensor(reg_np, dtype=torch.long, device=dev)
    n_g = int(reg.max()) + 1
    cnt = torch.zeros(n_g, dtype=torch.float64, device=dev).index_add_(0, reg, torch.ones(len(reg), dtype=torch.float64, device=dev))
    nd_b = n_days_of(ctx.bank_u[rows])
    Y = []
    for i0 in range(0, len(rows), 16):
        blk = torch.as_tensor(rows[i0:i0 + 16], device=dev)
        valid = (torch.arange(365, device=dev)[None, :] < torch.as_tensor(nd_b[i0:i0 + 16], device=dev)[:, None]).double()[:, :, None]
        d = ((ctx.bank["tasmax"][blk] - ctx.bank["tasmin"][blk]).double() * valid).sum(1) / valid.sum(1)
        Y.append(torch.zeros(len(blk), n_g, dtype=torch.float64, device=dev).index_add_(1, reg, d) / cnt)
    Y = torch.cat(Y)                                                                                     # (B, G)
    xb = ctx.bank_phi[torch.as_tensor(rows, device=dev)][:, 0, cols].double()                           # (B, 3)
    X = torch.cat([torch.ones(len(rows), 1, dtype=torch.float64, device=dev), xb], 1)
    beta = torch.linalg.lstsq(X, Y).solution                                                             # (4, G)
    lo, hi = float(xb[:, 2].min()), float(xb[:, 2].max())
    w = DTR_TAPER
    x_t = target_phi(ctx, key, amp)[:, 0, cols].double()                                                 # (86, 3)
    g = x_t[:, 2]
    x_t[:, 2] = torch.where(g < lo, lo - w * torch.tanh((lo - g) / w), torch.where(g > hi, hi + w * torch.tanh((g - hi) / w), g))
    b_cell = beta[1:, reg].T.float()                                                                     # (C, 3) slopes per cell's region
    d_imp = (warp.coef_a(1) - warp.coef_a(2)).float().mean(0)                                            # (C, K)
    imp_t = torch.einsum("ck,tck->tc", d_imp, target_phi(ctx, key, amp).float())                       # (86, C)
    own_t = torch.einsum("ck,tk->tc", b_cell, x_t.float())                                               # (86, C)
    ch = lambda q: q[66:].mean(0) - q[:20].mean(0)  # noqa: E731
    info = {"mode": "own", "years_tapered": int(((g < lo) | (g > hi)).sum()),
            "own_late_change_abs_K": float(ch(own_t).abs().mean()), "implied_late_change_abs_K": float(ch(imp_t).abs().mean()),
            "own_minus_implied_late_change_abs_K": float(ch(own_t - imp_t).abs().mean()),
            "approx_late_change_abs_K": float(ch(own_t - imp_t).abs().mean()), "approx_late_change_mean_K": float(ch(own_t - imp_t).mean()),
            "n_aer_cols": 1, "cells_years_tapered_frac": float(((g < lo) | (g > hi)).float().mean()), "dc_minus_dr_abs_mean": 0.0}
    return {"own": True, "cols": cols, "b_cell": b_cell, "x_t": x_t.float(), "d_imp": d_imp, "imp_t": imp_t, "info": info}


@torch.no_grad()
def render(ctx: Ctx, warp: IX.Warp, key: str, keys: list[str], n_real: int, seed: int, h: float, amp: float,
           keep_fields: bool = False, neff_min: float = 0.0,
           gain: torch.Tensor | None = None) -> tuple[dict[str, np.ndarray], dict | None]:
    """Mean over n_real realizations of the exact indices of the warped fields for scenario `key`,
    bank = historical (from --bank-start) + `keys`. Returns index -> (86, C) and, if keep_fields, the
    last realization's daily fields (numpy, for verification)."""
    dev = ctx.device
    rows = np.flatnonzero(ctx.use_mask(keys, ctx.bank_seg))
    if BANK_THIN:
        rows = rows[ctx.bank_u[rows] % BANK_THIN == 0]   # `_thin<N>`: sparser donor bank (the warp fit keeps all years)
    gsl_sat = None
    if GSL_FLOOR:
        # `_gslfloor`: cells whose growing season covers the whole year in EVERY year of every training scenario
        # (training data only). NOT a submission option without the user's approval: it targets an index threshold.
        ny_ = (ctx.t_cut - N_HIST) if ctx.t_cut else 86                                         # --inner-t: years before the cut
        nd_ = n_days_of(np.arange(N_HIST, N_HIST + ny_))
        # LOSO folds hold the truth on the full stride grid; the deployment fold holds it on the land cells already
        gsl_of = lambda a: (a if a.shape[1] == ctx.F.n_cells else a[:, ctx.F.land_idx])[:ny_]  # noqa: E731
        sat = np.all([(gsl_of(np.asarray(ctx.truth[k_]["GSL"])) >= nd_[:, None]).all(0) for k_ in keys], axis=0)
        gsl_sat = torch.as_tensor(np.flatnonzero(sat), device=dev)
        log(f"    gsl floor: {int(sat.sum())} of {sat.size} cells saturated in all years of {'+'.join(keys)}")
    su_sat = tr_sat = None
    if SUTR_FLOOR:
        # `_sutrfloor`: same rule as `_gslfloor` for SU (tasmax > 25 C) and TR (tasmin > 20 C) on every day of every year of
        # every training scenario (training data only). NOT a submission option without the user's approval.
        ny_ = (ctx.t_cut - N_HIST) if ctx.t_cut else 86
        nd_ = n_days_of(np.arange(N_HIST, N_HIST + ny_))
        cells_of = lambda a: (a if a.shape[1] == ctx.F.n_cells else a[:, ctx.F.land_idx])[:ny_]  # noqa: E731
        sat_su = np.all([(cells_of(np.asarray(ctx.truth[k_]["SU"])) >= nd_[:, None]).all(0) for k_ in keys], axis=0)
        sat_tr = np.all([(cells_of(np.asarray(ctx.truth[k_]["TR"])) >= nd_[:, None]).all(0) for k_ in keys], axis=0)
        su_sat = torch.as_tensor(np.flatnonzero(sat_su), device=dev)
        tr_sat = torch.as_tensor(np.flatnonzero(sat_tr), device=dev)
        log(f"    sutr floor: SU {int(sat_su.sum())}, TR {int(sat_tr.sum())} of {sat_su.size} cells saturated in all years of {'+'.join(keys)}")
    sutr_touch = {"su_cell_years": 0.0, "su_days": 0.0, "tr_cell_years": 0.0, "tr_days": 0.0}
    g_t = torch.as_tensor(ctx.F.ghat[key][N_HIST:], dtype=torch.float32, device=dev)
    bank_g = ctx.bank_g
    if DRAW_G is not None:
        # `d gsm` / `d pang`: donors placed by their scenario's smoothed TRUE GMT (their realized state) instead of
        # the emulated one; `pang` also takes the target from the two-box emulator fitted to annual GMT on the
        # scenarios the warp was fitted on (pangolin's draw rule). The warp itself keeps the emulated features.
        bank_g = torch.as_tensor(np.array([DRAW_G["gsm"][ctx.F.train[0] if sg == 0 else ctx.segs[sg]][u]
                                           for sg, u in zip(ctx.bank_seg, ctx.bank_u)]), dtype=torch.float32, device=dev)
        if DRAW_G["mode"] in ("pang", "pangx") and key not in keys:   # in-sample targets (train metric) keep the emulated GMT
            lite, _ = R.fold_context(DRAW_G["P"], key, list(keys), RT.TAUS)
            g_t = torch.as_tensor(np.asarray(lite.ghat), dtype=torch.float32, device=dev)
    if KERNEL in ("warp", "warpx", "warpn"):
        p = warp_kernel(ctx, warp, target_phi(ctx, key, amp), rows, keys, h).double().cpu().numpy()
    else:
        p = kernel(g_t, bank_g[torch.as_tensor(rows, device=dev)], h, neff_min).double().cpu().numpy()
    p_pr = None
    if PRQD is not None and PRQD.get("draw_h"):
        p_pr = pr_kernel(ctx, target_phi(ctx, key, amp), rows, PRQD["draw_h"]).double().cpu().numpy()
    if key in ctx.segs:
        # in-sample rendering of a training scenario (train metric): its own year +-2 is never its own weather source
        own = (ctx.bank_seg[rows][None, :] == ctx.segs.index(key)) & \
              (np.abs(ctx.bank_u[rows][None, :] - (N_HIST + np.arange(86))[:, None]) <= 2)
        p = np.where(own, 0.0, p) + 1e-300
        if p_pr is not None:
            p_pr = np.where(own, 0.0, p_pr) + 1e-300
    if TDEP is not None and (TDEP.get("d_edge") is not None or TDEP.get("bins") is not None) and KERNEL in ("warp", "warpx", "warpn"):
        tdep_edge(p, h, dev)
    tilt_info = None
    if TILT > 0:
        # `t<N>`: balanced donors. Each target year's weights are tilted, p * exp(lam * (g_donor - g_target)), until the
        # weighted mean donor GMT equals the target's: then the warps the donors need cancel to first order and the
        # error of the fitted response no longer enters at first order (local-linear instead of local-constant
        # weighting). At the edge of the bank no tilt can balance; lam is capped where the effective number of donor
        # years falls to N, which concentrates the draw on the nearest years there.
        xg = (bank_g[torch.as_tensor(rows, device=dev)][None, :] - g_t[:, None]).double().cpu().numpy()   # (86, B)

        def _tilted(lam: np.ndarray) -> np.ndarray:
            z = lam[:, None] * xg
            q = p * np.exp(z - z.max(1, keepdims=True))
            return q / q.sum(1, keepdims=True)

        lo, hi = np.full(86, -60.0), np.full(86, 60.0)
        for _ in range(50):   # weighted mean of xg is increasing in lam
            mid = 0.5 * (lo + hi)
            m_ = (_tilted(mid) * xg).sum(1)
            lo, hi = np.where(m_ < 0, mid, lo), np.where(m_ < 0, hi, mid)
        lam = 0.5 * (lo + hi)
        s_lo, s_hi = np.zeros(86), np.ones(86)   # largest fraction of lam that keeps neff >= TILT
        for _ in range(30):
            mid = 0.5 * (s_lo + s_hi)
            ok = 1.0 / (_tilted(mid * lam) ** 2).sum(1) >= TILT
            s_lo, s_hi = np.where(ok, mid, s_lo), np.where(ok, s_hi, mid)
        full = 1.0 / (_tilted(lam) ** 2).sum(1) >= TILT
        lam = np.where(full, lam, s_lo * lam)
        before = (p / p.sum(1, keepdims=True) * xg).sum(1)
        p = _tilted(lam)
        after = (p * xg).sum(1)
        tilt_info = {"neff_floor": TILT, "years_capped": int((~full).sum()),
                     "mean_abs_gmt_imbalance_before_K": float(np.abs(before).mean()),
                     "mean_abs_gmt_imbalance_after_K": float(np.abs(after).mean())}
        log(f"    tilt: mean |donor GMT - target GMT| imbalance {tilt_info['mean_abs_gmt_imbalance_before_K']:.3f} K -> "
            f"{tilt_info['mean_abs_gmt_imbalance_after_K']:.3f} K; {tilt_info['years_capped']} of 86 years capped at neff {TILT:g}")
    pr_corr = None
    if PRQD is not None and PRQD.get("center"):
        # `c<share>`: donor-pool centring of the precipitation map, as in the analog arm. The drawn pool of a target
        # year is wetter or drier than the fitted quantile lines say for its mean GMT (finite pool, slow variability);
        # a share of that anomaly is added to the donor-side quantiles, so the map does not pass it on to the target.
        if PRQD.get("bank_q") is None:
            qseg = {sg: pr_window_quantiles(ctx.F, sg, torch.device("cpu")) for sg in ctx.segs}
            PRQD["bank_q"] = torch.stack([qseg[ctx.segs[sg]][u if sg == 0 else u - N_HIST]
                                          for sg, u in zip(ctx.bank_seg, ctx.bank_u)]).to(dev)   # (Nb, 12, L, C)
            del qseg
        rt = torch.as_tensor(rows, device=dev)
        pc_ = p if p_pr is None else p_pr                                                        # precipitation's donor pool
        wp = torch.as_tensor(pc_ / pc_.sum(1, keepdims=True), dtype=torch.float32, device=dev)   # (86, B)
        avg = (wp @ PRQD["bank_q"][rt].flatten(1)).view(86, *PRQD["bank_q"].shape[1:])
        gm = wp @ ctx.bank_phi[rt][:, :, 0]                                                       # (86, C)
        fitm = PRQD["a"][None] + PRQD["b"][None] * gm[:, None, None]
        if PRQD.get("extra"):
            zm = wp @ ctx.bank_phi[rt][:, :, PRQD["xcol"]] - PRQD["za"][None] - PRQD["zb"][None] * gm
            fitm = fitm + PRQD["extra"] * PRQD["c"][None] * zm[:, None, None]
        pr_corr = PRQD["center"] * (avg - fitm)
        del fitm
        del avg
        log(f"    pr centring: mean |donor-side quantile correction| {float(pr_corr.abs().mean()):.3f} mm/day")
    anchor_info = None
    if ANCHOR != "off" and key not in keys and len(keys) >= 2:
        # `_anc` shared-start anchor (climx.sampler, the project's existing estimator, training scenarios only):
        # every scenario branches from the same end-2014 state, so early target years move a share f_t of their
        # draws onto the SAME calendar year of the training SSPs. f_t from the year-t cross-scenario correlation of
        # the training SSPs' index anomalies (0 where it is below 2 null sd).
        c = PS.anchor_correlations({s_: ctx.truth[s_] for s_ in keys})
        rho0, rr = PS.fit_anchor_decay(c["rho"])
        fr = PS.anchor_fracs(rho0, rr, len(keys), c["null_sd"])
        p = p / p.sum(1, keepdims=True)
        for t_, f in enumerate(fr):
            same = (ctx.bank_u[rows] == N_HIST + t_) & (ctx.bank_seg[rows] > 0)
            if f > 0 and same.any():
                p[t_] = (1 - f) * p[t_] + f * same / same.sum()
                if p_pr is not None:
                    p_pr[t_] = (1 - f) * p_pr[t_] / p_pr[t_].sum() + f * same / same.sum()
        anchor_info = {"rho": c["rho"][:5].tolist(), "null_sd": c["null_sd"], "rho0": rho0, "r": rr, "fracs": fr[:5].tolist()}
    rng = np.random.default_rng(seed)
    wts = None
    splice = None
    if ANCHOR in ("month", "monthr") and anchor_info is not None:
        # `_ancm`: the shared start is strongest in the first months of 2015. Month-m cross-scenario correlation of
        # the training SSPs' monthly-mean temperature anomalies (per cell and month: detrended and standardized over
        # 2015-2039), decay fit rho0 * r**m, share F_m = max(annual share, n rho_m / (1 + (n - 1) rho_m)).
        # A realization whose 2015 donor is not already a same-year one takes the first months of 2015 (while
        # F_m exceeds its stratified uniform) from a same-year training-SSP donor, the rest from its own donor.
        zs = []
        for k_ in keys:
            vr = torch.as_tensor(np.flatnonzero(ctx.fit_seg == ctx.segs.index(k_))[:25], device=dev)
            w_ = torch.cat([ctx.fit_mm[v][vr] for v in IX.TEMP_VARS], dim=2).double()         # (25, 12, 3C)
            tt = (torch.arange(25, device=dev, dtype=torch.float64) - 12)[:, None, None]
            w_ = w_ - w_.mean(0)
            w_ = w_ - tt * (tt * w_).sum(0) / (tt ** 2).sum()
            zs.append(w_[0] / w_.std(0).clamp_min(1e-6))                                      # year 2015: (12, 3C)
        pairs = [(a_, b_) for i_, a_ in enumerate(zs) for b_ in zs[i_ + 1:]]
        rho_m = np.mean([[float((a_[m] * b_[m]).sum() / ((a_[m] ** 2).sum() * (b_[m] ** 2).sum()).sqrt())
                          for m in range(12)] for a_, b_ in pairs], axis=0)
        m0, mr = PS.fit_anchor_decay(rho_m)
        rfit = m0 * mr ** np.arange(12)
        f_ann = float(anchor_info["fracs"][0])
        f_mon = np.maximum(f_ann, np.clip(len(keys) * rfit / (1 + (len(keys) - 1) * rfit), 0.0, 1.0))
        g_mon = (f_mon - f_ann) / max(1.0 - f_ann, 1e-9)        # conditional share among the not-yet-anchored
        same = np.flatnonzero((ctx.bank_u[rows] == N_HIST) & (ctx.bank_seg[rows] > 0))
        splice = {"g": g_mon, "same": rows[same]}
        if ANCHOR == "monthr":
            # `_ancr`: the same, with the monthly correlation scaled per AR6 region by k_g = (region's Jan-May
            # correlation, pooled over its cells and the 3 variables) / (the global one), clipped to 0-3: the shared
            # 2015 state is regional (teleconnection-like), so regions that do not share it are not anchored monthly.
            region = torch.as_tensor(np.unique(ctx.F.region, return_inverse=True)[1], dtype=torch.long, device=dev)
            n_g = int(region.max()) + 1
            reg3 = region.repeat(3)
            def _pool(z):   # (5, 3C) -> (G,)
                return torch.zeros(n_g, dtype=torch.float64, device=dev).index_add_(0, reg3, z.sum(0))
            num = sum(_pool(a_[:5] * b_[:5]) for a_, b_ in pairs)
            den = sum((_pool(a_[:5] ** 2) * _pool(b_[:5] ** 2)).sqrt() for a_, b_ in pairs)
            glob = float(sum((a_[:5] * b_[:5]).sum() for a_, b_ in pairs)
                         / sum(((a_[:5] ** 2).sum() * (b_[:5] ** 2).sum()).sqrt() for a_, b_ in pairs))
            k_g = (num / den.clamp_min(1e-30) / max(glob, 1e-6)).clamp(0.0, 3.0)                 # (G,)
            rho_gm = (k_g[None] * torch.as_tensor(rfit, device=dev)[:, None]).clamp(0.0, 0.95)   # (12, G)
            n_k_ = len(keys)
            f_gm = (n_k_ * rho_gm / (1 + (n_k_ - 1) * rho_gm)).clamp(0.0, 1.0)
            g_gm = ((f_gm - f_ann) / max(1.0 - f_ann, 1e-9)).clamp_min(0.0)
            splice["g_cell"] = g_gm[:, region]                                                   # (12, C), non-increasing in m
            anchor_info.update({"region_scale": k_g.tolist(), "region_pooled_rho_janmay": glob,
                                "share_month_region_mean": f_gm.mean(1).tolist()})
        anchor_info.update({"rho_month": rho_m.tolist(), "rho0_month": m0, "r_month": mr, "share_month": f_mon.tolist()})
    if DRAW_G is not None and DRAW_G["mode"] == "pangx" and key not in keys:
        # the reference's own draw code (pool from 1850, fitted shared-start anchor, its stratified sampler)
        lite, _ = R.fold_context(DRAW_G["P"], key, list(keys), RT.TAUS)
        pool = PS.build_pool(lite, DRAW_G["P"]["so2"])
        pd_, _, pinfo = FL.arm_draws(dict(RT.PANGOLIN, n=n_real), lite, pool, DRAW_G["P"], {"truth": ctx.truth}, seed)
        row_of = {(int(sg), int(u)): i for i, (sg, u) in enumerate(zip(ctx.bank_seg, ctx.bank_u))}
        seg_of = lambda k, u: 0 if u < N_HIST else ctx.segs.index(k)  # noqa: E731
        miss = sum((seg_of(pool.key[i], int(pool.u[i])), int(pool.u[i])) not in row_of for i in np.unique(pd_))
        if miss:
            raise ValueError(f"{miss} drawn donor years are outside the bank (before --bank-start)")
        draws = np.array([[row_of[(seg_of(pool.key[i], int(pool.u[i])), int(pool.u[i]))] for i in row] for row in pd_])
        log(f"    pangolin draws: {pinfo.get('anchor')}")
    elif n_real == 0:
        # ANALYSIS ONLY (`_nlim`): the infinite-realization limit, i.e. every bank year warped to every target year
        # and weighted by its draw probability. Not a submission path (it is a weighted mean of index maps).
        pn = p / p.sum(1, keepdims=True)
        keep = np.flatnonzero(pn.max(0) > 1e-7)
        draws = np.repeat(rows[keep][:, None], 86, axis=1)
        wts = torch.as_tensor(pn[:, keep].T.copy(), device=dev)                                   # (R, 86) float64
        n_real = len(keep)
    else:
        draws = np.stack([rows[IX.systematic_draws(p[y], n_real, rng)] for y in range(86)], axis=1)   # (R, 86)
    draws_pr = None
    if p_pr is not None:
        if wts is not None or (DRAW_G is not None and DRAW_G["mode"] == "pangx"):
            raise ValueError("--pr-draw-h needs the ordinary sampled draw (not nlim, not pangx)")
        rng_pr = np.random.default_rng(seed + 10007)       # own stream: the temperature draws stay those of the run without pd
        draws_pr = np.stack([rows[IX.systematic_draws(p_pr[y], n_real, rng_pr)] for y in range(86)], axis=1)
        ne_ = [float(1 / ((p_pr[y] / p_pr[y].sum()) ** 2).sum()) for y in range(86)]
        log(f"    pr kernel h {PRQD['draw_h']:g}: effective bank years min / median / max {min(ne_):.0f} / {np.median(ne_):.0f} / {max(ne_):.0f}")
    phi_t = target_phi(ctx, key, amp)
    # gain (3, 12, C or 1): amplitude per variable / month (/ region) minus the scalar `amp`, applied to the mean shift
    dyn = None if gain is None else target_phi(ctx, key, 1.0) - target_phi(ctx, key, 0.0)
    dtr_info = None
    dtrw = None
    if DTRAER and DTR_MODE in ("warp", "own"):
        dtrw = (dtr_warp_setup if DTR_MODE == "warp" else dtr_own_setup)(ctx, warp, key, rows, amp)
        dtr_info = dtrw["info"]
        log(f"    dtr-aer {DTRAER:g} ({DTR_MODE}, {dtr_info["n_aer_cols"]} aerosol columns): tapered cell-years "
            f"{dtr_info['cells_years_tapered_frac']:.3f}; |d_c - d_r| {dtr_info['dc_minus_dr_abs_mean']:.4f} K/sd; "
            f"late-minus-early |dDTR| {DTRAER * dtr_info['approx_late_change_abs_K']:.4f} K "
            f"(mean {DTRAER * dtr_info['approx_late_change_mean_K']:+.4f} K)")
    elif DTRAER:
        d_dtr, dtr_info = dtr_term(ctx, warp, key, rows, amp, gain, dyn)
        d_half = 0.5 * DTRAER * d_dtr
        log(f"    dtr-aer {DTRAER:g}: late-century DTR correction {DTRAER * dtr_info['dtr_late_mean_K']:+.4f} K "
            f"(cell mean; mean |.| {DTRAER * dtr_info['dtr_late_abs_mean_K']:.4f} K)"
            + (f"; {dtr_info['years_clipped']} target years clipped to the training gSO2 range" if "years_clipped" in dtr_info else ""))
    nd = torch.as_tensor(n_days_of(np.arange(N_HIST, N_ALL)), device=dev)
    acc = {k: torch.zeros(86, ctx.F.n_cells, dtype=torch.float64, device=dev) for k in INDEX_ORDER}
    fields = None
    splice_u = (rng.permutation(max(n_real, 1)) + rng.random()) / max(n_real, 1)   # stratified uniforms, one per realization
    order: list[list[float]] = []
    for r in range(n_real):
        b = torch.as_tensor(draws[r], device=dev)
        parts, pr_parts = [], []
        for ci, c in enumerate(torch.arange(86, device=dev).split(RENDER_CHUNK)):
            warp.track_order = r == 0
            tx, tn, tg = temps_tdep(warp, {v: ctx.bank[v][b[c]] for v in IX.TEMP_VARS}, phi_t[c], ctx.bank_phi[b[c]],
                                    None if gain is None else dyn[c], gain, years=c)
            wr = 1.0 if wts is None else wts[r][c][:, None]
            if r == 0:
                order.append(warp.order_stats)
            d_sp = 0
            if splice is not None and wts is None and ci == 0 and int(draws[r, 0]) not in set(splice["same"].tolist()):
                if "g_cell" in splice:   # per-cell prefix length -> (days, C) mask of spliced days
                    cut = torch.as_tensor(IX.MONTH_STARTS, device=dev)[(splice["g_cell"] > splice_u[r]).sum(0)]
                    sp_mask = torch.arange(tx.shape[1], device=dev)[:, None] < cut[None]
                    n_m = int(sp_mask.any())
                else:
                    n_m = int((splice["g"] > splice_u[r]).sum())      # g is non-increasing: a prefix of months
                    sp_mask = None
                if n_m:
                    d_sp = int(IX.MONTH_STARTS[n_m]) if sp_mask is None else -1
                    a_row = torch.as_tensor([int(rng.choice(splice["same"]))], device=dev)
                    warp.track_order = False
                    txa, tna, tga = temps_tdep(warp, {v: ctx.bank[v][a_row] for v in IX.TEMP_VARS}, phi_t[:1], ctx.bank_phi[a_row],
                                               None if gain is None else dyn[:1], gain)
                    if sp_mask is None:
                        tx[0, :d_sp], tn[0, :d_sp], tg[0, :d_sp] = txa[0, :d_sp], tna[0, :d_sp], tga[0, :d_sp]
                    else:
                        tx[0], tn[0], tg[0] = (torch.where(sp_mask, txa[0], tx[0]), torch.where(sp_mask, tna[0], tn[0]),
                                               torch.where(sp_mask, tga[0], tg[0]))
                    del txa, tna, tga
            if ORACLE is not None and (key not in keys or ORACLE.get("key") == key):
                if ORACLE["mode"] == "measure":     # pass 1: the ensemble's own monthly means
                    for v_, t_ in (("tas", tg), ("tasmax", tx), ("tasmin", tn)):
                        ORACLE["acc"][v_][c] += IX.monthly_mean(t_) / n_real
                elif ORACLE["mode"] == "measure_sd":   # pass 1 of the shape oracle: mean within-month variance
                    for v_, t_ in (("tas", tg), ("tasmax", tx), ("tasmin", tn)):
                        ORACLE["acc"][v_][c] += monthly_var(t_) / n_real
                elif ORACLE["mode"] == "apply_sd":     # pass 2: days rescaled about each realization's own monthly mean
                    for v_, t_ in (("tas", tg), ("tasmax", tx), ("tasmin", tn)):
                        for m_ in range(12):
                            seg = t_[:, IX.MONTH_STARTS[m_]:IX.MONTH_STARTS[m_ + 1]]
                            mu_ = seg.mean(1, keepdim=True)
                            seg.copy_(mu_ + ORACLE["ratio"][v_][c][:, m_][:, None, :] * (seg - mu_))
                    tx, tn = torch.maximum(tx, tg), torch.minimum(tn, tg)
                elif ORACLE["mode"] == "apply":                               # pass 2: shift each month to the held-out smoothed truth
                    tg += ORACLE["E"]["tas"][c][:, warp.moy]
                    tx += ORACLE["E"]["tasmax"][c][:, warp.moy]
                    tn += ORACLE["E"]["tasmin"][c][:, warp.moy]
                    tx, tn = torch.maximum(tx, tg), torch.minimum(tn, tg)
            if dtrw is not None:
                # `_dtraerw` (v4): donor-specific extra shift of the DTR gSO2 part of the warp (+1/2 tasmax, -1/2 tasmin)
                if dtrw.get("own"):
                    # `_dtraero` (v5): own regional DTR response minus the warp's implied DTR, donor-specific
                    pb = ctx.bank_phi[b[c]]                                                                    # (Y, C, K)
                    own_b = torch.einsum("ck,yk->yc", dtrw["b_cell"], pb[:, 0, dtrw["cols"]].float())
                    imp_b = torch.einsum("ck,yck->yc", dtrw["d_imp"], pb.float())
                    own_t = torch.einsum("ck,yk->yc", dtrw["b_cell"], dtrw["x_t"][c])
                    dd = ((own_t - own_b) - (dtrw["imp_t"][c] - imp_b))[:, None, :]                          # (Y, 1, C)
                else:
                    g_b = ctx.bank_phi[b[c]][:, :, dtrw["cols"]].float()                                      # (Y, C, k)
                    dd = (((dtrw["g_tt"][c] - g_b) * dtrw["d_r"][None]).sum(2)
                          - ((dtrw["g_t"][c] - g_b) * dtrw["d_c"][None]).sum(2))[:, None, :]                   # (Y, 1, C) annual
                tx = tx + 0.5 * DTRAER * dd
                tn = tn - 0.5 * DTRAER * dd
                tx, tn = torch.maximum(tx, tg), torch.minimum(tn, tg)
                del dd
            elif DTRAER:
                # `_dtraer`: annual DTR change per cell (after the anchor splice), +half on tasmax, -half on tasmin, tas kept
                if DTR_MODE != "restn":
                    tx = tx + d_half[c][:, None, :]
                tn = tn - d_half[c][:, None, :]
                tx, tn = torch.maximum(tx, tg), torch.minimum(tn, tg)
            if gsl_sat is not None and len(gsl_sat):
                tg[:, :, gsl_sat] = tg[:, :, gsl_sat].clamp_min(IX.T0 + 5.01)   # tas only; among the 15 indices tas feeds GSL alone
            if su_sat is not None:
                vd = (torch.arange(tx.shape[1], device=dev)[None, :] < nd[c][:, None])[:, :, None]   # valid days (Y, D, 1)
                if len(su_sat):
                    low = (tx[:, :, su_sat] < IX.T0 + 25.01) & vd
                    sutr_touch["su_cell_years"] += float(low.any(1).sum()) / n_real
                    sutr_touch["su_days"] += float(low.sum()) / n_real
                    tx[:, :, su_sat] = tx[:, :, su_sat].clamp_min(IX.T0 + 25.01)   # raising tasmax keeps tasmax >= tas
                if len(tr_sat):
                    low = (tn[:, :, tr_sat] < IX.T0 + 20.01) & vd
                    sutr_touch["tr_cell_years"] += float(low.any(1).sum()) / n_real
                    sutr_touch["tr_days"] += float(low.sum()) / n_real
                    tn_ = tn[:, :, tr_sat].clamp_min(IX.T0 + 20.01)
                    # keep tasmin <= tas <= tasmax on the raised days (tas >= 20 C leaves GSL unchanged)
                    tg_ = torch.maximum(tg[:, :, tr_sat], tn_)
                    tx[:, :, tr_sat] = torch.maximum(tx[:, :, tr_sat], tg_)
                    tn[:, :, tr_sat], tg[:, :, tr_sat] = tn_, tg_
            for k, a in IX.hard_temp_indices(tx, tn, tg, ctx.thr, nd[c]).items():
                acc[k][c] += a * wr
            if keep_fields and r == n_real - 1:
                parts.append((tg.cpu().numpy(), tx.cpu().numpy(), tn.cpu().numpy()))
            del tx, tn, tg
            bp = b if draws_pr is None else torch.as_tensor(draws_pr[r], device=dev)
            pr = precip(warp, ctx.bank["pr"][bp[c]], phi_t[c], ctx.bank_phi[bp[c]], None if pr_corr is None else pr_corr[c])
            if d_sp > 0:
                pr[0, :d_sp] = precip(warp, ctx.bank["pr"][a_row], phi_t[:1], ctx.bank_phi[a_row], None if pr_corr is None else pr_corr[:1])[0, :d_sp]
            elif d_sp < 0:
                pr[0] = torch.where(sp_mask, precip(warp, ctx.bank["pr"][a_row], phi_t[:1], ctx.bank_phi[a_row], None if pr_corr is None else pr_corr[:1])[0], pr[0])
            if ORACLE is not None and key not in keys and ORACLE["mode"] == "measure_pr":
                # pass 1 of the precipitation oracle: exceedance fraction and partial mean at a grid of thresholds
                for j_, t_ in enumerate(PR_GRID):
                    for m_ in range(12):
                        seg = pr[:, IX.MONTH_STARTS[m_]:IX.MONTH_STARTS[m_ + 1]]
                        ge = seg >= t_
                        ORACLE["F"][c, m_, :, j_] += ge.float().mean(1) / n_real
                        ORACLE["S"][c, m_, :, j_] += (seg * ge).mean(1) / n_real
            elif ORACLE is not None and key not in keys and ORACLE["mode"] == "apply_pr":
                # pass 2: monotone map per year / month / cell: tau -> 1 mm (wet-day frequency), slope above (intensity)
                for m_ in range(12):
                    seg = pr[:, IX.MONTH_STARTS[m_]:IX.MONTH_STARTS[m_ + 1]]
                    tau, sl_ = ORACLE["tau"][c][:, m_][:, None, :], ORACLE["slope"][c][:, m_][:, None, :]
                    seg.copy_(torch.where(seg >= tau, 1.0 + sl_ * (seg - tau), seg / tau))
            for k, a in IX.hard_pr_indices(pr, ctx.thr, nd[c], continuous=True).items():
                acc[k][c] += a * wr
            if keep_fields and r == n_real - 1:
                pr_parts.append(pr.cpu().numpy())
            del pr
        if keep_fields and r == n_real - 1:
            fields = {"tas": np.concatenate([q[0] for q in parts]), "tasmax": np.concatenate([q[1] for q in parts]),
                      "tasmin": np.concatenate([q[2] for q in parts]), "pr": np.concatenate(pr_parts)}
    neff = [float(1 / ((p[y] / p[y].sum()) ** 2).sum()) for y in range(86)]
    if KERNEL in ("warp", "warpx", "warpn"):
        log(f"    warp kernel h {h:g}: effective bank years min / median / max {min(neff):.0f} / {np.median(neff):.0f} / {max(neff):.0f}")
    info = {"anchor": anchor_info, "tilt": tilt_info, "order_fix_first_realization": dict(zip(("frac_tx_below_tas", "mean_K_tx", "frac_tn_above_tas", "mean_K_tn"),
                                                   np.mean(order, axis=0).tolist())),
            "bank_rows": int(len(rows)), "n_eff_min_median_max": [min(neff), float(np.median(neff)), max(neff)],
            "n_eff_2015_2100": [neff[0], neff[85]]}
    if dtr_info is not None:
        info["dtr_aer"] = {"s": DTRAER, **dtr_info}
    if su_sat is not None:
        info["sutr_floor"] = {"su_cells": int(len(su_sat)), "tr_cells": int(len(tr_sat)), "cell_years_total": 86 * int(ctx.F.n_cells),
                              **{k: v for k, v in sutr_touch.items()}}   # touched counts are per realization (mean)
        log(f"    sutr floor touched per realization: SU {sutr_touch['su_cell_years']:.0f} cell-years / {sutr_touch['su_days']:.0f} days, "
            f"TR {sutr_touch['tr_cell_years']:.0f} cell-years / {sutr_touch['tr_days']:.0f} days")
    div = n_real if wts is None else 1.0
    return {k: (a / div).cpu().numpy().astype(np.float32) for k, a in acc.items()}, (fields if keep_fields else info)


def score_land(ctx: Ctx, land_pred: dict[str, np.ndarray], key: str, y0: int = 0) -> dict:
    """Score a training scenario (inner task) with the fold scorer; unscored ocean cells are zeros and,
    in --smoke runs, the land cells outside the subset are the truth (their score is meaningless)."""
    F = ctx.F
    full_land = np.load(F.cache / "cells.npz")["land_idx"]
    truth_key = ctx.truth[key]
    if F.fold == "ssp245":
        # `--inner-loo` on the deployment fold: ctx.truth holds land-cell indices only; score against the scorer's
        # full-grid truth file of the training SSP (same file the LOSO folds use)
        truth_key = dict(np.load(RT.FULL_LOSO / f"truth_{key}_stride4.npz"))
    pred = {}
    for k in INDEX_ORDER:
        a = np.zeros_like(truth_key[k])
        a[:, full_land] = truth_key[k][:, full_land]
        a[:, F.land_idx] = land_pred[k]
        pred[k] = a
    hard = np.zeros(RT.MFN_CELLS, bool)
    hard[json.loads(HARD_COHORT.read_text())["cells_flat"]] = True
    if y0:   # --inner-t: score the years after the cut only (index y0 = first scored year of 2015-2100)
        pred = {k: v[y0:] for k, v in pred.items()}
        truth_key = {k: np.asarray(truth_key[k])[y0:] for k in INDEX_ORDER}
    sc, _ = FL.score(pred, truth_key, np.arange(0, 288, 4), hard)
    return sc


def warming_level(ghat: np.ndarray) -> float:
    """Scenario warming level: mean emulated GMT of 2015-2100 minus that of 2005-2014 (K)."""
    return float(ghat[N_HIST:].mean() - ghat[N_HIST - 10:N_HIST].mean())


def amp_from_inner(results: list[dict], F: RT.Fold, epoch: int) -> dict:
    """Response amplitude for the held-out fold from the two training-only tasks: per task the amplitude that
    maximizes its score (parabola through the scored grid, clipped to the grid), then a straight line through
    the two (level, amplitude) points evaluated at the fold's warming level (clipped to 0.5-1.2). Same idea as
    qshift's `_ampscmx`, but chosen on the index score."""
    pts = []
    for va in F.train:
        rs = sorted((r["amp"], r["score"]) for r in results if r["val"] == va and r["epoch"] == epoch)
        if len(rs) < 3:
            raise ValueError(f"need >= 3 amplitudes scored for {va} at epoch {epoch}")
        a, sc = np.array([x[0] for x in rs]), np.array([x[1] for x in rs])
        c2, c1, _ = np.polyfit(a, sc, 2)
        best = float(np.clip(-c1 / (2 * c2), a.min(), a.max())) if c2 < 0 else float(a[sc.argmax()])
        pts.append({"val": va, "level": warming_level(F.ghat[va]), "amp": best, "grid": rs})
    lt = warming_level(F.ghat[F.fold])
    slope = (pts[1]["amp"] - pts[0]["amp"]) / (pts[1]["level"] - pts[0]["level"])
    amp = float(np.clip(pts[0]["amp"] + slope * (lt - pts[0]["level"]), 0.5, 1.2))
    return {"epoch": epoch, "tasks": pts, "target_level": lt, "amp": amp, "amp_task_mean": float(np.mean([q["amp"] for q in pts]))}


@torch.no_grad()
def amp_from_slope(ctx: Ctx, F: RT.Fold, pen_extra: float, detail: str | None = None) -> dict:
    """`_ampms`: response amplitude from the monthly-mean signal, closed form, training data only.
    Per inner task (fit historical + one training SSP, validate on the other): the mean-response ridge of
    fit_moments gives the predicted monthly-mean signal A.(phi_t - mean_2015-2080 phi) of the validation
    scenario; its amplitude is the pooled least-squares slope of the TRUE monthly-mean anomaly (about the
    scenario's own 2015-2080 mean) on that signal, over the three temperature variables, 12 months and all
    cells, weighted by region-equal cell weight / in-sample residual variance. The fold's amplitude is the
    straight line through the two (warming level, slope) points at the fold's level, clipped to 0.5-1
    (a shrinkage factor never amplifies)."""
    n_k = ctx.fit_x.shape[2]
    pen = torch.full((n_k,), pen_extra, device=ctx.device)
    pen[0] = 0.0
    base = detail in ("b", "bvm", "bvs")
    shrink = detail == "bvs"
    monthly = detail in ("bvm", "bvs")   # `_ampmsbvm`: the msb estimator kept per variable and month (scalar part unchanged)
    if base:   # scenario level as in `_ampsc`: 2061-2080 mean Ghat minus 2005-2014
        level_of = lambda g: float(g[N_HIST + 46:N_HIST + 66].mean() - g[N_HIST - 10:N_HIST].mean())  # noqa: E731
        detail = "vm" if monthly else None
    else:
        level_of = warming_level
    pts = []
    cell_sums: list[tuple[torch.Tensor, torch.Tensor]] = []   # per task: (3, 12, C) numerator / denominator
    tasks = [(F.train[0], F.train[1]), (F.train[1], F.train[0])] if len(F.train) == 2 else \
        [("+".join(k for k in F.train if k != va), va) for va in F.train]   # deployment: fit on the other two
    for tr, va in tasks:
        fr = torch.as_tensor(np.flatnonzero(ctx.use_mask(tr.split("+"), ctx.fit_seg)), device=ctx.device)
        vr = torch.as_tensor(np.flatnonzero(ctx.fit_seg == ctx.segs.index(va)), device=ctx.device)
        x = ctx.fit_x[fr]
        d = ctx.phi[va][N_HIST:]
        d = (d - d[:66].mean(0, keepdim=True)).double()
        num = den = 0.0
        per_var = {}
        nums, dens = [], []
        coefs = mean_response(ctx, fr, pen)   # per-cell ridge, or the pooled response under --resp pool
        for vi_, v in enumerate(IX.TEMP_VARS):
            y = ctx.fit_mm[v][fr]
            b = coefs[vi_].double()                                                     # (12, C, K)
            xc, yc = (x - x.mean(0, keepdim=True)).double(), (y - y.mean(0, keepdim=True)).double()
            s2 = (yc - torch.einsum("rck,mck->rmc", xc, b)).pow(2).mean(0).clamp_min(1e-6)   # (12, C)
            sig = torch.einsum("tck,mck->tmc", d, b)
            tru = ctx.fit_mm[v][vr].double()
            tru = tru - tru[:66].mean(0, keepdim=True)
            w = ctx.w_cell.double()[None, None] / s2[None]
            if base:
                # `_ampmsb`: the change since 2005-2014 instead of the anomaly about the scenario mean, on annual
                # means, the truth 21-y smoothed (the estimator of qshift's `_ampsc`), cell weights only
                hr_ = torch.as_tensor(np.flatnonzero(ctx.fit_seg == 0), device=ctx.device)
                ser = torch.cat([ctx.fit_mm[v][hr_], ctx.fit_mm[v][vr]]).double()              # (251, 12, C)
                csum = torch.cat([torch.zeros_like(ser[:1]), ser.cumsum(0)])
                lo_ = torch.arange(N_ALL, device=ctx.device).sub(10).clamp(0, N_ALL)
                hi_s = torch.arange(N_ALL, device=ctx.device).add(11).clamp(0, N_ALL)
                # only the rows used below (GPU memory on a shared card; same numbers as the full-length version)
                lo_, hi_s = lo_[N_HIST:N_HIST + 66], hi_s[N_HIST:N_HIST + 66]
                sm = (csum[hi_s] - csum[lo_]) / (hi_s - lo_)[:, None, None]                     # (66, 12, C)
                tru_m = sm - ser[N_HIST - 10:N_HIST].mean(0)                                    # (66, 12, C)
                del csum, sm
                pred = torch.einsum("tck,mck->tmc", ctx.phi[va][N_HIST - 10:N_HIST + 66].double(), b)   # (76, 12, C)
                sig_m = pred[10:] - pred[:10].mean(0)
                tru, sig = tru_m.mean(1, keepdim=True), sig_m.mean(1, keepdim=True)            # annual means (66, 1, C)
                w = ctx.w_cell.double()[None, None].expand(1, 1, -1)
            a, q = float((w * sig * tru).sum()), float((w * sig * sig).sum())
            per_var[v] = a / q
            num, den = num + a, den + q
            if base and monthly:
                nums.append((w * sig_m * tru_m).sum(0))
                dens.append((w * sig_m * sig_m).sum(0))
            else:
                nums.append((w * sig * tru).sum(0))   # (12, C)
                dens.append((w * sig * sig).sum(0))
        pts.append({"fit": tr, "val": va, "level": level_of(F.ghat[va]), "amp": num / den, "per_var": per_var})
        cell_sums.append((torch.stack(nums), torch.stack(dens)))
    lt = level_of(F.ghat[F.fold])
    # straight line through the two tasks nearest in warming level that bracket the target (the end pair outside)
    order_ = np.argsort([q["level"] for q in pts])
    lv_s = [pts[i]["level"] for i in order_]
    hi_ = int(np.clip(np.searchsorted(lv_s, lt), 1, len(pts) - 1))
    i0, i1 = int(order_[hi_ - 1]), int(order_[hi_])
    slope = (pts[i1]["amp"] - pts[i0]["amp"]) / (pts[i1]["level"] - pts[i0]["level"])
    raw = pts[i0]["amp"] + slope * (lt - pts[i0]["level"])
    info = {"rule": "msb" if base else "ms", "tasks": pts, "target_level": lt, "amp_unclipped": float(raw), "amp": float(np.clip(raw, 0.5, 1.0))}
    if detail is None:
        return info
    # `_ampmsvm` / `_ampmsrvm`: the same slope per variable and month (pooled over all cells / over the cells of
    # an AR6 region), each extrapolated in warming level and clipped to 0.5-1; stored as (3, 12, C or 1)
    lv = [q["level"] for q in pts]
    if detail == "vm":
        sl = [n.sum(-1, keepdim=True) / d.sum(-1, keepdim=True) for n, d in cell_sums]
    else:
        region = torch.as_tensor(np.unique(F.region, return_inverse=True)[1], dtype=torch.long, device=ctx.device)
        n_g = int(region.max()) + 1
        pool = lambda z: torch.zeros(3, 12, n_g, dtype=z.dtype, device=z.device).index_add_(2, region, z)  # noqa: E731
        sl = [(pool(n) / pool(d).clamp_min(1e-30))[:, :, region] for n, d in cell_sums]
    tab = sl[i0] + (sl[i1] - sl[i0]) / (lv[i1] - lv[i0]) * (lt - lv[i0])
    if shrink:
        # `_ampmsbvs`: deviations of the table from the scalar are shrunk by their reliability across the two
        # inner tasks (regression of one task's deviations on the other's, symmetric, clipped 0-1)
        d0, d1 = sl[i0] - pts[i0]["amp"], sl[i1] - pts[i1]["amp"]
        lam = float(((d0 * d1).sum() / (0.5 * ((d0 ** 2).sum() + (d1 ** 2).sum())).clamp_min(1e-30)).clamp(0.0, 1.0))
        tab = info["amp_unclipped"] + lam * (tab - info["amp_unclipped"])
        info["shrink"] = lam
    tab = tab.clamp(0.5, 1.0)
    info["rule"] = ("msbvs" if shrink else "msbvm") if base else "ms" + detail
    info["table_mean_per_var_month"] = tab.mean(-1).tolist()
    info["table_min_max"] = [float(tab.min()), float(tab.max())]
    info["gain"] = (tab - info["amp"]).float()
    return info


def monthly_var(x: torch.Tensor) -> torch.Tensor:
    """(Y, 365, C) -> (Y, 12, C) variance of the days inside each month."""
    return torch.stack([x[:, IX.MONTH_STARTS[m]:IX.MONTH_STARTS[m + 1]].var(1) for m in range(12)], dim=1)


def smooth_truth_mm(F: RT.Fold, key: str, v: str, hw: int, dev: torch.device, stat=IX.monthly_mean) -> torch.Tensor:
    """(86, 12, C) centred (2 hw + 1)-year running mean of scenario `key`'s monthly means of v (or of another
    per-month statistic `stat`); the last hw historical years pad the left edge, the window shrinks at 2100."""
    ser = torch.cat([stat(torch.as_tensor(np.asarray(
        np.load(F.cache / f"daily_{sg}_{v}.npy", mmap_mode="r")[sl, :, :F.n_cells])).float())
        for sg, sl in ((("hist", slice(-hw, None)),) if hw else ()) + ((key, slice(None)),)]).to(dev)
    cs = torch.cat([torch.zeros_like(ser[:1]), ser.cumsum(0)])
    ix = torch.arange(hw + 86, device=dev)
    lo_, hi_ = (ix - hw).clamp(0, hw + 86), (ix + hw + 1).clamp(0, hw + 86)
    return ((cs[hi_] - cs[lo_]) / (hi_ - lo_)[:, None, None])[hw:]


def ctx_with_ghat(args, ctx: Ctx, F: RT.Fold) -> Ctx:
    """`_grfgA`: a view of ctx whose features (phi, fit_x) are rebuilt from F.ghat as currently set, exactly as in
    build_ctx; the bank and every other field are shared. Only for closed-form fits on the moment-fit rows."""
    raw = RT.shift_X(F, args.spec)
    if args.ghg_sep is not None:
        raw = ghg_sep_extend(F, raw)
    rows = TD.train_rows(F.train)
    xr = np.stack([raw[k][u] for k, u in rows])
    mu, sd = xr.mean(axis=(0, 1)), np.maximum(xr.std(axis=(0, 1)), 1e-9)
    if args.ghg_sep is not None:
        sd = ghg_sep_scale(sd, args.ghg_sep)
    phi = {k: torch.as_tensor(np.ascontiguousarray((v - mu) / sd), dtype=torch.float32, device=ctx.device) for k, v in raw.items()}
    key_of = lambda s: F.train[0] if s == 0 else F.train[s - 1]  # noqa: E731
    fit_x = torch.stack([phi[key_of(s)][u] for s, u in zip(ctx.fit_seg, ctx.fit_u)])
    return replace(ctx, phi=phi, fit_x=fit_x)


def run_name(args) -> str:
    if args.warp == "qd" and (args.epochs or args.asym or args.tail):
        raise ValueError("--warp qd is the untrained quantile-delta map: not combined with --epochs / --asym / --tail")
    fit = (f"qd{args.qd_levels}" if args.warp == "qd" else "mom" if args.epochs == 0 else f"ix{args.epochs}") + ("_asym" if args.asym else "") + ("_tail" if args.tail else "") + ("_tailtncb" if args.tail_tnc_band else "_tailtnc" if args.tail_tnc else "") + ("_gslfloor" if args.gsl_floor else "") + ("_sutrfloor" if args.sutr_floor else "") + (f"_dtrpen{args.dtr_pen:g}" if args.dtr_pen else "") + (f"_scnu{'w' if args.scen_nu_warm else ''}{args.scen_nu:g}" if args.scen_nu else "") + ((f"_lfeof{args.lf_eof}" if args.lf_eof_src == "hist" and args.lf_eof_s == 1 else f"_lfeofs{args.lf_eof}x{args.lf_eof_s:g}") if args.lf_eof else "") + ((f"_gnus{args.gmt_nu_sm}x{args.gmt_nu:g}" if args.gmt_nu_sm else f"_gnu{args.gmt_nu:g}") if args.gmt_nu else "") + (f"_rbw{args.run_bal:g}" if args.run_bal else "") + ((f"_dynadj{args.dynadj}" + (f"x{args.dynadj_s:g}" if args.dynadj_s != 1 else "")) if args.dynadj else "") + (f"_dtraer{ {'cell': '', 'reg': 'r', 'res': 'x', 'restn': 'xn', 'warp': 'w', 'own': 'o'}[args.dtr_aer_mode]}{args.dtr_aer:g}" if args.dtr_aer else "") + (f"_thin{args.bank_thin}" if args.bank_thin else "")
    opt = ""
    opt += ("_grfgA" if args.ghat_grf_amp == "ghat" else "_grfg") if args.ghat_grf else ""
    opt += f"_mh{args.mean_h}" if args.mean_h else ""
    opt += f"_mhg{args.mean_hg}" if args.mean_hg else ""
    opt += f"_mhll{args.mean_hll}" if args.mean_hll else ""
    opt += f"_mhllr{args.mean_hllr.replace('/', 'l')}" if args.mean_hllr else ""
    opt += "_lw" if args.mean_hllr and args.mean_hllr_wide else ""
    if args.epochs:
        opt += f"_lv{args.level}" if args.level != "cell" else ""
        opt += f"_lr{args.lr:g}" if args.lr != 0.003 else ""
        opt += f"_tau{args.tau:g}" if args.tau != 1.0 else ""
        opt += f"_wd{args.wd:g}" if args.wd else ""
    opt += f"_amp{args.amp_ms}" if args.amp_ms else "_ampx" if args.amp_auto else (f"_amp{args.amp:g}" if args.amp != 1.0 else "")
    opt += "T" if args.amp_scope == "tmean" else ""
    opt += "_debias" if args.debias else ""
    opt += "_sdfix" if args.sdfix else ""
    opt += (f"_prqd{args.pr_strength_tag}" + (f"c{args.pr_center:g}" if args.pr_center else "") + (f"x{'d' if args.pr_extra_donor else ''}{args.pr_extra:g}" if args.pr_extra else "") + ("t" if args.pr_tri else "") + (f"pd{args.pr_draw_h:g}" if args.pr_draw_h else "")) if args.pr_warp == "qd" else ""
    opt += f"_pen{args.pen:g}" if args.pen != 1.0 else ""
    opt += f"_pens{args.pen_s:g}" if args.pen_s is not None else ""
    opt += f"_pool{args.pool:g}" if args.pool is not None else ""
    opt += f"_poolsh{args.pool_shape:g}" if args.pool_shape is not None else ""
    opt += f"_resp{args.resp}{args.resp_cfg}" if args.resp != "cell" else ""
    opt += (f"_prq{args.prq_prior}" + (args.prq_lam + ({"poolsig": f"k{args.prq_kappa}", "poolsw": f"r{args.prq_kappa}"}.get(args.prq_prior, "")) if args.prq_lam else "")) if args.prq_prior != "off" else ""
    opt += (f"_tqd{args.t_strength:g}" if args.t_warp == "qd" else "") + ((f"_tqdp{args.t_strength:g}" + (f"l{args.t_lam}" if args.t_lam else "")) if args.t_warp == "qdp" else "") + (f"_tar{args.t_pers_strength:g}" if args.t_pers == "ar" else "") + (f"_tiav{'w' if args.t_iav_win else ''}{'r' if args.t_iav_pool else ''}{args.t_iav:g}" if args.t_iav else "") + (f"_te{args.t_edge:g}" if args.t_edge is not None else "") + (("_tb" + args.t_bins.replace(",", "-").replace(":", "s")) if args.t_bins else "") + (("_tv" + "".join(c.strip() for c in args.t_vars.split(","))) if args.t_vars else "") + (f"_ghgsep{args.ghg_sep:g}" if args.ghg_sep is not None else "")
    ne = (f"ne{args.neff_min:g}" if args.neff_min else "") + ({"g": "", "warp": "kwarp", "warpx": "kwarpx", "warpn": "kwarpn"}[args.kernel] + (f"t{args.tilt:g}" if args.tilt else "")) \
        + (f"d{args.draw_g}" if args.draw_g != "emu" else "") + ({"off": "", "year": "anc", "month": "ancm", "monthr": "ancr"}[args.anchor])
    return (f"idxfit_{args.spec_label or args.spec.replace('+', '-')}_bank{args.bank_start}{'q' if args.bank_q else ''}_h{args.h:g}{ne}_{fit}{opt}"
            f"_n{args.n_real if args.n_real else 'lim'}_gmtsm21_cal364_s{args.seed}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["final", "inner", "verify", "submit"], default="final")
    ap.add_argument("--fold", choices=list(R.SSPS) + ["ssp245"], required=True,
                    help="held-out LOSO fold, or ssp245 = deployment (all three SSPs train; --mode submit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spec", default="g+g2+gslow", help="forcing features of the warp (climx.shift codes joined by +)")
    ap.add_argument("--spec-label", default="", help="run-name label replacing the joined --spec (long specs)")
    ap.add_argument("--pen", type=float, default=1.0, help="moment-fit ridge penalty on the features after Ghat")
    ap.add_argument("--pen-s", type=float, default=None,
                    help="ridge penalty on ALL features of the scale / tail-slope fits, Ghat included (name _pens<l>; "
                         "default: as --pen, Ghat unpenalized)")
    ap.add_argument("--pool", type=float, default=None,
                    help="hierarchical moment fit of the mean response: coefficients shared per AR6 region with this "
                         "ridge penalty, plus per-cell deviations with --pen (name _pool<p>)")
    ap.add_argument("--pool-shape", type=float, default=None,
                    help="anomaly-scale / tail-slope responses shared per AR6 region with this ridge penalty instead of "
                         "per cell (name _poolsh<p>)")
    ap.add_argument("--bank-start", type=int, default=1950, help="first historical year in the weather bank")
    ap.add_argument("--h", type=float, default=0.6, help="GMT kernel width (K) of the bank draws")
    ap.add_argument("--neff-min", type=float, default=0.0,
                    help="adaptive kernel: widen --h per target year until the effective bank size reaches this (name h<h>ne<N>)")
    ap.add_argument("--n-real", type=int, default=243)
    ap.add_argument("--amp", default="1", help="response amplitude about the target's 2015-2080 mean: a number, or "
                    "'ms' = closed-form monthly-mean slope rule on the two inner tasks (name _ampms), "
                    "'msvm' / 'msrvm' = that slope per variable x month / per AR6 region x variable x month for the "
                    "temperature mean shift (names _ampmsvm / _ampmsrvm), "
                    "'x' = chosen on the two training-only inner tasks (--inner-amps grid) and extrapolated linearly in "
                    "the scenario warming level (name _ampx)")
    ap.add_argument("--epochs", type=int, default=0, help="index-loss epochs (0 = moment fit only, name `mom`)")
    ap.add_argument("--asym", action="store_true", help="separate anomaly scales above / below the forced mean (name _asym)")
    ap.add_argument("--tail-tnc", action="store_true",
                    help="tasmin only: own forcing response of the anomaly below -1 anomaly sd (cold tail), body unchanged (name _tailtnc)")
    ap.add_argument("--tail-tnc-band", action="store_true",
                    help="as --tail-tnc, but the cold-tail response acts only between -1 and -2 anomaly sd; colder days "
                         "keep the body's response plus a constant offset, so the annual minimum is not driven by it (name _tailtncb)")
    ap.add_argument("--gsl-floor", action="store_true",
                    help="floor tas at 5.01 C in cells whose GSL is the whole year in every year of all training scenarios "
                         "(name _gslfloor). Screening only: needs the user's approval before any submission")
    ap.add_argument("--sutr-floor", action="store_true",
                    help="floor tasmax at 25.01 C / tasmin at 20.01 C in cells whose SU / TR is the whole year in every year of all "
                         "training scenarios (name _sutrfloor). Screening only: needs the user's approval before any submission")
    ap.add_argument("--dtr-aer", type=float, default=0.0,
                    help="strength s of an annual diurnal-range correction per cell: s x (DTR change predicted by an OLS of the "
                         "training annual tasmax / tasmin means on [1, g, lnCO2, gSO2] minus the warp's implied DTR change), "
                         "both from the 2015-2034 mean, split +1/2 tasmax / -1/2 tasmin, tas unchanged (forcing probe #2; name _dtraer<s>)")
    ap.add_argument("--lf-eof", type=int, default=0,
                    help="error-budget formulation 2: remove the k leading low-frequency internal modes (EOFs of the hist run's "
                         "21-y residual after a first-pass ridge) from the monthly-mean response targets (name _lfeof<k>; 0 = off)")
    ap.add_argument("--lf-eof-src", choices=("hist", "ssp"), default="hist",
                    help="--lf-eof v2: 'ssp' takes the modes from the SSP runs' low-pass residual made orthogonal to Ghat within "
                         "each run (name _lfeofs<k>x<s>)")
    ap.add_argument("--lf-eof-s", type=float, default=1.0, help="--lf-eof: fraction of the mode fit removed (v2)")
    ap.add_argument("--scen-nu-warm", action="store_true",
                    help="--scen-nu only in each cell's 6 warmest months (training-mean tas); v13 response elsewhere (name _scnuw<L>)")
    ap.add_argument("--scen-nu", type=float, default=0.0,
                    help="error-budget formulation 1: one nuisance intercept per training SSP run in the monthly-mean response "
                         "fit (ridge L, relative to the row count; dropped at prediction), absorbing each run's own slow "
                         "internal anomaly (name _scnu<L>; 0 = off)")
    ap.add_argument("--gmt-nu", type=float, default=0.0,
                    help="B-01: the training run's realized GMT minus its forced Ghat fit as a nuisance column of the monthly-mean "
                         "response fit, ridge L, set to 0 at prediction (name _gnu<L>; 0 = off)")
    ap.add_argument("--gmt-nu-sm", type=int, default=0,
                    help="--gmt-nu: centred running mean (years, odd) of the nuisance within each run (name _gnus<W>x<L>; 0 = raw annual)")
    ap.add_argument("--mean-h", default="",
                    help="donor-IV gate follow-up: shift each target month by the difference between the donor-kernel-weighted warped monthly mean at width H2 and at --h (weather draws unchanged); H2 = a number or 'auto' (inner tasks, MEAN_H_GRID); name _mh<H2>")
    ap.add_argument("--mean-hllr", default="",
                    help="as --mean-hll with a ridge penalty lambda (K^2) on the local-linear slope; 'auto' = (H2, lambda) or none from inner tasks (name _mhllrauto), or fixed 'H2/lambda' e.g. 1.5/0.5 (no inner selection; name _mhllr1.5l0.5)")
    ap.add_argument("--mean-hllr-wide", action="store_true",
                    help="with --mean-hllr auto: inner lambda grid MEAN_HLLR_LAMBDAS_WIDE (0.3..30) instead of 0.01..1; name _lw")
    ap.add_argument("--mean-hll", default="", choices=["", "auto"],
                    help="mean-level shift k_LL(H2) - k(--h): local-linear kernel mean (intercept of a kernel-weighted linear fit of donor residual monthly means on the warp-predicted global-mean tas distance) at width H2; weather draws unchanged; H2 (or none) from inner tasks; name _mhllauto")
    ap.add_argument("--mean-hg", default="", choices=["", "auto"],
                    help="_mh gated by the nearest-donor distance: the mean shift k_H2 - k_h is applied with weight 1 where d_min <= d0, linear to 0 at 2 d0 (bank brackets the target -> wider mean kernel; extrapolation -> v13); H2 and d0 from inner tasks; name _mhgauto")
    ap.add_argument("--ghat-grf-amp", choices=["grf", "ghat"], default="grf",
                    help="--ghat-grf: amplitude rule (--amp msb) computed with the Green's-function GMT (default) or with the original Ghat's features and warming levels (inner tasks either way; name _grfgA)")
    ap.add_argument("--ghat-grf", action="store_true",
                    help="G-01: Ghat (every feature, donor kernel and amplitude rule that uses it) replaced by the Green's-function GMT of climx.greens.grf_gmt (Ghat's two boxes, GHG forcing incl. halocarbons), fitted on the training runs only (name _grfg)")
    ap.add_argument("--run-bal", type=float, default=0.0,
                    help="B-06: monthly-mean response fit rows weighted by n_run^-s (1 = each run equal; name _rbw<s>; 0 = off)")
    ap.add_argument("--dynadj", type=int, default=0,
                    help="C-31: remove the part of the response-fit targets explained by k seasonal psl EOFs of the training runs "
                         "(dynamical adjustment; name _dynadj<k>; 0 = off)")
    ap.add_argument("--dynadj-s", type=float, default=1.0, help="--dynadj: fraction of the circulation part removed (name _dynadj<k>x<s>)")
    ap.add_argument("--dtr-pen", type=float, default=0.0,
                    help="probe #2 v6: own ridge strength for the DTR (tasmax - tasmin) part of the monthly-mean response; "
                         "the mean (tasmax + tasmin) / 2 keeps --pen (name _dtrpen<L>)")
    ap.add_argument("--dtr-aer-mode", choices=("cell", "reg", "res", "restn", "warp", "own"), default="cell",
                    help="--dtr-aer form: cell = v1 (per-cell OLS minus the warp); reg = v2, the aerosol term alone, "
                         "beta_SO2 per AR6 region shrunk to the global one by empirical Bayes (name _dtraerr<s>); res = v3, "
                         "reg fitted on the warp-residual DTR with the target gSO2 clipped to the training range (_dtraerx<s>); "
                         "restn = v3 applied to the tasmin half only (_dtraerxn<s>); warp = v4, the warp's own per-cell aerosol DTR "
                         "coefficients (gaer + aer columns) replaced by their AR6-region means, target aerosol features tapered beyond the training "
                         "range, s = share of the replacement (_dtraerw<s>); own = v5, DTR as its own response per AR6 region "
                         "on [1, g, lnCO2, gSO2] (gSO2 tapered) replacing the warp's implied DTR, s = share (_dtraero<s>)")
    ap.add_argument("--bank-thin", type=int, default=0,
                    help="density experiment: donors only from bank years with year %% N == 0 (name _thin<N>)")
    ap.add_argument("--tail", action="store_true",
                    help="piecewise-linear anomaly map: own log-slopes beyond +-1 anomaly sd (hot / cold tail; name _tail)")
    ap.add_argument("--level", choices=["cell", "region", "global", "both"], default="cell",
                    help="what the index training moves: per-cell A, S; offsets pooled per AR6 region / globally; "
                         "or cell + region (name _lv<level>)")
    ap.add_argument("--lr", type=float, default=0.003, help="Adam step for A (K per feature sd)")
    ap.add_argument("--lr-s-ratio", type=float, default=0.1, help="step for S relative to --lr")
    ap.add_argument("--tau", type=float, default=1.0, help="surrogate-gradient width (K)")
    ap.add_argument("--wd", type=float, default=0.0, help="L2 pull of A, S toward the moment fit")
    ap.add_argument("--batch", type=int, default=24, help="target years per step (2 bank draws each)")
    ap.add_argument("--val-reps", type=int, default=2)
    ap.add_argument("--score-epochs", default="", help="inner mode: comma list of epochs to render and score")
    ap.add_argument("--inner-real", type=int, default=60, help="inner mode: realizations per score")
    ap.add_argument("--inner-amps", default="0.7,0.8,0.9,1,1.1", help="inner mode: comma list of amplitudes to score at each checkpoint")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--out-root", type=Path, default=Path("outputs/idxfit/runs"))
    ap.add_argument("--amp-scope", choices=["all", "tmean"], default="all",
                    help="what the amplitude scales: all responses (target features), or only the temperature mean "
                         "shift, leaving anomaly scale and precipitation at amplitude 1 (name: T after the amp part)")
    ap.add_argument("--warp", choices=["mom", "qd"], default="mom",
                    help="temperature warp: 'mom' = monthly mean shift + anomaly scale; 'qd' = rank-based quantile-delta "
                         "map from per-level ridge fits of the within-month quantiles (name qd / qdlv15 instead of mom)")
    ap.add_argument("--qd-levels", choices=["", "lv15"], default="", help="quantile level set of --warp qd (7 or 15 levels)")
    ap.add_argument("--draw-g", choices=["emu", "gsm", "pang", "pangx"], default="emu",
                    help="GMT the donor kernel compares: 'emu' emulated for donors and target; 'gsm' donors by their "
                         "scenario's smoothed true GMT; 'pang' = gsm donors + target from the two-box annual-GMT emulator "
                         "(pangolin's rule); 'pangx' = the held-out fold's draws from the reference's own draw code "
                         "(diagnostic). Name h<h>dgsm / h<h>dpang / h<h>dpangx")
    ap.add_argument("--anchor", choices=["off", "year", "month", "monthr"], default="off",
                    help="shared-start anchor: 'year' = early target years draw a fitted share from the same calendar year "
                         "of the training SSPs (name h<h>anc); 'month' = also the first months of 2015 of the other "
                         "realizations, with a month-resolved share (name h<h>ancm). Not applied in inner tasks (one "
                         "training SSP), in-sample renders or the nlim diagnostic")
    ap.add_argument("--pr-warp", choices=["mom", "qd"], default="mom",
                    help="precipitation warp: 'mom' = one multiplicative monthly-mean factor; 'qd' = the analog arm's "
                         "multiplicative quantile-delta map on 8 windowed quantiles, linear in GMT (name _prqd<strength>)")
    ap.add_argument("--pr-center", type=float, default=0.0,
                    help="--pr-warp qd: share of the drawn pool's precipitation-quantile anomaly (vs the fitted lines at "
                         "the pool's mean GMT) added to the donor-side quantiles; the analog arm uses 0.5 (name c<share>)")
    ap.add_argument("--pr-extra", type=float, default=0.0,
                    help="--pr-warp qd: scale of a second quantile predictor, the global aerosol feature `gaer` made "
                         "orthogonal to GMT (needs gaer in --spec); the analog arm uses 0.3 on its SO2 term (name x<scale>)")
    ap.add_argument("--pr-extra-donor", action="store_true",
                    help="--pr-extra: put the aerosol term on the donor-side quantiles as well (name xd<scale>); without "
                         "it only the target side carries the term (v10 as scored)")
    ap.add_argument("--pr-draw-h", type=float, default=0.0,
                    help="--pr-warp qd: precipitation takes its own donor years, drawn with a Gaussian kernel of this "
                         "bandwidth in precipitation-warp size (pr_kernel); temperature keeps its draw (name pd<h>)")
    ap.add_argument("--pr-tri", action="store_true",
                    help="--pr-warp qd: blend the maps of neighbouring months with triangle weights centred mid-month, "
                         "as the analog arm does, instead of switching at month edges (name suffix t)")
    ap.add_argument("--pr-strength", default="0.8", help="--pr-warp qd: share of the fitted quantile change applied: a "
                    "number, or 'ms' = from the training scenarios' inner tasks (pr_strength_from_slope; name _prqdms)")
    ap.add_argument("--sdfix", action="store_true",
                    help="within-month sd correction per cell and month measured on the training scenarios (name _sdfix)")
    ap.add_argument("--debias", action="store_true",
                    help="subtract the emulator's time-mean monthly-mean temperature bias measured on the training "
                         "scenarios (name _debias)")
    ap.add_argument("--oracle-kind", choices=["mean", "sd", "pr"], default="mean",
                    help="--oracle: what is taken from the held-out scenario: monthly means, or within-month sd (means kept)")
    ap.add_argument("--oracle-win", type=int, default=21, help="--oracle: centred smoothing window in years (odd)")
    ap.add_argument("--oracle-pr-parts", default="both",
                    help="--oracle-kind pr (N-04 split): comma list of both (frequency + intensity, as before; name pr), "
                         "freq (wet-day frequency moved, mean wet-day intensity kept at the ensemble's; name prfq), "
                         "int (1 mm threshold kept, wet-day intensity moved; name prin). One pass 1 serves all")
    ap.add_argument("--oracle-pr-wins", default="",
                    help="--oracle-kind pr: comma list of smoothing windows rendered from the same pass 1 (default: "
                         "--oracle-win only); every (part, window) pair is scored into its own _ORACLE<part><W> dir")
    ap.add_argument("--oracle", action="store_true",
                    help="ANALYSIS ONLY: monthly-mean temperature response replaced by the held-out scenario's 21-y "
                         "smoothed monthly means; outputs go to outputs/idxfit/oracle, never to runs/ or submit/")
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="balanced donors: tilt each target year's weights until the weighted mean donor GMT equals the "
                         "target's, capped where the effective donor years fall to this floor (name t<N> after the kernel)")
    ap.add_argument("--kernel", choices=["g", "warp", "warpx", "warpn"], default="g",
                    help="donor kernel for rendering: Gaussian in emulated GMT (K), or in the predicted warp size "
                         "(residual-sd units; name h<h>kwarp). Index training keeps the GMT kernel.")
    ap.add_argument("--bank-q", action="store_true", help="store the bank as int16 (half the GPU memory; name bank<y0>q)")
    ap.add_argument("--render-chunk", type=int, default=RENDER_CHUNK, help="target years warped at once (GPU memory)")
    ap.add_argument("--gpu-gb", type=float, default=0.0, help="cap this process's GPU memory (GB); 0 = no cap")
    ap.add_argument("--resp", choices=["cell", "pool", "poolshr"], default="cell",
                    help="monthly-mean temperature response: per-cell ridge (default) or `pool` = one coefficient net "
                         "shared by all cells (climx.poolresp), its configuration chosen on the inner tasks (name _resppool); "
                         "`poolshr` = per-cell coefficients shrunk toward that shared model, weight chosen on the inner tasks")
    ap.add_argument("--resp-cfg", default="", help="--resp pool: fix the configuration tag (e.g. h128l2r8p1w0.0001) "
                                                     "instead of the inner-task choice")
    ap.add_argument("--prq-prior", choices=["off", "pool", "poolsig", "poolsw"], default="off",
                    help="--pr-warp qd: shrink each cell's precipitation-quantile slopes toward one net shared by all "
                         "cells, prior weight chosen on the inner tasks (name _prqpool)")
    ap.add_argument("--prq-kappa", default="0", help="--prq-lam with poolsig: fixed significance scale kappa")
    ap.add_argument("--prq-lam", default="", help="--prq-prior pool: fixed prior weight (number or inf) instead of the inner choice")
    ap.add_argument("--t-warp", choices=["off", "qd", "qdp"], default="off",
                    help="temperature shape: standardized +-1-month window quantiles (9 levels) per cell-month as ridge lines in "
                         "the features; donor days move by strength * month sd * the change at their rank, month mean and sd "
                         "kept (climx.tdep; name _tqd<strength>)")
    ap.add_argument("--t-strength", type=float, default=1.0, help="--t-warp qd: share of the fitted shape change applied")
    ap.add_argument("--t-pers", choices=["off", "ar"], default="off",
                    help="temperature persistence: within-month lag-1 autocorrelation per cell-month as ridge lines in the "
                         "features; donor anomalies filtered y_t = w_t + c w_(t-1), month mean and sd kept (name _tar<strength>)")
    ap.add_argument("--t-pers-strength", type=float, default=1.0, help="--t-pers ar: share of the fitted lag-1 change applied")
    ap.add_argument("--t-iav", type=float, default=0.0,
                    help="interannual amplitude (per-cell form of the pattern rescaling): the donor month's mean anomaly gets "
                         "its own forcing scale exp(s * (S_month - S) . d) on top of v11's S, S_month = half the ridge slope "
                         "of the log squared monthly-mean residual; strength s (0 = off; name _tiav<s>)")
    ap.add_argument("--t-lam", default="", help="--t-warp qdp: fixed prior weight (number or inf); default: chosen on the "
                    "inner tasks (tqdp_inner; name l<lam> only when fixed)")
    ap.add_argument("--t-iav-win", action="store_true",
                    help="--t-iav: GMT-only slopes of the log 21-y window variance of the monthly-mean residual minus that of "
                         "the daily log sd, Ghat column only (name _tiavw<s>)")
    ap.add_argument("--inner-t", type=int, default=0,
                    help="inner mode, selector 'inner-T': fit on historical + both training SSPs up to year Y (fit rows, donor bank, "
                         "floors and the Ghat emulator with its 21-y smoothed target all truncated), score Y+1..2100 of each "
                         "training SSP (output under inner_t<Y>/)")
    ap.add_argument("--inner-t-gap", type=int, default=0,
                    help="--inner-t: years skipped after Y before scoring (validate Y+1+gap..2100), so the validation SSP's own "
                         "slow internal anomaly near Y does not carry into the scored years")
    ap.add_argument("--inner-loo", action="store_true",
                    help="--mode inner on a fold with >= 3 training SSPs (deployment ssp245): leave-one-SSP-out inner tasks "
                         "(fit historical + the others, predict the left-out SSP) instead of the two one-SSP tasks")
    ap.add_argument("--ghg-sep", type=float, default=None,
                    help="append sqrt(CH4) and sqrt(N2O) as feature columns with their ridge penalty multiplied by this "
                         "value (collinear with lnCO2; name _ghgsep<m>)")
    ap.add_argument("--t-vars", default="",
                    help='tdep maps act only on these temperature variables: comma list of tx (tasmax), tn (tasmin), tg (tas); '
                         'default all (name _tv<codes>, e.g. _tvtn)')
    ap.add_argument("--t-bins", default="",
                    help='per target year, the shape (and iav) strength multiplier by nearest-donor warp distance d_min: '
                         '"e1[,e2]:s0,s1[,s2]" (bin k = e_k <= d_min < e_k+1); name _tb<edges>s<strengths>')
    ap.add_argument("--t-edge", type=float, default=None,
                    help="switch the shape map and the interannual amplitude on only where the nearest donor needs a large "
                         "warp: factor clip(d_min / d0 - 1, 0, 1) per target year, d_min = warp-kernel distance of the nearest "
                         "donor (residual-sd units); 0 = always on (name _te<d0>)")
    ap.add_argument("--t-iav-pool", action="store_true",
                    help="--t-iav: the interannual-minus-daily scale response averaged over the cells of each AR6 region "
                         "(name _tiavr<s>)")
    ap.add_argument("--t-diag", action="store_true",
                    help="--t-warp / --t-pers: dump the held-out render's mean within-month skewness / lag-1 r, and their "
                         "change by the component, to tdep_diag.npz (plumbing check; GPU memory ~0.35 GB)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.prq_prior != "off" and args.pr_warp != "qd":
        raise ValueError("--prq-prior needs --pr-warp qd")
    if args.resp != "cell" and args.pool is not None:
        raise ValueError("--resp pool replaces the mean-response fit; not combined with --pool")
    if args.pool is not None and args.level == "global":
        raise ValueError("--pool uses the AR6-region groups; not combined with --level global")
    args.amp_auto, args.amp_ms = args.amp == "x", (args.amp if args.amp in ("ms", "msvm", "msrvm", "msb", "msbvm", "msbvs") else "")
    args.amp = 1.0 if args.amp_auto or args.amp_ms else float(args.amp)

    args.pr_strength_tag = "ms" if args.pr_strength == "ms" else f"{float(args.pr_strength):g}"
    args.pr_strength = None if args.pr_strength == "ms" else float(args.pr_strength)
    global KERNEL, ANCHOR, TILT, GSL_FLOOR, BANK_THIN, TAIL_TNC, SUTR_FLOOR
    SUTR_FLOOR = args.sutr_floor
    globals()["DTRAER"], globals()["SPEC"], globals()["DTR_MODE"] = args.dtr_aer, args.spec, args.dtr_aer_mode
    globals()["DTR_PEN"] = args.dtr_pen
    globals()["SCEN_NU"] = args.scen_nu
    globals()["LF_EOF"] = args.lf_eof
    globals()["LF_EOF_SRC"] = args.lf_eof_src
    globals()["LF_EOF_S"] = args.lf_eof_s
    globals()["SCEN_NU_WARM"] = args.scen_nu_warm
    if args.scen_nu_warm and not args.scen_nu:
        raise ValueError("--scen-nu-warm needs --scen-nu L")
    globals()["GMT_NU"], globals()["RUN_BAL"] = args.gmt_nu, args.run_bal
    globals()["DYNADJ"] = {"k": args.dynadj, "s": args.dynadj_s} if args.dynadj else None
    if args.gmt_nu_sm and not args.gmt_nu:
        raise ValueError("--gmt-nu-sm needs --gmt-nu L")
    if (args.gmt_nu or args.run_bal or args.dynadj) and (args.dtr_pen or args.lf_eof or args.scen_nu_warm):
        raise ValueError("--gmt-nu / --run-bal / --dynadj are not combined with --dtr-pen / --lf-eof / --scen-nu-warm")
    KERNEL, ANCHOR, TILT = args.kernel, args.anchor, args.tilt
    GSL_FLOOR, BANK_THIN, TAIL_TNC = args.gsl_floor, args.bank_thin, ("b" if args.tail_tnc_band else args.tail_tnc)
    if TAIL_TNC and (args.tail or args.asym or args.warp == "qd"):
        raise ValueError("--tail-tnc is not combined with --tail / --asym / --warp qd")
    globals()["RENDER_CHUNK"] = args.render_chunk
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    RT.CAL364, RT.GMT_TARGET, RT.GMT_TAG = True, "gsm", "_gmtsm21"   # same Ghat emulator and calendar as the best arm
    if args.smoke:
        args.n_real, args.inner_real = 3, 3
    root = Path("outputs/smoke_runs/idxfit") if args.smoke else args.out_root
    if (args.mode == "submit") != (args.fold == "ssp245") and not (args.mode == "inner" and args.inner_loo):
        raise ValueError("--mode submit goes with --fold ssp245 (deployment: all three SSPs train), and only with it")
    if args.mode == "submit":
        root = Path("outputs/smoke_runs/idxfit_submit") if args.smoke else Path("outputs/idxfit/submit")
    if args.oracle:
        if args.mode != "final":
            raise ValueError("--oracle is an analysis of --mode final only")
        root = Path("outputs/idxfit/oracle")
    pr_combos = oracle_pr_combos(args)   # [(part, window)]; the first one is scored into `out`
    if args.oracle and args.oracle_kind == "pr":
        args.oracle_win = pr_combos[0][1]
    out = root / (run_name(args) + (f"_ORACLE{ {'mean': 'sm', 'sd': 'sd', 'pr': ORACLE_PR_CODE[pr_combos[0][0]]}[args.oracle_kind] }{args.oracle_win}" if args.oracle else "")) / (args.cache.name if args.mode == "submit" else args.fold)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.gpu_gb and device.type == "cuda":   # hard cap: this job fails instead of starving a neighbour on the card
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    t0 = time.time()
    log(f"{args.mode} {out} on {device}")
    P = R.prepare(Path("data/lite"))
    if args.inner_t:
        if args.mode != "inner" or not 2030 <= args.inner_t <= 2090:
            raise ValueError("--inner-t Y needs --mode inner and 2030 <= Y <= 2090")
        # leak guard: the Ghat emulator target is the 21-y smoothed GMT; recompute it from the series TRUNCATED at Y, so no
        # smoothing window reaches past Y, and blank everything after Y (NaN: any later use fails loudly)
        cut = R.N_HIST + args.inner_t - 2015 + 1
        RT.SSP_FIT_END = cut
        for s_ in [s for s in RT.SSPS if s != args.fold]:
            g_ = np.full(len(P["gmt_raw"][s_]), np.nan)
            g_[:cut] = R.running_mean(np.asarray(P["gmt_raw"][s_][:cut], np.float64), 21)
            P["gsm"] = dict(P["gsm"]); P["gsm"][s_] = g_
        log(f"  inner-T: training SSPs truncated at {args.inner_t} (rows < {cut}); Ghat refit on the truncated 21-y GMT; "
            f"scored {args.inner_t + 1 + args.inner_t_gap}-2100")
    F = RT.Fold(args.fold, args.cache, args.full_cache, P, device, args.smoke)
    if args.ghat_grf:
        # `_grfg` (G-01): replace Ghat before anything reads it (shift features, bank GMT, amplitude rule)
        from climx import greens as GRN
        g_old = {k: v.copy() for k, v in F.ghat.items()}
        F.ghat = GRN.grf_gmt(args.full_cache, list(F.keys), list(F.train), P["gsm"], RT.SSP_FIT_END)
        log("  _grfg: Green's-function GMT replaces Ghat; 2081-2100 mean change vs Ghat: " + ", ".join(
            f"{k} {float(F.ghat[k][-20:].mean() - g_old[k][-20:].mean()):+.3f} K" for k in F.keys))
    global DRAW_G
    if args.draw_g != "emu":
        DRAW_G = {"mode": args.draw_g, "gsm": P["gsm"], "P": P}
    ctx = build_ctx(args, F, device)
    if args.gmt_nu:
        ctx.fit_nu = gmt_nuisance(ctx, args.full_cache, args.gmt_nu_sm)
    if args.dynadj:
        ctx.fit_psl, ctx.psl_w = load_fit_psl(ctx, args.full_cache)
    torch.cuda.empty_cache()   # the loader's temporaries (whole historical arrays) otherwise stay reserved
    log(f"ctx: {F.n_cells} cells, {ctx.bank_phi.shape[2]} features, bank {len(ctx.bank_u)} years, "
        f"gpu {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak")
    hp = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (out / f"config_{args.mode}.json").write_text(json.dumps(hp, indent=1))
    curves = out / f"curves_{args.mode}.jsonl"
    curves.unlink(missing_ok=True)

    if args.mode == "verify":
        warp = fit_warp(ctx, F.train, args)
        pred, fields = render(ctx, warp, args.fold, F.train, 1, args.seed, args.h, args.amp, keep_fields=True)
        ref = RT._indices(fields, {k: v.cpu().numpy() for k, v in ctx.thr.items()})
        res = {k: {"max_abs_diff": float(np.abs(ref[k] - pred[k]).max()), "mean_abs": float(np.abs(ref[k]).mean())}
               for k in INDEX_ORDER}
        (out / "verify.json").write_text(json.dumps(res, indent=1))
        for k, v in res.items():
            log(f"  {k}: max |torch - numpy| = {v['max_abs_diff']:.3g} (mean |value| {v['mean_abs']:.4g})")
        return

    global RESP
    if args.resp != "cell":
        hard = np.isin(F.land_idx, json.loads(HARD_COHORT.read_text())["cells_flat"])
        if args.resp_cfg:
            cfg = next(c for c in RESP_GRID if c.tag() == args.resp_cfg)
        else:
            sel = resp_inner(ctx, args.pen, grid=RESP_GRIDS[args.resp], hard=hard)
            (out / "resp_inner.json").write_text(json.dumps(sel, indent=1))
            log("  resp inner summary: " + "; ".join(f"{n} rmse {v['rmse_raw']:.4f} (best-amp {v['rmse_bestamp']:.4f})"
                                                     for n, v in sel["summary"].items()) + f" -> {sel['chosen']}")
            cfg = next(c for c in RESP_GRID if c.tag() == sel["chosen"])
        cfg.seed = args.seed
        RESP = {"cfg": cfg}
    global PRQP
    if args.prq_prior != "off":
        if args.prq_lam:
            lam, kap = float(args.prq_lam), float(args.prq_kappa)
        else:
            sel = prq_inner(ctx, args, np.isin(F.land_idx, json.loads(HARD_COHORT.read_text())["cells_flat"]))
            (out / "prq_inner.json").write_text(json.dumps(sel, indent=1, default=str))
            log("  prq inner summary: " + "; ".join(f"{n} mse {v['mse']:.5f}" for n, v in sel["summary"].items())
                + f" -> lam {sel['chosen'][0]:g} kappa {sel['chosen'][1]:g}")
            lam, kap = sel["chosen"]
        PRQP = {"cfg": PS_CFG_SEEDED(args.seed), "lam": lam}
        PRQP["rho0" if args.prq_prior == "poolsw" else "kappa"] = kap

    args.t_lam_val = float(args.t_lam) if args.t_lam else None
    if args.t_warp == "qdp" and not args.t_lam:
        sel = tqdp_inner(ctx, args)
        (out / "tqdp_inner.json").write_text(json.dumps(sel, indent=1, default=str))
        log("  tqdp inner summary: " + "; ".join(f"lam {k} err {v:.5f}" for k, v in sel["summary"].items()) + f" -> {sel['chosen']:g}")
        args.t_lam_val = sel["chosen"]
    amp_info, gain = None, None
    if args.mode == "inner" or args.amp_auto:
        epochs = sorted({int(e) for e in args.score_epochs.split(",") if e != ""} | {0, args.epochs})
        if args.amp_auto:
            epochs = [args.epochs]
        amps = [float(a) for a in args.inner_amps.split(",")]
        results: list[dict] = []
        inner_tasks = [([F.train[0]], F.train[1]), ([F.train[1]], F.train[0])]
        if args.inner_t:
            # `--inner-t Y`: ONE fit on historical + both training SSPs truncated at Y (ctx.t_cut, Ghat emulator too), validated
            # on Y+1..2100 of each training SSP: training size and forcing extrapolation resemble the held-out task
            if args.epochs:
                raise ValueError("--inner-t supports the moment fit only (bank_wn / ustat losses are not truncated)")
            inner_tasks = [(list(F.train), va) for va in F.train]
        if args.inner_loo:
            # `--inner-loo` (deployment, >= 3 training SSPs): fit historical + all training SSPs but one, predict that one
            if len(F.train) < 3:
                raise ValueError(f"--inner-loo needs >= 3 training SSPs, fold {args.fold} has {F.train}")
            inner_tasks = [([k for k in F.train if k != va], va) for va in F.train]
        for trs, va in inner_tasks:
            tr = "+".join(trs)
            if args.inner_t and va != F.train[0]:
                warp = shared_warp    # --inner-t: the same truncated fit serves both validation segments
            else:
                warp = fit_warp(ctx, trs, args)
                shared_warp = warp

            def on_epoch(ep: int, tr: str = tr, trs: list[str] = trs, va: str = va, warp: IX.Warp = warp) -> None:
                if ep not in epochs:
                    return
                for amp in amps:
                    pred, _ = render(ctx, warp, va, trs, args.inner_real, args.seed, args.h, amp, neff_min=args.neff_min)
                    sc = score_land(ctx, pred, va, (ctx.t_cut - N_HIST + args.inner_t_gap) if args.inner_t else 0)
                    results.append({"fit": tr, "val": va, "epoch": ep, "amp": amp, "score": sc["score"],
                                    "hard": sc["hard"], "typical": sc["typical"], "per_index": sc["per_index"]})
                    log(f"  inner fit {tr} -> {va} epoch {ep} amp {amp:g}: score {sc['score']:.4f} "
                        f"(hard {sc['hard']:.4f}, typ {sc['typical']:.4f})")
                    (out / "inner.json").write_text(json.dumps(results, indent=1))

            if args.epochs:
                train(ctx, warp, trs, args, curves, f"{tr}->{va}", va, on_epoch)
            else:
                on_epoch(0)
            del warp
            if not (args.inner_t and va != F.train[-1]):
                shared_warp = None
            torch.cuda.empty_cache()
        if len(amps) >= 3:
            fits = [amp_from_inner(results, F, ep) for ep in epochs]
            (out / "inner_amp.json").write_text(json.dumps(fits, indent=1))
            for f in fits:
                log(f"  amplitude from inner tasks, epoch {f['epoch']}: " + ", ".join(
                    f"{q['val']} level {q['level']:.2f} -> {q['amp']:.3f}" for q in f["tasks"])
                    + f"; fold level {f['target_level']:.2f} -> amp {f['amp']:.3f} (task mean {f['amp_task_mean']:.3f})")
            amp_info = fits[-1]
        log(f"inner done ({time.time() - t0:.0f}s)")
        if args.mode == "inner":
            return
        if amp_info is None:
            raise ValueError("--amp x needs >= 3 values in --inner-amps")
        args.amp = amp_info["amp"]

    if args.amp_ms:
        if args.ghat_grf and args.ghat_grf_amp == "ghat":
            # `_grfgA`: v13's amplitude rule evaluated on the ORIGINAL Ghat (features and warming levels), inner tasks only
            g_grf, F.ghat = F.ghat, g_old
            try:
                amp_info = amp_from_slope(ctx_with_ghat(args, ctx, F), F, args.pen, args.amp_ms[2:] or None)
            finally:
                F.ghat = g_grf
        else:
            amp_info = amp_from_slope(ctx, F, args.pen, args.amp_ms[2:] or None)
        gain = amp_info.pop("gain", None)
        (out / "amp_ms.json").write_text(json.dumps(amp_info, indent=1))
        if gain is not None:
            log(f"  per variable x month amplitude (mean over cells): "
                + "; ".join(v + " " + " ".join(f"{x:.2f}" for x in row) for v, row in zip(IX.TEMP_VARS, amp_info["table_mean_per_var_month"])))
        log("  amplitude from monthly-mean slopes: " + ", ".join(
            f"{q['fit']}->{q['val']} level {q['level']:.2f} -> {q['amp']:.3f}" for q in amp_info["tasks"])
            + f"; fold level {amp_info['target_level']:.2f} -> amp {amp_info['amp']:.3f} (unclipped {amp_info['amp_unclipped']:.3f})")
        args.amp = amp_info["amp"]
    if args.pr_warp == "qd" and args.pr_strength is None:
        ps_info = pr_strength_from_slope(ctx, F)
        (out / "pr_strength.json").write_text(json.dumps(ps_info, indent=1))
        log("  precipitation strength from inner tasks: " + ", ".join(
            f"{q['fit']}->{q['val']} level {q['level']:.2f} -> {q['strength']:.3f}" for q in ps_info["tasks"])
            + f"; fold level {ps_info['target_level']:.2f} -> {ps_info['strength']:.3f} (unclipped {ps_info['strength_unclipped']:.3f})")
        args.pr_strength = ps_info["strength"]
    warp = fit_warp(ctx, F.train, args)
    if args.epochs:
        train(ctx, warp, F.train, args, curves, "final", None)
    torch.save({k: v.detach().cpu() for k, v in warp.state_dict().items()}, out / "warp.pt")
    train_scores = {}
    for tr in ([] if args.mode == "submit" else F.train):   # train metric: the same emulator rendered for its own training scenarios (own year +-2 excluded)
        p_tr, _ = render(ctx, warp, tr, F.train, args.inner_real, args.seed, args.h, 1.0, neff_min=args.neff_min)
        sc = score_land(ctx, p_tr, tr)
        train_scores[tr] = {k: sc[k] for k in ("score", "hard", "typical", "per_index")}
        log(f"  train metric {tr}: {sc['score']:.4f} (hard {sc['hard']:.4f}, typ {sc['typical']:.4f})")
    amp_render = args.amp
    if args.amp_scope == "tmean":
        # amplitude on the temperature mean shift only: anomaly scale and precipitation respond at amplitude 1
        base = torch.full((3, 12, 1), args.amp - 1.0, device=ctx.device)
        gain, amp_render = (base if gain is None else gain + base), 1.0
    global ORACLE
    if args.mean_h:
        # `_mh<H2>`: mean-level kernel width decoupled from the weather draws (field correction before the indices,
        # training data only; applied to the held-out render through the same path as `_debias`)
        if args.debias or args.sdfix or args.oracle:
            raise ValueError("--mean-h is not combined with --debias / --sdfix / --oracle")
        if args.mean_h == "auto":
            sel = mean_h_inner(ctx, args)
            (out / "mean_h_inner.json").write_text(json.dumps(sel, indent=1))
            h2 = float(sel["chosen"])
            log("  mean-h inner: " + ", ".join(f"h {k} mse {v:.5f}" for k, v in sel["mse_mean"].items()) + f" -> {h2:g}")
        else:
            h2 = float(args.mean_h)
        if h2 != args.h:
            k2 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, h2)
            k1 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, args.h)
            e_mh = {v: k2[v] - k1[v] for v in IX.TEMP_VARS}
            log("  mean-h: |shift| per cell-month " + ", ".join(f"{v} {float((e_mh[v].abs() * ctx.w_cell).sum(-1).mean()):.3f} K" for v in IX.TEMP_VARS))
            ORACLE = {"mode": "apply", "E": e_mh}
    if args.mean_hllr_wide and args.mean_hllr != "auto":
        raise ValueError("--mean-hllr-wide needs --mean-hllr auto")
    if args.mean_hllr:
        # `_mhllr`: ridge-shrunk local-linear kernel mean at width H2 replaces the local-constant mean level (field
        # correction before the indices, training data only; applied like `_debias`)
        if args.mean_h or args.mean_hg or args.mean_hll or args.debias or args.sdfix or args.oracle:
            raise ValueError("--mean-hllr is not combined with --mean-h / --mean-hg / --mean-hll / --debias / --sdfix / --oracle")
        if args.mean_hllr == "auto":
            sel = mean_hllr_inner(ctx, args)
            (out / "mean_hllr_inner.json").write_text(json.dumps(sel, indent=1))
            best = sorted(sel["mse_mean"].items(), key=lambda kv: kv[1])[:5]
            log(f"  mean-hllr inner: none {sel['mse_mean']['none']:.5f}; best " + ", ".join(f"{k} {v:.5f}" for k, v in best)
                + f" -> {sel['chosen']}")
        else:
            parts = args.mean_hllr.split("/")
            if len(parts) != 2 or args.mean_hllr_wide:
                raise ValueError("--mean-hllr takes 'auto' or a fixed 'H2/lambda' (no --mean-hllr-wide)")
            h2_fix, lam_fix = float(parts[0]), float(parts[1])
            if h2_fix <= 0 or lam_fix < 0:
                raise ValueError(f"--mean-hllr {args.mean_hllr}: need H2 > 0 and lambda >= 0")
            sel = {"chosen": f"{h2_fix:g}/{lam_fix:g}"}
            log(f"  mean-hllr fixed: {sel['chosen']}")
        if sel["chosen"] != "none":
            h2, lam = (float(x) for x in sel["chosen"].split("/"))
            k2 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, h2, local_linear=True, ll_lambda=lam)
            k1 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, args.h)
            e_mh = {v: k2[v] - k1[v] for v in IX.TEMP_VARS}
            log("  mean-hllr: |shift| per cell-month " + ", ".join(f"{v} {float((e_mh[v].abs() * ctx.w_cell).sum(-1).mean()):.3f} K" for v in IX.TEMP_VARS)
                + "; by 20 y (tas, signed, cell-weighted) " + " ".join(f"{float((e_mh['tas'][i:i + 20] * ctx.w_cell).sum(-1).mean()):+.3f}" for i in range(0, 86, 20)))
            ORACLE = {"mode": "apply", "E": e_mh}
    if args.mean_hll:
        # `_mhll`: local-linear kernel mean at width H2 replaces the local-constant mean level (field correction before
        # the indices, training data only; applied like `_debias`)
        if args.mean_h or args.mean_hg or args.debias or args.sdfix or args.oracle:
            raise ValueError("--mean-hll is not combined with --mean-h / --mean-hg / --debias / --sdfix / --oracle")
        sel = mean_hll_inner(ctx, args)
        (out / "mean_hll_inner.json").write_text(json.dumps(sel, indent=1))
        log("  mean-hll inner: " + ", ".join(f"{k} {v:.5f}" for k, v in sel["mse_mean"].items()) + f" -> {sel['chosen']}")
        if sel["chosen"] != "none":
            k2 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, float(sel["chosen"]), local_linear=True)
            k1 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, args.h)
            e_mh = {v: k2[v] - k1[v] for v in IX.TEMP_VARS}
            log("  mean-hll: |shift| per cell-month " + ", ".join(f"{v} {float((e_mh[v].abs() * ctx.w_cell).sum(-1).mean()):.3f} K" for v in IX.TEMP_VARS)
                + "; by 20 y (tas, signed, cell-weighted) " + " ".join(f"{float((e_mh['tas'][i:i + 20] * ctx.w_cell).sum(-1).mean()):+.3f}" for i in range(0, 86, 20)))
            ORACLE = {"mode": "apply", "E": e_mh}
    if args.mean_hg:
        # `_mhg`: `_mh` switched on only where the bank brackets the target (nearest-donor distance, as `_te`)
        if args.mean_h or args.debias or args.sdfix or args.oracle:
            raise ValueError("--mean-hg is not combined with --mean-h / --debias / --sdfix / --oracle")
        sel = mean_hg_inner(ctx, args)
        (out / "mean_hg_inner.json").write_text(json.dumps(sel, indent=1))
        h2, d0 = float(sel["chosen"]["h2"]), float(sel["chosen"]["d0"])
        best = sorted(sel["mse_mean"].items(), key=lambda kv: kv[1])[:5]
        log(f"  mean-hg inner: v13 (h {args.h:g}) mse {sel['mse_mean'][f'{args.h:g}/inf']:.5f}; best "
            + ", ".join(f"{k} {v:.5f}" for k, v in best) + f" -> H2 {h2:g}, d0 {d0:g}")
        dmin = kernel_dmin(ctx, warp, args.fold, F.train, amp_render)
        gate = mean_hg_gate(dmin, d0)
        log(f"  mean-hg: held-out d_min q10/50/90/max {np.quantile(dmin, 0.1):.3f} / {np.median(dmin):.3f} / "
            f"{np.quantile(dmin, 0.9):.3f} / {dmin.max():.3f}; gate mean {gate.mean():.3f}, years on (>0) {int((gate > 0).sum())}")
        if h2 != args.h:
            k2 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, h2)
            k1 = kernel_mean(ctx, warp, args.fold, F.train, amp_render, args.h)
            g = torch.as_tensor(gate, dtype=torch.float32, device=ctx.device)[:, None, None]
            e_mh = {v: g * (k2[v] - k1[v]) for v in IX.TEMP_VARS}
            log("  mean-hg: |shift| per cell-month " + ", ".join(f"{v} {float((e_mh[v].abs() * ctx.w_cell).sum(-1).mean()):.3f} K" for v in IX.TEMP_VARS))
            ORACLE = {"mode": "apply", "E": e_mh}
    if args.debias:
        # `_debias`: the emulator's own time-mean monthly-mean temperature bias, measured on the TRAINING scenarios
        # (each rendered in-sample with its own year +-2 excluded, compared with its 21-y smoothed monthly means,
        # averaged over 2015-2100 and over the training scenarios) and subtracted from the daily fields of the target.
        dev_ = ctx.device
        bias = {v: torch.zeros(12, F.n_cells, device=dev_) for v in IX.TEMP_VARS}
        for tr in F.train:
            ORACLE = {"mode": "measure", "key": tr, "acc": {v: torch.zeros(86, 12, F.n_cells, device=dev_) for v in IX.TEMP_VARS}}
            render(ctx, warp, tr, F.train, args.inner_real, args.seed, args.h, 1.0, neff_min=args.neff_min)
            for v in IX.TEMP_VARS:
                bias[v] += (ORACLE["acc"][v] - smooth_truth_mm(F, tr, v, 10, dev_)).mean(0) / len(F.train)
        log("  debias: mean |time-mean bias| per cell-month " + ", ".join(
            f"{v} {float((bias[v].abs() * ctx.w_cell).sum(-1).mean()):.3f} K" for v in IX.TEMP_VARS))
        ORACLE = {"mode": "apply", "E": {v: (-bias[v])[None].expand(86, -1, -1) for v in IX.TEMP_VARS}}
    if args.sdfix:
        # `_sdfix`: within-month sd correction per cell and month, measured on the TRAINING scenarios only (each rendered
        # in-sample with its own year +-2 excluded; ratio of its true within-month variance to the ensemble's, both
        # averaged over 2015-2100, then over the training scenarios), applied to the target's days about each
        # realization's own monthly mean.
        dev_ = ctx.device
        lr_ = {v: torch.zeros(12, F.n_cells, device=dev_) for v in IX.TEMP_VARS}
        for tr in F.train:
            ORACLE = {"mode": "measure_sd", "key": tr, "acc": {v: torch.zeros(86, 12, F.n_cells, device=dev_) for v in IX.TEMP_VARS}}
            render(ctx, warp, tr, F.train, args.inner_real, args.seed, args.h, 1.0, neff_min=args.neff_min)
            for v in IX.TEMP_VARS:
                tv = smooth_truth_mm(F, tr, v, 0, dev_, stat=monthly_var).mean(0)
                lr_[v] += 0.5 * (tv / ORACLE["acc"][v].mean(0).clamp_min(1e-6)).log() / len(F.train)
        log("  sdfix: sd ratio truth / ensemble on the training scenarios: " + ", ".join(
            f"{v} mean {float((lr_[v].exp() * ctx.w_cell).sum(-1).mean()):.3f} mean |log| {float((lr_[v].abs() * ctx.w_cell).sum(-1).mean()):.3f}"
            for v in IX.TEMP_VARS))
        ORACLE = {"mode": "apply_sd", "ratio": {v: lr_[v].exp().clamp(0.8, 1.25)[None].expand(86, -1, -1) for v in IX.TEMP_VARS}}
    if args.oracle and args.oracle_kind == "pr":
        # ANALYSIS ONLY: v9 temperatures untouched; per year / month / cell the ensemble's wet-day (>= 1 mm) frequency and
        # mean wet-day intensity are moved to the held-out scenario's W-year smoothed values by a monotone map of the
        # daily amounts: the ensemble's own threshold tau whose exceedance frequency equals the truth's wet-day frequency
        # goes to 1 mm, amounts above it get the slope that reproduces the truth's wet-day intensity.
        dev_ = ctx.device
        ORACLE = {"mode": "measure_pr", "F": torch.zeros(86, 12, F.n_cells, len(PR_GRID), device=dev_),
                  "S": torch.zeros(86, 12, F.n_cells, len(PR_GRID), device=dev_)}
        render(ctx, warp, args.fold, F.train, args.n_real, args.seed, args.h, amp_render, neff_min=args.neff_min, gain=gain)
        fe, se = ORACLE["F"], ORACLE["S"]
        grid = torch.tensor(PR_GRID, device=dev_)
        j1 = PR_GRID.index(1.0)
        ens_int1 = se[..., j1] / fe[..., j1].clamp_min(1e-6)        # ensemble mean wet-day (>= 1 mm) intensity
        wm = lambda z: float((z * ctx.w_cell).sum(-1).mean())  # noqa: E731

        def pr_oracle_map(win: int, part: str) -> tuple[torch.Tensor, torch.Tensor]:
            """tau / slope of the monotone map for one (window, part). both = the original oracle; freq = tau from the
            truth's wet-day frequency, slope keeps the ensemble's own wet-day intensity; int = tau 1 mm (wet/dry
            pattern kept), slope moves the wet-day intensity to the truth's. The (nearly) dry mask is the original
            oracle's in every part."""
            hw_ = win // 2
            wet_f = smooth_truth_mm(F, args.fold, "pr", hw_, dev_, stat=lambda x: IX.monthly_mean((x >= 1).float()))
            wet_s = smooth_truth_mm(F, args.fold, "pr", hw_, dev_, stat=lambda x: IX.monthly_mean(x * (x >= 1)))
            # last grid index j with F_j >= truth frequency (F decreases with the threshold)
            j = ((fe >= wet_f[..., None]).sum(-1) - 1).clamp(0, len(PR_GRID) - 2)
            g0, g1 = grid[j], grid[j + 1]
            f0, f1 = fe.gather(-1, j[..., None])[..., 0], fe.gather(-1, (j + 1)[..., None])[..., 0]
            s0, s1 = se.gather(-1, j[..., None])[..., 0], se.gather(-1, (j + 1)[..., None])[..., 0]
            u = ((f0 - wet_f) / (f0 - f1).clamp_min(1e-9)).clamp(0.0, 1.0)
            tau = g0 + u * (g1 - g0)
            f_tau, s_tau = f0 + u * (f1 - f0), s0 + u * (s1 - s0)
            dry = (wet_f < 0.01) | (f_tau < 0.01)                   # (nearly) dry months: leave untouched
            tru_int = wet_s / wet_f.clamp_min(1e-6)                 # truth mean wet-day intensity
            if part == "int":
                tau, f_tau, s_tau = torch.ones_like(tau), fe[..., j1], se[..., j1]
            ens_int = s_tau / f_tau.clamp_min(1e-6)                 # ensemble mean amount of the days above tau
            target = ens_int1 if part == "freq" else tru_int
            slope = ((target - 1.0) / (ens_int - tau).clamp_min(1e-3)).clamp(0.25, 4.0)
            tau, slope = torch.where(dry, torch.ones_like(tau), tau), torch.where(dry, torch.ones_like(slope), slope)
            log(f"  precipitation oracle {part} {win} y: wet-day frequency truth {wm(wet_f):.4f} vs ensemble {wm(fe[..., j1]):.4f}; "
                f"intensity truth {wm(tru_int):.3f} vs ensemble {wm(ens_int1):.3f} mm; "
                f"mean |log tau| {wm(tau.log().abs()):.3f}; mean |log slope| {wm(slope.log().abs()):.3f}; untouched months {float(dry.float().mean()):.3f}")
            return tau, slope

        for part, win in pr_combos[1:]:
            # extra (part, window) pairs from the same pass 1, each scored into its own oracle dir
            tau, slope = pr_oracle_map(win, part)
            ORACLE = {"mode": "apply_pr", "tau": tau, "slope": slope}
            out_x = root / (run_name(args) + f"_ORACLE{ORACLE_PR_CODE[part]}{win}") / args.fold
            out_x.mkdir(parents=True, exist_ok=True)
            pred_x, info_x = render(ctx, warp, args.fold, F.train, args.n_real, args.seed, args.h, amp_render,
                                    neff_min=args.neff_min, gain=gain)
            info_x["train_scores"] = train_scores
            RT.score_and_save(F, out_x, pred_x, {"idxfit": hp, "render": info_x, "n_real": args.n_real, "amp": args.amp,
                                                 "amp_from_inner": amp_info, "oracle_pr": {"part": part, "win": win},
                                                 "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, ctx.truth, t0)
            del pred_x, info_x
        tau, slope = pr_oracle_map(pr_combos[0][1], pr_combos[0][0])
        del fe, se
        ORACLE = {"mode": "apply_pr", "tau": tau, "slope": slope}
    elif args.oracle and args.oracle_kind == "sd":
        # ANALYSIS ONLY: v9's means kept; the within-month standard deviation of each month taken from the held-out
        # scenario's W-year smoothed within-month variance (ratio to the ensemble's own mean within-month variance).
        dev_ = ctx.device
        ORACLE = {"mode": "measure_sd", "acc": {v: torch.zeros(86, 12, F.n_cells, device=dev_) for v in IX.TEMP_VARS}}
        render(ctx, warp, args.fold, F.train, args.n_real, args.seed, args.h, amp_render, neff_min=args.neff_min, gain=gain)
        ratio = {}
        for v in IX.TEMP_VARS:
            tv = smooth_truth_mm(F, args.fold, v, args.oracle_win // 2, dev_, stat=monthly_var)
            ratio[v] = (tv / ORACLE["acc"][v].clamp_min(1e-6)).sqrt().clamp(0.5, 2.0)
            lr = ratio[v].log()
            log(f"  shape oracle {v}: sd ratio truth / ensemble: weighted mean {float((ratio[v] * ctx.w_cell).sum(-1).mean()):.3f}, "
                f"mean |log ratio| {float((lr.abs() * ctx.w_cell).sum(-1).mean()):.3f}")
        np.savez_compressed(out / "oracle_sd_ratio.npz", **{v: ratio[v].cpu().numpy().astype(np.float16) for v in IX.TEMP_VARS})
        ORACLE = {"mode": "apply_sd", "ratio": ratio}
    elif args.oracle:
        # ANALYSIS ONLY (uses the held-out scenario's data): the same render with each month's ensemble-mean
        # temperature moved to the held-out scenario's centred 21-y smoothed monthly mean (historical years pad the
        # left edge). Everything else is unchanged. Pass 1 measures the ensemble's monthly means with the same draws.
        dev_ = ctx.device
        ORACLE = {"mode": "measure", "acc": {v: torch.zeros(86, 12, F.n_cells, device=dev_) for v in IX.TEMP_VARS}}
        render(ctx, warp, args.fold, F.train, args.n_real, args.seed, args.h, amp_render, neff_min=args.neff_min, gain=gain)
        e_ = {}
        for v in IX.TEMP_VARS:
            e_[v] = smooth_truth_mm(F, args.fold, v, args.oracle_win // 2, dev_) - ORACLE["acc"][v]
            log(f"  oracle {v}: mean |smoothed truth - ensemble monthly mean| {float((e_[v].abs() * ctx.w_cell).sum(-1).mean()):.3f} K")
        np.savez_compressed(out / "oracle_correction.npz", **{v: e_[v].cpu().numpy().astype(np.float16) for v in IX.TEMP_VARS})
        ORACLE = {"mode": "apply", "E": e_}
    if args.t_diag and TDEP is not None:
        TDEP["acc"] = {v: {k: torch.zeros(86, 12, F.n_cells, device=ctx.device) for k in ("skew", "dskew", "r1", "dr1") + (("iav0", "iav1") if args.t_iav else ())}
                       for v in IX.TEMP_VARS}
    pred, info = render(ctx, warp, args.fold, F.train, args.n_real, args.seed, args.h, amp_render, neff_min=args.neff_min,
                        gain=gain)
    if args.t_diag and TDEP is not None:
        np.savez_compressed(out / "tdep_diag.npz", **{f"{v}_{k}": (a / args.n_real).cpu().numpy().astype(np.float16)
                                                     for v, d in TDEP["acc"].items() for k, a in d.items()})
        TDEP["acc"] = None
    ORACLE = None
    info["debias"] = bool(args.debias)
    if args.oracle and args.oracle_kind == "pr":
        info["oracle_pr"] = {"part": pr_combos[0][0], "win": pr_combos[0][1]}
    info["train_scores"] = train_scores
    if args.mode == "submit":
        zc = np.load(F.cache / "cells.npz")
        np.savez(out / "pred_land.npz", i_lat=zc["i_lat"][:F.n_cells], j_lon=zc["j_lon"][:F.n_cells], **pred)
        (out / "submit_info.json").write_text(json.dumps(
            {"idxfit": hp, "render": info, "amp": args.amp, "amp_from_inner": amp_info, "cache": str(F.cache),
             "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "sec": time.time() - t0}, indent=1))
        log(f"{out.parent.name} {F.cache.name}: land predictions for {F.n_cells} cells written ({time.time() - t0:.0f}s)")
        return
    RT.score_and_save(F, out, pred, {"idxfit": hp, "render": info, "n_real": args.n_real,
                                     "amp": args.amp, "amp_from_inner": amp_info,
                                     "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, ctx.truth, t0)


if __name__ == "__main__":
    main()
