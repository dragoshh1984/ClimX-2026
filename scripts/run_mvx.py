"""`mvx`: multi-view stochastic weather generator on latent Gaussian scores (experiments/mvx/DESIGN.md; algorithm in
src/climx/mvx.py). Base arm = per-region experts pd+sd+sm+rm+sl, pooled, on qshift forced marginals.

Pipeline per fold (leave-one-scenario-out; historical + the two training SSPs are the only daily data read):
  marginals   qshift ridge (spec g+g2+gslow+co2+gaer+aer, Ghat fitted to the 21-y GMT) of the monthly quantiles of
              tas and pr (run_tformer.shift_qhat) and of the DTR half-ranges up = tasmax - tas, dn = tas - tasmin
              (same ridge, own target stats cached in outputs/mvx/cache); evaluated at every year's own predictors
  fit         per AR6 region (one worker task): training latents, expert normal equations per cell x season, shrinkage
              to the region, cross-fitted (decade-parity) expert forecasts -> pooling weights per season x variable,
              4 x 4 residual copula
  simulate    per 128-cell chunk: n_real realizations from the real 2005-2014 latent history, 2015-2100, scores ->
              fields through the held-out SSP's forced marginals (forcing only), indices per realization (official
              code, cal364), unweighted mean. The held-out SSP's daily fields are never read; its indices only score.

Run name  mvx_reg_<pool>_<marg>_<dyn>[_e<experts>][_dg][_k<n0>]_n<R>_cal364_s<seed>
          mvx_cld_<marg>_stat_<win>[_pure][_cy<k>]_n<R>_cal364_s<seed>
          mvx_hyb_<pool>_<marg>_<dyn>_<win>[_pure][_e..][_dg][_k..][_cy<k>]_n<R>_cal364_s<seed>
  reg       per-region experts only
  cld       the cloud (src/climx/mvx_cloud.py, layer 4) alone drives the latents on the full grid (src/climx/mvx_grid.py)
  hyb       the cloud is one more expert `cl` in the pool
  hseq      no simulator: realization r, target year y replays the real historical latents of hist year
            (r + y) mod 165 (all 4 variables jointly, latents against the same forced marginal at that hist year),
            mapped through the target year's marginal (run name mvx_hseq_<marg>[_txd]_n<R>_cal364_s<seed>)
  oracle    ANALYSIS ONLY, needs --target (a TRAINING SSP): the target's own latents mapped back through its own
            marginal; must reproduce the truth (round trip / calendar / scoring-path check), never a submission
  <win>     cloud time-pooling window: fw<d> rolling +-d days | fs seasons | fsr seasons x region | fm<n> month blocks
  pure      cloud without the local persistence term h * z_t (pure advective form)
  cy<k>     cloud fitted on every k-th training year (default 2: all years need ~45 GB of stand-in scores)
  <pool>    llp = log-linear pool (product of experts), lin = linear pool (mixture)
  <marg>    qsh = qshift forced monthly quantiles at 7 levels;
            qse = dense empirical quantiles of hist 1985-2014 per cell x month (201 levels) + qshift forced delta
            qsn = qse whose reference is, per year, the 30 training rows (hist + training-SSP years) nearest in Ghat
            (rounded to 0.05 K); the qshift forced delta then only bridges the Ghat gap to those donors
            qsnk<K>i = qsnk with references built at a 0.05 K Ghat grid and interpolated linearly in Ghat
            qsnk<K> = qsn v2: the K Ghat-nearest training rows, tricube-weighted by Ghat distance, weighted quantiles,
            kernel centred on Ghat rounded to 0.01 K
            (dst = distemu marginals: not implemented yet)
  <dyn>     stat = stationary dynamics, gdyn = pd AR coefficients and pooling weights linear in Ghat
  e<list>   expert subset when not all of pd-sd-sm-rm-sl (e.g. _epd-rm)
  dg        pr dry-day latents by Gibbs data augmentation (default: uniform rank in the dry part, DESIGN.md)
  mc3       as mc2 with a 3rd-order chain, anchored per month (stationary wet fraction = the marginal's monthly one)
  oy<s>     occurrence year x season random logit effect, sd = s x (residual sd of logit monthly wet fraction after a
            21-y running mean, half-shrunk to the region); the anchor solves E_eta[wet fraction] = target (mc3 only)
  mc2       wet/dry occurrence from a 2nd-order Markov chain per cell x season (fitted on training rows), logit-shifted
            daily so its stationary wet fraction equals the marginal's; the pr latent gives only the intensity rank
  cdtr      qse: up / dn (or tasmax / tasmin with txd) reference curves per quintile of the day's tas rank in its
            cell-month, blended linearly between quintile centres by the tas latent (conditional DTR)
  ptl       qse family: pr reference curve above the 98 % wet rank = exponential tail in log1p (threshold + mean excess
            of the reference pool), instead of empirical quantiles ending at the sample max placed at 99.95 %
  txd       temperature latents tas, tasmax, tasmin (clamped around tas after mapping) instead of tas, up, dn
  k<n0>     shrinkage strength to the region, in pseudo-days (default 3650)
  crn       common random numbers: wet/dry chain and memory-flow extras on their own RNG streams (exact rain pairs)
  bc<w>     daily temperatures shifted by w x (truth - sim) per cell x month x band (coldest 10 % / mean / warmest
            10 %), measured on --bc-collect recon of the fold's TRAINING SSPs; e.g. _bc0p5 = weight 0.5;
            _bc1tx0p5 = weight 1, tasmax weight 0.5; _bc1txl0p5 = weight 1, tasmax coldest band x 0.5;
            trailing g = offset fitted as a + b x Ghat(year) on per-year recon offsets (--bc-gfit)
  wt<w>     wet-state temperature: z' = sqrt(1 - b^2 p(1-p)) z + w b (wet - p), b = wet-dry latent contrast per
            cell x month x temperature slot (--wt --wt-w w; needs --occ)
  qs<codes> forced-marginal shift spec beyond the default g+g2+gslow+co2+gaer+aer (--qspec; e.g. _qsods = +ods,
            _qsccn = +ccn, no<code> = a default code removed)
  bcz<w>    freezing anchor: share of days with tasmax / tasmin < 0 °C = sim share + w x recon (truth - sim) share
            (--bcz DIRS --bcz-w w; acts after _bc; e.g. _bc1_bcz1)
  bcp<w>    wet-day rain-amount correction: wettest-10 % and mean wet-day amount scaled by the recon truth/sim ratios
            (--bcp DIRS --bcp-w w; occurrence unchanged; acts after _bcz); a = ratios pooled over months,
            d = median over cells removed (per-cell pattern only)
  pcol      a --bc-collect run that also saved the pr bands (--bc-collect-pr), kept in its own dir
  mf<L>...  rain memory flow; letters after L: i wet-day intensity target, x no same-day temps, r rain-only window,
            cf per-cell rain-persistence features, l tomorrow's wet flag, m mean/sd match, q rank-gaussianize
  n<R>      realizations
  cal364    2100 rendered with 364 days (always on)
  s<seed>

Usage:
  uv run python scripts/run_mvx.py eval --fold ssp126 [--smoke] [--workers 6] [--seed 0] [--pool llp|lin]
      [--experts pd,sd,sm,rm,sl] [--marg qsh] [--n-real 100] [--gdyn] [--dry unif|gibbs]
  uv run python scripts/run_mvx.py eval --fold ssp126 --target ssp370 --smoke   # ANALYSIS: in-sample reconstruction
      of a TRAINING SSP (lag-1 / wet persistence / TXx climatology vs its truth); outputs/smoke_runs/mvx_recon
  uv run python scripts/run_mvx.py eval --fold ssp126 --marg qse --cell-stride 8   # ANALYSIS: every 8th land cell,
      outputs/smoke_runs/mvx_diag; score next to qshift on the same cells with scripts/distemu_diag.py
  --smoke: the first 300 land cells (one region), outputs/smoke_runs/mvx (plumbing; score not comparable)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
import tformer_prep as TP  # noqa: E402
from climx import mvx as M  # noqa: E402
from climx import mvx_cloud as MC  # noqa: E402
from climx import mvx_grid as MG  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx import mvx_flow as M_FLOW  # noqa: E402
from climx import mvx_memflow as M_MEMFLOW  # noqa: E402
from climx.indices import INDEX_ORDER, annual_indices, base_thresholds  # noqa: E402

N_HIST, N_ALL, N_FUT = R.N_HIST, TD.N_ALL, 86
SPEC = "g+g2+gslow+co2+gaer+aer"
DEFAULT_N0 = 3650.0
SUB_FIT = 256          # cells per fit sub-chunk inside a region task
SIM_CHUNK = 128        # cells per simulation task
SKIP_DAYS = {(N_HIST - 1, 364), (N_ALL - 1, 364)}   # padded 31 Dec of 2014 and 2100 (364-day years): never targets
DTR_CACHE = Path("outputs/mvx/cache")
CACHE = Path("outputs/tformer/cache")     # daily_<ssp>_<var>.npy (Y, 365, land cells), used by `_bc` collect
CLOUD_DIR = Path("outputs/mvx/cloud")
DEFAULT_CLOUD_STRIDE = 2   # cloud fitted on every 2nd training year (all years: stand-in scores ~45 GB peak)
log = RT.log


def ptl_tag(a: argparse.Namespace) -> str:
    """`_ptl` (98 % threshold) / `_ptl97` (other thresholds, in %), then `_pdx`."""
    s = ""
    if a.ptl:
        s += "_ptl" if a.ptl_p0 == 0.98 else ("_ptl" + f"{round(a.ptl_p0 * 100, 2):g}".replace(".", "p"))
        s += f"_pts{a.ptl_scale:g}".replace(".", "") if a.ptl_scale != 1.0 else ""
    return s + ("_pdx" if a.pdx else "")


def run_name(a: argparse.Namespace) -> str:
    txd = {"direct": "_txd", "ndtr": "_tndtr"}.get(a.tvars, "")
    mc = f"qsnk{a.qsn_k}{'i' if a.qsn_interp else ''}" if a.marg == "qsnk" else a.marg
    mc += "_xq" if a.xq else ""
    mc += f"_p{a.marg_pr}" if a.marg_pr else ""
    mc += f"_kh{a.qsnk_h:g}".replace(".", "") if a.qsnk_h != 1.0 else ""
    if a.arm == "hseq":
        return f"mvx_hseq_{mc}{txd}{ptl_tag(a)}_n{a.n_real}_cal364_s{a.seed}"
    if a.arm == "oracle":
        return f"mvx_oracle_{mc}{txd}{ptl_tag(a)}_cal364"
    cloud = f"_{a.window}" + ("_pure" if a.no_local else "")
    if a.arm == "cld":
        s = f"mvx_cld_{mc}_stat{cloud}"
        s += f"_cy{a.cloud_stride}" if a.cloud_stride != DEFAULT_CLOUD_STRIDE else ""
        return s + f"_n{a.n_real}_cal364_s{a.seed}"
    s = f"mvx_{a.arm}_{a.pool}_{mc}_{'gdyn' if a.gdyn else 'stat'}" + (cloud if a.arm == "hyb" else "")
    if tuple(a.experts) != M.EXPERTS:
        s += "_e" + "-".join(a.experts)
    s += "_dg" if a.dry == "gibbs" else ""
    s += f"_{a.occ}" if a.occ != "latent" else ""
    s += "_om" if a.occ_month else ""
    s += f"_op{a.occ_prior:g}".replace(".", "") if a.occ_prior != 4.0 else ""
    s += (("_oyd" if a.occ_year_dry else "_oy") + f"{a.occ_year:g}".replace(".", "")) if a.occ_year > 0 else ""
    s += {"direct": "_txd", "ndtr": "_tndtr"}.get(a.tvars, "")
    s += ("_tcpln" if a.tcpl_min_only else "_tcpl") if a.tcpl else ""
    s += TD.QLEVEL_TAG   # forced-quantile level set (CLIMX_QLEVELS), '' for the default 7 levels
    s += f"_rf{a.ref_start}" if getattr(a, "ref_start", REF_START_DEFAULT) != REF_START_DEFAULT else ""
    # _ty v1 (runs before 21:35 2026-11-30): annual daily detrend, unit daily variance; v2: per-season detrend and
    # normalization by the detrended daily variance (fixes SON sd 0 and the 0.5 slot correlations)
    s += (("_tyx" if a.ty_max_only else "_tymm" if getattr(a, "ty_minmax", False) else "_ty")
          + ("2" if M.TY_VERSION == 2 else "") + ("_tydjf" if getattr(a, "ty_djf_tas", False) else "")) if a.ty else ""
    s += (f"_tyg{'s' if a.ty_gate_scale else ''}{'m' if getattr(a, 'ty_gate_lower_min', False) else ''}{'u' if getattr(a, 'ty_gate_min_ungated', False) else ''}{'t' if getattr(a, 'ty_gate_tas_ungated', False) else ''}"
          f"{a.ty_gate:g}".replace(".", "p")
          if a.ty and a.ty_gate is not None else "")
    s += "_cdtr" if a.cdtr else ""
    s += ptl_tag(a)
    s += "_anti" if getattr(a, "antithetic", False) else ""
    s += f"_ccop{a.cell_copula:g}" if getattr(a, "cell_copula", 0) else ""
    s += {"all": "_rke", "temps": "_rket"}.get(getattr(a, "rank_eps", ""), "")
    s += "_crn" if getattr(a, "crn", False) else ""
    s += (f"_bc{a.bc_w:g}".replace(".", "p")
          + (f"tx{a.bc_w_tasmax:g}".replace(".", "p") if getattr(a, "bc_w_tasmax", None) is not None else "")
          + (f"txl{a.bc_w_tasmax_lo:g}".replace(".", "p") if getattr(a, "bc_w_tasmax_lo", None) is not None else "")
          + ("g" if getattr(a, "bc_gfit", False) else "")
          if getattr(a, "bc", None) else "")
    s += f"_bcz{a.bcz_w:g}".replace(".", "p") if getattr(a, "bcz", None) else ""
    s += (f"_bcp{a.bcp_w:g}".replace(".", "p") + ("a" if getattr(a, "bcp_annual", False) else "")
          + ("d" if getattr(a, "bcp_demean", False) else "")) if getattr(a, "bcp", None) else ""
    s += "_pcol" if getattr(a, "bc_collect_pr", False) else ""   # collect incl. pr bands (own dir, old collects kept)
    s += (f"_wt{a.wt_w:g}".replace(".", "p") + ("c" if getattr(a, "wt_cold", False) else "")) if getattr(a, "wt", False) else ""
    if getattr(a, "qspec", ""):   # name only the codes beyond the default spec
        extra = [c for c in a.qspec.split("+") if c not in SPEC.split("+")]
        drop = [c for c in SPEC.split("+") if c not in a.qspec.split("+")]
        s += "_qs" + "".join(extra) + ("".join(f"no{c}" for c in drop))
    s += ("_hsm" if getattr(a, "het_mean", False) else "_hs") if getattr(a, "het_scale", False) else ""
    s += (f"_mf{a.memflow}" + ("c" if getattr(a, "memflow_cons", False) else "")
          + ("i" if getattr(a, "memflow_int", False) else "")
          + ("x" if getattr(a, "memflow_no_xc", False) else "")
          + ("r" if getattr(a, "memflow_rain_only", False) else "")
          + ("cf" if getattr(a, "memflow_cell", False) else "")
          + ("l" if getattr(a, "memflow_lead", False) else "")
          + ("m" if getattr(a, "memflow_mm", False) else "")
          + ("q" if getattr(a, "memflow_rank", False) else "")
          + (f"w{a.memflow_w:g}".replace(".", "p") if getattr(a, "memflow_w", 1.0) < 1.0 else "")) if getattr(a, "memflow", 0) else ""
    s += (f"_fm{a.flow_hidden}e{a.flow_epochs}h{a.flow_steps}{'nc' if a.flow_no_cond else ''}{'w' if a.flow_white else ''}{'m' if a.flow_mm else ''}{'r' if a.flow_rank else ''}{'i' if a.flow_insample else ''}{'o' if a.flow_orth else ''}{'t' if a.flow_temps_only else ''}" if getattr(a, "flow", False) else "")
    s += "_clt" if a.clt else ""
    s += (f"_clw{'n' if getattr(a, 'cl_wnorm', False) else ''}{a.cl_wmult:g}".replace(".", "p")
          if getattr(a, "cl_wmult", 1.0) != 1.0 else "")
    s += "_cla" if a.cla else ""
    s += f"_k{a.n0:g}" if a.n0 != DEFAULT_N0 else ""
    if a.arm == "hyb" and a.cloud_stride != DEFAULT_CLOUD_STRIDE:
        s += f"_cy{a.cloud_stride}"
    return s + f"_n{a.n_real}_cal364_s{a.seed}"


# ------------------------------------------------------------------ forced marginals (layer 5, qsh)
def dtr_stats(F: RT.Fold, key: str) -> np.ndarray:
    """(Y, 12, 2, L, n) monthly quantiles at TEMP_LEVELS of up = tasmax - tas and dn = tas - tasmin, for a TRAINING
    key (hist or a training SSP). Fold-independent; cached for the full cell set."""
    if key != "hist" and key not in F.train:
        raise AssertionError(f"leak guard: {key} is not training data for fold {F.fold}")
    n_all = len(np.load(F.cache / "cells.npz")["land_idx"])
    path = DTR_CACHE / f"dtrq_{key}{TD.QLEVEL_TAG}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")[..., :F.n_cells]
    n = n_all if not F.smoke else F.n_cells
    t0 = time.time()
    mm = {v: np.load(F.cache / f"daily_{key}_{v}.npy", mmap_mode="r") for v in ("tas", "tasmax", "tasmin")}
    Y = mm["tas"].shape[0]
    out = np.empty((Y, 12, 2, len(TD.TEMP_LEVELS), n), np.float32)
    for c0 in range(0, n, 1024):
        c1 = min(c0 + 1024, n)
        tas = np.asarray(mm["tas"][..., c0:c1])
        out[:, :, 0, :, c0:c1] = TP.month_quantiles(np.asarray(mm["tasmax"][..., c0:c1]) - tas, TD.TEMP_LEVELS)
        out[:, :, 1, :, c0:c1] = TP.month_quantiles(tas - np.asarray(mm["tasmin"][..., c0:c1]), TD.TEMP_LEVELS)
    if n == n_all:
        DTR_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, out)
        tmp.rename(path)
    log(f"  DTR quantile stats {key}: {n} cells ({time.time() - t0:.0f}s)")
    return out


class DtrQData:
    """Shift-model targets for the DTR half-ranges: raw(k, u) -> (12, 2, L, n)."""

    def __init__(self, F: RT.Fold):
        self.hist = dtr_stats(F, "hist")
        self.ssp = {s: dtr_stats(F, s) for s in F.train}

    def raw(self, key: str, u: int) -> np.ndarray:
        return np.asarray(self.hist[u] if u < N_HIST else self.ssp[key][u - N_HIST])


def qsh_curves(F: RT.Fold, keys: list[str], tmode: str = "dtr") -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """key -> (251, 12, NV, L, n) forced quantile curves of (tas, up, dn, pr) (tmode dtr) or (tas, tasmax, tasmin, pr)
    (tmode direct) in model space; zl (NV, L)."""
    qhat, qinfo = RT.shift_qhat(F, SPEC)
    L = len(TD.TEMP_LEVELS)
    zl = np.stack([M.ndtri(TD.TEMP_LEVELS)] * 3 + [M.ndtri(TD.PR_LEVELS)]).astype(np.float32)
    if tmode not in ("dtr", "direct", "ndtr"):
        raise ValueError(tmode)
    if tmode == "direct":
        return ({k: np.ascontiguousarray(qhat[k]) for k in keys}, zl,
                {"q_lam": qinfo["lam"], "spec": SPEC, "tvars": "tasmax/tasmin direct"})
    X = RT.shift_X(F, SPEC)
    model, dinfo = RT.shift_model_cached(F, DtrQData(F), X, f"mvxdtr_{SPEC}{RT.GMT_TAG}{TD.QLEVEL_TAG}")
    if len(TD.PR_LEVELS) != L:
        raise ValueError("temperature and pr level sets must have the same length")
    curves = {}
    for k in keys:
        dtr = np.sort(model.predict(X[k]).reshape(N_ALL, 12, 2, L, F.n_cells), axis=-2)
        c = np.empty((N_ALL, 12, M.NV, L, F.n_cells), np.float32)
        c[:, :, 0], c[:, :, 1:3], c[:, :, 3] = qhat[k][:, :, 0], np.maximum(dtr, 0.0), qhat[k][:, :, 3]
        if tmode == "ndtr":    # slot 1 = tasmax forced quantiles (direct), slot 2 = dn half-range (DTR ridge)
            c[:, :, 1] = qhat[k][:, :, 1]
        curves[k] = c
    del qhat
    log(f"  DTR ridge: lam {dinfo['lam']}")
    return curves, zl, {"q_lam": qinfo["lam"], "dtr_lam": dinfo["lam"], "spec": SPEC}


# ------------------------------------------------------------------ workers
_W: dict = {}


REF_START_DEFAULT = 1985
REF_US = np.arange(REF_START_DEFAULT - 1850, N_HIST)   # qse reference years: hist 1985-2014 (`--ref-start` widens it)


def make_marginal(curves_sub: dict[str, np.ndarray], cols: np.ndarray, ref_key: str):
    """Layer-5 marginal for a cell subset: curves_sub key -> (251, 12, NV, 7, c) sliced qshift curves; cols = the
    cells' columns in the land cache (qse reads the reference years' daily fields there). `--marg-pr`: temperature
    slots from --marg, pr from the qsnk<K>[i] marginal (M.SplitMarginal)."""
    cfg = _W["cfg"]
    mt = _make_one(curves_sub, cols, ref_key, cfg.get("marg", "qsh"), cfg.get("qsn_k"), bool(cfg.get("qsn_interp")))
    if not cfg.get("marg_pr"):
        return mt
    k, interp = parse_marg_pr(cfg["marg_pr"])
    return M.SplitMarginal(mt, _make_one(curves_sub, cols, ref_key, "qsnk", k, interp))


def parse_marg_pr(code: str) -> tuple[int, bool]:
    """'qsnk90i' -> (90, True); 'qsnk60' -> (60, False)."""
    import re
    m = re.fullmatch(r"qsnk(\d+)(i?)", code)
    if m is None:
        raise ValueError(f"--marg-pr must be qsnk<K>[i], got {code!r}")
    return int(m.group(1)), bool(m.group(2))


def needs_train(cfg: dict) -> bool:
    """The marginal reads training-SSP curves / daily rows (Ghat-near references)."""
    return cfg.get("marg") in ("qsn", "qsnk") or bool(cfg.get("marg_pr"))


def _make_one(curves_sub: dict[str, np.ndarray], cols: np.ndarray, ref_key: str, marg: str, qsn_k: int | None,
              qsn_interp: bool):
    W = _W
    tmode = W["cfg"].get("tvars", "dtr")
    if marg == "qsh":
        return M.QShiftMarginal(curves_sub, W["zl"], tmode)
    cs = _cells(cols)
    if marg in ("qsn", "qsnk"):
        missing = [k for k in W["train"] if k not in curves_sub]
        if missing:
            raise AssertionError(f"qsn needs the training keys' curves too, missing {missing}")
        ld = lambda f: {v: np.asarray(np.load(W["cache"] / f"daily_{f}_{v}.npy", mmap_mode="r")[..., cs])  # noqa: E731
                        for v in ("tas", "tasmax", "tasmin", "pr")}
        H, hk = ld("hist"), W["train"][0]
        pool = [(hk, u, float(W["ghat"][hk][u]), {v: a[u] for v, a in H.items()}) for u in range(N_HIST)]
        for s in W["train"]:
            S = ld(s)
            pool += [(s, N_HIST + i, float(W["ghat"][s][N_HIST + i]), {v: a[i] for v, a in S.items()})
                     for i in range(N_FUT)]
        if marg == "qsnk" and qsn_interp:
            mg = M.QSNKIMarginal(curves_sub, W["ghat"], pool, TD.TEMP_LEVELS, TD.PR_LEVELS, tmode, k=qsn_k)
        elif marg == "qsnk":
            mg = M.QSNKMarginal(curves_sub, W["ghat"], pool, TD.TEMP_LEVELS, TD.PR_LEVELS, tmode, k=qsn_k)
        else:
            mg = M.QSNMarginal(curves_sub, W["ghat"], pool, TD.TEMP_LEVELS, TD.PR_LEVELS, tmode,
                               cdtr=bool(W["cfg"].get("cdtr")))
        mg.ptl = bool(W["cfg"].get("ptl"))
        return _set_pdx(mg, cols)
    ref = {v: np.asarray(np.load(W["cache"] / f"daily_hist_{v}.npy", mmap_mode="r")[REF_US][..., cs])
           for v in ("tas", "tasmax", "tasmin", "pr")}
    return _set_pdx(M.QSEMarginal.from_reference(curves_sub, ref_key, REF_US, ref, TD.TEMP_LEVELS, TD.PR_LEVELS,
                                                  tmode, cdtr=bool(W["cfg"].get("cdtr")),
                                                  ptl=bool(W["cfg"].get("ptl"))), cols)


_REGION_ALL: list[np.ndarray] = []   # survives _W.clear(); fork workers inherit it


def _set_pdx(mg, cols: np.ndarray):
    """`_pdx`: extrapolate the forced pr delta above qshift's top level; slopes half-shrunk to the AR6-region median."""
    mg.pdx = bool(_W["cfg"].get("pdx"))
    if mg.pdx:
        mg.pdx_groups = _REGION_ALL[0][np.asarray(cols)]
    return mg


def _cells(idx: np.ndarray) -> slice | np.ndarray:
    return slice(int(idx[0]), int(idx[-1]) + 1) if np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)) else idx


# ------------------------------------------------------------------ training-latent disk cache (`--latent-cache`)
LATENT_CACHE_ROOT = Path("outputs/mvx/latent_cache")
LATENT_CACHE_VERSION = "lc1"   # bump when the latent mapping changes in a way the source hash below cannot see


class _CountRNG:
    """Generator proxy for the latent mapping: counts the float64 uniforms drawn, so a cache hit can advance the real
    stream by exactly that many (PCG64: one 64-bit output per double) and stay bit-identical to a miss."""

    def __init__(self, rng: np.random.Generator):
        self.rng, self.n = rng, 0

    def random(self, size=None, dtype=np.float64):
        if dtype is not np.float64 and dtype != np.float64:
            raise TypeError("latent mapping is expected to draw float64 uniforms only")
        out = self.rng.random(size)
        self.n += int(np.size(out))
        return out


def latent_cache_key(cfg: dict, train: list[str], fold: str, cols: np.ndarray, data_cache: Path
                     ) -> tuple[Path, str]:
    """(file, key json) of one sub-chunk's training latents. The key holds every input of the mapping: fold / train
    keys, seed, all marginal flags and module knobs, the qshift spec tags, the cells, and a hash of the mapping source
    (climx/mvx.py, climx/qdm.py, climx/tformer_data.py and this file's marginal / latent functions)."""
    import hashlib
    import inspect
    src = "".join((Path(M.__file__).parent / f).read_text() for f in ("mvx.py", "qdm.py", "tformer_data.py"))
    src += "".join(inspect.getsource(f) for f in (make_marginal, _make_one, parse_marg_pr, needs_train, _set_pdx,
                                                     _latents, qsh_curves))
    key = {"v": LATENT_CACHE_VERSION, "fold": fold, "train": list(train), "seed": cfg["seed"],
           "data_cache": str(Path(data_cache).resolve()),
           "marg": {k: cfg.get(k) for k in ("marg", "marg_pr", "tvars", "qsn_k", "qsn_interp", "cdtr", "ptl", "pdx",
                                            "xq", "ptl_p0", "ptl_scale", "qsnk_h")},
           "knobs": {"PTL_P0": M.PTL_P0, "PTL_SCALE": M.PTL_SCALE, "QSNK_H_MULT": M.QSNK_H_MULT, "QSE_XQ": M.QSE_XQ},
           "qshift": [SPEC, RT.GMT_TAG, TD.QLEVEL_TAG, bool(RT.CAL364)], "ref_us": [int(REF_US[0]), int(REF_US[-1])],
           "src": hashlib.sha1(src.encode()).hexdigest()}
    kj = json.dumps(key, sort_keys=True)
    h = hashlib.sha1(kj.encode()).hexdigest()[:16]
    ch = hashlib.sha1(np.ascontiguousarray(cols, np.int64).tobytes()).hexdigest()[:12]
    return LATENT_CACHE_ROOT / f"{fold}_{h}" / f"sub{int(cols[0]):05d}_{len(cols)}_{ch}.npz", kj


def _latents(marg: M.QShiftMarginal, key: str, us: range, daily: dict[str, np.ndarray], rng: np.random.Generator
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """daily var -> (Y, 365, c) -> z (Y*365, NV, c), dry (Y*365, c), zstar (Y*365, c)."""
    zs, ds, ss = [], [], []
    for i, u in enumerate(us):
        z, d, s = marg.to_latent(key, u, {v: a[i] for v, a in daily.items()}, rng)
        zs.append(z), ds.append(d), ss.append(s)
    return np.concatenate(zs), np.concatenate(ds), np.concatenate(ss)


def _occ_result(cfg: dict, k: np.ndarray, n: np.ndarray, sd: np.ndarray):
    """Region's occurrence parameters: mc2 logits (NS, 4, c) as before, or (logits, sd | None) for mc3 / oy."""
    if cfg.get("occ") == "mc2" and cfg.get("occ_year", 0) == 0 and not cfg.get("occ_month"):
        return M.occ_logits(k, n)
    if cfg.get("occ") not in ("mc2", "mc3"):
        return None
    sdy = None
    if cfg.get("occ_year", 0) > 0:   # half-shrink the variance to the region mean, then scale
        v = sd.astype(np.float64) ** 2
        sdy = (cfg["occ_year"] * np.sqrt(0.5 * v + 0.5 * v.mean(1, keepdims=True))).astype(np.float32)
    return (M.occ_logits(k, n), sdy)


def _region_rate(cfg: dict, nc: int, ym: np.ndarray | None) -> float:
    n_targets = (N_ALL * 365 - M.MAX_LAG) + N_FUT * 365
    rate = min(1.0, cfg["pool_samples"] * M.NS / (n_targets * nc))
    if ym is not None:
        rate = min(1.0, rate * len(ym) / ym.sum() * 365 / 364)
    return rate


def _fit_sub(task: tuple[int, np.ndarray, int]) -> dict:
    """Stage A of the region fit for one sub-chunk (idx[s0:s0 + SUB_FIT]): training latents, the sub-chunk's normal
    equations and pooling samples (region-level sampling rate), occurrence counts. Cells are local to the sub-chunk;
    _fit_finish shifts them by s0. Same RNG stream per sub-chunk as the former single-task loop."""
    reg, idx, s0 = task
    W, cfg = _W, _W["cfg"]
    t0 = time.time()
    train, experts, nc = W["train"], cfg["experts"], len(idx)
    ym = W.get("cl_year_mask")          # hyb only: pooling points restricted to years with cloud forecasts
    rate = _region_rate(cfg, nc, ym)
    sub = idx[s0:s0 + SUB_FIT]
    st = M.Stats(experts, len(sub), cfg["gdyn"])
    smp = M.Samples()
    lat = {}
    order = {"mc2": 2, "mc3": 3}.get(cfg.get("occ"), 2)
    G = 12 if cfg.get("occ_month") else M.NS
    occ_k, occ_n = np.zeros((G, 2 ** order, len(sub))), np.zeros((G, 2 ** order, len(sub)))
    occ_sd = np.zeros((M.NS, len(sub)), np.float32)
    cs = _cells(sub)
    cols = W["cols"][sub] if "cols" in W else sub
    marg = make_marginal({k: np.ascontiguousarray(W["curves"][k][..., cs]) for k in train}, cols, train[0])
    rng = np.random.default_rng([cfg["seed"], 11, int(sub[0])])
    csd = _cells(cols)
    ld = lambda key: {v: np.asarray(np.load(W["cache"] / f"daily_{key}_{v}.npy", mmap_mode="r")[..., csd])  # noqa: E731
                      for v in ("tas", "tasmax", "tasmin", "pr")}
    dh_ = ld("hist")
    cache_file, cache_key, cache_hit, cache_new = None, None, None, {}
    if cfg.get("latent_cache"):
        cache_file, cache_key = latent_cache_key(cfg, train, W["fold"], np.asarray(cols), W["cache"])
        if cache_file.exists():
            cache_hit = np.load(cache_file)
            if str(cache_hit["key"]) != cache_key:
                raise AssertionError(f"latent cache key mismatch in {cache_file}")

    def latents_of(tag: str, key: str, us: range, daily: dict) -> tuple:
        if cache_hit is not None:
            rng.bit_generator.advance(int(cache_hit[f"n_{tag}"]))
            return cache_hit[f"z_{tag}"], cache_hit[f"d_{tag}"], cache_hit[f"s_{tag}"]
        cr = _CountRNG(rng)
        out = _latents(marg, key, us, daily, cr)
        if cache_file is not None:
            cache_new.update({f"z_{tag}": out[0], f"d_{tag}": out[1], f"s_{tag}": out[2], f"n_{tag}": cr.n})
        return out

    zh, dh, sh = latents_of("hist", train[0], range(N_HIST), dh_)
    wts = M.wt_sums(zh, dh) if cfg.get("wt") else None   # `_wt`: raw marginal latents, before the coupling
    rho = None
    if cfg.get("tcpl"):     # per cell x season coupling from the hist latents; all series in the coupled space
        rho = M.tcpl_rho(zh)
        if cfg.get("tcpl_min_only"):   # `_tcpln`: couple the tasmin slot only; tasmax keeps its own dynamics
            rho[:, 0] = 0.0
        zh = M.tcpl_forward(zh, rho)
    tys = M.ty_sums(zh) if cfg.get("ty") else None   # `_ty`: in the modelled (coupled) space, hist + each SSP
    for i, s in enumerate(train):
        ds_ = ld(s)
        zf, df, sf = latents_of(s, s, range(N_HIST, N_ALL), ds_)
        if wts is not None:
            wts = {k: a + b for (k, a), b in zip(wts.items(), M.wt_sums(zf, df).values())}
        if rho is not None:
            zf = M.tcpl_forward(zf, rho)
        if tys is not None:
            tys = {k: a + b for (k, a), b in zip(tys.items(), M.ty_sums(zf).values())}
        if cfg.get("occ") in ("mc2", "mc3"):   # hist counted once; each SSP continues from hist's last year
            cnt = (M.occ_counts if order == 2 and not cfg.get("occ_month")
                   else lambda x: M.occ_counts_k(x, order, bool(cfg.get("occ_month"))))  # noqa: E731
            k_, n_ = cnt(np.concatenate([dh_["pr"][-1:], ds_["pr"]]))
            if i == 0:
                kh, nh = cnt(dh_["pr"])
                k_, n_ = k_ + kh, n_ + nh
            occ_k += k_
            occ_n += n_
        z = np.concatenate([zh, zf])
        if cfg["dry"] == "gibbs":
            upd = np.ones(z.shape[0], bool) if i == 0 else (np.arange(z.shape[0]) >= N_HIST * 365)
            z[:, M.I_PR] = M.gibbs_dry(z[:, M.I_PR], np.concatenate([dh, df]), np.concatenate([sh, sf]),
                                       np.broadcast_to(upd[:, None], (z.shape[0], z.shape[2])), rng)
            if i == 0:
                zh = z[:N_HIST * 365].copy()
        t_first = M.MAX_LAG if i == 0 else N_HIST * 365
        for k, a in M.accumulate(st, smp, z, t_first, W["gstd"][s], rate, rng, 0, SKIP_DAYS,
                                 year_mask=ym, series_id=i,
                                 zstar=np.concatenate([sh, sf]) if M.MEM_ZS else None).items():
            lat[k] = lat.get(k, 0.0) + a
    if cfg.get("occ_year", 0) > 0:
        occ_sd[:] = M.year_logit_sd([dh_["pr"]] + [ld(k)["pr"] for k in train])
    if cache_file is not None and cache_hit is None:   # atomic write: tmp file then rename
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez(tmp, key=np.array(cache_key), **cache_new)
        os.replace(tmp, cache_file)
    return {"reg": reg, "s0": s0, "st": st, "smp": smp.cat() if smp.cell else None, "lat": lat, "occ_k": occ_k,
            "occ_n": occ_n, "occ_sd": occ_sd, "init": zh[-M.INIT_DAYS:], "rho": rho, "ty": tys, "wt": wts, "sec": time.time() - t0}


def _merge_subs(reg: int, idx: np.ndarray, parts: list[dict]) -> tuple:
    """Stage-A parts of one region -> region Stats, concatenated samples (cells region-local), latent sums,
    occurrence counts, init."""
    cfg = _W["cfg"]
    nc = len(idx)
    st = M.Stats(cfg["experts"], nc, cfg["gdyn"])
    parts = sorted(parts, key=lambda p: p["s0"])
    lat, smps = {}, []
    nq = parts[0]["occ_k"].shape[1]
    G = parts[0]["occ_k"].shape[0]
    occ_k, occ_n = np.zeros((G, nq, nc)), np.zeros((G, nq, nc))
    occ_sd = np.zeros((M.NS, nc), np.float32)
    init = np.empty((M.INIT_DAYS, M.NV, nc), np.float32)
    for p in parts:
        c = slice(p["s0"], p["s0"] + p["st"].n_cells)
        for e in cfg["experts"]:
            st.xtx[e][:, :, :, c] = p["st"].xtx[e]
            st.xty[e][:, :, :, c] = p["st"].xty[e]
        st.yy[:, :, :, c] = p["st"].yy
        st.n[:, :, c] = p["st"].n
        if p["smp"] is not None:
            smps.append(p["smp"] | {"cell": p["smp"]["cell"] + p["s0"]})
        for k, a in p["lat"].items():
            lat[k] = lat.get(k, 0.0) + a
        occ_k[:, :, c], occ_n[:, :, c], occ_sd[:, c] = p["occ_k"], p["occ_n"], p["occ_sd"]
        init[:, :, c] = p["init"]
    S = {k: np.concatenate([d[k] for d in smps]) for k in smps[0]}
    _merge_subs.wt = (None if parts[0].get("wt") is None
                      else {k: np.concatenate([p["wt"][k] for p in parts], axis=-1) for k in parts[0]["wt"]})
    _merge_subs.rho = (None if parts[0].get("rho") is None
                       else np.concatenate([p["rho"] for p in parts], axis=-1))   # (NS, 2, nc) `_tcpl`
    _merge_subs.ty = (None if parts[0].get("ty") is None   # `_ty` sums: cell arrays concatenated, year counts shared
                      else {k: (np.concatenate([p["ty"][k] for p in parts], axis=-1) if np.ndim(a) else a)
                            for k, a in parts[0]["ty"].items()})
    return st, S, lat, occ_k, occ_n, occ_sd, init, sum(p["sec"] for p in parts)


def _fit_region(task: tuple[int, np.ndarray]) -> dict:
    """Layers 1-3 for one AR6 region in one task (stage A over its sub-chunks, then _fit_finish)."""
    reg, idx = task
    parts = [_fit_sub((reg, idx, s0)) for s0 in range(0, len(idx), SUB_FIT)]
    return _fit_finish((reg, idx, parts))


def _cell_rain_features(S: dict, n_cells: int, k0: float = 50.0) -> np.ndarray:
    """`_mf<L>cf`: per-cell rain-persistence features from the region's training pooling points (training scenarios
    only): (wet-wet lag-1 correlation of the wet-day intensity score, P(wet | wet), wet fraction), each shrunk toward
    the region value with pseudo-count k0. Needs S["zs"] (MEM_ZS) and S["mem"] (MEM_L >= 1)."""
    zs = S["zs"].astype(np.float64)
    y = S["y"][:, M.I_PR].astype(np.float64)
    yp = S["mem"][:, -1, M.I_PR].astype(np.float64)
    wt, wy = y > zs[:, -1], yp > zs[:, -2]

    def zu(x, z):
        pd_ = M.ndtr(z)
        return M.ndtri(np.clip((M.ndtr(x) - pd_) / np.maximum(1.0 - pd_, 1e-9), 1e-6, 1 - 1e-6))

    ww = wt & wy
    a, b = zu(y[ww], zs[ww, -1]), zu(yp[ww], zs[ww, -2])
    cw = S["cell"][ww]
    reg_rho = float(np.corrcoef(a, b)[0, 1]) if ww.sum() > 10 else 0.0
    reg_pww, reg_wf = ww.sum() / max(wy.sum(), 1), float(wt.mean())
    out = np.empty((n_cells, 3), np.float32)
    for c in range(n_cells):
        mc = cw == c
        n = int(mc.sum())
        r = float(np.corrcoef(a[mc], b[mc])[0, 1]) if n > 10 else reg_rho
        r = reg_rho if not np.isfinite(r) else r
        nwy = int((wy & (S["cell"] == c)).sum())
        nall = int((S["cell"] == c).sum())
        out[c, 0] = (n * r + k0 * reg_rho) / (n + k0)
        out[c, 1] = (n + k0 * reg_pww) / (nwy + k0)
        out[c, 2] = (wt[S["cell"] == c].sum() + k0 * reg_wf) / (nall + k0)
    return out


def _mem_subsample(mem_w: list, mem_r: list, mem_d: list, cfg: dict, reg: int) -> tuple:
    """`_mf`: (windows (n, L, NV), residuals (n, NV), day of year (n,)) of one region, at most cfg["memflow_max"]."""
    w, r, d = np.concatenate(mem_w), np.concatenate(mem_r), np.concatenate(mem_d)
    if len(w) > cfg["memflow_max"]:
        keep = np.sort(np.random.default_rng([cfg["seed"], 41, int(reg)]).choice(len(w), cfg["memflow_max"], replace=False))
        w, r, d = w[keep], r[keep], d[keep]
    return w, r, d


def _fit_finish(task: tuple[int, np.ndarray, list[dict]]) -> dict:
    """Stage B for one AR6 region: experts (shrunk to the region), pooling, copula from the merged stage-A parts."""
    reg, idx, parts = task
    W, cfg = _W, _W["cfg"]
    t0 = time.time()
    experts = cfg["experts"]
    st, S, lat, occ_k, occ_n, occ_sd, init, t_sub = _merge_subs(reg, idx, parts)
    rho = _merge_subs.rho
    wtb = None if _merge_subs.wt is None else M.wt_finish(_merge_subs.wt)
    ty = None if _merge_subs.ty is None else M.ty_finish(_merge_subs.ty)
    if ty is not None and cfg.get("ty_max_only"):   # `_tyx`: block effect on the tasmax slot only
        ty[:, [0, 2]] = 0.0
    if ty is not None and cfg.get("ty_minmax"):     # `_tymm`: tasmax and tasmin slots, not tas
        ty[:, [0]] = 0.0
    if ty is not None and cfg.get("ty_djf_tas"):    # `_tydjf`: tas effect in DJF only, no separate tasmin effect
        ty[1:, 0] = 0.0                              # (under _tcpln tasmin follows tas through the coupling)
        ty[:, 2] = 0.0
    t_lat = t_sub
    fits = M.fit_experts(st, cfg["n0"])
    E = len(experts)
    if cfg.get("arm") == "hyb":   # pooling (with `cl`) and copula are fitted in the main process
        f_, s_, c_ = S["fold"].astype(np.int64), S["season"].astype(np.int64), S["cell"]
        mu = np.stack([np.stack([(S[f"X_{e}"][:, v] * fits[e].b_cv[f_, s_, v, c_]).sum(-1) for e in experts], 1)
                       for v in range(M.NV)], 1).astype(np.float32)          # (m, NV, E)
        s2 = np.stack([np.stack([fits[e].s2_cv[f_, s_, v, c_] for e in experts], 1)
                       for v in range(M.NV)], 1).astype(np.float32)
        smp_out = {k: S[k] for k in ("season", "g", "u", "d", "series", "y")} | {"cell": idx[c_], "mu": mu, "s2": s2}
        return {"reg": reg, "idx": idx, "rho": rho, "ty": ty, "wt": wtb, "occ": _occ_result(cfg, occ_k, occ_n, occ_sd), "b": {e: fits[e].b.astype(np.float32) for e in experts},
                "s2": {e: fits[e].s2.astype(np.float32) for e in experts}, "smp": smp_out,
                "ll_heldout": {e: fits[e].ll_heldout for e in experts}, "ll_clim": M.ll_climatology(st),
                "init": init, "lat": lat, "n_samples": int(len(S["y"])), "sec_latent": t_lat,
                "sec": time.time() - t0}
    theta, beta = np.zeros((M.NS, M.NV, E)), np.zeros((M.NS, M.NV, E))
    chol = np.zeros((M.NS, M.NV, M.NV))
    chol_cell = np.zeros((M.NS, len(idx), M.NV, M.NV)) if cfg.get("cell_copula") else None
    flow_x1: list[np.ndarray] = []
    flow_c: list[np.ndarray] = []
    het = np.zeros((M.NS, M.NV, 3)) if cfg.get("het_scale") else None   # `_hs`: (a, E[z_prev^2], b)
    mem_w: list[np.ndarray] = []   # `_mf`: memory windows, residuals, day of year at the pooling points
    mem_r: list[np.ndarray] = []
    mem_d: list[np.ndarray] = []
    fstat = np.zeros((M.NS, len(idx), 2 * M.NV), np.float32) if cfg.get("flow_white") else None
    pool_ll, share = np.zeros((M.NS, M.NV)), np.zeros((M.NS, M.NV, E))
    mfeat = _cell_rain_features(S, len(idx)) if cfg.get("memflow_cell") else None   # `_mf<L>cf`: (cells, 3)
    for s in range(M.NS):
        m = S["season"] == s
        cell, fold, g = S["cell"][m], S["fold"][m], S["g"][m].astype(np.float64)
        resid = np.empty((int(m.sum()), M.NV))
        if cfg.get("flow"):   # `_fm`: conditioning of the flow at the pooling points (cross-validated expert fits)
            f_rel = np.empty((int(m.sum()), E, M.NV), np.float32)
            f_ls = np.empty((int(m.sum()), E, M.NV), np.float32)
            f_pm = np.empty((int(m.sum()), M.NV), np.float32)
            f_lpv = np.empty((int(m.sum()), M.NV), np.float32)
            flow_t = np.empty((int(m.sum()), M.NV))
        for v in range(M.NV):
            mu = np.stack([(S[f"X_{e}"][m][:, v] * fits[e].b_cv[fold, s, v, cell]).sum(-1) for e in experts], 1)
            s2 = np.stack([fits[e].s2_cv[fold, s, v, cell] for e in experts], 1)
            y = S["y"][m][:, v].astype(np.float64)
            th, be, nll = M.fit_pool(mu, s2, y, g if cfg["gdyn"] else np.zeros_like(g), cfg["pool"], cfg["gdyn"])
            theta[s, v], beta[s, v], pool_ll[s, v] = th, be, -nll
            eta = th[None] + be[None] * g[:, None]
            if cfg["pool"] == "llp":
                a = np.exp(eta) / s2
                share[s, v] = (a / a.sum(1, keepdims=True)).mean(0)
            else:
                pi = np.exp(eta - eta.max(1, keepdims=True))
                share[s, v] = (pi / pi.sum(1, keepdims=True)).mean(0)
            pm, pv = M.pooled_moments(th, be, mu, s2, g, cfg["pool"])
            resid[:, v] = (y - pm) / np.sqrt(pv)
            if cfg.get("flow"):
                if cfg.get("flow_insample"):   # `_fmi`: features AND target from the FULL expert fits, as in the sim
                    mu = np.stack([(S[f"X_{e}"][m][:, v] * fits[e].b[s, v, cell]).sum(-1) for e in experts], 1)
                    s2 = np.stack([fits[e].s2[s, v, cell] for e in experts], 1)
                    pm, pv = M.pooled_moments(th, be, mu, s2, g, cfg["pool"])
                    flow_t[:, v] = (y - pm) / np.sqrt(pv)
                else:
                    flow_t[:, v] = resid[:, v]
                f_rel[:, :, v] = (mu - pm[:, None]) / np.sqrt(pv)[:, None]
                f_ls[:, :, v] = np.log(s2 / pv[:, None])
                f_pm[:, v], f_lpv[:, v] = pm, np.log(pv)
        chol[s] = M.nearest_corr_chol(np.corrcoef(resid.T))
        if cfg.get("het_scale"):   # `_hs`: OLS of resid^2 on yesterday's latent^2, per temperature variable
            for v in range(3):
                zp = S["mem"][m][:, -1, v].astype(np.float64)
                x2 = zp ** 2
                r = resid[:, v].astype(np.float64)
                bm = 0.0
                if cfg.get("het_mean"):   # `_hsm`: odd mean term first (resid on zp|zp| with intercept and zp)
                    Xm = np.stack([np.ones_like(zp), zp, zp * np.abs(zp)], 1)
                    bm = float(np.clip(np.linalg.lstsq(Xm, r, rcond=None)[0][2], -0.2, 0.2))
                    r = r - bm * zp * np.abs(zp)
                X = np.stack([np.ones_like(x2), x2], 1)
                c0, c1 = np.linalg.lstsq(X, r ** 2, rcond=None)[0]
                het[s, v] = (float(np.clip(c1 / max(c0, 1e-6), 0.0, 2.0)), float(x2.mean()), bm)
        if cfg.get("memflow") and cfg.get("memflow_int"):   # `_mf<L>i`: wet pooling points; target = intensity score
            zs = S["zs"][m].astype(np.float64)                                # (n, L + 1) wet thresholds
            yp = S["y"][m][:, M.I_PR].astype(np.float64)
            wet = yp > zs[:, -1]
            pd_ = M.ndtr(zs[wet, -1])
            zu = M.ndtri(np.clip((M.ndtr(yp[wet]) - pd_) / np.maximum(1.0 - pd_, 1e-9), 1e-6, 1 - 1e-6))
            win = S["mem"][m][wet]
            wflag = (win[:, :, M.I_PR] > zs[wet, :-1]).astype(np.float32)[:, :, None]
            r_ = resid[wet].astype(np.float32).copy()
            r_[:, M.I_PR] = np.clip(zu, -M.Z_CLIP, M.Z_CLIP)
            if mfeat is not None:   # `_mf<L>cf`: the cell's own rain-persistence features ride along as extra columns
                r_ = np.concatenate([r_, mfeat[cell[wet]]], 1).astype(np.float32)
            if cfg.get("memflow_lead"):   # `_mf<L>l`: + tomorrow's wet flag (last extra column)
                r_ = np.concatenate([r_, S["lead"][m][wet][:, None]], 1).astype(np.float32)
            mem_w.append(np.concatenate([win, wflag], 2))
            mem_r.append(r_)
            mem_d.append(S["d"][m][wet].astype(np.int16))
        elif cfg.get("memflow"):
            mem_w.append(S["mem"][m])
            mem_r.append(resid.astype(np.float32))
            mem_d.append(S["d"][m].astype(np.int16))
        if cfg.get("cell_copula"):   # `_ccop<k>`: per-cell correlation, shrunk toward the region's with weight k
            k = cfg["cell_copula"]
            R_reg = np.corrcoef(resid.T)
            for c in range(len(idx)):
                rc = resid[cell == c]
                n_c = len(rc)
                R_c = np.corrcoef(rc.T) if n_c >= 10 else R_reg
                chol_cell[s, c] = M.nearest_corr_chol((n_c * R_c + k * R_reg) / (n_c + k))
        if cfg.get("flow"):
            extra = None
            if cfg.get("flow_white"):   # `_fmw`: whiten by this region-season's copula; per-cell shape features
                flow_t = np.linalg.solve(chol[s], flow_t.T).T
                fstat[s] = M_FLOW.cell_shape_stats(flow_t, cell, len(idx))
                extra = fstat[s][cell]
            flow_x1.append(flow_t.astype(np.float32))
            flow_c.append(M_FLOW.cond_features(f_rel, f_ls, f_pm, f_lpv, np.full(len(flow_t), s), g.astype(np.float32),
                                               extra))
    return {"reg": reg, "idx": idx, "rho": rho, "ty": ty, "wt": wtb, "b": {e: fits[e].b.astype(np.float32) for e in experts},
            "occ": _occ_result(cfg, occ_k, occ_n, occ_sd),
            "s2": {e: fits[e].s2.astype(np.float32) for e in experts}, "theta": theta, "beta": beta, "chol": chol,
            "share": share, "pool_ll": pool_ll, "ll_heldout": {e: fits[e].ll_heldout for e in experts},
            "flow": (np.concatenate(flow_x1), np.concatenate(flow_c)) if cfg.get("flow") else None, "fstat": fstat,
            "chol_cell": chol_cell,
            "het": het,
            "mfeat": mfeat,
            "mem": _mem_subsample(mem_w, mem_r, mem_d, cfg, reg) if cfg.get("memflow") else None,
            "ll_clim": M.ll_climatology(st), "init": init, "lat": lat, "n_samples": int(len(S["y"])),
            "sec_latent": t_lat, "sec": time.time() - t0}


def _assemble_occ(args: argparse.Namespace, parts: dict, n: int):
    if args.occ == "latent":
        return None
    first = next(iter(parts.values()))[1]
    if isinstance(first, np.ndarray):                                   # mc2 (as before)
        occ = np.zeros((M.NS, 4, n), np.float32)
        for idx, o in parts.values():
            occ[:, :, idx] = o
        return occ
    L = np.zeros(first[0].shape[:2] + (n,), np.float32)
    sd = np.zeros((M.NS, n), np.float32) if first[1] is not None else None
    for idx, (lg, s_) in parts.values():
        L[:, :, idx] = lg
        if sd is not None:
            sd[:, idx] = s_
    return M.OccModel({4: 2, 8: 3}[L.shape[1]], L, sd, dry_only=bool(args.occ_year_dry), per_month=bool(args.occ_month))


def _slice_occ(occ, sl):
    if occ is None:
        return None
    return occ.sliced(sl) if isinstance(occ, M.OccModel) else occ[..., sl]


def _replay_chunk(task: tuple[int, int]) -> dict:
    """hseq / oracle: no simulator, real latent sequences mapped through the target years' marginal."""
    c0, c1 = task
    W, cfg = _W, _W["cfg"]
    t0 = time.time()
    sl = slice(c0, c1)
    cols = W["cols"][sl] if "cols" in W else np.arange(c0, c1)
    tgt, hk = W["target"], W["train"][0]
    keys = list(dict.fromkeys([hk, tgt] + (W["train"] if needs_train(cfg) else [])))
    marg = make_marginal({k: np.ascontiguousarray(W["curves"][k][..., sl]) for k in keys}, cols, hk)
    rng = np.random.default_rng([cfg["seed"], 29, c0])
    csd = _cells(cols)
    src, us_src = (hk, range(N_HIST)) if cfg["arm"] == "hseq" else (tgt, range(N_HIST, N_ALL))
    fname = "hist" if cfg["arm"] == "hseq" else tgt      # cache files: hist (165, 365, n), SSPs (86, 365, n)
    daily = {v: np.asarray(np.load(W["cache"] / f"daily_{fname}_{v}.npy", mmap_mode="r")[..., csd])
             for v in ("tas", "tasmax", "tasmin", "pr")}
    if len(daily["tas"]) != len(us_src):
        raise AssertionError(f"daily_{fname}: {len(daily['tas'])} years, expected {len(us_src)}")
    Z = np.stack([marg.to_latent(src, u, {v: a[i] for v, a in daily.items()}, rng)[0]
                  for i, u in enumerate(us_src)])                                   # (Y, 365, NV, c)
    del daily
    R_ = cfg["n_real"]
    C = c1 - c0
    thr = {k: np.tile(a[:, sl], (1, R_)) for k, a in W["thr"].items()}
    acc: dict[str, np.ndarray] = {}
    diag: dict[str, float] = {}
    prev = None
    for yi in range(N_FUT):
        h = (np.arange(R_) + yi) % N_HIST if cfg["arm"] == "hseq" else np.array([yi])
        zy = np.ascontiguousarray(Z[h].transpose(1, 2, 0, 3))                       # (365, NV, R, c)
        f = marg.to_value(tgt, N_HIST + yi, zy)
        flat = {v: a.reshape(365, R_ * C) for v, a in f.items()}
        for k, x in M.phys_sums(flat["tas"], flat["pr"]).items():
            diag[k] = diag.get(k, 0.0) + x
        idx = year_indices(flat, prev, 2015 + yi, thr)
        prev = {v: a[-4:] for v, a in flat.items()}
        for k, a in idx.items():
            acc.setdefault(k, np.zeros((N_FUT, C)))[yi] = a.reshape(R_, C).sum(0)
    return {"c0": c0, "c1": c1, "acc": acc, "diag": diag, "sec": time.time() - t0}


def year_indices(fields: dict[str, np.ndarray], prev: dict[str, np.ndarray] | None, year: int,
                 thr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Official indices of one year from (365, N) fields; prev = the previous year's last 4 days (Rx5day windows
    across the year boundary, as run_tformer._indices on a contiguous block). 2100 drops 31 Dec (cal364)."""
    if not RT.CAL364:
        raise RuntimeError("mvx renders on the cal364 calendar only (set RT.CAL364)")
    D = 364 if year == 2100 else 365
    f = {v: a[:D] for v, a in fields.items()}
    doy, yr = np.arange(1, D + 1), np.full(D, year)
    if prev is not None:
        f = {v: np.concatenate([prev[v], a]) for v, a in f.items()}
        doy, yr = np.r_[np.arange(362, 366), doy], np.r_[np.full(4, year - 1), yr]
    out = annual_indices(f, yr, doy, thr)
    return {k: v[-1].astype(np.float32) for k, v in out.items()}


def bc_weights(a: argparse.Namespace) -> list[float]:
    """`_bc` weight per BC_VARS (tas, tasmax, tasmin): --bc-w for all, --bc-w-tasmax overriding tasmax."""
    w = [a.bc_w] * len(M.BC_VARS)
    if a.bc_w_tasmax is not None:
        w[M.BC_VARS.index("tasmax")] = a.bc_w_tasmax
    return w


def load_bc_gfit(dirs: str, cols: np.ndarray) -> np.ndarray:
    """`_bc<w>g`: per cell x month x band x var, OLS of the yearly truth - sim offset on the year's standardized Ghat,
    pooled over the recon dirs (training SSPs of the fold) -> (2, 12, 3, 3, len(cols)): intercept a, slope b; the
    simulator applies a + b * g(year). Needs collects that saved `dy` / `g` (v2)."""
    ys, gs = [], []
    for d in dirs.split(","):
        files = sorted(Path(d).glob("bc_c*.npz"))
        if not files or "dy" not in np.load(files[0]).files:
            raise FileNotFoundError(f"{d}: no v2 bc_c*.npz with per-year offsets (re-run --bc-collect)")
        by_col = {}
        for f in files:
            z = np.load(f)
            for i, c in enumerate(z["cols"]):
                by_col[int(c)] = z["dy"][..., i].astype(np.float64)
            g = z["g"].astype(np.float64)
        missing = [int(c) for c in cols if int(c) not in by_col]
        if missing:
            raise ValueError(f"{d}: {len(missing)} cells missing (first {missing[:5]})")
        ys.append(np.stack([by_col[int(c)] for c in cols], -1))     # (Y, 12, 3, 3, C)
        gs.append(g)
    y, g = np.concatenate(ys), np.concatenate(gs)
    gc = g - g.mean()
    b = np.tensordot(gc, y - y.mean(0), axes=(0, 0)) / (gc ** 2).sum()
    a = y.mean(0) - b * g.mean()
    out = np.stack([a, b]).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("bc gfit produced non-finite coefficients")
    return out


def load_bcz(dirs: str, cols: np.ndarray) -> np.ndarray:
    """`_bcz`: recon dirs (v3 collects with fz_delta) -> (12, 2 FZ_VARS, len(cols)) truth - sim share of days below
    0 °C, averaged over the dirs. Every requested cell must be present."""
    parts = []
    for d in dirs.split(","):
        by_col = {}
        for f in sorted(Path(d).glob("bc_c*.npz")):
            z = np.load(f)
            if "fz_delta" not in z.files:
                raise FileNotFoundError(f"{f}: no fz_delta (re-run --bc-collect with the freezing-share collect)")
            for i, c in enumerate(z["cols"]):
                by_col[int(c)] = z["fz_delta"][..., i]
        missing = [int(c) for c in cols if int(c) not in by_col]
        if missing:
            raise ValueError(f"{d}: {len(missing)} cells missing (first {missing[:5]})")
        parts.append(np.stack([by_col[int(c)] for c in cols], -1))
    out = np.mean(parts, 0).astype(np.float32)
    if not (np.isfinite(out).all() and np.abs(out).max() <= 1.0):
        raise ValueError("bcz share deltas non-finite or outside [-1, 1]")
    return out


def load_bcp(dirs: str, cols: np.ndarray, annual: bool = False, demean: bool = False) -> np.ndarray:
    """`_bcp`: recon dirs (collects with --bc-collect-pr) -> (12, 2, len(cols)) log(truth / sim) of the mean wet-day
    amount and the wettest-10 % mean, averaged over the dirs; months without wet days -> 0; clipped to +-log 2."""
    parts = []
    for d in dirs.split(","):
        by_col = {}
        for f in sorted(Path(d).glob("bc_c*.npz")):
            z = np.load(f)
            if "bcp_truth" not in z.files:
                raise FileNotFoundError(f"{f}: no bcp bands (re-run the collect with --bc-collect-pr)")
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(z["bcp_truth"] / z["bcp_sim"])
            for i, c in enumerate(z["cols"]):
                by_col[int(c)] = lr[..., i]
        missing = [int(c) for c in cols if int(c) not in by_col]
        if missing:
            raise ValueError(f"{d}: {len(missing)} cells missing (first {missing[:5]})")
        parts.append(np.stack([by_col[int(c)] for c in cols], -1))
    lr = np.stack(parts)                                                # (dirs, 12, 2, C), NaN = no wet day
    if annual:   # `a`: one ratio per cell x band, NaN-aware mean over months (monthly bands are noisy, 2026-12-02 16:05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lr = np.broadcast_to(np.nanmean(np.where(np.isfinite(lr), lr, np.nan), 1, keepdims=True), lr.shape)
    lr = np.where(np.isfinite(lr), lr, 0.0).mean(0)
    if demean:   # `d`: per-cell pattern only; the fold-wide level of the recon did not transfer to held-out (v1)
        lr = lr - np.median(lr, -1, keepdims=True)
    return np.clip(lr, -M.BCP_LOGCLIP, M.BCP_LOGCLIP).astype(np.float32)


def load_bc(dirs: str, cols: np.ndarray) -> np.ndarray:
    """`_bc`: comma-separated recon run dirs (each from --bc-collect on one TRAINING SSP of the same fold) -> delta
    (12, 3 bands, 3 BC_VARS, len(cols)) truth - sim, averaged over the dirs. Every requested cell must be present."""
    parts = []
    for d in dirs.split(","):
        files = sorted(Path(d).glob("bc_c*.npz"))
        if not files:
            raise FileNotFoundError(f"no bc_c*.npz in {d} (run eval --target <training ssp> --bc-collect first)")
        by_col = {}
        for f in files:
            z = np.load(f)
            for i, c in enumerate(z["cols"]):
                by_col[int(c)] = z["delta"][..., i]
        missing = [int(c) for c in cols if int(c) not in by_col]
        if missing:
            raise ValueError(f"{d}: {len(missing)} cells missing (first {missing[:5]}); collect on the same cell set")
        parts.append(np.stack([by_col[int(c)] for c in cols], -1))
    delta = np.mean(parts, 0).astype(np.float32)
    if not np.isfinite(delta).all() or np.abs(delta).max() > 30:
        raise ValueError(f"bc delta out of range (max |.| {np.abs(delta).max():.1f} K): unit mismatch?")
    return delta


def _sim_chunk(task: tuple[int, int]) -> dict:
    c0, c1 = task
    W, cfg = _W, _W["cfg"]
    t0 = time.time()
    sl = slice(c0, c1)
    sp = M.SimParams(cfg["experts"], cfg["pool"], cfg["gdyn"], b={e: a[:, :, sl] for e, a in W["b"].items()},
                     s2={e: a[:, :, sl] for e, a in W["s2"].items()}, theta=W["theta"][:, :, sl],
                     beta=W["beta"][:, :, sl], chol=W["chol"][:, sl],
                     fstat=None if W.get("fstat") is None else W["fstat"][:, sl],
                     het=None if W.get("het") is None else W["het"][:, sl],
                     mfeat=None if W.get("mfeat") is None else W["mfeat"][sl])
    cols = W["cols"][sl] if "cols" in W else np.arange(c0, c1)
    mk = [W["target"]] + (W["train"] if needs_train(cfg) else [])
    marg = make_marginal({k: np.ascontiguousarray(W["curves"][k][..., sl]) for k in dict.fromkeys(mk)}, cols, W["target"])
    R_ = cfg["n_real"]
    thr = {k: np.tile(a[:, sl], (1, R_)) for k, a in W["thr"].items()}
    rng = np.random.default_rng([cfg["seed"], 23, c0])
    dump = {"k": cfg["dump_daily"]} if cfg.get("dump_daily") else None
    bc_truth = None
    if cfg.get("bc_collect"):   # recon of a TRAINING SSP only (guarded in cmd_eval)
        bc_truth = {v: np.asarray(np.load(CACHE / f"daily_{W['target']}_{v}.npy", mmap_mode="r")[:, :, cols], np.float32)
                    for v in M.BC_VARS + (("pr",) if cfg.get("bc_collect_pr") else ())}
    acc, diag = M.simulate(sp, marg, W["target"], range(N_HIST, N_ALL), W["init"][..., sl],
                           W["gstd"][W["target"]][N_HIST:], R_, rng,
                           lambda f, p, yi: year_indices(f, p, 2015 + yi, thr),
                           occ=_slice_occ(W.get("occ"), sl), dump=dump,
                           tcpl=None if W.get("tcpl") is None else W["tcpl"][..., sl],
                           ty=None if W.get("ty") is None else W["ty"][..., sl],
                           ty_rng=np.random.default_rng([cfg["seed"], 29, c0]),
                           bc=None if W.get("bc") is None else (W["bc"][..., sl], cfg["bc_w"]), bc_truth=bc_truth,
                           bcz=None if W.get("bcz") is None else (W["bcz"][..., sl], cfg["bcz_w"]),
                           wt=None if W.get("wt") is None else (W["wt"][..., sl], cfg["wt_w"]),
                           bcp=None if W.get("bcp") is None else (W["bcp"][..., sl], cfg["bcp_w"]))
    if bc_truth is not None:
        bs, bt = diag.pop("bc_sim"), diag.pop("bc_truth")
        bcp = {}
        if "bcp_sim" in diag:   # pr bands: NaN-aware 86-y means (ratio of means taken at load)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bcp = {k: np.nanmean(diag.pop(k), 0).astype(np.float32) for k in ("bcp_sim", "bcp_truth")}
        np.savez(Path(W["out"]) / f"bc_c{c0:05d}.npz", cols=np.asarray(cols), delta=(bt - bs).mean(0).astype(np.float32),
                 sim=bs.mean(0).astype(np.float32), truth=bt.mean(0).astype(np.float32),
                 dy=(bt - bs).astype(np.float16), g=np.asarray(W["gstd"][W["target"]][N_HIST:], np.float32),
                 fz_delta=(diag.pop("fz_truth") - diag.pop("fz_sim")).mean(0).astype(np.float32), **bcp)
    if dump is not None:   # recon analysis: daily fields of the first K realizations, (Y, 365, K, c)
        np.savez(Path(W["out"]) / f"daily_dump_c{c0:05d}.npz", cols=np.asarray(cols),
                 **{v: np.stack(a) for v, a in dump.items() if v != "k"})
    return {"c0": c0, "c1": c1, "acc": acc, "diag": diag, "sec": time.time() - t0}


# ------------------------------------------------------------------ main
def lat_summary(s: dict) -> dict:
    out = {}
    for v, name in enumerate(M.VARS):
        n = s["n"][v] if np.ndim(s["n"]) else s["n"]
        mean = s["s1"][v] / n
        var = s["s2"][v] / n - mean ** 2
        n11 = s["n11"][v] if np.ndim(s["n11"]) else s["n11"]
        lag1 = (s["s11"][v] / n11 - mean ** 2) / var
        out[name] = {"mean": float(mean), "sd": float(np.sqrt(var)), "lag1": float(lag1)}
        if "s15" in s:
            n15 = s["n15"] if "n15" in s else n11
            out[name]["lag5"] = float((s["s15"][v] / (n15[v] if np.ndim(n15) else n15) - mean ** 2) / var)
        if "big" in s:
            out[name]["frac_abs_gt_1.96"] = float(s["big"][v] / n)
    return out


def phys_summary(d: dict) -> dict:
    return {"wetfrac": d["wet"] / d["days"], "p_wet_after_wet": d["ww"] / max(d["wprev"], 1.0),
            "tas_anom_lag1": d["txy"] / max(d["txx"], 1e-9), "tas_anom_lag5": d.get("txy5", np.nan) / max(d["txx"], 1e-9),
            "tas_annual_max_K": d.get("tas_ymax", np.nan) / max(d.get("n_series", 1.0), 1.0),
            "tas_annual_min_K": d.get("tas_ymin", np.nan) / max(d.get("n_series", 1.0), 1.0)} | spell_summary(d)


def _r4(x):
    return {k: round(v, 4) for k, v in x.items()} if isinstance(x, dict) else round(x, 4)


def spell_summary(d: dict) -> dict:
    """Dry / wet run lengths (within calendar years, pooled over cells and realizations) and the lag-1 correlation of
    log1p intensity over consecutive wet days."""
    if "dry_runs" not in d:
        return {}
    out = {}
    for k in ("dry", "wet"):
        h = np.asarray(d[f"{k}_runs"], np.float64)
        n = np.arange(len(h))
        cum = np.cumsum(h) / h.sum()
        surv = h[::-1].cumsum()[::-1]                                  # runs of length >= k
        out[f"{k}_run_mean"] = float((h * n).sum() / h.sum())
        out[f"{k}_run_p95"] = float(np.searchsorted(cum, 0.95))
        out[f"{k}_run_p99"] = float(np.searchsorted(cum, 0.99))
        out[f"{k}_run_hazard"] = {int(j): float(h[j] / max(surv[j], 1.0)) for j in (1, 2, 3, 5, 10, 20, 40)}
    m0, m1 = d["iw_s0"] / d["iw_n"], d["iw_s1"] / d["iw_n"]
    cov = d["iw_s01"] / d["iw_n"] - m0 * m1
    out["wet_intensity_lag1"] = float(cov / np.sqrt((d["iw_s00"] / d["iw_n"] - m0 ** 2) * (d["iw_s11"] / d["iw_n"] - m1 ** 2)))
    return out


def truth_phys(F: RT.Fold, key: str, cols: np.ndarray | None = None) -> dict:
    """ANALYSIS (training SSP only): the same persistence sums on the truth's daily fields."""
    if key not in F.train:
        raise AssertionError("leak guard: truth daily fields only for training SSPs")
    tas = np.load(F.cache / f"daily_{key}_tas.npy", mmap_mode="r")
    pr = np.load(F.cache / f"daily_{key}_pr.npy", mmap_mode="r")
    tot: dict[str, float] = {}
    cs = slice(0, F.n_cells) if cols is None else _cells(cols)
    for u in range(N_FUT):
        for k, x in M.phys_sums(np.asarray(tas[u][:, cs]), np.asarray(pr[u][:, cs])).items():
            tot[k] = tot.get(k, 0.0) + x
    return phys_summary(tot)


def deploy_thr(F: RT.Fold) -> tuple[dict[str, np.ndarray], dict]:
    """SUBMISSION: (365, C) 1961-1990 base-period thresholds per column of F.cache, from its own historical dailies
    (the same doy_percentile the LOSO thresholds use); cached next to the dailies. No truth exists for ssp245."""
    path = F.cache / "thr_cells.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}, {}
    g = {v: np.load(F.cache / f"daily_hist_{v}.npy", mmap_mode="r") for v in ("tasmax", "tasmin", "pr")}
    us = np.arange(1961 - 1850, 1991 - 1850)
    daily = {v: np.asarray(g[v][us], np.float64).reshape(len(us) * 365, -1) for v in g}
    year = np.repeat(us + 1850, 365)
    doy = np.tile(np.arange(1, 366), len(us))
    thr = {k: v.astype(np.float32) for k, v in base_thresholds(daily, year, doy).items()}
    np.savez(path, **thr)
    log(f"  deploy thresholds built from {F.cache}/daily_hist ({F.n_cells} cells)")
    return thr, {}


def cmd_eval(args: argparse.Namespace) -> None:
    t0 = time.time()
    RT.CAL364 = True
    RT.GMT_TARGET = "gsm"
    RT.GMT_TAG += "_gmtsm21"
    name = run_name(args)
    target = args.target or args.fold
    if args.target and (args.target == args.fold or args.target not in R.SSPS):
        raise ValueError("--target (analysis) must be one of the fold's TRAINING SSPs")
    if args.cell_stride > 1:   # ANALYSIS: every k-th land cell, scored by scripts/distemu_diag.py on those cells
        out = (Path("outputs/smoke_runs/mvx_diag") / name
               / f"{args.fold}{f'_on_{target}' if args.target else ''}_stride{args.cell_stride}")
    elif args.target:
        root = Path("outputs/smoke_runs/mvx_recon") if args.smoke else Path("outputs/tformer/analysis/mvx_recon")
        out = root / name / f"{args.fold}_on_{target}"
    else:
        out = (Path("outputs/smoke_runs/mvx") if args.smoke else Path("outputs/tformer/runs")) / name / args.fold
    deploy = args.fold == "ssp245"
    if deploy:   # SUBMISSION: one longitude phase of the full-res land set; indices only, no truth exists
        if args.target or args.cell_stride != 1 or args.arm != "reg":
            raise ValueError("--fold ssp245 supports the reg arm on all cells of one phase cache only")
        out = Path("outputs/mvx/submit") / name / args.cache.name
    out.mkdir(parents=True, exist_ok=True)
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, args.cache, args.full_cache, P, torch.device("cpu"), args.smoke)
    if target != args.fold and target not in F.train:
        raise AssertionError("target leak guard")
    keys = list(dict.fromkeys(F.train + [target]))
    curves, zl, marg_info = qsh_curves(F, keys, args.tvars)
    cols = None
    _REGION_ALL[:] = [np.asarray(F.region).copy()]   # pre-stride AR6 region per cache column (_pdx groups)
    if args.cell_stride > 1:
        cols = np.arange(0, F.n_cells, args.cell_stride)
        curves = {k: np.ascontiguousarray(c[..., cols]) for k, c in curves.items()}
        F.land_idx, F.region, F.n_cells = F.land_idx[cols], F.region[cols], len(cols)
    log(f"{name} {args.fold} -> {target}: {F.n_cells} cells, train {F.train} + hist, workers {args.workers}")
    rows = TD.train_rows(F.train)
    gv = np.array([F.ghat[k][u] for k, u in rows])
    gstd = {k: ((F.ghat[k] - gv.mean()) / gv.std()).astype(np.float64) for k in keys}
    thr, truth = deploy_thr(F) if deploy else RT.load_truth_thr(F)
    log(f"  marginals ready ({time.time() - t0:.0f}s)")
    cfg = {"experts": tuple(args.experts), "pool": args.pool, "gdyn": args.gdyn, "n0": args.n0, "dry": args.dry,
           "seed": args.seed, "n_real": args.n_real, "pool_samples": args.pool_samples, "marg": args.marg,
           "tvars": args.tvars, "occ": args.occ, "cdtr": args.cdtr, "qsn_k": args.qsn_k, "occ_year": args.occ_year,
           "occ_year_dry": args.occ_year_dry, "dump_daily": args.dump_daily, "bc_collect": args.bc_collect, "bc_w": bc_weights(args), "bcz_w": args.bcz_w, "wt": args.wt, "wt_w": args.wt_w, "bcp_w": args.bcp_w, "bc_collect_pr": args.bc_collect_pr,
           "tcpl": args.tcpl, "latent_cache": args.latent_cache,
           "occ_month": args.occ_month, "tcpl_min_only": args.tcpl_min_only, "ty": args.ty,
           "ty_max_only": args.ty_max_only, "ty_minmax": args.ty_minmax, "ty_djf_tas": args.ty_djf_tas, "flow": args.flow, "flow_white": args.flow_white, "cell_copula": args.cell_copula, "memflow": args.memflow, "memflow_int": args.memflow_int, "memflow_cell": args.memflow_cell, "memflow_lead": args.memflow_lead, "memflow_max": args.memflow_max, "het_scale": args.het_scale, "het_mean": args.het_mean, "flow_insample": args.flow_insample,
           "qsn_interp": args.qsn_interp, "ptl": args.ptl,
           "ptl_p0": args.ptl_p0, "pdx": args.pdx, "clt": args.clt,
           "marg_pr": args.marg_pr, "xq": args.xq}
    _W.update(cfg=cfg, train=F.train, curves=curves, zl=zl, gstd=gstd, cache=args.cache, ghat=F.ghat, fold=args.fold)
    if cols is not None:
        _W["cols"] = cols
    if args.arm in ("hseq", "oracle"):
        cfg["arm"] = args.arm
        _W.update(thr=thr, target=target)
        acc = {k: np.zeros((N_FUT, F.n_cells)) for k in INDEX_ORDER}
        diag_tot: dict = {}
        tasks_r = [(c0, min(c0 + SIM_CHUNK, F.n_cells)) for c0 in range(0, F.n_cells, SIM_CHUNK)]
        with mp.get_context("fork").Pool(args.workers) as wp:
            for i, res in enumerate(wp.imap_unordered(_replay_chunk, tasks_r)):
                for k in INDEX_ORDER:
                    acc[k][:, res["c0"]:res["c1"]] = res["acc"][k] / args.n_real
                for k, a in res["diag"].items():
                    diag_tot[k] = diag_tot.get(k, 0.0) + a
                log(f"  replay chunk {i + 1}/{len(tasks_r)} {res['sec']:.0f}s ({time.time() - t0:.0f}s)")
        _W.clear()
        land_pred = {k: a.astype(np.float32) for k, a in acc.items()}
        phys = phys_summary(diag_tot)
        log(f"  {args.arm} physical: {json.dumps({k: _r4(x) for k, x in phys.items()})}")
        info = {"pipeline": "mvx", "name": name, "arm": args.arm, "config": cfg, "n_real": args.n_real,
                "marginal": {"kind": args.marg, **marg_info}, "phys_sim": phys}
        if target != args.fold:
            info["recon"] = {"target": target, "phys_truth": truth_phys(F, target, cols)}
        if cols is not None:
            np.savez_compressed(out / "pred_land_subset.npz", idx=cols, **land_pred)
            (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
            log(f"  wrote {out}; score with scripts/distemu_diag.py --fold {target} "
                f"{'--ref none ' if target != args.fold else ''}{out}")
        elif target != args.fold:
            RT.score_and_save(types.SimpleNamespace(fold=target, land_idx=F.land_idx), out, land_pred, info, truth, t0)
        else:
            RT.score_and_save(F, out, land_pred, info, truth, t0)
        return

    # ---- fit: one task per region (largest first)
    regions = np.unique(F.region)
    tasks = sorted([(int(r), np.flatnonzero(F.region == r)) for r in regions], key=lambda x: -len(x[1]))
    n, E = F.n_cells, len(args.experts)
    b = {e: np.zeros((M.NS, M.NV, n, M.n_params(e, args.gdyn)), np.float32) for e in args.experts}
    s2 = {e: np.zeros((M.NS, M.NV, n), np.float32) for e in args.experts}
    theta, beta = np.zeros((M.NS, M.NV, n, E)), np.zeros((M.NS, M.NV, n, E))
    chol = np.zeros((M.NS, n, M.NV, M.NV), np.float32)
    init = np.zeros((M.INIT_DAYS, M.NV, n), np.float32)
    tcpl = np.zeros((M.NS, 2, n), np.float32) if args.tcpl else None
    ty = np.zeros((M.NS, 6, n), np.float32) if args.ty else None
    wtb_all = np.zeros((12, 3, n), np.float32) if args.wt else None
    occ_parts: dict = {}
    reg_res, lat_tot = [], {}
    flow_parts: list = []
    mem_parts: list = []
    het_all = np.zeros((M.NS, n, M.NV, 3), np.float32) if args.het_scale else None
    mfeat_all = np.full((n, 3), np.nan, np.float32) if args.memflow_cell else None
    fstat = np.zeros((M.NS, n, 2 * M.NV), np.float32) if args.flow_white else None
    with mp.get_context("fork").Pool(args.workers) as wp:
        # stage A per 256-cell sub-chunk (big regions spread over workers), stage B per region
        sub_tasks = sorted([(r, idx, s0) for r, idx in tasks for s0 in range(0, len(idx), SUB_FIT)],
                           key=lambda x: -min(SUB_FIT, len(x[1]) - x[2]))
        parts: dict[int, list] = {r: [] for r, _ in tasks}
        for j, p in enumerate(wp.imap_unordered(_fit_sub, sub_tasks)):
            parts[p["reg"]].append(p)
            if (j + 1) % max(1, len(sub_tasks) // 10) == 0:
                log(f"  fit stage A {j + 1}/{len(sub_tasks)} sub-chunks ({time.time() - t0:.0f}s)")
        fin = wp.imap_unordered(_fit_finish, [(r, idx, parts.pop(r)) for r, idx in tasks])
        for i, res in enumerate(fin):
            idx = res["idx"]
            for e in args.experts:
                b[e][:, :, idx], s2[e][:, :, idx] = res["b"][e], res["s2"][e]
            theta[:, :, idx] = res["theta"][:, :, None]
            beta[:, :, idx] = res["beta"][:, :, None]
            chol[:, idx] = res["chol"][:, None] if res.get("chol_cell") is None else res["chol_cell"]
            init[:, :, idx] = res["init"]
            if tcpl is not None:
                tcpl[:, :, idx] = res["rho"]
            if ty is not None:
                ty[:, :, idx] = res["ty"]
            if wtb_all is not None:
                wtb_all[:, :, idx] = res["wt"]
            if res["occ"] is not None:
                occ_parts[res["reg"]] = (idx, res["occ"])
            for k, a in res["lat"].items():
                lat_tot[k] = lat_tot.get(k, 0.0) + a
            if res.get("flow") is not None:
                flow_parts.append(res["flow"])
            if res.get("mem") is not None:
                mem_parts.append(res["mem"])
            if res.get("het") is not None:
                het_all[:, idx] = res["het"][:, None]
            if res.get("mfeat") is not None:
                mfeat_all[idx] = res["mfeat"]
            if res.get("fstat") is not None:
                fstat[:, idx] = res["fstat"]
            reg_res.append({k: res[k] for k in ("reg", "share", "pool_ll", "ll_heldout", "ll_clim", "theta", "beta",
                                                "n_samples")} | {"n_cells": len(idx)})
            log(f"  fit region {res['reg']} ({len(idx)} cells, {res['n_samples']} pool samples): latents "
                f"{res['sec_latent']:.0f}s total {res['sec']:.0f}s [{i + 1}/{len(tasks)}] ({time.time() - t0:.0f}s)")
    occ = _assemble_occ(args, occ_parts, n)
    if args.flow:   # `_fm`: train the conditional flow in its own process (GPU), then the workers use numpy weights
        fdir = out / "flow"
        fdir.mkdir(parents=True, exist_ok=True)
        x1 = np.concatenate([a for a, _ in flow_parts])
        cnd = np.concatenate([c for _, c in flow_parts])
        np.savez(fdir / "samples.npz", x1=x1, cond=cnd)
        log(f"  (fm) training flow on {len(x1)} pooled residual vectors x {cnd.shape[1]} conditioning features")
        r = subprocess.run([sys.executable, "-m", "climx.mvx_flow", "train", str(fdir / "samples.npz"),
                            str(fdir / "weights.npz"), "--epochs", str(args.flow_epochs), "--hidden",
                            str(args.flow_hidden)] + (["--no-cond"] if args.flow_no_cond else []), env=os.environ | {"PYTHONPATH": str(ROOT / "src")},
                           capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if "val" in line and ("epoch" not in line or line.split()[2] in ("0", str(args.flow_epochs - 1))):
                log("  " + line)
        if r.returncode != 0:
            raise RuntimeError(f"flow training failed:\n{r.stderr[-3000:]}")
        M.FLOW = M_FLOW.FlowSampler(str(fdir / "weights.npz"), n_steps=args.flow_steps, device=args.flow_device)  # fork-inherited; CUDA init lazily per worker
        M.FLOW_WHITE = args.flow_white
        M.FLOW_MM = args.flow_mm
        M.FLOW_RANK = args.flow_rank
        M.FLOW_ORTH = args.flow_orth
        M.FLOW_TEMPS_ONLY = args.flow_temps_only
    if args.memflow:   # `_mf`: train the memory flow in its own process (GPU); workers sample with lazy CUDA
        mdir = out / "memflow"
        mdir.mkdir(parents=True, exist_ok=True)
        w = np.concatenate([p[0] for p in mem_parts])
        if args.memflow_rain_only:   # `_mf<L>r`: window tokens = pr latent (+ wet flag with `i`) only
            w = np.ascontiguousarray(w[:, :, M.I_PR:])
        r = np.concatenate([p[1] for p in mem_parts])
        dd = np.concatenate([p[2] for p in mem_parts])
        xc = (M_MEMFLOW.doy_feats(dd) if args.memflow_no_xc   # `_mf<L>x`: no same-day temperature conditioning
              else np.concatenate([r[:, :M.I_PR], M_MEMFLOW.doy_feats(dd)], 1)).astype(np.float32)
        if args.memflow_cell or args.memflow_lead:   # `_mf<L>cf` / `l`: + cell features, tomorrow's wet flag (columns NV.. of r)
            xc = np.concatenate([xc, r[:, M.NV:]], 1).astype(np.float32)
        np.savez(mdir / "samples.npz", mem=w, y=r[:, M.I_PR], xc=xc)
        if args.memflow_cell:
            log("  (mf) cell features median (rho_ww, P(wet|wet), wet frac): "
                + " ".join(f"{x:.3f}" for x in np.median(mfeat_all[np.isfinite(mfeat_all[:, 0])], 0)))
        log(f"  (mf) training memory flow on {len(w)} pooling points, window {w.shape[1]} days")
        rr = subprocess.run([sys.executable, "-m", "climx.mvx_memflow", "train", str(mdir / "samples.npz"),
                             str(mdir / "weights.pt"), "--steps", str(args.memflow_steps), "--seed", str(args.seed)],
                            env=os.environ | {"PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
        for line in rr.stdout.splitlines():
            log("  " + line.strip())
        if rr.returncode != 0:
            raise RuntimeError(f"memory-flow training failed:\n{rr.stderr[-3000:]}")
        M.MEMFLOW = M_MEMFLOW.MemFlowSampler(str(mdir / "weights.pt"), device=args.flow_device)
        M.MEMFLOW_L = args.memflow
        M.MEMFLOW_MM = args.memflow_mm
        M.MEMFLOW_RANK = args.memflow_rank
        M.MEMFLOW_LEAD = args.memflow_lead
        if args.memflow_lead and not (args.memflow_int and args.occ):
            raise SystemExit("--memflow-lead needs --memflow-int and an occurrence chain (--occ)")
        if args.memflow_rank and (args.memflow_mm or not args.memflow_int):
            raise SystemExit("--memflow-rank needs --memflow-int and excludes --memflow-mm")
        if not 0.0 < args.memflow_w <= 1.0:
            raise ValueError(f"--memflow-w must be in (0, 1], got {args.memflow_w}")
        M.MEMFLOW_W = args.memflow_w
        M.MEMFLOW_CONS = args.memflow_cons
        M.MEMFLOW_I = args.memflow_int
        M.MEMFLOW_NOXC = args.memflow_no_xc
        M.MEMFLOW_RAIN = args.memflow_rain_only
    lat_train = lat_summary(lat_tot)
    log("  (a) training latents: " + "  ".join(f"{v}: mean {d['mean']:+.3f} sd {d['sd']:.3f} lag1 {d['lag1']:.3f}"
                                               for v, d in lat_train.items()))

    # ---- simulate: cell chunks
    for k in [k for k in curves if k != target and not needs_train(vars(args))]:
        del curves[k]
    _W.update(b=b, s2=s2, theta=theta, beta=beta, chol=chol, init=init, thr=thr, target=target, occ=occ, out=str(out),
              tcpl=tcpl, ty=ty, fstat=fstat, het=het_all, mfeat=mfeat_all, wt=wtb_all)
    if wtb_all is not None and args.wt_cold:   # `_wt<w>c`: cold season only (Oct-Mar NH / Apr-Sep SH by cell latitude)
        lat_all = np.load(Path(args.cache) / "cells.npz")["lat"]
        lat_c = np.asarray(lat_all[np.asarray(_W["cols"]) if _W.get("cols") is not None else slice(None)])
        cold_nh = np.isin(np.arange(12), [9, 10, 11, 0, 1, 2])
        mask = np.where(lat_c[None, :] >= 0, cold_nh[:, None], ~cold_nh[:, None])   # (12, C)
        wtb_all *= mask[:, None, :]
        _W["wt"] = wtb_all
    if wtb_all is not None:
        log("  (wt) wet-dry latent beta, median over cells, DJF / JJA per slot: "
            + " | ".join(f"slot{j} {np.median(wtb_all[[11, 0, 1], j].mean(0)):+.3f}/{np.median(wtb_all[[5, 6, 7], j].mean(0)):+.3f}"
                         for j in range(3)))
    if het_all is not None:
        log("  (hs) innovation-scale slope a by season (median over cells, tas/slot1/slot2): "
            + " | ".join(" ".join(f"{x:.3f}" for x in np.median(het_all[s_, :, :3, 0], 0)) for s_ in range(M.NS)))
        if args.het_mean:
            log("  (hsm) odd mean term b by season (median over cells, tas/slot1/slot2): "
                + " | ".join(" ".join(f"{x:+.3f}" for x in np.median(het_all[s_, :, :3, 2], 0)) for s_ in range(M.NS)))
    if ty is not None:
        log("  (ty) block effect sd slot0 by season (median over cells): "
            + " ".join(f"{x:.3f}" for x in np.median(ty[:, 0], -1)) + f" | slot1/2 {np.median(ty[:, 1:3]):.3f}"
            + f" | corr(1,0) {np.median(ty[:, 3]):.2f} corr(2,0) {np.median(ty[:, 4]):.2f}"
            + f" | chain rho median {np.median(ty[0, 5]):.2f}")
    if cols is not None:
        _W["cols"] = cols
    if args.bcz:
        _W["bcz"] = load_bcz(args.bcz, np.asarray(cols if cols is not None else np.arange(n)))
        log(f"  (bcz) freezing-share delta truth-sim from {args.bcz}, weight {args.bcz_w}: median over cells, DJF "
            + " | ".join(f"{v} {np.median(_W['bcz'][[11, 0, 1], j].mean(0)):+.4f}" for j, v in enumerate(M.FZ_VARS)))
    if args.bcp:
        _W["bcp"] = load_bcp(args.bcp, np.asarray(cols if cols is not None else np.arange(n)), args.bcp_annual,
                             args.bcp_demean)
        log(f"  (bcp) wet-day amount log(truth/sim) from {args.bcp}, weight {args.bcp_w}: median over cells, "
            f"annual mean band {np.median(_W['bcp'][:, 0].mean(0)):+.3f}, wettest-10 % {np.median(_W['bcp'][:, 1].mean(0)):+.3f}")
    if args.bc:
        cc = np.asarray(cols if cols is not None else np.arange(n))
        _W["bc"] = load_bc_gfit(args.bc, cc) if args.bc_gfit else load_bc(args.bc, cc)
        if args.bc_w_tasmax_lo is not None:   # `txl<v>`: scale only the tasmax coldest-10 % band (icing days)
            _W["bc"][..., 0, M.BC_VARS.index("tasmax"), :] *= args.bc_w_tasmax_lo
        d0 = _W["bc"] if not args.bc_gfit else _W["bc"][0] + _W["bc"][1] * float(np.mean(gstd[target][N_HIST:]))
        log(f"  (bc{'-gfit' if args.bc_gfit else ''}) delta truth-sim from {args.bc}, weight {bc_weights(args)}: "
            "median over cells, month-mean (at the target's mean Ghat) "
            + " | ".join(f"{v} lo/mid/hi " + " ".join(f"{x:+.2f}" for x in np.median(d0[:, :, j].mean(0), -1))
                         for j, v in enumerate(M.BC_VARS)))
        if args.bc_gfit:
            log("  (bc-gfit) slope per sd of Ghat, median over cells, DJF tasmax lo/mid/hi: "
                + " ".join(f"{x:+.3f}" for x in np.median(_W["bc"][1][[11, 0, 1], :, 1].mean(0), -1)))
    acc = {k: np.zeros((N_FUT, n)) for k in INDEX_ORDER}
    diag_tot: dict = {}
    sim_tasks = [(c0, min(c0 + SIM_CHUNK, n)) for c0 in range(0, n, SIM_CHUNK)]
    t_sim = time.time()
    with mp.get_context("fork").Pool(args.workers) as wp:
        for i, res in enumerate(wp.imap_unordered(_sim_chunk, sim_tasks)):
            for k in INDEX_ORDER:
                acc[k][:, res["c0"]:res["c1"]] = res["acc"][k] / args.n_real
            for k, a in res["diag"].items():
                diag_tot[k] = diag_tot.get(k, 0.0) + a
            el = time.time() - t_sim
            log(f"  sim chunk {i + 1}/{len(sim_tasks)} ({res['c1'] - res['c0']} cells) {res['sec']:.0f}s "
                f"({time.time() - t0:.0f}s, eta {el / (i + 1) * (len(sim_tasks) - i - 1):.0f}s)")
    _W.clear()
    land_pred = {k: a.astype(np.float32) for k, a in acc.items()}
    lat_sim = lat_summary({"n": diag_tot["lat_n"], "s1": diag_tot["lat_s1"], "s2": diag_tot["lat_s2"],
                           "s11": diag_tot["lat_s11"], "n11": diag_tot["lat_n11"], "s15": diag_tot["lat_s15"],
                           "n15": diag_tot["lat_n15"]})
    phys_sim = phys_summary(diag_tot)

    # ---- what each view contributes (unweighted mean over regions, as the metric weights regions)
    def rmean(f) -> list[float]:
        return np.mean([f(r) for r in reg_res], axis=0).tolist()
    contrib = {}
    for vi, v in enumerate(M.VARS):
        contrib[v] = {
            "pool_share" if args.pool == "llp" else "pool_pi": dict(zip(args.experts, rmean(lambda r: r["share"][:, vi].mean(0)))),
            "pool_w_raw": dict(zip(args.experts, rmean(lambda r: np.exp(r["theta"][:, vi]).mean(0)))),
            "ll_heldout_nats": dict(zip(args.experts, [float(np.mean([r["ll_heldout"][e][vi] for r in reg_res]))
                                                       for e in args.experts])),
            "ll_clim_N01_nats": float(np.mean([r["ll_clim"][vi] for r in reg_res])),
            "ll_pool_sample_nats": float(np.mean([r["pool_ll"][:, vi].mean() for r in reg_res])),
        }
        if args.gdyn:
            contrib[v]["pool_beta"] = dict(zip(args.experts, rmean(lambda r: r["beta"][:, vi].mean(0))))
    info = {"pipeline": "mvx", "name": name, "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "marginal": {"kind": args.marg, **marg_info, "gmt": "Ghat two-box fitted to 21-y GMT (gmtsm21)"},
            "n_real": args.n_real, "contrib": contrib, "latent_train": lat_train, "latent_sim": lat_sim,
            "phys_sim": phys_sim, "n_regions": len(reg_res),
            "notes": "pool_share = mean share of pooled precision (llp) or mixture prob (lin); ll_heldout = expert "
                     "log-lik per target day, cross-fitted over decade parity on TRAINING years; ll_pool_sample = "
                     "pooled log-lik on the pooling sample (weights fitted there, <= 2E parameters)"}
    (out / f"mvx_regions_{args.fold}.json").write_text(json.dumps(
        [{k: (v.tolist() if isinstance(v, np.ndarray) else {e: x.tolist() for e, x in v.items()} if isinstance(v, dict)
              else v) for k, v in r.items()} for r in reg_res], default=float))
    for v, d in contrib.items():
        log(f"  {v}: share " + " ".join(f"{e}:{x:.3f}" for e, x in d[next(iter(d))].items())
            + " | ll_heldout " + " ".join(f"{e}:{x:.4f}" for e, x in d["ll_heldout_nats"].items())
            + f" clim {d['ll_clim_N01_nats']:.4f} pool {d['ll_pool_sample_nats']:.4f}")
    log("  sim latents: " + "  ".join(f"{v}: mean {d['mean']:+.3f} sd {d['sd']:.3f} lag1 {d['lag1']:.3f}"
                                      for v, d in lat_sim.items()))
    log(f"  sim physical: {json.dumps({k: _r4(x) for k, x in phys_sim.items()})}")
    if target != args.fold:   # ANALYSIS: in-sample reconstruction of a training SSP
        tp = truth_phys(F, target, cols)
        txe, txt = land_pred["TXx"], truth[target]["TXx"][:, F.land_idx]
        clim = txe.mean(0) - txt.mean(0)
        info["recon"] = {"target": target, "phys_truth": tp,
                         "TXx_clim_bias_K": float(clim.mean()), "TXx_clim_rmse_K": float(np.sqrt((clim ** 2).mean())),
                         "TXx_trend_corr": float(np.corrcoef(txe.mean(1), txt.mean(1))[0, 1]),
                         "TXx_minus_annual_max_tas_K": {"sim": float(txe.mean() - phys_sim["tas_annual_max_K"]),
                                                       "truth": float(txt.mean() - tp["tas_annual_max_K"])}}
        log(f"  RECON {target} truth physical: {json.dumps({k: _r4(x) for k, x in tp.items()})}; TXx clim bias "
            f"{info['recon']['TXx_clim_bias_K']:+.3f} K rmse {info['recon']['TXx_clim_rmse_K']:.3f} K")
        if cols is None:
            RT.score_and_save(types.SimpleNamespace(fold=target, land_idx=F.land_idx), out, land_pred, info, truth, t0)
            return
    if cols is not None:
        np.savez_compressed(out / "pred_land_subset.npz", idx=cols, **land_pred)
        (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
        log(f"  wrote {out} ({len(cols)} cells); score with scripts/distemu_diag.py --fold "
            f"{target} {'--ref none ' if target != args.fold else ''}{out}")
        return
    if deploy:
        z = np.load(args.cache / "cells.npz")
        np.savez_compressed(out / "pred_ssp245.npz", i_lat=z["i_lat"], j_lon=z["j_lon"], **land_pred)
        (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
        log(f"  wrote {out}/pred_ssp245.npz ({F.n_cells} cells, {time.time() - t0:.0f}s); assemble with "
            f"scripts/mvx_submit.py")
        return
    RT.score_and_save(F, out, land_pred, info, truth, t0)


# ------------------------------------------------------------------ cloud arms (cld, hyb): layer 4 on the full grid
def cloud_vars(args: argparse.Namespace) -> tuple[str, ...]:
    """Cloud stand-in variables in latent-slot order: (tas, up, dn, pr), or (tas, tasmax, tasmin, pr) under _txd."""
    return ("tas", "tasmax", "tasmin", "pr") if args.tvars == "direct" else M.VARS


def cloud_stage(args: argparse.Namespace, F: RT.Fold, want_cl: bool) -> dict:
    """Fit (or load the per-fold cache of) the cloud on the stand-in scores of the TRAINING series (hist + the two
    training SSPs, every `cloud_stride`-th year, hist always ending at 2014); per variable, the cloud's forecasts at the
    land cells (hyb pooling), its residual copula per AR6 region x season, and the 31 Dec 2014 initial map."""
    t0 = time.time()
    cvars = cloud_vars(args)
    cells = np.load(args.cache_grid / "cells.npz")
    region_grid, land_all = cells["region"].astype(np.int64), cells["land_pos"]
    n_land = len(F.land_idx) if getattr(F, "land_idx_all", None) is None else len(F.land_idx_all)
    if not np.array_equal(land_all[:n_land], F.land_idx if getattr(F, "land_idx_all", None) is None else F.land_idx_all):
        raise AssertionError("full-grid cache land_pos != land cache land_idx")
    order = ["hist"] + F.train
    st = args.cloud_stride
    yrs = {"hist": np.arange(N_HIST - 1, -1, -st)[::-1], F.train[0]: np.arange(0, N_FUT, st),
           F.train[1]: np.arange(0, N_FUT, st)}
    tag = f"{F.fold}_{args.window}{'_pure' if args.no_local else ''}_cy{st}" + ("_txd" if args.tvars == "direct" else "")
    path = CLOUD_DIR / f"cloud_params_{tag}.npz"
    if not path.exists():
        scores, smeta = MC.anomaly_scores(args.cache_grid, yrs, order, cvars)
        cfg = MC.CloudConfig(window=args.window, workers=args.workers, local_term=not args.no_local)
        params = MC.fit({v: [scores[v][k] for k in order] for v in cvars}, region_grid, cfg,
                        meta=smeta | {"fold": F.fold, "cloud_stride": st})
        del scores
        CLOUD_DIR.mkdir(parents=True, exist_ok=True)
        params.save(path)
        log(f"  cloud fitted on {sum(len(y) for y in yrs.values())} training years, cached {path} ({time.time() - t0:.0f}s)")
    params = MC.CloudParams.load(path)
    n_reg = int(region_grid.max()) + 1
    sums, counts = np.zeros((M.NS, n_reg, M.NV, M.NV)), np.zeros((M.NS, n_reg))
    dsub = np.arange(1, 365, 5)
    reg_land = region_grid[land_all]
    res: dict[str, list[np.ndarray]] = {}
    mucl: dict[str, np.ndarray] = {}
    X0 = np.zeros((M.NV, MC.N_CELLS), np.float32)
    if tuple(params.vars) != cvars:
        raise AssertionError(f"cached cloud vars {params.vars} != {cvars}")
    sub = F.land_idx if getattr(F, "land_idx_all", None) is not None else None   # --cell-stride subset
    for vi, v in enumerate(cvars):
        sc, _ = MC.anomaly_scores(args.cache_grid, yrs, order, (v,))
        X0[vi] = sc[v]["hist"][-1, 364]
        fc = [MG.cl_forecasts(sc[v][k], params, v, land_all) for k in order]   # (Y_k, 365, C_all)
        w = params.window_of_doy[dsub - 1]
        sig = params.sigma[v][w][:, land_all]                                  # (n_d, C_all)
        res[v] = [((sc[v][k][:, dsub][..., land_all] - f[:, dsub]) / np.maximum(sig, 1e-6)[None]).reshape(-1, len(land_all))
                  for k, f in zip(order, fc)]
        if want_cl:
            mucl[v] = (np.concatenate(fc)[..., :F.n_cells] if sub is None
                       else np.concatenate(fc)[..., F.cols]).astype(np.float16)
        del sc, fc
        log(f"  cloud {v}: forecasts + residuals ({time.time() - t0:.0f}s)")
    dd = np.concatenate([np.tile(dsub, len(yrs[k])) for k in order])
    MG.residual_corr_sums({v: np.concatenate(r) for v, r in res.items()}, dd, reg_land, sums, counts)
    chol_reg = MG.chol_from_sums(sums, counts)                                  # (NS, n_reg, NV, NV)
    chol = np.broadcast_to(np.eye(M.NV, dtype=np.float32), (M.NS, MC.N_CELLS, M.NV, M.NV)).copy()
    chol[:, land_all] = chol_reg[:, reg_land]
    # (series, year index u) -> row of mucl: hist rows first, then train[0] SSP years, then train[1]
    off, row = 0, {}
    for k in order:
        for j, y in enumerate(yrs[k]):
            row[(k, int(y) + (0 if k == "hist" else N_HIST))] = off + j
        off += len(yrs[k])
    ymask = np.zeros(N_ALL, bool)
    ymask[yrs["hist"]] = True
    ymask[N_HIST + yrs[F.train[0]]] = True
    return {"params": params, "path": str(path), "X0": X0, "chol": chol.astype(np.float32), "mucl": mucl, "row": row,
            "ymask": ymask, "years": {k: len(v) for k, v in yrs.items()}}


def _sim_grid(task: tuple[int, int]) -> dict:
    r0, r1 = task
    W, cfg = _W, _W["cfg"]
    t0 = time.time()
    Rb = r1 - r0
    if cfg.get("marg", "qsh") == "qsh" and cfg.get("tvars", "dtr") == "dtr":
        marg = M.QShiftMarginal({W["target"]: W["curves"][W["target"]]}, W["zl"])
    else:   # qse / qsn(k) [+ txd]: needs the run cells' columns in the land cache
        _W.setdefault("cache", Path(cfg["cache"]))
        mk = [W["target"]] + (W["train"] if needs_train(cfg) else [])
        if "cols" not in W:
            raise NotImplementedError("qse-family marginals in the cloud arms need --cell-stride (cell-chunked mapping "
                                      "of the full grid is not implemented)")
        marg = make_marginal({k: W["curves"][k] for k in dict.fromkeys(mk)}, W["cols"], W["target"])
    thr = {k: np.tile(a, (1, Rb)) for k, a in W["thr"].items()}
    rng = np.random.default_rng([cfg["seed"], 31, r0])
    sp = None
    if cfg["arm"] == "hyb":
        sp = M.SimParams(cfg["experts"], "llp", cfg["gdyn"], b=W["b"], s2=W["s2"], theta=W["theta"], beta=W["beta"],
                         chol=np.zeros(0))
    acc, diag = MG.simulate_grid(cfg["arm"], W["params"], W["pos"], marg, W["target"], range(N_HIST, N_ALL), W["X0"],
                                 W["chol"], Rb, rng, lambda f, p, yi: year_indices(f, p, 2015 + yi, thr), sp=sp,
                                 init=W.get("init"), g_years=W["gstd"][W["target"]][N_HIST:], occ=W.get("occ"),
                                 tcpl=W.get("tcpl"), cl_bias=W.get("cl_bias"))
    return {"acc": acc, "diag": diag, "sec": time.time() - t0, "r": (r0, r1)}


def cmd_eval_cloud(args: argparse.Namespace) -> None:
    t0 = time.time()
    RT.CAL364 = True
    RT.GMT_TARGET = "gsm"
    RT.GMT_TAG += "_gmtsm21"
    name = run_name(args)
    target = args.target or args.fold
    if args.target and (args.target == args.fold or args.target not in R.SSPS):
        raise ValueError("--target (analysis) must be one of the fold's TRAINING SSPs")
    if args.target:
        root = Path("outputs/smoke_runs/mvx_recon") if args.smoke else Path("outputs/tformer/analysis/mvx_recon")
        out = root / name / f"{args.fold}_on_{target}"
    else:
        out = (Path("outputs/smoke_runs/mvx") if args.smoke else Path("outputs/tformer/runs")) / name / args.fold
    out.mkdir(parents=True, exist_ok=True)
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, args.cache, args.full_cache, P, torch.device("cpu"), args.smoke)
    if target != args.fold and target not in F.train:
        raise AssertionError("target leak guard")
    hyb = args.arm == "hyb"
    keys = list(dict.fromkeys((F.train if hyb or needs_train(vars(args)) else []) + [target]))
    curves, zl, marg_info = qsh_curves(F, keys, args.tvars)     # on the full land set (qshift fit uses all cells)
    cols = None
    F.land_idx_all = None
    _REGION_ALL[:] = [np.asarray(F.region).copy()]   # pre-stride AR6 region per cache column (_pdx groups)
    if args.cell_stride > 1:   # ANALYSIS: cloud on the full grid, experts / mapping / scoring on every k-th land cell
        cols = np.arange(0, F.n_cells, args.cell_stride)
        F.land_idx_all = F.land_idx
        F.land_idx, F.region, F.n_cells, F.cols = F.land_idx[cols], F.region[cols], len(cols), cols
        out = Path("outputs/smoke_runs/mvx_diag") / name / f"{args.fold}{f'_on_{target}' if args.target else ''}_stride{args.cell_stride}"
        out.mkdir(parents=True, exist_ok=True)
    log(f"{name} {args.fold} -> {target}: {F.n_cells} pooled/mapped cells on the full grid, train {F.train} + hist, "
        f"workers {args.workers}, realization batch {args.real_batch}")
    CS = cloud_stage(args, F, want_cl=hyb)
    params = CS["params"]
    if cols is not None:
        curves = {k: np.ascontiguousarray(c[..., cols]) for k, c in curves.items()}
    rows = TD.train_rows(F.train)
    gv = np.array([F.ghat[k][u] for k, u in rows])
    gstd = {k: ((F.ghat[k] - gv.mean()) / gv.std()).astype(np.float64) for k in dict.fromkeys(F.train + [target])}
    thr, truth = RT.load_truth_thr(F)
    n = F.n_cells
    pos = F.land_idx
    experts = tuple(args.experts)
    cfg = {"arm": args.arm, "experts": experts, "pool": args.pool, "gdyn": args.gdyn, "n0": args.n0, "dry": args.dry,
           "seed": args.seed, "n_real": args.n_real, "pool_samples": args.pool_samples, "window": args.window,
           "local_term": not args.no_local, "cloud_stride": args.cloud_stride, "marg": args.marg, "tvars": args.tvars,
           "occ": args.occ, "cdtr": False, "qsn_k": args.qsn_k, "cache": str(args.cache), "occ_year": args.occ_year,
           "occ_year_dry": args.occ_year_dry, "dump_daily": args.dump_daily, "bc_collect": args.bc_collect, "bc_w": bc_weights(args), "bcz_w": args.bcz_w, "wt": args.wt, "wt_w": args.wt_w, "bcp_w": args.bcp_w, "bc_collect_pr": args.bc_collect_pr,
           "tcpl": args.tcpl, "latent_cache": args.latent_cache,
           "occ_month": args.occ_month, "tcpl_min_only": args.tcpl_min_only, "ty": args.ty,
           "ty_max_only": args.ty_max_only, "ty_minmax": args.ty_minmax, "ty_djf_tas": args.ty_djf_tas, "flow": args.flow, "flow_white": args.flow_white, "cell_copula": args.cell_copula, "memflow": args.memflow, "memflow_int": args.memflow_int, "memflow_cell": args.memflow_cell, "memflow_lead": args.memflow_lead, "memflow_max": args.memflow_max, "het_scale": args.het_scale, "het_mean": args.het_mean, "flow_insample": args.flow_insample,
           "qsn_interp": args.qsn_interp, "ptl": args.ptl,
           "ptl_p0": args.ptl_p0, "pdx": args.pdx, "clt": args.clt,
           "marg_pr": args.marg_pr, "xq": args.xq}
    chol = CS["chol"]
    info_extra: dict = {}
    lat_train = None
    init = None
    W_sim: dict = {}
    if hyb:
        _W.update(cfg=cfg, train=F.train, curves=curves, zl=zl, gstd=gstd, cache=args.cache, fold=args.fold,
                  cl_year_mask=CS["ymask"],
                  ghat=F.ghat)
        if cols is not None:
            _W["cols"] = cols
        occ_parts: dict = {}
        regions = np.unique(F.region)
        tasks = sorted([(int(r), np.flatnonzero(F.region == r)) for r in regions], key=lambda x: -len(x[1]))
        E = len(experts)
        b = {e: np.zeros((M.NS, M.NV, n, M.n_params(e, args.gdyn)), np.float32) for e in experts}
        s2 = {e: np.zeros((M.NS, M.NV, n), np.float32) for e in experts}
        theta, beta = np.zeros((M.NS, M.NV, n, E + 1)), np.zeros((M.NS, M.NV, n, E + 1))
        init = np.zeros((M.INIT_DAYS, M.NV, n), np.float32)
        reg_res, lat_tot = [], {}
        wod = params.window_of_doy
        tcpl = np.zeros((M.NS, 2, n), np.float32) if args.tcpl else None
        cl_bias = np.zeros((M.NS, M.NV, n)) if args.cla else None
        cl_raw_mean = np.zeros((M.NS, M.NV, n)) if args.cla else None
        with mp.get_context("fork").Pool(args.workers) as wp:
            for i, res in enumerate(wp.imap_unordered(_fit_region, tasks)):
                idx, S = res["idx"], res["smp"]
                for e in experts:
                    b[e][:, :, idx], s2[e][:, :, idx] = res["b"][e], res["s2"][e]
                init[:, :, idx] = res["init"]
                if res["occ"] is not None:
                    occ_parts[res["reg"]] = (idx, res["occ"])
                for k, a in res["lat"].items():
                    lat_tot[k] = lat_tot.get(k, 0.0) + a
                rr = np.array([CS["row"][("hist" if u < N_HIST else F.train[sr], int(u))]
                               for u, sr in zip(S["u"], S["series"])])
                th_r, be_r = np.zeros((M.NS, M.NV, E + 1)), np.zeros((M.NS, M.NV, E + 1))
                share, pool_ll, ll_cl = np.zeros((M.NS, M.NV, E + 1)), np.zeros((M.NS, M.NV)), np.zeros(M.NV)
                ch = np.zeros((M.NS, M.NV, M.NV))
                loc = np.searchsorted(idx, S["cell"])                         # region-local cell of each sample
                if tcpl is not None:
                    tcpl[:, :, idx] = res["rho"]
                for s in range(M.NS):
                    m = S["season"] == s
                    g = S["g"][m].astype(np.float64) if args.gdyn else np.zeros(int(m.sum()))
                    resid = np.empty((int(m.sum()), M.NV))
                    MCL = np.stack([CS["mucl"][cloud_vars(args)[v]][rr[m], S["d"][m], S["cell"][m]].astype(np.float64)
                                    for v in range(M.NV)], 1)                 # (m, NV) cloud means, raw slots
                    SCL = np.stack([params.sigma[cloud_vars(args)[v]][wod[S["d"][m] - 1], pos[S["cell"][m]]]
                                    .astype(np.float64) ** 2 for v in range(M.NV)], 1)
                    if tcpl is not None:   # cloud forecast of the coupled residual slots (error cov ignored)
                        rs = res["rho"][s][:, loc[m]].T.astype(np.float64)    # (m, 2)
                        MCL[:, 1:3] = (MCL[:, 1:3] - rs * MCL[:, :1]) / np.sqrt(1 - rs ** 2)
                        SCL[:, 1:3] = (SCL[:, 1:3] + rs ** 2 * SCL[:, :1]) / (1 - rs ** 2)
                    if cl_bias is not None:   # `_cla`: per cell x season mean cloud error on the pooling samples
                        cnt = np.bincount(loc[m], minlength=len(idx))
                        for v in range(M.NV):
                            bsum = np.bincount(loc[m], MCL[:, v] - S["y"][m][:, v], minlength=len(idx))
                            cl_bias[s, v, idx] = np.where(cnt > 0, bsum / np.maximum(cnt, 1), 0.0)
                            cl_raw_mean[s, v, idx] = np.where(cnt > 0, np.bincount(loc[m], MCL[:, v], minlength=len(idx))
                                                              / np.maximum(cnt, 1), 0.0)
                        MCL = MCL - cl_bias[s][:, idx[loc[m]]].T
                    for v in range(M.NV):
                        mcl, scl = MCL[:, v], SCL[:, v]
                        mu = np.c_[S["mu"][m][:, v], mcl]
                        sv = np.c_[S["s2"][m][:, v], np.maximum(scl, MG.CL_VAR_FLOOR)]
                        y = S["y"][m][:, v].astype(np.float64)
                        ll_cl[v] += float((-0.5 * np.log(2 * np.pi * sv[:, -1]) - 0.5 * (y - mcl) ** 2 / sv[:, -1]).sum())
                        if args.clt and v == M.I_PR:   # `_clt`: pr pooled from the per-cell experts only (cl weight 0)
                            th, be, nll = M.fit_pool(mu[:, :-1], sv[:, :-1], y, g, "llp", args.gdyn)
                            th, be = np.r_[th, -np.inf], np.r_[be, 0.0]
                        else:
                            th, be, nll = M.fit_pool(mu, sv, y, g, "llp", args.gdyn)
                            if args.cl_wmult != 1.0:   # `_clw<x>`: scale the cloud's fitted pooling weight
                                # llp precisions a_k = exp(th_k + be_k g) / s2_k are not normalized: lowering the
                                # cloud's alone also lowers the pooled precision (wider pooled variance). `_clwn`
                                # shifts every log-weight back so the mean pooled precision is unchanged.
                                a0 = (np.exp(th[None] + be[None] * g[:, None]) / sv).sum(1).mean()
                                th = th.copy()
                                th[-1] += np.log(args.cl_wmult)
                                if args.cl_wnorm:
                                    a1 = (np.exp(th[None] + be[None] * g[:, None]) / sv).sum(1).mean()
                                    th = th + np.log(a0 / a1)
                        th_r[s, v], be_r[s, v], pool_ll[s, v] = th, be, -nll
                        a = np.exp(th[None] + be[None] * g[:, None]) / sv
                        share[s, v] = (a / a.sum(1, keepdims=True)).mean(0)
                        pm, pv = M.pooled_moments(th, be, mu, sv, g, "llp")
                        resid[:, v] = (y - pm) / np.sqrt(pv)
                    ch[s] = M.nearest_corr_chol(np.corrcoef(resid.T))
                theta[:, :, idx], beta[:, :, idx] = th_r[:, :, None], be_r[:, :, None]
                chol[:, pos[idx]] = ch[:, None]
                reg_res.append({"reg": res["reg"], "n_cells": len(idx), "share": share, "pool_ll": pool_ll,
                                "theta": th_r, "beta": be_r, "ll_heldout": res["ll_heldout"], "ll_clim": res["ll_clim"],
                                "ll_cl_sample": ll_cl / len(S["y"]), "n_samples": res["n_samples"]})
                log(f"  fit region {res['reg']} ({len(idx)} cells, {res['n_samples']} pool samples): "
                    f"latents {res['sec_latent']:.0f}s total {res['sec']:.0f}s [{i + 1}/{len(tasks)}] ({time.time() - t0:.0f}s)")
        lat_train = lat_summary(lat_tot)
        ex = list(experts) + ["cl"]
        contrib = {}
        for vi, v in enumerate(M.VARS):
            contrib[v] = {
                "pool_share": dict(zip(ex, np.mean([r["share"][:, vi].mean(0) for r in reg_res], 0).tolist())),
                "pool_w_raw": dict(zip(ex, np.mean([np.exp(r["theta"][:, vi]).mean(0) for r in reg_res], 0).tolist())),
                "ll_heldout_nats": {e: float(np.mean([r["ll_heldout"][e][vi] for r in reg_res])) for e in experts}
                | {"cl": float(np.mean([r["ll_cl_sample"][vi] for r in reg_res]))},
                "ll_clim_N01_nats": float(np.mean([r["ll_clim"][vi] for r in reg_res])),
                "ll_pool_sample_nats": float(np.mean([r["pool_ll"][:, vi].mean() for r in reg_res]))}
        info_extra["contrib"] = contrib
        (out / f"mvx_regions_{args.fold}.json").write_text(json.dumps(
            [{k: (v.tolist() if isinstance(v, np.ndarray) else {e: x.tolist() for e, x in v.items()} if isinstance(v, dict)
                  else v) for k, v in r.items()} for r in reg_res], default=float))
        for v, d in contrib.items():
            log(f"  {v}: share " + " ".join(f"{e}:{x:.3f}" for e, x in d["pool_share"].items())
                + " | ll " + " ".join(f"{e}:{x:.4f}" for e, x in d["ll_heldout_nats"].items())
                + f" clim {d['ll_clim_N01_nats']:.4f} pool {d['ll_pool_sample_nats']:.4f}")
        W_sim = {"b": b, "s2": s2, "theta": theta, "beta": beta, "init": init, "occ": _assemble_occ(args, occ_parts, n),
                 "tcpl": tcpl, "cl_bias": None if cl_bias is None else cl_bias.astype(np.float32)}
        if cl_bias is not None:
            np.savez(out / "cl_bias.npz", bias=cl_bias, raw_mean=cl_raw_mean, cols=np.asarray(cols if cols is not None
                                                                                            else np.arange(n)))
            for vi, v in enumerate(M.VARS):
                log(f"  (cla) {v}: cloud mean error per cell x season: median {np.median(cl_bias[:, vi]):+.3f} "
                    f"sd over cells {np.median(cl_bias[:, vi].std(-1)):.3f} | raw cloud mean sd {np.median(cl_raw_mean[:, vi].std(-1)):.3f}")
        if args.fit_only:
            log("  --fit-only: stopping after the fit")
            return
        _W.clear()
    CS["mucl"].clear()
    for k in [k for k in curves if k != target and not needs_train(vars(args))]:
        del curves[k]
    if cols is not None:
        W_sim["cols"] = cols
    W_sim |= {"train": F.train, "ghat": F.ghat}

    # ---- simulate: realization batches over the whole grid
    _W.update(cfg=cfg, params=params, pos=pos, curves=curves, zl=zl, target=target, X0=CS["X0"], chol=chol,
              thr=thr, gstd=gstd, **W_sim)
    acc = {k: np.zeros((N_FUT, n)) for k in INDEX_ORDER}
    diag_tot: dict = {}
    tasks_s = [(r0, min(r0 + args.real_batch, args.n_real)) for r0 in range(0, args.n_real, args.real_batch)]
    t_sim = time.time()
    with mp.get_context("fork").Pool(args.workers) as wp:
        for i, res in enumerate(wp.imap_unordered(_sim_grid, tasks_s)):
            for k in INDEX_ORDER:
                acc[k] += res["acc"][k]
            for k, a in res["diag"].items():
                diag_tot[k] = diag_tot.get(k, 0.0) + a
            el = time.time() - t_sim
            log(f"  sim batch {i + 1}/{len(tasks_s)} (realizations {res['r'][0]}-{res['r'][1] - 1}) {res['sec']:.0f}s "
                f"({time.time() - t0:.0f}s, eta {el / (i + 1) * (len(tasks_s) - i - 1):.0f}s)")
    _W.clear()
    land_pred = {k: (a / args.n_real).astype(np.float32) for k, a in acc.items()}
    lat_sim = lat_summary({"n": diag_tot["lat_n"], "s1": diag_tot["lat_s1"], "s2": diag_tot["lat_s2"],
                           "s11": diag_tot["lat_s11"], "n11": diag_tot["lat_n11"], "s15": diag_tot["lat_s15"],
                           "n15": diag_tot["lat_n15"]})
    phys_sim = phys_summary(diag_tot)
    info = {"pipeline": "mvx", "arm": args.arm, "name": name,
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "marginal": {"kind": args.marg, **marg_info, "gmt": "Ghat two-box fitted to 21-y GMT (gmtsm21)"},
            "cloud": {"params": CS["path"], "train_years": CS["years"], "flow": params.meta.get("flow")},
            "approximation": "cloud fitted and simulated in the stand-in score space (mvx_cloud.anomaly_scores); on "
                             "land its scores are used as layer-1 latents (both ~N(0,1)) and mapped through the qsh "
                             "marginals; ocean simulated, never mapped or scored" + (
                                 "; hyb: cl pooling weights fitted on stand-in-map forecasts of layer-1 targets, "
                                 "cl log-lik is in-sample (cloud fitted on all its training years)" if hyb else ""),
            "copula": "cloud smooth noise mixed per cell by a 4x4 Cholesky factor per season: " + (
                "pooled residuals per region on the run's cells, cloud residuals elsewhere on land" if hyb
                else "cloud one-step residuals per AR6 region") + "; identity on ocean",
            "n_real": args.n_real, "latent_sim": lat_sim, "phys_sim": phys_sim, **info_extra}
    if lat_train is not None:
        info["latent_train"] = lat_train
    if cols is not None:
        np.savez_compressed(out / "pred_land_subset.npz", idx=cols, **land_pred)
        (out / "info.json").write_text(json.dumps(info, indent=1, default=float))
        log(f"  sim physical: {json.dumps({k: _r4(x) for k, x in phys_sim.items()})}")
        log(f"  wrote {out} ({len(cols)} cells); score with scripts/distemu_diag.py --fold {target} "
            f"{'--ref none ' if target != args.fold else ''}{out}")
        return
    log("  sim latents: " + "  ".join(f"{v}: sd {d['sd']:.3f} lag1 {d['lag1']:.3f} lag5 {d['lag5']:.3f}"
                                      for v, d in lat_sim.items()))
    log(f"  sim physical: {json.dumps({k: _r4(x) for k, x in phys_sim.items()})}")
    if target != args.fold:   # ANALYSIS: in-sample reconstruction of a training SSP
        tp = truth_phys(F, target)
        txe, txt = land_pred["TXx"], truth[target]["TXx"][:, F.land_idx]
        clim = txe.mean(0) - txt.mean(0)
        info["recon"] = {"target": target, "phys_truth": tp,
                         "TXx_clim_bias_K": float(clim.mean()), "TXx_clim_rmse_K": float(np.sqrt((clim ** 2).mean())),
                         "TXx_trend_corr": float(np.corrcoef(txe.mean(1), txt.mean(1))[0, 1]),
                         "TXx_minus_annual_max_tas_K": {"sim": float(txe.mean() - phys_sim["tas_annual_max_K"]),
                                                       "truth": float(txt.mean() - tp["tas_annual_max_K"])}}
        log(f"  RECON {target} truth physical: {json.dumps({k: _r4(x) for k, x in tp.items()})}; TXx clim bias "
            f"{info['recon']['TXx_clim_bias_K']:+.3f} K rmse {info['recon']['TXx_clim_rmse_K']:.3f} K")
        RT.score_and_save(types.SimpleNamespace(fold=target, land_idx=F.land_idx), out, land_pred, info, truth, t0)
        return
    RT.score_and_save(F, out, land_pred, info, truth, t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval"])
    ap.add_argument("--fold", choices=list(R.SSPS) + ["ssp245"], required=True,
                    help="LOSO fold, or ssp245 = SUBMISSION run: trained on all three SSPs, no scoring; --cache selects the longitude phase (outputs/tformer/cache, cache_p1..3)")
    ap.add_argument("--target", choices=list(R.SSPS), default=None,
                    help="ANALYSIS ONLY: simulate this TRAINING SSP instead of the held-out one (in-sample check)")
    ap.add_argument("--smoke", action="store_true", help="first 300 land cells, outputs/smoke_runs (plumbing)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", choices=["llp", "lin"], default="llp")
    ap.add_argument("--experts", default=",".join(M.EXPERTS), help="comma-joined subset of pd,sd,sm,rm,sl")
    ap.add_argument("--qsn-k", type=int, default=90, help="qsnk: kernel rows K (name code qsnk<K>)")
    ap.add_argument("--qsn-interp", action="store_true",
                    help="qsnk: references at a 0.05 K Ghat grid, interpolated (name code qsnk<K>i; much cheaper)")
    ap.add_argument("--marg", choices=["qsh", "qse", "qsn", "qsnk", "dst"], default="qsh",
                    help="qsh = qshift 7-level curves; qse = dense empirical hist-1985-2014 curves + qshift forced delta; "
                         "qsn = qse with the reference = the 30 Ghat-nearest training years of each year")
    ap.add_argument("--ty", action="store_true", help="reg arm: year x season random effect on the temperature "
                    "latents (low-frequency variance; AR(1) chain over seasons) (_ty)")
    ap.add_argument("--ty-max-only", action="store_true", help="with --ty: effect on the tasmax slot only (_tyx)")
    ap.add_argument("--ty-minmax", action="store_true", help="with --ty: effect on the tasmax and tasmin slots, "
                    "not tas (_tymm)")
    ap.add_argument("--memflow", type=int, default=0, help="`_mf<L>`: draw the pr-slot innovation from a memory-conditioned "
                    "flow (past L days of the 4 latents + today's temperature innovations + day of year); 0 = off")
    ap.add_argument("--memflow-mm", action="store_true", help="`_mf<L>m`: moment-match the memory-flow pr draw over "
                    "realizations per cell-day (mean 0, sd 1; keeps the ordering the memory gave)")
    ap.add_argument("--bc-collect", action="store_true", help="`_bc` step 1 (needs --target, a TRAINING SSP): save "
                    "per cell x month the truth - sim difference of the coldest-10 %% / mean / warmest-10 %% daily "
                    "tas, tasmax, tasmin (bc_c*.npz in the run dir)")
    ap.add_argument("--qspec", default="", help="`_qs<extra codes>`: shift predictor spec for the forced marginals "
                    f"(default {SPEC}); e.g. add research codes such as +ods or +ccn")
    ap.add_argument("--wt", action="store_true", help="`_wt<w>`: wet-state temperature (per cell x month wet-dry latent "
                    "contrast of the 3 temperature slots, fitted on the training latents; needs --occ)")
    ap.add_argument("--wt-w", type=float, default=1.0)
    ap.add_argument("--wt-cold", action="store_true", help="`_wt<w>c`: wet-state temperature in the cell's cold season only")
    ap.add_argument("--bcz", default="", help="`_bcz<w>`: comma-separated --bc-collect run dirs (with fz_delta); anchor the "
                    "share of days with tasmax / tasmin below 0 °C to the sim's own share + w x the recon truth-sim delta")
    ap.add_argument("--bcz-w", type=float, default=1.0)
    ap.add_argument("--bcp", default="", help="`_bcp<w>`: comma-separated --bc-collect-pr run dirs; scale wet-day pr by "
                    "w x the recon log(truth/sim) at each wet day's rank in its month (occurrence unchanged)")
    ap.add_argument("--bcp-w", type=float, default=1.0)
    ap.add_argument("--bcp-annual", action="store_true", help="`_bcp<w>a`: pool the ratios over the 12 months")
    ap.add_argument("--bcp-demean", action="store_true", help="`_bcp<w>d`: subtract the median over cells (pattern only)")
    ap.add_argument("--bc-collect-pr", action="store_true", help="with --bc-collect: also save wet-day pr bands "
                    "(name tag `_pcol`, so earlier collects stay untouched)")
    ap.add_argument("--bc", default="", help="`_bc<w>` step 2: comma-separated --bc-collect run dirs of the fold's "
                    "training SSPs; shift the simulated daily temperatures by w x that delta at each day's rank in "
                    "its month, before the indices are computed (daily fields, never index maps)")
    ap.add_argument("--bc-w", type=float, default=0.5, help="`_bc` weight (default 0.5: the in-sample offset is noisy)")
    ap.add_argument("--bc-gfit", action="store_true", help="`_bc<w>...g`: offset = a + b x Ghat(year) per cell x "
                    "month x band x var, fitted on the per-year recon offsets of the training SSPs (v2 collects)")
    ap.add_argument("--bc-w-tasmax-lo", type=float, default=None, help="`_bc<w>txl<v>`: multiply only the tasmax "
                    "coldest-10 %% band of the delta by v (tasmax 0.5 overall fixed ID but cost TXx / SU / WSDI)")
    ap.add_argument("--bc-w-tasmax", type=float, default=None, help="`_bc<w>tx<v>`: separate weight for tasmax (its "
                    "cold-tail shift overshoots icing days: ID early bias +0.7 -> +2.7 d at w = 1)")
    ap.add_argument("--crn", action="store_true", help="`_crn`: common random numbers - the wet/dry chain and the "
                    "memory-flow extras draw from their own streams, so arms that change only the rain model keep "
                    "identical temperature draws (paired comparisons; seed-1 temperature indices moved +-0.0007 without)")
    ap.add_argument("--memflow-lead", action="store_true", help="`_mf<L>l` (with --memflow-int): condition the wet-day "
                    "intensity on tomorrow's wet flag (training: the true flag; sim: the chain stepped one day ahead). "
                    "Truth P(wet tomorrow | today wet) rises 0.56 -> 0.77 from light to heavy days, the chain gives a flat "
                    "0.66-0.69 (2026-12-02 02:57)")
    ap.add_argument("--memflow-rank", action="store_true", help="`_mf<L>iq` (with --memflow-int): replace the draws "
                    "over the wet realizations of each cell-day by exact N(0,1) normal scores of their ranks (keeps the "
                    "memory's ordering, fixes the marginal shape; `m` fixes only mean / sd and overshoots R95p)")
    ap.add_argument("--memflow-cons", action="store_true", help="`_mf<L>c`: the memory window reads a separate buffer "
                    "where the pr latent is written as in training (wet days above the dry threshold, dry below)")
    ap.add_argument("--het-scale", action="store_true", help="`_hs`: state-dependent temperature innovation scale "
                    "sd = sqrt((1 + a z_{t-1}^2) / (1 + a E[z^2])), a fitted per region x season x variable at the "
                    "pooling points (OLS of resid^2 on yesterday's latent^2)")
    ap.add_argument("--memflow-w", type=float, default=1.0, help="`_mf<L>w<w>`: pr innovation = sqrt(w) * memory-flow "
                    "draw + sqrt(1 - w) * copula draw (shrinks the memory effect, keeps unit variance)")
    ap.add_argument("--het-mean", action="store_true", help="`_hsm` (with --het-scale): also an odd mean term "
                    "b * z_{t-1}|z_{t-1}| on the temperature innovation (extremes revert faster), fitted jointly")
    ap.add_argument("--memflow-int", action="store_true", help="`_mf<L>i`: the memory flow draws the wet-day intensity "
                    "normal score itself on chain-wet days (replaces mvx's pr draw there; trained on wet pooling points "
                    "only); memory = training-coded latents + wet flags. Needs --occ")
    ap.add_argument("--memflow-no-xc", action="store_true", help="`_mf<L>x`: condition the memory flow on the window and "
                    "day of year only, not on today's temperature innovations (with `i`: the wet/dry chain is independent "
                    "of temperature in the simulator, so wet-day temperature conditioning learned in training does not "
                    "transfer; measured -0.12 sd draw bias, 2026-12-01 23:16)")
    ap.add_argument("--memflow-rain-only", action="store_true", help="`_mf<L>r`: memory window holds the pr latent (and "
                    "with `i` the wet flags) only, not the temperature latents: in the simulator temperatures evolve "
                    "independently of the wet/dry chain, so temperature history learned as a rain-regime signal does not "
                    "transfer (measured 2026-12-01 23:55: lag-1 persistence of draws 0.242 -> 0.216 when decoupled)")
    ap.add_argument("--memflow-cell", action="store_true", help="`_mf<L>cf` (with --memflow-int): condition the memory "
                    "flow on the cell's own rain-persistence features from the training scenarios (wet-wet lag-1 "
                    "correlation of the intensity score, P(wet|wet), wet fraction; shrunk to the region). A pooled "
                    "model otherwise imposes average persistence: Rx5day error vs true persistence Spearman -0.71 "
                    "(2026-12-02 01:00)")
    ap.add_argument("--memflow-steps", type=int, default=6000, help="`_mf`: training steps (GPU)")
    ap.add_argument("--memflow-max", type=int, default=40000, help="`_mf`: max training samples kept per region")
    ap.add_argument("--rank-eps", choices=["", "all", "temps"], default="", help="rank-Gaussianize the copula draw over "
                    "realizations per cell-day (no flow): control for --flow-rank (_rke / _rket)")
    ap.add_argument("--cell-copula", type=float, default=0.0, help="reg arm: per-cell (instead of per-region) same-day "
                    "correlation of the 4 latent residuals, shrunk toward the region's with weight k samples (_ccop<k>; 0 = off)")
    ap.add_argument("--flow", action="store_true", help="reg arm, llp pool: draw the daily 4-variable innovation "
                    "from a conditional flow-matching model (climx/mvx_flow.py) instead of the Gaussian copula (_fm)")
    ap.add_argument("--flow-hidden", type=int, default=128)
    ap.add_argument("--flow-epochs", type=int, default=30)
    ap.add_argument("--flow-device", choices=["cuda", "cpu"], default="cuda", help="where the simulator evaluates the flow (cuda: each forked worker opens its own CUDA context; same numbers as cpu to ~1e-6, ~200x faster)")
    ap.add_argument("--flow-temps-only", action="store_true", help="flow (_fmt): use the flow draw for tas / tasmax / "
                    "tasmin only; pr keeps the Gaussian copula draw from the same noise")
    ap.add_argument("--flow-orth", action="store_true", help="flow v7 (_fmo): remove the draw's linear dependence on "
                    "the pooled mean over realizations per cell-day/variable (no state feedback into persistence)")
    ap.add_argument("--flow-insample", action="store_true", help="flow v5 (_fmi): build the flow's conditioning "
                    "features AND target from the FULL expert fits (as the simulator does), not the cross-validated ones")
    ap.add_argument("--flow-rank", action="store_true", help="flow v4 (_fmr): rank-Gaussianize the flow draw over "
                    "realizations per cell-day and variable: exact N(0,1) margins, the flow supplies only the dependence")
    ap.add_argument("--flow-mm", action="store_true", help="flow v3 (_fmm): standardize the flow draw over realizations "
                    "per cell-day and variable, so the flow cannot shift a cell's mean/scale (only its shape)")
    ap.add_argument("--flow-white", action="store_true", help="flow v2 (_fmw): the flow models the residual whitened "
                    "by each region-season copula (which re-correlates it in the sim) and sees per-cell sd/skew features")
    ap.add_argument("--flow-no-cond", action="store_true", help="flow ablation: conditioning zeroed, so the flow only learns the unconditional non-Gaussian shape of the pooled residual (tag nc)")
    ap.add_argument("--flow-steps", type=int, default=8, help="Heun steps of the flow ODE in the simulator (2 velocity evaluations each)")
    ap.add_argument("--ref-start", type=int, default=REF_START_DEFAULT, help="qse empirical reference window "
                    "start year (window ends 2014); more years = less sampling noise in the per-cell curve (_rf<year>)")
    ap.add_argument("--ty-gate-tas-ungated", action="store_true", help="with --ty-gate: tas slot gets the plain "
                    "ungated block effect (_tygt)")
    ap.add_argument("--ty-djf-tas", action="store_true", help="with --ty: tas block effect in DJF only and none on "
                    "the tasmin slot (whole winters shift; tasmin follows via _tcpln) (_tydjf)")
    ap.add_argument("--ty-gate-min-ungated", action="store_true", help="with --ty-gate --ty-minmax: tasmin slot gets "
                    "the plain ungated block effect (winter clustering of cold nights, TNn) (_tygu)")
    ap.add_argument("--ty-gate-lower-min", action="store_true", help="with --ty-gate: gate the tasmin slot on its "
                    "lower tail (cold extremes, TNn) (_tygm)")
    ap.add_argument("--ty-gate-scale", action="store_true", help="with --ty-gate: also shrink gated days by "
                    "sqrt(1 - w sd^2) like the ungated tilt (_tygs<z>)")
    ap.add_argument("--ty-gate", type=float, default=None, help="with --ty: apply the block effect only above this "
                    "latent value (soft gate; e.g. 1.88 = p97) so annual maxima vary but typical days do not (_tyg<z>)")
    ap.add_argument("--tcpl-min-only", action="store_true", help="with --tcpl: couple only the tasmin slot (_tcpln)")
    ap.add_argument("--occ-month", action="store_true", help="mc2/mc3: transition probabilities per calendar month "
                    "instead of per season (_om); the year effect stays per season")
    ap.add_argument("--latent-cache", action="store_true", help="cache / reuse the stage-A training latents on disk "
                    "(outputs/mvx/latent_cache, keyed by fold, every marginal input and the mapping source; bit-identical)")
    ap.add_argument("--tcpl", action="store_true", help="reg arm: experts model temperature slots 1, 2 net of today's "
                    "tas latent (per cell x season correlation from the hist latents) (_tcpl)")
    ap.add_argument("--tvars", choices=["dtr", "direct", "ndtr"], default="dtr",
                    help="temperature latent slots: DTR half-ranges up/dn (DESIGN.md) or tasmax/tasmin directly (_txd)")
    ap.add_argument("--occ-year", type=float, default=0.0,
                    help="occurrence year x season random logit effect, scale of the fitted sd (_oy<s>; 0 = off)")
    ap.add_argument("--occ", choices=["latent", "mc2", "mc3"], default="latent",
                    help="wet/dry occurrence: censored pr latent (DESIGN.md) or 2nd-order Markov chain (_mc2, qse only)")
    ap.add_argument("--occ-year-dry", action="store_true", help="the year effect acts only on states whose last day is "
                    "dry (onset, not wet-spell persistence) (_oyd<s>)")
    ap.add_argument("--dump-daily", type=int, default=0, help="recon analysis (--target, reg arm): save the daily "
                    "fields of the first K realizations per sim chunk (daily_dump_c*.npz in the run dir)")
    ap.add_argument("--ptl-scale", type=float, default=1.0, help="_ptl tail-scale multiplier (_pts<x>)")
    ap.add_argument("--qsnk-h", type=float, default=1.0, help="qsnk tricube bandwidth multiplier (_kh<x>)")
    ap.add_argument("--occ-prior", type=float, default=4.0, help="mc2/mc3 Beta prior pseudo-days (_op<x>)")
    ap.add_argument("--xq", action="store_true", help="qse family: reference end levels = (weighted) Hazen quantiles "
                    "at 0.0005 / 0.9995 instead of the sample min / max (n-correct placement) (_xq)")
    ap.add_argument("--marg-pr", default=None, help="pr marginal qsnk<K>[i] while the temperatures stay on --marg "
                    "(one generator, per-variable marginal; name code _p<code>, e.g. _pqsnk90i)")
    ap.add_argument("--cla", action="store_true", help="hyb: cloud anomalies -- remove each cell x season's mean cloud "
                    "forecast error on the training pooling samples, in the pool fit and the sim (_cla)")
    ap.add_argument("--fit-only", action="store_true", help="cloud arms: stop after the fit (diagnostics, cl_bias.npz)")
    ap.add_argument("--antithetic", action="store_true", help="antithetic latent innovations: realizations r and "
                    "r + R/2 get opposite noise (variance reduction of the realization mean; needs even --n-real) (_anti)")
    ap.add_argument("--cl-wnorm", action="store_true", help="with --cl-wmult: renormalize all pooling log-weights "
                    "so the mean pooled precision is unchanged (_clwn)")
    ap.add_argument("--cl-wmult", type=float, default=1.0, help="hyb: multiply the cloud expert's fitted pooling "
                    "weight (temperature slots; pr stays per --clt) by this factor (_clw<x>)")
    ap.add_argument("--clt", action="store_true", help="hyb under mc2/mc3: cloud expert for the temperatures only (no "
                    "cl in the pr pool) and every cloud expert variance floored at 0.05^2 (_clt)")
    ap.add_argument("--ptl-p0", type=float, default=0.98, help="_ptl threshold wet rank (0.98 = `_ptl`, else _ptl<%%>)")
    ap.add_argument("--pdx", action="store_true", help="qse family: extrapolate qshift's forced pr delta above its top "
                    "level (slope of the top two levels, half-shrunk to the AR6-region median, capped at 0.9995) (_pdx)")
    ap.add_argument("--ptl", action="store_true", help="qse family: exponential log1p pr tail above the 98%% wet rank (_ptl)")
    ap.add_argument("--cdtr", action="store_true", help="qse: DTR curves conditional on the tas rank (_cdtr)")
    ap.add_argument("--cell-stride", type=int, default=1,
                    help="ANALYSIS: every k-th land cell (all regions), outputs/smoke_runs/mvx_diag, no score json")
    ap.add_argument("--n-real", type=int, default=100)
    ap.add_argument("--gdyn", action="store_true", help="pd AR coefficients and pooling weights linear in Ghat")
    ap.add_argument("--dry", choices=["unif", "gibbs"], default="unif",
                    help="pr dry-day latents: uniform rank in the dry part (DESIGN.md) or Gibbs augmentation (_dg)")
    ap.add_argument("--arm", choices=["reg", "cld", "hyb", "hseq", "oracle"], default="reg",
                    help="reg = per-cell experts only; cld = cloud alone; hyb = cloud as one more pooled expert")
    ap.add_argument("--window", default="fw15", help="cloud time-pooling window: fw<d> | fs | fsr | fm<n>")
    ap.add_argument("--no-local", action="store_true", help="cloud without the local persistence term (_pure)")
    ap.add_argument("--cloud-stride", type=int, default=DEFAULT_CLOUD_STRIDE,
                    help="cloud fitted on every k-th training year (name code _cy<k> when not 2)")
    ap.add_argument("--real-batch", type=int, default=4, help="cloud arms: realizations per full-grid sim task")
    ap.add_argument("--cache-grid", type=Path, default=Path("outputs/mvx/cache_full"),
                    help="full-grid (ocean included) daily cache for the cloud")
    ap.add_argument("--n0", type=float, default=DEFAULT_N0, help="shrinkage to the region, pseudo-days")
    ap.add_argument("--pool-samples", type=int, default=25000, help="pooling-fit points per region and season")
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    args = ap.parse_args()
    if args.qspec:   # `_qs<codes>`: forced-shift predictor spec of the marginals (default SPEC); validated by shift.py
        from climx import shift as SH
        SH.parse_spec(args.qspec)
        globals()["SPEC"] = args.qspec
    if not 1850 <= args.ref_start <= 2005:
        raise ValueError(f"--ref-start {args.ref_start} outside 1850..2005")
    if args.flow_temps_only and not args.flow:
        raise ValueError("--flow-temps-only needs --flow")
    if args.flow_orth and not args.flow:
        raise ValueError("--flow-orth needs --flow")
    if args.flow_insample and not args.flow:
        raise ValueError("--flow-insample needs --flow")
    if args.flow_rank and not args.flow:
        raise ValueError("--flow-rank needs --flow")
    if args.flow_mm and not args.flow:
        raise ValueError("--flow-mm needs --flow")
    if args.flow_white and not args.flow:
        raise ValueError("--flow-white needs --flow")
    if args.flow and (args.arm != "reg" or args.pool != "llp"):
        raise ValueError("--flow needs --arm reg and --pool llp")
    if args.flow and any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("--flow: launch with OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1 (the flow MLP's numpy "
                         "matmuls otherwise spawn a BLAS thread per core in every worker; measured load 50 on 2026-12-01)")
    global REF_US
    REF_US = np.arange(args.ref_start - 1850, N_HIST)   # set before the fork pools: workers inherit it
    args.experts = [e for e in args.experts.split(",") if e]
    bad = [e for e in args.experts if e not in M.EXPERTS]
    if bad or not args.experts or len(set(args.experts)) != len(args.experts):
        raise ValueError(f"--experts must be distinct codes from {M.EXPERTS} (cloud `cl` is not wired yet), got {bad}")
    args.experts = [e for e in M.EXPERTS if e in args.experts]   # canonical order
    if args.marg == "dst":
        raise NotImplementedError("dst marginals: implement climx.mvx.ForcedMarginal for distemu (to_latent/to_value)")
    if args.n_real < 1:
        raise ValueError("--n-real must be >= 1")
    if args.cdtr and args.marg not in ("qse", "qsn"):   # qsnk: conditional curves not weighted yet
        raise NotImplementedError("_cdtr is a qse-marginal option")
    if args.ty and args.arm != "reg":
        raise ValueError("--ty is a reg-arm option")
    M.RANK_EPS = args.rank_eps             # set before the fork pools: workers inherit it
    M.CRN = bool(args.crn)
    M.MEM_L = max(args.memflow, 1 if args.het_scale else 0)
    M.MEM_LEAD = bool(args.memflow and args.memflow_int and args.memflow_lead)
    M.MEM_ZS = bool(args.memflow and args.memflow_int)   # `_mf<L>i`: wet thresholds of the window days   # `_mf` / `_hs`: memory windows at pooling points
    if args.antithetic:
        if args.n_real % 2:
            raise ValueError("--antithetic needs an even --n-real")
        M.ANTITHETIC = True                  # set before the fork pools: workers inherit it
    if args.ty_gate is not None:
        if not args.ty:
            raise ValueError("--ty-gate needs --ty")
        M.TY_GATE_Z = args.ty_gate          # set before the fork pools: workers inherit it
        M.TY_GATE_SCALE = args.ty_gate_scale
        M.TY_GATE_LOWER_MIN = args.ty_gate_lower_min
        M.TY_GATE_MIN_UNGATED = args.ty_gate_min_ungated
        M.TY_GATE_TAS_UNGATED = args.ty_gate_tas_ungated
        if args.ty_gate_min_ungated and not args.ty_minmax:
            raise ValueError("--ty-gate-min-ungated needs --ty-minmax (slot 2 = tasmin must carry an effect)")
    if args.ty_max_only and not (args.ty and args.tvars == "direct"):
        raise ValueError("--ty-max-only needs --ty and --tvars direct (slot 1 = tasmax)")
    if args.tcpl_min_only and not args.tcpl:
        raise ValueError("--tcpl-min-only needs --tcpl")
    if args.occ_month and args.occ not in ("mc2", "mc3"):
        raise ValueError("--occ-month needs --occ mc2|mc3")
    if args.tcpl and (args.arm not in ("reg", "hyb") or args.tvars == "dtr" or (args.arm == "hyb" and args.tvars != "direct")):
        raise ValueError("--tcpl is a reg option for --tvars direct | ndtr, or a hyb option for --tvars direct")
    if args.cla and args.arm != "hyb":
        raise ValueError("--cla is a hyb option")
    if args.bc_collect and (not args.target or args.arm != "reg"):
        raise ValueError("--bc-collect needs --target <training SSP> and the reg arm (it reads that SSP's truth)")
    if args.bcz and (args.target or args.arm != "reg"):
        raise ValueError("--bcz applies to the held-out fold of the reg arm")
    if args.bcp and (args.target or args.arm != "reg"):
        raise ValueError("--bcp applies to the held-out fold of the reg arm")
    if args.bc_collect_pr and not args.bc_collect:
        raise ValueError("--bc-collect-pr extends --bc-collect")
    if args.bc and (args.target or args.arm != "reg"):
        raise ValueError("--bc applies to the held-out fold of the reg arm")
    if args.dump_daily and args.arm != "reg":   # held-out fold allowed too (tail-persistence check vs truth)
        raise ValueError("--dump-daily is a reg-arm analysis option")
    if args.occ_year_dry and args.occ_year <= 0:
        raise ValueError("--occ-year-dry needs --occ-year > 0")
    if args.occ_year > 0 and args.occ == "latent":
        raise ValueError("--occ-year needs --occ mc2|mc3")
    if args.occ in ("mc2", "mc3") and (args.marg not in ("qse", "qsn", "qsnk") or args.arm not in ("reg", "hyb")):
        raise NotImplementedError("_mc2 is wired for the qse marginal in the reg arm")
    if args.arm == "oracle":
        if not args.target:
            raise ValueError("oracle is an analysis on a TRAINING SSP: pass --target (held-out daily data is never read)")
        args.n_real = 1
    if args.cell_stride > 1 and (args.smoke or args.arm not in ("reg", "hseq", "oracle", "hyb", "cld")):
        raise ValueError("--cell-stride is a reg-arm analysis on the full cell set (no --smoke)")
    if args.arm in ("cld", "hyb") and args.marg != "qsh" and args.cell_stride == 1:
        raise NotImplementedError("cloud arms map through qsh only so far (qse needs cell-chunked mapping there)")
    if (args.ptl_p0 != 0.98 and not args.ptl) or ((args.ptl or args.pdx) and args.marg == "qsh"):
        raise ValueError("--ptl / --ptl-p0 / --pdx are qse-family options (--ptl-p0 needs --ptl)")
    if not 0.5 < args.ptl_p0 < 0.999:
        raise ValueError("--ptl-p0 must be in (0.5, 0.999)")
    if args.marg_pr:
        parse_marg_pr(args.marg_pr)
        if args.marg not in ("qse", "qsn", "qsnk"):
            raise ValueError("--marg-pr needs a qse-family --marg for the temperatures")
    if args.clt and (args.arm != "hyb" or args.occ not in ("mc2", "mc3")):
        raise ValueError("--clt is a hyb option under --occ mc2|mc3 (pr occurrence outside the latent)")
    MG.CL_VAR_FLOOR = 0.05 ** 2 if args.clt else 1e-6
    if args.xq and args.marg == "qsh":
        raise ValueError("--xq is a qse-family option")
    M.QSE_XQ = bool(args.xq)
    M.PTL_SCALE, M.QSNK_H_MULT, M.OCC_PRIOR = args.ptl_scale, args.qsnk_h, args.occ_prior
    M.PTL_P0 = args.ptl_p0   # module global read by ptl_tail / the reference builders (fork workers inherit it)
    if args.arm in ("reg", "hseq", "oracle"):
        cmd_eval(args)
        return
    if args.arm == "cld" and (args.gdyn or args.pool != "llp" or tuple(args.experts) != M.EXPERTS or args.dry != "unif"
                              or args.n0 != DEFAULT_N0):
        raise ValueError("cld has no per-cell experts: --pool/--experts/--gdyn/--dry/--n0 do not apply")
    if args.arm == "hyb" and args.pool != "llp":
        raise NotImplementedError("hyb is implemented for the log-linear pool only")
    if args.cloud_stride < 1 or args.real_batch < 1:
        raise ValueError("--cloud-stride and --real-batch must be >= 1")
    cmd_eval_cloud(args)


if __name__ == "__main__":
    main()
