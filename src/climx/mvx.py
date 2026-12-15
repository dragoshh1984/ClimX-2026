"""mvx: multi-view stochastic weather generator on per-cell latent Gaussian scores (experiments/mvx/DESIGN.md).

Layers implemented here (the cloud, layer 4, lives in mvx_cloud.py and plugs in as one more expert):
  1. Latent scores. Per cell and latent variable v in VARS = (tas, up = tasmax - tas, dn = tas - tasmin, pr), each day
     x -> z = forced-marginal normal score (layer 5 supplies the marginal). pr is a censored latent Gaussian: wet days
     (>= 1 mm) map through the wet part of the curve, dry days get a score below the wet threshold z* (uniform rank in
     the dry part, or `gibbs`: conditional draws given the neighbouring days under a per-cell AR(1)).
  2. Experts. Each forecasts tomorrow's score as a Gaussian N(mu_e, s2_e); a linear regression of z_t on 3 features
     plus an intercept, per cell x season x variable, shrunk to the region (= task cell set) estimate:
        pd  z[t-1], z[t-2], z[t-3]                       sd  z[t-365], z[t-730], z[t-1095]
        sm  month means of z in years y-1, y-2, y-3      rm  mean of z over the past 730, 1460, 3650 days
        sl  z[t-730], z[t-1460], z[t-3650]
     gdyn: pd additionally gets the interactions g * z[t-k] (g = standardized Ghat of the year) -> AR coefficients
     linear in Ghat.
  3. Pooling per region x season x variable, weights fitted by cross-fitted log-likelihood on training years:
        llp  log-linear pool: precision P = sum_e w_e / s2_e, mean = sum_e (w_e / s2_e) mu_e / P   (w_e > 0, free sum)
        lin  linear pool (mixture): one expert per (day, cell, variable) drawn with probabilities softmax(theta)
     gdyn: log w_e (llp) or the logits (lin) are linear in g.
     Same-day dependence between the 4 variables: Gaussian copula of the standardized pooled residuals (4 x 4
     correlation per region x season), not in DESIGN.md but required for tasmax/tasmin/pr coherence.
  5. Forced marginals: `QShiftMarginal` (qshift forced monthly quantiles). Any object with the `ForcedMarginal`
     methods (to_latent / to_value) can replace it (e.g. distemu per-day distributions, `dst`).

Quantile-curve -> CDF convention (qsh): the 7 levels p_l sit at normal scores zl_l = Phi^-1(p_l); the curve is
piecewise linear between (zl_l, Q_l) and continues linearly in z beyond the outermost levels with the slope of the end
segment (a Gaussian tail with the local scale). Monthly curves are blended linearly in day of year between month
centres (qdm.month_blend). Curves are made strictly increasing (+1e-4 per level) so the map is a bijection. pr lives in
log1p(mm/day); the wet threshold z* solves curve(z*) = log1p(1 mm) on the same piecewise-linear curve (so the wet
probability 1 - Phi(z*) is consistent with the map), clipped to [-5, 5].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import warnings

import numpy as np
from scipy import optimize
from scipy.special import expit, logit, ndtr, ndtri

from .members import MONTH_OF_DOY
from .mvx_flow import cond_features as FLOW_COND
from .qdm import _A as BLEND_A, _NB as BLEND_NB

VARS = ("tas", "up", "dn", "pr")
NV = len(VARS)
I_PR = 3
EXPERTS = ("pd", "sd", "sm", "rm", "sl")
EXPERT_KIND: dict[str, tuple[str, tuple[int, ...]]] = {
    "pd": ("lag", (1, 2, 3)),
    "sd": ("lag", (365, 730, 1095)),
    "sm": ("month", (1, 2, 3)),
    "rm": ("mean", (730, 1460, 3650)),
    "sl": ("lag", (730, 1460, 3650)),
}
NF = 3                              # features per expert (plus intercept)
MAX_LAG = 3650                      # days of history every expert needs (10 years)
INIT_DAYS = MAX_LAG
SEASON_OF_DOY = ((MONTH_OF_DOY + 1) // 3) % 4          # 0 DJF, 1 MAM, 2 JJA, 3 SON
NS = 4
LN2 = float(np.log(2.0))           # log1p(1 mm/day)
Z_CLIP = 6.0
ZSTAR_CLIP = 5.0
CURVE_EPS = 1e-4
TMODES = ("dtr", "direct", "ndtr")   # ndtr (`_tndtr`): slot 1 tasmax direct, slot 2 dn = tas - tasmin   # temperature slots 1, 2: DTR half-ranges up / dn (DESIGN.md) or tasmax / tasmin (_txd)


def temp_slots(f: dict[str, np.ndarray], tmode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tas = f["tas"]
    if tmode == "dtr":
        return tas, f["tasmax"] - tas, tas - f["tasmin"]
    if tmode == "direct":
        return tas, f["tasmax"], f["tasmin"]
    if tmode == "ndtr":
        return tas, f["tasmax"], tas - f["tasmin"]
    raise ValueError(tmode)


def temp_fields(tas: np.ndarray, s1: np.ndarray, s2: np.ndarray, tmode: str) -> dict[str, np.ndarray]:
    if tmode == "dtr":
        return {"tas": tas, "tasmax": tas + np.maximum(s1, 0.0), "tasmin": tas - np.maximum(s2, 0.0)}
    if tmode == "ndtr":
        return {"tas": tas, "tasmax": np.maximum(s1, tas), "tasmin": tas - np.maximum(s2, 0.0)}
    return {"tas": tas, "tasmax": np.maximum(s1, tas), "tasmin": np.minimum(s2, tas)}


# `_tcpl`: per-cell x season coupling of temperature slots 1, 2 to tas in latent space. The experts model
# z'_i = (z_i - rho z_0) / sqrt(1 - rho^2) (the part of slot i not explained by TODAY's tas latent; with own lags this
# is a regression on z_tas,t plus lags), and the sim maps back z_i = rho z_0 + sqrt(1 - rho^2) z'_i.
TCPL_RHO_MAX = 0.98


def tcpl_rho(z: np.ndarray) -> np.ndarray:
    """z (T, NV, C) latents (T whole years from 1 Jan) -> rho (NS, 2, C): corr(z_tas, z_slot) per season, slots 1, 2."""
    se = np.tile(SEASON_OF_DOY, z.shape[0] // 365)
    rho = np.zeros((NS, 2, z.shape[2]))
    for s in range(NS):
        a = z[se == s].astype(np.float64)
        a = a - a.mean(0)
        for i in (1, 2):
            rho[s, i - 1] = (a[:, 0] * a[:, i]).sum(0) / np.sqrt((a[:, 0] ** 2).sum(0) * (a[:, i] ** 2).sum(0))
    return np.clip(np.nan_to_num(rho), -TCPL_RHO_MAX, TCPL_RHO_MAX).astype(np.float32)


def tcpl_forward(z: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """z (T, NV, C) model latents -> coupled-residual latents (copy); T whole years from 1 Jan."""
    r = rho[np.tile(SEASON_OF_DOY, z.shape[0] // 365)]                       # (T, 2, C)
    out = z.copy()
    out[:, 1:3] = (z[:, 1:3] - r * z[:, :1]) / np.sqrt(1 - r ** 2)
    return out


def tcpl_inverse(zy: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """zy (365, NV, R, C) simulated coupled-residual latents of one year -> model latents (copy)."""
    r = rho[SEASON_OF_DOY][:, :, None, :]                                     # (365, 2, 1, C)
    out = zy.copy()
    out[:, 1:3] = r * zy[:, :1] + np.sqrt(1 - r ** 2) * zy[:, 1:3]
    return out


# `_ty`: year x season random effect on the temperature latents. The daily experts reproduce the AR(1)-implied
# variance of seasonal means but the truth has ~1.4x that (annual means ~2x): missing low-frequency variance.
# Blocks are chronological seasons (DJF = Dec of the previous year + Jan-Feb). The effect u_k on block k is an AR(1)
# chain over consecutive blocks in standardized units, scaled per season / slot; slots 1, 2 are correlated with slot 0
# per season. Output latent per day: sqrt(1 - sd^2) z_expert + u (unit variance kept; the experts' lag ring is not
# touched). The estimate is the excess of the seasonal-mean residual variance (11-y running mean removed) over the
# AR(1) value implied by the daily lag-1 correlation.
TY_RUN = 11
TY_VERSION = 2          # 2: per-season daily detrend + per-unit-daily-variance excess (run tag `_ty2`)
TY_SHRINK = 0.5                                   # weight of the cell value vs the region median
TY_RHO_MAX = 0.9
TY_SD_MAX = 0.5
BLOCK_OF_DOY = np.where(MONTH_OF_DOY == 11, 4, SEASON_OF_DOY)        # 0 JF, 1 MAM, 2 JJA, 3 SON, 4 Dec (-> next DJF)
TY_NDAYS = np.array([90, 92, 92, 91])


def _ar1_mean_var(phi: np.ndarray, n: int) -> np.ndarray:
    """Variance of the mean of n consecutive unit-variance AR(1) values with lag-1 correlation phi."""
    k = np.arange(1, n)
    return (1 + 2 * ((1 - k / n) * np.clip(phi, 0, 0.999)[..., None] ** k).sum(-1)) / n


def ty_sums(z: np.ndarray) -> dict[str, np.ndarray]:
    """z (Y*365, NV, C) latents of one contiguous series (whole years from 1 Jan) -> sums over its blocks for the
    temperature slots 0..2 (DJF from the second year on). Combine series by adding the sums; ty_finish turns them
    into per-cell parameters."""
    Y = z.shape[0] // 365
    zt = z[:, :3].astype(np.float64).reshape(Y, 365, 3, -1)
    m = np.empty((Y - 1, NS, 3, zt.shape[-1]))
    for s in (1, 2, 3):
        m[:, s] = zt[1:, SEASON_OF_DOY == s].mean(1)
    m[:, 0] = np.concatenate([zt[:-1, BLOCK_OF_DOY == 4], zt[1:, BLOCK_OF_DOY == 0]], 1).mean(1)
    from scipy.ndimage import uniform_filter1d
    r = m - uniform_filter1d(m, TY_RUN, axis=0, mode="nearest")               # (Y-1, NS, 3, C)
    seq = r[:, :, 0].reshape(-1, r.shape[-1])                                 # chronological slot-0 blocks
    # daily lag-1 / cross sums on values net of the same running-mean drift, per calendar season (the forced trend
    # differs by season; an annual detrend leaves seasonal drift that inflates phi)
    sm_ = np.stack([zt[:, SEASON_OF_DOY == s].mean(1) for s in range(NS)], 1)   # (Y, NS, 3, C)
    tr_ = uniform_filter1d(sm_, TY_RUN, axis=0, mode="nearest")
    zf = (zt - tr_[:, SEASON_OF_DOY]).reshape(Y * 365, 3, -1)
    se = np.tile(SEASON_OF_DOY, Y)[1:]
    zz1 = np.stack([(zf[1:][se == s] * zf[:-1][se == s]).sum(0) for s in range(NS)])
    zz = np.stack([(zf[1:][se == s] ** 2).sum(0) for s in range(NS)])
    z0zi = np.stack([(zf[1:][se == s][:, :1] * zf[1:][se == s][:, 1:]).sum(0) for s in range(NS)])
    return {"rr": (r ** 2).sum(0), "r0ri": (r[:, :, :1] * r[:, :, 1:]).sum(0), "n": np.float64(Y - 1),
            "lag": (seq[1:] * seq[:-1]).sum(0), "nlag": np.float64(len(seq) - 1), "zz1": zz1, "zz": zz,
            "z0zi": z0zi, "nd": np.broadcast_to(np.array([float((se == s).sum()) for s in range(NS)])[:, None, None],
                                    (NS, 1, zt.shape[-1])).copy()}


def ty_finish(sm: dict[str, np.ndarray]) -> np.ndarray:
    """Summed ty_sums over a region's series (cells on the last axis) -> (NS, 6, C) float32:
    [sd slot 0, 1, 2 | corr(slot 1, slot 0), corr(slot 2, slot 0) | block-chain rho (same for all seasons)].
    Cell values are shrunk TY_SHRINK toward the region median."""
    corr_fix = 1 - 1 / TY_RUN                                                 # variance kept by the running-mean filter
    vd = sm["zz"] / sm["nd"]                                   # detrended daily variance (NS, 3, C)
    var_m = sm["rr"] / sm["n"] / corr_fix / vd                                # block-mean variance per unit daily var
    phi_obs = sm["zz1"] / sm["zz"]
    # u (constant over a block) inflates the daily lag-1 and adds sd^2 to a block mean; the AR part has variance
    # 1 - sd^2. Fixed point: phi = (phi_obs - sd^2) / (1 - sd^2), sd^2 = (var_m - A(phi)) / (1 - A(phi)).
    s2 = np.zeros_like(var_m)
    for _ in range(4):
        phi = (phi_obs - s2) / (1 - s2)
        ar = np.stack([_ar1_mean_var(phi[s], int(TY_NDAYS[s])) for s in range(NS)])
        s2 = np.clip((var_m - ar) / (1 - ar), 0, TY_SD_MAX ** 2)
    shr = lambda a: TY_SHRINK * a + (1 - TY_SHRINK) * np.median(a, -1, keepdims=True)   # noqa: E731
    exc = np.clip(shr((var_m - ar) / (1 - ar)), 0, TY_SD_MAX ** 2)
    # slot covariance of u = covariance of block means minus the AR part's (daily lag-0 corr x AR mean variance)
    rd = sm["z0zi"] / np.sqrt(sm["zz"][:, :1] * sm["zz"][:, 1:])
    cov_u = sm["r0ri"] / sm["n"] / corr_fix / np.sqrt(vd[:, :1] * vd[:, 1:]) - rd * np.sqrt(ar[:, :1] * ar[:, 1:] * (1 - s2[:, :1]) * (1 - s2[:, 1:]))
    c_cell = np.where((s2[:, :1] > 1e-4) & (s2[:, 1:] > 1e-4),
                      cov_u / np.sqrt(np.maximum(s2[:, :1] * s2[:, 1:], 1e-8)), 0.0)
    c = np.clip(shr(np.clip(c_cell, -0.99, 0.99)), -0.99, 0.99)
    ex0 = s2[:, 0].mean(0)                                                    # (C,) mean slot-0 excess over seasons
    p0 = phi[:, 0].mean(0)
    n_ = float(TY_NDAYS.mean())
    cov_ar = (1 - ex0) * p0 * (1 - p0 ** n_) ** 2 / ((1 - p0) ** 2 * n_ ** 2)   # AR(1) cov of adjacent block means
    cov = sm["lag"] / sm["nlag"] / corr_fix / vd[:, 0].mean(0) - cov_ar
    rho_c = np.where(ex0 > 1e-4, cov / np.maximum(ex0, 1e-4), 0.0)
    rho = np.full_like(ex0, np.clip(np.median(rho_c), 0, TY_RHO_MAX))
    out = np.concatenate([np.sqrt(exc), c, np.broadcast_to(rho, (NS, 1, len(rho)))], 1)
    return out.astype(np.float32)


def ty_draw(ty: np.ndarray, prev: np.ndarray | None, rng: np.random.Generator, R: int) -> tuple[np.ndarray, np.ndarray]:
    """One year's block effects. ty (NS, 6, C); prev (3, R, C) standardized effects of the year's JF block (the
    previous year's Dec block: DJF is one block) or None (stationary draw). Returns u (5, 3, R, C) for blocks JF, MAM,
    JJA, SON, Dec (slot units, sd applied) and the Dec block's standardized effects (next year's prev)."""
    C = ty.shape[-1]
    rho = ty[0, 5][None, :]
    e = np.empty((5, 3, R, C), np.float32)
    for k in range(5):
        if k == 0 and prev is not None:
            e[0] = prev
            continue
        s = k % 4                                                             # Dec block -> DJF parameters
        n0 = rng.standard_normal((R, C))
        e[k, 0] = n0 if k == 0 else rho * e[k - 1, 0] + np.sqrt(1 - rho ** 2) * n0
        c = ty[s, 3:5][:, None, :]                                            # (2, 1, C)
        e[k, 1:] = c * e[k, 0][None] + np.sqrt(1 - c ** 2) * rng.standard_normal((2, R, C))
    u = e * ty[np.arange(5) % 4, :3][:, :, None, :]
    return u.astype(np.float32), e[4].copy()


ANTITHETIC = False   # `_anti`: antithetic latent innovations (pairs z, -z) — Monte Carlo variance reduction of the
                     # realization mean; realizations stay draws of the same emulator (occurrence/ty draws unchanged)
TY_GATE_Z: float | None = None   # `_tyg<z>`: the block effect acts only on days whose latent is above ~z (soft gate)
TY_GATE_W = 0.2                  # gate width (latent units)
TY_GATE_SCALE = False            # `_tygs<z>`: on gated days also apply the ungated sqrt(1 - sd^2) shrink (gate-weighted)
TY_GATE_LOWER_MIN = False        # `_tygm`: the tasmin slot (2) is gated on its LOWER tail (-z > TY_GATE_Z): cold extremes
TY_GATE_MIN_UNGATED = False      # `_tygu`: gate the tasmax slot only; tasmin gets the plain (ungated) block effect
TY_GATE_TAS_UNGATED = False      # `_tygt`: tas slot gets the plain (ungated) block effect (with `_tydjf`: whole winters)
FLOW_TEMPS_ONLY = False          # `_fmt`: flow for the 3 temperature slots only; pr from the Gaussian copula
FLOW_ORTH = False                # `_fmo`: flow draw orthogonalized to the pooled mean over realizations
CRN = False                      # `_crn`: common random numbers - the wet/dry chain and the memory-flow extras get
                                 # their own streams, so rain-model arms leave the temperature draws unchanged
RANK_EPS = ""                     # `_rke` / `_rket`: rank-Gaussianize the COPULA draw over realizations (no flow), all vars / temps only
FLOW_RANK = False                # `_fmr`: flow draw rank-Gaussianized over realizations (flow = copula only)
FLOW_MM = False                  # `_fmm`: moment-match the flow draw over realizations (per cell-day, per variable)
FLOW_WHITE = False               # `_fmw`: flow target = residual whitened by the region-season copula (chol^-1 x)
FLOW = None                       # `_fm`: mvx_flow.FlowSampler; the llp innovation is drawn from the flow, not the copula
MEM_L = 0                        # `_mf`: memory window (days) collected at pooling points; 0 = off
MEMFLOW = None                   # `_mf`: memory-flow sampler for the pr-slot innovation (set by run_mvx)
MEMFLOW_CONS = False             # `_mf<L>c`: memory window from a separate buffer where the pr latent is written as
                                 # in training (wet days above the dry threshold, dry days below), not the raw draw
MEMFLOW_W = 1.0                  # `_mf<L>w<w>`: weight of the memory-flow draw vs the copula draw
MEMFLOW_RANK = False             # `_mf<L>iq`: rank-gaussianize the `_mfi` draw over wet realizations per cell-day
MEMFLOW_MM = False               # `_mf<L>m`: moment-match the memory-flow pr draw over realizations
MEMFLOW_I = False                # `_mf<L>i`: the memory flow draws the wet-day intensity score itself (replaces mvx's pr
                                 # draw on chain-wet days); memory = training-coded latents + wet flags
MEMFLOW_NOXC = False             # `_mf<L>x`: memory flow conditioned on window + day of year only (no same-day temps)
MEMFLOW_RAIN = False             # `_mf<L>r`: memory window = pr latent (+ wet flag) channels only
MEM_LEAD = False                 # `_mf<L>l`: also collect tomorrow's wet flag at pooling points
MEMFLOW_LEAD = False             # `_mf<L>l`: sim steps the wet/dry chain one day ahead and feeds tomorrow's flag
MEM_ZS = False                   # `_mf<L>i`: also collect the wet thresholds z* of the window days at pooling points
MEMFLOW_L = 30                   # `_mf`: memory length the sampler was trained with
MEMFLOW_DOY = np.stack([np.sin(2 * np.pi * np.arange(365) / 365.0), np.cos(2 * np.pi * np.arange(365) / 365.0)], -1).astype(np.float32)


def ty_apply(zy: np.ndarray, ty: np.ndarray, u: np.ndarray) -> np.ndarray:
    """zy (365, NV, R, C) one simulated year -> copy with the block effects on slots 0..2, unit variance kept.

    With TY_GATE_Z set, the effect is added only to the upper tail (logistic gate at TY_GATE_Z) and the daily
    latent is not rescaled: the year's hottest days shift with the year effect (annual maxima get the interannual
    variance) while typical days, and so spell/threshold counts below the tail, are unchanged."""
    out = zy.copy()
    if TY_GATE_Z is not None:
        z = zy[:, :3]
        w = 1.0 / (1.0 + np.exp(-(z - TY_GATE_Z) / TY_GATE_W))
        if TY_GATE_LOWER_MIN:
            w[:, 2] = 1.0 / (1.0 + np.exp(-(-z[:, 2] - TY_GATE_Z) / TY_GATE_W))
        if TY_GATE_MIN_UNGATED:      # whole-winter clustering of cold nights (TNn), not only the extremes
            w[:, 2] = 1.0
        if TY_GATE_TAS_UNGATED:
            w[:, 0] = 1.0
        k = np.sqrt(1 - w * ty[SEASON_OF_DOY, :3][:, :, None, :] ** 2) if TY_GATE_SCALE else 1.0
        out[:, :3] = np.clip(k * z + w * u[BLOCK_OF_DOY], -Z_CLIP, Z_CLIP)
        return out
    sd = ty[SEASON_OF_DOY, :3][:, :, None, :]                                 # (365, 3, 1, C)
    out[:, :3] = np.clip(np.sqrt(1 - sd ** 2) * zy[:, :3] + u[BLOCK_OF_DOY], -Z_CLIP, Z_CLIP)
    return out


# ------------------------------------------------------------------ layer 5: forced marginals
def strict_curve(Q: np.ndarray) -> np.ndarray:
    """Q (..., L, C) sorted level values -> strictly increasing along L."""
    L = Q.shape[-2]
    return Q + (CURVE_EPS * np.arange(L, dtype=Q.dtype))[:, None]


def value_to_z(x: np.ndarray, Q: np.ndarray, zl: np.ndarray) -> np.ndarray:
    """x (D, C) values, Q (D, L, C) strictly increasing curve at normal scores zl (L,) -> z (D, C), piecewise linear
    with linear extension beyond the end levels."""
    L = len(zl)
    j = np.clip((x[:, None, :] > Q).sum(1) - 1, 0, L - 2)
    q0 = np.take_along_axis(Q, j[:, None], 1)[:, 0]
    q1 = np.take_along_axis(Q, j[:, None] + 1, 1)[:, 0]
    # floor: never binds on sorted curves with the CURVE_EPS spacing (qsh); guards ties left by float32 rounding
    return (zl[j] + (x - q0) * (zl[j + 1] - zl[j]) / np.maximum(q1 - q0, 1e-6)).astype(np.float32)


def z_to_value(z: np.ndarray, Q: np.ndarray, zl: np.ndarray) -> np.ndarray:
    """z (D, ..., C), Q (D, L, C) -> values (D, ..., C); inverse of value_to_z."""
    L = len(zl)
    j = np.clip(np.searchsorted(zl, z) - 1, 0, L - 2)
    extra = z.ndim - 2
    Qb = np.broadcast_to(Q.reshape(Q.shape[:2] + (1,) * extra + Q.shape[2:]), (Q.shape[0], L) + z.shape[1:])
    q0 = np.take_along_axis(Qb, j[:, None], 1)[:, 0]
    q1 = np.take_along_axis(Qb, j[:, None] + 1, 1)[:, 0]
    return (q0 + (z - zl[j]) * (q1 - q0) / (zl[j + 1] - zl[j])).astype(np.float32)


class ForcedMarginal(Protocol):
    """Forced daily marginal of every latent variable for one cell subset (layer 5). `key`/`u` name the scenario
    series and the year index (0..250) whose forcing defines the distribution."""

    def to_latent(self, key: str, u: int, fields: dict[str, np.ndarray],
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """fields tas/tasmax/tasmin/pr (365, C) -> (z (365, NV, C), dry (365, C) bool, zstar (365, C))."""
        ...

    def to_value(self, key: str, u: int, z: np.ndarray) -> dict[str, np.ndarray]:
        """z (365, NV, R, C) -> physical tas/tasmax/tasmin/pr (365, R, C)."""
        ...


class QShiftMarginal:
    """qshift forced monthly quantiles (run_tformer.shift_qhat + the DTR half-range ridge), blended to days.
    curves: key -> (251, 12, NV, L, C) model-space quantiles (K for tas/up/dn, log1p mm/day for pr);
    zl: (NV, L) normal scores of each variable's levels."""

    def __init__(self, curves: dict[str, np.ndarray], zl: np.ndarray, tmode: str = "dtr"):
        self.tmode = tmode
        shapes = {k: a.shape for k, a in curves.items()}
        if len({s for s in shapes.values()}) != 1 or next(iter(shapes.values()))[2] != NV:
            raise ValueError(f"curve shapes {shapes}")
        if zl.shape != (NV, next(iter(shapes.values()))[3]):
            raise ValueError(f"zl {zl.shape}")
        self.curves, self.zl = curves, zl.astype(np.float32)

    def daily(self, key: str, u: int) -> np.ndarray:
        """(365, NV, L, C) strictly increasing day-of-year curves of year u."""
        Q = np.asarray(self.curves[key][u], np.float32)                       # (12, NV, L, C)
        a = BLEND_A.astype(np.float32)[:, None, None, None]
        return strict_curve((1 - a) * Q[MONTH_OF_DOY] + a * Q[BLEND_NB])

    def wet_threshold(self, Qpr: np.ndarray) -> np.ndarray:
        """Qpr (365, L, C) -> z* (365, C) with curve(z*) = log1p(1 mm)."""
        zs = value_to_z(np.full((Qpr.shape[0], Qpr.shape[2]), LN2, np.float32), Qpr, self.zl[I_PR])
        return np.clip(zs, -ZSTAR_CLIP, ZSTAR_CLIP)

    def to_latent(self, key: str, u: int, fields: dict[str, np.ndarray],
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Q = self.daily(key, u)
        x = temp_slots(fields, self.tmode)
        z = np.empty((365, NV, x[0].shape[1]), np.float32)
        for i in range(3):
            z[:, i] = value_to_z(x[i].astype(np.float32), Q[:, i], self.zl[i])
        pr = fields["pr"]
        zstar = self.wet_threshold(Q[:, I_PR])
        wet = pr >= 1.0
        zw = np.maximum(value_to_z(np.log1p(np.maximum(pr, 0.0)).astype(np.float32), Q[:, I_PR], self.zl[I_PR]), zstar)
        # dry: uniform rank in the dry part (0, Phi(z*))
        zd = ndtri(np.clip(rng.random(pr.shape) * ndtr(zstar), 1e-12, 1 - 1e-12))
        z[:, I_PR] = np.where(wet, zw, zd)
        return np.clip(z, -Z_CLIP, Z_CLIP), ~wet, zstar

    def to_value(self, key: str, u: int, z: np.ndarray) -> dict[str, np.ndarray]:
        Q = self.daily(key, u)
        x = [z_to_value(z[:, i], Q[:, i], self.zl[i]) for i in range(NV)]
        zstar = self.wet_threshold(Q[:, I_PR])[:, None, :]
        pr = np.where(z[:, I_PR] >= zstar, np.maximum(np.expm1(x[I_PR]), 1.0), 0.0).astype(np.float32)
        return temp_fields(x[0], x[1], x[2], self.tmode) | {"pr": pr}


def gibbs_dry(z: np.ndarray, dry: np.ndarray, zstar: np.ndarray, update: np.ndarray, rng: np.random.Generator,
              sweeps: int = 3) -> np.ndarray:
    """Censored-latent data augmentation for pr. z (T, C) latent with dry days initialized; dry/update (T, C) bool;
    zstar (T, C). Checkerboard Gibbs under a per-cell AR(1): z_t | z_{t-1}, z_{t+1} ~ N(phi (z_{t-1} + z_{t+1}) /
    (1 + phi^2), (1 - phi^2) / (1 + phi^2)) truncated to (-inf, z*_t]. Returns the updated z (copy)."""
    z = z.copy()
    T = len(z)
    sel = dry & update
    for _ in range(sweeps):
        zc = z - z.mean(0)
        phi = np.clip((zc[1:] * zc[:-1]).mean(0) / np.maximum((zc ** 2).mean(0), 1e-6), 0.0, 0.97).astype(np.float32)
        s = np.sqrt((1 - phi ** 2) / (1 + phi ** 2))
        for parity in (1, 2):
            t = np.arange(parity, T - 1, 2)
            m = phi * (z[t - 1] + z[t + 1]) / (1 + phi ** 2)
            hi = ndtr((zstar[t] - m) / s)
            znew = m + s * ndtri(np.clip(rng.random(m.shape) * hi, 1e-12, 1 - 1e-12))
            z[t] = np.where(sel[t], np.clip(znew, -Z_CLIP, Z_CLIP), z[t])
    return z


# ------------------------------------------------------------------ layer 2: expert features and sufficient statistics
class SeriesFeatures:
    """Expert features of one variable's contiguous daily latent series z (T, C) (T multiple of 365, day 0 = 1 Jan)."""

    def __init__(self, z: np.ndarray):
        if z.shape[0] % 365:
            raise ValueError("series length must be whole years")
        self.z = z
        self.cs = np.concatenate([np.zeros((1, z.shape[1])), np.cumsum(z, axis=0, dtype=np.float64)])
        Y = z.shape[0] // 365
        zy = z.reshape(Y, 365, -1)
        self.mm = np.stack([zy[:, MONTH_OF_DOY == m].mean(1) for m in range(12)], axis=1)   # (Y, 12, C)

    def expert(self, name: str, t: np.ndarray) -> np.ndarray:
        """t (n,) target day indices (>= MAX_LAG) -> (n, C, NF)."""
        kind, ps = EXPERT_KIND[name]
        if kind == "lag":
            return np.stack([self.z[t - p] for p in ps], axis=2)
        if kind == "month":
            y, m = t // 365, MONTH_OF_DOY[t % 365]
            return np.stack([self.mm[y - p, m] for p in ps], axis=2).astype(np.float32)
        return np.stack([((self.cs[t] - self.cs[t - w]) / w) for w in ps], axis=2).astype(np.float32)


def n_params(name: str, gdyn: bool) -> int:
    return 1 + NF + (NF if (gdyn and name == "pd") else 0)


def design(name: str, f: np.ndarray, g: np.ndarray | None) -> np.ndarray:
    """f (n, C, NF), g (n,) standardized Ghat or None -> X (n, C, p) with intercept (+ g * pd features)."""
    cols = [np.ones(f.shape[:2] + (1,), np.float32), f]
    if g is not None and name == "pd":
        cols.append(f * g[:, None, None].astype(np.float32))
    return np.concatenate(cols, axis=2)


@dataclass
class Stats:
    """Per-expert normal-equation sums per (season, cv-fold, variable, cell)."""
    experts: tuple[str, ...]
    n_cells: int
    gdyn: bool
    xtx: dict[str, np.ndarray] = field(default_factory=dict)   # e -> (NS, 2, NV, C, p, p)
    xty: dict[str, np.ndarray] = field(default_factory=dict)   # e -> (NS, 2, NV, C, p)
    yy: np.ndarray | None = None                                # (NS, 2, NV, C)
    n: np.ndarray | None = None                                 # (NS, 2, C) target days per cell

    def __post_init__(self) -> None:
        C = self.n_cells
        for e in self.experts:
            p = n_params(e, self.gdyn)
            self.xtx[e] = np.zeros((NS, 2, NV, C, p, p))
            self.xty[e] = np.zeros((NS, 2, NV, C, p))
        self.yy = np.zeros((NS, 2, NV, C))
        self.n = np.zeros((NS, 2, C))


@dataclass
class Samples:
    """Pooling-fit sample points (same (day, cell) points for all variables)."""
    cell: list = field(default_factory=list)
    season: list = field(default_factory=list)
    fold: list = field(default_factory=list)
    g: list = field(default_factory=list)
    u: list = field(default_factory=list)          # year index (0..250) of the target day
    d: list = field(default_factory=list)          # day of year (0-based) of the target day
    series: list = field(default_factory=list)     # training series index (0 = train[0] incl. hist, 1 = train[1])
    y: list = field(default_factory=list)          # (m, NV)
    X: dict = field(default_factory=dict)          # e -> list of (m, NV, p)
    mem: list = field(default_factory=list)        # `_mf`: (m, MEM_L, NV) latent window of the MEM_L days before
    zs: list = field(default_factory=list)         # `_mf<L>i`: (m, MEM_L + 1) wet thresholds z*, window days + today
    lead: list = field(default_factory=list)       # `_mf<L>l`: (m,) tomorrow wet (1.0) / dry (0.0)

    def cat(self) -> dict[str, np.ndarray]:
        out = {k: np.concatenate(getattr(self, k)) for k in ("cell", "season", "fold", "g", "u", "d", "series", "y")}
        if self.mem:
            out["mem"] = np.concatenate(self.mem)
        if self.zs:
            out["zs"] = np.concatenate(self.zs)
        if self.lead:
            out["lead"] = np.concatenate(self.lead)
        out.update({f"X_{e}": np.concatenate(v) for e, v in self.X.items()})
        return out


def accumulate(st: Stats, smp: Samples, z: np.ndarray, t0: int, gstd: np.ndarray, rate: float,
               rng: np.random.Generator, cell_offset: int, skip_days: set[tuple[int, int]],
               year_mask: np.ndarray | None = None, series_id: int = 0,
               zstar: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Add the targets t0..T-1 of the series z (T, NV, C) (year u = t // 365 of the 251-year timeline) to the
    normal equations; sample pooling points at `rate`. skip_days: (u, doy0) padded calendar days, never targets.
    gstd (251,) standardized Ghat of the series (used only with gdyn). year_mask (251,) bool: pooling points only in
    these years and never on 1 Jan (hybrid: years with cloud forecasts; the draws are unchanged, only masked).
    Returns latent sums for sanity (a)."""
    T, _, C = z.shape
    cs = slice(cell_offset, cell_offset + C)
    feats = [SeriesFeatures(np.ascontiguousarray(z[:, v])) for v in range(NV)]
    lat = {"n": np.zeros(NV), "s1": np.zeros(NV), "s2": np.zeros(NV), "s11": np.zeros(NV), "n11": np.zeros(NV),
           "s15": np.zeros(NV), "big": np.zeros(NV)}
    for u0 in range(t0 // 365, T // 365, 10):
        f = (u0 // 10) % 2
        t = np.arange(max(t0, u0 * 365), min(T, (u0 + 10) * 365))
        keep = np.ones(len(t), bool)
        for su, sd in skip_days:
            keep &= ~((t // 365 == su) & (t % 365 == sd))
        t = t[keep]
        u, d = t // 365, t % 365
        season = SEASON_OF_DOY[d]
        g = gstd[u].astype(np.float32) if st.gdyn else None
        pick = rng.random((len(t), C)) < rate
        if year_mask is not None:
            pick &= (year_mask[u] & (d >= 1))[:, None]
        pi, pc = np.nonzero(pick)
        smp.u.append(u[pi].astype(np.int16))
        smp.d.append(d[pi].astype(np.int16))
        smp.series.append(np.full(len(pi), series_id, np.int8))
        smp.cell.append(pc + cell_offset)
        smp.season.append(season[pi])
        smp.fold.append(np.full(len(pi), f, np.int8))
        smp.g.append(gstd[u][pi].astype(np.float32))
        ys = np.empty((len(pi), NV), np.float32)
        Xs = {e: np.empty((len(pi), NV, n_params(e, st.gdyn)), np.float32) for e in st.experts}
        for v in range(NV):
            y = z[t, v]                                                       # (n, C)
            ys[:, v] = y[pi, pc]
            lat["n"][v] += y.size
            lat["s1"][v] += float(y.sum(dtype=np.float64))
            lat["s2"][v] += float((y.astype(np.float64) ** 2).sum())
            lat["big"][v] += float((np.abs(y) > 1.959964).sum())
            prev = z[t - 1, v]
            lat["s11"][v] += float((y.astype(np.float64) * prev).sum())
            lat["n11"][v] += y.size
            lat["s15"][v] += float((y.astype(np.float64) * z[t - 5, v]).sum())
            for s in range(NS):
                m = season == s
                if not m.any():
                    continue
                st.yy[s, f, v, cs] += (y[m].astype(np.float64) ** 2).sum(0)
            for e in st.experts:
                X = design(e, feats[v].expert(e, t), g)                       # (n, C, p)
                Xs[e][:, v] = X[pi, pc]
                for s in range(NS):
                    m = season == s
                    if not m.any():
                        continue
                    Xm = np.ascontiguousarray(X[m].transpose(1, 0, 2), dtype=np.float64)   # (C, n_s, p)
                    st.xtx[e][s, f, v, cs] += np.matmul(Xm.transpose(0, 2, 1), Xm)
                    st.xty[e][s, f, v, cs] += np.einsum("cnp,nc->cp", Xm, y[m].astype(np.float64))
        for s in range(NS):
            st.n[s, f, cs] += (season == s).sum()
        smp.y.append(ys)
        if MEM_L:   # `_mf`: the MEM_L days before each pooling point, oldest first, in the modelled latent space
            tp = t[pi]
            smp.mem.append(np.stack([z[tp - k, :, pc] for k in range(MEM_L, 0, -1)], 1).astype(np.float32))
            if MEM_ZS:   # `_mf<L>i`: wet thresholds of the window days and of the target day
                if zstar is None:
                    raise ValueError("MEM_ZS needs the series' wet thresholds (zstar)")
                smp.zs.append(np.stack([zstar[tp - k, pc] for k in range(MEM_L, -1, -1)], 1).astype(np.float32))
            if MEM_LEAD:   # `_mf<L>l`: tomorrow wet? (last day of the series: today's flag; ~1/36500 of points)
                tn = np.minimum(tp + 1, T - 1)
                smp.lead.append((z[tn, I_PR, pc] > zstar[tn, pc]).astype(np.float32))
        for e in st.experts:
            smp.X.setdefault(e, []).append(Xs[e])
    return lat


def _solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(A, b[..., None])[..., 0]


def shrink_fit(xtx: np.ndarray, xty: np.ndarray, yy: np.ndarray, n: np.ndarray, n0: float
               ) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell regression shrunk to the cell-set (region) fit. xtx (..., C, p, p), xty (..., C, p), yy (..., C),
    n (..., C) observations per cell. Prior: n0 pseudo-days at the region coefficients with the region's average second
    moment. Returns b (..., C, p) and the residual variance s2 (..., C) of b on the fitting data."""
    p = xtx.shape[-1]
    ridge = 1e-6 * np.eye(p)
    XR, yR = xtx.sum(-3), xty.sum(-2)
    nR = np.maximum(n.sum(-1), 1.0)[..., None, None]
    bR = _solve(XR + ridge, yR)
    Sb = XR / nR
    A = xtx + n0 * Sb[..., None, :, :] + ridge
    rhs = xty + n0 * np.einsum("...pq,...q->...p", Sb, bR)[..., None, :]
    b = _solve(A, rhs)
    return b, np.maximum(rss(b, xtx, xty, yy) / np.maximum(n, 1.0), 1e-3)


def rss(b: np.ndarray, xtx: np.ndarray, xty: np.ndarray, yy: np.ndarray) -> np.ndarray:
    return yy - 2 * (b * xty).sum(-1) + np.einsum("...p,...pq,...q->...", b, xtx, b)


@dataclass
class ExpertFit:
    b: np.ndarray        # (NS, NV, C, p)   fitted on all training targets
    s2: np.ndarray       # (NS, NV, C)
    b_cv: np.ndarray     # (2, NS, NV, C, p)  b_cv[f] fitted WITHOUT fold f (predicts fold f)
    s2_cv: np.ndarray    # (2, NS, NV, C)
    ll_heldout: np.ndarray   # (NV,) cross-fitted mean Gaussian log-lik per target day (nats)


def fit_experts(st: Stats, n0: float) -> dict[str, ExpertFit]:
    out = {}
    for e in st.experts:
        X, Y = st.xtx[e], st.xty[e]
        nn = np.broadcast_to(st.n[:, :, None], st.yy.shape)                   # (NS, 2, NV, C)
        b, s2 = shrink_fit(X.sum(1), Y.sum(1), st.yy.sum(1), nn.sum(1), n0)
        b_cv, s2_cv = [], []
        ll, cnt = np.zeros(NV), np.zeros(NV)
        for f in (0, 1):
            o = 1 - f
            bf, s2f = shrink_fit(X[:, o], Y[:, o], st.yy[:, o], nn[:, o], n0)
            r = rss(bf, X[:, f], Y[:, f], st.yy[:, f])                         # (NS, NV, C) held-out
            ll += (-0.5 * (nn[:, f] * np.log(2 * np.pi * s2f) + r / s2f)).sum((0, 2))
            cnt += nn[:, f].sum((0, 2))
            b_cv.append(bf)
            s2_cv.append(s2f)
        out[e] = ExpertFit(b, s2, np.stack(b_cv), np.stack(s2_cv), ll / np.maximum(cnt, 1))
    return out


def ll_climatology(st: Stats) -> np.ndarray:
    """(NV,) mean log-lik of N(0, 1) on all targets (the no-dynamics reference)."""
    n = st.n.sum()
    return -0.5 * np.log(2 * np.pi) - 0.5 * st.yy.sum((0, 1, 3)) / n


# ------------------------------------------------------------------ layer 3: pooling
def pool_nll(params: np.ndarray, mu: np.ndarray, s2: np.ndarray, y: np.ndarray, g: np.ndarray, rule: str,
             gdyn: bool) -> tuple[float, np.ndarray]:
    """mu, s2 (n, E), y (n,), g (n,). params = theta (E) [+ beta (E)]. Returns mean NLL and its gradient."""
    E = mu.shape[1]
    th = params[:E]
    be = params[E:] if gdyn else np.zeros(E)
    eta = th[None] + be[None] * g[:, None]                                    # (n, E)
    if rule == "llp":
        a = np.exp(eta) / s2
        P = a.sum(1)
        m = (a * mu).sum(1) / P
        r = y - m
        nll = 0.5 * np.log(2 * np.pi) - 0.5 * np.log(P) + 0.5 * P * r ** 2
        dA = -0.5 / P[:, None] + 0.5 * r[:, None] ** 2 - r[:, None] * (mu - m[:, None])
        gth = (a * dA).mean(0)
    else:
        eta = eta - eta.max(1, keepdims=True)
        pi = np.exp(eta)
        pi /= pi.sum(1, keepdims=True)
        lc = -0.5 * np.log(2 * np.pi * s2) - 0.5 * (y[:, None] - mu) ** 2 / s2 + np.log(np.maximum(pi, 1e-300))
        mx = lc.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(lc - mx).sum(1))
        nll = -lse
        resp = np.exp(lc - lse[:, None])
        gth = -(resp - pi).mean(0) + 1e-4 * th
        dA = -(resp - pi)
        a = np.ones_like(dA)
    grad = [gth]
    if gdyn:
        gb = (a * dA * g[:, None]).mean(0) if rule == "llp" else (dA * g[:, None]).mean(0)
        grad.append(gb)
    val = float(nll.mean()) + (5e-5 * float((th ** 2).sum()) if rule == "lin" else 0.0)
    return val, np.concatenate(grad)


def fit_pool(mu: np.ndarray, s2: np.ndarray, y: np.ndarray, g: np.ndarray, rule: str, gdyn: bool
             ) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns theta (E,), beta (E,), mean NLL at the optimum."""
    E = mu.shape[1]
    x0 = np.r_[np.full(E, np.log(1.0 / E) if rule == "llp" else 0.0), np.zeros(E if gdyn else 0)]
    bounds = [(-15.0, 5.0)] * E + [(-5.0, 5.0)] * (E if gdyn else 0)
    res = optimize.minimize(pool_nll, x0, args=(mu, s2, y, g, rule, gdyn), jac=True, method="L-BFGS-B",
                            bounds=bounds, options={"maxiter": 300})
    th = res.x[:E]
    be = res.x[E:] if gdyn else np.zeros(E)
    return th, be, float(res.fun)


def pooled_moments(params_th: np.ndarray, params_be: np.ndarray, mu: np.ndarray, s2: np.ndarray, g: np.ndarray,
                   rule: str) -> tuple[np.ndarray, np.ndarray]:
    """Pooled predictive mean / variance at sample points (n,)."""
    eta = params_th[None] + params_be[None] * g[:, None]
    if rule == "llp":
        a = np.exp(eta) / s2
        P = a.sum(1)
        return (a * mu).sum(1) / P, 1.0 / P
    pi = np.exp(eta - eta.max(1, keepdims=True))
    pi /= pi.sum(1, keepdims=True)
    m = (pi * mu).sum(1)
    return m, np.maximum((pi * (s2 + mu ** 2)).sum(1) - m ** 2, 1e-6)


def nearest_corr_chol(R: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((R + R.T) / 2)
    R2 = (V * np.maximum(w, 1e-3)) @ V.T
    d = np.sqrt(np.diag(R2))
    return np.linalg.cholesky(R2 / d[:, None] / d[None])


# ------------------------------------------------------------------ simulation
@dataclass
class SimParams:
    """Per-cell parameters of one cell chunk (C cells)."""
    experts: tuple[str, ...]
    rule: str                       # llp | lin
    gdyn: bool
    b: dict[str, np.ndarray]        # e -> (NS, NV, C, p)
    s2: dict[str, np.ndarray]       # e -> (NS, NV, C)
    theta: np.ndarray               # (NS, NV, C, E)
    beta: np.ndarray                # (NS, NV, C, E)
    chol: np.ndarray                # (NS, C, NV, NV)
    fstat: np.ndarray | None = None  # (NS, C, 2 * NV) `_fmw`: per-cell sd / skew of the whitened residual
    het: np.ndarray | None = None    # (NS, C, NV, 3) `_hs`: (a, E[z_prev^2], b) state-dependent scale; b = `_hsm`
                                     # odd mean term b * z_prev |z_prev| (0 without --het-mean)
    mfeat: np.ndarray | None = None  # (C, 3) `_mf<L>cf`: the cell's rain-persistence features for the memory flow


def _eff_b(b: np.ndarray, g: float) -> np.ndarray:
    """(NS, NV, C, p) -> effective (NS, NV, C, 1 + NF) at standardized Ghat g (pd gdyn interactions folded in)."""
    if b.shape[-1] == 1 + NF:
        return b
    out = b[..., :1 + NF].copy()
    out[..., 1:] += g * b[..., 1 + NF:]
    return out


def year_params(sp: SimParams, g: float) -> dict[str, np.ndarray]:
    """Per-season parameters for one simulated year (Ghat enters only with gdyn)."""
    E = len(sp.experts)
    eta = sp.theta + sp.beta * g                                              # (NS, NV, C, E)
    beff = [_eff_b(sp.b[e], g).astype(np.float32) for e in sp.experts]
    s2 = np.stack([sp.s2[e] for e in sp.experts], axis=-1).astype(np.float32)  # (NS, NV, C, E)
    if sp.rule == "llp":
        a = np.exp(eta) / s2
        P = a.sum(-1)
        al = a / P[..., None]
        c0 = sum(al[..., i] * beff[i][..., 0] for i in range(E))              # (NS, NV, C)
        Ck = np.concatenate([al[..., i, None] * beff[i][..., 1:] for i in range(E)], axis=-1)   # (NS, NV, C, K)
        out = {"c0": c0.astype(np.float32), "Ck": np.ascontiguousarray(Ck.transpose(0, 3, 1, 2), np.float32),
               "sig": (1.0 / np.sqrt(P)).astype(np.float32)}
        if FLOW is not None:   # `_fm` conditioning needs each expert's own mean and variance
            out["b"] = [np.ascontiguousarray(x.transpose(0, 3, 1, 2)) for x in beff]          # (NS, p, NV, C)
            out["ls"] = np.ascontiguousarray(np.log(s2 * P[..., None]).transpose(0, 3, 1, 2), np.float32)  # (NS, E, NV, C)
        return out
    pi = np.exp(eta - eta.max(-1, keepdims=True))
    pi /= pi.sum(-1, keepdims=True)
    cum = np.cumsum(pi, axis=-1)[..., :-1]                                    # (NS, NV, C, E-1)
    return {"b": [np.ascontiguousarray(x.transpose(0, 3, 1, 2)) for x in beff],   # (NS, p, NV, C)
            "sd": np.ascontiguousarray(np.sqrt(s2).transpose(0, 3, 1, 2), np.float32),   # (NS, E, NV, C)
            "cum": np.ascontiguousarray(cum.transpose(0, 3, 1, 2), np.float32)}   # (NS, E-1, NV, C)


LAG_INDEX = {"pd": (0, 3), "sd": (3, 6), "sl": (6, 9)}
LAGS = np.array([1, 2, 3, 365, 730, 1095, 730, 1460, 3650])
RM_W = np.array(EXPERT_KIND["rm"][1])
RING = MAX_LAG + 1


RUN_MAX = 60   # run-length histogram: bins 1..RUN_MAX-1, last bin = >= RUN_MAX


def run_length_hist(d: np.ndarray) -> np.ndarray:
    """d (T, N) bool -> histogram (RUN_MAX + 1,) of the lengths of runs of True within the block (bin 0 unused)."""
    pad = np.zeros((1, d.shape[1]), np.int8)
    ch = np.diff(np.concatenate([pad, d.astype(np.int8), pad]), axis=0).T      # (N, T + 1)
    s = np.nonzero(ch == 1)[1]
    e = np.nonzero(ch == -1)[1]
    return np.bincount(np.minimum(e - s, RUN_MAX), minlength=RUN_MAX + 1).astype(np.float64)


def phys_sums(tas: np.ndarray, pr: np.ndarray) -> dict[str, float]:
    """Physical persistence sums of one year (365 days, N series): wet fraction, P(wet | wet), lag-1 autocorrelation
    of tas anomalies from each month's own mean."""
    wet = pr >= 1.0
    out = {"days": float(wet.size), "wet": float(wet.sum()), "ww": float((wet[1:] & wet[:-1]).sum()),
           "wprev": float(wet[:-1].sum()), "txy": 0.0, "txy5": 0.0, "txx": 0.0,
           "tas_ymax": float(tas.max(0).astype(np.float64).sum()), "tas_ymin": float(tas.min(0).astype(np.float64).sum()),
           "n_series": float(tas.shape[1])}
    out["dry_runs"] = run_length_hist(~wet)
    out["wet_runs"] = run_length_hist(wet)
    lp = np.log1p(np.maximum(pr, 0.0)).astype(np.float64)
    ww = wet[1:] & wet[:-1]
    x0, x1 = lp[:-1][ww], lp[1:][ww]
    out.update(iw_n=float(ww.sum()), iw_s0=float(x0.sum()), iw_s1=float(x1.sum()), iw_s00=float((x0 * x0).sum()),
               iw_s11=float((x1 * x1).sum()), iw_s01=float((x0 * x1).sum()))
    for m in range(12):
        a = tas[MONTH_OF_DOY == m].astype(np.float64)
        a = a - a.mean(0)
        out["txy"] += float((a[1:] * a[:-1]).sum())
        out["txy5"] += float((a[5:] * a[:-5]).sum()) * len(a) / (len(a) - 5)
        out["txx"] += float((a ** 2).sum())
    return out


# ------------------------------------------------------------------ `_mc2`: 2nd-order Markov wet/dry occurrence
OCC_PRIOR = 4.0     # pseudo-days per (season, state), Beta prior centred on the cell-season wet fraction


def occ_counts(pr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pr (Y, 365, C) CONTIGUOUS years -> wet-tomorrow counts k and state counts n, (NS, 4, C); state =
    2 * wet[t-2] + wet[t-1], season of day t; wet = pr >= 1 mm."""
    C = pr.shape[-1]
    w = (pr >= 1.0).reshape(-1, C)
    se = np.tile(SEASON_OF_DOY, pr.shape[0])[2:]
    st = 2 * w[:-2].astype(np.int8) + w[1:-1]
    y = w[2:]
    k, n = np.zeros((NS, 4, C)), np.zeros((NS, 4, C))
    for s in range(NS):
        ms = se == s
        for q in range(4):
            m = (st[ms] == q)
            n[s, q] = m.sum(0)
            k[s, q] = (m & y[ms]).sum(0)
    return k, n


def occ_logits(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(NS, 4, C) counts -> logit P(wet | state), shrunk to the cell-season wet fraction."""
    wf = k.sum(1, keepdims=True) / np.maximum(n.sum(1, keepdims=True), 1.0)
    p = (k + OCC_PRIOR * wf) / (n + OCC_PRIOR)
    return logit(np.clip(p, 1e-4, 1 - 1e-4)).astype(np.float32)


def mc2_wet_fraction(p: np.ndarray) -> np.ndarray:
    """p (..., 4) P(wet | state = 2 w[t-2] + w[t-1]) -> stationary wet fraction of the 2nd-order chain. Closed form
    of the pair-state balance (pi01 = pi10 = 1): pi00 = (1 - p10) / p00, pi11 = p01 / (1 - p11)."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    pi00 = (1 - p[..., 2]) / p[..., 0]
    pi11 = p[..., 1] / (1 - p[..., 3])
    return (1 + pi11) / (pi00 + 2 + pi11)


def mc2_shift(L: np.ndarray, target: np.ndarray, iters: int = 30) -> np.ndarray:
    """L (..., 4) logits, target (...) wet fraction -> logit shift d with stationary wet fraction(L + d) = target."""
    lo, hi = np.full(target.shape, -20.0), np.full(target.shape, 20.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = mc2_wet_fraction(expit(L + mid[..., None])) < target
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ `_bc`: per-cell daily-field correction (temperatures)
# mvx's per-cell climatology error on held-out SSP1-2.6 is mostly a static offset that its in-sample recon of the TRAINING
# SSPs shows too (journal 2026-12-02 07:06: error-map corr 0.54-0.81 on temperature indices, shuffled |r| <= 0.07).
# Collect (recon of a training SSP): per year, cell, month and temperature variable, the mean of the coldest 10 % of
# that month's days, of all days, and of the warmest 10 %, for the truth and for the simulation (averaged over
# realizations; same estimator on both). Apply: each simulated day gets w * delta interpolated at its rank within its
# month (band centres 0.05 / 0.5 / 0.95). Acts on the DAILY fields before the indices are computed (rule 2).
BC_VARS = ("tas", "tasmax", "tasmin")
BC_P = np.array([0.05, 0.5, 0.95])
BC_TAIL = 0.10


def bc_band_stats(x: np.ndarray) -> np.ndarray:
    """x (365, N) daily values of one year -> (12, 3, N): per month, mean of the lowest 10 % of days, of all days,
    and of the highest 10 % (at least one day each)."""
    out = np.empty((12, 3, x.shape[1]), np.float64)
    for m in range(12):
        a = np.sort(x[MONTH_OF_DOY == m].astype(np.float64), axis=0)
        k = max(1, int(round(BC_TAIL * len(a))))
        out[m] = (a[:k].mean(0), a.mean(0), a[-k:].mean(0))
    return out


def bc_apply(f: dict[str, np.ndarray], delta: np.ndarray, w: float | np.ndarray) -> dict[str, np.ndarray]:
    """f var -> (365, R, C); delta (12, 3 bands, 3 BC_VARS, C) truth - sim -> corrected fields. Each day's shift is
    delta interpolated at its rank within its month (per realization and cell); then tasmin <= tas <= tasmax."""
    out = dict(f)
    wv = np.broadcast_to(np.asarray(w, np.float64), (len(BC_VARS),))   # one weight, or one per BC_VARS entry
    for j, v in enumerate(BC_VARS):
        if wv[j] == 0.0:
            continue
        x = f[v].astype(np.float32).copy()
        for m in range(12):
            sel = MONTH_OF_DOY == m
            a = x[sel]                                                   # (nd, R, C)
            p = (np.argsort(np.argsort(a, 0), 0) + 0.5) / a.shape[0]
            d = delta[m, :, j]                                           # (3, C)
            prof = lambda q: np.where(q < BC_P[1],   # noqa: E731
                                      d[0] + np.clip((q - BC_P[0]) / (BC_P[1] - BC_P[0]), 0.0, 1.0) * (d[1] - d[0]),
                                      d[1] + np.clip((q - BC_P[1]) / (BC_P[2] - BC_P[1]), 0.0, 1.0) * (d[2] - d[1]))
            shift = prof(p)
            qg = (np.arange(a.shape[0]) + 0.5) / a.shape[0]
            shift = shift + (d[1] - prof(qg[:, None]).mean(0))      # monthly mean shift = the measured mean offset
            x[sel] = a + wv[j] * shift
        out[v] = x
    out["tasmax"] = np.maximum(out["tasmax"], out["tas"])
    out["tasmin"] = np.minimum(out["tasmin"], out["tas"])
    return out


# `_bcp` (wet-day amount correction): the same recon logic as `_bc`, multiplicative, for pr on wet days only (>= 1 mm,
# occurrence untouched). Per cell x month: truth / sim ratio of the mean wet-day amount and of the mean of the wettest
# 10 % wet days, measured on in-sample recons of the training SSPs (gate 2026-12-02: the Rx5day per-cell error of the
# recon predicts the held-out one, r 0.70; R95p / R10mm do not transfer). Applied as a log-factor at each wet day's rank
# among that month's wet days: the wettest 10 % by the top ratio, the rest so the mean ratio is exact; wet days >= 1 mm.
BCP_WET = 1.0
BCP_LOGCLIP = float(np.log(2.0))


def bcp_band_stats(x: np.ndarray) -> np.ndarray:
    """x (365, N) daily pr (mm/day) -> (12, 2, N): per month, mean wet-day amount and mean of the wettest 10 % of wet
    days (at least one); NaN where a month has no wet day."""
    out = np.full((12, 2, x.shape[1]), np.nan, np.float64)
    for m in range(12):
        a = x[MONTH_OF_DOY == m].astype(np.float64)
        wet = a >= BCP_WET
        n = wet.sum(0)
        ok = n > 0
        out[m, 0, ok] = (np.where(wet, a, 0.0).sum(0)[ok] / n[ok])
        s = np.sort(np.where(wet, a, 0.0), axis=0)[::-1]            # wet amounts first, descending
        k = np.maximum(1, np.round(0.10 * n).astype(int))
        cs = np.cumsum(s, axis=0)
        top = np.take_along_axis(cs, (k - 1)[None], 0)[0] / k
        out[m, 1, ok] = top[ok]
    return out


def bcp_apply(pr: np.ndarray, logr: np.ndarray, w: float) -> np.ndarray:
    """pr (365, R, C) mm/day; logr (12, 2, C) log truth/sim (mean wet, wettest 10 %) -> corrected pr. Per realization x
    cell x month the wettest 10 % of wet days are scaled by the top-band ratio and the other wet days by the factor that
    makes the month's mean wet amount scale by the mean-band ratio (both exact on the sim itself; factors ** w). Dry
    days and the wet/dry pattern are unchanged; wet days stay >= 1 mm."""
    x = pr.astype(np.float32).copy()
    for m in range(12):
        sel = MONTH_OF_DOY == m
        a = x[sel].astype(np.float64)                                  # (nd, R, C)
        wet = a >= BCP_WET
        nw = wet.sum(0)
        if not nw.any():
            continue
        r = np.argsort(np.argsort(np.where(wet, a, -np.inf), 0), 0) - (a.shape[0] - nw)   # rank among wet days
        k = np.maximum(1, np.round(0.10 * nw))
        top = wet & (r >= nw - k)
        s_all, s_top = np.where(wet, a, 0.0).sum(0), np.where(top, a, 0.0).sum(0)
        f_mid, f_top = np.exp(logr[m, 0]), np.exp(logr[m, 1])          # (C,)
        s_lo = s_all - s_top
        with np.errstate(divide="ignore", invalid="ignore"):
            f_lo = np.where(s_lo > 0, (f_mid * s_all - f_top * s_top) / s_lo, f_mid)
        f_lo = np.clip(f_lo, 0.5, 2.0)
        fac = np.where(top, f_top, f_lo) ** w
        x[sel] = np.where(wet, np.maximum(a * fac, BCP_WET), a).astype(np.float32)
    return x


# `_bcz` (freezing anchor): melting snow pins daily tasmax at 0 °C (truth: the pile-up stays at +0.25 °C after 5.45 K of
# warming, journal 2026-12-02 ~10:00), so a uniform shift moves it off the threshold ID / FD count. Instead of shifting,
# anchor the FREQUENCY: per realization x cell x month, the share of days below 0 °C becomes the uncorrected sim's share
# + w * (truth - sim share measured on in-sample recon of the training SSPs). Done by a monotone piecewise-linear remap
# in a rank window around the target rank, so only days near the threshold move. Acts on daily fields (rule 2).
FZ_VARS = ("tasmax", "tasmin")
FZ_T0 = 273.15
FZ_HW = 0.15


def fz_fraction(x: np.ndarray) -> np.ndarray:
    """x (365, N) Kelvin -> (12, N) share of days below 0 °C per month."""
    return np.stack([(x[MONTH_OF_DOY == m] < FZ_T0).mean(0) for m in range(12)])


def fz_apply(f: dict[str, np.ndarray], f0: dict[str, np.ndarray], dfz: np.ndarray, w: float) -> dict[str, np.ndarray]:
    """f (current, e.g. after bc_apply) / f0 (uncorrected) var -> (365, R, C); dfz (12, 2 FZ_VARS, C) truth - sim share
    of days below 0 °C. Remap values in the rank window [pt - FZ_HW, pt + FZ_HW] so the value at the target rank pt
    becomes 0 °C (clipped inside the window's value range); outside the window nothing moves. Then tasmin <= tas <= tasmax."""
    out = dict(f)
    for j, v in enumerate(FZ_VARS):
        x = f[v].astype(np.float32).copy()
        for m in range(12):
            sel = MONTH_OF_DOY == m
            a = x[sel].astype(np.float64)                                # (nd, R, C)
            nd = a.shape[0]
            p0 = (f0[v][sel] < FZ_T0).mean(0)                            # (R, C) uncorrected share
            pt = np.clip(p0 + w * dfz[m, j][None, :], 0.0, 1.0)
            pc = (a < FZ_T0).mean(0)
            srt = np.sort(a, 0)
            qv = lambda q: np.take_along_axis(   # noqa: E731  value at rank q (linear between order statistics)
                srt, np.clip(np.floor(q * nd - 0.5), 0, nd - 1).astype(int)[None], 0)[0] * (1 - _fr(q, nd)) + \
                np.take_along_axis(srt, np.clip(np.floor(q * nd - 0.5) + 1, 0, nd - 1).astype(int)[None], 0)[0] * _fr(q, nd)
            vt, vlo, vhi = qv(pt), qv(np.clip(pt - FZ_HW, 0, 1)), qv(np.clip(pt + FZ_HW, 0, 1))
            lo_edge = srt[0] - 1.0                                       # window reaching the bottom: anchor below min
            hi_edge = srt[-1] + 1.0
            vlo = np.where(pt - FZ_HW <= 0, lo_edge, vlo)
            vhi = np.where(pt + FZ_HW >= 1, hi_edge, vhi)
            vt = np.where(pt <= 0, srt[0] - 1e-3, np.where(pt >= 1, srt[-1] + 1e-3, vt))
            T = np.clip(FZ_T0, vlo + 1e-3, vhi - 1e-3)
            act = (np.abs(pc - pt) * nd >= 0.5) & (vhi - vlo > 2e-3)
            dl = np.maximum(vt - vlo, 1e-6)
            dh = np.maximum(vhi - vt, 1e-6)
            y = np.where(a <= vt, vlo + (a - vlo) * (T - vlo) / dl, T + (a - vt) * (vhi - T) / dh)
            inwin = (a >= vlo) & (a <= vhi) & act[None]
            x[sel] = np.where(inwin, y, a).astype(np.float32)
        out[v] = x
    out["tasmax"] = np.maximum(out["tasmax"], out["tas"])
    out["tasmin"] = np.minimum(out["tasmin"], out["tas"])
    return out


def _fr(q: np.ndarray, nd: int) -> np.ndarray:
    k = q * nd - 0.5
    return np.clip(k - np.floor(k), 0.0, 1.0) * ((k >= 0) & (k <= nd - 1))


# `_wt` (WGEN wet-state temperature, Richardson 1981): truth SSP1-2.6 wet days (pr >= 1 mm) are warmer than dry days by
# a median +2.4 K in DJF and +0.25 K in JJA, with a smaller half-range up (−0.1 to −0.2 K); mvx: ~0 (rain and
# temperature drawn independently; journal 2026-12-02 ~10:20). Per cell x month x temperature slot, beta = E[z | wet] −
# E[z | dry] on the training latents (raw marginal space); the simulator sets z' = sqrt(1 − beta² p(1 − p)) z +
# beta (wet − p), p = that day's forced wet probability, so each slot keeps mean 0 / variance 1 (marginals and per-day
# indices unchanged to first order) and gains the measured wet-dry contrast.
WT_K0 = 30.0   # shrinkage pseudo-count of the wet-dry difference towards 0 (per cell x month)


def wt_sums(z: np.ndarray, dry: np.ndarray) -> dict[str, np.ndarray]:
    """z (Y*365, NV, c) raw latents, dry (Y*365, c) bool -> per month sums over wet / dry days of the 3 temperature
    slots: sw, sd (12, 3, c), nw, nd (12, c)."""
    mo = np.tile(MONTH_OF_DOY, z.shape[0] // 365)
    out = {k: np.zeros((12, 3, z.shape[2])) for k in ("sw", "sd")} | {k: np.zeros((12, z.shape[2])) for k in ("nw", "nd")}
    for m in range(12):
        sel = mo == m
        w = ~dry[sel]
        zt = z[sel, :3].astype(np.float64)
        out["sw"][m] = (zt * w[:, None]).sum(0)
        out["sd"][m] = (zt * ~w[:, None]).sum(0)
        out["nw"][m], out["nd"][m] = w.sum(0), (~w).sum(0)
    return out


def wt_finish(s: dict[str, np.ndarray]) -> np.ndarray:
    """Summed wt_sums -> beta (12, 3, c): wet-dry latent mean difference, pooled with the neighbouring months
    (circular 3-month window), shrunk by n_eff / (n_eff + WT_K0), clipped to |beta| <= 1.5."""
    pool = lambda a: a + np.roll(a, 1, 0) + np.roll(a, -1, 0)   # noqa: E731
    sw, sd, nw, nd = pool(s["sw"]), pool(s["sd"]), pool(s["nw"]), pool(s["nd"])
    diff = sw / np.maximum(nw, 1)[:, None] - sd / np.maximum(nd, 1)[:, None]
    neff = (nw * nd / np.maximum(nw + nd, 1))[:, None]
    return np.clip(diff * neff / (neff + WT_K0), -1.5, 1.5).astype(np.float32)


def wt_apply(zv: np.ndarray, wet: np.ndarray, wd: np.ndarray, beta: np.ndarray, w: float) -> np.ndarray:
    """zv (365, NV, R, C) marginal-space latents, wet (365, R, C), wd (365, C) forced wet probability, beta (12, 3, C)."""
    out = zv.copy()
    b = w * beta[MONTH_OF_DOY]                                               # (365, 3, C)
    p = np.clip(wd.astype(np.float64), 0.0, 1.0)[:, None, None, :]           # (365, 1, 1, C)
    a = np.sqrt(np.clip(1.0 - b[:, :, None, :] ** 2 * p * (1 - p), 0.05, 1.0))
    out[:, :3] = np.clip(a * zv[:, :3] + b[:, :, None, :] * (wet[:, None].astype(np.float64) - p), -Z_CLIP, Z_CLIP)
    return out


def simulate(sp: SimParams, marg: ForcedMarginal, key: str, us: range, init: np.ndarray, g_years: np.ndarray,
             n_real: int, rng: np.random.Generator, index_fn: Callable[[dict, dict | None, int], dict[str, np.ndarray]],
             occ: np.ndarray | None = None, dump: dict | None = None, tcpl: np.ndarray | None = None,
             ty: np.ndarray | None = None, ty_rng: np.random.Generator | None = None,
             bc: tuple[np.ndarray, float] | None = None, bc_truth: dict[str, np.ndarray] | None = None,
             bcz: tuple[np.ndarray, float] | None = None, wt: tuple[np.ndarray, float] | None = None,
             bcp: tuple[np.ndarray, float] | None = None
             ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """bc (delta (12, 3, 3, C), weight): `_bc` daily-field correction. bc_truth var -> (len(us), 365, C) truth of a
    TRAINING target (recon only): collect the `_bc` band stats into diag["bc_sim"] / diag["bc_truth"] (Y, 12, 3, 3, C).
    dump {"k": K}: also collect the daily fields of the first K realizations (dump[var] -> list of (365, K, C)).
    Simulate n_real realizations of the cell chunk for the years `us` of `key`, starting every realization from
    the same real latent history init (INIT_DAYS, NV, C). Returns (sum over realizations of each index (len(us), C),
    diagnostic sums). index_fn(fields var -> (D, N), prev 4-day fields or None, year index) -> index -> (N,).
    occ (NS, 4, C) logits (`_mc2`): wet/dry occurrence from the 2nd-order chain, shifted per day so its stationary wet
    fraction equals the marginal's; the pr latent then only gives the wet-day intensity rank (ndtr(z))."""
    if init.shape[0] != INIT_DAYS:
        raise ValueError(f"init needs {INIT_DAYS} days, got {init.shape}")
    C = init.shape[2]
    R = n_real
    ring = np.empty((RING, NV, R, C), np.float32)
    for t in range(INIT_DAYS):
        ring[t % RING] = init[t][:, None, :]
    t = INIT_DAYS
    rsum = np.stack([init[-w:].sum(0, dtype=np.float64) for w in RM_W])[:, :, None, :].repeat(R, 2)   # (3, NV, R, C)
    mring = None
    if MEMFLOW is not None and (MEMFLOW_CONS or MEMFLOW_I):   # training-consistent latents for the memory window
        if occ is None:
            raise ValueError("--memflow-cons / --memflow-int need an external occurrence chain (--occ)")
        nch = NV + 1 if MEMFLOW_I else NV                                     # `_mf<L>i`: + wet-flag channel
        mring = np.zeros((MEMFLOW_L, nch, R, C), np.float32)
        zs0 = ndtri(np.clip(1.0 - marg.wet_daily(key, us[0]), 1e-12, 1 - 1e-12))   # (365, C) burn-in thresholds
        for k in range(MEMFLOW_L):
            day = INIT_DAYS - MEMFLOW_L + k
            mring[(t - MEMFLOW_L + k) % MEMFLOW_L, :NV] = init[day][:, None, :]
            if MEMFLOW_I:
                mring[(t - MEMFLOW_L + k) % MEMFLOW_L, NV] = (init[day][I_PR] > zs0[day % 365])[None, :]
    mm = np.zeros((3, 12, NV, R, C), np.float32)                              # month means of the last 3 years
    init_y = init.reshape(INIT_DAYS // 365, 365, NV, C)
    n_init_y = INIT_DAYS // 365
    for k in range(3):
        yabs = n_init_y - 1 - k
        for m in range(12):
            mm[yabs % 3, m] = init_y[yabs][MONTH_OF_DOY == m].mean(0)[:, None, :]
    experts = sp.experts
    E = len(experts)
    acc: dict[str, np.ndarray] = {}
    diag = {"lat_s1": np.zeros(NV), "lat_s2": np.zeros(NV), "lat_s11": np.zeros(NV), "lat_s15": np.zeros(NV),
            "lat_n": 0.0, "lat_n11": 0.0, "lat_n15": 0.0}
    prev_fields = None
    zy = np.empty((365, NV, R, C), np.float32)
    month_end = np.r_[MONTH_OF_DOY[1:] != MONTH_OF_DOY[:-1], True]
    wet_y = np.zeros((365, R, C), bool) if occ is not None else None
    ostate = None
    wet_next = ost_next = None   # `_mf<L>l`: the chain stepped one day ahead
    ty_prev = None
    if ty is not None and ty_rng is None:
        raise ValueError("ty needs its own ty_rng")
    if CRN:   # `_crn`: same two draws from rng in every arm, then independent streams
        orng = np.random.default_rng(int(rng.integers(2 ** 63)))   # wet/dry chain
        xrng = np.random.default_rng(int(rng.integers(2 ** 63)))   # memory-flow seeds, dry-day latent coding
    else:
        orng = xrng = rng
    ci = np.arange(C)[None, :]
    for yi, u in enumerate(us):
        yabs = n_init_y + yi
        P = year_params(sp, float(g_years[yi]))
        if mring is not None:
            wdy = marg.wet_daily(key, u)                                      # (365, C) forced wet probability
        if occ is not None:
            Ly, eta = occ_year(occ, marg, key, u, orng, R)
            if ostate is None and isinstance(occ, OccModel):
                ostate = np.zeros((R, C), np.int64)                           # start dry (Jan 2015 is burn-in)
            elif ostate is None:                                              # mc2: as before
                w0 = orng.random((2, R, C)) < marg.wet_daily(key, u)[0][None, None, :]
                ostate = 2 * w0[0].astype(np.int64) + w0[1]
        for d in range(365):
            if occ is not None:
                if wet_next is None:
                    wet_y[d], ostate = occ_step(occ, Ly, eta, d, ostate, orng)
                else:
                    wet_y[d], ostate = wet_next, ost_next
                if MEMFLOW_LEAD:   # tomorrow's draw (31 Dec -> 1 Jan uses December's transition probabilities)
                    wet_next, ost_next = occ_step(occ, Ly, eta, min(d + 1, 364), ostate, orng)
            s = int(SEASON_OF_DOY[d])
            m = int(MONTH_OF_DOY[d])
            if d == 0 or MONTH_OF_DOY[d - 1] != m:
                smf = np.stack([mm[(yabs - k) % 3, m] for k in (1, 2, 3)])    # (3, NV, R, C)
            lag = ring[(t - LAGS) % RING]                                     # (9, NV, R, C)
            parts = []
            for e in experts:
                kind = EXPERT_KIND[e][0]
                if kind == "lag":
                    a, b_ = LAG_INDEX[e]
                    parts.append(lag[a:b_])
                elif kind == "month":
                    parts.append(smf)
                else:
                    parts.append((rsum / RM_W[:, None, None, None]).astype(np.float32))
            if ANTITHETIC:   # `_anti`: realizations r and r + R/2 use opposite latent innovations
                h = rng.standard_normal((NV, R // 2, C), dtype=np.float32)
                noise = np.concatenate([h, -h], axis=1)
            else:
                noise = rng.standard_normal((NV, R, C), dtype=np.float32)
            eps = np.einsum("cvw,wrc->vrc", sp.chol[s], noise)
            if MEMFLOW is not None and not MEMFLOW_I:   # `_mf`: pr innovation from the memory flow (past MEM_L latents + today's temps)
                Lm = MEMFLOW_L
                win = (ring[(t - np.arange(Lm, 0, -1)) % RING] if mring is None   # (L, NV, R, C), oldest first
                       else mring[(t - np.arange(Lm, 0, -1)) % Lm])
                win = np.ascontiguousarray(win.transpose(2, 3, 0, 1)).reshape(R * C, Lm, NV)
                if MEMFLOW_RAIN:
                    win = np.ascontiguousarray(win[:, :, I_PR:])
                xc = (np.ascontiguousarray(np.broadcast_to(MEMFLOW_DOY[d], (R * C, 2))) if MEMFLOW_NOXC
                      else np.concatenate([np.moveaxis(eps[:I_PR], 0, -1).reshape(R * C, I_PR),
                                           np.broadcast_to(MEMFLOW_DOY[d], (R * C, 2))], 1))
                e_mf = MEMFLOW.sample(win, xc, seed=int(xrng.integers(2 ** 31))).reshape(R, C)
                if MEMFLOW_W < 1.0:   # `_mf<L>w<w>`: shrink toward the copula draw (independent mix, unit variance kept)
                    e_mf = np.sqrt(MEMFLOW_W) * e_mf + np.sqrt(1.0 - MEMFLOW_W) * eps[I_PR]
                eps[I_PR] = e_mf
                if MEMFLOW_MM:   # `_mf<L>m`: exact mean 0 / sd 1 over realizations per cell-day (keeps the ordering)
                    e = eps[I_PR]
                    eps[I_PR] = (e - e.mean(0, keepdims=True)) / np.maximum(e.std(0, keepdims=True), 1e-6)
            if sp.het is not None:   # `_hs`: innovation sd = sqrt((1 + a z_{t-1}^2) / (1 + a E[z^2])), temperatures only
                zp = ring[(t - 1) % RING][:3]                                  # (3, R, C) yesterday's latents
                ha = sp.het[s][:, :3, 0].T[:, None, :]                         # (3, 1, C)
                hx = sp.het[s][:, :3, 1].T[:, None, :]
                eps[:3] *= np.sqrt((1.0 + ha * zp * zp) / (1.0 + ha * hx)).astype(np.float32)
                if sp.het.shape[-1] > 2:   # `_hsm`: nonlinear mean reversion of extremes (b < 0 expected)
                    hb = sp.het[s][:, :3, 2].T[:, None, :]
                    eps[:3] += (hb * zp * np.abs(zp)).astype(np.float32)
            if RANK_EPS:   # control for `_fmr`: exact N(0,1) margins over realizations per cell-day, no learned dependence
                nv = 3 if RANK_EPS == "temps" else NV
                rk = eps[:nv].argsort(1).argsort(1)
                eps[:nv] = ndtri((rk + 0.5) / R).astype(np.float32)
            if sp.rule == "llp":
                F = np.concatenate(parts, axis=0)                              # (K, NV, R, C)
                mu = np.einsum("kvrc,kvc->vrc", F, P["Ck"][s]) + P["c0"][s][:, None, :]
                if FLOW is not None:   # `_fm`: x ~ flow(noise | experts' views) replaces the copula draw chol @ noise
                    sig = P["sig"][s][:, None, :]                              # (NV, 1, C)
                    mus = np.stack([P["b"][i][s][0][:, None, :]
                                    + np.einsum("kvrc,kvc->vrc", parts[i], P["b"][i][s][1:]) for i in range(E)])
                    rel = (mus - mu[None]) / sig[None]                         # (E, NV, R, C)
                    ls = np.broadcast_to(P["ls"][s][:, :, None, :], rel.shape)
                    lpv = np.broadcast_to(2 * np.log(sig), mu.shape)
                    N = R * C
                    flat = lambda a: np.moveaxis(a, -3, -1).reshape(*a.shape[:-3], N, NV)   # (..., NV, R, C) -> (..., N, NV)
                    extra = None if sp.fstat is None else \
                        np.broadcast_to(sp.fstat[s][None], (R, C, sp.fstat.shape[-1])).reshape(N, -1)
                    cond = FLOW_COND(np.moveaxis(flat(rel), 0, 1), np.moveaxis(flat(ls), 0, 1), flat(mu), flat(lpv),
                                     np.full(N, s), np.full(N, g_years[yi], np.float32), extra)
                    x = FLOW.sample(flat(noise), cond).reshape(R, C, NV)
                    if FLOW_RANK:    # `_fmr`: rank-Gaussianize over realizations per cell-day/variable -> exact N(0,1)
                        rk = x.argsort(0).argsort(0)  # margins; the flow keeps only cross-variable/conditional dependence
                        x = ndtri((rk + 0.5) / R).astype(np.float32)
                    if FLOW_ORTH:    # `_fmo`: remove the draw's linear dependence on the state (the pooled mean mu) over
                        ms = np.moveaxis(mu, 0, -1)                        # realizations per cell-day/variable,
                        ms = (ms - ms.mean(0, keepdims=True)) / np.maximum(ms.std(0, keepdims=True), 1e-6)
                        x = x - (x * ms).mean(0, keepdims=True) * ms       # so it cannot feed persistence back
                    if FLOW_MM:      # `_fmm`: zero mean / unit sd over realizations per cell-day (only the SHAPE is the flow's)
                        x = (x - x.mean(0, keepdims=True)) / np.maximum(x.std(0, keepdims=True), 1e-3)
                    if FLOW_TEMPS_ONLY:   # `_fmt`: pr keeps the copula draw (same noise), the flow supplies the temperatures
                        x[..., 3] = np.moveaxis(eps, 0, -1)[..., 3]
                    if FLOW_WHITE:   # `_fmw`: the flow draws the WHITENED residual; the region copula re-correlates it
                        eps = np.einsum("cvw,rcw->vrc", sp.chol[s], x)
                    else:
                        eps = np.moveaxis(x, -1, 0)                            # (NV, R, C)
                z = mu + P["sig"][s][:, None, :] * eps
            else:
                mus = np.stack([P["b"][i][s][0][:, None, :]
                                + np.einsum("kvrc,kvc->vrc", parts[i], P["b"][i][s][1:]) for i in range(E)])
                uu = rng.random((NV, R, C), dtype=np.float32)
                pick = (uu[None] > P["cum"][s][:, :, None, :]).sum(0) if E > 1 else np.zeros((NV, R, C), np.int64)
                mu = np.take_along_axis(mus, pick[None], 0)[0]
                sd = np.take_along_axis(np.broadcast_to(P["sd"][s][:, :, None, :], (E, NV, R, C)), pick[None], 0)[0]
                z = mu + sd * eps
            z = np.clip(z, -Z_CLIP, Z_CLIP)
            if MEMFLOW_I:   # `_mf<L>i`: wet-day intensity score drawn by the memory flow on chain-wet days
                wf = wet_y[d].reshape(-1)
                if wf.any():
                    Lm = MEMFLOW_L
                    win = mring[(t - np.arange(Lm, 0, -1)) % Lm]                   # (L, NV + 1, R, C), oldest first
                    win = np.ascontiguousarray(win.transpose(2, 3, 0, 1)).reshape(R * C, Lm, NV + 1)[wf]
                    if MEMFLOW_RAIN:
                        win = np.ascontiguousarray(win[:, :, I_PR:])
                    xc = (np.ascontiguousarray(np.broadcast_to(MEMFLOW_DOY[d], (int(wf.sum()), 2))) if MEMFLOW_NOXC
                          else np.concatenate([np.moveaxis(eps[:I_PR], 0, -1).reshape(R * C, I_PR)[wf],
                                               np.broadcast_to(MEMFLOW_DOY[d], (int(wf.sum()), 2))], 1))
                    if sp.mfeat is not None:   # `_mf<L>cf`: + the cell's features (flat index r * C + c)
                        xc = np.concatenate([xc, np.broadcast_to(sp.mfeat[None], (R, C, sp.mfeat.shape[1]))
                                             .reshape(R * C, -1)[wf]], 1).astype(np.float32)
                    if MEMFLOW_LEAD:   # `_mf<L>l`: + tomorrow's wet flag from the chain
                        xc = np.concatenate([xc, wet_next.reshape(-1)[wf][:, None].astype(np.float32)], 1)
                    zp = z[I_PR].reshape(-1)
                    zp[wf] = np.clip(MEMFLOW.sample(win, xc, seed=int(xrng.integers(2 ** 31))), -Z_CLIP, Z_CLIP)
                    z[I_PR] = zp.reshape(R, C)
                    if MEMFLOW_MM:   # `_mf<L>im`: mean 0 / sd 1 over the wet realizations of each cell-day (>= 8 wet)
                        wy = wet_y[d]
                        nw = wy.sum(0)
                        zw_ = np.where(wy, z[I_PR], 0.0)
                        nn = np.maximum(nw, 1)
                        mu_ = zw_.sum(0) / nn
                        sd_ = np.sqrt(np.maximum((np.where(wy, z[I_PR] - mu_[None], 0.0) ** 2).sum(0) / nn, 0.0))
                        ok = (nw >= 8)[None, :] & wy
                        z[I_PR] = np.where(ok, np.clip((z[I_PR] - mu_[None]) / np.maximum(sd_, 1e-3)[None], -Z_CLIP, Z_CLIP),
                                           z[I_PR])
                    elif MEMFLOW_RANK:   # `_mf<L>iq`: exact N(0, 1) normal scores over the wet realizations of each cell-day
                        wy = wet_y[d]   # (R, C); keeps the memory's ordering, replaces its marginal shape (>= 8 wet)
                        nw = wy.sum(0)
                        rk = np.argsort(np.argsort(np.where(wy, z[I_PR], np.inf), 0), 0)
                        ok = (nw >= 8)[None, :] & wy
                        z[I_PR] = np.where(ok, ndtri((rk + 0.5) / np.maximum(nw, 1)[None]), z[I_PR])
            for i, w in enumerate(RM_W):
                rsum[i] += z - ring[(t - w) % RING]
            ring[t % RING] = z
            if mring is not None:   # pr latent as training sees it: wet -> above ndtri(dry_p), dry -> below
                dp = (1.0 - wdy[d].astype(np.float64))[None, :]
                zw = ndtri(np.clip(dp + (1.0 - dp) * ndtr(z[I_PR].astype(np.float64)), 1e-12, 1 - 1e-12))
                zd = ndtri(np.clip(xrng.random((R, C)) * dp, 1e-12, 1 - 1e-12))
                zc = z.copy()
                zc[I_PR] = np.clip(np.where(wet_y[d], zw, zd), -Z_CLIP, Z_CLIP)
                mring[t % MEMFLOW_L, :NV] = zc
                if MEMFLOW_I:
                    mring[t % MEMFLOW_L, NV] = wet_y[d]
            zy[d] = z
            if month_end[d]:
                mm[yabs % 3, m] = zy[MONTH_OF_DOY == m].mean(0)
            t += 1
        diag["lat_s1"] += zy.sum((0, 2, 3), dtype=np.float64)
        diag["lat_s2"] += (zy.astype(np.float64) ** 2).sum((0, 2, 3))
        diag["lat_s11"] += (zy[1:].astype(np.float64) * zy[:-1]).sum((0, 2, 3))
        diag["lat_n"] += 365 * R * C
        diag["lat_n11"] += 364 * R * C
        diag["lat_s15"] += (zy[5:].astype(np.float64) * zy[:-5]).sum((0, 2, 3))
        diag["lat_n15"] += 360 * R * C
        zv = zy
        if ty is not None:   # `_ty` (own RNG stream: the base draws are unchanged)
            u_ty, ty_prev = ty_draw(ty, ty_prev, ty_rng, R)
            zv = ty_apply(zy, ty, u_ty)
        zv = zv if tcpl is None else np.clip(tcpl_inverse(zv, tcpl), -Z_CLIP, Z_CLIP)
        if wt is not None:
            if occ is None:
                raise ValueError("`_wt` needs the occurrence chain (--occ)")
            zv = wt_apply(zv, wet_y, marg.wet_daily(key, u), wt[0], wt[1]).astype(np.float32)
        f = marg.to_value(key, u, zv) if occ is None else marg.to_value(key, u, zv, wet=wet_y)
        if bc_truth is not None:
            for j, v in enumerate(BC_VARS):
                sim_b = bc_band_stats(f[v].reshape(365, R * C)).reshape(12, 3, R, C).mean(2)
                diag.setdefault("bc_sim", np.zeros((len(us), 12, 3, 3, C)))[yi, :, :, j] = sim_b
                diag.setdefault("bc_truth", np.zeros((len(us), 12, 3, 3, C)))[yi, :, :, j] = bc_band_stats(bc_truth[v][yi])
            for j, v in enumerate(FZ_VARS):
                diag.setdefault("fz_sim", np.zeros((len(us), 12, 2, C)))[yi, :, j] = \
                    fz_fraction(f[v].reshape(365, R * C)).reshape(12, R, C).mean(1)
                diag.setdefault("fz_truth", np.zeros((len(us), 12, 2, C)))[yi, :, j] = fz_fraction(bc_truth[v][yi])
            if "pr" in bc_truth:   # `_bcp` collect: wet-day amount bands (NaN-aware means over realizations, years)
                sb = bcp_band_stats(f["pr"].reshape(365, R * C)).reshape(12, 2, R, C)
                with warnings.catch_warnings():   # all-NaN (no wet day in any realization) -> NaN, handled at load
                    warnings.simplefilter("ignore", RuntimeWarning)
                    sim_p = np.nanmean(sb, 2)
                diag.setdefault("bcp_sim", np.full((len(us), 12, 2, C), np.nan))[yi] = sim_p
                diag.setdefault("bcp_truth", np.full((len(us), 12, 2, C), np.nan))[yi] = bcp_band_stats(bc_truth["pr"][yi])
        f_raw = f
        if bc is not None:   # bc[0]: delta (12, 3, 3, C), or (2, ...) = a, b with delta = a + b * Ghat(year) (`g`)
            dl = bc[0] if bc[0].ndim == 4 else bc[0][0] + bc[0][1] * float(g_years[yi])
            f = bc_apply(f, dl, bc[1])
        if bcz is not None:
            f = fz_apply(f, f_raw, bcz[0], bcz[1])
        if bcp is not None:
            f = dict(f, pr=bcp_apply(f["pr"], bcp[0], bcp[1]))
        if dump is not None:
            for v, a in f.items():
                dump.setdefault(v, []).append(np.array(a[:, :dump["k"]], np.float32))
        flat = {v: a.reshape(365, R * C) for v, a in f.items()}
        for k, x in phys_sums(flat["tas"], flat["pr"]).items():
            diag[k] = diag.get(k, 0.0) + x
        idx = index_fn(flat, prev_fields, yi)
        prev_fields = {v: a[-4:] for v, a in flat.items()}
        for k, a in idx.items():
            acc.setdefault(k, np.zeros((len(us), C)))[yi] = a.reshape(R, C).sum(0)
    return acc, diag


# ------------------------------------------------------------------ layer 5 v2: qse (dense empirical reference + forced delta)
QSE_P = np.r_[0.0005, np.linspace(0.0025, 0.9975, 199), 0.9995]     # 201 levels; ends = sample min / max
QSE_ZL = ndtri(QSE_P).astype(np.float32)
QSE_XQ = False   # `_xq`: end levels = (weighted) Hazen quantiles at 0.0005 / 0.9995 instead of the sample min / max
QSE_MIN_WET = 20          # wet reference days needed for a month's own intensity curve


def level_weights(p: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """(n, L) weights interpolating values at `levels` to positions p (linear in p, flat beyond the end levels)."""
    L = len(levels)
    seg = np.clip(np.searchsorted(levels, p) - 1, 0, L - 2)
    w = np.clip((p - levels[seg]) / (levels[seg + 1] - levels[seg]), 0.0, 1.0)
    W = np.zeros((len(p), L))
    W[np.arange(len(p)), seg] = 1 - w
    W[np.arange(len(p)), seg + 1] += w
    return W


CDTR_BINS = 5   # `_cdtr`: up / dn reference curves per quintile of the day's tas rank within its month


def bin_weights(u: np.ndarray, k: int) -> np.ndarray:
    """u (...) in [0, 1] -> (k, ...) weights interpolating linearly between bin centres (b + 0.5) / k, flat beyond."""
    w = level_weights(u.reshape(-1), (np.arange(k) + 0.5) / k)
    return w.T.reshape((k,) + u.shape).astype(np.float32)


def conditional_dtr_reference(ref: dict[str, np.ndarray], tmode: str, k: int) -> np.ndarray:
    """(12, k, 2, 201, C): quantile curves of slots 1, 2 (up / dn or tasmax / tasmin) of the reference days whose tas
    lies in bin b of its cell-month distribution (rank quantiles b/k..(b+1)/k)."""
    x = [a.astype(np.float32) for a in temp_slots(ref, tmode)]
    C = x[0].shape[2]
    Qc = np.empty((12, k, 2, len(QSE_P), C), np.float32)
    mid = QSE_P[1:-1]
    for m in range(12):
        sel = MONTH_OF_DOY == m
        tas = x[0][:, sel].reshape(-1, C)
        r = (np.argsort(np.argsort(tas, axis=0), axis=0) + 0.5) / len(tas)
        b = np.minimum((r * k).astype(np.int64), k - 1)
        for i in (1, 2):
            pool = x[i][:, sel].reshape(-1, C)
            for j in range(k):
                sub = np.where(b == j, pool, np.nan)
                Qc[m, j, i - 1, 1:-1] = np.nanquantile(sub, mid, axis=0)
                Qc[m, j, i - 1, 0], Qc[m, j, i - 1, -1] = np.nanmin(sub, 0), np.nanmax(sub, 0)
    return np.sort(Qc, axis=3)


PTL_P0 = 0.98   # `_ptl`: wet-rank threshold above which the log1p pr reference curve is an exponential tail
PTL_SCALE = 1.0  # `_pts<x>`: multiplier of the fitted exponential-tail scale (mean excess)


def ptl_tail(sub: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """sub (N, c) log1p wet intensities (NaN = absent), optional sample weights (N,) -> (threshold u, mean excess) of
    an exponential (log-linear) tail above the PTL_P0 wet quantile: Q(p) = u + scale * log((1 - P0) / (1 - p))."""
    if w is None:
        u = np.nanquantile(sub, PTL_P0, axis=0)
        ex = np.where(sub > u, sub - u, np.nan)
        scale = np.nanmean(ex, axis=0)
    else:
        u = weighted_quantiles(sub, w, np.array([PTL_P0]))[0]
        ex = np.where(sub > u, sub - u, np.nan)
        ww = np.where(np.isfinite(ex), w[:, None], 0.0)
        scale = np.nansum(np.nan_to_num(ex) * ww, 0) / np.maximum(ww.sum(0), 1e-12)
    return u.astype(np.float32), np.nan_to_num(scale).astype(np.float32)


def empirical_reference(ref: dict[str, np.ndarray], tmode: str = "dtr", ptl: bool = False
                        ) -> tuple[np.ndarray, np.ndarray]:
    """ref: tas/tasmax/tasmin/pr (Y, 365, C) daily reference years -> Q_emp (12, NV, 201, C) at QSE_P (pr: log1p of
    WET-day intensities at wet-day rank QSE_P) and the empirical wet fraction (12, C). Dense levels: np.quantile;
    the end levels are the sample min / max. pr months with < QSE_MIN_WET wet days pool +-1 month, then the year;
    never-wet cells get a flat 1 mm curve."""
    x = [a.astype(np.float32) for a in temp_slots(ref, tmode)]
    C = x[0].shape[2]
    Q = np.empty((12, NV, len(QSE_P), C), np.float32)
    mid = QSE_P[1:-1]
    for i in range(3):
        for m in range(12):
            pool = x[i][:, MONTH_OF_DOY == m].reshape(-1, C)
            Q[m, i, 1:-1] = np.quantile(pool, mid, axis=0)
            if QSE_XQ:
                Q[m, i, 0], Q[m, i, -1] = np.quantile(pool, QSE_P[[0, -1]], axis=0, method="hazen")
            else:
                Q[m, i, 0], Q[m, i, -1] = pool.min(0), pool.max(0)
    pr = ref["pr"]
    lp = np.where(pr >= 1.0, np.log1p(np.maximum(pr, 0.0)), np.nan).astype(np.float32)
    wet = np.stack([(pr[:, MONTH_OF_DOY == m] >= 1.0).mean((0, 1)) for m in range(12)])
    for m in range(12):
        done = np.zeros(C, bool)
        for months in ([m], [(m - 1) % 12, m, (m + 1) % 12], list(range(12))):
            pool = lp[:, np.isin(MONTH_OF_DOY, months)].reshape(-1, C)
            ok = (np.isfinite(pool).sum(0) >= QSE_MIN_WET) & ~done
            if ok.any():
                sub = pool[:, ok]
                Q[m, I_PR, 1:-1, ok] = np.nanquantile(sub, mid, axis=0).T
                if QSE_XQ:
                    Q[m, I_PR, 0, ok], Q[m, I_PR, -1, ok] = np.nanquantile(sub, QSE_P[[0, -1]], axis=0, method="hazen")
                else:
                    Q[m, I_PR, 0, ok], Q[m, I_PR, -1, ok] = np.nanmin(sub, 0), np.nanmax(sub, 0)
                if ptl:
                    u, sc = ptl_tail(sub)
                    hi = QSE_P > PTL_P0
                    Q[m, I_PR][np.ix_(hi, ok)] = (u[None] + (PTL_SCALE * sc)[None] * np.log((1 - PTL_P0) / (1 - QSE_P[hi]))[:, None])
                done |= ok
        Q[m, I_PR, :, ~done] = LN2
    return np.sort(Q, axis=2), wet.astype(np.float32)


class QSEMarginal:
    """`qse` forced marginal (QDM moved to the marginal layer):
        value(u; year) = Q_emp(u; cell, month) + Delta_forced(u; year)
    Q_emp: dense empirical quantile function of the REFERENCE years (hist 1985-2014) per cell x calendar month, 201
    levels (0.25 %..99.75 % every 0.5 %, plus the sample min / max at 0.05 % / 99.95 %), blended across months by
    day of year like qsh; linear in normal score between levels and linearly extended beyond min / max.
    Delta_forced: qshift forced quantiles of the year minus their mean over the reference years, interpolated across
    the 7 levels in probability and held flat beyond: additive in K for tas / up / dn; for pr an additive change of
    log1p wet intensity at equal wet-day rank (both sides' wet fractions from qshift's 1 mm crossing, qdm.wet_fraction;
    no change where either is < 5 %), and wet probability = empirical reference wet fraction + qshift's change.
    curves: key -> (251, 12, NV, 7, C) qshift curves; qf_ref (12, NV, 7, C) and wf_ref (12, C) their reference means."""

    def __init__(self, curves: dict[str, np.ndarray], q_emp: np.ndarray, w_emp: np.ndarray, qf_ref: np.ndarray,
                 wf_ref: np.ndarray, temp_levels: np.ndarray, pr_levels: np.ndarray, tmode: str = "dtr",
                 qc_emp: np.ndarray | None = None):
        self.tmode = tmode
        self.qc_emp = qc_emp          # `_cdtr`: (12, K, 2, 201, C) slot-1/2 curves per tas-rank bin, else None
        self.curves, self.q_emp, self.w_emp, self.qf_ref, self.wf_ref = curves, q_emp, w_emp, qf_ref, wf_ref
        self.tl, self.pl = temp_levels, pr_levels
        self.W7 = level_weights(QSE_P, temp_levels).astype(np.float32)          # (201, 7)
        self._vc: np.ndarray | None = None   # year's conditional slot-1/2 curves (set by monthly / curves_year)

    @classmethod
    def from_reference(cls, curves: dict[str, np.ndarray], ref_key: str, ref_us: np.ndarray, ref: dict[str, np.ndarray],
                       temp_levels: np.ndarray, pr_levels: np.ndarray, tmode: str = "dtr",
                       cdtr: bool = False, ptl: bool = False) -> "QSEMarginal":
        from .qdm import wet_fraction
        q_emp, w_emp = empirical_reference(ref, tmode, ptl)
        qc = conditional_dtr_reference(ref, tmode, CDTR_BINS) if cdtr else None
        qf = np.asarray(curves[ref_key][ref_us], np.float32)                     # (Yr, 12, NV, 7, C)
        wf = np.stack([wet_fraction(q[:, I_PR].astype(np.float64), pr_levels) for q in qf]).mean(0)
        return cls(curves, q_emp, w_emp, qf.mean(0), wf.astype(np.float32), temp_levels, pr_levels, tmode, qc)

    def monthly(self, key: str, u: int) -> tuple[np.ndarray, np.ndarray]:
        """(12, NV, 201, C) dense curves of year u (pr: log1p wet intensity at wet rank) and wet probability (12, C)."""
        from .qdm import W_MIN, interp_levels, wet_fraction
        qf = np.asarray(self.curves[key][u], np.float32)                         # (12, NV, 7, C)
        V = self.q_emp.copy()
        dT = qf[:, :3] - self.qf_ref[:, :3]                                       # (12, 3, 7, C)
        dTd = np.einsum("lk,mvkc->mvlc", self.W7, dT)
        V[:, :3] += dTd
        self._vc = None if self.qc_emp is None else self.qc_emp + dTd[:, None, 1:3]
        wt = wet_fraction(qf[:, I_PR].astype(np.float64), self.pl)                # (12, C)
        wr = self.wf_ref.astype(np.float64)
        uu = QSE_P[None, :, None]
        ip = self._pr_levels_extrap if getattr(self, "pdx", False) else (lambda p, D: interp_levels(p, self.pl, D))
        dl = (ip(np.clip(1 - wt[:, None] * (1 - uu), 0, 1), qf[:, I_PR].astype(np.float64))
              - ip(np.clip(1 - wr[:, None] * (1 - uu), 0, 1), self.qf_ref[:, I_PR].astype(np.float64)))
        dl = np.where(((wt >= W_MIN) & (wr >= W_MIN))[:, None], dl, 0.0)
        V[:, I_PR] = np.maximum(V[:, I_PR] + dl.astype(np.float32), LN2)
        w = np.clip(self.w_emp + (wt - wr), 1e-3, 0.999).astype(np.float32)
        return V, w

    def _pr_levels_extrap(self, p: np.ndarray, D: np.ndarray) -> np.ndarray:
        """`_pdx`: interp_levels, but above the top pr level the qshift curve D (12, L, C) continues linearly in
        normal score with the slope of its top two levels, half-shrunk to the median slope of the cell's group
        (AR6 region; `pdx_groups` (C,), else all cells), slope >= 0. Positions p (12, n, C) come from wet ranks
        <= 0.9995, which caps the extrapolation at the 0.9995 level."""
        from .qdm import interp_levels
        out = interp_levels(p, self.pl, D)
        zt, zs = ndtri(self.pl[-1]), ndtri(self.pl[-2])
        s = np.maximum((D[:, -1] - D[:, -2]) / (zt - zs), 0.0)                    # (12, C)
        g = getattr(self, "pdx_groups", None)
        g = np.zeros(s.shape[1], np.int64) if g is None else np.asarray(g)
        med = np.empty_like(s)
        for r in np.unique(g):
            med[:, g == r] = np.median(s[:, g == r], axis=1, keepdims=True)
        s = 0.5 * s + 0.5 * med
        hi = p > self.pl[-1]
        ext = D[:, -1:] + s[:, None] * (ndtri(np.clip(p, self.pl[-1], 1 - 1e-12)) - zt)
        return np.where(hi, ext, out)

    def curves_year(self, key: str, u: int) -> tuple[np.ndarray, np.ndarray]:
        """Monthly curves of year u, rearranged (sorted across levels: empirical curve + forced delta can be locally
        non-increasing in flat empirical tails) and made strictly increasing: (12, NV, 201, C), wet prob (12, C).
        The day-of-year curve is the blend (1 - a) V[month] + a V[neighbour] (qdm.month_blend), evaluated on the fly."""
        V, w = self.monthly(key, u)
        if self._vc is not None:
            self._vc = strict_curve(np.sort(self._vc, axis=3))
        return strict_curve(np.sort(V, axis=2)), w

    @staticmethod
    def _knot(Vv: np.ndarray, k: np.ndarray, sh: tuple) -> np.ndarray:
        """Blended day-of-year curve value at knot index k (D, ..., C); Vv (12, L, C)."""
        mo, nb, a = (MONTH_OF_DOY.reshape(sh), BLEND_NB.reshape(sh), BLEND_A.astype(np.float32).reshape(sh))
        c = np.arange(Vv.shape[2]).reshape((1,) * (k.ndim - 1) + (-1,))
        return (1 - a) * Vv[mo, k, c] + a * Vv[nb, k, c]

    def _kv(self, Vv: np.ndarray, k: np.ndarray, sh: tuple, wb: np.ndarray | None) -> np.ndarray:
        """Knot value; Vv (12, L, C), or (12, K, L, C) blended across tas-rank bins with weights wb (365, K, ..., C)."""
        if wb is None:
            return self._knot(Vv, k, sh)
        return sum(wb[:, b] * self._knot(Vv[:, b], k, sh) for b in range(Vv.shape[1]))

    def _forward(self, z: np.ndarray, Vv: np.ndarray, wb: np.ndarray | None = None) -> np.ndarray:
        """z (365, ..., C) -> values on the blended curve (piecewise linear in normal score, linear beyond the ends)."""
        sh = (365,) + (1,) * (z.ndim - 1)
        L = len(QSE_ZL)
        j = np.clip(np.searchsorted(QSE_ZL, z) - 1, 0, L - 2)
        q0, q1 = self._kv(Vv, j, sh, wb), self._kv(Vv, j + 1, sh, wb)
        return (q0 + (z - QSE_ZL[j]) * (q1 - q0) / (QSE_ZL[j + 1] - QSE_ZL[j])).astype(np.float32)

    def _inverse(self, x: np.ndarray, Vv: np.ndarray, wb: np.ndarray | None = None) -> np.ndarray:
        """x (365, C) -> normal score on the blended curve (exact inverse of _forward); vectorized bisection."""
        sh = (365, 1)
        L = len(QSE_ZL)
        lo = np.full(x.shape, -1, np.int64)
        hi = np.full(x.shape, L, np.int64)
        while True:
            act = hi - lo > 1
            if not act.any():
                break
            mid = (lo + hi) // 2
            below = self._kv(Vv, np.clip(mid, 0, L - 1), sh, wb) < x
            lo = np.where(act & below, mid, lo)
            hi = np.where(act & ~below, mid, hi)
        j = np.clip(lo, 0, L - 2)
        q0, q1 = self._kv(Vv, j, sh, wb), self._kv(Vv, j + 1, sh, wb)
        return (QSE_ZL[j] + (x - q0) * (QSE_ZL[j + 1] - QSE_ZL[j]) / np.maximum(q1 - q0, 1e-6)).astype(np.float32)

    @staticmethod
    def _wet_daily(w: np.ndarray) -> np.ndarray:
        a = BLEND_A[:, None]
        return (1 - a) * w[MONTH_OF_DOY] + a * w[BLEND_NB]

    def to_latent(self, key: str, u: int, fields: dict[str, np.ndarray],
                  rng: np.random.Generator, slots: str = "all") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """slots: "all" | "temp" (pr latent left 0, dry / zstar None; the dry-day draw still consumes the RNG so the
        stream matches "all") | "pr" (temperature latents left 0)."""
        V, w = self.curves_year(key, u)
        wd = self._wet_daily(w)
        x = temp_slots(fields, self.tmode)
        z = np.zeros((365, NV, x[0].shape[1]), np.float32)
        if slots not in ("all", "temp", "pr"):
            raise ValueError(f"slots must be all | temp | pr, got {slots!r}")
        if slots != "pr":
            self._temp_latent(x, V, z)
        if slots == "temp":
            rng.random(fields["pr"].shape)
            return np.clip(z, -Z_CLIP, Z_CLIP), None, None
        pr = fields["pr"]
        wet = pr >= 1.0
        dry_p = 1.0 - wd.astype(np.float64)
        zu = self._inverse(np.log1p(np.maximum(pr, 0.0)).astype(np.float32), V[:, I_PR]).astype(np.float64)
        zw = ndtri(np.clip(dry_p + wd * ndtr(zu), 1e-12, 1 - 1e-12))
        zd = ndtri(np.clip(rng.random(pr.shape) * dry_p, 1e-12, 1 - 1e-12))
        z[:, I_PR] = np.where(wet, zw, zd)
        return np.clip(z, -Z_CLIP, Z_CLIP), ~wet, np.clip(ndtri(dry_p), -ZSTAR_CLIP, ZSTAR_CLIP).astype(np.float32)

    def _temp_latent(self, x: list, V: np.ndarray, z: np.ndarray) -> None:
        z[:, 0] = self._inverse(x[0].astype(np.float32), V[:, 0])
        if self._vc is None:
            for i in (1, 2):
                z[:, i] = self._inverse(x[i].astype(np.float32), V[:, i])
        else:
            wb = np.moveaxis(bin_weights(ndtr(z[:, 0]), self._vc.shape[1]), 0, 1)        # (365, K, C)
            for i in (1, 2):
                z[:, i] = self._inverse(x[i].astype(np.float32), self._vc[:, :, i - 1], wb)

    def wet_daily(self, key: str, u: int) -> np.ndarray:
        """(365, C) forced wet probability of year u (month-blended)."""
        return self._wet_daily(self.monthly(key, u)[1])

    def to_value(self, key: str, u: int, z: np.ndarray, wet: np.ndarray | None = None,
                 slots: str = "all") -> dict[str, np.ndarray]:
        """wet (365, R, C) given (`_mc2`): occurrence from outside, ndtr(z_pr) is the wet-day intensity rank.
        slots: "all" | "temp" (tas / tasmax / tasmin only) | "pr" (pr only)."""
        if slots not in ("all", "temp", "pr"):
            raise ValueError(f"slots must be all | temp | pr, got {slots!r}")
        V, w = self.curves_year(key, u)
        wd = self._wet_daily(w)
        out: dict[str, np.ndarray] = {}
        if slots != "pr":
            out = self._temp_values(z, V)
        if slots == "temp":
            return out
        p = ndtr(z[:, I_PR].astype(np.float64))
        if wet is None:
            dry_p = (1.0 - wd.astype(np.float64))[:, None, :]
            wet = p > dry_p
            uw = np.clip((p - dry_p) / np.maximum(1 - dry_p, 1e-6), 1e-9, 1 - 1e-9)
        else:
            uw = np.clip(p, 1e-9, 1 - 1e-9)
        y = self._forward(ndtri(uw).astype(np.float32), V[:, I_PR])
        out["pr"] = np.where(wet, np.maximum(np.expm1(y), 1.0), 0.0).astype(np.float32)
        return out

    def _temp_values(self, z: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
        if self._vc is None:
            x = [self._forward(z[:, i], V[:, i]) for i in range(3)]
        else:
            wb = np.moveaxis(bin_weights(ndtr(z[:, 0]), self._vc.shape[1]), 0, 1)        # (365, K, R, C)
            x = [self._forward(z[:, 0], V[:, 0])] + [self._forward(z[:, i], self._vc[:, :, i - 1], wb) for i in (1, 2)]
        return dict(temp_fields(x[0], x[1], x[2], self.tmode))


class SplitMarginal:
    """`--marg-pr`: one forced marginal with a per-variable choice: temperature slots (tas, slot 1, slot 2) from
    `temp`, pr (latent slot, wet probability, occurrence anchor) from `pr`. Both see the same year and the same
    latents; each maps only its own slots (`slots=`)."""

    def __init__(self, temp, pr):
        self.temp, self.pr = temp, pr
        pr.need_temps = False          # the pr marginal's temperature references are never used: skip building them

    def to_latent(self, key: str, u: int, fields: dict[str, np.ndarray],
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zt, _, _ = self.temp.to_latent(key, u, fields, rng, slots="temp")
        zp, dry, zstar = self.pr.to_latent(key, u, fields, rng, slots="pr")
        zt[:, I_PR] = zp[:, I_PR]
        return zt, dry, zstar

    def to_value(self, key: str, u: int, z: np.ndarray, wet: np.ndarray | None = None) -> dict[str, np.ndarray]:
        out = self.temp.to_value(key, u, z, wet, slots="temp")
        out["pr"] = self.pr.to_value(key, u, z, wet, slots="pr")["pr"]
        return out

    def wet_daily(self, key: str, u: int) -> np.ndarray:
        return self.pr.wet_daily(key, u)

    def monthly(self, key: str, u: int) -> tuple[np.ndarray, np.ndarray]:
        return self.pr.monthly(key, u)


# ------------------------------------------------------------------ layer 5 v3: qsn (Ghat-near empirical reference)
QSN_K = 30          # donor years per target year (as qshift's donors)
QSN_G_STEP = 0.05   # K: donor sets are chosen for Ghat rounded to this grid (bounds the number of distinct references)


class QSNMarginal(QSEMarginal):
    """`qsn`: qse with a moving reference. For year u of `key`, Q_emp (and the qshift reference the forced delta is
    taken against) come from the QSN_K training rows (hist years + training-SSP years) whose Ghat is nearest the
    year's Ghat (rounded to QSN_G_STEP), so the forced delta bridges only the small Ghat gap to the donors.
    pool: list of (curve key, u, Ghat, daily dict var -> (365, C)); a training year is its own donor when it is near."""

    def __init__(self, curves: dict[str, np.ndarray], ghat: dict[str, np.ndarray],
                 pool: list[tuple[str, int, float, dict[str, np.ndarray]]], temp_levels: np.ndarray,
                 pr_levels: np.ndarray, tmode: str = "dtr", cdtr: bool = False, k: int = QSN_K):
        C = next(iter(pool[0][3].values())).shape[-1]
        super().__init__(curves, np.zeros((12, NV, len(QSE_P), C), np.float32), np.zeros((12, C), np.float32),
                         np.zeros((12, NV, 7, C), np.float32), np.zeros((12, C), np.float32), temp_levels, pr_levels,
                         tmode)
        self.ghat, self.pool, self.k, self.cdtr = ghat, pool, k, cdtr
        self.pg = np.array([p[2] for p in pool])
        self._cache: dict[int, tuple] = {}
        self._cur: int | None = None

    def donors(self, key: str, u: int) -> tuple[int, np.ndarray]:
        gq = int(round(float(self.ghat[key][u]) / QSN_G_STEP))
        return gq, np.argsort(np.abs(self.pg - gq * QSN_G_STEP), kind="stable")[:self.k]

    def _set_reference(self, key: str, u: int) -> None:
        from .qdm import wet_fraction
        gq, d = self.donors(key, u)
        if gq == self._cur:
            return
        if gq not in self._cache:
            ref = {v: np.stack([self.pool[i][3][v] for i in d]) for v in ("tas", "tasmax", "tasmin", "pr")}
            q_emp, w_emp = empirical_reference(ref, self.tmode, getattr(self, "ptl", False))
            qc = conditional_dtr_reference(ref, self.tmode, CDTR_BINS) if self.cdtr else None
            qf = np.stack([np.asarray(self.curves[self.pool[i][0]][self.pool[i][1]], np.float32) for i in d])
            wf = np.stack([wet_fraction(q[:, I_PR].astype(np.float64), self.pl) for q in qf]).mean(0)
            if len(self._cache) >= 6:
                self._cache.pop(next(iter(self._cache)))
            self._cache[gq] = (q_emp, w_emp, qf.mean(0), wf.astype(np.float32), qc)
        self.q_emp, self.w_emp, self.qf_ref, self.wf_ref, self.qc_emp = self._cache[gq]
        self._cur = gq

    def monthly(self, key: str, u: int) -> tuple[np.ndarray, np.ndarray]:
        self._set_reference(key, u)
        return super().monthly(key, u)


# ------------------------------------------------------------------ qsn v2 (`qsnk<K>`): Ghat-kernel weighted reference
QSNK_H_MULT = 1.0    # `_kh<x>`: tricube bandwidth = this x the K-th donor's Ghat distance (< 1 zeroes the far donors)
QSNK_G_STEP = 0.01   # K: kernel centred on Ghat rounded to this grid (cache key; no visible jumps at this step)


def weighted_quantiles(x: np.ndarray, w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """x (N, C) samples (NaN = absent), w (N,) sample weights -> (len(p), C) weighted quantiles (Hazen plotting
    positions on cumulative weight); the caller sets the end levels to the sample min / max."""
    order = np.argsort(x, axis=0)                                   # NaN last
    xs = np.take_along_axis(x, order, 0)
    ws = np.where(np.isfinite(xs), w[order], 0.0)
    cw = np.cumsum(ws, 0)
    tot = np.maximum(cw[-1], 1e-12)
    pos = (cw - 0.5 * ws) / tot
    out = np.empty((len(p), x.shape[1]), np.float32)
    for c in range(x.shape[1]):
        ok = ws[:, c] > 0
        out[:, c] = np.interp(p, pos[ok, c], xs[ok, c]) if ok.any() else np.nan
    return out


def empirical_reference_weighted(ref: dict[str, np.ndarray], wy: np.ndarray, tmode: str = "dtr", ptl: bool = False,
                                 temps: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """empirical_reference with per-year weights wy (Y,) > 0 (same fallbacks for sparse wet months).
    temps=False (pr-only marginal inside a SplitMarginal): temperature slots left 0, only pr is built."""
    C = ref["pr"].shape[2]
    x = [a.astype(np.float32) for a in temp_slots(ref, tmode)] if temps else None
    Q = np.zeros((12, NV, len(QSE_P), C), np.float32)
    mid = QSE_P[1:-1]
    wy = wy / wy.sum()
    for m in range(12):
        sel = MONTH_OF_DOY == m
        wd = np.repeat(wy, sel.sum())
        for i in range(3 if temps else 0):
            pool = x[i][:, sel].reshape(-1, C)
            if QSE_XQ:
                Q[m, i] = weighted_quantiles(pool, wd, QSE_P)
            else:
                Q[m, i, 1:-1] = weighted_quantiles(pool, wd, mid)
                Q[m, i, 0], Q[m, i, -1] = pool.min(0), pool.max(0)
    pr = ref["pr"]
    lp = np.where(pr >= 1.0, np.log1p(np.maximum(pr, 0.0)), np.nan).astype(np.float32)
    wet = np.stack([np.einsum("y,yc->c", wy, (pr[:, MONTH_OF_DOY == m] >= 1.0).mean(1)) for m in range(12)])
    for m in range(12):
        done = np.zeros(C, bool)
        for months in ([m], [(m - 1) % 12, m, (m + 1) % 12], list(range(12))):
            sel = np.isin(MONTH_OF_DOY, months)
            pool = lp[:, sel].reshape(-1, C)
            ok = (np.isfinite(pool).sum(0) >= QSE_MIN_WET) & ~done
            if ok.any():
                sub = pool[:, ok]
                if QSE_XQ:
                    Q[m, I_PR, :, ok] = weighted_quantiles(sub, np.repeat(wy, sel.sum()), QSE_P).T
                else:
                    Q[m, I_PR, 1:-1, ok] = weighted_quantiles(sub, np.repeat(wy, sel.sum()), mid).T
                    Q[m, I_PR, 0, ok], Q[m, I_PR, -1, ok] = np.nanmin(sub, 0), np.nanmax(sub, 0)
                if ptl:
                    u, sc = ptl_tail(sub, np.repeat(wy, sel.sum()))
                    hi = QSE_P > PTL_P0
                    Q[m, I_PR][np.ix_(hi, ok)] = (u[None] + (PTL_SCALE * sc)[None] * np.log((1 - PTL_P0) / (1 - QSE_P[hi]))[:, None])
                done |= ok
        Q[m, I_PR, :, ~done] = LN2
    return np.sort(Q, axis=2), wet.astype(np.float32)


class QSNKMarginal(QSNMarginal):
    """`qsnk<K>` (qsn v2): reference = the K Ghat-nearest training rows, tricube-weighted by Ghat distance (bandwidth =
    distance of the K-th row), as weighted quantiles; the qshift reference curves / wet fraction are the same weighted
    means. Kernel centred on Ghat rounded to 0.01 K, so neighbouring years change the reference smoothly."""

    def donors(self, key: str, u: int) -> tuple[int, np.ndarray, np.ndarray]:
        gq = int(round(float(self.ghat[key][u]) / QSNK_G_STEP))
        dist = np.abs(self.pg - gq * QSNK_G_STEP)
        d = np.argsort(dist, kind="stable")[:self.k]
        h = dist[d[-1]] * 1.0001 * QSNK_H_MULT + 1e-6
        w = np.clip(1 - (dist[d] / h) ** 3, 0.0, None) ** 3
        return gq, d, w

    def _set_reference(self, key: str, u: int) -> None:
        from .qdm import wet_fraction
        gq, d, w = self.donors(key, u)
        if gq == self._cur:
            return
        if gq not in self._cache:
            ref = {v: np.stack([self.pool[i][3][v] for i in d]) for v in (("tas", "tasmax", "tasmin", "pr") if getattr(self, "need_temps", True) else ("pr",))}
            q_emp, w_emp = empirical_reference_weighted(ref, w, self.tmode, getattr(self, "ptl", False),
                                                        temps=getattr(self, "need_temps", True))
            qf = np.stack([np.asarray(self.curves[self.pool[i][0]][self.pool[i][1]], np.float32) for i in d])
            wn = (w / w.sum()).astype(np.float32)
            wf = np.einsum("y,ymc->mc", wn, np.stack([wet_fraction(q[:, I_PR].astype(np.float64), self.pl) for q in qf]))
            if len(self._cache) >= 6:
                self._cache.pop(next(iter(self._cache)))
            self._cache[gq] = (q_emp, w_emp, np.einsum("y,y...->...", wn, qf), wf.astype(np.float32), None)
        self.q_emp, self.w_emp, self.qf_ref, self.wf_ref, self.qc_emp = self._cache[gq]
        self._cur = gq


# ------------------------------------------------------------------ `_mc3` / `_oy<s>`: occurrence chain v2
SEASON_OF_MONTH = np.array([(m + 1) // 3 % 4 for m in range(12)])
GH_X, GH_W = np.polynomial.hermite.hermgauss(5)


def occ_counts_k(pr: np.ndarray, order: int, per_month: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """occ_counts for a chain of any order: state = the last `order` wet flags (oldest = highest bit); counts per
    season (NS, ...) or per month (12, ...) (`_om`)."""
    C, nq = pr.shape[-1], 2 ** order
    w = (pr >= 1.0).reshape(-1, C)
    grp, G = (MONTH_OF_DOY, 12) if per_month else (SEASON_OF_DOY, NS)
    se = np.tile(grp, pr.shape[0])[order:]
    st = sum(w[j:len(w) - order + j].astype(np.int64) << (order - 1 - j) for j in range(order))
    y = w[order:]
    k, n = np.zeros((G, nq, C)), np.zeros((G, nq, C))
    for s in range(G):
        ms = se == s
        for q in range(nq):
            m = st[ms] == q
            n[s, q] = m.sum(0)
            k[s, q] = (m & y[ms]).sum(0)
    return k, n


def chain_wet_fraction(p: np.ndarray) -> np.ndarray:
    """p (..., 2^order) P(wet | state) -> stationary wet fraction (closed form for order 2, else batched solve)."""
    nq = p.shape[-1]
    if nq == 4:
        return mc2_wet_fraction(p)
    sh = p.shape[:-1]
    T = np.zeros(sh + (nq, nq))
    for q in range(nq):
        nx = (q << 1) & (nq - 1)
        T[..., q, nx + 1] = p[..., q]
        T[..., q, nx] = 1 - p[..., q]
    A = np.swapaxes(T, -1, -2) - np.eye(nq)
    A[..., -1, :] = 1.0
    rhs = np.zeros(sh + (nq, 1))
    rhs[..., -1, 0] = 1.0
    return np.linalg.solve(A, rhs)[..., 0][..., 1::2].sum(-1)


def year_logit_sd(pr_series: list[np.ndarray], window: int = 21) -> np.ndarray:
    """Year x season random-effect sd (NS, C): sd over years of the season-mean residual of logit(monthly wet fraction)
    after a `window`-year running mean per series (stand-in for the cell-month mean + forced trend)."""
    from scipy.ndimage import uniform_filter1d
    res = []
    for pr in pr_series:
        wf = np.stack([(pr[:, MONTH_OF_DOY == m] >= 1.0).mean(1) for m in range(12)], 1)      # (Y, 12, C)
        lw = logit(np.clip(wf, 1 / 60, 1 - 1 / 60))
        res.append(lw - uniform_filter1d(lw, window, axis=0, mode="nearest"))
    r = np.concatenate(res)
    return np.stack([r[:, SEASON_OF_MONTH == s].mean(1).std(0) for s in range(NS)]).astype(np.float32)


@dataclass
class OccModel:
    """Occurrence chain v2 (`_mc3`, `_oy<s>`): logits (NS, 2^order, C) of P(wet | last `order` days); sd (NS, C) of a
    year x season random logit effect (None = off). Anchored per MONTH: the logit shift d solves
    E_eta[stationary wet fraction(logits + d + eta)] = the marginal's monthly wet probability (5-node Gauss-Hermite).
    dry_only (`_oyd`): eta acts only on states whose last day is dry (onset probability, not wet-spell persistence)."""
    order: int
    logits: np.ndarray
    sd: np.ndarray | None = None
    dry_only: bool = False
    per_month: bool = False      # `_om`: logits (12, 2^order, C) per calendar month instead of per season

    def sliced(self, sl) -> "OccModel":
        return OccModel(self.order, self.logits[..., sl], None if self.sd is None else self.sd[..., sl], self.dry_only,
                        self.per_month)

    def eta_mask(self) -> np.ndarray:
        """(2^order,) 1 where eta acts on the state."""
        nq = 2 ** self.order
        return ((np.arange(nq) & 1) == 0).astype(np.float64) if self.dry_only else np.ones(nq)

    def month_logits(self, wm: np.ndarray, iters: int = 30) -> np.ndarray:
        """wm (12, C) target wet probability -> shifted logits (12, C, 2^order)."""
        Lm = np.moveaxis((self.logits if self.per_month else self.logits[SEASON_OF_MONTH]).astype(np.float64), 1, -1)
        tgt = np.clip(wm.astype(np.float64), 1e-3, 0.999)
        sm = None if self.sd is None else self.sd[SEASON_OF_MONTH].astype(np.float64)
        lo, hi = np.full(tgt.shape, -20.0), np.full(tgt.shape, 20.0)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if sm is None:
                f = chain_wet_fraction(expit(Lm + mid[..., None]))
            else:
                em = self.eta_mask()
                f = sum(w / np.sqrt(np.pi) * chain_wet_fraction(expit(Lm + mid[..., None]
                                                                      + (np.sqrt(2) * sm * x)[..., None] * em))
                        for x, w in zip(GH_X, GH_W))
            up = f < tgt
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return Lm + (0.5 * (lo + hi))[..., None]

    def draw_eta(self, rng: np.random.Generator, R: int) -> np.ndarray:
        C = self.logits.shape[-1]
        if self.sd is None:
            return np.zeros((NS, R, C), np.float32)
        return (rng.standard_normal((NS, R, C)) * self.sd[:, None, :]).astype(np.float32)


def occ_year(occ, marg, key: str, u: int, rng: np.random.Generator, R: int):
    """Per-year occurrence state for simulate / simulate_grid: (day -> logits (C, NQ)) source and eta."""
    if isinstance(occ, OccModel):
        return occ.month_logits(marg.monthly(key, u)[1]), occ.draw_eta(rng, R)
    wd = marg.wet_daily(key, u).astype(np.float64)                                           # mc2 (unchanged)
    Lday = np.moveaxis(occ[SEASON_OF_DOY].astype(np.float64), 1, -1)
    return Lday + mc2_shift(Lday, np.clip(wd, 1e-3, 0.999))[..., None], None


def occ_step(occ, Ly, eta, d: int, state: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One day of occurrence: returns (wet (R, C), new state)."""
    C = state.shape[1]
    ci = np.arange(C)[None, :]
    if isinstance(occ, OccModel):
        lg = Ly[MONTH_OF_DOY[d]][ci, state] + (eta[SEASON_OF_DOY[d]] * (state & 1 == 0) if occ.dry_only
                                               else eta[SEASON_OF_DOY[d]])
        nq = 2 ** occ.order
    else:
        lg = Ly[d][ci, state]
        nq = 4
    wet = rng.random(state.shape) < expit(lg)
    return wet, ((state << 1) & (nq - 1)) + wet


class QSNKIMarginal(QSNKMarginal):
    """`qsnk<K>i` (qsn v3): the qsnk kernel reference built only at Ghat grid nodes (step QSNKI_STEP, all nodes cached
    for the cell chunk) and interpolated linearly in Ghat between the two neighbouring nodes (curves, wet fraction,
    qshift reference). Same estimator as qsnk up to the interpolation; far fewer reference builds."""

    def _node(self, i: int) -> tuple:
        from .qdm import wet_fraction
        if i not in self._cache:
            dist = np.abs(self.pg - i * QSNKI_STEP)
            d = np.argsort(dist, kind="stable")[:self.k]
            h = dist[d[-1]] * 1.0001 * QSNK_H_MULT + 1e-6
            w = np.clip(1 - (dist[d] / h) ** 3, 0.0, None) ** 3
            ref = {v: np.stack([self.pool[j][3][v] for j in d])
                   for v in (("tas", "tasmax", "tasmin", "pr") if getattr(self, "need_temps", True) else ("pr",))}
            q_emp, w_emp = empirical_reference_weighted(ref, w, self.tmode, getattr(self, "ptl", False),
                                                        temps=getattr(self, "need_temps", True))
            qf = np.stack([np.asarray(self.curves[self.pool[j][0]][self.pool[j][1]], np.float32) for j in d])
            wn = (w / w.sum()).astype(np.float32)
            wf = np.einsum("y,ymc->mc", wn, np.stack([wet_fraction(q[:, I_PR].astype(np.float64), self.pl) for q in qf]))
            self._cache[i] = (q_emp, w_emp, np.einsum("y,y...->...", wn, qf), wf.astype(np.float32))
        return self._cache[i]

    def _set_reference(self, key: str, u: int) -> None:
        g = float(self.ghat[key][u])
        if g == self._cur:
            return
        x = g / QSNKI_STEP
        i0 = int(np.floor(x))
        a = np.float32(x - i0)
        n0, n1 = self._node(i0), self._node(i0 + 1)
        self.q_emp, self.w_emp, self.qf_ref, self.wf_ref = ((1 - a) * p + a * q for p, q in zip(n0, n1))
        self.qc_emp = None
        self._cur = g


QSNKI_STEP = 0.05
