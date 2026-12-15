"""Full-grid (192 x 72, ocean included) simulation for the mvx cloud arms (experiments/mvx/DESIGN.md steps 1-2).

  cld  the cloud (mvx_cloud, layer 4) alone evolves a full-grid latent state; on the run's land cells its simulated
       score is used as the layer-1 latent and mapped through the forced marginals (layer 5). Ocean is simulated, never
       mapped or scored.
  hyb  the cloud is one more expert `cl` in the log-linear pool of the per-cell experts (pd, sd, sm, rm, sl). The state
       is one full-grid map per variable: on the run's land cells it is the pooled layer-1 latent, elsewhere the
       cloud's own simulated score; `cl` forecasts tomorrow's land score from today's full map.

Approximation (v1, coordinator decision 2026-11-30): the cloud is fitted in its stand-in score space
(mvx_cloud.anomaly_scores: temperatures relative to an 11-y running mean, day-of-year standardized; pr censored
mid-rank) and its scores are treated as layer-1 latents on land (both ~ N(0, 1)). In `hyb` the pooling weights of `cl`
are fitted on stand-in-map forecasts of the layer-1 targets; in simulation `cl` reads the mixed map.

Same-day coupling of the 4 variables: the cloud's smooth unit-variance noise fields are mixed per grid cell by a 4 x 4
Cholesky factor (per season; identity on ocean), so each variable keeps its spatial noise structure and the
cross-variable correlation is the fitted copula. cld: correlation of the cloud's one-step residuals per AR6 region x
season; hyb: of the pooled residuals (as the reg arm) on the run's cells, the cld copula on other land.
Simulation runs in batches of realizations over the whole grid (the cloud needs the full map).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from . import mvx as M
from . import mvx_cloud as MC

N = MC.N_CELLS


def cloud_mean(X: np.ndarray, params: MC.CloudParams, doy: int) -> tuple[np.ndarray, np.ndarray]:
    """X (NV, R, N) maps of day-of-year `doy` -> cloud mean of the next day (NV, R, N) and its sd (NV, N)."""
    w = int(params.window_of_doy[doy])
    mean = np.empty_like(X)
    for vi, v in enumerate(params.vars):     # cloud variables in latent-slot order (tas, up|tasmax, dn|tasmin, pr)
        mean[vi] = MC.expert({v: X[vi]}, params, doy)[v][0]
    sd = np.stack([params.sigma[v][w] for v in params.vars]).astype(np.float32)
    return mean, sd


def cl_forecasts(scores: np.ndarray, params: MC.CloudParams, var: str, pos: np.ndarray) -> np.ndarray:
    """scores (Y, 365, N) stand-in maps of one variable -> (Y, 365, C) cloud forecast of day d from day d-1 at the
    cells `pos` (d = 0 left at 0: the Dec 31 -> Jan 1 pair is not modelled)."""
    out = np.zeros(scores.shape[:2] + (len(pos),), np.float32)
    for d in range(1, 365):
        out[:, d] = MC.expert({var: scores[:, d - 1]}, params, d - 1)[var][0][:, pos]
    return out


def residual_corr_sums(res: dict[str, np.ndarray], d: np.ndarray, region: np.ndarray, sums: np.ndarray,
                       counts: np.ndarray) -> None:
    """Accumulate cross-products of standardized residuals. res var -> (n_days, N) on days with day of year d;
    sums (NS, n_regions, NV, NV), counts (NS, n_regions); region (N,) region index (-1 = skip)."""
    R = np.stack(list(res.values()), axis=-1)                                 # (n, N, NV), latent-slot order
    ok = region >= 0
    for s in range(M.NS):
        m = M.SEASON_OF_DOY[d] == s
        if not m.any():
            continue
        Rs = R[m][:, ok]                                                      # (n_s, N_ok, NV)
        prod = np.einsum("ncv,ncw->cvw", Rs.astype(np.float64), Rs)           # (N_ok, NV, NV)
        np.add.at(sums[s], region[ok], prod)
        np.add.at(counts[s], region[ok], m.sum())


def chol_from_sums(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """(NS, nreg, NV, NV) cross-product sums -> Cholesky factors of the correlation (identity where no data)."""
    out = np.broadcast_to(np.eye(M.NV), sums.shape).copy()
    for s in range(sums.shape[0]):
        for r in range(sums.shape[1]):
            if counts[s, r] > 10:
                C = sums[s, r] / counts[s, r]
                dd = np.sqrt(np.maximum(np.diag(C), 1e-9))
                out[s, r] = M.nearest_corr_chol(C / dd[:, None] / dd[None])
    return out


class LandMemory:
    """Ring buffer of the pooled cells' latent history and the derived expert features (same definitions as
    mvx.simulate / SeriesFeatures)."""

    def __init__(self, init: np.ndarray, R: int):
        if init.shape[0] != M.INIT_DAYS:
            raise ValueError(f"init needs {M.INIT_DAYS} days, got {init.shape}")
        C = init.shape[2]
        self.ring = np.empty((M.RING, M.NV, R, C), np.float32)
        for t in range(M.INIT_DAYS):
            self.ring[t % M.RING] = init[t][:, None, :]
        self.t = M.INIT_DAYS
        self.rsum = np.stack([init[-w:].sum(0, dtype=np.float64) for w in M.RM_W])[:, :, None, :].repeat(R, 2)
        self.mm = np.zeros((3, 12, M.NV, R, C), np.float32)
        self.n_init_y = M.INIT_DAYS // 365
        iy = init.reshape(self.n_init_y, 365, M.NV, C)
        for k in range(3):
            ya = self.n_init_y - 1 - k
            for m in range(12):
                self.mm[ya % 3, m] = iy[ya][M.MONTH_OF_DOY == m].mean(0)[:, None, :]
        self.smf = None

    def features(self, experts: tuple[str, ...], d: int, yabs: int) -> list[np.ndarray]:
        m = int(M.MONTH_OF_DOY[d])
        if d == 0 or M.MONTH_OF_DOY[d - 1] != m:
            self.smf = np.stack([self.mm[(yabs - k) % 3, m] for k in (1, 2, 3)])
        lag = self.ring[(self.t - M.LAGS) % M.RING]
        parts = []
        for e in experts:
            kind = M.EXPERT_KIND[e][0]
            if kind == "lag":
                a, b = M.LAG_INDEX[e]
                parts.append(lag[a:b])
            elif kind == "month":
                parts.append(self.smf)
            else:
                parts.append((self.rsum / M.RM_W[:, None, None, None]).astype(np.float32))
        return parts

    def push(self, z: np.ndarray, d: int, yabs: int, zy: np.ndarray) -> None:
        for i, w in enumerate(M.RM_W):
            self.rsum[i] += z - self.ring[(self.t - w) % M.RING]
        self.ring[self.t % M.RING] = z
        self.t += 1
        if d == 364 or M.MONTH_OF_DOY[d + 1] != M.MONTH_OF_DOY[d]:
            m = int(M.MONTH_OF_DOY[d])
            self.mm[yabs % 3, m] = zy[M.MONTH_OF_DOY == m].mean(0)


CL_VAR_FLOOR = 1e-6   # floor of the cloud expert variance in the hyb pool (`_clt`: 0.05 ** 2; set by run_mvx)


def hyb_year_params(sp: M.SimParams, g: float) -> dict[str, np.ndarray]:
    """llp numerator form for the per-cell experts (the last pooling weight is `cl`): precision P_int = sum_e a_e,
    numerator coefficients sum_e a_e b_e, and w_cl = exp(theta_cl + beta_cl g)."""
    E = len(sp.experts)
    eta = sp.theta + sp.beta * g                                              # (NS, NV, C, E + 1)
    beff = [M._eff_b(sp.b[e], g).astype(np.float32) for e in sp.experts]
    s2 = np.stack([sp.s2[e] for e in sp.experts], axis=-1).astype(np.float32)
    a = np.exp(eta[..., :E]) / s2
    c0 = sum(a[..., i] * beff[i][..., 0] for i in range(E))
    Ck = np.concatenate([a[..., i, None] * beff[i][..., 1:] for i in range(E)], axis=-1)
    return {"c0": c0.astype(np.float32), "Ck": np.ascontiguousarray(Ck.transpose(0, 3, 1, 2), np.float32),
            "Pint": a.sum(-1).astype(np.float32), "wcl": np.exp(eta[..., E]).astype(np.float32)}


def simulate_grid(mode: str, params: MC.CloudParams, pos: np.ndarray, marg: M.ForcedMarginal, key: str, us: range,
                  X0: np.ndarray, chol: np.ndarray, R: int, rng: np.random.Generator,
                  index_fn: Callable[[dict, dict | None, int], dict[str, np.ndarray]],
                  sp: M.SimParams | None = None, init: np.ndarray | None = None, g_years: np.ndarray | None = None,
                  occ: np.ndarray | None = None, tcpl: np.ndarray | None = None,
                  cl_bias: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """mode cld | hyb. pos (C,) grid positions of the run's cells; X0 (NV, N) full map of the last initial day
    (31 Dec 2014); chol (NS, N, NV, NV) per-cell copula factors. hyb also needs sp (experts without `cl`; theta/beta
    carry E + 1 columns, `cl` last), init (INIT_DAYS, NV, C) layer-1 history and g_years. occ (NS, 4, C) `_mc2` logits
    (occurrence from the chain, pr latent = intensity rank; see mvx.simulate). Returns index sums over the R
    realizations (len(us), C) and diagnostic sums.
    hyb only: tcpl (NS, 2, C) `_tcpl` coupling (experts, lag memory and pooling in the coupled space; the cloud mean and
    variance are mapped into it, the grid keeps raw slots); cl_bias (NS, NV, C) `_cla` mean cloud error (coupled space)
    removed from the cloud mean."""
    if mode not in ("cld", "hyb"):
        raise ValueError(mode)
    if X0.shape != (M.NV, N) or chol.shape != (M.NS, N, M.NV, M.NV):
        raise ValueError(f"X0 {X0.shape} chol {chol.shape}")
    C = len(pos)
    X = np.ascontiguousarray(np.broadcast_to(X0[:, None, :], (M.NV, R, N)), np.float32)
    mem = None
    if mode == "hyb":
        if sp is None or init is None or g_years is None or sp.rule != "llp":
            raise ValueError("hyb needs llp SimParams, init and g_years")
        mem = LandMemory(init, R)
        x0 = init[-1].copy()                                                   # (NV, C), 31 Dec (season 0)
        if tcpl is not None:
            r0 = tcpl[0]
            x0[1:3] = r0 * x0[:1] + np.sqrt(1 - r0 ** 2) * x0[1:3]
        X[:, :, pos] = x0[:, None, :]
    acc: dict[str, np.ndarray] = {}
    diag = {"lat_s1": np.zeros(M.NV), "lat_s2": np.zeros(M.NV), "lat_s11": np.zeros(M.NV), "lat_s15": np.zeros(M.NV),
            "lat_n": 0.0, "lat_n11": 0.0, "lat_n15": 0.0}
    zy = np.empty((365, M.NV, R, C), np.float32)
    prev_fields = None
    n_init_y = M.INIT_DAYS // 365
    wet_y = np.zeros((365, R, C), bool) if occ is not None else None
    ostate = None
    ci = np.arange(C)[None, :]
    for yi, u in enumerate(us):
        yabs = n_init_y + yi
        P = hyb_year_params(sp, float(g_years[yi])) if mode == "hyb" else None
        if occ is not None:
            Ly, eta = M.occ_year(occ, marg, key, u, rng, R)
            if ostate is None and isinstance(occ, M.OccModel):
                ostate = np.zeros((R, C), np.int64)                           # start dry (Jan 2015 is burn-in)
            elif ostate is None:                                              # mc2: as before
                w0 = rng.random((2, R, C)) < marg.wet_daily(key, u)[0][None, None, :]
                ostate = 2 * w0[0].astype(np.int64) + w0[1]
        for d in range(365):
            if occ is not None:
                wet_y[d], ostate = M.occ_step(occ, Ly, eta, d, ostate, rng)
            dp = (d - 1) % 365
            s = int(M.SEASON_OF_DOY[d])
            mean, sd = cloud_mean(X, params, dp)
            eps = np.stack([MC.spatial_noise(params, v, dp, R, rng) for v in params.vars])   # (NV, R, N)
            eps = np.einsum("nvw,wrn->vrn", chol[s], eps).astype(np.float32)
            Xn = mean + sd[:, None, :] * eps
            if mode == "hyb":
                F = np.concatenate(mem.features(sp.experts, d, yabs), axis=0)  # (K, NV, R, C)
                num = np.einsum("kvrc,kvc->vrc", F, P["Ck"][s]) + P["c0"][s][:, None, :]
                mcl, scl = mean[:, :, pos], sd[:, pos] ** 2
                if tcpl is not None:
                    r = tcpl[s]                                                         # (2, C)
                    mcl = mcl.copy()
                    mcl[1:3] = (mcl[1:3] - r[:, None, :] * mcl[:1]) / np.sqrt(1 - r ** 2)[:, None, :]
                    scl = scl.copy()
                    scl[1:3] = (scl[1:3] + r ** 2 * scl[:1]) / (1 - r ** 2)
                if cl_bias is not None:
                    mcl = mcl - cl_bias[s][:, None, :]
                a_cl = P["wcl"][s] / np.maximum(scl, CL_VAR_FLOOR)                     # (NV, C)
                Pt = P["Pint"][s] + a_cl
                mu = (num + a_cl[:, None, :] * mcl) / Pt[:, None, :]
                zc = np.clip(mu + eps[:, :, pos] / np.sqrt(Pt)[:, None, :], -M.Z_CLIP, M.Z_CLIP)
                if tcpl is not None:
                    zr = zc.copy()
                    zr[1:3] = r[:, None, :] * zc[:1] + np.sqrt(1 - r ** 2)[:, None, :] * zc[1:3]
                    Xn[:, :, pos] = zr
                else:
                    Xn[:, :, pos] = zc
            X = np.clip(Xn, -M.Z_CLIP, M.Z_CLIP)
            zy[d] = zc if mode == "hyb" else X[:, :, pos]
            if mem is not None:
                mem.push(zy[d], d, yabs, zy)
        diag["lat_s1"] += zy.sum((0, 2, 3), dtype=np.float64)
        diag["lat_s2"] += (zy.astype(np.float64) ** 2).sum((0, 2, 3))
        diag["lat_s11"] += (zy[1:].astype(np.float64) * zy[:-1]).sum((0, 2, 3))
        diag["lat_s15"] += (zy[5:].astype(np.float64) * zy[:-5]).sum((0, 2, 3))
        diag["lat_n"] += 365 * R * C
        diag["lat_n11"] += 364 * R * C
        diag["lat_n15"] += 360 * R * C
        zv = zy if tcpl is None else np.clip(M.tcpl_inverse(zy, tcpl), -M.Z_CLIP, M.Z_CLIP)
        f = marg.to_value(key, u, zv) if occ is None else marg.to_value(key, u, zv, wet=wet_y)
        flat = {v: a.reshape(365, R * C) for v, a in f.items()}
        for k, x in M.phys_sums(flat["tas"], flat["pr"]).items():
            diag[k] = diag.get(k, 0.0) + x
        idx = index_fn(flat, prev_fields, yi)
        prev_fields = {v: a[-4:] for v, a in flat.items()}
        for k, a in idx.items():
            acc.setdefault(k, np.zeros((len(us), C)))[yi] = a.reshape(R, C).sum(0)
    return acc, diag
