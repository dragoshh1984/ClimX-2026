"""Green's-function (linear response function) forced-response engine, G-01 (experiments/research/TODO.md).

Per cell c, calendar month m and variable v the forced monthly mean is a sum of impulse responses to forcing agents:

    y(t) = a0 + sum_agent sum_k a[agent, k] * EF(F_agent, tau_k)(t)

EF(x, tau) is the unit-gain exponential filter acc += (x - acc) / tau, started in 1850 at the 1850 value (a discrete
convolution with the normalized kernel exp(-t/tau)/tau; tau = 1 is the forcing itself). The time constants tau_k are
shared by every cell and agent; the coefficients a are per cell x month x variable. Unlike idxfit v13, nothing goes
through an emulated global-mean temperature: each cell gets its own mix of fast and slow responses to each agent.

Agents (ClimX forcing files only, rule 5; the radiative-forcing formulas are physics structure, no fitted
external parameters):
  co2     5.35 ln(CO2 / 278)                                                   W m-2
  nonco2  0.036 (sqrt CH4 - sqrt 722) + 0.12 (sqrt N2O - sqrt 270) + 0.00025 (CFC11eq - CFC11eq_1850)   W m-2
  ghg     co2 + nonco2
  so2, bc, om   global emission / its 1850-2014 mean (dimensionless)
  so2e<j> j-th principal component of the area-weighted SO2 emission maps (EOFs fitted on the fold's training
          rows only; PCs scaled to unit sd on those rows)

Fit: ridge with an unpenalized intercept on standardized columns, penalty lam relative to the row count
(the convention of climx.shift), optionally shrunk toward the (month, AR6 region) mean coefficients with strength
pool. Because the design is the same for every cell, the whole (month x cell) target matrix is one linear solve.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_HIST = 165
N_ALL = 251
COARSEN = 4          # SO2 maps: 192 x 288 summed over 4 x 4 blocks -> 48 x 72 for the EOFs


def ef(x: np.ndarray, tau: float) -> np.ndarray:
    """Unit-gain exponential (impulse-response) filter along axis 0."""
    if tau < 1.0:
        raise ValueError(f"tau must be >= 1 year, got {tau}")
    x = np.asarray(x, np.float64)
    out = np.empty_like(x)
    acc = x[0].copy()
    for i in range(len(x)):
        acc = acc + (x[i] - acc) / tau
        out[i] = acc
    return out


def _load_forcing(full_cache: Path, key: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    h = np.load(full_cache / "forcing_historical.npz")
    s = np.load(full_cache / f"forcing_{key}.npz")
    glob = {k: np.concatenate([h[k], s[k]]).astype(np.float64)
            for k in ("CO2", "CH4", "N2O", "CFC11eq", "gSO2", "gBC", "gOM")}
    if len(glob["CO2"]) != N_ALL:
        raise ValueError(f"{key}: {len(glob['CO2'])} forcing years, expected {N_ALL}")
    so2 = np.concatenate([h["so2"], s["so2"]]).astype(np.float64)      # (251, 192, 288)
    return glob, so2


def coarse_so2(so2: np.ndarray) -> np.ndarray:
    """(Y, 192, 288) emission flux -> (Y, 48*72) area-weighted block sums (emitted mass up to a constant)."""
    y, ny, nx = so2.shape
    lat = np.linspace(-90 + 90 / ny, 90 - 90 / ny, ny)
    m = so2 * np.cos(np.deg2rad(lat))[None, :, None]
    m = m.reshape(y, ny // COARSEN, COARSEN, nx // COARSEN, COARSEN).sum((2, 4))
    return m.reshape(y, -1)


@dataclass
class AerBasis:
    """SO2-map EOFs fitted on training rows only."""
    mean: np.ndarray       # (cells,)
    eofs: np.ndarray       # (k, cells)
    pc_sd: np.ndarray      # (k,)

    @classmethod
    def fit(cls, maps: list[np.ndarray], k: int) -> "AerBasis":
        x = np.concatenate(maps)                       # (rows, cells)
        mu = x.mean(0)
        _, sv, vt = np.linalg.svd(x - mu, full_matrices=False)
        eofs = vt[:k]
        pcs = (x - mu) @ eofs.T
        return cls(mu, eofs, pcs.std(0))

    def project(self, m: np.ndarray) -> np.ndarray:
        return ((m - self.mean) @ self.eofs.T) / self.pc_sd


def agent_series(full_cache: Path, key: str, basis: AerBasis | None) -> dict[str, np.ndarray]:
    """key (ssp126 / ssp245 / ssp370 / ssp585) -> agent name -> (251,) forcing series 1850-2100."""
    g, so2 = _load_forcing(full_cache, key)
    co2 = 5.35 * np.log(g["CO2"] / 278.0)
    nonco2 = (0.036 * (np.sqrt(g["CH4"]) - np.sqrt(722.0)) + 0.12 * (np.sqrt(g["N2O"]) - np.sqrt(270.0))
              + 0.00025 * (g["CFC11eq"] - g["CFC11eq"][0]))
    out = {"co2": co2, "nonco2": nonco2, "ghg": co2 + nonco2}
    for name, k in (("so2", "gSO2"), ("bc", "gBC"), ("om", "gOM")):
        out[name] = g[k] / g[k][:N_HIST].mean()
    if basis is not None:
        pcs = basis.project(coarse_so2(so2))
        for j in range(pcs.shape[1]):
            out[f"so2e{j}"] = pcs[:, j]
    return out


def fold_basis(full_cache: Path, train: list[str], k: int) -> AerBasis:
    """EOFs of the SO2 maps on the training rows: historical once + each training SSP's 2015-2100."""
    maps = []
    for i, s in enumerate(train):
        _, so2 = _load_forcing(full_cache, s)
        c = coarse_so2(so2)
        maps.append(c if i == 0 else c[N_HIST:])
    return AerBasis.fit(maps, k)


def design(agents: dict[str, np.ndarray], names: list[str], taus: tuple[float, ...]) -> np.ndarray:
    """(251, len(names) * len(taus)) columns EF(F_agent, tau_k)."""
    return np.stack([ef(agents[n], t) for n in names for t in taus], axis=1)


@dataclass
class Ridge:
    mu: np.ndarray        # (P,)
    sd: np.ndarray        # (P,)
    y0: np.ndarray        # (M,) intercept
    B: np.ndarray         # (P, M)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.y0 + ((x - self.mu) / self.sd) @ self.B


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float, pool: float = 0.0, group: np.ndarray | None = None,
              w_col: np.ndarray | None = None) -> Ridge:
    """x (N, P), y (N, M). B = (Xs'Xs + N(lam + pool) I)^-1 (Xs'Yc + N pool B_grp), B_grp = the w_col-weighted mean
    of the plain ridge coefficients over the columns of each group (pool = 0: plain ridge)."""
    n = x.shape[0]
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-12)
    xs = (x - mu) / sd
    y0 = y.mean(0)
    xty = xs.T @ (y - y0)
    g = xs.T @ xs
    eye = np.eye(x.shape[1])
    b = np.linalg.solve(g + n * lam * eye, xty)
    if pool > 0:
        if group is None or w_col is None:
            raise ValueError("pool > 0 needs group and w_col")
        ng = int(group.max()) + 1
        wsum = np.bincount(group, weights=w_col, minlength=ng)
        bg = np.stack([np.bincount(group, weights=w_col * b[p], minlength=ng) for p in range(b.shape[0])])
        bg = bg / np.maximum(wsum, 1e-30)
        b = np.linalg.solve(g + n * (lam + pool) * eye, xty + n * pool * bg[:, group])
    return Ridge(mu, sd, y0, b)


def smooth_target(hist_mm: np.ndarray, ssp_mm: np.ndarray, hw: int = 10) -> np.ndarray:
    """(86, ...) centred (2 hw + 1)-y running mean of the SSP's monthly means, the last hw historical years padding
    the left edge and the window shrinking at 2100 (= run_idxfit.smooth_truth_mm)."""
    ser = np.concatenate([hist_mm[-hw:], ssp_mm]).astype(np.float64) if hw else ssp_mm.astype(np.float64)
    cs = np.concatenate([np.zeros_like(ser[:1]), ser.cumsum(0)])
    n = len(ser)
    ix = np.arange(n)
    lo, hi = np.clip(ix - hw, 0, n), np.clip(ix + hw + 1, 0, n)
    out = (cs[hi] - cs[lo]) / (hi - lo).reshape((-1,) + (1,) * (ser.ndim - 1))
    return out[hw:]


# ------------------------------------------------------------------ v2: rank-1 response per agent
def agent_components(x_rows: np.ndarray, y_rows: np.ndarray, lam: float, n_agents: int, n_taus: int,
                     x_all: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fit y (N, G) (global or per-group mean series) on the GRF design x (N, A*T); return, per scenario key, the
    per-agent response components (251, G, A): comp_a = sum_k B[a, k] * standardized EF(F_a, tau_k). The intercept
    is left out (each cell's own intercept absorbs it)."""
    m = fit_ridge(x_rows, y_rows, lam)
    out = {}
    for k, x in x_all.items():
        xs = (x - m.mu) / m.sd                                            # (251, A*T)
        comp = xs[:, :, None] * m.B[None]                                 # (251, A*T, G)
        out[k] = comp.reshape(len(x), n_agents, n_taus, -1).sum(2).transpose(0, 2, 1)   # (251, G, A)
    return out


# ------------------------------------------------------------------ v3: GMT-level Green's function -> per-cell loadings
def gmt_components(agents: dict[str, dict[str, np.ndarray]], train: list[str], gmt: dict[str, np.ndarray],
                   names: list[str], taus: tuple[float, ...], lam: float = 0.0) -> dict[str, np.ndarray]:
    """Stage 1: fit the training runs' (21-y smoothed) GMT on the GRF design (historical once + each training SSP's
    2015-2100) and return, per key in `agents`, the per-agent components (251, A) of the fitted GMT (no intercept).
    GMT is far less noisy than any cell, so the agent x tau weights are fitted unpenalized by default (lam = 0)."""
    x = {k: design(a, names, taus) for k, a in agents.items()}
    xr = np.concatenate([x[train[0]][:N_HIST]] + [x[s][N_HIST:] for s in train])
    yr = np.concatenate([gmt[train[0]][:N_HIST]] + [gmt[s][N_HIST:] for s in train])[:, None]
    return {k: c[:, 0, :] for k, c in agent_components(xr, yr, lam, len(names), len(taus), x).items()}


def cell_design(comp: np.ndarray, mode: str) -> np.ndarray:
    """(Y, A) agent components -> per-cell design: 'agents' = one loading per agent, 'sum' = one loading on their sum
    (pattern scaling on the GRF's GMT)."""
    if mode == "agents":
        return comp
    if mode == "sum":
        return comp.sum(1, keepdims=True)
    raise ValueError(f"unknown cell design {mode!r}")


# ------------------------------------------------------------------ `_grfg`: Green's-function GMT in place of Ghat
GRFG_TAUS: tuple[float, ...] = (2.0, 1000.0)      # Ghat's own two boxes (run_tformer.TAUS), fixed a priori
GRFG_AGENTS: tuple[str, ...] = ("ghg", "so2")     # GHG incl. halocarbons (the only structural change vs Ghat), SO2


def grf_gmt(full_cache: Path, keys: list[str], train: list[str], gsm: dict[str, np.ndarray],
            fit_end: int | None = None) -> dict[str, np.ndarray]:
    """key -> (251,) emulated GMT: unpenalized least squares of the training runs' 21-y smoothed GMT (historical rows
    of train[0] + each training SSP's rows < fit_end) on [1, EF(F_agent, tau)] for GRFG_AGENTS x GRFG_TAUS.
    Same design as climx.emulate.GmtEmulator except the GHG forcing includes halocarbons (CFC11eq)."""
    end = fit_end or N_ALL
    ag = {k: agent_series(full_cache, k, None) for k in set(keys) | set(train)}
    x = {k: design(a, list(GRFG_AGENTS), GRFG_TAUS) for k, a in ag.items()}
    xr = np.concatenate([x[train[0]][:N_HIST]] + [x[s][N_HIST:end] for s in train])
    yr = np.concatenate([np.asarray(gsm[train[0]], np.float64)[:N_HIST]]
                        + [np.asarray(gsm[s], np.float64)[N_HIST:end] for s in train])
    if not np.all(np.isfinite(yr)):
        raise ValueError("grf_gmt: non-finite GMT in the fit rows")
    m = fit_ridge(xr, yr[:, None], 0.0)
    return {k: m.predict(x[k])[:, 0] for k in keys}
