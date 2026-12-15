"""Forcing dependence of the parts of idxfit's temperature fields that are copied unchanged from the donor year
(experiments/idxfit/JOURNAL.md, 2026-12-10 "tdep"):

  shape        `--t-warp qd`: the within-window distribution shape of the daily anomalies beyond mean and sd. Per cell,
               month and variable, the standardized quantiles z_l (levels TQ_LEVELS) of the within-month daily anomalies
               over a +-1-month window (months m-1, m, m+1; ~ +-30 days, centred on the month) are straight lines in the
               forcing features (ridge, as the mean response). A donor day at rank position p in its own month moves by
               strength * sd_month * [z(p; phi_target) - z(p; phi_donor)]; the month is then re-centred and re-scaled to
               its own mean and sd, so the monthly mean (A, kappa) and the within-month sd (S) stay those of v11.
  persistence  `--t-pers ar`: lag-1 autocorrelation r1 of the same anomalies as a straight line in the features; the
               donor's within-month anomalies are filtered y_t = w_t + c w_{t-1}, c = dr1 / (1 - r1^2) (first order of
               an AR(1)), then re-centred and re-scaled per month (mean and variance preserved).

Statistics definition (window_stats): anomaly = x - historical 1985-2014 day-of-year climatology (31-day circular
smooth) - the day's own month mean in that year. Everything here is computed on training scenarios only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from climx.members import MONTH_OF_DOY

TQ_LEVELS: tuple[float, ...] = (0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98)
N_STATS = 2 + len(TQ_LEVELS) + 2           # log sd, skew, z quantiles, lag-1 r, lag-3 r
I_LOGSD, I_SKEW, I_Z0, I_R1, I_R3 = 0, 1, 2, 2 + len(TQ_LEVELS), 3 + len(TQ_LEVELS)
MONTH_STARTS = np.concatenate([[0], np.cumsum(np.bincount(MONTH_OF_DOY, minlength=12))])
CLIM_YEARS = slice(135, 165)                # 1985-2014 rows of the historical segment


def _smooth_doy(x: torch.Tensor, window: int = 31) -> torch.Tensor:
    h = window // 2
    ext = torch.cat([x[-h:], x, x[:h]], dim=0)
    c = Fn.pad(torch.cumsum(ext.double(), dim=0), (0, 0, 1, 0))
    return ((c[window:] - c[:-window]) / window).float()


def window_stats(daily: np.ndarray, clim: torch.Tensor, chunk: int = 8) -> np.ndarray:
    """daily (Y, 365, C) one variable of one segment (numpy / memmap, K), clim (365, C) -> (Y, 12, N_STATS, C) float32.
    Window for month m: months m-1, m, m+1 (wrapping inside the year). Lag-k pairs stay inside a month."""
    moy = torch.as_tensor(MONTH_OF_DOY)
    lev = torch.tensor(TQ_LEVELS)
    n_y, _, n = daily.shape
    out = np.empty((n_y, 12, N_STATS, n), np.float32)
    ms = MONTH_STARTS
    for y0 in range(0, n_y, chunk):
        a = torch.as_tensor(np.asarray(daily[y0:y0 + chunk]), dtype=torch.float32) - clim[None]
        mm = torch.stack([a[:, ms[m]:ms[m + 1]].mean(1) for m in range(12)], 1)
        w = a - mm[:, moy]
        for m in range(12):
            nb = [(m - 1) % 12, m, (m + 1) % 12]
            seg = torch.cat([w[:, ms[j]:ms[j + 1]] for j in nb], 1)                   # (y, ~91, C)
            sd = seg.pow(2).mean(1).sqrt().clamp_min(1e-3)
            z = seg / sd[:, None]
            out[y0:y0 + chunk, m, I_LOGSD] = sd.log().numpy()
            out[y0:y0 + chunk, m, I_SKEW] = z.pow(3).mean(1).numpy()
            out[y0:y0 + chunk, m, I_Z0:I_R1] = torch.quantile(z, lev, dim=1).permute(1, 0, 2).numpy()
            for si, lag in ((I_R1, 1), (I_R3, 3)):
                num = sum((w[:, ms[j]:ms[j + 1] - lag] * w[:, ms[j] + lag:ms[j + 1]]).sum(1) for j in nb)
                den = sum(w[:, ms[j]:ms[j + 1]].pow(2).sum(1) for j in nb)
                out[y0:y0 + chunk, m, si] = (num / den.clamp_min(1e-6)).numpy()
    return out


def seg_stats(cache: Path, seg: str, var: str, root: Path = Path("outputs/idxfit/_tq")) -> np.ndarray:
    """(Y, 12, N_STATS, C) window statistics of segment `seg`, variable `var`; cached under outputs/idxfit/_tq/."""
    path = root / f"tq_{cache.name}_{seg}_{var}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    hist = np.load(cache / f"daily_hist_{var}.npy", mmap_mode="r")
    clim = _smooth_doy(torch.as_tensor(np.asarray(hist[CLIM_YEARS])).mean(0))
    st = window_stats(np.load(cache / f"daily_{seg}_{var}.npy", mmap_mode="r"), clim)
    root.mkdir(parents=True, exist_ok=True)
    np.save(path, st)
    return st


def interp_matrix(n: int, levels: tuple[float, ...], device: torch.device) -> torch.Tensor:
    """(n, L) weights interpolating level values to rank positions (r + 0.5) / n, flat beyond the outer levels."""
    lv = np.asarray(levels)
    pos = (np.arange(n) + 0.5) / n
    seg = np.clip(np.searchsorted(lv, pos) - 1, 0, len(lv) - 2)
    w = np.clip((pos - lv[seg]) / (lv[seg + 1] - lv[seg]), 0.0, 1.0)
    mat = np.zeros((n, len(lv)), np.float32)
    mat[np.arange(n), seg] = 1 - w
    mat[np.arange(n), seg + 1] += w
    return torch.as_tensor(mat, device=device)


def _restore_month(y: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """y (B, n, C) -> same days re-centred to mean mu and re-scaled to sd (B, 1, C) each."""
    yc = y - y.mean(1, keepdim=True)
    return mu + yc * (sd / yc.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6))


def shape_map(x: torch.Tensor, dz: torch.Tensor, strength: float, wmat: dict[int, torch.Tensor]) -> torch.Tensor:
    """x (B, 365, C) warped daily temperature, dz (B, 12, L, C) predicted change of the standardized window quantiles
    (target - donor) -> (B, 365, C). Each month keeps its own mean and sd; the days move by strength * sd * dz(rank)."""
    y = torch.empty_like(x)
    for m in range(12):
        sl = slice(int(MONTH_STARTS[m]), int(MONTH_STARTS[m + 1]))
        xm = x[:, sl]
        mu = xm.mean(1, keepdim=True)
        sd = (xm - mu).pow(2).mean(1, keepdim=True).sqrt()
        rank = xm.argsort(dim=1, stable=True).argsort(dim=1, stable=True)
        dn = torch.einsum("pl,blc->bpc", wmat[xm.shape[1]], dz[:, m]).gather(1, rank)
        y[:, sl] = _restore_month(xm + strength * sd * dn, mu, sd)
    return y


def ar_filter(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """x (B, 365, C) warped daily temperature, c (B, 12, C) filter coefficient per month -> (B, 365, C).
    Within-month anomalies w (about the month mean) are filtered y_t = w_t + c w_{t-1} (t-1 inside the same month;
    the first day of a month keeps w), then each month is re-centred and re-scaled to its own mean and sd."""
    y = torch.empty_like(x)
    for m in range(12):
        sl = slice(int(MONTH_STARTS[m]), int(MONTH_STARTS[m + 1]))
        xm = x[:, sl]
        mu = xm.mean(1, keepdim=True)
        sd = (xm - mu).pow(2).mean(1, keepdim=True).sqrt()
        w = xm - mu
        f = w.clone()
        f[:, 1:] += c[:, m][:, None] * w[:, :-1]
        y[:, sl] = _restore_month(f, mu, sd)
    return y


def month_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (B, 365, C) -> within-month standardized skewness and lag-1 autocorrelation, each (B, 12, C) (diagnostics)."""
    sk, r1 = [], []
    for m in range(12):
        w = x[:, MONTH_STARTS[m]:MONTH_STARTS[m + 1]]
        w = w - w.mean(1, keepdim=True)
        v = w.pow(2).mean(1).clamp_min(1e-6)
        sk.append(w.pow(3).mean(1) / v.pow(1.5))
        r1.append((w[:, 1:] * w[:, :-1]).sum(1) / w.pow(2).sum(1).clamp_min(1e-6))
    return torch.stack(sk, 1), torch.stack(r1, 1)


# ------------------------------------------------------------------ `_tqdp`: shape lines shrunk toward a region-pooled prior
def cell_suff(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-cell least-squares sufficient statistics (float64). x (R, C, K), y (R, M, C) ->
    G (C, K, K) = Xc'Xc, b (M, C, K) = Xc'Yc, yy (M, C) = sum Yc^2, xbar (C, K), ybar (M, C), n_rows."""
    x64, y64 = x.double(), y.double()
    xbar, ybar = x64.mean(0), y64.mean(0)
    xc, yc = x64 - xbar, y64 - ybar
    return {"G": torch.einsum("rck,rcl->ckl", xc, xc), "b": torch.einsum("rck,rmc->mck", xc, yc),
            "yy": yc.pow(2).sum(0), "xbar": xbar, "ybar": ybar, "n": torch.tensor(float(x.shape[0]))}


def solve_shrunk(st: dict, pen: torch.Tensor, lam: float, prior: torch.Tensor | None = None) -> torch.Tensor:
    """(M, C, K) coefficients (G + R diag(pen) + lam R I)^-1 (b + lam R prior); lam = 0 is the per-cell ridge,
    lam = inf returns the prior."""
    if np.isinf(lam):
        return prior.double()
    n, k = float(st["n"]), st["G"].shape[-1]
    a = st["G"] + n * torch.diag(pen.double())[None] + lam * n * torch.eye(k, dtype=torch.float64)[None]
    rhs = st["b"] if prior is None or lam == 0 else st["b"] + lam * n * prior.double()
    return torch.linalg.solve(a[None], rhs[..., None])[..., 0]


def pooled_prior(st: dict, pen: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """(M, C, K) coefficients shared by the cells of each group (per-cell centring), ridge pen relative to the pooled rows."""
    n_g = int(group.max()) + 1
    k = st["G"].shape[-1]
    g = torch.zeros(n_g, k, k, dtype=torch.float64).index_add_(0, group, st["G"])
    b = torch.zeros(st["b"].shape[0], n_g, k, dtype=torch.float64).index_add_(1, group, st["b"])
    cnt = torch.bincount(group, minlength=n_g).double()
    g = g + (cnt * float(st["n"]))[:, None, None] * torch.diag(pen.double())[None]
    return torch.linalg.solve(g[None], b[..., None])[..., 0][:, group]


def resid_var(st: dict, coef: torch.Tensor) -> torch.Tensor:
    """(M, C) in-sample residual variance of the fit `coef` (M, C, K)."""
    fit = torch.einsum("mck,mck->mc", coef, st["b"]) * 2 - torch.einsum("mck,ckl,mcl->mc", coef, st["G"], coef)
    return ((st["yy"] - fit) / float(st["n"])).clamp_min(1e-4)


# ------------------------------------------------------------------ `_tiavw`: interannual variance in 21-y windows
def window_logvar(r: torch.Tensor, seg: np.ndarray, hw: int = 10) -> torch.Tensor:
    """r (R, M, C) residual monthly means, seg (R,) segment ids (rows of one segment consecutive, historical = 0 first)
    -> (R, M, C) log of the centred (2 hw + 1)-year running mean of r^2 inside each segment; a scenario segment's left
    edge is padded with the last hw historical rows (they branch from the end of the historical run)."""
    out = torch.empty_like(r, dtype=torch.float64)
    hist = np.flatnonzero(seg == 0)
    for s in np.unique(seg):
        rows = np.flatnonzero(seg == s)
        pad = hist[-hw:] if s != 0 else np.array([], int)
        q = r[np.concatenate([pad, rows])].double().pow(2)
        cs = torch.cat([torch.zeros_like(q[:1]), q.cumsum(0)])
        n = len(q)
        ix = torch.arange(n)
        lo, hi = (ix - hw).clamp(0, n), (ix + hw + 1).clamp(0, n)
        out[rows] = ((cs[hi] - cs[lo]) / (hi - lo)[:, None, None].double())[len(pad):].clamp_min(1e-6).log()
    return out
