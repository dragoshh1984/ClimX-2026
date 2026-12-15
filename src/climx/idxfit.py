"""idxfit — score-trained warp emulator (experiments/idxfit/PLAN.md, formulation 1).

One emulator:
  weather source  a bank of real training years, drawn with a forcing-dependent probability
                  (Gaussian kernel in the emulated global-mean temperature, forum 757634)
  warp            deterministic, per cell x month, from the bank year's forcing features phi_b to the
                  target year's phi_t (d = phi_t - phi_b, K standardized features):
                    temperature v:  x' = x + A_v.d + expm1(S_v.d) * (x - clim0_v - A_v.phi_b)
                                    (`asym`: separate S above / below the forced mean;
                                     `tail`: separate log-slopes T beyond +-1 anomaly sd, see Warp)
                    precipitation:  log x' = L0 + exp(Q.d) * (log x - L0) + P.d      (days >= 1e-3 mm)
                  then tasmax >= tas >= tasmin is restored.
  training        A, S (and optionally P, Q) start at a moment fit (monthly mean / log-std ridge) and are
                  trained by gradient descent THROUGH the ETCCDI indices: the forward value is the exact
                  index of the warped daily field, the gradient comes from a smooth surrogate
                  (straight-through). Loss = the metric's per-cell MSE / truth variance, region-equal
                  weights, with an unbiased two-draw estimate of (E_bank[index] - truth)^2.

The output is daily fields; indices are computed per realization and averaged unweighted (rules 1-4).
The torch index functions mirror climx.indices.annual_indices (verified by run_idxfit.py --mode verify).

Shapes: daily tensors are (Y, 365, C) float32, temperatures in K, pr in mm/day; `n_days` (Y,) holds the
number of real days of each year (364 for 2014 and 2100 in the ClimX calendar; day 365 is then ignored).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as Fn

from climx.members import MONTH_OF_DOY

TEMP_VARS: tuple[str, ...] = ("tas", "tasmax", "tasmin")
TEMP_INDICES: tuple[str, ...] = ("FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI")
PR_INDICES: tuple[str, ...] = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
T0 = 273.15
GSL_MID = 181
PR_FLOOR = 1e-3      # mm/day; drier days are copied from the bank year unchanged
MONTH_STARTS = np.concatenate([[0], np.cumsum(np.bincount(MONTH_OF_DOY, minlength=12))])


# ------------------------------------------------------------------ exact indices (torch mirror)
def _valid(n_days: torch.Tensor, d: int) -> torch.Tensor:
    """(Y, D, 1) bool: day index < n_days[year]."""
    return (torch.arange(d, device=n_days.device)[None, :] < n_days[:, None])[:, :, None]


def _window_all(b: torch.Tensor, w: int) -> torch.Tensor:
    """(Y, D, C) bool -> (Y, D - w + 1, C) bool: all of b[t .. t + w - 1]."""
    c = Fn.pad(torch.cumsum(b, dim=1, dtype=torch.int16), (0, 0, 1, 0))
    return (c[:, w:] - c[:, :-w]) == w


def run_days(b: torch.Tensor, w: int = 6) -> torch.Tensor:
    """Total days inside runs of >= w consecutive True (indices._windowed_run_count), per year."""
    win = Fn.pad(_window_all(b, w).to(torch.int16), (0, 0, w - 1, w - 1))
    c = Fn.pad(torch.cumsum(win, dim=1, dtype=torch.int16), (0, 0, 1, 0))
    return ((c[:, w:] - c[:, :-w]) > 0).sum(dim=1)


def longest_run(b: torch.Tensor) -> torch.Tensor:
    """Longest run of consecutive True per year (indices._longest_run)."""
    c = torch.cumsum(b, dim=1, dtype=torch.int16)
    reset = torch.cummax(torch.where(b, torch.zeros_like(c), c), dim=1).values
    return (c - reset).max(dim=1).values


def first_run_start(b: torch.Tensor, start: int, w: int = 6) -> torch.Tensor:
    """Start day of the first run of >= w True at or after `start`, -1 if none (indices._first_run_start)."""
    win = _window_all(b[:, start:], w)
    idx = win.to(torch.int8).argmax(dim=1) + start
    return torch.where(win.any(dim=1), idx, torch.full_like(idx, -1))


@torch.no_grad()
def hard_temp_indices(tx: torch.Tensor, tn: torch.Tensor, tg: torch.Tensor, thr: dict[str, torch.Tensor],
                      n_days: torch.Tensor) -> dict[str, torch.Tensor]:
    """The 9 temperature indices, (Y, C) float32 each. thr: tx90 / tn10 (365, C)."""
    v = _valid(n_days, tx.shape[1])
    out = {"FD": ((tn < T0) & v).sum(1), "SU": ((tx > 298.15) & v).sum(1),
           "ID": ((tx < T0) & v).sum(1), "TR": ((tn > 293.15) & v).sum(1)}
    tc = tg - T0
    s = first_run_start((tc > 5) & v, 0)
    e = first_run_start((tc < 5) & v, GSL_MID)
    e = torch.where(e < 0, n_days[:, None].expand_as(e), e)
    out["GSL"] = torch.where((s >= 0) & (s < GSL_MID), (e - s).clamp_min(0), torch.zeros_like(s))
    out["TXx"] = torch.where(v, tx, torch.full_like(tx, -torch.inf)).max(1).values
    out["TNn"] = torch.where(v, tn, torch.full_like(tn, torch.inf)).min(1).values
    out["WSDI"] = run_days((tx > thr["tx90"][None]) & v)
    out["CSDI"] = run_days((tn < thr["tn10"][None]) & v)
    return {k: a.to(torch.float32) for k, a in out.items()}


@torch.no_grad()
def hard_pr_indices(pr: torch.Tensor, thr: dict[str, torch.Tensor], n_days: torch.Tensor,
                    continuous: bool) -> dict[str, torch.Tensor]:
    """The 6 precipitation indices, (Y, C) float32 each. continuous=True treats the years as one series
    for the 5-day sums (as annual_indices does); it then requires short years only at the series end."""
    n_y, d, n_c = pr.shape
    v = _valid(n_days, d)
    if continuous:
        if bool((n_days[:-1] != d).any()):
            raise ValueError("continuous 5-day sums need full years before the last one")
        c = Fn.pad(torch.cumsum(pr.reshape(n_y * d, n_c), dim=0, dtype=torch.float64), (0, 0, 1, 0))
        pr5 = torch.full((n_y * d, n_c), -torch.inf, dtype=torch.float32, device=pr.device)
        pr5[4:] = (c[5:] - c[:-5]).to(torch.float32)
        pr5 = pr5.reshape(n_y, d, n_c)
        del c
    else:
        c = Fn.pad(torch.cumsum(pr, dim=1, dtype=torch.float64), (0, 0, 1, 0))
        pr5 = torch.full_like(pr, -torch.inf)
        pr5[:, 4:] = (c[:, 5:] - c[:, :-5]).to(torch.float32)
        del c
    out = {"Rx5day": torch.where(v, pr5, torch.full_like(pr5, -torch.inf)).max(1).values}
    del pr5
    wet = (pr >= 1) & v
    out["CDD"] = longest_run((pr < 1) & v)
    out["CWD"] = longest_run(wet)
    zero = torch.zeros_like(pr)
    out["R95p"] = torch.where((pr > thr["pr95"][None]) & v, pr, zero).sum(1)
    n = wet.sum(1)
    out["SDII"] = torch.where(n > 0, torch.where(wet, pr, zero).sum(1) / n.clamp_min(1), torch.zeros_like(out["R95p"]))
    out["R10mm"] = ((pr >= 10) & v).sum(1)
    return {k: a.to(torch.float32) for k, a in out.items()}


# ------------------------------------------------------------------ surrogate gradients
def _soft_run_days(log_e: torch.Tensor, w: int = 6) -> torch.Tensor:
    """Smooth version of run_days. log_e (B, D, C) = log P(day exceeds). A day counts with probability
    1 - prod over the w windows containing it of (1 - prod of the window's exceedance probabilities)."""
    c = Fn.pad(torch.cumsum(log_e, dim=1), (0, 0, 1, 0))
    win = torch.exp(c[:, w:] - c[:, :-w]).clamp(max=1 - 1e-6)
    lg = Fn.pad(torch.log1p(-win), (0, 0, w - 1, w - 1))
    c2 = Fn.pad(torch.cumsum(lg, dim=1), (0, 0, 1, 0))
    return (1 - torch.exp(c2[:, w:] - c2[:, :-w])).sum(dim=1)


def ste_temp_indices(tx: torch.Tensor, tn: torch.Tensor, tg: torch.Tensor, thr: dict[str, torch.Tensor],
                     n_days: torch.Tensor, tau: float) -> dict[str, torch.Tensor]:
    """Exact temperature indices in the forward pass, gradients of a smooth surrogate with width tau (K).
    Surrogates: sigmoid counts for FD / SU / ID / TR; number of days above 5 C for GSL (direction only);
    soft max / min for TXx / TNn; soft window products for WSDI / CSDI."""
    hard = hard_temp_indices(tx, tn, tg, thr, n_days)
    v = _valid(n_days, tx.shape[1])
    vf = v.to(tx.dtype)
    sig = lambda z: torch.sigmoid(z / tau) * vf  # noqa: E731
    lsig = lambda z: torch.where(v, Fn.logsigmoid(z / tau), torch.full_like(z, -30.0))  # noqa: E731
    neg = torch.full_like(tx, -torch.inf)
    soft = {
        "FD": sig(T0 - tn).sum(1), "SU": sig(tx - 298.15).sum(1), "ID": sig(T0 - tx).sum(1),
        "TR": sig(tn - 293.15).sum(1), "GSL": sig(tg - (T0 + 5)).sum(1),
        "TXx": tau * torch.logsumexp(torch.where(v, tx, neg) / tau, dim=1),
        "TNn": -tau * torch.logsumexp(torch.where(v, -tn, neg) / tau, dim=1),
        "WSDI": _soft_run_days(lsig(tx - thr["tx90"][None])),
        "CSDI": _soft_run_days(lsig(thr["tn10"][None] - tn)),
    }
    return {k: hard[k] + soft[k] - soft[k].detach() for k in TEMP_INDICES}


# ------------------------------------------------------------------ the warp
class Warp(torch.nn.Module):
    """Per-cell x month warp parameters. A: (3, 12, C, K) for tas / tasmax / tasmin; S: (H, 3, 12, C, K) with
    H = 1, or H = 2 for `asym` (separate anomaly scales above and below the forced mean); P, Q: (12, C, K).
    `tail`: T (2, 3, 12, C, K) log-slopes of the anomaly beyond +sd0 (hot tail, index 0) and below -sd0 (cold tail,
    index 1); the anomaly map is then piecewise linear with knots at +-sd0 (the cell-month anomaly sd), slopes
    exp(T_cold.d), exp(S.d), exp(T_hot.d), continuous and increasing.
    Ar / Sr / Tr are pooled offsets shared by all cells of a group (AR6 region, or one global group) added to
    A / S / T; they are zero unless the index training uses them (`--level region|global|both`)."""

    def __init__(self, n_cells: int, n_feat: int, clim0: torch.Tensor, log_l0: torch.Tensor,
                 group: torch.Tensor, asym: bool = False, sd0: torch.Tensor | None = None):
        super().__init__()
        if clim0.shape != (3, 365, n_cells) or log_l0.shape != (12, n_cells) or group.shape != (n_cells,):
            raise ValueError(f"clim0 {tuple(clim0.shape)} / log_l0 {tuple(log_l0.shape)} / group {tuple(group.shape)} "
                             f"do not match {n_cells} cells")
        if sd0 is not None and (asym or sd0.shape != (3, 12, n_cells)):
            raise ValueError("tail warp: sd0 must be (3, 12, C) and is not combined with asym")
        z = lambda *s: torch.nn.Parameter(torch.zeros(*s, device=clim0.device))  # noqa: E731
        h, n_g = (2 if asym else 1), int(group.max()) + 1
        self.tail = sd0 is not None
        self.A, self.S = z(3, 12, n_cells, n_feat), z(h, 3, 12, n_cells, n_feat)
        self.Ar, self.Sr = z(3, 12, n_g, n_feat), z(h, 3, 12, n_g, n_feat)
        self.T, self.Tr = z(2, 3, 12, n_cells, n_feat), z(2, 3, 12, n_g, n_feat)
        self.P, self.Q = z(12, n_cells, n_feat), z(12, n_cells, n_feat)
        self.register_buffer("clim0", clim0)
        self.register_buffer("log_l0", log_l0)
        self.register_buffer("group", group)
        self.register_buffer("sd0", sd0 if sd0 is not None else torch.ones(3, 12, n_cells, device=clim0.device))
        self.register_buffer("moy", torch.as_tensor(MONTH_OF_DOY, dtype=torch.long, device=clim0.device))
        self.Bq: torch.Tensor | None = None       # set_qd(): quantile-delta responses (not trained, not in state_dict)
        self.qd_w: dict[int, torch.Tensor] = {}

    def _days(self, coef: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """coef (12, C, K), phi (B, C, K) -> (B, 365, C)."""
        return torch.einsum("mck,bck->bmc", coef, phi)[:, self.moy]

    def coef_a(self, i: int) -> torch.Tensor:
        return self.A[i] + self.Ar[i][:, self.group]

    def coef_s(self, h: int, i: int) -> torch.Tensor:
        return self.S[h, i] + self.Sr[h, i][:, self.group]

    def coef_t(self, side: int, i: int) -> torch.Tensor:
        return self.T[side, i] + self.Tr[side, i][:, self.group]

    def temps(self, xb: dict[str, torch.Tensor], phi_t: torch.Tensor, phi_b: torch.Tensor,
              dyn: torch.Tensor | None = None, gain: torch.Tensor | None = None,
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bank days xb[v] (B, 365, C) -> warped (tasmax, tasmin, tas).
        With set_qd() the temperatures use the rank-based quantile-delta map instead (see temps_qd).
        dyn (B, C, K) and gain (3, 12, C) or (3, 12, 1): extra mean shift gain * A.dyn per variable and month
        (the per-variable / month / region response amplitudes relative to the scalar one already in phi_t)."""
        if self.Bq is not None:
            return self.temps_qd(xb, phi_t, phi_b, dyn, gain)
        d = phi_t - phi_b
        out = []
        for i, v in enumerate(TEMP_VARS):
            a = self.coef_a(i)
            anom = xb[v] - self.clim0[i] - self._days(a, phi_b)
            scale = torch.expm1(self._days(self.coef_s(0, i), d))
            if self.S.shape[0] == 2:
                scale = torch.where(anom >= 0, scale, torch.expm1(self._days(self.coef_s(1, i), d)))
            delta = scale * anom
            if self.tail:
                k = self.sd0[i][self.moy]
                hot, cold = torch.relu(anom - k), torch.relu(-anom - k)
                if getattr(self, "cold_cap", False):   # `_tailtncb`: the cold-tail slope acts between -1 and -2 sd only
                    cold = torch.minimum(cold, k)
                # beyond the knots the slope is exp(T.d) instead of exp(S.d)
                delta = delta + (torch.expm1(self._days(self.coef_t(0, i), d)) - scale) * hot \
                    - (torch.expm1(self._days(self.coef_t(1, i), d)) - scale) * cold
            shift = self._days(a, d)
            if gain is not None:
                shift = shift + gain[i][self.moy][None] * self._days(a, dyn)
            out.append(xb[v] + shift + delta)
        tg, tx, tn = out
        if getattr(self, "track_order", False):   # diagnostic: how often / how much the ordering has to be restored
            self.order_stats = [float((tx < tg).float().mean()), float(torch.relu(tg - tx).mean()),
                                float((tn > tg).float().mean()), float(torch.relu(tn - tg).mean())]
        return torch.maximum(tx, tg), torch.minimum(tn, tg), tg

    def set_qd(self, bq: torch.Tensor, levels: np.ndarray) -> None:
        """Switch the temperatures to the quantile-delta map. bq (3, L, 12, C, K): response of the within-month
        quantile at `levels` (L,) of each temperature to the features."""
        if bq.shape[0] != 3 or bq.shape[1] != len(levels) or bq.shape[2] != 12:
            raise ValueError(f"bq {tuple(bq.shape)} does not match 3 variables x {len(levels)} levels x 12 months")
        self.Bq = bq
        self.qd_w = {}
        for n in sorted({int((MONTH_OF_DOY == m).sum()) for m in range(12)}):
            pos = (np.arange(n) + 0.5) / n
            seg = np.clip(np.searchsorted(levels, pos) - 1, 0, len(levels) - 2)
            w = np.clip((pos - levels[seg]) / (levels[seg + 1] - levels[seg]), 0.0, 1.0)
            mat = np.zeros((n, len(levels)), dtype=np.float32)
            mat[np.arange(n), seg] = 1 - w
            mat[np.arange(n), seg + 1] += w
            self.qd_w[n] = torch.as_tensor(mat, device=bq.device)   # flat beyond the outermost levels

    def temps_qd(self, xb: dict[str, torch.Tensor], phi_t: torch.Tensor, phi_b: torch.Tensor,
                 dyn: torch.Tensor | None = None, gain: torch.Tensor | None = None,
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rank-based quantile-delta map: a donor day with rank position p inside its own month (of its own year)
        moves by the predicted change of that within-month quantile, Bq(p).(phi_target - phi_donor), interpolated
        between the levels. The interannual anomaly of the donor month and the day order are the donor's."""
        d = phi_t - phi_b
        out = []
        for i, v in enumerate(TEMP_VARS):
            delta = torch.einsum("lmck,bck->bmlc", self.Bq[i], d)                 # (B, 12, L, C)
            if gain is not None:
                delta = delta + gain[i][None, :, None] * torch.einsum("lmck,bck->bmlc", self.Bq[i], dyn)
            y = torch.empty_like(xb[v])
            for m in range(12):
                sl = slice(int(MONTH_STARTS[m]), int(MONTH_STARTS[m + 1]))
                xm = xb[v][:, sl]
                rank = xm.argsort(dim=1, stable=True).argsort(dim=1, stable=True)
                dn = torch.einsum("pl,blc->bpc", self.qd_w[xm.shape[1]], delta[:, m])
                y[:, sl] = xm + dn.gather(1, rank)
            out.append(y)
        tg, tx, tn = out
        if getattr(self, "track_order", False):
            self.order_stats = [float((tx < tg).float().mean()), float(torch.relu(tg - tx).mean()),
                                float((tn > tg).float().mean()), float(torch.relu(tn - tg).mean())]
        return torch.maximum(tx, tg), torch.minimum(tn, tg), tg

    def precip(self, prb: torch.Tensor, phi_t: torch.Tensor, phi_b: torch.Tensor) -> torch.Tensor:
        d = phi_t - phi_b
        l0 = self.log_l0[self.moy]
        x = prb.clamp_min(PR_FLOOR).log()
        out = torch.exp(l0 + torch.exp(self._days(self.Q, d)) * (x - l0) + self._days(self.P, d))
        return torch.where(prb < PR_FLOOR, prb, out)


# ------------------------------------------------------------------ moment fit helpers
def monthly_mean(x: torch.Tensor) -> torch.Tensor:
    """(Y, 365, C) -> (Y, 12, C)."""
    return torch.stack([x[:, MONTH_STARTS[m]:MONTH_STARTS[m + 1]].mean(1) for m in range(12)], dim=1)


def monthly_rms(x: torch.Tensor, side: int = 0) -> torch.Tensor:
    """(Y, 365, C) anomalies -> (Y, 12, C) root mean square of the days inside each month.
    side = +1 / -1: over the positive / negative anomalies only (semi-deviation), 0: all days."""
    out = []
    for m in range(12):
        a = x[:, MONTH_STARTS[m]:MONTH_STARTS[m + 1]]
        if side == 0:
            out.append(a.pow(2).mean(1).sqrt())
        else:
            sel = (a * side) > 0
            out.append((torch.where(sel, a, torch.zeros_like(a)).pow(2).sum(1) / sel.sum(1).clamp_min(1)).sqrt())
    return torch.stack(out, dim=1)


def monthly_excess(x: torch.Tensor, knot: torch.Tensor, side: int) -> torch.Tensor:
    """(Y, 365, C) anomalies, knot (12, C) -> (Y, 12, C) mean over the month's days of relu(side * x - knot)."""
    return torch.stack([torch.relu(side * x[:, MONTH_STARTS[m]:MONTH_STARTS[m + 1]] - knot[m]).mean(1)
                        for m in range(12)], dim=1)


def ridge_per_cell(x: torch.Tensor, y: torch.Tensor, pen: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """Per-cell ridge with an unpenalized intercept. x (R, C, K), y (R, M, C), pen (K,) relative to R.
    Returns B (M, C, K) with y ~ a + sum_k B_k x_k,  B = (Xc'Xc + R diag(pen))^-1 Xc'Yc.
    w (R,) optional row weights with mean 1 (weighted least squares; w = None is the unweighted fit)."""
    out = torch.empty(y.shape[1], x.shape[1], x.shape[2], dtype=torch.float32, device=x.device)
    w64 = None if w is None else w.double().to(x.device)
    for c0 in range(0, x.shape[1], 1024):   # cell blocks: the float64 copies stay small (GPU memory)
        x64, y64 = x[:, c0:c0 + 1024].double(), y[:, :, c0:c0 + 1024].double()
        if w64 is None:
            xc = x64 - x64.mean(0, keepdim=True)
            yc = y64 - y64.mean(0, keepdim=True)
            xw = xc
        else:
            xc = x64 - torch.einsum("r,rck->ck", w64, x64)[None] / w64.sum()
            yc = y64 - torch.einsum("r,rmc->mc", w64, y64)[None] / w64.sum()
            xw = xc * w64[:, None, None]
        g = torch.einsum("rck,rcl->ckl", xw, xc) + x.shape[0] * torch.diag(pen.double())[None]
        rhs = torch.einsum("rck,rmc->mck", xw, yc)
        out[:, c0:c0 + 1024] = torch.linalg.solve(g[None], rhs[..., None])[..., 0].to(torch.float32)
    return out


def pooled_ridge(x: torch.Tensor, y: torch.Tensor, pen: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Ridge with coefficients SHARED by all cells of a group and per-cell intercepts.
    x (R, C, K), y (R, M, C), pen (K,) relative to the pooled row count, group (C,) ids 0..G-1.
    Returns B (M, G, K):  B_g = (sum_c Xc'Xc + n_g R diag(pen))^-1 sum_c Xc'Yc,  Xc / Yc centred per cell."""
    x64, y64 = x.double(), y.double()
    xc = x64 - x64.mean(0, keepdim=True)
    yc = y64 - y64.mean(0, keepdim=True)
    n_g = int(group.max()) + 1
    gram = torch.zeros(n_g, x.shape[2], x.shape[2], dtype=torch.float64, device=x.device)
    gram.index_add_(0, group, torch.einsum("rck,rcl->ckl", xc, xc))
    rhs = torch.zeros(y.shape[1], n_g, x.shape[2], dtype=torch.float64, device=x.device)
    rhs.index_add_(1, group, torch.einsum("rck,rmc->mck", xc, yc))
    count = torch.bincount(group, minlength=n_g).double()
    gram = gram + (count * x.shape[0])[:, None, None] * torch.diag(pen.double())[None]
    return torch.linalg.solve(gram[None], rhs[..., None])[..., 0].to(torch.float32)


def hier_ridge(x: torch.Tensor, y: torch.Tensor, pen: torch.Tensor, group: torch.Tensor,
               pen_pool: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-level fit by one backfitting pass: (1) per cell, the first feature alone (unpenalized); (2) on the
    residual, coefficients pooled per group for all features (penalty pen_pool); (3) on what is left, the usual
    per-cell ridge (penalty pen). Returns (cell coefficients (M, C, K), group coefficients (M, G, K))."""
    first = ridge_per_cell(x[:, :, :1], y, pen[:1] * 0)
    r1 = y - torch.einsum("mck,rck->rmc", first, x[:, :, :1])
    pooled = pooled_ridge(x, r1, pen_pool, group)
    r2 = r1 - torch.einsum("mck,rck->rmc", pooled[:, group], x)
    cell = ridge_per_cell(x, r2, pen)
    cell[:, :, :1] += first
    return cell, pooled


def circular_smooth(x: torch.Tensor, window: int) -> torch.Tensor:
    """(365, C) centred running mean over `window` days, wrapping around the year."""
    h = window // 2
    ext = torch.cat([x[-h:], x, x[:h]], dim=0)
    c = Fn.pad(torch.cumsum(ext.double(), dim=0), (0, 0, 1, 0))
    return ((c[window:] - c[:-window]) / window).to(x.dtype)


def systematic_draws(p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n indices drawn from probabilities p by systematic resampling, in random order."""
    cdf = np.cumsum(p / p.sum())
    idx = np.searchsorted(cdf, (rng.random() + np.arange(n)) / n)
    return rng.permutation(np.minimum(idx, len(p) - 1))
