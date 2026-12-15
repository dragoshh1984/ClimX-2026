"""Pooled forced response: ONE model shared by all cells maps cell descriptors to the coefficients of the
monthly-mean temperature response to the forcing features (idxfit `--resp pool`).

The per-cell moment fit of idxfit (`ridge_per_cell`) estimates, for every variable v, month m and cell c, a
coefficient vector a_vmc (K features) from ~340 rows (historical + training SSPs). Here a_vmc = f(desc_vmc) with f a
small MLP shared by every (v, m, c): cells with similar descriptors (position, AR6 region, climatology, variability)
get similar responses, without truncating the spatial rank of the response.

The fit uses the per-cell sufficient statistics of the same least-squares problem, so it is exact and cheap:
    sum_r (y_rvmc - ybar - a.(x_rc - xbar_c))^2 = a' G_c a - 2 a' b_vmc + const,   G_c = Xc'Xc,  b_vmc = Xc'Yc.
Loss = sum_vmc w_c [a' G_c a - 2 a' b_vmc] / (R s2_vmc) + pen sum_{k>=1} a_k^2 / s2_vmc, with s2_vmc the residual
variance of the per-cell fit (each cell-month counted in its own noise units) and w_c the region-equal cell weight
times C. The first feature (Ghat) is unpenalized, as in the per-cell ridge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


CELL_CHUNK = 2048   # cells per forward pass of the coefficient net (gradients accumulated: same full-batch step)


@dataclass
class PoolCfg:
    hidden: int = 128
    layers: int = 2
    region_emb: int = 8          # 0 = no AR6-region embedding
    pen: float = 1.0             # ridge penalty on the features after Ghat (relative to the row count, as --pen)
    steps: int = 3000
    lr: float = 3e-3
    wd: float = 1e-4             # AdamW weight decay on the MLP weights
    seed: int = 0
    shrink: float = 0.0          # > 0: per-cell coefficients shrunk TOWARD the shared model with this ridge weight
                                 # (relative to the row count), instead of using the shared model alone

    def tag(self) -> str:
        return f"h{self.hidden}l{self.layers}r{self.region_emb}p{self.pen:g}w{self.wd:g}" + (f"s{self.shrink:g}" if self.shrink else "")


@dataclass
class Stats:
    G: torch.Tensor        # (C, K, K) centred Gram / R
    b: torch.Tensor        # (V, 12, C, K) centred cross-products / R
    s2: torch.Tensor       # (V, 12, C) residual variance of the per-cell ridge (noise units)
    clim: torch.Tensor     # (V, 12, C) mean monthly mean over the fit rows
    sd: torch.Tensor       # (V, 12, C) sd of the monthly mean over the fit rows
    n_rows: int


@torch.no_grad()
def suff_stats(x: torch.Tensor, ys: list[torch.Tensor], pen_ref: torch.Tensor, block: int = 1024,
               w: torch.Tensor | None = None) -> Stats:
    """x (R, C, K) features, ys V x (R, 12, C) targets -> per-cell sufficient statistics (float32, normalised by R).
    s2 comes from the per-cell ridge with penalty pen_ref (the reference estimator), floored at 1e-4.
    w (R,) optional row weights with mean 1 (`_rbw`: weighted moments; None = unweighted, the original statistics).
    Cells in blocks: the float64 copies stay small (GPU memory)."""
    n_r, n_c, n_k = x.shape
    dev = x.device
    g_all = torch.empty(n_c, n_k, n_k, device=dev)
    b_all = torch.empty(len(ys), 12, n_c, n_k, device=dev)
    s2_all, clim_all, sd_all = (torch.empty(len(ys), 12, n_c, device=dev) for _ in range(3))
    eye = torch.diag(pen_ref.double())[None]
    w64 = torch.ones(n_r, dtype=torch.float64, device=dev) if w is None else w.double().to(dev) * (n_r / float(w.sum()))
    wmean = lambda z: torch.einsum("r,r...->...", w64, z)[None] / n_r  # noqa: E731
    for c0 in range(0, n_c, block):
        cs = slice(c0, min(n_c, c0 + block))
        x64 = x[:, cs].double()
        xc = x64 - (x64.mean(0, keepdim=True) if w is None else wmean(x64))
        xw = xc if w is None else xc * w64[:, None, None]
        g = torch.einsum("rck,rcl->ckl", xw, xc) / n_r
        g_all[cs] = g.float()
        for i, y in enumerate(ys):
            y64 = y[:, :, cs].double()
            ym = y64.mean(0, keepdim=True) if w is None else wmean(y64)
            yc = y64 - ym
            b = torch.einsum("rck,rmc->mck", xw, yc) / n_r
            coef = torch.linalg.solve((g + eye)[None], b[..., None])[..., 0]
            res2 = (yc - torch.einsum("rck,mck->rmc", xc, coef)).pow(2)
            s2 = res2.mean(0) if w is None else wmean(res2)[0]
            b_all[i, :, cs], s2_all[i, :, cs] = b.float(), s2.clamp_min(1e-4).float()
            sd = y64.std(0) if w is None else wmean(yc.pow(2))[0].mul(n_r / (n_r - 1)).sqrt()
            clim_all[i, :, cs], sd_all[i, :, cs] = ym[0].float(), sd.clamp_min(1e-3).float()
    return Stats(G=g_all, b=b_all, s2=s2_all, clim=clim_all, sd=sd_all, n_rows=n_r)


def cell_descriptors(lat: np.ndarray, lon: np.ndarray, statics: np.ndarray) -> np.ndarray:
    """(C, D) per-cell inputs: Fourier features of position (unit sphere + 2 harmonics) and the standardized statics
    (climatological tas, log1p pr, diurnal range, seasonal amplitude, wet-day fraction, tas sd). No land fraction or
    elevation is available in ClimX; the diurnal range and seasonal amplitude carry part of that information."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    pos = [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    for k in (2, 3):
        pos += [np.sin(k * la), np.cos(k * la), np.cos(la) * np.sin(k * lo), np.cos(la) * np.cos(k * lo)]
    st = (statics - statics.mean(0)) / np.maximum(statics.std(0), 1e-9)
    return np.concatenate([np.stack(pos, 1), st], 1).astype(np.float32)


class CoefNet(torch.nn.Module):
    """desc (C, D), region (C,), per-(v,m,c) climatology features -> coefficients (V, 12, C, K)."""

    def __init__(self, n_desc: int, n_region: int, n_var: int, n_feat: int, cfg: PoolCfg):
        super().__init__()
        self.n_var, self.n_feat = n_var, n_feat
        self.emb = torch.nn.Embedding(n_region, cfg.region_emb) if cfg.region_emb else None
        n_in = n_desc + cfg.region_emb + n_var + 4 + 12 + 2   # + var one-hot, month harmonics, month one-hot, clim/sd
        layers: list[torch.nn.Module] = []
        d = n_in
        for _ in range(cfg.layers):
            layers += [torch.nn.Linear(d, cfg.hidden), torch.nn.GELU()]
            d = cfg.hidden
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(d, n_feat)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, desc: torch.Tensor, region: torch.Tensor, clim_z: torch.Tensor, sd_z: torch.Tensor) -> torch.Tensor:
        n_c, dev = desc.shape[0], desc.device
        v_oh = torch.eye(self.n_var, device=dev)[:, None, None].expand(-1, 12, n_c, -1)
        m = torch.arange(12, device=dev, dtype=torch.float32)
        harm = torch.stack([torch.sin(2 * math.pi * m / 12), torch.cos(2 * math.pi * m / 12),
                            torch.sin(4 * math.pi * m / 12), torch.cos(4 * math.pi * m / 12)], 1)
        m_feat = torch.cat([harm, torch.eye(12, device=dev)], 1)[None, :, None].expand(self.n_var, -1, n_c, -1)
        cell = desc if self.emb is None else torch.cat([desc, self.emb(region)], 1)
        cell = cell[None, None].expand(self.n_var, 12, -1, -1)
        z = torch.cat([cell, v_oh, m_feat, clim_z[..., None], sd_z[..., None]], -1)
        return self.head(self.body(z))


def _quad_loss(a: torch.Tensor, st: Stats, w: torch.Tensor, pen: torch.Tensor) -> torch.Tensor:
    """Mean over (v, m, c) of the weighted noise-normalised least-squares objective (up to a constant)."""
    ga = torch.einsum("ckl,vmcl->vmck", st.G, a)
    quad = ((a * ga).sum(-1) - 2 * (a * st.b).sum(-1)) / st.s2
    ridge = (pen * a.pow(2)).sum(-1) / st.s2
    return ((quad + ridge) * w).mean()


def ridge_floor(st: Stats, w: torch.Tensor, pen: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-cell ridge solution with penalty `pen` and its objective value (the free, unpooled optimum)."""
    a = torch.linalg.solve((st.G.double() + torch.diag(pen.double()))[None, None],
                           st.b.double()[..., None])[..., 0].float()
    return a, float(_quad_loss(a, st, w, pen))


def fit_pooled(st: Stats, desc: torch.Tensor, region: torch.Tensor, w_cell: torch.Tensor, cfg: PoolCfg,
               log=None) -> tuple[torch.Tensor, dict]:
    """Train the shared coefficient net on the sufficient statistics. Returns (coef (V, 12, C, K), info)."""
    torch.manual_seed(cfg.seed)
    dev = desc.device
    n_var, n_feat = st.b.shape[0], st.b.shape[-1]
    n_region = int(region.max()) + 1
    w = (w_cell / w_cell.mean())[None, None]                       # (1, 1, C), mean 1
    pen = torch.full((n_feat,), cfg.pen, device=dev)
    pen[0] = 0.0
    zc = lambda t: (t - t.mean(-1, keepdim=True)) / t.std(-1, keepdim=True).clamp_min(1e-6)  # noqa: E731
    clim_z, sd_z = zc(st.clim), zc(st.sd.log())
    net = CoefNet(desc.shape[1], n_region, n_var, n_feat, cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.1)
    a_ref, floor = ridge_floor(st, w, pen)
    curve = []
    n_c = desc.shape[0]
    chunks = [slice(c0, min(n_c, c0 + CELL_CHUNK)) for c0 in range(0, n_c, CELL_CHUNK)]
    subs = [(cs, Stats(G=st.G[cs], b=st.b[:, :, cs], s2=st.s2[:, :, cs], clim=st.clim[:, :, cs], sd=st.sd[:, :, cs],
                       n_rows=st.n_rows)) for cs in chunks]
    for step in range(cfg.steps):
        # full-batch gradient, accumulated over cell chunks (GPU memory): identical to one pass over all cells
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for cs, sub in subs:
            a = net(desc[cs], region[cs], clim_z[:, :, cs], sd_z[:, :, cs])
            part = _quad_loss(a, sub, w[:, :, cs], pen) * ((cs.stop - cs.start) / n_c)
            part.backward()
            loss += float(part)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == cfg.steps - 1:
            curve.append((step, loss))
            if log is not None:
                log(f"    pool {cfg.tag()} step {step}: loss {loss:.5f} (per-cell ridge floor {floor:.5f})")
    with torch.no_grad():
        a = torch.cat([net(desc[cs], region[cs], clim_z[:, :, cs], sd_z[:, :, cs]) for cs in chunks], dim=2)
        final = float(_quad_loss(a, st, w, pen))
        # how much of the per-cell coefficient variation the shared model reproduces (G-weighted, Ghat column)
        r2_g = float(1 - ((a[..., 0] - a_ref[..., 0]).pow(2) * w).sum() / ((a_ref[..., 0] - (a_ref[..., 0] * w).sum(-1, keepdim=True) / w.sum()).pow(2) * w).sum())
    return a.detach(), {"cfg": cfg.tag(), "loss": final, "ridge_floor": floor, "curve": curve,
                        "r2_ghat_vs_cell": r2_g, "n_params": sum(p.numel() for p in net.parameters())}


def shrink_to_prior(st: Stats, prior: torch.Tensor, pen: torch.Tensor, lam: float) -> torch.Tensor:
    """Per-cell coefficients with the shared model as the prior mean:
    argmin_a  a'G a - 2 a'b + sum_k pen_k a_k^2 + lam |a - prior|^2  =  (G + diag(pen) + lam I)^-1 (b + lam prior).
    lam -> 0: the per-cell ridge; lam -> inf: the shared model. All features (Ghat included) are pulled to the prior."""
    k = st.G.shape[-1]
    m = st.G.double() + torch.diag(pen.double()) + lam * torch.eye(k, dtype=torch.float64, device=st.G.device)
    return torch.linalg.solve(m[None, None], (st.b.double() + lam * prior.double())[..., None])[..., 0].float()


# ------------------------------------------------------------------ pooled prior for precipitation-quantile slopes
class SlopeNet(torch.nn.Module):
    """desc (C, D), region (C,), per-(m, l, c) features (M, L, C, E) -> S relative slopes per (m, l, c)."""

    def __init__(self, n_desc: int, n_region: int, n_level: int, n_extra: int, n_out: int, cfg: PoolCfg):
        super().__init__()
        self.emb = torch.nn.Embedding(n_region, cfg.region_emb) if cfg.region_emb else None
        n_in = n_desc + cfg.region_emb + 4 + 12 + n_level + 1 + n_extra
        layers: list[torch.nn.Module] = []
        d = n_in
        for _ in range(cfg.layers):
            layers += [torch.nn.Linear(d, cfg.hidden), torch.nn.GELU()]
            d = cfg.hidden
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(d, n_out)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)
        self.n_level = n_level

    def forward(self, desc, region, levels, extra):
        n_c, dev = desc.shape[0], desc.device
        n_l = self.n_level
        m = torch.arange(12, device=dev, dtype=torch.float32)
        harm = torch.stack([torch.sin(2 * math.pi * m / 12), torch.cos(2 * math.pi * m / 12),
                            torch.sin(4 * math.pi * m / 12), torch.cos(4 * math.pi * m / 12)], 1)
        m_feat = torch.cat([harm, torch.eye(12, device=dev)], 1)[:, None, None].expand(-1, n_l, n_c, -1)
        l_feat = torch.cat([torch.eye(n_l, device=dev), levels[:, None]], 1)[None, :, None].expand(12, -1, n_c, -1)
        cell = desc if self.emb is None else torch.cat([desc, self.emb(region)], 1)
        cell = cell[None, None].expand(12, n_l, -1, -1)
        return self.head(self.body(torch.cat([cell, m_feat, l_feat, extra], -1)))


def fit_slope_prior(target: torch.Tensor, weight: torch.Tensor, desc: torch.Tensor, region: torch.Tensor,
                    levels: torch.Tensor, extra: torch.Tensor, cfg: PoolCfg) -> torch.Tensor:
    """Weighted least squares of the per-cell slopes `target` (12, L, C, S) on one shared net, weights (12, L, C, S)
    = each slope's precision (normalised to mean 1). Returns the net's slopes (12, L, C, S)."""
    torch.manual_seed(cfg.seed)
    n_l, n_c, n_s = target.shape[1], target.shape[2], target.shape[3]
    net = SlopeNet(desc.shape[1], int(region.max()) + 1, n_l, extra.shape[-1], n_s, cfg).to(desc.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.1)
    w = weight / weight.mean()
    chunks = [slice(c0, min(n_c, c0 + CELL_CHUNK // 4)) for c0 in range(0, n_c, CELL_CHUNK // 4)]
    for _ in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        for cs in chunks:
            out = net(desc[cs], region[cs], levels, extra[:, :, cs])
            part = (w[:, :, cs] * (out - target[:, :, cs]).pow(2)).sum() / w.numel()
            part.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return torch.cat([net(desc[cs], region[cs], levels, extra[:, :, cs]) for cs in chunks], dim=2)
