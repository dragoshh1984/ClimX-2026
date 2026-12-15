"""Conditional diffusion generator of whole cell-years of daily weather (guide catalog rank 6, `diffgen`).

One sample = one land cell's year: 365 days x 4 channels, generated jointly (spells, seasonality and the
tas/tasmax/tasmin/pr dependence intact; no autoregressive rollout, so no exposure bias). Cells are generated
independently: the per-cell indices, and so the score, do not depend on spatial coherence.

Channels (encode / decode, per cell c and day d of the year):
  0  (tas - med_d) / tas_sd_d             med_d = the conditioning's forced monthly tas median, interpolated in doy
  1  (log(tasmax - tas) - hi_mu_d) / hi_sd_d        (GenNorm 1850-1900 baselines; keeps tasmax >= tas)
  2  (log(tas - tasmin) - lo_mu_d) / lo_sd_d        (keeps tasmin <= tas)
  3  (log1p(pr) - pa_c) / pb_c            pa/pb = cell's 1850-1900 mean / sd of log1p(pr) over all days
Conditioning per (cell, year): the forced monthly quantiles of the shift model (12 x 4 x 7, model space),
the cell statics, sin/cos of lat/lon, and Ghat. In training these are the shift model's FITTED values for
the training rows (forced state), while the targets are the actual years (forced state + weather), so the
model learns p(weather year | forced local climate) and does not absorb year-specific noise into its input.

Diffusion: continuous-time cosine schedule (alpha = cos(pi t / 2), sigma = sin(pi t / 2)), v-prediction,
1-D U-Net over the (padded) 384-day axis with FiLM conditioning; sampling with DDIM.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

N_CH, N_DAY, N_PAD = 4, 365, 384


# ------------------------------------------------------------------ schedule
def alpha_sigma(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cos(0.5 * math.pi * t), torch.sin(0.5 * math.pi * t)


def doy_channels(device: torch.device) -> torch.Tensor:
    """(2, N_PAD) sin/cos of day of year (padding days continue the cycle)."""
    d = torch.arange(N_PAD, device=device, dtype=torch.float32)
    w = 2 * math.pi * d / N_DAY
    return torch.stack([torch.sin(w), torch.cos(w)])


# ------------------------------------------------------------------ network
class TimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = 1000.0 * t[:, None] * f[None]
        return self.mlp(torch.cat([torch.sin(a), torch.cos(a)], dim=1))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int, dropout: float):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 3, padding=1)
        self.film = nn.Linear(emb, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.c1(Fn.silu(self.n1(x)))
        s, b = self.film(e).chunk(2, dim=1)
        h = self.n2(h) * (1 + s[..., None]) + b[..., None]
        h = self.c2(self.drop(Fn.silu(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.n = nn.GroupNorm(8, ch)
        self.a = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n(x).transpose(1, 2)
        return x + self.a(h, h, h, need_weights=False)[0].transpose(1, 2)


class UNet1D(nn.Module):
    def __init__(self, d_cond: int, width: int = 64, mults: tuple[int, ...] = (1, 2, 4), n_res: int = 2,
                 emb: int = 256, dropout: float = 0.0, patch: int = 2):
        super().__init__()
        self.patch = patch
        self.temb = TimeEmb(emb)
        self.cemb = nn.Sequential(nn.Linear(d_cond, emb), nn.SiLU(), nn.Linear(emb, emb))
        # stem/head work on `patch`-day patches (halves the cost of the full-resolution level)
        self.inp = nn.Conv1d(N_CH + 2, width, patch, stride=patch)
        chs = [width * m for m in mults]
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c, skips = width, []
        for i, co in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(n_res):
                blocks.append(ResBlock(c, co, emb, dropout))
                c = co
            self.down.append(blocks)
            skips.append(c)
            self.pool.append(nn.Conv1d(c, c, 4, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
        self.mid1, self.mid_attn, self.mid2 = ResBlock(c, c, emb, dropout), Attn(c), ResBlock(c, c, emb, dropout)
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for i, co in reversed(list(enumerate(chs))):
            blocks = nn.ModuleList()
            for j in range(n_res):
                blocks.append(ResBlock(c + (skips[i] if j == 0 else 0), co, emb, dropout))
                c = co
            self.up.append(blocks)
            self.unpool.append(nn.ConvTranspose1d(c, c, 4, stride=2, padding=1) if i > 0 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.ConvTranspose1d(c, N_CH, patch, stride=patch))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
        """x (B, 4, N_PAD) noisy sample, t (B,), cond (B, d_cond), doy (2, N_PAD) -> v (B, 4, N_PAD)."""
        e = self.temb(t) + self.cemb(cond)
        h = self.inp(torch.cat([x, doy[None].expand(x.shape[0], -1, -1)], dim=1))
        skips = []
        for blocks, pool in zip(self.down, self.pool):
            for b in blocks:
                h = b(h, e)
            skips.append(h)
            h = pool(h)
        h = self.mid2(self.mid_attn(self.mid1(h, e)), e)
        for blocks, unpool in zip(self.up, self.unpool):
            h = torch.cat([h, skips.pop()], dim=1)
            for b in blocks:
                h = b(h, e)
            h = unpool(h)
        return self.out(h)


# ------------------------------------------------------------------ loss / sampling
def pad(x: torch.Tensor) -> torch.Tensor:
    """(B, 4, 365) -> (B, 4, N_PAD), zero padding (the loss ignores it)."""
    return Fn.pad(x, (0, N_PAD - N_DAY))


def v_loss(model: nn.Module, x0: torch.Tensor, cond: torch.Tensor, doy: torch.Tensor,
           gen: torch.Generator | None = None) -> torch.Tensor:
    """x0 (B, 4, 365) -> mean squared v error over the 365 real days (per channel mean)."""
    B = x0.shape[0]
    t = torch.rand(B, device=x0.device, generator=gen)
    eps = torch.randn(x0.shape, device=x0.device, generator=gen)
    a, s = alpha_sigma(t)
    a, s = a[:, None, None], s[:, None, None]
    xt = a * x0 + s * eps
    v = a * eps - s * x0
    pred = model(pad(xt), t, cond, doy)[..., :N_DAY]
    return ((pred.float() - v) ** 2).mean()


@torch.no_grad()
def ddim_sample(model: nn.Module, cond: torch.Tensor, doy: torch.Tensor, steps: int, gen: torch.Generator,
                eta: float = 0.0) -> torch.Tensor:
    """cond (B, d_cond) -> x0 samples (B, 4, 365). eta = 0 deterministic DDIM, 1 = ancestral (DDPM-like)."""
    B = cond.shape[0]
    x = torch.randn((B, N_CH, N_PAD), device=cond.device, generator=gen)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=cond.device)
    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        a, s = alpha_sigma(t)
        an, sn = alpha_sigma(tn)
        v = model(x, t.expand(B), cond, doy).float()
        x0 = a * x - s * v
        eps = s * x + a * v
        if i == steps - 1:
            x = x0
            break
        # DDIM step; c^2 = eta^2 x the posterior variance of q(x_tn | x_t, x0) (alpha^2 + sigma^2 = 1 here)
        c = eta * sn * torch.sqrt((1 - (a * sn) ** 2 / (an * s) ** 2).clamp(min=0.0))
        x = an * x0 + torch.sqrt((sn ** 2 - c ** 2).clamp(min=0.0)) * eps
        if eta > 0:
            x = x + c * torch.randn(x.shape, device=x.device, generator=gen)
    return x[..., :N_DAY]
