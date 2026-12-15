"""Forcing transformer with map-location queries (see experiments/tformer/README.md).

Shape conventions: B = years in a batch, N = cells in a batch, K = 30 global forcing tokens, d = model width.

  ForcingEncoder   (B, K) scalars -> (B, K, d) memory: per-feature linear tokenizer + self-attention
  query variants   cells -> (B, N, d) queries, all built from the organizers' AR6 map + grid lat/lon:
    region   one learned query per AR6 region, refined by cross-attention to the forcing memory;
             cell query = its region's state + positional/static offset
    anchor   K_a learnable anchor points (lat, lon, width, content), initialized at AR6 centroids;
             cell query = distance-kernel mixture of anchor states + offset
    cell     every cell its own query: Fourier(lat, lon) + AR6 embedding + statics
    hier     global token -> region tokens -> cells; cells attend to forcing memory AND region tokens
  CellDecoder      cross-attention (cell queries -> memory) + FFN, no attention between cells
  heads
    QuantileHead   (B, N, 12*4*L) normalized monthly quantiles for the quantile-mapping family
    GenHead        per-cell autoregressive daily weather generator (GRU over 365 days), conditioned
                   on the decoded cell state; trained by exact likelihood
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fn
from torch import nn

VARIANTS = ("region", "anchor", "cell", "hier")
N_REGIONS = 46
N_FOURIER = 4


def fourier_pos(lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    """(N,) degrees -> (N, 3 + 4 * N_FOURIER): unit vector on the sphere + lat/lon harmonics."""
    la, lo = torch.deg2rad(lat), torch.deg2rad(lon)
    feats = [torch.cos(la) * torch.cos(lo), torch.cos(la) * torch.sin(lo), torch.sin(la)]
    for k in range(1, N_FOURIER + 1):
        feats += [torch.sin(k * la), torch.cos(k * la), torch.sin(k * lo), torch.cos(k * lo)]
    return torch.stack(feats, dim=-1)


def unit_vec(lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    la, lo = torch.deg2rad(lat), torch.deg2rad(lon)
    return torch.stack([torch.cos(la) * torch.cos(lo), torch.cos(la) * torch.sin(lo), torch.sin(la)], -1)


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class ForcingEncoder(nn.Module):
    def __init__(self, n_tokens: int, d: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.b = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, K) -> (B, K, d)
        return self.norm(self.enc(x[..., None] * self.w + self.b))


class CrossBlock(nn.Module):
    """Pre-norm cross-attention + FFN. Queries (B, N, d) attend to memory (B, M, d)."""

    def __init__(self, d: int, heads: int, dropout: float, self_attn: bool = False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, dropout, batch_first=True) if self_attn else None
        self.n0 = nn.LayerNorm(d) if self_attn else None
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        if self.self_attn is not None:
            h = self.n0(q)
            q = q + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.n1(q)
        q = q + self.attn(h, mem, mem, need_weights=False)[0]
        return q + self.ff(self.n2(q))


class CellInputs(nn.Module):
    """Static part of every cell query: Fourier position + per-cell statics -> d."""

    def __init__(self, n_static: int, d: int):
        super().__init__()
        self.net = mlp(3 + 4 * N_FOURIER + n_static, 2 * d, d)

    def forward(self, pos: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([pos, stat], dim=-1))


class Queries(nn.Module):
    """Builds (B, N, d) cell queries and the decoder memory, for one of the four VARIANTS."""

    def __init__(self, variant: str, d: int, heads: int, dropout: float, n_static: int,
                 anchor_init: torch.Tensor | None, n_anchors: int):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown query variant {variant}")
        self.variant = variant
        self.cell_in = CellInputs(n_static, d)
        self.region_emb = nn.Embedding(N_REGIONS, d)
        nn.init.normal_(self.region_emb.weight, std=0.02)
        if variant in ("region", "hier"):
            self.region_block = CrossBlock(d, heads, dropout, self_attn=True)
        if variant == "hier":
            self.global_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.global_block = CrossBlock(d, heads, dropout)
        if variant == "anchor":
            if anchor_init is None or anchor_init.shape != (n_anchors, 2):
                raise ValueError("anchor variant needs anchor_init (n_anchors, 2) lat/lon in degrees")
            self.anchor_ll = nn.Parameter(anchor_init.clone().float())
            self.anchor_logw = nn.Parameter(torch.full((n_anchors,), math.log(math.radians(15.0))))
            self.anchor_emb = nn.Parameter(torch.randn(n_anchors, d) * 0.02)
            self.anchor_pos = nn.Linear(3 + 4 * N_FOURIER, d)
            self.anchor_block = CrossBlock(d, heads, dropout, self_attn=True)

    def forward(self, mem: torch.Tensor, pos: torch.Tensor, stat: torch.Tensor, region: torch.Tensor,
                lat: torch.Tensor, lon: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """mem (B, K, d); pos/stat/region/lat/lon per cell (N, .). Returns queries (B, N, d), memory."""
        B = mem.shape[0]
        offset = self.cell_in(pos, stat)[None].expand(B, -1, -1)               # (B, N, d)
        if self.variant == "cell":
            return offset + self.region_emb(region)[None], mem
        if self.variant == "region":
            R = self.region_block(self.region_emb.weight[None].expand(B, -1, -1), mem)
            return R[:, region] + offset, mem
        if self.variant == "hier":
            g = self.global_block(self.global_q.expand(B, -1, -1), mem)         # (B, 1, d)
            R = self.region_block(self.region_emb.weight[None] + g, mem)        # (B, 46, d)
            return R[:, region] + g + offset, torch.cat([mem, R], dim=1)
        # anchor
        a_lat, a_lon = self.anchor_ll[:, 0], self.anchor_ll[:, 1]
        A0 = self.anchor_emb + self.anchor_pos(fourier_pos(a_lat, a_lon))
        A = self.anchor_block(A0[None].expand(B, -1, -1), mem)                  # (B, Ka, d)
        chord2 = ((unit_vec(lat, lon)[:, None] - unit_vec(a_lat, a_lon)[None]) ** 2).sum(-1)  # (N, Ka)
        w = torch.softmax(-chord2 / torch.exp(2 * self.anchor_logw)[None], dim=-1)
        return torch.einsum("nk,bkd->bnd", w, A) + offset, mem


class Backbone(nn.Module):
    def __init__(self, variant: str, n_tokens: int, n_static: int, n_local: int, d: int = 64,
                 heads: int = 4, enc_layers: int = 2, dec_layers: int = 2, dropout: float = 0.1,
                 anchor_init: torch.Tensor | None = None, n_anchors: int = 64):
        super().__init__()
        self.encoder = ForcingEncoder(n_tokens, d, enc_layers, heads, dropout)
        self.queries = Queries(variant, d, heads, dropout, n_static, anchor_init, n_anchors)
        self.local = mlp(n_local, d, d)
        self.decoder = nn.ModuleList([CrossBlock(d, heads, dropout) for _ in range(dec_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, tok: torch.Tensor, loc: torch.Tensor, cells: dict[str, torch.Tensor]) -> torch.Tensor:
        """tok (B, K), loc (B, N, n_local), cells: pos/stat/region/lat/lon for the N cells -> (B, N, d)."""
        mem = self.encoder(tok)
        q, memory = self.queries(mem, cells["pos"], cells["stat"], cells["region"], cells["lat"], cells["lon"])
        q = q + self.local(loc)
        for blk in self.decoder:
            q = blk(q, memory)
        return self.norm(q)


class QuantileModel(nn.Module):
    """Predicts normalized per-month quantiles (12, 4 vars, L levels) for each (year, cell)."""

    def __init__(self, n_levels: int, **kw):
        super().__init__()
        self.backbone = Backbone(**kw)
        d = self.backbone.norm.normalized_shape[0]
        self.n_out = (12, 4, n_levels)
        self.head = nn.Linear(d, 12 * 4 * n_levels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)  # starts at the historical mean quantiles

    def forward(self, tok, loc, cells) -> torch.Tensor:  # (B, N, 12, 4, L)
        h = self.backbone(tok, loc, cells)
        return self.head(h).view(*h.shape[:2], *self.n_out)


# ------------------------------------------------------------------ generator family
N_DOY_HARM = 2                         # default; GenModel(n_harm=...) overrides (`_doyh<K>` arms)
N_PREV = 3 + 3 + 2                     # prev z(3), prev cat one-hot(3), prev wet_z, prev drz_z
N_HEAD_OUT = 6 + 3 + 2 + 2             # temp mean/logsd (3+3), cat logits, wet mean/logsd, drz mean/logsd


def doy_harmonics(device: torch.device, n_harm: int = N_DOY_HARM) -> torch.Tensor:
    t = torch.arange(365, device=device, dtype=torch.float32) * (2 * math.pi / 365)
    return torch.stack([f(k * t) for k in range(1, n_harm + 1) for f in (torch.sin, torch.cos)], -1)


def sample_step(o: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Head output (..., N_HEAD_OUT) -> one sampled day as a previous-day input vector (..., N_PREV).
    Shared by ancestral sampling and the scheduled-sampling training pass, so both see identical draws."""
    shp = o.shape[:-1]
    rn = lambda *s: torch.randn(*shp, *s, device=o.device, generator=gen)  # noqa: E731
    z = o[..., 0:3] + torch.exp(o[..., 3:6].clamp(-5, 3)) * rn(3)
    k = torch.multinomial(torch.softmax(o[..., 6:9], -1).reshape(-1, 3), 1, generator=gen).view(shp)
    wz = (o[..., 9] + torch.exp(o[..., 10].clamp(-5, 3)) * rn()) * (k == 2)
    dz = (o[..., 11] + torch.exp(o[..., 12].clamp(-5, 3)) * rn()) * (k == 1)
    return torch.cat([z, Fn.one_hot(k, 3).float(), wz[..., None], dz[..., None]], -1)


class GenModel(nn.Module):
    """Autoregressive daily generator. The backbone gives a per-(year, cell) state; a GRU runs over the
    365 days of that year with the previous day's values as input and emits the next day's
    distribution: Gaussian for 3 standardized temperature terms (tas, log(tasmax-tas), log(tas-tasmin)),
    a 3-way dry/drizzle/wet category, and Gaussians for the wet and drizzle amounts.

    Rollout-stability options (Lehmann et al. 2026, `docs/2884_Long_Rollout_Stability_in.pdf`):
      n_harm   absolute-time (day-of-year) harmonics fed to the GRU and the head
      skip     direct linear path previous-day input -> head output (the paper's input->output skip);
               zero-initialized, so it starts as the plain model
    Targets stay absolute (standardized day values), never day-to-day differences."""

    def __init__(self, d_cond: int = 32, hidden: int = 128, n_harm: int = N_DOY_HARM, skip: bool = False, **kw):
        super().__init__()
        self.backbone = Backbone(**kw)
        d = self.backbone.norm.normalized_shape[0]
        self.n_harm = n_harm
        self.cond = nn.Linear(d, d_cond)
        self.h0 = nn.Linear(d, hidden)
        self.gru = nn.GRU(N_PREV + 2 * n_harm + d_cond, hidden, batch_first=True)
        self.out = mlp(hidden + d_cond + 2 * n_harm, hidden, N_HEAD_OUT)
        self.skip = None
        if skip:
            self.skip = nn.Linear(N_PREV, N_HEAD_OUT, bias=False)
            nn.init.zeros_(self.skip.weight)

    def condition(self, tok, loc, cells) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(tok, loc, cells)
        return self.cond(h), torch.tanh(self.h0(h))

    @staticmethod
    def step_inputs(z, cat, wet_z, drz_z) -> torch.Tensor:
        """Previous-day inputs from targets shifted by one day (day 0 sees zeros)."""
        x = torch.cat([z, Fn.one_hot(cat, 3).float(), wet_z[..., None], drz_z[..., None]], -1)
        return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)

    def head_seq(self, c: torch.Tensor, h0: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """c (S, d_cond), h0 (S, hidden), prev-day inputs (S, 365, N_PREV) -> head outputs (S, 365, N_HEAD_OUT)."""
        S = c.shape[0]
        doy = doy_harmonics(c.device, self.n_harm)[None].expand(S, -1, -1)
        cc = c[:, None].expand(-1, 365, -1)
        hs, _ = self.gru(torch.cat([prev, doy, cc], -1), h0[None].contiguous())
        o = self.out(torch.cat([hs, cc, doy], -1))
        return o + self.skip(prev) if self.skip is not None else o

    def nll(self, c: torch.Tensor, h0: torch.Tensor, tgt: dict[str, torch.Tensor],
            prev: torch.Tensor | None = None) -> torch.Tensor:
        """Per-sequence NLL (S,) of the true days. `prev` overrides the teacher-forced previous-day inputs
        (noisy or scheduled-sampling inputs); the targets are always the true days."""
        if prev is None:
            prev = self.step_inputs(tgt["z"], tgt["cat"], tgt["wet_z"], tgt["drz_z"])
        return self._nll_terms(self.head_seq(c, h0, prev), tgt).sum(dim=1)

    @staticmethod
    def _gauss(x, mu, logsd):
        return 0.5 * ((x - mu) / torch.exp(logsd)) ** 2 + logsd + 0.5 * math.log(2 * math.pi)

    def _nll_terms(self, o: torch.Tensor, tgt: dict[str, torch.Tensor]) -> torch.Tensor:
        mu_t, ls_t = o[..., 0:3], o[..., 3:6].clamp(-5, 3)
        logits = o[..., 6:9]
        l_t = self._gauss(tgt["z"], mu_t, ls_t).sum(-1)
        l_c = Fn.cross_entropy(logits.reshape(-1, 3), tgt["cat"].reshape(-1), reduction="none").view_as(l_t)
        wet = (tgt["cat"] == 2).float()
        drz = (tgt["cat"] == 1).float()
        l_w = self._gauss(tgt["wet_z"], o[..., 9], o[..., 10].clamp(-5, 3)) * wet
        l_d = self._gauss(tgt["drz_z"], o[..., 11], o[..., 12].clamp(-5, 3)) * drz
        return l_t + l_c + l_w + l_d

    @torch.no_grad()
    def sample(self, c: torch.Tensor, h0: torch.Tensor, gen: torch.Generator) -> dict[str, torch.Tensor]:
        """Ancestral sampling of 365 days for S sequences. Returns model-space arrays (S, 365[, 3])."""
        S = c.shape[0]
        cell = nn.GRUCell(self.gru.input_size, self.gru.hidden_size).to(c.device)
        cell.weight_ih.copy_(self.gru.weight_ih_l0)
        cell.weight_hh.copy_(self.gru.weight_hh_l0)
        cell.bias_ih.copy_(self.gru.bias_ih_l0)
        cell.bias_hh.copy_(self.gru.bias_hh_l0)
        doy = doy_harmonics(c.device, self.n_harm)
        h = h0
        prev = torch.zeros(S, N_PREV, device=c.device)
        out = torch.empty(S, 365, N_PREV, device=c.device)
        for t in range(365):
            dt = doy[t][None].expand(S, -1)
            h = cell(torch.cat([prev, dt, c], -1), h)
            o = self.out(torch.cat([h, c, dt], -1))
            if self.skip is not None:
                o = o + self.skip(prev)
            prev = sample_step(o, gen)
            out[:, t] = prev
        return {"z": out[..., 0:3], "cat": out[..., 3:6].argmax(-1), "wet_z": out[..., 6], "drz_z": out[..., 7]}


def anchor_init_from_regions(lat, lon, region, n_anchors: int, seed: int = 0) -> torch.Tensor:
    """AR6 region centroids (circular mean in lon), then extra anchors on a Fibonacci sphere."""
    import numpy as np
    pts = []
    for r in range(N_REGIONS):
        m = region == r
        if not m.any():
            continue
        lo = np.deg2rad(lon[m])
        pts.append([float(lat[m].mean()), float(np.rad2deg(np.arctan2(np.sin(lo).mean(), np.cos(lo).mean())) % 360)])
    i = np.arange(n_anchors - len(pts)) + 0.5
    phi = np.arccos(1 - 2 * i / len(i))
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts += [[float(90 - np.rad2deg(p)), float(np.rad2deg(t) % 360)] for p, t in zip(phi, theta)]
    if len(pts) != n_anchors:
        raise ValueError(f"{len(pts)} anchors built, expected {n_anchors}")
    return torch.tensor(pts, dtype=torch.float32)
