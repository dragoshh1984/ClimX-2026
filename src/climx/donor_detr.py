"""saiga: a DETR-style donor-set decoder that outputs DRAW PROBABILITIES for the single sampler emulator.

Output contract: p[t, i] = probability of drawing pool entry i (training scenario, year) for target year t.
Everything downstream is unchanged and compliant: draws -> deterministic pattern-scaled adjustment ->
daily fields -> 15 indices per draw -> unweighted mean (ruling 757634). The network never outputs
index values.

DETR mapping
  object   = a donor (pool year) with its share of the draws
  queries  = Q_g "GMT-match" queries + 1 "shared-start" query
  anchors  = each GMT query starts at a reference point delta_q (offset in K from the emulated GMT) with
             width s and prior mass logw_q; the shared-start query is pinned to the same calendar year of
             every training SSP with prior share f0_t
  decoder  = queries (learned embedding + anchor encoding) self-attend and cross-attend to a memory of the
             target's forcing trajectory around year t
  heads    = per query: d_delta, d_log s, d_logit (existence / mass), beta (tilt on candidate features);
             ZERO-INITIALISED, so the untrained model is the dibbler sampler
  loss     = exact expected region-nNSE of the realization mean (+ finite-draw variance term), from a
             precomputed table of every donor's adjusted indices (no Hungarian matching needed: the set
             is scored as a whole, directly on the metric)

Init = dibbler: GMT anchors on a grid with Gaussian prior masses so their joint mixture equals the
h = 0.6 K kernel (grid spacing = s, so the error is tiny; measured in run_saiga), shared-start share
0.5 on 2015-2017.
"""
from __future__ import annotations

import math

import torch
from torch import nn

N_FEAT = 6  # candidate features, see candidate_features in scripts/run_saiga.py
MEM_FEAT = 5
WINDOW = 5


class DonorDETR(nn.Module):
    def __init__(self, n_gmt: int = 9, span: float = 1.2, s: float = 0.3, h: float = 0.6,
                 d: int = 32, layers: int = 2, heads: int = 4, free_anchors: bool = True):
        super().__init__()
        self.free_anchors = free_anchors  # False: anchors fixed, only residual tilt + start share learn
        if not s < h:
            raise ValueError("anchor width must be below the kernel width")
        delta0 = torch.linspace(-span, span, n_gmt)
        self.register_buffer("delta0", delta0)
        self.register_buffer("logs0", torch.full((n_gmt,), math.log(s)))
        self.register_buffer("logw0", -0.5 * delta0 ** 2 / (h ** 2 - s ** 2))
        self.n_gmt = n_gmt
        q = n_gmt + 1
        self.query = nn.Parameter(torch.randn(q, d) * 0.1)
        anchors = torch.stack([torch.cat([delta0, torch.zeros(1)]),
                               torch.cat([torch.full((n_gmt,), math.log(s)), torch.zeros(1)]),
                               torch.cat([torch.zeros(n_gmt), torch.ones(1)])], dim=1)
        self.register_buffer("anchors", anchors)                       # (Q, 3): delta, log s, is_start
        self.anchor_enc = nn.Linear(3, d)
        self.mem_in = nn.Linear(MEM_FEAT, d)
        layer = nn.TransformerDecoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.head = nn.Linear(d, 3 + N_FEAT)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, mem: torch.Tensor, cand: torch.Tensor, dg: torch.Tensor, same: torch.Tensor,
                f0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """mem (T, W, MEM_FEAT), cand (T, N, N_FEAT), dg (T, N) donor GMT minus target GMT,
        same (T, N) bool same-calendar-year SSP donors, f0 (T,) prior shared-start share.
        Returns p (T, N) and the raw head outputs (T, Q, 3 + N_FEAT) for the deviation penalty."""
        T = mem.shape[0]
        qin = (self.query + self.anchor_enc(self.anchors)).unsqueeze(0).expand(T, -1, -1)
        o = self.head(self.decoder(qin, self.mem_in(mem)))
        if not self.free_anchors:
            keep = torch.ones(o.shape[-1], device=o.device)
            keep[:3] = 0
            o = torch.cat([o[:, : self.n_gmt] * keep, o[:, self.n_gmt:]], dim=1)
        g = o[:, : self.n_gmt]
        delta = self.delta0 + g[..., 0]                                   # (T, Qg)
        logs = self.logs0 + g[..., 1]
        logw = self.logw0 + g[..., 2]
        beta = g[..., 3:]                                                 # (T, Qg, F)
        score = (logw[..., None]
                 - 0.5 * (dg[:, None, :] - delta[..., None]) ** 2 / torch.exp(2 * logs)[..., None]
                 + torch.einsum("tqf,tnf->tqn", beta, cand))
        p_g = torch.softmax(torch.logsumexp(score, dim=1), dim=1)         # one joint normalisation
        f = torch.sigmoid(torch.logit(f0) + o[:, self.n_gmt, 2])          # shared-start share
        same_f = same.float()
        p_s = same_f / same_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        has = (same_f.sum(dim=1) > 0).float()
        f = f * has
        return (1 - f)[:, None] * p_g + f[:, None] * p_s, o


def expected_region_nnse(p: torch.Tensor, tab: torch.Tensor, tab2: torch.Tensor, y: torch.Tensor,
                         R: torch.Tensor, n_draw: int) -> torch.Tensor:
    """Exact expected score of the realization mean under draw probabilities p.

    p (T, N); tab, tab2 (T, N, K, C) donor indices and their squares; y (T, K, C) truth;
    R (G, C) cos-lat weights of each AR6 region over the C cells. The finite-draw term adds the
    variance of a mean of n_draw i.i.d. draws (stratified draws do slightly better)."""
    yhat = torch.einsum("tn,tnkc->tkc", p, tab)
    m2 = torch.einsum("tn,tnkc->tkc", p, tab2)
    var_draw = (m2 - yhat ** 2).clamp(min=0) / n_draw
    mse = ((y - yhat) ** 2 + var_draw).mean(0)                           # (K, C)
    v = y.var(0, unbiased=False)
    valid = (v > 1e-6).float()
    r2 = 1 - mse / v.clamp(min=1e-6)
    nn_ = r2 / (2 - r2) * valid
    num = torch.einsum("gc,kc->kg", R, nn_)
    den = torch.einsum("gc,kc->kg", R, valid)
    has = (den > 1e-12).float()
    reg = num / den.clamp(min=1e-12) * has
    return (reg.sum(1) / has.sum(1).clamp(min=1)).mean()
