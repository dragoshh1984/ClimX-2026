"""Prototype: does a memory-conditioned flow reproduce the tail persistence that mvx's linear-Gaussian dynamics miss?

Standalone (no mvx integration). Data = mvx training latents (outputs/mvx/latent_cache/<fold dir>: per-cell normal
scores z of tas / tasmax / tasmin / pr, series hist + two training SSPs). Two generators of tomorrow's 4-vector z_t
given the last L days (TrajDiT-style: past days are tokens, a small transformer summarises them, a flow head samples
tomorrow conditioned on the summary):
  - `ar`  : linear-Gaussian AR(L) + day-of-year harmonics, residual covariance (what mvx's dynamics can express)
  - `mem` : causal-memory transformer encoder + rectified-flow head (velocity v = x1 - x0, Heun sampling)
Both are rolled out freely for `--years` from real starting windows on HELD-OUT cells; the rollouts and the truth
are compared on lag-1 / lag-3 correlation and lag-1 tail persistence lambda(q) = P(tomorrow in q-tail | today in it).
Acceptance (journal 2026-12-01 16:51): lambda toward truth WITHOUT lag-1 / lag-3 rising above the AR baseline.

Usage: uv run python scripts/mem_proto.py [--cache-dir ...] [--cof 3] [--out outputs/smoke_runs/mem_proto/<name>]
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

VARS = ("tas", "tasmax", "tasmin", "pr")
NV = 4


def load_series(cache_dir: Path, cell_step: int) -> list[np.ndarray]:
    """List of (T, NV) float32 series: one per (cell, scenario)."""
    out = []
    for f in sorted(glob.glob(str(cache_dir / "*.npz"))):
        z = np.load(f)
        keys = [k for k in z.files if k.startswith("z_")]
        for c in range(0, z[keys[0]].shape[2], cell_step):
            for k in keys:
                out.append(np.ascontiguousarray(z[k][:, :, c], np.float32))
    return out


def doy_feats(t: np.ndarray) -> np.ndarray:
    a = 2 * np.pi * (t % 365) / 365.0
    return np.stack([np.sin(a), np.cos(a)], -1).astype(np.float32)


def sample_windows(series: list[np.ndarray], n: int, L: int, rng: np.random.Generator
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n random (window (L, NV), target (NV,), doy feats of target (2,))."""
    si = rng.integers(0, len(series), n)
    W = np.empty((n, L, NV), np.float32)
    Y = np.empty((n, NV), np.float32)
    t_all = np.empty(n, np.int64)
    for j, s in enumerate(si):
        x = series[s]
        t = rng.integers(L, len(x))
        W[j], Y[j], t_all[j] = x[t - L:t], x[t], t
    return W, Y, doy_feats(t_all)


# ------------------------------------------------------------------ linear-Gaussian AR(L) baseline
class ARGauss:
    def fit(self, W: np.ndarray, Y: np.ndarray, D: np.ndarray) -> "ARGauss":
        X = np.concatenate([W.reshape(len(W), -1), D, np.ones((len(W), 1), np.float32)], 1).astype(np.float64)
        self.B = np.linalg.lstsq(X, Y.astype(np.float64), rcond=None)[0]
        R = Y - X @ self.B
        self.chol = np.linalg.cholesky(np.cov(R.T))
        return self

    def step(self, W: np.ndarray, D: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        X = np.concatenate([W.reshape(len(W), -1), D, np.ones((len(W), 1), np.float32)], 1)
        return (X @ self.B + rng.standard_normal((len(W), NV)) @ self.chol.T).astype(np.float32)


# ------------------------------------------------------------------ memory transformer + flow head
class MemFlow(nn.Module):
    def __init__(self, L: int, d: int = 64, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.tok = nn.Linear(NV, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.cond = nn.Sequential(nn.Linear(2 * d + 2, 128), nn.SiLU())
        self.vel = nn.Sequential(nn.Linear(NV + 16 + 128, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, NV))
        self.freq = nn.Parameter(torch.randn(8) * 4.0, requires_grad=False)

    def memory(self, W: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        h = self.enc(self.tok(W) + self.pos)
        return self.cond(torch.cat([h[:, -1], h.mean(1), D], -1))   # last-day token (Epona's F) + pooled summary

    def v(self, x: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        f = s[:, None] * self.freq[None]
        return self.vel(torch.cat([x, torch.sin(f), torch.cos(f), c], -1))

    def loss(self, W, Y, D) -> torch.Tensor:
        c = self.memory(W, D)
        x0 = torch.randn_like(Y)
        s = torch.rand(len(Y), device=Y.device)
        xs = (1 - s[:, None]) * x0 + s[:, None] * Y
        return ((self.v(xs, s, c) - (Y - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, c: torch.Tensor, steps: int = 8) -> torch.Tensor:
        x = torch.randn(len(c), NV, device=c.device)
        h = 1.0 / steps
        for i in range(steps):
            s0 = torch.full((len(c),), i * h, device=c.device)
            k1 = self.v(x, s0, c)
            k2 = self.v(x + h * k1, s0 + h, c)
            x = x + 0.5 * h * (k1 + k2)
        return x


def train_mem(series, args, dev) -> MemFlow:
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = MemFlow(args.L).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    t0 = time.time()
    for it in range(args.steps):
        use_cof = args.cof > 0 and it % args.cof_every == 0 and it > args.steps // 5   # after a warm-up
        k = args.cof if use_cof else 0
        Wx, Y, D = (torch.from_numpy(a).to(dev) for a in sample_windows(series, args.batch, args.L + k, rng))
        if k:
            # Chain-of-Forward (Epona Sec. 3.4, Eq. 7): the last k days of the window are replaced by the model's
            # ONE-STEP ESTIMATE of those real days from a noised version, x_hat = x_s + (1 - s) v(x_s, s | memory),
            # s ~ U(s_lo, 0.95) on the noise -> data path, with the memory built from the (partly re-estimated) days
            # before. So the window holds "real day + model-shaped error", and the real next-day target stays
            # consistent with it. (v1, 17:00, used fresh samples from pure noise instead: in a stochastic system a
            # fresh sample is a DIFFERENT plausible day, the real target is not its continuation, and the model learnt
            # to ignore recent days -> lag-1 collapsed to 0.29 in rollout.)
            with torch.no_grad():
                for j in range(k):
                    c = model.memory(Wx[:, j:j + args.L], D)
                    x1 = Wx[:, args.L + j]
                    s_ = args.cof_s_lo + (0.95 - args.cof_s_lo) * torch.rand(len(x1), device=x1.device)
                    xs = (1 - s_[:, None]) * torch.randn_like(x1) + s_[:, None] * x1
                    Wx[:, args.L + j] = xs + (1 - s_[:, None]) * model.v(xs, s_, c)
        W = Wx[:, k:k + args.L]
        loss = model.loss(W, Y, D)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == args.steps - 1:
            print(f"  [mem] step {it} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model


# ------------------------------------------------------------------ rollout + metrics
def rollout(step_fn, starts: np.ndarray, t0: np.ndarray, n_days: int) -> np.ndarray:
    """starts (B, L, NV) real windows -> simulated (B, n_days, NV)."""
    W = starts.copy()
    out = np.empty((len(W), n_days, NV), np.float32)
    for d in range(n_days):
        z = step_fn(W, doy_feats(t0 + d))
        out[:, d] = z
        W = np.concatenate([W[:, 1:], z[:, None]], 1)
    return out


def metrics(x: np.ndarray) -> dict:
    """x (B, T, NV): per variable lag-1 / lag-3 corr and lambda_cold / lambda_hot at q = 0.02, 0.01 (per series ranks)."""
    res = {}
    for v, name in enumerate(VARS):
        a = x[:, :, v].astype(np.float64)
        a = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
        r = {f"lag{l}": float(np.mean((a[:, l:] * a[:, :-l]).mean(1))) for l in (1, 3)}
        u = a.argsort(1).argsort(1) / a.shape[1]
        for q in (0.02, 0.01):
            lo, hi = u[:, :-1] < q, u[:, :-1] > 1 - q
            r[f"lam_cold{q}"] = float((u[:, 1:] < q)[lo].mean())
            r[f"lam_hot{q}"] = float((u[:, 1:] > 1 - q)[hi].mean())
        r["sd"] = float(x[:, :, v].std())
        res[name] = r
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("outputs/mvx/latent_cache/ssp126_fccfb3029eb5d9ab"))
    ap.add_argument("--cell-step", type=int, default=4)
    ap.add_argument("--L", type=int, default=30)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--cof", type=int, default=0, help="Chain-of-Forward: self-generated days in the window (0 = off)")
    ap.add_argument("--cof-every", type=int, default=2)
    ap.add_argument("--cof-s-lo", type=float, default=0.5, help="CoF: lowest data fraction s of the noised day")
    ap.add_argument("--years", type=int, default=30)
    ap.add_argument("--n-val-series", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or Path("outputs/smoke_runs/mem_proto") / f"memflow_L{args.L}_cof{args.cof}{'est' if args.cof else ''}_st{args.steps}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    series = load_series(args.cache_dir, args.cell_step)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(series))
    n_val = min(args.n_val_series, len(series) // 5)
    val = [series[i] for i in perm[:n_val]]
    train = [series[i] for i in perm[n_val:]]
    print(f"{len(train)} train / {len(val)} held-out series (cell x scenario), L={args.L}, device {dev}", flush=True)

    W, Y, D = sample_windows(train, 400_000, args.L, rng)
    ar = ARGauss().fit(W, Y, D)
    model = train_mem(train, args, dev).eval()

    n_days = args.years * 365
    lens = np.array([len(s) for s in val])
    t_start = np.array([rng.integers(args.L, ln - n_days) for ln in lens])
    starts = np.stack([s[t - args.L:t] for s, t in zip(val, t_start)])
    truth = np.stack([s[t:t + n_days] for s, t in zip(val, t_start)])
    rr = np.random.default_rng(args.seed + 1)

    def mem_step(Wn, Dn):
        with torch.no_grad():
            c = model.memory(torch.from_numpy(Wn).to(dev), torch.from_numpy(Dn).to(dev))
            return model.sample(c).cpu().numpy()

    t0 = time.time()
    sim_ar = rollout(lambda Wn, Dn: ar.step(Wn, Dn, rr), starts, t_start, n_days)
    sim_mem = rollout(mem_step, starts, t_start, n_days)
    print(f"rollouts {time.time() - t0:.0f}s", flush=True)
    res = {"truth": metrics(truth), "ar": metrics(sim_ar), "mem": metrics(sim_mem), "args": vars(args) | {"out": str(out), "cache_dir": str(args.cache_dir)}}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    print("var    | lag1 truth/ar/mem | lag3 truth/ar/mem | lam_cold0.01 truth/ar/mem | lam_hot0.01 truth/ar/mem | sd ar/mem")
    for v in VARS:
        g = lambda k: " / ".join(f"{res[s][v][k]:.3f}" for s in ("truth", "ar", "mem"))  # noqa: E731
        print(f"{v:6s} | {g('lag1')} | {g('lag3')} | {g('lam_cold0.01')} | {g('lam_hot0.01')} | "
              f"{res['ar'][v]['sd']:.3f} / {res['mem'][v]['sd']:.3f}")


if __name__ == "__main__":
    main()
