"""`_mf`: memory-conditioned flow for ONE mvx innovation slot (default: pr), TrajDiT / Epona style.

The past L days of the 4 modelled latents are tokens; a small transformer summarises them (last-day token + mean
pool), and a rectified-flow head samples today's standardized innovation of the target slot, conditioned on that
summary, on today's innovations of the other slots (keeps the same-day dependence the copula gave) and on the day
of year. Target = mvx's own standardized pooled residual at the pooling points, i.e. the quantity the simulator
draws as eps[slot]; the memory = the latents the simulator keeps in its ring buffer. So training and simulation
see the same inputs (unlike the `_fm` flows conditioned on cross-validated expert views).

Prototype evidence (scripts/mem_proto.py, journal 2026-12-01 17:09-17:24): heavy-rain lag-1 tail persistence
0.118-0.127 vs truth 0.117, linear-Gaussian 0.034.

CLI (run in a subprocess so the parent never initialises CUDA):
  python -m climx.mvx_memflow train <samples.npz> <weights.pt> [--steps N] [--seed S]
samples.npz: mem (N, L, 4 | 5 with `_mf<L>i` wet flags) float32, y (N,) float32, xc (N, C) float32.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

NV = 4
SAMPLE_CHUNK = 8192   # rows per GPU batch when sampling: 65536 took ~6 GB per worker (attention over L tokens) and
                      # two 5-worker jobs ran the 32 GB card out of memory (2026-12-01 23:02)


def doy_feats(d: np.ndarray) -> np.ndarray:
    a = 2 * np.pi * (np.asarray(d) % 365) / 365.0
    return np.stack([np.sin(a), np.cos(a)], -1).astype(np.float32)


def _net(L: int, n_xc: int, d: int = 64, hidden: int = 256, layers: int = 2, n_in: int = NV):
    import torch
    import torch.nn as nn

    class MemFlowNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Linear(n_in, d)
            self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.cond = nn.Sequential(nn.Linear(2 * d + n_xc, 128), nn.SiLU())
            self.vel = nn.Sequential(nn.Linear(1 + 16 + 128, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 1))
            self.register_buffer("freq", torch.randn(8) * 4.0)

        def memory(self, W, xc):
            h = self.enc(self.tok(W) + self.pos)
            return self.cond(torch.cat([h[:, -1], h.mean(1), xc], -1))

        def v(self, x, s, c):
            f = s[:, None] * self.freq[None]
            return self.vel(torch.cat([x, torch.sin(f), torch.cos(f), c], -1))

    return MemFlowNet()


def train(samples: Path, weights: Path, steps: int = 6000, batch: int = 2048, lr: float = 2e-3, seed: int = 0) -> dict:
    import torch
    z = np.load(samples)
    mem, y, xc = z["mem"].astype(np.float32), z["y"].astype(np.float32), z["xc"].astype(np.float32)
    if not (np.isfinite(mem).all() and np.isfinite(y).all() and np.isfinite(xc).all()):
        raise ValueError("non-finite memory-flow samples")
    n, L, _ = mem.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1000, n // 20)
    iv, it = perm[:n_val], perm[n_val:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    net = _net(L, xc.shape[1], n_in=mem.shape[2]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    Wt, Yt, Ct = T(mem), T(y[:, None]), T(xc)

    def loss_on(ix, gen=None):
        W, Y, C = Wt[ix], Yt[ix], Ct[ix]
        c = net.memory(W, C)
        x0 = torch.randn(Y.shape, device=dev, generator=gen)
        s = torch.rand(len(Y), device=dev, generator=gen)
        xs = (1 - s[:, None]) * x0 + s[:, None] * Y
        return ((net.v(xs, s, c) - (Y - x0)) ** 2).mean()

    t0, log = time.time(), []
    ivt = torch.from_numpy(iv).to(dev)
    for step in range(steps):
        ix = torch.from_numpy(rng.choice(it, batch)).to(dev)
        loss = loss_on(ix)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if step % 1000 == 0 or step == steps - 1:
            with torch.no_grad():
                g = torch.Generator(device=dev).manual_seed(123)
                val = float(np.mean([loss_on(ivt[i:i + 8192], g).item() for i in range(0, len(ivt), 8192)]))
            log.append({"step": step, "train": float(loss.item()), "val": val, "sec": time.time() - t0})
            print(f"  [mf] step {step} train {loss.item():.4f} val {val:.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"state": net.state_dict(), "L": L, "n_xc": xc.shape[1], "n_in": mem.shape[2]}, weights)
    rep = {"n_train": int(len(it)), "n_val": int(len(iv)), "L": int(L), "n_in": int(mem.shape[2]), "steps": steps,
           "y_mean": float(y.mean()), "y_sd": float(y.std()), "log": log}
    Path(weights).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    return rep


class MemFlowSampler:
    """Lazy torch sampler (CUDA initialised in the worker on first use, never in the forking parent)."""

    def __init__(self, path: str, n_steps: int = 8, device: str = "cuda"):
        self.path, self.n_steps, self.device = path, n_steps, device
        self._net = None

    def _load(self):
        import torch
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        net = _net(ck["L"], ck["n_xc"], n_in=ck.get("n_in", NV))
        net.load_state_dict(ck["state"])
        dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
        self._net, self._dev, self.L = net.to(dev).eval(), dev, ck["L"]

    def sample(self, mem: np.ndarray, xc: np.ndarray, seed: int, chunk: int = SAMPLE_CHUNK) -> np.ndarray:
        """mem (N, L, n_in), xc (N, C) -> (N,) float32 draws of the target (standardized innovation, or `_mf<L>i`: the
        wet-day intensity normal score)."""
        import torch
        if self._net is None:
            self._load()
        g = torch.Generator(device=self._dev).manual_seed(int(seed))
        out = np.empty(len(mem), np.float32)
        h = 1.0 / self.n_steps
        with torch.no_grad():
            for i in range(0, len(mem), chunk):
                W = torch.from_numpy(np.ascontiguousarray(mem[i:i + chunk], np.float32)).to(self._dev)
                C = torch.from_numpy(np.ascontiguousarray(xc[i:i + chunk], np.float32)).to(self._dev)
                c = self._net.memory(W, C)
                x = torch.randn((len(W), 1), device=self._dev, generator=g)
                for k in range(self.n_steps):
                    s0 = torch.full((len(W),), k * h, device=self._dev)
                    k1 = self._net.v(x, s0, c)
                    k2 = self._net.v(x + h * k1, s0 + h, c)
                    x = x + 0.5 * h * (k1 + k2)
                out[i:i + chunk] = x[:, 0].cpu().numpy()
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("samples", type=Path)
    t.add_argument("weights", type=Path)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.samples, a.weights, steps=a.steps, seed=a.seed)


if __name__ == "__main__":
    main()
