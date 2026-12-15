"""mvx `_fm`: conditional flow matching for the daily latent innovation (replaces the Gaussian copula draw).

The base mvx step is  z = mu_pool + sig_pool * x  with  x = chol_s @ noise  (Gaussian copula of the 4 variables).
`_fm` keeps mu_pool / sig_pool (the log-linear pool of the experts) and replaces x by a draw from a learned
conditional distribution p(x | c): a velocity field v(x_tau, tau, c) trained with conditional flow matching on the
straight path x_tau = (1 - tau) x0 + tau x1, x0 ~ N(0, I), target velocity x1 - x0. Sampling integrates
dx/dtau = v from tau = 0 (noise) to 1 with Heun steps.

x1 = (y - mu_pool) / sig_pool is the standardized pooled residual of the 4 latent variables (tas, slot 1, slot 2,
pr) at the pooling sample points; the experts' predictions there are cross-validated (b_cv / s2_cv: fitted on the
other half of the training decades), so the conditioning is honest. Conditioning c (per sample, D_COND values):
  (mu_e - mu_pool) / sig_pool   per expert and variable   E * NV   (where the views disagree, and in which direction)
  log(s2_e / sig_pool^2)        per expert and variable   E * NV   (how sure each view is relative to the pool)
  mu_pool, log sig_pool^2       per variable              2 * NV
  season one-hot (4), standardized Ghat (1)
A flow that learns nothing beyond the copula reproduces the base (plumbing check: compare the sampled residual
correlation with the copula's).

Training runs in its own process (`python -m climx.mvx_flow train <samples.npz> <weights.npz>`, GPU if available)
so the forked simulation workers never touch CUDA; the simulator evaluates the MLP with numpy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

N_FREQ = 4          # tau embedding: sin / cos of pi * k * tau, k = 1..N_FREQ


def cond_features(rel: np.ndarray, ls: np.ndarray, pm: np.ndarray, lpv: np.ndarray, season: np.ndarray,
                  g: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    """rel, ls (N, E, NV); pm, lpv (N, NV); season (N,) int; g (N,); extra (N, k) per-cell shape stats (`_fmw`)
    -> (N, D_COND) float32."""
    n = rel.shape[0]
    oh = np.zeros((n, 4), np.float32)
    oh[np.arange(n), season] = 1.0
    cols = [rel.reshape(n, -1), ls.reshape(n, -1), pm, lpv, oh, g[:, None]] + ([] if extra is None else [extra])
    return np.concatenate(cols, 1).astype(np.float32)


def cell_shape_stats(w: np.ndarray, cell: np.ndarray, n_cells: int) -> np.ndarray:
    """Per-cell sd and skewness of the whitened residual w (N, NV) -> (n_cells, 2 * NV) (`_fmw` cell features).
    Cells with < 30 samples get the Gaussian values (sd 1, skew 0)."""
    nv = w.shape[1]
    cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    out = np.tile(np.r_[np.ones(nv), np.zeros(nv)], (n_cells, 1))
    ok = cnt >= 30
    for v in range(nv):
        m1 = np.bincount(cell, w[:, v], n_cells) / np.maximum(cnt, 1)
        d = w[:, v] - m1[cell]
        m2 = np.bincount(cell, d * d, n_cells) / np.maximum(cnt, 1)
        m3 = np.bincount(cell, d * d * d, n_cells) / np.maximum(cnt, 1)
        sd = np.sqrt(m2)
        out[ok, v] = sd[ok]
        out[ok, nv + v] = m3[ok] / np.maximum(sd[ok], 1e-6) ** 3
    return out.astype(np.float32)


def tau_embed(tau: np.ndarray) -> np.ndarray:
    k = np.arange(1, N_FREQ + 1, dtype=np.float32)
    a = np.pi * tau[:, None] * k[None]
    return np.concatenate([np.sin(a), np.cos(a)], 1)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))   # clip: no overflow warning; silu(-60) = 0 in float32


class FlowSampler:
    """numpy evaluation of the trained velocity MLP (weights from `train`)."""

    def __init__(self, path: str, n_steps: int, device: str = "cpu") -> None:
        w = np.load(path)
        self.layers = [(w[f"W{i}"].astype(np.float32), w[f"b{i}"].astype(np.float32))
                       for i in range(int(w["n_layers"]))]
        self.c_mu, self.c_sd = w["c_mu"].astype(np.float32), w["c_sd"].astype(np.float32)
        self.nv = int(w["nv"])
        self.no_cond = bool(w["no_cond"]) if "no_cond" in w else False   # ablation: trained with c = 0
        self.n_steps = n_steps
        if device not in ("cpu", "cuda"):
            raise ValueError(f"device {device!r}")
        self.device = device

    def velocity(self, x: np.ndarray, tau: float, c_std: np.ndarray) -> np.ndarray:
        h = np.concatenate([x, np.broadcast_to(tau_embed(np.array([tau], np.float32)), (len(x), 2 * N_FREQ)),
                            c_std], 1)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = _silu(h)
        return h

    def _torch_net(self):
        """Lazily build the MLP on the GPU inside the calling (forked) worker. The parent never initializes CUDA
        (training runs in its own subprocess), so CUDA init after fork is safe."""
        if getattr(self, "_net", None) is None:
            import torch
            dev = torch.device("cuda")
            self._net = [(torch.tensor(W, device=dev), torch.tensor(b, device=dev)) for W, b in self.layers]
            self._dev = dev
        return self._net

    def _sample_torch(self, x0: np.ndarray, c: np.ndarray) -> np.ndarray:
        import torch
        net = self._torch_net()
        with torch.no_grad():
            x = torch.tensor(x0, dtype=torch.float32, device=self._dev)
            ct = torch.tensor(c, dtype=torch.float32, device=self._dev)
            k = torch.arange(1, N_FREQ + 1, device=self._dev, dtype=torch.float32)

            def vel(xx: torch.Tensor, tau: float) -> torch.Tensor:
                a = torch.pi * tau * k
                te = torch.cat([torch.sin(a), torch.cos(a)]).expand(len(xx), -1)
                h = torch.cat([xx, te, ct], 1)
                for i, (W, b) in enumerate(net):
                    h = h @ W + b
                    if i < len(net) - 1:
                        h = torch.nn.functional.silu(h)
                return h

            dt = 1.0 / self.n_steps
            for s in range(self.n_steps):
                v0 = vel(x, s * dt)
                v1 = vel(x + dt * v0, (s + 1) * dt)
                x = x + 0.5 * dt * (v0 + v1)
            return x.cpu().numpy()

    def sample(self, x0: np.ndarray, cond: np.ndarray) -> np.ndarray:
        """x0 (N, NV) standard normal, cond (N, D_COND) raw features -> x1 (N, NV) (Heun)."""
        c = np.zeros_like(cond) if self.no_cond else (cond - self.c_mu) / self.c_sd
        if self.device == "cuda":
            return self._sample_torch(x0.astype(np.float32), c.astype(np.float32))
        x = x0.astype(np.float32, copy=True)
        dt = 1.0 / self.n_steps
        for k in range(self.n_steps):   # Heun (2nd order): Euler under-disperses badly (sd 0.84 at 8 Euler steps)
            v0 = self.velocity(x, k * dt, c)
            v1 = self.velocity(x + dt * v0, (k + 1) * dt, c)
            x += 0.5 * dt * (v0 + v1)
        return x


def train(samples: str, out: str, hidden: int = 128, n_hidden: int = 2, epochs: int = 30, batch: int = 4096,
          lr: float = 2e-3, seed: int = 0, no_cond: bool = False) -> dict:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = np.load(samples)
    x1_all, c_all = d["x1"].astype(np.float32), d["cond"].astype(np.float32)
    n, nv = x1_all.shape
    if not (np.isfinite(x1_all).all() and np.isfinite(c_all).all()):
        raise ValueError("non-finite flow training samples")
    perm = rng.permutation(n)
    n_val = max(1000, n // 20)
    va, tr = perm[:n_val], perm[n_val:]
    c_mu, c_sd = c_all[tr].mean(0), c_all[tr].std(0) + 1e-6
    c_sd[c_all[tr].std(0) < 1e-6] = 1.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X1 = torch.tensor(x1_all, device=dev)
    Cn = torch.tensor(np.zeros_like(c_all) if no_cond else (c_all - c_mu) / c_sd, device=dev)
    d_in = nv + 2 * N_FREQ + Cn.shape[1]
    dims = [d_in] + [hidden] * n_hidden + [nv]
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.SiLU())
    net = nn.Sequential(*layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    kk = torch.arange(1, N_FREQ + 1, device=dev, dtype=torch.float32)

    def loss_on(ix: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        x1, c = X1[ix], Cn[ix]
        x0 = torch.randn(x1.shape, device=dev, generator=gen)
        tau = torch.rand(len(ix), device=dev, generator=gen)
        xt = (1 - tau[:, None]) * x0 + tau[:, None] * x1
        a = torch.pi * tau[:, None] * kk[None]
        v = net(torch.cat([xt, torch.sin(a), torch.cos(a), c], 1))
        return ((v - (x1 - x0)) ** 2).mean()

    tr_t, va_t = torch.tensor(tr, device=dev), torch.tensor(va, device=dev)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        p = tr_t[torch.randperm(len(tr_t), device=dev)]
        tot, nb = 0.0, 0
        for i in range(0, len(p), batch):
            loss = loss_on(p[i:i + batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            nb += 1
        net.eval()
        with torch.no_grad():
            gen = torch.Generator(device=dev).manual_seed(1234)
            vl = float(np.mean([float(loss_on(va_t[i:i + 65536], gen)) for i in range(0, len(va_t), 65536)]))
        hist.append({"epoch": ep, "train": tot / nb, "val": vl})
        print(f"[flow] epoch {ep} train {tot / nb:.4f} val {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    wts = {f"W{i}": m.weight.detach().cpu().numpy().T.copy() for i, m in enumerate(lin)}
    wts |= {f"b{i}": m.bias.detach().cpu().numpy().copy() for i, m in enumerate(lin)}
    np.savez(out, n_layers=len(lin), c_mu=c_mu, c_sd=c_sd, nv=nv, no_cond=no_cond, **wts)
    # sanity on the validation set: sampled residual moments vs the targets (numpy path = the simulator's path)
    fs = FlowSampler(out, n_steps=8)
    sv = va[:min(len(va), 50000)]
    xs = fs.sample(rng.standard_normal((len(sv), nv)).astype(np.float32), c_all[sv])
    xt = x1_all[sv]

    def mom(a: np.ndarray) -> dict:
        return {"mean": a.mean(0).round(3).tolist(), "sd": a.std(0).round(3).tolist(),
                "q01": np.quantile(a, 0.01, 0).round(2).tolist(), "q99": np.quantile(a, 0.99, 0).round(2).tolist(),
                "corr": np.corrcoef(a.T).round(3).tolist()}
    rep = {"n_train": int(len(tr)), "n_val": int(len(va)), "hist": hist, "val_target": mom(xt), "val_flow": mom(xs),
           "device": dev, "no_cond": no_cond, "sec": time.time() - t0}
    print("[flow] val target " + json.dumps(rep["val_target"]), flush=True)
    print("[flow] val flow   " + json.dumps(rep["val_flow"]), flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("samples")
    ap.add_argument("out")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cond", action="store_true", help="ablation: conditioning zeroed (unconditional non-Gaussian residual)")
    a = ap.parse_args()
    rep = train(a.samples, a.out, hidden=a.hidden, epochs=a.epochs, seed=a.seed, no_cond=a.no_cond)
    with open(a.out.replace(".npz", ".json"), "w") as f:
        json.dump(rep, f)


if __name__ == "__main__":
    sys.exit(main())
