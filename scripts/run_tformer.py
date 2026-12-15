"""Train and evaluate the transformer solutions on full-resolution LOSO (land cells of the stride-4 grid).

Two families x four map-query variants (src/climx/tformer.py):
  qdm  `pangolin_qdm_<variant>`  pangolin's donor draws (GMT kernel 0.6 K, fitted shared-start anchor,
                                 243 realizations); the transformer predicts monthly quantiles and each
                                 donor year is quantile-delta-mapped from its own forcing to the
                                 target's (replaces pangolin's mean-only pattern shift)
  gen  `argen_<variant>`         no donors: the transformer conditions a per-cell autoregressive daily
                                 generator; 81 realizations sampled
Every realization is one draw of ONE emulator; indices per realization, unweighted mean (rules 1-4).

Fold protocol (held-out SSP never touched until scoring):
  inner A: fit hist + train[0], validate every epoch on train[1]; inner B: the swap
  final:   fit hist + both training SSPs for E* = round(mean best epoch of A and B) epochs
  GMT emulator, token and target normalizers: fitted on the fold's training scenarios only.

Usage:
  uv run python scripts/run_tformer.py train --family qdm --variant region --fold ssp370 [--seed 0]
  uv run python scripts/run_tformer.py eval  --family qdm --variant region --fold ssp370 [--seed 0]
  --smoke: tiny run into outputs/smoke_runs/tformer (plumbing only; scores meaningless)
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import full_loso as FL  # noqa: E402
import run_roggi as R  # noqa: E402
from climx import members as M  # noqa: E402
from climx import sampler as S  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.emulate import GmtEmulator, gmt_parts, running_mean  # noqa: E402
from climx.indices import INDEX_ORDER, annual_indices  # noqa: E402
from climx.qdm import render_qdm  # noqa: E402
from climx import shift as SH  # noqa: E402
from climx import dayfix as DF  # noqa: E402
from climx import occgen as OG  # noqa: E402
from climx.tformer import GenModel, QuantileModel, anchor_init_from_regions, fourier_pos, sample_step  # noqa: E402

SSPS = R.SSPS
TAUS: tuple[float, ...] = (2.0, 1000.0)  # pangolin's GMT emulator timescales; --gmt-taus overrides
ORACLE_GMT: "np.ndarray | None" = None  # --oracle-gmt (ANALYSIS ONLY): true 21-y GMT replaces Ghat for the held-out key
IC_YEARS = 5  # --ic-share applies to target years 2015..2014+IC_YEARS
SSP_FIT_END: int | None = None   # run_idxfit --inner-t: the Ghat emulator sees training-SSP rows < this index only (251-row series)
GMT_TARGET = "gmt_raw"  # --gmt-target sm21: fit the Ghat emulator to the 21-y smoothed GMT (P["gsm"]) instead of annual GMT
GMT_TAG = ""  # cache/name tag for a non-default GMT emulator (e.g. "_gmt3box2-20-1000")
PANGOLIN = {"probs": "kernel", "h": 0.6, "n": 243, "anchor": "fitted", "taus": [2, 1000]}
FULL_LOSO = Path("outputs/roggi/full_loso")
DEFAULTS = {
    "qdm": {"d": 64, "heads": 4, "enc_layers": 2, "dec_layers": 2, "dropout": 0.1, "lr": 5e-4, "wd": 1e-4,
            "max_epochs": 40, "rows_per_batch": 8, "cells_per_batch": 1024, "n_real": 243},
    "gen": {"d": 64, "heads": 4, "enc_layers": 2, "dec_layers": 2, "dropout": 0.1, "lr": 5e-4, "wd": 1e-4,
            "max_epochs": 30, "rows_per_batch": 8, "cells_per_batch": 256, "steps_per_epoch": 400,
            "val_seqs": 4096, "hidden": 128, "d_cond": 32, "n_real": 81, "sample_chunk": 150_000,
            # rollout-stability knobs (Lehmann et al. 2026; experiments/tformer/ITERATE.md `argen v2`)
            "in_noise": 0.0, "ss_p": 0.0, "ss_passes": 1, "n_harm": 2, "skip": False, "noise_anneal": False,
            "noise_floor": 0.0},
}
# `argen` name codes, in this order: _inz<sigma> input noise, _ss<p>[x<passes>] scheduled sampling,
# _hid<H> GRU width, _skip input->output skip, _doyh<K> day-of-year harmonics, _ep<E> max epochs,
# _ann input noise annealed linearly from in_noise (epoch 1) to 0 (epoch max_epochs);
# _nfl<f> with _ann: anneal ends at f*in_noise instead of 0
GEN_KNOBS = (("in_noise", "inz", 0.0), ("noise_anneal", "ann", False), ("noise_floor", "nfl", 0.0), ("ss_p", "ss", 0.0), ("hidden", "hid", 128),
             ("skip", "skip", False),
             ("n_harm", "doyh", 2), ("max_epochs", "ep", 30))


def gen_tag(hp: dict) -> str:
    tag = ""
    for k, code, default in GEN_KNOBS:
        v = hp.get(k, default)
        if v == default:
            continue
        if k in ("skip", "noise_anneal"):
            tag += f"_{code}"
        elif k == "ss_p":
            tag += f"_ss{v:g}" + (f"x{hp['ss_passes']}" if hp["ss_passes"] > 1 else "")
        else:
            tag += f"_{code}{v:g}"
    return tag


def gen_model(hp: dict, kw: dict) -> GenModel:
    return GenModel(d_cond=hp["d_cond"], hidden=hp["hidden"], n_harm=hp.get("n_harm", 2),
                    skip=hp.get("skip", False), **kw)
N_ANCHORS = 64


def run_name(family: str, variant: str, seed: int, resid: bool = False, gtag: str = "") -> str:
    if family == "qdm":
        return f"pangolin_qdm_{variant}{'_resid' if resid else ''}_s{seed}"
    if resid:
        raise ValueError("--resid is a qdm-family option")
    return f"argen_{variant}{gtag}_s{seed}"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ fold assembly
class Fold:
    def __init__(self, fold: str, cache: Path, full_cache: Path, P: dict, device: torch.device, smoke: bool):
        self.fold, self.cache, self.full_cache, self.device, self.smoke = fold, cache, full_cache, device, smoke
        self.train = [s for s in SSPS if s != fold]
        self.keys = self.train + [fold]
        z = np.load(cache / "cells.npz")
        n = 300 if smoke else len(z["lat"])
        self.n_cells = n
        self.land_idx = z["land_idx"][:n]
        self.lat, self.lon, self.region = z["lat"][:n], z["lon"][:n], z["region"][:n].astype(np.int64)
        self.w = TD.region_weights(self.region, z["coslat"][:n])
        st = np.load(cache / "statics.npz")["x"][:n]
        self.stat_std = TD.Standardizer.fit(st)
        stat = self.stat_std(st)
        # GMT emulator exactly as run_roggi.fold_context (pangolin's taus), training scenarios only
        emu = GmtEmulator(fast=TAUS[0], slow=TAUS[-1], mid=TAUS[1] if len(TAUS) == 3 else None).fit(
            [(P["forc"][self.train[0]], P[GMT_TARGET][self.train[0]], np.arange(251) < R.N_HIST)]
            + [(P["forc"][s], P[GMT_TARGET][s], (np.arange(251) >= R.N_HIST) & (np.arange(251) < (SSP_FIT_END or 251)))
               for s in self.train])
        self.ghat = {k: np.asarray(emu.predict(P["forc"][k]), dtype=np.float64) for k in self.keys}
        self.emu = emu
        self.forc_emu = P["forc"]   # lite forcing dicts the GMT emulator design uses (regional emulator `rg`)
        raw_tok = {k: TD.global_tokens(TD.combined_forcing(full_cache, k), self.ghat[k]) for k in self.keys}
        rows = TD.train_rows(self.train)
        tok_std = TD.Standardizer.fit(np.stack([raw_tok[k][u] for k, u in rows]))
        self.tok = {k: tok_std(v) for k, v in raw_tok.items()}
        scale = TD.local_scale(cache, self.train)
        self.loc_scale = scale
        raw_loc = {k: TD.local_tokens(cache, k, scale)[:, :n] for k in self.keys}
        loc_train = np.concatenate([raw_loc[k][u][None] for k, u in rows])
        loc_std = TD.Standardizer.fit(loc_train, axis=(0, 1))
        self.loc_std = loc_std
        self.loc = {k: loc_std(v) for k, v in raw_loc.items()}
        self.n_tokens, self.n_local, self.n_static = self.tok[self.train[0]].shape[1], self.loc[self.train[0]].shape[2], stat.shape[1]
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
        self.cells = {"lat": t(self.lat), "lon": t(self.lon), "region": t(self.region, torch.long),
                      "stat": t(stat)}
        self.cells["pos"] = fourier_pos(self.cells["lat"], self.cells["lon"])
        self.anchor_init = anchor_init_from_regions(self.lat, self.lon, self.region, N_ANCHORS)

    def cell_subset(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        it = torch.as_tensor(idx, device=self.device)
        return {k: v[it] for k, v in self.cells.items()}

    def batch_inputs(self, rows: list[tuple[str, int]], idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        tok = np.stack([self.tok[k][u] for k, u in rows])
        loc = np.stack([self.loc[k][u][idx] for k, u in rows])
        return (torch.as_tensor(tok, device=self.device), torch.as_tensor(loc, device=self.device))

    def model_kwargs(self, variant: str, hp: dict) -> dict:
        return dict(variant=variant, n_tokens=self.n_tokens, n_static=self.n_static, n_local=self.n_local,
                    d=hp["d"], heads=hp["heads"], enc_layers=hp["enc_layers"], dec_layers=hp["dec_layers"],
                    dropout=hp["dropout"], anchor_init=self.anchor_init, n_anchors=N_ANCHORS)


def ssp_rows(s: str) -> list[tuple[str, int]]:
    return [(s, u) for u in range(R.N_HIST, TD.N_ALL)]


# ------------------------------------------------------------------ quantile family data
class QData:
    """Quantile targets. resid=False: y = (Q - hist mean) / sd.  resid=True (`_resid` arms): a linear
    quantile pattern Q ~ A + B * Ghat (per month, var, level, cell; least squares on the fold's training
    rows) is structural, and the network predicts y = (Q - A - B * Ghat) / sd(residual), so the untrained
    model is exactly quantile pattern scaling on the emulated GMT."""

    def __init__(self, F: Fold, resid: bool = False):
        n = F.n_cells
        self.hist = TD.q_transform(np.load(F.cache / f"qstats_hist{TD.QLEVEL_TAG}.npy", mmap_mode="r")[..., :n])
        self.ssp = {s: TD.q_transform(np.load(F.cache / f"qstats_{s}{TD.QLEVEL_TAG}.npy", mmap_mode="r")[..., :n]) for s in SSPS}
        rows = TD.train_rows(F.train)
        Y = np.stack([self.raw(k, u) for k, u in rows])
        self.lin, self.ghat = None, F.ghat
        if resid:
            self.lin = fit_lin(Y, np.array([F.ghat[k][u] for k, u in rows]))
            Y -= self.lin_part(rows)
            self.norm = TD.QNorm(np.zeros_like(self.hist[0]), np.maximum(Y.std(axis=(0, 1)), 1e-3)[None])
        else:
            self.norm = TD.fit_qnorm(self.hist, Y)

    def lin_part(self, rows: list[tuple[str, int]], idx: np.ndarray | slice = slice(None)) -> np.ndarray:
        g = np.array([self.ghat[k][u] for k, u in rows], dtype=np.float32)
        return self.lin["A"][None][..., idx] + g[:, None, None, None, None] * self.lin["B"][None][..., idx]

    def raw(self, key: str, u: int) -> np.ndarray:
        return self.hist[u] if u < R.N_HIST else self.ssp[key][u - R.N_HIST]

    def target(self, rows: list[tuple[str, int]], idx: np.ndarray) -> np.ndarray:
        """(B, N, 12, 4, L) normalized targets for the cells `idx`."""
        q = np.stack([self.raw(k, u)[..., idx] for k, u in rows])
        if self.lin is not None:
            q = q - self.lin_part(rows, idx)
        y = (q - self.norm.base[..., idx]) / self.norm.scale[..., idx]
        return y.astype(np.float32).transpose(0, 4, 1, 2, 3)


def fit_lin(Y: np.ndarray, g: np.ndarray) -> dict[str, np.ndarray]:
    """Closed-form least squares Y[r] = A + B * g[r] per element; Y (rows, ...), g (rows,)."""
    gc = (g - g.mean()).astype(np.float32)
    ym = Y.mean(axis=0)
    B = np.tensordot(gc, Y - ym[None], axes=(0, 0)) / float((gc ** 2).sum())
    return {"A": (ym - B * g.mean()).astype(np.float32), "B": B.astype(np.float32)}


def q_loss(model, F: Fold, Q: QData, rows, idx) -> torch.Tensor:
    tok, loc = F.batch_inputs(rows, idx)
    y = torch.as_tensor(Q.target(rows, idx), device=F.device)               # (B, N, 12, 4, L)
    pred = model(tok, loc, F.cell_subset(idx))
    w = torch.as_tensor(F.w[idx], device=F.device)
    return (((pred - y) ** 2).mean(dim=(2, 3, 4)) * w[None]).mean()


@torch.no_grad()
def q_eval_loss(model, F: Fold, Q: QData, rows, chunk: int = 2048) -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(rows), 8):
        rb = rows[i:i + 8]
        for c0 in range(0, F.n_cells, chunk):
            idx = np.arange(c0, min(c0 + chunk, F.n_cells))
            tot += float(q_loss(model, F, Q, rb, idx)) * len(rb) * len(idx)
            n += len(rb) * len(idx)
    model.train()
    return tot / n


# ------------------------------------------------------------------ generator family data
class GData:
    def __init__(self, F: Fold):
        n = F.n_cells
        ld = lambda f: np.ascontiguousarray(np.load(F.cache / f, mmap_mode="r")[..., :n])  # noqa: E731
        self.hist = {v: ld(f"daily_hist_{v}.npy") for v in M.ALL_VARS}
        self.ssp = {s: {v: ld(f"daily_{s}_{v}.npy") for v in M.ALL_VARS} for s in SSPS}
        self.norm = TD.fit_gen_norm({v: np.asarray(a[:TD.GEN_BASE_YEARS]) for v, a in self.hist.items()})

    def seqs(self, rows: list[tuple[str, int]], idx: np.ndarray) -> dict[str, np.ndarray]:
        """(len(rows) * len(idx), 365) per var, row-major (row, cell)."""
        out = {}
        for v in M.ALL_VARS:
            out[v] = np.concatenate([np.asarray((self.hist[v][u] if u < R.N_HIST else
                                                 self.ssp[k][v][u - R.N_HIST])[:, idx]).T for k, u in rows])
        return out


def gen_train_inputs(model: GenModel, c, h0, tgt: dict[str, torch.Tensor], hp: dict) -> torch.Tensor | None:
    """Previous-day inputs for one training step under the rollout-stability knobs; None = plain teacher forcing.

    ss_p > 0 (scheduled sampling): each (sequence, day) input is, with prob ss_p, the model's own one-step sample
      for that day instead of the true day. ss_passes > 1 repeats this on the mixed inputs, so later passes see
      inputs closer to a free-running rollout. Sampling passes carry no gradient (pushforward-style).
    in_noise > 0: Gaussian noise of that sd (z-space) on the continuous previous-day inputs (temperature terms
      always, wet/drizzle amounts only on wet/drizzle days), so the model learns to denoise its own input."""
    if hp["ss_p"] <= 0 and hp["in_noise"] <= 0:
        return None
    prev = model.step_inputs(tgt["z"], tgt["cat"], tgt["wet_z"], tgt["drz_z"])
    if hp["ss_p"] > 0:
        true_prev = prev
        with torch.no_grad():
            for _ in range(hp["ss_passes"]):
                o = model.head_seq(c, h0, prev)                   # o[:, t] = distribution of day t
                own = torch.cat([torch.zeros_like(o[:, :1, :prev.shape[-1]]), sample_step(o[:, :-1])], 1)
                m = (torch.rand(prev.shape[:2], device=prev.device) < hp["ss_p"])[..., None]
                prev = torch.where(m, own, true_prev)
    if hp["in_noise"] > 0:
        e = torch.randn_like(prev) * (hp["in_noise"] * hp.get("_noise_scale", 1.0))
        e[..., 3:6] = 0.0
        e[..., 6] *= prev[..., 5]                                 # wet amount noise on wet days
        e[..., 7] *= prev[..., 4]                                 # drizzle amount noise on drizzle days
        prev = prev + e
    return prev


@torch.no_grad()
def gen_drift_diag(model: GenModel, F: Fold, G: GData, rows, seed: int, n_rows: int = 8, n_cells: int = 512) -> dict:
    """Free-running samples vs data on the same (row, cell) sequences, z-space — the journal's 2026-11-24 drift check
    (and the paper's rollout-drift idea, at our 365-step horizon): per temperature term, sampled vs data mean,
    within-year sd and lag-1 autocorrelation; dry/drizzle/wet frequencies."""
    was = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    rb = [rows[i] for i in rng.choice(len(rows), min(n_rows, len(rows)), replace=False)]
    idx = np.sort(rng.choice(F.n_cells, min(n_cells, F.n_cells), replace=False))
    tok, loc = F.batch_inputs(rb, idx)
    c, h0 = model.condition(tok, loc, F.cell_subset(idx))
    c, h0 = c.reshape(-1, c.shape[-1]), h0.reshape(-1, h0.shape[-1])
    dat = {k: torch.as_tensor(v, device=F.device)
           for k, v in TD.gen_encode(G.seqs(rb, idx), G.norm, np.tile(idx, len(rb))).items()}
    smp = model.sample(c, h0, torch.Generator(device=F.device).manual_seed(seed))

    def stats(d: dict) -> dict:
        z = d["z"]
        zc = z - z.mean(1, keepdim=True)
        lag1 = (zc[:, 1:] * zc[:, :-1]).mean(1) / zc.pow(2).mean(1).clamp_min(1e-6)
        return {"mean": z.mean((0, 1)).tolist(), "sd": z.std(1).mean(0).tolist(), "lag1": lag1.mean(0).tolist(),
                "cat_freq": [float((d["cat"] == k).float().mean()) for k in range(3)]}
    out = {"data": stats(dat), "sampled": stats(smp)}
    model.train(was)
    return out


def g_loss(model: GenModel, F: Fold, G: GData, rows, idx, hp: dict | None = None) -> torch.Tensor:
    tok, loc = F.batch_inputs(rows, idx)
    c, h0 = model.condition(tok, loc, F.cell_subset(idx))
    c, h0 = c.reshape(-1, c.shape[-1]), h0.reshape(-1, h0.shape[-1])
    enc = TD.gen_encode(G.seqs(rows, idx), G.norm, np.tile(idx, len(rows)))
    tgt = {k: torch.as_tensor(v, device=F.device) for k, v in enc.items()}
    prev = gen_train_inputs(model, c, h0, tgt, hp) if model.training and hp is not None else None
    nll = model.nll(c, h0, tgt, prev) / 365.0
    w = torch.as_tensor(np.tile(F.w[idx], len(rows)), device=F.device)
    return (nll * w).mean()


@torch.no_grad()
def g_eval_loss(model, F: Fold, G: GData, rows, n_seqs: int, seed: int) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    tot, n = 0.0, 0
    per = 256
    for _ in range(max(1, n_seqs // (8 * per))):
        rb = [rows[i] for i in rng.choice(len(rows), 8, replace=False)]
        idx = np.sort(rng.choice(F.n_cells, min(per, F.n_cells), replace=False))
        tot += float(g_loss(model, F, G, rb, idx))
        n += 1
    model.train()
    return tot / n


# ------------------------------------------------------------------ training
def grad_norms(model) -> tuple[float, float]:
    tot, enc = 0.0, 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = float(p.grad.detach().pow(2).sum())
        tot += g
        if ".encoder." in name:
            enc += g
    return math.sqrt(tot), math.sqrt(enc)


def fit(family: str, F: Fold, data, variant: str, hp: dict, train_ssps: list[str], val_ssp: str | None,
        epochs: int, seed: int, log_path: Path, tag: str):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    kw = F.model_kwargs(variant, hp)
    model = (QuantileModel(len(TD.TEMP_LEVELS), **kw) if family == "qdm"
             else gen_model(hp, kw)).to(F.device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    rows = TD.train_rows(train_ssps)
    val_rows = ssp_rows(val_ssp) if val_ssp else None
    hist = []
    best = (math.inf, -1, None)
    if val_rows:  # epoch 0 = untrained model; for qdm that is exactly the historical-mean quantiles
        v0 = (q_eval_loss(model, F, data, val_rows) if family == "qdm"
              else g_eval_loss(model, F, data, val_rows, hp["val_seqs"], seed + 7))
        rec0 = {"tag": tag, "epoch": 0, "train_loss": float("nan"), "val_loss": v0, "grad_norm": float("nan"),
                "grad_norm_encoder": float("nan"), "lr": hp["lr"], "sec": 0.0}
        hist.append(rec0)
        with log_path.open("a") as fh:
            fh.write(json.dumps(rec0) + "\n")
        log(f"  {tag} ep   0 (untrained) val {v0:.4f}")
        if family == "qdm" and data.lin is not None:  # _resid arms: 0 epochs = pure linear pattern is selectable
            best = (v0, 0, None)
    for ep in range(1, epochs + 1):
        t0, losses, gn, ge = time.time(), [], [], []
        if family == "gen" and hp.get("noise_anneal"):
            # schedule is relative to max_epochs, so the final stage (E* epochs) sees the same sigma per epoch as inner
            fl = hp.get("noise_floor", 0.0)
            hp["_noise_scale"] = fl + (1.0 - fl) * (1.0 - (ep - 1) / hp["max_epochs"])
        if family == "qdm":
            order = rng.permutation(len(rows))
            steps = [(order[i:i + hp["rows_per_batch"]], cperm[j:j + hp["cells_per_batch"]])
                     for cperm in [rng.permutation(F.n_cells)]
                     for i in range(0, len(rows), hp["rows_per_batch"])
                     for j in range(0, F.n_cells, hp["cells_per_batch"])]
            rng.shuffle(steps)
        else:
            steps = [(rng.choice(len(rows), hp["rows_per_batch"], replace=False),
                      rng.choice(F.n_cells, min(hp["cells_per_batch"], F.n_cells), replace=False))
                     for _ in range(hp["steps_per_epoch"])]
        for ri, ci in steps:
            loss = (q_loss(model, F, data, [rows[i] for i in ri], np.sort(ci)) if family == "qdm"
                    else g_loss(model, F, data, [rows[i] for i in ri], np.sort(ci), hp))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            a, b = grad_norms(model)
            gn.append(a)
            ge.append(b)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"tag": tag, "epoch": ep, "train_loss": float(np.mean(losses)), "grad_norm": float(np.mean(gn)),
               "grad_norm_encoder": float(np.mean(ge)), "lr": hp["lr"], "sec": time.time() - t0}
        if val_rows:
            rec["val_loss"] = (q_eval_loss(model, F, data, val_rows) if family == "qdm"
                               else g_eval_loss(model, F, data, val_rows, hp["val_seqs"], seed + 7))
            if rec["val_loss"] < best[0]:
                best = (rec["val_loss"], ep, None)
        hist.append(rec)
        with log_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        log(f"  {tag} ep {ep:3d} train {rec['train_loss']:.4f}" + (f" val {rec['val_loss']:.4f}" if val_rows else "")
            + f" |g| {rec['grad_norm']:.3f} enc {rec['grad_norm_encoder']:.3f} ({rec['sec']:.0f}s)")
    return model, hist, best[1]


def report_html(path: Path, title: str, curves: dict[str, list[dict]], meta: dict) -> None:
    """Self-contained diagnostics page: loss curves (train/val per epoch) and gradient norms."""
    def svg(series: list[tuple[str, list[float], list[float], str]], ylab: str, mark: int | None = None) -> str:
        xs = [v for _, xv, _, _ in series for v in xv]
        ys = [v for _, _, yv, _ in series for v in yv if math.isfinite(v)]
        if not xs or not ys:
            return ""
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if y1 - y0 < 1e-12:
            y1 = y0 + 1
        W, H, m = 640, 240, 44
        X = lambda v: m + (v - x0) / max(x1 - x0, 1) * (W - m - 10)  # noqa: E731
        Y = lambda v: H - 28 - (v - y0) / (y1 - y0) * (H - 40)  # noqa: E731
        out = [f'<svg viewBox="0 0 {W} {H}" width="100%"><rect width="{W}" height="{H}" fill="var(--bg)"/>']
        for k in range(5):
            v = y0 + (y1 - y0) * k / 4
            out.append(f'<line x1="{m}" x2="{W-10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--rule)"/>'
                       f'<text x="{m-4}" y="{Y(v)+4:.1f}" text-anchor="end">{v:.4g}</text>')
        out.append(f'<text x="{m}" y="12">{ylab}</text><text x="{W-10}" y="{H-8}" text-anchor="end">epoch</text>')
        if mark is not None and mark > 0:
            out.append(f'<line x1="{X(mark):.1f}" x2="{X(mark):.1f}" y1="14" y2="{H-28}" stroke="var(--mute)" stroke-dasharray="4 3"/>')
        for lab, x, y, col in series:
            pts = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(x, y) if math.isfinite(b))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        out.append("</svg>")
        legend = " ".join(f'<span style="color:{c}">■ {lab}</span>' for lab, _, _, c in series)
        return f'<div class="leg">{legend}</div>' + "".join(out)

    body = []
    for name, h in curves.items():
        ep = [r["epoch"] for r in h]
        ser = [("train", ep, [r["train_loss"] for r in h], "var(--a)")]
        if any("val_loss" in r for r in h):
            ser.append(("inner val", ep, [r.get("val_loss", float("nan")) for r in h], "var(--b)"))
        best = meta.get("best_epochs", {}).get(name)
        body.append(f"<h2>{name}</h2>" + svg(ser, "loss", best)
                    + svg([("|grad| all", ep, [r["grad_norm"] for r in h], "var(--a)"),
                           ("|grad| encoder", ep, [r["grad_norm_encoder"] for r in h], "var(--b)")], "grad norm"))
    path.write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{--bg:#fbfbfa;--fg:#1d252c;--rule:#dde2e5;--mute:#7b858c;--a:#2f6ea5;--b:#c0532f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151b20;--fg:#e2e8ec;--rule:#2b353d;--mute:#8d99a1;--a:#78aee0;--b:#ec8a65}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px}}
svg text{{fill:var(--mute);font-size:11px}} pre{{background:var(--rule);padding:8px;overflow-x:auto}} .leg{{font-size:12px}}
</style><h1>{title}</h1><pre>{json.dumps(meta, indent=1, default=str)}</pre>{''.join(body)}""")


def gen_hp_overrides(args) -> dict:
    over = {}
    for opt, key in (("gen_noise", "in_noise"), ("gen_ss", "ss_p"), ("gen_ss_passes", "ss_passes"),
                     ("gen_hidden", "hidden"), ("gen_doyh", "n_harm"), ("gen_epochs", "max_epochs")):
        if getattr(args, opt) is not None:
            over[key] = getattr(args, opt)
    if args.gen_skip:
        over["skip"] = True
    if args.gen_noise_anneal:
        if not over.get("in_noise"):
            raise ValueError("--gen-noise-anneal needs --gen-noise > 0")
        over["noise_anneal"] = True
    if args.gen_noise_floor is not None:
        if not args.gen_noise_anneal or not 0.0 < args.gen_noise_floor < 1.0:
            raise ValueError("--gen-noise-floor needs --gen-noise-anneal and 0 < floor < 1")
        over["noise_floor"] = args.gen_noise_floor
    if over.get("ss_passes", 1) > 1 and not over.get("ss_p"):
        raise ValueError("--gen-ss-passes needs --gen-ss")
    return over


def cmd_train(args, F: Fold, out: Path) -> None:
    hp = dict(DEFAULTS[args.family])
    if args.family == "gen":
        hp.update(gen_hp_overrides(args))
    if args.smoke:
        hp.update(max_epochs=2, steps_per_epoch=3, val_seqs=512, cells_per_batch=min(hp["cells_per_batch"], 128))
    data = QData(F, args.resid) if args.family == "qdm" else GData(F)
    log_path = out / "log.jsonl"
    log_path.unlink(missing_ok=True)
    curves, best_eps = {}, {}
    if args.fold == R.TEST:  # deployment model: all three SSPs, epoch count fixed from the LOSO folds
        if args.epochs < 0:
            raise ValueError("--fold ssp245 needs --epochs (mean E* of the LOSO folds; 0 allowed for _resid)")
        if args.epochs == 0 and not args.resid:
            raise ValueError("--epochs 0 is only meaningful for _resid arms (pure linear pattern)")
        e_star = args.epochs
    else:
        a, b = F.train
        for tag, tr, va in (("innerA", [a], b), ("innerB", [b], a)):
            _, h, be = fit(args.family, F, data, args.variant, hp, tr, va, hp["max_epochs"], args.seed, log_path, tag)
            curves[tag], best_eps[tag] = h, be
        e_min = 0 if getattr(data, "lin", None) is not None else 1
        e_star = max(e_min, round(np.mean(list(best_eps.values()))))
    model, h, _ = fit(args.family, F, data, args.variant, hp, F.train, None, e_star, args.seed, log_path, "final")
    curves["final"] = h
    ck = {"state": model.state_dict(), "hp": hp, "variant": args.variant, "family": args.family,
          "fold": args.fold, "seed": args.seed, "e_star": e_star, "best_epochs": best_eps}
    if args.family == "qdm":
        ck["qnorm"] = {"base": data.norm.base, "scale": data.norm.scale}
        ck["lin"] = data.lin
    if args.family == "gen":
        ck["drift"] = gen_drift_diag(model, F, data, TD.train_rows(F.train), args.seed + 13)
        log(f"  drift (data -> sampled): " + "; ".join(
            f"{s} " + "/".join(f"{a:.2f}->{b:.2f}" for a, b in zip(ck['drift']['data'][s], ck['drift']['sampled'][s]))
            for s in ("mean", "sd", "lag1", "cat_freq")))
    torch.save(ck, out / "model.pt")
    meta = {"name": out.parent.name, "fold": args.fold, "train": F.train, "hp": hp, "best_epochs": best_eps,
            "e_star": e_star, "n_cells": F.n_cells, "drift": ck.get("drift"),
            "inner_untrained_val": {t: curves[t][0]["val_loss"] for t in best_eps},
            "inner_best_val": {t: min(r["val_loss"] for r in curves[t]) for t in best_eps},
            "inner_last_val": {t: curves[t][-1]["val_loss"] for t in best_eps}}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    report_html(out / "report.html", f"{out.parent.name} · {args.fold}", curves, meta)
    log(f"trained {out}  E*={e_star} (inner best {best_eps})")


# ------------------------------------------------------------------ evaluation
_W: dict = {}


def _qdm_task(args: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """One realization r on land-cell chunk [c0, c1): render with QDM, return indices (86, c)."""
    r, c0, c1 = args
    keys, us = _W["keys"][r], _W["us"][r]
    days = {}
    for v in M.ALL_VARS:
        days[v] = np.stack([(_W["hist"][v][u] if u < R.N_HIST else _W["ssp"][k][v][u - R.N_HIST])[:, c0:c1]
                            for k, u in zip(keys, us)])
    qd = np.stack([_W["qhat"][k][u][..., c0:c1] for k, u in zip(keys, us)])
    if _W.get("keys_pr") is not None:   # precipitation from its own donor draws (--pr-kernel-h)
        kp, up = _W["keys_pr"][r], _W["us_pr"][r]
        days["pr"] = np.stack([(_W["hist"]["pr"][u] if u < R.N_HIST else _W["ssp"][k]["pr"][u - R.N_HIST])[:, c0:c1]
                               for k, u in zip(kp, up)])
        vi = M.ALL_VARS.index("pr")
        qd[:, :, vi] = np.stack([_W["qhat"][k][u][:, vi, ..., c0:c1] for k, u in zip(kp, up)])
    qt = _W["qhat"][_W["target"]][R.N_HIST:][..., c0:c1]
    if _W.get("bags") is not None:     # `_bag<B>`: realization r renders from bootstrap refit r mod B
        qt = _W["bags"][r % len(_W["bags"])][..., c0:c1]
    if _W.get("center") is not None:
        qt = qt - _W["center"][..., c0:c1]
    if _W.get("shrink") is not None:
        # delta shrinkage (arsen v7 t_shrink / qstrength): map only a share s of the forced change donor -> target
        s = np.asarray(_W["shrink"], dtype=qt.dtype)[None, None, :, None, None]   # per var, ALL_VARS order
        qt = qd + s * (qt - qd)
    wet = None
    if _W.get("wetf") is not None:
        wf = _W["wetf"]
        dfrac = wf[_W["target"]][R.N_HIST:][..., c0:c1] - np.stack([wf[k][u][..., c0:c1] for k, u in zip(keys, us)])
        rng = np.random.default_rng([_W["seed"], r, c0])
        wet = (dfrac, rng.random(dfrac.shape))
    fields = render_qdm(days, qt, qd, TD.TEMP_LEVELS, TD.PR_LEVELS, doy=_W.get("doy", False), wet=wet)
    if _W.get("mkv") is not None:
        # `_mkv` (option 3): wet/dry occurrence regenerated by a pooled Markov model (climx.occgen), amounts re-ranked
        mk = _W["mkv"]
        if mk["edge"]:    # `_mkve` (v2): per (month, cell) wet-fraction level toward the pooled model, spell-edge edits
            fields["pr"], mkv_info = OG.edge_apply(fields["pr"], mk["f"][..., c0:c1],
                                                   np.random.default_rng([_W["seed"], r, c0, 78]), add_only=mk["add_only"])
        elif mk["delta"]:   # `_mkvd`: forced change b * (Ghat_target - Ghat_donor-year) on top of the rendered rates
            kp, up = (_W["keys_pr"][r], _W["us_pr"][r]) if _W.get("keys_pr") is not None else (keys, us)
            dg = mk["g_tgt"] - np.array([_W["ghat"][k][u] for k, u in zip(kp, up)], dtype=np.float32)   # (86,)
            b = mk["b"][..., c0:c1]
            p01, p11 = b[0][None] * dg[:, None, None], b[1][None] * dg[:, None, None]
        else:
            p01, p11 = mk["p01"][..., c0:c1], mk["p11"][..., c0:c1]
        if not mk["edge"]:
            fields["pr"], mkv_info = OG.mkv_apply(fields["pr"], p01, p11, np.random.default_rng([_W["seed"], r, c0, 77]),
                                                  delta=mk["delta"])
        if r == 0 and c0 == 0:
            log(f"  mkv r0 c0: {mkv_info}")
    if _W.get("qbc") is not None:
        # `_qbc`: per-cell daily-field correction from the fold model's in-sample recon of its training SSPs (mvx `_bc`
        # estimator): each day shifted by w x the band profile at its rank within its month (years play the role of
        # mvx's realizations), then tasmin <= tas <= tasmax. Daily fields, before the indices (rule 2).
        f2 = {v: np.ascontiguousarray(a.transpose(1, 0, 2)) for v, a in fields.items()}       # (365, T, c)
        f2 = _W["bc_apply"](f2, _W["qbc"][..., c0:c1], _W["qbc_w"])
        fields = {v: np.ascontiguousarray(a.transpose(1, 0, 2)) for v, a in f2.items()}
    if _W.get("dayfix") is not None:
        # `_dfapi` / `_dfzero`: fold-wide daily-field fixes fitted on the fold model's training-SSP recons
        # (scripts/qshift_dayfix_fit.py, src/climx/dayfix.py). Daily fields, before the indices (rule 2).
        dfx = _W["dayfix"]
        if dfx.get("api") is not None:
            fields = DF.api_apply(fields, dfx["api"])
        if dfx.get("zero") is not None:
            fields = DF.zero_apply(fields, dfx["zero"])
    return _indices(fields, {k: a[:, c0:c1] for k, a in _W["thr"].items()})


CAL364 = False  # set by --cal364: emit fields on the data's calendar, where 2100 has 364 days (no 31 Dec)


def _indices(fields: dict[str, np.ndarray], thr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n_t = fields["tas"].shape[0]
    flat = {v: a.reshape(n_t * 365, -1) for v, a in fields.items()}
    year = np.repeat(np.arange(2015, 2015 + n_t), 365)
    doy = np.tile(np.arange(1, 366), n_t)
    if CAL364 and 2015 + n_t - 1 == 2100:
        # The ClimX calendar (calendar.json, every SSP file and the SSP2-4.5 inputs) has 364 days in 2100;
        # the truth's indices are computed on that calendar. Dropping the padded day is a field-level choice.
        keep = ~((year == 2100) & (doy == 365))
        flat, year, doy = {v: a[keep] for v, a in flat.items()}, year[keep], doy[keep]
    return {k: v.astype(np.float32) for k, v in annual_indices(flat, year, doy, thr).items()}


def _gen_task(args: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    fields, thr = args
    return _indices(fields, thr)


def load_truth_thr(F: Fold) -> tuple[dict, dict]:
    z = np.load(FULL_LOSO / "thr_stride4.npz")
    thr = {k: z[k][:, F.land_idx] for k in z.files}
    truth = {s: dict(np.load(FULL_LOSO / f"truth_{s}_stride4.npz")) for s in SSPS}
    return thr, truth


@torch.no_grad()
def predict_q(model: QuantileModel, F: Fold, qnorm: TD.QNorm, key: str, years: range,
              lin: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """(251, 12, 4, L, C) decoded model-space quantiles for the requested years (others zero)."""
    out = np.zeros((251, 12, 4, len(TD.TEMP_LEVELS), F.n_cells), np.float32)
    idx_all = np.arange(F.n_cells)
    for i in range(0, len(years), 8):
        us = list(years)[i:i + 8]
        for c0 in range(0, F.n_cells, 2048):
            idx = idx_all[c0:c0 + 2048]
            tok, loc = F.batch_inputs([(key, u) for u in us], idx)
            y = model(tok, loc, F.cell_subset(idx)).float().cpu().numpy()      # (B, N, 12, 4, L)
            out[us, ..., c0:c0 + len(idx)] = y.transpose(0, 2, 3, 4, 1)
    out = out * qnorm.scale + qnorm.base
    if lin is not None:
        g = np.zeros(251, np.float32)
        g[list(years)] = F.ghat[key][list(years)]
        out += lin["A"][None] + g[:, None, None, None, None] * lin["B"][None]
    out[:] = np.sort(out, axis=-2)
    return out


def smooth_years(a: np.ndarray, window: int) -> np.ndarray:
    """Centred moving mean over axis 0 with a shrinking window at the ends; a (T, ...)."""
    h = window // 2
    c = np.concatenate([np.zeros((1,) + a.shape[1:], np.float64), np.cumsum(a, axis=0, dtype=np.float64)])
    lo = np.clip(np.arange(len(a)) - h, 0, len(a))
    hi = np.clip(np.arange(len(a)) + h + 1, 0, len(a))
    n = (hi - lo).reshape((-1,) + (1,) * (a.ndim - 1))
    return ((c[hi] - c[lo]) / n).astype(np.float32)


QS_VARS = {"pr": (3,), "tn+pr": (2, 3), "all": (0, 1, 2, 3)}   # variable order in qhat: tas, tasmax, tasmin, pr


def qsmooth_qhat(F: Fold, qhat: dict[str, np.ndarray], window: int, which: str) -> tuple[dict[str, np.ndarray], dict]:
    """`_qs<W><vars>`: centred W-year moving mean of the target's 2015-2100 predicted monthly quantiles (field-level
    forced distribution, BEFORE rendering and index computation), for the chosen variables. Removes year-to-year
    wiggles the forcing features inject (e.g. annual aerosol emissions) that the truth's forced response lacks; the
    rendered days still carry full weather variability. Quantile order is restored per year afterwards."""
    q = qhat[F.fold]
    fut = q[R.N_HIST:].astype(np.float64)                                           # (86, 12, 4, L, C)
    before = fut.copy()
    for v in QS_VARS[which]:
        fut[:, :, v] = smooth_years(fut[:, :, v], window)
    fut = np.sort(fut, axis=-2)
    d = fut - before
    info = {"window": window, "vars": which,
            "rms_change_per_var": [float(np.sqrt((d[:, :, v] ** 2).mean())) for v in range(4)]}
    log(f"  qsmooth W={window} vars={which}: rms change per var {np.round(info['rms_change_per_var'], 4).tolist()}")
    out = dict(qhat)
    out[F.fold] = np.concatenate([q[:R.N_HIST], fut.astype(q.dtype)])
    return out, info


def spsmooth_qhat(F: Fold, qhat: dict[str, np.ndarray], sigma_km: float, which: str) -> tuple[dict[str, np.ndarray], dict]:
    """`_sp<km><vars>`: spatial Gaussian smoothing (great-circle distance, sigma_km, cut at 3 sigma, land cells only)
    of the target's predicted FORCED CHANGE (2015-2100 quantiles minus the target's own 2005-2014 mean prediction).
    The per-cell base climatology is untouched, so coasts / orography keep their own levels; only the response,
    estimated cell by cell by the ridge, is pooled with its neighbours (forum 759538: smoothing fitted parameters
    across cells is allowed). Quantile order is restored per year afterwards."""
    if qhat[F.fold].shape[-1] != F.n_cells:
        raise NotImplementedError("spsmooth: needs qhat on the fold's own cells")
    q = qhat[F.fold]
    base = q[AMPSC_BASE].astype(np.float64).mean(0)                                 # (12, 4, L, C)
    fut = q[R.N_HIST:].astype(np.float64)                                           # (86, 12, 4, L, C)
    lat, lon = np.radians(F.lat), np.radians(F.lon)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    la, lo = torch.tensor(lat, device=dev), torch.tensor(lon, device=dev)
    cosd = (torch.sin(la)[:, None] * torch.sin(la)[None] + torch.cos(la)[:, None] * torch.cos(la)[None]
            * torch.cos(lo[:, None] - lo[None])).clamp(-1, 1)
    d = 6371.0 * torch.arccos(cosd)                                                 # (C, C) km
    K = torch.exp(-0.5 * (d / sigma_km) ** 2) * (d <= 3 * sigma_km)
    K = (K / K.sum(1, keepdim=True)).float()
    n_nb = float((K > 0).sum(1).float().mean())
    out_fut = fut.copy()
    for v in QS_VARS[which]:
        delta = fut[:, :, v] - base[None, :, v]                                     # (86, 12, L, C)
        flat = torch.tensor(delta.reshape(-1, F.n_cells), device=dev, dtype=torch.float32)
        sm = (flat @ K.T).cpu().numpy().astype(np.float64).reshape(delta.shape)
        out_fut[:, :, v] = base[None, :, v] + sm
    out_fut = np.sort(out_fut, axis=-2)
    dd = out_fut - fut
    info = {"sigma_km": sigma_km, "vars": which, "mean_neighbours": n_nb,
            "rms_change_per_var": [float(np.sqrt((dd[:, :, v] ** 2).mean())) for v in range(4)]}
    log(f"  spsmooth sigma={sigma_km:g} km vars={which}: {n_nb:.1f} cells in kernel, rms change per var "
        f"{np.round(info['rms_change_per_var'], 4).tolist()}")
    del K, d, cosd
    out = dict(qhat)
    out[F.fold] = np.concatenate([q[:R.N_HIST], out_fut.astype(q.dtype)])
    return out, info


def oracle_qhat(F: Fold, mode: str, gmt: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """ANALYSIS ONLY (uses the held-out truth; never a submission path). The true monthly quantiles in
    model space, per scenario series hist+SSP (251 years): `raw` = each year's own quantiles (the most QDM
    could ever do, including weather noise no emulator can know); `smooth<w>` = centred w-year mean (the
    true forced response, but still carrying ~half its error as the truth member's decadal noise); `fitg` / `fitg2` =
    each series' own least-squares fit on its TRUE 21-y GMT (linear / quadratic) — the best possible pattern-scaling
    model, with too few parameters to memorize the weather (needs `gmt` = P["gmt_raw"])."""
    Q = QData(F, resid=False)
    out = {}
    for k in F.keys:
        series = np.concatenate([np.asarray(Q.hist), np.asarray(Q.ssp[k])]).astype(np.float32)
        if mode.startswith("smooth"):
            series = smooth_years(series, int(mode[len("smooth"):]))
        elif mode in ("fitg", "fitg2"):
            if gmt is None:
                raise ValueError("oracle fitg* needs the true GMT series")
            g = smooth_years(np.asarray(gmt[k], np.float64)[:, None], 21)[:, 0]
            G = np.stack([np.ones_like(g), g] + ([g ** 2] if mode == "fitg2" else []), axis=1)   # (251, p)
            coef, *_ = np.linalg.lstsq(G, series.reshape(251, -1).astype(np.float64), rcond=None)
            series = (G @ coef).astype(np.float32).reshape(series.shape)
        elif mode != "raw":
            raise ValueError(f"unknown oracle mode {mode!r}")
        out[k] = np.sort(series, axis=-2)
    return out


SHIFT_LAMS = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)


def regional_ghat(F: Fold) -> dict[str, np.ndarray]:
    """key -> (251, C) emulated AR6-regional mean tas (K): per region, a two-box emulator with the Ghat design
    (gmt_design, the fold's TAUS) fitted to that region's cos-lat-weighted annual mean tas on the fold's TRAINING rows
    (historical + training SSPs; 21-y smoothed when --gmt-target sm21), then predicted from each key's forcing alone."""
    root = Path("outputs/smoke_runs/shift") if F.smoke else Path("outputs/tformer/shift")
    phase = "" if F.cache.name == "cache" else f"_{F.cache.name}"
    path = root / f"rg_{F.fold}{GMT_TAG}_n{F.n_cells}{phase}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in F.keys}
    coslat = np.load(F.cache / "cells.npz")["coslat"][:F.n_cells].astype(np.float64)
    ann = lambda f: np.asarray(np.load(F.cache / f, mmap_mode="r")[..., :F.n_cells], np.float64).mean(axis=1)  # noqa: E731
    hist = ann("daily_hist_tas.npy")                                            # (165, C)
    series = {s: np.concatenate([hist, ann(f"daily_{s}_tas.npy")]) for s in F.train}   # (251, C), training keys only
    regions = np.unique(F.region)
    out = {k: np.zeros((TD.N_ALL, F.n_cells)) for k in F.keys}
    for r in regions:
        m = F.region == r
        w = coslat[m] / coslat[m].sum()
        tr = {s: series[s][:, m] @ w for s in F.train}
        if GMT_TARGET == "gsm":
            tr = {s: running_mean(v, 21) for s, v in tr.items()}
        emu = GmtEmulator(fast=TAUS[0], slow=TAUS[-1], mid=TAUS[1] if len(TAUS) == 3 else None).fit(
            [(F.forc_emu[F.train[0]], tr[F.train[0]], np.arange(TD.N_ALL) < R.N_HIST)]
            + [(F.forc_emu[s], tr[s], np.arange(TD.N_ALL) >= R.N_HIST) for s in F.train])
        for k in F.keys:
            out[k][:, m] = np.asarray(emu.predict(F.forc_emu[k]))[:, None]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    log(f"  regional emulator: {len(regions)} regions, cached {path}")
    return out


NORM_CODES = ("aerb", "aerb500", "aerb1500", "ccn")   # per-cell map codes normalised by a historical cell mean


def aer_map_norms(F: Fold, codes: list[str]) -> dict[str, float]:
    """Historical (1850-2014) mean over the fold's cell set of the blurred source behind each per-cell normalised code:
    the b0 / n0 that aer_map_features uses on that cell set, for reuse when it is evaluated at other cells."""
    want = [c for c in codes if c in NORM_CODES]
    if not want:
        return {}
    import netCDF4  # noqa: PLC0415
    ds = netCDF4.Dataset(Path("data/full") / "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc")
    lat, lon = np.asarray(ds["lat"][:], np.float64), np.asarray(ds["lon"][:], np.float64)
    ds.close()
    cz = np.load(F.cache / "cells.npz")
    clat, clon = lat[cz["i_lat"][:F.n_cells]], lon[cz["j_lon"][:F.n_cells]]
    h = np.load(F.full_cache / "forcing_historical.npz")
    out = {}
    for c in want:
        src = SH.ccn_source(h["so2"], h["om"]) if c == "ccn" else h["so2"]
        sigma = 1000.0 if c == "ccn" else SH.BURDEN_SIGMA_KM[c]
        out[c] = float(SH.burden_kernel_apply(np.asarray(src), lat, lon, clat, clon, sigma)[:R.N_HIST].mean())
    return out


def aer_map_features(F: Fold, codes: list[str], cells: tuple[np.ndarray, np.ndarray] | None = None,
                     norms: dict[str, float] | None = None) -> dict[str, dict[str, np.ndarray]]:
    """key -> code -> array for the full-grid aerosol codes (aerreg, aerb*, hemi) in `codes`. Fold-independent (scales
    are 1850-2014 means, historical = training data in every fold), so cached per key and cell set.

    cells = (i_lat, j_lon) full-grid indices: compute at those cells instead of the fold's cell set, uncached (the
    submission path, per latitude band). The per-cell codes (aerb*, ccn) are normalised by a historical mean over cells;
    with `cells` that mean must come from the fold's cell set, so pass `norms` (from aer_map_norms) or it raises."""
    want = [c for c in codes if c in SH.MAP_CODES]
    if not want:
        return {k: {} for k in F.keys}
    if cells is None:
        root = Path("outputs/smoke_runs/shift") if F.smoke else Path("outputs/tformer/shift")
        phase = "" if F.cache.name == "cache" else f"_{F.cache.name}"
        path = root / f"aerfeat_n{F.n_cells}{phase}.npz"
        z = dict(np.load(path)) if path.exists() else {}
    else:
        path, z = None, {}
        missing = [c for c in want if c in NORM_CODES and (norms is None or c not in norms)]
        if missing:
            raise ValueError(f"aer_map_features(cells=...) needs fold-cell-set norms for {missing}")
    need = [c for c in want if any(f"{k}__{c}" not in z for k in F.keys)]
    if need:
        import netCDF4  # noqa: PLC0415 - only needed once to read the full-grid coordinates
        ds = netCDF4.Dataset(Path("data/full") / "NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc")
        lat, lon = np.asarray(ds["lat"][:], np.float64), np.asarray(ds["lon"][:], np.float64)
        ds.close()
        if cells is None:
            cz = np.load(F.cache / "cells.npz")
            ci, cj = cz["i_lat"][:F.n_cells], cz["j_lon"][:F.n_cells]
        else:
            ci, cj = cells
        clat, clon = lat[ci], lon[cj]
        h = np.load(F.full_cache / "forcing_historical.npz")
        keys = sorted(set(F.keys) | set(SSPS))
        maps = {k: {sp: np.concatenate([h[sp], np.load(F.full_cache / f"forcing_{k}.npz")[sp]])
                    for sp in ("so2", "bc", "om")} for k in keys}
        n_s = TD.N_ALL - R.N_HIST

        def blur_all(src: dict[str, np.ndarray], qlat, qlon, sigma: float) -> dict[str, np.ndarray]:
            """Blur every key's (251, nlat, nlon) source at the query points; historical blurred once."""
            allE = np.concatenate([src[keys[0]][:R.N_HIST]] + [src[k][R.N_HIST:] for k in keys])
            B = SH.burden_kernel_apply(allE, lat, lon, qlat, qlon, sigma)
            return {k: np.concatenate([B[:R.N_HIST], B[R.N_HIST + i * n_s: R.N_HIST + (i + 1) * n_s]])
                    for i, k in enumerate(keys)}
        for c in need:
            t1 = time.time()
            if c == "easo2":
                for k in keys:
                    z[f"{k}__easo2"] = SH.easo2_share(maps[k]["so2"], lat, lon)
            elif c == "so2c":
                for k in keys:
                    z[f"{k}__so2c"] = SH.so2_concave(maps[k]["so2"], lat, R.N_HIST)
            elif c == "ombc":
                eps = 1e-3 * float(np.mean(h["gBC"]))
                for k in keys:
                    om = maps[k]["om"][:, ci, cj].astype(np.float64)
                    bc = maps[k]["bc"][:, ci, cj].astype(np.float64)
                    z[f"{k}__ombc"] = np.log((om + eps) / (bc + eps))[:, :, None].astype(np.float32)
            elif c in ("ccn", "twg"):
                src = {k: SH.ccn_source(maps[k]["so2"], maps[k]["om"]) for k in keys}
                if c == "ccn":
                    N = blur_all(src, clat, clon, 1000.0)
                    n0 = norms["ccn"] if cells is not None else float(N[keys[0]][:R.N_HIST].mean())
                    for k in keys:
                        z[f"{k}__ccn"] = np.log1p(N[k] / n0)[:, :, None].astype(np.float32)
                else:
                    gl, go = np.meshgrid(lat[::2], lon[::4], indexing="ij")
                    N = blur_all(src, gl.ravel(), go.ravel(), 1000.0)
                    wq = np.cos(np.deg2rad(gl.ravel()))
                    n0 = float((N[keys[0]][:R.N_HIST] * wq).sum() / (wq.sum() * R.N_HIST))
                    for k in keys:
                        z[f"{k}__twg"] = ((np.log1p(N[k] / n0) * wq).sum(1) / wq.sum())[:, None]
            elif c == "aerreg":
                for k in keys:
                    z[f"{k}__aerreg"] = SH.aer_regional(maps[k], lat, lon, R.N_HIST)
            elif c == "hemi":
                for k in keys:
                    z[f"{k}__hemi"] = SH.hemi_asym(maps[k]["so2"], lat)
            else:
                B = blur_all({k: maps[k]["so2"] for k in keys}, clat, clon, SH.BURDEN_SIGMA_KM[c])
                b0 = norms[c] if cells is not None else float(B[keys[0]][:R.N_HIST].mean())
                for k in keys:
                    z[f"{k}__{c}"] = SH.burden_features(B[k], b0).astype(np.float32)
            log(f"  map feature {c}: {time.time() - t1:.0f}s")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **z)
    return {k: {c: z[f"{k}__{c}"] for c in want} for k in F.keys}


def shift_X(F: Fold, spec: str) -> dict[str, np.ndarray]:
    """key -> (251, C, p) raw shift-model predictors (src/climx/shift.py)."""
    out = {}
    codes = SH.parse_spec(spec)
    rg = regional_ghat(F) if "rg" in codes else None
    aer = aer_map_features(F, codes)
    for k in F.keys:
        local = TD.local_tokens(F.cache, k, F.loc_scale)[:, :F.n_cells]
        g = ORACLE_GMT if (ORACLE_GMT is not None and k == F.fold) else F.ghat[k]
        aux = dict(aer[k])
        if "gfs" in codes:
            aux["gfs"] = gmt_parts(F.emu, F.forc_emu[k])
        out[k] = SH.raw_predictors(spec, g, TD.combined_forcing(F.full_cache, k), local,
                                   None if rg is None else rg[k], aux)
    return out


def shift_rows(F: Fold, Q: QData, X: dict, rows: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    Xr = np.stack([X[k][u] for k, u in rows])
    Yr = np.stack([Q.raw(k, u) for k, u in rows]).reshape(len(rows), -1, F.n_cells)
    return Xr, Yr


def iw_weights(F: Fold, rows: list[tuple[str, int]], target: str, alpha: float) -> tuple[np.ndarray, dict]:
    """Covariate-shift importance weights for training `rows` toward `target`'s 2015-2100 forcing years:
    probabilistic-classification density ratio on per-year forcing features, flattened by alpha (shift.py).
    Uses the target's forcings only (observed inputs), never its fields."""
    feats = {k: SH.global_features(F.ghat[k], TD.combined_forcing(F.full_cache, k)) for k in {k for k, _ in rows} | {target}}
    w, info = SH.density_ratio(np.stack([feats[k][u] for k, u in rows]), feats[target][R.N_HIST:])
    v, ess = SH.temper(w, alpha)
    return v, {"auc": info["auc"], "auc_cv": info["auc_cv"], "ess": ess, "alpha": alpha}


def shift_fit(F: Fold, Q: QData, X: dict, lams=SHIFT_LAMS, lam: float | None = None,
              iw: float | None = None) -> tuple[SH.Ridge, dict]:
    """Choose the ridge strength on the two inner tasks (fit hist + one training SSP, validate on the other;
    held-out SSP never touched), then fit on all training rows. iw = alpha: importance-weight the rows toward
    the scenario being predicted (inner: the inner validation SSP; final: the fold's target)."""
    rows_all = TD.train_rows(F.train)
    _, Y_all = shift_rows(F, Q, X, rows_all)
    sd = np.maximum(Y_all.std(axis=0), 1e-3)
    inner = {}
    if lam is None:
        tasks = []
        for fit_s, val_s in ((F.train[0], F.train[1]), (F.train[1], F.train[0])):
            rows_f = [(fit_s, u) for u in range(R.N_HIST)] + ssp_rows(fit_s)
            Xf, Yf = shift_rows(F, Q, X, rows_f)
            Xv, Yv = shift_rows(F, Q, X, ssp_rows(val_s))
            wf = iw_weights(F, rows_f, val_s, iw)[0] if iw is not None else None
            tasks.append((Xf, Yf, Xv, Yv, wf))
        for lm in lams:
            inner[lm] = float(np.mean([SH.weighted_err(SH.Ridge.fit(Xf, Yf, lm, w=wf).predict(Xv), Yv, sd, F.w).mean()
                                       for Xf, Yf, Xv, Yv, wf in tasks]))
        lam = min(inner, key=inner.get)
    X_all, _ = shift_rows(F, Q, X, rows_all)
    w_all, iw_info = iw_weights(F, rows_all, F.fold, iw) if iw is not None else (None, None)
    model = SH.Ridge.fit(X_all, Y_all, lam, w=w_all)
    return model, {"lam": lam, "inner_err": inner, "iw": iw_info}


class WetData:
    """Monthly wet-day fraction (pr >= 1 mm/day) per year and cell, as a shift-model target: raw(k, u) (12, C)."""

    def __init__(self, F: Fold, G: "GData"):
        def frac(a: np.ndarray) -> np.ndarray:
            w = np.asarray(a) >= TD.PR_WET
            return np.stack([w[:, M.MONTH_OF_DOY == m].mean(axis=1) for m in range(12)], axis=1).astype(np.float32)
        self.hist = frac(G.hist["pr"])
        self.ssp = {s: frac(G.ssp[s]["pr"]) for s in SSPS}

    def raw(self, key: str, u: int) -> np.ndarray:
        return self.hist[u] if u < R.N_HIST else self.ssp[key][u - R.N_HIST]


def shift_model_cached(F: Fold, data, X: dict, tag: str, iw: float | None = None,
                       lam: float | None = None) -> tuple[SH.Ridge, dict]:
    """shift_fit, cached on disk per fold / target / spec (the inner lambda selection is the slow part)."""
    root = Path("outputs/smoke_runs/shift/models") if F.smoke else Path("outputs/tformer/shift/models")
    phase = "" if F.cache.name == "cache" else f"_{F.cache.name}"   # submission phase caches (cache_p1..3)
    path = root / f"{tag}_{F.fold}_n{F.n_cells}{phase}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return (SH.Ridge(z["xm"], z["xs"], z["A"], z["B"], float(z["lam"])),
                {"lam": float(z["lam"]), "inner_err": z["inner_err"].item(), "cached": str(path),
                 "iw": z["iw"].item() if "iw" in z.files else None})
    model, info = shift_fit(F, data, X, iw=iw, lam=lam)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, xm=model.xm, xs=model.xs, A=model.A, B=model.B, lam=model.lam,
             inner_err=np.array(info["inner_err"], dtype=object), iw=np.array(info.get("iw"), dtype=object))
    return model, info


def wet_qhat(F: Fold, G: "GData", spec: str) -> tuple[dict[str, np.ndarray], dict]:
    """Shift-model wet-day fraction key -> (251, 12, C), clipped to [0, 1]."""
    X = shift_X(F, spec)
    model, info = shift_model_cached(F, WetData(F, G), X, f"wet_{spec}{GMT_TAG}")
    out = {k: np.clip(model.predict(X[k]).reshape(251, 12, F.n_cells), 0.0, 1.0) for k in F.keys}
    log(f"  wet-day model {spec}: lam {info['lam']}")
    return out, info


def shift_qhat(F: Fold, spec: str, iw: float | None = None, lam: float | None = None) -> tuple[dict[str, np.ndarray], dict]:
    Q = QData(F, resid=False)
    X = shift_X(F, spec)
    tag = f"q_{spec}" + (f"_iw{iw}" if iw is not None else "") + (f"_lam{lam:g}" if lam is not None else "")
    tag += GMT_TAG + TD.QLEVEL_TAG
    model, info = shift_model_cached(F, Q, X, tag, iw, lam)
    L = len(TD.TEMP_LEVELS)
    qhat = {k: np.sort(model.predict(X[k]).reshape(251, 12, 4, L, F.n_cells), axis=-2) for k in F.keys}
    log(f"  shift {spec}: lam {info['lam']} inner err "
        + " ".join(f"{k}:{v:.4f}" for k, v in info["inner_err"].items()))
    return qhat, info


def bag_qhat(F: Fold, spec: str, lam: float, n_bag: int, seed: int):
    """`_bag<B>`: B refits of the shift ridge at the fold's lambda with Bayesian-bootstrap weights on 10-year blocks of
    the training rows (historical blocks shared, each training SSP's own blocks), Exp(1) per block. Returns the TARGET's
    predicted quantiles per refit, (251, 12, 4, L, C) each (a generator: one refit in memory at a time). Realization r renders from refit r mod B, so the
    realization mean integrates the ridge's coefficient uncertainty through the non-linear indices."""
    Q = QData(F, resid=False)
    X = shift_X(F, spec)
    rows = TD.train_rows(F.train)
    X_all, Y_all = shift_rows(F, Q, X, rows)
    block = [("hist" if u < R.N_HIST else k, u // 10) for k, u in rows]
    ids = {b: i for i, b in enumerate(dict.fromkeys(block))}
    bid = np.array([ids[b] for b in block])
    rng = np.random.default_rng(10_000 + seed)
    L = len(TD.TEMP_LEVELS)
    for b in range(n_bag):
        w = rng.exponential(1.0, len(ids))[bid]
        m = SH.Ridge.fit(X_all, Y_all, lam, w=w)
        log(f"  bag {b + 1}/{n_bag}: {len(ids)} blocks, weight cv {w.std() / w.mean():.2f}")
        yield np.sort(m.predict(X[F.fold]).reshape(251, 12, 4, L, F.n_cells), axis=-2).astype(np.float32)


def ebcell_adjust(F: Fold, spec: str, qhat: dict[str, np.ndarray], lam: float, n_bag: int, seed: int,
                  anchor: str = "mid") -> tuple[dict[str, np.ndarray], dict]:
    """`_eb<B>` (NEXT_STEPS_forced_change.md, B): per-cell empirical-Bayes redistribution of the response shrink.
    Noise n_c^2 = across-refit variance of the target's predicted forced change (B block-bootstrap ridge refits,
    `bag_qhat`); signal s_c^2 = mean square of the full-fit change; both vs 2005-2014, over 2015-2100 x month x level,
    per temperature variable. r_c = s^2 / (s^2 + n^2), normalised to cos-lat land mean 1 and clipped to [0.5, 1.5],
    scales each cell's change around the same anchor as `_ampscm` (own 2015-2080 mean). Applied AFTER the global
    kappa, so the mean amplitude stays kappa; only how the shrink is spread across cells changes (noisy cells shrink
    more). Temperature only; precipitation untouched. No held-out data used."""
    q = qhat[F.fold]
    full = q.astype(np.float64)
    raw = shift_qhat(F, spec, None, lam)[0][F.fold].astype(np.float64)             # unadjusted full fit (cached)
    d_raw = raw[R.N_HIST:, :, :3] - raw[AMPSC_BASE, :, :3].mean(0)                  # (86, 12, 3, L, C)
    s2 = (d_raw ** 2).mean((0, 1, 3))                                               # (3, C)
    n2 = np.zeros_like(s2)
    for qb in bag_qhat(F, spec, lam, n_bag, seed):
        qb = qb.astype(np.float64)
        d_b = qb[R.N_HIST:, :, :3] - qb[AMPSC_BASE, :, :3].mean(0)
        n2 += ((d_b - d_raw) ** 2).mean((0, 1, 3)) / n_bag
    del raw, d_raw
    r = s2 / (s2 + n2)
    w = F.w / F.w.sum()
    rt = np.clip(r / (r @ w)[:, None], 0.5, 1.5)                                     # (3, C)
    b = full[R.N_HIST:R.N_HIST + AMPSC_WIN].mean(0) if anchor == "mid" else full[AMPSC_BASE].mean(0)
    out_fut = full[R.N_HIST:].copy()
    for v in range(3):
        out_fut[:, :, v] = b[None, :, v] + rt[v][None, None, None] * (full[R.N_HIST:, :, v] - b[None, :, v])
    out_fut = np.sort(out_fut, axis=-2)
    info = {"n_bag": n_bag, "r_mean": [float(x) for x in r @ w],
            "rt_q05_q50_q95": [np.quantile(rt[v], [0.05, 0.5, 0.95]).round(3).tolist() for v in range(3)],
            "rms_change_per_var": [float(np.sqrt(((out_fut[:, :, v] - full[R.N_HIST:, :, v]) ** 2).mean()))
                                   for v in range(3)]}
    log(f"  ebcell B={n_bag}: mean r tas/tx/tn {np.round(info['r_mean'], 3).tolist()}, "
        f"rescale q05/50/95 {info['rt_q05_q50_q95']}, rms change {np.round(info['rms_change_per_var'], 4).tolist()}")
    out = dict(qhat)
    out[F.fold] = np.concatenate([q[:R.N_HIST], out_fut.astype(q.dtype)])
    return out, info


def rrank_adjust(F: Fold, qhat: dict[str, np.ndarray], k: int, anchor: str = "mid"
                 ) -> tuple[dict[str, np.ndarray], dict]:
    """`_rr<K>` (NEXT_STEPS_forced_change.md, A): reduced-rank spatial truncation of the target's predicted forced change.
    Per temperature variable, the change D = qhat(2015-2100) - anchor (same anchor as `_ampscm`) is reshaped to
    (year x month x level, cell) and projected onto its top-K right singular vectors (spatial patterns; unweighted
    cells, so no cell can be zeroed by a zero weight). Mechanism: the forced signal is a few large-scale patterns,
    per-cell ridge noise is spatially incoherent and spread over the trailing components. Uses only the model's own
    prediction for the target (no truth); temperature only; levels re-sorted afterwards."""
    q = qhat[F.fold]
    full = q.astype(np.float64)
    b = full[R.N_HIST:R.N_HIST + AMPSC_WIN].mean(0) if anchor == "mid" else full[AMPSC_BASE].mean(0)
    out_fut = full[R.N_HIST:].copy()
    kept = []
    for v in range(3):
        D = full[R.N_HIST:, :, v] - b[None, :, v]                                     # (86, 12, L, C)
        shp = D.shape
        D2 = D.reshape(-1, shp[-1])
        ev, V = np.linalg.eigh(D2.T @ D2)                                              # ascending eigenvalues
        Vk = V[:, -k:]
        D2k = (D2 @ Vk) @ Vk.T
        kept.append(float(ev[-k:].sum() / max(ev.sum(), 1e-30)))
        out_fut[:, :, v] = b[None, :, v] + D2k.reshape(shp)
    out_fut = np.sort(out_fut, axis=-2)
    info = {"k": k, "energy_kept_per_var": kept,
            "rms_change_per_var": [float(np.sqrt(((out_fut[:, :, v] - full[R.N_HIST:, :, v]) ** 2).mean()))
                                   for v in range(3)]}
    log(f"  rrank K={k}: energy kept tas/tx/tn {np.round(kept, 5).tolist()}, "
        f"rms change {np.round(info['rms_change_per_var'], 4).tolist()}")
    out = dict(qhat)
    out[F.fold] = np.concatenate([q[:R.N_HIST], out_fut.astype(q.dtype)])
    return out, info


AMP_EDGES = (0.25, 0.5, 1.0, 2.0)   # dGhat bins (K) for the response-amplitude curve


def amp_fit(F: Fold, spec: str, lam: float) -> dict:
    """`_ampdg`: response amplitude kappa_v(dGhat) of the qshift model, fitted on TRAINING rows only.
    Tasks (each refits the ridge at the fold's lambda): hist-late = fit hist 1850-1949 + both training SSPs,
    validate hist 1950-2014 against the 1949 prediction (the low-forcing analogue of a weak scenario); innerA/B =
    fit hist + one training SSP, validate the other against the 2014 prediction. Per var and dGhat bin:
    kappa = sum w (y - r)(p - r) / sum w (p - r)^2 in sd units (y truth quantiles, p prediction, r reference)."""
    Q = QData(F, resid=False)
    X = shift_X(F, spec)
    L = len(TD.TEMP_LEVELS)
    _, Y_all = shift_rows(F, Q, X, TD.train_rows(F.train))
    sd = np.maximum(Y_all.std(axis=0), 1e-3)
    del Y_all
    a = F.train[0]
    h = lambda us: [(a, u) for u in us]  # noqa: E731 - hist rows are shared; key a is a valid alias
    tasks = [("histlate", h(range(100)) + [r for k in F.train for r in ssp_rows(k)], h(range(100, R.N_HIST)), (a, 99))]
    if len(F.train) == 2:   # LOSO folds: unchanged task set and order
        b = F.train[1]
        tasks += [("innerA", h(range(R.N_HIST)) + ssp_rows(a), ssp_rows(b), (a, R.N_HIST - 1)),
                  ("innerB", h(range(R.N_HIST)) + ssp_rows(b), ssp_rows(a), (b, R.N_HIST - 1))]
    else:                   # deployment (3 training SSPs): leave each training SSP out in turn
        for v in F.train:
            fit = [k for k in F.train if k != v]
            tasks.append((f"inner_{v}", h(range(R.N_HIST)) + [r for k in fit for r in ssp_rows(k)], ssp_rows(v),
                          (fit[0], R.N_HIST - 1)))
    nb = len(AMP_EDGES) + 1
    num, den, gsum, cnt = np.zeros((nb, 4)), np.zeros((nb, 4)), np.zeros(nb), np.zeros(nb)
    per_task = {}
    for name, rf, rv, ref in tasks:
        if any(k == F.fold for k, u in rf + rv + [ref] if u >= R.N_HIST):
            raise RuntimeError(f"amp task {name} touches the held-out scenario")
        Xf, Yf = shift_rows(F, Q, X, rf)
        m = SH.Ridge.fit(Xf, Yf, lam)
        del Xf, Yf
        Xv, Yv = shift_rows(F, Q, X, rv)
        p = m.predict(Xv).reshape(len(rv), -1, F.n_cells)
        r = m.predict(X[ref[0]][ref[1]][None]).reshape(1, -1, F.n_cells)
        dg = np.array([F.ghat[k][u] for k, u in rv]) - F.ghat[ref[0]][ref[1]]
        e = ((Yv - r) / sd).reshape(len(rv), 12, 4, L, F.n_cells)
        d = ((p - r) / sd).reshape(len(rv), 12, 4, L, F.n_cells)
        bi = np.digitize(dg, AMP_EDGES)
        tn, td = np.zeros(4), np.zeros(4)
        for t in range(len(rv)):
            nu = np.einsum("mvlc,c->v", e[t] * d[t], F.w)
            de = np.einsum("mvlc,c->v", d[t] * d[t], F.w)
            num[bi[t]] += nu
            den[bi[t]] += de
            gsum[bi[t]] += dg[t]
            cnt[bi[t]] += 1
            tn += nu
            td += de
        per_task[name] = {"kappa": (tn / td).round(4).tolist(), "dg_range": [float(dg.min()), float(dg.max())]}
        log(f"  amp {name}: kappa per var {per_task[name]['kappa']} dGhat {dg.min():+.2f}..{dg.max():+.2f} K")
        del Xv, Yv, p, e, d
    ok = cnt > 0
    kappa = num[ok] / den[ok]
    centers = gsum[ok] / cnt[ok]
    return {"centers": centers.tolist(), "kappa": kappa.tolist(), "n_rows": cnt[ok].tolist(), "per_task": per_task,
            "edges": list(AMP_EDGES)}


def amp_adjust(F: Fold, spec: str, qhat: dict[str, np.ndarray], lam: float,
               temp_only: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    """Apply kappa_v(dGhat) (linear in dGhat between bin centres, flat outside, clipped to [0, 2]) to the held-out
    key's 2015-2100 quantiles: q' = r + kappa (q - r), r = the 2014 prediction. Donor quantiles are unchanged."""
    root = Path("outputs/smoke_runs/shift/models") if F.smoke else Path("outputs/tformer/shift/models")
    phase = "" if F.cache.name == "cache" else f"_{F.cache.name}"
    path = root / f"amp_q_{spec}{GMT_TAG}{TD.QLEVEL_TAG}_lam{lam:g}_{F.fold}_n{F.n_cells}{phase}.json"
    if path.exists():
        info = json.loads(path.read_text())
    else:
        info = amp_fit(F, spec, lam)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=1))
    c, kap = np.array(info["centers"]), np.clip(np.array(info["kappa"]), 0.0, 2.0)
    if temp_only:   # `_ampdgT` (v2): precipitation keeps kappa = 1 (v1's pr shrink cost R95p/SDII/R10mm on SSP3-7.0)
        kap[:, 3] = 1.0
    q = qhat[F.fold]
    r = q[R.N_HIST - 1][None]
    dg = F.ghat[F.fold][R.N_HIST:] - F.ghat[F.fold][R.N_HIST - 1]
    kt = np.stack([np.interp(dg, c, kap[:, v]) for v in range(4)], 1)              # (86, 4)
    adj = r + kt[:, None, :, None, None].astype(q.dtype) * (q[R.N_HIST:] - r)
    out = dict(qhat)
    out[F.fold] = np.concatenate([q[:R.N_HIST], np.sort(adj, axis=-2)])
    log(f"  amp: kappa(dGhat) centres {np.round(c, 2).tolist()} kappa tas/tx/tn/pr "
        f"{np.round(kap, 3).tolist()}; held-out dGhat {dg.min():+.2f}..{dg.max():+.2f} K, mean kappa "
        f"{kt.mean(0).round(3).tolist()}")
    return out, {**info, "applied_mean_kappa": kt.mean(0).tolist(), "cache": str(path)}


AMPSC_BASE = slice(R.N_HIST - 10, R.N_HIST)     # 2005-2014: baseline the change is scaled from
AMPSC_LATE = slice(R.N_HIST + 46, R.N_HIST + 66)  # 2061-2080: forcing level of a scenario (mean dGhat vs baseline)
AMPSC_WIN = 66                                    # 2015-2080: estimation window (keeps the 21-y smoother off the 2100 edge)


def _var_mean(q: np.ndarray, n_cells: int) -> np.ndarray:
    """(T, E, C) quantiles -> (T, 4, C) mean over months and levels per variable."""
    return q.reshape(q.shape[0], 12, 4, -1, n_cells).mean(axis=(1, 3))


def _mon_mean(q: np.ndarray, n_cells: int) -> np.ndarray:
    """(T, E, C) or (T, 12, 4, L, C) quantiles -> (T, 12, 4, C) mean over levels."""
    return q.reshape(q.shape[0], 12, 4, -1, n_cells).mean(axis=3)


def season_bins(ybm: np.ndarray) -> np.ndarray:
    """ybm (12, 4, C) base-period monthly means -> (12, C) local season bin per month and cell: months ranked by
    the cell's own tas climatology, 0 = warmest 3, 1 = next 3, 2 = next 3, 3 = coldest 3."""
    rank = np.argsort(np.argsort(-ybm[:, 0], axis=0), axis=0)                       # 0 = warmest month
    return rank // 3


def _lvl_mean(q: np.ndarray, n_cells: int) -> np.ndarray:
    """(T, E, C) or (T, 12, 4, L, C) quantiles -> (T, 4, L, C) mean over months."""
    return q.reshape(q.shape[0], 12, 4, -1, n_cells).mean(axis=1)


def ampsc_fit(F: Fold, spec: str, lam: float) -> dict:
    """`_ampsc`: scenario-level response amplitude kappa_v(s), s = a scenario's 2061-2080 mean dGhat over 2005-2014,
    from TRAINING-ONLY tasks: for each training SSP v, fit the qshift ridge on hist + the other training SSP(s) and
    validate on v. kappa_v = sum_t,c w (y21 - yb)(p - pb) / sum w (p - pb)^2 over 2015-2080 on the per-variable
    month/level mean, y21 = 21-y smoothed truth, yb/pb = 2005-2014 means of truth/prediction (hist is shared)."""
    Q = QData(F, resid=False)
    X = shift_X(F, spec)
    a = F.train[0]
    hist = [(a, u) for u in range(R.N_HIST)]
    w = F.w / F.w.sum()
    hb = np.stack([Q.raw(a, u) for u in range(R.N_HIST)])[AMPSC_BASE]
    yb = _var_mean(hb, F.n_cells).mean(0)                                           # (4, C)
    ybl = _lvl_mean(hb, F.n_cells).mean(0)                                          # (4, L, C)
    ybm = _mon_mean(hb, F.n_cells).mean(0)                                          # (12, 4, C)
    sbin = season_bins(ybm)                                                         # (12, C) 0 = warmest 3 months
    del hb
    tasks = []
    for v in F.train:
        fit = [k for k in F.train if k != v]
        if F.fold in fit + [v]:
            raise RuntimeError("ampsc task touches the held-out scenario")
        Xf, Yf = shift_rows(F, Q, X, hist + [r for k in fit for r in ssp_rows(k)])
        m = SH.Ridge.fit(Xf, Yf, lam)
        del Xf, Yf
        praw = m.predict(X[v])
        p = _var_mean(praw, F.n_cells)                                              # (251, 4, C)
        pl = _lvl_mean(praw, F.n_cells)                                             # (251, 4, L, C)
        pm = _mon_mean(praw, F.n_cells)                                             # (251, 12, 4, C)
        del praw
        ser = np.stack([Q.raw(v, u) for u in range(TD.N_ALL)])
        sm = smooth_years(ser, 21)
        y21 = _var_mean(sm, F.n_cells)[R.N_HIST:R.N_HIST + AMPSC_WIN]
        y21l = _lvl_mean(sm, F.n_cells)[R.N_HIST:R.N_HIST + AMPSC_WIN]           # (W, 4, L, C)
        y21m = _mon_mean(sm, F.n_cells)[R.N_HIST:R.N_HIST + AMPSC_WIN]           # (W, 12, 4, C)
        del ser, sm
        dp = p[R.N_HIST:R.N_HIST + AMPSC_WIN] - p[AMPSC_BASE].mean(0)
        dy = y21 - yb
        kap = (np.einsum("tvc,tvc,c->v", dy, dp, w) / np.einsum("tvc,tvc,c->v", dp, dp, w)).tolist()
        s = float(F.ghat[v][AMPSC_LATE].mean() - F.ghat[v][AMPSC_BASE].mean())
        # per-AR6-region sufficient statistics (same estimator restricted to the region's cells) for `_ampscr`
        regs = np.unique(F.region)
        num = np.einsum("tvc,tvc,c->vc", dy, dp, w)
        den = np.einsum("tvc,tvc,c->vc", dp, dp, w)
        rnum = np.stack([num[:, F.region == r].sum(1) for r in regs], 1)          # (4, R)
        rden = np.stack([den[:, F.region == r].sum(1) for r in regs], 1)
        # per-quantile-level sufficient statistics for `_ampscmq` (same estimator, months averaged)
        dpl = pl[R.N_HIST:R.N_HIST + AMPSC_WIN] - pl[AMPSC_BASE].mean(0)
        dyl = y21l - ybl
        lnum = np.einsum("tvlc,tvlc,c->vl", dyl, dpl, w)
        lden = np.einsum("tvlc,tvlc,c->vl", dpl, dpl, w)
        # per-calendar-month sufficient statistics for `_ampscmm` (same estimator, levels averaged)
        dpm = pm[R.N_HIST:R.N_HIST + AMPSC_WIN] - pm[AMPSC_BASE].mean(0)
        dym = y21m - ybm
        mnum = np.einsum("tmvc,tmvc,c->vm", dym, dpm, w)
        mden = np.einsum("tmvc,tmvc,c->vm", dpm, dpm, w)
        # local-season sufficient statistics for `_ampscmse` (months binned per cell by its own climatology)
        oh = (sbin[None] == np.arange(4)[:, None, None]).astype(np.float64)        # (4, 12, C)
        snum = np.einsum("tmvc,tmvc,c,smc->vs", dym, dpm, w, oh)
        sden = np.einsum("tmvc,tmvc,c,smc->vs", dpm, dpm, w, oh)
        del pm, dpm, dym, y21m
        # per-year sufficient statistics (cells summed) for `_ampscmt`
        tnum = np.einsum("tvc,tvc,c->tv", dy, dp, w)
        tden = np.einsum("tvc,tvc,c->tv", dp, dp, w)
        tasks.append({"val": v, "fit": fit, "level": s, "kappa": [round(x, 4) for x in kap],
                      "regions": regs.tolist(), "rnum": rnum.tolist(), "rden": rden.tolist(),
                      "lnum": lnum.tolist(), "lden": lden.tolist(),
                      "tnum": tnum.tolist(), "tden": tden.tolist(),
                      "mnum": mnum.tolist(), "mden": mden.tolist(),
                      "snum": snum.tolist(), "sden": sden.tolist(),
                      # per-cell sufficient statistics (temperature vars) for `_ampscmc<M>`
                      "cnum": np.round(num[:3], 6).tolist(), "cden": np.round(den[:3], 6).tolist()})
        del pl, dpl, dyl, y21l
        log(f"  ampsc fit {'+'.join(fit)} -> {v}: level {s:.3f} K, kappa tas/tx/tn/pr {np.round(kap, 3).tolist()}")
        del m, p
    return {"tasks": tasks}


def ampsc_adjust(F: Fold, spec: str, qhat: dict[str, np.ndarray], lam: float,
                 anchor: str = "base", region: bool | str = False,
                 extrap: bool = False, with_pr: bool = False,
                 per_level: bool = False, per_time: bool = False,
                 per_month: bool = False, per_season: bool = False,
                 index: str = "level", deviation: bool = False, cell_m: float = 0.0) -> tuple[dict[str, np.ndarray], dict]:
    """Apply kappa_v(s_target) (linear in s between task levels, flat outside, clipped to [0.5, 1.5]) to the target's
    2015-2100 TEMPERATURE quantiles: q' = b + kappa (q - b), b = the target's 2005-2014 mean prediction (per month,
    level, cell). anchor='mid' (`_ampscm`, v2): b = the target's own 2015-2080 mean prediction, i.e. only the slope
    around the scenario's mean level is scaled (matches the estimator, which removes means). Precipitation and donor
    quantiles are unchanged."""
    root = Path("outputs/smoke_runs/shift/models") if F.smoke else Path("outputs/tformer/shift/models")
    phase = "" if F.cache.name == "cache" else f"_{F.cache.name}"
    path = root / f"ampsc_q_{spec}{GMT_TAG}{TD.QLEVEL_TAG}_lam{lam:g}_{F.fold}_n{F.n_cells}{phase}.json"
    info = json.loads(path.read_text()) if path.exists() else None
    if info is None or (region and "rnum" not in info["tasks"][0]) or (per_level and "lnum" not in info["tasks"][0]) \
            or (per_time and "tnum" not in info["tasks"][0]) or (per_month and "mnum" not in info["tasks"][0]) \
            or (per_season and "snum" not in info["tasks"][0]) or (cell_m and "cnum" not in info["tasks"][0]):
        info = ampsc_fit(F, spec, lam)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=1))
    if index == "rate":
        # `_ampscmR`: index kappa by the scenario's late-century warming RATE (K/decade, linear fit of Ghat over
        # 2061-2100) instead of its level; tasks' rates from this fold's own Ghat of each validation scenario
        def desc(k: str) -> float:
            return float(np.polyfit(np.arange(40), F.ghat[k][R.N_HIST + 46:R.N_HIST + 86], 1)[0] * 10)
        t = sorted(info["tasks"], key=lambda d: desc(d["val"]))
        lv = np.array([desc(d["val"]) for d in t])
        s = desc(F.fold)
    else:
        t = sorted(info["tasks"], key=lambda d: d["level"])
        lv = np.array([d["level"] for d in t])
        s = float(F.ghat[F.fold][AMPSC_LATE].mean() - F.ghat[F.fold][AMPSC_BASE].mean())
    kp = np.array([d["kappa"] for d in t])                                          # (n_tasks, 4)
    nv = 4 if with_pr else 3    # `_ampscmp`: also scale precipitation (log1p quantile space, same estimator)
    if extrap and len(lv) >= 2:
        # `_ampscmx`: outside the task range, extend the line through the two nearest tasks instead of holding flat
        def _lin(v: int) -> float:
            if lv[0] <= s <= lv[-1]:
                return float(np.interp(s, lv, kp[:, v]))
            i0, i1 = (0, 1) if s < lv[0] else (-2, -1)
            return float(kp[i0, v] + (s - lv[i0]) * (kp[i1, v] - kp[i0, v]) / (lv[i1] - lv[i0]))
        kap = np.clip([_lin(v) for v in range(nv)], 0.5, 1.5)
    else:
        kap = np.clip([np.interp(s, lv, kp[:, v]) for v in range(nv)], 0.5, 1.5)
    kcell = [float(k) for k in kap]          # scalar per variable; per-cell arrays only for `_ampscmr`
    reg_info = None
    if region:
        # `_ampscr`: per-region kappa per task, shrunk to that task's global kappa with prior weight m = the median
        # regional denominator (one typical region's worth of evidence; fixed a priori, not tuned), then
        # interpolated in s like the global kappa and clipped to [0.5, 1.5].
        regs = np.array(t[0]["regions"])
        kr = []
        for d in t:
            rn, rd = np.array(d["rnum"])[:3], np.array(d["rden"])[:3]              # (3, R)
            m = np.median(rd, axis=1, keepdims=True)
            kr.append((rn + m * np.array(d["kappa"])[:3, None]) / (rd + m))
        kr = np.array(kr)                                                           # (n_tasks, 3, R)
        if region == "mean":
            # v2 `_ampscmr2`: the regional DEVIATION from each task's global kappa, averaged over tasks (keeps only the
            # pattern common to all tasks), added to the level-interpolated global kappa
            dev = (kr - kp[:, :3, None]).mean(0)                                    # (3, R)
            kreg = np.clip(kap[:, None] + dev, 0.5, 1.5)
        else:
            kreg = np.clip(np.stack([[np.interp(s, lv, kr[:, v, j]) for j in range(len(regs))] for v in range(3)]), 0.5, 1.5)
        if qhat[F.fold].shape[-1] != F.n_cells:
            raise NotImplementedError("ampscr: regional kappa needs qhat on the fold's own cells (not band-wise submit)")
        col = np.searchsorted(regs, F.region)
        if not np.array_equal(regs[col], F.region):
            raise RuntimeError("ampscr: cell region missing from the fitted region list")
        kcell = kreg[:, col]
        reg_info = {"kappa_region_q10_50_90": np.round(np.quantile(kreg, [0.1, 0.5, 0.9], axis=1), 3).tolist()}
    cell_info = None
    if cell_m:
        # `_ampscmc<M>` (NEXT_STEPS_forced_change.md B v2): per-CELL kappa from the cross-scenario training-only tasks
        # (the error kappa actually corrects; the bootstrap `_eb` saw ~5 % of it). Same construction as `_ampscmr2`
        # at cell resolution: each task's cell kappa shrunk to its global kappa with prior weight M x the median cell
        # denominator (fixed a priori), task-mean deviation added to the level-interpolated global kappa.
        if region or per_level or per_time or per_month or per_season:
            raise NotImplementedError("ampscmc: per-cell kappa cannot be combined with other kappa splits")
        if qhat[F.fold].shape[-1] != F.n_cells:
            raise NotImplementedError("ampscmc: needs qhat on the fold's own cells (not band-wise submit)")
        dev = []
        for d in t:
            cn, cd = np.array(d["cnum"]), np.array(d["cden"])                       # (3, C)
            m = cell_m * np.median(cd, axis=1, keepdims=True)
            dev.append((cn + m * np.array(d["kappa"])[:3, None]) / (cd + m) - np.array(d["kappa"])[:3, None])
        kc = np.clip(np.asarray(kap)[:3, None] + np.mean(dev, axis=0), 0.5, 1.5)    # (3, C)
        kcell = [kc[v] for v in range(3)] + ([float(kap[3])] if nv == 4 else [])
        cell_info = {"M": cell_m, "kappa_cell_q10_50_90": np.round(np.quantile(kc, [0.1, 0.5, 0.9], axis=1), 3).tolist()}
        log(f"  ampscmc M={cell_m:g}: cell kappa q10/50/90 per var {cell_info['kappa_cell_q10_50_90']}")
    lvl_info = None
    if per_level:
        # `_ampscmq`: kappa per quantile level, the task's level kappa shrunk to its global kappa with prior weight =
        # the median level denominator (fixed a priori), then the level DEVIATION (task-mean) is added to the global
        # kappa applied above (same construction as `_ampscmr2`, over levels instead of regions)
        if region:
            raise NotImplementedError("ampscmq: per-level and regional kappa together are not supported")
        dev = []
        for d in t:
            ln, ld = np.array(d["lnum"])[:3], np.array(d["lden"])[:3]               # (3, L)
            m = np.median(ld, axis=1, keepdims=True)
            dev.append((ln + m * np.array(d["kappa"])[:3, None]) / (ld + m) - np.array(d["kappa"])[:3, None])
        dev = np.mean(dev, axis=0)                                                  # (3, L)
        klev = np.clip(np.asarray(kap)[:3, None] + dev, 0.5, 1.5)
        kcell = [klev[v][:, None] for v in range(3)] + ([float(kap[3])] if nv == 4 else [])   # (L, 1) per temp var
        lvl_info = {"kappa_level": np.round(klev, 3).tolist()}
    mon_info = None
    if per_month:
        # `_ampscmm`: kappa per calendar month, the task's month kappa shrunk to its global kappa with prior weight =
        # the median month denominator (fixed a priori); task-mean month DEVIATION added to the global kappa
        # (same construction as `_ampscmq`, over months instead of quantile levels)
        if region or per_level or per_time:
            raise NotImplementedError("ampscmm: per-month kappa cannot be combined with region/level/time kappa")
        dev = []
        for d in t:
            mn, md = np.array(d["mnum"])[:3], np.array(d["mden"])[:3]               # (3, 12)
            m = np.median(md, axis=1, keepdims=True)
            dev.append((mn + m * np.array(d["kappa"])[:3, None]) / (md + m) - np.array(d["kappa"])[:3, None])
        kmon = np.clip(np.asarray(kap)[:3, None] + np.mean(dev, axis=0), 0.5, 1.5)  # (3, 12)
        kcell = [kmon[v][:, None, None] for v in range(3)] + ([float(kap[3])] if nv == 4 else [])  # (12,1,1): months axis
        mon_info = {"kappa_month": np.round(kmon, 3).tolist()}
    sea_info = None
    if per_season:
        # `_ampscmse`: kappa per LOCAL season (months ranked per cell by its own 2005-2014 tas climatology, 4 bins of
        # 3), task-mean bin deviation from the task kappa (shrunk, prior = median bin denominator) added to the global
        # kappa; mapped back to (month, cell)
        if region or per_level or per_time or per_month:
            raise NotImplementedError("ampscmse: local-season kappa cannot be combined with other kappa splits")
        if qhat[F.fold].shape[-1] != F.n_cells:
            raise NotImplementedError("ampscmse: needs qhat on the fold's own cells (not band-wise submit)")
        dev = []
        for d in t:
            sn, sd_ = np.array(d["snum"])[:3], np.array(d["sden"])[:3]              # (3, 4)
            m = np.median(sd_, axis=1, keepdims=True)
            dev.append((sn + m * np.array(d["kappa"])[:3, None]) / (sd_ + m) - np.array(d["kappa"])[:3, None])
        ksea = np.clip(np.asarray(kap)[:3, None] + np.mean(dev, axis=0), 0.5, 1.5)  # (3, 4)
        hb_q = qhat[F.fold][AMPSC_BASE].mean(0).reshape(12, 4, -1, F.n_cells).mean(axis=2)   # (12, 4, C) model base
        sb = season_bins(hb_q)                                                      # (12, C)
        kcell = [ksea[v][sb][:, None, :] for v in range(3)] + ([float(kap[3])] if nv == 4 else [])  # (12, 1, C)
        sea_info = {"kappa_season_warm_to_cold": np.round(ksea, 3).tolist()}
    time_info = None
    kyear = None
    if per_time:
        # `_ampscmt`: kappa estimated separately on the early (2015-2047) and late (2048-2080) halves of each task's
        # window, each half shrunk to the task's global kappa with prior weight = the task's mean half denominator
        # (fixed a priori); the task-mean half DEVIATIONS are added to the global kappa and interpolated linearly in
        # time between the half midpoints (2031, 2064), held flat outside; clipped to [0.5, 1.5]
        if region or per_level:
            raise NotImplementedError("ampscmt: per-time kappa cannot be combined with regional or per-level kappa")
        h = AMPSC_WIN // 2
        dev_e, dev_l = [], []
        for d in t:
            tn, td, kg = np.array(d["tnum"])[:, :3], np.array(d["tden"])[:, :3], np.array(d["kappa"])[:3]
            ne, de, nl, dl = tn[:h].sum(0), td[:h].sum(0), tn[h:].sum(0), td[h:].sum(0)
            m = 0.5 * (de + dl)
            dev_e.append((ne + m * kg) / (de + m) - kg)
            dev_l.append((nl + m * kg) / (dl + m) - kg)
        dev_e, dev_l = np.mean(dev_e, 0), np.mean(dev_l, 0)                         # (3,)
        yrs = np.arange(qhat[F.fold].shape[0] - R.N_HIST)                          # 0 = 2015
        frac = np.clip((yrs - (h / 2)) / h, 0.0, 1.0)                               # 0 at 2031 (and before), 1 at 2064+
        kyear = np.clip(np.asarray(kap)[None, :3] + dev_e[None] + frac[:, None] * (dev_l - dev_e)[None], 0.5, 1.5)  # (T, 3)
        time_info = {"dev_early": np.round(dev_e, 4).tolist(), "dev_late": np.round(dev_l, 4).tolist(),
                     "kappa_2015_2064_2100": np.round(kyear[[0, int(1.5 * h), -1]], 3).tolist()}
    q = qhat[F.fold]
    b = q[AMPSC_BASE].mean(0) if anchor == "base" else q[R.N_HIST:R.N_HIST + AMPSC_WIN].mean(0)
    fut = q[R.N_HIST:].copy()
    dev_onehot = None
    if deviation:
        # `_ampscmd`: keep each AR6 region's cos-lat mean change at full amplitude and apply kappa only to the
        # within-region deviation of the change: q' = b + D_r + kappa (q - b - D_r). Motivation (2026-12-06 analysis,
        # experiments/tformer/analysis/lambda_position.py): without the shrink, the ssp370 fold's land-mean position
        # between ssp126 and ssp585 matches truth; the scalar shrink pulls it toward ssp126 yet scores better.
        if region or per_level or per_time or per_month or per_season:
            raise NotImplementedError("ampscmd: deviation-only kappa cannot be combined with other kappa splits")
        if q.shape[-1] != F.n_cells:
            raise NotImplementedError("ampscmd: needs qhat on the fold's own cells (region means; not band-wise submit)")
        regs, col = np.unique(F.region, return_inverse=True)
        w = np.cos(np.deg2rad(F.lat.astype(np.float64)))
        oh = np.zeros((F.n_cells, len(regs)))
        oh[np.arange(F.n_cells), col] = w
        dev_onehot = (oh / oh.sum(0, keepdims=True), col)
    for v in range(nv):
        if dev_onehot is not None and v < 3:
            d = fut[:, :, v] - b[:, v]                                              # (T, 12, L, C)
            flat = d.reshape(-1, F.n_cells)
            dreg = (flat @ dev_onehot[0])[:, dev_onehot[1]].reshape(d.shape).astype(d.dtype)
            if deviation == "sq":
                # `_ampscmD` (v3, 2026-12-06): reverse of `_ampscmd` — kappa on the regional-mean change (where v1/v2
                # showed the gain lives) and kappa**2 on the within-region deviation (noisier, damped harder; the
                # exponent is fixed a priori, not tuned)
                fut[:, :, v] = b[:, v] + kcell[v] * dreg + kcell[v] ** 2 * (d - dreg)
            else:
                fut[:, :, v] = b[:, v] + dreg + kcell[v] * (d - dreg)
            continue
        if kyear is not None and v < 3:
            kv = kyear[:, v].reshape((-1,) + (1,) * (fut[:, :, v].ndim - 1))        # broadcast over months/levels/cells
            fut[:, :, v] = b[:, v] + kv * (fut[:, :, v] - b[:, v])
            continue
        fut[:, :, v] = b[:, v] + kcell[v] * (fut[:, :, v] - b[:, v])
    if with_pr:
        fut[:, :, 3] = np.maximum(fut[:, :, 3], 0.0)   # log1p(mm/day) >= 0
    out = dict(qhat)
    out[F.fold] = np.concatenate([q[:R.N_HIST], np.sort(fut, axis=-2)])
    log(f"  ampsc ({index}{', within-region deviation only' if deviation else ''}): target {s:.3f}, tasks {np.round(lv, 3).tolist()}, kappa tas/tx/tn {np.round(kap, 3).tolist()}"
        + (f"; regional q10/50/90 {reg_info['kappa_region_q10_50_90']}" if reg_info else "")
        + (f"; per-level {lvl_info['kappa_level']}" if lvl_info else "")
        + (f"; per-time {time_info}" if time_info else "")
        + (f"; per-month {mon_info['kappa_month']}" if mon_info else "")
        + (f"; local-season {sea_info['kappa_season_warm_to_cold']}" if sea_info else ""))
    slim = {**info, "tasks": [{k: d[k] for k in ("val", "fit", "level", "kappa")} for d in info["tasks"]]}
    return out, {**slim, "target_level": s, "applied_kappa": kap.tolist(), "region": reg_info, "level_kappa": lvl_info, "time_kappa": time_info, "month_kappa": mon_info, "season_kappa": sea_info, "cell_kappa": cell_info, "cache": str(path)}


def cmd_eval(args, F: Fold, out: Path, P: dict) -> None:
    shift_info = None
    if args.oracle or args.shift:
        ck, model = None, None
        hp = DEFAULTS["qdm"]
    else:
        ck = torch.load(out / "model.pt", map_location=F.device, weights_only=False)
        hp = ck["hp"]
        kw = F.model_kwargs(args.variant, hp)
    thr, truth = load_truth_thr(F)
    n_real = 3 if args.smoke else (args.n_real or hp["n_real"])
    acc = {k: np.zeros((86, F.n_cells)) for k in INDEX_ORDER}
    t0 = time.time()
    bags = None
    if args.family == "qdm":
        if args.oracle:
            qhat = oracle_qhat(F, args.oracle, P["gmt_raw"])
        elif args.shift:
            qhat, shift_info = shift_qhat(F, args.shift, args.iw, args.shift_lam)
            if args.amp:
                qhat, amp_info = amp_adjust(F, args.shift, qhat, shift_info["lam"], temp_only=args.amp_vars == "temp")
                shift_info = {**shift_info, "amp": amp_info}
            if args.ampsc:
                qhat, ampsc_info = ampsc_adjust(F, args.shift, qhat, shift_info["lam"], anchor=args.ampsc_anchor,
                                                       region=args.ampsc_region,
                                                       extrap=args.ampsc_extrap, with_pr=args.ampsc_pr,
                                                       per_level=args.ampsc_level, per_time=args.ampsc_time,
                                                       per_month=args.ampsc_month, per_season=args.ampsc_season,
                                                       index=args.ampsc_index, deviation=args.ampsc_dev,
                                                       cell_m=args.ampsc_cell)
                shift_info = {**shift_info, "ampsc": ampsc_info}
            if args.ampsc_eb:
                qhat, eb_info = ebcell_adjust(F, args.shift, qhat, shift_info["lam"], args.ampsc_eb, args.seed,
                                              anchor=args.ampsc_anchor)
                shift_info = {**shift_info, "ebcell": eb_info}
            if args.rrank:
                qhat, rr_info = rrank_adjust(F, qhat, args.rrank, anchor=args.ampsc_anchor)
                shift_info = {**shift_info, "rrank": rr_info}
            if args.qsmooth:
                qhat, qs_info = qsmooth_qhat(F, qhat, args.qsmooth, args.qsmooth_vars)
                shift_info = {**shift_info, "qsmooth": qs_info}
            if args.spsmooth:
                qhat, sp_info = spsmooth_qhat(F, qhat, args.spsmooth, args.spsmooth_vars)
                shift_info = {**shift_info, "spsmooth": sp_info}
            if args.bag:
                bags = []
                for qb in bag_qhat(F, args.shift, shift_info["lam"], args.bag, args.seed):
                    qd_b = {**qhat, F.fold: qb}
                    if args.ampsc:   # same kappa (cached) applied to each refit's target
                        qd_b, _ = ampsc_adjust(F, args.shift, qd_b, shift_info["lam"], anchor=args.ampsc_anchor,
                                               region=args.ampsc_region, extrap=args.ampsc_extrap,
                                               with_pr=args.ampsc_pr, index=args.ampsc_index,
                                               deviation=args.ampsc_dev)
                    bags.append(np.ascontiguousarray(qd_b[F.fold][R.N_HIST:]))   # 2015-2100 only
                spread = float(np.sqrt(np.mean([((b - qhat[F.fold][R.N_HIST:]) ** 2).mean() for b in bags])))
                log(f"  bag: {args.bag} refits, rms deviation from the full-data fit {spread:.4f} (model units)")
                shift_info = {**shift_info, "bag": {"n": args.bag, "rms_spread": spread}}
        else:
            model = QuantileModel(len(TD.TEMP_LEVELS), **kw).to(F.device)
            model.load_state_dict(ck["state"])
            model.eval()
            qnorm = TD.QNorm(ck["qnorm"]["base"], ck["qnorm"]["scale"])
            lin = ck.get("lin")
            qhat = {F.train[0]: predict_q(model, F, qnorm, F.train[0], range(251), lin),
                    F.train[1]: predict_q(model, F, qnorm, F.train[1], range(R.N_HIST, 251), lin),
                    F.fold: predict_q(model, F, qnorm, F.fold, range(R.N_HIST, 251), lin)}
            qhat[F.train[1]][:R.N_HIST] = qhat[F.train[0]][:R.N_HIST]  # shared historical rows
        log(f"  qhat ready ({time.time() - t0:.0f}s)")
        lite_ctx, _ = R.fold_context(P, F.fold, F.train, TAUS)
        pool = S.build_pool(lite_ctx, P["so2"])
        cfg = dict(PANGOLIN, n=n_real)
        if args.kernel_h is not None:
            cfg["h"] = args.kernel_h
        if args.pr_kernel_h is not None:
            cfg["pr_h"] = args.pr_kernel_h   # field-level split: precipitation from its own (wider) donor draws
        draws_pr = None
        if args.draws == "histbase":
            # leader hint (forum 748292): fixed historical base sequences 1961-2014, uniform
            p = ((~pool.ssp) & (pool.cal_year >= 1961) & (pool.cal_year <= 2014)).astype(np.float64)
            draws, info = S.draw(np.tile(p / p.sum(), (86, 1)), n_real, args.seed), {}
        else:
            tilt, tilt_info = None, None
            if args.iwdraw is not None:
                rows = list(zip(pool.key, pool.u.tolist()))
                tilt, tilt_info = iw_weights(F, rows, F.fold, args.iwdraw)
                log(f"  draw tilt: alpha {args.iwdraw}, AUC {tilt_info['auc']:.3f}, ESS {tilt_info['ess']:.0f}/{len(rows)}")
            draws, draws_pr, info = FL.arm_draws(cfg, lite_ctx, pool, P, {"truth": truth}, args.seed, tilt=tilt)
            if tilt_info:
                info["iwdraw"] = tilt_info
        if args.ic_share:
            # shared early years: every scenario branches from the same end-2014 state, so for 2015-2019 the held-out
            # run's weather correlates with the training SSPs' same calendar years (residual corr SU/TR ~ +0.4).
            # A share p of each early target year's draws is replaced by a training SSP's SAME calendar year.
            draws = np.array([np.asarray(r).copy() for r in draws])
            irng = np.random.default_rng(args.seed + 4242)
            ssp_keys = sorted({pool.key[i] for i in range(len(pool.key)) if pool.ssp[i]})
            idx_of = {(pool.key[i], int(pool.u[i])): i for i in range(len(pool.key))}
            n_rep = 0
            for t in range(IC_YEARS):
                hit = irng.random(len(draws)) < args.ic_share
                pick = irng.integers(0, len(ssp_keys), len(draws))
                for r in np.flatnonzero(hit):
                    draws[r, t] = idx_of[(ssp_keys[pick[r]], R.N_HIST + t)]
                n_rep += int(hit.sum())
            log(f"  ic-share {args.ic_share}: {n_rep} early (2015-{2014 + IC_YEARS}) draws set to same-year {ssp_keys} donors")
        n = F.n_cells
        G = GData(F)
        keys_r, us_r = [[pool.key[i] for i in row] for row in draws], [pool.u[row] for row in draws]
        keys_pr = us_pr = None
        if draws_pr is not None:
            keys_pr, us_pr = [[pool.key[i] for i in row] for row in draws_pr], [pool.u[row] for row in draws_pr]
        if args.oracle_donors:
            # ANALYSIS ONLY: donors = the held-out run's own years, displaced by gap..2*gap years (right climate,
            # no same-year weather) -> ceiling for any day generator under the same monthly quantiles
            gap = int(args.oracle_donors[len("near"):])
            orng = np.random.default_rng(args.seed + 991)
            t = np.arange(86)
            keys_r, us_r = [], []
            for _ in draws:
                off = orng.integers(gap, 2 * gap + 1, 86) * orng.choice([-1, 1], 86)
                tp = np.where((t + off < 0) | (t + off > 85), t - off, t + off)
                keys_r.append([F.fold] * 86)
                us_r.append(R.N_HIST + tp)
        render = set(args.render.split(",")) if args.render else set()
        wetf = None
        if "wet" in render:
            if not args.shift:
                raise ValueError("--render wet needs --shift (the wet-day model uses the shift predictors)")
            wetf, wet_info = wet_qhat(F, G, args.shift)
        mkv = None
        if render & {"mkv", "mkvd", "mkve", "mkva"}:
            occ = OG.OccFit(n)
            for k in F.train:   # historical once (train[0]'s rows), then each training SSP's future rows
                for u in (range(251) if k == F.train[0] else range(R.N_HIST, 251)):
                    a = G.hist["pr"][u] if u < R.N_HIST else G.ssp[k]["pr"][u - R.N_HIST]
                    occ.add_year(np.asarray(a), float(F.ghat[k][u]))
            p01, p11 = occ.predict(F.ghat[F.fold][R.N_HIST:])
            _, b = occ.coef()
            mkv = {"delta": "mkvd" in render, "edge": bool(render & {"mkve", "mkva"}), "add_only": "mkva" in render, "p01": p01, "p11": p11, "b": b,
                   "f": (p01 / np.maximum(1.0 - p11 + p01, 1e-6)).astype(np.float32),   # stationary wet fraction
                   "g_tgt": F.ghat[F.fold][R.N_HIST:].astype(np.float32)}
            log(f"  mkv{'d' if mkv['delta'] else ''}: fitted on {occ.n_years} training years; target p01 {p01.mean():.4f} "
                f"p11 {p11.mean():.4f} (2015 {p01[0].mean():.4f}/{p11[0].mean():.4f}, 2100 {p01[-1].mean():.4f}/"
                f"{p11[-1].mean():.4f}); slope per K p01 {b[0].mean():+.4f} p11 {b[1].mean():+.4f}")
        center = None
        if args.center:
            # donor-pool centering (arsen v7 `center`): the drawn donors' mean anomaly vs their own forced state
            # (actual minus fitted monthly quantiles, averaged over realizations per target year) is a finite-pool
            # artefact that QDM keeps; subtract a share c of it from the target quantiles.
            Qd = QData(F, resid=False)
            center = np.zeros((86,) + qhat[F.fold].shape[1:], dtype=np.float32)
            for kr, ur in zip(keys_r, us_r):
                for t, (k, u) in enumerate(zip(kr, ur)):
                    center[t] += Qd.raw(k, u) - qhat[k][u]
            center *= args.center / len(keys_r)
            log(f"  center {args.center}: mean |pool anomaly| temp {np.abs(center[:, :, :3]).mean() / args.center:.3f} "
                f"pr {np.abs(center[:, :, 3]).mean() / args.center:.3f} (model space)")
            del Qd
        qbc = None
        if args.qbc:
            ds = [np.load(f) for f in args.qbc.split(",")]
            for d in ds:
                if len(d["cols"]) != n or not np.array_equal(d["cols"], np.arange(n)):
                    raise ValueError("qbc delta must cover every cell of this run (collect with --cell-step 1)")
            qbc = np.mean([d["delta"] for d in ds], axis=0)
            from climx.mvx import bc_apply  # noqa: PLC0415 - lazy: mvx.py is only needed for this option
            _W["bc_apply"] = bc_apply
            log(f"  qbc: {len(ds)} recon deltas, rms {np.sqrt((qbc ** 2).mean()):.3f} K, weight {args.qbc_w}")
        dayfix = None
        if args.dayfix:
            z = np.load(args.dayfix_file or f"outputs/tformer/shift/dayfix_{F.fold}.npz")
            if not np.allclose(z["grid"], DF.ZERO_GRID):
                raise ValueError("dayfix file grid does not match climx.dayfix.ZERO_GRID")
            kinds = set(args.dayfix.split(","))
            zmap = {"tasmax": z["zero_tasmax"], "tasmin": z["zero_tasmin"]}
            if "zero0" in kinds:
                zmap = {v: DF.zero_pin0(d) for v, d in zmap.items()}
            dayfix = {"api": z["api_delta"] if "api" in kinds else None,
                      "zero": zmap if kinds & {"zero", "zero0"} else None}
            log(f"  dayfix {sorted(kinds)} from {args.dayfix_file or 'dayfix_' + F.fold}: api_delta "
                f"{np.round(z['api_delta'], 3).tolist()}, zero max|d| tasmax {np.abs(z['zero_tasmax']).max():.3f} "
                f"tasmin {np.abs(z['zero_tasmin']).max():.3f} K; recon {z['recon']}")
        _W.update(keys=keys_r, us=us_r, keys_pr=keys_pr, us_pr=us_pr, center=center, qbc=qbc, qbc_w=args.qbc_w, dayfix=dayfix,
                  hist=G.hist, ssp=G.ssp,
                  qhat=qhat, bags=bags, mkv=mkv, ghat=F.ghat, target=F.fold, thr=thr, doy="doy" in render, wetf=wetf, seed=args.seed,
                  shrink=None if args.shrink is None else (args.shrink[0],) * 3 + (args.shrink[1],))
        chunk = 512
        tasks = [(r, c0, min(c0 + chunk, n)) for r in range(len(draws)) for c0 in range(0, n, chunk)]
        with mp.get_context("fork").Pool(args.workers) as wp:
            for (r, c0, c1), idx in zip(tasks, wp.imap(_qdm_task, tasks, chunksize=4)):
                for k in INDEX_ORDER:
                    acc[k][:, c0:c1] += idx[k]
        _W.clear()
        info_eval = {"draws": info.get("anchor", {}), "iwdraw": info.get("iwdraw"), "n_real": len(draws), "render": sorted(render),
                     "draw_mode": args.draws}
        if wetf is not None:
            info_eval["wet_model"] = {"lam": wet_info["lam"]}
        if args.oracle_donors:
            info_eval["oracle_donors"] = args.oracle_donors
        if args.oracle:
            info_eval["oracle"] = args.oracle
        elif args.shift:
            info_eval["shift"] = {"spec": args.shift, **shift_info}
        else:
            Q = QData(F, resid=lin is not None)
            info_eval["loss_train_rows"] = q_eval_loss(model, F, Q, TD.train_rows(F.train))
            info_eval["loss_heldout_rows"] = q_eval_loss(model, F, Q, ssp_rows(F.fold))
    else:
        model = gen_model(hp, kw).to(F.device)
        model.load_state_dict(ck["state"])
        model.eval()
        G = GData(F)
        years = list(range(R.N_HIST, 251))
        cs, hs = [], []
        for c0 in range(0, F.n_cells, 1024):
            idx = np.arange(c0, min(c0 + 1024, F.n_cells))
            tok, loc = F.batch_inputs([(F.fold, u) for u in years], idx)
            c, h0 = model.condition(tok, loc, F.cell_subset(idx))
            cs.append(c)
            hs.append(h0)
        c_all, h_all = torch.cat(cs, 1).reshape(-1, cs[0].shape[-1]), torch.cat(hs, 1).reshape(-1, hs[0].shape[-1])
        cells_flat = np.tile(np.arange(F.n_cells), len(years))                  # row-major (year, cell)
        gen = torch.Generator(device=F.device).manual_seed(args.seed)
        n_chunks = 24
        bounds = np.linspace(0, F.n_cells, n_chunks + 1).astype(int)
        with mp.get_context("fork").Pool(args.workers) as wp:
            pending = []
            for r in range(n_real):
                parts = []
                for s0 in range(0, len(cells_flat), hp["sample_chunk"]):
                    s1 = min(s0 + hp["sample_chunk"], len(cells_flat))
                    smp = model.sample(c_all[s0:s1], h_all[s0:s1], gen)
                    parts.append({k: v.cpu().numpy() for k, v in smp.items()})
                smp = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                fields = TD.gen_decode(smp["z"], smp["cat"], smp["wet_z"], smp["drz_z"], G.norm, cells_flat)
                fields = {v: a.reshape(len(years), F.n_cells, 365).transpose(0, 2, 1) for v, a in fields.items()}
                for b0, b1 in zip(bounds[:-1], bounds[1:]):
                    pending.append(((b0, b1), wp.apply_async(
                        _gen_task, (({v: np.ascontiguousarray(a[..., b0:b1]) for v, a in fields.items()},
                                     {k: a[:, b0:b1] for k, a in thr.items()}),))))
                while len(pending) > 3 * n_chunks:
                    (b0, b1), res = pending.pop(0)
                    for k, v in res.get().items():
                        acc[k][:, b0:b1] += v
                if r % 10 == 0:
                    log(f"  realization {r + 1}/{n_real} ({time.time() - t0:.0f}s)")
            for (b0, b1), res in pending:
                for k, v in res.get().items():
                    acc[k][:, b0:b1] += v
        info_eval = {"n_real": n_real, "drift": ck.get("drift"),
                     "loss_train_rows": g_eval_loss(model, F, G, TD.train_rows(F.train), hp["val_seqs"], 11),
                     "loss_heldout_rows": g_eval_loss(model, F, G, ssp_rows(F.fold), hp["val_seqs"], 11)}
    land_pred = {k: (a / n_real).astype(np.float32) for k, a in acc.items()}
    score_and_save(F, out, land_pred, info_eval, truth, t0)


def score_and_save(F: Fold, out: Path, land_pred: dict[str, np.ndarray], info_eval: dict, truth: dict,
                   t0: float) -> None:
    """Fill ocean / non-run cells from pangolin's fold prediction, score with the full-res stride-4 metric,
    write pred_<fold>.npz and score_<fold>.json."""
    # full stride-4 prediction: land from this run, ocean (never scored) and any cells outside the
    # smoke subset from pangolin's fold prediction
    base = np.load(FULL_LOSO / f"pred_{F.fold}_pangolin_s0_stride4.npz")
    pred = {k: base[k].copy() for k in INDEX_ORDER}
    for k in INDEX_ORDER:
        pred[k][:, F.land_idx] = land_pred[k]
    np.savez_compressed(out / f"pred_{F.fold}.npz", **pred)
    cols = np.arange(0, 288, 4)
    hard = np.zeros(MFN_CELLS, bool)
    hard[json.loads(Path("experiments/roggi/hard_cells_full_stride4.json").read_text())["cells_flat"]] = True
    sc, _ = FL.score(pred, truth[F.fold], cols, hard)
    sc_base, _ = FL.score({k: base[k] for k in INDEX_ORDER}, truth[F.fold], cols, hard)
    sc.update(info_eval)
    sc["pangolin_same_fold"] = {k: sc_base[k] for k in ("score", "hard", "typical")}
    sc["sec"] = time.time() - t0
    (out / f"score_{F.fold}.json").write_text(json.dumps(sc, indent=1, default=float))
    log(f"{out.parent.name} {F.fold}: {sc['score']:.4f} (pangolin {sc_base['score']:.4f}) "
        f"hard {sc['hard']:.4f} typ {sc['typical']:.4f} ({sc['sec']:.0f}s)")


MFN_CELLS = 192 * 72


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "shiftfit"],
                    help="shiftfit: fit and cache the --shift quantile and wet-day ridge models for --fold, then exit")
    ap.add_argument("--family", choices=["qdm", "gen"], required=True)
    ap.add_argument("--variant", choices=["region", "anchor", "cell", "hier"], required=True)
    ap.add_argument("--fold", choices=list(SSPS) + [R.TEST], required=True,
                    help="LOSO fold, or ssp245 = deployment model trained on all three SSPs (train only)")
    ap.add_argument("--epochs", type=int, default=-1, help="epoch count for the ssp245 deployment model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resid", action="store_true",
                    help="qdm only: network predicts the residual of a linear quantile-on-Ghat pattern (_resid arms)")
    ap.add_argument("--shift", default=None,
                    help="qdm eval without a network: ridge forced-response model of the quantiles on the given "
                         "predictor spec (src/climx/shift.py, e.g. 'g+aer'); run pangolin_qdm_shift_<spec>")
    ap.add_argument("--shift-label", default=None,
                    help="run-name label replacing the '+'-joined --shift spec (for long feature specs, e.g. "
                         "'g-g2-gslow-co2-gaer-aer_allfeat'; document the label in the README name table)")
    ap.add_argument("--qbc", default=None,
                    help="comma list of qbc_delta.npz files (scripts/qshift_dump.py --bc-collect on the fold's training "
                         "SSPs, all cells); their mean is applied as a per-cell daily-field correction (name _qbc<w>)")
    ap.add_argument("--qbc-w", type=float, default=1.0)
    ap.add_argument("--dayfix", default=None, choices=["api", "zero", "zero0", "api,zero", "api,zero0"],
                    help="fold-wide daily-field fixes fitted on training-SSP recons (scripts/qshift_dayfix_fit.py); "
                         "name _dfapi / _dfzero")
    ap.add_argument("--amp-vars", default="all", choices=["all", "temp"],
                    help="with --amp: 'temp' applies kappa to tas/tasmax/tasmin only (name _ampdgT)")
    ap.add_argument("--dayfix-file", default=None, help="default outputs/tformer/shift/dayfix_<fold>.npz")
    ap.add_argument("--ampsc-anchor", default="base", choices=["base", "mid"],
                    help="with --ampsc: scale the change from 2005-2014 (base, _ampsc) or around the target's 2015-2080 "
                         "mean prediction (mid, _ampscm)")
    ap.add_argument("--spsmooth", type=float, default=0.0,
                    help="sigma (km) of a spatial Gaussian on the target's forced quantile change (suffix _sp<km><vars>)")
    ap.add_argument("--spsmooth-vars", choices=sorted(QS_VARS), default="all")
    ap.add_argument("--bag", type=int, default=0,
                    help="B bootstrap refits of the shift ridge; realization r renders from refit r mod B (suffix _bag<B>)")
    ap.add_argument("--qsmooth", type=int, default=0,
                    help="W-year moving mean of the target's predicted quantiles before rendering (suffix _qs<W><vars>)")
    ap.add_argument("--qsmooth-vars", choices=sorted(QS_VARS), default="pr")
    ap.add_argument("--ampsc-index", choices=["level", "rate"], default="level",
                    help="with --ampsc: interpolate task kappa by scenario level (default) or late-century Ghat rate (suffix R)")
    ap.add_argument("--ampsc-season", action="store_true",
                    help="with --ampsc: kappa per local season (months ranked per cell, 4 bins; suffix se)")
    ap.add_argument("--ampsc-month", action="store_true",
                    help="with --ampsc: kappa per calendar month (task-mean deviation, shrunk; suffix mo)")
    ap.add_argument("--ampsc-time", action="store_true",
                    help="with --ampsc: kappa varying in time from early/late-half task estimates (suffix t)")
    ap.add_argument("--ampsc-level", action="store_true",
                    help="with --ampsc: kappa per quantile level (task-mean deviation, shrunk; suffix q)")
    ap.add_argument("--ampsc-pr", action="store_true",
                    help="with --ampsc: also scale precipitation quantiles by its kappa (suffix p)")
    ap.add_argument("--ampsc-dev", nargs="?", const="full", default=False, choices=["full", "sq"],
                    help="with --ampsc: split the change into AR6-region mean + within-region deviation. full: region "
                         "mean at full amplitude, kappa on the deviation (suffix d); sq: kappa on the region mean, "
                         "kappa**2 on the deviation (suffix D)")
    ap.add_argument("--ampsc-extrap", action="store_true",
                    help="with --ampsc: extrapolate kappa linearly in level outside the task range (suffix x)")
    ap.add_argument("--ampsc-region", nargs="?", const="interp", default=None, choices=["interp", "mean"],
                    help="with --ampsc: kappa per AR6 region, shrunk to the global kappa; interp = per-region level "
                         "interpolation (suffix r), mean = task-mean regional deviation on the global kappa (suffix r2)")
    ap.add_argument("--ampsc", action="store_true",
                    help="qshift scenario-level temperature amplitude kappa_v(forcing level) from training-only "
                         "leave-one-SSP-out tasks, applied to the change since 2005-2014 (name _ampsc)")
    ap.add_argument("--amp", action="store_true",
                    help="qshift response amplitude kappa_v(dGhat) fitted on training-only tasks (hist-late + the two "
                         "inner SSP swaps), applied to the target's quantile change since 2014 (name _ampdg)")
    ap.add_argument("--oracle", default=None,
                    help="ANALYSIS ONLY, qdm eval: true quantiles instead of a model ('raw' or 'smooth<w>'); "
                         "writes to outputs/tformer/oracle, never a solution or submission")
    ap.add_argument("--render", default="", help="qdm eval renderer options, comma-joined: 'mkv' (pooled Markov wet/dry occurrence for pr, climx.occgen; 'mkvd' = only its forced change vs the donor year; 'mkve' = per cell-month wet-fraction level toward it, spell-edge edits; 'mkva' = mkve adding days only), 'doy' (quantile change "
                    "smooth in day of year), 'wet' (explicit wet-day fraction model; needs --shift)")
    ap.add_argument("--draws", default="pangolin", choices=["pangolin", "histbase"],
                    help="qdm eval donor draws: pangolin's GMT kernel, or uniform 1961-2014 historical years")
    ap.add_argument("--iw", type=float, default=None,
                    help="importance-weight the shift ridge toward the target's forcing (density ratio ** alpha)")
    ap.add_argument("--shift-lam", type=float, default=None,
                    help="fix the shift ridge strength instead of choosing it on the inner tasks (name gets _lam<v>)")
    ap.add_argument("--iwdraw", type=float, default=None,
                    help="tilt pangolin's donor draws by the density ratio ** alpha")
    ap.add_argument("--gmt-taus", default=None,
                    help="GMT emulator box timescales, e.g. 2,20,1000 (three-box; default pangolin's 2,1000). "
                         "Used for Ghat everywhere (shift predictors, donor kernel); name gets _gmt3box<taus>")
    ap.add_argument("--cal364", action="store_true",
                    help="render 2100 with 364 days, as in the ClimX calendar (run name gets _cal364)")
    ap.add_argument("--shrink", type=float, nargs=2, default=None, metavar=("S_T", "S_PR"),
                    help="qdm eval: apply only a share of the donor->target quantile change, S_T for temperatures, "
                         "S_PR for precipitation (arsen v7 uses 0.9 0.8); name gets _shr<S_T>-<S_PR>")
    ap.add_argument("--center", type=float, default=None,
                    help="qdm eval: subtract share c of the drawn donor pool's mean anomaly vs its forced quantiles "
                         "(arsen v7 uses 0.5); name gets _ctr<c>")
    ap.add_argument("--n-real", type=int, default=None,
                    help="qdm eval: number of donor realizations (default 243; name gets _n<R>)")
    ap.add_argument("--pr-kernel-h", type=float, default=None,
                    help="qdm eval: separate GMT donor kernel (K) for precipitation only; name gets _prh<h>")
    ap.add_argument("--kernel-h", type=float, default=None,
                    help="qdm eval: GMT donor-kernel width in K (default 0.6; name gets _h<h>)")
    ap.add_argument("--ic-share", type=float, default=None,
                    help="share p of the 2015-2019 donor draws replaced by the training SSPs' same calendar year "
                         "(shared branch state; name gets _ic<p>)")
    ap.add_argument("--gmt-target", choices=["raw", "sm21"], default="raw",
                    help="target the Ghat emulator is fitted to: annual GMT (default) or its 21-y running mean "
                         "(name/cache tag _gmtsm21); the donor draws are unchanged")
    ap.add_argument("--oracle-gmt", action="store_true",
                    help="ANALYSIS ONLY: the held-out key's shift predictors use the TRUE 21-y GMT instead of Ghat "
                         "(model fitted as usual on training rows); writes to outputs/tformer/oracle")
    ap.add_argument("--oracle-donors", default=None,
                    help="ANALYSIS ONLY: 'near<gap>' = donors from the held-out run itself, gap..2*gap years away "
                         "(weather-layer ceiling); writes to outputs/tformer/oracle")
    ap.add_argument("--ampsc-cell", type=float, default=0.0,
                    help="`_ampscmc<M>`: per-cell kappa from the cross-scenario tasks, prior weight M x median cell evidence")
    ap.add_argument("--ampsc-eb", type=int, default=0,
                    help="`_eb<B>`: per-cell empirical-Bayes redistribution of the kappa shrink, noise from B ridge refits")
    ap.add_argument("--rrank", type=int, default=0,
                    help="`_rr<K>`: project the target's predicted temperature change onto its top-K spatial patterns")
    ap.add_argument("--gen-noise", type=float, default=None, help="argen: input-noise sd in z-space (`_inz<sd>`)")
    ap.add_argument("--gen-noise-floor", type=float, default=None,
                    help="with --gen-noise-anneal: anneal input noise to this fraction of --gen-noise (code _nfl)")
    ap.add_argument("--gen-noise-anneal", action="store_true",
                    help="argen: anneal the input noise linearly to 0 over --gen-epochs (`_ann`)")
    ap.add_argument("--gen-ss", type=float, default=None, help="argen: scheduled-sampling prob (`_ss<p>`)")
    ap.add_argument("--gen-ss-passes", type=int, default=None, help="argen: scheduled-sampling passes (`_ss<p>x<k>`)")
    ap.add_argument("--gen-hidden", type=int, default=None, help="argen: GRU width (`_hid<H>`)")
    ap.add_argument("--gen-skip", action="store_true", help="argen: previous-day input -> head skip (`_skip`)")
    ap.add_argument("--gen-doyh", type=int, default=None, help="argen: day-of-year harmonics (`_doyh<K>`)")
    ap.add_argument("--gen-epochs", type=int, default=None, help="argen: max epochs of the inner folds (`_ep<E>`)")
    args = ap.parse_args()
    global CAL364, TAUS, GMT_TAG, ORACLE_GMT, GMT_TARGET
    CAL364 = args.cal364
    if args.gmt_taus:
        TAUS = tuple(float(t) for t in args.gmt_taus.split(","))
        if len(TAUS) not in (2, 3):
            raise ValueError("--gmt-taus takes 2 or 3 timescales")
        GMT_TAG = f"_gmt{len(TAUS)}box{'-'.join(f'{t:g}' for t in TAUS)}"
    if args.gmt_target == "sm21":
        GMT_TARGET = "gsm"
        GMT_TAG += "_gmtsm21"
    bad = set(filter(None, args.render.split(","))) - {"doy", "wet", "mkv", "mkvd", "mkve", "mkva"}
    if bad:
        raise ValueError(f"unknown --render options {bad}")
    root = Path("outputs/smoke_runs/tformer") if args.smoke else Path("outputs/tformer/runs")
    g_over = gen_hp_overrides(args)
    if g_over and args.family != "gen":
        raise ValueError("--gen-* options are argen (--family gen) options")
    name = run_name(args.family, args.variant, args.seed, args.resid,
                    gen_tag({**DEFAULTS["gen"], **g_over}) if args.family == "gen" else "")
    if args.shift:
        SH.parse_spec(args.shift)
        if args.family != "qdm" or args.cmd not in ("eval", "shiftfit") or args.oracle:
            raise ValueError("--shift is only for `eval|shiftfit --family qdm` (no --oracle)")
        name = f"pangolin_qdm_shift_{args.shift_label or args.shift.replace('+', '-')}_s{args.seed}"
    suffix = "".join(f"_{o}" for o in sorted(filter(None, args.render.split(","))))
    suffix += "_histbase" if args.draws == "histbase" else ""
    suffix += f"_iw-a{args.iw:g}" if args.iw is not None else ""
    suffix += f"_lam{args.shift_lam:g}" if args.shift_lam is not None else ""
    suffix += f"_iwdraw-a{args.iwdraw:g}" if args.iwdraw is not None else ""
    suffix += GMT_TAG
    suffix += TD.QLEVEL_TAG
    suffix += f"_ic{args.ic_share:g}" if args.ic_share else ""
    suffix += f"_ctr{args.center:g}" if args.center else ""
    suffix += f"_shr{args.shrink[0]:g}-{args.shrink[1]:g}" if args.shrink else ""
    suffix += f"_h{args.kernel_h:g}" if args.kernel_h is not None else ""
    suffix += f"_prh{args.pr_kernel_h:g}" if args.pr_kernel_h is not None else ""
    suffix += f"_n{args.n_real}" if args.n_real else ""
    suffix += f"_qbc{args.qbc_w:g}" if args.qbc else ""
    suffix += "".join(f"_df{k}" for k in args.dayfix.split(",")) if args.dayfix else ""
    suffix += ("_ampdgT" if args.amp_vars == "temp" else "_ampdg") if args.amp else ""
    if args.amp and not args.shift:
        raise ValueError("--amp needs --shift")
    suffix += ("_ampscm" if args.ampsc_anchor == "mid" else "_ampsc") if args.ampsc else ""
    suffix += {"interp": "r", "mean": "r2"}.get(args.ampsc_region, "")   # `_ampscmr[2]`: per-AR6-region kappa
    suffix += "q" if args.ampsc_level else ""                            # `_ampscmq`: per-quantile-level kappa
    suffix += "t" if args.ampsc_time else ""                             # `_ampscmt`: time-varying kappa
    suffix += "mo" if args.ampsc_month else ""                           # `_ampscmmo`: per-calendar-month kappa
    suffix += "se" if args.ampsc_season else ""                          # `_ampscmse`: local-season kappa
    suffix += "R" if args.ampsc_index == "rate" else ""                  # `_ampscmR`: kappa indexed by Ghat rate
    suffix += {"full": "d", "sq": "D"}.get(args.ampsc_dev, "") if args.ampsc_dev else ""                              # `_ampscmd`: kappa on within-region deviation only
    suffix += "p" if args.ampsc_pr else ""                               # `_ampscmp`: precipitation kappa too
    suffix += f"c{args.ampsc_cell:g}" if args.ampsc_cell else ""          # `_ampscmc<M>`: per-cell kappa, prior M
    suffix += "x" if args.ampsc_extrap else ""                           # `_ampscmx`: linear kappa extrapolation
    suffix += f"_eb{args.ampsc_eb}" if args.ampsc_eb else ""                # `_eb<B>`: per-cell EB shrink redistribution
    if args.ampsc_eb and (not args.ampsc or args.bag):
        raise ValueError("--ampsc-eb needs --ampsc and is not combined with --bag")
    suffix += f"_rr{args.rrank}" if args.rrank else ""                      # `_rr<K>`: reduced-rank forced change
    if args.rrank and (not args.shift or args.bag):
        raise ValueError("--rrank needs --shift and is not combined with --bag")
    suffix += f"_qs{args.qsmooth}{args.qsmooth_vars.replace('+', '')}" if args.qsmooth else ""   # `_qs<W><vars>`
    suffix += f"_sp{args.spsmooth:g}{args.spsmooth_vars.replace('+', '')}" if args.spsmooth else ""   # `_sp<km><vars>`
    if args.spsmooth and (not args.shift or args.bag):
        raise ValueError("--spsmooth needs --shift and is not combined with --bag")
    suffix += f"_bag{args.bag}" if args.bag else ""                                              # `_bag<B>`
    if args.bag and (not args.shift or args.qsmooth or args.ampsc_level or args.ampsc_time or args.ampsc_month
                     or args.ampsc_season):
        raise ValueError("--bag needs --shift and is not combined with --qsmooth / per-level/time/month/season kappa")
    if args.qsmooth and not args.shift:
        raise ValueError("--qsmooth needs --shift")
    if args.ampsc_region and not args.ampsc:
        raise ValueError("--ampsc-region needs --ampsc")
    if args.ampsc and not args.shift:
        raise ValueError("--ampsc needs --shift")
    suffix += "_cal364" if args.cal364 else ""
    if args.iw is not None and not args.shift:
        raise ValueError("--iw needs --shift")
    if suffix:
        rest = suffix.replace(GMT_TAG, "") if GMT_TAG else suffix
        if rest and (args.cmd != "eval" or (args.family != "qdm" and rest != "_cal364")):
            raise ValueError("--render / --draws are qdm eval options; --cal364 is an eval option")
        name = name[:name.rindex("_s")] + suffix + name[name.rindex("_s"):]
    if args.oracle:
        if args.family != "qdm" or args.cmd != "eval":
            raise ValueError("--oracle is only for `eval --family qdm`")
        root = Path("outputs/smoke_runs/tformer_oracle") if args.smoke else Path("outputs/tformer/oracle")
        name = f"pangolin_qdm_oracle_{args.oracle}_s{args.seed}"
    if args.oracle_gmt:
        if not args.shift or args.cmd != "eval":
            raise ValueError("--oracle-gmt needs `eval --shift`")
        root = Path("outputs/smoke_runs/tformer_oracle") if args.smoke else Path("outputs/tformer/oracle")
        name = name[:name.rindex("_s")] + "_ogmt-sm21" + name[name.rindex("_s"):]
    if args.oracle_donors:
        if args.family != "qdm" or args.cmd != "eval" or not args.oracle_donors.startswith("near"):
            raise ValueError("--oracle-donors near<gap> is only for `eval --family qdm`")
        root = Path("outputs/smoke_runs/tformer_oracle") if args.smoke else Path("outputs/tformer/oracle")
        name = name[:name.rindex("_s")] + f"_odonors-{args.oracle_donors}" + name[name.rindex("_s"):]
    out = root / name / args.fold
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = R.prepare(Path("data/lite"))
    F = Fold(args.fold, args.cache, args.full_cache, P, device, args.smoke)
    if args.oracle_gmt:
        ORACLE_GMT = np.asarray(P["gsm"][args.fold], np.float64)
        d = F.ghat[args.fold][R.N_HIST:] - ORACLE_GMT[R.N_HIST:]
        log(f"  oracle-gmt: Ghat - true21 on 2015-2100: mean {d.mean():+.3f} K, rms {np.sqrt((d ** 2).mean()):.3f} K, "
            f"2015-34 {d[:20].mean():+.3f}, 2081-2100 {d[-20:].mean():+.3f}")
    log(f"{args.cmd} {out} on {device}: {F.n_cells} cells, {F.n_tokens} tokens, {F.n_local} local feats")
    if args.cmd == "shiftfit":
        shift_qhat(F, args.shift)
        wet_qhat(F, GData(F), args.shift)
    elif args.cmd == "train":
        cmd_train(args, F, out)
    elif args.fold == R.TEST:
        raise ValueError("ssp245 has no truth; use scripts/tformer_submit.py")
    else:
        cmd_eval(args, F, out, P)


if __name__ == "__main__":
    main()
