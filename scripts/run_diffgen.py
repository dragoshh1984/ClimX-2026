"""Conditional diffusion weather generator (src/climx/diffgen.py; guide catalog rank 6) — train + LOSO eval.

train: fits the 1-D U-Net on every training cell-year of the fold (historical + the two training SSPs, all
       6963 stride-4 land cells), conditioned on the shift model's fitted forced quantiles; validates the EMA
       weights every epoch on (a) a fixed subset of training cell-years and (b) the held-out SSP's cell-years
       (its own predicted forced quantiles as conditioning) and keeps the best-held-out-val checkpoint.
       Writes ckpt.pt, curves.jsonl and report.html to outputs/tformer/diffgen/<train tag>/<fold>/.
eval:  samples --n-real whole years per (target year, cell) for the held-out SSP, maps them with QDM from the
       samples' own mean monthly quantiles onto the shift model's forced quantiles (exactly as wgen `_qdmshift`
       and the donor pipeline), computes the official indices per realization, averages them (unweighted) and
       scores like run_tformer.py eval. Fields on the data's calendar (2100 has 364 days).

Run names: train tag  diffgen_u<width>_e<epochs>_s<seed>
           eval run   diffgen_u<width>_e<epochs>_k<ddim steps>[_eta<eta>]_n<n_real>_qdmshift_cal364_s<seed>

Usage: uv run python scripts/run_diffgen.py train --fold ssp126 [--epochs 30] [--smoke]
       uv run python scripts/run_diffgen.py eval  --fold ssp126 [--n-real 32] [--steps 50] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import diffgen as DG  # noqa: E402
from climx import members as M  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402
from climx.members import MONTH_OF_DOY  # noqa: E402
from climx.qdm import _A, _NB, render_qdm  # noqa: E402

SPEC = "g+g2+gslow+co2+gaer+aer"
LEVELS = {v: (TD.PR_LEVELS if v == "pr" else TD.TEMP_LEVELS) for v in M.ALL_VARS}
_W: dict = {}


# ------------------------------------------------------------------ encoding
class Coder:
    """Field <-> diffusion-channel transforms and the conditioning vector (see src/climx/diffgen.py)."""

    def __init__(self, F: "RT.Fold", G: "RT.GData", qhat: dict[str, np.ndarray]):
        self.F, self.G, self.qhat, self.gn = F, G, qhat, G.norm
        lp = np.log1p(np.maximum(np.asarray(G.hist["pr"][:TD.GEN_BASE_YEARS], np.float64), 0.0))
        self.pa = lp.mean(axis=(0, 1)).astype(np.float32)                      # (C,)
        self.pb = np.maximum(lp.std(axis=(0, 1)), 0.05).astype(np.float32)
        lat, lon = np.deg2rad(F.lat), np.deg2rad(F.lon)
        self.static = np.concatenate([F.cells["stat"].cpu().numpy(),
                                      np.stack([np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)], 1)], 1).astype(np.float32)
        rows = TD.train_rows(F.train)
        sub = rows[::7]
        qs = np.stack([qhat[k][u].reshape(-1, F.n_cells) for k, u in sub])        # (r, 336, C)
        self.q_mu = qs.mean(axis=(0, 2)).astype(np.float32)
        self.q_sd = np.maximum(qs.std(axis=(0, 2)), 1e-3).astype(np.float32)
        g = np.concatenate([F.ghat[F.train[0]][:R.N_HIST]] + [F.ghat[s][R.N_HIST:] for s in F.train])
        self.g_mu, self.g_sd = float(g.mean()), float(g.std())
        self.d_cond = 336 + self.static.shape[1] + 1

    def cond(self, k: str, u: int, idx: np.ndarray) -> np.ndarray:
        """(len(idx), d_cond) for row (k, u)."""
        q = (self.qhat[k][u].reshape(-1, self.F.n_cells)[:, idx].T - self.q_mu) / self.q_sd
        g = np.full((len(idx), 1), (self.F.ghat[k][u] - self.g_mu) / self.g_sd, np.float32)
        return np.concatenate([q, self.static[idx], g], 1).astype(np.float32)

    def med_doy(self, k: str, u: int) -> np.ndarray:
        """(365, C) forced tas median interpolated between month centres."""
        q = self.qhat[k][u][:, 0, 3]                                              # (12, C) level 0.5
        return ((1 - _A)[:, None] * q[MONTH_OF_DOY] + _A[:, None] * q[_NB]).astype(np.float32)

    def days(self, k: str, u: int) -> dict[str, np.ndarray]:
        G = self.G
        return {v: np.asarray(G.hist[v][u] if u < R.N_HIST else G.ssp[k][v][u - R.N_HIST]) for v in M.ALL_VARS}

    def encode(self, k: str, u: int) -> np.ndarray:
        """(C, 4, 365) channels of row (k, u)."""
        d, gn = self.days(k, u), self.gn
        tas = d["tas"]
        c0 = (tas - self.med_doy(k, u)) / gn.tas_sd
        c1 = (np.log(np.maximum(d["tasmax"] - tas, TD.DTR_FLOOR)) - gn.hi_mu) / gn.hi_sd
        c2 = (np.log(np.maximum(tas - d["tasmin"], TD.DTR_FLOOR)) - gn.lo_mu) / gn.lo_sd
        c3 = (np.log1p(np.maximum(d["pr"], 0.0)) - self.pa) / self.pb
        return np.stack([c0, c1, c2, c3]).transpose(2, 0, 1).astype(np.float16)

    def decode_torch(self, x: torch.Tensor, med: torch.Tensor, idx: np.ndarray) -> dict[str, torch.Tensor]:
        """x (..., c, 4, 365) channels for cells idx; med (..., c, 365) -> var -> (..., c, 365) physical (float32)."""
        dev = x.device
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a[:, idx].T), device=dev)  # noqa: E731  (365, C) -> (c, 365)
        x = x.float()
        tas = x[..., 0, :] * t(self.gn.tas_sd) + med
        tx = tas + torch.exp(x[..., 1, :] * t(self.gn.hi_sd) + t(self.gn.hi_mu))
        tn = tas - torch.exp(x[..., 2, :] * t(self.gn.lo_sd) + t(self.gn.lo_mu))
        pa = torch.as_tensor(self.pa[idx], device=dev)[:, None]
        pb = torch.as_tensor(self.pb[idx], device=dev)[:, None]
        pr = torch.expm1(torch.clamp(x[..., 3, :] * pb + pa, min=0.0, max=8.0))
        return {"tas": tas, "tasmax": tx, "tasmin": tn, "pr": pr}


def month_q_torch(f: dict[str, torch.Tensor]) -> torch.Tensor:
    """var -> (T, c, 365) -> model-space monthly quantiles (T, 12, 4, L, c) (temps K, pr log1p)."""
    out = []
    for v in M.ALL_VARS:
        lev = torch.as_tensor(LEVELS[v], device=f[v].device, dtype=torch.float32)
        a = torch.log1p(f[v].clamp(min=0.0)) if v == "pr" else f[v]
        out.append(torch.stack([torch.quantile(a[..., torch.as_tensor(MONTH_OF_DOY == m, device=a.device)], lev, dim=-1)
                                for m in range(12)]))                            # (12, L, T, c)
    return torch.stack(out).permute(3, 1, 0, 2, 4)                               # (T, 12, 4, L, c)


# ------------------------------------------------------------------ setup
def setup(args) -> tuple["RT.Fold", "RT.GData", Coder, dict]:
    RT.CAL364 = True
    device = torch.device("cuda")
    P = R.prepare(Path("data/lite"))
    F = RT.Fold(args.fold, args.cache, args.full_cache, P, device, args.smoke)
    qhat, qinfo = RT.shift_qhat(F, SPEC)
    G = RT.GData(F)
    return F, G, Coder(F, G, qhat), qinfo


def train_dir(args) -> Path:
    root = Path("outputs/smoke_runs/diffgen") if args.smoke else Path("outputs/tformer/diffgen")
    do = f"_do{args.dropout:g}" if args.dropout else ""
    return root / f"diffgen_u{args.width}{do}_e{args.epochs}_s{args.seed}" / args.fold


def build_model(d_cond: int, width: int, dropout: float = 0.0) -> DG.UNet1D:
    return DG.UNet1D(d_cond=d_cond, width=width, dropout=dropout)


@torch.no_grad()
def eval_loss(model, X: torch.Tensor, C: torch.Tensor, doy: torch.Tensor, reps: int = 4) -> float:
    gen = torch.Generator(device=X.device).manual_seed(1234)
    tot, n = 0.0, 0
    for _ in range(reps):
        for b0 in range(0, len(X), 2048):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tot += DG.v_loss(model, X[b0:b0 + 2048].float(), C[b0:b0 + 2048].float(), doy, gen).item() * len(X[b0:b0 + 2048])
            n += len(X[b0:b0 + 2048])
    return tot / n


def cmd_train(args) -> None:
    F, G, cd, qinfo = setup(args)
    out = train_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    dev = F.device
    t0 = time.time()
    rows = TD.train_rows(F.train)
    C = F.n_cells
    allc = np.arange(C)
    X = torch.empty((len(rows) * C, DG.N_CH, DG.N_DAY), dtype=torch.float16, device=dev)
    Cd = torch.empty((len(rows) * C, cd.d_cond), dtype=torch.float16, device=dev)
    for i, (k, u) in enumerate(rows):
        X[i * C:(i + 1) * C] = torch.as_tensor(cd.encode(k, u), device=dev)
        Cd[i * C:(i + 1) * C] = torch.as_tensor(cd.cond(k, u, allc), device=dev)
    RT.log(f"train tensors {tuple(X.shape)} ({time.time() - t0:.0f}s); channel mean "
           f"{X[::97].float().mean((0, 2)).cpu().numpy().round(2)} sd {X[::97].float().std((0, 2)).cpu().numpy().round(2)}")
    rng = np.random.default_rng(args.seed + 5)
    n_val = 2048 if args.smoke else 8192
    tr_sel = torch.as_tensor(rng.choice(len(X), n_val, replace=False), device=dev)
    per = -(-n_val // 86)                                   # held-out: every target year, random cells
    xv, cv = [], []
    for u in range(R.N_HIST, TD.N_ALL):
        cs = rng.choice(C, per, replace=False)
        xv.append(cd.encode(F.fold, u)[cs])
        cv.append(cd.cond(F.fold, u, cs))
    Xv, Cv = torch.as_tensor(np.concatenate(xv), device=dev), torch.as_tensor(np.concatenate(cv), device=dev)
    Xt, Ct = X[tr_sel], Cd[tr_sel]
    doy = DG.doy_channels(dev)
    torch.manual_seed(args.seed)
    model = build_model(cd.d_cond, args.width, args.dropout).to(dev)
    ema = build_model(cd.d_cond, args.width, args.dropout).to(dev)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    n_par = sum(p.numel() for p in model.parameters())
    cmodel = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps_ep = 50 if args.smoke else args.steps_per_epoch
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    curves: list[dict] = []
    cpath = out / "curves.jsonl"
    cpath.write_text("")
    best = (float("inf"), -1)
    e0_val = eval_loss(ema, Xv, Cv, doy)
    RT.log(f"model {n_par / 1e6:.2f}M params; epoch 0 val {e0_val:.4f}")
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        run, gn_sum = 0.0, 0.0
        for _ in range(steps_ep):
            idx = torch.randint(0, len(X), (args.batch,), device=dev, generator=gen)
            lr = args.lr * min(1.0, (step + 1) / 500)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = DG.v_loss(cmodel, X[idx].float(), Cd[idx].float(), doy, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn_sum += float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - args.ema)
            run += loss.item()
            step += 1
        ema.eval()
        val, trm = eval_loss(ema, Xv, Cv, doy), eval_loss(ema, Xt, Ct, doy)
        rec = {"epoch": ep, "step": step, "train_loss": run / steps_ep, "train_eval": trm, "val_heldout": val,
               "grad_norm": gn_sum / steps_ep, "lr": lr, "time_s": time.time() - t0}
        curves.append(rec)
        with cpath.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if val < best[0]:
            best = (val, ep)
            torch.save({"state": ema.state_dict(), "width": args.width, "d_cond": cd.d_cond, "epoch": ep,
                        "val": val, "seed": args.seed, "dropout": args.dropout}, out / "ckpt.pt")
        RT.log(f"  epoch {ep}: train {run / steps_ep:.4f} train-eval {trm:.4f} held-out {val:.4f} "
               f"(best {best[0]:.4f} @ {best[1]}) gn {gn_sum / steps_ep:.2f} ({time.time() - t0:.0f}s)")
    meta = {"fold": args.fold, "params": n_par, "epochs": args.epochs, "steps_per_epoch": steps_ep,
            "batch": args.batch, "lr": args.lr, "ema": args.ema, "width": args.width, "seed": args.seed,
            "best_epoch": best[1], "best_val": best[0], "last_val": curves[-1]["val_heldout"], "epoch0_val": e0_val,
            "shift": {"spec": SPEC, "lam": qinfo["lam"]}, "train_rows": len(rows), "cells": C}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    meta["best_epochs"] = {"held-out val": best[1], "train-subset eval": best[1]}
    RT.report_html(out / "report.html", f"diffgen {out.parent.name} {args.fold}",
                   {lab: [{"epoch": r["epoch"], "train_loss": r["train_loss"], "val_loss": r[key],
                           "grad_norm": r["grad_norm"], "grad_norm_encoder": r["grad_norm"]} for r in curves]
                    for lab, key in (("held-out val", "val_heldout"), ("train-subset eval", "train_eval"))}, meta)
    RT.log(f"done: best epoch {best[1]} val {best[0]:.4f}, last {curves[-1]['val_heldout']:.4f}; {out}")


# ------------------------------------------------------------------ eval
def _render_task(r: int) -> dict[str, np.ndarray]:
    f = {v: _W["fields"][v][r] for v in M.ALL_VARS}                              # (86, 365, c)
    g = render_qdm(f, _W["q_target"], _W["q_gen"], TD.TEMP_LEVELS, TD.PR_LEVELS)
    return RT._indices(g, _W["thr"])


def cmd_eval(args) -> None:
    F, G, cd, qinfo = setup(args)
    tdir = train_dir(args)
    ck = torch.load(tdir / "ckpt.pt", map_location=F.device, weights_only=False)
    model = build_model(ck["d_cond"], ck["width"]).to(F.device)
    model.load_state_dict(ck["state"])
    model.eval()
    smodel = torch.compile(model)
    eta_tag = f"_eta{args.eta:g}" if args.eta else ""
    do = f"_do{args.dropout:g}" if args.dropout else ""
    name = f"diffgen_u{args.width}{do}_e{args.epochs}_k{args.steps}{eta_tag}_n{args.n_real}_qdmshift_cal364_s{args.seed}"
    root = Path("outputs/smoke_runs/tformer") if args.smoke else Path("outputs/tformer/runs")
    out = root / name / args.fold
    out.mkdir(parents=True, exist_ok=True)
    thr, truth = RT.load_truth_thr(F)
    dev, N, C = F.device, args.n_real, F.n_cells
    doy = DG.doy_channels(dev)
    years = list(range(R.N_HIST, TD.N_ALL))
    q_target_all = cd.qhat[F.fold][R.N_HIST:].astype(np.float32)               # (86, 12, 4, L, C)
    med_all = np.stack([cd.med_doy(F.fold, u) for u in years])                  # (86, 365, C)
    acc = {k: np.zeros((86, C)) for k in INDEX_ORDER}
    acc_a = {k: np.zeros((86, C)) for k in INDEX_ORDER}   # realization halves, for the R -> inf extrapolation
    acc_b = {k: np.zeros((86, C)) for k in INDEX_ORDER}
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    t0 = time.time()
    qgap = []
    for c0 in range(0, C, args.cell_chunk):
        idx = np.arange(c0, min(c0 + args.cell_chunk, C))
        c = len(idx)
        cond = torch.as_tensor(np.stack([cd.cond(F.fold, u, idx) for u in years]), device=dev)   # (86, c, d)
        cond = cond[None].expand(N, -1, -1, -1).reshape(-1, cond.shape[-1])
        xs = []
        for b0 in range(0, len(cond), args.batch):
            cb = cond[b0:b0 + args.batch]
            nb = len(cb)
            if nb < args.batch:   # fixed shapes for the compiled graph
                cb = torch.cat([cb, cb[:1].expand(args.batch - nb, -1)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xs.append(DG.ddim_sample(smodel, cb, doy, args.steps, gen, args.eta)[:nb].half())
        x = torch.cat(xs).reshape(N, 86, c, DG.N_CH, DG.N_DAY)
        med = torch.as_tensor(np.ascontiguousarray(med_all[:, :, idx].transpose(0, 2, 1)), device=dev)  # (86, c, 365)
        f = cd.decode_torch(x, med[None], idx)                                    # var -> (N, 86, c, 365)
        q_gen = torch.zeros((86, 12, 4, len(TD.TEMP_LEVELS), c), device=dev)
        for r in range(N):
            q_gen += month_q_torch({v: a[r] for v, a in f.items()})
        q_gen = (q_gen / N).cpu().numpy()
        qt = q_target_all[..., idx]
        qgap.append(np.abs(qt - q_gen).mean(axis=(0, 1, 3, 4)) * c)
        _W.update(fields={v: a.transpose(-1, -2).cpu().numpy() for v, a in f.items()},   # (N, 86, 365, c)
                  q_target=qt, q_gen=q_gen.astype(np.float32), thr={k: a[:, idx] for k, a in thr.items()})
        del x, f
        with mp.get_context("fork").Pool(args.workers) as wp:
            for r, res in enumerate(wp.imap(_render_task, range(N))):
                for k in INDEX_ORDER:
                    acc[k][:, idx] += res[k]
                    (acc_a if r < N // 2 else acc_b)[k][:, idx] += res[k]
        _W.clear()
        RT.log(f"  cells {c0}-{idx[-1] + 1}/{C} ({time.time() - t0:.0f}s); |q_target - q_gen| per var "
               f"{(np.sum(qgap, 0) / (idx[-1] + 1)).round(3)}")
    land_pred = {k: (a / N).astype(np.float32) for k, a in acc.items()}
    halves = {}
    for lab, ac, n in (("a", acc_a, N // 2), ("b", acc_b, N - N // 2)):
        hdir = out / f"half_{lab}"
        hdir.mkdir(exist_ok=True)
        RT.score_and_save(F, hdir, {k: (a / n).astype(np.float32) for k, a in ac.items()}, {"n_real": n}, truth, t0)
        halves[lab] = json.loads((hdir / f"score_{F.fold}.json").read_text())
    RT.score_and_save(F, out, land_pred, {"n_real": N, "cal364": True, "ckpt": str(tdir / "ckpt.pt"),
                                          "ckpt_epoch": ck["epoch"], "ddim_steps": args.steps, "eta": args.eta,
                                          "qdm_target": SPEC, "q_gap_per_var": (np.sum(qgap, 0) / C).tolist()},
                      truth, t0)
    sp = out / f"score_{F.fold}.json"
    sc = json.loads(sp.read_text())
    # finite-R noise adds ~c/R to the error: S_inf ~ 2 S_R - mean(S_R/2 halves) (ANALYSIS: screening estimate)
    sc["r_inf"] = {k: 2 * sc[k] - 0.5 * (halves["a"][k] + halves["b"][k]) for k in ("score", "hard", "typical")}
    sc["halves"] = {lab: {k: h[k] for k in ("score", "hard", "typical")} for lab, h in halves.items()}
    sp.write_text(json.dumps(sc, indent=1, default=float))
    RT.log(f"  R->inf estimate {sc['r_inf']['score']:.4f} (R={N} {sc['score']:.4f}, halves "
           f"{halves['a']['score']:.4f} / {halves['b']['score']:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--fold", choices=list(R.SSPS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--dropout", type=float, default=0.0, help="ResBlock dropout (v3; name gets _do<p>)")
    ap.add_argument("--steps-per-epoch", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1024, help="train batch (cell-years); eval: sampling batch")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--n-real", type=int, default=32)
    ap.add_argument("--steps", type=int, default=25, help="DDIM steps at eval")
    ap.add_argument("--eta", type=float, default=0.0, help="DDIM eta (0 deterministic, 1 ancestral)")
    ap.add_argument("--cell-chunk", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=Path("outputs/tformer/cache"))
    ap.add_argument("--full-cache", type=Path, default=Path("data/full_cache"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.cmd == "eval" and args.batch == 1024:
        args.batch = 8192
    (cmd_train if args.cmd == "train" else cmd_eval)(args)


if __name__ == "__main__":
    main()
