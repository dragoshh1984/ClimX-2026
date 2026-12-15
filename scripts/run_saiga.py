"""Train the saiga donor-set decoder (src/climx/donor_detr.py) per LOSO fold and write draw probabilities.

Per held-out fold X (train = the other two SSPs):
  inner pseudo-targets  each s in train, with pool = historical + the other training SSP, GMT emulator
                        and pattern slopes fitted without s (and never with X)
  donor tables          every pool entry rendered as a donor for every target year (with its pattern-scaled
                        adjustment), indices computed on a training cell subset; the expected score of ANY
                        draw distribution is then a weighted sum (exact in the many-draw limit)
  lambda selection      train on one pseudo-target, evaluate on the other (both directions)
  deploy                train on both pseudo-targets with the chosen lambda, apply to X's own pool
                        (historical + both training SSPs), save p -> outputs/roggi/saiga/probs_X.npz
The held-out truth of X is used only for the printed diagnostic, never for fitting or selection.
Exact evaluation of the resulting draws is scripts/full_loso.py with cfg {"probs": "file"}.

--test trains on all three SSPs as pseudo-targets (lambda = the LOSO choice) and writes probs_ssp245.npz.

Usage: uv run python scripts/run_saiga.py [--folds ssp126,ssp370,ssp585] [--test --lam 0.01]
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

import full_loso as FL  # noqa: E402
import run_roggi as R  # noqa: E402
import run_sampler as RS  # noqa: E402
from climx import donor_detr as DD  # noqa: E402
from climx import members as M  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx import sampler as S  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

DIBBLER = {"probs": "kernel", "h": 0.6, "n": 243, "early": 0.5, "taus": [2, 1000]}
TAUS = (2.0, 1000.0)
N_T = 86
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)


# ------------------------------------------------------------------ training cells and tables
def train_cells(stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every 2nd latitude row and every 4th column of the stride-4 grid -> 96 x 18 = 1728 cells.
    Returns flat indices into the stride-4 cell vector, and their (lat, full lon) indices."""
    n_lon = len(range(0, FL.N_LON, stride))
    lat = np.arange(0, MF.NLAT, 2)
    jj = np.arange(0, n_lon, 4)
    flat = (lat[:, None] * n_lon + jj[None]).ravel()
    return flat, np.repeat(lat, len(jj)), np.tile(jj * stride, len(lat))


def region_matrix(lat_idx: np.ndarray, lon_idx: np.ndarray) -> np.ndarray:
    reg = MF.MASK[lat_idx, lon_idx]
    w = np.cos(np.deg2rad(MF.LATS[lat_idx]))
    codes = np.unique(reg[reg >= 0])
    return np.stack([(reg == c) * w for c in codes]).astype(np.float32)


def subset_full(F: dict, cells: np.ndarray) -> dict:
    hist = {v: F["series"][R.SSPS[0]][v].hist[:, :, cells] for v in M.ALL_VARS}
    series = {s: {v: FL.Joined(hist[v], F["series"][s][v].ssp[:, :, cells]) for v in M.ALL_VARS} for s in R.SSPS}
    return {"series": series, "thr": {k: a[:, cells] for k, a in F["thr"].items()},
            "clim": {s: {v: a[:, :, cells] for v, a in cv.items()} for s, cv in F["clim"].items()},
            "truth": {s: {k: a[:, cells] for k, a in tv.items()} for s, tv in F["truth"].items()}}


def donor_table(Fs: dict, ctx: M.FoldContext, pool: S.Pool, workers: int, batch: int = 48) -> np.ndarray:
    """(86, N, 15, C): indices of pool entry i used as the donor of target year t (adjusted to t)."""
    pat = FL.fold_patterns(Fs, ctx)
    fctx = M.FoldContext(ctx.target, ctx.train, ctx.ghat, ctx.so2_target, ctx.gsm, Fs["clim"], pat, pat,
                         ctx.donor_order, ctx.n_hist)
    n = len(pool.u)
    C = Fs["thr"]["tx90"].shape[1]
    tab = np.empty((N_T, n, len(INDEX_ORDER), C), dtype=np.float32)
    M.install_worker_state(Fs["series"], Fs["thr"], np.arange(2015, 2101))
    with mp.get_context("fork").Pool(workers) as wp:
        for b0 in range(0, n, batch):
            rows = np.arange(b0, min(b0 + batch, n))
            specs = S.specs_from_draws(fctx, pool, np.repeat(rows[:, None], N_T, axis=1), aerosol_adjust=False)
            for j, (idx, _) in zip(rows, wp.imap(M.realization_outputs, [(s, None, None) for s in specs])):
                for ki, k in enumerate(INDEX_ORDER):
                    tab[:, j, ki] = idx[k]
    return tab


# ------------------------------------------------------------------ features
def features(ctx: M.FoldContext, pool: S.Pool, f0: np.ndarray | None = None) -> dict[str, np.ndarray]:
    year = 2015 + np.arange(N_T)
    ghat = ctx.ghat
    dg = pool.g[None] - ghat[:, None]
    same = (pool.cal_year[None] == year[:, None]) & pool.ssp[None]
    slope_d = np.array([np.gradient(ctx.gsm[k])[u] for k, u in zip(pool.key, pool.u)]) * 10   # K / decade
    slope_t = np.gradient(ghat) * 10
    so2_t = ctx.so2_target.mean(1)
    cand = np.stack([
        same.astype(np.float64),
        (pool.cal_year[None] - year[:, None]) / 50.0,
        np.broadcast_to((~pool.ssp).astype(np.float64)[None], dg.shape),
        (slope_d[None] - slope_t[:, None]) / 0.3,
        pool.so2.mean(1)[None] - so2_t[:, None],
        np.sqrt(((pool.so2[None] - ctx.so2_target[:, None]) ** 2).mean(2)) - 1.0,
    ], axis=-1)
    if cand.shape[-1] != DD.N_FEAT:
        raise ValueError("feature count does not match the model")
    W = DD.WINDOW
    mem = np.zeros((N_T, 2 * W + 1, DD.MEM_FEAT))
    for t in range(N_T):
        for j, tau in enumerate(range(t - W, t + W + 1)):
            u = min(max(tau, 0), N_T - 1)
            mem[t, j] = [ghat[u] / 3.0, slope_t[u] / 0.3, so2_t[u], (tau - t) / W, t / N_T]
    if f0 is None:
        f0 = np.where(np.arange(N_T) < 3, 0.5, 0.0)   # dibbler's flat early rule
    return {"mem": mem, "cand": cand, "dg": dg, "same": same, "f0": f0}


def to_torch(d: dict, dev: str) -> dict:
    out = {}
    for k, v in d.items():
        t = torch.as_tensor(np.ascontiguousarray(v))
        out[k] = t.to(dev) if t.dtype == torch.bool else t.to(dev, torch.float32)
    return out


# ------------------------------------------------------------------ training
def score(model: DD.DonorDETR, item: dict) -> torch.Tensor:
    p, _ = model(item["mem"], item["cand"], item["dg"], item["same"], item["f0"])
    return DD.expected_region_nnse(p, item["tab"], item["tab2"], item["y"], item["R"], 243)


FREE_ANCHORS = True


def new_model(dev: str) -> DD.DonorDETR:
    return DD.DonorDETR(free_anchors=FREE_ANCHORS).to(dev)


def fit(items: list[dict], lam: float, steps: int, lr: float, seed: int, dev: str) -> DD.DonorDETR:
    torch.manual_seed(seed)
    model = new_model(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        opt.zero_grad()
        loss = 0.0
        for it in items:
            p, o = model(it["mem"], it["cand"], it["dg"], it["same"], it["f0"])
            loss = loss - DD.expected_region_nnse(p, it["tab"], it["tab2"], it["y"], it["R"], 243) / len(items) \
                + lam * (o ** 2).mean() / len(items)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def probs(model: DD.DonorDETR, item: dict) -> np.ndarray:
    p, _ = model(item["mem"], item["cand"], item["dg"], item["same"], item["f0"])
    return p.double().cpu().numpy()


def make_item(Fs: dict, ctx: M.FoldContext, pool: S.Pool, R_: np.ndarray, truth_key: str | None,
              workers: int, cache: Path, tag: str, dev: str, f0: np.ndarray | None = None) -> dict:
    f = cache / f"table_{tag}.npy"
    if f.exists():
        tab = np.load(f)
    else:
        t0 = time.time()
        tab = donor_table(Fs, ctx, pool, workers)
        np.save(f, tab)
        R.log(f"  table {tag} {tab.shape} in {time.time() - t0:.0f}s")
    item = to_torch(features(ctx, pool, f0), dev)
    item["tab"] = torch.as_tensor(tab, device=dev)
    item["tab2"] = item["tab"] ** 2
    item["R"] = torch.as_tensor(R_, device=dev)
    if truth_key is not None:
        y = np.stack([Fs["truth"][truth_key][k] for k in INDEX_ORDER], axis=1)   # (86, 15, C)
        item["y"] = torch.as_tensor(y, device=dev, dtype=torch.float32)
    return item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=",".join(R.SSPS))
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--lam", type=float, default=None, help="fixed lambda (test mode: the LOSO choice)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--out", type=Path, default=Path("outputs/roggi/saiga"))
    ap.add_argument("--tables", type=Path, default=Path("outputs/roggi/saiga/tables"))
    ap.add_argument("--frozen-anchors", action="store_true", help="learn only the residual tilt + start share")
    ap.add_argument("--init", choices=("dibbler", "pangolin"), default="dibbler",
                    help="pangolin: start-share prior = fitted shared-start anchor (fold-aware)")
    args = ap.parse_args()
    global FREE_ANCHORS
    FREE_ANCHORS = not args.frozen_anchors
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    tcache = args.tables
    tcache.mkdir(parents=True, exist_ok=True)
    stride = 4
    n_cells = MF.NLAT * len(range(0, FL.N_LON, stride))
    chunks = [(c, min(c + 864, n_cells)) for c in range(0, n_cells, 864)]
    P = R.prepare(Path("data/lite"))
    F = FL.prepare_full(Path("data/full_cache"), stride, args.workers, chunks, Path("outputs/roggi/full_loso"))
    cells, lat_idx, lon_idx = train_cells(stride)
    Fs = subset_full(F, cells)
    full_truth = F["truth"]  # stride-4 truth of the TRAINING SSPs, for the pangolin anchor fit
    del F
    R_ = region_matrix(lat_idx, lon_idx)
    log_path = args.out / "saiga_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    targets = [R.TEST] if args.test else args.folds.split(",")
    for X in targets:
        train = list(R.SSPS) if args.test else [s for s in R.SSPS if s != X]
        R.log(f"fold {X}: pseudo-targets {train}")
        f0_inner = f0_deploy = None
        if args.init == "pangolin":
            # one anchor fit per fold from its training SSPs (never X); share for m same-year donors.
            # Inner pools hold len(train) - 1 SSPs, the deploy pool len(train).
            c = S.anchor_correlations({s: full_truth[s] for s in train})
            rho0, r = S.fit_anchor_decay(c["rho"])
            pad = lambda fr: np.concatenate([fr, np.zeros(N_T - len(fr))])  # noqa: E731
            f0_inner = pad(S.anchor_fracs(rho0, r, len(train) - 1, c["null_sd"]))
            f0_deploy = pad(S.anchor_fracs(rho0, r, len(train), c["null_sd"]))
            R.log(f"  pangolin prior: rho0={rho0:.3f} r={r:.2f} f2015 inner={f0_inner[0]:.3f} deploy={f0_deploy[0]:.3f}")
        inner = {}
        for s in train:
            ctx, _ = R.fold_context(P, s, [o for o in train if o != s], TAUS)
            pool = S.build_pool(ctx, P["so2"])
            inner[s] = make_item(Fs, ctx, pool, R_, s, args.workers, tcache, f"{X}_inner_{s}", dev, f0_inner)
            p_dib, _ = RS.arm_probs(DIBBLER, ctx, pool, P)
            if f0_inner is not None:
                p_dib = S.anchor_rule(RS.arm_probs({k: v for k, v in DIBBLER.items() if k != "early"}, ctx, pool, P)[0],
                                      pool, np.arange(2015, 2101), f0_inner)
            with torch.no_grad():
                p0 = probs(new_model(dev), inner[s])
                s_dib = DD.expected_region_nnse(torch.as_tensor(p_dib, device=dev, dtype=torch.float32),
                                                inner[s]["tab"], inner[s]["tab2"], inner[s]["y"], inner[s]["R"], 243)
                s_init = score(new_model(dev), inner[s])
            R.log(f"  init check {s}: max|p0 - p_dibbler| = {np.abs(p0 - p_dib).max():.2e}, "
                  f"expected score dibbler {s_dib.item():.4f} vs init {s_init.item():.4f}")
        entry = {"train": train}
        if args.lam is None:
            sel = {}
            base = {s: score(new_model(dev), inner[s]).item() for s in train}
            for lam in LAMBDAS:
                gains = []
                for a in train:
                    b = [o for o in train if o != a][0]
                    m = fit([inner[a]], lam, args.steps, args.lr, args.seed, dev)
                    with torch.no_grad():
                        gains.append(score(m, inner[b]).item() - base[b])
                sel[lam] = {"cross_gains": gains, "mean": float(np.mean(gains))}
                R.log(f"  lambda {lam:g}: cross gains {np.round(gains, 4).tolist()} mean {np.mean(gains):+.4f}")
            lam = max(sel, key=lambda k: sel[k]["mean"])
            entry["selection"] = {str(k): v for k, v in sel.items()}
        else:
            lam = args.lam
        entry["lam"] = lam
        model = fit(list(inner.values()), lam, args.steps, args.lr, args.seed, dev)
        with torch.no_grad():
            entry["train_scores"] = {s: score(model, inner[s]).item() for s in train}
            entry["train_scores_init"] = {s: score(new_model(dev), inner[s]).item() for s in train}
        torch.save(model.state_dict(), args.out / f"model_{X}.pt")
        # deploy on X's own pool
        ctx_x, _ = R.fold_context(P, X, train, TAUS)
        pool_x = S.build_pool(ctx_x, P["so2"])
        item_x = to_torch(features(ctx_x, pool_x, f0_deploy), dev)
        p_x = probs(model, item_x)
        p_x = p_x / p_x.sum(1, keepdims=True)
        np.savez(args.out / f"probs_{X}.npz", p=p_x, key=np.array(pool_x.key), u=pool_x.u)
        entry["distinct_per_year"] = float((p_x > 1e-4).sum(1).mean())
        entry["share_2015_same_year"] = float(p_x[0][features(ctx_x, pool_x)["same"][0]].sum())
        if not args.test:  # diagnostic only: expected held-out score on the training cells
            dX = make_item(Fs, ctx_x, pool_x, R_, X, args.workers, tcache, f"{X}_deploy", dev, f0_deploy)
            p_dib, _ = RS.arm_probs(DIBBLER, ctx_x, pool_x, P)
            if f0_deploy is not None:  # the init reference is pangolin, not dibbler
                p_dib = S.anchor_rule(RS.arm_probs({k: v for k, v in DIBBLER.items() if k != "early"}, ctx_x, pool_x, P)[0],
                                      pool_x, np.arange(2015, 2101), f0_deploy)
                with torch.no_grad():
                    entry["init_vs_reference_maxdiff"] = float(np.abs(probs(new_model(dev), dX) - p_dib).max())
            with torch.no_grad():
                sd = DD.expected_region_nnse(torch.as_tensor(p_dib, device=dev, dtype=torch.float32),
                                             dX["tab"], dX["tab2"], dX["y"], dX["R"], 243).item()
                sm = DD.expected_region_nnse(torch.as_tensor(p_x, device=dev, dtype=torch.float32),
                                             dX["tab"], dX["tab2"], dX["y"], dX["R"], 243).item()
            ref = "dibbler" if f0_deploy is None else "pangolin"
            entry["heldout_expected"] = {ref: sd, "model": sm}
            R.log(f"  held-out expected (train cells): {ref} {sd:.4f} model {sm:.4f} ({sm - sd:+.4f})")
            del dX
        log[X] = entry
        log_path.write_text(json.dumps(log, indent=1, default=float))
        R.log(f"fold {X}: lam={lam:g} train {entry['train_scores']} (init {entry['train_scores_init']}) "
              f"distinct/yr {entry['distinct_per_year']:.0f} share2015 {entry['share_2015_same_year']:.3f}")
        del inner
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
