"""Block-level Optuna search for mvx components on cheap IN-SAMPLE recon objectives (experiments/mvx/OPTUNA.md).

Never touches the held-out fold. Everything is inside fold ssp126's training data, as an inner leave-one-out:
fit on hist + ssp585, evaluate against ssp370's daily truth (a training SSP of fold ssp126).

  occ   offline occurrence chain (the mc2/mc3/oyd sim of src/climx/mvx.py, re-implemented vectorized over cells):
        params order {2, 3}, oyd strength [0, 1] (year effect on dry-last states), Beta prior pseudo-days [1, 20],
        transitions per season | month.
        objective = CDD/CDD_mc2 + K_CWD * CWD/CWD_mc2 + LAM_SD * SDPEN/SDPEN_mc2
          CDD, CWD = median over cells of |climatological bias| (sim mean over years x realizations - truth mean)
          SDPEN    = mean over {CDD, CWD} of the median over cells of |log(interannual sd sim / truth)|
  tail  qsnk<K>i pr marginal with the _ptl exponential tail (xq on), iid wet ranks:
        params ptl threshold [0.95, 0.99], tail-scale multiplier [0.8, 1.2], K [45, 150], bandwidth multiplier
        [0.6, 2.0]. objective = mean over {2015-39, 2075-2100} x {p90, p99, p99.9} of the median over cells of
        |log(sim / truth wet-day quantile)|. The donor pool excludes ssp370's own rows (hist + ssp585 only).

  uv run python scripts/mvx_optuna.py run --block occ --n-trials 60 --workers 5
  uv run python scripts/mvx_optuna.py best --block occ          # top 3 -> outputs/mvx/optuna/<block>_best.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from climx import mvx as M  # noqa: E402
from climx.members import MONTH_OF_DOY  # noqa: E402

WORK = Path.cwd()             # data / outputs relative to the repo root (the code may run from a snapshot)
OUT = WORK / "outputs/mvx/optuna"
CACHE = WORK / "outputs/tformer/cache"
EVAL_KEY = "ssp370"            # training SSP of fold ssp126: in-sample analysis target
STUDY_VERSION = "v1"
K_CWD, LAM_SD = 1.0, 1.0       # occ objective weights
OCC_STRIDE, OCC_R = 8, 5       # cells ::8 (871), realizations per trial
TAIL_CELLS, TAIL_R = 128, 4
SEED = 20261130

_D: dict = {}                  # per-process data (loaded in the parent before fork)


# ------------------------------------------------------------------ occ block
def occ_load() -> None:
    ld = lambda k: np.asarray(np.load(CACHE / f"daily_{k}_pr.npy", mmap_mode="r")[..., ::OCC_STRIDE])  # noqa: E731
    H, S5, S3 = ld("hist"), ld("ssp585"), ld(EVAL_KEY)
    _D["occ"] = {"blocks": [H, np.concatenate([H[-1:], S5])], "T": S3 >= 1.0, "S3": S3}


def _stat_wf(p: np.ndarray) -> np.ndarray:
    return M.chain_wet_fraction(p)


def _maxrun(x: np.ndarray) -> np.ndarray:
    run = np.zeros(x.shape[1:])
    best = np.zeros(x.shape[1:])
    for t in range(x.shape[0]):
        run = np.where(x[t], run + 1, 0)
        best = np.maximum(best, run)
    return best


def occ_eval(order: int, oyd: float, prior: float, trans: str, seed: int = 0) -> dict:
    from scipy.ndimage import uniform_filter1d
    from scipy.special import expit, logit
    D = _D["occ"]
    T, S3 = D["T"], D["S3"]
    C = S3.shape[-1]
    nq = 2 ** order
    SEM = M.SEASON_OF_MONTH
    grp_doy = M.SEASON_OF_DOY if trans == "season" else MONTH_OF_DOY
    G = 4 if trans == "season" else 12
    k, n = np.zeros((G, nq, C)), np.zeros((G, nq, C))
    for b in D["blocks"]:
        w = (b >= 1).reshape(-1, C)
        ge = np.tile(grp_doy, b.shape[0])[order:]
        st = sum((w[j:len(w) - order + j].astype(np.int64) << (order - 1 - j)) for j in range(order))
        y = w[order:]
        for g in range(G):
            mg = ge == g
            for q in range(nq):
                m = st[mg] == q
                n[g, q] += m.sum(0)
                k[g, q] += (m & y[mg]).sum(0)
    wf = k.sum(1, keepdims=True) / np.maximum(n.sum(1, keepdims=True), 1.0)
    L = logit(np.clip((k + prior * wf) / (n + prior), 1e-4, 1 - 1e-4))
    Lm = np.moveaxis((L[SEM] if G == 4 else L).astype(np.float64), 1, -1)          # (12, C, nq)
    sdy = None
    if oyd > 0:
        res = []
        for b in D["blocks"]:
            mw = np.stack([(b[:, MONTH_OF_DOY == m] >= 1).mean(1) for m in range(12)], 1)
            lw = logit(np.clip(mw, 0.5 / 30, 1 - 0.5 / 30))
            res.append(lw - uniform_filter1d(lw, 21, axis=0, mode="nearest"))
        res = np.concatenate(res)
        sdy = oyd * np.stack([res[:, SEM == s].mean(1).std(0) for s in range(4)])  # (4, C)
    em = ((np.arange(nq) & 1) == 0).astype(np.float64)                              # dry-last states only (oyd)

    def shift(target: np.ndarray, s_m: np.ndarray | None) -> np.ndarray:
        lo, hi = np.full(target.shape, -20.0), np.full(target.shape, 20.0)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if s_m is None:
                f = _stat_wf(expit(Lm + mid[..., None]))
            else:
                f = sum(wq / np.sqrt(np.pi) * _stat_wf(expit(Lm + mid[..., None] + (np.sqrt(2) * s_m * x)[..., None] * em))
                        for x, wq in zip(M.GH_X, M.GH_W))
            up = f < target
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    # anchor: smoothed realized monthly wet fraction of the target (stand-in for the marginal's forced wet probability)
    wfy = uniform_filter1d(np.stack([(S3[:, MONTH_OF_DOY == m] >= 1).mean(1) for m in range(12)], 1), 21, axis=0,
                           mode="nearest")
    rng = np.random.default_rng([SEED, seed])
    ci = np.arange(C)[None]
    state = np.zeros((OCC_R, C), np.int64)
    Y = S3.shape[0]
    Wt = np.zeros((Y, 365, OCC_R, C), bool)
    for yy in range(Y):
        Ls = Lm + shift(np.clip(wfy[yy], 1e-3, 0.999), None if sdy is None else sdy[SEM])[..., None]
        eta = (rng.standard_normal((4, OCC_R, C)) * sdy[:, None, :]) if sdy is not None else np.zeros((4, OCC_R, C))
        for d in range(365):
            lg = Ls[MONTH_OF_DOY[d]][ci, state] + eta[M.SEASON_OF_DOY[d]] * em[state]
            w = rng.random((OCC_R, C)) < expit(lg)
            Wt[yy, d] = w
            state = ((state << 1) & (nq - 1)) + w
    out = {"wetfrac_sim": float(Wt.mean()), "wetfrac_truth": float(T.mean())}
    for lab, ts, ss in (("cdd", ~T, ~Wt), ("cwd", T, Wt)):
        rt = np.stack([_maxrun(ts[y]) for y in range(Y)])                           # (Y, C)
        rs = np.stack([_maxrun(ss[y]) for y in range(Y)])                           # (Y, R, C)
        bias = rs.mean((0, 1)) - rt.mean(0)
        sd_s, sd_t = rs.std(0).mean(0), rt.std(0)
        out[f"{lab}_absbias"] = float(np.median(np.abs(bias)))
        out[f"{lab}_signed"] = float(bias.mean())
        out[f"{lab}_sdpen"] = float(np.median(np.abs(np.log((sd_s + 0.1) / (sd_t + 0.1)))))
    out["sdpen"] = 0.5 * (out["cdd_sdpen"] + out["cwd_sdpen"])
    return out


def occ_baseline() -> dict:
    p = OUT / "occ_baseline_mc2.json"
    if p.exists():
        return json.loads(p.read_text())
    b = occ_eval(2, 0.0, 4.0, "season")
    p.write_text(json.dumps(b, indent=1))
    return b


def occ_objective(c: dict, base: dict) -> float:
    return (c["cdd_absbias"] / base["cdd_absbias"] + K_CWD * c["cwd_absbias"] / base["cwd_absbias"]
            + LAM_SD * c["sdpen"] / base["sdpen"])


def occ_suggest(trial) -> dict:
    return {"order": trial.suggest_categorical("order", [2, 3]),
            "oyd": trial.suggest_float("oyd", 0.0, 1.0),
            "prior": trial.suggest_float("prior", 1.0, 20.0, log=True),
            "trans": trial.suggest_categorical("trans", ["season", "month"])}


def occ_flags(p: dict) -> str:
    s = f"--occ mc{p['order']} --occ-prior {p['prior']:.3g}"
    if p["oyd"] > 0:
        s += f" --occ-year {p['oyd']:.2g} --occ-year-dry"
    if p["trans"] == "month":
        s += "  # NOTE: month transitions are not wired in run_mvx yet"
    return s


# ------------------------------------------------------------------ tail block
def tail_load() -> None:
    import torch
    import run_mvx as RM
    import run_roggi as R
    import run_tformer as RT
    from climx import tformer_data as TD
    RT.CAL364 = True
    RT.GMT_TARGET = "gsm"
    RT.GMT_TAG += "_gmtsm21"
    P = R.prepare(WORK / "data/lite")
    F = RT.Fold("ssp126", CACHE, WORK / "data/full_cache", P, torch.device("cpu"), False)
    if EVAL_KEY not in F.train:
        raise AssertionError("leak guard: the tail target must be a training SSP of the fold")
    curves, _, _ = RM.qsh_curves(F, [EVAL_KEY, "ssp585"], "direct")
    cols = np.arange(0, F.n_cells, 8)[::6][:TAIL_CELLS]
    cs = {k: np.ascontiguousarray(c[..., cols]) for k, c in curves.items()}
    ld = lambda f: {v: np.asarray(np.load(CACHE / f"daily_{f}_{v}.npy", mmap_mode="r")[..., cols])  # noqa: E731
                    for v in ("tas", "tasmax", "tasmin", "pr")}
    H, S5 = ld("hist"), ld("ssp585")
    # donor pool WITHOUT the evaluation SSP's own rows (hist rows use the eval key's curves: identical hist part)
    pool = [(EVAL_KEY, u, float(F.ghat[EVAL_KEY][u]), {v: a[u] for v, a in H.items()}) for u in range(RM.N_HIST)]
    pool += [("ssp585", RM.N_HIST + i, float(F.ghat["ssp585"][RM.N_HIST + i]), {v: a[i] for v, a in S5.items()})
             for i in range(RM.N_FUT)]
    truth = np.asarray(np.load(CACHE / f"daily_{EVAL_KEY}_pr.npy", mmap_mode="r")[..., cols])
    _D["tail"] = {"curves": cs, "ghat": F.ghat, "pool": pool, "truth": truth, "TD": TD, "n_hist": RM.N_HIST}


PERIODS = (("2015-2039", slice(0, 25)), ("2075-2100", slice(61, 86)))
QS = (90, 99, 99.9)


def _wq(a: np.ndarray, p: float) -> np.ndarray:
    return np.nanpercentile(np.where(a >= 1, a, np.nan).reshape(-1, a.shape[-1]), p, axis=0)


def tail_eval(p0: float, scale: float, K: int, hmult: float, seed: int = 0) -> dict:
    D = _D["tail"]
    M.PTL_P0, M.PTL_SCALE, M.QSNK_H_MULT, M.QSE_XQ = p0, scale, hmult, True
    mg = M.QSNKIMarginal(D["curves"], D["ghat"], D["pool"], D["TD"].TEMP_LEVELS, D["TD"].PR_LEVELS, "direct", k=K)
    mg.ptl, mg.pdx = True, False
    rng = np.random.default_rng([SEED, seed])
    C = D["truth"].shape[-1]
    sims = []
    for y in range(D["truth"].shape[0]):
        z = rng.standard_normal((365, M.NV, TAIL_R, C)).astype(np.float32)
        sims.append(mg.to_value(EVAL_KEY, D["n_hist"] + y, z, wet=np.ones((365, TAIL_R, C), bool), slots="pr")["pr"])
    S_ = np.stack(sims)
    out, terms = {}, []
    for lab, ys in PERIODS:
        for p in QS:
            r = _wq(S_[ys], p) / _wq(D["truth"][ys], p)
            out[f"ratio_{lab}_p{p}"] = float(np.median(r))
            out[f"abslog_{lab}_p{p}"] = float(np.median(np.abs(np.log(r))))
            terms.append(out[f"abslog_{lab}_p{p}"])
    out["objective_terms_mean"] = float(np.mean(terms))
    return out


def tail_suggest(trial) -> dict:
    return {"p0": trial.suggest_float("p0", 0.95, 0.99),
            "scale": trial.suggest_float("scale", 0.8, 1.2),
            "K": trial.suggest_int("K", 45, 150, step=5),
            "hmult": trial.suggest_float("hmult", 0.6, 2.0, log=True)}


def tail_flags(p: dict) -> str:
    return (f"--ptl --ptl-p0 {p['p0']:.3f} --ptl-scale {p['scale']:.3g} --marg-pr qsnk{p['K']}i "
            f"--qsnk-h {p['hmult']:.3g}")


# ------------------------------------------------------------------ driver
BLOCKS = {
    "occ": {"load": occ_load, "suggest": occ_suggest, "flags": occ_flags,
            "baseline": [{"order": 2, "oyd": 0.0, "prior": 4.0, "trans": "season"},
                         {"order": 3, "oyd": 0.5, "prior": 4.0, "trans": "season"}]},
    "tail": {"load": tail_load, "suggest": tail_suggest, "flags": tail_flags,
             "baseline": [{"p0": 0.98, "scale": 1.0, "K": 90, "hmult": 1.0}]},
}


def storage() -> str:
    return f"sqlite:///{OUT / 'mvx_optuna.db'}"


def _worker(block: str, n_trials: int, wid: int) -> None:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=f"{block}_{STUDY_VERSION}", storage=storage(), direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED + wid, n_startup_trials=10),
                                load_if_exists=True)
    base = occ_baseline() if block == "occ" else None
    log = OUT / f"{block}_trials.jsonl"

    def objective(trial) -> float:
        p = BLOCKS[block]["suggest"](trial)
        t0 = time.time()
        if block == "occ":
            c = occ_eval(p["order"], p["oyd"], p["prior"], p["trans"], seed=trial.number)
            obj = occ_objective(c, base)
        else:
            c = tail_eval(p["p0"], p["scale"], p["K"], p["hmult"], seed=trial.number)
            obj = c["objective_terms_mean"]
        for k_, v in c.items():
            trial.set_user_attr(k_, v)
        rec = {"block": block, "study": study.study_name, "trial": trial.number, "worker": wid, "params": p,
               "objective": obj, "components": c, "sec": round(time.time() - t0, 1),
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{rec['time']}] {block} trial {trial.number} w{wid} obj {obj:.4f} {p} ({rec['sec']}s)", flush=True)
        return obj

    study.optimize(objective, n_trials=n_trials)


def cmd_run(args: argparse.Namespace) -> None:
    import optuna
    OUT.mkdir(parents=True, exist_ok=True)
    BLOCKS[args.block]["load"]()                     # parent loads once; fork workers share it
    if args.block == "occ":
        print("occ baseline (mc2):", occ_baseline(), flush=True)
    study = optuna.create_study(study_name=f"{args.block}_{STUDY_VERSION}", storage=storage(), direction="minimize",
                                load_if_exists=True)
    if len(study.trials) == 0:
        for p in BLOCKS[args.block]["baseline"]:
            study.enqueue_trial(p)
    per = int(np.ceil(args.n_trials / args.workers))
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_worker, args=(args.block, per, w)) for w in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode]
    if bad:
        raise RuntimeError(f"worker exit codes {bad}")
    cmd_best(args)


def cmd_best(args: argparse.Namespace) -> None:
    import optuna
    study = optuna.load_study(study_name=f"{args.block}_{STUDY_VERSION}", storage=storage())
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    top = [{"rank": i + 1, "trial": t.number, "objective": t.value, "params": t.params,
            "components": t.user_attrs, "run_mvx_flags": BLOCKS[args.block]["flags"](t.params)}
           for i, t in enumerate(done[:3])]
    (OUT / f"{args.block}_best.json").write_text(json.dumps(top, indent=1))
    print(f"{args.block}: {len(done)} complete trials; top 3:")
    for r in top:
        print(f"  #{r['rank']} trial {r['trial']} obj {r['objective']:.4f} {r['params']} -> {r['run_mvx_flags']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "best"])
    ap.add_argument("--block", choices=sorted(BLOCKS), required=True)
    ap.add_argument("--n-trials", type=int, default=60)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    {"run": cmd_run, "best": cmd_best}[args.cmd](args)


if __name__ == "__main__":
    main()
