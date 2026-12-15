"""Compliant single-emulator arms (forcing-dependent donor-year sampler), LOSO on the lite grid.

Every arm is ONE emulator: realizations = independent draws, indices averaged unweighted.
Arms (rare-animal names; see experiments/roggi/JOURNAL.md):
  takahe      kNN-27 GMT match, 27 draws, GMT-delta adjust                   (control = old donor_pool@27)
  quoll       kNN-81, 81 draws
  olm-h*      Gaussian GMT kernel (h K), 81 draws
  solenodon   quoll + local-SO2 term in the deterministic adjustment
  kagu        quoll + aerosol-pattern similarity reweighting of the draw probabilities
  tuatara     ROGII drift-trellis posterior as the draw distribution, 81 draws
  hirola-f*   quoll + 2015-2017 same-calendar-year draws (fraction f)
Extra arms can be given as JSON on the command line (--arms).

Usage: uv run python scripts/run_sampler.py [--seeds 0] [--arms '{"name": {...}}']
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
from climx import members as M  # noqa: E402
from climx import sampler as S  # noqa: E402

DEFAULT_ARMS = {
    "takahe": {"probs": "knn", "k": 27, "n": 27},
    "quoll": {"probs": "knn", "k": 81, "n": 81},
    "olm-h0.1": {"probs": "kernel", "h": 0.1, "n": 81},
    "olm-h0.2": {"probs": "kernel", "h": 0.2, "n": 81},
    "olm-h0.4": {"probs": "kernel", "h": 0.4, "n": 81},
    "solenodon": {"probs": "knn", "k": 81, "n": 81, "aer_adjust": True},
    "kagu": {"probs": "knn", "k": 81, "n": 81, "aer_reweight": 1.0},
    "tuatara": {"probs": "trellis", "n": 81},
    "hirola-f0.5": {"probs": "knn", "k": 81, "n": 81, "early": 0.5},
    "hirola-f1.0": {"probs": "knn", "k": 81, "n": 81, "early": 1.0},
}


def arm_probs(cfg: dict, ctx: M.FoldContext, pool: S.Pool, P: dict) -> tuple[np.ndarray, dict]:
    info: dict = {}
    if cfg["probs"] == "knn":
        p = S.knn_probs(pool, ctx.ghat, cfg["k"])
    elif cfg["probs"] == "kernel":
        p = S.kernel_probs(pool, ctx.ghat, cfg["h"])
    elif cfg["probs"] == "trellis":
        mu = M.pscale_means(ctx, with_aerosol=True)
        scale = np.concatenate([P["ann_sd"]["tas"], P["ann_sd"]["pr"]])
        expected = np.concatenate([mu["tas"].mean(1), mu["pr"].mean(1)], axis=1) / scale
        p, info = S.trellis_probs(ctx, pool, expected, scale, window=cfg.get("window", 4))
    elif cfg["probs"] == "file":  # precomputed draw probabilities (e.g. the saiga decoder), per fold
        z = np.load(cfg["path"].format(target=ctx.target))
        if [str(k) for k in z["key"]] != list(pool.key) or not np.array_equal(z["u"], pool.u):
            raise ValueError("probability file was built for a different pool")
        p = z["p"]
    else:
        raise ValueError(f"unknown probs {cfg['probs']}")
    if cfg.get("aer_reweight"):
        p = S.aerosol_reweight(p, pool, ctx.so2_target, cfg["aer_reweight"])
    if cfg.get("early"):
        p = S.early_year_rule(p, pool, np.arange(2015, 2101), cfg["early"])
    info["distinct_per_year"] = float((p > 1e-6).sum(axis=1).mean())
    return p, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lite"))
    ap.add_argument("--out", type=Path, default=Path("outputs/roggi"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--arms", type=str, default=None, help="JSON dict of arms (replaces defaults)")
    ap.add_argument("--hard-cells", type=Path, default=Path("experiments/roggi/hard_cells.json"))
    args = ap.parse_args()
    arms = json.loads(args.arms) if args.arms else DEFAULT_ARMS
    seeds = [int(s) for s in args.seeds.split(",")]
    cache = args.out / "cache_sampler"
    cache.mkdir(parents=True, exist_ok=True)

    P = R.prepare(args.data)
    M.install_worker_state(P["series"], P["thr"], np.arange(2015, 2101))
    pool_mp = mp.get_context("fork").Pool(args.workers)
    hard = np.zeros(216, bool)
    hard[json.loads(args.hard_cells.read_text())["cells_flat"]] = True
    hard = hard.reshape(R.SHAPE)

    folds = list(R.SSPS) + [R.TEST]
    ctx_cache: dict = {}

    def ctx_pool(f: str, taus: tuple[float, float]) -> tuple[M.FoldContext, S.Pool]:
        if (f, taus) not in ctx_cache:
            c = R.fold_context(P, f, [s for s in R.SSPS if s != f], taus)[0]
            ctx_cache[(f, taus)] = (c, S.build_pool(c, P["so2"]))
        return ctx_cache[(f, taus)]
    res_path = args.out / "sampler_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    for name, cfg in arms.items():
        for seed in seeds:
            tag = f"{name}@s{seed}"
            t0 = time.time()
            per, infos = {}, {}
            for f in folds:
                ctx, pool = ctx_pool(f, tuple(cfg.get("taus", (4.0, 100.0))))
                p, info = arm_probs(cfg, ctx, pool, P)
                specs = S.specs_from_draws(ctx, pool, S.draw(p, cfg["n"], seed), cfg.get("aer_adjust", False))
                out = R.run_member(pool_mp, cache, f"{f}_{name}_s{seed}", specs)
                infos[f] = info
                if f == R.TEST:
                    np.savez_compressed(args.out / f"test_{R.TEST}_lite_{name}_s{seed}.npz", **out["idx"])
                    continue
                s = R.score(out["idx"], P["truth_idx"][f], P["lat"], hard)
                per[f] = {"score": s["score"], "hard": s["hard"], "typical": s["typical"],
                          "per_index": s["per_index"]}
            sc = [per[f]["score"] for f in R.SSPS]
            results[tag] = {"cfg": cfg, "seed": seed, "folds": per, "info": infos,
                            "mean": float(np.mean(sc)), "std": float(np.std(sc)),
                            "hard": float(np.mean([per[f]["hard"] for f in R.SSPS])),
                            "typical": float(np.mean([per[f]["typical"] for f in R.SSPS]))}
            res_path.write_text(json.dumps(results, default=float, indent=1))
            r = results[tag]
            R.log(f"{tag:22s} mean={r['mean']:.4f} ±{r['std']:.4f}  " + " ".join(f"{f[3:]}={per[f]['score']:.4f}" for f in R.SSPS)
                  + f"  hard={r['hard']:.4f} typ={r['typical']:.4f}  distinct/yr={infos['ssp370']['distinct_per_year']:.0f}"
                  + f"  ({time.time() - t0:.0f}s)")
    pool_mp.close()


if __name__ == "__main__":
    main()
