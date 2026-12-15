"""Optuna search over the `analog` pipeline's pr knobs, for the pr field of the field-level hybrid (2026-12-05).

The hybrid takes temperature fields from the submitted qdm arm and the pr field from analog, so only analog's pr
indices (Rx5day CDD CWD R95p SDII R10mm) matter. Search mode renders pr only (run_analog.fit_render(pr_only=True)).

Honesty guard (there are only 3 LOSO folds):
  search  = folds ssp126 + ssp370, on every 4th stride-4 land cell (offset 0) and 40 realizations (cost: a full-cell
          160-realization fold takes ~1 h; a search trial ~1/8 of that);
  confirm = the best trials re-run with the normal pipeline on all cells and all 3 folds; ssp585 and the other cells
            never enter the objective.
objective = mean over the 2 search folds of the mean region-score (nNSE) of the 6 pr indices on the search cells.
Trial 0 is analog v2 (`_gtb21`) defaults, the reference.

  uv run python scripts/analog_optuna.py run --n-trials 30 --workers 14
  uv run python scripts/analog_optuna.py best
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_analog as RA  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import metric_full as MF  # noqa: E402

PR_INDICES = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
SEARCH_FOLDS = ("ssp126", "ssp370")
OUT = Path("outputs/tformer/optuna_analog")
COLS = np.arange(0, 288, 4)


def base_args(workers: int) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    RA.add_args(ap)
    a = ap.parse_args(["--gmt", "twobox-sm21", "--workers", str(workers)])
    a.gmt_taus = tuple(a.gmt_taus)
    return a


class FoldData:
    """Search-cell inputs of one LOSO fold, loaded once: training stats/daily on the subset, thresholds, truth."""

    def __init__(self, fold: str, a: argparse.Namespace, parity: int | None, every: int = 2):
        self.fold = fold
        self.train = [s for s in RA.SSPS if s != fold]
        z = np.load(a.cache / "cells.npz")
        n_all = len(z["land_idx"])
        self.sel = np.arange(n_all) if parity is None else np.arange(parity, n_all, every)
        self.pos = z["land_idx"][self.sel]                     # positions in the stride-4 flat grid
        self.stats = {}
        for k in ["hist"] + self.train:
            st = RA.key_stats(a.cache, k, n_all, n_all)
            self.stats[k] = {name: np.ascontiguousarray(v[..., self.sel]) for name, v in st.items()}
        self.daily = {k: {v: np.ascontiguousarray(arr[..., self.sel]) for v, arr in RA.load_daily(a.cache, k).items()}
                      for k in ["hist"] + self.train}
        thr = np.load(RT.FULL_LOSO / "thr_stride4.npz")
        self.thr = {k: thr[k][:, self.pos] for k in thr.files}
        tr = np.load(RT.FULL_LOSO / f"truth_{fold}_stride4.npz")
        self.truth = {k: tr[k][:, self.pos] for k in PR_INDICES}

    def score(self, pred: dict[str, np.ndarray]) -> dict[str, float]:
        out = {}
        for k in PR_INDICES:
            nn, val = MF.cell_nnse(self.truth[k], pred[k].astype(np.float64))
            full_nn = np.full(MF.NLAT * len(COLS), np.nan)
            full_val = np.zeros(MF.NLAT * len(COLS), bool)
            full_nn[self.pos], full_val[self.pos] = nn, val
            out[k] = MF.region_score(full_nn, full_val, COLS)
        return out


def evaluate(a: argparse.Namespace, data: dict[str, FoldData]) -> dict:
    res = {}
    for f, D in data.items():
        t0 = time.time()
        S = RA.forcing_state(a, f, D.train)
        stats = {k: dict(v) for k, v in D.stats.items()}          # fit_render clears its stats dict
        pred, _ = RA.fit_render(a, S, stats, D.daily, D.thr, len(D.sel), t0, pr_only=True)
        res[f] = D.score(pred)
        RT.log(f"  {f}: pr mean {np.mean(list(res[f].values())):.5f} ({time.time() - t0:.0f}s)")
    res["objective"] = float(np.mean([np.mean(list(res[f].values())) for f in data]))
    return res


def apply(a: argparse.Namespace, p: dict) -> argparse.Namespace:
    b = argparse.Namespace(**vars(a))
    for k, v in p.items():
        setattr(b, k, v)
    return b


DEFAULTS = {"q_strength": 0.8, "pr_center": 0.5, "pr_extra": 0.3, "w_tau": 1.5, "same_share": 0.6,
            "same_tau": 1.5, "hist_from": 1933, "resid_tau": 3.0, "hard_months": False}


def suggest(trial) -> dict:
    return {"q_strength": trial.suggest_float("q_strength", 0.4, 1.2),
            "pr_center": trial.suggest_float("pr_center", 0.0, 1.0),
            "pr_extra": trial.suggest_float("pr_extra", 0.0, 1.0),
            "w_tau": trial.suggest_float("w_tau", 0.3, 4.0, log=True),
            "same_share": trial.suggest_float("same_share", 0.0, 0.9),
            "same_tau": trial.suggest_float("same_tau", 0.5, 6.0, log=True),
            "hist_from": trial.suggest_int("hist_from", 1850, 1980, step=10),
            "resid_tau": trial.suggest_float("resid_tau", 0.0, 10.0),
            "hard_months": trial.suggest_categorical("hard_months", [False, True])}


def cmd_run(args: argparse.Namespace) -> None:
    import optuna
    OUT.mkdir(parents=True, exist_ok=True)
    RT.CAL364 = True
    a = base_args(args.workers)
    a.k = args.k               # fewer realizations in the search (cost); the confirmation uses the default 160
    t0 = time.time()
    data = {f: FoldData(f, a, parity=0, every=args.every) for f in SEARCH_FOLDS}
    RT.log(f"search data loaded: {len(data[SEARCH_FOLDS[0]].sel)} cells/fold ({time.time() - t0:.0f}s)")
    study = optuna.create_study(study_name="analog_pr", direction="maximize", load_if_exists=True,
                                storage=f"sqlite:///{OUT / 'study.db'}",
                                sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8))
    if not study.trials:
        study.enqueue_trial(DEFAULTS)
    log_f = OUT / "trials.jsonl"

    def objective(trial) -> float:
        p = suggest(trial)
        RT.log(f"trial {trial.number}: {p}")
        r = evaluate(apply(a, p), data)
        with log_f.open("a") as fh:
            fh.write(json.dumps({"trial": trial.number, "params": p, **r}, default=float) + "\n")
        RT.log(f"trial {trial.number}: objective {r['objective']:.5f} (best so far "
               f"{max([r['objective']] + [t.value for t in study.trials if t.value is not None]):.5f})")
        return r["objective"]

    study.optimize(objective, n_trials=args.n_trials)


def cmd_best(args: argparse.Namespace) -> None:
    import optuna
    study = optuna.load_study(study_name="analog_pr", storage=f"sqlite:///{OUT / 'study.db'}")
    done = sorted([t for t in study.trials if t.value is not None], key=lambda t: -t.value)
    ref = next((t.value for t in study.trials if t.number == 0 and t.value is not None), None)
    for t in done[:5]:
        d = f" Δ vs defaults {t.value - ref:+.5f} (hybrid Δ ≈ {(t.value - ref) * 6 / 15:+.5f})" if ref is not None else ""
        print(f"trial {t.number}: {t.value:.5f}{d}  {t.params}")
    (OUT / "best.json").write_text(json.dumps([{"trial": t.number, "value": t.value, "params": t.params}
                                               for t in done[:3]], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "best"])
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--every", type=int, default=4, help="search on every N-th stride-4 land cell (offset 0)")
    ap.add_argument("--k", type=int, default=40, help="realizations per target year in the search")
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_best(args)


if __name__ == "__main__":
    main()
