"""N-01 / N-05: constant-share realization mixtures of v13 with every saved LOSO pipeline, and realization scaling.

Analysis only, on saved held-out index maps (no training, no submission).

Mixture identity (ruling 757704): indices are computed per realization and averaged without weights, so mixing
realizations of A and B at share s gives the index map s*A + (1-s)*B exactly. With eA = A - truth, eB = B - truth,
the per-cell MSE of the mixture is a quadratic in s:
    mse(s) = s^2 <eA^2> + 2 s (1-s) <eA eB> + (1-s)^2 <eB^2>          (<.> = mean over years)
and the truth variance (hence the nNSE validity mask and the region weights) does not depend on the prediction.
So the region-wise nNSE of every index is a fixed linear functional of the cell nNSE map, and every share of every
mixture is scored from three moment maps per index. The analytic score is checked against full_loso.FL.score.

Modes (s = share of v13 realizations; s=1 is v13 alone):
  all    : every field mixed (realization i is all-A or all-B)
  prOnly : T from v13 in every realization, pr from A in share s and from B in 1-s   (field-level combination)
  TOnly  : pr from v13 in every realization, T from A in share s and from B in 1-s
The share is picked leave-one-fold-out: argmax of the mean score over the two other folds, scored on the held-out one.

N-05: runs that differ only in the _n<R>_ token (same seed) give score(R) per fold; fit score = a - b/R separately on
the mean over the 6 pr indices and the mean over the 9 T indices.

Usage: uv run python experiments/research/mixscan_partners.py
"""
from __future__ import annotations

import itertools
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/babi/projects/ClimX-2026")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import full_loso as FL  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import metric_full as MF  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

FOLDS = ("ssp126", "ssp370", "ssp585")
PR = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
IDX = list(INDEX_ORDER)
PR_I = np.array([IDX.index(k) for k in PR])
T_I = np.array([i for i, k in enumerate(IDX) if k not in PR])
SHAPE = (86, RT.MFN_CELLS)
S = np.round(np.arange(0, 1.0001, 0.1), 2)
COLS = np.arange(0, 288, 4)
OUT_JSON = ROOT / "experiments/research/mixscan_partners.json"
A_NAME = ("idxfit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10"
          "_resppoolshr_prqpool_n729_gmtsm21_cal364_s0")
HARD = np.zeros(RT.MFN_CELLS, bool)
HARD[json.loads((ROOT / "experiments/roggi/hard_cells_full_stride4.json").read_text())["cells_flat"]] = True
LAND = MF.land(COLS)


def discover() -> dict[str, dict[str, Path]]:
    """name -> {fold: pred path}, only pipelines with all three folds."""
    found: dict[str, dict[str, Path]] = {}
    for fam in ("idxfit", "seqgen", "tformer"):
        for d in sorted((ROOT / "outputs" / fam / "runs").iterdir()):
            paths = {f: d / f / f"pred_{f}.npz" for f in FOLDS}
            if all(p.exists() for p in paths.values()):
                found[f"{fam}/{d.name}"] = paths
    roggi = ROOT / "outputs/roggi/full_loso"
    names = {re.sub(r"^pred_ssp\d+_", "", p.name) for p in roggi.glob("pred_ssp*_stride4.npz")}
    for tail in sorted(names):
        paths = {f: roggi / f"pred_{f}_{tail}" for f in FOLDS}
        if all(p.exists() for p in paths.values()):
            found[f"roggi/{tail.removesuffix('_stride4.npz')}"] = paths
    return found


def n_real(name: str) -> int | None:
    m = re.search(r"_n(\d+)_", name)
    if m:
        return int(m.group(1))
    if name.startswith("tformer/pangolin"):
        return RT.PANGOLIN["n"]
    return None


def load_pred(path: Path) -> np.ndarray:
    z = np.load(path)
    missing = [k for k in IDX if k not in z.files]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    arr = np.stack([z[k] for k in IDX]).astype(np.float64)
    if arr.shape[1:] != SHAPE:
        raise ValueError(f"{path}: shape {arr.shape[1:]} != {SHAPE}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: non-finite values")
    return arr


def region_weights(var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """var: (15, cells) truth variance. Returns (m, valid) with score_k = sum(m_k * nnse_k) == MF.region_score."""
    mask = MF.MASK[:, COLS].ravel()
    w = np.repeat(np.cos(np.deg2rad(MF.LATS)), len(COLS))
    valid = var > MF.VAR_EPS
    m = np.zeros_like(var)
    for k in range(var.shape[0]):
        n_reg = 0
        for rc in np.unique(mask[mask >= 0]):
            sel = (mask == rc) & valid[k]
            if w[sel].sum() < 1e-12:
                continue
            m[k, sel] += w[sel] / w[sel].sum()
            n_reg += 1
        m[k] /= n_reg
    return m, valid


def per_index_scores(mse: np.ndarray, var: np.ndarray, m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """mse: (..., 15, cells) -> (..., 15) region-wise nNSE per index."""
    r2 = np.where(valid, 1 - mse / np.maximum(var, MF.VAR_EPS), 0.0)
    return ((r2 / (2 - r2)) * m).sum(-1)


def mix_table(saa: np.ndarray, sbb: np.ndarray, sab: np.ndarray, var, m, valid) -> np.ndarray:
    """(len(S), 15) per-index score of s*A + (1-s)*B."""
    s = S[:, None, None]
    mse = s ** 2 * saa + 2 * s * (1 - s) * sab + (1 - s) ** 2 * sbb
    return per_index_scores(mse, var, m, valid)


def mode_scores(tab: np.ndarray, a_row: np.ndarray) -> dict[str, np.ndarray]:
    """tab: (len(S), 15) mixture per-index scores; a_row: (15,) v13 alone. Returns overall score per share per mode."""
    pr_only, t_only = tab.copy(), tab.copy()
    pr_only[:, T_I] = a_row[T_I]
    t_only[:, PR_I] = a_row[PR_I]
    return {"all": tab.mean(1), "prOnly": pr_only.mean(1), "TOnly": t_only.mean(1)}


def err_corr(ea: np.ndarray, eb: np.ndarray) -> np.ndarray:
    """(15,) Pearson correlation of held-out errors per index, pooled over years x land cells."""
    out = np.empty(len(IDX))
    for k in range(len(IDX)):
        x, y = ea[k][:, LAND].ravel(), eb[k][:, LAND].ravel()
        out[k] = np.corrcoef(x, y)[0, 1]
    return out


def loo(curves: dict[str, np.ndarray]) -> dict:
    """curves: fold -> (len(S),) score. Share argmax on the other two folds (ties -> larger v13 share)."""
    rows = {}
    for f in FOLDS:
        other = np.mean([curves[g] for g in FOLDS if g != f], 0)
        k = len(S) - 1 - int(np.argmax(other[::-1]))
        rows[f] = {"s": float(S[k]), "delta": float(curves[f][k] - curves[f][-1])}
    d = [rows[f]["delta"] for f in FOLDS]
    return {"per_fold": rows, "mean_delta": float(np.mean(d)), "n_pos": int(sum(x > 0 for x in d)),
            "oracle_s": float(S[int(np.argmax(np.mean([curves[f] for f in FOLDS], 0)))])}


def main() -> None:
    t0 = time.time()
    runs = discover()
    if A_NAME not in runs:
        raise FileNotFoundError(A_NAME)
    partners = [r for r in runs if r != A_NAME]
    print(f"{len(partners)} partners with all three folds", flush=True)

    per_fold: dict[str, dict] = {}      # fold -> partner -> {"tab": (11,15), "corr": (15,), "alone": (15,)}
    a_alone: dict[str, np.ndarray] = {}
    skipped: dict[str, str] = {}
    for f in FOLDS:
        truth = np.stack([np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz")[k] for k in IDX]).astype(np.float64)
        var = truth.var(axis=1)
        m, valid = region_weights(var)
        ea = load_pred(runs[A_NAME][f]) - truth
        saa = (ea ** 2).mean(1)
        a_alone[f] = per_index_scores(saa, var, m, valid)
        # cross-check the analytic score against the project's scorer
        ref, _ = FL.score({k: (ea[i] + truth[i]) for i, k in enumerate(IDX)}, {k: truth[i] for i, k in enumerate(IDX)},
                          COLS, HARD)
        if abs(ref["score"] - a_alone[f].mean()) > 1e-9:
            raise AssertionError(f"analytic score {a_alone[f].mean()} != FL.score {ref['score']}")
        print(f"[{f}] v13 alone {a_alone[f].mean():.6f} (FL.score {ref['score']:.6f})  {time.time() - t0:.0f}s", flush=True)
        per_fold[f] = {}
        for name in partners:
            try:
                eb = load_pred(runs[name][f]) - truth
            except ValueError as exc:
                skipped[name] = str(exc)
                continue
            sbb, sab = (eb ** 2).mean(1), (ea * eb).mean(1)
            per_fold[f][name] = {"tab": mix_table(saa, sbb, sab, var, m, valid), "corr": err_corr(ea, eb)}
        print(f"[{f}] {len(per_fold[f])} partners scored  {time.time() - t0:.0f}s", flush=True)
        del truth, ea

    ok = [p for p in partners if all(p in per_fold[f] for f in FOLDS)]
    results = {}
    for p in ok:
        curves = {mode: {} for mode in ("all", "prOnly", "TOnly")}
        for f in FOLDS:
            for mode, c in mode_scores(per_fold[f][p]["tab"], a_alone[f]).items():
                curves[mode][f] = c
        corr = {f: per_fold[f][p]["corr"] for f in FOLDS}
        results[p] = {
            "n_real": n_real(p),
            "alone": {f: float(per_fold[f][p]["tab"][0].mean()) for f in FOLDS},
            "alone_pr6": {f: float(per_fold[f][p]["tab"][0][PR_I].mean()) for f in FOLDS},
            "alone_T9": {f: float(per_fold[f][p]["tab"][0][T_I].mean()) for f in FOLDS},
            "err_corr": {f: {"all15": float(corr[f].mean()), "pr6": float(corr[f][PR_I].mean()),
                             "T9": float(corr[f][T_I].mean())} for f in FOLDS},
            "curves": {mode: {f: c.tolist() for f, c in cs.items()} for mode, cs in curves.items()},
            "loo": {mode: loo(cs) for mode, cs in curves.items()},
        }

    # ---- 3-way mixtures: top two partners per mode with positive LOO gain, simplex grid step 0.1 ----
    same_pipe = re.compile(re.escape(A_NAME.rsplit("_s", 1)[0]))
    threeway = {}
    for mode in ("all", "prOnly", "TOnly"):
        cand = sorted((p for p in ok if results[p]["loo"][mode]["mean_delta"] > 0 and not same_pipe.match(p)),
                      key=lambda p: -results[p]["loo"][mode]["mean_delta"])[:2]
        if len(cand) < 2:
            threeway[mode] = {"partners": cand, "note": "fewer than two other-pipeline partners with a positive LOO gain"}
            continue
        grid = [(a / 10, b / 10, round(1 - a / 10 - b / 10, 2)) for a in range(11) for b in range(11 - a)]
        curves = {}
        for f in FOLDS:
            truth = np.stack([np.load(RT.FULL_LOSO / f"truth_{f}_stride4.npz")[k] for k in IDX]).astype(np.float64)
            var = truth.var(axis=1)
            m, valid = region_weights(var)
            e = [load_pred(runs[n][f]) - truth for n in (A_NAME, *cand)]
            del truth
            rows = []
            for sa, sb, sc in grid:
                err = sa * e[0] + sb * e[1] + sc * e[2]
                tab = per_index_scores((err ** 2).mean(1), var, m, valid)
                if mode == "prOnly":
                    tab[T_I] = a_alone[f][T_I]
                elif mode == "TOnly":
                    tab[PR_I] = a_alone[f][PR_I]
                rows.append(tab.mean())
            curves[f] = np.array(rows)
            del e
        per = {}
        for f in FOLDS:
            other = np.mean([curves[g] for g in FOLDS if g != f], 0)
            k = int(np.argmax(other))
            base = curves[f][grid.index((1.0, 0.0, 0.0))]
            per[f] = {"shares": grid[k], "delta": float(curves[f][k] - base)}
        d = [per[f]["delta"] for f in FOLDS]
        threeway[mode] = {"partners": cand, "per_fold": per, "mean_delta": float(np.mean(d)),
                          "n_pos": int(sum(x > 0 for x in d))}
        print(f"3-way {mode}: {cand} mean {np.mean(d):+.6f}", flush=True)

    # ---- N-05: realization scaling, runs that differ only in _n<R>_ (same seed) ----
    all_scores = {p: {f: {"pr6": results[p]["alone_pr6"][f], "T9": results[p]["alone_T9"][f]} for f in FOLDS}
                  for p in ok}
    all_scores[A_NAME] = {f: {"pr6": float(a_alone[f][PR_I].mean()), "T9": float(a_alone[f][T_I].mean())}
                          for f in FOLDS}
    groups: dict[str, dict[int, str]] = defaultdict(dict)
    for p in all_scores:
        r = n_real(p)
        if r is None:
            continue
        key = re.sub(r"_n\d+_", "_n*_", p) if re.search(r"_n\d+_", p) else p.replace("_gmtsm21_", "_gmtsm21_n*_")
        groups[key][r] = p
    scaling = {}
    for key, members in groups.items():
        if len(members) < 2:
            continue
        rs = np.array(sorted(members), float)
        fit = {}
        for f in FOLDS:
            fit[f] = {}
            for part in ("pr6", "T9"):
                y = np.array([all_scores[members[int(r)]][f][part] for r in rs])
                X = np.stack([np.ones_like(rs), -1 / rs], 1)
                (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
                fit[f][part] = {"a": float(a), "b": float(b), "y": y.tolist()}
        scaling[key] = {"R": rs.tolist(), "fit": fit}
    summary = {}
    for part in ("pr6", "T9"):
        bs = np.array([[scaling[g]["fit"][f][part]["b"] for f in FOLDS] for g in scaling])
        summary[part] = {"b_median_per_fold": dict(zip(FOLDS, np.median(bs, 0).tolist())),
                         "b_mean_per_fold": dict(zip(FOLDS, bs.mean(0).tolist())),
                         "b_median_all": float(np.median(bs)), "n_groups": len(scaling)}
    gain = {}
    for r_new in (2187, 6561):
        dpr6 = {f: summary["pr6"]["b_median_per_fold"][f] * (1 / 729 - 1 / r_new) for f in FOLDS}
        gain[str(r_new)] = {"pr6_mean": dpr6, "overall": {f: v * len(PR) / len(IDX) for f, v in dpr6.items()},
                            "overall_3fold": float(np.mean(list(dpr6.values())) * len(PR) / len(IDX))}
    summary["pr_only_gain_from_729"] = gain

    # ---- fixed-budget correction: the saved maps are means over n_A=729 and n_B draws, so s*A+(1-s)*B has realization
    # noise ~ s^2/n_A + (1-s)^2/n_B (common per-draw variance assumed), less than v13's 1/n_A. Part of every mixture gain
    # is therefore just "more draws". Subtract it with the N-05 median b to get the gain over v13 at the same draw count.
    n_a = n_real(A_NAME)
    for p in ok:
        n_b = results[p]["n_real"]
        for mode, lo in results[p]["loo"].items():
            if n_b is None:
                lo["delta_fixedR"] = None
                continue
            adj = []
            for f in FOLDS:
                s = lo["per_fold"][f]["s"]
                red = 1 / n_a - (s ** 2 / n_a + (1 - s) ** 2 / n_b)
                c = {"prOnly": len(PR) / len(IDX) * summary["pr6"]["b_median_per_fold"][f],
                     "TOnly": len(T_I) / len(IDX) * summary["T9"]["b_median_per_fold"][f]}
                c["all"] = c["prOnly"] + c["TOnly"]
                lo["per_fold"][f]["delta_fixedR"] = float(lo["per_fold"][f]["delta"] - c[mode] * red)
                adj.append(lo["per_fold"][f]["delta_fixedR"])
            lo["delta_fixedR"] = float(np.mean(adj))

    out = {"A": A_NAME, "S": S.tolist(), "A_alone": {f: float(a_alone[f].mean()) for f in FOLDS},
           "skipped": skipped, "partners": results, "threeway": threeway, "scaling": scaling,
           "scaling_summary": summary}
    OUT_JSON.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT_JSON}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
