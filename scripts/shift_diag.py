"""Step 0 of the forced-response plan: before rendering anything, measure in quantile space how much of the
gap between the current linear pattern (Q = A + B*Ghat) and the TRUE forced response each predictor set closes.

For every LOSO fold and predictor spec (src/climx/shift.py):
  ridge strength chosen on the inner tasks only; model fitted on the fold's training rows;
  held-out error = region-weighted mean squared standardized error of the predicted held-out SSP quantiles
  against the held-out truth smoothed over 21 years (the oracle forced response; ANALYSIS ONLY);
  captured = 1 - err(spec) / err(g)   (0 = no better than the linear pattern, 1 = the oracle);
  shuffled control: the same fit with the non-Ghat predictors' years permuted within each series segment
  (historical, SSP), so any gain that survives shuffling is not the predictor's information.
Also: where the oracle's index gain lives (per-index delta, oracle smooth21 vs linear pattern).

Writes experiments/tformer/SHIFT_DIAG.md and outputs/tformer/shift/diag.json, plus the chosen specs
(captured > MARGIN and > shuffled + MARGIN on at least 2 of 3 folds) to outputs/tformer/shift/chosen_specs.txt.

Controls (2026-12-02): a plain year shuffle is too lenient for slowly varying series, so two time-structure-preserving
nulls run alongside it: `swap` = the tested columns of each SSP series replaced by another SSP's (cyclic
126->370->585->126; historical identical), `cshift` = circular shift of the tested columns by half of each segment
(82 y historical, 43 y SSP), and for spatial codes `cellperm` = cells permuted within 10-degree latitude bands.
The tested columns are those beyond --ref (default `g`: every non-Ghat column); each spec
must start with the --ref codes. A spec passes on a fold when captured > captured(ref) + MARGIN and > every control
+ MARGIN.

Usage: uv run python scripts/shift_diag.py [--specs g+g2,g+aer,...] [--ref g] [--gmt-target sm21] [--tag NAME] [--smoke]
  --tag writes SHIFT_DIAG_<tag>.md / diag_<tag>.json and leaves the original SHIFT_DIAG.md untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_roggi as R  # noqa: E402
import run_tformer as RT  # noqa: E402
from climx import shift as SH  # noqa: E402
from climx import tformer_data as TD  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

SPECS = ("g", "g+g2", "g+gslow", "g+co2", "g+gaer", "g+aer", "g+co2+aer", "g+g2+gslow+co2+gaer+aer")
VARS = ("tas", "tasmax", "tasmin", "pr")
MARGIN = 0.02
RUNS = Path("outputs/tformer")


def shuffle_extra(X: dict[str, np.ndarray], rng: np.random.Generator, j0: int = 1) -> dict[str, np.ndarray]:
    """Permute the years of the tested predictors (columns j0:) within the historical and SSP segments,
    the same permutation for every scenario series."""
    perm = np.arange(251)
    perm[:R.N_HIST] = rng.permutation(R.N_HIST)
    perm[R.N_HIST:] = R.N_HIST + rng.permutation(251 - R.N_HIST)
    return _reindex(X, perm, j0)


def cshift_extra(X: dict[str, np.ndarray], j0: int = 1) -> dict[str, np.ndarray]:
    """Circularly shift the tested columns by half of each segment (keeps autocorrelation, breaks alignment)."""
    n_s = 251 - R.N_HIST
    perm = np.r_[(np.arange(R.N_HIST) + R.N_HIST // 2) % R.N_HIST, R.N_HIST + (np.arange(n_s) + n_s // 2) % n_s]
    return _reindex(X, perm, j0)


def _reindex(X: dict[str, np.ndarray], perm: np.ndarray, j0: int) -> dict[str, np.ndarray]:
    out = {}
    for k, a in X.items():
        b = a.copy()
        b[:, :, j0:] = a[perm][:, :, j0:]
        out[k] = b
    return out


def cellperm_extra(X: dict[str, np.ndarray], lat: np.ndarray, rng: np.random.Generator, j0: int = 1,
                   width: float = 10.0) -> dict[str, np.ndarray] | None:
    """Spatial control: the tested columns permuted across cells within 10-degree latitude bands (same permutation
    for every year and series; keeps each time series and the zonal structure). None when the tested columns are
    global (identical over cells), where the permutation is a no-op."""
    any_k = next(iter(X))
    if np.allclose(X[any_k][:, :, j0:], X[any_k][:, :1, j0:]):
        return None
    perm = np.arange(len(lat))
    band = np.floor((lat + 90) / width).astype(int)
    for b in np.unique(band):
        idx = np.where(band == b)[0]
        perm[idx] = rng.permutation(idx)
    out = {}
    for k, a in X.items():
        b = a.copy()
        b[:, :, j0:] = a[:, perm, j0:]
        out[k] = b
    return out


def swap_extra(X: dict[str, np.ndarray], j0: int = 1) -> dict[str, np.ndarray]:
    """Scenario swap: the tested columns of each SSP series come from another SSP (cyclic over R.SSPS)."""
    ks = list(R.SSPS)
    out = {}
    for i, k in enumerate(ks):
        b = X[k].copy()
        b[:, :, j0:] = X[ks[(i + 1) % len(ks)]][:, :, j0:]
        out[k] = b
    return out


def truth_smooth21(Q, fold: str, chunk: int = 1000) -> np.ndarray:
    """ANALYSIS ONLY: the held-out fold's true forced response = run_tformer.oracle_qhat(F, "smooth21")[fold][N_HIST:],
    computed from the existing QData for this key only and in cell chunks (the oracle helper rebuilds QData and smooths
    every key in float64, a ~10 GB transient). Returns (86, E, C)."""
    series = np.concatenate([np.asarray(Q.hist), np.asarray(Q.ssp[fold])])          # (251, 12, 4, L, C)
    out = np.empty_like(series[R.N_HIST:])
    for c0 in range(0, series.shape[-1], chunk):
        sm = RT.smooth_years(series[..., c0:c0 + chunk], 21)
        out[..., c0:c0 + chunk] = np.sort(sm, axis=-2)[R.N_HIST:]
    return out.reshape(out.shape[0], -1, series.shape[-1])


class FoldTargets:
    """Per-fold cache of the shift targets (identical for every spec) and a fast equivalent of run_tformer.shift_fit:
    same inner tasks, lambda grid, selection rule and final fit, via Ridge.fit_path (cross-products shared over lam)."""

    def __init__(self, F, Q, cells: np.ndarray):
        self.F, self.cells = F, cells
        self.w = F.w[cells]
        self.rows_all = TD.train_rows(F.train)
        self.Y_all = np.stack([Q.raw(k, u)[..., cells] for k, u in self.rows_all]).reshape(len(self.rows_all), -1, len(cells))
        self.sd = np.maximum(self.Y_all.std(axis=0), 1e-3)
        self.tasks = []
        for fit_s, val_s in ((F.train[0], F.train[1]), (F.train[1], F.train[0])):
            rows_f = [(fit_s, u) for u in range(R.N_HIST)] + RT.ssp_rows(fit_s)
            idx_f = [self.rows_all.index(r) if r in self.rows_all else None for r in rows_f]
            # historical rows live under train[0] in rows_all; map (train[1], u<165) to the same rows
            idx_f = [i if i is not None else self.rows_all.index((F.train[0], u)) for i, (_, u) in zip(idx_f, rows_f)]
            idx_v = [self.rows_all.index(r) for r in RT.ssp_rows(val_s)]
            self.tasks.append((rows_f, self.Y_all[idx_f], RT.ssp_rows(val_s), self.Y_all[idx_v]))

    def sub(self, X: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The predictor arrays restricted to the gate's cell subset."""
        return {k: np.ascontiguousarray(a[:, self.cells]) for k, a in X.items()}

    def fit(self, X: dict[str, np.ndarray], lam: float | None = None):
        """X already restricted to self.cells (see sub)."""
        Xs = lambda rows: np.stack([X[k][u] for k, u in rows])  # noqa: E731
        inner = {}
        if lam is None:
            errs = {lm: [] for lm in RT.SHIFT_LAMS}
            for rows_f, Yf, rows_v, Yv in self.tasks:
                models = SH.Ridge.fit_path(Xs(rows_f), Yf, RT.SHIFT_LAMS)
                Xv = Xs(rows_v)
                for lm, m in zip(RT.SHIFT_LAMS, models):
                    errs[lm].append(SH.weighted_err(m.predict(Xv), Yv, self.sd, self.w).mean())
            inner = {lm: float(np.mean(v)) for lm, v in errs.items()}
            lam = min(inner, key=inner.get)
        model = SH.Ridge.fit_path(Xs(self.rows_all), self.Y_all, [lam])[0]
        return model, {"lam": lam, "inner_err": inner}


def per_var(err_e: np.ndarray) -> dict[str, float]:
    e = err_e.reshape(12, 4, -1)
    return {v: float(e[:, i].mean()) for i, v in enumerate(VARS)} | {"all": float(e.mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", default=",".join(SPECS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ref", default="g", help="reference spec; the tested (controlled) columns are those beyond it")
    ap.add_argument("--gmt-target", choices=["raw", "sm21"], default="raw",
                    help="Ghat emulator fit target, as run_tformer.py (sm21 = the current best qshift arm)")
    ap.add_argument("--tag", default="", help="output name tag (keeps SHIFT_DIAG.md untouched)")
    ap.add_argument("--controls", default="shuffle,swap,cshift,cellperm")
    ap.add_argument("--cell-step", type=int, default=1, help="gate on every n-th land cell (per-cell ridge: subset only "
                    "adds sampling noise to the cell-weighted error)")
    args = ap.parse_args()
    if args.gmt_target == "sm21":
        RT.GMT_TARGET = "gsm"
        RT.GMT_TAG += "_gmtsm21"
    controls = [c for c in args.controls.split(",") if c]
    if set(controls) - {"shuffle", "swap", "cshift", "cellperm"}:
        raise ValueError(f"unknown controls {controls}")
    specs = args.specs.split(",")
    ref_codes = SH.parse_spec(args.ref)
    for s in specs:
        codes = SH.parse_spec(s)
        if s != "g" and codes[:len(ref_codes)] != ref_codes:
            raise ValueError(f"spec {s!r} must start with the --ref codes {ref_codes}")
    if specs[0] != "g":
        raise ValueError("the first spec must be 'g' (the linear baseline every other spec is compared to)")
    if args.ref != "g" and args.ref not in specs:
        specs.insert(1, args.ref)
    tag = f"_{args.tag}" if args.tag else ""
    out_dir = Path("outputs/smoke_runs/shift") if args.smoke else RUNS / "shift"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    P = R.prepare(Path("data/lite"))
    res: dict = {"specs": specs, "folds": {}}
    for fold in R.SSPS:
        t0 = time.time()
        F = RT.Fold(fold, Path("outputs/tformer/cache"), Path("data/full_cache"), P, device, args.smoke)
        Q = RT.QData(F, resid=False)
        truth_q = truth_smooth21(Q, fold)
        cells = np.arange(0, F.n_cells, args.cell_step)
        FT = FoldTargets(F, Q, cells)
        sd, w_c = FT.sd, FT.w
        truth_q = truth_q[..., cells]
        fr = {}
        p_ref = None
        for spec in specs:
            X = FT.sub(RT.shift_X(F, spec))
            if spec == args.ref:
                p_ref = X[fold].shape[2]
            model, info = FT.fit(X)
            err = SH.weighted_err(model.predict(X[fold][R.N_HIST:]), truth_q, sd, w_c)
            row = {"lam": info["lam"], "inner_err": info["inner_err"], "err": per_var(err)}
            j0 = 1 if args.ref == "g" else p_ref
            if spec not in ("g", args.ref):
                for ctl in controls:
                    Xs = {"shuffle": lambda: shuffle_extra(X, np.random.default_rng(0), j0),
                          "swap": lambda: swap_extra(X, j0), "cshift": lambda: cshift_extra(X, j0),
                          "cellperm": lambda: cellperm_extra(X, F.lat[cells], np.random.default_rng(0), j0)}[ctl]()
                    if Xs is None:
                        continue
                    ms, _ = FT.fit(Xs, lam=info["lam"])
                    key = "err_shuffled" if ctl == "shuffle" else f"err_{ctl}"
                    row[key] = per_var(SH.weighted_err(ms.predict(Xs[fold][R.N_HIST:]), truth_q, sd, w_c))
            fr[spec] = row
            RT.log(f"{fold} {spec:40s} lam {info['lam']:<6} held-out err vs true forced response "
                   f"{row['err']['all']:.4f}" + "".join(f" ({k[4:]} {v['all']:.4f})" for k, v in row.items()
                                                       if k.startswith("err_")))
        base = fr["g"]["err"]
        for spec, row in fr.items():
            row["captured"] = {v: 1 - row["err"][v] / base[v] for v in base}
            for k in [k for k in row if k.startswith("err_")]:
                row["captured_" + k[4:]] = {v: 1 - row[k][v] / base[v] for v in base}
        res["folds"][fold] = fr
        RT.log(f"{fold} done ({time.time() - t0:.0f}s)")

    # where the oracle's gain lives (index level), from the scored LOSO runs
    oracle_idx = {}
    for fold in R.SSPS:
        o = RUNS / "oracle/pangolin_qdm_oracle_smooth21_s0" / fold / f"score_{fold}.json"
        b = RUNS / "runs/pangolin_qdm_region_resid_s0" / fold / f"score_{fold}.json"
        if o.exists() and b.exists():
            po, pb = json.loads(o.read_text())["per_index"], json.loads(b.read_text())["per_index"]
            oracle_idx[fold] = {k: po[k] - pb[k] for k in INDEX_ORDER}
    res["oracle_index_gain"] = oracle_idx

    chosen = []
    tested = [s for s in specs[1:] if s != args.ref]
    for spec in tested:
        wins = []
        for f in R.SSPS:
            r = res["folds"][f][spec]
            ctl = [r[k]["all"] for k in r if k.startswith("captured_")]
            wins.append(r["captured"]["all"] > res["folds"][f][args.ref]["captured"]["all"] + MARGIN
                        and all(r["captured"]["all"] > c + MARGIN for c in ctl))
        res.setdefault("passes", {})[spec] = int(sum(wins))
        if sum(wins) >= 2:
            chosen.append(spec)
    if not args.tag:
        full = specs[-1]
        if full not in chosen:
            chosen.append(full)  # the full predictor set always gets a rendered eval, as the reference arm
    res["chosen"] = chosen
    (out_dir / f"diag{tag}.json").write_text(json.dumps(res, indent=1))
    (out_dir / f"chosen_specs{tag}.txt").write_text("\n".join(chosen) + "\n")

    ctl_names = ["shuffled"] + [c for c in controls if c != "shuffle"]
    md = ["# Shift-model diagnosis (Step 0) — quantile-space, held-out vs TRUE forced response (analysis only)",
          "", f"Ghat fit target: {args.gmt_target}; reference spec `{args.ref}`. captured = 1 − err(spec)/err(g); "
          f"controls on the tested columns (beyond the reference): {', '.join(ctl_names)} (shuffled = years permuted; "
          "swap = another SSP's series; cshift = circular shift by half a segment; cellperm = cells permuted within 10° "
          "latitude bands, spatial codes only). "
          f"Pass: captured > captured(ref) + {MARGIN} and > every control + {MARGIN}, on ≥ 2/3 folds.", "",
          "| spec | " + " | ".join(f"{f} captured ({' / '.join(ctl_names)}) λ" for f in R.SSPS)
          + " | per-var captured, fold mean (tas/tasmax/tasmin/pr) | passes |", "|" + "---|" * (len(R.SSPS) + 3)]
    for spec in specs[1:]:
        cells = []
        for f in R.SSPS:
            r = res["folds"][f][spec]
            ctl = " / ".join(f"{r['captured_' + c]['all']:+.3f}" if "captured_" + c in r else "–" for c in ctl_names)
            ctl = "" if spec == args.ref else ctl
            cells.append(f"{r['captured']['all']:+.3f}" + (f" ({ctl})" if ctl else "") + f" {r['lam']}")
        pv = " / ".join(f"{np.mean([res['folds'][f][spec]['captured'][v] for f in R.SSPS]):+.3f}" for v in VARS)
        md.append(f"| `{spec}` | " + " | ".join(cells) + f" | {pv} | "
                  + (f"{res['passes'][spec]}/3" if spec in res.get("passes", {}) else "ref") + " |")
    md += ["", f"Linear-pattern (`g`) held-out error vs true forced response: "
           + ", ".join(f"{f} {res['folds'][f]['g']['err']['all']:.4f} (λ {res['folds'][f]['g']['lam']})" for f in R.SSPS), ""]
    if oracle_idx:
        md += ["## Where the oracle gain lives (index nNSE: oracle smooth21 − linear pattern)", "",
               "| index | " + " | ".join(R.SSPS) + " | mean |", "|" + "---|" * (len(R.SSPS) + 2)]
        for k in sorted(INDEX_ORDER, key=lambda k: -np.mean([oracle_idx[f][k] for f in oracle_idx])):
            vals = [oracle_idx[f][k] for f in R.SSPS if f in oracle_idx]
            md.append(f"| {k} | " + " | ".join(f"{v:+.4f}" for v in vals) + f" | {np.mean(vals):+.4f} |")
    md += ["", f"Chosen specs: {', '.join('`' + c + '`' for c in chosen)}"]
    target = out_dir / f"SHIFT_DIAG{tag}.md" if args.smoke else Path(f"experiments/tformer/SHIFT_DIAG{tag}.md")
    target.write_text("\n".join(md) + "\n")
    RT.log(f"wrote {target}; chosen: {chosen}")


if __name__ == "__main__":
    main()
