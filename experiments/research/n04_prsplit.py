"""N-04 gate (ANALYSIS ONLY): precipitation oracle split into frequency-only / intensity-only, scored vs control A.

Reads score_<fold>.json of control A (outputs/idxfit/runs) and of the six oracle dirs
(_ORACLE{pr,prfq,prin}{11,21,31}, outputs/idxfit/oracle) written by scripts/idxfit_n04_prsplit{,31}_queue.sh.
Noise correction as in experiments/idxfit/JOURNAL.md (2026-12-09): gain(W) = a + b/W through W = 11 and 21,
corrected = a = 2.1 * gain21 - 1.1 * gain11 (the held-out run's own decadal noise fitted by the oracle -> 0 as W -> inf);
with the 31-y dirs also s from (21, 31) and the least-squares s over all three windows (corr3, with the fit residual).
Writes experiments/research/n04_prsplit.json and prints the tables.
"""
import json
from pathlib import Path

import numpy as np

NAME = ("idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2"
        "_pen10_resppoolshr_prqpool0.3_ghgsep1_n729_gmtsm21_cal364_s0")
FOLDS = ("ssp126", "ssp370", "ssp585")
PARTS = {"pr": "full", "prfq": "freq-only", "prin": "int-only"}
PR6 = ("Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm")
TEMP9 = ("FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    res: dict = {}
    for f in FOLDS:
        a = load(Path("outputs/idxfit/runs") / NAME / f / f"score_{f}.json")
        if a is None:
            continue
        res[f] = {"A": {k: a[k] for k in ("score", "hard", "typical")}, "parts": {}}
        for code, lab in PARTS.items():
            g = {}
            for w in (11, 21, 31):
                o = load(Path("outputs/idxfit/oracle") / f"{NAME}_ORACLE{code}{w}" / f / f"score_{f}.json")
                if o is None:
                    continue
                tdrift = max(abs(o["per_index"][k] - a["per_index"][k]) for k in TEMP9)
                if tdrift > 1e-9:
                    raise RuntimeError(f"{f} {code}{w}: temperature indices differ from A by {tdrift:g} (draws not identical)")
                g[w] = {k: o[k] - a[k] for k in ("score", "hard", "typical")}
                g[w]["per_index"] = {k: o["per_index"][k] - a["per_index"][k] for k in PR6}
            if 11 in g and 21 in g:
                g["corr"] = {k: 2.1 * g[21][k] - 1.1 * g[11][k] for k in ("score", "hard", "typical")}
                g["corr"]["per_index"] = {k: 2.1 * g[21]["per_index"][k] - 1.1 * g[11]["per_index"][k] for k in PR6}
            if 21 in g and 31 in g:   # same line through 21 and 31 y: s = 3.1 g31 - 2.1 g21
                g["corr2131"] = {k: 3.1 * g[31][k] - 2.1 * g[21][k] for k in ("score", "hard", "typical")}
            if all(w in g for w in (11, 21, 31)):   # least-squares s, n of gain = s + n / W over three windows
                x = np.array([1 / 11, 1 / 21, 1 / 31])
                X = np.stack([np.ones(3), x], 1)
                fit = {}
                for k in ("score", "hard", "typical"):
                    y = np.array([g[w][k] for w in (11, 21, 31)])
                    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                    fit[k] = float(coef[0])
                    if k == "score":
                        fit["n"] = float(coef[1])
                        fit["max_abs_resid"] = float(np.abs(y - X @ coef).max())
                g["corr3"] = fit
            res[f]["parts"][lab] = {str(k): v for k, v in g.items()}
    Path("experiments/research/n04_prsplit.json").write_text(json.dumps(res, indent=1))
    for row in ("11", "21", "31", "corr", "corr2131", "corr3"):
        print(f"\n== delta vs A, window {row} (score; hard / typical) ==")
        print("fold | A | " + " | ".join(PARTS.values()))
        for f, r in res.items():
            cells = []
            for lab in PARTS.values():
                d = r["parts"].get(lab, {}).get(row)
                cells.append("-" if d is None else f"{d['score']:+.5f} ({d['hard']:+.4f} / {d['typical']:+.4f})")
            print(f"{f} | {r['A']['score']:.6f} | " + " | ".join(cells))
    print("\n== per pr index, noise-corrected ==")
    for f, r in res.items():
        for lab in PARTS.values():
            d = r["parts"].get(lab, {}).get("corr")
            if d:
                print(f"{f} {lab:9s} " + " ".join(f"{k} {v:+.4f}" for k, v in d["per_index"].items()))


if __name__ == "__main__":
    main()
