"""Collect every scored transformer run into one table + viewer page, next to the pangolin baseline.

Reads outputs/tformer/runs/<name>/<fold>/{score_<fold>.json, train_meta.json, pred_<fold>.npz} and
writes:
  outputs/tformer/index.html        results table, per-index deltas, most-helped / worst-hurt regions,
                                    links to every run's report.html (self-contained, no CDN)
  experiments/tformer/LEADERBOARD.md the same table in markdown
  outputs/tformer/results.json      machine-readable

Usage: uv run python scripts/tformer_results.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from climx import metric_full as MF  # noqa: E402
from climx.indices import INDEX_ORDER  # noqa: E402

SSPS = ("ssp126", "ssp370", "ssp585")
RUNS = Path("outputs/tformer/runs")
FULL_LOSO = Path("outputs/roggi/full_loso")
COLS = np.arange(0, 288, 4)
AR6 = ("GIC NWN NEN WNA CNA ENA NCA SCA CAR NWS NSA NES SAM SWS SES SSA NEU WCE EEU MED SAH WAF CAF NEAF "
       "SEAF WSAF ESAF MDG RAR WSB ESB RFE WCA ECA TIB EAS ARP SAS SEA NAU CAU EAU SAU NZ EAN WAN").split()


def region_means(pred: dict, truth: dict) -> np.ndarray:
    """(46,) index-mean region nNSE (NaN where a region has no valid cell)."""
    mask = MF.MASK[:, COLS].ravel()
    w = np.repeat(np.cos(np.deg2rad(MF.LATS)), len(COLS))
    out = np.full((len(INDEX_ORDER), 46), np.nan)
    for i, k in enumerate(INDEX_ORDER):
        nn, valid = MF.cell_nnse(truth[k], pred[k])
        for r in range(46):
            m = (mask == r) & valid
            if w[m].sum() > 0:
                out[i, r] = (nn[m] * w[m]).sum() / w[m].sum()
    return np.nanmean(out, axis=0)


def main() -> None:
    base = json.loads((FULL_LOSO / "results_stride4.json").read_text())["pangolin@s0"]
    truth = {s: dict(np.load(FULL_LOSO / f"truth_{s}_stride4.npz")) for s in SSPS}
    base_reg = {s: region_means(dict(np.load(FULL_LOSO / f"pred_{s}_pangolin_s0_stride4.npz")), truth[s]) for s in SSPS}
    rows = []
    for run in sorted(RUNS.glob("*")):
        folds = {}
        for s in SSPS:
            f = run / s / f"score_{s}.json"
            if f.exists():
                folds[s] = json.loads(f.read_text())
                tm = run / s / "train_meta.json"
                folds[s]["train_meta"] = json.loads(tm.read_text()) if tm.exists() else {}
        if not folds:
            continue
        reg = {s: region_means(dict(np.load(run / s / f"pred_{s}.npz")), truth[s]) for s in folds}
        d_reg = np.nanmean(np.stack([reg[s] - base_reg[s] for s in folds]), axis=0)
        order = np.argsort(d_reg)
        fam = "qdm" if "_qdm_" in run.name else "gen"
        rows.append({
            "name": run.name,
            "family": fam + ("+resid" if "_resid_" in run.name else "+shift" if "_shift_" in run.name else ""),
            "query": (run.name.split("_")[3] if "_shift_" in run.name else run.name.split("_")[2]) if fam == "qdm"
                     else run.name.split("_")[1],
            "folds": {s: folds[s]["score"] for s in folds}, "complete": len(folds) == 3,
            "mean": float(np.mean([folds[s]["score"] for s in folds])),
            "std": float(np.std([folds[s]["score"] for s in folds])),
            "hard": float(np.mean([folds[s]["hard"] for s in folds])),
            "typical": float(np.mean([folds[s]["typical"] for s in folds])),
            "delta": {s: folds[s]["score"] - base["folds"][s]["score"] for s in folds},
            "per_index_delta": {k: float(np.mean([folds[s]["per_index"][k] - base["folds"][s]["per_index"][k]
                                                  for s in folds])) for k in INDEX_ORDER},
            "loss_train": float(np.mean([folds[s].get("loss_train_rows", np.nan) for s in folds])),
            "loss_heldout": float(np.mean([folds[s].get("loss_heldout_rows", np.nan) for s in folds])),
            "e_star": {s: folds[s]["train_meta"].get("e_star") for s in folds},
            "helped": [(AR6[r], float(d_reg[r])) for r in order[::-1][:5] if np.isfinite(d_reg[r])],
            "hurt": [(AR6[r], float(d_reg[r])) for r in order[:5] if np.isfinite(d_reg[r])],
        })
    rows.sort(key=lambda r: (not r["complete"], -r["mean"]))
    Path("outputs/tformer/results.json").write_text(json.dumps({"pangolin": base, "runs": rows}, indent=1, default=float))

    def fold_cell(r, s):
        return f"{r['folds'][s]:.4f} ({r['delta'][s]:+.4f})" if s in r["folds"] else "–"
    head = "| run | family | query | 126 (Δ) | 370 (Δ) | 585 (Δ) | mean ± sd | hard | typical | loss train / held-out | E* |"
    md = ["# Transformer solutions — full-res LOSO (stride 4, land cells), seed 0", "",
          f"Baseline `pangolin_s0`: mean {base['mean']:.4f} ± {base['std']:.4f} "
          f"(126 {base['folds']['ssp126']['score']:.4f} / 370 {base['folds']['ssp370']['score']:.4f} / "
          f"585 {base['folds']['ssp585']['score']:.4f}), hard {base['hard']:.4f}, typical {base['typical']:.4f}.",
          "Δ = run − pangolin on the same fold. Incomplete runs (fewer than 3 folds) are not results.", "",
          head, "|" + "---|" * 11]
    for r in rows:
        md.append(f"| `{r['name']}` | {r['family']} | {r['query']} | " + " | ".join(fold_cell(r, s) for s in SSPS)
                  + f" | {r['mean']:.4f} ± {r['std']:.4f}{'' if r['complete'] else ' (partial)'} | {r['hard']:.4f} | "
                  f"{r['typical']:.4f} | {r['loss_train']:.3f} / {r['loss_heldout']:.3f} | "
                  f"{','.join(str(r['e_star'][s]) for s in SSPS if s in r['e_star'])} |")
    Path("experiments/tformer").mkdir(parents=True, exist_ok=True)
    Path("experiments/tformer/LEADERBOARD.md").write_text("\n".join(md) + "\n")

    trs = []
    for r in rows:
        links = " ".join(f'<a href="runs/{r["name"]}/{s}/report.html">{s[3:]}</a>' for s in SSPS if s in r["folds"])
        idx = " ".join(f'<span class="{"pos" if v > 0 else "neg"}">{k} {v:+.3f}</span>'
                       for k, v in r["per_index_delta"].items())
        hlp = ", ".join(f"{n} {v:+.3f}" for n, v in r["helped"])
        hrt = ", ".join(f"{n} {v:+.3f}" for n, v in r["hurt"])
        trs.append(f"<tr><td><b>{html.escape(r['name'])}</b><br><small>{links}</small></td><td>{r['family']}</td>"
                   f"<td>{r['query']}</td>" + "".join(f"<td>{fold_cell(r, s)}</td>" for s in SSPS)
                   + f"<td><b>{r['mean']:.4f}</b> ± {r['std']:.4f}{'' if r['complete'] else '<br><small>partial</small>'}</td>"
                   f"<td>{r['hard']:.4f}</td><td>{r['typical']:.4f}</td>"
                   f"<td>{r['loss_train']:.3f} / {r['loss_heldout']:.3f}</td></tr>"
                   f"<tr class='sub'><td colspan='10'><small>per-index Δ: {idx}<br>most helped regions: {hlp}"
                   f"<br>worst hurt regions: {hrt}</small></td></tr>")
    Path("outputs/tformer/index.html").write_text(f"""<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Transformer solutions</title><style>
:root{{--bg:#fbfbfa;--fg:#1d252c;--rule:#dde2e5;--mute:#6f7a82;--pos:#2e7d5b;--neg:#b33a3a}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151b20;--fg:#e2e8ec;--rule:#2b353d;--mute:#8d99a1;--pos:#5fbf92;--neg:#e2706b}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:16px}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:left;vertical-align:top}}
tr.sub td{{border-bottom:2px solid var(--rule);color:var(--mute)}} .pos{{color:var(--pos)}} .neg{{color:var(--neg)}}
a{{color:inherit}}</style>
<h1>Transformer solutions vs pangolin</h1><p>{html.escape(md[2])}<br>{html.escape(md[3])}</p>
<div class="wrap"><table><tr><th>run</th><th>family</th><th>query</th><th>126 (Δ)</th><th>370 (Δ)</th><th>585 (Δ)</th>
<th>mean ± sd</th><th>hard</th><th>typical</th><th>loss train / held-out</th></tr>{''.join(trs)}</table></div>""")
    print("\n".join(md))


if __name__ == "__main__":
    main()
