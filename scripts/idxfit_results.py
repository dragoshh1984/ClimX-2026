"""Leaderboard of the idxfit runs: experiments/idxfit/LEADERBOARD.md.

One row per run under outputs/idxfit/runs (complete or not), next to the reference arm of
experiments/tformer (same scorer, same folds). Per-index deltas vs the reference for the best complete run.

Usage: uv run python scripts/idxfit_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

RUNS = Path("outputs/idxfit/runs")
OUT = Path("experiments/idxfit/LEADERBOARD.md")
FOLDS = ("ssp126", "ssp370", "ssp585")
REF_NAME = "pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmx_cal364"
# the reference's seed-0 SSP3-7.0 score file is absent; its seed-1 file is used for that fold (seed noise +-0.0001)
REF = {"ssp126": Path(f"outputs/tformer/runs/{REF_NAME}_s0/ssp126/score_ssp126.json"),
       "ssp370": Path(f"outputs/tformer/runs/{REF_NAME}_s1/ssp370/score_ssp370.json"),
       "ssp585": Path(f"outputs/tformer/runs/{REF_NAME}_s0/ssp585/score_ssp585.json")}


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def svg_lines(series: dict[str, list[tuple[float, float]]], xlabel: str, ylabel: str, w: int = 520, h: int = 260) -> str:
    """Small self-contained SVG line chart (no external library)."""
    pts = [q for v in series.values() for q in v]
    if not pts:
        return ""
    x0, x1 = min(q[0] for q in pts), max(q[0] for q in pts)
    y0, y1 = min(q[1] for q in pts), max(q[1] for q in pts)
    x1, y1 = (x1 if x1 > x0 else x0 + 1), (y1 if y1 > y0 else y0 + 1e-9)
    px = lambda x: 60 + (x - x0) / (x1 - x0) * (w - 80)  # noqa: E731
    py = lambda y: h - 40 - (y - y0) / (y1 - y0) * (h - 60)  # noqa: E731
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    out = [f'<svg width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" style="background:#fff;border:1px solid #ccc">']
    for i in range(5):
        y = y0 + (y1 - y0) * i / 4
        out.append(f'<line x1="60" x2="{w - 20}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="#eee"/>'
                   f'<text x="55" y="{py(y) + 4:.1f}" font-size="10" text-anchor="end">{y:.4g}</text>')
        x = x0 + (x1 - x0) * i / 4
        out.append(f'<text x="{px(x):.1f}" y="{h - 24}" font-size="10" text-anchor="middle">{x:.3g}</text>')
    for j, (name, v) in enumerate(series.items()):
        c = colors[j % len(colors)]
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.5" points="'
                   + " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in sorted(v)) + '"/>')
        out += [f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="2.5" fill="{c}"/>' for x, y in v]
        out.append(f'<text x="{w - 24}" y="{16 + 13 * j}" font-size="11" text-anchor="end" fill="{c}">{name}</text>')
    out.append(f'<text x="{w / 2}" y="{h - 6}" font-size="11" text-anchor="middle">{xlabel}</text>'
               f'<text x="12" y="{h / 2}" font-size="11" text-anchor="middle" transform="rotate(-90 12 {h / 2})">{ylabel}</text></svg>')
    return "".join(out)


def write_report(run: Path, ref: dict) -> None:
    """Self-contained report.html for one run: scores vs the reference, train metric, per-index table,
    inner-task amplitude curves and index-training curves (when the run has them)."""
    html = [f"<html><head><meta charset='utf-8'><title>{run.name}</title><style>body{{font:13px sans-serif;margin:20px}}"
            "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:3px 7px;text-align:right}"
            "th{background:#eee}td:first-child,th:first-child{text-align:left}</style></head><body>",
            f"<h2>{run.name}</h2><p>idxfit run report. Reference = {REF_NAME}; same scorer.</p>"]
    for f in FOLDS:
        d = run / f
        if not d.is_dir():
            continue
        html.append(f"<h3>{f}</h3>")
        sc = load(d / f"score_{f}.json")
        if sc:
            html.append(f"<p>held-out score <b>{sc['score']:.4f}</b> (reference {ref[f]['score']:.4f}, "
                        f"Δ {sc['score'] - ref[f]['score']:+.4f}); hard {sc['hard']:.4f} / typical {sc['typical']:.4f} "
                        f"(reference {ref[f]['hard']:.4f} / {ref[f]['typical']:.4f}); amplitude {sc.get('amp')}; "
                        f"effective bank years min/median/max {sc.get('render', {}).get('n_eff_min_median_max')}</p>")
            tr = sc.get("render", {}).get("train_scores") or {}
            if tr:
                html.append("<p>train metric (same emulator rendered for its training scenarios, own year ±2 excluded): "
                            + ", ".join(f"{k} {v['score']:.4f}" for k, v in tr.items()) + "</p>")
            html.append("<table><tr><th>index</th><th>run</th><th>reference</th><th>Δ</th></tr>" + "".join(
                f"<tr><td>{k}</td><td>{v:.4f}</td><td>{ref[f]['per_index'][k]:.4f}</td><td>{v - ref[f]['per_index'][k]:+.4f}</td></tr>"
                for k, v in sc["per_index"].items()) + "</table>")
        inner = load(d / "inner.json")
        if inner:
            ser: dict[str, list[tuple[float, float]]] = {}
            for r in inner:
                ser.setdefault(f"{r['fit']}→{r['val']} ep{r['epoch']}", []).append((r["amp"], r["score"]))
            html.append("<h4>inner tasks (training-only): score vs response amplitude</h4>"
                        + svg_lines(ser, "amplitude", "inner score"))
            ep: dict[str, list[tuple[float, float]]] = {}
            for r in inner:
                if r["amp"] == 1.0:
                    ep.setdefault(f"{r['fit']}→{r['val']}", []).append((r["epoch"], r["score"]))
            if any(len(v) > 1 for v in ep.values()):
                html.append("<h4>inner score vs index-training epoch (amplitude 1)</h4>" + svg_lines(ep, "epoch", "inner score"))
        for mode in ("inner", "final"):
            cur = d / f"curves_{mode}.jsonl"
            if cur.exists() and cur.stat().st_size:
                recs = [json.loads(x) for x in cur.read_text().splitlines()]
                ser2: dict[str, list[tuple[float, float]]] = {}
                for r in recs:
                    if r.get("train_loss") is not None:
                        ser2.setdefault(f"{r['task']} train", []).append((r["epoch"], r["train_loss"]))
                    if r.get("val_loss") is not None:
                        ser2.setdefault(f"{r['task']} held-out", []).append((r["epoch"], r["val_loss"]))
                if ser2:
                    html.append(f"<h4>index-loss curves ({mode}): U-statistic loss per epoch</h4>" + svg_lines(ser2, "epoch", "loss"))
    html.append("</body></html>")
    (run / "report.html").write_text("".join(html))


def main() -> None:
    ref = {f: load(p) for f, p in REF.items()}
    if any(v is None for v in ref.values()):
        raise FileNotFoundError(f"reference score files missing: {[str(REF[f]) for f, v in ref.items() if v is None]}")
    rows = []
    for d in sorted(RUNS.iterdir()):
        write_report(d, ref)
        sc = {f: load(d / f / f"score_{f}.json") for f in FOLDS}
        if not any(sc.values()):
            continue
        done = [f for f in FOLDS if sc[f]]
        mean = sum(sc[f]["score"] for f in done) / len(done) if len(done) == 3 else None
        rows.append((d.name, sc, mean))
    rows.sort(key=lambda r: (r[2] is None, -(r[2] or 0), -(r[1]["ssp126"]["score"] if r[1]["ssp126"] else -1)))
    ref_mean = sum(ref[f]["score"] for f in FOLDS) / 3
    cell = lambda s, f: "—" if s is None else f"{s['score']:.4f} ({s['score'] - ref[f]['score']:+.4f})"  # noqa: E731
    ht = lambda s: "—" if s is None else f"{s['hard']:.4f} / {s['typical']:.4f}"  # noqa: E731
    lines = ["# idxfit — full-res LOSO (stride 4, land cells), same scorer as experiments/tformer", "",
             f"Reference `{REF_NAME}_s0`: " + " / ".join(f"{ref[f]['score']:.4f}" for f in FOLDS)
             + f" (mean {ref_mean:.4f}); hard / typical " + ", ".join(f"{ref[f]['hard']:.4f} / {ref[f]['typical']:.4f}" for f in FOLDS)
             + ". Δ = run − reference on the same fold. Runs with fewer than 3 folds are not results. The reference row is its 243-realization run: for `n729` / `n2187` rows compare with the reference at 729 realizations instead, 0.04615 / 0.18019 / 0.21897 (mean 0.14844).", "",
             "| run | 126 (Δ) | 370 (Δ) | 585 (Δ) | mean (Δ) | hard / typical 126 | 370 | 585 | amp 126 / 370 / 585 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, sc, mean in rows:
        amps = " / ".join("—" if sc[f] is None else f"{sc[f].get('amp', float('nan')):.3f}" for f in FOLDS)
        lines.append(f"| `{name}` | " + " | ".join(cell(sc[f], f) for f in FOLDS)
                     + f" | {'—' if mean is None else f'{mean:.4f} ({mean - ref_mean:+.4f})'} | "
                     + " | ".join(ht(sc[f]) for f in FOLDS) + f" | {amps} |")
    full = [r for r in rows if r[2] is not None]
    if full:
        name, sc, _ = full[0]
        lines += ["", f"## Per-index Δ vs reference — best complete run `{name}`", "",
                  "| index | " + " | ".join(FOLDS) + " |", "|---|---|---|---|"]
        for k in ref["ssp126"]["per_index"]:
            lines.append(f"| {k} | " + " | ".join(
                f"{sc[f]['per_index'][k]:.3f} ({sc[f]['per_index'][k] - ref[f]['per_index'][k]:+.3f})" for f in FOLDS) + " |")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} runs -> {OUT}")


if __name__ == "__main__":
    main()
