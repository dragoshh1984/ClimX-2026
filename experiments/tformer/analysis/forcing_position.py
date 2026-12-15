"""ANALYSIS ONLY — tool 2: where does SSP2-4.5's forcing sit relative to the training scenarios?
Deployment GMT emulator (fit on hist + SSP1-2.6/3-7.0/5-8.5 to the 21-y smoothed GMT, as in the submission), then
per year: Ghat, its 10-y rate, ln CO2, global SO2 / BC (ratio to the historical mean). For each SSP2-4.5 year: the
nearest training (scenario, year) in standardized feature space and its distance; at MATCHED warming (same Ghat),
SSP2-4.5's aerosol and CO2 vs the training scenarios (interpolated along each scenario's Ghat path).
Writes docs/forcing_position.html (self-contained, matplotlib PNGs inlined) and a JSON summary."""
import base64
import io
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import run_roggi as R
from climx.emulate import GmtEmulator

P = R.prepare(Path("data/lite"))
TR = ("ssp126", "ssp370", "ssp585")
ALL = TR + ("ssp245",)
NH = R.N_HIST
yrs = np.arange(1850, 2101)
emu = GmtEmulator().fit([(P["forc"]["ssp126"], P["gsm"]["ssp126"], np.arange(251) < NH)]
                        + [(P["forc"][s], P["gsm"][s], np.arange(251) >= NH) for s in TR])
G = {s: emu.predict(P["forc"][s]) for s in ALL}
def feats(s):
    g = G[s]; rate = np.zeros_like(g); rate[10:] = (g[10:] - g[:-10]) / 10; rate[:10] = rate[10]
    f = P["forc"][s]
    so2 = f["gSO2"] / f["gSO2"][:NH].mean(); bc = f["gBC"] / f["gBC"][:NH].mean()
    return np.stack([g, rate * 10, f["lnCO2"], so2, bc], 1)          # rate in K/decade
NAMES = ["Ghat (K)", "Ghat rate (K/decade)", "ln CO2", "SO2 / hist mean", "BC / hist mean"]
Fe = {s: feats(s) for s in ALL}
train = np.concatenate([Fe[s][NH:] for s in TR] + [Fe["ssp126"][:NH]])
lab = [(s, int(y)) for s in TR for y in yrs[NH:]] + [("hist", int(y)) for y in yrs[:NH]]
mu, sd = train.mean(0), train.std(0)
Z = (train - mu) / sd
z245 = (Fe["ssp245"][NH:] - mu) / sd
dist = np.sqrt(((z245[:, None] - Z[None]) ** 2).sum(-1))
nn = dist.argmin(1)
nn_d = dist.min(1)
# typical nearest-neighbour distance among training SSP years (leave-scenario-out) as the reference scale
ref = []
for s in TR:
    other = np.concatenate([(Fe[t][NH:] - mu) / sd for t in TR if t != s] + [(Fe["ssp126"][:NH] - mu) / sd])
    zs = (Fe[s][NH:] - mu) / sd
    ref.append(np.sqrt(((zs[:, None] - other[None]) ** 2).sum(-1)).min(1))
ref = np.concatenate(ref)
# matched-warming comparison: interpolate each scenario's features along its own Ghat (2015-2100, monotone part)
def at_g(s, gq, j):
    g, x = Fe[s][NH:, 0], Fe[s][NH:, j]
    k = np.argmax(g) + 1
    return np.interp(gq, g[:k], x[:k], left=np.nan, right=np.nan)
gq = Fe["ssp245"][NH:, 0]
matched = {NAMES[j]: {s: at_g(s, gq, j) for s in TR} for j in (1, 2, 3, 4)}
summary = {
    "ssp245_level_2061_80_minus_2005_14": float(G["ssp245"][NH + 46:NH + 66].mean() - G["ssp245"][NH - 10:NH].mean()),
    "nearest_scenario_share": {s: float(np.mean([lab[i][0] == s for i in nn])) for s in TR + ("hist",)},
    "nn_distance_ssp245_median_p90": [float(np.median(nn_d)), float(np.quantile(nn_d, 0.9))],
    "nn_distance_leave_scenario_out_reference_median_p90": [float(np.median(ref)), float(np.quantile(ref, 0.9))],
    "years_beyond_reference_p90": [int(y) for y, d in zip(yrs[NH:], nn_d) if d > np.quantile(ref, 0.9)],
}
print(json.dumps(summary, indent=1))
# figures
def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()
col = {"ssp126": "#1b9e77", "ssp245": "#000000", "ssp370": "#d95f02", "ssp585": "#7570b3"}
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5)); ax = ax.ravel()
for j, n in enumerate(NAMES):
    for s in ALL:
        ax[j].plot(yrs[NH - 30:], Fe[s][NH - 30:, j], color=col[s], lw=2.2 if s == "ssp245" else 1.3, label=s)
    ax[j].set_title(n); ax[j].axvline(2015, color="grey", lw=0.6)
ax[0].legend()
ax[5].plot(yrs[NH:], nn_d, color="k", label="SSP2-4.5 → nearest training year")
ax[5].axhline(np.median(ref), color="grey", ls="--", label="median, leave-scenario-out reference")
ax[5].axhline(np.quantile(ref, 0.9), color="grey", ls=":", label="90th pct reference")
ax[5].set_title("distance to the nearest training year (standardized)"); ax[5].legend(fontsize=8)
f1 = png(fig)
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for a, (n, d) in zip(ax, matched.items()):
    for s in TR:
        a.plot(gq, d[s], color=col[s], label=s)
    j = NAMES.index(n)
    a.plot(gq, Fe["ssp245"][NH:, j], color="k", lw=2.2, label="ssp245")
    a.set_xlabel("Ghat (K)"); a.set_title(f"{n} at matched warming")
ax[0].legend(fontsize=8)
f2 = png(fig)
share = summary["nearest_scenario_share"]
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>ClimX — where SSP2-4.5's forcing sits</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;line-height:1.45}}img{{max-width:100%}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px}}</style></head><body>
<h1>Where SSP2-4.5's forcing sits relative to the training scenarios</h1>
<p>Analysis only (experiments/tformer/analysis/forcing_position.py). Ghat = the deployment GMT emulator (fit on hist +
SSP1-2.6/3-7.0/5-8.5 to the 21-year smoothed GMT). The κ level of SSP2-4.5 (2061-80 minus 2005-14 Ghat) is
<b>{summary['ssp245_level_2061_80_minus_2005_14']:.3f} K</b>.</p>
<h2>Nearest training year</h2>
<table><tr><th>nearest scenario</th>{''.join(f'<th>{k}</th>' for k in share)}</tr>
<tr><td>share of SSP2-4.5 years</td>{''.join(f'<td>{v:.0%}</td>' for v in share.values())}</tr></table>
<p>Distance to the nearest training year: median {summary['nn_distance_ssp245_median_p90'][0]:.2f}, 90th pct
{summary['nn_distance_ssp245_median_p90'][1]:.2f}; the same measure for a held-out training scenario (how far our LOSO
folds already extrapolate): median {summary['nn_distance_leave_scenario_out_reference_median_p90'][0]:.2f}, 90th pct
{summary['nn_distance_leave_scenario_out_reference_median_p90'][1]:.2f}.
Years beyond that 90th pct: {summary['years_beyond_reference_p90'] or 'none'}.</p>
<img src="data:image/png;base64,{f1}">
<h2>At matched warming</h2><p>Each scenario's rate, CO2 and aerosol interpolated along its own Ghat path, compared at
the Ghat SSP2-4.5 reaches each year. Where the black line leaves the coloured band, SSP2-4.5 has a forcing mix the
training scenarios never show at that warming level.</p><img src="data:image/png;base64,{f2}">
</body></html>"""
Path("docs/forcing_position.html").write_text(html)
Path("experiments/tformer/analysis/forcing_position.json").write_text(json.dumps(summary, indent=1))
