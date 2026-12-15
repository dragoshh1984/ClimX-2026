"""Field-level hybrid search (2026-12-05). For every run with per-index scores on all 3 LOSO folds, split its score into the
temperature-index part (FD SU ID TR GSL TXx TNn WSDI CSDI) and the pr-index part (Rx5day CDD CWD R95p SDII R10mm), each as
its contribution to the 15-index mean. A hybrid (temperature fields from A, pr field from B) scores temp(A) + pr(B).
Oracle/analysis runs are excluded. Selection over many candidates on the same folds is optimistic (winner's curse):
seed noise per fold ≈ ±0.0001."""
import json, glob, re
from collections import defaultdict
P = ['Rx5day', 'CDD', 'CWD', 'R95p', 'SDII', 'R10mm']
F = ('ssp126', 'ssp370', 'ssp585')
runs = defaultdict(dict)
for f in glob.glob('outputs/**/score_ssp*.json', recursive=True):
    if '/oracle' in f: continue
    m = re.search(r'/([^/]+)/(ssp\d+)/score_(ssp\d+)\.json$', f)
    if not m or m.group(2) != m.group(3): continue
    try: pi = json.load(open(f)).get('per_index')
    except Exception: continue
    if isinstance(pi, dict) and len(pi) == 15: runs[m.group(1)][m.group(2)] = pi
# `_ampscmx` arms: ssp370 is inside the task range, so its run lives under the `_ampscm` name (identical model)
for r in list(runs):
    if '_ampscmx' in r and 'ssp370' not in runs[r]:
        twin = r.replace('_ampscmx', '_ampscm', 1)
        if 'ssp370' in runs.get(twin, {}): runs[r]['ssp370'] = runs[twin]['ssp370']
full = {r: v for r, v in runs.items() if all(f in v for f in F)}
def parts(pi): return (sum(v for k, v in pi.items() if k not in P) / 15, sum(pi[k] for k in P) / 15)
T = {r: [parts(full[r][f])[0] for f in F] for r in full}
R = {r: [parts(full[r][f])[1] for f in F] for r in full}
BEST = 'pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi_gmtsm21_ampscmx_cal364_s0'
base = [T[BEST][i] + R[BEST][i] for i in range(3)]
print(f"{len(full)} runs with 3 folds; base {[round(x, 4) for x in base]} mean {sum(base) / 3:.5f}")
def show(d, name):
    print(f"\n{name}: top 8 by 3-fold mean Δ vs the submitted arm")
    for r in sorted(d, key=lambda r: -sum(d[r]))[:8]:
        dd = [d[r][i] - d[BEST][i] for i in range(3)]
        print(f"  {sum(dd) / 3:+.5f}  {' '.join(f'{x:+.4f}' for x in dd)}  {r}")
show(T, "temperature part"); show(R, "pr part")
tb = max(T, key=lambda r: sum(T[r])); rb = max(R, key=lambda r: sum(R[r]))
h = [T[tb][i] + R[rb][i] for i in range(3)]
print(f"\nbest hybrid: temp {tb}\n             pr   {rb}\n  folds {[round(x, 4) for x in h]} mean {sum(h) / 3:.5f} (Δ {sum(h) / 3 - sum(base) / 3:+.5f})")
