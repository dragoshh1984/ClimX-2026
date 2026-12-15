# mvx block-level Optuna search

Script: `scripts/mvx_optuna.py`. Storage: `outputs/mvx/optuna/mvx_optuna.db` (SQLite). Per-trial log:
`outputs/mvx/optuna/<block>_trials.jsonl`. Top 3 per block: `outputs/mvx/optuna/<block>_best.json` (with the
matching `run_mvx.py` flags).

## What it tunes, and against what

Each block tunes one component of the generator on a cheap objective. The objective never uses the held-out fold.

Everything stays inside fold ssp126's training data, as an inner leave-one-out:
- fit on hist + ssp585;
- evaluate against the daily truth of **ssp370**, which is a training SSP of fold ssp126.

No leaderboard score and no ssp126 data enter a trial. Only the final top configs go to a stride-8 held-out sim, as
usual (`scripts/distemu_diag.py`). Promoting a config to a submission then follows the 3-fold rule in `CLAUDE.md`.

### `occ`: occurrence chain

This is an offline re-implementation of the mvx occurrence sim (`OccModel` + anchor). It is vectorized over 871
stride-8 cells and uses 5 realizations × 86 years.

| param | range | sim flag |
|---|---|---|
| chain order | {2, 3} | `--occ mc2\|mc3` |
| oyd strength (year effect on dry-last states) | [0, 1] | `--occ-year s --occ-year-dry` |
| Beta prior pseudo-days | [1, 20] (log) | `--occ-prior` |
| transitions per | season \| month | month: **not wired in run_mvx yet** |

Objective:

`CDD/CDD_mc2 + CWD/CWD_mc2 + SDPEN/SDPEN_mc2`

- CDD and CWD: median over cells of the |climatological bias| of the index.
- SDPEN: median over cells of |log(interannual sd ratio)|, averaged over CDD and CWD.
- Each term is normalized by the plain mc2 value, so mc2 scores 3.0.

The anchor is the 21-year smoothed realized monthly wet fraction of ssp370. It stands in for the marginal's forced
wet probability.

### `tail`: pr upper tail

The marginal is qsnk<K>i pr with the `_ptl` exponential tail. xq is on, but it is inert under ptl. Wet ranks are
drawn iid. The run uses 128 stride-8 cells.

The donor pool **excludes ssp370's own rows** (hist + ssp585 only). Otherwise the reference would contain the target.

| param | range | sim flag |
|---|---|---|
| ptl threshold | [0.95, 0.99] | `--ptl-p0` |
| tail-scale multiplier | [0.8, 1.2] | `--ptl-scale` |
| qsnk K | [45, 150] step 5 | `--marg-pr qsnk<K>i` |
| tricube bandwidth multiplier | [0.6, 2.0] (log) | `--qsnk-h` |

Objective: the mean over {2015–39, 2075–2100} × {p90, p99, p99.9} of the median over cells of |log(sim / truth
wet-day quantile)|. Rx5day/R95p via hseq is not included: one hseq run takes ~30 min, so it is not a cheap objective.

## Caveats

- **qshift is in-sample for ssp370.** The forced qshift curves come from the fold-ssp126 model, whose training
  includes ssp370. So the forced delta is in-sample for the tail block. Under qsnk the delta only bridges a small
  Ĝ gap, so the effect should be small. The donor pool, which drives the tail, is clean.
- **The occ probe differs slightly from the sim.**
  - The probe's year-effect sd is not half-shrunk to the region.
  - The anchor uses the realized wet fraction, not the forced one.
  - These differences shift absolute levels, not rankings, but the top configs must be confirmed in the real sim.
- **Parallel runs are not exactly reproducible.** TPE is seeded per worker (`SEED + worker`), but trial order across
  4–6 parallel workers is not deterministic. The per-trial evaluation itself is seeded (`[SEED, trial number]`).
- **The objective is a proxy.** A lower block objective is not a lower held-out rnNSE. Only the stride-8 sim of the
  top configs counts.

## Run

```
OMP_NUM_THREADS=2 systemd-run --user --scope -p MemoryMax=30G nice -n 10 \
  uv run python scripts/mvx_optuna.py run --block occ  --n-trials 60 --workers 5
OMP_NUM_THREADS=2 systemd-run --user --scope -p MemoryMax=30G nice -n 10 \
  uv run python scripts/mvx_optuna.py run --block tail --n-trials 60 --workers 5
uv run python scripts/mvx_optuna.py best --block occ     # rewrite <block>_best.json from the study
```

The first trials of each study are the baselines, enqueued:
- occ: mc2, and mc3+oyd0.5;
- tail: ptl98, K 90, h 1.

The run_mvx knobs the search needed are module globals with neutral defaults, so runs without the flags are
unchanged:
- `--ptl-scale` → `M.PTL_SCALE`
- `--qsnk-h` → `M.QSNK_H_MULT`
- `--occ-prior` → `M.OCC_PRIOR`

Name codes: `_pts<x>`, `_kh<x>`, `_op<x>`. Non-default ptl thresholds are tagged `_ptl97p5`, i.e. the percentage
with "." written as "p".
