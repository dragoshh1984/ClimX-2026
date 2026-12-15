# idxfit journal

Reference (best temperature arm, `pangolin_qdm_shift_…_allfeat-noaerreghemi_gmtsm21_ampscmx_cal364_s0`):
SSP1-2.6 0.0460 (hard 0.0371, typ 0.0583) / SSP3-7.0 0.1798 / SSP5-8.5 0.2184 (file) — seed noise ±0.0001.

## 2026-12-08 23:40 — design
- Read guide, CLAUDE.md, tformer README / ITERATE / JOURNAL (oracle and gate entries), research synthesis.
- PLAN.md: three formulations; built #1 `idxfit` (score-trained warp emulator). New files only:
  `src/climx/idxfit.py`, `scripts/run_idxfit.py`.

## 2026-12-08 23:55 — plumbing
- Smoke (300 cells, 3 realizations; numbers meaningless): `verify`, `inner` (2 epochs, 2 amplitudes), `final` run end
  to end → `outputs/smoke_runs/idxfit/`.
- `--mode verify`, all 6963 cells, one rendered SSP1-2.6 realization: torch indices vs `climx.indices.annual_indices`
  identical for FD SU ID TR GSL TXx TNn WSDI CSDI Rx5day CDD CWD R10mm; R95p max |Δ| 1e-3 of mean 249, SDII 1.5e-5 of 5.
  ⇒ the GPU index path is the scorer's index code.

## 2026-12-08 23:59 — v0 `idxfit_g-g2-gslow_bank1950_h0.6_mom_n243_gmtsm21_cal364_s0` (moment fit only), SSP1-2.6
- Config: features Ĝ, Ĝ², Ĝ-slow (ridge pen 1 on the last two), bank 1950–2014 + SSP3-7.0 + SSP5-8.5 (237 years),
  kernel 0.6 K, 243 realizations, no index training, amplitude 1. Whole fold (load + fit + render + score) 107 s on the GPU.
- **0.0406** (hard 0.0337, typ 0.0527) vs ref 0.0460 ⇒ −0.0054. Per index (Δ vs ref): SU 0.020 (−0.021), WSDI 0.025
  (−0.012), TXx 0.007 (−0.010), TNn −0.014 (−0.006), TR 0.087 (−0.005), ID −0.004, CSDI −0.004, R95p −0.004,
  R10mm −0.004, FD −0.002, GSL −0.002, CDD −0.002, SDII −0.002, Rx5day −0.001, CWD −0.001.
- Reading: a 3-feature mean + scale warp is already within 0.0054 of the 18-feature quantile ridge + κ; the gap sits
  in the warm-tail indices (SU, WSDI, TXx).

## 2026-12-09 00:02 — v1 index training, per-cell (`…_ix60…`, inner tasks of the SSP1-2.6 fold, R = 60, lr 0.003, batch 12)
| inner task | epoch 0 (moment fit) | 5 | 10 | 20 | 40 | 60 |
|---|---|---|---|---|---|---|
| fit SSP3-7.0 → score SSP5-8.5 | 0.2128 | 0.2134 | 0.2136 | 0.2133 | 0.2131 | 0.2131 |
- Held-out U-statistic loss 0.2788 → 0.2775 (epoch 10) → 0.2780; training loss does not fall (0.39–0.41, noise);
  parameter drift dA rms 0.026 K after 70 steps = lr·√steps, i.e. a random walk ⇒ the per-cell index gradient is
  noise-dominated (one cell, ~150 noisy years).
- Amplitude 0.85 on this task: 0.2097 vs 0.2128 (worse, as expected at a high warming level).
- Falsifier outcome: per-cell index training gains ≤ +0.0008 on the inner score and fades ⇒ not the lever in this
  parametrization. Stopped the run after the first task (second task started at 0.1737 for fit SSP5-8.5 → SSP3-7.0).
  Next: (a) pooled index training (offsets shared per AR6 region / globally: gradient noise ÷ √cells),
  (b) amplitude from the inner tasks, (c) asymmetric scale, (d) richer feature spec — all selected on inner score.
- Side observation: the moment-fit warp fitted on ONE training SSP scores 0.2128 on SSP5-8.5 and 0.1737 on SSP3-7.0
  (ref with two SSPs: 0.2184 / 0.1798).

## 2026-12-09 00:10–00:35 — inner-task scans for the SSP1-2.6 fold (training-only tasks, moment fit, R = 60)
Score of each task at its best amplitude on the grid (full grids in each run's `inner.json`):
| variant (changes vs `g-g2-gslow_bank1950_h0.6_mom`) | fit 370 → 585 | fit 585 → 370 | amp → fold |
|---|---|---|---|
| base | 0.2128 (amp 0.9–1.0) | 0.1751 (0.9) | 0.888 |
| `_asym` (separate scales above / below the forced mean) | 0.2127 | 0.1748 | 0.891 |
| spec `g-g2-gslow-co2-gaer-aer` (13 features, pen 1) | 0.2093 | 0.1732 | 0.854 |
| `h1` (kernel 1.0 K) | 0.2108 | 0.1757 | 0.836 |
| `h0.4` | 0.2105 | 0.1718 | 0.919 |
- Inner choice: base (3 features, h 0.6, symmetric scale). Aerosol features and `_asym` do not pay on the inner tasks.
- Amplitude: task optimum 0.93 at SSP3-7.0 (level 1.41 K), 0.95 at SSP5-8.5 (1.74 K) → straight line to SSP1-2.6
  (0.77 K) = 0.888 (5-point grid 0.7–1.1). The line is a 2-point extrapolation; the value moves 0.84–0.92 across
  the kernel variants, so ±0.04 is its honest uncertainty.

## 2026-12-09 00:19 — `idxfit_g-g2-gslow_bank1950_h0.6_mom_amp0.888_n243_gmtsm21_cal364_s0`, SSP1-2.6
- **0.0422** (hard 0.0343, typ 0.0542) vs ref 0.0460 ⇒ −0.0038; vs amplitude 1: +0.0016.
- Per index (Δ vs ref): SU 0.027 (−0.014), WSDI 0.027 (−0.009), TXx 0.009 (−0.008), TNn −0.012 (−0.005),
  ID 0.025 (−0.004), R95p −0.004, R10mm −0.004, CDD −0.002, SDII −0.002, TR −0.001, GSL −0.001, CSDI −0.001,
  Rx5day −0.001, CWD −0.001, FD +0.000.
- Error split (scratch `decomp.py`: region-equal mean of error variance / truth variance; level = 86-y mean error,
  slow = 21-y running mean of the rest, fast = remainder):
  | index | ref level / slow / fast | idxfit level / slow / fast |
  |---|---|---|
  | SU | 0.039 / 0.071 / 0.867 | 0.055 / 0.100 / 0.874 |
  | TXx | 0.029 / 0.064 / 0.906 | 0.039 / 0.072 / 0.912 |
  | WSDI | 0.040 / 0.067 / 0.858 | 0.051 / 0.076 / 0.865 |
  | TR | 0.073 / 0.067 / 0.813 | 0.070 / 0.079 / 0.816 |
  | GSL | 0.146 / 0.090 / 0.454 | 0.105 / 0.067 / 0.435 |
  | R10mm | 0.030 / 0.063 / 0.962 | 0.038 / 0.064 / 0.964 |
  Reading: the loss is bias, not variance — the warm-tail indices carry more level error and more slow (forced-trend
  shape) error; the fast part is the truth's own weather (≈ 0.87–0.96 for both). Floors: slow ≈ 0.062 (the truth's
  decadal noise), level ≈ 0.02–0.03. Both arms are within ~0.01 nNSE of the floor on this fold, so SSP1-2.6 can only
  separate arms by a few 0.001.

## 2026-12-09 00:28 — v2 pooled index training `…_ix30_lvregion…` (offsets per AR6 region, inner tasks, R = 60)
| inner task | epoch 0 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| fit 370 → 585 | 0.2128 | 0.2134 | 0.2136 | 0.2136 | 0.2135 |
| fit 585 → 370 | 0.1737 | 0.1737 | 0.1737 | 0.1736 | 0.1736 |
- Held-out U-loss 0.2790 → 0.2775 (task 1), 0.3223 → 0.3224 (task 2). Region offsets move (Ar rms 0.04 K) but the score
  gain is +0.0008 on one task and 0 on the other; same size as the per-cell training.
- Reading (nn-forensics style checks that cleared plumbing): gradients flow (parameters move at lr·√steps for cells,
  coherently for regions); forward values are the exact indices (verify mode); the loss is dominated by the truth's own
  weather noise (U-loss ≈ 0.28–0.40 of variance is irreducible), so the learnable part is a few 0.001 of it.
  Index training is **inconclusive / ≈ +0.0004 mean** in this parametrization — not a verdict on the objective:
  the moment fit already reproduces the training indices to within noise, so the next formulation to try with this
  objective is one where the moment fit is NOT available (tail-shape or persistence parameters).

## 2026-12-09 00:36–00:50 — `idxfit_g-g2-gslow_bank1950_h0.6_mom_ampx_n243_gmtsm21_cal364_s0`, all three folds
`--amp x` (amplitude from the fold's two inner tasks, 4-point grid 0.8–1.1; see `inner_amp.json` per fold). ~4.5 min per
fold including the inner tasks. Folds were run before passing the 0.002 screen because a fold costs minutes here, and the
three folds are needed to see whether the deficit is fold-specific. Not a winner claim.
| fold | amp used | score | vs ref | hard | typical | train metric (own SSPs, ±2 y excluded, R 60) |
|---|---|---|---|---|---|---|
| SSP1-2.6 | 0.894 | 0.0421 | −0.0039 | 0.0342 | 0.0541 | 370 0.1807 / 585 0.2256 |
| SSP3-7.0 | 0.832 | 0.1758 | −0.0040 | 0.0621 | 0.1882 | (not logged in that run) |
| SSP5-8.5 | 0.882 | 0.2144 | −0.0040 | 0.0842 | 0.2260 | 126 0.0431 / 370 0.1796 |
| mean | | 0.1441 | −0.0040 | | | |
Ref: 0.0460 (hard 0.0371, typ 0.0583) / 0.1798 (0.0628, 0.1922; `_s1` file) / 0.2184 (0.0848, 0.2302).
Per index Δ vs ref (126 / 370 / 585): WSDI −0.009 / −0.014 / −0.018; TXx −0.008 / −0.010 / −0.010;
SU −0.015 / −0.004 / −0.013; TR −0.001 / −0.006 / −0.012; TNn −0.005 / −0.005 / −0.008; ID −0.004 / −0.012 / +0.002;
FD 0.000 / −0.007 / +0.004; CSDI −0.001 / +0.002 / +0.005; GSL −0.001 each; pr indices −0.001…−0.004.
- The deficit is the same −0.004 on every fold and sits in the TAIL indices (WSDI, TXx, SU, TR, TNn). FD / ID / CSDI /
  GSL are level with or above the ref on SSP5-8.5.
- The train metric is no better than the ref's HELD-OUT score (SSP1-2.6 in-sample 0.0431 < ref held-out 0.0460) ⇒ the gap
  is model-form bias (a mean + symmetric-scale warp cannot move the tails separately), not transfer variance.
- Inner grid weakness: on folds 370 and 585 the task "score SSP1-2.6" hit the lower grid edge (0.80) ⇒ widen the
  grid to 0.6 for those folds.
- Next (v3): `_tail` — piecewise-linear anomaly map with its own hot / cold tail slopes (moment fit on mean tail
  excess, then index training, which is where the index objective has something the moments do not give).

## 2026-12-09 00:50–01:05 — diagnostics on the held-out SSP1-2.6 fold (NOT selections) and `_tail` moment fit
| run (all `…_mom…_n243_gmtsm21_cal364_s0`) | SSP1-2.6 | vs ref | note |
|---|---|---|---|
| `g-g2-gslow … amp0.78` | 0.0429 | −0.0031 | the ref's own κ; amplitude is not the gap (0.888 → 0.0422) |
| `g-g2-gslow … _asym_amp0.888` | 0.0421 | −0.0039 | no change |
| `g-g2-gslow-co2-gaer-aer … amp0.85_pen10` | **0.0443** | **−0.0017** | aerosol + CO₂ features, ridge pen 10: SU −0.009, WSDI −0.005, TXx −0.005, rest ≥ −0.003 |
- Inner tasks for the aerosol spec at pen 10: 0.2131 / 0.1751 (base 0.2128 / 0.1751) ⇒ neutral-to-positive on the
  training-only tasks (at pen 1 it was −0.003 / −0.002). Adopted: it is non-inferior on the inner tasks and the
  physical reason is a priori (scenarios differ in aerosols at equal GMT; the guide's own warning).
- Error split on SSP3-7.0 / SSP5-8.5 (3-feature arm vs ref): the deficit is the SLOW part (21-y error shape):
  WSDI 0.044 vs 0.034–0.036, TXx 0.045–0.046 vs 0.038–0.040, ID 0.066 vs 0.056 (370); level and fast parts equal.
  ⇒ missing time-shape of the forced response = missing forcing features, not the tail form.
- `_tail` moment fit (inner tasks): 0.2124 / 0.1747 vs base 0.2128 / 0.1751 ⇒ per-cell tail slopes from the mean tail
  excess do not help (slightly noisier). Region-pooled index training of the tail slopes crashed with a GPU OOM
  (loader temporaries stayed reserved; fixed with `empty_cache`), to be rerun.

## 2026-12-09 01:08 — Gate #0 (analysis only): shared decadal variability from the common 2014 branch state?
Idea: all SSPs start from the same ocean state, so slow internal variability could be common to the training SSPs and
the target for decades; a calendar-proximity bonus in the bank draw would then carry it. Test (scratch `shared_ic.py`):
per cell and index, residual of the truth about a cubic in time per scenario; pooled cross-SSP correlation by period;
control = the same correlation at a 30-year lag.
| | annual 2015–19 | 2020–29 | 2030–44 | 5-y blocks 2015–29 | lag-30 control |
|---|---|---|---|---|---|
| temperature indices (range) | +0.02 … +0.12 | −0.01 … +0.03 | −0.03 … +0.04 | +0.01 … +0.13 | −0.03 … +0.02 |
| precipitation indices | −0.04 … +0.02 | ≈ 0 | ≈ 0 | 0 … +0.03 | ≈ 0 |
- Shared variability exists only in 2015–19 (annual r ≈ 0.08, the known ENSO-phase memory) and is gone by the 2020s;
  the large late-period values for FD / ID / GSL (0.34–0.59) are shared forced structure the cubic cannot follow, not
  initial-condition memory. ⇒ no decadal lever; the calendar-proximity kernel was not built.

## 2026-12-09 01:04–01:15 — feature specs with inner-chosen amplitude (`--amp x`, grid 0.6–1.1), SSP1-2.6
| run (`idxfit_<spec>_bank1950_h0.6_mom_ampx_pen10_n243_gmtsm21_cal364_s0`) | amp | SSP1-2.6 | vs ref | hard | typical | train metric 370 / 585 |
|---|---|---|---|---|---|---|
| `g-g2-gslow-co2-gaer-aer` (13 features) | 0.884 | **0.0440** | −0.0020 | 0.0366 | 0.0560 | 0.1813 / 0.2261 |
| `g-g2-gslow-co2-gaer-aer_allfeat-noaerreghemi` (the ref's 18 codes) | 0.888 | **0.0441** | −0.0019 | 0.0379 | 0.0562 | — |
- Both at the edge of the 0.002 screen. The ref's 12 extra research codes add nothing over CO₂ + aerosols here.
- Per index (aerosol spec, Δ vs ref): SU −0.011, WSDI −0.006, TXx −0.005, TNn −0.003, FD +0.002, all others within ±0.001.
- Error split (ref | idxfit; level / slow / fast): SU 0.039 / 0.071 / 0.867 | 0.047 / 0.099 / 0.874;
  TXx 0.029 / 0.064 / 0.906 | 0.033 / 0.072 / 0.912; WSDI 0.040 / 0.067 / 0.858 | 0.045 / 0.076 / 0.865;
  FD 0.047 / 0.065 / 0.894 | 0.040 / 0.068 / 0.895; CSDI 0.035 / 0.060 / 0.951 | 0.027 / 0.063 / 0.952.
  The remaining gap is the slow (21-y) error of the hot-tail indices — SU above all — plus ~0.006 more fast error there.
- Queued diagnostics on this fold to locate it: no scale change (`_pens1e6`), shrunk scale (`_pens10`), `_tail`,
  adaptive kernel (`ne40`), 729 realizations.

## 2026-12-09 01:15–01:43 — 3 folds for the aerosol and full specs; amplitude rule is the main loss
Reference: 0.0460 / 0.1798 / 0.2184 (mean 0.1481). All `bank1950_h0.6_mom_pen10_n243_gmtsm21_cal364_s0`.
| spec | amplitude rule | amp 126 / 370 / 585 | 126 | 370 | 585 | mean | vs ref |
|---|---|---|---|---|---|---|---|
| `g-g2-gslow-co2-gaer-aer` | `_ampx` (own inner tasks, linear in warming level) | 0.884 / 0.800 / 0.922 | 0.0440 | 0.1742 | 0.2169 | 0.1450 | −0.0030 |
| `…_allfeat-noaerreghemi` (18 codes) | `_ampx` | 0.888 / 0.801 / ~0.92 | 0.0441 | 0.1742 | 0.2176 | 0.1453 | −0.0028 |
| `g-g2-gslow-co2-gaer-aer` | fixed = the reference's own training-only kappa (`shift.ampsc.applied_kappa` in its score json) | 0.783 / 0.90 / 0.947 | **0.0448** | **0.1791** | **0.2175** | **0.1471** | **−0.0009** |
- hard / typical for the last row: 0.0370 / 0.0567, 0.0645 / 0.1914, 0.0842 / 0.2295 (ref 0.0371 / 0.0583, 0.0628 / 0.1922, 0.0848 / 0.2302).
- Per-fold gap with the reference's amplitudes: −0.0012 / −0.0007 / −0.0008. Per index on 370/585 everything is within ±0.004
  (SU −0.004, TR −0.003, FD/GSL/CSDI ≥ ref); on 126 SU −0.006, TXx −0.005, WSDI −0.005, TNn −0.003, FD +0.003, TR +0.003.
- So ~2/3 of the earlier −0.003 was amplitude selection, not the emulator: my inner optimum is noisy (fold 370: tasks give 0.698 and
  0.851 → 0.80, while 0.90 scores +0.005 better). The inner fits see one SSP only, and the linear extrapolation in level amplifies that noise.
- Honest caveat: the third row borrows a number from the other pipeline (training-only, no leaderboard, but not self-contained).
  Next: a steadier own rule (shared amplitude across tasks / shrink toward the task mean), judged on inner tasks only.
- Field-level hybrid check on 126 (temps from each arm + analog precipitation): ref 0.0462, idxfit(ampx) 0.0446 — precipitation is not the gap.

## 2026-12-09 01:45–01:52 — structural diagnostics on SSP1-2.6 (held-out fold: diagnosis only, not selection)
Base `g-g2-gslow-co2-gaer-aer … mom_amp0.783_pen10`: 0.0448 (hard 0.0370, typ 0.0567).
| change | name part | score | hard | typical |
|---|---|---|---|---|
| no forced change of anomaly scale | `_pens1e+06` | 0.0444 | 0.0338 | 0.0565 |
| shrunk scale response | `_pens10` | 0.0443 | 0.0361 | 0.0564 |
| piecewise tail map | `_tail` | 0.0446 | 0.0375 | 0.0565 |
| adaptive kernel (n_eff ≥ 40) | `h0.6ne40` | 0.0448 | 0.0370 | 0.0567 |
- Everything within ±0.0005: the anomaly-scale, tail and kernel parts are not where the remaining −0.0012 sits.
  The scale response is worth ~+0.0004 overall and +0.003 on the hard cohort (FD +0.003), so it stays.
- The residual gap is the same four indices in every variant: SU −0.006, TXx −0.005, WSDI −0.005, TNn −0.003.
  Hypothesis (untested): it is in the monthly-mean shift of the warm season or in which bank years are drawn, not in the warp shape.

## 2026-12-09 01:52–02:13 — inner scans (training-only selection), spec `g-g2-gslow-co2-gaer-aer`, pen 10
Best inner score over the amplitude grid, fold-585 tasks (126→370 / 370→126); base = 0.1504 / 0.0387.
| change | 126→370 | 370→126 | reading |
|---|---|---|---|
| `_pool0.1` (hierarchical region-pooled moment fit) | 0.1464 | 0.0350 | worse; also worse on fold-126 tasks (0.2077 / 0.1675 vs 0.2131 / 0.1751) |
| `_pen30` | 0.1498 | 0.0373 | worse |
| `_pen3` | 0.1497 | 0.0387 | tie |
| `h0.6ne30` (adaptive kernel) | 0.1504 | 0.0387 | identical — kernel never falls below 30 effective years on these tasks |
| `ix20_lvregion` (region-pooled index training) | 0.1474 (ep 10) | 0.0307 (ep 10) | worse than epoch 0 on both tasks; with aerosol features the index gradient overfits. Hard cohort rose 0.0277 → 0.0353 on 126→370, the only positive |
| `ix20_tail_lvregion` | — | — | CUDA OOM again at batch 16 (31 GB card); not measured |
- Nothing beats the plain moment fit at pen 10. Config stays `…_mom_pen10`.
- `--pool 1`, `--pool-shape` not run (pool 0.1 already clearly negative on 4 tasks; shape response shown to be worth ≤0.0005).

## 2026-12-09 02:14–02:24 — seed noise and realization count (best config, reference amplitudes)
| run | 126 | 370 | 585 | mean |
|---|---|---|---|---|
| `…_mom_amp<0.783/0.9/0.947>_pen10_n243_…_s0` | 0.0448 | 0.1791 | 0.2175 | 0.1471 |
| same, `_s1` | 0.0450 | 0.1790 | 0.2175 | 0.1472 |
| `…_amp0.783_pen10_n729_…_s0` | 0.0452 | — | — | — |
- Seed noise ≈ ±0.0001 per fold, so the −0.0009 mean gap to the reference (0.1481) is real, small, and the same sign on all folds.
- 729 instead of 243 realizations: +0.0004 on SSP1-2.6 (one fold, one seed; about 4× seed noise). Not run on 370/585.
- Status: not ahead of the reference on the 3-fold mean → no submission file built. Open, not closed.
- Next: (1) own amplitude rule that does not borrow the reference's kappa; (2) R=729 on 3 folds; (3) warm-season mean shift /
  bank-year choice for SU, TXx, WSDI, TNn on SSP1-2.6; (4) F2 `spacetime` from PLAN.md is still unbuilt.

## 2026-12-09 06:47–07:06 — resumed; v2 = own closed-form amplitude rule `_ampms` (self-contained)
- Gate first (CPU analysis, `amp_eb.py` in scratchpad): is the amplitude < 1 just coefficient estimation noise? No — the analytic
  shrinkage S/(S+N) from the ridge covariance is 0.99–1.00 on all 6 inner tasks and 3 finals. The shrink is structural.
- What it is: the pooled slope of the TRUE monthly-mean anomaly on the predicted forced signal depends on the TARGET scenario, not
  on the fit set: target SSP1-2.6 0.74 / 0.75 (inner) and 0.71 (final fit, held-out diagnostic); SSP3-7.0 0.93 / 0.97 / 0.94;
  SSP5-8.5 1.01 / 0.97 / 1.04. Within SSP1-2.6: tasmax 0.79, tasmin 0.70; JJA 0.83, DJF 0.73; >50N 0.72, 20–50N 0.90;
  2015–44 0.72, 2045–74 0.84, 2075–2100 ~1.0.
- Rule `--amp ms`: that slope on the two inner tasks (closed form, no index rendering, no parabola), straight line in warming
  level, clipped 0.5–1. Gives 0.792 / 0.891 / 1.000 (unclipped 1.076) vs the reference's κ 0.783 / 0.90 / 0.947.
- GPU memory: bank concatenated per variable, historical indices / render / moment fit in blocks, `--gpu-gb` hard cap.
  Peak now < 14 GB; regression check reproduces 0.1791 / 0.0645 / 0.1914 on SSP3-7.0 exactly.

| run `idxfit_g-g2-gslow-co2-gaer-aer_bank1950_h0.6_mom_ampms_pen10_n243_gmtsm21_cal364_s0` | score | vs ref | hard | typical |
|---|---|---|---|---|
| SSP1-2.6 | 0.0447 | −0.0013 | 0.0369 | 0.0567 |
| SSP3-7.0 | 0.1789 | −0.0009 | 0.0645 | 0.1912 |
| SSP5-8.5 | 0.2172 | −0.0012 | 0.0829 | 0.2295 |
| mean | 0.1469 | −0.0012 | | |
- Self-contained result is now within 0.0002 of the borrowed-κ one (0.1471). Caveat: I chose this rule knowing which amplitudes
  score well on the held-out folds; its justification (closed form, low noise) is independent, but the choice is not blind.
- Next (v3): the slope differs by variable and season (summer tasmax needs less shrink) → `_ampmsvm`, `_ampmsrvm`.

## 2026-12-09 07:06–07:15 — v3 amplitude granularity, SSP1-2.6 screen (all flat)
Base v2 `…_mom_ampms_pen10_n243…_s0`: 0.0447 (hard 0.0369, typ 0.0567).
| version | name part | SSP1-2.6 | hard | typical | note |
|---|---|---|---|---|---|
| v3a slope per variable × month | `_ampmsvm` | 0.0447 | 0.0370 | 0.0567 | table 0.64–0.88 (JJA–SON higher); TXx −0.004 instead of −0.005 |
| v3b slope per AR6 region × variable × month | `_ampmsrvm` | 0.0447 | 0.0366 | 0.0566 | SU −0.004 instead of −0.007, others slightly down |
| v3c amplitude on the temperature mean shift only (as the reference does) | `_ampmsT` | 0.0446 | 0.0369 | 0.0566 | precipitation at amplitude 1 is not better |
- All inside seed noise (±0.0001). Finer amplitudes are not where the gap is. Not run on 370/585 (no gain to confirm).
- Gate (CPU, `carry.py`): do the training SSPs' in-sample residuals, as 20-year means per cell-month, predict the held-out
  scenario's residual in the same period? r = −0.2…+0.2 (one exception: SSP5-8.5 2075–2100 vs SSP3-7.0, r 0.30). A calendar-year
  residual carry-over has almost nothing to carry; not built.
- Where the SSP1-2.6 gap is (`where.py`, per-cell error / truth variance, mean over cells; reference | idxfit):
  SU bias² 0.0337 | 0.0385, anomaly error 0.8903 | 0.8991 (mostly tropics: bias² 0.0525 | 0.0636, anomaly 0.815 | 0.840);
  TXx bias² 0.0358 | 0.0411, anomaly 0.9529 | 0.9565; WSDI bias² 0.0351 | 0.0403, anomaly 0.9252 | 0.9283;
  TNn bias² 0.0337 | 0.0366, anomaly 0.9810 | 0.9834; FD bias² 0.0355 | 0.0316 (idxfit better).
  About half of the gap is the 86-year mean level of the tail indices, half the year-to-year part. My predictions vary
  slightly MORE than the reference's (SU pred variance 0.135 vs 0.125) with the same covariance with truth → extra variance
  that is not signal. Hypothesis: the realization mean is noisier, or the tail level of the warped days is slightly off.
- Next: realization count (729 on 3 folds) and the infinite-realization limit as a diagnostic (`_nlim`, analysis only).

## 2026-12-09 07:16–07:34 — realization count with the self-contained rule (`_ampms`)
| run `…_mom_ampms_pen10_n<R>_…_s0` | 126 | 370 | 585 | mean | vs ref (n243) |
|---|---|---|---|---|---|
| n243 | 0.0447 | 0.1789 | 0.2172 | 0.1469 | −0.0012 |
| n729 | 0.0451 | 0.1791 | 0.2173 | 0.1472 | −0.0009 |
| nlim (analysis only: every bank year × its draw probability) | 0.0452 | — | — | — | — |
- n729 hard / typical: 0.0378 / 0.0570, 0.0649 / 0.1914, 0.0835 / 0.2296.
- R → ∞ is reached by 729 (0.0451 vs 0.0452). More draws are worth +0.0003 on the mean; the finite BANK (≈128 effective
  years under h = 0.6 K) is the remaining sampling noise, not the draw count.
- `_nlim` is a diagnostic, not a submission path: it is a probability-weighted mean of index maps.
- Next: kernel width re-scanned on the inner tasks in the noise-free limit (h 0.6 / 1 / 1.5 / 3 / 10). The earlier scan
  (h 0.4 / 1.0) was at 60 realizations with the 3-feature spec and no amplitude, i.e. inside its own noise.

## 2026-12-09 07:34–08:32 — donor kernel in the noise-free limit (inner tasks of fold 585, `--inner-real 0`), ordering check
Best score over amplitudes 0.8 / 0.9 / 1 (126→370 / 370→126), spec `g-g2-gslow-co2-gaer-aer`, pen 10:
| kernel | 126→370 | 370→126 |
|---|---|---|
| GMT h 0.2 K | 0.1508 | 0.0282 |
| GMT h 0.3 K | 0.1526 | 0.0349 |
| GMT h 0.4 K | 0.1532 | 0.0382 |
| **GMT h 0.6 K (current)** | **0.1535** | **0.0405** |
| GMT h 1 K | 0.1530 | 0.0402 |
| GMT h 1.5 K | 0.1518 | 0.0396 |
| GMT h 3 K | 0.1504 | 0.0390 |
| GMT h 10 K (≈ uniform bank) | 0.1498 | 0.0387 |
| least-warp `h0.3kwarp` (n_eff 25–50) | 0.1518 | 0.0303 |
| least-warp `h0.5kwarp` (n_eff 45–70) | 0.1531 | 0.0377 |
| least-warp `h0.8kwarp` (n_eff 83) | 0.1535 | 0.0406 |
- h = 0.6 K is the optimum of the GMT kernel on both tasks: narrower loses to bank noise, wider to warp error.
- `--kernel warp` (new: distance = predicted monthly-mean shift a donor needs, all forcing features, residual-sd units) ties the
  GMT kernel at h 0.8 (+0.0001 on one task). Not screened on the held-out fold: nothing to confirm. Wider (1.0–1.2) not scanned.
- Ordering fix (tasmax ≥ tas ≥ tasmin restored by max/min) could bias TXx up and TNn down: measured on SSP1-2.6, it touches
  0.011 % of days by 9e-6 K on average. Not the cause of the tail-index gap.
- State: every training-supported knob around the current design is flat within ±0.0003. Self-contained best
  `…_mom_ampms_pen10_n729_…_s0` = 0.0451 / 0.1791 / 0.2173, mean 0.1472 vs reference 0.1481 (n243). No submission built.
- Still open (not closed): F2 `spacetime`; a tail-index-specific response (SU in the tropics over-responds: slope of truth on
  prediction 0.79 vs the reference's 0.875); least-warp kernel at h 1.0–1.2; 3-fold runs of `_ampmsrvm`.

## 2026-12-09 08:33–08:45 — resumed again; v4 tail-specific response = rank-based quantile-delta warp (`--warp qd`)
- Mechanism: per-cell ridge of each within-month temperature quantile level (tformer cache `qstats_*`, 7 levels 0.02…0.98 or
  15 levels 0.005…0.995) on the features; a donor day with rank position p inside its own month moves by the predicted change
  of that quantile. The hottest days of a month get their own forced response. Precipitation keeps the moment warp.
- GPU: bank filled in place, render in 11-year blocks, moment fit in 8 cell blocks → peak 11.6 GB (cap `--gpu-gb 13`);
  regression `mom_amp0.9` on SSP3-7.0 reproduces 0.17908.

| SSP1-2.6 screen, `…_ampms_pen10_n243…_s0` | score | vs ref (0.0460) | hard | typical | SU | TXx | WSDI | TNn |
|---|---|---|---|---|---|---|---|---|
| `mom` (v2) | 0.0447 | −0.0013 | 0.0369 | 0.0567 | −0.007 | −0.005 | −0.005 | −0.003 |
| `qd` (7 levels) | 0.0448 | −0.0012 | 0.0363 | 0.0568 | −0.006 | −0.004 | −0.005 | −0.002 |
| `qdlv15` (15 levels) | 0.0448 | −0.0012 | 0.0363 | 0.0568 | −0.006 | −0.004 | −0.005 | −0.002 |
- A fully quantile-dependent tail response moves the tail indices by ≤ 0.001 and the score by +0.0001. Four different warp
  shapes now give 0.0446–0.0448 (mean + scale, 3-piece tail, quantile-delta 7 and 15 levels): the SHAPE of the forced
  response is not where the 0.0012 sits.
- Found while reading the reference's code for the comparison: its donor draws do not use the emulated GMT on both sides.
  Donor years are placed by their scenario's smoothed TRUE GMT (`P["gsm"]`), the target by a two-box emulator fitted to annual
  GMT; mine uses the 21-y emulated GMT for both. That is the one structural difference left → `--draw-g gsm|pang` (v5).
- First try of `_ampmsrvm` on 370 / 585 died on GPU memory (13 GB cap, before the memory fix); rerun queued.

## 2026-12-09 08:45–08:55 — `_ampmsrvm` on the other folds; v5 donor placement (`--draw-g`)
| run (`…_pen10_n243…_s0`) | 126 | 370 | 585 | mean | note |
|---|---|---|---|---|---|
| `mom_ampms` (v2, baseline) | 0.0447 | 0.1789 | 0.2172 | 0.1469 | |
| `mom_ampmsrvm` (region × variable × month amplitude) | 0.0447 | 0.1757 | 0.2154 | 0.1453 | hard / typ 370: 0.0630 / 0.1887; 585: 0.0841 / 0.2280 |
- The SU improvement of `_ampmsrvm` on SSP1-2.6 (−0.007 → −0.004) does not hold: −0.0032 on SSP3-7.0 and −0.0018 on
  SSP5-8.5 against the scalar rule. Per-region slopes extrapolated in warming level are too noisy. The scalar `_ampms` stays.

| SSP1-2.6 screen, `…_ampms_pen10_n243…_s0` | score | hard | typical |
|---|---|---|---|
| `h0.6_mom` (donors and target by emulated GMT) | 0.0447 | 0.0369 | 0.0567 |
| `h0.6dgsm_mom` (donors by smoothed true GMT) | 0.0449 | 0.0372 | 0.0569 |
| `h0.6dpang_mom` (+ target from the annual-GMT two-box emulator = the reference's draw rule) | 0.0446 | 0.0370 | 0.0565 |
| `h0.6dpang_qd` (reference's draw rule + quantile-delta warp) | 0.0447 | 0.0364 | 0.0566 |
- Donor placement moves the score by ±0.0002. Not the gap either. `dgsm` +0.0002 is twice seed noise on one fold: inconclusive.
- `h0.6dpang_qd` is structurally the reference's temperature path (same draw rule, same quantile levels, same ridge, same
  rows) and still scores 0.0447 vs 0.0460. Replication test with the reference's full 18-code feature set and its own κ queued:
  if that also gives ~0.0447 there is a difference I have not identified (or a defect on my side).

## 2026-12-09 08:57–09:30 — the gap found: the shared-start anchor of 2015 (not the warp)
Replication chain on SSP1-2.6 (reference 0.0460; all `…_pen10_n243…_s0`):
| run | score | hard | typical | reading |
|---|---|---|---|---|
| `allfeat…_bank1950_h0.6dpang_qd_amp0.783` (reference's 18 features, its κ, its draw rule, quantile-delta warp) | 0.0449 | 0.0378 | 0.0570 | still −0.0011 |
| `…_bank1950q_h0.6_mom_ampms` (int16 bank, regression) | 0.0447 | 0.0370 | 0.0567 | = float32 bank (0.0447) |
| `…_bank1850q_h0.6_mom_ampms` | 0.0446 | 0.0365 | 0.0567 | pre-1950 donors: nothing |
| `…_bank1850q_h0.6dpang_mom_ampms` | 0.0446 | 0.0367 | 0.0567 | |
| `…_bank1850q_h0.6dpang_qd_ampms` | 0.0447 | 0.0357 | 0.0569 | |
| `…_bank1850q_h0.6_qd_ampms` | 0.0446 | 0.0354 | 0.0568 | |
| `…_bank1850q_h0.6dpangx_qd_ampms` (the reference's own draw CODE) | **0.0458** | 0.0357 | 0.0580 | SU −0.001, TXx −0.001, WSDI −0.001 |
| `…_bank1850q_h0.6dpangx_mom_ampms` | **0.0457** | 0.0367 | 0.0579 | same with my moment warp |
- Checks that cleared the other suspects: my ridge coefficients equal the reference's cached model to 4 digits (`cmpcoef.py`);
  my kernel probabilities equal its `arm_probs` exactly (`pooldiag.py`, max |Δp| = 0); the reference does put 10 % of its draws
  on pre-1950 years (39 % for 2015), which needed a bank from 1850 (`--bank-q`, int16, 8.2 GB) to replay — and is worth nothing.
- The only thing `dpangx` adds over `dpang` is the reference's fitted shared-start anchor: 33 % of the 2015 draws come from
  2015 of the training SSPs (all scenarios branch from the same end-2014 state; cross-scenario index correlation 0.195 in
  2015, 0.04 / 0.08 after). One target year, worth **+0.0011**: at a score of 0.045, one fully explained year is 1/86 = 0.0116.
- My own earlier gate saw this ("shared variability only 2015–19, annual r ≈ 0.08") and I did not build it. That was the gap,
  on every index (the hot-tail indices only showed it most). Warp shape, amplitude granularity, kernel and donor placement
  were all red herrings.
- v6 = `--anchor year` (name `h0.6anc`): the same estimator (`climx.sampler.anchor_*`, training scenarios only) inside idxfit.
- Gate for going beyond the reference (`rho_month.py`, training-type pairs): monthly-mean temperature anomalies of 2015 correlate
  across scenarios at 0.5–0.7 in January, 0.3–0.4 February–May, 0.1–0.3 June–August, ~0 after (null sd 0.17 per single month
  and pair); 2016 is noise. The annual anchor uses one share (0.33) for the whole year.
  v7 = `--anchor month` (`h0.6ancm`): realizations not already anchored take the first months of 2015 from a same-year
  training-SSP donor, share F_m = max(annual share, 2ρ_m / (1 + ρ_m)) from a decay fit of the monthly correlations.

## 2026-12-09 09:50–10:12 — v6 / v7 anchor screens, v7 on 3 folds at 729 realizations: a tie with the reference
SSP1-2.6 screen, 243 realizations (reference 0.0460 / hard 0.0371 / typical 0.0583):
| run (`idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_…_pen10_n243_gmtsm21_cal364_s0`) | score | hard | typical |
|---|---|---|---|
| v6 `h0.6anc_mom_ampms` (annual anchor, share 0.33 of 2015) | 0.0457 | 0.0370 | 0.0576 |
| v7 `h0.6ancm_mom_ampms` (+ monthly anchor; shares Jan–May 0.64 / 0.56 / 0.49 / 0.43 / 0.37) | 0.0459 | 0.0369 | 0.0579 |
| `h0.6ancm_qd_ampms` (v7 with the quantile-delta warp) | 0.0459 | 0.0362 | 0.0580 |
- v7 − v6 = +0.0002, about 2× the seed noise (±0.0001) on one fold and one seed: suggestive, not established.

v7 `…_bank1950q_h0.6ancm_mom_ampms_pen10_n729_…_s0` against the reference at the same 729 realizations
(`outputs/tformer/runs/pangolin_qdm_shift_…_allfeat-noaerreghemi_gmtsm21_n729_ampscmx_cal364_s0`):
| fold | idxfit v7 | hard | typical | reference | hard | typical | Δ |
|---|---|---|---|---|---|---|---|
| SSP1-2.6 | 0.04632 | 0.0377 | 0.0582 | 0.04615 | 0.0379 | 0.0584 | +0.00016 |
| SSP3-7.0 | 0.17992 | 0.0647 | 0.1922 | 0.18019 | 0.0633 | 0.1926 | −0.00027 |
| SSP5-8.5 | 0.21890 | 0.0838 | 0.2312 | 0.21897 | 0.0851 | 0.2307 | −0.00007 |
| mean | **0.14838** | 0.0621 | 0.1605 | **0.14844** | 0.0621 | 0.1606 | −0.00006 |
- Train metric (held-in scenarios, same render): 0.0441 on SSP1-2.6-type and 0.1808 on SSP3-7.0-type rows for the SSP5-8.5 fold;
  0.225–0.226 on SSP5-8.5 for the other two folds (log `queue_y.log`), i.e. the held-out scores sit at the train level.
- Reading: a tie inside the noise floor (−0.00006 vs ±0.0001 per fold). Not a win → no submission file built.
- Per index, idxfit − reference: SSP1-2.6 FD +0.004, TR +0.004, CSDI +0.002, SU −0.002. SSP3-7.0 ID −0.003, TXx −0.002,
  CSDI +0.002. SSP5-8.5 trades TXx +0.007, WSDI +0.010, TNn +0.003 against FD −0.012, ID −0.008: the amplitude rule gives
  1.000 there (unclipped 1.076) where the reference's gives 0.947, and the cold-threshold counts pay for the extra warming.
- Process note: 09:29–09:51 the GPU sat idle because a queue's wait loop (`pgrep -f scripts/run_idxfit.py`) matched itself.
  Queues now wait on a log marker or on `pgrep -u $USER -f "python scripts/run_idxfit.py"`.
- Deployment path built while the folds ran: `run_idxfit.py --mode submit --fold ssp245` (per phase cache; thresholds from
  `thr_cells.npz`; amplitude from three leave-one-training-scenario-out tasks, line through the bracketing pair; smoke on
  `cache_p1` gives 0.798 at SSP2-4.5's level 1.17) and `scripts/idxfit_submit.py` (assembles the four phases, checks
  4,755,456 rows, row order, finite values, Kelvin). Not run for real: the gate (beat the reference's 3-fold mean) is not met.
- Next: v8 `_ampmsb` (`--amp msb`) — the slope estimated on the 21-y smoothed change since 2005–2014, annual means,
  scenario level = 2061–2080 Ĝ minus 2005–2014 — aimed at the SSP3-7.0 / SSP5-8.5 cold-count deficit.

## 2026-12-09 10:12–10:40 — v8 `_ampmsb`: amplitude from the change since 2005–2014 (still a tie, nominally ahead)
- Script swap: the deployment-capable copy is now `scripts/run_idxfit.py`; regression `…h0.6ancm_mom_ampms…n243` on SSP1-2.6
  = 0.0459 (unchanged).
- `--amp msb` amplitudes: 0.781 / 0.899 / 0.946 for SSP1-2.6 / SSP3-7.0 / SSP5-8.5 (the reference's own rule: 0.783 / 0.90 /
  0.947; `_ampms`: 0.792 / 0.891 / 1.000). The two estimators differ only at the extrapolating fold, where the anomaly-based
  slope ran to 1.076 and was clipped.
| run `…bank1950q_h0.6ancm_mom_ampmsb_pen10_n<R>…_s0` | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard | typical |
|---|---|---|---|---|---|---|
| R = 243 | 0.04590 | 0.18000 | 0.21883 | 0.14824 | 0.0618 | 0.1603 |
| R = 729 | 0.04634 | 0.18012 | 0.21902 | **0.14849** | 0.0625 | 0.1605 |
| reference, R = 243 | 0.0460 | 0.1798 | 0.2184 | 0.1481 | 0.0616 | 0.1602 |
| reference, R = 729 | 0.04615 | 0.18019 | 0.21897 | **0.14844** | 0.0621 | 0.1606 |
- Train metric (R = 729 runs, held-in scenarios): SSP1-2.6 0.0436–0.0441, SSP3-7.0 0.1808–0.1813, SSP5-8.5 0.2250–0.2261.
- Reading: +0.00006 on the mean at equal realizations (+0.00019 / −0.00008 / +0.00005 per fold). The per-fold seed noise is
  ±0.0001, so this is a statistical tie that happens to land on the right side; it is not evidence of a better emulator.
  The SSP5-8.5 trade of v7 is gone (FD −0.001, ID −0.001, TXx +0.002, WSDI +0.002, CSDI +0.003).
- No submission file built on this margin. What the pipeline has that the reference lacks is speed (5 min vs ~85 min per
  fold at R = 729), so the next arm is the same config at R = 2187 (score ≈ a − b/R; the reference gained +0.0004 on the
  mean from 243 → 729): queued on 3 folds.

## 2026-12-09 10:40–11:16 — v8 at 2187 realizations: realizations are saturated
| run `…bank1950q_h0.6ancm_mom_ampmsb_pen10_n2187…_s0` | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| score | 0.04638 | 0.18012 | 0.21911 | **0.14854** |
| hard / typical | 0.0380 / 0.0583 | 0.0647 / 0.1924 | 0.0852 / 0.2309 | 0.0626 / 0.1605 |
| Δ vs reference at 729 (not like for like) | +0.00022 | −0.00007 | +0.00014 | +0.00010 |
- 729 → 2187 adds only +0.00005 on the mean (243 → 729 added +0.00025): the b/R term is spent. Tripling realizations again
  cannot buy a margin; the remaining error is the forced response per cell, which idxfit and the reference estimate with
  the same ridge features and now the same amplitude.
- Status: idxfit v8 equals the reference inside the noise floor (+0.00006 at equal R, +0.00010 with 3× the realizations;
  noise ±0.0001 per fold, one seed). The gate "beats the reference's 3-fold mean" is met only nominally, so no SSP2-4.5
  file was built. The build path is ready: `run_idxfit.py --mode submit --fold ssp245 --cache outputs/tformer/cache[_p1|_p2|_p3]`
  with the v8 options, then `scripts/idxfit_submit.py --name <run>` (untested on real phase outputs).
- Open, in order of expected value: (1) seeds 1–2 of v8 at 729 to turn the +0.00006 into a measured sign; (2) the monthly
  anchor carried into the reference pipeline's draw (the one component here the reference lacks; +0.0002 on SSP1-2.6);
  (3) a different forced-response estimator (F3 `coarse2fine` in PLAN.md) — the only lever left that both pipelines share
  and neither has moved; (4) F2 `spacetime`; (5) least-warp kernel at h 1.0–1.2.

## 2026-12-09 11:17 — F3 `coarse2fine` gate (analysis only, held-out scenario, CPU): no gain over the per-cell ridge
Question: is the per-cell forced response limited by coefficient noise that a block-level fit would remove?
Test (`scratchpad/c2f.py`): weighted MSE of the held-out scenario's 21-y smoothed monthly-mean temperature change
(3 variables × 12 months, anomaly about 2015–2080, weights w_cell / residual variance), relative to the per-cell ridge
with the v8 amplitude. Blocks = AR6 regions; block ridge on block-mean series with the same features and penalty.
| candidate | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 |
|---|---|---|---|
| per-cell ridge (v8) | 1.000 | 1.000 | 1.000 |
| block change, no transfer | 1.082 | 2.030 | 1.744 |
| block change × weather-scale slope (interannual residual covariance; F3 as planned) | 1.091 | 3.327 | 3.341 |
| block change × forced-pattern slope (cell fit regressed on block fit) | 1.005 | 1.003 | 1.028 |
| mean of per-cell and pattern-slope | 1.001 | 1.001 | 1.012 |
| predicting no change | 1.612 | 20.3 | 20.8 |
- F3's risk was real: weather-scale covariance is not the forced pattern (3× the error on the high folds).
- The pattern-slope version equals the per-cell ridge to 0.3–3 %: the per-cell response is already ~rank one within a
  region, so coefficient noise is not what limits it. This formulation of F3 has nothing to add; the earlier
  `_pool<p>` hierarchical ridge said the same.
- Scale of what is left: on SSP3-7.0 / SSP5-8.5 the residual is ~5 % of the signal energy; on SSP1-2.6 it is 62 %, i.e.
  mostly one realization's slow internal variability, which no forced-response estimator can predict.
- Oracle amplitude (not usable): 0.64 / 0.91 / 1.01, worth 3.4 % / 0.3 % / 7.6 % of this MSE — yet 1.000 scored below
  0.946 on SSP5-8.5 indices (v7 vs v8), so monthly-mean MSE is not aligned with the index score there (FD / ID).
- Next formulation to try under F3's name: none queued; the lever now looks like the cold-count indices' response at
  high forcing (FD, ID vs TXx, WSDI want different amplitudes), i.e. a season-dependent amplitude with the msb estimator.

## 2026-12-09 11:17–12:06 — v8 seeds 1–2 at 729, and the SSP2-4.5 candidate file (built, verified, NOT uploaded)
| `…h0.6ancm_mom_ampmsb_pen10_n729…` | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| s0 | 0.04634 | 0.18012 | 0.21902 | 0.14849 |
| s1 | 0.04634 | 0.18011 | 0.21909 | 0.14851 |
| s2 | 0.04646 | 0.18010 | 0.21905 | 0.14854 |
| seed mean (sd) | 0.04638 | 0.18011 | 0.21905 | 0.14851 (0.00002) |
| reference s0 at 729 | 0.04615 | 0.18019 | 0.21897 | 0.14844 |
- +0.00007 on the mean, stable in sign per fold (+0.0002 / −0.00008 / +0.00008); hard / typical 0.0625 / 0.1605 on every seed.
  idxfit's own seed sd at 729 is 0.00002; the reference has one seed at 729 (its noise there is not measured, ~±0.00006
  expected from ±0.0001 at 243), so the comparison is limited by the reference's seed, not by idxfit's.
- Submission candidate (coordinator's request: build it although it is a tie; the user decides uploads):
  `outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h0.6ancm_mom_ampmsb_pen10_n729_gmtsm21_cal364_s0/submission_<name>.parquet`
  — four longitude phases (`cache`, `_p1`, `_p2`, `_p3`), amplitude 0.879–0.881 for SSP2-4.5 (three leave-one-out tasks:
  0.86 at level 0.88, 0.89 at 1.81, 0.94 at 2.24; target level 1.48), ~4.3 min per phase on the GPU.
- Checks: 4,755,456 rows, `row_id` = 0…N−1, all finite, TXx 245.7–326.0 K and TNn 199.8–301.2 K, columns and dtypes equal
  to the reference file. Against the reference pipeline's `…ampscm_cal364_s0` file on land: correlation ≥ 0.9997 on all
  indices except CSDI 0.9953; land means within 0.1 % except WSDI 65.49 vs 65.73 and CSDI 1.117 vs 1.134; TXx anomaly
  maps correlate 0.997 same-year (0.992 when shifted by one year — the row order by year is right).
- Caveat to decide before any upload: ocean cells are copied from `outputs/roggi/full/pangolin_s0_n243/submission_pangolin.parquet`
  (idxfit renders land cells only; the score uses land regions). If the organizers score any ocean cell this is a mix of
  two pipelines; rendering the ocean with idxfit needs ocean caches that do not exist yet.

## 2026-12-09 12:03–12:25 — `_ampmsbvm` (negative) and the F2 `spacetime` gate (helps extrapolation only)
`--amp msbvm` (msb amplitude kept per variable × month), `…h0.6ancm_mom_ampmsbvm_pen10_n243…_s0`:
0.0459 / 0.1795 / 0.2175 (hard / typical 0.0369 / 0.0578, 0.0641 / 0.1919, 0.0839 / 0.2293) against the scalar `_ampmsb`
0.0459 / 0.1800 / 0.2188. −0.0005 and −0.0013 on the high folds, the same sign as `_ampmsrvm` earlier: monthly amplitude
tables fitted on two scenarios are noisier than the scalar. One seed, 243 realizations; the margin is 5–13× the noise.

F2 gate (`scratchpad/s4t.py`, analysis only, CPU): monthly means (and sd) matched to the TRUE target climate, so only the
source of the daily anomalies differs — the cell's own days, or the days of the same-region cell whose source-period
monthly climate is nearest the target's. Weighted MAE of 30-year index climatologies (days; K for TXx / TNn):
| target ← source | variant | FD | ID | SU | TR | TXx | TNn |
|---|---|---|---|---|---|---|---|
| SSP5-8.5 2071–2100 ← historical 1985–2014 (4 K warp) | own, mean+sd | 1.97 | 0.82 | 0.73 | 0.70 | 0.44 | 0.42 |
| | hybrid: donor days in months with target tasmin −10…+5 °C (19 % of cell-months) | 0.96 | 0.97 | 0.75 | 0.70 | 0.43 | 0.40 |
| SSP5-8.5 2071–2100 ← SSP3-7.0 2071–2100 (what the LOSO bank offers, 1 K warp) | own, mean+sd | 0.91 | 0.57 | 0.55 | 0.56 | 0.24 | 0.29 |
| | hybrid | 0.62 | 0.55 | 0.55 | 0.56 | 0.24 | 0.30 |
| SSP3-7.0 2045–2074 ← SSP5-8.5 2035–2064 (same GMT, interpolation as in deployment) | own, mean+sd | 0.55 | 0.50 | 0.57 | 0.54 | 0.21 | 0.28 |
| | hybrid | 0.55 | 0.50 | 0.57 | 0.54 | 0.22 | 0.28 |
- Mechanism: a mean+sd warp across the freezing point gets frost days wrong (the distribution piles up at 0 °C while snow
  melts); a cell that already lives in the target climate has the right shape. Using donors everywhere is worse (SU, TR,
  TXx, TNn all degrade), so only the freezing-transition months are worth borrowing.
- But the gain exists only when the bank has to be warped far. With same-GMT donors of the cell itself — the situation of
  SSP1-2.6 / SSP3-7.0 held out, and of SSP2-4.5 in deployment — there is nothing to gain (0.55 vs 0.55; ~0.5 day is the
  sampling floor of a 30-year mean). It would raise the SSP5-8.5 fold (FD only, roughly +0.01 on that index ≈ +0.0007 on
  the fold, +0.0002 on the 3-fold mean — an estimate, not measured) without improving the SSP2-4.5 file.
- Not built. If built: `--s4t` in `render` (donor cell per target cell and bank year, anomalies warped with the donor's
  coefficients, freezing-transition months only); worth it only if a LOSO win driven by the extrapolation fold is wanted.

## 2026-12-09 12:17–12:48 — screens under v8: least-warp kernel positive; regional anchor and shrunk table flat / negative
Shared-state diagnostic first (`scratchpad/shared.py`, `wig.py`; training scenarios, annual-mean tas anomalies about a
per-cell quadratic trend 2000–2045, scenario pairs): 2015 pattern correlation +0.36 (DJF +0.46, MAM +0.38, JJA +0.09,
SON 0.00; null sd 0.21), 21 of 46 AR6 regions agree in region-mean anomaly beyond 2 se. After 2015: 2016–17 one region,
2018–20 none; 9-y and 21-y high-passed land-mean and region-mean series 2016–2100 correlate −0.03…−0.04 between
scenarios (null sd 0.06 per region; no region above +0.13). No shared slow mode survives the first year.
(Two kernel runs at 12:17 failed at GPU allocation: two argen jobs held 25 GB. Queues now wait for 14.3 GB free.)

All `…bank1950q_<draw>_mom_<amp>_pen10_n243_gmtsm21_cal364_s0`; score (hard / typical):
| draw + amplitude | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| v8 `h0.6ancm` `_ampmsb` | 0.04590 (0.0369 / 0.0579) | 0.18000 (0.0642 / 0.1923) | 0.21883 (0.0844 / 0.2307) | 0.14824 |
| `h0.6ancr` (regional monthly anchor) | 0.04592 (0.0370 / 0.0579) | – | – | |
| `h0.6ancm` `_ampmsbvs` (shrunk monthly table) | 0.04589 | 0.17967 | 0.21814 | 0.14790 |
| `h0.8kwarpancm` | 0.04628 (0.0369 / 0.0582) | – | – | |
| `h0.9kwarpancm` | 0.04641 (0.0372 / 0.0584) | – | – | |
| **`h1kwarpancm`** | **0.04638** (0.0369 / 0.0584) | **0.18043** (0.0628 / 0.1926) | 0.21849 (0.0836 / 0.2304) | **0.14843** |
| `h1.2kwarpancm` | 0.04610 (0.0373 / 0.0581) | – | – | |
- Least-warp kernel (donor years weighted by how small a warp they need across all forcing features, not by GMT
  alone): +0.0005 / +0.0004 on the two interpolation folds, −0.0003 on the extrapolation fold, +0.00019 on the mean.
  The per-fold noise is ±0.0001, so the two gains are 4–5× noise and the mean is ~3× its own noise (±0.00006).
  Plateau 0.8–1.0 on SSP1-2.6. The earlier kwarp test was an inner tie at h 0.6 without the anchor; the width was too small.
  The hard cohort does not gain on SSP3-7.0 (0.0642 → 0.0628): the gain is in the typical cells.
- `ancr`: +0.00002, nothing: the regional share only redistributes a one-year effect.
- `_ampmsbvs`: still below the scalar on the high folds (−0.0003 / −0.0007); the reliability shrink halves the loss of
  the free table but any monthly deviation fitted on two scenarios hurts. Next formulation there would need a third
  inner task (possible only in deployment), so it cannot be validated in LOSO.
- Queued: `h1kwarpancm` at 729 on 3 folds (v8 at 729, 3 seeds: 0.14851).

## 2026-12-09 12:48–13:04 — v9 = v8 + least-warp kernel h 1.0, 729 realizations, 3 folds: ahead of v8 and of the reference
`idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_pen10_n729_gmtsm21_cal364_s0`:
| fold | score | hard | typical | vs v8 (3-seed mean) | vs reference at 729 |
|---|---|---|---|---|---|
| SSP1-2.6 | 0.04661 | 0.0378 | 0.0586 | +0.00023 | +0.00046 |
| SSP3-7.0 | 0.18084 | 0.0632 | 0.1930 | +0.00073 | +0.00065 |
| SSP5-8.5 | 0.21861 | 0.0845 | 0.2305 | −0.00044 | −0.00036 |
| mean | **0.14869** | 0.0618 | 0.1607 | +0.00018 | +0.00025 |
- Train metric (held-in scenarios): SSP1-2.6 0.0442–0.0454, SSP3-7.0 0.1800–0.1821, SSP5-8.5 0.2247–0.2253.
- v8's seed sd on the mean is 0.00002, so +0.00018 is far outside idxfit's own noise; against the reference it is
  ~4× the expected noise of its single seed (±0.00006). One seed of v9 so far; seeds 1–2 queued.
- Sign pattern: both interpolation folds gain (SSP3-7.0: FD +0.002, ID +0.004, small gains on 11 of 15 indices), the
  extrapolation fold loses (FD −0.003, TR −0.002). At the edge of the bank the warp distance has less to choose from than
  GMT distance. SSP2-4.5 is interpolation, so the deployment case is on the gaining side — an inference from the fold
  pattern, not a measurement.
- Hard cohort: flat on the mean (0.0625 → 0.0618); the gain is in typical cells (0.1605 → 0.1607).
- Queued: SSP2-4.5 file with v9 at 729, then seeds 1–2 on 3 folds.

## 2026-12-09 13:04–13:22 — v9 SSP2-4.5 candidate file (built, verified, NOT uploaded)
`outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_pen10_n729_gmtsm21_cal364_s0/submission_<name>.parquet`
- 4,755,456 rows, `row_id` 0…N−1, finite, TXx 245.7–326.0 K, TNn 199.8–301.2 K, columns / dtypes equal to the reference file.
- vs the reference pipeline's `…ampscm_cal364_s0` file on land: correlation ≥ 0.9996 except CSDI 0.9950; land means within
  0.1 % except R95p 253.27 vs 254.12 and CSDI 1.112 vs 1.134; mean |diff| FD 0.38 d, ID 0.32 d, WSDI 0.90 d, R95p 3.6 mm.
  TXx anomaly maps: 0.996 same-year with the reference (0.991 shifted one year), 0.999 with the v8 file.
- Same caveat as the v8 file: ocean cells copied from `outputs/roggi/full/pangolin_s0_n243/submission_pangolin.parquet`.

## 2026-12-09 13:22–13:52 — v9 seeds 1–2 at 729: the gain holds
| `…h1kwarpancm_mom_ampmsb_pen10_n729…` | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard / typical |
|---|---|---|---|---|---|
| s0 | 0.04661 | 0.18084 | 0.21861 | 0.14869 | 0.0618 / 0.1607 |
| s1 | 0.04657 | 0.18080 | 0.21866 | 0.14868 | 0.0618 / 0.1607 |
| s2 | 0.04671 | 0.18097 | 0.21858 | 0.14875 | 0.0618 / 0.1608 |
| seed mean (sd) | 0.04663 | 0.18087 | 0.21862 | **0.14871** (0.00004) | |
| v8 seed mean | 0.04638 | 0.18011 | 0.21905 | 0.14851 (0.00002) | 0.0625 / 0.1605 |
| reference s0 | 0.04615 | 0.18019 | 0.21897 | 0.14844 | 0.0621 / 0.1606 |
- v9 − v8 = +0.00020 on the mean, 3 seeds each, ~5 sd of either: established for idxfit. Per fold +0.00025 / +0.00076 /
  −0.00043, the same sign on every seed.
- v9 − reference = +0.00027; the reference still has one seed at 729.
- Next formulation: keep the least-warp kernel where the bank brackets the target and fall back toward the GMT kernel
  at the edge of the bank (the SSP5-8.5 loss), e.g. a product kernel or a width that grows with the minimum warp distance.

## 2026-12-09 13:52–14:23 — is v9's gain the kernel's shape or only its width? (243 realizations, seed 0)
| draw (all `…ancm_mom_ampmsb_pen10_n243…`) | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| v8 `h0.6` (GMT kernel 0.6 K) | 0.04590 | 0.18000 | 0.21883 | 0.14824 |
| v9 `h1kwarp` | 0.04638 (0.0369 / 0.0584) | 0.18043 (0.0628 / 0.1926) | 0.21849 (0.0836 / 0.2304) | **0.14843** |
| `h1kwarpx` (distance from the nearest donor) | 0.04644 (0.0372 / 0.0584) | 0.18078 (0.0627 / 0.1930) | 0.21806 (0.0826 / 0.2300) | 0.14842 |
| `h0.7kwarpx` | 0.04593 | 0.17924 | 0.21857 | 0.14791 |
| `h1` (GMT kernel 1.0 K) | 0.04601 (0.0375 / 0.0580) | 0.18078 (0.0616 / 0.1929) | 0.21637 (0.0808 / 0.2284) | 0.14772 |
| `h1.5` (GMT kernel 1.5 K) | 0.04500 | 0.17961 | – | |
- The least-warp kernel at h 1.0 is broad: median 140–180 effective bank years of ~237 (log lines "warp kernel h 1").
  So part of the gain is simply more donor years. A GMT kernel widened to 1.0 K reproduces the SSP3-7.0 gain (+0.0008)
  but not the SSP1-2.6 one (+0.0001 vs +0.0005) and loses 0.0025 on SSP5-8.5; 1.5 K loses everywhere.
  The warp distance is what lets the kernel be broad without paying at the edge of the bank.
- `kwarpx` does not rescue SSP5-8.5 (−0.0004 more) — keeping the bandwidth at the edge is the wrong direction there; the
  extrapolation fold wants the few nearest years. It gains the same amount on SSP3-7.0, so the 3-fold mean is unchanged.
- v9 stays. Next formulation: a bandwidth that narrows with the nearest-donor distance (the opposite of `kwarpx`),
  i.e. broad when the bank brackets the target, sharp when it does not; and the h scan 0.8–1.2 on SSP3-7.0.

## 2026-12-09 14:23–15:02 — narrowing kernel (flat) and the bandwidth scan on inner tasks
`h1kwarpnancm_mom_ampmsb…n243…s0` (h_t = h / √(1 + (d_min/h)²), no extra parameter): 0.04625 / 0.18037 / 0.21870
(hard / typical 0.0368 / 0.0582, 0.0628 / 0.1925, 0.0841 / 0.2306), mean 0.14844 vs v9 0.14843. Flat. The effective donor
years barely move (median 151 vs 154 on the SSP5-8.5 fold): in residual-sd units even the nearest donor at the edge of
the bank is close, so this rule hardly narrows anything. The SSP5-8.5 loss of v9 is not a bandwidth-at-the-edge effect.

Bandwidth on training-only inner tasks (fit on one training scenario + historical, render the other; amplitude 0.9,
60 realizations, no anchor; `--mode inner`), score per ordered task:
| draw | 126→370 | 126→585 | 370→126 | 370→585 | 585→126 | 585→370 | mean of 6 |
|---|---|---|---|---|---|---|---|
| GMT kernel 0.6 K | 0.1504 | 0.1800 | 0.0380 | 0.2131 | 0.0386 | 0.1751 | 0.13253 |
| least-warp h 0.6 | 0.1513 | 0.1804 | 0.0362 | 0.2120 | 0.0357 | 0.1727 | 0.13139 |
| least-warp h 0.8 | 0.1517 | 0.1793 | 0.0375 | 0.2131 | 0.0383 | 0.1751 | 0.13251 |
| least-warp h 1.0 | 0.1507 | 0.1796 | 0.0365 | 0.2132 | 0.0391 | 0.1766 | **0.13261** |
| least-warp h 1.3 | 0.1501 | 0.1788 | 0.0353 | 0.2103 | 0.0374 | 0.1768 | 0.13147 |
| narrowing h 1.0 | 0.1503 | 0.1794 | 0.0365 | 0.2135 | 0.0393 | 0.1766 | 0.13258 |
| narrowing h 1.3 | 0.1501 | 0.1796 | 0.0355 | 0.2107 | 0.0374 | 0.1768 | 0.13167 |
- The inner tasks put the least-warp optimum at h 0.8–1.0, so the a-priori h 1.0 of v9 is also the training-only choice.
  Per fold (only the two tasks that do not touch the held-out scenario): h 1.0 for SSP1-2.6 and SSP3-7.0 held out, h 0.8
  (or the GMT kernel) for SSP5-8.5 held out — the same pattern as the held-out scores, but the inner differences
  (≤ 0.0002 between the top three) are inside the 60-realization noise, so this is agreement, not proof.
- Inner tasks have one training scenario in the bank, so they cannot show v9's interpolation gain (GMT 0.6 K ties).

Next lever (item 3): what differs between interpolation and extrapolation is the BALANCE of the donors, not the
bandwidth. A kernel average is a local-constant estimator: when the donors sit on both sides of the target their warps
cancel and the error of the fitted response drops out at first order; at the edge of the bank all donors sit on one side
and that error enters in full — and a broad kernel makes the one-sided warps larger. Local-linear weighting fixes this:
`--tilt N` tilts each year's weights p·exp(λ(g_donor − g_target)) until the weighted mean donor GMT equals the target's,
capped where the effective donor years fall to N (fixed a priori at 20). Queued on 3 folds at 243 under v9.

## 2026-12-09 15:02–15:12 — balanced donors `--tilt 20` under v9: negative on the mean
`h1kwarpt20ancm_mom_ampmsb…n243…s0`: 0.04635 / 0.18056 / 0.21763 (hard / typical 0.0375 / 0.0582, 0.0662 / 0.1928,
0.0806 / 0.2297), mean 0.14818 vs v9 0.14843.
- Held-out GMT imbalance of the donors before → after the tilt: SSP1-2.6 0.09–0.14 K → 0.000 (no year capped);
  SSP3-7.0 0.35 K → 0.000 (none capped); SSP5-8.5 0.45 K → 0.135 K with 24 of 86 years capped at 20 effective years.
- Interpolation folds: −0.00003 and +0.00013 — balancing donors that already bracket the target changes nothing on the
  mean (SSP3-7.0 hard cohort +0.0034, typical +0.0002: one seed, worth a second look only if the hard cohort matters).
- Extrapolation fold: −0.0009. Concentrating the late years on the ~20 nearest donor years costs more (sampling of the
  weather) than the one-sided warp did. The first-order-cancellation argument does not describe the SSP5-8.5 loss.
- Three attempts at the SSP5-8.5 loss of v9 (`kwarpx`, `kwarpn`, tilt) are flat or negative; it is 0.0004 on a fold whose
  situation (target outside the bank) does not occur for SSP2-4.5.

Where the score sits per index (v9, 729): precipitation indices, CSDI and TNn score −0.010…−0.014 on SSP1-2.6 and
−0.006…+0.017 on the high folds. −1/86 = −0.0116 is exactly what a time-constant prediction with a perfect climatology
scores (the truth's own 86-year mean has that sampling error), so on SSP1-2.6 these 8 of 15 indices are at the floor of
"no predictable signal" and cannot be moved by any forced-response change. The whole SSP1-2.6 score is carried by GSL
(0.547) and TR (0.097); on the high folds by the temperature threshold indices (0.2–0.6).
- Next step that would say whether anything is left in this formulation (analysis only): an oracle-mean render — replace
  the predicted monthly-mean response by the held-out scenario's own 21-year-smoothed monthly means and score. The gap
  between that and v9 is the most a better forced response can buy; not built yet.

## 2026-12-09 15:12–16:05 — oracle-mean render (ANALYSIS ONLY; outputs under outputs/idxfit/oracle/, never runs/ or submit/)
Parked (not dead): the SSP5-8.5 loss of v9 — SSP2-4.5 never has its target outside the bank.
Oracle = v9 (`h1kwarpancm_mom_ampmsb…n243…s0`) with each month's ensemble-mean tas / tasmax / tasmin moved to the held-out
scenario's centred W-year running mean of its monthly means (two passes with the same draws; precipitation untouched).
`run_idxfit.py --oracle [--oracle-win W]`, run name suffix `_ORACLEsm<W>`. Mean correction applied ≈ 0.3 K per cell-month.
Oracle − v9 (score; hard / typical):
| window | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| 11 y | +0.0152 (+0.0159 / +0.0142) | +0.0169 (+0.0077 / +0.0149) | +0.0200 (+0.0035 / +0.0190) | +0.0174 |
| 21 y | +0.0081 (+0.0154 / +0.0075) | +0.0099 (+0.0071 / +0.0082) | +0.0143 (+0.0050 / +0.0137) | +0.0107 |
| 41 y | +0.0056 (+0.0132 / +0.0053) | +0.0040 (+0.0065 / +0.0026) | +0.0079 (+0.0051 / +0.0073) | +0.0059 |
| 61 y | +0.0033 (+0.0113 / +0.0031) | −0.0051 (+0.0040 / −0.0060) | −0.0048 (+0.0019 / −0.0049) | −0.0022 |
Per index at 21 y (126 / 370 / 585): WSDI +0.028 / +0.023 / +0.045, TR +0.030 / +0.028 / +0.037, TNn +0.023 / +0.025 /
+0.034, FD +0.019 / +0.031 / +0.024, ID +0.009 / +0.016 / +0.021, TXx +0.012 / +0.012 / +0.021, SU 0.000 / +0.011 / +0.025,
GSL +0.006 / +0.007 / +0.007, CSDI −0.005 / −0.005 / −0.001, precipitation indices 0.
- The gain grows as the window shrinks: a W-year mean of the held-out run keeps ~1/W of its own interannual variance, and
  giving that to the emulator is fitting one realization's weather. Between 11 and 21 y the gain falls by 0.0071 / 0.0070 /
  0.0057 — the same slope (~0.15 per unit 1/W) on all folds, as expected of noise. (41 and 61 y oversmooth the curved
  trend on the high folds and go negative, so they cannot be used for the extrapolation there.)
- Noise-corrected headroom (line through the 11- and 21-y points to 1/W → 0; assumes white year-to-year noise, so red
  decadal variability makes it an OVER-estimate):
  | | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 |
  |---|---|---|---|
  | score | +0.0003 | +0.0021 | +0.0079 |
  | hard cohort | +0.0147 | +0.0065 | +0.0067 |
  | typical cohort | +0.0001 | +0.0009 | +0.0077 |
  | indices holding it | FD +0.006, TR +0.013, TNn +0.010 (SU −0.021) | FD +0.019, TR +0.010, TNn +0.009 (SU −0.012, CSDI −0.012) | WSDI +0.027, TNn +0.023, TR +0.021, FD +0.020, TXx +0.014, ID +0.012 |
- Reading: on the interpolation folds the typical cells have ≤ 0.001 of forced-response headroom — v9 is at the ceiling
  there. What is left sits in the HARD cohort, and it does not shrink with the window (SSP1-2.6: +0.016 / +0.015 / +0.013 /
  +0.011 at 11 / 21 / 41 / 61 y): a persistent, slowly varying mean offset in those cells, mostly on the cold-side
  indices (FD, TR, TNn). On the extrapolation fold there is +0.008 everywhere (parked).
- Lever tried at once: `--debias` (name `_debias`) — the emulator's time-mean monthly-mean bias measured on the training
  scenarios and subtracted. The bias it finds is 0.024 K per cell-month (vs the 0.3 K the oracle moves), i.e. the
  hard-cell offset is not an emulator bias shared by the scenarios; it is specific to the held-out scenario.
- `…h1kwarpancm_mom_ampmsb_debias_pen10_n243…s0`: 0.04644 / 0.18012 / 0.21830 (hard / typical 0.0368 / 0.0584, 0.0626 /
  0.1924, 0.0832 / 0.2303), mean 0.14829 vs v9 0.14843 (−0.00014; bias found 0.019–0.024 K). Nothing to remove: flat to
  slightly negative. v9 stays.
- Next step (analysis, not started): map the oracle's time-mean correction on the hard cells of the interpolation folds by
  AR6 region and season, and regress it on the forcing features with a shuffled control (regional aerosol, the rate of
  forcing change, snow-edge proximity = monthly-mean tasmin near 0 °C). If one feature explains it, that is the lever;
  if none does, the offset is that scenario's own slow variability and the interpolation case is at its ceiling.

## 2026-12-09 15:50–16:20 — what explains the oracle's correction? (analysis only, CPU 4 threads, `scratchpad/hardreg.py`)
Target per cell: time mean 2015–2100 of the 21-y oracle correction (held-out smoothed monthly mean − v9 ensemble monthly
mean; dumped by `--oracle` as `oracle_correction.npz` under outputs/idxfit/oracle/), for tasmin / tasmax, all months and
the 3 coldest / warmest months. Partial correlation per feature with AR6-region fixed effects and the other features
regressed out; control = 300 permutations of the target across cells inside each region.
| | SSP1-2.6 held out | SSP3-7.0 held out |
|---|---|---|
| hard-cohort mean correction (tasmin / tasmax / tasmin cold months) | −0.14… / −0.137 / −0.253 K (v9 too warm) | +0.111 / +0.081 / +0.122 K (v9 too cold) |
| all-cell mean correction | −0.03…−0.11 K | 0.00…−0.02 K |
| mean \|correction\|, all cells | 0.13–0.22 K | 0.11–0.17 K |
| forcing features (aer, gaer, gslow: target − training) | partial r ≤ 0.03, effect ≤ 0.002 K per sd | same |
| freeze (months with mean tasmin within 5 K of 0 °C), hard cells | r +0.30…+0.46 (z 8–12), +0.03…+0.05 K per sd, 9–22 % | r −0.28…−0.39 (z −6…−9), −0.03…−0.04 K per sd, 8–15 % |
| freeze, all cells | r ≤ 0.08, < 1 % | r ≤ 0.07, < 1 % |
| signed spread (training scenario A − B at the same GMT), hard cells | r +0.21…+0.40 (z 5–11), +0.045 K per sd, 4–16 % | r 0.00…−0.26 (z 0…−7), ≤ 0.022 K per sd, 0–6.5 % |
| signed spread, all cells | r +0.01…+0.09 / −0.11, ≤ 1.2 % | r −0.05…−0.14 (z −4…−10), ≤ 2 % |
| \|correction\| vs \|spread\|, all cells | r +0.08…+0.28 (z 6–20) | r +0.09…+0.11 (z 7–9) (tasmax warm −0.07) |
- Caveats: the forcing features barely vary inside a region, so the within-region test has no power on them (their
  region-level effect is what the ridge already fits); the spec expands to K = 13 columns and the script indexed the six
  spec names, so the `aer` column is the first regional-aerosol column only.
- Reading: (1) no forcing feature explains the correction. (2) The size of the correction follows the training scenarios'
  own disagreement at equal GMT (z up to 20): it sits where the response is not a function of the features, which is what
  scenario-specific slow variability or an unresolved path dependence looks like. (3) The signed spread has a consistent
  pathway reading (slower pathway → warmer cell at the same GMT) and clears the shuffle, but explains ≤ 2 % of the
  all-cell variance and 4–16 % on hard cells: ≤ 0.02–0.045 K per sd. In score units: all-cell noise-corrected headroom is
  0.0003–0.002, so ≤ 0.00004; on the hard cohort 4–16 % of +0.0065…+0.0147, diluted by the cohort's 10 % share, ≈ +0.0001.
  (4) `freeze` flips sign between the folds, so no a-priori correction can be written from it. (5) The hard cohort's mean
  offset flips sign too (too warm under SSP1-2.6, too cold under SSP3-7.0).
- No lever built from this: nothing here is worth more than ~0.0001.
- Conclusion: **interpolation is at the ceiling of this formulation** (resampled real years + per-cell monthly response to
  forcing features + shared-start anchor): typical cells have ≤ 0.001 of forced-response headroom, and the hard cells'
  offset is not explained by any tested signal with a stable sign.
  Falsifier: a signal available from training scenarios only that explains ≥ ~20 % of the all-cell within-region variance
  of the oracle correction with the same sign on both interpolation folds; or, in deployment, a leave-one-of-three task
  where a pathway term (correction ∝ A − B at equal GMT, weight from the pathway position) gains more than 0.0003.

## 2026-12-09 16:25–16:38 — precipitation: the analog arm's fields beat v9's; field-level hybrid (local score only)
Per-index precipitation nNSE, v9 at 243 / analog v2 `analog_lap1.5_n160_ms_gtb21_cal364_s0` (160 realizations — not
rerun at 243: the CPU lane is full) / reference at 729:
| fold | arm | Rx5day | CDD | CWD | R95p | SDII | R10mm | mean of 6 |
|---|---|---|---|---|---|---|---|---|
| SSP1-2.6 | v9 | −0.0112 | −0.0125 | −0.0118 | −0.0126 | −0.0123 | −0.0142 | −0.01243 |
| | analog | −0.0113 | −0.0124 | −0.0119 | −0.0110 | −0.0118 | −0.0123 | −0.01177 |
| | reference | −0.0107 | −0.0121 | −0.0114 | −0.0120 | −0.0122 | −0.0140 | −0.01206 |
| SSP3-7.0 | v9 | −0.0052 | −0.0055 | −0.0062 | +0.0087 | +0.0017 | 0.0000 | −0.00108 |
| | analog | −0.0042 | −0.0049 | −0.0053 | +0.0111 | +0.0052 | +0.0022 | +0.00068 |
| | reference | −0.0056 | −0.0067 | −0.0061 | +0.0091 | +0.0032 | −0.0004 | −0.00108 |
| SSP5-8.5 | v9 | −0.0030 | −0.0047 | −0.0053 | +0.0169 | +0.0085 | +0.0067 | +0.00319 |
| | analog | −0.0014 | −0.0059 | −0.0052 | +0.0187 | +0.0129 | +0.0079 | +0.00450 |
| | reference | −0.0037 | −0.0060 | −0.0055 | +0.0172 | +0.0113 | +0.0061 | +0.00323 |
Field-level hybrid = the 9 temperature indices computed from v9's fields + the 6 precipitation indices computed from the
analog arm's fields (index maps recombined column-wise, no weights; scored with the fold scorer, `scratchpad/hyb.py`):
| | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard / typical |
|---|---|---|---|---|---|
| v9 alone, 243 | 0.04638 | 0.18043 | 0.21849 | 0.14843 | 0.0611 / 0.1605 |
| hybrid, v9 at 243 | 0.04664 | 0.18113 | 0.21901 | **0.14893** | 0.0616 / 0.1610 |
| v9 alone, 729 (s0) | 0.04661 | 0.18084 | 0.21861 | 0.14869 | 0.0618 / 0.1607 |
| hybrid, v9 at 729 | 0.04674 | 0.18139 | 0.21906 | **0.14906** | 0.0622 / 0.1611 |
- +0.0005 at 243, +0.00038 at 729 (v9's own precipitation gains from more realizations; the analog arm is fixed at 160).
  Against the reference at 729 (0.14844): +0.0006. Gains sit in SDII, R95p, R10mm on the high folds.
- Rule check: temperature from generator A, precipitation from generator B is the field-level combination the rules
  allow; it is NOT a per-index choice (all pr indices come from one pr field, all temperature indices from one T field).
  A hybrid SSP2-4.5 file would be v9's temperature columns + the analog render's pr columns; not built here.

## 2026-12-09 16:30–17:00 — shape oracle (ANALYSIS ONLY; outputs/idxfit/oracle/…_ORACLEsd<W>)
v9's means kept; each month's days rescaled about the realization's own monthly mean so that the ensemble's mean
within-month variance equals the held-out scenario's W-year smoothed within-month variance (`--oracle --oracle-kind sd`;
ratio clipped 0.5–2). Skewness not done. Ratio truth / ensemble sd: weighted mean 0.996–1.004 on every fold (no overall
variance bias in v9), mean |log ratio| 0.05 (21 y) / 0.065 (11 y) per cell-month.
Oracle − v9 (score; hard / typical):
| | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| 11 y | +0.0009 (−0.0076 / +0.0009) | +0.0022 (−0.0033 / +0.0018) | +0.0028 (−0.0007 / +0.0025) | +0.0020 |
| 21 y | +0.0006 (−0.0045 / +0.0006) | +0.0018 (−0.0011 / +0.0013) | +0.0022 (+0.0009 / +0.0021) | +0.0015 |
| noise-corrected (line through 11 / 21 y to 1/W → 0) | +0.0003 (−0.0012 / +0.0004) | +0.0014 (+0.0013 / +0.0008) | +0.0015 (+0.0027 / +0.0016) | **+0.0011** |
Per index, noise-corrected (126 / 370 / 585): TNn +0.005 / +0.004 / +0.007, FD +0.001 / +0.008 / +0.005, TXx +0.002 /
+0.004 / +0.006, TR −0.001 / +0.003 / +0.003, SU +0.002 / +0.002 / +0.001, ID −0.003 / −0.002 / 0.000, GSL 0, WSDI 0, CSDI 0.
- Variance has about a tenth of the headroom the mean oracle showed, +0.001 on the mean, right at the build threshold;
  it sits in TNn, FD and TXx, not in WSDI / CSDI (spell indices do not care about within-month spread).
- The hard cohort LOSES under the sd oracle at short windows on SSP1-2.6 (−0.0076 at 11 y): matching a noisy local sd
  hurts cells where the indices are threshold counts near a boundary.
- v9 already has a forcing-dependent anomaly scale (`S` in the moment warp). First lever from this: `--sdfix`
  (name `_sdfix`), a per cell × month sd correction measured on the training scenarios only. Queued on 3 folds at 243.
- 17:11 `…h1kwarpancm_mom_ampmsb_sdfix_pen10_n243…s0`: 0.04625 / 0.18057 / 0.21854 (hard / typical 0.0368 / 0.0582,
  0.0630 / 0.1927, 0.0838 / 0.2305), mean 0.14846 vs v9 0.14843. Flat: on the training scenarios the ensemble's
  within-month sd already equals the truth's (ratio 1.000, mean |log| 0.006 per cell-month), so there is no static sd
  bias to remove. The oracle's +0.001 is the held-out scenario's own time-varying spread, which the existing
  forcing-dependent scale `S` does not capture and which a constant correction cannot.
- Both ceilings measured for temperature (interpolation folds, noise-corrected): mean +0.0003 / +0.002, sd +0.0003 /
  +0.0014. Next lever outside the forced temperature mean: precipitation. It is 6 of 15 indices, sits at or near the
  −1/86 floor, and another arm (analog) already extracts +0.0004–0.0005 more from it — so its ceiling is the one not
  yet measured. Proposed: a precipitation oracle (wet-day frequency and wet-day intensity per month taken from the
  held-out's smoothed values, same 11 / 21-window split), then port what the analog arm does (per-quantile intensity
  scaling) into the idxfit pr warp if the ceiling is above ~0.001.

## 2026-12-09 17:15–17:45 — precipitation oracle (ANALYSIS ONLY; outputs/idxfit/oracle/…_ORACLEpr<W>)
v9 temperatures untouched. Per year / month / cell a monotone map of the daily amounts moves the ensemble's wet-day
(≥ 1 mm) frequency and mean wet-day intensity to the held-out scenario's W-year smoothed values: the ensemble's own
threshold τ whose exceedance frequency equals the truth's wet-day frequency goes to 1 mm, amounts above it get the slope
that reproduces the truth's intensity (`--oracle --oracle-kind pr`; τ from a 10-threshold grid 0.1–4 mm, slope clipped
0.25–4, ~6 % nearly dry cell-months untouched). Wet-day frequency truth vs ensemble: 0.324 vs 0.325 (no overall bias).
Oracle − v9 (score; hard / typical):
| | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| 11 y | +0.0131 (+0.0159 / +0.0147) | +0.0135 (+0.0131 / +0.0149) | +0.0151 (+0.0158 / +0.0166) | +0.0139 |
| 21 y | +0.0073 (+0.0088 / +0.0084) | +0.0077 (+0.0102 / +0.0085) | +0.0091 (+0.0103 / +0.0099) | +0.0080 |
| noise-corrected | +0.0010 (+0.0010 / +0.0015) | +0.0014 (+0.0069 / +0.0015) | +0.0025 (+0.0041 / +0.0026) | **+0.0016** |
Per index, noise-corrected (126 / 370 / 585), with analog v3a − v9 in brackets:
SDII +0.0039 / +0.0074 / +0.0122 (+0.0009 / +0.0039 / +0.0042); R10mm +0.0033 / +0.0039 / +0.0052 (+0.0015 / +0.0023 /
+0.0003); R95p +0.0021 / +0.0035 / +0.0062 (+0.0016 / +0.0025 / +0.0012); Rx5day +0.0025 / +0.0038 / +0.0045 (+0.0008 /
+0.0019 / +0.0023); CWD +0.0025 / +0.0025 / +0.0030 (+0.0006 / +0.0016 / +0.0005); CDD +0.0014 / −0.0005 / +0.0059
(+0.0009 / +0.0014 / −0.0007).
- 95 % of the raw 21-y gain is the held-out run's own precipitation noise (the 11 → 21 y drop is the same 0.0057–0.0060
  on every fold). What survives, +0.0016 on the mean, is above the build threshold and larger than the temperature mean
  (+0.0003 / +0.002 on the interpolation folds). The analog arm already takes roughly a third to a half of it.
- Why v9 leaves it: its precipitation warp is ONE multiplicative factor per cell-month (ratio of fitted log monthly
  means); `Q`, the spread term, is never fitted. Intensity and frequency cannot move independently, and heavy days scale
  like light ones. The analog arm scales each part of the distribution separately (8 quantiles, linear in GMT).
- Port: `--pr-warp qd --pr-strength 0.8` (name `_prqd0.8`), the analog formulation inside idxfit's renderer (same
  bank, kernel, anchor and realizations as v9). Queued on 3 folds at 243.
- 17:53 `…h1kwarpancm_mom_ampmsb_prqd0.8_pen10_n243…s0`: 0.04601 / 0.18074 / 0.21884 (hard / typical 0.0362 / 0.0580,
  0.0633 / 0.1931, 0.0833 / 0.2307), mean 0.14853 = v9 + 0.0001, and 0.0005 below the v3a hybrid (0.14905 with v9 at 243).
  Mean of the 6 precipitation indices, prqd / v9 / analog v3a: SSP1-2.6 −0.01335 / −0.01243 / −0.01137; SSP3-7.0
  −0.00030 / −0.00108 / +0.00118; SSP5-8.5 +0.00407 / +0.00319 / +0.00450. prqd − v3a per index: SSP1-2.6 R95p −0.0032,
  R10mm −0.0031, CDD −0.0017, SDII −0.0016; SSP3-7.0 CDD −0.0020, R10mm −0.0017, R95p −0.0015; SSP5-8.5 Rx5day −0.0017,
  the rest within 0.0004.
- Reading: the quantile map itself helps where there is signal (+0.0008 / +0.0009 per pr index on the high folds) and
  hurts where there is none (−0.0009 on SSP1-2.6: eight fitted quantile lines per cell-month add noise to a field with no
  forced change). It does not reach the analog arm on any fold, so the analog precipitation's advantage is not the map
  alone. What the analog arm has and this port does not: its donor set (160 nearest years on forced GMT, Laplace
  weights, deterministic — no sampling noise), `pr_center` (a share of the drawn pool's own precipitation anomaly
  removed), the SO2 second predictor, triangle blending between months.
- The hybrid with v3a precipitation therefore stays the best precipitation side (0.14919 with v9 at 729).
  Next formulations for the port: (1) strength chosen by signal (0.8 on the high folds vs ~0 on SSP1-2.6 says a
  forcing-level-dependent share, as the temperature amplitude has); (2) `pr_center` inside idxfit's draw — the piece
  most likely to explain SSP1-2.6, where the analog arm gains with no forced signal at all.

### 2026-12-09 18:00–18:40 — precipitation port, versions 2–4: centring, strength rule, aerosol term

All on v9 (`…h1kwarpancm_mom_ampmsb`) + `--pr-warp qd`, 3 folds, s0. Target: analog v3a's mean over the six
precipitation indices (−0.01137 / +0.00118 / +0.00450, mean −0.00190; deterministic k=160). Share 0.5 of the centring
and scale 0.3 of the aerosol term are the analog arm's values, taken as fixed (not tuned on held-out folds).

| run tag | n | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | pr-6 mean (126 / 370 / 585) | pr-6 3-fold |
|---|---|---|---|---|---|---|---|
| v9 (`mom`) | 243 | 0.04638 | 0.18043 | 0.21849 | 0.14843 | −0.01243 / −0.00108 / +0.00319 | −0.00344 |
| `_prqd0.8` | 243 | 0.04601 | 0.18074 | 0.21884 | 0.14853 | −0.01335 / −0.00030 / +0.00407 | −0.00319 |
| `_prqd0.8c0.5` | 243 | 0.04660 | 0.18081 | 0.21897 | 0.14879 | −0.01188 / −0.00013 / +0.00439 | −0.00254 |
| `_prqdmsc0.5` | 243 | 0.04660 | 0.18083 | 0.21868 | 0.14870 | −0.01187 / −0.00009 / +0.00367 | −0.00276 |
| `_prqd0.8c0.5x0.3` | 243 | 0.04679 | 0.18103 | 0.21901 | 0.14895 | −0.01141 / +0.00043 / +0.00451 | −0.00216 |
| v9 | 729 | 0.04661 | 0.18084 | 0.21861 | 0.14869 | −0.01209 / −0.00070 / +0.00338 | −0.00314 |
| `_prqd0.8c0.5` | 729 | 0.04684 | 0.18123 | 0.21910 | 0.14905 | −0.01152 / +0.00027 / +0.00458 | −0.00222 |
| hybrid v9 T + v3a P | 243 / 729 | 0.04680 / 0.04690 | 0.18133 / 0.18159 | 0.21901 / 0.21906 | 0.14905 / 0.14919 | v3a | −0.00190 |

Hard / typical: `c0.5` 243: 0.0370 / 0.0586, 0.0635 / 0.1932, 0.0837 / 0.2309; `c0.5` 729: 0.0379 / 0.0588, 0.0639 /
0.1936, 0.0846 / 0.2310; `msc0.5`: 0.0370 / 0.0586, 0.0633 / 0.1932, 0.0832 / 0.2305; `c0.5x0.3`: 0.0373 / 0.0588,
0.0637 / 0.1934, 0.0837 / 0.2309. Train metric (c0.5, SSP1-2.6 fold): ssp370 0.1828, ssp585 0.2262.

- **Centring (`c0.5`)**: +0.00065 on the pr-6 mean, most on SSP1-2.6 (+0.0015), which was the fold the plain map hurt.
  Mean |donor-side quantile correction| 0.053–0.062 mm/day. The map no longer loses to v9 on any fold.
- **Strength rule (`ms`)**: inner tasks give 0.82 (SSP1-2.6), 0.62 (SSP3-7.0), 0.54 (SSP5-8.5) — the opposite direction
  of the hypothesis (less at low forcing). Inner slopes: 0.73–0.76 predicting between the two high scenarios, 0.55–0.60
  when SSP1-2.6 is in the pair. Result: same on the interpolation folds, −0.0007 pr-6 on SSP5-8.5 (0.54 undershoots the
  extrapolation). Net −0.0002 pr-6 vs the fixed 0.8. Not kept; the fixed 0.8 stands. The inner slope measures attenuation
  by noise in the fitted lines as much as true saturation, so it is a biased estimator of the best share.
- **Aerosol second predictor (`x0.3`)**: global SO2 column of `gaer`, made orthogonal to GMT per cell, univariate
  slope × 0.3, full change applied, included in the centring. +0.0004 pr-6 on the mean; SSP3-7.0 (the high-aerosol
  scenario) +0.0006, SSP1-2.6 +0.0005. At 243 it ties v3a on SSP1-2.6 (−0.00004) and SSP5-8.5 (+0.00001) and is
  0.00075 short on SSP3-7.0 (CDD −0.0015, Rx5day −0.0009, CWD −0.0009).
- **Realization count**: 243 → 729 adds +0.0003 to the pr-6 mean of `c0.5` (the analog arm is deterministic and pays no
  sampling noise). `x0.3` at 729 queued on 3 folds.
- 18:49 **v10** `…h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3_pen10_n729…s0`: 0.04702 / 0.18145 / 0.21914, mean **0.14920**
  (hard / typical 0.0382 / 0.0590, 0.0641 / 0.1938, 0.0846 / 0.2310). v9 at 729 s0: 0.14869 (+0.00051, v9 seed sd
  0.00004); hybrid v9 T + v3a P at 729: 0.14919; reference 0.14844 (one seed). pr-6 mean −0.01107 / +0.00082 / +0.00471
  = −0.00185 vs v3a −0.00190: ahead on SSP1-2.6 (+0.0003) and SSP5-8.5 (+0.0002), behind on SSP3-7.0 (−0.00036: CDD
  −0.0011, Rx5day −0.0005, CWD −0.0005). On the 3-fold mean it is a tie with v3a (margin 0.00005, one seed), reached
  inside one emulator. Not "all three folds".
- What is still missing vs the analog arm, by size (pr-6 mean): SSP3-7.0 −0.00036, concentrated in CDD / CWD / Rx5day —
  dry-spell and wet-spell length and multi-day totals, i.e. the day-to-day sequence, which a per-day amount map cannot
  change. Candidates not yet ported: the deterministic 160-nearest donor set with same-year slots, triangle blending of
  the quantile lines between months (v10 switches lines at month edges, which can cut or join spells), the analog arm's
  SO2 predictor (2-year-memory forcing, not log emissions). Pieces ported, by size: centring +0.00065, aerosol term
  +0.0004, 243 → 729 realizations +0.0003, the map itself +0.00025.
- Queued: seeds 1 and 2 of v10 at 729 on 3 folds (`queue_ba`, ~35 min). No SSP2-4.5 file built for v10 yet.
- 19:20 v10 seeds at 729 (126 / 370 / 585, mean): s0 0.04702 / 0.18145 / 0.21914 = 0.14920; s1 0.04698 / 0.18141 /
  0.21920 = 0.14919; s2 0.04711 / 0.18158 / 0.21911 = 0.14927. **3-seed mean 0.14922 (sd 0.00004)** vs v9 0.14871
  (+0.00051, every seed and every fold), reference 0.14844 (one seed), hybrid v9 T + v3a P 0.14919. Hard / typical per
  fold (s0): 0.0382 / 0.0590, 0.0641 / 0.1938, 0.0846 / 0.2310 (v9: 0.0378 / 0.0586, 0.0632 / 0.1930, 0.0845 / 0.2305).
  pr-6 3-seed mean −0.01108 / +0.00086 / +0.00469 = −0.00184 (v3a −0.00190): ahead on SSP1-2.6 and SSP5-8.5, 0.0003
  behind on SSP3-7.0 on all three seeds.
- 19:45 SSP2-4.5 file for v10 built and verified, NOT uploaded: `outputs/idxfit/submit/<v10 name>/submission_<v10
  name>.parquet` (4 phases rc=0, 4 755 456 rows; row order, finite, Kelvin checks passed). Against the v9 file: the 9
  temperature indices are identical (mean |diff| 0.0000), precipitation indices corr 0.9995–1.0000 (R95p land mean
  254.40 vs 253.27 mm, Rx5day 66.04 vs 65.90 mm, CDD 58.90 vs 59.01 days). Ocean cells copied from the pangolin file,
  as for v9. Deployment centring: mean |correction| 0.041–0.042 mm/day.

### 2026-12-09 19:45–20:00 — after v10: triangle blending, aerosol-term side, spell diagnosis

- **Correction to the v10 entry**: v10 as scored (`x0.3`) carries the aerosol term on the target-side quantiles only
  (the donor-side quantiles were built before the term was added); the centring does subtract it. Scores and the
  SSP2-4.5 file reproduce as they are. The intended form is now `--pr-extra-donor` (name `xd0.3`).
- Screens at 243, s0, control v10 at 243 = 0.04679 / 0.18103 / 0.21901 = 0.14895 (pr-6 −0.00216):
  `…x0.3t` (triangle month blending, analog weights): 0.04679 / 0.18103 / 0.21902 = 0.14895 (pr-6 −0.00215; hard /
  typical 0.0373 / 0.0588, 0.0637 / 0.1934, 0.0837 / 0.2309). No index moves by more than 0.0001: the month-edge
  switch is not where the spell gap is.
  `…xd0.3`: 0.04686 / 0.18105 / 0.21905 = 0.14899 (pr-6 −0.00205; hard / typical 0.0374 / 0.0589, 0.0637 / 0.1934,
  0.0837 / 0.2309). +0.00004, same sign on 3 folds, about one seed sd: inconclusive at 243.
- Spell diagnosis (`scratchpad/spell_diag.py`, v10 729 s0 vs v3a, all stride-4 cells, error in units of truth
  variance, split into 86-y mean bias / linear-trend error / rest): bias and trend are equal to 0.0003 on every
  precipitation index and both folds looked at (SSP3-7.0, SSP1-2.6). The difference is the detrended variance of the
  prediction itself ("roughness"): SSP3-7.0 CDD 0.0028 (v10) vs 0.0022 (v3a), CWD 0.0037 vs 0.0030, Rx5day 0.0030 vs
  0.0025, with about the same covariance with truth. So v10's deficit on spells is year-to-year noise of its
  ensemble mean, not a wrong mean or trend.
- Built `--pr-draw-h` (name `pd<h>`): precipitation's own donor years, Gaussian kernel in precipitation-warp size
  (RMS fitted quantile shift target vs donor, residual-sd units), own random stream, same anchor share; temperature
  draw untouched. Queued: h 1.0 on GPU (3 folds, 243); h 3 (whole bank, neff 232 of 237) on the CPU lane as a control;
  then v10 `nlim` (analysis only, moved to `outputs/idxfit/oracle/`).

### 2026-12-09 20:00–21:10 — own-donor precipitation draw, inner bandwidth scan, GSL floor

- `…x0.3pd1` (precipitation's own donor years, kernel in precipitation-warp size, h 1.0; 243, s0): 0.04707 / 0.18102 /
  0.21825 = 0.14878 vs v10 0.14895 (hard / typical 0.0379 / 0.0591, 0.0641 / 0.1933, 0.0838 / 0.2299). pr-6: −0.01071 /
  +0.00039 / +0.00261 (v10 −0.01141 / +0.00043 / +0.00451). h 1.0 is the whole bank in these units (neff 232 of 237;
  14–18 in late SSP5-8.5 years): +0.0007 pr-6 on SSP1-2.6 (above v3a on all six indices), flat on SSP3-7.0, −0.0019 on
  SSP5-8.5 (R95p −0.0040): far donors leave the whole change to the map.
- v10 `nlim` (analysis only): SSP3-7.0 0.1815 vs 0.18145 at 729 → more realizations beyond 729 are worth ~0.00005.
- Inner-task scan of the pr bandwidth (`--mode inner`, 121 realizations, pr-6 mean over the two inner tasks; shared
  draw / 0.05 / 0.1 / 0.2 / 0.4): fold SSP1-2.6 −0.00035 / −0.00801 / −0.00198 / −0.00024 / −0.00076; fold SSP3-7.0
  −0.01145 / – / – / −0.01125 / −0.01136; fold SSP5-8.5 −0.01317 / – / – / −0.01288 / −0.01239. Rule (best mean over
  the two tasks): 0.2 / 0.2 / 0.4, gains +0.0001 / +0.0002 / +0.0008 over the shared draw. Held-out screen of that choice
  queued. Copies of the inner files: scratchpad `pdscan/`.
- Infrastructure: four scan jobs died out of memory when other agents' jobs joined the card. `fit_prqd` now fits on
  the CPU; the GPU gate caps at 9 GB, render chunk 4, and retries.
- **`_gslfloor`** (`--gsl-floor`, audit item 2; **screening only — it targets an index threshold and does NOT go into
  a submission without the user's explicit approval**): `tas` floored at 5.01 °C in cells whose GSL is the whole year
  in every year of both training scenarios (2161 / 2154 / 2145 of 6963 cells, training data only). 243, s0:
  0.04721 / 0.18157 / 0.21953 = **0.14943** vs v10 0.14895: **+0.00042 / +0.00053 / +0.00051**, GSL index +0.0063 /
  +0.0080 / +0.0077, no other index moves (tas feeds GSL alone). Hard / typical 0.0429 / 0.0589, 0.0708 / 0.1934,
  0.0904 / 0.2309 (v10 hard 0.0373 / 0.0637 / 0.0837): the gain is entirely in the hard cohort. Matches the audit's
  index-level estimate (+0.00042 / +0.00057 / +0.00051). No 729 run and no file built: waiting for the user's decision.
- 21:18 `…mom_tailtnc_ampmsb_prqd0.8c0.5x0.3…n243…s0` (audit item 6: tasmin only, own forcing response below −1
  anomaly sd, body unchanged): 0.04674 / 0.18095 / 0.21842 = 0.14870 vs v10 0.14895 (−0.00005 / −0.00008 / −0.00060;
  hard / typical 0.0373 / 0.0587, 0.0640 / 0.1933, 0.0829 / 0.2303). CSDI moves the intended way (+0.0003 / +0.0014 /
  +0.0004) but TNn pays (−0.0012 / −0.0015 / −0.0086) and FD −0.0015 on SSP3-7.0: the annual minimum lives in the
  same tail and its response extrapolates badly (SSP5-8.5). Next version queued: `_tailtncb`, the cold-tail response
  acting only between −1 and −2 sd (colder days keep the body response + a constant offset), so CSDI's threshold zone
  moves and TNn does not follow the tail slope. Ceiling of the whole item: CSDI +0.001 per index ≈ +0.0001 score.
- 21:40 **Thinned-bank bandwidth (audit item 3)**, SSP3-7.0 fold, inner tasks (fit on hist + one training scenario,
  render the other; 243 realizations, amp 0.9, v10 options; `--bank-thin 2` keeps donor years with even index, the warp
  fit keeps all years). Inner score, SSP1-2.6→SSP5-8.5 / SSP5-8.5→SSP1-2.6 / mean (median effective donor years of the
  two tasks):
  full bank: h 0.6 0.18950 / 0.03969 / 0.11459 (68, 48); h 0.8 0.18982 / 0.04165 / 0.11573 (76, 73); h 1.0 0.19012 /
  0.04223 / 0.11618 (86, 95).
  every second year: h 0.6 0.18575 / 0.03392 / 0.10984 (34, 24); h 0.8 0.18688 / 0.03767 / 0.11228 (38, 37); h 1.0
  0.18760 / 0.03877 / 0.11319 (43, 48).
  Both densities are still rising at h 1.0, so the optimum is not bracketed and its shift cannot be read off. What does
  change with density is the slope: 0.8 → 1.0 is worth +0.00091 on the thinned bank and +0.00045 on the full one (0.6 →
  0.8: +0.0024 vs +0.0011), i.e. doubling the density halves the gain from widening. Same direction as the audit's
  argument (denser bank → less need for width), but no evidence that a narrower h than 1.0 would be better at
  deployment density: narrowing 1.0 → 0.8 costs 0.0005 even on the full bank. Extension queued: h 1.3 and 1.6 at both
  densities, to bracket the optimum. Caveat: inner tasks are fitted on one scenario and are mostly extrapolation, which
  favours width more than an interpolation target such as SSP2-4.5 would.
- 21:48 own-donor precipitation draw at the inner-chosen bandwidth (243, s0, vs v10 at 243):
  SSP1-2.6 `pd0.2` 0.04686 (+0.00007; hard / typical 0.0379 / 0.0588; pr-6 −0.01124 vs v10 −0.01141, v3a −0.01137);
  SSP3-7.0 `pd0.2` 0.18129 (+0.00025; 0.0640 / 0.1936; pr-6 +0.00106 vs +0.00043, v3a +0.00118: CDD +0.0009, R10mm
  +0.0008, Rx5day / CWD +0.0006); SSP5-8.5 `pd0.4` 0.21856 (−0.00045; 0.0838 / 0.2303; pr-6 +0.00339 vs +0.00451: R95p
  −0.0028, SDII −0.0015). Mean 0.14890 vs 0.14895. Effective donor years (median): 191 / 173 / 228.
  Reading: on the two interpolation folds a broader precipitation pool helps and closes most of the SSP3-7.0 gap to
  v3a; on the extrapolation fold the inner tasks picked 0.4, which is nearly the whole bank there, and the held-out
  fold loses as `pd1` did. The inner rule mis-ranks for extrapolation. `pd0.2` on SSP5-8.5 queued to complete the
  fixed-0.2 row (a diagnostic: 0.2 was the inner choice on two folds, not on this one).

## 2026-12-09 20:10–22:10 — pooled forced response (`--resp pool`, `--resp poolshr`), 3 folds at 243, s0

Hypothesis: the per-cell ridge of the monthly-mean temperature response A (3 × 12 × C × K, K = 13) fitted on
historical + two SSPs is noise-limited; one model shared by all cells cuts the estimation variance without the rank
truncation that hurt `_rr10`. Only A changes (also inside the `_ampmsb` amplitude rule and the `kwarp` donor kernel,
which both use A); anomaly scale S, precipitation quantile lines and everything else are v10's.

Code: `src/climx/poolresp.py` (new), `scripts/run_idxfit.py` (`mean_response`, `resp_inner`, `--resp`, `--resp-cfg`).
- Shared net: MLP (GELU) from cell descriptors → K coefficients per (variable, month, cell). Inputs: lat/lon Fourier
  features (unit sphere + 2 harmonics), the 6 cache statics (tas, log1p pr, DTR, seasonal amplitude, wet fraction,
  tas sd), AR6-region embedding (8), variable one-hot, month harmonics + one-hot, the cell-month's climatological mean
  and log sd. No land fraction or elevation exists in the data (all cells are land; DTR / seasonal amplitude stand in).
- Fit on the per-cell least-squares sufficient statistics (G_c = Xc'Xc/R, b = Xc'Yc/R): exact, full-batch, 3000 AdamW
  steps, ~30 s on GPU; each cell-month in units of its own per-cell residual variance; ridge `pen` on features after Ĝ.
- `poolshr`: per-cell coefficients shrunk toward the net instead of toward zero, (G + diag(pen) + λI)⁻¹(b + λ a_net).
- Selection only on the two training-only inner tasks (fit hist + one training SSP, predict the other):
  RMSE of the predicted monthly-mean change vs the validation SSP's 21-y smoothed monthly means (`resp_inner.json`).

### Inner tasks (training scenarios only), RMSE K, mean of the 2 tasks (hard cohort)
| fold (tasks) | per-cell pen10 (v10) | best pure net | best shrink |
|---|---|---|---|
| SSP1-2.6 (370↔585) | 0.4700 (0.548) | 0.4909 `h128l2r8p3` (0.583) | 0.4671 λ0.3 (0.544) |
| SSP3-7.0 (126↔585) | 0.5704 | 0.5562 `h128l2r8p10` | 0.5494 λ1 |
| SSP5-8.5 (126↔370) | 0.5148 | 0.5099 `h128l2r8p10` | 0.5019 λ1 |
Per-cell penalty sweep on the SSP1-2.6 tasks: pen 1 / 3 / 10 / 30 = 0.4867 / 0.4720 / 0.4700 / 0.4736 (flat near 10).
The pure net loses to the per-cell fit when both training SSPs are high-forcing (370↔585: +0.021 K) and wins when
SSP1-2.6 is in the pair (−0.005…−0.014 K). Linear-in-descriptors (no hidden layer) is far worse (0.690); width 32 or
weight decay 1 worse; region embedding helps (r0: 0.5025 vs 0.4983).

### Gate #0 (analysis only, `scratchpad/pool_gate.py`): v10's held-out residual vs D = pooled − per-cell response
Residual E = 21-y oracle correction (held-out smoothed monthly mean − ensemble monthly mean; v9 temperatures = v10's),
per variable × year × month × cell. D = (A_net − A_cell)·(φ_target,amp − kernel-weighted donor φ) with v10's kernel and
amplitude. Region-equal cell weights; control = 100 within-AR6-region permutations of D across cells.
| fold | r (null) z | slope | sd D (K) | hard r, slope | first-order mean-square residual v10 → pooled (all / hard) |
|---|---|---|---|---|---|
| SSP1-2.6 | 0.162 (0.114) z 21 | 1.07 | 0.065 | 0.086, 0.79 | 0.1891 → 0.1849 / 0.3225 → 0.3188 |
| SSP3-7.0 | 0.097 (0.044) z 21 | 0.54 | 0.080 | 0.175, 1.03 | 0.1976 → 0.1975 / 0.2891 → 0.2744 |
| SSP5-8.5 | 0.126 (0.018) z 37 | 0.78 | 0.076 | 0.188, 1.05 | 0.2340 → 0.2306 / 0.3027 → 0.2923 |
Not null: the pooled − per-cell difference points along v10's held-out error (slope 0.5–1.1) and clears the shuffle,
but it is small (sd 0.07 K vs a residual RMS of ~0.45 K) — expected first-order gain 0–2 % of the mean-square
residual, up to 5 % on hard cells. For `poolshr` λ0.3 D is 0.005–0.018 K with slope 3–4 (right direction, too little).

### Scored, 243 realizations, s0 (control v10 at 243: 0.04679 / 0.18103 / 0.21901, mean 0.14895)
| run | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard / typical 126 | 370 | 585 | amp |
|---|---|---|---|---|---|---|---|---|
| v10 | 0.04679 | 0.18103 | 0.21901 | 0.14895 | 0.0373 / 0.0588 | 0.0637 / 0.1934 | 0.0837 / 0.2309 | 0.781 / 0.899 / 0.946 |
| `…_resppool_n243…s0` | 0.04683 (+0.00005) | 0.18126 (+0.00023) | 0.21886 (−0.00015) | 0.14899 (+0.00004) | 0.0376 / 0.0590 | 0.0632 / 0.1935 | 0.0852 / 0.2309 | 0.766 / 0.893 / 0.941 |
| `…_resppoolshr_n243…s0` | 0.04690 (+0.00011) | 0.18114 (+0.00011) | 0.21913 (+0.00011) | 0.14906 (+0.00011) | 0.0373 / 0.0589 | 0.0640 / 0.1935 | 0.0846 / 0.2311 | 0.780 / 0.899 / 0.947 |
Chosen configs: pool `h128l2r8p3` (126), `h128l2r8p10` (370, 585); poolshr λ 0.3 (126), 1 (370, 585).
Train metric (in-sample, own year ±2 excluded): pool 126-fold 0.1827 / 0.2259, 370-fold 0.0460 / 0.2257, 585-fold
0.0438 / 0.1807; poolshr 0.1832 / 0.2260, 0.0460 / 0.2263, 0.0449 / 0.1812.
- Pure net: flat on the mean (+0.00004 ≈ one seed sd of v10, 0.00004), with real but cancelling per-index moves:
  SSP1-2.6 ID +0.0023, TNn +0.0022, TR −0.0019; SSP5-8.5 ID +0.0017, FD −0.0012, CSDI −0.0012. Hard cohort mixed
  (+0.0004 / −0.0005 / +0.0015). Its own amplitude rule gives slightly lower amplitudes (0.766 vs 0.781 on 126).
- Shrink toward the net: +0.00011 on every fold (≈ 2.5 seed sd per fold, one seed); hard +0.0001 / +0.0003 / +0.0009.
  On SSP5-8.5: WSDI +0.0011, TXx +0.0010, FD −0.0008. Inconclusive on one seed; the 729 × 3-seed check is queued.
- The `kwarp` kernel uses A, so the donor draws differ between arms; precipitation indices therefore move by draw
  noise (≤ 0.0005 per index), a confounder of the same size as the effects.
- Infrastructure: the GPU is shared (argen 14 GB + the other idxfit agent ~8.8 GB); a job at v10's 8.4 GB peak OOMs.
  The net trains over cell chunks with accumulated full-batch gradients (results identical), `suff_stats` works in
  cell blocks, and the `_ampmsb` estimator keeps only the rows it uses (same numbers, ~0.5 GB less).
- Queued (`scripts/idxfit_pool_queue.sh`, unit `climx-pool-seeds`, logs `outputs/idxfit/logs/pool_*`):
  `…_resppoolshr_n729…` seeds 0–2 on 3 folds, against v10 at 729 (3-seed mean 0.14922, sd 0.00004).
- Next formulations (not built): (1) the net nonlinear in φ (response f(φ, desc) instead of coefficients linear in φ),
  which is where pooling can add structure a per-cell linear fit cannot; (2) the same pooled prior on the
  precipitation quantile lines (8 lines per cell-month, the noisiest per-cell fit in v10 and where `prqd` lost on
  SSP1-2.6); (3) λ per variable × month or per region from the inner tasks instead of one scalar.
- 22:13 `pd0.2` on SSP5-8.5 (diagnostic, completes the fixed-0.2 row): 0.21902 vs v10 0.21901 (hard / typical 0.0840 /
  0.2308; pr-6 +0.00451 = v10; Rx5day +0.0006, CDD +0.0005, R95p −0.0007). Fixed `pd0.2` on 3 folds at 243: 0.04686 /
  0.18129 / 0.21902 = **0.14906** vs v10 0.14895 (+0.00011, about 2.7 seed sd; pr-6 −0.01124 / +0.00106 / +0.00451 =
  −0.00189, v3a −0.00190). Caveat: 0.2 is the inner choice on two folds only; on SSP5-8.5 the inner rule said 0.4 and
  that loses, so the fixed value is partly chosen after the fact. Queued at 729, seeds 0–2 (`queue_bm`).
- 22:13 `…mom_tailtncb…` (cold-tail response only between −1 and −2 sd): 0.04677 / 0.18101 / 0.21865 = 0.14881 vs v10
  0.14895 (−0.00001 / −0.00003 / −0.00036; hard / typical 0.0373 / 0.0587, 0.0640 / 0.1934, 0.0831 / 0.2305). CSDI
  keeps its gain (+0.0003 / +0.0013 / +0.0003), TNn still pays (−0.0008 / −0.0008 / −0.0055): the constant offset
  below −2 sd still shifts the annual minimum. Better than `_tailtnc` (−0.00024) but still under v10. Parked, not
  dead: the next formulation would have to return to the body's map exactly below −2 sd (a bump, not a step), or act
  on spell persistence (CSDI is a ≥6-day run index) instead of on the marginal tail. Prize ≤ +0.0001 score.
- 22:13 density sweep extension (SSP3-7.0 fold inner tasks, mean of the two): full bank h 0.6 / 0.8 / 1.0 / 1.3 / 1.6 =
  0.11459 / 0.11573 / 0.11618 / 0.11622 / 0.11609 (optimum ~1.2, flat within 0.0001 over 1.0–1.6); every second
  year 0.10984 / 0.11228 / 0.11319 / 0.11382 / 0.11410 (still rising at 1.6). So the optimum does move with density:
  halving the density moves it from ~1.2 to beyond 1.6 (a factor ≥ 1.3 per factor 2, i.e. h_opt ∝ density^−0.4 or
  steeper). Rule proposed: h_deploy = h_LOSO-opt × (n_eff ratio)^−0.4; with the inner optimum ~1.2 and deployment
  1.5× denser that gives ≈ 1.0 — the value v10 already uses. The top is flat (1.0 vs 1.3: 0.00004), so the item is
  worth < 0.0001 either way; no change to the deployment h.
- 23:05 **v11** = v10 + `--pr-draw-h 0.2` (`…ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_n729…`), 3 folds, seeds 0 / 1 / 2:
  0.04709 / 0.18159 / 0.21922 = 0.14930; 0.04709 / 0.18156 / 0.21928 = 0.14931; 0.04714 / 0.18172 / 0.21921 = 0.14936.
  **3-seed mean 0.14932 (sd 0.00003)** vs v10 0.14922 (+0.00010, positive on every fold of every seed: +0.00007 /
  +0.00014 / +0.00009 per fold), hybrid v9 T + v3a P 0.14919, reference 0.14844 (one seed). Hard / typical (s0):
  0.0385 / 0.0591, 0.0643 / 0.1939, 0.0850 / 0.2311 (v10 0.0382 / 0.0590, 0.0641 / 0.1938, 0.0846 / 0.2310).
  pr-6 3-seed mean −0.01090 / +0.00123 / +0.00491 = −0.00159 vs v3a −0.01137 / +0.00118 / +0.00450 = −0.00190: ahead of
  the analog precipitation on all three folds (SSP3-7.0 by 0.00005 only). Temperature indices are v10's (own random
  stream for the precipitation draw). Caveat stands: 0.2 was the inner-task choice on two folds, 0.4 on SSP5-8.5.
  SSP2-4.5 phases queued (`queue_bn`).
- 23:48 v11 SSP2-4.5 file built and verified, NOT uploaded:
  `outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_n729_gmtsm21_cal364_s0/submission_<same name>.parquet`
  (4 phases rc=0; 4 755 456 rows, 16 columns; row-order, finite and Kelvin checks of `idxfit_submit.py` passed). Against
  the v10 file: the 9 temperature indices identical (mean |diff| 0.0000); precipitation indices corr 0.9999–1.0000
  (mean |diff| Rx5day 0.29 mm, CDD 0.27 d, CWD 0.06 d, R95p 1.20 mm, R10mm 0.06 d, SDII 0.010 mm/d). Deployment pr
  kernel h 0.2: effective donor years min / median / max 23 / 269 / 274 of 323. Ocean cells from the pangolin file, as
  for v9 / v10. First attempt failed (9 GB cap too small for the 323-year deployment bank, 8.2 GB before rendering);
  rebuilt with the 13 GB cap. `_gslfloor` is NOT in this file.

## 2026-12-10 00:55–01:45 — pooled prior on the precipitation quantile lines (`--prq-prior pool`, `_prqpool`)

Confirmation first: `…_resppoolshr_n729…` seeds 0 / 1 / 2 = 0.14935 / 0.14928 / 0.14936 (per fold s0 0.04705 / 0.18147 /
0.21952), 3-seed mean **0.14933** vs v10 at 729 0.14922 (+0.00011); goes into v12 via the other idxfit agent.

Formulation 2: v10/v11's `prqd` fits, per cell × month × level (12 × 8 × 6963), a straight line of the windowed
precipitation quantile in standardized GMT (slope b) plus the aerosol slope c on the GMT-orthogonal SO2 column —
~670 k independent slopes from 251 rows each. Now each slope is shrunk toward one shared net:
b = (Sxx b_cell + λ R b_net) / (Sxx + λ R), same for c with Szz; intercept follows the mean quantile. The net
(`climx.poolresp.SlopeNet`, MLP 128×2, 2000 AdamW steps, cell-chunked full-batch) predicts slopes relative to the cell's
mean quantile (floor 0.1 mm/day) from the cell descriptors of `--resp pool`, AR6 region, month, level (one-hot + value),
log mean quantile and log relative residual sd, weighted by each slope's precision (Sxx q̄²/residual variance, clipped
at the 99th percentile). λ from the two training-only inner tasks: MSE of the predicted quantile change since 2005–2014
(× strength 0.8, aerosol term × 0.3) vs the other SSP's 21-y smoothed windowed quantiles, weights w_cell / variance.
The `pd<h>` donor kernel uses b, so the precipitation draws change with it (confounder of the same size as the effect).
Code: `scripts/run_idxfit.py` (`prq_net`, `prq_apply`, `prq_inner`, `--prq-prior`, `--prq-lam`), `src/climx/poolresp.py`.

Inner tasks, MSE (noise-dominated: the truth is one smoothed realization), λ = 0 (per-cell, v11) / 0.03 / 0.1 / 0.3 / 1 /
3 / ∞ (net alone):
| fold | 0 | 0.03 | 0.1 | 0.3 | 1 | 3 | ∞ |
|---|---|---|---|---|---|---|---|
| SSP1-2.6 (370↔585) | 0.15546 | 0.15517 | 0.15472 | **0.15436** | 0.15568 | 0.15861 | 0.16273 |
| SSP3-7.0 (126↔585) | 0.18667 | 0.18483 | 0.18230 | **0.18016** | 0.18071 | 0.18259 | 0.18487 |
| SSP5-8.5 (126↔370) | 0.16934 | 0.16855 | 0.16731 | **0.16596** | 0.16608 | 0.16747 | 0.16940 |
(Corrected 2026-12-10 05:45: these two rows were first written swapped; values per fold from each run's
`prq_inner.json`.) λ 0.3 on every fold (−0.7 / −3.5 / −2.0 % vs per-cell). As for temperature, the net alone is worse than the per-cell
fit on the high-forcing pair and the shrunk mix beats both.

Screen, 243 realizations, s0, control v11 at 243 (`…x0.3pd0.2_pen10_n243…s0`):
| run | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | pr-6 mean 126 / 370 / 585 (3-fold) | hard / typical 126 · 370 · 585 |
|---|---|---|---|---|---|---|
| v11 | 0.04686 | 0.18129 | 0.21902 | 0.14905 | −0.01124 / +0.00106 / +0.00451 (−0.00189) | 0.0379/0.0588 · 0.0640/0.1936 · 0.0840/0.2308 |
| `…x0.3pd0.2_pen10_prqpool_n243…s0` | 0.04679 (−0.00007) | 0.18138 (+0.00010) | 0.21912 (+0.00011) | 0.14910 (+0.00005) | −0.01141 / +0.00131 / +0.00479 (−0.00177) | 0.0375/0.0588 · 0.0641/0.1938 · 0.0845/0.2309 |
Per pr index (Δ vs v11): SSP1-2.6 R95p −0.0005, R10mm −0.0003, Rx5day −0.0002; SSP3-7.0 Rx5day +0.0004, R95p / SDII
+0.0003; SSP5-8.5 R95p / SDII +0.0004, Rx5day +0.0003, all six ≥ +0.0002. Temperature indices: the score changes
equal the pr-6 changes × 6/15, i.e. temperature untouched.
- Reading: +0.00025 pr-6 on both high folds, −0.00017 on SSP1-2.6 (the fold with no forced precipitation signal, where
  pulling ~zero per-cell slopes toward the net's nonzero ones adds a spurious change). Net +0.00005 on the score mean
  (one seed; v10's seed sd 0.00004): inconclusive. Same shape as the `prqd` map itself (helps with signal, hurts
  without), so the next version should make the prior weight depend on the signal: λ per forcing level from the inner
  tasks (they already show it — the gain is −0.7 % on the SSP1-2.6 fold vs −3.5 / −2.0 % on the high folds; corrected order), or shrink the NET's
  slopes toward zero where the per-cell slopes are insignificant (a prior with a point mass at no change).

### 2026-12-10 00:50–01:40 — gsl-floor approved by the user; v11 + gsl-floor file

- The user approved `--gsl-floor` for submissions (relayed by the coordinator, 2026-12-10).
- Sanity check after the pool agent's `_ampmsb` rewrite: v10, SSP1-2.6, 243, s0 rerun = 0.0467877, stored 0.0467877
  (max per-index difference 3e-8). The estimator reproduces.
- Bug fixed: in deployment mode `ctx.truth` is already on the land cells; the floor mask indexed `land_idx` again and
  raised IndexError (nothing written). LOSO path unaffected.
- **v11 + `_gslfloor` SSP2-4.5 file built and verified, NOT uploaded**:
  `outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_n729_gmtsm21_cal364_s0/submission_<same name>.parquet`
  4 phases rc=0 (one retry on p3); floor cells from all three training scenarios: 2136 / 2122 / 2102 / 2140 of 6963 /
  6954 / 6953 / 7001 land cells per phase. 4 755 456 rows, 16 columns; order / finite / Kelvin checks passed. Against
  the v11 file: 14 indices identical (mean |diff| 0.0000), GSL mean |diff| 0.0003 d. The floor changed 4036 cell-years
  in 197 cells, all upward, to exactly 365 (364 in 2100); mean dip removed 0.16 d, max 3.8 d; 1852 of them in
  2015–2030. That is ~0.5 % of the saturated cell-years, against ~2 % in the LOSO folds: the deployment bank is denser
  and warmer, so fewer cold runs survive — expect the leaderboard gain to be smaller than the LOSO +0.0005.

## 2026-12-10 02:00–03:10 — formulation 1 gate: a pooled net NONLINEAR in the forcing (analysis only, inner tasks)

Before touching the renderer (a nonlinear response needs f(φ_target) − f(φ_donor) inside `Warp.temps`, the `kwarp`
kernel and `_ampmsb`), a training-only gate (`scratchpad/nl_gate.py`): fit v10's per-cell ridge on historical + one
training SSP; train one net h(φ, cell descriptors, region, variable, month) — MLP 128×2, 1500 AdamW steps, minibatches
of 8 rows × 1024 cells, centred per cell, loss in residual-variance units — on the ridge's residuals; predict the other
SSP's 21-y smoothed monthly means as linear + h. Control: the same net trained with each cell's forcing rows permuted.
RMSE, K (hard cohort in brackets):
| task | per-cell linear (v10) | + nonlinear net | + shuffled-control net | rms of the net's correction |
|---|---|---|---|---|
| 370 → 585 | 0.4966 (0.584) | 0.5630 (0.641) | 0.4968 (0.584) | 0.276 K (control 0.004) |
| 585 → 370 | 0.4434 (0.512) | 0.6196 (0.581) | — (control run out of GPU memory) | 0.401 K |
| 126 → 585 | 0.6956 (0.899) | 0.6968 (0.910) | 0.6963 (0.897) | 0.207 K (control 0.011) |
| 585 → 126 | 0.4452 (0.589) | 0.4741 (0.615) | — | 0.180 K |
- The net does learn a forcing-dependent structure in the residuals (0.18–0.40 K, against ~0.01 K when the link to φ is
  broken), but it does not transfer to the other scenario: worse on all four tasks, by up to +0.18 K. With one
  training SSP per task the residual's forcing dependence is that scenario's own slow variability along its single
  trajectory, and a flexible function of φ fits it.
- First formulation, no regularisation or early stopping: a plumbing-level result, not a verdict. Not wired into the
  renderer. Next version: constrain the nonlinearity to what can transfer — inputs limited to GMT and the cell's own
  climate state (local monthly mean, e.g. the freeze line), smooth/monotone in GMT, and early stopping on the OTHER
  training scenario (the inner task itself as validation, so the final fit uses both).

## 2026-12-10 03:35–04:05 — prqpool v2: signal-dependent prior (`--prq-prior poolsig`, `_prqpoolsig`)

v1 (`_prqpool`) helped the high folds and hurt SSP1-2.6. v2 makes the prior mean depend on the cell's own evidence:
m = b_net · t² / (t² + κ), t = per-cell slope / its standard error (sqrt(residual variance / Sxx)), same for the
aerosol slope; b = (Sxx b_cell + λR m)/(Sxx + λR). Insignificant slopes are pulled toward zero, significant ones toward
the net. Grid on the inner tasks (training-only): λ ∈ {0.1, 0.3, 1, 3} × κ ∈ {1, 4, 16}, plus v1 (λ 0.3, κ 0) and the
per-cell fit for reference.
Inner MSE (per-cell / v1 λ0.3 / chosen): SSP1-2.6 fold 0.15546 / 0.15436 / 0.15417 (λ0.3 κ4); SSP3-7.0 fold 0.18667 /
0.18016 / 0.17664 (λ0.3 κ16); SSP5-8.5 fold 0.16934 / 0.16596 / 0.16400 (λ0.3 κ16) (fold labels corrected 05:45). On the inner tasks v2 beats v1
on every fold.
Screen, 243, s0, vs v11 at 243 (0.04686 / 0.18129 / 0.21902 = 0.14905; pr-6 −0.01124 / +0.00106 / +0.00451):
| run | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | pr-6 126 / 370 / 585 (3-fold) | hard / typical |
|---|---|---|---|---|---|---|
| `_prqpool` (v1) | 0.04679 (−0.00007) | 0.18138 (+0.00010) | 0.21912 (+0.00011) | 0.14910 (+0.00005) | −0.01141 / +0.00131 / +0.00479 (−0.00177) | 0.0375/0.0588 · 0.0641/0.1938 · 0.0845/0.2309 |
| `_prqpoolsig` (v2) | 0.04694 (+0.00009) | 0.18120 (−0.00009) | 0.21877 (−0.00024) | 0.14897 (−0.00008) | −0.01102 / +0.00085 / +0.00390 (−0.00209) | 0.0380/0.0589 · 0.0639/0.1935 · 0.0833/0.2305 |
Per pr index (v2 − v11): SSP1-2.6 SDII +0.0005, CDD / R10mm +0.0003; SSP3-7.0 R95p −0.0006; SSP5-8.5 R95p −0.0017,
SDII −0.0011, R10mm −0.0010.
- v2 mirrors v1: it fixes SSP1-2.6 (+0.00021 pr-6) and loses the high folds (−0.00022 / −0.00061), most of all on the
  extrapolation fold's intensity indices. Read: on the high folds the per-cell slopes that do not pass a t test still
  carry a real, weak forced change, which v1's prior kept and v2's zero-pull removes. The inner metric favoured κ16 on
  the high folds and the held-out folds disagree: the inner tasks (one training SSP each, mostly extrapolation) misrank
  the significance shrink. One seed.
- Coordinator gate (mean ≥ +0.00010 and SSP1-2.6 ≥ 0) not met: no 729 × 3-seed run on v12.
- Next formulation: the two versions are complementary by forcing level, so the shrink should depend on the TARGET's
  signal, not the cell's: zero-pull weight as a function of the target's predicted change relative to the
  interannual sd (small forced change → v2, large → v1), with the switch point from the inner tasks. Alternatively λ per
  forcing level on the inner tasks (two levels per fold, a line as the amplitude rule does).

## 2026-12-10 04:05–04:40 — nl-net v2 gate (analysis only, training scenarios only, `scratchpad/nl2_gate.py`)

Correction to v10's per-cell linear fit h_vmc(g) = Σ_j a_j(state) B_j(g): B = smooth basis in standardized GMT only
(g and softplus ramps of width 0.5 at g = −1, 0, 1, 2); a = MLP (64×2) of the cell-month's own climate state only
(climatological mean and log sd of that variable-month, the 6 statics, variable one-hot; no position, region or month
identity). Fitted exactly on per-cell sufficient statistics of the centred basis vs the linear fit's residuals.
Early stopping cross-fitted: the step for task A→B is the argmin of the mirror task B→A's validation curve (A as
validation), so B never picks its own stopping point. Control: each cell's GMT rows permuted. All 8 arms ran.
| task | linear (v10) | net at cross-fitted step (step) | control (step) | best step in hindsight |
|---|---|---|---|---|
| 370 → 585 | 0.4966 | 0.5148 (100) | 0.4966 (0) | 0.4966 (0) |
| 585 → 370 | 0.4434 | 0.4434 (0) | 0.4434 (100) | 0.4375 |
| 126 → 585 | 0.6956 | 0.6956 (0) | 0.7213 (800) | 0.6956 (0) |
| 585 → 126 | 0.4452 | 0.4452 (0) | 0.4451 (300) | 0.4452 (0) |
- Beats linear on 0 of 4 tasks (rule: ≥ 3 of 4 to wire it in) → not wired into the renderer. Cross-fitted stopping
  returns step 0 (no correction) on three tasks; the one task where it does not, it costs +0.018 K.
- Even with the stopping step chosen in hindsight, only 585 → 370 gains (−0.006 K, reached at step ~400).
- Plumbing flaw found: 126 → 585 explodes to 6–10 K RMSE after training, because ramps at g = 1, 2 lie outside
  SSP1-2.6's range and their coefficients are unconstrained there (no variance in the fit rows). The cross-fitted stop
  masked it (step 0). A v2b would need knots inside each task's training support and a ridge on the ramp
  coefficients; given that the hindsight-best curve gains only on one task, the expected value is small.
- Together with v1 (worse on all 4 tasks): a pooled nonlinear GMT correction to the per-cell linear response has not
  shown transferable signal with one training scenario per task.

## 2026-12-10 01:05–03:40 — tdep: forcing dependence of shape, persistence and interannual amplitude (`_tqd`, `_tar`, `_tiav`)

What v11 copies unchanged from the donor year: the within-month distribution shape beyond mean and sd, the day-to-day
persistence, and the split of variability between interannual (monthly-mean) and daily. Code: `src/climx/tdep.py`
(new), `scripts/run_idxfit.py` (`fit_tdep`, `temps_tdep`, `fit_tdep_iav`, `iav_scale`; flags `--t-warp qd`, `--t-pers ar`,
`--t-iav`, `--t-diag`; defaults unchanged). Statistics cached in `outputs/idxfit/_tq/`. Control: v11 at 243, s0
(0.04686 / 0.18129 / 0.21902, mean 0.14906). Every arm uses v11's seed and draws (temperature kernel uses A, which none
of the arms changes), so precipitation indices are identical and the deltas are the component alone.

### (a) Detection gates (analysis only; scripts in the session scratchpad: `tdep_stats.py`, `tdep_gate.py`, `tdep_pattern_gate.py`)
Statistic per year × month × cell × variable: anomaly = x − 1985–2014 day-of-year climatology − the day's own month mean;
window = months m−1…m+1 (≈ ±30 days). OLS on 21-y smoothed true GMT over historical + 3 SSPs; null = 10-y blocks of years
permuted inside each segment (same permutation for all cells, 40×); weights region-equal cos-lat. Effect = slope × the
SSP5-8.5 2081–2100 − 1995–2014 GMT change (3.3 K).
| statistic (tas / tasmax / tasmin) | mean t² vs null (z) | effect at +3.3 K, rms over cell-months | SSP3-7.0 vs SSP5-8.5 slope-map corr (null) | equal-warming χ²/dof |
|---|---|---|---|---|
| log within-window sd | 56 / 52 / 40 vs 22 / 22 / 18 (z 6–7) | 0.16 / 0.15 / 0.15 (tasmin mean −0.031) | 0.83–0.88 (≈0) | 1.15–1.27 |
| skewness | 9.1 / 10.2 / 11.5 vs 5.1 / 5.8 / 6.2 (z 5–6) | 0.16 / 0.17 / 0.22 (tasmin mean +0.026) | 0.51 / 0.53 / 0.66 | 1.02–1.09 |
| z0.02 / z0.98 (standardized tails) | z 5–7 | 0.29–0.34 K / 0.22–0.27 K (means −0.01…−0.03 K) | 0.36–0.55 | 1.02–1.10 |
| lag-1 r (within month) | 6.4 / 5.3 / 8.3 vs 3.9 / 3.2 / 4.9 (z 5–6) | 0.033 / 0.032 / 0.041 (means +0.004 / +0.001 / +0.011) | 0.39–0.49 | 0.99–1.00 |
| lag-3 r | z 4.5–6.4 | 0.035–0.039 | 0.29–0.32 | 1.00–1.01 |
- Reading: all forced changes are detectable, reproducible across scenarios and consistent at equal warming (no path
  dependence), but per cell-month the estimate is noisy: mean t² is only 1.5–2× its null, i.e. roughly half of the
  fitted line's spread is noise. Shape and persistence changes are small in K (tails ≈ 0.2–0.3 K rms at +3.3 K, mean ≈ 0).
- Pattern gate: leading 3 EOF modes of monthly anomalies per AR6 region × month (historical EOFs). Mode-variance slope
  on GMT: mean t² 2.8–3.7 vs null 1.9–2.5; ~10 % of region-months with t² > 9; median change of mode-1 variance at +3.3 K
  +1…+6 %. Per cell, interannual and daily log-sd respond differently (rms difference 18–20 % at +3.3 K; cell-map corr
  0.65–0.68; tasmin: daily sd −1 %/K, interannual ≈ flat). No shuffle null computed for that difference. Because the
  score is per cell, a mode rescaling reaches it only through each cell's monthly-anomaly amplitude, so the pattern
  component was built in that per-cell form (`_tiav`).

### (b)+(c) Builds and screens (3 folds, 243, s0; deltas vs v11 at 243)
| run tag (after `…prqd0.8c0.5x0.3pd0.2_pen10`) | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard Δ (126 / 370 / 585) | typical Δ |
|---|---|---|---|---|---|---|
| v11 | 0.04686 | 0.18129 | 0.21902 | 0.14906 | 0.0379 / 0.0640 / 0.0840 | 0.0588 / 0.1936 / 0.2308 |
| `_tqd1` | 0.04688 (+0.00002) | 0.18131 (+0.00002) | 0.21901 (−0.00000) | 0.14907 (+0.00001) | −0.0001 / +0.0002 / +0.0000 | +0.0000 / +0.0001 / −0.0000 |
| `_tar1` | 0.04685 (−0.00000) | 0.18130 (+0.00001) | 0.21900 (−0.00002) | 0.14905 (−0.00000) | −0.0000 / −0.0000 / −0.0001 | 0 / 0 / 0 |
Per index, `_tqd1`: SSP1-2.6 TNn +0.0003, SU +0.0002, TXx −0.0001; SSP3-7.0 TXx +0.0003, TNn +0.0003, ID +0.0002, SU −0.0002;
SSP5-8.5 FD +0.0007, TR +0.0003, TXx −0.0005, TNn −0.0004. `_tar1`: every index within ±0.0003 (GSL −0.0003 on SSP5-8.5).
Train metric (in-sample, own year ±2 excluded) `_tqd1`: 0.1830 / 0.2262, 0.0457 / 0.2265, 0.0442 / 0.1816 vs v11 0.1829 /
0.2261, 0.0457 / 0.2264, 0.0442 / 0.1814 (+0.0001…+0.0002); `_tar1` equal to v11.
- Plumbing (`--t-diag`, held-out render): the shape map moves within-month skewness by |Δskew| 0.005 (0.0025 early →
  0.0065 late century, SSP1-2.6); the AR filter moves lag-1 r by |Δr1| 0.0012–0.0017 (SSP1-2.6), 0.0021–0.0026 (SSP5-8.5,
  late 0.004–0.005), mean in the fitted direction. Both components act and act as fitted; they are an order of magnitude
  smaller than the gate's +3.3 K effects because the warp-size kernel draws donors whose forcing is close to the
  target's, and every Δφ-proportional component scales with that gap.
- Strength chosen on the inner tasks (training only, 121 realizations, amp 0.9, `outputs/idxfit/inner_tdep/`), mean of the
  two tasks for strength 0 / 0.5 / 1: fold SSP1-2.6 0.19695 / 0.19696 / 0.19697; SSP3-7.0 0.11587 / 0.11602 / 0.11604;
  SSP5-8.5 0.09841 / 0.09853 / 0.09852 → 1 (the screened value). Inner tasks gain more (+0.0001–0.00017) because each is
  fitted on one training SSP and its donors need more warp.
- Gate #0 (`scratchpad/gate0.py`; `gate0_vs_v11.json` in each arm's run dir): residual E = truth − v11 vs D = arm − v11,
  per index in truth-sd units, region-equal weights, control = D permuted across cells within AR6 regions (200×).
  `_tqd1`: rms(D) 0.01–0.02 sd (GSL 0.08–0.10); r with the residual −0.035…+0.09, above the permutation null for SU / TNn /
  WSDI on SSP1-2.6, FD / ID / TXx / TNn / GSL on SSP3-7.0, FD / TXx / TNn on SSP5-8.5 (z 4–11), but the first-order MSE
  change is ≤ 0.002 of truth variance for every index except GSL (−0.016…+0.004). `_tar1`: rms(D) 0.002–0.003 sd for
  TXx / TNn, 0.004–0.011 for WSDI / CSDI; CSDI on SSP3-7.0 points along the residual (r 0.031, z 6.7, ΔMSE −0.0006).
  Reading: the implied changes partly point the right way, but they are too small to move the score at this donor
  distance.
- Neither clears v11 by 2× seed noise; no 729 × 3-seed run earned. Not a verdict on the components: the next
  formulation is to let them pay for a wider donor pool (below).
- 04:15 **v12** = v11 + `--gsl-floor` + `--resp poolshr` (pool agent's shrunk pooled response), 3 folds at 729:

  | arm | s0 | s1 | s2 | 3-seed mean (sd) | per fold (126 / 370 / 585) |
  |---|---|---|---|---|---|
  | v11 | 0.14930 | 0.14931 | 0.14936 | 0.14932 (0.00003) | 0.04711 / 0.18162 / 0.21924 |
  | v11 + `_gslfloor` | 0.14977 | 0.14978 | 0.14983 | 0.14979 (0.00003) | 0.04750 / 0.18215 / 0.21973 |
  | v12 | 0.14991 | 0.14987 | 0.14991 | **0.14990** (0.00003) | 0.04753 / 0.18214 / 0.22002 |

  Floor at 729: +0.00047 (+0.00039 / +0.00053 / +0.00049), as at 243. `poolshr` on top: +0.00011 (3–4 seed sd), all
  of it on SSP5-8.5 (+0.00030: TXx +0.0010, WSDI +0.0012, SU +0.0009); SSP1-2.6 +0.00003, SSP3-7.0 −0.00001. Hard /
  typical (s0): v11+floor 0.0437 / 0.0591, 0.0713 / 0.1940, 0.0912 / 0.2311; v12 0.0437 / 0.0591, 0.0714 / 0.1940,
  0.0921 / 0.2315. The three levers add: v10 0.14922 + 0.00010 (pd0.2) + 0.00047 (floor) + 0.00011 (poolshr) = 0.14990.
  Note: v11+floor s1 SSP3-7.0 died out of memory four times in my lane (a third job on the card); its score file
  (03:28) was written by a run I did not launch, config identical except a newer default option (`t_iav` 0.0).
  v12 SSP2-4.5 phases queued (`queue_v12file`).
- The 03:28 v11+floor s1 SSP3-7.0 run was the coordinator's rerun (`rerun_gsl_s1_370.sh`, same flags as lane A);
  kept as part of the 3 × 3 baseline.

## 2026-12-10 04:40–05:45 — v12 + `_prqpool` at 729 (s0) and prqpool v3 (`_prqpoolsw`, prior switched by the target's signal)

**v12 + `_prqpool`** (`…_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729…s0`, queue
`scripts/idxfit_v12prq_queue.sh`): 0.04749 / 0.18220 / 0.22018 = 0.14996 vs v12 s0 0.04752 / 0.18212 / 0.22008 =
0.14991 (−0.00003 / +0.00008 / +0.00010, mean +0.00005). Hard / typical 0.0436 / 0.0591, 0.0716 / 0.1941, 0.0922 /
0.2316. pr-6 −0.01093 / +0.00136 / +0.00513 vs v12 −0.01088 / +0.00115 / +0.00488 (−0.00006 / +0.00020 / +0.00025).
Same sign pattern as at 243 on v11. Seeds 1–2 queued (`scripts/idxfit_v12prq_seeds_queue.sh`).

**prqpool v3** (`--prq-prior poolsw`): prior mean m = b_net · ρ²/(ρ² + ρ0²), ρ = |b_net × the target scenario's GMT-
feature change (2061–2080 minus 2005–2014)| / the quantile's residual interannual sd. A target with a small predicted
change pulls the slope toward zero (v2-like), a large one toward the net (v1). Grid on the inner tasks (the
validation scenario plays the target): λ ∈ {0.3, 1} × ρ0 ∈ {0.1, 0.3, 1, 3}; chosen λ0.3 with ρ0 0.3 / 1 / 1.
Caveat known in advance: on the SSP1-2.6 fold both inner targets (370, 585) are high-signal, so the switch point
for a low-signal target is not identified by its own inner tasks.
Screen, 243, s0, vs v11 at 243:
| run | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | pr-6 126 / 370 / 585 (3-fold) | hard / typical |
|---|---|---|---|---|---|---|
| v11 | 0.04686 | 0.18129 | 0.21902 | 0.14905 | −0.01124 / +0.00106 / +0.00451 (−0.00189) | 0.0379/0.0588 · 0.0640/0.1936 · 0.0840/0.2308 |
| v1 `_prqpool` | 0.04679 (−0.00007) | 0.18138 (+0.00010) | 0.21912 (+0.00011) | 0.14910 (+0.00005) | −0.01141 / +0.00131 / +0.00479 (−0.00177) | |
| v2 `_prqpoolsig` | 0.04694 (+0.00009) | 0.18120 (−0.00009) | 0.21877 (−0.00024) | 0.14897 (−0.00008) | −0.01102 / +0.00085 / +0.00390 (−0.00209) | |
| v3 `_prqpoolsw` | 0.04692 (+0.00007) | 0.18087 (−0.00042) | 0.21842 (−0.00060) | 0.14874 (−0.00031) | −0.01107 / +0.00002 / +0.00302 (−0.00268) | 0.0380/0.0589 · 0.0632/0.1931 · 0.0832/0.2301 |
v3 per pr index on the high folds: SSP3-7.0 R95p −0.0022, SDII / R10mm −0.0012, CDD −0.0011; SSP5-8.5 R95p −0.0034,
SDII −0.0024, R10mm −0.0020. v3 is worse than v2 on the high folds.

**Inner vs held-out ranking** (the coordinator's check; note: the inner tasks mis-ranked v1 and v2 already).
Inner MSE (lower = better) vs held-out pr-6 mean (higher = better), the four scored arms per fold:
| fold | per-cell | v1 | v2 | v3 | inner order (best first) | held-out order | Spearman |
|---|---|---|---|---|---|---|---|
| SSP1-2.6 | 0.15546 / −0.01124 | 0.15436 / −0.01141 | 0.15417 / −0.01102 | 0.15421 / −0.01107 | v2 v3 v1 cell | v2 v3 cell v1 | +0.8 |
| SSP3-7.0 | 0.18667 / +0.00106 | 0.18016 / +0.00131 | 0.17664 / +0.00085 | 0.17650 / +0.00002 | v3 v2 v1 cell | v1 cell v2 v3 | −0.8 |
| SSP5-8.5 | 0.16934 / +0.00451 | 0.16596 / +0.00479 | 0.16400 / +0.00390 | 0.16388 / +0.00302 | v3 v2 v1 cell | v1 cell v2 v3 | −0.8 |
- v3's inner ranking does NOT agree with the held-out one on the two high folds; there it is close to reversed: the
  more an arm pulls slopes toward zero, the better its inner MSE and the worse its held-out score. On SSP1-2.6 the
  orders nearly agree.
- Reading: the inner criterion (MSE of the predicted windowed-quantile change against one 21-y smoothed realization,
  one training SSP per task) rewards damping the predicted change; the score (per-index nNSE in time, mostly the forced
  trend) rewards keeping it. The criterion is the wrong objective for this knob, not only noisy.
- Consequence: no further variant of this family should be selected by that MSE. Next formulation: select λ / κ /
  ρ0 by the rendered inner-task SCORE (`--mode inner` renders the validation scenario's indices; ~2 × 4 min per
  candidate at 60 realizations), or by the slope of true on predicted change (`_prqdms`-style), which measures
  attenuation instead of rewarding it.
- 05:48 **v12 SSP2-4.5 file built and verified, NOT uploaded**:
  `outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_n729_gmtsm21_cal364_s0/submission_<same name>.parquet`
  4 phases rc=0 (~24 min each with the pooled-response selection), same floor cells as the v11+floor file (2136 /
  2122 / 2102 / 2140). 4 755 456 rows, 16 columns; order / finite / Kelvin checks passed. Against the v11+floor file:
  all correlations 1.0000 except CSDI 0.9997; mean |diff| TXx 0.011 K, TNn 0.017 K, SU / TR / FD / ID 0.04–0.05 d, WSDI
  0.21 d, GSL 0.065 d, and also the precipitation indices (Rx5day 0.13 mm, R95p 0.55 mm, CDD 0.11 d) with unchanged
  land means. The precipitation moves because the amplitude estimate (`msb`) depends on the temperature response and
  scales the target features that the precipitation map and its kernel also read.

### 2026-12-10 03:40–06:40 — interannual amplitude (`_tiav`, the per-cell form of the pattern rescaling), kernel width
| run tag | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | hard Δ (126 / 370 / 585) | train metric Δ |
|---|---|---|---|---|---|---|
| `_tiav1` | 0.04695 (+0.00009) | 0.18112 (−0.00017) | 0.21878 (−0.00024) | 0.14895 (−0.00011) | −0.0000 / −0.0009 / −0.0013 | −0.0001…−0.0003 |
| `_tiavr0.5` (inner choice; SSP1-2.6 = v11) | (v11) | 0.18120 (−0.00008) | 0.21894 (−0.00008) | −0.00005 | – / −0.0002 / −0.0003 | −0.0001 / 0 |
- `_tiav1` per index: SSP1-2.6 WSDI +0.0008, SU +0.0005, TR +0.0003; SSP3-7.0 CSDI −0.0008, FD / TR −0.0005; SSP5-8.5 FD
  −0.0015, SU −0.0008, TNn −0.0006. Plumbing: the realized interannual sd moves by |Δlog sd| 0.018 per cell-month (0.023
  late), −0.4 % on average. Gate #0 flips sign between folds: along the residual on SSP1-2.6 (SU r 0.055 z 9, TR 0.041
  z 8, WSDI 0.059 z 6), against it on SSP5-8.5 (FD r −0.125 z −23, SU −0.132 z −11). The per-cell slope of a single
  log-square value per year extrapolates badly.
- Inner tasks (mean of 2), strength 0 / 0.5 / 1, per cell: 0.19695 / 0.19688 / 0.19668; 0.11587 / 0.11584 / 0.11528;
  0.09841 / 0.09839 / 0.09811 (monotone down, mostly in the hard cohort) → 0. Region-pooled (`_tiavr`) 0.5 / 1: 0.19689 /
  0.19679; 0.11591 / 0.11586; 0.09843 / 0.09838 → 0 / 0.5 / 0.5; the held-out screen of that choice is −0.00008 on both
  folds, so the inner tasks mis-rank it by ~0.0001.
- Kernel width (inner tasks, does a better warp buy a wider donor pool?), mean of 2 tasks, v11 h1.0 / `_tqd1_tar1` h1.0 /
  v11 h1.3 / `_tqd1_tar1` h1.3: fold SSP1-2.6 0.19695 / 0.19698 / 0.19674 / 0.19672; SSP3-7.0 0.11587 / 0.11602 / 0.11585 /
  0.11603; SSP5-8.5 0.09841 / 0.09851 / 0.09834 / 0.09844. The components add the same +0.0000…+0.00015 at either width
  and h 1.0 stays the inner choice; shape + persistence = shape alone (`_tqd1` +0.00002 / +0.00017 / +0.00011). No
  held-out run of the combination (it would duplicate `_tqd1`).

### Summary (nothing clears v11 by 2× noise; no 729 × 3-seed run earned)
- Shape (`_tqd1`, inner-chosen strength): +0.00001; persistence (`_tar1`): −0.000002; interannual amplitude: −0.00011
  (per cell) / −0.00005 (pooled, inner-chosen). Seed sd at 243 ≈ 0.00004–0.00005 per fold.
- Why the forced changes, real as they are, do not reach the score: the warp-size kernel (h 1.0) draws donors whose forcing
  is already close to the target's, so every component proportional to Δφ = φ_target − φ_donor acts on a small Δφ
  (realized |Δskew| 0.005, |Δr1| 0.001–0.003 vs the gates' +3.3 K effects of 0.16–0.22 and 0.03–0.04). The donor's own
  shape / persistence noise averages out over 243 realizations. At deployment (SSP2-4.5, bracketed by the bank) Δφ is
  smaller still.
- Next formulations (not built): (1) interannual amplitude with a Ĝ-only slope and a noise-aware estimator (log of 21-y
  window variance rather than the per-year log-square, which is what extrapolated badly), chosen on inner tasks;
  (2) shape fitted with the region-pooled prior of `_resppoolshr` (half of each per-cell shape line is noise per the
  gate's t² ratio); (3) these components matter where donors must be far: the extrapolation edge (late SSP5-8.5), so a
  version that switches on only when the nearest-donor warp distance is large (the `kwarpx` regime) is the one place
  left with headroom.
- Infrastructure: `--smoke` with `--pr-warp qd` fails in `fit_prqd` (the windowed precipitation-quantile cache holds all
  6963 cells, not the smoke subset) — pre-existing, not fixed here; smoke tests of the new flags ran without `--pr-warp qd`.

### 2026-12-10 05:50–07:35 — ocean cells rendered by idxfit itself (rules hygiene)

- Until now every idxfit file took its (unscored) ocean cells from the pangolin file, i.e. the file held index maps
  of two emulators. Fixed: the ocean cells are rendered by the same generator.
- `scripts/idxfit_ocean_cache.py --lon-offset p` builds a daily-field cache for the ocean cells of longitude phase p
  in the layout of the land caches (`outputs/idxfit/ocean_p0..3`: 6861 / 6870 / 6871 / 6823 cells, ~4 min and ~17 GB
  each; thresholds from the cache's own 1961–1990 dailies; no qstats). Ocean cells have no AR6 region: `region` holds
  100 + 15° latitude band, used only as a grouping label (kernel cell weights, pooled-response embedding).
  The full grid is 55 296 cells = 27 871 land + 27 425 ocean, so ocean is four more phases of land-phase size.
- `run_idxfit.py --mode submit --cache outputs/idxfit/ocean_p<p>` runs unchanged with the full v12 options (per-cell
  warp, warp kernel, prqd map, own precipitation draw, gsl floor, poolshr); no fallback path was needed.
  `idxfit_submit.py --ocean` places land + ocean phases, requires that they cover all 55 296 cells without overlap,
  and writes `submission_<name>_allcells.parquet` (+ `submission_check_allcells.json`) next to the default file.
- **v12 all-cells file built and verified, NOT uploaded**:
  `outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_n729_gmtsm21_cal364_s0/submission_<same name>_allcells.parquet`
  4 755 456 rows, 16 columns, row_id in order. Land cells (27 871 × 86): all 15 indices bit-identical to the existing
  v12 file (land phases reused, not re-rendered). Ocean: all finite; TXx 273.4–311.8 K (mean 291.3), TNn 226.1–301.1 K
  (mean 276.1), SU / TR / FD / ID / GSL within 0–365, WSDI 0.04–364.2, CSDI 0–83.5, Rx5day 1.9–316 mm, CDD 4.0–350 d,
  CWD 0.2–99 d, R95p 6–1647 mm, R10mm 0–167 d, SDII 0.31–17.3 mm/d. Floor cells in the ocean phases: 4028 / 4037 /
  4060 / 4017. GPU peak 9.9 GB per ocean phase (13 GB cap), 1499 / 1391 / 1527 / 1448 s (~24 min each, 98 min total).

## 2026-12-10 07:00 — v12 + `_prqpool` at 729, seeds 0–2 (paired against v12's own seeds)

| seed | v12 (126 / 370 / 585 = mean) | v12 + `_prqpool` | Δ per fold | Δ mean | Δ pr-6 per fold |
|---|---|---|---|---|---|
| s0 | 0.04752 / 0.18212 / 0.22008 = 0.14991 | 0.04749 / 0.18220 / 0.22018 = 0.14996 | −0.00002 / +0.00008 / +0.00010 | +0.00005 | −0.00006 / +0.00020 / +0.00025 |
| s1 | 0.04751 / 0.18210 / 0.21999 = 0.14987 | 0.04758 / 0.18218 / 0.22010 = 0.14995 | +0.00007 / +0.00008 / +0.00011 | +0.00009 | +0.00018 / +0.00020 / +0.00027 |
| s2 | 0.04755 / 0.18219 / 0.22000 = 0.14991 | 0.04755 / 0.18220 / 0.22009 = 0.14995 | +0.00000 / +0.00001 / +0.00009 | +0.00003 | +0.00001 / +0.00002 / +0.00023 |
3-seed means: v12 0.14990, v12 + `_prqpool` **0.14995**; paired Δ +0.00006 (sd over seeds 0.00003, standard error
0.000017; paired t ≈ 3.3 on 2 df). Per fold: +0.00002 / +0.00006 / +0.00010. Hard / typical (s1): 0.0437 / 0.0592,
0.0717 / 0.1941, 0.0923 / 0.2315.
- Positive on all three seeds, and on SSP5-8.5 on every seed (+0.00009…+0.00011); SSP1-2.6 is −0.00002 / +0.00007 /
  0.00000, i.e. flat. Small but consistently signed: at seed level about 2 sd, carried by the high folds.
- Its λ was chosen by the inner MSE, which the v2/v3 check showed ranks this family badly on the high folds; λ 0.3 here
  happens to be the less damping of the candidates. Not a reason to retune it on held-out folds.

## 2026-12-10 09:20 — prqpool λ chosen by the rendered inner-task score (not the quantile MSE)
- Why: the quantile-MSE inner criterion ranked this family nearly in reverse on the high folds (Spearman −0.8).
  Re-select λ with `--mode inner` (renders the held-in validation scenario's indices), R=121, amp 0.9, stacked on v12
  (`--gsl-floor --resp poolshr --resp-cfg` = the per-fold inner pick). Queue `scripts/idxfit_prqlam_inner_queue.sh`,
  results `outputs/idxfit/inner_prq/*/<fold>/inner.json`. λ=0 is v12 (no prior). Score = mean of the 2 inner tasks.

| held-out fold | λ=0 (v12) | 0.1 | 0.3 (v13) | 1 | 3 | pick |
|---|---|---|---|---|---|---|
| ssp126 (inner: 370→585, 585→370) | 0.19775 | 0.19782 | 0.19794 | **0.19799** | 0.19789 | 1 |
| ssp370 (inner: 126→585, 585→126) | 0.11778 | 0.11801 | 0.11834 | 0.11834 | **0.11837** | 3 (1 within 0.00003) |
| ssp585 (inner: 126→370, 370→126) | 0.09998 | 0.10003 | 0.10026 | **0.10049** | 0.10033 | 1 |

- Inner pr-6 (mean of the 6 precipitation indices) moves the same way: λ=1 is best or tied on every fold
  (ssp126 +0.00037 vs +0.00025 at 0.3; ssp585 −0.01158 vs −0.01217). Every λ>0 beats λ=0 on every fold
  (+0.00014 to +0.00059), consistent with prqpool's small held-out gain.
- Differences between λ=0.3 and λ=1 are 0.00000–0.00023, i.e. at the R=121 noise level; this is a ranking, not a result.
- Rule from coordinator: the pick ≠ 0.3 on all 3 folds → screen at 729 s0, 3 folds, vs v12+prqpool s0
  (0.04749 / 0.18220 / 0.22018). Queued `scripts/idxfit_v12prqlam_queue.sh` (unit climx-pool-v12prqlam): λ=1 on all
  folds (uniform pick) + λ=3 on ssp370 (that fold's nested pick). Results below when done.

### 729 s0 screen (stacked on v12; deltas vs v12+prqpool λ=0.3 s0)
| variant | ssp126 | ssp370 | ssp585 | mean | Δ mean | hard Δ (126/370/585) | typical Δ | pr-6 Δ |
|---|---|---|---|---|---|---|---|---|
| λ=0.3 (v13) | 0.04749 | 0.18220 | 0.22018 | 0.14996 | — | — | — | — |
| λ=1 (uniform pick) | 0.04750 | 0.18221 | 0.22021 | 0.14997 | +0.00001 | +0.00006 / −0.00002 / +0.00005 | +0.00000 / +0.00001 / +0.00001 | +0.00000 / +0.00001 / +0.00007 |
| nested pick (1 / 3 / 1) | 0.04750 | 0.18217 | 0.22021 | 0.14996 | −0.00000 | ssp370 λ=3: −0.00002 | ssp370: −0.00004 | ssp370: −0.00009 |

- λ=1 is ahead on all 3 folds, but only by +0.000005 / +0.000005 / +0.00003. The noise floor is about 0.00003 (the paired
  per-seed sd of the prqpool gain), so this is inside the noise. The rendered inner score ranked λ=1 above 0.3 on held-out
  too, but the size of that gap is not resolved. λ=3 on ssp370 is −0.00004 (pr-6 −0.00009): there the inner pick did not transfer.
- Reading: λ in [0.3, 1] is a plateau. The rendered inner criterion is consistent with held-out in direction (it is unlike the
  quantile MSE), so it is the selector to use for the next prqpool-family variants. λ=1 vs 0.3 is not a basis
  for rebuilding v13. If it is wanted, it needs seeds 1–2 at 729 (paired, same as v12 vs v12+prqpool).

### 2026-12-10 07:36–11:02 — v13 file build: failed start, relaunched with a fixed prior weight

- v13 = v12 + `--prq-prior pool` (pooling agent's `_prqpool`). My first queue (`queue_v13`, 07:36) passed no
  `--prq-lam`. In deployment there is no inner task (three training scenarios), so every phase stopped with
  `ValueError: prq_inner runs on LOSO folds (two training SSPs); give --prq-lam for deployment` — after redoing the
  pooled-response selection each time, and my gate retried it six times per phase. About 3.4 h of GPU wasted; I had
  only checked that the first phase loaded, not that it got past the prior step. Stopped by PID at 11:01.
- Relaunched 11:02 (`queue_v13b`) with **`--prq-lam 0.3`**: the weight the LOSO inner tasks chose on all three folds
  (`prq_inner.json` "chosen": [0.3, 0.0] for SSP1-2.6, SSP3-7.0, SSP5-8.5; the coordinator's λ screen at 729 had λ = 1
  at +0.00001, a tie). A fixed λ is the honest deployment choice since no inner task exists there. Run name
  `…_resppoolshr_prqpool0.3_n729…`.
- Gate changed (`gpuwait12f.sh`): retries only on CUDA out-of-memory; any other failure aborts the queue at once.

## 2026-12-10 11:00–12:00 — `_sutrfloor`: SU / TR saturation floor on the daily fields (v13 + `--sutr-floor`, 729, s0)
- What: probe #1's warming-safe side (`PROBES_forcing.md`), built in the same style as `--gsl-floor`. Cells are chosen
  from the fold's training scenarios only, and only where SU (resp. TR) equals the number of days in every year of both
  training SSPs. In those cells `tasmax` is floored at 25.01 °C (SU) and `tasmin` at 20.01 °C (TR). On TR-raised days,
  `tas` and `tasmax` are raised as needed to keep tasmin ≤ tas ≤ tasmax. GSL is unaffected because tas ≥ 20 °C.
  - Raising tasmin can also move TNn and CSDI, and raising tasmax can move TXx and WSDI. In practice only TNn moved, by
    +0.000001.
  - **LOCAL ONLY: it targets index thresholds, so it needs the user's approval before any submission.**
- Why: the probe gave about +0.00002–0.00004 per fold beyond GSL, under a training-only cell selection.
- Queue `scripts/idxfit_sutr_queue.sh` (unit climx-pool-sutr). Smoke: `outputs/smoke_runs/` (n9, ssp126).
- The floor does not touch the RNG, so the donor draws are identical to v13 s0. The deltas are therefore exact paired
  effects, not seed noise.

| fold | v13 s0 | + sutrfloor | Δ | hard Δ | typical Δ | SU Δ | TR Δ | cells SU / TR | touched per realization: SU cell-yrs / days, TR cell-yrs / days |
|---|---|---|---|---|---|---|---|---|---|
| ssp126 | 0.04749 | 0.04752 | +0.000028 | +0.000001 | +0.000022 | +0.000063 | +0.000360 | 142 / 427 | 8.9 / 12.1, 10.2 / 16.9 |
| ssp370 | 0.18220 | 0.18225 | +0.000042 | +0.000001 | +0.000033 | +0.000133 | +0.000500 | 141 / 417 | 9.1 / 13.1, 5.3 / 10.3 |
| ssp585 | 0.22018 | 0.22020 | +0.000013 | +0.000001 | +0.000012 | +0.000072 | +0.000127 | 141 / 421 | 6.9 / 9.1, 3.6 / 6.0 |
| mean | 0.14996 | 0.14999 | +0.000028 | | | | | | of 598,818 cell-years (86 × 6963) |

- Only SU and TR move. TNn moves +0.000001 on two folds; no other index changes by more than 5e-7.
- The gain is positive on all three folds and matches the probe's estimate (+0.00002 / +0.00004 / +0.00001). It is tiny
  because v13 leaks in only about 10 cell-years per realization out of about 25k (SU) and 36k (TR) saturated cell-years.
- The 3-seed sd of v13's mean is about 0.00003, but that is between-seed noise. This comparison is paired on identical
  draws, so the +0.000028 is the real effect of the floor at this seed. It is not a ranking between different arms.

### 2026-12-10 07:40–13:00 — tdep v2: A `_tqdp` (shrunk shape), B `_te` (edge switch), C `_tiavw` (window GMT iav)

All at 243 realizations, seed 0; inner = `--mode inner --inner-amps 0.9 --inner-real 121`, outputs/idxfit/inner_tdep.
- v12@243 control: 0.04735 / 0.18192 / 0.21966 = 0.14964 (+0.00059 vs v11@243; hard +0.0057 / +0.0074 / +0.0076).
- **A on v11** (`_tqdp1`, λ by closed-form inner MSE 0.3 / 1 / 1): +0.00002 / +0.00003 / −0.00001 = +0.00001; hard ≈ 0;
  train unchanged; |Δskew| 0.005–0.008 (plumbing ok). **A on v12** (`…_resppoolshr_tqdp1…`) vs v12@243:
  +0.00002 / +0.00003 / −0.00001 = +0.00001 (vs v11: +0.00060, additive). Below the +0.00010 bar.
- A λ by *rendered* inner score (memory: inner MSE misranks), ungated strength 1, SSP3-7.0 fold: λ0 (`_tqd1`) +0.00017,
  λ1 0.00000, λinf −0.00013 → pooling removes the part that pays; rendered choice is λ0 = `_tqd1` (held-out +0.00001).
- **C** `_tiavw<s>` inner Δ (126 / 370 / 585 folds): s0.5 −0.00005 / −0.00014 / −0.00004; s1 −0.00024 / −0.00075 /
  −0.00034; s−0.5 −0.00006 / −0.00012 / −0.00014. Both signs lose → v11's interannual amplitude (κ from `--amp msb`) is
  already at the local optimum; inner choice 0 = v11, held-out Δ 0 by construction.
- **B** `_te<d0>` inner. d_min (h units) on inner tasks: 126-fold extrap task q10/50/90/max 0.025/0.045/0.224/0.625,
  reverse task max 0.055; 370-fold extrap task median 1.06, max 3.4. Shape ×2 gated: 126 −0.00002…0, 370 −0.00022 (flat
  in d0), 585 −0.00009…−0.00013. Shape + iav gated: 126 −0.00006…0, 370 −0.00078, 585 −0.00028. Shape ×1 (λ1) gated
  (v1.1): 126 −0.00001/0, 370 −0.00005, 585 0/−0.00001. Inner choice: off (= v11) on every fold. In the far-donor
  regime the shape map at 2× overshoots (370 extrap task −0.00043 vs +0.00023 for ungated `_tqd1`), opposite to B's
  premise. Diagnostic held-out of B (qdp λ1 + iavw1, d0 0.3; NOT inner-chosen) queued as queue_bho.
- Next formulations: shape lines per cell unshrunk but with strength chosen per d_min bin on rendered inner score;
  interannual amplitude is not the lever (κ already calibrated) — leave it.

## 2026-12-10 12:00–13:35 — forcing probes #4 / #2 under the strict control; `_dtraer` built and scanned on inner tasks
- **Which control the old ceilings used.** The figures +0.00027 (#4, 585 gap form) and +0.0001–0.00026 (#2) are the
  **weak, beyond-ramp** numbers: a joint per-region oracle on [Ĝ-ramp, x] minus ramp alone, net of a year-shuffled x.
  `PROBES_forcing.md` only compared those numbers with the generic control's own beyond-ramp value. It never fitted x
  on top of the generic shapes.
- **Strict check.** Script: scratchpad `probes/strict.py`, results `out_strict.json` / `out_strict_dtr.json`. The
  per-region oracle is a joint fit on [ramp, ramp², v11 pattern × ramp, x] minus the same without x, net of
  year-shuffled x (3 draws). Indices: TXx/SU/WSDI for #4; TXx/SU/ID plus TNn/TR/FD for #2. Base predictions are v13 s0
  (v11 gives the same picture).

| candidate | ssp126 | ssp370 | ssp585 | ≥ +0.0001 on a fold? |
|---|---|---|---|---|
| #4 wet/dry tasmax, full form | −0.00009 | −0.00003 | +0.00002 | no |
| #4 wet/dry tasmax, 585 gap form | — | — | +0.00003 (beyond-ramp +0.00025) | no |
| #2 per-variable tasmax+tasmin (probe's x) | −0.00002 | +0.00021 | +0.00013 | yes (370, 585) |
| #2 DTR-only (+½Δ tasmax, −½Δ tasmin) | −0.00001 | +0.00020 | +0.00028 | yes (370, 585) |

- The per-variable form of #2 mixes in a mean-warming disagreement between the [g, lnCO2, gSO2] OLS and the warp, of up
  to 1.5 K in an inner task (smoke run). So I built only the **DTR-only form**.
- **Build:** `--dtr-aer s` / `_dtraer<s>` in `scripts/run_idxfit.py` (`dtr_term`).
  - Per cell, an OLS of the bank rows' annual-mean tasmax and tasmin on [1, g, lnCO2, gSO2]. The bank rows are the
    render's training data only: historical from 1950 plus the training SSPs, or the inner task's single SSP.
  - The predicted DTR change from the 2015–2034 mean, minus the warp's implied DTR change (A·φ with the render's
    amp/gain), is scaled by s and applied annually: +½ on tasmax, −½ on tasmin, tas unchanged, then the order is restored.
- **Strength by the rendered inner score.** `scripts/idxfit_dtraer_inner_queue.sh`: R=121, amp 0.9, on v13. s=0 is the
  existing prqpool0.3 inner run.

| fold | s=0 (v13) | 0.1 | 0.3 | 1 | inner pick |
|---|---|---|---|---|---|
| ssp126 | 0.19794 | 0.19794 | 0.19775 | 0.19533 | 0 (0.1 tie) |
| ssp370 | 0.11834 | 0.11823 | 0.11746 | 0.11081 | 0 |
| ssp585 | 0.10026 | 0.10017 | 0.09953 | 0.09343 | 0 |

- Monotone in s: every s>0 is worse on every inner task, and the hard cohort falls most (e.g. ssp370: 0.04643 → 0.03952
  at s=1). At s=1 the late-century correction is 0.16–0.6 K mean |ΔDTR| per inner task, against a real DTR change of
  ≈0.01–0.09 K.
  - Reading: the per-cell 4-feature OLS fitted on historical + one SSP is noise-dominated. The oracle's +0.0002 came from
    a per-region free coefficient on the shape, which a fixed s cannot reproduce.
- **No 729 screen.** The inner score picks s=0, i.e. v13 itself, on every fold. Per the coordinator's rule, the GPU lane
  went to seeds 1–2 of v13+sutrfloor (`scripts/idxfit_sutr_seeds_queue.sh`).
- **Next formulation if #2 is revisited:**
  - A pooled / regional DTR aerosol coefficient (one per AR6 region, or a pooled net as in prqpool) with shrinkage.
  - Applied as the aerosol term only (β_SO2 × ΔgSO2 on DTR), not as "candidate minus warp".
  - Its strength chosen by the same rendered inner score.

### 2026-12-10 13:00–14:00 — tdep follow-up: A λ by rendered inner score; B held-out diagnostic; v3 queued

- A, rendered inner Δ vs v11 (ungated, strength 1), folds 126 / 370 / 585: λ0 (`_tqd1`) +0.00002 / +0.00017 / +0.00011;
  λ1 +0.00001 / 0.00000 / +0.00002; λinf −0.00001 / −0.00013 / −0.00011. Monotone: pooling removes what pays. The
  closed-form change-MSE (chose 0.3 / 1 / 1) misranks it. Rendered choice λ0 = `_tqd1` (held-out +0.00001).
- B held-out diagnostic (`_tqdp1l1_tiavw1_te0.3`, the briefed setting, NOT inner-chosen) vs v11@243: SSP5-8.5 −0.00007
  (hard −0.0001; SU −0.0005, TNn −0.0004, FD −0.0003; switch on in 9/86 years, held-out d_min q90 0.299, max 0.708);
  SSP3-7.0 0.00000 (held-out d_min max 0.06 → never on); SSP1-2.6 −0.00000 (no-op); mean −0.00002. Inner (−0.00028 / −0.00078)
  and held-out agree in sign. Held-out targets almost never need a far donor (d_min < 0.06 except the last ~10 years
  of SSP5-8.5), whereas the one-SSP inner tasks reach 3.4 — the edge regime is nearly empty on held-out folds.
- tdep v3 = v12 + `--t-warp qd` + `--t-bins "0.1:s_near,s_far"` (new flag, `_tb` code). Inner scan queued: each bin
  alone at s ∈ {0.5, 1, 1.5} + v12 inner baseline, 3 folds; then held-out 243 × 3 vs v12@243.

## 2026-12-10 13:30–14:55 — probe #2 v2: `_dtraerr<s>`, the regional EB-shrunk aerosol DTR term
- **What.** `--dtr-aer s --dtr-aer-mode reg` (`dtr_term_reg` in `scripts/run_idxfit.py`). Per AR6 region (land only:
  idxfit renders land cells, and the ocean fill is outside it), an OLS of the region-mean annual DTR of the render's
  bank rows (training data only) on [1, g, lnCO2, gSO2].
  - β_SO2 is shrunk toward the precision-weighted global β by empirical Bayes in closed form: between-region variance τ²
    by method of moments, AR(1)-inflated standard errors. The shrink is not chosen by change-MSE.
  - Applied as β_SO2[region] × (gSO2_t − its 2015–2034 mean): +½ on tasmax, −½ on tasmin, tas unchanged. This is the
    aerosol term alone, not "candidate minus warp".
- **Size sanity** (scratchpad `probes/dtr2_sanity.py`, `out_dtr2.json`; full LOSO training rows, v13 s0 base).
  - Late-century mean |ΔDTR|: EB 0.063 / 0.026 / 0.052 K (raw 0.091 / 0.047 / 0.068, global 0.026 / 0.010 / 0.013).
    Comparable to the real 0.01–0.09 K, so it passes.
  - Median shrink weight toward global: 0.28 / 0.44 / 0.21.
  - Regional correlation of the late-century ΔDTR with the 21-y smoothed truth: −0.23 / +0.43 / +0.05 (EB).
  - Strict oracle beyond the generic shapes: EB +0.00028 / −0.00023 / +0.00051, global β +0.00025 / −0.00006 / +0.00048.
    So most of the oracle's room is the **gSO2 time shape itself**, not the regional pattern of β.
- **Strength by the rendered inner score** (`scripts/idxfit_dtraerr_inner_queue.sh`, R=121, amp 0.9, on v13). In the
  inner tasks the correction is small: 0.001–0.1 K mean |.|.

| fold | s=0 (v13) | 0.3 | 1 | inner pick |
|---|---|---|---|---|
| ssp126 | 0.19794 | 0.19795 | 0.19796 | 1 (+0.00002) |
| ssp370 | 0.11834 | 0.11827 | 0.11778 | 0 |
| ssp585 | 0.10026 | 0.10027 | 0.10019 | 0.3 (+0.00001) |

- Unlike v1 (−0.007 at s=1 on ssp370), v2 is neutral to within ±0.00002 on two folds. It loses on ssp370 (−0.00056 at
  s=1), from the ssp585→ssp126 task (0.04272 → 0.04164).
- The picks above 0 are within the noise of R=121. Per the coordinator's rule, the per-fold picks are screened at 729 s0:
  ssp126 s=1 and ssp585 s=0.3. ssp370's pick is v13 itself. Queue `scripts/idxfit_dtraerr_screen_queue.sh` starts after
  the sutrfloor seeds. Results below.

### `_sutrfloor` seeds 0–2 at 729 (paired against v13's own seeds)
| seed | v13 (126 / 370 / 585) | + sutrfloor | Δ per fold | Δ mean |
|---|---|---|---|---|
| s0 | 0.04749 / 0.18220 / 0.22018 | 0.04752 / 0.18225 / 0.22020 | +0.000028 / +0.000042 / +0.000013 | +0.000028 |
| s1 | 0.04758 / 0.18218 / 0.22010 | 0.04760 / 0.18223 / 0.22011 | +0.000026 / +0.000043 / +0.000014 | +0.000028 |
| s2 | 0.04755 / 0.18220 / 0.22009 | 0.04758 / 0.18224 / 0.22011 | +0.000028 / +0.000042 / +0.000015 | +0.000028 |

- Paired mean +0.000028, sd across seeds < 0.000001; the 3-seed means are 0.14996 → 0.14999. Hard +0.000001, typical
  +0.000023, SU +0.00009, TR +0.00033 (fold means).
- A real and deterministic gain, but tiny. Still LOCAL ONLY: it targets index thresholds, so it needs the user's approval.

### `_dtraerr1` on ssp126 at 729 s0: −0.00038 held-out vs +0.00002 inner. Diagnosis (not a verdict)
- Score 0.04711 vs v13 0.04749 (Δ −0.000384); hard −0.00055, typical −0.00039.
- **Per-index Δ.** Only temperature indices move; GSL and all 6 precipitation indices are exactly 0.
  - The tasmax side loses: WSDI −0.0037, SU −0.0022, TXx −0.0012.
  - The tasmin side mostly gains: ID +0.0007, FD +0.0005, TR +0.0004, CSDI +0.0001, but TNn −0.0004.
- **Applied size.** The held-out render's late-century mean |ΔDTR| is 0.062 K (cell-mean ΔDTR +0.046 K). That matches
  the 0.063 K sanity figure, so the term is the intended size.
  - With β_global −0.013 per feature-sd and shrink median 0.27 (fit on hist + ssp370 + ssp585), ΔDTR > 0 because
    gSO2 falls.
- **Extrapolation: yes.**
  - The gSO2 feature (log1p(gSO2 / hist mean)) spans 0.314–1.197 on the training rows (hist 1950–2014 + 370 + 585).
    ssp126 falls below the training minimum from 2045 on (56 of 86 years) and reaches 0.100 in 2100.
  - ΔgSO2 late vs 2015–2034 is −0.58 on ssp126, against −0.33 (370) and −0.42 (585). So β × ΔgSO2 is applied
    linearly beyond any training state.
  - The ssp126 fold's inner tasks (370→585, 585→370) never reach that low-SO2 regime. This is why the inner score
    could not see the loss.
- **Bias direction** (held-out land means, late = 2081–2100).
  - v13 is already warm-biased on ssp126 for TXx (+0.03 K late), SU (+0.02 d), TNn (+0.24 K) and TR (+0.70 d).
  - The term pushes tasmax up (SU +0.10 d, WSDI +0.83 d, TXx +0.02 K late) and tasmin down (TR −0.12 d,
    TNn −0.02 K).
  - So it worsens the tasmax extremes and helps the tasmin ones. WSDI, a run-length threshold index, amplifies a
    +0.023 K late tasmax shift into +0.8 d/yr, and is the largest single loss.
- **Reading.** The loss comes from (1) linear extrapolation of the aerosol term past the training gSO2 range and (2) the
  tasmax half, where v13's warp already carries the aerosol signal through its gaer/aer features, so the term
  double-counts there.
  - Next formulation, if pursued: clip ΔgSO2 to the training range (no extrapolation), and fit β as the aerosol
    coefficient of the warp's residual DTR (bank DTR minus the warp's implied DTR) rather than of raw DTR, so it
    cannot double-count.

### `_dtraerr` 729 s0 screen, per-fold inner picks (vs v13 s0)
| fold | pick | v13 s0 | + dtraerr | Δ | hard Δ | typical Δ |
|---|---|---|---|---|---|---|
| ssp126 | s=1 | 0.04749 | 0.04711 | −0.00038 | −0.00055 | −0.00039 |
| ssp370 | s=0 (= v13) | 0.18220 | 0.18220 | 0 | 0 | 0 |
| ssp585 | s=0.3 | 0.22018 | 0.22024 | +0.00006 | +0.000003 | +0.00004 |
| mean | | 0.14996 | 0.14985 | −0.00011 | | |

- On ssp585 there is no gSO2 extrapolation (0 years clipped). Applied late |ΔDTR| is 0.015 K at s=0.3.
  - Per index: FD +0.0005, WSDI +0.0005, SU +0.0004, TXx +0.0002, against TNn −0.0003, TR −0.0002, ID −0.0001.
  - Here the tasmax half gains and the tasmin half loses, the opposite of ssp126. v13 is less warm-biased on ssp585.
- The mean is negative because of ssp126's extrapolation (diagnosed above). Next is v3 (`_dtraerx` / `_dtraerxn`,
  residual fit + gSO2 clip).
  - Held-out clipped years: ssp126 56 / 86 (from 2045; all of 2081–2100), ssp370 0, ssp585 0.
  - Inner tasks clipped: 370→585 57, 585→370 0, 126→585 0, 585→126 56, 126→370 0, 370→126 76.

## 2026-12-10 16:30–18:05 — probe #2 v3: `_dtraerx<s>` (warp-residual fit + gSO2 clip) and `_dtraerxn<s>` (tasmin half only)
- **What.** `--dtr-aer-mode res` / `restn`. Same regional EB-shrunk β_SO2 as v2, with two changes:
  - The regression target is the bank DTR minus the warp's implied DTR, (A_tx − A_tn)·φ_bank month-weighted, so β is
    only what the warp misses.
  - The target gSO2 is clipped to the bank rows' range before the change is taken.
  - `restn` applies −½Δ to tasmin only.
- **Inner scan** (`scripts/idxfit_dtraerx_inner_queue.sh`, R=121, amp 0.9, on v13):

| fold | v13 | x0.3 | x1 | xn0.3 | xn1 | pick |
|---|---|---|---|---|---|---|
| ssp126 | 0.19794 | 0.19794 | 0.19795 | 0.19794 | 0.19794 | x1 (+0.00001) |
| ssp370 | 0.11834 | 0.11831 | 0.11814 | 0.11832 | 0.11826 | 0 |
| ssp585 | 0.10026 | 0.10026 | 0.10027 | 0.10026 | 0.10025 | x1 (+0.00001) |

- The residual fit makes the term much smaller: late |ΔDTR| in the inner tasks is 0.002–0.05 K at s=1, against
  0.03–0.1 K in v2.
- The ssp370 loss shrinks from −0.00056 (v2, s=1) to −0.00020. The tasmin-only variant never beats v13 (picks 0
  everywhere).
- The x1 picks above 0 are +0.00001 each, below the R=121 noise. Per the rule they are screened at 729 s0: ssp126 and
  ssp585 at s=1; ssp370's pick is v13 itself. Queue `scripts/idxfit_dtraerx_screen_queue.sh`.

### `_dtraerx1` 729 s0 screen (vs v13 s0)
| fold | pick | v13 s0 | + dtraerx | Δ | hard Δ | typical Δ | clipped years | late mean |ΔDTR| |
|---|---|---|---|---|---|---|---|---|
| ssp126 | s=1 | 0.04749 | 0.04736 | −0.00014 | −0.00023 | −0.00014 | 56 | 0.031 K |
| ssp370 | s=0 (= v13) | 0.18220 | 0.18220 | 0 | 0 | 0 | — | — |
| ssp585 | s=1 | 0.22018 | 0.22027 | +0.00009 | −0.00003 | +0.00003 | 0 | 0.044 K |
| mean | | 0.14996 | 0.14994 | −0.00002 | | | | |

- v3 recovers about two thirds of v2's ssp126 loss (−0.00038 → −0.00014), and ssp585 gains a little more (+0.00006 at
  v2 s=0.3 → +0.00009). The mean is still −0.00002.
- The clip freezes the correction at its 2045 value; it does not switch it off. ssp126's late |ΔDTR| is still 0.031 K.
- The per-index pattern is the same as v2 and opposite between folds:
  - ssp126 loses on tasmax (WSDI −0.0015, SU −0.0008, TXx −0.0005, TNn −0.0003) and gains FD/ID (+0.0005 / +0.0004).
  - ssp585 gains on tasmax and FD (FD +0.0011, WSDI +0.0010, SU +0.0008, TXx +0.0004) and loses on tasmin
    (TNn −0.0009, TR −0.0008, ID −0.0004).
  - This tracks each fold's own v13 warm-bias pattern more than a forced DTR signal.
- **Next formulation if pursued:** move the DTR aerosol term into the warp fit itself, as a regionally pooled
  DTR-specific gSO2 coefficient estimated jointly with A, instead of a second-stage correction. Taper the target gSO2
  toward its training-edge value instead of a hard clip. Any arm needs seeds before the +0.00009 on ssp585 is read as
  real (single seed; v13's per-fold seed sd is about 0.00005).

## 2026-12-10 19:00– — v13+sutrfloor submit pre-build (local only), and probe #2 v4 (`_dtraerw`)
- **Submit pre-build.** `scripts/idxfit_v13sutr_submit_queue.sh`: fail-fast, retries only on CUDA OOM, `--prq-lam 0.3`.
  - Aborted on phase `cache`. CUDA OOM at render-chunk 6 / 4 / 2, in `build_ctx` while loading the deployment bank
    (hist + 3 SSPs, int16, 4 variables ≈ 6.6 GB) under `--gpu-gb 8`. The verified v13 file used `--gpu-gb 12`.
  - Asked the coordinator for a 12 GB cap. Nothing was built or uploaded.
- **#2 v4** (`--dtr-aer-mode warp`, `_dtraerw<s>`, `dtr_warp_setup` in `scripts/run_idxfit.py`).
  - Inside the warp's mean shift, the per-cell aerosol DTR coefficients (tasmax − tasmin, month mean) of the gaer (3) and
    aer (6) columns are replaced by their AR6-region means.
  - The target aerosol features are softly tapered beyond the bank's per-cell range: edge ∓ w·tanh(|g − edge|/w),
    w = 0.25 sd.
  - Applied as a donor-specific extra shift, ±½ s on tasmax / tasmin.
- **Size sanity** (CPU, v13 s0 warps; late − early mean |ΔDTR| changed by the pooling):
  - gSO2 column alone: 0.0047 / 0.0022 / 0.0028 K. Too small, so all aerosol columns are used.
  - All 9 aerosol columns: 0.015 / 0.0055 / 0.014 K, the bottom edge of the real 0.01–0.09 K.
  - The warp's own total aerosol DTR change is 0.007–0.018 K. Pooling cannot add the DTR widening v13 under-predicts.
- Inner scan `scripts/idxfit_dtraerw_inner_queue.sh` (s ∈ {0.3, 1}, R=121) is running. Results below.
- **v4 inner scan** (R=121, amp 0.9, on v13):

| fold | s=0 (v13) | 0.3 | 1 | pick |
|---|---|---|---|---|
| ssp126 | 0.19794 | 0.19794 | 0.19793 | 0 |
| ssp370 | 0.11834 | 0.11834 | 0.11832 | 0 |
| ssp585 | 0.100257 | 0.100284 | 0.100276 | 0.3 (+0.00003) |

  - Neutral to within ±0.00003 everywhere, as the size sanity predicted. The applied late − early |ΔDTR| is
    0.005–0.016 K at s=1.
  - The taper is active on 76–91 % of cell-years, because a single-SSP inner bank has narrow per-cell ranges for the
    local aerosol tokens.
  - ssp585's pick is above 0, so per the coordinator's rule it runs at 729 on seeds 0–2, paired against v13 s0–s2
    (`scripts/idxfit_dtraerw_seeds_queue.sh`). ssp126 / ssp370 pick 0 (= v13).
- **Submit pre-build** relaunched with `--gpu-gb 12` and a 12.2 GB gate (coordinator-authorized), render-chunk 11 as v13.
- **v4 at 729 on ssp585, s=0.3, seeds 0–2** (paired against v13 s0–s2): Δ −0.000017 on every seed (sd 0.000001), hard
  −0.000036, typical −0.000014. Per index: FD −0.0001, WSDI −0.0001, SU −0.00006, TXx −0.00003, TR +0.00005.
  - The inner pick (+0.00003 at R=121) did not transfer; the held-out effect is a small, deterministic loss.
  - v4 changes only 0.005–0.016 K of DTR, which is too little to move the score either way.
  - The aerosol DTR content of v13's warp is itself small (0.007–0.018 K), so re-pooling it cannot supply the DTR
    widening v13 misses.
  - Next formulation, if #2 is pursued further: add DTR as its own fitted response in the warp, with gSO2 entering it
    directly, rather than redistributing the existing small coefficient.

## 2026-12-10 ~22:00 — probe #2 v5: `_dtraero<s>`, DTR as its own fitted response
- **What.** `--dtr-aer-mode own`, `dtr_own_setup` in `scripts/run_idxfit.py`.
  - Per AR6 region, an OLS of the bank rows' region-mean annual DTR on [1, g, lnCO2, gSO2] (training data only); the
    target gSO2 is tapered beyond the bank range (w = 0.25 sd).
  - It replaces the DTR response the warp implies through its separate tasmax / tasmin fits, (A_tx − A_tn)·φ (month
    mean), applied as a donor-specific shift of ±½ s [β·(x̃_t − x_b) − (d_imp(φ_t) − d_imp(φ_b))].
- **Size check** (CPU, `probes/dtr5_size.py`; late − early, mean |.| over the 46 regions):

| fold | v5 own | v13 implied | truth | v5 − v13 | corr(v5, truth) | corr(v13, truth) | corr(truth − v13, v5 − v13) |
|---|---|---|---|---|---|---|---|
| ssp126 | 0.061 K | 0.040 K | 0.105 K | 0.041 K | −0.25 | 0.05 | −0.29 |
| ssp370 | 0.143 K | 0.174 K | 0.173 K | 0.118 K | 0.76 | 0.87 | +0.52 |
| ssp585 | 0.311 K | 0.217 K | 0.187 K | 0.119 K | 0.66 | 0.82 | −0.49 |

  - The size passes (well above 0.01 K), so the inner scan is queued behind the submit build
    (`scripts/idxfit_dtraero_inner_queue.sh`, s ∈ {0.3, 1}).
  - Expected direction from the size check: v13's own implied DTR pattern matches the truth better than v5 on every
    fold. v5's correction points the right way only on ssp370 and the wrong way on ssp126 / ssp585 (on ssp585 it
    overshoots: 0.31 vs truth 0.19 K).

### 2026-12-10 18:00–22:00 — tdep v3: per-d_min-bin shape strength on v12 (`_tqd1_tb0.1s<near>-<far>`)

- Inner (rendered, Δ vs v12 inner, one bin at a time, s 0.5 / 1 / 1.5): near (d_min < 0.1) 126 +0.00002 / +0.00001 /
  −0.00000, 370 +0.00004 / +0.00006 / +0.00007, 585 +0.00002 / +0.00004 / +0.00004; far 126 −0.00001 / −0.00002 /
  −0.00003, 370 +0.00010 / +0.00006 / −0.00009, 585 +0.00008 / +0.00004 / −0.00009 (far overshoots above 0.5).
  Picks (near, far): 126 (0.5, 0), 370 (1.5, 0.5), 585 (1.5, 0.5).
- Held-out 243 s0 vs v12@243: 126 0.04737 (+0.00002), 370 0.18189 (−0.00003), 585 0.21969 (+0.00002); **mean +0.00000**.
  Hard +0.0000 / +0.0002 / −0.0002. 370: SU −0.0006, TNn +0.0004, FD −0.0003, ID +0.0003. 585: FD +0.0010, TXx −0.0006,
  TNn −0.0004. Held-out years per bin: 126 all near; 370 all near; 585 73 near / 13 far (d_min max 0.71). Train ≈ unchanged.
- Below the bar (≥ +0.00010, no fold < −0.00005). Inner gains of the near bin (+0.00004…+0.00007) did not transfer: the
  near-bin strength 1.5 that inner preferred is −0.00003 on held-out SSP3-7.0. Near-bin {2, 3} inner extension queued
  (queue_v3n) per coordinator; any re-pick needs held-out confirmation given this inner→held-out gap.

### v13+sutrfloor all-cells submission file: BUILT and VERIFIED (local only, NOT uploaded)
- File: `outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_n729_gmtsm21_cal364_s0/submission_…_allcells.parquet`.
- Recipe: `scripts/idxfit_v13sutr_submit_queue.sh`, 8 phases, all OK at render-chunk 11 with `--gpu-gb 12`, `--prq-lam 0.3`.
  Ocean comes from idxfit itself.
- Verification:
  - 4,755,456 rows; row_id = 0…N−1 in order; same columns as v13; all values finite.
  - TXx 245.69–326.00 K and TNn 199.87–301.10 K, so both are in Kelvin.
- Floor cells in deployment (trained on all 3 SSPs): land phases 116–131 SU / 376–411 TR per phase; ocean phases 382–384 SU /
  1239–1277 TR per phase. Touched per realization: land 3–5 SU / 2–3 TR cell-years per phase; ocean 18–26 SU / 9–13 TR.
- Exact diff vs the v13 all-cells file:
  - SU: 12,921 rows differ, mean +0.000049, max |Δ| 1.03 d.
  - TR: 9,403 rows, mean +0.000019, max 0.52 d.
  - TNn: 9,493 rows, mean +0.000003, max 0.059 K. Raising tasmin raises the annual minimum in TR cells; an expected
    side effect.
  - CSDI: 5 rows, max 0.004.
  - Every other index (TXx, FD, ID, WSDI, GSL, all precipitation) is bit-identical.
- Still needs the user's approval of `_sutrfloor` (it targets index thresholds) before any upload.
- Near-bin extension (inner, Δ vs v12 inner, far 0), s 0.5 / 1 / 1.5 / 2 / 3: 370 +0.00004 / +0.00006 / +0.00007 /
  +0.00007 / +0.00003; 585 +0.00002 / +0.00004 / +0.00004 / +0.00003 / −0.00003. Plateau at 1.5–2, falls at 3 → no
  re-pick, no new held-out screen.
- Next: tdep v4 `--t-vars` (`_tv<codes>`): shape map on one temperature variable only (v3 held-out per-index moves
  are large and cancel: 585 FD +0.0010 / TXx −0.0006 / TNn −0.0004). Inner scan queued (queue_v4): `--t-bins "0.1:1,0"`
  × `--t-vars` tn / tx / tg × 3 folds on v12; reference = all variables at the same setting.
- **v5 inner scan** (R=121, amp 0.9, on v13):

| fold | s=0 (v13) | 0.3 | 1 | pick |
|---|---|---|---|---|
| ssp126 | 0.19794 | 0.19795 | 0.19750 | 0.3 (+0.00001) |
| ssp370 | 0.11834 | 0.11783 | 0.11337 | 0 |
| ssp585 | 0.10026 | 0.10005 | 0.09681 | 0 |

  - Clearly negative at s=1 on every fold (−0.0004 / −0.0050 / −0.0035), with applied late − early |ΔDTR| of
    0.06–0.40 K. As the size check said, the region-level 4-feature DTR response is worse than v13's implied per-cell
    DTR, even on ssp370 where the correction direction looked right.
  - The ssp126 pick (+0.00001 at s=0.3) is noise level. Per the rule it runs at 729 seeds 0–2 on ssp126, paired against
    v13 (`scripts/idxfit_dtraero_seeds_queue.sh`).

## 2026-12-11 ~00:45 — probe #2 v6: `_dtrpen<L>`, the DTR part of the warp's mean response with its own ridge strength
- **What.** `--dtr-pen L` (in `mean_response`, `scripts/run_idxfit.py`). The tasmax / tasmin monthly-mean fit is
  re-parameterized as M = (tx + tn)/2 and D = tx − tn. Ridge is linear, so M keeps exactly v13's fit (pen 10, with the
  poolshr prior); D is refitted with its non-Ghat penalties set to L. Ghat stays unpenalized.
  - Under poolshr, D uses the same shrink toward the shared model's DTR (prior_tx − prior_tn).
- **Size / direction check** (CPU, `probes/dtr6_size_g.py`: per-cell × month ridge on hist 1950–2014 + training SSPs,
  Ghat unpenalized; late − early regional ΔDTR; base L = 10 = v13's pen):

| L | ssp126: |v6 − v13| / corr(truth − v13, v6 − v13) | ssp370 | ssp585 |
|---|---|---|---|
| 3 | 0.025 K / −0.37 | 0.011 K / −0.39 | 0.029 K / −0.20 |
| 30 | 0.017 K / +0.50 | 0.010 K / +0.49 | 0.032 K / +0.17 |
| 100 | 0.030 K / +0.54 | 0.018 K / +0.47 | 0.057 K / +0.16 |
| 300 | 0.039 K / +0.57 | 0.022 K / +0.45 | 0.067 K / +0.16 |

  - More DTR shrinkage moves v13's DTR the right way on all three folds; less shrinkage moves it the wrong way. This is
    the opposite of the "give DTR more freedom" hypothesis.
  - The overall pattern correlation with the truth changes little (ssp370 0.862 → 0.877 at L=100).
  - The size check (with all features penalized) gave the same sign: +0.30 / +0.34 / +0.31 at L=30.
  - It lines up better than v13 on all folds, so the inner scan is queued behind the v5 seeds
    (`scripts/idxfit_dtrpen_inner_queue.sh`, L ∈ {30, 100, 300}).
- **v5 at 729 on ssp126, s=0.3, seeds 0–2** (paired against v13 s0–s2): Δ +0.000008 / +0.000005 / +0.000009
  (mean +0.000007, sd 0.000002). Hard −0.00014, typical −0.00001.
  - Per index: TR +0.0008, CSDI +0.0002, TNn +0.0001 against WSDI −0.0006, SU −0.0003, TXx −0.0001.
  - The same tasmin-gains / tasmax-losses split as in v2/v3 on ssp126. Net ≈0 on the only fold where the inner score
    picked it, and it hurts the hard cohort. ssp370 / ssp585 picked 0.
- v4 `--t-vars` inner (read by coordinator), near s1 Δ vs v12: 126 all +1e-5 / tn 0 / tx +1e-5 / tg 0; 370 all +6e-5 /
  tn +4e-5 / tx +2e-5 / tg 0; 585 all +4e-5 / tn +2e-5 / tx +1e-5 / tg 0. No single variable beats all (tn + tx ≈ all):
  no held-out screen.

### 2026-12-11 02:30 — parked idea #12: separate CH4 / N2O response (`_ghgsep<m>`) on v13

- `--ghg-sep m`: √CH4 and √N2O (global concentrations) appended as the last two feature columns (existing indices
  unchanged); their ridge penalty is m × `--pen` in every feature fit (standardized columns scaled by 1/√m). Probe
  (PROBES_forcing.md): +0.00013 above generic on SSP1-2.6 only, coefficient signs flip between folds.
- Plumbing smoke (ssp126, 300 cells, no prqd): runs end to end; 15 feature columns; GHG |A| ≈ 0.005 per standardized
  unit at m = 1.
- Inner scan queued (queue_ghg): v13 flags (`--gsl-floor --resp poolshr --prq-prior pool`), R 121, s0, baseline +
  m ∈ {1, 10, 100} × 3 folds. Pick m per fold on rendered inner score; held-out 729 s0 vs v13 if the pick is > 0.
- **v6 inner scan** (R=121, amp 0.9, on v13; L = 10 is v13):

| fold | L=10 (v13) | 30 | 100 | 300 | pick |
|---|---|---|---|---|---|
| ssp126 | 0.197939 | 0.197910 | 0.197921 | 0.197897 | 10 (v13) |
| ssp370 | 0.118339 | 0.118231 | 0.118184 | 0.118183 | 10 (v13) |
| ssp585 | 0.100257 | 0.100306 | 0.100200 | 0.100145 | 30 (+0.00005) |

  - The held-out direction check (CPU, full training rows) did not carry over to the inner tasks on ssp126 / ssp370.
    Those fit on hist + one SSP, where the DTR fit has less data and the penalty matters differently.
  - Every L ≠ 10 is within −0.00016…+0.00005 of v13.
  - ssp585's pick is above v13, so per the rule it runs at 729 seeds 0–2 (`scripts/idxfit_dtrpen_seeds_queue.sh`).
- **v6 at 729 on ssp585, L=30, seeds 0–2** (paired against v13 s0–s2): Δ −0.000134 / −0.000083 / −0.000026, mean
  −0.000081 (sd 0.000054). Hard −0.00006, typical −0.00008.
  - Per index (all seeds): FD −0.0006, WSDI −0.0007, SU −0.0004, TXx −0.0004, CSDI −0.0002 against TR +0.0007,
    ID +0.0002, TNn +0.0002.
  - The precipitation indices move by ±0.0001, because the warp-size donor kernel (`kwarp`) depends on A, so the draws
    change too. That is why the spread is larger than for the field-level terms.
  - The inner pick (+0.00005) did not transfer. Across v2–v6, every DTR form splits the same way on the held-out folds:
    tasmin-side indices gain while tasmax-side and FD/WSDI lose. A DTR-only change trades one half against the other,
    and the sum is ≈0 or negative.

## 2026-12-11 — realization-count scaling of v13+sutrfloor (s0), score ≈ a − b/R
- Queue `scripts/idxfit_sutr_rscale_queue.sh`: R = 243 and 2187 next to the existing 729, on ssp126 and ssp370.
  2187 fitted within 8 GB (render-chunk 6); wall time ≈ 37 min per fold at 2187 vs ≈ 24–30 min at 243 / 729 on a
  shared card.

| fold | R=243 | 729 | 2187 | a (R→∞) | b | max resid | fitted 729→2187 | fitted 729→∞ | observed 729→2187 |
|---|---|---|---|---|---|---|---|---|---|
| ssp126 | 0.04733 | 0.04752 | 0.04755 | 0.04759 | 0.062 | 0.000016 | +0.000057 | +0.000085 | +0.00003 |
| ssp370 | 0.18202 | 0.18225 | 0.18226 | 0.18231 | 0.071 | 0.000028 | +0.000065 | +0.000097 | +0.00001 |

- Hard cohort, fitted 729→2187: +0.00010 (126), +0.00002 (370). Typical: +0.00006 / +0.00007.
- The 1/R curve is set almost entirely by the 243 point. The observed 729→2187 steps (+0.00003 / +0.00001) are smaller
  than the fit and within one-seed noise (≈0.00005 per fold), because each R is a different set of draws.
- b ≈ 0.06–0.07 is about 1/10 of mvx's (mvx n100/200/400 implied b ≈ 0.4–0.6). The idxfit ensemble is already close to
  its R→∞ limit at 729, with at most +0.0001 left to ∞ under the fit.
- Below the +0.00010 threshold for 729 → 2187, so no all-cells 2187 build estimate was needed.

## 2026-12-11 05:30–06:55 — error budget of v13+sutrfloor 729 s0, 3 held-out folds (analysis, CPU; scripts in scratchpad `probes/errbudget*.py`, `biascons.py`, `trendsign.py`, `ampsize.py`)
Method: per index × AR6 region, nNSE of successive oracle corrections of the prediction P (truth T, e = P − T per cell):
`pb` = P − mean_t(e) (removes (a) the time-mean bias), `pbt` = pb − lp21(e − ē) (also removes (b) the 21-y low-pass error),
`por` = lp21(T) (a "perfect forced response"). Gains from an oracle include fitting the truth's own noise, so the 6 precipitation
indices (no forced signal, prediction ≈ climatology) serve as the noise reference for each oracle. The guide's noise ceiling
(R²max = 1 − Var ε / Var T, ε = 21-y high-pass of T × 21/20) is also computed per cell.
| fold | current | − bias (oracle) | − bias − low-pass (oracle) | lp21(T) | guide ceiling | excess over noise: bias | excess: low-pass |
|---|---|---|---|---|---|---|---|
| ssp126 | 0.04752 | 0.06331 | 0.08688 | 0.03921 | 0.02188 | +0.0041 | +0.0019 |
| ssp370 | 0.18225 | 0.19597 | 0.22161 | 0.17452 | 0.15525 | +0.0029 | +0.0040 |
| ssp585 | 0.22020 | 0.23557 | 0.26635 | 0.22029 | 0.20137 | +0.0038 | +0.0047 |
- Precip noise reference per index: bias oracle +0.011 to +0.012, low-pass oracle +0.022 to +0.026 (≈ 1/21 of the variance, as
  expected for a 21-y smoother fitted to white noise). The reducible budget is the excess: ≈ 0.006 / 0.007 / 0.008 per fold, an
  UPPER bound (temperature indices have redder internal variability than precipitation, so some of the excess is still noise).
- (c) interannual: the prediction (729-mean) has almost no own interannual content; the truth's interannual part is the noise
  ceiling and not reducible. Current beats both ceiling estimates, mostly through GSL (0.55–0.61 vs ceiling 0.03–0.13: saturated
  / discrete cells where gslfloor is exact and both estimators fail) and TR on ssp126. On the other temperature indices the current is at or
  just below the guide ceiling (ssp370: FD 0.213 vs 0.232, TNn 0.205 vs 0.232, TXx 0.319 vs 0.335, WSDI 0.466 vs 0.481, SU 0.320 vs
  0.318, ID 0.201 vs 0.197).
- Top 10 by loss contribution are all ID cells with nNSE ≈ 0 (each ≈ 1/(15·n_regions)): uninformative. Top by reducible gap
  (por − current; each ≤ 0.0009 of score): ssp126 FD ESAF, ID NEN / NWN / RFE / NEU, TNn ESAF, TR CAU / SAU (bias dominates 6/10);
  ssp370 FD ESAF (0.0009), FD NZ, SU GIC, ID / FD NEU, GIC, NEN, GSL SSA (low-pass dominates 7/10); ssp585 FD GIC, ID RAR, FD NZ,
  ID GIC, WSDI SAU, FD NEN, GSL SSA, ID RFE, FD ENA / EAS (low-pass 7/10). The budget is spread thin, not concentrated.
- Bias is scenario-specific internal variability: the per-cell time-mean bias maps anti-correlate across folds for all 15
  indices (r = −0.0 to −0.7, typically −0.4). A pure-noise model, bias_X = ½(ε_Y + ε_Z) − ε_X (ε = a run's 86-y internal anomaly),
  predicts r = −0.5. Under that model ~2/3 of the bias variance is the held-out run's own anomaly (irreducible) and ~1/3 is the
  training runs' anomalies leaking into the fitted response (reducible). Consistent with `_debias` (12-09) finding nothing shared.
- Low-pass sign check (regional change 2081–2100 minus 2015–2034, truth vs pred): ssp370 under-predicts high-latitude cold-season
  change (FD NEU −26 vs −43 d, ID NEU −19 vs −33, FD GIC −23 vs −32), ssp585 over-predicts it (FD NEN −57 vs −49, ID RAR −61 vs
  −53, FD ENA −32 vs −26); warm-side counts are under-predicted on both high folds (TR CAU +37 / +46 vs +42 / +57, TR SAU +10 / +13 vs
  +11 / +19, WSDI SAU +70 vs +104 at 585).
- Not global amplitude (ANALYSIS ONLY, index-level rescaling of the change, never a submission path): score-optimal c = 1.0 on
  ssp126 and ssp370, 1.05 on ssp585 (+0.0012), where FD / ID want less and SU / TR / TXx / TNn / WSDI want more: a cold / warm split.
- Formulations proposed: (1) `_scnu<L>`: one nuisance intercept per training SSP run in the response fit, dropped at prediction, so the
  leaked third of the bias (and the level part of the low-pass leak) lands in nuisance terms instead of co2 / gaer / aer / gslow;
  (2) remove the leading low-frequency internal modes (EOFs of the hist run's 21-y residual monthly means after the forced fit) from
  the training targets before the response fit, attacking the coherent, time-varying part of the leak (the NEU / GIC sign flip
  between folds looks like this).
- Queued (1): `scripts/idxfit_scnu_inner_queue.sh` (R=121, amp 0.9, L ∈ {0.3, 0.01, 3}, 3 folds, 8.2 GB gate, unit
  `climx-pool-scnu`), compared with the v13 inner run. A pick above 0 gets 729 seeds before it is read.
- #12 inner (rendered, Δ vs v13 inner, R 121; per task in brackets): 126 m1 +0.00001 (+2e-5/−1e-5), m10 −0.00001,
  m100 −0.00001; 370 m1 −0.00002, m10 +0.00003 (+6e-5/−1e-5), m100 −0.00003; 585 m1 +0.00004 (−1e-5/+9e-5),
  m10 −0.00005, m100 −0.00004. Picks m 1 / 10 / 1. m100 (≈ off) already differs from the baseline by −1…−4e-5, so the
  inner noise floor is ≈ ±4e-5 and every pick sits inside it. Held-out 729 s0 vs v13 queued per protocol (queue_ghgho).
- **`_scnu` rendered inner scan** (R=121, amp 0.9, Δ vs the v13 inner run, the two tasks per fold, then their mean):
  | fold | L = 0.01 | L = 0.3 | L = 3 | pick |
  |---|---|---|---|---|
  | ssp126 | −0.00017 / +0.00014 → −0.00001 | −0.00013 / +0.00008 → −0.00002 | −0.00007 / +0.00016 → +0.00004 | 3 |
  | ssp370 | +0.00018 / −0.00002 → +0.00008 | +0.00015 / −0.00007 → +0.00004 | +0.00010 / +0.00003 → +0.00006 | 0.01 |
  | ssp585 | +0.00012 / −0.00010 → +0.00001 | +0.00012 / +0.00007 → +0.00009 | +0.00001 / −0.00001 → −0.00000 | 0.3 |
  All picks are above 0 but small (≤ +0.0001, task-to-task sign flips at most L). Per the rule they get 729 seeds:
  `scripts/idxfit_scnu_seeds_queue.sh` (seeds 0–2, each fold at its pick, paired against v13 s0–s2), unit `climx-pool-scnuseeds`.
- **#12 held-out 729 s0 vs v13** (m 1 / 10 / 1): 126 0.04754 (+0.00005), 370 0.18221 (+0.00001), 585 0.22022 (+0.00004);
  **mean +0.00003**, no fold negative. Hard +0.0000 / +0.0001 / +0.0002; typical +0.0001 / +0.0000 / +0.0000. Train
  ≈ unchanged. Per index 126: SU +0.0002, WSDI +0.0002; 585: FD +0.0003, ID +0.0003, TXx +0.0002. Below the +0.00010 bar.
  Not a strictly paired comparison: the extra columns change the warp distances and so the donor draws (precip indices
  move ±0.0001 on 585). Seed sd of the 3-fold mean at 729 is ≈ 0.00003 (v12/prqpool seeds), so this is ≈ 1 sd. Seeds
  1–2 queued (queue_ghgseeds) to resolve the sign, paired against v13 s1/s2.
- **#12 seeds 0–2 at 729, paired vs v13 s0–s2** (m 1 / 10 / 1), Δ per fold 126 / 370 / 585 = mean:
  s0 +0.00005 / +0.00001 / +0.00004 = +0.00003; s1 +0.00004 / +0.00004 / +0.00007 = +0.00005;
  s2 +0.00007 / −0.00004 / +0.00006 = +0.00003. 3-seed paired Δ **+0.00004** (sd over seeds 0.00001, se 0.000006,
  t ≈ 6.6 on 2 df). Per fold +0.00005 / +0.00000 / +0.00006; hard on 585 +0.0002…+0.0003 every seed. Consistent sign on
  126 and 585 (6/6), SSP3-7.0 flat. Below the +0.00010 bar; size comparable to `_prqpool` (+0.00006). Stacking is the
  coordinator's / user's call.

### 2026-12-11 11:30 — deployment pre-build: v13 + `_sutrfloor` + `_ghgsep<m>` at n=2187 (NOT for upload)

- `--inner-loo` (new): deployment inner tasks on fold ssp245 — fit hist + two SSPs, predict the third (3 tasks).
- scripts/idxfit_v13sutrghg_submit_queue.sh (scope climx-tdep-v13ghg, 60/70 GB; `--gpu-gb 12`, 12.2 GB gate, one job
  at a time, after the pool agent's scnu / lfeof queues): deployment inner scan m ∈ {off, 1, 10, 100} at R 121 →
  pick → 4 land + 4 ocean phases at n=2187 s0 `--prq-lam 0.3` → idxfit_submit.py --ocean --compare against the
  v13+sutrfloor n729 all-cells file (taken to be the uploaded ref 59679183). Log outputs/idxfit/logs/v13ghg_queue.log.
- **`_scnu` held-out, 729 realizations, paired vs v13 s0 / s1 / s2** (each fold at its inner pick):
  | fold (L) | s0 | s1 | s2 | mean ± sd |
  |---|---|---|---|---|
  | ssp126 (3) | 0.04744 (−0.00005) | 0.04752 (−0.00006) | 0.04753 (−0.00002) | −0.00004 ± 0.00002 |
  | ssp370 (0.01) | 0.18216 (−0.00004) | 0.18212 (−0.00006) | 0.18219 (−0.00000) | −0.00003 ± 0.00003 |
  | ssp585 (0.3) | 0.22016 (−0.00003) | 0.22020 (+0.00010) | 0.22008 (−0.00002) | +0.00002 ± 0.00007 |
  Hard cohort −0.0000 to −0.0002, typical ±0.0001. Largest per-index moves ≤ 0.0006 (CSDI / FD down, WSDI / TR up on ssp585).
  Reading: flat to slightly negative (−0.00004 / −0.00003 on the interpolation folds, 3/3 seeds below v13 on both), at the noise
  floor. The constant-per-run nuisance does not capture the leak the budget sees; the time-varying part (formulation 2) is next.
  v13 stays. Not dead: parked behind `_lfeof`.
- **Formulation 2 built:** `--lf-eof k` (`lf_eof_clean` in scripts/run_idxfit.py, README row `_lfeof<k>`). Synthetic smoke: a planted
  slow mode's amplitude in the targets 154 → 72, shapes / dtype kept, default path unchanged. Inner scan
  `scripts/idxfit_lfeof_inner_queue.sh` (k ∈ {2, 5, 10}, R=121, amp 0.9, unit `climx-pool-lfeof`), started behind the seeds.
- `_scnu` per index (seed-mean Δ vs v13): ssp126 SU −0.00019, FD / WSDI −0.00010, ID −0.00009; ssp370 CSDI −0.00035, ID −0.00016
  (TNn +0.00011, TR +0.00009); ssp585 FD −0.00040, CSDI −0.00024, ID −0.00016 (WSDI +0.00042, TR +0.00035). The losses are on the
  cold side (FD / ID / CSDI) and the gains on the warm side (WSDI / TR): the same cold / warm split as the probe #2 DTR arms.
  Parked by the coordinator (not dead).
- **`_lfeof` rendered inner scan** (R=121, amp 0.9, Δ vs v13 inner, two tasks → mean). Log: k=5 modes explain 0.889 of the hist
  low-pass residual variance and remove 0.33 K rms per variable from the targets.
  | fold | k = 2 | k = 5 | k = 10 |
  |---|---|---|---|
  | ssp126 | −0.00050 / +0.00006 → −0.00022 | −0.00033 / −0.00003 → −0.00018 | −0.00026 / −0.00006 → −0.00016 |
  | ssp370 | −0.00013 / −0.00080 → −0.00047 | −0.00029 / −0.00082 → −0.00055 | −0.00046 / −0.00087 → −0.00066 |
  | ssp585 | −0.00067 / −0.00074 → −0.00070 | −0.00082 / −0.00105 → −0.00094 | −0.00096 / −0.00109 → −0.00103 |
  All picks = 0 (v13); no 729 runs. Worse with more modes on the high folds, so the cleaning removes signal: the hist run's
  low-pass residual is dominated by slow FORCED misfit (aerosol era), not internal variability, and its patterns are then
  subtracted from the SSP runs too. Next version (v2): modes from the SSP runs' residuals only, residual made orthogonal to the
  forcing features within each run, and a partial strength s ∈ {0.25, 0.5} instead of full removal.
- **Built (coordinator go, 11:40):** lfeof v2 `_lfeofs<k>x<s>` (`--lf-eof-src ssp --lf-eof-s s`: modes from the SSP runs' residual,
  orthogonal to Ghat within each run, partial removal) and `_scnuw<L>` (`--scen-nu-warm`: the scnu response only in each cell's 6
  warmest training-mean months, v13 elsewhere; chosen over an upper-quantile form because the response is a monthly-mean
  coefficient table, so a month mask is exact and needs no warp change; it targets TR / WSDI / TNn and leaves FD / ID / CSDI on v13).
  Synthetic smoke: v2 removes 0.25 K rms at s=0.5; scnuw equals scnu in the warm months and v13 in the cold months exactly.
  Inner queue `scripts/idxfit_lfeofs_scnuw_inner_queue.sh` (unit `climx-pool-lfeofs`, one job at a time, 8.2 GB gate):
  (k, s) ∈ {(3, 0.25), (3, 0.5), (1, 0.5)}, then L ∈ {0.3, 0.01, 3}; 18 jobs.
- **Inner results (R=121, amp 0.9, Δ vs v13 inner, two tasks → mean; seed-free per-index extremes in brackets):**
  | fold | `_lfeofs3x0.25` | `_lfeofs3x0.5` | `_lfeofs1x0.5` | `_scnuw0.01` | `_scnuw0.3` | `_scnuw3` |
  |---|---|---|---|---|---|---|
  | ssp126 | −0.00006 | −0.00017 | −0.00014 | +0.00001 | +0.00004 | **+0.00006** |
  | ssp370 | +0.00009 | **+0.00015** | +0.00001 | +0.00001 | −0.00001 | **+0.00002** |
  | ssp585 | +0.00004 | −0.00004 | **+0.00011** | −0.00002 | −0.00006 | **+0.00005** |
  lfeof v2 turns v1's −0.0005 to −0.0010 into ≈ 0 to +0.00015 (the Ghat-orthogonal SSP source fixed the signal stripping);
  ssp126 picks v13 (ID −0.0004 to −0.0005 in every config). `_scnuw` picks L = 3 on all three folds; both scnuw tasks are positive on 2 of 3 folds.
  Gains: v2 TR / WSDI / FD up to +0.0009 on the high folds; scnuw no index beyond ±0.0006.
  Held-out 729 s0 queued (`scripts/idxfit_lfeofs_scnuw_heldout_queue.sh`, unit `climx-pool-lfeofsho`, behind climx-tdep-v13ghg3):
  `_lfeofs3x0.5` ssp370, `_lfeofs1x0.5` ssp585, `_scnuw3` all 3 folds.
- **Held-out 729 s0, paired vs v13 s0** (lfeofs first attempt OOMed at the 8 GB cap in `lf_eof_clean`; fixed by block-wise float32
  subtraction, identical output on the smoke; reran OK at 8 GB):
  | run | fold | score | Δ | hard | typical | worst / best indices |
  |---|---|---|---|---|---|---|
  | `_lfeofs3x0.5` | ssp370 | 0.18212 | −0.00008 | −0.0002 | −0.0000 | CSDI −0.0006, FD −0.0003 / WSDI +0.0002 |
  | `_lfeofs1x0.5` | ssp585 | 0.21997 | −0.00021 | −0.0001 | −0.0002 | WSDI −0.0011, TXx −0.0008 / ID +0.0003, FD +0.0002 |
  | `_scnuw3` | ssp126 | 0.04749 | −0.00001 | −0.0000 | −0.0000 | SU −0.0002 / FD +0.0001 |
  | `_scnuw3` | ssp370 | 0.18217 | −0.00003 | −0.0001 | −0.0000 | ID −0.0002, CSDI −0.0002 |
  | `_scnuw3` | ssp585 | 0.22020 | +0.00002 | +0.0001 | +0.0000 | CSDI −0.0002 / WSDI +0.0002, TR +0.0002 |
  Reading: none beats v13. scnuw3 sits inside the one-seed noise (≈ 0.00005), mean −0.00001; the warm-month mask removed scnu's
  cold-side losses but its warm-side gains did not survive either. lfeof v2's inner gains (+0.00015 / +0.00011) reversed on held-out
  (−0.00008 / −0.00021), and the index sign flipped too (inner TR / WSDI up, held-out WSDI / TXx down on ssp585): the inner tasks
  again fail to predict held-out for these sub-0.0002 arms. The final fit sees 2 SSP runs (inner: 1), so the modes differ
  (k=1 explains 0.25–0.50 of the source low-pass variance across the calls). Parked (not dead); v13 stays.
- Deployment inner (ssp245 `--inner-loo`, R 121; tasks 126 / 370 / 585): off 0.04527 / 0.18133 / 0.21849 = 0.14836;
  m1 0.04536 / 0.18135 / 0.21865 = 0.14845 (+0.00009); m10 +0.00001; m100 −0.00000 → **m = 1**. (`score_land` on the
  deployment fold now scores against the full-grid truth files; `--mode inner --inner-loo` allowed on ssp245.)
- **File assembled, NOT uploaded**: outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_ghgsep1_n2187_gmtsm21_cal364_s0/submission_<name>_allcells.parquet
  (324 MB). 4 755 456 × 16, row_id 0…N−1 in order, all finite; TXx 245.7–326.0 K, TNn 199.9–301.1 K; all 8 phases at
  render chunk 11 (no OOM). vs uploaded v13+sutrfloor n729 (ref 59679183, LB 0.10252), land: corr 1.0000 on every
  index (CSDI 0.9998); mean |diff| TXx 0.012 K, TNn 0.017 K, SU 0.041 d, TR 0.037, FD 0.044, ID 0.045, WSDI 0.213,
  CSDI 0.022, GSL 0.064, Rx5day 0.180 mm, CDD 0.152, CWD 0.033, R95p 0.747 mm, R10mm 0.038, SDII 0.006; land means
  equal to ≤ 0.012 (WSDI 65.704 vs 65.692). Differences mix ghgsep with 2187 vs 729 realizations.

## 2026-12-11 16:30–19:40 — selector test: inner-T vs the current inner tasks (`--inner-t 2070`, `scripts/idxfit_innert_selector_queue.sh`)
Why: small arms keep failing to transfer from the inner tasks to held-out. Coordinator's design, inner-T: one fit on hist +
BOTH training SSPs truncated at Y=2070, validated on 2071–2100 of each (rendered score, R=121, amp 0.9), so training size and
forcing extrapolation resemble the held-out task. Leak guards: the Ghat emulator's 21-y smoothed GMT target is recomputed from
the series truncated at Y (later rows NaN; SSP rows masked via `RT.SSP_FIT_END`); every fit / bank row selection is cut in
`Ctx.use_mask`; the per-segment pr-quantile stack is sliced the same way; gsl / sutr floors test years ≤ Y only; `--epochs`
raises. Residual (by design): feature standardization uses all years (forcing + truncated Ghat, no target information); the
validation SSP's own years ≤ Y are in the bank / fit, so its slow internal anomaly at Y carries into Y+1… (a 10-y gap would
remove it). First run v13 ssp370 fold: 0.0111 / 0.0151 (30-y windows hold little trend variance, so scores are small).
Test: Δ vs v13 on the same fold for 25 v13-stack arm × fold pairs with held-out 729 results (seed mean where 3 seeds exist):
| fold | arm | held-out | current inner | inner-T |
|---|---|---|---|---|
| ssp126 | sutrfloor | +0.00003 | +0.00005 | +0.00000 |
| ssp370 | sutrfloor | +0.00004 | +0.00008 | +0.00000 |
| ssp585 | sutrfloor | +0.00001 | +0.00005 | +0.00000 |
| ssp126 | prqlam1 | +0.00000 | +0.00005 | +0.00002 |
| ssp370 | prqlam1 | +0.00000 | −0.00000 | +0.00002 |
| ssp585 | prqlam1 | +0.00003 | +0.00024 | +0.00000 |
| ssp370 | prqlam3 | −0.00004 | +0.00003 | −0.00012 |
| ssp370 | ghgsep10 | +0.00000 | +0.00003 | −0.00001 |
| ssp126 | ghgsep1 | +0.00005 | +0.00001 | +0.00014 |
| ssp585 | ghgsep1 | +0.00006 | +0.00004 | +0.00016 |
| ssp370 | lfeofs3x0.5 | −0.00008 | +0.00015 | −0.00017 |
| ssp585 | lfeofs1x0.5 | −0.00021 | +0.00011 | +0.00007 |
| ssp370 | scnu0.01 | −0.00003 | +0.00008 | −0.00008 |
| ssp585 | scnu0.3 | +0.00002 | +0.00009 | +0.00002 |
| ssp126 | scnu3 | −0.00004 | +0.00004 | +0.00015 |
| ssp126 | scnuw3 | −0.00001 | +0.00006 | +0.00022 |
| ssp370 | scnuw3 | −0.00003 | +0.00002 | +0.00004 |
| ssp585 | scnuw3 | +0.00002 | +0.00005 | +0.00004 |
| ssp126 | dtraero0.3 | +0.00001 | +0.00001 | +0.00030 |
| ssp585 | dtraerr0.3 | +0.00006 | +0.00001 | +0.00024 |
| ssp126 | dtraerr1 | −0.00038 | +0.00002 | +0.00050 |
| ssp585 | dtraerw0.3 | −0.00002 | +0.00003 | +0.00001 |
| ssp126 | dtraerx1 | −0.00014 | +0.00001 | +0.00019 |
| ssp585 | dtraerx1 | +0.00009 | +0.00001 | +0.00048 |
| ssp585 | dtrpen30 | −0.00008 | +0.00005 | +0.00006 |
- Current inner: Spearman −0.12 (p 0.56), Pearson −0.01, sign agreement 0.52. inner-T: Spearman +0.08 (p 0.71), Pearson −0.24,
  sign agreement 0.64. Held-out reliability ≈ 0.82 (Δ variance 9.5e-9 vs paired seed noise ≈ (0.00005)²/n), so a working
  selector could reach |r| ≈ 0.9: the failure is the selectors', not held-out noise.
- Neither selector ranks these arms. The current inner is optimistic for almost every arm (24 / 25 ≥ 0, mean +0.00005).
  inner-T gets the prq-λ = 3 and lfeofs3 / scnu0.01 losses on ssp370 right, but rates the DTR-aerosol arms +0.0002 to
  +0.0005 where held-out is ≤ +0.00009 (dtraerr1 −0.00038 on ssp126): validating late-century years of the high-forcing
  SSPs, where aerosol is low and the DTR terms are near their training range, it rewards what the held-out low-forcing /
  extrapolation folds punish.
- Reading: for knobs worth ≤ 0.0002, neither training-only selector is informative; held-out 3-fold seeds remain the only
  usable signal at this effect size. inner-T is parked (not dead); the next variant to try is a 10-y gap (fit ≤ 2060,
  validate 2071–2100) to remove the carried-over internal anomaly, restricted to the non-DTR arms.
- **inner-T with a 10-y gap** (`--inner-t 2060 --inner-t-gap 10`: fit ≤ 2060, score 2071–2100; `scripts/idxfit_innertg_selector_queue.sh`,
  `outputs/idxfit/inner_t2060g10/`; restarted 19:50 as one lane with load gate < 22 because of the user's argen job), on the 18
  non-DTR pairs. Gap-T Δ: sutrfloor +0.00000 / +0.00001 / +0.00000; prqlam1 +0.00038 (126) / +0.00002 / −0.00007; prqlam3 370
  −0.00011; ghgsep10 370 −0.00003; ghgsep1 126 +0.00027, 585 +0.00020; lfeofs3x0.5 370 −0.00032; lfeofs1x0.5 585 +0.00040; scnu0.01
  370 +0.00011; scnu0.3 585 +0.00004; scnu3 126 −0.00008; scnuw3 −0.00005 / −0.00002 / −0.00009.
  | selector (same 18 pairs) | Spearman | p | Pearson | sign agreement |
  |---|---|---|---|---|
  | current inner | −0.16 | 0.52 | −0.23 | 0.56 |
  | inner-T 2070, no gap | +0.17 | 0.50 | +0.19 | 0.72 |
  | inner-T 2060, gap 10 | +0.25 | 0.33 | −0.14 | 0.72 |
  Noise-only references: a selector with no information gives Spearman 0 ± 0.24 (1 sd, n = 18) and sign agreement 0.50 ± 0.12;
  held-out reliability on these 18 pairs is 0.55 (Δ variance 3.7e-9 vs paired seed noise 1.7e-9), so the attainable |r| is ≈ 0.74.
  Reading: both inner-T variants beat the current inner (sign agreement 0.72 vs 0.56, ≈ +1.8 sd over chance for inner-T), but no
  correlation is significant; the gap version's Pearson is pulled negative by one pair (lfeofs1x0.5 ssp585: +0.00040 vs held-out
  −0.00021). inner-T is directionally better than the current inner at the sign level, not a usable ranker at ≤ 0.0002.
- inner-T parked by the coordinator (pooled-window variant not run). Lane on standby; no idxfit jobs queued.
- 10:11 LB 59741255 v13+sutrfloor+ghgsep1 n2187 allcells = 0.10256 (prev best 0.10252, +0.00004). NEW LB BEST.

## 2026-12-12 — time axes: shared timing and within-run memory (analysis; details and tables in `experiments/idxfit/TIME_AXES.md`)
- Shared timing (solar / common mode): not detected. Gate #0 r ≤ +0.01 after 2017. SSP common-mode 11-y amplitude 0.006 K.
  Oracle ceiling ≈ 0 (−0.0002 to +0.0001).
- Truth memory (forced fit + 21-y high-pass, AR6 regional): tas lag 1 season r ≈ 0.50–0.57; lag 1 year 0.25–0.34
  (SSPs 0.11–0.33); pr seasonal 0.12–0.18, no yearly memory. No robust forcing dependence inside the SSPs.
- Season-shuffle ceiling (quarters from independent ±5 y years, minus a whole-year control): −0.00073 / −0.00095 / −0.00080
  per fold. That cost comes from TXx, TNn, CDD, CWD and Rx5day.
- idxfit keeps within-year memory (whole donor years), so it has nothing to gain. seqgen blk3sd loses up to ≈ 0.0008 / fold:
  handed to the seqgen lane.
- 10:17 U-3 elevation (ruling 766102): ETOPO 2022 60" surface DEM downloaded to data/external/elevation (PROVENANCE.md, sha256 74bbc5c2…), regridded to 192x288 + stride-4 (scripts/elev_regrid.py: cell mean, sub-grid std, range, frac>1000/2000 m). Gate #0 vs v13 held-out error (experiments/research/elev_gate*.py, json), controls = AR6-region shuffle + lon roll (30 draws each): cell-mean nNSE loss dR2 over position+statics 0.0070/0.0014/0.0021 vs control max 0.011/0.010/0.012 → FAIL 3/3. Loss maps of FD/ID/TR pass 3/3 (dR2 0.015–0.057 vs ctrl max ≤0.015), SU 2/3, but signed bias/trend only sporadic. Score-unit in-fold ORACLE (elevation-shaped bias+trend fix fitted on the held-out fold itself, upper bound): +0.00039/+0.00021/+0.00057 (with near-threshold interaction +0.00052/+0.00033/+0.00076) vs controls up to +0.00051/+0.00022/+0.00035 (+0.00070/+0.00037/+0.00078) → beats every control on 1/3 folds.
- 10:17 U-3 elevation vs resppool (experiments/research/elev_respgate.py; v13 poolshr response rebuilt exactly, |ΔA|/|A| = 0.0000): the per-cell-vs-shared-net disagreement is not elevation-shaped beyond controls (d_cp dR2 0.0054/0.0042/0.0080 vs lon-roll max 0.0116/0.0111/0.0165, FAIL 3/3), nor where pooling helps/hurts (gain FAIL 3/3); held-out response RMSE is larger over rough terrain (corr +0.18…+0.26, dR2 PASS on 370/585) and the signed response bias passes on 370 only. Gate not passed (≥2/3 needed) → _elev arm NOT implemented; no run queued. Next formulation if revisited: elevation as a covariate of the threshold-crossing (FD/ID/TR) day-count shape, not of the mean response.
- 10:24 G-01 Green's-function forced-response engine (src/climx/greens.py, scripts/grf_gate.py; CPU gate, no render). Target = held-out 21-y smoothed monthly means 2015-2100; RMSE K over land cells (region-equal cos-lat), tas monthly. v13 forced trajectory (clim level from bank + A.phi_t(amp); within 0.13-0.17 K of v9's measured n243 ensemble mean, MC noise) 0.4211/0.4221/0.4875 (126/370/585). v1 per-cell agent x tau ridge, inner-selected: 0.5282/0.4295/0.5187 (frac v13 MSE removed -0.57/-0.04/-0.13; tasmax/tasmin same sign) → GATE FAIL 0/3. Held-out-best config of v1 (analysis) still ≥ v13 on all folds (0.4368/0.4235/0.4888). v2 (agent shapes from land mean, per-cell loadings) 0.4996/0.4295/0.5394; v3/v3b (GRF fitted to GMT, per-cell loadings) v3b 0.4476/0.4227/0.5124, tasmin 370 the only win (+0.011). Controls: Ghat-only per-cell OLS 0.4293/0.4321/0.4834; in-sample floor (held-out run in fit, analysis) v1 0.350/0.354/0.374.
- 10:24 G-01 diagnosis: (a) every direct-forcing fit overshoots SSP1-2.6 warming (+0.3..+0.5 K land mean after 2040) — GHG/SO2 and slow-tau weights are not identified from hist + 370 + 585, and the inner tasks (370<->585) cannot see a forcing reversal; even ridge 1e-3 on the tau-1000 column moves 126 GMT RMSE 0.064 → 0.117; (b) per-agent spatial patterns lose to one pattern on all folds (extra per-cell variance, losses spread over 39-41/46 regions, worst RAR/EEU/EAS/SAS/WSB/ESB); regional SO2 EOFs / BC / OM explode out of sample (RMSE up to 2.8 K). Positive: GRF GMT with halocarbon forcing fits 370/585 GMT better than Ghat (0.044/0.066 vs 0.069/0.120 K), worse on 126 (0.088 vs 0.068).
- 10:24 G-01 v4 (analysis): v13 feature ridge (pen10, no poolshr) with Ghat swapped for the GRF GMT, amp 1: tas 0.4385/0.4213/0.4805 vs v13 0.4211/0.4221/0.4875 (2/3 folds, tasmax/tasmin same pattern) but loses on the 3-fold MSE mean and on 126 at every amp 0.7-1.0 (best 0.4258); like-for-like vs Ghat in the same ridge: +0.009/-0.010/-0.004. Not rendered (screen fold 126 is the losing one). Next formulation: v13 + GRF-GMT with its own ampmsb (`_grfg`), only if the user wants a GMT-emulator arm (perfect-GMT oracle +0.0039 caps it).

## 2026-12-13 — N-02 / N-03: training-run IV leak arms (B-01 `_gnu`, B-06 `_rbw`, C-31 `_dynadj`)
New run-name codes (scripts/run_idxfit.py, all act on the monthly-mean temperature response fit only, training rows only):
- `_gnu<L>`: nuisance column = the row's own training run's realized annual GMT (full-res, `data/full_cache/gmt_full.npz`)
  minus its forced fit α + β·Ĝ (affine over the fold's training rows), standardized, ridge L, per-cell coefficient,
  set to 0 at prediction (`--gmt-nu L`). `_gnus<W>x<L>`: the same nuisance W-y smoothed within each run (`--gmt-nu-sm W`).
- `_rbw<s>`: response-fit rows weighted n_run^-s (s = 1: hist, 165 rows, gets the same total weight as each 86-row SSP;
  `--run-bal s`). Weighted ridge / weighted poolshr sufficient statistics (`ridge_per_cell(w=)`, `suff_stats(w=)`).
- `_dynadj<k>[x<s>]`: dynamical adjustment. psl of the training runs (monthly means, `scripts/psl_monthly_convert.py` →
  `data/full_cache/psl_monthly_*.npy`, 4×4 coarsened to 48×72 in the fit); psl forced-fit residual → k seasonal EOFs →
  per var × month × cell regression of the first-pass temperature residual on that month's PCs; s × the circulation part is
  removed from the targets before the response fit (`--dynadj k --dynadj-s s`). psl is never used at prediction.
Gate #0 (`scripts/idxfit_ivgate.py`, outputs/idxfit/ivgate_{a,b}/gate_<fold>.json): field level, v13's error map
e = 21-y smoothed held-out truth − linear stand-in for v13's ensemble mean (kernel-anchored mean response, v13's poolshr
cfg and amp per fold; rms 0.43 K on 126) regressed on the variant-induced change D over (t, var, month, cell), region-equal
cos-lat weights. Controls: nuisance / psl shifted 40 y within each run, and taken from another run (training SSPs swapped,
hist reversed); for `_rbw` the same weights permuted over rows and n_run^+s. Pass = slope > 0 and above both controls.
| arm | 126 slope (shift / other) | 370 | 585 | pass | field dMSE % 126/370/585 | rms D (K) |
|---|---|---|---|---|---|---|
| gnu0.01 | +3.2 (−7.1 / −6.7) | +12.2 (−2.2 / +0.3) | +2.6 (−9.6 / −34.5) | 3/3 | +0.12 / +0.08 / +0.00 | 0.006 / 0.002 / 0.001 |
| gnus21x0.01 | +4.5 (−5.9 / −8.1) | −18.0 | −44.5 | 1/3 | +0.25 / −0.02 / −0.04 | 0.008 / 0.001 / 0.001 |
| rbw1 | −3.6 (perm +1.0 / rev +3.3) | +2.0 (+0.7 / −1.2) | +0.08 (−0.9 / +0.5) | 1/3 | −0.62 / +0.63 / −0.14 | 0.012 / 0.019 / 0.020 |
| dynadj3 | −0.12 (−0.6 / −12.0) | +1.37 (+7.6 / +1.5) | −1.28 (−4.1 / −5.1) | 0/3 | −0.10 / +0.23 / −0.49 | 0.012 / 0.015 / 0.018 |
- Overlap: the gnus21 nuisance correlates −0.95 / −0.82 / (585 n/a, raw +0.14) with the `_lfeofs` k=1 PC → it is lfeofs1 again;
  raw gnu only −0.35 / −0.31 / +0.14.
- C-31 R² gate: training-run forced-fit residual on 3 seasonal psl PCs, annual 0.14 (tas/tx/tn 0.141–0.147) vs 10-y
  block-shuffled 0.008–0.009; 21-y low-pass 0.11 vs 0.009, all folds → circulation explains a real share of the residual,
  but removing it moves the forced fit away from the held-out truth on 126 and 585.
- `_rbw`: on 126 the reversed weights (more hist) help (slope +3.3), on 370 run balance helps → fold-dependent, no single s.
- Caveat: D is 0.001–0.02 K rms against a 0.43 K error, so slopes are noisy when D is tiny (the controls' D is often smaller
  still); the dMSE column is the scale-aware companion. Only `_gnu` goes on to rendered inner tasks.
- `_dynadj` k = 1 / 5 gates (outputs/idxfit/ivgate_c): slope 126 −3.19 / −1.09, 370 +1.70 / +1.36 (below a control in both),
  585 −2.03 / −0.85; dMSE % 126 −0.26 / −0.30, 370 +0.18 / +0.39, 585 −0.38 / −0.56 → 0/3 at every k. Same fold pattern as
  `_rbw` (helps only the 370 fold, whose training pair is 126 + 585).
- `_gnu<L>` rendered inner (outputs/idxfit/inner_prq, 121 real., amp 0.9; Δ = sum of the two inner tasks vs v13's `_prqpool0.3`
  inner run): L 0.01 / 0.3 / 3 → 126 +25.9 / +25.8 / +13.3e-5; 370 −13.0 / −15.3 / +7.4e-5; 585 −5.4 / −6.0 / +9.1e-5.
  Picks: 126 0.01 ≈ 0.3 (tie), 370 3, 585 3; L 3 is positive on all three folds.
- held-out @729 s0 `_gnu0.3` ssp126 **0.047391** vs v13 0.04749 (**−0.00010**; hard −0.00001, typical −0.00008; inner had +0.00026,
  reversed like `_lfeofs`). Per index ×1e4: SU −9.7, CSDI −3.4, ID −3.1, TXx −2.7, WSDI +1.4, TR +1.0. The column also moves
  the msb amplitude 0.780 → 0.813 and the poolshr pick s0.3 → s0.1. Within the 0.002 screen → `_gnu3` (inner-positive on all
  folds) queued @729 s0 on 370, 585, 126 (scripts/idxfit_ivleak_heldout_queue.sh, scope climx-ivleak-ho2).
- held-out @729 s0 `_gnu3` vs v13 s0: ssp126 0.047493 (−0.000002), ssp370 0.182202 (−0.000002), ssp585 0.220038 (**−0.00014**;
  SU −5.1, TR −5.0, TXx −4.1, WSDI −7.2, CSDI −2.1, ID +2.6 ×1e4; hard −0.00007). 3-fold mean Δ −0.000049 (seed sd of the 3-fold
  mean ≈ 0.00003). `_gnu0.3` ssp126 −0.00010. Inner picks (all positive, up to +0.00026) reversed or vanished on held-out again.
- Reading: the realized-GMT nuisance is the cleanest of the response-fit leak formulations (passes Gate #0 3/3 with negative
  controls) but its induced change is ≤ 0.006 K rms and it does not reach the score; together with `_scnu`, `_scnuw`, `_lfeof`,
  `_lfeofs`, `_rbw` and `_dynadj`, the response-fit channel of the training-run IV leak has not produced a gain at 1e-4.
  Parked (not dead). The leak budget may sit in the other channel: the donor years themselves (bank-year IV enters every
  realization at h = 1 K, where few runs supply the warm end) — not touched by any of these arms.
- 12:05 G-01 `_grfg` (run_idxfit --ghat-grf: Ghat → Green's-function GMT incl. halocarbons, ampmsb re-derived on inner tasks) 729 s0 ssp126 = 0.04658 vs v13 0.04749 (−0.00091; hard −0.0012, typ −0.0006). Amp 0.854 (v13 0.780) and GMT +0.077 K late → SSP1-2.6 over-warmed: TR −0.0069, WSDI −0.0028, TNn −0.0024, SU −0.0023, FD −0.0014; ID/GSL +0.0005–0.001, pr ≈ 0. 33/46 regions worse (ESAF, SEAF, EEU, WCA, WSAF, SES; best NEN, CAR). Within the 0.002 screen → ssp370/ssp585 running (scripts/idxfit_grfg_queue.sh, unit climx-grfg).
- 12:30 G-01 `_grfg` 729 s0 3 folds: 0.04658 / 0.18164 / 0.22203 = 0.15009 vs v13 0.04749 / 0.18220 / 0.22018 = 0.14996 (+0.00013 3f; −0.00091 / −0.00056 / +0.00185; hard −0.0012/−0.0004/−0.0003, typ −0.0006/−0.0006/+0.0020). Gain is SSP5-8.5 only (extrapolation, Ghat +0.12 K late: WSDI +0.011, SU/TR +0.008, TXx +0.006, TNn +0.005 vs FD −0.007, ID −0.003; NEN/NEU/GIC/RAR worse); the two LB-proxy folds (LB ≈ mean(126,370) − 0.010) both lose (−0.00074) → not a submission candidate. 370: WSDI −0.0034, TR −0.0018, TXx −0.0013. Leaderboard refreshed (idxfit_results.py lists it as best 3f — driven by 585). Next: iterate the SSP1-2.6 over-warm (amp 0.854 vs 0.780 + GMT +0.077 K).
- 12:45 _grfg v2 analysis (GMT level, late 2081-2100 err vs gsm, 126 / 370 / 585): v13 −0.003 / −0.080 / −0.311; _grfg +0.076 / −0.128 / −0.197; _grfgA (GRF GMT, amp from v13 rule on original Ghat) +0.062 / −0.132 / −0.195; _grfgS (SO2 boxes fixed to Ghat coef) +0.058 / −0.135 / −0.266 → SO2 is not the cause (GHG/halocarbon part of the GRF GMT is: +0.104 at amp 1 vs Ghat +0.027); amp explains ≈0.014 K. Rendering _grfgA (--ghat-grf --ghat-grf-amp ghat; keeps the 585 gain); expect 126 still below v13.
- 12:45 Donor-IV leak Gate #0 (experiments/research/donor_iv_gate.py, CPU; outputs/grf/donor_iv_gate.json): v13 ensemble mean ≈ forced F_t + D_t, D = kernel-weighted mean of donor residuals (donor monthly mean − A.phi_b). N_eff distinct donor years median ≈155 (min 149 / 58 / 30 on 126 / 370 / 585; warm end only). Slope of (smooth21 truth − F) on D, tas: 0.61 / 0.35 / 1.01 (tasmax/tasmin same) vs controls (time-shifted −0.25…+0.06, run-swapped −0.20…+0.65 on 126) → D carries signal (local forced-misfit correction), not harmful IV: dropping it changes forced MSE +1.2% / −1.9% / +9.5% (worse on 2/3). Leak-removal fix NOT built. Mean-level kernel width sweep (analysis): MSE of F + D_h, tas, h 1 → 1.5 / 2: 126 0.1752 → 0.1737 / 0.1742, 370 0.1817 → 0.1773 / 0.1768, 585 0.2169 → 0.2248 / 0.2309 → wider mean kernel helps both LB-proxy folds. Built `_mhauto` (run_idxfit --mean-h auto: weather draws keep h=1, month shift = D_H2 − D_1, H2 by inner tasks; CPU approx picks 1.25 / 1.5 / 1.25); queued after _grfgA (scripts/idxfit_mh_queue.sh, unit climx-mh).
- 12:46 G-01 `_grfgA` (Ghat → GRF GMT, ampmsb on the original Ghat: amp 0.780 = v13 exactly) 729 s0 ssp126 = 0.04701 vs v13 0.04749 (−0.00048; _grfg −0.00091) → the amp explains about half of _grfg's 126 loss; the rest is the GRF GMT itself (+0.062 K late): TR −0.0045, WSDI −0.0022, TNn −0.0019, FD −0.0009; ID/GSL/CSDI +0.0004–0.0005; 30/46 regions worse (ESAF, WCA, EEU, SEAF). Within 0.002 → ssp370/585 running.
- 13:10 G-01 `_grfgA` 729 s0 3 folds: 0.04701 / 0.18149 / 0.22207 vs v13 0.04749 / 0.18220 / 0.22018 (−0.00048 / −0.00071 / +0.00189; 3f +0.00023; LB proxy mean(126,370) −0.00060; hard −0.0009/−0.0005/−0.0004, typ −0.0002/−0.0008/+0.0021). 370 loses WSDI −0.0040, TR −0.0022, TXx −0.0017 (ENA, CNA, RAR); 585 gain as _grfg (WSDI +0.011, SU/TR +0.008; FD −0.007, NEN/NEU/GIC). The GRF GMT helps only beyond the bank (585); on the interpolation folds it is worse than Ghat at equal amplitude. Not a submission candidate.
- 13:24 Donor-IV follow-up `_mhauto` (--mean-h auto) 729 s0 ssp126 = 0.04748 vs v13 0.04749 (−0.00002, null; hard +0.0003, typ −0.0000). Inner picks H2 1.25 (mse 0.6419 vs 0.6462 at h1); shift |0.018| K per cell-month. Temp indices ±0.0005 (TR −0.0005, SU/TNn −0.0003, TXx +0.0002); pr indices +0.0005 = draw noise (inner selection shifts the RNG stream before the render). Within 0.002 → ssp370/585 running.
- 13:55 Donor-IV follow-up `_mhauto` 729 s0 3 folds: 0.04748 / 0.18244 / 0.21933 vs v13 (−0.00002 / +0.00023 / −0.00085; 3f −0.00021; LB proxy mean(126,370) +0.00011, one seed). H2 inner 1.25 / 1.5 / 1.25, |shift| 0.018 / 0.033 / 0.025 K. 370 temp gains WSDI +0.0012, FD +0.0010, TXx +0.0007 (as the mean-level sweep predicted); 585 temp losses TR/WSDI −0.0017 plus pr indices −0.0007…−0.0015 that the arm cannot cause (no pr path; render RNG is local) → rerun noise or code drift since v13 (Dec 10). Queued control: plain v13 rerun 585 + 370 into outputs/smoke_runs/idxfit_rerun (scripts/idxfit_v13rerun_queue.sh, unit climx-v13rerun) to get the paired noise floor before reading _mhauto / _grfg deltas.
- 14:15 BUG in `_mhauto` (found via the v13 rerun control: v13 ssp585 rerun = 0.22018189, identical to the saved v13 → renders deterministic, no drift): mean_h_inner runs AFTER the final fit_warp and its inner fit_warp calls overwrote the module global PRQD (precipitation quantile lines), so all 3 held-out _mhauto renders used an inner task's pr fit (hist + one SSP) → the pr-index moves (585 R95p −0.0015, SDII/R10mm −0.0013; 126 +0.0005). Fixed: PRQD/TDEP saved and restored around the inner selection (try/finally). The 13:24/13:55 _mhauto scores are INVALID (moved to outputs/smoke_runs/idxfit_bug_prqd/). v13 ssp370 rerun stopped (PIDs killed, verified). Re-rendering fixed _mhauto 585 → 126 → 370 (scripts/idxfit_mhfix_queue.sh, unit climx-mhfix). _grfg/_grfgA unaffected (no inner fit_warp after the final fit).
- 15:00 `_mhauto` FIXED (PRQD restored; pr-index deltas now exactly 0 on all folds, draws identical to v13 → paired, deterministic) 729 s0: 0.04740 / 0.18249 / 0.21968 vs v13 (−0.00010 / +0.00028 / −0.00050; 3f −0.00011; LB proxy mean(126,370) +0.00009; hard +0.0002/−0.0004/−0.0005, typ −0.0001/+0.0002/−0.0005). H2 1.25 / 1.5 / 1.25. 370 gains FD +0.0010, WSDI +0.0012, TXx +0.0007, ID +0.0006 (NEU, WCE, CNA); 126 small losses TR −0.0005, SU/TNn −0.0003; 585 (extrapolation) loses TR/WSDI −0.0017, SU/TXx −0.0010 — a wider mean kernel blurs the warm-end donors. Inconclusive at the LB-proxy level (+0.00009). Next formulation: apply the wider mean kernel only where the bank brackets the target (gate H2 by the nearest-donor distance, as `_te` does), which should keep 370 and drop the 585 loss.
- 15:05 idxfit _mhgauto (`--mean-hg auto`): _mhauto's wider mean kernel gated by nearest-donor distance (g=1 for d_min<=d0, ramp to 0 at 2d0; (H2,d0) on inner tasks). CPU d_min: held-out 126/370 max 0.063/0.060 (all bracketed), 585 by-20y 0.022/0.039/0.046/0.131/0.593 (late-century extrapolation); inner extrapolation tasks reach 2.6-3.7. Queued scripts/idxfit_mhg_queue.sh: 585 first, 370+126 only if 585 >= 0.21998.
- 15:30 idxfit _mhgauto ssp585 0.21968071 (v13 0.22018189, -0.00050) = bit-identical to _mhauto: the inner tasks picked d0=inf (no gate), H2 1.25. Fold-585 inner tasks contradict the premise: 126->370 gains only when the shift is ON in the extrapolating years (d_min 1-2.6; MSE x1e4 -30 ungated vs +12 gated), 370->126 (bracketed, d_min<0.1) is neutral or hurt. Below the 585 gate (0.21998), so 370/126 were not rendered. CPU per-20y diag (H2 1.25 vs 1, tas+tx+tn MSE x1e4): held-out 585 loss sits in 2055-2100 (+307/+390, d_min 0.18/0.74, N_eff 49/30); but inner extrapolation years with larger d_min gain (126->585 -73/-88), and held-out 370 late gains at a similar widening-displacement (0.32-0.41). Neither d_min nor the kernel-mean displacement change separates hurt from helped years, so no per-year gate on these variables is supported by training-only evidence.
- 15:24 idxfit _mhllauto (`--mean-hll auto`): mean level = local-linear kernel mean (intercept of a p-weighted linear fit of donor residual monthly means on z_b - z_t, z = warp-predicted global-mean annual tas) at width H2 in {1,1.25,1.5,2,3,4} or none (v13), chosen by the _mhauto inner MSE; PRQD/TDEP restored. Queued scripts/idxfit_mhll_queue.sh 585 -> 370 -> 126 (370/126 only if 585 >= 0.21998). _mhgauto 126/370 dropped per coordinator.
- 15:45 idxfit _mhllauto ssp585 0.22018189 = v13 exactly: inner chose 'none' (inner MSE none 0.76455; LL h1/1.25/1.5/2/3/4 1.508/1.036/0.928/0.879/0.865/0.863: unregularized local-linear extrapolates the residual trend and blows up on the 126->370 inner task). CPU approx predicts the same 'none' on fold 370 (126->585 inner +2600e-4) and a near-neutral LL h2 on 126 (held-out +3.6e-4), so the 585 gate passing is vacuous; queue stopped before 370 (PID-killed, verified). CPU held-out analysis (tas+tx+tn level MSE x1e4 vs v13): ridge-LL (slope penalty lam) at lam 0.3-1 gives 370 -116..-124, 126 -37..-40, 585 +16..+89, vs _mhauto-like LC widening 370 -29, 126 -31, 585 +99; but all-task inner selection does not pick it on 370/585 (single-SSP inner banks extrapolate far more than any held-out fold).
- 15:52 idxfit _mhauto s1 confirmation queued (scripts/idxfit_mhauto_s1_queue.sh): ssp370 then ssp126 @729, paired vs existing v13 s1 (126 0.04757644, 370 0.18218203).
- 16:00 idxfit _mhllrauto (`--mean-hllr auto`, ridge-shrunk local-linear mean level; (H2, lam) or none on inner tasks) built and smoke-tested; queued (scripts/idxfit_mhllr_queue.sh) to start after the _mhauto s1 queue, 585 -> 370 -> 126 with the 0.21998 gate. CPU approx of the all-task inner selection: 585 none (best finite-lam +17.9e-4), 370 1.5/1 (held-out level MSE -116e-4 vs _mhauto-like -29), 126 1.5/1 (-37 vs -31). Gated plain LL (_mhll x d_min gate, CPU only): inner picks it on all folds, held-out 126 -39 / 370 -107 / 585 +235 (2035-2074 bins +413/+470): not built.
- 16:22 idxfit _mhauto s1 (paired vs v13 s1): ssp126 -0.00010, ssp370 +0.00029, LB proxy +0.00009 -- identical to s0 (-0.00010/+0.00028/+0.00009); same inner H2 (370 1.5, 126 1.25); per-index pattern repeats (370: FD +12, ID +11, WSDI +13, TXx +7, GSL +5, SU -5 e-4; 126: TR -5, ID -4, SU -3, TNn -3, TXx +2). Seed-to-seed spread of the paired delta <= 0.00001, so the LB-proxy +0.00009 is not draw noise (it is a deterministic mean shift; the 2-fold generalization to ssp245 is the open part). 3-fold s0 still -0.00011 (585 -0.00050).
