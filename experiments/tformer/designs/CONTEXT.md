# Design brief — ClimX emulator (neutral context for independent design agents)

## Task
Kaggle `climx-main-track`. Emulate the climate model NorESM2-MM: given a forcing scenario (greenhouse-gas
concentrations and aerosol emissions per year), produce **daily fields** tas, tasmax, tasmin (K) and pr (mm/day)
for 2015–2100 on the 192×288 grid. The test scenario is **SSP2-4.5** (forcings known, fields unknown). Training:
the historical run 1850–2014 and SSP1-2.6, SSP3-7.0, SSP5-8.5 2015–2100, **one realization each** (all SSPs
branch from the same historical run on 1 Jan 2015).

## Score
The official code computes 15 annual ETCCDI indices per cell from the submitted daily fields: FD, SU, ID, TR, GSL,
TXx, TNn (K), WSDI, CSDI (vs 1961–1990 day-of-year 90th/10th percentiles of the truth's historical run),
Rx5day, CDD, CWD, R95p, SDII, R10mm. Per cell: R² = 1 − MSE_t/Var_t(truth) over the 86 years (cells with
Var < 1e−6 ignored), nNSE = R²/(2 − R²). Cos-lat-weighted mean within each of 46 AR6 land regions, then the mean
over regions, then the mean over the 15 indices. The truth is a single realization, so the best achievable
prediction from forcings alone is the **expected index given the forcing**, E[index(W) | forcing].

## Rules (breaking these can disqualify — check every design against them)
1. The model must output **daily fields**; indices are computed by the official code. Never predict index maps,
   not even as one component (no per-cell index regression on GMT, no GEV fits that output index values).
2. Never post-process index maps (no smoothing / bias correction of indices).
3. The only allowed operation on index maps: an **unweighted mean over realizations of the same emulator**
   (seeds / repeated draws of one pipeline count as the same emulator). No weighted blends of different models.
4. No per-index choice of generator. Combining at the field level (e.g. temperature from A, rain from B) is fine.
5. No external data or pretrained climate/weather models (no other CMIP6 runs, ERA5, NeuralGCM, default FaIR
   parameters...). Physics structure is fine if fitted on ClimX only. ImageNet-type backbones fine-tuned on ClimX OK.
6. Never tune to the leaderboard. Validate leave-one-scenario-out (LOSO) on SSP1-2.6 / SSP3-7.0 / SSP5-8.5
   (historical always in training); report all 3 folds and the spread. Grey zone: anything that looks like
   per-cell/per-member weights across *different* generators — avoid.
Technical: compute indices per realization, then average (never average fields first). TXx/TNn in Kelvin.

## Measured facts about the data (2026-11-25; facts, not designs)
- Calendar: 2014 and 2100 have 364 days (31 Dec missing) in every file and in the SSP2-4.5 inputs; the truth's
  2100 indices use 364 days. The harness handles this — keep fields 365 days long.
- Noise: the truth is one realization; even the true 21-year-smoothed monthly quantiles of the held-out run
  score only ≈ 0.12 (3-fold mean) — most per-cell variance is internal variability.
- Weather *structure* barely changes with warming: in SSP5-8.5 (+4 K) the lag-1 autocorrelation of daily tasmax
  anomalies (0.629 → 0.629), 90th-pct hot-run length (2.11 → 2.12 d) and wet-day persistence p11−p01
  (0.368 → 0.373) are unchanged between 2015–27 and 2075–2100 (per-cell changes at chance level).
- Forcing-space covariate shift (logistic domain classifier on GMT, its rate, lnCO2, global SO2/BC/OM): CV AUC
  for SSP2-4.5 vs training years 0.47 (inside the training distribution); LOSO held-out SSP1-2.6 0.43,
  SSP3-7.0 0.99 (its high-CO2 + high-aerosol mix is unseen), SSP5-8.5 0.92 (extrapolation).
- Cross-scenario anomaly correlation (shared initial state) is 0.05–0.25 in 2015–2019 and ≈ 0 after ~2025.
- Leaderboard ≈ mean(LOSO SSP1-2.6, SSP3-7.0) − 0.010 has tracked the public score for several submissions.

## Score to beat (full-res LOSO, stride-4 land cells, 364-day 2100)
SSP1-2.6 0.0379 · SSP3-7.0 0.1775 · SSP5-8.5 0.2183 · mean **0.1446** (hard cohort 0.058). Seed/draw noise of a
3-fold mean ≈ 0.0002–0.0004. A design that does not plausibly beat this needs a reason to exist (e.g. a
genuinely different error structure).

## Interface — scripts/eval_harness.py (read its docstring)
`load_fold(fold)` → training daily fields at 6963 land cells, true training GMT, global + local forcings for all
scenarios, an emulated GMT; `indices(fields, cells, D)` → official indices per realization (364-day 2100);
`score(name, D, mean_idx)` → LOSO score + run dir. Source of the index code: src/climx/indices.py. Do not read
other experiment folders (experiments/roggi, outputs/roggi) — they contain prior designs you should not anchor on.

## Machine
32 cores, 182 GB RAM, RTX 5090. **The box is busy with queued evaluations until ~07:00**: probes must stay at
≤ 4 CPU workers and small GPU use, ≤ ~20 min each. One full 3-fold evaluation of a renderer costs ≈ 1 h per fold
at 14 workers (dominated by index computation over ~100–250 realizations).
