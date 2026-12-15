# DESIGN 3 — Optimal-transport renderer (rank-preserving Wasserstein-regression transport)

Status 2026-11-25 23:10: design complete; 3-fold probe running. First result: mean-shift arm on SSP1-2.6 is below the incumbent (Rinf 0.0294 vs 0.0361). Each arm takes ~27 min per fold on the busy box (over the 20-min probe budget), so the remaining arms need ~1.5 h more.

## 1. Method

**Plain.** Take real simulated years (historical + training SSPs) and, at each cell and month, nudge
every day by an amount that depends on how extreme that day is within its month, so that the month's
distribution becomes the one the target forcing implies. Day order, spells, spatial patterns and the
links between variables come from the source year untouched — the measured facts say these barely
change with warming. Only the per-cell, per-month marginal distribution is moved. Many source years
give many realizations, whose indices are averaged.

**Precise.**
- Variables v ∈ {tas, tasmax, tasmin, pr}; transform φ_v = identity for temperatures, cube root for pr
  (handles the dry-day mass; dry/wet frequency changes move near-threshold days).
- Covariates per year y and cell c: x = [1, ĝ_y (D.ghat, emulated GMT), a_{y,c} (local SO2 log-emission,
  4-yr memory, D.local[...,1])]. Extensions: lnCO2 (fast precip response), ĝ².
- Conditional quantile model (Wasserstein / Fréchet regression in 1-D W2 space, Petersen & Müller 2019):
  Q_{c,m,v}(p | x) = Σ_k β_k(p) x_k, with β_k(p) = Σ_{l≤L} θ_{kl} P_l(2p−1) (Legendre, L = 4; L = 0 is
  a pure mean shift). Fit: min_θ Σ_y W2²(μ̂_{y,c,m}, Q(·|x_y)) = OLS of the sorted daily values of month m
  of year y (order statistics) on x_y. Then circular [1,2,1]/4 smoothing across months.
- Pooling (the claimed gain over the incumbent): β_c ← (1−λ) β_c + λ β̄_{region(c)} (AR6 partial
  pooling), or in the full version a graph-Laplacian penalty over neighbouring cells, λ‖∇θ‖².
- Transport map from source year s to target year t, applied to the source's empirical rank
  u_d = (rank_d + ½)/n within its month: w_d = φ⁻¹( φ(z_d) + Σ_k β_k(u_d)(x_{t,k} − x_{s,k}) ).
  This is T = Q(·|x_t) ∘ F(·|x_s), the 1-D monotone OT map between the two conditional laws. The source
  year keeps its own anomaly in rank space.
- Source selection (arms): uniform over the 337 training years; "near" = drawn ∝ exp(−½((ĝ_s−ĝ_t)/0.3)²),
  so displacements stay small; "cal" = for 2015–2024, the training SSPs' own same year (shared initial
  state, measured cross-scenario anomaly correlation 0.05–0.25); "bary" = local-linear kernel fit
  at each x_t (displacement interpolation / W2 barycentre of nearby years), sources drawn by the same
  kernel.
- Realization r, target year y: draw s(r, y), transport the whole year, compute indices per
  realization, unweighted mean over r.

**Relation to the incumbent.** I did not read its code. Its name (`pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer`)
says it is quantile-delta mapping with forcing regression, which is this family. So the 1-D OT core is
**not** new. The parts that can differ: (a) spatial / regional pooling of the map, (b) local
(barycentric) maps with nearby sources, (c) initial-state calendar coupling. Multivariate / sequence
OT (Sinkhorn on joint vectors, Bures maps between processes) was rejected: the measured persistence
and wet-spell statistics do not change with warming, so a joint map would only add estimation noise.

## 2. Why it could work on this metric

- The score is the per-cell R² of the realization-mean index against one noisy truth. What it rewards
  is the forced trend of E[index | forcing]. Threshold and percentile indices (FD, SU, ID, TR, WSDI,
  TXx, TNn) depend on the whole marginal near a threshold or in a tail, so a quantile-dependent map
  (L = 4) can beat a mean shift where tails warm faster than the median.
- The incumbent's SSP3-7.0 per-index scores: precipitation indices ≈ 0 (−0.007…+0.009), CSDI −0.007.
  Their forced signal per cell is small, so per-cell map noise costs R². Pooling cuts that noise. The
  expected upside is small but plausible: +0.01 on 7 indices is ≈ +0.005 on the mean.
- Realization noise: the mean of R draws carries Var_r/R of extra MSE. At R = 40 that is a large
  penalty (uncorrected debug scores are about −0.11). The probe therefore also reports an infinite-R
  estimate, MSE − Var_r/R (`sc.score_corr`), so arms can be compared with the incumbent's R = 243.

## 3. Rule compliance

1. Output is daily fields; indices come from the official code via `indices()`. No index is predicted
   or regressed; the regression is on daily-field quantiles. OK.
2. No post-processing of index maps. OK.
3. Only an unweighted mean over realizations (random source-year draws) of one pipeline. OK.
4. One generator for all indices. OK.
5. Only ClimX data; ĝ is the harness' two-box fit on training rows. OK.
6. LOSO 3-fold, no leaderboard tuning; λ, L and H are to be chosen inside LOSO. OK.
- Grey zone: the region pooling shrinks parameters of a single map, so it is not a blend of
  generators. Kernel-weighted draws are forcing-dependent draw probabilities inside one emulator
  (allowed per 757634).
- Technical: indices per realization then mean; TXx/TNn in K; fields kept 365 long, harness drops
  31 Dec 2100.

## 4. Cheapest falsifying test and results

**Setup.** Every 12th land cell (581 cells, all regions). The own scorer `sc.py` reproduces `score()`
exactly (incumbent SSP3-7.0 full grid 0.1775). Truth columns are taken at `D._F.land_idx` within
the 192×72 grid. R = 40, seed 0, one thread per fold.

| arm | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean |
|---|---|---|---|---|
| incumbent (R=243), 581 cells | 0.0361 | 0.1784 | 0.2184 | 0.1443 |
| incumbent, full grid (reference) | 0.0379 | 0.1775 | 0.2183 | 0.1446 |
| mean (L=0), uniform sources | raw 0.0148 · Rinf 0.0294 | pending | pending | |
| shape (L=4), uniform | pending | pending | pending | |
| shape_near (kernel sources) | pending | pending | pending | |
| shape_cal (2015–24 coupled) | pending | pending | pending | |
| shrink0.5 (region pooling) | not run | | | |
| bary (local-linear maps) | not run | | | |

Each arm will be reported raw (R = 40) and with the infinite-R correction ("_Rinf" in
`res_<fold>.json`).

Debug run (SSP1-2.6, 116 cells, R = 3, infinite-R estimates, too noisy to conclude): incumbent 0.0409,
mean 0.0394, shape 0.0423, shape_near 0.0336, shape_cal 0.0125, bary −0.071.

Probe code: `/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/probe.py`
(args: fold R stride arms outdir) and `sc.py` in the same folder. Results land in `out/res_<fold>.json`.

**Falsifier.** If shape + pooling (Rinf) does not beat the incumbent on the same 581 cells by more than
~0.002 on ≥2 of 3 folds, the OT design is the incumbent restated.

## 5. Implementation plan

- `src/climx/ot_transport.py`:
  - `fit_wfr(Z_sorted, X, L, months)`: OLS of order statistics on x, Legendre projection, month
    smoothing. Cost ≈ seconds per variable at full 6963 cells.
  - `pool(beta, region | neighbours, λ)`: region shrinkage or Laplacian.
  - `render(src_idx, Xt, Xs, beta) -> fields (86, 365, C)`: rank, then gather Δ, then φ⁻¹.
- `scripts/run_ot.py --fold --R --L --lam --sources {uniform,near,cal} --cal364`: renders R
  realizations in cell chunks, calls `eval_harness.indices` per chunk, accumulates the mean, then
  `score()`. Run name pattern, e.g. `ot_wfr_L4_shrink0.5_near_s0`.
- Fitting: per fold, train rows = hist (165 y) + 2 SSPs. Choose λ ∈ {0, 0.25, 0.5, 0.75} and
  L ∈ {0, 2, 4} on the 581-cell probe across all 3 folds jointly (not per fold).
- Compute: transport is cheap (≈ 1 min per realization batch). Indices dominate: measured 43 s per
  5810 cell-columns single thread, so 6963 × 100 realizations ≈ 120 single-thread minutes ≈ 9 min at
  14 workers per fold. bary is ≈ 5× costlier to fit (per-target-year weighted solves).
- SSP2-4.5 submit: fit on all three SSPs + hist; same R; `tformer_submit`-style writer with Kelvin
  TXx/TNn and the 364-day 2100.

## 6. Risks / abandon criteria

- It may be the incumbent restated (likely for the L = 4 uniform arm). Then its value is only as a
  different error structure, and that is useless for submission because blending models is not
  allowed.
- Linear-in-x extrapolation for held-out SSP5-8.5; local (bary) maps are too noisy with 4 trajectories
  (debug −0.071).
- Pooling biases cells whose response differs from their region (coasts, mountains); λ must be
  chosen by LOSO.
- Abandon if no arm beats the incumbent's infinite-R-comparable score on ≥2 folds by more than the
  noise (~0.002 on the subsample).
