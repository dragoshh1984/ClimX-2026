# PLAN — a pipeline that shares no core step with qshift / analog / wgen / diffgen / distemu / mvx / argen (2026-12-08)

Reference to beat (temperature arm `pangolin_qdm_shift_…_allfeat-noaerreghemi_gmtsm21_ampscmx_cal364_s0`):
SSP1-2.6 0.0460 / SSP3-7.0 0.1798 / SSP5-8.5 0.2175 (seed noise ±0.0001). Same scorer here
(`run_tformer.score_and_save` → `full_loso.score`, stride-4 land cells, frozen hard cohort).

What every earlier pipeline has in common: the forced response is fitted in **field-statistic space**
(monthly quantiles, moments, one-step likelihood, diffusion loss) per cell, and the indices are only looked
at afterwards. Lessons in the brief: the score is the forced change of the *indices*; one-step likelihood is
a poor proxy; noise in the per-cell forced-change estimate is the main error.

## Formulation 1 — `idxfit`: score-trained warp emulator  ← BUILT FIRST
- **Mechanism.** One emulator = (a) a bank of real training years as the weather-noise source, drawn with a
  forcing-dependent probability (allowed, forum 757634), (b) a *parametric* deterministic warp of each bank
  year's daily fields to the target forcing: per cell × month, temperature mean shift `A·Δφ` and anomaly scale
  `exp(S·Δφ)`, precipitation multiplier/power, with Δφ = forcing features(target year) − features(bank year).
  The warp parameters are **trained end to end by gradient descent through the 15 ETCCDI indices** (hard
  forward value, smooth surrogate gradient) against the training scenarios' own index series, with the
  metric's weighting (per cell MSE / truth variance, region-equal cos-lat weights), on GPU. Every
  hyperparameter (epochs, shrink toward the moment fit, kernel width, response amplitude) is chosen on
  inner leave-one-training-scenario-out **index score**, not on a field-statistic error.
  Using training-scenario indices in the loss is explicitly allowed (rules page); the model still outputs
  daily fields and the official index code is applied per realization, unweighted mean (rules 1–4).
- **What is new vs the existing pipelines.** Objective (index space, the thing scored) instead of quantile /
  moment / likelihood fits; no quantile regression and no quantile-delta mapping; ~100–300 parameters per
  cell instead of ~6000 ridge coefficients; selection on inner *score*; whole fit + 243-realization render +
  indices on one GPU in minutes (the qshift fold takes ~45 min on 20 cores), so it can iterate ~10× faster.
  Shared with them (honest): real training years are the weather source — every generator that tried to
  synthesize the day sequences lost on spell indices, and this is the organizer-approved route.
- **Why it could beat 0.0460.** (1) The quantile ridge spends its degrees of freedom uniformly over 12 months
  × 7 levels; the index loss puts them where a threshold or an annual extreme actually reads the field
  (e.g. only the months and the part of the distribution near 25 °C matter for SU). (2) Far fewer parameters
  per cell → less coefficient noise, the named main error. (3) Shrinkage is tuned on the score itself.
- **Cheapest falsifier.** `idxfit_…_mom` (moment-fitted warp, no index training) vs `idxfit_…_ix<E>` on the
  inner tasks: if index training does not raise the inner held-out score over the moment fit at any epoch,
  the objective adds nothing and the next step is the pooled (hierarchical) parametrization, not more epochs.

## Formulation 2 — `spacetime`: space-for-time climate analogs (not built)
- **Mechanism.** For target cell c and year t, the daily weather is borrowed from *other cells* c′ of the same
  AR6 region whose historical monthly climate matches c's forced monthly climate at t (simple pattern-scaled
  means), after removing c′'s own climatology. The change of distribution shape, persistence and
  threshold-crossing behaviour with warming is then learned from 165 y × thousands of cells of spatial
  gradients instead of 2 noisy 86-y trends per cell.
- **Why it could win.** Noise in shape/persistence change per cell is replaced by a pooled spatial estimate.
- **Risk / falsifier.** The journal shows the per-level shape change is worth ≈ 0 over a mean shift
  (linear QDM −0.0125 vs pangolin −0.0127), so the lever is small. Falsifier (analysis only): on a training
  SSP, do c′-borrowed years reproduce c's late-century FD/SU/WSDI better than c's own shifted years?

## Formulation 3 — `coarse2fine`: two-scale emulator (not built)
- **Mechanism.** Emulate the forced change only on ~15° blocks (where one run's internal variability averages
  down), then carry it to the 1° cells with per-cell transfer functions fitted on the ~150 k days of
  cell-vs-block daily covariance (perfect-prog downscaling), instead of fitting each cell on 4 trajectories.
- **Why it could win.** Rank reduction of the forced pattern without blurring coasts and mountains.
- **Risk / falsifier.** Weather-scale covariance ≠ forced-change pattern (land–sea contrast, snow edge).
  Falsifier: fraction of the held-out SSP's cell-level 21-y change explained by block change × daily-covariance
  slope vs by the per-cell ridge.

## Choice
Formulation 1. It is the only one whose mechanism attacks the two named lessons directly (proxy objective,
coefficient noise), it is explicitly rule-safe, and its GPU path lets several versions be screened tonight.
