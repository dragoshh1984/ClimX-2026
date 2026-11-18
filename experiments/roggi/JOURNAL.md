# Aside: ROGII final solution ported to ClimX (`aside/roggi`)

Rough, possibly-throwaway experiment (2026-11-18). Question: does the structure of the ROGII 2026 final
submission (`driftcorr`, private 8.189, silver) transfer to ClimX?
Source: `~/projects/ROGII--Wellbore-Geology-Prediction26/notes/kaggle_writeup.md`.

**Answer on the lite proxy: no. The ROGII-specific parts do not beat an unweighted average of the members.**
The reason is structural, not a tuning problem. ROGII errors were mostly per-well *bias*, which a router
can pick between. ClimX errors here are mostly *realization noise*: the truth is one noisy run, and
each member is a finite average of resampled weather. Any weighting that concentrates on fewer members
averages fewer realizations, so it gets noisier. Adding realizations helps more than every ROGII stage
put together (see the diagnostic below).

## Mapping ROGII → ClimX

| ROGII | ClimX port | file |
|---|---|---|
| well | grid cell (lite 12×18) | — |
| GroupKFold-by-well, 5 folds | leave-one-scenario-out over ssp126/370/585 (historical always in training) | `scripts/run_roggi.py` |
| 18 diverse members | 5 daily-field generators: `donor_a`, `donor_b` (GMT-matched time-shift from the 1st/2nd closest training SSP, ±4-year window, pattern-scaled residual-GMT adjustment), `donor_pool` (9 nearest-GMT years pooled), `pscale` / `pscale_noaer` (pattern-scaled monthly means with/without local SO2 + pooled donor anomalies). 9 realizations each; indices averaged *after* computing | `src/climx/members.py` |
| donor tubes (neighbour well's logs) | donor members (another scenario's weather at matched warming) | same |
| shrinkage gate: NNLS w* + LightGBM log-error per member + softmax(−βÊ), λ=0.25, β=2 | identical constants; descriptors = member disagreement (mean/max/late-century spread), per-member signed deviation from consensus + its steadiness, cell statics. Weights act as **realization allocation** per cell (same for all indices) | `src/climx/gate.py` |
| corrector 1: patch transformer, residual on the gate | per-cell, per-month ridge on the gate mixture's monthly-mean residual (features: GMT, local SO2), applied as a field shift before the indices. Direct index correction is banned | `run_roggi.py` (`c1_*`) |
| corrector 2: GR-vs-typewell trellis, ±12 ft, posterior mean, forward/backward shrink ω=1/(1+d/2) | donor-year shift δ ∈ ±12 y away from the GMT match. Emission = target's expected regional climate (pattern scaling incl. aerosols) vs donor's realized 11-y regional climate at u0+δ (the "typewell"). Slow-drift + small-shift priors, forward–backward, posterior mean, same ω shrink | `src/climx/trellis.py` |

Shared plumbing: `src/climx/data.py` (lite loader), `indices.py` (NumPy port of the 15 official
indices), `metric.py` (lite-grid analogue of rnNSE; the AR6 regions are mapped onto the lite grid by
majority vote), `emulate.py` (two-timescale GMT emulator plus per-cell pattern regression).

## Evaluation contract (this aside)

- **Real metric:** the full-resolution rnNSE on the Kaggle leaderboard. **Local proxy:** lite-grid
  rnNSE, LOSO, 3 folds. **The proxy→real offset is unknown**: nothing here was submitted, and producing
  a submission needs the full-resolution training data, which we don't have locally.
- The fold spread is large and structural. ssp126 is a held-out case where low warming makes the truth
  mostly noise, so its scores are negative. ssp370 is the most test-like fold, because it is
  interpolated between the other two scenarios, as SSP2-4.5 is.
- **Hard cohort:** the 11 worst-decile land cells of the `pscale` reference run, frozen in
  `hard_cells.json`. *hard/typical* = cos-lat-weighted mean of per-cell nNSE averaged over indices.
  This is not region-equalised, so it is not on the same scale as `mean`.
- Gate leakage caveat: for fold f, the gate's error regressors train on the other folds' member
  errors, and those members used f as a donor. That is a second-order leak that makes the gate look
  optimistic. The gate still did not win, so the caveat cannot change the conclusion.
- Every constant (λ, β, trellis priors, ridge) was fixed *a priori*. None were tuned on the folds.
  The λ ∈ {0.5, 1} rows below are diagnostics only.

## Results — `outputs/roggi/results.json`, run log `outputs/roggi/run.log`

| arm | what (diff vs control) | ssp126 | ssp370 | ssp585 | **mean ± sd** | hard | typical |
|---|---|---:|---:|---:|---:|---:|---:|
| member `donor_a` | — | −0.0635 | 0.1403 | 0.1804 | 0.0857 ± 0.107 | −0.013 | 0.080 |
| member `donor_b` | — | −0.0591 | 0.1199 | 0.1697 | 0.0768 ± 0.098 | −0.022 | 0.070 |
| member `donor_pool` | — | −0.0606 | 0.1381 | 0.1885 | 0.0887 ± 0.108 | −0.015 | 0.082 |
| member `pscale` | — | −0.0478 | 0.1469 | 0.2006 | 0.0999 ± 0.107 | −0.008 | 0.092 |
| member `pscale_noaer` | — | −0.0430 | 0.1526 | 0.2018 | 0.1038 ± 0.106 | −0.009 | 0.096 |
| `equal_mean` | unweighted mean of 5 members (baseline) | −0.0371 | 0.1585 | 0.2087 | **0.1100 ± 0.106** | 0.004 | 0.103 |
| `vaquita` | convex NNLS stack (gate λ=0) | −0.0380 | 0.1507 | 0.2055 | 0.1061 ± 0.104 | −0.001 | 0.099 |
| `kakapo` | ROGII gate λ=0.25, β=2 | −0.0371 | 0.1549 | 0.2067 | 0.1082 ± 0.105 | 0.002 | 0.101 |
| diag λ=0.5 | gate | −0.0367 | 0.1576 | 0.2077 | 0.1095 | 0.003 | 0.102 |
| diag λ=1.0 | gate | −0.0372 | 0.1586 | 0.2089 | 0.1101 | 0.004 | 0.103 |
| `saola` | kakapo + corrector 1 | −0.0649 | 0.1244 | 0.1724 | 0.0773 ± 0.102 | −0.008 | 0.073 |
| `numbat` | kakapo + drift trellis | −0.0362 | 0.1554 | 0.2067 | 0.1087 ± 0.105 | 0.000 | 0.101 |
| `aye-aye` | full ROGII chain (gate + C1 + trellis) | −0.0639 | 0.1247 | 0.1720 | 0.0776 ± 0.102 | −0.009 | 0.073 |

There is no multi-seed noise floor: the pipeline is deterministic, and only LightGBM bagging is
seeded (42). Each fold differs by roughly the same amount between arms, so the paired per-fold deltas
are more informative than the ± sd, which is mostly the difference between folds.

**Diagnostic: realization count (donor_pool alone)**

| realizations | ssp126 | ssp370 | ssp585 | mean |
|---:|---:|---:|---:|---:|
| 3 | −0.1525 | 0.0547 | 0.1125 | 0.0049 |
| 9 | −0.0606 | 0.1381 | 0.1885 | 0.0887 |
| 27 | −0.0350 | 0.1711 | 0.2152 | **0.1171** |

One member with 27 realizations (0.1171) beats every arm above, including `equal_mean`, which has
5×9 realizations, but those are partly correlated because the members share donor years.

## What each ROGII piece did, and why

- **Gate (`kakapo`): −0.0018 vs `equal_mean`, slightly better than NNLS.** Its error regressors do
  learn something: the correlation between predicted and true log-error is 0.44–0.65 on ssp370/585,
  but only ~0.05 on ssp126. The problem is that cells which are hard are hard for every member, so the
  *relative* ranking the softmax needs is weak. Meanwhile any concentration loses realizations. NNLS
  puts zero weight on 2–3 of the 5 members in every fold. Per cell, the gate hurts 73 land cells and
  helps 17. The worst losses are at high northern latitudes, row 11 (AR6 regions 0 and 2), up to
  −0.025. λ → 1 just moves back toward uniform weights.
- **Corrector 1 (`saola`): −0.031, hurts all 15 indices.** The plumbing check passed: the
  correction is applied and moves the fields as intended. But on the held-out scenario it *raises* the
  monthly-mean error against 11-y-smoothed truth (land tas 0.37–0.44 → 0.58–0.60 K², pr up by ~40%).
  What it learned from two training scenarios is their decadal internal variability, which doesn't
  transfer. This is the ClimX version of ROGII's "learned versions of the drift signal failed".
- **Drift trellis (`numbat`): +0.0005 vs `kakapo`, inside the noise.** The decoded shifts are small
  (|δ| ≤ 2 y after shrinkage, ω 0.66–0.83, mean shift −1 to +0.7 y), so the GMT match was already
  near-optimal under this emission. The measurement it uses is weaker than ROGII's. ROGII's GR was
  *observed* on the test well. Here the "measured" side is our own pattern-scaling expectation, so the
  trellis can only reconcile two models with each other. ClimX gives us no test-time observation of
  the target's outputs.

## What would make a ROGII-shaped idea work here (not run)

1. **Realizations first.** Raise the count per member (27 → 81?) and decorrelate them: draw from all
   donors and years, and include historical years with a pattern-scaled shift. This is the measured
   lever (+0.028 from 9→27).
2. **If gating at all, gate on realization *budget*, not member choice.** Allocate *more* realizations
   to noisy cells instead of fewer members, which keeps the "per-entity" idea without concentrating
   weight.
3. **The trellis needs a real observation.** The only test-time observables are the forcings. A
   trellis whose emission uses forcing trajectory shape (ramp rate, aerosol phase) rather than an
   expected climate might find shifts that GMT matching misses. That is cheap to try with
   `trellis.emission_loglik`.
4. Rule check before any submission: per-cell realization allocation (the gate's mechanism) should be
   confirmed with the organizers as compatible with "unweighted mean over realizations" and "no
   per-index generator choice". It uses the same weights for every index, but it is still per-cell
   weighting in disguise.

## Reproduce

```bash
uv sync
uv run python scripts/run_roggi.py --data data/lite --out outputs/roggi --workers 10   # ~2 min on CPU
```
`outputs/roggi/cache/*.npz` holds the realization means per fold, member and variant. **Delete the
cache after changing member or corrector code**: cache keys are names, not content hashes.
Lite SSP2-4.5 index predictions for every arm are in `outputs/roggi/test_ssp245_lite_*.npz`. They
are not a submission, because the real submission needs the 192×288 grid.
