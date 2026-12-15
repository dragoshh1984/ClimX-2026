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
4. **Rule status, corrected:** `vaquita`, `kakapo`, `saola`, `numbat`, `aye-aye` and even `equal_mean`
   blend index maps from *different* generators. That is a weighted blend of indices from different
   models, which is banned (748292). "Realization allocation" is that same blend under another name.
   These arms are valid **only as local experiments**. To submit, they would first have to be
   restructured into a single emulator, e.g. one generator that draws training years with
   forcing-dependent probabilities, which is allowed (757634). A single member averaged over its own
   realizations, like the 27-realization `donor_pool`, is compliant. See the project `CLAUDE.md`.

## Reproduce

```bash
uv sync
uv run python scripts/run_roggi.py --data data/lite --out outputs/roggi --workers 10   # ~2 min on CPU
```
`outputs/roggi/cache/*.npz` holds the realization means per fold, member and variant. **Delete the
cache after changing member or corrector code**: cache keys are names, not content hashes.
Lite SSP2-4.5 index predictions for every arm are in `outputs/roggi/test_ssp245_lite_*.npz`. They
are not a submission, because the real submission needs the 192×288 grid.

---

# Part 2 — compliant single-emulator redo (2026-11-18)

After the rules review (see project `CLAUDE.md`), everything that blended different generators was
dropped. What survives from ROGII is re-expressed inside **one emulator**, as allowed by ruling 757634:
draw whole training years with probabilities that depend on the forcings, then adjust them
deterministically. The donor tubes become the candidate pool (every historical and training-SSP year).
The gate and the drift trellis become candidate *draw distributions*. The submission is an unweighted
mean over that emulator's draws. Code: `src/climx/sampler.py`, `scripts/run_sampler.py`.

## Results — lite LOSO (`outputs/roggi/sampler_results.json`, log `outputs/roggi/sampler_run.log`)

Seed noise for the random-draw arms is sd ≈ 0.0001–0.0004 over 3 seeds, so differences above about
0.001 are real.
Arms with a single seed were run with seed 0 only.

| arm | config | ssp126 | ssp370 | ssp585 | mean | hard | typical |
|---|---|---:|---:|---:|---:|---:|---:|
| `takahe` | {"probs": "knn", "k": 27, "n": 27} | -0.0350 | 0.1711 | 0.2152 | 0.1171 | 0.0163 | 0.1092 |
| `quoll` | {"probs": "knn", "k": 81, "n": 81} | -0.0207 | 0.1756 | 0.2182 | 0.1244 | 0.0214 | 0.1158 |
| `olm-h0.1` | {"probs": "kernel", "h": 0.1, "n": 81} | -0.0364 | 0.1532 | 0.1965 | 0.1044 | 0.0002 | 0.0971 |
| `olm-h0.2` | {"probs": "kernel", "h": 0.2, "n": 81} | -0.0277 | 0.1699 | 0.2138 | 0.1187 | 0.0143 | 0.1111 |
| `olm-h0.4` | {"probs": "kernel", "h": 0.4, "n": 81} | -0.0217 | 0.1780 | 0.2200 | 0.1254 | 0.0190 | 0.1174 |
| `solenodon` | {"probs": "knn", "k": 81, "n": 81, "aer_adjust": true} | -0.0228 | 0.1717 | 0.2171 | 0.1220 | 0.0214 | 0.1142 |
| `kagu` | {"probs": "knn", "k": 81, "n": 81, "aer_reweight": 1.0} | -0.0218 | 0.1752 | 0.2170 | 0.1235 | 0.0204 | 0.1155 |
| `tuatara` | {"probs": "trellis", "n": 81} | -0.0379 | 0.1564 | 0.2052 | 0.1079 | 0.0058 | 0.1007 |
| `hirola-f0.5` | {"probs": "knn", "k": 81, "n": 81, "early": 0.5} | -0.0196 | 0.1770 | 0.2186 | 0.1254 | 0.0207 | 0.1168 |
| `hirola-f1.0` | {"probs": "knn", "k": 81, "n": 81, "early": 1.0} | -0.0238 | 0.1734 | 0.2140 | 0.1212 | 0.0165 | 0.1128 |
| `olm-h0.6` | {"probs": "kernel", "h": 0.6, "n": 81} | -0.0202 | 0.1782 | 0.2219 | 0.1267 ± 0.0002 (3 seeds) | 0.0206 | 0.1186 |
| `olm-h0.8` | {"probs": "kernel", "h": 0.8, "n": 81} | -0.0203 | 0.1767 | 0.2226 | 0.1263 | 0.0212 | 0.1186 |
| `olm-h0.4-n243` | {"probs": "kernel", "h": 0.4, "n": 243} | -0.0203 | 0.1789 | 0.2220 | 0.1269 | 0.0208 | 0.1188 |
| `bilby` | {"probs": "kernel", "h": 0.4, "n": 81, "early": 0.5} | -0.0203 | 0.1788 | 0.2211 | 0.1265 ± 0.0002 (3 seeds) | 0.0187 | 0.1185 |
| `bilby-aer` | {"probs": "kernel", "h": 0.4, "n": 81, "early": 0.5, "aer_reweight": 1.0} | -0.0210 | 0.1790 | 0.2202 | 0.1260 | 0.0192 | 0.1183 |
| `wombat` | {"probs": "kernel", "h": 0.6, "n": 81, "early": 0.5} | -0.0190 | 0.1799 | 0.2226 | 0.1278 ± 0.0001 (3 seeds) | 0.0200 | 0.1197 |
| **`kouprey`** | {"probs": "kernel", "h": 0.6, "n": 81, "early": 0.5, "taus": [2, 1000]} | -0.0103 | 0.1804 | 0.2233 | **0.1311 ± 0.0004** (3 seeds) | 0.0207 | 0.1227 |

## Findings

- **Width of the draw distribution is the lever.** More distinct donor years means more independent
  weather in the mean. kNN-27 → kNN-81 gives +0.0073. A Gaussian GMT kernel at h = 0.4–0.8 K
  (about 220–340 distinct candidates per year) beats kNN. Too narrow (h = 0.1) is much worse
  (0.1044). Going from 81 to 243 draws at h = 0.4 adds only +0.0015, because those draws are spread
  over the same about 220 candidates.
- **The ROGII drift trellis as a draw distribution (`tuatara`) is negative: −0.0165 vs `quoll`.**
  It concentrates draws on about 35 years per target year, so it averages less noise. Same lesson as
  part 1: a ROGII correction that *narrows* the choice costs realizations.
- **Gate-like aerosol reweighting (`kagu`) is neutral to slightly negative** (−0.0009 vs `quoll`).
  Adding the local-SO2 term to the adjustment (`solenodon`) hurts (−0.0024). The aerosol pattern
  slope fitted per cell is noisy.
- **The 2015–2017 same-year rule (ruling 757634) helps at half weight** (+0.0010 kNN, +0.0011 kernel);
  at full weight it hurts.
- **The forced response is a minor bottleneck.** Diagnostic: replacing the emulated GMT with the true
  smoothed GMT of the held-out run gives 0.1361 vs 0.1279 (+0.008), almost all on ssp126 (+0.020);
  ssp370 gains +0.0035 and ssp585 +0.001. Tuning the two-box timescales from (4, 100) to (2, 1000) y
  by LOSO held-out GMT RMSE (0.120 → 0.101 K; grid of 48, small selection bias) captures +0.0033 of
  that, again mostly on ssp126. A learned sequence model (ROGII "tube" net) would chase the same
  ≤ +0.005 of remaining headroom with 4 training trajectories; not attempted.
- `kouprey` is chosen for the submission. Every arm in this part is a single emulator, so all of them
  are compliant.

## Full-resolution submission (`kouprey`)

- Data: the full NetCDFs from Hugging Face `isp-uv-es/ClimX`, in `data/full/` (165 GB, gitignored).
  They are converted once into band-major float32 memmaps in `data/full_cache/` (128 GB) by
  `scripts/full_convert.py`. The files are chunked one day per chunk, so reading by latitude band
  would otherwise decompress everything 16 times.
- `scripts/full_submit.py`: the draws (81 × 86 donor years) are global, so they are computed once
  from the lite data (identical to the lite `kouprey` test arm, seed 0) and saved in `draws.json`.
  Per latitude band (12 rows × 288), it builds full-res thresholds (1961–1990), climatology and
  GMT-pattern slopes, renders the 81 draws, computes indices per draw, and averages them unweighted.
  It then assembles `row_id = (year−2015)·55296 + i_lat·288 + j_lon` (lat ascending from −90, lon
  from 0°, verified from the files). All index columns are written as float64, because the
  realization means are fractional.
- **Lite-proxy caveat discovered here:** the lite grid is a 16×16 *block mean*, not a point subsample
  (lite lat −82.93 = mean of the first 16 full rows). Block-averaged daily precipitation is much
  smoother, so full-res precipitation extremes (Rx5day, R95p, SDII) are far larger and noisier than
  their lite values. The lite rankings for precipitation indices may not carry over. The
  temperature indices agree (point-vs-block time-mean correlation ≈ 0.95 in band 8).

### Leaderboard result (2026-11-19 01:45 local)

- Submission `58529557` (`kouprey`, seed 0, 81 draws): **public = 0.04392**. There is no private split,
  so this is the score on the full SSP2-4.5 test.
- **The proxy → real offset is −0.087** (lite LOSO 0.1311 → LB 0.0439). This is the first measured
  offset, and it is large and against us. Likely contributors, not yet separated:
  1. Lite block-averaged precipitation is much smoother than full-res, so the full-res precipitation
     indices are noisier and harder to predict.
  2. Single full-res cells carry more internal variability than 16×16 block means, which lowers the
     per-cell signal fraction for every index.
  3. The LOSO mean includes the high-signal ssp585 fold.
- **Next diagnostic:** run LOSO at **full** resolution (at least ssp370 held out) to get an honest
  proxy before any more arms are ranked on lite.

## Part 3 — full-resolution LOSO (2026-11-19)

Harness: `scripts/full_loso.py` + `src/climx/metric_full.py`. The official AR6 mask is parsed from the
`rnNSE.py` RLE literals with `ast.literal_eval` (the file is never executed) and stored in
`src/climx/ar6_full_mask.json`. Cells: every 4th longitude column, all 192 rows (13 824 cells); region
scores use the same subset. Draws come from the fold-aware lite context; full-res GMT pattern slopes are
refitted per fold from the training SSPs only. Hard cohort: worst-decile land cells of `kouprey` (frozen
in `experiments/roggi/hard_cells_full_stride4.json`).

**Calibration:** `kouprey` full-res LOSO = 0.0907 ± 0.0772 (126 = −0.0157, 370 = 0.1228, 585 = 0.1651);
hard −0.0073, typical 0.0922. LB (ssp245) = 0.0439. SSP2-4.5 lies between SSP1-2.6 and SSP3-7.0, whose
mean is 0.0536, so the offset is about −0.01 instead of the lite −0.087. This proxy is usable.

**Analysis-only ceiling** (21-y running mean of the held-out truth itself, in-sample, so optimistic):
ssp126 0.039, ssp370 0.175, ssp585 0.220. Precipitation indices and CSDI reach only about 0.02–0.05
even here, so at single full-res cells they carry almost no forced signal.

**Diagnosis:** with 81 draws, every precipitation index and CSDI scores −0.01 to −0.02 on every fold.
That is estimator noise: the error variance of a mean over about 81 donor years, plus the
unavoidable error in the truth's own sample mean. The temperature indices trail the ceiling by about
0.05. Lever: more distinct donor years (more draws, a wider GMT kernel), with the deterministic
pattern-scaled adjustment carrying the trend.

### Full-res LOSO arms (seed 0, stride 4, all GMT-kernel samplers with early = 0.5, taus (2, 1000))

| arm | h (K) | draws | 126 | 370 | 585 | mean ± sd | hard | typical | temp-9 | pr-6 |
|---|---|---|---|---|---|---|---|---|---|---|
| `kouprey` (LB 0.0439) | 0.6 | 81 | −0.0157 | 0.1228 | 0.1651 | 0.0907 ± 0.0772 | −0.0073 | 0.0922 | 0.1564 | −0.0078 |
| **`dibbler`** | 0.6 | 243 | −0.0133 | 0.1240 | 0.1671 | **0.0926** ± 0.0769 | −0.0045 | 0.0940 | 0.1583 | −0.0058 |
| `potoroo` | 1.2 | 243 | −0.0137 | 0.1199 | 0.1598 | 0.0887 ± 0.0742 | −0.0172 | 0.0906 | 0.1517 | −0.0059 |
| `markhor` | 2.0 | 243 | −0.0146 | 0.1146 | 0.1516 | 0.0839 ± 0.0713 | −0.0267 | 0.0862 | 0.1457 | −0.0089 |
| `quokka` | 0.4 | 243 | −0.0152 | 0.1227 | 0.1664 | 0.0913 ± 0.0774 | −0.0032 | 0.0925 | | |

- **More draws at the same kernel helps on every fold** (`dibbler` − `kouprey`: +0.0024 / +0.0012 /
  +0.0020). The precipitation indices fall to about their floor; the residual mean-level error is about
  1/86 of the variance, i.e. the error in the truth's own 86-y mean.
- **Wider kernels hurt the temperature indices** (FD most: far donors shifted in mean do not put the
  0 °C threshold in the right place) and do not help precipitation at 243 draws.
- **Split arm** (field-level: temperature donor from h = 0.6, separate pr donor from a wider kernel,
  `sampler.specs_from_split_draws`, plumbing verified bit-identical when the draws coincide). Its score
  can be composed exactly in distribution from the arms above, because no index mixes temperature and
  pr: with pr from h = 1.2 it is 0.0926, the same as `dibbler`. Not run separately.
- **h = 0.6 is the optimum at 243 draws** (0.4 → 0.0913, 0.6 → 0.0926, 1.2 → 0.0887). `dibbler` is the
  next submission candidate: +0.0019 over `kouprey`, positive on all three folds. Expected LB, from the
  ssp126/ssp370 bracket and the −0.01 offset: about 0.045–0.046 (a seed-noise-sized gain on the LB).
- **What this test says about the ceiling:** the analysis-only ceiling (smoothed truth) for the
  126/370 bracket is about 0.107. `dibbler` reaches about 0.055 there. The remaining gap is in the
  temperature indices (forced-response accuracy) and in ssp126, where the GMT emulator error matters
  most. Draw count and kernel width are now exhausted as levers.

### Shared-start anchor, fitted (ROGII "continue from the known prefix")

All scenarios branch from the same 2015 state of historical r1i1p1f1, so early SSP years share weather
(ruling 757634 allows same-calendar-year draws). Instead of the hand-set flat rule (0.5 on 2015–2017),
the share of draws on the m same-year donors is now derived (`sampler.anchor_correlations`,
`fit_anchor_decay`, `anchor_fracs`, `anchor_rule`):

- rho_t: agreement in year t between training scenarios' detrended (21-y running mean), per-cell
  standardized index anomalies, pooled over all 15 indices and cells, averaged over scenario pairs.
  Null: year t of A against year t' of B with |t − t'| ≥ 3 (same marginal statistics, no shared start).
- Fit rho_t = rho0 · r^t; years whose fitted rho is ≤ 2 null sd get 0.
- Optimal share f_t = m·rho_t / (1 + (m − 1)·rho_t). This minimizes the MSE of mu + f·bbar, with m
  exchangeable donors whose anomalies correlate rho with each other and with the truth.
- Fold-aware: in LOSO it is estimated from the 2 training SSPs only (m = 2); at test, from all 3 (m = 3).

Estimates: rho_2015 = 0.19–0.22 in every fold (null sd ≈ 0.06), rho_2016 ≤ 0.07 and later years at
chance level. So f_2015 = 0.33–0.37 (LOSO) / 0.434 (test), and 0 from 2016 on.

Evaluation: only 2015–2017 are recomputed. The draws for every later year are identical by
construction (asserted), and the remaining years are copied from `dibbler`. Plumbing check:
`dibbler-recheck` reproduced `dibbler` exactly (0.0926; −0.0133 / 0.1240 / 0.1671).

| arm | early rule | mean (seed 0) | − flat, 3 seeds × 3 folds (×1e-4) |
|---|---|---|---|
| `bongo` | none | 0.0920 | −5.8 (seed sd 0.5), 0/9 positive |
| `dibbler` | flat 0.5 × 2015–17 | 0.0926 | — |
| **`pangolin`** | fitted (2015 only) | **0.0931** (hard −0.0038, typ 0.0948) | **+5.1** (seed sd 0.2), 9/9 positive |

The fitted anchor is a small but robust gain (+0.0005; noise floor ≈ 0.00002 paired). Total over
`kouprey` at full res: +0.0024. Submission file: `outputs/roggi/full/pangolin_s0_n243/`, composed from
`dibbler` for 2018–2100 (draws verified identical).

## Part 4 — `saiga`: DETR-style donor-set decoder (2026-11-19)

Code: `src/climx/donor_detr.py` (model + exact expected-score loss), `scripts/run_saiga.py` (tables,
selection, deploy), `run_sampler.arm_probs` cfg `{"probs": "file"}` for exact evaluation. Added torch 2.11
(cu128, RTX 5090); uv also moved xarray 2026.9 → 2026.2 (the lite loader still works).

- Output = draw probabilities for the single sampler emulator (never index values). 9 GMT-match queries
  with anchors (offset δ, width s = 0.3, prior mass) whose joint mixture equals the 0.6 K kernel, plus 1
  shared-start query (prior share 0.5 on 2015–2017). A 2-layer decoder (d = 32) over a ±5-y forcing
  memory feeds zero-initialized heads: Δδ, Δlog s, Δexistence, and a tilt β over 6 candidate features
  (same year, calendar distance, historical flag, GMT-slope mismatch, SO2 mean and RMS mismatch).
  Init = `dibbler`, verified on every inner task (max |Δp| ≤ 7e-4, identical expected score).
- Loss = exact expected region nNSE of the realization mean (+ the variance of a 243-draw mean). It is
  computed from donor tables: every pool year rendered as the donor of every target year with its
  adjustment, indices on 1728 training cells (every 2nd row × every 16th column). No Hungarian matching
  is needed, because the set is scored directly on the metric.
- Fold protocol: inner pseudo-targets = the 2 training SSPs, each with pool = historical + the other one
  (emulator and patterns refitted without it). λ (deviation penalty) is chosen by cross-training between
  the two. The model trains on both and is deployed on the held-out SSP's own pool. The held-out truth is
  used only for the diagnostic below (expected score on the 1728 training cells; for `dibbler` this
  matches the exact LOSO score: 370 = 0.1253 vs 0.1240).

| fold | selected λ (cross gain) | held-out expected: `dibbler` | `saiga` | Δ |
|---|---|---|---|---|
| ssp126 | 1.0 (+0.0004) | −0.0137 | −0.0135 | +0.0001 |
| ssp370 | 1.0 (−0.0009) | 0.1253 | 0.1249 | −0.0004 |
| ssp585 | 1.0 (+0.0006) | 0.1676 | 0.1680 | +0.0004 |
| mean | | | | **+0.00003** |

Reading: plumbing is cleared (init reproduces `dibbler`; training scores rise, e.g. ssp126 inner
0.0933 → 0.0964). But every λ below 1 loses in cross-training (up to −0.028), and the largest λ was best
in all three folds, so whatever the decoder learns on one inner task does not transfer. Likely
mechanism: each inner task has a single-SSP pool and a GMT emulator fitted on one scenario, so the
learnable signal is that emulator's bias, which is much smaller at deployment. Below `pangolin`
(+0.0005 over `dibbler`), so not a submission candidate as is. Exact `full_loso` evaluation not run (the
expected-score diagnostic is ±0 vs `dibbler`). Next formulations (untested): freeze anchor positions and
widths so only the tilt and the start share can move; train inner tasks on true smoothed GMT; initialize
from `pangolin` instead of `dibbler`.

### `dhole`: frozen anchors, residuals only, initialized from `pangolin`

`run_saiga.py --frozen-anchors --init pangolin` (out `outputs/roggi/dhole`, cached `saiga` tables). The
anchor positions, widths and prior masses are fixed; only the residual tilt β (6 candidate features) and
the per-year start-share logit learn. The start-share prior is the fitted shared-start anchor, from one
fit per fold on its training SSPs: m = 1 same-year donor for the inner tasks (whose prior therefore
includes the pseudo-target's own truth through ρ, which makes the cross-check slightly optimistic about
the start share; X is never used), and m = 2 for deploy, where init = `pangolin` exactly.

| fold | λ (cross gain) | held-out expected: `pangolin` | `dhole` | Δ | 2015 share: prior → learned |
|---|---|---|---|---|---|
| ssp126 | 1.0 (+0.0003) | −0.0134 | −0.0131 | +0.0003 | 0.326 → 0.446 |
| ssp370 | 1.0 (−0.0000) | 0.1259 | 0.1259 | +0.0000 | 0.365 → 0.450 |
| ssp585 | 1.0 (+0.0001) | 0.1681 | 0.1682 | +0.0001 | 0.325 → 0.334 |
| mean | | | | **+0.00013** | |

Freezing the anchors removes most of the harmful freedom: the cross-check is now about 0 instead of
negative. The remaining gain is small and not negative on any fold. Much of it may come from raising
the 2015 share above the pooled-ρ formula, which weights all (index, cell) pairs equally rather than
as the metric does. Exact `full_loso` evaluation launched.
- **Exact full-res LOSO (seed 0, 243 draws):** `dhole` = 0.0935 ± 0.0770 (126 = −0.0124, 370 = 0.1246,
  585 = 0.1683; hard −0.0036, typical 0.0950) vs `pangolin` 0.0931 (−0.0127 / 0.1244 / 0.1677). That is
  +0.0004, positive on every fold (+0.0003 / +0.0002 / +0.0006), larger than the expected-score +0.00013.
  Unlike the early-year checks, the two arms' draws differ in every year, so this is not a paired
  comparison. The full-arm seed noise at full res is unmeasured (lite: 0.0001–0.0004), so the gain is
  within plausible draw noise.

### Leaderboard result: `pangolin` (2026-11-19 19:44 UTC)

Submission `58575121`: **public = 0.04631** (`kouprey` 0.04392, +0.0024). Rank 131 / 250 (unchanged; no
team sits between the two scores; #33 = 0.10356). The full-res LOSO predicted exactly this delta
(`pangolin` − `kouprey` = +0.0024), and the 126/370 bracket (0.0559) sits −0.010 above the LB, as for
`kouprey` (0.0536 vs 0.0439, −0.010). **The full-res proxy tracks the leaderboard in both level offset
and delta.**
