# ClimX bias audit — 2026-12-09 (v10 `idxfit_…prqd0.8c0.5x0.3_pen10_n729…`)

The question: either the leaders (0.105–0.125) exploit something our LOSO cannot see, or we carry a bias that LOSO hides.

**Short answer.** I found no large hidden bias.
- Most of the "LB ≈ mean(SSP1-2.6, SSP3-7.0) − 0.010" offset is explained: SSP2-4.5's forced signal is weaker relative to its noise than its warming level suggests.
- What remains (−0.004 to −0.007) is within 1–1.5 sd of the score noise from having a single truth run.
- The only fixable item with a cross-validated gain is small: about +0.0005 per fold, on GSL, through the `tas` field.
- Everything else either sizes at ≤ 0.0005 or does not transfer across folds.

All numbers use the stride-4 LOSO maps of v10 s0 (`outputs/idxfit/runs/<v10>/<fold>/pred_<fold>.npz`) against
`outputs/roggi/full_loso/truth_<fold>_stride4.npz`, with the same scorer (3-fold scores reproduce: 0.04702 / 0.18145 / 0.21914).
The analysis scripts are throwaway, in `/tmp/claude-1000/s/462485433618/scratchpad/s/` (a1–a15, pos, xc). Nothing was
submitted or committed. Index-level manipulations below are **sizing tools only, never submission methods**.

Ranked by estimated score impact:

| # | finding | effect (score) | fixable on daily fields? | cheapest confirming test |
|---|---|---|---|---|
| 1 | LB offset is mostly SSP2-4.5's lower signal fraction | explains ≈ 0.008 of the 0.010–0.012 offset; unexplained −0.004…−0.007 ≈ 1–1.5 × realization-noise sd | n/a (diagnostic) | none needed; use the predictor below as the LB proxy |
| 2 | GSL saturation leakage (cells saturated at 365 every year) | +0.0004 / +0.0006 / +0.0005 cross-validated (all 3 folds +); oracle ceiling +0.001–0.002 | yes, `tas`-only (`tas` feeds GSL alone) | `tas` floor/redraw in saturated cells, SSP1-2.6 screen |
| 3 | Deployment bank is ~1.5× denser at the same kernel width | likely ≤ 0.0005 (LOSO h-sensitivity ~0.001 over h 0.6–1.5) | yes (kernel width) | thinned-bank h sweep on SSP3-7.0 |
| 4 | Training-run noise leaks into predictions at region level | own-oracle ceiling +0.0036 / +0.0038 / +0.0054; in deployment it is diluted over 3 runs (favours us) | partly; earlier attempts tied | none new |
| 5 | Early-year shared state (2015–2016) | residual still holds part of it, but cross-validated transfer loses (−0.0000…−0.0010) | already exploited by the anchor | — |
| 6 | Amplitude: CSDI change overshoots ~40 % on all folds; WSDI/TXx undershoot 3–6 % | crude rescale loses; CSDI ceiling ≤ 0.001 | maybe (tasmin cold-tail warp) | `_tail` warp on tasmin only, SSP1-2.6 screen |
| 7 | Index code vs official xclim | ≈ 0 (thresholds identical on 361/365 days) | n/a | done |
| 8 | Test forcing file content | 0 (nothing beyond forcings) | n/a | done |
| 9 | Metric structure / stride-4 grid | 0 beyond #2; stride-4 keeps all 46 regions | n/a | done |

---

## 1. The leaderboard offset is mostly signal, not bias (diagnostic)

**Plain.** SSP2-4.5 sits at 62 % of the way from SSP1-2.6 to SSP3-7.0 in warming level. But its 86-year forced variance
relative to noise sits at only ~35–45 % of the way. That is the quantity the metric rewards. So the expected
score is well below the level-interpolation of 0.130 and also below mean(126, 370). Our LB is close to what the folds predict.

**Precise.**
- *Signal fraction.* Per cell and index, F = Var_t(pred) / (Var_t(pred) + σ²). Here σ² is the truth's interannual noise: variance of truth minus its 21-y running mean, ×21/20. F is averaged region-equal over land cells.
- *Predicting SSP2-4.5.* For SSP2-4.5, F uses the v10 SSP2-4.5 submission (stride-4 columns of the parquet), with σ² interpolated by level between the SSP1-2.6 and SSP3-7.0 truths (weight 0.62 on SSP3-7.0). Per index, the score is interpolated linearly in F between the SSP1-2.6 and SSP3-7.0 folds.
- *Where 245 falls.* F (126 / 245 / 370): FD 0.049 / 0.166 / 0.346, SU 0.097 / 0.259 / 0.467, TXx 0.059 / 0.242 / 0.456, WSDI 0.095 / 0.358 / 0.601.
- *Predicted score.* SSP2-4.5 is predicted at **0.1064**. Level interpolation gives 0.1301, and mean(126, 370) = 0.1142.
- *Validation.* Predicting SSP3-7.0 from SSP1-2.6 + SSP5-8.5 gives 0.1785 vs actual 0.1814 (−0.003). The method under-predicts on interpolation by ~0.003, so the SSP2-4.5 estimate is ≈ 0.106–0.109. The extrapolation checks are worse (585: 0.208 vs 0.219; 126: 0.022 vs 0.047) and are not used.
- *Comparison with the LB.* The LB 0.10183 file (v3a hybrid) has local mean(126, 370) ≈ 0.1137, so the offset is −0.012. Of that offset, ≈ 0.008 is explained, leaving −0.004…−0.007.
- *Noise floor for a single truth run.* Block bootstrap over years (7-year blocks over 2016–2099; 2015 and 2100 fixed; the same permutation for all cells, so spatial correlation is kept), with v10's prediction fixed: score sd **0.0048** (SSP3-7.0) and **0.0043** (SSP1-2.6), 24 replicates. This likely understates the noise, because decadal modes are only partly resampled.
- *Reading.* The residual offset is ~1–1.5 sd. LOSO is not hiding a deployment bias of more than ~0.005.
- *Leaders.* The truth's noise is common to all teams, so the leaders' +0.003…+0.023 is a real difference on this truth. It is not explained by anything this audit found in our pipeline.
- **What would change this reading:** a second LB file that differs from the first only in a component whose 3-fold delta is known. If its LB delta deviates from the local delta by more than ~0.003, there is a deployment-specific effect.

## 2. GSL saturation leakage — small, real, fixable through `tas` only

**Plain.** In ~2,150 land cells (tropics and the southern mid-latitudes), GSL is 365 in every year of every training
scenario. There, the truth's only variance is the 364-day year 2100, so the cell's whole grade depends on predicting exactly
365. About 2 % of the predicted cell-years come out slightly below 365. Some realizations contain a ≥6-day cold run that
the truth never has. These cells sit mostly at 25–60° S in 2015–2030, which points at cool historical donor years and
austral-winter cold spells. Each such dip costs a lot, because the truth variance there is only 0.0115 days².

**Precise.**
- *Where the deviation sits.* Truth GSL is 365 in every year 2015–2099 in 2181 / 2189 / 2226 valid cells per fold. Mean nNSE there is 0.979 / 0.964 / 0.951, and 98 % of the MSE comes from 2015–2099, not from 2100.
- *By period and latitude.* Mean |365 − pred| is 0.028 d in 2015–2030, 0.012 d in 2031–2060 and 0.003 d in 2061–2099 (SSP3-7.0). By latitude it is 0.051 d at 60–25° S and 0 at 10° S–25° N.
- *Oracle vs cross-validated gain.* The oracle ceiling (selection-biased: cells picked by the held-out truth) is 0.0010 / 0.0019 / 0.0022 summed over FD, SU, ID, TR and GSL. The **cross-validated** rule uses training information only. It selects cells saturated in 2015–2099 of BOTH training SSPs and sets them to 365 (2100: 364). It gives **+0.00042 / +0.00057 / +0.00051** (mean +0.0005), positive on every fold. GSL contributes +0.006…+0.008 to its own index score and TR +0.0001…+0.0005. FD, ID and SU add ~0. In 98.8–99.6 % of the selected GSL cells, the held-out truth is also saturated.
- *Mechanism (hypothesis, untested).* Mean-shift + log-scale warp of donor `tas` from 1950–2014 bank years keeps occasional winter cold spells below 5 °C.
- **Field-level fix within the rules.** Among the 15 indices, `tas` feeds GSL only, so a `tas` correction moves nothing else. Options:
  - (a) In cells where every training-SSP year 2015–2100 has GSL = 365, floor daily `tas` at 5 °C + ε. Check the 5 °C convention: xclim uses `>=` for the season and `<` for its end.
  - (b) Softer: in those cells, reject donor days that would create a ≥6-day `tas` < 5 °C run.

  This is a correction on daily fields, not index post-processing. It is targeted at an index threshold, though, so **ask the user before submitting it.**
- *Cheapest confirming test.* Add a `--gsl-floor` option to the idxfit renderer and screen it on SSP1-2.6. Expected gain ≈ +0.0004. For deployment, select cells saturated in all three SSPs.

## 3. Deployment bank geometry differs from every fold

**Plain.** SSP2-4.5 is surrounded by more and closer donor years than any held-out fold. The kernel width chosen on the
folds is therefore probably wider than deployment needs. Expect this to be worth little.

**Precise.** I fitted the Ĝ emulator (taus 2 / 1000, 21-y GMT target) on the training scenarios of each setup. The bank is 1950–2014 historical plus the training SSPs.

| setup | warming level (2061–80 − 2005–14) | donors within 0.25 K, median | n_eff at GMT h = 0.6 | mean \|E[donor Ĝ] − target\| at h = 0.6 |
|---|---|---|---|---|
| fold SSP1-2.6 | 0.93 K | 30 | 129 | 0.055 K |
| fold SSP3-7.0 | 1.82 K | 12 | 135 | 0.207 K |
| fold SSP5-8.5 | 2.15 K | 16 (min 0; 80 % of years bracketed) | 130 | 0.336 K |
| **deploy SSP2-4.5** | 1.48 K | 28 | **201** | 0.187 K |

- *Kernel width.* At the same h, deployment has ~1.5× the effective donors. Its first-order warp gap is similar to the SSP3-7.0 fold's. On the bias–variance trade-off, the deployment optimum h is narrower. The size is bounded by LOSO's h sensitivity: v9 h0.6 → h1kwarp is +0.0005, and h 0.6–1.5 spans ~0.001.
- *Which fold mimics SSP2-4.5.* In GMT density, SSP1-2.6. In bracketing and κ-interpolation, SSP3-7.0. No single fold matches.
- *κ.*
  - Deployment κ = 0.879 is interpolated between bracketing inner tasks (val 126: 0.859 at 0.88 K; val 370: 0.890 at 1.81 K).
  - The SSP1-2.6 fold's κ = 0.781 is extrapolated downwards, so the SSP1-2.6 fold half of the LB proxy is not deployment-like for κ.
  - Going from 1-SSP to 2-SSP inner fits raises the task κ by ≤ 0.01. That is ≈ ±0.0001 in score (126 sweep: κ 0.783 → 0.85 = −0.0005).
  - Ex-post check on the SSP3-7.0 fold: the slope of the smoothed truth change on the smoothed predicted change is 0.99–1.05 for FD, SU, ID, TR, TXx, TNn and WSDI, so κ is calibrated for interpolation.
- *Cheapest test (GPU).* On the SSP3-7.0 fold, thin the bank (every second training-SSP year) and run h ∈ {0.7, 1.0, 1.4} kwarp at 243. If the optimal h moves with density, rescale h for deployment by √(n_eff ratio).

## 4. Training-run noise leaks into the predictions (known; it favours deployment)

**Plain.** Each fold's prediction carries some of the other runs' weather luck at region scale. That luck is
anti-correlated with the held-out run's own luck. In deployment the luck of three runs is averaged instead of two, so this
hurts less on the LB than in LOSO.

**Precise.**
- *Leak signature.* Region-mean warmth-bias composite (pred − truth in truth-sd units; SU, TR, TXx, TNn, WSDI, GSL positive, FD, ID, CSDI negated): cross-fold correlations are −0.46 / −0.39 / −0.27. For the region × index mean bias, corr(own, mean of the other folds) is −0.55 / −0.64 / −0.49. **0 of 46 regions** show a same-sign bias above 0.1 sd on all folds.
- *Ceiling.* The own-fold oracle that removes region × index mean bias gives +0.0036 / +0.0038 / +0.0054. This is an upper bound and includes the truth's own region-mean noise.
- *Transfer test.* Transfer from the other two folds gives −0.0084 / −0.0067 / −0.0038, worse than the shuffled control (−0.0015 / −0.0010 / −0.0006): the sign of the leak model.
- Same picture at region × year-block, latitude band × year-block and index × year (all transfers ≤ shuffled control).

## 5. Early years: the shared 2014 state is already used

**Plain.** All scenarios start from the same end-2014 ocean and atmosphere. The truths therefore share some weather in 2015 and a little in 2016, and nothing after. v10's anchor already takes the part that can be transferred.

**Precise.**
- *Cross-scenario correlation.* For the detrended truth anomaly (cell level, land, mean of the 3 pairs), 2015: SU 0.36, WSDI 0.45, TR 0.27, TNn 0.27. 2016: 0.03–0.08. 2017–2060: |r| ≤ 0.03, except TR / WSDI ≈ 0.12 in 2022–2026, which is probably chance.
- *Gate #0.* Regress the held-out residual (truth − pred, sd units) on the mean of the other two SSPs' anomaly in the same year. Slopes are +0.34 (SU 2015) and +0.30 (SU 2016), against a spatially shuffled control of +0.14 / −0.02. All three folds are positive for SU / TR / WSDI in 2015–2016.
- *Transfer.* Fixed b = 0.25–0.5, at cell level or as region means, in 2015, 2016 or both, gives −0.0000…−0.0010 on every variant. ⇒ No headroom ≥ 0.0001.
- *Side artifact.* The SSP1-2.6 and SSP5-8.5 fold predictions show a −0.1 sd cold dip in 2016–2018 (land mean, all temperature indices) that the truth does not have. Size ≲ 0.0002.

## 6. Amplitude per index

Ex-post slope of the smoothed truth change on the smoothed predicted change (2015–2099, 21-y running means, vs 2015–2034):

| index | slope (126 / 370 / 585) |
|---|---|
| **CSDI** | 0.72 / 0.67 / 0.73 (prediction overshoots the decline, same sign on every fold) |
| WSDI | 1.05 / 1.04 / 1.06 |
| TXx | 1.03 / 1.03 / 1.05 |
| R95p | 0.97 / 1.01 / 0.98 |

- *Rescale test.* A crude cross-validated rescale of each index's predicted change about its 2015–2034 level loses on most fold × index pairs (CSDI −0.0013 / −0.0099 / −0.0149). The consistent sign does not convert into score in this form: **inconclusive**.
- *Ceiling.* CSDI's signal fraction is small (F 0.016–0.092; index score −0.010…+0.009), so its ceiling is ≲ 0.001.
- *Next formulation.* CSDI is a tasmin cold-tail spell index, so try the tail-specific tasmin warp (`_tail` / `_asym` on tasmin only). Do not try an amplitude knob.

## 7. Index-computation consistency (official `src/indices_xclim.py`, read from IPL-UV/ClimX, not executed)

- *Thresholds.* `_percentile_threshold` takes `ds_hist[var].sel(time=1961-01-01..1990-12-31)` from `historical_data_path` and applies `xclim.core.calendar.percentile_doy(window=5, per=q)`. Thresholds therefore come from the **truth** historical run, never from the submission. Our pipeline computes all indices (truth and prediction) with the same truth-derived thresholds, which is identical treatment.
- *Thresholds vs xclim.* I ran xclim 0.59.1 in a scratch venv on 240 random stride-4 land cells for the 1961–1990 base period. tx90 / tn10 / pr95 equal `thr_stride4.npz` to ≤ 1e-5 on day-of-year 3–363. Days 1, 2, 364 and 365 differ by a mean 0.038 K / 0.025 K / 0.08 mm (max 0.88 K / 6.2 mm). The cause is window-edge handling: xclim rolls over the contiguous 1961–1990 series, while ours wraps the day of year. The effect is on 4/365 of days of WSDI, CSDI and R95p, ≪ 1e-4 in score.
- *Annual reductions.* TXx, TNn and Rx5day are monthly (`freq="MS"`) and are annualised by max / min over months (`kaggle_submission.annualize_monthly_indices_to_yearly`), the same as ours. Rx5day's rolling sum is end-labelled across month boundaries, the same as ours.
- *Precipitation units.* R95p uses pr ×86400 → mm/day for both data and threshold, so the output is in mm. The tiny R95p in `sample_submission` is the organizers' climatology file, not the truth's units.
- *Other definitions.* CDD `<1`, CWD / SDII `>=1`, R10mm `>=10` match. GSL was already verified identical to xclim (experiments/tformer/JOURNAL.md, GSL CHECK 11:39).
- *Calendar.* The test axis is 31,389 contiguous days from 2015-01-01, so 2100 ends on Dec 30 (364 days), as in the training SSPs. 2014 also has 364 days. `cal364` drops day 365 of 2100, matching the truth. Donor years 2014 / 2100 used for 365-day targets pad Dec 31 with Dec 30 (negligible). No leap days (noleap).

## 8. Test forcing file — nothing beyond the forcings

`data/full/NorESM2-MM_r1i1p1f1_with_forcing_test_forcings_ssp245.nc` contains:
- *Dimensions:* forcing_scenario 1 (`'ssp245'`), time_year 86, time_month 1032, lat 192, lon 288, time 31389.
- *Variables:*
  - five GHG series (CO2, N2O, CH4, CFC11eq, CF2CL2 `_LBC`), annual, 1×86;
  - five monthly emission maps (BC_AX, BC_N, SO2, SO4_PR, OM_NI; 1×1032×192×288, molecules cm⁻² s⁻¹);
  - coordinates. `bounds` attributes point to `time_bnds` / `lat_bnds`, which are absent.
- *No target fields.*
- *Global attributes* are a byte-for-byte copy of the SSP1-2.6 training file (experiment_id `ssp126`, variable_id `huss`, the same tracking_id). They carry no information.
- *The cache* (`forcing_ssp245.npz`) keeps the annual means, SO2 + SO4_PR (SO4_PR is exactly 0.026 × SO2) and BC_AX + BC_N (duplicates).
- *What is dropped is the monthly cycle.* The seasonal shape is ±5–10 % with ≤ 3 % differences between scenarios (lite check), and the within-year share of emission variance is 3–6 %. This is negligible information. The lite `forcings_all.nc` holds the same four scenarios' forcings, nothing else.

## 9. Metric structure (official `rnNSE.py`, read)

- *Formula.* Per cell, R² = 1 − MSE / Var_t(truth), with population variance. A cell is valid if Var > 1e-6. Then nNSE = R² / (2 − R²), a cos-lat mean within each of the 46 AR6 land regions, a plain mean over regions, then a mean over the 15 indices. Our scorer is the same math.
- *Stride-4 grid.* The LOSO column subsample keeps **all 46 regions at every column offset** (smallest: 35 cells, vs 134 at full resolution). So it is unbiased up to sampling noise, and it does not drop small regions.
- *No other lever.* nNSE is monotone in each cell's own MSE, so the per-cell conditional mean stays optimal. The convexity of R²/(2 − R²) only adds a negligible risk-seeking term. Region-equal weighting is already used in our weights (κ, cohorts).
- *The one structural lever is near-constant cells.* The calendar-only cells (already exploited by `cal364`) and their remaining leakage (#2). Rare-event cells (truth variance 0.02–1, e.g. FD with one frost day in a decade) score ≈ 0 for any sensible prediction; the best possible there is ≈ 0, not 1.

## What I did not test (needs the GPU or daily renders)
- The `tas` floor itself (#2), at field level.
- The thinned-bank h sweep (#3).
- The tasmin tail warp for CSDI (#6).

Each is listed with its cheapest test above.
