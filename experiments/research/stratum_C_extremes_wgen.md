# Stratum C: daily extremes, bias correction and weather-generator literature (research note, 2026-12-13)

Read-only. Nothing was run, trained or submitted, and no downloaded code was opened. Sources were checked at abstract or
record level through web search. Where a detail comes from memory of the full text and was not re-checked here, it is
marked *(recalled)*.

I read these first so as not to repeat them: `weather_features.md`, `SYNTHESIS.md`, `IDEAS_2026-12-04.md`,
`IDEAS_2026-12-04b.md`, `stratum_D_inventory.md`, plus the relevant parts of `idxfit/JOURNAL.md` (tdep, pr oracle,
lfeof/scnu) and `idxfit/PROBES_forcing.md`.

## 0. Plain answer first

- **Most of what this literature recommends, idxfit already does, often implicitly.**
  - Each realization is a set of *whole real donor years* drawn near the target's forcing. That keeps several things
    from the model's own output: the joint tasmax–tasmin–pr dependence (the goal of the multivariate methods MBCn, R2D2
    and dOTC), the within-year persistence (the goal of Markov chains and k-NN), and the forced change in both, as far
    as the donor bank brackets the target.
  - SSP2-4.5 sits inside the training forcing range, so the per-cell warp stays small, and so do the shape and
    persistence errors it could cause. The measurements agree: `_tqd`, `_tar`, `_tiav`, `_asym`, `_tail` and `_sdfix`
    were all null.
- **Precipitation is where the literature still offers a lever the pipeline does not have.** The bias-correction
  community treats *how often it rains* separately from *how hard it rains*: frequency adaptation, ISIMIP3BASD's
  trend-preserving dry-day frequency, Singularity Stochastic Removal (SSR), and PresRat's mean-preserving rescaling.
  idxfit's precipitation warp only multiplies donor amounts, so it can never turn a dry day into a wet one, and wet-day
  frequency moves only by scaling drizzle up or down across 1 mm. The precipitation oracle left about +0.0016 per fold
  (noise-corrected) on the table. The analog/prqd work recovered about a third to a half of it.
- **The second lever estimates the forced response better, rather than changing the generator.** Training-run
  internal variability leaks into the ridge fit (about ⅓ of the remaining bias, per the v13 error budget). Dynamical
  adjustment uses `psl`, which ClimX provides, to strip circulation-driven noise from the training targets before the
  fit. In the literature it roughly doubles the signal-to-noise of forced trends. The two related formulations tried
  so far (`_lfeof`, `_scnu`) used no circulation information, and both were null.
- **Expectation:** each idea below is worth ≤ +0.001 per fold, most likely +0.0002 to +0.0008. The temperature indices
  are at or near the internal-variability ceiling.

## 1. Answers to the five questions (precise layer)

### Q1. Bias correction that keeps extreme-index fidelity under a distribution shift
- **QDM** (Cannon 2015) preserves the model's relative change at *every* quantile. Plain QM can corrupt projected trends,
  and detrended QM (DQM) preserves only the change in the mean. Caveat from the same paper: even QDM changed 20-y return
  values by up to +140 % (DQM up to +240 %) where the raw GCM never exceeded +120 %. Tail treatment matters.
  idxfit's `prqd` is a QDM-type map (8 quantile lines in φ).
- **ISIMIP3BASD** (Lange 2019) is parametric and trend-preserving. It is approximately trend-preserving for all quantiles,
  respects bounds, and treats values beyond thresholds (pr below the wet-day threshold) separately. *(recalled)* The
  simulated trend in the *probability* of those values is transferred, then the amounts are mapped. That is the piece
  idxfit lacks (C-02).
- **Frequency adaptation** (Themeßl 2012) and **SSR** (Vrac 2016) exist because QM on amounts alone cannot raise the
  wet-day frequency when the source is too dry.
  - SSR replaces zeros with random sub-threshold values, maps them, then re-thresholds.
  - The known weakness: which dry days become wet is chosen at random, ignoring autocorrelation. That damages CWD and
    CDD.
- **PresRat** (Pierce 2015) adds a final rescaling so the change in *mean* precipitation is preserved. QDM alone does
  not guarantee this. In the same study, QM and CDF-t altered the GCM's mean signal by up to 2 °C and 30 % points.
- **CDF-t** (Michelangeli 2009) maps the future CDF by transforming the historical one. idxfit's ridge quantile lines in φ
  are already a parametric CDF-t (C-05).
- **Multivariate methods** keep the inter-variable dependence: MBCn (Cannon 2018), R2D2 (Vrac 2018) and dOTC (Robin 2019).
  - Per François et al. 2020, none of them fixes temporal structure. Their output has weaker temporal dependence than the
    reference.
  - Per Zscheischler 2019, univariate QM can *worsen* compound-hazard estimates.
  - For idxfit this is mostly moot. Per-variable monotone warps of real days keep the donor's rank copula, which is
    exactly what R2D2 does by construction.
- **Threshold counts and mean vs variance shifts** (Katz & Brown 1992). For events more than ~1 sd from the mean,
  exceedance frequency is more sensitive to the scale than to the location, increasingly so for rarer events.
  - For ClimX: FD/ID/SU/TR in cells where 0/20/25 °C is a *tail* threshold respond to the scale and tail.
  - Where the threshold sits near the median (0 °C in mid-latitude winter), the mean dominates and counts respond
    almost linearly.
  - Fixed thresholds also saturate (0 or 365 days). The relationship is S-shaped, and a linear-in-φ quantile warp
    represents it only through the donors.

### Q2. Known CMIP-class responses of ETCCDI indices, and what a mean/amplitude/quantile-shift emulator misses
| response | evidence | does idxfit miss it? |
|---|---|---|
| Temperature extremes (TXx, TNn) warm faster than GMT over most land | Li et al. 2021 (CMIP6); Seneviratne et al. 2016 (regional extremes ≫ global mean); AR6 Ch. 11 Fig. 11.3 / 11.A.1 | No. The per-cell ridge on φ carries a per-cell slope. |
| Coldest days warm faster than the median, so winter variability contracts at mid/high latitudes | Rhines et al. 2017 (coldest days ×~4 the median trend, N. America obs); Holmes et al. 2016 (winter mid-latitude variability ↓, high latitudes and tropics ↑; summer variability ↑ over most land) | A mean + symmetric-scale warp misses the asymmetry. In idxfit the donors near the target's forcing carry it, and `_qd`/`_tail`/`_tailtnc`/`_tqd` were null. A residual remains only under extrapolation (SSP5-8.5). |
| Heavy precipitation scales at about Clausius–Clapeyron | Kharin 2013 (~6 %/°C CMIP5); Li 2021 (~7 %/°C CMIP6); Pfahl 2017 (thermodynamics uniform, dynamics regional, with decreases over subtropical oceans and the Mediterranean) | No. PROBES #5: NorESM q99 +3.1 %/K GMT, Rx1day +4.1 %/K; local-CC scaling "equivalent to the global fit". |
| Dry days increase regionally (up to +30 d/yr) and drive the mean pr change | Polade et al. 2014 | Partly. The multiplicative pr warp cannot create wet days (C-02/C-03). |
| Summer persistence rises (P(warm spell > 2 wk) +4 pp at 2 °C) | Pfleiderer et al. 2019 | No for SSP2-4.5. Whole donor years at near-target GMT carry it, and `_tar` was null. |
| Relative change grows with event rarity, non-linearly in warming | Fischer & Knutti 2015 | Barely. Above the top quantile line (0.995) the ratio is extrapolated flat. Small (C-38). |
| Fixed-threshold saturation: FD → 0, SU/TR → 365; percentile indices saturate in the tropics | Zhang et al. 2011 (index definitions) | Handled by `_gslfloor`/`_sutrfloor` (screening-only rule flag, see pitfalls). |
| Forced response pattern agrees across models; the local disagreement is internal variability | Fischer et al. 2014 | This is the error budget's conclusion too: per-cell level error is mostly the truth run's own internal variability. |

### Q3. Temporal structure (WSDI, CSDI, CDD, CWD)
- **k-NN day resampling** (Rajagopalan & Lall 1999; Buishand & Brandsma 2001; Yates 2003 scenario-conditioned k-NN with
  Mahalanobis distance) keeps lag-1 structure and can create multi-day totals beyond the historical maximum (Beersma &
  Buishand 2003). **Whole-year donors keep strictly more.** idxfit measured a season-shuffle cost of 0.0007–0.0010 per fold
  that a day- or season-level resampler would pay.
- **Markov or GLM occurrence chains with forcing-dependent transitions** (Chandler & Wheater 2002; Wilks 2012). The
  donors inherit the transitions at the target's forcing. The mvx/seqgen `_mkv` occurrence edits were worse.
- **Weather-regime / analog generators** (Yiou 2014 AnaWEGE; Steinschneider et al. 2019 NHMM regimes plus a CC-scaled
  thermodynamic module; Steinschneider & Brown 2013 wavelet-AR + Markov-k-NN + QM). They split dynamic from
  thermodynamic change. For a whole-year resampler the dynamic part is already inherited. Their useful idea here is the
  *estimator* side (C-31), not the generator.
- **Key fact for the index-mean target:** indices are annual, so E[index_t] depends only on within-year structure.
  Dependence *between* years (tas lag-1-year r ≈ 0.25–0.34) does not enter the realization mean. Independent donor years
  per target year cost nothing.

### Q4. Which estimator of E[index] maximizes nNSE against one truth realization
- **Setup.** Write the truth as y_t = f_t + e_t: the forced part plus the internal part, Var e_t = σ_t².
  - For a prediction p_t: E_e[SSE] = Σ_t (p_t − f_t)² + Σ_t σ_t².
  - SST is fixed by the truth, so max E[NSE] ⇔ min Σ(p_t − f_t)², i.e. p_t = E[index_t | forcing].
  - nNSE = 1/(2 − NSE) is monotone in NSE. The expected-nNSE maximizer differs from this only through the spread of
    SSE over truths, which p barely controls.
- **Decomposition** (Gupta et al. 2009): NSE = 2αr − α² − β_n², with α = σ_pred/σ_obs, r the correlation and β_n the
  bias in obs-sd units.
  - For a given r the optimum is α = r < 1. The best prediction has *less* year-to-year variance than the truth.
  - The realization mean does this automatically. A single realization (α ≈ 1) scores about 2ρ − 1 − … and is strictly
    worse.
  - So never add interannual variance back to the mean prediction.
- **Finite R.** p_t = f̂_t + ē_t with Var ē = σ²/R, which gives score ≈ a − b/R. This matches idxfit's measurements
  (b ≈ 0.06–0.07; 729 → 2187 gains +0.00003–0.00005). R is saturated.
  - Variance reduction (stratified/systematic donor allocation, antithetic ranks) buys ≈ 1.3× effective R at best
    (mvx), worth ≤ +0.00003.
- **Shrinkage.** Field-level shrinkage of the *forced response parameters* toward a prior (James–Stein / Wiener /
  pooled) is a modelling choice inside the field generator. It does not post-process index maps, so it is allowed
  under rule 2.
  - Never shrink the *weather*: daily anomaly variance or the spread across realizations. Count and extreme indices are
    non-linear in it (Jensen), and shrinking it biases E[index].
  - idxfit already runs κ, poolshr, prqpool and eb8. Per the inner-MSE memory, choose such knobs by rendered score,
    never by change-MSE.
- **How large an ensemble.** Milinski et al. 2020: estimating the *forced response* needs far fewer members than
  estimating variability. The bottleneck here is not R but the **one training run per scenario** that the forced fit
  sees. That is why estimator-side methods (C-31) are the remaining Q4 lever.

### Q5. Nonstationary quantile regression and extreme-value-informed field generation
- **Quantile regression of daily temperature on forcing** (Haugen et al. 2018, 2019) gives continuous-in-season QR lines
  and emulates by mapping residuals through the QR change. This is what idxfit's `qd`/`tqd` already are (null).
  - Monotone composite QRNN (Cannon 2018) would make that non-linear and non-crossing. The pooled non-linear net gate
    was negative.
- **Parametric tails for daily pr.** Options are the EGPD (Naveau 2016: one law for low, moderate and heavy amounts,
  no threshold choice), or a nonstationary GPD tail inside CDF-t (Kallache 2011, XCDF-t, GPD parameters on covariates).
  - Use: forcing-dependent warping of daily amounts above the top quantile line. This is field-level.
  - **Rule risk:** OK if fitted to *daily* exceedances (POT) of the fields. **Breaks rule 1** if a GEV is fitted to annual
    maxima (TXx, TNn, Rx1day are index values) and the fields are then warped to hit it. That is MESMER-X's formulation
    (Quilcaille 2023), which emulates the index distribution directly. It is an analysis tool only.
- **Learned daily generators** (DiffESM, Bassetti 2024) report heat-wave, dry-spell and intensity statistics at about
  inter-realization error. In this project every ML generator scored below the resampler.

## 2. Catalogue

Evidence grade: **A** = peer-reviewed and quantitatively shown for the claimed property in its own setting. **C** =
conceptual, indirect, or not shown for ETCCDI-index fidelity. "Applicability" is judged against idxfit v13 (whole
donor years in a least-warp kernel, per-cell ridge warp, prqd pr quantile lines, R = 729–2187).

| id | technique | mechanism | indices targeted | claimed effect | grade | applicability | rule risk | link |
|---|---|---|---|---|---|---|---|---|
| C-01 | Quantile delta mapping (QDM) | Apply the model's relative (pr) / additive (T) change at each quantile to the reference series | Rx5day, R95p, SDII, R10mm, TXx/TNn | Preserves change in all quantiles; QM and DQM corrupt the tail trends | A | yes, **in use** (`prqd`); temperature `qd` null | ok | https://doi.org/10.1175/JCLI-D-14-00754.1 |
| C-02 | ISIMIP3BASD trend-preserving parametric QM with threshold handling | Parametric QM that transfers the simulated trend in mean, variance, bounds and *(recalled)* the probability of values beyond thresholds (dry days), then maps the amounts | R10mm, SDII, CWD, CDD, R95p; TXx/TNn via bounds | Trend preserved across quantiles; extremes adjusted more robustly than ISIMIP2b | A (method) / C (indices) | **yes, partial**: idxfit has no separate wet-day frequency line; port only the frequency-trend transfer at 1 mm | ok | https://gmd.copernicus.org/articles/12/3055/2019/ |
| C-03 | Frequency adaptation / Singularity Stochastic Removal (SSR) | Let QM create wet days: zeros get sub-threshold values, are mapped, then re-thresholded | R10mm, SDII, CWD, CDD | Corrects occurrence and intensity together; SSR "good compromise" | A | **yes, partial**: needed if the target is wetter than the donor; pick the converted days by sub-threshold amount or adjacency to wet days, not at random (SSR's autocorrelation flaw) | ok | https://doi.org/10.1002/2015JD024511 ; https://doi.org/10.1007/s10584-011-0224-4 |
| C-04 | PresRat (mean-ratio preservation after QM) | Final multiplicative factor so the change in mean pr equals the model's | SDII, R95p (totals) | QM and CDF-t shifted the mean signal by up to 30 % points; PresRat preserves it | A | partial: only if the intensity line of C-02/C-03 drifts the mean | ok | https://doi.org/10.1175/JHM-D-14-0236.1 |
| C-05 | CDF-t | Future local CDF = transform of the historical CDF through the large-scale CDF change | all marginal (M) indices | Matches QM in validation; handles nonstationarity | A (method) | no: idxfit's φ-ridge quantile lines are a parametric CDF-t | ok | https://doi.org/10.1029/2009GL038401 |
| C-06 | Detrended QM vs inflation (variance-scaling QM) | Correct the mean only, or use regression plus noise, instead of inflating variance | TXx, Rx5day trends | QM-as-downscaling amplifies strong trends of maxima | A | pitfall for `exp(S·Δφ)` scale terms; κ already damps | ok | https://doi.org/10.1175/JCLI-D-12-00821.1 |
| C-07 | MBCn (N-dimensional pdf transform) | QDM marginals, then iterative random rotations to match the full joint distribution | compound T–pr; TXx/WSDI on dry spells | Beats univariate QM and other MBCs, often by a large margin | A | no: donor days keep the joint law; only the forced copula change matters, and donors near the target's forcing carry it | ok | https://doi.org/10.1007/s00382-017-3580-6 |
| C-08 | R2D2 rank resampling | Reorder corrected marginals by the ranks of a reference day (pivot conditioning) | inter-variable and inter-site dependence | Restores dependence in 2- to 3012-d settings | A | no: idxfit already *is* rank-preserving warping of real days | ok | https://doi.org/10.5194/hess-22-3175-2018 |
| C-09 | dOTC (dynamical optimal transport correction) | Transfer the model's change in the *joint* distribution by optimal transport | joint tasmax–tasmin–pr | Multivariate QM extension for the nonstationary case | A (method) / C (indices) | partial: only for large warps (SSP5-8.5 extrapolation); ≈ 0 for SSP2-4.5 | ok | https://doi.org/10.5194/hess-23-773-2019 |
| C-10 | DTR-based correction (tas/tasmax + DTR, not tasmax and tasmin separately) | Correct DTR directly so the ordering and extremes are physical | TXx, TNn, SU, TR, FD, ID | More accurate daily extremes; no negative DTR | A | already tried (probe #2 v1–v6, `_dtrpen`): ≤ +0.0003, null | ok | https://doi.org/10.5194/hess-16-3309-2012 |
| C-11 | Scale vs location sensitivity of exceedances | Exceedance frequency beyond ~1 sd depends more on the scale than on the mean, more so for rarer events | FD, ID, SU, TR in tail-threshold cells; TXx, TNn | Theory, with worked examples | A | diagnostic: says *where* scale or shape errors cost; shape/scale arms null, shape oracle +0.0011 | ok | https://doi.org/10.1007/BF00139728 |
| C-12 | Temperature extremes warm faster than GMT / TNn faster than the median (asymmetric tails) | Per-cell, per-quantile slopes on GSAT | TXx, TNn, CSDI, FD | CMIP6: land extremes > GMT; obs: coldest winter days ×~4 the median | A | covered: per-cell slopes plus near-target donors; `_tail`/`_tqd`/`_tailtnc` null | ok | https://doi.org/10.1175/JCLI-D-19-1013.1 ; https://doi.org/10.1175/JCLI-D-16-0363.1 |
| C-13 | Forced change of daily temperature variability | Thermal-advection-driven change of synoptic variability (winter mid-latitudes ↓; summer land ↑) | TXx, TNn, WSDI, CSDI, threshold counts | Robust across CMIP5 over large regions | A | covered: donors at matched forcing; `_sdfix`/`_tiav` null; PROBES #6 not detected in NorESM interannual sd | ok | https://doi.org/10.1175/JCLI-D-14-00735.1 |
| C-14 | Clausius–Clapeyron scaling of the heavy-pr tail | Tail quantiles ∝ exp(α·ΔT_local) with regional dynamic modifiers | Rx5day, R95p, SDII | ~6–7 %/°C globally (CMIP5/6) | A | no: PROBES #5 equals the global fit (NorESM q99 +3.1 %/K GMT) | ok | https://doi.org/10.1038/nclimate3287 ; https://doi.org/10.1007/s10584-013-0705-8 |
| C-15 | Dry-day count change drives the mean pr change | Occurrence moves separately from intensity | CDD, R10mm, SDII, CWD | Up to +30 dry d/yr (Mediterranean, C. America) in CMIP5 | A | motivates C-02/C-03; NorESM forced occurrence change small (seqgen 12-10: regional corr 0.94, rmse ≈ noise) | ok | https://doi.org/10.1038/srep04364 |
| C-16 | Persistence increase with warming | Weaker storm tracks and soil-moisture feedback lengthen spells | WSDI, CDD, CWD | P(warm spell > 2 wk) +4 pp (2–6) at 2 °C | A | covered by whole-year donors; `_tar` null | ok | https://doi.org/10.1038/s41558-019-0555-0 |
| C-17 | Rarity-dependent non-linear probability gain | Relative change grows with event rarity and with warming | TXx, Rx5day, R95p | 75 % of moderate hot extremes attributable at present, non-linear growth | A | small: only the flat extrapolation above q0.995 is exposed (see C-38) | ok | https://doi.org/10.1038/nclimate2617 |
| C-18 | k-NN day resampling | Resample the next day from the k nearest neighbours of today's state vector | spells (WSDI, CDD, CWD), Rx5day | Keeps lag structure; produces totals beyond the historical record | A | no: whole-year donors keep more; season shuffle costs 0.0007–0.0010 per fold | ok | https://doi.org/10.1029/1999WR900028 ; https://doi.org/10.1029/2001WR000291 |
| C-19 | Scenario-conditioned k-NN (Mahalanobis, weighted toward the target's statistics) | Bias the neighbour weights toward a target climate shift | all | Generates scenario ensembles without parametric assumptions | A (method) | covered by the least-warp kernel; the `--tilt` variant was negative | ok | https://doi.org/10.1029/2002WR001769 |
| C-20 | Semiparametric WG: wavelet-AR low frequency + Markov-k-NN + QM shift | Low-frequency driver, k-NN weather, QM for long-term change | all; low frequency for TXx/TNn | Multisite, multivariate, climate-stress ensembles | A (method) / C (indices) | no: same architecture as idxfit; low-frequency structure does not enter E[index] | ok | https://doi.org/10.1002/wrcr.20528 |
| C-21 | Regime-based WG with separate thermodynamic module (CC scaling, warming) | NHMM regimes + block bootstrap + copula; thermodynamic change applied on top | Rx5day, R95p, T indices | Range of CC scalings and elevation-dependent warming | A (method) / C (indices) | partial/no: the regime frequency change is inherited from donors; high cost | ok | https://doi.org/10.1029/2018WR024446 |
| C-22 | Circulation-analogue WG (AnaWEGE) | Day-to-day analogues of psl, continuity constraints | TXx, TNn, spells | Small biases in quantiles and autocorrelation; reproduces hot summers and cold winters | A (method) | no for generation (donors already real); its psl machinery feeds C-31 | ok | https://doi.org/10.5194/gmd-7-531-2014 |
| C-23 | STITCHES (GSAT-window matching, incl. rate) | Recipe of archive windows matched on GSAT level and rate | all (high-frequency multivariate) | No stitching artefacts in most models/variables; cannot extrapolate beyond the archive | A | partial: rate-aware kernel never run, but PROBES #8 found rate at equal Ĝ not detected → ≈ 0 | ok | https://doi.org/10.5194/esd-13-1557-2022 |
| C-24 | Conditional-mean estimator / NSE decomposition | E[SSE] = Σ(p − f)² + Σσ²; NSE optimum α = r < 1 | all | Under MSE-type criteria the conditional mean is optimal; NSE rewards under-dispersed predictions | A | yes, **in use** (realization mean); implication: never inflate the mean's interannual variance | ok (realization mean of one emulator is the allowed op) | https://doi.org/10.1016/j.jhydrol.2009.08.003 |
| C-25 | Ensemble-size requirements | Forced response needs fewer members than variability | all | Size depends on the quantity and the tolerated error; ~10 to ~50 members in MPI-GE examples | A | R already saturated (b/R spent at 729) | ok | https://doi.org/10.5194/esd-11-885-2020 |
| C-26 | Variance-reduced realization allocation (systematic/stratified donor draws, antithetic ranks) | Lower Monte Carlo variance of the realization mean at fixed R | all | Standard Monte Carlo result; mvx antithetic ≈ 1.3× effective R | C | yes but ≤ +0.00003 | ok if all draws come from one pipeline (750174, 748292) | (own measurement, mvx) |
| C-27 | Field-level shrinkage of forced-response parameters (James–Stein / Wiener / pooled prior) | Shrink noisy per-cell change toward a prior | pr-6, CSDI (low SNR) | Bias–variance trade on estimation noise | A (statistics) / C (here) | largely done (κ, poolshr, prqpool, eb8, shr); select by rendered score only | ok on fields; **breaks rule 2** if done on index maps | https://doi.org/10.1080/01621459.1975.10479864 |
| C-28 | Signal-to-noise / forced-pattern filtering (LFCA-type) | Find the patterns with the highest forced-to-internal variance ratio and project training targets on them | all | Separates forced responses in ensembles and observations | A (method) | tried in spirit (`_lfeof` v1/v2): null on held-out | ok | https://doi.org/10.1175/JCLI-D-19-0855.1 |
| C-29 | Per-run nuisance intercepts in the forced fit | Absorb each run's slow anomaly | all | — | C | tried (`_scnu`, `_scnuw`): null | ok | (own) |
| C-30 | Time-shift / warming-level pattern of extremes | Index change as a function of the GSAT level, scenario-independent | TXx, TNn, Rx5day | Robust scaling of regional extremes with GSAT / cumulative CO2 | A | covered (kernel on Ĝ, ridge on φ); index-on-GMT only as analysis (rule 1) | ok for fields; **breaks rule 1** if index values are output | https://doi.org/10.1038/nature16542 |
| C-31 | **Dynamical adjustment of training targets with psl** (constructed circulation analogues or regularized regression on psl) | Remove the circulation-explained part of each training run's monthly temperature (and pr) anomalies *before* the forced-response fit, so less internal variability leaks into the per-cell coefficients | TR, SU, FD, ID, TNn, WSDI, CSDI (the cells with level/trend error); pr indices secondary | Removing internal dynamics about doubles the S/N of temperature trends (Deser 2016); forced response from 3–5× fewer members, or one (Sippel 2019) | A (forced-trend estimation) / C (indices) | **yes**: psl is ClimX training data; targets the "⅓ of bias is training-run leak" of the v13 error budget; differs from `_lfeof`/`_scnu` by using circulation | ok: psl is ClimX data; acts on fit targets; fields stay donor days | https://doi.org/10.1175/JCLI-D-18-0882.1 ; https://doi.org/10.1175/JCLI-D-15-0304.1 |
| C-32 | Nonstationary quantile regression of daily temperature | QR lines in season × forcing; emulate by mapping residuals | TXx, TNn, threshold counts | Captures sd and skewness change in a 50-member CESM | A | covered (`qd`, `tqd`): null | ok | https://doi.org/10.1175/JCLI-D-17-0782.1 ; https://doi.org/10.5194/ascmo-5-37-2019 |
| C-33 | Monotone composite QRNN (non-crossing non-linear quantiles) | One network for all quantiles, monotone in the covariate | pr tail, Rx | Non-crossing non-linear quantile regression for rainfall extremes | A (method) | no: the pooled non-linear net gate was negative | ok | https://doi.org/10.1007/s00477-018-1573-6 |
| C-34 | EGPD for daily pr (whole range, no threshold) | Parametric law G(H_ξ(x/σ)) with σ, ξ in φ | Rx5day, R95p, SDII | Joint fit of low/moderate/heavy amounts | A | partial: as the tail model above q0.995 only (C-38) | ok if fitted to daily amounts | https://doi.org/10.1002/2015WR018552 |
| C-35 | XCDF-t (nonstationary GPD inside CDF-t) | GPD tail with covariate-dependent parameters, transferred by CDF-t | Rx, R95p | Beats QM and CDF-t at some stations | A | partial (same as C-34) | ok (daily POT) | https://doi.org/10.1029/2010JD014892 |
| C-36 | GEV on annual maxima driving the fields (MESMER-X-style) | Conditional GEV of TXx/Rx1day on GSAT, fields warped to match | TXx, TNn, Rx1day/Rx5day | Spatially resolved index emulation | A (as an index emulator) | **no** | **breaks rule 1** (predicts index distributions; warping fields to hit them is index prediction by another route) | https://doi.org/10.5194/esd-14-1333-2023 |
| C-37 | Diffusion monthly→daily generator (DiffESM) | 3-D diffusion conditioned on monthly means | heat waves, dry spells, intensity | Errors ≈ inter-realization differences | A (own ESM) | no: all ML generators here were below the resampler | ok if trained on ClimX only | https://doi.org/10.1029/2023MS004194 |
| C-38 | **Tail extension above the top pr quantile line** (GPD/EGPD ratio growing with rarity) | Replace the flat q0.995 ratio for donor days above it with a φ-dependent tail ratio (C-34/C-35), fitted on daily POT exceedances, pooled per region | Rx5day, R95p (dominated by the top days), SDII | Literature: relative change grows with rarity (C-17) | C | yes, small; gate first | ok (daily POT); **breaks rule 1** if fitted on annual maxima | (C-17, C-34, C-35) |
| C-39 | Wet-day-percentile index artefacts | R95p-type indices on wet-day percentiles mix frequency and intensity change | R95p, SDII | Wet-day percentile indices "should not be used" for impact assessments when frequency changes | A | pitfall: R95p fidelity needs the wet-day *frequency* right (supports C-02/C-03) | — | https://doi.org/10.1007/s10584-016-1669-2 |
| C-40 | BC sensitivity by index class | Duration indices (CDD, heat waves) and R95ptot are the most sensitive to bias adjustment | CDD, WSDI, R95p | Changes in percentile indices are less affected than duration indices | A | pitfall/priority signal: spell and total indices are where field-level corrections act most | — | https://doi.org/10.1002/2015JD024411 |

## 3. Known pitfalls

1. **Plain or variance-inflating QM inflates trends in extremes** (Maraun 2013; Cannon 2015: DQM up to +240 % in 20-y
   return-value change). Any new tail term needs an amplitude check, and the `_ampmsb`-style attenuation slope is the
   right tool for it.
2. **Univariate correction breaks joint and temporal structure.** Correcting tasmax and tasmin separately can invert
   their order (Thrasher 2012). Univariate QM can worsen compound hazards (Zscheischler 2019). No MBC fixes temporal
   structure (François 2020). idxfit avoids most of this by warping real days monotonically. Any new per-variable map
   must keep tasmin ≤ tas ≤ tasmax and must not reorder days.
3. **Stochastic wet-day creation (SSR, frequency adaptation) picks the converted dry days at random**, which shortens dry
   spells and fragments wet spells. That costs CDD and CWD. Convert the dry days with the largest sub-threshold amounts,
   or those next to wet days.
4. **R95p and SDII mix frequency and intensity** (Schär 2016). A pure intensity map that ignores the forced change in
   wet-day frequency mis-scales both.
5. **Duration and total indices are the most sensitive to any field correction** (Dosio 2016). Screen spell-index
   deltas first.
6. **Cross-validation cannot detect improper bias correction** (Maraun 2017). Here: inner tasks misrank damping knobs.
   Decide by held-out rendered score, 3 seeds, paired.
7. **Shrink parameters, never the weather.** Shrinking daily anomaly variance or the realization spread moves E[count]
   and E[max] (Jensen). Averaging fields before computing indices is banned.
8. **Extreme-value fits on annual maxima are index fits** (rule 1), even when the output is then "rendered" into fields.
   Parametric tails are acceptable only when fitted to *daily* field values.
9. **Index-threshold floors** (`_gslfloor`, `_sutrfloor`) are field edits written to hit an index threshold. They are
   already flagged as screening-only without the user's approval. Do not extend that pattern to new thresholds (0 °C
   FD/ID, 1 mm) without the same flag.
10. **Percentile thresholds have base-period artefacts** (Zhang 2005: in-base exceedance inflated without bootstrap).
    Not an issue for 2015–2100 scoring, because all scored years are out of base. Verify that the official code takes
    tn10/tx90/R95 thresholds from the 1961–1990 *truth*, not from our fields.
11. **Normalizing by reference-period variance overstates variability change** (Sippel 2015). This matters if
    variability-change gates standardize by a base-period sd.

## 4. Ranked shortlist (plausible gain ÷ cost; none is a verdict)

| rank | id | idea | why | cheapest gate | expected / cost |
|---|---|---|---|---|---|
| 1 | C-02 + C-03 | Explicit wet-day frequency line at 1 mm (logit P(pr ≥ 1 mm) per cell-month in φ, prqpool-style prior), with dry→wet conversion by sub-threshold rank and QDM on wet amounts | only remaining lever with a measured oracle (+0.0016 pr, ~½ unclaimed); multiplicative prqd cannot create wet days | rerun the pr oracle with **frequency only** (intensity slope fixed at 1) and **intensity only**, 21-y and noise-corrected, 3 folds | ≤ +0.0005 / 1 d |
| 2 | C-31 | Dynamical adjustment of training targets with psl (ridge on regional psl EOFs, same month; psl first detrended on φ so forced circulation change is kept) | targets the measured training-run leak; uses information `_lfeof`/`_scnu` lacked | per cell-month R² of the forced-fit residual on psl EOFs, with a block-shuffled control; then Gate #0: does (fit on adjusted − fit on raw) correlate with v13's held-out level error map, against a cell-permutation null? | ≤ +0.001 / 1–1.5 d |
| 3 | C-04 | PresRat-style mean-ratio restoration after #1 | keeps SDII and R95p totals consistent once frequency moves | ensemble vs ridge-predicted change of mean pr in held-out dumps | ≈ +0.0001 / 0.25 d (only with #1) |
| 4 | C-38 | φ-dependent pr tail beyond q0.995 (pooled GPD/EGPD on daily POT) | flat top ratio understates the rarity-dependent change | dumps: change of (top-day / q0.995) ratio, sim vs truth, per region, 3 folds | ≤ +0.0002 / 0.5 d |
| 5 | C-11 | Threshold-anchored levels at 0/20/25 °C (F4 of IDEAS_b), used only where the threshold is a tail threshold | Katz–Brown: tail thresholds respond to the scale, which the moment warp sets globally | F4's dump check (interpolated vs rendered crossing frequency) restricted to tail-threshold cells | ≤ +0.0003 / 1 d |
| 6 | C-26 | Systematic/stratified donor allocation across realizations | free variance reduction | paired 729 run, same seeds | ≤ +0.00003 / 0.25 d |
| 7 | C-09 | dOTC-style joint-change transfer for large warps | helps only SSP5-8.5 extrapolation, not deployment | none worth running before 1–5 | ≈ 0 for SSP2-4.5 |
| 8 | C-23 | STITCHES rate-aware kernel | PROBES #8: rate not detected | — | ≈ 0 |

## 5. Source list
- Cannon, Sobie & Murdock 2015, J. Climate 28:6938 (QDM): https://doi.org/10.1175/JCLI-D-14-00754.1
- Lange 2019, GMD 12:3055 (ISIMIP3BASD): https://gmd.copernicus.org/articles/12/3055/2019/
- Themeßl, Gobiet & Heinrich 2012, Clim. Change 112:449 (frequency adaptation): https://doi.org/10.1007/s10584-011-0224-4
- Vrac, Noël & Vautard 2016, JGR 121:5237 (SSR): https://doi.org/10.1002/2015JD024511
- Pierce et al. 2015, J. Hydrometeor. 16:2421 (PresRat): https://doi.org/10.1175/JHM-D-14-0236.1
- Michelangeli, Vrac & Loukos 2009, GRL 36:L11708 (CDF-t): https://doi.org/10.1029/2009GL038401
- Maraun 2013, J. Climate 26:2137 (inflation): https://doi.org/10.1175/JCLI-D-12-00821.1
- Maraun et al. 2017, Nat. Clim. Change 7:764 (process-informed BC): https://doi.org/10.1038/nclimate3418
- Cannon 2018, Clim. Dyn. 50:31 (MBCn): https://doi.org/10.1007/s00382-017-3580-6
- Vrac 2018, HESS 22:3175 (R2D2): https://doi.org/10.5194/hess-22-3175-2018
- Robin et al. 2019, HESS 23:773 (dOTC): https://doi.org/10.5194/hess-23-773-2019
- François et al. 2020, ESD 11:537 (MBC benefits/losses): https://doi.org/10.5194/esd-11-537-2020
- Zscheischler, Fischer & Lange 2019, ESD 10:31: https://doi.org/10.5194/esd-10-31-2019
- Thrasher et al. 2012, HESS 16:3309 (DTR-based BC): https://doi.org/10.5194/hess-16-3309-2012
- Katz & Brown 1992, Clim. Change 21:289: https://doi.org/10.1007/BF00139728
- Dosio 2016, JGR 121:5488 (BC and ETCCDI indices): https://doi.org/10.1002/2015JD024411
- Schär et al. 2016, Clim. Change 137:201 (percentile pr indices): https://doi.org/10.1007/s10584-016-1669-2
- Zhang et al. 2005, J. Climate 18:1641 (percentile-index inhomogeneity): https://doi.org/10.1175/JCLI3366.1
- Zhang et al. 2011, WIREs Clim. Change (ETCCDI indices): https://www.geos.ed.ac.uk/~ghegerl/assets/WIRES_index.pdf
- Sippel et al. 2015, GRL 42:9990 (variability pitfalls): https://doi.org/10.1002/2015GL066307
- Li et al. 2021, J. Climate 34:3441 (CMIP6 annual extremes): https://doi.org/10.1175/JCLI-D-19-1013.1
- Kharin et al. 2013, Clim. Change 119:345 (CMIP5 extremes, ~6 %/°C): https://doi.org/10.1007/s10584-013-0705-8
- Pfahl, O'Gorman & Fischer 2017, Nat. Clim. Change 7:423: https://doi.org/10.1038/nclimate3287
- Seneviratne et al. 2016, Nature 529:477: https://doi.org/10.1038/nature16542
- IPCC AR6 WG1 Ch. 11, Fig. 11.3 (TXx vs GSAT) and 11.A.1 (TNn): https://www.ipcc.ch/report/ar6/wg1/figures/chapter-11/figure-11-3/
- Rhines et al. 2017, J. Climate 30:1139: https://doi.org/10.1175/JCLI-D-16-0363.1
- Holmes et al. 2016, J. Climate 29:2221: https://doi.org/10.1175/JCLI-D-14-00735.1
- Fischer & Knutti 2015, Nat. Clim. Change 5:560: https://doi.org/10.1038/nclimate2617
- Fischer et al. 2014, GRL 41:8554: https://doi.org/10.1002/2014GL062018
- Polade et al. 2014, Sci. Rep. 4:4364: https://doi.org/10.1038/srep04364
- Pfleiderer et al. 2019, Nat. Clim. Change 9:666: https://doi.org/10.1038/s41558-019-0555-0
- Rajagopalan & Lall 1999, WRR 35:3089: https://doi.org/10.1029/1999WR900028
- Buishand & Brandsma 2001, WRR 37:2761: https://doi.org/10.1029/2001WR000291
- Yates et al. 2003, WRR 39:1199: https://doi.org/10.1029/2002WR001769
- Steinschneider & Brown 2013, WRR 49:7205: https://doi.org/10.1002/wrcr.20528
- Steinschneider et al. 2019, WRR 55:6923: https://doi.org/10.1029/2018WR024446
- Yiou 2014, GMD 7:531 (AnaWEGE): https://doi.org/10.5194/gmd-7-531-2014
- Wilks 2012, WIREs Clim. Change 3:267 (WG review II): https://doi.org/10.1002/wcc.167
- Tebaldi, Snyder & Dorheim 2022, ESD 13:1557 (STITCHES): https://doi.org/10.5194/esd-13-1557-2022
- Gupta et al. 2009, J. Hydrol. 377:80 (NSE decomposition): https://doi.org/10.1016/j.jhydrol.2009.08.003
- Milinski, Maher & Olonscheck 2020, ESD 11:885: https://doi.org/10.5194/esd-11-885-2020
- Efron & Morris 1975, JASA 70:311 (Stein shrinkage): https://doi.org/10.1080/01621459.1975.10479864
- Deser, Terray & Phillips 2016, J. Climate 29:2237 (dynamical adjustment): https://doi.org/10.1175/JCLI-D-15-0304.1
- Sippel et al. 2019, J. Climate 32:5677 (statistical-learning dynamical adjustment): https://doi.org/10.1175/JCLI-D-18-0882.1
- Wills et al. 2020, J. Climate (forced-pattern recognition): https://staff.cgd.ucar.edu/cdeser/docs/wills.forced_climate_reponse.jclim20.pdf
- Haugen et al. 2018, J. Climate 31:8573: https://doi.org/10.1175/JCLI-D-17-0782.1 ; Haugen et al. 2019, ASCMO 5:37: https://doi.org/10.5194/ascmo-5-37-2019
- Cannon 2018, SERRA 32:3207 (MCQRNN): https://doi.org/10.1007/s00477-018-1573-6
- Naveau et al. 2016, WRR 52:2753 (EGPD): https://doi.org/10.1002/2015WR018552
- Kallache et al. 2011, JGR 116:D05113 (XCDF-t): https://doi.org/10.1029/2010JD014892
- Quilcaille, Gudmundsson & Seneviratne 2023, ESD 14:1333 (MESMER-X): https://doi.org/10.5194/esd-14-1333-2023
- Bassetti et al. 2024, JAMES 16:e2023MS004194 (DiffESM): https://doi.org/10.1029/2023MS004194

Unverified details (would need the full text): ISIMIP3BASD's exact dry-day frequency-transfer step; AR6's numeric TNn
scaling factors at high latitudes; the DOIs for Buishand & Brandsma 2001, Wills et al. 2020, Sippel 2019 pages and
Cannon 2018 SERRA (assembled from records, not opened).
