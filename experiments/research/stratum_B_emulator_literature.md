# Stratum B: emulator literature, a hunt for untried techniques (2026-12-13)

This pass was read-only. Nothing was run, trained or submitted, and no downloaded code was executed. GitHub repositories were
not opened: the ForceSMIP method catalogue was read from its Journal of Climate supplement, which describes 30 methods, and
the code lives at `github.com/ForceSMIP/tier1-methods`. It builds on `emulator_sota.md` and `SYNTHESIS.md` (2026-12-02),
`IDEAS_2026-12-04{,b}.md`, `experiments/idxfit/{README,JOURNAL,PROBES_forcing,TIME_AXES}.md` and
`NEXT_STEPS_forcing_ideas.md`. Items already covered there are listed only when the literature adds a better variant.

## Plain answer first
- **The literature has no known technique that should move idxfit v13 by more than about 0.001 per fold.** Published daily
  and extreme emulators (MESMER-X/M/M-TP, STITCHES, PRIME, DiffESM, score-based diffusion, GCMagicc, ClimateBench entries)
  are all either already in the repo under another name, built for many-model or many-member data, or forbidden here
  (pretrained / multi-model).
- **The only literature that fits the measured error budget is "forced-response estimation from a single realization"**
  (ForceSMIP, dynamical adjustment, MESMER's global-variability term). v13's reducible error is mostly training-run
  internal variability leaking into the fitted forced response (error budget 2026-12-11: about 1/3 of the per-cell bias).
  That literature has several ways to absorb this leak that the repo has not tried. The repo has tried a per-run intercept
  (`_scnu`) and low-frequency EOF removal (`_lfeof`, `_lfeofs`).
- **The most useful cheap ideas:**
  - a "global-variability" nuisance column: the run's realized GMT minus Ĝ, as in MESMER and Deser & Phillips 2023;
  - physically defined variability-mode nuisance regressors (Niño3.4 lags, IPO, AMV from the run's own ocean tas), the
    recipe of ForceSMIP's MLR-Forcing;
  - run-balanced fit weights: the historical run is about 49 % of the fit rows;
  - averaging several forced-response estimators inside one emulator, which ForceSMIP finds beats any single method;
  - a seasonal-spline (not 12 independent months) response, from Haugen et al.
- **Expect each to be worth +0.0001 to +0.0005 per fold, if anything.** The total leak budget is about 0.001 to 0.0015 per
  fold, and the forced-response literature says decadal internal variability is exactly what single-realization methods
  cannot fully remove.

## Precise layer: why only the forced-response literature is relevant
- v13's error budget (JOURNAL 2026-12-11): the excess over noise is bias +0.003 to +0.004 and low-pass +0.002 to +0.005 per
  fold, both upper bounds. The bias maps anti-correlate across folds at r ≈ −0.4 against −0.5 predicted by pure internal
  variability (IV). So about 2/3 of the bias variance is the held-out run's own anomaly (irreducible) and about 1/3 is
  training-run anomaly absorbed by the forcing coefficients (reducible).
- Weather-side techniques (generators, copulas, surrogates, memory) cannot reach that term. The score uses
  realization-mean indices, more realizations are saturated (a − b/R fit), and shared timing is not detected
  (TIME_AXES.md). Only a better estimate of the per-cell forced response can.
- ForceSMIP (Wills et al., J. Climate 2026) is the benchmark for this. Its training data are 5 CMIP6 large ensembles,
  evaluated on held-out members and two unseen models. Finding: many method families are skillful, the best depends on
  variable and metric, ML is only marginally better than linear methods, and averaging across methods is the most robust
  choice (2024 poster, qualitative). No skill numbers could be retrieved: the main-text PDF returned 404, and the
  supplement holds only method descriptions and scorecards as figures.

## Sources
| # | title | link | year | what it contributed here |
|---|---|---|---|---|
| S1 | Wills et al., Forced Component Estimation Statistical Method Intercomparison Project (ForceSMIP), J. Climate, doi 10.1175/JCLI-D-25-0326.1, supplement | https://staff.cgd.ucar.edu/cdeser/docs/wills.forcemip.suppmat.jclim26.pdf ; code https://github.com/ForceSMIP/tier1-methods | 2026 | catalogue of about 30 single-realization forced-response methods: MLR-Forcing with Niño3.4 nuisance, RegGMST-LENSem, LFCA, SNMP-OF, LIM, EOF-SLR, Anchor-OPLS, UNet, RF; B-02, B-03, B-05 |
| S2 | ForceSMIP first-results poster (Jnglin Wills) | https://usclivar.org/sites/default/files/posters-confronting-2024/jnglinwills-robert-confronting-poster-force-smip.pdf | 2024 | "ML only marginally better than linear; best option is to average over multiple methods" (B-05) |
| S3 | Beusch, Gudmundsson & Seneviratne, MESMER, ESD 11, 139 | https://esd.copernicus.org/articles/11/139/2020/ | 2020 | local response = β_trend·T_glob,trend (LOWESS, 50 y) + β_var·T_glob,var, with T_glob,var the run's own GMT residual (AR(p)); a single run suffices for calibration (B-01) |
| S4 | Deser & Phillips, spurious Indo-Pacific connections from the global temperature residual method, GRL | https://staff.cgd.ucar.edu/cdeser/docs/deser.amv2.grl23.pdf | 2023 | a single run's GMT holds internal (IPO-dominated) variability; regress on the forced GMT and treat the residual separately (B-01) |
| S5 | Sippel et al., Uncovering the forced climate response from a single ensemble member using statistical learning, J. Climate 32, 5677 | https://www.osti.gov/pages/biblio/1609295 | 2019 | regularized dynamical adjustment: circulation explains about 83 % (T) / 78 % (pr) of European monthly winter variance per cell; forced estimate from 3–5× fewer members (B-02) |
| S6 | Sippel et al., Robust detection of forced warming…, Sci. Adv. 7, eabh4429; Székely et al., Robust detection and attribution under interventions (anchor regression) | https://pmc.ncbi.nlm.nih.gov/articles/PMC8535853 ; https://arxiv.org/abs/2212.04905 | 2021/2022 | fingerprints robust to IV amplitude; anchor regression with IV proxies as anchors (B-03) |
| S7 | Wills et al., Pattern recognition methods to separate forced responses from internal variability, J. Climate 33, 8693 | https://staff.cgd.ucar.edu/cdeser/docs/wills.forced_climate_reponse.jclim20.pdf | 2020 | LFCA / signal-to-noise maximizing patterns (B-10; reduced-rank already tried) |
| S8 | Haugen, Stein, Sriver & Moyer, Future climate emulations using quantile regressions on large ensembles, ASCMO 5, 37 (and Haugen et al. 2018 J. Climate) | https://ascmo.copernicus.org/articles/5/37/2019/ | 2019 | daily-temperature quantile regression with periodic seasonal splines (14 df) × long-term splines (6 df) + 18-df interaction; tails as exceedances over q0.1/q0.9 with 3-df seasonal + linear trend; "multi-fidelity" refit of intercept/trend only from one run (B-07, B-08, B-09) |
| S9 | Poppick, McInerney, Moyer & Stein, Temperatures in transient climates…, Ann. Appl. Stat. 10, 477 | https://arxiv.org/abs/1507.00683 | 2016 | observation-based simulation with emulated evolving temporal covariance (spectral) (B-15) |
| S10 | Castruccio et al., Statistical emulation of climate model projections based on precomputed GCM runs, J. Climate 27, 1829 | doi 10.1175/JCLI-D-13-00099.1 | 2014 | distributed-lag forcing response fitted across scenario runs (B-17; covered by `gslow`/`gfs`) |
| S11 | Alexeeff, Nychka, Sain & Tebaldi, Emulating mean patterns and variability of temperature across and within scenarios, Clim. Change 146, 319 | https://doi.org/10.1007/s10584-016-1809-8 | 2018 | pattern scaling trained on RCP8.5 → RCP4.5 (held-out scenario); mixed-effects model + GMT-dependent residual resampling (B-04, B-16) |
| S12 | Gavrilov et al., Forced response and internal variability… linear dynamical mode decomposition, Clim. Dyn. 62, 1783 | doi 10.1007/s00382-023-06995-1 | 2024 | ensemble LDM: forced/internal separation in small ensembles; degrades with strong decadal IV (B-11) |
| S13 | Mankovich, Gavrilov & Camps-Valls, PullbackDMDc: forced vs internal in single realizations with DMD with control | https://arxiv.org/abs/2607.18298 | 2026 | forcing as control input of a linear stochastic system; "matches or exceeds baselines" (qualitative) (B-11) |
| S14 | Switanek et al., Scaled distribution mapping, HESS 21, 2649 | https://hess.copernicus.org/articles/21/2649/2017/ | 2017 | QDM variant that scales rain-day frequency and event likelihood explicitly; better preserves raw change than QM / QDM / DQM (B-12) |
| S15 | François et al., Multivariate bias corrections: which benefits for which losses?, ESD 11, 537; Vrac & Thao, R2D2 v2.0, GMD 13, 5367 | https://esd.copernicus.org/articles/11/537/2020/ ; https://gmd.copernicus.org/articles/13/5367/2020/ | 2020 | MBCn / dOTC / R2D2 compared; temporal autocorrelation is the weak point; dOTC/MBCn barely change the rank structure (B-18) |
| S16 | Yiou & Jézéquel, Simulation of extreme heat waves with empirical importance sampling, GMD 13, 763 | https://gmd.copernicus.org/articles/13/763/2020/ | 2020 | analogue weather generator with exponential tilting toward hotter trajectories (B-13) |
| S17 | Yates et al., A technique for generating regional climate scenarios using a nearest-neighbor algorithm, WRR 39 | doi 10.1029/2002WR001769 | 2003 | k-NN resampling with biased weights (warmer/drier) (B-13) |
| S18 | Steinschneider & Brown, semiparametric multisite weather generator with low-frequency variability, WRR 49, 7205 | https://websites.umass.edu/hydrosystems/files/2017/05/Steinschneider-and-Brown-2013.pdf | 2013 | wavelet-AR annual signal steering Markov chain + k-NN daily resampling (B-14) |
| S19 | Schöngart et al., MESMER-M-TP, GMD 17, 8283 | https://gmd.copernicus.org/articles/17/8283/2024/ | 2024 | monthly pr from monthly T: gamma GLM, log link; trained on one member per ESM, tested on hist + SSP5-8.5 (B-20) |
| S20 | Mathison et al., PRIME, GMD 18, 1785 | https://gmd.copernicus.org/articles/18/1785/2025/ | 2025 | FaIR + monthly pattern scaling + weather generator → land impacts (nothing new for daily extremes) |
| S21 | Meinshausen et al., GCMagicc v1 (arXiv 2609.08383; EGUsphere-2026-5176) | https://arxiv.org/abs/2609.08383 | 2026 | MAGICC predictors (smoothed GMT, heat uptake, ERF parts) → HEALPix coarse-to-fine generator trained with energy score; held-out-model test under-predicts 2081–2100 warming by 0.46 ± 0.70 °C (B-21) |
| S22 | Bouabid, Souza & Ferrari, Score-based generative emulation of impact-relevant ESM outputs | https://arxiv.org/abs/2510.04358 | 2025 | monthly diffusion conditioned on GMST via pattern scaling; failure cases at seasonal regime shifts (B-21) |
| S23 | Bassetti et al., DiffESM | https://arxiv.org/html/2409.11601v1 | 2024 | monthly → daily diffusion (B-21; already in emulator_sota) |
| S24 | Pierini, Gudmundsson & Seneviratne, MESMER-X for extreme precipitation (EGU25-16962) | https://meetingorganizer.copernicus.org/EGU25/EGU25-16962.html | 2025 | conditional-distribution emulation of extremes. Index-level, so rule 1 forbids it |
| S25 | Watson-Parris et al., ClimateBench v2.0 | https://arxiv.org/abs/2610.04558 | 2026 | protocol only (fair CRPS, tiers); no new technique |
| S26 | Lütjens et al., internal variability and benchmarking DL emulators | https://arxiv.org/html/2408.05288v2 | 2024 | linear pattern scaling beats DL on 3 of 4 ClimateBench variables (already known) |
| S27 | Tebaldi, Snyder & Dorheim, STITCHES, ESD 13, 1557 | https://esd.copernicus.org/articles/13/1557/2022/ | 2022 | limits: cannot leave the archive's GMT envelope; already in repo |
| S28 | Link et al., fldgen, GMD 12, 1477 | https://gmd.copernicus.org/articles/12/1477/2019/ | 2019 | phase-randomized spatio-temporal surrogates (B-19) |
| S29 | Bouabid et al., FaIRGP | https://arxiv.org/abs/2307.10052 | 2024 | ClimateBench GP beats a plain GP on SSP2-4.5 spatial tas, thanks to spatial aerosol inputs (B-23) |

Not retrievable this pass: Tebaldi et al. 2020 (extreme indices, pattern scaling vs time-shift; OSTI timed out) and Herger
et al. 2015 (time-shift). Both methods are already covered by the donor kernel.

## Catalogue
Evidence grades:
- **A** = published, validated on a held-out scenario.
- **B** = published, validated on held-out members or models but not on a held-out scenario. This grade is added because
  most of the forced-response literature is validated that way.
- **C** = claim or qualitative.

"Claimed effect" quotes only numbers actually read this pass.

| id | technique | mechanism | claimed effect (number + protocol) | grade | applicability here | rule risk | source |
|---|---|---|---|---|---|---|---|
| B-01 | **Global-variability nuisance term** (MESMER gv / "forced-GMT residual") | Add the training run's own GMT residual r_t = GMT_t − Ĝ_t (raw annual and 21-y smoothed; per month if wanted) as extra columns of the per-cell monthly-mean (and anomaly-scale) response fit; set them to 0 at prediction. The local imprint of the run's global IV (IPO-dominated) then lands in the nuisance coefficients instead of in co2 / gaer / gslow. | MESMER: one run suffices to reproduce IC-ensemble statistics (qualitative); Deser & Phillips: using forced G removes spurious IPO aliasing (LE perfect-model, qualitative) | B | **yes**. Not tried: idxfit fits on Ĝ only. `_scnu` is a constant per run; `_lfeofs` uses EOFs of a Ĝ-orthogonalized residual, so overlap with k=1 is likely and must be measured. Cheapest of all: one column in the existing `--scen-nu` path. | none (fitted on training runs; nuisance dropped) | S3, S4 |
| B-02 | **Mode-index dynamical adjustment** (ForceSMIP MLR-Forcing) | Nuisance regressors built from each training run's own ocean tas: Niño3.4 at 3- and 6-month lags (EEMD-detrended in S1; here detrend against Ĝ), plus IPO (TPI) and AMV (N Atlantic minus global) indices, low-passed. Fit per cell with the forcing features, drop at prediction. Removes IV that the forcing coefficients would otherwise absorb, at both interannual and decadal scale. | Sippel 2019: circulation explains 78–83 % of monthly cell variance (CESM LE); MLR-Forcing in ForceSMIP "captures most temporal variance, biased sub-period trends" (qualitative) | B | **yes**. ClimX ships full-grid tas incl. ocean, so the indices can be computed for hist + SSPs. Distinct from `_lfeof` (data-driven EOFs of the residual, which v1 showed absorb forced misfit). These are physically fixed indices, made orthogonal to the forcing features within run. | none | S1, S5 |
| B-03 | **Anchor regression** for the forced response | Ridge fit with an extra penalty γ·‖P_A(y − Xβ)‖², where A = IV proxies (the B-02 indices, GMT residual). γ interpolates between OLS (γ=1) and full partialling-out of A (γ→∞). It is robust when the held-out run's IV differs in amplitude. | Sippel 2021: detection robust to doubled decadal IV (multi-model, perfect-model); Anchor-OPLS in ForceSMIP (no number retrieved) | B | **partial**. A smooth generalization of B-01/B-02 with one inner-tuned γ. Build only if B-01/B-02 show any inner signal. | none | S1, S6 |
| B-04 | **REML mixed-effects run terms** (random run-specific smooths) | Replace hand-tuned `_scnu` L / `_lfeof` s with a mixed model: y = Xβ + f_run(t) + ε, with f_run a penalized random smooth per run (factor-smooth, e.g. 3–5 df over the run, Ĝ-orthogonal), variance estimated by REML per cell-month (pooled per region). f_run is dropped at prediction. The data choose how much LF variance is IV, where the grid scans picked from ±4e-5-noise inner tasks. | Alexeeff 2018: mixed-effects pattern + residual model trained RCP8.5, emulates RCP4.5 (held-out scenario, qualitative); Castruccio 2014 similar | A (scenario hold-out, qualitative) | **partial**. Principled successor of `_scnu` / `_lfeofs`, which were flat to +0.0001. Main risk: confounding with forced differences between runs, since each run has its own forcing path. | none | S10, S11 |
| B-05 | **Multi-estimator averaging of the forced response** (inside one emulator) | ForceSMIP: averaging forced estimates from different method families beats the best single one. Here: monthly-mean coefficient table = mean of v13 per-cell ridge, `poolshr`, `_lfeofs`, B-01/B-02 fits. Renders once, a single generator. Estimation errors of different estimators are partly decorrelated, so the averaged parameter has lower variance. | Poster S2: "best option is to average over multiple methods" (held-out members + unseen models; no number retrieved) | B | **yes**, cheap once the fits exist. | **ask the user**. It averages *parameters* of one daily-field model, not index maps (rules 3/4 concern index maps), but it should be stated in release notes. | S1, S2 |
| B-06 | **Run-balanced / GLS fit weights** | The response ridge sees hist 165 rows + 86 per SSP, so hist (1850–2014, low forcing, aerosol era) is about 49 % of rows and its decadal IV / aerosol misfit weighs most (lfeof v1 found hist's LF residual is mostly forced misfit). Options: (a) equal total weight per run; (b) down-weight pre-1950 hist; (c) AR(1)-prewhitened GLS per cell. | MESMER-type calibrations weight scenarios (to verify in the MESMER docs); Grenander: OLS is asymptotically efficient for trend-like regressors, so (c) should give little | C | **yes**, one knob. Not found in JOURNAL/README (the bank start is a donor knob, not a fit-row weight). | none | S3 (+ textbook GLS) |
| B-07 | **Seasonal periodic-spline response** (Haugen) | Replace 12 independent month coefficient sets with periodic splines / harmonics in day-of-year (e.g. 5–7 df) × forcing features, plus a daily-continuous shift. Pools neighbouring months, so coefficient noise is lower than with 12 free months; removes month-edge steps (the repo's `--pr-tri` does this for pr only). | Haugen 2019: 14-df seasonal × 6-df long-term, interaction 18 df; jackknife SE about 10× smaller than ensemble-to-ensemble differences (perfect-model, LENS → single run, qualitative) | B | **partial**. Gain only if month-to-month coefficient noise is material. Gate: correlation of adjacent-month coefficient deviations vs a shuffled month order. Probes #3/#15 found no beyond-monthly phase signal, which bounds the shift part but not the noise part. | none | S8 |
| B-08 | **Tails as exceedances over bulk anchors** (Haugen) | Fit q0.1/q0.9 with the full model, then the extreme quantiles (0.01–0.05, 0.95–0.99) as exceedances with far fewer parameters (3-df seasonal + linear trend). Bulk change carries into the tail; the tail gets only a low-df correction. | Haugen 2019 (qualitative, perfect-model) | B | **partial**: a variant of `_tail`, `_tailtnc`, `_tqd`, `_tqdp`. The difference is the hierarchical parameter count, not pooling across cells. Expected only for TXx / TNn / CSDI / WSDI. | none | S8 |
| B-09 | Multi-fidelity recalibration | Keep the response *shape* from a pooled fit; re-estimate only intercept + temporal coefficient per cell from the single run. | Haugen 2019: approaches the full-LENS answer; coldest values stay under-warmed | B | **covered** by `--resp poolshr` (shrink toward a shared net) | none | S8 |
| B-10 | LFCA / SNMP forced subspace | Slowest-evolving patterns (LFCA) or S2N-maximizing patterns define the forced subspace; project onto it. | ForceSMIP: LFCA NLFP=1 at 70 % variance, skillful for T, not r² for pr (held-out models) | B | **covered / weak**: reduced-rank (`_rr`) and `_lfeof` tried; LFCA "errs on including decadal IV", the opposite of what is needed | none | S1, S7 |
| B-11 | Linear dynamical modes / DMD with control / LIM | Treat each run as a linear stochastic system x_{t+1} = A x_t + B f_t + noise; the forced part is the response to f (forcing as control). IV dynamics are explicit, so slow IV is separated from forcing by its dynamics, not its timescale. | Gavrilov 2024: beats pattern-recognition competitors (small ensembles, qualitative); PullbackDMDc 2026 "matches or exceeds baselines" (4 LEs, qualitative) | B/C | **partial, costly** (EOF space of 3 vars × 12 months; 4 runs). Only if B-01–B-04 show the leak is real and coherent. | none | S12, S13 |
| B-12 | Scaled distribution mapping for pr | QDM variant: scale wet-day frequency explicitly, apply relative changes to ranked wet amounts, adjust event likelihood with the ratio of model CDFs. | Switanek 2017: better preserves raw changes than QM, QDM, DQM (RCM, qualitative) | C | **partial**: `prqd` + `prqpool` already handle multiplicative quantile changes; pr indices are at the noise floor (precip oracle). Low value. | none | S14 |
| B-13 | Tilted analogue / k-NN resampling of days | Instead of (or before) warping, reweight donor *days* by exp(α·feature), with α set so weighted moments match the target (importance sampling, as Yiou; k-NN biased resampling, as Yates). | Yiou 2020: realistic heat waves at long return periods (qualitative) | C | **partial**: `--tilt` (year-level) was negative; a day-level tilt changes extremes more than means. Low priority. | none | S16, S17 |
| B-14 | Wavelet-AR low-frequency + k-NN weather generator | Simulate annual LF signal, steer Markov/k-NN daily resampling. | Steinschneider 2013 (qualitative) | C | **no**: LF memory cannot be timed to the truth; seqgen season memory was neutral | none | S18 |
| B-15 | Evolving temporal covariance (spectral transform) | Per-cell transfer function from scenario-dependent spectra applied to donor anomalies. | Poppick 2016 (perfect-model, qualitative) | B | **covered** by `_tar`, `_tiav`, `_tiavw` (neutral) | none | S9 |
| B-16 | GMT-dependent residual resampling | Resample fitted residuals with a variance that depends on GMT. | Alexeeff 2018 | A (qualitative) | **covered** (`_tiav`, donor bank) | none | S11 |
| B-17 | Distributed-lag / impulse-response per cell | Infinite-lag or Green's-function forcing response. | Castruccio 2014 | A (qualitative) | **covered** (`gslow`, `gfs`, per-feature windows probe #17) | none | S10 |
| B-18 | MBCn / dOTC / R2D2 joint mapping of (tasmax, tasmin, pr) | N-dimensional optimal transport or rotated QDM of donor fields to target marginals and dependence. | François 2020: dependence corrected, temporal autocorrelation weak; dOTC/MBCn barely change ranks | B (cross-validation on observations) | **partial / low**: probe #20 found the forcing-dependent copula change is carried by donors (≈0) | none | S15 |
| B-19 | Phase-randomized surrogates (fldgen, IAAFT) | New IV realizations with the same spectrum. | Link 2019 | B | **no**: realization count is saturated; real donors are better | none | S28 |
| B-20 | Monthly pr GLM on local temperature (MESMER-M-TP) | Gamma GLM, log link, pr | local T, residual with spatial correlation. | Schöngart 2024: trained on one member, tested on hist + SSP5-8.5 | A | **no**: donors keep T–pr co-variability; the monthly scale does not help | none | S19 |
| B-21 | Generative monthly / daily emulators (score-based diffusion, DiffESM, GCMagicc) | Learned conditional generators. | GCMagicc held-out model: 2081–2100 warming −0.46 ± 0.70 °C | B | **no**: diffgen and the AR GRU / transformer were worse; GCMagicc relies on multi-model / ERA5 training | GCMagicc / pretrained weights: **rule 5** | S21, S22, S23 |
| B-22 | ACE2 / ClimaX / NeuralGCM | AR or hybrid ML atmosphere. | — | — | **no**: pretrained weights are forbidden; as architectures, AR rollouts were far worse here | **rule 5** (weights) | (emulator_sota) |
| B-23 | GP emulators (ClimateBench GP, FaIRGP) | GP over forcing inputs, EOF outputs. | FaIRGP: ClimateBench GP beats a plain GP on SSP2-4.5 tas (held-out scenario) | A | **no new**: equivalent to kernel ridge; posterior-variance shrinkage already in `prqpoolsig` / `prqpoolsw` | none | S29 |
| B-24 | Time-of-emergence / S/N masking | Shrink change to 0 where S/N is below emergence. | — | C | **covered** (`prqpoolsw`, F1 Wiener idea); analysis-only otherwise | none | (Hawkins & Sutton 2012) |
| B-25 | Time-shift / epoch, STITCHES rate-aware | Donor windows by warming level (+ rate). | STITCHES: cannot leave the archive envelope | A | **covered** (donor kernels `kwarp`, `kwarpx`; rate probe #8 not detected) | none | S27 |

## Variants of what we already do that the literature does better
1. **Per-run nuisance (`_scnu`) → time-varying, physically identified nuisances (B-01, B-02) or REML-estimated run smooths
   (B-04).**
   - A constant per run cannot absorb a decadal anomaly that ramps in or out during the run. In the error budget the leak
     is time-varying: NEU/GIC sign flips between folds, and low-pass dominates 7/10 top cells on SSP3-7.0 and SSP5-8.5.
   - MESMER's T_glob,var term and ForceSMIP's MLR-Forcing (Niño3.4 lags as dropped regressors) are the published forms.
2. **LF-EOF removal (`_lfeof`, `_lfeofs`) → anchor regression (B-03) or mode indices (B-02).**
   - lfeof v1 failed because data-driven EOFs of the residual absorb forced misfit (aerosol era).
   - Fixed physical indices (Niño3.4, TPI, AMV) are orthogonal by construction to the forcing features, if detrended
     against Ĝ within each run, and cannot strip forced signal. Anchor regression adds one tunable γ in place of hard
     removal.
3. **Pooled shrinkage (`poolshr`, `prqpool`) → multi-estimator averaging (B-05).**
   - ForceSMIP's robust finding is that no single method dominates across variables and models.
   - Averaging parameter estimates from estimators with different error structures (per-cell ridge, regional net, mode-
     adjusted) reduces estimator variance. It does so without the bias of shrinking everything toward one prior.
4. **12 independent month tables → seasonal splines (B-07)**, and **flat tail responses → hierarchical exceedance tails
   (B-08)**, from Haugen et al. They estimate daily-temperature quantile changes from one run at reasonable noise by smoothing
   in season and using fewer tail parameters, not by pooling across cells.
5. **Equal row weights → run-balanced weights (B-06).** Pattern-scaling calibrations normally keep the long historical run
   from dominating the forced fit. idxfit's hist is about 49 % of rows and is where lfeof v1 found the forced misfit.
6. **QDM for pr → SDM (B-12).** This is the literature's improvement, but pr indices have no reachable headroom (precip
   oracle ≈ noise), so it ranks low.

## Shared Gate #0 for B-01 to B-06 (analysis, CPU, training scenarios only for selection)
For each fold, compute the change in the *predicted held-out monthly-mean field* that the variant induces, Δp = (β_variant
− β_v13)·φ_target. Regress the v13 held-out per-cell bias map (error budget 2026-12-11) on Δp, region-pooled. Use two
controls:
- Δp computed with the nuisance series time-shifted by ≥ 30 y (a plain shuffle is invalid for slow series, SYNTHESIS.md);
- Δp computed with the nuisance taken from another run.

Go to the rendered inner scan only if the slope is > 0 and above both controls on ≥ 2 of 3 folds. Use the held-out data for
the gate only, never for picking a knob. The knob is picked on rendered inner tasks (memory: inner change-MSE misranks).

## Ranked top 8 untried (plausible index-metric gain ÷ cost)
| rank | id | why | expected | cost |
|---|---|---|---|---|
| 1 | B-01 GMT-residual nuisance | one column through the existing `--scen-nu` code path; directly targets the IPO-type leak | +0.0001…+0.0005 / fold | hours |
| 2 | B-06 run-balanced fit weights | one knob; hist is about 49 % of rows | 0…+0.0003 | hours |
| 3 | B-02 mode-index nuisances (Niño3.4 lags, TPI, AMV) | physically fixed, Ĝ-orthogonal, cannot strip forced signal (lfeof v1's failure) | +0.0001…+0.0005 | 0.5 d |
| 4 | B-05 multi-estimator parameter averaging | ForceSMIP's robust lesson; fits mostly exist already | +0.0001…+0.0004 | 0.5 d + rule check |
| 5 | B-04 REML random run smooths | principled successor of `_scnu` / `_lfeofs`; removes the noisy L-grid choice | 0…+0.0004 | 1 d |
| 6 | B-07 seasonal-spline response | lowers month-table coefficient noise | 0…+0.0003 | 1 d |
| 7 | B-03 anchor regression | generalizes B-01/B-02 with one γ; build only if they show signal | 0…+0.0003 | 0.5 d after B-02 |
| 8 | B-08 Haugen exceedance tails | low-df tail response for TXx / TNn / CSDI / WSDI | 0…+0.0002 | 1 d |

Below these: B-11 (DMDc/LDM: costly, small ensembles are its weak spot), B-12 (SDM for pr), B-13 (day-level tilt).
Everything else is covered or not applicable / forbidden (B-19…B-22).

**Honest ceiling.** The sum of the whole leak budget is about +0.001 to +0.0015 per fold. Gains from B-01 to B-06 overlap,
because they attack the same leak, so their combined effect will be well below the sum of the rows. Per the protocol: screen
on SSP1-2.6, require 3 folds × 3 seeds paired against v13 (seed sd of the 3-fold mean ≈ 0.00003 at 729 realizations), and
make no verdicts from one fold.
