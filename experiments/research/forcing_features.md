# Forcing / emission feature engineering — literature vs. what we already use

*2026-12-02. Desk research plus a read of the code. Nothing was run. Links come from memory (DOIs/arXiv IDs);
check any you cite in a writeup.*

## Plain summary
Most of the standard forcing tricks are **already in our stack**: log-CO2, a Myhre-style GHG forcing, a two-timescale
(fast 4 y / slow 100 y) global-temperature emulator `Ghat` (`emulate.GmtEmulator`), `log1p` saturation on aerosol, and
local SO2/BC/OM. The literature tricks we **have not used** are mostly about **where** and **how fast** things act:
(1) give each cell the *fast* and *slow* parts of warming as separate predictors, not just their sum;
(2) say *which region* the aerosol comes from (Asia vs Europe/N. America), using whole-field aerosol patterns (EOFs)
rather than the emissions in the cell itself;
(3) give precipitation its own *forcing-driven fast term*, separate from warming.
One rule-hygiene item: `ghg_forcing` uses **fixed literature coefficients** (5.35, 0.036, 0.12). That is grey, so refit them on ClimX.

**The main limit (stated once).** We have 4 training trajectories, and every global forcing in them rises or falls
smoothly over time, so global features are almost collinear. A new *global* feature helps only where it **diverges
between scenarios** (aerosol timing, CH4 in SSP3-7.0, rate of warming). SSP2-4.5 lies mostly *between* SSP1-2.6 and
SSP3-7.0, so expect small gains. Gate #0 below will show whether there is any signal before anything gets built.

## Terms
- **Pattern scaling**: field(cell) ≈ a(cell) + b(cell)·GMT. A single pattern cannot represent responses that depend on the
  time scale or the forcing agent.
- **Fast/slow response (Held 2010; Geoffroy two-layer)**: T = T_fast + T_slow. T_fast is the mixed layer (τ ≈ 4 y). T_slow is the
  deep ocean (τ ≈ 100–300 y) and has a *different spatial pattern* (more Southern Ocean / N. Atlantic warming, weaker land–sea contrast).
- **Impulse response / Green's function**: x(t) = Σ_k ∫ G_k(s)·F_k(t−s) ds. With exponential kernels this is our `_exp_filter` bank.
- **Hydrological fast/slow split (Andrews 2010)**: ΔP = η·ΔT − κ·F_atm. Absorbing forcings (CO2, BC) heat the atmosphere and
  suppress precipitation *before* any surface warming. GMT-only scaling cannot represent this term.
- **Gate #0**: regress the current model's residual on the candidate, after partialling out the predictors already used
  (Frisch–Waugh), and compare against a **time-structure-preserving null**. Use a circular year-shift of ≥30 y, or swap the
  candidate between scenarios. An i.i.d. row shuffle is too lenient for autocorrelated series because it inflates significance.

## Standard gate #0 recipe (cheap, CPU, no training)
Residuals r(year, cell) = truth − current best qshift reconstruction, from the existing LOSO predictions of all 3 folds.
Targets: annual and seasonal (DJF/JJA) means of tas, tasmax, tasmin, plus annual pr and the per-year 95th percentile of wet-day pr.
Statistic: cos(lat)-weighted mean over cells of partial R², compared with 200 circular-shift nulls. Report it per AR6 region
and on the hard cohort (`experiments/roggi/hard_cells_full_stride4.json`). Pass condition: partial R² clearly above the
null 95th percentile **on the held-out years**, not in-sample.

## Candidates, ranked by expected value / cost

| # | Name | Mechanism | Formula from our inputs | Feeds | Indices hit | Rule |
|---|---|---|---|---|---|---|
| 1 | **Fast/slow warming as separate per-cell predictors** | Slow (deep-ocean) warming has a different pattern from fast warming. `gslow` filters the *response*, which is not the slow *component* | From the fitted `GmtEmulator`: Tf = c_f·EF(F_ghg,4)+c_af·EF(SO2,4), Ts = c_s·EF(F_ghg,100)+c_as·EF(SO2,100) (the box sums Ghat already contains). Codes `tf`,`ts` in place of g/gslow | qshift, mvx marginals, tformer (add as tokens) | TXx, TNn, SU, TR, FD/ID via mean shift; GSL at high lat | allowed (structure; coefficients fitted on ClimX) |
| 2 | **Regional aerosol aggregates (Asia vs EU/NA vs rest)** | The same emission has different remote effects depending on its source region (Persad & Caldeira 2018; Shindell & Faluvegi 2009). The scenarios differ mainly in *Asian* SO2 timing | A_R(t) = log1p(Σ_{c∈R} coslat_c·SO2_c(t) / mean_train), for R ∈ {E+S Asia: 60–150°E, 0–50°N; EU+NA: 130°W–40°E, 25–70°N; rest}. Same for BC. Use the **full-grid** emissions from `data/full/*.nc` (the cache holds land cells only, so shipping SO2 is lost) | qshift (global cols, per-cell coef), mvx, tformer tokens | Tas-based indices in the Asian monsoon and N. Hemisphere mid-latitudes; pr indices (monsoon: Rx5day, R95p, CDD) | allowed |
| 3 | **Precip fast-forcing term** | ΔP = η·ΔT − κ·F_abs. The CO2/BC fast term is negative globally and has its own land pattern (PDRMIP: Samset 2016). Today pr scales with g/rg | Add raw **unfiltered** F_ghg (= `F_ghg` with ClimX-fitted weights, see #6) and gBC as predictors **for pr quantiles only**. Optional local term: EF(log1p(bc_c),1) | qshift pr / mvx pr marginals | SDII, R10mm, CDD, CWD, R95p, Rx5day | allowed |
| 4 | **SO2 emission-map EOFs (ClimateBench input)** | Low-dimensional *spatial* aerosol modes carry non-local influence. Baselines use the first 5 EOFs of the SO2 and BC maps | Build the matrix M(year, cell) = log1p(SO2/mean) over training rows (hist + train SSPs, coslat-weighted), SVD on training rows only, then project SSP2-4.5 onto the same EOFs. PC_1..5(t) become global columns. **Must be recomputed per LOSO fold** | qshift, tformer tokens | same as #2 | allowed (only ClimX forcing is used) |
| 5 | **Rate / transient term** | Fast warming: land runs ahead of ocean and the Southern Ocean lags (transient pattern; Armour 2013) | dG = (Ghat_t − Ghat_{t−10})/10 (it exists in `global_features` but is not in `raw_predictors`), or Ghat − EF(Ghat,100). Collinear with #1, so try one or the other | qshift | TXx, SU, TR (land contrast) | allowed |
| 6 | **Refit the forcing functional form** | ERF ≈ a·ln(C/C0) + b·(√M−√M0) + c·(√N−√N0) + d·CFC (Myhre 1998; Etminan 2016 adds overlap terms). Today a, b, c are fixed literature values | Fit a–d inside `GmtEmulator` against ClimX GMT, i.e. separate design columns per gas instead of the pre-summed `F_ghg`. Ridge penalty is needed: CH4/N2O are collinear | Ghat (all models) | all, through Ghat (SSP3-7.0 CH4 path) | **grey → allowed after the fix**: fixed external coefficients count as "parameters not fitted on ClimX" |
| 7 | **State-dependence hinges** | Sea-ice/snow loss saturates high-latitude winter warming (pattern effect, nonlinear in GMT). `g2` is a global curvature only | h_k = max(0, Ghat − κ_k) for 2–3 knots κ fitted on training data, per-cell coefficients, ridge | qshift, mvx | FD, ID, TNn, CSDI, GSL (high latitudes) | allowed |
| 8 | **Distance-weighted / advected aerosol** | Aerosol travels ~1000 km downwind, mostly eastward in the mid-latitudes | E_L(c) = Σ_{c'} exp(−d(c,c')²/2L²)·w_east(Δlon)·SO2_{c'}, then log1p; choose L ∈ {500, 1500} km by gate #0. Full grid; precompute once | qshift `aer` replacement | local Tmax/Tmin indices in emission regions; pr indices | allowed |
| 9 | **Saturating ACI transform with fitted scale** | Twomey saturation: ERF_aci ∝ −ln(1 + Q/B) (Stevens 2015). We fix B = the historical mean | Grid B ∈ {0.1, 0.3, 1, 3}× mean per species. Pick B by LOSO, not by the LB | qshift, Ghat | small; aerosol regions | allowed |
| 10 | **Integrated forcing (TCRE / committed warming)** | Deep-ocean heat ∝ ∫(F − λT)dt. Cumulative CO2 *emissions* are not given (only concentrations), so the forcing integral is the closest proxy | I(t) = Σ_{s≤t} F_ghg(s), or a τ = 300 y box | Ghat, qshift | slow-pattern cells; weak | allowed; **extrapolation risk on SSP5-8.5** |
| 11 | **Land–sea / seasonal-amplitude features** | Land/ocean warming ratio ≈ 1.5 (Sutton 2007; Joshi 2008); seasonal amplitude changes (Dwyer 2012) | Probably **redundant**: `rg` already carries regional land T, and qshift has per-month coefficients (E = 12·4·L). Gate only | — | — | allowed |
| 12 | **Volcanic-year handling (data, not a feature)** | Historical eruptions cause cooling with no forcing input, so they bias the hist fit | Flag years where (GMT_true − Ghat) < −2σ, found from ClimX alone, then down-weight those rows or add a 0/1 column that is set to 0 at inference | Ghat, qshift | TNn/FD bias in the hist calibration | allowed if the years are detected from ClimX (do **not** hard-code an external eruption list: grey) |

EF(x, τ) is the exponential filter `_exp_filter`. "mean_train" is the mean over training rows of the *current fold*.

### Notes on cost and risk
- #1, #5, #6 and #7 change only global columns or Ghat, so they cost minutes on CPU. #2, #4 and #8 need one pass over the full-grid emission
  NetCDF. Precompute them per fold (honest only under the split they were built against; this matters for #4 EOFs and for any mean_train).
- The transformer already receives F_ghg/lnCO2/CH4/N2O/CFCs/gSO2/gBC/gOM with τ = 4 and τ = 100 filters, plus local 6-channel aerosol. For the
  transformer, the new information is only #2, #4 and #8 (spatial aerosol structure) and #6 (fitted ERF).
- ClimateBench follow-ups found that **pattern scaling / linear models match or beat deep emulators** once internal variability is
  accounted for (Lütjens et al. 2024). That supports putting effort into qshift/mvx predictors rather than more transformer capacity.

## Sources
- ClimateBench: Watson-Parris et al. 2022, JAMES — https://doi.org/10.1029/2021MS002954
- Lütjens et al. 2024, internal variability vs DL emulators — https://arxiv.org/abs/2408.05288
- Held et al. 2010, fast/slow components — https://doi.org/10.1175/2009JCLI3466.1
- Geoffroy et al. 2013, two-layer EBM — https://doi.org/10.1175/JCLI-D-12-00195.1
- Proistosescu & Huybers 2017, slow mode — https://doi.org/10.1126/sciadv.1602821
- Armour et al. 2013, time-varying sensitivity / regional feedbacks — https://doi.org/10.1175/JCLI-D-12-00544.1
- Dong et al. 2019, Green's function for warming patterns — https://doi.org/10.1175/JCLI-D-18-0843.1
- Andrews et al. 2010, P = f(F, T) — https://doi.org/10.1029/2010GL043991 ; Allen & Ingram 2002 — https://doi.org/10.1038/nature01092
- Samset et al. 2016, PDRMIP fast/slow precip — https://doi.org/10.1002/2016GL068064
- Myhre et al. 1998 — https://doi.org/10.1029/98GL01908 ; Etminan et al. 2016 — https://doi.org/10.1002/2016GL071930
- Persad & Caldeira 2018, regional aerosol — https://doi.org/10.1038/s41467-018-05838-6 ; Shindell & Faluvegi 2009 — https://doi.org/10.1038/ngeo473
- Stevens 2015, log aerosol–cloud forcing — https://doi.org/10.1175/JCLI-D-14-00656.1
- Matthews et al. 2009, TCRE — https://doi.org/10.1038/nature08047
- Tebaldi & Arblaster 2014, pattern scaling — https://doi.org/10.1007/s10584-013-1032-9
- MESMER: Beusch et al. 2020 — https://doi.org/10.5194/esd-11-139-2020
- Sutton et al. 2007, land/sea ratio — https://doi.org/10.1029/2006GL028164 ; Dwyer et al. 2012, seasonal cycle — https://doi.org/10.1175/JCLI-D-11-00741.1

## Top 5 to try first
1. **#1 fast/slow box components as separate per-cell predictors.** Near-free: the emulator already computes them.
2. **#3 precip fast-forcing term** (unfiltered F_ghg + gBC, pr only). This is the only route to the absorbing-forcing precip signal.
3. **#2 regional aerosol aggregates (Asia / EU+NA / rest) from full-grid emissions.** This is the axis on which the scenarios actually differ.
4. **#6 refit ERF coefficients on ClimX.** Removes a grey-zone item from Ghat and may fix the CH4-heavy SSP3-7.0 path.
5. **#4 SO2/BC EOF PCs (per fold).** The ClimateBench-standard non-local aerosol representation. Run it after #2 and keep whichever passes gate #0.

Run gate #0 on all five with the same residual set before writing any model code. Anything that passes then goes into the screen
(SSP1-2.6 first, per protocol).
