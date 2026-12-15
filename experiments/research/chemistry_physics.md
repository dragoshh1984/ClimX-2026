# Chemistry / physics angle — candidate features and constraints (2026-12-02)

Research note only. No code changed, nothing run. Every formula below is a physical *form*; all
coefficients marked "fit" must be fitted on ClimX training scenarios (rule 5). Literature numbers are
priors or sanity checks, never submission parameters.

## Read this first — what can and cannot help

**Plain version.** We train on four runs (hist + 3 SSPs). Global forcing series (CO2, CH4, N2O, ghat)
move almost in lockstep across them, so any new *global* forcing feature is close to a linear
combination of what the models already see. Global chemistry refinements mostly cannot be told apart
from what we have; they matter only where scenarios disagree (SSP3-7.0: high CH4 + high aerosol; SSP5-8.5:
CO2 > 1000 ppm). The likely wins are **spatial** features (where aerosol actually ends up) and
**structural constraints inside the daily generator** (how the distribution shape must change, e.g. at
0 °C and in the precipitation tail). Those vary across cells, so they are identifiable from four runs.

**Precise.** Current state: `shift.raw_predictors` uses `g`, `g2`, `gslow`, `lnCO2`, `gaer`
(log1p of global SO2/BC/OM over historical mean), `rg`, and `aer` = per-cell `log1p(E/Ē)` for SO2/BC/OM
plus a 4-y memory (`tformer_data.local_tokens`). `F_ghg` (`tformer_data.ghg_forcing`,
`emulate.ghg_forcing`) is Myhre-1998: `5.35 ln(C/278) + 0.036(√M−√722) + 0.12(√N−√270)`, no overlap,
no halocarbons; the GMT emulator uses this plus SO2.

**Universal falsifying test (Gate #0), used below as "T(x)".** Take the current best pipeline's held-out
LOSO output. Residual `r = truth − pred` at the level the candidate acts (per-cell annual
target quantiles for the shift ridge; per-cell index values *as an analysis tool only*). Partial out the
existing predictors, then regress `r` on candidate `x`. Controls: for spatial `x`, permute `x` across
cells within latitude bands (keeps the zonal structure); for global `x`, circular-shift in time by ≥20 y
or swap `x` between scenarios (a plain year shuffle is invalid — autocorrelation). Report partial R² vs
the control distribution, per index, on ≥3 folds. ≈0 ⇒ already inside the model.

## 1. Radiative-forcing chemistry (global predictors / GMT emulator)

| # | Name & mechanism | Formula from our inputs | Plugs in | Indices | Value |
|---|---|---|---|---|---|
| 1a | **CO2 band saturation + N2O overlap** (Etminan 2016; Meinshausen 2020 = SSP forcing basis). The log law overstates saturation at high C; N2O shares the 15 µm wing. | M2020: `F_CO2 = (d1 + a1(C−C0)² + b1(C−C0) + c1√N)·ln(C/C0)`, for C0<C<C0−b1/(2a1)≈1808 ppm; `a1=−2.4785e−7, b1=7.5906e−4, c1=−2.1492e−3, d1=5.2488, C0=277.15`. | Replace `F_ghg` token and the GMT emulator forcing; fit an overall scale (and ideally keep components separate, see rule note). | All, via ghat; mostly SSP5-8.5 extrapolation | Low for SSP2-4.5 (≤ ~600 ppm, curvature tiny); helps the SSP5-8.5 fold |
| 1b | **CH4/N2O √ forms with mutual overlap** | M2020: `F_N2O = (a2√C + b2√N + c2√M + 0.12173)(√N−√N0)`, `a2=−3.4197e−4, b2=2.5455e−4, c2=−2.4357e−4`; `F_CH4 = (a3√M + b3√N + 0.045194)(√M−√M0)`, `a3=−8.9603e−5, b3=−1.2462e−4`. | Same as 1a | via ghat | Low |
| 1c | **Halocarbons, linear** — currently missing from ghat | `F_hal ≈ η·CFC11eq` (AR6 radiative efficiency ~0.26 W m⁻² ppb⁻¹; check units of our series), fit η | GMT emulator | via ghat | Low-med (~0.3 W m⁻² historically, flat/declining in SSPs ⇒ alters hist-vs-SSP split) |
| 1d | **CH4 → tropospheric O3, CH4 → strat. H2O** (oxidation chain CH4+OH→…→O3 under NOx; ~15% extra via H2O) | ≈ `k·(√M−√M0)` or `k·ln(M/M0)`: near-collinear with the CH4 term | Folded into the fitted CH4 coefficient | via ghat | ~0 — absorbed by refitting CH4 weight |
| 1e | **CH4 lifetime / OH feedback** (τ ∝ M^~0.28) | Only matters when integrating *emissions*; we receive *concentrations*, which already contain it | — | — | 0. Skip |
| 1f | **Stratospheric O3 depletion → SH summer jet** (ozone hole cools polar strat in spring, shifts DJF jet poleward; recovery opposes GHG shift) | `EESC(t) = Σ_k w_k·CFC11eq(t − Γ)` with mean age Γ≈3–6 y (exp-filter with τ≈4, already in tokens) × DJF × SH extratropics mask (lat<−40°) | Per-cell shift predictor for SH cells, DJF months | SH TXx, CDD, CWD, Rx5day (Patagonia, Tasmania/NZ, S. Africa), Antarctic FD/ID/TNn | Med for SSP1-2.6 (ozone dominates SAM trend there); risk: CFCs are ~identical across SSPs ⇒ acts as a time trend; requires the swap-control |

**Rule note.** Using literature coefficients (M2020) in a fixed forcing formula is borderline with
rule 5 (organizers banned the *default FaIR calibration*). Safe route: feed component forcings
`F_CO2, F_CH4, F_N2O, F_hal` as separate shapes and fit their weights on ClimX; the forms only
supply the nonlinearity. **Test:** T(ghat_new − ghat_old) on the GMT residual, then T on index residuals.

## 2. Aerosol chemistry (per-cell predictors; the most promising family)

| # | Name & mechanism | Formula from our inputs | Plugs in | Indices |
|---|---|---|---|---|
| 2a | **SO2 → SO4 conversion and transport** (SO2 lifetime ~1–2 d, sulfate ~4–6 d ⇒ burden spreads ~10³ km, downwind of westerlies). Today `aer` is *local-cell* emission only. | Burden proxy `B(x) = Σ_y K(x−y)·E_SO2(y)`, `K` = anisotropic Gaussian, σ ~ 500–1500 km, centroid shifted east by u·τ in mid-latitudes (fit σ, shift by CV); `+ E_SO4` directly | New `aer` channels: `log1p(B/B̄)` at 2–3 length scales | TXx, SU, TR, WSDI, DTR-sensitive indices; Asian/Sahel pr |
| 2b | **AOD ∝ burden, ERF concave** (aerosol–radiation linear in AOD; aerosol–cloud Twomey effect saturates: ΔN_d ∝ ln N_d) | `ERF_ari ≈ −β·B`; `ERF_aci ≈ −γ·ln(1 + B/b0)` (Stevens 2015; FaIR-style form, fit β, γ, b0) | Same as 2a; two features instead of one log1p | same |
| 2c | **Insolation-weighted dimming** (aerosol only reduces SW in daylight; effect ∝ TOA insolation, so summer & low lat; hits tasmax ≫ tasmin ⇒ DTR shrinks) | `D(x,m) = S_TOA(lat, month)·B(x,m)`; S_TOA from orbital geometry (no data needed). Use monthly emissions, not annual | Monthly per-cell shift of **tasmax** more than tasmin; DTR predictor in generator | SU, TXx, WSDI, ID (dimmed winter less), DTR |
| 2d | **Black carbon: absorption, semi-direct, snow darkening** (warms aloft, dims surface, burns off low cloud; BC on snow lowers albedo ⇒ earlier melt) | Separate `B_BC` (same kernel, shorter lifetime ~1 wk) × [snow-proximity mask from 3b] | Spring shift in snow cells (Himalaya, Arctic) | FD, ID, GSL; TXx locally |
| 2e | **Inter-hemispheric aerosol asymmetry → ITCZ shift** (NH sulfate cools NH, ITCZ moves south: Sahel drought, S-Asian monsoon weakening, Bollasina 2011) | `A(t) = (E_SO2,NH − E_SO2,SH)/(E_SO2,NH + E_SO2,SH)` and `ΔE_SO2,Asia` (one or two **global** series) | Global predictor interacted with per-cell coefficients for tropical land | Tropical/monsoon pr: CDD, CWD, R10mm, SDII, Rx5day |

Why 2e is identifiable despite being global: SSP3-7.0 keeps Asian/NH SO2 high while SSP1-2.6/5-8.5 cut it,
so `A(t)` decorrelates from ghat across the four runs. **Tests:** T(log1p(B)) with `aer` already in the
model (does transport add over local emission?); T(D) on tasmax-minus-tasmin quantile residuals
(DTR); T(A) on tropical pr-quantile residuals. **Rules:** all are inputs to field models — clean.

## 3. Thermodynamics (structural constraints in the daily generator)

| # | Name & mechanism | Formula | Plugs in | Indices |
|---|---|---|---|---|
| 3a | **Clausius–Clapeyron tail vs energy-limited mean.** `d ln e_s/dT = L_v/(R_v T²)` ≈ 6–7 %/K; extremes follow moisture (~CC), global mean P is limited by radiative cooling (~2–3 %/K) ⇒ "fewer, heavier" | Magnus: `e_s(T) = 6.1094·exp(17.625 T/(T+243.04))` hPa, T in °C. Wet-day quantile `q_p(T) = q_p(T0)·exp(α_p ΔT_loc)`, α_p increasing in p (fit; expect α_0.99 ≈ 0.05–0.07/K, mean ≈ 0.02/K); frequency absorbs the gap | Precip block of the generator: scale intensity tail by local warming, let wet-day fraction carry the mean | Rx5day, R95p, SDII, R10mm, CDD, CWD |
| 3b | **Super-CC** (convective, sub-daily ~2×CC; Lenderink & van Meijgaard 2008) | At daily resolution mostly ≤ CC; allow α_p > 0.07 only if fit says so | Same | Rx5day locally | Low value — daily data dilutes it |
| 3c | **Humidity proxies** (no hus/hurs in data). Tmin ≈ T_dew in humid regimes (Kimball 1997); DTR ↔ cloud/transmissivity (Bristow–Campbell) | `q_proxy = e_s(tasmin)`; `RH_proxy = e_s(tasmin)/e_s(tasmax)` from our *simulated* fields | Condition wet-day intensity on `e_s(tasmin)` instead of tas; condition DTR on wet/dry state | SDII, Rx5day; TR |
| 3d | **0 °C zero-curtain** (latent heat of fusion 334 kJ kg⁻¹ pins surface T at melt; tasmax piles up near 0 °C in melt season). A uniform quantile shift moves the pile-up — wrong exactly where FD/ID count | Threshold-aware shift: `Δq = ΔT·w(q)`, `w = 1 − κ·exp(−q²/2s²)` near 0 °C, κ, s fit per region/season; or shift in a transformed space where the pile-up is flat | Quantile-shift / qdm step | **ID, FD**, GSL, TNn |
| 3e | **Snow/ice-albedo amplification** (cells near the snow line warm faster until snow is gone — saturating) | `S(x,m) = frac. of climatological days with tas ∈ [−3, +3] °C`; predictor `g·S` and `g²·S` | Per-cell shift predictor | FD, ID, GSL, TNn, CSDI |
| 3f | **Soil-moisture limit on TXx** (dry soil ⇒ evaporation falls, Bowen ratio H/LE rises, sensible heating; TXx warms 1.5–2× local mean in transitional regimes; Seneviratne 2010, Vogel 2017) | Antecedent dryness from *our simulated* pr: `SPI_60(t) = z(Σ_{t−60}^{t} pr)`; tasmax upper quantile shift `+ b·max(0, −SPI_60)` (fit b per region) | Inside generator: couple tasmax tail to simulated antecedent pr | TXx, SU, WSDI; joint consistency with CDD |

**Tests:** 3a — in training data, regress per-cell ln(wet-day q99) change on local Δtas across the 4 runs;
then T on Rx5day/R95p residuals of the current model with feature `ΔT_loc` (partialled on g).
3d — cheap, no model: per snow-cell, kernel density of tasmax at [−1, 1] °C, hist 1985–2014 vs SSP5-8.5
2071–2100. If the excess density stays at 0 °C (pinned) rather than shifting by ΔT, the uniform shift is
biased; then T on ID/FD residuals with feature `exp(−q̄²/2s²)·ΔT`. 3e — T on FD/ID/GSL residuals with `g·S`.
3f — T on TXx residuals with the model's own summer `SPI_60`, scenario-swap control.

## 4. Invariants usable as hard constraints

- **tasmin ≤ tas ≤ tasmax**: generate `tas`, `DTR = exp(·) ≥ 0`, skew `s = sigmoid(·) ∈ (0,1)`;
  `tasmax = tas + s·DTR`, `tasmin = tas − (1−s)·DTR`. First check: count violations in the current outputs.
- **pr ≥ 0** with explicit occurrence (≥ 1 mm defines wet for CWD/CDD/SDII/R10mm); drizzle below 1 mm is
  harmless to indices but distorts SDII if leaked above the threshold.
- **Hydrological sensitivity (energy budget)**: `L·ΔP̄ = k·ΔT − ΔR_atm`; CO2 and BC absorb in the
  atmosphere ⇒ *fast* suppression of P at fixed T (Andrews 2010). ⇒ **sign constraints** on the ridge:
  ∂(mean pr)/∂lnCO2 | g ≤ 0, ∂/∂BC | g ≤ 0. Cheap to impose; test via held-out mean-pr residuals.
- **Wet days have smaller DTR** (cloud): enforce the joint (occurrence, DTR) dependence in the generator;
  otherwise SU/WSDI and CDD decouple.
- 364-day calendar for 2014/2100 (already known).

## Ranking (value / cost)

1. **3d zero-curtain threshold-aware shift** — FD/ID are 2 of 15 indices, the diagnostic is a histogram, the change is local to the shift step.
2. **2a+2b+2c transported, saturating, insolation-weighted aerosol burden** — strongest physics we currently ignore (local-cell only), per-cell ⇒ identifiable; cost = a convolution of monthly grids.
3. **3a CC-scaled precipitation tail with energy-limited mean** — touches 6 precipitation indices; structural, few parameters.
4. **2e hemispheric aerosol asymmetry** — one global series, decorrelated from ghat by SSP3-7.0; targets the tropical-precipitation indices.
5. **3e snow-albedo predictor `g·S`** — two extra columns in `raw_predictors`; pairs with 3d.
6. 3f soil-moisture-coupled TXx (generator change, medium cost). 7. Invariants in §4 (cheap hygiene: verify first, enforce if violated).
8. 1f ozone/SAM for SH (identifiability risk). 9. 1a–1c Meinshausen/halocarbon forcing (cheap, but SSP2-4.5 is interpolative so ~0 expected; helps SSP5-8.5 fold). 1d/1e: absorbed / irrelevant with concentration inputs.

## Top 5 to try first
1. 3d — freezing-point-aware quantile shift (FD, ID, GSL, TNn). Test: tasmax density at 0 °C pinned vs shifted.
2. 2a–2c — spatially transported, log-saturating, insolation-weighted SO2/SO4 burden as `aer` channels (TXx, SU, TR, WSDI, monsoon pr). Test: T(log1p B) beyond local `aer`.
3. 3a — CC scaling of the wet-day intensity tail with fitted α_p, wet-fraction carries the mean (Rx5day, R95p, SDII, R10mm, CDD, CWD).
4. 2e — inter-hemispheric/Asian SO2 asymmetry as a global predictor for tropical pr.
5. 3e — snow-line proximity × warming (`g·S`) predictor.

Sources: Etminan et al. 2016 GRL; Meinshausen et al. 2020 GMD (SSP GHG concentrations, Table/eqs for
forcing); Myhre et al. 1998; Stevens 2015 J. Clim.; Twomey 1977; Bollasina et al. 2011 Science;
Andrews et al. 2010 GRL; Allen & Ingram 2002 Nature; Lenderink & van Meijgaard 2008 Nat. Geosci.;
Alduchov & Eskridge 1996; Seneviratne et al. 2010 ESR; Vogel et al. 2017 GRL; Polvani et al. 2011
(ozone & SH jet). Coefficients quoted from memory; verify against the papers before use as priors.
