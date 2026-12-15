# Chemistry-derived features from our forcing inputs (2026-12-02)

Research note. No code changed, nothing trained. Numbers in §0 come from a throwaway inspection of
`data/full/*.nc`, `data/full_cache/forcing_*.npz` and `outputs/tformer/cache/` (script deleted; ghat for the
probe = `GmtEmulator(2, 1000)` fitted on the cos-lat **land-mean** tas, train RMSE 0.22 K, so ghat here is a
close proxy, not the fold's exact one). Not repeated from `chemistry_physics.md` / `forcing_features.md`:
Meinshausen forcing forms, generic transported burden, insolation dimming, 0 °C pinning, Twomey scale grid.

## Plain summary

Most textbook chemistry can't add anything when applied *cell by cell* to our emissions. The data
generator copies two "extra" species as fixed multiples (primary sulfate is always 2.56 % of SO2; one BC
species is always 9× the other), and the per-cell `aer` columns already capture any smooth transform of a
cell's own SO2/BC/OM: coating, oxidant saturation, κ-weighting and seasonal OH weighting leave
≤0.1–2 % of the feature's variance unexplained in the median cell. Chemistry adds information in three
places only: (1) **where aerosol ends up** (transport and rain-out mixing many sources, up to 26 % new
variance at p90 cells); (2) **which region emits** (an East-Asia share of SO2, which is oxidant-limited in
winter, has 9 % new variance and SSP2-4.5 lies inside the training range); and (3) **halocarbons split into
ozone-depleting and non-ozone-depleting parts**. CFC-11-eq secretly contains HFCs and rises to 1975 ppt in
SSP5-8.5, but the true ozone-depleting part (tracked by CFC-12) is almost identical in every SSP.
The ozone-hole proxy built from that part is the most independent global series we have: 23 % of its
variance is not explained by the current global predictors.

## 0. Facts about our inputs (measured)

| Fact | Consequence |
|---|---|
| Inputs are **surface anthropogenic sectors only**: `long_name = "Emissions of X from AGRTRADOMSOLWSTSHP in anthrosurf"` (agriculture, transport, domestic, solvents, waste, shipping). Energy, industry (elevated stacks), biomass burning and volcanoes are **absent** | Our SO2 is a *proxy* for the sulfate NorESM2 actually saw. Power-plant SO2, about 70 % of the global total, is missing. Exact chemistry yields are impossible; fit only forms. SO2:BC molecule ratio over East Asia is 0.6, far below the full inventory |
| `SO4_PR / SO2 = 0.0256` in every cell, month and scenario | The primary-sulfate fraction carries **zero** information. Fold it in as `1.0256·SO2` (already done) |
| `BC_N / BC_AX = 9.00` everywhere | Mixing-state partition carries **zero** information |
| Units are molecules cm⁻² s⁻¹; the molar mass for BC/OM is assumed 12.011 (CAM convention, **unverified**) | Mass-weighted κ needs M. Any constant error is absorbed by a fitted species weight |
| NH mid-lat emissions **peak in January** (domestic heating). EAsia max/min ratio 2.76 (1950) → 1.67 (2015) → 1.47 (SSP3-7.0 2095) / 1.10 (SSP1-2.6 2095). Tropics/S. Asia are flat (≤1.1) | Winter = low OH, aqueous/oxidant-limited regime. But the seasonal yield (below) moves by <2 % |
| CFC11eq (ppt) in 2100: 316 / 740 / 1082 / 1975 (126/245/370/585). CFC12 in 2100: 218 / 215 / 212 / 209 | CFC11eq is a **radiative** equivalent that includes HFCs. CFC12 is a clean ODS tracer and is scenario-invariant |
| CH4 2100: 1056 / 1683 / 3372 / 2415 ppb. Corr(ln CH4, ghat) 2015–2100: −0.73 / −0.65 / +0.99 / +0.81 | CH4 chemistry products (trop. O3, strat. H2O) are decorrelated from ghat **across** scenarios. SSP2-4.5 behaves like SSP1-2.6 (peak and decline) |

NorESM2 context (from memory; check Seland 2020 GMD and Kirkevåg 2018 GMD): CAM6-Nor/OsloAero uses
**prescribed** OH/O3/NO3/HO2 oxidant fields and a **prescribed, scenario-specific ozone** field (CMIP6
dataset). H2O2 is, I believe, prognostic. So "chemistry" in the target model is (a) the aerosol
microphysics/oxidation inside OsloAero and (b) a scenario-dependent O3 field that is a deterministic
function of EESC, CH4 and N2O. Our features approximate both.

**Identifiability metric used below.** For global series: corr(x, ghat) on 2015–2100 per scenario, and
`1−R²` of x regressed on the 7 existing global columns (g, g², gslow, lnCO2, gaer×3) over the training
rows (historical + 3 SSPs). For per-cell series: the same per cell, with the 6 local `aer` columns added
(14 regressors). "245 off-manifold" = SSP2-4.5's residual RMS under that fit, in units of the training
residual SD (≤1.5 = interpolative, ≫2 = extrapolation risk).

## 1. Sulfur chemistry

**Mechanism.** SO2 oxidises to H2SO4 either in the gas phase with OH, which is photochemical and so scales
with insolation and humidity, or in the aqueous phase in cloud drops with H2O2/O3, which is fast but
limited by the oxidant supply. In polluted winters (East Asia), H2O2 runs out, so sulfate per unit SO2 is
concave, and the unoxidised SO2 dry-deposits within ~1–2 days near the source.

| Feature | Exact formula (our arrays) | Result |
|---|---|---|
| Seasonal oxidation yield | `Q[c,m]` = daily-mean TOA insolation at `lat[c]`, mid-month; `y = Q/(Q+δ)`, δ fitted (probe: 0.5·mean Q); `E_eff[t,c] = Σ_m SO2[t,m,c]·y[c,m]` from monthly `SO2` (1032 months × 192×288) | Yield ratio `E_eff/E_ann` in top-decile cells is 0.658–0.668 for **1960–2100 in all four scenarios**. It is a per-cell constant, so the per-cell ridge absorbs it. `1−R²` = 0.16 median is a log1p-knee artefact, not chemistry. **Drop locally.** |
| Oxidant-limited concave burden | local: `s/(1+s/s*)`, s = SO2/Ē, s* fitted (probe: 95th pct = 14.2) | local `1−R²` median 0.0006 (spanned by `aer`). **Global** `so2c = Σ_c w_c·s/(1+s/s*)`: `1−R²` 0.013, corr −0.97/−0.95/−0.90/−0.93, 245 off-manifold 0.65 (inside) |
| Regime share | `easo2 = Σ_{EA} w·SO2 / Σ w·SO2`, EA = 20–50 °N, 100–145 °E (oxidant-limited winter) | `1−R²` **0.087**; corr −0.77/−0.96/−0.92/−0.90; 245 off-manifold 1.54 (inside). Physically: emissions moving from EA to tropical S Asia/Africa raise sulfate per unit SO2 and move the forcing to the tropics |
| Transport + rain-out kernel | two-stage: `B = K_SO4 ∗ (K_SO2 ∗ E / (1 + P̄_c/p0))`. `K_SO2` isotropic σ ≈ 300 km; `K_SO4` anisotropic with σ_x ≈ 1500 km, σ_y ≈ 600 km and a downwind offset u·τ (east for \|lat\|>30°, west in the trades); P̄_c = historical climatological pr (statics); p0 fitted | Isotropic σ = 6° probe: `1−R²` median 0.012, **p90 0.26** (this is where new information lives). The rain-out denominator is the chemistry increment over `chemistry_physics.md` 2a: wet deposition sets the sulfate lifetime |

**Feeds:** qshift (`raw_predictors`, per-cell columns); transformer `local_tokens` (replace the local log1p
by the kernel version); mvx conditioning (monthly burden as a covariate of daily tasmax/DTR).
**Indices/regions:** TXx, SU, TR, WSDI, DTR-driven TX/TN quantiles downwind of E/S Asia, Europe→W Asia, and
eastern N America; Sahel/S-Asian monsoon pr (Rx5day, R95p, CDD) via `easo2`. **Scenario contrast:**
SSP3-7.0 keeps Asian SO2 high, SSP1-2.6/5-8.5 cut it early, and SSP2-4.5 lies in between.

## 2. Carbonaceous aerosol chemistry

**Mechanism.** Fresh BC is hydrophobic; condensation of sulfate/SOA coats it in ~1 day in polluted air,
which makes it CCN-active (so it rains out sooner) and adds a lensing absorption enhancement of
E_abs ≈ 1.3–1.5. The OM/BC ratio is a single-scattering-albedo proxy: high OM/BC scatters (cools), low
OM/BC absorbs (warms aloft, dims the surface, stabilises the boundary layer).

| Feature | Formula | Result |
|---|---|---|
| Coated BC | `c = (a·SO2 + OM)/BC` (per cell, a fitted); `bccoat = BC·(1 + e·c/(c+c0))`, e ≈ 0.5 prior, c0 fitted; τ_BC ∝ 1/(1+c) for the kernel | local `1−R²` 0.0003, global 0.0018. **Collinear: drop as a column.** Keep it only inside the BC kernel lifetime |
| SSA proxy | `ombc = ln((OM+ε)/(BC+ε))`, per cell; global `ln(gOM/gBC)` | global 0.0046 (≈ gaer_OM − gaer_BC, already spanned). Local median 0.012, **p90 0.066**. Within-scenario corr with ghat flips sign (+0.59/+0.95/−0.35/−0.68) |
| SOA / brown carbon | no VOC or biomass-burning input → **not computable** from our data | — |

**Feeds:** qshift per-cell (`ombc`); mvx DTR conditioning. **Indices:** DTR-type (TXx vs TNn asymmetry),
SU/TR in S/E Asia, monsoon onset pr. **Gate:** cell permutation within 10° lat bands.

## 3. Aerosol–cloud chemistry

**Mechanism.** By Köhler theory, a particle activates at a critical supersaturation s_c ∝ (κ·D³)^(−1/2).
Hygroscopicity is κ ≈ 0.6 for (NH4)2SO4, ≈ 0.1 for aged OM and ≈ 0 for fresh BC, so CCN number scales
roughly as Σ κ_i·m_i. Droplet number responds logarithmically (Twomey), so the same Δ(CCN) matters far
more in clean air (remote and marine-influenced coasts, Southern Hemisphere, boreal summer) than over
polluted source regions.

| Feature | Formula | Result |
|---|---|---|
| κ-weighted CCN, transported | `N = K ∗ (κ_s·1.5·1.0256·SO2·M_SO2 + κ_o·OM·M_OM)/N_A`, κ_o/κ_s fitted (prior 1/6); `ccn = ln(1 + N/N0)`, N0 fitted | local (untransported) `1−R²` 0.0000. Transported: median 0.010, **p90 0.26**, same information as transported SO4 (OM does not decorrelate). κ weighting is a refinement *inside* the kernel feature, not a separate column |
| Global Twomey (spatial-distribution effect) | `twg = Σ_c w_c ln(1+N_c/N0) / Σ w_c` (mean of logs ≠ log of mean) | `1−R²` 0.012; corr ≈ −0.96; 245 off-manifold 0.88 (inside) |
| Susceptibility | `S_c = 1/(1 + N̄_c,1850–1900/N0)` (clean-baseline weight); column `S_c·ccn` | static × ccn. Lets the ridge share one slope across clean cells instead of 6963 free ones |

**Indices:** TX/TN quantiles and DTR in clean-but-downwind regions (W Africa, Australia coasts, S America),
and drizzle suppression → wet-day frequency (R10mm, CWD, SDII). **Cloud-chemistry coupling** (aqueous
sulfate production depends on cloud amount) can only enter through our simulated `pr` as a cloud proxy in
the kernel denominator (§1).

## 4. Greenhouse-gas chemistry

| Feature | Mechanism (2 sentences) | Formula | Collinearity |
|---|---|---|---|
| `ods` ozone-hole proxy | Cl/Br from CFCs reaches the polar stratosphere after ~3–5 y age of air, and fractional release grows with age. Polar O3 loss is a threshold process (PSCs, Cl_y above the ~1980 level), which cools the SH spring stratosphere and pushes the DJF jet poleward | `eesc = EF(CFC12, Γ=3)` with an exponential age spectrum `_exp_filter`; `ods = max(eesc − eesc[1980], 0)`. Optional fitted lag Γ ∈ {3, 5.5} | `1−R²` **0.23**. corr −0.85/−1.00/−0.97/−0.97 within scenarios, but the series is the same in every SSP while ghat is not, so the onset in 1980–2000 and the recovery are identified. 245 off-manifold 1.29 |
| `hfc` | CFC11eq aggregates ODS + HFC radiative forcing; HFCs have no ozone chemistry and are scenario-dependent | `hfc = CFC11eq − â·EF(CFC12, Γ)`, â by OLS on 1850–1995 (HFC ≈ 0) | `1−R²` 0.029; 2100 value −22/407/754/1652. Best used in **GmtEmulator** (missing forcing), second as a global column |
| `ch4` | CH4 + OH → … → trop. O3 (with NOx) and ~2 H2O per CH4 in the stratosphere; both are linear-ish in ln CH4 and follow it with a transport lag | `ch4 = EF(ln(CH4/722), 4)` | `1−R²` 0.010 (vs current globals); strong cross-scenario decorrelation (above) |
| N2O / NOx | N2O + O(¹D) → 2NO catalyses O3 loss; the fraction is small | `ln(N2O/270)` | `1−R²` 0.004, corr ≥ +0.86. **Skip** |
| CO2/N2O/CH4 overlap, CH4 lifetime | concentrations already embed lifetime; overlap is in the M2020 forms | see `chemistry_physics.md` 1a–1e | — |

**Feeds:** `ods`: qshift per-cell (the per-cell coefficient localises it to SH extratropics, 12 months ×
quantile targets let DJF differ), transformer global token (CFC12 is already a token, but unfiltered and
without the hinge). **Indices:** SH DJF TXx/SU/WSDI and pr in Patagonia, S Australia, S Africa, NZ
(SAM-positive = drier/warmer in some, wetter in others; the sign is per cell). `ch4`: tropical/NH TX
quantiles via O3 absorption (small).

## 5. Thermodynamics on simulated fields (mvx generator, not forcings)

- Saturation pressure (Magnus, hPa): `e_s(T) = 6.1094·exp(17.625·T/(T+243.04))`, T in °C. Humidity proxy
  `e_a ≈ e_s(tasmin)` (dewpoint ≈ Tmin, valid in humid climates, biased in arid ones).
- VPD proxy: `vpd = e_s(tasmax) − e_s(tasmin)`. It is a nonlinear DTR, so condition the mvx wet-day
  probability and next-day tasmax on it (dry-soil feedback; TXx, WSDI, CDD).
- CC column for qshift wet quantiles: `ccq[t,c] = e_s(T̄min_c + rg[t,c]) / e_s(T̄min_c) − 1`. It is
  spanned by rg and rg² but uses **one** coefficient instead of two, which matters under ridge λ = 30.
- Conservation: (tasmax+tasmin)/2 − tas has a per-cell, seasonally stable offset (check its drift across
  scenarios before trusting it as a constraint); latent-heat pinning is in `chemistry_physics.md` 3d.

## 6. Gate #0 for every code (run before implementing)

Residual = held-out LOSO truth − current best (`g+g2+gslow+co2+gaer+aer`, qdm/region) at the shift-target
level (per-cell, per-month model-space quantiles). Partial out the existing spec, then regress on the
candidate. Controls: **global** series → swap the candidate between training scenarios, and a ≥20-y
circular shift (no year shuffle). **Spatial** series → permute cells within 10° latitude bands, keeping
the time series intact. Report partial R² vs control per index group (temperature-hot, -cold, pr), on 3
folds. A feature whose `1−R²` above is < 0.01 needs a residual signal well above the permutation 95th
pct to be worth a column.

**Rules:** all inputs are the organizers' forcings; κ, E_abs, Γ, lifetimes are priors on **forms**, and every
coefficient is fitted on ClimX training rows (rule 5). None of this predicts or post-processes indices.

## Ranking (value / cost)

| # | Code | Kind | New info | Cost |
|---|---|---|---|---|
| 1 | `ods` | global hinge, EF of CFC12 | 1−R² 0.23 | trivial |
| 2 | `ccn` | per-cell transported κ-CCN with rain-out lifetime | p90 0.26 | one convolution / year (cache) |
| 3 | `easo2` | global EA share of SO2 | 0.087, inside SSP2-4.5 | trivial |
| 4 | `hfc` | global non-ODS halocarbon | 0.029 | trivial; also into GmtEmulator |
| 5 | `so2c` | global concave (oxidant-limited) SO2 | 0.013 | trivial |
| 6 | `twg` | global mean-of-log Twomey | 0.012 | reuses `ccn` maps |
| 7 | `ombc` | per-cell SSA proxy | p90 0.066 | trivial |
| 8 | `ch4` | global EF ln CH4 (O3 + strat H2O) | 0.010, cross-scen. decorrelated | trivial |
| — | drop | primary SO4 ratio, BC mixing ratio, coated-BC column, local κ/concave/seasonal-yield transforms, N2O | ≈0 | — |

**Caveat on the global codes.** With only 3 training SSPs, a global column with `1−R²` ≈ 0.01 is fitted
from very few effective degrees of freedom. Expect gains to show on the SSP3-7.0 fold (the aerosol
outlier) first; SSP1-2.6 screening may not resolve them (noise floor ≈0.002).

Sources (coefficients quoted from memory; check before using as priors): Seinfeld & Pandis,
*Atmospheric Chemistry and Physics* (3rd ed., ch. 6–7, 17); Petters & Kreidenweis 2007 ACP (κ-Köhler);
Twomey 1977; Bond et al. 2013 JGR (BC, E_abs); Cappa et al. 2012 Science (lensing); Newman et al. 2007
ACP (EESC, age spectra, fractional release); Polvani et al. 2011 J. Clim. (ozone hole and SH jet); Myhre
et al. 2013 AR5 ch. 8 (CH4 → O3/strat H2O); Seland et al. 2020 GMD, Kirkevåg et al. 2018 GMD (NorESM2,
OsloAero); Feng et al. 2020 GMD (CMIP6 anthropogenic emission sectors).
