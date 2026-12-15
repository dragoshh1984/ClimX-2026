# Weather-generator conditioning features not yet tried in mvx (research note, 2026-12-02)

Scope: stochastic weather generator (WG) and daily bias-correction literature, mapped onto mvx
(`src/climx/mvx.py`, `scripts/run_mvx.py`). No code changed, nothing run. Every feature below is computable from
the simulator's own past states or from forcings, so training and simulation can see the same joint law.

## 0. Two framing facts that decide where a feature can pay (read first)

**(a) Which indices can a dynamics feature move at all.** For a count index, the realization-mean equals the sum of
daily exceedance probabilities: E[FD] = Σ_d P(tasmin_d < 0 °C). Day-to-day dependence does not enter. The
percentile thresholds are also fixed, taken from the 1961–1990 historical truth (`src/climx/indices.py`). So:
- **M (marginal-only):** FD, SU, ID, TR, R10mm, R95p, and SDII (approximately). Only the per-day marginal moves these.
  Levers: the forced marginal, `_bc`, and the **same-day joint law of tas / up / dn**, because the tasmax and
  tasmin marginals are built from it in dtr mode. Pure temporal conditioning moves an M index only if it changes
  that same-day joint law or breaks the marginal (the memflow R10mm/R95p costs are this second case).
- **D (dependence-sensitive):** TXx, TNn, WSDI, CSDI, GSL, CDD, CWD, Rx5day. These are where the conditioning
  features below can pay.
- Free plumbing check: under CRN, a feature that only touches dynamics must leave the M indices of tas-only
  variables (FD, TR via tasmin aside) bit-identical.

**(b) A valid Gate #0 for a conditioning feature has two parts.** Regressing recon index error on a feature
computed from the truth is invalid, because the truth's own weather luck sits in both sides. Instead:
- **G0-a (does the feature carry information?):** on training truth, regress mvx's one-step standardized residual
  (the `resid` that the pooled experts leave: the latent, or the chain's wet flag minus its logit prediction) on the
  feature, computed from the truth's past. Use a block-shuffled control (shuffle years within cell).
- **G0-b (is the information missing from the simulator?):** on a dump run (`--dump-daily`), compare the same
  conditional statistic in the simulation and in the truth, e.g. E[z_up | API tercile]. Build the feature only if
  G0-a ≠ 0 **and** G0-b shows a gap.

This is the method of the journal entry at 03:33, which found that the chain ignores today's intensity.

## 1. Candidates

Each entry gives the feature definition, the component it conditions, the target indices, the cheapest test, the
rule check and sources.

**1. Wet-state-conditioned temperature (WGEN, Richardson 1981).** Under `_mc2`/`_mc3` the wet/dry flag comes from
the chain, which is independent of the temperature latents (`occ_step`: state = last k wet flags only). The copula's
pr↔temperature link therefore no longer reaches the wet/dry status (journal 23:53: "temperatures evolve
independently of the chain").
- **Feature:** c_t = wet_t − p̄_wet(cell, month), and c_{t−1}. This is centred, so the unconditional latent mean
  stays 0.
- **Conditions:** temperature dynamics. Add β_v·c_t + γ_v·c_{t−1} to the pooled mean of tas, up and dn, per
  cell × season, shrunk to the region. The flag is already known before z is drawn (simulate loop l. 952–966).
- **Targets:** up/dn (DTR is smaller on wet days), and therefore the tasmax/tasmin marginals (SU, ID, TR, TXx). Also
  the D indices: dry spells build heat (TXx, WSDI), and cloudy wet nights stay warm (TR).
- **Test:** G0-a, OLS of the truth's tas/up/dn residual on c_t, c_{t−1}. G0-b, E[up | wet] − E[up | dry] in the
  sim vs the truth.
- **Rule:** OK. **Sources:** Richardson 1981 WRR 17:182; Wilks & Wilby 1999 Prog. Phys. Geogr. 23:329.

**2. Occurrence GLM covariates (Chandler & Wheater 2002; Furrer & Katz 2007).** These replace the chain's pure
k-flag state with a logistic GLM.
- **Feature:** logit P(wet_{t+1}) = chain[state] + a·log1p(pr_t) + b·N_wet(t−9..t)/10 + c·log1p(L_dry,t)·1[L_dry > 3]
  + d·log1p(L_wet,t)·1[L_wet > 3]. Each run length L counts back to the last flip, so it captures spell tails
  beyond order 3 (semi-Markov).
- **Conditions:** the occurrence chain. Keep the per-month anchor to the marginal's wet fraction (`mc2_shift`).
- **Targets:** CDD, CWD, Rx5day, R10mm (via clustering). The measured gap is P(wet_{t+1} | today's intensity
  tercile): truth 0.563 / 0.676 / 0.765, sim 0.662 / 0.676 / 0.685 (journal 03:33).
- **Interaction:** the `l` memflow feature (intensity conditioned on tomorrow's flag) solves the same lag-1 problem
  from the other side. The two cannot coexist causally. Option A: chain with a(log1p pr_t) and memflow without `l`.
  Option B: keep `l` and add only the b/c/d terms.
- **Test:** G0-a, deviance drop of the logistic regression on truth over the 3rd-order chain, with a shuffled
  control. G0-b, the dry/wet spell survival P(L ≥ k), k = 5…60, and the conditional above, on the existing dumps
  (`run_length_hist` already exists).
- **Rule:** OK. **Sources:** Chandler & Wheater 2002 WRR 38:1192; Furrer & Katz 2007 Clim. Res. 34:129; Racsko et al.
  1991 Ecol. Model. 57:27 (semi-Markov / LARS-WG).

**3. bc v3: threshold-anchored quantile correction (QDM / ISIMIP3BASD / frequency adaptation).** Current `_bc` is a
3-band, mean-preserving shift. Its known failure is ID: a mean shift moves the pile of tasmax days near 0 °C across
the threshold (journal 09:36).
- **Feature:** a per cell × month correction at K = 9–19 rank levels (an empirical-QM model-output-statistics map,
  recon → truth), plus an explicit **frequency anchor** at the physical threshold. Map the recon's
  P(tasmax < 0 °C) and P(tasmin < 0 °C) onto the truth's (Themeßl 2012 frequency adaptation, used there for dry
  days), and interpolate the ranks between the anchors.
- **pr:** wet-frequency adaptation plus a relative (QDM-style) amount correction. Gate first: amount offsets did not
  transfer (R95p/R10mm r ≈ 0), so try frequency only.
- **Trend:** `--bc-gfit` (a + b·Ĝ) is the CDF-t analogue.
- **Known failure modes:**
  - QM inflates trends of extremes (Maraun 2013).
  - Correcting tasmax and tasmin separately breaks their ordering. `_bc` already clamps.
  - Univariate BC cannot fix spell indices WSDI/CSDI/CDD/CWD (Maraun et al. 2017). Those belong to features 1, 2
    and 5.
- **Conditions:** the bias correction. **Targets:** ID first, then FD, SU, TR and WSDI/CSDI via the threshold
  crossing.
- **Test:** transfer correlation of the per-cell Δ P(tasmax < 0) from recon SSP3-7.0 to held-out SSP1-2.6, with a
  shuffled-cell control (same harness as the 07:06 gate).
- **Rule:** OK. This corrects daily fields, not index maps. **Sources:** Cannon et al. 2015 J. Clim. 28:6938 (QDM);
  Lange 2019 GMD 12:3055 (ISIMIP3BASD); Themeßl et al. 2012 Clim. Change 112:449.

**4. Snowpack degree-day proxy (temperature-index snow model).** Snow pins tasmax near 0 °C (melt-energy clamp) and
deepens cold nights (albedo, decoupling).
- **Feature:** S_t = max(0, S_{t−1} + pr_t·1[tas_t < 273.15] − m·max(tas_t − 273.15, 0)), with m fitted on ClimX by
  maximizing the G0-a fit (grid 2–6 mm K⁻¹ d⁻¹). Use the indicator 1[S_t > 0] and log1p S_t. It is computed in the
  simulator from simulated pr and tas.
- **Conditions:** up/dn mean and scale in the cold season (temperature dynamics). Also the bc of feature 3 split by
  snow on/off.
- **Targets:**
  - ID: plausibly why the tasmax winter offset does not transfer from warmer SSPs (fewer snow days there).
  - CSDI and TNn: the largest measured persistence gap is tasmin cold DJF λ(0.01), sim 0.237 vs truth 0.396. A
    slow snow state is a physical source of that persistence.
- **Test:**
  - Truth histogram of tasmax near 273.15 K in cold cells (pile-up?).
  - G0-a on up/dn residuals vs 1[S > 0].
  - Per-year bc `dy` (v2 collect) for tasmax DJF regressed on the recon's snow-day fraction.
- **Rule:** OK. **Sources:** Hock 2003 J. Hydrol. 282:104; Mote 2008 GRL 35:L13709.

**5. Antecedent precipitation index (soil-moisture memory → hot extremes).**
- **Feature:** API_t = Σ_{i≥1} k^i·pr_{t−i}, with k = 0.93 (≈15 d e-folding) and 0.97, as an anomaly from its cell ×
  month climatology. Variant: dry-day count over 30 d.
- **Conditions:** the tas and up mean in the local warm season (temperature dynamics). Optionally use it as the
  `b` term of feature 2.
- **Targets:** TXx, SU (through the tasmax marginal), WSDI. Hot-tail persistence gap: tasmax JJA −0.059.
- **Test:** G0-a in JJA/DJF by hemisphere, then G0-b on dumps (E[up | API tercile]).
- **Caveat:** this is rain → temperature, the reverse of the conditioning that broke rain. It needs the simulated
  pr history to have the true law, which mvx's chain + memflow largely reproduce (wet fraction and P(w|w) match).
- **Rule:** OK. **Sources:** Hirschi et al. 2011 Nat. Geosci. 4:17; Mueller & Seneviratne 2012 PNAS 109:12398.

**6. Low-frequency variance (the overdispersion problem).** Daily-AR generators under-produce the variance of monthly
and annual aggregates. mvx has the sm/rm/sl experts and `oy` (occurrence only).
- **Check:** this does not move the M indices (§0a). It moves TXx/TNn, GSL, CDD and Rx5day, because shared monthly
  anomalies cluster extremes into the same years.
- **Feature:** a monthly-scale AR(1) anomaly a_m (4-vector, cross-correlated) added to the daily latent means, with
  the variance renormalized to keep N(0,1) margins. Options: GLM monthly covariates (Kim et al. 2012), or PCs of
  monthly regional anomalies simulated as a VAR (the land-only "ENSO-like" mode).
- **Test:** variance ratio of monthly means of the latents and of annual D indices, sim vs truth per cell, on
  existing dumps. This is close to free.
- **Sources:** Katz & Parlange 1998 J. Clim. 11:591; Hansen & Mavromatis 2001 Agric. For. Meteorol. 109:297.

**7. Forcing-dependent persistence.** The chain transitions are fixed. Only the anchor follows the forced wet fraction.
- **Feature:** chain logits plus b_s·Ĝ·flag_{t−1} (gdyn for occurrence).
- **Targets:** CDD and CWD trends.
- **Test:** fit the chain on hist 1850–1900 vs SSP5-8.5 2071–2100, re-anchored to the same wet fraction. Does
  P(w|w) differ beyond its standard error?
- **Rule:** OK. Forcing as a covariate, as in Chandler-Wheater "large-scale covariates".

**8. Weather types from psl / huss / sfcWind** (these are training variables; see the guide). Use per-AR6-region
daily psl EOFs → k-means (K = 4–8) types. The type sequence is simulated by a seasonal Markov chain, whose type
frequencies may depend on Ĝ (an NHMM). Occurrence logits and temperature means are conditioned on the type.
- **Consistency:** fit the conditionals on the true types, and check that the simulated type process reproduces the
  type-persistence law.
- **Targets:** D indices, through coherent multi-variable regimes.
- **Cost:** high. **Test:** G0-a of the latent residuals on the type one-hot.
- **Rule:** OK (ClimX data). **Sources:** Hughes, Guttorp & Charles 1999 Appl. Stat. 48:15; Ailliot et al. 2015
  J. SFdS 156:101.

**9. Neighbour / regional states** (Wilks 1998 multisite; Chandler-Wheater regional covariates). Use yesterday's
regional wet fraction or mean latent as a covariate.
- **Value:** low. Indices are scored per cell after the realization mean, so spatial coherence by itself is worth 0.
  It helps only if the regional state predicts a cell's next day beyond the cell's own lags (G0-a tests this).
- **Cost:** it needs chunks aligned with regions.

**10. Slow-state heteroscedasticity.** `_hs`/`_hsm` used the lag-1 |z| and fattened the margins. The literature
conditions variance on the state (wet/dry, snow, season) instead. If done, use features 1/4 as the variance driver
and keep the rank step. Low priority.

## 2. Ranking (value / cost)

| # | idea | component | cost | why this rank |
|---|---|---|---|---|
| 1 | wet-state temperature (WGEN) | temp dynamics | low (2 regressors, flag already present) | known decoupling in sim; moves tasmax/tasmin marginals (M) and spells (D) |
| 2 | bc v3 threshold-anchored QM + 0 °C frequency anchor | bias correction | low (extends `bc_apply`) | bc is the largest lever (+0.005); ID costs −0.009 |
| 3 | occurrence GLM (intensity, 10-d wet count, run length) | occurrence chain | medium | measured lag-1 gap; CDD/CWD/Rx5day are all < 0 |
| 4 | snowpack degree-day proxy | temp dynamics + bc split | medium | links the ID non-transfer and the largest persistence gap (tasmin DJF) |
| 5 | API soil-moisture proxy | temp dynamics (warm season) | medium | TXx/WSDI hot persistence; known physics |
| 6 | low-frequency variance check → monthly anomaly | latent means | test ≈ free; build medium | run the test now, build only on a gap |
| 7 | Ĝ-dependent chain persistence | occurrence | low | small for SSP2-4.5; cheap test |
| 8 | psl weather types (NHMM) | all | high | — |
| 9 | regional covariates | occurrence | medium | expected ≈ 0 for per-cell scores |
| 10 | state heteroscedasticity | temp | medium | prior negative |

## Top 5 to try first
1. **Wet-state-conditioned tas/up/dn means** (c_t, c_{t−1}). Gate: G0-a residual OLS plus the sim vs truth
   E[up | wet] − E[up | dry].
2. **bc v3:** K-level quantile map with a frequency anchor at 0 °C for tasmax/tasmin (target: ID). Gate: transfer
   correlation of Δ P(tasmax < 0) from recon SSP3-7.0 to SSP1-2.6, with a shuffled control.
3. **Occurrence GLM:** log1p(pr_t), 10-day wet count, log run length beyond 3 d. Gate: logistic deviance drop on the
   truth and the spell survival curves on the dumps. Decide on Option A/B against the `l` memflow feature.
4. **Snowpack degree-day state** conditioning up/dn and splitting bc. Gate: tasmax pile-up at 273 K, then G0-a.
5. **API soil-moisture anomaly** → warm-season tas/up mean. Gate: G0-a by season and hemisphere.
Run the near-free low-frequency variance-ratio check (#6) alongside. Screen each on SSP1-2.6 with CRN pairs; for
dynamics-only features the M-index deltas should be ≈ 0, which serves as the plumbing check.
