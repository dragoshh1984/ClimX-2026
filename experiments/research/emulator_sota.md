# Emulator SOTA vs what ClimX-2026 has tried: research pass, 2026-12-02

This pass was read-only. Nothing was run and no downloaded code was executed. Sources: web literature, the `kaggle` CLI
(forum topic list and kernel list, both read only), and this repo's journals (`experiments/tformer/{JOURNAL,ITERATE,
SHIFT_DIAG,RESEARCH_leaders*}.md`, `experiments/mvx/*`). The deadline is **2026-12-15**, 13 days away.

## Summary
- **Most of the published emulator toolbox is already in this repo**, usually under another name. Pattern scaling
  (LPS) is the shift ridge. Time-shift/warming-level and STITCHES-style level matching are the donor kernel. MESMER-X
  tail scaling was tested as `_lv15` (null: the forced delta is smooth across quantile levels). fldgen/MESMER-style
  variability is donor weather plus the wgen/mvx generators. DiffESM-type generators are `diffgen`. ClimaX-style query
  transformers are `tformer`. Andri's distributional emulator is `distemu`. Two-box and three-box EBMs (the
  FaIRGP-like idea, fitted on ClimX only) are `gmtsm21` and `gmt3box`. The ClimateBench aerosol inputs are `gaer`/`aer`.
- **The literature agrees with the project's own oracle work.** With one realization per scenario, the score is
  limited by how well the per-cell forced response (the "pattern") is estimated, not by weather realism. Lütjens et al.
  2024 show that with fewer than about 6 realizations, linear pattern scaling beats deep nets because the nets overfit
  low-frequency internal variability. Our journal (2026-11-29 17:14) finds that a perfect GMT is worth about
  +0.004 per fold and the remaining headroom is in the pattern.
- **Still untried are the noise-reduction and error-decomposition tools from the forced-response literature:**
  signal-to-noise / reduced-rank patterns, Wells-style pattern-vs-timing error decomposition, per-cell impulse
  responses, and rate-aware (STITCHES) matching. These are ranked below.
- **Kaggle (checked 2026-12-02 via CLI):** no new public main-track kernel since 2026-11-25 (arsen v7) and no new forum
  topic since 2026-11-16 (759538). The UQ track (`climx-uq-track`, 13 teams) has one kernel (avikdas567, 10-18), which
  was not read. KAIST (0.1246, 5 submissions) has published nothing.

## Ideas, ranked by value/cost
Evidence grades: **lit** = published method, **ours** = measured in this repo, **spec** = speculation.

### 1. Wells-style error decomposition of the shift model (analysis; ranks every pattern idea below)
- **Mechanism:** Wells et al. 2023 split pattern-scaling error into (a) *pattern error*, where the cell-vs-GMT slope
  differs between scenarios, and (b) *time-series error*, where the local response leads or lags GMT (land vs ocean,
  aerosol timing). For low-emission scenarios (b) is as large as (a) (lit). Which term dominates decides between
  "scenario-dependent patterns" and "per-cell timescales".
- **Ours:** per cell, compute held-out quantile error vs the true forced response (the `SHIFT_DIAG` estimator):
  (i) as is, (ii) with the slope refit on the held-out SSP (pattern oracle), (iii) with a per-cell time lag or
  low-pass applied to Ĝ (timing oracle). This is analysis only.
- **Expected:** no score impact by itself. It turns the open "+0.014/+0.019 pattern headroom" into a named target.
- **Cheapest test:** CPU minutes on existing quantile caches, 3 folds.
- **Rule check:** analysis only, so OK.
- **Source:** Wells et al., ESD 14, 817 (2023), https://esd.copernicus.org/articles/14/817/2023/

### 2. Reduced-rank / signal-to-noise-maximizing forced patterns (shift model; also feeds mvx's `qsh` marginals)
- **Mechanism:** a per-cell ridge on one realization absorbs local internal variability into the slope. Projecting the
  fitted coefficient maps (per month × level × variable) onto the leading EOFs, or onto S2N-maximizing patterns
  (Wills et al. 2020 low-frequency pattern filtering), keeps large-scale forced structure, including sharp coastlines,
  and drops cell-level noise. This is different from the Gaussian smoothing / pooling probe that failed (JOURNAL
  L684): truncation is non-local and adapts to the data. ClimateBench-era emulators routinely work in EOF space
  for both inputs and outputs (lit).
- **Ours:** `qdm.py` deltas come from the shift ridge. Add `--coef-rank k`, which refits or truncates coefficient maps
  to k components fitted on training scenarios only.
- **Expected:** +0.000 to +0.004 on temperature indices (FD, TR, SU, WSDI, TNn hold the largest pattern headroom per
  SHIFT_DIAG). Risk: the failed pooling probe suggests per-cell signal is already well estimated (spec).
- **Cheapest test:** `SHIFT_DIAG`-style held-out quantile error for k ∈ {5, 10, 20, 50, 100, full}, with a
  shuffled-year control, 3 folds, CPU minutes. Screen only if k < full beats full on ≥ 2/3 folds.
- **Rule check:** smoothing fitted parameters is allowed (759538). Output stays daily fields.
- **Sources:** Wills et al., J. Climate 33, 8693 (2020), https://staff.cgd.ucar.edu/cdeser/docs/wills.forced_climate_reponse.jclim20.pdf;
  Lütjens et al. 2024, https://arxiv.org/html/2408.05288v2

### 3. Rate-aware donor matching (STITCHES) for pangolin's kernel and mvx's bank draws
- **Mechanism:** STITCHES matches 9-year windows on (median GSAT, X·dGSAT/dt) with Euclidean distance, a radius of
  nearest + 0.075 K, and no reuse of a window within one trajectory (lit). Our kernel uses |ΔĜ| only, so SSP2-4.5
  donors at equal Ĝ come mostly from fast-warming SSP3-7.0/5-8.5 years, whose land-sea contrast and aerosol state
  differ. QDM corrects the modelled forced quantiles but not the part the model misses.
- **Ours:** a 2-D kernel exp(−ΔĜ²/2h² − Δṙ²/2h_r²) in `run_tformer.py` donor draws, with ṙ the 9-y Ĝ trend. It is
  one flag.
- **Expected:** small (0 to +0.002). Most likely on SSP1-2.6 (slow warming, donors from fast scenarios) and on
  spell indices carried by donors (CDD, CWD, Rx5day). Evidence against: the `g+gslow` predictor captured ≈ 0 in
  SHIFT_DIAG (ours).
- **Cheapest test (gate #0):** correlate the per-cell held-out residual of `gmtsm21` with the drawn pool's mean Δṙ,
  with a shuffled control. Screen only if r > shuffled.
- **Rule check:** forcing-dependent donor probabilities make one emulator (757634).
- **Source:** Tebaldi, Snyder & Dorheim, ESD 13, 1557 (2022), https://esd.copernicus.org/articles/13/1557/2022/

### 4. Per-cell impulse-response regressors (only if #1 says timing error is large)
- **Mechanism:** spatially resolved impulse-response / Green's-function emulators drive each cell by its own
  convolution of ERF (GHG and aerosol channels separately, shared timescales of about 1 / 10 / 200 y) instead of
  through GMT. Land cells respond faster than the GMT-weighted ocean (lit).
- **Ours:** replace `g, gslow, gaer` in the shift ridge with per-cell ERF convolutions at 3 timescales. ERF is built
  from ClimX concentrations and emissions with coefficients fitted on ClimX only, never default FaIR. Our current
  extras sit at λ = 30 and the ridge nearly zeroes them (`rg` arm), so fit them with separate penalties.
- **Expected:** if #1 shows time-series error of ≥ 30 %, about +0.002 on SSP1-2.6 / SSP2-4.5-like folds; otherwise ≈ 0.
- **Cheapest test:** the SHIFT_DIAG "captured vs shuffled" table with the new predictor set.
- **Rule check:** physics structure fitted on ClimX is OK (751312).
- **Sources:** Womack et al., JAMES 2025 (e2024MS004523); Freese et al., GRL 51 (2024); FaIRGP, Bouabid et al.,
  JAMES 2024, https://arxiv.org/abs/2307.10052

### 5. Port the training-recon field correction (`_bc`, ISIMIP-style bias adjustment) to the shift pipeline
- **Mechanism:** this is trend-preserving bias adjustment (ISIMIP3BASD: adjust in all quantiles, keep the simulated
  trend) with the *training-scenario recon* as reference. In mvx it gave **+0.0049 on two seeds (ours)** because mvx
  had a static per-cell offset.
- **Ours:** run a `--bc-collect` equivalent for `gmtsm21` (recon of each training SSP with the fold model), then the
  rank-band shift on daily fields.
- **Expected:** unknown for qshift. QDM fitted per cell may leave no static offset. If gate #0 passes, about +0.001 to
  +0.003.
- **Cheapest test (gate #0):** correlation between the per-cell index-level error of the in-sample recon and the
  held-out error map (the mvx 07:06 recipe), stride 8.
- **Rule check:** applied to daily fields before the indices, so OK (rule 2). Do not use per-cell index offsets.
- **Source:** Lange, GMD 12, 3055 (2019), https://gmd.copernicus.org/articles/12/3055/2019/

### 6. DTR-based temperature triplet with aerosol-driven DTR (shift model)
- **Mechanism:** ClimateBench treats DTR as a separate target because aerosols damp DTR while GHGs barely move it.
  Mapping tasmax and tasmin independently and then clipping to tasmin ≤ tas ≤ tasmax can bias the threshold-count
  indices (ID, SU, FD, TR). The alternative is to map tas, then the two half-ranges (as wgen and distemu do) with a
  local aerosol term (MBCn-style dependence preservation).
- **Expected:** +0.000 to +0.002 on ID, SU, FD, TR, TXx, TNn (spec).
- **Cheapest test:** held-out forced-quantile error of tasmax/tasmin under both parameterizations, analysis only.
- **Rule check:** OK.
- **Sources:** ClimateBench, https://github.com/duncanwp/ClimateBench; Cannon, MBCn, Clim. Dyn. 2018.

### 7. Precipitation: explicit wet-day frequency adjustment and multiplicative QDM (shift model)
- **Mechanism:** ISIMIP3BASD and Cannon-2015 QDM preserve *relative* precipitation changes and treat the dry-day
  fraction separately. Our `log1p` additive QDM is nearly multiplicative only for large amounts. The wgen W/C variants
  explored this, but the shift pipeline has not.
- **Expected:** small. Precipitation indices carry the least pattern headroom (CWD, Rx5day, CDD below +0.012).
- **Cheapest test:** one SSP1-2.6 screen arm.
- **Rule check:** OK.
- **Source:** Lange 2019 (above).

### 8. Monthly-anomaly → daily two-stage generator (mvx only; costly)
- **Mechanism:** MESMER-M (harmonic seasonal cycle, month-specific variance and skew) produces monthly anomaly fields
  with fldgen-style space-time-coherent variability. DiffESM-style disaggregation then produces daily fields
  consistent with those monthly means (lit). This could help multi-week persistence indices (WSDI, CSDI, GSL, CDD).
- **Expected:** uncertain. The mvx gap is a static level offset (80 % of the gap, journal 06:49), not persistence.
  So this has low priority.
- **Sources:** Nath et al., ESD 13, 851 (2022); Bassetti et al., JAMES 2024, https://arxiv.org/html/2409.11601v1;
  Link et al., GMD 12, 1477 (2019).

**Not recommended or not allowed:**
- MESMER-X GEV fits that output TXx: these predict index values directly (rule 1). The field-level tail version was
  already tested as `lv15` (null).
- ACE, Spherical DYffusion and cBottle *weights*: these are pretrained climate models (rule 5). Spherical DYffusion is
  also not forcing-conditioned. As architectures they offer nothing beyond diffgen for this data size.
- Default FaIR: forbidden.

## Top 5 to try first
1. **Wells-style decomposition** (#1). Analysis only, CPU minutes. Tells whether the pattern headroom is scenario
   pattern or local timing.
2. **Reduced-rank / S2N coefficient maps** (#2). Analysis gate first, then a `--coef-rank k` screen on SSP1-2.6.
3. **Gate #0 for `_bc` on qshift** (#5). Recon-vs-held-out error-map correlation; port only if r > shuffled.
4. **STITCHES rate-aware kernel** (#3). Gate #0 residual-vs-Δrate correlation, then a one-flag screen.
5. **DTR-triplet parameterization** (#6). Analysis-only forced-quantile error comparison, then a screen.

Per-cell impulse-response regressors (#4) move into the top 5 only if #1 shows time-series error ≥ 30 % of the total.

## Other research areas worth a dedicated pass (not yet examined in this project)
- **The irreducible part of the oracle headroom.** The `smooth21` oracle contains the held-out run's own multidecadal
  internal variability. Estimate its variance per cell (low-pass residual spectrum of 1850–1900 historical, or the
  inter-scenario spread of detrended 21-y means). This gives the true ceiling per index and region and stops work on
  headroom that cannot be reached.
- **What makes SSP2-4.5 different from the LOSO folds.** Our LB − LOSO offset is −0.012; arsen's is −0.008. Use
  adversarial validation / PSI on forcing features (Ĝ, ṙ, local SO2/BC/OM, CH4) between SSP2-4.5 years and each
  fold's training years. This shows which predictor the deployment run extrapolates in, and which fold is the most
  deployment-like for each predictor.
- **Where rnNSE mass sits.** Each AR6 region gets equal weight. A per-region × per-index marginal-gain map
  (gmtsm21 vs the oracle) would show whether a few small, noisy regions drive the gap. That would argue for
  region-specific shrinkage of fitted parameters, which is allowed (759538).
- **Organizer GNN/FFNN input representation.** The starter kit uses lagged forcings plus an optional lagged climate
  state (from the ClimX site). The LPS baseline was reviewed in `docs/climx_guide.html`; the GNN design has not been
  reviewed. Read the code only, never execute it.
- **The UQ-track kernel and metric** (`climx-uq-track`, forum 756157): not read. It may describe distributional
  tricks for daily extremes that carry over.

## Sources
- ClimX challenge site: https://ipl-uv.github.io/ClimX/ ; dataset card: https://huggingface.co/datasets/isp-uv-es/ClimX
- ClimateBench v1 leaderboard and baselines: https://github.com/duncanwp/ClimateBench ; v2.0: https://arxiv.org/abs/2610.04558
- Lütjens et al. 2024, internal variability and benchmarking: https://arxiv.org/html/2408.05288v2
- MESMER-X (Quilcaille et al. 2022): https://pmc.ncbi.nlm.nih.gov/articles/PMC9541273 ; MESMER-M: https://esd.copernicus.org/articles/13/851/2022/
- STITCHES: https://esd.copernicus.org/articles/13/1557/2022/
- Tebaldi et al. 2020, emulating extreme indices: https://www.osti.gov/pages/servlets/purl/1728606
- Wells et al. 2023, pattern-scaling errors: https://esd.copernicus.org/articles/14/817/2023/
- Wills et al. 2020, S2N pattern filtering: https://staff.cgd.ucar.edu/cdeser/docs/wills.forced_climate_reponse.jclim20.pdf
- fldgen: https://gmd.copernicus.org/articles/12/1477/2019/
- DiffESM: https://arxiv.org/html/2409.11601v1
- Spherical DYffusion: https://arxiv.org/abs/2406.14798
- FaIRGP: https://arxiv.org/abs/2307.10052 ; Womack/Freese impulse response, AeroGP: https://meetingorganizer.copernicus.org/EGU25/EGU25-6287.html
- ISIMIP3BASD: https://gmd.copernicus.org/articles/12/3055/2019/
