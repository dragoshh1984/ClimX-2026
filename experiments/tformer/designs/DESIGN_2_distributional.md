# DESIGN 2 — Distributional regression emulator (GAMLSS-lite + PIT weather templates)

Status: design + probes, 2026-11-25. Author: independent design agent (not anchored on prior emulator code; the
only prior artefact used is the *prediction file* of the 0.1446 reference run, as a same-cell score baseline).
Proposed experiment name root: `distreg_<knobs>_s<seed>` (e.g. `distreg_loc-g_scale-g_occ-g_s0`).

---

## 1. Method

### 1.1 Plain words

For every land cell and every variable we fit **how the whole distribution of daily values moves with the
forcing**, not just its mean: where it sits (location), how wide it is (scale), and for rain how often it rains
(≥ 1 mm) and how heavy wet days are. Each parameter is a smooth function of the day of the year (a few Fourier
harmonics) times a small number of forcing covariates (forced global warming, its slow component, local aerosol
emissions). The fit pools *all* training years at that cell (337 per LOSO fold: 1850–2014 + two SSPs; 423 for the submission), so the forced change is
estimated from the whole forcing range, not from a window of years.

The weather itself — day-to-day persistence, spell lengths, the shape of the tails — is measured to be stationary
(brief: lag-1 autocorrelation, hot-run length and wet persistence are unchanged at +4 K). So we keep it from the
training data: every training day is turned into a *probability rank* under the distribution fitted for its own
year ("this day was the 93rd percentile of its year's distribution"); a training year's sequence of ranks is a
**weather template**. To make a daily field for a target year we take a template and read each rank back through
the distribution fitted for the target year's forcing. Repeating that with many templates gives many
realizations of the same emulator; the official code computes the indices of each, and we take their unweighted
mean, which estimates E[index | forcing].

### 1.2 Precise formulation

Notation: cell c, variable v, year y, day-of-year d ∈ {0..364}. Covariate vector z_y (global) and z_{y,c}
(local). Fourier basis h(d) = [1, cos(2πkd/365), sin(2πkd/365)]_{k=1..K}, K = 3 (7 functions).
Every parameter θ is linear in the tensor basis:

    θ_{v,c}(d, y) = h(d)ᵀ B^θ_{v,c} [1, z_y]          B^θ ∈ R^{(2K+1) × (1+q)}

**Temperatures** (tas, tasmax, tasmin, fitted separately):

    x_{y,d} = μ(d,y) + σ(d,y) · ε_{y,d},        log σ²(d,y) = h(d)ᵀ B^σ [1, z_y]
    ε_{y,d} ~ G_{v,c}   (unknown, empirical; stationary by assumption)

Fit: OLS for B^μ; then a log-residual² regression for B^σ (Gaussian pseudo-likelihood / Harvey's method) with the
intercept re-calibrated so that mean(e²/σ²) = 1. (Full GAMLSS would iterate μ/σ by weighted ML; one pass was
enough in the probe.) Optional third moment (stage 2): a Tukey-g/skew term
x = μ + σ·(ε + λ(d,y)(ε² − 1)) with λ = h(d)ᵀ B^λ [1, g_y] — only if the stage-1 PIT residuals show a forced
skewness trend (diagnostic in §5, step 4). Superseded by the B-spline shape term of §1.3 after the probe.

**Precipitation** — a hurdle model with the *index* wet threshold τ = 1 mm:

    π(d,y) = P(pr ≥ τ) = logistic( h(d)ᵀ B^π [1, z_y] )                       (IRLS, daily Bernoulli rows)
    log pr | pr ≥ τ  = m(d,y) + s(d,y) · η,   log s² = h(d)ᵀ B^s [1, z_y],    η ~ Q_{c} (empirical, per cell)

**Covariates z_y** (all known for SSP2-4.5): the forced GMT ĝ_y (energy-balance emulation from forcings, *not*
the realised GMT, so internal variability of the training runs is not regressed in), later [ĝ_fast, ĝ_slow]
(two-box components), and the cell's own SO2 emission memory a_{y,c} (log1p, 4-yr exponential, centred on training
years). q = 1 in the probe (ĝ only).

**Pooling / regularisation** (only 4 trajectories): (i) every coefficient is shared across all 365 days through
K = 3 harmonics — 7 × (1+q) numbers per parameter instead of 365; (ii) all training years (337 per fold) enter every fit; (iii)
stage 2: empirical-Bayes shrinkage of the forced-response columns B[:,1:] toward the AR6-region mean,
B̃_c = (V_c⁻¹ + Λ_r⁻¹)⁻¹ (V_c⁻¹ B̂_c + Λ_r⁻¹ B̄_r), V_c from a 5-year block bootstrap of the cell fit, Λ_r the
between-cell spread in region r (method-of-moments). Intercept columns are never shrunk (they carry the local
climatology, which is well determined).

**From distributions to daily sequences** (the copula step). For a training day, the PIT under its own year:

    temperatures:  ε_{y',d} = (x − μ(d,y')) / σ(d,y')                            (kept as is, no Φ needed)
    precipitation: u = (1−π')·min(pr, τ⁻)/τ                       if pr < τ
                   u = (1−π') + π'·F̂_η((log pr − m')/s')          if pr ≥ τ

Target year y*: x* = μ(d,y*) + σ(d,y*)·ε_{y',d}; for rain, u < 1−π* → pr* = τ·u/(1−π*) (dry, sub-threshold
amount preserved), else pr* = max(τ, exp(m* + s*·F̂_η⁻¹((u − (1−π*))/π*))).
If the target forcing equals the template's forcing the map is the identity, so all within-year structure (spells,
5-day sums, tails) is exactly the training model's. Template years are assigned to target years by a random
permutation over the 337 training-fold years (hist + 2 SSPs); realization r uses templates perm[r, :].

**Estimator of the index.** Î_k(y*) = (1/R) Σ_r I_k(W^{(r)}_{y*}), I_k the official index code applied to the
whole 86-year field of realization r — an unweighted mean over realizations of one emulator.

### 1.3 Revision forced by the probe: a forcing-dependent *shape* (distribution regression in PIT space)

The probe (§4) shows location–scale is not enough: the shape of the daily distribution changes with forcing
(cold tails shrink much faster than warm tails at high latitude), and a location–scale map applied to
far-away templates gets the threshold counts and extremes wrong in the late, high-latitude years. The fix keeps
the formulation distributional and makes the standardised quantile function itself a smooth function of forcing:

    x = μ(d,y) + σ(d,y) · Q_ε(u; d, y),     Q_ε(u; d, y) = Q₀(u; d) + Σ_{j=1}^{J} b_j(u) · h(d)ᵀ Γ_j · (ĝ_y − ḡ)

with b_j a J = 6 B-spline basis on u ∈ (0,1) (logit-spaced knots so the tails get resolution), Q₀ the pooled
empirical quantile function of ε, and Γ_j ∈ R^{2K+1} the forced shape change per basis function. Fit: for every
(cell, year, month) take the empirical quantiles of ε at 21 levels, regress on (ĝ_y − ḡ) with the B-spline × Fourier
design (ridge on second differences in u); monotonicity in u is enforced by rearrangement (sorting Q, Chernozhukov
et al. 2010). Map a template day: u = F_ε(ε; d, y') under its own year, then ε* = Q_ε(u; d, y*). The same
construction applies to the wet-day intensity η. With a correct shape term the whole 337-year template pool is
usable, which is what removes the MC-noise cap of analogue templates.

**Stage 1b (interim, already measured):** analogue templates — each target year draws its R templates among the
N training years whose forced GMT is closest (N = 60 in the probe). This shrinks the shape-extrapolation distance
instead of modelling it. It is a single generator with forcing-dependent template probabilities, i.e. the
"one emulator" construction the project rules explicitly allow (757634), not a blend. Cost: at most N distinct
templates per target year, so its MC-noise floor is ≈ 0.5/N nNSE.

## 2. Why it should (or should not) work on this metric — measured headroom

### 2.1 Plain version

The pitch for a distributional model on this metric was: (a) a smooth, pooled fit of *how the distribution
moves* should have less estimation noise than empirical quantiles taken from windows of years; (b) modelling scale
and rain occurrence explicitly should get threshold counts (FD, ID, SU, TR, R10mm) and the rain indices right.

The measurements below say the room for (a) and (b) is **small**. The 0.1446 reference already tracks the forced
trend about as well as a curve fitted *to the held-out truth itself*. What is left is mostly the **level** of each
cell's index (a per-cell offset), half of which is the truth's own noise and cannot be predicted, plus rain indices
that sit at ≈ 0 for everybody. A distributional model can only win where its *level* or its *rain response* is
better. The probe shows the first version (random templates) is clearly worse (−0.018); with forcing-analogue
templates it comes within 0.004–0.005 of the reference on both LB-relevant folds — close, not better.

### 2.2 Measured headroom (full 6963 cells, truth vs. the reference predictions; analysis only)

| fold | reference | in-sample quad fit of truth on ĝ (ceiling-ish, +≈0.017 optimism) | ref, per-cell mean bias removed (oracle) | ref, per-cell affine recalibration (oracle) |
|---|---|---|---|---|
| SSP1-2.6 | 0.0379 | 0.0284 | 0.0567 | 0.0710 |
| SSP3-7.0 | 0.1775 | 0.1659 | 0.1922 | 0.2063 |
| SSP5-8.5 | 0.2183 | 0.2111 | 0.2329 | 0.2510 |

(The scorer used here reproduces the official per-fold numbers 0.0379 / 0.1775 / 0.2183 exactly.)

- **Trend shape is not where the gain is.** A per-cell quadratic in forced GMT fitted *in-sample* to the held-out
  truth (3 free parameters per cell, so optimistic by ≈ p/n ≈ 3/86 in R²) scores *below* the reference on all
  folds. Per index the in-sample fit beats the reference by only 0.02–0.04 (FD, TXx, TNn, WSDI), about the
  size of its own optimism.
- **GSL is a calendar artefact**: GSL scores 0.54–0.60 in the reference but only 0.02–0.12 for the smooth fit:
  most of its R² comes from the 364-day 2100 in cells where GSL is otherwise constant. Any emulator that keeps
  fields 365 days long and uses `indices()` gets it automatically (the probe reproduces it: 0.50–0.55).
- **Level bias is the main headroom, and half of it is noise.** Standardised squared level bias
  b² = ((mean pred − mean truth)/sd_truth)², cell mean: reference 0.02–0.05 on temperature indices (0.03–0.09 in
  SSP1-2.6, signed warm: TR +0.16 sd, WSDI +0.15, TXx +0.10, FD −0.10), 0.02–0.03 on rain indices. The
  irreducible floor (variance of the truth's own 86-year mean, AR(1)-corrected) is ≈ 0.005–0.011. So at most
  ≈ 0.01–0.04 of b² is fixable, worth ≲ +0.01 per fold.
- **The SSP1-2.6 warm bias is a covariate problem, not a distribution problem**: `D.ghat` for held-out SSP1-2.6
  is −0.17 K too cold in 2015–29 and +0.14 K too warm in 2060–2100 (SSP3-7.0: −0.09 / +0.07). Any model conditioned
  on ĝ inherits this; the probe's B variant has the *same* SSP1-2.6 bias pattern as the reference (TR b = +0.13
  vs +0.15, WSDI +0.12 vs +0.15, TXx +0.09 vs +0.10).
- **Rain indices**: the reference sits at −0.015…+0.017; the in-sample ceiling minus its optimism leaves real
  forced signal of ≈ 0.01–0.03 nNSE per rain index, in SSP3-7.0/5-8.5 only. Six indices × 0.01–0.02 / 15 ⇒ the
  whole rain block is worth ≲ +0.005 on the 3-fold mean, even if solved.

So the honest upper bound for *any* forcing-only emulator over the reference is roughly +0.01–0.02 per fold, and
a distributional model only earns it by getting the per-cell **level** and the **rain response** better.


## 3. Rule compliance

| Rule | Check | Verdict |
|---|---|---|
| 1. Output daily fields; no index maps, not even as a component | The model's parameters are **distributions of daily values** (μ, σ of tas/tasmax/tasmin; wet-day probability at 1 mm and log-intensity location/scale for pr). Nothing is fitted to an index, no index is regressed on GMT, no GEV of annual maxima. The output is (86, 365, C) daily arrays per realization, handed to `indices()`. The 1 mm hurdle threshold is a property of the *daily* distribution (it is where the official code cuts wet/dry), not an index value. | OK |
| 2. No post-processing of index maps | None. Any correction (bias, variance) is applied to μ/σ/π of the daily fields before `indices()`. | OK |
| 3. Only an unweighted mean over realizations of one emulator | Realizations differ only by which training-year template they read through the *same* fitted distributions; Î = (1/R)Σ_r I(W_r). Temperature and precipitation come from the same emulator (same templates). **Forbidden shortcut flagged:** control variates / antithetic index differences (Î = mean_r[I(T_r→y*) − I(T_r→z₀)] + Ī(z₀)) would cut MC noise a lot, but they are a signed combination of index maps from different field sets → not allowed. | OK (as specified) |
| 4. No per-index choice of generator | One generator for all 15 indices. A field-level combination (e.g. tas from this model, pr from another) is allowed but is not proposed. | OK |
| 5. No external data / pretrained climate models | Fitted only on the ClimX training fields and the provided forcings; the forced-GMT covariate is ClimX's own energy-balance fit (`D.ghat`) or a refit on training rows. No default FaIR parameters. | OK |
| 6. No LB tuning; LOSO | All knobs (K harmonics, covariate set, shrinkage) are chosen on the 3-fold LOSO mean with spread; the LB is used at most to compare 1–2 finished variants. | OK |
| Tech: indices per realization, then mean | Yes; fields are never averaged. | OK |
| Tech: TXx/TNn in K, 364-day 2100, row order | Fields are in K / mm day⁻¹; `indices()` handles the 2100 calendar; submission writer is the existing `full_submit`-style path (row order there). Fields stay 365 days long (31 Dec padded). | OK |
| Grey zone | No per-cell weights across generators. Stage 1b (analogue templates) draws training years with **forcing-dependent probabilities inside one generator** — the construction the project rules name as allowed (757634). Flag it to the user before any submission anyway; the stage-2 shape term removes the need for it (uniform template draws). | flag, believed OK |


## 4. Cheapest falsifying test and its result

### 4.1 The test

*Claim under test:* "a smooth parametric forced change of each cell's daily distribution, pooled over all
training years, read through stationary PIT weather templates, gives an E[index | forcing] at least as good as
the 0.1446 reference."

*Cheapest falsifier:* fit the stage-1 model on a 1/8 subset of land cells (870 cells, every 8th of the harness's
6963; all 46 regions represented), render R = 30 realizations for held-out SSP3-7.0 (and SSP1-2.6), score with a
local re-implementation of the official region-wise nNSE (verified: reproduces 0.0379 / 0.1775 / 0.2183 for the
reference on all cells), and compare with the **reference's own predictions on the same 870 cells**. MC noise is
handled by scoring the two R/2 halves too and extrapolating, assuming the noise term ∝ 1/R:
s(∞) ≈ 2·s(R) − s(R/2). (For analog templates drawn without replacement from N candidates, the extrapolation
target is the N-template mean and the extrapolation changes — see the note ‡ under the table; the R = N = 60
runs need no extrapolation.)

Sanity checks passed before trusting numbers: (i) **identity test** — mapping a training scenario's templates
to its own covariates reproduces its indices to < 2·10⁻³ (CDD) and 0 for all temperature indices, and
`indices()` on the raw training fields equals the stored truth exactly (max |diff| = 0); so the PIT/hurdle
mapping is not a source of bias. (ii) Covariate columns of `D.local` identified by correlation with global
emissions (col 1 = SO2 4-yr memory, r = 0.96).

### 4.2 Results (870-cell subset; "ref" = the 0.1446 run's predictions on the same cells)

| variant (all K=3 harmonics) | what differs | fold | score R=30 | halves R=15 | est. R→∞ | ref same cells |
|---|---|---|---|---|---|---|
| `distreg_loc-g` (A) | location + occurrence on ĝ, no scale change | SSP3-7.0 | 0.1379 | 0.1245 / 0.1213 | 0.153 | 0.1741 |
| `distreg_loc-g_scale-g` (B) | + log-scale on ĝ (temps, log-intensity) | SSP3-7.0 | 0.1412 | 0.1273 / 0.1247 | 0.156 | 0.1741 |
| B | | SSP1-2.6 | 0.0146 | −0.0015 / −0.0021 | 0.031 | 0.0355 |
| `distreg_..._so2g` (D) | B + global SO2 covariate | SSP3-7.0 | 0.1413 | 0.1273 / 0.1244 | 0.157 | 0.1741 |
| `distreg_..._g2_gslow` (E) | B + ĝ² + slow ĝ (30-yr EMA) | SSP3-7.0 | 0.1414 | 0.1273 / 0.1252 | 0.157 | 0.1741 |
| `distreg_..._near60` (B-N60) | B, templates = 60 training years nearest in ĝ to the target year (mean |Δĝ| 0.42 K) | SSP3-7.0 | **0.1611** | 0.1449 / 0.1465 | 0.169 ‡ | 0.1741 |
| B-N60, R = 60 (all 60 candidates, exact for this N) | | SSP3-7.0 | **0.1699** | 0.1605 / 0.1627 (R=30) | — | 0.1741 |
| B-N60, R = 60 | mean |Δĝ| 0.25 K | SSP1-2.6 | **0.0304** | 0.0211 / 0.0237 (R=30) | — | 0.0355 |
| B-N120, R = 120 | mean |Δĝ| 0.66 K | SSP3-7.0 | not scored — killed by the 30-min probe cap at r = 100/120 | | | |

‡ With templates drawn without replacement from 60 candidates the R→∞ limit is the 60-template mean:
s(60) ≈ s(30) + (s(30) − s(15))/2 = 0.169 (the naive 1/R extrapolation would say 0.1765 — that is the wrong
target here).

Per-index (SSP3-7.0, R→∞ estimates; ref in brackets): B: FD 0.165 (0.195), SU 0.278 (0.321), ID 0.197 (0.213),
TR 0.320 (0.360), TXx 0.277 (0.311), TNn 0.178 (0.198), WSDI 0.447 (0.458), rain indices −0.03…0.00 (−0.008…+0.010).
A vs B: the scale term **helps the cold side** (FD 0.101 → 0.165, ID 0.162 → 0.197) and **hurts the warm side and
rain** (SU 0.310 → 0.278, TR 0.347 → 0.320, SDII −0.011 → −0.030).

### 4.3 What the probe says

- **Falsified as specified (stage 1 with random templates): yes.** At R → ∞ the location–scale model is
  ≈ 0.018 below the reference on SSP3-7.0 and ≈ 0.005 below on SSP1-2.6. Covariates are not the problem: adding
  global SO2, ĝ² or a slow-warming term changes the score by < 0.001.
- **Where the loss is (diagnosed, not guessed):** the error is a per-cell *level* bias, concentrated in the
  **late period** (2071–2100 standardised b² = 0.67 for FD vs 0.06 in 2015–44; TR 1.21 vs 0.10) and at
  **|lat| ≥ 60°** (TR b² 1.49, FD 0.29 vs 0.04 in the tropics). Its spatial pattern correlates 0.6–0.76 with the
  reference's own (smaller) bias.
- **Mechanism:** a template read through a distribution fitted at a far-away forcing keeps the *shape* of its own
  climate. A location–scale family cannot change the shape, so hist-era (cold, sea-ice) templates mapped to
  +3 K carry the wrong skewness: the scale term that shrinks the cold tail correctly also (wrongly) shrinks/grows
  the warm tail, as the A/B split shows. Restricting templates to forcing analogues (|Δĝ| 0.42 K instead of
  ≈ 1.5 K) removes most of the deficit (0.141 → 0.161 at equal R), which confirms the mechanism.
- **Analogue templates, exact R = N = 60:** SSP3-7.0 0.1699 vs 0.1741, SSP1-2.6 0.0304 vs 0.0355; LB-proxy
  mean(126, 370) 0.1002 vs 0.1048 (−0.0046). Per index it *beats* the reference on GSL (0.589 vs 0.563, 0.537 vs
  0.513) and FD in SSP1-2.6, ties within 0.005 on FD/ID/TNn/WSDI/TXx in SSP3-7.0, and is still behind on SU
  (−0.017) and the rain indices (−0.004…−0.010). The remaining gap is about the size of its MC floor with only
  60 distinct templates (s(60) − s(30) = 0.008 on SSP3-7.0, 0.008 on SSP1-2.6, and still rising), so it is
  **inconclusive whether a larger pool or the shape term would pass the reference** — the N = 120 run that would
  answer it was cut by the probe time cap.
- **MC noise is a first-order cost**: at R = 30 the noise term costs ≈ 0.015 nNSE (s(R) − s(R/2) ≈ 0.015 on
  SSP3-7.0); prediction year-to-year roughness is 0.19–0.30 truth-sd vs 0.04–0.06 for the reference. Any version
  of this emulator needs R ≳ 240 distinct template-year draws per target year, or a forcing-dependent shape so
  that *all* 337 templates are usable (analogue restriction caps the number of distinct templates).


Probe code (throwaway, not part of the repo): `/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/dist2/p8.py`
(fit + render + score on the subset; `NEAR=<N>` env for analogue templates, variants A/B/D/E), `sc.py` (scorer),
`an.py`/`an2.py` (bias diagnostics), `p9.py` (identity test). Truth was used only inside the scorer/diagnostics.

## 5. Implementation plan

Stage 1 = the probe pipeline promoted to full resolution; stage 2 = the fixes the probe says are needed. Every
step below is scored with `score()` on all 3 folds and reported with spread and hard/typical cohorts.

**Files**

- `src/climx/distreg.py` (new, ~300 lines)
  - `fourier_basis(K) -> (365, 2K+1)`
  - `covariates(D, key, spec) -> (n_years, C, q)` — spec codes: `g` (forced GMT `D.ghat`), `gslow` (ĝ convolved
    with exp(−t/30 y)), `so2g` (global gSO2, standardised on training years), `so2l` (local SO2 memory
    `D.local[...,1]`, centred per cell).
  - `wls_batched(XO, X, y, w)` — per-cell weighted LS with a *shared* design: the Gram is `XO.T @ w` where
    `XO` holds the P(P+1)/2 products of basis columns (one BLAS call for all cells). For local covariates the
    design is per cell: use the block identity X_c = [H⊗z_glob, H⊗a_c] and accumulate the Gram from per-year
    sums Σ_d H(d)H(d)ᵀ ⊗ z_y z_yᵀ (365× cheaper than daily rows, exact).
  - `fit_temperature(x, X) -> (Bμ, Bσ, ε)` and `fit_precip(pr, X, tau=1.0) -> (Bπ, Bm, Bs, η-quantiles, U)`
    (IRLS 6–8 iterations for π; log-residual² regression with re-calibrated intercept for σ, s).
  - `shrink_to_region(B, V, region)` — stage 2 empirical-Bayes shrinkage of the forced-response columns.
  - `render(params, templates, years) -> fields` — the PIT map of §1.2 for one realization.
- `scripts/run_distreg.py` (new): `--fold`, `--spec g+so2g`, `--K 3`, `--scale/--no-scale`, `--R 240`,
  `--name distreg_<spec>_K3_scale_s0`, `--workers 14`; loops cells in chunks of ~500 (memory), templates in
  chunks of realizations, calls `eval_harness.indices` per realization and accumulates the unweighted mean;
  writes `score()` run dir + a `params_<fold>.npz` with the fitted B's for audit.

**Fitting procedure per fold** (training rows = historical 1850–2014 + 2 training SSPs = 337 years ×
365 days): build covariates → for each 500-cell chunk: temperatures (3 OLS + 3 log-residual² WLS), precipitation
(IRLS logit + 2 masked WLS + per-cell η quantiles at 2001 levels) → PIT arrays ε (Y,365,C) float32 and U.
Probe cost: 870 cells, 4 threads, 224–395 s (box loaded) → full 6963 cells ≈ 30–50 min on 4 threads, ≈ 10 min on
14. Memory: per 500-cell chunk ≈ 6 GB in float64.

**Rendering and scoring**: realization r, target year i uses template year perm[r, i] (a random permutation
of the 337 training years, so each target year sees R distinct templates). **R must be ≥ 240** (see §4: at R=30
the MC noise costs ≈ 0.015 nNSE). For each realization build the four (86, 365, C) fields, call
`indices(fields, D=D)`, add I/R to the accumulator, then `score(name, D, acc)`. Index cost measured: ≈ 13–22 s
per realization per 870 cells on 4 loaded threads → full grid ≈ 2 min per realization single-process; 240
realizations at 14 workers ≈ 35–60 min per fold (same order as the brief's ≈ 1 h/fold).

**Order of experiments** (each 3-fold, full 6963 cells; revised after the probe):
1. `distreg_locscale-g_near60_R60` — stage 1b exactly as probed (B + analogue templates, all 60 candidates per
   target year). Reproduces the probe at full res; ≈ 60 realizations ⇒ ≈ 15–25 min/fold at 14 workers.
2. `distreg_locscale-g_near120_R120` and `_near200_R200` — the bias/noise trade-off of the analogue pool
   (larger N: lower MC floor, larger |Δĝ|). Pick N on the 3-fold mean.
3. `distreg_shape-g_K3_J6_R240` — §1.3 shape term, random templates from the full pool, R = 240. This is the
   formulation's real test; compare with step 2's best.
4. `distreg_shape-g_near…` — shape term + mild analogue restriction, if 3 and 2 are close.
5. Rain block: no-scale intensity (A) vs shape-term intensity, judged on the 6 rain indices only *as a
   diagnostic*; the submission choice is the whole-emulator 15-index score (rule 4: no per-index generator).
6. Stage 2 shrinkage to region, then the field-level hybrid only if the rain block is better than the
   reference's.

**Wiring to the harness (per fold):**

    D = load_fold(fold)
    M = distreg.fit(D, spec)                      # parameters + PIT templates eps/U for D.train years
    acc = {k: 0 for k in INDEX_ORDER}
    for r in range(R):
        f = distreg.render(M, D.forcing/ghat[fold], template_years[r])   # var -> (86, 365, C) float32
        I = indices(f, D=D)                                              # official definitions
        for k in acc: acc[k] += I[k] / R                                 # unweighted mean, rule 3
    score(name, D, acc)

For the SSP2-4.5 submission the same `render` runs with ĝ[ssp245] and SO2 for ssp245, all three SSPs + hist
as training rows, then the existing submission writer (Kelvin TXx/TNn, row order
`(year−2015)·55296 + i_lat·288 + j_lon`).

## 6. Risks and abandon criteria

**Risks (ordered by how much they threaten the score)**

1. **Shape extrapolation (measured, the main one).** Location–scale + random templates is 0.018 below the
   reference on SSP3-7.0 at R → ∞. If the shape term of §1.3 cannot close that gap, the formulation has no
   advantage over a nonparametric quantile-delta map, which already changes every quantile freely.
2. **MC noise vs. template-pool size.** The estimand is an expectation over weather; with R = 30 the noise costs
   ≈ 0.015. Analogue templates cap distinct draws at N (noise floor ≈ 0.5/N: 0.008 at N = 60). The shape
   term is what allows N = 337. Control variates would fix this cheaply but are **forbidden** (signed combination
   of index maps, rule 3).
3. **Covariate error is inherited.** `D.ghat` is −0.17 K / +0.14 K off for held-out SSP1-2.6 (early / late).
   Any ĝ-conditioned model has the reference's SSP1-2.6 warm bias (the probe's bias pattern matches the
   reference's: TR b = +0.13 vs +0.15). This is not fixable inside this design; it needs a better forced-GMT
   emulator (a separate component, e.g. a two-box fit with scenario-shared parameters and an
   aerosol-efficacy term, fitted on training rows only).
4. **Scale/intensity extrapolation blow-ups.** A log-scale linear in standardised global SO2 produced a
   blown-up cell (Rx5day b² = 19, R95p 4.9 in variant D). Coefficients on covariates that leave the training
   range need clipping of the linear predictor to the training range per cell, or shrinkage (stage 2).
5. **Rain indices stay ≈ 0.** Headroom there is ≤ +0.005 on the 3-fold mean even if solved, and the probe's
   hurdle model is slightly worse than the reference (SDII −0.03 vs +0.004 with the scale term; −0.011 without).
   Use the no-scale intensity (A) for rain until the shape term exists.
6. **Calendar/GSL.** GSL is 0.5–0.6 of free score from the 364-day 2100; keep fields 365 long and let
   `indices()` drop 31 Dec — never "fix" 2100 in the fields.

**Abandon criteria (numbers, not verdicts — the call is the user's)**

- The shape-term model (§1.3), at R ≥ 240 on all 6963 cells, is below the reference on **both** SSP1-2.6 and
  SSP3-7.0 by more than 2× the seed-noise floor (≈ 0.0008 on a 3-fold mean) ⇒ the formulation does not earn
  its place as a standalone emulator.
- Even then, keep it as a **field-level component** candidate only if its rain indices are ≥ the reference's
  (rule 4 permits temperature from one generator and rain from another).
- Do **not** abandon on stage-1 numbers: they are a plumbing-level test of the simplest family.

