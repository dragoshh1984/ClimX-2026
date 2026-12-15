# DESIGN 1 — Conditional generative model of daily fields: "forcing-conditioned marginals × empirical anomaly-year copula"

Status: design + probes (2026-11-25). Experiment-name stem: `cmcop_<marginal>_<extras>_s<seed>`
(e.g. `cmcop_locscale_g_ic10_s0`). Codes: `locscale` = location-scale marginal, `qmap` = quantile-knot marginal,
`g` = conditioned on emulated GMT, `aer` = + local SO2 memory, `ic<k>` = first k target years draw same-year
anomalies from the training SSPs, `R<n>` = realizations, `shr` = spatially shrunk forced-response coefficients.

---------------------------------------------------------------------------------------------------------------

## 1. The method

### 1.1 Plain words

A day of weather at a cell is split into two pieces:

* **the climate of that day** — what a typical 14 July looks like at that cell given how warm the planet is
  (its mean, its spread, and for precipitation its wet/dry balance). This piece is a smooth function of the
  forcing. It is the *only* thing that changes between scenarios.
* **the weather anomaly** — how far today sits from that typical day, in units of the day's spread. Heat waves,
  dry spells, storms, their persistence, their spatial footprint and the coupling between tasmax/tasmin/pr all
  live here. The brief measures that this structure does not change with warming (lag-1 autocorrelation,
  hot-run length, wet persistence all unchanged under +4 K), so we do **not** learn it: we take it from the
  data, as whole years of standardized anomalies for all cells and all four variables at once.

To generate one realization of a target year (say 2063 under SSP2-4.5) we (a) compute that year's
climate-of-the-day from the forcing, (b) draw one whole year of anomalies from the bank of ~337 training
years (historical + two training SSPs, standardized by their *own* forcing), and (c) recombine. Repeating with
different draws gives many realizations; indices are computed per realization by the official code and then
averaged (unweighted). That average is a Monte-Carlo estimate of E[index | forcing] — exactly the quantity the
metric rewards when the truth is one noisy realization.

It is a weather generator in the classical sense (marginals + copula), with the copula taken
non-parametrically from the training run and the marginals learned as a function of forcing. It needs no
autoregressive rollout (so no exposure bias), no neural sampling (so no collapse / too-narrow tails: tails come
from real weather), and sampling one realization is a fused multiply-add over the grid.

### 1.2 Precise formulation

Notation: cell c, day-of-year d ∈ {1..365}, year y, scenario s, variable v ∈ {tas, tasmax, tasmin, pr}.
Transformed variable x = field for temperatures; x = log(pr + ε), ε = 0.1 mm/day, for precipitation
(this makes the dry-day mass part of the location shift, so a shift of the location moves days across the
1 mm wet-day threshold and changes CDD/CWD/R10mm/SDII consistently).

Forcing covariate vector per (s, y, c): φ = [1, ĝ_{s,y}, (ĝ²), a_{s,y,c}], where ĝ is the **emulated** GMT
from forcings (`D.ghat`, two-box EBM fitted on training rows) — used for *training rows as well*, so training
and test are conditioned on the same deterministic function of forcing (no errors-in-variables mismatch, and
internal GMT variability stays inside the anomaly), and a is the per-cell 4-yr-memory SO2 emission token
(`D.local[..., 3]`; aerosol arm only — the column order raw SO2/BC/OM then memory SO2/BC/OM is an
assumption from the harness docstring, verify before use).

Marginal model (stage 1, location–scale version):

    x_{s,y,d,c} = μ_c(d, φ) + σ_c(d, φ) · z_{s,y,d,c}
    μ_c(d, φ)   = Σ_{k<7} Σ_p  β_{c,k,p} h_k(d) φ_p            h = [1, cos/sin(2πkd/365), k=1..3]
    σ²_c(d, φ)  = Σ_{k<5} Σ_p  γ_{c,k,p} h_k(d) φ_p            (fitted to squared residuals, floored)

β by least squares on all N·365 training days per cell (N = 165 + 2·86 = 337 rows), γ by least squares of
r² = (x − μ̂)² on the same design. Stage-1 quantile version (`qmap`): replace (μ, σ) by J = 9 conditional
quantile knots q_c^{(j)}(d, φ) (same linear-in-h⊗φ form, pinball loss, monotone by sorting), and z by the
PIT u = F̂_c(x | d, φ) ∈ (0,1) with linear interpolation between knots and, beyond the end knots, the bank
value's additive excess over the end knot (so real tails are kept, shifted by the end-knot change). As probed:
knots per calendar month, fitted on the residual after the harmonic location fit, from 6 equal-count ĝ bins with a
least-squares line in ĝ — this lets the
*shape* of the distribution change with forcing (snow-line/ice-albedo regions where the cold tail warms faster
than the median; this matters for FD, ID, TNn, CSDI).

Anomaly bank (stage 2): Z_{n} = {z_{s,y,d,c} : all d, c, v} for each of the N training rows n=(s,y): a whole
year × all cells × all four variables, so the empirical copula (space × time × variable, incl. ENSO-scale
interannual modes inside a year) is retained exactly.

Generator: for target scenario s*, year y*, realization r:

    n ~ π_{y*}(n)                   (uniform over N rows; "ic<k>": for y* < 2015+k, uniform over the
                                     training SSPs' rows of the same calendar year — the shared 2015 initial state)
    x̃_{y*,d,c} = μ_c(d, φ_{s*,y*}) + σ_c(d, φ_{s*,y*}) · z_{n,d,c}
    W^{(r)}_{y*} = back-transform(x̃)  (pr = max(exp(x̃) − ε, 0))
    Ŷ_{index}(y*, c) = (1/R) Σ_r index(W^{(r)})_{y*, c}         (official code, per realization, then mean)

As R → ∞ this converges to E_{n~π}[index(μ_φ + σ_φ Z_n)], i.e. the index expectation under the empirical
anomaly distribution — the conditional expectation if (i) the marginals are right and (ii) Z is stationary.

Sampling-noise term: MSE_R = MSE_∞ + E[s²_{idx}]/R, where s²_idx is the between-realization variance of an
annual index (≈ its internal variability). Because R² normalizes by the truth's variance, which is mostly
internal variability, **finite R costs ≈ 1/R in R²** — e.g. R = 16 costs ≈ 0.06 R² per cell, which at this
score level is larger than most method differences. So R ≥ 100 is mandatory for the final run, and the probe
reports both the raw R-score and an unbiased "R → ∞" score (MSE minus the estimated s²/R).

Optional stage 1b (`shr`): spatial shrinkage of the forced-response coefficients β_{c,·,p≥1}: fit per cell, then
replace by a James–Stein / kriging-style blend with a 3×3-neighbour (or region) mean, weight set by the per-cell
coefficient standard error. This is a smoothing of *daily-field model parameters*, not of index maps.

## 2. Why it should work on this metric and data

* **The metric only rewards the forced part.** The truth is one realization, so the optimum is
  E[index | forcing]; anything the emulator gets right about the *specific* weather of a year is unrewardable
  (except via the shared 2015 initial state, which `ic<k>` exploits). The generator therefore only has to get
  (a) the forced change of each marginal and (b) the nonlinearity of each index with respect to the daily
  distribution right. (b) is handled exactly by Monte-Carlo through the official index code (no Jensen error),
  and (a) is a low-dimensional regression with ~123 000 daily samples per cell.
* **What 4 trajectories can identify.** They cannot identify a forcing-dependent *weather structure* at the
  per-cell level (the brief shows it is unchanged, at chance level) — so the design does not try. They do
  identify a per-cell, per-season mean/variance response to ĝ (337 years spanning ĝ ≈ 0 → +4.5 K). Aerosol
  pattern response is identifiable only weakly (SSP3-7.0 is the only high-aerosol future, and is unseen in its
  own fold: AUC 0.99) — the `aer` arm is therefore optional and must be judged on all 3 folds.
* **What is generated vs taken from data.** Generated: the forced marginal (μ, σ / quantile knots). Taken from
  data: everything about weather sequences. This is the opposite split from a neural daily generator, which
  must *learn* persistence and tails from one realization and usually under-disperses them; every
  spell/extreme index (WSDI, CSDI, CDD, CWD, Rx5day, TXx, TNn, R95p) is sensitive to that.
* **Cheap sampling.** One realization = 4 × (86·365·6963) FMAs ≈ 0.9 G-FLOP, < 1 s; the cost is entirely the
  official index computation (same as any renderer). 100 realizations ≈ the harness's quoted 1 h/fold.
* **Different error structure.** Error comes from (i) linear-in-ĝ marginal misfit and (ii) per-cell coefficient
  estimation noise — not from a learned sequence model. Any donor/analog renderer carries the *forced* signal of
  the donor years inside its anomalies; this design removes it (probe: the correlation between ĝ and the annual
  mean anomaly drops from 0.86 in the static fit to ≈ 0.00) and re-imposes the target forcing analytically.

Probe numbers (§4): the location-scale generator scores 0.147 / 0.186 / 0.023 (SSP3-7.0 / SSP5-8.5 / SSP1-2.6, R→∞, stride-4 subset); quantile-mapping precipitation lifts that to 0.157 / 0.202 / 0.027, **mean 0.1285 vs the 0.1446 reference**. It does not beat the reference yet; the shortfall sits in the temperature indices.

## 3. Rule compliance

| Rule | Check |
|---|---|
| 1. Daily fields only | The model outputs tas/tasmax/tasmin/pr daily for every cell; indices are computed by the official code on each realization. The marginal regression is on daily values, never on index values. ĝ is a forcing summary, not an index regression. ✔ |
| 2. No index post-processing | None. The optional `shr` smoothing acts on daily-marginal coefficients before any field exists. ✔ |
| 3. Only unweighted realization mean | Realizations differ only by the anomaly-year draw / seed of one pipeline; mean is unweighted. ✔ |
| 4. No per-index generator | One generator for all indices. ✔ |
| 5. No external data | Only ClimX training fields + provided forcings; ĝ comes from an EBM fitted on ClimX rows (harness `D.ghat`). ✔ |
| 6. No LB tuning; LOSO | Every knob (ε, harmonics, ĝ², aer, ic k, shr strength) chosen on 3-fold LOSO only. ✔ |
| Grey zone (per-member weights across generators) | Not used. `ic<k>` changes the *draw distribution* of one generator for early years (a single emulator drawing training years with forcing/time-dependent probability, the allowed form). Flag to the user anyway because it is a drawing rule tied to the initial state. |
| Technical: per-realization indices; TXx/TNn in K | Indices per realization then averaged; fields stay in K. ✔ |
| Calendar | Generate 365-day years; harness drops 31 Dec 2100. Bank rows for 2014/2100 contain a repeated 30 Dec (harness padding) — harmless at the 1/365 level; can be masked when fitting. |

## 4. Cheapest falsifying test and its result

**Plain version.** The cheapest test of the design is: build the simplest generator (mean and spread that move
with global warming, real anomaly years from the bank), score it honestly on all three held-out scenarios, and
check whether it reaches the reference. It does not, yet: 0.128 vs 0.145. The temperature side is weaker than the
reference. The precipitation side was first actively harmful and became neutral once precipitation was mapped
through quantiles instead of a shift on a log scale. Taking the first ten years' weather from the training scenarios
(they start from the same state) cost a lot.

**Set-up (facts).** Full-resolution folds through `load_fold()`, stride-4 subset of the 6963 land cells
(C = 1741, all 46 regions present), N = 337 bank rows (historical + 2 training SSPs), R = 16 realizations, seed 0.
Indices via the harness `indices()` with the truth's base-period thresholds, 364-day 2100. Scored with my own
re-implementation of the metric (per-cell R² over 86 years, Var > 1e−6, nNSE, cos-lat-weighted region mean, mean
over regions and indices). Sanity check: truth → 1.000. Not the official `score()`: that function needs all 6963
cells, and smoke mode is 300 **Antarctic** cells of a single region, so it is useless for science. The official
smoke score also blends in the cells that are not predicted (all four smoke variants scored an identical 0.1245,
static included). So subset numbers are comparable with each other, and only approximately with the 0.1446
full-cell reference. Hard/typical cohorts were not computed.

**Finite-R correction.** "R→∞" = the score with MSE minus the estimated sampling variance of the R-mean
(per cell-year between-realization variance / R). This is an unbiased estimate of the R → ∞ score. It matters:
R = 16 costs 0.03–0.04 in the score (e.g. 0.1122 raw → 0.1465 R→∞ on SSP3-7.0).

| variant | marginal tas/tx/tn | marginal pr | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | 3-fold mean |
|---|---|---|---|---|---|---|
| `cmcop_static_R16` (control: no forcing) | static loc-scale | static loc-scale (log) | −0.0329 | −0.1262 | −0.1798 | −0.113 |
| `cmcop_locscale_g_R16` | loc-scale in ĝ | loc-scale in ĝ (log) | 0.0234 | 0.1465 | 0.1860 | 0.1186 |
| `cmcop_locscale_g_ic10_R16` | as above + same-year IC draws 2015–24 | ← | — | 0.1227 | — | — |
| `cmcop_locscale_g_qmappr_R16` | loc-scale in ĝ | **qmap in ĝ** | **0.0265** | **0.1573** | **0.2016** | **0.1285** |
| reference (brief; full cells, official scorer) | | | 0.0379 | 0.1775 | 0.2183 | 0.1446 |

Fold spread for the best variant: 0.027–0.202 (the same ordering as the reference: SSP1-2.6 ≪ SSP3-7.0 < SSP5-8.5).
The gap to the reference is −0.011 / −0.020 / −0.017. It is consistent across folds, so it is not fold noise
(the noise of a 3-fold mean is ≈ 0.0003; the subset-vs-full-cell offset is unknown, estimated at ≲ 0.005).

Per-index R→∞ nNSE, `cmcop_locscale_g_qmappr` (SSP3-7.0 | SSP5-8.5 | SSP1-2.6):
FD .143|.181|−.022 · SU .285|.402|.013 · ID .182|.246|−.007 · TR .326|.427|.044 · GSL .608|.599|.548 ·
TXx .244|.361|−.046 · TNn .178|.273|−.029 · WSDI .440|.566|.000 · CSDI −.030|−.029|−.043 ·
Rx5day −.007|−.004|−.010 · CDD −.006|−.005|−.009 · CWD −.007|−.007|−.009 · R95p .005|.010|−.010 ·
SDII .001|.008|−.010 · R10mm −.003|−.003|−.012.

What the probe establishes:
* **The bank is clean.** After conditioning, the correlation between ĝ and the annual-mean tas anomaly z is
  −0.003…−0.009 (it is 0.84–0.89 under the static fit). The forcing is in the marginal, not in the anomalies.
* **Precipitation:** a location-scale model on log(pr + 0.1) is *worse than no forcing at all* for every pr index
  (e.g. SDII −0.081 vs −0.052 static on SSP5-8.5): one shift moves the dry-day mass and the wet-day intensities
  together, which is wrong. Per-month quantile mapping in ĝ removes the damage (all pr indices ≈ 0, R95p/SDII
  slightly positive) and is worth +0.007 to +0.016 per fold. Precipitation indices are at the noise floor for this
  design: there is almost no forced signal to capture at the per-cell level.
* **GSL ≈ 0.4–0.6 even for the static control.** A constant-in-expectation generator cannot earn R² > 0 on a
  forced trend, so this is a structural/calendar artefact shared by every generator (likely an edge year). Do not
  credit GSL to any method.
* **CSDI is negative on every fold** (−0.03 to −0.04). Cold spells relative to the 1961–1990 10th percentile
  become rarer with warming, so the expected CSDI collapses towards 0. A small mismatch in the cold tail (location-
  scale cannot change shape) shows up as bias. This is the first target for `qmap_all`.
* **The shared-initial-state draw hurts** (SSP3-7.0 0.1465 → 0.1227), see risk 6.

Not run (compute: the qmap build is ~15 min per variable per fold at 1741 cells on one core): `qmap_all`
(quantile-mapped temperatures), `aer`, `shr`, ĝ². These are the next arms, in that order. The falsifying criterion
for the whole design is in §6.

## 5. Implementation plan

The probe code is the skeleton: `experiments/tformer/designs/design1_probes/probe_qmap.py` (location-scale +
qmap) and `probe_locscale.py` (location-scale only), with their JSON results next to them. They read a per-fold
stride-4 cache that they rebuild from `load_fold()` on first run (the cache path points to a scratch directory;
change `SP` before reuse). Run: `uv run python probe_qmap.py ssp370 16 4 qmap_pr` from the repo root.

### 5.1 Files / functions (new, nothing existing is touched)

* `src/climx/cmcop.py`
  * `design(g, kind, K) -> (n·365, K·P)` harmonic ⊗ forcing design matrix (kind ∈ static | g | g2 | g_aer).
  * `fit_location(X, M) -> beta (K·P, C)`: one BLAS normal-equation solve for all cells at once
    (`(MᵀM)⁻¹ MᵀY`, Y reshaped (n·365, C)); per-cell aerosol column ⇒ per-cell 21×21 solves via `einsum`, chunked.
  * `fit_scale(r, M5)`: same on r², floor at 1e−3·var.
  * `fit_quantiles(r, g, levels, n_bins=6)`: per cell × month, quantiles of r in equal-count ĝ bins, LS line in ĝ
    → `(a, b)` of shape (12, C, J); `knots(a, b, g)` sorts along J (non-crossing).
  * `pit(x, knots) / ipit(pos, exc, knots)`: piecewise-linear CDF between knots + additive excess beyond the end
    knots (keeps the real tail of the bank day, shifted by the end-knot change). Round-trip error 0 to fp precision.
  * `build_bank(D, cfg) -> (params, bank)`; bank = float32 (N, 365, C) per variable (location-scale: z;
    qmap: knot position + excess), N = 337 training rows of the fold.
  * `realize(params, bank, g_target, rng, cfg) -> fields var -> (86, 365, C)`; one bank row per target year, shared
    by all cells and variables; pr = max(exp(min(x, xmax_c)) − 0.1, 0), xmax_c = log(1.5 · training max).
* `scripts/run_cmcop.py --fold {ssp126,ssp370,ssp585,ssp245} --cfg configs/cmcop/<name>.yaml --R 128 --seed 0
  --workers 14`: loads fold via `eval_harness.load_fold`, builds once, maps `realize → indices()` over realizations
  in a fork Pool (chunks of cells to bound memory), accumulates the **unweighted** mean and the per-realization
  variance (for the R→∞ diagnostic), calls `score(name, D, mean_idx)`. For ssp245 (submission): training = all three
  SSPs + historical (N = 423 rows), forcing ĝ from the same EBM, write daily fields per realization through the
  existing submission path (not part of this design).
* `configs/cmcop/*.yaml`: marginal type per variable (`locscale` | `qmap`), covariates, harmonics K_μ=7, K_σ=5,
  quantile levels, ε=0.1, xmax factor 1.5, ic schedule, R, seed.

### 5.2 Training procedure / data

Deterministic least squares — no SGD, no epochs, no checkpoints. Data: `D.hist` (165 y) + `D.ssp[s]` for the two
training SSPs (2·86 y) at all 6963 cells; covariate ĝ = `D.ghat[key]` for every row (historical rows from any key,
identical). Memory for full C: X float32 337·365·6963·4 B = 3.4 GB per variable; fit in cell chunks of ~1000 (the
design matrix is shared, so chunking is exact).

Hyperparameters (defaults from the probe; tune only on 3-fold LOSO): harmonics 7 (mean) / 5 (variance), ĝ linear,
6 ĝ-bins for quantiles, J = 25 levels (0.005 … 0.995), ε = 0.1 mm/day, pr cap 1.5× cell max, R = 128.

### 5.3 Sampling and scoring

For each realization r (seed = base + r): draw 86 bank rows uniformly with replacement (or a stratified scheme:
realization r, year t uses row (π_t(r)) with π_t a per-year random permutation of the N rows, so that at R = N every
row is used exactly once per year — removes duplicate-draw noise), generate the 4 fields, `indices(fields, D=D)`,
accumulate. Mean over r (unweighted) → `score()`. Report raw and R→∞-corrected scores and the per-index table,
overall / hard / typical, on all 3 folds.

### 5.4 Compute per fold

* Build: ~2–3 min per variable on 4 threads for 1741 cells in the probe ⇒ ≈ 10 min per fold for 6963 cells (BLAS-
  bound; quantile fitting adds ~5 min).
* Sampling: ~0.5 s per realization (FMAs + interpolation).
* Indices: probe = 16 realizations × 1741 cells in ≈ 150–250 s wall on 4 workers (incl. sampling) ⇒
  ≈ 0.03 CPU-s per realization·cell ⇒ R = 128 × 6963 cells ≈ 7 CPU-h ⇒ **≈ 30–45 min per fold at 14 workers**
  plus the build — the same envelope as any renderer (index computation dominates).
* The qmap PIT/inverse-PIT loop in the probe is slow (≈ 15 min for pr alone at 1741 cells, single-threaded
  `take_along_axis`); for production vectorise over rows in chunks or move it to torch on the GPU (it is a gather
  + lerp), otherwise `qmap_all` on 6963 cells costs ~4 h of build per fold.

## 6. Risks and abandonment criteria

Risks, most likely first:

1. **Temperature-index gap to the reference is not closed by a better marginal.** The probe's temperature indices
   fall short (see §4). If `qmap_all` + `aer` + `shr` do not lift the 3-fold mean above ~0.135 on the subset
   scorer, the linear-in-ĝ per-cell marginal is the limit, and what's left is the forced-pattern estimate. The next
   formulation to try is a *pooled* marginal: a small network μ_θ(d, cell-embedding, forcing history) trained on
   all cells jointly (it is still a daily-field marginal, so rule 1 holds), feeding the same bank.
2. **SSP3-7.0 aerosol pattern unseen in its own fold** (AUC 0.99). A linear `aer` term is extrapolated there.
   Judge it on all three folds; do not keep it on a single-fold gain.
3. **Bank contamination.** If the marginal misfits, the residual forced signal stays in z and is re-imposed
   randomly (that is noise, not bias, but it costs R²). Diagnostic printed per run: corr(ĝ, annual mean z), must be
   ≈ 0 (probe: −0.003…−0.009 vs 0.84–0.89 static).
4. **Precipitation tails.** Generated values beyond the training max are capped (1.5×); the cap is a field-level
   choice, document it. qmap's additive-excess tails keep the real bank tail.
5. **Finite R.** ≈ 1/R loss in R². Use R ≥ 128 (or the stratified per-year permutation). Never compare runs with
   different R without the R→∞ correction.
6. **Early-year initial-state trick hurts as implemented.** Drawing the training SSPs' same-year anomalies for
   2015–2024 *always* cost 0.024 on SSP3-7.0 (0.1465 → 0.1227): two shared-IC samples with ρ ≈ 0.05–0.25 are mostly
   noise. If revisited, draw them with probability p_t ≈ 2ρ_t/(1+ρ_t) (≤ 0.4, decaying to 0 by 2025), with ρ_t
   measured on the training pair.

Abandon (as a submission candidate, not as a direction — that call is the user's) if, after `qmap_all`, `aer` and
`shr` on the official full-cell harness at R = 128, the 3-fold mean is below 0.140 **and** its per-cell errors are
correlated > 0.9 with the reference renderer's errors (then it is neither better nor differently wrong). Keep it as
a field-level component if it wins on precipitation indices (rule 4 allows temperature from A, precipitation from B).
