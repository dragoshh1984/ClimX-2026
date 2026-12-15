# DESIGN 4 — Inverse optimal control / learning to rank for the ClimX emulator

Design name used below: `ioc_maxent_donor` (max-entropy donor policy over shifted training years), plus the
closest variant that survives the probe, `ioc_transport` (learned donor→target transport cost).

**Bottom line.** I built the most natural IOC/LTR emulator and tested it on all 3 LOSO folds. The
learned cost added nothing: +0.0001 over uniform on the 3-fold mean, which is below seed noise. Picking
the top-ranked candidate was catastrophic (3-fold mean −0.142). The reason is structural. On this
metric, what wins is how many roughly interchangeable realizations get averaged, not how well they
are ranked. A max-entropy IRL policy fitted to this metric goes back to near-uniform on its own. So
LTR as a selection mechanism does not fit the problem. Section 7 gives the one variant that does fit
(learning the *transport* cost, not the *ranking* cost). Its expected ceiling is roughly the current
reference, so it is only worth building as a cheap extension of an analogue sampler, not as a new
direction. The terminal verdict belongs to the user.

---

## 1. Method

### Plain words
A future year is made by borrowing one whole real year of daily NorESM2-MM weather from the training
runs: one of the 165 historical years, or the 2×86 years of the two training SSPs. That year is then
"moved" to the target year's forcing by a field-level shift: warmer by the local warming pattern
times the GMT difference, wetter/drier by a multiplicative precipitation factor. Which year to borrow
is drawn at random from a probability that a learned **cost** sets: cheap donors (close in forcing,
small shift needed) are drawn more often. The IOC part is how the cost is learned. On held-out
*training* scenarios (inner LOSO), we look for the cost under which the realization mean of the
official indices best matches the held-out run, scored with the metric itself. Each realization is
one draw of donor years, rendered to daily fields. The submission is the unweighted mean of the
indices over many draws.

Role assignment in IOC language:
- **Expert / demonstrations**: the NorESM2-MM trajectories themselves. Each held-out training scenario is
  one demonstration of "what the climate system does under forcing F".
- **Policy**: π_θ(d | y), a distribution over *actions* = donor years d (with their shift) for target year y.
- **Cost**: c_θ(y, d) = θ·φ(y, d), a linear cost over pair features (forcing distance, aerosol distance,
  shared-initial-state indicator, era).
- **Max-entropy IRL**: π_θ(d|y) ∝ exp(−c_θ(y,d)), the Gibbs/max-ent policy. Its temperature is folded into
  ‖θ‖: θ→0 is the uniform (max-entropy) policy, ‖θ‖→∞ is "top-1 ranking".
- **Learning to rank**: a two-stage retrieve-then-rerank. Retrieval takes the M nearest donors by |ΔGMT|.
  Reranking is a listwise softmax over those M with the *metric of the expectation* as the listwise loss,
  not a pairwise relevance label.

### Precise math
Donor pool for outer fold o: 𝒟 = {hist 1850–2014} ∪ {2015–2100 of each training SSP}, with true GMT g_d and
global SO₂ s_d. Target year y in 2015–2100 of scenario o, with emulated GMT ĝ_y (`D.ghat[o]`, a two-box
fit on training rows) and s_y.

Field shift (fitted on the donor pool only, per cell c, calendar month m, variable v):
- b_{v,c,m} = OLS slope of the monthly mean of v (pr: log(monthly mean + 0.1)) on GMT across pool years.
- T'_{d→y}(t) = T_d(t) + b_{T,c,m(t)}·(ĝ_y − g_d) for T ∈ {tas, tasmax, tasmin}
- pr'_{d→y}(t) = pr_d(t)·exp(b_{pr,c,m(t)}·(ĝ_y − g_d)).

Candidates: C_y = the M = 48 donors with the smallest |ĝ_y − g_d|.
Features φ(y,d) = [(ĝ_y − g_d)², ((s_y − s_d)/σ_s)², 1{cal-year(d)=y, d∈SSP}·e^{−(y−2015)/5}, 1{d∈hist}].
Policy π_θ(d|y) = softmax_{d∈C_y}(−θ·φ(y,d)).

Expected index (the infinite-draw limit of the unweighted realization mean):
Î_k(y,c) = Σ_{d∈C_y} π_θ(d|y) · I_k[field'_{d→y}](c). Here I_k is the official index k computed on the
*shifted daily field* of donor d. Indices are computed per donor/realization and only then averaged.

IOC objective (inner LOSO, never touching the outer held-out scenario):
θ* = argmax_θ (1/|inner|) Σ_{(t, pool)} rnNSE(Î^θ_{t|pool}, I_t),
where rnNSE = mean over 15 indices of the mean over AR6 regions of the cos-lat-weighted mean over cells
of R²/(2−R²), with R² = 1 − MSE_t/Var_t. For outer fold o, the inner pairs are
(t | hist + the other training SSP) for each training SSP t, and shifts are refit on each inner pool.
The objective is smooth in θ because the bank I_k[field'_{d→y}] is precomputed. Optimised with Adam,
150 steps, θ initialised at 0 (uniform).

Deployment: realization r draws d_r(y) ~ π_θ*(·|y) independently per target year and renders
field'_{d_r(y)→y}. R realizations go through `indices()` and are averaged with equal weights.

### Why the metric decides against ranking: the decomposition
Per cell, let the truth be I = μ + ε with Var(ε) = σ² (internal variability, which dominates: even the
true smoothed quantiles only score ≈0.12). A K_eff-sample mean of exchangeable shifted donors has
error b + ε̄_K, with E[(Î − I)²] = σ² + b² + σ²/K_eff, where K_eff = 1/Σπ². Ranking can only lower b
(shift-misspecification bias) by concentrating π on donors that need a small shift, and that
necessarily lowers K_eff. The facts in the brief say donors become exchangeable after a mean shift:
autocorrelation, run lengths and wet-day persistence are unchanged under +4 K, and the
shared-initial-state correlation is ≈0 after 2025. So ∂b/∂(concentration) is small and the σ²/K_eff
term dominates. IOC then *correctly* learns "be maximally entropic". A worked micro-example with the
probe numbers follows below.

---

## 2. Does it work on THIS metric and data? Probe results

Probe: 230 land cells (5 per AR6 region, rng 0; all 46 regions), full resolution, all 3 LOSO folds,
M = 48 candidates per target year. The truth indices were checked against `indices()` on the
same cells (max abs diff 0.0, so the cell mapping is exact). The reference model (the 0.1446 run,
`pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0`) was scored on the **same 230 cells** with
the same scorer, so the comparison is paired.

| variant | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | 3-fold mean | K_eff |
|---|---|---|---|---|---|
| reference (0.1446 run), same 230 cells | 0.0349 | 0.1803 | 0.2201 | **0.1451** | ~100–250 draws |
| `ioc_maxent_donor`, learned θ (ΔGMT only) | 0.0257 | 0.1731 | 0.2150 | 0.1379 | 47.5–48.0 |
| `ioc_maxent_donor`, learned θ (ΔGMT+ΔSO₂) | 0.0256 | 0.1731 | 0.2151 | 0.1379 | 47.4–47.9 |
| `ioc_maxent_donor`, learned θ (all 4 features) | 0.0256 | 0.1726 | 0.2149 | 0.1377 | 46.7–47.2 |
| uniform over 48 nearest (θ = 0) | 0.0258 | 0.1731 | 0.2141 | 0.1377 | 48 |
| uniform over 16 nearest | 0.0080 | 0.1552 | 0.2006 | 0.1213 | 16 |
| uniform over 4 nearest | −0.0618 | 0.0821 | 0.1301 | 0.0501 | 4 |
| top-1 nearest ("pure ranking") | −0.2490 | −0.1176 | −0.0592 | −0.1419 | 1 |

Learned θ per outer fold, as [ΔGMT², ΔSO₂², shared-IC, hist]: 126 → [0.77, −0.15, 5.85, 0.68];
370 → [0.10, −0.30, −1.10, 0.64]; 585 → [0.21, −0.07, −2.24, 0.09]. The shared-initial-state weight
flips sign across folds, so it is noise. The inner-LOSO gain over uniform was 0.0001–0.0015, and it
did not transfer to the outer folds.

What the numbers say:
1. **The learned cost is flat.** Learned minus uniform is ≤ +0.001 on every fold, and the sign is
   mixed. That is below the stated 3-fold seed noise (0.0002–0.0004) times a few. Fact: in this
   formulation, inner-LOSO IOC finds no exploitable ranking signal.
2. **K_eff is the whole story.** The scores fit score(K) ≈ a − b/K very well. From the K = 16 and K = 48
   points per fold: b ≈ 0.43 / 0.43 / 0.32, giving an asymptote a ≈ 0.0347 / 0.182 / 0.221, mean
   **≈ 0.146**. The 4→16 step predicts the 16→48 step to within 0.001. Hypothesis (not verified,
   because a bank over all ~337 donors costs 7× more): a uniform analogue sampler with this crude
   monthly-mean GMT shift, at infinite draws, lands at ≈ the reference (0.1451 on these cells).
   Bias growth from far donors would pull it below that.
3. **Ranking is anti-aligned with the metric.** Top-1 scores −0.14. Each step towards "pick the best
   candidate" costs about 0.43/K. A learned ranking can only help where the bias reduction per unit
   of concentration exceeds σ²/K_eff², and the probe shows that is not the case here.
4. Corroborating, not anchoring: the score files of other runs in `outputs/tformer/runs` show that
   importance-weighted variants (`*_iw-a*`, `*_iwdraw-a*`) score below the uniform-draw run on
   SSP3-7.0 (0.110–0.173 vs 0.1775). That is consistent with point 3. I read only scores, no code.

Different error structure? Per index (SSP3-7.0, same cells), uniform-48 vs reference:
TXx 0.301/0.313, TNn 0.195/0.204, WSDI 0.446/0.460, CSDI −0.028/−0.014, and all precipitation
indices ≈0 in both. Both are "real weather + forcing shift" samplers, so their errors are expected
to be highly correlated. Error correlation was not measured. And under rule 3, decorrelation
cannot be cashed in anyway, because blending different emulators is forbidden.

---

## 3. Rule compliance

1. **Daily fields out**: yes. Each realization is a complete 2015–2100 daily tas/tasmax/tasmin/pr
   field made from a shifted real donor year. Indices come only from `indices()` on those fields. The
   bank of donor indices in the probe is computed from **shifted daily fields**, never regressed or
   predicted. The IOC loss uses index values only as a *training signal* for θ (a few scalars that set
   donor probabilities). It never produces submission index values. That matches the brief's
   "forcing-dependent probabilities = single emulator" ruling (757634).
2. **No index post-processing**: none. There is no smoothing or bias correction of index maps. The
   field shift happens before the indices.
3. **Unweighted mean only**: the submission is the equal-weight mean over R draws of one generator.
   The probe's π-weighted bank average is just the analytic R→∞ limit of that same unweighted mean.
   The weights are *sampling probabilities inside one emulator*, not blend weights across models.
   Caveat: if π were made per cell or per region, it would start to look like "per-cell realization
   allocation". The design keeps π **global per target year**: one donor per realization-year for the
   whole globe, so fields stay spatially coherent and there is no grey zone.
4. **No per-index generator choice**: θ is shared by all 15 indices and all variables. The loss is the
   mean over indices, never an index-specific policy.
5. **No external data**: only ClimX training fields and forcings. The GMT emulator is `D.ghat` (fit
   on training rows), or a ClimX-fitted two-box model.
6. **No LB tuning**: θ is fitted on inner LOSO only. Outer LOSO is reported on all 3 folds.
   Technical: indices per realization then mean; TXx/TNn in K (from `indices()`); fields kept 365 days.

---

## 4. Cheapest falsifying test, and its result (run)

**Test**: does a metric-trained max-ent cost beat θ = 0 (uniform) on outer LOSO, with shifts and the
donor pool held fixed? Kill criterion: gain ≤ 2× the noise floor (≈ 0.0008) on the 3-fold mean.

**Result**: gain = +0.0001 to +0.0002 (0.1379 vs 0.1377). The criterion fails clearly, not
borderline. Any concentration away from uniform is penalised at ≈ 0.4/K. The test *can* answer
the question it was built for: the inner/outer signal was measurable, and the shared-IC feature
was free to take any sign. It cannot rule out a richer cost with per-region features or
nonlinear φ. But any such cost still trades K_eff for bias, and the measured slope of that trade
is steep.

Run cost: about 21 min for the bank (9 inner/outer combos × 48 candidates × 86 years × 230 cells,
1 process) and about 15 min for the fit. Scripts:
`/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/ioc4/bank.py`,
`/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/ioc4/fit.py`,
log `/tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/ioc4/fit.log`.
The scorer is a re-implementation (region cos-lat mean of nNSE, Var > 1e−6 mask, `F.w` weights).
It is not separately validated against `score()` on all 6963 cells. Its reference numbers on 230
cells (0.0349/0.1803/0.2201) are close to the official full-cell ones (0.0379/0.1775/0.2183).

---

## 5. Implementation plan (if the user still wants it built: `ioc_maxent_donor`, or the §7 variant)

Files:
- `src/climx/ioc_donor.py`
  - `build_pool(D) -> Pool`: donor rows (key, row, year, g_d, s_d) for hist + training SSPs.
  - `fit_shift(D, pool) -> dict[var, (12 or 365, C)]`: per-cell slopes on GMT (pr in log space).
    Extend to the quantile-dependent shift of §7.
  - `features(ĝ_y, s_y, pool) -> (86, |pool|, F)`.
  - `render(D, pool, shift, donor_idx: (86,), ĝ) -> dict[var, (86, 365, C)]`: one realization.
  - `bank(D, pool, shift, targets, cells, M) -> dict[idx, (86, M, c)]`: the training bank. Pack the
    candidates into the cell axis of `indices()` with tiled `thr`, as the probe does.
  - `fit_theta(banks, truths) -> θ`: torch, Adam, softmax listwise objective = rnNSE of the expectation.
- `scripts/run_ioc.py --fold {ssp126,ssp370,ssp585,all} --R 200 --M all --seed 0`: inner banks → θ → R draws
  (d_r(y) ~ π_θ, one global donor per realization-year) → `indices()` per realization (14 workers) →
  unweighted mean → `score(name, D, mean_idx)`.
  Name: `uniformdonor_gshift_M<all|48>_R200[_iocθ]_s0`.

Training per outer fold: refit shifts on each inner pool, build the inner banks on a ~1000-cell
stratified subset (θ is global, so the subset is enough), fit θ in under 1 min, then render on all 6963 cells.

Compute per fold. Measured throughput is about 8.6k cell-years/s per process, including rendering.
- Inner banks, 1000 cells, M = 48: 2 × 86 × 48 × 1000 = 8.3M cell-years ≈ 16 min on 1 process, ≈ 2 min on 8.
- Final render: R = 200 × 86 × 6963 = 120M cell-years ≈ 4 h on 1 process, ≈ 17 min on 14. This is the same
  order as the existing ~1 h per fold evaluation.
- Shortcut: because π is global and the donor years are whole, an exact π-weighted bank over all
  donors (86 × |𝒟| × 6963 ≈ 200M cell-years, ≈ 25 min on 14 workers) gives the R→∞ mean directly.
  Use it as a diagnostic only. The submission should stay R finite draws, so that it is literally an
  unweighted realization mean.

---

## 6. Risks, and what would make me abandon it

- **Main risk, measured**: the learned cost collapses to uniform, so the "IOC" adds nothing beyond a
  uniform analogue sampler. That is what the probe shows. Recommendation: do not build
  `ioc_maxent_donor` as a separate emulator. The user decides whether it is dead.
- **Shift extrapolation**: SSP5-8.5 held out needs shifts of up to 2–3 K applied to SSP3-7.0 donors.
  A monthly-mean shift already reaches 0.215 there, but its bias grows with |ΔGMT|. This, not the
  ranking, is the error that matters.
- **Donor exhaustion for SSP2-4.5**: not a problem. SSP2-4.5 is inside the training forcing envelope
  (AUC 0.47), so many donors need small shifts.
- **Overfitting θ**: only 2 inner pseudo-targets per fold. With 4 scalar parameters this is fine. A
  per-region or neural cost would overfit, and its sign flips (as the shared-IC weight already
  does) would show it.
- **Abandon criteria for the §7 variant**: on the 230-cell paired probe, the learned-transport
  version fails to beat the uniform-48 analogue by more than 0.002 on the 3-fold mean. Or, after
  extrapolating to K→∞, it fails to beat the reference's 0.1451 on the same cells.

---

## 7. Closest variant that does fit: IOC over the *transport*, not over the ranking (`ioc_transport`)

Plain: stop learning *which* year to borrow, and borrow all of them uniformly, because the metric
wants that. Learn instead *how to move* a borrowed year to the target forcing. The moving cost is
the inverse-optimal-transport object. Within each cell and season, the day-of-year quantile map
T_θ(x; Δforcing) is the transport map from the donor climate to the target climate. The IOC step
fits its parameters so that the **expected index of the transported uniform donor ensemble** matches
the held-out run, scored with the actual metric. Matching field moments is not the objective here.

Precise:
- π ≡ uniform over all of 𝒟. K_eff = |𝒟| ≈ 251–337 donors, realised by R ≥ 200 draws.
- T_θ for temperature: x' = x + Σ_j β_{j,c,q(x)}·Δz_j. Here z = (GMT, slow GMT, lnCO₂, local aerosol
  memory), q(x) is the donor's within-month quantile bin (5 bins), and β = β̄ (OLS on the pool) + Δβ_θ.
  Δβ_θ is a low-rank correction: global per (j, q, month) × per-region scalar, a few hundred parameters.
- pr: wet-day-preserving multiplicative map per quantile bin, plus a wet-day-frequency adjustment by
  thresholding the donor's dry/wet day probability (keeps CDD/CWD responsive).
- Loss: rnNSE of the uniform-mean indices on the inner pseudo-targets. It uses a soft relaxation for
  counts and runs (sigmoid(x − thr)/τ for FD/SU/ID/TR/R10mm and the 90/10-pct exceedances, then soft
  run lengths via a cumulative product of soft indicators) and is trained with SGD on cell batches.
  The final θ is checked with the hard official `indices()`.
- Why it might help where ranking cannot: the reference residual lives in b (shift bias), and this
  variant attacks b directly without spending K_eff. Gate #0 to run first: regress the reference's
  per-cell-year residual (truth − pred) on ΔGMT × quantile-bin features with a shuffled control. If
  the correlation is ≈ 0, the shift bias is already absorbed, and §7 should not be built either.
- Expected: a ceiling ≈ the reference (both are "real weather + shift" samplers). The plausible
  upside is in the SSP3-7.0 and SSP5-8.5 temperature-extreme indices (TXx/TNn/CSDI), where uniform-48
  trails the reference by 0.01. It will not beat 0.1446 by a margin that justifies a new pipeline
  unless gate #0 shows structured residual.

Status of §7: designed, not probed (compute budget). Next falsifier: gate #0 above, which is cheap
and CPU-only, then the 230-cell paired bank with M = 48 and a learned Δβ vs β̄.
