# seqgen — forcing-conditioned sequence generator for precipitation (journal)

Code: `src/climx/seqgen.py` (bank, state tables, semi-Markov successor resampling, wet-day quantile map, pr indices),
`scripts/run_seqgen.py` (fold eval, `verify`). Analysis: `experiments/seqgen/analysis/` (`detect.py`, `compare.py`).
Outputs: `outputs/seqgen/runs/<name>/<fold>/` (`pred_<fold>.npz`, `score_<fold>.json`), logs `outputs/seqgen/logs/`,
smoke `outputs/smoke_runs/seqgen/`. Leaderboard: `LEADERBOARD.md`.

## Run names
`seqgen_lap<w>_k<K>[_reg][_tilt]_qd<s>x<e>_tr<N>_n<R>_gtb21_Tv10_cal364_s<seed>`

| part | meaning |
|---|---|
| `seqgen` | per cell, every day is a real bank day (historical 1933–2014 + the fold's training SSPs) whose predecessor is in the same state as today's simulated day: dry run length (11 bins, 1 … 90+) or wet run length (1, 2, 3, 4+) × amount class (above / below the cell's wet-day median); candidates from the 15-day day-of-year bin of the target day jittered ±7 d |
| `lap<w>_k<K>` | candidates accepted by the analog arm's donor-year kernel: Laplace e^(−\|ΔG\|/w) over the K nearest bank years in forced GMT (rejection sampling) |
| `reg` | candidates restricted to bank years of the realization-year's wet-year regime (tercile of the cell's annual wet-day count; regime drawn per realization-year from a kernel-drawn bank year) |
| `tilt` | forced logit tilt: P(wet today \| yesterday dry / wet) shifted by β·(G_target − G_bank-year), β per AR6 region × season × yesterday class, binomial logistic fit on training rows |
| `qd<s>x<e>` | the analog arm's multiplicative quantile map (8 levels per cell-month, linear in GMT + SO2 term × e, share s of the change), applied to wet days only; wet days stay ≥ 1 mm |
| `tr<N>` | rejection tries per day (the N-th candidate is taken regardless) |
| `n<R>` | realizations |
| `gtb21` | analog v3a's GMT: two-box emulator fitted to the 21-y smoothed GMT |
| `Tv10` | the nine temperature indices come from idxfit v10 (`…prqd0.8c0.5x0.3_pen10_n729…s0`): the scored prediction is the field-level hybrid "v10 temperature fields + seqgen precipitation fields" |
| `cal364`, `s<seed>` | 2100 has 364 days; numpy seed |

## 2026-12-09 20:10 — prior work found before building (read this first)
- The brief's suggested formulation (two-state chain with transition probabilities linear/logistic in forcing, coupled
  to the rendered donor days) was built 2026-12-05 as `_mkv` / `_mkvd` / `_mkve` / `_mkva` (`src/climx/occgen.py`,
  experiments/tformer/JOURNAL.md 00:51–04:56). SSP1-2.6: `_mkv` −0.0166 (CDD −0.133: pooled rates remove the
  year-to-year occurrence variability that annual maxima depend on), `_mkvd` −0.0002, `_mkve` −0.0004 on 3 folds,
  `_mkva` −0.0005. Every random occurrence flip cut a long dry spell (CDD down) or added light days (SDII down).
- A full parametric weather generator `wgen` (run-length occurrence chain, spell bank, temperature year bank) was
  iterated to v22 (experiments/tformer/ITERATE.md): best 0.0353 on SSP1-2.6 vs 0.0379 then-reference; its rain was worse
  than donor rendering on every pr index.
- A persistence gate (2026-12-03, `experiments/tformer/analysis/persist_forcing.py`): region-equal P(dry|dry) +0.0073 ±
  0.0007 in SSP5-8.5 2081–2100 vs 1995–2014, no path dependence beyond decadal noise.
So the question here is narrower: what does the existing work NOT cover? (a) persistence at fixed wet frequency per
region (what a monotone amount map cannot produce), (b) Gate #0 against v10's spell errors, (c) a generator that
synthesizes new sequences from real transitions instead of editing donor years (no random flips inside real spells).

## 2026-12-09 20:15 — detectability of the forced persistence change (ANALYSIS ONLY; analysis/detect.py, detect.json)
Wet = pr ≥ 1 mm. Rows: true dailies, historical 1950–2014 + 3 SSPs (323 years), forcing = 21-y smoothed true GMT.
First-order chain written as (π, r1): π = wet-day frequency, r1 = p11 − p01 = lag-1 autocorrelation of the wet/dry
indicator. A monotone amount map (v10's / the analog arm's quantile map) moves π; only a sequence model moves r1.
Counts pooled per AR6 region (46); z from the year-residual sd with an AR(1)-corrected n_eff; null = GMT permuted in
20-y blocks within each run (keeps between-run contrasts, so it is conservative).

| season | π: regions \|z\|>3 (null) | π median \|slope\| /K | r1: regions \|z\|>3 (null) | r1 median \|slope\| /K |
|---|---|---|---|---|
| DJF | 0.61 (0.31) | 0.0089 | 0.24 (0.10) | 0.0040 |
| MAM | 0.61 (0.39) | 0.0090 | 0.39 (0.16) | 0.0045 |
| JJA | 0.72 (0.41) | 0.0078 | 0.57 (0.24) | 0.0075 |
| SON | 0.57 (0.41) | 0.0099 | 0.46 (0.25) | 0.0063 |
| annual | 0.67 (0.48) | 0.0076 | 0.54 (0.31) | 0.0041 |

- **Detectable, regionally**: r1 has a forced slope above the null in a quarter to a half of the regions. Strongest
  (annual slope /K, z): CAF −0.0157 (−25), WAF −0.0142 (−13), GIC −0.0091 (−11), NWS −0.0074 (−10), NES +0.0108
  (+10), EEU +0.0098 (+9), WCE +0.0115 (+10). Sign differs by region, so global means (the 12-03 gate) look ~0.
- **Size in score terms**: from 1.0 K to the SSP5-8.5 2081–2100 level (3.73 K), the r1 part alone changes the mean
  dry-spell length by a median |Δln| 0.018 (total forced change incl. frequency 0.081), i.e. a median 0.06 sd of the
  interannual log-CDD spread (max 0.40 sd, CAF). Ignoring it entirely costs on average 0.017 sd² of nNSE on CDD at
  the END of SSP5-8.5; the donor pipelines do not ignore it — their donors sit near the target GMT and carry it —
  so the reachable part is the extrapolation tail only.
- **Pathway at equal warming** (1.0–1.35 K, all three SSPs present; 48 / 12 / 13 years): rms z of the scenario
  residuals 1.25 / 1.01 / 1.22 for r1, ≤ 4 % of regions |z| > 3. No path effect, as on 12-03.
- **Gate #0 vs v10** (trend error of CDD / CWD per cell = (truth − v10) in the last minus the first 30 years, relative
  to the cell's level, against the r1-implied relative spell change predicted from the fold's TRAINING rows; null =
  shuffled cells / regions):
  | fold | CDD r cell (null sd) | CDD r region (null sd) | CWD r cell | CWD r region | rms trend err / rms signal |
  |---|---|---|---|---|---|
  | SSP1-2.6 | −0.08 (0.012) | −0.08 (0.15) | +0.10 | +0.28 | 0.096 / 0.006 |
  | SSP3-7.0 | +0.05 (0.012) | −0.10 (0.15) | −0.01 | +0.26 | 0.095 / 0.035 |
  | SSP5-8.5 | +0.02 (0.011) | +0.10 (0.15) | +0.09 | +0.39 | 0.118 / 0.044 |
  CDD: no consistent sign — the signal is not in v10's CDD error. CWD: positive at region level on all three folds
  (z ≈ 1.8–2.5 each), but on SSP1-2.6 the predicted change is 16× smaller than the error, so the correlation is a
  spatial-pattern coincidence there, not a missed forced change; on SSP5-8.5 the implied slope is ≈ 1 (consistent with
  a missed change in extrapolation), explaining ≈ 15 % of the region-level CWD trend-error variance.
- Read: the forced persistence change is real in about a third of the regions, has no pathway dependence, and is
  mostly already inside donor-based predictions. Upper bound for a pure persistence fix: ≲ 0.0005 on CWD on the
  extrapolation fold, i.e. ≲ 0.00004 on the total score. The generator below therefore does not lean on the forced
  persistence term alone (it is an option, `tilt`); its main bet is lower ensemble-mean roughness from sequences that
  are new in every realization while every day and transition is real.

## 2026-12-09 20:20–20:36 — generator v1 built; plumbing on SSP1-2.6
- `scripts/run_seqgen.py verify`: the six pr indices of `seqgen.pr_indices_year` (per year, Rx5day carrying the previous
  year's last 4 days, 2100 with 364 days) vs `climx.indices.annual_indices` and vs the stored truth file on true
  SSP1-2.6 dailies (300 cells × 86 y): max |diff| 0 for CDD / CWD / R95p / R10mm, ≤ 1e-6 (float sums) for Rx5day / SDII.
- Cache facts checked: the 365th day of 2014 and 2100 in `outputs/tformer/cache` is a copy of day 364 (padding);
  those bank days are never candidates.
- Smoke (300 cells, R 16) runs; its score is pangolin's ocean fill, not a result.
- **v1 `seqgen_lap1.5_k160_qd0.8x0.3_tr8_n32_gtb21_Tv10_cal364_s0`** (SSP1-2.6, R 32, 698 s on 8 workers):
  hybrid 0.03938 (hard 0.0299 / typ 0.0499) vs v10 0.04702; pr-6 −0.03016 vs v10 −0.01107, v3a −0.01137.
  Error split (fractions of truth variance; bias / trend / rest / roughness; median |86-y bias| in truth sd):
  | index | v10 (n729) | v3a (n160 det.) | seqgen v1 (n32) |
  |---|---|---|---|
  | Rx5day | 0.0207 / 0.0124 / 0.987 / 0.0015, 0.10 | 0.0215 / 0.0127 / 0.987 / 0.0007 | **0.1706** / 0.0127 / 1.003 / 0.0153, **0.21** |
  | CDD | 0.0208 / 0.0128 / 0.988 / 0.0013, 0.10 | 0.0221 / 0.0130 / 0.988 / 0.0011 | 0.0216 / 0.0137 / 1.020 / 0.0318, 0.10 |
  | CWD | 0.0258 / 0.0134 / 0.985 / 0.0016, 0.10 | 0.0249 / 0.0131 / 0.986 / 0.0010 | **0.0504** / 0.0132 / 1.010 / 0.0258, 0.11 |
  | R95p | 0.0310 / 0.0158 / 0.979 / 0.0026, 0.11 | 0.0296 / 0.0155 / 0.980 / 0.0016 | 0.0293 / 0.0160 / 1.000 / 0.0212, 0.11 |
  | SDII | 0.0264 / 0.0131 / 0.983 / 0.0023, 0.10 | 0.0263 / 0.0133 / 0.985 / 0.0011 | 0.0267 / 0.0148 / 1.008 / 0.0235, 0.11 |
  | R10mm | 0.0348 / 0.0178 / 0.978 / 0.0026, 0.10 | 0.0317 / 0.0188 / 0.981 / 0.0013 | 0.0340 / 0.0189 / 1.001 / 0.0205, 0.10 |
  Reading: (1) the semi-Markov state resampler gets the CDD LEVEL right (bias 0.0216 = v10's 0.0208) — the failure
  of `_mkv` (CDD −0.133) and wgen does not occur, because long dry spells are built from real long-run transitions;
  R95p / SDII / R10mm levels equal v10's. (2) Rx5day is badly biased (0.21 sd; multi-day totals too small): day-by-day
  resampling with a two-class amount state does not keep the amount persistence inside storms; CWD biased too (0.05).
  (3) Roughness is realization noise, ≈ var/R (CDD 0.032 at R 32 → ≈ 0.004 at 243, ≈ 0.0013 at 729 — v10's own
  0.0013): fresh sequences in every realization have NO smoothing from shared donors, so at 243 the generator pays
  ≈ +0.003 of error variance per index over v10 on roughness alone. The bet "lower roughness than v10" is wrong at
  any affordable R; the generator can only win through a lower slow (bias / trend) error.
- v2 = real-block continuation (`--cont p`, name `_cont<p>`): with probability p the next day is the real next bank
  day when the bank's own state there equals the simulated state; jumps (kernel / tilt acceptance) otherwise. Storms
  stay real inside blocks, sequences are still new at every jump. Smoke (`_regst_tilt_cont0.9`, 300 cells): 84 % of
  days continued, 1.3 % of jump draws hit the try cap. Probes `_cont0.9`, `_cont0.97` at R 32 on SSP1-2.6 queued.

## 2026-12-09 20:37–21:00 — v2–v4 probes on SSP1-2.6 at R 32 (iterating bias; roughness at R 32 is ≈ 0.03 for all)
| run (n32, SSP1-2.6) | hybrid score | pr-6 | bias+trend summed over pr-6 | notes |
|---|---|---|---|---|
| v1 base | 0.03938 | −0.03016 | 0.3089 | Rx5day bias 0.171 |
| v2 `_cont0.9` | 0.04067 | −0.02695 | 0.2531 | Rx5day bias 0.0215 (= v10), CWD 0.0322 |
| v2b `_cont0.97` | 0.04050 | −0.02730 | 0.2504 | CWD bias 0.0284; roughness 0.030–0.032 |
| v3 `_cont0.97_anc` | 0.0404 | −0.02762 | — | anchor neutral at this noise level |
| v4 `_regst_cont0.97_anc` | 0.04039 | −0.02765 | 0.2549 | stratified regime: roughness NOT lower (0.033–0.035), CDD bias 0.0216 → 0.0264 |
| v10 (n729) | 0.04702 | −0.01107 | 0.2448 | |
| v10 T + v3a P | 0.04690 | −0.01137 | — | |
- Continuation fixed the storm structure: Rx5day bias 0.171 → 0.021 (v10 0.021). CWD 0.050 → 0.028 (v10 0.026).
  R95p (0.029 vs 0.031) and R10mm (0.033 vs 0.035) biases are slightly BELOW v10's; CDD / SDII equal.
- The pr-6 gap to v10 at R 32 is almost entirely roughness (≈ 0.03 = 1/R). Expected at R 243: ≈ 0.004.
- Regime stratification does not cut roughness: the per-realization variance of annual spell maxima is within-year
  weather, not the wet/dry-year regime. Dropped from the main arm.
- 3-fold queue at R 243, s0: main `seqgen_lap1.5_k160_cont0.97_anc_qd0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0`, then the
  forced-transition arm `…_tilt_cont0.97_anc…`.

## 2026-12-09 21:00–22:16 — main arm, 3 folds at R 243, s0
`seqgen_lap1.5_k160_cont0.97_anc_qd0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (hybrid v10 T + seqgen P; ~20–27 min per fold
on 8 workers): 0.04574 / 0.17998 / 0.21659, mean **0.14744** vs v10 0.14920 (−0.0018) and v10 T + v3a P 0.14918.
Hard / typical 0.0369 / 0.0576, 0.0630 / 0.1921, 0.0835 / 0.2279 (v10 0.0382 / 0.0590, 0.0641 / 0.1938, 0.0846 / 0.2310).
pr-6 −0.01427 / −0.00284 / −0.00169 (v10 −0.01107 / +0.00082 / +0.00471; v3a −0.01137 / +0.00118 / +0.00450).
Per index (126 / 370 / 585), seqgen vs v10: Rx5day −0.0127/−0.0054/−0.0025 vs −0.0100/−0.0038/−0.0015; CDD −0.0161/
−0.0099/−0.0146 vs −0.0117/−0.0052/−0.0061; CWD −0.0142/−0.0083/−0.0118 vs −0.0112/−0.0051/−0.0045; R95p −0.0137/+0.0082/
+0.0159 vs −0.0107/+0.0112/+0.0187; SDII −0.0137/−0.0020/−0.0022 vs −0.0105/+0.0058/+0.0137; R10mm −0.0152/+0.0003/+0.0051
vs −0.0123/+0.0021/+0.0078. Temperature indices identical to v10 by construction.
Error split (analysis/compare_main_n243.json), the two causes:
1. **Roughness** on every fold and index: 0.0046–0.0072 vs v10 0.0013–0.0029 and v3a 0.0004–0.0016. Realization noise
   var/R as predicted. R→∞ estimate on SSP1-2.6 from R 32 (−0.02762) and 243 (−0.01427), score ≈ a − b/R: pr-6 limit
   ≈ −0.0122, still below v10's −0.0111. So on the interpolation fold with no forced signal, the slow error is not
   better than v10's either (bias equal or lower on R95p / SDII / R10mm, but the 2cov with truth is smaller: v10's
   shared donors + month anchor carry more of the truth's early-year state).
2. **Forced change missing on the high folds**: SSP5-8.5 CDD bias 0.048 / trend 0.026 (v10 0.027 / 0.019); CWD trend
   0.033 (0.023); SDII bias / trend 0.031 / 0.029 (0.021 / 0.018); SSP3-7.0 CDD 0.026 / 0.015 (0.020 / 0.012), SDII
   0.024 / 0.016 (0.021 / 0.012). Mechanism (hypothesis, consistent with the numbers): the wet-day-only amount map holds
   occurrence fixed, so the forced wet-frequency change comes only from the kernel-weighted bank, which is centred on the
   target in the interior but cannot reach beyond the bank (SSP5-8.5 late years, target 4.0 K vs bank max 3.2 K) and
   is diluted by the wide Laplace kernel (neff 151 years). v10's quantile map moves days across 1 mm and so carries
   the frequency change; SDII follows because wet-day intensity depends on which days are wet.
   The `tilt` arm (forced logit shift of the transitions, region × season × yesterday class) is the formulation aimed
   at exactly this; it is running on the 3 folds.

## 2026-12-09 22:16–23:27 — forced-transition arm `tilt`, 3 folds at R 243, s0
`seqgen_lap1.5_k160_tilt_cont0.97_anc_qd0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0`: 0.04579 / 0.18003 / 0.21669, mean
**0.14750** (main 0.14744: +0.00006; v10 0.14920). Hard / typical 0.0371 / 0.0577, 0.0630 / 0.1922, 0.0837 / 0.2280.
pr-6 −0.01415 / −0.00272 / −0.00144 vs main −0.01427 / −0.00284 / −0.00169: +0.00012 / +0.00012 / +0.00025, same sign
on all three folds and largest on the extrapolation fold, as the detectability analysis predicts; SSP5-8.5 CDD
−0.0146 → −0.0140, CWD −0.0118 → −0.0114. Fitted β (logit per K, region level, training rows): median |β| 0.035–0.040
after a dry day, 0.018–0.020 after a wet day.
- Why the tilt is this small, besides the small true signal: **95.6 % of simulated days are block continuations**
  (`cont_share`), and the kernel and the tilt act only on the 4.4 % that are jumps. The forced change of the
  transitions therefore reaches ~1/20 of the days. This also dilutes the kernel's own forcing selection within a
  block (a block runs ~25 days of one bank year at any target forcing). Forced-accept share 1.0 / 1.8 / 2.3 %
  (126 / 370 / 585). Wet fraction 0.289 on every fold — it does not move with the fold's forcing.
- Not a verdict (user rule): both arms lose to v10 by 0.0017–0.0018 on the mean, with a measured split into
  (1) realization roughness and (2) a missing forced change of occurrence on the high folds. Next formulations, by
  expected size:
  1. Occurrence-moving amount map: the all-day quantile map of v10 / the analog arm (days cross 1 mm), instead of the
     wet-only map, so the forced wet-frequency change is applied to every day, not only at jumps. Targets the SSP3-7.0 /
     SSP5-8.5 CDD / SDII / CWD bias and trend (≈ 0.02–0.03 of truth variance on SSP5-8.5 CDD).
  2. Tilt applied at continuations too: break a block with probability set by the tilted vs bank transition
     probability of the next day, so the forced transition change reaches every day.
  3. Roughness: only R helps (var/R; estimated ≈ 0.0015 at R 729, v10's level). The generator is ~20 min per fold at
     R 243 on 8 CPU workers, so R 729 is ~1 h per fold. Stratifying the year regime did not help.
  4. A seqgen precipitation side can only beat v10's / the analog's once (1) closes the high-fold gap; on SSP1-2.6 the
     R→∞ pr-6 limit (≈ −0.0122) is still under v10's −0.0111.

## 2026-12-10 00:55–01:35 — v2: all-day quantile map + tilt at continuations (coordinator go; CPU up to 12 threads)
Built (src/climx/seqgen.py `allday_qdm`, `tilted_p`, `tilt_accept`; run_seqgen `--allday --tilt-mode --tilt-cont`):
- `qa<s>x<e>`: the analog / v10 multiplicative quantile map on EVERY day with x > 0 (days cross 1 mm), replacing the
  wet-only map: the forced wet-frequency change now reaches every day, not only jump days.
- `tilt…c`: the tilt also at block continuations: a continuation is kept with probability ratio / rmax (ratio =
  pt / f for a wet next day, (1 − pt) / (1 − f) for a dry one), else the lane jumps through the tilted, kernel-weighted
  draw. Composition check: P(wet) = f·(pt/f)/rmax + (1 − 1/rmax)·pt = pt, exact when the key's wet share f is the
  continuation's own probability.
- `tiltp`: persistence-only tilt. The all-day map already carries the forced frequency change, so a full logit tilt
  on top double-counts it. `tiltp` moves r1 = p11 − p01 by its forced slope (per AR6 region × season, OLS on
  training rows) at fixed π: additive Δp01 = −π b ΔG, Δp11 = (1 − π) b ΔG. Fitted median |b_r1| 0.0056 /K, π 0.318.
  v2 = `qa` + `tiltpc`; v2b = `qa` + full logit `tiltc` (double-counting control).
Plumbing, SSP1-2.6, R 32 (v1 = `…cont0.97_anc_qd0.8x0.3…n32`):
| run | hybrid | pr-6 | CDD bias / trend | CWD bias / trend | SDII bias / trend | roughness |
|---|---|---|---|---|---|---|
| v1 | 0.04040 | −0.02762 | 0.0220 / 0.0137 | 0.0284 / 0.0134 | 0.0262 / 0.0147 | 0.031–0.033 |
| `qa` only | 0.04056 | −0.02722 | 0.0234 / 0.0134 | 0.0264 / 0.0135 | 0.0274 / 0.0137 | 0.031–0.033 |
| v2 `tiltpc_…qa` | 0.04046 | −0.02747 | 0.0250 / 0.0135 | 0.0250 / 0.0144 | 0.0278 / 0.0138 | 0.031–0.033 |
| v2b `tiltc_…qa` | 0.04051 | −0.02735 | 0.0241 / 0.0134 | 0.0267 / 0.0138 | 0.0274 / 0.0138 | 0.031–0.033 |
All four tie within R-32 noise on this fold (no forced signal, as the detectability analysis says). Continuations
95.0 %, of which 0.5 % of days are broken by the tilt. Occurrence (land-mean wet-day frequency, analysis/occ_trend.py):
truth 0.2895, change 2071–2100 minus 2015–2044 +0.0012; v2 0.2895, +0.0001 (rms of the 11-y smoothed difference 0.0008).
Cost: the all-day map roughly doubles the runtime (≈ 70 min per fold at R 243 on 12 workers).
Queued v2 at R 243 on SSP5-8.5, SSP3-7.0, SSP1-2.6 (in that order, the high-signal fold first).

## 2026-12-10 01:35–04:35 — v2 on 3 folds at R 243, s0
`seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` (hybrid v10 T + seqgen P; 60–62 min
per fold on 12 workers): 0.04581 / 0.18052 / 0.21856, mean **0.14830** — v1 tilt arm 0.14750 (+0.0008), v10 0.14920
(−0.0009). Hard / typical 0.0369 / 0.0577, 0.0640 / 0.1927, 0.0840 / 0.2303.
pr-6 (126 / 370 / 585): v2 −0.01411 / −0.00149 / +0.00324; v1 tilt −0.01415 / −0.00272 / −0.00144; v10 (n729) −0.01107 /
+0.00082 / +0.00471; v11 (n729) −0.01090 / +0.00123 / +0.00491; v3a −0.01137 / +0.00118 / +0.00450.
Per index SSP5-8.5, v2 vs v10: Rx5day −0.0025/−0.0015, CDD −0.0060/−0.0061, CWD −0.0051/−0.0045, R95p +0.0165/+0.0187,
SDII +0.0107/+0.0137, R10mm +0.0057/+0.0078. SSP3-7.0: Rx5day −0.0060/−0.0038, CDD −0.0079/−0.0052, CWD −0.0066/−0.0051,
R95p +0.0080/+0.0112, SDII +0.0036/+0.0058, R10mm −0.0001/+0.0021.
Error split, bias / trend (fractions of truth variance), v2 vs v1 vs v10:
| fold | CDD | CWD | SDII |
|---|---|---|---|
| SSP5-8.5 | 0.0272/0.0166 vs 0.047/0.025 vs 0.0271/0.0186 | 0.0248/0.0237 vs 0.031/0.033 vs 0.0218/0.0225 | 0.0222/0.0175 vs 0.031/0.028 vs 0.0205/0.0178 |
| SSP3-7.0 | 0.0212/0.0136 vs 0.026/0.015 vs 0.0201/0.0124 | 0.0209/0.0144 vs 0.020/0.016 vs 0.0190/0.0128 | 0.0202/0.0124 vs 0.024/0.016 vs 0.0211/0.0121 |
| SSP1-2.6 | 0.0248/0.0131 vs 0.0215/0.0134 vs 0.0208/0.0128 | 0.0248/0.0139 vs 0.028/0.013 vs 0.0258/0.0134 | 0.0273/0.0135 vs 0.026/0.014 vs 0.0264/0.0131 |
Roughness v2 0.0048–0.0071 on every fold and index (v10 0.0013–0.0029).
Occurrence trend (land-mean wet-day frequency, 2071–2100 minus 2015–2044; rms of the 11-y smoothed difference to truth):
SSP1-2.6 truth +0.0012 / v2 +0.0001 (0.0008); SSP3-7.0 +0.0019 / +0.0005 (0.0011); SSP5-8.5 +0.0010 / +0.0010 (0.0015).
- Reading: the high-fold occurrence gap of v1 is closed. On SSP5-8.5, the CDD / SDII bias and trend are at v10's level,
  and the CDD trend error is below it (0.0166 vs 0.0186). On SSP3-7.0 the remaining slow gap is small (CDD trend +0.0012,
  CWD +0.0016), and the land-mean wet-frequency trend there is under-reproduced (+0.0005 vs +0.0019). The rest of the
  deficit vs v10 is realization roughness (≈ var/R).
- R→∞ scaling (b ≈ 0.49 per 1/R for pr-6, from the SSP1-2.6 R 32 / 243 pair): going 243 → 729 is worth ≈ +0.0013 pr-6.
  Expected at 729: SSP5-8.5 ≈ +0.0046 (v10 +0.0047, v11 +0.0049); SSP3-7.0 ≈ −0.0002 (v10 +0.0008); SSP1-2.6 ≈ −0.0128
  (v10 −0.0111). SSP5-8.5 is the closest fold → R 729 run there (queued after the 3 folds, started 04:35).

## 2026-12-10 04:35–07:33 — v2 at R 729 on SSP5-8.5 (the closest fold; one fold, not a result)
`seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` ssp585 (2 h 58 min, 12 workers):
hybrid **0.21903** (hard 0.0847 / typ 0.2308) vs v10 0.21914 (hard 0.0846 / typ 0.2310): −0.0001. pr-6 **+0.00442**
(243: +0.00324; predicted from the R scaling +0.0046; v10 +0.00471; v11 +0.00491; v3a +0.00450).
Per index, v2 n729 vs v10: Rx5day −0.0013 / −0.0015, CDD −0.0048 / −0.0061, CWD −0.0036 / −0.0045 (all three spell
indices AHEAD of v10, +0.0002 / +0.0013 / +0.0009); R95p +0.0175 / +0.0187, SDII +0.0118 / +0.0137, R10mm +0.0069 / +0.0078
(intensity indices behind, −0.0012 / −0.0019 / −0.0009).
Split: bias / trend unchanged from 243 (CDD 0.0272 / 0.0166, SDII 0.0222 / 0.0176); roughness 0.0025–0.0040 vs 0.0048–0.0064
at 243 — it fell by only ~0.55×, not the 1/3 of pure var/R: a floor of ≈ 0.0015–0.002 sits in the shared bank / kernel
(every realization draws from the same ~150 effective bank years), the same kind of floor v10 has.
Wet-frequency change +0.0010 = truth.
- Reading: on the extrapolation fold, seqgen's precipitation is now level with v10's on the 3-fold-relevant measure
  (−0.0003 pr-6, −0.0001 total). It wins on spells and loses on intensities. Spell and intensity indices come from
  the same precipitation field, so they cannot be split between generators (that would be a per-index choice).
- Next formulations: (1) port v10's precipitation centring (`c0.5`: share 0.5 of the drawn pool's quantile anomaly
  vs the fitted lines, +0.00065 pr-6 in idxfit) and the donor-side aerosol term (`xd`) into seqgen's map — the
  intensity deficit (R95p / SDII / R10mm) is where v10 and v3a differ from seqgen's map; (2) narrow the donor kernel
  (k / w) to lower the roughness floor; (3) SSP3-7.0 under-reproduces the wet-frequency trend (+0.0005 vs +0.0019):
  check the aerosol (SO2) term's role in occurrence there.

## 2026-12-10 07:35 — v3 build (coordinator go): centring + kernel width; roughness-floor check first
- **Roughness floor** (SSP5-8.5, v2 at R 243 and 729; model rough(R) = c + v/R): floor c = Rx5day 0.0013, CDD 0.0021,
  CWD 0.0028, R95p 0.0019, SDII 0.0016, R10mm 0.0026 vs v10's own roughness 0.0014 / 0.0022 / 0.0023 / 0.0015 / 0.0017 /
  0.0018 (v3a 0.0004–0.0010); v = 0.73–0.96 ≈ the full per-realization variance. So seqgen's excess roughness is
  pure Monte-Carlo noise v/R (≈ 0.001 at R 729, 0 at R → ∞); the floor is at v10's level and is not bank noise a
  narrower kernel would remove — a narrower kernel lowers the effective bank-year count (neff 151 → fewer), which if
  anything adds bank noise. Width is still chosen honestly below (inner tasks), because it also moves bias / trend.
- **xd is already in seqgen**: its map has the SO2 term on both sides (donor knots a + b g_y + c ex_y, target
  a + b (g_y + q ΔG) + c EX_t), which is what `xd` adds to v10 (v10 as scored had it on the target side only).
- **Centring** (`--pr-center`, name `qa<s>c<c>x<e>`): v10 / analog formulation with seqgen's pool = the target year's
  kernel-weighted bank years: pr_corr[t] = c · (Σ_y w_ty q_y − (a + b ḡ_t + c' ēx_t)), added to the donor-side knots
  only (the target side keeps the fitted lines).
- **Inner-task mode** (`--train`, outputs/seqgen/inner, suffix `_only<ssps>`): bank and all fits from hist + the
  listed training SSPs; `--fold` is then another TRAINING scenario of the outer fold, scored for hyperparameter choice
  only. Outer fold SSP5-8.5 → tasks (val SSP3-7.0 | train SSP1-2.6) and (val SSP1-2.6 | train SSP3-7.0).
  Kernel grid at R 32 (with centring): w1.5 / k160 (v2's) vs w0.75 / k80. Criterion: bias + trend summed over pr-6
  (R-robust); pr-6 at R 32 is noise-dominated.
- 08:20 **Kernel width on the inner tasks** (outer fold SSP5-8.5, R 32, with centring; criterion bias + trend summed
  over pr-6): task val SSP3-7.0 | train SSP1-2.6: w1.5/k160 0.3651, w0.75/k80 0.3597; task val SSP1-2.6 | train
  SSP3-7.0: 0.3338 vs 0.3572. Sum 0.6989 vs 0.7169 → keep w1.5/k160. Roughness 0.029 / 0.029 and 0.033 / 0.033:
  width does not move it (as the floor analysis said). Centring correction on the inner tasks 0.010–0.072 mm/day.
  v3 = v2 + `c0.5` (`seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8c0.5x0.3_tr8_n243_gtb21_Tv10_cal364_s0`); screen on
  SSP5-8.5 at R 243 vs v2 0.21856 (gate +0.0003) started 08:21.

## 2026-12-10 08:22 — formulation 3: SSP3-7.0 wet-frequency shortfall (ANALYSIS ONLY; analysis/wetfreq370.py, .json)
Per AR6 region, annual wet-day frequency of the true dailies; forced fit on the outer fold's training rows only
(hist 1950–2014 + SSP1-2.6 + SSP5-8.5), predictors = seqgen's forced GMT (G) and SO2 term (X); change 2071–2100
minus 2015–2044 for SSP3-7.0 (ΔG 1.82 K, ΔX 0.014).
| | region-equal change | cell-weighted change | corr over regions | rmse over regions |
|---|---|---|---|---|
| truth | −0.0052 | +0.0019 | — | — |
| fit G | −0.0064 | +0.0008 | 0.941 | 0.0063 |
| fit G + X | −0.0065 | +0.0008 | 0.946 | 0.0061 (X part −0.00002) |
| seqgen v2 (land mean, cell-equal) | — | +0.0005 | — | — |
Noise: sampling sd of a region's 30-y window difference, median 0.0055.
- The regional pattern of the forced occurrence change is well predicted from training rows (corr 0.94, rmse ≈ the
  noise sd). The land-mean (cell-equal) shortfall that flagged this (+0.0005 vs +0.0019) is mostly NOT reachable: the
  best forced fit gives +0.0008. The remaining +0.0011 is within the held-out run's own noise, carried by cell-heavy
  regions; the score averages regions equally, where the sign is drying (−0.0052) and the fit is close.
- The SO2 term contributes nothing to occurrence on this fold (its change over SSP3-7.0 is small).
- Read: no occurrence lever for SSP3-7.0 from the forced predictors; seqgen's v2 occurrence is within ≈ 0.0003 of the
  best forced fit on the land mean. The diagnostic metric I used before (cell-equal land mean) was the wrong summary for
  a region-equal score; per-region occurrence of seqgen itself is not stored (would need a field dump).

## 2026-12-10 09:28 — v3 screen on SSP5-8.5, R 243: misses the gate (iterate, not drop)
`seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8c0.5x0.3_tr8_n243_gtb21_Tv10_cal364_s0` ssp585: **0.21856** (hard 0.0841 /
typ 0.2303) = v2 0.21856 (gate ≥ +0.0003 not met; SSP3-7.0 and R 729 not run). pr-6 +0.00325 vs +0.00324. Per index v3 /
v2: Rx5day −0.0022 / −0.0025, CDD −0.0063 / −0.0060, CWD −0.0051 / −0.0051, R95p +0.0166 / +0.0165, SDII +0.0109 / +0.0107,
R10mm +0.0056 / +0.0057. Split bias / trend v3 vs v2: SDII 0.0218 / 0.0178 vs 0.0222 / 0.0175; R95p 0.0210 / 0.0186 vs
0.0216 / 0.0179; R10mm 0.0247 / 0.0230 vs 0.0255 / 0.0219 (bias down, trend up by about as much).
- Why centring does nothing here: mean |correction| 0.030 mm/day (idxfit v10: 0.041–0.062). In v10 the centring
  removes the anomaly of a SAMPLED donor set; seqgen's pool for each target year is the whole kernel over ≈ 150
  effective bank years, whose own anomaly vs the fitted lines is already small. The intensity deficit vs v10 (SDII
  −0.0019, R95p −0.0012 at R 729) is therefore not the finite-pool residual.
- Where the SDII / R95p bias can still come from (next formulations, untested):
  (a) the donor kernel's forcing axis: v10 draws donors by predicted warp size (`kwarp`, h 1) and uses Ĝ fitted to
  21-y GMT (`gmtsm21`) with the `ampmsb` amplitude, seqgen uses the analog arm's Laplace-in-GMT kernel and two-box
  `gtb21` Ĝ: the amount map's target and donor-side GMTs differ between the two;
  (b) the all-day map is applied per bank day with the bank year's month; v10 maps whole donor years, so its
  intensity distribution per target month is the donor month's. A check: seqgen v2 vs v10 per-cell SDII bias maps
  on SSP5-8.5 (where, which regions) before building (a).

## 2026-12-10 09:30 — SDII / R95p bias map, v2 (R 729) vs v10, SSP5-8.5 (analysis)
`experiments/seqgen/analysis/biasmap.py` → `biasmap_ssp585.json`. Per cell, in units of the truth's interannual sd: 86-y
mean error, and trend error (2071–2100 minus 2015–2044 mean error).
| | mean bias v2 / v10 | trend error v2 / v10 | corr of the cell bias maps |
|---|---|---|---|
| SDII | −0.033 / −0.034 | **−0.054 / −0.027** | 0.97 |
| R95p | −0.045 / −0.053 | **−0.108 / −0.079** | 0.98 |
- The 86-y bias is the same map in both pipelines (shared bank / map lines). What v2 loses is the TREND: its forced
  intensity increase is too weak, roughly twice v10's shortfall on SDII.
- Worst regions for v2 relative to v10 are wet northern regions where intensity rises: SDII WCE, EEU, WSB, NWN (trend
  error −0.16 to −0.23 vs −0.10 to −0.19); R95p WSB, RAR, EEU, CNA, ENA. v2 is better in WAF, NWS, NSA, SAU, where v10
  overshoots the trend. Over wet-frequency quintiles the extra trend shortfall is spread across all quintiles
  (−0.016 to −0.04 sd), so it is not a dry-cell artefact.
- R10mm in this script is contaminated by fill values in very dry cells (EAN, driest quintiles); ignore it.
- Read: this points at the forcing axis of the amount map (how far the map moves a donor day toward the target), i.e.
  exactly what v4 replaces. Not at the sequence model.

## 2026-12-10 09:35 — v4 built: v10's donor forcing axis inside seqgen (`--axis v10`)
`v10_axis()` in scripts/run_seqgen.py rebuilds v10's fold axis on the CPU from v10's own training-only fit:
- features: v10's 13 shift predictors (g+g2+gslow+co2+gaer+aer), Ĝ = two-box emulator fitted to 21-y GMT (`gmtsm21`),
  standardized on training rows;
- amplitude: target features scaled about their 2015–2080 mean by v10's `_ampmsb` amplitude (SSP5-8.5: 0.946, from
  amp_ms.json — training SSPs only);
- kernel: `h1kwarp` — Gaussian in the warp size, using v10's fitted A (warp.pt) and the residual sd of the training
  monthly means. No K cut;
- bank: historical from 1950 (v10's `bank1950`) + the training SSPs;
- amount map: v10's `prqd0.8c0.5x0.3` exactly (windowed monthly quantiles at 8 levels, lines in standardized Ĝ fitted on
  1850–2014 + training rows; the SO2 term on the target side only, as v10 was scored), applied to every day > 0 with
  the donor year's knots;
- the persistence tilt uses gmtsm21 Ĝ (amplitude-scaled target).
Sequence parts unchanged from v2 (tiltpc, cont0.97, anc, tr8). Name `seqgen_v10ax_bank1950_h1kwarp_ampmsb_tiltpc_cont0.97_anc_prqd0.8c0.5x0.3_tr8_n<R>_gmtsm21_Tv10_cal364_s0`.
Kernel on SSP5-8.5 (all cells): neff 192 / 170 / 79 / 31 at 2015 / 2050 / 2075 / 2100; mean donor Ĝ minus target
+0.19 / −0.35 / −0.56 / −0.97 K (bank edge at the end). No knob to choose: every v4 setting is v10's, so the inner tasks
are not needed (they also cannot be run for this axis: v10 has no warp fit on hist + one SSP).
Smoke (300 cells, R 4): runs, 0.1678 (smoke, not a result).

## 2026-12-10 10:30 — v4 screen on SSP5-8.5, R 243: misses the gate (iterate, not drop)
`seqgen_v10ax_bank1950_h1kwarp_ampmsb_tiltpc_cont0.97_anc_prqd0.8c0.5x0.3_tr8_n243_gmtsm21_Tv10_cal364_s0` ssp585:
**0.21835** (hard 0.0842 / typ 0.2301) vs v2/v3 0.21856 → −0.0002, gate (≥ +0.0003) not met; SSP3-7.0 and R 729 not run.
pr-6 +0.00273 (v2 +0.00324). Per index v4 / v2: Rx5day −0.0027/−0.0025, CDD −0.0065/−0.0060, CWD −0.0052/−0.0051,
R95p +0.0155/+0.0165, SDII +0.0105/+0.0107, R10mm +0.0048/+0.0057. Wall 55 min (map on every day > 0: chunks 3.5× v2).
Split bias / trend: SDII 0.0223/0.0184 (v2 0.0222/0.0175, v10 0.0205/0.0178); R95p 0.0222/0.0197 (v2 0.0216/0.0179).
Kernel at R 243 run: neff mean 130, 2100 31; centring |corr| 0.051 mm/day (v10 0.041–0.062: now matches).
- Read: matching v10's forcing axis does NOT close the gap; the trend error even grows slightly. So the per-cell trend
  shortfall in the bias map is not the forcing axis of the amount map.
- Where the gap to v10 actually is (v2 R 729 vs v10, per-year excess squared error in truth-sd², land cells,
  scratch analysis): SDII 2015–19 +0.014/yr, 2020–29 +0.001, 2030–59 +0.003, 2060–2100 +0.003 (total +0.0035);
  R95p +0.014 / +0.001 / +0.001 / +0.006. The first 5 years carry 4–10× the average excess → v10's shared-start
  anchor (`ancm`: fitted per-year anchor fractions from the training SSPs' cross-scenario correlation, plus a monthly
  splice of early 2015 from same-year donors) is stronger than seqgen's `anc` (0.6 e^(−t/1.5)). The detrended
  realization-mean ↔ truth correlation is also higher for v10 (R95p 0.026 vs 0.012, SDII 0.013 vs 0.008).
  Error split at R 729: v2's "rest" exceeds v10's by 0.003 (SDII) / 0.002 (R95p), beyond its roughness excess.
- Next formulations: (1) v10's anchor rule inside seqgen (PS.anchor_correlations → fit_anchor_decay → anchor_fracs,
  plus the month splice of 2015); the early-year excess alone is ≈ 0.0008 of SDII's 0.0035; (2) the late-period
  (2060–2100) R95p excess, which is at the bank edge where neither kernel reaches the target.

## 2026-12-10 11:35 — v5 = v2 + idxfit v10's anchor rule (`ancv10`), SSP5-8.5 screen at R 243: misses the gate
Per-year check first (v2 R 729 vs v10, scratch analysis): the 2015–19 excess is almost all in **2015 itself**
(SDII +0.042, R95p +0.077 truth-sd²; 2016 onward ≈ 0).
`v10_anchor()` in scripts/run_seqgen.py (training SSPs only): annual shares from PS.anchor_correlations (15 indices,
stride-4 truth of the two training SSPs) → fit_anchor_decay → anchor_fracs; month splice of 2015 from the training SSPs'
monthly-mean temperature anomaly correlation (run_idxfit ANCHOR "month"). Fitted on SSP5-8.5's training pair:
- annual share 0.325 in 2015 and 0 from 2016 (rho 0.193, 0.069, 0.027 … ; null sd 0.060), against the fixed rule's
  0.60 / 0.31 / 0.16 / 0.08 — v10's annual anchor is WEAKER;
- extra share of the remaining lanes, by month of 2015: Jan 0.43, Feb 0.30, Mar 0.18, Apr 0.08, then 0.
Result `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0`: **0.21862** (hard 0.0843 /
typ 0.2304) vs v2 0.21856 → +0.00006, gate (+0.0003) not met. pr-6 +0.00339 (v2 +0.00324). Per index: Rx5day −0.0023,
CDD −0.0059, CWD −0.0048, R95p +0.0166, SDII +0.0109, R10mm +0.0059.
Squared error per year, truth-sd², land mean (v2 and v5 at R 243, v10 at R 729, so v10 has ~0.003 less sampling noise in every year):
| | 2015 | 2016 | 2017 | 2018 | 2019 | 2025–2100 mean |
|---|---|---|---|---|---|---|
| SDII v2 / v5 / v10 | 1.017 / 1.002 / 0.972 | 1.045 / 1.037 / 1.030 | 0.876 / 0.872 / 0.859 | 0.792 / 0.791 / 0.787 | 0.890 / 0.886 / 0.890 | 0.9823 / 0.9823 / 0.9769 |
| R95p | 0.838 / 0.828 / 0.759 | 0.789 / 0.784 / 0.791 | 0.737 / 0.733 / 0.727 | 0.678 / 0.678 / 0.681 | 0.823 / 0.823 / 0.830 | 0.9675 / 0.9675 / 0.9621 |
| CWD | 1.008 / 0.994 / 0.994 | 1.052 / 1.047 / 1.041 | … | | | 1.0115 / 1.0113 / 1.0116 |
| Rx5day | 0.840 / 0.821 / 0.842 | 1.118 / 1.096 / 1.095 | | | | 1.0190 / 1.0191 / 1.0171 |
| CDD | 1.050 / 1.034 / 1.046 | 1.157 / 1.139 / 1.136 | | | | 1.0095 / 1.0094 / 1.0095 |
| R10mm | 0.942 / 0.932 / 0.868 | | | | | 0.9964 / 0.9960 / 0.9929 |
- The 2015 gap closes fully for CWD / CDD / Rx5day, about a third for SDII and an eighth for R95p; R10mm's barely
  moves. These are the AMOUNT indices: v10's 2015 anchor carries the real 2015 donor amounts, while seqgen's anchored
  lanes still pass through the qa amount map and can leave the real sequence.
- Found while checking that: anchored lanes need the bank state to match the simulated state to continue, so
  0.7% of anchored lane-days break onto a random sequence (and stay off it). New flag `--anchor-follow` (name `anc…f`):
  anchored lanes take the real next day unconditionally (5% of their days would otherwise have broken).
  Screen v5f launched (R 243, SSP5-8.5).

## 2026-12-10 12:36 — v5f (`ancv10f`, anchored lanes follow the real sequence), SSP5-8.5 screen at R 243
`seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10f_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0`: **0.21874** (hard 0.0840 / typ
0.2305) vs v2 0.21856 → **+0.00018**, best seqgen so far; gate (+0.0003) not met (borderline: seed noise at R 243 not
measured). pr-6 +0.00368 (v2 +0.00324, v5 +0.00339). Per index: Rx5day −0.0022, CDD −0.0058, CWD −0.0047, R95p +0.0171,
SDII +0.0113, R10mm +0.0066. Anchored-day state mismatches now overridden: 1.6% of anchored lane-days.
2015 squared error, truth-sd² (v2 / v5 / v5f / v10): SDII 1.017 / 1.002 / 1.003 / 0.972; R95p 0.838 / 0.828 / **0.787** / 0.759;
R10mm 0.942 / 0.932 / **0.887** / 0.868; CWD 1.008 / 0.994 / 1.003 / 0.994; Rx5day 0.840 / 0.821 / 0.856 / 0.842;
CDD 1.050 / 1.034 / 1.061 / 1.046. 2016–2100 unchanged.
- Following the real sequence closes most of the 2015 amount gap (R95p, R10mm), at a small cost on the 2015 spell
  indices. What is left in 2015 (SDII 0.03, R95p 0.03): anchored days still pass through the qa amount map.
- Next arm, launched: v5fr = v5f + `--anchor-real` (name `ancv10fr`): anchored lane-days keep their real amounts, like
  v10's anchored 2015, which is rendered from the whole donor year.

## 2026-12-10 12:45 — noise run, load pause, formulation 2 diagnosis started
- v5f seed 1 (`..._ancv10f_..._s1`, R 243, SSP5-8.5, 8 workers) launched next to v5fr for the noise-aware gate
  (best ≥ +0.0003 over v2, or ≥ 2× seed sd from |s0 − s1|). The load reached 25 → s1 paused with SIGSTOP (all 10
  processes in state T), resumed automatically when v5fr ends. Not killed.
- Late drift (mean error 2060–2100 minus 2025–59, truth-sd, SSP5-8.5), from runs already scored:
| run | SDII | R95p |
|---|---|---|
| main (qd, no tilt) | −0.006 | −0.060 |
| tilt (qd, logit tilt) | −0.005 | −0.059 |
| v2 (qa, tiltpc) R 243 / R 729 | −0.028 / −0.028 | −0.041 / −0.041 |
| v4 (v10 axis + map) | −0.021 | −0.041 |
| v10 R 729 | −0.009 | −0.023 |
  v4 drifts like v2 → the drift is not the amount map's forcing axis. qa vs qd trades SDII drift against R95p drift.
- Rejection fallback: per-year forced share (new diagnostic `forced_share_year`) grows from 0.5% of jumps (2015–24)
  to 4.2% (2085–2100) at tr8 (smoke, 300 cells); tr64 gives 0. Probably too small to explain the drift alone.
- R 32 probes queued on SSP5-8.5 (q13.sh, 4 workers, sequential): qa-notilt, qd-tiltpc, qa-tiltpc, qa-tiltpc-tr64 —
  diagnosis only, not results.

## 2026-12-10 13:58 — v5fr (`ancv10fr`: anchored days keep real amounts), SSP5-8.5 screen at R 243
`seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0`: **0.21875** (hard 0.0841 / typ
0.2305) = v5f 0.21874 (+0.00001); vs v2 +0.00019. pr-6 +0.00371. Per index: Rx5day −0.0022, CDD −0.0058, CWD −0.0048,
R95p +0.0171, SDII +0.0113, R10mm +0.0066.
2015 squared error (v5f → v5fr; v10): SDII 1.003 → 0.995 (0.972), R95p 0.787 → 0.776 (0.759), R10mm 0.887 → 0.880
(0.868); spell indices unchanged. Most of the 2015 gap is now closed; the remainder is about 0.02 sd² on SDII and R95p.
s1 resumed 13:58 (SIGCONT), now running alone with the R 32 probes.

## 2026-12-10 14:05 — formulation 2 diagnosis: the late SDII drift comes from the all-day map (qa), not the tilt
R 32 probes, SSP5-8.5 (diagnosis, not results), late drift = mean error 2060–2100 minus 2025–59 (truth-sd):
| probe | SDII | R95p | score-side pr-6 (R 32) |
|---|---|---|---|
| qa, no tilt | −0.030 | −0.047 | −0.00952 |
| qd, tiltpc | −0.005 | −0.053 | −0.01286 |
| (main, qd no tilt, R 243) | −0.006 | −0.060 | |
| (v2, qa tiltpc, R 243) | −0.028 | −0.041 | |
| (v10, R 729) | −0.009 | −0.023 | |
- qa vs qd moves the SDII drift by ≈ 0.025 sd whatever the tilt; the persistence tilt changes neither drift. Both
  maps use the same all-day quantile knots (analog PR_LEVELS); qa lets drizzle cross 1 mm (and wet days dry out),
  so its forced occurrence change adds light wet days late and pulls SDII down. qd keeps SDII but loses the
  occurrence change (pr-6 at R 32 is worse: −0.0129 vs −0.0095) and drifts more on R95p.
- v10 maps every day too and drifts only −0.009, so the all-day map does not drift by itself in v10's
  whole-donor-year rendering. In seqgen the new wet days enter sequences whose state was matched on the UNMAPPED
  wet flags. Hypothesis, untested.
- Remaining probes: qa-tiltpc (R 32 reference), qa-tiltpc-tr64 (rejection fallback).
- 14:55 remaining probes (R 32, SSP5-8.5): qa-tiltpc drift SDII −0.027 / R95p −0.041 (pr-6 −0.00926);
  qa-tiltpc-tr64 −0.024 / −0.037 (pr-6 −0.00883, +10% wall time). The rejection fallback explains about 10% of the
  drift; the qa map is the main cause of the SDII part. tr64 goes into the next arm as a cheap fix.

## 2026-12-10 15:17 — seed noise at R 243 (SSP5-8.5) and the noise-aware gate
`..._ancv10f_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s1`: 0.21876 (hard 0.0841 / typ 0.2305; pr-6 +0.00375). s0 0.21874.
|s0 − s1| = 0.00003 → seed sd ≈ 0.00002 (one pair; unpaired against v2, since there is no v2 s1). Mean v5f 0.21875 = v2
+0.00019 ≈ 9 seed sd → **clears the noise-aware gate** (≥ 2 × sd = 0.00004), though not the fixed +0.0003 one.
v5f and v5fr are tied (0.21875 / 0.21875); v5fr goes on to SSP3-7.0 at R 243 (closer to v10's anchored 2015, lower
2015 amount errors). Against v2 SSP3-7.0 0.18052. Unit climx-seq-v5fr-ssp370, 12 workers.
Formulation 2 next probe running: `qh` hybrid map (wet days: wet-day map, stay wet; sub-1 mm days: all-day map),
tiltpc, tr64, R 32 on SSP5-8.5 — does it keep qa's occurrence change without the SDII drift?

## 2026-12-10 15:50 — `qh` probe (R 32, SSP5-8.5): the wetting side of the all-day map causes the SDII drift
`seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qh0.8x0.3_tr64_n32_gtb21_Tv10_cal364_s0`: 0.2127, pr-6 −0.01141 (qa-tiltpc-tr64
−0.00883); SDII per-index −0.0105 vs −0.0011. Drift SDII **−0.081** (late bias −0.142) vs qa −0.024; R95p −0.037 (= qa).
- Mechanism confirmed: drizzle days lifted over 1 mm become LIGHT wet days, which pull SDII down more as the forced
  wetting grows. In qa, real wet days in drying cells falling under 1 mm remove light wet days and partly offset it;
  qh removes the offset. (v10 maps every day the same way and drifts only −0.009; why the whole-year rendering
  escapes it is still open. v4 with v10's knots: −0.021.)
- Next formulations for the drift (not built): (a) occurrence change through the SEQUENCE: a frequency tilt on
  P(wet) that draws REAL wet days with real amounts, plus the qd amount map, i.e. no synthetic light wet days. The
  earlier logit-tilt arm with the wet-day map had SDII drift −0.005 but worse R95p; its tilt was fitted per region ×
  season and covered only part of the forced occurrence change. (b) qa with a minimum amount for crossing days:
  move a crossing day to the wet-day distribution's lower quantiles instead of just above 1 mm.

## 2026-12-10 16:22 — v5fr on SSP3-7.0 at R 243: small gain holds
`seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` ssp370: **0.18059** (hard 0.0637 /
typ 0.1927) vs v2 0.18052 → +0.00007 (seed sd not measured on this fold; on SSP5-8.5 it is ≈ 0.00002). pr-6 −0.00133.
Per index: Rx5day −0.0059, CDD −0.0080, CWD −0.0064, R95p +0.0085, SDII +0.0036, R10mm +0.0002 (v2: −0.0060 / −0.0079 /
−0.0066 / +0.0080 / +0.0036 / −0.0001). Fitted anchor on this fold's training pair (126 + 585): annual 0.365 in 2015,
then 0; 2015 month splice Jan 0.67 … Jun 0.04.
Next, launched: v5fr SSP5-8.5 at R 729 against v10 0.21914 (v2 at R 729: 0.21903). Unit climx-seq-v5fr-n729-ssp585.

## 2026-12-10 16:25 — formulation 2b built: `xl<l>` (crossing days take real low wet-day amounts)
In the all-day map (qa), a day lifted over 1 mm (x < 1 → mapped ≥ 1) gets an amount drawn from the lowest l fraction
of the bank's real wet-day amounts of the same cell and 15-day bin (quantile u·l, u uniform), then the wet-day map
(`SG.wet_amount_table`, `SG.cross_amounts`; flag `--cross-level`, name `qa0.8x0.3xl<l>`). l → 0 is qa; l = 1 makes the
new wet day a random real wet day. Diagnostic `cross_share` (smoke: 0.13% of lane-days).
Knob on the inner tasks only (hist + 126 → score 370; hist + 370 → score 126), R 32, l ∈ {0, 0.5, 1}, tiltpc, cont0.97,
fixed anc (ancv10 needs two training SSPs), tr64; best summed inner score → SSP5-8.5 probe at R 32 against qa-tiltpc-tr64
(drift SDII −0.024 / R95p −0.037) and v10 (−0.009 / −0.023). Queue q16.sh, 4 workers, waits for load < 21; the R 729
run is never paused.

## 2026-12-10 20:07 — v5fr SSP5-8.5 at R 729: above v10 on this fold (one fold, not a result)
`seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` ssp585: **0.21927** (hard 0.0848 /
typ 0.2310) vs v10 0.21914 (hard 0.0846 / typ 0.2310) → **+0.00013**; vs v2 R 729 0.21903 → +0.00024. pr-6 +0.00501 (v10
+0.00471, v2 +0.00442). Per index v5fr / v10: Rx5day −0.0010 / −0.0015, CDD −0.0045 / −0.0061, CWD −0.0033 / −0.0045,
R95p +0.0183 / +0.0187, SDII +0.0126 / +0.0137, R10mm +0.0078 / +0.0078. → `compare_v5fr_n729_ssp585.json`.
- seqgen (pr fields) + v10 temperatures, as a field-level hybrid, now beats v10 alone on SSP5-8.5. Better on the
  spell indices, still behind on the amount indices (SDII −0.0011, R95p −0.0004); the late SDII / R95p drift
  (formulation 2) is where the rest is.
- Not a winner: one fold. Needs SSP1-2.6 and SSP3-7.0 at R 729 (v10: 0.04702 / 0.18145) and the 3-fold mean with spread.
Inner tasks for `xl` so far (R 32; score on 370 with hist + 126 / on 126 with hist + 370): l=0 0.1707 / 0.0372;
l=0.5 0.1709 / 0.0371; l=1 0.1711 / pending.

## 2026-12-10 20:20 — reference is now v13: v5fr precipitation vs v13's, SSP5-8.5 R 729
v13 = `idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0`
(v12 + prqpool λ0.3). `compare.py --ref <v13>` now also scores the field-level hybrid "v13 temperatures + run
precipitation" (one emulator; ocean cells are the same pangolin fill in every file, checked: max |diff| 0).
→ `compare_v5fr_v13_n729_ssp585.json`.
| | score | hard / typ | pr-6 | Rx5day | CDD | CWD | R95p | SDII | R10mm |
|---|---|---|---|---|---|---|---|---|---|
| v13 | 0.22018 | 0.0922 / 0.2316 | +0.00513 | −0.0004 | −0.0053 | −0.0041 | +0.0187 | +0.0140 | +0.0079 |
| v13 T + v5fr P | 0.22013 | 0.0920 / 0.2315 | +0.00501 | −0.0010 | −0.0045 | −0.0033 | +0.0183 | +0.0126 | +0.0078 |
| (v5fr with v10 T) | 0.21927 | 0.0848 / 0.2310 | +0.00501 | | | | | | |
- seqgen precipitation is 0.00012 per pr index below v13's (hybrid −0.00005 overall): better on CDD / CWD (+0.0008 each),
  worse on SDII (−0.0014), Rx5day (−0.0006), R95p (−0.0004), level on R10mm.
- Error split, v5fr vs v13: roughness at R 729 is 0.0026–0.0037 vs 0.0009–0.0014. seqgen's per-realization variance is
  ≈ 2.5× v13's, so more realizations would close part of it (rough ≈ v/R). The SDII deficit is also the late drift
  (formulation 2).

## 2026-12-10 20:27 — `xl` inner tasks done: l = 0.5 chosen (weakly)
Inner tasks, R 32 (score on 370 with hist + 126 / on 126 with hist + 370; sum):
| l | → 370 | → 126 | sum | SDII per index (→370 / →126) |
|---|---|---|---|---|
| 0 (= qa) | 0.1707 | 0.0372 | 0.207899 | −0.0238 / −0.0357 |
| 0.5 | 0.1709 | 0.0371 | **0.207931** | −0.0222 / −0.0372 |
| 1 | 0.1711 | 0.0360 | 0.207187 | −0.0209 / −0.0447 |
- l = 0.5 wins by +0.00003, which is within R 32 noise. l = 1 is clearly worse, entirely on the low-forcing task (→126:
  SDII −0.0447). Treating new wet days as typical wet days helps where wetting is strong (→370) and hurts where it is
  weak. A forcing-dependent l is a possible next version, chosen the same way.
- SSP5-8.5 probe with l = 0.5 running (R 32, 4 workers): drift vs qa-tiltpc-tr64 (SDII −0.024 / R95p −0.037).

## 2026-12-10 21:11 — `xl0.5` probe on SSP5-8.5 (R 32): removes the late SDII drift
`seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3xl0.5_tr64_n32_gtb21_Tv10_cal364_s0`: 0.2136, pr-6 −0.00920
(qa-tiltpc-tr64: −0.00883). Per index (vs qa-tr64): Rx5day −0.0151 (−0.0144), CDD −0.0194 (−0.0193), CWD −0.0184
(−0.0176), R95p +0.0047 (+0.0051), SDII −0.0006 (−0.0011), R10mm −0.0064 (−0.0057).
| (truth-sd) | SDII drift | SDII late bias | R95p drift | R95p late bias |
|---|---|---|---|---|
| qa-tiltpc-tr64 | −0.024 | −0.049 | −0.037 | −0.073 |
| **qa…xl0.5-tiltpc-tr64** | **−0.003** | **−0.017** | **−0.031** | −0.066 |
| v10 (R 729) | −0.009 | −0.043 | −0.023 | −0.074 |
- The SDII drift is gone (now smaller than v10's) and R95p's is reduced. The R 32 pr-6 is not better: SDII improves
  but Rx5day / CWD / R10mm lose a little. Possibly R 32 noise (the random amount draw adds per-realization variance);
  not decidable at R 32.
- Screen queued: v6 = v5fr + tr64 + xl0.5, R 243, SSP5-8.5, 4 workers (q18.sh, unit climx-seq-v6-ssp585), against
  v5fr 0.21875 (seed sd ≈ 0.00002).

## 2026-12-10 23:52 — v5fr SSP3-7.0 at R 729: behind v13 and v10 on precipitation
→ `compare_v5fr_v13_n729_ssp370.json`.
| | score | hard / typ | pr-6 | Rx5day | CDD | CWD | R95p | SDII | R10mm |
|---|---|---|---|---|---|---|---|---|---|
| v13 | 0.18220 | 0.0716 / 0.1941 | +0.00136 | −0.0030 | −0.0045 | −0.0046 | +0.0115 | +0.0061 | +0.0027 |
| v13 T + v5fr P | 0.18167 | 0.0714 / 0.1934 | +0.00002 | −0.0046 | −0.0068 | −0.0049 | +0.0098 | +0.0050 | +0.0015 |
| v10 | 0.18145 | 0.0641 / 0.1938 | +0.00082 | −0.0038 | −0.0052 | −0.0051 | +0.0112 | +0.0058 | +0.0021 |
| v5fr (v10 T) | 0.18113 | 0.0642 / 0.1934 | +0.00002 | | | | | | |
- On SSP3-7.0 seqgen precipitation is behind v13 on all six indices (pr-6 −0.00134; hybrid −0.00053) and behind v10
  (−0.00080). On SSP5-8.5 it was −0.00012 vs v13 and +0.00030 vs v10. The spell-index advantage seen on SSP5-8.5
  (CDD / CWD) does not carry over: CDD −0.0068 vs −0.0045.
- At R 243 v5fr was +0.00007 over v2 on this fold; the shortfall against v13 / v10 is not the anchor. It is the base
  generator on a fold whose training pair (126 + 585) brackets the target: there the whole-donor-year renderers
  interpolate well and seqgen's mosaic adds variance (roughness) and loses spell structure.
- SSP1-2.6 at R 729 is running (q17.sh).

## 2026-12-10 23:56 — v7 built: longer real blocks vs month-level donor years
`--month-donor` (name `mon`, src/climx/seqgen.py `simulate_year`): at each month start, a non-anchored lane draws a donor
year from the kernel and lands on the same day of year there if the real bank state matches its own (8 tries); it then
follows that real month unconditionally (no tilt), and falls back to ordinary jumps otherwise. Diagnostic
`mon_land_share` (smoke SSP3-7.0: 61% of month starts land).
Arms: base (cont0.97), c995 (cont0.995: longer real blocks), mon (cont0.97 + month donors).
Knob on the inner tasks of the SSP3-7.0 outer fold only: hist + 126 → 585 and hist + 585 → 126, R 32 (fixed anc +
follow + real amounts; ancv10 needs two training SSPs). A bracketing inner task (hist + 126 + 585 → 370) is not
legal for a screen on SSP3-7.0: it would score on the held-out fold. It is legal for knobs used on the SSP1-2.6 /
SSP5-8.5 outer folds.
Winner, if not base → screen on SSP3-7.0 at R 243 on top of v5fr (ancv10fr), against v5fr 0.18059 and v13 (compare
--ref). Queue q19.sh, load-gated (inner runs wait for load < 19, screen < 15).
- 00:12 load guard (coordinator): q19 replaced by q19b.sh after its first job (next v7 inner job only at load < 17); v7_watchdog.sh SIGSTOPs a running v7 inner scope if the 1-min load passes 25.5 while v6 runs, SIGCONT after v6 ends (log v7_watchdog.log).

## 2026-12-11 01:31 — v6 (v5fr + tr64 + xl0.5) screen, SSP5-8.5 R 243: +0.00004 (borderline)
`seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3xl0.5_tr64_n243_gtb21_Tv10_cal364_s0`: **0.21879** (hard 0.0846 / typ
0.2305) vs v5fr 0.21875 → +0.00004 = 2 × seed sd (0.00002): exactly at the noise-aware gate, inconclusive.
pr-6 +0.00381 (v5fr +0.00371). Per index v6 / v5fr: Rx5day −0.0022 / −0.0022, CDD −0.0060 / −0.0058, CWD −0.0047 / −0.0048,
R95p +0.0174 / +0.0171, SDII +0.0118 / +0.0113, R10mm +0.0066 / +0.0066. Hybrid with v13 T: 0.21965 vs 0.21961 (v13 0.22018).
→ `compare_v6_n243_ssp585.json`.
- The SDII / R95p gains the drift fix promised are there (+0.0005 / +0.0003 per index); the random amount draws add a little
  roughness (SDII 0.0056 vs 0.0054) and CDD loses 0.0002. Small net.
- The xl knob was chosen on SSP5-8.5's inner tasks; its effect on SSP3-7.0 (where seqgen loses) is untested.
- v7 inner queue resumed 01:30 (watchdog SIGCONT after v6 ended).

## 2026-12-11 03:50 — v5fr full LOSO at R 729 (3 folds): seqgen precipitation is below v13's on all folds
SSP1-2.6: `..._ancv10fr_qa0.8x0.3_tr8_n729_..._s0` 0.04652 (hard 0.0374 / typ 0.0585), pr-6 −0.01232 (v13 −0.01093, v10
−0.01107); per index Rx5day −0.0111, CDD −0.0141, CWD −0.0121, R95p −0.0118, SDII −0.0117, R10mm −0.0131 — below v13 on
all six. → `compare_v5fr_v13_n729_ssp126.json`.
| | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean (sd over folds) | pr-6 per fold | pr-6 mean | hard / typ mean |
|---|---|---|---|---|---|---|---|
| v13 | 0.04749 | 0.18220 | 0.22018 | **0.14996** (0.0908) | −0.01093 / +0.00136 / +0.00513 | −0.00148 | 0.0691 / 0.1616 |
| v13 T + v5fr P | 0.04694 | 0.18167 | 0.22013 | 0.14958 (0.0910) | −0.01232 / +0.00002 / +0.00501 | −0.00243 | 0.0686 / 0.1612 |
| v10 | 0.04702 | 0.18145 | 0.21914 | 0.14920 (0.0905) | −0.01107 / +0.00082 / +0.00471 | −0.00185 | 0.0623 / 0.1613 |
| v5fr (v10 T) | 0.04652 | 0.18113 | 0.21927 | 0.14897 (0.0908) | as hybrid | −0.00243 | 0.0621 / 0.1610 |
- Hybrid − v13 per fold: −0.00055 / −0.00053 / −0.00005 (mean −0.00038). pr-6 − v13's: −0.00139 / −0.00134 / −0.00012.
  The precipitation side alone, scored as v10 T + seqgen P vs v10: −0.00023 mean, ahead only on SSP5-8.5.
- Read: seqgen is competitive only at the edge of the bank (SSP5-8.5). On the two folds whose target lies inside or
  below the training forcing it is clearly behind on every precipitation index. The anchor and drift work moved
  SSP5-8.5; the in-bank deficit is structural (day-level mosaics vs whole real years: roughness ≈ 2.5× and weaker
  spell structure). v7 (month-level donor years / longer blocks) targets this; its inner tasks are running.

## 2026-12-11 03:52 — whole-block donors `blk<n>` built; inner tasks launched next to the v7 queue
`--block-months n` (n = 1 / 3 / 12, name `blk<n>`): at each block start every non-anchored lane lands on the same day of
year of a kernel-drawn donor year WITHOUT a state match and follows the whole real block (sequence + amounts; qa map
still applied, no tilt inside blocks). Smoke SSP3-7.0: landing 99.9% (blk1) / 99.4% (blk12; misses = padded days),
cont share 96.8% / 99.7%. blk12 ≈ v10-style whole-year rendering inside seqgen.
Inner tasks (same legal edge tasks as v7, R 32, base config) running in parallel with q19b: q20.sh, both tasks of an
arm in parallel (6 workers each), load-gated < 14.
v7 inner so far: base 0.2034 / 0.0371; c995 0.2032 / 0.0356; mon 0.2032 / pending (→585 / →126).

## 2026-12-11 04:17 — v7 inner choice = mon; blk1 ahead so far; roughness per arm
Inner tasks R 32 (fixed anchor rule, ancfr base config), pr-6 rough = mean of the "rough" split term over 6 pr indices:
| arm | hist+126→585 | hist+585→126 | sum | rough →585 | rough →126 |
|---|---|---|---|---|---|
| base (cont0.97) | 0.20341 | 0.03707 | 0.24048 | 0.0306 | 0.0372 |
| c995 | 0.20325 | 0.03556 | 0.23880 | 0.0328 | 0.0415 |
| mon | 0.20316 | 0.03759 | 0.24075 | 0.0299 | 0.0361 |
| blk1 | 0.20313 | 0.03801 | 0.24114 | 0.0284 | 0.0342 |
- q19b picked mon (+0.00027 over base) and auto-launched its SSP3-7.0 R 243 screen (`n243_v7_ssp370.log`).
- Longer continuation (c995) raises roughness and loses; real-month blocks lower roughness and win on →126 but lose
  slightly on →585 (edge-of-bank extrapolation prefers day-level state matching). blk3 / blk12 running.

## 2026-12-11 05:20 — blk inner choice = blk1; blk1 screen on SSP3-7.0 R 243 launched
| arm | →585 | →126 | sum | rough →585 | rough →126 |
|---|---|---|---|---|---|
| blk1 | 0.20313 | 0.03801 | **0.24114** | 0.0284 | 0.0342 |
| blk3 | 0.20317 | 0.03782 | 0.24099 | 0.0303 | 0.0368 |
| blk12 | 0.20265 | 0.03752 | 0.24017 | 0.0319 | 0.0395 |
- Roughness is lowest at blk1 and rises with block length. Whole-year blocks (blk12) lose on both tasks: one donor
  year per lane per year gives fewer distinct years per realization than month-wise donors.
- blk1 sum − base = +0.00066 (mon +0.00027). Screen: `n243_blk1_ssp370.log` (q21.sh), v5fr config + `--block-months 1`,
  running next to the mon screen (`n243_v7_ssp370.log`). Gate: v5fr@243 0.18059, plus the v13 hybrid via compare --ref.

## 2026-12-11 06:15 — v7 = mon held-out SSP3-7.0 R 243: 0.18075 (+0.00016 over v5fr 0.18059)
`seqgen_lap1.5_k160_tiltpc_cont0.97_mon_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` 0.18075 (hard 0.0637 / typ
0.1930), pr-6 −0.00091 (v5fr −0.00133, v13 +0.00136). Hybrid v13 T + mon P 0.18130 (v13 T + v5fr P 0.18113; v13 at
R 729 0.18220). Rough pr-6 mean: mon 0.0062, v5fr 0.0067, v13 (R 729) 0.0016. Gains on CDD (−0.0080 → −0.0067),
R95p, R10mm; Rx5day flat. Month donors cut roughness by ~7% only; the gap to v13 stays mostly roughness + rest.

## 2026-12-11 06:20 — `sd`: stratified donor-year draws across lanes (variance lever)
Coordinator: roughness is 4× v13's (idxfit's R-curve is flat 729 → 2187, so v13 sits near its floor); variance is the
lever. `--strat-donor` (name `<mon|blk1>sd`): at each mon / blk block start the donor-year uniforms of the R lanes of a
cell are a systematic sample of the kernel CDF (one point per 1/R stratum, shared random offset, random lane order;
`seqgen.lane_u`), fresh per block start. mon: first try only (retries independent). Smoke SSP3-7.0 R 16: both run.
Queue q22.sh: inner R 32 blk1sd, monsd (legal edge tasks) → then the sd screen on SSP3-7.0 R 243 on top of the
winner of the mon (0.18075) / blk1 screens, roughness reported with score.

## 2026-12-11 07:10 — blk1 held-out SSP3-7.0 R 243: 0.18060 (mon 0.18075, v5fr 0.18059) → sd goes on mon
blk1 0.18060 (hard 0.0636 / typ 0.1928), pr-6 −0.00130; hybrid v13 T + blk1 P 0.18114. Rough pr-6 mean 0.0057 (lowest:
mon 0.0062, v5fr 0.0067), but CDD gets worse (−0.0106 vs mon −0.0067; CDD bias term 0.0242 vs 0.0197, CWD 0.0253 vs
0.0189): landing at month starts with no state match cuts dry/wet spells at the block edges. The roughness saving is
eaten by the spell bias. Next blk formulation if wanted: state-matched block landing (mon is that with tries).

## 2026-12-11 07:10 — blk1sd inner 0.2040 / 0.0392 (sum 0.24326, +0.0021 over blk1); screen both sd arms
Coordinator: stratification may flip blk1 vs mon → screen both blk1sd (q23.sh, `n243_blk1sd_ssp370.log`, load gate
< 17) and monsd (q22 tail, after the monsd inner tasks) on SSP3-7.0 at R 243.

## 2026-12-11 09:00 — blk1sd held-out SSP3-7.0 R 243: 0.18117 (+0.00058 over v5fr, +0.00042 over mon); roughness halved
`seqgen_lap1.5_k160_tiltpc_cont0.97_blk1sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` 0.18117 (hard 0.0643 / typ
0.1935), pr-6 +0.00012 (v5fr −0.00133, mon −0.00091, blk1 −0.00130, v13 +0.00136). Hybrid v13 T + blk1sd P 0.18171
(v13 T + v5fr P at R 729: 0.18167; v13: 0.18220).
Rough pr-6 mean: blk1sd 0.0032 vs blk1 0.0057 (−44%), mon 0.0062, v5fr 0.0067, v13 0.0016. Bias terms unchanged vs blk1
(CDD 0.0242, CWD 0.0253: the unmatched landing still cuts spells); the gain is pure variance.
Inner: blk1sd 0.2040 / 0.0392 (sum 0.24326); monsd 0.2032 / 0.0377 (sum 0.2409, ≈ mon: stratifying only the first of 8
state-matched tries barely changes mon's draws). monsd screen running. Queued: blk1sd SSP1-2.6 R 243 (q24.sh).
Next formulations: (1) blk1sd + state-matched landing to remove the CDD/CWD spell cut (try stratified donors, accept the
first that matches, else keep the stratified one); (2) R 729 for blk1sd (roughness ~ c + v/R).

## 2026-12-11 09:10 — `blk1sds<k>`: state-matched landing among stratified donors; queue q25
`--block-shift k` (name `s<k>`): the stratified donor year is kept (strata intact); the landing day is moved by the
smallest |offset| ≤ k whose real pre-state equals the lane's state, else offset 0 (blk1sd behaviour). Diagnostic
`blk_match_share`. Smoke SSP3-7.0 R 16, k = 3: match share 0.24 (state space is fine-grained: wet/dry × run length ×
heavy); pr fields differ from blk1sd (verified), T indices identical.
q25.sh (coordinator order): wait for blk1sd SSP1-2.6@243 (q24) → inner R 32 blk1sds3, blk1sds7 (legal edge tasks,
compare with blk1sd 0.2040 / 0.0392) → blk1sd R 729 SSP3-7.0 (10 workers) for the variance curve vs v13's 729.

## 2026-12-11 09:20 — monsd held-out SSP3-7.0 R 243: 0.18082 (mon 0.18075, blk1sd 0.18117)
pr-6 −0.00075 (CDD −0.0065, CWD −0.0063: best spell indices of the family), rough 0.0059 (mon 0.0062): stratifying only
the first of 8 state-matched tries keeps most draws independent, so little variance is removed. The two levers are
complementary: blk1sd has the variance cut (rough 0.0032) and mon has the spell continuity. blk1sds<k> (queued inner)
combines them.

## 2026-12-11 10:05 — blk1sd held-out SSP1-2.6 R 243: 0.04656 (v5fr at R 729 0.04652; v13 0.04749)
pr-6 −0.01222 (v5fr@729 −0.01232, v13 −0.01093); per index Rx5day −0.0107, CDD −0.0148, CWD −0.0128, R95p −0.0112,
SDII −0.0113, R10mm −0.0126. Hybrid v13 T + blk1sd P 0.04698 (v13 T + v5fr P at 729: 0.04694). Rough 0.0031 (v13
0.0016). The SSP1-2.6 deficit to v13 is now mostly CDD (−0.0036) and CWD (−0.0020): spell bias, not variance — the
target of blk1sds<k> (inner tasks now running in q25).

## 2026-12-11 13:25 — block shift loses on inner; blk1sd R 729 SSP3-7.0 0.18129; block-length sd arms queued
Inner (R 32, →585 / →126 / sum / rough): blk1sd 0.20404 / 0.03922 / **0.24326** / 0.0238 / 0.0282; blk1sds3 0.20405 /
0.03906 / 0.24311 / 0.0237 / 0.0280; blk1sds7 0.20400 / 0.03879 / 0.24279 / 0.0238 / 0.0282. The landing shift does not
improve CDD (→585 CDD −0.0417 / −0.0433 / −0.0438): the CDD deficit is not the month-edge cut alone. Knob k = 0.
blk1sd SSP3-7.0 R 729: 0.18129 (hard 0.0644 / typ 0.1936), pr-6 +0.00042 (CDD −0.0092, CWD −0.0042; v13 −0.0045 /
−0.0046), rough 0.0026. Hybrid v13 T + blk1sd P at 729: 0.18183 (v13 0.18220, −0.00037; v13 T + v5fr P 0.18167).
R-curve 243 → 729 (two points, model x = a + b/R): rough 0.0032 → 0.0026 ⇒ v ≈ 0.22, floor c ≈ 0.0023 (v13 0.0017);
score 0.18117 → 0.18129 ⇒ R→∞ ≈ 0.18135 (+0.00006 left). Remaining gap to v13 is bias, mostly CDD.
Queued: q27 (blk3sd, blk12sd inner; any > 0.24326 → SSP3-7.0 R 243), q26 (blk1sd R 729 on SSP5-8.5 then SSP1-2.6 for
a full 729 LOSO next to v13).

## 2026-12-11 13:45 — CDD diagnosis (analysis/cdddiag.py; cdddiag_{ssp126,ssp370,ssp585}.json)
Region-equal signed CDD bias, pred − truth (days; sd units; by window 2015-44 / 2043-72 / 2071-2100 in sd):
| run | fold | bias d | bias sd | windows sd | late−early pred (truth) d | terciles short/mid/long sd |
|---|---|---|---|---|---|---|
| blk1sd 729 | 370 | −2.07 | −0.104 | −0.077 / −0.126 / −0.110 | +0.86 (+1.69) | −0.056 / −0.081 / −0.081 |
| mon 243 | 370 | −0.47 | −0.022 | +0.003 / −0.043 / −0.027 | +0.93 | +0.021 / −0.003 / −0.011 |
| v5fr 729 | 370 | −0.39 | −0.021 | +0.005 / −0.043 / −0.028 | +0.79 | +0.021 / −0.007 / −0.011 |
| v13 | 370 | −0.64 | −0.031 | −0.005 / −0.055 / −0.035 | +1.03 | +0.009 / −0.005 / −0.014 |
| blk1sd 243 | 126 | −1.49 | −0.064 | −0.071 / −0.058 / −0.059 | +0.36 (+0.30) | −0.056 / −0.069 / −0.102 |
| v5fr 729 | 126 | +0.53 | +0.034 | +0.022 / +0.042 / +0.041 | +0.51 | |
| v13 | 126 | +0.00 | +0.014 | +0.013 / +0.016 / +0.015 | +0.19 | |
- blk1sd's CDD is biased SHORT by ~1.5–2 days, from 2015 on, in all three climate terciles (slightly more in dry
  regions on SSP1-2.6) — a constant offset of the block mechanism, absent in mon / v5fr (state-matched entries).
- It does not grow with GMT: the window pattern on SSP3-7.0 has the same shape in all four runs, v13 included; the
  shared late-early shortfall (pred +0.8–1.0 d vs truth +1.7 d) is a common trend deficit of all models, not seqgen's.
  The GMT-conditioned dry-persistence hypothesis is not supported for the seqgen-specific gap.
- Mechanism: an unmatched month-start landing truncates the running dry spell (the donor's spell at that day is on
  average shorter than the remaining length of a spell already in progress — length-biased sampling). The ±k shift
  matched only 24% of starts (fine state bins), so it could not fix it.
Next formulation: `blk1sd` with the switch deferred to the end of the current dry spell (a lane in a dry spell keeps
following its donor until the first wet day, then lands on the stratified donor at a wet day near that doy).

## 2026-12-11 13:35 — `blk1sddw`: defer the block switch to the end of the dry spell
`--block-defer` (name `dw`). Per lane (= one cell × one realization; seqgen never had field-wide blocks, so each cell
defers on its own day): at the block start the stratified donor year is drawn; the lane keeps following its current
donor until the first day whose previous day was wet (dry spell over) or DEFER_CAP = 62 days, then lands on a WET day
of the new donor year at that cell (nearest within ±15 days of the doy, else offset 0). A lane still waiting at the
next block start gets the new donor draw but keeps its wait count. Diagnostic `blk_drift_hist` (median / p90 / max /
share at cap). Smoke SSP3-7.0 R 16 (first 300 cells = Antarctic, not representative): drift median 10 d, p90 25 d,
landing on a wet day 68% of landings; the max was 30 d before the wait-count fix (counter was reset each month).
Watch (coordinator): wet landing mid-wet-run may cut wet spells → report CWD as well as CDD bias in days.
Inner R 32 queued (q28.sh) after q27's inner pairs; compare to blk1sd 0.24326.

## 2026-12-11 16:50 — blk3sd: best seqgen; SSP3-7.0 R 243 0.18147, hybrid with v13 T 0.18201 (v13 0.18220)
Inner (R 32, →585 / →126 / sum): blk3sd 0.2042 / 0.0392 / **0.24343**; blk12sd 0.2039 / 0.0390 / 0.24292; blk1sd 0.24326.
blk3sd SSP3-7.0 R 243: 0.18147 (hard 0.0644 / typ 0.1938), pr-6 +0.00087 (blk1sd@243 +0.00012, v13 +0.00136); CDD
−0.0053 (blk1sd −0.0098, v13 −0.0045), CWD −0.0047. Rough 0.0033 (blk1sd 0.0032). Hybrid v13 T + blk3sd P 0.18201.
CDD / CWD bias (cdddiag, days): CDD blk1sd −2.08, blk3sd −0.93, v13 −0.64; CWD blk1sd −0.17, blk3sd +0.10, v13 +0.16.
Longer blocks cut 3× fewer spells and stratification keeps the variance cut: CDD bias more than halved, no CWD cost.
Queue: q26 stopped after its running blk1sd 729 SSP5-8.5; q29 = blk3sd 729 full LOSO (SSP3-7.0, SSP5-8.5, SSP1-2.6),
single 10-worker jobs. q28 (blk1sddw inner, single jobs) unchanged; dw on blk3 is the follow-up if dw wins on blk1.

## 2026-12-11 17:50 — blk1sddw inner: 0.20071 / 0.03696 (sum 0.23767, −0.0056 vs blk1sd 0.24326)
Drift past the block start (all cells, both tasks): median 2 d, p90 28 d, max 62 d, 4.7% forced at the cap; 88% of
switches land, 80% on a wet donor day.
Per index vs blk1sd (→585 | →126): CDD −0.0417→−0.0437 | −0.0325→−0.0456; R95p −0.0347→−0.0506 | −0.0324→−0.0393;
SDII −0.0311→−0.0478 | −0.0311→−0.0339; R10mm −0.0329→−0.0392 | −0.0306→−0.0407; CWD, Rx5day ~flat.
Bias in days (cdddiag), blk1sd → dw: CDD →585 −2.36 → −1.12 (sd −0.113 → +0.020), →126 −1.50 → +0.00 (sd −0.064 →
+0.089: too long in sd units, mostly where lanes hit the 62-day cap); CWD →585 +0.23 → +0.36, →126 −0.56 → −0.45.
Read: the defer fixes the CDD mean in days but over-lengthens dry spells in dry cells and badly hurts the intensity
indices (R95p, SDII). Hypothesis for the intensity loss: lanes held on an old donor for weeks after the block start and
landings selected on wet-on-wet donor days break the stratified, forcing-matched donor-year mix for those periods.
Check would be the per-month wet fraction and intensity vs blk1sd. blk3sd already halves the CDD bias without this cost
(blk3sd is the line to carry); a dw on blk3 is not queued.
Queued (q30.sh): block-length curve around the optimum, blk2sd and blk6sd inner R 32 (single jobs; `--block-months`
now accepts 2 / 4 / 6). Sums so far: blk1sd 0.24326, blk3sd 0.24343, blk12sd 0.24292.

## 2026-12-11 19:30 — block-length curve (inner) and blk1sd SSP5-8.5 at R 729
Inner sums R 32 (→585 / →126 / sum): blk1sd 0.20404 / 0.03922 / 0.24326; blk2sd 0.20410 / 0.03913 / 0.24323; **blk3sd
0.20420 / 0.03923 / 0.24343**; blk6sd 0.20401 / 0.03893 / 0.24295; blk12sd 0.20390 / 0.03902 / 0.24292. Flat 1–3,
falling beyond: 3 months is the inner optimum (differences ≤ 0.0005, single seed).
blk1sd SSP5-8.5 R 729: 0.21912 (hard 0.0849 / typ 0.2308), pr-6 +0.00464 (CDD −0.0072 vs v13 −0.0053); v5fr@729
0.21927. Hybrid v13 T + blk1sd P 0.21999 (v13 0.22018). blk3sd 729 LOSO running (q29, SSP3-7.0 at 93/317 chunks).

## 2026-12-11 19:35 — queued: blk3sd seed 1 (R 243 SSP3-7.0), then `mon_blk3sd` inner
Seed noise first (coordinator: inner gains ≤ 0.0005 often don't hold): q31 = blk3sd s1 at R 243 on SSP3-7.0.
`mon_blk3sd` (`--month-donor --block-months 3 --strat-donor`): at each 3-month block start the lane tries up to 8 kernel
donor years (first try stratified) for a same-doy landing whose real pre-state matches the lane, then follows the whole
block; lanes without a match take ordinary state-matched jumps until the next block start. Smoke SSP3-7.0 R 16
(Antarctic cells): landing 61%, cont share 0.967. Inner R 32 queued after the s1 screen (q32.sh), single jobs.

## 2026-12-11 21:45 — blk3sd seed 1, SSP3-7.0 R 243: 0.18148 (s0 0.18147) → seed sd ≈ 0.00001
|s0 − s1| = 0.000012 (sd ≈ |Δ|/√2 ≈ 0.0000085); pr-6 +0.00090 (s0 +0.00087); hybrid v13 T 0.18202 (s0 0.18201).
At R 243 the held-out seed noise is ~1e-5, so the screened gains (blk3sd − blk1sd +0.00030, blk1sd − v5fr +0.00058)
are far above seed noise on this fold. (Inner R 32 sums are noisier and are a different question: seed noise there
is unmeasured.)

## 2026-12-11 22:40 — blk3sd SSP3-7.0 R 729: 0.18158, hybrid v13 T + blk3sd P 0.18212 (v13 0.18220); mon_blk3sd inner loses
blk3sd 729: 0.18158 (hard 0.0646 / typ 0.1940), pr-6 +0.00115 (v13 +0.00136), CDD −0.0050 (v13 −0.0045), CWD −0.0042,
rough 0.0028 (v13 0.0017). Hybrid 0.18212 = v13 − 0.00008. R 243 → 729: +0.00011 (as the R-fit predicted).
mon_blk3sd inner: 0.20322 / 0.03765 / sum 0.24087 (blk3sd 0.24343, −0.0026); landing 57%: the 43% of lanes without a
state match fall back to day-level jumps for a whole block, which re-introduces the mosaic variance. Not screened.
blk3sd 729 SSP5-8.5 running (q29), then SSP1-2.6.

## 2026-12-11 22:55 — where blk3sd's remaining roughness sits; kernel-cutoff arms queued instead of a 2nd lane-stratification axis
Fit rough = c + v/R on SSP3-7.0 blk3sd (R 243 0.0033, R 729 0.0028): v ≈ 0.18, c ≈ 0.0026. At R 729 the lane-variance
part is v/R ≈ 0.00025 of 0.0028; c alone exceeds v13's 0.0017. A second stratification axis across lanes (LHS donor ×
offset, antithetic lanes) can only shrink v/R, i.e. ≤ 0.00025 of rough (score effect ≲ +0.00005 by the R-curve).
The floor c is structural, and one candidate is the kernel itself: K = 160 nearest bank years with a hard cutoff, Laplace
w 1.5 → each target year a donor year enters / leaves the pool at weight ≈ exp(−d/1.5) ≈ 0.5, so the pool's mean
weather jumps from year to year. Queued q33.sh: blk3sd with no cutoff (K 254 = whole bank) at w 1.5 and w 0.75, inner
R 32 (single jobs, gate < 13), compare with blk3sd 0.24343 and its roughness.
Fix 22:40: K 254 failed on the inner tasks (`select_donors`: pool of 168 too small). Inner pools are hist 1933-2014 + one
SSP = 168 years, so K 160 is almost no cutoff there; the inner tasks cannot test the cutoff hypothesis. q33 rerun as
K 168 (= no cutoff) at w 1.5 and w 0.75 (kernel width on inner). q34: formulation test on held-out SSP3-7.0 R 243 of
blk3sd K 254 w 1.5 (one arm, no knob search), after q33.
Fix 22:45: q34 fired early on the failed q33's "done" line, and K 254 also failed in `analog.select_donors` (same-year
slots leave < K other years). That donor schedule is unused by seqgen → `analog_ns` now caps its k at 160 (identical
forcing state for all runs so far, all at K 160). q34 waits for the second "kernel inner done".

## 2026-12-12 00:25 — kernel inner (R 32): no arm beats blk3sd K 160 w 1.5
| arm | →585 | →126 | sum | rough →585 / →126 |
|---|---|---|---|---|
| blk3sd K 160 w 1.5 | 0.20420 | 0.03923 | **0.24343** | 0.0249 / 0.0297 |
| blk3sd K 168 (no cutoff) w 1.5 | 0.20387 | 0.03923 | 0.24310 | 0.0250 / 0.0299 |
| blk3sd K 168 w 0.75 | 0.20451 | 0.03867 | 0.24318 | 0.0243 / 0.0272 |
At R 32 the inner rough is dominated by v/R (~0.025), so these tasks cannot see the floor; the cutoff only binds on
held-out pools (254). The held-out K 254 w 1.5 test (q34) started 00:22 on SSP3-7.0 R 243.

## 2026-12-12 02:45 — K 254 held-out: 0.18145 (K 160 0.18147); the kernel cutoff is not the roughness floor
blk3sd K 254 w 1.5, SSP3-7.0 R 243: 0.18145 (hard 0.0644 / typ 0.1938), pr-6 +0.00082, rough 0.0032 (K 160: 0.0033),
hybrid v13 T 0.18199. Δ −0.00002 ≈ 2 seed sd: no effect. The floor c ≈ 0.0026 is not the hard K cutoff.
Next (coordinator's ask, now that the floor did not move): `blk3sdl` = Latin square of donor strata over lanes × the 4
blocks of a year (one lane permutation per cell-year, block b shifted by b·R/4; `--strat-latin`). Inner R 32 queued
(q35.sh) after its smoke.

## 2026-12-12 04:00 — blk3sdl inner; blk3sd SSP5-8.5 R 729; roughness-floor decomposition (analysis/roughdecomp.py)
blk3sdl inner: 0.20404 / 0.03912 / sum 0.24316 (blk3sd 0.24343), rough 0.0250 / 0.0296 (blk3sd 0.0249 / 0.0297): the
Latin square changes nothing measurable (expected: it only acts on v/R).
blk3sd SSP5-8.5 R 729: 0.21931 (hard 0.0851 / typ 0.2311), pr-6 +0.00512 (v13 +0.00513); hybrid v13 T + blk3sd P
**0.22018 = v13 0.22018**. SSP1-2.6 729 running.
Roughness decomposition, blk3sd 729 SSP3-7.0 (pr-6 means; rough / 2cov as fractions of the truth variance):
| component | rough | 2cov | rough − 2cov (net MSE effect) |
|---|---|---|---|
| pred | 0.00278 | 0.00426 | −0.00147 |
| (a) kernel-mean path (bank-year indices under W) | 0.00058 | 0.00086 | −0.00028 |
| (b) residual pred − A | 0.00232 | 0.00339 | |
| (a) with W tapered over target years, sd 3 / 5 y | 0.00042 / 0.00036 | | |
| (a) with the kernel on 11-y smoothed Gt | 0.00044 | | |
| v13 | 0.00171 | 0.00300 | −0.00130 |
By year: seqgen rough 2015-17 0.00208 of 0.00278 with 2cov 0.00357 there (v13: 0.00138 / 0.00260); after 2017 seqgen
rough 0.00070 vs 2cov 0.00073 (v13 0.00032 / 0.00039).
- (a) is 0.0006, not 0.0026: donor-bank IV leaking through the kernel is NOT the floor; smoothing the weights
  (taper / GMT smoothing) would remove ≤ 0.0002 of rough. No kernel-smoothing arm queued.
- The "floor" is mostly the 2015-17 anchor years, where it is signal (2cov > rough): the net detrended effect of the
  year-to-year content is −0.00147 for seqgen vs −0.00130 for v13, i.e. seqgen's is slightly MORE useful. After 2017
  the excess roughness costs ≈ +0.00004 net. Roughness is not the lever for the remaining gap.
- Pooled MSE terms (cell-pooled bias / trend / rest) are equal to or below v13's (bias 0.02069 vs 0.02072, trend 0.01196
  vs 0.01231, rest 0.96524 vs 0.96542). The −0.0002 pr-6 gap comes from the per-cell nNSE transform and the region
  weighting: per index ΔnNSE Rx5day −0.0007, SDII −0.00025, R10mm −0.00024, CDD −0.0002, CWD +0.00014, R95p +0.00006;
  regions spread ± 0.004 (worst WNA, WCA, ESB, WSB; best NES, NSA, CAF, ECA) — scatter-like.
Rx5day check (cdddiag --index Rx5day; units are mm, the script's "d" label is CDD's): blk3sd 729 SSP3-7.0 bias −0.20 mm
(+0.011 sd), v13 −0.37 mm (+0.003 sd); late−early pred +4.19 / +4.09 vs truth +4.69; the same regions are most
negative / positive in both (CAU, SAU, NAU / SES, NES, SSA). No Rx5day-specific bias: the −0.0007 ΔnNSE sits in the
per-cell rest term, at the scatter level.

## 2026-12-12 03:45 — deployment pre-build of the hybrid (v13 + sutrfloor T, blk3sd P), NOT submitted
- `run_seqgen.py submit --fold ssp245 --cache outputs/tformer/<phase>`: all three SSPs in the bank and the fits, one
  longitude phase per call (cache, cache_p1..p3), writes `outputs/seqgen/submit/<run>/<phase>/pred_land.npz` (6 pr
  indices + i_lat / j_lon). Phase-specific: dailies / cells / thr_cells from that cache; analog stats in
  outputs/analog/<phase>; the persistence-tilt fit pools the phase-0 transition counts per AR6 region (counts.npz is
  on phase-0 cells) and maps region slopes to the phase's cells. Deployment anchor rule (3 SSPs): f_2015 = 0.434,
  month splice Jan 0.97 → Mar 0.10. Smoke cache_p1 R 16 (300 cells): pr means match the base file (Rx5day 7.22 vs 7.18,
  CDD 94.9 vs 95.2; corr 0.94-0.97 except R10mm at near-zero Antarctic values).
- `scripts/seqgen_hybrid_submit.py`: base = the verified v13 + sutrfloor n2187 `_allcells` file; replaces the 6 pr
  columns on the 27,871 land cells by seqgen's, keeps the 9 temperature columns and all ocean cells. Temperature from
  n2187 sutrfloor (the verified submission), not from the n729 v13 used in the hybrid LOSO scores (pr columns are
  pairing-invariant: no index mixes T and pr). Checks: 4,755,456 rows × 15 + row_id, row order, finite, K units,
  T columns unchanged, per-index land correlation with the base.
- Indices: seqgen computes the pr indices in-process with `SG.pr_indices_year`, verified against
  `climx.indices.annual_indices` and the truth files (`run_seqgen.py verify`); dailies are not stored.
- q36.sh: four phases at R 729 (10 workers, MemoryMax 60G, start gate load < 13, ≤ 2 at once), then assembly.

## 2026-12-12 08:35 — blk3sd full LOSO at R 729: the hybrid is level with v13 on two folds, behind on SSP1-2.6
| | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | pr-6 per fold |
|---|---|---|---|---|---|
| v13 | 0.04749 | 0.18220 | 0.22018 | **0.14996** | −0.01093 / +0.00136 / +0.00513 |
| v13 T + blk3sd P | 0.04721 | 0.18212 | 0.22018 | 0.14984 | −0.01164 / +0.00115 / +0.00512 |
| blk3sd (v10 T) | 0.04679 | 0.18158 | 0.21931 | 0.14923 | same |
| v13 T + v5fr P (earlier) | 0.04694 | 0.18167 | 0.22013 | 0.14958 | −0.01232 / +0.00002 / +0.00501 |
Hybrid − v13: −0.00028 / −0.00008 / 0.00000 (mean −0.00012). seqgen's pr gained +0.00026 mean over v5fr (CDD on SSP1-2.6
−0.0141 → −0.0127; SSP3-7.0 pr-6 +0.0011). SSP1-2.6 per index blk3sd vs v13: Rx5day −0.0105 / −0.0097, CDD −0.0127 /
−0.0112, CWD −0.0117 / −0.0108, R95p −0.0112 / −0.0108, SDII −0.0112 / −0.0106, R10mm −0.0126 / −0.0124. CDD mean bias
on SSP1-2.6 is now ≈ 0 (−0.24 d; v13 +0.00 d), so the SSP1-2.6 deficit is not a mean bias; it is spread over all six
indices (hard cohort 0.0430 vs 0.0436).
Deployment build (q36) running; on these numbers the hybrid file would not beat v13's.

## 2026-12-12 08:40 — q36 stopped (coordinator); SSP1-2.6 diagnosis (analysis/ssp126diag.py) → per-cell bias
q36 killed (parent + both phase scopes; ps clean); code and caches kept.
(1) Per-cell split vs v13 on SSP1-2.6 (region-equal; ΔnNSE attributed to first order): pr-6 ΔnNSE −0.00071 = bias
−0.00044 + trend −0.00012 + rest −0.00015. Per index: CDD −0.00148 (bias −0.00074, trend −0.00041), CWD −0.00094 (bias
−0.00069), Rx5day −0.00080 (bias −0.00053), SDII −0.00052, R95p −0.00036, R10mm −0.00015. The per-cell bias term is
larger for seqgen on every index (e.g. CDD 0.0231 vs 0.0215, CWD 0.0239 vs 0.0224 of the truth variance): no mean bias,
but larger cell-to-cell errors in the 86-y climatology.
(2) Anchor years are not it: net (rough − 2cov) 2015-17 seqgen −0.00087 vs v13 −0.00095; after 2017 seqgen −0.00049
vs v13 −0.00037 (SSP3-7.0: −0.00149 / −0.00122 and +0.00001 / −0.00009).
(3) Kernel mass on SSP1-2.6: donor GMT mean 0.91 / 1.32 / 1.31 vs target 1.07 / 1.40 / 1.40 (2015-44 / 2043-72 /
2071-2100), sd ±0.6-0.7 K; shares late: hist 0.18, ssp370 0.45, ssp585 0.37. No excess high-forcing mass (donors are
slightly cooler than the target). But at the same GMT, SSP3-7.0 / SSP5-8.5 donor years carry other aerosol states.
Arm: the amount map's SO2 term scale (`--pr-extra`, base 0.3) on blk3sd, x 0.3 / 0.6 / 1.0, inner tasks of the
SSP1-2.6 outer fold (hist+370→585, hist+585→370), R 32, single jobs (q37.sh). Next if it does not move the per-cell
bias: an aerosol axis in the donor kernel (distance on (G, EX)).
08:55 — q37 remainder runs 2-3 at a time (q37b.sh, gate < 20; coordinator). Forcing check for the SSP1-2.6 fold: the
SO2 predictor EX of the target falls 0.25 (2015) → −0.46 (2035) → −0.66 (2055) → −0.76 (2100), while the bank's
SSP3-7.0 years sit at 0.08..0.25 and SSP5-8.5 at −0.20..0.25 (hist −0.65..0.37, sd 0.36). No donor year is near the
late SSP1-2.6 aerosol state, so a kernel axis on EX cannot select better donors; the amount map's SO2 term (dE ≈
−0.6..−0.9 late) is the only lever, and `x 0.3` applies 30% of its fitted effect. q37 tests x 0.6 / 1.0 on the
SSP1-2.6 fold's inner tasks (where dE is smaller: the inner targets are 370 / 585).

## 2026-12-12 10:25 — `blk3sdm<s>`: season memory by donor reweighting (user idea via coordinator)
`--season-memory s` (blk only; name `m<s>`). At each block switch a lane's donor weight over the bank years is
kernel(forcing)[t, y] × exp(−|P_y,b − S_lane|² / 2s²): S_lane = the forced-anomaly state of the block the lane just
followed (its donor year's real block), P_y,b = the candidate year's own preceding block (block b−1, or the previous
year's last block; NaN → weight 1 when that year is not in the bank). State = region-mean pr and tas of the 3-month
block, residual of a linear fit on [1, G, EX] at the donor's OWN forcing (per block, region, variable; forcing-aware as
the user asked), standardized. Stratified u is applied on each lane's own CDF; every lane lands (no fallback).
The forcing kernel stays the primary weight. Constant s until TIME_AXES.md's memory-vs-forcing fit lands (its memory
section is not written yet).
Logging: lag-1 (season k → k+1) correlation of detrended seasonal pr anomalies, realizations (4 lanes per cell) vs
the scored scenario's truth on the same cells, overall and per target-GMT tercile (`seasonal_lag1` in the log);
`mem_kernel_mass` = share of kernel mass kept by the state factor. Smoke SSP3-7.0 R 16 (Antarctic cells): runs; mass
kept 0.36; lag-1 sim +0.014 vs truth −0.021.
Inner R 32 (q40.sh): s = 1, 0.5, legal edge tasks, vs blk3sd 0.24343. Held-out SSP1-2.6 @243 after q39 frees CPU.

## 2026-12-12 12:55 — memory variants: pr-only state (`m<s>p`) and spell-aware boundary (`q<r>`)
TIME_AXES §2/§3 (pooling agent): truth pr season-to-season memory r ≈ +0.12..0.18 (tas ≈ +0.55), no robust forcing
dependence → constant s; the season-shuffle ceiling (3-month blocks) costs CDD −0.0023, CWD −0.0020, Rx5day −0.0015
(≈ +0.0004 per fold for the hybrid if fully restored). Calibrate s by matching the realization-side `seasonal_lag1`.
- `--memory-vars pr` (name `m<s>p`): tas coordinate dropped from the state distance.
- `--memory-spell r` (name `q<r>`): candidates whose real pre-state at the landing day (dry/wet × run length × heavy)
  differs from the lane's current state get weight factor r (soft spell continuity at the block edge, stratification
  kept, every lane lands). Diagnostic `mem_spell_match` = kernel×state mass share on matching candidates.
Smoke m1pq0.3 SSP3-7.0 R 16: runs; mass kept 0.24, matching share 0.37.
q42.sh: inner R 32 m1p and m1q0.3 (legal edge tasks; load gate < 16), next to q40 (m1, m0.5).
Coordinator's q41 (pr_extra x 0.0 / 0.15 held-out SSP1-2.6 @243) running; x 0.3 / 0.6 / 1.0 gave 0.046694 / 0.046343 /
0.044447 (monotone worse upward).
13:10 — load spike to 31.8 (q40 / q41 / q42 gates passed in the same minute); coordinator froze m1p-ssp126 and
m0.5-ssp126 (they thaw). q40 / q42 parents stopped; remaining launches serialized in q43.sh / q44.sh through a shared
flock (outputs/seqgen/logs/launch.lock: load < 16 AND < 4 climx-seq scopes, lock held 300 s after each launch).
m1 inner →585: 0.203381 (blk3sd 0.204202, −0.00082); pr seasonal lag-1 sim 0.035 vs truth 0.120 (same cells) — the
state term at s = 1 restores little memory. q44: m0.25 (both tasks) and the base blk3sd's own lag-1 (seed 1, →585).
13:20 — q45: blk12sd held-out SSP1-2.6 @243 (decisive memory check vs blk3sd x0.3 0.046694), same launch lock.

## 2026-12-12 15:20 — blk3sdm inner so far (R 32; →585 / →126; pr seasonal lag-1 sim vs truth 0.120 / 0.092)
| arm | →585 | →126 | lag-1 →585 | lag-1 →126 |
|---|---|---|---|---|
| blk3sd | 0.20420 | 0.03923 | (s1 run pending) | |
| m1 | 0.2034 | 0.0386 | 0.035 | 0.043 |
| m0.5 | 0.2032 | 0.0380 | 0.054 | 0.066 |
| m0.25 | 0.2031 | pending | 0.061 | |
| m1p | 0.2036 | pending | 0.030 | |
Lag-1 rises as s shrinks but stays at about half of truth's; inner scores fall monotonically with it (−0.0006 to −0.0011
on →585). blk12sd held-out SSP1-2.6 @243 started 15:11 (q45).
15:25 — q37b inner (SSP1-2.6 outer fold; hist+370→585 / hist+585→370): x 0.3 0.2124 / 0.1761; x 0.6 0.2125 / 0.1761; x 1.0 0.2123 / 0.1759 — flat (inner targets have small dE, as expected); held-out SSP1-2.6 @243 x 0.3 / 0.6 / 1.0 = 0.046694 / 0.046343 / 0.044447 (coordinator, q39) decides: x stays 0.3, q41 tests 0.0 / 0.15.
15:50 — Queue bug: in q43/q44/q45 the backgrounded systemd-run child inherited the flock fd 9, so every running job HELD outputs/seqgen/logs/launch.lock for its whole life → inner jobs ran strictly one-at-a-time, and since 15:11 the blk12sd held-out run blocked all remaining inner launches (load sat at ~7). Killed q43/q44 parents (bash + flock waiters only; blk12sd untouched, verified with ps). q46 replaces both tails with `9>&-` on the child and a new lock file launch2.lock (launch.lock stays held by blk12sd until it exits). Same gate: load < 16, < 4 climx-seq scopes, 300 s hold. Order: m1q0.3 →585, blk3sd-s1 →585 (seed noise + base lag-1), m1q0.3 →126, m1p →126, m0.25 →126.
15:50 — Memory inner so far (R32; →585 trained hist+126 / →126 trained hist+585; base blk3sd 0.2042 / 0.0392): m1 0.2034 / 0.0386; m0.5 0.2032 / 0.0380; m0.25 0.2031 / —; m1p 0.2036 / —. Sim pr seasonal lag-1 m1 0.035, m1p 0.030, m0.5 0.054, m0.25 0.061 vs truth 0.120 (→585 cells). Base blk3sd held-out lag-1 ≈ 0.000 (x0 / x0.15 logs) vs truth 0.092. Every memory arm loses 0.0006–0.0011 on →585 — above the 0.0002 misrank band; lag-1 and loss both rise as s shrinks.
15:50 — q41 (coordinator) held-out SSP1-2.6 @243: x0.0 0.0461, x0.15 0.0465 vs x0.3 0.046694 → x 0.3 stays.
15:55 — blk3sda (coordinator formulation; `--amount-ar ρ`, name code `a<ρ>` after the blk/sd codes): cell-level AR(1) season memory on AMOUNTS, donors untouched (same kernel, stratification, no state weighting). Per cell and season (JFM/AMJ/JAS/OND = the blk3 blocks), the R lanes of a cell share the target year's forcing, so their seasonal totals sample that cell's forced distribution: rank (random tie-break) → z = Φ⁻¹((rank+½)/R); z' = ρ z'_prev + √(1−ρ²) z (z'_prev carried across seasons and year ends); the lane's non-anchored days are scaled by S(Φ(z'))/S, S(·) the lanes' interpolated empirical quantile, factor clipped to [1/3, 3]. Marginal per cell-season ≈ preserved (z' stays N(0,1)), forced mean kept, wet-day frequency only moves via days crossing 1 mm. Constant ρ (TIME_AXES §2: no forcing dependence; per-season/region ρ not implemented). Synthetic smoke (50 cells × 32 lanes × 40 y, gamma dailies): ρ 0.3 → detrended seasonal-mean lag-1 0.267 (raw −0.003), mean 1.1991→1.1989, sd 0.321→0.319, rms log-factor 0.090, clip share 0. Logs: `amount-AR: rms log factor, clipped share` + the usual sim-vs-truth lag-1.
q47 (replaces q46; s1 →585 and m1q0.3 →585 already running): blk3sda0.15 →585, blk3sda0.3 →585 (calibration bracket around truth lag-1 0.120), m1q0.3 →126, blk3sda0.15 →126, m1p →126, m0.25 →126.
16:05 — Self-inflicted kill: stopping the q46 waiter with `pkill -P <subshell>` also killed the `systemd-run --scope` client (a child of the subshell, it IS the job's parent) → m1q0.3 →585 (started 15:48) died with BrokenPipe, leaving 4 orphan workers in its scope; those were killed and verified gone. Log kept as inner_blk3sdm1q0.3_ssp126.killed.log; q48 relaunches it on launch2.lock. Lesson: stop a queue by killing the bash parent and the `sleep`/`flock` only, never `pkill -P` the launch subshell. blk3sd-s1 →585 unaffected (2/14 chunks at 16:00).
16:25 — blk3sd seed 1 inner →585 (R32): 0.20414 (s0 0.20420; Δ −0.00006), Rx5day/CDD/CWD −0.0264/−0.0375/−0.0327 (s0 −0.0258/−0.0381/−0.0324); sim seasonal lag-1 0.001 (truth 0.120). One seed pair → inner seed noise ~0.0001. Memory arms' →585 losses vs s0 (m1 −0.00082, m0.5 −0.00101, m0.25 −0.00107, m1p −0.00063) are 6–18× that, and all three pr spell/amount indices get worse (CDD −0.0381 → −0.0400, CWD −0.0324 → −0.034..−0.036, Rx5day −0.0258 → −0.028): donor-weighting memory = clear inner loser.
16:40 — blk3sda0.15 inner →585 (R32): 0.20378 vs blk3sd s0 / s1 0.20420 / 0.20414 → −0.00042 (≈4–7× the seed pair). Sim seasonal lag-1 0.114 vs truth 0.120 → ρ 0.15 hits truth's memory. Amount-AR rms log factor 0.088, clipped 0.13 %. Per index: Rx5day −0.0258 → −0.0273, CDD −0.0381 → −0.0386, CWD −0.0324 → −0.0326, R95p −0.0348 → −0.0358, SDII −0.0312 → −0.0335, R10mm −0.0337 → −0.0344. compare.py split (bias/trend/rest/rough): the loss is BIAS — Rx5day 0.0381 → 0.0408, CDD 0.0832 → 0.0872, SDII 0.0525 → 0.0551 — with roughness and rest unchanged (Rx5day rough 0.0241 → 0.0239). m1 is the opposite: its loss is roughness (Rx5day 0.0241 → 0.0265, CDD 0.0278 → 0.0307, CWD 0.0291 → 0.0318; fewer effective donors) plus rest, with CDD bias slightly lower (0.0832 → 0.0822).
Reading: restoring truth's lag-1 bought no visible signal in either formulation (rest/2cov flat); each carries its own side effect: donor narrowing → roughness (m), multiplicative amount rescale → per-cell bias via 1 mm crossings and a convex annual max (a).
16:40 — blk3sdr (`--block-perm-rho ρ`, code r<ρ>): memory with NO side effect on the block-local ensemble. At each block start the cell's stratified donor years are drawn exactly as blk3sd, then handed back to the cell's non-anchored lanes by a Gaussian rank copula: donors sorted by their real block total at that cell, lanes sorted by ρ z_lane + √(1−ρ²) ε (z_lane = normal score of the lane's previous block-total rank), k-th lane gets the k-th donor. Donor multiset per cell-block unchanged (asserted in smoke), amounts untouched (no rescale → no bias channel), no landing match. Synthetic smoke ρ 0.3 → lag-1 of standardized block totals 0.279. Only cross-block spell joins and within-year index combinations (annual max / spell over seasons) can change.
q47 stopped at its gate wait (bash parent + subshell + sleep killed by PID; a0.3 →585 and m1q0.3 →585 untouched). q49: r0.15 →585, m1q0.3 →126, r0.15 →126, a0.15 →126. Dropped m1p / m0.25 →126 (clear →585 losers).
16:58 — blk3sdm1q0.3 (spell-aware season memory) inner →585: 0.20319 (blk3sd 0.20420 → −0.00101; m1 0.20338), lag-1 0.041 (truth 0.120); Rx5day −0.0283 CDD −0.0397 CWD −0.0354; spell-match share of kernel×memory mass 0.375. Spell-aware boundary adds more donor narrowing and loses more: clear inner loser. Its →126 half (q49) kept only to complete the pair.
16:59 — blk3sda0.3 inner →585: 0.20351 (−0.00069 vs blk3sd; a0.15 −0.00042), lag-1 0.229 (overshoots truth 0.120), rms log factor 0.154, clipped 0.50 %; Rx5day −0.0290 CDD −0.0389 CWD −0.0324 SDII −0.0356. Loss grows with ρ, again led by Rx5day / SDII (amount-side indices) → the amount rescale's bias channel scales with the rescale size; a0.15 is the least bad a-arm.
17:25 — blk3sdr0.15 inner →585: 0.20394 (−0.00026 vs blk3sd s0; s1 −0.00006), lag-1 0.110 (truth 0.120). Rx5day −0.0273 CDD −0.0379 CWD −0.0325 SDII −0.0328. Split: bias again carries the loss (Rx5day 0.0381 → 0.0409, CDD 0.0832 → 0.0877, SDII 0.0525 → 0.0553) — the SAME bias shift as a0.15 although r leaves every block's ensemble distribution exactly unchanged → the bias shift is caused by the memory itself, not by the rescale.
Signed bias (pred − truth, mean over land cells, →585 inner; tool /tmp scratch signbias.py): base blk3sd Rx5day −2.47 mm (frac cells > 0: 0.21), CDD +0.69 d, SDII −0.101, R95p −15.7 mm (−0.23 sd), CWD +0.17. Memory moves the ensemble-mean annual indices the physically expected way — positively correlated seasons give fewer independent chances for the annual max (Rx5day 65.53 → 65.21 for r0.15, a0.15 65.20) and longer cross-season dry runs (CDD 59.19 → 59.30) — and both moves go AGAINST the base's existing biases (Rx5day already too low, CDD already too high). So the no-memory base benefits from compensating errors: independence inflates Rx5day and partly hides an amount-tail deficit (R95p −16 mm, Rx5day −2.5 mm, SDII −0.1, 80 % of cells low).
Implication: memory alone cannot pay; it can only pay together with a fix of the wet-tail amount deficit (a daily-field amount correction, before indices). The deficit itself (~−0.13…−0.23 sd on Rx5day/SDII/R95p) is a bigger lever than the memory.
17:30 — Wet-tail check before building a tail correction (coordinator: tail-only first, honest per fold, compare with v13):
Signed bias (pred − truth, land mean; z = median bias / truth sd; ">0" = share of cells too high):
| run | Rx5day mm | CDD d | CWD d | SDII | R95p mm | R10mm d |
|---|---|---|---|---|---|---|
| inner →585 (hist+126) blk3sd | −2.47 (>0 0.21) | +0.69 | +0.17 | −0.101 | −15.7 | −0.01 |
| inner →126 (hist+585) blk3sd | +0.71 (>0 0.62) | −1.28 | −0.14 | +0.032 | +3.9 | — |
| inner →126 blk3sdm1 | +0.60 | −1.16 | −0.15 | +0.026 | +3.2 | — |
| HELD-OUT SSP1-2.6 blk3sd x0.3 @243 | −0.20 (z −0.010, >0 0.47) | −0.82 | −0.10 | −0.007 | −1.79 | −0.08 |
| HELD-OUT SSP1-2.6 v13 @729 | −0.25 (z −0.010, >0 0.47) | −0.60 | −0.07 | −0.017 | −2.71 | −0.12 |
The tail bias flips sign between the two inner tasks (too low when the target is warmer than every donor, too high when colder) → it is the qa map's under-extrapolation (strength 0.8) on the one-scenario inner tasks, not a generic wet-tail deficit. On the deployment-like held-out SSP1-2.6 fold (donors from hist + 370 + 585) the mean tail bias is ≈ 0 and no worse than v13's (Rx5day −0.20 vs −0.25 mm, R95p −1.8 vs −2.7 mm, SDII −0.007 vs −0.017); blk3sd's real gap to v13 there is CDD (−0.82 vs −0.60 d, too short), which is exactly the index memory lengthens.
Consequence: (1) a tail correction has ~nothing to fix in the mean on SSP1-2.6; (2) the →585 inner task misranks memory (its extrapolation tail deficit is what memory aggravates), while on →126 memory moves bias the right way. → r0.15 straight to held-out SSP1-2.6 @243 (q50, first in line), a0.15 →126 after it. q49 stopped at its gate wait (PIDs, nothing launched); m1q0.3 →126 and r0.15 →126 already running.
17:40 — blk3sdm1q0.3 inner →126: 0.03822 (blk3sd 0.03923 → −0.00101; m1 0.03856), lag-1 0.050 (truth 0.092). Pair sum 0.24141 vs blk3sd 0.24343.
17:50 — blk3sdr0.15 inner →126 (hist+585 → SSP1-2.6): 0.039234 vs blk3sd 0.039231 (+0.000003), lag-1 0.109 (truth 0.092). Pair sum 0.24317 vs blk3sd 0.24343 (−0.00026, all from →585). Split on →126: bias DOWN (Rx5day 0.0263 → 0.0252, CDD 0.0421 → 0.0391, SDII 0.0321 → 0.0309; signed Rx5day +0.71 → +0.38 mm, CDD −1.28 → −1.16 d), rest slightly UP (Rx5day 1.0177 → 1.0189, CWD 1.0091 → 1.0115), roughness flat. Confirms the sign-flip reading: memory's ensemble-mean shift helps where the base tail is too high / CDD too short (→126) and hurts where the tail is too low (→585 extrapolation). Held-out SSP1-2.6 (q50, started 17:32) is the deciding screen.
17:55 — **blk12sd held-out SSP1-2.6 @243** (decisive memory check): 0.046637 vs blk3sd 0.046694 → −0.000057 (seed sd at 243 ≈ 1e-5); v13-T hybrid 0.047058 vs 0.047114 (−0.000057). ΔnNSE per index: Rx5day −0.00019, CDD −0.00001, CWD +0.00004, R95p −0.00021, SDII −0.00022, R10mm −0.00026. Sim seasonal lag-1 0.076 (truth 0.092; blk3sd ≈ 0.000). Split: CDD bias share 0.0243 → 0.0218 (signed CDD bias −0.82 → −0.43 d: memory fixes most of the too-short-CDD gap vs v13's −0.60), roughness down on Rx5day/CDD; but R10mm / R95p bias up (0.0330 → 0.0340, 0.0291 → 0.0298) and the intensity indices lose ~0.0002 each. CDD's cell-mean error gain does not reach the region-weighted CDD nNSE (−0.00001). Reading (coordinator's criterion): it loses, so with whole-year blocks the memory gain is outweighed by fewer donor years per lane-year (1 vs 4). The memory effect itself is visible and right-signed on CDD → r0.15 (4 donors/yr kept, lag-1 ≈ truth) is the cleaner test, held-out running since 17:32. → compare_blk12sd_blk3sd_n243_ssp126.json
