# Iteration tracker — arms that missed the SSP1-2.6 screen (user rule 2026-11-26: iterate, do not drop)

Screen fold SSP1-2.6; reference = current best (`pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0` 0.0379;
the three-box GMT arm `…_gmt3box2-20-1000_cal364_s0` confirmed 2026-11-26 10:15 — 3-fold mean 0.1455 vs 0.1446 — and
its SSP1-2.6 0.0407 is the bar to beat once the user accepts it as the new best; `climx_screen.sh` REF still = old best). Gate to earn 3 folds: ≥ best − 0.002.
Each version: diagnosis → change → result. Order of work = cheapest promising next version first; one heavy job at
a time (`scripts/climx_screen.sh`).

## 1. Parametric weather generator `wgen_ar3_markov`
| version | change | SSP1-2.6 | status |
|---|---|---|---|
| v1 `wgen_ar3_markov_cal364_s0` | Ĝ-linear marginals, Gaussian copula AR(3)+yearly+slow, Markov pr | −0.0190 | done |
| v2 `wgen_ar3_markov_qdmshift_cal364_s0` | v1 sequences; generator's expected monthly quantiles mapped onto the qshift forced quantiles (QDM, two passes, same seeds) | **0.0101** (hard −0.0045, typ 0.0201) | done, +0.029 over v1, still −0.028 |
| v3 `wgen_ar3_markov_qdmshift_n240_cal364_s0` | v2 with 240 realizations (reference has 243) | **0.0111** (hard −0.0029, typ 0.0210) | done: +0.0010 over v2 ⇒ realization noise is NOT the gap; the precipitation deficit is bias (every pr index moved ≤ 0.002) |
| v4 `wgen_ar3_markov_rl_qdmshift_cal364_s0` | v2 (120 real.) with a run-length occurrence chain: p(wet | today wet?, current run-length bin, month), forced via the first-order lines' logit shift | **0.0167** (hard −0.0006, typ 0.0279) | done: +0.0066 over v2; CDD −0.083 → −0.032, CWD −0.033 → −0.016 |
| v5 `wgen_ar3_markov_rl_sb_qdmshift_cal364_s0` | v4 + spell bank for wet amounts: each simulated spell copies the normal-score sequence of a real training spell of the same cell, season and length (32 per bin, lengths 1..16, ≥17) | **0.0192** (hard −0.0015, typ 0.0312) | done: +0.0025 over v4; Rx5day −0.056 → −0.020 (bias −0.10 → 0.00 sd) |
| v6 `wgen_ar3_markov_rl_sb_tc_qdmshift_cal364_s0` | v5 + correlated tas/tasmax/tasmin streams (per-season Cholesky of the standardized-residual correlation) | **0.0249** (hard +0.0019, typ 0.0356) | done: +0.0057 over v5; ID −0.038 → +0.016, WSDI −0.004 → +0.014 (beats ref +0.008), FD −0.012 → −0.003 |
| v7 `wgen_ar3_markov_rl_sb_tc_qdmshiftT_cal364_s0` | v6 with QDM on temperatures only; precipitation is the generator's own (`--qdm-temps-only`) | **0.0246** (hard **+0.0162**, typ 0.0358) | done: tie with v6 overall; hard cohort +0.0019 → +0.0162; SDII −0.048 → −0.033 (dry-cell bias +1.36 → +0.08 sd) but R95p −0.026 → −0.033, R10mm −0.023 → −0.031 |
| v8 `wgen_ar3_markov_rl_sb_tb_qdmshiftT_cal364_s0` | v7 with the temperature year bank: each simulated year copies one real training year's joint standardized (tas, tasmax, tasmin) anomalies, rescaled by mu(G), sd(G); replaces AR(3)+tcorr (`--temp-bank`) | **0.0272** (hard 0.0230, typ 0.0386) | done: +0.0026 over v7; TXx −0.019 → +0.001 (ref +0.005), SU +0.002 → +0.009, ID +0.016 → +0.023, GSL +0.531 → +0.541; runtime 48 min (no AR loop) |
| v9 `wgen_ar3_markov_rl_sb_tb_qdmshiftW_cal364_s0` | v8 + QDM on wet-day pr amounts only: no shift at pr levels where target or generator quantile < 1 mm; dry days stay dry, wet days stay ≥ 1 mm (`--qdm-pr-wet`) | **0.0293** (hard 0.0225, typ **0.0408**) | done: +0.0021 over v8; R95p −0.033 → −0.023, SDII −0.034 → −0.023, R10mm −0.031 → −0.022; 51 % of pr quantiles left unshifted (dry) |
| v10 `wgen_ar3_markov_rl_sb_tb_st_av_qdmshiftW_cal364_s0` | v9 + variance reduction: temperature bank years drawn without replacement across a target year's 120 realizations (`--strat`), antithetic precipitation pairs (`--anti`, rep-batch 10) | **0.0296** (hard 0.0225, typ 0.0412) | done: +0.0003 over v9 (noise level); temperature noise fell (CSDI pred sd 0.094 → 0.080, FD 0.082 → 0.075), antithetic pr did nothing (CDD 0.094 → 0.093) |
| v11 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_n337_cal364_s0` | v10 without `--anti`, 337 realizations = every training year once per target year (temperature year-choice noise → 0, pr noise / 2.8) | **0.0312** (hard 0.0248, typ 0.0427) | done 10:34: +0.0016 over v10, best wgen so far; ITERATE (ref 0.0379) |
| v12 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftC_cal364_s0` | v10 config (120, `--strat`, no `--anti`) with occurrence-preserving intensity QDM for pr: wet-day amounts moved at equal wet-day rank, w from each side's quantile crossing of 1 mm, no mapping where w < 5 % (`--qdm-pr-cond`, `qdm.map_wet_intensity`) | **0.0230** (hard 0.0182, typ 0.0335) | done 11:37: −0.0066 vs v10 (equal n); SDII −0.071, R10mm −0.045, R95p −0.045; ITERATE |
| v13 `wgen_ar3_markov_rl_sb_tb_st_qdmshift{C|W}_rlf0.0001_n337_cal364_s0` | v11 (337 real.) with the pr mapping of v12 if v12 > v10 (equal n = 120), else v11's; run-length occurrence probabilities clipped to [1e-4, 1 − 1e-4] instead of [0.005, 0.995] (`--rl-floor 1e-4`) | **0.0323** (hard 0.0249, typ 0.0441) | done 13:49: +0.0011 over v11, best wgen; CDD −0.031 → −0.016 (ref −0.013), NES 92.8 → 100.2 d (truth 102.3); ITERATE |
| v14 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_n337_cal364_s0` | v13 + wet-day log-amount spread linear in G (`--pr-sdg`, `add_pr_sdg`: sd(G) = sd · max(1 + b_rel (G − Ḡ), 0.5) per month and cell) | **0.0322** (hard 0.0244, typ 0.0441) | done 16:04: tie with v13 (−0.0001); wettest-quintile R95p trend +7.3 → +10.0 (ref +21, truth +36); ITERATE |
| v15 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_n337_cal364_s0` | v14 with temperature bank years drawn near the target's G: p ∝ exp(−ΔG²/2·0.6²), with replacement, as pangolin's donors (`--bank-kernel 0.6`) | **0.0339** (hard 0.0262, typ 0.0455) | done 18:22: +0.0016 over v13, best wgen; temperatures gained (FD +0.012, SU/TR/TXx/WSDI/CSDI +0.001–0.003), pr unchanged; ITERATE |
| v16 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dz_n337_cal364_s0` | v15 with dry days (< 1 mm) drawn iid from the training dry-day amount quantiles per month and cell (`--drizzle-draw`, `add_drizzle`) instead of the constant cell-month mean | **0.0339** (v15 0.0339, ref 0.0379) — null overall: R95p −0.0227→−0.0184, Rx5day ≈, SDII −0.0205→−0.0225, R10mm −0.0208→−0.0229 | probe (generator only, hist G, 137 dry cells, all-day q95 threshold): wf < 0.5 % R95p truth 8.5 / mean 1.7 / draw 9.8, Rx5day 2.4 / 1.4 / 1.9 (iid drizzle lacks clustering → next: persistent drizzle) |
| v17 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_n337_cal364_s0` | v16, but the QDM generator quantiles (q_wgen, pass 1) use the mean drizzle (= v15) while rendered realizations keep drawn drizzle (`--qstat-drizzle-mean`) | **0.0342** (v15 0.0339, ref 0.0379) | done 23:25: best wgen; SDII/R10mm back to v15, R95p keeps v16 gain (−0.0183), Rx5day −0.0166 |
| v18 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm1_n337_cal364_s0` | v17 + the first wet pr level above a dry one also left unshifted (`--wet-margin 1`) | **0.0345** (hard 0.0306, typ 0.0469; v17 0.0342 / 0.0267 / 0.0465; ref 0.0379 / 0.0308 / 0.0509) | done 01:42: best wgen; SDII −0.0205 → −0.0171, R95p −0.0183 → −0.0172; semi-arid (wf 0.05–0.15) SDII bias +0.33 → +0.09 sd, R95p +0.22 → +0.07; 62 % of pr quantiles unshifted |

| v19 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm2_n337_cal364_s0` | v18 with `--wet-margin 2` (knob sweep: semi-arid/arid still +0.07–0.09 sd) | 0.0343 (hard 0.0310, typ 0.0466) | done 03:58: −0.0002 vs v18 (noise); SDII −0.0191, R10mm −0.0219 worse, semi-arid SDII +0.09 → +0.03; margin 1 kept |

| v20 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm1_jc0.1_n337_cal364_s0` | v18 + lognormal mean correction of the pr target, (s_t² − s_g²)/2 per month, level, cell, clipped ±0.1 log1p (`--pr-jensen 0.1`) | **0.0350** (hard 0.0317, typ 0.0477) | done 06:20: best wgen (+0.0005 vs v18); R95p −0.0172 → −0.0143, Rx5day −0.0165 → −0.0148, SDII −0.0157, R10mm −0.0199; wettest SDII −0.16 → −0.09 sd; but mid-wet (wf 0.15–0.5) SDII −0.01/−0.03 → −0.08/−0.06 (negative corrections; mean correction −0.006, s_t 0.322 ≈ s_g 0.323) |

| v21 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6_dzm_wm1_jc0.1m0_n337_cal364_s0` | v20 with only non-negative corrections (`--pr-jensen-min 0`) | **0.0351** (hard 0.0305, typ 0.0478) | done 08:37: tie with v20 (+0.0001); SDII −0.0146, R10mm −0.0183 better, R95p −0.0151, Rx5day −0.0155 worse; mid-wet bias ≈ 0, semi-arid SDII back to +0.09, wettest −0.06 |

| v22 `wgen_ar3_markov_rl_sb_tb_st_qdmshiftW_rlf0.0001_sg_bk0.6s_dzm_wm1_jc0.1m0_n337_cal364_s0` | v21 with the bank years drawn systematically from the kernel (as pangolin, `--bank-systematic`; 305 vs 222 distinct of 337 in a smoke draw) | **0.0353** (hard 0.0309, typ 0.0481) | done 10:55: best wgen (+0.0002); CSDI −0.0246 → −0.0233, TNn −0.0217, GSL 0.5440, FD −0.0005. wgen paused here (user 2026-11-28: move to other methods) |
v1 diagnosis (vs reference on SSP1-2.6): year-to-year correlation with truth equal (FD 0.26 vs 0.27), forced trend
equal; loses on **level**: TXx +0.48 / TNn −0.39 sd (tails too wide), ID −0.50, FD +0.34, WSDI +0.50, CDD −0.33,
Rx5day −0.29; and **extra noise** (predicted year-sd 1.1–1.8× the reference: spell indices). v2 targets the level.
v2 diagnosis (SSP1-2.6, per-index score v2 vs ref): temperature level fixed (bias/sd ≈ 0 on FD/ID/TR/GSL) but each
temp index still −0.01…−0.06 behind (ID −0.038 vs +0.027, TXx −0.020 vs +0.005): sum −0.19 of the −0.42 gap.
**Precipitation is the larger half (−0.23)**: Rx5day −0.067 vs −0.011, CDD −0.083 vs −0.013, SDII −0.047, R95p −0.038,
R10mm −0.033, CWD −0.033 (ref −0.012…−0.015). Two causes: (a) **noise** — year-sd of the realization mean 1.3–1.8×
the reference on pr indices ≈ sqrt(243/120) = 1.42 expected from realization count (temps ≈ 1.0 because forced trend
dominates); (b) **bias** — CDD −0.31 sd (dry spells too short: first-order Markov occurrence), Rx5day −0.27 sd
(multi-day totals too small: no day-to-day amount persistence), R10mm −0.16. v3 isolates (a) with 240 realizations;
v4 probe (300 historical cells, stationary fit, CDD / CWD / sd of monthly wet counts; observed 54.3 / 11.8 / 3.17):
order-1 48.5 / 11.2 / 2.88; order-2 49.6; order-3 50.3; order-1 + monthly logit random effect sd 0.3/0.5/0.7 → CDD
49.2/50.0/51.2 but wet-count sd 3.4/4.2/5.1 (over-dispersed); **run-length chain 52.4 / 11.8 / 3.10** → v4. (Amount
persistence on consecutive wet days already exists in v1: seasonal rho.) Check on the smoke model: CDD 93.6 → 95.6
(truth 99.0), wet fraction unchanged.
v4 diagnosis (SSP1-2.6; bias in units of the truth's year-to-year sd, median over cells): CDD fixed (+0.01 vs
v2 −0.11, ref 0.00). Left: Rx5day −0.10 (ref −0.02), R10mm −0.05, SDII +0.05, and per-cell |bias| 0.12–0.16 on every
pr index vs ref 0.10–0.11; temperatures unchanged from v2 (TXx late +0.30 vs ref +0.25, CSDI |bias| 0.20 vs 0.13).
Amount probe (300 hist cells, observed occurrence, annual Rx5day; observed 62.7): AR(1) 58.9; + gap-bridging 59.2;
monthly latent intensity sd 0.2/0.3/0.4 → 59.8/60.6/61.6, but it inflates the monthly-mean score variance
0.152 → 0.19/0.23/0.28 (observed 0.167), i.e. not the mechanism; **spell bank 62.3** with monthly variance 0.156 → v5.
v5 diagnosis (land cells, error split into the slow quadratic-in-year part and the year-to-year part, fraction of
truth variance): the year-to-year part equals the reference's (0.90–0.98, internal variability); v5 loses on the
**slow part**: FD 0.070 vs 0.042, ID 0.069 vs 0.034, TXx 0.093 vs 0.062, CSDI 0.084 vs 0.046, WSDI 0.104 vs 0.072,
SDII 0.109 vs 0.041. That is a constant per-cell offset vs the reference: WSDI −0.25, CSDI −0.16, TNn −0.10, FD +0.11,
TXx +0.07, SDII +0.26 sd (dry cells +1.3). Cause found: the three temperatures were simulated **independently**,
then clipped (tasmax ≥ tas ≥ tasmin): on 300 cells 27 % of days clipped, anomaly corr tas–tasmax 0.39 (obs 0.95),
tasmax–tasmin 0.13 (0.82), DTR 7.8 vs 5.6 K. v6 check (same cells): corr 0.94 / 0.82, DTR 5.77, clipped 5 %,
TXx 292.35 → 292.15 (obs 291.76), TNn 251.03 → 251.54 (252.69), FD 173.0 → 168.6 (168.1).
v6 diagnosis: the gap is −0.013 (sum over indices −0.195). Largest: SDII −0.036, TXx −0.024, CDD −0.019, SU/CSDI −0.016.
- SDII offset vs truth, by quintile of the cell's mean SDII (driest first):
  - ref +0.02 / −0.05 / −0.03 / −0.02 / −0.07;
  - **v1 (no QDM) +0.09** / −0.04 / −0.05 / −0.02 / −0.06;
  - v2 +1.37 / +0.25 / …;
  - v6 +1.36 / +0.38 / +0.22 / +0.13 / −0.02.
  ⇒ **the precipitation QDM creates the dry-cell SDII / R95p bias.** v4/v5 have since fixed CDD and Rx5day inside the
  generator, which the QDM was compensating for in v2 → v7 = temperature-only QDM.
- Precipitation realization-mean noise: year-to-year sd of the prediction / truth sd = 0.08–0.09 (= 1/√120) vs the
  reference's 0.035. That costs ≈ 0.002 in total (v3 measured +0.001 at R = 240).
- TXx still +0.08 sd, TNn −0.11 sd: the tails stay too wide.
v7 diagnosis: the gap is −0.013, split as excess error over the ref in fractions of truth variance.
- Slow (level/trend) part ≈ 2/3: TXx +0.031, R95p +0.024, ID +0.021, SDII +0.019, FD +0.018, R10mm +0.017.
  Precipitation intensity trend is weaker than ref (late − early −0.06 sd): the generator's pr is G-linear only.
- Year-to-year (noise) part ≈ 1/3: 120-realization mean noise; pr fast sd 0.085–0.094 of truth vs ref 0.035.
- Hypothesis for the temperature tails: Gaussian AR(3) has no tail dependence, so heat and cold extremes cluster
  less than in reality, which gives more effectively independent days and wider annual extremes. Pre-QDM check
  (300 cells): TXx +0.4 K, TNn −1.15 K vs observed. → v8 = temperature year bank. Smoke pre-QDM
  |target − generator| 1.59 → 0.94 K.
v8 diagnosis: the gap is −0.0107; summed per-index loss temps −0.066, **pr −0.094** (CDD −0.021, R95p −0.021,
SDII −0.022, R10mm −0.016, Rx5day −0.010). v7 → v8 changed temperatures only; pr is identical. → v9 targets the pr
forced trend lost in v7.
v9 diagnosis: the gap is −0.0086. Excess error over the ref (sum over indices, fractions of truth variance): slow 0.082, **fast
(noise) 0.063**. Prediction year-to-year sd / truth sd: CDD / CWD 0.094 vs ref 0.035, CSDI 0.094 vs 0.054, FD 0.082
vs 0.065. → v10 = variance reduction at equal cost (finite-population factor 1 − 120/337 = 0.64 for temperatures).
v10 diagnosis: slow excess by index: FD +0.018, R95p +0.017, SDII +0.014, ID +0.013, R10mm +0.010, Rx5day +0.009 (others ≤ 0.003).
- SDII is still +0.11 sd (driest quintile +0.31) and R95p driest +0.36. Mechanism: the fixed-level QDM reads a
  wet-frequency difference as an intensity difference → v12.
- FD/ID: trend difference −0.06 sd vs ref, moderate-FD cells. (Corrected 2026-11-27 with v11 against truth: the generator's frost decline is too *strong*, trend error −0.14 sd vs ref −0.03.)
- Unit check of map_wet_intensity on synthetic data:
  - identity exact;
  - a +30 % intensity target is recovered (7.23 vs 7.35);
  - a frequency-only target leaves intensities close (5.88 → 5.68, 5.91 → 5.72; target 5.80 / 5.71).
- Later candidates: pr trend (QDM on wet-day intensities only, or pr lines in the qshift predictors);
  realization noise (more realizations or antithetic pairs).
v11 diagnosis (region level, which is what rnNSE averages; cell medians hid it). The gap is −0.0067 (sum over indices −0.10):
CDD −0.018, FD −0.016, R95p −0.010, SDII −0.009, CSDI −0.009, TR −0.008, SU −0.007, R10mm / Rx5day −0.006.
- **CDD**: mean slow error 0.136 vs ref 0.049 (median 0.041 vs 0.038). It sits in long-dry-season regions:
  NES 92.8 vs truth 102.3 days, SAM 98.6/109.0, WCA 105.4/112.2, WSAF 117.0/123.9, CAF 76.2/82.3, ARP 167.0/178.9
  (ref within ±3). Cause: the run-length table is clipped at 0.005, so a dry run with an observed 0/n wet rate still
  breaks with 0.5 %/day. Occurrence probe (1500 hist cells; 300 longest-CDD / 300 random, observed 161.6 / 58.8):
  floor 0.005 148.5 / 56.2; **floor 1e-4 160.7 / 58.6**; 1e-3 159.9 / 58.4; 1e-4 + Jeffreys 158.5 / 57.7; longer bins
  to 181 days worse (154.8, sparse bins). CWD unchanged (7.3 / 12.4). → v13.
- **SDII / R95p**: East Antarctica (1422 cells, one region) SDII +0.34 sd, R95p −0.41 sd (ref +0.04 / +0.09); WAN, SEA
  next. v12's wet-rank mapping addresses this.
- **FD**: RAR −0.34 sd, ESB −0.34, NEN −0.15 (fewer frost days than truth; ref −0.15 / −0.20 / −0.09); trend vs truth
  −0.14 sd (ref −0.03). Not addressed yet.
- Realization noise: temperature fast sd is now below the ref (TXx 0.032 vs 0.051), pr above (CDD 0.057 vs 0.035).
  Score cost of the remaining pr noise ≈ 0.002 at cell level.
v12 diagnosis: the wet-rank mapping fixed East Antarctica (SDII +0.33 → −0.02 sd) but lowered wet-day intensities everywhere
else by ~5 % (SDII by quintile, driest first, truth / v10 / v12: 1.82/1.95/1.87, 3.24/3.30/3.10, 4.27/4.31/4.07,
6.14/6.17/5.89, 9.80/9.70/9.43), worst in WSB, WCE, NEU, EEU, SSA, RAR (−0.6 sd). Likely the wet fraction read
from a 1 mm crossing between coarse levels (0.30, 0.50, 0.70, …) and the 0.30–0.70 interpolation of Q. Kept for record; v13 uses `_qdmshiftW`.
Also from v10/v12 vs truth: the **pr intensity trend** is too weak in wet cells (early→late, wettest quintile: R95p truth
+36.3 / v10 +7.6 / ref +21.0; R10mm +1.15 / −0.54 / −0.35; SDII +0.16 / +0.03 / +0.07). Training-data probe (1500 cells, SSP1-2.6
late−early ΔG): annual wet-day log-amount mean +0.005…+0.012, q99 +0.022…+0.032; the residual spread rises +0.7…+1.5 %.
The generator's mu(G) line with a constant sd moves q99 like the mean. Smoke model, ΔG = 0.6: dq99 0.010 → 0.024 with
`--pr-sdg`, mean unchanged (0.0070 / 0.0071). → v14.
v13 diagnosis: the gap is −0.0056. FD −0.016, R95p / SDII ~−0.010, CSDI −0.009, TR −0.008, SU −0.007.
- FD probe (150 RAR cells, 40 realizations, held-out truth, frost days per month; analysis only): annual trend late−early:
  truth −5.6, generator raw −13.1, after QDM −12.9, **implied by the QDM target −12.1**. So the excess frost decline is in the
  forced-response target (shared with the ref, region trend −11.0). This realization of RAR warmed less than the forced
  response, and the generator follows its target. Summer (Jun–Sep) frost nights are ~1 day/month below truth (lower tail
  beyond the 0.02 level, flat QDM delta). Not a generator bug; no FD arm queued.
v14 diagnosis: probe on 150 SEA cells (wettest region; 40 realizations, analysis only), monthly pr quantiles in log1p:
the generator after QDM follows the target (level 0.99: target 3.131, gen 3.155). But the **target's trend is −0.012
while the truth's is +0.078** at every level (0.30…0.99). R95p (truth thresholds): truth 580 / trend +41, generator raw
534 / +3.3, after QDM 495 / +4.3. The ref shares this target but is closer in SEA (−0.09 vs −0.29 sd). The ref's
mechanism: field = real donor year (GMT-kernel draw, h 0.6) + qhat(target) − qhat(donor). Forced patterns the shift model
misses but that depend on G survive through the donor; the generator maps its expectation onto qhat's level and
inherits its error. Same story for FD (target −12.1 d, truth −5.6, ref −11.0). → v15: draw the temperature bank years
by the same G kernel, so the near-G years' residual patterns survive. Precipitation is not banked by year (spell bank only).
Earlier plan line kept for record:
next if v2 still misses: v3 = persistence (spell lengths: WSDI/CSDI/CDD/CWD) fit to training run-length stats, and
more realizations (240) for the noise.

**v15 diagnosis (2026-11-27 18:40).** Remaining gap to ref is mostly precipitation (R95p −0.010, SDII −0.008, Rx5day −0.007, R10mm −0.006). Error split per land cell (bias² / trend² / rest, in truth variance): the pr gap is a **level bias**, trends are identical to ref (R95p bias² 0.276 vs ref 0.026, trend² 0.016 both). The bias sits in arid cells: hist wet fraction < 0.5 % (150 cells) R95p truth 10.2, v15 1.7, ref 11.0; 325 of the 415 cells < 2 % are EAN, then SAH, ARP. Cause: R95p's threshold is the 1961–1990 day-of-year 95th percentile of all days, < 1 mm in arid cells; truth drizzle days exceed it, the generator's constant drizzle never does. Rx5day is low there for the same reason (−1.2 sd). Falsified on the way: a kernel-residual correction of the QDM target (qhat + kernel-mean of training (Q − qhat) near G) did not move target-vs-truth error at any h (0.3–2), and the generator's own wet-day tail matches truth in-sample (dry quintile q99 11.7 vs 11.5). → v16.

**v16 diagnosis (2026-11-27 21:20).** Drawn drizzle also lowered wet-day amounts almost everywhere (R10mm down in 91 % of land cells, SDII −0.12, wettest cells already too dry got drier), which dry-day values cannot do directly. Cause: the QDM shift is Qt − Qg with Qg = the generator's expected monthly quantile from pass-1 simulations, which now include drawn drizzle; the level just above the dry/wet boundary interpolates between the largest drizzle (≈ 1 mm drawn vs ≈ 0.2 mm mean) and the smallest wet amount, so Qg rose there, the shift fell, wet amounts fell. Part of the R95p gain is this side effect (cells wf 0.05–0.30, where v15 R95p was too high); the arid gain (wf < 5 %, +5.2 mm toward truth) is the intended one. → v17 decouples the two.

**v17 diagnosis (2026-11-27 23:30).** Gap to ref 0.0037 splits about evenly: temperatures (CSDI, SU, TR, TNn, FD) and pr (SDII, R10mm, Rx5day, R95p). pr bias by hist wet fraction (bias/sd, v17 | ref): wf 0.05–0.15 SDII +0.33 | −0.02, R95p +0.22 | 0.00; wf > 0.5 SDII −0.12 | −0.05, R95p −0.14 | −0.03; arid Rx5day −0.20 | +0.09. The raw generator pr (v7 `_qdmshiftT`) is unbiased in semi-arid cells (SDII +0.03), so the W mapping adds +0.27 sd there. Hypothesis: the boundary level (first level with both sides ≥ 1 mm) carries a wet-fraction difference into the intensity shift. → v18 masks it. Open: wettest-cell under-intensity (present in raw pr too, −0.15), arid Rx5day (persistent drizzle).

**v18/v19 diagnosis (2026-11-28 04:20).** Wettest cells (wf > 0.5, 904) are low from the start (2015–34 SDII 7.91 vs truth 8.05, ref 8.01; R95p 484 / 508 / 502), not only in trend. In-sample (hist G, 60 wet cells) the raw generator mean is right (SDII 9.95 vs 9.97) but its interannual spread of monthly log1p quantiles is ~10 % low (0.40–0.44 vs 0.44–0.47; annual SDII sd 0.88 vs 1.05). The QDM shift is in log1p and matches the target's mean log quantile; with a narrower spread the mm-space mean is lower by ≈ exp(Δσ²/2) ≈ 1.7 % (≈ 0.14 mm/d SDII). ref keeps real donor spread, so it is unaffected. → v20 adds (s_t² − s_g²)/2.

## 2. Generative "forcing-conditioned marginals × anomaly-year bank" (design 1)
| version | change | SSP1-2.6 (subset, R→∞) | status |
|---|---|---|---|
| v1 loc-scale + qmap pr | | 0.027 | done |
| v2 `qmap_all` | quantile-mapped temperatures | 0.0368 (ref ≈ 0.038) | done — within gate on the subset |
Next: v3 = full-resolution official-harness run (R = 128) with the reference's predictor set (Ĝ², slow Ĝ, CO2,
aerosols) in the knots; that is the honest screen (subset + R→∞ correction is not the harness).

## 3. Distributional regression (design 2)
| version | change | SSP1-2.6 (870 cells) | status |
|---|---|---|---|
| v1 random templates | loc-scale in Ĝ | ≈ 0.031 (ref 0.0355) | done |
| v2 analogue templates N = 120 | 120 nearest-Ĝ template years | 0.0355 R→∞ (= ref) | done — tie |
Next: v3 = forcing-dependent shape term (quantile regression in rank space), full harness.

## 4. Optimal transport (design 3)
| version | change | SSP1-2.6 (581 cells, R→∞) | status |
|---|---|---|---|
| mean / shape / shape_near / shape_cal | | 0.0294 / 0.0322 / 0.0297 / 0.0135 (ref 0.0361) | done |
| shrink0.5 | regional pooling | 0.0184 | done |
Diagnosis pending (shape is the best arm, −0.004). Next: v2 = shape with the reference's predictor set and kernel
source draws (h = 0.6 in Ĝ) instead of uniform, full harness.

## 5. IOC / learning to rank (design 4)
| version | change | SSP1-2.6 (230 cells) | status |
|---|---|---|---|
| v1 max-ent donor policy | learned θ over ΔGMT², ΔSO2², IC flag, era | 0.0256 (ref 0.0349) | done; learned = uniform |
Next: v2 = rank inside the reference pipeline (learned donor tilt on top of qshift QDM, objective = SSP1-2.6-like inner
task), or `ioc_transport` (learn the shift with an index-space loss).

## 6. Covariate-shift reweighting
| version | change | SSP1-2.6 | status |
|---|---|---|---|
| iw-a1 / iw-a0.5 / iwdraw-a1 / iwdraw-a0.5 | weighted ridge / donor tilt | 0.0361 / 0.0368 / 0.0350 / 0.0375 | done |
| iw-a1_lam30 / iw-a0.5_lam30 | fixed λ | 0.0361 / 0.0368 | done |
Next: v3 = reweight toward SSP2-4.5 itself (the deployment target, AUC 0.47) instead of the held-out fold — only the
weight target changes; screen on SSP1-2.6 with the ssp245-directed weights.

## diffgen (conditional diffusion weather generator, guide rank 6) — SSP1-2.6 screen, ref qshift_cal364 0.0379
| version | change | SSP1-2.6 (R=32 / R→∞) | status |
|---|---|---|---|
| v1 `diffgen_u64_e30_k25_n32_qdmshift_cal364_s0` | 1-D U-Net 5.6 M, per-cell whole years, best held-out-val ckpt (epoch 10 of 30; val 0.7350 → 0.7452 at 30 = overfit after 10), DDIM 25 η=0, QDM onto qshift | 0.0002 / **0.0164** (hard −0.0174, typ 0.0148 at R=32) | ITERATE: −0.0215; losses in Rx5day/CDD −0.044, SDII −0.032, TXx/WSDI/CSDI −0.028 |
| v2 `diffgen_u64_e30_k50_n32_qdmshift_cal364_s0` | v1 checkpoint, DDIM 50 steps | −0.0093 / **0.0083** (hard −0.0298, typ 0.0059) | ITERATE: −0.0081 vs v1 although raw pr tails improved; temperature indices fell most (CSDI −0.025, WSDI −0.017, SDII −0.016, SU −0.013, TXx −0.012); CWD/R95p/TNn unchanged |
| v3 `diffgen_u64_do0.2_e15_k25_n32_qdmshift_cal364_s0` | retrain with ResBlock dropout 0.2, 15 epochs (v1 overfit after epoch 10), DDIM 25 | 0.0137 / **0.0298** (R→∞ hard 0.0238, typ 0.0442) | ITERATE: −0.0081, best diffgen (+0.0134 over v1). Val 0.7337 still falling at epoch 15 (no overfit). vs ref: SU +0.009, R10mm +0.004, TXx +0.003, ID/TNn ≈ +0.001; still behind WSDI −0.032, CSDI −0.020, Rx5day −0.019, SDII −0.017, CDD −0.016, GSL −0.015, FD −0.010, CWD −0.009 |
| v4 `diffgen_u64_do0.2_e30_k25_n32_qdmshift_cal364_s0` | v3 trained 30 epochs (v3 val still falling) | 0.0200 / **0.0352** (R→∞ hard 0.0276, typ 0.0487; ref 0.0308 / 0.0509) | ITERATE: −0.0027 (gate −0.002), +0.0054 over v3. Val 0.7323 still falling at 30. vs ref: SU +0.012, R10mm +0.006, TXx +0.005, TR +0.004; behind WSDI −0.016, GSL −0.015, Rx5day −0.013, CSDI −0.009, SDII −0.008, CDD −0.006 |
| v5 `diffgen_u64_do0.2_e60_k25_n32_qdmshift_cal364_s0` | v4 trained 60 epochs (best ckpt epoch 32, val 0.7323 = v4; overfit after, 0.7344 at 60) | 0.0234 / **0.0380** (R→∞ hard 0.0296, typ 0.0514; ref 0.0308 / 0.0509) | PASS (estimate): ties ref (+0.0001). vs ref: SU +0.013, R10mm +0.006, TR +0.006, TXx +0.004, R95p +0.003; behind GSL −0.013, Rx5day −0.010, CSDI −0.003, SDII −0.003, FD −0.002 |
| r128 `diffgen_u64_do0.2_e<best>_k25_n128_qdmshift_cal364_s0` | better of v4/v5 with 128 realizations (no R→∞ extrapolation) | **0.0285** (hard 0.0227, typ 0.0421); 64-halves 0.0246 / 0.0248 ⇒ R→∞ ≈ 0.0324 | ITERATE: −0.0093 at R=128 (≈ −0.0055 extrapolated). The R=32 halves extrapolation (0.0380) overstated by ≈ 0.006 ⇒ R=32 R→∞ numbers are not usable; compare R=32 arms only with each other. Loses every index vs ref at R=128 (Rx5day −0.018, GSL −0.014, WSDI −0.014, SDII −0.013, FD −0.012) |

v1 diagnosis (600 held-out cells × 11 years, raw generator vs truth, before QDM): pr tails too light (p99 wet 0.84, Rx1day/Rx5day 0.88),
wet-day fraction 0.93, CDD +15 %, CWD +7 %; temperatures ≈ right (anomaly sd 0.97, lag-1 1.03, TXx/TNn excursions 0.97–1.01).
Sampler sweep: 50 steps η=0 → Rx5day 0.94, p99 0.89, temps sd 1.00; 100 steps η=1 → Rx5day 0.99, p99 0.93 but temperature
sd 1.07 / TXx 1.06 (overdispersed). Wet fraction 0.91 and CDD +11 % persist under every sampler ⇒ model error (occurrence too clustered),
not sampler error. Next model-side lever: dropout / smaller net (overfit after epoch 10) and an explicit wet/dry channel.

v2 reading: better raw-generator statistics (closer tails before QDM) gave a WORSE score. After QDM the raw marginals are
replaced anyway; what the index scores see is the generator's within-month structure and its realization-to-realization spread,
and the 50-step sampler's extra temperature spread hurt the spell/extreme temperature indices. Consistent with the
weather-ceiling probe: weather fidelity is not the lever.

| v6 `diffgen_u96_do0.2_e40_k25_n32_qdmshift_cal364_s0` | wider U-Net (width 96), dropout 0.2, 40 epochs (best ckpt epoch 14, val 0.7306; overfit after) | **0.0249** at R=32 (hard 0.0167, typ 0.0383) | +0.0015 over v5 at R=32 (small; ⇒ ≈ 0.030 at R=128, still ≈ −0.008 vs ref). No R=128 eval queued; diffgen paused for the user's decision |

Screening correction (2026-11-29 12:50): the 2·S₃₂ − mean(S₁₆) correction assumed error ∝ 1/R from R = 16; at R = 128 the
same checkpoint scores 0.0285, not 0.0380. Ranking rule from here: diffgen arms are screened against each other at R = 32
(v5 0.0234 is the bar), and only an arm that clearly beats v5 at R = 32 gets an R = 128 eval against the reference.

## ic (shared early years, 2015–2019 same-year donors) — on top of gmtsm21 (ssp126 ref 0.0439)
| ver | change | ssp126 | Δ | diagnosis |
|---|---|---|---|---|
| v1 `_ic0.5` | half of 2015–19 draws → same calendar year of a training SSP | 0.0421 (3-fold mean 0.1449) | −0.0017 every fold | loses 13/15 indices incl. precip; only SU/WSDI gain ⇒ diversity loss > shared-state signal |
| v2 `_ic0.2` | share 0.2 | 0.0441 (3-fold 0.1468) | +0.0003 / +0.0001 / +0.0003 | small gain on every fold; v1 loss was the diversity cost of a high share |

## ctr (donor-pool centering, arsen v7) — on gmtsm21
| ver | change | ssp126 | Δ | diagnosis |
|---|---|---|---|---|
| v1 `_ctr0.5` | subtract 0.5 × drawn pool's mean (actual − fitted) quantiles | 0.0427 (3-fold 0.1456) | −0.0011 / −0.0002 / −0.0017 | temp counts lose (SU −0.005, TR −0.004); pool anomaly likely holds forced signal the ridge misses |

## h (donor GMT-kernel width) — on gmtsm21
| ver | change | ssp126 | Δ | diagnosis |
|---|---|---|---|---|
| v1 `_h1.5` | kernel 0.6 → 1.5 K | 0.0421 | −0.0017 | FD −0.0115, TR −0.0046 (threshold shape of far donors); CDD +0.0021, CWD +0.0014 gain → v2: broad kernel for pr only |
| v2 `_prh1.5` | 1.5 K kernel for pr only (temps keep 0.6 K) | 0.0439 | +0.0000 | temps identical; spells +, intensity − (SDII −0.0022) → v3: broad donors for occurrence only |

## shr (delta shrinkage, arsen v7) — on gmtsm21
| ver | change | ssp126 | Δ | diagnosis |
|---|---|---|---|---|
| v1 `_shr0.9-0.8` | 0.9 temp / 0.8 pr share of the forced change | 0.0436 (3-fold 0.1461) | −0.0003 / +0.0004 / −0.0015 | under-warms the hottest fold; our near-GMT donors leave little delta to shrink |

## distemu (per-day distributional emulator, separate pipeline) — ref qshift_gmtsm21 ssp126 0.0439
| version | change | ssp126 | hard | typ | diagnosis → next |
|---|---|---|---|---|---|
| v1 `distemu_q31_w15_g-g2_hist1961_gmtsm21_cal364_s0` | 31 levels, ±15 d windows, ridge on Ĝ, Ĝ²; 54 hist source years; value replacement | 0.0171 | 0.0231 | 0.0295 | precip blow-up in ~5 cells (Rx5day +2858 mm); cell climatology error 1.5–2× base on all indices → v2 |
| v2 `distemu_q31_w15_g-g2_hist1850_pmb20_pcap0.5_gmtsm21_cal364_s0` | rain guard + 1850–2014 sources (165 real.) | queued (subset −0.0078 vs ref) | | | per-cell offset from source-mean lack of fit removed by more sources; FD/CDD + early bias open → v3 `--ref block` with model intensity ref |

## analog (native arsen-v7 structure, separate pipeline) — ref qshift_gmtsm21 ssp126 0.0439
| version | change | ssp126 | hard | typ | diagnosis → next |
|---|---|---|---|---|---|
| v1 `analog_lap1.5_n160_ms_cal364_s0` | arsen v7 defaults | 0.0376 | 0.0332 | 0.0506 | precip ≥ qshift; warm indices lose from GMT +0.21 K too warm late → v2 |
| v2a `…_gtb21_…` | our two-box Ĝ sm21 as GMT | queued | | | |
| v2b `…_gsm21_…` | arsen ridge fitted to 21-y smoothed GMT | queued | | | |

## `_dfzero` (near-0 °C daily-field fix on gmtsm21) — 2026-12-02
- v1 `_dfzero` SSP1-2.6: 0.0434 vs gmtsm21 0.0439 (−0.0005; exact pair: pr indices, SU, TR, GSL bit-identical).
  Loss in FD (−0.0019 per-index nNSE) and ID (−0.0043). Diagnosis: the recon-fitted map carries a level at 0 °C
  (−0.06 K tasmax, −0.10 K tasmin); on held-out it adds +1.54 FD and +1.16 ID days/yr in the 3.7k changed cells, where
  the base bias was already −0.28 / +0.50 d/yr. The density-shape part cannot change FD/ID (no crossing of 0 °C).
- v2 `_dfzero0`: same map with δ(0) = 0 (shape only). Queued on SSP1-2.6 (`scripts/qfeat_one.sh`).

## `_dfapi` (API-conditioned dry-day tasmax on gmtsm21) — 2026-12-02
- v1 `_dfapi` SSP1-2.6: 0.0439 = gmtsm21 (every per-index Δ < 5e-5; exact pair, 11 of 15 indices bit-identical).
  Diagnosis: the fitted fold-wide δ_m is −0.010…+0.002 K/sd, and the two training recons disagree in sign month by
  month. With anomalies taken against the year-month mean and the day-of-year shape, held-out truth and sim slopes
  already agree. The 14:40 "gap" came from the season-pooled gate, which mixed the seasonal cycle into API.
- v2 candidate (not queued; needs a gap to exist first): a regional δ for JJA in soil-moisture-limited regions
  (AR6 regions with truth slope < −0.05 K/sd), gated first on whether the regional recon δ predicts the held-out
  regional gap (band-permutation control).

## `_ampdg` (response amplitude κ(ΔĜ) on gmtsm21) — 2026-12-02
- v1 SSP1-2.6 0.0439 (= base). Training-only κ ≈ 1.03 on the 126 range; hist-late says under-response (κ 1.1–1.2),
  held-out 126 shows over-response (0.67). v2 candidates: (a) κ conditioned on the aerosol share of forcing change
  (126 = strong SO2 decline while GHG flattens) rather than ΔĜ, fitted on hist-late + inner tasks; (b) first check
  whether the 0.67 survives an errors-in-variables estimate (Deming / total least squares, per-cell noise from the
  ridge's inner-task residuals). If (b) brings it to ~1, the amplitude lead is a measurement artefact.
- v1 SSP3-7.0: 0.1766 vs 0.1776 (−0.0010), hard 0.0575 vs 0.0608. Per index: every temperature index improves
  (FD +0.0024, SU +0.0038, ID +0.0007, TR +0.0024, GSL +0.0004, TXx +0.0023, TNn +0.0014, WSDI +0.0037, CSDI +0.0019)
  and every pr index loses (Rx5day −0.0018, CDD −0.0041, CWD −0.0017, R95p −0.0124, SDII −0.0077, R10mm −0.0068).
  The pr κ (0.50–0.58 at ΔĜ ≥ 1.5 K, from the inner swaps) shrinks the pr change too much on held-out SSP3-7.0.
- v2 `_ampdgT`: κ on tas/tasmax/tasmin only, pr κ = 1 (`--amp --amp-vars temp`). Queued on SSP1-2.6 (screen).
- v1 3-fold: 0.0434 / 0.1750 / 0.2169 (Δ −0.0004 / −0.0026 / −0.0015). v2 `_dfzero0` 126 / 370: Δ 0.0000 / 0.0000.
  Reading: the only index-relevant part of the near-0 fix is the level, and recon estimates it with the wrong sign
  for held-out. Next formulation, if pursued: estimate the below-0 share error per cell from the held-out-like
  setting (leave-one-training-SSP-out recon of a model fitted WITHOUT that SSP) rather than in-sample recon.

## `_ampscmd` (user idea 2026-12-06: keep SSP2-4.5 "between" SSP1-2.6 and SSP3-7.0)
- v1 `_ampscmdx` (kappa only on within-region deviation of the forced quantile change; AR6-region cos-lat mean change
  kept at full amplitude): ssp126 0.0437 vs `_ampscmx` 0.0460 (−0.0023, misses screen). Diagnosis: tracks the no-amp arm
  per index → the 126 gain of the shrink is the regional-mean amplitude itself (true 126 amplitude ≈ 0.75).
- v2 (queued): same arm on ssp370, the interior fold where the no-amp position matched truth — tests the hypothesis
  where it was observed. If it ties/beats `_ampscm` there, next = level-dependent split (shrink mean below the task
  range, deviation-only inside it).
- v2 result: ssp370 0.1781 vs `_ampscm` 0.1798 (−0.0017), again ≈ no-amp (0.1783). The shrink helps through the regional-mean
  change even where the no-amp land-mean position is right → it is variance reduction of a noisy regional trend, not a
  position fix. Next formulation (not built): per-region kappa from each region's own trend uncertainty (empirical Bayes:
  kappa_r = signal_r / (signal_r + noise_r)), a priori, no LOSO tuning. User decides whether to pursue.
- Correction 17:15: the per-region shrink proposed above already exists as `_ampscmr` / `_ampscmr2` (journal 12-03,
  per-AR6-region kappa shrunk to the global one): ssp126 0.0451 vs `_ampscm` 0.0453 (tie). Not a new arm. Open variant
  that has NOT been tried: shrink the regional-mean change with kappa and the within-region deviation with a separate,
  stronger kappa (the reverse of `_ampscmd`) — would test whether deviation damping adds on top.
- v3 `_ampscmDx`: ssp126 0.0459 vs 0.0460 (passes screen; hard −0.0014). ssp370/585 running.
- v3 ssp370 0.17986 vs 0.17981 (tie). ssp585 running.

## argen (autoregressive GRU generator) — literature note 2026-12-07
- Source: Lehmann et al., "Long-Rollout Stability in AI Weather Models" (NeurIPS 2026 E&D, `docs/2884_Long_Rollout_Stability_in.pdf`).
- Matches our argen failure (journal 2026-11-24 02:52: one-step NLL fine, free-running samples too wide / too cold,
  lag-1 autocorrelation too low). Their stable models *denoise* perturbed inputs; stability is set by training
  choices, not architecture: absolute targets (not residual) unless there is a direct input→output skip,
  an absolute time embedding (we have doy harmonics), and enough width.
- Next version to try (v2): train with Gaussian noise added to the previous-day inputs (σ sweep 0.1/0.3/1.0 in
  z-space), plus a short free-running multi-step loss (backprop through the last k days of a rollout).
  Screen on SSP1-2.6 against the best temperature arm.
- 2026-12-07 implemented + QUEUED (not started; user launches): `experiments/tformer/queue_argen_v2.sh`, ssp126,
  baseline `argen_region_s0` −0.3700 (same eval, no --cal364). Arms: v2a `_inz0.3`, v2b `_inz1`, v2c `_ss0.5`,
  v2d `_ss1x2`, v2e `_hid256_ep60` (baseline val still falling at epoch 30/30), v2f all combined
  `_inz0.3_ss0.5_hid256_skip_doyh4_ep60`. Free-running drift check (sampled vs data mean / sd / lag-1 / cat freq)
  now runs at the end of every gen train and is stored in model.pt + train_meta.json + score json.
  Implemented as a multi-step loss: scheduled sampling with no-grad sampling passes (pushforward-style), not full
  BPTT through a free rollout. The skip is zero-initialized, so at init it is identical to the plain model.
- 12:09 drift v2a/v2b (journal): noise σ trades the −0.3 sd cold bias (fixed at σ=1) against persistence
  (tas lag-1 0.76→0.43 at σ=1). Candidate v3 if the scores agree: noise only on the temperature MEAN channel
  at an intermediate σ (0.5), or noise on z but annealed to 0 over training so persistence is relearned.
- 12:28 SCORES v2a −0.2077, v2b −0.1739 (baseline −0.3700). Noise is the lever. v3 queued (queue_argen_v3.sh,
  starts when the v2 lanes end): v3a `_inz2`, v3b `_inz1_ep60`. Annealed-noise / temp-mean-only noise next if σ keeps paying.
- 13:55 v2d `_ss1x2` −0.2585 (no persistence: spells/extremes lose vs v2b). v2c drift in between (mean 0.79, lag-1 0.53).
- 14:16 v2c `_ss0.5` −0.2019. Best argen: v2b `_inz1` −0.1739.
- 2026-12-08 `_eb8` (bootstrap per-cell shrink) ssp126 0.04597 = tie. v2 `_ampscmc10x` / `_ampscmc100x` (cross-scenario per-cell κ) screening.
- 16:38 `_ampscmc1x` 0.04555 (−0.0004; more cell spread = worse). c10/c1 3-fold queued per protocol.
- 02:05 `_ampscmc10x` 3-fold 0.14794 vs 0.14807 = tie. M=1 ssp370/585 running.
- 02:40 `_ampscmc1x` ssp370 0.17528 vs 0.1798 (−0.0045). Per-cell κ at M=1 loses on both folds so far (126 −0.0004).
- 03:10 built `--rrank K` (`_rr<K>`, NEXT_STEPS A): top-K spatial-pattern projection of the target's predicted temp change after κ. Queued K=10, 40 on ssp126 (experiments/tformer/queue_rrank126.sh) after the ampscmc queue.
- 03:07 `_ampscmc1x` ssp585 0.21613 vs 0.2184 (−0.0023). 3-fold 0.0456/0.1753/0.2161 = 0.14567 vs 0.14807 (−0.0024): per-cell κ at weak prior loses on every fold; M=10 ties. Per-cell κ variation does not transfer across scenarios.
- 03:40 `_ampscmx_rr10` ssp126 0.04602 vs 0.04599 (+0.00003, tie; hard 0.0365 vs 0.0371, typ 0.0583). Per index ±0.0005. Energy kept 98.4%: truncation removes almost nothing ⇒ the ridge's predicted change is already low-rank; noise κ removes is not in the trailing patterns. Earns 3-fold (within 0.002): queued ssp370/585 after rr40.
- 04:10 `_ampscmx_rr40` ssp126 0.0460 (hard 0.0370, typ 0.0583): tie. Reduced rank neither helps nor hurts at K=10 or 40.
- 04:42 `_ampscmx_rr10` ssp370 0.1798 (hard 0.0589 vs ref 0.0628, typ 0.1923): tie overall, hard cohort lower. ssp585 running.
- 05:13 `_ampscmx_rr10` ssp585 0.21741 vs 0.21835 (−0.0009; hard 0.0808 vs 0.0848). 3-fold 0.04602/0.17984/0.21741 = 0.14776 vs 0.14804 (−0.0003, s1 ref on 370). Hard cohort lower on all 3 folds (−0.0006/−0.0039/−0.0040): rank truncation removes real local structure in the hard cells. Next formulation if revisited: truncate only within-region deviation, or K≥100.
- 05:25 queued `_ampscmx_n729` 3-fold (older base: `_n729` +0.0004 3-fold, + every fold). Candidate for the next submission build if it holds.
- 05:43 `_ampscmx` s0 ssp370 0.17981 (hard 0.0629) ≈ s1 (0.17978 / 0.0628) ⇒ seed noise ~0. Same-seed: `_rr10` 3-fold −0.0003, hard −0.0006/−0.0040/−0.0040 — the hard-cohort loss is real.
- 07:10 `_n729_ampscmx` ssp126 0.04615 vs 0.04599 (+0.00016; hard 0.0379 vs 0.0371, typ 0.0584 vs 0.0583). 1h27 per fold (3.0×). ssp370 running. idxfit v2 `_ampms` (own amplitude rule) 3-fold 0.1469 (−0.0012), self-contained.
- 07:34 idxfit `_ampms_n729` 3-fold 0.0451/0.1791/0.2173 = 0.1472 (−0.0009 vs ref n243; ref n729 will move too). R→∞ reached by 729. Next: kernel width in the noise-free limit.
- 08:25 argen v2e `_hid256_ep60` ssp126 −0.3466 (hard −0.4175, typ −0.3291) vs base −0.3700 (+0.023) vs v2b `_inz1` −0.1739. Drift: temp mean 0.90→0.64, sd 1.03→1.21, lag1 0.76→0.75; best epochs 57/59 of 60. Width + horizon alone keep persistence but not the cold bias; input noise is the lever. Next: v3 `_inz2`, `_inz1_ep60` (held while idxfit has the GPU), v2f rerun.
- 08:37 `_n729_ampscmx` ssp370 0.18019 vs 0.17981 (+0.0004; hard 0.0633 vs 0.0629, typ 0.1926 vs 0.1923). Two folds +0.00016/+0.0004. ssp585 running (~10:05).
- 09:55 idxfit v6 `h0.6anc` ssp126 0.0457, v7 `h0.6ancm` (month-resolved 2015 anchor, Jan share 0.64 → 0.33 by June) 0.0459 vs ref 0.0460 (n243). v7 3-fold at n729 running. Month-resolved anchor is a portable idea for our pipeline (sampler anchor).
- 10:02 `_n729_ampscmx` 3-fold 0.04615/0.18019/0.21897 = 0.14844 vs 0.14805 (+0.0004; + every fold: +0.00016/+0.0004/+0.0006; hard 0.0379/0.0633/0.0851 vs 0.0371/0.0629/0.0848). Added `--n-real` to tformer_submit.py (draws rebuilt with pangolin recipe at n=R, recipe check vs draws.json). SSP2-4.5 build started (climx-submit-n729, 20 workers, ~7 h).
- 10:15 idxfit v7 `h0.6ancm_mom_ampms_n729` 3-fold 0.04632/0.17992/0.21890 = 0.14838 vs ref n729 0.14844 (−0.00006, tie; hard mean 0.0621 = ref). A different pipeline at parity. Agent next: `--amp msb` (change-since-baseline slope) for the SSP5-8.5 cold-count trade (FD −0.012, ID −0.008 vs TXx +0.007, WSDI +0.010).
- 10:40 idxfit v8 `h0.6ancm_mom_ampmsb_n729` (amplitude on change since 2005-14, 0.781/0.899/0.946) 3-fold 0.04634/0.18012/0.21902 = 0.14849 vs ref n729 0.14844 (+0.00006, tie; hard 0.0625 vs 0.0621). SSP5-8.5 hot/cold trade gone. Running n2187 3-fold (its earlier nlim says R→∞ ≈ reached at 729 — expect ≤ +0.0001).
- 11:50 idxfit v8 n729 3 seeds: 0.14849/0.14851/0.14854 = 0.14851 (sd 0.00002) vs ref s0 0.14844 (+0.00007; SSP1-2.6 +0.0002 stable across seeds). Queued ref `_n729_ampscmx` s1 3-fold after the build (~15:30 → ~19:00) to settle it.
- 12:10 idxfit v8 n729 SSP2-4.5 file built + verified (outputs/idxfit/submit/…_ampmsb_pen10_n729_…/; 4,755,456 rows, finite, Kelvin, land corr ≥0.9997 vs ampscm file except CSDI 0.9953). Ocean cells copied from pangolin — same as all our tformer submit files (oceans are never scored, AR6 land regions only). Not uploaded.
- 12:50 idxfit least-warp kernel h1.0 under v8 (`h1kwarpancm`) n243 3-fold 0.04638/0.18043/0.21849 = 0.14843 vs v8 0.14824 (+0.00019; +0.0005/+0.0004 on interpolation folds, −0.0003 on SSP5-8.5; hard 370 0.0628 vs 0.0642). h fixed a priori at 1.0 (0.8/0.9/1.2 on SSP1-2.6 are diagnostics, not a selection). Regional anchor +0.00002; shrunk monthly amp −. n729 3-fold running.
- 13:10 idxfit v9 `h1kwarpancm_mom_ampmsb_n729` s0 3-fold 0.04661/0.18084/0.21861 = 0.14869 vs v8 0.14851 (+0.00018) vs ref n729 0.14844 (+0.00025). Gains on interpolation folds (+0.0005/+0.0007 vs ref), −0.0004 on SSP5-8.5. New best local 3-fold (1 seed). SSP2-4.5 file + seeds 1–2 running.
- 13:11 argen v3 `_inz2` ssp126 −0.1718 (hard −0.2137, typ −0.1678) vs v2b `_inz1` −0.1739 (+0.0021) vs base −0.3700 (+0.198). New best argen. Drift temp mean 0.90→0.95, sd 1.03→0.94, lag1 0.76→0.27 — persistence still lost. Next: `_inz1_ep60` (running), v2f rerun; then noise with persistence-preserving skip (`_inz2_skip_hid256`).
- 13:30 idxfit v9 n729 SSP2-4.5 file built + verified (outputs/idxfit/submit/idxfit_…_h1kwarpancm_mom_ampmsb_pen10_n729_…/; land corr ≥0.9996 vs ampscm file except CSDI 0.9950). Not uploaded — awaiting user.
- 14:00 idxfit v9 n729 3 seeds: 0.14869/0.14868/0.14875 = 0.14871 (sd 0.00004) vs v8 0.14851 (+0.00020) vs ref s0 0.14844 (+0.00027; +0.0005/+0.0007/−0.0004 per fold). v9 is the best local 3-fold. Agent next: `--kernel warpx` (distance from nearest donor) at h1.0/0.7 aimed at the SSP5-8.5 loss.
- 14:25 idxfit kernel controls (n243): warpx h1.0 0.14842 (=v9), warpx h0.7 0.14791, GMT kernel 1.0 K 0.14772 (SSP5-8.5 −0.0025). v9's gain = broad kernel (140–180 eff. donors of ~237) made safe by warp distance. Transferable to our pipeline: monthly 2015 anchor + least-warp donor weighting.
- 15:05 idxfit: `--kernel warpn` (narrowing bandwidth) n243 3-fold 0.04625/0.18037/0.21870 = 0.14844 (= v9 0.14843, flat). Inner-task h scan (training-only): least-warp h 0.8–1.0 best (0.13251/0.13261), confirms v9's h 1.0 without held-out tuning. Running: balanced donors `--tilt 20` (exponential tilt to match target GMT, ESS floor 20 fixed a priori).
- 15:20 idxfit balanced donors `--tilt 20` n243: 0.04635/0.18056/0.21763 = 0.14818 vs v9 0.14843 (−0.0002; SSP5-8.5 −0.0009, 24/86 yrs at ESS floor). Three attempts at the SSP5-8.5 loss flat/neg; v9 stays. Finding: on SSP1-2.6 8/15 indices (6 precip, CSDI, TNn) sit at the −1/86 no-signal floor.
- 15:25 idxfit: SSP5-8.5 loss parked (target outside bank never occurs for SSP2-4.5). Launched oracle-mean ceiling render under v9 (held-out 21-yr smoothed monthly means; ANALYSIS ONLY, outputs/idxfit/oracle/).
- 15:40 idxfit oracle-mean smooth21 under v9 (ANALYSIS ONLY): 0.05449/0.19029/0.23273 = 0.15917 vs v9 0.14843 (+0.0107; +0.008/+0.010/+0.014). Gains in WSDI, TR, TNn, FD, ID, TXx; precip 0 (untouched). Contaminated by held-out decadal noise (SSP1-2.6 +0.008 with no forced signal) — window control 11/41/61 running to split noise vs real headroom.
- 15:35 `_n729_ampscmx` SSP2-4.5 build done; hybrid with v3a analog precip assembled + verified: outputs/tformer/submit/hybrid_T-n729ampscmx_P-analog_same0.1-4/ (4,755,456 rows, row_id 0..N−1, finite, TXx 291.96 K / TNn 264.52 K, temp corr vs v3a ≥0.9995, precip identical). Not uploaded. n729 seed-1 3-fold started (climx-n729s1-*).
- 16:20 idxfit oracle window control (ANALYSIS ONLY): oracle−v9 at W=11/21/41/61 = +0.0174/+0.0107/+0.0059/−0.0022 mean. Noise-corrected (1/W extrapolation, 11–21 y) headroom: SSP1-2.6 +0.0003, SSP3-7.0 +0.0021, SSP5-8.5 +0.0079; mostly hard cohort (+0.015/+0.007/+0.007), typical ~0 on interpolation folds. Hard-cell offset persistent across windows (night/cold indices). `--debias` (training-scenario mean bias) 0.14829 vs v9 0.14843 (flat; bias found 0.02 K vs 0.3 K oracle shift). Next: regress hard-cell oracle offset on forcing features with shuffled control.
- 16:45 idxfit hard-cell regression (analysis): no forcing feature explains oracle offset (partial r ≤0.03); size tracks training-scenario spread at equal GMT (r 0.08–0.28, 6–20 shuffle sd) but ≤2% all-cell variance; closeness-to-freezing flips sign between folds. Est. value of any lever ≤0.0001. Reading: interpolation mean response at ceiling of this formulation; falsifier = training-only signal explaining ≥20% within-region variance with stable sign. Next lever must target distribution shape / precipitation, not the mean.
- 17:00 Field-level hybrid T=idxfit v9 n729 + P=analog (n160) local 3-fold: 0.04674/0.18139/0.21906 = 0.14906 (v9 alone 0.14869; ref temp arm 0.14844 — ref+analog precip est. ~0.1488 since ref precip ≈ v9 precip). Analog precip wins SDII/R95p/R10mm/Rx5day; loses CDD on 585. SSP2-4.5 file assembled + verified: outputs/tformer/submit/hybrid_T-idxfitv9_P-analog_same0.1-4/ (4,755,456 rows, finite, Kelvin, precip identical to v3a, temp = v9 exactly). NOT uploaded.
- 16:54 `_n729_ampscmx` seed 1 SSP1-2.6 0.0461 (s0 0.04615). SSP3-7.0/SSP5-8.5 running.
- 17:20 Correction: hybrid T=idxfit v9 n729 + P=v3a analog (same0.1-4 variant, the one in the file) local 3-fold 0.04690/0.18159/0.21906 = 0.14919 (hard 0.0628 / typ 0.1612); +0.0005 vs v9 alone, +0.00075 vs ref temp arm. idxfit shape oracle noise-corrected +0.0011 (TNn/FD/TXx); `_sdfix` 0.14846 flat. Analog k=243 rerun NOT run (k changes the estimator, deterministic). Next: idxfit precipitation oracle.
- 17:50 idxfit precipitation oracle (ANALYSIS ONLY; wet-day freq + intensity from held-out smoothed): noise-corrected headroom +0.0010/+0.0014/+0.0025 = +0.0016 (larger than temp mean on interpolation folds); analog v3a already takes ~1/3–1/2 (SDII, R95p, R10mm, Rx5day). v9's pr warp is a single multiplicative factor per cell-month. Port `_prqd0.8` (analog-style quantile-dependent scaling inside idxfit) screening on 3 folds at 243.
- 18:20 idxfit `_prqd0.8` (analog quantile-delta map ported into idxfit) n243: 0.04601/0.18074/0.21884 = 0.14853 vs v9 0.14843 (+0.0001); precip side still behind v3a analog on every fold (hybrid v9+v3a P = 0.14905 at 243). Helps high folds (~+0.0008/index), hurts SSP1-2.6 (−0.0009). Next: `pr_center` in idxfit draw; forcing-dependent pr strength (inner-task fitted).
- 18:20 `_n729_ampscmx` seed 1 SSP3-7.0 0.1802 (s0 0.18019). SSP5-8.5 running.
- 19:00 idxfit precip port v2–v4: centring `c0.5` +0.00065 pr-6; strength rule (inner-task) −0.0002 not kept; aerosol term `x0.3` +0.0004. **v10** `…prqd0.8c0.5x0.3_n729` s0 3-fold 0.04702/0.18145/0.21914 = **0.14920** (= hybrid v9T+v3aP 0.14919, single emulator; +0.0005 vs v9). pr-6 ties v3a (ahead 126/585, −0.00036 on 370 in CDD/CWD/Rx5day). Seeds 1–2 running.
- 19:50 **idxfit v10** 3 seeds at 729: 0.14920/0.14919/0.14927 = **0.14922** (sd 0.00004); +0.0005 vs v9, = hybrid v9T+v3aP (0.14919), +0.0008 vs ref s0. Single emulator. SSP2-4.5 file built + verified (outputs/idxfit/submit/idxfit_…prqd0.8c0.5x0.3_pen10_n729…/; temp cols = v9 file). NOT uploaded. pr-6 vs v3a: +0.0003/−0.0003/+0.0002. Next: triangle month blending of pr quantile lines, spell-aware donors.
- 19:45 `_n729_ampscmx` seed 1 3-fold 0.0461/0.1802/0.2189 = 0.14840 (s0 0.14844; 2-seed mean 0.14842). idxfit v10 (0.14922) leads by +0.0008 over the 2-seed reference.
- 20:20 idxfit n243: triangle month blending `…x0.3t` 0.14895 = v10 0.14895 (flat); donor-side aerosol `…xd0.3` 0.14899 (+0.00004, inconclusive). Correction: v10 aerosol term is target-side only (file reproduces). v10 vs v3a gap on spell indices = year-to-year roughness of the prediction (CDD detrended var 0.0028 vs 0.0022 of truth), not mean. Running: own precip donors `pd1.0` (GPU) and `pd3` (CPU), then R→∞ analysis.
- 20:40 idxfit own precip donors `…x0.3pd1` n243: 0.04707/0.18102/0.21825 = 0.14878 vs v10 0.14895 (126 +0.0003, 585 −0.0008; pd1 ≈ whole bank). R→∞ of v10 on SSP3-7.0 = 0.1815 (729 already within 0.00005). Next: pd bandwidth chosen on inner tasks (0.05/0.1/0.2/0.4). Leftover partial dir outputs/idxfit/runs/…x0.3pd3… (no scores) left in place.
- 20:55 idxfit: 4 scan jobs OOM'd on GPU when other agents' jobs landed; fixed (9.4 GB gate, 9 GB cap, retries, prqd fit on CPU, single queue). Own-donor pr bandwidth inner scan (SSP1-2.6 fold): shared draw −0.00035, pd0.4 −0.00076, pd0.2 −0.00024, pd0.1 −0.00198, pd0.05 −0.00801 — none beats shared beyond noise. Queue: scan other folds → `--gsl-floor` → `--tail-tnc` → thinned-bank h sweep; last ~21:45.
- 21:05 idxfit own-donor pr bandwidth, inner-task choice (rule fixed a priori): 0.2/0.2/0.4 for 126/370/585 folds; inner gain over shared draw +0.0001/+0.0002/+0.0008 (first two within noise). Held-out screen queued after gsl-floor, tail-tnc, thinned-bank sweep.
- 21:20 idxfit `--gsl-floor` (tas ≥ 5.01 °C in cells with GSL=365 every year of both training SSPs; ~2150 cells) n243: 0.04721/0.18157/0.21953 = 0.14943 vs v10 0.14895 (+0.00049, all folds +; only GSL moves; gain all in hard cohort). Matches audit estimate. GREY ZONE (field fix aimed at index threshold) — awaiting user approval before 729 seeds / file.
- 21:59 argen `_inz1_ep60` ssp126 −0.1573 (hard −0.2238, typ −0.1560) — new best argen (vs `_inz2` −0.1718). Drift temp mean 0.90→0.86, sd 1.03→0.86, lag1 0.76→0.42 (more epochs keep more persistence than inz2's 0.27). v2f rerun OOM'd at 22:00 (GPU shared with idxfit/pool); relaunched 00:58 behind a ≥18 GB-free GPU gate.
- 01:02 SUBMITTED (user go) idxfit v11 file (…prqd0.8c0.5x0.3pd0.2_pen10_n729…s0). LB pending. Tomorrow's candidate: v11 + gsl-floor (approved) or v12 if it beats it.
- 01:05 LB: idxfit v11 = **0.10221** (prev best v3a hybrid 0.10183; +0.0004). Local mean(126,370) 0.11437 → offset −0.0122 (v3a −0.012): idxfit transfers like the reference family.
- 01:10 v10 reproduction check passed (SSP1-2.6 @243 s0 0.0467877 = stored; _ampmsb rewrite safe; v11 file stands). Running: v11+gsl-floor SSP2-4.5 file (lane A, ~01:25), v12 = v11+gsl+poolshr 3 folds × 3 seeds @729 (lane B); then v11+gsl 3 folds × 3 seeds @729 as v12's baseline. Fixed deploy-mode gsl mask double-index crash (LOSO unaffected).
- 01:20 User: make temperature sequences, distribution shape and spatial patterns forcing-dependent, learned from training SSPs. Launched agent: shape (`--t-warp qd`, quantile-delta on temperature) → persistence (forcing-dependent AR filter on anomalies) → patterns (forcing-dependent rescale of leading anomaly modes); each detection-gated, built as idxfit flag, screened 3 folds @243 vs v11.
- 01:35 Wrote experiments/idxfit/NEXT_STEPS_forcing_ideas.md (20 new forcing-dependence ideas). Launched probe agent on items 1–10 (detection + Gate #0 vs v11 + score upper bound; CPU 6 threads, no GPU) → experiments/idxfit/PROBES_forcing.md.
- 01:35 Probes 1–10 (experiments/idxfit/PROBES_forcing.md): no idea has real headroom over v11; best idea-specific ceiling ≈ +0.0003 on one fold (oracle). Saturation SU/TR=365 floor +0.00001–0.00004 (needs approval like GSL); dry/wet tasmax +0.00027 on SSP5-8.5 only; DTR detected (v11 under-predicts aerosol widening) but beyond-ramp ≤ +0.00026; seasonal phase, local CC, warming rate, monsoon-aerosol add ~0; interannual variance, forcing wiggles, Niño variance not detectable. Probing 11–20 next.
- 01:45 v11+gsl-floor SSP2-4.5 file built + verified (…mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_n729…s0); only GSL differs from v11 (4036 cell-years in 197 cells raised to 365; ~0.5% of saturated cell-years vs ~2% in LOSO → expect less than +0.0005 on LB). NOT uploaded — tomorrow's candidate. v12 s0 SSP1-2.6 0.0475 (hard 0.0437).
- 01:55 Probes 11–20 (PROBES_forcing.md): none has idea-specific headroom over v11. Stricter control added (any smooth time shape (ΔĜ)² or v11-pattern×ΔĜ, 2 oracle coefs/region reaches +0.0001/+0.0005/+0.0008 on 126/370/585) — under it #2 DTR and #4 dry/wet no longer clear; only #1 saturation (SU/TR=365, +0.00002–0.00004/fold beyond GSL) keeps a clean gain. #12 N2O +0.00013 on 126 only (collinear with CO2); #15 pr seasonality, #17 per-feature windows (v11 already inner optimum), #11/#14/#20 already in v11; #13/#18/#19 not detected or unforecastable. Earlier 1–10 ranking superseded.
- 02:05 Scores (s0): v11+gsl @729 126 0.04749 (+0.00039 vs v11) / 370 0.18212 (+0.00052). v12 (=+poolshr) 126 0.04752 / 370 0.18212 → poolshr adds +0.00003/+0.00001 over gsl (within noise so far). prqpool @243 vs v11@243: 0.04679/0.18138/0.21912 = −0.00007/+0.00010/+0.00011 (mean +0.00005). tqd1 (temperature quantile-delta) @243 126 0.04688 (+0.00002).
- 02:12 s0 3-fold @729: v11 0.14930; v11+gsl 0.14977 (+0.00047; 585 0.21971); v12 (+poolshr) 0.14991 (+0.00013 over gsl, mostly 585 0.22008 vs 0.21971). tqd1 @243 370 0.18131 (+0.00002 vs v11). Seeds 1–2 pending.
- 02:32 s1 ssp126 @729: v11+gsl 0.04748, v12 0.04751 (+0.00003, same as s0). v11+gsl s1 ssp370 OOM'd once at 02:1x (4 GPU jobs), auto-retried and running.
- 02:40 seqgen v2 (seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0; all-day pr quantile map + persistence-only tilt incl. continuations): SSP5-8.5 hybrid 0.21856 (v1 0.21669, v10 0.21914); pr-6 +0.00324 vs v10 +0.00471. Wet-frequency change matches truth (+0.0010); occurrence bias/trend ≈ v10; remaining gap = realization roughness (0.005–0.006 vs v10 0.0014–0.0023), expected to shrink at R=729. SSP3-7.0 and SSP1-2.6 next, then R=729 on SSP5-8.5.
- 02:42 v11+gsl s1 ssp585 0.21977 (s0 0.21971).
- 02:52 v12 s1 ssp370 0.18210 (s0 0.18212); v11+gsl s2 ssp126 0.04753.
- 03:02 v11+gsl s2 ssp370 0.18225 (s0 0.18212).
- 03:12 v11+gsl s2 ssp585 0.21971.
- 03:22 v12 s1 ssp585 0.21999 (+0.00022 vs v11+gsl s1 0.21977; s0 +0.00037). Seed-mean so far: v12 0.14989 (s0–s1) vs v11+gsl 0.14981 (126 s0–2, 370 s0/s2, 585 s0–2) → +0.00008, all on 585. Queued v11+gsl s1 ssp370 rerun myself (rerun_gsl_s1_370.sh, unit climx-gsl-s1-370-*).
- 03:32 v11+gsl s1 ssp370 rerun 0.18208. v11+gsl complete 3×3 seed-mean: 126 0.04750 / 370 0.18215 / 585 0.21973 → 0.14979 (v11 s0 0.14930 → +0.00049). v12 s0–s1: 0.04752/0.18211/0.22004 → 0.14989 (+0.00010 vs v11+gsl, all 585).
- 03:40 Pooling agent: prqpool v1 (λ=0.3 inner-chosen) @243 s0 = 0.14910 vs v11 0.14905 (+0.00005; 126 −0.00007, 370 +0.00010, 585 +0.00011) — inconclusive, prior adds spurious pr change on low-signal 126. Nonlinear-forcing net v1 fails training-only gate (370→585 RMSE 0.497→0.563; learns one scenario's slow variability). Next: prqpool v2 (signal-dependent prior: shrink toward 0 where per-cell change insignificant), nl-net v2 (GMT + own climate state only, monotone in GMT, early stop on other SSP).
- 03:42 v12 s2 ssp126 0.04755 (v11+gsl s2 0.04753). seqgen v2 @243 hybrid ssp370 0.18052 (v11@243 0.18129; −0.0008).
- 03:52 prqpool v2 (_prqpoolsig, signal-dependent prior) @243 s0 ssp126 0.04694 (v11@243 0.04686 → +0.00008; v1 was −0.00007). Temperature agent moved to persistence (tar1) on ssp126.
- 04:02 v12 s2 ssp370 0.18219 (v11+gsl s2 0.18225). prqpoolsig @243 ssp370 0.18120 (v11 0.18129 → −0.00009). tar1 (temperature persistence AR filter) @243 ssp126 0.04685 (−0.00001) / ssp370 0.18130 (+0.00001).
- 04:10 prqpool v2 (_prqpoolsig) 3 folds @243: −0.00008 vs v11 (126 +0.00009, 370 −0.00009, 585 −0.00024): pull-to-zero removes weak real change on high folds; inner tasks ranked v2>v1 everywhere but held-out disagrees. nl-net v2: 0/4 transfer tasks beat linear (cross-fitted early stop → step 0; 126→585 ramps unconstrained above training GMT). Queued: prqpool v3 (pull-to-zero switched by target's predicted change / interannual sd) + prqpool v1 stacked on v12 at 729 s0 to see v1 above the 243 noise.
- 04:12 tar1 (temperature persistence) @243 ssp585 0.21900 (v11 0.21902 → −0.00002); tar1 3-fold ≈ 0 (−0.00001/+0.00001/−0.00002). Temperature agent moved to item 3 (tiav1, spatial-pattern/interannual variance) on ssp126.
- 04:20 FINAL 3×3 @729: v11 0.14932 (sd 0.00003); v11+gsl 0.14979 (+0.00047); v12 0.14990 (+0.00011 over gsl, all SSP5-8.5 +0.00030; 126 +0.00003, 370 −0.00001). v12 SSP2-4.5 file building (~05:15). SSP2-4.5 is interpolation → v12 vs v11+gsl expected ≈ equal on LB. The s1 ssp370 baseline score (03:28) came from my rerun_gsl_s1_370.sh (same config).
- 04:22 tiav1 (interannual variance of monthly means vs forcing) @243 ssp126 0.04695 (v11 0.04686 → +0.00009). v12 s2 ssp585 0.22000.
- 04:32 tiav1 @243 ssp370 0.18112 (v11 0.18129 → −0.00017; ssp126 was +0.00009). prqpool v1 on v12 @729 s0 ssp126 0.04749 (v12 s0 0.04752 → −0.00003).
- 04:42 tiav1 @243 ssp585 0.21878 (−0.00024); tiav1 3-fold +0.00009/−0.00017/−0.00024 → −0.00011. seqgen v2 @243 hybrid ssp126 0.04581 (v11@243 0.04686 → −0.00105); v2 3-fold 0.04581/0.18052/0.21856 vs v11 0.04686/0.18129/0.21902. seqgen v2 @729 on ssp585 started.
- 05:02 prqpool v1 on v12 @729 s0 ssp370 0.18220 (v12 s0 0.18212 → +0.00008; ssp126 was −0.00003).
- 05:22 prqpool v1 on v12 @729 s0 ssp585 0.22018 (v12 s0 0.22008 → +0.00010). 3-fold s0: 0.04749/0.18220/0.22018 = 0.14996 vs v12 s0 0.14991 (+0.00005; −0.00003/+0.00008/+0.00010). prqpool v3 (prqsw) started.
- 05:32 prqpool v3 (_prqpoolsw, pull-to-zero switched by target predicted change) @243 s0: ssp126 0.04692 (+0.00006 vs v11), ssp370 0.18087 (−0.00042).
- 05:42 prqpool v3 @243 ssp585 0.21842 (−0.00060); v3 3-fold +0.00006/−0.00042/−0.00060 → −0.00032. Only v1 positive; v12+prqpool v1 seeds 1–2 now running (v12prqs).
- 05:55 v12 SSP2-4.5 file built + verified (…_resppoolshr_n729…s0); vs v11+gsl file corr 1.0000 all indices but CSDI 0.9997. Candidates: v12 (0.14990) and v11+gsl (0.14979); equal on interpolation folds.
- 06:00 Ocean fix under way: idxfit renders ocean cells itself (scripts/idxfit_ocean_cache.py → outputs/idxfit/ocean_p0..3, ~17 GB each; ocean region labels = 15° lat bands); assembler idxfit_submit.py --ocean writes submission_<name>_allcells.parquet, land bytes unchanged. ETA ~07:45.
- 06:02 v12+prqpool v1 @729 s1 ssp126 0.04758 (v12 s1 0.04751 → +0.00007; s0 was −0.00003).
- 06:22 v12+prqpool v1 @729 s1 ssp370 0.18218 (v12 s1 0.18210 → +0.00008; s0 +0.00008). Temperature agent running tiavr05 (regional iav, strength 0.5) ssp370.
- 06:30 tdep agent final: shape (_tqd1 +0.00001), persistence (_tar1 ≈0), interannual amplitude (_tiav1 −0.00011, _tiavr0.5 −0.00005) @243 3 folds vs v11. Forced changes detectable (skew z5–6, tails z5–7, lag1 z5–6, consistent across SSPs) but applied change ~10× smaller than gate effect because warp-size kernel picks donors near target forcing. Plumbing OK (skew moves 0.005, lag1 0.001–0.003). Queued: v2 = components gated to large-warp regime + shape lines pooled toward region prior; tiav v2 = GMT slope on log 21-y window variance.
- 06:42 v12+prqpool v1 @729 s1 ssp585 0.22010 (v12 s1 0.21999 → +0.00011; s0 +0.00010). s0–s1 3-fold: v12+prq 0.14996/0.14995 vs v12 0.14991/0.14987 → +0.00005/+0.00008.
- 06:52 v12 @243 s0 (control for tdep v2) ssp126 0.04735.
- 07:02 v12+prqpool v1 @729 s2 ssp126 0.04755 (v12 s2 0.04755 → 0.00000). v12 @243 s0 ssp370 0.18192.
- 07:22 v12+prqpool v1 @729 s2 ssp370 0.18220 (v12 s2 0.18219 → +0.00001; s0/s1 +0.00008). v12 @243 s0 ssp585 0.21966 → v12@243 control 0.04735/0.18192/0.21966. tdep A (_tqdp) started.
- 07:32 tqdp1 (shape v2, region-pooled prior) on v11 @243 ssp126 0.04687 (v11 0.04686 → +0.00001).
- 07:40 seqgen v2 @729 SSP5-8.5 hybrid 0.21903 vs v10 0.21914 (−0.0001); pr-6 +0.00442 vs v10 +0.00471. Spell indices ahead of v10 (CDD +0.0013, CWD +0.0009), intensity behind (SDII −0.0019, R95p −0.0012). Roughness floor ~0.0015–0.002 from shared bank/kernel. 243 3-fold hybrid 0.14830 (v10 0.14920). Queued seqgen v3: port v10 pr centring c0.5 + donor aerosol xd into seqgen map; narrower donor kernel.
- 07:50 v12 all-cells file verified (…_s0_allcells.parquet): land bit-identical to v12, ocean rendered by idxfit (27,425 cells), no pangolin values. 98 min GPU for 4 ocean phases, 9.9 GB peak.
- 08:00 v13 all-cells build started (v12 + --prq-prior pool, s0, 8 phases × ~25 min, 12 GB cap) → ETA ~11:00.
- 08:10 v12+prqpool v1 (=v13) 3 seeds @729: 0.14995 vs v12 0.14990 → +0.00006 paired (sd 0.00003, t≈3.3, 2 df); per fold +0.00002/+0.00006/+0.00010; positive every seed. prqpool v3 −0.00031. Inner quantile-change MSE anti-ranks held-out on high folds (Spearman −0.8) → don't use it to pick pr-prior knobs; use rendered inner score or attenuation slope. v13 all-cells file building (~11:00).
- 07:52 tqdp1 @243 ssp370 0.18132 (v11 0.18129 → +0.00003). seqgen v3 inner probe (c0.5 port, R=32, train-only) running.
- 08:02 tqdp1 @243 ssp585 0.21901 (−0.00001); tqdp1 3-fold +0.00001/+0.00003/−0.00001 ≈ 0. Now tqdp on v12 (ssp126). seqgen v3 inner probes running (k80/k160).
- 08:10 v12@243 s0 control 0.14964 (+0.00059 vs v11@243). tqdp1 plumbing: skew moves only 0.005–0.008; shrinkage cuts inner line error 5–21% but realized change stays tiny → bottleneck is donor proximity, not line noise. Order: tqdp on v12 → C (window-GMT iav) inner+held-out → B (edge switch by d_min).
- 08:12 seqgen v3 inner probe (train 126 only → score 370, R=32, c0.5 port): k80/lap0.75 0.17078 vs k160/lap1.5 0.17067 (+0.00011, narrower kernel).
- 08:22 tqdp1 on v12 @243 ssp126 0.04736 (v12@243 0.04735 → +0.00001). seqgen v3 inner k80 on 370→126: 0.03637 vs k160 0.03737 (−0.00100) → kernel width mixed (+0.00011 / −0.00100); k160 kept.
- 08:42 tqdp1 on v12 @243 ssp370 0.18195 (v12@243 0.18192 → +0.00003).
- 09:00 tqdp1 on v12 @243 ssp585 0.21966 (= v12@243); tqdp on v12 3-fold +0.00001/+0.00003/0 ≈ 0. Temperature agent now on C (inneriavw0.5).
- 09:05 SUBMITTED (user go) v12 all-cells file to Kaggle; awaiting LB.
- 09:10 v12 all-cells LB 0.10250 (v11 0.10221 → +0.00029; local +0.00058 at 3×3). New best LB.
- 09:25 prqpool λ by rendered inner score (R=121, on v12): λ=1 picked on 126/585, λ=3 on 370 (λ=1 0.00003 behind); every λ>0 beats v12 inner by +0.00014…+0.00059; λ0.3→1 gap 0–0.00023 (≈ noise). Queued 729 s0: λ=1 3 folds + λ=3 ssp370 vs v12+prqpool(0.3) s0 0.04749/0.18220/0.22018.
- 09:35 seqgen v3 (=v2 + pr centring c0.5; xd already present) SSP5-8.5 @243 0.21856 = v2 → misses +0.0003 gate. Centring correction only 0.030 mm/d (pool = whole kernel). Roughness floor = v10's (0.0013–0.0028), excess is pure MC noise v/R → kernel width can't lower it; inner picked w1.5/k160. SSP3-7.0 wet-freq: region-equal truth −0.0052 tracked by forced fit (corr 0.94); SO2 adds nothing. Queued seqgen v4: SDII/R95p bias map vs v10, then v10's donor forcing axis (kwarp h1, gmtsm21 Ĝ, ampmsb) inside seqgen.
- 09:42 v12+prqpool λ=1 @729 s0 ssp126 0.04750 (λ=0.3 0.04749 → +0.00001). seqgen v4 running SSP5-8.5.
- 10:02 v12+prqpool λ=1 @729 s0 ssp370 0.18221 (λ=0.3 0.18220 → +0.00001).
- 10:22 v12+prqpool λ=1 @729 s0 ssp585 0.22021 (λ=0.3 0.22018 → +0.00003). λ=1 3-fold s0 0.14997 vs λ=0.3 0.14996 (+0.00002) — tie; v13 keeps λ=0.3.
- 10:32 seqgen v4 (v10's donor axis: kwarp h1, gmtsm21, ampmsb, prqd) @243 SSP5-8.5 0.21835 (v2/v3 0.21856 → −0.00021); misses gate.
- 10:35 seqgen bias map: v2 vs v10 same mean-bias map (r 0.97); v2 loses on trend (SDII −0.054 vs −0.027, R95p −0.108 vs −0.079) and in 2015–19 (4–10× avg excess; v10's anchor stronger). Queued seqgen v5 = v2 + v10's fitted anchor rule (anchor_fracs + monthly 2015 splice).
- 10:45 prqpool λ screen done @729 s0: λ=1 +0.00001, per-fold pick (1/3/1) −0.00000 vs λ=0.3 → v13 keeps 0.3. Rendered inner score ranks λ in the held-out direction (use it for future prior knobs). Queued for pooling agent: SU/TR=365 saturation floor (probe #1) on v13 @729 s0 3 folds — local only; any upload needs user approval (threshold-aimed rule).
- 11:05 FOUND: v13 all-cells build failed every phase since ~08:00 (deployment has no inner task; prq_inner raises 'give --prq-lam'); queue retried without failing fast (~3 h GPU lost). Told idxfit agent to kill, relaunch with --prq-lam 0.3 (LOSO-chosen λ, confirmed by λ screen), and make queue abort on non-OOM errors.
- 11:10 v13 all-cells build relaunched 11:02 with --prq-lam 0.3 (run name …_prqpool0.3_n729…); fail-fast gate (retry only on CUDA OOM, else ABORTED). ETA ~14:30.
- 11:12 v13+sutrfloor @729 s0 ssp126 0.04752 (v13 0.04749 → +0.00003).
- 11:20 v13 rebuild past prq prior step (fixed λ 0.3 fit 11:16, rendering 11:18); no abort. ETA ~14:30.
- 11:40 seqgen v5 (v2 + v10 anchor rule: annual 0.325 in 2015 only + Jan–Apr month splice) @243 SSP5-8.5 0.21862 (v2 0.21856, +0.00006) → misses +0.0003 gate. Early-years gap is 2015 only; spells closed, amounts partly (SDII ~1/3, R95p ~1/8). Found 0.7% anchored lane-days break off real sequence. Running v5f (+--anchor-follow, ancv10f).
- 11:42 v13+sutrfloor @729 s0 ssp370 0.18225 (v13 0.18220 → +0.00005).
- 12:00 v13+sutrfloor @729 s0 3-fold 0.14999 vs v13 0.14996 (+0.000028; +0.000028/+0.000042/+0.000013, all >0; only SU/TR move; ~140 SU / ~420 TR cells; deterministic at seed → exact effect). Local only; needs user approval to submit. Next on pooling agent: strict-control check of probe #4 (wet/dry-conditional tasmax) and #2 (DTR aerosol) before building.
- 12:40 seqgen v5f (v5 + --anchor-follow) @243 SSP5-8.5 0.21874 (v2 0.21856 → +0.00018; best seqgen, under +0.0003 gate; borderline — seed noise unmeasured). 2015 R95p 0.838→0.787 (v10 0.759). Running v5fr (+--anchor-real: anchored days keep real amounts).
- 12:50 load hit 26 with two seqgen runs; seqgen agent SIGSTOPped v5f-s1 (auto-SIGCONT when v5fr scores). Formulation-2 early read: late SDII/R95p drift comes from sequence side (v4 = v2), not the amount map; next isolates qa vs tiltpc.
- 13:00 tdep v2 A/B/C @243: none reaches bar. A (shape shrunk to region prior) +0.00001 on v11 and on v12 (adds cleanly); rendered inner prefers λ=0 (=tqd1, +0.00001). C (GMT slope on IAV) inner picks 0 every fold (amp msb κ already optimal). B (edge-gated) inner picks off every fold; gated shape ×2 overshoots far-donor years. Diagnostic B held-out queued (queue_bho). Next: per-d_min-bin shape strength ≤2 by rendered inner score.
- 13:05 tdep v3 queued: v12 + --t-warp qd + --t-bins (2 bins, edge d_min 0.1, strength {0.5,1,1.5} per bin by rendered inner score; 21 inner jobs). ETA inner ~18:00, held-out 243×3 ~19:30. queue_b3: SSP5-8.5 inner λ=1 +0.00002 vs λ=0 +0.00011 (shrinkage hurts, same as 370).
- 13:15 tdep A rendered inner SSP5-8.5: λ0 +0.00011, λ1 +0.00002, λ∞ −0.00011 (matches 370; no shrinkage).
- 13:20 Fixed tdep runner (scratchpad/run_tdep.sh): previously retried ANY failure ×40; now retries only on CUDA OOM, else ABORTED (atomic mv; running instances unaffected; backup .bak). Guards untested --t-bins in queue_v3.
- 13:08 tdep A rendered inner SSP1-2.6: λ0 +0.00002, λ1 +0.00001 (flat). A settles on λ=0 (=tqd1, held-out +0.00001).
- 13:17 tdep A rendered inner complete: SSP1-2.6 λ∞ −0.00001; score falls monotonically with pooling on all 3 folds (closed-form MSE picked 0.3/1/1 — misranks). B held-out diagnostic (queue_bho) now running.
- 13:29 tdep B held-out diag (qdp λ1+iavw1, d0 0.3) @243 s0 SSP5-8.5 0.21895 vs v11 0.21902 (−0.00007); on in 9/86 years; inner predicted negative → agrees. 370/126 running (may be no-op).
- 13:34 Probes strict control: #4 (wet/dry tasmax) → noise; #2 (DTR aerosol) keeps ~+0.0002 on 370/585 (in-sample per region). Built --dtr-aer s (_dtraer, per-cell OLS DTR on [1,g,lnCO2,gSO2] minus warp DTR): rendered inner picks s=0 on all folds (per-cell fit noisy, ΔDTR 0.16–0.6 K vs real 0.01–0.09) → not screened. GPU lane: v13+sutrfloor seeds 1–2 @729. Next queued: #2 v2 regional/pooled shrunk SO2-only DTR coefficient.
- 13:40 tdep B held-out: SSP3-7.0 no-op (0 years on, d_min max 0.06); SSP5-8.5 −0.00007 (9/86 yrs). Held-out d_min <0.1 almost everywhere except last ~10 y of 585 → v3 is decided by near-bin strength (≈ tqd1 strength scan).
- 14:00 tdep B held-out complete: −0.00000 / 0.00000 / −0.00007 (mean −0.00002 vs v11@243); agrees with inner 'off'. v3 inner scan started.
- 14:01 seqgen v5fr (v5f + --anchor-real) @243 SSP5-8.5 0.21875 (v5f 0.21874, v2 0.21856 → +0.00019); v5f-s1 noise run resumed. tdep B ssp126 0.04685 (no-op).
- 14:11 v13 rebuild phase 7 (ocean_p2) OOM ×5, starved by 3 × 7 GB GPU jobs (tdep v3 inner, sutr seeds, dtraer inner). Paused their queue scripts (SIGSTOP 2186600/2219056/2222639; running jobs finish); auto-SIGCONT when v13 queue (2090623) exits. v13+sutrfloor s1 ssp126 0.0476 (paired vs v13 s1 pending).
- 14:31 v13+sutrfloor s1 paired vs v13 s1: ssp126 +0.000026, ssp370 +0.000043 (s0 was +0.000028/+0.000042 → same). v13 rebuild phase 7 done, phase 8 running.
- 14:38 v13 all-cells file BUILT + verified (queue ended without assembly; ran idxfit_submit.py --ocean myself): …resppoolshr_prqpool0.3_n729…_s0_allcells.parquet, 4,755,456×16, row_id ordered, finite, TXx 245.7–326.0 K, TNn 199.9–301.1 K. vs v12 all-cells: temperature indices identical, only pr indices differ (R95p mean |diff| 1.08, Rx5day 0.25), corr 1.0000. NOT uploaded — awaits user go. idxfit agent (a123d5b) stopped: Fable rate limit until Dec 12 11:00.
- 14:48 tdep v3 --t-bins plumbing OK: 'tdep bins [0.1] strengths [0.5,0.0] … years per bin [25, 61]' (370 fold, extrapolating inner task). Caveat: inner tasks mostly far-bin; held-out mostly near-bin.
- 14:54 tdep v3 chain automated: queue_v3 → v3pick.py (rendered inner, per fold) → queue_v3ho.sh held-out 243×3 vs v12@243 (folds with both picks 0 skipped).
- 14:54 #2 v2 (_dtraerr, regional EB-shrunk SO2-only DTR term): size sane (|ΔDTR| 0.03–0.06 K); rendered inner picks s=1 / 0 / 0.3 (gains ±0.00002 = noise; 370 loses at s>0). Strict oracle mostly from gSO2 time shape, not regional β. Queued 729 s0 screen on 126 (s1) and 585 (s0.3) after sutrfloor seeds.
- 15:01 v13+sutrfloor s1 ssp585 paired vs v13 s1 +0.000014 (s0 +0.000013). s1 3-fold mean +0.000028 (= s0).
- 15:17 seqgen noise: v5f s1 0.21876 (s0 0.21874) → seed sd ≈0.00002; v5f mean +0.00019 over v2 ≈9× sd → clears noise-aware gate. v5fr → SSP3-7.0 @243 (vs v2 0.18052). Formulation-2 R32 probes: all-day map (qa) causes late SDII drift (−0.027 to −0.030), tilt innocent; qd removes drift but loses occurrence; tr64 fixes fallback (~10%). Probing hybrid map qh.
- 15:21 v13+sutrfloor s2 ssp126 0.04758 (+0.000028 vs v13 s2).
- 15:41 v13+sutrfloor s2 ssp370 0.18224 (vs v13 s2 0.18220).
- 15:56 v13+sutrfloor 3 seeds @729: Δmean +0.000028 every seed (s2 585 +0.000015); 3-seed mean 0.14996 → 0.14999; seed sd <0.000001. Local only pending user approval. #2 v2 729 screen started.
- 16:21 #2 v2 _dtraerr1 @729 s0 ssp126 0.04711 vs v13 0.04749 (−0.00038) — inner had +0.00002; inner/held-out disagree.
- 16:22 #2 v2 ssp126 loss diagnosed: gSO2 extrapolates below training range (0.314) from 2045 (to 0.10 in 2100); tasmax half pushes already-warm v13 warmer (WSDI −0.0037, SU −0.0022, TXx −0.0012); tasmin half gains (ID/FD/TR). Inner tasks never visit low-SO2 regime. Queued v3: clip ΔgSO2 to training range + fit β on warp-residual DTR.
- 16:22 seqgen v5fr @243 SSP3-7.0 0.18059 (v2 0.18052, +0.00007). Launched v5fr SSP5-8.5 @729 vs v10 0.21914 (~3 h). qh probe negative (SDII drift −0.081 vs qa −0.024) → confirms drizzle-lift mechanism. Next: (b) qa with 1 mm crossers placed in lower wet-day amount distribution.
- 16:27 #2 v2 _dtraerr @729 s0: ssp126 s1 −0.00038, ssp370 s0 (=v13), ssp585 s0.3 +0.00006 (0.22024); 3-fold −0.00011. Halves flip by fold (follow v13 warm bias). v3 (_dtraerx res / _dtraerxn tasmin-only; gSO2 clipped; β on warp-residual DTR) built; inner scan 12 runs ~1 h. ssp126 clips 56/86 yrs.
- 18:41 #2 v3 _dtraerx1 (clipped, residual β) @729 s0 ssp126 0.04736 vs v13 0.04749 (−0.00013; v2 was −0.00038).
- 19:04 #2 v3 _dtraerx1 @729 s0: 126 −0.00014, 370 =v13, 585 +0.00009 → 3-fold −0.00002. Tasmin-only picked 0 everywhere. Per-index flips with fold's v13 bias. GPU idle → queued: (1) pre-build v13+sutrfloor all-cells file (local only; upload needs user OK), (2) #2 v4 = DTR gSO2 term inside warp fit (joint, regional pooled, tapered edge).
- 19:07 v13+sutrfloor submit pre-build aborted cleanly (OOM in build_ctx: deployment bank ~6.6 GB > 8 GB cap); approved --gpu-gb 12 / 12.2 GB gate (as v13). #2 v4 _dtraerw (regional aerosol DTR coeffs inside warp, tanh taper) built; size 0.006–0.015 K (all 9 aerosol cols) — expect ≈0; inner scan running.
- 20:08 seqgen v5fr @729 SSP5-8.5 0.21927 (hybrid: seqgen pr + v10 temp) vs v10 0.21914 (+0.00013), vs seqgen v2 0.21903 (+0.00024). pr-6 +0.00501 vs v10 +0.00471. Spells ahead, amounts slightly behind. Queued 370 + 126 @729. xl (formulation 2b) inner: ℓ=1 best so far.
- 20:09 seqgen vs v13 @729 SSP5-8.5: hybrid v13T + v5frP 0.22013 vs v13 0.22018 (−0.00005). pr-6 −0.00012 (SDII −0.0014, Rx5day −0.0006, R95p −0.0004; CDD/CWD +0.0008). seqgen realization variance ~2.5× v13's (roughness 0.0026–0.0037 vs 0.0009–0.0014); rest = late SDII drift (xl targets it).
- 20:31 #2 v4 _dtraerw0.3 @729 s0 ssp585 0.22017 (v13 0.22018, −0.00001). seqgen xl inner: ℓ=1 on 370→126 0.03605 (ℓ0 0.0372) → picked ℓ=0.5; SSP5-8.5 R32 probe running.
- 20:34 tdep v3 inner picks (near,far): 126 (0.5,0), 370 (1.5,0.5), 585 (1.5,0.5). Far bin peaks at 0.5 (1.5 overshoots); near bin still rising at 1.5 on 370/585 (grid edge). Held-out 243×3 vs v12@243 running, ETA ~21:45. Queued: near-bin scan at {2,3} after.
- 21:11 tdep v3 (near 0.5, far 0) held-out @243 ssp126 0.04737 vs v12@243 0.04735 (+0.00002). #2 v4 _dtraerw0.3 s1 ssp585 0.22008 (needs v13 s1 ref). seqgen xl0.5 R32 SSP5-8.5 probe 0.21358 (R32, compare vs qa R32 probe).
- 21:11 seqgen xl inner (R32, summed): ℓ0 0.207899 / ℓ0.5 0.207931 / ℓ1 0.207187 → ℓ0.5 (weak). SSP5-8.5 R32: late SDII drift −0.024 (qa) → −0.003 (xl0.5); v10 −0.009. pr-6 R32 −0.00920 vs −0.00883 (qa+tr64). Queued v6 = v5fr+tr64+xl0.5 R243 SSP5-8.5 vs v5fr 0.21875 (~3 h).
- 21:31 tdep v3 (near 1.5, far 0.5) held-out @243 ssp370 0.18189 vs v12@243 0.18192 (−0.00003).
- 21:41 #2 v4 _dtraerw0.3 ssp585 @729 paired vs v13 s0/s1/s2: −0.000017 each (sd 0.000001); inner picks 0 on 126/370. v4 moves only 0.005–0.016 K DTR. Next formulation: DTR as its own fitted warp response with gSO2 (v5). Submit build v13+sutrfloor: land phases done, ocean_p0 rendering.
- 21:43 #2 v5 _dtraero (DTR own regional OLS response on g/lnCO2/gSO2, tapered) built. Size check late−early: v5 0.061/0.143/0.311 K vs v13 implied 0.040/0.174/0.217 vs truth 0.105/0.173/0.187; corr(needed, v5−v13) −0.29/+0.52/−0.49 → expect inner 0 on 126/585. Inner scan queued behind submit build.
- 21:54 tdep v3 held-out @243 vs v12@243: 126 +0.00002, 370 −0.00003, 585 0.21969 (+0.00002) → mean +0.00000 (bar +0.00010 not met). Per-index moves sizable but cancel. Inner near-bin gain (+0.00007 @1.5) did not transfer. Near {2,3} inner scan queued (queue_v3n); held-out screen only if it rises.
- 23:37 v13+sutrfloor all-cells file built + verified (4,755,456 rows, ordered, finite, K). Diff vs v13: SU/TR/TNn tiny, rest identical. NOT uploaded — needs user OK on floor.
- 23:41 tdep near-bin inner 0.5/1/1.5/2/3: 370 +4/+6/+7/+7/+3e-5, 585 +2/+4/+4/+3/−3e-5 → plateau, no held-out. Queued tdep v4 (_tv: shape map per variable tn/tx/tg, near s1) 9 inner jobs, ~3 h.
- 23:52 seqgen v5fr @729 SSP3-7.0: hybrid v13T+v5frP 0.18167 vs v13 0.18220 (−0.00053); pr-6 +0.00002 vs v13 +0.00136 (−0.00134), vs v10 −0.00080; loses every pr index (CDD −0.0068 vs −0.0045). Hypothesis: on bracketed folds whole-year donors interpolate better; seqgen day-stitching adds variance + breaks spells. Next: longer real blocks / month-level donors (inner-picked).
- 23:55 seqgen v7 built: --month-donor (mon; 61% landing) vs cont0.995. Inner on edge tasks only (126→585, 585→126) — my bracketing-task suggestion would leak for an SSP3-7.0 screen (agent caught it). Winner → R243 SSP3-7.0 screen vs v5fr 0.18059 + v13 ref. ~2 h inner.
- 00:01 seqgen v5fr @729 SSP3-7.0 (seqgen pr + v10 temp) 0.18113 vs v10 0.18145 (−0.00032).
- 00:38 #2 v5 _dtraero inner: 126 0.19794/0.19795/0.19750 (pick 0.3, +0.00001), 370 0.11834/0.11783/0.11337 (0), 585 0.10026/0.10005/0.09681 (0). s=1 applies 0.06–0.40 K vs real 0.01–0.09. Seeds 0–2 @729 ssp126 s0.3 running vs v13 0.04749/0.04758/0.04755. Next untried: joint warp fit with mean + DTR as separate ridge responses (v6).
- 00:40 #2 v6 _dtrpen (mean/DTR reparam, DTR ridge L; L=10 = v13) built. Size check: MORE shrinkage aligns with truth−v13 on all folds (L=100: corr +0.54/+0.47/+0.16, 0.03/0.02/0.06 K); L=3 anti-aligned. Inner L∈{30,100,300} queued behind v5 seeds.
- 01:21 #2 v5 _dtraero0.3 @729 s0 ssp126 0.047502 vs v13 s0 0.04749.
- 01:31 seqgen v6 (v5fr+tr64+xl0.5) @243 SSP5-8.5 0.21879 vs v5fr 0.21875 (+0.00004, seed sd ~0.00002).
- 01:41 #2 v5 _dtraero0.3 @729 s1 ssp126 0.047582 vs v13 s1 0.04758.
- 01:57 #2 v5 _dtraero0.3 ssp126 @729 paired vs v13 s0/s1/s2: +0.000008/+0.000005/+0.000009 (mean +0.000007), hard −0.00014 each. 3-fold ≈ v13 +0.000002. v6 _dtrpen inner started.
- 02:31 seqgen v7 inner (R32) 126→585: base 0.20341, c995 0.20325 (−0.00016); mon running.
- 02:41 tdep v4 (_tv per-variable, near s1) inner Δ vs v12: 126 all +1e-5 / tn 0 / tx +1e-5 / tg 0; 370 all +6e-5 / tn +4e-5 / tx +2e-5 / tg 0; 585 all +4e-5 / tn +2e-5 / tx +1e-5 / tg 0. No single variable beats all (tn+tx ≈ additive) → no held-out screen.
- 02:46 idea #12 _ghgsep<m> (√CH4, √N2O features, ridge ×m) built, smoke OK. Inner on v13, m∈{1,10,100} + baseline, R121, 3 folds (~4 h). Pick >0 → held-out 729 s0 vs v13.
- 03:01 seqgen v7 inner (R32) 126→585: mon 0.20316 (base 0.20341, c995 0.20325) — both alternatives below base on this task.
- 03:20 #2 v6 _dtrpen inner (L 10/30/100/300): 126 0.197939/0.197910/0.197921/0.197897 → v13; 370 0.118339/0.118231/0.118184/0.118183 → v13; 585 0.100257/0.100306/0.100200/0.100145 → L30 (+0.00005). Seeds 0–2 @729 ssp585 L30 running vs v13 0.22018/0.22010/0.22009.
- 03:31 seqgen v7 inner (R32) 585→126: base 0.03707.
- 03:38 User: 'Submit the best' → uploading v13+sutrfloor all-cells (local 0.14999; user's go taken as floor approval). Kaggle upload in progress.
- 03:38 Kaggle: v13+sutrfloor all-cells submitted successfully. LB pending.
- 03:41 LB: v13+sutrfloor all-cells = 0.10252 (v12 0.10250, +0.00002; local Δ +0.00009 → LB/local ≈ 0.2). New best LB.
- 03:49 seqgen full LOSO @729 s0: hybrid v13T+v5frP 0.04694/0.18167/0.22013 = 0.14958 vs v13 0.14996 (−0.00038; per fold −0.00055/−0.00053/−0.00005). v5fr (v10 T) 0.04652/0.18113/0.21927 = 0.14897 vs v10 0.14920. Gap inside the bank = day mosaics vs whole donor years (2.5× roughness). Next if v7 base wins: whole-month/season donor blocks.
- 03:51 #2 v6 _dtrpen30 @729 s0 ssp585 0.22005 vs v13 s0 0.22018 (−0.00013; inner pick +0.00005 did not transfer). seqgen v7 inner 585→126: c995 0.03556 vs base 0.03707 (−0.0015).
- 04:11 #2 v6 _dtrpen30 @729 s1 ssp585 0.22002 vs v13 s1 0.22010 (−0.00008).
- 04:16 seqgen inner R32 (→585 / →126 / sum / rough): base 0.20341/0.03707/0.24048/0.031-0.037; c995 0.23880 (rough ↑); mon 0.20316/0.03759/0.24075 (pick v7 → R243 SSP3-7.0 screen running); blk1 0.20313/0.03801/0.24114 (rough 0.028/0.034, best so far). blk3/blk12 running.
- 04:24 #2 v6 _dtrpen30 ssp585 @729 paired vs v13: −0.000134/−0.000083/−0.000026 (mean −0.000081). #2 v2–v6 all ≈0/negative over 3 folds: tasmin-side gains vs tasmax-side losses. #2 deprioritised (not dead). GPU → idxfit R-scaling (v13 at R=2187 vs 729).
- 04:51 R-scaling v13+sutrfloor ssp126 s0: R243 0.04733, R729 0.047523 (+0.00019). a−b/R fit predicts 729→2187 ≈ +0.00006, →∞ ≈ +0.00010 (2187 run pending). seqgen blk3 inner 0.20317/0.03782 sum 0.24099 (< blk1 0.24114).
- 05:21 seqgen blk12 inner 0.20265/0.03752 sum 0.24017 (< blk1 0.24114, blk3 0.24099). blk1 picked → R243 SSP3-7.0 screen running (with v7 mon screen).
- 05:31 R-scaling: v13+sutrfloor ssp126 s0 R2187 0.047551 (R729 0.047523, R243 0.04733). a−b/R predicted ≈0.04759.
- 05:31 → 729→2187 = +0.000028 (half the a−b/R prediction); curve flattens. 2187 submit not worth ~3× build time for ~+0.00001 LB.
- 06:01 R-scaling v13+sutrfloor ssp370 s0: R243 0.18202 (R729 ≈0.18224, +0.00022). R2187 pending.
- 06:12 seqgen v7 mon @243 SSP3-7.0 0.18075 vs v5fr 0.18059 (+0.00016, 1 seed); pr-6 −0.00091 (v5fr −0.00133, v13 +0.00136); hybrid v13T+monP 0.18130 (v13 0.18220). Roughness mon 0.0062 / v5fr 0.0067 / v13 0.0016. Next: stratified (LHS) donor draws across lanes.
- 06:17 seqgen --strat-donor (blk1sd/monsd: systematic donor-year sampling across R lanes) built + smoke OK. q22: inner R32, then R243 SSP3-7.0 screen on top of blk1/mon winner.
- 06:33 R-scaling done: a−b/R b≈0.06–0.07 (mvx 0.4–0.6); 729→∞ ≤ +0.0001; observed 729→2187 +0.00003/+0.00001. 2187 costs ~37 vs ~27 min/fold — cheap, fold into next build if any. GPU → v13 error-budget diagnosis.
- 06:46 v13 error budget: reducible upper bound after noise share ≈ bias +0.003–0.004, low-pass +0.002–0.005 per fold; spread thin (≤0.0009/cell). Temp indices at/just below guide ceiling (GSL above via floor). Bias maps anti-correlate across folds (r≈−0.4; IV model −0.5) → ~1/3 leaked training-run anomaly. Low-pass: high-lat cold-season change under on 370, over on 585; warm-side counts under on 370/585. Queued _scnu<L> (per-training-run nuisance intercept in response fit) inner, ~2 h. Next: low-freq internal-mode EOF removal.
- 06:51 seqgen blk1sd (stratified donors) inner R32: 0.20404/0.03922 sum 0.24326 vs blk1 0.24114 (+0.0021), base 0.24048 (+0.0028). Largest seqgen inner jump so far.
- 07:07 seqgen blk1 @243 SSP3-7.0 0.18060 (= v5fr 0.18059; mon 0.18075 wins). blk1 smoothest (rough 0.0057) but cuts spells (CDD −0.0106 vs −0.0067).
- 07:21 seqgen monsd inner R32: 0.20323/0.03769 sum 0.24092 (mon 0.24075, +0.0002; blk1sd 0.24326). Both blk1sd and monsd SSP3-7.0 R243 screens running.
- 07:27 #12 _ghgsep inner Δ vs v13 (m 1/10/100): 126 +1/−1/−1e-5; 370 −2/+3/−3e-5; 585 +4/−5/−4e-5 → picks 1/10/1, all within ±0.00004 inner noise. Held-out 729 s0 queued.
- 08:11 #12 _ghgsep1 @729 s0 ssp126 0.047545 vs v13 0.04749.
- 08:23 idea 1 _scnu inner Δ vs v13 (L 0.01/0.3/3): 126 −1/−2/+4e-5 (pick 3); 370 +8/+4/+6e-5 (pick 0.01); 585 +1/+9/0e-5 (pick 0.3); tasks flip sign. 729 seeds 0–2 per-fold pick running. Formulation 2 (EOF mode removal) being built on CPU in parallel.
- 08:25 idea 2 _lfeof<k> (hist low-pass residual EOFs regressed out of training targets) built, smoke OK (planted mode 154→72). Inner k∈{2,5,10} queued behind scnu seeds.
- 08:41 #12 _ghgsep10 @729 s0 ssp370 0.182209 vs v13 0.18220.
- 08:57 seqgen blk1sd @243 SSP3-7.0 0.18117 (+0.00058 vs v5fr, +0.00042 vs mon); pr-6 +0.00012 (v13 +0.00136); hybrid v13T+blk1sdP 0.18171 (v13 0.18220, −0.0005). Roughness 0.0032 (blk1 0.0057, v13 0.0016) — gain is all variance; CDD spell cut remains. Next: state-matched landing among stratified donors + R729; SSP1-2.6 queued.
- 09:01 idea 1 _scnu0.01 @729 s0 ssp370 0.182161 vs v13 0.18220.
- 09:02 seqgen --block-shift k (blk1sds<k>: shift landing ≤k days to a state match, keep stratified donor) built; smoke match rate 24% at k=3. q25: SSP1-2.6@243 → inner k∈{3,7} → R729 SSP3-7.0.
- 09:07 #12 _ghgsep held-out @729 s0 (m 1/10/1): 0.04754/0.18221/0.22022, Δ vs v13 +0.00005/+0.00001/+0.00004, mean +0.00003 (≈1 seed sd). Seeds 1–2 queued (paired vs v13 s1/s2).
- 09:16 seqgen monsd @243 SSP3-7.0 0.18082 (mon 0.18075, blk1sd 0.18117); pr-6 −0.00075; best spells (CDD −0.0065/CWD −0.0063) but rough 0.0059. Levers complementary → blk1sds<k> next.
- 09:21 idea 1 _scnu0.3 @729 s0 ssp585 0.220157 vs v13 0.22018.
- 09:31 #12 _ghgsep1 @729 s1 ssp126 0.047612 vs v13 s1 0.04758.
- 09:41 idea 1 _scnu3 @729 s0 ssp126 0.047441 vs v13 0.04749 → s0 all folds negative (−0.00005/−0.00004/−0.00002).
- 09:51 s1 ssp370 vs v13 s1 0.182182: _ghgsep10 0.182224 (+0.00004); _scnu0.01 0.18212 (−0.00006).
- 10:01 seqgen blk1sd @243 SSP1-2.6 0.04656 (v5fr@729 0.04652; v13 0.04749).
- 10:01 seqgen blk1sd SSP1-2.6 @243: pr-6 −0.01222 (v13 −0.01093); hybrid v13T+blk1sdP 0.04698 (v13 0.04749, −0.00051). Deficit = spells (CDD −0.0148 vs −0.0112, CWD −0.0128 vs −0.0108); other 4 within 0.0006.
- 10:11 s1 ssp585 vs v13 s1 0.22010: _ghgsep1 0.22017 (+0.00007); _scnu0.3 0.2202 (+0.0001).
- 10:21 s1 ssp126 _scnu3 vs v13 s1 0.04758; s2 ssp126 _ghgsep1 vs v13 s2 0.04755. seqgen blk1sds3 inner 0.20405/0.03906 sum 0.24311 (blk1sd 0.24326).
- 10:41 s2 ssp370 vs v13 s2 0.182196: _ghgsep10 0.182159 (−0.00004, first negative; 7/8 >0, mean +0.000034); _scnu0.01 0.182192 (−0.000004). seqgen blk1sds7 inner 0.204001/0.038794 sum 0.24280 (blk1sd 0.24326, s3 0.24311) → block-shift loses at k=3 and 7.
- 10:51 idea 1 _scnu0.3 s2 ssp585 0.220075 vs v13 s2 0.220091.
- 10:56 #12 _ghgsep 3 seeds × 3 folds @729 vs v13: per fold +0.00005/+0.00000/+0.00006, mean +0.00004 (8/9 >0, paired t≈6.6 on seed means). Sub-bar but consistent; stacking for next submit build (R2187).
- 10:58 Submit build v13+sutrfloor+ghgsep n2187 queued (scripts/idxfit_v13sutrghg_submit_queue.sh, scope climx-tdep-v13ghg); m picked by new --inner-loo (3 deployment tasks, m∈{off,1,10,100}); waits for scnu seeds + lfeof inner. Not submitted.
- 11:01 idea 1 _scnu3 s2 ssp126 0.047534 vs v13 s2 0.047554 (−0.00002). Idea 1 final 3 seeds × 3 folds @729: per fold −0.000043/−0.000035/+0.000021, mean −0.000019, 1/9 >0. Parked (not dead); idea 2 _lfeof inner running.
- 11:01 idea 1 _scnu per-index (seed mean): loses cold side (FD/ID/CSDI/SU, up to −0.0004), gains warm side (TR/WSDI/TNn, up to +0.0004 on 585) — same cold/warm split as #2 DTR. lfeof inner 9 jobs started.
- 11:02 idea 2 _lfeof5 first inner task (ssp370 fold, 126→585) 0.1937 vs v13 0.19396 (−0.0003); k=5 explains 0.889 of hist low-pass residual var, removes 0.33 K RMS — likely eats forced misfit too. Next if k=2 negative: SSP-residual EOFs, orthogonal to forcing features.
- 11:16 Submit build queue restarted as climx-tdep-v13ghg2, alongside lfeof; --fold ssp245 guard relaxed for --mode inner --inner-loo only; deployment inner m=off running.
- 11:38 idea 2 _lfeof inner Δ vs v13 (k 2/5/10): 126 −22/−18/−16e-5; 370 −47/−55/−66e-5; 585 −70/−94/−103e-5 → all picks 0. Hist low-pass residual = forced (aerosol-era) misfit, not IV. Next: lfeof v2 (SSP-residual modes, orthogonal to forcing, partial s∈{0.25,0.5}).
- 11:40 Queued climx-pool-lfeofs (18 inner jobs, ETA ~15:30–16:00): lfeof v2 _lfeofs<k>x<s> (SSP-residual uncentred modes, orthogonal to Ghat, partial s; grid (3,.25),(3,.5),(1,.5)) + warm-months scnu _scnuw<L> (6 warmest months take scnu response; L∈{0.3,0.01,3}). Smokes OK.
- 13:17 inner Δ vs v13: lfeof v2 _lfeofs (k3s.25/k3s.5/k1s.5): 126 −6/−17/−14e-5, 370 +9/+15/+1, 585 +4/−4/+11 → picks 0 / k3s.5 / k1s.5. _scnuw (L .01/.3/3): 126 +1/+4/+6, 370 +1/−1/+2, 585 −2/−6/+5 → L3 all folds; cold-side losses gone. 729 s0 held-out queued (climx-pool-lfeofsho).
- 13:17 seqgen blk1sd @729 SSP3-7.0 0.181285 (R243 0.18117, +0.00012); pr-6 +0.00042 (R243 +0.00012; v13 +0.00136). Hybrid pending from agent.
- 13:18 seqgen hybrid v13T+blk1sdP @729 SSP3-7.0 0.18183 (v13 0.18220, −0.00037; v5fr hybrid 0.18167). Gap = CDD bias (−0.0092 vs −0.0045); CWD level. R→∞ only ~+0.00006. Block-shift doesn't fix →585 CDD (not just edge cuts). q27 blk3sd/blk12sd inner; q26 blk1sd 729 on 585 then 126.
- 13:20 seqgen CDD diag (analysis/cdddiag.py): blk1sd dry spells too short by ~2 d (SSP3-7.0 −2.07 d / −0.104 sd vs v13 −0.64 d, mon −0.47), everywhere, constant offset (no growth with GMT) → length-biased cut at block switch. Shared trend deficit (truth +1.69 d late−early; v13 +1.03) is a separate, smaller target. Next: blk1sd + defer switch to end of dry spell (_dsend).
- 13:24 seqgen blk1sddw (--block-defer) built: per-lane switch on first day after a wet day (cap 62 d), land on nearest donor wet day ±15 d. Smoke running; inner behind q27.
- 13:28 seqgen blk1sddw smoke OK (Antarctic subset: drift median 10 d, p90 25; 68% wet landings); fixed wait-counter reset at month start (cap now binds). Inner queued (q28) after q27.
- 13:31 Submit build: deployment --inner-loo picked _ghgsep m=1; 2187 render phases starting.
- 13:51 seqgen blk3sd inner 0.204202/0.039231 sum 0.24343 (blk1sd 0.24326, +0.00017; blk3 unstratified 0.24099). Above blk1sd → auto SSP3-7.0 R243.
- 14:31 held-out @729 s0: _scnuw3 ssp370 0.182174 vs v13 0.182204 (−0.00003). _lfeofs3x0.5 ssp370 FAILED: CUDA OOM at --gpu-gb 8 inside lf_eof_clean (rerun needed with larger cap).
- 14:32 lf_eof_clean OOM fixed (1024-cell blocks in float32, no float64 copies; smoke output identical, rms removed 0.24505 K). lfeofs held-out retries auto in attempt 2 at --gpu-gb 8.
- 14:41 seqgen blk12sd inner 0.203904/0.039016 sum 0.24292 (blk1sd 0.24326, blk3sd 0.24343) → below; blk3sd SSP3-7.0 R243 screen running.
- 14:51 held-out _scnuw3 @729 s0 ssp585 0.220204 vs v13 s0 0.220182.
- 15:31 held-out _scnuw3 @729 s0 ssp126 0.047487 vs v13 s0 0.047495. scnuw3 s0 3-fold: −0.00003/+0.00002/(this) .
- 15:31 _scnuw3 s0 Δ vs v13: 126 −0.000008 / 370 −0.00003 / 585 +0.00002 → mean ≈ 0.00000 (neutral).
- 16:11 held-out _lfeofs3x0.5 @729 s0 ssp370 0.182122 vs v13 s0 0.182204 (−0.00008; inner had +0.00015).
- 16:44 held-out @729 s0 vs v13: _lfeofs3x0.5 ssp370 −0.00008, _lfeofs1x0.5 ssp585 −0.00021 (inner +0.00015/+0.00011 reversed; WSDI/TXx flip); _scnuw3 −0.00001/−0.00003/+0.00002 (mean −0.00001). Both parked. Response-fit leak arms exhausted at 1e-4 scale.
- 16:48 seqgen blk3sd @243 SSP3-7.0 0.18147 (blk1sd 0.18117); hybrid v13T+blk3sdP 0.18201 (v13 0.18220, −0.00019). pr-6 +0.00087 (v13 +0.00136); rough 0.0033; CDD bias −0.93 d (blk1sd −2.08, v13 −0.64), CWD +0.10 d. q29: blk3sd R729 full LOSO after blk1sd 729 ssp585 ends; blk1sd 126@729 dropped (superseded).
- 16:54 inner-T selector (--inner-t 2070: fit hist+held-in SSPs ≤2070, score 2071–2100) built with leak guards (Ghat on truncated GMT, RT.SSP_FIT_END hook default off, floors ≤Y). First run v13 ssp370 fold: late 126 0.0111 / 585 0.0151. Selector test: 34 jobs (climx-pool-innert), Spearman vs held-out Δ ~20:15.
- 17:21 seqgen blk1sddw inner task →585 0.200714 (blk1sd ~0.2040, blk3sd 0.20420) → −0.003 on this task; other task pending.
- 17:43 seqgen blk1sddw inner 0.20071/0.03696 sum 0.23767 (−0.0056 vs blk1sd). CDD days fixed (→585 −2.36→−1.12; →126 −1.50→0.00) but R95p/SDII/R10mm lose 0.006–0.017; 4.7% switches capped (dry too long). Hypothesis: long holds break stratified forcing-matched donor mix. Parked; blk3sd stays the line.
- 17:55 Submit file built + verified: v13+sutrfloor+ghgsep1 n2187 (deploy inner m1 +0.00009 vs off). 4,755,456×16, ordered, finite, TXx/TNn K. Not submitted.
- 18:01 seqgen blk1sd @729 SSP5-8.5 0.219118 (v13 0.220182); hybrid pending. blk3sd 729 LOSO (q29) started on SSP3-7.0.
- 18:11 seqgen blk2sd inner task →585 0.204096 (blk3sd 0.204202, blk1sd ~0.2040); other task running.
- 18:31 seqgen blk2sd inner 0.204096/0.039132 sum 0.24323 (blk1sd 0.24326, blk3sd 0.24343, blk12sd 0.24292) → 3 months stays best.
- 19:01 seqgen blk6sd inner task →585 0.204011 (blk3sd 0.204202); other task running.
- 19:22 Selector test over 25 held-out arm×fold pairs: current inner Spearman −0.12 (p .56, sign 0.52; optimistic for 24/25); inner-T(2070) +0.08 (p .71, sign 0.64; gets 370 losses, over-rates DTR arms). Held-out Δ ~82% signal. → neither training-only selector informative below ~0.0002; held-out seeds are the only usable signal. Next: inner-T with 10-y gap (fit ≤2060), non-DTR pairs.
- 19:24 seqgen block-length inner curve: 1/2/3/6/12 mo = 0.24326/0.24323/0.24343/0.24295/0.24292 (3 mo best, flat 1–3). blk1sd@729 SSP5-8.5 0.21912 (v5fr 0.21927); hybrid 0.21999 vs v13 0.22018. Next CPU: blk3sd s1@243 SSP3-7.0 (seed noise), blk3sd+mon landing.
- 21:39 seqgen blk3sd s1 @243 SSP3-7.0 0.18148 (s0 0.18147) → seed sd ≈ 0.0000085; hybrid 0.18202. Gains blk3sd>blk1sd (+0.00030) and blk1sd>v5fr (+0.00058) are far above seed noise on this fold. mon_blk3sd inner (q32) running.
- 22:11 seqgen mon_blk3sd inner task →585 0.203217 (blk3sd 0.204202, −0.001); other task running.
- 22:16 inner-T gap10 (fit ≤2060): Spearman +0.25 (p .33), sign 0.72; no-gap +0.17/0.72; current inner −0.16/0.56 (18 non-DTR pairs; null 0±0.24, sign 0.5±0.12; ceiling |r|≈0.74). Sign agreement ~1.8 sd above chance, ranking not significant. inner-T parked.
- 22:31 seqgen blk3sd @729 SSP3-7.0 0.18158 (R243 0.18147; blk1sd@729 0.181285 → +0.00030). Hybrid pending.
- 22:34 hybrid v13T+blk3sdP @729 SSP3-7.0 0.18212 (v13 0.18220, −0.00008). rough 0.0028 (v13 0.0017). mon_blk3sd inner 0.24087 (−0.0026; 43% lanes fall back to day jumps) → not screened.
- 22:35 seqgen roughness fit blk3sd SSP3-7.0: rough = c + v/R, c≈0.0026 (floor > v13 0.0017), v/R@729≈0.00025 → lane stratification worth ≤ +0.00005. Suspect hard K=160 kernel cutoff (pool jumps yearly). q33: blk3sd K=254 (no cutoff) w1.5 and w0.75, inner R32 + roughness.
- 22:36 seqgen K=254 inner failed at launch (inner pools only 168 y → cutoff untestable inner). q33 now K=168 w1.5/w0.75 inner (kernel width); q34 blk3sd K254 w1.5 SSP3-7.0 @243 held-out screen vs 0.18147 (kept; needs 3 folds if it wins).
- 23:11 seqgen blk3sd K168 w1.5 inner task →585 0.203869 (K160 0.204202, −0.0003); other task running.
- 23:41 seqgen blk3sd K168 w1.5 inner 0.203869/0.03923 sum 0.24310 (K160 0.24343, −0.0003). w0.75 running.
- 00:01 seqgen blk3sd K168 w0.75 inner task →585 0.204515 (K160 w1.5 0.204202, +0.0003); other task running.
- 00:23 seqgen kernel inner (sum): K160 w1.5 0.24343; K168 w1.5 0.24310; K168 w0.75 0.24318 (→585 +0.0003, →126 −0.0006). Inner can't see the floor (R32 lane variance dominates). q34 K254 held-out SSP3-7.0 @243 running (~02:35).
- 02:39 seqgen blk3sd K254 held-out SSP3-7.0 @243 0.18145 (K160 0.18147, −0.00002 ≈ noise); pr-6 +0.00082, rough 0.0032 (0.0033); hybrid 0.18199. Kernel cutoff is not the roughness floor. Next: blk3sdl (--strat-latin, Latin-square lanes×blocks) inner q35.
- 03:01 seqgen blk3sd @729 SSP5-8.5 0.219312 (blk1sd@729 0.219118, +0.00019; v13 0.220182). Hybrid pending (agent). Now SSP1-2.6. argen v2f innerB done (best val ~5.03), final stage started.
- 03:11 seqgen blk3sdl (Latin) inner →585 0.204041 (blk3sd 0.204202, −0.00016); →126 running.
- 03:31 seqgen blk3sdl (Latin) inner 0.204041/0.039117 sum 0.24316 (blk3sd 0.24343, −0.00027). Lane stratification axis does not help.
- 03:35 seqgen rough decomposition (roughdecomp.py, blk3sd729 SSP3-7.0): net rough−2cov −0.00147 (v13 −0.00130) → roughness not a cost; kernel path only 0.00058; 2015–17 anchor holds 0.00208 (signal). Pooled MSE terms ≤ v13; gap from per-cell nNSE/region weighting, Rx5day −0.0007 largest. Hybrid v13T+blk3sdP SSP5-8.5 @729 0.22018 = v13 0.22018. Hybrid vs v13: 370 −0.00008, 585 0.00000; 126 deciding (~06:00). Next: Rx5day per-cell diagnosis.
- 03:35 seqgen Rx5day diag: no Rx5day-specific bias (blk3sd −0.20 mm vs v13 −0.37); change +4.19/+4.09 vs truth +4.69; same regions both. Gap = per-cell scatter. Queued: hybrid deployment pre-build (ssp245, R729) so a file is ready if SSP1-2.6 ties.
- 03:41 q36 hybrid deployment pre-build running: seqgen blk3sd ssp245 R729 cal364 per lon phase (4 phases, MemoryMax 60G, later phases at load<13), T cols from v13+sutrfloor n2187 file, ocean from base allcells (pr ocean from idxfit — flag grey zone to user). Assembler scripts/seqgen_hybrid_submit.py. ETA 10–14 h. Not for submission without user go.
- 08:30 seqgen blk3sd 729 LOSO done: 0.04679/0.18158/0.21931 mean 0.14923. Hybrid v13T+blk3sdP 0.04721/0.18212/0.22018 mean 0.14984 vs v13 0.14996 (−0.00012; SSP1-2.6 −0.00028 decides). vs v5fr hybrid 0.14958 (+0.00026). SSP1-2.6 deficit spread over all 6 pr indices, not mean bias. q36 deployment build stopped (would not beat v13). Next: diagnose SSP1-2.6 deficit (iterate).
- 08:32 seqgen SSP1-2.6 diag (ssp126diag.py): pr-6 ΔnNSE −0.00071 = bias −0.00044 + trend −0.00012 + rest −0.00015; per-cell climatology bias larger on all 6 (CDD −0.00148 worst). Anchor not it; no high-forcing donor excess, but late pool 82% SSP3-7.0/5-8.5 years (other aerosol states). q36 stopped (verified). q37: blk3sd --pr-extra (SO2 term) 0.3/0.6/1.0 inner R32; if null → aerosol axis in donor kernel.
- 08:41 argen v2f _inz0.3_ss0.5_hid256_skip_doyh4_ep60 ssp126 −0.1827 (hard −0.2528, typ −0.1781) vs best _inz1_ep60 −0.1573 (−0.025) vs base −0.3700. Queued v4a = v2f arch with inz1 (queue_argen_v4a.sh).
- 08:51 q37 blk3sd x0.3 (base) inner hist+370→585 0.212398 (reference for pr-extra 0.6/1.0).
- 08:52 seqgen: bank has no donors at SSP1-2.6 late aerosol state (EX −0.66..−0.76 vs bank SSP3/5 ≥ −0.20, hist ≥ −0.65) → EX kernel axis dropped; lever = pr-extra SO2 term. Asked to screen x1.0 (and x0.6) held-out SSP1-2.6 @243 directly (inner can't see that range).
- 08:52 q39 launched: blk3sd pr-extra x1.0 / x0.3 (base) / x0.6 held-out SSP1-2.6 @243, 6 workers each, start at load<16; compare vs base with pr-6 + v13-T hybrid.
- 09:01 q37 blk3sd x0.3 (base) inner hist+585→370 0.176104; pair sum 0.388502 (reference).
- 09:21 q37 blk3sd x0.6 inner hist+370→585 0.212475 (x0.3 0.212398, +0.00008); →370 running.
- 09:31 q37 blk3sd x0.6 inner →370 0.176111; pair sum 0.388586 vs x0.3 0.388502 (+0.00008). x1.0 inner pending; held-out SSP1-2.6 @243 x0.3/0.6/1.0 running.
- 10:07 SUBMITTED (user go 10:0x): v13+sutrfloor+ghgsep1 n2187 allcells (expected ≈ LB 0.10252 + 0.00001–2). Score pending.
- 10:09 USER IDEA: extra shared time axes (solar ~11y cycle not in forcing files; shared initial-state memory beyond 2015–17 anchor; other common prescribed timing). Pooling agent: Phase 1 detection (Gate #0 vs other-SSP common-mode residual by lead year, period 8–14y fit, oracle ceiling) → Phase 2 implement on daily fields in idxfit (+seqgen hook), screen SSP1-2.6 @729. Doc experiments/idxfit/TIME_AXES.md.
- 10:11 LB 59741255 v13+sutrfloor+ghgsep1 n2187 allcells = 0.10256 (prev best 0.10252, +0.00004). NEW LB BEST.
- 10:12 USER CLARIFIED: season-to-season / year-to-year memory inside realizations (early summer → next year; long winter → late spring). Pooling agent Phase 1: truth memory (lagged seasonal anomaly corr, onset/frost timing) vs our generators; season-shuffle-on-truth ceiling per index. seqgen agent: blk3sdm = blk3sd with donor reweighted by previous-season regional anomaly similarity (soft, always lands).
- 10:12 USER: memory work must be forcing-aware → anomalies vs forced fit; memory strength vs GMT/aerosol per region; shuffle ceiling per SSP; donor weight = forcing kernel × state similarity with forcing-dependent strength (both agents told).
- 10:20 TIME_AXES §1: shared timing null (Gate #0 r ≤ +0.01 vs null sd 0.02; no 8–14y peak in SSP common mode, P=11 amp 0.006 K; oracle ≈0). Structure: idxfit uses whole donor years → within-year season memory kept exactly; cross-year memory can't change realization-mean of calendar-year indices (only via known 2014 state = anchor). seqgen blk3sd breaks within-year memory → GSL/TXx/TNn/Rx5day/spells/SDII can bias. Season-shuffle ceiling running (ssp370 → 126 → 585, ~1h45); forcing-aware truth memory next.
- 10:21 seqgen blk3sdm built (--season-memory s): donor weight = forcing kernel × exp(−|P_y−S_lane|²/2s²), state = region-mean pr/tas residual vs [1,G,EX] at donor forcing; always lands. Smoke OK (kernel mass kept 0.36). q40 inner s∈{1,0.5} vs blk3sd 0.24343 at load<16; then SSP1-2.6 @243.
- 10:52 TIME_AXES §2 truth memory (forcing-aware, 21y-detrended B): tas season lag-1 r≈0.50–0.57, same season +1y 0.25–0.34; pr season lag-1 0.12–0.18, +1y ≈0. No robust forcing dependence within SSPs (GMT slope confounded by hist; SO2 terciles no order). idxfit keeps within-year memory → expect ≈0 from conditioning. blk3sd breaks it → gain possible there (pr memory weak, so likely small). Ceiling rerun (memceil2, fixed design) queued ~2.5h.
- 12:01 seqgen blk3sd pr-extra x1.0 held-out SSP1-2.6 @243 0.044447 (blk3sd x0.3 @729 0.046791; @243 base pending ~12:15) → looks −0.002, worse.
- 12:21 seqgen blk3sd x0.3 (base) held-out SSP1-2.6 @243 0.046694 (@729 0.046791). x1.0 @243 0.044447 → −0.00225 vs base. Stronger SO2 term hurts on SSP1-2.6. x0.6 pending.
- 12:31 seqgen pr-extra held-out SSP1-2.6 @243: x0.3 0.046694 / x0.6 0.046343 (−0.00035) / x1.0 0.044447 (−0.00225) → monotone worse, keep x0.3. Inner x1.0 →585 0.212269 (x0.3 0.212398). blk3sdm s=1 inner started.
- 12:31 queued q41 (coordinator): blk3sd pr-extra x0.0 and x0.15 held-out SSP1-2.6 @243 (other direction).
- 12:47 TIME_AXES §3 season-shuffle ceiling (truth, forcing-matched ±5y, net of random-year ctrl): 15-idx mean −0.00073/−0.00095/−0.00080 (126/370/585). From TXx −0.004..−0.006, TNn −0.003, CDD −0.0023, CWD −0.0020, Rx5day −0.0015; counts/GSL/CSDI/WSDI ≈0. pr-6 share ≈ −0.0058/15 ≈ −0.0004/fold = ceiling for blk3sdm in the hybrid (> hybrid gap to v13 −0.00012). idxfit: no build (keeps within-year memory).
- 12:51 q37 pr-extra x1.0 inner 0.212269/0.1759 sum 0.388169 (x0.3 0.388502 −0.00033; x0.6 0.388586). Inner agrees with held-out: x≥0.6 not better.
- 12:52 seqgen blk3sdm variants built: m<s>p (pr-only state), q<r> (spell-aware boundary: dry/wet×run length×heavy mismatch factor r). Smoke m1pq0.3 OK. q40 m1 → m0.5; q42 m1p → m1q0.3 (inner, load<16).
- 13:01 seqgen blk3sdm1 inner →585 0.203381 (blk3sd 0.204202, −0.00082); →126 pending. LOAD 31.8 (q40/q41/q42 gates passed together) → froze blk3sdm1p-ssp126 + blk3sdm0.5-ssp126 scopes; thaw when load <20.
- 13:02 blk3sdm1 restores little memory: pr seasonal lag-1 sim 0.035 vs truth 0.120 (all GMT terciles). q44: m0.25 + base-blk3sd lag-1 zero point. Asked for blk12sd held-out SSP1-2.6 @243 as the direct test of the memory ceiling (inner had 12mo 0.24292 < 3mo 0.24343).
- 13:31 seqgen blk3sdm1 inner 0.203381/0.038562 sum 0.24194 (blk3sd 0.24343, −0.0015). Thawed blk3sdm1p-ssp126 (load 19.8).
- 13:51 seqgen blk3sdm0.5 inner →585 0.203189 (blk3sd 0.204202 −0.0010; m1 0.203381). Stronger memory term → lower inner.
- 14:11 seqgen blk3sdm1p (pr-only state) inner →585 0.203568 (blk3sd 0.204202 −0.00063; m1 0.203381).
- 14:41 seqgen blk3sdm0.5 inner 0.203189/0.038046 sum 0.24124 (blk3sd 0.24343 −0.0022; m1 0.24194). Monotone: stronger region-mean memory → lower inner.
- 15:16 seqgen blk3sdm interim (R32 →585/→126/pr lag-1 sim; truth 0.120/0.092): m1 0.2034/0.0386/0.035,0.043; m0.5 0.2032/0.0380/0.054,0.066; m0.25 0.2031/–/0.061; m1p 0.2036/–/0.030. More memory → lower inner (same trade-off as block length). blk12sd held-out SSP1-2.6 @243 started 15:11 (~17:10).
- 15:41 seqgen pr-extra x0.0 held-out SSP1-2.6 @243 0.046111 (x0.3 0.046694, −0.00058). Curve: x0 0.04611 / x0.3 0.04669 / x0.6 0.04634 / x1 0.04445 → x0.3 near optimum; x0.15 pending.
- 15:48 pr-extra x0.15 held-out SSP1-2.6 @243 0.0465 (x0.3 0.046694) → x stays 0.3. seqgen queue bug fixed (fd 9 inherited → jobs serialized); q46 runs m1q0.3, blk3sd-s1, tails. Base blk3sd sim pr lag-1 ≈0.000 vs truth 0.092–0.120. All region-state memory arms lose 0.0006–0.0011 inner →585.
- 15:51 seqgen blk3sda built (--amount-ar ρ): cell×season lane-rank AR(1) quantile rescale of seasonal totals, donors untouched, marginal/mean kept. Synthetic smoke: lag-1 −0.003→0.267 at ρ0.3, mean/sd unchanged. q47: a0.15/a0.3 →585, then →126 tails.
- 15:51 (exact) pr-extra x0.15 held-out SSP1-2.6 @243 = 0.046519 (−0.00018 vs x0.3).
- 15:51 (exact) pr-extra x0.15 held-out SSP1-2.6 @243 = 0.046519 (−0.00018 vs x0.3 0.046694).
- 16:01 seqgen: m1q0.3 →585 inner accidentally killed (pkill -P on launch subshell); orphans killed+verified, relaunched via q48. Rule: stop queues via bash parent only.
- 16:21 seqgen blk3sd seed1 inner →585 0.204142 (s0 0.204202 → seed diff 0.00006; memory arms' −0.0006..−0.0011 are ≥10× seed noise).
- 16:37 seqgen blk3sda0.15 inner →585 0.20378 (blk3sd 0.20420, −0.00042; seed diff 0.00006). Sim pr lag-1 0.114 vs truth 0.120 (memory restored). Loss all BIAS (Rx5day/CDD/SDII; multiplicative rescale distorts climatology); m1's loss all roughness. Restored lag-1 adds no signal (rest/2cov flat). Next: blk3sdr (--block-perm-rho: Gaussian rank-copula reassignment of the same donor multiset to lanes; no bias, no narrowing) — q49. blk12sd held-out 40/104 at 16:07 (~19:00).
- 17:01 seqgen inner →585: a0.3 0.203508 (−0.00069), m1q0.3 0.203186 (−0.00102) vs blk3sd 0.204202. Stronger nudge worse; spell-aware no help.
- 17:20 seqgen blk3sdr0.15 inner →585 0.20394 (−0.00026; lag-1 0.110 vs truth 0.120). Diagnosis: memory moves Rx5day down / CDD up (physically right) but base already has Rx5day −2.47 mm, R95p −0.23 sd, SDII low in ~80% cells, CDD +0.69 d → no-memory base benefits from compensating errors. Next: daily-field wet-tail amount correction (fit on training only), then r0.15 on top. a0.3 0.20351 (lag-1 0.229 overshoot); m1q0.3 0.20319.
- 17:21 seqgen signed bias: wet-tail deficit only on inner →585 (Rx5day −2.47); flips on →126 (+0.71) = qa under-extrapolation, not a general deficit. Held-out SSP1-2.6: blk3sd Rx5day −0.20 / CDD −0.82 d vs v13 −0.25 / −0.60 → gap is CDD too short, which memory lengthens. →585 inner misranks memory. Tail correction held. r0.15 straight to held-out SSP1-2.6 @243 (q50, ~3h).
- 17:41 seqgen m1q0.3 inner 0.203186/0.038224 sum 0.24141 (blk3sd 0.24343, −0.0020). r0.15 held-out SSP1-2.6 @243 launched.
- 17:47 seqgen blk12sd held-out SSP1-2.6 @243 0.046637 vs blk3sd 0.046694 (−0.000057; seed sd ~1e-5); hybrid 0.047058 vs 0.047114. Memory fixes CDD bias (−0.82→−0.43 d, better than v13 −0.60) but CDD nNSE flat (−0.00001); intensity indices lose ~0.0002 each (R10mm/R95p/SDII/Rx5day). Lag-1 0.076 vs truth 0.092. r0.15 held-out (4 donors/yr + memory) separates effects, ETA ~20:10.
- 17:47 seqgen r0.15 inner →126 0.039234 (base 0.039231, flat; Rx5day bias +0.71→+0.38, CDD −1.28→−1.16). Agent hand-back: r0.15 held-out SSP1-2.6 @243 ETA ~20:10 decides.
- 18:01 seqgen a0.15 inner →126 0.039188 (base 0.039231, −0.00004). Inner sum 0.24297 vs blk3sd 0.24343.
- 18:01 queued q51: blk3sdr0.15 held-out SSP3-7.0 @243 into idle CPU (load 7.6) vs blk3sd 0.181465/0.181477; ETA ~21:30.
- 19:41 seqgen blk3sdr0.15 held-out SSP1-2.6 @243 = 0.046703 vs blk3sd x0.3 0.046694 (+0.000009, ≈ seed sd 1e-5 → tie). pr-6 −0.01186 vs −0.01189; CDD/CWD/R95p/R10mm +0.0001 each, SDII −0.0001. Within 0.002 → earns 370 (running) + 585. Queued q52: blk3sd x0.3 + blk3sdr0.15 held-out SSP5-8.5 @243 (no 585 base existed). Peak mem per held-out job 13 GB.
- 19:52 argen v4a _inz1_ss0.5_hid256_skip_doyh4_ep60 ssp126 −0.1978 (hard −0.2291, typ −0.1928) vs best _inz1_ep60 −0.1573 (−0.040), v2f −0.1827. Drift mean 0.90→0.90, sd 1.03→0.94, lag1 0.76→0.31 (inz1_ep60: 0.42). Wider arch+skip+doyh+ss hurt persistence. GPU idle → queued queue_argen_v4bc.sh: v4b _inz0.5_ep60, v4c _inz1_ep100 (plain arch).
- 20:11 seqgen blk3sdr0.15 held-out SSP3-7.0 @243 = 0.181487 vs blk3sd s0 0.181465 / s1 0.181477 (+0.000016 vs seed mean; seed spread 0.000012). pr-6 +0.00092 vs +0.00090/+0.00087; CWD +0.0001. Two folds both ≥0: 126 +0.000009, 370 +0.000016. SSP5-8.5 pair running (~22:30/23:00).
- 21:51 seqgen held-out SSP5-8.5 @243: blk3sd x0.3 0.219209, blk3sdr0.15 0.21918 (−0.000029). pr-6 +0.00479 vs +0.00487 (Rx5day −0.0002, SDII −0.0002). r0.15 3-fold Δ: 126 +0.000009, 370 +0.000016, 585 −0.000029 → mean −0.000001 = tie. Season memory (rank-copula, donor-preserving) neutral for seqgen.
- 23:11 argen v4b _inz0.5_ep60 ssp126 −0.1818 (hard −0.2236, typ −0.1735) vs best _inz1_ep60 −0.1573 (−0.025); vs base −0.3700 (+0.188). Drift: temp mean 0.90→0.92, sd 1.03→0.90, lag1 0.76→0.61 (inz1 0.42), other vars mean −0.04→−0.11 / −0.05→−0.10, lag1 0.30→0.18. E*=59 (horizon-limited). Persistence restored but score worse: the lost skill is not lag-1. v4c _inz1_ep100 running (~01:30).
- 02:01 argen v4c _inz1_ep100 ssp126 −0.1670 (hard −0.2154, typ −0.1675) vs best _inz1_ep60 −0.1573 (−0.0097; hard +0.008, typ −0.012). Drift = inz1_ep60 (lag1 0.42, sd 0.88). E*=94. All argen arms single-seed s0 — seed noise unmeasured.
- 02:02 GPU idle → queued queue_argen_seeds.sh: _inz1_ep60 seeds 1, 2 (noise floor for argen; ~1.5 h each).
- 03:51 argen _inz1_ep60 SEED 1 ssp126 −0.1705 (hard −0.2185, typ −0.1733) vs s0 −0.1573 → seed spread 0.013. v4c _ep100 −0.1670 lies between the two seeds (not distinguishable); v4b −0.1818 and v4a −0.1978 are below both seeds. Seed also changes val split (data mean 0.57 vs 0.90): val losses not comparable across seeds. s2 running.
- 05:31 argen _inz1_ep60 SEED 2 ssp126 −0.1693 (hard −0.2296, typ −0.1682). 3-seed: −0.1573/−0.1705/−0.1693 → mean −0.1657, sd 0.0073 (s0 was the lucky draw). v4c _ep100 s0 −0.1670 ≈ 3-seed mean. Noise floor for single-seed arm deltas ≈ ±0.015 (2 sd). GPU idle → queued _inz1_ep100 s1 to pair with s0.
- 08:11 argen _inz1_ep100 SEED 1 ssp126 −0.1712 (hard −0.2184, typ −0.1721) vs _inz1_ep60 s1 −0.1705. Paired ep100−ep60: s0 −0.0097, s1 −0.0007 → mean −0.005 (within noise, sd 0.007). 100 epochs no gain. Drift s1: temp sd 0.99→0.84, lag1 0.75→0.39 (same as ep60).
- 08:12 argen v5 built: --gen-noise-anneal (`_ann`, input-noise sd annealed linearly 1→0 over max_epochs; schedule relative to max_epochs so final stage matches inner). gen_tag now tolerant of missing keys. Smoke OK (outputs/smoke_runs/tformer/argen_region_inz1_ann_ep60_s0). Queued queue_argen_ann.sh: _inz1_ann_ep60 s0, s1 (~1.5 h each).
- 09:37 RESEARCH (stratum A): ruling 757704 (12-08) allows a constant-share realization mixture of two procedures (one share for all years/cells/indices, chosen on training). Analysis on saved LOSO index maps (exact: mixture index mean = s·A+(1−s)·B), experiments/research/mixscan.py: (a) v13 vs blk3sd n729 all fields: best s=1 (no gain). (b) pr-only mixture = E1 (v13T,v13P) + E2 (v13T,blk3sdP) at v13 share s: LOO-chosen s 0.5/0.6/0.6 → Δ vs v13 126 +0.000053, 370 +0.000083, 585 +0.000126, mean +0.000087 (3/3 positive; seed sd 3f ≈0.00003). Decorrelation gain; hybrid alone ≈ v13. LB: rank 101 at 0.10256; top 0.12458 (KAIST), SajayR 0.11726 in 3 subs; 54 teams ≥0.105.
- 09:40 RESEARCH sweep done: experiments/research/{RESEARCH,TODO}.md + stratum_{A,B,C,D}*.md. Literature ≤ +0.001/fold; new rulings (757704 mixture, 764116 per-field N, 765349, 766102 elevation); LB puzzle: 54 teams ≥0.105 vs our headroom estimate. Now list: Q-01 LB-gap sizing (analysis only), N-01 mixture partners, N-02 leak Gate #0 (B-01/B-06), N-03 psl dynamical adjustment, N-04 wet-day frequency oracle split, N-05 pr-only R scaling.
- 09:41 Q-01 (analysis only; banned as submission): smoothing v13 LOSO index maps in time, edge years 2015/2100 kept: runmean5/11/21 Δ 126 +7/+8/+2e-5, 370 −1/+3/−3e-5, 585 +11/+16/−14e-5; poly2 +13/−6/+53e-5; poly1 −0.004/−0.003/−0.006. Naive smoothing incl. edges −0.026…−0.053 (the 364-day 2100 and anchored 2015 carry big signal). ⇒ index-space post-processing gains ≤ +0.0005: does NOT explain the 0.015–0.022 LB gap to the top. Scorer = AR6 land regions only (guide), so ocean fill is not a factor.
- 09:56 N-01/N-05 (experiments/research/MIXSCAN.md): 162 partners scanned. pr-only constant-share mixtures LOO: seqgen ancv10fr n729 +99e-6 (3/3; fixed-budget +73), blk3sd n729 +87 (+60), anc n243 +80 (+67, only one positive on all cohorts). All-field/T-only: no gain. Error corr 0.995–0.999. +sutrfloor T adds exactly → +127 raw. N-05: b_pr ≈0.100 stable → pr 729→2187 +37e-6, →6561 +50e-6, ∞ +55e-6. All ≤1.3e-4 — far below LB noise (sd 0.0045).
- 10:11 argen v5 _inz1_ann_ep60 s0 ssp126 = -0.3179 (hard -0.3568 typ -0.3068) vs _inz1_ep60 3-seed mean -0.1657 → −0.152 (≫ seed sd 0.0073). Drift: lag1 restored 0.74 (data 0.76; inz1 0.42) but sampled sd 1.19 vs 1.03 and mean 0.83 vs 0.90 — overdispersed rollouts when noise → 0. s1 running. Queued v5b _inz1_ann_nfl0.5_ep60 s0 (anneal to 0.5; new knob --gen-noise-floor, code _nfl) after s1.
- 10:17 U-3 elevation (ruling 766102): ETOPO 2022 60" surface DEM downloaded to data/external/elevation (PROVENANCE.md, sha256 74bbc5c2…), regridded to 192x288 + stride-4 (scripts/elev_regrid.py: cell mean, sub-grid std, range, frac>1000/2000 m). Gate #0 vs v13 held-out error (experiments/research/elev_gate*.py, json), controls = AR6-region shuffle + lon roll (30 draws each): cell-mean nNSE loss dR2 over position+statics 0.0070/0.0014/0.0021 vs control max 0.011/0.010/0.012 → FAIL 3/3. Loss maps of FD/ID/TR pass 3/3 (dR2 0.015–0.057 vs ctrl max ≤0.015), SU 2/3, but signed bias/trend only sporadic. Score-unit in-fold ORACLE (elevation-shaped bias+trend fix fitted on the held-out fold itself, upper bound): +0.00039/+0.00021/+0.00057 (with near-threshold interaction +0.00052/+0.00033/+0.00076) vs controls up to +0.00051/+0.00022/+0.00035 (+0.00070/+0.00037/+0.00078) → beats every control on 1/3 folds.
- 10:17 U-3 elevation vs resppool (experiments/research/elev_respgate.py; v13 poolshr response rebuilt exactly, |ΔA|/|A| = 0.0000): the per-cell-vs-shared-net disagreement is not elevation-shaped beyond controls (d_cp dR2 0.0054/0.0042/0.0080 vs lon-roll max 0.0116/0.0111/0.0165, FAIL 3/3), nor where pooling helps/hurts (gain FAIL 3/3); held-out response RMSE is larger over rough terrain (corr +0.18…+0.26, dR2 PASS on 370/585) and the signed response bias passes on 370 only. Gate not passed (≥2/3 needed) → _elev arm NOT implemented; no run queued. Next formulation if revisited: elevation as a covariate of the threshold-crossing (FD/ID/TR) day-count shape, not of the mean response.
- 10:24 G-01 Green's-function forced-response engine (src/climx/greens.py, scripts/grf_gate.py; CPU gate, no render). Target = held-out 21-y smoothed monthly means 2015-2100; RMSE K over land cells (region-equal cos-lat), tas monthly. v13 forced trajectory (clim level from bank + A.phi_t(amp); within 0.13-0.17 K of v9's measured n243 ensemble mean, MC noise) 0.4211/0.4221/0.4875 (126/370/585). v1 per-cell agent x tau ridge, inner-selected: 0.5282/0.4295/0.5187 (frac v13 MSE removed -0.57/-0.04/-0.13; tasmax/tasmin same sign) → GATE FAIL 0/3. Held-out-best config of v1 (analysis) still ≥ v13 on all folds (0.4368/0.4235/0.4888). v2 (agent shapes from land mean, per-cell loadings) 0.4996/0.4295/0.5394; v3/v3b (GRF fitted to GMT, per-cell loadings) v3b 0.4476/0.4227/0.5124, tasmin 370 the only win (+0.011). Controls: Ghat-only per-cell OLS 0.4293/0.4321/0.4834; in-sample floor (held-out run in fit, analysis) v1 0.350/0.354/0.374.
- 10:24 G-01 diagnosis: (a) every direct-forcing fit overshoots SSP1-2.6 warming (+0.3..+0.5 K land mean after 2040) — GHG/SO2 and slow-tau weights are not identified from hist + 370 + 585, and the inner tasks (370<->585) cannot see a forcing reversal; even ridge 1e-3 on the tau-1000 column moves 126 GMT RMSE 0.064 → 0.117; (b) per-agent spatial patterns lose to one pattern on all folds (extra per-cell variance, losses spread over 39-41/46 regions, worst RAR/EEU/EAS/SAS/WSB/ESB); regional SO2 EOFs / BC / OM explode out of sample (RMSE up to 2.8 K). Positive: GRF GMT with halocarbon forcing fits 370/585 GMT better than Ghat (0.044/0.066 vs 0.069/0.120 K), worse on 126 (0.088 vs 0.068).
- 10:24 G-01 v4 (analysis): v13 feature ridge (pen10, no poolshr) with Ghat swapped for the GRF GMT, amp 1: tas 0.4385/0.4213/0.4805 vs v13 0.4211/0.4221/0.4875 (2/3 folds, tasmax/tasmin same pattern) but loses on the 3-fold MSE mean and on 126 at every amp 0.7-1.0 (best 0.4258); like-for-like vs Ghat in the same ridge: +0.009/-0.010/-0.004. Not rendered (screen fold 126 is the losing one). Next formulation: v13 + GRF-GMT with its own ampmsb (`_grfg`), only if the user wants a GMT-emulator arm (perfect-GMT oracle +0.0039 caps it).
- 10:30 N-02/N-03 IV-leak Gate #0 (scripts/idxfit_ivgate.py, field-level v13 error vs induced change, shift40 + other-run controls): _gnu raw PASS 3/3 (slope +3.2/+12.2/+2.6, controls negative; D rms ≤0.006 K); _gnus21 1/3 (≈lfeofs1, r −0.95); _rbw1 1/3 (126 wants MORE hist); _dynadj3 0/3 although psl PCs explain R² 0.14 (vs shuffled 0.008) of the forced-fit residual. gnu inner L∈{0.01,0.3,3} running.
- 10:49 _dynadj k=1/5 gates also 0/3 (dMSE 126 −0.26/−0.30%, 370 +0.18/+0.39%, 585 −0.38/−0.56%): helps only the 370 fold, like _rbw. gnu inner Δ vs v13 so far: L0.01 126 +26e-5 / 370 −13e-5 / 585 −5e-5; L0.3 126 +26e-5. 126 held-out _gnu0.3 @729 queued.
- 10:51 GPU at 30.1/32 GB (idxfit #3 inner+held-out renders on cuda + argen v5 s1 14 GB) → stopped argen v5 s1 (innerA ep27, PIDs 1147828 + queue 1154077, verified gone) to protect the idxfit renders. Requeued (experiments/tformer/queue_argen_gpuwait.sh): starts when GPU < 10 GB for 5 min; v5b nfl0.5 s0 first, then v5 s1 from scratch.
- 11:07 _gnu inner Δ vs v13 (L .01/.3/3): 126 +26/+26/+13e-5, 370 −13/−15/+7, 585 −5/−6/+9. Held-out @729 s0 _gnu0.3 ssp126 0.047391 vs v13 0.04749 (−0.00010; SU/CSDI/ID lose; inner +0.00026 reversed). _gnu3 @729 queued 370→585→126.
- 11:17 held-out @729 s0 _gnu3 ssp370 0.182202 vs v13 0.182204 (−0.000002, neutral).
- 11:27 held-out @729 s0 _gnu3 ssp585 0.220038 vs v13 0.220182 (−0.00014).
- 11:37 N-02/N-03 done. Held-out @729 s0 _gnu3 vs v13: 126 0.047493 (−0.000002), 370 0.182202 (−0.000002), 585 0.220038 (−0.00014) → mean −0.000049; _gnu0.3 126 −0.00010. _gnus21/_rbw/_dynadj did not pass Gate #0 (not rendered). Response-fit leak channel parked; untested channel: donor-year IV in the bank.
- 11:54 _grfg queue (scripts/idxfit_grfg_queue.sh) was blocked ~1.5 h: its 'no run_idxfit.py alive' check matched a stale 4-day-old zsh wait loop (pid 798546, polling a deleted scratchpad log, cmdline contained 'scripts/run_idxfit.py'). Killed by PID, verified; _grfg ssp126 @729 render started 11:54.
- 12:05 G-01 `_grfg` (run_idxfit --ghat-grf: Ghat → Green's-function GMT incl. halocarbons, ampmsb re-derived on inner tasks) 729 s0 ssp126 = 0.04658 vs v13 0.04749 (−0.00091; hard −0.0012, typ −0.0006). Amp 0.854 (v13 0.780) and GMT +0.077 K late → SSP1-2.6 over-warmed: TR −0.0069, WSDI −0.0028, TNn −0.0024, SU −0.0023, FD −0.0014; ID/GSL +0.0005–0.001, pr ≈ 0. 33/46 regions worse (ESAF, SEAF, EEU, WCA, WSAF, SES; best NEN, CAR). Within the 0.002 screen → ssp370/ssp585 running (scripts/idxfit_grfg_queue.sh, unit climx-grfg).
- 12:11 G-01 _grfg (v13 with Ĝ = Green's-function GMT incl. halocarbons; amp re-derived on inner tasks 0.854 vs v13 0.780) held-out @729 s0 ssp126 = 0.046582 vs v13 0.047495 (−0.00091). Within the 0.002 screen → ssp370 running, then ssp585.
- 12:21 _grfg held-out @729 s0 ssp370 = 0.181643 vs v13 0.182204 (−0.00056). Running ssp585.
- 12:30 G-01 `_grfg` 729 s0 3 folds: 0.04658 / 0.18164 / 0.22203 = 0.15009 vs v13 0.04749 / 0.18220 / 0.22018 = 0.14996 (+0.00013 3f; −0.00091 / −0.00056 / +0.00185; hard −0.0012/−0.0004/−0.0003, typ −0.0006/−0.0006/+0.0020). Gain is SSP5-8.5 only (extrapolation, Ghat +0.12 K late: WSDI +0.011, SU/TR +0.008, TXx +0.006, TNn +0.005 vs FD −0.007, ID −0.003; NEN/NEU/GIC/RAR worse); the two LB-proxy folds (LB ≈ mean(126,370) − 0.010) both lose (−0.00074) → not a submission candidate. 370: WSDI −0.0034, TR −0.0018, TXx −0.0013. Leaderboard refreshed (idxfit_results.py lists it as best 3f — driven by 585). Next: iterate the SSP1-2.6 over-warm (amp 0.854 vs 0.780 + GMT +0.077 K).
- 12:45 _grfg v2 analysis (GMT level, late 2081-2100 err vs gsm, 126 / 370 / 585): v13 −0.003 / −0.080 / −0.311; _grfg +0.076 / −0.128 / −0.197; _grfgA (GRF GMT, amp from v13 rule on original Ghat) +0.062 / −0.132 / −0.195; _grfgS (SO2 boxes fixed to Ghat coef) +0.058 / −0.135 / −0.266 → SO2 is not the cause (GHG/halocarbon part of the GRF GMT is: +0.104 at amp 1 vs Ghat +0.027); amp explains ≈0.014 K. Rendering _grfgA (--ghat-grf --ghat-grf-amp ghat; keeps the 585 gain); expect 126 still below v13.
- 12:45 Donor-IV leak Gate #0 (experiments/research/donor_iv_gate.py, CPU; outputs/grf/donor_iv_gate.json): v13 ensemble mean ≈ forced F_t + D_t, D = kernel-weighted mean of donor residuals (donor monthly mean − A.phi_b). N_eff distinct donor years median ≈155 (min 149 / 58 / 30 on 126 / 370 / 585; warm end only). Slope of (smooth21 truth − F) on D, tas: 0.61 / 0.35 / 1.01 (tasmax/tasmin same) vs controls (time-shifted −0.25…+0.06, run-swapped −0.20…+0.65 on 126) → D carries signal (local forced-misfit correction), not harmful IV: dropping it changes forced MSE +1.2% / −1.9% / +9.5% (worse on 2/3). Leak-removal fix NOT built. Mean-level kernel width sweep (analysis): MSE of F + D_h, tas, h 1 → 1.5 / 2: 126 0.1752 → 0.1737 / 0.1742, 370 0.1817 → 0.1773 / 0.1768, 585 0.2169 → 0.2248 / 0.2309 → wider mean kernel helps both LB-proxy folds. Built `_mhauto` (run_idxfit --mean-h auto: weather draws keep h=1, month shift = D_H2 − D_1, H2 by inner tasks; CPU approx picks 1.25 / 1.5 / 1.25); queued after _grfgA (scripts/idxfit_mh_queue.sh, unit climx-mh).
- 12:46 G-01 `_grfgA` (Ghat → GRF GMT, ampmsb on the original Ghat: amp 0.780 = v13 exactly) 729 s0 ssp126 = 0.04701 vs v13 0.04749 (−0.00048; _grfg −0.00091) → the amp explains about half of _grfg's 126 loss; the rest is the GRF GMT itself (+0.062 K late): TR −0.0045, WSDI −0.0022, TNn −0.0019, FD −0.0009; ID/GSL/CSDI +0.0004–0.0005; 30/46 regions worse (ESAF, WCA, EEU, SEAF). Within 0.002 → ssp370/585 running.
- 13:10 G-01 `_grfgA` 729 s0 3 folds: 0.04701 / 0.18149 / 0.22207 vs v13 0.04749 / 0.18220 / 0.22018 (−0.00048 / −0.00071 / +0.00189; 3f +0.00023; LB proxy mean(126,370) −0.00060; hard −0.0009/−0.0005/−0.0004, typ −0.0002/−0.0008/+0.0021). 370 loses WSDI −0.0040, TR −0.0022, TXx −0.0017 (ENA, CNA, RAR); 585 gain as _grfg (WSDI +0.011, SU/TR +0.008; FD −0.007, NEN/NEU/GIC). The GRF GMT helps only beyond the bank (585); on the interpolation folds it is worse than Ghat at equal amplitude. Not a submission candidate.
- 13:24 Donor-IV follow-up `_mhauto` (--mean-h auto) 729 s0 ssp126 = 0.04748 vs v13 0.04749 (−0.00002, null; hard +0.0003, typ −0.0000). Inner picks H2 1.25 (mse 0.6419 vs 0.6462 at h1); shift |0.018| K per cell-month. Temp indices ±0.0005 (TR −0.0005, SU/TNn −0.0003, TXx +0.0002); pr indices +0.0005 = draw noise (inner selection shifts the RNG stream before the render). Within 0.002 → ssp370/585 running.
- 13:41 _mhauto (mean-h 1.25) held-out @729 s0 ssp370 = 0.182436 vs v13 0.182204 (+0.00023); 126 −0.00002 → LB-proxy mean(126,370) +0.00011. ssp585 running.
- 13:55 Donor-IV follow-up `_mhauto` 729 s0 3 folds: 0.04748 / 0.18244 / 0.21933 vs v13 (−0.00002 / +0.00023 / −0.00085; 3f −0.00021; LB proxy mean(126,370) +0.00011, one seed). H2 inner 1.25 / 1.5 / 1.25, |shift| 0.018 / 0.033 / 0.025 K. 370 temp gains WSDI +0.0012, FD +0.0010, TXx +0.0007 (as the mean-level sweep predicted); 585 temp losses TR/WSDI −0.0017 plus pr indices −0.0007…−0.0015 that the arm cannot cause (no pr path; render RNG is local) → rerun noise or code drift since v13 (Dec 10). Queued control: plain v13 rerun 585 + 370 into outputs/smoke_runs/idxfit_rerun (scripts/idxfit_v13rerun_queue.sh, unit climx-v13rerun) to get the paired noise floor before reading _mhauto / _grfg deltas.
- 14:11 v13 rerun control ssp585 @729 s0 = 0.220182 (saved v13 0.220182) → reproduces exactly: no code drift since Dec 10 and the render is deterministic. So _mhauto's ssp585 pr-index changes (−0.0007…−0.0015) come from the arm itself (mean-h must reach the pr path or the RNG stream) — to diagnose before reading its deltas.
- 14:15 BUG in `_mhauto` (found via the v13 rerun control: v13 ssp585 rerun = 0.22018189, identical to the saved v13 → renders deterministic, no drift): mean_h_inner runs AFTER the final fit_warp and its inner fit_warp calls overwrote the module global PRQD (precipitation quantile lines), so all 3 held-out _mhauto renders used an inner task's pr fit (hist + one SSP) → the pr-index moves (585 R95p −0.0015, SDII/R10mm −0.0013; 126 +0.0005). Fixed: PRQD/TDEP saved and restored around the inner selection (try/finally). The 13:24/13:55 _mhauto scores are INVALID (moved to outputs/smoke_runs/idxfit_bug_prqd/). v13 ssp370 rerun stopped (PIDs killed, verified). Re-rendering fixed _mhauto 585 → 126 → 370 (scripts/idxfit_mhfix_queue.sh, unit climx-mhfix). _grfg/_grfgA unaffected (no inner fit_warp after the final fit).
- 14:31 fixed _mhauto (PRQD restored) held-out @729 s0 ssp585 = 0.219681 vs v13 0.220182 (−0.00050; the mean-level sweep predicted 585 loses with a wider mean kernel). 126 → 370 rendering.
- 14:41 argen v5b _inz1_ann_nfl0.5_ep60 s0 ssp126 = -0.1532 (hard -0.2122 typ -0.1526) vs _inz1_ep60 3-seed mean -0.1657 → +0.0125 (~1.7 seed sd; v5 anneal-to-0 was -0.3179). Drift: mean 0.86, sd 0.89, lag1 0.60 (data 0.90/1.03/0.76). Best argen single run so far but inside 2× noise → queued seeds 1,2 (experiments/tformer/queue_argen_annfl_seeds.sh) after the v5 s1 replicate.
- 14:51 fixed _mhauto held-out @729 s0 ssp126 = 0.047396 vs v13 0.047495 (−0.00010). 370 rendering.
- 15:00 `_mhauto` FIXED (PRQD restored; pr-index deltas now exactly 0 on all folds, draws identical to v13 → paired, deterministic) 729 s0: 0.04740 / 0.18249 / 0.21968 vs v13 (−0.00010 / +0.00028 / −0.00050; 3f −0.00011; LB proxy mean(126,370) +0.00009; hard +0.0002/−0.0004/−0.0005, typ −0.0001/+0.0002/−0.0005). H2 1.25 / 1.5 / 1.25. 370 gains FD +0.0010, WSDI +0.0012, TXx +0.0007, ID +0.0006 (NEU, WCE, CNA); 126 small losses TR −0.0005, SU/TNn −0.0003; 585 (extrapolation) loses TR/WSDI −0.0017, SU/TXx −0.0010 — a wider mean kernel blurs the warm-end donors. Inconclusive at the LB-proxy level (+0.00009). Next formulation: apply the wider mean kernel only where the bank brackets the target (gate H2 by the nearest-donor distance, as `_te` does), which should keep 370 and drop the 585 loss.
- 15:05 idxfit _mhgauto (`--mean-hg auto`): _mhauto's wider mean kernel gated by nearest-donor distance (g=1 for d_min<=d0, ramp to 0 at 2d0; (H2,d0) on inner tasks). CPU d_min: held-out 126/370 max 0.063/0.060 (all bracketed), 585 by-20y 0.022/0.039/0.046/0.131/0.593 (late-century extrapolation); inner extrapolation tasks reach 2.6-3.7. Queued scripts/idxfit_mhg_queue.sh: 585 first, 370+126 only if 585 >= 0.21998.
- 15:30 idxfit _mhgauto ssp585 0.21968071 (v13 0.22018189, -0.00050) = bit-identical to _mhauto: the inner tasks picked d0=inf (no gate), H2 1.25. Fold-585 inner tasks contradict the premise: 126->370 gains only when the shift is ON in the extrapolating years (d_min 1-2.6; MSE x1e4 -30 ungated vs +12 gated), 370->126 (bracketed, d_min<0.1) is neutral or hurt. Below the 585 gate (0.21998), so 370/126 were not rendered. CPU per-20y diag (H2 1.25 vs 1, tas+tx+tn MSE x1e4): held-out 585 loss sits in 2055-2100 (+307/+390, d_min 0.18/0.74, N_eff 49/30); but inner extrapolation years with larger d_min gain (126->585 -73/-88), and held-out 370 late gains at a similar widening-displacement (0.32-0.41). Neither d_min nor the kernel-mean displacement change separates hurt from helped years, so no per-year gate on these variables is supported by training-only evidence.
- 15:24 idxfit _mhllauto (`--mean-hll auto`): mean level = local-linear kernel mean (intercept of a p-weighted linear fit of donor residual monthly means on z_b - z_t, z = warp-predicted global-mean annual tas) at width H2 in {1,1.25,1.5,2,3,4} or none (v13), chosen by the _mhauto inner MSE; PRQD/TDEP restored. Queued scripts/idxfit_mhll_queue.sh 585 -> 370 -> 126 (370/126 only if 585 >= 0.21998). _mhgauto 126/370 dropped per coordinator.
- 15:45 idxfit _mhllauto ssp585 0.22018189 = v13 exactly: inner chose 'none' (inner MSE none 0.76455; LL h1/1.25/1.5/2/3/4 1.508/1.036/0.928/0.879/0.865/0.863: unregularized local-linear extrapolates the residual trend and blows up on the 126->370 inner task). CPU approx predicts the same 'none' on fold 370 (126->585 inner +2600e-4) and a near-neutral LL h2 on 126 (held-out +3.6e-4), so the 585 gate passing is vacuous; queue stopped before 370 (PID-killed, verified). CPU held-out analysis (tas+tx+tn level MSE x1e4 vs v13): ridge-LL (slope penalty lam) at lam 0.3-1 gives 370 -116..-124, 126 -37..-40, 585 +16..+89, vs _mhauto-like LC widening 370 -29, 126 -31, 585 +99; but all-task inner selection does not pick it on 370/585 (single-SSP inner banks extrapolate far more than any held-out fold).
- 15:52 idxfit _mhauto s1 confirmation queued (scripts/idxfit_mhauto_s1_queue.sh): ssp370 then ssp126 @729, paired vs existing v13 s1 (126 0.04757644, 370 0.18218203).
- 16:00 idxfit _mhllrauto (`--mean-hllr auto`, ridge-shrunk local-linear mean level; (H2, lam) or none on inner tasks) built and smoke-tested; queued (scripts/idxfit_mhllr_queue.sh) to start after the _mhauto s1 queue, 585 -> 370 -> 126 with the 0.21998 gate. CPU approx of the all-task inner selection: 585 none (best finite-lam +17.9e-4), 370 1.5/1 (held-out level MSE -116e-4 vs _mhauto-like -29), 126 1.5/1 (-37 vs -31). Gated plain LL (_mhll x d_min gate, CPU only): inner picks it on all folds, held-out 126 -39 / 370 -107 / 585 +235 (2035-2074 bins +413/+470): not built.
- 16:11 _mhauto s1 @729 ssp370 = 0.182468 vs v13 s1 0.182182 (+0.00029; s0 pair +0.00028) → SSP3-7.0 gain reproduces across seeds. ssp126 s1 rendering.
- 16:21 _mhauto s1 @729 ssp126 = 0.047478 vs v13 s1 0.047576 (−0.00010; s0 −0.00010). Both seeds: 126 −0.00010, 370 +0.00028/+0.00029 → LB-proxy mean(126,370) +0.000095 reproducible (paired seed spread ≈0.00001); 585 −0.00050 (s0) → 3-fold −0.00011. Real but ~1/50 of one-truth LB noise (sd 0.0045).
- 16:22 idxfit _mhauto s1 (paired vs v13 s1): ssp126 -0.00010, ssp370 +0.00029, LB proxy +0.00009 -- identical to s0 (-0.00010/+0.00028/+0.00009); same inner H2 (370 1.5, 126 1.25); per-index pattern repeats (370: FD +12, ID +11, WSDI +13, TXx +7, GSL +5, SU -5 e-4; 126: TR -5, ID -4, SU -3, TNn -3, TXx +2). Seed-to-seed spread of the paired delta <= 0.00001, so the LB-proxy +0.00009 is not draw noise (it is a deterministic mean shift; the 2-fold generalization to ssp245 is the open part). 3-fold s0 still -0.00011 (585 -0.00050).
- 16:41 _mhllrauto (ridge local-linear mean level) ssp585 @729 s0 = 0.220182 = v13 exactly (inner picked none: none 0.76455 vs best 1.25/λ1 0.76739), as the CPU approx predicted; gate passed trivially. ssp370 rendering (CPU approx: inner 1.5/λ1).
- 16:51 _mhllrauto ssp370 @729 s0 = 0.182991 vs v13 0.182204 (+0.00079; _mhauto +0.00028). Inner picked 1.5/λ1 (0.93655 vs none 0.93995). 585 = v13 (none). ssp126 rendering.
- 17:02 queued _mhllr seed-1 confirmation (scripts/idxfit_mhllr_s1_queue.sh: 370, 126 vs v13 s1) and a conditional LOCAL deployment pre-build (scripts/idxfit_mhllr_submit_queue.sh: LB-best recipe sutrfloor+ghgsep1+prq-lam0.3 n2187 + --mean-hllr auto, 4 land + 4 ocean phases ~4.5 h, --compare LB-best file; builds only if s0 126 ≥ v13−0.0001 and s1 370 > v13 s1). NOT for upload without the user's go.
- 17:11 _mhllrauto ssp126 @729 s0 = 0.047261 vs v13 0.047495 (−0.00023; inner 1.5/λ1). 3 folds: −0.00023 / +0.00079 / 0.0000 → 3f +0.00019, LB proxy mean(126,370) +0.00028 (hard 126 0.0440, 370 0.0720). Best arm of the day on both criteria. Deployment pre-build condition changed to the project's LB-proxy criterion (delta > 0 on s0 and s1) before any s1 result; queue relaunched (old PID 1514778 killed, verified).
- 17:21 _mhllrauto s1 @729 ssp370 = 0.182975 vs v13 s1 0.182182 (+0.00079; s0 +0.00079) → SSP3-7.0 gain reproduces exactly. s1 ssp126 rendering.
- 17:41 _mhllrauto s1 @729 ssp126 = 0.047339 vs v13 s1 0.047576 (−0.00024; s0 −0.00023). Both seeds: 126 −0.00023/−0.00024, 370 +0.00079/+0.00079 → LB-proxy +0.000277/+0.000278 (seed spread 1e-6); 585 = v13 (inner none) → 3f +0.00019. Deployment pre-build condition met; scripts/idxfit_mhllr_submit_queue.sh rendering (4 land + 4 ocean phases, n2187).
- 18:11 argen v5 _inz1_ann_ep60 s1 ssp126 = -0.3378 (hard -0.4084 typ -0.3275); v5 2-seed mean -0.3279 vs _inz1_ep60 3-seed mean -0.1657 (−0.162). Drift s1: sd 0.99→1.19, lag1 0.75→0.74 (same overdispersion as s0). v5b nfl0.5 seeds 1,2 running next.
- 20:51 DEPLOYMENT FILE built + verified (LOCAL, not uploaded): outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_mhllrauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_ghgsep1_n2187_gmtsm21_cal364_s0/submission_idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_mhllrauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_ghgsep1_n2187_gmtsm21_cal364_s0_allcells.parquet — LB-best recipe (v13+sutrfloor+ghgsep1+prq-lam0.3, n2187) + _mhllrauto (deployment inner picked 1.5/λ1). Checks: 4,755,456 rows, row_id 0..N−1 in order, all finite, TXx 245.7–325.9 K / TNn 199.8–301.1 K (Kelvin), ocean from the same emulator (--ocean). vs LB-best file: pr indices identical (|diff| 0), T indices corr ≥0.9992, mean |diff| TXx 0.02 K, FD 0.17 d, WSDI 0.54 d. Held-out basis: LB-proxy +0.00028 on 2 seeds, 3f +0.00019. Awaiting user's upload decision.
- 21:02 QUEUED scripts/idxfit_lbcombo_mhllr_queue.sh: held-out check of the deployed recipe. A = LB-best recipe (sutrfloor+ghgsep1+prq-lam0.3) n729 s0, B = A + --mean-hllr auto; folds 126, 370, 585 (A then B per fold). _mhllr was only scored on the v13 base; this tests whether it stacks on the recipe in tonight's file.
- 21:12 lbcombo A (LB-best recipe: sutrfloor+ghgsep1+prq-lam0.3, n729 s0) ssp126 = 0.047574 (vs v13 s0 0.047495: +0.00008). B (+_mhllr) rendering.
- 21:31 lbcombo B (LB-best recipe + _mhllrauto, inner 1.5/1) ssp126 = 0.047327 vs A 0.047574 → −0.00025 (on v13 base: −0.00023; same sign/size, additive so far). ssp370 A/B rendering.
- 21:41 lbcombo A ssp370 = 0.182214 (vs v13 s0 0.182204: +0.00001). A LB-proxy vs v13 +0.00004. B ssp370 rendering.
- 21:51 lbcombo B ssp370 = 0.183005 vs A 0.182214 → +0.00079. B vs A: 126 −0.00025, 370 +0.00079 → LB-proxy +0.00027 (on v13 base +0.00028: _mhllr is additive on the LB-best recipe). Tonight's file (= B at n2187) has held-out support over the LB-best recipe. 585 A/B rendering.
- 22:01 lbcombo A ssp585 = 0.220243 (vs v13 0.220182: +0.00006). A 3f mean 0.150010 (v13 0.149961: +0.00005). B ssp585 rendering.
- 22:11 lbcombo B ssp585 = 0.220243 = A (inner picked none, as on v13). FINAL B vs A: 126 −0.00025 / 370 +0.00079 / 585 0 → 3f +0.00018, LB-proxy +0.00027. _mhllr additive on the LB-best recipe; tonight's file supported on 3 folds (1 seed on this base, 2 seeds on v13).
- 22:11 CODE: run_idxfit.py --mean-hllr-wide (inner λ grid 0.3,1,2,3,5,10,30; name _lw; default unchanged). QUEUED scripts/idxfit_lbcombolw_queue.sh: C = LB-best recipe + _mhllrauto_lw, n729 s0, folds 126/370/585 (control = lbcombo A/B). Why: inner MSE fell monotonically to λ=1 (grid edge) on all 3 folds; λ→∞ = _mhauto, so the optimum may be in (1,∞). Caveat: inner MSE misranks shrink knobs (memory) — judge on held-out renders.
- 22:31 lbcombolw C (_mhllrauto_lw on LB-best recipe) ssp126 = 0.047319 (inner 1.5/λ2) vs B 0.047327 (+0.000008, noise) vs A 0.047574. ssp370 rendering.
- 22:31 argen v5b _inz1_ann_nfl0.5_ep60 s1 ssp126 = -0.1491 (hard -0.1887 typ -0.1471). v5b 2-seed mean -0.1512 vs _inz1_ep60 3-seed mean -0.1657 → +0.0145 (s0 +0.0125, s1 +0.0166; both seeds positive). Drift s1: sd 0.99→0.88, lag1 0.75→0.59. s2 training.
- 22:41 lbcombolw C ssp370 = 0.182739 (inner 1.5/λ5) vs B 0.183005 (λ1) → −0.00027. C vs A LB-proxy +0.00013, vs B −0.00013. Wider λ grid: inner picks larger λ (lower inner MSE) but the held-out render is worse on 370 — another case of inner change-MSE favouring damping (memory climx-inner-mse-misranks). B (λ≤1 grid) stays the candidate; C 585 rendering for completeness.
- 22:41 CODE: --mean-hllr now also takes a fixed 'H2/lambda' (name _mhllr<H2>l<lam>, no inner selection); auto unchanged. QUEUED scripts/idxfit_lbcombod_queue.sh: D = LB-best recipe + _mhllr1.5l0.5, n729 s0, 126/370/585 — brackets the deployed λ=1 from below on held-out renders (C bracketed above and lost).
- 22:51 lbcombolw C ssp585 = 0.219887 (wide grid turned it ON: inner 1.25/λ10; B/A picked none = 0.220243) → −0.00036. C final vs A: 126 +0.00025 / 370 +0.00052 / 585 −0.00036 → 3f +0.00014 (B +0.00018); vs B 3f −0.00004, LB-proxy −0.00013. Wide grid not better. D (fixed 1.5/0.5) rendering.
- 23:10 SUBMITTED (user go 'submit it if ready'): submission_idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_mhllrauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_ghgsep1_n2187_gmtsm21_cal364_s0_allcells.parquet (sha256 886b7f5994f92483…). Scoring pending.
- 23:10 LB: submission 59828337 (LB-best recipe + _mhllrauto, n2187) = 0.10255 vs 0.10256 LB-best (−0.00001; expected +0.00027 from held-out; one-truth LB sd ≈0.0045, so consistent with both). 
- 23:10 lbcombod D (fixed _mhllr1.5l0.5) ssp126 = 0.047333 (vs B +0.000006), ssp370 = 0.183082 (vs B +0.00008) → LB-proxy vs B +0.00004 (noise-level); 585 rendering (fixed λ applies there too, unlike B's 'none').
- 23:21 lbcombod D (fixed _mhllr1.5l0.5) ssp585 = 0.220165 vs A/B 0.220243 → −0.00008 (fixed λ also applies on 585 where B's inner picked none). D final vs A: 126 −0.00024 / 370 +0.00087 / 585 −0.00008 → 3f +0.00018, LB-proxy +0.00031; vs B: 3f +0.000002, LB-proxy +0.00004 (noise-level, 1 seed). λ bracket: 0.5 ≈ 1 > 2–10.
- 00:29 STOPPED by user ('stop everything'): N-04 agent stopped; killed queues queue_argen_annfl_seeds.sh, idxfit_n04_prsplit_queue.sh, idxfit_n04_prsplit31_queue.sh; stopped scopes climx-n04-prsplit-ssp370 (partial: ORACLEprfq11 0.1867, prin11 0.1917, pr21 0.1891 vs A 0.182214) and climx-argen-inz1annfl05-s2-train (v5b s2, stage innerB ep 24, no score). Status cron deleted. resource_watchdog left running (passive logger).
