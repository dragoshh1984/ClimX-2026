# ClimX-2026 — solution research sweep (2026-12-13)

## Plain-language summary
1. **The field:** daily-field emulators are pattern scaling plus resampled or modelled weather. v13 (whole donor years, forcing kernel, per-cell warp) already does implicitly what most papers add explicitly: it keeps the joint T–pr dependence, persistence and the forced change.
2. **What applies here:** papers and other notebooks have nothing that should move v13 by more than about 0.001 per fold. The closest open area is *estimating the forced response from single noisy runs*: ForceSMIP, dynamical adjustment with sea-level pressure, nuisance terms for global variability. It attacks the measured leak (about ⅓ of v13's bias is training-run internal variability).
3. **What changed in the rules:** ruling 757704 (12-08) allows a **constant-share realization mixture** of two pipelines. Rulings 764116 / 765349 / 766102 also loosen realization counts, same-year donor shares and elevation data. A first mixture (v13 + seqgen rain, share 0.6) gives +0.00009 locally, positive on all 3 folds.
4. **The real puzzle:** the LB has 54 teams ≥ 0.105, the top at 0.1246, and a new team at 0.1173 after only 3 submissions. We are at 0.10256. That gap (0.015–0.022) is larger than our own headroom estimate (≤ 0.006–0.008 per fold). Either our ceiling estimate is wrong, or the top uses something we haven't considered (including rule-breaking index-map work). This is the most valuable question to answer.
5. **Three highest-value next steps:**
   - (a) Size the LB gap: locally score what index-map smoothing or direct index regression *would* give (analysis only; it can never be submitted). This shows whether the top of the LB is reachable inside the rules.
   - (b) Gate #0 for the forced-response leak fixes: a GMT-residual nuisance column, run-balanced weights, sea-level-pressure dynamical adjustment.
   - (c) Mixtures with a more decorrelated partner, plus wet-day frequency in v13's rain step.

## Problem card
- Emulate NorESM2-MM daily tas/tasmax/tasmin/pr, 192×288, SSP2-4.5 2015–2100.
- Training data: hist + SSP1-2.6/3-7.0/5-8.5 plus forcings.
- Scoring: 15 ETCCDI indices computed by the official xclim code, then region-wise nNSE against one truth realization.
- Local proxy: full-res stride-4 LOSO over 126/370/585. LB ≈ mean(126, 370) − 0.010. One-truth LB noise sd ≈ 0.0045. Seed sd on the 3-fold mean ≈ 0.00003.

## Structure facts that decide applicability
- **Single model:** many-model methods (multi-ESM MESMER calibration, STITCHES archives) don't apply.
- **One realization per scenario:** forced-response estimation from single runs is the relevant literature (ForceSMIP).
- **SSP2-4.5 is inside the training forcing range** (adversarial AUC 0.47), so the warp is small; extrapolation tricks are worth about 0.
- **Rules:** fields only; no index post-processing; no weighted blends across models except a constant-share realization mixture (757704); no external data or pretrained models (public elevation is allowed, 766102).

## Sources
| stratum | file | what it contributed |
|---|---|---|
| A competition | [stratum_A_competition.md](stratum_A_competition.md) | 20 public kernels (none > v13; best Moran CLI08, team LB 0.0989); all forum threads; new rulings 757704 / 764116 / 765349 / 766102 / 748292 / 764979; LB shape |
| B emulator literature | [stratum_B_emulator_literature.md](stratum_B_emulator_literature.md) | 29 sources, 25 techniques; forced-response-from-single-run methods (MESMER global-variability term, ForceSMIP MLR, anchor regression, REML run effects, seasonal splines) |
| C extremes / weather generators | [stratum_C_extremes_wgen.md](stratum_C_extremes_wgen.md) | ~55 sources, 40 techniques; frequency adaptation (ISIMIP3BASD), PresRat, tails that grow with rarity, threshold cells (Katz–Brown), dynamical adjustment with psl, Gupta NSE decomposition |
| D our history | [stratum_D_inventory.md](stratum_D_inventory.md) | ~120 tried arms with results; never-run idea list |

The four stratum files hold the full catalogues (id | technique | mechanism | claimed effect | grade | applicability | rule risk | link). The cross-referenced shortlist is below.

## Cross-referenced catalogue: open or partial, applicable
Grades: M = measured by us · A = published/author-reported on an honest protocol · L = LB-only · C = claim/qualitative · X = contradicted.

| id | technique | mechanism | grade | status here / gap |
|---|---|---|---|---|
| A-01 | Constant-share realization mixture of two pipelines | Decorrelated errors average out; legal per 757704 | **M** +0.000087 (v13 + seqgen-P, s≈0.6, 3/3 folds) | partial: only one partner tried (seqgen blk3sd); all-field mixture gave 0 |
| A-03 | Larger N for pr only | Lowers MC noise in pr indices; legal per 764116 | C | open; R-scaling of pr-6 not measured separately |
| A-02 | Per-cell template-year (kernel-width) choice fitted on training | Local kernel optimum | C | partial (per region `_ancr`, per year `kwarpx`); per cell never |
| A-04 | Fixed same-year donor share beyond 2015–17 | Shared IV with truth beyond the anchor | C | partial: anchor mostly in 2015; audit found only 2015–16 correlate (r 0.2–0.45) → low prior |
| A-05 | Public elevation as cell descriptor | Better pooling of responses; 0 °C cells | C | open; needs a download (allowed per 766102) → user OK |
| A-16 | Dry-day tie-break by dry-spell depth when wet frequency rises | Realistic order in which days turn wet | C | open; overlaps C-02 |
| B-01 | Global-variability nuisance column (run GMT − Ĝ) at fit, 0 at prediction | Absorbs training-run IV in the forced coefficients (MESMER) | A | open; one column in the `--scen-nu` path; may overlap `_lfeofs` k=1 |
| B-06 | Run-balanced fit weights (hist ≈ 49 % of rows) | Stops hist's forced misfit and IV dominating | C | open |
| B-02 | Mode regressors (Niño3.4 lags, IPO, AMV from each run's tas) | ForceSMIP MLR; fixed indices can't strip forced signal (unlike `_lfeof`) | A | open |
| C-31 | Dynamical adjustment of training targets with psl | Removes circulation-driven IV; ~2× trend S/N in the literature | A | open; psl is ClimX training data |
| C-02/03 | Explicit wet-day frequency at 1 mm in v13's pr warp | Multiplicative QDM cannot turn dry days wet; pr oracle left +0.0016 | A + M (oracle) | open (also emulator_sota #7) |
| C-04 | PresRat mean-ratio restoration | Keeps SDII/R95p consistent after C-02 | A | open; only together with C-02 |
| C-38 | Pooled GPD/EGPD tail beyond q0.995 for pr | Relative change grows with rarity | A | open |
| C-11 | Threshold-anchored levels at 0/20/25 °C in tail-threshold cells | Counts respond to spread there (Katz–Brown) | A | partial: F4 gate failed globally; not restricted to those cells |
| B-05 | Average forced-response coefficient tables from several estimators inside one emulator | ForceSMIP: averaging across method families beats any single one | C (qualitative) | open; **grey: user rule check** |
| B-07 | Periodic day-of-year spline response instead of 12 month tables | Less coefficient noise | A | open |
| B-04 / B-03 / B-08 | REML run effects; anchor regression; tails as exceedances over the q0.1/q0.9 response | — | A | parked until B-01/B-02 show signal |

## What did NOT work (here, measured)
See stratum_D. In short: ML generators (argen, diffgen, wgen, mvx) are all far worse. Season memory is neutral. κ splits, smoothing, shrinkage, reduced rank and bagging are null. Training-run IV fixes `_scnu` and `_lfeof(s)` are null at 1e-4. Hist-baseline donors, centring and a broad kernel are worse.

From the literature, already covered or ≈0 here:
- Clausius–Clapeyron tail scaling (= global fit);
- MBCn/R2D2/dOTC (donor years already keep the joint dependence);
- k-NN/Markov generators (a season shuffle costs 0.0007–0.0010);
- STITCHES rate-aware kernel (warming rate at equal Ĝ undetectable);
- GEV on annual maxima driving fields (breaks rule 1).

## Gap analysis: the LB puzzle
- The LB has 168 teams ≥ 0.100, 54 ≥ 0.105, 4 ≥ 0.11 and 1 ≥ 0.12 (KAIST 0.12458 since 10-02). SajayR reached 0.11726 in 3 submissions (12-11).
- Our measured reducible error is ≤ 0.006–0.008 per fold, and v13's predicted LB (bracket model) was 0.1064 against 0.10256 observed.
- Hypotheses, each with a test:
  - **H1, index-map post-processing or direct index regression** (banned). Test: locally score temporal smoothing and per-cell index-on-Ĝ regression of v13's index maps (analysis only). If either gives ≥ +0.015, the LB top is most likely outside the rules.
  - **H2, a more predictable truth** (the SSP2-4.5 truth carries information we don't use, e.g. more shared IV with hist/other SSPs beyond 2016). Test: the audit's shared-IV correlations at longer lags, per region.
  - **H3, LB tuning with many submissions** (banned). It cannot explain SajayR's 3 submissions.
  - **H4, our bracket model is off for SSP2-4.5.** The LB has been 0.004 below prediction since v11, consistently.

## Correction 2026-12-13 10:30 — forced-response headroom
The "smooth21 oracle +0.028/fold" figure in stratum_D is NOT reachable headroom. The noise-corrected smooth21 oracle (idxfit journal 12-09, under v9) is only +0.0003 / +0.0021 / +0.0079 per fold; the rest is the held-out run's own decadal variability. G-01 (a Green's-function per-agent engine, src/climx/greens.py, scripts/grf_gate.py) failed its gate in v1–v3b: it overshoots SSP1-2.6 by 0.3–0.5 K after 2040, because training runs have no forcing reversal. An in-sample floor shows a forcing-only linear model removes at most 12–31% of v13's forced-trajectory MSE. A better forced response therefore does not explain the 0.022 LB gap. The gap remains unexplained by anything measured locally.
