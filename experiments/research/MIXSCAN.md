# MIXSCAN — constant-share realization mixtures with v13, and pr realization scaling (2026-12-13)

Analysis only on saved held-out (LOSO, stride-4) index maps. Nothing trained, nothing submitted.
Script `experiments/research/mixscan_partners.py`, raw numbers `experiments/research/mixscan_partners.json`
(per partner: score curves for every share, LOO choice, fixed-budget correction, error correlation; N-05 fits).

## Plain summary

- **Mixing helps only on rain, and only a little.** The best mixtures take v13's temperature everywhere and mix in 30–40 %
  of rain realizations from a seqgen pipeline. They gain about +0.0001 on the 3-fold mean. That is about 3× the
  seed noise, and the gain is positive on all three folds.
- **About a third of that gain is just "more draws".** The saved maps are averages over 729 draws each, so mixing two
  of them averages over more draws than v13 alone. After correcting for that, about +0.00006–0.00007 remains. That
  part is a real benefit of the different rain structure, but it is about 2× the noise floor.
- **The all-field and T-only mixtures do not help.** The one positive T result (`sutrfloor`) is a straight replacement
  (share 0 of v13), not a mixture: that variant's T is simply slightly better (+0.000028, 3/3).
- **Extra rain realizations alone are worth less:** going from 729 to 2187 pr draws should give +0.000037, and going
  to 6561 should give +0.000050. The ceiling at infinitely many draws is about +0.000055.

## Method

- A = v13 (`idxfit_..._gslfloor_..._resppoolshr_prqpool_n729_gmtsm21_cal364_s0`). v13 alone per fold:
  0.047495 / 0.182204 / 0.220182 (ssp126 / ssp370 / ssp585).
- Mixture identity: indices are computed per realization and then averaged without weights, so a share-s mixture has
  index map `s·A + (1−s)·B`. The per-cell MSE is `s²⟨eA²⟩ + 2s(1−s)⟨eA·eB⟩ + (1−s)²⟨eB²⟩`, where `e = pred − truth`.
  The nNSE validity mask and the AR6 region weights depend only on the truth, so every share is scored exactly from
  three moment maps. Checks: the analytic score matches `FL.score` to 1e-9 for v13 and for the top-3 mixtures. It also
  reproduces the earlier blk3sd pr-only result exactly (+53 / +83 / +126).
- The scan covers 162 partners that have predictions for all three folds: idxfit, seqgen and tformer/analog/pangolin
  runs, plus the roggi `full_loso` arms. Shares run over s ∈ {0, 0.1, …, 1}, where s is the v13 share. s is picked
  **leave-one-fold-out**: the argmax of the mean score over the other two folds, then scored on the held-out fold.
  Ties go to the larger v13 share.
- **Fixed-budget Δ.** The partner's map is itself a 729- or 243-draw mean. The mixture therefore carries less
  realization noise (`s²/n_A + (1−s)²/n_B`) than v13 (`1/n_A`), and the raw Δ partly reflects that extra draw count.
  `Δ_fixedR` subtracts this effect using the N-05 median b. It assumes the same per-draw variance in both pipelines.
  An empirical control agrees: v13 s0 + v13 s1 pr-only at s=0.5 gives +28 / +15 / +23 ×1e-6 (s1) and +21 / +2 / +10
  (s2). The b-model predicts +27.
- **Error correlation.** Pearson correlation of (pred − truth), pooled over years × land cells, computed per index and
  then averaged over the indices of the mode. It is 0.99+ for every partner, because the truth's internal variability
  is a shared error term. The measure is therefore only weakly informative: it cannot separate model-structure
  decorrelation from the common noise.

## N-01 table (Δ in units of 1e-6 vs v13 alone; seed sd of the 3-fold mean ≈ 30)

| partner B | mode | LOO v13 share s (126/370/585) | Δ per fold | mean Δ | folds + | Δ_fixedR | err corr (126/370/585) |
|---|---|---|---|---|---|---|---|
| `seqgen_lap1.5_k160_tiltpc_cont0.97_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` | prOnly | 0.6/0.6/0.7 | +77 / +12 / +207 | **+99** | 3/3 | +73 | 0.997/0.997/0.997 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n729_gtb21_Tv10_cal364_s0` | prOnly | 0.5/0.6/0.6 | +53 / +83 / +126 | **+87** | 3/3 | +60 | 0.998/0.999/0.999 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_anc_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` | prOnly | 0.8/0.8/0.8 | +67 / +47 / +128 | **+80** | 3/3 | +67 | 0.995/0.995/0.995 |
| `seqgen_lap1.5_k160_tiltpc_cont0.97_blk3sd_ancv10fr_qa0.8x0.3_tr8_n243_gtb21_Tv10_cal364_s0` | prOnly | 0.6/0.7/0.7 | +59 / +64 / +101 | **+75** | 3/3 | +63 | 0.998/0.999/0.998 |
| `analog_lap2.962_n160_ms_same0.138-3.949_qs1.056_ctr0.5-0.837_so20.5-0.21_rt5.915_hf1880_gtb21_cal364_s0` | prOnly | 0.7/0.7/0.7 | +82 / +27 / +108 | **+72** | 3/3 | +67 | 0.999/0.998/0.997 |
| `analog_lap1.5_n160_ms_same0.1-4_gtb21_cal364_s0` | prOnly | 0.7/0.7/0.6 | +89 / +80 / +16 | **+62** | 3/3 | +60 | 0.998/0.999/0.999 |
| `idxfit_..._h1kwarpt20ancm_mom_ampmsb_pen10_n243_..._s0` (best all-field) | all | 0.8/0.9/0.9 | −211 / +128 / +207 | **+41** | 2/3 | +19 | 0.999/0.995/0.992 |
| `idxfit_..._gslfloor_sutrfloor_..._prqpool_n729_..._s0` (best T-only; a replacement) | TOnly | 0.0/0.0/0.0 | +28 / +42 / +13 | **+28** | 3/3 | +28 | 1.000/1.000/1.000 |
| v13 seed s1 (control, same pipeline) | prOnly | 0.3/0.0/0.0 | +61 / +11 / +26 | +33 | 3/3 | +26 | 1.000/1.000/1.000 |

- Counts of partners with a positive LOO mean: pr-only 64 (19 positive on 3/3 folds), all-field 9 (2 on 3/3), T-only 5
  (1 on 3/3). Every all-field and T-only positive is a v13 sibling (sutrfloor, seeds, prqpool1) or fails a fold.
- Hard and typical cohorts for the top 3 (pr-only, LOO shares, ×1e-6):

  | partner | ssp126 hard / typical | ssp370 hard / typical | ssp585 hard / typical |
  |---|---|---|---|
  | ancv10fr n729 | −147 / +115 | +132 / +10 | +130 / +219 |
  | blk3sd n729 | −115 / +94 | +208 / +112 | +150 / +117 |
  | anc n243 | +40 / +88 | +192 / +57 | +75 / +145 |

  The ssp126 hard cohort gets worse with the two n729 ancv10fr partners. The anc n243 partner is the only one positive
  on every fold × cohort.

### 3-way mixtures (simplex grid step 0.1, LOO)

- **pr-only**: v13 + seqgen ancv10fr n729 + seqgen blk3sd n729. LOO shares (A, B, C) are (0.5, 0.2, 0.3) /
  (0.6, 0.3, 0.1) / (0.6, 0.1, 0.3). Δ = +79 / +47 / +173, **mean +99**, 3/3. This is no gain over the best 2-way
  (+99): the two seqgen partners carry the same information.
- **all-field**: v13 + kwarpt20 n243 + sutrfloor. The LOO puts v13 at 0 and is effectively sutrfloor plus 10–20 %
  kwarpt20. Δ = −185 / +170 / +221, mean +69, 2/3. Not robust.
- **T-only**: sutrfloor s0 + sutrfloor s2 gives +17 (2/3). This is a seed bag of a replacement, not a mixture.
- **Cross-mode (exactly additive, the index sets are disjoint)**: pr-only with seqgen ancv10fr plus T from sutrfloor
  gives **+127** raw, or about +101 on a fixed budget. It is field-level legal: T comes from sutrfloor in every
  realization, and pr is drawn from v13 or seqgen at a constant share.

## N-05 — realization scaling, score ≈ a − b/R

- Data: 12 groups of runs that differ only in `_n<R>_` at seed 0 (9 idxfit, 1 seqgen blk3sd, 2 pangolin). Eleven
  groups have R ∈ {243, 729}; `h0.6ancm_ampmsb` also has 2187.
- The 3-point check (h0.6ancm, pr-6) is noisy but consistent. The 243→729 and 729→2187 increments should be in ratio
  3; observed: 3.2 (ssp126), 4.5 (ssp585), and ∞ for ssp370 (no change at 729→2187).

| | ssp126 | ssp370 | ssp585 | all |
|---|---|---|---|---|
| b_pr (pr-6 mean), median over 12 groups | 0.097 | 0.104 | 0.104 | **0.100** |
| b_T (T-9 mean), median over 11 groups (seqgen excluded) | 0.058 | 0.157 | 0.065 | ≈0.06–0.16 |

- **b_pr is stable** (groups range 0.003–0.19 per fold, with a median of about 0.10 on every fold). **b_T is noisy**:
  the range includes negative values, and the ssp370 median of 0.157 comes from several groups sharing one T
  pipeline. seqgen's T indices are identical at n243 and n729 (b_T = 0 exactly), so its T does not depend on R.
- Per index, b_pr is about 1.7× b_T on ssp126 and ssp585. On ssp370 the two are comparable.
- **Predicted gain from raising pr alone, starting from 729 (ruling 764116), using the median b_pr:**

  | pr draws | pr-6 mean Δ (126/370/585) | overall Δ (×6/15) | 3-fold mean overall |
  |---|---|---|---|
  | 2187 | +88 / +95 / +96 ×1e-6 | +35 / +38 / +38 | **+37 ×1e-6** |
  | 6561 | +118 / +126 / +127 | +47 / +51 / +51 | **+50 ×1e-6** |
  | ∞ | | | ≈ +55 |

## Reading

- The pr-only seqgen mixture is the only family with gains on every fold, repeated across 6+ distinct partners
  (seqgen anc / blk3sd / ancv10fr, analog). The fixed-budget gain is +60–73, about 2× the seed noise. On the
  rnNSE scale this is small.
- The two effects stack, as long as the comparison is made at the same draw budget. One option is 2187 pr draws: v13
  share 0.6, seqgen 0.4. The expected total is ≈ +0.00007 (structure) + +0.000037 (draws) + 0.000028 (sutrfloor T,
  if adopted) ≈ +0.00013–0.00014 over v13 at 729.
- Before relying on any of this, render a real mixed pr-only realization set (e.g. 1458 pr draws = 875 v13 + 583
  seqgen) on the 3 folds and compare it with v13 rendered at 1458 pr draws. That test checks the fixed-budget
  correction, which assumes equal per-draw variance, directly instead of by model.
- Caveat: the shares are chosen from a coarse grid, LOO over only 3 folds. Mean pr-only curves (×1e-6, s = 0.4…0.9):
  - blk3sd n729: 70 88 94 89 71 42, flat over 0.4–0.8.
  - ancv10fr n729: 32 80 108 113 97 59, flat over 0.5–0.8.
  - anc n243: −197 −73 15 66 80 58, narrow at 0.7–0.9, and it turns negative below 0.6.

  The share is low-risk for the ancv10fr/blk3sd partners and not for the anc partner.
