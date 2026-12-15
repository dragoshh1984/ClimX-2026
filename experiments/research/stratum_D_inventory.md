# Stratum D — what ClimX-2026 has already tried (inventory, 2026-12-13)

Read-only scan of experiments/*/JOURNAL.md, ITERATE.md, LEADERBOARD.md, research/*.md, NEXT_STEPS_*.md.
Metric rnNSE; folds 126/370/585; 3f = 3-fold mean. Statuses: kept (in v13) · null · worse · parked · never run.

**Current best v13** (idxfit bank1950q h1 kwarp ancm mom gslfloor ampmsb prqd0.8c0.5x0.3pd0.2 pen10 resppoolshr
prqpool n729 gmtsm21 cal364): local 3f 0.14995 (0.04749/0.18220/0.22018); LB best 0.10256 (v13+sutrfloor+ghgsep1 n2187).
LB path: pangolin 0.04631 → cal364 0.09812 → gmtsm21 0.09874 → ampscm 0.10184 → idxfit v11 0.10221 → v12 0.10250 → v13 0.10256.
One-truth LB noise sd ≈ 0.0045; seed sd on 3f ≈ 0.00003.

## 1 Temperature forced response
- kept: per-cell ridge quantile shift; gmtsm21 2-box on 21-y smoothed GMT; _ampscm amplitude (LB +0.0031); _ampmsb; _resppoolshr (+0.00011); gslfloor (+0.00047), sutrfloor; ghgsep (+0.00004).
- null/worse: transformer quantile heads (worse); gmt3box (LB −0.002); rg; allfeat/noaerreg; gatedfeat; gfs fast/slow; _ampdg; κ splits by region/p/q/t/month/season/rate/cell; _ampscmd/D; _eb8; _rr10/_rr40; _bag8; _sp smoothing; _shr; importance weighting; nl-net/_debias; _scnu, _lfeof (parked); _dtraer v1–v6; _ix index-trained warp (inner +0.0008 fades held-out).
- never built: _gpen, _gens (gates negative).
- Oracles: smooth21 forced-response oracle +0.028/fold; perfect GMT +0.0039; reducible ≤0.006–0.008/fold; training-run IV leak own-fold +0.004–0.005, transfer negative.

## 2 Temperature variability / warping
- null: _lv15, qd, _asym, _tail, _sdfix, _tailtnc, _tqd1, _tar1, _tiav, _te/_tb/_tv. Static per-cell bc: anti-correlated across folds, never launched. Shape oracle +0.0011.

## 3 Precipitation
- kept: prqd0.8 (+0.0001), c0.5 (+0.00065 pr-6), x0.3 (+0.0004), pd0.2, prqpool λ0.3 (+0.00006).
- null/worse: xd0.3/ms/t; analog-pr hybrid (+0.00054 local, LB 0); _mkv occurrence edits (worse); _prh1.5; wgen QDM variants (worse). pr oracle +0.0016.

## 4 Donor selection / kernel
- kept: kernel h0.6→h1 least-warp kwarp (+0.0002); monthly 2015 anchor ancm (+0.0011); fitted anchor.
- null/worse: roggi gate/NNLS/corrector/trellis; DETR donor decoder; same-year share, centring, h1.5, hist-baseline donors; tilt/dgsm/dpang/warpx/warpn/regional anchor/adaptive kernel/1850 bank.
- never run: STITCHES rate-aware donor matching.

## 5 Realizations
- n729 kept (+0.0004); n2187 +0.00003; R→∞ b≈0.06–0.07; mvx antithetic ≈1.3× effective R.

## 6 Temporal structure / memory
- shared early years (only 2015–16, transfer ≤0); _bpm gate = noise, not built; shared seasonal timing null; season-shuffle ceiling 0.0007–0.0010; seqgen memory arms all null/worse (rank-copula r0.15 3-fold ≈0); wet-state T, API soil moisture, 0 °C pile-up gates ≈0; dĜ/dt ≈0.

## 7 ML generators (all worse than resampling)
argen GRU (−0.166 3-seed mean on 126), diffgen U-Net 0.0285, wgen 0.0353, design 1/2/3, distemu, mvx variants, analog standalone 0.14743, seqgen 0.14744–0.14897 (3f).

## 8 Plumbing
_cal364 +0.049/fold (LB 0.0498→0.0981); thresholds/units verified; lite proxy misleads, full-res stride-4 LOSO tracks LB.

## 9 Validation
Screen 126 → 3 folds; adversarial AUC 0.47 (SSP2-4.5 inside training forcing range); LB offset ≈ mean(126,370) − 0.010 explained by SSP2-4.5 low signal fraction; inner-task selectors fail; Optuna on subsets does not transfer.

## Never-run ideas still on file
- research/IDEAS_2026-12-04.md: CSDI cold-spell false positives (#4).
- research/IDEAS_2026-12-04b.md: F3 _rare (partly via floors); F5 _aerpr (parked, inconclusive).
- idxfit/PLAN.md: F2 spacetime --s4t; F3 coarse-to-fine.
- research/emulator_sota.md: #3 STITCHES rate-aware 2-D kernel; #7 multiplicative QDM / explicit wet-day frequency in shift pipeline; #8 MESMER-M monthly→daily two-stage.
- research/forcing_features.md: #4 SO2/BC emission EOFs; #8 advected aerosol; #9 fitted ACI saturation; #10 integrated forcing; #12 volcanic-year handling.
- research/weather_features.md: occurrence GLM, snowpack degree-day, Ĝ-dependent chain persistence, psl weather types.
- tformer/NEXT_STEPS_tformer.md: historical-tail inner validation; tasmax/tasmin conditional on tas; conditional sequence diffusion.
- mvx: _bcp, 5-band tails; _mfi/_mfts; transitions per month; distemu v2/v3.
- roggi: realization budget per cell; forcing-shape trellis.
- audit/AUDIT.md: thinned-bank h sweep with density rescale (#3); tasmin-only tail warp for CSDI (#6).
