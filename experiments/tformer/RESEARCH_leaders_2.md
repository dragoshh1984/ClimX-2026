# What the 0.106–0.125 pack does — research pass 2, 2026-11-29

Read-only. Sources: the `kaggle` CLI (kernels list/pull, `competitions topics list/show`, `leaderboard -d`,
`team-submissions`). Nothing was executed. Pulled copies are in the session scratchpad under `research2/`. The forum
web page is rendered by JavaScript and returned nothing, but `kaggle competitions topics` reads the full threads.

## Headline
- **There is no new public notebook or forum post after 2026-11-25.** The newest ClimX kernels are arsen v7
  (11-25, same content as pass 1) and farhan (11-24, a climatology baseline that should score about 0). The newest
  forum thread is 759538 (11-16).
- **The pack is not one shared trick from late November.** Out of 297 teams, 95 score ≥ 0.100 and 33 score ≥ 0.105.
  The dates of the best submissions of the ≥ 0.105 teams run from 10-02 to 11-29, with a median of 11-18. The
  earliest are KAIST 0.12458 (10-02, 5 submissions), Ankiy 0.10523 (10-24), IONode 0.10561 (10-29), Tatu 0.10517
  (11-08) and adversarial looper 0.10891 (11-12). The plateau built up gradually and independently. We are rank 115
  (Kakapo, 0.09874).
- **Speculation:** the 364-day year comes for free in any pipeline that builds its outputs on the SSP2-4.5 forcing
  time axis (farhan's notebook does this). So the calendar fix is probably not what separates the pack from us.
- Teams that publicly use **index-space methods (not allowed)** sit *inside* the pack: obstacledeveloper 0.10352
  (kernel-weighted mean of training index maps, bandwidth 0.14, `anything.py` L60–114), Vikram Tiwari 0.10279 (his
  truth extractor writes training-run index maps). The method behind the submitted version is not verified.

## 1. Public kernels (score = the author's team best on the LB; a kernel's own score is not exposed)
| ref | author (team LB) | date | method |
|---|---|---|---|
| arsen123/climx-native-gmst-analog-emulator | Arsen Z. (0.10017) | 11-25 | v7 donor analogs + GMT pattern + pr QDM (pass 1) |
| arsen123/climx-native-daily-delta-scenario-validation | same | 11-19 | older v1: ridge GMT, monthly mean/std pattern, **spatially smoothed coefficients** |
| obstacledeveloper/anything, …/climx-rank-1-sota-emulator | (0.10352) | 11-12 | index-map kernel mean / per-index blends: **not allowed** |
| vikramtiwari/climx-native-192x288-truth-extractor | (0.10279) | 10-22 | extracts training index maps and forcings |
| farhanagilalmunzid/notebookfcca98bc61 | – | 11-24 | monthly climatology, lite grid |
| franciscoangulo audits (2) | (0.09924) | 11-10/15 | software audits, no method |
| giswlh ClimateWeaver / honghanhhh baseline | 0.03697 / (0.10621 now) | Oct | covered in pass 1 |

## 2. Kernels ≥ 0.100: differences from our pipeline
**arsen v7** (`validate6.py` JSON, notebook cell 13). His local LOSO is lower than ours (3-fold 0.1443 vs our
0.1466), but his LB is higher (0.10015 vs 0.0987). His LB − mean(126, 370) offset is −0.008; ours is −0.012.
- Donor kernel: exp(−|ΔG|/τ) with **τ = 1.5 K** (Laplace, over the whole pool), 160 members. Ours: Gaussian,
  h = 0.6 K, 243 draws.
- **Shrunk forced changes:** `t_shrink 0.9` (temperature delta × 0.9) and `qstrength 0.8` (pr quantile delta × 0.8).
  Ours: full strength (1.0).
- **Donor centering:** `center 0.5` and `pr_center 0.5` subtract 0.5 × the mean residual of the drawn donor pool
  from the pattern fit. We do not do this.
- `extra 0.5, extra_kind so2` and `pr_extra 0.3`: SO2 terms. Forcing model: 5 / 200-year boxes.
- Same-calendar-year donors: share 0.6·e^(−t/1.5). Ours: the `_ic0.5` arm cost −0.0017.
- Calendar: 2100 has 364 days (same as ours).

**arsen v1 daily-delta** (`native_stats.py`): the per-cell monthly mean and log-std slopes on GMT are Gaussian-smoothed
in space, (σ_month = 1, σ_space = `args.smooth`). Measured by the author on 368 native cells for SSP370: std scaling
raises the score from 0.0379 to 0.0463.

## 3. Forum (`kaggle competitions topics show <id>`)
- **759538:** smoothing *fitted parameters* across cells is allowed. The 24 h limit covers inference only;
  precomputed files count as weights and must be released.
- **748292:** repeated draws are allowed in the mean. Our own exact reimplementation of the indices is allowed, but
  the release must output daily fields. Andri Amaro (0.10556) describes, and had approved, a per-cell per-day
  *distributional* emulator: quantiles of tas/tasmax/tasmin, wet-day probability and intensity quantiles. Each of the
  1961–2014 historical years becomes one realization: its days are mapped by quantile position through that
  distribution.
- **757634:** forcing-dependent probabilities for drawing donor years make one valid emulator. A same-year fraction
  for 2015–17 is allowed (sunny114514, 0.10430).
- adversarial looper (#4, 0.10891, best submission 11-12, 88 submissions) asked about draws "with replacement…
  random or systematic resampling" and about running their own exact index code. That suggests particle-style
  resampling with fast in-house indices (speculation).
- 757704: picking a generator per index is not allowed; combining generators per field is allowed.
- 759521: backbones pretrained on non-climate data are allowed. 751312, 750174, 756766 (no hidden split),
  752230 (training data may be used at inference), 739774: as in pass 1.

## 4. Candidate changes (ranked)
1. **Donor-pool centering (arsen `center 0.5`).** Mechanism: donors that sit near the target GMT have a shared
   internal-variability anomaly, and QDM keeps it. Removing half of the pool-mean residual cuts the bias of the
   realization mean. Evidence: stated in code, never ablated publicly. Allowed: yes (fields). Test: SSP1-2.6 screen
   with c ∈ {0.5, 1.0}, about 23 min each.
2. **Delta shrinkage s_T = 0.9, s_pr = 0.8.** Mechanism: this is James–Stein shrinkage of a noisy per-cell forced
   estimate. When estimation variance is larger than the squared bias it gives up, MSE falls. Evidence: stated
   (frozen in v7), and no public ablation. Allowed: yes. Test: SSP1-2.6 screen with s ∈ {0.8, 0.9}. Caveat: s < 1
   under-warms SSP5-8.5, so the arm must also pass the 3-fold gate.
3. **Broad Laplace kernel, τ = 1.5 K.** Mechanism: QDM already moves the donor mean, so a wider kernel adds weather
   diversity at little bias. The old "wider hurts" result was measured with a mean shift only. Evidence: code read,
   plus the LB/LOSO offset gap (speculation). Allowed: yes. Test: the `--kernel-h 1.5` arm is already queued; add a
   Laplace variant.
4. **Spatial smoothing of the fitted ridge coefficients (759538).** Evidence: arsen v1 uses it, with no ablation.
   Our pooling probe (JOURNAL L684) made the 30-year-quantile error worse, so expect nothing. Allowed: yes. Test:
   σ = 1 cell on SSP1-2.6.
5. **Analysis-only ceiling: per-cell index-on-Ĝ fit, LOSO, scored per index.** Not allowed as a submission
   (rule 1), but it is the conditional-mean index. Indices where it beats our field pipeline by ≥ 0.005 locate
   structural field errors. Evidence: index-space teams score about 0.103 on the LB (stated; the submitted versions
   are unknown). Cost: CPU minutes on the existing `truth_*_stride4.npz`.
6. **Distributional emulator over 1961–2014 sequences (Andri).** Our `histbase` arm lost 0.02–0.03, but it used
   donors with a mean shift, not full quantile mapping. Grade: stated by the author, 0.10556. Allowed: yes. This is
   the costliest test; do it only if 1–3 fail.

Not reachable: what KAIST does (0.12458 since 10-02, 5 submissions; nothing public).
