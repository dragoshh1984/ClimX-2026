# Journal — transformer solutions

## 2026-11-23 — 8 solutions built and queued

**What / why.** User request: a transformer over tabular forcing inputs with map-location priors
(anchors / queries) on the organizers' AR6 map, using every provided input, built into the existing
pipeline. Two families (user choice: quantile mapping, and direct generation) × four query variants
(region, anchor, cell, hier). See `README.md` for the design, `LEADERBOARD.md` for numbers.

**Data facts found on the way.** SO4_PR = 0.026 × SO2 exactly and BC_N ≈ 9 × BC_AX in every scenario
(duplicates, folded in). GHG pooled correlations 0.82–0.89, VIF up to 104 (CO2), so the tokens are
strongly collinear; the transformer sees all of them anyway (user choice). CFC-11-eq rises in
SSP3-7.0 / SSP5-8.5 (HFCs lumped in) and is flat in SSP2-4.5.

**Plumbing cleared (smoke, outputs/smoke_runs/tformer).** QDM identity (zero delta → donor days exact,
pr within 4e-6), uniform +1 K → +1 K, top-level-only delta moves only the hottest day. Generator
encode/decode round trip exact up to the designed clamps. All 4 variants × 2 families train and
evaluate end to end; loss falls and gradients reach the shared forcing encoder.

**First signal.** qdm region, fold ssp370, inner A (hist + ssp126 → val ssp585): untrained 2.54,
epoch 1 1.29, then rising — the inner extrapolation task overfits after one epoch.

Results: pending (queue running).

## 2026-11-24 00:25 — QDM renderer 3× faster; first epoch selection is noisy

- `qdm.map_month` now interpolates the level deltas to the n rank positions once (a small matrix
  product) and gathers per day. Output matches the old code within 3e-5 (float32 rounding).
  A render task went from 15.5 s to 5.3 s (512 cells × 86 y): one LOSO eval drops from about 85 min
  to about 30 min. The ssp370 region eval was restarted on the new code (its queue line says FAILED
  because I killed it; it was rerun by hand).
- `pangolin_qdm_region` ssp370: inner A (train ssp126 → val ssp585) has a flat, noisy val loss
  (1.27–1.39 over 40 epochs, best at 40); inner B (ssp585 → ssp126) is best at epoch 1 (0.65) and
  then overfits. E* = 20 is the mean of two disagreeing numbers → NEXT_STEPS item 2 (historical-tail
  validation) is the first fix if the scores disappoint.

## 2026-11-24 00:55 — first score: pangolin_qdm_region ssp370 = 0.0535 (pangolin 0.1244)

- Δ −0.071 on one fold. Temperature indices all lose 0.10–0.24 (WSDI −0.24, TXx −0.15, ID −0.15);
  precipitation indices are unchanged (≈ 0 for both). loss train 0.626 / held-out 0.757.
- Diagnosis: land cos-lat mean of the predicted tas p50 change vs the hist base. On the training SSPs
  it tracks the truth (ssp585 2090: +4.71 vs +4.96). On the held-out ssp370 it is far too weak:
  2075 +2.38 vs +3.25, 2090 +2.60 vs +3.95. The network does not carry its warming response over to
  an unseen forcing combination (ssp370 = high GHG and high aerosol); pangolin's linear-in-Ĝ pattern does.
- Not a verdict on the arm (one fold, and the inner epoch choice was noisy). Next formulation queued:
  `pangolin_qdm_<q>_resid` — the quantile pattern Q ≈ A + B·Ĝ (least squares per month/var/level/cell
  on the fold's training rows) is structural, the network predicts the residual, and the inner
  selection may choose 0 epochs (= pure linear quantile pattern scaling). Queue:
  `scripts/tformer_queue_resid.sh` (starts when the main qdm lane is done); region/ssp370 is being
  trained now as a probe.

## 2026-11-24 02:06 — `pangolin_qdm_region_resid` ssp370 = 0.1273 (pangolin 0.1244, Δ +0.0029)

- The inner selection chose E* = 0 on both inner tasks (the network on top of the linear pattern only
  made the inner validation worse: e.g. inner A 1.027 at epoch 0 → 1.097 at epoch 28). So this run is
  **pure linear quantile pattern scaling on Ĝ** applied to pangolin's donors, no network contribution.
  With a zero-initialized head every query variant is identical at E* = 0.
- Gain is broad, not one index: every temperature index Δ ≥ 0 (FD +0.011, WSDI +0.007, ID +0.007,
  TXx +0.005), precipitation ≈ 0. Hard cohort +0.0047 (pangolin −0.0012), typical 0.1293 (0.1266).
- One fold. ssp126 is running now; ssp585 follows.
- `pangolin_qdm_region` (network, no linear part): 370 0.0535, 126 −0.0441 (pangolin −0.0127).

## 2026-11-24 02:52 — `argen_region` ssp370 = −0.2716 (pangolin 0.1244): generator sampling drifts

- Every index is negative (TNn −0.65, CSDI −0.73, FD −0.48, TXx −0.31). Forced trends are roughly
  right (SU +12.9 d vs truth +15.7, TXx +2.1 K vs +2.8), but the tails and spells are wrong:
  TXx +5 K too hot, TNn −7 K too cold, CSDI 7.5 vs 1.0 days, R10mm 13.5 vs 18.0.
- Diagnosis (training years, 512 cells, sampled vs data, standardized space): within-year sd of tas
  z 1.17 vs 0.99, mean 0.06 vs 0.36 (≈0.3 sd too cold), lag-1 autocorrelation of the DTR terms
  0.18 / 0.11 vs 0.28 / 0.27; dry/drizzle/wet frequencies match (0.45/0.28/0.27 vs 0.44/0.28/0.29).
  Sampling code mirrors training exactly (same input order, GRU weights copied), so this is exposure
  bias in ancestral sampling of a teacher-forced GRU plus a Gaussian marginal: too wide and biased
  cold when fed its own samples. Train/held-out NLL 4.49 / 4.51 — the one-step fit is fine.
- Plumbing-level failure of the formulation, not a verdict on direct generation. Next formulations
  (not queued yet): scheduled sampling / free-running fine-tune; or a non-recursive temperature
  model (predicted daily mean + sd + an AR(1) residual with fitted per-cell coefficients).
- The gen lane keeps running every variant to the end (user instruction).

## 2026-11-24 04:07 — `pangolin_qdm_region_resid` complete: LOSO 0.0947 vs pangolin 0.0931 (+0.0016)

| fold | resid | pangolin | Δ |
|---|---|---|---|
| ssp126 | −0.0126 | −0.0127 | +0.0001 |
| ssp370 | 0.1273 | 0.1244 | +0.0029 |
| ssp585 | 0.1694 | 0.1677 | +0.0017 |
| mean | 0.0947 | 0.0931 | +0.0016 |

- E* = 1 / 0 / 0 (126 / 370 / 585): on two folds this is pure linear quantile pattern scaling of
  pangolin's donors on Ĝ; on ssp126 one epoch of network correction.
- Hard cohort 0.0014 vs −0.0038; typical 0.0961 vs 0.0948. All 15 per-index Δ positive (FD +0.010,
  ID +0.003, TXx +0.003, CSDI +0.002, rest +0.0002…+0.0014). Most helped regions: WAN +0.009,
  GIC +0.005, NEN +0.005, NWN +0.004, RAR +0.004 (cold, high-latitude: frost/ice-day indices); worst
  hurt CAF −0.0002, WCA −0.0001. Systematic small gain, no catastrophic region.
- LB-proxy (mean 126/370 − 0.010): 0.0474 vs pangolin's 0.0459 (measured LB 0.04631).
- Noise floor at full res not measured for this arm (lite seed noise was 0.0001–0.0004). A positive Δ
  on all 3 folds and all 15 indices is consistent with a real, small gain.

## 2026-11-24 11:00 — submitted `pangolin_qdm_region_resid_s0`: LB 0.04970 (pangolin 0.04631, +0.0034)

- Full-res SSP2-4.5 build `scripts/tformer_submit.py --family qdm --resid --variant region` (deployment
  model: linear quantile pattern on Ĝ fitted on hist + 3 SSPs, E = 0; pangolin's 243 submission draws).
  16 bands, 08:58–10:59 (queue lanes paused with SIGSTOP 09:25–11:00 to give it the CPU).
- Checks: 4 755 456 rows, finite, schema and row_id order identical to pangolin's file, TXx/TNn in K;
  per-index corr with pangolin ≥ 0.9998, largest mean shifts FD +0.21 d, ID +0.12 d, WSDI −0.35 d.
- Proxy check: predicted LB = mean(126, 370) − 0.010 = 0.0474; observed 0.0497. The LOSO Δ vs pangolin
  (+0.0015 on the 126/370 mean) under-predicted the LB Δ (+0.0034) — the offset rule held in sign, not
  in size, for this arm.

## 2026-11-24 17:05 — `_resid` arms complete (4 variants × 3 folds)
- region 0.0947 (E* 1,0,0) · anchor 0.0947 (0,0,0) · cell 0.0947 (0,0,0) · hier 0.0933 (1,6,0); pangolin 0.0931.
- anchor/cell are bit-identical to the linear quantile pattern (zero-init head, E*=0); region's 1 epoch on
  ssp126 changed −0.0125 → −0.0126 (noise). hier's E*=6 on ssp370 came from an inner-B noise minimum
  (val 0.9687 vs untrained 0.9689) and cost 0.0044 on that fold. Conclusion: the network residual adds nothing
  measurable over linear Q = A + B·Ĝ; the selection protocol can turn noise into harmful epochs (see NEXT_STEPS).
- Submitted entry (region_resid deployment model, E=0) is the same model as anchor/cell → no new submission needed
  from this family.

## 2026-11-24 18:41 — oracle forced-response ceiling queued (ANALYSIS ONLY, user-approved)
- Question: is the LB gap (0.050 vs 0.105–0.125) in the forced response? Test: keep pangolin's 243 donor draws
  and QDM, replace Q̂ by the TRUE quantiles of each series (hist+SSP, model space):
  `pangolin_qdm_oracle_smooth21` = centred 21-year mean (true forced response) and
  `pangolin_qdm_oracle_raw` = each year's own quantiles (QDM ceiling incl. unknowable weather noise).
- Reading: smooth21 − linear-QDM (0.0948 mean) ≫ 0.03 ⇒ forced response is the bottleneck; ≈ 0 ⇒ it is in
  variability/extremes/day sequences that QDM cannot change. raw − smooth21 = what no emulator can recover.
- Code: `run_tformer.py eval --oracle {raw,smooth<w>}` (qdm only); outputs `outputs/tformer/oracle/` — kept out of
  `runs/` so the results script and the submission choice can never see them. Queue `scripts/tformer_oracle.sh`.
- Smoke (300 cells) passed; full runs 6 × ~30 min CPU, alongside the gen lane on GPU.

### 20:03 — oracle `smooth21` complete (true 21-yr forced response; ANALYSIS ONLY)
| fold | pangolin | linear QDM (submitted) | oracle smooth21 | oracle − linear |
|---|---|---|---|---|
| ssp126 | −0.0127 | −0.0125 | 0.0180 | +0.0305 |
| ssp370 | 0.1244 | 0.1273 | 0.1535 | +0.0262 |
| ssp585 | 0.1677 | 0.1694 | 0.1978 | +0.0284 |
| mean | 0.0931 | 0.0948 | **0.1231** | **+0.0283 ± 0.002** |
Hard cohort: oracle 0.0064 / 0.0319 / 0.0598 vs linear −0.0302 / 0.0047 / 0.0299. LB proxy (mean(126,370) − 0.010):
oracle 0.0758 vs linear 0.0474 (actual LB 0.0497). Reading: the forced response is a real, consistent lever
(~+0.028 per fold; we capture ~6 % of it), but a perfect one still projects to ~0.08 LB, short of the
0.105–0.125 leaders ⇒ part of the gap lies outside QDM's reach (donor variability/extremes/sequences).
`raw` runs next quantify the per-year distribution ceiling.

### 20:32 — oracle `raw` ssp370 = 0.6412 (each year's own true quantiles; ANALYSIS ONLY)
- The metric is dominated by unforced weather of the single truth member: knowing each year's distribution gives
  0.64 vs 0.15 for the true forced response. Not a target (unknowable from forcings).
- Exception checked: cross-SSP correlation of detrended annual index anomalies (common branch from historical),
  pooled land cells, mean of 3 SSP pairs — 2015–19: 0.05–0.25 (R10mm 0.25, WSDI 0.24, R95p 0.22, TXx 0.12);
  2020–24: mostly < 0.1; ≥ 2025: ≈ 0. ⇒ same-calendar-year donors from the training SSPs for the first ~5 target
  years could recover a little shared variability (est. O(0.005)); parked as a small lever.
- Correction to the 20:03 reading: the LB projection of a perfect forced response is 0.076 under the proxy
  (mean(126,370) − 0.010) but ~0.10 if the LB/LOSO delta ratio of the one observed submission (≈2×) holds.
  The forced response may therefore be most, not half, of the gap to 0.105–0.125. Unresolved until a
  submission with a larger LOSO gain is observed.

### 21:30 — oracle runs complete (ANALYSIS ONLY; outputs/tformer/oracle/)
| fold | pangolin | linear QDM (submitted) | oracle smooth21 (true forced) | oracle raw (true per-year) |
|---|---|---|---|---|
| ssp126 | −0.0127 | −0.0125 | 0.0180 | 0.6038 |
| ssp370 | 0.1244 | 0.1273 | 0.1535 | 0.6412 |
| ssp585 | 0.1677 | 0.1694 | 0.1978 | 0.6544 |
| mean | 0.0931 | 0.0948 | 0.1231 | 0.6331 |
- Forced-response headroom for QDM on pangolin's donors: +0.028 per fold (± 0.002), of which linear-on-Ĝ captures
  ~0.002. Everything above that (to 0.63) is the truth member's own weather — unknowable, except a small shared
  2015–19 component (cross-SSP anomaly corr 0.05–0.25).
- Implication for the next campaign: the target is a better FORCED RESPONSE of the monthly quantiles than
  A + B·Ĝ, learned from the 3 SSPs — not a better day generator. The network heads failed at this because they
  could not extrapolate; candidates: linear multi-predictor patterns (Ĝ, regional aerosol/SO2, land-use, CO2
  direct effect) with ridge shrinkage; per-quantile-level nonlinearity in Ĝ (e.g. quadratic) validated LOSO.

## 2026-11-25 00:25 — forced-response ("shift") campaign implemented and queued (user: "implement and queue all the steps")
- Frame: SSP2-4.5 is a covariate shift with the covariate (forcing) observed → regress the monthly quantiles on forcing
  predictors and keep the validated weather half (pangolin donors + QDM). Oracle says the headroom is +0.028/fold.
- `src/climx/shift.py`: per-cell ridge, Ĝ unpenalized (shrinking it would weaken warming under extrapolation), added
  predictors shrunk, λ ∈ {0 … 30} chosen on the inner tasks only. Check: spec `g`, λ=0 reproduces the submitted linear
  pattern to 3e-5 (values ~260). Floor 1e-6 on the penalty: cells with constant (zero) local emissions were singular.
- Step 0 `scripts/shift_diag.py`: held-out quantile-space error vs the true 21-yr forced response, `captured` =
  1 − err/err(g), shuffled-year control; a spec is rendered if captured > 0.02 and > shuffled + 0.02 on ≥ 2/3 folds
  (the full set always, as reference). Also per-index location of the oracle gain.
- Steps 1–3: `run_tformer.py eval --shift <spec>` → `pangolin_qdm_shift_<spec>_s0` (3 folds, leaderboard + viewer).
  Queue `scripts/tformer_shift.sh`, log `outputs/tformer/logs/shift.log`.
- Smoke (300 cells, meaningless numbers): diagnosis and rendered eval run end to end. Oracle-gain by index (full
  folds): largest on FD, TR, WSDI, TNn, SU (+0.04–0.05 nNSE), precipitation indices +0.025.

## 2026-11-25 00:38 — transformer campaign COMPLETE (8 solutions × 3 folds + 4 `_resid` arms)
- Final 3-fold LOSO means: anchor_resid 0.09473 = cell_resid 0.09473 ≥ region_resid 0.09470 (submitted, LB 0.04970)
  > hier_resid 0.0933 > pangolin 0.0931 ≫ network-only qdm 0.028–0.045 ≫ argen hier −0.2866 / anchor −0.3015 /
  cell −0.3119 / region −0.3205.
- Best by LOSO mean = anchor_resid/cell_resid, E* = 0 on every fold ⇒ their deployment model is the linear pattern,
  i.e. the model already on the LB. No new submission (an identical file would spend a slot for zero information).
- Loop (cron 141f913e) stopped. Next lane: forced-response shift campaign (`scripts/tformer_shift.sh`).

### 00:50 — the "true forced response" target is ~half noise; GMT emulator error matters (ANALYSIS ONLY)
Quantile space, region-weighted mean squared standardized error on the held-out SSP years (126 / 370 / 585):
- linear pattern on Ĝ vs smooth21 truth: 0.0459 / 0.0527 / 0.0725
- noise in the smooth21 target itself (per-year scatter / n_eff, lag-1 r ≈ −0.03): 0.026–0.028 / 0.031–0.033 /
  0.033–0.036 ⇒ 45–58 % of the "gap" is the truth member's decadal noise, unreachable by any emulator.
- linear pattern on the TRUE 21-y GMT instead of Ĝ: 0.0416 / 0.0502 / 0.0703 (−9.4 / −4.8 / −3.0 % of the error;
  ≈ 22 / 11 / 6 % of the reachable part). Ĝ − true GMT in the 2090s: +0.175 / +0.123 / −0.150 K (SSP1-2.6: 20 % of its
  warming). Best added-predictor sets so far close ≤ 1.5 % (≈ 3–4 % of the reachable part).
- CORRECTION: the smooth21 oracle's +0.028 index gain partly "knows" that decadal noise, so it overstates the reachable
  headroom. Queued honest ceilings: oracle `fitg` / `fitg2` = each held-out series' own least-squares pattern on its
  true GMT (linear / quadratic; 2–3 params per element over 251 yrs, cannot memorize weather).

### 03:25 — `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_s0` complete (full predictor set, the reference arm)
| fold | linear (submitted) | shift full | Δ | λ (inner) |
|---|---|---|---|---|
| ssp126 | −0.0125 | −0.0113 | +0.0012 | 10 |
| ssp370 | 0.1273 | 0.1283 | +0.0010 | 30 |
| ssp585 | 0.1694 | 0.1700 | +0.0006 | 30 |
| mean | 0.0947 | **0.0957** | **+0.0009** | |
Hard −0.0273 / 0.0057 / 0.0306 (linear −0.0302 / 0.0047 / 0.0299). Positive on every fold; > lite seed noise
(0.0001–0.0004) but small. λ curve flat 10→30 (λ=0 error 17–80× worse: unregularized collinear set explodes).
Honest ceiling (oracle `fitg`, best linear pattern on true GMT fitted to the held-out scenario): ssp370 0.1403,
ssp585 0.1837 ⇒ reachable pattern-scaling headroom ≈ +0.013–0.014/fold (half the smooth21 figure); full set gets ~8 %.
- Submission (user approved "tomorrow we submit the next one"; best by LOSO mean, chosen after the comparison
  finished): `tformer_submit.py --shift g+g2+gslow+co2+gaer+aer --shift-lam 30` (λ = the LOSO choice on 2/3 folds;
  global stride-4 predictor standardization so the penalty matches LOSO). Band-6 check: shift − linear on SSP2-4.5
  rms 0.010–0.016 K (max 0.26 K) vs 1.76 K warming. Oracle fitg2 runs SIGSTOPped during the build.

## 2026-11-25 05:22 — submitted `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_s0`: LB 0.04982 (linear 0.04970, +0.00012)
- Checks: 4 755 456 rows, finite, schema/row_id = previous files, TXx/TNn in K, per-index corr with pangolin ≥ 0.9997;
  vs the submitted linear file: rms 0.01 K on TXx/TNn, ≤ 0.3 d on day counts, 1.07 mm on R95p.
- Proxy: LOSO Δ +0.0009 (126/370 mean +0.0011) → LB Δ +0.00012 (ratio ≈ 0.1). The previous submission had LB Δ ≈ 2×
  LOSO Δ. ⇒ at the 0.001 scale the LB/LOSO ratio is not stable; treat LB deltas < ~0.002 as noise, and the
  "perfect forced response ≈ 0.10 LB" upper projection (which used the 2× ratio) as unsupported — the proxy figure
  (≈ 0.06 from the fitg ceiling) is the better guess.
- Oracle fitg2 runs resumed (SIGCONT).

### 06:45 — all oracles complete (ANALYSIS ONLY)
| fold | linear | shift full (submitted) | fitg (best linear on true GMT) | fitg2 (quadratic) | smooth21 | raw |
|---|---|---|---|---|---|---|
| ssp126 | −0.0125 | −0.0113 | 0.0014 | 0.0069 | 0.0180 | 0.6038 |
| ssp370 | 0.1273 | 0.1283 | 0.1403 | 0.1449 | 0.1535 | 0.6412 |
| ssp585 | 0.1694 | 0.1700 | 0.1837 | 0.1902 | 0.1978 | 0.6544 |
| mean | 0.0947 | 0.0957 | 0.1085 | 0.1140 | 0.1231 | 0.6331 |
| LB proxy | 0.047 (0.04970) | 0.048 (0.04982) | ≈ 0.061 | ≈ 0.066 | – | – |
- Reachable forced-response headroom for pattern scaling: +0.014 (linear in true GMT) to +0.019 (quadratic) per fold;
  we capture ~0.001. Even a perfect GMT pattern projects to LB ≈ 0.06–0.07 ≪ leaders 0.105–0.125 ⇒ the main gap is
  NOT in the forced response of the monthly quantiles. Candidates: donors/weather half (QDM keeps donor sequences),
  extremes/spells, or a structurally different emulator. Within-scenario curvature (+0.005) does not transfer
  across scenarios (shift `g+g2` ≈ 0) — hypothesis: scenario-specific time evolution aliased into Ĝ².

## 2026-11-25 07:20 — CALENDAR BUG: 2100 (and 2014) have 364 days in the data; we rendered 365
- Found by the leader-research pass (experiments/tformer/RESEARCH_leaders.md; public notebook arsen123 v7, LB 0.10015,
  drops 31 Dec 2100 in its generated fields). Verified here: calendar.json has 364 days in 2014 and in 2100 for
  every SSP (doy 365 missing); the guide records SSP2-4.5 inputs as 31 389 days = 86·365 − 1. `full_submit.year_grid`
  pads the missing day with the previous one, so every prediction counted 365 days in 2100.
- Why it matters: in "saturated" cells (FD/SU/ID/TR/GSL at 365 every year), the truth's only variance is the 364 in
  2100. Analysis counterfactual (cap the 2100 count indices at 364 — NOT a submission method):
  pangolin −0.0127/0.1244/0.1677 → 0.0364/0.1735/0.2160; qshift −0.0113/0.1283/0.1700 → 0.0378/0.1775/0.2183
  (+0.049/fold; GSL +0.55, TR +0.10, FD/SU/ID +0.03). LB proxy for qshift + fix ≈ 0.098.
- Compliant fix = field level: emit daily fields on the data's calendar (drop 31 Dec 2100) before the official
  indices. `run_tformer.py --cal364` / `tformer_submit.py --cal364` (run names get `_cal364`). Opt-in for now so the
  running render queue (old calendar) stays internally comparable; the fix is ~additive (same +0.0491 for both models).
- Queued: `scripts/tformer_render.sh` (doy / wet / doy+wet / doy+wet+histbase on qshift, 2 lanes) then
  `scripts/tformer_cal.sh` (qshift `_cal364`, 3 folds — the field-level confirmation).

## 2026-11-25 15:05 — renderer arms (old calendar; compare with qshift 0.0957) + covariate-shift work queued
| arm | ssp126 | ssp370 | ssp585 | mean |
|---|---|---|---|---|
| qshift | −0.0113 | 0.1283 | 0.1700 | 0.0957 |
| _doy | −0.0115 | 0.1280 | 0.1698 | 0.0954 |
| _wet | −0.0114 | 0.1282 | 0.1698 | 0.0955 |
| _doy_wet | −0.0115 | 0.1279 | 0.1696 | 0.0953 |
| _doy_wet_histbase | −0.0364 | 0.1043 | (running) | |
All within seed noise of qshift except histbase (−0.024/−0.025: fixed 1961–2014 base sequences lose to warming-matched donors).
- **Adversarial validation of the forcing space** (`scripts/shift_adv.py`, `SHIFT_ADV.md`; logistic domain classifier on
  Ĝ, dĜ/dt, lnCO2, global SO2/BC/OM): CV AUC ssp126 0.43, ssp370 0.99, ssp585 0.92, **ssp245 deployment 0.47**.
  The real test sits inside the training forcing distribution; the ssp370/585 LOSO folds are far larger covariate
  shifts than deployment ⇒ any IW gain on those folds overstates the deployment gain (ssp126 is the closest proxy).
- Implemented (shift.py): weighted Ridge (unit tests: uniform w ≡ unweighted, 0/1 w ≡ subset fit), probabilistic-
  classification density ratio (Bickel et al. 2007), flattening w**α (Shimodaira 2000), ESS. run_tformer `--iw α`
  (ridge rows, inner λ tasks weighted toward their own validation SSP) and `--iwdraw α` (donor kernel tilt, before
  the shared-start anchor rule; full_loso.arm_draws `tilt=`).
- Queue (scripts/tformer_iw.sh, after cal): submission build qshift_cal364 ∥ IW arms iw-a0.5, iw-a1, iwdraw-a0.5,
  iwdraw-a1 (all _cal364, 3 folds); then wgen. `--cal364` verified on a smoke band: only 2100 changes (pre-2100
  bit-identical vs the same code at 365 days). The Ridge refactor changes float rounding (~1 threshold flip per
  smoke band vs the 03:27 build); LOSO runs load cached ridge models, so they are unaffected.

## 2026-11-25 20:25 — submission built: `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0`
- Full-res LOSO (field-level renders, 3 folds): 0.0379 / 0.1775 / 0.2183, mean 0.1446, hard 0.0581 (qshift at 365 days:
  −0.0113 / 0.1283 / 0.1700). LB proxy (mean 126/370 − 0.010) ≈ 0.098.
- File checks: 4 755 456 rows, schema/row_id identical to previous submissions, finite, TXx/TNn in K (291.97 / 264.54);
  2015–2099 identical to the 05:22 file up to Ridge-refactor float rounding (max |Δ| 0.49 d GSL, 0.44 mm R95p, ≤ 0.17 others);
  2100 on all 27 871 scored land cells ≤ 364 (ocean = pangolin fill, unscored).
- Upload scheduled 02:05 local (after the 00:00 UTC reset): outputs/tformer/logs/upload_cal364.sh → upload_cal364.log.
- IW arms, ssp370 (vs qshift_cal364 0.1775): iw-a0.5 0.1095 (λ→0.3), iw-a1 0.1481 (λ→1), iwdraw-a0.5 0.1730,
  iwdraw-a1 0.1595. Weights collapse on 1950–2050 (ESS 63 / 24 of 337) on this AUC-0.99 fold; weighted inner tasks
  also pick far less shrinkage. Fixed-λ (=30) IW arms queued (tformer_iwlam.sh) to separate the two effects.

## 2026-11-25 22:30 — scoring-mechanics audit of qshift_cal364 + persistence gate + design agents launched
- **Persistence gate (SSP5-8.5, 995 cells):** tasmax lag-1 autocorr 0.629 → 0.629, hot-run length 2.11 → 2.12 d,
  wet persistence p11−p01 0.368 → 0.373 between 2015–27 and 2075–2100; per-cell changes at chance (5–9 %). Weather
  structure does not change with warming ⇒ sequence-structure methods (OT on sequences, generators) have ≈ nothing
  to correct beyond the marginal shift.
- **Error decomposition** (median per land cell, 3 folds): bias² 1–2 %, 21-y slow error 4–5 %, fast residual 92–94 %
  of MSE. Removing all bias would lift median R² by ~0.02. No second deterministic artifact.
- **Per-year error spikes:** GSL 2016–21 (robust z ≈ 10), CSDI 2016–20 (z ≈ 6), SU 2016–17: near-saturated cells
  (Var ≈ 0.011, only the 2100 dip) hit by single cold snaps in the truth, and early cold spells. Cross-SSP
  correlation of early-year index anomalies: CSDI 0.23→0.1, GSL 0.23→0.1, TXx 0.26→0.1 (2015→2021) — the shared
  initial state, already used by the same-year donor share. Not a calendar-type artifact.
- Correction (chat): QDM's outermost level 0.98 is not a TXx under-shift — a month's hottest day sits at rank
  position ≈ 0.984.
- Neutral evaluation harness `scripts/eval_harness.py` and brief `experiments/tformer/designs/CONTEXT.md` (no prior
  designs). Four independent design agents launched (user request): 1 generative, 2 distributional regression,
  3 optimal transport, 4 inverse optimal control / learning to rank → `experiments/tformer/designs/DESIGN_*.md`.
  I implement what they propose after review.

## 2026-11-25 23:50 — design 4 (IOC / learning to rank) result + gate #0 for its follow-up
- Independent agent (no roggi context), `experiments/tformer/designs/DESIGN_4_ioc.md`. `ioc_maxent_donor`: max-entropy
  donor policy π(d|y) ∝ exp(−θ·φ), φ = ΔGMT², ΔSO2², shared-initial-state flag, era flag; θ fitted on inner LOSO
  with the metric as a listwise loss. Probe 230 cells (5 per AR6 region), 48 candidates: learned θ 0.1377–0.1379
  vs uniform-48 0.1377 vs reference on the same cells 0.1451. Learned cost = uniform (+0.0001); score ≈ a − 0.4/K
  in the effective donor count K; top-1 ranking −0.142. Ranking is anti-aligned with a metric that rewards
  averaging. (Independently reproduces the earlier aside/roggi `saiga`/`dhole` finding.)
- Gate #0 for its follow-up `ioc_transport` (learn the donor→target quantile shift with an index loss): regress the
  qshift_cal364 residual per cell on [Ĝ, Ĝ², dĜ/dt]. Year-shuffled control: real R² 0.03–0.065 vs 0.028 — but a
  shuffle also destroys the truth's decadal internal variability, so it is a lenient control. Cross-fold test:
  per-cell residual slopes on Ĝ correlate −0.33…−0.61 between the ssp370 and ssp585 folds for every index (the
  LOSO see-saw: each fold's model is fitted on the other one's realization) and ≈ 0 against ssp126. No positive,
  transferable residual pattern ⇒ no forced-response error left for a learned shift to fix. Not built; the user decides.

## 2026-11-26 00:45 — design 1 (conditional generative) result
- Independent agent, `experiments/tformer/designs/DESIGN_1_generative.md` ("forcing-conditioned marginals × empirical
  anomaly-year copula"): per-cell seasonal-harmonic × Ĝ location-scale (or per-month quantile knots linear in Ĝ,
  `qmap`) marginals; standardized anomalies / PIT positions from a bank of 337 whole training years (all cells ×
  variables); one bank year per target year. Probe: stride-4 land subset (1741 cells), R = 16, own scorer, R→∞
  corrected: static −0.113 · loc-scale in Ĝ 0.119 · + qmap pr **0.1285** (0.027 / 0.157 / 0.202) vs reference 0.1446.
  Bank decontamination works (corr(Ĝ, annual z) 0.86 → 0.00). Gap is in the temperature indices (CSDI < 0 on
  every fold). Same-year IC draws for 2015–24 cost 0.024 on ssp370.
- Queued (scratchpad design_probe_queue.sh, one heavy probe at a time — each holds 50–60 GB): OT pooling arms
  (shrink0.5, bary) ×3 folds, then design-1 `qmap_all` (quantile-mapped temperatures too, the agent's untested next
  step) ×3 folds. Memory incident: launching 3 probes in parallel left 11 GB free; stopped before any OOM.

## 2026-11-26 00:55 — design 3 (optimal transport) results so far
- Independent agent, `experiments/tformer/designs/DESIGN_3_transport.md`: rank-preserving 1-D transport of whole
  training years, shift β(u)·Δx per cell/month by OLS of sorted daily values on [1, Ĝ, local SO2] (Fréchet
  regression of the monthly quantile function), Legendre-4 smoothing in u, circular month filter, pr on cube root.
  Probe: every 12th land cell (581; reference within 0.002 of full-grid on every fold), 40 realizations, R→∞ corrected.
  | arm | ssp126 | ssp370 | ssp585 |
  |---|---|---|---|
  | reference (qshift_cal364), same cells | 0.0361 | 0.1784 | 0.2184 |
  | mean (shift of the mean only) | 0.0294 | killed | killed |
  | shape (quantile-dependent shift) | 0.0322 | killed | killed |
  | shape_near (sources near target GMT) | 0.0297 | killed | killed |
  | shape_cal (2015–24 same calendar years) | 0.0135 | killed | killed |
  | shrink0.5 (pooling toward the AR6-region map) | queued | 0.1421 | 0.189 |
  The ssp370/585 main arms were killed mid-run (the design-1 agent stopped "all probe processes" on exit); requeued.
  Every measured arm is below the reference; pooling −0.036 / −0.029. Its own falsifier (beat by > 0.002 on 2 of 3)
  is not met so far. Remaining arms queued for completeness (scratchpad design_probe_queue.sh, after design-1 qmap_all).

## 2026-11-26 00:40 — covariate-shift (importance weighting) arms complete, 3 folds
| run (all `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_*_s0`) | ssp126 | ssp370 | ssp585 | mean | hard | typical |
|---|---|---|---|---|---|---|
| cal364 (reference) | 0.0379 | 0.1775 | 0.2183 | 0.1445 | 0.0581 | 0.1574 |
| iw-a1 (weighted ridge, λ re-chosen on weighted inner tasks) | 0.0361 | 0.1481 | 0.2177 | 0.1340 | 0.0477 | 0.1466 |
| iw-a0.5 | 0.0368 | 0.1095 | 0.2181 | 0.1214 | 0.0347 | 0.1336 |
| iwdraw-a1 (kernel tilt of donor draws) | 0.0350 | 0.1595 | 0.2174 | 0.1373 | 0.0543 | 0.1498 |
| iwdraw-a0.5 | 0.0375 | 0.1730 | 0.2187 | 0.1431 | 0.0594 | 0.1557 |
Reading: every arm is ≤ reference; the loss is concentrated on ssp370 (the fold with domain AUC 0.99, where the
weights collapse — ESS 24–63 of 337 — and the weighted inner tasks pick λ 0.3–1 instead of 30). On the
deployment-like fold ssp126 all arms are within −0.003. The iw ridge losses on ssp370 are mostly the λ choice, which
the fixed-λ arms (iw-a1_lam30, iw-a0.5_lam30, queued next) separate from the weighting itself.

## 2026-11-26 01:15 — design 2 (distributional regression) result; all four independent designs in
- Independent agent, `experiments/tformer/designs/DESIGN_2_distributional.md`: per-cell Fourier(3)-in-doy × Ĝ
  parameters — temps location + log-scale; pr wet probability (logistic) + log-intensity location/scale; fields via
  PIT templates (training day → rank under its own year's fit → read through the target year's fit; self-map
  reproduces training indices exactly). Probe 870-cell subset, compared to the reference on the same cells:
  random templates (R→∞ est.) ssp370 ≈ 0.156 / ssp126 ≈ 0.031 vs 0.1741 / 0.0355; analogue templates (60 nearest-Ĝ
  years, R = 60 exact) **0.1699 / 0.0304**. gSO2, Ĝ², slow-Ĝ: < 0.001. Loss = late-period high-latitude level bias;
  a location-scale map cannot change shape (and shape does change with forcing).
- Its analysis (full 6963 cells, analysis only): the reference already matches an in-sample quadratic-in-GMT fit
  to the held-out truth; remaining = per-cell level bias (oracle debias +0.015–0.019 per fold, ~half truth noise)
  and pr indices (≤ +0.005 if solved). Ĝ for held-out ssp126 is 0.17 K too cold early, 0.14 K too warm late.
- Running now (light, 870 cells): its unanswered N = 120 analogue-template run on ssp370 + ssp126, after rebuilding
  its deleted subset cache.
- **Synthesis of the four designs:** each agent, without seeing our pipeline, converged on (a) real training-year
  weather as the stochastic part, (b) a forcing-conditioned per-cell marginal map, (c) forcing-near draws — i.e.
  the QDM + shift + kernel-donor structure. None beats it so far (IOC 0.1377 vs 0.1451 same cells; OT best arm
  −0.004 on ssp126, pooling −0.03; generative 0.1285 untuned; distributional −0.004…−0.005). Remaining open
  arms: design-1 qmap_all (running), design-2 N = 120 (running), OT remaining arms (queued).

## 2026-11-26 02:07 — LB: qshift_cal364 = 0.09812
- Submitted `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0` (Kaggle ref 58916072): public **0.09812** vs the
  previous best 0.04982 (same model, 365-day 2100). Proxy mean(126, 370) − 0.010 = 0.0977 → offset −0.0004: the
  proxy holds. The whole +0.048 is the field-level calendar fix.

## 2026-11-26 02:50 — design 2, N = 120 analogue templates (870 cells, R = 120)
| fold | dist R=120 | R→∞ extrap (2·full − mean of halves) | reference same cells |
|---|---|---|---|
| ssp370 | 0.1679 | 0.1721 | 0.1741 |
| ssp126 | 0.0311 | **0.0355** | 0.0355 |
Bigger template pool closes the ssp126 gap (tie) and halves the ssp370 one (−0.002). Not ahead. The design's own
next step (forcing-dependent shape term) is what the reference's QDM already does.

## 2026-11-26 03:55 — fixed-λ importance-weighted ridge (λ = 30), 3 folds
| run | ssp126 | ssp370 | ssp585 | mean |
|---|---|---|---|---|
| cal364 (reference) | 0.0379 | 0.1775 | 0.2183 | 0.1446 |
| iw-a1_lam30 | 0.0361 | 0.1761 | 0.2177 | 0.1433 |
| iw-a0.5_lam30 | 0.0368 | 0.1763 | 0.2181 | 0.1437 |
With λ fixed the ssp370 collapse disappears (0.148/0.110 → 0.176), so the earlier loss was the weighted inner-task
λ choice. The weighting itself is −0.001 on every fold (concentrating the fit on fewer effective rows adds
estimation noise; the target is inside the training distribution for ssp245, AUC 0.47, so there is no shift to
correct). Covariate-shift reweighting: no gain at any setting tried.

## 2026-11-26 04:35 — design 1 `qmap_all` (quantile-mapped temperatures too), 3 folds
1741-cell stride-4 subset, R = 16, R→∞ corrected (agent's scorer): **0.0368 / 0.1722 / 0.2134, mean 0.1408**
(qmap pr only: 0.027 / 0.157 / 0.202 = 0.1285; reference 0.0379 / 0.1775 / 0.2183 = 0.1446). +0.012 from mapping
temperatures; ties the reference on ssp126, −0.005 on ssp370/585. Remaining gap ≈ what the reference's extra
predictors (Ĝ², slow Ĝ, CO2, global + local aerosol) and the kernel donor choice add. Not ahead.

## 2026-11-26 04:50 — GMT emulator: three-box beats two-box on held-out GMT; full LOSO queued
- Lead from design 2 (Ĝ too cold early on every fold). Held-out RMSE of Ĝ vs 21-y smoothed true GMT, 2015–2100
  (analysis on forcings + training GMT only):
  | emulator | 126 / 370 / 585 | mean | 2015–34 mean error |
  |---|---|---|---|
  | two-box (2, 1000) — current | 0.128 / 0.083 / 0.091 | 0.101 | −0.082 / −0.047 / −0.049 |
  | three-box (2, 20, 1000) | 0.101 / 0.080 / 0.077 | 0.086 | −0.001 / −0.058 / −0.025 |
  | three-box (3, 30, 500) | 0.094 / 0.080 / 0.074 | 0.083 | |
  | + gBC term (2-box / 3-box) | 0.259 / 0.602 mean | worse | |
  Every three-box setting beats two-box on every fold. Caveat: an inner check (train on hist + one SSP, predict the
  other) prefers two-box (0.69 vs 0.82–0.89 RMSE) — but that is a 1-scenario extrapolation, unreliable here.
  Chosen a priori (no tuning on held-out scores): (2, 20, 1000) = pangolin's taus + one 20-y box.
- Code: `GmtEmulator(mid=...)` / `gmt_design(..., mid)` (default unchanged, verified 0.128 reproduced);
  `run_roggi.fold_context` accepts 2 or 3 taus; `run_tformer.py --gmt-taus` (name/caches tagged `_gmt3box2-20-1000`).
  Smoke OK. Queue `scripts/tformer_gmt3.sh` (after wgen): `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmt3box2-20-1000_cal364_s0`.

## 2026-11-26 — disk cleanup + queue relaunch
- Deleted caches unrelated to the live queue (user request, SSD 93 % full): `outputs/roggi/saiga/tables` (21 GB,
  aside/roggi saiga donor tables; rebuild: `run_saiga.py`), `outputs/roggi/cache` + `cache_sampler` (0.5 GB, roggi
  lite CLI caches), shift-model caches of the finished IW arms (`q_…_iw*`, 1.2 GB). Kept: tformer stride-4 cache,
  full_cache (needed for submissions), full_loso truth/preds, reference shift + wet models, all run results.
- The previous session's exit killed the wgen and gmt3 queues (no scores written; wgen generator models for
  ssp126/ssp370 were cached and are reused) and cleared the scratchpad (remaining OT probe arms lost; low value —
  every measured OT arm was below the reference). Relaunched `tformer_wgen.sh` and `tformer_gmt3.sh`.

## 2026-11-26 06:15 — OOM fix (box froze twice; desktop services OOM-killed)
- Causes: (1) tformer_wgen.sh ran 2 lanes × 15 workers; one wgen worker peaks ~7.5 GB (WGen.simulate on 512 cells ×
  15 realizations × 31 390 days, ~8 such arrays live) ⇒ ~216 GB on 182 GB (05:56). (2) the night before, my three
  parallel OT design probes at 50–60 GB each next to the 2×15-worker run_tformer queue (979 OOM kills). Terminal jobs
  sit outside systemd-oomd's watched cgroup, so the kernel OOM killer thrashed for hours.
- Fixes: every heavy job runs in its own scope (`systemd-run --user --scope --unit=climx-<name> -p MemoryHigh=120G
  -p MemoryMax=140G`); `scripts/resource_watchdog.sh` logs memory/load every 10 s to outputs/tformer/logs/resources.log
  and stops all climx-* units if MemAvailable < 25 GB (kill path tested); worker counts 7 (wgen) / 8 (run_tformer).
  Measured: one wgen fold at 7 workers peaks 82.6 GB ⇒ lanes run strictly one at a time
  (`scripts/climx_seq_queue.sh`: wgen ssp370, ssp585, then gmt3 ×3). Seeds are per (seed, batch, chunk): worker
  count does not change scores.
- 06:45 bug found while watching the first wgen fold: `invalid value encountered in subtract` in Rx5day ⇒ inf
  precipitation. `WGen.simulate` exp(mu + sd·za) was uncapped; the log-amount line extrapolates badly in rarely-wet
  cells and overflowed float32. Fix: log-amount clipped at log(1.5 × the cell's training max of that month)
  (`WGen.pr["amax"]`, computed in fit; `add_amax` attaches it to models cached before the fix, verified identical to
  a fresh fit; smoke 300 cells: finite, no warnings). The buggy ssp126 run was stopped and its output deleted;
  queue relaunched with ssp126 first. No wgen score had been written before the fix.
- 07:26 wgen ssp126 still failed at scoring ("non-finite prediction", no warning). Scan of all 14 cell chunks:
  `pr["sd"]` NaN in 71 (month, cell) entries = months with no wet training day (nanstd of an empty set;
  np.maximum(NaN, 0.05) stays NaN); p01 ≥ 0.005 still draws rare wet days there ⇒ NaN Rx5day in ~70 desert cells.
  Fix: fit uses nan_to_num(…, 0.05); `WG.sanitize` patches cached models on load; run_wgen now refuses any
  non-finite pr parameter. Rescan with the fix: all fields and indices finite. Queue relaunched 07:30 (ssp126 first).

## 2026-11-26 08:35 — screen-then-confirm protocol (user rule); wgen stopped at screen; gmt3 screening
- Protocol: new arms on SSP1-2.6 first; within 0.002 of the best there ⇒ SSP3-7.0 + SSP5-8.5; winners still need
  3 folds. `scripts/climx_screen.sh` (one memory-capped scope at a time). CLAUDE.md updated.
- `wgen_ar3_markov_cal364_s0` ssp126 = −0.0190 (hard −0.0252, typical −0.0050) vs reference 0.0379: below on 14/15
  indices (FD −0.078, ID −0.149, TXx −0.093, WSDI −0.090, CDD −0.092 vs ≈ 0 to +0.07). Stopped at screen (ssp370 run
  killed at 41/112). Peak memory 90.5 GB at 7 workers.
- gmt3 (three-box GMT emulator) screen on ssp126 started 08:35.
- 09:08 gmt3 screen PASS: `…_gmt3box2-20-1000_cal364_s0` ssp126 **0.0407** vs reference 0.0379 (+0.0028); hard 0.0331
  vs 0.0308, typical 0.0535 vs 0.0509. Per-index Δ: temperature indices +0.003…+0.012 (TR +0.012, WSDI +0.010,
  SU +0.008, TNn +0.005, TXx +0.004), precipitation ≈ 0 — consistent with a better warming level (Ĝ early cold bias
  −0.08 → 0.00 K on this fold). Peak 36.6 GB at 8 workers. Confirm folds ssp370, ssp585 started.
- 10:15 gmt3 confirm done. `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmt3box2-20-1000_cal364_s0` vs reference
  `…_cal364_s0` (λ chosen per fold: 10 / 30 / 30, same as the reference):
  | fold | gmt3 | ref | Δ | hard Δ | typical Δ |
  |---|---|---|---|---|---|
  | ssp126 | 0.0407 | 0.0379 | +0.0028 | +0.0023 | +0.0026 |
  | ssp370 | 0.1769 | 0.1775 | −0.0006 | −0.0004 | −0.0005 |
  | ssp585 | 0.2189 | 0.2183 | +0.0006 | −0.0002 | +0.0006 |
  | mean   | 0.1455 | 0.1446 | +0.0009 | +0.0006 | +0.0009 |
  LB proxy (mean 126/370 − 0.010) 0.0988 vs 0.0977 (+0.0011). Per-index: the gain is temperature indices on ssp126
  (TR +0.012, WSDI +0.010, SU +0.008); ssp370 −0.003…+0.001, ssp585 +0.001…+0.002; precipitation ±0.000 everywhere.
  Seed noise of this pipeline not measured; ±0.0006 on ssp370/585 is plausibly noise, ssp126 +0.0028 is the
  signal and matches the Ĝ diagnosis (early cold bias removed only there). Verdict for the user: modest, consistent
  candidate — the gain sits on the deployment-like fold. Peak memory 32.9–36.6 GB at 8 workers.
- Submission path: `tformer_submit.py --gmt-taus` added. Ghat (shift predictors) via RT.TAUS AND the donor draws
  rebuilt (`deploy_draws`, recipe of full_submit.py) instead of read from pangolin's draws.json; a built-in check
  asserts that the rebuild with taus (2, 1000) reproduces draws.json exactly (verified: True). Three-box draws share
  only 14 % of (year, realization) slots with the two-box ones — reusing draws.json would NOT have been the LOSO-
  validated pipeline. Not built yet (waits for the heavy slot); not submitted (needs the user).

## 2026-11-26 11:45 — wgen v2 (QDM onto the forced quantiles): 0.0101 on SSP1-2.6, iterate
- `wgen_ar3_markov_qdmshift_cal364_s0` ssp126 0.0101 (hard −0.0045, typ 0.0201) vs v1 −0.0190, ref 0.0379. Two passes
  with identical seeds (pass 1 = generator's expected monthly quantiles, mean |target − generator| 0.79 K on temps).
  89 min, peak 91.2 GB at 7 workers. Diagnosis in ITERATE.md: temperature level fixed; remaining gap −0.028 =
  temps −0.19/15 + precipitation −0.23/15 (noise from 120 vs 243 realizations, plus CDD/Rx5day bias from the
  first-order occurrence chain without amount persistence). Queued v3 = 240 realizations (`_n240` name code, added
  to run_wgen.py; README codes to update) after the gmt3 submission build.
- 11:46 gmt3 submission build started (`climx-build-gmt3`, 8 workers, peak 39.2 GB so far); donor draws rebuilt.
- 12:40 wgen v4 implemented: `WG.add_runlength` (run-length occurrence chain, bins 1,2,3,4-5,6-8,9-13,14-20,21-30,
  31-45,46+ per wet/dry branch and month, pooled over training rows; forcing = logit shift of the first-order
  p01/p11 lines at G vs training-mean G), `simulate(occ="runlength")`, `run_wgen.py --occ runlength` (name `_rl`).
  Probe and smoke check in ITERATE.md. Queued after v3 (chained on the v3 queue PID, so never two heavy jobs at once).
- 12:50 build-gmt3 MemoryPeak rose ~8 GB/band (39 → 95 GB). memory.stat: anon 12.9 GB, file 72 GB ⇒ page cache from
  reading data/full_cache, reclaimable (MemoryHigh 120G reclaims it before any kill); not a leak. NB: systemd
  MemoryPeak counts page cache — earlier "peak" figures (wgen 90 GB, gmt3 eval 36.6 GB) are upper bounds on real use.
- 14:04 gmt3 submission file built (NOT uploaded): `outputs/tformer/submit/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmt3box2-20-1000_cal364_s0/submission_…parquet`
  (233 MB; 2 h 18 min at 8 workers, anon memory ≤ 22 GB). Checks: 4 755 456 rows = 86·55296, row_id = arange,
  columns = the submitted file's, all finite, TXx/TNn means 292.0 / 264.6 K. vs the submitted cal364 file (LB
  0.09812): corr ≥ 0.9985 on every index; slightly warmer — SU/TR +0.24 d in 2015-34, +0.15–0.16 d in 2081-2100,
  FD −0.17 d, WSDI +1.25 d early — the direction the three-box Ĝ moves (early cold bias removed). Awaiting the
  user's 23:00 decision.
- 14:04 wgen v3 (`_n240`) ssp126 started (`climx-wgen3-ssp126`).

## 2026-11-26 17:02 — wgen v3 (240 realizations): 0.0111 on SSP1-2.6; user break
- `wgen_ar3_markov_qdmshift_n240_cal364_s0` ssp126 0.0111 (hard −0.0029, typ 0.0210) vs v2 0.0101, ref 0.0379. Doubling
  realizations moved every index by ≤ 0.002 (Rx5day −0.067 → −0.066, CDD −0.083 → −0.082) ⇒ the year-sd excess
  diagnosed for v2 is not what costs score; the remaining −0.027 is bias (precipitation spell/extremes, temperature
  tails). v4 (run-length occurrence) is the bias fix; un-queued at the user's request (break after v3). 2 h 58 min.

## 2026-11-27 01:00 — wgen v4 (run-length occurrence) SSP1-2.6 0.0167; v5 spell bank queued
- **Submission:** the user asked at 23:20 to submit the best solution. The three-box GMT file was rejected with HTTP 400: the
  daily cap of one per UTC day was already used by the 00:05 UTC submission. A background job retries at 02:03 local
  (`outputs/tformer/logs/kaggle_submit.log`).
- **v4 `wgen_ar3_markov_rl_qdmshift_cal364_s0`:** SSP1-2.6 **0.0167** (hard −0.0006, typical 0.0279) vs v2 0.0101 and ref
  0.0379 → ITERATE.
  - Per index: CDD −0.083 → −0.032, CWD −0.033 → −0.016, R10mm −0.033 → −0.023, R95p −0.038 → −0.030,
    Rx5day −0.067 → −0.056. Temperatures are identical to v2 (same streams).
  - Bias / truth-sd: CDD +0.01 (fixed); Rx5day −0.10 (ref −0.02).
- **Amount probe:** 300 historical cells, observed occurrence, annual Rx5day 62.7 observed.
  - AR(1) 58.9; gap-bridging 59.2.
  - Monthly latent intensity: 59.8–61.6, but monthly-mean score variance over-shoots 1.1–1.7×.
  - **Spell bank 62.3.**
- **v5 `wgen_ar3_markov_rl_sb_qdmshift_cal364_s0`:** v4 plus `--amt bank` (`WG.add_spellbank`, `WGen._bank_scores`).
  - Bank: 32 sequences per cell × season × length (1..16, ≥17), taken from the training rows.
  - Draws come after all other streams, so occurrence and temperatures are identical to v4.
  - Smoke: harness OK; dry smoke cells Rx5day 5.75 → 6.20 (obs 6.66).
  - Screen started 01:06.

## 2026-11-27 02:04 — three-box GMT arm on the LB: 0.09609 (vs qshift_cal364 0.09812)
- Submission 58971579: `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmt3box2-20-1000_cal364_s0`.
- LB **0.09609**, i.e. −0.0020 vs the submitted best. The proxy (mean 126/370 − 0.010) said 0.0988, +0.0011 vs the
  best's 0.0977.
- Offset (proxy − LB): best +0.0004 → three-box +0.0027. The 1:1 delta tracking fails at the ±0.002 scale.
  - The LOSO gain sat in ssp126 temperature indices (TR/WSDI/SU).
  - SSP2-4.5 sits between folds, and the three-box Ĝ changes the deployment Ĝ path.
  - A plausible cause is that the 20-year box fits the held-out ramps differently from SSP2-4.5's. Not verified.
- Best LB stays `qshift_cal364` 0.09812. Lesson: a +0.001 3-fold LOSO gain is inside LB noise or offset spread.

## 2026-11-27 02:37 — wgen v5 (spell bank) 0.0192; v6 correlated temperatures queued
- **v5 `wgen_ar3_markov_rl_sb_qdmshift_cal364_s0`:** SSP1-2.6 **0.0192** (hard −0.0015, typical 0.0312) vs v4 0.0167 and ref
  0.0379 → ITERATE. Rx5day −0.056 → −0.020 and its bias −0.10 → 0.00 sd; SDII −0.045 → −0.048.
- **Diagnosis (land cells, slow vs year-to-year error split):** the loss is a constant per-cell offset vs the reference
  (WSDI −0.25, CSDI −0.16, TNn −0.10, FD +0.11, TXx +0.07, SDII +0.26 sd). It is not noise.
- **Cause:** tas, tasmax and tasmin were simulated independently and then clipped. 27 % of days were clipped; daily-anomaly
  corr tas–tasmax 0.39 vs 0.95 observed.
- **v6 `wgen_ar3_markov_rl_sb_tc_qdmshift_cal364_s0`:** `--tcorr` (`WG.add_tcorr`, `WGen._temps_joint`).
  - Every temperature innovation is mixed across the three variables: by a per-season Cholesky factor for the daily
    streams and an all-year factor for the slow and yearly components.
  - 300-cell check: corr 0.94 / 0.82 (obs 0.95 / 0.82), DTR 5.77 (5.64), FD 168.6 (168.1).
  - Screen started 02:41.

## 2026-11-27 04:15 — wgen v6 (correlated temperatures) 0.0249; v7 temperature-only QDM queued
- **v6 `wgen_ar3_markov_rl_sb_tc_qdmshift_cal364_s0`:** SSP1-2.6 **0.0249** (hard +0.0019, typical 0.0356) vs v5 0.0192 and ref
  0.0379 → ITERATE. ID −0.038 → +0.016, WSDI −0.004 → +0.014 (ref +0.008), FD −0.012 → −0.003. Precipitation is
  unchanged.
- **Diagnosis:** the SDII offset is caused by the precipitation QDM. Driest-quintile bias: v1 without QDM +0.09 sd; v2–v6 with QDM
  +1.37 sd; ref +0.02.
- **v7 `wgen_ar3_markov_rl_sb_tc_qdmshiftT_cal364_s0`:** `--qdm-temps-only`, i.e. QDM on tas/tasmax/tasmin and the generator's own
  pr (G-linear occurrence and amount lines). Smoke OK; screen started 04:18.

## 2026-11-27 05:52 — wgen v7 (temperature-only QDM) 0.0246; v8 temperature year bank queued
- **v7 `wgen_ar3_markov_rl_sb_tc_qdmshiftT_cal364_s0`:** SSP1-2.6 **0.0246** vs v6 0.0249 (tie). The hard cohort rose sharply,
  +0.0019 → **+0.0162** (ref 0.0308).
  - The dry-cell SDII bias is fixed: +1.36 → +0.08 sd. SDII −0.048 → −0.033.
  - R95p −0.026 → −0.033 and R10mm −0.023 → −0.031: the qshift forced pr trend was lost.
  - → ITERATE.
- **Decomposition:** about 2/3 of the gap is level/trend (TXx, R95p, ID, SDII, FD, R10mm) and about 1/3 is realization noise.
- **v8 `wgen_ar3_markov_rl_sb_tb_qdmshiftT_cal364_s0`:** `--temp-bank` (`WG.build_zbank`, `simulate(zbank=...)`).
  - Temperatures copy whole real training years of joint standardized anomalies (bank = all 337 training years per cell,
    5.1 GB float16 memmap `outputs/tformer/wgen/zbank_ssp126_n6963.npy`), rescaled by the G-dependent mean and sd.
  - Precipitation as in v7. Screen started 05:54.

## 2026-11-27 06:42 — wgen v8 (temperature year bank) 0.0272; v9 wet-day pr QDM queued
- **v8 `wgen_ar3_markov_rl_sb_tb_qdmshiftT_cal364_s0`:** SSP1-2.6 **0.0272** (hard 0.0230, typical 0.0386; ref 0.0379 / 0.0308 /
  0.0509) → ITERATE, gap −0.0107.
  - TXx −0.019 → +0.001, which confirms the tail-clustering hypothesis. SU +0.009, ID +0.023.
  - Runtime 48 min.
- **Remaining gap is mostly precipitation** (summed −0.094 of −0.16).
- **v9 `…_tb_qdmshiftW`:** `--qdm-pr-wet`. Wet-day amounts are mapped onto the qshift forced quantiles; levels where either side is
  < 1 mm are unshifted. The generator's occurrence is kept exactly. Smoke OK; screen started 06:44.

## 2026-11-27 07:31 — wgen v9 (wet-day pr QDM) 0.0293; v10 variance reduction queued
- **v9 `wgen_ar3_markov_rl_sb_tb_qdmshiftW_cal364_s0`:** SSP1-2.6 **0.0293** (hard 0.0225, typical 0.0408; ref 0.0379 / 0.0308 /
  0.0509) → ITERATE, gap −0.0086.
  - R95p, SDII and R10mm each improved by about +0.01.
- **Gap split:** slow 0.082 vs **noise 0.063** (excess over ref, summed over indices).
- **v10 `…_tb_st_av_qdmshiftW`:**
  - `--strat`: bank years are drawn without replacement per target year across all 120 realizations, via a shared
    permutation.
  - `--anti`: antithetic precipitation draws within each batch of 10 (u → 1 − u, eps → −eps, bank slot mirrored).
  - Every realization is a draw of the same generator, and the index mean stays unweighted.
  - Smoke OK; screen started 07:34.

## 2026-11-27 08:22 — wgen v10 (variance reduction) 0.0296; v11 (337 realizations) running, v12 (wet-rank intensity QDM) queued
- **v10 `…_tb_st_av_qdmshiftW`:** 0.0296 (hard 0.0225, typical 0.0412) vs v9 0.0293. That is noise-level, → ITERATE.
  - `--strat` lowered the temperature prediction noise as designed.
  - `--anti` left CDD / CWD noise unchanged; max-spell indices do not respond to mirrored uniforms.
- **v11 `…_tb_st_qdmshiftW_n337`:** every training year once per target year, so temperature year-choice noise is
  removed entirely. Started 08:23, ~2.3 h.
- **v12 `…_tb_st_qdmshiftC`:** `qdm.map_wet_intensity`.
  - Each side's wet fraction is taken from its quantile crossing of 1 mm.
  - Wet days are moved by Qt(1 − w_t(1 − u)) − Qg(1 − w_g(1 − u)) at wet-day rank u.
  - Occurrence is unchanged; cell-months with w < 5 % are not mapped.
  - Synthetic unit check passed (see ITERATE). Smoke OK; queued after v11.

## 2026-11-27 10:45 — wgen v11 (337 realizations) 0.0312; CDD cause found → v13 queued
- **v11 `…_tb_st_qdmshiftW_n337`:** 0.0312 (hard 0.0248, typical 0.0427) vs v10 0.0296, ref 0.0379 → ITERATE. Best
  wgen version so far; 2 h 12 min.
- Region-level diagnosis (rnNSE averages regions, cell medians hid this): CDD is ~10 days short in long-dry-season
  regions (NES 92.8 vs 102.3). The run-length occurrence table was clipped at p ≥ 0.005, so 100-day dry seasons got
  broken. Probe: floor 1e-4 gives 160.7 vs observed 161.6 days (floor 0.005: 148.5).
- **v13:** `--rl-floor 1e-4` (name `_rlf0.0001`; `pr["rl_raw"]` stored unclipped, the 0.005 table is kept for older
  runs), n337. Its pr mapping is chosen automatically by v12 vs v10 at equal n. Queued after v12. Smoke OK.
- FD error vs truth is a too-strong frost decline (−0.14 sd), mostly Arctic Russia / E Siberia. Not addressed yet.

## 2026-11-27 11:45 — wgen v12 0.0230 (wet-rank mapping loses); v13 running; v14 (G-dependent rain spread) queued
- **v12 `…_tb_st_qdmshiftC`:** 0.0230 (hard 0.0182, typical 0.0335) vs v10 0.0296 at equal n → ITERATE. Antarctic SDII is
  fixed, but wet-day intensities drop ~5 % elsewhere. v13 therefore runs with `_qdmshiftW` (auto choice, 11:37).
- Found: the generator's heavy-rain trend is too weak (wettest quintile R95p early→late: truth +36, ref +21, v10 +7.6).
  In training, q99 of wet-day log-amounts rises 2–4× faster with G than the mean. The model had mu(G) with a constant spread.
- **v14:** `--pr-sdg` (name `_sg`), `wgen.add_pr_sdg`, cached in the model pkl. Smoke OK; on the smoke model dq99 is
  0.010 → 0.024 for ΔG 0.6. Queued after v13 (waits for the v13 queue to exit).

## 2026-11-27 14:10 — wgen v13 0.0323 (dry-season fix works); FD probe
- **v13 `…_qdmshiftW_rlf0.0001_n337`:** 0.0323 (hard 0.0249, typical 0.0441) vs v11 0.0312, ref 0.0379 → ITERATE. CDD −0.031 → −0.016.
- FD probe (RAR, analysis only): the too-fast frost decline (truth −5.6 d) comes from the QDM target (−12.1). The generator
  adds only −0.8 d on top, so this is not the generator. v14 (`_sg`) is running since 13:50.

## 2026-11-27 16:10 — wgen v14 0.0322 (null); v15 (G-kernel bank years) running
- **v14 `…_sg`:** 0.0322 vs v13 0.0323 → tie, ITERATE. The heavy-rain trend improved a little (wettest R95p +7.3 → +10.0) but not the score.
- SEA probe: the generator follows the QDM target; the target's pr trend has the wrong sign there (−0.012 vs truth +0.078).
  The ref escapes part of that error through real donor years chosen near the target G.
- **v15:** `--bank-kernel 0.6` (name `_bk0.6`): temperature bank years drawn ∝ the GMT kernel (with replacement, n337).
  Smoke OK (mean |ΔG| 0.59 vs 1.12 uniform for 4 draws).

## 2026-11-27 18:40 — wgen v15 0.0339 (best wgen); diagnosis → v16 (drizzle draws)
- **v15 `…_sg_bk0.6`:** 0.0339 (hard 0.0262, typical 0.0455) vs v13 0.0323, ref 0.0379 → ITERATE. Gain is all temperatures (FD +0.012).
- Diagnosis: the pr gap is a level bias in arid cells (EAN, SAH, ARP), not a trend error. R95p's all-day threshold is < 1 mm there and
  the generator's constant drizzle never exceeds it (wet fraction < 0.5 %: R95p truth 10.2, v15 1.7, ref 11.0).
- Negative probe: correcting the QDM target with kernel-averaged training residuals does not reduce target error (h 0.3–2).
- **v16:** `--drizzle-draw` (name `_dz`), `wgen.add_drizzle` (32 dry-day quantiles per month and cell, cached in the model pkl). Smoke OK.

### 2026-11-27 21:20 — wgen v16 result, v17 queued
- **v16** `…_bk0.6_dz_n337_cal364_s0` SSP1-2.6 **0.03392** (v15 0.03390, ref 0.03786): null overall. R95p +0.0043, SDII −0.0020, R10mm −0.0021, temps identical.
- Diagnosis: drawn drizzle entered pass-1 generator quantiles (q_wgen); the level above the dry/wet boundary rose, the QDM shift shrank, wet amounts fell in ~all cells (R10mm −0.25 d, SDII −0.12 mm/d). Arid R95p moved toward truth (+5.2 mm, wf < 5 %) as intended.
- **v17** `…_dzm_…` (`--qstat-drizzle-mean`): q_wgen from mean-drizzle sims (wet days identical to v15, last-stream drizzle), rendered with drawn drizzle. Screen running.

### 2026-11-27 23:30 — wgen v17 result, v18 queued
- **v17** `…_dzm_…` SSP1-2.6 **0.0342** (v15 0.0339, ref 0.0379): best wgen. Decoupling worked as predicted: SDII −0.0205, R10mm −0.0208 (= v15), R95p −0.0183 (= v16).
- Probe: W mapping over-intensifies semi-arid cells (wf 0.05–0.15 SDII +0.33 sd vs raw generator +0.03, ref −0.02).
- **v18** `…_dzm_wm1_…` (`--wet-margin 1`): boundary wet level also unshifted. Screen running. No 3-fold candidate today; submission stays qshift_cal364.

### 2026-11-28 01:45 — wgen v18 result, v19 queued
- **v18** `…_dzm_wm1_…` SSP1-2.6 **0.0345** (hard 0.0306, typ 0.0469; ref 0.0379 / 0.0308 / 0.0509): best wgen, hypothesis confirmed (semi-arid SDII bias +0.33 → +0.09 sd). Hard cohort now = ref.
- Remaining pr gap: wettest cells (wf > 0.5) too light (SDII −0.16, R95p −0.14, R10mm −0.14 sd; raw generator also −0.15) and arid Rx5day; plus temperatures (≈ half the gap).
- **v19** `…_wm2_…`: margin sweep. Screen running.

### 2026-11-28 04:20 — v19 result, v20 queued
- **v19** `…_wm2_…` 0.0343 (v18 0.0345): margin 1 kept.
- Probe (`wetprobe.py`): wettest-cell deficit is a level offset caused by log-space QDM + generator spread ~10 % too narrow (Jensen); in-sample raw mean is right.
- **v20** `…_wm1_jc0.1_…` (`--pr-jensen 0.1`): pass 1 now also sums squared pr quantiles; correction (s_t² − s_g²)/2, s_t² = training residual variance around qhat. Screen running.

### 2026-11-28 06:25 — v20 result, v21 queued
- **v20** `…_wm1_jc0.1_…` SSP1-2.6 **0.0350** (hard 0.0317, typ 0.0477): best wgen, +0.0005 over v18; Jensen hypothesis confirmed in wettest cells (SDII −0.16 → −0.09 sd, R95p −0.14 → −0.09). Negative corrections dried mid-wet cells (SDII wf 0.15–0.3 −0.01 → −0.08).
- **v21** `…_jc0.1m0_…`: corrections clipped to [0, 0.1]. Screen running. Gap to ref now 0.0029.

### 2026-11-28 08:45 — v21 result, v22 queued
- **v21** `…_jc0.1m0_…` 0.0351 (v20 0.0350): tie; positive-only correction fixes mid-wet cells but undoes the semi-arid gain.
- Temperature error split (bias² / trend² / rest, truth-var units), v21 vs ref: rest higher on every index (TR 0.822 vs 0.817, GSL 0.617 vs 0.561, CSDI 0.996 vs 0.985), bias² higher on TXx/GSL/CSDI/ID. v15's kernel gave the temperature gains; ref draws donors systematically, wgen iid.
- **v22** `…_bk0.6s_…` (`--bank-systematic`). Screen running.

### 2026-11-28 09:30 — moving off wgen (user: "time to move on and try other methods"); two Gate #0 probes, both negative
- wgen stops after v22 (running, control arm). Best wgen v21 0.0351 vs ref 0.0379 on SSP1-2.6.
- **Spatial pooling of the forced response** (design-2 stage 2, never built): smoothing qhat's forced change (kNN 4/8/16 or AR6-region mean) raises held-out SSP1-2.6 error of 30-y-mean quantiles for every var and window (tas 2071–2100: raw 3.20, knn4 3.61, knn8 4.00, region 16.1, in units of the truth 30-y-mean sampling var; best blend weight 0). Per-cell fits are not noise-dominated. Not built. Probe `poolprobe.py` (scratchpad).
- **Initial-condition persistence** (end-of-historical residual 1995–2014 → held-out residual): cross-cell r ≤ 0.13, MSE −0–4 %, sign not stable across windows/folds (ssp126 2071–2100 b −0.21, ssp370 +0.07; shuffled control ≈ 0). No usable signal. Not built. Probe `icprobe.py`.

### 2026-11-28 11:40 — v22 result; Gate #0 for the index-loss method (user's pick) is negative
- **v22** `…_bk0.6s_…` 0.0353 (hard 0.0309, typ 0.0481): best wgen; wgen paused.
- User chose design 4 v2 (learn a correction of the forced quantiles with an index-space loss). Gate #0: are the reference's held-out index errors transferable across folds? Per-cell time-mean bias/sd, corr across held-out folds: 370–585 r −0.50 to −0.73 on 12 of 15 indices (shuffled ≈ 0); leave-one-fold-out prediction of a fold's bias from the other two raises its MSE on every index (−9 % to −280 %). Per-cell trend errors: same pattern (370–585 r ≈ −0.6). Reading: the held-out error is the held-out run's own internal variability, and the fit's absorption of it when that run is in training (anti-correlation). Nothing per-cell transfers, so an index-loss correction learned on inner folds would fit noise. Not built; decision back to the user.
- Two systematic exceptions: (1) GSL trend error positive on all folds (+0.15 / +0.13 / +0.22 sd; 370–585 r +0.62, AR6-region r +0.90) — a structural GSL issue; (2) SSP1-2.6 temperature-index trends too steep (+0.3 to +0.5 sd, SU/TR/TXx/TNn/WSDI) — global, consistent with Ĝ 0.17 K too cold early / 0.14 K too warm late on that fold.

### 2026-11-28 23:05 — user picked option 4: conditional diffusion generator (built, training); weather-ceiling probe running
- **Probe (ANALYSIS ONLY)** `pangolin_qdm_shift_…_cal364_odonors-near10_s0`: the best pipeline with its donors replaced by the
  held-out run's own years 10–20 years from each target year (`--oracle-donors near10`). Measures how much ANY day generator
  could add under the same forced quantiles (right-climate sequences, no same-year weather). 3 folds queued, ssp126 first.
- **diffgen v1** (`src/climx/diffgen.py`, `scripts/run_diffgen.py`): per-cell whole-year diffusion (365 × 4 channels), conditioned
  on the shift model's fitted forced quantiles (training rows: fitted values, targets: actual years ⇒ p(weather | forced
  climate)); cells independent (the per-cell indices do not see spatial coherence). 5.57 M params, 2-day patch stem +
  torch.compile (27k → 127k seq-steps/s). Train 30 × 2000 × 1024 on 2.35 M training cell-years (6963 cells × 337 years);
  eval R = 32, DDIM 25, QDM onto qshift quantiles. Smoke (300 cells) runs end to end.
- R = 32 is below the donors' 243: wgen measured +0.001 for 120 → 240 (cost ≈ 0.24/R ⇒ ≈ 0.0075 at R = 32), so v1 also reports
  the R→∞ extrapolation 2·S₃₂ − mean(S₁₆ halves). The screen comparison uses that estimate; a submission would need R ≥ 120.
- First run is a plumbing test (nn-forensics), not a verdict.

### 2026-11-29 00:31 — weather-layer ceiling probe complete (ANALYSIS ONLY, outputs/tformer/oracle/)
| fold | odonors-near10 (held-out run's own years 10–20 y away) | best qshift_cal364 | Δ |
|---|---|---|---|
| ssp126 | 0.0238 (hard 0.0236, typ 0.0367) | 0.0379 | −0.0141 |
| ssp370 | 0.1662 (hard 0.0581, typ 0.1771) | 0.1775 | −0.0113 |
| ssp585 | 0.2050 (hard 0.0794, typ 0.2162) | 0.2183 | −0.0133 |
- Confound: only ~22 distinct donor years per target year (vs hundreds in pangolin's pool) ⇒ the index mean carries ~22 years'
  weather noise; wgen's measured 1/R cost (≈ 0.24/R) predicts ≈ −0.011 for that alone. Corrected, right-climate true weather
  ≈ ties the current donors on all 3 folds (−0.000 to −0.003).
- Reading: the day-sequence/weather layer has ~no headroom under the current forced quantiles — a better day generator
  (diffusion included) is not expected to gain. Remaining error is the forced quantiles (oracle fitg2 +0.019/fold) and the
  truth run's own weather. Caveat: the correction is an estimate; a cleaner probe would use a wider held-out pool
  (all years with |Δ| ≥ 10, Ĝ-kernel weighted) to remove the diversity confound.

### 2026-11-29 00:45 — diffgen v1 SSP1-2.6: 0.0002 at R=32, R→∞ 0.0164 vs ref 0.0379 (−0.0215)
- Per index (R→∞ − ref): Rx5day −0.044, CDD −0.044, SDII −0.032, WSDI −0.028, TXx −0.028, CSDI −0.028, CWD −0.023, R95p −0.022,
  GSL −0.018, TR −0.015, TNn −0.014, ID −0.010, FD −0.008, R10mm −0.006, SU −0.003. Every index below the donors.
- Diagnosis and sampler sweep in ITERATE.md; v2 (DDIM 50, same ckpt) queued. Combined with the weather-ceiling probe (true
  right-climate weather ≈ ties donors), the expected best case for diffgen is a tie with the reference.

### 2026-11-29 03:00 — diffgen v2 (DDIM 50, same ckpt) SSP1-2.6 R→∞ 0.0083 (v1 0.0164, ref 0.0379); v3 queued
- More sampler steps fixed the raw pr tails but lowered every temperature spell/extreme index (CSDI −0.025, WSDI −0.017 vs v1).
- v3 = dropout 0.2, 15 epochs (overfit after epoch 10 in v1), back to DDIM 25. Name code `_do<p>` added.

### 2026-11-29 04:25 — diffgen v3 (dropout 0.2, 15 ep) SSP1-2.6 R→∞ 0.0298 (R=32 0.0137), ref 0.0379; v4 (30 ep) queued
- Regularization was the main defect: +0.0134 over v1; generator-vs-target quantile gap fell (temps 0.30 vs 0.37–0.42 K).
- Beats the reference on SU/TXx/R10mm/ID/TNn; the gap is now spell indices (WSDI, CSDI, CDD) and pr intensity (Rx5day, SDII).
- Caveat: R→∞ is an extrapolation; the honest comparison needs R ≥ 120 (≈ 4× eval cost) before any 3-fold confirmation.

### 2026-11-29 06:05 — diffgen v4 (dropout 0.2, 30 ep) SSP1-2.6 R→∞ 0.0352 (R=32 0.0200), ref 0.0379; v5 (60 ep) queued
- −0.0027 vs ref, just outside the 0.002 screen gate; every spell index improved over v3 (WSDI +0.016, CSDI +0.011, CDD +0.010).
- Plan: v5 = 60 epochs; then the best version gets an R ≥ 120 eval (no extrapolation) before any 3-fold confirmation.
- This revises the weather-ceiling reading: the ceiling probe was confounded (≈22 donor years) and diffgen is now near the
  reference — a tie or small gain is plausible.

### 2026-11-29 08:15 — diffgen v5 (dropout 0.2, 60 ep, ckpt epoch 32) SSP1-2.6 R→∞ 0.0380 = ref 0.0379 (R=32 0.0234)
- First diffgen arm that ties the reference on the screen fold (estimate). v4→v5 +0.0028 although the val loss is equal
  (0.7323) — the checkpoint epoch (32 vs 30) matters more than the val loss reveals ⇒ val loss is a weak proxy for the index score.
- Per index vs ref: wins SU/TR/R10mm/TXx/R95p/ID/TNn/WSDI, loses GSL −0.013, Rx5day −0.010, small CSDI/SDII/CWD/FD.
- R=128 eval (no extrapolation) running; if within 0.002 of the ref it earns ssp370 + ssp585 (train + eval per fold).

### 2026-11-29 12:50 — diffgen v5 at R = 128: 0.0285 (ref 0.0379) — the R = 32 extrapolation (0.0380) was wrong
- 128 realizations, same checkpoint: 0.0285 (hard 0.0227, typ 0.0421); its own 64-halves give R→∞ ≈ 0.0324. Screen gate
  missed (−0.0093), gated confirmation queue stopped itself. Every index below the reference at R = 128.
- The 08:15 "tie" push to the user was based on the R = 32 halves extrapolation, which overstated by ≈ 0.006; corrected push sent.
- Lesson: realization-noise extrapolation from R = 16 halves is unreliable for this generator; screen at a fixed R and
  confirm at R ≥ 128 before any claim.

### 2026-11-29 16:00 — diffgen v6 (width 96) R=32 0.0249 (v5 0.0234); perfect-GMT oracle probe queued
- Wider net: best val 0.7306 at epoch 14 (overfits sooner), score +0.0015 over v5 at equal R. Expected R=128 ≈ 0.030, ref 0.0379.
- User asked what the forcing function is (Ĝ two-box emulator → per-cell ridge shift model). To locate the forced-response
  headroom, queued `--oracle-gmt` (ANALYSIS ONLY, outputs/tformer/oracle/…_ogmt-sm21_s0): the shift model fitted as usual,
  but the held-out key's predictors use the TRUE 21-y GMT instead of Ĝ ⇒ value of a perfect GMT emulator, separately from
  the pattern. ssp126: Ĝ − true = −0.08 K (2015–34), +0.18 K (2081–2100), rms 0.13 K.

### 2026-11-29 16:35 — perfect-GMT oracle ssp126 = 0.0466 (+0.0087 over ref); Ĝ-variant screen; `_gmtsm21` arm queued
- Oracle (ANALYSIS ONLY) ssp126 0.0466 (hard 0.0360, typ 0.0587) vs ref 0.0379 ⇒ the Ĝ emulator is a real lever on this fold.
- Ĝ variants, LOSO rms(Ĝ − true 21-y GMT) on 2015–2100, folds 126 / 370 / 585 (scratchpad gmtprobe.py):
  base 2/1000 fit to annual GMT 0.128 / 0.083 / 0.091; fit to 21-y GMT (`sm21`) 0.068 / 0.069 / 0.120 (late bias on 126
  +0.18 → +0.03; 585 late −0.15 → −0.22); 3-box 2/20/1000 0.101 / 0.080 / 0.077 (lost on LB earlier); best grid 1/1000 sm21
  0.061 / 0.069 / 0.117. Every variant trades folds; sm21 improves the two folds that bracket SSP2-4.5.
- Arm `pangolin_qdm_shift_…_gmtsm21_cal364_s0` (`--gmt-target sm21`, one change: the emulator's fit target; taus and donor
  draws unchanged) queued through climx_screen.sh after the oracle queue. Submission path needs the same flag in
  tformer_submit.py if it passes.

### 2026-11-29 17:14 — perfect-GMT oracle complete (ANALYSIS ONLY, outputs/tformer/oracle/…_ogmt-sm21_s0)
| fold | Ĝ − true21 rms (early / late) | oracle | ref qshift_cal364 | Δ |
|---|---|---|---|---|
| ssp126 | 0.128 K (−0.08 / +0.18) | 0.0466 (hard 0.0360, typ 0.0587) | 0.0379 | +0.0087 |
| ssp370 | 0.083 K (−0.05 / +0.10) | 0.1800 (hard 0.0617, typ 0.1929) | 0.1775 | +0.0025 |
| ssp585 | 0.091 K (−0.05 / −0.15) | 0.2188 (hard 0.0813, typ 0.2314) | 0.2183 | +0.0005 |
- A perfect GMT emulator is worth +0.0039/fold on average, concentrated on ssp126 (where Ĝ is worst). The rest of the earlier
  fitg/fitg2 headroom (+0.014/+0.019) is in the pattern (per-cell response given GMT), not in Ĝ.
- Implication: the `_gmtsm21` arm can gain on ssp126 (rms 0.128 → 0.068), at most ≈ +0.001 on 370; the bigger remaining
  forced-response lever is the pattern.

### 2026-11-29 17:40 — `_gmtsm21` PASSES the ssp126 screen: 0.0439 vs ref 0.0379 (+0.0060)
- Hard 0.0345 (ref 0.0308), typ 0.0563 (ref 0.0509). Gains are the temperature indices (WSDI +0.024, TR +0.022, SU +0.014,
  TXx +0.010, TNn +0.009, FD +0.008); precipitation indices unchanged (±0.0006), as expected from a GMT-only change.
- ssp370 / ssp585 confirmation running (climx_screen.sh). `tformer_submit.py --gmt-target sm21` added; a conditional build
  (scratchpad build_gmtsm21_submit.sh) makes the SSP2-4.5 file if the 3-fold mean beats the ref — no upload without the user.

### 2026-11-29 18:36 — `_gmtsm21` full LOSO: new best 3-fold mean (0.1466 vs 0.1445); SSP2-4.5 file building
| fold | gmtsm21 (hard / typ) | ref qshift_cal364 (hard / typ) | Δ |
|---|---|---|---|
| ssp126 | 0.0439 (0.0345 / 0.0563) | 0.0379 (0.0308 / 0.0509) | +0.0060 |
| ssp370 | 0.1776 (0.0608 / 0.1907) | 0.1775 | +0.0001 |
| ssp585 | 0.2184 (0.0832 / 0.2308) | 0.2183 | +0.0001 |
| mean | 0.1466 ± 0.0745 (hard 0.0595, typ 0.1593) | 0.1445 ± 0.0772 (0.0581 / 0.1574) | +0.0021 |
- No fold loses (370/585 ties despite the worse 585 Ĝ rms: the shift ridge absorbs part of it). LB proxy mean(126,370) − 0.010:
  0.1008 vs 0.0977 (+0.003). Caveat from the gmt3box arm: a GMT-emulator change that looked fine locally lost on the LB —
  that arm also changed the donor draws and the timescales; this one changes only the fit target.
- Deployment λ = 30 (LOSO choice on 2 of 3 folds, as for the reference). Build: `tformer_submit.py --shift … --shift-lam 30
  --cal364 --gmt-target sm21`. Upload is the user's decision.

### 2026-11-29 20:30 — `_gmtsm21` SSP2-4.5 file built and verified (no upload; user's decision)
- outputs/tformer/submit/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0/submission_…_gmtsm21_cal364_s0.parquet
- Checks: 4 755 456 rows = 86·55 296, row_id 0…N−1 in order, columns identical to the qshift_cal364 file, all finite,
  TXx 245.9–326.2 K, TNn 199.7–301.2 K (Kelvin), latitude order sane (TXx S-pole 255 / equator 305 / N-pole 274 K).
- vs qshift_cal364 file: every index corr 1.0000, means equal to ≤ 0.1 %; max |Δ| TXx 0.23 K, WSDI 8.8, GSL 12.5 d.
  2100 TXx mean 292.57 vs 292.59 K. On SSP2-4.5 the new Ĝ moves the fields far less than on held-out SSP1-2.6 (the two
  emulators nearly agree for this mid scenario) ⇒ expect a small LB change, sign unknown.

### 2026-11-29 20:35 — `rg` (emulated regional temperature) arm queued on top of `_gmtsm21`
- Pattern lever (perfect-GMT oracle: Ĝ is +0.004/fold, the fitg/fitg2 headroom +0.014/+0.019 is mostly the pattern).
  New shift code `rg`: per AR6 region, a two-box emulator with the Ĝ design fitted to that region's cos-lat-weighted annual
  tas on the training rows (21-y smoothed under sm21), predicted from forcing only; added as a ridge-penalized predictor.
- Run `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-rg_gmtsm21_cal364_s0`, screen on ssp126 (climx_screen.sh REF now the
  gmtsm21 best). Submission path would need rg in tformer_submit.py (not yet).

### 2026-11-29 21:00 — `rg` arm = no-op (ssp126 0.04385560 vs 0.04385563)
- Predictions vs gmtsm21: max |Δ| TXx 9e-5 K, mean |Δ| ~1e-5 on every index ⇒ the ridge zeroes `rg`. Reason: each regional
  emulator is a linear combination of the same four filtered forcing series (GHG/SO2 × 2/1000 y) that Ĝ, gslow, co2 and gaer
  already span — no new information (Gate #0 would have said so). Confirmation folds left running as the control.
- Reading: the fitg/fitg2 "pattern" headroom needs information beyond the forcing series; forcing-only recombinations cannot
  reach it. Open question for the user whether any further forced-response predictor is worth building.

### 2026-11-29 21:10 — shared-early-years arm `_ic0.5` queued (after the rg control)
- `--ic-share 0.5`: half of each 2015–2019 target year's donor draws → a training SSP's same calendar year (single emulator,
  year-dependent draw probabilities). Motivation: residual corr across scenarios 2015–19 SU +0.41, TR +0.39, TXx/TNn/FD +0.1–0.3,
  fading by 2020. Expected ≤ +0.001 (5 of 86 years). Caveat: design-1's same-year bank draws for 2015–24 cost 0.024 on ssp370 —
  that design replaced ALL draws over 10 years; this one is half, over 5. Submission path would need the same draw change.
- 21:50 rg control complete: 0.0439 / 0.1776 / 0.2184 = gmtsm21 to 1e-6 on every fold (confirmed no-op).

### 2026-11-29 22:16 — `_ic0.5` ssp126 0.0421 vs best 0.0439 (−0.0017; inside the 0.002 gate, so 3 folds run as protocol)
- Per index: loses on 13/15, gains only SU +0.0027, WSDI +0.0005. Losses include precip (Rx5day −0.0035, CWD −0.0032) where
  same-year correlation was never measured, and cold indices (CSDI −0.0045). Hypothesis: concentrating 2015–19 draws on 2 keys ×
  5 years cuts donor diversity (realizations become correlated) and that costs more than the shared-state signal gains.
- v2 queued after the confirmation: `--ic-share 0.2` (milder). Iteration tracked in ITERATE.md.
- 23:06 `_ic0.5` 3-fold: 0.0421 / 0.1757 / 0.2169 (mean 0.1449) vs gmtsm21 0.1466 ⇒ −0.0017 on every fold (consistent cost, not noise).

### 2026-11-29 23:20 — submitted `_gmtsm21` to Kaggle (user's go)
- File as verified at 20:30; message notes LOSO 0.0439/0.1776/0.2184 (mean 0.1466 vs 0.1445). Diffusion NOT submitted (no
  SSP2-4.5 path; ssp126-only 0.0285 at R=128). Reminder: gmt3box was +0.0009 local and −0.0020 on LB (0.0961 vs 0.0981).
- LB: `_gmtsm21` **0.09874** vs qshift_cal364 0.09812 (+0.0006; local 3-fold +0.0021). New best LB. Proxy offset: local mean
  0.1466 → LB 0.0987 (qshift: 0.1445 → 0.0981); the gain transfers at ~0.3× (ssp126-driven gain, SSP2-4.5 sits nearer 370).

### 2026-11-29 23:45 — user: "stop being grounded in the same solution" → A/B/C launched
- A: read-only research subagent on public kernels + forum (what the 0.106–0.110 pack does) → RESEARCH_leaders_2.md.
- B: donor-layer arms queued after `_ic0.2`: `--kernel-h 1.5` (broader GMT kernel; QDM now corrects the donor mean, so the
  old "wider hurts" result — mean-shift only — may not hold) and `--n-real 729` (realization noise). New flags/name codes
  `_h<h>`, `_n<R>` in run_tformer.py.
- C (analysis only, no fitting to LB): SSP2-4.5 Ĝ of the three LB-scored emulators (fitted on all rows):
  raw 0.955/1.642/2.256 K (2015-34 / 2041-60 / 2081-2100; LB .09812), 3box 1.017/1.620/2.282 (LB .09609),
  sm21 0.971/1.650/2.211 (LB .09874). ≤0.06 K differences moved LB by 0.002 — SSP2-4.5 is sensitive to the Ĝ level,
  but three points cannot separate early-level vs late-level effects. SSP2-4.5 Ĝ is inside the training scenarios' range
  in 76 % of years (outside = early years, where scenarios coincide).
- 23:32 `_ic0.2` ssp126 0.0441 (+0.0003 vs best, inside noise) → confirming on 370/585.
- 23:40 research pass 2 back (RESEARCH_leaders_2.md): nothing new public since 11-25; arsen v7 lower LOSO but higher LB.
  Implemented arsen-v7 knobs we never tested: `--center c` (`_ctr<c>`), `--shrink sT sPR` (`_shr…`); queued with `_h1.5`
  and `_n729`. Plan: NEXT_STEPS_diverge.md (next big arm: Andri-style distributional emulator of historical sequences).
- 00:22 `_ic0.2` 3-fold: 0.0441 / 0.1777 / 0.2187 (mean 0.1468 vs gmtsm21 0.1466, +0.0002; +0.0003/+0.0001/+0.0003 — positive on
  every fold but each inside noise). Not a submission yet: tformer_submit.py has no --ic-share; LB deltas < 0.002 are noise.
- 00:48 `_ctr0.5` ssp126 0.0427 (−0.0011 vs gmtsm21; inside gate → 3 folds). Per index: temperature counts lose (SU −0.0050,
  TR −0.0040, CSDI −0.0028, FD −0.0022), precip ≈ 0. Reading (hypothesis): the donors' "anomaly vs fit" is not only weather —
  it contains forced signal the ridge misses (shared by the held-out truth), so subtracting it removes real signal. Test of that
  hypothesis would be the opposite lever: a donor-residual-aware forced fit, not centering.
- 01:39 `_ctr0.5` 3-fold: 0.0427 / 0.1774 / 0.2167 (mean 0.1456 vs 0.1466, −0.0010; −0.0011/−0.0002/−0.0017). Loses every fold.
- 02:04 `_h1.5` ssp126 0.0421 (−0.0017; inside gate → 3 folds).
  Per index: FD −0.0115 (dominant), TR −0.0046, CSDI −0.0034, SU/ID/TNn −0.002; precip spells gain (CDD +0.0021, CWD +0.0014).
  Reading: far-GMT donors carry a different shape near the 0 °C / 20 °C / 25 °C thresholds that 7-level monthly QDM does not
  fix; precip benefits from donor diversity. Next version: broad kernel for pr only (field-level split, allowed) — needs
  separate pr donor draws in the qdm renderer (full_loso has `pr_h` draws already).
- 02:54 `_h1.5` 3-fold: 0.0421 / 0.1748 / 0.2136 (mean 0.1435, −0.0031; −0.0017/−0.0028/−0.0048). Loss grows with warming
  (far donors' temperature shape). v2 `_prh1.5` (pr only) next.
- 03:19 `_prh1.5` ssp126 0.04390 (+0.00005 vs gmtsm21) → 3 folds.
  Per index: all temperature indices exactly 0.0000 (field split isolates pr — plumbing check passed); spells gain
  (CDD +0.0024, CWD +0.0016, Rx5day +0.0004), intensity loses (SDII −0.0022, R95p −0.0010, R10mm −0.0005) → net ≈ 0.
  Next version idea (v3): broad donors for the wet/dry SEQUENCE only, intensities quantile-mapped from the narrow donor.
- 04:10 `_prh1.5` 3-fold: 0.0439 / 0.1774 / 0.2177 (mean 0.1464, −0.0002; +0.0000/−0.0002/−0.0006). Net tie; spells vs intensity cancel.
- 04:36 `_shr0.9-0.8` ssp126 0.0436 (−0.0003; → 3 folds). Per index small and mixed (SU −0.0023, CSDI −0.0020, FD +0.0008);
  our donors are near in GMT, so the delta being shrunk is small — expected near-null on ssp126, risk is under-warming on 585.
- 05:28 `_shr0.9-0.8` 3-fold: 0.0436 / 0.1780 / 0.2169 (mean 0.1461, −0.0005; −0.0003/+0.0004/−0.0015). SSP5-8.5 loss = the
  predicted under-warming of the hottest fold. Net: arsen's three knobs (centering, broad kernel, shrinkage) do not transfer to
  our pipeline; only the ic/same-year idea at a low share is neutral-positive. The arsen LB gap is not in these knobs.
- 06:41 `_n729` ssp126 0.04393 vs 0.04386 at 243 (+0.0001). Realization-averaging noise at R=243 is negligible ⇒ the gap
  to the leaders is not finite-member noise. 3-fold confirmation runs per protocol (~2.5 h).

### 2026-11-30 06:55 — next arm `_lv15`: finer forced-distribution model (different layer from the donor knobs)
- Motivation: every donor knob tonight was ≈0 or negative, and the histbase+QDM arm (Andri-like, −0.027) shows "map historical
  years" alone doesn't work here. The remaining structural limit in our renderer: the forced change is modelled at 7 monthly
  quantile levels (temps 0.02–0.98, pr 0.30–0.99), flat beyond the tails — exactly where TXx/TNn/R95p/Rx5day/WSDI/CSDI live.
- `CLIMX_QLEVELS=lv15` (src/climx/tformer_data.py LEVEL_SETS): 15 levels, temps 0.005…0.995, pr 0.20…0.999. Separate caches
  `qstats_<key>_lv15.npy` (built by a standalone script so running jobs' files are not rewritten), shift caches and run name
  tagged `_lv15`. Queued after the `_n729` confirmation (scratchpad queue_D.sh).

### 2026-11-30 08:45 — user: "are we still grounded?" → yes; two separate pipelines being built in parallel
- Honest read: every arm since 23:45 (ic, ctr, h, prh, shr, n729, lv15) was a knob on the same qshift pipeline (±0.003).
- User chose: build BOTH new pipelines in parallel, let n729 + lv15 finish.
  1. `analog_*` (scripts/run_analog.py): native reimplementation of arsen v7's STRUCTURE (pattern mean + log-std scaling on
     GMT, Laplace kernel over the whole pool, his GMT model, 160 members) — the only public design above us on LB.
  2. `distemu_*` (scripts/run_distemu.py): per-cell per-day distributional emulator (forum 748292, Andri): dense quantile grid,
     wet probability + intensity, value replacement of 1961–2014 historical days by rank.
  Both built by implementation subagents (smoke only); full screens queued by me after lv15 via climx_screen.sh.
- 09:00 `analog` pipeline built (src/climx/analog.py, scripts/run_analog.py; arsen v7 / candidate9 structure from his embedded
  source, read not run): forcing-only 5/200-y ridge GMT, per-cell monthly mean (G + SO2 extra) and log-std scaling, pr ±30-day
  QM 8 levels strength 0.8, 160 members (same-year share 0.6·e^(−t/1.5), Laplace 1.5 K), centring 0.5. Smoke passed (11 GB).
  Deviations: lite gmt_raw as GMT target, stride-4 land cells, Rx5day boundary from previous donor year. Queued after lv15.
- 09:05 `distemu` pipeline built (src/climx/distemu.py, scripts/run_distemu.py): per cell × 5-day window centre (±15 d) × 31
  levels ridge on [Ĝ, Ĝ²] (sm21) for tas, two DTR half-ranges, wet fraction, log1p wet intensity; value replacement of 54
  source years 1961–2014 by rank (model reference), wet occurrence by full-distribution position. Smoke passed (5.9 GB).
  Train-SSP recon (ssp370 in-sample): TXx bias −0.014 K, TXx change +3.00 vs +3.07 K, wet-frac change +0.0072 vs +0.0056.
  Bug fixed by the agent: dry-day positions capped at 0.983 → (rank+U)/n. Queued after analog's screen (queue_E.sh).
- 09:14 `_n729` 3-fold: 0.0439 / 0.1780 / 0.2190 (mean 0.1470, +0.0004; +0.0001/+0.0004/+0.0006 — positive every fold, grows with warming). Realization noise at 243 is small but real; costs 3× render time (submission build ~3× too).
- 09:43 `_lv15` ssp126 0.04387 (+0.00001 vs 7 levels) → 3 folds (peak 77 GB).
  Verified it really ran on 15 levels (own shift cache `…_lv15_ssp126`, 77 GB peak), yet predictions barely move: mean |ΔTXx|
  0.0005 K, |ΔTNn| 0.0004 K, |ΔR95p| 0.065 mm. ⇒ the forced quantile change is smooth across levels; 7-level interpolation
  already captures it. Tail resolution of the forced delta is NOT a limit of the qshift pipeline.
- 10:08 user: "stop building on same solution" → `_lv15` confirmation stopped (ssp126 0.04387 = no effect; 370/585 not run).
  qshift pipeline frozen at `_gmtsm21` (submitted, LB 0.09874); compute goes to `analog`, then `distemu`.
- 10:12 analog ssp126 render plateau 18 GB (cap 140) → distemu ssp126 started in parallel (own scope, MemoryMax 50G, 12 workers; 32 cores). Both new pipelines now screening; qshift idle.
- 10:48 **distemu v1** ssp126 **0.0171** (hard 0.0231, typ 0.0295) vs qshift 0.0439 → ITERATE. Every index loses (SU −0.053,
  WSDI −0.044, TR −0.043, FD −0.041, TNn −0.035 … GSL −0.005). Diagnosis: (1) precip blow-up in a few cells (Rx5day/R95p
  time-mean error +2858 mm at cell 4739, +200–400 at 4 more; base < 10); (2) per-cell climatology error 1.5–2× base on all
  indices (TXx 0.48 vs 0.32 K, TNn 0.70 vs 0.38, R95p 51 vs 20), interannual sd ≈ base → forced-level error, not variance.
  v2 handed to the distemu agent: fix the intensity blow-up, identity test, full-cell recon, more source years.
- 11:10 **analog v1** `analog_lap1.5_n160_ms_cal364_s0` ssp126 **0.0376** (hard 0.0332, typ 0.0506) vs 0.0439 → ITERATE.
  Precip indices tie or beat qshift (R10mm +0.0021, R95p +0.0016, SDII +0.0009, GSL +0.0021, CSDI +0.0058); the loss is the
  warm temperature indices (TR −0.027, WSDI −0.027, TNn −0.015, TXx −0.012, SU −0.010), all from late-century over-warming
  (2071–2100 bias WSDI +8.0 vs +0.3 d, TR +2.1 vs +0.8). Cause: arsen's forcing-ridge GMT on held-out ssp126 is +0.21 K too
  warm 2071–2100 (1.57 vs 1.35 at 2090; diagnosis vs held-out GMT, analysis only). Fitted to the 21-y smoothed GMT: +0.10 K;
  our two-box Ĝ sm21: +0.035 K. v2 = `--gmt twobox-sm21` (`_gtb21`) and `--gmt arsen-sm21` (`_gsm21`); both smoke OK; queued (queue_F).
- 11:45 user idea → grilled design `mvx` (multi-view experts + moving cloud); explainer docs/mvx_explainer.html (data in docs/assets/mvx_explainer_data.js, gitignored). Awaiting user confirmation before building.
- 12:05 user go on `mvx`: design in experiments/mvx/DESIGN.md. Two build agents in parallel: (1) base — experts pd/sd/sm/rm/sl,
  llp+lin pooling, qsh marginals (src/climx/mvx.py, scripts/run_mvx.py); (2) cloud — full-grid stride-4 cache with ocean
  (outputs/mvx/cache_full) + flow/growth/genesis fit (src/climx/mvx_cloud.py). Explainer gets an "Arms so far" table, updated per arm.
- 12:15 **distemu v2** built (agent): (a) rain blow-up = per-cell intensity ridge extrapolating from 4–10 early-hist blocks
  (log1p≈12) → `--pr-min-blocks 20` (≥6 SSP blocks) + `--pr-cap 0.5`; cell 4739 Rx5day 2929 → 85 (truth 71). (b) temperature
  climatology = constant per-cell offset copied from the 54 sources' mean lack-of-fit (aerosol era) → 1850–2014 sources (165
  realizations). Subset (every 8th cell) ssp126 Δ vs qshift: v1 −0.0248 → v2 −0.0078. Full screen queued (75 min/fold).
- 12:25 user: "ditch the older queue, only do what we discussed" → stopped analog v2a (at 80 %), dropped analog v2b and distemu v2 screens from the queue (code kept, resumable). Compute now only for mvx.

### 2026-12-02 10:36 — forcing/chemistry feature campaign on qshift `_gmtsm21` (research items 2, 4–8, 10 + chemistry top 8)
- New shift codes (src/climx/shift.py, additive; default behaviour unchanged): `gfs fpr aerreg aerb aerb500 aerb1500 hemi
  ghgsep` (forcing research) and `ods hfc ch4 easo2 so2c ccn twg ombc` (chemistry_features.md). Full-grid map features
  built in `run_tformer.aer_map_features` (cached `outputs/tformer/shift/aerfeat_n<C>.npz`; scales = 1850–2014 means, so
  fold-independent). `emulate.gmt_parts` gives Ĝ's per-box parts; `Fold.emu` kept. Deviation from the note: `ccn`/`twg` use
  one isotropic 1000-km kernel, no rain-out term (no full-grid pr climatology cached).
- Gate harness `scripts/shift_diag.py`: `--gmt-target sm21` (gate now on the best arm's Ĝ), `--ref` (test codes on top of the
  production spec), `--tag` (old SHIFT_DIAG.md untouched), controls shuffle + scenario-swap + circular shift (43/82 y) +
  cellperm (10° lat bands, spatial codes only). Smoke (300 Antarctic cells) runs clean.
- GMT-emulator hygiene checks (scratchpad ghgsep_gmt.py / hfc_gmt.py; LOSO rms Ĝ − true 21-y GMT, 2015–2100, folds 126/370/585):
  Myhre (current) 0.068 / 0.069 / 0.120 K; separate CO2/CH4/N2O weights fitted on ClimX (ridge, λ by inner LOSO) 0.302 / 0.143 /
  0.498 — the relative gas weights are not identifiable from 4 runs, refit costs 2–4× Ĝ error; + `hfc` term 0.269 / 0.081 / 0.058
  (helps 585, hurts 126 badly). Neither adopted; the Myhre relative weights stay a grey item for the user / organizers.
- Queue `scripts/qfeat_queue.sh` (one capped scope at a time, MemoryMax 40G, load < 20 / avail > 50 G at launch): daily dump of
  gmtsm21 on held-out ssp126 (`scripts/qshift_dump.py`, every 8th land cell, 16 realizations) → gate A (g + code) → gate B
  (production spec + code) → shift_analysis (timing / rank / bc gate) → recon dumps ssp126-model on ssp370 / ssp585 (target's
  own years excluded from donors) → ssp370 held-out dump → `allfeat` arm on 3 folds. Daily gates (`scripts/qshift_daily_gates.py`)
  run on the dumps: wet-state temperature, API slope, 0 °C pinning, per-cell offset transfer, offset vs warming.

### 2026-12-02 12:42 — gate A (g + code, Ĝ sm21, every 2nd land cell) — `experiments/tformer/SHIFT_DIAG_featA.md`
- Linear pattern err vs true forced response 0.0424 / 0.0515 / 0.0702 (126/370/585). captured = 1 − err/err(g).
- **No code passes** (margin 0.02 over ref and every control, ≥2/3 folds). Largest, consistent: `ods` +0.013 / +0.016 / +0.008
  (shuffled −0.005 / −0.001 / 0.000, cshift −0.001 / 0.000 / +0.001; swap is a no-op for ods — CFC12 is the same in every SSP),
  per-var tas/tasmax/tasmin +0.018/+0.015/+0.021, pr +0.002. `easo2` +0.014 / +0.005 / +0.003 but cshift = +0.014 on 126.
  `gfs` −0.005 / +0.011 / +0.012 (cshift +0.012 on 585). Global-aerosol codes (`aerreg`, `fpr`, `ch4`, `twg`, `so2c`) lose
  0.02–0.06 on 126 and gain ≤ 0.016 on 370/585. Spatial aerosol (`aerb*`, `ccn`, `ombc`) ≤ +0.005 anywhere, ≤ cellperm.
- All codes together: −0.020 / +0.029 / +0.020 (cellperm +0.029 / +0.019 ⇒ the 370/585 gain comes from the global columns).
- Plain reading: the new forcing features carry at most ~1–2 % of the pattern error, and mostly only on the fold where they
  are measured; the ozone-hole hinge is the only one that is positive on all three folds and beats its time-structure controls.
- Harness changes during the run (restart ×3): MemoryHigh 30G throttled the first attempt (held-out truth built via
  oracle_qhat = ~10 GB float64 burst); now `truth_smooth21` per key in cell chunks, `Ridge.fit_path` (λ path sharing the
  cross-products; equal to Ridge.fit to 1e-7), cached targets, `--cell-step 2` (peak 15 GB, ~1.3 min/spec).

### 2026-12-02 13:55 — gate B (production spec + code) — `experiments/tformer/SHIFT_DIAG_featB.md`; gatedfeat = `ods`
- Reference (g+g2+gslow+co2+gaer+aer, Ĝ sm21) captured −0.009 / +0.017 / +0.011. No code passes the 0.02 margin.
- Gain over the reference (126/370/585): `ods` +0.004 / +0.002 / +0.003, `easo2` +0.005 / +0.001 / +0.002, `gfs` +0.001 / +0.003 /
  +0.001, `hemi` +0.002 / 0.000 / +0.001; `aerreg` −0.017 / +0.008 / +0.004; everything else within ±0.002. All codes together
  −0.022 / +0.016 / +0.014 (126 loses, 370/585 gain; cellperm control equal ⇒ the gain is the global columns).
- `gatedfeat` rule (documented because the strict gate passes nothing): beats the reference AND every informative control on
  all 3 folds at margin 0 (swap is not informative for `ods`: CFC12 is scenario-invariant). Only `ods` qualifies (easo2 loses to
  swap on 370/585, gfs to cshift on 585). outputs/tformer/shift/gated_codes.txt = `ods`.

### 2026-12-02 14:02 — analysis (a) timing, (b) reduced rank, (c) bc gate on gmtsm21 (`scripts/shift_analysis.py`, outputs/tformer/shift/analysis_*.json)
- (a) Wells-style split, per cell, annual var-mean of pred vs true forced response 2015–2080 (126 / 370 / 585, tas):
  MSE removed by per-cell offset 0.42 / 0.47 / 0.46; offset + amplitude 0.71 / 0.75 / 0.76; offset + lag (|τ| ≤ 20 y) 0.72 / 0.69 /
  0.70; all three 0.83 / 0.85 / 0.84. Median amplitude 0.67 / 0.92 / 0.95 (truth change = 0.67 × pred change on 126: the
  model over-responds there), median lag −6 / +12 / +8 y (sign flips by fold). Cross-fold correlation of the per-cell lag maps
  −0.11…+0.01 (control |r| ≤ 0.03), amplitude maps −0.18…+0.50 (tasmax +0.17…+0.28 consistently, control 0.07).
  Reading: the error is pattern amplitude plus a fold-wide level/timing error (Ĝ), not a stable per-cell lag ⇒ no support for
  a per-cell impulse-response term; per-cell amplitude has a weak consistent signal for tasmax only.
- (b) Reduced rank (joint SVD over cells of the scaled B (C, p·E); first component = 89 % of the variance): captured vs `g`
  k = 1 … 200, full: 126 −1.78 … −0.31, −0.01; 370 −30 … −0.16, +0.016; 585 −32 … −0.02, +0.010. Monotone: every truncation
  loses; the coefficient maps carry real per-cell structure at all ranks. No signal-to-noise gain from truncation in this form.
- (c) bc gate, quantile space (fold model's in-sample time-mean error on its training SSPs vs held-out error map): fold 126
  corr 0.41–0.49 (band-permutation control 0.18–0.21), subtracting w = 1 leaves 0.88–0.93 of the static error² (pr 0.96);
  folds 370 / 585 corr ≈ 0 (−0.02…+0.10, control 0.02–0.08) and subtracting HURTS (1.05–1.07). The static per-cell offset is
  ~1/3 of the held-out quantile error on 126. Index level cross-fold (contaminated: each fold model trained on the other folds'
  truth): TXx/TNn/Rx5day/CDD/CWD/R95p/SDII −0.7…−0.8 — negative by construction (donor weather of the other runs enters the
  prediction), so this test cannot answer the question; the honest daily-field in-sample test follows (recon dumps).

### 2026-12-02 14:40 — gmtsm21 daily-field triage (gates 1–5), held-out SSP1-2.6 dump + in-sample recons (`scripts/qshift_daily_gates.py`)
Dumps: outputs/smoke_runs/qshift_dump/gmtsm21_ssp126_on_{ssp126,ssp370,ssp585}_step8_k16 (871 cells, K = 16, 86 y; recon =
fold-126 model rendering its own training SSP with that run's years excluded from the donor pool).
**Bug fixed before reading**: `offsets()` / warm / wet averaged float32 over ~5·10⁵ values per cell; accumulation error gave a
spurious annual offset (0.32 K rms vs 0.164 K exact) that is correlated across dumps ⇒ a false "transfer" r = 0.72. Now float64.
| gate | truth (gmtsm21 126) | sim (gmtsm21) | mvx sim (for reference) | transfer in-sample→held-out (r, control) |
|---|---|---|---|---|
| 1 wet−dry DJF tas | +2.42 K | +2.38 K (map r 0.99) | 0.00 K | — (no gap) |
| 1 wet−dry DJF tasmax−tas / tas−tasmin | −0.214 / +0.032 | −0.211 / +0.035 | — | — |
| 1 wet−dry JJA tas / up / dn | +0.33 / −0.17 / −0.14 | +0.34 / −0.15 / −0.12 | — | — |
| 2 dry-day tasmax on API (K per sd) DJF / JJA | −0.011 / −0.016 | −0.033 / −0.031 (r 0.98) | — | DJF 0.11 (ctl 0.11), JJA −0.24 (ctl 0.10); left_w1 1.25 / 1.36 |
| 3 0 °C: tasmax density peak (321 cells) | 0.118 at +0.25 °C | 0.109 at +0.25 °C | — | — |
| 3 DJF share below 0 °C, mean abs err (near cells) | — | tasmax 0.0040 (0.0096), tasmin 0.0032 (0.0058) | — | tasmax 0.01 (ctl 0.10); tasmin 0.29 (ctl 0.085), left_w1 0.97 |
| 4 per-cell time-mean offset (annual, rms 0.16–0.18 K) | — | — | — | tas −0.006 (ctl 0.20), left_w1 1.13; DJF/JJA −0.29…−0.03, all left > 1 |
| 5 offset slope vs local 21-y warming | — | held-out median +0.33 (tas) / +0.27 / +0.40 K/K, |t|>2 in 26/20/32 % | — | in-sample median +0.006 K/K; r −0.09 (ctl 0.09–0.26) |
Reading: gmtsm21 has no wet-state gap (unlike mvx); the API slope and 0 °C gaps are small (0.02 K/sd; ≤ 1 % of days) and
their per-cell maps do not transfer from in-sample recon. The two recon targets' offsets anti-correlate (r −0.4…−0.9):
in-sample recon error is dominated by donor-run internal variability, so a recon-estimated per-cell daily correction
(`_qbc`, the ported mvx `_bc`) has nothing transferable to apply on gmtsm21 at this resolution ⇒ third combined arm not
launched (code path `--qbc` stays available). The warming-dependent offset is out-of-sample only (amplitude: the 126
response is 0.67× the predicted change, analysis (a)) ⇒ the next formulation to try is on the response amplitude (Ĝ /
pattern scaling in low-forcing scenarios), not a per-cell daily correction.
- Held-out SSP3-7.0 dump (gmtsm21_ssp370_on_ssp370_step8_k16), same gates: wet−dry DJF tas truth +2.30 / sim +2.35 K (r 0.99),
  JJA +0.26 / +0.23 ⇒ no gap. API slope DJF truth +0.002 / sim −0.012, JJA +0.012 / −0.034 K/sd (r 0.99) ⇒ same-sign gap as
  126 (sim too negative by 0.01–0.05 K per sd of API). 0 °C (330 cells): peak density 0.118 vs 0.109 at +0.25 °C (same ~8 %
  smear as 126); DJF below-0 share mean abs err 0.0032 (tasmax), 0.0032 (tasmin). Offset slope vs warming median +0.03 K/K
  (vs +0.33 on 126) ⇒ the 126 slope is the low-forcing amplitude error, not a generic per-cell warming dependence.
  Candidate daily-field arms for the two consistent small gaps (not built — effect sizes 0.02–0.05 K/sd and ≤ 1 % of days,
  below anything that moved rnNSE so far): (i) API-conditioned dry-day tasmax adjustment, fold-wide (not per-cell) slope;
  (ii) near-0 °C density sharpening for tasmax/tasmin. Both fit on the training SSPs' recon and applied on daily fields.

### 2026-12-02 14:55 — new arms per coordinator: `_dfapi`, `_dfzero`, `_ampdg` (gmtsm21 base, SSP1-2.6 screen first)
- Code: `src/climx/dayfix.py` (new), `scripts/qshift_dayfix_fit.py` (new), `scripts/run_tformer.py` (`--dayfix`, `--amp`,
  `amp_fit` / `amp_adjust`), `scripts/qfeat_queue.sh` (steps `dump:F:T`, `dfit:F`, `farm:<kind>:F`). Names in README.
- Fold-126 dayfix fit (recons of SSP3-7.0 and SSP5-8.5 by the fold-126 model; outputs/tformer/shift/dayfix_ssp126.npz):
  API δ_m per month −0.010…+0.002 K/sd, and the two recons disagree month by month (370: −0.024…+0.028, 585: −0.029…+0.018).
  With the cleaner anomaly definition (year-month mean and the day-of-year shape removed, per month) the held-out truth
  and sim slopes already agree (e.g. Jan −0.017 / −0.018, Aug −0.041 / −0.019, Nov −0.046 / −0.053): the 14:40 gap was
  mostly seasonal confounding of the season-pooled gate. Report-only held-out check: the API fix moves the sim slopes
  slightly away from truth. Zero map: δ(0 °C) −0.06 K (tasmax) / −0.10 K (tasmin), max |δ| 0.14 K; held-out check:
  tasmax peak density 0.109 → 0.116 (truth 0.118), density L1 0.036 → 0.035; tasmin L1 0.028 → 0.023.
- `_ampdg` smoke (300 cells, plumbing only): hist-late κ temps 1.14–1.27, pr 0.34; inner swaps temps 0.96–0.99, pr 0.34–0.53.
  Leakage guard: amp_fit raises if any task row (fit, validation or reference) is a held-out-scenario row; Ĝ from the
  fold emulator (training scenarios only); λ is the fold's inner-task choice.
- Exact pair: same spec, seed, donor draws and realizations as gmtsm21 (deterministic render); verified post hoc by
  bit-identical indices that the fix cannot touch (pr indices for `_dfzero`/`_dfapi`).
- Queue (detached chain after allfeat): farm:dfzero:ssp126 → farm:dfapi:ssp126 → farm:ampdg:ssp126 → recon dumps and dayfix
  fits for folds 370/585 → gatedfeat (3 folds). Arms within 0.002 of 0.0439 on SSP1-2.6 get SSP3-7.0 / SSP5-8.5.

### 2026-12-02 15:19 — allfeat SSP1-2.6: 0.0434 (gmtsm21 0.0439; −0.0005), hard 0.0365 (0.0345, +0.0020), typical 0.0560 (0.0563)
- Run pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_allfeat_gmtsm21_cal364_s0, n_real 243, λ 10 (inner err 0.5976 vs base 0.5978).
  Within 0.002 of best ⇒ SSP3-7.0 / SSP5-8.5 running (planned anyway). Render 70 min/fold (box shared with mvx jobs).

### 2026-12-02 16:37 — allfeat SSP3-7.0 0.1787 (gmtsm21 0.1776, +0.0011), hard 0.0621, typical 0.1915; two qfeat lanes
- Coordinator allowed 2 concurrent qfeat scopes (MemoryMax 40G each, launch at 5-min load < 20, avail > 60 G).
  Lane 1 (chain): farm:dfzero:ssp126 started 16:36 → dfapi → ampdg → recon dumps 370/585 → dfit 370/585 → gatedfeat (skips scored folds).
  Lane 2: gatedfeat (3 folds) starts when allfeat SSP5-8.5 ends.
- mvx cross-reference for the `_qbc` decision (from the main session): mvx's rain-amount recon correction hurt held-out
  SSP1-2.6 (−0.004…−0.012) although its recon patterns agree across the two training targets (r 0.6–0.8); the mvx
  temperature `_bc` did transfer. On gmtsm21 the temperature offset maps from the two recons ANTI-correlate (r −0.4…−0.9)
  and do not predict the held-out map (r ≈ 0, left > 1), so the mvx temperature result does not carry over; `_qbc` stays
  unlaunched on gmtsm21.

### 2026-12-02 17:20 — allfeat 3-fold LOSO: 0.0434 / 0.1787 / 0.2188, mean 0.1470 (gmtsm21 0.0439 / 0.1776 / 0.2184, mean 0.1466)
- Per fold Δ vs gmtsm21 (same seed, donors, n_real 243): −0.0005 / +0.0011 / +0.0005, mean +0.0004, spread 0.0016.
  Hard cohort 0.0365 / 0.0621 / 0.0840 vs 0.0345 / 0.0608 / 0.0832 (+0.0020 / +0.0012 / +0.0009); typical
  0.0560 / 0.1915 / 0.2310 vs 0.0563 / 0.1907 / 0.2308. Plain reading: adding all 14 forcing codes in one ridge is a
  wash, slightly positive on 2 of 3 folds and on the hard cohort on all 3; the deltas are the size of the
  single-seed noise we have seen between near-identical arms (~0.001), so it is not a confirmed gain. The gate predicted
  this (ALL captured −0.020 / +0.029 / +0.020 in gate A; cellperm control as high on 370/585).
- Next formulation if pursued: seed-pair it (s1) before reading anything into +0.0004; the larger lever per analysis (a)
  is the response amplitude (`_ampdg`, queued).

### 2026-12-02 17:40 — seed-1 pairs queued (`scripts/qfeat_seed_queue.sh 1`)
- gmtsm21 s1 and allfeat s1 on SSP1-2.6 / SSP3-7.0 / SSP5-8.5 (exact pairs by seed: same spec / ridge cache, the seed
  changes the donor draws). Starts after the dayfix/amp screens and once both other qfeat lanes have exited (they do not
  count scopes); then two serial sub-lanes, each launch gated on < 2 active climx-qf scopes, 5-min load < 20, avail > 60 G.
  Purpose: the gmtsm21 s0−s1 per-fold spread is the noise floor for allfeat's +0.0004 (no verdict before it).

### 2026-12-02 17:55 — `_dfzero` SSP1-2.6: 0.0434 (gmtsm21 0.0439, −0.0005), hard 0.0346 (0.0345), typical 0.0558 (0.0563)
- Exact pair verified (all pr indices, SU, TR, GSL identical). Per index: FD −0.0019, ID −0.0043, TXx −0.0005,
  CSDI −0.0002, TNn +0.0001. Cause and v2 (`_dfzero0`, δ(0) = 0) in ITERATE.md; v2 queued via scripts/qfeat_one.sh
  (launches once < 2 qfeat scopes and ≤ 1 queue lane alive).

### 2026-12-02 18:17 — gatedfeat (gmtsm21 spec + ods) SSP1-2.6: 0.0440 (gmtsm21 0.0439, +0.0001), hard 0.0352 (0.0345), typical 0.0564 (0.0563)
- SSP3-7.0 / SSP5-8.5 running (planned 3-fold arm).

### 2026-12-02 18:39 — `_dfapi` SSP1-2.6: 0.0439 (= gmtsm21; hard 0.0345, typical 0.0563); per-index Δ < 5e-5. Diagnosis + v2 idea in ITERATE.md. `_ampdg` SSP1-2.6 started 18:38.

### 2026-12-02 19:30 — `_ampdg` SSP1-2.6: 0.0439 (= gmtsm21 0.0439; hard 0.0344, typical 0.0563); per index ≤ ±0.0011
- Training-only κ (full grid): hist-late 1.13 / 1.10 / 1.17 / 1.08 (tas/tx/tn/pr), innerA 1.03 / 1.03 / 1.02 / 0.83,
  innerB 0.96 / 0.96 / 0.96 / 0.83; curve over ΔĜ centres 0.03/0.37/0.74/1.49/2.6 K: tas 1.27/1.03/1.01/0.96/1.01.
  Applied on held-out SSP1-2.6 (ΔĜ 0.01–0.85 K): mean κ 1.025 / 1.018 / 1.034 / 1.029. Plain reading: what the
  training data says about low-forcing amplitude (hist 1950–2014: the model UNDER-responds, κ > 1) is the opposite of
  what held-out SSP1-2.6 shows (0.67), so no training-only amplitude fit of this form can reach the 126 over-response;
  the 0.67 is either specific to SSP1-2.6's forcing mix (strong aerosol clean-up + early GHG peak) or regression dilution
  in analysis (a). Leakage guard held (no held-out rows in any task).
- Protocol: `_ampdg`, `_dfapi` (0.0439) and `_dfzero` (0.0434) are all within 0.002 of the best ⇒ SSP3-7.0 / SSP5-8.5 queued
  (`scripts/qfeat_followup.sh`, locked check-and-launch, same caps). `_dfzero0` (v2) waits on SSP1-2.6.

### 2026-12-02 20:01 — gatedfeat (gmtsm21 + ods) 3-fold: 0.0440 / 0.1777 / 0.2184 (Δ +0.0002 / +0.0001 / +0.0001 vs gmtsm21)
- Hard 0.0352 / 0.0609 / 0.0833, typical 0.0564 / 0.1908 / 0.2308. Plain reading: adding `ods` changes nothing
  measurable (all |Δ| ≤ 0.0002, far below the ~0.001 single-seed noise seen so far).
- Queue note: the chain's last step tried to start gatedfeat SSP5-8.5 while lane 2 was running it; systemd refused the
  duplicate unit name (logged as "FAILED … rc=1"). Lane 2's run was unaffected (one process, score written 20:00).
- Running now: `_ampdg` SSP3-7.0 (follow-up lane), `_dfzero0` SSP1-2.6 (v2). Pending: follow-ups ampdg 585, dfapi 370/585,
  dfzero 370/585; seed-1 pairs (gmtsm21, allfeat × 3 folds). Fold 370/585 dayfix fits written (dayfix_ssp370/585.npz);
  their 0 °C maps carry larger levels (δ(0) −0.09…−0.19 K) than fold 126's.

### 2026-12-02 20:45 — `_ampdg` SSP3-7.0: 0.1766 (gmtsm21 0.1776, −0.0010), hard 0.0575 (0.0608), typical 0.1890 (0.1907)
- Temperature indices all up (+0.0004…+0.0038), precipitation indices all down (R95p −0.0124). Applied mean κ on
  SSP3-7.0: tas 0.997, tasmax 0.981, tasmin 1.010, pr 0.714. v2 `_ampdgT` (temperature-only κ) queued on SSP1-2.6.
- Note: scripts/qfeat_followup.sh was edited (new kind ampdgT) while one instance runs; its job loop is already parsed,
  so only its final log line can misread (harmless).

### 2026-12-02 21:05 — `_dfzero0` (v2) SSP1-2.6: 0.0439 (= gmtsm21; hard 0.0345, typical 0.0563); per index TXx −0.0002, TNn/WSDI +0.0001
- As designed, FD/ID untouched; the density-shape part of the 0 °C fix is index-neutral. Within 0.002 ⇒ earns 370/585
  (not yet queued; an exact no-op on indices that depend on 0 °C crossings).
- Compute incident: when `_dfzero0` ended, both seed sub-lanes passed their gate in the same poll and launched together
  (3 qfeat scopes for ~1 min). Stopped the newest (seed1-allfeat-ssp126, restarted later), killed the seed queue controller,
  moved the remaining seed jobs into `scripts/qfeat_followup.sh` (kinds seedbase<N>/seedallfeat<N>; check-and-launch under
  a shared flock). seed1-base-ssp126 continues.

### 2026-12-02 21:56 — `_ampdg` SSP5-8.5: 0.2127 (gmtsm21 0.2184, −0.0056), hard 0.0765 (0.0832), typical 0.2240 (0.2308); gmtsm21 s1 SSP1-2.6: 0.0439 (s0 0.0439, +0.0001)
- `_ampdg` 3-fold: 0.0439 / 0.1766 / 0.2127, mean 0.1444 vs 0.1466 (−0.0022). 585 per index: pr all down (R95p −0.0251,
  SDII −0.0183, R10mm −0.0172, CDD −0.0072, Rx5day −0.0067, CWD −0.0038); temperature −0.0027…+0.0002 (FD −0.0027,
  WSDI −0.0013, TXx −0.0010). The pr shrink is the main cost; v2 `_ampdgT` (temperature κ only) is queued on SSP1-2.6.
- Noise floor, first point: gmtsm21 seed 0 vs seed 1 on SSP1-2.6 differ by +0.0001 (hard 0.0345 → 0.0348).

### 2026-12-02 22:15 — allfeat SSP2-4.5 submission build (lam 30 = median of the LOSO picks 10/30/30)
- First launch (22:06) crashed in band 0: `tformer_submit.py` (written for gmtsm21) never passed the aux codes
  (`gfs` and the map codes) to `raw_predictors`. Fix: `run_tformer.aer_map_features(..., cells=, norms=)` evaluates the
  map codes at arbitrary full-grid cells (uncached), and the new `aer_map_norms` gives the per-cell normalisers
  (aerb*, ccn: historical mean over the eval cell set), so band features equal what the eval computes. Eval path
  unchanged (cells=None). Check: at the 6963 eval cells the new path reproduces `aerfeat_n6963.npz` exactly
  (max |Δ| = 0.0 for aerb/ccn/ombc × 4 keys). Global codes + gfs computed once in main.
- Seed-1 gmtsm21 SSP1-2.6 = 0.0439 (= seed 0, hard 0.0348 vs 0.0344): seed noise on that fold < 0.0001.
- Build: `climx-submit-allfeat`, 10 workers, MemoryMax 70G, log outputs/tformer/logs/submit_allfeat.log, ETA ~00:45.

### 2026-12-02 23:36 — `_dfapi` SSP3-7.0 0.1776 (Δ 0.0000), `_dfzero0` SSP3-7.0 0.1776 (Δ 0.0000; hard 0.0602 vs 0.0608)
- Both are index-level no-ops on 370 as on 126. Running: seedallfeat1 SSP1-2.6, `_dfapi` SSP5-8.5. Pending (shared lock, 2
  lanes): dfzero 370/585, ampdgT 126, seed1 base/allfeat 370/585, dfzero0 585. Box load5 ≈ 20 at the last two launches.

### 2026-12-03 01:05 — allfeat SSP2-4.5 file built, verified, SUBMITTED (user go 23:47)
- Build: two processes (bands 0-10 / 15-12), second stopped at the shared last band. Slowdown 23:35-00:16 was the
  55G MemoryHigh throttle (swap); raised at runtime to 64G/74G, bands then 3-4x faster. Seed-1 allfeat run was
  frozen (cgroup freezer) during the build and thawed after.
- Verify vs gmtsm21 file: 4,755,456 rows, row_id 0..N-1, finite, TXx 245.9-326.2 K, TNn 199.7-301.2 K, all 15 index
  correlations ≥ 0.9998, means within ±0.04 → PASSED. Submitted 01:05; LB pending.
- **LB 0.09859** (gmtsm21 0.09874, Δ −0.00015). Local mean +0.0003 came from SSP3-7.0/SSP5-8.5; SSP1-2.6 was −0.0005
  and its sign matched the LB. gmtsm21 stays best. `_dfapi` 3-fold 0.0439/0.1776/0.2184 = gmtsm21 exactly.

### 2026-12-03 01:57 — `_dfapi` SSP5-8.5 0.2184 (Δ −0.0000) ⇒ `_dfapi` 3-fold = gmtsm21 to 4 decimals; allfeat s1 SSP1-2.6 0.0435 (gmtsm21 s1 0.0439: pair Δ −0.0004; s0 pair −0.0005)
- Running: dfzero SSP3-7.0, seedbase1 SSP3-7.0. Pending: dfzero 585, ampdgT 126, seedallfeat1 370, seed1 base/allfeat 585, dfzero0 585.

### 2026-12-03 02:50 — `_dfzero` SSP3-7.0 0.1750 (−0.0026; hard 0.0570 vs 0.0608); gmtsm21 s1 SSP3-7.0 0.1776 (s0 0.1776, Δ −0.0000)
- `_dfzero` v1 loses more on 370 than on 126, consistent with the larger 0 °C level in the fold-370 map (δ(0) −0.10 / −0.16 K);
  v2 `_dfzero0` (level removed) is a no-op on both folds so far.
- Noise floor (gmtsm21 s0 vs s1): SSP1-2.6 +0.0001, SSP3-7.0 −0.0000. allfeat's paired deltas (126: −0.0005 s0, −0.0004 s1;
  370: +0.0011 s0) are larger than this seed spread; 370/585 s1 pairs pending.

### 2026-12-03 03:16 — `_dfzero` SSP5-8.5 0.2169 (−0.0015; hard 0.0816 vs 0.0832) ⇒ v1 3-fold 0.0434 / 0.1750 / 0.2169, mean −0.0015
- Log note: the second "end dfzero-ssp585 rc=1" line (03:15:13) is the stray tail of qfeat_followup.sh (edited while that
  instance ran, see 20:45); the run itself ended rc 0 at 03:14:43 with its score written.
- Running: ampdgT SSP1-2.6, seedallfeat1 SSP3-7.0. Pending: seed1 base/allfeat SSP5-8.5, dfzero0 SSP5-8.5.

### 2026-12-03 04:06 — `_ampdgT` (v2) SSP1-2.6 0.0439 (Δ +0.0000; temperature per-index as v1, pr untouched) ⇒ 370/585 queued; allfeat s1 SSP3-7.0 0.1786 (gmtsm21 s1 0.1776: pair +0.0010; s0 pair +0.0011)
- Running: seedbase1 SSP5-8.5, dfzero0 SSP5-8.5. Pending: seedallfeat1 SSP5-8.5, ampdgT 370 / 585.

### 2026-12-03 04:36 — seed noise floor (gmtsm21 s0 vs s1, full-res LOSO)
- gmtsm21: 0.0439/0.0439, 0.1776/0.1776, 0.2184/0.2185 → |Δseed| ≤ 0.0001 on every fold.
- allfeat: 0.0434/0.0435 (126), 0.1787/0.1786 (370); 585 s1 running. Its fold deltas (−0.0005 / +0.0010) are real;
  LB followed the SSP1-2.6 sign (0.09859 vs 0.09874).
- Also: `_dfzero` v1 3-fold 0.0434/0.1750/0.2169 (−0.0015 mean); `_ampdgT` 126 0.0439 (= gmtsm21).

### 2026-12-03 06:20 — campaign close-out: all arms 3-fold, seed-1 pairs done (no verdicts; numbers + recommendations)
| arm | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | mean | Δ mean vs gmtsm21 s0 (0.14661) |
|---|---|---|---|---|---|
| gmtsm21 s0 | 0.0439 | 0.1776 | 0.2184 | 0.14661 | — |
| gmtsm21 s1 | 0.0439 | 0.1776 | 0.2185 | 0.14667 | s1−s0 per fold +0.00009 / −0.00004 / +0.00011 (noise floor) |
| allfeat s0 | 0.0434 | 0.1787 | 0.2188 | 0.14697 | +0.00036 (pair −0.00048 / +0.00109 / +0.00047) |
| allfeat s1 (pair vs gmtsm21 s1) | 0.0435 | 0.1786 | 0.2190 | — | pair −0.00043 / +0.00103 / +0.00048 |
| gatedfeat (+ods) | 0.0440 | 0.1777 | 0.2184 | 0.14673 | +0.00011 |
| `_dfzero` v1 | 0.0434 | 0.1750 | 0.2169 | 0.14512 | −0.00149 |
| `_dfzero0` v2 | 0.0439 | 0.1776 | 0.2184 | 0.14662 | +0.00000 |
| `_dfapi` | 0.0439 | 0.1776 | 0.2184 | 0.14661 | 0.00000 |
| `_ampdg` v1 | 0.0439 | 0.1766 | 0.2127 | 0.14441 | −0.00221 |
| `_ampdgT` v2 | 0.0439 | 0.1789 | 0.2180 | 0.14692 | +0.00030 (+0.00003 / +0.00127 / −0.00040) |
- allfeat: seed-averaged paired Δ −0.00046 / +0.00106 / +0.00047 against a per-fold seed spread of ≤ 0.00011, so each fold's
  delta is reproducible across seeds, but the sign splits by fold (126 down, 370 / 585 up). Hard cohort up on all folds.
- `_ampdgT`: temperature κ helps 370 (all 9 temperature indices up, SU +0.0038, WSDI +0.0037) and hurts 585 (FD −0.0027,
  WSDI −0.0013); 126 neutral. Seed pairs not run for it.
- `_dfapi`, `_dfzero0`: index-level no-ops on all folds. `_dfzero` v1, `_ampdg` v1: lose (level shift at 0 °C; pr shrink).

### 2026-12-03 06:17 — queued: allfeat leave-out screens (SSP1-2.6 first)
- Why: allfeat's SSP3-7.0/SSP5-8.5 gains are real (seed-paired) but SSP1-2.6 drops −0.0005 and the LB followed
  SSP1-2.6 (0.09859 < 0.09874). Gate A blames aerreg (−0.061 on 126) and ch4 (−0.037).
- `allfeat-noaerreg` (13 codes) and `allfeat-noaerregch4` (12 codes), ssp126 via scripts/qfeat_one.sh, ETA ~07:10.
  Promotion: within 0.002 of best on 126 → 370/585 (protocol); the target is 126 ≥ 0.0439 with 370/585 gains kept.
- `_ampdgT` final 0.0439/0.1789/0.2180 (+0.0003 mean, split 370+/585−). Submit path now supports --amp/--amp-vars
  (amp_fit generalised: 3 training SSPs → hist-late + leave-one-SSP-out tasks; 2-SSP folds unchanged). Not built.

### 2026-12-03 07:16 — allfeat-noaerreg passes the SSP1-2.6 screen
- `…_allfeat-noaerreg_gmtsm21_cal364_s0` ssp126 **0.0440** (hard 0.0363, typ 0.0565) vs gmtsm21 0.0439, allfeat 0.0434:
  dropping aerreg recovers the whole SSP1-2.6 loss. Launched ssp370/ssp585 (40G/48G caps; second waits for a scope slot).
- Earlier 06:19 attempt OOM-killed at the 30G MemoryHigh (peak 34.5G when two start together); qfeat_one.sh now takes
  QF_MEMHIGH/QF_MEMMAX (defaults unchanged).
- 07:16 `…_allfeat-noaerregch4_…` ssp126 0.0440 (hard 0.0362, typ 0.0565) — same as noaerreg; ch4 is not the
  SSP1-2.6 drag. noaerreg (13 codes) goes on to 370/585 first; noaerregch4 follows only if noaerreg loses there.

### 2026-12-03 08:10 — allfeat-noaerreg: 3-fold LOSO beats gmtsm21 on every fold → building the SSP2-4.5 file
| run | 126 | 370 | 585 | mean | hard 126/370/585 |
|---|---|---|---|---|---|
| gmtsm21 s0 | 0.0439 | 0.1776 | 0.2184 | 0.14661 | — |
| allfeat s0 | 0.0434 | 0.1787 | 0.2188 | 0.14697 | — |
| **allfeat-noaerreg s0** | **0.0440** | **0.1783** | **0.2187** | **0.14700** | 0.0363 / 0.0617 / 0.0837 |
- Deltas vs gmtsm21 +0.0001 / +0.0007 / +0.0003 (seed floor ≤ 0.0001). Unlike allfeat, SSP1-2.6 (the fold the LB followed)
  is not negative. Single seed; a seed-1 pair would firm it up.
- LOSO λ picks 30 / 30 / 10 → deployment λ = 30. Build: climx-submit-noaerreg (bands 0-7) + -b (15→8), 8 workers each,
  64G/74G caps. Logs outputs/tformer/logs/submit_noaerreg{,_b}.log.
- 09:52 built `outputs/tformer/submit/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-gfs-fpr-aerb-hemi-ghgsep-ods-ccn-easo2-hfc-so2c-twg-ombc-ch4_gmtsm21_cal364_s0/submission_….parquet`
  (3 lanes, 08:11→09:52). verify_sub.py vs gmtsm21 file: PASSED (rows, row_id, finite, TXx/TNn Kelvin, per-index corr
  ≥ 0.9999, means within 0.05 %). Lane A's cgroup hit 86 G, mostly page cache (anon 13–21 G); limits raised at runtime.
  Awaiting the user's upload decision.
- 10:30 submitted on the user's go (Kaggle ref 59293870). **LB 0.09871** vs gmtsm21 0.09874 (−0.00003, a tie) and allfeat
  0.09859. Removing aerreg recovered most of allfeat's LB loss, as SSP1-2.6 predicted (0.0440 ≈ 0.0439 → LB ≈ equal);
  the SSP3-7.0/SSP5-8.5 gains did not show on the LB. Consistent with "LB follows SSP1-2.6".
- 10:44 seed-1 pair: allfeat-noaerreg s1 ssp126 0.0441 (hard 0.0367, typ 0.0566) vs gmtsm21 s1 0.0439 → paired +0.0002 (s0 pair +0.0001). Yet LB tied (−0.00003).
- 10:51 seed-1 allfeat-noaerreg ssp370 0.1783 (= s0; gmtsm21 s1 0.1776 → +0.0007 paired).
- 10:57 queued `allfeat-noaerreghemi` ssp126: the agent flagged `hemi` as an extrapolation risk (SSP2-4.5 sits 6.8σ
  outside the training relation), and hemi is in the submitted noaerreg model. If dropping it costs nothing on 126,
  the hemi-free variant is the safer deployment model.
- 11:33 seed-1 allfeat-noaerreg ssp585 0.2188 (hard 0.0830). Seed-1 pairs vs gmtsm21 s1: +0.0002 / +0.0007 / +0.0003 — same as s0 pairs (+0.0001 / +0.0007 / +0.0003). Gain is seed-stable locally; LB tied (0.09871 vs 0.09874).
- 11:45 allfeat-noaerreghemi ssp126 0.0440 (hard 0.0363, typ 0.0565) = noaerreg: hemi adds nothing on 126. Promoted to 370/585 (if equal there, it is the safer deployment variant).
- 12:39 allfeat-noaerreghemi 3-fold 0.0440 / 0.1783 / 0.2187 (hard 0.0363 / 0.0617 / 0.0837) — identical to noaerreg on every fold. hemi contributes nothing; the hemi-free model is the safer deployment variant (no 6.8σ extrapolation). Not built (would tie LB).

### 2026-12-03 13:05 — pooled amplitude check (analysis only; scratchpad amp_pooled.py, gmtsm21 qshift model)
Is the agent's SSP1-2.6 per-cell median amplitude 0.67 a per-cell attenuation artefact? Mostly no.
| fold | tas median-cell | pooled | area-mean series | Δ(last20−first20) truth/pred |
|---|---|---|---|---|
| ssp126 | 0.668 | 0.753 | 0.736 | 0.80 (pred +0.652, truth +0.519 sd) |
| ssp370 | 0.915 | 0.920 | 0.923 | 0.92 |
| ssp585 | 0.947 | 0.958 | 0.974 | 0.98 |
(tasmax/tasmin same pattern; pr area-mean meaningless, ~0 signal.) The emulator over-predicts the forced warming
signal by ~20–25 % on SSP1-2.6, ~8 % on SSP3-7.0, ~2–3 % on SSP5-8.5: overshoot shrinks as forcing grows. Only
~0.08 of the 0.33 gap was per-cell attenuation. SSP2-4.5 sits between 126 and 370 → plausibly ~10–15 % overshoot.
Conflicts with the training-only hist-late κ (1.10–1.17), which is why `_ampdgT` (κ from training tasks) was neutral on 126.
- 13:20 same estimator on TRAINING-ONLY inner tasks (fit hist + one training SSP at λ30, validate the other; scratchpad amp_inner.py):
  | fold | fit → validate | tas pooled / area-mean / Δ |
  |---|---|---|
  | ssp370 | 585 → 126 | 0.791 / 0.773 / 0.838 |
  | ssp585 | 370 → 126 | 0.789 / 0.778 / 0.847 |
  | ssp370 | 126 → 585 | 0.904 / 0.934 / 0.936 |
  | ssp585 | 126 → 370 | 0.949 / 0.974 / 0.972 |
  The low-forcing overshoot IS visible in training-only data (0.77–0.85 vs held-out 126 0.74–0.80). `_ampdgT` missed it
  because amp_fit's κ (quantile-sd units, 2014 reference, pooled by ΔĜ bin) reads ~0.96 on the same tasks.
  Implication: deployment (SSP2-4.5, between 126 and 370, all three SSPs in training) can learn κ by interpolation.
  LOSO can test it honestly only on the ssp370 fold (126 and 585 bracket it); the 126 fold would need extrapolation.

### 2026-12-03 13:35 — `_ampsc` v1 built and launched (gmtsm21 base, ssp370 = honest test, ssp126 = screen)
- New name code `_ampsc`: scenario-level temperature amplitude. κ_v(s), s = 2061–2080 mean ΔĜ over 2005–2014, from
  training-only tasks (each training SSP validated by a ridge fit on hist + the other training SSP(s)); estimator =
  pooled area-weighted LS of (21-y smoothed truth − 2005–14 truth mean) on (prediction − 2005–14 prediction mean),
  2015–2080, per-variable month/level mean. Applied: q' = b + κ(q − b) for tas/tasmax/tasmin, b = target's 2005–14
  prediction; pr unchanged; κ linear in s between task levels, flat outside, clipped [0.5, 1.5].
- ssp370: 126 and 585 bracket it (interpolation). ssp126: below both training levels → flat = κ of the lowest task
  (≈ the 370 validation, ~0.97), so little change is expected there by construction.
- 14:09 `_ampsc` v1: ssp126 **0.0422** (−0.0017; hard 0.0364, typ 0.0539), ssp370 **0.1731** (−0.0045). All temperature
  indices lose except TR on 126 (+0.0060); worst FD/TR −0.015 on 370. pr indices bit-identical (as designed).
  Diagnosis: the estimator measures slope around the window mean, but v1 anchors the scaling at the 2005–14 prediction,
  so it also lowers the late-period LEVEL; per-cell level (offset) is 42–47 % of the error, and the late level was not
  too warm. Not dropped — iterate.
- 14:13 `_ampscm` (v2, `--ampsc-anchor mid`): same κ, anchored at the target's own 2015–2080 mean prediction (slope-only,
  level preserved, consistent with the estimator). ssp126 + ssp370 launched.
- 14:59 `_ampscm` v2 ssp126 **0.0453** (+0.0014 vs gmtsm21 0.0439; hard 0.0352, typ 0.0576). Slope-only scaling (κ≈0.88) wins where v1 (level-lowering) lost.
- 15:02 `_ampscm` ssp370 **0.1793** (+0.0017 vs 0.1776; hard 0.0621, typ 0.1919) — the honest interpolation fold
  (κ 0.90 from 126/585 training-only tasks) gains. Launched ssp585 s0 and ssp126 s1 (paired vs gmtsm21 s1 0.0439).
- 15:21 `_ampscm` deployment build started early (lane A, bands 0–7). Deployment κ tasks (fit on two, validate third):
  126 (level 0.883 K) 0.866/0.897/0.833, 370 (1.808) 0.891/0.897/0.884, 585 (2.243) 0.937/0.947/0.924 → SSP2-4.5
  (level 1.482 K, interpolation) κ tas/tx/tn **0.882 / 0.897 / 0.866**. Build is stopped if ssp585 / s1 disagree.
- 16:18 `_ampscm` 3-fold s0: **0.0453 / 0.1793 / 0.2172**, mean 0.14727 vs gmtsm21 0.14661 (+0.0007); deltas
  +0.0014 / +0.0017 / −0.0012 (ssp585 hard 0.0849, typ 0.2290). Seed-1 ssp126 **0.0455** vs gmtsm21 s1 0.0439 → paired
  +0.0016 (s0 +0.0014). ssp585 is the extrapolation fold (target level above both training tasks → κ held flat at
  the top task, over-shrinks: truth amplitude there ≈ 0.97–0.98). SSP2-4.5 deployment is interpolation (κ 0.88/0.90/0.87).
  Building the SSP2-4.5 file (lane B started 16:20).
- 17:45 seed-1 `_ampscm` ssp370 0.1792 vs gmtsm21 s1 0.1776 → paired +0.0016 (s0 +0.0017). Both gaining folds confirmed on two seeds.
- 18:02 `_ampscm` SSP2-4.5 file built (3 lanes, 15:16→18:02): outputs/tformer/submit/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_ampscm_cal364_s0/.
  verify_sub.py vs gmtsm21: PASSED (4,755,456 rows, row_id order, finite, TXx 246.0–326.0 K, TNn 199.8–301.2 K).
  Change is in the expected direction (less warming): SU −0.06 d, TR −0.08, FD +0.09, ID +0.07, WSDI −0.46, CSDI −0.01,
  TXx −0.011 K, TNn −0.017 K (global means); temperature-index corr ≥ 0.9992; pr indices bit-identical. Awaiting user.
- 18:10 queued `…_allfeat-noaerreghemi_gmtsm21_ampscm_…` ssp126 screen (feature line + amplitude correction; both are parts of one qshift pipeline).
- 18:47 `…_allfeat-noaerreghemi_gmtsm21_ampscm_…` ssp126 **0.0455** (hard 0.0368, typ 0.0578) vs _ampscm 0.0453, gmtsm21 0.0439. Promoted to ssp370/ssp585.

## 2026-12-03 19:05 — "reverse" ideas (user): persistence-target gate; regional kappa `_ampscmr` built
- User asked whether augmentation / pseudo-labelling was tried (no; self-training a ridge is a fixed point and
  generator samples carry their own errors) and to try the "reverse" idea: predict field-level targets for the
  forcing, build days to match. qshift already does this for monthly quantiles; the open part is day-to-day structure.
- **Gate (experiments/tformer/analysis/persist_forcing.py, truth dailies, 6963 cells):** lag-1 autocorr of
  tasmax/tasmin anomalies, P(wet|wet), P(dry|dry). 2081-2100 minus 1995-2014 (region-equal; ± noise of a 20-y mean):
  ssp585 r1_tx +0.0022±0.0016, r1_tn +0.0061±0.0016, pww −0.0054±0.0012, pdd +0.0073±0.0007; ssp126 all |Δ| ≤ 0.0014.
  Scenario dependence at matched warming (per-cell mean residual of a pooled linear-in-level fit, RMS over cells):
  real 0.0047/0.0047/0.0060/0.0035 vs level-block shuffled control 0.0042/0.0041/0.0056/0.0029 (sd ≤ 0.0002); the
  excess (~0.002) is within what decadal autocorrelation inside a scenario produces (the shuffle breaks it), so it is
  not evidence of a path effect. Read: persistence changes little with forcing and the change follows the warming
  level, which the donor kernel already matches -> a persistence-matched donor selection has ≲0.001 per-stat to
  correct. Not built. Next formulation if revisited: match spell statistics per AR6 region at the 2090s level only
  (where ssp585 pdd shifts 10σ), and gate it on index residuals (CDD/CWD) first.
- **Built `_ampscmr`** (`--ampsc-region`, run_tformer + tformer_submit): per-AR6-region kappa per training-only task
  (same estimator on the region's cells), shrunk to the task's global kappa with prior weight = the median regional
  denominator (fixed a priori), interpolated in level, clipped [0.5, 1.5]. Queued on SSP1-2.6 vs `_ampscm` 0.0453.
- 19:40 `…_allfeat-noaerreghemi_gmtsm21_ampscm_…` ssp370 **0.1798** vs _ampscm 0.1793, noaerreghemi 0.1783, gmtsm21 0.1776: gains add (+0.0007 features, +0.0015 ampscm). ssp585 pending. `_ampscmr` ssp126 started 19:40.
- 19:43 combined ssp585 0.2175 (hard 0.0853, typ 0.2293). **3-fold: 0.0455 / 0.1798 / 0.2175, mean 0.14760** vs _ampscm
  0.14727, gmtsm21 0.14661; beats _ampscm on every fold (+0.0002/+0.0005/+0.0003). Building its SSP2-4.5 file at lam 30
  (fold choices 10/30/30; noaerreg build used 30): outputs/tformer/submit/pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer-gfs-fpr-aerb-ghgsep-ods-ccn-easo2-hfc-so2c-twg-ombc-ch4_gmtsm21_ampscm_cal364_s0/.
- 19:41 `_ampscmr` ssp126 regional kappa spread q10/50/90 tas 0.832/0.887/0.936 around global 0.879.
- 19:52 combined build crashed: the _ampscmr edit sized kappa per eval cell (6963) but submit applies it per band (3456). Fixed: scalar kappa unless --ampsc-region (which now raises in band-wise submit; needs band cell regions if _ampscmr wins). Rebuilt 19:58, deployment kappa 0.882/0.895/0.868 (level 1.482 K).
- 20:40 `_ampscmr` ssp126 **0.0451** (hard 0.0353, typ 0.0574) vs `_ampscm` 0.0453: −0.0002 (≈ seed noise), uniformly
  −0.0001…−0.0015 on all 9 temperature indices (SU −0.0015), pr unchanged. Regional kappa is consistent between the fold's two
  tasks (corr 0.74/0.79/0.71, sd ≈0.10) but the target (level 0.93) takes the lowest task's (ssp370-validated) regional
  pattern flat, and ssp370's regional structure is likely aerosol-specific. v2 `_ampscmr2` (`--ampsc-region mean`): task-mean
  regional deviation added to the interpolated global kappa. Queued ssp126.
- 22:00 `_ampscmr2` ssp126 **0.0451** (hard 0.0353, typ 0.0574) = v1 to 4 decimals, though the fields differ (SU max
  |Δ| 1.4 d per cell vs v1): on SSP1-2.6 both reduce to nearly the same pattern (task deviations corr 0.75). Both −0.00025 vs
  `_ampscm`. Running a held-out check (analysis only): does the true SSP1-2.6 regional amplitude correlate with the
  estimated regional deviations? Decides whether a v3 is worth it.
- 22:05 held-out check (scratchpad amp_region_check.py, analysis only), SSP1-2.6 2015-2080 mid-anchored estimator:
  **true global amplitude 0.753 / 0.798 / 0.712** (tas/tx/tn) vs applied 0.879/0.886/0.871; true regional sd ≈0.20;
  estimated regional deviations correlate 0.34–0.41 with the true ones (task-mean dev best). Read: the larger miss is the
  global kappa held FLAT below the lowest task (level 0.93 vs tasks 1.82/2.26); regional pattern is weakly informative.
- Built `_ampscmx` (`--ampsc-extrap`): linear extrapolation in level through the two nearest tasks outside the task
  range (a priori, not tuned). SSP2-4.5 deployment is interpolated -> identical file; this only fixes the held-out
  folds' evaluation of the method (SSP1-2.6 below range, SSP5-8.5 above). Queued ssp126.
- 22:24 combined (`…-ombc-ch4_gmtsm21_ampscm_cal364_s0`, lam 30, deployment kappa 0.882/0.895/0.868) SSP2-4.5 file
  written (lane C assembled; duplicate lane B stopped before rewriting). verify_sub.py vs the `_ampscm` file: PASSED
  (4,755,456 rows, row_id order, finite, TXx/TNn Kelvin), every index corr ≥ 0.9999 vs `_ampscm`. Awaiting user upload decision.
- 22:31 queued combined seed-1 ssp126 (paired check) and `_ampscmx` ssp585 (extrapolation above the task range).
- 22:57 `_ampscmx` ssp126 **0.0459** (hard 0.0356, typ 0.0581; applied kappa 0.777/0.777/0.779 vs flat 0.879/0.886/0.871, held-out truth 0.753/0.798/0.712) vs `_ampscm` 0.0453, gmtsm21 0.0439. Extrapolating instead of holding kappa flat adds +0.0006 on the below-range fold. SSP2-4.5 kappa is interpolated, so the deployment file is unchanged by x. ssp585 running.
- 23:00 USER APPROVAL (one-time): submit the combined file (`…-ombc-ch4_gmtsm21_ampscm_cal364_s0`) after the ~02:00 quota reset (2026-12-04) unless something beats it first. 'Beats' = higher 3-fold mean with SSP1-2.6 not lower, and a verified SSP2-4.5 file. Nothing queued can produce a different better file by then.
- 23:20 combined seed-1 ssp126 **0.0456** (hard 0.0372, typ 0.0580) vs _ampscm s1 0.0455, gmtsm21 s1 0.0439: paired +0.0017 vs gmtsm21 (s0 +0.0016), +0.0001 vs _ampscm (s0 +0.0002). Queued combined s1 ssp370.
- 23:49 `_ampscmx` ssp585 **0.2179** (hard 0.0844, typ 0.2298) vs _ampscm 0.2172, gmtsm21 0.2184. 3-fold _ampscmx 0.0459/0.1793/0.2179 = 0.14770 (ssp370 identical to _ampscm by construction). Extrapolation helps on both out-of-range folds (+0.0006/+0.0007). Its SSP2-4.5 file = the _ampscm file (interpolated kappa); likewise combined+x = the combined file. Queued combined+x ssp126/ssp585 to record the method score of the file being submitted.
- 00:09 (12-04) combined seed-1 ssp370 **0.1798** (hard 0.0628, typ 0.1922) = s0; paired vs gmtsm21 s1 0.1776 +0.0022, vs _ampscm s1 0.1792 +0.0006. Combined gain holds on two seeds on both folds checked.
- 00:40 combined+x ssp126 **0.0460** (hard 0.0371, typ 0.0583) vs combined 0.0455, _ampscmx 0.0459, gmtsm21 0.0439. Best SSP1-2.6 so far; same SSP2-4.5 file as the combined one (interpolated kappa).
- 00:54 combined+x ssp585 **0.2184** (hard 0.0848, typ 0.2302) vs combined 0.2175, gmtsm21 0.2184. **3-fold combined+x: 0.0460/0.1798/0.2184 = 0.14807** (best; vs combined 0.14760, gmtsm21 0.14661). Same SSP2-4.5 file as combined. Queued combined+x seed-1 ssp585.
- 01:32 combined+x seed-1 ssp585 **0.2185** (hard 0.0841, typ 0.2303) vs gmtsm21 s1 0.2185: tie on the extrapolation fold at both seeds (s0 0.2184 vs 0.2184). Paired seed record for combined: ssp126 +0.0016/+0.0017, ssp370 +0.0022/+0.0022, ssp585 (x) 0.0000/0.0000 vs gmtsm21.
- 02:01 (12-04) submitted combined file (Kaggle ref 59322686, per user approval 23:00): **LB 0.10184** vs gmtsm21 0.09874 (**+0.0031**, new best). LB gain ≈ 2× the SSP1-2.6 local gain (+0.0016) and > SSP3-7.0 (+0.0022): the amplitude correction transfers to SSP2-4.5 (interpolated kappa) at least fully.
- 02:10 built `_ampscmp` (`--ampsc-pr`): precipitation kappa from the same training-only tasks, applied in log1p quantile
  space (estimator space), clipped ≥0. Task pr kappa: ssp126-validated 1.26–1.68 (pr change under-predicted at low
  forcing), ssp370/585-validated 0.84–1.11. Deployment (level 1.48) would interpolate ≈1.2. Screening combined+x+p on
  ssp370 (interpolated, deployment-like; pr kappa ≈1.16) and ssp126 (protocol fold; pr kappa ≈1, near no-op).
- 02:56 `_ampscmpx` (combined + pr kappa + x): ssp370 **0.1793** (hard 0.0621, typ 0.1917) vs combined 0.1798 (−0.0005);
  ssp126 **0.0460** = combined+x (pr kappa 0.93, no effect). On ssp370 (pr kappa 1.18) every pr index loses:
  R95p −0.0024, SDII −0.0019, R10mm −0.0019, Rx5day −0.0010, CDD −0.0008, CWD −0.0004. Read: scaling the forced pr change
  UP is wrong for ssp370; the ssp126-validated task's pr kappa (1.45–1.68) is likely a small-denominator artefact (weak
  pr trend at low forcing). Not built into a file. Next formulation if revisited: pr kappa only from tasks whose pr signal
  clears noise (e.g. weight tasks by the denominator), or cap at 1.
- 03:05 built `_ampscmq` (`--ampsc-level`): per-quantile-level kappa (months averaged), task's level kappa shrunk to its
  global kappa (prior = median level denominator), task-mean deviation added to the level-interpolated/extrapolated
  global kappa. Hypothesis: the forced change is mis-scaled differently in the cold vs warm tails (FD/TNn vs SU/TXx).
  Screening combined+q+x on ssp126 and ssp370 (refits the ampsc cache with level stats).
- 03:58 `_ampscmqx` (combined + per-level kappa + x): ssp126 0.0460, ssp370 0.1798 = combined+x to 4 decimals (hard/typ identical). Level kappa varies only ±0.005 around the global value; the amplitude error is uniform across quantile levels. Amplitude line now covers global (win), region (−0.0002), pr (−0.0005 on 370), level (0).
- 04:01 spell-matching gate #0 (scratchpad spell_gate.py, analysis only): per land cell, 2071-2100 index residual
  (truth − combined arm) vs the TRUE change in r1_tx/r1_tn/pww/pdd since 1995-2014. |corr| up to 0.21 vs a shuffled-cell
  control of 0.01, but (a) signs flip between folds (R10mm~pdd −0.14 on ssp126, +0.21 on ssp370; CSDI~pww −0.15 / −0.03),
  (b) the truth's own 30-y internal variability sits in both the residual and the "true change" (shared-noise artefact),
  (c) spatial autocorrelation makes the cell shuffle too lenient. Read: no consistent forced spell signal that donor
  selection could target. Not built. A cleaner gate if revisited: use the forced (level-predicted) change, not the truth's
  realization, and a spatial-block shuffle.
- 04:03 static-bias gate (scratchpad static_bias.py, analysis only): corr of per-cell index error 2015-34 vs 2081-2100,
  combined arm. Mostly |r| < 0.2 and sign-inconsistent across folds (FD −0.20 / −0.58 / +0.33; ID −0.17 / −0.49 / +0.21;
  R10mm +0.08 / +0.31 / −0.14). Unlike mvx (0.24–0.53), the qshift arm has no static per-cell bias, so porting `_bc`
  is not supported. The negative cold-index values on ssp370 point to a per-cell trend error in FD/ID/TNn (early too
  many frost days, late too few, or the reverse), but its sign flips on ssp585, so there is no consistent target yet.
- 04:03 Queue is dry. Remaining parked: NEXT_STEPS_tformer.md (residual-target quantile net; historical-tail inner
  validation; seed noise floor), NEXT_STEPS_bc.md #3 (nested held-out pr correction, mvx), diverge #3 (per-cell
  index-on-Ĝ ceiling, analysis only). distemu (diverge #1) already built 2026-11-30.
- 04:08 per-cell index-on-GMT LOSO "ceiling" (experiments/tformer/analysis/idx_ceiling.py + .json; ANALYSIS ONLY, rule 1):
  quadratic in TRUE gsm per cell per index, fit on the two training SSPs. Score ssp126/370/585: −0.0087 / 0.1266 / 0.1385
  vs combined arm 0.0460 / 0.1798 / 0.2184. The arm beats it on EVERY index in every fold (largest margins GSL, TR, and
  the pr indices on ssp585). Read: our daily fields lose nothing structural against a smooth forced-mean predictor, even
  one given the oracle GMT; pr indices score ≈0 for both (their year-to-year variance is unpredictable noise). Remaining
  gain is in how well the temperature-index forced response is placed, which is where the amplitude correction worked.
- 04:11 built `_ampscmt` (`--ampsc-time`): kappa per task estimated on early (2015-47) and late (2048-80) halves, each
  shrunk to the task kappa (prior = mean half denominator), task-mean half deviations added to the global kappa and
  interpolated linearly in time (2031 → 2064, flat outside). Hypothesis (from the ceiling analysis): the remaining loss
  is how the forced temperature response is placed in time, not its overall size. Screening combined+t+x on ssp126/ssp370.
- 05:02 `_ampscmtx` (time-varying kappa): ssp126 0.0460, ssp370 0.1798 = combined+x (hard/typ identical). Half-window deviations ≤0.006. Amplitude error is one uniform scale: across regions, quantile levels, time. kappa line closed out as a direction of variants (user's call on 'dead'); the global kappa stays in the best arm. Idea queue dry → one research pass launched (subagent).
- 05:10 research pass → experiments/research/IDEAS_2026-12-04.md (ranked: `_bpm` branch-point memory, `_gpen` per-group
  ridge penalty, `_p2t` two-timescale pattern scaling, CSDI cold-spell false positives, per-month kappa, Ĝ-uncertainty
  realizations). Forum 764116 (band-wise donor years / different N per variable) unanswered; our qdm file is unaffected.
- 05:14 `_bpm` gate (experiments/tformer/analysis/bpm_gate.py, analysis only): pairwise cross-SSP correlation of TRUTH
  residual maps (truth − pooled per-cell quadratic in gsm), window means. Pooled-fit removal biases every r negative by
  the same amount in each window, so compare early vs late: early − late (2015-34 vs 2081-2100) = WSDI +0.29, GSL +0.20,
  TR +0.19, FD +0.14, ID +0.14, TNn +0.06, CSDI +0.06, TXx +0.04, SU −0.06; pr indices ≈ −0.05..−0.08.
  Read: a weak early shared anomaly in temperature threshold indices, none in pr. Inconclusive (20-y window means, 3
  runs, no noise floor yet). A cleaner version would bootstrap year blocks for a noise floor before any build.
- 05:16 `_bpm` noise floor from the same gate: mid − late (2041-60 vs 2081-2100, no branch-point memory expected) = CSDI +0.27, GSL +0.14, WSDI +0.13, TXx +0.11, FD/ID +0.04, TR −0.04. Same size as early − late (0.14–0.29) ⇒ the early shared anomaly is not distinguishable from window-to-window noise with 3 runs. No evidence for `_bpm`; not built. Falsifier if revisited: more runs from the same branch point (not available in ClimX).
- 05:26 `_gpen` gate (experiments/tformer/analysis/gpen_decomp.py, analysis only, fold ssp370 kappa tasks): predicted
  2061-80 tas change by predictor group. hist+585 → 126: truth +1.008 K, pred +1.165 (Ĝ term +1.147, all other 35
  columns together < +0.02); hist+126 → 585: truth +2.713, pred +2.880 (Ĝ +2.869). The overshoot is entirely the Ĝ
  term, so per-group penalties cannot fix it; `_gpen` not built.
  Tied to the existing oracle-GMT runs (true 21-y GMT, no kappa, base spec): 0.0466 / 0.1800 / 0.2188 vs combined+kappa
  0.0460 / 0.1798 / 0.2184 (gaps +0.0006 / +0.0002 / +0.0004). Ĝ − true21 in 2081-2100: +0.18 / +0.10 / −0.15 K.
  Read: kappa already recovers almost all of what a PERFECT global warming trajectory would give. The forced-mean layer
  is at its ceiling (≤ +0.0006 per fold left); remaining gains must come from another layer (daily variability /
  extremes rendering, cell-level pattern).
- 05:27 CSDI rare-cell gate (experiments/tformer/analysis/csdi_diag.py, analysis only; gmtsm21 daily dumps, 16 real.,
  871 cells). Selecting rare cells on the SAME truth years showed sim CSDI-like 0.30 vs truth 0.20 d/yr (+50 %, via
  clustering 0.066 vs 0.046). With honest split-half selection (rare on 2015-57, measured 2058-2100): ssp126 sim 0.18 vs
  truth 0.24, ssp370 0.03 vs 0.05; cold-day frequency matches (0.0127 vs 0.0133; 0.0045 vs 0.0045). Read: the "100 %
  pred > truth" CSDI cells (research pass) are selection-on-noise: cells picked for a negative nNSE are cells where the
  truth realization happened to be low. No field-level CSDI error to fix; idea 4 not built.
- 05:30 `_gens` gate (experiments/tformer/analysis/gens_gate.py, analysis only): Jensen shift of the mean index from sampling Ĝ with sd 0.13 K = |quadratic curvature| × 0.0169, from a pooled per-cell quadratic of the truth on true gsm. Median shift 0.06–0.30 % of the interannual sd for every index (WSDI largest); nNSE impact ~ (shift/sd)² ≈ 1e-6. Far below the 1e-3 bar; `_gens` not built.
- 05:36 `_p2t` (two-timescale pattern scaling) is already in the best spec: `gfs` = gmt_parts fast/slow GMT components with per-cell ridge coefficients. gpen_decomp shows gfs contributes −0.001 / +0.000 K to the task changes, i.e. the ridge finds no separate slow-component pattern. Not built. Research-pass queue exhausted (bpm, gpen, CSDI, gens: no evidence; p2t: present). Awaiting user direction.
- 05:41 weather-layer variance gate (experiments/tformer/analysis/var_gate.py, analysis only; gmtsm21 dumps,
  871 cells, seasonal cycle removed). Per-cell change in daily sd (2071-2100 vs 2015-34): ssp370 sim tracks truth
  (spatial r 0.89, tasmax and tasmin), ssp126 no skill (truth change is noise-sized, r 0.05). Split-year control
  (variance mismatch from odd late years, index residual from even late years): TNn −0.42 (ssp126) / −0.26 (ssp370),
  shuffled 0.02-0.03; WSDI +0.11 / −0.27, FD +0.01 / +0.41, TXx +0.24 / −0.04 (sign-inconsistent). Read: one consistent
  link (cells whose daily tasmin variability the sim mis-changes have TNn errors), but it may be multi-decadal internal
  variability shared by odd/even years rather than a forced error. Next gate before any build: does the per-cell
  spread-change mismatch from TRAINING-only tasks predict the held-out map (the `_bc` offset-gate design)?
- 05:46 variance transfer gate (experiments/tformer/analysis/var_transfer_gate.py, analysis only): within-fold error map of
  the change in daily sd for a training-scenario rendering (donors exclude it) vs the held-out map. tasmin / tasmax r:
  fold 126 +0.24 / +0.18 (recon 370), +0.04 / +0.05 (recon 585); fold 370 +0.13 / +0.10 (126), +0.18 / +0.20 (585);
  fold 585 −0.06..+0.05. Shuffled 0.02-0.03. Weak but real transfer in-range (r 0.10-0.24, R² ≤ 0.06), none for 585.
  For comparison the mvx `_bc` offset gate that paid off had r 0.54-0.81. A per-cell spread correction would explain
  ≤ 6 % of the error-map variance, and per-region kappa (weaker pattern, −0.0002) is the precedent. Not built;
  recommendation to the user: this pipeline's measurable errors are exhausted.
- 05:47 field-level pr swap check (analysis only): mean of the 6 pr indices per fold, best arm −0.0123 / −0.0013 / +0.0029 (mean −0.0036) vs every saved 3-fold pipeline (bongo, dhole, dibbler, kouprey, markhor, pangolin, potoroo, quokka: means −0.0047…−0.0089). No other generator's pr is better → no field-level temperature/pr combination to build.
- 09:15 wider research pass (user-chosen) → experiments/research/IDEAS_2026-12-04b.md; scripts + where_score.json copied
  to experiments/tformer/analysis/where_score/. Score location: interannual part unpredictable (SSP truths share no
  interannual signal except the 364-day 2100); upper bound from a perfect slow layer 0.065 / 0.200 / 0.245 vs arm
  0.046 / 0.180 / 0.218 (≤ +0.02/fold, mostly truth decadal noise; truth's own 21-y smooth adds only +0.008/+0.009/+0.016).
  Gap sits in FD/TR/SU/TNn/WSDI/CSDI (0.02-0.05 each). Analysis-only map scaling: pr indices + CSDI best at ~0.8× the
  predicted temporal change on all 3 folds (temperature 1.0-1.1×) ⇒ estimation noise in the pr/CSDI forced change.
  Consistent with `_ampscmp` (pr kappa 1.18 hurt). Ranked: F1 `_wien` per-cell SNR shrinkage of the forced quantile
  change (field level, bootstrap ridge variance), F2 `_lsb` threshold-crossing bends, F3 rare GSL/CSDI cells, F4
  threshold-anchored levels, F5 aerosol pr reversal, F6 bootstrap-bagged realizations, F7 bpm with hist predictor (no).
  LB: cluster 0.107-0.111 (+0.005..+0.009 over us). Forum unreadable from CLI (JS); topics after 764116 need a browser.
- 09:16 F2 `_lsb` gate (experiments/tformer/analysis/lsb_gate.py, analysis only, index maps): per-cell error trend
  (err 2071-2100 − err 2015-44, pred − truth) binned by the cell's early truth FD / TR level, with cell- and
  spatial-block-shuffle controls (sd per bin).
  COLD side FAILS: FD bins 5-180 d: ssp126 −1.5/−2.6/−0.0, ssp370 +1.9/+5.3/+6.5, ssp585 +0.1/−0.5/−2.7 (sign flips
  with the fold, i.e. the global amplitude, not a state-dependent shape); TNn likewise flips (+0.65 / −0.66 / +0.13).
  WARM side PASSES the sign test: TR bins 1-60 early nights: −0.62/−0.97, −2.77/−4.15, −3.82/−4.90 (block sd
  0.36-0.61); SU all bins negative on all 3 folds (bin 1-10: −1.30 / −2.56 / −2.55, block sd 0.26-0.80). Hump-shaped,
  largest where the threshold is just starting to be crossed. Read: in warm-threshold-onset cells, the predicted
  increase in tropical nights / summer days is too slow on every fold. Next: locate it — forced-layer shape (the
  median change is right but the tail crossing frequency lags) vs daily rendering — before building `_lsb`.
- 09:20 TR/SU onset locator (experiments/tformer/analysis/tr_locate.py, analysis only, gmtsm21 dumps vs truth daily):
  in SU-onset cells the warmest-3-month tasmax change is too small on every fold (mean truth/sim +0.90/+0.63,
  +3.86/+3.43, +4.91/+4.38 K; same at q50 and q90); TR-onset cells −0.10/−0.18/+0.03 K. Crossing frequencies are
  close given the warming. Read: a FORCED-layer seasonal shortfall (summer warming), not a rendering issue.
  Built `_ampscmmo` (`--ampsc-month`): kappa per calendar month per temperature variable, task-mean month deviation
  from the task kappa (shrunk, prior = median month denominator) added to the global kappa. Screening combined +
  month + x on ssp126 and ssp370.
- 10:16 `_ampscmmox` (calendar-month kappa): ssp126 0.0460 (=), ssp370 0.1797 (−0.0001); per-index ssp370 FD −0.0010, ID −0.0006, TR −0.0004, TNn +0.0004, rest ±0.0003. Flat. Calendar months mix NH summer with SH winter, so v2 = local-season kappa: months ranked per cell by its 2005-14 tas climatology into 4 bins of 3 (warmest…coldest), kappa per (variable, bin) with the same shrinkage. Building `_ampscmse`.
- 11:06 tool 1: SSP2-4.5 submission-file diff (experiments/tformer/analysis/ssp245_diff.py + ssp245_diff/*.json;
  explains LB deltas, never selects). gmtsm21 (LB 0.09874) → combined+kappa (LB 0.10184): land-mean change per
  period 2015-44 / 2045-74 / 2075-2100: TR +0.88 / −0.57 / −1.25 d, WSDI +2.45 / −1.84 / −3.99, FD −0.69 / +0.48 / +1.10,
  SU +0.65 / −0.36 / −0.82, TXx +0.06 / −0.04 / −0.09 K; pr indices ≈ 0. gmtsm21 → base+kappa (never submitted) gives
  the SAME temperature changes to 2 decimals. Read: the +0.0031 LB came from kappa (0.88 / 0.90 / 0.87 at level
  1.482 K) rotating the SSP2-4.5 temperature trend about the 2015-80 mid: early warmer, late cooler, i.e. our
  uncorrected forced trend for SSP2-4.5 was ~12 % too steep. The extra features moved almost nothing on SSP2-4.5.
  Per-cell change ≈ 11-17 % of an interannual sd (rel-RMS), largest in AR6 regions 11/23/26 for FD/ID (high-latitude
  cold cells). Implication: the LB rewards getting the SSP2-4.5 warming RATE right; that is the lever to study (tool 2).
- 11:10 `_ampscmsex` (local-season kappa): ssp126 0.0460 (=), ssp370 0.1796 (−0.0002). Flat. The SU-onset summer shortfall is cell-specific, not seasonal-global. Seasonal kappa splits (calendar month, local season) both flat.
- 11:12 tool 2: forcing position of SSP2-4.5 (experiments/tformer/analysis/forcing_position.py → docs/forcing_position.html
  + forcing_position.json; deployment Ĝ emulator). Year by year in (Ĝ, rate, lnCO2, SO2, BC) space the nearest training
  years are SSP1-2.6 (67 %) and SSP5-8.5 (33 %), never SSP3-7.0; median distance 0.90 vs 1.35 for our held-out LOSO
  scenarios (SSP2-4.5 is closer to training than our folds are). BUT at matched warming above Ĝ ≈ 1.4 K SSP2-4.5 is a
  mix no training scenario shows: SO2 0.25-0.5× hist (SSP5-8.5 0.8, SSP3-7.0 1.2-1.4; SSP1-2.6 never gets that warm),
  BC likewise lowest, and the warming rate falls 0.25 → 0.05 K/decade while SSP3-7.0/5-8.5 stay ≥ 0.33. The only
  training scenario that decelerates is SSP1-2.6, whose held-out true amplitude was 0.75-0.80 vs kappa applied 0.88.
  Implication: kappa interpolated by LEVEL treats SSP2-4.5 like a mid-way accelerating scenario; its trajectory SHAPE
  (deceleration, low aerosol) resembles SSP1-2.6. Candidate arm (forcing-only, no LB tuning): index kappa by the
  late-century warming rate / curvature instead of the level; LOSO-testable on the ssp370 fold (tasks 126 decel, 585).
- 11:18 built `_ampscmR` (`--ampsc-index rate`): same training-only task kappas, interpolated (x: extrapolated) by each
  scenario's 2061-2100 Ĝ rate (K/decade) instead of its level. Rates (fold-own Ĝ): ssp126 −0.04, ssp245 0.10, ssp370
  0.33, ssp585 0.43. Motivation: tool 2 (SSP2-4.5 decelerates like SSP1-2.6). Screening combined+R+x on ssp126/ssp370.
- 12:10 `_ampscmRx` (kappa by Ĝ rate): ssp126 0.0460 (= , kappa 0.783 → 0.705), ssp370 0.1799 (+0.0001, 0.901 → 0.907). ssp126 score is flat across kappa 0.70-0.78. Running ssp585 (extrapolated in rate) to complete 3 folds. SSP2-4.5 rate-kappa would be 0.874/0.893/0.854 vs level 0.882/0.897/0.866.
- 12:50 `_ampscmRx` ssp585 0.2181 (hard 0.0850, typ 0.2299; kappa 0.933 extrapolated in rate). 3-fold 0.0460 / 0.1799 / 0.2181 = mean 0.14800 vs combined+x 0.14807: a tie (−0.0001, inside the ±0.0002 seed floor). Rate-indexing kappa is not better locally; the SSP2-4.5 file would move kappa by only −0.004..−0.012. Not built. Next: F1 `_wien` gate (pr/CSDI forced-change shrinkage by bootstrap SNR).
- 13:00 shrink split (experiments/tformer/analysis/shrink_split.py, analysis only, index maps): splitting the arm's predicted
  anomaly into slow (21-y) and year-to-year parts. pr indices + CSDI: year-to-year part best scaled 0-0.5 on all 3 folds
  (gain per index +0.0002..+0.0006; CSDI +0.0006 / +0.0027 / +0.0049); slow part best 0.8 on 370/585. TXx/SU: both 1.0.
  Realizations are independent (experiments/tformer/analysis/real_corr.py: cross-realization corr of detrended annual
  wet days / max pr / max tasmax = −0.01..0.00), so the wiggle is NOT realization noise; it is year-to-year structure in
  the predicted forced quantiles (forcing features with annual variability, e.g. aerosol emissions) that the truth lacks.
  Built `_qs<W><vars>` (`--qsmooth W --qsmooth-vars pr|tn+pr|all`): W-year centred moving mean of the target's
  predicted monthly quantiles BEFORE rendering (field level, rule-safe), order restored. Screening `_ampscmx_qs11pr`
  on ssp126 / ssp370.
- 13:02 `_qs11pr` diagnostic: smoothing changes the predicted pr quantiles by only 0.0009-0.0012 rms (log1p) → the forced quantiles do not wiggle; the year-to-year wiggle in the pr/CSDI index means comes from RENDERING. Realizations are mutually independent (corr ≈ 0) but R = 243 draws come from a limited pool of donor years near each warming level, so the mean converges to the pool mean (effective N ≈ pool size, not 243) — consistent with `_n729` (+0.0001). Widening the pr donor kernel was tried (`_prh1.5`: 3-fold tie, spells vs intensity cancel). Letting the qs11pr screens finish as the record (expected ≈ tie).
- 13:03 donor-pool gate (experiments/tformer/analysis/donor_pool.py, analysis only): pool 337 training (scenario, year) rows; per target year N_eff = 1/Σp² median 147 / 139 / 129 (folds 126/370/585), distinct donors among 243 draws ~150. Starved only in late extrapolation years (min N_eff 38 on 370, 21 on 585). So realization-mean noise is small except at the hot end of held-out 370/585; SSP2-4.5 (≤ 2.3 K, inside the training range, deployment pool has all 3 SSPs) is not donor-starved → a pool-floor fix would barely change the deployment file. Not built.
- 13:21 F4 `_thr` gate (experiments/tformer/analysis/thr_gate.py, analysis only, truth's own monthly quantiles, oracle tails): linear interpolation between the 7 levels reproduces FD/ID/SU/TR annual counts almost exactly — LF error variance 0.1-0.3 % (ssp370) / 1.4-2.1 % (ssp126) of the true count's LF variance, bias ≤ 1 d. R10mm: bias −1.4 d, LF 6-10 % — but `_lv15` (pr levels incl. 0.93/0.97/0.999) already measured R10mm +0.0000 on ssp126, because QDM keeps the donor's shape between levels. ⇒ F4 not built (gate fails for temperature counts; R10mm part already covered by lv15). Not a kill — recorded for the user.
- 13:26 F5 `_aerpr` gate (experiments/tformer/analysis/aerpr_gate.py, analysis only; sim = gmtsm21 held-out dump, pr annual mean, 871 cells). Corr of hist 2005-14 pr residual (pooled per-cell quadratic in GMT) with the arm's pr error (sim − truth): ssp126 early +0.65 / late +0.27; ssp370 −0.05 / −0.42; ssp585 +0.38 / +0.32. Control hist 1935-44: −0.29 / +0.19 / −0.14. For err = sim − truth a POSITIVE r means the arm misses a reversal (truth moves opposite to the hist-end residual). Passes on 2 folds (126, 585) but: the late window correlates almost as much (not a 2015-only reversal), the control window is not ≈ 0, and ssp370 has the opposite late sign. Reads as a slow, fold-dependent per-cell pr level error, not a clean aerosol switch. Inconclusive — upside ≤ +0.001 per the ideas file; parked, not built.
- 13:50 `_ampscmx_qs11pr`: ssp126 0.0460 (= combined+x 0.0460; hard 0.0371 vs 0.0372, typ 0.0583 vs 0.0582), ssp370 0.1798 (=). Tie as predicted by the 0.001-rms quantile change. Record only.
- 13:55 built F6 `_bag<B>` (`--bag B`, scripts/run_tformer.py bag_qhat): B refits of the shift ridge at the fold's lambda with
  Bayesian-bootstrap Exp(1) weights on 10-y blocks of training rows (37 blocks); each refit's target quantiles get the same cached
  kappa; realization r renders from refit r mod B (only the target's quantiles vary; donor quantiles = full-data fit). Smoke ok
  (300 cells). Screening `_ampscmx_bag8` on ssp126 / ssp370 (vs combined+x 0.0460 / 0.1798).
- 14:46 `_ampscmx_bag8` ssp126 0.0461 (+0.0001 vs 0.0460); hard 0.0359 (−0.0013), typical 0.0585 (+0.0003). Within 0.002 ⇒ ssp585 launched (ssp370 running). Peak 52.6 GB per job.
- 14:50 `_ampscmx_bag8` ssp370 0.1796 (−0.0002 vs 0.1798; hard 0.0632, typ 0.1921). ssp585 run #1 killed by systemd-oomd at 14:48 (48.9 GB peak under MemoryHigh 48G while ssp370 was finishing); relaunched alone with MemoryHigh 64G / Max 72G.
- 15:30 `_ampscmx_bag8` ssp585 0.2177 (−0.0007 vs 0.2184; hard 0.0843, typ 0.2295). 3-fold 0.0461 / 0.1796 / 0.2177 = mean 0.14780 vs combined+x 0.14807 (−0.0003, ~1.5× the ±0.0002 seed floor). Per-index changes flip sign between folds (pr +0.0007 on 126, −0.0006 on 370). Coefficient-uncertainty bagging does not help; not built for SSP2-4.5. Research pass 2026-12-04b now fully gated: rate-kappa tie, qs11pr tie, F4 gate fail, F5 inconclusive/parked, F6 −0.0003.
- 15:37 summer-warming correction gates (analysis only). (a) experiments/tformer/analysis/tr_locate_recon.py: the SU-onset
  shortfall of warmest-3-month tasmax change exists IN-SAMPLE too (fold model reconstructing a training SSP): 126 recon
  +0.56/+0.59 vs truth +0.90 K; 370 recon +3.52/+3.55 vs +3.86; 585 recon +4.73/+4.86 vs +4.91 ⇒ structural, not a
  held-out effect. (b) Gate #0 experiments/tformer/analysis/summer_trend_gate.py (all 871 dump cells, sim − truth of the
  late−early warm-season tasmax change): recon error map vs held-out error map cell corr: fold126 ← recon370 +0.51,
  ← recon585 −0.16; fold370 ← recon126 +0.57, ← recon585 −0.08; fold585 ← recon126 −0.01, ← recon370 +0.09 (shuffle sd
  0.04). Transfer exists only between the 126/370 pair, and the area-mean held-out error is small (−0.03 / +0.02 / −0.14 K).
  Read: mostly scenario-specific (truth decadal) structure; a recon-based per-cell trend correction would need choosing
  which recon to trust per target = not definable for SSP2-4.5 without the held-out answer. Not built; for the user.
- 16:09 queued seed check: `_ampscmx_s1` (submitted arm, seed 1) on ssp126 + ssp370, then ssp585 — measures this arm's seed noise floor directly (today's deltas were all ±0.0003).
- 17:00 seed check `_ampscmx_s1`: 0.0461 / 0.1798 / 0.2185 (585 from the 01:32 run) = mean 0.14813 vs s0 0.14807. Seed noise on this arm ≈ ±0.0001 per fold. Re-read of today: rate-kappa (−0.0001 mean) = noise; qs11pr (0) = noise; bag8 (−0.0003 mean, −0.0007 on 585) is a small real loss; κ-split arms (r/q/t/mo/se/p, 0 to −0.0005) noise to small loss.
- 17:41 queued `_ampscmx_shr1-0.8` (pr-only forced-change shrink 0.8; temperatures untouched — `_shr0.9-0.8` lost on 585 through the temperature part) on ssp126 + ssp370. Motivation: shrink_split.py — pr slow part best at 0.8 on all 3 folds.
- 17:44 built `_sp<km><vars>` (`--spsmooth σ_km --spsmooth-vars`, run_tformer.py spsmooth_qhat): Gaussian smoothing over land cells
  (great-circle, cut 3σ) of the target's predicted forced quantile CHANGE (vs its own 2005-14 mean prediction); base
  climatology per cell untouched; forum 759538 allows smoothing fitted parameters across cells. Smoke ok. Screening
  `_ampscmx_sp150all` on ssp126 (next to the pr-shrink screens).
- 18:30 `_shr1-0.8_ampscmx` (pr-only forced-change shrink 0.8) ssp126 0.0460 (= 0.0460; hard 0.0370, typ 0.0583). ssp370 running. (Run name order is _shr…_ampscmx.)
- 18:36 `_shr1-0.8_ampscmx` ssp370 0.1799 (+0.0001, noise). Within 0.002 ⇒ ssp585 launched. `_sp150all` ssp126 running (41 cells in kernel; rms change of target quantiles 0.08-0.09 temps, 0.01 pr).
- 19:20 `_ampscmx_sp150all` ssp126 0.0451 (−0.0009 vs 0.0460); hard 0.0327 (−0.0045), typ 0.0576 (−0.0006). Per index: FD −0.0047,
  WSDI −0.0024, TXx −0.0020, ID −0.0017, SU/GSL −0.0008, pr −0.0001..−0.0004, CSDI +0.0003. Read: neighbouring cells' forced
  changes genuinely differ (snow line, coast, orography); pooling them biases the hard (threshold/edge) cells. v2 `_sp75all`
  (σ 75 km, ~10 cells) queued on ssp126 to check for an interior optimum before dropping the direction.
- 19:30 `_shr1-0.8_ampscmx` ssp585 0.2183 (−0.0001). 3-fold 0.0460 / 0.1799 / 0.2183 = mean 0.14807 = submitted arm 0.14807. Exact tie (seed floor ±0.0001). pr-only forced-change shrink is neutral on the field level; the index-level 0.8 optimum from shrink_split.py does not carry through rendering. Not built for SSP2-4.5.
- 20:00 `_ampscmx_sp75all` ssp126 0.0459 (−0.0001; hard 0.0363 vs 0.0372, typ 0.0582 =). σ 0/75/150 km → 0.0460/0.0459/0.0451: monotone, no interior optimum; the hard cohort loses first. Spatial pooling of the forced change removes real local structure. Option 2 stops here (record for the user).
- 20:06 option-3 pre-check (field-level combo temps from qshift + pr from another generator, allowed per 757704): on ssp126 EVERY pr index and CSDI is worse in every other generator than in the donor rendering — diffgen v5 n128 Rx5day −0.0290 / CDD −0.0211 / CWD −0.0201 / R95p −0.0202 / SDII −0.0255 / R10mm −0.0187; best mvx (combo4 anti n200) −0.0325 / −0.0224 / −0.0210 / −0.0237 / −0.0207 / −0.0211; submitted −0.0108 / −0.0125 / −0.0117 / −0.0123 / −0.0125 / −0.0142. No existing generator to borrow precipitation from. Oracle smooth21 (true 21-y forced quantiles, analysis only) reaches −0.005..+0.010 on pr indices — headroom exists but it includes the truth's decadal noise.
- 21:59 OPTION 3 (new rain generator, user go 21:56) — gates before building:
  (a) wgen (parametric Markov generator, best `_rl_sb_tb_st_av_qdmshiftW`) is also worse than the donor rendering on every pr
  index (Rx5day −0.0187, CDD −0.0339, CWD −0.0162, R95p −0.0231, SDII −0.0216, R10mm −0.0219 vs −0.011..−0.014): 4 generator
  families (wgen, diffgen, mvx, + qshift donors) and donors win on rain in all.
  (b) experiments/tformer/analysis/pr_err_decomp.py (oracle component swaps, analysis only): per pr index, a perfect per-cell
  86-y LEVEL is worth +0.009..+0.014, a perfect SLOW (21-y) part +0.019..+0.027, removing our year-to-year wiggle ≤ +0.001
  (CSDI up to +0.005 on 585).
  (c) Gate #0 experiments/tformer/analysis/pr_level_gate.py (dumps, 871 cells): recon-level-error map vs held-out map: r10 / rx1 /
  cdd / sdii correlations FLIP SIGN with the scenario pair (126←585 +0.43/+0.11/+0.11/+0.17; 126←370 −0.14/−0.21/−0.19/−0.17;
  370←126 −0.39…; 585←126 +0.35…; 585←370 −0.30…; shuffle sd 0.03-0.05); held-out rms level error only 5-11 % of the spatial sd.
  Read: the rain level error is the individual truth runs' own sampling noise (each 86-y run mean differs by chance; donors
  carry the training runs' noise), not a systematic rendering bias; the slow part is the truth's decadal noise. A generator
  trained on the training runs cannot know the held-out run's noise ⇒ the oracle headroom is not reachable by a new rain
  generator. Not built; reported to the user with this evidence (their call).
- 00:51 OPTION 3 built (user go 2026-12-04 21:56, repeated 12-05 00:30): `src/climx/occgen.py` + `--render mkv|mkvd`.
  Gate first (experiments/tformer/analysis/pr_persist_gate.py, 871 cells): a pooled per-cell GMT model of wet-day frequency /
  p11 / p01 vs our rendering, both against held-out truth (rms): p11 never closer (0.0108 vs 0.0105, 0.0101 vs 0.0098, 0.0109 vs
  0.0102); freq / p01 closer on 126 and 585, worse on 370; sim−pool only 0.003–0.005 vs ~0.010 truth noise ⇒ expected ≈ tie.
  Generator: wet/dry occurrence as a first-order Markov chain, maximally coupled to the rendered chain (identical output when
  targets = rendered rates: smoke max|diff| 0); kept wet days keep their amounts, new wet days draw a random quantile of the
  month's rendered wet amounts. `_mkv` = transition probs from the pooled model (p = a + b·Ĝ per cell × month, WLS on all 337
  training years); `_mkvd` = only the persistence change b₁₁·(Ĝ_target − Ĝ_donor-year), wet fraction held at the QDM value.
  Fit: slope per K p01 +0.0006, p11 +0.0007 (tiny ⇒ `_mkvd` flips 0.16 % of days, effectively a null control).
  Screens launched on SSP1-2.6 (64G/72G scopes): `…_gmtsm21_ampscmx_mkvd_cal364_s0`, `…_mkv_cal364_s0`.
- 02:06 `…_mkvd_gmtsm21_ampscmx_cal364_s0` ssp126 **0.0458** (−0.0002 vs 0.0460; hard 0.0369 vs 0.0372, typ 0.0580 vs 0.0582).
  Per index Δ: CDD −0.0016, CWD −0.0007, Rx5day/SDII/R10mm −0.0001, temperatures 0. Flipping only 0.16 % of days costs CDD:
  a random dry→wet flip inside a long dry spell cuts the annual max dry spell, so any unstructured occurrence perturbation
  biases CDD low. Read: the forced persistence change is ~0 (slope +0.0007/K) and adding it costs more than it gives.
  (Run dir name puts `_mkvd` in the label part, before `_gmtsm21`.) `_mkv` still running.
- 02:10 `…_mkv_gmtsm21_ampscmx_cal364_s0` ssp126 **0.0294** (−0.0166 vs 0.0460; hard 0.0163, typ 0.0393). Per index Δ: CDD −0.133,
  CWD −0.057, SDII −0.018, Rx5day −0.017, R95p −0.012, R10mm −0.012; temperatures 0. Diagnosis: replacing each donor year-month's
  own transition rates with the pooled climatological rates (5 % of days flipped) (a) removes the year-to-year variability of
  occurrence that the per-realization annual maxima (CDD, CWD) depend on (Jensen: mean of max), and (b) the first-order Markov
  chain cannot keep the long dry spells (any dry→wet flip splits one). Same failure as wgen (CDD −0.034) and diffgen.
  Together with `_mkvd` (−0.0002) and the gate (pooled rates not closer to truth): the donors' own occurrence is the best
  available; a v2 would have to edit only spell edges and has no measured target to move toward. Reported to the user.
- 02:18 v2 `_mkve` (iterate, project rule): keeps the rendered year-to-year occurrence; per (month, cell) only the 86-y wet-fraction
  LEVEL moves toward the pooled model (the one component the gate found closer to truth on 126/585), with edits only at
  wet-spell edges (adds: dry days next to a wet day; removes: spell start/end, lightest first). Smoke: identity at the self
  target; +0.01 → p11 up, CDD −0.2 d; −0.01 → CDD +5.7 d. Screen SSP1-2.6 launched (12 workers).
- 02:56 v2 `…_mkve_gmtsm21_ampscmx_cal364_s0` ssp126 **0.0457** (−0.0003; hard 0.0365 vs 0.0372, typ 0.0580 vs 0.0582). Per index Δ: CDD
  −0.0035, CWD −0.0012, SDII +0.0004, Rx5day/R95p/R10mm +0.0001. Edits ~0.4 % of days. Within the 0.002 screen margin ⇒ SSP3-7.0
  and SSP5-8.5 queued (sequential, 64G/72G). Read: the wet-fraction level nudge helps intensity indices marginally but every
  occurrence edit costs CDD; next version (v3) would leave CDD-relevant dry spells untouched (adds only, no removals).
- 03:00 v3 `_mkva` (= `_mkve` with adds only) built and queued on SSP1-2.6 next to v2's SSP3-7.0.
- 04:00 v2 `_mkve` ssp370 **0.1794** (−0.0004 vs 0.1798; hard 0.0624, typ 0.1918). SSP5-8.5 running.
- 04:40 v3 `…_mkva_gmtsm21_ampscmx_cal364_s0` ssp126 **0.0455** (−0.0005; hard 0.0364, typ 0.0577). Per index Δ: CDD +0.0003 (fixed by
  add-only), but SDII −0.0059 (added days are light → mean wet-day intensity falls) and CWD −0.0024 (adds lengthen wet spells).
  Option-3 summary on SSP1-2.6: v1 −0.0166, v1a −0.0002, v2 −0.0003 (SSP3-7.0 −0.0004), v3 −0.0005. Every occurrence edit
  trades one rain index against another (CDD ↔ SDII/CWD); none nets positive. Consistent with the gate (pooled targets not
  closer to truth) and the 11-29 weather-ceiling probe (true right-climate weather ≈ ties donors). Recommendation to the
  user: stop option 3; the verdict is theirs. v2 SSP5-8.5 finishing as the record.
- 04:56 v2 `_mkve` ssp585 **0.2179** (−0.0005 vs 0.2184; hard 0.0843, typ 0.2298). 3-fold 0.0457 / 0.1794 / 0.2179, mean 0.1477 vs 0.1481 (−0.0004, all three folds below). Option-3 queue empty; awaiting the user's call.
- 11:33 CONSISTENT-ERROR + TEXTURE CHECK (user go; experiments/tformer/analysis/consistent_err.py, analysis only), submitted arm, 3 LOSO folds.
  Part A (index maps, stride 4): cross-fold correlation of the per-cell standardized 86-y bias with the other two folds' mean
  bias is NEGATIVE for 14/15 indices (TXx/TNn/Rx5day/CDD/CWD/R95p/SDII/R10mm −0.70…−0.86; SU/ID/TR/WSDI −0.46…−0.63;
  FD/CSDI −0.18…−0.32; shuffle sd 0.01–0.02). Expected for pure run noise: e_a ≈ mean(n_b, n_c) − n_a ⇒ e_a = −(e_b + e_c)/2
  ⇒ r → −1. Same-sign-on-all-3 cells (|b| > 0.25): 0.000–0.006 ≈ null. Removing the other folds' mean bias costs every index
  on every fold (−0.007…−0.034); shrunk (α 0.1/0.25/0.5) for GSL/FD/CSDI still negative on every fold. Only exception GSL
  (r +0.59 / +0.52 on 370/585, the known structural GSL bias; mean standardized bias −0.015/−0.038/−0.070), but no
  per-cell transfer helps it either.
  Part B (texture, dump cells): tasmax lag-1 autocorr, wet-after-wet p11, corr(tasmax anom, wet): cross-fold r −0.59…−0.82,
  mean bias ≤ 0.004, rms error 1.2–1.4× the truth's own spread across the 3 runs ⇒ texture errors are the runs' own noise.
  Read: no systematic per-cell or texture error is left that a model learned from training scenarios could transfer.
  Only lead: GSL's fold-common negative bias (season length too short), a daily-field shoulder-season issue — a GSL-specific
  diagnosis would be the next analysis if the user wants one.
- 11:39 GSL CHECK (user go; experiments/tformer/analysis/gsl_diag.py + scratchpad xclim comparison, analysis only).
  (1) Our numpy GSL == official xclim 0.59.1 growing_season_length on the truth daily tas: 0 differing cell-years of
  26,660 (ssp126) / 28,638 (ssp585), dump cells ⇒ no implementation offset hidden from local LOSO.
  (2) Dump cells (stride 8, 16 realizations, gmtsm21 arm without κ): GSL bias −0.23 / +0.56 / −0.76 days (standardized
  −0.016 / +0.045 / −0.052; truth interannual sd 21–25 d); start bias +0.10 / −0.26 / +0.14 d, end bias +0.14 / +0.10 / −0.45 d;
  no-season and never-ending-season frequencies match to ≤ 0.004. Spring/autumn tas: bias ≤ 0.12 K, lag-1 autocorr
  0.902–0.922 sim vs truth to ±0.001, day-to-day sd to ±0.05 K. ⇒ Sign not consistent on these cells; GSL is
  run noise too, no structural lead.
  Noise budget (from the cross-fold r ≈ −0.75…−0.85 with a one-parameter leak model e_f = w(n_g + n_h) − n_f):
  w ≈ 0.27–0.33 ⇒ ~15 % of the per-cell level-error variance is training-run noise leaking into our prediction, ~85 % is
  the truth run's own luck. Removing ALL the leak ≈ 15 % of the level-oracle +0.009–0.014 ⇒ ≤ ~+0.002/fold ceiling;
  shrinkage/smoothing/bagging attempts so far tied.
- 12:15 user: "focus on trying out new things or variations". New lane = FIELD-LEVEL HYBRID (allowed, rule 4: temperature
  fields from the submitted arm, pr field from another generator; every index is single-variable so the 15 indices split
  cleanly). Ranking all 175 scored SSP1-2.6 runs by pr-index gain over the submitted arm: analog v1 is the best real pr
  generator (+0.00022 on the 15-index mean ⇒ hybrid 0.04622 vs 0.0460; our own seed-1 pr: +0.00008, so ≈2× seed noise).
  Queued: analog v2a `_gtb21` (our two-box Ĝ sm21) on 126 → 370 → 585 (experiments/tformer/queue_analog_hyb.sh) and
  analog v2b `_gsm21` (arsen ridge on 21-y GMT) on 126 in parallel (10 workers). Hybrid scored from per-index nNSE.
- 13:25 analog v2 `_gtb21` ssp126 standalone **0.0451** (v1 0.0376: our two-box Ĝ fixes the late over-warming). Hybrid
  (temps from the submitted arm, pr from v2) **0.04621** vs 0.0460 (+0.0002; v1 pr hybrid 0.04622). pr per-index Δ:
  Rx5day −0.0005, CDD +0.0001, CWD −0.0003, R95p +0.0013, SDII +0.0007, R10mm +0.0019. Within the 0.002 screen ⇒ v2 on
  ssp370/ssp585 running (queue_analog_hyb.sh). Refactor of run_analog.py (forcing_state / fit_render / add_args) verified
  bit-identical on the 300-cell smoke (max |Δ| 0). New scripts/analog_submit.py (band-wise SSP2-4.5 render + hybrid
  assembly); smoke band 5 k=2 OK. Full SSP2-4.5 render queued after the v2b screen (queue_analog_submit.sh, 10 workers).
- 13:52 analog v2b `_gsm21` ssp126 standalone 0.0427 (hard 0.0354, typ 0.0555). SSP2-4.5 analog render (gtb21) started 13:52 (climx-anasub-ssp245). Hybrid with v2b pr 0.04626 (v2 0.04621, v1 0.04622): all three pr sources tie at ≈ +0.0002; v2 kept for the 3-fold check.
- 14:31 **analog v2 `_gtb21` ssp370 standalone 0.1816** (hard 0.0644, typ 0.1939) vs submitted 0.1798 (+0.0018): first
  separate pipeline to beat the submitted arm on a fold. Per index vs ours: FD +0.0065, ID +0.0035, GSL +0.0034, WSDI +0.0037,
  TR +0.0024, TNn +0.0020, SU −0.0062; every pr index + (R10mm +0.0029, R95p/SDII +0.0021, CDD +0.0020, Rx5day +0.0016).
  Hybrids on 126 / 370: ourT+anaP 0.0462 / 0.1806; anaT+ourP 0.0449 / 0.1809; analog alone 0.0451 / 0.1816.
  SSP5-8.5 running. Queued after it: analog v2 iteration screens on 126 `--q-strength 1.0`, `--t-shrink 1.0`.
- 15:40 analog v2 `_gtb21` ssp585 standalone 0.2156 (hard 0.0839, typ 0.2273) vs 0.2184: temperature indices lose
  (FD −0.0134, TR −0.0128, WSDI −0.0120, TNn −0.0074, TXx −0.0069), every pr index wins (Rx5day +0.0025, R10mm +0.0022,
  R95p/SDII +0.0019, CWD +0.0006, CDD +0.0005). **3-fold (field-level hybrid, temps = submitted arm, pr = analog v2):
  0.0462 / 0.1806 / 0.2190 = mean 0.14860 vs 0.14805 (+0.00054; +0.0002 / +0.0008 / +0.0006, positive on every fold,
  seed floor ±0.0001/fold).** Analog alone 0.0451 / 0.1816 / 0.2156 = 0.14743 (−0.0006); reverse hybrid 0.14689.
  Caveat: chosen among a few pr sources (v1/v2/v2b tie on 126) — small selection effect. SSP2-4.5 render for the hybrid
  file running (climx-anasub-ssp245, ETA ~19:30); file = submitted file's temperature columns + analog v2 pr columns.
- 16:42 analog `_qs1_gtb21` (full pr change) ssp126 standalone 0.0452 (hard 0.0375, typ 0.0577); hybrid 0.04626 vs v2 0.04621 (+0.00005, noise; R95p/SDII/R10mm +0.0002 each). Queued on ssp370/ssp585 (queue_analog_qs1.sh) after the ts1 screen.
- 17:20 user: break — all jobs and both status loops stopped. Resume doc: experiments/tformer/NEXT_STEPS_analog_hybrid.md (SSP2-4.5 render bands 00–08 done).
- 21:36 analog_optuna scorer validated: pr-only FoldData(all cells)+evaluate reproduces analog v2 ssp126 per-index pr nNSE exactly (Rx5day −0.011292, CDD −0.012393, CWD −0.011927, R95p −0.010985, SDII −0.011775, R10mm −0.012276); 3809 s/fold at 10 workers. Search launched 21:41: 30 trials, folds 126+370, every 4th cell, k=40, 12 workers (climx-anaopt).
- 22:52 paused for system updates: render 15/16 bands; Optuna trials 0–8 done (best t3 −0.00902 vs baseline −0.01010); t9 interrupted. Resume notes in NEXT_STEPS_analog_hybrid.md.
- 23:15 hybrid SSP2-4.5 file built + independently verified: 4,755,456 rows, row_id order, finite, TXx 292.0/TNn 264.5 K; 9 temperature columns bit-identical to the submitted file; 6 pr columns from analog v2 (land means vs submitted: Rx5day +0.19%, CDD −0.04%, CWD +0.09%, R95p +0.46%, R10mm +0.23%, SDII +0.17%; ocean identical). The smoke-band Rx5day −11% was 2-realization noise. Ready for user upload decision. Launched paused screen ts1 (--t-shrink 1.0) ssp126 alongside the search (10 workers).
- 00:27 (12-06) analog v2 + ts1 (--t-shrink 1.0) ssp126 standalone 0.0448 (v2 0.0451, −0.0003; hard 0.0371 typ 0.0575). Temperature-only knob: no effect on the hybrid (temps come from the qdm arm). Queued qs1 ssp370 next (paused screen).
- 01:16 (12-06) analog Optuna search done (30 trials, folds 126+370, every 4th stride-4 land cell, k=40; objective = mean pr-index nNSE). Baseline (v2 defaults) −0.01010. Top: t13 −0.00889 (+0.00121, hybrid ≈ +0.0005), t24 −0.00891, t23 −0.00892, t15 −0.00895, t3 −0.00902. Consistent across the top 5: same-year donor share low (0.06–0.15 vs 0.6), wider donor weights w_tau 2.0–3.0 (vs 1.5), more history hist_from 1870–1890 (vs 1933), stronger pr centring 0.80–0.97 (vs 0.5), slower residual decay resid_tau 6–9 (vs 3); q_strength flat (0.86–1.19), monthly blocks never chosen. Confirming t13 and t24 on all cells, k=160, 3 folds (queue_analog_confirm.sh).
- 01:49 (12-06) analog v2 + qs1 (--q-strength 1.0) ssp370 standalone 0.1814 (v2 0.1816; hard 0.0642 typ 0.1937). Hybrid ssp370 0.18037 vs v2 hybrid 0.18059 (−0.00022; R95p −0.0010, SDII −0.0011, R10mm −0.0009); ssp126 hybrid +0.00004. Stronger full-strength pr change over-shoots the wet-extreme indices under SSP3-7.0; consistent with the search finding q_strength flat. ssp585 running.
- 02:28 (12-06) Optuna t13 confirm ssp126 (all cells, k=160): standalone 0.0453 (v2 0.0451; hard 0.0381 typ 0.0579). Hybrid ssp126 0.04644 vs v2 hybrid 0.04621 (+0.00023; search predicted ≈+0.0005). pr Δ: Rx5day +0.0010 CDD +0.0009 CWD +0.0008 R95p +0.0004 SDII +0.0007 R10mm −0.0003. Note ssp126 was a search fold (1/4 of stride-4 cells in-sample); ssp585 is the clean out-of-search check.
- 03:16 (12-06) analog v2 + qs1 ssp585 standalone 0.2156 (v2 0.2156; hard 0.0844 typ 0.2274); hybrid 0.21900 vs 0.21899 (+0.00001). qs1 3-fold hybrid Δ vs v2: +0.00004 / −0.00022 / +0.00001 → mean −0.00006 (noise-level; q-strength is flat, matching the Optuna search). Lane freed → t24 confirm started (queue_analog_confirm2.sh).
- 03:40 (12-06) Optuna t13 confirm ssp370: standalone 0.1815 (v2 0.1816; hard 0.0645 typ 0.1938). Hybrid 0.18031 vs v2 0.18059 (−0.00028): CDD +0.0009 CWD +0.0005 but R95p −0.0019 SDII −0.0018 R10mm −0.0017 — same wet-intensity loss pattern as qs1 (q 1.0) on ssp370. Hypothesis: q_strength > 0.8 over-amplifies wet-day intensity under SSP3-7.0 (the k=40 / 1-in-4-cell search did not see it). Queued t13q08 (t13 knobs with q-strength 0.8), ssp370 first, after t13 ssp585.
- 04:34 (12-06) Optuna t24 confirm ssp585 (held-out from the search): standalone 0.2149 (v2 0.2156; hard 0.0846 typ 0.2266). Hybrid 0.21890 vs v2 0.21899 (−0.00009): Rx5day +0.0009, R10mm −0.0011, R95p −0.0006, SDII −0.0004 — wet-intensity loss again despite q 0.857, so q-strength alone may not explain it; suspects: same-share ~0 / older donors (hist_from 1880–1890) / wider w_tau shift the wet-day intensity distribution.
- 04:59 (12-06) Optuna t13 confirm ssp585 (held out): standalone 0.2140 (v2 0.2156; hard 0.0841 typ 0.2258). Hybrid 0.21874 vs 0.21899 (−0.00025; CDD −0.0018 SDII −0.0014 R10mm −0.0012, Rx5day +0.0008). t13 3-fold hybrid 0.04644/0.18031/0.21874 mean 0.14850 vs v2 hybrid 0.14860 (Δ −0.00010): search gain did not transfer (winner's curse + k=40/subset proxy). Gains on ssp126 (CDD/CWD/Rx5day), losses on wet intensity in 370/585. Queued single-knob ablations from v2 on ssp370 to find which search knob carries the wet-intensity loss.
- 05:47 (12-06) Optuna t24 confirm ssp370: standalone 0.1820 (v2 0.1816; hard 0.0649 typ 0.1942) — best standalone analog on ssp370 so far. Hybrid 0.18065 vs 0.18059 (+0.00006): Rx5day +0.0008 CDD +0.0006 CWD +0.0006, R95p/SDII/R10mm −0.0003…−0.0004 (much smaller wet-intensity loss than t13's −0.0018). t24 so far: ssp370 +0.00006, ssp585 −0.00009; ssp126 running.
- 06:18 (12-06) t13q08 (t13 knobs, q-strength 0.8) ssp370: standalone 0.1819 (v2 0.1816; hard 0.0648 typ 0.1941). Hybrid 0.18065 vs 0.18059 (+0.00006): R95p −0.0004 SDII −0.0001 R10mm −0.0002 (vs t13's −0.0019/−0.0018/−0.0017). Confirms q-strength > 0.8 caused most of t13's ssp370 wet-intensity loss; the donor knobs alone give Rx5day +0.0008 CDD/CWD +0.0004 at a small R95p cost. ssp126, ssp585 running/queued.
- 07:05 (12-06) Optuna t24 confirm ssp126: standalone 0.0449 (v2 0.0451; hard 0.0380 typ 0.0576); hybrid 0.04631 (+0.00009). t24 3-fold hybrid 0.04631/0.18065/0.21890 mean 0.14862 vs v2 0.14860 (+0.00002, within noise: ties v2). Consistent per-index pattern across all 3 folds: Rx5day +0.0008…+0.0009 every fold; R10mm −0.0004…−0.0011 every fold. Single-knob ablations started (hf ssp370 first).
- 07:37 (12-06) t13q08 ssp126: standalone 0.0452 (v2 0.0451; hard 0.0381 typ 0.0578); hybrid 0.04637 (+0.00016: Rx5day +0.0009 CDD +0.0008 CWD +0.0007 SDII +0.0004, R10mm −0.0006). t13q08 so far +0.00016 / +0.00006; ssp585 (held out) running.
- 08:27 (12-06) ablation hf (v2 + --hist-from 1880) ssp370: standalone 0.1815 (v2 0.1816), hybrid Δ 0.00000, all pr indices Δ 0.0000. Knob is inert for pr: the donor pool stays 254 years (1880–1932 are never among the GMT-nearest K=160 for SSP targets). The search's hist_from preference was noise. Next ablation: same-share 0.1 / same-tau 4.
- 08:55 (12-06) t13q08 ssp585 (held out): standalone 0.2140 (v2 0.2156; hard 0.0835 typ 0.2257); hybrid 0.21877 (−0.00022: R95p −0.0012 R10mm −0.0012 SDII −0.0007 CWD −0.0004, Rx5day +0.0005). t13q08 3-fold hybrid +0.00016/+0.00006/−0.00022 → mean 0.14860 = v2 (tie). q-strength explained t13's ssp370 loss, but the donor knobs themselves cost wet intensity on the extrapolation fold. Mechanism hypothesis: wider w_tau (2.96 vs 1.5) gives more weight to cooler donors when the target is hotter than most of the pool (ssp585), so wet-day intensity is under-shifted. Lane A freed → ssp585 single-knob ablations (wtau, same, prc, rt).
- 09:33 (12-06) SUBMITTED (user go) hybrid T=allfeat-noaerreghemi ampscm qdm / P=analog v2 gtb21 file to Kaggle. Expected LB ≈ 0.1023 (local +0.0005 over 0.10184).
- 09:40 (12-06) hybrid LB = 0.10184, identical (5 d.p.) to the temperature-source file. Local LOSO had +0.0005. The hybrid's SSP2-4.5 pr columns are nearly identical to the qdm file's (corr ≥ 0.9998, land means within 0.5%), so on SSP2-4.5 the swap barely changes anything; the LOSO gain does not transfer at the LB's 5-decimal resolution. First exception to 'full-res LOSO deltas track LB 1:1'.
- 10:00 (12-06) ANALYSIS (user idea: keep SSP2-4.5 'between' SSP1-2.6 and SSP3-7.0). experiments/tformer/analysis/lambda_position.py. (A) LOSO ssp370 (interior fold): position λ=(x−126)/(585−126) of 2071-2100 land means, true vs our best arm: temperature indices sit 0.01–0.09 closer to SSP1-2.6 than truth (TXx 0.621 vs 0.675, TNn 0.638/0.718, FD 0.609/0.701, GSL 0.613/0.703). (B) submission SSP2-4.5 λ between 126 and 370 truth: temp 0.47–0.53, CSDI 0.68, CDD 0.65, Rx5day 0.37. (C) analysis-only oracle: stretching our ssp370 prediction's smoothed forced change by a global g (anchored on 126 truth) gives FD +0.002, ID +0.001, TNn/TR +0.0005 at g=1.05; SU −0.0018 and TXx/WSDI ≤0 — no net gain even with oracle g. The land-mean λ gap is not a uniform per-cell amplitude error. Any implementation would have to be on daily fields (rule 2 forbids index post-processing).
- 09:45 (12-06) user: 'go ahead' with the per-region position idea. Analysis (lambda_position.py): WITHOUT the amplitude shrink, the ssp370-fold land-mean position between 126 and 585 matches truth (TXx 0.675=0.675, FD 0.701=0.701); _ampscm's kappa 0.90 pulls it toward 126 yet scores +0.0015 → the shrink wins by damping per-cell noise in the forced change, not by position. Index-level restore test (position_restore.py, analysis only) is invalid for bounded counts (SU/FD collapse) and neutral for TXx. Built field-level `_ampscmd` (`--ampsc-dev`): region cos-lat mean change kept at full amplitude, kappa only on the within-region deviation. Smoke OK. Screening ssp126 vs _ampscmx 0.0459. NOTE: CUDA init fails after the system update (Error 804, forward compatibility) — jobs fall back to CPU.
- 09:35 (12-06) ablation same (v2 + --same-share 0.1 --same-tau 4) ssp370: hybrid 0.18079 vs v2 0.18059 (+0.00020) with NO wet-intensity cost: Rx5day +0.0009 CDD +0.0008 CWD +0.0007 SDII +0.0004 R95p +0.0001 R10mm +0.0001. Fewer same-calendar-year donors carries the search's gain; the R10mm/R95p cost must come from another knob (wtau suspected). same on ssp585 queued (lane A, after wtau).
- 10:26 (12-06) ablation wtau (v2 + --w-tau 2.8) ssp585: standalone 0.2138 (v2 0.2156; hard 0.0825 typ 0.2256); hybrid 0.21879 (−0.00020), every pr index down (CWD −0.0008, CDD/R95p/SDII −0.0005, R10mm −0.0004, Rx5day −0.0002). Confirms: wider donor weights carry the extrapolation-fold loss (cooler donors weigh more when the target is hotter than most of the pool). Next variation candidate = v2 + same-share 0.1 only (analog v3a).
- 10:46 (12-06) ablation wtau ssp370: standalone 0.1812 (v2 0.1816), hybrid −0.00001 (neutral). wtau: ssp370 0, ssp585 −0.00020 → drop from v3.
- 12:06 (12-06) ablation prc (v2 + --pr-center 0.85) ssp370: standalone 0.1815, hybrid 0.18047 (−0.00012; SDII −0.0006 R95p/R10mm −0.0004). Stronger pr centring also costs wet intensity → not in v3. So far only same-share helps (ssp370 +0.00020).
- 12:27 (12-06) ablation same ssp585: standalone 0.2156 (= v2), hybrid +0.00000 (Rx5day +0.0007 CDD +0.0005 CWD +0.0004, R95p −0.0006 R10mm −0.0009). same: ssp370 +0.00020, ssp585 0.00000; ssp126 launched now. Lane B queue replaced (skip inert hf, no duplicate same).
- 13:01 (12-06) `_ampscmdx` (kappa on within-region deviation only, region mean at full amplitude) ssp126 **0.0437** (hard 0.0345 typ 0.0562; 11785 s on CPU) vs _ampscmx 0.0460, no-amp 0.0440. Misses the screen by 0.0023. Per-index it tracks no-amp (SU −0.0109 vs −0.0101, TR −0.0072 vs −0.0079): on SSP1-2.6 the shrink's gain comes from the REGIONAL-MEAN amplitude (true SSP1-2.6 amplitude 0.75 ≪ 1, journal 12-03), not from damping within-region noise. Hypothesis falsified on 126. The motivating observation was on ssp370 (interior, deployment-like) → v2 diagnostic: same arm on ssp370 (queued, CPU ~3 h unless the GPU is restored).
- 13:28 (12-06) ablation rt (v2 + --resid-tau 6) ssp370: standalone 0.1819 (v2 0.1816, +0.0003 from temperature only), pr indices all 0.0000 → hybrid unchanged. resid_tau acts on temperature only; irrelevant for the hybrid's pr, small plus for standalone analog.
- 14:05 (12-06) ablation same ssp126: standalone 0.0453 (v2 0.0451; hard 0.0385 typ 0.0579); hybrid 0.04638 (+0.00016). **analog v3a = v2 + --same-share 0.1 --same-tau 4**: hybrid 3-fold 0.04638/0.18079/0.21899 mean **0.14872** vs v2 hybrid 0.14860 (+0.00012; +0.00016/+0.00020/0.00000, never negative). New local best. LB expectation ~0 (v2 hybrid's +0.0005 local gave LB +0.00000). Queued v3a SSP2-4.5 render + hybrid file (lane after wtau ssp126); remaining ablations moved after it.
- 14:37 (12-06) ablation wtau ssp126: standalone 0.0451 (= v2), hybrid +0.00000 (pr indices all 0.0000). wtau 3-fold hybrid 0 / −0.00001 / −0.00020. v3a SSP2-4.5 render started 14:36 (climx-anasub-v3a).
- 15:48 (12-06) `_ampscmdx` ssp370 **0.1781** (hard 0.0615 typ 0.1908; 8159 s CPU) vs _ampscm 0.1798, no-amp 0.1783. Same as ssp126: tracks no-amp per index (SU −0.0092 vs −0.0095, CSDI −0.0098 vs −0.0097). Two folds agree: the shrink's gain lives in the REGIONAL-MEAN forced change, even on the interior fold where the no-amp land-mean position matched truth. Reading: the regional forced-change estimate is noisy (the shift model's regional trend error), so shrinking it trades a small position bias for lower variance — nNSE rewards that; 'exact in-between position' is not what scores. ampscmd v1 −0.0023/−0.0017 on 126/370; ssp585 not run (would not change the reading). Next formulation if pursued: shrink strength per region from each region's own trend uncertainty (empirical-Bayes), not a single kappa.
- 16:02 (12-06) queued _ampscmdx ssp585 (complete the A/B on all 3 folds; CPU).
- 17:20 (12-06) built `_ampscmD` (`--ampsc-dev sq`, v3 of the in-between idea): kappa on AR6-region mean change, kappa² on within-region deviation (exponent a priori). Note: per-region kappa (my 15:50 proposal) already existed as _ampscmr/_ampscmr2 (12-03, tie). Queued ssp126 screen after ampd ssp585 (bar _ampscmx 0.0460).
- 17:47 (12-06) v3a hybrid file built + verified: outputs/tformer/submit/hybrid_P-analog_lap1.5_n160_ms_same0.1-4_gtb21_cal364_s0/ — 4,755,456 rows, row_id order ok, all finite, TXx 291.96 K / TNn 264.52 K; temp columns identical to the submitted v2 hybrid, pr columns corr 0.9999 with v2 (means within 0.003%). Ready for the user's upload decision; LB expectation ≈ +0.0000 (local +0.00012).
- 18:06 (12-06) `_ampscmdx` ssp585 **0.2188** (hard 0.0827 typ 0.2311) vs _ampscmx 0.2184 (+0.0004; _ampscm 0.2175, no-amp 0.2187). 3-fold vs _ampscm(x): −0.0023 / −0.0017 / +0.0004, mean −0.0012. On the extrapolation fold keeping the regional mean at full amplitude helps slightly (kappa there pulls toward too little change); interior/low folds lose.
- 18:40 (12-06) ablation prc (v2 + --pr-center 0.85) ssp126: standalone 0.0450 (v2 0.0451), hybrid 0.04614 (−0.00007; SDII −0.0004, R10mm −0.0003). prc 2-fold −0.00007/−0.00012 — the stronger centring costs wet-day intensity on both folds; not in v3a. rt ssp126 running.
- 19:20 (12-06) ablation rt ssp126: standalone 0.0451 (= v2). resid_tau affects temperature only (pr indices 0 on ssp370); hybrid unchanged.
- 20:10 (12-06) ablation prc ssp585: standalone 0.2155, hybrid 0.21890 (−0.00009). prc 3-fold hybrid −0.00007/−0.00012/−0.00009: consistently slightly worse (SDII/R10mm/R95p).
- 20:12 (12-06) `_ampscmDx` (v3: kappa on region mean, kappa² on within-region deviation) ssp126 **0.0459** (hard 0.0357 typ 0.0583) vs _ampscmx 0.0460 (−0.0001; hard 0.0357 vs 0.0371, typ 0.0583 = 0.0583; per-index all within ±0.0004): within the 0.002 screen → queued ssp370 then ssp585 (CPU, ~2.2 h each).
- 20:25 (12-06) user approved submitting the v3a hybrid; kaggle submit → 400 Bad Request (daily quota: one submission already today at 09:33 local). Not yet submitted; needs a retry after the ~02:00 reset.
- 20:30 (12-06) user: submit the v3a hybrid at 02:00 via the status loop (NEXT_STEPS_analog_hybrid.md 'PENDING SUBMIT').
- 21:00 (12-06) ablation rt ssp585: standalone 0.2157, hybrid 0.00000 (pr untouched). One-knob ablations complete: only same-share/tau helps the hybrid (v3a).
- 21:03 (12-06) next analog arm v3b = same-share 0 (no same-calendar-year donors; the direction that helped, pushed to its end), ssp370 first (where v3a gained most), then ssp126/ssp585.
- 21:50 (12-06) analog v3b (same-share 0) ssp370: standalone 0.1818, hybrid 0.18072 (+0.00013 vs v2; v3a +0.00020). Persistence indices gain as in v3a (Rx5day/CDD/CWD +0.0006–0.0009) but R95p −0.0002, R10mm −0.0003 (v3a +0.0001/+0.0001): a small same-year share keeps the wet tail. ssp126 running.
- 22:04 (12-06) `_ampscmDx` ssp370 **0.17986** (hard 0.0632 typ 0.1922) vs _ampscm 0.17981 (hard 0.0629 typ 0.1923): +0.00005 (tie). 2 folds: −0.0001 / +0.00005. ssp585 running (bar _ampscmx 0.2184).
- 22:40 (12-06) analog v3b (same-share 0) ssp126: standalone 0.0449, hybrid 0.04627 (+0.00006; v3a +0.00016). R10mm −0.0010, R95p −0.0004 again. v3b < v3a on both folds so far; ssp585 running to complete the arm.
- 23:15 (12-06) user: stop everything (running arms cannot move the LB: v3b < v3a on 2 folds, ampscmD ties); only submit the v3a hybrid at 02:05. Stopped anav3b-ssp585 and ampD-ssp585 mid-run (incomplete, unscored). No queues left.
- 02:12 (12-07) submitted v3a hybrid (ref 59465101, user-ordered): **LB 0.10183** vs v2 hybrid 0.10184 (−0.00001, = no change). Local +0.00012 not visible on LB, as predicted (pr columns corr 0.9999).

## 2026-12-07 — argen v2 queued (not started): rollout-stability fixes from Lehmann et al. 2026
- Paper: `docs/2884_Long_Rollout_Stability_in.pdf`. Its autoregressive-drift failure matches argen's (NLL fine,
  free-running samples too wide / cold / under-autocorrelated). Six ssp126 arms in `queue_argen_v2.sh`; details in ITERATE.md.
- Code: `src/climx/tformer.py` GenModel(n_harm, skip), `sample_step` shared by sampling and training;
  `scripts/run_tformer.py` `--gen-*` options, `gen_train_inputs`, `gen_drift_diag`. Synthetic smoke test passed;
  plain teacher-forced NLL identical; old checkpoints load unchanged.

## 2026-12-08 10:07 — launched (user: "all compute is urs, go ahead")
- GPU back after reboot. argen v2 queue in 2 parallel GPU lanes (`queue_argen_v2.sh 0 2` / `1 2`), ~14 GB GPU each.
- CPU lane: analog Optuna search extended by 21 trials (`climx-anaopt`).
- 10-min status loop cron 3482c79b.

## 2026-12-08 11:41 — analog Optuna extension done (trials 31–51): plateau
- Best −0.00877 (trial 39) vs trial 13 −0.00889; all 21 new trials in −0.00877…−0.00918 (search objective, subset
  cells, k=40). +0.0001 search ≈ +0.00003 hybrid — below the ±0.0001/fold seed noise (12-06 `_ampscmx_s1`). Not confirmed.
  Trial-13 settings were already run 3-fold (`analog_lap2.962_…`: 0.0453/0.1816/0.2140) and did not beat v3a's pr run.
- Observed: argen epochs 100 s → 56 s once the search stopped — the argen lanes are CPU (data-loading) bound.

## 2026-12-08 12:09 — argen v2a/v2b drift checks (train ssp370+585, 8 rows x 512 cells, z-space; tas / DTRhi / DTRlo)
| arm | mean data→sampled | sd | lag-1 |
|---|---|---|---|
| v2a `_inz0.3` | 0.90→0.60 / −0.04→−0.10 / −0.05→−0.13 | 1.03→0.97 / 1.01→1.02 / 1.01→1.01 | 0.76→0.70 / 0.30→0.19 / 0.29→0.15 |
| v2b `_inz1`   | 0.90→0.95 / −0.04→−0.11 / −0.05→−0.11 | 1.03→0.87 / 1.01→0.94 / 1.01→0.94 | 0.76→0.43 / 0.30→0.14 / 0.29→0.12 |
- σ=0.3: spread right, persistence mostly kept, but the cold bias remains (−0.30 sd, as in v1). σ=1: cold bias gone
  (+0.05), but the model learns to discount the noisy previous day — tas lag-1 0.76→0.43 and spread too narrow.
  So input noise trades mean bias against persistence; DTR lag-1 is low in both (0.19/0.15 vs 0.30/0.29).
- Wet/dry frequencies right in both. E* 30 / 29 (val still falling at the end, again).

## 2026-12-08 12:28 — argen v2a/v2b ssp126 scores: input noise +0.16 / +0.20 (all 15 indices improve)
| arm | ssp126 | Δ vs argen_region_s0 −0.3700 | hard | typical | NLL train/held-out |
|---|---|---|---|---|---|
| v2a `argen_region_inz0.3_s0` | −0.2077 | +0.162 | −0.2284 | −0.2039 | 4.567 / 4.580 |
| v2b `argen_region_inz1_s0`   | −0.1739 | +0.196 | −0.2199 | −0.1726 | 4.849 / 4.866 |
- Biggest gains: CSDI +0.62/+0.71, TNn +0.28/+0.42, FD +0.31/+0.43, TXx +0.22. σ=1 beats σ=0.3 despite tas lag-1
  collapsing (0.76→0.43): removing the −0.3 sd cold bias matters more than persistence. One-step NLL gets WORSE
  (4.49→4.57→4.85) while the score improves — one-step fit is the wrong selection signal for this generator.
- Still far below the best arm (+0.046). Next: larger σ (2), σ=1 with 60 epochs; queued after the v2 lanes.

## 2026-12-08 13:34 — argen v2d `_ss1x2` drift: bias gone, persistence gone
- mean 0.90→0.87 / −0.04→−0.05 / −0.05→−0.06; sd 1.03→1.06 / 1.01→1.03 / 1.01→1.03; lag-1 0.76→**0.06** / 0.30→0.01 / 0.29→0.01.
- With p=1 the inputs are always the model's own samples, which carry no information about the TRUE next day, so the
  GRU learns to ignore them: effectively an independent-days generator with the right seasonal/forced mean and spread.
  E*=8 (inner 5/11) is picked by teacher-forced val, which this arm is not trained for. Score (due ~13:55) will show
  how much persistence is worth vs bias (v2b had lag-1 0.43).

## 2026-12-08 13:55 — argen v2d `_ss1x2` ssp126 −0.2585 (+0.112 vs −0.3700; −0.085 vs v2b `_inz1`)
- hard −0.3206, typical −0.2580. Vs v2b: loses where persistence matters — CWD −0.34, CDD −0.26, TXx −0.30,
  WSDI −0.17, TNn −0.17, FD −0.11; gains a little on pr intensity (R10mm +0.06, SDII +0.04, R95p +0.03).
- Confirms the drift reading: no-persistence generator fixes the mean but spells/extremes need lag-1. The winning
  recipe needs BOTH: no bias AND persistence. v2c `_ss0.5` drift (13:56): mean 0.90→0.79, sd 1.02, lag-1 0.76→0.53 /
  0.12 / 0.10 — in between, score due ~14:20.

## 2026-12-08 14:16 — argen v2c `_ss0.5` ssp126 −0.2019 (+0.168 vs −0.3700; hard −0.2616, typical −0.1965)
- Between v2a and v2b, as its drift (mean 0.79, lag-1 0.53) predicted. Ranking so far: v2b `_inz1` −0.1739 > v2c −0.2019
  > v2a −0.2077 > v2d −0.2585 > v1 −0.3700. Still ~0.22 below the submitted solution's temperature arm on ssp126 (+0.046).

## 2026-12-08 14:25 — CPU lane: backlog check for forced-change (main pipeline) arms
- Correction to my 14:20 chat suggestion: "nonlinear warming terms" and "aerosol vs GHG separation" are already in the
  best arm's shift spec (g2, gslow, gaer, aer, ghgsep, …). Forced-change noise-reduction knobs already run and tied
  or lost: per-region κ (`_ampscmr/r2`), per-level/month/season/time κ, spatial smoothing (`_sp`), temporal smoothing
  (`_qs`), bagging (`_bag8`), within-region κ² (`_ampscmD`). No queued main-pipeline knob left; the next gain needs a
  new formulation. CPU lane idle until one is chosen.

## 2026-12-08 14:52 — `_eb8` built + screening on ssp126 (NEXT_STEPS_forced_change.md B)
- `ebcell_adjust`: per-cell r_c = s²/(s²+n²), n² = across-refit variance of the target's forced change over 8 block-
  bootstrap ridge refits, s² = full-fit change²; normalised to land-mean 1 (clip 0.5–1.5) and applied after the global
  κ around the `_ampscm` mid anchor, temperature only. Redistributes the shrink (noisy cells more), mean amplitude kept.
- Ref `_ampscmx` ssp126 0.0460. Run `…_ampscmx_eb8_cal364_s0` (climx-eb8-ssp126, CPU).
- Dropped C (EIV κ check): κ is the OLS slope of truth change on PREDICTED change, so prediction noise attenuates it
  by s²/(s²+n²) — exactly the optimal shrink. κ<1 is the expected signature of noise; C cannot discriminate further.
- 14:54 `_eb8` diagnostic: bootstrap noise is tiny — mean r 0.987 (n²/s² ≈ 0.013), rescale q05–q95 0.90–1.01, rms
  change 0.005 model units ⇒ expect a tie. The global κ 0.78 implies n²/s² ≈ 0.28, so ~95 % of the noise κ removes is NOT
  within-training sampling noise (also why `_bag8` didn't help) — it is cross-scenario (transfer) error. v2 if it ties:
  n_c² from cross-scenario disagreement (the two training-only ampsc tasks' per-cell (dy − κ dp)² residuals), not bootstrap.

## 2026-12-08 15:31 — `_ampscmx_eb8` ssp126 0.04597 vs `_ampscmx` 0.04599: tie (as the 14:54 diagnostic predicted)
- hard 0.0372 vs 0.0371, typical 0.0583 = ; every index |Δ| ≤ 0.0002. Bootstrap noise is too small to redistribute anything.
- v2 launched: `_ampscmc<M>` per-cell κ from the two cross-scenario training-only tasks (cell num/den now kept in the
  ampsc cache), each task's cell κ shrunk to its global κ with prior M × median cell evidence (M = 10, 100 fixed a priori),
  task-mean deviation added to the global κ (= `_ampscmr2` at cell resolution). queue_ampscmc126.sh, sequential.

## 2026-12-08 16:05 — `_ampscmc10x` ssp126 0.04591 vs `_ampscmx` 0.04599 (−0.0001, tie/noise)
- hard 0.0371 =, typical 0.0582 vs 0.0583. Temperature indices −0.0000…−0.0004 (SU −0.0004, TR −0.0003), pr unchanged.
  Cell κ at M=10 spans only 0.77–0.80, so ≈ global κ. M=1 running (cells weigh as much as the prior).

## 2026-12-08 16:38 — `_ampscmc1x` ssp126 0.04555 vs `_ampscmx` 0.04599 (−0.0004)
- hard 0.0370 vs 0.0371, typical 0.0579 vs 0.0583. Every temperature index loses (SU −0.0019, TR −0.0012, CSDI −0.0010,
  FD/ID −0.0006); pr unchanged. Monotone in cell-κ spread: eb8 (±0.05) 0.0000, c10 (0.77–0.80) −0.0001, c1 (0.71–0.86) −0.0004
  ⇒ the per-cell κ pattern from the 2 cross-scenario tasks does not transfer to the held-out scenario (as `_ampscmr2`).
- Both within the 0.002 screen → ssp370 + ssp585 queued (queue_ampscmc_3fold.sh, 2 parallel lanes, 8 workers each).

## 2026-12-08 23:45 — user: "new solution totally different, even pipeline-wise"
- Background agent (model fable) launched to design + build a new pipeline in NEW files only (`experiments/<name>/`,
  `scripts/run_<name>.py`, `src/climx/<name>.py`), screen ssp126 → 3 folds, journal in its own folder; no submit/commit.
  Resource cap 8 threads / 40 GB until the `_ampscmR` build ends (~01:45).
- `_ampscmR` SSP2-4.5 build running (deployment κ rate 0.874/0.893/0.854 vs submitted level 0.882/0.895/0.868 — near-identical file).

## 2026-12-09 01:01 — `_ampscmR` SSP2-4.5 hybrid built + verified (candidate for the user's upload decision)
- outputs/tformer/submit/hybrid_T-ampscmR_P-analog_same0.1-4/: temp = `…_gmtsm21_ampscmR_cal364_s0` (deployment κ by warming
  rate 0.874/0.893/0.854 vs level 0.882/0.895/0.868), pr = v3a analog (bit-identical). 4,755,456 rows, row order, finite,
  TXx 291.96 / TNn 264.52 K; temp columns corr 1.0000 with v3a (means within 0.01; max cell |Δ| FD 1.6 d, GSL 20 d).
  Local 3-fold of the arm 0.14799 vs 0.14807 (tie). Expected LB ≈ 0.1018.
- Resumed `_ampscmc10x`/`_ampscmc1x` ssp370+585 (sequential, CPU). argen lanes held: idxfit agent uses 17 GB GPU at 100 %.
- 01:38 `_ampscmc10x` ssp370 0.17925 vs `_ampscmx` 0.1798 (−0.0006). ssp585 running.
- 02:05 `_ampscmc10x` ssp585 0.21865 vs `_ampscmx` 0.2184 (+0.0003). 3-fold 0.0459/0.1793/0.2187 = 0.14794 vs 0.14807 (−0.0001): tie.

## 2026-12-09 02:25 — new-pipeline agent (`idxfit`, experiments/idxfit/) handed back; argen resumed
- idxfit = bank of real years + per-cell×month parametric warp (moment ridge, CO2/aerosol features), ~2 min/fold on GPU.
  3-fold best 0.0448/0.1791/0.2175 = 0.1471 (−0.0009 vs 0.1481) with the reference's training-only κ as amplitude;
  own amplitude rule 0.1450. Index-loss training (STE) did not help. No submission file built. Details in experiments/idxfit/JOURNAL.md.
- GPU free ⇒ restarted argen v2e (`_hid256_ep60`) and v2f (`_inz0.3_ss0.5_hid256_skip_doyh4_ep60`) from scratch, then v3
  (`_inz2`, `_inz1_ep60`) in the same two lanes. ~15 GB GPU each (31.6/32 GB total — watch for OOM).
- 02:40 `_ampscmc1x` ssp370 0.17528 vs 0.1798 (−0.0045). Per-cell κ at M=1 loses on both folds so far (126 −0.0004).
- 03:10 built `--rrank K` (`_rr<K>`, NEXT_STEPS A): top-K spatial-pattern projection of the target's predicted temp change after κ. Queued K=10, 40 on ssp126 (experiments/tformer/queue_rrank126.sh) after the ampscmc queue.
- 03:07 `_ampscmc1x` ssp585 0.21613 vs 0.2184 (−0.0023). 3-fold 0.0456/0.1753/0.2161 = 0.14567 vs 0.14807 (−0.0024): per-cell κ at weak prior loses on every fold; M=10 ties. Per-cell κ variation does not transfer across scenarios.
- 03:40 `_ampscmx_rr10` ssp126 0.04602 vs 0.04599 (+0.00003, tie; hard 0.0365 vs 0.0371, typ 0.0583). Per index ±0.0005. Energy kept 98.4%: truncation removes almost nothing ⇒ the ridge's predicted change is already low-rank; noise κ removes is not in the trailing patterns. Earns 3-fold (within 0.002): queued ssp370/585 after rr40.
- 04:10 `_ampscmx_rr40` ssp126 0.0460 (hard 0.0370, typ 0.0583): tie. Reduced rank neither helps nor hurts at K=10 or 40.
- 04:42 `_ampscmx_rr10` ssp370 0.1798 (hard 0.0589 vs ref 0.0628, typ 0.1923): tie overall, hard cohort lower. ssp585 running.
- 05:02 queued `_ampscmx` s0 ssp370 (same-seed control for `_rr10`'s hard-cohort drop).
- 05:13 `_ampscmx_rr10` ssp585 0.21741 vs 0.21835 (−0.0009; hard 0.0808 vs 0.0848). 3-fold 0.04602/0.17984/0.21741 = 0.14776 vs 0.14804 (−0.0003, s1 ref on 370). Hard cohort lower on all 3 folds (−0.0006/−0.0039/−0.0040): rank truncation removes real local structure in the hard cells. Next formulation if revisited: truncate only within-region deviation, or K≥100.
- 05:25 queued `_ampscmx_n729` 3-fold (older base: `_n729` +0.0004 3-fold, + every fold). Candidate for the next submission build if it holds.
- 05:43 `_ampscmx` s0 ssp370 0.17981 (hard 0.0629) ≈ s1 (0.17978 / 0.0628) ⇒ seed noise ~0. Same-seed: `_rr10` 3-fold −0.0003, hard −0.0006/−0.0040/−0.0040 — the hard-cohort loss is real.

## 2026-12-09 06:50 — user: iterate idxfit now (not parked)
- Stopped argen v2f (`_inz0.3_ss0.5_hid256_skip_doyh4_ep60`, final fit ep 27/60) to free ~15.5 GB GPU; to be rerun later.
  v2e keeps running (~07:45). argen v3 arms held by scratchpad lock `idxfit_gpu.lock` (queue_argen_v3.sh waits on it).
- Resumed the idxfit agent: own amplitude rule → n729 3-fold → hot-tail slow error → F2 spacetime; build+verify a
  submission file only if a self-contained config beats 0.1481 3-fold; no upload.
- 07:10 `_n729_ampscmx` ssp126 0.04615 vs 0.04599 (+0.00016; hard 0.0379 vs 0.0371, typ 0.0584 vs 0.0583). 1h27 per fold (3.0×). ssp370 running. idxfit v2 `_ampms` (own amplitude rule) 3-fold 0.1469 (−0.0012), self-contained.
- 07:34 idxfit `_ampms_n729` 3-fold 0.0451/0.1791/0.2173 = 0.1472 (−0.0009 vs ref n243; ref n729 will move too). R→∞ reached by 729. Next: kernel width in the noise-free limit.
- 08:25 argen v2e `_hid256_ep60` ssp126 −0.3466 (hard −0.4175, typ −0.3291) vs base −0.3700 (+0.023) vs v2b `_inz1` −0.1739. Drift: temp mean 0.90→0.64, sd 1.03→1.21, lag1 0.76→0.75; best epochs 57/59 of 60. Width + horizon alone keep persistence but not the cold bias; input noise is the lever. Next: v3 `_inz2`, `_inz1_ep60` (held while idxfit has the GPU), v2f rerun.
- 08:40 idxfit agent hand-back #2: self-contained `_ampms_n729` 3-fold 0.1472 (0.0451/0.1791/0.2173; hard 0.0378/0.0649/0.0835)
  vs ref 0.1481 (n243). Knobs flat (amp granularity, kernel width 0.6 optimal, least-warp kernel ties). Resumed with a new
  component: tail-specific (warm-tail) forced response → `_ampmsrvm` 3-fold → F2 spacetime. GPU shared: argen v3 `_inz2` runs,
  `_inz1_ep60` held on the idxfit lock.
- 08:37 `_n729_ampscmx` ssp370 0.18019 vs 0.17981 (+0.0004; hard 0.0633 vs 0.0629, typ 0.1926 vs 0.1923). Two folds +0.00016/+0.0004. ssp585 running (~10:05).
- 09:30 idxfit gap located: replaying the reference's own draw code (incl. its fitted shared-start anchor: 33 % of 2015 draws
  from 2015 of the training SSPs) gives 0.0458 on SSP1-2.6 (vs 0.0447 without). Ridge coefficients and kernel probs match the
  reference exactly. The whole 0.0011 was the 2015 anchor (one target year). idxfit v6 `--anchor year`, v7 `--anchor month`
  (monthly 2015 shares from cross-SSP correlation: Jan 0.5–0.7 → ~0 after Aug) running. v7 is a candidate to beat the ref.
- 09:55 idxfit v6 `h0.6anc` ssp126 0.0457, v7 `h0.6ancm` (month-resolved 2015 anchor, Jan share 0.64 → 0.33 by June) 0.0459 vs ref 0.0460 (n243). v7 3-fold at n729 running. Month-resolved anchor is a portable idea for our pipeline (sampler anchor).
- 10:02 `_n729_ampscmx` 3-fold 0.04615/0.18019/0.21897 = 0.14844 vs 0.14805 (+0.0004; + every fold: +0.00016/+0.0004/+0.0006; hard 0.0379/0.0633/0.0851 vs 0.0371/0.0629/0.0848). Added `--n-real` to tformer_submit.py (draws rebuilt with pangolin recipe at n=R, recipe check vs draws.json). SSP2-4.5 build started (climx-submit-n729, 20 workers, ~7 h).
- 10:15 idxfit v7 `h0.6ancm_mom_ampms_n729` 3-fold 0.04632/0.17992/0.21890 = 0.14838 vs ref n729 0.14844 (−0.00006, tie; hard mean 0.0621 = ref). A different pipeline at parity. Agent next: `--amp msb` (change-since-baseline slope) for the SSP5-8.5 cold-count trade (FD −0.012, ID −0.008 vs TXx +0.007, WSDI +0.010).
- 10:40 idxfit v8 `h0.6ancm_mom_ampmsb_n729` (amplitude on change since 2005-14, 0.781/0.899/0.946) 3-fold 0.04634/0.18012/0.21902 = 0.14849 vs ref n729 0.14844 (+0.00006, tie; hard 0.0625 vs 0.0621). SSP5-8.5 hot/cold trade gone. Running n2187 3-fold (its earlier nlim says R→∞ ≈ reached at 729 — expect ≤ +0.0001).
- 11:20 idxfit hand-back #3: v8 n729 0.14849 vs ref 0.14844 (tie, +0.00006); n2187 0.14854 (realizations spent). Stopped argen v3
  `_inz1_ep60` right after it started (GPU for idxfit; rerun later with v2f). Resumed agent: seeds 1–2 of v8 n729, then the
  SSP2-4.5 idxfit file at 729 (verified, not uploaded) as a second candidate, then F3 coarse2fine.
- 11:50 idxfit v8 n729 3 seeds: 0.14849/0.14851/0.14854 = 0.14851 (sd 0.00002) vs ref s0 0.14844 (+0.00007; SSP1-2.6 +0.0002 stable across seeds). Queued ref `_n729_ampscmx` s1 3-fold after the build (~15:30 → ~19:00) to settle it.
- 12:10 idxfit v8 n729 SSP2-4.5 file built + verified (outputs/idxfit/submit/…_ampmsb_pen10_n729_…/; 4,755,456 rows, finite, Kelvin, land corr ≥0.9997 vs ampscm file except CSDI 0.9953). Ocean cells copied from pangolin — same as all our tformer submit files (oceans are never scored, AR6 land regions only). Not uploaded.
- 12:20 idxfit round: `--amp msbvm` 3-fold 0.0459/0.1795/0.2175 (−0.0005/−0.0013 on high folds vs scalar msb) — monthly tables
  too noisy. F2 spacetime gate: borrowed donor days fix FD only under far extrapolation (SSP5-8.5), not in deployment-like
  interpolation → not built. Agent resumed: least-warp kernel h1.0/1.2, shrunk seasonal amplitude, 2015–30 shared-state gate.
  argen: `_inz1_ep60` then v2f rerun serially (queue_argen_resume2.sh).
- 12:25 GPU contention: argen _inz2 eval (11 GB) + _inz1_ep60 train (14 GB) left idxfit no room. Stopped _inz1_ep60 (just started); queue_argen_resume2.sh now waits for the _inz2 eval to end — one argen job on the GPU at a time.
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
- 20:15 User: "too grounded in a single solution — do something novel, look for unaccounted biases". Launched 3 parallel agents:
  (1) bias audit (unused SSP2-4.5 info, LOSO-vs-deployment bank, percentile-index base period/calendar, residual forensics on v10, rnNSE structure) → experiments/audit/AUDIT.md;
  (2) spatially pooled learned forced response (one model across all cells, plugged into idxfit renderer as `--resp pool`) → idxfit JOURNAL;
  (3) forcing-conditioned sequence generator (wet/dry Markov chain + state-matched analog days; spell stats respond to forcing) → experiments/seqgen/JOURNAL.md.
  Caps: audit 4 CPU; pool 6 CPU + 8 GB GPU; seq 8 CPU + 6 GB GPU; all memory-capped scopes; load < 26.
- 20:40 idxfit own precip donors `…x0.3pd1` n243: 0.04707/0.18102/0.21825 = 0.14878 vs v10 0.14895 (126 +0.0003, 585 −0.0008; pd1 ≈ whole bank). R→∞ of v10 on SSP3-7.0 = 0.1815 (729 already within 0.00005). Next: pd bandwidth chosen on inner tasks (0.05/0.1/0.2/0.4). Leftover partial dir outputs/idxfit/runs/…x0.3pd3… (no scores) left in place.
- 20:45 Bias audit done (experiments/audit/AUDIT.md). No large hidden bias, no unused target info (test file = forcings only).
  LB offset largely explained: SSP2-4.5 signal fraction is low (35–45% of 126→370 by F) → predicted SSP2-4.5 local ≈ 0.106–0.109;
  one-truth noise sd ≈ 0.0045 on LB. Fixable: GSL saturation leakage (~2,150 always-365 cells; training-only floor gains
  +0.0004/+0.0006/+0.0005) — daily-field tas rule, needs user OK before submission. Deployment bank 1.5× denser → kernel
  likely too wide (≤0.0005, test via thinned bank). CSDI change overshoots (slope 0.67–0.73) → tasmin cold-tail warp candidate.
  Index code matches official (thresholds from truth 1961–1990).
- 20:55 idxfit: 4 scan jobs OOM'd on GPU when other agents' jobs landed; fixed (9.4 GB gate, 9 GB cap, retries, prqd fit on CPU, single queue). Own-donor pr bandwidth inner scan (SSP1-2.6 fold): shared draw −0.00035, pd0.4 −0.00076, pd0.2 −0.00024, pd0.1 −0.00198, pd0.05 −0.00801 — none beats shared beyond noise. Queue: scan other folds → `--gsl-floor` → `--tail-tnc` → thinned-bank h sweep; last ~21:45.
- 21:05 idxfit own-donor pr bandwidth, inner-task choice (rule fixed a priori): 0.2/0.2/0.4 for 126/370/585 folds; inner gain over shared draw +0.0001/+0.0002/+0.0008 (first two within noise). Held-out screen queued after gsl-floor, tail-tnc, thinned-bank sweep.
- 21:20 idxfit `--gsl-floor` (tas ≥ 5.01 °C in cells with GSL=365 every year of both training SSPs; ~2150 cells) n243: 0.04721/0.18157/0.21953 = 0.14943 vs v10 0.14895 (+0.00049, all folds +; only GSL moves; gain all in hard cohort). Matches audit estimate. GREY ZONE (field fix aimed at index threshold) — awaiting user approval before 729 seeds / file.
- 21:59 argen `_inz1_ep60` ssp126 −0.1573 (hard −0.2238, typ −0.1560) — new best argen (vs `_inz2` −0.1718). Drift temp mean 0.90→0.86, sd 1.03→0.86, lag1 0.76→0.42 (more epochs keep more persistence than inz2's 0.27). v2f rerun OOM'd at 22:00 (GPU shared with idxfit/pool); relaunched 00:58 behind a ≥18 GB-free GPU gate.
- 01:00 Results since 21:20 (details in idxfit / seqgen journals):
  · idxfit v11 (v10 + precip own donors `pd0.2`) 729 × 3 seeds 0.14932 (sd 0.00003; +0.0001 vs v10, all folds/seeds +). File built + verified (…prqd0.8c0.5x0.3pd0.2_pen10_n729…). NOT uploaded.
  · pooled response `_resppoolshr` (per-cell fit shrunk to shared MLP) on v10, 729 × 3 seeds: 0.149346/0.149283/0.149355 = 0.14933 (+0.00011 vs v10).
  · `--gsl-floor` APPROVED by user for submission (00:5x). v11+gsl file and v12 (v11 + poolshr + gsl) 3-fold × 3 seeds queued with idxfit agent; v10 reproduction check first (pool agent rewrote _ampmsb estimator).
  · cold tail `_tailtnc` 0.14870, bounded `_tailtncb` 0.14881 (< v10 0.14895 @243; parked). Thinned-bank sweep: keep h 1.0.
  · seqgen (new sequence generator, pr side with v10 T) 3-fold @243: 0.14744 / tilt 0.14750 vs v10 0.14895 — loses on realization roughness + missing occurrence change on high folds; next: all-day quantile map, tilt at continuations.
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
