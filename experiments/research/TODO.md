# ClimX-2026 — TODO from the 2026-12-13 research sweep (see RESEARCH.md)

Ranking is expected gain × evidence weight ÷ cost (M/A = 1, L = 0.3, C = 0.2).
Noise floors: seed sd on the 3-fold mean ≈ 0.00003; one-truth LB sd ≈ 0.0045.
Pick knobs on rendered inner tasks or by LOO over folds, never on the held-out fold.
Tick items with the arm name and result; never delete them.

## Now (CPU, unblocked)
- [x] **Q-01 — size the LB gap (analysis only, never submitted).** DONE 12-13: index smoothing (edges kept) ≤ +0.0005, poly1 −0.003…−0.006 → banned index tricks do NOT explain the gap; scorer is AR6 land only. Next: H2 (truth predictability) / H4 (bracket) / unknown mechanism. Script q01_gap.py, results q01_gap_edges.json.
  - Score v13's LOSO index maps after (i) temporal smoothing (5/11/21-y) and (ii) per-cell index-on-Ĝ regression.
  - why: the LB top (0.117–0.125) sits far above our measured headroom. If the banned index-space tricks give ≥ +0.015 locally, the top is likely outside the rules and our ceiling estimate stands; if not, we are missing a legal mechanism.
  - cost: 0.5 h CPU.
  - gate/success: this is the gate.
- [x] **N-01 — mixture partners (A-01).** DONE 12-13: best pr-only seqgen ancv10fr +0.000099 (3/3; fixed-budget +0.000073); all-field/T-only 0; see MIXSCAN.md.
  - Extend `experiments/research/mixscan.py` to every saved LOSO pipeline at n≥243: seqgen variants, analog v3a, pangolin/ampscm, wgen/diffgen where all 3 folds exist. Test pr-only, T-only and all-field mixtures, with the share chosen by LOO over folds.
  - why: measured +0.000087 with seqgen-P. Value comes from decorrelation.
  - cost: 1 h CPU.
  - success: > +0.0002 on the 3-fold mean, ≥ 2/3 folds positive.
- [x] **N-02 — forced-response leak, shared Gate #0 (B-01, B-06).** DONE 2026-12-13 (experiments/idxfit/JOURNAL.md): `_gnu` raw passes Gate #0 3/3; `_gnus21x` 1/3 (≈ lfeofs1, r −0.95); `_rbw1` 1/3 (126 prefers MORE hist). Held-out @729 s0 `_gnu3` Δ vs v13 −0.000002 / −0.000002 / −0.00014 (mean −0.000049); `_gnu0.3` 126 −0.00010. Parked.
  - Add a run-GMT-minus-Ĝ nuisance column, set to 0 at prediction (`--scen-nu`, raw and 21-y smoothed). Add run-balanced fit weights.
  - Gate: regress v13's held-out per-cell bias map on the field change each variant induces; controls are the nuisance shifted ≥ 30 y and the nuisance taken from another run.
  - success: slope positive and above both controls on ≥ 2/3 folds → rendered inner scan → held-out.
  - cost: 1 d code + CPU.
- [x] **N-03 — psl dynamical adjustment (C-31).** DONE 2026-12-13: psl present in the training NetCDFs; R² of the forced-fit residual on 3 seasonal psl PCs 0.14 annual / 0.11 low-pass vs 0.008 / 0.009 block-shuffled, but Gate #0 `_dynadj1/3/5` 0/3 (helps only the 370 fold; dMSE 126 −0.10…−0.30%, 585 −0.38…−0.56%). Not rendered.
  - Gate: R² of v13's forced-fit residual (training runs) on psl EOF/patterns vs a block-shuffled control, then Gate #0 against v13's held-out error map.
  - cost: 0.5 d.
  - success: R² clearly above the control, and a Gate #0 slope > 0 on ≥ 2/3 folds.
- [ ] **N-04 — wet-day frequency in v13's pr warp (C-02, C-03; C-04 later).**
  - Gate: rerun the pr oracle split into frequency-only and intensity-only.
  - success: frequency-only share ≥ +0.0004 per fold → build `_prfq` (convert dry days by sub-threshold amount, deepest-dry last, per A-16).
  - cost: 1 d.
- [x] **N-05 — pr-only realization count (A-03).** DONE 12-13: b_pr≈0.100; pr 729→2187 +0.000037, ∞ +0.000055.
  - Fit score = a − b/R on pr-6 alone (n243/729/2187 dumps). If b_pr is large, render pr at a higher N.
  - cost: 1 h CPU analysis.

- [x] **G-01 — Green's-function forced-response engine** (`src/climx/greens.py`, `scripts/grf_gate.py`, outputs `outputs/grf/`). DONE 12-13, gate FAILED (0/3 folds for v1–v3b), not rendered.
  - Per cell × month: Σ_agents Σ_τ a·EF(F_agent, τ), agents from the ClimX forcings only (CO2 / non-CO2 incl. halocarbons as Myhre ERF, global SO2/BC/OM, SO2-map EOFs fitted on training rows); τ, agents, ridge and regional pooling chosen on the two inner tasks.
  - Gate (tas monthly RMSE vs held-out 21-y smoothed truth, 126/370/585): v13 0.4211/0.4221/0.4875; v1 0.5282/0.4295/0.5187; v3b (GRF on GMT → per-cell loadings) 0.4476/0.4227/0.5124; Ghat-only control 0.4293/0.4321/0.4834; in-sample floor ≈ 0.35–0.40.
  - Why: agent and slow-τ weights are not identified from hist + 2 SSPs, so SSP1-2.6 is overshot by +0.3 to +0.5 K; per-agent patterns add per-cell variance.
  - v4 (Ghat → GRF GMT inside v13's feature ridge) wins 370/585 but loses 126 at every amp → candidate `_grfg` arm, user call (capped by the perfect-GMT oracle +0.0039).
  - `_grfg` rendered 12-13 (729 s0, `--ghat-grf`): 0.04658 / 0.18164 / 0.22203 = 0.15009 vs v13 0.14996 (+0.00013 3f), but −0.00091 / −0.00056 on the two LB-proxy folds; the gain is SSP5-8.5 only (+0.00185). Not a submission candidate; iterate the SSP1-2.6 over-warm.
  - `_grfgA` (amp from v13's rule on the original Ghat): −0.00048 / −0.00071 / +0.00189 (3f +0.00023, LB proxy −0.00060); amp = half of the 126 loss, the rest is the GRF GMT itself (GHG/halocarbon part; SO2 not the cause).
- [x] **G-02 — donor-year IV leak, Gate #0** (`experiments/research/donor_iv_gate.py`). DONE 12-13: no harmful leak — the kernel-weighted donor residual carries signal (slope 0.61 / 0.35 / 1.01 vs controls ≈0); dropping it hurts 2/3. Mean-level wider kernel helped 126/370 in analysis → `_mhauto` (`--mean-h auto`): −0.00010 / +0.00028 / −0.00050 (3f −0.00011, LB proxy +0.00009), after fixing a PRQD-overwrite bug. Next: gate H2 by nearest-donor distance → `_mhgauto` (`--mean-hg auto`, 12-13): inner picked d0=∞ on 585, so 585 = `_mhauto` (−0.00050), below the 585 gate, and 126/370 were not rendered. The fold-585 inner tasks gain from the wider mean in the *extrapolating* years. A d_min gate is not supported by training-only evidence.

## Next
- [ ] B-02 mode regressors (Niño3.4 lags, IPO, AMV per run); build only if N-02 shows signal.
- [ ] B-07 day-of-year spline response (fewer coefficients than 12 month tables).
- [ ] C-38 pooled GPD tail beyond q0.995 for pr. Gate: top-day / q0.995 change in sim vs truth.
- [ ] C-11 threshold-anchored levels restricted to tail-threshold cells (F4 rerun on those cells only).
- [ ] A-02 per-cell kernel width fitted on training (inner tasks).

## Blocked (user decision)
- [ ] **U-1:** update the CLAUDE.md grey-zone paragraph to ruling 757704 (constant-share mixture allowed). Ask before submitting any mixture file.
- [ ] **U-2:** B-05, averaging forced-response coefficient tables from several estimators inside one emulator. It averages parameters, not index maps, but needs the user's rule check.
- [x] **U-3:** A-05, download public elevation (ETOPO/GMTED, allowed per 766102) as a cell descriptor. Done 2026-12-13: ETOPO 2022 60" in data/external/elevation (PROVENANCE.md); Gate #0 not passed (cell-mean loss 0/3, resppool residual 0/3, in-fold oracle ≤ +0.0008/fold at control level, 1/3); `_elev` arm not built. See experiments/idxfit/JOURNAL.md.

## Parked (low evidence or ≈0 here; also listed in NEXT_STEPS_combined.md)
B-04 REML run effects · B-03 anchor regression · B-08 exceedance tails · A-04 same-year share beyond 2017 ·
A-07 exponential kernel tilt (idxfit `t<N>` exists) · A-15 tail-width extrapolation · C-09 dOTC · C-23/STITCHES rate kernel · C-26 stratified donor allocation (≤ +0.00003)
