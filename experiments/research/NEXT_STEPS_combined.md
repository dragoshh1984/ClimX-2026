# Combined solution on top of gmtsm21 — user request 2026-12-02 ~10:30

Build, after the per-feature gates, combined arms on the gmtsm21 qshift config (best: 0.0439 / 0.1776 / 0.2184, LB 0.09874):
1. `<base>_allfeat_s0`: ALL research codes together — forcing gfs, fpr, aerreg, aerb, hemi, ghgsep; chemistry ods, ccn,
   easo2, hfc, so2c, twg, ombc, ch4 (experiments/research/{forcing_features,chemistry_features}.md). Ridge shrinks
   collinear codes; drop only exactly redundant ones, with a note.
2. `<base>_gatedfeat_s0`: only the codes that passed their gate.
3. If the `_bc` transfer gate passes on qshift: gatedfeat + per-cell daily correction.
All on 3 folds (SSP1-2.6, SSP3-7.0, SSP5-8.5). Owner: qshift feature agent; main session checks and reports.
mvx side (separate emulator, cannot be merged into gmtsm21's index maps — rule 3): best mvx + `_bc` + `_bcz` + `_wt` +
`--qspec` with the passing codes, as one mvx arm, once each piece has its paired result.

## User instruction 10:31 — redo the triage on gmtsm21 itself
Do not carry mvx conclusions over: gmtsm21 builds days from shifted real donor weather, so its error structure differs.
Re-run every gate on gmtsm21's own held-out daily fields: wet-state temperature, soil-moisture proxy, 0 °C pinning +
freezing-share transfer, per-cell daily offset transfer (`_bc`), warming dependence of the offset, plus the forcing and
chemistry code gates. Any gate with a gap → a gmtsm21 daily-field arm, included in the combined arms. mvx-side
verdicts (e.g. "API not needed") apply to mvx only.

## Parked 2026-12-13 (research sweep, see RESEARCH.md / TODO.md)
B-04 REML run effects · B-03 anchor regression · B-08 exceedance tails · A-04 same-year share beyond 2017 · A-07 kernel tilt ·
A-15 tail-width extrapolation · C-09 dOTC · STITCHES rate kernel · C-26 stratified donor allocation.
