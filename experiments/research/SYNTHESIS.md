# Feature-engineering research — synthesis (2026-12-02 ~10:10)

Sources (one pass each, literature + code reading, nothing run): forcing_features.md, weather_features.md,
chemistry_physics.md, emulator_sota.md. Plus one data check run here (0 °C pinning, JOURNAL.md ~10:00).

## Framing that decides where features can pay
- Four training runs with near-collinear global forcings → new GLOBAL features help only where scenarios differ
  (Asian aerosol timing, SSP3-7.0 CH4, warming rate, NH/SH SO2 asymmetry). Per-cell features and shape constraints
  have far more room.
- Per-day-distribution indices (FD, SU, ID, TR, R10mm, R95p, ~SDII) move only through marginals / corrections; dynamics
  features cannot help them and can break them. Timing indices (TXx, TNn, WSDI, CSDI, GSL, CDD, CWD, Rx5day) are where
  conditioning features pay.
- Literature agrees with our oracle results: with < ~6 runs per scenario, pattern scaling beats deep nets
  (Lütjens et al. 2024); headroom is the per-cell pattern, not GMT.
- Gate #0 for slowly varying series: control = shift in time ≥ 20–30 y or swap between scenarios (plain shuffle is
  invalid); for spatial features permute cells within latitude bands. For conditioning features: (a) one-step residual
  vs feature on truth, (b) same conditional statistic sim vs truth.

## Ranked plan
| # | idea | sources | feeds | indices | first test | status |
|---|---|---|---|---|---|---|
| 1 | 0 °C-anchored correction: keep the melting-snow pile-up at 0 °C (frequency anchor on P(tasmax<0), P(tasmin<0), or damp shifts near 0 °C) | chem #1, weather #2 | mvx `_bc` v3, also qshift marginals | ID, FD, GSL, TNn | DONE: truth pile-up stays at +0.25 °C after 5.45 K warming | build next |
| 2 | Port the `_bc` per-cell daily correction to the qshift/gmtsm21 pipeline | sota #3 | qshift | temperature indices, Rx5day, CWD | recon-error map → held-out error map, shuffled control | gate |
| 3 | Wet-state-conditioned temperature (WGEN): wet days cooler / smaller DTR | weather #1 | mvx tas/up/dn mean | SU, ID, TR, TXx, WSDI | E[up|wet]−E[up|dry] sim vs truth | gate |
| 4 | Fast vs slow warming as separate per-cell predictors (already computed inside GmtEmulator) | forcing #1 | qshift, mvx marginals, tformer | TXx, TNn, SU, TR, FD/ID, GSL | residual on (slow−fast) part | gate, near-free |
| 5 | Error split: pattern vs timing (Wells 2023) | sota #1 | analysis | — | CPU minutes | run; decides whether impulse-response per cell enters top 5 |
| 6 | Clausius–Clapeyron tail scaling of wet-day pr quantiles with local ΔT + fast pr term (F_ghg, BC) | chem #3, forcing #2 | qshift pr, mvx pr marginal | Rx5day, R95p, SDII, R10mm, CDD, CWD | residual on candidate | gate |
| 7 | Transported, saturating, sunlight-weighted aerosol burden; regional totals (E/S Asia, EU+NA, rest); NH/SH asymmetry | chem #2/#4, forcing #3/#5 | qshift, tformer | TXx, SU, TR, WSDI, tropical pr | residual on candidate (full-grid emissions, incl. ocean) | gate |
| 8 | Reduced-rank (signal-to-noise) truncation of qshift coefficient maps | sota #2 | qshift | all | SHIFT_DIAG k = 5…100 vs shuffle | gate |
| 9 | Snowpack degree-day state; antecedent-precip (soil-moisture) index | weather #4/#5 | mvx conditioning | ID/FD; TXx/SU/WSDI | (a)+(b) tests | later |
| 10 | Refit CH4/N2O relative weights in F_ghg on ClimX | forcing #4, chem | GmtEmulator | small | — | rule hygiene, see below |

Analysis-only passes worth doing: SSP2-4.5 vs fold-training adversarial validation / PSI on forcing features;
per-region × per-index gain map (rnNSE weights regions equally); reachable-ceiling estimate (oracle minus the held-out
run's own multidecadal noise); read (not run) the organizers' GNN/FFNN input design and the UQ-track notebook.

## Rule note
`ghg_forcing` (emulate.py, tformer_data.py) hard-codes Myhre-1998 coefficients 5.35 / 0.036 / 0.12. GmtEmulator
fits the overall scale and the fast/slow filters of that series on ClimX (ridge), so only the RELATIVE weights of
CO2 vs CH4 vs N2O come from the literature. Grey, mild; refitting them as separate terms (ridge) removes it. User's
call whether to refit / ask organizers.
Kaggle: no new main-track public notebook since 11-25, no new forum topic since 11-16; deadline 2026-12-15.
