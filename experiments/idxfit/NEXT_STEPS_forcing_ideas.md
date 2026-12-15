# 20 more forcing-dependence ideas (2026-12-10 01:30, user request "push it hard")

Every item acts on the DAILY FIELDS (or on the donor draw) and is learned from the training SSPs only.
Status: probed = see `PROBES_forcing.md` (2026-12-10); P = probe queued (analysis agent, CPU), B = being built elsewhere, — = not started.
Probe = detection on training SSPs vs a block-shuffle null + Gate #0 (does it explain v11's held-out residual?).

| # | Idea | Mechanism / what it changes | Indices it targets | Status |
|---|---|---|---|---|
| 1 | Saturation leaks beyond GSL | Same leak the audit found for GSL, checked for FD=0 / ID=0 (tropics), SU=365, TR=365, CDD/CWD caps: cells where the index never moves in training but predictions leak | FD ID SU TR CDD CWD | probed: +0.00002/fold beyond GSL (SU/TR=365 side only); fold into `_gslfloor` (`PROBES_forcing.md`) |
| 2 | Diurnal range vs aerosol | DTR (tasmax−tasmin) forced change: GHG shrinks it, aerosol removal widens it — fit DTR separately from the mean | TXx TNn SU TR ID | probed: detected; v11 under-predicts DTR widening 0.02–0.06 K; ceiling ≤ +0.0003 (370/585) (`PROBES_forcing.md`) |
| 3 | Seasonal-cycle timing | Earlier spring / later autumn with warming: a day-of-year shift of the seasonal cycle, not only a monthly mean shift | GSL FD ID | probed: in v11 (monthly warp reproduces phase); beyond-monthly not detectable (`PROBES_forcing.md`) |
| 4 | Wet/dry-conditional temperature | Dry days warm more than wet days; warp tasmax conditional on the day's precipitation state | SU TXx WSDI | probed: top idea-specific signal, extrapolation gap only (585 ceiling +0.0003) (`PROBES_forcing.md`) |
| 5 | Local Clausius–Clapeyron precip scaling | Precip quantile change ∝ local warming of the cell (≈7 %/K, heavier tail more) instead of global features | Rx5day R95p SDII | probed: equivalent to global `prqd`; ≈0 (`PROBES_forcing.md`) |
| 6 | Interannual variance of monthly means | Year-to-year spread of monthly means changes with forcing (distinct from within-month sd) | TXx TNn FD WSDI | probed: not detectable; ≤ +0.0001 (`PROBES_forcing.md`) |
| 7 | Year-specific forcing wiggles | Solar cycle / unsmoothed GHG–aerosol year-to-year forcing anomalies (killed by the 21-y smoothing) | all temp | probed: not detectable (no solar/volcanic in data); ≈0 (`PROBES_forcing.md`) |
| 8 | Rate of change of forcing | dĜ/dt feature: transient (ocean uptake) vs quasi-equilibrium response at equal Ĝ | all temp | probed: not detected; in v11 via `gslow`; 585-only hint (`PROBES_forcing.md`) |
| 9 | Monsoon–aerosol | Regional aerosol suppresses monsoon wet-day frequency/intensity (S/E Asia, W Africa) | CDD CWD R10mm SDII | probed: SAS/SEA intensity detected, does not explain v11 residual; ≈0 (`PROBES_forcing.md`) |
| 10 | ENSO-like variance change | Variance of the dominant tropical Pacific/regional mode vs forcing → donor-year selection by mode state distribution | regional extremes | probed: variance change not consistent across scenarios; ≈0 (`PROBES_forcing.md`) |
| 11 | Threshold-proximity nonlinearity | Warming response that depends on how close the cell is to 0 °C / 25 °C / 20 °C thresholds (snow/soil feedback), i.e. local-temperature × Ĝ interaction | FD ID SU TR | probed: not detected; v11 Ĝ² per cell-month covers it; ≈0 (`PROBES_forcing.md`) |
| 12 | Separate CH4 / N2O / CO2 efficacy | Different fast responses per GHG (the `ghgsep` features exist in the reference family, not in idxfit) | all | probed: N2O formally detected (collinear); +0.00013 above generic on 126 only (`PROBES_forcing.md`) |
| 13 | Hemispheric aerosol asymmetry | NH−SH aerosol contrast feature (shifts ITCZ / NH land temperature) | tropical pr, NH temp | probed: not detected; ≈0 (`PROBES_forcing.md`) |
| 14 | TXx / TNn timing shift | Day of year of the annual extreme moves with forcing; warp within-season position of extremes | TXx TNn | probed: detected (+0.2/+0.9 d/K) but already in v11; ≈0 (`PROBES_forcing.md`) |
| 15 | Precip seasonality shift | Wet-season onset/length vs forcing (day-of-year warp of the pr climatology) | CDD CWD R10mm | probed: detected (+0.3 d/K), nothing beyond monthly; ≤ +0.00004 (`PROBES_forcing.md`) |
| 16 | Multi-day storm clustering | Rx5day depends on clustering of wet days; forced change in wet-spell amount clustering | Rx5day CWD | B (seqgen; not re-probed, see `PROBES_forcing.md`) |
| 17 | Per-feature smoothing windows | Choose each forcing feature's smoothing window (now 21 y for all) on inner tasks — aerosol responds fast, GHG slow | all | probed: inner gain 0–0.03 %; v11 windows already optimal (`PROBES_forcing.md`) |
| 18 | Snow-season memory | Lagged (previous-season) local temperature feature for spring FD/ID/GSL | FD ID GSL | probed: cross-year memory real but not forecastable; ≈0 for the mean (`PROBES_forcing.md`) |
| 19 | Donor-bank era weighting | Down-weight early-historical donor years whose internal variability regime differs (e.g. pre-1950 aerosol) | all | probed: no regime difference; pre-1950 donors cost ≤ 0.0002; keep bank1950 (`PROBES_forcing.md`) |
| 20 | Forcing-dependent tasmax–tasmin–pr copula | Joint dependence (corr of hot and dry, warm nights and wet) changes with forcing; reweight donor days by joint state | SU TR WSDI CDD | probed: detected (ρ weakens 0.01–0.02/K) but carried by donors; ≈0 (`PROBES_forcing.md`) |

Already being built (not in the 20): temperature quantile-delta shape (`--t-warp qd`), forcing-dependent persistence (AR filter),
forcing-dependent spatial anomaly modes, pooled precipitation quantile lines, pooled nonlinear response, seqgen v2.
