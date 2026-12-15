# NEXT_STEPS — forced-change estimate (main pipeline), 2026-12-08

Why: the last real gain (κ ≈ 0.8 shrink, `_ampscm`) is variance reduction of a noisy forced-change estimate.
Every *knob* on that estimate is now exhausted (journal 2026-12-08 14:25: per-region/level/month/season/time κ,
spatial `_sp`, temporal `_qs`, `_bag8`, `_ampscmD` — all ties or small losses). These are *formulation* changes.
Reference: `_ampscm` temperature arm 0.0460 / 0.1798 / 0.2175 (seed noise ±0.0001/fold). Screen on ssp126 first.

All three act on the forced monthly quantiles BEFORE rendering (field level; rules 1–4 safe; one emulator).

## A. Reduced-rank shift regression (spatial-pattern truncation)
- Fit the ridge as now, then project the predicted forced change ΔQ(t, cell, month, level) onto its top-k spatial
  patterns (SVD of the training-task predicted changes, cos-lat weighted), k from inner tasks (k ∈ 3…30).
- Mechanism: noise in the per-cell coefficients is spatially white-ish; the forced signal is low-rank (a few
  patterns scaled by GHG/aerosol forcing). Truncation removes noise *non-locally*, unlike `_sp` (Gaussian blur,
  which also blurs real sharp contrasts: coasts, mountains, aerosol hotspots).
- Cost: ~half a day to build; screen ~1 h CPU per fold. Falsifier: inner-task reconstruction error vs k flat ⇒ no gain.

## B. Per-cell empirical-Bayes shrink (signal-to-noise κ_c, no LOSO tuning)
- κ_c = s_c² / (s_c² + n_c²): s_c = cell's predicted forced change, n_c² = its across-inner-task disagreement
  (the 2 training-only tasks already computed in `ampsc_fit`). Shrinks noisy cells hard, clean cells not at all.
- Different from `_ampscmr2` (κ per AR6 region shrunk to global — tied): that uses one κ per region; this uses each
  cell's own noise, which is where tropical-ocean-adjacent / high-variability cells differ.
- Cost: ~2 h to build (stats already in `ampsc_fit`, need per-cell num/den kept). Risk: 2 tasks ⇒ noisy n_c; may need
  pooling n_c over neighbours.

## C. Errors-in-variables check of the κ amplitude (analysis first)
- From `_ampdg` notes: is κ ≈ 0.75 on held-out 126 a real under-response or the regression-dilution artefact of fitting
  against a noisy 21-y smoothed truth? Deming / total-least-squares κ with per-cell noise from inner residuals.
- If κ_EIV ≈ 1 → the shrink is a noise artefact and A/B are the right fix; if κ_EIV ≈ 0.8 → the response amplitude
  itself is off and the next model term is forcing-type-specific amplitude (aerosol share of ΔF).
- Cost: ~1 h, analysis only, no submission impact by itself.

Order I'd run: C (cheap, decides between A/B and an amplitude model) → B → A. User picks.

## 2026-12-08 14:52 status
- C dropped: κ = OLS slope of truth change on predicted change; noise in the prediction attenuates it by s²/(s²+n²),
  which IS the optimal shrink — κ<1 is expected from noise alone, so C cannot discriminate.
- A on reflection is close to ridge + `_sp` (noise sits in the big features' coefficient maps too; rank truncation
  mainly drops weak features the ridge already shrinks). Kept as an idea, low priority.
- B built as `--ampsc-eb B` (`_eb<B>`), screening on ssp126 vs `_ampscmx` 0.0460.

## 2026-12-09 14:30 — ports from idxfit (experiments/idxfit/JOURNAL.md) into the pangolin_qdm pipeline
- D. Monthly 2015 shared-start anchor: replace the annual anchor share (0.33) by a per-month share 2ρ_m/(1+ρ_m)
  (Jan ≈ 0.64 → annual share by June) — idxfit +0.0002 on SSP1-2.6 (v7 vs v6). Needs month-level donor swap in the
  QDM render for 2015 (anchored realizations take Jan–May 2015 from a same-year training-SSP donor).
- E. Least-warp donor kernel: weight donor years by the warp needed across all forcing features (idxfit `--kernel warp`,
  h 1.0) instead of GMT only — idxfit +0.0002 on the 3-fold mean (v9 vs v8), gains on interpolation folds.
- Both run on the CPU lane after the `_n729` seed-1 control (~19:00).
