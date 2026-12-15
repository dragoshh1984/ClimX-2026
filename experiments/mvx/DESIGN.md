# mvx — multi-view stochastic weather generator with a moving cloud (design agreed 2026-11-30)

Explainer: `docs/mvx_explainer.html` (updated with every arm). Journal: this folder's `JOURNAL.md`; screens via
`scripts/climx_screen.sh` (SSP1-2.6 first, within 0.002 of best 0.0439 → SSP3-7.0 + SSP5-8.5).

## Layers
1. **Latent scores.** Per cell, per variable (tas, DTR half-ranges up = tasmax−tas, dn = tas−tasmin, pr), each day →
   standard-normal score z = Φ⁻¹(rank in the cell's own forced distribution of that year/month). pr: dry days get a
   score below Φ⁻¹(1 − wet prob) (censored latent Gaussian; dry ranks drawn uniformly in the dry part).
2. **Experts** (separate models, each forecasts tomorrow's score as a Gaussian N(μ_e, σ_e²)), fitted per cell with
   shrinkage to the AR6 region mean:
   - `pd` past days: AR on lags 1…k (k = 3 default)
   - `sd` same calendar day 1…N years ago (N = 3)
   - `sm` same month mean in earlier years (1…3)
   - `rm` running means of the cell's past scores over 2, 4, 10 years
   - `sl` strided lags: same day 2, 4, 10 years ago
   - `cl` cloud (hybrid arm only): yesterday's full-map score field advected by (u, v), scaled by growth g
3. **Pooling** per AR6 region × season, weights fitted by held-out log-likelihood on TRAINING years:
   - `llp` log-linear pool (product of experts; Gaussian → precision-weighted mean, pooled precision)
   - `lin` linear pool (mixture; draw one expert per day with the weights)
4. **Cloud** on the full stride-4 grid (192 × 72, ocean included): z_{t+1}(x) = g(x)·z_t(x − u(x)Δt) + σ(x)·ε_t,
   ε spatially smooth. (u, v) from optical flow between consecutive daily score maps, g and σ per cell, all
   averaged over a time-pooling window (knob: rolling ±d-day windows, seasons, seasons per region, multi-month).
5. **Forced marginals** (knob): `qsh` = qshift forced monthly quantiles (best pipeline's ridge on Ĝ sm21 + aerosol),
   `dst` = distemu per-day distributions. Score → value by inverse CDF; level, spread, tails, wet fraction live here.
6. **Indices** with the official code per realization, then unweighted mean (cal364).

## Defaults
- Initial state: each realization starts from a real 2005–2014 historical score sequence (long-memory experts need
  a past). 100 realizations for screens, raised for winners.
- Dynamics stationary (`stat`) first; then `gdyn`: key coefficients linear in Ĝ.
- Fit on the fold's training rows only (hist + two training SSPs); held-out data only for scoring.

## Staging (one factor at a time)
| step | arm | change vs previous best |
|---|---|---|
| 0 | `mvx_reg_llp_qsh_stat` | base: per-region experts pd+sd+sm+rm+sl, log-linear pool, qshift marginals |
| 1 | `mvx_cld_…` | cloud only (full grid, ocean) |
| 2 | `mvx_hyb_…` | hybrid: cloud as an extra expert |
| 3 | `…_lin_…` | linear pool |
| 4 | `…_dst_…` | distemu marginals |
| 5 | `…_gdyn` | Ĝ-dependent dynamics |
| 6 | `…_fw<d>/_fs/_fsr/_fm<n>` | flow time-pooling windows |
| 7 | `…_rmonly / _slonly` | slice-expert ablation |

Legality: one generator, combination on daily distributions only; no index-map blending or per-index choice.
Score cannot see cross-cell dependence (per-cell indices → realization mean → region rnNSE); the cloud must earn its
place through better per-cell persistence and tails.
