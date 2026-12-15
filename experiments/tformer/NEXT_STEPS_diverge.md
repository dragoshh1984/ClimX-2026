# NEXT_STEPS_diverge — leaving the qshift neighbourhood (2026-11-29, user: "stop being grounded in the same solution")

State: best = `pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_gmtsm21_cal364_s0`, LOSO 0.0439 / 0.1776 / 0.2184 (mean 0.1466),
LB 0.09874 (rank ~115 of 297). ~95 teams ≥ 0.100, 33 ≥ 0.105, top 0.1246 (KAIST, nothing public).
Research pass 2: `RESEARCH_leaders_2.md` — no new public kernel after 11-25; the 0.10x plateau formed gradually.

Key observation: arsen v7 has a LOWER local LOSO mean (0.1443) than us but a HIGHER LB (0.10015).
Our LB − mean(126,370) offset is −0.012, his −0.008. Whatever separates us is weakly visible in LOSO, so
screen on SSP1-2.6 but treat small local deltas as ordering only.

## Queued (scratchpad queue_B.sh, after `_ic0.2` confirmation)
| arm | flag | mechanism | source |
|---|---|---|---|
| `_ctr0.5` | `--center 0.5` | subtract half the drawn pool's mean anomaly vs its forced quantiles (finite-pool bias QDM keeps) | arsen v7 `center` |
| `_h1.5` | `--kernel-h 1.5` | broad donor kernel; QDM now corrects the donor mean, so diversity is cheap | arsen v7 (Laplace 1.5 K) |
| `_shr0.9-0.8` | `--shrink 0.9 0.8` | apply 90 % / 80 % of the temp / pr forced change (shrinkage of a noisy delta) | arsen v7 `t_shrink`, `qstrength` |
| `_n729` | `--n-real 729` | realization-noise measurement (3× members) | own |

## Next, if those are flat (ranked, each a different layer)
1. **Andri-style distributional emulator** (forum 748292, organizer-approved; team 0.10556): per-cell per-day distributions
   (temperature quantiles, wet-day probability, intensity quantiles) as a function of forcing; every 1961–2014 historical
   year becomes one realization by mapping its days through the distribution by quantile position. Different from
   `histbase` (mean shift only, −0.02). Builds on our shift model (already gives forced monthly quantiles) + a wet-day
   probability model; needs a renderer that maps historical-year ranks instead of SSP donors. ~1 day.
2. **Laplace kernel + member count as arsen** (160) combined with centering, if 1–3 above each help a little.
3. **Analysis only: per-cell index-on-Ĝ LOSO per index** — a diagnostic ceiling showing which indices our daily fields
   lose structurally (never a submission, rule 1).
4. Parked (NEXT_STEPS_tformer.md): residual-target quantile network; historical-tail inner validation; seeds 1/2 noise floor.
5. diffgen (paused; best R=128 0.0285 vs 0.0439 on SSP1-2.6) — only if a weather-layer arm shows the weather half has gain.

## Parked 2026-11-30 12:25 (user: focus on mvx only) — resumable commands
- analog v2a: `scripts/climx_screen.sh analog_lap1.5_n160_ms_gtb21_cal364_s0 analogtb -- uv run python scripts/run_analog.py eval --fold {FOLD} --workers 14 --gmt twobox-sm21`
- analog v2b: same with `analog_lap1.5_n160_ms_gsm21_cal364_s0 analogsm … --gmt arsen-sm21`
- distemu v2: `scripts/climx_screen.sh distemu_q31_w15_g-g2_hist1850_pmb20_pcap0.5_gmtsm21_cal364_s0 distemu2 -- nice -n 10 uv run python scripts/run_distemu.py eval --fold {FOLD} --workers 8 --hist-start 1850 --pr-min-blocks 20 --pr-cap 0.5` (subset −0.0078 vs best); v3 idea `--ref block` + model intensity reference
