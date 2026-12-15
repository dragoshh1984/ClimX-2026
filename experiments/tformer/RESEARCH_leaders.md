# What ≥0.09 LB teams do — research pass 2026-11-25

Sources: the Kaggle CLI (`kernels list/pull`, read only, nothing executed), plus the source zip attached to
`arsen123/climx-native-gmst-analog-emulator` (unzipped and read, not run). The discussion forum is
rendered by JavaScript and could not be fetched, so no new thread IDs were found.
Copies are in the session scratchpad under `research_kernels/` and `arsen_src/`.

## Headline (measured locally)
**2100 has 364 days in the truth (Dec 31 is missing; 2014 too). Our predictions use 365 days.**
In "saturated" cells a count index is constant at 365 (GSL, SU, TR, FD, ID), so the truth's whole
variance in those cells comes from the 2100 value of 364. That variance is 1/86·(85/86) ≈ 0.0115.
- If we predict 365 in 2100, the cell gets R² ≈ −0.01. If we predict 364, it gets R² = 1.
- Share of valid cells where 2100 is the only source of variance (ssp370 truth, stride 4): GSL 61%,
  TR 22%, FD 17%, ID 16%, SU 8%.
- Analysis-only counterfactual on `pangolin_s0`: scale the 2100 count indices by 364/365. LOSO moves
  from −0.0127 / 0.1244 / 0.1677 to **0.0364 / 0.1735 / 0.2159**, a gain of +0.049 on every fold.
  GSL goes from 0.04 to 0.59. These numbers nearly match arsen v7's native LOSO
  (0.036 / 0.180 / 0.217 → LB 0.10015).
- The compliant fix is on the daily fields: generate 2100 as 364 days (drop Dec 31 in every
  realization) before computing indices. arsen's `emu.run` does exactly this:
  `n = 364 if year == 2100`.

## Techniques
| technique | source | claimed score | grade | allowed? |
|---|---|---|---|---|
| 364-day 2100 in generated fields | arsen123 analog emulator, `v3/emu.py` | v7 LB 0.10015 (sub 58810072); LOSO 0.036/0.180/0.217 | code read + our counterfactual (+0.049) | yes: matches the target calendar on fields |
| Donor analog years, kernel w = exp(−\|ΔGMT\|/1.5 K) over the whole pool, 160 members; per-cell monthly mean + log-std scaling with GMT; t_shrink 0.9 | same | part of v7 | stated (code) | yes (757634) |
| "center": subtract 0.5 × the donor pool's mean residual vs the pattern fit (field level) | same | not ablated publicly | stated (code) | yes (fields) |
| Same-calendar-year donors, share 0.6·e^(−t/1.5); shared GMT residual ·e^(−t/3) | same; ruling 757634 | small | stated | yes |
| Monthly ±30-day pr quantile-delta mapping, linear in GMT, strength 0.8, plus an SO2 term | same | +0.0001 per fold | stated | yes |
| Two-timescale (5 / 200 y) ERF→GMT model with GHG + SO2 | same `v3/gm.py` | — | stated | yes |
| Per-index weighted blend of two public submissions | obstacledeveloper "Rank-1 SOTA" | — | code read | **no** (rules 3 and 4) |
| Kernel-weighted mean of training **index maps** + per-index blend | obstacledeveloper "anything" | — | code read | **no** (rules 1 and 3) |
| Quantile ridge on CO2 + weather mapping, 128 members | giswlh ClimateWeaver | LB 0.03697 | stated | yes |
| Native analog baseline | honghanhhh | LB 0.03368 | stated | yes |

## Metric (official `ClimX/rnNSE.py`, read)
- Per cell: R² = 1 − MSE_t / Var_t(gt), using population variance. A cell is valid only if
  Var_t > 1e−6. Then nNSE = R²/(2 − R²).
- The reference is the cell's own 86-year truth mean. Any variance counts, including a one-day
  calendar artifact.
- Within each AR6 land region (46 regions, 27,871 cells): cos(lat)-weighted mean of nNSE.
- Then the mean over regions, then the mean over the 15 indices.

## Most likely explanations for the 0.05 → 0.10 gap
1. **The 2100 calendar artifact, about +0.049.** This is measured by the counterfactual above. To
   confirm it at field level, rerun pangolin's 2100 with the 364-day year in `full_loso`. Compose
   2015–2099 from the existing preds, so only the 2100 year is recomputed.
2. **Prediction noise from the finite donor pool.** arsen uses a broad kernel with std scaling and
   the "center" correction. This is unmeasured. Test: center correction on/off on 1 fold, ~23 min.
   Our own h-sweep found wider kernels hurt, but that was with a mean shift only.
3. **Leaders above 0.10 (0.105–0.125).** These are probably item 1 plus forced-response refinements
   or rule-breaking blends. This is speculation. After the fix, use the oracle LOSO bracket to see
   how much headroom is left.
