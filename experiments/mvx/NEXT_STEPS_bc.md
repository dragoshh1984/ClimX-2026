# `_bc`: per-cell daily-field correction — resume doc (2026-12-02)

Details and every number: experiments/mvx/JOURNAL.md, 06:49 → 08:30.

## Why
- mvx vs gmtsm21 on the same SSP1-2.6 stride-8 cells: 0.0248 vs 0.0416. Swapping one component per cell (analysis only,
  scratchpad forced_decomp.py): gmtsm21's 86-y level closes 80 % of the gap (0.0383), its trend 0 %, year-to-year 16 %.
- mvx's per-cell level error is already there in 2015–34, does not grow, and its early/late maps correlate 0.24–0.53
  (gmtsm21 ≈ 0): a static per-cell bias, not a forcing-response error.
- Gate #0 (scratchpad offset_gate.py): the error map of an in-sample recon of training SSP3-7.0 predicts the held-out
  SSP1-2.6 one (temperature indices r 0.54–0.81, Rx5day 0.70, CWD 0.61, CDD 0.47; R95p / R10mm ≈ 0; shuffled |r| ≤ 0.07).

## What (built)
- `--bc-collect` (needs `--target <training SSP>`): per year × cell × month × {tas, tasmax, tasmin}, mean of the coldest
  10 % days / all days / warmest 10 %, truth and sim (same estimator), saved as the 86-y mean of truth − sim
  (`bc_c*.npz` in the recon run dir).
- `--bc DIR1,DIR2 --bc-w w [--bc-w-tasmax v]`: shift each simulated day by w × the band profile at its rank in its
  month, before indices; then tasmin ≤ tas ≤ tasmax. Name `_bc<w>[tx<v>]`.
- Collect dirs must come from the SAME pipeline config as the run they correct (the `_rket_crn` and the v6
  `_crn_fm128e30h8ncrt` configs each have their own, under outputs/smoke_runs/mvx_diag/…_n50_cal364_s0/ssp126_on_ssp{370,585}_stride8).

## Results so far (SSP1-2.6 stride 8 n100, exact CRN pairs)
| arm | s0 | s1 |
|---|---|---|
| `_rket_crn` (control) | 0.0234 | 0.0235 |
| `_bc0p5` | 0.0275 | 0.0276 |
| `_bc1` | **0.0286** | — |
| `_bc1p5` | 0.0271 (ID −0.030) | — |

ID (icing days) overshoots from w = 1: the tasmax cold-band shift adds icing days (early bias +0.7 → +2.7 d).

## Open
1. tasmax weight: `_bc1tx0p5`, `_bc1tx0` (running 08:30). If ID recovers, try tas/tasmin 1.5 with the best tasmax weight.
2. v6 + memory + `_bc1` s0/s1 (running; pairs 0.0249 / 0.0247): do the gains add?
3. pr correction (`_bcp`): multiplicative wet-day bands; Rx5day / CWD offsets transfer, R95p / R10mm do not.
4. Better tails: the band profile realizes (−1.65, +1.00, +3.23) for a requested (−2, +1, +3); a proper per-quantile
   mapping (e.g. 5 bands) would fit the tails exactly.
5. **Before any claim**: the weight is chosen on SSP1-2.6 → confirm on SSP3-7.0 and SSP5-8.5 (each fold needs its own
   collect on its own training SSPs; folds with SSP5-8.5 held out correct by extrapolation).
6. Full-fold SSP1-2.6 of the best combination at n200, then the SSP2-4.5 submission path (collect on all three SSPs).
