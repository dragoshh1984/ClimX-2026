# ClimX-2026

Our solution for the Kaggle competition `climx-main-track`. The task is to emulate NorESM2-MM daily `tas`,
`tasmax`, `tasmin` and `pr` under SSP2-4.5 (2015–2100). Submissions are scored on 15 ETCCDI indices, using region-wise
nNSE. The final public LB score is **0.10256**.

Both solutions are **resampling emulators**: they never generate weather from scratch. Each one draws real model years
from the training runs, picked to match the target year's forcing, then warps those days to the target climate. The
official index code then runs on every realization, and the submission is the unweighted mean over realizations.

| solution | what it adds | held-out LOSO 126 / 370 / 585 | public LB |
|---|---|---|---|
| `pangolin_qdm_shift` (qshift) | GMT-kernel donor years + quantile-delta mapping from a ridge forced-response model | 0.0379 / 0.1775 / 0.2183 | 0.09812 |
| … `_gmtsm21_ampscm` + 18 forcing codes | GMT emulator fitted to 21-y smoothed GMT; response-amplitude κ from inner tasks | 0.0460 / 0.1798 / 0.2184 | 0.10184 |
| **`idxfit` v13** (final) | least-warp donor kernel, monthly 2015 anchor, per-cell warp with region-pooled priors, own precipitation draw and quantile warp, 2187 realizations | **0.0475 / 0.1822 / 0.2202** | **0.10256** |

The validation scheme is leave-one-SSP-out (LOSO) on full-resolution land cells (every 4th longitude) with the
official AR6 mask. The historical run is always in training. The local LB proxy is mean(SSP1-2.6, SSP3-7.0) − 0.010.

## The final emulator (`idxfit` v13)

```mermaid
flowchart LR
  F["SSP2-4.5 forcings<br/>CO2, CH4, N2O, SO2/BC/OM"] --> G["GMT emulator Ĝ<br/>(fit to 21-y smoothed GMT)"]
  G --> PHI["features φ<br/>Ĝ, Ĝ², Ĝ-slow, CO2,<br/>global + local aerosol, √CH4/√N2O"]
  B[("donor bank<br/>real years 1950–2014<br/>+ SSP1-2.6 / 3-7.0 / 5-8.5")] --> D
  PHI --> D["draw donor years<br/>least-warp kernel h=1<br/>+ shared-start anchor (2015)"]
  PHI --> W
  D --> W["warp each donor year per cell × month<br/>T: mean shift A·Δφ, scale exp(S·Δφ), amplitude κ<br/>pr: own donor draw + 8-quantile delta warp"]
  W --> R["2187 daily realizations<br/>2015–2100, 364-day calendar"]
  R --> I["official ETCCDI indices<br/>per realization"]
  I --> M["unweighted mean<br/>→ submission"]
```

- **Response fit (training runs only).** Monthly means and log-sds per cell are ridge lines in φ (penalty 10). Each
  cell's coefficients are shrunk toward its AR6 region (`poolshr`). The amplitude κ comes from the two inner
  tasks (fit on two SSPs, validate on the third), so no held-out data is used.
- **Precipitation.** Per cell and month, 8 daily quantiles are linear in GMT plus an aerosol term (`prqd0.8c0.5x0.3`),
  pooled toward the region with λ = 0.3. Precipitation draws its own donor years (`pd0.2`), separate from temperature.
- **Floors.** In cells where SU / TR / GSL span the whole year in every training run, `tasmax` / `tasmin` / `tas` are
  floored just above the threshold (`sutrfloor`, `gslfloor`).
- Every option and run-name code is listed in `docs/idxfit_options.md`.

## Pipeline and validation

```mermaid
flowchart TB
  RAW[("data/full<br/>NetCDF, 192×288")] --> CONV["full_convert.py<br/>full_forcing_convert.py"]
  CONV --> CACHE[("data/full_cache<br/>band arrays, forcings")]
  CACHE --> PREP["tformer_prep.py --lon-offset 0..3<br/>(land)<br/>idxfit_ocean_cache.py --lon-offset 0..3<br/>(ocean)"]
  PREP --> LOSO["run_idxfit.py --mode final<br/>--fold ssp126 | ssp370 | ssp585"]
  LOSO --> SC["metric_full.py<br/>rnNSE per held-out SSP"]
  PREP --> SUB["run_idxfit.py --mode submit<br/>--fold ssp245 (all SSPs train)<br/>× 8 phases"]
  SUB --> ASM["idxfit_submit.py --ocean<br/>row order, Kelvin, finiteness checks"]
  ASM --> PQ[/"submission_…_allcells.parquet"/]
```

## Code layout

```
src/climx/
  idxfit.py, tdep.py, poolresp.py   final emulator: torch indices, warp, region-pooled response, precip quantile warp
  tformer_data.py, shift.py, qdm.py qshift family: forcing features, ridge forced response, quantile-delta mapping
  sampler.py, analog.py, greens.py  donor-year kernels, shared-start anchor, precip quantile lines, GMT filters
  indices.py, metric_full.py        the 15 ETCCDI indices (official definitions) and the region-wise nNSE scorer
  data.py, emulate.py, members.py…  data loading and the shared lite-grid utilities
scripts/
  full_convert.py, full_forcing_convert.py   NetCDF → band caches (data/full_cache)
  tformer_prep.py, idxfit_ocean_cache.py     per-longitude-phase land / ocean caches
  run_idxfit.py                              final emulator: LOSO folds (final), inner tasks, submit renders
  idxfit_submit.py, build_submission.sh      assemble + verify the final file
  run_tformer.py, tformer_submit.py          qshift / pangolin family (LOSO + submission)
  full_loso.py, full_submit.py, run_roggi.py donor-draw base used by the qshift family
  idxfit_results.py                          LOSO leaderboard table
docs/  climx_guide.html (competition guide), best_solution_qshift_cal364.html, flow_diagram.html, idxfit_options.md
```

## Reproduce

```bash
uv sync
uv run python scripts/full_convert.py && uv run python scripts/full_forcing_convert.py
for k in 0 1 2 3; do
  uv run python scripts/tformer_prep.py --lon-offset $k --out outputs/tformer/cache$([ $k = 0 ] || echo _p$k)
  uv run python scripts/idxfit_ocean_cache.py --lon-offset $k
done
uv run python scripts/run_idxfit.py --mode final --fold ssp126 <options from build_submission.sh> --n-real 729   # one LOSO fold
bash scripts/build_submission.sh                                                                                  # final file
```

The competition data (`data/`) and all outputs (`outputs/`) are not in git. Every experiment, including the
transformer, sequence-generator, mvx, diffusion and weather-generator families, with journals, leaderboards and negative
results, is on the **`experiments`** branch. `CLAUDE.md` lists the competition rules the code follows.
