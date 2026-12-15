#!/usr/bin/env bash
# Build the final idxfit submission (LB 0.10256):
#   v13 + --sutr-floor + --ghg-sep 1 + --prq-lam 0.3, 2187 realizations, seed 0, all cells from this one emulator.
# Prerequisites (once): see README "Reproduce" (data conversion, land caches cache/cache_p1..p3, ocean caches,
# DEM statics). Run inside a memory-capped scope, e.g.
#   systemd-run --user --scope --unit=climx-submit -p MemoryHigh=60G -p MemoryMax=70G bash scripts/build_submission.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6

COMMON=(--spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q --h 1 --kernel warp --anchor month --amp msb
        --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 --gsl-floor --sutr-floor
        --resp poolshr --prq-prior pool --prq-lam 0.3 --ghg-sep 1)
CACHES=(outputs/tformer/cache outputs/tformer/cache_p1 outputs/tformer/cache_p2 outputs/tformer/cache_p3
        outputs/idxfit/ocean_p0 outputs/idxfit/ocean_p1 outputs/idxfit/ocean_p2 outputs/idxfit/ocean_p3)
mkdir -p outputs/idxfit/logs

# One deployment render per longitude phase (land and ocean). The render chunk is lowered on a CUDA OOM.
for cache in "${CACHES[@]}"; do
  ph=$(basename "$cache")
  done_ok=0
  for chunk in 11 6 4; do
    log=outputs/idxfit/logs/submit_${ph}_c${chunk}.log
    if uv run python scripts/run_idxfit.py --mode submit --fold ssp245 --cache "$cache" "${COMMON[@]}" \
        --n-real 2187 --seed 0 --gpu-gb 12 --render-chunk "$chunk" > "$log" 2>&1; then
      echo "$(date +%H:%M) OK $ph (chunk $chunk)"; done_ok=1; break
    elif grep -q "OutOfMemoryError" "$log"; then echo "OOM $ph at chunk $chunk, retrying smaller"
    else echo "ABORT $ph: see $log"; exit 1; fi
  done
  [ "$done_ok" = 1 ] || { echo "ABORT $ph: OOM at every chunk size"; exit 1; }
done

# Place the 8 phases on the 192 x 288 grid; check row count, row order, finiteness and Kelvin units.
NAME=$(basename "$(ls -d outputs/idxfit/submit/*_sutrfloor_ampmsb_*_prqpool0.3_ghgsep1_n2187_gmtsm21_cal364_s0 | head -1)")
uv run python scripts/idxfit_submit.py --name "$NAME" --ocean
echo "built outputs/idxfit/submit/$NAME/submission_${NAME}_allcells.parquet"
