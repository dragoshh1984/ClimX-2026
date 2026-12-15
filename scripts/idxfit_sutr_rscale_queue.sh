#!/usr/bin/env bash
# Realization-count scaling of v13+sutrfloor (s0): R = 243 and 2187 next to the existing 729, on ssp126 then ssp370.
# Fit score ~ a - b/R per fold. Shared GPU: 8.2 GB gate, 8 GB cap; on failure 2187 falls back to 1458.
# Run inside: systemd-run --user --scope --unit=climx-pool-rscale -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_sutr_rscale_queue.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
run() {  # fold R
  local f=$1 R=$2
  local NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n${R}_gmtsm21_cal364_s0
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && return 0
  for attempt in 1 2 3; do
    until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
    local t0=$(date +%s)
    if uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
        --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
        --gsl-floor --sutr-floor --resp poolshr --prq-prior pool \
        --n-real $R --seed 0 --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/rscale_${f}_n${R}_a${attempt}.log 2>&1; then
      echo "OK $f R$R $(( $(date +%s) - t0 ))s"; return 0
    fi
    echo "FAIL $f R$R a$attempt"
  done
  return 1
}
for f in ssp126 ssp370; do
  run $f 243
  run $f 2187 || run $f 1458
done
echo QUEUE_DONE
