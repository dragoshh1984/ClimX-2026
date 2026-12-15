#!/usr/bin/env bash
# LOCAL PRE-BUILD (not for upload without the user's approval of `_sutrfloor`): v13 + `--sutr-floor` deployment file.
# Same recipe as the verified v13 all-cells file: --mode submit --fold ssp245 on the 4 land caches + 4 ocean caches, then
# scripts/idxfit_submit.py --ocean --compare <v13 allcells parquet>. --prq-lam 0.3 is REQUIRED (no inner task in deployment).
# GPU: --gpu-gb 12 with a 12.2 GB free gate (the deployment bank needs it; authorized by the coordinator 2026-12-10). Fails fast: a phase is retried only on CUDA OOM (smaller --render-chunk each time); any other error aborts the queue.
# Run inside: systemd-run --user --scope --unit=climx-pool-v13sutr -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_v13sutr_submit_queue.sh
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_n729_gmtsm21_cal364_s0
V13=outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_n729_gmtsm21_cal364_s0/submission_idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_n729_gmtsm21_cal364_s0_allcells.parquet
for cache in outputs/tformer/cache outputs/tformer/cache_p1 outputs/tformer/cache_p2 outputs/tformer/cache_p3 \
             outputs/idxfit/ocean_p0 outputs/idxfit/ocean_p1 outputs/idxfit/ocean_p2 outputs/idxfit/ocean_p3; do
  ph=$(basename $cache)
  [ -f outputs/idxfit/submit/$NAME/$ph/pred_land.npz ] && { echo "SKIP $ph"; continue; }
  done_ok=0
  for chunk in 11 6 4; do
    until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12200 ]; do sleep 30; done
    log=outputs/idxfit/logs/v13sutr_submit_${ph}_c${chunk}.log
    if uv run python scripts/run_idxfit.py --mode submit --fold ssp245 --cache $cache --spec g+g2+gslow+co2+gaer+aer --pen 10 \
        --bank-start 1950 --bank-q --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 \
        --pr-extra 0.3 --pr-draw-h 0.2 --gsl-floor --sutr-floor --resp poolshr --prq-prior pool --prq-lam 0.3 \
        --n-real 729 --seed 0 --gpu-gb 12 --render-chunk $chunk > $log 2>&1; then
      echo "OK $ph chunk $chunk"; done_ok=1; break
    elif grep -q "OutOfMemoryError" $log; then
      echo "OOM $ph chunk $chunk, retrying smaller"
    else
      echo "ABORT $ph: non-OOM failure, see $log"; exit 1
    fi
  done
  [ $done_ok = 1 ] || { echo "ABORT $ph: OOM at every chunk size"; exit 1; }
done
uv run python scripts/idxfit_submit.py --name $NAME --ocean --compare $V13 > outputs/idxfit/logs/v13sutr_submit_assemble.log 2>&1 \
  && echo "ASSEMBLED" || { echo "ABORT assemble, see outputs/idxfit/logs/v13sutr_submit_assemble.log"; exit 1; }
echo QUEUE_DONE
