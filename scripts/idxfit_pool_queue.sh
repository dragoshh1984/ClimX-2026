#!/usr/bin/env bash
# idxfit `_resppoolshr` confirmation: 729 realizations, seeds 0-2, 3 folds (compare with v10 at 729, 3-seed mean 0.14922).
# Shared GPU: each job waits for 8.2 GB free on the card, runs capped at 8 GB, and is retried if it OOMs.
# Run inside: systemd-run --user --scope --unit=climx-pool-seeds -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_pool_queue.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3_pen10_resppoolshr_n729_gmtsm21_cal364
for attempt in 1 2 3 4; do
for s in 0 1 2; do for f in ssp126 ssp370 ssp585; do
  [ -f outputs/idxfit/runs/${NAME}_s$s/$f/score_$f.json ] && continue
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 \
    --n-real 729 --seed $s --gpu-gb 8 --render-chunk 6 --resp poolshr > outputs/idxfit/logs/pool_s${s}_${f}_a${attempt}.log 2>&1 \
    && echo "OK s$s $f" || echo "FAIL s$s $f a$attempt"
done; done; done
echo QUEUE_DONE
