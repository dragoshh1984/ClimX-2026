#!/usr/bin/env bash
# idxfit `_prqpoolsw` screen (prior switched by the target signal): v11 (= v10 + pd0.2) with the precipitation-quantile slopes shrunk toward a shared net,
# prior weight from the inner tasks; 243 realizations, s0, 3 folds (control: v11 at 243 s0).
# Shared GPU: waits for 8.2 GB free, capped at 8 GB, retried on OOM.
# Run inside: systemd-run --user --scope --unit=climx-pool-prqsw -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_prqpoolsw_queue.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_prqpoolsw_n243_gmtsm21_cal364_s0
for attempt in 1 2 3 4; do
for f in ssp126 ssp370 ssp585; do
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && continue
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --n-real 243 --seed 0 --gpu-gb 8 --render-chunk 6 --prq-prior poolsw > outputs/idxfit/logs/prqpoolsw_${f}_a${attempt}.log 2>&1 \
    && echo "OK $f" || echo "FAIL $f a$attempt"
done; done
echo QUEUE_DONE
