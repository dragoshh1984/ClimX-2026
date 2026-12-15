#!/usr/bin/env bash
# v12 + `_prqpool<lam>` with lam chosen by the rendered inner score (scripts/idxfit_prqlam_inner_queue.sh):
# lam=1 on all 3 folds (uniform pick) + lam=3 on ssp370 (that fold's nested pick). 729 realizations, s0.
# Compare with v12+prqpool (lam 0.3) s0: 0.04749 / 0.18220 / 0.22018. Shared GPU: waits for 8.2 GB free, capped at 8 GB, retried on OOM.
# Run inside: systemd-run --user --scope --unit=climx-pool-v12prqlam -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_v12prqlam_queue.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
JOBS="1:ssp126 1:ssp370 1:ssp585 3:ssp370"
for attempt in 1 2 3 4; do
for job in $JOBS; do
  lam=${job%%:*}; f=${job##*:}
  NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool${lam}_n729_gmtsm21_cal364_s0
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && continue
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --prq-prior pool --prq-lam $lam \
    --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/v12prqlam${lam}_${f}_a${attempt}.log 2>&1 \
    && echo "OK $lam $f" || echo "FAIL $lam $f a$attempt"
done; done
echo QUEUE_DONE
