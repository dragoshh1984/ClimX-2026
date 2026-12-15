#!/usr/bin/env bash
# v13 (= v12 + `_prqpool`) + `_sutrfloor` (tasmax >= 25.01 C / tasmin >= 20.01 C in SU / TR = 365 cells chosen on the training scenarios),
# 729 realizations, seeds 1-2, 3 folds. Paired against v13 s1 / s2 (same names without _sutrfloor). LOCAL ONLY: targets an index threshold.
# Shared GPU: waits for 8.2 GB free, capped at 8 GB, retried on OOM.
# Run inside: systemd-run --user --scope --unit=climx-pool-sutrseeds -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_sutr_seeds_queue.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
for attempt in 1 2 3 4; do
for s in 1 2; do for f in ssp126 ssp370 ssp585; do
  NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s$s
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && continue
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --sutr-floor --resp poolshr --prq-prior pool \
    --n-real 729 --seed $s --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/sutr_s${s}_${f}_a${attempt}.log 2>&1 \
    && echo "OK s$s $f" || echo "FAIL s$s $f a$attempt"
done; done; done
echo QUEUE_DONE
