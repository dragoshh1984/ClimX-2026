#!/usr/bin/env bash
# `_dtraerx` / `_dtraerxn` (probe #2 v3: regional EB aerosol term on the warp-residual DTR, gSO2 clipped; xn = tasmin half only) strength s chosen by the RENDERED inner-task score, stacked on v13 (= v12 + prqpool 0.3):
# --mode inner, 121 realizations, amp 0.9 (as the prqpool lambda scan), s in {0.3, 1}, 3 folds. s = 0 is the existing
# `..._prqpool0.3` run of scripts/idxfit_prqlam_inner_queue.sh (same flags, same out-root).
# Shared GPU: waits for 8.2 GB free, capped at 8 GB, retried on OOM. Outputs: outputs/idxfit/inner_prq/
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
declare -A CODE=([res]=x [restn]=xn)
declare -A RCFG=([ssp126]=h128l2r8p3w0.0001s0.3 [ssp370]=h128l2r8p3w0.0001s1 [ssp585]=h128l2r8p3w0.0001s1)
for attempt in 1 2 3 4; do
for f in ssp370 ssp585 ssp126; do for mode in res restn; do for s in 1 0.3; do
  d=outputs/idxfit/inner_prq/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_dtraer${CODE[$mode]}${s}_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr${RCFG[$f]}_prqpool0.3_n243_gmtsm21_cal364_s0/$f
  if [ -f $d/inner.json ] && python3 -c "import json,sys; sys.exit(0 if len(json.load(open('$d/inner.json')))>=2 else 1)"; then continue; fi
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode inner --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --resp-cfg ${RCFG[$f]} --prq-prior pool --prq-lam 0.3 --dtr-aer $s --dtr-aer-mode $mode \
    --inner-real 121 --inner-amps 0.9 --out-root outputs/idxfit/inner_prq \
    --seed 0 --gpu-gb 8 --render-chunk 4 > outputs/idxfit/logs/dtr3inner_${f}_${mode}_${s}_a${attempt}.log 2>&1 \
    && echo "OK $f $mode $s" || echo "FAIL $f $mode $s a$attempt"
done; done; done; done
echo QUEUE_DONE
