#!/usr/bin/env bash
# N-02 / N-03 (experiments/research/TODO.md): training-run IV leak arms that passed Gate #0 (scripts/idxfit_ivgate.py),
# knob picked on RENDERED inner tasks (--mode inner, 121 realizations, amp 0.9, v13 configuration per fold; v13's own
# inner run is the `..._prqpool0.3` directory). One job at a time, 8.2 GB free-GPU gate, 8 GB cap, retried.
# Usage: scripts/idxfit_ivleak_inner_queue.sh "code|flags|folds" ...   (folds space-separated, e.g. "ssp126 ssp370")
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
declare -A RCFG=([ssp126]=h128l2r8p3w0.0001s0.3 [ssp370]=h128l2r8p3w0.0001s1 [ssp585]=h128l2r8p3w0.0001s1)
ARMS=("$@")
for attempt in 1 2 3; do
for arm in "${ARMS[@]}"; do
  IFS='|' read -r code flags folds <<< "$arm"
  for f in $folds; do
  d=outputs/idxfit/inner_prq/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_${code}_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr${RCFG[$f]}_prqpool0.3_n243_gmtsm21_cal364_s0/$f
  if [ -f $d/inner.json ] && python3 -c "import json,sys; sys.exit(0 if len(json.load(open('$d/inner.json')))>=2 else 1)"; then continue; fi
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ] && [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -lt 22 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode inner --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --resp-cfg ${RCFG[$f]} --prq-prior pool --prq-lam 0.3 $flags \
    --inner-real 121 --inner-amps 0.9 --out-root outputs/idxfit/inner_prq \
    --seed 0 --gpu-gb 8 --render-chunk 4 > outputs/idxfit/logs/${code}inner_${f}_a${attempt}.log 2>&1 \
    && echo "OK $f $code" || echo "FAIL $f $code a$attempt"
done; done; done
echo QUEUE_DONE
