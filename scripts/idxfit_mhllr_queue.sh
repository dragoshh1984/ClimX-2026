#!/usr/bin/env bash
# `_mhllrauto` (2026-12-13): mean level from a ridge-shrunk local-linear kernel mean; (H2, lambda) or none from inner
# tasks (CPU approx: inner picks none on 585, 1.5/1 on 370 and 126). Starts after the _mhauto s1 queue. ssp585 first;
# ssp370 and ssp126 only if ssp585 >= v13 - 0.0002 = 0.21998 (v13 0.22018189). One heavy job at a time.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_mhllrauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0
wait_free() {
  while true; do
    if ! pgrep -f "scripts/run_idxfit.py" >/dev/null; then
      sleep 120
      if ! pgrep -f "scripts/run_idxfit.py" >/dev/null \
         && [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; then return; fi
    fi
    sleep 60
  done
}
run_fold() {
  local f=$1
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && return 0
  wait_free
  echo "$(date +%H:%M) start $f"
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --prq-prior pool --mean-hllr auto \
    --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/mhllr_${f}.log 2>&1 \
    && echo "$(date +%H:%M) OK $f" || echo "$(date +%H:%M) FAIL $f"
}
until grep -q QUEUE_DONE outputs/idxfit/logs/mhauto_s1_queue.log 2>/dev/null; do sleep 60; done
run_fold ssp585
S=$(python3 -c "import json;print(json.load(open('outputs/idxfit/runs/$NAME/ssp585/score_ssp585.json'))['score'])" 2>/dev/null || echo 0)
echo "ssp585 score $S (gate >= 0.21998)"
if python3 -c "import sys; sys.exit(0 if float('$S') >= 0.21998 else 1)"; then
  run_fold ssp370
  run_fold ssp126
else
  echo "ssp585 below gate: ssp370/ssp126 not rendered"
fi
echo QUEUE_DONE
