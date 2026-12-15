#!/usr/bin/env bash
# Donor-IV gate follow-up `_mhauto` (2026-12-13): mean-level donor-kernel width H2 (inner tasks) decoupled from the h=1 weather draws.
# Starts only after the climx-grfgA unit has exited (serialized heavy renders).
# Screen: ssp126 @729 s0 vs v13 0.04749; ssp370 / ssp585 only if ssp126 is within 0.002 of v13.
# One heavy idxfit job at a time: waits until no other run_idxfit.py process is alive (two checks 120 s apart) and the GPU has room.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_mhauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0
V13=0.04749463871513083
mkdir -p outputs/idxfit/logs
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
  for attempt in 1 2 3; do
    wait_free
    echo "$(date +%H:%M) start $f a$attempt"
    uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
      --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
      --gsl-floor --resp poolshr --prq-prior pool --mean-h auto \
      --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/mhauto_${f}_a${attempt}.log 2>&1 \
      && { echo "$(date +%H:%M) OK $f"; return 0; } || echo "$(date +%H:%M) FAIL $f a$attempt"
  done
  return 1
}
while systemctl --user is-active --quiet climx-grfgA.scope; do sleep 60; done
run_fold ssp126 || { echo QUEUE_DONE; exit 1; }
S=$(python3 -c "import json;print(json.load(open('outputs/idxfit/runs/$NAME/ssp126/score_ssp126.json'))['score'])")
echo "ssp126 score $S (v13 $V13)"
if python3 -c "import sys; sys.exit(0 if $S >= $V13 - 0.002 else 1)"; then
  run_fold ssp370; run_fold ssp585
else
  echo "ssp126 misses the 0.002 screen: no ssp370 / ssp585"
fi
echo QUEUE_DONE
