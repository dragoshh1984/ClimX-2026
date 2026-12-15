#!/usr/bin/env bash
# N-02 / N-03 held-out @729 runs (v13 configuration + the IV-leak arm), paired against v13 s0
# (126 0.04749 / 370 0.18220 / 585 0.22018). One job at a time, 8.2 GB free-GPU gate, 8 GB cap, retried.
# Usage: scripts/idxfit_ivleak_heldout_queue.sh "fold|code|flags" ...   (seed via SEED env, default 0)
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
SEED=${SEED:-0}
JOBS=("$@")
for attempt in 1 2 3; do
for j in "${JOBS[@]}"; do
  IFS='|' read -r f code flags <<< "$j"
  NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_${code}_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s${SEED}
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && continue
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ] && [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -lt 22 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --prq-prior pool $flags \
    --n-real 729 --seed $SEED --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/${code}_heldout_${f}_s${SEED}_a${attempt}.log 2>&1 \
    && echo "OK $f $code s$SEED $(python3 -c "import json; print(json.load(open('outputs/idxfit/runs/$NAME/$f/score_$f.json'))['score'])" 2>/dev/null)" \
    || echo "FAIL $f $code a$attempt"
done; done
echo QUEUE_DONE
