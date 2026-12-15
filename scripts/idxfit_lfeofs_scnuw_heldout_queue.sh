#!/usr/bin/env bash
# 729 s0 held-out runs for the inner picks above 0 (2026-12-11), paired against v13 s0:
#   `_lfeofs3x0.5` on ssp370 (+0.00015 inner), `_lfeofs1x0.5` on ssp585 (+0.00011); ssp126 picks v13 (all inner Δ < 0).
#   `_scnuw3` on all 3 folds (inner +0.00006 / +0.00002 / +0.00005).
# One job at a time (coordinator: no wait for climx-tdep-v13ghg3; the free-GPU gate guards overlap), 8.2 GB gate, 8 GB cap, retried.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
JOBS=("ssp370|lfeofs3x0.5|--lf-eof 3 --lf-eof-src ssp --lf-eof-s 0.5" "ssp585|lfeofs1x0.5|--lf-eof 1 --lf-eof-src ssp --lf-eof-s 0.5"
      "ssp370|scnuw3|--scen-nu 3 --scen-nu-warm" "ssp585|scnuw3|--scen-nu 3 --scen-nu-warm" "ssp126|scnuw3|--scen-nu 3 --scen-nu-warm")
for attempt in 1 2 3 4; do
for j in "${JOBS[@]}"; do
  IFS='|' read -r f code flags <<< "$j"
  NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_${code}_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && continue
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --prq-prior pool $flags \
    --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/${code}_heldout_${f}_a${attempt}.log 2>&1 \
    && echo "OK $f $code" || echo "FAIL $f $code a$attempt"
done; done
echo QUEUE_DONE
