#!/usr/bin/env bash
# Two error-budget follow-ups, chosen by the RENDERED inner-task score, stacked on v13 (--mode inner, 121 realizations,
# amp 0.9, 3 folds; v13 itself is the existing `..._prqpool0.3` inner run). One job at a time (shared GPU: 8.2 GB gate,
# 8 GB cap, retried on failure; no 12 GB jobs here).
#  1. `_lfeofs<k>x<s>` (lfeof v2): modes from the SSP runs' low-pass residual, made orthogonal to Ghat within each run,
#     a fraction s removed: (k, s) in {(3, 0.25), (3, 0.5), (1, 0.5)}.
#  2. `_scnuw<L>`: the `_scnu` response only in each cell's 6 warmest months, v13 elsewhere: L in {0.3, 0.01, 3}.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
declare -A RCFG=([ssp126]=h128l2r8p3w0.0001s0.3 [ssp370]=h128l2r8p3w0.0001s1 [ssp585]=h128l2r8p3w0.0001s1)
ARMS=("lfeofs3x0.25|--lf-eof 3 --lf-eof-src ssp --lf-eof-s 0.25" "lfeofs3x0.5|--lf-eof 3 --lf-eof-src ssp --lf-eof-s 0.5"
      "lfeofs1x0.5|--lf-eof 1 --lf-eof-src ssp --lf-eof-s 0.5"
      "scnuw0.3|--scen-nu 0.3 --scen-nu-warm" "scnuw0.01|--scen-nu 0.01 --scen-nu-warm" "scnuw3|--scen-nu 3 --scen-nu-warm")
for attempt in 1 2 3 4; do
for arm in "${ARMS[@]}"; do for f in ssp370 ssp585 ssp126; do
  code=${arm%%|*}; flags=${arm#*|}
  d=outputs/idxfit/inner_prq/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_${code}_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr${RCFG[$f]}_prqpool0.3_n243_gmtsm21_cal364_s0/$f
  if [ -f $d/inner.json ] && python3 -c "import json,sys; sys.exit(0 if len(json.load(open('$d/inner.json')))>=2 else 1)"; then continue; fi
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ]; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode inner --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --resp-cfg ${RCFG[$f]} --prq-prior pool --prq-lam 0.3 $flags \
    --inner-real 121 --inner-amps 0.9 --out-root outputs/idxfit/inner_prq \
    --seed 0 --gpu-gb 8 --render-chunk 4 > outputs/idxfit/logs/${code}inner_${f}_a${attempt}.log 2>&1 \
    && echo "OK $f $code" || echo "FAIL $f $code a$attempt"
done; done; done
echo QUEUE_DONE
