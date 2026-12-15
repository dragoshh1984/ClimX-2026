#!/usr/bin/env bash
# `_mhauto` re-render after the PRQD fix (2026-12-13): mean_h_inner's inner fit_warp calls had overwritten the global
# precipitation quantile fit used by the held-out render. Buggy renders kept in outputs/smoke_runs/idxfit_bug_prqd/.
# All 3 folds (each was affected): ssp585 first, then ssp126, ssp370. One heavy idxfit job at a time.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_mhauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0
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
for f in ssp585 ssp126 ssp370; do
  [ -f outputs/idxfit/runs/$NAME/$f/score_$f.json ] && continue
  wait_free
  echo "$(date +%H:%M) start $f"
  uv run python scripts/run_idxfit.py --mode final --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --prq-prior pool --mean-h auto \
    --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6 > outputs/idxfit/logs/mhfix_${f}.log 2>&1 \
    && echo "$(date +%H:%M) OK $f" || echo "$(date +%H:%M) FAIL $f"
done
echo QUEUE_DONE
