#!/usr/bin/env bash
# 2026-12-13 22:20: `_mhllrauto_lw` on the LB-best recipe: inner lambda grid widened to 0.3..30 (lambda = 1 was the grid edge on all folds).
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
BASE=(--spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q --h 1 --kernel warp --anchor month --amp msb
      --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 --gsl-floor --sutr-floor
      --resp poolshr --prq-prior pool --prq-lam 0.3 --ghg-sep 1 --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6)
LOG=outputs/idxfit/logs
wait_free() {
  while pgrep -f "scripts/run_idxfit.py" >/dev/null \
     || [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 9000 ]; do sleep 60; done
}
run() {  # $1 arm tag, $2 fold, rest extra flags
  local tag=$1 f=$2; shift 2
  wait_free
  echo "$(date +%H:%M) start $tag $f"
  systemd-run --user --scope --unit=climx-lbcombolw-$tag-$f -p MemoryHigh=60G -p MemoryMax=70G \
    uv run python scripts/run_idxfit.py --mode final --fold $f "${BASE[@]}" "$@" > $LOG/lbcombolw_${tag}_${f}.log 2>&1 \
    && echo "$(date +%H:%M) OK $tag $f" || echo "$(date +%H:%M) FAIL $tag $f"
}
for f in ssp126 ssp370 ssp585; do
  :
  run C $f --mean-hllr auto --mean-hllr-wide
done
echo QUEUE_DONE
