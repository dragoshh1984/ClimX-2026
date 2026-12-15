#!/usr/bin/env bash
# 2026-12-13 21:05: held-out check of the exact deployed recipe. The built file = LB-best recipe (sutrfloor + ghgsep1 +
# prq-lam 0.3) + _mhllrauto, but _mhllr was only scored on the v13 base. Arms: A = LB-best recipe (control), B = A +
# --mean-hllr auto; n729 seed 0; folds ssp126, ssp370 (LB proxy) then ssp585. One heavy job at a time, memory-capped.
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
  systemd-run --user --scope --unit=climx-lbcombo-$tag-$f -p MemoryHigh=60G -p MemoryMax=70G \
    uv run python scripts/run_idxfit.py --mode final --fold $f "${BASE[@]}" "$@" > $LOG/lbcombo_${tag}_${f}.log 2>&1 \
    && echo "$(date +%H:%M) OK $tag $f" || echo "$(date +%H:%M) FAIL $tag $f"
}
for f in ssp126 ssp370 ssp585; do
  run A $f
  run B $f --mean-hllr auto
done
echo QUEUE_DONE
