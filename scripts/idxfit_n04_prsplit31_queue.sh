#!/usr/bin/env bash
# 2026-12-14 N-04 third window (31 y) to check the gain(W) = s + n/W fit; starts after idxfit_n04_prsplit_queue.sh is done.
# 2026-12-13 N-04 gate (ANALYSIS ONLY, uses held-out truth; outputs/idxfit/oracle, never a submission path):
# the precipitation oracle on the LB-best recipe (arm A of idxfit_lbcombo_mhllr_queue.sh), split into
# frequency-only (prfq) and intensity-only (prin) next to the full map (pr), at 11 and 21 y windows (noise
# correction = line through 1/W -> 0). --render-chunk 3: pass 1 keeps 2 x 0.29 GB of threshold stats on the GPU (chunk 6 OOMed under --gpu-gb 8). One process per fold renders pass 1 once and scores all 6 (part, window) pairs.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
BASE=(--spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q --h 1 --kernel warp --anchor month --amp msb
      --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 --gsl-floor --sutr-floor
      --resp poolshr --prq-prior pool --prq-lam 0.3 --ghg-sep 1 --n-real 729 --seed 0 --gpu-gb 8 --render-chunk 6)
LOG=outputs/idxfit/logs
wait_free() {
  while [ "$(ps -eo args | grep -c '[p]ython.*run_idxfit')" -gt 0 ] \
     || [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 9000 ]; do sleep 60; done
}
run() {  # $1 tag, $2 fold, rest extra flags
  local tag=$1 f=$2; shift 2
  wait_free
  echo "$(date +%H:%M) start $tag $f"
  systemd-run --user --scope --unit=climx-n04-$tag-$f -p MemoryHigh=60G -p MemoryMax=70G \
    uv run python scripts/run_idxfit.py --mode final --fold $f "${BASE[@]}" "$@" > $LOG/n04_${tag}_${f}.log 2>&1 \
    && echo "$(date +%H:%M) OK $tag $f" || echo "$(date +%H:%M) FAIL $tag $f"
}
until grep -q QUEUE_DONE $LOG/n04_queue.log; do sleep 60; done
for f in ssp126 ssp370 ssp585; do
  run prsplit31 $f --oracle --oracle-kind pr --oracle-pr-parts both,freq,int --oracle-pr-wins 31 --render-chunk 3
done
echo QUEUE_DONE
