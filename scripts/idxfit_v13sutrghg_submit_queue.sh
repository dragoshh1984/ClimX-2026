#!/usr/bin/env bash
# LOCAL PRE-BUILD, NOT FOR UPLOAD without the user's approval: v13 + `--sutr-floor` + `--ghg-sep m` deployment file at n=2187.
# 1) m chosen on the DEPLOYMENT inner tasks (fold ssp245, `--inner-loo`: fit historical + two SSPs, predict the third,
#    3 tasks, R=121, rendered score) among {off, 1, 10, 100}; off wins -> the queue stops (nothing to build).
# 2) Same recipe as scripts/idxfit_v13sutr_submit_queue.sh: --mode submit --fold ssp245 on the 4 land + 4 ocean caches,
#    then idxfit_submit.py --ocean --compare <uploaded v13+sutrfloor file>. --prq-lam 0.3 REQUIRED (deployment).
# GPU: --gpu-gb 12 with a 12.2 GB free gate, one job at a time; waits for the running GPU queues listed in WAIT_FOR.
# Run inside: systemd-run --user --scope --unit=climx-tdep-v13ghg2 -p MemoryHigh=60G -p MemoryMax=70G bash scripts/idxfit_v13sutrghg_submit_queue.sh
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
WAIT_FOR="idxfit_scnu_seeds_queue.sh"   # lfeof (small GPU/RAM) may run alongside (coordinator 2026-12-11)
while pgrep -f "bash scripts/($WAIT_FOR)" >/dev/null; do sleep 60; done
COMMON=(--spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q --h 1 --kernel warp --anchor month --amp msb
        --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 --gsl-floor --sutr-floor
        --resp poolshr --prq-prior pool --prq-lam 0.3)
gate() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12200 ]; do sleep 30; done; }
mkdir -p outputs/idxfit/logs
# --- 1) deployment inner scan
for m in off 1 10 100; do
  extra=(); [ $m != off ] && extra=(--ghg-sep $m)
  log=outputs/idxfit/logs/v13ghg_deploy_inner_m$m.log
  ok=0
  for chunk in 4 2; do
    gate
    if uv run python scripts/run_idxfit.py --mode inner --inner-loo --fold ssp245 "${COMMON[@]}" "${extra[@]}" \
        --inner-amps 0.9 --inner-real 121 --seed 0 --out-root outputs/idxfit/inner_deploy --gpu-gb 12 --render-chunk $chunk > $log 2>&1; then
      echo "OK inner m$m"; ok=1; break
    elif grep -q "OutOfMemoryError" $log; then echo "OOM inner m$m chunk $chunk"
    else echo "ABORT inner m$m: non-OOM failure, see $log"; exit 1; fi
  done
  [ $ok = 1 ] || { echo "ABORT inner m$m: OOM at every chunk"; exit 1; }
done
M=$(python3 - <<'PY'
import glob, json
R = "outputs/idxfit/inner_deploy/"
def mean(tag):
    pat = R + "idxfit_*_resppoolshr_prqpool0.3" + tag + "_n243_*_s0/ssp245/inner.json"
    h = glob.glob(pat)
    if len(h) != 1:
        raise SystemExit(f"expected 1 match for {pat}, got {h}")
    r = json.load(open(h[0])); return sum(x["score"] for x in r) / len(r), [round(x["score"], 5) for x in r]
b, bt = mean("")
best, bd = "off", 0.0
import sys
print(f"deploy inner off {b:.5f} {bt}", file=sys.stderr)
for m in ("1", "10", "100"):
    v, vt = mean(f"_ghgsep{m}")
    print(f"deploy inner m{m} {v:.5f} d {v - b:+.5f} {vt}", file=sys.stderr)
    if v - b > bd: best, bd = m, v - b
print(best)
PY
)
echo "PICKED m=$M"
[ "$M" = off ] && { echo "STOP: no m beats off on the deployment inner tasks"; exit 0; }
# --- 2) deployment file at n=2187
NAME=idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_ghgsep${M}_n2187_gmtsm21_cal364_s0
REF=outputs/idxfit/submit/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_n729_gmtsm21_cal364_s0/submission_idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_sutrfloor_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool0.3_n729_gmtsm21_cal364_s0_allcells.parquet
for cache in outputs/tformer/cache outputs/tformer/cache_p1 outputs/tformer/cache_p2 outputs/tformer/cache_p3 \
             outputs/idxfit/ocean_p0 outputs/idxfit/ocean_p1 outputs/idxfit/ocean_p2 outputs/idxfit/ocean_p3; do
  ph=$(basename $cache)
  [ -f outputs/idxfit/submit/$NAME/$ph/pred_land.npz ] && { echo "SKIP $ph"; continue; }
  done_ok=0
  for chunk in 11 6 4; do
    gate
    log=outputs/idxfit/logs/v13ghg_submit_${ph}_c${chunk}.log
    if uv run python scripts/run_idxfit.py --mode submit --fold ssp245 --cache $cache "${COMMON[@]}" --ghg-sep $M \
        --n-real 2187 --seed 0 --gpu-gb 12 --render-chunk $chunk > $log 2>&1; then
      echo "OK $ph chunk $chunk"; done_ok=1; break
    elif grep -q "OutOfMemoryError" $log; then echo "OOM $ph chunk $chunk, retrying smaller"
    else echo "ABORT $ph: non-OOM failure, see $log"; exit 1; fi
  done
  [ $done_ok = 1 ] || { echo "ABORT $ph: OOM at every chunk size"; exit 1; }
done
uv run python scripts/idxfit_submit.py --name $NAME --ocean --compare $REF > outputs/idxfit/logs/v13ghg_submit_assemble.log 2>&1 \
  && echo "ASSEMBLED $NAME" || { echo "ABORT assemble, see outputs/idxfit/logs/v13ghg_submit_assemble.log"; exit 1; }
echo QUEUE_DONE
