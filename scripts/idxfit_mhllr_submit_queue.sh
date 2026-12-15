#!/usr/bin/env bash
# LOCAL PRE-BUILD, NOT FOR UPLOAD without the user's approval (2026-12-13 17:10): LB-best recipe
# (v13 + --sutr-floor + --ghg-sep 1 + --prq-lam 0.3, n=2187) + `--mean-hllr auto` (_mhllrauto; (H2, lambda) or none picked
# on the deployment inner tasks inside each render). Same 4 land + 4 ocean phases and assembly as
# scripts/idxfit_v13sutrghg_submit_queue.sh; compared with the LB-best file (LB 0.10256).
# Condition (held-out, paired vs v13, the LB proxy = mean(ssp126, ssp370)): waits for the _mhllr s0 queue and the s1
# confirmation queue; builds only if the LB-proxy delta is > 0 on BOTH seeds. (17:15: the first draft required
# s0 ssp126 >= v13 - 0.0001; replaced by the project's own LB-proxy criterion before any s1 result was seen.)
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
while pgrep -f "idxfit_mhllr_queue.sh|idxfit_mhllr_s1_queue.sh" >/dev/null; do sleep 60; done
R=outputs/idxfit/runs
S0=$R/idxfit_g-g2-gslow-co2-gaer-aer_bank1950q_h1kwarpancm_mom_gslfloor_mhllrauto_ampmsb_prqd0.8c0.5x0.3pd0.2_pen10_resppoolshr_prqpool_n729_gmtsm21_cal364_s0
S1=${S0%_s0}_s1
python3 - "$S0" "$S1" <<'PY' || { echo "STOP: held-out conditions not met"; exit 0; }
import json, sys
s0, s1 = sys.argv[1], sys.argv[2]
sc = lambda d, f: json.load(open(f"{d}/{f}/score_{f}.json"))["score"]
p0 = (sc(s0, "ssp126") - 0.04749463871513083 + sc(s0, "ssp370") - 0.18220367) / 2
p1 = (sc(s1, "ssp126") - 0.04757644 + sc(s1, "ssp370") - 0.18218203) / 2
print(f"LB-proxy delta s0 {p0:+.6f} s1 {p1:+.6f}")
sys.exit(0 if (p0 > 0 and p1 > 0) else 1)
PY
COMMON=(--spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q --h 1 --kernel warp --anchor month --amp msb
        --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 --gsl-floor --sutr-floor
        --resp poolshr --prq-prior pool --prq-lam 0.3 --ghg-sep 1 --mean-hllr auto)
gate() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12200 ]; do sleep 30; done; }
REF=$(ls outputs/idxfit/submit/*_ghgsep1_n2187_gmtsm21_cal364_s0/*_allcells.parquet | grep -v mhllr)
mkdir -p outputs/idxfit/logs
for cache in outputs/tformer/cache outputs/tformer/cache_p1 outputs/tformer/cache_p2 outputs/tformer/cache_p3 \
             outputs/idxfit/ocean_p0 outputs/idxfit/ocean_p1 outputs/idxfit/ocean_p2 outputs/idxfit/ocean_p3; do
  ph=$(basename $cache)
  ls outputs/idxfit/submit/*mhllrauto*ghgsep1_n2187*/$ph/pred_land.npz >/dev/null 2>&1 && { echo "SKIP $ph"; continue; }
  done_ok=0
  for chunk in 11 6 4; do
    gate
    log=outputs/idxfit/logs/mhllr_submit_${ph}_c${chunk}.log
    if uv run python scripts/run_idxfit.py --mode submit --fold ssp245 --cache $cache "${COMMON[@]}" \
        --n-real 2187 --seed 0 --gpu-gb 12 --render-chunk $chunk > $log 2>&1; then
      echo "$(date +%H:%M) OK $ph chunk $chunk"; done_ok=1; break
    elif grep -q "OutOfMemoryError" $log; then echo "OOM $ph chunk $chunk, retrying smaller"
    else echo "ABORT $ph: non-OOM failure, see $log"; exit 1; fi
  done
  [ $done_ok = 1 ] || { echo "ABORT $ph: OOM at every chunk size"; exit 1; }
done
NAME=$(basename $(ls -d outputs/idxfit/submit/*mhllrauto*ghgsep1_n2187* | head -1))
uv run python scripts/idxfit_submit.py --name $NAME --ocean --compare $REF > outputs/idxfit/logs/mhllr_submit_assemble.log 2>&1 \
  && echo "ASSEMBLED $NAME" || { echo "ABORT assemble, see outputs/idxfit/logs/mhllr_submit_assemble.log"; exit 1; }
echo QUEUE_DONE
