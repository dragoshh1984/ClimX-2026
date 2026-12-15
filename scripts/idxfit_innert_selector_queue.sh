#!/usr/bin/env bash
# Selector test (2026-12-11): does 'inner-T' (fit on historical + both training SSPs truncated at 2070, validate 2071-2100 of
# each; `--inner-t 2070`, output outputs/idxfit/inner_t2070/) rank existing v13-stack arms like the held-out 729 runs do,
# better than the current inner tasks (fit one SSP, validate the other; outputs/idxfit/inner_prq/)?
# Jobs: inner-T for v13 + every arm x fold with a held-out 729 result; the current inner for the arms that lack it.
# Lanes: run this script N times in parallel (coordinator 18:20: 2 lanes); each job is claimed atomically (mkdir under
# outputs/idxfit/logs/innert_claim/), 8.2 GB free-GPU gate and a 1-min load gate (< 18) per launch, 4 threads per job, 8 GB cap,
# retried on failure. A job is done when its marker exists or any of its logs says "inner done".
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
declare -A RCFG=([ssp126]=h128l2r8p3w0.0001s0.3 [ssp370]=h128l2r8p3w0.0001s1 [ssp585]=h128l2r8p3w0.0001s1)
mkdir -p outputs/idxfit/logs/innert_done outputs/idxfit/logs/innert_claim
T="--inner-t 2070 --out-root outputs/idxfit/inner_t2070"
C="--out-root outputs/idxfit/inner_prq"
JOBS=(
 "T|ssp126|base|" "T|ssp585|base|"
 "T|ssp126|sutrfloor|--sutr-floor" "T|ssp370|sutrfloor|--sutr-floor" "T|ssp585|sutrfloor|--sutr-floor"
 "T|ssp126|prqlam1|--prq-lam 1" "T|ssp370|prqlam1|--prq-lam 1" "T|ssp585|prqlam1|--prq-lam 1" "T|ssp370|prqlam3|--prq-lam 3"
 "T|ssp370|ghgsep10|--ghg-sep 10" "T|ssp126|ghgsep1|--ghg-sep 1" "T|ssp585|ghgsep1|--ghg-sep 1"
 "T|ssp370|lfeofs3x0.5|--lf-eof 3 --lf-eof-src ssp --lf-eof-s 0.5" "T|ssp585|lfeofs1x0.5|--lf-eof 1 --lf-eof-src ssp --lf-eof-s 0.5"
 "T|ssp370|scnu0.01|--scen-nu 0.01" "T|ssp585|scnu0.3|--scen-nu 0.3" "T|ssp126|scnu3|--scen-nu 3"
 "T|ssp126|scnuw3|--scen-nu 3 --scen-nu-warm" "T|ssp370|scnuw3|--scen-nu 3 --scen-nu-warm" "T|ssp585|scnuw3|--scen-nu 3 --scen-nu-warm"
 "T|ssp126|dtraero0.3|--dtr-aer 0.3 --dtr-aer-mode own" "T|ssp585|dtraerr0.3|--dtr-aer 0.3 --dtr-aer-mode reg"
 "T|ssp126|dtraerr1|--dtr-aer 1 --dtr-aer-mode reg" "T|ssp585|dtraerw0.3|--dtr-aer 0.3 --dtr-aer-mode warp"
 "T|ssp126|dtraerx1|--dtr-aer 1 --dtr-aer-mode res" "T|ssp585|dtraerx1|--dtr-aer 1 --dtr-aer-mode res" "T|ssp585|dtrpen30|--dtr-pen 30"
 "C|ssp126|sutrfloor|--sutr-floor" "C|ssp370|sutrfloor|--sutr-floor" "C|ssp585|sutrfloor|--sutr-floor" "C|ssp370|prqlam3|--prq-lam 3"
 "C|ssp370|ghgsep10|--ghg-sep 10" "C|ssp126|ghgsep1|--ghg-sep 1" "C|ssp585|ghgsep1|--ghg-sep 1"
)
for attempt in 1 2 3 4; do
for j in "${JOBS[@]}"; do
  IFS='|' read -r sel f code flags <<< "$j"
  done_f=outputs/idxfit/logs/innert_done/${sel}_${f}_${code}
  [ -f $done_f ] && continue
  if grep -qs "inner done" outputs/idxfit/logs/innert_${sel}_${f}_${code}_a*.log; then touch $done_f; continue; fi
  claim=outputs/idxfit/logs/innert_claim/${sel}_${f}_${code}
  mkdir $claim 2>/dev/null || continue          # another lane has it
  case "$flags" in *--prq-lam*) lam="";; *) lam="--prq-lam 0.3";; esac
  root=$T; [ "$sel" = C ] && root=$C
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ] && \
        awk '{exit !($1 < 18)}' /proc/loadavg; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode inner --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --resp-cfg ${RCFG[$f]} --prq-prior pool $lam $flags $root \
    --inner-real 121 --inner-amps 0.9 --seed 0 --gpu-gb 8 --render-chunk 4 > outputs/idxfit/logs/innert_${sel}_${f}_${code}_a${attempt}.log 2>&1 \
    && { touch $done_f; echo "OK $sel $f $code"; } || { echo "FAIL $sel $f $code a$attempt"; rmdir $claim; }
done; done
echo QUEUE_DONE
