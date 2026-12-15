#!/usr/bin/env bash
# Selector test v2 (2026-12-11, 10-y gap: fit <= 2060, validate 2071-2100; non-DTR pairs only). Selector test (2026-12-11): does 'inner-T' (fit on historical + both training SSPs truncated at 2070, validate 2071-2100 of
# each; `--inner-t 2070`, output outputs/idxfit/inner_t2070/) rank existing v13-stack arms like the held-out 729 runs do,
# better than the current inner tasks (fit one SSP, validate the other; outputs/idxfit/inner_prq/)?
# Jobs: inner-T for v13 + every arm x fold with a held-out 729 result; the current inner for the arms that lack it.
# Lanes: run this script N times in parallel (coordinator 18:20: 2 lanes); each job is claimed atomically (mkdir under
# outputs/idxfit/logs/innertg_claim/), 8.2 GB free-GPU gate and a 1-min load gate (< 22; coordinator 19:50, one lane) per launch, 4 threads per job, 8 GB cap,
# retried on failure. A job is done when its marker exists or any of its logs says "inner done".
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
declare -A RCFG=([ssp126]=h128l2r8p3w0.0001s0.3 [ssp370]=h128l2r8p3w0.0001s1 [ssp585]=h128l2r8p3w0.0001s1)
mkdir -p outputs/idxfit/logs/innertg_done outputs/idxfit/logs/innertg_claim
T="--inner-t 2060 --inner-t-gap 10 --out-root outputs/idxfit/inner_t2060g10"
C="--out-root outputs/idxfit/inner_prq"
JOBS=(
 "T|ssp370|base|" "T|ssp126|base|" "T|ssp585|base|"
 "T|ssp126|sutrfloor|--sutr-floor" "T|ssp370|sutrfloor|--sutr-floor" "T|ssp585|sutrfloor|--sutr-floor"
 "T|ssp126|prqlam1|--prq-lam 1" "T|ssp370|prqlam1|--prq-lam 1" "T|ssp585|prqlam1|--prq-lam 1" "T|ssp370|prqlam3|--prq-lam 3"
 "T|ssp370|ghgsep10|--ghg-sep 10" "T|ssp126|ghgsep1|--ghg-sep 1" "T|ssp585|ghgsep1|--ghg-sep 1"
 "T|ssp370|lfeofs3x0.5|--lf-eof 3 --lf-eof-src ssp --lf-eof-s 0.5" "T|ssp585|lfeofs1x0.5|--lf-eof 1 --lf-eof-src ssp --lf-eof-s 0.5"
 "T|ssp370|scnu0.01|--scen-nu 0.01" "T|ssp585|scnu0.3|--scen-nu 0.3" "T|ssp126|scnu3|--scen-nu 3"
 "T|ssp126|scnuw3|--scen-nu 3 --scen-nu-warm" "T|ssp370|scnuw3|--scen-nu 3 --scen-nu-warm" "T|ssp585|scnuw3|--scen-nu 3 --scen-nu-warm"
)
for attempt in 1 2 3 4; do
for j in "${JOBS[@]}"; do
  IFS='|' read -r sel f code flags <<< "$j"
  done_f=outputs/idxfit/logs/innertg_done/${sel}_${f}_${code}
  [ -f $done_f ] && continue
  if grep -qs "inner done" outputs/idxfit/logs/innertg_${sel}_${f}_${code}_a*.log; then touch $done_f; continue; fi
  claim=outputs/idxfit/logs/innertg_claim/${sel}_${f}_${code}
  mkdir $claim 2>/dev/null || continue          # another lane has it
  case "$flags" in *--prq-lam*) lam="";; *) lam="--prq-lam 0.3";; esac
  root=$T; [ "$sel" = C ] && root=$C
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8200 ] && \
        awk '{exit !($1 < 22)}' /proc/loadavg; do sleep 30; done
  uv run python scripts/run_idxfit.py --mode inner --fold $f --spec g+g2+gslow+co2+gaer+aer --pen 10 --bank-start 1950 --bank-q \
    --h 1 --kernel warp --anchor month --amp msb --pr-warp qd --pr-strength 0.8 --pr-center 0.5 --pr-extra 0.3 --pr-draw-h 0.2 \
    --gsl-floor --resp poolshr --resp-cfg ${RCFG[$f]} --prq-prior pool $lam $flags $root \
    --inner-real 121 --inner-amps 0.9 --seed 0 --gpu-gb 8 --render-chunk 4 > outputs/idxfit/logs/innertg_${sel}_${f}_${code}_a${attempt}.log 2>&1 \
    && { touch $done_f; echo "OK $sel $f $code"; } || { echo "FAIL $sel $f $code a$attempt"; rmdir $claim; }
done; done
echo QUEUE_DONE
