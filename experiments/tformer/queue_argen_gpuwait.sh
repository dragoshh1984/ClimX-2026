#!/bin/bash
# 2026-12-13 10:55: GPU was at 30/32 GB with idxfit #3 renders (run_idxfit on cuda) + argen v5 s1 (14 GB) -> stopped argen to protect
# the held-out idxfit renders. Resume argen when GPU memory used stays < 10 GB for 5 consecutive minutes:
# v5b _inz1_ann_nfl0.5_ep60 s0 first (new information), then v5 _inz1_ann_ep60 s1 (replicate, restarted from scratch).
cd /home/babi/projects/ClimX-2026
ok=0
while [ $ok -lt 5 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "$used" -lt 10000 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 60
done
run() {  # $1 unit tag, $2 log tag, rest = arm args
  local u=$1 l=$2; shift 2
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-argen-${u}-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 "$@" \
      > "outputs/tformer/logs/argen_${l}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) $u $cmd failed"; return 1; }
  done
}
run inz1annfl05-s0 inz1annfl05_s0 --gen-noise 1 --gen-noise-anneal --gen-noise-floor 0.5 --gen-epochs 60 --seed 0
run inz1ann-s1r inz1ann_s1 --gen-noise 1 --gen-noise-anneal --gen-epochs 60 --seed 1
