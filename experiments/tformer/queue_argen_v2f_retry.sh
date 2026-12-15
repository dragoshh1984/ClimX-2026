#!/usr/bin/env bash
# 2026-12-10 00:58: retry argen v2f (OOM'd 22:00 next to idxfit/pool jobs). idxfit has GPU priority:
# start only when >= 26 GB GPU free on two checks 10 min apart (i.e. idxfit idle).
set -u
cd /home/babi/projects/ClimX-2026
free_gb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
while :; do
  if [ "$(free_gb)" -ge 26 ]; then sleep 600; [ "$(free_gb)" -ge 26 ] && break; fi
  sleep 120
done
arm="--gen-noise 0.3 --gen-ss 0.5 --gen-hidden 256 --gen-skip --gen-doyh 4 --gen-epochs 60"; tag=$(echo "$arm" | tr -d ' -')
rm -rf outputs/tformer/runs/argen_region_inz0.3_ss0.5_hid256_skip_doyh4_ep60_s0
for cmd in train eval; do
  systemd-run --user --scope --unit="climx-argen2r2-${cmd}-v2f" -p MemoryHigh=100G -p MemoryMax=120G \
    env OMP_NUM_THREADS=8 nice -n 5 \
    uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
    > "outputs/tformer/logs/argen2r2_${tag}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) v2f $cmd failed"; exit 1; }
  echo "$(date) v2f $cmd done"
done
