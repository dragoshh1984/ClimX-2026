#!/bin/bash
# 2026-12-13 14:45: argen v5b _inz1_ann_nfl0.5_ep60 s0 = -0.1532 vs _inz1_ep60 3-seed mean -0.1657 (+0.0125, ~1.7 seed sd 0.0073).
# Seeds 1 and 2 to decide. Starts after queue_argen_gpuwait.sh (v5 s1 replicate) finishes.
cd /home/babi/projects/ClimX-2026
while pgrep -f queue_argen_gpuwait.sh >/dev/null; do sleep 60; done
for seed in 1 2; do
  arm="--gen-noise 1 --gen-noise-anneal --gen-noise-floor 0.5 --gen-epochs 60 --seed $seed"
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-argen-inz1annfl05-s${seed}-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
      > "outputs/tformer/logs/argen_inz1annfl05_s${seed}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) s$seed $cmd failed"; break; }
  done
done
