#!/bin/bash
# 2026-12-13 10:15: argen v5b _inz1_ann_nfl0.5_ep60 — anneal input noise 1 -> 0.5 (not 0).
# v5 (anneal to 0) s0 = -0.3179: lag-1 restored (0.74 vs data 0.76) but sampled sd 1.19 vs data 1.03 (overdispersed rollouts).
# Constant inz1: sd 0.86, lag1 0.42. A floor should sit between. Starts after queue_argen_ann.sh (v5 s1) finishes.
cd /home/babi/projects/ClimX-2026
while pgrep -f queue_argen_ann.sh >/dev/null; do sleep 60; done
seed=0
arm="--gen-noise 1 --gen-noise-anneal --gen-noise-floor 0.5 --gen-epochs 60 --seed $seed"
for cmd in train eval; do
  systemd-run --user --scope --unit="climx-argen-inz1annfl05-s${seed}-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
    env OMP_NUM_THREADS=8 nice -n 5 \
    uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
    > "outputs/tformer/logs/argen_inz1annfl05_s${seed}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) $cmd failed"; break; }
done
