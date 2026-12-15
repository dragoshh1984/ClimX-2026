#!/bin/bash
# 2026-12-13 08:15: argen v5 _inz1_ann_ep60 — input noise sd 1 annealed linearly to 0 over 60 epochs
# (ITERATE 2026-12-07 note: noise fixes the cold bias but costs persistence; annealing should relearn lag-1).
# Two seeds (argen seed sd 0.0073) vs _inz1_ep60 3-seed mean −0.1657.
cd /home/babi/projects/ClimX-2026
for seed in 0 1; do
  arm="--gen-noise 1 --gen-noise-anneal --gen-epochs 60 --seed $seed"
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-argen-inz1ann-s${seed}-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
      > "outputs/tformer/logs/argen_inz1ann_s${seed}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) s$seed $cmd failed"; break; }
  done
done
