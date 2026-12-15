#!/bin/bash
# 2026-12-13 05:32: _inz1_ep100 seed 1 — pairs with s0 (−0.1670) to compare against the _inz1_ep60 3-seed mean −0.1657 (sd 0.0073).
cd /home/babi/projects/ClimX-2026
arm="--gen-noise 1 --gen-epochs 100 --seed 1"
for cmd in train eval; do
  systemd-run --user --scope --unit="climx-argen-inz1ep100-s1-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
    env OMP_NUM_THREADS=8 nice -n 5 \
    uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
    > "outputs/tformer/logs/argen_inz1ep100_s1_${cmd}_ssp126.log" 2>&1 || { echo "$(date) $cmd failed"; exit 1; }
done
