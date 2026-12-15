#!/bin/bash
# argen seed-noise control (2026-12-13 02:05): every argen comparison so far is single-seed s0; arm deltas are
# 0.01–0.04. Rerun the best arm _inz1_ep60 at seeds 1 and 2 to measure the noise floor before iterating further.
cd /home/babi/projects/ClimX-2026
for seed in 1 2; do
  arm="--gen-noise 1 --gen-epochs 60 --seed $seed"
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-argen-inz1ep60-s${seed}-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
      > "outputs/tformer/logs/argen_inz1ep60_s${seed}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) s$seed $cmd failed"; break; }
  done
done
