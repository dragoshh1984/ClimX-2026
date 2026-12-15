#!/usr/bin/env bash
# 2026-12-12 08:45: argen v4a = v2f architecture (hid256, skip, doyh4, ss0.5, ep60) with the winning noise inz1
# (v2f inz0.3 −0.1827 vs best _inz1_ep60 −0.1573: v2f's extras may help once noise is right).
set -u
cd /home/babi/projects/ClimX-2026
arm="--gen-noise 1 --gen-ss 0.5 --gen-hidden 256 --gen-skip --gen-doyh 4 --gen-epochs 60"; tag=$(echo "$arm" | tr -d ' -')
for cmd in train eval; do
  systemd-run --user --scope --unit="climx-argen4a-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
    env OMP_NUM_THREADS=8 nice -n 5 \
    uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
    > "outputs/tformer/logs/argen4a_${tag}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) v4a $cmd failed"; exit 1; }
  echo "$(date) v4a $cmd done"
done
