#!/bin/bash
# argen v4b/v4c (2026-12-12 19:55): v4a (v2f arch + inz1) −0.1978 lost to plain _inz1_ep60 −0.1573 → hid256/skip/doyh/ss hurt.
# Iterate on the plain arch: v4b noise 0.5 @ep60 (inz1 lag1 0.42, inz2 0.27 — less noise may keep persistence),
# v4c inz1 @ep100 (inz1_ep60 E*=54–57, near the horizon end).
cd /home/babi/projects/ClimX-2026
for arm in "--gen-noise 0.5 --gen-epochs 60" "--gen-noise 1 --gen-epochs 100"; do
  tag=$(echo "$arm" | tr -d ' -'); short=$(echo "$tag" | md5sum | cut -c1-6)
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-argen4-${short}-${cmd}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
      > "outputs/tformer/logs/argen4_${tag}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) $tag $cmd failed"; break; }
  done
done
