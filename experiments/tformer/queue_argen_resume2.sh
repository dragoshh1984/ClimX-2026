#!/usr/bin/env bash
# 2026-12-09 12:20: rerun the argen arms stopped for idxfit GPU priority, one at a time (leaves ~15 GB GPU for idxfit).
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-argen3-eval-gennoise2.scope; do sleep 60; done   # one argen job on the GPU at a time (idxfit needs ~14 GB)
ARMS=("--gen-noise 1 --gen-epochs 60" "--gen-noise 0.3 --gen-ss 0.5 --gen-hidden 256 --gen-skip --gen-doyh 4 --gen-epochs 60")
PFX=(argen3 argen2)
for i in 0 1; do
  arm=${ARMS[$i]}; tag=$(echo "$arm" | tr -d ' -')
  rm -rf outputs/tformer/runs/argen_region_$(echo "$arm" | sed 's/--gen-noise /inz/;s/ --gen-epochs /_ep/;s/ --gen-ss /_ss/;s/ --gen-hidden /_hid/;s/ --gen-skip/_skip/;s/ --gen-doyh /_doyh/')_s0
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-${PFX[$i]}r-${cmd}-${tag}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
      > "outputs/tformer/logs/${PFX[$i]}_${tag}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) $arm $cmd failed"; break; }
    echo "$(date) arm '$arm' $cmd done"
  done
done
