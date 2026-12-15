#!/usr/bin/env bash
# 2026-12-08 12:30: argen v3 — input-noise follow-ups after v2b (_inz1 −0.1739 vs −0.3700). ssp126 screen.
# Waits for each queue_argen_v2.sh lane to finish, then runs its v3 arm in that lane.  Usage: queue_argen_v3.sh <lane 0|1>
set -u
while [ -f /tmp/claude-1000/s/462485433618/scratchpad/idxfit_gpu.lock ]; do sleep 60; done   # 2026-12-09: idxfit has GPU priority (user)
cd /home/babi/projects/ClimX-2026
LANE=$1
ARMS=("--gen-noise 2" "--gen-noise 1 --gen-epochs 60")
arm=${ARMS[$LANE]}
while pgrep -f "queue_argen_v2.sh $LANE 2" >/dev/null; do sleep 60; done
tag=$(echo "$arm" | tr -d ' -')
for cmd in train eval; do
  systemd-run --user --scope --unit="climx-argen3-${cmd}-${tag}" -p MemoryHigh=100G -p MemoryMax=120G \
    env OMP_NUM_THREADS=8 nice -n 5 \
    uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
    > "outputs/tformer/logs/argen3_${tag}_${cmd}_ssp126.log" 2>&1 || { echo "$(date) $arm $cmd failed"; exit 1; }
  echo "$(date) arm '$arm' $cmd done"
done
