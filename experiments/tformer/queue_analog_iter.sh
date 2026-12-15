#!/usr/bin/env bash
# 2026-12-05: analog v2 iteration screens on SSP1-2.6 after the v2 SSP5-8.5 screen: full-strength pr change (qs1),
# full temperature shift (ts1). One at a time, memory-capped.
set -u
cd /home/babi/projects/ClimX-2026
while pgrep -f queue_analog_hyb.sh >/dev/null; do sleep 60; done
for extra in "--q-strength 1.0" "--t-shrink 1.0"; do
  tag=$(echo "$extra" | tr -d ' -' | tr '.' 'p')
  systemd-run --user --scope --unit=climx-analog-$tag -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold ssp126 --gmt twobox-sm21 --workers 14 $extra \
    > outputs/tformer/logs/screen_analog_gtb21_${tag}_ssp126.log 2>&1
done
