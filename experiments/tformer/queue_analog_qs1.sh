#!/usr/bin/env bash
# 2026-12-06: paused qs1 screen, SSP5-8.5 after the running SSP3-7.0.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-analog-qstrength1p0-370.scope; do sleep 60; done
systemd-run --user --scope --unit=climx-analog-qstrength1p0-585 -p MemoryHigh=60G -p MemoryMax=72G \
  uv run python scripts/run_analog.py eval --fold ssp585 --gmt twobox-sm21 --workers 10 --q-strength 1.0 \
  > outputs/tformer/logs/screen_analog_gtb21_qstrength1p0_ssp585.log 2>&1
