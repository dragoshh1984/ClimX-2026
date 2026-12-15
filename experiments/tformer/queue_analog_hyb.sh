#!/usr/bin/env bash
# 2026-12-05: field-level hybrid screen (temperature from the submitted arm, pr from analog). analog v2a (twobox-sm21 Ĝ)
# on all three folds, one at a time, memory-capped. Hybrid scores computed afterwards by scripts in experiments/tformer/analysis.
set -u
cd /home/babi/projects/ClimX-2026
for f in ssp126 ssp370 ssp585; do
  n=analog_lap1.5_n160_ms_gtb21_cal364_s0
  [ -f outputs/tformer/runs/$n/$f/score_$f.json ] && continue
  systemd-run --user --scope --unit=climx-analogtb-$f -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold $f --gmt twobox-sm21 --workers 14 \
    > outputs/tformer/logs/screen_${n}_$f.log 2>&1
done
