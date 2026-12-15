#!/usr/bin/env bash
# 2026-12-06: ssp585 prc/rt ablations, run after the ssp126 ablation lane finishes (three analog lanes pushed load to 34).
set -u
cd /home/babi/projects/ClimX-2026
while pgrep -f "bash experiments/tformer/queue_analog_ablate126.sh" >/dev/null; do sleep 60; done
for arm in "prc --pr-center 0.85" "rt --resid-tau 6"; do
  tag=${arm%% *}; args=${arm#* }
  systemd-run --user --scope --unit=climx-anaabl-$tag-ssp585 -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold ssp585 --gmt twobox-sm21 --workers 11 $args \
    > outputs/tformer/logs/ablate_analog_${tag}_ssp585.log 2>&1
done
