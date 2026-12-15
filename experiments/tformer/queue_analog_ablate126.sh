#!/usr/bin/env bash
# 2026-12-06: ssp126 single-knob ablations (wtau, prc, rt) after the rt ssp370 run; replaces the ssp126 half of
# queue_analog_ablate.sh (hf inert, same launched separately).
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-anaabl-rt-ssp370.scope; do sleep 60; done
for arm in "wtau --w-tau 2.8" "prc --pr-center 0.85" "rt --resid-tau 6"; do
  tag=${arm%% *}; args=${arm#* }
  systemd-run --user --scope --unit=climx-anaabl-$tag-ssp126 -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold ssp126 --gmt twobox-sm21 --workers 11 $args \
    > outputs/tformer/logs/ablate_analog_${tag}_ssp126.log 2>&1
done
