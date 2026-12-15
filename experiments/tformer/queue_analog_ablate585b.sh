#!/usr/bin/env bash
# 2026-12-06: rest of the ssp585 single-knob ablations (same, prc, rt), held until the wtau ssp585 run and the
# _ampscmdx screen are done (load was 28 with three lanes on CPU; GPU down after the system update).
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-anaabl-same-ssp585.scope || systemctl --user is-active --quiet climx-ampd-ssp126.scope; do sleep 60; done
for arm in "prc --pr-center 0.85" "rt --resid-tau 6"; do
  tag=${arm%% *}; args=${arm#* }
  systemd-run --user --scope --unit=climx-anaabl-$tag-ssp585 -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold ssp585 --gmt twobox-sm21 --workers 11 $args \
    > outputs/tformer/logs/ablate_analog_${tag}_ssp585.log 2>&1
done
