#!/usr/bin/env bash
# 2026-12-06: analog v3b = v2 + same-share 0 (same-tau irrelevant at share 0; kept 4 as in v3a), 3 folds.
set -u
cd /home/babi/projects/ClimX-2026
for f in ssp370 ssp126 ssp585; do
  systemd-run --user --scope --unit=climx-anav3b-$f -p MemoryHigh=60G -p MemoryMax=72G \
    uv run python scripts/run_analog.py eval --fold $f --gmt twobox-sm21 --workers 11 --same-share 0 --same-tau 4 \
    > outputs/tformer/logs/ablate_analog_same0_$f.log 2>&1
done
