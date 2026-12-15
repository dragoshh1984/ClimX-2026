#!/usr/bin/env bash
# ANALYSIS ONLY: best pipeline with the TRUE 21-y GMT in place of Ghat for the held-out key (perfect-GMT-emulator ceiling), 3 folds.
cd /home/babi/projects/ClimX-2026
for f in ssp126 ssp370 ssp585; do
  while systemctl --user list-units --plain --no-legend 'climx-*' | grep -q .; do sleep 60; done
  echo "[$(date +%T)] start $f" >> outputs/tformer/logs/ogmt.log
  systemd-run --user --scope --unit=climx-ogmt-$f -p MemoryHigh=120G -p MemoryMax=140G \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $f --shift "g+g2+gslow+co2+gaer+aer" \
    --cal364 --oracle-gmt --workers 14 > outputs/tformer/logs/ogmt_$f.log 2>&1
  echo "[$(date +%T)] $f: $(grep -h 'oracle-gmt:' outputs/tformer/logs/ogmt_$f.log) | $(tail -1 outputs/tformer/logs/ogmt_$f.log)" >> outputs/tformer/logs/ogmt.log
done
