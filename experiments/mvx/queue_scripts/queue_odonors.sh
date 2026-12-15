#!/usr/bin/env bash
# ANALYSIS ONLY: weather-layer ceiling (held-out run's own years 10-20 y away as donors), 3 folds, one at a time.
cd /home/babi/projects/ClimX-2026
for f in ssp126 ssp370 ssp585; do
  echo "[$(date +%T)] start $f" >> outputs/tformer/logs/odonors.log
  systemd-run --user --scope --unit=climx-odonors-$f -p MemoryHigh=120G -p MemoryMax=140G \
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold $f --shift "g+g2+gslow+co2+gaer+aer" \
    --cal364 --oracle-donors near10 --workers 7 > outputs/tformer/logs/odonors_$f.log 2>&1
  echo "[$(date +%T)] $f: $(tail -1 outputs/tformer/logs/odonors_$f.log)" >> outputs/tformer/logs/odonors.log
done
