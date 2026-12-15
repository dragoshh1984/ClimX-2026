#!/usr/bin/env bash
# Build (NOT submit) the full-res submission file for the three-box GMT arm, after the heavy slot frees up.
# One memory-capped scope; 8 workers (peak unmeasured for the builder; the LOSO eval peaked 36.6 GB at 8).
set -u
cd "$(dirname "$0")/.."
LOG=outputs/tformer/logs/screen.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
while [ -n "$(systemctl --user list-units --plain --no-legend 'climx-*')" ]; do sleep 60; done
log "start build gmt3 submission file (no upload)"
systemd-run --user --scope --unit=climx-build-gmt3 -p MemoryHigh=120G -p MemoryMax=140G \
  uv run python scripts/tformer_submit.py --family qdm --variant region --shift "g+g2+gslow+co2+gaer+aer" --shift-lam 30 \
  --cal364 --gmt-taus 2,20,1000 --workers 8 > outputs/tformer/logs/submit_gmt3.log 2>&1 \
  && log "built gmt3 submission: $(ls outputs/tformer/submit/*gmt3box*/submission_*.parquet 2>/dev/null)" \
  || log "FAILED build gmt3 submission"
