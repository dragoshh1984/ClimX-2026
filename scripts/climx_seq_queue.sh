#!/usr/bin/env bash
# Sequential heavy-job queue (after the 2026-11-26 OOM freezes): ONE job at a time, each in its own systemd scope
# (MemoryHigh 120G, MemoryMax 140G) so an overflow kills only that job; resources.log watchdog stops climx-* units
# if MemAvailable < 25 GB. Measured: one wgen fold at 7 workers peaks ~83 GB -> two lanes in parallel do not fit.
# Order: wgen ssp126, ssp370, ssp585 (precipitation cap fix 2026-11-26 06:45), then the three-box GMT arm, 3 folds, 8 workers.
# Skips any (run, fold) that already has a score. Resumable.
set -u
cd "$(dirname "$0")/.."
LOG=outputs/tformer/logs/seq_queue.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
scoped() {  # scoped <unit> <cmd...>
  local unit=$1; shift
  systemd-run --user --scope --unit="climx-$unit" -p MemoryHigh=120G -p MemoryMax=140G "$@"
}
peak() { systemctl --user show "climx-$1.scope" -p MemoryPeak 2>/dev/null | awk -F= '{printf "%.1fG", $2/2^30}'; }
WG=wgen_ar3_markov_cal364_s0
for f in ssp126 ssp370 ssp585; do
  [ -f "outputs/tformer/runs/$WG/$f/score_$f.json" ] && continue
  log "start $WG $f"
  scoped "wgen-$f" uv run python scripts/run_wgen.py --fold "$f" --workers 7 > "outputs/tformer/logs/wgen_${WG}_$f.log" 2>&1 \
    || log "FAILED $WG $f (exit $?)"
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/wgen_${WG}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
done
echo "[$(date +%H:%M:%S)] wgen done" >> outputs/tformer/logs/wgen.log
SPEC="g+g2+gslow+co2+gaer+aer"
G3="pangolin_qdm_shift_${SPEC//+/-}_gmt3box2-20-1000_cal364_s0"
for f in ssp126 ssp370 ssp585; do
  [ -f "outputs/tformer/runs/$G3/$f/score_$f.json" ] && continue
  log "start $G3 $f"
  scoped "gmt3-$f" uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$SPEC" \
    --cal364 --gmt-taus 2,20,1000 --workers 8 > "outputs/tformer/logs/gmt3_${G3}_$f.log" 2>&1 \
    || log "FAILED $G3 $f (exit $?)"
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/gmt3_${G3}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
done
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "seq queue done"
