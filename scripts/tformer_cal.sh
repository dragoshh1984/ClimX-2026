#!/usr/bin/env bash
# After the render queue: confirm the 364-day-2100 calendar fix at the field level on the best forced-response
# model (pangolin_qdm_shift full set), all 3 folds, 2 lanes. Resumable.
set -u
cd "$(dirname "$0")/.."
SPEC="g+g2+gslow+co2+gaer+aer"
LOG=outputs/tformer/logs/cal.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
until grep -q "render done" outputs/tformer/logs/render.log 2>/dev/null; do sleep 60; done
NAME="pangolin_qdm_shift_${SPEC//+/-}_cal364_s0"
one() {
  local f=$1
  [ -f "outputs/tformer/runs/$NAME/$f/score_$f.json" ] && return
  log "eval $NAME $f"
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$SPEC" --cal364 \
    --workers 15 > "outputs/tformer/logs/cal_${NAME}_$f.log" 2>&1 || { log "FAILED $NAME $f"; return; }
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/cal_${NAME}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
}
(one ssp370; one ssp585) & (one ssp126) & wait
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "cal done"
