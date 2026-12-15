#!/usr/bin/env bash
# Memory: 2 lanes x 8 workers (15/lane unmeasured; the box OOMed on 2026-11-26). Launch inside
#   systemd-run --user --scope -p MemoryMax=150G.
# Three-box GMT emulator (taus 2, 20, 1000 y) under the reference arm pangolin_qdm_shift_<full set>_cal364.
# Motivation (2026-11-26): held-out GMT RMSE vs 21-y smoothed truth 0.101 -> 0.086 K (better on every fold; the
# 2015-34 cold bias on ssp126 -0.08 -> 0.00 K). Ghat changes everywhere (shift predictors + donor kernel).
# Waits for the wgen queue. 3 LOSO folds, 2 lanes. Resumable.
set -u
cd "$(dirname "$0")/.."
SPEC="g+g2+gslow+co2+gaer+aer"
LOG=outputs/tformer/logs/gmt3.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
until grep -q "wgen done" outputs/tformer/logs/wgen.log 2>/dev/null; do sleep 60; done
NAME="pangolin_qdm_shift_${SPEC//+/-}_gmt3box2-20-1000_cal364_s0"
one() {
  local f=$1
  [ -f "outputs/tformer/runs/$NAME/$f/score_$f.json" ] && return
  log "eval $NAME $f"
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$SPEC" --cal364 \
    --gmt-taus 2,20,1000 --workers 8 > "outputs/tformer/logs/gmt3_${NAME}_$f.log" 2>&1 \
    || { log "FAILED $NAME $f"; return; }
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/gmt3_${NAME}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
}
(one ssp370; one ssp585) & (one ssp126) & wait
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "gmt3 done"
