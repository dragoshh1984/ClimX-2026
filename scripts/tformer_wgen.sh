#!/usr/bin/env bash
# Memory: 2 lanes x 7 workers (each wgen worker peaks ~7.5 GB; 15/lane OOMed the box on 2026-11-26). Launch inside
#   systemd-run --user --scope -p MemoryMax=150G so an overflow kills only this job. Seeds are per (seed, batch, chunk):
#   the worker count does not change the scores.
# Guide catalog rank 5: parametric stochastic weather generator (src/climx/wgen.py), 3 LOSO folds, 364-day 2100.
# Waits for the fixed-lambda IW queue (tformer_iwlam.sh); compare against pangolin_qdm_shift_..._cal364. Resumable.
set -u
cd "$(dirname "$0")/.."
LOG=outputs/tformer/logs/wgen.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
until grep -q "iwlam done" outputs/tformer/logs/iwlam.log 2>/dev/null; do sleep 60; done
NAME=wgen_ar3_markov_cal364_s0
one() {
  local f=$1
  [ -f "outputs/tformer/runs/$NAME/$f/score_$f.json" ] && return
  log "eval $NAME $f"
  uv run python scripts/run_wgen.py --fold "$f" --workers 7 > "outputs/tformer/logs/wgen_${NAME}_$f.log" 2>&1 \
    || { log "FAILED $NAME $f"; return; }
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/wgen_${NAME}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
}
(one ssp370; one ssp585) & (one ssp126) & wait
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "wgen done"
