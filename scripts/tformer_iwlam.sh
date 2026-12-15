#!/usr/bin/env bash
# After tformer_iw.sh: importance-weighted shift ridge with lambda FIXED at 30 (the unweighted inner choice on 2/3
# folds), separating the effect of the weights from the weighted inner-task lambda choice. 3 folds, _cal364.
set -u
cd "$(dirname "$0")/.."
SPEC="g+g2+gslow+co2+gaer+aer"
LOG=outputs/tformer/logs/iwlam.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
until grep -q "iw done" outputs/tformer/logs/iw.log 2>/dev/null; do sleep 60; done
one() {
  local f=$1 a=$2 name="pangolin_qdm_shift_${SPEC//+/-}_iw-a${2}_lam30_cal364_s0"
  [ -f "outputs/tformer/runs/$name/$f/score_$f.json" ] && return
  log "eval $name $f"
  uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --shift "$SPEC" --iw "$a" \
    --shift-lam 30 --cal364 --workers 14 > "outputs/tformer/logs/iwlam_${name}_$f.log" 2>&1 || { log "FAILED $name $f"; return; }
  grep -h "pangolin [0-9.-]*)" "outputs/tformer/logs/iwlam_${name}_$f.log" | tail -1 | sed 's/^\[[0-9:]*\] //' | while read -r l; do log "$l"; done
}
(one ssp370 1; one ssp126 1; one ssp585 1) & (one ssp370 0.5; one ssp126 0.5; one ssp585 0.5) & wait
uv run python scripts/tformer_results.py >> "$LOG" 2>&1
log "iwlam done"
