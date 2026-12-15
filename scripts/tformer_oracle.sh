#!/usr/bin/env bash
# ANALYSIS ONLY: QDM with the true held-out quantiles (forced-response ceiling). Never a submission.
# Resumable: a mode/fold with score_<fold>.json is skipped. Log: outputs/tformer/logs/oracle.log
set -u
cd "$(dirname "$0")/.."
for m in smooth21 raw fitg fitg2; do
  for f in ssp370 ssp585 ssp126; do
    out="outputs/tformer/oracle/pangolin_qdm_oracle_${m}_s0/$f"
    if [ -f "$out/score_$f.json" ]; then echo "[$(date +%T)] skip $m $f"; continue; fi
    echo "[$(date +%T)] oracle $m $f"
    uv run python scripts/run_tformer.py eval --family qdm --variant region --fold "$f" --oracle "$m" \
      --workers 14 > "outputs/tformer/logs/oracle_${m}_${f}.log" 2>&1 \
      && tail -n 1 "outputs/tformer/logs/oracle_${m}_${f}.log" || echo "[$(date +%T)] FAILED oracle $m $f"
  done
done
echo "[$(date +%T)] oracle done"
