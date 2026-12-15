#!/usr/bin/env bash
# Follow-up queue: `pangolin_qdm_<q>_resid` arms (network predicts the residual of a linear
# quantile-on-Ghat pattern). Waits until the main queue's qdm lane is done, so at most one qdm
# eval runs at a time next to the gen lane. Resumable like tformer_queue.sh.
# Usage: nohup bash scripts/tformer_queue_resid.sh > outputs/tformer/logs/queue_resid.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
VARIANTS=(region anchor cell hier)
FOLDS=(ssp370 ssp126 ssp585)
SEED=0
WORKERS=14
LOGS=outputs/tformer/logs
until grep -q "lane qdm done" "$LOGS/queue.log"; do sleep 60; done
for v in "${VARIANTS[@]}"; do
  name="pangolin_qdm_${v}_resid_s${SEED}"
  for f in "${FOLDS[@]}"; do
    dir="outputs/tformer/runs/$name/$f"
    if [ ! -f "$dir/model.pt" ]; then
      echo "[$(date +%T)] qdm-resid train $name $f"
      uv run python scripts/run_tformer.py train --family qdm --resid --variant "$v" --fold "$f" --seed "$SEED" \
        > "$LOGS/${name}_${f}_train.log" 2>&1 || { echo "[$(date +%T)] FAILED train $name $f"; continue; }
    fi
    if [ ! -f "$dir/score_$f.json" ]; then
      echo "[$(date +%T)] qdm-resid eval $name $f"
      uv run python scripts/run_tformer.py eval --family qdm --resid --variant "$v" --fold "$f" --seed "$SEED" \
        --workers "$WORKERS" > "$LOGS/${name}_${f}_eval.log" 2>&1 || { echo "[$(date +%T)] FAILED eval $name $f"; continue; }
      tail -1 "$LOGS/${name}_${f}_eval.log"
      uv run python scripts/tformer_results.py > /dev/null 2>&1 || echo "[$(date +%T)] results table failed"
    fi
  done
done
echo "[$(date +%T)] lane qdm-resid done"
