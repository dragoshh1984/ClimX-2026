#!/usr/bin/env bash
# Queue for the 8 transformer solutions (2 families x 4 map-query variants) x 3 LOSO folds.
# Two lanes run in parallel: qdm (short GPU training, CPU-heavy rendering) and gen (longer GPU
# training + sampling). Each step is skipped when its output exists, so the queue can be re-run
# after a crash or after editing this file. Edit the VARIANTS / FOLDS lists to reorder or drop work.
#
# Usage: nohup bash scripts/tformer_queue.sh > outputs/tformer/logs/queue.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
VARIANTS=(region anchor cell hier)
FOLDS=(ssp370 ssp126 ssp585)
SEED=0
WORKERS=14
LOGS=outputs/tformer/logs
mkdir -p "$LOGS"

lane() {
  local family=$1 name
  for v in "${VARIANTS[@]}"; do
    if [ "$family" = qdm ]; then name="pangolin_qdm_${v}_s${SEED}"; else name="argen_${v}_s${SEED}"; fi
    for f in "${FOLDS[@]}"; do
      local dir="outputs/tformer/runs/$name/$f"
      if [ ! -f "$dir/model.pt" ]; then
        echo "[$(date +%T)] $family train $name $f"
        uv run python scripts/run_tformer.py train --family "$family" --variant "$v" --fold "$f" \
          --seed "$SEED" > "$LOGS/${name}_${f}_train.log" 2>&1 || { echo "[$(date +%T)] FAILED train $name $f"; continue; }
      fi
      if [ ! -f "$dir/score_$f.json" ]; then
        echo "[$(date +%T)] $family eval $name $f"
        uv run python scripts/run_tformer.py eval --family "$family" --variant "$v" --fold "$f" \
          --seed "$SEED" --workers "$WORKERS" > "$LOGS/${name}_${f}_eval.log" 2>&1 || { echo "[$(date +%T)] FAILED eval $name $f"; continue; }
        tail -1 "$LOGS/${name}_${f}_eval.log"
        uv run python scripts/tformer_results.py > /dev/null 2>&1 || echo "[$(date +%T)] results table failed"
      fi
    done
  done
  echo "[$(date +%T)] lane $family done"
}

lane qdm &
lane gen &
wait
uv run python scripts/tformer_results.py
echo "[$(date +%T)] queue done"
