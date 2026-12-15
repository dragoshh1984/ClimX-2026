#!/usr/bin/env bash
# diffgen v1: train + eval on the screen fold (ssp126), memory-capped. Log: outputs/tformer/logs/diffgen.log
cd /home/babi/projects/ClimX-2026
L=outputs/tformer/logs/diffgen.log
f=${1:-ssp126}
echo "[$(date +%T)] train $f" >> $L
systemd-run --user --scope --unit=climx-diffgen3-train-$f -p MemoryHigh=60G -p MemoryMax=70G \
  uv run python scripts/run_diffgen.py train --fold $f --dropout 0.2 --epochs 15 > outputs/tformer/logs/diffgen3_train_$f.log 2>&1 || { echo "[$(date +%T)] FAILED train $f" >> $L; exit 1; }
echo "[$(date +%T)] $(grep 'done:' outputs/tformer/logs/diffgen3_train_$f.log)" >> $L
systemd-run --user --scope --unit=climx-diffgen3-eval-$f -p MemoryHigh=70G -p MemoryMax=80G \
  uv run python scripts/run_diffgen.py eval --fold $f --dropout 0.2 --epochs 15 --workers 12 > outputs/tformer/logs/diffgen3_eval_$f.log 2>&1 || { echo "[$(date +%T)] FAILED eval $f" >> $L; exit 1; }
echo "[$(date +%T)] $(grep -h 'qdmshift_cal364_s0 \|R->inf' outputs/tformer/logs/diffgen3_eval_$f.log | tr '\n' ' ')" >> $L
