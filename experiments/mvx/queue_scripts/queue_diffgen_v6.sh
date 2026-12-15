#!/usr/bin/env bash
# diffgen v6: wider U-Net (width 96), dropout 0.2, 40 epochs; R=32 eval vs v5 R=32 (0.0234). Log: diffgen.log
cd /home/babi/projects/ClimX-2026
L=outputs/tformer/logs/diffgen.log; f=ssp126
echo "[$(date +%T)] v6 train $f (u96)" >> $L
systemd-run --user --scope --unit=climx-diffgen6-train-$f -p MemoryHigh=60G -p MemoryMax=70G \
  uv run python scripts/run_diffgen.py train --fold $f --width 96 --dropout 0.2 --epochs 40 > outputs/tformer/logs/diffgen6_train_$f.log 2>&1 || { echo "[$(date +%T)] FAILED v6 train" >> $L; exit 1; }
echo "[$(date +%T)] $(grep 'done:' outputs/tformer/logs/diffgen6_train_$f.log)" >> $L
systemd-run --user --scope --unit=climx-diffgen6-eval-$f -p MemoryHigh=70G -p MemoryMax=80G \
  uv run python scripts/run_diffgen.py eval --fold $f --width 96 --dropout 0.2 --epochs 40 --workers 12 > outputs/tformer/logs/diffgen6_eval_$f.log 2>&1 || { echo "[$(date +%T)] FAILED v6 eval" >> $L; exit 1; }
echo "[$(date +%T)] $(grep -h 'qdmshift_cal364_s0 ' outputs/tformer/logs/diffgen6_eval_$f.log | tr '\n' ' ') (v5 R=32 bar 0.0234)" >> $L
