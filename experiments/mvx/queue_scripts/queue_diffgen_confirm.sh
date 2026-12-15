#!/usr/bin/env bash
# After the ssp126 R=128 eval: if within 0.002 of qshift_cal364 (screen gate), train + R=128 eval on ssp370, ssp585 (one job at a time).
cd /home/babi/projects/ClimX-2026
L=outputs/tformer/logs/diffgen.log
N=diffgen_u64_do0.2_e60_k25_n128_qdmshift_cal364_s0
REF=pangolin_qdm_shift_g-g2-gslow-co2-gaer-aer_cal364_s0
sc() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['score'])" "outputs/tformer/runs/$1/$2/score_$2.json" 2>/dev/null; }
until [ -n "$(sc $N ssp126)" ]; do systemctl --user list-units --plain --no-legend 'climx-diffgen-r128*' | grep -q . || [ -n "$(sc $N ssp126)" ] || { sleep 120; [ -n "$(sc $N ssp126)" ] || { echo "[$(date +%T)] confirm: r128 ended without a score" >> $L; exit 1; }; }; sleep 60; done
s=$(sc $N ssp126); r=$(sc $REF ssp126)
if ! python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) - 0.002 else 1)" "$s" "$r"; then
  echo "[$(date +%T)] ITERATE diffgen r128 ssp126 $s vs ref $r (gate -0.002): no confirmation" >> $L; exit 0; fi
echo "[$(date +%T)] PASS screen diffgen r128 ssp126 $s vs ref $r -> confirming ssp370, ssp585" >> $L
for f in ssp370 ssp585; do
  [ -n "$(sc $N $f)" ] && continue
  while systemctl --user list-units --plain --no-legend 'climx-*' | grep -q .; do sleep 60; done
  echo "[$(date +%T)] train $f" >> $L
  systemd-run --user --scope --unit=climx-diffgen5-train-$f -p MemoryHigh=60G -p MemoryMax=70G \
    uv run python scripts/run_diffgen.py train --fold $f --dropout 0.2 --epochs 60 > outputs/tformer/logs/diffgen5_train_$f.log 2>&1 || { echo "[$(date +%T)] FAILED train $f" >> $L; continue; }
  echo "[$(date +%T)] $(grep 'done:' outputs/tformer/logs/diffgen5_train_$f.log)" >> $L
  systemd-run --user --scope --unit=climx-diffgen-r128-$f -p MemoryHigh=90G -p MemoryMax=100G \
    uv run python scripts/run_diffgen.py eval --fold $f --dropout 0.2 --epochs 60 --n-real 128 --cell-chunk 64 --workers 14 \
    > outputs/tformer/logs/diffgen_r128_$f.log 2>&1 || { echo "[$(date +%T)] FAILED r128 $f" >> $L; continue; }
  echo "[$(date +%T)] $f: $(grep -h 'qdmshift_cal364_s0 \|R->inf' outputs/tformer/logs/diffgen_r128_$f.log | tr '\n' ' ') (ref $(sc $REF $f))" >> $L
done
echo "[$(date +%T)] CONFIRM done diffgen" >> $L
