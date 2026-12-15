#!/usr/bin/env bash
# 2026-12-07: argen v2 — rollout-stability fixes from Lehmann et al. 2026 (docs/2884_Long_Rollout_Stability_in.pdf),
# screened on ssp126 against argen_region_s0 (-0.3700, same eval: no --cal364, n_real 81).
# Usage: queue_argen_v2.sh <lane 0|1> <n_lanes>  — lane i runs arms i, i+n, ... sequentially (lanes run in parallel)
# Launched 2026-12-08 on the user's go ("all compute is urs").
# Each arm = train (innerA, innerB, final) then eval, one heavy job at a time. Needs the GPU (reboot first);
# on CPU every arm takes several times longer.
set -u
cd /home/babi/projects/ClimX-2026
mkdir -p outputs/tformer/logs
ARMS=(
  "--gen-noise 0.3"                                                          # v2a input noise (denoiser)
  "--gen-noise 1"                                                            # v2b input noise, paper's 1 sigma
  "--gen-ss 0.5"                                                             # v2c scheduled sampling
  "--gen-ss 1 --gen-ss-passes 2"                                             # v2d all own-sample inputs, 2 passes
  "--gen-hidden 256 --gen-epochs 60"                                         # v2e width + horizon (val still falling at 30)
  "--gen-noise 0.3 --gen-ss 0.5 --gen-hidden 256 --gen-skip --gen-doyh 4 --gen-epochs 60"   # v2f all combined
)
LANE=${1:-0}; NL=${2:-1}
for i in "${!ARMS[@]}"; do
  [ $((i % NL)) -eq "$LANE" ] || continue
  arm=${ARMS[$i]}
  tag=$(echo "$arm" | tr -d ' -' )
  for cmd in train eval; do
    systemd-run --user --scope --unit="climx-argen2-${cmd}-${tag}" -p MemoryHigh=100G -p MemoryMax=120G \
      env OMP_NUM_THREADS=8 nice -n 5 \
      uv run python scripts/run_tformer.py "$cmd" --family gen --variant region --fold ssp126 --workers 8 $arm \
      > "outputs/tformer/logs/argen2_${tag}_${cmd}_ssp126.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date) arm '$arm' $cmd failed rc=$rc, skipping to next arm"; break; fi
    echo "$(date) arm '$arm' $cmd done"
  done
done
