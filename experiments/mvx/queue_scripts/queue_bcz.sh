#!/usr/bin/env bash
# After the bccol3 collects (dy + g + fz) land: _rket_crn_bc1_bcz1, _rket_crn_bcz1, _rket_crn_bc1g (SSP1-2.6 stride 8 n100 s0).
set -euo pipefail
cd /home/babi/projects/ClimX-2026
B=outputs/smoke_runs/mvx_diag/mvx_reg_llp_qse_pqsnk90i_kh109_stat_mc3_oyd05_txd_tcpln_tyx2_tygs1p88_ptl98p4_pts093_anti_rket_crn_n50_cal364_s0
D="$B/ssp126_on_ssp370_stride8,$B/ssp126_on_ssp585_stride8"
for d in ${D//,/ }; do until [ -n "$(ls $d/bc_c*.npz 2>/dev/null)" ] && ! systemctl --user list-units --plain --no-legend 'climx-mvx-bccol3-*' | grep -q .; do sleep 60; done; done
uv run python -c "import numpy as np,glob,sys; fs=glob.glob('$B/ssp126_on_ssp370_stride8/bc_c*.npz'); sys.exit(0 if 'fz_delta' in np.load(fs[0]).files else 1)"
BASE="--fold ssp126 --cell-stride 8 --workers 4 --seed 0 --marg qse --marg-pr qsnk90i --qsn-k 90 --qsnk-h 1.09 --occ mc3 --occ-year-dry --ptl --ptl-p0 0.984 --ptl-scale 0.93 --latent-cache --occ-year 0.5 --tvars direct --tcpl --tcpl-min-only --ty --ty-max-only --ty-gate 1.88 --ty-gate-scale --antithetic --n-real 100 --rank-eps temps --crn"
run() { local name=$1; shift
  until [ "$(awk '{print int($2)}' /proc/loadavg)" -lt 20 ]; do sleep 60; done   # load gate: 5-min load < 20
  local T=$(date +%H%M)
  setsid nohup systemd-run --user --scope --unit=climx-mvx-$name-$T -p MemoryHigh=35G -p MemoryMax=45G env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 scripts/mvx_snap.sh $name eval $BASE "$@" > outputs/mvx/logs/diag_combo4_rket_crn_${name}_n100_s8.log 2>&1 < /dev/null & sleep 600; }
run bc1bcz1 --bc "$D" --bc-w 1.0 --bcz "$D" --bcz-w 1.0
run bcz1 --bcz "$D" --bcz-w 1.0
run bc1g --bc "$D" --bc-w 1.0 --bc-gfit
