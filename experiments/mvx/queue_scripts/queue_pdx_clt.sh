#!/bin/bash
# 1) _pdx tail probe once >=1 more of my 5 runs has exited and load < 30; 2) hyb v2 (_clt) once all 5 exited, load < 30.
cd /home/babi/projects/ClimX-2026
L=outputs/mvx/logs
LOGS="$L/diag_qsnk90_mc2_txd_s8.log $L/diag_qse_mc3_oy05_txd_s8.log $L/diag_hseq_qse_ptl_s8.log $L/diag_hseq_qsnk_ptl_s8.log $L/diag_hyb_qse_mc2_txd_cy4_s8.log"
nexit() { grep -l "^exit" $LOGS 2>/dev/null | wc -l; }
load() { awk '{print int($1)}' /proc/loadavg; }
until [ "$(nexit)" -ge 1 ] && [ "$(load)" -lt 30 ]; do sleep 30; done
echo "[$(date +%T)] launch pdx probe (load $(load))"
systemd-run --user --scope --unit=climx-mvx-pdxprobe -p MemoryMax=30G nice -n 10 uv run python /tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/tail_check_pdx.py > /tmp/claude-1000/-home-babi-projects-ClimX-2026/fe50aacf-157f-43a8-b74d-85622bfb0d34/scratchpad/tail_pdx.txt 2>&1
echo "[$(date +%T)] pdx probe exit $?"
until [ "$(nexit)" -ge 5 ] && [ "$(load)" -lt 30 ]; do sleep 30; done
echo "[$(date +%T)] launch hyb v2 clt (load $(load))"
systemd-run --user --scope --unit=climx-mvx-hybclt -p MemoryMax=30G nice -n 10 scripts/mvx_snap.sh hyb_clt eval --fold ssp126 --arm hyb --marg qse --tvars direct --occ mc2 --cell-stride 8 --cloud-stride 4 --workers 6 --clt > $L/diag_hyb_qse_mc2_txd_clt_cy4_s8.log 2>&1
echo "exit $?" >> $L/diag_hyb_qse_mc2_txd_clt_cy4_s8.log
echo "[$(date +%T)] hyb v2 done"
