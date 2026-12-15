#!/usr/bin/env bash
# v13 = best pr mapping so far (v12 _qdmshiftC if it beats v10 _qdmshiftW at equal n=120, else _qdmshiftW) + n337 + rl floor 1e-4
cd /home/babi/projects/ClimX-2026
sc() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['score'])" "outputs/tformer/runs/$1/ssp126/score_ssp126.json" 2>/dev/null; }
V12=wgen_ar3_markov_rl_sb_tb_st_qdmshiftC_cal364_s0; V10=wgen_ar3_markov_rl_sb_tb_st_av_qdmshiftW_cal364_s0
while [ -z "$(sc $V12)" ]; do
  systemctl --user list-units --plain --no-legend 'climx-wgen12*' | grep -q . || { [ -z "$(sc $V12)" ] && echo "v12 ended without score" ; break; }
  sleep 60
done
if [ -n "$(sc $V12)" ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$(sc $V12)" "$(sc $V10)"; then
  Q=--qdm-pr-cond; C=C; else Q=--qdm-pr-wet; C=W; fi
echo "v12 $(sc $V12) vs v10 $(sc $V10) -> $Q"
scripts/climx_screen.sh wgen_ar3_markov_rl_sb_tb_st_qdmshift${C}_rlf0.0001_n337_cal364_s0 wgen13 -- uv run python scripts/run_wgen.py --fold {FOLD} --workers 7 --n-real 337 --occ runlength --amt bank --temp-bank --strat --qdm-target "'g+g2+gslow+co2+gaer+aer'" $Q --rl-floor 1e-4
