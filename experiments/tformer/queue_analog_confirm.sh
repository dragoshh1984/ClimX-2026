#!/usr/bin/env bash
# 2026-12-06: after the analog Optuna search ends, confirm the top-2 trials on all cells, default k=160, all 3 LOSO
# folds (fold-major per trial), one eval at a time, memory-capped. Floats rounded to 3 decimals for readable run names.
set -u
cd /home/babi/projects/ClimX-2026
while systemctl --user is-active --quiet climx-anaopt.scope; do sleep 60; done
uv run python scripts/analog_optuna.py best > outputs/tformer/optuna_analog/best.txt 2>&1
uv run python - <<'PY' > /tmp/claude-1000/s/462485433618/scratchpad/confirm_args.txt
import json
flag = {"q_strength": "--q-strength", "pr_center": "--pr-center", "pr_extra": "--pr-extra", "w_tau": "--w-tau",
        "same_share": "--same-share", "same_tau": "--same-tau", "hist_from": "--hist-from", "resid_tau": "--resid-tau"}
for t in json.load(open("outputs/tformer/optuna_analog/best.json"))[:2]:
    p = t["params"]
    args = [f"{flag[k]} {round(v, 3) if isinstance(v, float) else v}" for k, v in p.items() if k in flag]
    if p.get("hard_months"):
        args.append("--hard-months")
    print(f"t{t['trial']} " + " ".join(args))
PY
while read -r tag args; do
  for fold in ssp126 ssp370 ssp585; do
    systemd-run --user --scope --unit=climx-anaconf-$tag-$fold -p MemoryHigh=60G -p MemoryMax=72G \
      uv run python scripts/run_analog.py eval --fold $fold --gmt twobox-sm21 --workers 12 $args \
      > outputs/tformer/logs/confirm_analog_${tag}_${fold}.log 2>&1
  done
done < /tmp/claude-1000/s/462485433618/scratchpad/confirm_args.txt
