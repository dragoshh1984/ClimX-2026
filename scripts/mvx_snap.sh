#!/bin/bash
# Run scripts/run_mvx.py from a frozen snapshot of the code, so later edits never reach a live run.
#   scripts/mvx_snap.sh <label> <run_mvx.py args...>
# Copies scripts/*.py and src/climx into outputs/mvx/code_snap/<label>_<timestamp>/ and runs from there
# (cwd stays the project root: data/ and outputs/ paths are unchanged). Wrap in systemd-run as usual.
set -euo pipefail
label="$1"; shift
root="$(cd "$(dirname "$0")/.." && pwd)"
snap="$root/outputs/mvx/code_snap/${label}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$snap/scripts" "$snap/src"
cp "$root"/scripts/*.py "$snap/scripts/"
cp -r "$root/src/climx" "$snap/src/climx"
find "$snap" -name __pycache__ -prune -exec rm -rf {} +
echo "code snapshot: $snap" >&2
cd "$root"
exec uv run python "$snap/scripts/run_mvx.py" "$@"
