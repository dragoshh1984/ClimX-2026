#!/usr/bin/env bash
# Thaw the dump8 persistence-test run once both _rket arms have finished (load cap 26).
set -euo pipefail
while systemctl --user list-units --plain --no-legend 'climx-mvx-rket*' | grep -q scope; do sleep 60; done
systemctl --user thaw climx-mvx-dump8_n100-1607.scope
