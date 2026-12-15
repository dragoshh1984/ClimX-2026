#!/usr/bin/env bash
# Thaw the rket seed-1 arm once the seed-0 arm has finished (load cap 26; a 2-core Chrome renderer is also running).
set -euo pipefail
while systemctl --user list-units --plain --no-legend 'climx-mvx-rket_n100-*' | grep -q scope; do sleep 60; done
systemctl --user thaw climx-mvx-rket_n100_seed1-1549.scope
