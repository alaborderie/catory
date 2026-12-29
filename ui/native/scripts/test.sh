#!/usr/bin/env bash
# Runs the application and comparison bundle helper tests under the shared
# heavy lock: do not wrap it in flock.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$NATIVE"
heavy 900 bash -c 'blood test catory_native && python3 -I -m unittest discover -s scripts/tests -v'
