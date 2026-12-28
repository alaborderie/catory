#!/usr/bin/env bash
# Runs the application tests under the shared heavy lock: do not wrap it in flock.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$NATIVE"
heavy 900 blood test catory_native
