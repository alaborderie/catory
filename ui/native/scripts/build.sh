#!/usr/bin/env bash
# Builds the application. Takes the shared heavy lock itself: do not wrap it in flock.
# Usage: scripts/build.sh [ENTRY [OUTPUT]]
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$NATIVE"
[ -d pkg/ui ] && { [ "$(uname -s)" != Linux ] || [ -x deps/cc ]; } || scripts/setup.sh
. scripts/env.sh
mkdir -p build
heavy 900 blood build "${1:-catory_native.main}" -o "${2:-build/catory-native}"
