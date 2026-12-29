#!/usr/bin/env bash
# Renders real A/B comparison views offscreen to PNG files under ui/native/build/compare.
# Usage: scripts/capture_compare.sh [OUTPUT_DIR]
# Set CATORY_COMPARE_MODE=preproduced to render ui/compare/out/{at2,elastic} directly;
# default (live) runs real Blood solver comparisons via ui/compare/run.py.
# Never hardcodes CATORY_PLANE; callers may export CATORY_PLANE if plane is outside plane/build/plane.
set -euo pipefail
. "$(dirname "$0")/env.sh"
bin=${CATORY_BIN:-$NATIVE/build/catory-native}
out=${1:-$NATIVE/build/compare}
mode=${CATORY_COMPARE_MODE:-live}
repo_root=$(cd "$NATIVE/../.." && pwd)
[ -x "$bin" ] || { echo "capture_compare: missing $bin, run scripts/build.sh" >&2; exit 1; }
mkdir -p "$out"
unset CATORY_RESULT CATORY_AUTORUN CATORY_COMPARE_DIR CATORY_COMPARE_AUTORUN CATORY_COMPARE_FRAME CATORY_LOAD_A CATORY_LOAD_B

names=(at2-matched at2-unavailable elastic-matched)
for name in "${names[@]}"; do rm -f "$out/$name.png"; done

work=$(mktemp -d "$out/.capture.XXXXXX")
trap 'rm -rf "$work"' EXIT
fail() {
  grep -E '^catory-native:' "$work/log" >&2 || tail -n 10 "$work/log" >&2
  echo "capture_compare: failed for $1" >&2
  exit 1
}

run_one() {
  local name=$1
  shift
  local png="$work/$name.png"
  (
    export CATORY_CAPTURE=1 CATORY_COMPARE_OUT="$out" "$@"
    with_timeout 180 "$bin" --headless-render "$png" --frames 3
  ) >"$work/log" 2>&1 || fail "$name"
  grep -q '^catory-native: résultat affiché' "$work/log" || fail "$name"
  grep -q '^saved PNG: .*(ok)$' "$work/log" || fail "$name"
  [ "$(head -c 8 "$png" | od -An -tx1 | tr -d ' \n')" = 89504e470d0a1a0a ] || fail "$name"
  mv "$png" "$out/$name.png"
  grep '^catory-native: résultat affiché' "$work/log"
  echo "capture_compare: $out/$name.png"
}

if [ "$mode" = "preproduced" ]; then
  run_one at2-matched "CATORY_COMPARE_DIR=$repo_root/ui/compare/out/at2" "CATORY_COMPARE_FRAME=1"
  run_one at2-unavailable "CATORY_COMPARE_DIR=$repo_root/ui/compare/out/at2" "CATORY_COMPARE_FRAME=3"
  run_one elastic-matched "CATORY_COMPARE_DIR=$repo_root/ui/compare/out/elastic" "CATORY_COMPARE_FRAME=1"
else
  run_one at2-matched "CATORY_COMPARE_AUTORUN=at2-strip" "CATORY_COMPARE_FRAME=1"
  run_one at2-unavailable "CATORY_COMPARE_AUTORUN=at2-strip" "CATORY_COMPARE_FRAME=3"
  run_one elastic-matched "CATORY_COMPARE_AUTORUN=elastic-strip" "CATORY_COMPARE_FRAME=1"
fi
