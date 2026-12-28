#!/usr/bin/env bash
# Renders the real application offscreen (no desktop window) to PNG files.
# Usage: scripts/capture.sh [OUTPUT_DIR [RESULT_FILE...]]
# Without result files both examples are calculated now. Any refused calculation,
# unreadable file or failed rendering ends with a non-zero status, and the PNG
# files of the requested names are removed first so none is left from before.
set -euo pipefail
. "$(dirname "$0")/env.sh"
bin=${CATORY_BIN:-$NATIVE/build/catory-native}
out=${1:-$NATIVE/build/captures}
[ $# -eq 0 ] || shift
[ -x "$bin" ] || { echo "capture: missing $bin, run scripts/build.sh" >&2; exit 1; }
mkdir -p "$out"
unset CATORY_RESULT CATORY_AUTORUN

names=()
sources=()
if [ $# -gt 0 ]; then
  for f in "$@"; do
    name=$(basename "$f" .txt)
    names+=("$name")
    sources+=("CATORY_RESULT=$f")
  done
else
  for id in elastic-strip at2-strip; do
    names+=("$id")
    sources+=("CATORY_AUTORUN=$id")
  done
fi
for name in "${names[@]}"; do rm -f "$out/$name.png"; done

work=$(mktemp -d "$out/.capture.XXXXXX")
trap 'rm -rf "$work"' EXIT
fail() {
  grep -E '^catory-native:' "$work/log" >&2 || tail -n 5 "$work/log" >&2
  echo "capture: failed for $1" >&2
  exit 1
}
i=0
for name in "${names[@]}"; do
  png="$work/$name.png"
  (
    export CATORY_CAPTURE=1 "${sources[$i]}"
    with_timeout 120 "$bin" --headless-render "$png" --frames 3
  ) >"$work/log" 2>&1 || fail "$name"
  grep -q '^catory-native: résultat affiché' "$work/log" || fail "$name"
  grep -q '^saved PNG: .*(ok)$' "$work/log" || fail "$name"
  [ "$(head -c 8 "$png" | od -An -tx1 | tr -d ' \n')" = 89504e470d0a1a0a ] || fail "$name"
  mv "$png" "$out/$name.png"
  grep '^catory-native: résultat affiché' "$work/log"
  echo "capture: $out/$name.png"
  i=$((i + 1))
done
