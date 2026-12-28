#!/usr/bin/env bash
# Offline render. Usage: scripts/render.sh DATASET [stills|movie|lint]
# DATASET names data/DATASET.json ; outputs go to out/DATASET/.
# Needs scripts/setup.sh once, and the outputs of ui/glb/run.py and ui/bridge/run.py.
# Takes /tmp/catory-heavy.lock itself (do not wrap it in flock); memory is capped.
set -euo pipefail
. "$(dirname "$0")/env.sh"
dataset=${1:?usage: render.sh DATASET [stills|movie|lint]}
mode=${2:-stills}
out="$BSDIR/out/$dataset"
python3 -B "$BSDIR/prepare.py" --dataset "$dataset" --output "$out"
# The film lives in Bloodshot's leaf batch; the copy stays in the ignored source cache.
mkdir -p "$BS_SRC/src/examples/studies" "$BS_SRC/target/catory-data"
cp "$BSDIR/film/catory.blood" "$BS_SRC/src/examples/studies/catory.blood"
grep -q '"src/examples/studies/\*.blood"' "$BS_SRC/src/package.blood" ||
  sed -i 's|"src/examples/flagship/\*.blood"|&, "src/examples/studies/*.blood"|' "$BS_SRC/src/package.blood"
grep -q 'src/examples/studies' "$BS_SRC/src/package.blood" || { echo "render: leaf batch not found" >&2; exit 1; }
cp "$out/scene.glb" "$out/plan.txt" "$BS_SRC/target/catory-data/"
frames=$(grep -c '^STEP$' "$out/plan.txt")
# One still in the middle of each state (60 frames per second, 1 s per state).
at=$(seq 30 60 $((frames * 60 - 30)) | sed 's/^/f/' | paste -sd,)
heavy() {
  flock -w "${CATORY_LOCK_WAIT:-900}" /tmp/catory-heavy.lock \
    systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 \
    env HOME="$HOME" XDG_CACHE_HOME="$XDG_CACHE_HOME" \
    /usr/bin/time -v -o "$out/time-$1.txt" timeout 1500 "${@:2}"
}
# systemd-run --user needs the real runtime directory, which HOME does not affect.
cd "$BS_SRC"
case "$mode" in
  lint)
    heavy lint ./scripts/bloodshot frame catory f30 target/catory-data/lint.png ;;
  stills)
    rm -rf target/catory-data/stills; mkdir -p "$out/stills"; rm -f "$out"/stills/*.png
    heavy build ./scripts/bloodshot frame catory f30 target/catory-data/first.png
    heavy stills ./target/catory --stills target/catory-data/stills --at "$at"
    cp target/catory-data/stills/*.png "$out/stills/" ;;
  movie)
    heavy movie ./scripts/bloodshot render catory target/catory-data/catory.mp4
    cp target/catory-data/catory.mp4 "$out/catory.mp4" ;;
  *) echo "usage: render.sh DATASET [stills|movie|lint]" >&2; exit 2 ;;
esac
grep -E "Elapsed|Maximum resident" "$out"/time-*.txt
