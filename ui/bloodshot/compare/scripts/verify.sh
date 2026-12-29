#!/usr/bin/env bash
# Usage : ui/bloodshot/compare/scripts/verify.sh DATASET [OUT_DIR]
# Exécute les tests unitaires, puis deux rendus stills indépendants qui doivent
# être identiques octet pour octet, sans film obsolète, avec empreintes valides
# et autant d'états distincts que le plan.
set -euo pipefail

dataset=${1:?usage: verify.sh DATASET [OUT_DIR]}
out_override=${2:-}
compdir=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
bsdir=$(cd "$compdir/.." && pwd)
root=$(cd "$bsdir/../.." && pwd)

if [ -n "$out_override" ]; then
  out=$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$out_override")
elif [ "$dataset" = "at2-offset" ]; then
  out="$bsdir/out/compare/93e6d91/at2-offset"
else
  out="$bsdir/out/compare/$(basename "$dataset")"
fi
stills="$out/stills"

(cd "$root" && python3 -B -m unittest discover -s ui/bloodshot/compare/tests -t . -v)

"$compdir/scripts/render.sh" "$dataset" stills "$out" >/dev/null
[ ! -e "$out/compare.mp4" ] || { echo "verify compare: film obsolète présent après stills" >&2; exit 1; }
(cd "$out" && sha256sum -c checksums.sha256 >/dev/null)
expected=$(grep -c '^STEP$' "$out/plan.txt")
first=$(cat "$out/checksums.sha256")

"$compdir/scripts/render.sh" "$dataset" stills "$out" >/dev/null
[ ! -e "$out/compare.mp4" ] || { echo "verify compare: film obsolète présent après 2e stills" >&2; exit 1; }
(cd "$out" && sha256sum -c checksums.sha256 >/dev/null)
second=$(cat "$out/checksums.sha256")

[ "$first" = "$second" ] || { echo "verify compare: les deux rendus diffèrent" >&2; exit 1; }
distinct=$(cd "$stills" && sha256sum f*.png | awk '{print $1}' | sort -u | wc -l)
[ "$distinct" = "$expected" ] || { echo "verify compare: $distinct états distincts au lieu de $expected" >&2; exit 1; }

echo "verify compare $dataset ($out): $expected états distincts, deux rendus identiques, empreintes vérifiées"
echo "$first"
