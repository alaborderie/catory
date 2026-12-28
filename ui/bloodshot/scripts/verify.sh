#!/usr/bin/env bash
# Usage: scripts/verify.sh DATASET. Tests, then two independent still renders that must be pixel-identical.
set -euo pipefail
dataset=${1:?usage: verify.sh DATASET}
here=$(cd "$(dirname "$0")/.." && pwd)
stills="$here/out/$dataset/stills"
(cd "$here/../.." && python3 -B -m unittest discover -s ui/bloodshot/tests -t . -v)
"$here/scripts/render.sh" "$dataset" stills >/dev/null
first=$(cd "$stills" && sha256sum f*.png)
"$here/scripts/render.sh" "$dataset" stills >/dev/null
[ "$first" = "$(cd "$stills" && sha256sum f*.png)" ] || { echo "verify: renders differ" >&2; exit 1; }
[ "$(echo "$first" | awk '{print $1}' | sort -u | wc -l)" = 7 ] || { echo "verify: states are not distinct" >&2; exit 1; }
echo "verify $dataset: 7 distinct states, two identical renders"; echo "$first"
