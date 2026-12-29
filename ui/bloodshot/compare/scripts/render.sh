#!/usr/bin/env bash
# Rendu hors ligne Bloodshot pour une comparaison A/B produite par ui/compare/run.py.
# Usage : ui/bloodshot/compare/scripts/render.sh DATASET [stills|movie|lint] [OUT_DIR]
# DATASET : at2 | elastic | at2-offset (ui/compare/out/93e6d91/at2-offset) ou chemin d'un dossier ui/compare.
# OUT_DIR : optionnel (défaut : ui/bloodshot/out/compare/<nom>, ou .../93e6d91/at2-offset pour at2-offset).
# Réutilise le cache isolé ui/bloodshot/.cache (Bloodshot 0.1.1 + Blood 0.0.23), sans réseau.
# Prend /tmp/catory-heavy.lock lui-même pour toute la séquence (préparation, copie scène, rendu, empreintes).
# Prépare et rend dans un staging temporaire ; ne publie dans OUT_DIR qu'après succès complet.
# Le mode lint ne touche jamais OUT_DIR et nettoie son répertoire temporaire isolé.
set -euo pipefail

COMPDIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
BSDIR=$(cd "$COMPDIR/.." && pwd)
. "$BSDIR/scripts/env.sh"
if [ -n "${CATORY_BS_SRC:-}" ]; then
  BS_SRC=$CATORY_BS_SRC
fi

dataset=${1:?usage: render.sh DATASET [stills|movie|lint] [OUT_DIR]}
mode=${2:-stills}
out_override=${3:-}

case "$mode" in
  lint|stills|movie) ;;
  *) echo "usage: render.sh DATASET [stills|movie|lint] [OUT_DIR]" >&2; exit 2 ;;
esac

RESERVED_NAMES=(
  manifest.json plan.txt scene.glb compare.mp4 checksums.sha256
  time-build.txt time-stills.txt time-movie.txt
)
TIME_LOGS=(time-build.txt time-stills.txt time-movie.txt)
MAX_CAPTURE_FRAMES=16

validate_out_dir() {
  if [ "$mode" = "lint" ]; then
    return 0
  fi
  if [ -z "$out" ] || [ "$out" = "/" ]; then
    echo "render compare: OUT_DIR invalide : $out" >&2
    return 1
  fi
  if [ -L "$out" ]; then
    echo "render compare: OUT_DIR symbolique refusé : $out" >&2
    return 1
  fi
  if [ -e "$out" ] && [ ! -d "$out" ]; then
    echo "render compare: OUT_DIR n'est pas un répertoire : $out" >&2
    return 1
  fi
  if [ ! -d "$out" ]; then
    return 0
  fi
  for reserved in "${RESERVED_NAMES[@]}"; do
    if [ -L "$out/$reserved" ]; then
      echo "render compare: sortie réservée symbolique refusée : $out/$reserved" >&2
      return 1
    fi
    if [ -e "$out/$reserved" ] && [ ! -f "$out/$reserved" ]; then
      echo "render compare: sortie réservée non régulière refusée : $out/$reserved" >&2
      return 1
    fi
  done
  if [ -L "$out/stills" ]; then
    echo "render compare: dossier stills symbolique refusé : $out/stills" >&2
    return 1
  fi
  if [ -e "$out/stills" ] && [ ! -d "$out/stills" ]; then
    echo "render compare: dossier stills invalide dans OUT_DIR : $out/stills" >&2
    return 1
  fi
  if [ -d "$out/stills" ]; then
    for reserved in "$out"/stills/f[0-9]*.png; do
      if [ -L "$reserved" ]; then
        echo "render compare: capture réservée symbolique refusée : $reserved" >&2
        return 1
      fi
      if [ -e "$reserved" ] && [ ! -f "$reserved" ]; then
        echo "render compare: capture réservée non régulière refusée : $reserved" >&2
        return 1
      fi
    done
  fi
  if [ -f "$out/manifest.json" ]; then
    if ! python3 -c 'import json,sys
try:
    data=json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0 if isinstance(data, dict) and data.get("format") == "catory-bloodshot-compare-1" else 1)' "$out/manifest.json"; then
      echo "render compare: manifest.json tiers dans OUT_DIR : $out" >&2
      return 1
    fi
  else
    for reserved in "${RESERVED_NAMES[@]}"; do
      if [ -e "$out/$reserved" ] || [ -L "$out/$reserved" ]; then
        echo "render compare: fichier réservé tiers dans OUT_DIR : $out/$reserved" >&2
        return 1
      fi
    done
    if [ -d "$out/stills" ]; then
      for reserved in "$out"/stills/f[0-9]*.png; do
        if [ -e "$reserved" ] || [ -L "$reserved" ]; then
          echo "render compare: capture réservée tierce dans OUT_DIR : $reserved" >&2
          return 1
        fi
      done
    fi
  fi
  return 0
}

if [ ! -x "$BS_SRC/scripts/bloodshot" ]; then
  echo "render compare: cache Bloodshot absent dans $BS_SRC (exécuter ui/bloodshot/scripts/setup.sh)" >&2
  exit 1
fi

case "$dataset" in
  at2|elastic)
    default_out="$BSDIR/out/compare/$dataset"
    prepare_args=(--dataset "$dataset") ;;
  at2-offset)
    default_out="$BSDIR/out/compare/93e6d91/at2-offset"
    prepare_args=(--dataset "$dataset") ;;
  *)
    name=$(basename -- "$dataset")
    default_out="$BSDIR/out/compare/$name"
    prepare_args=(--input "$dataset") ;;
esac

out=""
if [ "$mode" != "lint" ]; then
  out=${out_override:-$default_out}
  out=$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$out")
  validate_out_dir
fi
# Verrou unique couvrant préparation, copie scène, compilation/rendu, staging
# et publication dans OUT_DIR afin d'empêcher toute collision entre exécutions.
lock_file=${CATORY_HEAVY_LOCK:-/tmp/catory-heavy.lock}
exec 9>"$lock_file"
flock -w "${CATORY_LOCK_WAIT:-900}" 9
if [ "$mode" != "lint" ]; then
  validate_out_dir
fi

TMP_BASE=${TMPDIR:-$C/tmp}
mkdir -p -- "$TMP_BASE"
stage_dir=$(mktemp -d -- "$TMP_BASE/catory-render.XXXXXX")
checksum_tmp=""
PUBLISH_TEMPS=()
cleanup() {
  local rc=$?
  trap - EXIT
  if [ -n "$checksum_tmp" ] && { [ -e "$checksum_tmp" ] || [ -L "$checksum_tmp" ]; }; then
    rm -f -- "$checksum_tmp"
  fi
  local tmp
  if [ "${#PUBLISH_TEMPS[@]}" -gt 0 ]; then
    for tmp in "${PUBLISH_TEMPS[@]}"; do
      if [ -e "$tmp" ] || [ -L "$tmp" ]; then
        rm -f -- "$tmp"
      fi
    done
  fi
  if [ -n "${stage_dir:-}" ] && [ -d "$stage_dir" ]; then
    rm -rf -- "$stage_dir"
  fi
  if [ "$mode" = "lint" ] && [ -n "${data_dir:-}" ] && [ -d "$data_dir" ]; then
    rm -f -- "$data_dir/lint.png" "$data_dir/scene.glb" "$data_dir/plan.txt"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 -B "$COMPDIR/prepare.py" "${prepare_args[@]}" --output "$stage_dir"
new_scene_sha=$(sha256sum "$stage_dir/scene.glb" | awk '{print $1}')
new_plan_sha=$(sha256sum "$stage_dir/plan.txt" | awk '{print $1}')

mkdir -p "$BS_SRC/src/examples/studies" "$BS_SRC/target/catory-compare-data" "$BS_SRC/target/catory-compare-data/stills"
cp "$COMPDIR/film/catory_compare.blood" "$BS_SRC/src/examples/studies/catory_compare.blood"
grep -q '"src/examples/studies/\*.blood"' "$BS_SRC/src/package.blood" ||
  sed -i 's|"src/examples/flagship/\*.blood"|&, "src/examples/studies/*.blood"|' "$BS_SRC/src/package.blood"
grep -q 'src/examples/studies' "$BS_SRC/src/package.blood" || { echo "render compare: leaf batch absent" >&2; exit 1; }

data_dir="$BS_SRC/target/catory-compare-data"
rm -f -- "$data_dir/first.png" "$data_dir/lint.png" "$data_dir/compare.mp4" "$data_dir/plan.txt" "$data_dir/scene.glb"
rm -f -- "$data_dir"/stills/f[0-9]*.png
cp "$stage_dir/scene.glb" "$stage_dir/plan.txt" "$data_dir/"
frames=$(grep -c '^STEP$' "$stage_dir/plan.txt")
[ "$frames" -gt 0 ] || { echo "render compare: plan sans état" >&2; exit 1; }
at=$(seq 30 60 $((frames * 60 - 30)) | sed 's/^/f/' | paste -sd,)

still_names() {
  local count=$1
  local index t
  for ((index = 0; index < count; index++)); do
    t=$((30 + index * 60))
    printf 'f%d.png\n' "$t"
  done
}

run_bounded() {
  local label=$1
  shift
  systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 \
    env HOME="$HOME" XDG_CACHE_HOME="$XDG_CACHE_HOME" \
    /usr/bin/time -v -o "$stage_dir/time-$label.txt" timeout 900 "$@"
}

cd "$BS_SRC"
case "$mode" in
  lint)
    # Mode lint entièrement isolé : aucune écriture ni suppression dans OUT_DIR,
    # et nettoyage des entrées temporaires copiées dans le cache de rendu.
    run_bounded lint ./scripts/bloodshot frame catory_compare f30 target/catory-compare-data/lint.png
    grep -E "Elapsed|Maximum resident" "$stage_dir"/time-*.txt
    rm -f -- "$data_dir/lint.png" "$data_dir/scene.glb" "$data_dir/plan.txt"
    exit 0 ;;
  stills)
    run_bounded build ./scripts/bloodshot frame catory_compare f30 target/catory-compare-data/first.png
    run_bounded stills ./target/catory_compare --stills target/catory-compare-data/stills --at "$at"
    mkdir -p "$stage_dir/stills"
    while IFS= read -r png; do
      [ -n "$png" ] || continue
      [ -f "$data_dir/stills/$png" ] || { echo "render compare: capture manquante $png" >&2; exit 1; }
      cp -- "$data_dir/stills/$png" "$stage_dir/stills/$png"
    done < <(still_names "$frames") ;;
  movie)
    run_bounded movie ./scripts/bloodshot render catory_compare target/catory-compare-data/compare.mp4
    [ -f "$data_dir/compare.mp4" ] || { echo "render compare: film manquant" >&2; exit 1; }
    cp -- "$data_dir/compare.mp4" "$stage_dir/compare.mp4" ;;
esac

# Publication sous verrou : contrôles refaits juste avant toute mutation ;
# le lot existant reste intact jusqu'ici, puis seules nos sorties nommées
# sont remplacées ou retirées ; les fichiers tiers restent.
validate_out_dir
mkdir -p -- "$out"

old_scene_sha=""
if [ -f "$out/scene.glb" ]; then
  old_scene_sha=$(sha256sum "$out/scene.glb" | awk '{print $1}')
fi
old_plan_sha=""
if [ -f "$out/plan.txt" ]; then
  old_plan_sha=$(sha256sum "$out/plan.txt" | awk '{print $1}')
fi
old_frames=0
if [ -f "$out/plan.txt" ]; then
  old_frames=$(grep -c '^STEP$' "$out/plan.txt" 2>/dev/null || true)
  case "$old_frames" in
    ''|*[!0-9]*) old_frames=0 ;;
    *)
      if [ "$old_frames" -gt "$MAX_CAPTURE_FRAMES" ]; then
        old_frames=$MAX_CAPTURE_FRAMES
      fi ;;
  esac
fi
old_manifest_frames=0
if [ -f "$out/manifest.json" ]; then
  old_manifest_frames=$(python3 -c 'import json,sys
try:
    data=json.load(open(sys.argv[1], encoding="utf-8"))
    steps=data.get("steps")
    print(len(steps) if isinstance(steps, list) else 0)
except Exception:
    print(0)' "$out/manifest.json")
  case "$old_manifest_frames" in
    ''|*[!0-9]*) old_manifest_frames=0 ;;
    *)
      if [ "$old_manifest_frames" -gt "$MAX_CAPTURE_FRAMES" ]; then
        old_manifest_frames=$MAX_CAPTURE_FRAMES
      fi ;;
  esac
fi

remove_reserved_stills() {
  local count png base n value path
  local -A doomed=()
  for count in "$@"; do
    case "$count" in ''|*[!0-9]*) continue ;; esac
    [ "$count" -gt 0 ] || continue
    if [ "$count" -gt "$MAX_CAPTURE_FRAMES" ]; then
      count=$MAX_CAPTURE_FRAMES
    fi
    while IFS= read -r png; do
      [ -n "$png" ] || continue
      doomed["$png"]=1
    done < <(still_names "$count")
  done
  if [ -d "$out/stills" ]; then
    for path in "$out"/stills/f[0-9]*.png; do
      [ -e "$path" ] || [ -L "$path" ] || continue
      base=${path##*/}
      if [[ "$base" =~ ^f([0-9]+)\.png$ ]]; then
        n=${BASH_REMATCH[1]}
        [ "${#n}" -le 5 ] || continue
        value=$((10#$n))
        if [ "$value" -ge 30 ] &&
           [ "$value" -le $((30 + 60 * (MAX_CAPTURE_FRAMES - 1))) ] &&
           [ $(((value - 30) % 60)) -eq 0 ]; then
          doomed["$base"]=1
        fi
      fi
    done
  fi
  for png in "${!doomed[@]}"; do
    rm -f -- "$out/stills/$png"
  done
  rmdir -- "$out/stills" 2>/dev/null || true
}

atomic_publish() {
  local src=$1 dst=$2 tmp
  if [ -L "$dst" ] || { [ -e "$dst" ] && [ ! -f "$dst" ]; }; then
    echo "render compare: destination non régulière refusée : $dst" >&2
    return 1
  fi
  tmp=$(mktemp -- "$(dirname -- "$dst")/.catory-publish.XXXXXX")
  PUBLISH_TEMPS+=("$tmp")
  cp --preserve=mode -- "$src" "$tmp"
  mv -f -- "$tmp" "$dst"
}

verify_old_captures() {
  local count=$1 png
  [ "$count" -gt 0 ] || return 1
  [ -f "$out/checksums.sha256" ] || return 1
  (cd -- "$out" && sha256sum -c checksums.sha256 >/dev/null 2>&1) || return 1
  while IFS= read -r png; do
    [ -n "$png" ] || continue
    [ -f "$out/stills/$png" ] || return 1
    grep -q -- "  stills/$png$" "$out/checksums.sha256" || return 1
  done < <(still_names "$count")
  return 0
}

preserve_stills=false
if [ "$mode" = "movie" ] &&
   [ -n "$old_scene_sha" ] && [ -n "$old_plan_sha" ] &&
   [ "$old_scene_sha" = "$new_scene_sha" ] &&
   [ "$old_plan_sha" = "$new_plan_sha" ] &&
   verify_old_captures "$old_frames"; then
  preserve_stills=true
fi
rm -f -- "$out/checksums.sha256"
certify_stills=false
if [ "$mode" = "stills" ]; then
  rm -f -- "$out/compare.mp4" "$out/time-movie.txt"
  remove_reserved_stills "$old_frames" "$old_manifest_frames" "$frames"
  mkdir -p -- "$out/stills"
  while IFS= read -r png; do
    [ -n "$png" ] || continue
    rm -f -- "$out/stills/$png"
    atomic_publish "$stage_dir/stills/$png" "$out/stills/$png"
  done < <(still_names "$frames")
  certify_stills=true
else
  if [ "$preserve_stills" != true ]; then
    remove_reserved_stills "$old_frames" "$old_manifest_frames" "$frames"
    rm -f -- "$out/time-stills.txt" "$out/time-build.txt"
  else
    certify_stills=true
  fi
fi

atomic_publish "$stage_dir/scene.glb" "$out/scene.glb"
atomic_publish "$stage_dir/plan.txt" "$out/plan.txt"
atomic_publish "$stage_dir/manifest.json" "$out/manifest.json"
if [ "$mode" = "stills" ]; then
  atomic_publish "$stage_dir/time-build.txt" "$out/time-build.txt"
  atomic_publish "$stage_dir/time-stills.txt" "$out/time-stills.txt"
else
  atomic_publish "$stage_dir/time-movie.txt" "$out/time-movie.txt"
  atomic_publish "$stage_dir/compare.mp4" "$out/compare.mp4"
fi

# Empreintes SHA-256 vérifiées uniquement sur nos sorties nommées, publiées
# en dernier : une erreur avant ou pendant la vérification ne laisse aucun
# checksums.sha256 partiel.
checksum_tmp=$(mktemp -- "$out/.checksums.XXXXXX")
(
  cd -- "$out"
  files=(manifest.json plan.txt scene.glb)
  if [ "$certify_stills" = true ]; then
    while IFS= read -r png; do
      [ -n "$png" ] || continue
      [ -f "stills/$png" ] || { echo "render compare: capture certifiable absente $png" >&2; exit 1; }
      files+=("stills/$png")
    done < <(still_names "$frames" | LC_ALL=C sort)
  fi
  if [ "$mode" = "movie" ]; then
    files+=(compare.mp4)
  fi
  sha256sum "${files[@]}" > "$checksum_tmp"
  sha256sum -c "$checksum_tmp" >/dev/null
)
if [ -L "$out/checksums.sha256" ] ||
   { [ -e "$out/checksums.sha256" ] && [ ! -f "$out/checksums.sha256" ]; }; then
  echo "render compare: checksums.sha256 non régulier refusé : $out/checksums.sha256" >&2
  exit 1
fi
mv -f -- "$checksum_tmp" "$out/checksums.sha256"
checksum_tmp=""
PUBLISH_TEMPS=()

for log in "${TIME_LOGS[@]}"; do
  if [ -f "$out/$log" ]; then
    grep -E "Elapsed|Maximum resident" "$out/$log"
  fi
done
