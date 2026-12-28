# Source this file. Keeps every cache, dependency and output under ui/native.
NATIVE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
export BLOOD_CACHE_DIR="$NATIVE/.cache/blood"
export XDG_CACHE_HOME="$NATIVE/.cache/xdg"
[ -x "$NATIVE/deps/cc" ] && export BLOOD_CC="$NATIVE/deps/cc"
export LD_LIBRARY_PATH="$NATIVE/deps/wgpu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# `with_timeout SECONDS command...`: coreutils `timeout`, `gtimeout` or, on a
# stock macOS, a perl alarm.
with_timeout() {
  local s=$1
  shift
  if command -v timeout >/dev/null; then timeout "$s" "$@"
  elif command -v gtimeout >/dev/null; then gtimeout "$s" "$@"
  else perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$s" "$@"
  fi
}

# `heavy SECONDS command...`: a compilation or test run under the shared lock.
# Without `flock` it refuses, unless a non-Linux host opts out explicitly.
heavy() {
  local s=$1
  shift
  if command -v flock >/dev/null; then
    # The time limit starts once the lock is held.
    local rc=0
    flock -w "${CATORY_LOCK_WAIT:-1800}" -E 75 /tmp/catory-heavy.lock \
      "${BASH:-bash}" -c '. "$0"; with_timeout "$@"' "$NATIVE/scripts/env.sh" "$s" nice -n 10 "$@" || rc=$?
    [ "$rc" -ne 75 ] || echo "error: the shared heavy lock stayed busy, nothing was run" >&2
    return "$rc"
  elif [ "$(uname -s)" != Linux ] && [ "${CATORY_ALLOW_UNLOCKED:-}" = 1 ]; then
    echo "warning: running without the shared heavy lock (CATORY_ALLOW_UNLOCKED=1)" >&2
    with_timeout "$s" nice -n 10 "$@"
  else
    echo "error: flock is required for the shared heavy lock /tmp/catory-heavy.lock" >&2
    echo "  (off Linux only: CATORY_ALLOW_UNLOCKED=1 runs without it)" >&2
    return 1
  fi
}
