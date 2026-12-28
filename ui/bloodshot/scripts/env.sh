# Source this file. Every cache, toolchain, dependency and output stays under ui/bloodshot.
BSDIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
C="$BSDIR/.cache"
export HOME="$C/home" XDG_CACHE_HOME="$C/xdg" XDG_CONFIG_HOME="$C/cfg" XDG_DATA_HOME="$C/data"
export TMPDIR="$C/tmp" BLOOD_CACHE_DIR="$C/blood"
mkdir -p "$HOME" "$TMPDIR"
BS_SRC="$C/bs-src"
[ -x "$BSDIR/deps/cc" ] && export BLOOD_CC="$BSDIR/deps/cc"
export LD_LIBRARY_PATH="$BSDIR/deps/wgpu/lib:$BSDIR/deps/lib"
