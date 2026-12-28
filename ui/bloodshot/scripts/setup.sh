#!/usr/bin/env bash
# Downloads pinned public dependencies into ui/bloodshot/{.cache,deps}. Nothing is installed
# system-wide. Network is needed only here (plain GET requests, no local content sent).
set -euo pipefail
. "$(dirname "$0")/env.sh"
[ "$(uname -sm)" = "Linux x86_64" ] || { echo "setup: only Linux x86_64 is wired up" >&2; exit 1; }
BS_COMMIT=ff7732d4d40683674059ffa9d87e336167136947   # anomalyco/bloodshot v0.1.1
if [ "$(git -C "$BS_SRC" rev-parse HEAD 2>/dev/null || true)" != "$BS_COMMIT" ]; then
  rm -rf "$BS_SRC"
  git -c advice.detachedHead=false clone -q --depth 1 --branch v0.1.1 https://github.com/anomalyco/bloodshot "$BS_SRC"
  [ "$(git -C "$BS_SRC" rev-parse HEAD)" = "$BS_COMMIT" ] || { echo "setup: v0.1.1 moved" >&2; exit 1; }
fi
# Ubuntu 26.04 ships FFmpeg 8.0; guard the single FFmpeg 8.1 field Bloodshot uses.
git -C "$BS_SRC" checkout -q -- src
git -C "$BS_SRC" apply "$BSDIR/patches/ffmpeg-8.0.patch"
# Blood 0.0.23 compiler and pkg/ snapshot; SHA-256 pinned by the upstream installer.
(cd "$BS_SRC" && scripts/install-toolchain.sh)

d="$BSDIR/deps"
rm -rf "$d"; mkdir -p "$d/download" "$d/wgpu" "$d/sysroot" "$d/lib"
curl -fsSL --max-time 300 -o "$d/download/wgpu.zip" \
  https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-linux-x86_64-release.zip
echo "95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a  $d/download/wgpu.zip" | sha256sum -c --quiet
unzip -q "$d/download/wgpu.zip" -d "$d/wgpu"; rm -f "$d/wgpu/lib/libwgpu_native.a"
# Distribution headers and the two missing runtime libraries, unpacked locally.
(cd "$d/download" && timeout 600 apt-get download -q libglu1-mesa libglu1-mesa-dev libopengl0 libglvnd0 libgl-dev \
  libcairo2-dev libexif-dev libpng-dev libfribidi-dev libharfbuzz-dev libfreetype-dev libfontconfig-dev \
  libswscale-dev libavformat-dev libavcodec-dev libavutil-dev libswresample-dev zlib1g-dev \
  libicu-dev libwayland-dev libxkbcommon-dev libxcb1-dev libxcb-randr0-dev libxcb-render0-dev libdbus-1-dev)
for deb in "$d"/download/*.deb; do dpkg-deb -x "$deb" "$d/sysroot"; done
SYS=/usr/lib/x86_64-linux-gnu
for l in GLU OpenGL GLdispatch; do
  so=$(ls "$d/sysroot$SYS"/lib$l.so.[0-9] | head -1); ln -s "$so" "$d/lib/$(basename "$so")"; ln -s "$so" "$d/lib/lib$l.so"
done
for l in wayland-client xkbcommon xcb xcb-randr harfbuzz fontconfig freetype dbus-1 fribidi exif cairo \
         swscale swresample avformat avcodec avutil z png16 icuuc; do
  so=$(ls "$SYS"/lib$l.so.[0-9]* 2>/dev/null | head -1 || true)
  [ -n "$so" ] || { echo "setup: runtime library lib$l missing from $SYS" >&2; exit 1; }
  ln -sfn "$so" "$d/lib/lib$l.so"
done
ln -sfn "$d/lib/libpng16.so" "$d/lib/libpng.so"
clang=${CLANG:-$(command -v clang)}
inc="$d/sysroot/usr/include"
cat > "$d/cc" <<CC
#!/usr/bin/env bash
INC=(-idirafter "$inc" -idirafter "$inc/x86_64-linux-gnu" -idirafter "$inc/freetype2"
  -idirafter "$inc/harfbuzz" -idirafter "$inc/fribidi" -idirafter "$inc/cairo" -idirafter "$inc/dbus-1.0"
  -idirafter "$d/sysroot$SYS/dbus-1.0/include" -idirafter "$d/wgpu/include" -Wno-deprecated-builtins)
for a in "\$@"; do case "\$a" in -E|-c|-S|-fsyntax-only|-M|-MM) exec "$clang" "\${INC[@]}" "\$@";; esac; done
[ "\$#" -eq 1 ] && exec "$clang" "\$@"
exec "$clang" "\${INC[@]}" "\$@" -L"$d/lib" -L"$d/wgpu/lib" -Wl,-rpath,"$d/wgpu/lib" -Wl,-rpath,"$d/lib" -Wl,--allow-shlib-undefined
CC
chmod +x "$d/cc"; rm -rf "$d/download"
echo "setup: ok ($(du -sh "$BSDIR/.cache" "$d" | cut -f1 | tr '\n' ' '))"
