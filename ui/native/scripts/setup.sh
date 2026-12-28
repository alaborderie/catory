#!/usr/bin/env bash
# Fetches the native build dependencies into ui/native/deps. Nothing is installed
# and no other directory is used. Needs the network once; the application and
# later builds run offline.
# macOS needs only the Xcode Command Line Tools (Metal) besides pkg/ui.
set -euo pipefail
. "$(dirname "$0")/env.sh"
# pkg/ui of the pinned Blood release, vendored into ./pkg as workspace members.
# It has to be local: Blood refuses headers outside an external package's root.
BLOOD_TAG=v0.0.22
BLOOD_COMMIT=0d07ddcf89721ce27cff19f8a346029fc0f28937
if [ "$(git -C "$NATIVE/.cache/blood-src" rev-parse HEAD 2>/dev/null || true)" != "$BLOOD_COMMIT" ]; then
  rm -rf "$NATIVE/.cache/blood-src"
  git clone -q --depth 1 --branch "$BLOOD_TAG" --filter=blob:none --sparse \
    https://github.com/anomalyco/blood.git "$NATIVE/.cache/blood-src"
  git -C "$NATIVE/.cache/blood-src" sparse-checkout set pkg/abi pkg/ui pkg/verify
  [ "$(git -C "$NATIVE/.cache/blood-src" rev-parse HEAD)" = "$BLOOD_COMMIT" ] ||
    { echo "setup: $BLOOD_TAG no longer points to $BLOOD_COMMIT" >&2; exit 1; }
fi
rm -rf "$NATIVE/pkg"
mkdir -p "$NATIVE/pkg"
cp -r "$NATIVE"/.cache/blood-src/pkg/{abi,ui,verify} "$NATIVE/pkg/"

[ "$(uname -s)" = Linux ] || { echo "setup: ok (macOS uses Metal, no other download)"; exit 0; }
[ "$(uname -m)" = x86_64 ] || { echo "setup: only Linux x86_64 is wired up" >&2; exit 1; }

WGPU_VERSION=v29.0.1.1
WGPU_SHA256=95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a
PACKAGES=(libwayland-dev libxkbcommon-dev libxcb1-dev libxcb-randr0-dev
  libxcb-render0-dev
  libfreetype-dev libharfbuzz-dev libfontconfig-dev libdbus-1-dev)
SYSLIB=/usr/lib/x86_64-linux-gnu

d="$NATIVE/deps"
rm -rf "$d"
mkdir -p "$d/download" "$d/wgpu" "$d/sysroot" "$d/lib"

curl -fsSL --max-time 300 -o "$d/download/wgpu.zip" \
  "https://github.com/gfx-rs/wgpu-native/releases/download/$WGPU_VERSION/wgpu-linux-x86_64-release.zip"
echo "$WGPU_SHA256  $d/download/wgpu.zip" | sha256sum -c --quiet
unzip -q "$d/download/wgpu.zip" -d "$d/wgpu"
rm -f "$d/wgpu/lib/libwgpu_native.a"

# Distribution development headers, unpacked locally instead of installed.
(cd "$d/download" && timeout 300 apt-get download -q "${PACKAGES[@]}")
for deb in "$d"/download/*.deb; do dpkg-deb -x "$deb" "$d/sysroot"; done

for l in wayland-client xkbcommon xcb xcb-randr harfbuzz fontconfig freetype dbus-1; do
  so=$(ls "$SYSLIB"/lib$l.so.[0-9] 2>/dev/null | head -1 || true)
  [ -n "$so" ] || { echo "setup: runtime library lib$l is missing from $SYSLIB" >&2; exit 1; }
  ln -s "$so" "$d/lib/lib$l.so"
done

clang=${CLANG:-$(command -v clang)}
inc="$d/sysroot/usr/include"
cat > "$d/cc" <<CC
#!/usr/bin/env bash
INC=(-idirafter "$inc" -idirafter "$inc/x86_64-linux-gnu" -idirafter "$inc/freetype2"
  -idirafter "$inc/harfbuzz" -idirafter "$inc/dbus-1.0"
  -idirafter "$d/sysroot$SYSLIB/dbus-1.0/include" -idirafter "$d/wgpu/include")
[ "\$#" -eq 1 ] && exec "$clang" "\$@"
for a in "\$@"; do case "\$a" in -E|-c|-S|-fsyntax-only|-M|-MM) exec "$clang" "\${INC[@]}" "\$@";; esac; done
exec "$clang" "\${INC[@]}" "\$@" -L"$d/lib" -L"$d/wgpu/lib" -Wl,-rpath,"$d/wgpu/lib" -Wl,--allow-shlib-undefined
CC
chmod +x "$d/cc"
rm -rf "$d/download"
echo "setup: ok ($(du -sh "$d" | cut -f1) in $d)"
