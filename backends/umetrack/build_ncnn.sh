#!/bin/bash
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
version=20261020
url=https://github.com/Tencent/ncnn/releases/download/$version/ncnn-$version-full-source.zip
sha256=699d9acc67489eee0993a551ca1ebc247bbf0f4e33babe1dec810e6a9a52b988
prefix=${FHT_NCNN_DIR:-$root/build/ncnn}
work=$root/build/ncnn-src
compat=$root/backends/mercury/glibc_compat.h
stamp="ncnn $version $sha256 build 3"
flags="-include $compat -U__FAST_MATH__"

if [[ -f $prefix/lib/libncnn.a && -f $prefix/.fht-build && $(< "$prefix/.fht-build") == "$stamp" ]]; then
  echo "ncnn $version is already built in $prefix"
  exit 0
fi
mkdir -p "$work"
archive=${FHT_NCNN_ARCHIVE:-$work/ncnn-$version-full-source.zip}
checked() { echo "$sha256  $1" | sha256sum -c --quiet - >/dev/null 2>&1; }
if [[ ! -f $archive ]]; then
  echo "downloading ncnn $version from github.com (about 25 MB)"
  rm -f "$archive.part"
  curl -fSL --retry 3 --max-time 900 -o "$archive.part" "$url"
  if ! checked "$archive.part"; then
    rm -f "$archive.part"
    echo "the download from $url is not ncnn $version's release source (SHA-256 differs): not building it" >&2
    exit 1
  fi
  mv "$archive.part" "$archive"
fi
if ! checked "$archive"; then
  echo "$archive is not ncnn $version's release source (SHA-256 differs): not building it" >&2
  exit 1
fi

src=$work/ncnn-$version
rm -rf "$src" "$work/build"
mkdir -p "$src"
unzip -q "$archive" -d "$src"
generator=()
command -v ninja > /dev/null && generator=(-G Ninja)
cmake "${generator[@]}" -S "$src" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
  -DNCNN_SHARED_LIB=OFF -DNCNN_OPENMP=OFF -DNCNN_THREADS=ON -DNCNN_VULKAN=OFF -DNCNN_SIMPLEOCV=OFF \
  -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF \
  -DNCNN_PYTHON=OFF -DNCNN_PIXEL_ROTATE=OFF -DNCNN_PIXEL_AFFINE=OFF -DNCNN_PIXEL_DRAWING=OFF > "$work/configure.log"
nice -n 10 cmake --build "$work/build" -j "${FHT_JOBS:-4}" > "$work/build.log"
stage=$work/install
rm -rf "$stage"
cmake --install "$work/build" --prefix "$stage" > "$work/install.log"
cp "$src/LICENSE.txt" "$stage/LICENSE-ncnn.txt"
printf '%s\n' "$stamp" > "$stage/.fht-build"
if [[ -e $prefix && ! -f $prefix/.fht-build ]]; then
  echo "$prefix exists and is not an ncnn build of this script: not replacing it (built in $stage)" >&2
  exit 1
fi
rm -rf "$prefix"
mkdir -p "$(dirname "$prefix")"
mv "$stage" "$prefix"
echo "ncnn $version built into $prefix ($(du -h "$prefix/lib/libncnn.a" | cut -f1) static library)"
