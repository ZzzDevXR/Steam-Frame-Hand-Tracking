#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
preset=release-mit
case ${1:-} in
  '') ;;
  --test) preset=frame ;;
  *) echo "usage: $0 [--test]" >&2; exit 2 ;;
esac
command -v cmake > /dev/null || { echo 'cmake is missing' >&2; exit 2; }
cmake --preset "$preset" > /dev/null
cmake --build --preset "$preset" -j"$(nproc)"
if [[ $preset == frame ]]; then
  ctest --preset frame
fi
