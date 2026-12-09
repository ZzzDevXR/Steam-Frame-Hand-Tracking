#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
# Installs or updates the UmeTrack add-on in this Frame Hand Tracking folder: Meta's UmeTrack hand tracking network,
# ready to run (its weights included), and the backend that runs it. The add-on is for non-commercial use only
# (CC BY-NC 4.0, addons/umetrack/NOTICE.md); the rest of Frame Hand Tracking stays MIT. install.sh runs this
# by default (not with --without-umetrack); so can you, as your user.
#   bash scripts/install-umetrack.sh             the add-on of the latest release
#   bash scripts/install-umetrack.sh --remove    remove it again
# FHT_UMETRACK_BUNDLE=<file or URL> uses that add-on bundle instead (a file needs its .sha256 next to it).
# Hand tracking picks UmeTrack up when it next starts the model, and uses it by default unless you chose another one.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bundle=${FHT_UMETRACK_BUNDLE:-https://github.com/ZzzDevXR/Steam-Frame-Hand-Tracking/releases/latest/download/frame-hand-tracking-umetrack-aarch64.tar.gz}
lib=$root/build/lib/libfht_backend_umetrack.so

die() { echo "error: $*" >&2; exit 1; }
remove() {
  rm -rf -- "$root/addons/umetrack"
  rm -f -- "$lib"
  rmdir -- "$root/addons" 2> /dev/null || true
}
case ${1:-} in
  '') ;;
  --remove) remove; echo "removed the UmeTrack add-on"; exit 0 ;;
  -h | --help) sed -n '2,11s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
  *) die "unknown argument: $1 (see --help)" ;;
esac
[[ $EUID -ne 0 ]] || die "run it as your own user, not as root"
[[ -e $root/build/lib/libonnxruntime.so.1 ]] || die "no ONNX Runtime in $root/build/lib: install Frame Hand Tracking first"

scratch=$(mktemp -d "$root/.umetrack-install.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
echo "Downloading the UmeTrack add-on"
if [[ -f $bundle ]]; then
  cp "$bundle" "$scratch/bundle.tar.gz"
  cp "$bundle.sha256" "$scratch/bundle.sha256" || die "no $bundle.sha256 next to the bundle"
else
  curl -fsSL --retry 3 -o "$scratch/bundle.tar.gz" "$bundle" || die "could not download $bundle"
  curl -fsSL --retry 3 -o "$scratch/bundle.sha256" "$bundle.sha256" || die "could not download $bundle.sha256"
fi
expected=$(cut -d' ' -f1 "$scratch/bundle.sha256")
actual=$(sha256sum "$scratch/bundle.tar.gz" | cut -d' ' -f1)
[[ -n $expected && $expected == "$actual" ]] || die "the download does not match its SHA-256 ($bundle)"
mkdir "$scratch/new"
tar -xzf "$scratch/bundle.tar.gz" -C "$scratch/new"
[[ -f $scratch/new/addons/umetrack/UMETRACK_RELEASE && -f $scratch/new/build/lib/libfht_backend_umetrack.so &&
   -f $scratch/new/addons/umetrack/models/umetrack/manifest.json ]] || die "$bundle is not the UmeTrack add-on"

remove
mkdir -p "$root/addons" "$root/build/lib"
mv "$scratch/new/addons/umetrack" "$root/addons/umetrack"
mv -f "$scratch/new/build/lib/libfht_backend_umetrack.so" "$lib"
echo "UmeTrack add-on $(cat "$root/addons/umetrack/UMETRACK_RELEASE") installed in $root/addons/umetrack."
echo "It is for non-commercial use only (CC BY-NC 4.0): $root/addons/umetrack/NOTICE.md"
