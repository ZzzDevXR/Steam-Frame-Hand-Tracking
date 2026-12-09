#!/usr/bin/env bash
# Packs this checkout together with its built binaries into
#   dist/frame-hand-tracking-aarch64.tar.gz  (and .sha256)
# which install.sh downloads from this repository's latest GitHub release. Attach both files to the release.
# Run on the Frame after a full build (sudo bash install.sh --build):   bash scripts/make-release.sh [version]
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
version=${1:-$(date -u +%Y.%m.%d)}
name=frame-hand-tracking-aarch64.tar.gz
driver=hand-ray/driver/frame_hand_ray/bin/linuxarm64/driver_frame_hand_ray.so
panel=panel/build/frame-hand-tracking-panel
opencv_license=$root/build/mercury/deps/opencv-4.6.0/LICENSE
test "$(uname -m)" = aarch64 || { echo 'Run on the Frame (Linux aarch64).' >&2; exit 2; }
for file in build/lib/libframehand_mercury_v10.so build/lib/libfht_backend_mercury.so build/lib/libfht_core.so \
  build/bin/fht-catalog "$driver" "$panel" \
  models/fp16/grayscale_detection_160x160.onnx \
  models/fp16/grayscale_keypoint_jan18.onnx models/e42b-fp16/grayscale_detection_160x160.onnx \
  models/e42b-fp16/grayscale_keypoint_jan18.onnx; do
  test -f "$root/$file" || { echo "$file is missing: build first (sudo bash install.sh --build)" >&2; exit 2; }
done
test -f "$opencv_license" || { echo "OpenCV license not found ($opencv_license)" >&2; exit 2; }
max_glibc=${FHT_MAX_GLIBC:-2.38}
command -v objdump > /dev/null || { echo 'objdump is missing (binutils): needed to check glibc versions' >&2; exit 2; }
for file in "$root"/build/lib/*.so* "$root"/build/bin/* "$root/$driver" "$root/$panel"; do
  [[ -f $file && ! -L $file ]] || continue
  need=$(objdump -T "$file" | grep -oE 'GLIBC_2\.[0-9]+' | sort -Vu | tail -1 | cut -d_ -f2 || true)
  [[ -z $need || $(printf '%s\n' "$need" "$max_glibc" | sort -V | tail -1) == "$max_glibc" ]] || {
    echo "${file#"$root"/} needs glibc $need, newer than $max_glibc: it would not start on older SteamOS builds" >&2
    echo "(objdump -T shows which symbols; panel/glibc_compat.h shows how to bind them to older versions)" >&2
    exit 2
  }
done

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
tar -C "$root" --exclude=./.git --exclude=./.idea --exclude=./.venv --exclude=./runtime --exclude=./build \
  --exclude=./dist --exclude=./hand-ray/build --exclude=./RELEASE --exclude='*.blend1' \
  --exclude=./panel/build --exclude=__pycache__ --exclude='*.pyc' \
  --exclude=./backends/umetrack --exclude=./addons --exclude=./LICENSES/CC-BY-NC-4.0.txt \
  --exclude=./.claude --exclude=./.serena --exclude=./additional_docs --exclude=./docs/plans --exclude=./docs/ideas \
  --exclude=./calibration/frame-camera-rig.json -cf - . |
  tar -C "$stage" -xf -
if nc=$(grep -rlIE '^[#/* -]*SPDX-License-[I]dentifier: *CC-BY-NC' "$stage"); [[ -n $nc ]]; then
  echo "non-commercial files in the MIT release: ${nc//$stage\//}" >&2
  exit 1
fi
if nc=$(find "$stage" -name 'umetrack_*' -o -name '*.torch' -o -path "$stage/addons*"); [[ -n $nc ]]; then
  echo "UmeTrack files in the MIT release: ${nc//$stage\//}" >&2
  exit 1
fi
if links=$(find "$stage" -type l -lname '/*'); [[ -n $links ]]; then
  echo "links to absolute paths in the release (copy the files instead): ${links//$stage\//}" >&2
  exit 1
fi
mkdir -p "$stage/build" "$stage/panel/build"
cp -a "$root/build/lib" "$stage/build/lib"
cp -a "$root/build/bin" "$stage/build/bin"
rm -f "$stage/build/lib/libfht_backend_umetrack.so"
if nc_libs=$(find "$stage/build" -name 'libfht_backend_umetrack*'); [[ -n $nc_libs ]]; then
  echo "the UmeTrack backend in the MIT release: ${nc_libs//$stage\//}" >&2
  exit 1
fi
"$root/runtime/bin/python3" "$root/tools/notices.py" --check
"$root/runtime/bin/python3" "$root/tools/notices.py" --licenses "$stage/licenses"
cp "$root/$panel" "$stage/$panel"
cp "$opencv_license" "$stage/build/lib/LICENSE-opencv.txt"
cp "$root/backends/mercury/third_party/onnxruntime/LICENSE" "$stage/build/lib/LICENSE-onnxruntime.txt"
cat > "$stage/build/lib/README.txt" << 'EOF'
Prebuilt for the Steam Frame (Linux aarch64) by scripts/make-release.sh:
  libframehand_mercury_v10.so  this repository's backends/mercury/ bridge with Monado's Mercury hand tracker
                               (BSL-1.0, https://gitlab.freedesktop.org/monado/monado, patched by backends/mercury/*.patch)
                               and Eigen 3.4.0 (MPL-2.0, https://gitlab.com/libeigen/eigen/-/tree/3.4.0)
  libfht_backend_mercury.so    the same Mercury build as a hand tracking backend (ABI v1, include/fht/fht_backend.h),
                               which the worker runs through libfht_core.so
  libopencv_core, _imgproc     OpenCV 4.6.0, unmodified (Apache-2.0, LICENSE-opencv.txt)
  libonnxruntime               ONNX Runtime 1.22.1, from the onnxruntime wheel (MIT, LICENSE-onnxruntime.txt)
  libfht_core.so               this repository's core/ (MIT): model catalog, backends, head poses, Session Recorder
                               replay;
                               ../bin/ has its tools (fht-catalog, fht-replay-info, fht-head-probe)
The release also carries ../../runtime/: CPython 3.12 from python-build-standalone
(https://github.com/astral-sh/python-build-standalone; PSF-2.0 and the licenses of the libraries it links,
see runtime/lib/python3.12/LICENSE.txt) with the numpy and opencv-python-headless wheels, whose licenses are
in runtime/lib/python3.12/site-packages/*.dist-info/.
backends/mercury/build.sh rebuilds all of it from source.
EOF
# The Python the tracker runs on, with only the packages it imports
FHT_RUNTIME="$stage/runtime" bash "$root/scripts/setup-python.sh" --release
printf '%s\n' "$version" > "$stage/RELEASE"

mkdir -p "$root/dist"
tar -C "$stage" --owner=0 --group=0 --numeric-owner -czf "$root/dist/$name" .
(cd "$root/dist" && sha256sum "$name" > "$name.sha256")
echo "release $version: dist/$name ($(du -h "$root/dist/$name" | cut -f1)), dist/$name.sha256"
