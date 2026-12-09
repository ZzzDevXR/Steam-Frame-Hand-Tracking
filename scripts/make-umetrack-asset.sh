#!/bin/bash
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
version=${1:?usage: scripts/make-umetrack-asset.sh <version>}
name=frame-hand-tracking-umetrack-aarch64.tar.gz
python=${FHT_PYTHON:-python3}
[[ -x $root/runtime/bin/python3 && -z ${FHT_PYTHON:-} ]] && python=$root/runtime/bin/python3
umetrack=$root/backends/umetrack
backend=${FHT_UMETRACK_BACKEND:-$root/build/cmake-frame-umetrack/out/lib/libfht_backend_umetrack.so}
max_glibc=${FHT_MAX_GLIBC:-2.38}

[[ -f $backend ]] || { echo "$backend missing: cmake --preset frame-umetrack && cmake --build --preset frame-umetrack" >&2; exit 1; }
exports=$(nm -D --defined-only "$backend" | awk '$2 ~ /^[TtWi]$/ {print $3}' | sort -u)
[[ $exports == fht_backend_entry ]] || { echo "$backend exports more than fht_backend_entry: $exports" >&2; exit 1; }
need=$(objdump -T "$backend" | grep -oE 'GLIBC_2\.[0-9]+' | sort -Vu | tail -1 | cut -d_ -f2 || true)
if [[ -n $need ]] && [[ $(printf '%s\n%s\n' "$need" "$max_glibc" | sort -V | tail -1) != "$max_glibc" ]]; then
  echo "$backend needs glibc $need, newer than $max_glibc" >&2
  exit 1
fi
unexpected=$(objdump -p "$backend" | awk '/NEEDED/ {print $2}' |
             grep -vE '^(libonnxruntime\.so\.1|libstdc\+\+\.so\.6|libm\.so\.6|libgcc_s\.so\.1|libc\.so\.6|ld-linux-aarch64\.so\.1)$' || true)
[[ -z $unexpected ]] || { echo "$backend needs libraries the release doesn't ship: $unexpected" >&2; exit 1; }
if nm -C "$backend" 2>/dev/null | grep -q ' ncnn::Net::'; then
  [[ -f $root/build/ncnn/LICENSE-ncnn.txt ]] || { echo "the backend has ncnn but build/ncnn/LICENSE-ncnn.txt is missing: run backends/umetrack/build_ncnn.sh" >&2; exit 1; }
fi

"$python" - "$umetrack/graphs" << 'PY'
import hashlib, json, sys
from pathlib import Path
graphs = Path(sys.argv[1])
layout = json.loads((graphs / 'layout.json').read_text(encoding='utf-8'))
listed = {**layout['graphs'], **layout.get('data', {})}
for name, info in listed.items():
    if hashlib.sha256((graphs / name).read_bytes()).hexdigest() != info['sha256']:
        sys.exit(f'{name} is not the file layout.json lists: export again (backends/umetrack/export/export.py)')
extra = sorted(p.name for p in graphs.iterdir() if p.name != 'layout.json' and p.name not in listed)
if extra:
    sys.exit('unexpected files in backends/umetrack/graphs: ' + ', '.join(extra))
PY

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
addon=$stage/addons/umetrack
mkdir -p "$addon/models" "$stage/build/lib"

checkpoint=()
if [[ -n ${FHT_UMETRACK_CHECKPOINT:-} ]]; then checkpoint=(--checkpoint "$FHT_UMETRACK_CHECKPOINT"); fi
"$python" "$umetrack/pack/umetrack_pack.py" --graphs "$umetrack/graphs" --out "$addon/models/umetrack" "${checkpoint[@]}"

cp "$backend" "$stage/build/lib/libfht_backend_umetrack.so"
strip --strip-unneeded "$stage/build/lib/libfht_backend_umetrack.so"
cp "$umetrack/NOTICE.md" "$addon/NOTICE.md"
"$python" "$root/tools/notices.py" --check
"$python" "$root/tools/notices.py" --licenses "$addon/licenses" --asset umetrack
mkdir -p "$addon/LICENSES"
cp "$root/LICENSES/CC-BY-NC-4.0.txt" "$addon/LICENSES/"

"$python" - "$stage" "$umetrack/graphs/layout.json" << 'PY'
import hashlib, json, sys
from pathlib import Path
stage, layout = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
model = stage / 'addons/umetrack/models/umetrack'
pinned = {**layout['weights'], **layout['graphs'], **layout.get('data', {})}
for path in sorted(stage.rglob('*')):
    if not path.is_file():
        continue
    rel = path.relative_to(stage).as_posix()
    if path.suffix in ('.torch', '.pt', '.pth', '.pkl'):
        sys.exit(f'a checkpoint in the UmeTrack asset: {rel}')
    if path.suffix in ('.bin', '.onnx') and (path.parent != model or path.name not in pinned):
        sys.exit(f'unexpected model data in the UmeTrack asset: {rel}')
for name, info in pinned.items():
    if hashlib.sha256((model / name).read_bytes()).hexdigest() != info['sha256']:
        sys.exit(f'{name} is not the file layout.json pins')
manifest = json.loads((model / 'manifest.json').read_text(encoding='utf-8'))
if not manifest.get('license', {}).get('noncommercial'):
    sys.exit('the model manifest does not mark the model non-commercial')
PY
catalog=${FHT_CATALOG:-$root/build/bin/fht-catalog}
if [[ -x $catalog ]]; then
  status=$(env -u FHT_MODEL_PATH -u FHT_BACKEND_PATH HOME=/nonexistent XDG_DATA_HOME=/nonexistent \
           "$catalog" "$stage" | "$python" -c '
import json, sys
models = {m["id"]: m for m in json.load(sys.stdin)["models"]}
m = models.get("umetrack")
print(m["status"] + " (" + m["source"] + ")" if m else "missing")') || true
  [[ $status == "ok (addon)" ]] || { echo "the catalog does not find a usable UmeTrack in the asset: $status" >&2; exit 1; }
fi
printf '%s\n' "$version" > "$addon/UMETRACK_RELEASE"

mkdir -p "$root/dist"
tar -C "$stage" --owner=0 --group=0 --numeric-owner -czf "$root/dist/$name" .
(cd "$root/dist" && sha256sum "$name" > "$name.sha256")
echo "UmeTrack add-on $version: dist/$name ($(du -h "$root/dist/$name" | cut -f1)), dist/$name.sha256"
