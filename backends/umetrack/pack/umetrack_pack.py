#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Builds UmeTrack's model folder (weights included). Non-commercial: part of the UmeTrack add-on
(backends/umetrack/NOTICE.md).

scripts/make-umetrack-asset.sh runs this to build the model folder the add-on ships, with Meta's weights under their
CC BY-NC 4.0 notice; anyone can run it to rebuild the same bytes. It downloads Meta's checkpoint from GitHub at the
pinned commit (or takes --checkpoint), reads its tensors without PyTorch, folds BatchNorm exactly as the release
export did, and writes the weight files the graphs reference (graphs/layout.json). It also copies the graphs and data
files layout.json lists, among them the head graphs and the backbone's layer list for the ncnn backbone. Every input
and output is checked against the SHA-256 recorded at release: the build gives exactly the files that were tested, or
none.

    python3 umetrack_pack.py [--checkpoint FILE] [--graphs DIR] [--out DIR]

--checkpoint: use a copy of pretrained_weights.torch you already have instead of downloading it.
--out: default $XDG_DATA_HOME/frame-hand-tracking/models/umetrack (~/.local/share/...), where the model catalog
looks. Needs Python 3.9+ and numpy. export/export.py imports this file, so release and headset share one code path.
"""
import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np

COMMIT = 'e263ec0844abf73457468a050a75853444d33d69'
CHECKPOINT = {
    'url': f'https://raw.githubusercontent.com/facebookresearch/UmeTrack/{COMMIT}/pretrained_models/'
           'pretrained_weights.torch',
    'sha256': '72eab0ea2c5c4518188ede4cf62e98f62eb1e4ef13628c0f20ad3fc56d1bf18d',
    'size': 17128329,
}
LAYOUT_FORMAT = 1
HERE = Path(__file__).resolve().parent
DEFAULT_GRAPHS = HERE.parent / 'graphs'


def log(message):
    print(f'[umetrack] {message}', flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class _Storage:
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype).newbyteorder('<')


_FLOAT, _LONG = _Storage('float32'), _Storage('int64')


def _rebuild_tensor(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    size, stride, offset = tuple(int(n) for n in size), tuple(int(n) for n in stride), int(offset)
    if len(size) != len(stride) or offset < 0 or any(n < 0 for n in size) or any(n < 0 for n in stride):
        raise pickle.UnpicklingError('a tensor with an impossible layout')
    if 0 in size:
        return np.zeros(size, storage.dtype)
    last = offset + sum((n - 1) * st for n, st in zip(size, stride))
    if last >= storage.size:
        raise pickle.UnpicklingError('a tensor reaches outside its storage')
    view = np.lib.stride_tricks.as_strided(storage[offset:], shape=size,
                                           strides=tuple(st * storage.dtype.itemsize for st in stride))
    return np.array(view, copy=True, order='C')


class _Unpickler(pickle.Unpickler):
    _ALLOWED = {('collections', 'OrderedDict'): collections.OrderedDict,
                ('torch._utils', '_rebuild_tensor_v2'): _rebuild_tensor,
                ('torch', 'FloatStorage'): _FLOAT,
                ('torch', 'LongStorage'): _LONG}

    def __init__(self, data, storage):
        super().__init__(io.BytesIO(data))
        self._storage = storage

    def find_class(self, module, name):
        try:
            return self._ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f'{module}.{name} is not allowed in a weights file') from None

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == 'storage' and isinstance(pid[1], _Storage)):
            raise pickle.UnpicklingError('a weights file may only refer to tensor storages')
        _, kind, key, _location, numel = pid
        return self._storage(kind, str(key), int(numel))


def read_checkpoint(path):
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        pickles = [n for n in names if n == 'data.pkl' or n.endswith('/data.pkl')]
        if len(pickles) != 1:
            raise ValueError(f'{path}: not a PyTorch checkpoint (no single data.pkl)')
        prefix = pickles[0][:-len('data.pkl')]
        if prefix + 'byteorder' in names and z.read(prefix + 'byteorder').strip() != b'little':
            raise ValueError(f'{path}: big-endian checkpoints are not supported')
        storages = {}

        def storage(kind, key, numel):
            if key not in storages:
                raw = z.read(f'{prefix}data/{key}')
                if len(raw) < numel * kind.dtype.itemsize:
                    raise pickle.UnpicklingError(f'storage {key} is shorter than it claims')
                storages[key] = np.frombuffer(raw, dtype=kind.dtype, count=numel)
            return storages[key]

        state = _Unpickler(z.read(pickles[0]), storage).load()
    if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, np.ndarray)
                                              for k, v in state.items()):
        raise ValueError(f'{path}: holds something other than named tensors')
    return dict(state)


def fold(state, folds):
    out = dict(state)
    for f in folds:
        conv, bn, eps = f['conv'], f['bn'], float(f['eps'])

        def f8(key):
            return state[key].astype(np.float64)

        s = f8(f'{bn}.weight') / np.sqrt(f8(f'{bn}.running_var') + eps)
        weight = f8(f'{conv}.weight') * s.reshape(-1, 1, 1, 1)
        conv_bias = f8(f'{conv}.bias') if f'{conv}.bias' in state else 0.0
        bias = f8(f'{bn}.bias') + (conv_bias - f8(f'{bn}.running_mean')) * s
        out[f'{conv}.weight'] = weight.astype(np.float32)
        out[f'{conv}.bias'] = bias.astype(np.float32)
        for name in ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked'):
            out.pop(f'{bn}.{name}', None)
    return out


def to_fp16(a, min_positive=5.96e-08, max_finite=65504.0):
    a = np.asarray(a, np.float32)
    a = np.where(np.logical_and(0 < a, a < min_positive), min_positive, a)
    a = np.where(np.logical_and(-min_positive < a, a < 0), -min_positive, a)
    a = np.where(np.logical_and(max_finite < a, a < float('inf')), max_finite, a)
    a = np.where(np.logical_and(float('-inf') < a, a < -max_finite), -max_finite, a)
    return np.float16(a)


def tensor_bytes(entry, values):
    a = values[entry['key']]
    if entry['dtype'] == 'float16':
        a = to_fp16(a)
    elif entry['dtype'] == 'float32':
        a = np.asarray(a, np.float32)
    else:
        raise ValueError(f"{entry['key']}: unsupported dtype {entry['dtype']}")
    if list(a.shape) != list(entry['shape']):
        raise ValueError(f"{entry['key']}: shape {list(a.shape)}, the layout says {entry['shape']}")
    raw = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<')).tobytes()
    if len(raw) != entry['length']:
        raise ValueError(f"{entry['key']}: {len(raw)} bytes, the layout says {entry['length']}")
    return raw


def weights_bytes(tensors, values):
    data = bytearray(max((t['offset'] + t['length'] for t in tensors), default=0))
    for t in tensors:
        data[t['offset']:t['offset'] + t['length']] = tensor_bytes(t, values)
    return bytes(data)


def default_out():
    base = os.environ.get('XDG_DATA_HOME') or os.path.join(os.path.expanduser('~'), '.local', 'share')
    return Path(base) / 'frame-hand-tracking' / 'models' / 'umetrack'


def download_checkpoint(folder):
    path = Path(folder) / 'pretrained_weights.torch'
    url = CHECKPOINT['url']
    log(f'downloading Meta\'s UmeTrack weights ({CHECKPOINT["size"] / 1e6:.1f} MB) from {url.split("/")[2]}')
    request = urllib.request.Request(url, headers={'User-Agent': 'frame-hand-tracking'})
    h, size = hashlib.sha256(), 0
    with urllib.request.urlopen(request, timeout=120) as response, open(path, 'wb') as f:
        for block in iter(lambda: response.read(1 << 20), b''):
            size += len(block)
            if size > CHECKPOINT['size']:
                raise SystemExit(f'{url} is larger than the tested file: not using it')
            h.update(block)
            f.write(block)
    if size != CHECKPOINT['size'] or h.hexdigest() != CHECKPOINT['sha256']:
        raise SystemExit(f'{url} is not the file this was tested with (SHA-256 differs): not using it')
    return path


def build(checkpoint, graphs, out):
    layout = json.loads((graphs / 'layout.json').read_text(encoding='utf-8'))
    if layout.get('format') != LAYOUT_FORMAT:
        raise SystemExit(f'{graphs}/layout.json: format {layout.get("format")!r}, this packer reads {LAYOUT_FORMAT}')
    if layout['checkpoint']['sha256'] != CHECKPOINT['sha256']:
        raise SystemExit('the graphs were exported from another checkpoint than this packer downloads')
    if sha256_file(checkpoint) != CHECKPOINT['sha256']:
        raise SystemExit(f'{checkpoint} is not Meta\'s pretrained_weights.torch at {COMMIT[:7]} (SHA-256 differs)')
    log('reading the checkpoint and folding BatchNorm')
    values = fold(read_checkpoint(checkpoint), layout['folds'])
    out = Path(out)
    stage = out.with_name(out.name + '.building')
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    files = []
    for name, info in layout['weights'].items():
        data = weights_bytes(info['tensors'], values)
        if hashlib.sha256(data).hexdigest() != info['sha256']:
            shutil.rmtree(stage, ignore_errors=True)
            raise SystemExit(f'{name}: the built weights differ from the release\'s (SHA-256): not installing them')
        (stage / name).write_bytes(data)
        files.append({'path': name, 'sha256': info['sha256'], 'role': info['role']})
        log(f'{name}: {len(data) / 1e6:.1f} MB, matches the release')
    for name, info in {**layout['graphs'], **layout.get('data', {})}.items():
        if sha256_file(graphs / name) != info['sha256']:
            shutil.rmtree(stage, ignore_errors=True)
            raise SystemExit(f'{graphs / name} is not the graph listed in layout.json')
        shutil.copyfile(graphs / name, stage / name)
        files.append({'path': name, 'sha256': info['sha256'], 'role': info['role']})
    for extra in (HERE.parent / 'NOTICE.md', HERE.parents[2] / 'LICENSES' / 'CC-BY-NC-4.0.txt'):
        if extra.is_file():
            shutil.copyfile(extra, stage / extra.name)
    manifest = dict(layout['manifest'], files=files)
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    old = out.with_name(out.name + '.old')
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    stage.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    log(f'built in {out}')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--checkpoint', type=Path, help="Meta's pretrained_weights.torch, instead of downloading it")
    p.add_argument('--graphs', type=Path, default=DEFAULT_GRAPHS, help='the shipped graphs and layout.json')
    p.add_argument('--out', type=Path, default=None, help='where the model goes (default: the catalog\'s user folder)')
    a = p.parse_args()
    out = a.out or default_out()
    if a.checkpoint:
        build(a.checkpoint, a.graphs, out)
        return 0
    with tempfile.TemporaryDirectory(prefix='umetrack-') as tmp:
        build(download_checkpoint(tmp), a.graphs, out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
