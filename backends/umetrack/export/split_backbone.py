#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Splits UmeTrack's exported graphs at the end of the image backbone, so the backbone can run in ncnn. Non-commercial:
part of the UmeTrack add-on (backends/umetrack/NOTICE.md). Needs onnx, onnxruntime and numpy, not PyTorch: export.py
runs it last, and it runs on its own on graphs that are already exported.

    python split_backbone.py [--graphs backends/umetrack/graphs] [--checkpoint pretrained_weights.torch]

For each exported graph (1 view, 2 views, sizing; fp32 and fp16) it writes a head graph, <graph>_head_<precision>.onnx:
the same graph from the backbone's output on. It takes `features` [hands, views, 72, 6, 6] (float32, the backbone's
output for each crop) instead of `images`; everything else is unchanged, including the weights, which stay in the
shared weight files. It also writes umetrack_backbone.json: the backbone as a list of layers (convolutions with the
places of their weights in both weight files, the max pool, the residual adds), from which the backend builds an ncnn
network. Both are added to layout.json, so the packer installs them and the release checks them.

With --checkpoint (Meta's pretrained_weights.torch) it builds the weight files with the packer and checks, on random
inputs, that every head graph fed with its full graph's own backbone output gives the full graph's outputs, and that
the layer list, run in numpy, gives the full graph's backbone output. The results go into layout.json ("checks").
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pack'))
import umetrack_pack as pack  # noqa: E402

BACKBONE = '/_image_backbone/'
END = '/_image_backbone/_image_backbone.1/Conv_output_0'
FEATURES = 'features'
CHANNELS, SIZE, CROP = 72, 6, 96
DESCRIPTION = 'umetrack_backbone.json'


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def attributes(node):
    import onnx
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def constant_value(graph, name):
    from onnx import numpy_helper
    for n in graph.node:
        if n.op_type == 'Constant' and n.output[0] == name:
            return numpy_helper.to_array(n.attribute[0].t)
    return None


def head_graph(full, views):
    import onnx
    from onnx import TensorProto, helper
    m = copy.deepcopy(full)
    g = m.graph
    producers = {o: n for n in g.node for o in n.output}
    consumers = {}
    for n in g.node:
        for t in n.input:
            consumers.setdefault(t, []).append(n)
    if 'images' not in [i.name for i in g.input] or END not in producers:
        raise SystemExit(f'{g.name}: no images input or no backbone output {END}')
    backbone = {id(n) for n in g.node if n.name.startswith(BACKBONE)}
    image_like = {'images'} | {n.output[0] for n in g.node if n.op_type == 'Cast' and n.input[0] == 'images'}
    shapes = []
    for n in g.node:
        if not any(t in image_like for t in n.input):
            continue
        if n.op_type == 'Shape':
            shapes.append(n)
        elif n.op_type == 'Cast' and n.input[0] == 'images':
            pass
        elif n.op_type == 'Reshape' and all(id(c) in backbone for c in consumers.get(n.output[0], [])):
            pass
        else:
            raise SystemExit(f'{g.name}: {n.name} ({n.op_type}) reads the images, so the graph cannot be split')
    for s in shapes:
        for c in consumers.get(s.output[0], []):
            index = constant_value(g, c.input[1]) if c.op_type == 'Gather' and len(c.input) > 1 else None
            if index is None or int(index) != 0 or attributes(c).get('axis', 0) != 0:
                raise SystemExit(f'{g.name}: {s.name} is used for more than the hand count ({c.name})')
        s.input[0] = FEATURES
    last_conv = producers[END]
    weight_type = {i.name: i.data_type for i in g.initializer}[last_conv.input[1]]
    fp16 = weight_type == TensorProto.FLOAT16
    new = [helper.make_node('Constant', [], ['/split/features_shape'], name='/split/Constant',
                            value=helper.make_tensor('/split/features_shape_value', TensorProto.INT64, [4],
                                                     [-1, CHANNELS, SIZE, SIZE]))]
    if fp16:
        new.append(helper.make_node('Reshape', [FEATURES, '/split/features_shape'], ['/split/features_flat'],
                                    name='/split/Reshape'))
        new.append(helper.make_node('Cast', ['/split/features_flat'], [END], name='/split/Cast',
                                    to=TensorProto.FLOAT16))
    else:
        new.append(helper.make_node('Reshape', [FEATURES, '/split/features_shape'], [END], name='/split/Reshape'))
    kept = [n for n in g.node if id(n) not in backbone]
    producers = {o: n for n in new + kept for o in n.output}
    needed, stack, used = set(), [o.name for o in g.output], set()
    while stack:
        t = stack.pop()
        if t in used:
            continue
        used.add(t)
        n = producers.get(t)
        if n is not None and id(n) not in needed:
            needed.add(id(n))
            stack.extend(n.input)
    available = {i.name for i in g.input} | {i.name for i in g.initializer} | {FEATURES, ''}
    pending, nodes = [n for n in new + kept if id(n) in needed], []
    while pending:
        ready = [n for n in pending if all(t in available for t in n.input)]
        if not ready:
            raise SystemExit(f'{g.name}: the head graph has a cycle or a missing input')
        for n in ready:
            nodes.append(n)
            available.update(n.output)
        pending = [n for n in pending if all(id(n) != id(r) for r in ready)]
    del g.node[:]
    g.node.extend(nodes)
    inputs = [i for i in g.input if i.name != 'images' and i.name in used]
    del g.input[:]
    g.input.append(helper.make_tensor_value_info(FEATURES, TensorProto.FLOAT,
                                                 ['hands', views, CHANNELS, SIZE, SIZE]))
    g.input.extend(inputs)
    initializers = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(initializers)
    produced = {o for n in nodes for o in n.output} - {s.output[0] for s in shapes}
    value_info = [v for v in g.value_info if v.name in produced]
    del g.value_info[:]
    g.value_info.extend(value_info)
    structural_check(m)
    return m


def structural_check(model):
    import onnx
    from onnx import helper
    m = copy.deepcopy(model)
    for i, init in enumerate(m.graph.initializer):
        if init.data_location == onnx.TensorProto.EXTERNAL:
            zeros = np.zeros(list(init.dims), helper.tensor_dtype_to_np_dtype(init.data_type))
            m.graph.initializer[i].CopyFrom(helper.make_tensor(init.name, init.data_type, list(init.dims),
                                                               zeros.tobytes(), raw=True))
    onnx.checker.check_model(m)
    onnx.shape_inference.infer_shapes(m, check_type=True, strict_mode=True)


def backbone_layers(full):
    g = full.graph
    nodes = [n for n in g.node if n.name.startswith(BACKBONE)]
    consumers = {}
    for n in g.node:
        for t in n.input:
            consumers[t] = consumers.get(t, 0) + 1
    dims = {i.name: list(i.dims) for i in g.initializer}
    ids = {nodes[0].input[0]: 0}
    layers, by_out = [], {}

    def new_id(name):
        ids[name] = len(set(ids.values()))
        return ids[name]

    for n in nodes:
        a = attributes(n)
        if n.op_type == 'Conv':
            w, b = n.input[1], n.input[2] if len(n.input) > 2 else None
            if b is None or not w.startswith('m.') or not b.startswith('m.'):
                raise SystemExit(f'{n.name}: a convolution without a checkpoint bias')
            cout, cin, kh, kw = dims[w]
            stride, pad = a.get('strides', [1, 1]), a.get('pads', [0, 0, 0, 0])
            if kh != kw or stride[0] != stride[1] or len(set(pad)) != 1 or a.get('dilations', [1, 1]) != [1, 1] \
                    or a.get('group', 1) != 1 or list(a.get('kernel_shape', [kh, kw])) != [kh, kw]:
                raise SystemExit(f'{n.name}: not a square, dense, evenly padded convolution')
            layer = {'op': 'conv', 'in': ids[n.input[0]], 'out': new_id(n.output[0]), 'cin': cin, 'cout': cout,
                     'kernel': kh, 'stride': stride[0], 'pad': pad[0], 'relu': 0, 'weight': w[2:], 'bias': b[2:]}
        elif n.op_type == 'Relu':
            src = ids[n.input[0]]
            layer = by_out.get(src)
            if layer is None or layer['op'] == 'maxpool' or layer['relu'] or consumers[n.input[0]] != 1:
                raise SystemExit(f'{n.name}: a ReLU that cannot be fused into the layer before it')
            layer['relu'] = 1
            ids[n.output[0]] = src
            continue
        elif n.op_type == 'MaxPool':
            k, stride, pad = a['kernel_shape'], a.get('strides', [1, 1]), a.get('pads', [0, 0, 0, 0])
            if k[0] != k[1] or stride[0] != stride[1] or len(set(pad)) != 1 or a.get('ceil_mode', 0) != 0 \
                    or a.get('dilations', [1, 1]) != [1, 1]:
                raise SystemExit(f'{n.name}: not a square max pool that rounds down')
            layer = {'op': 'maxpool', 'in': ids[n.input[0]], 'out': new_id(n.output[0]), 'kernel': k[0],
                     'stride': stride[0], 'pad': pad[0]}
        elif n.op_type == 'Add':
            layer = {'op': 'add', 'in': ids[n.input[0]], 'in2': ids[n.input[1]], 'out': new_id(n.output[0]),
                     'relu': 0}
        else:
            raise SystemExit(f'{n.name}: {n.op_type} is not a backbone layer this knows')
        layers.append(layer)
        by_out[layer['out']] = layer
    size, chans = {0: CROP}, {0: 1}
    for l in layers:
        if l['op'] == 'add':
            if (size[l['in']], chans[l['in']]) != (size[l['in2']], chans[l['in2']]):
                raise SystemExit('an add of tensors of different sizes')
            size[l['out']], chans[l['out']] = size[l['in']], chans[l['in']]
            continue
        if l['op'] == 'conv' and chans[l['in']] != l['cin']:
            raise SystemExit(f"a convolution expects {l['cin']} channels, gets {chans[l['in']]}")
        size[l['out']] = (size[l['in']] + 2 * l['pad'] - l['kernel']) // l['stride'] + 1
        chans[l['out']] = l['cout'] if l['op'] == 'conv' else chans[l['in']]
    out = ids[END]
    if (chans[out], size[out]) != (CHANNELS, SIZE):
        raise SystemExit(f'the backbone ends in {chans[out]} x {size[out]}, not {CHANNELS} x {SIZE}')
    return layers, out


def describe(layers, out, layout, source):
    keys = sorted({l[k] for l in layers if l['op'] == 'conv' for k in ('weight', 'bias')})
    weights = {}
    for file, info in layout['weights'].items():
        by_key = {t['key']: t for t in info['tensors']}
        weights[file] = {'role': info['role'], 'tensors': {
            k: {f: by_key[k][f] for f in ('dtype', 'shape', 'offset', 'length')} for k in keys}}
    return {
        'format': 1,
        'about': 'UmeTrack\'s image backbone for runtimes other than ONNX Runtime, written by '
                 'backends/umetrack/export/split_backbone.py from source_graph. Tensors are numbered; 0 is one '
                 '96 x 96 crop (1 channel, 0..1). Convolutions are dense, square and evenly padded, with OIHW '
                 'weights and a bias (BatchNorm folded in); relu 1 means a ReLU follows. The max pool rounds down. '
                 'The head graphs (*_head_*.onnx) take the output tensor of every crop as `features`.',
        'source_graph': source,
        'input': {'tensor': 0, 'channels': 1, 'size': CROP},
        'output': {'tensor': out, 'channels': CHANNELS, 'size': SIZE},
        'layers': layers,
        'weights': weights,
    }


def rigid(rng, scale_t=0.1):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    t = np.eye(4)
    t[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    t[:3, 3] = rng.normal(size=3) * scale_t
    return t


def random_inputs(rng, hands, views, hand_model):
    def scale(f):
        s = np.eye(4)
        s[2, 2] = f / 200.0
        return s
    xf_view = np.zeros((hands, views, 4, 4), np.float32)
    xf_canon = np.zeros((hands, 4, 4), np.float32)
    for b in range(hands):
        e = [rigid(rng) for _ in range(views)]
        f = rng.uniform(120, 260, size=views)
        if views == 1:
            xf_view[b, 0], xf_canon[b] = scale(f[0]), np.eye(4)
        else:
            s0inv_e0 = np.linalg.inv(scale(f[0])) @ e[0]
            for v in range(views):
                xf_view[b, v] = s0inv_e0 @ np.linalg.inv(e[v]) @ scale(f[v])
            xf_canon[b] = scale(f[0])
    axes = np.asarray(hand_model['joint_rotation_axes'], np.float32)
    rest = np.asarray(hand_model['joint_rest_positions'], np.float32) * 0.001
    return {'images': rng.random((hands, views, CROP, CROP)).astype(np.float32), 'xf_view': xf_view,
            'xf_canon': xf_canon, 'mem_in': (rng.random((hands, 18, SIZE, SIZE)).astype(np.float32) - 0.5),
            'xf_mem': np.tile(np.eye(4, dtype=np.float32), (hands, 1, 1)),
            'skel_axes': np.tile(axes[None], (hands, 1, 1)), 'skel_rest': np.tile(rest[None], (hands, 1, 1))}


def run_description(desc, weights, crop):
    info = weights['tensors']

    def tensor(key, data):
        t = info[key]
        return np.frombuffer(data, '<f4', int(np.prod(t['shape'])), t['offset']).reshape(t['shape']).astype(np.float64)

    data = weights['data']
    t = {0: crop.astype(np.float64)[None]}
    for l in desc['layers']:
        x = t[l['in']]
        if l['op'] == 'conv':
            w, b, k, s, p = tensor(l['weight'], data), tensor(l['bias'], data), l['kernel'], l['stride'], l['pad']
            xp = np.pad(x, ((0, 0), (p, p), (p, p)))
            cols = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(1, 2))[:, ::s, ::s]
            h, wd = cols.shape[1], cols.shape[2]
            y = (cols.transpose(1, 2, 0, 3, 4).reshape(h * wd, -1) @ w.reshape(w.shape[0], -1).T + b).T
            y = y.reshape(w.shape[0], h, wd)
        elif l['op'] == 'maxpool':
            k, s, p = l['kernel'], l['stride'], l['pad']
            xp = np.pad(x, ((0, 0), (p, p), (p, p)), constant_values=-np.inf)
            y = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(1, 2))[:, ::s, ::s].max(axis=(3, 4))
        else:
            y = x + t[l['in2']]
        t[l['out']] = np.maximum(y, 0) if l.get('relu') else y
    return t[desc['output']['tensor']]


def check(graphs_dir, layout, heads, desc, checkpoint):
    import onnx
    from onnx import helper, TensorProto
    import onnxruntime as ort
    values = pack.fold(pack.read_checkpoint(checkpoint), layout['folds'])
    hand_model = json.loads((graphs_dir / 'umetrack_hand_model.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(7)
    results = {}
    with tempfile.TemporaryDirectory(prefix='umetrack-split-') as tmp:
        tmp = Path(tmp)
        files = {}
        for name, info in layout['weights'].items():
            data = pack.weights_bytes(info['tensors'], values)
            if sha256_bytes(data) != info['sha256']:
                raise SystemExit(f'{name}: built weights differ from layout.json')
            (tmp / name).write_bytes(data)
            files[info['role']] = data
        for full_file, (head_file, head) in heads.items():
            info = layout['graphs'][full_file]
            views = info['views']
            full = onnx.load(str(graphs_dir / full_file), load_external_data=False)
            probe = copy.deepcopy(full)
            elem = TensorProto.FLOAT16 if info['precision'] == 'fp16' else TensorProto.FLOAT
            probe.graph.output.append(helper.make_tensor_value_info(END, elem, None))
            (tmp / full_file).write_bytes(probe.SerializeToString())
            (tmp / head_file).write_bytes(head.SerializeToString(deterministic=True))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            s_full = ort.InferenceSession(str(tmp / full_file), opts, providers=['CPUExecutionProvider'])
            s_head = ort.InferenceSession(str(tmp / head_file), opts, providers=['CPUExecutionProvider'])
            feed = random_inputs(rng, 2, views, hand_model)
            names = [o.name for o in full.graph.output]
            got = s_full.run(names + [END], {i.name: feed[i.name] for i in s_full.get_inputs()})
            features = got[-1].astype(np.float32).reshape(2, views, CHANNELS, SIZE, SIZE)
            head_feed = {i.name: (features if i.name == FEATURES else feed[i.name]) for i in s_head.get_inputs()}
            got_head = s_head.run(names, head_feed)
            diff = max(float(np.max(np.abs(a.astype(np.float64) - b))) for a, b in zip(got[:-1], got_head))
            results[head_file] = diff
            print(f'{head_file}: max |head(backbone) - full| {diff:.1e}')
            if diff > (1e-5 if info['precision'] == 'fp32' else 1e-3):
                raise SystemExit(f'{head_file} does not reproduce {full_file}')
            if full_file == desc['source_graph']:
                weights = {'tensors': desc['weights']['umetrack_weights_fp32.bin']['tensors'],
                           'data': files['weights_fp32']}
                worst = 0.0
                for b in range(2):
                    for v in range(views):
                        y = run_description(desc, weights, feed['images'][b, v])
                        worst = max(worst, float(np.max(np.abs(y - got[-1][b * views + v]))))
                results[DESCRIPTION] = worst
                print(f'{DESCRIPTION} in numpy: max |layers - ONNX Runtime backbone| {worst:.1e}')
                if worst > 1e-4:
                    raise SystemExit(f'{DESCRIPTION} does not reproduce the backbone')
    return results


def split(graphs_dir, checkpoint=None):
    import onnx
    graphs_dir = Path(graphs_dir)
    layout_path = graphs_dir / 'layout.json'
    layout = json.loads(layout_path.read_text(encoding='utf-8'))
    full_graphs = {f: i for f, i in layout['graphs'].items() if '_head_' not in f}
    for f in [f for f in layout['graphs'] if '_head_' in f]:
        (graphs_dir / f).unlink(missing_ok=True)
        del layout['graphs'][f]
    heads, described = {}, None
    for full_file, info in full_graphs.items():
        full = onnx.load(str(graphs_dir / full_file), load_external_data=False)
        layers, out = backbone_layers(full)
        if described is None:
            described = (layers, out)
        elif (layers, out) != described:
            raise SystemExit(f'{full_file}: its backbone differs from the other graphs\'')
        head_file = full_file.replace(f'_{info["precision"]}.onnx', f'_head_{info["precision"]}.onnx')
        heads[full_file] = (head_file, head_graph(full, info['views']))
    source = 'umetrack_2view_fp32.onnx'
    desc = describe(*described, layout, source)
    checks = check(graphs_dir, layout, heads, desc, checkpoint) if checkpoint else None
    for full_file, (head_file, head) in heads.items():
        info = full_graphs[full_file]
        data = head.SerializeToString(deterministic=True)
        (graphs_dir / head_file).write_bytes(data)
        layout['graphs'][head_file] = {
            'role': info['role'].replace(f'_{info["precision"]}', f'_head_{info["precision"]}'),
            'precision': info['precision'], 'views': info['views'], 'size': len(data), 'sha256': sha256_bytes(data),
            'head_of': full_file, 'inputs': [i.name for i in head.graph.input],
            'outputs': [o.name for o in head.graph.output]}
        print(f'{head_file}: {len(data) / 1e3:.0f} kB, {len(head.graph.node)} nodes, sha256 {sha256_bytes(data)[:16]}')
    data = (json.dumps(desc, indent=1) + '\n').encode('utf-8')
    (graphs_dir / DESCRIPTION).write_bytes(data)
    layout.setdefault('data', {})[DESCRIPTION] = {'role': 'backbone', 'size': len(data), 'sha256': sha256_bytes(data)}
    print(f'{DESCRIPTION}: {len(desc["layers"])} layers, sha256 {sha256_bytes(data)[:16]}')
    if checks is not None:
        layout.setdefault('checks', {})['split'] = checks
    else:
        layout.get('checks', {}).pop('split', None)
    layout.setdefault('exported_with', {})['split_with_onnx'] = onnx.__version__
    layout_path.write_text(json.dumps(layout, indent=1) + '\n', encoding='utf-8', newline='\n')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--graphs', type=Path, default=HERE.parent / 'graphs', help='the exported graphs and layout.json')
    p.add_argument('--checkpoint', type=Path, help="Meta's pretrained_weights.torch: check the split against it")
    a = p.parse_args()
    if a.checkpoint and pack.sha256_file(a.checkpoint) != pack.CHECKPOINT['sha256']:
        raise SystemExit(f'{a.checkpoint} is not the pinned checkpoint')
    split(a.graphs, a.checkpoint)
    return 0


if __name__ == '__main__':
    sys.exit(main())
