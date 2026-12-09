#!/usr/bin/env python3
# SPDX-FileCopyrightText: Meta Platforms, Inc. and affiliates
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Exports UmeTrack's graphs for a release. Non-commercial: part of the UmeTrack add-on (backends/umetrack/NOTICE.md).
Runs on a PC with PyTorch (pinned in requirements.txt), from Meta's code at commit e263ec0.

    python export.py <UmeTrack checkout at e263ec0> [--out backends/umetrack/graphs]

It writes the 1-view, 2-view and scale graphs in fp32 and fp16 with every weight moved out to external data that is
NOT written here, plus layout.json: what the packer (../pack/umetrack_pack.py) needs to build the weight files
exactly, with their SHA-256. The forward code of UmeNet and UmeNetScale mirrors Meta's (lib/models), cut at the
network's inputs and outputs. Last, split_backbone.py adds the head graphs and the backbone's layer list that the
backend's ncnn backbone uses.

Checks, all on this PC:
- the packer's checkpoint reader against torch.load;
- every exported weight against the packer's BatchNorm fold, bit for bit, and the fp16 ones against ONNX Runtime's
  float16 converter;
- the graphs, with weight files built by the packer, against PyTorch on random inputs;
- the graph interface against Meta's own regress_pose_use_skeleton;
- the head graphs and the backbone's layer list against the full graphs (split_backbone.py).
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
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pack'))
sys.path.insert(0, str(HERE))
import umetrack_pack as pack  # noqa: E402

ALIGN = 64
INPUTS = ['images', 'xf_view', 'xf_canon', 'mem_in', 'xf_mem', 'skel_axes', 'skel_rest']
OUTPUTS = ['joint_angles', 'wrist_pts', 'sigmas', 'mem_out']
SCALE_INPUTS = INPUTS[:5]


class UmeNet(nn.Module):
    def __init__(self, m, views):
        super().__init__()
        self.m, self.views = m, views

    def forward(self, images, xf_view, xf_canon, mem_in, xf_mem, skel_axes, skel_rest):
        from lib.models import model_utils
        fe, B, V = self.m._feature_extractor, images.shape[0], self.views
        feats = fe._image_backbone(images.reshape(B * V, 1, 96, 96))
        if V == 1:
            img = model_utils.apply_ftl_to_feature_maps(xf_view.reshape(B, 4, 4), feats, fe._ftl_ratio)
        else:
            f = model_utils.apply_ftl_to_feature_maps(xf_view.reshape(B * V, 4, 4), feats, fe._ftl_ratio)
            f = f.reshape(B, V * f.shape[1], f.shape[2], f.shape[3])
            img = model_utils.apply_ftl_to_feature_maps(xf_canon, fe._multi_view_fusion(f), fe._ftl_ratio)
        tm = self.m._temporal
        mem = model_utils.apply_ftl_to_feature_maps(xf_mem, mem_in, tm._temporal_ftl_ratio)
        mem_out, fused = tm.forward_one_step(mem, img)
        skel = self.m._skeleton_enc._layers(torch.cat((skel_axes, skel_rest), dim=-1).reshape(B, -1))
        r = self.m._regressor_k
        out = torch.flatten(r._pose_regression_layers(torch.cat([fused, skel], dim=1)), 1)
        ix = r._output_index_ranges
        joint_angles = out[:, ix["joint_angles"][0]:ix["joint_angles"][1]]
        wrist_pts = out[:, ix["wrist_xfs"][0]:ix["wrist_xfs"][1]].reshape(B, -1, 3)
        sigmas = torch.clamp(nn.functional.softplus(
            out[:, ix["landmark_uncertainty_sigmas"][0]:ix["landmark_uncertainty_sigmas"][1]]), min=1e-5)
        return joint_angles, wrist_pts, sigmas, mem_out


class UmeNetScale(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, images, xf_view, xf_canon, mem_in, xf_mem):
        from lib.models import model_utils
        fe, B = self.m._feature_extractor, images.shape[0]
        feats = fe._image_backbone(images.reshape(B * 2, 1, 96, 96))
        f = model_utils.apply_ftl_to_feature_maps(xf_view.reshape(B * 2, 4, 4), feats, fe._ftl_ratio)
        f = f.reshape(B, 2 * f.shape[1], f.shape[2], f.shape[3])
        img = model_utils.apply_ftl_to_feature_maps(xf_canon, fe._multi_view_fusion(f), fe._ftl_ratio)
        tm = self.m._temporal
        mem = model_utils.apply_ftl_to_feature_maps(xf_mem, mem_in, tm._temporal_ftl_ratio)
        _, fused = tm.forward_one_step(mem, img)
        r = self.m._regressor_u
        out = torch.flatten(r._pose_regression_layers(fused), 1)
        ix = r._output_index_ranges
        return torch.exp(out[:, ix["skel_scales"][0]:ix["skel_scales"][1]].reshape(-1))


def find_folds(model):
    folds = []
    for parent_name, parent in model.named_modules():
        kids = list(parent.named_children())
        for i, (name, bn) in enumerate(kids):
            if not isinstance(bn, nn.BatchNorm2d):
                continue
            conv_name = None
            if name.startswith('bn') and isinstance(getattr(parent, 'conv' + name[2:], None), nn.Conv2d):
                conv_name = 'conv' + name[2:]
            elif isinstance(parent, nn.Sequential) and i > 0 and isinstance(kids[i - 1][1], nn.Conv2d):
                conv_name = kids[i - 1][0]
            if conv_name is None:
                continue
            prefix = parent_name + '.' if parent_name else ''
            folds.append({'conv': prefix + conv_name, 'bn': prefix + name, 'eps': float(bn.eps)})
    return folds


def folded_model(reference, folds, values):
    m = copy.deepcopy(reference)
    modules = dict(m.named_modules())
    for f in folds:
        conv = modules[f['conv']]
        conv.weight = nn.Parameter(torch.from_numpy(values[f['conv'] + '.weight'].copy()), requires_grad=False)
        conv.bias = nn.Parameter(torch.from_numpy(values[f['conv'] + '.bias'].copy()), requires_grad=False)
        parent_name, _, bn_name = f['bn'].rpartition('.')
        setattr(modules[parent_name] if parent_name else m, bn_name, nn.Identity())
    return m


def rand_rigid(rng, scale_t=0.1):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = rng.normal(size=3) * scale_t
    return T


def S_of(f):
    S = np.eye(4)
    S[2, 2] = f / 200.0
    return S


def inputs_for(rng, B, V, skel):
    images = rng.random((B, V, 96, 96)).astype(np.float32)
    xf_view = np.zeros((B, V, 4, 4), np.float32)
    xf_canon = np.zeros((B, 4, 4), np.float32)
    E = [[rand_rigid(rng) for _ in range(V)] for _ in range(B)]
    f = rng.uniform(120, 260, size=(B, V))
    for b in range(B):
        if V == 1:
            xf_view[b, 0] = S_of(f[b, 0])
        else:
            s0inv_e0 = np.linalg.inv(S_of(f[b, 0])) @ E[b][0]
            for v in range(V):
                xf_view[b, v] = s0inv_e0 @ np.linalg.inv(E[b][v]) @ S_of(f[b, v])
            xf_canon[b] = S_of(f[b, 0])
    feed = dict(images=images, xf_view=xf_view, xf_canon=xf_canon,
                mem_in=(rng.random((B, 18, 6, 6)).astype(np.float32) - 0.5),
                xf_mem=np.tile(np.eye(4, dtype=np.float32), (B, 1, 1)),
                skel_axes=np.tile(skel[0][None], (B, 1, 1)).astype(np.float32),
                skel_rest=np.tile(skel[1][None], (B, 1, 1)).astype(np.float32))
    return feed, E, f


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def main():
    import onnx
    from onnx import external_data_helper, numpy_helper
    import onnxruntime as ort
    from onnxruntime.transformers.float16 import convert_float_to_float16

    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('umetrack', type=Path, help="Meta's UmeTrack repository at commit e263ec0")
    p.add_argument('--out', type=Path, default=HERE.parent / 'graphs')
    a = p.parse_args()
    ume = a.umetrack.resolve()
    checkpoint = ume / 'pretrained_models' / 'pretrained_weights.torch'
    if pack.sha256_file(checkpoint) != pack.CHECKPOINT['sha256']:
        raise SystemExit(f'{checkpoint} is not the pinned checkpoint ({pack.CHECKPOINT["sha256"][:12]}...)')
    sys.path.insert(0, str(ume))
    from lib.models import regressor as meta_regressor
    from lib.models.model_loader import load_pretrained_model
    from lib.models.umetrack_model import InputFrameData, InputFrameDesc, InputSkeletonData

    state = pack.read_checkpoint(checkpoint)
    torch_state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if list(state) != list(torch_state) or not all(
            np.array_equal(state[k], torch_state[k].numpy()) and state[k].dtype == torch_state[k].numpy().dtype
            for k in state):
        raise SystemExit('the packer reads the checkpoint differently from torch.load')
    print(f'checkpoint: {len(state)} tensors, read the same by the packer and by torch.load')

    reference = load_pretrained_model(str(checkpoint)).eval()
    folds = find_folds(reference)
    values = pack.fold(state, folds)
    model = folded_model(reference, folds, values).eval()
    print(f'batch norms folded: {len(folds)}')

    hand = json.loads((ume / 'dataset' / 'generic_hand_model.json').read_text(encoding='utf-8'))
    skel = (np.asarray(hand['joint_rotation_axes'], np.float64),
            np.asarray(hand['joint_rest_positions'], np.float64) * 0.001)
    rng = np.random.default_rng(0)
    graphs = {
        'umetrack_1view': (UmeNet(model, 1), UmeNet(reference, 1), INPUTS, OUTPUTS, 1),
        'umetrack_2view': (UmeNet(model, 2), UmeNet(reference, 2), INPUTS, OUTPUTS, 2),
        'umetrack_scale': (UmeNetScale(model), UmeNetScale(reference), SCALE_INPUTS, ['scale'], 2),
    }
    work = Path(tempfile.mkdtemp(prefix='umetrack-export-'))
    try:
        protos, feeds = {}, {}
        with torch.no_grad():
            for name, (net, _, ins, outs, views) in graphs.items():
                feed, _, _ = inputs_for(rng, 2, views, skel)
                feeds[name] = {k: feed[k] for k in ins}
                path = work / f'{name}.onnx'
                torch.onnx.export(net.eval(), tuple(torch.from_numpy(feed[k]) for k in ins), str(path),
                                  input_names=ins, output_names=outs,
                                  dynamic_axes={k: {0: 'hands'} for k in ins + outs}, opset_version=17, dynamo=False)
                fp32 = onnx.load(str(path))
                protos[(name, 'fp32')] = fp32
                protos[(name, 'fp16')] = convert_float_to_float16(copy.deepcopy(fp32), keep_io_types=True)

        tensors = {'fp32': {}, 'fp16': {}}
        for (name, precision), proto in protos.items():
            for init in proto.graph.initializer:
                if not init.name.startswith('m.') or init.name[2:] not in values:
                    raise SystemExit(f'{name} ({precision}): {init.name} is not a checkpoint tensor')
                key, got = init.name[2:], numpy_helper.to_array(init)
                want = pack.to_fp16(values[key]) if got.dtype == np.float16 else values[key]
                if got.dtype not in (np.float16, np.float32) or got.tobytes() != np.asarray(want, got.dtype).tobytes():
                    raise SystemExit(f'{name} ({precision}): {init.name} differs from the packer\'s value')
                seen = tensors[precision].setdefault(key, str(got.dtype))
                if seen != str(got.dtype):
                    raise SystemExit(f'{key} is {seen} in one {precision} graph and {got.dtype} in another')
        print('initializers: all checkpoint tensors, equal to the packer\'s fold and fp16 conversion')

        layout = {'format': pack.LAYOUT_FORMAT, 'checkpoint': pack.CHECKPOINT,
                  'umetrack': {'repository': 'https://github.com/facebookresearch/UmeTrack', 'commit': pack.COMMIT},
                  'folds': folds, 'weights': {}, 'graphs': {}}
        weights_files = {}
        for precision, dtypes in tensors.items():
            entries, offset = [], 0
            for key in sorted(dtypes):
                shape = list(values[key].shape)
                length = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtypes[key]).itemsize
                entries.append({'key': key, 'dtype': dtypes[key], 'shape': shape, 'offset': offset, 'length': length})
                offset = (offset + length + ALIGN - 1) // ALIGN * ALIGN
            data = pack.weights_bytes(entries, values)
            file = f'umetrack_weights_{precision}.bin'
            weights_files[precision] = (file, data, {e['key']: e for e in entries})
            layout['weights'][file] = {'role': f'weights_{precision}', 'size': len(data), 'sha256': sha256_bytes(data),
                                       'tensors': entries}

        out = a.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        for (name, precision), proto in protos.items():
            file, _, by_key = weights_files[precision]
            for init in proto.graph.initializer:
                e = by_key[init.name[2:]]
                external_data_helper.set_external_data(init, location=file, offset=e['offset'], length=e['length'])
                for field in ('raw_data', 'float_data', 'int32_data'):
                    init.ClearField(field)
                init.data_location = onnx.TensorProto.EXTERNAL
            graph_file = f'{name}_{precision}.onnx'
            data = proto.SerializeToString(deterministic=True)
            (out / graph_file).write_bytes(data)
            views = graphs[name][4]
            layout['graphs'][graph_file] = {
                'role': f'{name.split("_", 1)[1]}_{precision}', 'precision': precision, 'views': views,
                'size': len(data), 'sha256': sha256_bytes(data),
                'inputs': [i.name for i in proto.graph.input], 'outputs': [o.name for o in proto.graph.output]}

        hand_keys = ('joint_rotation_axes', 'joint_rest_positions', 'landmark_rest_positions',
                     'landmark_rest_bone_weights', 'landmark_rest_bone_indices', 'joint_limits', 'hand_scale')
        hand_model = {'units': 'mm', 'source': f'UmeTrack {pack.COMMIT[:7]} dataset/generic_hand_model.json',
                      **{k: hand[k] for k in hand_keys}}
        hand_data = (json.dumps(hand_model, indent=1) + chr(10)).encode('utf-8')
        (out / 'umetrack_hand_model.json').write_bytes(hand_data)
        layout['data'] = {'umetrack_hand_model.json': {'role': 'hand_model', 'size': len(hand_data),
                                                       'sha256': sha256_bytes(hand_data)}}

        built = work / 'built'
        built.mkdir()
        for file, data, _ in weights_files.values():
            (built / file).write_bytes(data)
        for graph_file in layout['graphs']:
            shutil.copyfile(out / graph_file, built / graph_file)
        checks = {}
        with torch.no_grad():
            for (name, precision) in protos:
                _, ref_net, ins, outs, _ = graphs[name]
                feed = feeds[name]
                want = ref_net.eval()(*(torch.from_numpy(feed[k]) for k in ins))
                want = [w.numpy() for w in (want if isinstance(want, tuple) else (want,))]
                session = ort.InferenceSession(str(built / f'{name}_{precision}.onnx'),
                                               providers=['CPUExecutionProvider'])
                got = session.run(outs, {i.name: feed[i.name] for i in session.get_inputs()})
                diff = {o: float(np.max(np.abs(g - w))) for o, g, w in zip(outs, got, want)}
                checks[f'{name}_{precision}'] = diff
                limit = 1e-4 if precision == 'fp32' else 0.1
                print(f'{name} {precision}: max |ONNX - PyTorch| ' +
                      ', '.join(f'{o} {d:.1e}' for o, d in diff.items()))
                if max(diff.values()) > limit:
                    raise SystemExit(f'{name} {precision} differs from PyTorch by more than {limit}')

            for views in (1, 2):
                feed, E, f = inputs_for(rng, 1, views, skel)
                feed['mem_in'][:] = 0
                session = ort.InferenceSession(str(built / f'umetrack_{views}view_fp32.onnx'),
                                               providers=['CPUExecutionProvider'])
                got = session.run(OUTPUTS, {i.name: feed[i.name] for i in session.get_inputs()})
                K = np.zeros((views, 3, 3))
                for v in range(views):
                    K[v] = [[f[0, v], 0, 47.5], [0, f[0, v], 47.5], [0, 0, 1]]
                frame = InputFrameData(left_images=torch.from_numpy(feed['images'][0]).float(),
                                       intrinsics=torch.from_numpy(K).float(),
                                       extrinsics_xf=torch.from_numpy(np.stack(E[0])).float())
                desc = InputFrameDesc(sample_range=torch.tensor([[0, views]]), memory_idx=torch.tensor([0]),
                                      use_memory=torch.tensor([False]), hand_idx=torch.tensor([0]))
                skeleton = InputSkeletonData(joint_rotation_axes=torch.from_numpy(skel[0][None]).float(),
                                             joint_rest_positions=torch.from_numpy(skel[1][None]).float())
                reference._temporal._mem_features = torch.empty(0)
                reference._temporal._prev_extrinsics = torch.empty(0)
                meta = reference.regress_pose_use_skeleton(frame, desc, skeleton)
                wrist_cam0 = meta_regressor.decode_wrist_xfs_svd(torch.from_numpy(got[1].reshape(1, -1)),
                                                                  meta_regressor._gen_rigid_features())
                wrist_world = np.linalg.inv(E[0][0]) @ wrist_cam0[0].numpy()
                angles = float(np.max(np.abs(meta.joint_angles[0, :20].numpy() - got[0][0])))
                wrist = float(np.max(np.abs(meta.wrist_xfs[0].numpy() - wrist_world)))
                checks[f'meta_{views}view'] = {'joint_angles_rad': angles, 'wrist': wrist}
                print(f'{views}-view interface vs Meta\'s regress_pose_use_skeleton: joint angles {angles:.1e} rad, '
                      f'wrist {wrist:.1e}')
                if angles > 1e-4 or wrist > 1e-4:
                    raise SystemExit(f'the {views}-view graph does not reproduce Meta\'s inference')

        layout['manifest'] = {
            'schema': 1, 'id': 'umetrack', 'display_name': 'UmeTrack', 'aliases': [], 'backend': 'umetrack',
            'description': "Meta's UmeTrack hand tracking network, converted from Meta's published weights "
                           '(BatchNorm folded; fp32 and fp16). Non-commercial use only (CC BY-NC 4.0).',
            'roles': ['tracker'],
            'license': {'spdx': 'CC-BY-NC-4.0', 'asset': 'umetrack', 'redistributable': 'non-commercial',
                        'noncommercial': True},
            'provenance': {'kind': 'derived', 'authors': 'Meta Platforms, Inc. and affiliates',
                           'from': f'https://github.com/facebookresearch/UmeTrack @ {pack.COMMIT}',
                           'checkpoint_sha256': pack.CHECKPOINT['sha256'],
                           'recipe': 'backends/umetrack/pack/umetrack_pack.py: BatchNorm folded in float64, '
                                     'fp16 by the onnxruntime float16 converter rules'},
            'runtime': {'precisions': ['fp32', 'fp16'], 'default_precision': 'fp16', 'views': [1, 2],
                        'crop_px': 96}}
        layout['exported_with'] = {'torch': torch.__version__.split('+')[0], 'onnx': onnx.__version__,
                                   'onnxruntime': ort.__version__, 'numpy': np.__version__}
        layout['checks'] = checks
        (out / 'layout.json').write_text(json.dumps(layout, indent=1) + '\n', encoding='utf-8', newline='\n')
        for graph_file, info in layout['graphs'].items():
            print(f'{graph_file}: {info["size"] / 1e3:.0f} kB, sha256 {info["sha256"][:16]}')
        for file, info in layout['weights'].items():
            print(f'{file} (not written; the packer builds it): {info["size"] / 1e6:.2f} MB, '
                  f'sha256 {info["sha256"][:16]}')

        import split_backbone
        split_backbone.split(out, checkpoint)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
