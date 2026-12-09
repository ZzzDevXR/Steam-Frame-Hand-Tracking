#!/usr/bin/env python3
# SPDX-FileCopyrightText: Meta Platforms, Inc. and affiliates
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Checks the exported graphs on Meta's own data. Non-commercial: part of the UmeTrack add-on
(backends/umetrack/NOTICE.md).

Runs Meta's evaluation loop (run_eval_known_skeleton.py: crops from the ground-truth pose, one or two views per
hand, temporal memory) over one of Meta's recordings in PyTorch. At every model call it also runs our graphs, with
weight files built by the packer, in two ways:
- step: the graph gets exactly PyTorch's inputs, including the memory PyTorch carries;
- chain: the graph carries its own memory from call to call, as the headset will.
Each in fp32 and fp16. It reports joint angle, wrist and landmark differences from PyTorch, and every path's landmark
error against Meta's ground truth.

    python check_sample.py <UmeTrack checkout> <recording.mp4> [--graphs ../graphs] [--frames N] [--out FILE]

Needs torch, onnxruntime and OpenCV. OpenCV stands in for PyAV to decode the video. pytorch3d's so3_exp_map, used
for landmarks, is replaced by the same formula: both sides use it, so it can't make them differ.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import types

import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pack'))
import umetrack_pack as pack  # noqa: E402


def install_stand_ins():
    import cv2

    class Frame:
        def __init__(self, rgb):
            self._rgb = rgb

        def to_image(self):
            return self._rgb

    class Container:
        def __init__(self, path):
            self._path = str(path)
            cap = cv2.VideoCapture(self._path)
            if not cap.isOpened():
                raise OSError(f'cannot open {path}')
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = 0
            while cap.grab():
                count += 1
            cap.release()
            self.streams = types.SimpleNamespace(video=[types.SimpleNamespace(frames=count, average_rate=fps)])

        def decode(self, stream):
            cap = cv2.VideoCapture(self._path)
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        return
                    yield Frame(np.ascontiguousarray(bgr[..., ::-1]))
            finally:
                cap.release()

    av = types.ModuleType('av')
    av.open = Container
    sys.modules['av'] = av

    def hat(v):
        x, y, z = v.unbind(1)
        h = torch.zeros(v.shape[0], 3, 3, dtype=v.dtype, device=v.device)
        h[:, 0, 1], h[:, 0, 2], h[:, 1, 0] = -z, y, z
        h[:, 1, 2], h[:, 2, 0], h[:, 2, 1] = -x, -y, x
        return h

    def so3_exp_map(log_rot, eps=0.0001):
        rot_angles = torch.clamp((log_rot * log_rot).sum(1), eps).sqrt()
        inv = 1.0 / rot_angles
        fac1, fac2 = inv * rot_angles.sin(), inv * inv * (1.0 - rot_angles.cos())
        skews = hat(log_rot)
        eye = torch.eye(3, dtype=log_rot.dtype, device=log_rot.device)[None]
        return fac1[:, None, None] * skews + fac2[:, None, None] * torch.bmm(skews, skews) + eye

    pytorch3d = types.ModuleType('pytorch3d')
    transforms = types.ModuleType('pytorch3d.transforms')
    transforms.so3_exp_map = so3_exp_map
    pytorch3d.transforms = transforms
    sys.modules['pytorch3d'] = pytorch3d
    sys.modules['pytorch3d.transforms'] = transforms


class Stats:
    def __init__(self):
        self.values = {}

    def add(self, key, value):
        self.values.setdefault(key, []).append(float(value))

    def summary(self):
        out = {}
        for key, v in self.values.items():
            a = np.asarray(v)
            out[key] = {'mean': float(a.mean()), 'p95': float(np.percentile(a, 95)), 'max': float(a.max()),
                        'n': len(a)}
        return out


def rotation_deg(a, b):
    d = np.linalg.norm(a[:3, :3] - b[:3, :3]) / (2 * np.sqrt(2))
    return float(np.degrees(2 * np.arcsin(min(1.0, d))))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('umetrack', type=Path, help="Meta's UmeTrack repository at commit e263ec0")
    p.add_argument('recording', type=Path, help="one of Meta's raw_data recordings (.mp4, with its .json)")
    p.add_argument('--graphs', type=Path, default=HERE.parent / 'graphs')
    p.add_argument('--frames', type=int, default=0, help='only the first N frames')
    p.add_argument('--out', type=Path, help='write the summary as JSON here')
    a = p.parse_args()

    install_stand_ins()
    import onnxruntime as ort
    ume = a.umetrack.resolve()
    sys.path.insert(0, str(ume))
    from lib.common.hand import NUM_HANDS
    from lib.models import model_utils
    from lib.models import regressor as meta_regressor
    from lib.models.model_loader import load_pretrained_model
    from lib.tracker.perspective_crop import landmarks_from_hand_pose
    from lib.tracker.tracker import HandTracker, HandTrackerOpts
    from lib.tracker.tracking_result import SingleHandPose
    from lib.tracker.video_pose_data import SyncedImagePoseStream

    checkpoint = ume / 'pretrained_models' / 'pretrained_weights.torch'
    layout = json.loads((a.graphs / 'layout.json').read_text(encoding='utf-8'))
    values = pack.fold(pack.read_checkpoint(checkpoint), layout['folds'])
    work = Path(tempfile.mkdtemp(prefix='umetrack-check-'))
    try:
        for name, info in layout['weights'].items():
            data = pack.weights_bytes(info['tensors'], values)
            if hashlib.sha256(data).hexdigest() != info['sha256']:
                raise SystemExit(f'{name}: the packer built different weights than layout.json records')
            (work / name).write_bytes(data)
        for name in layout['graphs']:
            shutil.copyfile(a.graphs / name, work / name)
        sessions = {(views, precision): ort.InferenceSession(str(work / f'umetrack_{views}view_{precision}.onnx'),
                                                             providers=['CPUExecutionProvider'])
                    for views in (1, 2) for precision in ('fp32', 'fp16')}

        model = load_pretrained_model(str(checkpoint)).eval()
        fe, tm = model._feature_extractor, model._temporal
        wrist_points = model._regressor_k._left_wrist_sample_points
        stats, gt_stats = Stats(), Stats()
        chain = {precision: {} for precision in ('fp32', 'fp16')}
        counts = {'calls': 0, 'hands': 0, 'views_1': 0, 'views_2': 0, 'memory_used': 0}
        current = {}
        stream = SyncedImagePoseStream(str(a.recording))
        hand_model = stream._hand_pose_labels.hand_model

        def run_graph(views, precision, feed):
            session = sessions[(views, precision)]
            names = [i.name for i in session.get_inputs()]
            joint_angles, wrist_pts, _, mem_out = session.run(None, {k: feed[k] for k in names})
            return joint_angles, wrist_pts, mem_out

        def to_pose(joint_angles, wrist_pts, E0, hand):
            angles = meta_regressor.decode_joint_angles(torch.from_numpy(joint_angles))
            wrist_cam0 = meta_regressor.decode_wrist_xfs_svd(torch.from_numpy(wrist_pts.reshape(1, -1)), wrist_points)
            wrist = torch.inverse(E0) @ wrist_cam0
            if hand == 1:
                wrist[:, :, 0] *= -1
            xf = wrist[0].numpy().astype(np.float64)
            xf[:3, 3] *= 1000.0
            return SingleHandPose(joint_angles=angles[0].numpy(), wrist_xform=xf, hand_confidence=1.0)

        original = model.regress_pose_use_skeleton

        def checked(frame_data, frame_desc, skel_data):
            mem_before = tm._mem_features.clone()
            prev_before = tm._prev_extrinsics.clone()
            out = original(frame_data, frame_desc, skel_data)
            counts['calls'] += 1
            S_all = model_utils.compute_singlev_xfs(frame_data.intrinsics)
            for i, (r0, r1) in enumerate(frame_desc.sample_range.tolist()):
                views, m = r1 - r0, int(frame_desc.memory_idx[i])
                hand, use = int(frame_desc.hand_idx[i]), bool(frame_desc.use_memory[i])
                counts['hands'] += 1
                counts[f'views_{views}'] += 1
                counts['memory_used'] += use
                E = frame_data.extrinsics_xf[r0:r1]
                E0 = E[0:1]
                if views == 1:
                    xf_view, xf_canon = S_all[r0:r1][None], torch.eye(4)[None]
                else:
                    xf_view, xf_canon = fe._compute_multiv_xfs(S_all[r0:r1][None], E[None])
                feed = {'images': frame_data.left_images[r0:r1][None].numpy(),
                        'xf_view': xf_view.numpy().astype(np.float32),
                        'xf_canon': xf_canon.numpy().astype(np.float32),
                        'skel_axes': skel_data.joint_rotation_axes.reshape(-1, 22, 3)[:1].numpy(),
                        'skel_rest': skel_data.joint_rest_positions.reshape(-1, 22, 3)[:1].numpy()}
                meta_pose = SingleHandPose(joint_angles=out.joint_angles[i].numpy(),
                                           wrist_xform=out.wrist_xfs[i].numpy().astype(np.float64),
                                           hand_confidence=1.0)
                meta_pose.wrist_xform[:3, 3] *= 1000.0
                poses = {'pytorch': meta_pose}
                for precision in ('fp32', 'fp16'):
                    if use:
                        mem_in = mem_before[m:m + 1]
                        xf_mem = E0.bmm(torch.inverse(prev_before[m:m + 1]))
                    else:
                        mem_in, xf_mem = torch.zeros(1, 18, 6, 6), torch.eye(4)[None]
                    ja, wp, mem_out = run_graph(views, precision, dict(feed, mem_in=mem_in.numpy(),
                                                                       xf_mem=xf_mem.numpy()))
                    poses[f'step_{precision}'] = to_pose(ja, wp, E0, hand)
                    stats.add(f'step_{precision}/mem_out', np.max(np.abs(mem_out - tm._mem_features[m:m + 1].numpy())))
                    state = chain[precision].get(hand) if use else None
                    if state is not None:
                        mem_in, xf_mem = state[0], E0.bmm(torch.inverse(state[1])).numpy()
                    else:
                        mem_in, xf_mem = np.zeros((1, 18, 6, 6), np.float32), np.eye(4, dtype=np.float32)[None]
                    ja, wp, mem_out = run_graph(views, precision, dict(feed, mem_in=mem_in, xf_mem=xf_mem))
                    chain[precision][hand] = (mem_out, E0.clone())
                    poses[f'chain_{precision}'] = to_pose(ja, wp, E0, hand)
                landmarks = {k: landmarks_from_hand_pose(hand_model, v, hand) for k, v in poses.items()}
                for k, v in poses.items():
                    if k == 'pytorch':
                        continue
                    stats.add(f'{k}/joint_angles_deg', np.degrees(np.max(np.abs(v.joint_angles - meta_pose.joint_angles))))
                    stats.add(f'{k}/wrist_mm', np.linalg.norm(v.wrist_xform[:3, 3] - meta_pose.wrist_xform[:3, 3]))
                    stats.add(f'{k}/wrist_deg', rotation_deg(v.wrist_xform, meta_pose.wrist_xform))
                    stats.add(f'{k}/landmarks_mm', np.max(np.linalg.norm(landmarks[k] - landmarks['pytorch'], axis=-1)))
                current[hand] = landmarks
            return out

        model.regress_pose_use_skeleton = checked
        tracker = HandTracker(model, HandTrackerOpts())
        total = len(stream) if a.frames <= 0 else min(a.frames, len(stream))
        print(f'{a.recording.name}: {len(stream)} frames, checking {total}', flush=True)
        started = time.time()
        for frame_idx, (input_frame, gt_tracking) in enumerate(stream):
            if frame_idx >= total:
                break
            crop_cameras = tracker.gen_crop_cameras([view.camera for view in input_frame.views],
                                                    stream._hand_pose_labels.camera_angles, hand_model, gt_tracking,
                                                    min_num_crops=1)
            current.clear()
            res = tracker.track_frame(input_frame, hand_model, crop_cameras)
            for hand in res.hand_poses:
                gt = landmarks_from_hand_pose(hand_model, gt_tracking[hand], hand)
                for k, v in current[hand].items():
                    gt_stats.add(k, np.linalg.norm(v - gt, axis=-1).mean())
            if (frame_idx + 1) % 250 == 0:
                print(f'  {frame_idx + 1} frames, {counts["hands"]} hand steps, {time.time() - started:.0f} s',
                      flush=True)
        assert NUM_HANDS == 2
        summary = {'recording': a.recording.name, 'frames': total, 'counts': counts,
                   'difference_from_pytorch': stats.summary(),
                   'mean_landmark_error_vs_ground_truth_mm': {k: v['mean'] for k, v in gt_stats.summary().items()}}
        print(json.dumps(summary, indent=1))
        if a.out:
            a.out.write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
