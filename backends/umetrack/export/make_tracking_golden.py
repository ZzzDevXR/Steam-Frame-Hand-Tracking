#!/usr/bin/env python3
# SPDX-FileCopyrightText: Meta Platforms, Inc. and affiliates
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Golden data for the C++ tracking loop (src/umetrack_tracker.h). Non-commercial: part of the UmeTrack add-on.

Runs Meta's HandTracker (PyTorch, CPU, fp32) over consecutive frames of one of Meta's recordings, tracking each hand
from its own previous prediction. Only the first frame's crops come from the ground truth: that is the seed. Writes
the cameras, images, seeds and every frame's chosen cameras, crop cameras and poses, for
tests/umetrack_tracker_test.cpp.

    python make_tracking_golden.py <UmeTrack checkout> <recording.mp4> <out.json> [--frames N] [--start K]

<out.json> plus <out>.bin (the images). Meta's data, so it stays out of the repository.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_sample import install_stand_ins  # noqa: E402  (also forces PyTorch onto the CPU)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('umetrack', type=Path)
    p.add_argument('recording', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--frames', type=int, default=60)
    p.add_argument('--start', type=int, default=0, help='first frame (its ground truth is the seed)')
    a = p.parse_args()

    install_stand_ins()
    ume = a.umetrack.resolve()
    sys.path.insert(0, str(ume))
    from lib.models.model_loader import load_pretrained_model
    from lib.tracker.tracker import HandTracker, HandTrackerOpts
    from lib.tracker.video_pose_data import SyncedImagePoseStream

    model = load_pretrained_model(str(ume / 'pretrained_models' / 'pretrained_weights.torch')).eval()
    tracker = HandTracker(model, HandTrackerOpts())
    stream = SyncedImagePoseStream(str(a.recording))
    labels = stream._hand_pose_labels
    hand_model = labels.hand_model
    blob = bytearray()

    def put(image):
        image = np.ascontiguousarray(image, np.uint8)
        entry = {'offset': len(blob), 'width': int(image.shape[1]), 'height': int(image.shape[0])}
        blob.extend(image.tobytes())
        return entry

    def tolist(x):
        return np.asarray(x, np.float64).tolist()

    cameras = [{'width': int(c.width), 'height': int(c.height), 'f': tolist(c.f), 'c': tolist(c.c),
                'fisheye62': tolist(list(c.distort))} for c in labels.cameras]
    hm = {k: tolist(getattr(hand_model, k)) for k in
          ('joint_rotation_axes', 'joint_rest_positions', 'landmark_rest_positions', 'landmark_rest_bone_weights',
           'joint_limits')}
    hm['landmark_rest_bone_indices'] = np.asarray(hand_model.landmark_rest_bone_indices).astype(int).tolist()

    frames, seeds, previous = [], [], None
    for frame_idx, (input_frame, gt) in enumerate(stream):
        if frame_idx < a.start:
            continue
        if len(frames) >= a.frames:
            break
        if previous is None:
            source = {h: pose for h, pose in gt.items() if pose.hand_confidence >= 0.5}
            seeds = [{'hand': int(h), 'joint_angles': tolist(pose.joint_angles), 'wrist': tolist(pose.wrist_xform)}
                     for h, pose in source.items()]
        else:
            source = previous
        crop_cameras = tracker.gen_crop_cameras([v.camera for v in input_frame.views], labels.camera_angles,
                                                hand_model, source, min_num_crops=1)
        result = tracker.track_frame(input_frame, hand_model, crop_cameras)
        hands = []
        for h, pose in result.hand_poses.items():
            hands.append({'hand': int(h), 'joint_angles': tolist(pose.joint_angles), 'wrist': tolist(pose.wrist_xform),
                          'cameras': [int(c) for c in crop_cameras[h]],
                          'crops': [{'camera_to_world': tolist(c.camera_to_world_xf), 'f': tolist(c.f)}
                                    for c in crop_cameras[h].values()]})
        truth = [{'hand': int(h), 'joint_angles': tolist(pose.joint_angles), 'wrist': tolist(pose.wrist_xform)}
                 for h, pose in gt.items() if pose.hand_confidence >= 0.5]
        frames.append({'index': frame_idx,
                       'camera_to_world': [tolist(v.camera.camera_to_world_xf) for v in input_frame.views],
                       'images': [put(v.image) for v in input_frame.views], 'hands': hands,
                       'ground_truth': truth})
        previous = dict(result.hand_poses)
    golden = {'format': 1, 'recording': a.recording.name, 'units': 'mm', 'cameras': cameras,
              'camera_angles': tolist(labels.camera_angles), 'hand_model': hm, 'seeds': seeds, 'frames': frames}
    a.out.write_text(json.dumps(golden) + '\n', encoding='utf-8')
    a.out.with_suffix('.bin').write_bytes(bytes(blob))
    print(f'{a.out}: frames {a.start}..{a.start + len(frames) - 1}, seeds for hands '
          f'{[s["hand"] for s in seeds]}, {sum(len(f["hands"]) for f in frames)} hand steps; '
          f'{len(blob) / 1e6:.1f} MB of images')
    return 0


if __name__ == '__main__':
    sys.exit(main())
