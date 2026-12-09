#!/usr/bin/env python3
# SPDX-FileCopyrightText: Meta Platforms, Inc. and affiliates
# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Golden data for the C++ port of UmeTrack's tracking geometry. Non-commercial: part of the UmeTrack add-on
(backends/umetrack/NOTICE.md).

Runs Meta's own functions on one of Meta's recordings and writes what they produce, for
backends/umetrack/tests/umetrack_geometry_test.cpp to compare against:
- the camera models (Fisheye62) and the hand model;
- per frame and hand: the landmarks of the ground-truth pose, the 63 crop points, the visible landmarks per camera,
  the chosen crop cameras and the warped 96x96 crops (lib/tracker/perspective_crop.py, tracker._warp_image), and the
  intrinsics and extrinsics the network gets;
- the 17 skinning frames for some poses (lib/common/hand_skinning.py);
- Procrustes fits of noisy rigid points (model_utils.procrustes_align, which decodes the wrist).

    python make_golden.py <UmeTrack checkout> <recording.mp4> <out.json> [--frames N]

<out.json> plus <out>.bin (the images). Meta's data, so it stays out of the repository. Needs torch and OpenCV.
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
    p.add_argument('--frames', type=int, default=24, help='frames with crops to record (default 24)')
    a = p.parse_args()

    install_stand_ins()
    import torch
    sys.path.insert(0, str(a.umetrack.resolve()))
    from lib.common.hand_skinning import _hand_skinning_transform
    from lib.models import model_utils
    from lib.models.regressor import _gen_rigid_features
    from lib.tracker import perspective_crop as pc
    from lib.tracker.tracker import HandTrackerOpts, MAX_VIEW_NUM, MM_TO_M, _warp_image
    from lib.tracker.video_pose_data import SyncedImagePoseStream

    stream = SyncedImagePoseStream(str(a.recording))
    labels = stream._hand_pose_labels
    hand_model = labels.hand_model
    opts = HandTrackerOpts()
    blob = bytearray()

    def put(image):
        image = np.ascontiguousarray(image, np.uint8)
        entry = {'offset': len(blob), 'width': int(image.shape[1]), 'height': int(image.shape[0])}
        blob.extend(image.tobytes())
        return entry

    def tolist(x):
        return np.asarray(x, np.float64).tolist()

    cameras = []
    for c in labels.cameras:
        cameras.append({'width': int(c.width), 'height': int(c.height), 'f': tolist(c.f), 'c': tolist(c.c),
                        'fisheye62': tolist(list(c.distort))})
    hm = {k: tolist(getattr(hand_model, k)) for k in
          ('joint_rotation_axes', 'joint_rest_positions', 'landmark_rest_positions', 'landmark_rest_bone_weights',
           'joint_limits')}
    hm['landmark_rest_bone_indices'] = np.asarray(hand_model.landmark_rest_bone_indices).astype(int).tolist()
    hm['hand_scale'] = float(hand_model.hand_scale)

    frames = []
    skinning = []
    for frame_idx, (input_frame, gt_tracking) in enumerate(stream):
        if len(frames) >= a.frames:
            break
        if frame_idx % 7:
            continue
        record = {'index': frame_idx,
                  'camera_to_world': [tolist(v.camera.camera_to_world_xf) for v in input_frame.views],
                  'images': [put(v.image) for v in input_frame.views], 'hands': []}
        for hand_idx, pose in gt_tracking.items():
            if pose.hand_confidence < 0.5:
                continue
            landmarks = pc.landmarks_from_hand_pose(hand_model, pose, hand_idx)
            points = pc._get_crop_points_from_hand_pose(hand_model, pose, hand_idx, opts.num_crop_points)
            visible = []
            for camera in [v.camera for v in input_frame.views]:
                eye = camera.world_to_eye(landmarks)
                win = camera.eye_to_window(eye)
                visible.append(int(((win[..., 0] >= 0) & (win[..., 0] <= camera.width - 1) & (win[..., 1] >= 0) &
                                    (win[..., 1] <= camera.height - 1) & (eye[..., 2] > 0)).sum()))
            crops = pc.gen_crop_cameras_from_pose(
                [v.camera for v in input_frame.views], labels.camera_angles, hand_model, pose, hand_idx,
                opts.num_crop_points, (96, 96), max_view_num=MAX_VIEW_NUM, sort_camera_index=True,
                focal_multiplier=opts.hand_ratio_in_crop, mirror_right_hand=True,
                min_required_vis_landmarks=opts.min_required_vis_landmarks)
            views = []
            for cam_idx, crop in crops.items():
                image = _warp_image(input_frame.views[cam_idx].camera, crop, input_frame.views[cam_idx].image)
                world_to_eye = np.linalg.inv(crop.camera_to_world_xf)
                world_to_eye[:3, 3] *= MM_TO_M
                views.append({'camera': int(cam_idx), 'camera_to_world': tolist(crop.camera_to_world_xf),
                              'f': tolist(crop.f), 'c': tolist(crop.c), 'crop': put(image),
                              'intrinsics': tolist(crop.uv_to_window_matrix()),
                              'extrinsics_m': tolist(world_to_eye),
                              'singlev_scaled_to_orig': tolist(model_utils.compute_singlev_xfs(
                                  torch.from_numpy(crop.uv_to_window_matrix()[None]).float())[0])})
            record['hands'].append({'hand': int(hand_idx), 'joint_angles': tolist(pose.joint_angles),
                                    'wrist': tolist(pose.wrist_xform), 'landmarks': tolist(landmarks),
                                    'crop_points': tolist(points), 'visible': visible, 'views': views})
            if len(skinning) < 12:
                wrist = pose.wrist_xform.copy()
                if hand_idx == 1:
                    wrist[:, 0] *= -1
                frames17 = _hand_skinning_transform(
                    hand_model.joint_rotation_axes[None].float(), hand_model.joint_rest_positions[None].float(),
                    torch.from_numpy(pose.joint_angles[None]).float(), torch.from_numpy(wrist[None]).float())
                skinning.append({'hand': int(hand_idx), 'joint_angles': tolist(pose.joint_angles),
                                 'wrist': tolist(pose.wrist_xform), 'frames': tolist(frames17[0])})
        frames.append(record)

    rng = np.random.default_rng(3)
    rigid = _gen_rigid_features().numpy().astype(np.float64)
    procrustes = []
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        to = rigid @ R.T + rng.normal(size=3) * 0.3 + rng.normal(size=rigid.shape) * 0.004
        xf = model_utils.procrustes_align(torch.from_numpy(rigid[None]).float(), torch.from_numpy(to[None]).float())
        procrustes.append({'from': tolist(rigid), 'to': tolist(to), 'xf': tolist(xf[0])})

    golden = {'format': 1, 'recording': a.recording.name, 'cameras': cameras,
              'camera_angles': tolist(labels.camera_angles), 'hand_model': hm,
              'tracker': {'num_crop_points': opts.num_crop_points, 'focal_multiplier': opts.hand_ratio_in_crop,
                          'min_visible': opts.min_required_vis_landmarks, 'max_views': MAX_VIEW_NUM,
                          'crop_size': [96, 96]},
              'frames': frames, 'skinning': skinning, 'procrustes': procrustes,
              'neutral_joint_angles': tolist(pc.neutral_joint_angles(hand_model))}
    a.out.write_text(json.dumps(golden) + '\n', encoding='utf-8')
    a.out.with_suffix('.bin').write_bytes(bytes(blob))
    print(f'{a.out}: {len(frames)} frames, {sum(len(f["hands"]) for f in frames)} hands, '
          f'{sum(len(h["views"]) for f in frames for h in f["hands"])} crops; {a.out.with_suffix(".bin")}: '
          f'{len(blob) / 1e6:.1f} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
