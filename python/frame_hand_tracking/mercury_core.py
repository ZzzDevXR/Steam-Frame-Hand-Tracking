# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
import ctypes as C

import numpy as np

from .camera_access import ORDER as FCA_ORDER
from .core import HAND_ACQUIRING, HAND_TRACKED, HAND_UNSURE, Rig
from .core import (REASON_IMPLAUSIBLE, REASON_NOT_A_HAND, REASON_OUT_OF_VIEW, REASON_TOO_CLOSE, REASON_TOO_FAR)
from .external_roi import DETECTOR_CROP
from .mercury import (MAPPING21, matrices_to_quaternions, quaternions_to_matrices, quality_fields)
from .mercury_nview import DEFAULT_VIEWS, MAX_VIEWS, NViewBackend

FCA_INDEX = {name: index for index, name in enumerate(FCA_ORDER)}
REASON_STAGE = {REASON_NOT_A_HAND: 2, REASON_IMPLAUSIBLE: 3, REASON_TOO_FAR: 4, REASON_OUT_OF_VIEW: 6,
                REASON_TOO_CLOSE: 8}
ACCEPTED_STAGE = 5


def rejection_stage(hand):
    if hand.state == HAND_ACQUIRING:
        return 7
    return REASON_STAGE.get(hand.reason, 0)


def build_rig(cameras, names, head_from_reference, lens_circles=True):
    rig = Rig(struct_size=C.sizeof(Rig), num_cameras=len(names))
    for i, name in enumerate(names):
        cam, out = cameras[name], rig.cameras[i]
        out.camera_id = FCA_INDEX[name]
        out.name = name.encode()
        out.width, out.height = int(cam['width']), int(cam['height'])
        out.K[:] = [float(v) for v in np.asarray(cam['factory_K'], float).ravel()]
        out.kb4[:] = [float(v) for v in cam['factory_kb4']]
        head_from_camera = head_from_reference @ np.asarray(cam['T_reference_from_camera_candidate'], float)
        out.head_from_camera[:] = [float(v) for v in head_from_camera.ravel()]
        if lens_circles and cam.get('calibrated_image_circle_diameter_degrees'):
            out.image_circle[:] = [float(v) for v in NViewBackend._circle(cam)]
    return rig


class CoreNViewBackend:
    def __init__(self, core, install_root, model, cameras, views=DEFAULT_VIEWS, parameters=None, external_roi=None,
                 lens_circles=True, min_image_mean=2., head_from_reference=None):
        self.views = tuple(views)
        if not 1 <= len(self.views) <= MAX_VIEWS or len(set(self.views)) != len(self.views):
            raise ValueError('Expected 1..4 distinct views')
        parameters = dict(parameters or {})
        if head_from_reference is None:
            if parameters.get('min_hand_eye_dist', 0) > 0:
                parameters['min_hand_eye_dist'] = 0.0
            head_from_reference = np.eye(4)
        self.head_from_reference = np.asarray(head_from_reference, float)
        self.reference_from_head = np.linalg.inv(self.head_from_reference)
        names = [c for c in DEFAULT_VIEWS if c in cameras]
        missing = [c for c in self.views if c not in names]
        if missing:
            raise ValueError(f'No calibration for {", ".join(missing)}')
        self.camera_ids = [(FCA_INDEX[c], c) for c in self.views]
        rig = build_rig(cameras, names, self.head_from_reference, lens_circles)
        self.tracker = core.tracker(install_root, model, rig)
        try:
            self.tracker.set_param('views_mask', sum(1 << names.index(c) for c in self.views))
            self.tracker.set_param('min_image_mean', float(min_image_mean))
            orientation = int(cameras[self.views[0]].get('mercury_camera_orientation_degrees', 0))
            self.tracker.set_param('camera_orientation_degrees', orientation)
            roi = dict(external_roi or {'method': 'stock'})
            if roi.get('method') == 'mercury_rot':
                self.tracker.set_param('acquisition_rotation', 1)
                self.tracker.set_param('detector_crop', float(roi.get('detector_crop', DETECTOR_CROP)))
                self.tracker.set_param('crop_roll_degrees', int(roi.get('crop_roll_degrees', 0)))
            for key, value in parameters.items():
                self.tracker.set_param(key, float(value))
        except Exception:
            self.tracker.close()
            raise
        self.info = self.tracker.info()

    def close(self):
        self.tracker.close()

    def reset(self):
        self.tracker.reset(3)

    def __del__(self):
        if hasattr(self, 'tracker'):
            self.close()

    def stats(self):
        return self.tracker.stats()

    def process(self, images, cameras=None, timestamp_ns=0):
        frames = [(camera_id, np.ascontiguousarray(images[name], np.uint8)) for camera_id, name in self.camera_ids]
        return record_from_frame(self.tracker.process(int(timestamp_ns), frames), self.reference_from_head)


def record_from_frame(out, reference_from_head):
    result = {'hands': []}
    qualities = []
    R, t = reference_from_head[:3, :3], reference_from_head[:3, 3]
    for hand_id in (0, 1):
        hand = out.hands[hand_id]
        if hand.state not in (HAND_TRACKED, HAND_UNSURE):
            qualities.append({'rejection_stage': rejection_stage(hand)})
            continue
        joints = hand.joints
        confidence = [joints[j].confidence for j in MAPPING21]
        quality = quality_fields(hand.hand_confidence, confidence, None, bin(hand.views_used_mask).count('1'),
                                 None, ACCEPTED_STAGE)
        qualities.append(quality)
        head = np.array([list(j.head_from_joint.p) for j in joints], float)
        points = head @ R.T + t
        orientations = matrices_to_quaternions(
            R @ quaternions_to_matrices(np.array([list(j.head_from_joint.q) for j in joints], float)))
        estimate = {'hand_id': hand_id, 'valid': True, 'tracked': hand.state == HAND_TRACKED, 'confidence': None,
                    'landmarks_m': points.tolist(),
                    'landmark_orientations_xyzw': orientations.round(6).tolist(),
                    'joints_m': points[MAPPING21].tolist()}
        estimate.update(quality)
        result['hands'].append(estimate)
    result['hand_quality'] = qualities
    result['status'] = 'pose_estimate' if result['hands'] else 'no_active_hands'
    return result
