# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
import numpy as np

from .external_roi import DETECTOR_CROP
from .mercury_core import FCA_INDEX, build_rig, record_from_frame
from .mercury_nview import DEFAULT_VIEWS

SLAM_PAIR = ('slam_left', 'slam_right')
FINDERS = ('stock', 'e42b')


class CoreHybridBackend:
    uses_head_pose = True

    def __init__(self, core, install_root, cameras, finder='stock', mercury_parameters=None, external_roi=None,
                 umetrack_parameters=None, lens_circles=True, min_image_mean=2., head_from_reference=None):
        if finder not in FINDERS:
            raise ValueError(f'Unknown finder {finder!r}: expected one of {", ".join(FINDERS)}')
        missing = [c for c in SLAM_PAIR if c not in cameras]
        if missing:
            raise ValueError(f'UmeTrack needs both SLAM cameras: no calibration for {", ".join(missing)}')
        mercury = dict(mercury_parameters or {})
        if head_from_reference is None:
            if mercury.get('min_hand_eye_dist', 0) > 0:
                mercury['min_hand_eye_dist'] = 0.0
            head_from_reference = np.eye(4)
        self.head_from_reference = np.asarray(head_from_reference, float)
        self.reference_from_head = np.linalg.inv(self.head_from_reference)
        names = [c for c in DEFAULT_VIEWS if c in cameras]
        self.views = [c for c in DEFAULT_VIEWS if c in SLAM_PAIR]
        self.camera_ids = [(FCA_INDEX[c], c) for c in self.views]
        rig = build_rig(cameras, names, self.head_from_reference, lens_circles)
        self.tracker = core.tracker(install_root, f'umetrack+{finder}', rig)
        try:
            settings = {'min_image_mean': float(min_image_mean),
                        'finder.views_mask': sum(1 << names.index(c) for c in SLAM_PAIR),
                        'finder.min_image_mean': float(min_image_mean),
                        'finder.camera_orientation_degrees':
                            int(cameras[self.views[0]].get('mercury_camera_orientation_degrees', 0))}
            roi = dict(external_roi or {'method': 'stock'})
            if roi.get('method') == 'mercury_rot':
                settings['finder.acquisition_rotation'] = 1
                settings['finder.detector_crop'] = float(roi.get('detector_crop', DETECTOR_CROP))
                settings['finder.crop_roll_degrees'] = int(roi.get('crop_roll_degrees', 0))
            settings.update({f'finder.{key}': float(value) for key, value in mercury.items()})
            settings.update({key: float(value) for key, value in (umetrack_parameters or {}).items()})
            for key, value in settings.items():
                self.tracker.set_param(key, value)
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

    def process(self, images, cameras=None, timestamp_ns=0, head=None):
        frames = [(camera_id, np.ascontiguousarray(images[name], np.uint8)) for camera_id, name in self.camera_ids]
        return record_from_frame(self.tracker.process(int(timestamp_ns), frames, head=head), self.reference_from_head)
