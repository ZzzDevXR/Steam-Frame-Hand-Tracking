# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
import ctypes as C
import json
import os
from pathlib import Path

API_VERSION = 2

MAX_CAMERAS, JOINTS, HANDS, NAME_BYTES = 4, 26, 2, 32
HAND_NONE, HAND_ACQUIRING, HAND_TRACKED, HAND_UNSURE, HAND_LOST = range(5)
(REASON_NONE, REASON_NOT_A_HAND, REASON_TOO_CLOSE, REASON_OUT_OF_VIEW, REASON_LOW_CONFIDENCE, REASON_IMPLAUSIBLE,
 REASON_PAUSED, REASON_TOO_FAR) = range(8)
HAND_DISCONTINUITY = 1


class Pose(C.Structure):
    _fields_ = [('p', C.c_float * 3), ('q', C.c_float * 4)]


class Camera(C.Structure):
    _fields_ = [('camera_id', C.c_uint32), ('name', C.c_char * NAME_BYTES), ('width', C.c_uint32),
                ('height', C.c_uint32), ('K', C.c_double * 9), ('kb4', C.c_double * 4),
                ('head_from_camera', C.c_double * 16), ('image_circle', C.c_float * 3)]


class Rig(C.Structure):
    _fields_ = [('struct_size', C.c_uint32), ('num_cameras', C.c_uint32), ('cameras', Camera * MAX_CAMERAS)]


class Image(C.Structure):
    _fields_ = [('camera_id', C.c_uint32), ('width', C.c_uint32), ('height', C.c_uint32), ('stride', C.c_uint32),
                ('gray8', C.c_void_p)]


class Seed(C.Structure):
    _fields_ = [('valid', C.c_uint32), ('confidence', C.c_float), ('head_from_joint', Pose * JOINTS)]


class FrameIn(C.Structure):
    _fields_ = [('struct_size', C.c_uint32), ('t_ns', C.c_int64), ('num_images', C.c_uint32),
                ('images', C.POINTER(Image)), ('head_valid', C.c_uint32), ('world_from_head', Pose),
                ('seeds', C.POINTER(Seed)), ('paused_mask', C.c_uint32)]


class Joint(C.Structure):
    _fields_ = [('head_from_joint', Pose), ('radius_m', C.c_float), ('confidence', C.c_float)]


class Hand(C.Structure):
    _fields_ = [('state', C.c_uint32), ('reason', C.c_uint32), ('flags', C.c_uint32), ('views_used_mask', C.c_uint32),
                ('hand_confidence', C.c_float), ('scale', C.c_float), ('joints', Joint * JOINTS)]


class FrameOut(C.Structure):
    _fields_ = [('struct_size', C.c_uint32), ('t_ns', C.c_int64), ('hands', Hand * HANDS)]


class HeadStats(C.Structure):
    _fields_ = [('struct_size', C.c_uint32), ('received', C.c_uint64), ('rejected', C.c_uint64),
                ('last_t_ns', C.c_int64), ('rate_hz', C.c_double)]


class ReplaySet(C.Structure):
    _fields_ = [('struct_size', C.c_uint32), ('set_index', C.c_uint64), ('sof_ns', C.c_int64 * MAX_CAMERAS),
                ('width', C.c_uint32 * MAX_CAMERAS), ('height', C.c_uint32 * MAX_CAMERAS), ('head_valid', C.c_uint32),
                ('world_from_head', Pose), ('position', C.c_uint32)]


def default_library():
    env = os.environ.get('FHL_CORE_LIBRARY')
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / 'build' / 'lib' / 'libfht_core.so'


def _json_call(fn, *args):
    needed, size = C.c_size_t(0), 1 << 14
    for _ in range(4):
        buf = C.create_string_buffer(size)
        if fn(*args, buf, size, C.byref(needed)) == 0:
            return json.loads(buf.value.decode())
        size = max(needed.value, size * 4)
    raise RuntimeError('JSON answer too large')


class HeadReceiver:
    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle

    def at(self, t_ns, max_gap_ns=0):
        if not self.handle:
            return None
        pose, age = Pose(), C.c_int64()
        if self.lib.fht_head_at(self.handle, int(t_ns), int(max_gap_ns), C.byref(pose), C.byref(age)) != 0:
            return None
        return tuple(pose.p), tuple(pose.q)

    def stats(self):
        s = HeadStats(struct_size=C.sizeof(HeadStats))
        if not self.handle or self.lib.fht_head_get_stats(self.handle, C.byref(s)) != 0:
            return {'received': 0, 'rejected': 0, 'rate_hz': 0.0, 'last_t_ns': 0}
        return {'received': s.received, 'rejected': s.rejected, 'rate_hz': s.rate_hz, 'last_t_ns': s.last_t_ns}

    def close(self):
        if self.handle:
            self.lib.fht_head_stop(self.handle)
        self.handle = None


class Tracker:
    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle
        self.images = (Image * MAX_CAMERAS)()
        self.frame = FrameIn(struct_size=C.sizeof(FrameIn), images=C.cast(self.images, C.POINTER(Image)))
        self.out = FrameOut(struct_size=C.sizeof(FrameOut))

    def last_error(self):
        return self.lib.fht_tracker_last_error(self.handle).decode('utf-8', errors='replace')

    def set_param(self, key, value):
        if self.lib.fht_tracker_set_param(self.handle, key.encode(), float(value)) != 0:
            raise ValueError(f'{key}: {self.last_error()}')

    def process(self, t_ns, images, paused_mask=0, head=None):
        if len(images) > MAX_CAMERAS:
            raise ValueError('too many images')
        for i, (camera_id, a) in enumerate(images):
            self.images[i] = Image(int(camera_id), a.shape[1], a.shape[0], a.strides[0], a.ctypes.data)
        self.frame.t_ns = int(t_ns)
        self.frame.num_images = len(images)
        self.frame.paused_mask = int(paused_mask)
        self.frame.head_valid = 1 if head is not None else 0
        if head is not None:
            (x, y, z), q = head
            self.frame.world_from_head.p[:] = [float(x), float(y), float(z)]
            self.frame.world_from_head.q[:] = [float(v) for v in q]
        if self.lib.fht_tracker_process(self.handle, C.byref(self.frame), C.byref(self.out)) != 0:
            raise RuntimeError(self.last_error() or 'tracker failed')
        return self.out

    def reset(self, hand_mask=3):
        if self.lib.fht_tracker_reset(self.handle, int(hand_mask)) != 0:
            raise RuntimeError(self.last_error())

    def info(self):
        return _json_call(self.lib.fht_tracker_info_json, self.handle)

    def params(self):
        return _json_call(self.lib.fht_tracker_params_json, self.handle)

    def stats(self):
        return _json_call(self.lib.fht_tracker_stats_json, self.handle)

    def close(self):
        if self.handle:
            self.lib.fht_tracker_close(self.handle)
        self.handle = None

    def __del__(self):
        self.close()


class Replay:
    def __init__(self, lib, handle):
        self.lib, self.handle = lib, handle
        self.info = _json_call(lib.fht_replay_info_json, handle)
        self.cameras = [c['name'] for c in self.info['cameras']]
        self.buffers = [bytearray(c['width'] * c['height']) for c in self.info['cameras']]

    def __len__(self):
        return int(self.lib.fht_replay_count(self.handle))

    def rig(self):
        rig = Rig(struct_size=C.sizeof(Rig))
        if self.lib.fht_replay_rig(self.handle, C.byref(rig)) != 0:
            raise RuntimeError(self.lib.fht_replay_last_error(self.handle).decode())
        return rig

    def read(self, position):
        n = len(self.buffers)
        pointers = (C.POINTER(C.c_uint8) * n)(*[C.cast((C.c_uint8 * len(b)).from_buffer(b), C.POINTER(C.c_uint8))
                                                 for b in self.buffers])
        capacities = (C.c_uint64 * n)(*[len(b) for b in self.buffers])
        s = ReplaySet(struct_size=C.sizeof(ReplaySet))
        if self.lib.fht_replay_read(self.handle, int(position), pointers, capacities, n, C.byref(s)) != 0:
            raise RuntimeError(self.lib.fht_replay_last_error(self.handle).decode())
        return s, dict(zip(self.cameras, self.buffers))

    def close(self):
        if self.handle:
            self.lib.fht_replay_close(self.handle)
        self.handle = None


class Core:
    def __init__(self, library=None):
        self.path = Path(library) if library else default_library()
        if not self.path.is_file():
            raise OSError(f'{self.path} not found (build it: cmake --preset frame && cmake --build --preset frame)')
        lib = self.lib = C.CDLL(str(self.path))
        lib.fht_core_api_version.restype = C.c_uint32
        lib.fht_core_version.restype = C.c_char_p
        if lib.fht_core_api_version() != API_VERSION:
            raise RuntimeError(f'{self.path}: core API {lib.fht_core_api_version()}, expected {API_VERSION}')
        self.version = lib.fht_core_version().decode()
        json_fn = [C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
        lib.fht_catalog_json.argtypes = [C.c_char_p] + json_fn
        lib.fht_catalog_json.restype = C.c_int32
        lib.fht_head_start.argtypes = [C.c_char_p, C.c_char_p, C.c_size_t]
        lib.fht_head_start.restype = C.c_void_p
        lib.fht_head_at.argtypes = [C.c_void_p, C.c_int64, C.c_int64, C.POINTER(Pose), C.POINTER(C.c_int64)]
        lib.fht_head_at.restype = C.c_int32
        lib.fht_head_get_stats.argtypes = [C.c_void_p, C.POINTER(HeadStats)]
        lib.fht_head_get_stats.restype = C.c_int32
        lib.fht_head_stop.argtypes = [C.c_void_p]
        lib.fht_head_stop.restype = None
        lib.fht_replay_open.argtypes = [C.c_char_p, C.c_char_p, C.c_size_t]
        lib.fht_replay_open.restype = C.c_void_p
        lib.fht_replay_info_json.argtypes = [C.c_void_p] + json_fn
        lib.fht_replay_info_json.restype = C.c_int32
        lib.fht_replay_rig.argtypes = [C.c_void_p, C.POINTER(Rig)]
        lib.fht_replay_rig.restype = C.c_int32
        lib.fht_replay_count.argtypes = [C.c_void_p]
        lib.fht_replay_count.restype = C.c_uint32
        lib.fht_replay_read.argtypes = [C.c_void_p, C.c_uint32, C.POINTER(C.POINTER(C.c_uint8)),
                                        C.POINTER(C.c_uint64), C.c_uint32, C.POINTER(ReplaySet)]
        lib.fht_replay_read.restype = C.c_int32
        lib.fht_replay_last_error.argtypes = [C.c_void_p]
        lib.fht_replay_last_error.restype = C.c_char_p
        lib.fht_replay_close.argtypes = [C.c_void_p]
        lib.fht_replay_close.restype = None
        lib.fht_tracker_open.argtypes = [C.c_char_p, C.c_char_p, C.POINTER(Rig), C.c_char_p, C.c_size_t]
        lib.fht_tracker_open.restype = C.c_void_p
        lib.fht_tracker_set_param.argtypes = [C.c_void_p, C.c_char_p, C.c_double]
        lib.fht_tracker_set_param.restype = C.c_int32
        lib.fht_tracker_process.argtypes = [C.c_void_p, C.POINTER(FrameIn), C.POINTER(FrameOut)]
        lib.fht_tracker_process.restype = C.c_int32
        lib.fht_tracker_reset.argtypes = [C.c_void_p, C.c_uint32]
        lib.fht_tracker_reset.restype = C.c_int32
        for name in ('fht_tracker_info_json', 'fht_tracker_params_json', 'fht_tracker_stats_json'):
            getattr(lib, name).argtypes = [C.c_void_p] + json_fn
            getattr(lib, name).restype = C.c_int32
        lib.fht_tracker_last_error.argtypes = [C.c_void_p]
        lib.fht_tracker_last_error.restype = C.c_char_p
        lib.fht_tracker_close.argtypes = [C.c_void_p]
        lib.fht_tracker_close.restype = None

    def catalog(self, install_root):
        return _json_call(self.lib.fht_catalog_json, os.fsencode(install_root))

    def model_entry(self, install_root, model):
        for entry in self.catalog(install_root).get('models', []):
            if model == entry.get('id') or model in entry.get('aliases', []):
                return entry
        return None

    def model_problem(self, install_root, model, models_dir=None):
        entry = self.model_entry(install_root, model)
        if entry is None:
            return None
        files = entry.get('files') or []
        if models_dir is not None and files:
            try:
                if Path(models_dir).resolve() != Path(files[0]['path']).resolve().parent:
                    return None
            except OSError:
                return None
        if entry.get('status') == 'ok':
            return None
        return f"{entry.get('display_name', model)}: {entry.get('reason') or entry.get('status')}"

    def head_start(self, name=None):
        error = C.create_string_buffer(256)
        handle = self.lib.fht_head_start(name.encode() if name else None, error, len(error))
        if not handle:
            raise RuntimeError(error.value.decode() or 'cannot start the head pose receiver')
        return HeadReceiver(self.lib, handle)

    def tracker(self, install_root, model, rig):
        error = C.create_string_buffer(1024)
        handle = self.lib.fht_tracker_open(os.fsencode(install_root), os.fsencode(str(model)), C.byref(rig), error,
                                           len(error))
        if not handle:
            raise RuntimeError(error.value.decode('utf-8', errors='replace') or 'cannot open the tracker')
        return Tracker(self.lib, handle)

    def replay(self, session_dir):
        error = C.create_string_buffer(512)
        handle = self.lib.fht_replay_open(os.fsencode(str(session_dir)), error, len(error))
        if not handle:
            raise RuntimeError(error.value.decode('utf-8', errors='replace') or 'cannot open the session')
        return Replay(self.lib, handle)
