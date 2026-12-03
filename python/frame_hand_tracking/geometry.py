import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np

TRACKING = ('slam_right', 'slam_left', 'upper_left', 'upper_right')
LIVE_XRSERVICE_PATH = Path('/persist/xrservice.json')


def config_dir():
    config_home = os.environ.get('XDG_CONFIG_HOME')
    base = Path(config_home) if config_home else (Path.home() / '.config')
    return base / 'frame-hand-tracking'


def cached_calibration_path():
    return config_dir() / 'calibration.json'


def validate_transform(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(
            matrix[3], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError('Invalid finite homogeneous camera transform')
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4, rtol=0) \
            or abs(np.linalg.det(matrix[:3, :3]) - 1) > 1e-4:
        raise ValueError('Camera transform must be right-handed and approximately rigid')
    return matrix


def _atomic_write_if_changed(path, text):
    try:
        path = Path(path)
        if path.is_file() and path.read_text(encoding='utf-8') == text:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
        tmp.write_text(text, encoding='utf-8')
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def _xrservice_camera_row(entry):
    kb = [i for i in entry.get('intrinsics', ()) if i.get('cameraModel') == 'kb']
    if len(kb) != 1:
        raise ValueError(f"{entry.get('sourceCamera')}: expected one 'kb' intrinsic model")
    kb = kb[0]
    e = entry['extrinsics']
    if e.get('__units') != 'mm':
        raise ValueError(f"{entry.get('sourceCamera')}: extrinsics must be in mm")
    x = np.asarray(e['plus_x'], dtype=float)
    z = np.asarray(e['plus_z'], dtype=float)
    if x.shape != (3,) or z.shape != (3,) or abs(float(x @ z)) > 1e-4 \
            or abs(float(np.linalg.norm(x)) - 1.0) > 1e-4 or abs(float(np.linalg.norm(z)) - 1.0) > 1e-4:
        raise ValueError(f"{entry.get('sourceCamera')}: plus_x / plus_z are not orthonormal")
    y = np.cross(z, x)
    t = np.asarray(e['position'], dtype=float) * 0.001
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.c_[x, y, z]
    T[:3, 3] = t
    validate_transform(T)
    K = [[float(kb['fx']), 0.0, float(kb['cx'])],
         [0.0, float(kb['fy']), float(kb['cy'])],
         [0.0, 0.0, 1.0]]
    kb4 = [float(kb['k1']), float(kb['k2']), float(kb['k3']), float(kb['k4'])]
    if not np.isfinite(K).all() or not np.isfinite(kb4).all() or K[0][0] <= 0 or K[1][1] <= 0:
        raise ValueError(f"{entry.get('sourceCamera')}: invalid intrinsics")
    name = entry['sourceCamera']
    return {
        'id': name,
        'name': name,
        'width': int(entry['width']),
        'height': int(entry['height']),
        'model': 'KB4_factory',
        'K': K,
        'factory_K': K,
        'distortion': kb4,
        'factory_kb4': kb4,
        'calibrated_image_circle_diameter_degrees': entry.get('imageCircleDiameterInDeg', 180 if name.startswith('slam') else 170),
        'factory_parent': entry.get('parent'),
        'T_reference_from_camera_candidate': T.tolist(),
    }


def parse_xrservice_bytes(raw_bytes):
    data = json.loads(raw_bytes.decode('utf-8-sig'))
    cameras = {c['sourceCamera']: c for c in data.get('cameras', ()) if isinstance(c, dict) and 'sourceCamera' in c}
    missing = [name for name in TRACKING if name not in cameras]
    if missing:
        raise ValueError(f'xrservice.json missing tracking cameras: {missing}')
    rows = [_xrservice_camera_row(cameras[name]) for name in TRACKING]
    T_ref = validate_transform(rows[0]['T_reference_from_camera_candidate'])
    if not np.allclose(T_ref, np.eye(4), atol=1e-6, rtol=0):
        T_ref_inv = np.linalg.inv(T_ref)
        for row in rows:
            rebased = T_ref_inv @ np.asarray(row['T_reference_from_camera_candidate'], dtype=float)
            validate_transform(rebased)
            row['T_reference_from_camera_candidate'] = rebased.tolist()
        rows[0]['T_reference_from_camera_candidate'] = np.eye(4).tolist()
    return {
        'schema_version': 1,
        'coordinate_frame': 'slam_right_optical_metres',
        'reference': 'SLAM-right optical frame (factory camera0)',
        'source_pins': {
            'xrservice_json_sha256': hashlib.sha256(raw_bytes).hexdigest(),
            'exporter': 'frame_hand_tracking.geometry',
        },
        'cameras': rows,
    }


def _cameras_from_rig_dict(rig_dict):
    rows = [c for c in rig_dict.get('cameras', ()) if isinstance(c, dict) and c.get('id') in TRACKING]
    cameras = {c['id']: dict(c) for c in rows}
    if set(cameras) != set(TRACKING) or len(rows) != 4:
        raise ValueError('The calibration needs four uniquely identified tracking cameras')
    for camera in cameras.values():
        validate_transform(camera['T_reference_from_camera_candidate'])
    return {name: cameras[name] for name in TRACKING}


def load_rig(path):
    """The four tracking cameras of a calibration file (rig JSON or raw xrservice.json), by id."""
    raw = Path(path).read_bytes()
    parsed = json.loads(raw.decode('utf-8-sig'))
    cams = parsed.get('cameras', ())
    if cams and isinstance(cams[0], dict) and 'sourceCamera' in cams[0]:
        return _cameras_from_rig_dict(parse_xrservice_bytes(raw))
    return _cameras_from_rig_dict(parsed)


def load_rig_with_source(explicit_path=None, live_path=LIVE_XRSERVICE_PATH, cache_path=None, fallback_path=None):
    if explicit_path is not None and str(explicit_path) not in ('', 'auto'):
        return load_rig(explicit_path), str(explicit_path)

    cache = Path(cache_path) if cache_path is not None else cached_calibration_path()
    live = Path(live_path) if live_path is not None else LIVE_XRSERVICE_PATH
    if fallback_path is None:
        fallback_path = Path(__file__).resolve().parents[2] / 'calibration' / 'estimated-calibration.json'

    errors = []
    try:
        rig_dict = parse_xrservice_bytes(live.read_bytes())
        cameras = _cameras_from_rig_dict(rig_dict)
        _atomic_write_if_changed(cache, json.dumps(rig_dict, indent=2) + '\n')
        return cameras, f'{live} (live, cached to {cache})'
    except (OSError, ValueError, KeyError, TypeError) as err:
        errors.append(f'live {live}: {err}')

    try:
        cameras = load_rig(cache)
        return cameras, f'{cache} (saved cache)'
    except (OSError, ValueError, KeyError, TypeError) as err:
        errors.append(f'cache {cache}: {err}')

    try:
        cameras = load_rig(fallback_path)
        return cameras, f'{fallback_path} (estimated fallback)'
    except (OSError, ValueError, KeyError, TypeError) as err:
        errors.append(f'fallback {fallback_path}: {err}')

    raise RuntimeError('Unable to load camera rig from any tier: ' + '; '.join(errors))
