import argparse
import gc
import itertools
import json
import os
from pathlib import Path
import time
import numpy as np

from .camera_access import CameraAccessSource
from .external_roi import controls as acquisition_controls
from .geometry import load_rig_with_source
from .hand_status import HandStatus, frame_status
from .mercury import SHIPPED_GUARDS
from .optimizer_controls import mercury_optimizer_controls, mercury_reset_signature

CAMERA_ORDER = ['slam_left', 'slam_right', 'upper_left', 'upper_right']
PAIRS = list(itertools.combinations(CAMERA_ORDER, 2))
MODEL_CHOICES = ('stock', 'e42b', 'umetrack')
AUTO_MODEL = 'auto'
CONTROLS_POLL_S = .25


def model_file_path():
    config_home = os.environ.get('XDG_CONFIG_HOME')
    base = Path(config_home) if config_home else (Path.home() / '.config')
    return base / 'frame-hand-tracking' / 'model'


def read_model_choice(path):
    try:
        value = Path(path).read_text(encoding='utf-8').strip().lower()
    except OSError:
        return None
    return value if value in MODEL_CHOICES else None


def default_model(core, install_root):
    if core is not None:
        try:
            entry = core.model_entry(install_root, 'umetrack')
        except (OSError, RuntimeError, ValueError):
            entry = None
        if entry is not None and entry.get('status') == 'ok':
            return 'umetrack'
    return 'stock'


def resolve_models_dir(model_name):
    repo_root = Path(__file__).resolve().parents[2]
    if model_name == 'e42b':
        env_dir = os.environ.get('FHL_MERCURY_MODELS_E42B_DIR')
        return Path(env_dir) if env_dir else (repo_root / 'models' / 'e42b-fp16')
    env_dir = os.environ.get('FHL_MERCURY_MODELS_DIR')
    return Path(env_dir) if env_dir else (repo_root / 'models' / 'fp16')


class StatusFile:
    def __init__(self):
        base = os.environ.get('XDG_RUNTIME_DIR')
        self.path = Path(base) / 'frame-hand-tracking' / 'status.json' if base else None
        self.last_write, self.window_start, self.processed = 0., time.monotonic(), 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, state, message, hands=0, rate=0., hand_status=('not_seen', 'not_seen'), model='stock', extra=None):
        if self.path is None:
            return
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'pid': os.getpid(), 'updated_unix': time.time(), 'state': state,
                                   'message': message, 'hands': hands, 'rate_hz': round(rate, 1),
                                   'left': hand_status[0], 'right': hand_status[1], 'model': model,
                                   **(extra or {})}),
                       encoding='utf-8')
        os.replace(tmp, self.path)

    def update(self, record, source, hand_status=('not_seen', 'not_seen'), model='stock', force=False, extra=None):
        status = record.get('status', '')
        if status not in ('camera_source_wait', 'worker_error', 'paused'):
            self.processed += 1
        now = time.monotonic()
        if not force and now - self.last_write < .5:
            return
        rate = self.processed / max(1e-3, now - self.window_start)
        self.last_write, self.window_start, self.processed = now, now, 0
        if status == 'worker_error':
            state, message = 'error', record.get('error', 'error')
        elif status == 'camera_source_wait':
            state, message = 'waiting', record.get('error', 'waiting for camera frames')
        elif status == 'paused':
            state, message = 'paused', 'paused'
        else:
            state, message = 'streaming', getattr(source, 'message', 'tracking')
        self.write(state, message, sum(1 for h in record.get('hands') or [] if h.get('valid', True)), rate,
                   hand_status, model=model, extra=extra)


class RetryPending(Exception):
    pass


def core_path_problem(core, install_root, model, models_dir):
    if os.environ.get('FHL_MERCURY_PATH', 'core') == 'fhm':
        return 'FHL_MERCURY_PATH=fhm'
    if core is None:
        return 'no core library'
    entry = core.model_entry(install_root, model)
    if entry is None or not entry.get('files'):
        return f'{model} is not in the model catalog'
    if Path(models_dir).resolve() != Path(entry['files'][0]['path']).resolve().parent:
        return f'models folder override {models_dir}'
    return None


def next_retry_delay(previous_s, first_s=.25, longest_s=10.):
    return first_s if previous_s <= 0 else min(previous_s * 2, longest_s)


class ErrorLog:
    def __init__(self, repeat_s=60.):
        self.repeat_s = repeat_s
        self.message, self.logged_s, self.attempts = None, 0., 0

    def failed(self, message, now_s):
        is_new = message != self.message
        if is_new:
            self.message, self.attempts = message, 0
        self.attempts += 1
        if not is_new and now_s - self.logged_s < self.repeat_s:
            return None
        self.logged_s = now_s
        return f'error: {message}' if is_new else f'error, still after {self.attempts} attempts: {message}'

    def recovered(self):
        if self.message is None:
            return None
        line = f'recovered after {self.attempts} failed attempts: {self.message}'
        self.message, self.attempts = None, 0
        return line


def controls_stamp(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def load_controls(path, previous):
    if not path.exists():
        return previous
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return previous
    if not isinstance(value, dict):
        raise ValueError('Controls must be an object')
    if value.get('schema_version') != 1:
        raise ValueError('Unsupported control schema')
    if value.get('tracker') not in ('mercury', 'mercury_nview'):
        raise ValueError('Unknown tracker')
    if value.get('model', 'stock') not in (*MODEL_CHOICES, AUTO_MODEL):
        raise ValueError('Unknown model')
    for key, default in [('min_confidence', .3), ('smoothing', .2)]:
        number = value.get(key, default)
        if isinstance(number, bool) or not isinstance(number, (float, int)) or not np.isfinite(number) or \
                not 0 <= number <= 1:
            raise ValueError(f'Invalid {key}')
    if type(value.get('revision', 0)) is not int or value.get('revision', 0) < 0:
        raise ValueError('Invalid control revision')
    if type(value.get('paused', False)) is not bool:
        raise ValueError('Invalid pause state')
    selected = value.get('cameras')
    if not isinstance(selected, dict) or set(selected) != set(CAMERA_ORDER) or \
            any(type(flag) is not bool for flag in selected.values()):
        raise ValueError('Cameras must specify four known boolean selections')
    if type(value.get('pair_index', 0)) is not int or not 0 <= value.get('pair_index', 0) < 6:
        raise ValueError('Invalid pair selection')
    if value.get('detector_orientation_degrees', 0) not in (0, 90, 180, 270):
        raise ValueError('Invalid detector_orientation_degrees')
    if type(value.get('phase_filter', 'bright')) is not str or value.get('phase_filter', 'bright') not in ('bright','raw'):
        raise ValueError('Invalid phase filter')
    mercury_optimizer_controls(value)
    if value.get('umetrack_finder', 'stock') not in ('stock', 'e42b'):
        raise ValueError('umetrack_finder must be stock or e42b')
    for key in ('nview_parameters', 'mercury_parameters', 'umetrack_parameters'):
        native = value.get(key, {})
        if not isinstance(native, dict) or any(type(k) is not str or not isinstance(v, (int, float)) or
                                               not np.isfinite(v) for k, v in native.items()):
            raise ValueError(f'{key} must map setting names to finite numbers')
    acquisition_controls(value)
    return value


def run(controls_path, calibration='auto', duration=60, fps=0, detector_orientation=0, live_max_age_ms=500.,
        phase_filter='bright', hand_ray=None, device_config='/persist/device_config.json', pinch_min_confidence=0.,
        fallback_calibration=None):
    controls = {'schema_version': 1, 'revision': 0, 'tracker': 'mercury_nview', 'pair_index': 0,
                'cameras': {c: True for c in CAMERA_ORDER}, 'min_confidence': .5, 'model': 'stock',
                'smoothing': .2, 'mercury_opt_smooth_factor': 2.0, 'mercury_optimize_hand_size': True,
                'paused': False, 'detector_orientation_degrees': detector_orientation, 'phase_filter': phase_filter}
    controls_path = Path(controls_path)
    controls = load_controls(controls_path, controls)
    model_path = model_file_path()
    file_model = read_model_choice(model_path)
    if file_model is not None:
        controls = dict(controls, model=file_model)
    active_model = '' if controls.get('model', 'stock') == AUTO_MODEL else controls.get('model', 'stock')
    auto_model = None
    cameras, rig_source = load_rig_with_source(explicit_path=calibration, fallback_path=fallback_calibration)
    print(f'camera rig: {rig_source}', flush=True)
    source = CameraAccessSource(cameras, max_age_ms=live_max_age_ms,
                                min_mean=0. if controls.get('phase_filter', phase_filter) == 'raw' else 10.)
    from .hand_interaction import head_from_camera_or_default
    guard_head_from_camera = head_from_camera_or_default(device_config)[0]
    hand_ray_sender = None
    if hand_ray is not None:
        from .hand_interaction import HandRaySender
        ray_device_config, pinch_begin_m, pinch_end_m = hand_ray
        ray_head_from_camera, ray_source = head_from_camera_or_default(ray_device_config)
        print(f'hand-ray device config: {ray_source}', flush=True)
        hand_ray_sender = HandRaySender(ray_head_from_camera, pinch_begin_m, pinch_end_m,
                                        min_confidence=pinch_min_confidence)
    backend, last_config, was_paused, mercury_path = None, None, False, None
    next_controls_check = 0.
    started, next_frame = time.monotonic(), time.monotonic()
    status_file = StatusFile()
    status_file.write('starting', 'starting', model=active_model)
    stamp = controls_stamp(controls_path)
    model_stamp = controls_stamp(model_path)
    hand_status = (HandStatus(), HandStatus())
    errors, retry_delay, retry_at = ErrorLog(), 0., 0.
    core, head = None, None
    install_root = Path(__file__).resolve().parents[2]
    try:
        from .core import Core
        core = Core()
        print(f'core library {core.version} ({core.path})', flush=True)
    except (OSError, RuntimeError) as error:
        print(f'core library not loaded ({error}): no model checks, no head poses', flush=True)
    if core is not None:
        try:
            head = core.head_start()
        except RuntimeError as error:
            print(f'head poses: {error}', flush=True)
    head_sets, head_hits = 0, 0

    def working():
        nonlocal retry_delay
        retry_delay = 0.
        line = errors.recovered()
        if line:
            print(line, flush=True)

    gc.collect()
    gc.freeze()
    while time.monotonic() - started < duration:
        now = time.monotonic()
        if fps > 0:
            if now < next_frame:
                time.sleep(min(next_frame - now, .05))
                continue
            next_frame = max(next_frame + 1 / fps, now)
        record = {'hands': []}
        force_status = False
        try:
            controls_changed = model_changed = False
            if now >= next_controls_check:
                next_controls_check = now + CONTROLS_POLL_S
                new_stamp = controls_stamp(controls_path)
                controls_changed = new_stamp != stamp
                if controls_changed:
                    loaded = load_controls(controls_path, controls)
                    if loaded is not controls:
                        stamp = new_stamp
                    controls = loaded
                new_model_stamp = controls_stamp(model_path)
                model_changed = new_model_stamp != model_stamp
                if model_changed:
                    model_stamp = new_model_stamp
                    choice = read_model_choice(model_path)
                    if choice is not None:
                        controls = dict(controls, model=choice)
            if now < retry_at and not (controls_changed or model_changed):
                raise RetryPending(errors.message)
            active_model = controls.get('model', 'stock')
            if active_model == AUTO_MODEL:
                if auto_model is None or controls_changed or model_changed:
                    auto_model = default_model(core, install_root)
                active_model = auto_model
            orientation = int(controls.get('detector_orientation_degrees', detector_orientation))
            native_parameters = mercury_optimizer_controls(controls)
            for camera in cameras.values():
                camera['mercury_camera_orientation_degrees'] = orientation
            selected = [c for c in CAMERA_ORDER if controls.get('cameras', {}).get(c, False)]
            if controls.get('paused') or len(selected) < 2:
                if not was_paused and backend is not None:
                    backend.reset()
                force_status = not was_paused
                was_paused = True
                record.update(status='paused', hands=[])
                time.sleep(.05)
            else:
                was_paused = False
                requested_phase = controls.get('phase_filter', phase_filter)
                source.min_mean = 0. if requested_phase == 'raw' else 10.
                pairs = [p for p in PAIRS if set(p).issubset(selected)] if len(selected) > 2 else [tuple(selected)]
                models_dir = resolve_models_dir(active_model)
                config = (controls['tracker'], tuple(selected), int(controls.get('pair_index', 0)),
                          float(controls['min_confidence']), orientation, mercury_reset_signature(controls),
                          requested_phase, tuple(sorted(acquisition_controls(controls).items())),
                          tuple(sorted(controls.get('nview_parameters', {}).items()))
                          if controls['tracker'] == 'mercury_nview' else None,
                          tuple(sorted(controls.get('mercury_parameters', {}).items())),
                          active_model, str(models_dir),
                          (controls.get('umetrack_finder', 'stock'),
                           tuple(sorted(controls.get('umetrack_parameters', {}).items())))
                          if active_model == 'umetrack' else None)
                guards = {**SHIPPED_GUARDS, **{k: float(v) for k, v in controls.get('mercury_parameters', {}).items()}}
                if config != last_config:
                    if backend is not None:
                        status_file.write('starting', f'loading {active_model} model', model=active_model)
                        backend.close()
                    backend = None
                    if core is not None:
                        problem = core.model_problem(install_root, active_model,
                                                     None if active_model == 'umetrack' else models_dir)
                        if problem:
                            raise RuntimeError(problem)
                    if active_model == 'umetrack':
                        if core is None:
                            raise RuntimeError('UmeTrack needs the native core (build/lib/libfht_core.so)')
                        from .hybrid_core import CoreHybridBackend
                        finder = controls.get('umetrack_finder', 'stock')
                        print(f'loading UmeTrack with the {finder} finder', flush=True)
                        backend = CoreHybridBackend(
                            core, install_root, cameras, finder=finder,
                            mercury_parameters={'min_detection_confidence': float(controls['min_confidence']),
                                                **native_parameters, **guards},
                            external_roi=acquisition_controls(controls),
                            umetrack_parameters=controls.get('umetrack_parameters', {}),
                            head_from_reference=guard_head_from_camera)
                        mercury_path = 'core'
                        print(f'UmeTrack through the core: {backend.info["library"]}', flush=True)
                    elif controls['tracker'] == 'mercury_nview':
                        from .mercury_nview import NViewBackend, DEFAULT_VIEWS
                        views = [c for c in DEFAULT_VIEWS if c in selected]
                        parameters = {'min_detection_confidence': float(controls['min_confidence']),
                                      **native_parameters, **guards,
                                      **{k: float(v) for k, v in controls.get('nview_parameters', {}).items()}}
                        why = core_path_problem(core, install_root, active_model, models_dir)
                        if why is None:
                            from .mercury_core import CoreNViewBackend
                            try:
                                backend = CoreNViewBackend(core, install_root, active_model, cameras, views=views,
                                                           parameters=parameters,
                                                           external_roi=acquisition_controls(controls),
                                                           head_from_reference=guard_head_from_camera)
                                mercury_path = 'core'
                                print(f'Mercury through the core: {backend.info["library"]}', flush=True)
                            except RuntimeError as error:
                                why = str(error)
                        if backend is None:
                            print(f'Mercury through the fhm_* library ({why})', flush=True)
                            backend = NViewBackend(cameras=cameras, views=views, models_dir=models_dir,
                                                   external_roi=acquisition_controls(controls),
                                                   parameters=parameters, head_from_reference=guard_head_from_camera)
                            mercury_path = 'fhm'
                    else:
                        from .mercury import MercuryBackend
                        backend = MercuryBackend(camera_pairs=pairs, cameras=cameras,
                                                 models_dir=models_dir,
                                                 external_roi=acquisition_controls(controls),
                                                 parameters={'min_detection_confidence': float(controls['min_confidence']),
                                                             **native_parameters, **guards},
                                                 head_from_reference=guard_head_from_camera)
                        mercury_path = 'fhm'
                    last_config = config
                    force_status = True
                source_stamp, images = source.read(selected)
                head_pose = head.at(source_stamp) if head is not None else None
                if getattr(backend, 'uses_head_pose', False):
                    record.update(backend.process(images, cameras, source_stamp, head=head_pose))
                else:
                    record.update(backend.process(images, cameras, source_stamp))
                record['source_timestamp_ns'] = source_stamp
                if head is not None:
                    head_sets += 1
                    head_hits += head_pose is not None
        except RetryPending as pending:
            record.update(status='worker_error', error=str(pending), hands=[])
        except TimeoutError as error:
            record.update(status='camera_source_wait', error=str(error), hands=[])
            working()
        except Exception as error:
            message = f'{type(error).__name__}: {error}'
            record.update(status='worker_error', error=message, hands=[])
            last_config = None
            failed_at = time.monotonic()
            retry_delay = next_retry_delay(retry_delay)
            retry_at = failed_at + retry_delay
            line = errors.failed(message, failed_at)
            if line:
                print(line, flush=True)
        else:
            working()
        if hand_ray_sender is not None:
            hand_ray_sender.process(record, model=active_model)
        hands = [None, None]
        for hand in record.get('hands') or []:
            if hand.get('hand_id') in (0, 1) and hand.get('valid', True):
                hands[hand['hand_id']] = hand
        qualities = record.get('hand_quality') or [None, None]
        too_dark = record.get('status') == 'camera_source_wait' and 'too dark' in record.get('error', '')
        frame_now = time.monotonic()
        shown = [hand_status[side].update('too_dark' if too_dark else frame_status(hands[side], qualities[side]),
                                          frame_now) for side in (0, 1)]
        extra = {'mercury_path': mercury_path}
        if head is not None:
            stats = head.stats()
            extra.update(head_pose_hz=round(stats['rate_hz'], 1),
                         head_pose_coverage=round(head_hits / head_sets, 3) if head_sets else None)
        status_file.update(record, source, shown, model=active_model, force=force_status, extra=extra)
    if backend is not None:
        backend.close()
    if head is not None:
        head.close()
    source.close()
    status_file.write('stopped', 'stopped', model=active_model)


def main():
    p = argparse.ArgumentParser(
        description='Hand tracking worker: Frame Camera Access -> Mercury -> frame_hand_ray SteamVR driver.')
    p.add_argument('--calibration', default='auto',
                   help='camera rig JSON, or "auto" to load live /persist/xrservice.json -> saved cache -> fallback')
    p.add_argument('--fallback-calibration', default=None,
                   help='estimated calibration JSON used only if live /persist and saved cache are unavailable')
    p.add_argument('--control', required=True, help='settings JSON, re-read when it changes (run.sh writes it)')
    p.add_argument('--duration', type=float, default=60)
    p.add_argument('--fps', type=float, default=0,
                   help='Optional rate limit in Hz (0 = paced directly by camera frames)')
    p.add_argument('--detector-orientation', choices=[0, 90, 180, 270], type=int, default=0)
    p.add_argument('--live-max-age-ms', type=float, default=500.)
    p.add_argument('--phase-filter', choices=['bright', 'raw'], default='bright',
                   help='Which camera sets to process: bright keeps the sets whose slam_right mean brightness is at '
                        'least 10 (the cameras alternate bright and short exposures), raw keeps every set.')
    p.add_argument('--hand-ray', action='store_true',
                   help='Send pinch + hand anchors to the frame_hand_ray SteamVR driver (@frame_hand_ray socket).')
    p.add_argument('--device-config', default='/persist/device_config.json',
                   help='Frame device_config.json giving the camera-to-head transform for --hand-ray (and where the '
                        "eyes are for the tracker's too-close guard)")
    p.add_argument('--pinch-begin-m', type=float, default=.020)
    p.add_argument('--pinch-end-m', type=float, default=.055)
    from .hand_interaction import PINCH_MIN_CONFIDENCE
    p.add_argument('--pinch-min-confidence', type=float, default=PINCH_MIN_CONFIDENCE,
                   help='thumb and index tip confidence a pinch needs (Mercury keypoint confidence; 0 = no gating)')
    a = p.parse_args()
    if a.hand_ray and not 0 < a.pinch_begin_m < a.pinch_end_m <= .2:
        p.error('pinch thresholds need 0 < begin < end <= 0.2 m')
    if not np.isfinite(a.pinch_min_confidence) or not 0 <= a.pinch_min_confidence <= 1:
        p.error('pinch-min-confidence must be within 0..1')
    if not np.isfinite(a.fps) or not np.isfinite(a.duration) or a.fps < 0 or a.duration <= 0:
        p.error('fps must be finite and >= 0, duration must be finite and positive')
    if not np.isfinite(a.live_max_age_ms) or not 0 < a.live_max_age_ms <= 2000:
        p.error('live-max-age-ms must be finite and in (0,2000]')
    try:
        run(a.control, a.calibration, a.duration, a.fps, a.detector_orientation, a.live_max_age_ms, a.phase_filter,
            hand_ray=(a.device_config, a.pinch_begin_m, a.pinch_end_m) if a.hand_ray else None,
            device_config=a.device_config, pinch_min_confidence=a.pinch_min_confidence,
            fallback_calibration=a.fallback_calibration)
    except Exception as error:
        raise SystemExit(f'{type(error).__name__}: {error}') from error


if __name__ == '__main__':
    main()
