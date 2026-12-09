# Frame Hand Tracking: technical notes

How it works, how to build it and how to release it. Installing and using it: [README.md](README.md).

```
4 tracking cameras ─► Frame Camera Access ─► hand tracking worker ─► frame_hand_ray SteamVR driver
                      (root service, asks     UmeTrack (add-on),      hand ray, pinch-click, 26-joint
                      before an app sees      or Mercury alone        skeleton for SteamVR / OpenXR apps
                      the cameras)
```

Research prototype, tested on one Steam Frame (SteamOS, SteamVR 2.18). How the parts fit together:
[docs/architecture.md](docs/architecture.md). The design decisions: [ADR 0001](docs/adr/0001-hand-tracking-backends.md).

## Installer options

[install.sh](install.sh) downloads the releases of this repository and of
[Frame Camera Access](https://github.com/ZzzDevXR/Steam-Frame-Camera-Access), checks their SHA-256, installs the
camera service as root, and registers the SteamVR driver and the user services. Everything else stays in your home
folder. Options go after `sudo bash -s --`:

- `--tracker two`: Mercury on the two SLAM cameras instead of all four.
- `--without-umetrack` / `--with-umetrack`: leave out or bring back the UmeTrack add-on; later runs remember it.
- `--build`: compile everything on the headset instead of downloading it. Takes about five minutes and needs `git`,
  `cmake`, `make`, `gcc`/`g++` and `pkg-config` with the Cairo, FreeType and Vulkan development files.

## Build from source

What `--build` runs. The two repositories sit side by side:

```sh
git clone https://github.com/ZzzDevXR/Steam-Frame-Camera-Access
git clone https://github.com/ZzzDevXR/Steam-Frame-Hand-Tracking

cd Steam-Frame-Camera-Access
bash scripts/build.sh
sudo bash scripts/install-daemon.sh

cd ../Steam-Frame-Hand-Tracking
bash scripts/setup-python.sh --tools
runtime/bin/python3 models/fetch_models.py --fp16
bash backends/mercury/build.sh                # Mercury and its backend, into build/lib
bash scripts/build-core.sh                    # the core and the fht-* tools
sh hand-ray/build.sh && sh hand-ray/install.sh
bash scripts/install-panel.sh                 # --tracker two: the SLAM cameras only
systemctl --user restart steamvr.service      # also restarts gamescope
```

## Settings

- `run.sh --model stock|e42b|umetrack|auto`: `auto`, the default, is UmeTrack when its add-on is installed, else
  Stock. The panel saves its choice in `~/.config/frame-hand-tracking/model`. `bash run.sh --help` lists the rest.
- `controls.json`: `umetrack_finder` (`stock` or `e42b`) and `umetrack_parameters`.
- `FHL_MERCURY_PATH=fhm`: run Mercury through the older `fhm_*` library instead of the core's backend.
- `FHT_BACKEND_PATH`: extra folders with backend libraries.

## UmeTrack add-on

Non-commercial (CC BY-NC 4.0, [backends/umetrack/NOTICE.md](backends/umetrack/NOTICE.md)), never part of the MIT
release. It has no hand detector: Mercury finds each hand and UmeTrack follows it on the SLAM cameras
(`core/hybrid.h`).

- **Backend:** `bash backends/umetrack/build_ncnn.sh` once, then
  `cmake --preset frame-umetrack && cmake --build --preset frame-umetrack`. The output is in
  `build/cmake-frame-umetrack/out/`.
- **Add-on asset:** `bash scripts/make-umetrack-asset.sh <version>` writes
  `dist/frame-hand-tracking-umetrack-aarch64.tar.gz`. It converts Meta's weights with
  `backends/umetrack/pack/umetrack_pack.py`, from `FHT_UMETRACK_CHECKPOINT=<pretrained_weights.torch>` or a download.
- **Install or remove it on its own:** `bash scripts/install-umetrack.sh [--remove]`.
- **Graphs:** exported on a PC with `python backends/umetrack/export/export.py <UmeTrack checkout at e263ec0>`
  (versions in `backends/umetrack/export/requirements.txt`).

## Tests and tools

- `bash scripts/build-core.sh --test`: the core's unit tests. `ctest --preset frame-umetrack` adds UmeTrack's, which
  skip without `FHT_UMETRACK_GOLDEN`, `FHT_UMETRACK_TRACKING_GOLDEN`, `FHT_UMETRACK_MODEL` and `FHT_REPLAY_SESSION`.
- In `build/bin`: `fht-catalog` (the installed models), `fht-replay-info` and `fht-replay-track` (replay a recording
  through a tracker), `fht-head-probe` (the driver's head poses).
- `bash scripts/lint.sh`: ruff, ShellCheck, actionlint and codespell. `--format` adds the formatters, `--fix` applies
  ruff's safe fixes.

## Release

After a build on the headset, run `bash scripts/make-release.sh <version>` here and in Frame Camera Access, and
`bash scripts/make-umetrack-asset.sh <version>` here. Attach each `dist/*.tar.gz` with its `.sha256` to a GitHub
release of its repository.

## Layout

| folder | what |
| --- | --- |
| `python/frame_hand_tracking/` | the worker: reads the cameras, runs the tracker, sends hands to the driver |
| `core/`, `include/fht/` | the native core (catalog, backends, hybrid tracker, replay), its C API and backend ABI |
| `backends/mercury/` | Monado's Mercury with the four-camera fork, as a backend and as the `fhm_*` library |
| `backends/umetrack/` | the UmeTrack add-on (non-commercial) |
| `models/` | Mercury's models and one `manifest.json` per model |
| `hand-ray/` | the `frame_hand_ray` SteamVR driver |
| `panel/` | the "Hand tracking" dashboard panel |
| `tests/`, `tools/` | unit tests; `notices.py` and `mercury_parity.py` |
| `calibration/` | the fallback camera calibration |
| `docs/` | the architecture and the design decisions |
| `LICENSES/`, `REUSE.toml`, `third_party/deps.toml` | licensing; `python tools/notices.py` writes `THIRD_PARTY.md` |

## License

MIT ([LICENSE](LICENSE)), by [ZzzDevXR](https://github.com/ZzzDevXR). Third-party parts keep their own licences
([THIRD_PARTY.md](THIRD_PARTY.md)): the Monado patches (BSL-1.0), the OpenVR headers (BSD-3-Clause) and the UmeTrack
add-on (CC BY-NC 4.0, non-commercial).

The Mercury models in `models/fp32/` were made by Moshi Turner at Collabora for
[Monado](https://monado.freedesktop.org). Their upstream repository states no license; their creators allowed this
project to use them. They are not covered by the MIT License ([models/README.md](models/README.md)).
