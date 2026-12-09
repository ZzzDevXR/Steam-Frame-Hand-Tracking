<!--
SPDX-FileCopyrightText: 2026 ZzzDevXR
SPDX-License-Identifier: CC-BY-NC-4.0
-->
# UmeTrack add-on: non-commercial

Everything in this folder is under **CC BY-NC 4.0** ([legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode);
the full text also ships next to this notice, as `CC-BY-NC-4.0.txt` or in `LICENSES/`): **non-commercial use only**.
It is not part of the MIT-licensed release. It ships as a separate release asset, the UmeTrack add-on. `install.sh` adds
it by default and names these terms as it does; `install.sh --without-umetrack` leaves it out.

## Where it comes from

- **UmeTrack** is Meta's hand tracking network: *UmeTrack: Unified multi-view end-to-end hand tracking for VR*
  (Han et al., SIGGRAPH Asia 2022), <https://github.com/facebookresearch/UmeTrack>, commit
  `e263ec0844abf73457468a050a75853444d33d69`, © Meta Platforms, Inc. and affiliates, CC BY-NC 4.0.
- The graphs in `graphs/` are exported from Meta's code by `export/export.py` (on a PC, with PyTorch). They contain
  the network's structure and no weights.
- **The add-on contains the weights** (`models/umetrack/umetrack_weights_fp32.bin` and `_fp16.bin`), converted from
  Meta's `pretrained_models/pretrained_weights.torch` at the pinned commit (SHA-256
  `72eab0ea2c5c4518188ede4cf62e98f62eb1e4ef13628c0f20ad3fc56d1bf18d`) by `pack/umetrack_pack.py` (numpy only) when
  the add-on is built (`scripts/make-umetrack-asset.sh`). Every file is checked against the SHA-256 in
  `graphs/layout.json`, so anyone can rebuild the same bytes from Meta's checkpoint with the packer.
- Meta does not endorse this project or the add-on. CC BY-NC 4.0 licenses no patent or trademark rights.

## Changes we made

Each BatchNorm that follows a convolution is folded into that convolution, in float64 and then rounded to float32,
so every machine produces the same bytes. The fp16 graphs and weights are the same network at half precision. That's
all: no retraining, no changed weights.

## The C++ tracker and backend

- `src/umetrack_geometry.*` ports Meta's tracking geometry from its Python: the Fisheye62 and pinhole cameras, the
  crops (`perspective_crop.py`, `crop.py`), the crop warp (`tracker._warp_image`), the skinning
  (`hand_skinning.py`) and the wrist decode (`model_utils.procrustes_align`). `tests/umetrack_geometry_test.cpp`
  checks it against Meta's Python on golden data (`export/make_golden.py`).
- `src/umetrack_tracker.*` is Meta's tracking loop (`lib/tracker/tracker.py`) with crops from the previous predicted
  pose, and the OpenXR joints from UmeTrack's bones. `tests/umetrack_tracker_test.cpp` checks it against Meta's
  `HandTracker` in PyTorch running the same loop (`export/make_tracking_golden.py`).
- `src/onnx_network.*` runs the graphs on ONNX Runtime: the full graphs, or the head graphs after the image
  backbone ran in ncnn.
- `src/ncnn_backbone.*` runs the image backbone in [ncnn](https://github.com/Tencent/ncnn) (Tencent, BSD-3-Clause,
  `build_ncnn.sh`), built in memory from `graphs/umetrack_backbone.json` and the fp32 weights. This is the default:
  the backbone is 96% of the network's time, and ncnn's fp16 Winograd convolutions run it 2.7x faster than ONNX
  Runtime's fp16 on the Frame.
  `tests/umetrack_tracker_test.cpp` checks it against the full graphs and on Meta's recording.
- `src/fht_backend_umetrack.cpp` is the ABI v1 backend, `libfht_backend_umetrack.so`. It needs seeds: the core's
  hybrid pipeline (`core/hybrid.h`, MIT) has Mercury find each hand first. `tests/umetrack_backend_test.cpp` runs it on
  a recording.

Our rules on top of Meta's loop, all switchable: each crop rolled so the headset's up is up in it instead of Meta's
fixed angle per camera; crops aimed ahead of fast hands; hands reported unsure from the network's landmark
uncertainty; lost hands when they are implausibly far away or behind the face; the Frame's lens circles in the
camera choice; and Meta's sizing network run on the first confident two-camera views.

## The graphs

Per hand; batch = hands. Metres.

| graph | inputs | outputs |
|---|---|---|
| `umetrack_1view_*` | `images` [B,1,96,96] 0..1, `xf_view` [B,1,4,4], `mem_in` [B,18,6,6], `xf_mem` [B,4,4], `skel_axes` and `skel_rest` [B,22,3] | `joint_angles` [B,20], `wrist_pts` [B,7,3], `sigmas` [B,21], `mem_out` [B,18,6,6] |
| `umetrack_2view_*` | the same with 2 views, plus `xf_canon` [B,4,4] | the same |
| `umetrack_scale_*` | `images`, `xf_view`, `xf_canon`, `mem_in`, `xf_mem` (2 views) | `scale` [B]: the hand's size relative to Meta's generic hand |
| `*_head_*` | the same graph's inputs with `features` [B,views,72,6,6] (float32: the image backbone's output for each crop) instead of `images` | the same graph's outputs |

The head graphs are the other graphs cut at the image backbone's output by `export/split_backbone.py`, which also
writes `umetrack_backbone.json`: the backbone as a list of layers (29 convolutions with their weights' places in both
weight files, a max pool, 12 residual adds). Fed with the full graph's own backbone output, every head graph gives
exactly the full graph's outputs; the layer list, run in numpy, matches ONNX Runtime's backbone to 4·10⁻⁷
(`layout.json`, "checks", "split").

- `xf_view`, 1 view: S = diag(1, 1, f/200, 1).
- `xf_view`, 2 views: S0⁻¹ E0 Ev⁻¹ Sv per view, with `xf_canon` = S0.
- `xf_mem`: E0(now) E0(previous)⁻¹, or the identity with zero memory when there is no previous frame.
- `wrist_pts` are rigid wrist points in camera 0, for a left hand.

`graphs/layout.json` lists every weight tensor: its checkpoint key, the BatchNorm folds, its dtype, shape and place
in the weights file, and the SHA-256 of each finished file.
