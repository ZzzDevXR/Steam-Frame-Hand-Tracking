// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <time.h>

#include <cmath>
#include <cstdio>
#include <cstring>

#include "ports.h"
#include "replay.h"

namespace fht {

namespace {

class ReplaySource : public CameraSource {
 public:
  bool open(const std::string& dir, std::string* error) {
    if (!replay_.open(dir, error)) return false;
    return replay_.rig(rig_, error);
  }
  const fht_rig& rig() const override { return rig_; }
  bool next(FrameSet& out) override {
    if (position_ >= replay_.size()) return false;
    const ReplaySet& s = replay_.set(position_);
    const auto& cams = replay_.cameras();
    out.images.clear();
    out.pixels.resize(cams.size());
    out.set_index = s.set_index;
    out.t_ns = 0;
    for (size_t c = 0; c < cams.size(); ++c) {
      if (s.offset[c] < 0) continue;
      out.pixels[c].resize(size_t(cams[c].width) * cams[c].height);
      if (!replay_.read(position_, c, out.pixels[c].data(), out.pixels[c].size(), false, &error_)) return false;
      out.images.push_back(fht_image{cams[c].fca_index, cams[c].width, cams[c].height, cams[c].width,
                                     out.pixels[c].data()});
      if (cams[c].name == "slam_right" || out.t_ns == 0) out.t_ns = s.sof_ns[c];
    }
    if (s.head_valid) out.recorded_head = s.world_from_head;
    else out.recorded_head.reset();
    ++position_;
    return true;
  }
  std::string last_error() const override { return error_; }

 private:
  Replay replay_;
  fht_rig rig_{};
  size_t position_ = 0;
  std::string error_;
};

class SyntheticSource : public CameraSource {
 public:
  SyntheticSource(uint32_t sets, int64_t start_ns, int64_t period_ns)
      : sets_(sets), start_ns_(start_ns), period_ns_(period_ns) {
    std::memset(&rig_, 0, sizeof rig_);
    rig_.struct_size = sizeof rig_;
    const char* names[4] = {"slam_right", "slam_left", "upper_left", "upper_right"};
    const uint32_t w[4] = {1056, 1056, 640, 640}, h[4] = {1024, 1024, 480, 480};
    const double x[4] = {0.05, -0.05, -0.04, 0.04};
    rig_.num_cameras = 4;
    for (uint32_t c = 0; c < 4; ++c) {
      fht_camera& cam = rig_.cameras[c];
      cam.camera_id = c;
      std::snprintf(cam.name, sizeof cam.name, "%s", names[c]);
      cam.width = w[c];
      cam.height = h[c];
      const double f = w[c] * 0.35;
      const double K[9] = {f, 0, w[c] / 2.0, 0, f, h[c] / 2.0, 0, 0, 1};
      std::memcpy(cam.K, K, sizeof K);
      const double T[16] = {1, 0, 0, x[c], 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1};
      std::memcpy(cam.head_from_camera, T, sizeof T);
    }
  }
  const fht_rig& rig() const override { return rig_; }
  bool next(FrameSet& out) override {
    if (index_ >= sets_) return false;
    out.t_ns = start_ns_ + int64_t(index_) * period_ns_;
    out.set_index = index_;
    out.images.clear();
    out.pixels.resize(rig_.num_cameras);
    const double phase = double(index_) * 0.05;
    for (uint32_t c = 0; c < rig_.num_cameras; ++c) {
      const fht_camera& cam = rig_.cameras[c];
      auto& px = out.pixels[c];
      px.assign(size_t(cam.width) * cam.height, 20);
      const double cx = cam.width * (0.5 + 0.3 * std::sin(phase)), cy = cam.height * (0.5 + 0.2 * std::cos(phase));
      const double r = cam.width * 0.08;
      for (uint32_t y = 0; y < cam.height; ++y)
        for (uint32_t x = 0; x < cam.width; ++x) {
          const double dx = x - cx, dy = y - cy;
          if (dx * dx + dy * dy < r * r) px[size_t(y) * cam.width + x] = 200;
        }
      out.images.push_back(fht_image{cam.camera_id, cam.width, cam.height, cam.width, px.data()});
    }
    out.recorded_head.reset();
    ++index_;
    return true;
  }

 private:
  fht_rig rig_;
  uint32_t sets_, index_ = 0;
  int64_t start_ns_, period_ns_;
};

class RealClock : public Clock {
 public:
  int64_t now_ns() override {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
  }
};

}

std::unique_ptr<CameraSource> make_replay_source(const std::string& session_dir, std::string* error) {
  auto s = std::make_unique<ReplaySource>();
  if (!s->open(session_dir, error)) return nullptr;
  return s;
}

std::unique_ptr<CameraSource> make_synthetic_source(uint32_t sets, int64_t start_ns, int64_t period_ns) {
  return std::make_unique<SyntheticSource>(sets, start_ns, period_ns);
}

std::unique_ptr<Clock> make_real_clock() { return std::make_unique<RealClock>(); }

}
