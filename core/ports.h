// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fht/fht_backend.h"

namespace fht {
struct FrameSet {
  int64_t t_ns = 0;
  uint64_t set_index = 0;
  std::vector<fht_image> images;
  std::vector<std::vector<uint8_t>> pixels;
  std::optional<fht_pose> recorded_head;
};

class CameraSource {
 public:
  virtual ~CameraSource() = default;
  virtual const fht_rig& rig() const = 0;
  virtual bool next(FrameSet& out) = 0;
  virtual std::string last_error() const { return {}; }
};

class HeadPoseSource {
 public:
  virtual ~HeadPoseSource() = default;
  virtual std::optional<fht_pose> world_from_head(int64_t t_ns) = 0;
};

class Clock {
 public:
  virtual ~Clock() = default;
  virtual int64_t now_ns() = 0;
};

class HandSink {
 public:
  virtual ~HandSink() = default;
  virtual void publish(const fht_frame_out& hands, int64_t now_ns) = 0;
};

class Tracker {
 public:
  virtual ~Tracker() = default;
  virtual const fht_backend_info& info() const = 0;
  virtual int32_t process(const fht_frame_in& in, fht_frame_out& out) = 0;
  virtual int32_t reset(uint32_t hand_mask) = 0;
  virtual int32_t set_param(const std::string& key, double value) = 0;
  virtual std::string describe_params() = 0;
  virtual std::string stats_json() = 0;
  virtual std::string last_error() const = 0;
};

void clear_frame_out(fht_frame_out& out, int64_t t_ns);

std::unique_ptr<CameraSource> make_replay_source(const std::string& session_dir, std::string* error);
std::unique_ptr<CameraSource> make_synthetic_source(uint32_t sets, int64_t start_ns = 1000000000,
                                                    int64_t period_ns = 30000000);
std::unique_ptr<Clock> make_real_clock();

}
