// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "umetrack_geometry.h"

namespace fht::umetrack {

constexpr int kCropPixels = 96 * 96;
constexpr int kMemorySize = 18 * 6 * 6;

struct NetworkInput {
  int views = 1;
  std::vector<float> images;
  std::array<std::array<float, 16>, 2> xf_view{};
  std::array<float, 16> xf_canon{};
  std::array<float, kMemorySize> mem_in{};
  std::array<float, 16> xf_mem{};
  std::array<float, kJoints * 3> skel_axes{}, skel_rest{};
};

struct NetworkOutput {
  std::array<float, kFingerDofs> joint_angles{};
  std::array<float, kWristPoints * 3> wrist_pts{};
  std::array<float, kLandmarks> sigmas{};
  std::array<float, kMemorySize> mem_out{};
};

using RunNetwork = std::function<bool(int views, const std::vector<const NetworkInput*>& inputs,
                                      std::vector<NetworkOutput>& outputs, std::string* error)>;

struct Pose {
  std::array<double, kJoints> joint_angles{};
  Mat4 wrist = identity4();
};

struct TrackerOptions {
  CropOptions crop;
  double velocity_lead = 0;
  double max_speed = 3.0;
};

struct FrameContext {
  int64_t t_ns = 0;
  bool has_up = false;
  Vec3 up{};
};

enum class TrackState { None, Tracked, Lost };

struct HandResult {
  TrackState state = TrackState::None;
  bool fresh = false;
  Pose pose;
  std::array<float, kLandmarks> sigmas{};
  std::vector<int> cameras;
  std::vector<Camera> crops;
};

class Tracker {
 public:
  Tracker(HandModel hand, TrackerOptions options);

  void set_hand(const HandModel& hand) { hand_ = hand; }
  const HandModel& hand() const { return hand_; }
  void set_options(const TrackerOptions& options) { options_ = options; }

  void start(int hand_index, const Pose& pose);
  void stop(int hand_index);
  bool tracking(int hand_index) const { return tracks_[hand_index].active; }
  void set_pose(int hand_index, const Pose& pose) { tracks_[hand_index].pose = pose; }
  void rebase(const Mat4& new_from_old);

  bool process(const std::vector<Camera>& cameras, const std::vector<const uint8_t*>& images,
               const std::vector<int>& strides, const std::vector<double>& camera_angles, const RunNetwork& run,
               std::array<HandResult, 2>& out, std::string* error, const FrameContext& context = {});

  const NetworkInput* last_input(int hand_index) const {
    return tracks_[hand_index].has_input ? &tracks_[hand_index].input : nullptr;
  }
  const Vec3& velocity(int hand_index) const { return tracks_[hand_index].velocity; }

 private:
  struct Track {
    bool active = false, fresh = false, has_memory = false;
    Pose pose;
    std::array<float, kMemorySize> memory{};
    Mat4 previous_e0 = identity4();
    bool has_center = false;
    Vec3 center{}, velocity{};
    int64_t center_t = 0;
    bool has_input = false;
    NetworkInput input;
  };
  HandModel hand_;
  TrackerOptions options_;
  Track tracks_[2];
};

struct XrJoint {
  Vec3 position{};
  std::array<double, 4> orientation{0, 0, 0, 1};
};
std::array<XrJoint, 26> xr_joints(const HandModel& hand, const Pose& pose, int hand_index);

}
