// SPDX-FileCopyrightText: Meta Platforms, Inc. and affiliates
// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace fht::umetrack {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;
using Mat4 = std::array<double, 16>;

constexpr int kJoints = 22;
constexpr int kFingerDofs = 20;
constexpr int kLandmarks = 21;
constexpr int kFrames = 17;
constexpr int kWristPoints = 7;

Mat4 identity4();
Mat4 mul(const Mat4& a, const Mat4& b);
Mat3 mul(const Mat3& a, const Mat3& b);
Mat4 inverse(const Mat4& m);
Vec3 transform_point(const Mat4& m, const Vec3& p);
Mat3 rotation_of(const Mat4& m);

struct Camera {
  enum class Model { Pinhole, Fisheye62 };
  Model model = Model::Pinhole;
  int width = 0, height = 0;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double k[6] = {0, 0, 0, 0, 0, 0};
  double p1 = 0, p2 = 0;
  Mat4 camera_to_world = identity4();
  double circle_x = 0, circle_y = 0, circle_r = 0;

  Vec3 world_to_eye(const Vec3& p) const;
  Vec3 eye_to_world(const Vec3& v) const;
  std::array<double, 2> eye_to_window(const Vec3& v) const;
  Vec3 window_to_eye(double x, double y) const;
};

struct HandModel {
  std::array<Vec3, kJoints> joint_rotation_axes{}, joint_rest_positions{};
  std::array<Vec3, kLandmarks> landmark_rest_positions{};
  std::array<std::array<double, 3>, kLandmarks> landmark_bone_weights{};
  std::array<std::array<int, 3>, kLandmarks> landmark_bone_indices{};
  std::array<std::array<double, 2>, kJoints> joint_limits{};

  HandModel scaled(double factor) const;
};

Mat3 so3_exp(const Vec3& angle_axis);

std::array<Mat4, kFrames> skinning_frames(const HandModel& hand, const double* joint_angles, const Mat4& wrist);
std::array<Vec3, kLandmarks> skin_landmarks(const HandModel& hand, const double* joint_angles, const Mat4& wrist);
std::array<Vec3, kLandmarks> landmarks_from_pose(const HandModel& hand, const double* joint_angles, const Mat4& wrist,
                                                 int hand_index);
std::array<double, kJoints> neutral_joint_angles(const HandModel& hand);

std::vector<Vec3> crop_points(const HandModel& hand, const double* joint_angles, const Mat4& wrist, int hand_index,
                              int num_points);
int visible_landmarks(const Camera& camera, const std::array<Vec3, kLandmarks>& landmarks);

struct CropOptions {
  int width = 96, height = 96;
  int num_points = 63;
  double focal_multiplier = 0.95;
  int min_visible = 19;
  int max_views = 2;
  bool sort_by_camera_index = true;
  bool mirror_right_hand = true;
};

bool crop_camera(const Camera& source, const std::vector<Vec3>& points, int width, int height, bool mirror,
                 double camera_angle_deg, double focal_multiplier, Camera& out);
double up_roll_degrees(const Camera& source, const std::vector<Vec3>& points, const Vec3& up);
std::vector<std::pair<int, Camera>> crop_cameras_for_pose(const std::vector<Camera>& cameras,
                                                          const std::vector<double>& camera_angles_deg,
                                                          const HandModel& hand, const double* joint_angles,
                                                          const Mat4& wrist, int hand_index,
                                                          const CropOptions& options, const Vec3* up = nullptr);

void warp(const Camera& source, const uint8_t* image, int stride, const Camera& crop, uint8_t* out);

Mat3 crop_intrinsics(const Camera& crop);
Mat4 crop_extrinsics(const Camera& crop, double units_to_metres);

Mat4 procrustes(const std::vector<Vec3>& from, const std::vector<Vec3>& to);
std::array<Vec3, kWristPoints> wrist_sample_points();

}
