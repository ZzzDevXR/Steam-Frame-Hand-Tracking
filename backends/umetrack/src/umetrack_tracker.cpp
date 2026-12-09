// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include "umetrack_tracker.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace fht::umetrack {

namespace {

std::array<float, 16> to_float(const Mat4& m) {
  std::array<float, 16> f{};
  for (int i = 0; i < 16; ++i) f[i] = float(m[i]);
  return f;
}

Mat4 from_float(const std::array<float, 16>& f) {
  Mat4 m{};
  for (int i = 0; i < 16; ++i) m[i] = double(f[i]);
  return m;
}

std::array<float, 16> view_scale(const Camera& crop) {
  std::array<float, 16> s = to_float(identity4());
  s[10] = float(crop.fx) / 200.0f;
  return s;
}

Vec3 normalize(const Vec3& v) {
  const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  return {v[0] / n, v[1] / n, v[2] / n};
}

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec3 rotate(const Mat4& m, const Vec3& v) {
  return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
          m[8] * v[0] + m[9] * v[1] + m[10] * v[2]};
}

std::array<double, 4> quaternion(const Vec3& x, const Vec3& y, const Vec3& z) {
  const double m00 = x[0], m01 = y[0], m02 = z[0], m10 = x[1], m11 = y[1], m12 = z[1], m20 = x[2], m21 = y[2],
               m22 = z[2];
  std::array<double, 4> q{};
  const double tr = m00 + m11 + m22;
  if (tr > 0) {
    const double s = std::sqrt(tr + 1.0) * 2;
    q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s};
  } else if (m00 > m11 && m00 > m22) {
    const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2;
    q = {0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
  } else if (m11 > m22) {
    const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2;
    q = {(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s};
  } else {
    const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2;
    q = {(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s};
  }
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (double& c : q) c /= n;
  return q;
}

enum Landmark { kThumbTip = 0, kWristLandmark = 5, kThumbIntermediate = 6, kThumbDistal = 7, kPalm = 20 };
constexpr int finger_tip(int d) { return d; }
constexpr int finger_frame(int d, int k) { return 8 + (d - 1) * 3 + k; }

}

Tracker::Tracker(HandModel hand, TrackerOptions options) : hand_(std::move(hand)), options_(options) {}

void Tracker::start(int h, const Pose& pose) {
  tracks_[h] = Track{};
  tracks_[h].active = true;
  tracks_[h].fresh = true;
  tracks_[h].pose = pose;
}

void Tracker::stop(int h) { tracks_[h] = Track{}; }

void Tracker::rebase(const Mat4& new_from_old) {
  const Mat4 old_from_new = inverse(new_from_old);
  for (Track& t : tracks_) {
    if (!t.active) continue;
    t.pose.wrist = mul(new_from_old, t.pose.wrist);
    t.previous_e0 = mul(t.previous_e0, old_from_new);
    t.center = transform_point(new_from_old, t.center);
    t.velocity = rotate(new_from_old, t.velocity);
  }
}

bool Tracker::process(const std::vector<Camera>& cameras, const std::vector<const uint8_t*>& images,
                      const std::vector<int>& strides, const std::vector<double>& camera_angles,
                      const RunNetwork& run, std::array<HandResult, 2>& out, std::string* error,
                      const FrameContext& context) {
  out = {};
  for (Track& t : tracks_) t.has_input = false;
  struct Job {
    int hand;
    std::vector<std::pair<int, Camera>> crops;
    NetworkInput in;
    Mat4 e0;
  };
  std::vector<Job> jobs;
  std::vector<uint8_t> crop(kCropPixels);
  for (int h = 0; h < 2; ++h) {
    Track& t = tracks_[h];
    if (!t.active) continue;
    Mat4 aim = t.pose.wrist;
    if (options_.velocity_lead > 0 && t.has_center && context.t_ns > t.center_t) {
      const double dt = std::min(double(context.t_ns - t.center_t) * 1e-9, 0.1);
      for (int i = 0; i < 3; ++i) aim[i * 4 + 3] += t.velocity[i] * dt * options_.velocity_lead;
    }
    auto crops = crop_cameras_for_pose(cameras, camera_angles, hand_, t.pose.joint_angles.data(), aim, h,
                                       options_.crop, context.has_up ? &context.up : nullptr);
    if (crops.empty()) {
      out[h].state = TrackState::Lost;
      t = Track{};
      continue;
    }
    Job job;
    job.hand = h;
    job.crops = std::move(crops);
    NetworkInput& in = job.in;
    in.views = int(job.crops.size());
    in.images.resize(size_t(in.views) * kCropPixels);
    std::vector<std::array<float, 16>> E(in.views), S(in.views);
    for (int v = 0; v < in.views; ++v) {
      const int c = job.crops[v].first;
      const Camera& cc = job.crops[v].second;
      warp(cameras[c], images[c], strides[c], cc, crop.data());
      for (int i = 0; i < kCropPixels; ++i) in.images[size_t(v) * kCropPixels + i] = float(crop[i]) / 255.0f;
      E[v] = to_float(crop_extrinsics(cc, 1.0));
      S[v] = view_scale(cc);
    }
    if (in.views == 1) {
      in.xf_view[0] = S[0];
      in.xf_canon = to_float(identity4());
    } else {
      const Mat4 s0_inv_e0 = mul(inverse(from_float(S[0])), from_float(E[0]));
      for (int v = 0; v < in.views; ++v)
        in.xf_view[v] = to_float(mul(mul(s0_inv_e0, inverse(from_float(E[v]))), from_float(S[v])));
      in.xf_canon = S[0];
    }
    job.e0 = from_float(E[0]);
    if (t.has_memory) {
      in.mem_in = t.memory;
      in.xf_mem = to_float(mul(job.e0, inverse(t.previous_e0)));
    } else {
      in.mem_in.fill(0.0f);
      in.xf_mem = to_float(identity4());
    }
    for (int j = 0; j < kJoints; ++j)
      for (int k = 0; k < 3; ++k) {
        in.skel_axes[j * 3 + k] = float(hand_.joint_rotation_axes[j][k]);
        in.skel_rest[j * 3 + k] = float(hand_.joint_rest_positions[j][k]);
      }
    jobs.push_back(std::move(job));
  }
  const auto points = wrist_sample_points();
  const std::vector<Vec3> from(points.begin(), points.end());
  for (int views = 1; views <= 2; ++views) {
    std::vector<Job*> batch;
    std::vector<const NetworkInput*> inputs;
    for (auto& j : jobs)
      if (j.in.views == views) batch.push_back(&j), inputs.push_back(&j.in);
    if (batch.empty()) continue;
    std::vector<NetworkOutput> outputs;
    if (!run(views, inputs, outputs, error)) return false;
    if (outputs.size() != batch.size()) {
      if (error) *error = "the network returned a different number of hands";
      return false;
    }
    for (size_t b = 0; b < batch.size(); ++b) {
      Job& job = *batch[b];
      const NetworkOutput& o = outputs[b];
      Track& t = tracks_[job.hand];
      Pose pose;
      for (int j = 0; j < kFingerDofs; ++j) pose.joint_angles[j] = double(o.joint_angles[j]);
      std::vector<Vec3> to(kWristPoints);
      for (int i = 0; i < kWristPoints; ++i)
        to[i] = {double(o.wrist_pts[i * 3]), double(o.wrist_pts[i * 3 + 1]), double(o.wrist_pts[i * 3 + 2])};
      pose.wrist = mul(inverse(job.e0), procrustes(from, to));
      if (job.hand == 1)
        for (int r = 0; r < 4; ++r) pose.wrist[r * 4] = -pose.wrist[r * 4];
      HandResult& r = out[job.hand];
      r.state = TrackState::Tracked;
      r.fresh = t.fresh;
      r.pose = pose;
      r.sigmas = o.sigmas;
      for (const auto& c : job.crops) r.cameras.push_back(c.first), r.crops.push_back(c.second);
      const auto landmarks = landmarks_from_pose(hand_, pose.joint_angles.data(), pose.wrist, job.hand);
      Vec3 c{};
      for (const auto& l : landmarks)
        for (int i = 0; i < 3; ++i) c[i] += l[i] / kLandmarks;
      const double dt = double(context.t_ns - t.center_t) * 1e-9;
      if (t.has_center && dt > 0.005 && dt < 0.2) {
        Vec3 raw = {(c[0] - t.center[0]) / dt, (c[1] - t.center[1]) / dt, (c[2] - t.center[2]) / dt};
        const double speed = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]);
        if (speed > options_.max_speed)
          for (double& v : raw) v *= options_.max_speed / speed;
        for (int i = 0; i < 3; ++i) t.velocity[i] += (raw[i] - t.velocity[i]) * 0.6;
      } else {
        t.velocity = {0, 0, 0};
      }
      t.center = c;
      t.center_t = context.t_ns;
      t.has_center = true;
      t.pose = pose;
      t.memory = o.mem_out;
      t.previous_e0 = job.e0;
      t.has_memory = true;
      t.fresh = false;
      t.input = std::move(job.in);
      t.has_input = true;
    }
  }
  return true;
}

std::array<XrJoint, 26> xr_joints(const HandModel& hand, const Pose& pose, int hand_index) {
  Mat4 w = pose.wrist;
  if (hand_index == 1)
    for (int r = 0; r < 4; ++r) w[r * 4] = -w[r * 4];
  const double* a = pose.joint_angles.data();
  const auto frames = skinning_frames(hand, a, w);
  const auto lm = skin_landmarks(hand, a, w);
  const auto& rest = hand.joint_rest_positions;
  const auto& axes = hand.joint_rotation_axes;
  const auto sub = [](const Vec3& p, const Vec3& q) { return Vec3{p[0] - q[0], p[1] - q[1], p[2] - q[2]}; };
  const auto& lrest = hand.landmark_rest_positions;
  const auto rest_frame = [&](const Vec3& along, const Vec3* flex) {
    const Vec3 z = normalize({-along[0], -along[1], -along[2]});
    Vec3 dorsal = {0, 1, 0};
    if (flex) {
      const Vec3 palmar = cross(*flex, normalize(along));
      dorsal = {-palmar[0], -palmar[1], -palmar[2]};
    }
    const double d = dorsal[0] * z[0] + dorsal[1] * z[1] + dorsal[2] * z[2];
    const Vec3 y = normalize({dorsal[0] - d * z[0], dorsal[1] - d * z[1], dorsal[2] - d * z[2]});
    return std::array<Vec3, 2>{y, z};
  };
  const auto orient = [&](const Mat4& bone, const std::array<Vec3, 2>& yz) {
    const Vec3 y = normalize(rotate(bone, yz[0])), z = normalize(rotate(bone, yz[1]));
    const Vec3 x = normalize(cross(y, z));
    return quaternion(x, cross(z, x), z);
  };
  std::array<XrJoint, 26> j{};
  const Vec3 wrist_rest = lrest[kWristLandmark];
  const Vec3 middle_mcp_rest = lrest[finger_frame(2, 0)];
  const auto palm_frame = rest_frame(sub(middle_mcp_rest, wrist_rest), nullptr);
  j[0] = {lm[kPalm], orient(w, palm_frame)};
  j[1] = {lm[kWristLandmark], orient(w, palm_frame)};
  j[2] = {transform_point(w, rest[0]), orient(frames[2], rest_frame(sub(rest[2], rest[0]), &axes[0]))};
  j[3] = {lm[kThumbIntermediate], orient(frames[3], rest_frame(sub(rest[3], rest[2]), &axes[2]))};
  const auto thumb_distal = rest_frame(sub(lrest[kThumbTip], rest[3]), &axes[3]);
  j[4] = {lm[kThumbDistal], orient(frames[4], thumb_distal)};
  j[5] = {lm[kThumbTip], orient(frames[4], thumb_distal)};
  for (int d = 1; d <= 4; ++d) {
    const int k = 1 + 5 * d;
    const Vec3 mcp = lrest[finger_frame(d, 0)], pip = lrest[finger_frame(d, 1)], dip = lrest[finger_frame(d, 2)];
    const Vec3 base = {wrist_rest[0] + 0.3 * (mcp[0] - wrist_rest[0]), wrist_rest[1] + 0.3 * (mcp[1] - wrist_rest[1]),
                       wrist_rest[2] + 0.3 * (mcp[2] - wrist_rest[2])};
    j[k] = {transform_point(w, base), orient(w, rest_frame(sub(mcp, base), nullptr))};
    j[k + 1] = {lm[finger_frame(d, 0)], orient(frames[2 + d * 3], rest_frame(sub(pip, mcp), &axes[4 * d + 1]))};
    j[k + 2] = {lm[finger_frame(d, 1)], orient(frames[3 + d * 3], rest_frame(sub(dip, pip), &axes[4 * d + 2]))};
    const auto distal = rest_frame(sub(lrest[finger_tip(d)], dip), &axes[4 * d + 3]);
    j[k + 3] = {lm[finger_frame(d, 2)], orient(frames[4 + d * 3], distal)};
    j[k + 4] = {lm[finger_tip(d)], orient(frames[4 + d * 3], distal)};
  }
  return j;
}

}
