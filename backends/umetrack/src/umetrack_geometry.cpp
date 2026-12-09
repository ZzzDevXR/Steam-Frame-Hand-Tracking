// SPDX-FileCopyrightText: Meta Platforms, Inc. and affiliates
// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include "umetrack_geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace fht::umetrack {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec3 normalized(const Vec3& v, double eps = 5.43e-20) {
  const double d = std::max(eps, std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
  return {v[0] / d, v[1] / d, v[2] / d};
}

Mat3 identity3() { return {1, 0, 0, 0, 1, 0, 0, 0, 1}; }

void set_rotation(Mat4& m, const Mat3& r) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) m[i * 4 + j] = r[i * 3 + j];
}

Mat3 from_two_vectors(const Vec3& a_orig, const Vec3& b_orig) {
  const Vec3 a = normalized(a_orig), b = normalized(b_orig);
  const Vec3 v = cross(a, b);
  const double s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  const double c = dot(a, b);
  const Mat3 V = {0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0};
  const Mat3 VV = mul(V, V);
  const double denominator = std::max(s * s, 1e-15);
  Mat3 r = identity3();
  for (int i = 0; i < 9; ++i) r[i] = (r[i] + V[i]) + (VV[i] * (1 - c)) / denominator;
  return r;
}

Mat3 rotation_z(double degrees) {
  const double half = degrees * (kPi / 180.0) / 2.0;
  const double z = std::sin(half), w = std::cos(half);
  const double m00 = -(z * z) + w * w;
  return {m00, 2 * (0 - z * w), 0, 2 * (0 + z * w), m00, 0, 0, 0, z * z + w * w};
}

Mat4 look_at(const Mat4& orig_world_to_eye, const Vec3& center, double camera_angle_deg) {
  const Vec3 center_local = transform_point(orig_world_to_eye, center);
  const double n = std::sqrt(dot(center_local, center_local));
  const Vec3 z_dir = {center_local[0] / n, center_local[1] / n, center_local[2] / n};
  const Mat3 delta = from_two_vectors({0, 0, 1}, z_dir);
  const Mat4 orig_eye_to_world = inverse(orig_world_to_eye);
  Mat4 eye_to_world = orig_eye_to_world;
  set_rotation(eye_to_world, mul(mul(rotation_of(orig_eye_to_world), delta), rotation_z(camera_angle_deg)));
  return inverse(eye_to_world);
}

Mat4 joint_local(const Vec3& axis, const Vec3& rest, double angle) {
  const Mat3 r = so3_exp({axis[0] * angle, axis[1] * angle, axis[2] * angle});
  Mat4 m = identity4();
  set_rotation(m, r);
  for (int i = 0; i < 3; ++i)
    m[i * 4 + 3] = rest[i] - (r[i * 3] * rest[0] + r[i * 3 + 1] * rest[1] + r[i * 3 + 2] * rest[2]);
  return m;
}

void jacobi4(double a[4][4], double d[4], double v[4][4]) {
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) v[i][j] = i == j ? 1.0 : 0.0;
  for (int sweep = 0; sweep < 64; ++sweep) {
    double off = 0;
    for (int p = 0; p < 4; ++p)
      for (int q = p + 1; q < 4; ++q) off += a[p][q] * a[p][q];
    if (off < 1e-30) break;
    for (int p = 0; p < 4; ++p)
      for (int q = p + 1; q < 4; ++q) {
        if (std::fabs(a[p][q]) < 1e-300) continue;
        const double theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        const double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 4; ++k) {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 4; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 4; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  for (int i = 0; i < 4; ++i) d[i] = a[i][i];
}

}

Mat4 identity4() { return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }

Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 c{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
      c[i * 4 + j] = s;
    }
  return c;
}

Mat3 mul(const Mat3& a, const Mat3& b) {
  Mat3 c{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += a[i * 3 + k] * b[k * 3 + j];
      c[i * 3 + j] = s;
    }
  return c;
}

Mat4 inverse(const Mat4& in) {
  double a[4][8];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? in[i * 4 + j] : (j - 4 == i ? 1.0 : 0.0);
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    for (int r = col + 1; r < 4; ++r)
      if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
    if (a[pivot][col] == 0.0) {
      Mat4 nan;
      nan.fill(std::numeric_limits<double>::quiet_NaN());
      return nan;
    }
    if (pivot != col)
      for (int j = 0; j < 8; ++j) std::swap(a[pivot][j], a[col][j]);
    const double d = a[col][col];
    for (int j = 0; j < 8; ++j) a[col][j] /= d;
    for (int r = 0; r < 4; ++r) {
      if (r == col || a[r][col] == 0.0) continue;
      const double f = a[r][col];
      for (int j = 0; j < 8; ++j) a[r][j] -= f * a[col][j];
    }
  }
  Mat4 out{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out[i * 4 + j] = a[i][j + 4];
  return out;
}

Vec3 transform_point(const Mat4& m, const Vec3& p) {
  return {m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
          m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]};
}

Mat3 rotation_of(const Mat4& m) { return {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]}; }

Vec3 Camera::world_to_eye(const Vec3& p) const {
  const Mat4& m = camera_to_world;
  const Vec3 d = {p[0] - m[3], p[1] - m[7], p[2] - m[11]};
  return {d[0] * m[0] + d[1] * m[4] + d[2] * m[8], d[0] * m[1] + d[1] * m[5] + d[2] * m[9],
          d[0] * m[2] + d[1] * m[6] + d[2] * m[10]};
}

Vec3 Camera::eye_to_world(const Vec3& v) const { return transform_point(camera_to_world, v); }

std::array<double, 2> Camera::eye_to_window(const Vec3& v) const {
  double px, py;
  if (model == Model::Pinhole) {
    px = v[0] / v[2];
    py = v[1] / v[2];
  } else {
    const double r = std::sqrt(v[0] * v[0] + v[1] * v[1]);
    const double s = std::atan2(r, v[2]) / std::max(r, std::ldexp(1.0, -128));
    const double ax = v[0] * s, ay = v[1] * s;
    double r2 = ax * ax + ay * ay;
    r2 = std::min(std::max(r2, -kPi * kPi), kPi * kPi);
    const double r4 = r2 * r2, r6 = r2 * r4, r8 = r4 * r4, r10 = r4 * r6, r12 = r6 * r6;
    const double radial = 1 + k[0] * r2 + k[1] * r4 + k[2] * r6 + k[3] * r8 + k[4] * r10 + k[5] * r12;
    const double x = ax * radial, y = ay * radial;
    const double x2 = x * x, y2 = y * y, xy = x * y, rr = x2 + y2;
    px = x + (2 * p2 * xy + p1 * (rr + 2 * x2));
    py = y + (2 * p1 * xy + p2 * (rr + 2 * y2));
  }
  return {px * fx + cx, py * fy + cy};
}

Vec3 Camera::window_to_eye(double x, double y) const {
  return normalized({(x - cx) / fx, (y - cy) / fy, 1.0});
}

HandModel HandModel::scaled(double factor) const {
  HandModel h = *this;
  for (auto& p : h.joint_rest_positions)
    for (double& c : p) c *= factor;
  for (auto& p : h.landmark_rest_positions)
    for (double& c : p) c *= factor;
  return h;
}

Mat3 so3_exp(const Vec3& w) {
  const double nrms = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  const double angle = std::sqrt(std::max(nrms, 1e-4));
  const double inv = 1.0 / angle;
  const double fac1 = inv * std::sin(angle);
  const double fac2 = inv * inv * (1.0 - std::cos(angle));
  const Mat3 K = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
  const Mat3 KK = mul(K, K);
  Mat3 r = identity3();
  for (int i = 0; i < 9; ++i) r[i] = fac1 * K[i] + fac2 * KK[i] + r[i];
  return r;
}

std::array<Mat4, kFrames> skinning_frames(const HandModel& hand, const double* joint_angles, const Mat4& wrist) {
  std::array<Mat4, kFrames> frames;
  frames[0] = wrist;
  frames[1] = wrist;
  for (int digit = 0; digit < 5; ++digit) {
    Mat4 m = wrist;
    for (int j = 0; j < 4; ++j) {
      const int joint = digit * 4 + j;
      m = mul(m, joint_local(hand.joint_rotation_axes[joint], hand.joint_rest_positions[joint], joint_angles[joint]));
      if (j >= 1) frames[2 + digit * 3 + (j - 1)] = m;
    }
  }
  return frames;
}

std::array<Vec3, kLandmarks> skin_landmarks(const HandModel& hand, const double* joint_angles, const Mat4& wrist) {
  const auto frames = skinning_frames(hand, joint_angles, wrist);
  std::array<Vec3, kLandmarks> out{};
  for (int l = 0; l < kLandmarks; ++l) {
    double weights[kFrames] = {};
    for (int k = 0; k < 3; ++k)
      if (hand.landmark_bone_weights[l][k] != 0) weights[hand.landmark_bone_indices[l][k]] = hand.landmark_bone_weights[l][k];
    Vec3 sum = {0, 0, 0};
    const Vec3& p = hand.landmark_rest_positions[l];
    for (int f = 0; f < kFrames; ++f) {
      if (weights[f] == 0) continue;
      const Mat4& m = frames[f];
      const double w = weights[f];
      for (int i = 0; i < 3; ++i)
        sum[i] += m[i * 4] * (p[0] * w) + m[i * 4 + 1] * (p[1] * w) + m[i * 4 + 2] * (p[2] * w) + m[i * 4 + 3] * w;
    }
    out[l] = sum;
  }
  return out;
}

std::array<Vec3, kLandmarks> landmarks_from_pose(const HandModel& hand, const double* joint_angles, const Mat4& wrist,
                                                 int hand_index) {
  Mat4 xf = wrist;
  if (hand_index == 1)
    for (int r = 0; r < 4; ++r) xf[r * 4] = -xf[r * 4];
  return skin_landmarks(hand, joint_angles, xf);
}

std::array<double, kJoints> neutral_joint_angles(const HandModel& hand) {
  std::array<double, kJoints> out{};
  for (int j = 0; j < kJoints; ++j) out[j] = hand.joint_limits[j][0] * 0.5 + hand.joint_limits[j][1] * (1 - 0.5);
  return out;
}

std::vector<Vec3> crop_points(const HandModel& hand, const double* joint_angles, const Mat4& wrist, int hand_index,
                              int num_points) {
  std::vector<Vec3> points;
  const auto add = [&](const double* angles) {
    for (const auto& p : landmarks_from_pose(hand, angles, wrist, hand_index)) points.push_back(p);
  };
  add(joint_angles);
  if (num_points > 21) add(neutral_joint_angles(hand).data());
  if (num_points > 42) {
    const std::array<double, kJoints> open{};
    add(open.data());
  }
  return points;
}

namespace {
Vec3 crop_center(const std::vector<Vec3>& points) {
  Vec3 lo = points[0], hi = points[0];
  for (const auto& p : points)
    for (int i = 0; i < 3; ++i) lo[i] = std::min(lo[i], p[i]), hi[i] = std::max(hi[i], p[i]);
  Vec3 center;
  for (int i = 0; i < 3; ++i) center[i] = double((float(lo[i]) + float(hi[i])) / 2.0f);
  return center;
}

}

int visible_landmarks(const Camera& camera, const std::array<Vec3, kLandmarks>& landmarks) {
  int n = 0;
  for (const auto& p : landmarks) {
    const Vec3 e = camera.world_to_eye(p);
    const auto w = camera.eye_to_window(e);
    bool seen = w[0] >= 0 && w[0] <= camera.width - 1 && w[1] >= 0 && w[1] <= camera.height - 1 && e[2] > 0;
    if (seen && camera.circle_r > 0) {
      const double dx = w[0] - camera.circle_x, dy = w[1] - camera.circle_y;
      seen = dx * dx + dy * dy <= camera.circle_r * camera.circle_r;
    }
    n += seen;
  }
  return n;
}

bool crop_camera(const Camera& source, const std::vector<Vec3>& points, int width, int height, bool mirror,
                 double camera_angle_deg, double focal_multiplier, Camera& out) {
  if (points.empty()) return false;
  const Mat4 orig_world_to_eye = inverse(source.camera_to_world);
  Mat4 world_to_eye = look_at(orig_world_to_eye, crop_center(points), camera_angle_deg);
  if (mirror) {
    Mat4 m = identity4();
    m[0] = -1;
    world_to_eye = mul(m, world_to_eye);
  }
  double max_ndc = 0;
  bool behind = false;
  for (const auto& p : points) {
    const Vec3 e = transform_point(world_to_eye, p);
    behind = behind || e[2] < 0.0001;
    max_ndc = std::max({max_ndc, std::fabs(e[0] / e[2]), std::fabs(e[1] / e[2])});
  }
  const double cx = (width - 1) / 2.0, cy = (height - 1) / 2.0;
  const double fx = cx / max_ndc, fy = cy / max_ndc;
  if (behind || !(fx >= 5) || !(fy >= 5)) return false;
  out = Camera{};
  out.model = Camera::Model::Pinhole;
  out.width = width;
  out.height = height;
  out.fx = focal_multiplier * fx;
  out.fy = focal_multiplier * fy;
  out.cx = cx;
  out.cy = cy;
  out.camera_to_world = inverse(world_to_eye);
  return true;
}

double up_roll_degrees(const Camera& source, const std::vector<Vec3>& points, const Vec3& up) {
  if (points.empty()) return 0.0;
  const Mat4 world_to_eye = look_at(inverse(source.camera_to_world), crop_center(points), 0.0);
  const Vec3 u = {world_to_eye[0] * up[0] + world_to_eye[1] * up[1] + world_to_eye[2] * up[2],
                  world_to_eye[4] * up[0] + world_to_eye[5] * up[1] + world_to_eye[6] * up[2], 0.0};
  if (u[0] == 0.0 && u[1] == 0.0) return 0.0;
  return std::atan2(u[0], -u[1]) * (180.0 / kPi);
}

std::vector<std::pair<int, Camera>> crop_cameras_for_pose(const std::vector<Camera>& cameras,
                                                          const std::vector<double>& camera_angles_deg,
                                                          const HandModel& hand, const double* joint_angles,
                                                          const Mat4& wrist, int hand_index,
                                                          const CropOptions& options, const Vec3* up) {
  std::vector<std::pair<int, Camera>> out;
  const auto points = crop_points(hand, joint_angles, wrist, hand_index, options.num_points);
  const auto landmarks = landmarks_from_pose(hand, joint_angles, wrist, hand_index);
  std::vector<int> counts(cameras.size()), ranked;
  for (size_t i = 0; i < cameras.size(); ++i) {
    counts[i] = visible_landmarks(cameras[i], landmarks);
    if (counts[i] >= options.min_visible) ranked.push_back(int(i));
  }
  std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return counts[a] > counts[b]; });
  if (options.sort_by_camera_index) std::sort(ranked.begin(), ranked.end());
  for (int i : ranked) {
    Camera crop;
    double angle = size_t(i) < camera_angles_deg.size() ? camera_angles_deg[i] : 0.0;
    if (up) angle += up_roll_degrees(cameras[i], points, *up);
    if (!crop_camera(cameras[i], points, options.width, options.height, options.mirror_right_hand && hand_index == 1,
                     angle, options.focal_multiplier, crop))
      continue;
    out.emplace_back(i, crop);
    if (int(out.size()) == options.max_views) break;
  }
  return out;
}

void warp(const Camera& source, const uint8_t* image, int stride, const Camera& crop, uint8_t* out) {
  const int W = source.width, H = source.height;
  for (int y = 0; y < crop.height; ++y)
    for (int x = 0; x < crop.width; ++x) {
      const Vec3 world = crop.eye_to_world(crop.window_to_eye(x, y));
      const Vec3 eye = source.world_to_eye(world);
      float mx = -1.0f, my = -1.0f;
      if (!(eye[2] < 0)) {
        const auto w = source.eye_to_window(eye);
        mx = static_cast<float>(w[0]);
        my = static_cast<float>(w[1]);
      }
      const int X = static_cast<int>(std::lrintf(mx * 32.0f)), Y = static_cast<int>(std::lrintf(my * 32.0f));
      const int sx = X >> 5, sy = Y >> 5, fx = X & 31, fy = Y & 31;
      const int w00 = (32 - fy) * (32 - fx) * 32, w01 = (32 - fy) * fx * 32;
      const int w10 = fy * (32 - fx) * 32, w11 = fy * fx * 32;
      int value;
      if (unsigned(sx) < unsigned(std::max(W - 1, 0)) && unsigned(sy) < unsigned(std::max(H - 1, 0))) {
        const uint8_t* r0 = image + size_t(sy) * stride + sx;
        const uint8_t* r1 = r0 + stride;
        value = r0[0] * w00 + r0[1] * w01 + r1[0] * w10 + r1[1] * w11;
      } else if (sx >= W || sx + 1 < 0 || sy >= H || sy + 1 < 0) {
        value = 0;
      } else {
        const auto at = [&](int px, int py) -> int {
          return px >= 0 && py >= 0 && px < W && py < H ? image[size_t(py) * stride + px] : 0;
        };
        value = at(sx, sy) * w00 + at(sx + 1, sy) * w01 + at(sx, sy + 1) * w10 + at(sx + 1, sy + 1) * w11;
      }
      out[size_t(y) * crop.width + x] = static_cast<uint8_t>(std::min(255, std::max(0, (value + (1 << 14)) >> 15)));
    }
}

Mat3 crop_intrinsics(const Camera& crop) { return {crop.fx, 0, crop.cx, 0, crop.fy, crop.cy, 0, 0, 1}; }

Mat4 crop_extrinsics(const Camera& crop, double units_to_metres) {
  Mat4 m = inverse(crop.camera_to_world);
  m[3] *= units_to_metres;
  m[7] *= units_to_metres;
  m[11] *= units_to_metres;
  return m;
}

Mat4 procrustes(const std::vector<Vec3>& from, const std::vector<Vec3>& to) {
  const size_t n = std::min(from.size(), to.size());
  Vec3 mf = {0, 0, 0}, mt = {0, 0, 0};
  for (size_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) mf[k] += from[i][k], mt[k] += to[i][k];
  for (int k = 0; k < 3; ++k) mf[k] /= double(n), mt[k] /= double(n);
  double S[3][3] = {};
  for (size_t i = 0; i < n; ++i) {
    const Vec3 a = sub(from[i], mf), b = sub(to[i], mt);
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) S[r][c] += a[r] * b[c];
  }
  const double sxx = S[0][0], sxy = S[0][1], sxz = S[0][2], syx = S[1][0], syy = S[1][1], syz = S[1][2],
               szx = S[2][0], szy = S[2][1], szz = S[2][2];
  double N[4][4] = {{sxx + syy + szz, syz - szy, szx - sxz, sxy - syx},
                    {syz - szy, sxx - syy - szz, sxy + syx, szx + sxz},
                    {szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy},
                    {sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz}};
  double d[4], v[4][4];
  jacobi4(N, d, v);
  int best = 0;
  for (int i = 1; i < 4; ++i)
    if (d[i] > d[best]) best = i;
  double w = v[0][best], x = v[1][best], y = v[2][best], z = v[3][best];
  const double qn = std::sqrt(w * w + x * x + y * y + z * z);
  w /= qn, x /= qn, y /= qn, z /= qn;
  Mat4 m = identity4();
  set_rotation(m, {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                   2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                   2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)});
  for (int r = 0; r < 3; ++r) m[r * 4 + 3] = mt[r] - (m[r * 4] * mf[0] + m[r * 4 + 1] * mf[1] + m[r * 4 + 2] * mf[2]);
  return m;
}

std::array<Vec3, kWristPoints> wrist_sample_points() {
  const double raw[kWristPoints][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {-1, -1, 0}, {-1, 0, -1}, {0, -1, -1}};
  std::array<Vec3, kWristPoints> out{};
  for (int i = 0; i < kWristPoints; ++i) {
    const double n = std::sqrt(raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]);
    for (int k = 0; k < 3; ++k) out[i][k] = n == 0 ? raw[i][k] : double(float(raw[i][k] / n * 0.1));
  }
  return out;
}

}
