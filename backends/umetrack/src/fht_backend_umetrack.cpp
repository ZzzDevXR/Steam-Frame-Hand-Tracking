// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <new>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

#include "fht/fht_backend.h"
#include "json.h"
#include "onnx_network.h"
#include "umetrack_tracker.h"
#if FHT_UMETRACK_WITH_NCNN
#include "ncnn_backbone.h"
#endif

namespace {

using namespace fht::umetrack;
namespace json = fht::json;

constexpr int64_t kMaxGapNs = 250'000'000;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kBehindFaceM = 0.05;

constexpr int kSeedJoints[5] = {1, 7, 12, 17, 22};
constexpr int kSeedLandmarks[5] = {5, 8, 11, 14, 17};
constexpr int kJointLandmark[FHT_JOINTS] = {20, 5,  -1, 6,  7,  0,  -1, 8,  9,  10, 1,  -1, 11,
                                            12, 13, 2,  -1, 14, 15, 16, 3,  -1, 17, 18, 19, 4};
constexpr float kRadius[FHT_JOINTS] = {0.020f, 0.020f,
                                       0.016f, 0.012f,  0.010f,  0.008f,
                                       0.012f, 0.010f,  0.008f,  0.007f,  0.006f,
                                       0.012f, 0.010f,  0.008f,  0.007f,  0.006f,
                                       0.011f, 0.009f,  0.0075f, 0.0065f, 0.0055f,
                                       0.010f, 0.008f,  0.007f,  0.006f,  0.005f};

enum class Kind { Number, Whole };

struct ParamSpec {
  const char* name;
  double min, max, def;
  bool live;
  Kind kind;
};

const ParamSpec kParams[] = {
    {"threads", 1, 4, 4, false, Kind::Whole},
    {"precision", 0, 1, 1, false, Kind::Whole},
    {"backbone", 0, 1, 1, false, Kind::Whole},
    {"views_mask", 0, 15, 0, true, Kind::Whole},
    {"max_views", 1, 2, 2, true, Kind::Whole},
    {"min_visible", 1, 21, 19, true, Kind::Whole},
    {"crop_roll_mode", 0, 1, 1, true, Kind::Whole},
    {"crop_roll_degrees", -180, 180, 0, true, Kind::Number},
    {"velocity_lead", 0, 1.5, 1, true, Kind::Number},
    {"confident_sigma", 0.001, 0.1, 0.011, true, Kind::Number},
    {"unsure_sigma", 0.001, 0.1, 0.017, true, Kind::Number},
    {"unsure_frames", 1, 30, 3, true, Kind::Whole},
    {"max_unsure_frames", 1, 600, 30, true, Kind::Whole},
    {"max_wrist_distance_m", 0.2, 3, 0.8, true, Kind::Number},
    {"min_image_mean", 0, 255, 2, true, Kind::Number},
    {"hand_scale", 0, 1.5, 0, true, Kind::Number},
    {"size_samples", 1, 1000, 30, true, Kind::Whole},
};

const ParamSpec* find_param(const char* name) {
  for (const auto& p : kParams)
    if (std::strcmp(p.name, name) == 0) return &p;
  return nullptr;
}

int64_t now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

bool file_exists(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string folder_of(const std::string& path) {
  const auto slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

using Quat = std::array<double, 4>;

Mat4 pose_matrix(const fht_pose& p) {
  double x = p.q[0], y = p.q[1], z = p.q[2], w = p.q[3];
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  if (n > 0) x /= n, y /= n, z /= n, w /= n;
  return {1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),     double(p.p[0]),
          2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),     double(p.p[1]),
          2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y), double(p.p[2]),
          0,                       0,                       0,                       1};
}

Quat rotation_quat(const Mat4& m) {
  const double m00 = m[0], m01 = m[1], m02 = m[2], m10 = m[4], m11 = m[5], m12 = m[6], m20 = m[8], m21 = m[9],
               m22 = m[10];
  Quat q{};
  const double tr = m00 + m11 + m22;
  if (tr > 0) {
    const double s = std::sqrt(tr + 1.0) * 2;
    q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s};
  } else if (m00 > m11 && m00 > m22) {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m00 - m11 - m22)) * 2;
    q = {0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
  } else if (m11 > m22) {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m11 - m00 - m22)) * 2;
    q = {(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s};
  } else {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m22 - m00 - m11)) * 2;
    q = {(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s};
  }
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (double& c : q) c /= n;
  return q;
}

Quat quat_mul(const Quat& a, const Quat& b) {
  return {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
          a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

Vec3 rotate(const Mat4& m, const Vec3& v) {
  return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
          m[8] * v[0] + m[9] * v[1] + m[10] * v[2]};
}

double camera_up_roll_degrees(const fht_camera& c) {
  const double* T = c.head_from_camera;
  const double ux = T[4 * 1 + 0], uy = T[4 * 1 + 1];
  return std::atan2(ux, -uy) * (180.0 / kPi);
}

Camera camera_from_rig(const fht_camera& c) {
  Camera cam;
  cam.model = Camera::Model::Fisheye62;
  cam.width = int(c.width);
  cam.height = int(c.height);
  cam.fx = c.K[0], cam.fy = c.K[4], cam.cx = c.K[2], cam.cy = c.K[5];
  for (int i = 0; i < 4; ++i) cam.k[i] = c.kb4[i];
  if (c.image_circle[2] > 0) {
    cam.circle_x = double(c.image_circle[0]) * c.width;
    cam.circle_y = double(c.image_circle[1]) * c.height;
    cam.circle_r = double(c.image_circle[2]) * c.width;
  }
  return cam;
}

Mat4 head_from_camera(const fht_camera& c) {
  Mat4 m{};
  std::copy(c.head_from_camera, c.head_from_camera + 16, m.begin());
  return m;
}

bool load_hand_model(const std::string& path, HandModel& out, std::string* error) {
  json::Value h;
  if (!json::parse_file(path, h, error)) return false;
  const auto vec3 = [](const json::Value& v) { return Vec3{v[0].as_number(), v[1].as_number(), v[2].as_number()}; };
  if (h["joint_rotation_axes"].size() != kJoints || h["joint_rest_positions"].size() != kJoints ||
      h["joint_limits"].size() != kJoints || h["landmark_rest_positions"].size() != kLandmarks ||
      h["landmark_rest_bone_weights"].size() != kLandmarks || h["landmark_rest_bone_indices"].size() != kLandmarks) {
    if (error) *error = path + ": not a UmeTrack hand model (22 joints, 21 landmarks)";
    return false;
  }
  HandModel m;
  for (int j = 0; j < kJoints; ++j) {
    m.joint_rotation_axes[j] = vec3(h["joint_rotation_axes"][j]);
    m.joint_rest_positions[j] = vec3(h["joint_rest_positions"][j]);
    m.joint_limits[j] = {h["joint_limits"][j][0].as_number(), h["joint_limits"][j][1].as_number()};
  }
  for (int l = 0; l < kLandmarks; ++l) {
    m.landmark_rest_positions[l] = vec3(h["landmark_rest_positions"][l]);
    for (int k = 0; k < 3; ++k) {
      m.landmark_bone_weights[l][k] = h["landmark_rest_bone_weights"][l][k].as_number();
      const int64_t bone = h["landmark_rest_bone_indices"][l][k].as_int(-1);
      if (bone < 0 || bone >= kFrames) {
        if (error) *error = path + ": a landmark bone index is out of range";
        return false;
      }
      m.landmark_bone_indices[l][k] = int(bone);
    }
  }
  const std::string units = h["units"].string_or("mm");
  const double to_m = units == "mm" ? 0.001 : units == "m" ? 1.0 : 0.0;
  const double scale = h["hand_scale"].as_number(1.0);
  if (to_m == 0 || !(scale > 0.3 && scale < 3)) {
    if (error) *error = path + ": unknown units \"" + units + "\" or a bad hand_scale";
    return false;
  }
  out = m.scaled(to_m * scale);
  return true;
}

struct HandState {
  int doubt = 0;
  float sigma = 0;
  uint32_t views = 0;
};

struct UmeTrack {
  fht_rig rig{};
  std::string error, model_id;
  void (*log)(void*, int, const char*) = nullptr;
  void* log_user = nullptr;
  std::string graphs[2][3], heads[2][3];
  std::string backbone_file, weights_fp32;
  bool ncnn_ok[2] = {false, false};
  HandModel generic;

  int threads = 4, precision = 1, backbone = 1, roll_mode = 1, size_samples = 30, unsure_frames = 3,
      max_unsure_frames = 30;
  uint32_t views_mask = 0;
  double roll_degrees = 0, confident_sigma = 0.011, unsure_sigma = 0.017, max_wrist_distance = 0.8;
  double min_image_mean = 2, fixed_scale = 0;
  TrackerOptions options;

  std::unique_ptr<OnnxNetwork> net;
  bool reopen = false;
  std::unique_ptr<Tracker> tracker;
  std::vector<int> views;
  std::vector<Camera> cameras;
  std::vector<Mat4> head_from_cameras;
  std::vector<double> fixed_rolls;
  HandState hands[FHT_HANDS];

  bool have_last = false, head_known = false, head_was_valid = false;
  int64_t last_t = 0;
  Mat4 last_world_from_head = identity4();

  double scale = 1.0;
  bool scale_final = false;
  std::vector<float> scale_samples;

  uint64_t sets = 0, dark_sets = 0, tracked_sets = 0, starts = 0, time_jumps = 0, hand_steps[3] = {};
  uint64_t lost_out_of_view = 0, lost_too_far = 0, lost_implausible = 0, lost_unsure = 0, lost_dark = 0,
           lost_time = 0, sizing_runs = 0;
  double ms_last = 0, ms_sum = 0, ms_max = 0, ms_network_sum = 0, ms_sizing_sum = 0;

  void say(int level, const std::string& message) const {
    if (log) log(log_user, level, message.c_str());
  }

  int32_t fail(int32_t code, std::string message) {
    error = std::move(message);
    return code;
  }

  bool pick_views(uint32_t mask, std::vector<int>& out) {
    out.clear();
    if (mask >> rig.num_cameras) {
      error = "views_mask names cameras the rig doesn't have";
      return false;
    }
    if (mask == 0) {
      for (uint32_t i = 0; i < rig.num_cameras; ++i)
        if (std::strcmp(rig.cameras[i].name, "slam_left") == 0 || std::strcmp(rig.cameras[i].name, "slam_right") == 0)
          out.push_back(int(i));
      if (out.size() != 2) {
        out.clear();
        for (uint32_t i = 0; i < rig.num_cameras; ++i) out.push_back(int(i));
      }
    } else {
      for (uint32_t i = 0; i < rig.num_cameras; ++i)
        if (mask & (1u << i)) out.push_back(int(i));
    }
    if (out.empty()) {
      error = "no cameras picked";
      return false;
    }
    return true;
  }

  void use_views(const std::vector<int>& picked) {
    views = picked;
    cameras.clear();
    head_from_cameras.clear();
    fixed_rolls.clear();
    for (int i : views) {
      cameras.push_back(camera_from_rig(rig.cameras[i]));
      head_from_cameras.push_back(head_from_camera(rig.cameras[i]));
      fixed_rolls.push_back(camera_up_roll_degrees(rig.cameras[i]));
    }
  }

  int32_t open_network() {
    std::string e;
    std::unique_ptr<OnnxNetwork> n;
#if FHT_UMETRACK_WITH_NCNN
    if (backbone == 1 && ncnn_ok[precision]) {
      auto b = open_ncnn_backbone(backbone_file, weights_fp32, precision == 1, threads, &e);
      const auto* h = heads[precision];
      if (b) n = OnnxNetwork::open(GraphFiles{h[0], h[1], h[2]}, 1, std::move(b), &e);
      if (!n) {
        say(FHT_LOG_WARN, "UmeTrack's ncnn backbone failed (" + e + "); running it on ONNX Runtime");
        ncnn_ok[precision] = false;
      }
    }
#endif
    if (!n) {
      backbone = 0;
      const auto* g = graphs[precision];
      n = OnnxNetwork::open(GraphFiles{g[0], g[1], g[2]}, threads, nullptr, &e);
    }
    if (!n) return fail(FHT_E_MODEL, e);
    net = std::move(n);
    reopen = false;
    say(FHT_LOG_INFO, std::string("UmeTrack network: ") + (precision ? "fp16" : "fp32") + ", backbone " +
                          net->backbone() + (backbone ? "" : ", " + std::to_string(threads) + " threads") +
                          (net->has_scale() ? ", with sizing" : ""));
    return FHT_OK;
  }

  void set_scale(double s) {
    scale = s;
    tracker->set_hand(generic.scaled(s));
  }

  bool stop(int h) {
    const bool was = tracker->tracking(h);
    tracker->stop(h);
    hands[h] = HandState{};
    return was;
  }

  bool start_from_seed(int h, const fht_seed& seed, const Mat4& world_from_head) {
    std::vector<Vec3> from, to;
    const HandModel& hand = tracker->hand();
    for (int k = 0; k < 5; ++k) {
      const float* p = seed.head_from_joint[kSeedJoints[k]].p;
      if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return false;
      to.push_back(transform_point(world_from_head, {double(p[0]), double(p[1]), double(p[2])}));
      Vec3 m = hand.landmark_rest_positions[kSeedLandmarks[k]];
      if (h == 1) m[0] = -m[0];
      from.push_back(m);
    }
    Pose pose;
    pose.joint_angles = neutral_joint_angles(hand);
    pose.wrist = procrustes(from, to);
    tracker->start(h, pose);
    hands[h] = HandState{};
    ++starts;
    return true;
  }

  double confidence(double sigma) const {
    if (!(unsure_sigma > confident_sigma)) return sigma <= confident_sigma ? 1.0 : 0.0;
    return std::clamp((unsure_sigma - sigma) / (unsure_sigma - confident_sigma), 0.0, 1.0);
  }

  void lose(fht_hand& o, int h, uint32_t reason, uint64_t& counter) {
    stop(h);
    o.state = FHT_HAND_LOST;
    o.reason = reason;
    ++counter;
  }

  int32_t set(const char* key, double value) {
    const ParamSpec* p = key ? find_param(key) : nullptr;
    if (!p) return fail(FHT_E_UNSUPPORTED, std::string("unknown parameter ") + (key ? key : "(null)"));
    if (!std::isfinite(value)) return fail(FHT_E_ARG, std::string(key) + " must be finite");
    if (value < p->min || value > p->max)
      return fail(FHT_E_ARG, std::string(key) + " is outside " + std::to_string(p->min) + ".." + std::to_string(p->max));
    if (p->kind == Kind::Whole && value != std::floor(value))
      return fail(FHT_E_ARG, std::string(key) + " must be a whole number");
    const std::string k(key);
    if (k == "threads") {
      reopen |= int(value) != threads;
      threads = int(value);
    } else if (k == "precision") {
      if (graphs[int(value)][0].empty() || graphs[int(value)][1].empty())
        return fail(FHT_E_UNSUPPORTED, std::string("this model has no ") + (value != 0 ? "fp16" : "fp32") + " graphs");
      reopen |= int(value) != precision;
      precision = int(value);
      if (backbone == 1 && !ncnn_ok[precision]) backbone = 0;
    } else if (k == "backbone") {
      if (value == 1 && !ncnn_ok[precision])
        return fail(FHT_E_UNSUPPORTED, "no ncnn backbone: this build or this model lacks it "
                                       "(umetrack_backbone.json and the head graphs)");
      reopen |= int(value) != backbone;
      backbone = int(value);
    } else if (k == "views_mask") {
      std::vector<int> picked;
      if (!pick_views(uint32_t(value), picked)) return FHT_E_ARG;
      views_mask = uint32_t(value);
      use_views(picked);
    } else if (k == "max_views") {
      options.crop.max_views = int(value);
    } else if (k == "min_visible") {
      options.crop.min_visible = int(value);
    } else if (k == "crop_roll_mode") {
      roll_mode = int(value);
    } else if (k == "crop_roll_degrees") {
      roll_degrees = value;
    } else if (k == "velocity_lead") {
      options.velocity_lead = value;
    } else if (k == "confident_sigma") {
      confident_sigma = value;
    } else if (k == "unsure_sigma") {
      unsure_sigma = value;
    } else if (k == "unsure_frames") {
      unsure_frames = int(value);
    } else if (k == "max_unsure_frames") {
      max_unsure_frames = int(value);
    } else if (k == "max_wrist_distance_m") {
      max_wrist_distance = value;
    } else if (k == "min_image_mean") {
      min_image_mean = value;
    } else if (k == "hand_scale") {
      if (value != 0 && (value < 0.6 || value > 1.5)) return fail(FHT_E_ARG, "hand_scale must be 0 or 0.6..1.5");
      fixed_scale = value;
      scale_samples.clear();
      scale_final = value != 0;
      if (value != 0) set_scale(value);
    } else if (k == "size_samples") {
      size_samples = int(value);
    }
    if (tracker) tracker->set_options(options);
    return FHT_OK;
  }

  int32_t process(const fht_frame_in& in, fht_frame_out& out) {
    ++sets;
    const int64_t start = now_ns();
    std::vector<const uint8_t*> pixels(views.size());
    std::vector<int> strides(views.size());
    for (size_t v = 0; v < views.size(); ++v) {
      const fht_camera& c = rig.cameras[views[v]];
      const fht_image* found = nullptr;
      for (uint32_t i = 0; i < in.num_images; ++i)
        if (in.images[i].camera_id == c.camera_id) found = &in.images[i];
      if (!found || !found->gray8) return fail(FHT_E_ARG, std::string("no image for ") + c.name);
      if (found->width != c.width || found->height != c.height || found->stride < found->width)
        return fail(FHT_E_ARG, std::string(c.name) + ": image size or stride doesn't match the rig");
      pixels[v] = found->gray8;
      strides[v] = int(found->stride);
    }

    uint32_t lost_mask = 0;
    if (have_last && (in.t_ns <= last_t || in.t_ns - last_t > kMaxGapNs)) {
      for (int h = 0; h < FHT_HANDS; ++h)
        if (stop(h)) lost_mask |= 1u << h, ++lost_time;
      ++time_jumps;
    }
    have_last = true;
    last_t = in.t_ns;

    const Mat4 world_from_head = in.head_valid ? pose_matrix(in.world_from_head) : identity4();
    if (head_known && bool(in.head_valid) != head_was_valid)
      tracker->rebase(in.head_valid ? world_from_head : inverse(last_world_from_head));
    head_known = true;
    head_was_valid = in.head_valid != 0;
    if (in.head_valid) last_world_from_head = world_from_head;

    for (int h = 0; h < FHT_HANDS; ++h)
      if (in.paused_mask & (1u << h)) stop(h);

    int bright = 0;
    for (size_t v = 0; v < views.size(); ++v) {
      const fht_camera& c = rig.cameras[views[v]];
      uint64_t sum = 0, count = 0;
      for (uint32_t y = 0; y < c.height; y += 8) {
        const uint8_t* row = pixels[v] + size_t(y) * size_t(strides[v]);
        for (uint32_t x = 0; x < c.width; x += 8) sum += row[x], ++count;
      }
      if (double(sum) / double(count) >= min_image_mean) ++bright;
    }
    if (bright < std::min<int>(2, int(views.size()))) {
      ++dark_sets;
      for (int h = 0; h < FHT_HANDS; ++h) {
        fht_hand& o = out.hands[h];
        if (in.paused_mask & (1u << h)) {
          o.reason = FHT_REASON_PAUSED;
        } else if (stop(h) || (lost_mask & (1u << h))) {
          o.state = FHT_HAND_LOST;
          ++lost_dark;
        }
      }
      return FHT_OK;
    }

    if (in.seeds)
      for (int h = 0; h < FHT_HANDS; ++h)
        if (in.seeds[h].valid && !(in.paused_mask & (1u << h)) && start_from_seed(h, in.seeds[h], world_from_head))
          lost_mask &= ~(1u << h);

    if (!net || reopen) {
      const int32_t rc = open_network();
      if (rc != FHT_OK) return rc;
    }
    std::vector<Camera> world_cameras = cameras;
    std::vector<double> rolls(views.size(), roll_degrees);
    for (size_t v = 0; v < views.size(); ++v) {
      world_cameras[v].camera_to_world = mul(world_from_head, head_from_cameras[v]);
      if (roll_mode == 0) rolls[v] += fixed_rolls[v];
    }
    FrameContext context;
    context.t_ns = in.t_ns;
    if (roll_mode == 1) {
      context.has_up = true;
      context.up = rotate(world_from_head, {0, 1, 0});
    }
    std::array<HandResult, 2> results;
    std::string e;
    bool any = false;
    for (int h = 0; h < FHT_HANDS; ++h) any = any || tracker->tracking(h);
    double network_ms = 0;
    const RunNetwork run = [&](int v, const std::vector<const NetworkInput*>& inputs,
                               std::vector<NetworkOutput>& outputs, std::string* err) {
      const int64_t t0 = now_ns();
      const bool ok = net->run(v, inputs, outputs, err);
      network_ms += double(now_ns() - t0) * 1e-6;
      return ok;
    };
    if (any && !tracker->process(world_cameras, pixels, strides, rolls, run, results, &e, context))
      return fail(FHT_E_INTERNAL, e);

    const Mat4 head_from_world = inverse(world_from_head);
    const Quat q_head_from_world = rotation_quat(head_from_world);
    bool tracked_any = false;
    for (int h = 0; h < FHT_HANDS; ++h) {
      fht_hand& o = out.hands[h];
      const HandResult& r = results[h];
      if (in.paused_mask & (1u << h)) {
        o.reason = FHT_REASON_PAUSED;
        continue;
      }
      if (r.state == TrackState::Lost) {
        hands[h] = HandState{};
        o.state = FHT_HAND_LOST;
        o.reason = FHT_REASON_OUT_OF_VIEW;
        ++lost_out_of_view;
        continue;
      }
      if (r.state != TrackState::Tracked) {
        if (lost_mask & (1u << h)) o.state = FHT_HAND_LOST;
        continue;
      }
      bool finite = true;
      for (double a : r.pose.joint_angles) finite = finite && std::isfinite(a);
      for (double x : r.pose.wrist) finite = finite && std::isfinite(x);
      if (!finite) {
        lose(o, h, FHT_REASON_IMPLAUSIBLE, lost_implausible);
        continue;
      }
      const Vec3 wrist = transform_point(head_from_world, {r.pose.wrist[3], r.pose.wrist[7], r.pose.wrist[11]});
      if (std::sqrt(wrist[0] * wrist[0] + wrist[1] * wrist[1] + wrist[2] * wrist[2]) > max_wrist_distance) {
        lose(o, h, FHT_REASON_TOO_FAR, lost_too_far);
        continue;
      }
      if (wrist[2] > kBehindFaceM) {
        lose(o, h, FHT_REASON_IMPLAUSIBLE, lost_implausible);
        continue;
      }
      HandState& s = hands[h];
      double sigma = 0;
      for (float x : r.sigmas) sigma += x;
      sigma /= kLandmarks;
      s.sigma = float(sigma);
      s.doubt = sigma > unsure_sigma ? s.doubt + 1 : 0;
      if (s.doubt >= max_unsure_frames) {
        lose(o, h, FHT_REASON_LOW_CONFIDENCE, lost_unsure);
        continue;
      }
      tracked_any = true;
      ++hand_steps[std::min<size_t>(2, r.cameras.size())];
      const bool unsure = s.doubt >= unsure_frames;
      o.state = unsure ? FHT_HAND_UNSURE : FHT_HAND_TRACKED;
      o.reason = unsure ? FHT_REASON_LOW_CONFIDENCE : FHT_REASON_NONE;
      o.flags = r.fresh ? FHT_HAND_DISCONTINUITY : 0;
      s.views = 0;
      for (int c : r.cameras) s.views |= 1u << views[c];
      o.views_used_mask = s.views;
      o.hand_confidence = float(confidence(sigma));
      o.scale = float(scale);
      const auto joints = xr_joints(tracker->hand(), r.pose, h);
      for (int j = 0; j < FHT_JOINTS; ++j) {
        fht_joint& oj = o.joints[j];
        const Vec3 p = transform_point(head_from_world, joints[j].position);
        const Quat q = quat_mul(q_head_from_world, joints[j].orientation);
        for (int k = 0; k < 3; ++k) oj.head_from_joint.p[k] = float(p[k]);
        for (int k = 0; k < 4; ++k) oj.head_from_joint.q[k] = float(q[k]);
        oj.radius_m = float(kRadius[j] * scale);
        oj.confidence = float(confidence(r.sigmas[kJointLandmark[j] >= 0 ? kJointLandmark[j] : 5]));
      }
    }
    if (tracked_any) {
      ++tracked_sets;
      const int64_t sizing_start = now_ns();
      measure_size(results);
      const int64_t end = now_ns();
      const double ms = double(end - start) * 1e-6;
      ms_last = ms;
      ms_sum += ms;
      ms_max = std::max(ms_max, ms);
      ms_network_sum += network_ms;
      ms_sizing_sum += double(end - sizing_start) * 1e-6;
    }
    return FHT_OK;
  }

  void measure_size(const std::array<HandResult, 2>& results) {
    if (scale_final || fixed_scale != 0 || !net->has_scale()) return;
    std::vector<const NetworkInput*> batch;
    for (int h = 0; h < FHT_HANDS; ++h) {
      const NetworkInput* in = tracker->last_input(h);
      if (in && in->views == 2 && results[h].state == TrackState::Tracked && hands[h].sigma < confident_sigma &&
          hands[h].doubt == 0)
        batch.push_back(in);
    }
    if (batch.empty()) return;
    std::vector<float> estimates;
    std::string e;
    ++sizing_runs;
    if (!net->run_scale(batch, estimates, &e)) {
      say(FHT_LOG_WARN, "hand sizing failed (" + e + "); keeping the generic hand");
      scale_final = true;
      return;
    }
    for (float s : estimates)
      if (s > 0.6f && s < 1.5f) scale_samples.push_back(s);
    if (int(scale_samples.size()) < size_samples) return;
    std::vector<float> sorted = scale_samples;
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    set_scale(sorted[sorted.size() / 2]);
    scale_final = true;
    char buf[160];
    std::snprintf(buf, sizeof buf, "hand size measured: %.3f x the generic hand (median of %zu estimates)", scale,
                  scale_samples.size());
    say(FHT_LOG_INFO, buf);
  }
};

UmeTrack* self(fht_backend* b) { return reinterpret_cast<UmeTrack*>(b); }

int32_t copy_json(const std::string& text, char* out, size_t capacity) {
  if (!out || capacity < text.size() + 1) return FHT_E_ARG;
  std::memcpy(out, text.c_str(), text.size() + 1);
  return FHT_OK;
}

std::string number(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

const fht_backend_info kInfo = {
    sizeof(fht_backend_info),
    FHT_ABI_MAJOR,
    FHT_ABI_MINOR,
    "umetrack",
    "UmeTrack (Meta)",
    "1.0 (UmeTrack e263ec0)",
    "CC-BY-NC-4.0",
    FHT_CAP_NEEDS_SEED | FHT_CAP_JOINT_CONFIDENCE | FHT_CAP_HEAD_POSE | FHT_CAP_SCALE,
    1,
    FHT_MAX_CAMERAS,
    0,
};

const fht_backend_info* info() { return &kInfo; }

int32_t create(const fht_host* host, const fht_rig* rig, const char* manifest_path, fht_backend** out) {
  if (!out) return FHT_E_ARG;
  *out = nullptr;
  if (!host || host->struct_size < sizeof(fht_host) || !rig || rig->struct_size < sizeof(fht_rig) || !manifest_path)
    return FHT_E_ARG;
  UmeTrack* u = new (std::nothrow) UmeTrack();
  if (!u) return FHT_E_MEMORY;
  *out = reinterpret_cast<fht_backend*>(u);
  u->log = host->log;
  u->log_user = host->user;
  try {
    if (rig->num_cameras < 1 || rig->num_cameras > FHT_MAX_CAMERAS)
      return u->fail(FHT_E_ARG, "the rig needs 1 to 4 cameras");
    for (uint32_t i = 0; i < rig->num_cameras; ++i) {
      const fht_camera& c = rig->cameras[i];
      if (c.width < 16 || c.height < 16 || !(c.K[0] > 0) || !(c.K[4] > 0))
        return u->fail(FHT_E_ARG, std::string("rig camera ") + std::to_string(i) + " has no usable calibration");
    }
    u->rig = *rig;
    json::Value manifest;
    std::string e;
    if (!json::parse_file(manifest_path, manifest, &e)) return u->fail(FHT_E_MODEL, e);
    if (manifest["backend"].as_string() != "umetrack")
      return u->fail(FHT_E_MODEL, std::string(manifest_path) + " is not a UmeTrack model");
    u->model_id = manifest["id"].as_string();
    const std::string base = folder_of(manifest_path);
    std::string hand_model, weights[2];
    const char* precisions[2] = {"fp32", "fp16"};
    const char* kinds[3] = {"1view", "2view", "scale"};
    for (const auto& f : manifest["files"].items()) {
      const std::string& path = f["path"].as_string();
      const std::string full = !path.empty() && path[0] == '/' ? path : base + "/" + path;
      const std::string& role = f["role"].as_string();
      if (role == "hand_model") hand_model = full;
      if (role == "backbone") u->backbone_file = full;
      for (int p = 0; p < 2; ++p) {
        if (role == std::string("weights_") + precisions[p]) weights[p] = full;
        for (int k = 0; k < 3; ++k) {
          if (role == std::string(kinds[k]) + "_" + precisions[p]) u->graphs[p][k] = full;
          if (role == std::string(kinds[k]) + "_head_" + precisions[p]) u->heads[p][k] = full;
        }
      }
    }
    if (hand_model.empty()) return u->fail(FHT_E_MODEL, "the manifest has no hand_model file");
    const std::string want = manifest["runtime"]["default_precision"].string_or("fp16");
    u->precision = want == "fp32" ? 0 : 1;
    for (int p = 0; p < 2; ++p) {
      const bool complete = !u->graphs[p][0].empty() && !u->graphs[p][1].empty() && !weights[p].empty();
      if (!complete) {
        if (p == u->precision) u->precision = 1 - p;
        continue;
      }
      for (const std::string* f : {&u->graphs[p][0], &u->graphs[p][1], &weights[p]})
        if (!file_exists(*f)) return u->fail(FHT_E_MODEL, *f + " is missing");
      for (const std::string& g : {u->graphs[p][0], u->graphs[p][1]})
        if (folder_of(g) != folder_of(weights[p]))
          return u->fail(FHT_E_MODEL, g + ": its weights must be in the same folder (ONNX external data)");
      if (!u->graphs[p][2].empty() && !file_exists(u->graphs[p][2])) u->graphs[p][2].clear();
    }
    if (u->graphs[u->precision][0].empty() || u->graphs[u->precision][1].empty())
      return u->fail(FHT_E_MODEL, "the manifest lists no complete set of graphs and weights");
#if FHT_UMETRACK_WITH_NCNN
    u->weights_fp32 = weights[0];
    for (int p = 0; p < 2; ++p) {
      std::string* h = u->heads[p];
      if (!file_exists(h[2])) h[2].clear();
      u->ncnn_ok[p] = file_exists(u->backbone_file) && file_exists(u->weights_fp32) && file_exists(weights[p]) &&
                      file_exists(h[0]) && file_exists(h[1]) && folder_of(h[0]) == folder_of(weights[p]) &&
                      folder_of(h[1]) == folder_of(weights[p]) && (u->graphs[p][2].empty() || !h[2].empty());
    }
#endif
    u->backbone = u->ncnn_ok[u->precision] ? 1 : 0;
    if (!load_hand_model(hand_model, u->generic, &e)) return u->fail(FHT_E_MODEL, e);
    std::vector<int> picked;
    if (!u->pick_views(0, picked)) return FHT_E_ARG;
    u->use_views(picked);
    u->options.velocity_lead = find_param("velocity_lead")->def;
    u->tracker = std::make_unique<Tracker>(u->generic, u->options);
    const int32_t rc = u->open_network();
    if (rc != FHT_OK) return rc;
    std::string names;
    for (int i : u->views) names += std::string(names.empty() ? "" : ", ") + rig->cameras[i].name;
    u->say(FHT_LOG_INFO, "UmeTrack " + (u->model_id.empty() ? std::string("model") : u->model_id) + " from " + base +
                             ", cameras " + names);
    return FHT_OK;
  } catch (const std::bad_alloc&) {
    return u->fail(FHT_E_MEMORY, "out of memory");
  } catch (const std::exception& ex) {
    return u->fail(FHT_E_INTERNAL, ex.what());
  }
}

int32_t describe_params(fht_backend*, char* json_out, size_t capacity) {
  std::string s = "[";
  for (const auto& p : kParams) {
    if (s.size() > 1) s += ',';
    s += "{\"name\":\"" + std::string(p.name) + "\",\"min\":" + number(p.min) + ",\"max\":" + number(p.max) +
         ",\"default\":" + number(p.def) + ",\"live\":" + (p.live ? "true" : "false") + "}";
  }
  s += "]";
  return copy_json(s, json_out, capacity);
}

int32_t set_param(fht_backend* b, const char* key, double value) {
  if (!b) return FHT_E_ARG;
  try {
    return self(b)->set(key, value);
  } catch (const std::exception& ex) {
    return self(b)->fail(FHT_E_INTERNAL, ex.what());
  }
}

int32_t process(fht_backend* b, const fht_frame_in* in, fht_frame_out* out) {
  if (!b) return FHT_E_ARG;
  if (!in || !out || in->struct_size < sizeof(fht_frame_in) || out->struct_size < sizeof(fht_frame_out))
    return self(b)->fail(FHT_E_VERSION, "frame structs too small");
  if (in->num_images && !in->images) return self(b)->fail(FHT_E_ARG, "no images");
  try {
    out->t_ns = in->t_ns;
    return self(b)->process(*in, *out);
  } catch (const std::bad_alloc&) {
    return self(b)->fail(FHT_E_MEMORY, "out of memory");
  } catch (const std::exception& ex) {
    return self(b)->fail(FHT_E_INTERNAL, ex.what());
  }
}

int32_t reset(fht_backend* b, uint32_t hand_mask) {
  if (!b) return FHT_E_ARG;
  for (int h = 0; h < FHT_HANDS; ++h)
    if (hand_mask & (1u << h)) self(b)->stop(h);
  return FHT_OK;
}

int32_t stats_json(fht_backend* b, char* json_out, size_t capacity) {
  if (!b) return FHT_E_ARG;
  const UmeTrack& u = *self(b);
  std::string hands;
  for (int h = 0; h < FHT_HANDS; ++h) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s{\"tracking\":%s,\"sigma\":%.5f,\"doubt\":%d,\"views\":%u}", h ? "," : "",
                  u.tracker && u.tracker->tracking(h) ? "true" : "false", u.hands[h].sigma, u.hands[h].doubt,
                  u.hands[h].views);
    hands += buf;
  }
  char buf[1536];
  std::snprintf(buf, sizeof buf,
                "{\"sets\":%llu,\"dark_sets\":%llu,\"tracked_sets\":%llu,\"starts\":%llu,\"time_jumps\":%llu,"
                "\"hand_steps_1view\":%llu,\"hand_steps_2view\":%llu,\"lost\":{\"out_of_view\":%llu,\"too_far\":%llu,"
                "\"implausible\":%llu,\"unsure\":%llu,\"dark\":%llu,\"time_jump\":%llu},\"precision\":\"%s\","
                "\"backbone\":\"%s\",\"threads\":%d,\"scale\":%.4f,\"scale_final\":%s,\"scale_samples\":%zu,"
                "\"sizing_runs\":%llu,"
                "\"ms_last\":%.2f,\"ms_mean\":%.2f,\"ms_max\":%.2f,\"ms_network_mean\":%.2f,"
                "\"ms_sizing_total\":%.1f,\"hands\":[%s]}",
                (unsigned long long)u.sets, (unsigned long long)u.dark_sets, (unsigned long long)u.tracked_sets,
                (unsigned long long)u.starts, (unsigned long long)u.time_jumps, (unsigned long long)u.hand_steps[1],
                (unsigned long long)u.hand_steps[2], (unsigned long long)u.lost_out_of_view,
                (unsigned long long)u.lost_too_far, (unsigned long long)u.lost_implausible,
                (unsigned long long)u.lost_unsure, (unsigned long long)u.lost_dark, (unsigned long long)u.lost_time,
                u.precision ? "fp16" : "fp32", u.net ? u.net->backbone().c_str() : "", u.threads, u.scale,
                u.scale_final ? "true" : "false",
                u.scale_samples.size(), (unsigned long long)u.sizing_runs, u.ms_last,
                u.tracked_sets ? u.ms_sum / double(u.tracked_sets) : 0.0, u.ms_max,
                u.tracked_sets ? u.ms_network_sum / double(u.tracked_sets) : 0.0, u.ms_sizing_sum, hands.c_str());
  return copy_json(buf, json_out, capacity);
}

const char* last_error(const fht_backend* b) {
  return b ? reinterpret_cast<const UmeTrack*>(b)->error.c_str() : "no backend";
}

void destroy(fht_backend* b) { delete self(b); }

const fht_backend_api kApi = {sizeof(fht_backend_api), info,    create,     describe_params, set_param,
                              process,                 reset,   stats_json, last_error,      destroy};

}

extern "C" FHT_EXPORT const fht_backend_api* fht_backend_entry(uint32_t host_abi_major, uint32_t) {
  return host_abi_major == FHT_ABI_MAJOR ? &kApi : nullptr;
}
