// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

#include "fht/fht_backend.h"
#include "framehand_mercury.h"
#include "json.h"

namespace {

constexpr int64_t kMaxGapNs = 250'000'000;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kUnset = std::numeric_limits<double>::quiet_NaN();
constexpr int kKeypointJoint[21] = {1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25};
constexpr const char* kDetectorFile = "grayscale_detection_160x160.onnx";
constexpr const char* kKeypointFile = "grayscale_keypoint_jan18.onnx";

struct Stage {
  uint32_t state, reason;
};
constexpr Stage kStages[9] = {
    {FHT_HAND_NONE, FHT_REASON_NONE},
    {FHT_HAND_NONE, FHT_REASON_NONE},
    {FHT_HAND_NONE, FHT_REASON_NOT_A_HAND},
    {FHT_HAND_LOST, FHT_REASON_IMPLAUSIBLE},
    {FHT_HAND_NONE, FHT_REASON_TOO_FAR},
    {FHT_HAND_NONE, FHT_REASON_NONE},
    {FHT_HAND_LOST, FHT_REASON_OUT_OF_VIEW},
    {FHT_HAND_ACQUIRING, FHT_REASON_NONE},
    {FHT_HAND_NONE, FHT_REASON_TOO_CLOSE},
};

enum class Kind { Number, Whole, Bool, Angle };

struct ParamSpec {
  const char* name;
  double min, max, def;
  bool mercury;
  bool recreate;
  Kind kind;
};

const ParamSpec kParams[] = {
    {"min_image_mean", 0, 255, 2, false, false, Kind::Number},
    {"views_mask", 0, 15, 0, false, true, Kind::Whole},
    {"camera_orientation_degrees", 0, 270, 0, false, true, Kind::Angle},
    {"acquisition_rotation", 0, 1, 0, false, true, Kind::Bool},
    {"detector_crop", 0.2, 1.5, 0.7, false, true, Kind::Number},
    {"crop_roll_degrees", 0, 270, 0, false, true, Kind::Angle},
    {"min_detection_confidence", kUnset, kUnset, kUnset, true, false, Kind::Number},
    {"max_reprojection_error", kUnset, kUnset, kUnset, true, false, Kind::Number},
    {"opt_smooth_factor", kUnset, kUnset, kUnset, true, false, Kind::Number},
    {"max_hand_dist", kUnset, kUnset, kUnset, true, false, Kind::Number},
    {"after_detection_fac", kUnset, kUnset, kUnset, true, false, Kind::Number},
    {"dyn_radii_fac", kUnset, kUnset, kUnset, true, false, Kind::Number},
    {"always_run_detection_model", 0, 1, kUnset, true, false, Kind::Bool},
    {"optimize_hand_size", 0, 1, kUnset, true, false, Kind::Bool},
    {"enable_framerate_based_smoothing", 0, 1, kUnset, true, false, Kind::Bool},
    {"detection_model_in_both_views", 0, 1, kUnset, true, false, Kind::Bool},
    {"max_views_per_hand", 1, 4, kUnset, true, false, Kind::Whole},
    {"detector_views_per_frame", 1, 4, kUnset, true, false, Kind::Whole},
    {"max_view_angle_deg", 10, 180, kUnset, true, false, Kind::Number},
    {"view_fade_in_frames", 1, 60, kUnset, true, false, Kind::Whole},
    {"acquire_ray_gap_m", 0, 1, kUnset, true, false, Kind::Number},
    {"strict_view_angle_deg", 0, 180, kUnset, true, false, Kind::Number},
    {"fix_region_prediction", 0, 1, kUnset, true, false, Kind::Bool},
    {"nview_policy", 0, 1, kUnset, true, false, Kind::Bool},
    {"acquire_require_pair", 0, 1, kUnset, true, false, Kind::Bool},
    {"require_central_view", 0, 1, kUnset, true, false, Kind::Bool},
    {"overlap_per_view", 0, 1, kUnset, true, false, Kind::Bool},
    {"acquire_every_n_frames", 1, 30, kUnset, true, false, Kind::Whole},
    {"idle_acquire_every_n_frames", 1, 30, kUnset, true, false, Kind::Whole},
    {"recent_loss_frames", 0, 600, kUnset, true, false, Kind::Whole},
    {"min_hand_eye_dist", 0, 0.5, kUnset, true, false, Kind::Number},
    {"fp_suppress_ms", 0, 5000, kUnset, true, false, Kind::Number},
};

const ParamSpec* find_param(const char* name) {
  for (const auto& p : kParams)
    if (std::strcmp(p.name, name) == 0) return &p;
  return nullptr;
}

using M4 = std::vector<double>;

M4 mul4(const M4& a, const M4& b) {
  M4 c(16, 0.0);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) c[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
  return c;
}

bool inverse4(const M4& in, M4& out) {
  double a[4][8];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? in[i * 4 + j] : (j - 4 == i ? 1.0 : 0.0);
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    for (int r = col + 1; r < 4; ++r)
      if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
    if (std::fabs(a[pivot][col]) < 1e-12) return false;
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
  out.assign(16, 0.0);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out[i * 4 + j] = a[i][j + 4];
  return true;
}

void quat_to_mat(const double q[4], double R[9]) {
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  R[0] = 1 - 2 * (y * y + z * z), R[1] = 2 * (x * y - z * w), R[2] = 2 * (x * z + y * w);
  R[3] = 2 * (x * y + z * w), R[4] = 1 - 2 * (x * x + z * z), R[5] = 2 * (y * z - x * w);
  R[6] = 2 * (x * z - y * w), R[7] = 2 * (y * z + x * w), R[8] = 1 - 2 * (x * x + y * y);
}

void mat_to_quat(const double m[9], double q[4]) {
  const double tr = m[0] + m[4] + m[8];
  if (tr > 0) {
    const double s = std::sqrt(tr + 1.0) * 2;
    q[3] = 0.25 * s, q[0] = (m[7] - m[5]) / s, q[1] = (m[2] - m[6]) / s, q[2] = (m[3] - m[1]) / s;
  } else if (m[0] > m[4] && m[0] > m[8]) {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m[0] - m[4] - m[8])) * 2;
    q[3] = (m[7] - m[5]) / s, q[0] = 0.25 * s, q[1] = (m[1] + m[3]) / s, q[2] = (m[2] + m[6]) / s;
  } else if (m[4] > m[8]) {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m[4] - m[0] - m[8])) * 2;
    q[3] = (m[2] - m[6]) / s, q[0] = (m[1] + m[3]) / s, q[1] = 0.25 * s, q[2] = (m[5] + m[7]) / s;
  } else {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m[8] - m[0] - m[4])) * 2;
    q[3] = (m[3] - m[1]) / s, q[0] = (m[2] + m[6]) / s, q[1] = (m[5] + m[7]) / s, q[2] = 0.25 * s;
  }
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (int i = 0; i < 4; ++i) q[i] /= n;
}

M4 head_from_camera(const fht_camera& c) { return M4(c.head_from_camera, c.head_from_camera + 16); }

bool detector_rotations(const fht_rig& rig, const std::vector<int>& views, float* out, std::string* error) {
  const fht_camera *left = nullptr, *right = nullptr;
  for (uint32_t i = 0; i < rig.num_cameras; ++i) {
    if (std::strcmp(rig.cameras[i].name, "slam_left") == 0) left = &rig.cameras[i];
    if (std::strcmp(rig.cameras[i].name, "slam_right") == 0) right = &rig.cameras[i];
  }
  if (!left || !right) {
    *error = "acquisition_rotation needs slam_left and slam_right in the rig";
    return false;
  }
  const double* L = left->head_from_camera;
  const double* R = right->head_from_camera;
  double forward[3], d[3], side[3], up[3];
  for (int i = 0; i < 3; ++i) forward[i] = L[i * 4 + 2] + R[i * 4 + 2], d[i] = L[i * 4 + 3] - R[i * 4 + 3];
  auto normalize = [](double* v) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (int i = 0; i < 3; ++i) v[i] /= n;
  };
  normalize(forward);
  const double along = d[0] * forward[0] + d[1] * forward[1] + d[2] * forward[2];
  for (int i = 0; i < 3; ++i) side[i] = d[i] - along * forward[i];
  normalize(side);
  up[0] = forward[1] * side[2] - forward[2] * side[1];
  up[1] = forward[2] * side[0] - forward[0] * side[2];
  up[2] = forward[0] * side[1] - forward[1] * side[0];
  normalize(up);
  for (size_t v = 0; v < views.size(); ++v) {
    const double* T = rig.cameras[views[v]].head_from_camera;
    double u[2];
    for (int k = 0; k < 2; ++k) u[k] = T[0 * 4 + k] * up[0] + T[1 * 4 + k] * up[1] + T[2 * 4 + k] * up[2];
    double deg = std::fmod(std::atan2(u[1], u[0]) * (180.0 / kPi) + 90.0, 360.0);
    if (deg < 0) deg += 360.0;
    out[v] = float(deg);
  }
  return true;
}

bool file_exists(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string folder_of(const std::string& path) {
  const auto slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

std::string base_name(const std::string& path) {
  const auto slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

struct Mercury {
  fht_rig rig{};
  std::string models_dir, model_id, error;
  void (*log)(void*, int, const char*) = nullptr;
  void* log_user = nullptr;

  std::vector<std::pair<std::string, double>> mercury_params;
  double min_image_mean = 2, detector_crop = 0.7;
  uint32_t views_mask = 0;
  int orientation = 0, crop_roll = 0;
  bool acquisition_rotation = false;

  void* handle = nullptr;
  bool recreate = false;
  std::vector<int> views;
  bool have_last = false, discontinuity = true;
  int64_t last_t = 0;

  uint64_t sets = 0, dark_sets = 0, processed = 0, creations = 0, resets = 0;
  fhm_quality quality{};
  uint32_t view_masks[2] = {};

  ~Mercury() {
    if (handle) fhm_destroy(handle);
  }

  void say(int level, const std::string& message) const {
    if (log) log(log_user, level, message.c_str());
  }

  int32_t fail(int32_t code, std::string message) {
    error = std::move(message);
    return code;
  }

  bool pick_views(std::vector<int>& out) {
    out.clear();
    for (uint32_t i = 0; i < rig.num_cameras; ++i)
      if (views_mask == 0 || (views_mask & (1u << i))) out.push_back(int(i));
    if (out.empty() || out.size() > FHM_MAX_VIEWS) {
      error = "views_mask picks " + std::to_string(out.size()) + " of the rig's " + std::to_string(rig.num_cameras) +
              " cameras (1 to 4 needed)";
      return false;
    }
    if (views_mask >> rig.num_cameras) {
      error = "views_mask names cameras the rig doesn't have";
      return false;
    }
    return true;
  }

  void drop_handle() {
    if (handle) fhm_destroy(handle);
    handle = nullptr;
  }

  void reset_tracker() {
    if (handle) fhm_reset(handle);
    have_last = false;
    discontinuity = true;
    ++resets;
  }

  double param(const char* name, double fallback) const {
    for (const auto& [k, v] : mercury_params)
      if (k == name) return v;
    return fallback;
  }

  int32_t create_tracker() {
    std::vector<int> picked;
    if (!pick_views(picked)) return FHT_E_ARG;
    fhm_rig r{};
    r.num_views = int32_t(picked.size());
    const M4 head_from_first = head_from_camera(rig.cameras[picked[0]]);
    M4 first_from_head;
    if (!inverse4(head_from_first, first_from_head)) return fail(FHT_E_ARG, "the first view's pose isn't invertible");
    for (size_t v = 0; v < picked.size(); ++v) {
      const fht_camera& c = rig.cameras[picked[v]];
      fhm_camera& o = r.views[v];
      o.width = int32_t(c.width);
      o.height = int32_t(c.height);
      std::memcpy(o.K, c.K, sizeof o.K);
      std::memcpy(o.kb4, c.kb4, sizeof o.kb4);
      o.orientation_degrees = orientation;
      M4 view_from_head;
      if (!inverse4(head_from_camera(c), view_from_head))
        return fail(FHT_E_ARG, std::string(c.name) + ": pose isn't invertible");
      const M4 view_from_first = mul4(view_from_head, head_from_first);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) r.view_from_first_rotation[v][i * 3 + j] = view_from_first[i * 4 + j];
        r.view_from_first_translation_m[v][i] = view_from_first[i * 4 + 3];
      }
      if (c.image_circle[2] > 0) std::memcpy(r.boundary_circle[v], c.image_circle, sizeof c.image_circle);
    }
    void* h = fhm_create_n(&r, models_dir.c_str());
    if (!h) return fail(FHT_E_MODEL, std::string("Mercury: ") + fhm_last_error());
    auto refuse = [&](int32_t code, std::string message) {
      fhm_destroy(h);
      return fail(code, std::move(message));
    };
    for (const auto& [key, value] : mercury_params)
      if (fhm_set_parameter(h, key.c_str(), value)) return refuse(FHT_E_ARG, key + ": " + fhm_last_error());
    if (param("min_hand_eye_dist", 0) > 0) {
      const double eye[3] = {first_from_head[3], -first_from_head[7], -first_from_head[11]};
      const char* names[3] = {"eye_x_m", "eye_y_m", "eye_z_m"};
      for (int i = 0; i < 3; ++i)
        if (fhm_set_parameter(h, names[i], eye[i])) return refuse(FHT_E_ARG, std::string(names[i]) + ": " + fhm_last_error());
    }
    if (acquisition_rotation) {
      float angles[FHM_MAX_VIEWS], crops[FHM_MAX_VIEWS], twists[2 * FHM_MAX_VIEWS];
      std::string e;
      if (!detector_rotations(rig, picked, angles, &e)) return refuse(FHT_E_ARG, e);
      for (size_t v = 0; v < picked.size(); ++v) crops[v] = float(detector_crop);
      for (size_t i = 0; i < 2 * picked.size(); ++i) twists[i] = float(crop_roll * (kPi / 180.0));
      if (fhm_set_detector_transform_n(h, r.num_views, angles, crops, 1) ||
          fhm_set_crop_twists_n(h, r.num_views, twists))
        return refuse(FHT_E_ARG, std::string("rotated detector: ") + fhm_last_error());
    }
    drop_handle();
    handle = h;
    views = std::move(picked);
    recreate = false;
    discontinuity = true;
    ++creations;
    return FHT_OK;
  }

  int32_t set(const char* key, double value) {
    const ParamSpec* p = key ? find_param(key) : nullptr;
    if (!p) return fail(FHT_E_UNSUPPORTED, std::string("unknown parameter ") + (key ? key : "(null)"));
    if (!std::isfinite(value)) return fail(FHT_E_ARG, std::string(key) + " must be finite");
    if (!std::isnan(p->min) && (value < p->min || value > p->max))
      return fail(FHT_E_ARG, std::string(key) + " is outside " + std::to_string(p->min) + ".." + std::to_string(p->max));
    if ((p->kind == Kind::Whole || p->kind == Kind::Bool) && value != std::floor(value))
      return fail(FHT_E_ARG, std::string(key) + " must be a whole number");
    if (p->kind == Kind::Angle && value != 0 && value != 90 && value != 180 && value != 270)
      return fail(FHT_E_ARG, std::string(key) + " must be 0, 90, 180 or 270");
    if (p->mercury) {
      if (handle && fhm_set_parameter(handle, key, value)) return fail(FHT_E_ARG, std::string(key) + ": " + fhm_last_error());
      bool found = false;
      for (auto& kv : mercury_params)
        if (kv.first == key) kv.second = value, found = true;
      if (!found) mercury_params.emplace_back(key, value);
      return FHT_OK;
    }
    const std::string k(key);
    if (k == "min_image_mean") {
      min_image_mean = value;
      return FHT_OK;
    }
    if (k == "views_mask") {
      const uint32_t mask = uint32_t(value);
      const uint32_t before = views_mask;
      views_mask = mask;
      std::vector<int> check;
      if (!pick_views(check)) {
        views_mask = before;
        return FHT_E_ARG;
      }
      recreate |= mask != before;
    } else if (k == "camera_orientation_degrees") {
      recreate |= int(value) != orientation;
      orientation = int(value);
    } else if (k == "acquisition_rotation") {
      recreate |= (value != 0) != acquisition_rotation;
      acquisition_rotation = value != 0;
    } else if (k == "detector_crop") {
      recreate |= value != detector_crop;
      detector_crop = value;
    } else if (k == "crop_roll_degrees") {
      recreate |= int(value) != crop_roll;
      crop_roll = int(value);
    }
    return FHT_OK;
  }

  int32_t process(const fht_frame_in& in, fht_frame_out& out) {
    ++sets;
    std::vector<int> picked;
    if (!pick_views(picked)) return FHT_E_ARG;
    const uint8_t* pixels[FHM_MAX_VIEWS] = {};
    uint32_t strides[FHM_MAX_VIEWS] = {};
    for (size_t v = 0; v < picked.size(); ++v) {
      const fht_camera& c = rig.cameras[picked[v]];
      const fht_image* found = nullptr;
      for (uint32_t i = 0; i < in.num_images; ++i)
        if (in.images[i].camera_id == c.camera_id) found = &in.images[i];
      if (!found || !found->gray8) return fail(FHT_E_ARG, std::string("no image for ") + c.name);
      if (found->width != c.width || found->height != c.height || found->stride < found->width)
        return fail(FHT_E_ARG, std::string(c.name) + ": image size or stride doesn't match the rig");
      pixels[v] = found->gray8;
      strides[v] = found->stride;
    }
    if (handle && have_last && (in.t_ns <= last_t || in.t_ns - last_t > kMaxGapNs)) reset_tracker();
    have_last = true;
    last_t = in.t_ns;
    int bright = 0;
    for (size_t v = 0; v < picked.size(); ++v) {
      const fht_camera& c = rig.cameras[picked[v]];
      uint64_t sum = 0, count = 0;
      for (uint32_t y = 0; y < c.height; y += 8) {
        const uint8_t* row = pixels[v] + size_t(y) * strides[v];
        for (uint32_t x = 0; x < c.width; x += 8) sum += row[x], ++count;
      }
      if (double(sum) / double(count) >= min_image_mean) ++bright;
    }
    if (bright < std::min<int>(2, int(picked.size()))) {
      ++dark_sets;
      return FHT_OK;
    }
    if (!handle || recreate) {
      const int32_t rc = create_tracker();
      if (rc != FHT_OK) return rc;
    }
    fhm_result result{};
    if (fhm_process_n(handle, pixels, strides, in.t_ns, &result)) return fail(FHT_E_INTERNAL, fhm_last_error());
    if (fhm_get_quality(handle, &quality) || fhm_get_quality_view_masks(handle, view_masks))
      return fail(FHT_E_INTERNAL, "Mercury's quality query failed");
    ++processed;
    const M4 hf = head_from_camera(rig.cameras[views[0]]);
    for (int h = 0; h < FHT_HANDS; ++h) {
      const fhm_hand& native = result.hands[h];
      const fhm_hand_quality& q = quality.hands[h];
      fht_hand& o = out.hands[h];
      bool finite = true;
      for (const auto& j : native.joints)
        for (float x : j.position_m) finite = finite && std::isfinite(x);
      if (!native.active || !finite) {
        const int s = q.rejection_stage;
        const Stage st = s >= 0 && s < 9 ? kStages[s] : Stage{FHT_HAND_NONE, FHT_REASON_NONE};
        o.state = st.state;
        o.reason = st.reason;
        continue;
      }
      o.state = FHT_HAND_TRACKED;
      o.reason = FHT_REASON_NONE;
      o.flags = discontinuity ? FHT_HAND_DISCONTINUITY : 0;
      o.hand_confidence = q.hand_confidence;
      for (size_t v = 0; v < views.size(); ++v)
        if (view_masks[h] & (1u << v)) o.views_used_mask |= 1u << views[v];
      for (int j = 0; j < FHT_JOINTS; ++j) {
        const fhm_joint& nj = native.joints[j];
        const double p[3] = {nj.position_m[0], -double(nj.position_m[1]), -double(nj.position_m[2])};
        const double qx[4] = {nj.quaternion_xyzw[0], nj.quaternion_xyzw[1], nj.quaternion_xyzw[2], nj.quaternion_xyzw[3]};
        double Rj[9], Rh[9], qh[4];
        quat_to_mat(qx, Rj);
        for (int r = 1; r < 3; ++r)
          for (int c = 0; c < 3; ++c) Rj[r * 3 + c] = -Rj[r * 3 + c];
        fht_joint& oj = o.joints[j];
        for (int r = 0; r < 3; ++r) {
          oj.head_from_joint.p[r] = float(hf[r * 4] * p[0] + hf[r * 4 + 1] * p[1] + hf[r * 4 + 2] * p[2] + hf[r * 4 + 3]);
          for (int c = 0; c < 3; ++c) Rh[r * 3 + c] = hf[r * 4] * Rj[c] + hf[r * 4 + 1] * Rj[3 + c] + hf[r * 4 + 2] * Rj[6 + c];
        }
        mat_to_quat(Rh, qh);
        for (int k = 0; k < 4; ++k) oj.head_from_joint.q[k] = float(qh[k]);
        oj.radius_m = nj.radius_m;
        oj.confidence = -1;
      }
      for (int k = 0; k < 21; ++k) o.joints[kKeypointJoint[k]].confidence = q.joint_confidence[k];
    }
    discontinuity = false;
    return FHT_OK;
  }
};

Mercury* self(fht_backend* b) { return reinterpret_cast<Mercury*>(b); }

int32_t copy_json(const std::string& text, char* out, size_t capacity) {
  if (!out || capacity < text.size() + 1) return FHT_E_ARG;
  std::memcpy(out, text.c_str(), text.size() + 1);
  return FHT_OK;
}

std::string number_or_null(double v) {
  if (std::isnan(v)) return "null";
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

const fht_backend_info kInfo = {
    sizeof(fht_backend_info),
    FHT_ABI_MAJOR,
    FHT_ABI_MINOR,
    "mercury",
    "Mercury (Monado)",
    "1.0 (Monado ec188bb, N-view)",
    "MIT AND BSL-1.0",
    FHT_CAP_DETECT | FHT_CAP_JOINT_CONFIDENCE,
    1,
    FHM_MAX_VIEWS,
    0,
};

const fht_backend_info* info() { return &kInfo; }

int32_t create(const fht_host* host, const fht_rig* rig, const char* manifest_path, fht_backend** out) {
  if (!out) return FHT_E_ARG;
  *out = nullptr;
  if (!host || host->struct_size < sizeof(fht_host) || !rig || rig->struct_size < sizeof(fht_rig) || !manifest_path)
    return FHT_E_ARG;
  Mercury* m = new (std::nothrow) Mercury();
  if (!m) return FHT_E_MEMORY;
  *out = reinterpret_cast<fht_backend*>(m);
  m->log = host->log;
  m->log_user = host->user;
  try {
    if (rig->num_cameras < 1 || rig->num_cameras > FHT_MAX_CAMERAS)
      return m->fail(FHT_E_ARG, "the rig needs 1 to 4 cameras");
    m->rig = *rig;
    fht::json::Value manifest;
    std::string e;
    if (!fht::json::parse_file(manifest_path, manifest, &e)) return m->fail(FHT_E_MODEL, e);
    if (manifest["backend"].as_string() != "mercury")
      return m->fail(FHT_E_MODEL, std::string(manifest_path) + " is not a Mercury model");
    m->model_id = manifest["id"].as_string();
    const std::string base = folder_of(manifest_path);
    std::string detector, keypoints;
    for (const auto& f : manifest["files"].items()) {
      const std::string& path = f["path"].as_string();
      const std::string full = !path.empty() && path[0] == '/' ? path : base + "/" + path;
      if (f["role"].as_string() == "detector") detector = full;
      if (f["role"].as_string() == "keypoints") keypoints = full;
    }
    if (detector.empty() || keypoints.empty())
      return m->fail(FHT_E_MODEL, "the manifest needs a detector and a keypoints file");
    if (base_name(detector) != kDetectorFile || base_name(keypoints) != kKeypointFile ||
        folder_of(detector) != folder_of(keypoints))
      return m->fail(FHT_E_MODEL, std::string("Mercury needs ") + kDetectorFile + " and " + kKeypointFile +
                                      " side by side in one folder");
    for (const auto& f : {detector, keypoints})
      if (!file_exists(f)) return m->fail(FHT_E_MODEL, f + " is missing");
    m->models_dir = folder_of(keypoints);
    std::vector<int> check;
    if (!m->pick_views(check)) return FHT_E_ARG;
    m->say(FHT_LOG_INFO, "Mercury " + (m->model_id.empty() ? std::string("model") : m->model_id) + " from " +
                             m->models_dir + ", " + std::to_string(rig->num_cameras) + " cameras");
    return FHT_OK;
  } catch (const std::bad_alloc&) {
    return m->fail(FHT_E_MEMORY, "out of memory");
  } catch (const std::exception& ex) {
    return m->fail(FHT_E_INTERNAL, ex.what());
  }
}

int32_t describe_params(fht_backend*, char* json, size_t capacity) {
  std::string s = "[";
  for (const auto& p : kParams) {
    if (s.size() > 1) s += ',';
    s += "{\"name\":\"" + std::string(p.name) + "\",\"min\":" + number_or_null(p.min) +
         ",\"max\":" + number_or_null(p.max) + ",\"default\":" + number_or_null(p.def) +
         ",\"live\":" + (p.recreate ? "false" : "true") + "}";
  }
  s += "]";
  return copy_json(s, json, capacity);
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
    return self(b)->process(*in, *out);
  } catch (const std::bad_alloc&) {
    return self(b)->fail(FHT_E_MEMORY, "out of memory");
  } catch (const std::exception& ex) {
    return self(b)->fail(FHT_E_INTERNAL, ex.what());
  }
}

int32_t reset(fht_backend* b, uint32_t hand_mask) {
  if (!b) return FHT_E_ARG;
  if (hand_mask) self(b)->reset_tracker();
  return FHT_OK;
}

int32_t stats_json(fht_backend* b, char* json, size_t capacity) {
  if (!b) return FHT_E_ARG;
  const Mercury& m = *self(b);
  char buf[1024];
  std::snprintf(buf, sizeof buf,
                "{\"sets\":%llu,\"dark_sets\":%llu,\"processed\":%llu,\"creations\":%llu,\"resets\":%llu,"
                "\"views\":%zu,\"detector_ran\":%d,\"detections_suppressed\":%d,\"frame_index\":%llu,\"hands\":["
                "{\"rejection_stage\":%d,\"is_hand\":%.4f,\"reprojection_error\":%.5f,\"views_used\":%d},"
                "{\"rejection_stage\":%d,\"is_hand\":%.4f,\"reprojection_error\":%.5f,\"views_used\":%d}]}",
                (unsigned long long)m.sets, (unsigned long long)m.dark_sets, (unsigned long long)m.processed,
                (unsigned long long)m.creations, (unsigned long long)m.resets, m.views.size(), m.quality.detector_ran,
                m.quality.detections_suppressed, (unsigned long long)m.quality.frame_index,
                m.quality.hands[0].rejection_stage, m.quality.hands[0].is_hand, m.quality.hands[0].reprojection_error,
                m.quality.hands[0].views_used, m.quality.hands[1].rejection_stage, m.quality.hands[1].is_hand,
                m.quality.hands[1].reprojection_error, m.quality.hands[1].views_used);
  return copy_json(buf, json, capacity);
}

const char* last_error(const fht_backend* b) {
  return b ? reinterpret_cast<const Mercury*>(b)->error.c_str() : "no backend";
}

void destroy(fht_backend* b) { delete self(b); }

const fht_backend_api kApi = {sizeof(fht_backend_api), info,    create,     describe_params, set_param,
                              process,                 reset,   stats_json, last_error,      destroy};

}

extern "C" FHT_EXPORT const fht_backend_api* fht_backend_entry(uint32_t host_abi_major, uint32_t) {
  return host_abi_major == FHT_ABI_MAJOR ? &kApi : nullptr;
}
