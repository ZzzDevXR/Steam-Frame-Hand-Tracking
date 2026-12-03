#include "camera_cutout.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "fca.h"

namespace {

struct Mat4 {
  double m[4][4];
};

Mat4 mat4_identity() {
  Mat4 r{};
  for (int i = 0; i < 4; ++i) r.m[i][i] = 1.0;
  return r;
}

Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += a.m[i][k] * b.m[k][j];
      r.m[i][j] = s;
    }
  return r;
}

Mat4 mat4_inv_rigid(const Mat4& t) {
  Mat4 r = mat4_identity();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) r.m[i][j] = t.m[j][i];
    r.m[i][3] = -(t.m[0][i] * t.m[0][3] + t.m[1][i] * t.m[1][3] + t.m[2][i] * t.m[2][3]);
  }
  return r;
}

Mat4 config_frame(const double plus_x[3], const double plus_z[3], const double pos[3]) {
  auto norm3 = [](const double v[3]) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
  double z[3] = {plus_z[0], plus_z[1], plus_z[2]};
  const double nz = norm3(z);
  for (int i = 0; i < 3; ++i) z[i] /= (nz > 1e-12 ? nz : 1.0);
  const double dot_xz = plus_x[0] * z[0] + plus_x[1] * z[1] + plus_x[2] * z[2];
  double x[3] = {plus_x[0] - dot_xz * z[0], plus_x[1] - dot_xz * z[1], plus_x[2] - dot_xz * z[2]};
  const double nx = norm3(x);
  for (int i = 0; i < 3; ++i) x[i] /= (nx > 1e-12 ? nx : 1.0);
  const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};

  Mat4 T = mat4_identity();
  for (int r = 0; r < 3; ++r) {
    T.m[r][0] = x[r];
    T.m[r][1] = y[r];
    T.m[r][2] = z[r];
    T.m[r][3] = pos[r];
  }
  return T;
}

bool valid_rigid(const Mat4& t) {
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      if (!std::isfinite(t.m[r][c])) return false;
  const double det = t.m[0][0] * (t.m[1][1] * t.m[2][2] - t.m[1][2] * t.m[2][1]) -
                     t.m[0][1] * (t.m[1][0] * t.m[2][2] - t.m[1][2] * t.m[2][0]) +
                     t.m[0][2] * (t.m[1][0] * t.m[2][1] - t.m[1][1] * t.m[2][0]);
  return std::fabs(det - 1.0) < 1e-2;
}

std::string read_text(const std::string& path) {
  std::ifstream in(path);
  if (!in) return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

size_t find_matching_brace(const std::string& s, size_t open_pos) {
  if (open_pos >= s.size()) return std::string::npos;
  const char open_ch = s[open_pos];
  const char close_ch = open_ch == '{' ? '}' : ']';
  int depth = 0;
  bool in_str = false;
  for (size_t i = open_pos; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '"' && (i == 0 || s[i - 1] != '\\')) {
      in_str = !in_str;
      continue;
    }
    if (in_str) continue;
    if (c == open_ch) ++depth;
    else if (c == close_ch && --depth == 0) return i;
  }
  return std::string::npos;
}

bool extract_object(const std::string& text, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = text.find(needle);
  if (pos == std::string::npos) return false;
  const size_t brace = text.find('{', pos + needle.size());
  if (brace == std::string::npos) return false;
  const size_t end = find_matching_brace(text, brace);
  if (end == std::string::npos) return false;
  out = text.substr(brace, end - brace + 1);
  return true;
}

bool extract_numbers(const std::string& text, const std::string& key, double* out, size_t count) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = text.find(needle);
  if (pos == std::string::npos) return false;
  const size_t open = text.find('[', pos + needle.size());
  if (open == std::string::npos) return false;
  const size_t close = find_matching_brace(text, open);
  if (close == std::string::npos) return false;
  const char* cur = text.c_str() + open;
  const char* stop = text.c_str() + close + 1;
  size_t found = 0;
  while (cur < stop && found < count) {
    while (cur < stop && !(*cur == '-' || *cur == '+' || *cur == '.' || (*cur >= '0' && *cur <= '9'))) ++cur;
    if (cur >= stop) break;
    char* next = nullptr;
    const double val = std::strtod(cur, &next);
    if (next == cur || !std::isfinite(val)) break;
    out[found++] = val;
    cur = next;
  }
  return found == count;
}

bool extract_scalar(const std::string& text, const std::string& key, double& out) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = text.find(needle);
  if (pos == std::string::npos) return false;
  const size_t colon = text.find(':', pos + needle.size());
  if (colon == std::string::npos) return false;
  const char* cur = text.c_str() + colon + 1;
  const char* stop = text.c_str() + text.size();
  while (cur < stop && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
  if (cur >= stop) return false;
  char* next = nullptr;
  const double val = std::strtod(cur, &next);
  if (next == cur || !std::isfinite(val)) return false;
  out = val;
  return true;
}

bool extract_array(const std::string& text, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = text.find(needle);
  if (pos == std::string::npos) return false;
  const size_t open = text.find('[', pos + needle.size());
  if (open == std::string::npos) return false;
  const size_t end = find_matching_brace(text, open);
  if (end == std::string::npos) return false;
  out = text.substr(open, end - open + 1);
  return true;
}

bool extract_camera_block(const std::string& text, const std::string& cam_id, const char* required_token,
                          std::string& out) {
  const std::string needle = "\"" + cam_id + "\"";
  size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    int depth = 0;
    size_t start = pos;
    bool found_start = false;
    while (start > 0) {
      --start;
      if (text[start] == '}') ++depth;
      else if (text[start] == '{') {
        if (depth == 0) {
          found_start = true;
          break;
        }
        --depth;
      }
    }
    if (found_start) {
      const size_t end = find_matching_brace(text, start);
      if (end != std::string::npos && end > pos) {
        std::string block = text.substr(start, end - start + 1);
        if (block.find(required_token) != std::string::npos) {
          out = std::move(block);
          return true;
        }
      }
    }
    pos += needle.size();
  }
  return false;
}

std::string cache_dir_path() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0')
    return std::string(xdg) + "/frame-hand-tracking";
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0')
    return std::string(home) + "/.config/frame-hand-tracking";
  return {};
}

bool mkdir_p(const std::string& dir) {
  if (dir.empty()) return false;
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) {
      if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  }
  return mkdir(cur.c_str(), 0755) == 0 || errno == EEXIST;
}

bool atomic_write_if_changed(const std::string& path, const std::string& content) {
  if (path.empty()) return false;
  if (read_text(path) == content) return false;
  const size_t slash = path.rfind('/');
  if (slash != std::string::npos && !mkdir_p(path.substr(0, slash))) return false;
  const std::string tmp = path + ".tmp." + std::to_string(long(getpid()));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(content.data(), std::streamsize(content.size()));
    if (!out.good()) {
      std::remove(tmp.c_str());
      return false;
    }
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

bool parse_device_config_text(const std::string& dev_text, Mat4& out_head_from_ref) {
  std::string cv_obj, cad_obj, head_obj;
  if (dev_text.empty() || !extract_object(dev_text, "cv", cv_obj) ||
      !extract_object(cv_obj, "cad_from_cal", cad_obj) || !extract_object(dev_text, "head", head_obj))
    return false;
  double cx[3], cz[3], cp[3], hx[3], hz[3], hp[3];
  if (!extract_numbers(cad_obj, "plus_x", cx, 3) || !extract_numbers(cad_obj, "plus_z", cz, 3) ||
      !extract_numbers(cad_obj, "position", cp, 3) || !extract_numbers(head_obj, "plus_x", hx, 3) ||
      !extract_numbers(head_obj, "plus_z", hz, 3) || !extract_numbers(head_obj, "position", hp, 3))
    return false;
  const Mat4 cand = mat4_mul(mat4_inv_rigid(config_frame(hx, hz, hp)), config_frame(cx, cz, cp));
  if (!valid_rigid(cand)) return false;
  out_head_from_ref = cand;
  return true;
}

struct ParsedRigCam {
  const char* id = "";
  int width = 0, height = 0;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double kb4[4] = {};
  double circle_deg = 180.0;
  Mat4 T_ref_from_cam{};
};

bool parse_xrservice_kb_intrinsics(const std::string& intr_array, ParsedRigCam& cam) {
  size_t pos = 0;
  while ((pos = intr_array.find('{', pos)) != std::string::npos) {
    const size_t end = find_matching_brace(intr_array, pos);
    if (end == std::string::npos) break;
    const std::string item = intr_array.substr(pos, end - pos + 1);
    const size_t mpos = item.find("\"cameraModel\"");
    if (mpos != std::string::npos) {
      const size_t q1 = item.find('"', item.find(':', mpos));
      const size_t q2 = q1 != std::string::npos ? item.find('"', q1 + 1) : std::string::npos;
      if (q1 != std::string::npos && q2 != std::string::npos && item.substr(q1 + 1, q2 - q1 - 1) == "kb") {
        if (extract_scalar(item, "fx", cam.fx) && extract_scalar(item, "fy", cam.fy) &&
            extract_scalar(item, "cx", cam.cx) && extract_scalar(item, "cy", cam.cy) &&
            extract_scalar(item, "k1", cam.kb4[0]) && extract_scalar(item, "k2", cam.kb4[1]) &&
            extract_scalar(item, "k3", cam.kb4[2]) && extract_scalar(item, "k4", cam.kb4[3]) && cam.fx > 0.0 &&
            cam.fy > 0.0) {
          return true;
        }
      }
    }
    pos = end + 1;
  }
  return false;
}

bool parse_xrservice_text(const std::string& text, ParsedRigCam out[4]) {
  static constexpr const char* kIds[4] = {"slam_right", "slam_left", "upper_left", "upper_right"};
  for (int i = 0; i < 4; ++i) {
    std::string block, extr_obj, intr_arr;
    if (!extract_camera_block(text, kIds[i], "\"sourceCamera\"", block) ||
        !extract_object(block, "extrinsics", extr_obj) || !extract_array(block, "intrinsics", intr_arr))
      return false;
    if (extr_obj.find("\"mm\"") == std::string::npos) return false;
    double px[3], pz[3], pos_mm[3], w = 0, h = 0;
    if (!extract_numbers(extr_obj, "plus_x", px, 3) || !extract_numbers(extr_obj, "plus_z", pz, 3) ||
        !extract_numbers(extr_obj, "position", pos_mm, 3) || !extract_scalar(block, "width", w) ||
        !extract_scalar(block, "height", h))
      return false;
    const double pos_m[3] = {pos_mm[0] * 0.001, pos_mm[1] * 0.001, pos_mm[2] * 0.001};
    ParsedRigCam c{};
    c.id = kIds[i];
    c.width = int(std::lround(w));
    c.height = int(std::lround(h));
    c.circle_deg = i < 2 ? 180.0 : 170.0;
    extract_scalar(block, "imageCircleDiameterInDeg", c.circle_deg);
    c.T_ref_from_cam = config_frame(px, pz, pos_m);
    if (c.width <= 0 || c.height <= 0 || !valid_rigid(c.T_ref_from_cam) || !parse_xrservice_kb_intrinsics(intr_arr, c))
      return false;
    out[i] = c;
  }
  const Mat4 T_ref_inv = mat4_inv_rigid(out[0].T_ref_from_cam);
  for (int i = 0; i < 4; ++i) {
    out[i].T_ref_from_cam = mat4_mul(T_ref_inv, out[i].T_ref_from_cam);
    if (!valid_rigid(out[i].T_ref_from_cam)) return false;
  }
  out[0].T_ref_from_cam = mat4_identity();
  return true;
}

std::string format_rig_json(const ParsedRigCam cams[4]) {
  std::ostringstream ss;
  ss << std::setprecision(17);
  ss << "{\n"
     << "  \"schema_version\": 1,\n"
     << "  \"coordinate_frame\": \"slam_right_optical_metres\",\n"
     << "  \"reference\": \"SLAM-right optical frame (factory camera0)\",\n"
     << "  \"cameras\": [\n";
  for (int i = 0; i < 4; ++i) {
    const ParsedRigCam& c = cams[i];
    ss << "    {\n"
       << "      \"id\": \"" << c.id << "\",\n"
       << "      \"name\": \"" << c.id << "\",\n"
       << "      \"width\": " << c.width << ",\n"
       << "      \"height\": " << c.height << ",\n"
       << "      \"model\": \"KB4_factory\",\n"
       << "      \"factory_K\": [[" << c.fx << ", 0, " << c.cx << "], [0, " << c.fy << ", " << c.cy
       << "], [0, 0, 1]],\n"
       << "      \"factory_kb4\": [" << c.kb4[0] << ", " << c.kb4[1] << ", " << c.kb4[2] << ", " << c.kb4[3] << "],\n"
       << "      \"calibrated_image_circle_diameter_degrees\": " << c.circle_deg << ",\n"
       << "      \"T_reference_from_camera_candidate\": [\n";
    for (int r = 0; r < 4; ++r) {
      ss << "        [" << c.T_ref_from_cam.m[r][0] << ", " << c.T_ref_from_cam.m[r][1] << ", "
         << c.T_ref_from_cam.m[r][2] << ", " << c.T_ref_from_cam.m[r][3] << "]" << (r < 3 ? ",\n" : "\n");
    }
    ss << "      ]\n"
       << "    }" << (i < 3 ? ",\n" : "\n");
  }
  ss << "  ]\n"
     << "}\n";
  return ss.str();
}

bool parse_rig_json_slam(const std::string& cal_text, CutoutCameraCalib out_cam[2], Mat4 out_T[2]) {
  if (cal_text.empty()) return false;
  const char* ids[2] = {"slam_left", "slam_right"};
  CutoutCameraCalib tmp_cam[2] = {};
  Mat4 tmp_T[2] = {};
  for (int i = 0; i < 2; ++i) {
    std::string block;
    double K[9], kb4[4], Tvals[16];
    if (!extract_camera_block(cal_text, ids[i], "\"factory_K\"", block) || !extract_numbers(block, "factory_K", K, 9) ||
        !extract_numbers(block, "factory_kb4", kb4, 4) ||
        !extract_numbers(block, "T_reference_from_camera_candidate", Tvals, 16))
      return false;
    Mat4 T{};
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) T.m[r][c] = Tvals[r * 4 + c];
    if (!valid_rigid(T) || K[0] <= 0.0 || K[4] <= 0.0) return false;
    double w = 1056.0, h = 1024.0;
    extract_scalar(block, "width", w);
    extract_scalar(block, "height", h);
    tmp_cam[i].width = int(std::lround(w));
    tmp_cam[i].height = int(std::lround(h));
    tmp_cam[i].fx = float(K[0]);
    tmp_cam[i].fy = float(K[4]);
    tmp_cam[i].cx = float(K[2]);
    tmp_cam[i].cy = float(K[5]);
    for (int k = 0; k < 4; ++k) tmp_cam[i].kb4[k] = float(kb4[k]);
    tmp_T[i] = T;
  }
  out_cam[0] = tmp_cam[0];
  out_cam[1] = tmp_cam[1];
  out_T[0] = tmp_T[0];
  out_T[1] = tmp_T[1];
  return true;
}

void apply_parsed_xrservice_slam(const ParsedRigCam all4[4], CutoutCameraCalib out_cam[2], Mat4 out_T[2]) {
  const int src_idx[2] = {1, 0};
  for (int i = 0; i < 2; ++i) {
    const ParsedRigCam& s = all4[src_idx[i]];
    out_cam[i].width = s.width;
    out_cam[i].height = s.height;
    out_cam[i].fx = float(s.fx);
    out_cam[i].fy = float(s.fy);
    out_cam[i].cx = float(s.cx);
    out_cam[i].cy = float(s.cy);
    for (int k = 0; k < 4; ++k) out_cam[i].kb4[k] = float(s.kb4[k]);
    out_T[i] = s.T_ref_from_cam;
  }
}

void store_col_major(const Mat4& m, float out[16]) {
  for (int col = 0; col < 4; ++col)
    for (int row = 0; row < 4; ++row) out[col * 4 + row] = float(m.m[row][col]);
}

void orthonormalize_3x3(float m[3][4]) {
  auto dot3 = [](const float a[3], const float b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  auto norm3 = [&](const float a[3]) { return std::sqrt(dot3(a, a)); };
  float x[3] = {m[0][0], m[1][0], m[2][0]};
  float y[3] = {m[0][1], m[1][1], m[2][1]};
  const float nx = norm3(x);
  if (nx > 1e-6f)
    for (int i = 0; i < 3; ++i) x[i] /= nx;
  const float dxy = dot3(x, y);
  for (int i = 0; i < 3; ++i) y[i] -= dxy * x[i];
  const float ny = norm3(y);
  if (ny > 1e-6f)
    for (int i = 0; i < 3; ++i) y[i] /= ny;
  const float z[3] = {x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
  for (int r = 0; r < 3; ++r) {
    m[r][0] = x[r];
    m[r][1] = y[r];
    m[r][2] = z[r];
  }
}

}

void CameraCutoutRig::load(const std::string& explicit_calibration_path, const std::string& fallback_calibration_path,
                           const std::string& live_xrservice_path, const std::string& live_device_config_path) {
  loaded_calibration = false;
  loaded_device_config = false;
  calibration_source = "built-in default";
  device_config_source = "built-in default";

  const std::string cfg_dir = cache_dir_path();
  const std::string cached_cal = cfg_dir.empty() ? std::string() : (cfg_dir + "/calibration.json");
  const std::string cached_dev = cfg_dir.empty() ? std::string() : (cfg_dir + "/device_config.json");

  const double def_cad_x[3] = {0.6369201046716755, -0.7704180733975734, 0.0280850929746303};
  const double def_cad_z[3] = {-0.44326361175188, -0.3361624390475155, 0.8309706282837585};
  const double def_cad_p[3] = {-0.05284716302887107, -0.01865328053901913, 0.03697785218774215};
  const double def_head_x[3] = {-1.0, 0.0, 0.0};
  const double def_head_z[3] = {0.0, 0.0, -1.0};
  const double def_head_p[3] = {0.0, 0.0, 0.0};

  Mat4 T_head_from_ref = mat4_mul(mat4_inv_rigid(config_frame(def_head_x, def_head_z, def_head_p)),
                                  config_frame(def_cad_x, def_cad_z, def_cad_p));

  const std::string live_dev_text = read_text(live_device_config_path);
  if (parse_device_config_text(live_dev_text, T_head_from_ref)) {
    loaded_device_config = true;
    if (live_device_config_path == "/persist/device_config.json" && !cached_dev.empty()) {
      atomic_write_if_changed(cached_dev, live_dev_text);
      device_config_source = live_device_config_path + " (live, cached)";
    } else {
      device_config_source = live_device_config_path;
    }
  } else if (!cached_dev.empty() && parse_device_config_text(read_text(cached_dev), T_head_from_ref)) {
    loaded_device_config = true;
    device_config_source = cached_dev + " (saved cache)";
  }

  cam[0].width = 1056;
  cam[0].height = 1024;
  cam[0].fx = 328.66766357421875f;
  cam[0].fy = 328.8034973144531f;
  cam[0].cx = 524.9133911132812f;
  cam[0].cy = 512.7822875976562f;
  cam[0].kb4[0] = 0.036543138325214386f;
  cam[0].kb4[1] = -0.009257562458515167f;
  cam[0].kb4[2] = -0.003075133077800274f;
  cam[0].kb4[3] = -0.00022763320885132998f;
  Mat4 T_ref_from_cam[2] = {
      {{{-0.19416453549819473, -0.7807751534746727, 0.5938773382369223, 0.06712867721750858},
        {0.8040437689003539, 0.22015062374948674, 0.5523108912154697, 0.06593836750520266},
        {-0.561973087298035, 0.5847425609439709, 0.5850319534635712, -0.04810014380785558},
        {0.0, 0.0, 0.0, 1.0}}},
      mat4_identity(),
  };

  cam[1].width = 1056;
  cam[1].height = 1024;
  cam[1].fx = 328.6065979003906f;
  cam[1].fy = 328.5602111816406f;
  cam[1].cx = 524.6708984375f;
  cam[1].cy = 511.3978576660156f;
  cam[1].kb4[0] = 0.04202212765812874f;
  cam[1].kb4[1] = -0.015831273049116135f;
  cam[1].kb4[2] = 0.000545890477951616f;
  cam[1].kb4[3] = -0.0008889400050975382f;

  ParsedRigCam all4[4];
  if (!explicit_calibration_path.empty()) {
    const std::string text = read_text(explicit_calibration_path);
    if (parse_xrservice_text(text, all4)) {
      apply_parsed_xrservice_slam(all4, cam, T_ref_from_cam);
      loaded_calibration = true;
      calibration_source = explicit_calibration_path;
    } else if (parse_rig_json_slam(text, cam, T_ref_from_cam)) {
      loaded_calibration = true;
      calibration_source = explicit_calibration_path;
    }
  } else {
    const std::string live_text = read_text(live_xrservice_path);
    if (parse_xrservice_text(live_text, all4)) {
      apply_parsed_xrservice_slam(all4, cam, T_ref_from_cam);
      loaded_calibration = true;
      if (!cached_cal.empty()) {
        atomic_write_if_changed(cached_cal, format_rig_json(all4));
        calibration_source = live_xrservice_path + " (live, cached)";
      } else {
        calibration_source = live_xrservice_path + " (live)";
      }
    } else if (!cached_cal.empty() && parse_rig_json_slam(read_text(cached_cal), cam, T_ref_from_cam)) {
      loaded_calibration = true;
      calibration_source = cached_cal + " (saved cache)";
    } else if (!fallback_calibration_path.empty() &&
               parse_rig_json_slam(read_text(fallback_calibration_path), cam, T_ref_from_cam)) {
      loaded_calibration = true;
      calibration_source = fallback_calibration_path + " (estimated fallback)";
    }
  }

  for (int i = 0; i < 2; ++i) {
    const Mat4 T_head_from_cam = mat4_mul(T_head_from_ref, T_ref_from_cam[i]);
    const Mat4 T_cam_from_head = mat4_inv_rigid(T_head_from_cam);
    store_col_major(T_cam_from_head, cam[i].cam_from_head);
  }
}

bool CameraCutoutRig::project_px(int cam_index, const float p_head[3], float& u_px, float& v_px) const {
  if (cam_index < 0 || cam_index > 1) return false;
  const CutoutCameraCalib& c = cam[cam_index];
  const float* m = c.cam_from_head;
  const float x = m[0] * p_head[0] + m[4] * p_head[1] + m[8] * p_head[2] + m[12];
  const float y = m[1] * p_head[0] + m[5] * p_head[1] + m[9] * p_head[2] + m[13];
  const float z = m[2] * p_head[0] + m[6] * p_head[1] + m[10] * p_head[2] + m[14];
  const float r = std::hypot(x, y);
  const float theta = std::atan2(r, z);
  if (theta > 1.54f) return false;
  const float t2 = theta * theta;
  const float theta_d = theta * (1.0f + t2 * (c.kb4[0] + t2 * (c.kb4[1] + t2 * (c.kb4[2] + t2 * c.kb4[3]))));
  const float scale = r > 1e-6f ? (theta_d / r) : 1.0f;
  u_px = c.fx * (x * scale) + c.cx;
  v_px = c.fy * (y * scale) + c.cy;
  return u_px >= -32.0f && u_px <= float(c.width) + 32.0f && v_px >= -32.0f && v_px <= float(c.height) + 32.0f;
}

void HeadPoseHistory::record(int64_t time_ns, const float pose[3][4]) {
  Sample& dst = samples[head];
  dst.time_ns = time_ns;
  std::memcpy(dst.pose, pose, sizeof dst.pose);
  head = (head + 1) % kCapacity;
  if (count < kCapacity) ++count;
}

bool HeadPoseHistory::lookup(int64_t target_ns, float out_pose[3][4]) const {
  if (count == 0) return false;
  int best_before = -1, best_after = -1;
  int64_t best_before_dt = INT64_MAX, best_after_dt = INT64_MAX;
  int closest = -1;
  int64_t closest_abs = INT64_MAX;

  for (int i = 0; i < count; ++i) {
    const int idx = (head - 1 - i + kCapacity) % kCapacity;
    const int64_t dt = target_ns - samples[idx].time_ns;
    const int64_t adt = dt >= 0 ? dt : -dt;
    if (adt < closest_abs) {
      closest_abs = adt;
      closest = idx;
    }
    if (dt >= 0 && dt < best_before_dt) {
      best_before_dt = dt;
      best_before = idx;
    }
    if (dt <= 0 && -dt < best_after_dt) {
      best_after_dt = -dt;
      best_after = idx;
    }
  }
  if (best_before >= 0 && best_after >= 0 && best_before != best_after) {
    const int64_t span = samples[best_after].time_ns - samples[best_before].time_ns;
    if (span > 0 && span < 200'000'000LL) {
      const float alpha = std::clamp(float(double(target_ns - samples[best_before].time_ns) / double(span)), 0.0f, 1.0f);
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
          out_pose[r][c] = samples[best_before].pose[r][c] * (1.0f - alpha) + samples[best_after].pose[r][c] * alpha;
      orthonormalize_3x3(out_pose);
      return true;
    }
  }
  if (closest < 0 || closest_abs > 250'000'000LL) return false;
  std::memcpy(out_pose, samples[closest].pose, sizeof samples[closest].pose);
  return true;
}

CameraCutoutClient::CameraCutoutClient()
    : scratch_left_(kPlaneBytes, 0),
      scratch_right_(kPlaneBytes, 0),
      active_left_(kPlaneBytes, 0),
      active_right_(kPlaneBytes, 0) {}

CameraCutoutClient::~CameraCutoutClient() { set_enabled(false); }

void CameraCutoutClient::set_enabled(bool enabled) {
  if (enabled == enabled_) return;
  enabled_ = enabled;
  if (!enabled_) {
    disconnect(State::Off, "", 0);
    last_sof_ns_ = 0;
  } else {
    state_ = State::Connecting;
    message_ = "connecting to camera access";
    next_connect_ns_ = 0;
    retry_delay_ns_ = 1'000'000'000LL;
  }
}

void CameraCutoutClient::disconnect(State next_state, const std::string& msg, int64_t now_ns) {
  if (client_ != nullptr) {
    fca_disconnect(client_);
    client_ = nullptr;
  }
  state_ = next_state;
  message_ = msg;
  last_set_index_ = 0;
  if (now_ns > 0) next_connect_ns_ = now_ns + retry_delay_ns_;
}

void CameraCutoutClient::try_connect(int64_t now_ns) {
  if (now_ns < next_connect_ns_) return;
  fca_client* c = nullptr;
  const int32_t res = fca_connect(nullptr, &c);
  if (res != FCA_OK) {
    if (res == FCA_ERR_PENDING) {
      state_ = State::WaitingPermission;
      retry_delay_ns_ = 1'500'000'000LL;
    } else if (res == FCA_ERR_REJECTED) {
      state_ = State::Denied;
      retry_delay_ns_ = std::min<int64_t>(retry_delay_ns_ * 2, 8'000'000'000LL);
    } else {
      state_ = State::Connecting;
      retry_delay_ns_ = std::min<int64_t>(retry_delay_ns_ * 2, 8'000'000'000LL);
    }
    const std::string err = fca_result_string(res);
    if (err != message_) std::fprintf(stderr, "[cutout] camera access: %s\n", err.c_str());
    message_ = err;
    next_connect_ns_ = now_ns + retry_delay_ns_;
    return;
  }

  fca_camera_info info_r{}, info_l{};
  if (fca_camera_count(c) < 2 || fca_get_camera_info(c, FCA_CAMERA_SLAM_RIGHT, &info_r) != FCA_OK ||
      fca_get_camera_info(c, FCA_CAMERA_SLAM_LEFT, &info_l) != FCA_OK || int(info_r.width) != kWidth ||
      int(info_r.height) != kHeight || int(info_r.stride) != kWidth || int(info_l.width) != kWidth ||
      int(info_l.height) != kHeight || int(info_l.stride) != kWidth) {
    fca_disconnect(c);
    state_ = State::Error;
    message_ = "unexpected SLAM camera dimensions";
    retry_delay_ns_ = 8'000'000'000LL;
    next_connect_ns_ = now_ns + retry_delay_ns_;
    std::fprintf(stderr, "[cutout] %s\n", message_.c_str());
    return;
  }

  client_ = c;
  last_set_index_ = 0;
  retry_delay_ns_ = 1'000'000'000LL;
  state_ = State::WaitingFrames;
  message_ = "waiting for bright camera frames";
  std::fprintf(stderr, "[cutout] connected to frame-camera-accessd (stereo SLAM %dx%d)\n", kWidth, kHeight);
}

bool CameraCutoutClient::poll(int64_t now_ns) {
  if (!enabled_) return false;
  if (client_ == nullptr) {
    try_connect(now_ns);
    if (client_ == nullptr) return false;
  }

  uint64_t latest_set = 0;
  int32_t res = fca_latest_set_index(client_, &latest_set);
  if (res == FCA_ERR_DISCONNECTED) {
    disconnect(State::Connecting, "camera access disconnected; reconnecting", now_ns);
    return false;
  }
  if (res != FCA_OK || latest_set == 0 || latest_set == last_set_index_) return false;

  uint8_t* dests[2] = {scratch_right_.data(), scratch_left_.data()};
  const uint64_t caps[2] = {kPlaneBytes, kPlaneBytes};
  fca_frame_info info{};
  res = fca_read_latest(client_, dests, caps, 2, &info);
  if (res == FCA_ERR_DISCONNECTED) {
    disconnect(State::Connecting, "camera access disconnected; reconnecting", now_ns);
    return false;
  }
  if (res != FCA_OK) return false;

  last_set_index_ = info.set_index;
  const int64_t sof = info.sof_ns[FCA_CAMERA_SLAM_RIGHT] > 0 ? info.sof_ns[FCA_CAMERA_SLAM_RIGHT]
                                                             : info.sof_ns[FCA_CAMERA_SLAM_LEFT];
  if ((info.flags & FCA_FRAME_FLAG_DARK) || info.mean_gray < 10.0f || sof <= last_sof_ns_) return false;

  const int64_t age_ns = now_ns - sof;
  if (age_ns < -50'000'000LL || age_ns > 500'000'000LL) return false;

  active_left_.swap(scratch_left_);
  active_right_.swap(scratch_right_);
  last_sof_ns_ = sof;
  ++generation_;
  if (state_ != State::Live) {
    state_ = State::Live;
    message_ = "live";
    std::fprintf(stderr, "[cutout] receiving live stereo SLAM frames (mean_gray=%.1f)\n", info.mean_gray);
  }
  return true;
}

bool CameraCutoutClient::has_fresh_frame(int64_t now_ns) const {
  return enabled_ && client_ != nullptr && generation_ > 0 && last_sof_ns_ > 0 &&
         (now_ns - last_sof_ns_) <= 500'000'000LL;
}
