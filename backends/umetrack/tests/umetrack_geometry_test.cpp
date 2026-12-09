// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "json.h"
#include "umetrack_geometry.h"

using namespace fht::umetrack;
namespace json = fht::json;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

Vec3 vec3(const json::Value& v) { return {v[0].as_number(), v[1].as_number(), v[2].as_number()}; }

Mat4 mat4(const json::Value& v) {
  Mat4 m{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m[r * 4 + c] = v[r][c].as_number();
  return m;
}

double max_diff(const Mat4& a, const Mat4& b) {
  double d = 0;
  for (int i = 0; i < 16; ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

Camera fisheye(const json::Value& c, const json::Value& camera_to_world) {
  Camera cam;
  cam.model = Camera::Model::Fisheye62;
  cam.width = int(c["width"].as_int());
  cam.height = int(c["height"].as_int());
  cam.fx = c["f"][0].as_number();
  cam.fy = c["f"][1].as_number();
  cam.cx = c["c"][0].as_number();
  cam.cy = c["c"][1].as_number();
  const json::Value& d = c["fisheye62"];
  cam.k[0] = d[0].as_number(), cam.k[1] = d[1].as_number(), cam.k[2] = d[2].as_number(), cam.k[3] = d[3].as_number();
  cam.p1 = d[4].as_number(), cam.p2 = d[5].as_number();
  cam.k[4] = d[6].as_number(), cam.k[5] = d[7].as_number();
  cam.camera_to_world = mat4(camera_to_world);
  return cam;
}

Camera pinhole(const json::Value& v) {
  Camera cam;
  cam.width = 96, cam.height = 96;
  cam.fx = v["f"][0].as_number(), cam.fy = v["f"][1].as_number();
  cam.cx = v["c"][0].as_number(), cam.cy = v["c"][1].as_number();
  cam.camera_to_world = mat4(v["camera_to_world"]);
  return cam;
}

HandModel hand_model(const json::Value& h) {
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
      m.landmark_bone_indices[l][k] = int(h["landmark_rest_bone_indices"][l][k].as_int());
    }
  }
  return m;
}

struct PixelStats {
  long same = 0, total = 0;
  int worst = 0;
  void add(const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      const int d = std::abs(int(a[i]) - int(b[i]));
      same += d == 0;
      worst = std::max(worst, d);
    }
    total += long(n);
  }
};

}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : std::getenv("FHT_UMETRACK_GOLDEN");
  if (!path || !*path) {
    std::printf("skipped: no golden data (export/make_golden.py, then FHT_UMETRACK_GOLDEN=<golden.json>)\n");
    return 0;
  }
  json::Value g;
  std::string error;
  if (!json::parse_file(path, g, &error)) {
    std::printf("cannot read %s: %s\n", path, error.c_str());
    return 1;
  }
  std::string bin_path = path;
  bin_path = bin_path.substr(0, bin_path.size() - 5) + ".bin";
  std::ifstream bin_file(bin_path, std::ios::binary);
  const std::vector<uint8_t> blob((std::istreambuf_iterator<char>(bin_file)), std::istreambuf_iterator<char>());
  if (blob.empty()) {
    std::printf("cannot read %s\n", bin_path.c_str());
    return 1;
  }
  const HandModel hand = hand_model(g["hand_model"]);
  std::vector<double> angles;
  for (const auto& a : g["camera_angles"].items()) angles.push_back(a.as_number());
  CropOptions options;
  options.num_points = int(g["tracker"]["num_crop_points"].as_int());
  options.focal_multiplier = g["tracker"]["focal_multiplier"].as_number();
  options.min_visible = int(g["tracker"]["min_visible"].as_int());
  options.max_views = int(g["tracker"]["max_views"].as_int());

  double worst_procrustes = 0;
  for (const auto& p : g["procrustes"].items()) {
    std::vector<Vec3> from, to;
    for (const auto& v : p["from"].items()) from.push_back(vec3(v));
    for (const auto& v : p["to"].items()) to.push_back(vec3(v));
    worst_procrustes = std::max(worst_procrustes, max_diff(procrustes(from, to), mat4(p["xf"])));
  }
  check(worst_procrustes < 1e-5, "procrustes");
  {
    const auto pts = wrist_sample_points();
    check(std::fabs(pts[4][0] - double(float(-1 / std::sqrt(2.0) * 0.1))) < 1e-12 && pts[0][0] == 0,
          "wrist sample points");
  }

  double worst_frame_rot = 0, worst_frame_pos = 0;
  for (const auto& s : g["skinning"].items()) {
    double ja[kJoints];
    for (int j = 0; j < kJoints; ++j) ja[j] = s["joint_angles"][j].as_number();
    Mat4 wrist = mat4(s["wrist"]);
    if (s["hand"].as_int() == 1)
      for (int r = 0; r < 4; ++r) wrist[r * 4] = -wrist[r * 4];
    const auto frames = skinning_frames(hand, ja, wrist);
    for (int f = 0; f < kFrames; ++f) {
      const Mat4 want = mat4(s["frames"][f]);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) worst_frame_rot = std::max(worst_frame_rot, std::fabs(frames[f][r * 4 + c] - want[r * 4 + c]));
        worst_frame_pos = std::max(worst_frame_pos, std::fabs(frames[f][r * 4 + 3] - want[r * 4 + 3]));
      }
    }
  }
  check(worst_frame_rot < 1e-5 && worst_frame_pos < 1e-3, "skinning frames");

  double worst_landmark = 0, worst_point = 0, worst_crop_xf_meta = 0, worst_crop_f_meta = 0, worst_crop_xf_ours = 0,
         worst_crop_f_ours = 0, worst_intrinsics = 0, worst_extrinsics = 0, worst_scale = 0;
  int visibility_mismatches = 0, view_mismatches = 0, hands = 0, crops = 0;
  PixelStats meta_crops, our_crops;
  std::vector<uint8_t> out(96 * 96);
  for (const auto& frame : g["frames"].items()) {
    std::vector<Camera> cameras;
    for (size_t c = 0; c < g["cameras"].size(); ++c) cameras.push_back(fisheye(g["cameras"][c], frame["camera_to_world"][c]));
    for (const auto& h : frame["hands"].items()) {
      ++hands;
      const int hand_index = int(h["hand"].as_int());
      double ja[kJoints];
      for (int j = 0; j < kJoints; ++j) ja[j] = h["joint_angles"][j].as_number();
      const Mat4 wrist = mat4(h["wrist"]);
      const auto landmarks = landmarks_from_pose(hand, ja, wrist, hand_index);
      for (int l = 0; l < kLandmarks; ++l)
        for (int k = 0; k < 3; ++k) worst_landmark = std::max(worst_landmark, std::fabs(landmarks[l][k] - h["landmarks"][l][k].as_number()));
      const auto points = crop_points(hand, ja, wrist, hand_index, options.num_points);
      std::vector<Vec3> meta_points;
      for (size_t i = 0; i < h["crop_points"].size(); ++i) {
        meta_points.push_back(vec3(h["crop_points"][i]));
        for (int k = 0; k < 3; ++k) worst_point = std::max(worst_point, std::fabs(points[i][k] - meta_points.back()[k]));
      }
      for (size_t c = 0; c < cameras.size(); ++c)
        visibility_mismatches += visible_landmarks(cameras[c], landmarks) != int(h["visible"][c].as_int());
      const auto ours = crop_cameras_for_pose(cameras, angles, hand, ja, wrist, hand_index, options);
      const json::Value& views = h["views"];
      if (ours.size() != views.size()) ++view_mismatches;
      for (size_t v = 0; v < views.size(); ++v) {
        ++crops;
        const json::Value& view = views[v];
        const int cam = int(view["camera"].as_int());
        const Camera meta_crop = pinhole(view);
        Camera from_points;
        const bool ok = crop_camera(cameras[cam], meta_points, 96, 96, options.mirror_right_hand && hand_index == 1,
                                    angles[cam], options.focal_multiplier, from_points);
        check(ok, "crop camera from Meta's points");
        worst_crop_xf_meta = std::max(worst_crop_xf_meta, max_diff(from_points.camera_to_world, meta_crop.camera_to_world));
        worst_crop_f_meta = std::max(worst_crop_f_meta, std::fabs(from_points.fx - meta_crop.fx) / meta_crop.fx);
        if (v < ours.size() && ours[v].first == cam) {
          worst_crop_xf_ours = std::max(worst_crop_xf_ours, max_diff(ours[v].second.camera_to_world, meta_crop.camera_to_world));
          worst_crop_f_ours = std::max(worst_crop_f_ours, std::fabs(ours[v].second.fx - meta_crop.fx) / meta_crop.fx);
        } else {
          ++view_mismatches;
        }
        const json::Value& src = frame["images"][cam];
        const uint8_t* image = blob.data() + src["offset"].as_int();
        const uint8_t* want = blob.data() + view["crop"]["offset"].as_int();
        warp(cameras[cam], image, int(src["width"].as_int()), meta_crop, out.data());
        meta_crops.add(out.data(), want, out.size());
        if (v < ours.size()) {
          warp(cameras[cam], image, int(src["width"].as_int()), ours[v].second, out.data());
          our_crops.add(out.data(), want, out.size());
        }
        const Mat3 K = crop_intrinsics(meta_crop);
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) worst_intrinsics = std::max(worst_intrinsics, std::fabs(K[r * 3 + c] - view["intrinsics"][r][c].as_number()));
        worst_extrinsics = std::max(worst_extrinsics, max_diff(crop_extrinsics(meta_crop, 0.001), mat4(view["extrinsics_m"])));
        worst_scale = std::max(worst_scale, std::fabs(meta_crop.fx / 200.0 - view["singlev_scaled_to_orig"][2][2].as_number()));
      }
    }
  }
  std::printf("%d hands, %d crops\n", hands, crops);
  std::printf("procrustes: worst %.2e; skinning frames: rotation %.2e, position %.2e (Meta: float32)\n",
              worst_procrustes, worst_frame_rot, worst_frame_pos);
  std::printf("landmarks: worst %.2e; crop points: worst %.2e; visibility mismatches %d; view choice mismatches %d\n",
              worst_landmark, worst_point, visibility_mismatches, view_mismatches);
  std::printf("crop cameras from Meta's points: pose %.2e, focal %.2e (relative); from our pose: %.2e, %.2e\n",
              worst_crop_xf_meta, worst_crop_f_meta, worst_crop_xf_ours, worst_crop_f_ours);
  std::printf("crops with Meta's crop cameras: %.4f%% identical pixels, worst %d levels\n",
              100.0 * double(meta_crops.same) / double(std::max(1L, meta_crops.total)), meta_crops.worst);
  std::printf("crops from our own pose pipeline: %.4f%% identical pixels, worst %d levels\n",
              100.0 * double(our_crops.same) / double(std::max(1L, our_crops.total)), our_crops.worst);
  std::printf("network inputs: intrinsics %.2e, extrinsics %.2e, view scale %.2e\n", worst_intrinsics,
              worst_extrinsics, worst_scale);
  check(worst_landmark < 1e-3 && worst_point < 1e-3, "landmarks and crop points (mm)");
  check(visibility_mismatches == 0 && view_mismatches == 0, "camera visibility and choice");
  check(worst_crop_xf_meta < 1e-9 && worst_crop_f_meta < 1e-9, "crop cameras from Meta's points");
  check(worst_crop_xf_ours < 1e-6 && worst_crop_f_ours < 1e-6, "crop cameras from our pose");
  check(meta_crops.total > 0 && double(meta_crops.same) >= 0.999 * double(meta_crops.total) && meta_crops.worst <= 2,
        "crops with Meta's crop cameras");
  check(double(our_crops.same) >= 0.99 * double(our_crops.total) && our_crops.worst <= 8, "crops from our pose");
  check(worst_intrinsics < 1e-9 && worst_extrinsics < 1e-9 && worst_scale < 1e-5, "network inputs");
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
