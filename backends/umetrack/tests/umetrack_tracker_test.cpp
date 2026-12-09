// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "json.h"
#include "onnx_network.h"
#include "umetrack_tracker.h"
#if FHT_UMETRACK_WITH_NCNN
#include "ncnn_backbone.h"
#endif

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

constexpr double kMm = 0.001;

Vec3 vec3(const json::Value& v) { return {v[0].as_number(), v[1].as_number(), v[2].as_number()}; }

Mat4 mat4(const json::Value& v, double translation_scale = 1.0) {
  Mat4 m{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m[r * 4 + c] = v[r][c].as_number() * (c == 3 && r < 3 ? translation_scale : 1.0);
  return m;
}

Pose pose(const json::Value& h) {
  Pose p;
  for (int k = 0; k < kJoints; ++k) p.joint_angles[k] = h["joint_angles"][k].as_number();
  p.wrist = mat4(h["wrist"], kMm);
  return p;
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

double rotation_deg(const Mat4& a, const Mat4& b) {
  double f = 0;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) f += (a[r * 4 + c] - b[r * 4 + c]) * (a[r * 4 + c] - b[r * 4 + c]);
  return 2 * std::asin(std::min(1.0, std::sqrt(f) / (2 * std::sqrt(2.0)))) * 180.0 / M_PI;
}

double mean_landmark_mm(const HandModel& hand, const Pose& a, const Pose& b, int h) {
  const auto la = landmarks_from_pose(hand, a.joint_angles.data(), a.wrist, h);
  const auto lb = landmarks_from_pose(hand, b.joint_angles.data(), b.wrist, h);
  double s = 0;
  for (int l = 0; l < kLandmarks; ++l)
    s += std::sqrt(std::pow(la[l][0] - lb[l][0], 2) + std::pow(la[l][1] - lb[l][1], 2) + std::pow(la[l][2] - lb[l][2], 2));
  return s / kLandmarks / kMm;
}

Vec3 minus_z(const std::array<double, 4>& q) {
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  return {-(2 * (x * z + y * w)), -(2 * (y * z - x * w)), -(1 - 2 * (x * x + y * y))};
}

void check_xr_joints(const HandModel& hand_m, const Pose& p, int hand_index, const char* label) {
  const auto j = xr_joints(hand_m, p, hand_index);
  const int next[26] = {-2, 12, 3, 4, 5, -1, 7, 8, 9, 10, -1, 12, 13, 14, 15, -1, 17, 18, 19, 20, -1, 22, 23, 24, 25, -1};
  double worst = 1;
  for (int i = 0; i < 26; ++i) {
    const auto& q = j[i].orientation;
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    check(std::fabs(n - 1) < 1e-9, std::string(label) + ": unit quaternion");
    const int from = next[i] == -2 ? 1 : next[i] >= 0 ? i : i - 1;
    const int to = next[i] == -2 ? 12 : next[i] >= 0 ? next[i] : i;
    Vec3 d = {j[to].position[0] - j[from].position[0], j[to].position[1] - j[from].position[1],
              j[to].position[2] - j[from].position[2]};
    const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const Vec3 mz = minus_z(q);
    worst = std::min(worst, (mz[0] * d[0] + mz[1] * d[1] + mz[2] * d[2]) / dn);
  }
  std::printf("%s: OpenXR joints, worst cos(-Z, bone) %.3f\n", label, worst);
  check(worst > 0.95, std::string(label) + ": -Z along the bones");
}

struct Run {
  int steps = 0, camera_mismatches = 0, presence_mismatches = 0;
  double worst_wrist_mm = 0, sum_wrist_mm = 0, worst_wrist_deg = 0, worst_angle_deg = 0;
  double ours_vs_truth = 0, pytorch_vs_truth = 0;
  int truth_steps = 0;
};

[[maybe_unused]] bool file_exists(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::unique_ptr<OnnxNetwork> open_network(const std::string& dir, const std::string& precision, bool ncnn,
                                          std::string* error) {
  if (!ncnn)
    return OnnxNetwork::open(dir + "/umetrack_1view_" + precision + ".onnx",
                             dir + "/umetrack_2view_" + precision + ".onnx", 4, error,
                             dir + "/umetrack_scale_" + precision + ".onnx");
#if FHT_UMETRACK_WITH_NCNN
  auto backbone = open_ncnn_backbone(dir + "/umetrack_backbone.json", dir + "/umetrack_weights_fp32.bin",
                                     precision == "fp16", 4, error);
  if (!backbone) return nullptr;
  return OnnxNetwork::open(GraphFiles{dir + "/umetrack_1view_head_" + precision + ".onnx",
                                      dir + "/umetrack_2view_head_" + precision + ".onnx",
                                      dir + "/umetrack_scale_head_" + precision + ".onnx"},
                           1, std::move(backbone), error);
#else
  if (error) *error = "built without ncnn";
  return nullptr;
#endif
}

struct Diff {
  double angles = 0, wrist = 0, sigmas = 0, memory = 0, scale = 0;
};

bool compare_networks(OnnxNetwork& a, OnnxNetwork& b, const std::vector<NetworkInput>& batch, int views, Diff& d,
                      std::string* error) {
  std::vector<const NetworkInput*> in;
  for (const auto& x : batch) in.push_back(&x);
  std::vector<NetworkOutput> oa, ob;
  if (!a.run(views, in, oa, error) || !b.run(views, in, ob, error)) return false;
  const auto worst = [](double& w, const float* x, const float* y, int n) {
    for (int i = 0; i < n; ++i) w = std::max(w, double(std::fabs(x[i] - y[i])));
  };
  for (size_t h = 0; h < batch.size(); ++h) {
    worst(d.angles, oa[h].joint_angles.data(), ob[h].joint_angles.data(), kFingerDofs);
    worst(d.wrist, oa[h].wrist_pts.data(), ob[h].wrist_pts.data(), kWristPoints * 3);
    worst(d.sigmas, oa[h].sigmas.data(), ob[h].sigmas.data(), kLandmarks);
    worst(d.memory, oa[h].mem_out.data(), ob[h].mem_out.data(), kMemorySize);
  }
  if (views == 2 && a.has_scale() && b.has_scale()) {
    std::vector<float> sa, sb;
    if (!a.run_scale(in, sa, error) || !b.run_scale(in, sb, error)) return false;
    worst(d.scale, sa.data(), sb.data(), int(sa.size()));
  }
  return true;
}

std::vector<NetworkInput> random_batch(std::mt19937& rng, const HandModel& hand, int hands, int views) {
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<NetworkInput> batch(hands);
  for (auto& in : batch) {
    in.views = views;
    in.images.resize(size_t(views) * kCropPixels);
    for (int v = 0; v < views; ++v) {
      std::vector<float> noise(kCropPixels);
      for (float& x : noise) x = u(rng);
      for (int y = 0; y < 96; ++y)
        for (int x = 0; x < 96; ++x) {
          float s = 0;
          int n = 0;
          for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx)
              if (y + dy >= 0 && y + dy < 96 && x + dx >= 0 && x + dx < 96) s += noise[(y + dy) * 96 + x + dx], ++n;
          in.images[size_t(v) * kCropPixels + y * 96 + x] = s / float(n);
        }
    }
    for (int v = 0; v < views; ++v) {
      in.xf_view[v] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
      in.xf_view[v][10] = 0.9f + 0.2f * u(rng);
      in.xf_view[v][3] = 0.02f * float(v);
    }
    in.xf_canon = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    in.xf_canon[10] = in.xf_view[0][10];
    for (float& m : in.mem_in) m = u(rng) - 0.5f;
    in.xf_mem = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    for (int j = 0; j < kJoints; ++j)
      for (int k = 0; k < 3; ++k) {
        in.skel_axes[j * 3 + k] = float(hand.joint_rotation_axes[j][k]);
        in.skel_rest[j * 3 + k] = float(hand.joint_rest_positions[j][k]);
      }
  }
  return batch;
}

void print_diff(const char* label, const Diff& d) {
  std::printf("%s: joint angles %.2e rad, wrist points %.2e m, sigmas %.2e, memory %.2e, scale %.2e\n", label,
              d.angles, d.wrist, d.sigmas, d.memory, d.scale);
}

}

int main() {
  const char* golden_path = std::getenv("FHT_UMETRACK_TRACKING_GOLDEN");
  const char* model_dir = std::getenv("FHT_UMETRACK_MODEL");
  if (!golden_path || !model_dir) {
    std::printf("skipped: set FHT_UMETRACK_TRACKING_GOLDEN and FHT_UMETRACK_MODEL\n");
    return 0;
  }
  json::Value g;
  std::string error;
  if (!json::parse_file(golden_path, g, &error)) {
    std::printf("cannot read %s: %s\n", golden_path, error.c_str());
    return 1;
  }
  std::string bin_path = golden_path;
  bin_path = bin_path.substr(0, bin_path.size() - 5) + ".bin";
  std::ifstream bin_file(bin_path, std::ios::binary);
  const std::vector<uint8_t> blob((std::istreambuf_iterator<char>(bin_file)), std::istreambuf_iterator<char>());
  const HandModel hand_m = hand_model(g["hand_model"]).scaled(kMm);
  std::vector<double> angles;
  for (const auto& a : g["camera_angles"].items()) angles.push_back(a.as_number());
  for (const auto& s : g["seeds"].items())
    check_xr_joints(hand_m, pose(s), int(s["hand"].as_int()), s["hand"].as_int() ? "right seed" : "left seed");

  const std::string dir = model_dir;
  bool ncnn = false;
#if FHT_UMETRACK_WITH_NCNN
  ncnn = file_exists(dir + "/umetrack_backbone.json");
  if (!ncnn) std::printf("no umetrack_backbone.json in %s: the ncnn backbone is not tested\n", model_dir);
#endif
  if (ncnn) {
    std::unique_ptr<OnnxNetwork> nets[4];
    for (int i = 0; i < 4; ++i) {
      nets[i] = open_network(dir, i < 2 ? "fp32" : "fp16", i % 2 == 1, &error);
      if (!nets[i]) {
        std::printf("cannot open network %d: %s\n", i, error.c_str());
        return 1;
      }
    }
    std::mt19937 rng(11);
    Diff d32, d16, ort16;
    for (const auto& [hands, views] : {std::pair{2, 2}, std::pair{1, 2}, std::pair{2, 1}, std::pair{1, 1}}) {
      const auto batch = random_batch(rng, hand_m, hands, views);
      if (!compare_networks(*nets[0], *nets[1], batch, views, d32, &error) ||
          !compare_networks(*nets[0], *nets[3], batch, views, d16, &error) ||
          !compare_networks(*nets[0], *nets[2], batch, views, ort16, &error)) {
        std::printf("network comparison failed: %s\n", error.c_str());
        return 1;
      }
    }
    std::printf("against ONNX Runtime fp32 on random inputs (%s, %s):\n", nets[1]->backbone().c_str(),
                nets[3]->backbone().c_str());
    print_diff("  ncnn fp32        ", d32);
    print_diff("  ncnn fp16        ", d16);
    print_diff("  ONNX Runtime fp16", ort16);
    check(d32.angles < 1e-3 && d32.wrist < 1e-4 && d32.sigmas < 1e-4 && d32.memory < 1e-3 && d32.scale < 1e-3,
          "ncnn fp32 backbone matches ONNX Runtime's fp32");
    check(d16.angles <= std::max(3 * ort16.angles, 2e-3) && d16.wrist <= std::max(3 * ort16.wrist, 2e-4) &&
              d16.scale <= std::max(3 * ort16.scale, 2e-3),
          "ncnn fp16 backbone as close to fp32 as ONNX Runtime's fp16");
  }

  struct Config {
    std::string precision;
    bool ncnn;
  };
  std::vector<Config> configs = {{"fp32", false}, {"fp16", false}};
  if (ncnn) configs.push_back({"fp32", true}), configs.push_back({"fp16", true});
  for (const Config& config : configs) {
    const std::string& precision = config.precision;
    const std::string name = precision + (config.ncnn ? " ncnn" : "");
    auto net = open_network(dir, precision, config.ncnn, &error);
    if (!net) {
      std::printf("cannot open the %s graphs: %s\n", name.c_str(), error.c_str());
      return 1;
    }
    for (const bool open_loop : {true, false}) {
      Tracker tracker(hand_m, TrackerOptions{});
      for (const auto& s : g["seeds"].items()) tracker.start(int(s["hand"].as_int()), pose(s));
      Run run;
      const json::Value* previous = nullptr;
      for (const auto& frame : g["frames"].items()) {
        if (open_loop && previous)
          for (const auto& h : (*previous)["hands"].items())
            if (tracker.tracking(int(h["hand"].as_int()))) tracker.set_pose(int(h["hand"].as_int()), pose(h));
        previous = &frame;
        std::vector<Camera> cameras;
        std::vector<const uint8_t*> images;
        std::vector<int> strides;
        for (size_t c = 0; c < g["cameras"].size(); ++c) {
          const json::Value& cj = g["cameras"][c];
          Camera cam;
          cam.model = Camera::Model::Fisheye62;
          cam.width = int(cj["width"].as_int()), cam.height = int(cj["height"].as_int());
          cam.fx = cj["f"][0].as_number(), cam.fy = cj["f"][1].as_number();
          cam.cx = cj["c"][0].as_number(), cam.cy = cj["c"][1].as_number();
          const json::Value& d = cj["fisheye62"];
          cam.k[0] = d[0].as_number(), cam.k[1] = d[1].as_number(), cam.k[2] = d[2].as_number();
          cam.k[3] = d[3].as_number(), cam.p1 = d[4].as_number(), cam.p2 = d[5].as_number();
          cam.k[4] = d[6].as_number(), cam.k[5] = d[7].as_number();
          cam.camera_to_world = mat4(frame["camera_to_world"][c], kMm);
          cameras.push_back(cam);
          images.push_back(blob.data() + frame["images"][c]["offset"].as_int());
          strides.push_back(int(frame["images"][c]["width"].as_int()));
        }
        std::array<HandResult, 2> out;
        if (!tracker.process(cameras, images, strides, angles, net->runner(), out, &error)) {
          std::printf("tracking failed: %s\n", error.c_str());
          return 1;
        }
        bool golden_has[2] = {false, false};
        for (const auto& h : frame["hands"].items()) {
          const int hi = int(h["hand"].as_int());
          golden_has[hi] = true;
          if (out[hi].state != TrackState::Tracked) {
            ++run.presence_mismatches;
            continue;
          }
          ++run.steps;
          std::vector<int> want;
          for (const auto& c : h["cameras"].items()) want.push_back(int(c.as_int()));
          run.camera_mismatches += want != out[hi].cameras;
          const Pose ref = pose(h);
          const double d = std::sqrt(std::pow(out[hi].pose.wrist[3] - ref.wrist[3], 2) +
                                     std::pow(out[hi].pose.wrist[7] - ref.wrist[7], 2) +
                                     std::pow(out[hi].pose.wrist[11] - ref.wrist[11], 2)) / kMm;
          run.worst_wrist_mm = std::max(run.worst_wrist_mm, d);
          run.sum_wrist_mm += d;
          run.worst_wrist_deg = std::max(run.worst_wrist_deg, rotation_deg(out[hi].pose.wrist, ref.wrist));
          for (int k = 0; k < kJoints; ++k)
            run.worst_angle_deg = std::max(run.worst_angle_deg,
                                           std::fabs(out[hi].pose.joint_angles[k] - ref.joint_angles[k]) * 180.0 / M_PI);
          for (const auto& t : frame["ground_truth"].items())
            if (t["hand"].as_int() == hi) {
              run.ours_vs_truth += mean_landmark_mm(hand_m, out[hi].pose, pose(t), hi);
              run.pytorch_vs_truth += mean_landmark_mm(hand_m, ref, pose(t), hi);
              ++run.truth_steps;
            }
        }
        for (int hi = 0; hi < 2; ++hi)
          if (!golden_has[hi] && out[hi].state == TrackState::Tracked) ++run.presence_mismatches;
      }
      const int n = std::max(1, run.truth_steps);
      std::printf("%s %s: %d hand steps; camera choice differs in %d, presence in %d; vs PyTorch: wrist worst %.4f mm "
                  "(mean %.4f), %.4f deg, joint angles worst %.4f deg; landmark error vs ground truth: ours %.3f mm, "
                  "PyTorch %.3f mm\n",
                  name.c_str(), open_loop ? "open loop  " : "closed loop", run.steps, run.camera_mismatches,
                  run.presence_mismatches, run.worst_wrist_mm, run.steps ? run.sum_wrist_mm / run.steps : 0.0,
                  run.worst_wrist_deg, run.worst_angle_deg, run.ours_vs_truth / n, run.pytorch_vs_truth / n);
      const std::string label = name + (open_loop ? " open loop" : " closed loop");
      if (precision == "fp32" && open_loop) {
        check(run.camera_mismatches == 0 && run.presence_mismatches == 0, label + ": same cameras and hands");
        check(run.worst_wrist_mm < 0.05 && run.worst_angle_deg < 0.1, label + ": every step matches PyTorch");
      }
      if (!open_loop)
        check(run.presence_mismatches == 0 && run.ours_vs_truth / n < run.pytorch_vs_truth / n + 0.5,
              label + ": as accurate as PyTorch's loop");
    }
  }
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
