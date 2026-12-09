// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <time.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "fht/fht_core.h"
#include "json.h"

using fht::json::Value;

namespace {

int64_t now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5))];
}

double distance(const fht_pose& a, const fht_pose& b) {
  return std::sqrt(std::pow(a.p[0] - b.p[0], 2) + std::pow(a.p[1] - b.p[1], 2) + std::pow(a.p[2] - b.p[2], 2));
}

bool shown(uint32_t state) { return state == FHT_HAND_TRACKED || state == FHT_HAND_UNSURE; }

std::string call_json(int32_t (*fn)(fht_tracker*, char*, size_t, size_t*), fht_tracker* t) {
  size_t need = 0;
  fn(t, nullptr, 0, &need);
  std::string s(need, '\0');
  if (need == 0 || fn(t, s.data(), s.size(), &need) != FHT_OK) return "{}";
  s.resize(need - 1);
  return s;
}

const std::pair<const char*, double> kLiveMercury[] = {
    {"acquisition_rotation", 1}, {"crop_roll_degrees", 270}, {"min_detection_confidence", 0.5},
    {"opt_smooth_factor", 2.0},  {"optimize_hand_size", 1},  {"acquire_every_n_frames", 3},
    {"idle_acquire_every_n_frames", 2}, {"recent_loss_frames", 30}, {"min_hand_eye_dist", 0.16},
    {"fp_suppress_ms", 1000.0}, {"overlap_per_view", 1}};

struct Run {
  std::string spec, name, pipeline, backend, finder;
  fht_tracker* tracker = nullptr;
  int shown_sets[2] = {}, unsure_sets[2] = {}, tracks[2] = {}, losses[2] = {}, discontinuities[2] = {};
  int64_t lost_at[2] = {-1, -1};
  std::vector<double> track_s[2], refind_s;
  int64_t track_start[2] = {};
  bool was_shown[2] = {};
  std::vector<double> ms, ms_hands;
};

bool open_run(Run& r, const char* root, const std::string& spec, const fht_rig& rig, bool live_mercury,
              const std::vector<std::pair<std::string, double>>& params) {
  char error[1024] = {};
  r.spec = spec;
  r.tracker = fht_tracker_open(root, spec.c_str(), &rig, error, sizeof error);
  if (!r.tracker) {
    std::fprintf(stderr, "%s: %s\n", spec.c_str(), error);
    return false;
  }
  const Value info = Value::parse(call_json(fht_tracker_info_json, r.tracker));
  r.name = info["display_name"].as_string();
  r.pipeline = info["pipeline"].as_string();
  r.backend = info["backend"].as_string();
  r.finder = info["finder_model"].as_string();
  uint32_t slam = 0;
  for (uint32_t i = 0; i < rig.num_cameras; ++i)
    if (!std::strcmp(rig.cameras[i].name, "slam_left") || !std::strcmp(rig.cameras[i].name, "slam_right"))
      slam |= 1u << i;
  std::vector<std::pair<std::string, double>> all;
  if (live_mercury) {
    const bool finder = r.pipeline == "hybrid" && r.finder.rfind("mercury", 0) == 0;
    if (r.backend == "mercury" || finder) {
      const std::string prefix = finder ? "finder." : "";
      for (const auto& [k, v] : kLiveMercury) all.emplace_back(prefix + k, v);
      if (finder && slam) all.emplace_back("finder.views_mask", double(slam));
    }
  }
  all.insert(all.end(), params.begin(), params.end());
  for (const auto& [k, v] : all)
    if (fht_tracker_set_param(r.tracker, k.c_str(), v) != FHT_OK) {
      std::fprintf(stderr, "%s: %s = %g: %s\n", spec.c_str(), k.c_str(), v, fht_tracker_last_error(r.tracker));
      return false;
    }
  return true;
}

void account(Run& r, const fht_frame_out& out, int64_t t, double ms) {
  r.ms.push_back(ms);
  bool any = false;
  for (int h = 0; h < 2; ++h) {
    const fht_hand& hand = out.hands[h];
    const bool s = shown(hand.state);
    any = any || s;
    r.shown_sets[h] += s;
    r.unsure_sets[h] += hand.state == FHT_HAND_UNSURE;
    r.discontinuities[h] += s && (hand.flags & FHT_HAND_DISCONTINUITY);
    if (s && !r.was_shown[h]) {
      ++r.tracks[h];
      r.track_start[h] = t;
      if (r.lost_at[h] >= 0) r.refind_s.push_back(double(t - r.lost_at[h]) * 1e-9);
    }
    if (!s && r.was_shown[h]) {
      ++r.losses[h];
      r.lost_at[h] = t;
      r.track_s[h].push_back(double(t - r.track_start[h]) * 1e-9);
    }
    r.was_shown[h] = s;
  }
  if (any) r.ms_hands.push_back(ms);
}

constexpr int kBones[][2] = {{1, 0},   {1, 2},   {2, 3},   {3, 4},   {4, 5},   {1, 6},   {6, 7},   {7, 8},
                             {8, 9},   {9, 10},  {1, 11},  {11, 12}, {12, 13}, {13, 14}, {14, 15}, {1, 16},
                             {16, 17}, {17, 18}, {18, 19}, {19, 20}, {1, 21},  {21, 22}, {22, 23}, {23, 24},
                             {24, 25}};

struct Canvas {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;
  void dot(int x, int y, const uint8_t* c) {
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    std::memcpy(&rgb[(size_t(y) * width + x) * 3], c, 3);
  }
  void line(double x0, double y0, double x1, double y1, const uint8_t* c) {
    const int n = int(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0))) + 1;
    if (n > 4000) return;
    for (int i = 0; i <= n; ++i) dot(int(x0 + (x1 - x0) * i / n), int(y0 + (y1 - y0) * i / n), c);
  }
};

bool project(const fht_camera& c, const float* p, double& u, double& v) {
  const double* T = c.head_from_camera;
  const double d[3] = {p[0] - T[3], p[1] - T[7], p[2] - T[11]};
  const double x = T[0] * d[0] + T[4] * d[1] + T[8] * d[2], y = T[1] * d[0] + T[5] * d[1] + T[9] * d[2],
               z = T[2] * d[0] + T[6] * d[1] + T[10] * d[2];
  if (z <= 0.01) return false;
  const double r = std::sqrt(x * x + y * y), th = std::atan2(r, z), t2 = th * th;
  const double td = th * (1 + t2 * (c.kb4[0] + t2 * (c.kb4[1] + t2 * (c.kb4[2] + t2 * c.kb4[3]))));
  const double s = r > 1e-9 ? td / r : 1.0;
  u = c.K[0] * s * x + c.K[2];
  v = c.K[4] * s * y + c.K[5];
  return true;
}

void write_overlay(const std::string& path, const fht_rig& rig, const std::vector<int>& cams,
                   const std::vector<std::vector<uint8_t>>& pixels, const fht_frame_out* outs, size_t n) {
  Canvas cv;
  for (int c : cams) cv.width += int(rig.cameras[c].width) / 2, cv.height = std::max(cv.height, int(rig.cameras[c].height) / 2);
  cv.rgb.assign(size_t(cv.width) * cv.height * 3, 0);
  static const uint8_t kColors[2][2][3] = {{{40, 255, 40}, {40, 220, 255}}, {{255, 50, 50}, {255, 220, 40}}};
  int x0 = 0;
  for (int c : cams) {
    const fht_camera& cam = rig.cameras[c];
    const int w = int(cam.width) / 2, h = int(cam.height) / 2;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const uint8_t* src = &pixels[c][size_t(2 * y) * cam.width + 2 * x];
        const uint8_t g = uint8_t((src[0] + src[1] + src[cam.width] + src[cam.width + 1] + 2) / 4);
        uint8_t* dst = &cv.rgb[(size_t(y) * cv.width + x0 + x) * 3];
        dst[0] = dst[1] = dst[2] = g;
      }
    for (size_t k = 0; k < n; ++k)
      for (int hand = 0; hand < 2; ++hand) {
        const fht_hand& hd = outs[k].hands[hand];
        if (!shown(hd.state)) continue;
        for (const auto& b : kBones) {
          double u0, v0, u1, v1;
          if (project(cam, hd.joints[b[0]].head_from_joint.p, u0, v0) &&
              project(cam, hd.joints[b[1]].head_from_joint.p, u1, v1))
            cv.line(x0 + u0 / 2, v0 / 2, x0 + u1 / 2, v1 / 2, kColors[k][hand]);
        }
        for (const auto& j : hd.joints) {
          double u, v;
          if (!project(cam, j.head_from_joint.p, u, v)) continue;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) cv.dot(x0 + int(u / 2) + dx, int(v / 2) + dy, kColors[k][hand]);
        }
      }
    x0 += w;
  }
  std::ofstream f(path, std::ios::binary);
  f << "P6\n" << cv.width << ' ' << cv.height << "\n255\n";
  f.write(reinterpret_cast<const char*>(cv.rgb.data()), std::streamsize(cv.rgb.size()));
}

void parse_param(const char* text, std::vector<std::pair<std::string, double>>& out) {
  const char* eq = std::strchr(text, '=');
  if (!eq) {
    std::fprintf(stderr, "--param wants key=value, got %s\n", text);
    std::exit(2);
  }
  out.emplace_back(std::string(text, eq), std::atof(eq + 1));
}

}

int main(int argc, char** argv) {
  std::string session, model = "umetrack", compare, root = ".", dump_path, json_path, overlay_dir;
  int start = 0, sets = 0, overlay_max = 12;
  double overlay_mm = 40;
  bool live = true;
  std::vector<std::pair<std::string, double>> params, compare_params;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--compare") compare = next();
    else if (a == "--install-root") root = next();
    else if (a == "--start") start = std::atoi(next());
    else if (a == "--sets") sets = std::atoi(next());
    else if (a == "--param") parse_param(next(), params);
    else if (a == "--compare-param") parse_param(next(), compare_params);
    else if (a == "--no-live-mercury") live = false;
    else if (a == "--dump") dump_path = next();
    else if (a == "--json") json_path = next();
    else if (a == "--overlay") overlay_dir = next();
    else if (a == "--overlay-mm") overlay_mm = std::atof(next());
    else if (a == "--overlay-max") overlay_max = std::atoi(next());
    else if (!a.empty() && a[0] != '-' && session.empty()) session = a;
    else {
      std::fprintf(stderr, "usage: %s <session> [--model M] [--compare M] [--install-root DIR] [--start K] "
                           "[--sets N] [--param k=v]... [--compare-param k=v]... [--no-live-mercury] "
                           "[--dump sets.jsonl] [--json summary.json]\n", argv[0]);
      return 2;
    }
  }
  if (session.empty()) {
    std::fprintf(stderr, "no session given\n");
    return 2;
  }
  char error[1024] = {};
  void* replay = fht_replay_open(session.c_str(), error, sizeof error);
  if (!replay) {
    std::fprintf(stderr, "%s: %s\n", session.c_str(), error);
    return 1;
  }
  fht_rig rig{};
  rig.struct_size = sizeof rig;
  if (fht_replay_rig(replay, &rig) != FHT_OK) {
    std::fprintf(stderr, "%s: %s\n", session.c_str(), fht_replay_last_error(replay));
    return 1;
  }
  int t_camera = 0;
  for (uint32_t c = 0; c < rig.num_cameras; ++c)
    if (!std::strcmp(rig.cameras[c].name, "slam_right")) t_camera = int(c);
  std::vector<Run> runs(compare.empty() ? 1 : 2);
  if (!open_run(runs[0], root.c_str(), model, rig, live, params)) return 1;
  if (!compare.empty() && !open_run(runs[1], root.c_str(), compare, rig, live, compare_params)) return 1;
  for (const Run& r : runs)
    std::printf("%s: %s (%s%s%s)\n", r.spec.c_str(), r.name.c_str(), r.pipeline.c_str(),
                r.finder.empty() ? "" : ", finder ", r.finder.c_str());

  std::vector<std::vector<uint8_t>> pixels(rig.num_cameras);
  std::vector<uint8_t*> buffers(rig.num_cameras);
  std::vector<uint64_t> capacities(rig.num_cameras);
  std::vector<fht_image> images(rig.num_cameras);
  for (uint32_t c = 0; c < rig.num_cameras; ++c) {
    pixels[c].resize(size_t(rig.cameras[c].width) * rig.cameras[c].height);
    buffers[c] = pixels[c].data();
    capacities[c] = pixels[c].size();
    images[c] = {rig.cameras[c].camera_id, rig.cameras[c].width, rig.cameras[c].height, rig.cameras[c].width,
                 pixels[c].data()};
  }
  std::ofstream dump;
  if (!dump_path.empty()) dump.open(dump_path);
  const uint32_t count = fht_replay_count(replay);
  const uint32_t end = sets > 0 ? std::min<uint32_t>(count, uint32_t(start + sets)) : count;
  int64_t first_t = 0, last_t = 0;
  int both = 0, only_main = 0, only_compare = 0, done = 0, overlays = 0;
  int64_t last_overlay = -1'000'000;
  std::vector<int> overlay_cams;
  for (uint32_t c = 0; c < rig.num_cameras; ++c)
    if (!std::strcmp(rig.cameras[c].name, "slam_left") || !std::strcmp(rig.cameras[c].name, "slam_right"))
      overlay_cams.push_back(int(c));
  if (overlay_cams.empty()) overlay_cams.push_back(0);
  std::vector<double> wrist_mm, knuckle_mm, tip_mm;
  for (uint32_t pos = uint32_t(std::max(0, start)); pos < end; ++pos) {
    fht_replay_set set{};
    set.struct_size = sizeof set;
    if (fht_replay_read(replay, pos, buffers.data(), capacities.data(), rig.num_cameras, &set) != FHT_OK) {
      std::fprintf(stderr, "set %u: %s\n", pos, fht_replay_last_error(replay));
      return 1;
    }
    fht_frame_in in{};
    in.struct_size = sizeof in;
    in.t_ns = set.sof_ns[t_camera];
    in.num_images = rig.num_cameras;
    in.images = images.data();
    in.head_valid = set.head_valid;
    in.world_from_head = set.world_from_head;
    if (!first_t) first_t = in.t_ns;
    last_t = in.t_ns;
    fht_frame_out outs[2]{};
    for (size_t k = 0; k < runs.size(); ++k) {
      outs[k].struct_size = sizeof outs[k];
      const int64_t t0 = now_ns();
      if (fht_tracker_process(runs[k].tracker, &in, &outs[k]) != FHT_OK) {
        std::fprintf(stderr, "set %u, %s: %s\n", pos, runs[k].spec.c_str(), fht_tracker_last_error(runs[k].tracker));
        return 1;
      }
      account(runs[k], outs[k], in.t_ns, double(now_ns() - t0) * 1e-6);
    }
    double worst_knuckle_mm = 0;
    if (runs.size() == 2)
      for (int h = 0; h < 2; ++h) {
        const bool a = shown(outs[0].hands[h].state), b = shown(outs[1].hands[h].state);
        both += a && b, only_main += a && !b, only_compare += b && !a;
        if (a && b) {
          worst_knuckle_mm = std::max(worst_knuckle_mm, distance(outs[0].hands[h].joints[12].head_from_joint,
                                                                 outs[1].hands[h].joints[12].head_from_joint) * 1000);
          wrist_mm.push_back(distance(outs[0].hands[h].joints[1].head_from_joint,
                                      outs[1].hands[h].joints[1].head_from_joint) * 1000);
          knuckle_mm.push_back(distance(outs[0].hands[h].joints[12].head_from_joint,
                                        outs[1].hands[h].joints[12].head_from_joint) * 1000);
          tip_mm.push_back(distance(outs[0].hands[h].joints[10].head_from_joint,
                                    outs[1].hands[h].joints[10].head_from_joint) * 1000);
        }
      }
    if (!overlay_dir.empty() && overlays < overlay_max && int64_t(pos) - last_overlay >= 30) {
      const bool due = runs.size() == 2 ? worst_knuckle_mm >= overlay_mm : pos % 300 == 0;
      if (due) {
        char name[64];
        std::snprintf(name, sizeof name, "/set%05u_%.0fmm.ppm", pos, worst_knuckle_mm);
        write_overlay(overlay_dir + name, rig, overlay_cams, pixels, outs, runs.size());
        ++overlays;
        last_overlay = pos;
      }
    }
    if (dump.is_open()) {
      Value row = Value::object();
      row.set("position", int64_t(pos));
      row.set("t_ns", in.t_ns);
      for (size_t k = 0; k < runs.size(); ++k) {
        Value hands = Value::array();
        for (int h = 0; h < 2; ++h) {
          const fht_hand& hand = outs[k].hands[h];
          Value o = Value::object();
          o.set("state", int64_t(hand.state));
          o.set("reason", int64_t(hand.reason));
          if (shown(hand.state)) {
            Value joints = Value::array();
            for (const auto& j : hand.joints) {
              Value p = Value::array();
              for (int i = 0; i < 3; ++i) p.push(std::round(double(j.head_from_joint.p[i]) * 1e5) / 1e5);
              joints.push(std::move(p));
            }
            o.set("joints", std::move(joints));
            o.set("confidence", double(hand.hand_confidence));
            o.set("views", int64_t(hand.views_used_mask));
            o.set("flags", int64_t(hand.flags));
          }
          hands.push(std::move(o));
        }
        row.set(k == 0 ? "hands" : "compare", std::move(hands));
        row.set(k == 0 ? "ms" : "compare_ms", runs[k].ms.back());
      }
      dump << row.dump() << '\n';
    }
    ++done;
  }
  const double seconds = double(last_t - first_t) * 1e-9;
  Value summary = Value::object();
  summary.set("session", session);
  summary.set("sets", int64_t(done));
  summary.set("seconds", seconds);
  Value trackers = Value::array();
  for (Run& r : runs) {
    for (int h = 0; h < 2; ++h)
      if (r.was_shown[h]) r.track_s[h].push_back(double(last_t - r.track_start[h]) * 1e-9);
    std::printf("\n%s over %d sets (%.0f s):\n", r.spec.c_str(), done, seconds);
    Value o = Value::object();
    o.set("model", r.spec);
    o.set("name", r.name);
    Value hands = Value::array();
    for (int h = 0; h < 2; ++h) {
      const double minutes = std::max(seconds / 60.0, 1e-9);
      std::printf("  %s hand: shown in %.1f%% of sets (unsure %.1f%%), %d tracks (median %.1f s), %.1f losses per "
                  "minute, %d discontinuities\n",
                  h ? "right" : "left ", 100.0 * r.shown_sets[h] / std::max(1, done),
                  100.0 * r.unsure_sets[h] / std::max(1, done), r.tracks[h], percentile(r.track_s[h], 0.5),
                  r.losses[h] / minutes, r.discontinuities[h]);
      Value hj = Value::object();
      hj.set("shown_fraction", double(r.shown_sets[h]) / std::max(1, done));
      hj.set("unsure_fraction", double(r.unsure_sets[h]) / std::max(1, done));
      hj.set("tracks", int64_t(r.tracks[h]));
      hj.set("median_track_s", percentile(r.track_s[h], 0.5));
      hj.set("losses_per_minute", r.losses[h] / minutes);
      hj.set("discontinuities", int64_t(r.discontinuities[h]));
      hands.push(std::move(hj));
    }
    o.set("hands", std::move(hands));
    int quick = 0;
    for (double s : r.refind_s) quick += s <= 0.5;
    std::printf("  hands back after a loss: median %.2f s, %d of %zu within 0.5 s\n", percentile(r.refind_s, 0.5),
                quick, r.refind_s.size());
    std::printf("  ms per set: p50 %.1f, p95 %.1f, max %.1f; with hands p50 %.1f, p95 %.1f\n", percentile(r.ms, 0.5),
                percentile(r.ms, 0.95), percentile(r.ms, 1.0), percentile(r.ms_hands, 0.5),
                percentile(r.ms_hands, 0.95));
    o.set("refind_median_s", percentile(r.refind_s, 0.5));
    o.set("refinds_within_half_second", int64_t(quick));
    o.set("refinds", int64_t(r.refind_s.size()));
    o.set("ms_p50", percentile(r.ms, 0.5));
    o.set("ms_p95", percentile(r.ms, 0.95));
    o.set("ms_max", percentile(r.ms, 1.0));
    const std::string stats = call_json(fht_tracker_stats_json, r.tracker);
    std::printf("  stats: %s\n", stats.c_str());
    o.set("stats", Value::parse(stats));
    trackers.push(std::move(o));
  }
  summary.set("trackers", std::move(trackers));
  if (runs.size() == 2) {
    std::printf("\n%s vs %s: both show the hand in %d hand-sets, only %s in %d, only %s in %d\n", runs[0].spec.c_str(),
                runs[1].spec.c_str(), both, runs[0].spec.c_str(), only_main, runs[1].spec.c_str(), only_compare);
    std::printf("  distance, median / p95: wrist %.1f / %.1f mm, middle knuckle %.1f / %.1f mm, index tip %.1f / %.1f "
                "mm\n",
                percentile(wrist_mm, 0.5), percentile(wrist_mm, 0.95), percentile(knuckle_mm, 0.5),
                percentile(knuckle_mm, 0.95), percentile(tip_mm, 0.5), percentile(tip_mm, 0.95));
    Value c = Value::object();
    c.set("both", int64_t(both));
    c.set("only_model", int64_t(only_main));
    c.set("only_compare", int64_t(only_compare));
    c.set("wrist_mm_median", percentile(wrist_mm, 0.5));
    c.set("knuckle_mm_median", percentile(knuckle_mm, 0.5));
    c.set("tip_mm_median", percentile(tip_mm, 0.5));
    summary.set("comparison", std::move(c));
  }
  if (!json_path.empty()) std::ofstream(json_path) << summary.dump(2) << '\n';
  for (Run& r : runs) fht_tracker_close(r.tracker);
  fht_replay_close(replay);
  return 0;
}
