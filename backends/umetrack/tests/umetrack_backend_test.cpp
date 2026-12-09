// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "fht/fht_backend.h"
#include "json.h"
#include "plugin.h"
#include "ports.h"

using namespace fht;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

std::string env(const char* name, const std::string& fallback = {}) {
  const char* v = std::getenv(name);
  return v && *v ? std::string(v) : fallback;
}

int64_t now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

void host_log(void*, int level, const char* message) {
  static const char* const kLevels[] = {"debug", "info", "warning", "error"};
  std::printf("  [backend %s] %s\n", kLevels[std::clamp(level, 0, 3)], message);
}

double distance(const fht_pose& a, const fht_pose& b) {
  return std::sqrt(std::pow(a.p[0] - b.p[0], 2) + std::pow(a.p[1] - b.p[1], 2) + std::pow(a.p[2] - b.p[2], 2));
}

bool tracking(uint32_t state) { return state == FHT_HAND_TRACKED || state == FHT_HAND_UNSURE; }

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5))];
}

fht_frame_in frame_in(const FrameSet& set, const fht_seed* seeds, uint32_t paused) {
  fht_frame_in in{};
  in.struct_size = sizeof in;
  in.t_ns = set.t_ns;
  in.num_images = uint32_t(set.images.size());
  in.images = set.images.data();
  in.head_valid = set.recorded_head.has_value();
  if (set.recorded_head) in.world_from_head = *set.recorded_head;
  in.seeds = seeds;
  in.paused_mask = paused;
  return in;
}

}

int main() {
  const std::string model_dir = env("FHT_UMETRACK_MODEL"), session = env("FHT_REPLAY_SESSION");
  if (model_dir.empty() || session.empty()) {
    std::printf("skipped: set FHT_UMETRACK_MODEL and FHT_REPLAY_SESSION\n");
    return 0;
  }
  const std::string root = FHT_SOURCE_DIR;
  const std::string mercury_lib = env("FHT_MERCURY_BACKEND", root + "/build/lib/libfht_backend_mercury.so");
  const std::string mercury_manifest = env("FHT_MERCURY_MANIFEST", root + "/models/mercury-stock/manifest.json");
  const int max_sets = std::atoi(env("FHT_TEST_SETS", "900").c_str());
  std::string error;

  const BackendLibrary* lib = load_backend_library(FHT_UMETRACK_BACKEND_PATH, &error);
  check(lib != nullptr, "loads: " + error);
  if (!lib) return 1;
  const fht_backend_info& info = *lib->info;
  check(std::string(info.id) == "umetrack", "id is umetrack");
  check(std::string(info.spdx_license) == "CC-BY-NC-4.0", "declares its non-commercial license");
  check((info.caps & FHT_CAP_NEEDS_SEED) && !(info.caps & FHT_CAP_DETECT), "needs seeds, finds no hands itself");
  check((info.caps & FHT_CAP_HEAD_POSE) && (info.caps & FHT_CAP_SCALE) && (info.caps & FHT_CAP_JOINT_CONFIDENCE),
        "declares head poses, scale and joint confidence");

  auto source = make_replay_source(session, &error);
  check(source != nullptr, "replay opens: " + error);
  if (!source) return 1;
  const fht_rig rig = source->rig();
  uint32_t slam_mask = 0;
  for (uint32_t i = 0; i < rig.num_cameras; ++i)
    if (!std::strcmp(rig.cameras[i].name, "slam_left") || !std::strcmp(rig.cameras[i].name, "slam_right"))
      slam_mask |= 1u << i;

  fht_host host{sizeof(fht_host), host_log, nullptr, nullptr, nullptr};
  auto bad = BackendInstance::create(*lib, host, rig, "/nonexistent/manifest.json", &error);
  check(!bad, "refuses a missing manifest");
  auto ume = BackendInstance::create(*lib, host, rig, model_dir + "/manifest.json", &error);
  check(ume != nullptr, "creates on the session's rig: " + error);
  if (!ume) return 1;

  json::Value params = json::Value::parse(ume->describe_params(), &error);
  check(params.is_array() && params.size() >= 10, "describes its parameters as JSON");
  check(ume->set_param("no_such_parameter", 1) == FHT_E_UNSUPPORTED, "refuses an unknown parameter");
  check(ume->set_param("threads", 9) == FHT_E_ARG, "refuses an out-of-range value");
  check(ume->set_param("hand_scale", 0.3) == FHT_E_ARG, "refuses a hand scale below 0.6");
  check(ume->set_param("views_mask", double(1u << rig.num_cameras)) == FHT_E_ARG, "refuses cameras the rig lacks");
  const std::string precision = env("FHT_UMETRACK_PRECISION", "fp16");
  check(ume->set_param("precision", precision == "fp32" ? 0 : 1) == FHT_OK, "takes the precision");
  check(ume->set_param("threads", std::atoi(env("FHT_UMETRACK_THREADS", "4").c_str())) == FHT_OK, "takes threads");
  const std::string backbone = env("FHT_UMETRACK_BACKBONE");
  if (!backbone.empty())
    check(ume->set_param("backbone", backbone == "ncnn" ? 1 : 0) == FHT_OK, "takes the backbone " + backbone);

  const BackendLibrary* mlib = load_backend_library(mercury_lib, &error);
  check(mlib != nullptr, "Mercury loads: " + error);
  if (!mlib) return 1;
  auto mercury = BackendInstance::create(*mlib, host, rig, mercury_manifest, &error);
  check(mercury != nullptr, "Mercury creates: " + error);
  if (!mercury) return 1;
  for (const auto& [k, v] : {std::pair<const char*, double>{"views_mask", double(slam_mask)},
                             {"acquisition_rotation", 1}, {"crop_roll_degrees", 270}})
    check(mercury->set_param(k, v) == FHT_OK, std::string("Mercury takes ") + k);

  struct Totals {
    int sets = 0, mercury_hands = 0, ume_hands = 0, both = 0, ume_only = 0, unsure = 0, seeds = 0, errors = 0;
    std::vector<double> wrist_mm, knuckle_mm, tip_mm, ms;
  } t;
  uint32_t ume_state[2] = {FHT_HAND_NONE, FHT_HAND_NONE};
  FrameSet set;
  bool reset_checked = false, pause_checked = false;
  int64_t previous_t = 0;
  while (t.sets < max_sets && source->next(set)) {
    ++t.sets;
    if (previous_t && (set.t_ns <= previous_t || set.t_ns - previous_t > 250'000'000))
      std::printf("  set %d: %.0f ms after the previous one (a gap in the recording)\n", t.sets,
                  double(set.t_ns - previous_t) * 1e-6);
    previous_t = set.t_ns;
    fht_frame_out m{};
    if (mercury->process(frame_in(set, nullptr, 0), m) != FHT_OK) {
      ++t.errors;
      continue;
    }
    fht_seed seeds[2]{};
    bool any_seed = false;
    for (int h = 0; h < 2; ++h) {
      if (m.hands[h].state != FHT_HAND_TRACKED || tracking(ume_state[h])) continue;
      seeds[h].valid = 1;
      seeds[h].confidence = m.hands[h].hand_confidence;
      for (int j = 0; j < FHT_JOINTS; ++j) seeds[h].head_from_joint[j] = m.hands[h].joints[j].head_from_joint;
      any_seed = true;
      ++t.seeds;
    }
    const uint32_t paused = (!pause_checked && t.sets == max_sets / 2 && tracking(ume_state[0])) ? 1u : 0u;
    fht_frame_out u{};
    const int64_t start = now_ns();
    const int32_t rc = ume->process(frame_in(set, any_seed ? seeds : nullptr, paused), u);
    const double ms = double(now_ns() - start) * 1e-6;
    if (rc != FHT_OK) {
      ++t.errors;
      if (t.errors < 4) std::printf("  process failed: %s\n", ume->last_error().c_str());
      continue;
    }
    if (paused) {
      check(u.hands[0].state == FHT_HAND_NONE && u.hands[0].reason == FHT_REASON_PAUSED, "a paused hand is none, paused");
      pause_checked = true;
    }
    bool any_ume = false;
    for (int h = 0; h < 2; ++h) {
      const fht_hand& a = m.hands[h];
      const fht_hand& b = u.hands[h];
      ume_state[h] = b.state;
      const bool mt = a.state == FHT_HAND_TRACKED, ut = tracking(b.state);
      t.mercury_hands += mt;
      t.ume_hands += ut;
      t.unsure += b.state == FHT_HAND_UNSURE;
      t.ume_only += ut && !mt;
      any_ume = any_ume || ut;
      if (ut) {
        bool finite = true;
        for (const auto& j : b.joints)
          for (int k = 0; k < 3; ++k) finite = finite && std::isfinite(j.head_from_joint.p[k]);
        if (!finite) check(false, "joints are finite");
        if (seeds[h].valid) check(b.flags & FHT_HAND_DISCONTINUITY, "a seeded hand starts with a discontinuity");
      }
      if (mt && ut) {
        ++t.both;
        t.wrist_mm.push_back(distance(a.joints[1].head_from_joint, b.joints[1].head_from_joint) * 1000);
        t.knuckle_mm.push_back(distance(a.joints[12].head_from_joint, b.joints[12].head_from_joint) * 1000);
        t.tip_mm.push_back(distance(a.joints[10].head_from_joint, b.joints[10].head_from_joint) * 1000);
      }
    }
    if (any_ume) t.ms.push_back(ms);
    if (!reset_checked && t.sets > max_sets / 3 && (tracking(ume_state[0]) || tracking(ume_state[1]))) {
      check(ume->reset(3) == FHT_OK, "resets");
      FrameSet next;
      if (source->next(next)) {
        ++t.sets;
        fht_frame_out after{};
        check(ume->process(frame_in(next, nullptr, 0), after) == FHT_OK, "processes after a reset");
        check(!tracking(after.hands[0].state) && !tracking(after.hands[1].state), "no hands after a reset");
        ume_state[0] = after.hands[0].state;
        ume_state[1] = after.hands[1].state;
        fht_frame_out unused{};
        mercury->process(frame_in(next, nullptr, 0), unused);
      }
      reset_checked = true;
    }
  }
  check(t.errors == 0, "every set processed");
  check(reset_checked, "the reset was exercised");

  json::Value stats = json::Value::parse(ume->stats_json(), &error);
  check(stats.is_object() && stats["sets"].as_int() > 0, "reports stats as JSON");
  std::printf("%d sets; hands tracked: Mercury %d, UmeTrack %d (unsure %d), both %d, UmeTrack only %d; %d seeds\n",
              t.sets, t.mercury_hands, t.ume_hands, t.unsure, t.both, t.ume_only, t.seeds);
  std::printf("UmeTrack vs Mercury, median / p95: wrist %.1f / %.1f mm, middle knuckle %.1f / %.1f mm, index tip "
              "%.1f / %.1f mm\n",
              percentile(t.wrist_mm, 0.5), percentile(t.wrist_mm, 0.95), percentile(t.knuckle_mm, 0.5),
              percentile(t.knuckle_mm, 0.95), percentile(t.tip_mm, 0.5), percentile(t.tip_mm, 0.95));
  std::printf("UmeTrack ms per set with hands (%s): p50 %.1f, p95 %.1f, max %.1f\n", precision.c_str(),
              percentile(t.ms, 0.5), percentile(t.ms, 0.95), percentile(t.ms, 1.0));
  std::printf("stats: %s\n", ume->stats_json().c_str());
  check(t.mercury_hands > 0 && t.ume_hands > 0, "both trackers saw hands");
  check(t.both > 0.8 * t.mercury_hands, "UmeTrack follows at least 80% of the hands Mercury tracks");
  check(percentile(t.knuckle_mm, 0.5) < 30, "the trackers agree on the middle knuckle within 3 cm (median)");
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
