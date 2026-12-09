// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "fht/fht_backend.h"
#include "hybrid.h"
#include "json.h"
#include "ports.h"

using namespace fht;

namespace {

int g_checks = 0, g_failures = 0;

#define CHECK(cond)                                                                \
  do {                                                                             \
    ++g_checks;                                                                    \
    if (!(cond)) {                                                                 \
      ++g_failures;                                                                \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
    }                                                                              \
  } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::fabs(double(a) - double(b)) <= (eps))

constexpr int64_t kPeriod = 30'000'000;

fht_hand hand_at(uint32_t state, double x, double y, double z, float confidence = 0.9f) {
  fht_hand h{};
  h.state = state;
  h.hand_confidence = confidence;
  for (int j = 0; j < FHT_JOINTS; ++j) {
    fht_pose& p = h.joints[j].head_from_joint;
    const int k = j == 1 ? 0 : j;
    p.p[0] = float(x);
    p.p[1] = float(y + 0.004 * k);
    p.p[2] = float(z - 0.006 * k);
    p.q[3] = 1;
    h.joints[j].confidence = confidence;
  }
  return h;
}

const float* wrist(const fht_hand& h) { return h.joints[1].head_from_joint.p; }

struct Fake : public Tracker {
  fht_backend_info info_{};
  std::string name;
  std::function<void(int set, const fht_frame_in& in, fht_frame_out& out)> script;
  int sets = 0;
  std::vector<uint32_t> resets;
  std::vector<std::pair<std::string, double>> params;
  std::vector<int> seeded_sets[FHT_HANDS];
  uint32_t last_paused = 0;
  bool active[FHT_HANDS] = {false, false};
  fht_hand followed[FHT_HANDS];

  Fake(const char* id, uint32_t caps) : name(id) {
    info_.struct_size = sizeof info_;
    info_.abi_major = FHT_ABI_MAJOR;
    info_.id = id;
    info_.display_name = id;
    info_.version = "test";
    info_.spdx_license = "MIT";
    info_.caps = caps;
    info_.max_views = 4;
  }
  const fht_backend_info& info() const override { return info_; }
  int32_t process(const fht_frame_in& in, fht_frame_out& out) override {
    clear_frame_out(out, in.t_ns);
    last_paused = in.paused_mask;
    const int set = int((in.t_ns - 1'000'000'000) / kPeriod);
    for (int h = 0; h < FHT_HANDS; ++h) {
      if (in.paused_mask & (1u << h)) active[h] = false;
      if (in.seeds && in.seeds[h].valid) {
        seeded_sets[h].push_back(set);
        active[h] = true;
        followed[h] = hand_at(FHT_HAND_TRACKED, in.seeds[h].head_from_joint[1].p[0],
                              in.seeds[h].head_from_joint[1].p[1], in.seeds[h].head_from_joint[1].p[2]);
        followed[h].flags = FHT_HAND_DISCONTINUITY;
      }
      if (active[h]) {
        out.hands[h] = followed[h];
        followed[h].flags = 0;
      }
    }
    if (script) script(set, in, out);
    for (int h = 0; h < FHT_HANDS; ++h)
      if (out.hands[h].state == FHT_HAND_LOST || out.hands[h].state == FHT_HAND_NONE) active[h] = false;
    ++sets;
    return FHT_OK;
  }
  int32_t reset(uint32_t mask) override {
    resets.push_back(mask);
    for (int h = 0; h < FHT_HANDS; ++h)
      if (mask & (1u << h)) active[h] = false;
    return FHT_OK;
  }
  int32_t set_param(const std::string& key, double value) override {
    if (key == "bad") return FHT_E_UNSUPPORTED;
    params.emplace_back(key, value);
    return FHT_OK;
  }
  std::string describe_params() override {
    return "[{\"name\":\"" + name + "_param\",\"min\":0,\"max\":1,\"default\":0,\"live\":true}]";
  }
  std::string stats_json() override { return "{\"sets\":" + std::to_string(sets) + "}"; }
  std::string last_error() const override { return "fake error"; }
};

struct Rig {
  Fake* finder;
  Fake* tracker;
  std::unique_ptr<HybridTracker> hybrid;
  int set = 0;
  bool head_valid = false;
  fht_pose head{};
  uint32_t paused = 0;

  explicit Rig(HybridOptions options = {}) {
    auto f = std::make_unique<Fake>("finder", FHT_CAP_DETECT | FHT_CAP_JOINT_CONFIDENCE);
    auto t = std::make_unique<Fake>("tracker", FHT_CAP_NEEDS_SEED | FHT_CAP_HEAD_POSE | FHT_CAP_SCALE);
    finder = f.get();
    tracker = t.get();
    hybrid = std::make_unique<HybridTracker>(std::move(f), std::move(t), "finder-model", options);
    head.q[3] = 1;
  }
  fht_frame_out step() {
    fht_frame_in in{};
    in.struct_size = sizeof in;
    in.t_ns = 1'000'000'000 + int64_t(set) * kPeriod;
    in.head_valid = head_valid;
    in.world_from_head = head;
    in.paused_mask = paused;
    fht_frame_out out{};
    CHECK(hybrid->process(in, out) == FHT_OK);
    ++set;
    return out;
  }
};

bool shown(const fht_hand& h) { return h.state == FHT_HAND_TRACKED || h.state == FHT_HAND_UNSURE; }

void test_seed_and_track() {
  Rig r;
  r.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set >= 2) out.hands[0] = hand_at(FHT_HAND_TRACKED, -0.1, -0.2, -0.4);
    if (set >= 4) out.hands[1] = hand_at(FHT_HAND_TRACKED, 0.1, -0.2, -0.4);
    if (set == 1) out.hands[0].state = FHT_HAND_ACQUIRING;
  };
  fht_frame_out o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_NONE && o.hands[1].state == FHT_HAND_NONE);
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_ACQUIRING);
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED && (o.hands[0].flags & FHT_HAND_DISCONTINUITY));
  CHECK(r.tracker->seeded_sets[0].size() == 1 && r.tracker->seeded_sets[0][0] == 2);
  CHECK(r.hybrid->phase(0) == HybridTracker::Phase::Track);
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED && !(o.hands[0].flags & FHT_HAND_DISCONTINUITY));
  CHECK(r.tracker->seeded_sets[0].size() == 1);
  for (int i = 0; i < 3; ++i) o = r.step();
  CHECK(shown(o.hands[0]) && shown(o.hands[1]));
  CHECK(r.tracker->seeded_sets[1].size() == 1 && r.tracker->seeded_sets[1][0] == 4);
  CHECK(r.finder->sets == 5);
  const fht_backend_info& i = r.hybrid->info();
  CHECK(std::string(i.id) == "tracker" && (i.caps & FHT_CAP_DETECT) && !(i.caps & FHT_CAP_NEEDS_SEED));
  CHECK(std::string(i.display_name) == "tracker with finder-model");
}

void test_presence_pacing() {
  HybridOptions opt;
  opt.presence_every = 10;
  opt.presence_sets = 2;
  Rig r(opt);
  r.finder->script = [](int, const fht_frame_in&, fht_frame_out& out) {
    out.hands[0] = hand_at(FHT_HAND_TRACKED, -0.1, -0.2, -0.4);
    out.hands[1] = hand_at(FHT_HAND_TRACKED, 0.1, -0.2, -0.4);
  };
  r.step();
  const int before = r.finder->sets;
  for (int i = 0; i < 41; ++i) r.step();
  CHECK(before == 1);
  CHECK(r.finder->sets - before == 8);
  CHECK(r.tracker->seeded_sets[0].size() == 1 && r.tracker->seeded_sets[1].size() == 1);
  HybridOptions slow;
  slow.search_every = 3;
  Rig s(slow);
  for (int i = 0; i < 9; ++i) s.step();
  CHECK(s.finder->sets == 3);
}

void test_seed_rules() {
  struct Case {
    double x, y, z;
    uint32_t reason;
    const char* what;
  } cases[] = {{0, -0.2, -0.95, FHT_REASON_TOO_FAR, "too far"},
               {0, -0.1, 0.1, FHT_REASON_IMPLAUSIBLE, "behind the face"}};
  for (const auto& c : cases) {
    Rig r;
    r.finder->script = [&](int, const fht_frame_in&, fht_frame_out& out) {
      out.hands[0] = hand_at(FHT_HAND_TRACKED, c.x, c.y, c.z);
    };
    const fht_frame_out o = r.step();
    CHECK(o.hands[0].state == FHT_HAND_NONE && o.hands[0].reason == c.reason);
    CHECK(r.tracker->seeded_sets[0].empty());
  }
  {
    Rig r;
    r.finder->script = [](int, const fht_frame_in&, fht_frame_out& out) {
      out.hands[0] = hand_at(FHT_HAND_TRACKED, 0, -0.2, -0.4);
      for (auto& j : out.hands[0].joints) j.head_from_joint = out.hands[0].joints[1].head_from_joint;
    };
    CHECK(r.step().hands[0].reason == FHT_REASON_IMPLAUSIBLE && r.tracker->seeded_sets[0].empty());
  }
  {
    Rig r;
    r.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
      out.hands[0] = hand_at(FHT_HAND_TRACKED, -0.1, -0.2, -0.4);
      if (set >= 1) out.hands[1] = hand_at(FHT_HAND_TRACKED, -0.08, -0.2, -0.4);
    };
    r.step();
    const fht_frame_out o = r.step();
    CHECK(shown(o.hands[0]) && !shown(o.hands[1]) && r.tracker->seeded_sets[1].empty());
    CHECK(json::Value::parse(r.hybrid->stats_json())["hybrid"]["seeds_rejected"]["other_hand"].as_int() == 1);
  }
}

void test_bridge() {
  Rig r;
  r.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set == 0) out.hands[0] = hand_at(FHT_HAND_TRACKED, 0, -0.2, -0.4);
  };
  r.tracker->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (out.hands[0].state != FHT_HAND_TRACKED) return;
    const uint32_t flags = out.hands[0].flags;
    out.hands[0] = hand_at(set >= 12 ? FHT_HAND_UNSURE : FHT_HAND_TRACKED, 0.01 * set, -0.2, -0.4);
    out.hands[0].flags = flags;
  };
  fht_frame_out o;
  for (int i = 0; i < 12; ++i) o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED);
  CHECK_NEAR(wrist(o.hands[0])[0], 0.11, 1e-6);
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_UNSURE && o.hands[0].reason == FHT_REASON_LOW_CONFIDENCE);
  CHECK(r.hybrid->phase(0) == HybridTracker::Phase::Bridge);
  CHECK_NEAR(wrist(o.hands[0])[0], 0.12, 0.002);
  o = r.step();
  CHECK_NEAR(wrist(o.hands[0])[0], 0.13, 0.003);
  for (int i = 0; i < 3; ++i) o = r.step();
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_UNSURE);
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_LOST && o.hands[0].reason == FHT_REASON_LOW_CONFIDENCE);
  CHECK(!r.tracker->resets.empty() && r.tracker->resets.back() == 1u);
  CHECK(r.hybrid->phase(0) == HybridTracker::Phase::Search);

  Rig q;
  q.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set == 0) out.hands[0] = hand_at(FHT_HAND_TRACKED, 0, -0.2, -0.4);
  };
  q.tracker->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (out.hands[0].state != FHT_HAND_TRACKED) return;
    const uint32_t flags = out.hands[0].flags;
    out.hands[0] = hand_at(set == 8 || set == 9 ? FHT_HAND_UNSURE : FHT_HAND_TRACKED, 0, -0.2, -0.4);
    out.hands[0].flags = flags;
  };
  for (int i = 0; i < 10; ++i) o = q.step();
  CHECK(o.hands[0].state == FHT_HAND_UNSURE);
  o = q.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED && !(o.hands[0].flags & FHT_HAND_DISCONTINUITY));
  CHECK(json::Value::parse(q.hybrid->stats_json())["hybrid"]["rejoined"].as_int() == 1);

  HybridOptions opt;
  opt.false_find_frames = 1;
  Rig s(opt);
  s.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set == 0) out.hands[0] = hand_at(FHT_HAND_TRACKED, 0, -0.2, -0.4);
  };
  s.tracker->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (out.hands[0].state == FHT_HAND_TRACKED && set >= 2) out.hands[0].state = FHT_HAND_UNSURE;
  };
  for (int i = 0; i < 4; ++i) o = s.step();
  CHECK(o.hands[0].state == FHT_HAND_UNSURE);
  s.step();
  o = s.step();
  CHECK(o.hands[0].state == FHT_HAND_LOST);
}

void test_bridge_with_head_motion() {
  Rig r;
  r.head_valid = true;
  r.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set == 0) out.hands[0] = hand_at(FHT_HAND_TRACKED, 0, -0.2, -0.4);
  };
  r.tracker->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (out.hands[0].state == FHT_HAND_TRACKED && set >= 6) out.hands[0].state = FHT_HAND_UNSURE;
  };
  for (int i = 0; i < 6; ++i) r.step();
  r.head.q[1] = float(std::sin(M_PI / 4));
  r.head.q[3] = float(std::cos(M_PI / 4));
  const fht_frame_out o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_UNSURE);
  CHECK_NEAR(wrist(o.hands[0])[0], 0.4, 1e-4);
  CHECK_NEAR(wrist(o.hands[0])[2], 0.0, 1e-4);
  const float* q = o.hands[0].joints[1].head_from_joint.q;
  CHECK_NEAR(std::fabs(q[1]), std::sin(M_PI / 4), 1e-4);
}

void test_false_find_rest() {
  HybridOptions no_hand_back;
  no_hand_back.hand_back = 0;
  Rig r(no_hand_back);
  r.finder->script = [](int, const fht_frame_in&, fht_frame_out& out) {
    out.hands[0] = hand_at(FHT_HAND_TRACKED, 0.05, -0.2, -0.4);
  };
  r.tracker->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (out.hands[0].state == FHT_HAND_TRACKED && set == 2) {
      out.hands[0] = fht_hand{};
      out.hands[0].state = FHT_HAND_LOST;
      out.hands[0].reason = FHT_REASON_OUT_OF_VIEW;
    }
  };
  fht_frame_out o;
  for (int i = 0; i < 3; ++i) o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_LOST && o.hands[0].reason == FHT_REASON_OUT_OF_VIEW);
  o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_NONE && o.hands[0].reason == FHT_REASON_NOT_A_HAND);
  CHECK(r.tracker->seeded_sets[0].size() == 1);
  for (int i = 4; i < 52; ++i) r.step();
  CHECK(r.tracker->seeded_sets[0].size() == 1);
  r.step();
  CHECK(r.tracker->seeded_sets[0].size() == 2 && r.tracker->seeded_sets[0].back() == 52);

  Rig b;
  b.finder->script = r.finder->script;
  b.tracker->script = r.tracker->script;
  for (int i = 0; i < 3; ++i) o = b.step();
  CHECK(o.hands[0].state == FHT_HAND_LOST);
  o = b.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED && (o.hands[0].flags & FHT_HAND_DISCONTINUITY));
  CHECK_NEAR(wrist(o.hands[0])[0], 0.05, 1e-6);
  o = b.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED && !(o.hands[0].flags & FHT_HAND_DISCONTINUITY));
  for (int i = 5; i < 52; ++i) o = b.step();
  CHECK(o.hands[0].state == FHT_HAND_TRACKED && b.tracker->seeded_sets[0].size() == 1);
  o = b.step();
  CHECK(b.tracker->seeded_sets[0].size() == 2 && (o.hands[0].flags & FHT_HAND_DISCONTINUITY));
  CHECK(b.hybrid->phase(0) == HybridTracker::Phase::Track);
  CHECK(json::Value::parse(b.hybrid->stats_json())["hybrid"]["handed_back"].as_int() == 49);
}

void test_strayed_and_swapped() {
  HybridOptions opt;
  opt.presence_every = 5;
  opt.presence_sets = 3;
  Rig r(opt);
  r.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    out.hands[0] = hand_at(FHT_HAND_TRACKED, set >= 10 ? 0.1 : -0.1, set >= 10 ? 0.0 : -0.2, -0.4);
    out.hands[1] = hand_at(FHT_HAND_TRACKED, 0.25, -0.2, -0.4);
  };
  fht_frame_out o;
  bool lost = false;
  int lost_set = -1;
  for (int i = 0; i < 25 && !lost; ++i) {
    o = r.step();
    if (o.hands[0].state == FHT_HAND_LOST) lost = true, lost_set = i;
  }
  CHECK(lost && o.hands[0].reason == FHT_REASON_IMPLAUSIBLE);
  CHECK(lost_set == 17);
  o = r.step();
  CHECK(shown(o.hands[0]) && r.tracker->seeded_sets[0].size() == 2);
  CHECK_NEAR(wrist(o.hands[0])[0], 0.1, 1e-6);

  Rig s(opt);
  s.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    out.hands[0] = hand_at(FHT_HAND_TRACKED, set >= 3 ? 0.25 : -0.1, -0.2, -0.4);
    out.hands[1] = hand_at(FHT_HAND_TRACKED, 0.25, -0.2, -0.4);
  };
  for (int i = 0; i < 30; ++i) o = s.step();
  CHECK(shown(o.hands[0]) && s.tracker->seeded_sets[0].size() == 1);
}

void test_same_hand() {
  Rig r;
  r.finder->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set == 0) out.hands[0] = hand_at(FHT_HAND_TRACKED, -0.1, -0.2, -0.4);
    if (set == 3) out.hands[1] = hand_at(FHT_HAND_TRACKED, 0.1, -0.2, -0.4);
  };
  r.tracker->script = [](int set, const fht_frame_in&, fht_frame_out& out) {
    if (set >= 5 && out.hands[1].state == FHT_HAND_TRACKED) {
      out.hands[1] = hand_at(FHT_HAND_TRACKED, -0.09, -0.2, -0.4);
    }
  };
  fht_frame_out o;
  for (int i = 0; i < 6; ++i) o = r.step();
  CHECK(shown(o.hands[0]) && o.hands[1].state == FHT_HAND_LOST);
  CHECK(r.tracker->resets.back() == 2u);
}

void test_paused_and_params() {
  Rig r;
  r.finder->script = [](int, const fht_frame_in&, fht_frame_out& out) {
    out.hands[0] = hand_at(FHT_HAND_TRACKED, -0.1, -0.2, -0.4);
  };
  r.step();
  r.paused = 1;
  fht_frame_out o = r.step();
  CHECK(o.hands[0].state == FHT_HAND_NONE && o.hands[0].reason == FHT_REASON_PAUSED);
  CHECK(r.tracker->last_paused == 1 && r.hybrid->phase(0) == HybridTracker::Phase::Search);
  r.paused = 0;
  o = r.step();
  CHECK(shown(o.hands[0]) && r.tracker->seeded_sets[0].size() == 2);

  CHECK(r.hybrid->set_param("hybrid.bridge_ms", 200) == FHT_OK && r.hybrid->options().bridge_ms == 200);
  CHECK(r.hybrid->set_param("hybrid.search_every", 2.5) == FHT_E_ARG);
  CHECK(r.hybrid->set_param("hybrid.bridge_ms", 5000) == FHT_E_ARG);
  CHECK(r.hybrid->set_param("hybrid.nope", 1) == FHT_E_UNSUPPORTED);
  CHECK(r.hybrid->set_param("finder.crop_roll_degrees", 270) == FHT_OK);
  CHECK(r.finder->params.back().first == "crop_roll_degrees");
  CHECK(r.hybrid->set_param("velocity_lead", 0.5) == FHT_OK && r.tracker->params.back().first == "velocity_lead");
  CHECK(r.hybrid->set_param("bad", 1) == FHT_E_UNSUPPORTED && r.hybrid->last_error() == "fake error");
  const json::Value params = json::Value::parse(r.hybrid->describe_params());
  bool tracker_param = false, finder_param = false, hybrid_param = false;
  for (const auto& p : params.items()) {
    tracker_param = tracker_param || p["name"].as_string() == "tracker_param";
    finder_param = finder_param || p["name"].as_string() == "finder.finder_param";
    hybrid_param = hybrid_param || (p["name"].as_string() == "hybrid.bridge_ms" && p["default"].as_number() == 150);
  }
  CHECK(tracker_param && finder_param && hybrid_param);
  const json::Value stats = json::Value::parse(r.hybrid->stats_json());
  CHECK(stats["finder_model"].as_string() == "finder-model" && stats["tracker"]["sets"].as_int() == 3);
  CHECK(r.hybrid->reset(3) == FHT_OK && r.tracker->resets.back() == 3u && r.finder->resets.back() == 3u);
}

}

int main() {
  struct Test {
    const char* name;
    void (*fn)();
  } tests[] = {{"seed and track", test_seed_and_track},
               {"presence pacing", test_presence_pacing},
               {"seed rules", test_seed_rules},
               {"bridge", test_bridge},
               {"bridge with head motion", test_bridge_with_head_motion},
               {"false find rest", test_false_find_rest},
               {"strayed and swapped", test_strayed_and_swapped},
               {"same hand", test_same_hand},
               {"paused and params", test_paused_and_params}};
  for (const auto& t : tests) {
    const int before = g_failures;
    t.fn();
    std::printf("%s %s\n", g_failures == before ? "ok  " : "FAIL", t.name);
  }
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
