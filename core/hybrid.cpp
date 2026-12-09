// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include "hybrid.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "json.h"

namespace fht {

namespace {

constexpr int kWrist = 1;

void identity(double* m) {
  for (int i = 0; i < 16; ++i) m[i] = i % 5 == 0 ? 1.0 : 0.0;
}

void pose_matrix(const fht_pose& p, double* m) {
  double x = p.q[0], y = p.q[1], z = p.q[2], w = p.q[3];
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  if (n > 0) x /= n, y /= n, z /= n, w /= n;
  const double r[16] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),     double(p.p[0]),
                        2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),     double(p.p[1]),
                        2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y), double(p.p[2]),
                        0,                       0,                       0,                       1};
  std::memcpy(m, r, sizeof r);
}

void invert_rigid(const double* m, double* out) {
  identity(out);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out[i * 4 + j] = m[j * 4 + i];
  for (int i = 0; i < 3; ++i) out[i * 4 + 3] = -(out[i * 4] * m[3] + out[i * 4 + 1] * m[7] + out[i * 4 + 2] * m[11]);
}

void mul(const double* a, const double* b, double* out) {
  double r[16];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
      r[i * 4 + j] = s;
    }
  std::memcpy(out, r, sizeof r);
}

void apply(const double* m, const float* p, double* out) {
  for (int i = 0; i < 3; ++i) out[i] = m[i * 4] * p[0] + m[i * 4 + 1] * p[1] + m[i * 4 + 2] * p[2] + m[i * 4 + 3];
}

void rotation_quat(const double* m, double* q) {
  const double m00 = m[0], m01 = m[1], m02 = m[2], m10 = m[4], m11 = m[5], m12 = m[6], m20 = m[8], m21 = m[9],
               m22 = m[10];
  const double tr = m00 + m11 + m22;
  if (tr > 0) {
    const double s = std::sqrt(tr + 1.0) * 2;
    q[0] = (m21 - m12) / s, q[1] = (m02 - m20) / s, q[2] = (m10 - m01) / s, q[3] = 0.25 * s;
  } else if (m00 > m11 && m00 > m22) {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m00 - m11 - m22)) * 2;
    q[0] = 0.25 * s, q[1] = (m01 + m10) / s, q[2] = (m02 + m20) / s, q[3] = (m21 - m12) / s;
  } else if (m11 > m22) {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m11 - m00 - m22)) * 2;
    q[0] = (m01 + m10) / s, q[1] = 0.25 * s, q[2] = (m12 + m21) / s, q[3] = (m02 - m20) / s;
  } else {
    const double s = std::sqrt(std::fmax(1e-12, 1.0 + m22 - m00 - m11)) * 2;
    q[0] = (m02 + m20) / s, q[1] = (m12 + m21) / s, q[2] = 0.25 * s, q[3] = (m10 - m01) / s;
  }
}

void quat_mul(const double* a, const float* b, float* out) {
  const double r[4] = {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                       a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                       a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
                       a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
  const double n = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
  for (int i = 0; i < 4; ++i) out[i] = float(r[i] / n);
}

double distance(const float* a, const float* b) {
  return std::sqrt(double(a[0] - b[0]) * (a[0] - b[0]) + double(a[1] - b[1]) * (a[1] - b[1]) +
                   double(a[2] - b[2]) * (a[2] - b[2]));
}

double distance(const double* a, const double* b) {
  return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

bool shown(uint32_t state) { return state == FHT_HAND_TRACKED || state == FHT_HAND_UNSURE; }

const float* wrist_of(const fht_hand& h) { return h.joints[kWrist].head_from_joint.p; }

struct Point {
  float p[3];
};
Point center_of(const fht_hand& h) {
  Point c{};
  for (int j : {7, 12, 17, 22})
    for (int i = 0; i < 3; ++i) c.p[i] += h.joints[j].head_from_joint.p[i] / 4;
  return c;
}

struct OptionSpec {
  const char* name;
  double min, max;
  double HybridOptions::*number;
  int HybridOptions::*whole;
};

const OptionSpec kOptions[] = {
    {"max_wrist_distance_m", 0.2, 3, &HybridOptions::max_wrist_distance_m, nullptr},
    {"behind_face_m", -0.2, 0.5, &HybridOptions::behind_face_m, nullptr},
    {"min_span_m", 0, 0.3, &HybridOptions::min_span_m, nullptr},
    {"max_span_m", 0.1, 1, &HybridOptions::max_span_m, nullptr},
    {"duplicate_m", 0, 0.3, &HybridOptions::duplicate_m, nullptr},
    {"rest_s", 0, 10, &HybridOptions::rest_s, nullptr},
    {"rest_radius_m", 0, 0.5, &HybridOptions::rest_radius_m, nullptr},
    {"false_find_frames", 0, 60, nullptr, &HybridOptions::false_find_frames},
    {"bridge_ms", 0, 1000, &HybridOptions::bridge_ms, nullptr},
    {"bridge_full_after", 1, 60, nullptr, &HybridOptions::bridge_full_after},
    {"rejoin_jump_m", 0, 1, &HybridOptions::rejoin_jump_m, nullptr},
    {"hand_back", 0, 1, nullptr, &HybridOptions::hand_back},
    {"search_every", 1, 30, nullptr, &HybridOptions::search_every},
    {"presence_every", 0, 3000, nullptr, &HybridOptions::presence_every},
    {"presence_sets", 1, 60, nullptr, &HybridOptions::presence_sets},
    {"strayed_m", 0.01, 1, &HybridOptions::strayed_m, nullptr},
    {"strayed_checks", 1, 60, nullptr, &HybridOptions::strayed_checks},
    {"same_hand_new_m", 0, 0.3, &HybridOptions::same_hand_new_m, nullptr},
    {"same_hand_m", 0, 0.3, &HybridOptions::same_hand_m, nullptr},
    {"established_frames", 0, 600, nullptr, &HybridOptions::established_frames},
};

}

HybridTracker::HybridTracker(std::unique_ptr<Tracker> finder, std::unique_ptr<Tracker> tracker,
                             std::string finder_name, HybridOptions options)
    : finder_(std::move(finder)), tracker_(std::move(tracker)), finder_name_(std::move(finder_name)),
      options_(options) {
  const fht_backend_info& ti = tracker_->info();
  display_name_ = std::string(ti.display_name ? ti.display_name : ti.id) + " with " + finder_name_;
  info_ = ti;
  info_.struct_size = sizeof info_;
  info_.display_name = display_name_.c_str();
  info_.caps = (ti.caps & ~uint32_t(FHT_CAP_NEEDS_SEED | FHT_CAP_ACCEPTS_SEED)) | FHT_CAP_DETECT;
}

uint32_t HybridTracker::check_seed(const fht_hand& find, int h, const double* world_from_head, bool world,
                                   int64_t t) const {
  const float* w = wrist_of(find);
  double span = 0;
  for (const auto& j : find.joints) {
    const float* p = j.head_from_joint.p;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return FHT_REASON_IMPLAUSIBLE;
    span = std::max(span, distance(p, w));
  }
  const double reach = std::sqrt(double(w[0]) * w[0] + double(w[1]) * w[1] + double(w[2]) * w[2]);
  if (reach > options_.max_wrist_distance_m) return FHT_REASON_TOO_FAR;
  if (w[2] > options_.behind_face_m || span < options_.min_span_m || span > options_.max_span_m)
    return FHT_REASON_IMPLAUSIBLE;
  const Hand& other = hands_[1 - h];
  const Point c = center_of(find);
  if (other.phase != Phase::Search && distance(c.p, center_of(other.last_report).p) < options_.duplicate_m)
    return FHT_REASON_IMPLAUSIBLE;
  double p[3];
  apply(world_from_head, c.p, p);
  for (const RestSpot& r : rest_)
    if (r.world == world && r.until_t > t && distance(p, r.p) < options_.rest_radius_m) return FHT_REASON_NOT_A_HAND;
  return FHT_REASON_NONE;
}

void HybridTracker::to_search(int h, bool reset_tracker) {
  hands_[h] = Hand{};
  if (reset_tracker) tracker_->reset(1u << h);
}

void HybridTracker::rest_spot(const Hand& hand, int64_t t) {
  RestSpot r{};
  std::memcpy(r.p, hand.seed_center, sizeof r.p);
  r.world = hand.seed_world;
  r.until_t = t + int64_t(options_.rest_s * 1e9);
  rest_.push_back(r);
}

void HybridTracker::remember_good(Hand& hand, const fht_hand& report, const double* world_from_head, bool world,
                                  int64_t t) {
  double w[3];
  apply(world_from_head, wrist_of(report), w);
  const double dt = double(t - hand.last_good_t) * 1e-9;
  if (hand.has_velocity_sample && hand.last_good_world == world && dt > 0.005 && dt < 0.2) {
    double raw[3], speed = 0;
    for (int i = 0; i < 3; ++i) raw[i] = (w[i] - hand.last_wrist[i]) / dt, speed += raw[i] * raw[i];
    speed = std::sqrt(speed);
    for (int i = 0; i < 3; ++i) {
      if (speed > 3.0) raw[i] *= 3.0 / speed;
      hand.velocity[i] += (raw[i] - hand.velocity[i]) * 0.6;
    }
  } else {
    hand.velocity[0] = hand.velocity[1] = hand.velocity[2] = 0;
  }
  std::memcpy(hand.last_wrist, w, sizeof w);
  hand.has_velocity_sample = true;
  hand.last_good = report;
  hand.last_good_t = t;
  hand.last_good_world = world;
  std::memcpy(hand.world_from_head, world_from_head, sizeof hand.world_from_head);
}

void HybridTracker::bridged(const Hand& hand, const double* world_from_head, bool world, int64_t t,
                            fht_hand& out) const {
  out = hand.last_good;
  out.state = FHT_HAND_UNSURE;
  out.reason = FHT_REASON_LOW_CONFIDENCE;
  out.flags = 0;
  out.views_used_mask = 0;
  const double elapsed_ms = double(t - hand.bridge_start_t) * 1e-6;
  if (out.hand_confidence > 0 && hand.bridge_window_ms > 0)
    out.hand_confidence *= float(std::max(0.0, 1.0 - elapsed_ms / hand.bridge_window_ms));
  const double dt = std::min(double(t - hand.last_good_t) * 1e-9, 0.2);
  double then_from_head[16], now_from_world[16], now_from_then[16], q[4];
  const bool same_frame = hand.last_good_world == world;
  if (same_frame) {
    std::memcpy(then_from_head, hand.world_from_head, sizeof then_from_head);
    invert_rigid(world_from_head, now_from_world);
  } else {
    identity(then_from_head);
    identity(now_from_world);
  }
  mul(now_from_world, then_from_head, now_from_then);
  rotation_quat(now_from_then, q);
  for (auto& j : out.joints) {
    double p[3];
    apply(then_from_head, j.head_from_joint.p, p);
    if (same_frame)
      for (int i = 0; i < 3; ++i) p[i] += hand.velocity[i] * dt;
    const float pf[3] = {float(p[0]), float(p[1]), float(p[2])};
    double now[3];
    apply(now_from_world, pf, now);
    for (int i = 0; i < 3; ++i) j.head_from_joint.p[i] = float(now[i]);
    const float qj[4] = {j.head_from_joint.q[0], j.head_from_joint.q[1], j.head_from_joint.q[2],
                         j.head_from_joint.q[3]};
    quat_mul(q, qj, j.head_from_joint.q);
  }
}

int32_t HybridTracker::process(const fht_frame_in& in, fht_frame_out& out) {
  clear_frame_out(out, in.t_ns);
  ++counters_.sets;
  const int64_t t = in.t_ns;
  const bool world = in.head_valid != 0;
  double W[16];
  if (world)
    pose_matrix(in.world_from_head, W);
  else
    identity(W);
  rest_.erase(std::remove_if(rest_.begin(), rest_.end(), [&](const RestSpot& r) { return r.until_t <= t; }),
              rest_.end());
  const uint32_t paused = in.paused_mask & 3u;
  for (int h = 0; h < FHT_HANDS; ++h)
    if (paused & (1u << h)) hands_[h] = Hand{};

  bool searching = false, presence = false, run_finder = false;
  for (int h = 0; h < FHT_HANDS; ++h)
    searching = searching || (!(paused & (1u << h)) && hands_[h].phase != Phase::Track);
  if (searching) {
    run_finder = search_counter_ % options_.search_every == 0;
    ++search_counter_;
    since_presence_ = presence_left_ = 0;
  } else {
    search_counter_ = 0;
    ++since_presence_;
    if (presence_left_ > 0) {
      presence = true;
      --presence_left_;
    } else if (options_.presence_every > 0 && since_presence_ >= options_.presence_every) {
      presence = true;
      since_presence_ = 0;
      presence_left_ = options_.presence_sets - 1;
    }
    run_finder = presence;
  }
  fht_frame_out found;
  clear_frame_out(found, t);
  if (run_finder) {
    fht_frame_in fin = in;
    fin.seeds = nullptr;
    const int32_t rc = finder_->process(fin, found);
    if (rc != FHT_OK) {
      error_ = "finder: " + finder_->last_error();
      return rc;
    }
    ++counters_.finder_sets;
    counters_.presence_sets += presence;
  }

  fht_seed seeds[FHT_HANDS] = {};
  uint32_t seeded = 0, rejected[FHT_HANDS] = {FHT_REASON_NONE, FHT_REASON_NONE};
  for (int h = 0; run_finder && h < FHT_HANDS; ++h) {
    const fht_hand& f = found.hands[h];
    if ((paused & (1u << h)) || hands_[h].phase == Phase::Track || f.state != FHT_HAND_TRACKED) continue;
    const uint32_t why = check_seed(f, h, W, world, t);
    if (why != FHT_REASON_NONE) {
      rejected[h] = why;
      counters_.rejected_far += why == FHT_REASON_TOO_FAR;
      counters_.rejected_resting += why == FHT_REASON_NOT_A_HAND;
      if (why == FHT_REASON_IMPLAUSIBLE) {
        const Hand& other = hands_[1 - h];
        if (other.phase != Phase::Search &&
            distance(center_of(f).p, center_of(other.last_report).p) < options_.duplicate_m)
          ++counters_.rejected_duplicate;
        else
          ++counters_.rejected_implausible;
      }
      continue;
    }
    seeds[h].valid = 1;
    seeds[h].confidence = f.hand_confidence;
    for (int j = 0; j < FHT_JOINTS; ++j) seeds[h].head_from_joint[j] = f.joints[j].head_from_joint;
    seeded |= 1u << h;
    ++counters_.seeds;
    counters_.replaced_in_bridge += hands_[h].phase == Phase::Bridge;
  }

  fht_frame_in tin = in;
  tin.seeds = seeded ? seeds : nullptr;
  fht_frame_out tracked;
  const int32_t rc = tracker_->process(tin, tracked);
  if (rc != FHT_OK) {
    error_ = "tracker: " + tracker_->last_error();
    return rc;
  }

  for (int h = 0; h < FHT_HANDS; ++h) {
    fht_hand& o = out.hands[h];
    Hand& hand = hands_[h];
    if (paused & (1u << h)) {
      o.reason = FHT_REASON_PAUSED;
      continue;
    }
    const fht_hand& th = tracked.hands[h];
    const bool fresh = seeded & (1u << h);
    const bool was_finder = hand.from_finder;
    hand.from_finder = false;
    if (fresh) {
      const Phase was = hand.phase;
      hand = Hand{};
      hand.phase = was;
      apply(W, center_of(found.hands[h]).p, hand.seed_center);
      hand.seed_world = world;
    }
    const auto hand_back = [&]() {
      const fht_hand& f = found.hands[h];
      if (!options_.hand_back || !run_finder || f.state != FHT_HAND_TRACKED ||
          (rejected[h] != FHT_REASON_NONE && rejected[h] != FHT_REASON_NOT_A_HAND))
        return false;
      o = f;
      o.flags = was_finder ? 0u : uint32_t(FHT_HAND_DISCONTINUITY);
      hand.from_finder = true;
      ++counters_.handed_back;
      return true;
    };
    const auto lose = [&](uint32_t reason, bool reset_tracker) {
      to_search(h, reset_tracker);
      o = fht_hand{};
      o.hand_confidence = -1;
      o.state = FHT_HAND_LOST;
      o.reason = reason;
      ++counters_.lost;
    };
    if (th.state == FHT_HAND_TRACKED || (fresh && th.state == FHT_HAND_UNSURE)) {
      const bool rejoin = hand.phase == Phase::Bridge && !fresh;
      o = th;
      if (fresh || was_finder) o.flags |= FHT_HAND_DISCONTINUITY;
      if (rejoin) {
        ++counters_.rejoined;
        if (distance(center_of(th).p, center_of(hand.last_report).p) >= options_.rejoin_jump_m)
          o.flags |= FHT_HAND_DISCONTINUITY;
      }
      hand.phase = Phase::Track;
      ++hand.tracked_frames;
      hand.confident_frames = std::min(hand.confident_frames + 1, 1 << 20);
      remember_good(hand, th, W, world, t);
    } else if (th.state == FHT_HAND_UNSURE && hand.phase != Phase::Search) {
      ++hand.tracked_frames;
      if (hand.phase == Phase::Track) {
        if (hand.tracked_frames <= options_.false_find_frames) {
          ++counters_.false_finds;
          rest_spot(hand, t);
          lose(FHT_REASON_LOW_CONFIDENCE, true);
          continue;
        }
        hand.phase = Phase::Bridge;
        hand.bridge_start_t = t;
        hand.bridge_window_ms =
            options_.bridge_ms * std::min(1.0, double(hand.confident_frames) / options_.bridge_full_after);
        ++counters_.bridges;
      }
      hand.confident_frames = 0;
      if (double(t - hand.bridge_start_t) * 1e-6 > hand.bridge_window_ms) {
        ++counters_.bridges_expired;
        lose(FHT_REASON_LOW_CONFIDENCE, true);
      } else {
        bridged(hand, W, world, t, o);
      }
    } else if (shown(th.state)) {
      tracker_->reset(1u << h);
      o.state = FHT_HAND_NONE;
    } else if (hand.phase != Phase::Search) {
      if (hand.tracked_frames < options_.false_find_frames) {
        ++counters_.false_finds;
        rest_spot(hand, t);
      }
      lose(th.reason, false);
    } else if (fresh) {
      if (!hand_back()) {
        o.state = FHT_HAND_NONE;
        o.reason = th.reason ? th.reason : uint32_t(FHT_REASON_OUT_OF_VIEW);
      }
    } else if (run_finder) {
      if (!hand_back()) {
        const fht_hand& f = found.hands[h];
        o.state = f.state == FHT_HAND_TRACKED ? uint32_t(FHT_HAND_NONE) : f.state;
        o.reason = rejected[h] ? rejected[h] : f.reason;
      }
    } else {
      o.state = hand.last_report.state == FHT_HAND_ACQUIRING ? uint32_t(FHT_HAND_ACQUIRING) : uint32_t(FHT_HAND_NONE);
      o.reason = hand.last_report.reason;
    }
  }

  for (int h = 0; run_finder && h < FHT_HANDS; ++h) {
    Hand& hand = hands_[h];
    if (hand.phase != Phase::Track || (seeded & (1u << h)) || hand.tracked_frames < options_.established_frames)
      continue;
    const fht_hand& f = found.hands[h];
    ++hand.check_sets;
    if (f.state == FHT_HAND_TRACKED) {
      const fht_hand& other = out.hands[1 - h];
      const Point c = center_of(f);
      if (!(shown(other.state) && distance(c.p, center_of(other).p) < options_.duplicate_m)) {
        if (distance(c.p, center_of(out.hands[h]).p) > options_.strayed_m)
          ++hand.check_far;
        else
          ++hand.check_near;
      }
    }
    if (hand.check_sets < options_.presence_sets) continue;
    const bool failed = hand.check_far >= 2 && hand.check_far > hand.check_near;
    const bool passed = !failed && hand.check_near > 0;
    hand.check_sets = hand.check_far = hand.check_near = 0;
    if (passed) hand.strayed = 0;
    if (failed && ++hand.strayed >= options_.strayed_checks) {
      ++counters_.strayed;
      to_search(h, true);
      out.hands[h] = fht_hand{};
      out.hands[h].hand_confidence = -1;
      out.hands[h].state = FHT_HAND_LOST;
      out.hands[h].reason = FHT_REASON_IMPLAUSIBLE;
      ++counters_.lost;
    }
  }

  if (shown(out.hands[0].state) && shown(out.hands[1].state)) {
    const double d = distance(center_of(out.hands[0]).p, center_of(out.hands[1]).p);
    const bool new0 = hands_[0].tracked_frames < options_.established_frames;
    const bool new1 = hands_[1].tracked_frames < options_.established_frames;
    if (d < ((new0 || new1) ? options_.same_hand_new_m : options_.same_hand_m)) {
      int drop;
      if (new0 || new1)
        drop = hands_[0].tracked_frames <= hands_[1].tracked_frames ? 0 : 1;
      else
        drop = out.hands[0].hand_confidence < out.hands[1].hand_confidence ? 0 : 1;
      ++counters_.same_hand;
      to_search(drop, true);
      out.hands[drop] = fht_hand{};
      out.hands[drop].hand_confidence = -1;
      out.hands[drop].state = FHT_HAND_LOST;
      out.hands[drop].reason = FHT_REASON_IMPLAUSIBLE;
      ++counters_.lost;
    }
  }
  for (int h = 0; h < FHT_HANDS; ++h) hands_[h].last_report = out.hands[h];
  return FHT_OK;
}

int32_t HybridTracker::reset(uint32_t hand_mask) {
  for (int h = 0; h < FHT_HANDS; ++h)
    if (hand_mask & (1u << h)) hands_[h] = Hand{};
  const int32_t a = tracker_->reset(hand_mask), b = finder_->reset(hand_mask);
  return a != FHT_OK ? a : b;
}

int32_t HybridTracker::set_param(const std::string& key, double value) {
  static const std::string kHybrid = "hybrid.", kFinder = "finder.";
  if (key.compare(0, kFinder.size(), kFinder) == 0) {
    const int32_t rc = finder_->set_param(key.substr(kFinder.size()), value);
    if (rc != FHT_OK) error_ = "finder: " + finder_->last_error();
    return rc;
  }
  if (key.compare(0, kHybrid.size(), kHybrid) != 0) {
    const int32_t rc = tracker_->set_param(key, value);
    if (rc != FHT_OK) error_ = tracker_->last_error();
    return rc;
  }
  const std::string name = key.substr(kHybrid.size());
  for (const auto& o : kOptions) {
    if (name != o.name) continue;
    if (!std::isfinite(value) || value < o.min || value > o.max) {
      error_ = key + " is outside " + std::to_string(o.min) + ".." + std::to_string(o.max);
      return FHT_E_ARG;
    }
    if (o.whole) {
      if (value != std::floor(value)) {
        error_ = key + " must be a whole number";
        return FHT_E_ARG;
      }
      options_.*o.whole = int(value);
    } else {
      options_.*o.number = value;
    }
    return FHT_OK;
  }
  error_ = "unknown parameter " + key;
  return FHT_E_UNSUPPORTED;
}

std::string HybridTracker::describe_params() {
  json::Value all = json::Value::array();
  const json::Value tracker_params = json::Value::parse(tracker_->describe_params());
  const json::Value finder_params = json::Value::parse(finder_->describe_params());
  for (const auto& p : tracker_params.items()) all.push(p);
  for (const auto& p : finder_params.items()) {
    json::Value q = json::Value::object();
    for (const auto& [k, v] : p.members()) q.set(k, k == "name" ? json::Value("finder." + v.as_string()) : v);
    all.push(std::move(q));
  }
  const HybridOptions defaults;
  for (const auto& o : kOptions) {
    json::Value q = json::Value::object();
    q.set("name", std::string("hybrid.") + o.name);
    q.set("min", o.min);
    q.set("max", o.max);
    q.set("default", o.whole ? double(defaults.*o.whole) : defaults.*o.number);
    q.set("live", true);
    all.push(std::move(q));
  }
  return all.dump();
}

std::string HybridTracker::stats_json() {
  static const char* const kPhases[] = {"search", "track", "bridge"};
  const Counters& c = counters_;
  json::Value h = json::Value::object();
  h.set("sets", c.sets);
  h.set("finder_sets", c.finder_sets);
  h.set("presence_sets", c.presence_sets);
  h.set("seeds", c.seeds);
  json::Value rejected = json::Value::object();
  rejected.set("too_far", c.rejected_far);
  rejected.set("implausible", c.rejected_implausible);
  rejected.set("other_hand", c.rejected_duplicate);
  rejected.set("resting", c.rejected_resting);
  h.set("seeds_rejected", std::move(rejected));
  h.set("bridges", c.bridges);
  h.set("rejoined", c.rejoined);
  h.set("bridges_expired", c.bridges_expired);
  h.set("replaced_in_bridge", c.replaced_in_bridge);
  h.set("false_finds", c.false_finds);
  h.set("strayed", c.strayed);
  h.set("same_hand", c.same_hand);
  h.set("handed_back", c.handed_back);
  h.set("lost", c.lost);
  json::Value phases = json::Value::array();
  for (const Hand& hand : hands_) phases.push(kPhases[int(hand.phase)]);
  h.set("phases", std::move(phases));
  json::Value o = json::Value::object();
  o.set("hybrid", std::move(h));
  o.set("finder_model", finder_name_);
  o.set("finder", json::Value::parse(finder_->stats_json()));
  o.set("tracker", json::Value::parse(tracker_->stats_json()));
  return o.dump();
}

}
