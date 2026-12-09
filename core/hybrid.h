// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "fht/fht_backend.h"
#include "ports.h"

namespace fht {

struct HybridOptions {
  double max_wrist_distance_m = 0.8;
  double behind_face_m = 0.05;
  double min_span_m = 0.06, max_span_m = 0.30;
  double duplicate_m = 0.05;
  double rest_s = 1.5, rest_radius_m = 0.10;
  int false_find_frames = 5;
  double bridge_ms = 150;
  int bridge_full_after = 5;
  double rejoin_jump_m = 0.03;
  int hand_back = 1;
  int search_every = 1;
  int presence_every = 150;
  int presence_sets = 12;
  double strayed_m = 0.10;
  int strayed_checks = 2;
  double same_hand_new_m = 0.05, same_hand_m = 0.025;
  int established_frames = 10;
};

class HybridTracker : public Tracker {
 public:
  HybridTracker(std::unique_ptr<Tracker> finder, std::unique_ptr<Tracker> tracker, std::string finder_name,
                HybridOptions options = {});

  const fht_backend_info& info() const override { return info_; }
  int32_t process(const fht_frame_in& in, fht_frame_out& out) override;
  int32_t reset(uint32_t hand_mask) override;
  int32_t set_param(const std::string& key, double value) override;
  std::string describe_params() override;
  std::string stats_json() override;
  std::string last_error() const override { return error_; }

  const HybridOptions& options() const { return options_; }
  Tracker& finder() { return *finder_; }
  Tracker& tracker() { return *tracker_; }

  enum class Phase { Search, Track, Bridge };
  Phase phase(int hand) const { return hands_[hand].phase; }

 private:
  struct Hand {
    Phase phase = Phase::Search;
    int tracked_frames = 0;
    int confident_frames = 0;
    int strayed = 0;
    int check_sets = 0, check_far = 0, check_near = 0;
    double seed_center[3] = {};
    bool seed_world = false;
    bool from_finder = false;
    fht_hand last_good{};
    int64_t last_good_t = 0;
    bool last_good_world = false;
    double world_from_head[16] = {};
    double velocity[3] = {};
    double last_wrist[3] = {};
    bool has_velocity_sample = false;
    int64_t bridge_start_t = 0;
    double bridge_window_ms = 0;
    fht_hand last_report{};
  };
  struct RestSpot {
    double p[3];
    bool world;
    int64_t until_t;
  };

  uint32_t check_seed(const fht_hand& find, int h, const double* world_from_head, bool world, int64_t t) const;
  void to_search(int h, bool reset_tracker);
  void rest_spot(const Hand& hand, int64_t t);
  void remember_good(Hand& hand, const fht_hand& report, const double* world_from_head, bool world, int64_t t);
  void bridged(const Hand& hand, const double* world_from_head, bool world, int64_t t, fht_hand& out) const;

  std::unique_ptr<Tracker> finder_, tracker_;
  std::string finder_name_, error_;
  HybridOptions options_;
  fht_backend_info info_{};
  std::string display_name_;
  Hand hands_[FHT_HANDS];
  std::vector<RestSpot> rest_;
  int search_counter_ = 0, since_presence_ = 0, presence_left_ = 0;

  struct Counters {
    uint64_t sets = 0, finder_sets = 0, presence_sets = 0, seeds = 0, rejected_far = 0, rejected_implausible = 0,
             rejected_duplicate = 0, rejected_resting = 0, bridges = 0, rejoined = 0, bridges_expired = 0,
             replaced_in_bridge = 0, false_finds = 0, strayed = 0, same_hand = 0, lost = 0, handed_back = 0;
  } counters_;
};

}
