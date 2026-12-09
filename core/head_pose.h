// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "fht/fht_backend.h"

namespace fht {

fht_pose slerp_pose(const fht_pose& a, const fht_pose& b, double t);

class HeadPoseHistory {
 public:
  explicit HeadPoseHistory(size_t capacity = 2048);
  void push(int64_t t_ns, const fht_pose& pose);
  bool at(int64_t t_ns, int64_t max_gap_ns, fht_pose& out, int64_t* age_ns = nullptr) const;
  size_t size() const;
  int64_t newest_ns() const;
  void clear();

 private:
  struct Sample {
    int64_t t_ns;
    fht_pose pose;
  };
  const Sample& get(size_t i) const { return ring_[(start_ + i) % ring_.size()]; }
  mutable std::mutex mutex_;
  std::vector<Sample> ring_;
  size_t start_ = 0, count_ = 0;
};

class HeadPoseReceiver {
 public:
  HeadPoseReceiver() = default;
  ~HeadPoseReceiver() { stop(); }
  HeadPoseReceiver(const HeadPoseReceiver&) = delete;
  HeadPoseReceiver& operator=(const HeadPoseReceiver&) = delete;

  bool start(const std::string& name, std::string* error);
  void stop();
  const HeadPoseHistory& history() const { return history_; }
  uint64_t received() const { return received_; }
  uint64_t rejected() const { return rejected_; }
  double rate_hz() const;

  bool accept(const void* data, size_t size, bool same_user);

 private:
  void loop();
  HeadPoseHistory history_;
  int fd_ = -1;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> received_{0}, rejected_{0};
  mutable std::mutex rate_mutex_;
  std::vector<int64_t> arrivals_;
};

}
