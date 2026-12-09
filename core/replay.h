// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fht/fht_backend.h"
#include "json.h"

namespace fht {

uint32_t crc32c(const void* data, size_t size, uint32_t crc = 0);

struct ReplayCamera {
  std::string name;
  uint32_t width = 0, height = 0;
  uint32_t fca_index = 0;
  std::string bright_path;
  int fd = -1;
};

struct ReplaySet {
  uint64_t ring_id = 0, set_index = 0;
  int64_t sof_ns[FHT_MAX_CAMERAS] = {0, 0, 0, 0};
  int64_t offset[FHT_MAX_CAMERAS] = {-1, -1, -1, -1};
  bool head_valid = false;
  fht_pose world_from_head{};
};

class Replay {
 public:
  Replay() = default;
  ~Replay();
  Replay(const Replay&) = delete;
  Replay& operator=(const Replay&) = delete;

  bool open(const std::string& dir, std::string* error);
  const std::string& dir() const { return dir_; }
  const json::Value& session() const { return session_; }
  const json::Value& rig_json() const { return rig_; }
  const std::vector<ReplayCamera>& cameras() const { return cameras_; }
  size_t size() const { return sets_.size(); }
  const ReplaySet& set(size_t position) const { return sets_[position]; }
  bool rig(fht_rig& out, std::string* error) const;
  bool read(size_t position, size_t camera, uint8_t* out, size_t capacity, bool verify_payload, std::string* error);
  uint64_t bytes_in() const { return bytes_in_; }

 private:
  bool load_sets(std::string* error);
  std::string dir_;
  json::Value session_, rig_;
  std::vector<ReplayCamera> cameras_;
  std::vector<ReplaySet> sets_;
  std::vector<uint8_t> payload_, residual_;
  uint64_t bytes_in_ = 0;
};

void pavg_decode(const uint8_t* residual, uint8_t* image, uint32_t width, uint32_t height);
void pavg_encode(const uint8_t* image, uint8_t* residual, uint32_t width, uint32_t height);

}
