// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>
#include <string>

#include "fht/fht_backend.h"
#include "ports.h"

namespace fht {

struct BackendLibrary {
  std::string path;
  void* handle = nullptr;
  const fht_backend_api* api = nullptr;
  const fht_backend_info* info = nullptr;
};

const BackendLibrary* load_backend_library(const std::string& path, std::string* error);

class BackendInstance : public Tracker {
 public:
  static std::unique_ptr<BackendInstance> create(const BackendLibrary& library, const fht_host& host,
                                                 const fht_rig& rig, const std::string& manifest_path,
                                                 std::string* error);
  ~BackendInstance() override;
  BackendInstance(const BackendInstance&) = delete;
  BackendInstance& operator=(const BackendInstance&) = delete;

  const fht_backend_info& info() const override { return *library_->info; }
  int32_t process(const fht_frame_in& in, fht_frame_out& out) override;
  int32_t reset(uint32_t hand_mask) override;
  int32_t set_param(const std::string& key, double value) override;
  std::string describe_params() override;
  std::string stats_json() override;
  std::string last_error() const override;
  const BackendLibrary& library() const { return *library_; }

 private:
  BackendInstance(const BackendLibrary* library, fht_backend* backend) : library_(library), backend_(backend) {}
  std::string call_json(int32_t (*fn)(fht_backend*, char*, size_t));

  const BackendLibrary* library_;
  fht_backend* backend_;
};

}
