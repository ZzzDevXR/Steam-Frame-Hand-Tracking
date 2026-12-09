// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "umetrack_tracker.h"

namespace fht::umetrack {

constexpr int kFeatureChannels = 72, kFeatureSize = 6;
constexpr int kFeatureFloats = kFeatureChannels * kFeatureSize * kFeatureSize;

class Backbone {
 public:
  virtual ~Backbone() = default;
  virtual bool run(const std::vector<const float*>& crops, float* features, std::string* error) = 0;
  virtual std::string describe() const = 0;
};

struct GraphFiles {
  std::string view1, view2, scale;
};

class OnnxNetwork {
 public:
  static std::unique_ptr<OnnxNetwork> open(const GraphFiles& graphs, int threads, std::unique_ptr<Backbone> backbone,
                                           std::string* error);
  static std::unique_ptr<OnnxNetwork> open(const std::string& graph_1view, const std::string& graph_2view,
                                           int threads, std::string* error, const std::string& graph_scale = {});
  ~OnnxNetwork();
  OnnxNetwork(const OnnxNetwork&) = delete;
  OnnxNetwork& operator=(const OnnxNetwork&) = delete;

  bool run(int views, const std::vector<const NetworkInput*>& inputs, std::vector<NetworkOutput>& outputs,
           std::string* error);
  bool has_scale() const;
  bool run_scale(const std::vector<const NetworkInput*>& inputs, std::vector<float>& scales, std::string* error);
  std::string backbone() const;
  RunNetwork runner() {
    return [this](int v, const std::vector<const NetworkInput*>& in, std::vector<NetworkOutput>& out, std::string* e) {
      return run(v, in, out, e);
    };
  }

 private:
  struct Impl;
  explicit OnnxNetwork(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}
