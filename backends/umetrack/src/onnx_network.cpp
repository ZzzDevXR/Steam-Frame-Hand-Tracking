// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include "onnx_network.h"

#include <cstring>
#include <exception>
#include <utility>

#include "onnxruntime_cxx_api.h"

namespace fht::umetrack {

namespace {

struct Graph {
  std::unique_ptr<Ort::Session> session;
  std::vector<std::string> inputs, outputs;
};

struct CachedCrops {
  std::vector<float> images, features;
};

}

struct OnnxNetwork::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "umetrack"};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Graph graphs[3];
  std::unique_ptr<Backbone> backbone;
  std::vector<CachedCrops> cache;
};

namespace {

void read_names(Ort::Session& s, std::vector<std::string>& inputs, std::vector<std::string>& outputs) {
  Ort::AllocatorWithDefaultOptions alloc;
  for (size_t i = 0; i < s.GetInputCount(); ++i) inputs.emplace_back(s.GetInputNameAllocated(i, alloc).get());
  for (size_t i = 0; i < s.GetOutputCount(); ++i) outputs.emplace_back(s.GetOutputNameAllocated(i, alloc).get());
}

bool run_graph(Ort::MemoryInfo& memory, Graph& g, int views, const std::vector<const NetworkInput*>& inputs,
               std::vector<float>* features, std::vector<Ort::Value>& results, std::string* error) {
  const int64_t B = int64_t(inputs.size()), V = views;
  std::vector<float> images, xf_view, xf_canon, mem_in, xf_mem, axes, rest;
  for (const NetworkInput* in : inputs) {
    if (!features) images.insert(images.end(), in->images.begin(), in->images.end());
    for (int v = 0; v < views; ++v) xf_view.insert(xf_view.end(), in->xf_view[v].begin(), in->xf_view[v].end());
    xf_canon.insert(xf_canon.end(), in->xf_canon.begin(), in->xf_canon.end());
    mem_in.insert(mem_in.end(), in->mem_in.begin(), in->mem_in.end());
    xf_mem.insert(xf_mem.end(), in->xf_mem.begin(), in->xf_mem.end());
    axes.insert(axes.end(), in->skel_axes.begin(), in->skel_axes.end());
    rest.insert(rest.end(), in->skel_rest.begin(), in->skel_rest.end());
  }
  struct Feed {
    const char* name;
    std::vector<float>* data;
    std::vector<int64_t> shape;
  };
  const Feed feeds[] = {{"images", &images, {B, V, 96, 96}},
                        {"features", features, {B, V, kFeatureChannels, kFeatureSize, kFeatureSize}},
                        {"xf_view", &xf_view, {B, V, 4, 4}},
                        {"xf_canon", &xf_canon, {B, 4, 4}},
                        {"mem_in", &mem_in, {B, 18, 6, 6}},
                        {"xf_mem", &xf_mem, {B, 4, 4}},
                        {"skel_axes", &axes, {B, kJoints, 3}},
                        {"skel_rest", &rest, {B, kJoints, 3}}};
  std::vector<Ort::Value> values;
  std::vector<const char*> in_names, out_names;
  for (const std::string& name : g.inputs) {
    const Feed* f = nullptr;
    for (const auto& candidate : feeds)
      if (name == candidate.name && candidate.data) f = &candidate;
    if (!f || (name == "images" && features)) {
      if (error) *error = "the graph wants an input this network doesn't feed: " + name;
      return false;
    }
    values.push_back(Ort::Value::CreateTensor<float>(memory, f->data->data(), f->data->size(), f->shape.data(),
                                                     f->shape.size()));
    in_names.push_back(name.c_str());
  }
  for (const std::string& name : g.outputs) out_names.push_back(name.c_str());
  results = g.session->Run(Ort::RunOptions{nullptr}, in_names.data(), values.data(), values.size(), out_names.data(),
                           out_names.size());
  return true;
}

bool backbone_features(Backbone& backbone, int views, const std::vector<const NetworkInput*>& inputs,
                       std::vector<float>& features, std::string* error) {
  std::vector<const float*> crops;
  for (const NetworkInput* in : inputs)
    for (int v = 0; v < views; ++v) crops.push_back(in->images.data() + size_t(v) * kCropPixels);
  features.resize(crops.size() * kFeatureFloats);
  return backbone.run(crops, features.data(), error);
}

bool wants(const Graph& g, const char* input) {
  for (const std::string& name : g.inputs)
    if (name == input) return true;
  return false;
}

}

OnnxNetwork::OnnxNetwork(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
OnnxNetwork::~OnnxNetwork() = default;

std::unique_ptr<OnnxNetwork> OnnxNetwork::open(const GraphFiles& files, int threads,
                                               std::unique_ptr<Backbone> backbone, std::string* error) {
  try {
    auto impl = std::make_unique<Impl>();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    const std::string paths[3] = {files.view1, files.view2, files.scale};
    for (int g = 0; g < 3; ++g) {
      if (paths[g].empty()) continue;
      impl->graphs[g].session = std::make_unique<Ort::Session>(impl->env, paths[g].c_str(), options);
      read_names(*impl->graphs[g].session, impl->graphs[g].inputs, impl->graphs[g].outputs);
      if (wants(impl->graphs[g], "features") != bool(backbone)) {
        if (error)
          *error = paths[g] + (backbone ? " is not a head graph (no features input)" : " needs a backbone (features input)");
        return nullptr;
      }
    }
    impl->backbone = std::move(backbone);
    return std::unique_ptr<OnnxNetwork>(new OnnxNetwork(std::move(impl)));
  } catch (const std::exception& e) {
    if (error) *error = std::string("ONNX Runtime: ") + e.what();
    return nullptr;
  }
}

std::unique_ptr<OnnxNetwork> OnnxNetwork::open(const std::string& graph_1view, const std::string& graph_2view,
                                               int threads, std::string* error, const std::string& graph_scale) {
  return open(GraphFiles{graph_1view, graph_2view, graph_scale}, threads, nullptr, error);
}

bool OnnxNetwork::run(int views, const std::vector<const NetworkInput*>& inputs, std::vector<NetworkOutput>& outputs,
                      std::string* error) {
  if (views < 1 || views > 2 || inputs.empty()) {
    if (error) *error = "bad network batch";
    return false;
  }
  try {
    auto& g = impl_->graphs[views - 1];
    if (!g.session) {
      if (error) *error = "no " + std::to_string(views) + "-view graph";
      return false;
    }
    std::vector<float> features;
    if (impl_->backbone) {
      if (!backbone_features(*impl_->backbone, views, inputs, features, error)) return false;
      if (views == 2 && has_scale()) {
        impl_->cache.clear();
        for (size_t b = 0; b < inputs.size(); ++b)
          impl_->cache.push_back({inputs[b]->images, std::vector<float>(features.begin() + b * 2 * kFeatureFloats,
                                                                        features.begin() + (b + 1) * 2 * kFeatureFloats)});
      }
    }
    std::vector<Ort::Value> results;
    if (!run_graph(impl_->memory, g, views, inputs, impl_->backbone ? &features : nullptr, results, error))
      return false;
    outputs.assign(inputs.size(), NetworkOutput{});
    for (size_t o = 0; o < g.outputs.size(); ++o) {
      const float* data = results[o].GetTensorData<float>();
      const std::string& name = g.outputs[o];
      for (size_t b = 0; b < inputs.size(); ++b) {
        NetworkOutput& out = outputs[b];
        if (name == "joint_angles")
          std::memcpy(out.joint_angles.data(), data + b * kFingerDofs, sizeof(float) * kFingerDofs);
        else if (name == "wrist_pts")
          std::memcpy(out.wrist_pts.data(), data + b * kWristPoints * 3, sizeof(float) * kWristPoints * 3);
        else if (name == "sigmas")
          std::memcpy(out.sigmas.data(), data + b * kLandmarks, sizeof(float) * kLandmarks);
        else if (name == "mem_out")
          std::memcpy(out.mem_out.data(), data + b * kMemorySize, sizeof(float) * kMemorySize);
      }
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = std::string("ONNX Runtime: ") + e.what();
    return false;
  }
}

bool OnnxNetwork::has_scale() const { return impl_->graphs[2].session != nullptr; }

bool OnnxNetwork::run_scale(const std::vector<const NetworkInput*>& inputs, std::vector<float>& scales,
                            std::string* error) {
  if (!has_scale() || inputs.empty()) {
    if (error) *error = has_scale() ? "bad sizing batch" : "no sizing graph";
    return false;
  }
  for (const NetworkInput* in : inputs)
    if (in->views != 2) {
      if (error) *error = "the sizing graph needs two views";
      return false;
    }
  try {
    std::vector<float> features;
    if (impl_->backbone) {
      features.resize(inputs.size() * 2 * kFeatureFloats);
      std::vector<const NetworkInput*> missing;
      std::vector<size_t> missing_at;
      for (size_t b = 0; b < inputs.size(); ++b) {
        const CachedCrops* hit = nullptr;
        for (const CachedCrops& c : impl_->cache)
          if (c.images.size() == inputs[b]->images.size() &&
              std::memcmp(c.images.data(), inputs[b]->images.data(), c.images.size() * sizeof(float)) == 0)
            hit = &c;
        if (hit)
          std::memcpy(features.data() + b * 2 * kFeatureFloats, hit->features.data(), hit->features.size() * 4);
        else
          missing.push_back(inputs[b]), missing_at.push_back(b);
      }
      if (!missing.empty()) {
        std::vector<float> computed;
        if (!backbone_features(*impl_->backbone, 2, missing, computed, error)) return false;
        for (size_t i = 0; i < missing.size(); ++i)
          std::memcpy(features.data() + missing_at[i] * 2 * kFeatureFloats, computed.data() + i * 2 * kFeatureFloats,
                      2 * kFeatureFloats * sizeof(float));
      }
    }
    std::vector<Ort::Value> results;
    if (!run_graph(impl_->memory, impl_->graphs[2], 2, inputs, impl_->backbone ? &features : nullptr, results, error))
      return false;
    const float* data = results.at(0).GetTensorData<float>();
    scales.assign(data, data + inputs.size());
    return true;
  } catch (const std::exception& e) {
    if (error) *error = std::string("ONNX Runtime: ") + e.what();
    return false;
  }
}

std::string OnnxNetwork::backbone() const {
  return impl_->backbone ? impl_->backbone->describe() : std::string("ONNX Runtime");
}

}
