// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#include "ncnn_backbone.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "allocator.h"
#include "json.h"
#include "net.h"

namespace fht::umetrack {

namespace {

constexpr int kCrop = 96;

class Workers {
 public:
  explicit Workers(int threads) : size_(std::max(1, threads)) {
    for (int w = 1; w < size_; ++w) threads_.emplace_back([this, w] { loop(w); });
  }
  ~Workers() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
  }
  Workers(const Workers&) = delete;
  Workers& operator=(const Workers&) = delete;

  int size() const { return size_; }

  void run(int count, const std::function<void(int, int)>& task) {
    if (count <= 0) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = &task;
      count_ = count;
      next_.store(0);
      busy_ = size_ - 1;
      ++generation_;
    }
    wake_.notify_all();
    work(0);
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return busy_ == 0; });
    task_ = nullptr;
  }

 private:
  void work(int worker) {
    for (int i = next_.fetch_add(1); i < count_; i = next_.fetch_add(1)) (*task_)(i, worker);
  }

  void loop(int worker) {
    pthread_setname_np(pthread_self(), "umetrack-ncnn");
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        if (stop_) return;
      }
      work(worker);
      std::lock_guard<std::mutex> lock(mutex_);
      if (--busy_ == 0) done_.notify_one();
    }
  }

  const int size_;
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  uint64_t generation_ = 0;
  bool stop_ = false;
  const std::function<void(int, int)>* task_ = nullptr;
  int count_ = 0, busy_ = 0;
  std::atomic<int> next_{0};
};

struct Layer {
  std::string op, weight, bias;
  int in = -1, in2 = -1, out = -1, cin = 0, cout = 0, kernel = 1, stride = 1, pad = 0, relu = 0;
};

struct Model {
  std::string param;
  std::vector<unsigned char> bin;
  int input = 0, output = 0;
};

bool fail(std::string* error, const std::string& message) {
  if (error) *error = message;
  return false;
}

bool build_model(const std::string& description, const std::string& weights_path, Model& m, std::string* error) {
  namespace json = fht::json;
  json::Value d;
  std::string e;
  if (!json::parse_file(description, d, &e)) return fail(error, e);
  if (d["format"].as_int() != 1) return fail(error, description + ": not format 1");
  if (d["input"]["channels"].as_int() != 1 || d["input"]["size"].as_int() != kCrop ||
      d["output"]["channels"].as_int() != kFeatureChannels || d["output"]["size"].as_int() != kFeatureSize)
    return fail(error, description + ": not a 96 x 96 crop to 72 x 6 x 6 backbone");
  m.input = int(d["input"]["tensor"].as_int());
  m.output = int(d["output"]["tensor"].as_int());
  const json::Value* tensors = nullptr;
  for (const auto& file : d["weights"].members())
    if (file.second["role"].as_string() == "weights_fp32") tensors = &file.second["tensors"];
  if (!tensors) return fail(error, description + ": no fp32 weights listed");
  std::vector<Layer> layers;
  for (const json::Value& l : d["layers"].items()) {
    Layer x;
    x.op = l["op"].as_string();
    x.in = int(l["in"].as_int(-1)), x.in2 = int(l["in2"].as_int(-1)), x.out = int(l["out"].as_int(-1));
    x.cin = int(l["cin"].as_int()), x.cout = int(l["cout"].as_int()), x.kernel = int(l["kernel"].as_int(1));
    x.stride = int(l["stride"].as_int(1)), x.pad = int(l["pad"].as_int()), x.relu = int(l["relu"].as_int());
    x.weight = l["weight"].as_string(), x.bias = l["bias"].as_string();
    const bool ok = x.in >= 0 && x.out >= 0 && x.kernel > 0 && x.stride > 0 && x.pad >= 0 &&
                    (x.op == "maxpool" || (x.op == "add" && x.in2 >= 0) ||
                     (x.op == "conv" && x.cin > 0 && x.cout > 0 && !x.weight.empty() && !x.bias.empty()));
    if (!ok) return fail(error, description + ": a layer this doesn't understand (" + x.op + ")");
    layers.push_back(x);
  }
  if (layers.empty()) return fail(error, description + ": no layers");

  std::map<int, int> uses, next_use;
  for (const Layer& l : layers) {
    ++uses[l.in];
    if (l.op == "add") ++uses[l.in2];
  }
  const auto name = [](int t) { return "t" + std::to_string(t); };
  const auto read = [&](int t) { return uses[t] > 1 ? name(t) + "_" + std::to_string(next_use[t]++) : name(t); };
  std::vector<std::string> lines;
  int blobs = 0;
  const auto made = [&](int t) {
    ++blobs;
    if (uses[t] <= 1) return;
    std::string s = "Split split" + std::to_string(t) + " 1 " + std::to_string(uses[t]) + " " + name(t);
    for (int k = 0; k < uses[t]; ++k) s += " " + name(t) + "_" + std::to_string(k);
    lines.push_back(s);
    blobs += uses[t];
  };
  lines.push_back("Input input 0 1 " + name(m.input) + " 0=96 1=96 2=1");
  made(m.input);

  std::ifstream weights(weights_path, std::ios::binary | std::ios::ate);
  if (!weights) return fail(error, "cannot read " + weights_path);
  const int64_t file_size = int64_t(weights.tellg());
  const auto append = [&](const std::string& key, const std::vector<int64_t>& shape) {
    const json::Value& t = (*tensors)[key];
    int64_t count = 1;
    for (int64_t s : shape) count *= s;
    std::vector<int64_t> listed;
    for (const json::Value& s : t["shape"].items()) listed.push_back(s.as_int());
    const int64_t offset = t["offset"].as_int(-1), length = t["length"].as_int(-1);
    if (t["dtype"].as_string() != "float32" || listed != shape || length != count * 4 || offset < 0 ||
        offset + length > file_size)
      return fail(error, key + ": not the float32 tensor the backbone needs in " + weights_path);
    const size_t at = m.bin.size();
    m.bin.resize(at + size_t(length));
    weights.seekg(offset);
    if (!weights.read(reinterpret_cast<char*>(m.bin.data() + at), length))
      return fail(error, "cannot read " + key + " from " + weights_path);
    return true;
  };
  for (size_t i = 0; i < layers.size(); ++i) {
    const Layer& l = layers[i];
    const std::string tag = std::to_string(i);
    if (l.op == "conv") {
      const int64_t size = int64_t(l.cout) * l.cin * l.kernel * l.kernel;
      lines.push_back("Convolution conv" + tag + " 1 1 " + read(l.in) + " " + name(l.out) + " 0=" +
                      std::to_string(l.cout) + " 1=" + std::to_string(l.kernel) + " 3=" + std::to_string(l.stride) +
                      " 4=" + std::to_string(l.pad) + " 5=1 6=" + std::to_string(size) + " 9=" + (l.relu ? "1" : "0"));
      m.bin.insert(m.bin.end(), 4, 0);
      if (!append(l.weight, {l.cout, l.cin, l.kernel, l.kernel}) || !append(l.bias, {l.cout})) return false;
    } else if (l.op == "maxpool") {
      lines.push_back("Pooling pool" + tag + " 1 1 " + read(l.in) + " " + name(l.out) + " 0=0 1=" +
                      std::to_string(l.kernel) + " 2=" + std::to_string(l.stride) + " 3=" + std::to_string(l.pad) +
                      " 5=1");
    } else {
      const std::string a = read(l.in), b = read(l.in2);
      if (l.relu) {
        lines.push_back("BinaryOp add" + tag + " 2 1 " + a + " " + b + " " + name(l.out) + "_sum 0=0");
        lines.push_back("ReLU relu" + tag + " 1 1 " + name(l.out) + "_sum " + name(l.out));
        ++blobs;
      } else {
        lines.push_back("BinaryOp add" + tag + " 2 1 " + a + " " + b + " " + name(l.out) + " 0=0");
      }
    }
    made(l.out);
  }
  m.param = "7767517\n" + std::to_string(lines.size()) + " " + std::to_string(blobs) + "\n";
  for (const std::string& s : lines) m.param += s + "\n";
  return true;
}

class NcnnBackbone : public Backbone {
 public:
  NcnnBackbone(bool fp16, int threads) : fp16_(fp16), workers_(threads) {
    for (int w = 0; w < workers_.size(); ++w) {
      blob_.push_back(std::make_unique<ncnn::UnlockedPoolAllocator>());
      work_.push_back(std::make_unique<ncnn::UnlockedPoolAllocator>());
    }
  }
  ~NcnnBackbone() override {
    net_.clear();
  }

  bool load(const std::string& description, const std::string& weights, std::string* error) {
    if (!build_model(description, weights, model_, error)) return false;
    ncnn::Option& o = net_.opt;
    o.lightmode = true;
    o.num_threads = 1;
    o.use_vulkan_compute = false;
    o.use_packing_layout = true;
    o.use_fp16_packed = o.use_fp16_storage = o.use_fp16_arithmetic = fp16_;
    o.use_bf16_storage = false;
    o.use_winograd_convolution = true;
    o.use_int8_inference = false;
    if (net_.load_param_mem(model_.param.c_str()) != 0) return fail(error, "ncnn refused the backbone's layers");
    const size_t used = size_t(net_.load_model(model_.bin.data()));
    if (used != model_.bin.size()) return fail(error, "ncnn read " + std::to_string(used) + " of " +
                                                      std::to_string(model_.bin.size()) + " weight bytes");
    input_ = "t" + std::to_string(model_.input);
    output_ = "t" + std::to_string(model_.output);
    return true;
  }

  bool run(const std::vector<const float*>& crops, float* features, std::string* error) override {
    std::atomic<int> failed{0};
    workers_.run(int(crops.size()), [&](int i, int w) {
      ncnn::Extractor ex = net_.create_extractor();
      ex.set_blob_allocator(blob_[w].get());
      ex.set_workspace_allocator(work_[w].get());
      const ncnn::Mat in(kCrop, kCrop, 1, const_cast<float*>(crops[i]));
      ncnn::Mat out;
      if (ex.input(input_.c_str(), in) != 0 || ex.extract(output_.c_str(), out) != 0 || out.w != kFeatureSize ||
          out.h != kFeatureSize || out.c != kFeatureChannels || out.elemsize != 4 || out.elempack != 1) {
        failed.store(1);
        return;
      }
      float* dst = features + size_t(i) * kFeatureFloats;
      for (int c = 0; c < kFeatureChannels; ++c) {
        const float* src = out.channel(c);
        std::memcpy(dst + c * kFeatureSize * kFeatureSize, src, sizeof(float) * kFeatureSize * kFeatureSize);
      }
    });
    if (failed.load()) return fail(error, "ncnn could not run the backbone on a crop");
    return true;
  }

  std::string describe() const override {
    return std::string("ncnn ") + (fp16_ ? "fp16" : "fp32") + ", " + std::to_string(workers_.size()) +
           (workers_.size() == 1 ? " thread" : " threads");
  }

 private:
  const bool fp16_;
  Model model_;
  std::vector<std::unique_ptr<ncnn::UnlockedPoolAllocator>> blob_, work_;
  ncnn::Net net_;
  std::string input_, output_;
  Workers workers_;
};

}

std::unique_ptr<Backbone> open_ncnn_backbone(const std::string& description, const std::string& weights_fp32, bool fp16,
                                             int threads, std::string* error) {
  auto b = std::make_unique<NcnnBackbone>(fp16, std::clamp(threads, 1, 8));
  if (!b->load(description, weights_fp32, error)) return nullptr;
  return b;
}

}
