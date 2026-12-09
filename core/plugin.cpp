// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include "plugin.h"

#include <dlfcn.h>

#include <climits>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace fht {

namespace {

std::mutex g_mutex;
std::map<std::string, std::unique_ptr<BackendLibrary>>& registry() {
  static auto* r = new std::map<std::string, std::unique_ptr<BackendLibrary>>();
  return *r;
}

constexpr size_t kApiV1Size = offsetof(fht_backend_api, destroy) + sizeof(void*);
constexpr size_t kInfoV1Size = offsetof(fht_backend_info, camera_mask) + sizeof(uint32_t);

}

const BackendLibrary* load_backend_library(const std::string& path, std::string* error) {
  char real[PATH_MAX];
  const std::string key = realpath(path.c_str(), real) ? std::string(real) : path;
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& reg = registry();
  if (auto it = reg.find(key); it != reg.end()) return it->second.get();
  auto fail = [&](const std::string& what) -> const BackendLibrary* {
    if (error) *error = path + ": " + what;
    return nullptr;
  };
  void* handle = dlopen(key.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char* e = dlerror();
    return fail(e ? e : "dlopen failed");
  }
  auto entry = reinterpret_cast<fht_backend_entry_fn>(dlsym(handle, FHT_BACKEND_ENTRY_SYMBOL));
  if (!entry) return fail("not a hand tracking backend (no " FHT_BACKEND_ENTRY_SYMBOL ")");
  const fht_backend_api* api = entry(FHT_ABI_MAJOR, FHT_ABI_MINOR);
  if (!api) return fail("does not support backend ABI " + std::to_string(FHT_ABI_MAJOR) + ".x");
  if (api->struct_size < kApiV1Size) return fail("function table too small for ABI 1.0");
  if (!api->info || !api->create || !api->process || !api->last_error || !api->destroy)
    return fail("function table is missing required functions");
  const fht_backend_info* info = api->info();
  if (!info || info->struct_size < kInfoV1Size) return fail("backend info missing or too small");
  if (info->abi_major != FHT_ABI_MAJOR)
    return fail("built for ABI " + std::to_string(info->abi_major) + "." + std::to_string(info->abi_minor));
  if (!info->id || !*info->id) return fail("backend has no id");
  auto lib = std::make_unique<BackendLibrary>();
  lib->path = key;
  lib->handle = handle;
  lib->api = api;
  lib->info = info;
  const BackendLibrary* out = lib.get();
  reg[key] = std::move(lib);
  return out;
}

std::unique_ptr<BackendInstance> BackendInstance::create(const BackendLibrary& library, const fht_host& host,
                                                         const fht_rig& rig, const std::string& manifest_path,
                                                         std::string* error) {
  fht_backend* backend = nullptr;
  const int32_t rc = library.api->create(&host, &rig, manifest_path.c_str(), &backend);
  if (rc != FHT_OK || !backend) {
    if (error) {
      *error = std::string(library.info->id) + ": create failed (" + std::to_string(rc) + ")";
      if (backend) {
        const char* e = library.api->last_error(backend);
        if (e && *e) *error += ": " + std::string(e);
      }
    }
    if (backend) library.api->destroy(backend);
    return nullptr;
  }
  return std::unique_ptr<BackendInstance>(new BackendInstance(&library, backend));
}

BackendInstance::~BackendInstance() {
  if (backend_) library_->api->destroy(backend_);
}

void clear_frame_out(fht_frame_out& out, int64_t t_ns) {
  std::memset(&out, 0, sizeof out);
  out.struct_size = sizeof out;
  out.t_ns = t_ns;
  for (auto& h : out.hands) {
    h.hand_confidence = -1;
    for (auto& j : h.joints) {
      j.head_from_joint.q[3] = 1;
      j.confidence = -1;
    }
  }
}

int32_t BackendInstance::process(const fht_frame_in& in, fht_frame_out& out) {
  clear_frame_out(out, in.t_ns);
  return library_->api->process(backend_, &in, &out);
}

int32_t BackendInstance::reset(uint32_t hand_mask) {
  return library_->api->reset ? library_->api->reset(backend_, hand_mask) : FHT_E_UNSUPPORTED;
}

int32_t BackendInstance::set_param(const std::string& key, double value) {
  return library_->api->set_param ? library_->api->set_param(backend_, key.c_str(), value) : FHT_E_UNSUPPORTED;
}

std::string BackendInstance::call_json(int32_t (*fn)(fht_backend*, char*, size_t)) {
  if (!fn) return {};
  std::vector<char> buf(4096);
  for (int attempt = 0; attempt < 4; ++attempt) {
    if (fn(backend_, buf.data(), buf.size()) == FHT_OK) return std::string(buf.data());
    buf.resize(buf.size() * 4);
  }
  return {};
}

std::string BackendInstance::describe_params() { return call_json(library_->api->describe_params); }
std::string BackendInstance::stats_json() { return call_json(library_->api->stats_json); }

std::string BackendInstance::last_error() const {
  const char* e = library_->api->last_error(backend_);
  return e ? e : "";
}

}
