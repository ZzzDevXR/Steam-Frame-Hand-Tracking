// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "catalog.h"
#include "fht/fht_core.h"
#include "fht/head_pose_packet.h"
#include "head_pose.h"
#include "hybrid.h"
#include "plugin.h"
#include "replay.h"

#ifndef FHT_CORE_VERSION
#define FHT_CORE_VERSION "0.0.0-dev"
#endif

using namespace fht;

namespace {

int32_t copy_out(const std::string& s, char* out, size_t capacity, size_t* needed) {
  if (needed) *needed = s.size() + 1;
  if (!out || capacity < s.size() + 1) return FHT_E_ARG;
  std::memcpy(out, s.c_str(), s.size() + 1);
  return FHT_OK;
}

void set_error(char* error, size_t capacity, const std::string& what) {
  if (error && capacity) std::snprintf(error, capacity, "%s", what.c_str());
}

HashCache& hash_cache() {
  static HashCache cache;
  return cache;
}

struct ReplayHandle {
  Replay replay;
  std::string error;
};

bool is_file(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

}

struct fht_tracker {
  std::string model, display_name, manifest, backend, library, finder_model, finder_library, error;
  fht_host host{};
  std::unique_ptr<Tracker> instance;
};

namespace {

void tracker_log(void* user, int level, const char* message) {
  static const char* const kLevels[] = {"debug", "info", "warning", "error"};
  const auto* t = static_cast<const fht_tracker*>(user);
  std::fprintf(stderr, "[%s] %s: %s\n", t ? t->backend.c_str() : "backend", kLevels[std::clamp(level, 0, 3)],
               message ? message : "");
}

struct Resolved {
  Manifest manifest;
  const BackendLibrary* library = nullptr;
};

bool resolve_model(const CatalogOptions& options, const std::string& wanted, Resolved& out, std::string* error) {
  std::string library_path;
  if (wanted.find('/') != std::string::npos ||
      (wanted.size() > 5 && wanted.compare(wanted.size() - 5, 5, ".json") == 0)) {
    if (!load_manifest(wanted, out.manifest, error)) return false;
    for (const auto& f : out.manifest.files)
      if (!is_file(f.full)) {
        *error = f.full + " is missing";
        return false;
      }
    library_path = find_backend_library(options.backend_dirs, out.manifest.backend);
  } else {
    const auto entries = scan_catalog(options, hash_cache());
    const CatalogEntry* entry = find_model(entries, wanted);
    if (!entry) {
      *error = "no model \"" + wanted + "\" in the catalog";
      return false;
    }
    if (entry->status != ModelStatus::Ok) {
      *error = entry->manifest.display_name + ": " + entry->reason;
      return false;
    }
    out.manifest = entry->manifest;
    library_path = entry->backend_lib;
  }
  if (library_path.empty()) {
    *error = "no library for backend \"" + out.manifest.backend + "\"";
    return false;
  }
  out.library = load_backend_library(library_path, error);
  if (!out.library) return false;
  if (out.manifest.backend != out.library->info->id) {
    *error = out.library->path + " is the \"" + out.library->info->id + "\" backend, the model needs \"" +
             out.manifest.backend + "\"";
    return false;
  }
  return true;
}

std::string tracker_info(const fht_tracker& t) {
  const fht_backend_info& i = t.instance->info();
  json::Value o = json::Value::object();
  o.set("model", t.model);
  o.set("display_name", t.display_name);
  o.set("manifest", t.manifest);
  o.set("backend", t.backend);
  o.set("library", t.library);
  o.set("name", i.display_name ? i.display_name : "");
  o.set("version", i.version ? i.version : "");
  o.set("license", i.spdx_license ? i.spdx_license : "");
  o.set("caps", int64_t(i.caps));
  o.set("min_views", int64_t(i.min_views));
  o.set("max_views", int64_t(i.max_views));
  o.set("pipeline", t.finder_model.empty() ? "single" : "hybrid");
  if (!t.finder_model.empty()) {
    o.set("finder_model", t.finder_model);
    o.set("finder_library", t.finder_library);
  }
  return o.dump();
}

}

extern "C" {

uint32_t fht_core_api_version(void) { return FHT_CORE_API_VERSION; }
const char* fht_core_version(void) { return FHT_CORE_VERSION; }

int32_t fht_catalog_json(const char* install_root, char* out, size_t capacity, size_t* needed) {
  const auto entries = scan_catalog(default_catalog_options(install_root ? install_root : ""), hash_cache());
  return copy_out(catalog_json(entries).dump(), out, capacity, needed);
}

void* fht_head_start(const char* socket_name, char* error, size_t capacity) {
  auto r = std::make_unique<HeadPoseReceiver>();
  std::string e;
  if (!r->start(socket_name && *socket_name ? socket_name : FHT_HEAD_SOCKET_NAME, &e)) {
    set_error(error, capacity, e);
    return nullptr;
  }
  return r.release();
}

int32_t fht_head_at(void* receiver, int64_t t_ns, int64_t max_gap_ns, fht_pose* out, int64_t* age_ns) {
  if (!receiver || !out) return FHT_E_ARG;
  return static_cast<HeadPoseReceiver*>(receiver)->history().at(t_ns, max_gap_ns, *out, age_ns) ? FHT_OK : FHT_E_ARG;
}

int32_t fht_head_get_stats(void* receiver, fht_head_stats* out) {
  if (!receiver || !out || out->struct_size < sizeof(fht_head_stats)) return FHT_E_ARG;
  auto* r = static_cast<HeadPoseReceiver*>(receiver);
  out->received = r->received();
  out->rejected = r->rejected();
  out->last_t_ns = r->history().newest_ns();
  out->rate_hz = r->rate_hz();
  return FHT_OK;
}

void fht_head_stop(void* receiver) { delete static_cast<HeadPoseReceiver*>(receiver); }

void* fht_replay_open(const char* session_dir, char* error, size_t capacity) {
  if (!session_dir) {
    set_error(error, capacity, "no session folder");
    return nullptr;
  }
  auto h = std::make_unique<ReplayHandle>();
  std::string e;
  if (!h->replay.open(session_dir, &e)) {
    set_error(error, capacity, e);
    return nullptr;
  }
  return h.release();
}

int32_t fht_replay_info_json(void* replay, char* out, size_t capacity, size_t* needed) {
  if (!replay) return FHT_E_ARG;
  const Replay& r = static_cast<ReplayHandle*>(replay)->replay;
  json::Value info = json::Value::object();
  info.set("id", r.session()["id"]);
  info.set("title", r.session()["title"]);
  info.set("duration_s", r.session()["duration_s"]);
  info.set("fidelity", r.session()["fidelity"]);
  json::Value cams = json::Value::array();
  for (const auto& c : r.cameras()) {
    json::Value o = json::Value::object();
    o.set("name", c.name);
    o.set("width", int64_t(c.width));
    o.set("height", int64_t(c.height));
    o.set("fca_index", int64_t(c.fca_index));
    cams.push(std::move(o));
  }
  info.set("cameras", std::move(cams));
  info.set("bright_sets", uint64_t(r.size()));
  info.set("rig", r.rig_json());
  return copy_out(info.dump(), out, capacity, needed);
}

int32_t fht_replay_rig(void* replay, fht_rig* out) {
  if (!replay || !out) return FHT_E_ARG;
  auto* h = static_cast<ReplayHandle*>(replay);
  return h->replay.rig(*out, &h->error) ? FHT_OK : FHT_E_MODEL;
}

uint32_t fht_replay_count(void* replay) {
  return replay ? uint32_t(static_cast<ReplayHandle*>(replay)->replay.size()) : 0;
}

int32_t fht_replay_read(void* replay, uint32_t position, uint8_t* const* buffers, const uint64_t* capacities,
                        uint32_t count, fht_replay_set* out) {
  if (!replay || !out || out->struct_size < sizeof(fht_replay_set)) return FHT_E_ARG;
  auto* h = static_cast<ReplayHandle*>(replay);
  Replay& r = h->replay;
  if (position >= r.size()) {
    h->error = "no such set";
    return FHT_E_ARG;
  }
  const ReplaySet& s = r.set(position);
  const auto& cams = r.cameras();
  out->set_index = s.set_index;
  out->position = position;
  out->head_valid = s.head_valid ? 1 : 0;
  out->world_from_head = s.world_from_head;
  for (size_t c = 0; c < FHT_MAX_CAMERAS; ++c) {
    out->sof_ns[c] = c < cams.size() ? s.sof_ns[c] : 0;
    out->width[c] = c < cams.size() ? cams[c].width : 0;
    out->height[c] = c < cams.size() ? cams[c].height : 0;
  }
  for (uint32_t c = 0; c < count && c < cams.size(); ++c) {
    if (!buffers || !buffers[c] || s.offset[c] < 0) continue;
    if (!r.read(position, c, buffers[c], capacities ? capacities[c] : 0, false, &h->error)) return FHT_E_MODEL;
  }
  return FHT_OK;
}

const char* fht_replay_last_error(void* replay) {
  return replay ? static_cast<ReplayHandle*>(replay)->error.c_str() : "no replay";
}

void fht_replay_close(void* replay) { delete static_cast<ReplayHandle*>(replay); }

fht_tracker* fht_tracker_open(const char* install_root, const char* model, const fht_rig* rig, char* error,
                              size_t capacity) {
  if (!model || !*model || !rig || rig->struct_size < sizeof(fht_rig)) {
    set_error(error, capacity, "a model and a rig are needed");
    return nullptr;
  }
  try {
    const CatalogOptions options = default_catalog_options(install_root ? install_root : "");
    std::string wanted(model), finder_wanted;
    const auto plus = wanted.find('+');
    if (plus != std::string::npos) {
      finder_wanted = wanted.substr(plus + 1);
      wanted.resize(plus);
    }
    std::string e;
    Resolved main;
    if (!resolve_model(options, wanted, main, &e)) {
      set_error(error, capacity, e);
      return nullptr;
    }
    auto t = std::make_unique<fht_tracker>();
    t->model = main.manifest.id;
    t->display_name = main.manifest.display_name.empty() ? main.manifest.id : main.manifest.display_name;
    t->manifest = main.manifest.path;
    t->backend = main.manifest.backend;
    t->library = main.library->path;
    t->host.struct_size = sizeof(fht_host);
    t->host.log = tracker_log;
    t->host.user = t.get();
    std::unique_ptr<BackendInstance> instance =
        BackendInstance::create(*main.library, t->host, *rig, main.manifest.path, &e);
    if (!instance) {
      set_error(error, capacity, e);
      return nullptr;
    }
    if (!(main.library->info->caps & FHT_CAP_NEEDS_SEED)) {
      if (!finder_wanted.empty()) {
        set_error(error, capacity, t->display_name + " finds hands itself: it takes no finder");
        return nullptr;
      }
      t->instance = std::move(instance);
      return t.release();
    }
    if (finder_wanted.empty()) {
      const char* env = std::getenv("FHT_FINDER_MODEL");
      finder_wanted = env && *env ? env : "mercury-stock";
    }
    Resolved finder;
    if (!resolve_model(options, finder_wanted, finder, &e)) {
      set_error(error, capacity, "finder: " + e);
      return nullptr;
    }
    if (!(finder.library->info->caps & FHT_CAP_DETECT)) {
      set_error(error, capacity, "finder: " + finder.manifest.id + " doesn't find hands");
      return nullptr;
    }
    std::unique_ptr<BackendInstance> finder_instance =
        BackendInstance::create(*finder.library, t->host, *rig, finder.manifest.path, &e);
    if (!finder_instance) {
      set_error(error, capacity, "finder: " + e);
      return nullptr;
    }
    t->finder_model = finder.manifest.id;
    t->finder_library = finder.library->path;
    t->instance = std::make_unique<HybridTracker>(std::move(finder_instance), std::move(instance), finder.manifest.id);
    return t.release();
  } catch (const std::exception& ex) {
    set_error(error, capacity, ex.what());
    return nullptr;
  }
}

int32_t fht_tracker_set_param(fht_tracker* tracker, const char* key, double value) {
  if (!tracker || !key) return FHT_E_ARG;
  const int32_t rc = tracker->instance->set_param(key, value);
  tracker->error = rc == FHT_OK ? std::string() : tracker->instance->last_error();
  return rc;
}

int32_t fht_tracker_process(fht_tracker* tracker, const fht_frame_in* in, fht_frame_out* out) {
  if (!tracker || !in || !out || in->struct_size < sizeof(fht_frame_in) || out->struct_size < sizeof(fht_frame_out))
    return FHT_E_ARG;
  const int32_t rc = tracker->instance->process(*in, *out);
  tracker->error = rc == FHT_OK ? std::string() : tracker->instance->last_error();
  return rc;
}

int32_t fht_tracker_reset(fht_tracker* tracker, uint32_t hand_mask) {
  if (!tracker) return FHT_E_ARG;
  const int32_t rc = tracker->instance->reset(hand_mask);
  tracker->error = rc == FHT_OK ? std::string() : tracker->instance->last_error();
  return rc;
}

int32_t fht_tracker_info_json(fht_tracker* tracker, char* out, size_t capacity, size_t* needed) {
  if (!tracker) return FHT_E_ARG;
  return copy_out(tracker_info(*tracker), out, capacity, needed);
}

int32_t fht_tracker_params_json(fht_tracker* tracker, char* out, size_t capacity, size_t* needed) {
  if (!tracker) return FHT_E_ARG;
  return copy_out(tracker->instance->describe_params(), out, capacity, needed);
}

int32_t fht_tracker_stats_json(fht_tracker* tracker, char* out, size_t capacity, size_t* needed) {
  if (!tracker) return FHT_E_ARG;
  return copy_out(tracker->instance->stats_json(), out, capacity, needed);
}

const char* fht_tracker_last_error(const fht_tracker* tracker) {
  return tracker ? tracker->error.c_str() : "no tracker";
}

void fht_tracker_close(fht_tracker* tracker) { delete tracker; }

}
