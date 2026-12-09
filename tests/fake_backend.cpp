// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "fht/fht_backend.h"

namespace {

struct Fake {
  fht_rig rig{};
  std::string error;
  double gain = 1.0;
  uint64_t frames = 0;
};

const fht_backend_info kInfo = {
    sizeof(fht_backend_info), FHT_ABI_MAJOR, FHT_ABI_MINOR, "fake", "Fake backend", "1.0", "MIT",
    FHT_CAP_DETECT | FHT_CAP_JOINT_CONFIDENCE, 1, 4, 0};

const fht_backend_info* info() { return &kInfo; }

int32_t create(const fht_host* host, const fht_rig* rig, const char* manifest, fht_backend** out) {
  if (!host || !rig || !out) return FHT_E_ARG;
  auto* f = new Fake();
  f->rig = *rig;
  *out = reinterpret_cast<fht_backend*>(f);
  if (manifest && std::strstr(manifest, "broken")) {
    f->error = "the manifest says broken";
    return FHT_E_MODEL;
  }
  if (host->log) host->log(host->user, FHT_LOG_INFO, "fake backend created");
  return FHT_OK;
}

int32_t describe_params(fht_backend*, char* json, size_t capacity) {
  const char* text = "[{\"name\":\"gain\",\"min\":0,\"max\":10,\"default\":1,\"live\":true}]";
  if (std::strlen(text) + 1 > capacity) return FHT_E_ARG;
  std::memcpy(json, text, std::strlen(text) + 1);
  return FHT_OK;
}

int32_t set_param(fht_backend* b, const char* key, double value) {
  auto* f = reinterpret_cast<Fake*>(b);
  if (std::strcmp(key, "gain") != 0) {
    f->error = std::string("unknown parameter ") + key;
    return FHT_E_UNSUPPORTED;
  }
  f->gain = value;
  return FHT_OK;
}

int32_t process(fht_backend* b, const fht_frame_in* in, fht_frame_out* out) {
  auto* f = reinterpret_cast<Fake*>(b);
  if (!in || !out || in->struct_size < sizeof(fht_frame_in) || out->struct_size < sizeof(fht_frame_out))
    return FHT_E_VERSION;
  ++f->frames;
  fht_hand& h = out->hands[0];
  h.state = in->num_images ? FHT_HAND_TRACKED : FHT_HAND_NONE;
  h.views_used_mask = (1u << in->num_images) - 1u;
  h.hand_confidence = 0.75f;
  for (int j = 0; j < FHT_JOINTS; ++j) {
    h.joints[j].head_from_joint.p[2] = float(-0.4 * f->gain);
    h.joints[j].confidence = 0.5f;
  }
  if (in->paused_mask & 2u) out->hands[1].reason = FHT_REASON_PAUSED;
  return FHT_OK;
}

int32_t reset(fht_backend* b, uint32_t) {
  reinterpret_cast<Fake*>(b)->frames = 0;
  return FHT_OK;
}

int32_t stats_json(fht_backend* b, char* json, size_t capacity) {
  const int n = std::snprintf(json, capacity, "{\"frames\":%llu}",
                              (unsigned long long)reinterpret_cast<Fake*>(b)->frames);
  return n > 0 && size_t(n) < capacity ? FHT_OK : FHT_E_ARG;
}

const char* last_error(const fht_backend* b) { return reinterpret_cast<const Fake*>(b)->error.c_str(); }

void destroy(fht_backend* b) { delete reinterpret_cast<Fake*>(b); }

const fht_backend_api kApi = {sizeof(fht_backend_api), info, create, describe_params, set_param, process,
                              reset, stats_json, last_error, destroy};

}

extern "C" FHT_EXPORT const fht_backend_api* fht_backend_entry(uint32_t major, uint32_t) {
  if (const char* refuse = std::getenv("FHT_FAKE_REFUSE"); refuse && refuse[0] == '1') return nullptr;
  return major == FHT_ABI_MAJOR ? &kApi : nullptr;
}
