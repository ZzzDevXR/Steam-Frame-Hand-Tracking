// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include "replay.h"

#include <fcntl.h>
#include <unistd.h>
#include <zstd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace fht {

namespace {

constexpr size_t kHeaderBytes = 64;
const char* const kCsvCameras[4] = {"slam_left", "slam_right", "upper_left", "upper_right"};

uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
uint32_t u32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
uint64_t u64(const uint8_t* p) { return uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32; }

bool pread_all(int fd, void* buf, size_t size, int64_t offset) {
  auto* p = static_cast<uint8_t*>(buf);
  while (size) {
    const ssize_t n = pread(fd, p, size, off_t(offset));
    if (n <= 0) return false;
    p += n;
    size -= size_t(n);
    offset += n;
  }
  return true;
}

bool read_file(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::stringstream s;
  s << in.rdbuf();
  out = s.str();
  return true;
}

bool zstd_stream(const std::string& in, std::string& out, std::string* error) {
  std::unique_ptr<ZSTD_DStream, size_t (*)(ZSTD_DStream*)> ds(ZSTD_createDStream(), ZSTD_freeDStream);
  ZSTD_initDStream(ds.get());
  ZSTD_inBuffer ib{in.data(), in.size(), 0};
  std::string chunk(ZSTD_DStreamOutSize(), '\0');
  out.clear();
  while (ib.pos < ib.size) {
    ZSTD_outBuffer ob{chunk.data(), chunk.size(), 0};
    const size_t r = ZSTD_decompressStream(ds.get(), &ob, &ib);
    if (ZSTD_isError(r)) {
      if (error) *error = std::string("zstd: ") + ZSTD_getErrorName(r);
      return false;
    }
    out.append(chunk.data(), ob.pos);
  }
  return true;
}

template <typename F>
void parse_csv(const std::string& text, F&& row) {
  std::vector<std::string> fields;
  std::string field;
  bool quoted = false, any = false;
  for (size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    if (quoted) {
      if (c == '"') {
        if (i + 1 < text.size() && text[i + 1] == '"') {
          field += '"';
          ++i;
        } else {
          quoted = false;
        }
      } else {
        field += c;
      }
      continue;
    }
    if (c == '"') {
      quoted = true;
      any = true;
    } else if (c == ',') {
      fields.push_back(std::move(field));
      field.clear();
      any = true;
    } else if (c == '\n') {
      fields.push_back(std::move(field));
      field.clear();
      row(fields);
      fields.clear();
      any = false;
    } else if (c != '\r') {
      field += c;
      any = true;
    }
  }
  if (any) {
    fields.push_back(std::move(field));
    row(fields);
  }
}

[[maybe_unused]] uint32_t crc32c_table(const uint8_t* p, size_t n, uint32_t crc) {
  static uint32_t table[256];
  static bool ready = [] {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;
      table[i] = c;
    }
    return true;
  }();
  (void)ready;
  while (n--) crc = table[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
  return crc;
}

}

uint32_t crc32c(const void* data, size_t size, uint32_t crc) {
  const auto* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
#if defined(__ARM_FEATURE_CRC32)
  while (size >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8;
    size -= 8;
  }
  while (size--) crc = __crc32cb(crc, *p++);
#else
  crc = crc32c_table(p, size, crc);
#endif
  return ~crc;
}

void pavg_decode(const uint8_t* residual, uint8_t* image, uint32_t width, uint32_t height) {
  if (!width || !height) return;
  uint8_t left = 0;
  for (uint32_t x = 0; x < width; ++x) {
    left = uint8_t(residual[x] + left);
    image[x] = left;
  }
  for (uint32_t y = 1; y < height; ++y) {
    const uint8_t* up = image + size_t(y - 1) * width;
    const uint8_t* r = residual + size_t(y) * width;
    uint8_t* row = image + size_t(y) * width;
    uint32_t a = up[0];
    row[0] = uint8_t(r[0] + a);
    a = row[0];
    for (uint32_t x = 1; x < width; ++x) {
      a = uint8_t(r[x] + ((a + up[x]) >> 1));
      row[x] = uint8_t(a);
    }
  }
}

void pavg_encode(const uint8_t* image, uint8_t* residual, uint32_t width, uint32_t height) {
  for (uint32_t y = 0; y < height; ++y)
    for (uint32_t x = 0; x < width; ++x) {
      const uint32_t a = x > 0 ? image[size_t(y) * width + x - 1] : y > 0 ? image[size_t(y - 1) * width + x] : 0;
      const uint32_t b = y > 0 ? image[size_t(y - 1) * width + x] : a;
      residual[size_t(y) * width + x] = uint8_t(image[size_t(y) * width + x] - ((a + b) >> 1));
    }
}

Replay::~Replay() {
  for (auto& c : cameras_)
    if (c.fd >= 0) close(c.fd);
}

bool Replay::open(const std::string& dir, std::string* error) {
  auto fail = [&](const std::string& what) {
    if (error) *error = dir + ": " + what;
    return false;
  };
  dir_ = dir;
  std::string e;
  if (!json::parse_file(dir + "/session.json", session_, &e)) return fail(e);
  if (session_["format"].as_string() != "frame-session" || session_["format_version"].as_int() != 1)
    return fail("not a Frame Session Recorder session (format 1)");
  if (session_["codecs"]["bright"].as_string() == "jpeg")
    return fail("JPEG sessions can't be replayed for tracking (record lossless)");
  for (const auto& c : session_["cameras"].items()) {
    if (cameras_.size() == FHT_MAX_CAMERAS) break;
    ReplayCamera cam;
    cam.name = c["name"].as_string();
    cam.width = uint32_t(c["width"].as_int());
    cam.height = uint32_t(c["height"].as_int());
    cam.fca_index = uint32_t(c["fca_index"].as_int());
    const std::string file = c["bright_file"].as_string();
    if (cam.name.empty() || !cam.width || !cam.height || file.empty()) continue;
    cam.bright_path = dir + "/" + file;
    cam.fd = ::open(cam.bright_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (cam.fd < 0) return fail(file + ": cannot open");
    uint8_t h[kHeaderBytes];
    if (!pread_all(cam.fd, h, sizeof h, 0)) return fail(file + ": short file header");
    if (std::memcmp(h, "FSRF", 4) != 0 || u16(h + 4) != 1 || u16(h + 6) != kHeaderBytes)
      return fail(file + ": not a format-1 frames file");
    if (crc32c(h, 60) != u32(h + 60)) return fail(file + ": file header CRC mismatch");
    char name[17] = {};
    std::memcpy(name, h + 8, 16);
    if (cam.name != name || u16(h + 24) != cam.width || u16(h + 26) != cam.height || u16(h + 28) != cam.width ||
        h[30] != 1 || h[31] != 0 || u32(h + 48) != kHeaderBytes)
      return fail(file + ": header doesn't match session.json");
    cameras_.push_back(std::move(cam));
  }
  if (cameras_.empty()) return fail("no recorded cameras");
  json::parse_file(dir + "/calibration/rig.json", rig_, nullptr);
  return load_sets(error);
}

bool Replay::load_sets(std::string* error) {
  std::string raw, text, e;
  if (!read_file(dir_ + "/sets.csv.zst", raw)) {
    if (error) *error = dir_ + ": sets.csv.zst missing";
    return false;
  }
  if (!zstd_stream(raw, text, &e)) {
    if (error) *error = dir_ + "/sets.csv.zst: " + e;
    return false;
  }
  std::map<std::string, size_t> col;
  bool header = true;
  std::string bad;
  parse_csv(text, [&](const std::vector<std::string>& f) {
    if (header) {
      for (size_t i = 0; i < f.size(); ++i) col[f[i]] = i;
      header = false;
      return;
    }
    auto get = [&](const std::string& name) -> const std::string& {
      static const std::string empty;
      auto it = col.find(name);
      return it != col.end() && it->second < f.size() ? f[it->second] : empty;
    };
    if (get("phase") != "bright") return;
    ReplaySet s;
    s.ring_id = std::strtoull(get("ring_id").c_str(), nullptr, 10);
    s.set_index = std::strtoull(get("set_index").c_str(), nullptr, 10);
    bool any = false;
    for (size_t c = 0; c < cameras_.size(); ++c) {
      const std::string& off = get(cameras_[c].name + "_offset");
      const std::string& sof = get(cameras_[c].name + "_sof_ns");
      if (!off.empty()) {
        s.offset[c] = std::strtoll(off.c_str(), nullptr, 10);
        any = true;
      }
      if (!sof.empty()) s.sof_ns[c] = std::strtoll(sof.c_str(), nullptr, 10);
    }
    if (!any) return;
    s.head_valid = get("head_valid") == "1";
    if (s.head_valid) {
      s.world_from_head.p[0] = std::strtof(get("head_px_m").c_str(), nullptr);
      s.world_from_head.p[1] = std::strtof(get("head_py_m").c_str(), nullptr);
      s.world_from_head.p[2] = std::strtof(get("head_pz_m").c_str(), nullptr);
      s.world_from_head.q[0] = std::strtof(get("head_qx").c_str(), nullptr);
      s.world_from_head.q[1] = std::strtof(get("head_qy").c_str(), nullptr);
      s.world_from_head.q[2] = std::strtof(get("head_qz").c_str(), nullptr);
      s.world_from_head.q[3] = std::strtof(get("head_qw").c_str(), nullptr);
    } else {
      s.world_from_head.q[3] = 1;
    }
    sets_.push_back(s);
  });
  (void)kCsvCameras;
  if (sets_.empty()) {
    if (error) *error = dir_ + ": no bright sets in sets.csv.zst";
    return false;
  }
  return true;
}

bool Replay::rig(fht_rig& out, std::string* error) const {
  std::memset(&out, 0, sizeof out);
  out.struct_size = sizeof out;
  if (!rig_.is_object()) {
    if (error) *error = dir_ + ": calibration/rig.json missing";
    return false;
  }
  for (const auto& cam : cameras_) {
    const json::Value* found = nullptr;
    for (const auto& c : rig_["cameras"].items())
      if (c["name"].as_string() == cam.name) found = &c;
    if (!found) {
      if (error) *error = dir_ + ": rig.json has no calibration for " + cam.name;
      return false;
    }
    const json::Value& c = *found;
    fht_camera& o = out.cameras[out.num_cameras++];
    o.camera_id = cam.fca_index;
    std::snprintf(o.name, sizeof o.name, "%s", cam.name.c_str());
    o.width = cam.width;
    o.height = cam.height;
    const double fx = c["fx"].as_number(), fy = c["fy"].as_number(), cx = c["cx"].as_number(), cy = c["cy"].as_number();
    const double K[9] = {fx, 0, cx, 0, fy, cy, 0, 0, 1};
    std::memcpy(o.K, K, sizeof K);
    for (int k = 0; k < 4; ++k) o.kb4[k] = c["k"][size_t(k)].as_number();
    const json::Value& T = c["T_head_from_camera"];
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < 4; ++k) o.head_from_camera[r * 4 + k] = T[size_t(r)][size_t(k)].as_number(r == k ? 1 : 0);
    const double deg = c["image_circle_deg"].as_number(0);
    if (deg > 0 && deg < 360) {
      const double th = deg * M_PI / 360.0;
      const double th2 = th * th;
      const double r = th * (1 + o.kb4[0] * th2 + o.kb4[1] * th2 * th2 + o.kb4[2] * th2 * th2 * th2 +
                             o.kb4[3] * th2 * th2 * th2 * th2) * fx;
      o.image_circle[0] = float(cx / cam.width);
      o.image_circle[1] = float(cy / cam.height);
      o.image_circle[2] = float(r / cam.width);
    }
  }
  return true;
}

bool Replay::read(size_t position, size_t camera, uint8_t* out, size_t capacity, bool verify_payload,
                  std::string* error) {
  auto fail = [&](const std::string& what) {
    if (error) *error = what;
    return false;
  };
  if (position >= sets_.size() || camera >= cameras_.size()) return fail("no such set or camera");
  const ReplaySet& s = sets_[position];
  const ReplayCamera& cam = cameras_[camera];
  if (s.offset[camera] < 0) return fail(cam.name + ": not recorded in set " + std::to_string(s.set_index));
  const size_t pixels = size_t(cam.width) * cam.height;
  if (capacity < pixels) return fail(cam.name + ": buffer too small");
  uint8_t h[kHeaderBytes];
  if (!pread_all(cam.fd, h, sizeof h, s.offset[camera])) return fail(cam.name + ": short record header");
  if (std::memcmp(h, "FRM1", 4) != 0 || u16(h + 4) != kHeaderBytes) return fail(cam.name + ": bad record magic");
  if (crc32c(h, 60) != u32(h + 60)) return fail(cam.name + ": record header CRC mismatch");
  const uint8_t codec = h[6], flags = h[7];
  if (flags & 1) return fail(cam.name + ": the record is a dark frame");
  if (u64(h + 16) != s.set_index) return fail(cam.name + ": record belongs to another set");
  const uint32_t payload = u32(h + 44), meta = u32(h + 48);
  payload_.resize(payload + (verify_payload ? meta : 0));
  if (!pread_all(cam.fd, payload_.data(), payload_.size(), s.offset[camera] + int64_t(kHeaderBytes)))
    return fail(cam.name + ": short record");
  if (verify_payload && crc32c(payload_.data(), payload_.size()) != u32(h + 56))
    return fail(cam.name + ": payload CRC mismatch");
  bytes_in_ = payload;
  switch (codec) {
    case 0:
      if (payload != pixels) return fail(cam.name + ": raw payload size mismatch");
      std::memcpy(out, payload_.data(), pixels);
      return true;
    case 1:
    case 2: {
      uint8_t* dst = codec == 2 ? out : nullptr;
      if (codec == 1) {
        residual_.resize(pixels);
        dst = residual_.data();
      }
      const size_t n = ZSTD_decompress(dst, pixels, payload_.data(), payload);
      if (ZSTD_isError(n)) return fail(cam.name + ": zstd: " + ZSTD_getErrorName(n));
      if (n != pixels) return fail(cam.name + ": decoded size mismatch");
      if (codec == 1) pavg_decode(residual_.data(), out, cam.width, cam.height);
      return true;
    }
    case 3: return fail(cam.name + ": JPEG frames aren't supported");
    default: return fail(cam.name + ": unknown codec " + std::to_string(codec));
  }
}

}
