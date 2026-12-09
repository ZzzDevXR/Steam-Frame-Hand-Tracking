// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <time.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "replay.h"

namespace {

double now_ms() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <session folder> [--decode N] [--verify] [--png DIR]\n", argv[0]);
    return 2;
  }
  size_t decode = 100;
  bool verify = false;
  std::string png;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--decode") && i + 1 < argc) decode = std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--verify")) verify = true;
    else if (!std::strcmp(argv[i], "--png") && i + 1 < argc) png = argv[++i];
  }
  fht::Replay r;
  std::string error;
  if (!r.open(argv[1], &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::printf("session %s \"%s\": %zu bright sets, %.1f s\n", r.session()["id"].as_string().c_str(),
              r.session()["title"].as_string().c_str(), r.size(), r.session()["duration_s"].as_number());
  fht_rig rig;
  if (r.rig(rig, &error)) {
    for (uint32_t c = 0; c < rig.num_cameras; ++c) {
      const fht_camera& cam = rig.cameras[c];
      std::printf("  %-11s fca %u %ux%u f %.1f c %.1f,%.1f kb4 %.4f %.4f %.4f %.4f head<-cam t %.3f %.3f %.3f\n",
                  cam.name, cam.camera_id, cam.width, cam.height, cam.K[0], cam.K[2], cam.K[5], cam.kb4[0],
                  cam.kb4[1], cam.kb4[2], cam.kb4[3], cam.head_from_camera[3], cam.head_from_camera[7],
                  cam.head_from_camera[11]);
    }
  } else {
    std::printf("  rig: %s\n", error.c_str());
  }
  size_t ref = 0;
  for (size_t c = 0; c < r.cameras().size(); ++c)
    if (r.cameras()[c].name == "slam_right") ref = c;
  std::vector<double> gaps, skews;
  size_t head = 0;
  for (size_t i = 0; i < r.size(); ++i) {
    const auto& s = r.set(i);
    head += s.head_valid;
    if (i) gaps.push_back((s.sof_ns[ref] - r.set(i - 1).sof_ns[ref]) / 1e6);
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (size_t c = 0; c < r.cameras().size(); ++c)
      if (s.sof_ns[c]) {
        lo = std::min(lo, s.sof_ns[c]);
        hi = std::max(hi, s.sof_ns[c]);
      }
    if (hi >= lo) skews.push_back((hi - lo) / 1e6);
  }
  auto pct = [](std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(p * (v.size() - 1) + 0.5))];
  };
  std::printf("  set spacing ms: p50 %.2f p95 %.2f max %.2f; camera skew in a set ms: p50 %.2f max %.2f; "
              "head pose in %zu of %zu sets\n",
              pct(gaps, 0.5), pct(gaps, 0.95), pct(gaps, 1.0), pct(skews, 0.5), pct(skews, 1.0), head, r.size());

  decode = std::min(decode, r.size());
  std::vector<std::vector<uint8_t>> buf(r.cameras().size());
  for (size_t c = 0; c < buf.size(); ++c) buf[c].resize(size_t(r.cameras()[c].width) * r.cameras()[c].height);
  double ms = 0, worst = 0;
  uint64_t in_bytes = 0, out_bytes = 0;
  std::vector<double> mean_gray(buf.size(), 0);
  for (size_t k = 0; k < decode; ++k) {
    const size_t pos = decode > 1 ? k * (r.size() - 1) / (decode - 1) : 0;
    const double t0 = now_ms();
    for (size_t c = 0; c < buf.size(); ++c) {
      if (r.set(pos).offset[c] < 0) continue;
      if (!r.read(pos, c, buf[c].data(), buf[c].size(), verify, &error)) {
        std::fprintf(stderr, "set %zu: %s\n", pos, error.c_str());
        return 1;
      }
      in_bytes += r.bytes_in();
      out_bytes += buf[c].size();
      uint64_t sum = 0;
      for (size_t p = 0; p < buf[c].size(); p += 64) sum += buf[c][p];
      mean_gray[c] += double(sum) / double((buf[c].size() + 63) / 64);
      if (k == 0 && !png.empty()) {
        const std::string path = png + "/" + r.cameras()[c].name + ".pgm";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
          std::fprintf(f, "P5\n%u %u\n255\n", r.cameras()[c].width, r.cameras()[c].height);
          std::fwrite(buf[c].data(), 1, buf[c].size(), f);
          std::fclose(f);
        }
      }
    }
    const double dt = now_ms() - t0;
    ms += dt;
    worst = std::max(worst, dt);
  }
  if (decode) {
    std::printf("  decoded %zu sets%s: %.2f ms per set (worst %.2f), compression %.2fx\n", decode,
                verify ? " with payload CRC" : "", ms / decode, worst, double(out_bytes) / double(std::max<uint64_t>(in_bytes, 1)));
    for (size_t c = 0; c < buf.size(); ++c)
      std::printf("  %-11s mean gray %.1f\n", r.cameras()[c].name.c_str(), mean_gray[c] / decode);
  }
  return 0;
}
