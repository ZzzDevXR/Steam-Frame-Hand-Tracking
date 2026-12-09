// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "fht/head_pose_packet.h"
#include "head_pose.h"

int main(int argc, char** argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 10;
  fht::HeadPoseReceiver r;
  std::string error;
  if (!r.start(FHT_HEAD_SOCKET_NAME, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  for (int s = 0; s < seconds; ++s) {
    sleep(1);
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    const int64_t now = int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
    fht_pose p{};
    int64_t age = 0;
    const bool ok = r.history().at(r.history().newest_ns(), 0, p, &age);
    std::printf("%2ds: %.0f poses/s (%llu received, %llu rejected), newest %.1f ms old", s + 1, r.rate_hz(),
                (unsigned long long)r.received(), (unsigned long long)r.rejected(),
                r.history().newest_ns() ? (now - r.history().newest_ns()) / 1e6 : -1.0);
    if (ok) std::printf(", head at %.3f %.3f %.3f", p.p[0], p.p[1], p.p[2]);
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}
