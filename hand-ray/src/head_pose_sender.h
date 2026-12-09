// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fht/head_pose_packet.h"
#include "hand_ray_model.h"

namespace fhr {

class HeadPoseSender {
 public:
  ~HeadPoseSender() {
    if (fd_ >= 0) close(fd_);
  }

  void send(int64_t now_ns, int64_t t_raw_ns, const Pose& pose, bool valid, bool running_ok) {
    if (now_ns < retry_after_ns_) return;
    if (fd_ < 0) {
      fd_ = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
      if (fd_ < 0) {
        retry_after_ns_ = now_ns + 1'000'000'000;
        return;
      }
      std::memset(&addr_, 0, sizeof addr_);
      addr_.sun_family = AF_UNIX;
      const size_t n = std::strlen(FHT_HEAD_SOCKET_NAME);
      std::memcpy(addr_.sun_path + 1, FHT_HEAD_SOCKET_NAME, n);
      len_ = socklen_t(offsetof(sockaddr_un, sun_path) + 1 + n);
    }
    fht_head_packet p{};
    std::memcpy(p.magic, "FHH1", 4);
    p.version = FHT_HEAD_VERSION;
    p.sequence = ++sequence_;
    p.flags = (valid ? uint32_t(FHT_HEAD_VALID) : 0u) | (running_ok ? uint32_t(FHT_HEAD_RUNNING_OK) : 0u);
    p.t_raw_ns = t_raw_ns;
    p.p[0] = float(pose.position.x);
    p.p[1] = float(pose.position.y);
    p.p[2] = float(pose.position.z);
    p.q[0] = float(pose.rotation.x);
    p.q[1] = float(pose.rotation.y);
    p.q[2] = float(pose.rotation.z);
    p.q[3] = float(pose.rotation.w);
    if (sendto(fd_, &p, sizeof p, MSG_DONTWAIT | MSG_NOSIGNAL, reinterpret_cast<const sockaddr*>(&addr_), len_) ==
        ssize_t(sizeof p)) {
      ++sent_;
      return;
    }
    if (errno == ECONNREFUSED || errno == ENOENT) {
      ++no_listener_;
      retry_after_ns_ = now_ns + 1'000'000'000;
    } else {
      ++dropped_;
    }
  }

  uint64_t sent() const { return sent_; }
  uint64_t no_listener() const { return no_listener_; }
  uint64_t dropped() const { return dropped_; }

 private:
  int fd_ = -1;
  sockaddr_un addr_{};
  socklen_t len_ = 0;
  int64_t retry_after_ns_ = 0;
  uint32_t sequence_ = 0;
  uint64_t sent_ = 0, no_listener_ = 0, dropped_ = 0;
};

}
