// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include "head_pose.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "fht/head_pose_packet.h"

namespace fht {

namespace {

int64_t now_raw_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

}

fht_pose slerp_pose(const fht_pose& a, const fht_pose& b, double t) {
  fht_pose out{};
  for (int i = 0; i < 3; ++i) out.p[i] = float(a.p[i] + (b.p[i] - a.p[i]) * t);
  double qa[4] = {a.q[0], a.q[1], a.q[2], a.q[3]}, qb[4] = {b.q[0], b.q[1], b.q[2], b.q[3]};
  double dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
  if (dot < 0) {
    for (double& v : qb) v = -v;
    dot = -dot;
  }
  double wa, wb;
  if (dot > 0.9995) {
    wa = 1 - t;
    wb = t;
  } else {
    const double theta = std::acos(std::min(1.0, dot)), s = std::sin(theta);
    wa = std::sin((1 - t) * theta) / s;
    wb = std::sin(t * theta) / s;
  }
  double q[4], n = 0;
  for (int i = 0; i < 4; ++i) {
    q[i] = wa * qa[i] + wb * qb[i];
    n += q[i] * q[i];
  }
  n = std::sqrt(n);
  for (int i = 0; i < 4; ++i) out.q[i] = float(n > 0 ? q[i] / n : (i == 3 ? 1 : 0));
  return out;
}

HeadPoseHistory::HeadPoseHistory(size_t capacity) : ring_(std::max<size_t>(capacity, 2)) {}

void HeadPoseHistory::push(int64_t t_ns, const fht_pose& pose) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (count_ && t_ns <= get(count_ - 1).t_ns) return;
  if (count_ == ring_.size()) {
    start_ = (start_ + 1) % ring_.size();
    --count_;
  }
  ring_[(start_ + count_) % ring_.size()] = Sample{t_ns, pose};
  ++count_;
}

bool HeadPoseHistory::at(int64_t t_ns, int64_t max_gap_ns, fht_pose& out, int64_t* age_ns) const {
  if (max_gap_ns <= 0) max_gap_ns = 50000000;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!count_) return false;
  size_t lo = 0, hi = count_;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (get(mid).t_ns < t_ns) lo = mid + 1;
    else hi = mid;
  }
  if (lo < count_ && get(lo).t_ns == t_ns) {
    out = get(lo).pose;
    if (age_ns) *age_ns = 0;
    return true;
  }
  if (lo == 0 || lo == count_) {
    const Sample& s = lo == 0 ? get(0) : get(count_ - 1);
    const int64_t d = std::llabs(s.t_ns - t_ns);
    if (age_ns) *age_ns = d;
    if (d > max_gap_ns / 2) return false;
    out = s.pose;
    return true;
  }
  const Sample& a = get(lo - 1);
  const Sample& b = get(lo);
  if (b.t_ns - a.t_ns > max_gap_ns) {
    if (age_ns) *age_ns = std::min(t_ns - a.t_ns, b.t_ns - t_ns);
    return false;
  }
  out = slerp_pose(a.pose, b.pose, double(t_ns - a.t_ns) / double(b.t_ns - a.t_ns));
  if (age_ns) *age_ns = std::min(t_ns - a.t_ns, b.t_ns - t_ns);
  return true;
}

size_t HeadPoseHistory::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return count_;
}

int64_t HeadPoseHistory::newest_ns() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return count_ ? get(count_ - 1).t_ns : 0;
}

void HeadPoseHistory::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  start_ = count_ = 0;
}

bool HeadPoseReceiver::accept(const void* data, size_t size, bool same_user) {
  fht_head_packet p;
  if (!same_user || size != sizeof p) {
    ++rejected_;
    return false;
  }
  std::memcpy(&p, data, sizeof p);
  if (p.magic[0] != FHT_HEAD_MAGIC0 || p.magic[1] != FHT_HEAD_MAGIC1 || p.magic[2] != FHT_HEAD_MAGIC2 ||
      p.magic[3] != FHT_HEAD_MAGIC3 || p.version != FHT_HEAD_VERSION) {
    ++rejected_;
    return false;
  }
  ++received_;
  if (!(p.flags & FHT_HEAD_VALID)) return true;
  fht_pose pose{};
  std::memcpy(pose.p, p.p, sizeof pose.p);
  std::memcpy(pose.q, p.q, sizeof pose.q);
  history_.push(p.t_raw_ns, pose);
  const int64_t now = now_raw_ns();
  std::lock_guard<std::mutex> lock(rate_mutex_);
  arrivals_.push_back(now);
  if (arrivals_.size() > 2048 || (arrivals_.size() > 1 && now - arrivals_.front() > 1000000000)) {
    auto keep = std::find_if(arrivals_.begin(), arrivals_.end(), [&](int64_t t) { return now - t <= 1000000000; });
    arrivals_.erase(arrivals_.begin(), keep);
  }
  return true;
}

double HeadPoseReceiver::rate_hz() const {
  const int64_t now = now_raw_ns();
  std::lock_guard<std::mutex> lock(rate_mutex_);
  return double(std::count_if(arrivals_.begin(), arrivals_.end(), [&](int64_t t) { return now - t <= 1000000000; }));
}

bool HeadPoseReceiver::start(const std::string& name, std::string* error) {
  if (fd_ >= 0) return true;
  fd_ = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  if (fd_ < 0) {
    if (error) *error = std::string("socket: ") + std::strerror(errno);
    return false;
  }
  int one = 1;
  setsockopt(fd_, SOL_SOCKET, SO_PASSCRED, &one, sizeof one);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (name.size() + 1 > sizeof addr.sun_path) {
    if (error) *error = "socket name too long";
    close(fd_);
    fd_ = -1;
    return false;
  }
  std::memcpy(addr.sun_path + 1, name.data(), name.size());
  const socklen_t len = socklen_t(offsetof(sockaddr_un, sun_path) + 1 + name.size());
  if (bind(fd_, reinterpret_cast<sockaddr*>(&addr), len) != 0) {
    if (error)
      *error = "bind @" + name + ": " + std::strerror(errno) + (errno == EADDRINUSE ? " (another tracker is running?)" : "");
    close(fd_);
    fd_ = -1;
    return false;
  }
  stop_ = false;
  thread_ = std::thread([this] { loop(); });
  return true;
}

void HeadPoseReceiver::stop() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  if (fd_ >= 0) close(fd_);
  fd_ = -1;
}

void HeadPoseReceiver::loop() {
  const uid_t me = getuid();
  alignas(8) unsigned char buf[256];
  alignas(cmsghdr) unsigned char control[CMSG_SPACE(sizeof(ucred))];
  while (!stop_) {
    pollfd pfd{fd_, POLLIN, 0};
    const int r = poll(&pfd, 1, 200);
    if (r <= 0) continue;
    iovec iov{buf, sizeof buf};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof control;
    const ssize_t n = recvmsg(fd_, &msg, MSG_DONTWAIT);
    if (n < 0) continue;
    bool same_user = false;
    for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
      if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_CREDENTIALS) {
        ucred cred;
        std::memcpy(&cred, CMSG_DATA(c), sizeof cred);
        same_user = cred.uid == me;
      }
    }
    accept(buf, size_t(n), same_user);
  }
}

}
