// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "hand_ray_model.h"
#include "wrist_button.h"

namespace {

int failures = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "%s:%d: FAILED %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol; }

using fhr::Vec3;
using Joints = std::array<fhr::Xform, fhr::kXrJoints>;

Joints flat_hand(Vec3 wrist, bool right) {
  Joints j{};
  for (auto& x : j) x = {wrist, {1, 0, 0, 0}};
  const double thumb_side = right ? -1 : 1;
  j[fhr::kWrist].p = wrist;
  j[fhr::kMiddleProximal].p = wrist + Vec3{0, 0, -0.09};
  j[fhr::kIndexProximal].p = wrist + Vec3{0.022 * thumb_side, 0, -0.085};
  j[fhr::kLittleProximal].p = wrist + Vec3{-0.025 * thumb_side, 0, -0.08};
  return j;
}

Joints finger_at(Vec3 tip) {
  Joints j{};
  for (auto& x : j) x = {tip + Vec3{0, 0.05, 0.1}, {1, 0, 0, 0}};
  j[fhr::kIndexTip].p = tip;
  return j;
}

constexpr int64_t kMs = 1'000'000;

void test_spot() {
  const fhr::WristButtonParams p;
  for (const bool right : {false, true}) {
    const Joints hand = flat_hand({0.1, -0.25, -0.35}, right);
    Vec3 spot, normal;
    CHECK(fhr::wrist_button_spot(hand, right, p, spot, normal));
    CHECK(near(normal.x, 0) && near(normal.y, 1) && near(normal.z, 0));
    CHECK(near(spot.x, 0.1) && near(spot.y, -0.25 + p.up_m) && near(spot.z, -0.35 + p.back_m));
    CHECK(fhr::wrist_button_spot(hand, !right, p, spot, normal) && near(normal.y, -1));
  }
  Joints squashed = flat_hand({0, -0.25, -0.35}, false);
  squashed[fhr::kMiddleProximal].p = squashed[fhr::kWrist].p;
  Vec3 spot, normal;
  CHECK(!fhr::wrist_button_spot(squashed, false, fhr::WristButtonParams{}, spot, normal));
}

void test_press() {
  fhr::WristButtonParams p;
  const Joints wrist = flat_hand({0.05, -0.25, -0.35}, false);
  Vec3 spot, normal;
  fhr::wrist_button_spot(wrist, false, p, spot, normal);
  const Joints on = finger_at(spot + Vec3{0, 0.012, 0});
  const Joints off = finger_at(spot + Vec3{0, 0.08, 0});
  fhr::WristButton b;
  int64_t t = 1000 * kMs;
  using E = fhr::WristButton::Event;
  CHECK(b.update(t, &wrist, false, &off, p) == E::None && !b.touching());
  CHECK(b.update(t += 33 * kMs, &wrist, false, &on, p) == E::Touched && b.touching());
  const int64_t start = t;
  CHECK(b.update(start + 600 * kMs, &wrist, false, &on, p) == E::None && near(b.progress(), 0.5, 1e-9));
  CHECK(!b.pressed(start + 600 * kMs));
  CHECK(b.update(start + 1190 * kMs, &wrist, false, &on, p) == E::None && !b.fired());
  CHECK(b.update(start + 1210 * kMs, &wrist, false, &on, p) == E::Pressed && b.fired() && near(b.progress(), 1));
  CHECK(b.pressed(start + 1300 * kMs) && !b.pressed(start + 1411 * kMs));
  CHECK(b.update(start + 1500 * kMs, &wrist, false, &on, p) == E::None);
  CHECK(b.update(start + 1600 * kMs, &wrist, false, &off, p) == E::None && !b.touching());
  CHECK(b.update(start + 1700 * kMs, &wrist, false, &on, p) == E::Touched);
  CHECK(!b.fired() && near(b.progress(), 0));
}

void test_let_go_and_gaps() {
  fhr::WristButtonParams p;
  const Joints wrist = flat_hand({0.05, -0.25, -0.35}, false);
  Vec3 spot, normal;
  fhr::wrist_button_spot(wrist, false, p, spot, normal);
  const Joints on = finger_at(spot);
  const Joints edge = finger_at(spot + Vec3{0, 0, 0.036});
  const Joints off = finger_at(spot + Vec3{0, 0, 0.05});
  using E = fhr::WristButton::Event;
  fhr::WristButton b;
  int64_t t = 5000 * kMs;
  CHECK(b.update(t, &wrist, false, &edge, p) == E::None);
  CHECK(b.update(t += 30 * kMs, &wrist, false, &on, p) == E::Touched);
  CHECK(b.update(t += 300 * kMs, &wrist, false, &edge, p) == E::None && b.touching());
  CHECK(b.update(t += 100 * kMs, nullptr, false, nullptr, p) == E::None && b.touching());
  CHECK(b.update(t += 100 * kMs, &wrist, false, &on, p) == E::None && b.touching());
  CHECK(b.update(t += 100 * kMs, &wrist, false, &off, p) == E::Released && !b.touching());
  CHECK(near(b.released_after_s(), 0.6, 1e-6));
  CHECK(b.update(t += 30 * kMs, &wrist, false, &on, p) == E::Touched);
  CHECK(b.update(t += 100 * kMs, nullptr, false, nullptr, p) == E::None && b.touching());
  CHECK(b.update(t += 300 * kMs, nullptr, false, nullptr, p) == E::Released && !b.touching());
}

void test_facing() {
  fhr::WristButtonParams p;
  const Joints wrist = flat_hand({0.0, -0.25, -0.35}, false);
  Vec3 spot, normal;
  fhr::wrist_button_spot(wrist, false, p, spot, normal);
  const Joints on = finger_at(spot);
  fhr::WristButton b;
  p.face_deg = 70;
  CHECK(b.update(0, &wrist, false, &on, p) == fhr::WristButton::Event::Touched);
  b.reset();
  p.face_deg = 45;
  CHECK(b.update(0, &wrist, false, &on, p) == fhr::WristButton::Event::None && !b.touching());
  const Joints palm_up = flat_hand({0.0, -0.25, -0.35}, true);
  fhr::wrist_button_spot(palm_up, false, p, spot, normal);
  const Joints on_palm = finger_at(spot);
  p.face_deg = 180;
  CHECK(b.update(0, &palm_up, false, &on_palm, p) == fhr::WristButton::Event::Touched);
  b.reset();
  p.face_deg = 90;
  CHECK(b.update(0, &palm_up, false, &on_palm, p) == fhr::WristButton::Event::None);
}

void test_packet_flags() {
  std::vector<uint8_t> data(fhr::kPacketBytes, 0);
  std::memcpy(data.data(), fhr::kMagic, 4);
  const uint32_t version = 3;
  std::memcpy(data.data() + 4, &version, 4);
  uint8_t* left = data.data() + 28;
  uint8_t* right = left + fhr::kHandBytes;
  left[0] = 1;
  left[2] = fhr::kHandUmeTrack | fhr::kHandTracked;
  right[0] = 1;
  fhr::Packet packet;
  CHECK(fhr::decode(data.data(), data.size(), packet));
  CHECK(packet.hands[0].valid && packet.hands[0].flags == (fhr::kHandUmeTrack | fhr::kHandTracked));
  CHECK(packet.hands[1].valid && packet.hands[1].flags == 0);
}

}

int main() {
  test_spot();
  test_press();
  test_let_go_and_gaps();
  test_facing();
  test_packet_flags();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("wrist button: all checks passed\n");
  return 0;
}
