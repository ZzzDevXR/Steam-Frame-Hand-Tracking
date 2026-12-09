#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "hand_ray_model.h"

namespace fhr {

constexpr int kIndexProximal = 7, kLittleProximal = 22;

struct WristButtonParams {
  double up_m = 0.020;
  double back_m = 0.015;
  double enter_m = 0.030;
  double exit_m = 0.042;
  double face_deg = 70;
  double hold_s = 1.2;
  double tap_s = 0.2;
  double gap_s = 0.25;
};

inline bool wrist_button_spot(const Vec3& wrist, const Vec3& index_proximal, const Vec3& middle_proximal,
                              const Vec3& little_proximal, bool right, const WristButtonParams& p, Vec3& spot,
                              Vec3& normal) {
  const Vec3 forward = middle_proximal - wrist;
  const Vec3 across = index_proximal - little_proximal;
  const Vec3 n = cross(forward, across);
  const double forward_m = norm(forward), n_len = norm(n);
  if (!(forward_m > 0.03 && forward_m < 0.2 && n_len > 1e-5)) return false;
  normal = n * ((right ? 1.0 : -1.0) / n_len);
  spot = wrist + normal * p.up_m - forward * (p.back_m / forward_m);
  return true;
}

inline bool wrist_button_spot(const std::array<Xform, kXrJoints>& joints, bool right, const WristButtonParams& p,
                              Vec3& spot, Vec3& normal) {
  return wrist_button_spot(joints[kWrist].p, joints[kIndexProximal].p, joints[kMiddleProximal].p,
                           joints[kLittleProximal].p, right, p, spot, normal);
}

class WristButton {
 public:
  enum class Event { None, Touched, Released, Pressed };

  void reset() {
    touching_ = fired_ = false;
    progress_ = 0;
  }

  Event update(int64_t t_ns, const std::array<Xform, kXrJoints>* wrist_hand, bool wrist_right,
               const std::array<Xform, kXrJoints>* finger_hand, const WristButtonParams& p) {
    Vec3 spot, normal;
    if (!wrist_hand || !finger_hand || !wrist_button_spot(*wrist_hand, wrist_right, p, spot, normal)) {
      if (touching_ && double(t_ns - seen_ns_) * 1e-9 > p.gap_s) return let_go();
      return Event::None;
    }
    seen_ns_ = t_ns;
    distance_m_ = norm((*finger_hand)[kIndexTip].p - spot);
    Event event = Event::None;
    if (!touching_) {
      constexpr double kPi = 3.14159265358979323846;
      const double facing = dot(normal, normalized(spot * -1.0));
      if (distance_m_ < p.enter_m && facing >= std::cos(p.face_deg * kPi / 180)) {
        touching_ = true;
        fired_ = false;
        start_ns_ = t_ns;
        event = Event::Touched;
      }
    } else if (distance_m_ > p.exit_m) {
      return let_go();
    }
    progress_ = !touching_ ? 0
                : fired_   ? 1
                           : std::clamp(double(t_ns - start_ns_) * 1e-9 / std::max(p.hold_s, 1e-3), 0.0, 1.0);
    if (touching_ && !fired_ && progress_ >= 1) {
      fired_ = true;
      press_until_ns_ = t_ns + int64_t(p.tap_s * 1e9);
      event = Event::Pressed;
    }
    return event;
  }

  bool touching() const { return touching_; }
  bool fired() const { return fired_; }
  double progress() const { return progress_; }
  double distance_m() const { return distance_m_; }
  double released_after_s() const { return released_after_s_; }
  bool pressed(int64_t now_ns) const { return now_ns < press_until_ns_; }

 private:
  Event let_go() {
    const bool pressed = fired_;
    released_after_s_ = double(seen_ns_ - start_ns_) * 1e-9;
    reset();
    return pressed ? Event::None : Event::Released;
  }

  bool touching_ = false, fired_ = false;
  double progress_ = 0, distance_m_ = -1, released_after_s_ = 0;
  int64_t start_ns_ = 0, seen_ns_ = 0, press_until_ns_ = 0;
};

}
