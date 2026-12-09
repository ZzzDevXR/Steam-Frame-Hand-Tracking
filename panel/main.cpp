#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

#include "camera_cutout.h"
#include "hand_mesh.h"
#include "hand_outline.h"
#include "hand_ui.h"
#include "service.h"
#include "vr_panel.h"

using doodle::Button;
using doodle::Canvas;

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

constexpr int kPanelWidth = 1000, kPanelHeight = 542;
constexpr int kOutlineSize = 192;
constexpr int64_t kOutlineMinPaintNs = 22'000'000;
constexpr double kOutlineRedrawPx = 0.75;
constexpr uint32_t kFrameSyncTimeoutMs = 25;
constexpr int kThumbnailSize = 256;

using Clock = std::chrono::steady_clock;
constexpr auto kModelSwitchWait = std::chrono::seconds(30);

struct Pointer {
  int hover = -1, pressed = -1;
  int handle(const PointerEvent& e, const std::vector<Button>& buttons, bool& redraw) {
    int at = -1;
    for (size_t i = 0; i < buttons.size(); ++i)
      if (buttons[i].contains(e.x, e.y)) at = int(i);
    switch (e.type) {
      case PointerEvent::Type::Move:
        break;
      case PointerEvent::Type::Down:
        pressed = at;
        break;
      case PointerEvent::Type::Up: {
        const int clicked = pressed >= 0 && pressed == at ? at : -1;
        pressed = -1;
        if (at != hover) {
          hover = at;
          redraw = true;
        }
        return clicked;
      }
      case PointerEvent::Type::Leave:
        at = -1;
        pressed = -1;
        break;
    }
    if (at != hover) {
      hover = at;
      redraw = true;
    }
    return -1;
  }
};

std::string read_outline_mode() {
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");
  if (runtime == nullptr) return "";
  std::ifstream in(std::string(runtime) + "/frame-hand-tracking/outline-mode");
  std::string mode;
  in >> mode;
  return mode;
}

std::string resolve_fallback_calibration_path() {
  const auto readable = [](const std::string& p) {
    std::ifstream in(p);
    return in.good();
  };
  char exe[1024] = {};
  const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (n > 0) {
    std::string dir(exe, size_t(n));
    for (int up = 0; up < 3; ++up) {
      const size_t slash = dir.rfind('/');
      if (slash == std::string::npos) break;
      dir.resize(slash);
      const std::string cand = dir + "/calibration/estimated-calibration.json";
      if (readable(cand)) return cand;
    }
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    const std::string cand = std::string(home) + "/Steam-Frame-Hand-Tracking/calibration/estimated-calibration.json";
    if (readable(cand)) return cand;
  }
  return {};
}

HandStyle parse_hand_style(const std::string& s) {
  return s == "paw" ? HandStyle::Paw : HandStyle::Holo;
}

bool same(const HandState& a, const HandState& b) {
  return a.outline == b.outline && a.mask == b.mask && a.style == b.style && a.cutout_note == b.cutout_note &&
         a.cutout_error == b.cutout_error && a.model == b.model && a.models == b.models &&
         a.model_switching == b.model_switching &&
         a.system_hold_s == b.system_hold_s && a.wrist_button == b.wrist_button && a.wrist_hand == b.wrist_hand &&
         a.wrist_hold_s == b.wrist_hold_s && a.installed == b.installed && a.active == b.active &&
         a.enabled == b.enabled && a.switching == b.switching && a.problem == b.problem &&
         a.worker.fresh == b.worker.fresh && a.worker.state == b.worker.state && a.worker.message == b.worker.message &&
         a.worker.hands == b.worker.hands && int(a.worker.rate_hz) == int(b.worker.rate_hz) &&
         a.worker.left == b.worker.left && a.worker.right == b.worker.right && a.worker.model == b.worker.model;
}

int preview(const std::string& dir) {
  Canvas panel(kPanelWidth, kPanelHeight), icon(kThumbnailSize, kThumbnailSize);
  std::vector<Button> buttons;
  HandState s;
  s.installed = true;
  s.models = {{"stock", "Stock", "Monado stock", true, ""}, {"e42b", "E42b", "Fine-tuned (E42b)", true, ""}};
  s.model = "stock";
  const auto write = [&](const char* name, int hover) {
    draw_panel(panel, s, buttons, hover);
    const std::string path = dir + "/" + name + ".png";
    panel.write_png(path);
    std::printf("wrote %s\n", path.c_str());
  };
  s.active = "inactive";
  write("panel-off", 0);
  s.active = "active";
  s.enabled = true;
  s.outline = true;
  s.mask = false;
  s.style = "paw";
  s.model = "e42b";
  s.worker = {true, "streaming", "streaming", 1, 33.1, "tracked", "too_close", "e42b"};
  write("panel-tracking", -1);
  s.outline = false;
  s.mask = false;
  s.style = "holo";
  s.model = "stock";
  s.worker = {true, "waiting", "too dark: the cameras see no bright frames", 0, 0, "too_dark", "too_dark", "stock"};
  write("panel-too-dark", 0);
  s.worker = {true, "waiting", "waiting for camera permission: allow this app in the prompt in the headset", 0, 0,
              "",   "",        "stock"};
  write("panel-waiting", 0);
  s.models.push_back({"umetrack", "UmeTrack", "Meta, non-commercial", true, ""});
  s.model = "umetrack";
  s.worker = {true, "streaming", "streaming", 2, 33.3, "tracked", "tracked", "umetrack"};
  write("panel-umetrack", -1);
  s.worker.model = "stock";
  s.model_switching = true;
  write("panel-umetrack-switching", -1);
  draw_thumbnail(icon);
  icon.write_png(dir + "/icon.png");
  std::printf("wrote %s/icon.png\n", dir.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string unit = "frame-hand-tracking.service", preview_dir;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--unit") && i + 1 < argc)
      unit = argv[++i];
    else if (!std::strcmp(argv[i], "--preview") && i + 1 < argc)
      preview_dir = argv[++i];
    else {
      std::fprintf(stderr,
                   "usage: frame-hand-tracking-panel [--unit NAME.service] [--preview DIR]\n"
                   "  --preview DIR  draw the panel in a few states and the icon as PNGs in DIR, then exit\n");
      return 2;
    }
  }
  if (!preview_dir.empty()) return preview(preview_dir);
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  Canvas panel(kPanelWidth, kPanelHeight), thumbnail(kThumbnailSize, kThumbnailSize),
      outline_canvas(kOutlineSize, kOutlineSize);
  OutlineReceiver outline;
  struct OutlineDrawn {
    bool valid = false;
    uint8_t flags = 0, hold = 0;
    bool mask = false;
    OutlineLayout layout;
    int64_t painted_ns = 0;
  };
  OutlineDrawn outline_drawn[6];
  int outline_mode = 0;
  Clock::time_point next_outline_mode{};
  int outline_frames = 0, outline_paints = 0;
  int64_t outline_paint_ns = 0, outline_logged_ns = 0;
  fho::Packet hands{};
  int64_t hands_ns = 0;
  HandPoseRig hand_rigs[2];
  bool last_paw_rig = false;
  const int64_t start_ns = outline_now_ns();
  CameraCutoutRig camera_rig;
  {
    const char* env_cal = std::getenv("FRAME_HAND_CALIBRATION");
    const std::string explicit_cal = (env_cal != nullptr && env_cal[0] != '\0') ? env_cal : "";
    const std::string fallback_cal = resolve_fallback_calibration_path();
    camera_rig.load(explicit_cal, fallback_cal);
    std::fprintf(stderr, "[cutout] camera rig ready (calibration=%s, device_config=%s)\n",
                 camera_rig.calibration_source.c_str(), camera_rig.device_config_source.c_str());
  }
  CameraCutoutClient camera_cutout;
  HeadPoseHistory head_history;
  std::vector<Button> buttons;
  Pointer pointer;
  Service service(unit);
  HandState state, shown;
  VrPanel vr;
  std::string last_logged;
  bool dirty = true, was_visible = false;
  Clock::time_point next_vr_try{}, next_refresh{}, model_chosen_at{};

  const auto log_once = [&](const std::string& message) {
    if (message != last_logged) std::fprintf(stderr, "%s\n", message.c_str());
    last_logged = message;
  };

  while (!g_stop) {
    const Clock::time_point now = Clock::now();

    if (!vr.connected() && now >= next_vr_try) {
      std::string message;
      switch (vr.connect(kPanelWidth, kPanelHeight, message)) {
        case VrPanel::Connect::Ok: {
          draw_thumbnail(thumbnail);
          vr.set_thumbnail(thumbnail.rgba(), kThumbnailSize);
          state.outline = vr.outline();
          state.mask = kEnableCutoutOption ? vr.mask() : false;
          if (!kEnableCutoutOption && vr.mask()) vr.save_mask(false);
          state.style = vr.style();
          state.models = model_choices();
          const std::string saved_model = read_model_choice();
          state.model = usable_model(state.models, !saved_model.empty() ? saved_model : vr.model());
          state.system_hold_s = vr.system_hold_s();
          vr.wrist_button(state.wrist_button, state.wrist_hand, state.wrist_hold_s);
          set_driver_tune("handOutline", state.outline ? "1" : "0");
          dirty = true;
          break;
        }
        case VrPanel::Connect::NotRunning:
          log_once("waiting for SteamVR");
          next_vr_try = now + std::chrono::seconds(3);
          break;
        case VrPanel::Connect::Error:
          log_once("SteamVR: " + message);
          next_vr_try = now + std::chrono::seconds(5);
          break;
      }
    }
    if (!vr.connected()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      continue;
    }

    const VrInput input = vr.poll();
    if (input.quit) {
      camera_cutout.set_enabled(false);
      vr.shutdown();
      next_vr_try = now + std::chrono::seconds(3);
      continue;
    }
    for (const PointerEvent& e : input.panel) {
      const int clicked = pointer.handle(e, buttons, dirty);
      if (clicked < 0) continue;
      const std::string& decision = buttons[size_t(clicked)].decision;
      if (decision == "outline:on" || decision == "outline:off" ||
          (kEnableCutoutOption && decision == "outline:mask")) {
        const bool on = decision != "outline:off", mask = kEnableCutoutOption && decision == "outline:mask";
        if (on != state.outline || mask != state.mask) {
          if (on != state.outline && !set_driver_tune("handOutline", on ? "1" : "0"))
            std::fprintf(stderr, "cannot write the hand ray tune file\n");
          state.outline = on;
          state.mask = mask;
          vr.save_outline(on);
          vr.save_mask(mask);
          std::fprintf(stderr, "hands shown: %s\n", !on ? "off" : mask ? "3D cutout" : "3D");
          dirty = true;
        }
      } else if (decision.rfind("style:", 0) == 0) {
        const std::string chosen = decision.substr(6);
        if (chosen == "holo" || chosen == "paw") {
          const bool need_3d = !state.outline || state.mask;
          if (chosen != state.style || need_3d) {
            state.style = chosen;
            vr.save_style(chosen);
            if (!state.outline) {
              if (!set_driver_tune("handOutline", "1"))
                std::fprintf(stderr, "cannot write the hand ray tune file\n");
              state.outline = true;
              vr.save_outline(true);
            }
            if (state.mask) {
              state.mask = false;
              vr.save_mask(false);
            }
            std::fprintf(stderr, "3D hand style: %s\n", chosen.c_str());
            dirty = true;
          }
        }
      } else if (decision.rfind("model:", 0) == 0) {
        const std::string chosen = decision.substr(6);
        const ModelChoice* choice = find_choice(state.models, chosen);
        if (chosen != state.model && choice && choice->available) {
          if (!save_model_choice(chosen))
            std::fprintf(stderr, "cannot write the model choice file\n");
          state.model = chosen;
          vr.save_model(chosen);
          std::fprintf(stderr, "hand tracking model: %s\n", chosen.c_str());
          model_chosen_at = now;
          next_refresh = now;
          dirty = true;
        }
      } else if (service.start_switch(decision == "on", state)) {
        pointer = Pointer{};
        dirty = true;
      }
    }
    if (service.finished(state)) next_refresh = now;

    const bool visible = vr.visible();
    if (visible && !was_visible) {
      state.models = model_choices();
      const std::string saved_model = read_model_choice();
      state.model = usable_model(state.models, !saved_model.empty() ? saved_model : state.model);
      next_refresh = now;
      dirty = true;
    }
    was_visible = visible;
    if (now >= next_refresh) {
      service.refresh(state);
      const bool worker_reports = state.active == "active" && state.worker.fresh && !state.worker.model.empty();
      state.model_switching = worker_reports && state.worker.model != state.model &&
                              model_chosen_at != Clock::time_point{} && now - model_chosen_at < kModelSwitchWait;
      next_refresh = now + std::chrono::milliseconds(visible || service.switching() ? 500 : 5000);
      if (!same(state, shown)) dirty = true;
    }
    if (dirty) {
      draw_panel(panel, state, buttons, pointer.hover);
      vr.set_panel(panel.rgba());
      shown = state;
      dirty = false;
    }

    if (state.outline && !outline.running() && !outline.start())
      log_once("cannot listen for the hand outline (@frame_hand_outline taken?)");
    if (!state.outline && outline.running()) outline.stop();
    if (now >= next_outline_mode) {
      next_outline_mode = now + std::chrono::seconds(1);
      const std::string mode = read_outline_mode();
      const int wanted = mode == "projection-eye" ? 1 : mode == "projection-standing" ? 2 : mode == "hidden" ? 3
                         : mode == "flat-2d"      ? 4
                                                  : 0;
      if (wanted != outline_mode) {
        outline_mode = wanted;
        std::fprintf(stderr, "outline mode: %s\n", wanted == 0 ? "3D stereo" : mode.c_str());
        for (OutlineDrawn& drawn : outline_drawn) drawn.valid = false;
      }
    }

    const int64_t now_ns = outline_now_ns();
    const bool want_cutout = kEnableCutoutOption && state.outline && state.mask && outline_mode == 0 && !vr.hand3d_failed();
    camera_cutout.set_enabled(want_cutout);
    if (want_cutout) camera_cutout.poll(now_ns);
    {
      std::string next_note;
      bool next_err = false;
      if (want_cutout) {
        if (camera_cutout.state() == CameraCutoutClient::State::WaitingPermission) {
          next_note = "Cutout: allow camera access in the headset prompt (using 3D until allowed).";
        } else if (camera_cutout.state() == CameraCutoutClient::State::Denied) {
          next_note = "Cutout: camera access denied — allow this app in Camera access.";
          next_err = true;
        }
      }
      if (next_note != state.cutout_note || next_err != state.cutout_error) {
        state.cutout_note = std::move(next_note);
        state.cutout_error = next_err;
        dirty = true;
      }
    }

    const bool got_packet = outline.running() && outline.poll(hands, hands_ns);
    const bool use_paw_rig = !want_cutout && parse_hand_style(state.style) == HandStyle::Paw;
    if (got_packet || (hands_ns > 0 && use_paw_rig != last_paw_rig)) {
      for (int h = 0; h < 2; ++h) compute_hand_rig(hands.hands[h], h == 1, hand_rigs[h], use_paw_rig);
      last_paw_rig = use_paw_rig;
    }

    const bool hands_fresh = outline.running() && hands_ns > 0 && (now_ns - hands_ns) <= 150'000'000LL;
    bool rendered_3d = false;
    if (hands_fresh && outline_mode == 0 && !vr.hand3d_failed()) {
      float head_pose[3][4], eye_poses[2][3][4];
      if (vr.eye_poses(head_pose, eye_poses)) {
        head_history.record(now_ns + 20'000'000LL, head_pose);
        const float eyes_pos[2][3] = {
            {eye_poses[0][0][3], eye_poses[0][1][3], eye_poses[0][2][3]},
            {eye_poses[1][0][3], eye_poses[1][1][3], eye_poses[1][2][3]},
        };
        const bool any_valid = hand_rigs[0].valid || hand_rigs[1].valid;

        Hand3DCameraFrame cam_frame{};
        if (want_cutout && camera_cutout.has_fresh_frame(now_ns)) {
          cam_frame.valid = true;
          cam_frame.generation = camera_cutout.frame_generation();
          cam_frame.left_plane = camera_cutout.left_plane();
          cam_frame.right_plane = camera_cutout.right_plane();
          if (!vr.head_pose_at_ns(camera_cutout.frame_sof_ns(), now_ns, cam_frame.head_pose_at_capture) &&
              !head_history.lookup(camera_cutout.frame_sof_ns(), cam_frame.head_pose_at_capture)) {
            std::memcpy(cam_frame.head_pose_at_capture, head_pose, sizeof cam_frame.head_pose_at_capture);
          }
        }

        if (any_valid) {
          const int64_t t0 = outline_now_ns();
          const float elapsed_s = float(double(now_ns - start_ns) * 1e-9);
          if (vr.render_hands_3d(hands, hand_rigs, parse_hand_style(state.style), want_cutout, head_pose, eyes_pos,
                                 cam_frame, camera_rig, elapsed_s)) {
            outline_paint_ns += outline_now_ns() - t0;
            outline_frames += (hand_rigs[0].valid ? 1 : 0) + (hand_rigs[1].valid ? 1 : 0);
            ++outline_paints;
            rendered_3d = true;
            for (int h = 0; h < 2; ++h) vr.hide_outline_eyes(h);
          }
        } else {
          rendered_3d = true;
          for (int h = 0; h < 2; ++h) {
            vr.hide_outline(h);
            vr.hide_outline_eyes(h);
          }
        }
      }
    }

    if (!rendered_3d && got_packet) {
      float head[3], head_pose[3][4], eye_poses[2][3][4];
      const bool flat_2d = (outline_mode == 0 || outline_mode == 4);
      const bool have_eye = flat_2d ? vr.head_position(head) : vr.eye_poses(head_pose, eye_poses);
      const bool mask = state.mask && vr.dashboard_visible();
      for (int h = 0; h < 2; ++h) {
        const bool show = hands.hands[h].valid && have_eye;
        const uint8_t flags = hands.hands[h].flags, hold = hands.hands[h].hold;
        for (int view = 0; view < 3; ++view) {
          OutlineDrawn& was = outline_drawn[3 * h + view];
          const bool used = show && outline_mode != 3 && (flat_2d ? view == 0 : view != 0);
          if (!used) {
            was.valid = false;
            continue;
          }
          const OutlineLayout layout = view == 0
                                           ? layout_hand_outline(hands.hands[h], head, kOutlineSize)
                                           : layout_hand_outline_eye(hands.hands[h], eye_poses[view - 1], kOutlineSize);
          const bool paint = !was.valid || was.flags != flags || was.hold != hold || was.mask != mask ||
                             (outline_change_px(layout, was.layout) > kOutlineRedrawPx &&
                              outline_now_ns() - was.painted_ns >= kOutlineMinPaintNs);
          ++outline_frames;
          const int64_t t0 = outline_now_ns();
          const uint8_t* image = nullptr;
          if (paint && !(view == 0 && vr.paint_outline(h, layout, flags, mask, hold))) {
            draw_hand_outline(outline_canvas, layout, flags, mask, hold);
            image = outline_canvas.rgba_premultiplied();
          }
          const bool ok = view == 0 ? vr.show_outline(h, image, kOutlineSize, layout.placement)
                                    : vr.show_outline_eye(h, view - 1, image, kOutlineSize, eye_poses[view - 1],
                                                          layout.tangents, outline_mode == 2);
          if (paint) {
            outline_paint_ns += outline_now_ns() - t0;
            ++outline_paints;
            was = {true, flags, hold, mask, layout, outline_now_ns()};
          }
          if (!ok) was.valid = false;
        }
        if (!show || !flat_2d) vr.hide_outline(h);
        if (!show || flat_2d) vr.hide_outline_eyes(h);
      }
    }
    if (!hands_fresh) {
      for (int h = 0; h < 2; ++h) {
        vr.hide_outline(h);
        vr.hide_outline_eyes(h);
        hand_rigs[h].valid = false;
      }
      for (OutlineDrawn& drawn : outline_drawn) drawn.valid = false;
    }
    if (outline_frames > 0 && outline_now_ns() - outline_logged_ns > 10'000'000'000LL) {
      const char* backend = vr.hand3d_ready()
                                ? (want_cutout && camera_cutout.has_fresh_frame(now_ns) ? "3D cutout GPU" : "3D stereo GPU")
                                : (vr.outline_on_gpu() ? "2D GPU" : "Cairo");
      std::fprintf(stderr, "outline: %d hand frames, %d painted (%.0f%%), %.2f ms per paint (%s)\n", outline_frames,
                   outline_paints, 100.0 * outline_paints / outline_frames,
                   outline_paints ? double(outline_paint_ns) * 1e-6 / outline_paints : 0.0, backend);
      outline_frames = outline_paints = 0;
      outline_paint_ns = 0;
      outline_logged_ns = outline_now_ns();
    }
    if (!(vr.outline_shown() && vr.wait_frame_sync(kFrameSyncTimeoutMs)))
      std::this_thread::sleep_for(std::chrono::milliseconds(state.outline ? 8 : visible ? 20 : 100));
  }
  vr.shutdown();
  return 0;
}
