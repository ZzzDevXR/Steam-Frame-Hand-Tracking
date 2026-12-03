#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct CutoutCameraCalib {
  int width = 1056;
  int height = 1024;
  float fx = 328.6f, fy = 328.6f, cx = 524.8f, cy = 512.0f;
  float kb4[4] = {};
  float cam_from_head[16] = {};
};

struct CameraCutoutRig {
  CutoutCameraCalib cam[2];
  bool loaded_calibration = false;
  bool loaded_device_config = false;
  std::string calibration_source = "built-in default";
  std::string device_config_source = "built-in default";

  void load(const std::string& explicit_calibration_path, const std::string& fallback_calibration_path = "",
            const std::string& live_xrservice_path = "/persist/xrservice.json",
            const std::string& live_device_config_path = "/persist/device_config.json");

  bool project_px(int cam_index, const float p_head[3], float& u_px, float& v_px) const;
};

struct HeadPoseHistory {
  static constexpr int kCapacity = 64;
  struct Sample {
    int64_t time_ns = 0;
    float pose[3][4] = {};
  };
  Sample samples[kCapacity] = {};
  int count = 0;
  int head = 0;

  void record(int64_t time_ns, const float pose[3][4]);
  bool lookup(int64_t target_ns, float out_pose[3][4]) const;
};

struct fca_client;

class CameraCutoutClient {
 public:
  enum class State { Off, Connecting, WaitingPermission, Denied, WaitingFrames, Live, Error };

  CameraCutoutClient();
  ~CameraCutoutClient();
  CameraCutoutClient(const CameraCutoutClient&) = delete;
  CameraCutoutClient& operator=(const CameraCutoutClient&) = delete;

  static constexpr int kWidth = 1056;
  static constexpr int kHeight = 1024;
  static constexpr size_t kPlaneBytes = size_t(kWidth) * size_t(kHeight);

  void set_enabled(bool enabled);
  bool enabled() const { return enabled_; }
  State state() const { return state_; }
  const std::string& message() const { return message_; }

  bool poll(int64_t now_ns);

  bool has_fresh_frame(int64_t now_ns) const;
  int64_t frame_sof_ns() const { return last_sof_ns_; }
  uint64_t frame_generation() const { return generation_; }

  const uint8_t* left_plane() const { return active_left_.data(); }
  const uint8_t* right_plane() const { return active_right_.data(); }

 private:
  void disconnect(State next_state, const std::string& msg, int64_t now_ns);
  void try_connect(int64_t now_ns);

  bool enabled_ = false;
  fca_client* client_ = nullptr;
  State state_ = State::Off;
  std::string message_;
  int64_t next_connect_ns_ = 0;
  int64_t retry_delay_ns_ = 1'000'000'000LL;
  uint64_t last_set_index_ = 0;
  int64_t last_sof_ns_ = 0;
  uint64_t generation_ = 0;

  std::vector<uint8_t> scratch_left_, scratch_right_;
  std::vector<uint8_t> active_left_, active_right_;
};
