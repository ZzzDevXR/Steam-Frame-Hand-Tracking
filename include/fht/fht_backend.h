/* SPDX-FileCopyrightText: 2026 ZzzDevXR
 * SPDX-License-Identifier: MIT */
#ifndef FHT_BACKEND_H
#define FHT_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FHT_ABI_MAJOR 1
#define FHT_ABI_MINOR 0

#define FHT_MAX_CAMERAS 4
#define FHT_JOINTS 26
#define FHT_HANDS 2
#define FHT_NAME_BYTES 32

enum fht_result {
  FHT_OK = 0,
  FHT_E_ARG = -1,
  FHT_E_UNSUPPORTED = -2,
  FHT_E_MODEL = -3,
  FHT_E_INTERNAL = -4,
  FHT_E_VERSION = -5,
  FHT_E_MEMORY = -6
};

enum fht_capability {
  FHT_CAP_DETECT = 1u << 0,
  FHT_CAP_NEEDS_SEED = 1u << 1,
  FHT_CAP_ACCEPTS_SEED = 1u << 2,
  FHT_CAP_JOINT_CONFIDENCE = 1u << 3,
  FHT_CAP_HEAD_POSE = 1u << 4,
  FHT_CAP_SCALE = 1u << 5
};

enum fht_hand_state {
  FHT_HAND_NONE = 0,
  FHT_HAND_ACQUIRING = 1,
  FHT_HAND_TRACKED = 2,
  FHT_HAND_UNSURE = 3,
  FHT_HAND_LOST = 4
};

enum fht_hand_reason {
  FHT_REASON_NONE = 0,
  FHT_REASON_NOT_A_HAND = 1,
  FHT_REASON_TOO_CLOSE = 2,
  FHT_REASON_OUT_OF_VIEW = 3,
  FHT_REASON_LOW_CONFIDENCE = 4,
  FHT_REASON_IMPLAUSIBLE = 5,
  FHT_REASON_PAUSED = 6,
  FHT_REASON_TOO_FAR = 7
};

enum fht_hand_flag {
  FHT_HAND_DISCONTINUITY = 1u << 0
};

enum fht_log_level { FHT_LOG_DEBUG = 0, FHT_LOG_INFO = 1, FHT_LOG_WARN = 2, FHT_LOG_ERROR = 3 };

typedef struct fht_pose {
  float p[3];
  float q[4];
} fht_pose;

typedef struct fht_camera {
  uint32_t camera_id;
  char name[FHT_NAME_BYTES];
  uint32_t width, height;
  double K[9];
  double kb4[4];
  double head_from_camera[16];
  float image_circle[3];
} fht_camera;

typedef struct fht_rig {
  uint32_t struct_size;
  uint32_t num_cameras;
  fht_camera cameras[FHT_MAX_CAMERAS];
} fht_rig;

typedef struct fht_image {
  uint32_t camera_id;
  uint32_t width, height, stride;
  const uint8_t* gray8;
} fht_image;

typedef struct fht_seed {
  uint32_t valid;
  float confidence;
  fht_pose head_from_joint[FHT_JOINTS];
} fht_seed;

typedef struct fht_frame_in {
  uint32_t struct_size;
  int64_t t_ns;
  uint32_t num_images;
  const fht_image* images;
  uint32_t head_valid;
  fht_pose world_from_head;
  const fht_seed* seeds;
  uint32_t paused_mask;
} fht_frame_in;

typedef struct fht_joint {
  fht_pose head_from_joint;
  float radius_m;
  float confidence;
} fht_joint;

typedef struct fht_hand {
  uint32_t state;
  uint32_t reason;
  uint32_t flags;
  uint32_t views_used_mask;
  float hand_confidence;
  float scale;
  fht_joint joints[FHT_JOINTS];
} fht_hand;

typedef struct fht_frame_out {
  uint32_t struct_size;
  int64_t t_ns;
  fht_hand hands[FHT_HANDS];
} fht_frame_out;

typedef struct fht_backend_info {
  uint32_t struct_size;
  uint32_t abi_major, abi_minor;
  const char* id;
  const char* display_name;
  const char* version;
  const char* spdx_license;
  uint32_t caps;
  uint32_t min_views, max_views;
  uint32_t camera_mask;
} fht_backend_info;

typedef struct fht_host {
  uint32_t struct_size;
  void (*log)(void* user, int level, const char* message);
  const void* ort_api;
  void* ort_env;
  void* user;
} fht_host;

typedef struct fht_backend fht_backend;

typedef struct fht_backend_api {
  uint32_t struct_size;
  const fht_backend_info* (*info)(void);
  int32_t (*create)(const fht_host* host, const fht_rig* rig, const char* manifest_path, fht_backend** out);
  int32_t (*describe_params)(fht_backend* backend, char* json, size_t capacity);
  int32_t (*set_param)(fht_backend* backend, const char* key, double value);
  int32_t (*process)(fht_backend* backend, const fht_frame_in* in, fht_frame_out* out);
  int32_t (*reset)(fht_backend* backend, uint32_t hand_mask);
  int32_t (*stats_json)(fht_backend* backend, char* json, size_t capacity);
  const char* (*last_error)(const fht_backend* backend);
  void (*destroy)(fht_backend* backend);
} fht_backend_api;

#define FHT_BACKEND_ENTRY_SYMBOL "fht_backend_entry"
typedef const fht_backend_api* (*fht_backend_entry_fn)(uint32_t host_abi_major, uint32_t host_abi_minor);

#if defined(__GNUC__)
#define FHT_EXPORT __attribute__((visibility("default")))
#else
#define FHT_EXPORT
#endif

#ifdef __cplusplus
}
#endif

#endif
