/* SPDX-FileCopyrightText: 2026 ZzzDevXR
 * SPDX-License-Identifier: MIT */
#ifndef FHT_CORE_H
#define FHT_CORE_H

#include <stddef.h>
#include <stdint.h>

#include "fht_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FHT_CORE_API_VERSION 2u

FHT_EXPORT uint32_t fht_core_api_version(void);
FHT_EXPORT const char* fht_core_version(void);

FHT_EXPORT int32_t fht_catalog_json(const char* install_root, char* out, size_t capacity, size_t* needed);

typedef struct fht_head_stats {
  uint32_t struct_size;
  uint64_t received;
  uint64_t rejected;
  int64_t last_t_ns;
  double rate_hz;
} fht_head_stats;

FHT_EXPORT void* fht_head_start(const char* socket_name, char* error, size_t capacity);
FHT_EXPORT int32_t fht_head_at(void* receiver, int64_t t_ns, int64_t max_gap_ns, fht_pose* out, int64_t* age_ns);
FHT_EXPORT int32_t fht_head_get_stats(void* receiver, fht_head_stats* out);
FHT_EXPORT void fht_head_stop(void* receiver);

typedef struct fht_replay_set {
  uint32_t struct_size;
  uint64_t set_index;
  int64_t sof_ns[FHT_MAX_CAMERAS];
  uint32_t width[FHT_MAX_CAMERAS], height[FHT_MAX_CAMERAS];
  uint32_t head_valid;
  fht_pose world_from_head;
  uint32_t position;
} fht_replay_set;

FHT_EXPORT void* fht_replay_open(const char* session_dir, char* error, size_t capacity);
FHT_EXPORT int32_t fht_replay_info_json(void* replay, char* out, size_t capacity, size_t* needed);
FHT_EXPORT int32_t fht_replay_rig(void* replay, fht_rig* out);
FHT_EXPORT uint32_t fht_replay_count(void* replay);
FHT_EXPORT int32_t fht_replay_read(void* replay, uint32_t position, uint8_t* const* buffers,
                                   const uint64_t* capacities, uint32_t count, fht_replay_set* out);
FHT_EXPORT const char* fht_replay_last_error(void* replay);
FHT_EXPORT void fht_replay_close(void* replay);

typedef struct fht_tracker fht_tracker;

FHT_EXPORT fht_tracker* fht_tracker_open(const char* install_root, const char* model, const fht_rig* rig,
                                         char* error, size_t capacity);
FHT_EXPORT int32_t fht_tracker_set_param(fht_tracker* tracker, const char* key, double value);
FHT_EXPORT int32_t fht_tracker_process(fht_tracker* tracker, const fht_frame_in* in, fht_frame_out* out);
FHT_EXPORT int32_t fht_tracker_reset(fht_tracker* tracker, uint32_t hand_mask);
FHT_EXPORT int32_t fht_tracker_info_json(fht_tracker* tracker, char* out, size_t capacity, size_t* needed);
FHT_EXPORT int32_t fht_tracker_params_json(fht_tracker* tracker, char* out, size_t capacity, size_t* needed);
FHT_EXPORT int32_t fht_tracker_stats_json(fht_tracker* tracker, char* out, size_t capacity, size_t* needed);
FHT_EXPORT const char* fht_tracker_last_error(const fht_tracker* tracker);
FHT_EXPORT void fht_tracker_close(fht_tracker* tracker);

#ifdef __cplusplus
}
#endif

#endif
