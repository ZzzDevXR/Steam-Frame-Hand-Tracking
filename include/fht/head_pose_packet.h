/* SPDX-FileCopyrightText: 2026 ZzzDevXR
 * SPDX-License-Identifier: MIT */
#ifndef FHT_HEAD_POSE_PACKET_H
#define FHT_HEAD_POSE_PACKET_H

#include <stdint.h>

#define FHT_HEAD_SOCKET_NAME "frame_hand_head"
#define FHT_HEAD_MAGIC0 'F'
#define FHT_HEAD_MAGIC1 'H'
#define FHT_HEAD_MAGIC2 'H'
#define FHT_HEAD_MAGIC3 '1'
#define FHT_HEAD_VERSION 1u

enum fht_head_flag {
  FHT_HEAD_VALID = 1u << 0,
  FHT_HEAD_RUNNING_OK = 1u << 1
};

#pragma pack(push, 1)
typedef struct fht_head_packet {
  char magic[4];
  uint32_t version;
  uint32_t sequence;
  uint32_t flags;
  int64_t t_raw_ns;
  float p[3];
  float q[4];
} fht_head_packet;
#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(fht_head_packet) == 52, "fht_head_packet layout changed: bump FHT_HEAD_VERSION");
#endif

#endif
