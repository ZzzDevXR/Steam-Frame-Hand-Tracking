#pragma once

#include <cstdint>
#include <vector>

#include "assets/hand_meshes_data.h"
#include "hand_outline.h"
#include "hand_outline_packet.h"

enum class HandStyle : int {
  Holo = 0,
  Toon = 1,
  Paw = 2,
  Glass = 3,
};

struct HandPoseRig {
  float resize[hand_assets::kBoneCount][16] = {};
  float dq_real[hand_assets::kBoneCount][4] = {};
  float dq_dual[hand_assets::kBoneCount][4] = {};
  float pinch_glow = 0.0f;
  float hand_scale = 1.0f;
  bool valid = false;
};

void compute_hand_rig(const fho::Hand& hand, bool is_right, HandPoseRig& out, bool is_paw = false);

void build_mirrored_mesh(const hand_assets::SkinnedVertex* src_verts, size_t vert_count, const uint16_t* src_indices,
                         size_t index_count, std::vector<hand_assets::SkinnedVertex>& out_verts,
                         std::vector<uint16_t>& out_indices);

OutlinePlacement place_hand_quad_joints(const fho::Hand& hand, const float eyes_pos[2][3], float padding_m,
                                        float height_to_width = 1.0f);

void build_offaxis_view_proj(const OutlinePlacement& quad, float half_x_m, float half_y_m, const float eye_pos[3],
                             float near_m, float far_m, float out_col_major[16]);

void invert_rigid_pose(const float pose[3][4], float out_col_major[16]);
