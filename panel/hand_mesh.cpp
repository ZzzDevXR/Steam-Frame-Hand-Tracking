#include "hand_mesh.h"

#include <algorithm>
#include <cmath>

namespace {

struct Vec3 {
  float x, y, z;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float norm(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 unit(Vec3 a, Vec3 fallback = {0.0f, 1.0f, 0.0f}) {
  const float n = norm(a);
  return n > 1e-6f ? a * (1.0f / n) : fallback;
}
inline float smoothstep(float e0, float e1, float x) {
  const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline Vec3 perp_unit(Vec3 axis, Vec3 hint) {
  const Vec3 proj = hint - axis * dot(hint, axis);
  if (norm(proj) > 1e-5f) return unit(proj);
  const Vec3 alt = std::fabs(axis.y) < 0.9f ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
  return unit(cross(alt, axis));
}

inline Vec3 parallel_transport(Vec3 v, Vec3 from_dir, Vec3 to_dir) {
  const Vec3 axis = cross(from_dir, to_dir);
  const float sin_a = norm(axis);
  if (sin_a < 1e-5f) return v;
  const Vec3 k = axis * (1.0f / sin_a);
  const float cos_a = std::clamp(dot(from_dir, to_dir), -1.0f, 1.0f);
  return v * cos_a + cross(k, v) * sin_a + k * (dot(k, v) * (1.0f - cos_a));
}

struct BoneFrame {
  Vec3 origin;
  Vec3 x, y, z;
  float length;
};

void compute_17_frames(const Vec3 p[fho::kJoints], bool is_right, BoneFrame out[hand_assets::kBoneCount]) {
  const Vec3 palm_y = unit(p[12] - p[1], {0.0f, 1.0f, 0.0f});
  const Vec3 to_pinky = perp_unit(palm_y, p[22] - p[7]);
  const Vec3 palm_x = is_right ? to_pinky : (to_pinky * -1.0f);
  const Vec3 palm_z = unit(cross(palm_x, palm_y), {0.0f, 0.0f, 1.0f});

  const float palm_len = std::max(norm(p[12] - p[1]), 0.02f);

  out[0].origin = p[1];
  out[0].y = palm_y * -1.0f;
  out[0].z = palm_z;
  out[0].x = cross(out[0].y, out[0].z);
  out[0].length = 0.090f * std::clamp(palm_len / 0.091f, 0.72f, 1.35f);

  out[1].origin = p[1];
  out[1].x = palm_x;
  out[1].y = palm_y;
  out[1].z = palm_z;
  out[1].length = palm_len;

  constexpr int kChains[5][4] = {
      {2, 3, 4, 5},
      {7, 8, 9, 10},
      {12, 13, 14, 15},
      {17, 18, 19, 20},
      {22, 23, 24, 25},
  };
  for (int f = 0; f < 5; ++f) {
    Vec3 prev_y = palm_y;
    Vec3 prev_z = f == 0 ? unit(palm_z + palm_x * (is_right ? -0.42f : 0.42f)) : palm_z;
    for (int s = 0; s < 3; ++s) {
      const int b = 2 + f * 3 + s;
      const Vec3 a = p[kChains[f][s]];
      const Vec3 c = p[kChains[f][s + 1]];
      const Vec3 diff = c - a;
      const float len = std::max(norm(diff), 0.005f);
      const Vec3 y = diff * (1.0f / len);
      const Vec3 z_trans = parallel_transport(prev_z, prev_y, y);
      const Vec3 z = perp_unit(y, z_trans);
      const Vec3 x = cross(y, z);
      out[b] = {a, x, y, z, len};
      prev_y = y;
      prev_z = z;
    }
  }
}

void build_bone_matrix(const BoneFrame& rest, const BoneFrame& live, float sx, float sy, float sz, float out[16]) {
  const Vec3 lx = live.x * sx;
  const Vec3 ly = live.y * sy;
  const Vec3 lz = live.z * sz;

  const float rx[3] = {rest.x.x, rest.x.y, rest.x.z};
  const float ry[3] = {rest.y.x, rest.y.y, rest.y.z};
  const float rz[3] = {rest.z.x, rest.z.y, rest.z.z};

  float A[3][3];
  for (int c = 0; c < 3; ++c) {
    A[0][c] = lx.x * rx[c] + ly.x * ry[c] + lz.x * rz[c];
    A[1][c] = lx.y * rx[c] + ly.y * ry[c] + lz.y * rz[c];
    A[2][c] = lx.z * rx[c] + ly.z * ry[c] + lz.z * rz[c];
  }
  const float ro[3] = {rest.origin.x, rest.origin.y, rest.origin.z};
  const float lo[3] = {live.origin.x, live.origin.y, live.origin.z};

  for (int c = 0; c < 3; ++c) {
    out[c * 4 + 0] = A[0][c];
    out[c * 4 + 1] = A[1][c];
    out[c * 4 + 2] = A[2][c];
    out[c * 4 + 3] = 0.0f;
  }
  for (int r = 0; r < 3; ++r) {
    out[12 + r] = lo[r] - (A[r][0] * ro[0] + A[r][1] * ro[1] + A[r][2] * ro[2]);
  }
  out[15] = 1.0f;
}

void mat3_to_quat_xyzw(const float R[3][3], float q[4]) {
  const float tr = R[0][0] + R[1][1] + R[2][2];
  if (tr > 0.0f) {
    const float s = 2.0f * std::sqrt(std::max(tr + 1.0f, 1e-12f));
    q[3] = 0.25f * s;
    q[0] = (R[2][1] - R[1][2]) / s;
    q[1] = (R[0][2] - R[2][0]) / s;
    q[2] = (R[1][0] - R[0][1]) / s;
  } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
    const float s = 2.0f * std::sqrt(std::max(1.0f + R[0][0] - R[1][1] - R[2][2], 1e-12f));
    q[3] = (R[2][1] - R[1][2]) / s;
    q[0] = 0.25f * s;
    q[1] = (R[0][1] + R[1][0]) / s;
    q[2] = (R[0][2] + R[2][0]) / s;
  } else if (R[1][1] > R[2][2]) {
    const float s = 2.0f * std::sqrt(std::max(1.0f + R[1][1] - R[0][0] - R[2][2], 1e-12f));
    q[3] = (R[0][2] - R[2][0]) / s;
    q[0] = (R[0][1] + R[1][0]) / s;
    q[1] = 0.25f * s;
    q[2] = (R[1][2] + R[2][1]) / s;
  } else {
    const float s = 2.0f * std::sqrt(std::max(1.0f + R[2][2] - R[0][0] - R[1][1], 1e-12f));
    q[3] = (R[1][0] - R[0][1]) / s;
    q[0] = (R[0][2] + R[2][0]) / s;
    q[1] = (R[1][2] + R[2][1]) / s;
    q[2] = 0.25f * s;
  }
  const float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (len > 1e-8f) {
    const float inv = 1.0f / len;
    for (int i = 0; i < 4; ++i) q[i] *= inv;
  } else {
    q[0] = q[1] = q[2] = 0.0f;
    q[3] = 1.0f;
  }
}

void build_rigid_dq(const BoneFrame& sized_rest, const BoneFrame& live, float qr[4], float qd[4]) {
  const float sx[3] = {sized_rest.x.x, sized_rest.x.y, sized_rest.x.z};
  const float sy[3] = {sized_rest.y.x, sized_rest.y.y, sized_rest.y.z};
  const float sz[3] = {sized_rest.z.x, sized_rest.z.y, sized_rest.z.z};

  float R[3][3];
  for (int c = 0; c < 3; ++c) {
    R[0][c] = live.x.x * sx[c] + live.y.x * sy[c] + live.z.x * sz[c];
    R[1][c] = live.x.y * sx[c] + live.y.y * sy[c] + live.z.y * sz[c];
    R[2][c] = live.x.z * sx[c] + live.y.z * sy[c] + live.z.z * sz[c];
  }
  mat3_to_quat_xyzw(R, qr);

  const float so[3] = {sized_rest.origin.x, sized_rest.origin.y, sized_rest.origin.z};
  const float lo[3] = {live.origin.x, live.origin.y, live.origin.z};
  const float tx = lo[0] - (R[0][0] * so[0] + R[0][1] * so[1] + R[0][2] * so[2]);
  const float ty = lo[1] - (R[1][0] * so[0] + R[1][1] * so[1] + R[1][2] * so[2]);
  const float tz = lo[2] - (R[2][0] * so[0] + R[2][1] * so[1] + R[2][2] * so[2]);

  qd[0] = 0.5f * (tx * qr[3] + ty * qr[2] - tz * qr[1]);
  qd[1] = 0.5f * (-tx * qr[2] + ty * qr[3] + tz * qr[0]);
  qd[2] = 0.5f * (tx * qr[1] - ty * qr[0] + tz * qr[3]);
  qd[3] = 0.5f * (-tx * qr[0] - ty * qr[1] - tz * qr[2]);
}

}

void compute_hand_rig(const fho::Hand& hand, bool is_right, HandPoseRig& out, bool is_paw) {
  out.valid = hand.valid;
  if (!hand.valid) return;

  Vec3 rest_j[fho::kJoints], live_j[fho::kJoints], sized_j[fho::kJoints];
  const float sx_mirror = is_right ? 1.0f : -1.0f;
  const auto& rest_table = is_paw ? hand_assets::kRestJointPos : hand_assets::kHumanRestJointPos;
  for (int i = 0; i < fho::kJoints; ++i) {
    rest_j[i] = {rest_table[i][0] * sx_mirror, rest_table[i][1], rest_table[i][2]};
    live_j[i] = {hand.joints[i][0], hand.joints[i][1], hand.joints[i][2]};
  }

  const float rest_palm_len = std::max(norm(rest_j[12] - rest_j[1]), 0.02f);
  const float live_palm_len = std::max(norm(live_j[12] - live_j[1]), 0.02f);
  const float rest_palm_w = std::max(norm(rest_j[22] - rest_j[7]), 0.02f);
  const float live_palm_w = std::max(norm(live_j[22] - live_j[7]), 0.02f);

  const float s_rad = std::clamp(live_palm_len / rest_palm_len, 0.72f, 1.35f);
  const float s_palm_w = std::clamp(live_palm_w / rest_palm_w, 0.72f, 1.35f);
  out.hand_scale = s_rad;

  const Vec3 w0 = rest_j[1];
  for (int i = 0; i < fho::kJoints; ++i) {
    const Vec3 d = rest_j[i] - w0;
    sized_j[i] = {w0.x + d.x * s_palm_w, w0.y + d.y * s_rad, w0.z + d.z * s_rad};
  }
  constexpr int kChains[5][4] = {
      {2, 3, 4, 5}, {7, 8, 9, 10}, {12, 13, 14, 15}, {17, 18, 19, 20}, {22, 23, 24, 25},
  };
  for (int f = 0; f < 5; ++f) {
    for (int s = 0; s < 3; ++s) {
      const int ja = kChains[f][s], jb = kChains[f][s + 1];
      const Vec3 rdir = rest_j[jb] - rest_j[ja];
      const float rlen = std::max(norm(rdir), 0.005f);
      const float llen = std::max(norm(live_j[jb] - live_j[ja]), 0.005f);
      const float sl = std::clamp(llen / rlen, 0.65f, 1.45f);
      sized_j[jb] = sized_j[ja] + rdir * sl;
    }
  }

  BoneFrame rest_f[hand_assets::kBoneCount], sized_f[hand_assets::kBoneCount], live_f[hand_assets::kBoneCount];
  compute_17_frames(rest_j, is_right, rest_f);
  compute_17_frames(sized_j, is_right, sized_f);
  compute_17_frames(live_j, is_right, live_f);

  build_bone_matrix(rest_f[0], sized_f[0], s_palm_w * 0.5f + s_rad * 0.5f, s_rad, s_rad, out.resize[0]);
  build_bone_matrix(rest_f[1], sized_f[1], s_palm_w, s_rad, s_rad, out.resize[1]);
  for (int b = 2; b < hand_assets::kBoneCount; ++b) {
    const float s_len = std::clamp(sized_f[b].length / std::max(rest_f[b].length, 0.005f), 0.65f, 1.45f);
    build_bone_matrix(rest_f[b], sized_f[b], s_rad, s_len, s_rad, out.resize[b]);
  }

  for (int b = 0; b < hand_assets::kBoneCount; ++b) {
    build_rigid_dq(sized_f[b], live_f[b], out.dq_real[b], out.dq_dual[b]);
  }

  const float pinch_dist = norm(live_j[5] - live_j[10]);
  out.pinch_glow = smoothstep(0.065f, 0.018f, pinch_dist);
}

void build_mirrored_mesh(const hand_assets::SkinnedVertex* src_verts, size_t vert_count, const uint16_t* src_indices,
                         size_t index_count, std::vector<hand_assets::SkinnedVertex>& out_verts,
                         std::vector<uint16_t>& out_indices) {
  out_verts.resize(vert_count);
  for (size_t i = 0; i < vert_count; ++i) {
    out_verts[i] = src_verts[i];
    out_verts[i].pos[0] = -out_verts[i].pos[0];
    out_verts[i].normal[0] = -out_verts[i].normal[0];
  }
  out_indices.resize(index_count);
  for (size_t i = 0; i + 2 < index_count; i += 3) {
    out_indices[i] = src_indices[i];
    out_indices[i + 1] = src_indices[i + 2];
    out_indices[i + 2] = src_indices[i + 1];
  }
}

OutlinePlacement place_hand_quad_joints(const fho::Hand& hand, const float eyes_pos[2][3], float padding_m,
                                        float height_to_width) {
  Vec3 pts[fho::kJoints + 1];
  for (int i = 0; i < fho::kJoints; ++i) pts[i] = {hand.joints[i][0], hand.joints[i][1], hand.joints[i][2]};
  pts[fho::kJoints] = pts[1] + unit(pts[1] - pts[12], {0.0f, -1.0f, 0.0f}) * 0.095f;

  Vec3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
  for (int i = 0; i <= fho::kJoints; ++i) {
    lo.x = std::min(lo.x, pts[i].x);
    lo.y = std::min(lo.y, pts[i].y);
    lo.z = std::min(lo.z, pts[i].z);
    hi.x = std::max(hi.x, pts[i].x);
    hi.y = std::max(hi.y, pts[i].y);
    hi.z = std::max(hi.z, pts[i].z);
  }
  const Vec3 centre = (lo + hi) * 0.5f;
  const Vec3 eye_l{eyes_pos[0][0], eyes_pos[0][1], eyes_pos[0][2]};
  const Vec3 eye_r{eyes_pos[1][0], eyes_pos[1][1], eyes_pos[1][2]};
  const Vec3 eye_mid = (eye_l + eye_r) * 0.5f;

  const Vec3 z = unit(eye_mid - centre, {0.0f, 0.0f, 1.0f});
  const Vec3 up = std::fabs(z.y) > 0.99f ? Vec3{0.0f, 0.0f, -1.0f} : Vec3{0.0f, 1.0f, 0.0f};
  const Vec3 x = unit(cross(up, z), {1.0f, 0.0f, 0.0f});
  const Vec3 y = cross(z, x);
  const Vec3 fwd = z * -1.0f;

  float max_abs_x = 0.0f, max_abs_y = 0.0f;
  const Vec3 eyes[2] = {eye_l, eye_r};
  const float pad = std::max(padding_m, 0.015f);
  for (int e = 0; e < 2; ++e) {
    const float cz = std::max(dot(centre - eyes[e], fwd), 0.08f);
    for (int i = 0; i <= fho::kJoints; ++i) {
      const Vec3 d = pts[i] - eyes[e];
      const float dz = std::max(dot(d, fwd), 0.04f);
      const float scale = cz / dz;
      const Vec3 on_plane = eyes[e] + d * scale - centre;
      max_abs_x = std::max(max_abs_x, std::fabs(dot(on_plane, x)) + pad * scale);
      max_abs_y = std::max(max_abs_y, std::fabs(dot(on_plane, y)) + pad * scale);
    }
  }

  const float h_ratio = std::max(height_to_width, 0.25f);
  const float need_half_x = std::max(max_abs_x, max_abs_y / h_ratio);
  const float half_x = std::clamp(need_half_x * 1.08f, 0.16f, 0.48f);

  OutlinePlacement out{};
  const Vec3 axes[4] = {x, y, z, centre};
  for (int c = 0; c < 4; ++c) {
    out.pose[0][c] = axes[c].x;
    out.pose[1][c] = axes[c].y;
    out.pose[2][c] = axes[c].z;
  }
  out.width_m = 2.0f * half_x;
  return out;
}

void build_offaxis_view_proj(const OutlinePlacement& quad, float half_x_m, float half_y_m, const float eye_pos[3],
                             float near_m, float far_m, float out_col_major[16]) {
  const Vec3 X{quad.pose[0][0], quad.pose[1][0], quad.pose[2][0]};
  const Vec3 Y{quad.pose[0][1], quad.pose[1][1], quad.pose[2][1]};
  const Vec3 Z{quad.pose[0][2], quad.pose[1][2], quad.pose[2][2]};
  const Vec3 C{quad.pose[0][3], quad.pose[1][3], quad.pose[2][3]};
  const Vec3 F = Z * -1.0f;
  const Vec3 E{eye_pos[0], eye_pos[1], eye_pos[2]};

  const float ox = dot(C - E, X);
  const float oy = dot(C - E, Y);
  const float oz = std::max(dot(C - E, F), 0.06f);

  const float hx = std::max(half_x_m, 0.01f);
  const float hy = std::max(half_y_m, 0.01f);

  const float sx = oz / hx, tx = -ox / hx;
  const float sy = -oz / hy, ty = oy / hy;
  const float sz = far_m / (far_m - near_m);
  const float tz = -(far_m * near_m) / (far_m - near_m);

  const Vec3 r0 = X * sx + F * tx;
  const float w0 = -(sx * dot(E, X) + tx * dot(E, F));

  const Vec3 r1 = Y * sy + F * ty;
  const float w1 = -(sy * dot(E, Y) + ty * dot(E, F));

  const Vec3 r2 = F * sz;
  const float w2 = -sz * dot(E, F) + tz;

  const Vec3 r3 = F;
  const float w3 = -dot(E, F);

  out_col_major[0] = r0.x;
  out_col_major[4] = r0.y;
  out_col_major[8] = r0.z;
  out_col_major[12] = w0;

  out_col_major[1] = r1.x;
  out_col_major[5] = r1.y;
  out_col_major[9] = r1.z;
  out_col_major[13] = w1;

  out_col_major[2] = r2.x;
  out_col_major[6] = r2.y;
  out_col_major[10] = r2.z;
  out_col_major[14] = w2;

  out_col_major[3] = r3.x;
  out_col_major[7] = r3.y;
  out_col_major[11] = r3.z;
  out_col_major[15] = w3;
}

void invert_rigid_pose(const float pose[3][4], float out_col_major[16]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) out_col_major[c * 4 + r] = pose[c][r];
    out_col_major[12 + r] = -(pose[0][r] * pose[0][3] + pose[1][r] * pose[1][3] + pose[2][r] * pose[2][3]);
  }
  out_col_major[3] = 0.0f;
  out_col_major[7] = 0.0f;
  out_col_major[11] = 0.0f;
  out_col_major[15] = 1.0f;
}
