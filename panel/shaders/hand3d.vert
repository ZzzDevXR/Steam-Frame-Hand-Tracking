#version 450

layout(location = 0) in vec4 a_pos_fade;
layout(location = 1) in vec4 a_norm_pinch;
layout(location = 2) in vec4 a_color_region;
layout(location = 3) in uvec4 a_joints;
layout(location = 4) in vec4 a_weights;

layout(std140, set = 0, binding = 0) uniform EyeUniforms {
  mat4 view_proj;
  mat4 head_from_world;
  mat4 cam0_from_head;
  mat4 cam1_from_head;
  vec4 cam0_K;
  vec4 cam0_kb4;
  vec4 cam1_K;
  vec4 cam1_kb4;
  vec4 cam_dims;
  vec4 eye_world;
  vec4 ink;
  vec4 params;
  vec4 time_misc;
  vec4 button;
  vec4 button_normal;
  mat4 resize[17];
  vec4 dq_real[17];
  vec4 dq_dual[17];
} u;

layout(location = 0) out vec3 v_pos_head;
layout(location = 1) out vec3 v_normal_w;
layout(location = 2) out vec3 v_view_w;
layout(location = 3) out vec4 v_color_region;
layout(location = 4) out vec4 v_local_fade;
layout(location = 5) out float v_pinch;

vec3 quat_rotate(vec4 q, vec3 v) {
  const vec3 uv = cross(q.xyz, v);
  return v + 2.0 * (q.w * uv + cross(q.xyz, uv));
}

void main() {
  const mat4 m_res = u.resize[a_joints.x] * a_weights.x + u.resize[a_joints.y] * a_weights.y +
                     u.resize[a_joints.z] * a_weights.z + u.resize[a_joints.w] * a_weights.w;
  const vec3 p_sized = (m_res * vec4(a_pos_fade.xyz, 1.0)).xyz;

  const vec4 q0 = u.dq_real[a_joints.x];
  const float s1 = dot(q0, u.dq_real[a_joints.y]) < 0.0 ? -1.0 : 1.0;
  const float s2 = dot(q0, u.dq_real[a_joints.z]) < 0.0 ? -1.0 : 1.0;
  const float s3 = dot(q0, u.dq_real[a_joints.w]) < 0.0 ? -1.0 : 1.0;

  vec4 br = u.dq_real[a_joints.x] * a_weights.x + u.dq_real[a_joints.y] * (s1 * a_weights.y) +
            u.dq_real[a_joints.z] * (s2 * a_weights.z) + u.dq_real[a_joints.w] * (s3 * a_weights.w);
  vec4 bd = u.dq_dual[a_joints.x] * a_weights.x + u.dq_dual[a_joints.y] * (s1 * a_weights.y) +
            u.dq_dual[a_joints.z] * (s2 * a_weights.z) + u.dq_dual[a_joints.w] * (s3 * a_weights.w);

  const float inv_len = inversesqrt(max(dot(br, br), 1e-12));
  br *= inv_len;
  bd *= inv_len;

  const vec3 t = 2.0 * (br.w * bd.xyz - bd.w * br.xyz + cross(br.xyz, bd.xyz));
  const vec3 skinned_pos = quat_rotate(br, p_sized) + t;
  const vec3 n = normalize(quat_rotate(br, a_norm_pinch.xyz));

  const float inflate = u.eye_world.w;
  const vec3 pos_w = skinned_pos + n * inflate;
  const vec3 sample_w = skinned_pos + n * (inflate * 0.25);

  gl_Position = u.view_proj * vec4(pos_w, 1.0);
  v_pos_head = (u.head_from_world * vec4(sample_w, 1.0)).xyz;
  v_normal_w = n;
  v_view_w = u.eye_world.xyz - pos_w;
  v_color_region = a_color_region;
  v_local_fade = vec4(a_pos_fade.xyz, a_pos_fade.w);
  v_pinch = a_norm_pinch.w;
}
