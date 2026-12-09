#version 450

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

layout(set = 0, binding = 1) uniform sampler2D u_cam_left;
layout(set = 0, binding = 2) uniform sampler2D u_cam_right;

layout(location = 0) in vec3 v_pos_head;
layout(location = 1) in vec3 v_normal_w;
layout(location = 2) in vec3 v_view_w;
layout(location = 3) in vec4 v_color_region;
layout(location = 4) in vec4 v_local_fade;
layout(location = 5) in float v_pinch;

layout(location = 0) out vec4 out_color;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float noise3(vec3 p) {
  const vec3 i = floor(p);
  const vec3 f = fract(p);
  const vec3 s = f * f * (3.0 - 2.0 * f);
  const float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
  const float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  const float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  const float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  const float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  const float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  const float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  const float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  const float nx00 = mix(n000, n100, s.x);
  const float nx10 = mix(n010, n110, s.x);
  const float nx01 = mix(n001, n101, s.x);
  const float nx11 = mix(n011, n111, s.x);
  return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

bool project_kb4(mat4 cam_from_head, vec4 K, vec4 kb4, vec2 inv_dims, vec3 p_head, out vec2 uv, out float weight) {
  const vec3 p = (cam_from_head * vec4(p_head, 1.0)).xyz;
  const float r = length(p.xy);
  const float theta = atan(r, p.z);
  if (theta > 1.54) {
    uv = vec2(0.0);
    weight = 0.0;
    return false;
  }
  const float t2 = theta * theta;
  const float theta_d = theta * (1.0 + t2 * (kb4.x + t2 * (kb4.y + t2 * (kb4.z + t2 * kb4.w))));
  const float scale = r > 1e-6 ? (theta_d / r) : 1.0;
  const vec2 px = K.xy * (p.xy * scale) + K.zw;
  uv = (px + 0.5) * inv_dims;
  const vec2 border = smoothstep(vec2(0.005), vec2(0.03), uv) * smoothstep(vec2(0.005), vec2(0.03), 1.0 - uv);
  const float lens_w = 1.0 - smoothstep(1.36, 1.52, theta);
  weight = border.x * border.y * lens_w;
  return weight > 0.001;
}

vec4 shade_holo(vec3 N, vec3 V, float ndv, float fade_a, float pinch_w, float reg, vec3 lp) {
  const vec3 L1 = normalize(V + vec3(0.28, 0.72, 0.20));
  const vec3 H = normalize(L1 + V);
  const float diff = 0.35 + 0.65 * clamp(dot(N, L1) * 0.65 + 0.35, 0.0, 1.0);
  const float spec = pow(max(dot(N, H), 0.0), 34.0) * 0.42;
  const float fresnel = pow(1.0 - ndv, 2.05);

  const float status_boost = clamp(length(u.ink.rgb - vec3(u.ink.r)) * 2.2, 0.0, 1.0);
  const vec3 accent = mix(vec3(0.32, 0.84, 1.0), u.ink.rgb, 0.32 + 0.68 * status_boost);

  const vec3 core = mix(vec3(0.07, 0.11, 0.22), vec3(0.18, 0.12, 0.30), smoothstep(0.15, 0.85, fresnel)) * diff;

  const float scan = 0.5 + 0.5 * sin(lp.y * 230.0 - u.time_misc.x * 2.6);
  const float band = smoothstep(0.86, 0.99, scan) * (0.28 + 0.55 * fresnel);
  const float wrist_ring = exp(-pow((lp.y + 0.014) / 0.0038, 2.0)) * 0.85;

  const float nail_w = smoothstep(0.50, 0.78, reg);

  vec3 col = mix(core, accent * (1.05 + 0.25 * spec), smoothstep(0.12, 0.82, fresnel));
  col = mix(col, accent * 1.12 + vec3(0.28) + vec3(spec * 0.6), nail_w * 0.42);
  col += accent * (band * 0.45 + wrist_ring) + vec3(spec * 0.55);

  const vec3 pinch_col = mix(vec3(0.45, 0.96, 1.0), vec3(1.0, 0.76, 0.28), smoothstep(0.65, 1.0, u.params.z));
  col = mix(col, pinch_col, pinch_w * 0.75);

  float alpha = mix(0.40, 0.94, fresnel) * u.ink.a;
  alpha = clamp(alpha + band * 0.16 + wrist_ring * 0.35 + pinch_w * 0.28, 0.0, 0.96) * fade_a;
  return vec4(col * alpha, alpha);
}

vec4 shade_toon(vec3 N, vec3 V, float ndv, float fade_a, float pinch_w, float reg, vec3 albedo) {
  const vec3 L1 = normalize(V + vec3(0.32, 0.68, 0.22));
  const vec3 H = normalize(L1 + V);
  const float ndl = dot(N, L1);

  const float lit_band = smoothstep(0.18, 0.26, ndl);
  const float hi_band = smoothstep(0.76, 0.84, ndl);
  const float rim_light = smoothstep(0.55, 0.78, 1.0 - ndv) * smoothstep(-0.15, 0.35, ndl);

  const float nail_w = smoothstep(0.50, 0.78, reg);
  const float status_boost = clamp(length(u.ink.rgb - vec3(u.ink.r)) * 2.2, 0.0, 1.0);

  vec3 base = albedo;
  vec3 shadow_tint = vec3(0.74, 0.70, 0.83);
  vec3 col = mix(base * shadow_tint, base * 1.04, lit_band);
  col += vec3(0.08, 0.07, 0.06) * hi_band;

  const float nail_spec = smoothstep(0.70, 0.85, pow(max(dot(N, H), 0.0), 18.0));
  col = mix(col, mix(col, vec3(1.0, 0.94, 0.96), 0.30) + vec3(0.30) * nail_spec, nail_w);

  const vec3 rim_col = mix(vec3(1.0, 0.97, 0.92), u.ink.rgb, 0.25 + 0.75 * status_boost);
  col = mix(col, rim_col, rim_light * (0.40 + 0.45 * status_boost));

  const vec3 pinch_col = mix(vec3(0.52, 0.92, 1.0), vec3(1.0, 0.72, 0.28), smoothstep(0.65, 1.0, u.params.z));
  col = mix(col, pinch_col, pinch_w * 0.65);

  const float ink_mask = smoothstep(0.31, 0.15, ndv);
  const vec3 outline_col = mix(vec3(0.06, 0.06, 0.10), u.ink.rgb * 0.75, status_boost * 0.75);
  col = mix(col, outline_col, ink_mask * 0.92);

  const float alpha = clamp(0.90 + ink_mask * 0.08, 0.0, 0.98) * fade_a;
  return vec4(col * alpha, alpha);
}

vec4 shade_paw(vec3 N, vec3 V, float ndv, float fade_a, float pinch_w, float reg, vec3 albedo, vec3 lp) {
  const vec3 L1 = normalize(V + vec3(0.28, 0.72, 0.25));
  const vec3 L2 = normalize(vec3(-0.30, -0.75, 0.30));
  const vec3 H = normalize(L1 + V);
  const float wrap1 = clamp(dot(N, L1) * 0.56 + 0.44, 0.0, 1.0);
  const float fill2 = max(dot(N, L2), 0.0);
  const float fresnel = pow(1.0 - ndv, 2.2);
  const float status_boost = clamp(length(u.ink.rgb - vec3(u.ink.r)) * 2.2, 0.0, 1.0);

  vec3 col;
  if (reg >= 1.5) {
    const float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.55;
    col = albedo * (0.36 + 0.64 * wrap1 + 0.10 * fill2) + vec3(1.0, 0.96, 0.88) * spec;
    col += albedo * fresnel * 0.18;
  } else if (reg >= 0.6) {
    const float spec = pow(max(dot(N, H), 0.0), 26.0) * 0.48;
    const float sss = pow(1.0 - ndv, 1.8) * 0.26;
    const vec3 bean_base = albedo * (0.40 + 0.62 * wrap1 + 0.14 * fill2);
    col = bean_base + vec3(1.0, 0.82, 0.70) * sss + vec3(1.0, 0.95, 0.92) * spec;
    col = mix(col, vec3(1.0, 0.84, 0.52), pinch_w * 0.38);
  } else {
    const float fur_n1 = noise3(vec3(lp.x * 220.0, lp.y * 78.0, lp.z * 220.0));
    const float fur_n2 = noise3(vec3(lp.x * 420.0 + 7.1, lp.y * 150.0, lp.z * 420.0 + 3.7));
    const float strand = (fur_n1 * 0.65 + fur_n2 * 0.35) - 0.5;
    const float fur_mod = 1.0 + strand * 0.18;

    const float velvet = pow(1.0 - ndv, 1.9) * (0.32 + 0.14 * fur_n1);
    const vec3 lit_fur = albedo * fur_mod * (0.42 + 0.56 * wrap1 + 0.12 * fill2);
    const vec3 fuzz_col = mix(albedo, vec3(1.0, 0.96, 0.90), 0.55);
    col = lit_fur + fuzz_col * velvet;
    col = mix(col, vec3(1.0, 0.88, 0.68), pinch_w * 0.20);
  }

  if (status_boost > 0.05) {
    col = mix(col, u.ink.rgb, fresnel * 0.72 * status_boost);
  }

  const float alpha = 0.96 * fade_a;
  return vec4(col * alpha, alpha);
}

vec4 shade_glass(vec3 N, vec3 V, float ndv, float fade_a, float pinch_w, float reg) {
  const vec3 L1 = normalize(V + vec3(0.25, 0.75, 0.18));
  const vec3 H = normalize(L1 + V);
  const float spec = pow(max(dot(N, H), 0.0), 42.0) * 0.45;
  const float fresnel = pow(1.0 - ndv, 2.35);
  const float nail_w = smoothstep(0.50, 0.78, reg);

  vec3 col = mix(vec3(0.18, 0.22, 0.28), u.ink.rgb, 0.35 + 0.65 * fresnel) + vec3(spec) + vec3(0.16) * nail_w;
  const vec3 pinch_col = mix(vec3(0.55, 0.94, 1.0), vec3(1.0, 0.78, 0.35), smoothstep(0.65, 1.0, u.params.z));
  col = mix(col, pinch_col, pinch_w * 0.65);

  float alpha = mix(0.20, 0.86, fresnel) * u.ink.a;
  alpha = clamp(alpha + spec * 0.35 + pinch_w * 0.28, 0.0, 0.94) * fade_a;
  return vec4(col * alpha, alpha);
}

vec4 shade_style(int style, vec3 N, vec3 V, float ndv, float fade_a, float pinch_w, float reg, vec3 albedo, vec3 lp) {
  if (style == 1) return shade_toon(N, V, ndv, fade_a, pinch_w, reg, albedo);
  if (style == 2) return shade_paw(N, V, ndv, fade_a, pinch_w, reg, albedo, lp);
  if (style == 3) return shade_glass(N, V, ndv, fade_a, pinch_w, reg);
  return shade_holo(N, V, ndv, fade_a, pinch_w, reg, lp);
}

vec4 shade_fragment() {
  const vec3 N = normalize(v_normal_w);
  const vec3 V = normalize(v_view_w);
  const float ndv = clamp(dot(N, V), 0.0, 1.0);
  const float fade_a = smoothstep(0.0, 1.0, v_local_fade.w);
  const float pinch_w = v_pinch * u.params.z;
  const int mode = int(u.params.x + 0.5);

  if (mode < 4 || u.params.w < 0.5) {
    const int fallback_style = mode >= 4 ? 0 : mode;
    return shade_style(fallback_style, N, V, ndv, fade_a, pinch_w, v_color_region.a, v_color_region.rgb,
                       v_local_fade.xyz);
  }

  vec2 uv0, uv1;
  float w0 = 0.0, w1 = 0.0;
  const bool ok0 = project_kb4(u.cam0_from_head, u.cam0_K, u.cam0_kb4, u.cam_dims.xy, v_pos_head, uv0, w0);
  const bool ok1 = project_kb4(u.cam1_from_head, u.cam1_K, u.cam1_kb4, u.cam_dims.zw, v_pos_head, uv1, w1);

  float luma = 0.0;
  float cam_w = 0.0;
  if (u.params.y < 0.5) {
    const float g0 = ok0 ? texture(u_cam_left, uv0).r : 0.0;
    const float g1 = (ok1 && w0 < 0.99) ? texture(u_cam_right, uv1).r : 0.0;
    const float s1 = (1.0 - w0) * w1;
    cam_w = clamp(w0 + s1, 0.0, 1.0);
    luma = cam_w > 1e-4 ? (w0 * g0 + s1 * g1) / cam_w : 0.0;
  } else {
    const float g1 = ok1 ? texture(u_cam_right, uv1).r : 0.0;
    const float g0 = (ok0 && w1 < 0.99) ? texture(u_cam_left, uv0).r : 0.0;
    const float s0 = (1.0 - w1) * w0;
    cam_w = clamp(w1 + s0, 0.0, 1.0);
    luma = cam_w > 1e-4 ? (w1 * g1 + s0 * g0) / cam_w : 0.0;
  }

  if (cam_w < 0.01) return shade_holo(N, V, ndv, fade_a, pinch_w, v_color_region.a, v_local_fade.xyz);

  const float tone = clamp(pow(clamp(luma, 0.0, 1.0), 0.84) * 1.08, 0.0, 1.0);
  vec3 col = vec3(tone);

  const float fresnel = pow(1.0 - ndv, 2.6);
  const float status_boost = clamp(length(u.ink.rgb - vec3(u.ink.r)) * 2.4, 0.0, 1.0);
  const float rim_mix = fresnel * (0.14 + 0.55 * status_boost);
  col = mix(col, u.ink.rgb, rim_mix);
  col = mix(col, vec3(0.55, 0.92, 1.0), pinch_w * 0.35);

  const float feather = smoothstep(0.05, 0.42, ndv);
  const float alpha = clamp(feather * 0.96 + rim_mix * 0.35, 0.0, 0.98) * fade_a * cam_w;
  return vec4(col * alpha, alpha);
}

vec4 add_wrist_button(vec4 c) {
  if (u.button.w <= 0.0) return c;
  const vec3 nrm = normalize(u.button_normal.xyz);
  const vec3 rel = (u.eye_world.xyz - v_view_w) - u.button.xyz;
  const float along = dot(rel, nrm);
  if (abs(along) > 0.03) return c;
  const float d = length(rel - nrm * along) / u.button.w;
  if (d > 1.2) return c;
  const float facing = smoothstep(0.15, 0.45, dot(normalize(v_normal_w), nrm));
  if (facing <= 0.0) return c;
  const float aa = 0.08;
  const bool pressed = u.time_misc.w > 1.5;
  const float fill = pressed ? 1.0 : clamp(u.time_misc.w, 0.0, 1.0);
  const float inside = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
  const float rim = inside * smoothstep(0.70 - aa, 0.70 + aa, d);
  const float filled = fill > 0.0 ? 1.0 - smoothstep(fill - aa, fill + aa, d) : 0.0;
  const vec3 idle = vec3(0.36, 0.74, 1.0), lit = vec3(1.0, 0.64, 0.20);
  const vec3 col = pressed ? lit : mix(idle, lit, fill);
  const float a = facing * (pressed ? inside * 0.96 : max(max(rim * 0.95, inside * 0.32), filled * inside * 0.9));
  return vec4(c.rgb * (1.0 - a) + col * a, c.a * (1.0 - a) + a);
}

void main() {
  if (u.time_misc.z > 0.5) {
    if (smoothstep(0.0, 1.0, v_local_fade.w) < 0.5) discard;
    out_color = vec4(0.0);
    return;
  }
  out_color = add_wrist_button(shade_fragment());
}
