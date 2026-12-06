shader_type spatial;
render_mode cull_back, depth_draw_opaque;

uniform int viz_mode = 0;
uniform float rough_base = 0.88;
uniform float cav_strength = 0.25;
uniform float delight_strength = 0.45;
uniform float micro_bump = 0.14;
uniform float micro_freq = 4.5;

// Union-AABB early-Z nested 3D volume cutout (zero z-fighting at 12cm -> 3cm -> 8mm seams!)
uniform int clip_count = 0;
uniform vec3 clip_union_min = vec3(1e9);
uniform vec3 clip_union_max = vec3(-1e9);
uniform vec3 clip_min[4];
uniform vec3 clip_max[4];

varying vec3 v_world_pos;
varying vec3 v_world_nrm;

float hash31(vec3 p) {
	p = fract(p * vec3(0.1031, 0.1030, 0.0973));
	p += dot(p, p.yxz + 33.33);
	return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);
	vec3 u = f * f * (3.0 - 2.0 * f);
	float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
	float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
	float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
	float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
	float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
	float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
	float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
	float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
	float nx00 = mix(n000, n100, u.x);
	float nx10 = mix(n010, n110, u.x);
	float nx01 = mix(n001, n101, u.x);
	float nx11 = mix(n011, n111, u.x);
	return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_world_nrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	if (clip_count > 0) {
		if (all(greaterThanEqual(v_world_pos, clip_union_min)) &&
			all(lessThanEqual(v_world_pos, clip_union_max))) {
			for (int i = 0; i < clip_count; i++) {
				if (all(greaterThan(v_world_pos, clip_min[i])) &&
					all(lessThan(v_world_pos, clip_max[i]))) {
					discard;
				}
			}
		}
	}

	vec3 rgb = COLOR.rgb;
	float cav = clamp(COLOR.a, 0.16, 1.0);
	float inten = clamp(UV.x, 0.08, 1.0);

	// Subtle world-space 3D Andean granite/sandstone micro-grain (preserves real LiDAR vertices!)
	float g0 = vnoise3(v_world_pos * micro_freq);
	float g1 = vnoise3(v_world_pos * (micro_freq * 2.9) + vec3(11.7, 23.1, 7.3));
	float grain = 0.65 * g0 + 0.35 * g1;
	if (micro_bump > 0.001) {
		float eps = 0.035;
		float gx = vnoise3((v_world_pos + vec3(eps, 0.0, 0.0)) * micro_freq);
		float gy = vnoise3((v_world_pos + vec3(0.0, eps, 0.0)) * micro_freq);
		float gz = vnoise3((v_world_pos + vec3(0.0, 0.0, eps)) * micro_freq);
		vec3 grad = vec3(gx - g0, gy - g0, gz - g0) / eps;
		vec3 pert_n = normalize(v_world_nrm - (grad - v_world_nrm * dot(grad, v_world_nrm)) * (micro_bump * 0.18));
		NORMAL = normalize((VIEW_MATRIX * vec4(pert_n, 0.0)).xyz);
	}

	vec3 col = rgb;
	if (viz_mode == 0) {
		// VORK v4 calibrated de-lit photographed stone + active laser intensity + cavity AO
		float luma = max(0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b, 0.05);
		float gain = clamp(((1.0 - delight_strength) * luma + delight_strength * inten) / luma, 0.55, 1.55);
		float shade = ((1.0 - cav_strength) + cav_strength * (0.38 + 0.80 * cav)) * 0.88 * gain;
		vec3 srgb = clamp(rgb * shade * (0.92 + 0.16 * grain), vec3(0.0), vec3(1.0));
		col = pow(srgb, vec3(2.20));
	} else if (viz_mode == 1) {
		// Active LiDAR Laser Reflectance (highlights carved iconography on 8mm Lanzon & B&W granite/limestone!)
		float t = clamp(inten * 1.15, 0.0, 1.0);
		vec3 c_lo = vec3(0.06, 0.09, 0.14);
		vec3 c_md = vec3(0.42, 0.48, 0.52);
		vec3 c_hi = vec3(0.95, 0.90, 0.76);
		col = (t < 0.5) ? mix(c_lo, c_md, t * 2.0) : mix(c_md, c_hi, (t - 0.5) * 2.0);
		col *= (0.72 + 0.35 * cav);
	} else if (viz_mode == 2) {
		// Pure Cavity AO Carved Relief
		float r_val = pow(clamp(0.18 + 0.92 * cav, 0.0, 1.0), 1.35);
		col = vec3(r_val * 0.92, r_val * 0.88, r_val * 0.82);
	} else {
		// Raw Photographed RGB (linearized)
		col = pow(clamp(rgb, vec3(0.0), vec3(1.0)), vec3(2.1));
	}

	ALBEDO = col;
	ROUGHNESS = clamp(rough_base + 0.08 * (grain - 0.5) - 0.06 * (1.0 - cav), 0.58, 0.98);
	SPECULAR = 0.18;
	METALLIC = 0.0;
}
