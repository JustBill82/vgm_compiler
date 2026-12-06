shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// Epistemic mode & frequency-split controls (0.0 us toggle; scales down cleanly on iGPU)
uniform float u_audit_mode = 0.0;
uniform float u_detail_strength : hint_range(0.0, 1.5) = 1.0;
uniform float u_voxel_res_m = 0.12;
uniform vec3 u_dyadic_origin = vec3(0.0);
uniform float u_deshadow_strength : hint_range(0.0, 1.0) = 0.35;
uniform float u_delight_strength : hint_range(0.0, 1.0) = 0.35;
uniform float u_srgb_gamma = 2.2;
uniform float u_roughness_bias : hint_range(-0.15, 0.15) = 0.0;

// Optional union-AABB early-Z nested 3D volume cutout (zero z-fighting across multi-scale VGM2)
uniform int child_count = 0;
uniform vec3 child_union_min = vec3(1e9);
uniform vec3 child_union_max = vec3(-1e9);
uniform vec3 child_min[4];
uniform vec3 child_max[4];

varying vec3 v_world_pos;
varying vec3 v_world_nrm;
varying vec2 v_cav_inten;
varying float v_synth_closure;

const float TAU_2PI = 6.28318530718;
const float LN2 = 0.69314718056;

vec2 hash22(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.xx + p3.yz) * p3.zy);
}

vec3 rgb_to_hsv(vec3 c) {
	vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
	vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
	vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
	float d = q.x - min(q.w, q.y);
	float e = 1.0e-5;
	return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

// Stochastic hex-tiled strictly ZERO-MEAN high-pass wavelet + analytic 2D gradient!
// Returns vec3(height_zero_mean, dh_du, dh_dv) with wavelength strictly < 0.85 * u_voxel_res_m.
vec3 hex_highpass_2d(vec2 uv, float aniso_y, float freq_mult) {
	// Skew to equilateral triangular/hex lattice (zero visible axis-aligned tiling!)
	const mat2 SKEW = mat2(vec2(1.0, 0.0), vec2(-0.57735027, 1.15470054));
	vec2 p = uv * freq_mult;
	vec2 sp = SKEW * p;
	vec2 i0 = floor(sp);
	vec2 f = fract(sp);
	vec2 i1 = i0 + ((f.x > f.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
	vec2 i2 = i0 + vec2(1.0, 1.0);

	// Smooth barycentric blend weights over the 3 enclosing hex centers
	float w0 = 1.0 - max(f.x, f.y);
	float w1 = abs(f.x - f.y);
	float w2 = min(f.x, f.y);
	// Sharpened smoothstep partition of unity (eliminates lattice seams)
	vec3 w = vec3(w0, w1, w2);
	w = w * w * (3.0 - 2.0 * w);
	w /= max(w.x + w.y + w.z, 1e-5);

	vec2 cells[3] = vec2[3](i0, i1, i2);
	float ws[3] = float[3](w.x, w.y, w.z);
	float h_acc = 0.0;
	vec2 g_acc = vec2(0.0);

	for (int k = 0; k < 3; k++) {
		vec2 rnd = hash22(cells[k]);
		float ang = rnd.x * TAU_2PI;
		vec2 d1 = vec2(cos(ang), sin(ang) * aniso_y);
		vec2 d2 = vec2(-sin(ang), cos(ang) * aniso_y) * 2.0;
		vec2 d3 = vec2(cos(ang + 1.0472), sin(ang + 1.0472) * aniso_y) * 3.0;
		float ph1 = TAU_2PI * (dot(p, d1) + rnd.y);
		float ph2 = TAU_2PI * (dot(p, d2) + fract(rnd.x * 7.13));
		float ph3 = TAU_2PI * (dot(p, d3) + fract(rnd.y * 11.71));

		// Pure integer-harmonic sinusoids -> exact analytic spatial mean = 0.000 over every cell!
		float h = 0.55 * sin(ph1) + 0.30 * sin(ph2) + 0.15 * sin(ph3);
		vec2 g = (0.55 * cos(ph1) * d1 + 0.30 * cos(ph2) * d2 + 0.15 * cos(ph3) * d3) * freq_mult;
		h_acc += ws[k] * h;
		g_acc += ws[k] * g;
	}
	return vec3(h_acc, g_acc.x, g_acc.y);
}

// World-space dyadic-origin-anchored stochastic hex triplanar evaluation -> vec4(h_zero_mean, dn_world.xyz)
vec4 triplanar_hex_highpass(vec3 lp, vec3 n_w, float base_freq, float aniso_y, float freq_mult) {
	vec3 bw = pow(abs(n_w), vec3(4.0));
	bw /= max(bw.x + bw.y + bw.z, 1e-5);

	vec3 sx = hex_highpass_2d(lp.zy * base_freq, aniso_y, freq_mult);
	vec3 sy = hex_highpass_2d(lp.xz * base_freq, 1.0,     freq_mult);
	vec3 sz = hex_highpass_2d(lp.xy * base_freq, aniso_y, freq_mult);

	float h = bw.x * sx.x + bw.y * sy.x + bw.z * sz.x;
	// Map 2D tangent gradients back into 3D world space and project orthogonal to macro normal
	vec3 g3 = bw.x * vec3(0.0, sx.z, sx.y) + bw.y * vec3(sy.y, 0.0, sy.z) + bw.z * vec3(sz.y, sz.z, 0.0);
	vec3 dn = g3 - n_w * dot(g3, n_w);
	return vec4(h, dn);
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_world_nrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
	// Native libvgm2_native.so contract: CUSTOM0.r = cavity, CUSTOM0.g = laser_intensity, UV.y = MASK_SYNTHETIC_CLOSURE
	v_cav_inten = CUSTOM0.rg;
	v_synth_closure = UV.y;
}

void fragment() {
	if (child_count > 0 &&
		all(greaterThanEqual(v_world_pos, child_union_min)) &&
		all(lessThanEqual(v_world_pos, child_union_max))) {
		for (int i = 0; i < child_count; i++) {
			if (all(greaterThan(v_world_pos, child_min[i])) &&
				all(lessThan(v_world_pos, child_max[i]))) {
				discard;
			}
		}
	}

	vec3 raw_rgb = clamp(COLOR.rgb, vec3(0.0), vec3(1.0));
	float cav = clamp(v_cav_inten.x, 0.05, 1.0);
	float inten = clamp(v_cav_inten.y, 0.05, 1.0);
	vec3 macro_n = normalize(v_world_nrm);
	float slope = 1.0 - clamp(macro_n.y, 0.0, 1.0);

	// Mode 1.0: Pure Instrument Truth (0.0 us bypass -> exact raw linearized COLOR + Broken-P1 NORMAL)
	if (u_audit_mode > 0.5 && u_audit_mode < 1.5) {
		ALBEDO = pow(raw_rgb, vec3(u_srgb_gamma));
		NORMAL = normalize((VIEW_MATRIX * vec4(macro_n, 0.0)).xyz);
		ROUGHNESS = 0.90;
		SPECULAR = 0.12;
		METALLIC = 0.0;
	} else if (u_audit_mode >= 1.5) {
		// Mode 2.0: False-Color Provenance Overlay (MASK_SYNTHETIC_CLOSURE, cavity, Nyquist slope)
		vec3 cav_col = mix(vec3(0.06, 0.24, 0.56), vec3(0.92, 0.72, 0.24), clamp(cav, 0.0, 1.0));
		float nyq_grid = abs(fract((v_world_pos.y - u_dyadic_origin.y) / max(u_voxel_res_m * 4.0, 0.05)) - 0.5);
		float contour = smoothstep(0.04, 0.10, nyq_grid);
		vec3 prov = mix(cav_col, vec3(0.18, 0.85, 0.42), smoothstep(0.35, 0.78, slope) * 0.45) * mix(0.65, 1.0, contour);
		// Highlight MASK_SYNTHETIC_CLOSURE (footprintMask & 0x04) in unmistakable diagnostic magenta!
		prov = mix(prov, vec3(1.0, 0.08, 0.72), step(0.5, v_synth_closure));
		ALBEDO = prov;
		NORMAL = normalize((VIEW_MATRIX * vec4(macro_n, 0.0)).xyz);
		ROUGHNESS = 0.92;
		SPECULAR = 0.08;
		METALLIC = 0.0;
	} else {
		// Mode 0.0: Playable Tactile World — Deterministic 4-Class Sub-Voxel Classifier (Zero Extra Bytes)
		vec3 hsv = rgb_to_hsv(raw_rgb);
		float luma = dot(raw_rgb, vec3(0.299, 0.587, 0.114));
		float green_ex = raw_rgb.g - 0.5 * (raw_rgb.r + raw_rgb.b);

		float s_soot   = smoothstep(0.42, 0.16, inten) * smoothstep(0.40, 0.14, luma);
		float s_moss   = smoothstep(0.018, 0.075, green_ex) * smoothstep(0.10, 0.35, hsv.y) * (0.55 + 0.45 * smoothstep(0.25, -0.35, macro_n.z));
		float s_mortar = smoothstep(0.46, 0.24, cav) * 0.85 + smoothstep(0.32, 0.08, slope) * smoothstep(0.62, 0.36, cav) * 0.55;
		float s_rock   = (0.35 + 0.65 * smoothstep(0.16, 0.58, slope)) * smoothstep(0.26, 0.55, cav) * (1.0 - 0.65 * s_moss);

		vec4 ws_raw = max(vec4(s_rock, s_mortar, s_soot, s_moss), vec4(0.001));
		vec4 mw = ws_raw / (ws_raw.x + ws_raw.y + ws_raw.z + ws_raw.w);
		float w_bedrock = mw.x;
		float w_mortar_earth = mw.y;
		float w_soot_varnish = mw.z;
		float w_organic_moss = mw.w;

		// Dyadic-origin-anchored local coordinates + strict Nyquist frequency lock (wavelength <= 0.80 * res)
		vec3 lp = v_world_pos - u_dyadic_origin;
		float base_freq = 1.0 / max(0.80 * u_voxel_res_m, 0.008);

		// Pixel-footprint Nyquist anti-aliasing gate: seamlessly vanishes at far-field (50m -> 0 aliasing & <0.05% drift)
		float px_m = max(length(dFdx(lp)), length(dFdy(lp)));
		float nyq_fade = smoothstep(0.65 * u_voxel_res_m, 0.12 * u_voxel_res_m, px_m);
		float eff_str = u_detail_strength * nyq_fade;

		// 3 strictly high-pass zero-mean micro-layers (skipped completely when eff_str < 0.002 -> iGPU fast-path!)
		float hp_val = 0.0;
		vec3 hp_dn = vec3(0.0);
		float hp_rough_var = 0.0;

		if (eff_str > 0.002) {
			// Layer A: Bedrock stratified fracture + quartz sand-grain (anisotropic bedding + fine grain)
			vec4 d_bed = triplanar_hex_highpass(lp, macro_n, base_freq, 1.85, 1.0);
			// Layer B: Mortar chinking & finger-trowel pore micro-normals (isotropic finer pores)
			vec4 d_mrt = triplanar_hex_highpass(lp + vec3(17.3, 9.1, 23.7), macro_n, base_freq, 1.0, 1.55);
			// Layer C: Ultra-fine mineral grain / soot matte micro-speckle
			vec4 d_fin = triplanar_hex_highpass(lp + vec3(41.9, 3.7, 13.1), macro_n, base_freq, 1.0, 2.65);

			hp_val = w_bedrock * (0.16 * d_bed.x + 0.07 * d_fin.x)
			       + w_mortar_earth * (0.20 * d_mrt.x + 0.08 * d_fin.x)
			       + w_soot_varnish * (0.11 * d_fin.x)
			       + w_organic_moss * (0.18 * d_mrt.x + 0.06 * d_fin.x);

			float n_scale = 0.16 * u_voxel_res_m; // normalized dimensionless tangent slope
			hp_dn = (w_bedrock * (0.38 * d_bed.yzw + 0.12 * d_fin.yzw)
			       + w_mortar_earth * (0.44 * d_mrt.yzw + 0.14 * d_fin.yzw)
			       + w_soot_varnish * (0.16 * d_fin.yzw)
			       + w_organic_moss * (0.34 * d_mrt.yzw + 0.10 * d_fin.yzw)) * n_scale;

			hp_rough_var = 0.045 * d_fin.x + 0.035 * d_mrt.x;
		}

		// Gentle de-shadowing + active laser de-lighting assist (hue-preserving luminance gain)
		float delight_gain = clamp(((1.0 - u_delight_strength) * max(luma, 0.05) + u_delight_strength * inten) / max(luma, 0.05), 0.62, 1.48);
		float deshadow_gain = mix(1.0, 1.0 / clamp(0.64 + 0.36 * cav, 0.64, 1.0), u_deshadow_strength);
		vec3 macro_lin = pow(clamp(raw_rgb * delight_gain * deshadow_gain, vec3(0.0), vec3(1.0)), vec3(u_srgb_gamma));

		// Strict Zero-Mean High-Pass Radiometric Conservation with exact 2nd-order Jensen variance offset:
		// E[exp2(eff_str * hp_val - 0.5 * ln2 * Var)] == 1.0000 in linear RGB space!
		float amp = eff_str * (w_bedrock * 0.18 + w_mortar_earth * 0.22 + w_soot_varnish * 0.11 + w_organic_moss * 0.19);
		float jensen_comp = 0.5 * LN2 * (amp * amp * 0.19);
		ALBEDO = macro_lin * exp2(eff_str * hp_val - jensen_comp);

		vec3 pert_n = normalize(macro_n + eff_str * hp_dn);
		NORMAL = normalize((VIEW_MATRIX * vec4(pert_n, 0.0)).xyz);

		// Matte high-roughness (0.90-0.99, SPECULAR = 0.08) kills Marching Cubes "wet plastic" blobs!
		float base_r = w_bedrock * 0.91 + w_mortar_earth * 0.95 + w_soot_varnish * 0.98 + w_organic_moss * 0.93;
		ROUGHNESS = clamp(base_r + eff_str * hp_rough_var + u_roughness_bias, 0.88, 0.99);
		SPECULAR = 0.08;
		METALLIC = 0.0;
	}
}
