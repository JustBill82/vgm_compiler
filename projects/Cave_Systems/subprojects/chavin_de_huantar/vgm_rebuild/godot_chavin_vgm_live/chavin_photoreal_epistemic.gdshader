shader_type spatial;
render_mode cull_back, depth_draw_opaque;

// Instant 0.0 us Epistemic Mode Switch:
//   0.0 = Photoreal Living Dressing (Real 1024px Chavin PBR Triplanar + High-Pass Detail Ratio on Immutable LiDAR Skeleton)
//   1.0 = Pure Instrument Truth (Raw Linearized LiDAR COLOR + Exact Broken-P1 Normals)
//   2.0 = False-Color Provenance Overlay (MASK_SYNTHETIC_CLOSURE, Cavity AO, Nyquist Contours)
uniform float u_audit_mode = 0.0;
uniform float u_detail_strength : hint_range(0.0, 1.5) = 1.0;
uniform float u_voxel_res_m = 0.12;
uniform vec3 u_dyadic_origin = vec3(50.0, 10.0, 50.0);
uniform float u_delight_strength : hint_range(0.0, 1.0) = 0.36;
uniform float u_deshadow_strength : hint_range(0.0, 1.0) = 0.32;
uniform float u_albedo_detail_mix : hint_range(0.0, 1.0) = 0.62;
uniform float u_normal_strength : hint_range(0.0, 2.0) = 1.15;
uniform float u_roughness_bias : hint_range(-0.2, 0.2) = 0.0;

// 3 Real 1024x1024 Seamless Chavin PBR Material Slots (Wall/Steep, Flat/Floor/Turf, Accent/Mortar/Granite)
uniform sampler2D tex_wall_alb : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_wall_nrm : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_wall_rgh : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 mean_wall_alb = vec3(0.5);
uniform float scale_wall = 0.34;

uniform sampler2D tex_flat_alb : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_flat_nrm : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_flat_rgh : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 mean_flat_alb = vec3(0.5);
uniform float scale_flat = 0.28;

uniform sampler2D tex_acc_alb : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_acc_nrm : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_acc_rgh : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 mean_acc_alb = vec3(0.5);
uniform float scale_acc = 0.42;

// Archive routing mode: 0=Exterior Site, 1=B&W Portal (black limestone / white granite), 2=Lanzon Gallery, 3=8mm Monolith
uniform int u_surface_profile = 0;

// Union-AABB early-Z nested 3D volume cutout
uniform int child_count = 0;
uniform vec3 child_union_min = vec3(1e9);
uniform vec3 child_union_max = vec3(-1e9);
uniform vec3 child_min[4];
uniform vec3 child_max[4];

varying vec3 v_world_pos;
varying vec3 v_world_nrm;
varying vec2 v_cav_inten;
varying float v_synth_closure;

struct TriSample {
	vec3 alb;
	vec3 nrm_w;
	float rgh;
};

// World-space triplanar PBR sampling with true Whiteout/UDN normal projection onto macro Broken-P1 normal!
TriSample sample_triplanar(
	sampler2D s_alb, sampler2D s_nrm, sampler2D s_rgh,
	vec3 lp, vec3 n_w, float tile_scale
) {
	vec3 bw = pow(abs(n_w), vec3(5.0));
	bw /= max(bw.x + bw.y + bw.z, 1e-5);

	vec2 uv_x = lp.zy * tile_scale;
	vec2 uv_y = lp.xz * tile_scale;
	vec2 uv_z = lp.xy * tile_scale;

	vec3 ax = texture(s_alb, uv_x).rgb;
	vec3 ay = texture(s_alb, uv_y).rgb;
	vec3 az = texture(s_alb, uv_z).rgb;
	vec3 alb = ax * bw.x + ay * bw.y + az * bw.z;

	float rx = texture(s_rgh, uv_x).r;
	float ry = texture(s_rgh, uv_y).r;
	float rz = texture(s_rgh, uv_z).r;
	float rgh = rx * bw.x + ry * bw.y + rz * bw.z;

	// Decode tangent-space normal maps [0,1] -> [-1,1] and project via UDN onto each axis plane
	vec3 tx = texture(s_nrm, uv_x).rgb * 2.0 - 1.0;
	vec3 ty = texture(s_nrm, uv_y).rgb * 2.0 - 1.0;
	vec3 tz = texture(s_nrm, uv_z).rgb * 2.0 - 1.0;

	vec3 nx = vec3(n_w.x, n_w.y + tx.y, n_w.z + tx.x);
	vec3 ny = vec3(n_w.x + ty.x, n_w.y, n_w.z + ty.y);
	vec3 nz = vec3(n_w.x + tz.x, n_w.y + tz.y, n_w.z);
	vec3 nrm_w = normalize(nx * bw.x + ny * bw.y + nz * bw.z);

	TriSample o;
	o.alb = alb;
	o.nrm_w = nrm_w;
	o.rgh = rgh;
	return o;
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_world_nrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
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

	if (u_audit_mode > 0.5 && u_audit_mode < 1.5) {
		// Pure Instrument Truth (0.0 us X-Ray back to immutable LiDAR skeleton!)
		ALBEDO = pow(raw_rgb, vec3(2.2));
		NORMAL = normalize((VIEW_MATRIX * vec4(macro_n, 0.0)).xyz);
		ROUGHNESS = 0.90;
		SPECULAR = 0.12;
		METALLIC = 0.0;
	} else if (u_audit_mode >= 1.5) {
		// False-Color Epistemic Provenance Overlay
		vec3 cav_col = mix(vec3(0.06, 0.24, 0.56), vec3(0.92, 0.72, 0.24), clamp(cav, 0.0, 1.0));
		float nyq_grid = abs(fract((v_world_pos.y - u_dyadic_origin.y) / max(u_voxel_res_m * 4.0, 0.05)) - 0.5);
		float contour = smoothstep(0.04, 0.10, nyq_grid);
		vec3 prov = mix(cav_col, vec3(0.18, 0.85, 0.42), smoothstep(0.35, 0.78, slope) * 0.45) * mix(0.65, 1.0, contour);
		prov = mix(prov, vec3(1.0, 0.08, 0.72), step(0.5, v_synth_closure));
		ALBEDO = prov;
		NORMAL = normalize((VIEW_MATRIX * vec4(macro_n, 0.0)).xyz);
		ROUGHNESS = 0.92;
		SPECULAR = 0.08;
		METALLIC = 0.0;
	} else {
		// Photoreal Living Material Anchored to Real LiDAR Skeleton!
		vec3 lp = v_world_pos - u_dyadic_origin;
		float luma = dot(raw_rgb, vec3(0.299, 0.587, 0.114));
		float green_ex = raw_rgb.g - 0.5 * (raw_rgb.r + raw_rgb.b);

		// Compute 3-way physical surface weights strictly from immutable scan attributes
		float w_wall = 0.0;
		float w_flat = 0.0;
		float w_acc  = 0.0;
		if (u_surface_profile == 0) {
			// Exterior Site: wall=Chavin Warm Ashlar, flat=Plaza Sandstone Flagstones, acc=Highland Turf
			float is_turf = smoothstep(0.004, 0.036, green_ex) * smoothstep(0.55, 0.15, slope);
			float is_wall = smoothstep(0.16, 0.52, slope) * (1.0 - 0.7 * is_turf);
			float is_flat = max(0.05, 1.0 - is_turf - is_wall);
			w_wall = is_wall;
			w_flat = is_flat;
			w_acc  = is_turf;
		} else if (u_surface_profile == 1) {
			// Black & White Portal: wall=White Granite, flat=Black Limestone, acc=Warm Flanking Ashlar
			float is_black = smoothstep(0.42, 0.24, luma) * smoothstep(0.48, 0.26, inten);
			float is_white = (1.0 - is_black) * smoothstep(0.22, 0.52, slope);
			float is_flank = max(0.05, 1.0 - is_black - is_white);
			w_wall = is_white;
			w_flat = is_black;
			w_acc  = is_flank;
		} else if (u_surface_profile == 2) {
			// Subterranean Lanzon Gallery: wall=Gallery Ashlar Stone, flat=Gallery Floor Slabs, acc=Dark Ashlar
			float is_floor = smoothstep(0.32, 0.08, slope) * step(0.2, macro_n.y);
			float is_dark  = smoothstep(0.44, 0.22, cav) * (1.0 - is_floor);
			float is_wall  = max(0.05, 1.0 - is_floor - is_dark);
			w_wall = is_wall;
			w_flat = is_floor;
			w_acc  = is_dark;
		} else {
			// 4.53m Carved Granite Lanzon Monolith (8mm): pure fine micro-crystalline granite!
			w_wall = 1.0;
			w_flat = 0.0;
			w_acc  = 0.0;
		}
		float wsum = max(w_wall + w_flat + w_acc, 1e-5);
		w_wall /= wsum; w_flat /= wsum; w_acc /= wsum;

		TriSample sw = sample_triplanar(tex_wall_alb, tex_wall_nrm, tex_wall_rgh, lp, macro_n, scale_wall);
		TriSample sf = sample_triplanar(tex_flat_alb, tex_flat_nrm, tex_flat_rgh, lp, macro_n, scale_flat);
		TriSample sa = sample_triplanar(tex_acc_alb,  tex_acc_nrm,  tex_acc_rgh,  lp, macro_n, scale_acc);

		// Mean-normalized detail ratio preserves 100% of real LiDAR macro color & weathering!
		vec3 rat_w = clamp(sw.alb / max(mean_wall_alb, vec3(0.08)), vec3(0.45), vec3(1.65));
		vec3 rat_f = clamp(sf.alb / max(mean_flat_alb, vec3(0.08)), vec3(0.45), vec3(1.65));
		vec3 rat_a = clamp(sa.alb / max(mean_acc_alb,  vec3(0.08)), vec3(0.45), vec3(1.65));
		vec3 detail_ratio = rat_w * w_wall + rat_f * w_flat + rat_a * w_acc;

		// Subtle micro-detail sharpness boost on masonry crevices & grass texture
		float str = clamp(u_detail_strength, 0.0, 1.5);
		vec3 blended_n = normalize(sw.nrm_w * w_wall + sf.nrm_w * w_flat + sa.nrm_w * w_acc);
		vec3 final_n = normalize(mix(macro_n, blended_n, clamp(u_normal_strength * str * 0.72, 0.0, 1.0)));

		// De-lighting + de-shadowing + cavity-weighted contact occlusion
		float dl_gain = clamp(((1.0 - u_delight_strength) * max(luma, 0.05) + u_delight_strength * inten) / max(luma, 0.05), 0.62, 1.48);
		float ds_gain = mix(1.0, 1.0 / clamp(0.64 + 0.36 * cav, 0.64, 1.0), u_deshadow_strength);
		float cav_ao  = mix(0.68, 1.06, clamp(cav, 0.0, 1.0));

		// Slightly enrich highland turf greenery where real LiDAR confirmed grass
		vec3 base_srgb = clamp(raw_rgb * dl_gain * ds_gain, vec3(0.0), vec3(1.0));
		if (u_surface_profile == 0 && w_acc > 0.25) {
			vec3 lush_hint = vec3(base_srgb.r * 0.90, min(1.0, base_srgb.g * 1.12), base_srgb.b * 0.84);
			base_srgb = mix(base_srgb, lush_hint, w_acc * 0.45 * clamp(str, 0.0, 1.0));
		}

		vec3 macro_lin = pow(base_srgb, vec3(2.2));
		vec3 detail_lin = pow(mix(vec3(1.0), detail_ratio, clamp(u_albedo_detail_mix * str, 0.0, 0.95)), vec3(1.85));
		ALBEDO = macro_lin * detail_lin * cav_ao;

		NORMAL = normalize((VIEW_MATRIX * vec4(final_n, 0.0)).xyz);

		float rgh_tex = sw.rgh * w_wall + sf.rgh * w_flat + sa.rgh * w_acc;
		// Damp micro-glint on subterranean gallery walls vs crisp matte dry exterior sandstone!
		float r_min = (u_surface_profile == 1 || u_surface_profile == 2) ? 0.56 : 0.76;
		ROUGHNESS = clamp(mix(0.90, rgh_tex, clamp(str, 0.0, 1.0)) + u_roughness_bias, r_min, 0.98);
		SPECULAR = (u_surface_profile == 1 || u_surface_profile == 2) ? 0.22 : 0.12;
		METALLIC = 0.0;
	}
}
