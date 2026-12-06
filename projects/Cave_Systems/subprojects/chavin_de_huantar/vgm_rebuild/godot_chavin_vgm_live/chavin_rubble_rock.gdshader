shader_type spatial;
render_mode cull_back, depth_draw_opaque;

uniform sampler2D tex_nrm : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D tex_rgh : filter_linear_mipmap_anisotropic, repeat_enable;

varying vec3 v_world_pos;
varying vec3 v_world_nrm;
varying vec3 v_col;

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_world_nrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
	v_col = COLOR.rgb;
}

void fragment() {
	vec3 n_w = normalize(v_world_nrm);
	vec3 bw = pow(abs(n_w), vec3(4.0));
	bw /= max(bw.x + bw.y + bw.z, 1e-5);
	vec3 tx = texture(tex_nrm, v_world_pos.zy * 2.2).rgb * 2.0 - 1.0;
	vec3 ty = texture(tex_nrm, v_world_pos.xz * 2.2).rgb * 2.0 - 1.0;
	vec3 tz = texture(tex_nrm, v_world_pos.xy * 2.2).rgb * 2.0 - 1.0;
	vec3 pert = normalize(
		vec3(n_w.x, n_w.y + tx.y * 0.6, n_w.z + tx.x * 0.6) * bw.x +
		vec3(n_w.x + ty.x * 0.6, n_w.y, n_w.z + ty.y * 0.6) * bw.y +
		vec3(n_w.x + tz.x * 0.6, n_w.y + tz.y * 0.6, n_w.z) * bw.z
	);
	float rgh = texture(tex_rgh, v_world_pos.xz * 2.2).r;
	// Warm dusty sandstone scree shading (matches local LiDAR ground without dark pebble spots!)
	float top_light = mix(0.86, 1.16, clamp(n_w.y * 0.5 + 0.5, 0.0, 1.0));
	ALBEDO = pow(clamp(v_col * 1.12, vec3(0.10), vec3(1.0)), vec3(2.05)) * top_light;
	NORMAL = normalize((VIEW_MATRIX * vec4(pert, 0.0)).xyz);
	ROUGHNESS = clamp(rgh, 0.84, 0.97);
	SPECULAR = 0.09;
	METALLIC = 0.0;
}
