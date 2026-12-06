shader_type spatial;
render_mode cull_back, depth_draw_opaque;

uniform float u_haze_strength = 0.52;

varying vec3 v_world_pos;
varying vec3 v_world_nrm;

float hash21(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}
float vnoise(vec2 p) {
	vec2 i = floor(p); vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
	           mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p) {
	float v = 0.0; float a = 0.5;
	mat2 r = mat2(vec2(0.8, 0.6), vec2(-0.6, 0.8));
	for (int i = 0; i < 4; i++) { v += a * vnoise(p); p = r * p * 2.05; a *= 0.5; }
	return v;
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	v_world_nrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec3 n = normalize(v_world_nrm);
	float slope = 1.0 - clamp(n.y, 0.0, 1.0);
	float h = v_world_pos.y;
	float n1 = fbm(v_world_pos.xz * 0.0045);
	float n2 = fbm(v_world_pos.xz * 0.018 + vec2(13.1, 7.7));
	float strata = 0.88 + 0.12 * sin(h * 0.08 + n1 * 4.5);

	// Conchucos Valley Biome Zonation (0..1207m above Chavin -> 3,180m to 4,387m Cordillera Blanca!)
	vec3 valley_green = vec3(0.10, 0.17, 0.08) * (0.80 + 0.40 * n2);
	vec3 puna_ochre   = vec3(0.24, 0.21, 0.14) * (0.82 + 0.36 * n1);
	vec3 andes_rock   = vec3(0.18, 0.18, 0.21) * strata * (0.76 + 0.48 * n2);
	vec3 snow_peak    = vec3(0.88, 0.91, 0.96);

	vec3 col = mix(valley_green, puna_ochre, smoothstep(140.0, 420.0, h + n1 * 90.0));
	col = mix(col, andes_rock, smoothstep(0.18, 0.46, slope) * 0.85 + smoothstep(460.0, 780.0, h) * 0.55);
	float snow_w = smoothstep(820.0, 1080.0, h + n1 * 160.0) * smoothstep(0.58, 0.18, slope);
	col = mix(col, snow_peak, snow_w);

	// Soft high-altitude Rayleigh aerial perspective preserving dramatic mountain ridge depth!
	float dist = length(v_world_pos - CAMERA_POSITION_WORLD);
	float haze = clamp(smoothstep(450.0, 3200.0, dist) * 0.36, 0.0, 0.52);
	vec3 sky_haze = vec3(0.42, 0.56, 0.74);
	ALBEDO = mix(col, sky_haze, haze);
	ROUGHNESS = mix(0.95, 0.75, snow_w);
	SPECULAR = 0.08;
	METALLIC = 0.0;
}
