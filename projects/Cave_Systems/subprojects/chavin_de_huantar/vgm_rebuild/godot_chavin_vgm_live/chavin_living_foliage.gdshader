shader_type spatial;
render_mode cull_disabled, depth_draw_opaque;

uniform float wind_speed = 1.65;
uniform float wind_strength = 0.055;
uniform float green_boost = 1.18;

varying float v_tip;
varying vec3 v_col;

void vertex() {
	v_tip = clamp(UV.y, 0.0, 1.0);
	v_col = COLOR.rgb;
	vec3 wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	// Coherent highland breeze gusts across the Conchucos valley!
	float gust = sin(TIME * wind_speed + wp.x * 0.35 + wp.z * 0.28)
	           + 0.45 * cos(TIME * (wind_speed * 1.7) + wp.x * 0.9 - wp.z * 0.6);
	VERTEX.x += gust * wind_strength * (v_tip * v_tip);
	VERTEX.z += gust * (wind_strength * 0.65) * (v_tip * v_tip);
	// Blend blade normal slightly upward for soft sunlit meadow shading
	NORMAL = normalize(mix(NORMAL, vec3(0.0, 1.0, 0.0), 0.55));
}

void fragment() {
	// Root-to-tip ambient occlusion + golden sunlit Andean ichu tip warmth
	vec3 base_lin = pow(clamp(v_col, vec3(0.04), vec3(1.0)), vec3(2.1));
	vec3 lush = vec3(base_lin.r * 0.94, base_lin.g * green_boost, base_lin.b * 0.78);
	vec3 tip_sun = lush * vec3(1.26, 1.20, 0.92);
	float root_ao = mix(0.32, 1.08, smoothstep(0.0, 0.85, v_tip));
	ALBEDO = mix(lush, tip_sun, v_tip * 0.55) * root_ao;
	ROUGHNESS = mix(0.92, 0.72, v_tip);
	SPECULAR = 0.14;
	METALLIC = 0.0;
	// Warm translucent backlight when Andean morning sun rakes across the grass!
	BACKLIGHT = vec3(0.32, 0.36, 0.14) * v_tip;
}
