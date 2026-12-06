extends Node3D

const V2_DIR := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar/vgm_rebuild/v2_optimized"
const V1_DIR := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar/vgm_rebuild"
const FORMA_ABOVE := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar/conditioned_glb/chavin_v3_above_ground_textured.glb"
const HORIZON_GLB := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar/forma_src/chavin_conchucos_horizon_ring.glb"

func zup(x: float, y: float, z: float) -> Vector3:
	return Vector3(x, z, -y)

var cam: Camera3D
var head_light: SpotLight3D
var yaw: float = 0.0
var pitch: float = 0.0
var speed: float = 6.0
var hud: Label

var node_veg: Node3D
var node_lanz_3cm: Node3D
var node_mono_8mm: Node3D
var node_bw_3cm: Node3D
var node_forma_l2: Node3D

var bookmarks := [
	{"name": "1: Sunken Circular Plaza", "pos": Vector3(55.5, 11.4, 18.5), "look": Vector3(34.0, 13.0, 18.5)},
	{"name": "2: Black & White Portal (3.5cm Real Scan)", "pos": Vector3(78.0, 10.8, 77.5), "look": Vector3(63.0, 12.6, 77.5)},
	{"name": "3: Plaza Mayor & El Castillo", "pos": Vector3(138.0, 8.5, 98.0), "look": Vector3(72.0, 11.0, 72.0)},
	{"name": "4: Lanzon Entrance Stairwell (13cm->3cm)", "pos": Vector3(13.70, 15.10, 4.75), "look": Vector3(18.8, 17.5, 5.0)},
	{"name": "5: Lanzon Narrowing Corridor (3cm)", "pos": Vector3(10.8, 14.95, 0.0), "look": Vector3(0.2, 14.55, 0.0)},
	{"name": "6: 4.53m Lanzon Monolith (8mm Real Scan)", "pos": Vector3(1.22, 14.35, -0.18), "look": Vector3(0.05, 14.65, 0.0)},
]

func _load_glb(path: String, mat: Material, offset: Vector3 = Vector3.ZERO) -> Node3D:
	var gltf := GLTFDocument.new()
	var state := GLTFState.new()
	var err := gltf.append_from_file(path, state)
	if err != OK:
		push_error("Failed loading GLB: %s (err=%d)" % [path, err])
		return null
	var root := gltf.generate_scene(state) as Node3D
	root.position = offset
	_apply_mat(root, mat)
	add_child(root)
	return root

func _apply_mat(n: Node, mat: Material) -> void:
	if n is MeshInstance3D:
		(n as MeshInstance3D).material_override = mat
	for c in n.get_children():
		_apply_mat(c, mat)

func _make_vcol_mat(rough: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.vertex_color_use_as_albedo = true
	m.vertex_color_is_srgb = false
	m.roughness = rough
	m.metallic = 0.0
	return m

func _make_parent_clip_mat(rough: float, child_boxes_zup: Array) -> ShaderMaterial:
	# Pixel-exact 3D nested child-volume cutout shader: 0.0 mm double-surface ghosting!
	var sh := Shader.new()
	sh.code = """shader_type spatial;
render_mode cull_back, depth_draw_opaque;
uniform int child_count = 0;
uniform vec3 child_min[8];
uniform vec3 child_max[8];
uniform float roughness_val = 0.90;
varying vec3 v_world_pos;
void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}
void fragment() {
	for (int i = 0; i < child_count; i++) {
		vec3 bmin = child_min[i];
		vec3 bmax = child_max[i];
		if (v_world_pos.x > bmin.x && v_world_pos.x < bmax.x &&
			v_world_pos.y > bmin.y && v_world_pos.y < bmax.y &&
			v_world_pos.z > bmin.z && v_world_pos.z < bmax.z) {
			discard;
		}
	}
	ALBEDO = COLOR.rgb;
	ROUGHNESS = roughness_val;
	METALLIC = 0.0;
}
"""
	var sm := ShaderMaterial.new()
	sm.shader = sh
	var mins := PackedVector3Array()
	var maxs := PackedVector3Array()
	for bx in child_boxes_zup:
		# Z-up [x0,x1,y0,y1,z0,z1] -> Godot Y-up (x: x0..x1, y: z0..z1, z: -y1..-y0)
		mins.append(Vector3(bx[0], bx[4], -bx[3]))
		maxs.append(Vector3(bx[1], bx[5], -bx[2]))
	sm.set_shader_parameter("child_count", mins.size())
	sm.set_shader_parameter("child_min", mins)
	sm.set_shader_parameter("child_max", maxs)
	sm.set_shader_parameter("roughness_val", rough)
	return sm

func _add_omni(pos_g: Vector3, col: Color, energy: float, rng: float) -> void:
	var l := OmniLight3D.new()
	l.position = pos_g
	l.light_color = col
	l.light_energy = energy
	l.omni_range = rng
	add_child(l)

func _ready() -> void:
	var env := Environment.new()
	var sky := Sky.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color(0.38, 0.56, 0.78)
	sky_mat.sky_horizon_color = Color(0.68, 0.78, 0.88)
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.55
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.light_color = Color(1.0, 0.98, 0.94)
	sun.light_energy = 2.6
	sun.shadow_enabled = true
	sun.look_at_from_position(Vector3(120, 90, -20), Vector3(50, 10, 50), Vector3.UP)
	add_child(sun)

	# Declarative child cutout boxes (Z-up) for pixel-exact seam transitions
	var parent_cutouts := [
		[-4.0, 16.8, -6.4, 5.8, 11.8, 17.4],     # 3 cm Lanzon Gallery
		[60.2, 71.8, -82.8, -72.2, 9.2, 16.0],   # 3.5 cm Black & White Portal
	]
	var parent_mat := _make_parent_clip_mat(0.90, parent_cutouts)

	_load_glb(V2_DIR + "/chavin_site_v2_bare_ruins.glb", parent_mat)
	node_veg = _load_glb(V2_DIR + "/chavin_site_v2_veg_shelters.glb", _make_vcol_mat(0.92))
	_load_glb(V1_DIR + "/chavin_plaza_ground_fill.glb", _make_vcol_mat(0.94))

	# Nested High-Resolution Child Volumes (distance-streamed visibility!)
	node_lanz_3cm = _load_glb(V2_DIR + "/chavin_lanzon_v2_003m.glb", _make_parent_clip_mat(0.86, [[-0.78, 0.88, -0.78, 0.78, 12.52, 17.16]]))
	node_mono_8mm = _load_glb(V1_DIR + "/chavin_lanzon_monolith_008mm.glb", _make_vcol_mat(0.78))
	node_bw_3cm = _load_glb(V2_DIR + "/chavin_bw_portal_v2_003m.glb", _make_vcol_mat(0.84))

	# Toggleable Layer 2 Falsifiable Forma Hypothesis Overlay (off by default, press H!)
	var hyp_mat := StandardMaterial3D.new()
	hyp_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	hyp_mat.albedo_color = Color(0.25, 0.85, 1.0, 0.28)
	hyp_mat.roughness = 0.7
	node_forma_l2 = _load_glb(FORMA_ABOVE, hyp_mat, Vector3(6.20, 0.0, 17.93))
	if node_forma_l2:
		node_forma_l2.visible = false

	var h_mat := StandardMaterial3D.new()
	h_mat.albedo_color = Color(0.36, 0.41, 0.37)
	h_mat.roughness = 0.96
	_load_glb(HORIZON_GLB, h_mat, Vector3(6.20, 0.0, 17.93))

	_add_omni(zup(0.72, -0.78, 14.90), Color(1.0, 0.95, 0.86), 1.4, 5.0)
	_add_omni(zup(3.8, 0.0, 15.05), Color(1.0, 0.82, 0.62), 1.2, 6.0)
	_add_omni(zup(8.2, 0.0, 15.10), Color(1.0, 0.82, 0.62), 1.2, 6.0)
	_add_omni(zup(13.65, 0.0, 15.10), Color(1.0, 0.84, 0.66), 1.3, 6.0)
	_add_omni(zup(13.70, -3.5, 15.15), Color(1.0, 0.86, 0.70), 1.4, 6.0)
	_add_omni(zup(16.5, -4.9, 16.50), Color(1.0, 0.95, 0.88), 1.8, 7.0)

	cam = Camera3D.new()
	cam.fov = 62.0
	cam.near = 0.05
	cam.far = 8000.0
	add_child(cam)

	head_light = SpotLight3D.new()
	head_light.light_color = Color(1.0, 0.94, 0.84)
	head_light.light_energy = 1.6
	head_light.spot_range = 16.0
	head_light.spot_angle = 42.0
	head_light.visible = false
	cam.add_child(head_light)

	var canvas := CanvasLayer.new()
	hud = Label.new()
	hud.position = Vector2(14, 12)
	hud.add_theme_color_override("font_color", Color(0.95, 0.97, 1.0))
	canvas.add_child(hud)
	add_child(canvas)

	_goto_bookmark(0)
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED

func _update_hud(bm_name: String = "") -> void:
	var v_st := "ON" if (node_veg and node_veg.visible) else "OFF"
	var h_st := "ON" if (node_forma_l2 and node_forma_l2.visible) else "OFF"
	hud.text = "Chavin Real-LiDAR v2 | %s | V=Veg/Shelters(%s) | H=Forma-L2-Hyp(%s) | F=Lamp | 1-6 Vistas" % [bm_name, v_st, h_st]

func _goto_bookmark(idx: int) -> void:
	var bm = bookmarks[clampi(idx, 0, bookmarks.size() - 1)]
	cam.position = bm["pos"]
	cam.look_at(bm["look"], Vector3.UP)
	var e := cam.rotation
	pitch = e.x
	yaw = e.y
	_update_hud(bm["name"])

func _input(ev: InputEvent) -> void:
	if ev is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		yaw -= ev.relative.x * 0.0022
		pitch = clampf(pitch - ev.relative.y * 0.0022, -1.48, 1.48)
		cam.rotation = Vector3(pitch, yaw, 0.0)
	elif ev is InputEventKey and ev.pressed:
		match ev.keycode:
			KEY_ESCAPE:
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if Input.mouse_mode == Input.MOUSE_MODE_CAPTURED else Input.MOUSE_MODE_CAPTURED
			KEY_F:
				head_light.visible = not head_light.visible
			KEY_V:
				if node_veg: node_veg.visible = not node_veg.visible
				_update_hud("Toggled Veg/Shelters")
			KEY_H:
				if node_forma_l2: node_forma_l2.visible = not node_forma_l2.visible
				_update_hud("Toggled Layer-2 Forma Hypothesis")
			KEY_1: _goto_bookmark(0)
			KEY_2: _goto_bookmark(1)
			KEY_3: _goto_bookmark(2)
			KEY_4: _goto_bookmark(3)
			KEY_5: _goto_bookmark(4)
			KEY_6: _goto_bookmark(5)

func _process(delta: float) -> void:
	var spd := speed * (3.5 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
	var dir := Vector3.ZERO
	if Input.is_key_pressed(KEY_W): dir -= cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_S): dir += cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_A): dir -= cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_D): dir += cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_E): dir += Vector3.UP
	if Input.is_key_pressed(KEY_Q): dir -= Vector3.UP
	if dir.length_squared() > 0.0001:
		cam.position += dir.normalized() * spd * delta

	# Distance-gated nested child visibility (avoids drawing 8mm monolith from Plaza Mayor!)
	if node_mono_8mm:
		node_mono_8mm.visible = cam.position.distance_to(zup(0.0, 0.0, 14.5)) < 18.0
	if node_lanz_3cm:
		node_lanz_3cm.visible = cam.position.distance_to(zup(10.0, -2.0, 15.0)) < 42.0
