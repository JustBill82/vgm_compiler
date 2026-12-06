class_name CyclopeanWorld
extends Node3D
## Vast Empty Desolate Plain (2,400m x 2,400m) hosting the 156m (512-Foot!) Ultra-Cyclopean
## Construct built from Jev-1.14.0-mined HP Lovecraft passages + Gödelian/Escher Impossible Geometry.

var player: WalkerPlayer
var godel_core: Node3D
var _godel_base_y: float = 46.0
var _anchors_doc: Dictionary = {}
var _hud_layer: CanvasLayer
var _hud_title: Label
var _hud_quote: Label
var _hud_stats: Label
var _time: float = 0.0
var VISTAS: Array[Dictionary] = []

# Fallback vistas if `res://assets/anchors.json` is absent
const DEFAULT_VISTAS: Array[Dictionary] = [
	{
		"slug": "01_desolate_horizon",
		"name": "I. THE DESOLATE HORIZON (240m Approach — True 512ft Scale)",
		"pos": Vector3(24.0, 0.5, 245.0),
		"yaw": 5.5, "pitch": 11.0, "fly": false,
		"cite": "The Shadow Out of Time (ch02:57) — \"paved roads fully two hundred feet wide... few were less than five hundred feet high\"",
	},
]


func _arr_to_vec3(arr: Array, fallback: Vector3) -> Vector3:
	if arr.size() >= 3:
		return Vector3(float(arr[0]), float(arr[1]), float(arr[2]))
	return fallback


func _anchor_pos(anchor_name: String, fallback: Vector3) -> Vector3:
	var anchors_map: Dictionary = _anchors_doc.get("anchors", {})
	if anchors_map.has(anchor_name) and anchors_map[anchor_name] is Dictionary:
		var rec: Dictionary = anchors_map[anchor_name] as Dictionary
		var p_arr: Variant = rec.get("pos_godot", [])
		if p_arr is Array:
			return _arr_to_vec3(p_arr as Array, fallback)
	return fallback


func _module_offset(mod_name: String, fallback: Vector3) -> Vector3:
	var mods_map: Dictionary = _anchors_doc.get("modules", {})
	if mods_map.has(mod_name) and mods_map[mod_name] is Dictionary:
		var rec: Dictionary = mods_map[mod_name] as Dictionary
		var p_arr: Variant = rec.get("offset_godot", [])
		if p_arr is Array:
			return _arr_to_vec3(p_arr as Array, fallback)
	return fallback


func _load_vistas_from_anchors() -> void:
	VISTAS.clear()
	_anchors_doc.clear()
	var abs_p: String = ProjectSettings.globalize_path("res://assets/anchors.json")
	if FileAccess.file_exists(abs_p):
		var raw: String = FileAccess.get_file_as_string(abs_p)
		var parsed: Variant = JSON.parse_string(raw)
		if parsed is Dictionary:
			_anchors_doc = parsed as Dictionary
			if _anchors_doc.has("vistas"):
				var vlist: Array = _anchors_doc["vistas"]
				for item: Variant in vlist:
					if item is Dictionary:
						var d: Dictionary = item as Dictionary
						var g: Dictionary = d.get("godot", {})
						var p_arr: Array = g.get("pos", [0.0, 0.5, 240.0])
						VISTAS.append({
							"slug": str(d.get("slug", "vista_%02d" % (VISTAS.size() + 1))),
							"name": str(d.get("name", d.get("slug", "Vista"))),
							"pos": _arr_to_vec3(p_arr, Vector3(0.0, 0.5, 240.0)),
							"yaw": float(g.get("yaw", 0.0)),
							"pitch": float(g.get("pitch", 0.0)),
							"fly": bool(g.get("fly", false)),
							"cite": str(d.get("cite", "")),
						})
	if VISTAS.is_empty():
		VISTAS.assign(DEFAULT_VISTAS)


func _ready() -> void:
	_load_vistas_from_anchors()
	_build_environment_and_empty_plain()
	_load_ultra_cyclopean_construct()

	player = WalkerPlayer.new()
	player.name = "WalkerPlayer"
	add_child(player)
	var v0: Dictionary = VISTAS[0]
	player.set_vista(v0["pos"] as Vector3, float(v0["yaw"]), float(v0["pitch"]), bool(v0["fly"]))

	_build_hud()


func _load_tex(res_path: String) -> Texture2D:
	if ResourceLoader.exists(res_path):
		var t: Variant = load(res_path)
		if t is Texture2D:
			return t as Texture2D
	var abs_p: String = ProjectSettings.globalize_path(res_path)
	if FileAccess.file_exists(abs_p):
		var im := Image.new()
		if im.load(abs_p) == OK:
			return ImageTexture.create_from_image(im)
	return null


func _build_environment_and_empty_plain() -> void:
	# Brooding polar/R'lyeh fog sky emphasizing Titanic 512-foot silhouette against empty horizon!
	var env := Environment.new()
	var sky := Sky.new()
	var smat := ProceduralSkyMaterial.new()
	smat.sky_top_color = Color(0.05, 0.08, 0.11)
	smat.sky_horizon_color = Color(0.18, 0.27, 0.28)
	smat.ground_bottom_color = Color(0.04, 0.06, 0.07)
	smat.ground_horizon_color = Color(0.14, 0.20, 0.21)
	smat.sun_angle_max = 16.0
	sky.sky_material = smat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.24, 0.34, 0.36)
	env.ambient_light_energy = 0.72
	env.fog_enabled = true
	env.fog_mode = Environment.FOG_MODE_EXPONENTIAL
	env.fog_light_color = Color(0.14, 0.22, 0.24)
	env.fog_density = 0.0020 # Tuned for 150-350m monumental atmospheric depth!
	env.fog_sky_affect = 0.42
	env.tonemap_mode = Environment.TONE_MAPPER_ACES

	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	# Low pale polar sun raking diagonally across the 512-foot fluted cones & bevels!
	var sun := DirectionalLight3D.new()
	sun.light_color = Color(0.84, 0.92, 0.88)
	sun.light_energy = 1.70
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_blend_splits = true
	sun.directional_shadow_max_distance = 420.0
	sun.rotation_degrees = Vector3(-24.0, -38.0, 0.0)
	add_child(sun)

	# Faint cool opposite rim fill so night-black cyclopean shadow planes never crush to flat black
	var fill := DirectionalLight3D.new()
	fill.light_color = Color(0.32, 0.56, 0.58)
	fill.light_energy = 0.50
	fill.shadow_enabled = false
	fill.rotation_degrees = Vector3(-35.0, 142.0, 0.0)
	add_child(fill)

	# Very Large Empty Desolate Basalt/Polar Expanse (2,400m x 2,400m!)
	var ground := MeshInstance3D.new()
	ground.name = "DesolateExpanse"
	var pm := PlaneMesh.new()
	pm.size = Vector2(2400.0, 2400.0)
	pm.subdivide_width = 8
	pm.subdivide_depth = 8
	ground.mesh = pm
	var gmat := StandardMaterial3D.new()
	gmat.albedo_texture = _load_tex("res://assets/textures/desolate_plain.png")
	gmat.albedo_color = Color(0.68, 0.78, 0.80)
	gmat.uv1_scale = Vector3(220.0, 220.0, 1.0)
	gmat.roughness = 0.95
	ground.material_override = gmat
	add_child(ground)

	var sb := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var bs := BoxShape3D.new()
	bs.size = Vector3(2400.0, 2.0, 2400.0)
	cs.shape = bs
	cs.position = Vector3(0.0, -1.0, 0.0)
	sb.add_child(cs)
	add_child(sb)


func _load_glb(res_path: String, with_trimesh_col: bool) -> Node3D:
	var node: Node3D = null
	if ResourceLoader.exists(res_path):
		var packed: Variant = load(res_path)
		if packed is PackedScene:
			var inst: Node = (packed as PackedScene).instantiate()
			if inst is Node3D:
				node = inst as Node3D
	if node == null:
		var abs_p: String = ProjectSettings.globalize_path(res_path)
		if FileAccess.file_exists(abs_p):
			var doc := GLTFDocument.new()
			var state := GLTFState.new()
			if doc.append_from_file(abs_p, state) == OK:
				var gen: Node = doc.generate_scene(state)
				if gen is Node3D:
					node = gen as Node3D
	if node == null:
		return Node3D.new()
	_configure_meshes(node, with_trimesh_col)
	return node


func _configure_meshes(node: Node, with_col: bool) -> void:
	if node is MeshInstance3D:
		var mi: MeshInstance3D = node as MeshInstance3D
		var mesh: Mesh = mi.mesh
		if mesh != null:
			for s_i: int in range(mesh.get_surface_count()):
				var mat: Material = mesh.surface_get_material(s_i)
				if mat is StandardMaterial3D:
					var sm: StandardMaterial3D = (mat as StandardMaterial3D).duplicate() as StandardMaterial3D
					sm.vertex_color_use_as_albedo = true
					sm.vertex_color_is_srgb = false
					sm.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
					mi.set_surface_override_material(s_i, sm)
			if with_col:
				mi.create_trimesh_collision()
	for ch in node.get_children():
		_configure_meshes(ch, with_col)


func _load_ultra_cyclopean_construct() -> void:
	var construct := Node3D.new()
	construct.name = "UltraCyclopeanConstruct"
	add_child(construct)

	for mod_name: String in [
		"cyclopean_causeway",
		"star_rampart_citadel",
		"elder_conical_spires",
		"escher_godel_bridges",
		"rlyeh_cylinder_sanctum",
	]:
		var m_node: Node3D = _load_glb("res://assets/models/%s.glb" % mod_name, true)
		m_node.name = mod_name
		construct.add_child(m_node)

	# Suspended Inverted Gödelian Strange-Loop Citadel positioned from `anchors.json` module offset!
	godel_core = _load_glb("res://assets/models/godelian_strange_loop_core.glb", false)
	godel_core.name = "GodelianStrangeLoopCore"
	var core_offset: Vector3 = _module_offset("godelian_strange_loop_core", Vector3(0.0, 46.0, 0.0))
	godel_core.position = core_offset
	_godel_base_y = core_offset.y
	construct.add_child(godel_core)

	# Interior & portal accent lights anchored directly to `anchors.json` coordinates
	var abyss_light := OmniLight3D.new()
	abyss_light.light_color = Color(0.24, 0.96, 0.78)
	abyss_light.light_energy = 9.0
	abyss_light.omni_range = 75.0
	abyss_light.omni_attenuation = 1.15
	abyss_light.position = _anchor_pos("abyss_glow", Vector3(0.0, 26.0, 0.0))
	construct.add_child(abyss_light)

	var core_light := OmniLight3D.new()
	core_light.light_color = Color(0.42, 1.0, 0.84)
	core_light.light_energy = 7.5
	core_light.omni_range = 65.0
	core_light.omni_attenuation = 1.1
	core_light.position = _anchor_pos("godel_core", core_offset) + Vector3(0.0, 2.0, 0.0)
	construct.add_child(core_light)

	# Subtle warm gold portal accent illuminating the 24m skewed R'lyeh threshold
	var portal_light := OmniLight3D.new()
	portal_light.light_color = Color(0.86, 0.74, 0.36)
	portal_light.light_energy = 5.5
	portal_light.omni_range = 42.0
	portal_light.position = _anchor_pos("rlyeh_portal", Vector3(0.0, 26.0, 28.0)) + Vector3(0.0, 2.0, 4.0)
	construct.add_child(portal_light)


func _build_hud() -> void:
	_hud_layer = CanvasLayer.new()
	add_child(_hud_layer)

	var panel := PanelContainer.new()
	panel.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	panel.offset_left = 18.0
	panel.offset_right = 680.0
	panel.offset_top = -112.0
	panel.offset_bottom = -16.0
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.05, 0.08, 0.09, 0.76)
	sb.border_color = Color(0.28, 0.56, 0.50, 0.80)
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(6)
	sb.set_content_margin_all(10)
	panel.add_theme_stylebox_override("panel", sb)
	_hud_layer.add_child(panel)

	var vb := VBoxContainer.new()
	vb.custom_minimum_size = Vector2(640, 0)
	panel.add_child(vb)

	_hud_title = Label.new()
	_hud_title.add_theme_font_size_override("font_size", 16)
	_hud_title.add_theme_color_override("font_color", Color(0.62, 0.96, 0.84))
	vb.add_child(_hud_title)

	_hud_quote = Label.new()
	_hud_quote.autowrap_mode = TextServer.AUTOWRAP_WORD
	_hud_quote.add_theme_font_size_override("font_size", 13)
	_hud_quote.add_theme_color_override("font_color", Color(0.88, 0.91, 0.89))
	vb.add_child(_hud_quote)

	_hud_stats = Label.new()
	_hud_stats.add_theme_font_size_override("font_size", 12)
	_hud_stats.add_theme_color_override("font_color", Color(0.62, 0.72, 0.72))
	vb.add_child(_hud_stats)

	_apply_vista_hud(0)


func _apply_vista_hud(idx: int) -> void:
	var v: Dictionary = VISTAS[clampi(idx, 0, VISTAS.size() - 1)]
	if _hud_title != null:
		_hud_title.text = str(v["name"])
	if _hud_quote != null:
		_hud_quote.text = str(v["cite"])


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and (event as InputEventKey).pressed and not (event as InputEventKey).echo:
		var kc: Key = (event as InputEventKey).physical_keycode
		if kc == KEY_H and _hud_layer != null:
			_hud_layer.visible = not _hud_layer.visible
		elif kc >= KEY_1 and kc <= KEY_9:
			var idx: int = int(kc - KEY_1)
			if idx >= 0 and idx < VISTAS.size():
				var v: Dictionary = VISTAS[idx]
				player.set_vista(v["pos"] as Vector3, float(v["yaw"]), float(v["pitch"]), bool(v["fly"]))
				_apply_vista_hud(idx)


func _process(delta: float) -> void:
	_time += delta
	if godel_core != null:
		# Slow uncanny Gödelian counter-rotation & subtle breathing float inside the 156m hollow chasm!
		godel_core.rotation.y = _time * 0.18
		godel_core.position.y = _godel_base_y + sin(_time * 0.55) * 2.2
	if player != null and _hud_stats != null:
		var p: Vector3 = player.global_position
		var dist: float = Vector2(p.x, p.z).length()
		var mode_s: String = "ESCHER FLY" if player.fly_mode else "WALK (1.75m)"
		_hud_stats.text = "Pos (%.0f, %.0f, %.0f) | Dist %.0fm | Alt %.1fm | %s | [WASD] Move [Shift] Sprint [F] Fly [1-6] Vistas [H] HUD" % [p.x, p.y, p.z, dist, p.y, mode_s]
