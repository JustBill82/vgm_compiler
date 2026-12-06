extends Node3D

# Chavín de Huántar — Stage 4 Explorable Godot 4 Walksim & Kolar (2012) Archaeoacoustic Lab
# Hot-loads locked V3 conditioned GLBs + 35 km Conchucos horizon ring + live `lidar_research_notes.json`!

const SUB_ROOT := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar"
const MANIFEST_PATH := SUB_ROOT + "/blueprints/chavin_locked_master_manifest.json"
const NOTES_PATH := SUB_ROOT + "/annotations/lidar_research_notes.json"

# Locked WGS84 True North / True East unit vectors in canonical (X, Y)
const TN_XY := Vector2(-0.18550, 0.98264)
const TE_XY := Vector2(0.98264, 0.18550)

var player_body: CharacterBody3D
var cam: Camera3D
var yaw: float = 0.0
var pitch: float = 0.0
var fly_mode: bool = true
var cutaway_mode: bool = false
var show_notes: bool = true
var mouse_captured: bool = false

var node_above: Node3D
var node_sub: Node3D
var node_cutaway: Node3D
var node_horizon: Node3D
var notes_root: Node3D

var sun_light: DirectionalLight3D
var world_env: WorldEnvironment
var env_res: Environment
var sky_mat: ProceduralSkyMaterial
var duct_beam_light: SpotLight3D

var hud_label: Label
var note_panel_label: Label
var research_notes: Array = []

# 900 BCE Real-Horizon Solar & Lunar Lighting Presets (locked to WGS84 True North + 35 km COP30 crest!)
var light_idx: int = 0
const LIGHT_PRESETS := [
	{"name": "Andean Mid-Morning (Solar Zenith Az 97.0, Alt 34.0 deg)", "az": 97.0, "alt": 34.0, "color": Color(1.0, 0.94, 0.85), "energy": 1.65, "sky_top": Color(0.28, 0.48, 0.76), "sky_hor": Color(0.70, 0.79, 0.88), "amb": 0.42, "duct": 0.0},
	{"name": "900 BCE Solar Zenith Dawn (Az 97.0, Clearing 19.4 deg Crest)", "az": 97.0, "alt": 20.8, "color": Color(1.0, 0.76, 0.48), "energy": 1.90, "sky_top": Color(0.32, 0.36, 0.56), "sky_hor": Color(0.86, 0.62, 0.44), "amb": 0.28, "duct": 0.0},
	{"name": "900 BCE S. Minor Lunar Standstill (Az 106.5 -> +1.3 deg Plaza Mayor)", "az": 106.5, "alt": 21.6, "color": Color(0.66, 0.80, 1.0), "energy": 0.52, "sky_top": Color(0.03, 0.06, 0.14), "sky_hor": Color(0.08, 0.14, 0.24), "amb": 0.12, "duct": 0.0},
	{"name": "900 BCE December Solstice Dawn (Az 112.0, Clearing 21.1 deg Crest)", "az": 112.0, "alt": 22.5, "color": Color(1.0, 0.74, 0.42), "energy": 1.85, "sky_top": Color(0.30, 0.34, 0.50), "sky_hor": Color(0.84, 0.58, 0.40), "amb": 0.25, "duct": 0.0},
	{"name": "Ritual Oracle Night + 0 deg Grazing Duct Beam on Lanzon", "az": 100.7, "alt": -12.0, "color": Color(0.20, 0.26, 0.42), "energy": 0.05, "sky_top": Color(0.01, 0.02, 0.05), "sky_hor": Color(0.02, 0.03, 0.06), "amb": 0.04, "duct": 8.5},
]

# Archaeological Waypoints in canonical Forma (X, Y, Z) -> auto-mapped to Godot (X, Z, -Y)
const WAYPOINTS := [
	{"name": "1. Aerial Monumental Center", "pos": Vector3(172.0, -118.0, 56.0), "tgt": Vector3(52.0, -45.0, 12.0), "fly": true},
	{"name": "2. Plaza Mayor Sunken Court (1.06 deg Grade)", "pos": Vector3(170.0, -60.0, -0.3), "tgt": Vector3(60.6, -60.4, 11.0), "fly": false},
	{"name": "3. Black & White Portal (Press [E] near porch to enter!)", "pos": Vector3(76.0, -61.2, 8.75), "tgt": Vector3(60.6, -60.4, 11.2), "fly": false},
	{"name": "4. Circular Plaza & Orthostats (Stairs -> Lanzon [E])", "pos": Vector3(51.5, -2.2, 9.70), "tgt": Vector3(22.0, 0.0, 14.5), "fly": false},
	{"name": "5. UNDERGROUND: Lanzon Narrowing Corridor (177-191 Hz)", "pos": Vector3(9.0, 0.0, 14.85), "tgt": Vector3(0.75, 0.0, 14.85), "fly": true},
	{"name": "6. UNDERGROUND: Inner Lanzon Sanctum (4.53 m Stela)", "pos": Vector3(2.35, -0.14, 14.15), "tgt": Vector3(0.55, 0.0, 14.75), "fly": true},
	{"name": "7. UNDERGROUND: Doble Mensula Double-Corbel Gallery", "pos": Vector3(38.0, -54.0, 14.95), "tgt": Vector3(22.0, -54.0, 14.95), "fly": true},
	{"name": "8. UNDERGROUND: Laberintos Multi-Level Labyrinth", "pos": Vector3(13.7, -14.5, 13.85), "tgt": Vector3(13.7, -30.0, 13.85), "fly": true},
	{"name": "9. UNDERGROUND: Columnas-Vigas 4-Pillar Gallery", "pos": Vector3(50.2, -58.0, 20.00), "tgt": Vector3(42.5, -58.0, 20.00), "fly": true},
	{"name": "0. UNDERGROUND: Ofrendas Gallery (Press [G] for Caracolas/Rocas)", "pos": Vector3(47.0, 14.6, 9.85), "tgt": Vector3(36.0, 14.6, 9.85), "fly": true},
]

const EXTRA_GALLERIES := [
	{"name": "UNDERGROUND: Caracolas Gallery (H-Form Pututu Repository)", "pos": Vector3(47.0, -16.2, 9.35), "tgt": Vector3(36.0, -16.2, 9.35), "fly": true},
	{"name": "UNDERGROUND: Rocas Flowing Subterranean Drainage Canal", "pos": Vector3(68.0, -14.0, 3.65), "tgt": Vector3(32.0, -14.0, 5.20), "fly": true},
	{"name": "UNDERGROUND: Upper Portada Gallery (Reused Snake Block)", "pos": Vector3(56.0, -57.35, 17.35), "tgt": Vector3(50.6, -57.35, 17.35), "fly": true},
]
var extra_gal_idx: int = 0
var is_underground: bool = false

# Live Kolar et al. (2012) Procedural Pututu Shell-Horn Synthesizer
var pututu_player: AudioStreamPlayer
var pututu_pb: AudioStreamGeneratorPlayback
var pututu_active_t: float = -1.0
var pututu_phase: float = 0.0
var pututu_zone_mode: String = "valley"
const SAMPLE_RATE := 22050.0


static func bl2gd(v: Vector3) -> Vector3:
	return Vector3(v.x, v.z, -v.y)


static func gd2bl(v: Vector3) -> Vector3:
	return Vector3(v.x, -v.z, v.y)


func _ready() -> void:
	_setup_environment()
	_load_locked_assets()
	_setup_subterranean_lights()
	_setup_player()
	_setup_audio()
	_setup_hud()
	_reload_research_notes()
	_apply_light_preset(0)
	_teleport_to_waypoint(2)  # Start facing the Black & White Portal!
	print("[ChavinWalksim] Ready! Assets, Conchucos 35km horizon, Pututu synth & LiDAR notes loaded.")


func _setup_environment() -> void:
	sky_mat = ProceduralSkyMaterial.new()
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env_res = Environment.new()
	env_res.background_mode = Environment.BG_SKY
	env_res.sky = sky
	env_res.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env_res.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env_res.fog_enabled = true
	env_res.fog_density = 0.00018
	world_env = WorldEnvironment.new()
	world_env.environment = env_res
	add_child(world_env)

	sun_light = DirectionalLight3D.new()
	sun_light.shadow_enabled = true
	sun_light.directional_shadow_max_distance = 3200.0
	add_child(sun_light)


func _load_glb_runtime(abs_path: String, node_name: String) -> Node3D:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(abs_path, state)
	if err != OK:
		push_warning("Could not load GLB: %s (err=%d)" % [abs_path, err])
		return Node3D.new()
	var root := doc.generate_scene(state) as Node3D
	root.name = node_name
	return root


func _build_aabb_colliders(col_json_path: String, parent: Node3D) -> void:
	if not FileAccess.file_exists(col_json_path):
		return
	var data = JSON.parse_string(FileAccess.get_file_as_string(col_json_path))
	if typeof(data) != TYPE_DICTIONARY or not data.has("boxes"):
		return
	var body := StaticBody3D.new()
	body.name = "AABB_Colliders"
	parent.add_child(body)
	for b in data["boxes"]:
		var c: Array = b["center"]
		var s: Array = b["size"]
		var cs := CollisionShape3D.new()
		var box := BoxShape3D.new()
		# Forma (X, Y, Z) -> Godot (X, Z, Y) extents
		box.size = Vector3(float(s[0]), float(s[2]), float(s[1]))
		cs.shape = box
		cs.position = bl2gd(Vector3(float(c[0]), float(c[1]), float(c[2])))
		body.add_child(cs)


func _load_locked_assets() -> void:
	var man_txt := FileAccess.get_file_as_string(MANIFEST_PATH)
	var man = JSON.parse_string(man_txt)
	var assets: Dictionary = man["assets"]

	node_above = _load_glb_runtime(assets["above_ground_glb"], "ChavinAboveGround")
	add_child(node_above)
	_build_aabb_colliders(assets["above_ground_col_json"], node_above)

	node_sub = _load_glb_runtime(assets["subterranean_glb"], "ChavinSubterranean")
	add_child(node_sub)
	_build_aabb_colliders(assets["subterranean_col_json"], node_sub)

	node_cutaway = _load_glb_runtime(assets["cutaway_glb"], "ChavinCutaway")
	node_cutaway.visible = false
	add_child(node_cutaway)

	node_horizon = _load_glb_runtime(assets["conchucos_horizon_ring_glb"], "Conchucos35kmHorizon")
	add_child(node_horizon)


func _setup_subterranean_lights() -> void:
	# Warm resin-torch inverse-square lights across ALL subterranean galleries (Lanzon, Doble Mensula, Laberintos, Columnas-Vigas, Ofrendas, Caracolas, Rocas!)
	var torches := [
		# Lanzon Sanctum & Narrowing Corridor
		[Vector3(1.45, -0.40, 14.25), 1.4, 5.5],
		[Vector3(1.45, 0.40, 14.25), 1.1, 5.5],
		[Vector3(6.50, 0.0, 15.10), 1.3, 6.5],
		[Vector3(12.20, 0.0, 15.15), 1.2, 6.5],
		[Vector3(13.60, -2.5, 15.25), 1.1, 6.0],
		[Vector3(13.60, 2.5, 15.25), 1.1, 6.0],
		# Laberintos Gallery
		[Vector3(13.7, -16.0, 14.4), 1.4, 8.0],
		[Vector3(13.7, -25.0, 14.4), 1.4, 8.0],
		[Vector3(20.0, -24.0, 14.4), 1.3, 8.0],
		# Doble Mensula Gallery
		[Vector3(26.0, -54.0, 15.6), 1.6, 9.0],
		[Vector3(36.0, -54.0, 15.6), 1.6, 9.0],
		[Vector3(30.0, -58.0, 15.6), 1.4, 8.0],
		# Columnas-Vigas 4-Pillar Gallery
		[Vector3(45.0, -58.0, 20.8), 2.0, 11.0],
		[Vector3(41.0, -58.0, 20.8), 1.6, 9.0],
		# Upper Portada Gallery
		[Vector3(54.0, -57.35, 17.9), 1.4, 7.0],
		# Ofrendas & Caracolas Galleries
		[Vector3(40.0, 14.6, 10.3), 1.5, 9.0],
		[Vector3(49.0, 14.6, 10.3), 1.5, 9.0],
		[Vector3(40.0, -16.2, 9.8), 1.5, 9.0],
		[Vector3(49.0, -16.2, 9.8), 1.5, 9.0],
		# Rocas Flowing Drainage Canal
		[Vector3(45.0, -14.0, 4.9), 1.6, 10.0],
		[Vector3(72.0, -14.0, 3.8), 1.6, 10.0],
	]
	for t in torches:
		var pl := OmniLight3D.new()
		pl.position = bl2gd(t[0])
		pl.light_color = Color(1.0, 0.62, 0.24)
		pl.light_energy = t[1]
		pl.omni_range = t[2]
		add_child(pl)

	# Glowing subtle torch-brazier entry markers at the 2 exterior underground portals (Staircase top & B&W Portal porch!)
	for ep in [Vector3(19.2, -4.75, 15.3), Vector3(57.8, -60.4, 11.5)]:
		var pl := OmniLight3D.new()
		pl.position = bl2gd(ep)
		pl.light_color = Color(1.0, 0.72, 0.30)
		pl.light_energy = 1.8
		pl.omni_range = 6.5
		add_child(pl)

	# 0 deg Mirror-Relayed Grazing Duct Spotlight onto the 4.53 m Lanzón's carved east prow!
	duct_beam_light = SpotLight3D.new()
	duct_beam_light.position = bl2gd(Vector3(1.55, -0.32, 15.00))
	duct_beam_light.light_color = Color(1.0, 0.92, 0.76)
	duct_beam_light.spot_range = 4.2
	duct_beam_light.spot_angle = 24.0
	add_child(duct_beam_light)
	duct_beam_light.look_at(bl2gd(Vector3(0.55, 0.0, 14.88)), Vector3.UP)


func _setup_player() -> void:
	player_body = CharacterBody3D.new()
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.28
	cap.height = 1.60
	col.shape = cap
	player_body.add_child(col)
	add_child(player_body)

	cam = Camera3D.new()
	cam.fov = 62.0
	cam.near = 0.08
	cam.far = 8000.0
	cam.position = Vector3(0.0, 0.65, 0.0)
	player_body.add_child(cam)


func _setup_audio() -> void:
	pututu_player = AudioStreamPlayer.new()
	var gen := AudioStreamGenerator.new()
	gen.mix_rate = SAMPLE_RATE
	gen.buffer_length = 0.35
	pututu_player.stream = gen
	add_child(pututu_player)


func _setup_hud() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)

	var bg := ColorRect.new()
	bg.color = Color(0.06, 0.08, 0.11, 0.78)
	bg.position = Vector2(12, 12)
	bg.size = Vector2(680, 148)
	layer.add_child(bg)

	hud_label = Label.new()
	hud_label.position = Vector2(22, 18)
	hud_label.add_theme_font_size_override("font_size", 13)
	layer.add_child(hud_label)

	var nbg := ColorRect.new()
	nbg.color = Color(0.06, 0.08, 0.11, 0.80)
	nbg.position = Vector2(12, 168)
	nbg.size = Vector2(680, 118)
	layer.add_child(nbg)

	note_panel_label = Label.new()
	note_panel_label.position = Vector2(22, 174)
	note_panel_label.size = Vector2(660, 106)
	note_panel_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	note_panel_label.add_theme_font_size_override("font_size", 12)
	layer.add_child(note_panel_label)


func _reload_research_notes() -> void:
	if notes_root != null:
		notes_root.queue_free()
	notes_root = Node3D.new()
	notes_root.name = "LiDAR_Research_Notes"
	add_child(notes_root)
	research_notes.clear()
	if not FileAccess.file_exists(NOTES_PATH):
		return
	var doc = JSON.parse_string(FileAccess.get_file_as_string(NOTES_PATH))
	if typeof(doc) != TYPE_DICTIONARY or not doc.has("notes"):
		return
	research_notes = doc["notes"]
	for n in research_notes:
		var p: Array = n["pos_canonical"]
		var pin := MeshInstance3D.new()
		var sph := SphereMesh.new()
		sph.radius = 0.45
		pin.mesh = sph
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.30, 0.95, 1.0) if n.get("source") == "custom_iteration" else Color(1.0, 0.82, 0.28)
		mat.emission_enabled = true
		mat.emission = mat.albedo_color
		mat.emission_energy_multiplier = 1.6
		pin.material_override = mat
		pin.position = bl2gd(Vector3(float(p[0]), float(p[1]), float(p[2]) + 1.2))
		notes_root.add_child(pin)
	notes_root.visible = show_notes


func _apply_light_preset(idx: int) -> void:
	light_idx = idx % LIGHT_PRESETS.size()
	var pr: Dictionary = LIGHT_PRESETS[light_idx]
	var az_r := deg_to_rad(float(pr["az"]))
	var alt_r := deg_to_rad(float(pr["alt"]))
	# Direction FROM scene TOWARD sun/moon in canonical (X, Y, Z) using locked WGS84 True North!
	var hx := cos(az_r) * TN_XY.x + sin(az_r) * TE_XY.x
	var hy := cos(az_r) * TN_XY.y + sin(az_r) * TE_XY.y
	var dir_to_sun_bl := Vector3(cos(alt_r) * hx, cos(alt_r) * hy, sin(alt_r)).normalized()
	var sun_pos_gd := bl2gd(Vector3(44.12, 0.0, 7.95) + dir_to_sun_bl * 1000.0)
	sun_light.position = sun_pos_gd
	sun_light.look_at(bl2gd(Vector3(44.12, 0.0, 7.95)), Vector3.UP)
	sun_light.light_color = pr["color"]
	sun_light.light_energy = float(pr["energy"])
	sky_mat.sky_top_color = pr["sky_top"]
	sky_mat.sky_horizon_color = pr["sky_hor"]
	env_res.ambient_light_energy = float(pr["amb"])
	duct_beam_light.light_energy = float(pr["duct"])


func _teleport_to_dict(wp: Dictionary, underground: bool) -> void:
	is_underground = underground
	fly_mode = bool(wp["fly"])
	player_body.position = bl2gd(wp["pos"])
	var tgt_gd := bl2gd(wp["tgt"])
	var d := (tgt_gd - (player_body.position + cam.position)).normalized()
	yaw = atan2(-d.x, -d.z)
	pitch = asin(clampf(d.y, -0.95, 0.95))


func _teleport_to_waypoint(idx: int) -> void:
	var ci := clampi(idx, 0, WAYPOINTS.size() - 1)
	_teleport_to_dict(WAYPOINTS[ci], ci >= 4)


func _toggle_underground_entry() -> void:
	var p_bl := gd2bl(player_body.position)
	if is_underground:
		# Exit back out to nearest sunlit plaza (B&W Portal if inside Bldg A, else Circular Plaza!)
		if p_bl.y < -30.0:
			_teleport_to_waypoint(2)
		else:
			_teleport_to_waypoint(3)
	else:
		# Enter nearest subterranean gallery (Doble Mensula if near B&W Portal/Bldg A, else Lanzon Corridor!)
		if p_bl.y < -32.0:
			_teleport_to_waypoint(6)
		else:
			_teleport_to_waypoint(4)


func _trigger_pututu_horn() -> void:
	var p_bl := gd2bl(player_body.position)
	if p_bl.x >= -3.5 and p_bl.x <= 15.0 and abs(p_bl.y) <= 5.5 and p_bl.z >= 12.0 and p_bl.z <= 17.5:
		pututu_zone_mode = "lanzon_corridor_185hz"
	elif p_bl.x >= 18.0 and p_bl.x <= 56.0 and abs(p_bl.y) <= 13.0:
		pututu_zone_mode = "circular_plaza_3ch_duct"
	else:
		pututu_zone_mode = "valley_shallapa_6s_echo"
	pututu_active_t = 0.0
	pututu_phase = 0.0
	if not pututu_player.playing:
		pututu_player.play()
		pututu_pb = pututu_player.get_stream_playback() as AudioStreamGeneratorPlayback


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		mouse_captured = not mouse_captured
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED if mouse_captured else Input.MOUSE_MODE_VISIBLE
	elif event is InputEventMouseMotion and mouse_captured:
		yaw -= event.relative.x * 0.0025
		pitch = clampf(pitch - event.relative.y * 0.0025, -1.45, 1.45)
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_ESCAPE:
				mouse_captured = false
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
			KEY_1: _teleport_to_waypoint(0)
			KEY_2: _teleport_to_waypoint(1)
			KEY_3: _teleport_to_waypoint(2)
			KEY_4: _teleport_to_waypoint(3)
			KEY_5: _teleport_to_waypoint(4)
			KEY_6: _teleport_to_waypoint(5)
			KEY_7: _teleport_to_waypoint(6)
			KEY_8: _teleport_to_waypoint(7)
			KEY_9: _teleport_to_waypoint(8)
			KEY_0: _teleport_to_waypoint(9)
			KEY_G:
				_teleport_to_dict(EXTRA_GALLERIES[extra_gal_idx], true)
				extra_gal_idx = (extra_gal_idx + 1) % EXTRA_GALLERIES.size()
			KEY_E: _toggle_underground_entry()
			KEY_F: fly_mode = not fly_mode
			KEY_C:
				cutaway_mode = not cutaway_mode
				node_above.visible = not cutaway_mode
				node_sub.visible = not cutaway_mode
				node_cutaway.visible = cutaway_mode
			KEY_L: _apply_light_preset(light_idx + 1)
			KEY_P: _trigger_pututu_horn()
			KEY_N:
				show_notes = not show_notes
				if notes_root != null:
					notes_root.visible = show_notes
			KEY_R: _reload_research_notes()


func _physics_process(delta: float) -> void:
	player_body.rotation.y = yaw
	cam.rotation.x = pitch

	var inp := Vector3.ZERO
	if Input.is_key_pressed(KEY_W): inp.z -= 1.0
	if Input.is_key_pressed(KEY_S): inp.z += 1.0
	if Input.is_key_pressed(KEY_A): inp.x -= 1.0
	if Input.is_key_pressed(KEY_D): inp.x += 1.0
	var spd := 18.0 if Input.is_key_pressed(KEY_SHIFT) else 5.5

	var basis_y := Basis(Vector3.UP, yaw)
	if fly_mode:
		var move_dir := (cam.global_transform.basis * inp).normalized()
		if Input.is_key_pressed(KEY_SPACE): move_dir.y += 1.0
		if Input.is_key_pressed(KEY_CTRL): move_dir.y -= 1.0
		player_body.position += move_dir * spd * delta
	else:
		var flat_dir := (basis_y * inp).normalized()
		player_body.velocity.x = flat_dir.x * spd
		player_body.velocity.z = flat_dir.z * spd
		if not player_body.is_on_floor():
			player_body.velocity.y -= 9.8 * delta
		elif Input.is_key_pressed(KEY_SPACE):
			player_body.velocity.y = 4.6
		player_body.move_and_slide()

	_update_pututu_audio()
	_update_hud()


func _update_pututu_audio() -> void:
	if pututu_active_t < 0.0 or pututu_pb == null:
		return
	var dur := 4.5 if pututu_zone_mode == "valley_shallapa_6s_echo" else 2.6
	var avail := pututu_pb.get_frames_available()
	for _i in range(avail):
		var t := pututu_active_t
		if t >= dur:
			pututu_active_t = -1.0
			pututu_pb.push_frame(Vector2.ZERO)
			continue
		# Authentic Strombus pututu conch horn fundamental (~345 Hz) + brassy 2nd/3rd harmonics + zone acoustics!
		var f0 := 345.0
		var env := minf(1.0, t / 0.14) * exp(-maxf(0.0, t - 0.85) * 2.2)
		var sig := (sin(pututu_phase) + 0.55 * sin(2.0 * pututu_phase) + 0.28 * sin(3.0 * pututu_phase)) * env * 0.28
		if pututu_zone_mode == "lanzon_corridor_185hz":
			# Kolar (2012): 185 Hz transverse corridor modal resonance!
			sig += 0.22 * sin(TAU * 185.0 * t) * exp(-maxf(0.0, t - 0.4) * 1.9)
		elif pututu_zone_mode == "circular_plaza_3ch_duct":
			# 3-channel tapered duct precedence-effect shimmer
			sig = sig * 0.7 + 0.24 * sin(pututu_phase * 1.003 + 0.35) * exp(-maxf(0.0, t - 0.7) * 1.6)
		else:
			# Open-valley Shallapa cliff multi-tap echo (t ~ 1.8 s & 3.1 s)
			if t > 1.6:
				sig += 0.14 * sin(TAU * f0 * (t - 1.6)) * exp(-absf(t - 2.1) * 1.8)
			if t > 2.9:
				sig += 0.09 * sin(TAU * f0 * (t - 2.9)) * exp(-absf(t - 3.4) * 1.6)
		pututu_pb.push_frame(Vector2(sig, sig))
		pututu_phase += TAU * f0 / SAMPLE_RATE
		pututu_active_t += 1.0 / SAMPLE_RATE


func _update_hud() -> void:
	var p_bl := gd2bl(player_body.position)
	hud_label.text = (
		"CHAVIN DE HUANTAR V3.9 LOCKED WALKSIM  |  Canonical XYZ: (%.1f, %.1f, %.1f) m\n" % [p_bl.x, p_bl.y, p_bl.z]
		+ "Sky [L]: %s\n" % LIGHT_PRESETS[light_idx]["name"]
		+ "Mode: %s [F] | Cutaway: %s [C] | [E] %s | [N]/[R] Notes\n" % [
			"FLY" if fly_mode else "WALK",
			"ON" if cutaway_mode else "OFF",
			"EXIT TO PLAZA" if is_underground else "ENTER UNDERGROUND",
		]
		+ "Above: [1]Aerial [2]PlazaMayor [3]B&WPortal [4]CircPlaza | [P] Pututu\n"
		+ "Underground: [5]LanzonCorr [6]Lanzon [7]DobleMensula [8]Laberintos [9]ColVigas [0]Ofrendas [G]More"
	)
	# Show closest LiDAR research note automatically!
	var best_n: Dictionary = {}
	var best_d := 1e9
	for n in research_notes:
		var np: Array = n["pos_canonical"]
		var dist := p_bl.distance_to(Vector3(float(np[0]), float(np[1]), float(np[2])))
		if dist < best_d:
			best_d = dist
			best_n = n
	if best_n.size() > 0:
		note_panel_label.text = "[Nearest LiDAR Note — %.1f m] %s\n%s" % [best_d, best_n["title"], best_n["text"]]
