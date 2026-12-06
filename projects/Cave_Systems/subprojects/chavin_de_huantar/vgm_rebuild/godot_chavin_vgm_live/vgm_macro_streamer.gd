extends Node3D
## Chavin de Huantar v4 — Photoreal Living World Built Post-Facto on Immutable Epistemic LiDAR Skeleton!
##
## - Immutable 8.08M-tri VGM2 Skeleton (`libvgm2_native.so`, 5 nested scales: 7.81mm -> 1.95mm -> 0.49mm)
## - Real 1024x1024 Chavin PBR Triplanar Stone/Ashlar/Turf/Granite + UDN Normal Maps
## - 43,000+ LiDAR-Anchored Wind-Swaying Grass Tufts, Faceted Talus Rubble & Scrub Bushes (3 MultiMesh DC!)
## - Painted Cordillera Blanca Peaks + PhysicalSky + 4-Split Shadows + Real-Time SSIL/SSAO + Lanzon Dust Motes
## - Instant 0.0 us Epistemic Toggle: `V` Living Dressing ON/OFF | `M` Photoreal <-> Pure LiDAR Truth <-> Provenance!

var v4_dir: String = ""
var tex_dir: String = ""
var scatter_bin: String = ""
var horizon_glb: String = ""

func _resolve_data_paths() -> void:
	var project_dir: String = ProjectSettings.globalize_path("res://").rstrip("/")
	var env_data: String = OS.get_environment("CHAVIN_DATA_DIR").strip_edges().rstrip("/")
	var bundled: String = project_dir.path_join("data")
	if not env_data.is_empty() and DirAccess.dir_exists_absolute(env_data):
		v4_dir = env_data
		tex_dir = env_data.path_join("textures") if DirAccess.dir_exists_absolute(env_data.path_join("textures")) else env_data
		scatter_bin = v4_dir.path_join("chavin_v4_living_scatter.bin")
		horizon_glb = v4_dir.path_join("chavin_conchucos_horizon_ring.glb")
	elif DirAccess.dir_exists_absolute(bundled):
		v4_dir = bundled
		tex_dir = bundled.path_join("textures") if DirAccess.dir_exists_absolute(bundled.path_join("textures")) else bundled
		scatter_bin = bundled.path_join("chavin_v4_living_scatter.bin")
		horizon_glb = bundled.path_join("chavin_conchucos_horizon_ring.glb")
	else:
		var rebuild_dir: String = project_dir.get_base_dir()
		var site_dir: String = rebuild_dir.get_base_dir()
		v4_dir = rebuild_dir.path_join("v4_live_vgm")
		tex_dir = site_dir.path_join("textures")
		scatter_bin = v4_dir.path_join("chavin_v4_living_scatter.bin")
		horizon_glb = site_dir.path_join("forma_src").path_join("chavin_conchucos_horizon_ring.glb")

const TAU_PX := 1.4
var max_stream_clusters_per_frame: int = 48
var max_cached_rids: int = 4500

var kernel: Object = null
var mats: Array[ShaderMaterial] = []
var tex_cache: Dictionary = {}
var cached_meshes: Array = []
var cached_rids: Array = []
var planes_buf := PackedFloat32Array()

var cam: Camera3D
var sun: DirectionalLight3D
var env_res: Environment
var sky_mat: PhysicalSkyMaterial
var head_light: SpotLight3D
var hud: Label
var hud_panel: PanelContainer
var living_root: Node3D
var dust_particles: GPUParticles3D
var gallery_lamps: Array[OmniLight3D] = []
var gallery_lamp_base_e: Array[float] = []

var yaw: float = 0.0
var pitch: float = 0.0
var move_speed: float = 7.5
var audit_mode: int = 0
var living_visible: bool = true
var detail_strength: float = 1.0
var hide_synthetic_closure: bool = false
var sun_preset: int = 0
var hud_visible: bool = true
var tour_active: bool = false
var tour_t: float = 0.0
var time_acc: float = 0.0
var active_bookmark_name: String = ""

var bench_mode: bool = false
var capture_mode: bool = false
var ab_photo_mode: bool = false
var ab_idx: int = 0
var ab_wait: int = 0
var capture_indices := [0, 1, 2, 6]
var capture_idx: int = 0
var capture_wait: int = 0
var bench_wp_idx: int = 0
var bench_wp_step: int = 0
var bench_log: Array = []
var bench_frame0_log: Array = []
var startup_header_ms: float = 0.0
var startup_living_ms: float = 0.0
var living_instances_total: int = 0
var evicted_rids_total: int = 0
var total_stream_bytes: int = 0
var total_raw_corners: int = 0
var total_uniq_verts: int = 0
var total_missing_holes: int = 0
var idle_hits_count: int = 0
var root_count_total: int = 0

var bookmarks := [
	{"name": "1: Sunken Circular Plaza",                        "pos": Vector3(55.5, 11.4, 18.5),  "look": Vector3(34.0, 13.0, 18.5), "speed": 7.5,  "lamp": false},
	{"name": "2: Black & White Portal (3.5 cm)",                "pos": Vector3(78.0, 10.8, 77.5),  "look": Vector3(63.0, 12.4, 77.5), "speed": 5.5,  "lamp": false},
	{"name": "3: Plaza Mayor & El Castillo",                    "pos": Vector3(138.0, 8.5, 98.0),  "look": Vector3(72.0, 11.0, 72.0), "speed": 12.0, "lamp": false},
	{"name": "4: Building B Slope & Lanzon Entrance",           "pos": Vector3(31.5, 18.2, 14.0),  "look": Vector3(16.8, 16.8, 5.0),  "speed": 5.0,  "lamp": false},
	{"name": "5: Lanzon Exit Stairwell (12cm -> 3cm)",          "pos": Vector3(13.70, 15.10, 4.75),"look": Vector3(18.8, 17.5, 5.0),  "speed": 2.4,  "lamp": true},
	{"name": "6: Lanzon Gallery Corridor (3 cm + East Duct)",   "pos": Vector3(10.8, 14.95, 0.0),  "look": Vector3(0.2, 14.55, 0.0),  "speed": 2.2,  "lamp": true},
	{"name": "7: 4.53m Lanzon Monolith (8 mm Carved Granite)",  "pos": Vector3(1.22, 14.35, -0.18),"look": Vector3(0.05, 14.65, 0.0), "speed": 1.4,  "lamp": true},
	{"name": "8: Chavin de Huantar Aerial Overview (v4)",       "pos": Vector3(155.0, 36.0, 34.0), "look": Vector3(44.0, 10.5, 48.0), "speed": 22.0, "lamp": false},
]

var tour_nodes := [
	{"pos": Vector3(122.0, 10.2, 92.0),  "look": Vector3(68.0, 11.5, 76.0),  "lamp": false},
	{"pos": Vector3(79.0, 10.8, 77.5),   "look": Vector3(63.0, 12.4, 77.5),  "lamp": false},
	{"pos": Vector3(62.0, 13.5, 42.0),   "look": Vector3(40.0, 12.0, 18.5),  "lamp": false},
	{"pos": Vector3(55.5, 11.4, 18.5),   "look": Vector3(34.0, 13.0, 18.5),  "lamp": false},
	{"pos": Vector3(31.5, 18.2, 14.0),   "look": Vector3(16.8, 16.8, 5.0),   "lamp": false},
	{"pos": Vector3(16.5, 16.4, 5.0),    "look": Vector3(13.7, 15.1, 4.75),  "lamp": true},
	{"pos": Vector3(13.70, 15.05, 4.50), "look": Vector3(13.65, 15.05, 0.0), "lamp": true},
	{"pos": Vector3(13.50, 15.00, 0.0),  "look": Vector3(2.0, 14.70, 0.0),   "lamp": true},
	{"pos": Vector3(6.50, 14.90, 0.0),   "look": Vector3(0.2, 14.55, 0.0),   "lamp": true},
	{"pos": Vector3(1.40, 14.40, -0.15), "look": Vector3(0.05, 14.65, 0.0),  "lamp": true},
	{"pos": Vector3(1.10, 14.85, 0.45),  "look": Vector3(0.05, 14.85, 0.0),  "lamp": true},
	{"pos": Vector3(1.22, 14.15, -0.45), "look": Vector3(0.05, 14.40, 0.0),  "lamp": true},
]

const AUDIT_NAMES := ["0: Photoreal Living World", "1: Pure LiDAR Skeleton (Raw)", "2: Epistemic Provenance"]
const SUN_NAMES := ["Andean Morning (Golden East)", "High Noon Cordillera", "Dramatic Sunset Glow", "Ceremonial Torch Night"]

func zup_to_godot(x: float, y: float, z: float) -> Vector3:
	return Vector3(x, z, -y)

func _load_tex(fname: String) -> ImageTexture:
	if tex_cache.has(fname):
		return tex_cache[fname]
	var img := Image.load_from_file(tex_dir + "/" + fname)
	if img != null:
		img.generate_mipmaps()
		var tex := ImageTexture.create_from_image(img)
		tex_cache[fname] = tex
		return tex
	return null

func _make_photoreal_mat(
	profile: int, voxel_res_m: float, dl_s: float, ds_s: float, alb_mix: float, nrm_s: float, rgh_bias: float,
	w_name: String, w_mean: Vector3, w_sc: float,
	f_name: String, f_mean: Vector3, f_sc: float,
	a_name: String, a_mean: Vector3, a_sc: float,
	clip_boxes: Array
) -> ShaderMaterial:
	var sh: Shader = load("res://chavin_photoreal_epistemic.gdshader")
	var mat := ShaderMaterial.new()
	mat.shader = sh
	mat.set_shader_parameter("u_audit_mode", float(audit_mode))
	mat.set_shader_parameter("u_detail_strength", detail_strength)
	mat.set_shader_parameter("u_voxel_res_m", voxel_res_m)
	mat.set_shader_parameter("u_delight_strength", dl_s)
	mat.set_shader_parameter("u_deshadow_strength", ds_s)
	mat.set_shader_parameter("u_albedo_detail_mix", alb_mix)
	mat.set_shader_parameter("u_normal_strength", nrm_s)
	mat.set_shader_parameter("u_roughness_bias", rgh_bias)
	mat.set_shader_parameter("u_surface_profile", profile)

	mat.set_shader_parameter("tex_wall_alb", _load_tex(w_name + "_albedo.png"))
	mat.set_shader_parameter("tex_wall_nrm", _load_tex(w_name + "_normal.png"))
	mat.set_shader_parameter("tex_wall_rgh", _load_tex(w_name + "_rough.png"))
	mat.set_shader_parameter("mean_wall_alb", w_mean)
	mat.set_shader_parameter("scale_wall", w_sc)

	mat.set_shader_parameter("tex_flat_alb", _load_tex(f_name + "_albedo.png"))
	mat.set_shader_parameter("tex_flat_nrm", _load_tex(f_name + "_normal.png"))
	mat.set_shader_parameter("tex_flat_rgh", _load_tex(f_name + "_rough.png"))
	mat.set_shader_parameter("mean_flat_alb", f_mean)
	mat.set_shader_parameter("scale_flat", f_sc)

	mat.set_shader_parameter("tex_acc_alb", _load_tex(a_name + "_albedo.png"))
	mat.set_shader_parameter("tex_acc_nrm", _load_tex(a_name + "_normal.png"))
	mat.set_shader_parameter("tex_acc_rgh", _load_tex(a_name + "_rough.png"))
	mat.set_shader_parameter("mean_acc_alb", a_mean)
	mat.set_shader_parameter("scale_acc", a_sc)

	var n_clips: int = mini(clip_boxes.size(), 4)
	mat.set_shader_parameter("child_count", n_clips)
	var mins: Array[Vector3] = [Vector3.ZERO, Vector3.ZERO, Vector3.ZERO, Vector3.ZERO]
	var maxs: Array[Vector3] = [Vector3.ZERO, Vector3.ZERO, Vector3.ZERO, Vector3.ZERO]
	var umin := Vector3(1e9, 1e9, 1e9)
	var umax := Vector3(-1e9, -1e9, -1e9)
	for i in range(n_clips):
		var pair: Array = clip_boxes[i]
		var b0: Vector3 = pair[0]
		var b1: Vector3 = pair[1]
		mins[i] = b0; maxs[i] = b1
		umin = Vector3(minf(umin.x, b0.x), minf(umin.y, b0.y), minf(umin.z, b0.z))
		umax = Vector3(maxf(umax.x, b1.x), maxf(umax.y, b1.y), maxf(umax.z, b1.z))
	mat.set_shader_parameter("child_union_min", umin)
	mat.set_shader_parameter("child_union_max", umax)
	mat.set_shader_parameter("child_min", mins)
	mat.set_shader_parameter("child_max", maxs)
	return mat

func _build_grass_tuft_mesh(n_blades: int, spread: float, height: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for b in range(n_blades):
		var ang := (float(b) / float(n_blades)) * TAU + float(b % 3) * 0.27
		var rad := spread * (0.18 + 0.55 * fmod(float(b) * 0.6180339, 1.0))
		var bx := cos(ang) * rad
		var bz := sin(ang) * rad
		var dx := cos(ang + 0.25)
		var dz := sin(ang + 0.25)
		var px := -dz
		var pz := dx
		var w0 := 0.055 * spread / 0.45
		var w1 := 0.032 * spread / 0.45
		var h1 := height * (0.45 + 0.14 * fmod(float(b) * 0.37, 1.0))
		var h2 := height * (0.82 + 0.26 * fmod(float(b) * 0.73, 1.0))
		var bend1 := 0.12 * spread
		var bend2 := 0.34 * spread

		var v0 := Vector3(bx - px * w0, 0.0, bz - pz * w0)
		var v1 := Vector3(bx + px * w0, 0.0, bz + pz * w0)
		var v2 := Vector3(bx + dx * bend1 - px * w1, h1, bz + dz * bend1 - pz * w1)
		var v3 := Vector3(bx + dx * bend1 + px * w1, h1, bz + dz * bend1 + pz * w1)
		var vt := Vector3(bx + dx * bend2, h2, bz + dz * bend2)
		var nrm := Vector3(dx * 0.4, 0.9, dz * 0.4).normalized()

		# Lower quad (CW winding)
		st.set_normal(nrm); st.set_uv(Vector2(0.0, 0.0)); st.add_vertex(v0)
		st.set_normal(nrm); st.set_uv(Vector2(0.0, 0.5)); st.add_vertex(v2)
		st.set_normal(nrm); st.set_uv(Vector2(1.0, 0.0)); st.add_vertex(v1)
		st.set_normal(nrm); st.set_uv(Vector2(1.0, 0.0)); st.add_vertex(v1)
		st.set_normal(nrm); st.set_uv(Vector2(0.0, 0.5)); st.add_vertex(v2)
		st.set_normal(nrm); st.set_uv(Vector2(1.0, 0.5)); st.add_vertex(v3)
		# Tapered blade tip
		st.set_normal(nrm); st.set_uv(Vector2(0.0, 0.5)); st.add_vertex(v2)
		st.set_normal(nrm); st.set_uv(Vector2(0.5, 1.0)); st.add_vertex(vt)
		st.set_normal(nrm); st.set_uv(Vector2(1.0, 0.5)); st.add_vertex(v3)
	return st.commit()

func _build_faceted_rock_mesh() -> ArrayMesh:
	# Irregular faceted Andean granite boulder (octahedral-icosahedral angular clast)
	var phi := 1.6180339
	var raw_v := [
		Vector3(-1, phi, 0), Vector3(1, phi, 0), Vector3(-1, -phi, 0), Vector3(1, -phi, 0),
		Vector3(0, -1, phi), Vector3(0, 1, phi), Vector3(0, -1, -phi), Vector3(0, 1, -phi),
		Vector3(phi, 0, -1), Vector3(phi, 0, 1), Vector3(-phi, 0, -1), Vector3(-phi, 0, 1),
	]
	var verts: Array[Vector3] = []
	for i in range(raw_v.size()):
		var v: Vector3 = (raw_v[i] as Vector3).normalized()
		# Deterministic angular rock distortion (slightly flattened base, crisp chisel facets)
		var jitter := 0.78 + 0.34 * fmod(absf(sin(float(i + 1) * 12.9898) * 43758.5453), 1.0)
		verts.append(Vector3(v.x * jitter * 1.15, (v.y * 0.72 + 0.35) * jitter, v.z * jitter * 0.92))
	var faces := [
		[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
		[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
		[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
		[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
	]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for f in faces:
		var a: Vector3 = verts[f[0]]
		var b: Vector3 = verts[f[1]]
		var c: Vector3 = verts[f[2]]
		# Godot CW front-face winding!
		var n := (c - a).cross(b - a).normalized()
		st.set_normal(n); st.add_vertex(a)
		st.set_normal(n); st.add_vertex(c)
		st.set_normal(n); st.add_vertex(b)
	return st.commit()

func _build_living_scatter() -> void:
	var t0 := Time.get_ticks_usec()
	living_root = Node3D.new()
	living_root.name = "PostFacto_Living_Dressing"
	add_child(living_root)

	var fa := FileAccess.open(scatter_bin, FileAccess.READ)
	if fa == null:
		return
	if fa.get_buffer(4).get_string_from_ascii() != "CHV1":
		return
	var n_grass: int = fa.get_32()
	var n_rubble: int = fa.get_32()
	var n_shrub: int = fa.get_32()
	var total_n: int = n_grass + n_rubble + n_shrub
	var raw := fa.get_buffer(total_n * 28)
	fa.close()

	var f_sh: Shader = load("res://chavin_living_foliage.gdshader")
	var g_mat := ShaderMaterial.new()
	g_mat.shader = f_sh
	g_mat.set_shader_parameter("wind_strength", 0.055)
	g_mat.set_shader_parameter("green_boost", 1.22)

	var s_mat := ShaderMaterial.new()
	s_mat.shader = f_sh
	s_mat.set_shader_parameter("wind_strength", 0.032)
	s_mat.set_shader_parameter("green_boost", 1.15)

	var r_sh: Shader = load("res://chavin_rubble_rock.gdshader")
	var r_mat := ShaderMaterial.new()
	r_mat.shader = r_sh
	r_mat.set_shader_parameter("tex_nrm", _load_tex("chavin_ashlar_dark_normal.png"))
	r_mat.set_shader_parameter("tex_rgh", _load_tex("chavin_ashlar_dark_rough.png"))

	var g_mesh := _build_grass_tuft_mesh(9, 0.45, 0.95)
	g_mesh.surface_set_material(0, g_mat)
	var s_mesh := _build_grass_tuft_mesh(16, 0.72, 1.05)
	s_mesh.surface_set_material(0, s_mat)
	var r_mesh := _build_faceted_rock_mesh()
	r_mesh.surface_set_material(0, r_mat)

	var batches := [
		["Highland_Ichu_Grass", 0, n_grass, g_mesh, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF],
		["Andean_Talus_Rubble", n_grass, n_rubble, r_mesh, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF],
		["Highland_Scrub_Bushes", n_grass + n_rubble, n_shrub, s_mesh, GeometryInstance3D.SHADOW_CASTING_SETTING_ON],
	]
	for b_spec in batches:
		var start_i: int = b_spec[1]
		var cnt: int = b_spec[2]
		if cnt <= 0:
			continue
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.instance_count = cnt
		mm.mesh = b_spec[3]
		for j in range(cnt):
			var o := (start_i + j) * 28
			var px := raw.decode_float(o + 0)
			var py := raw.decode_float(o + 4)
			var pz := raw.decode_float(o + 8)
			var sx := raw.decode_float(o + 12)
			var sy := raw.decode_float(o + 16)
			var yw := raw.decode_float(o + 20)
			var cr := float(raw.decode_u8(o + 24)) / 255.0
			var cg := float(raw.decode_u8(o + 25)) / 255.0
			var cb := float(raw.decode_u8(o + 26)) / 255.0
			var basis := Basis(Vector3.UP, yw).scaled(Vector3(sx, sy, sx))
			mm.set_instance_transform(j, Transform3D(basis, Vector3(px, py, pz)))
			mm.set_instance_color(j, Color(cr, cg, cb, 1.0))
		var mmi := MultiMeshInstance3D.new()
		mmi.name = str(b_spec[0])
		mmi.multimesh = mm
		mmi.cast_shadow = b_spec[4]
		living_root.add_child(mmi)
		living_instances_total += cnt

	# Subterranean golden dust motes drifting softly inside the Lanzon Gallery & Monolith chamber!
	if not bench_mode:
		dust_particles = GPUParticles3D.new()
		dust_particles.position = zup_to_godot(4.5, 0.0, 15.0)
		dust_particles.amount = 220
		dust_particles.lifetime = 8.0
		dust_particles.visibility_aabb = AABB(Vector3(-8, -3, -8), Vector3(22, 6, 16))
		var pm := ParticleProcessMaterial.new()
		pm.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
		pm.emission_box_extents = Vector3(7.5, 1.8, 3.2)
		pm.gravity = Vector3(0.0, -0.015, 0.0)
		pm.initial_velocity_min = 0.02
		pm.initial_velocity_max = 0.06
		pm.turbulence_enabled = true
		pm.turbulence_noise_strength = 0.25
		pm.scale_min = 0.008
		pm.scale_max = 0.022
		dust_particles.process_material = pm
		var quad := QuadMesh.new()
		quad.size = Vector2(0.025, 0.025)
		var qm := StandardMaterial3D.new()
		qm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		qm.billboard_mode = BaseMaterial3D.BILLBOARD_ENABLED
		qm.albedo_color = Color(1.0, 0.90, 0.68, 0.42)
		qm.emission_enabled = true
		qm.emission = Color(1.0, 0.86, 0.58)
		qm.emission_energy_multiplier = 1.4
		quad.material = qm
		dust_particles.draw_pass_1 = quad
		living_root.add_child(dust_particles)

	startup_living_ms = float(Time.get_ticks_usec() - t0) / 1000.0
	print("[CHAVIN-LIVING] Mounted %d LiDAR-anchored living instances (3 MultiMesh DC) in %.2f ms" % [living_instances_total, startup_living_ms])

func _load_conchucos_horizon() -> void:
	if not FileAccess.file_exists(horizon_glb):
		return
	var doc := GLTFDocument.new()
	var st := GLTFState.new()
	if doc.append_from_file(horizon_glb, st) != OK:
		return
	var node: Node = doc.generate_scene(st)
	if node == null:
		return
	if node is Node3D:
		(node as Node3D).position = zup_to_godot(6.20, -17.93, 0.0)
	var hsh: Shader = load("res://chavin_cordillera_horizon.gdshader")
	var hmat := ShaderMaterial.new()
	hmat.shader = hsh
	var q: Array = [node]
	while not q.is_empty():
		var nd: Node = q.pop_back()
		for ch in nd.get_children():
			q.append(ch)
		if nd is MeshInstance3D:
			(nd as MeshInstance3D).material_override = hmat
	add_child(node)

func _apply_sun_preset(idx: int) -> void:
	sun_preset = idx % 4
	if sun_preset == 0:
		# Andean Morning East Golden Raking Light (3,180m Cordillera Blanca!)
		sun.visible = true
		sun.light_color = Color(1.0, 0.94, 0.84)
		sun.light_energy = 1.42
		sun.look_at_from_position(Vector3(165.0, 82.0, 18.0), Vector3(50.0, 10.0, 50.0), Vector3.UP)
		sky_mat.rayleigh_coefficient = 1.85
		sky_mat.mie_coefficient = 0.0055
		sky_mat.turbidity = 4.2
		sky_mat.energy_multiplier = 1.15
		env_res.ambient_light_energy = 0.24
		env_res.tonemap_exposure = 0.78
	elif sun_preset == 1:
		# High Noon Cordillera
		sun.visible = true
		sun.light_color = Color(1.0, 0.99, 0.95)
		sun.light_energy = 1.55
		sun.look_at_from_position(Vector3(75.0, 210.0, 52.0), Vector3(55.0, 10.0, 50.0), Vector3.UP)
		sky_mat.turbidity = 3.2
		sky_mat.energy_multiplier = 1.25
		env_res.ambient_light_energy = 0.30
		env_res.tonemap_exposure = 0.74
	elif sun_preset == 2:
		# Dramatic Golden Afternoon
		sun.visible = true
		sun.light_color = Color(1.0, 0.68, 0.40)
		sun.light_energy = 1.65
		sun.look_at_from_position(Vector3(-95.0, 38.0, 130.0), Vector3(55.0, 10.0, 55.0), Vector3.UP)
		sky_mat.turbidity = 8.5
		sky_mat.mie_coefficient = 0.012
		sky_mat.energy_multiplier = 0.95
		env_res.ambient_light_energy = 0.20
		env_res.tonemap_exposure = 0.84
	else:
		# Ceremonial Torch Night Study
		sun.visible = true
		sun.light_color = Color(0.42, 0.56, 0.88)
		sun.light_energy = 0.16
		sun.look_at_from_position(Vector3(120.0, 110.0, -30.0), Vector3(50.0, 10.0, 50.0), Vector3.UP)
		sky_mat.energy_multiplier = 0.10
		env_res.ambient_light_energy = 0.08
		env_res.tonemap_exposure = 0.92
		head_light.visible = true

func _ready() -> void:
	_resolve_data_paths()
	for arg: String in OS.get_cmdline_user_args():
		if arg == "--bench":
			bench_mode = true
		elif arg == "--capture-strip":
			capture_mode = true
		elif arg == "--ab-photoreal":
			ab_photo_mode = true
		elif arg == "--tour":
			tour_active = true
		elif arg.begins_with("--stress-budget="):
			max_stream_clusters_per_frame = int(arg.substr("--stress-budget=".length()))
		elif arg.begins_with("--max-rids="):
			max_cached_rids = int(arg.substr("--max-rids=".length()))
	planes_buf.resize(24)

	# Cinematic Forward+ Environment (PhysicalSky + SSIL Real-Time Bounce GI + SSAO + Filmic Glow + ACES!)
	env_res = Environment.new()
	var sky := Sky.new()
	sky_mat = PhysicalSkyMaterial.new()
	sky_mat.ground_color = Color(0.24, 0.22, 0.16)
	sky.sky_material = sky_mat
	env_res.background_mode = Environment.BG_SKY
	env_res.sky = sky
	env_res.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env_res.tonemap_mode = Environment.TONE_MAPPER_ACES
	env_res.tonemap_white = 4.5
	env_res.ssao_enabled = not bench_mode
	env_res.ssao_radius = 1.4
	env_res.ssao_intensity = 1.85
	env_res.ssil_enabled = not bench_mode
	env_res.ssil_radius = 4.5
	env_res.ssil_intensity = 0.85
	env_res.glow_enabled = not bench_mode
	env_res.glow_intensity = 0.22
	env_res.glow_bloom = 0.08
	env_res.glow_hdr_threshold = 1.15
	env_res.adjustment_enabled = not bench_mode
	env_res.adjustment_contrast = 1.06
	env_res.adjustment_saturation = 1.08
	env_res.fog_enabled = not bench_mode
	env_res.fog_light_color = Color(0.62, 0.74, 0.86)
	env_res.fog_density = 0.00032
	var we := WorldEnvironment.new()
	we.environment = env_res
	add_child(we)

	sun = DirectionalLight3D.new()
	sun.shadow_enabled = not bench_mode
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_blend_splits = true
	sun.directional_shadow_max_distance = 320.0
	sun.shadow_bias = 0.035
	sun.shadow_normal_bias = 1.15
	add_child(sun)

	# Warm flickering ceremonial gallery lamps inside Lanzon Chamber, Corridor & Stairwell
	for lp in [
		[zup_to_godot(0.72, -0.78, 14.90), Color(1.0, 0.86, 0.66), 0.48, 5.0],
		[zup_to_godot(0.85,  0.92, 14.20), Color(1.0, 0.78, 0.56), 0.32, 4.5],
		[zup_to_godot(3.80,  0.00, 15.05), Color(1.0, 0.76, 0.52), 0.58, 6.2],
		[zup_to_godot(8.20,  0.00, 15.10), Color(1.0, 0.76, 0.52), 0.58, 6.2],
		[zup_to_godot(13.65, 0.00, 15.10), Color(1.0, 0.80, 0.56), 0.62, 6.2],
		[zup_to_godot(13.70,-3.50, 15.15), Color(1.0, 0.84, 0.62), 0.62, 5.8],
		[zup_to_godot(16.50,-4.90, 16.50), Color(1.0, 0.90, 0.76), 0.78, 7.2],
	]:
		var l := OmniLight3D.new()
		l.position = lp[0]
		l.light_color = lp[1]
		l.light_energy = lp[2]
		l.omni_range = lp[3]
		l.omni_attenuation = 1.65
		add_child(l)
		gallery_lamps.append(l)
		gallery_lamp_base_e.append(float(lp[2]))

	cam = Camera3D.new()
	cam.fov = 54.0
	cam.near = 0.04
	cam.far = 6000.0
	add_child(cam)
	cam.current = true

	head_light = SpotLight3D.new()
	head_light.light_color = Color(1.0, 0.90, 0.74)
	head_light.light_energy = 0.68
	head_light.spot_range = 16.0
	head_light.spot_angle = 44.0
	head_light.spot_attenuation = 1.8
	head_light.visible = false
	cam.add_child(head_light)

	_apply_sun_preset(0)
	_load_conchucos_horizon()

	assert(ClassDB.class_exists("Vgm2NativeKernel"), "Vgm2NativeKernel GDExtension not loaded!")
	kernel = ClassDB.instantiate("Vgm2NativeKernel")

	var t0 := Time.get_ticks_usec()
	# 5 Immutable Chavin v4 VGM2 Archives dressed post-facto with real 1024x1024 Chavin PBR texture sets!
	var specs := [
		[
			"chavin_site_v4_012m.vgm_macro", 9999.0,
			Vector3(-20.21, -153.84, -58.38), Vector3(219.41, 29.93, 85.80),
			0, 0.12, 0.36, 0.34, 0.62, 1.20, 0.02,
			"chavin_ashlar_warm", Vector3(0.4666, 0.426, 0.3642), 0.34,
			"chavin_plaza_sandstone", Vector3(0.6451, 0.5869, 0.4731), 0.28,
			"chavin_plaza_mayor_turf", Vector3(0.3674, 0.3874, 0.2368), 0.42,
			[[Vector3(-4.0, 11.8, -5.8), Vector3(16.8, 17.4, 6.4)], [Vector3(60.2, 9.2, 72.2), Vector3(71.8, 16.0, 82.8)]],
		],
		[
			"chavin_plaza_ground_v4.vgm_macro", 9999.0,
			Vector3(-27.59, -181.17, -107.37), Vector3(222.91, 55.70, 129.40),
			0, 0.25, 0.20, 0.22, 0.68, 1.10, 0.05,
			"chavin_valley_earth", Vector3(0.3434, 0.3163, 0.2239), 0.30,
			"chavin_plaza_sandstone", Vector3(0.6451, 0.5869, 0.4731), 0.24,
			"chavin_plaza_mayor_turf", Vector3(0.3674, 0.3874, 0.2368), 0.38,
			[],
		],
		[
			"chavin_bw_portal_v4_003m.vgm_macro", 500.0,
			Vector3(57.15, -85.95, 3.78), Vector3(74.91, -68.19, 21.53),
			1, 0.035, 0.36, 0.32, 0.56, 1.05, 0.00,
			"chavin_white_granite", Vector3(0.7508, 0.7328, 0.6928), 0.42,
			"chavin_black_limestone", Vector3(0.231, 0.2404, 0.256), 0.42,
			"chavin_ashlar_warm", Vector3(0.4666, 0.426, 0.3642), 0.34,
			[],
		],
		[
			"chavin_lanzon_v4_003m.vgm_macro", 250.0,
			Vector3(-4.59, -8.77, 7.00), Vector3(25.58, 8.35, 24.53),
			2, 0.030, 0.30, 0.32, 0.56, 1.15, -0.02,
			"chavin_ashlar_dark", Vector3(0.2968, 0.2767, 0.2554), 0.44,
			"chavin_gallery_floor", Vector3(0.2585, 0.2435, 0.2173), 0.46,
			"chavin_ashlar_warm", Vector3(0.4666, 0.426, 0.3642), 0.38,
			[[Vector3(-0.78, 12.52, -0.78), Vector3(0.88, 17.16, 0.78)]],
		],
		[
			"chavin_lanzon_monolith_v4_008mm.vgm_macro", 60.0,
			Vector3(-1.83, -2.12, 11.93), Vector3(2.96, 2.55, 17.47),
			3, 0.008, 0.22, 0.26, 0.42, 0.72, -0.04,
			"chavin_lanzon_granite", Vector3(0.6385, 0.6163, 0.5709), 2.40,
			"chavin_lanzon_granite", Vector3(0.6385, 0.6163, 0.5709), 2.40,
			"chavin_lanzon_granite", Vector3(0.6385, 0.6163, 0.5709), 2.40,
			[],
		],
	]

	for sp: Array in specs:
		var handle: int = kernel.call("load_archive", v4_dir + "/" + str(sp[0]), float(sp[1]), sp[2], sp[3])
		assert(handle >= 0, "Failed to mmap VGM2 archive: " + str(sp[0]))
		mats.append(_make_photoreal_mat(
			int(sp[4]), float(sp[5]), float(sp[6]), float(sp[7]), float(sp[8]), float(sp[9]), float(sp[10]),
			str(sp[11]), sp[12], float(sp[13]),
			str(sp[14]), sp[15], float(sp[16]),
			str(sp[17]), sp[18], float(sp[19]),
			sp[20]
		))
		cached_meshes.append({})
		cached_rids.append({})
	startup_header_ms = float(Time.get_ticks_usec() - t0) / 1000.0

	var roots: PackedInt32Array = kernel.call("get_root_clusters")
	root_count_total = roots.size() >> 1
	var scenario_init: RID = get_world_3d().scenario
	for rk in range(0, roots.size(), 2):
		_upload_cluster(roots[rk], roots[rk + 1], false, scenario_init)
	print("[CHAVIN-v4-PHOTOREAL] mmap 5 immutable VGM2 archives (8.08M tris) + %d roots in %.2f ms" % [root_count_total, startup_header_ms])

	_build_living_scatter()

	if not bench_mode and not capture_mode and not ab_photo_mode:
		var canvas := CanvasLayer.new()
		hud_panel = PanelContainer.new()
		hud_panel.position = Vector2(10, 10)
		var sb := StyleBoxFlat.new()
		sb.bg_color = Color(0.05, 0.07, 0.10, 0.72)
		sb.corner_radius_top_left = 6; sb.corner_radius_top_right = 6
		sb.corner_radius_bottom_left = 6; sb.corner_radius_bottom_right = 6
		sb.content_margin_left = 12; sb.content_margin_right = 12
		sb.content_margin_top = 8; sb.content_margin_bottom = 8
		hud_panel.add_theme_stylebox_override("panel", sb)
		hud = Label.new()
		hud.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0))
		hud.add_theme_font_size_override("font_size", 14)
		hud_panel.add_child(hud)
		canvas.add_child(hud_panel)
		add_child(canvas)

	_goto_bookmark(0)
	if not bench_mode and not capture_mode and not ab_photo_mode:
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED

func _upload_cluster(ai: int, ci: int, vis: bool, scenario: RID) -> int:
	var rids: Dictionary = cached_rids[ai]
	if rids.has(ci):
		kernel.call("mark_resident", ai, ci, true)
		return 0
	var dec: Array = kernel.call("decode_cluster", ai, ci)
	if dec.is_empty():
		return 0
	var arrays: Array = dec[0]
	var mesh := ArrayMesh.new()
	var cflags: int = Mesh.ARRAY_CUSTOM_RG_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, cflags)
	mesh.surface_set_material(0, mats[ai])
	var rid: RID = RenderingServer.instance_create()
	RenderingServer.instance_set_base(rid, mesh.get_rid())
	RenderingServer.instance_set_scenario(rid, scenario)
	RenderingServer.instance_set_visible(rid, vis)
	cached_meshes[ai][ci] = mesh
	rids[ci] = rid
	kernel.call("mark_resident", ai, ci, true)
	total_raw_corners += int(dec[4])
	total_uniq_verts += int(dec[5])
	return int(dec[1])

func _goto_bookmark(idx: int) -> void:
	var bm: Dictionary = bookmarks[clampi(idx, 0, bookmarks.size() - 1)]
	active_bookmark_name = str(bm["name"])
	cam.position = bm["pos"]
	cam.look_at(bm["look"], Vector3.UP)
	var e := cam.rotation
	pitch = e.x; yaw = e.y
	move_speed = float(bm["speed"])
	if sun_preset != 3:
		head_light.visible = bool(bm["lamp"])

func _set_audit_mode(mode_i: int) -> void:
	audit_mode = mode_i % 3
	for m in mats:
		m.set_shader_parameter("u_audit_mode", float(audit_mode))
	if living_root != null:
		# Automatically hide living flora/rubble in Pure Instrument Truth & Provenance modes!
		living_root.visible = (audit_mode == 0 and living_visible)

func _input(ev: InputEvent) -> void:
	if bench_mode or capture_mode or ab_photo_mode:
		return
	if ev is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		tour_active = false
		yaw -= ev.relative.x * 0.0022
		pitch = clampf(pitch - ev.relative.y * 0.0022, -1.50, 1.50)
		cam.rotation = Vector3(pitch, yaw, 0.0)
	elif ev is InputEventMouseButton and ev.pressed:
		if ev.button_index == MOUSE_BUTTON_WHEEL_UP:
			move_speed = clampf(move_speed * 1.22, 0.8, 45.0)
		elif ev.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			move_speed = clampf(move_speed / 1.22, 0.8, 45.0)
		elif ev.button_index == MOUSE_BUTTON_LEFT and Input.mouse_mode != Input.MOUSE_MODE_CAPTURED:
			Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	elif ev is InputEventKey and ev.pressed and not ev.echo:
		match ev.keycode:
			KEY_ESCAPE:
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if Input.mouse_mode == Input.MOUSE_MODE_CAPTURED else Input.MOUSE_MODE_CAPTURED
			KEY_F: head_light.visible = not head_light.visible
			KEY_M: _set_audit_mode(audit_mode + 1)
			KEY_V:
				living_visible = not living_visible
				if living_root != null:
					living_root.visible = (audit_mode == 0 and living_visible)
			KEY_P: hide_synthetic_closure = not hide_synthetic_closure
			KEY_BRACKETLEFT:
				detail_strength = maxf(0.0, detail_strength - 0.25)
				for m in mats: m.set_shader_parameter("u_detail_strength", detail_strength)
			KEY_BRACKETRIGHT:
				detail_strength = minf(1.5, detail_strength + 0.25)
				for m in mats: m.set_shader_parameter("u_detail_strength", detail_strength)
			KEY_L: _apply_sun_preset(sun_preset + 1)
			KEY_T:
				tour_active = not tour_active
				if tour_active: active_bookmark_name = "Guided Tour (Plaza Mayor -> Circular Plaza -> Lanzon 8mm)"
			KEY_H:
				hud_visible = not hud_visible
				if hud_panel != null: hud_panel.visible = hud_visible
			KEY_1: tour_active = false; _goto_bookmark(0)
			KEY_2: tour_active = false; _goto_bookmark(1)
			KEY_3: tour_active = false; _goto_bookmark(2)
			KEY_4: tour_active = false; _goto_bookmark(3)
			KEY_5: tour_active = false; _goto_bookmark(4)
			KEY_6: tour_active = false; _goto_bookmark(5)
			KEY_7: tour_active = false; _goto_bookmark(6)
			KEY_8: tour_active = false; _goto_bookmark(7)

func _step_vgm2_native() -> Dictionary:
	var t0 := Time.get_ticks_usec()
	var cam_g := cam.global_position
	var vp_h: float = maxf(float(get_viewport().get_visible_rect().size.y), 720.0)
	var proj_scale: float = vp_h / (2.0 * tan(deg_to_rad(cam.fov * 0.5)))
	var planes := cam.get_frustum()
	for p in range(6):
		var pl: Plane = planes[p]
		planes_buf[p * 4 + 0] = pl.normal.x
		planes_buf[p * 4 + 1] = pl.normal.y
		planes_buf[p * 4 + 2] = pl.normal.z
		planes_buf[p * 4 + 3] = pl.d

	var ex_mask: int = 3 | (int(kernel.call("get_mask_synthetic_closure")) if hide_synthetic_closure else 0)
	var res: Dictionary = kernel.call("step_cut", cam_g.x, -cam_g.z, cam_g.y, proj_scale, TAU_PX, planes_buf, ex_mask, false)
	var added: PackedInt32Array = res["added"]
	var removed: PackedInt32Array = res["removed"]
	var stream_q: PackedInt32Array = res["stream_queue"]

	for k in range(0, removed.size(), 2):
		var rids_r: Dictionary = cached_rids[removed[k]]
		if rids_r.has(removed[k + 1]): RenderingServer.instance_set_visible(rids_r[removed[k + 1]], false)
	for k in range(0, added.size(), 2):
		var rids_a: Dictionary = cached_rids[added[k]]
		if rids_a.has(added[k + 1]): RenderingServer.instance_set_visible(rids_a[added[k + 1]], true)

	var bytes_this_frame: int = 0
	var n_stream: int = mini(max_stream_clusters_per_frame, stream_q.size() >> 1)
	var scenario: RID = get_world_3d().scenario
	for k in range(n_stream):
		bytes_this_frame += _upload_cluster(stream_q[k * 2], stream_q[k * 2 + 1], false, scenario)

	var ev: PackedInt32Array = kernel.call("evict_lru", max_cached_rids)
	for k in range(0, ev.size(), 2):
		var e_ai: int = ev[k]; var e_ci: int = ev[k + 1]
		var rids_e: Dictionary = cached_rids[e_ai]
		if rids_e.has(e_ci):
			RenderingServer.free_rid(rids_e[e_ci]); rids_e.erase(e_ci); cached_meshes[e_ai].erase(e_ci)
			evicted_rids_total += 1

	var total_ms := float(Time.get_ticks_usec() - t0) / 1000.0
	total_stream_bytes += bytes_this_frame
	var miss_h: int = int(res["missing_hole_clusters"])
	total_missing_holes += miss_h
	if bool(res["idle_hit"]): idle_hits_count += 1
	return {
		"native_cut_us": float(res["cut_us"]), "total_step_ms": total_ms,
		"drawn_tris": int(res["drawn_tris"]), "desired_tris": int(res["desired_cut_tris"]),
		"active_cls": int(res["active_cls"]), "missing_holes": miss_h,
		"stream_q": stream_q.size() >> 1,
	}

func _process(delta: float) -> void:
	time_acc += delta
	# Gentle warm ceremonial flicker on subterranean Lanzon Gallery lamps
	if not bench_mode:
		for li in range(gallery_lamps.size()):
			var fl := 1.0 + 0.045 * sin(time_acc * 4.7 + float(li) * 1.9) + 0.025 * sin(time_acc * 11.3 + float(li) * 3.1)
			gallery_lamps[li].light_energy = gallery_lamp_base_e[li] * fl

	if ab_photo_mode:
		# Capture 4 Photoreal Living vs Raw Skeleton pairs (Plaza Mayor, B&W Portal, Circular Plaza, Lanzon 8mm)
		var pairs := [
			[2, 1], [2, 0],  # Plaza Mayor: Raw Skeleton vs Photoreal Living
			[0, 1], [0, 0],  # Circular Plaza: Raw Skeleton vs Photoreal Living
			[1, 0], [6, 0],  # B&W Portal 3.5cm Photoreal & Lanzon Monolith 8mm Photoreal
		]
		if ab_wait == 0:
			var pair: Array = pairs[ab_idx]
			_goto_bookmark(int(pair[0]))
			_set_audit_mode(int(pair[1]))
		var st_a := _step_vgm2_native()
		ab_wait += 1
		if (st_a["stream_q"] == 0 and ab_wait >= 8) or ab_wait >= 75:
			var img: Image = get_viewport().get_texture().get_image()
			var p_out: String = v4_dir + "/godot_photo_ab_%d.png" % ab_idx
			img.save_png(p_out)
			print("[PHOTOREAL_AB] idx=%d saved=%s drawn=%dk q=%d" % [ab_idx, p_out, st_a["drawn_tris"] / 1000, st_a["stream_q"]])
			ab_idx += 1
			ab_wait = 0
			if ab_idx >= pairs.size():
				get_tree().quit(0)
		return

	if bench_mode:
		if bench_wp_step == 0: _goto_bookmark(bench_wp_idx)
		var st := _step_vgm2_native()
		bench_wp_step += 1
		if bench_wp_step >= 12:
			bench_wp_idx += 1; bench_wp_step = 0
			if bench_wp_idx >= bookmarks.size():
				print("[CHAVIN_V4_PHOTOREAL_BENCH_OK] holes=%d roots=%d living=%d" % [total_missing_holes, root_count_total, living_instances_total])
				get_tree().quit(0)
		return

	if tour_active:
		tour_t += delta * 0.14
		var n_seg: int = tour_nodes.size() - 1
		var wrapped: float = fmod(tour_t, float(n_seg))
		var seg: int = clampi(int(floor(wrapped)), 0, n_seg - 1)
		var u: float = smoothstep(0.0, 1.0, wrapped - float(seg))
		var a: Dictionary = tour_nodes[seg]; var b: Dictionary = tour_nodes[seg + 1]
		cam.position = (a["pos"] as Vector3).lerp(b["pos"] as Vector3, u)
		cam.look_at((a["look"] as Vector3).lerp(b["look"] as Vector3, u), Vector3.UP)
		var e := cam.rotation; pitch = e.x; yaw = e.y
		if sun_preset != 3: head_light.visible = bool(a["lamp"]) or bool(b["lamp"])
	else:
		var mult := 3.0 if Input.is_key_pressed(KEY_SHIFT) else (0.35 if Input.is_key_pressed(KEY_ALT) else 1.0)
		var dir := Vector3.ZERO
		if Input.is_key_pressed(KEY_W): dir -= cam.global_transform.basis.z
		if Input.is_key_pressed(KEY_S): dir += cam.global_transform.basis.z
		if Input.is_key_pressed(KEY_A): dir -= cam.global_transform.basis.x
		if Input.is_key_pressed(KEY_D): dir += cam.global_transform.basis.x
		if Input.is_key_pressed(KEY_E) or Input.is_key_pressed(KEY_SPACE): dir += Vector3.UP
		if Input.is_key_pressed(KEY_Q) or Input.is_key_pressed(KEY_CTRL): dir -= Vector3.UP
		if dir.length_squared() > 0.0001:
			cam.position += dir.normalized() * (move_speed * mult) * delta

	var st := _step_vgm2_native()
	if hud != null and hud_visible:
		hud.text = (
			"Chavin v4 Photoreal Living World (%dk Living + 8.08M Skeleton) | %s | Drawn: %dk tris | Cut: %.0f us | FPS: %d\n" +
			"1-8 Vistas | M Mode:%s | V Living:%s | [/] Detail:%.2f | T Tour:%s | F Torch:%s | L Sun:%s | H HUD"
		) % [
			living_instances_total / 1000, active_bookmark_name, st["drawn_tris"] / 1000, st["native_cut_us"], Engine.get_frames_per_second(),
			AUDIT_NAMES[audit_mode], "ON" if (living_visible and audit_mode == 0) else "off",
			detail_strength, "ON" if tour_active else "off", "ON" if head_light.visible else "off", SUN_NAMES[sun_preset]
		]

func _exit_tree() -> void:
	for ai in range(cached_rids.size()):
		var rids: Dictionary = cached_rids[ai]
		for rid in rids.values(): RenderingServer.free_rid(rid)
		rids.clear(); cached_meshes[ai].clear()
