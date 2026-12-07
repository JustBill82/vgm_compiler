extends Node3D
## Mesa Verde Balcony House (az9d-mx47) — True Zero-GLB Native C++20 VGM2 Live Walkthrough (Godot 4.7.1)
##
## Powered by `libvgm2_native.so` (`Vgm2NativeKernel`):
##   - 3 nested `.vgm_macro` tiers mmap'd straight off disk (0.08 m alcove -> 0.035 m core -> 0.02 m hero)
##   - Crack-free residency-aware top-down CSR DAG traversal (`step_cut`)
##   - Indexed `Mesh::ARRAY_MAX` per-cluster GPU upload + bounded LRU cache + 0-hole cold jumps
##   - Union-AABB early-Z nested 3D volume clipping (tier 1 clips CORE_CUTOUT, tier 2 clips HERO_CUTOUT)
##   - Epistemic SWIR sandstone shader: M cycles 0.0 tactile / 1.0 raw 1500 nm SWIR truth / 2.0 provenance
##   - Layer 2 analytical Jolt colliders + Layer 3 Forma juniper viga MultiMeshInstance3D
##   - 5 Balcony House vistas (`1`-`5`), headlamp (`F`), audit toggle (`M`), WASD+Mouse+QE+Scroll

const VGM_DIR := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/vgm_build"
const PHYSICS_JSON := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/out/balcony_layer23_physics_and_vigas.json"
const ANATOMY_JSON := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/out/balcony_spatial_anatomy.json"
const VIGA_GLB := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/forma_src/balcony_juniper_viga.glb"
const PHOTO_TIER0_JSON := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/out/balcony_photo_tier0_forest_v03.json"
const BENCH_JSON_OUT := "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/out/godot_balcony_vgm2_bench.json"

const TAU_PX := 1.4
const MAX_STREAM_CLUSTERS_PER_FRAME: int = 6
const MAX_CACHED_RIDS: int = 1500
const BENCH_SETTLE_FRAMES: int = 14

var max_stream_clusters_per_frame: int = MAX_STREAM_CLUSTERS_PER_FRAME
var max_cached_rids: int = MAX_CACHED_RIDS
var exclude_mask: int = 1

var kernel: Object = null
var mats: Array[ShaderMaterial] = []
var cached_meshes: Array = []
var cached_rids: Array = []
var planes_buf := PackedFloat32Array()
var cached_scenario: RID = RID()
var mask_synth_closure_bit: int = 0
var last_cam_xform: Transform3D = Transform3D()
var last_cam_fov: float = -1.0
var last_vp_h: float = -1.0
var hud_accum_sec: float = 0.0

var cam: Camera3D
var sun: DirectionalLight3D
var env_res: Environment
var sky_mat: ProceduralSkyMaterial
var head_light: SpotLight3D
var hud: Label
var hud_panel: PanelContainer

var yaw: float = 0.0
var pitch: float = 0.0
var move_speed: float = 6.0
var audit_mode: int = 0
var detail_strength: float = 1.0
var hide_synthetic_closure: bool = false
var sun_preset: int = 0
var hud_visible: bool = true
var active_bookmark_name: String = ""

# Benchmark / telemetry state
var bench_mode: bool = false
var bench_phase: int = 0
var bench_step: int = 0
var bench_frame0_log: Array = []
var bench_records: Array = []
var bench_step_samples: Array = []
var bench_cut_us_samples: Array = []
var startup_header_ms: float = 0.0
var evicted_rids_total: int = 0
var total_stream_bytes: int = 0
var total_raw_corners: int = 0
var total_uniq_verts: int = 0
var total_missing_holes: int = 0
var idle_hits_count: int = 0
var root_count_total: int = 0
var rids_created_total: int = 0
var rids_freed_total: int = 0
var layer2_boxes: int = 0
var layer2_cylinders: int = 0
var layer2_thin_walls: int = 0
var multimesh_viga_instances: int = 0
var photo_tier0_root: Node3D = null
var photo_tier0_visible: bool = true
var tier0_photo_tris: int = 0
var forest_tree_instances: int = 0

# Exact 6 Balcony House viewpoints (Godot Y-up: x_g = x_zup, y_g = z_zup, z_g = -y_zup)
var bookmarks := [
	{
		"name": "Soda Canyon Overlook (4-Tier Photo+LiDAR)",
		"pos": Vector3(-78.12, 2.29, 20.98),
		"look": Vector3(-2.40, 0.33, -1.58),
		"fov": 33.7, "speed": 24.0, "lamp": false,
	},
	{
		"name": "Canyon Rim Overview",
		"pos": Vector3(-30.336, 8.025, -6.5402),
		"look": Vector3(-0.187, 1.525, 1.2725),
		"fov": 42.55, "speed": 22.0, "lamp": false,
	},
	{
		"name": "Hero Balcony Facade",
		"pos": Vector3(-4.0622, 0.729, -2.3799),
		"look": Vector3(2.081, 1.729, 4.121),
		"fov": 39.76, "speed": 3.2, "lamp": true,
	},
	{
		"name": "South Kiva",
		"pos": Vector3(-4.2501, 0.175, -2.4484),
		"look": Vector3(0.4467, -1.825, -0.7338),
		"fov": 37.3, "speed": 2.4, "lamp": true,
	},
	{
		"name": "North Kiva",
		"pos": Vector3(-7.9775, 0.375, 6.304),
		"look": Vector3(-2.2967, -1.825, 6.7811),
		"fov": 37.3, "speed": 2.4, "lamp": true,
	},
	{
		"name": "Crawl Passage",
		"pos": Vector3(-2.4534, 0.375, -4.4539),
		"look": Vector3(2.5043, -1.225, -6.37),
		"fov": 37.3, "speed": 1.8, "lamp": true,
	}
]

const AUDIT_NAMES := ["0: Tactile Cliff House Sandstone", "1: Pure 1500 nm SWIR Truth", "2: Provenance Overlay"]
const SUN_NAMES := ["Canyon Morning (East Raking)", "High Mesa Noon", "Golden Alcove Afternoon", "Night Kiva Torch"]

func zup_to_godot(x: float, y: float, z: float) -> Vector3:
	return Vector3(x, z, -y)

# ---------------------------------------------------------------- materials
func _make_epistemic_mat(voxel_res_m: float, dl_s: float, deshadow_s: float, rough_bias: float, clip_boxes: Array) -> ShaderMaterial:
	var base_sh: Shader = load("res://balcony_swir_sandstone.gdshader")
	var sh: Shader = base_sh
	if clip_boxes.is_empty():
		# Strip `discard;` from leaf tiers (e.g. Hero 2cm) to restore hardware Early-Z / Hi-Z!
		var code: String = base_sh.code
		var p0: int = code.find("/*CHILD_CLIP_BEGIN*/")
		var p1: int = code.find("/*CHILD_CLIP_END*/")
		if p0 >= 0 and p1 > p0:
			var leaf_sh := Shader.new()
			leaf_sh.code = code.substr(0, p0) + code.substr(p1 + 18)
			sh = leaf_sh
	var mat := ShaderMaterial.new()
	mat.shader = sh
	mat.set_shader_parameter("u_audit_mode", float(audit_mode))
	mat.set_shader_parameter("u_detail_strength", detail_strength)
	mat.set_shader_parameter("u_voxel_res_m", voxel_res_m)
	mat.set_shader_parameter("u_dyadic_origin", Vector3(-6.5, -3.5, -3.0))
	mat.set_shader_parameter("u_delight_strength", dl_s)
	mat.set_shader_parameter("u_deshadow_strength", deshadow_s)
	mat.set_shader_parameter("u_roughness_bias", rough_bias)
	mat.set_shader_parameter("u_swir_gain", 1.0)
	mat.set_shader_parameter("u_swir_albedo_mix", 1.0)
	var n_clips: int = mini(clip_boxes.size(), 8)
	mat.set_shader_parameter("child_count", n_clips)
	var mins := PackedVector3Array()
	var maxs := PackedVector3Array()
	var umin := Vector3(1e9, 1e9, 1e9)
	var umax := Vector3(-1e9, -1e9, -1e9)
	for i in range(n_clips):
		var pair: Array = clip_boxes[i]
		var b0: Vector3 = pair[0]
		var b1: Vector3 = pair[1]
		mins.append(b0)
		maxs.append(b1)
		umin = Vector3(minf(umin.x, b0.x), minf(umin.y, b0.y), minf(umin.z, b0.z))
		umax = Vector3(maxf(umax.x, b1.x), maxf(umax.y, b1.y), maxf(umax.z, b1.z))
	mat.set_shader_parameter("child_union_min", umin)
	mat.set_shader_parameter("child_union_max", umax)
	mat.set_shader_parameter("child_min", mins)
	mat.set_shader_parameter("child_max", maxs)
	return mat

func _set_audit_mode(v: float) -> void:
	audit_mode = int(round(v))
	for m in mats:
		m.set_shader_parameter("u_audit_mode", float(audit_mode))

# ---------------------------------------------------------------- layer 2/3
func _read_json_dict(path: String) -> Dictionary:
	if not FileAccess.file_exists(path):
		push_warning("Missing JSON artifact: " + path)
		return {}
	var txt: String = FileAccess.get_file_as_string(path)
	if txt.is_empty():
		return {}
	var parsed: Variant = JSON.parse_string(txt)
	if parsed is Dictionary:
		return parsed as Dictionary
	push_warning("JSON artifact is not a Dictionary: " + path)
	return {}

func _json_array(d: Dictionary, key: String) -> Array:
	var v: Variant = d.get(key, [])
	if v is Array:
		return v as Array
	return []

func _godot_box_from_zup(bbox_zup: Array) -> Dictionary:
	# bbox_zup order is [xmin, xmax, ymin, ymax, zmin, zmax] in centered Z-up metres.
	var x0: float = float(bbox_zup[0])
	var x1: float = float(bbox_zup[1])
	var y0: float = float(bbox_zup[2])
	var y1: float = float(bbox_zup[3])
	var z0: float = float(bbox_zup[4])
	var z1: float = float(bbox_zup[5])
	return {
		"center_godot": [0.5 * (x0 + x1), 0.5 * (z0 + z1), -0.5 * (y0 + y1)],
		"size_godot": [x1 - x0, z1 - z0, y1 - y0],
	}

func _basis_aligning(local_axis: Vector3, world_axis: Vector3, scale_along: float, scale_across: float) -> Basis:
	var ax: Vector3 = world_axis.normalized()
	if ax.length_squared() < 0.5:
		ax = Vector3.UP
	var helper: Vector3 = Vector3.UP if absf(ax.dot(Vector3.UP)) < 0.9 else Vector3.RIGHT
	var b1: Vector3 = helper.cross(ax).normalized()
	var b2: Vector3 = ax.cross(b1).normalized()
	if local_axis == Vector3.UP:
		return Basis(b2 * scale_across, ax * scale_along, b1 * scale_across)
	elif local_axis == Vector3.BACK:
		return Basis(b1 * scale_across, b2 * scale_across, ax * scale_along)
	return Basis(ax * scale_along, b1 * scale_across, b2 * scale_across)

func _load_first_mesh(path: String) -> Mesh:
	if not FileAccess.file_exists(path):
		push_warning("Missing GLB archetype: " + path)
		return null
	var doc := GLTFDocument.new()
	var st := GLTFState.new()
	if doc.append_from_file(path, st) != OK:
		push_warning("GLTFDocument failed to read: " + path)
		return null
	var node: Node = doc.generate_scene(st)
	if node == null:
		return null
	var q: Array = [node]
	var found: Mesh = null
	while not q.is_empty():
		var nd: Node = q.pop_back()
		for ch in nd.get_children():
			q.append(ch)
		if nd is MeshInstance3D:
			var mi: MeshInstance3D = nd as MeshInstance3D
			if mi.mesh != null:
				found = mi.mesh
				break
	node.free()
	return found

func _shape_desc(s: Shape3D) -> String:
	# Guardrail: branch on the concrete shape BEFORE reading shape-specific properties.
	if s is BoxShape3D:
		var bx: BoxShape3D = s as BoxShape3D
		return "BoxShape3D %s" % str(bx.size)
	elif s is CylinderShape3D:
		var cy: CylinderShape3D = s as CylinderShape3D
		return "CylinderShape3D r=%.3f h=%.3f" % [cy.radius, cy.height]
	return "Shape3D"

func _build_layer23_physics() -> void:
	var phys: Dictionary = _read_json_dict(PHYSICS_JSON)
	var boxes: Array = _json_array(phys, "jolt_box_colliders").duplicate()
	var vigas: Array = _json_array(phys, "clean_juniper_vigas")
	for vg in vigas:
		var vd: Dictionary = vg
		var jc: Variant = vd.get("jolt_collider", null)
		if jc is Dictionary:
			var cd: Dictionary = (jc as Dictionary).duplicate()
			cd["id"] = str(vd.get("id", "viga_cyl"))
			boxes.append(cd)

	# Layer 2 supplement: `balcony_spatial_anatomy.json` top-level `thin_wall_candidate_boxes`
	# (only used when the physics artifact does not already carry the 8 thin-wall proxies).
	for b in boxes:
		var bd: Dictionary = b
		if str(bd.get("role", "")) == "thin_wall_safety_proxy":
			layer2_thin_walls += 1
	if layer2_thin_walls < 8:
		var anat: Dictionary = _read_json_dict(ANATOMY_JSON)
		var tw_list: Array = _json_array(anat, "thin_wall_candidate_boxes")
		for i in range(tw_list.size()):
			var tw: Dictionary = tw_list[i]
			var bb: Variant = tw.get("bbox_centered_zup_m", null)
			if not (bb is Array):
				continue
			var conv: Dictionary = _godot_box_from_zup(bb as Array)
			boxes.append({
				"id": "anatomy_thin_wall_box_%02d" % i,
				"shape": "BoxShape3D",
				"role": "thin_wall_safety_proxy",
				"center_godot": conv["center_godot"],
				"size_godot": conv["size_godot"],
				"source": "balcony_spatial_anatomy.json",
			})
			layer2_thin_walls += 1

	var body := StaticBody3D.new()
	body.name = "BalconyLayer2AnalyticalColliders"
	add_child(body)
	for b in boxes:
		var bd: Dictionary = b
		var shape_kind: String = str(bd.get("shape", "BoxShape3D"))
		var cg: Array = bd.get("center_godot", [0.0, 0.0, 0.0])
		var center := Vector3(float(cg[0]), float(cg[1]), float(cg[2]))
		var cs := CollisionShape3D.new()
		if shape_kind == "CylinderShape3D":
			var cyl := CylinderShape3D.new()
			cyl.radius = float(bd.get("radius", 0.05))
			cyl.height = maxf(float(bd.get("height", 1.0)), 0.02)
			cs.shape = cyl
			var ag: Array = bd.get("axis_godot", [0.0, 1.0, 0.0])
			var axis := Vector3(float(ag[0]), float(ag[1]), float(ag[2]))
			# Godot CylinderShape3D is Y-aligned: rotate local +Y onto the measured viga axis.
			cs.transform = Transform3D(_basis_aligning(Vector3.UP, axis, 1.0, 1.0), center)
			layer2_cylinders += 1
		else:
			var bx := BoxShape3D.new()
			var sg: Array = bd.get("size_godot", [1.0, 1.0, 1.0])
			bx.size = Vector3(
				maxf(float(sg[0]), 0.02), maxf(float(sg[1]), 0.02), maxf(float(sg[2]), 0.02)
			)
			cs.shape = bx
			cs.transform = Transform3D(Basis.IDENTITY, center)
			layer2_boxes += 1
		cs.name = str(bd.get("id", "collider"))
		body.add_child(cs)

	multimesh_viga_instances = _build_viga_multimesh(vigas)
	print("[BALCONY_LAYER23] boxes=%d cylinders=%d thin_wall_proxies=%d viga_multimesh=%d (%s)" % [
		layer2_boxes, layer2_cylinders, layer2_thin_walls, multimesh_viga_instances,
		_shape_desc(body.get_child(0).shape) if body.get_child_count() > 0 else "none",
	])

func _build_viga_multimesh(vigas: Array) -> int:
	if vigas.is_empty():
		return 0
	var mesh: Mesh = _load_first_mesh(VIGA_GLB)
	if mesh == null:
		return 0
	var aabb: AABB = mesh.get_aabb()
	var ext: Vector3 = aabb.size
	# Unit archetype: radius 1.0, length 1.0 along Forma's +Z. Detect the long axis defensively.
	var local_axis := Vector3.BACK
	if ext.y <= ext.x and ext.y <= ext.z:
		local_axis = Vector3.UP
	elif ext.x <= ext.y and ext.x <= ext.z:
		local_axis = Vector3.RIGHT
	var ext_along: float = maxf(absf(ext.dot(local_axis)), 1e-4)
	var ext_a: float = maxf(ext.x, ext.z) if local_axis == Vector3.UP else maxf(ext.x, ext.y)
	var ext_b: float = maxf(ext.z, ext.y) if local_axis == Vector3.UP else maxf(ext.z, ext.y)
	var ext_across: float = maxf(minf(ext_a, ext_b), 1e-4)
	var half_across: float = 0.5 * ext_across

	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = vigas.size()

	var jmat := StandardMaterial3D.new()
	jmat.albedo_color = Color(0.42, 0.31, 0.21, 1.0)
	jmat.roughness = 0.88
	jmat.metallic = 0.0

	var mmi := MultiMeshInstance3D.new()
	mmi.name = "BalconyLayer3JuniperVigas"
	mmi.multimesh = mm
	mmi.material_override = jmat
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	add_child(mmi)

	for i in range(vigas.size()):
		var vg: Dictionary = vigas[i]
		var jc: Dictionary = vg.get("jolt_collider", {})
		var cg: Array = jc.get("center_godot", [0.0, 0.0, 0.0])
		var ag: Array = jc.get("axis_godot", [0.0, 1.0, 0.0])
		var center := Vector3(float(cg[0]), float(cg[1]), float(cg[2]))
		var axis := Vector3(float(ag[0]), float(ag[1]), float(ag[2]))
		var radius: float = float(jc.get("radius", float(vg.get("radius_m", 0.04))))
		var height: float = float(jc.get("height", float(vg.get("length_m", 1.0))))
		var basis := _basis_aligning(local_axis, axis, height / ext_along, radius / half_across)
		mm.set_instance_transform(i, Transform3D(basis, center))
	return vigas.size()

func _load_all_meshes(path: String) -> Array:
	var out: Array = []
	if not FileAccess.file_exists(path):
		push_warning("Missing GLB asset: " + path)
		return out
	var doc := GLTFDocument.new()
	var st := GLTFState.new()
	if doc.append_from_file(path, st) != OK:
		push_warning("GLTFDocument failed to read: " + path)
		return out
	var root_node: Node = doc.generate_scene(st)
	if root_node == null:
		return out
	# Walk scene tree accumulating local Node3D transforms relative to GLB root.
	var stack: Array = [[root_node, Transform3D.IDENTITY]]
	while not stack.is_empty():
		var item: Array = stack.pop_back()
		var nd: Node = item[0] as Node
		var xf: Transform3D = item[1] as Transform3D
		var cur_xf: Transform3D = xf
		if nd is Node3D and nd != root_node:
			var n3: Node3D = nd as Node3D
			cur_xf = xf * n3.transform
		if nd is MeshInstance3D:
			var mi: MeshInstance3D = nd as MeshInstance3D
			if mi.mesh != null:
				out.append({"mesh": mi.mesh, "xform": cur_xf})
		for ch in nd.get_children():
			stack.append([ch, cur_xf])
	root_node.free()
	return out

func _load_image_texture(path: String) -> ImageTexture:
	if not FileAccess.file_exists(path):
		push_warning("Missing texture image: " + path)
		return null
	var img: Image = Image.load_from_file(path)
	if img == null or img.is_empty():
		push_warning("Failed to decode image: " + path)
		return null
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)

func _build_photo_tier0_and_forest() -> void:
	var man: Dictionary = _read_json_dict(PHOTO_TIER0_JSON)
	if man.is_empty():
		return
	photo_tier0_root = Node3D.new()
	photo_tier0_root.name = "BalconyPhotoTier0AndForest"
	add_child(photo_tier0_root)

	# 1. Mount Tier 0 single-photo UV-PBR cliff + flat Chapin Mesa plateau
	var cliff_glb: String = str(man.get("cliff_glb", ""))
	var cliff_meshes: Array = _load_all_meshes(cliff_glb)
	if not cliff_meshes.is_empty():
		var c_entry: Dictionary = cliff_meshes[0] as Dictionary
		var c_mesh: Mesh = c_entry["mesh"] as Mesh
		var c_mat := StandardMaterial3D.new()
		var tex_alb: ImageTexture = _load_image_texture(str(man.get("cliff_albedo_png", "")))
		var tex_nrm: ImageTexture = _load_image_texture(str(man.get("cliff_normal_png", "")))
		var tex_rgh: ImageTexture = _load_image_texture(str(man.get("cliff_rough_png", "")))
		if tex_alb != null:
			c_mat.albedo_texture = tex_alb
		if tex_nrm != null:
			c_mat.normal_enabled = true
			c_mat.normal_texture = tex_nrm
			c_mat.normal_scale = 0.85
		if tex_rgh != null:
			c_mat.roughness = 1.0
			c_mat.roughness_texture = tex_rgh
			c_mat.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
		else:
			c_mat.roughness = 0.92
		c_mat.metallic = 0.0
		c_mat.metallic_specular = 0.16
		c_mat.cull_mode = BaseMaterial3D.CULL_BACK

		var c_mi := MeshInstance3D.new()
		c_mi.name = "Tier0PhotoCliffUVPBR"
		c_mi.mesh = c_mesh
		c_mi.material_override = c_mat
		c_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
		photo_tier0_root.add_child(c_mi)
		tier0_photo_tris = int(man.get("cliff_tris", 0))

	# 2. Build shared alpha-scissor backlit botanical frond materials (pinyon + juniper)
	var frond_mats: Dictionary = {}
	var atlases: Dictionary = man.get("frond_atlases", {}) as Dictionary
	for sp_key_var in atlases.keys():
		var sp_key: String = str(sp_key_var)
		var fa: Dictionary = atlases[sp_key] as Dictionary
		var f_mat := StandardMaterial3D.new()
		var f_rgba: ImageTexture = _load_image_texture(str(fa.get("rgba_png", "")))
		var f_nrm: ImageTexture = _load_image_texture(str(fa.get("normal_png", "")))
		if f_rgba != null:
			f_mat.albedo_texture = f_rgba
		if f_nrm != null:
			f_mat.normal_enabled = true
			f_mat.normal_texture = f_nrm
			f_mat.normal_scale = 0.75
		f_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		f_mat.alpha_scissor_threshold = 0.42
		f_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
		f_mat.roughness = 0.80
		f_mat.metallic = 0.0
		f_mat.metallic_specular = 0.14
		f_mat.backlight_enabled = true
		f_mat.backlight = Color(0.22, 0.32, 0.09) if sp_key == "pinyon" else Color(0.28, 0.34, 0.12)
		frond_mats[sp_key] = f_mat

	# 3. Group 142 watershed tree instances by archetype and mount via MultiMeshInstance3D
	var trees: Array = _json_array(man, "trees")
	var by_arch: Dictionary = {}
	for t_var in trees:
		var td: Dictionary = t_var as Dictionary
		var aname: String = str(td.get("archetype", "juniper_mesa"))
		if not by_arch.has(aname):
			by_arch[aname] = []
		var lst: Array = by_arch[aname] as Array
		lst.append(td)

	var bark_mat := StandardMaterial3D.new()
	bark_mat.albedo_color = Color(0.32, 0.25, 0.19, 1.0)
	bark_mat.roughness = 0.94
	bark_mat.metallic = 0.0

	var arch_defs: Dictionary = man.get("archetypes", {}) as Dictionary
	var n_mounted_trees: int = 0
	for aname_var in by_arch.keys():
		var aname: String = str(aname_var)
		if not arch_defs.has(aname):
			continue
		var adef: Dictionary = arch_defs[aname] as Dictionary
		var inst_list: Array = by_arch[aname] as Array
		if inst_list.is_empty():
			continue

		var xforms: Array = []
		for td_var in inst_list:
			var td: Dictionary = td_var as Dictionary
			var pg: Array = td.get("pos_godot", [0.0, 0.0, 0.0]) as Array
			var sg: Array = td.get("scale_godot", [1.0, 1.0, 1.0]) as Array
			var yaw_r: float = float(td.get("yaw_rad", 0.0))
			var b_xf: Basis = Basis(Vector3.UP, yaw_r).scaled(Vector3(float(sg[0]), float(sg[1]), float(sg[2])))
			xforms.append(Transform3D(b_xf, Vector3(float(pg[0]), float(pg[1]), float(pg[2]))))
		n_mounted_trees += inst_list.size()

		# 3a. Multi-part gnarled Forma bark wood skeleton
		var wood_parts: Array = _load_all_meshes(str(adef.get("wood_glb", "")))
		for wi in range(wood_parts.size()):
			var wp: Dictionary = wood_parts[wi] as Dictionary
			var w_mesh: Mesh = wp["mesh"] as Mesh
			var w_local: Transform3D = wp["xform"] as Transform3D
			var mm_w := MultiMesh.new()
			mm_w.transform_format = MultiMesh.TRANSFORM_3D
			mm_w.mesh = w_mesh
			mm_w.instance_count = xforms.size()
			for ii in range(xforms.size()):
				var t_inst: Transform3D = xforms[ii] as Transform3D
				mm_w.set_instance_transform(ii, t_inst * w_local)
			var mmi_w := MultiMeshInstance3D.new()
			mmi_w.name = "ForestWood_%s_%02d" % [aname, wi]
			mmi_w.multimesh = mm_w
			mmi_w.material_override = bark_mat
			mmi_w.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
			photo_tier0_root.add_child(mmi_w)

		# 3b. Curved alpha-scissor needle-frond canopy
		var frond_parts: Array = _load_all_meshes(str(adef.get("frond_glb", "")))
		var sp_name: String = str(adef.get("frond_species", "juniper"))
		var f_mat_use: Material = frond_mats.get(sp_name, null) as Material
		if not frond_parts.is_empty():
			var fp: Dictionary = frond_parts[0] as Dictionary
			var f_mesh: Mesh = fp["mesh"] as Mesh
			var mm_f := MultiMesh.new()
			mm_f.transform_format = MultiMesh.TRANSFORM_3D
			mm_f.mesh = f_mesh
			mm_f.instance_count = xforms.size()
			for ii in range(xforms.size()):
				mm_f.set_instance_transform(ii, xforms[ii] as Transform3D)
			var mmi_f := MultiMeshInstance3D.new()
			mmi_f.name = "ForestFronds_%s" % aname
			mmi_f.multimesh = mm_f
			if f_mat_use != null:
				mmi_f.material_override = f_mat_use
			mmi_f.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
			photo_tier0_root.add_child(mmi_f)

	forest_tree_instances = n_mounted_trees
	print("[BALCONY_PHOTO_TIER0] cliff_tris=%d forest_trees=%d (UV-PBR + alpha-scissor Forma botany)" % [
		tier0_photo_tris, forest_tree_instances
	])

# ---------------------------------------------------------------- atmosphere
func _apply_sun_preset(idx: int) -> void:
	sun_preset = idx % 4
	if sun_preset == 0:
		sun.visible = true
		sun.light_color = Color(1.0, 0.96, 0.89)
		sun.light_energy = 1.30
		sun.look_at_from_position(Vector3(-42.0, 46.0, 24.0), Vector3(0.0, -1.0, 0.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.22, 0.44, 0.74)
		sky_mat.sky_horizon_color = Color(0.64, 0.76, 0.86)
		env_res.ambient_light_energy = 0.30
		env_res.tonemap_exposure = 0.80
	elif sun_preset == 1:
		sun.visible = true
		sun.light_color = Color(1.0, 0.99, 0.96)
		sun.light_energy = 1.55
		sun.look_at_from_position(Vector3(-14.0, 120.0, 8.0), Vector3(0.0, -1.0, 0.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.18, 0.40, 0.78)
		sky_mat.sky_horizon_color = Color(0.62, 0.75, 0.90)
		env_res.ambient_light_energy = 0.36
		env_res.tonemap_exposure = 0.78
	elif sun_preset == 2:
		sun.visible = true
		sun.light_color = Color(1.0, 0.76, 0.50)
		sun.light_energy = 1.48
		sun.look_at_from_position(Vector3(-95.0, 26.0, 75.0), Vector3(0.0, 1.0, 4.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.20, 0.30, 0.52)
		sky_mat.sky_horizon_color = Color(0.82, 0.56, 0.38)
		env_res.ambient_light_energy = 0.26
		env_res.tonemap_exposure = 0.84
	else:
		sun.visible = true
		sun.light_color = Color(0.45, 0.58, 0.85)
		sun.light_energy = 0.16
		sun.look_at_from_position(Vector3(-60.0, 40.0, 30.0), Vector3(0.0, -1.0, 0.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.03, 0.05, 0.10)
		sky_mat.sky_horizon_color = Color(0.08, 0.11, 0.18)
		env_res.ambient_light_energy = 0.10
		env_res.tonemap_exposure = 0.92
		head_light.visible = true

# ---------------------------------------------------------------- lifecycle
func _ready() -> void:
	for arg: String in OS.get_cmdline_user_args():
		if arg == "--bench":
			bench_mode = true
		elif arg.begins_with("--stress-budget="):
			max_stream_clusters_per_frame = int(arg.substr("--stress-budget=".length()))
		elif arg.begins_with("--max-rids="):
			max_cached_rids = int(arg.substr("--max-rids=".length()))
		elif arg.begins_with("--exclude-mask="):
			exclude_mask = int(arg.substr("--exclude-mask=".length()))
	planes_buf.resize(24)

	env_res = Environment.new()
	var sky := Sky.new()
	sky_mat = ProceduralSkyMaterial.new()
	sky.sky_material = sky_mat
	env_res.background_mode = Environment.BG_SKY
	env_res.sky = sky
	env_res.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env_res.tonemap_mode = Environment.TONE_MAPPER_ACES
	env_res.tonemap_white = 4.0
	env_res.ssao_enabled = not bench_mode
	env_res.ssao_radius = 1.2
	env_res.ssao_intensity = 1.8
	env_res.fog_enabled = not bench_mode
	env_res.fog_light_color = Color(0.66, 0.74, 0.84)
	env_res.fog_density = 0.0016
	var we := WorldEnvironment.new()
	we.environment = env_res
	add_child(we)

	sun = DirectionalLight3D.new()
	sun.shadow_enabled = not bench_mode
	sun.directional_shadow_max_distance = 240.0
	sun.shadow_bias = 0.04
	sun.shadow_normal_bias = 1.2
	add_child(sun)

	# Sheltered alcove bounce light: recessed kiva/roomblock fill lamps (never synthetic detail).
	for lp in [
		[zup_to_godot(2.08, -4.12, 1.20), Color(1.0, 0.90, 0.76), 0.45, 6.0],
		[zup_to_godot(-0.93, -3.02, -0.40), Color(1.0, 0.86, 0.70), 0.40, 7.0],
		[zup_to_godot(0.45, 0.73, 0.20), Color(1.0, 0.82, 0.64), 0.35, 5.0],
		[zup_to_godot(-2.30, -6.78, 0.20), Color(1.0, 0.82, 0.64), 0.35, 5.0],
		[zup_to_godot(1.99, 4.96, 0.60), Color(1.0, 0.88, 0.72), 0.30, 4.5],
	]:
		var l := OmniLight3D.new()
		l.position = lp[0]
		l.light_color = lp[1]
		l.light_energy = lp[2]
		l.omni_range = lp[3]
		l.omni_attenuation = 1.6
		add_child(l)

	cam = Camera3D.new()
	cam.fov = 42.0
	cam.near = 0.04
	cam.far = 4000.0
	add_child(cam)
	cam.current = true

	head_light = SpotLight3D.new()
	head_light.light_color = Color(1.0, 0.92, 0.80)
	head_light.light_energy = 0.70
	head_light.spot_range = 14.0
	head_light.spot_angle = 44.0
	head_light.spot_attenuation = 1.8
	head_light.visible = false
	cam.add_child(head_light)

	_apply_sun_preset(0)

	assert(ClassDB.class_exists("Vgm2NativeKernel"), "Vgm2NativeKernel GDExtension not loaded!")
	kernel = ClassDB.instantiate("Vgm2NativeKernel")

	var t0 := Time.get_ticks_usec()
	# Archive table: [filename, max_dist_m, bmin_zup, bmax_zup, res_m, delight, deshadow, rough_bias, clip_boxes_godot]
	# Nested cutout tiers use max_dist=9999.0 so the VGM DAG itself collapses distant tiers to 1 root cluster with ZERO cutout holes!
	var specs := [
		[
			"balcony_alcove_008m.vgm_macro", 9999.0,
			Vector3(-26.0, -33.0, -16.0), Vector3(13.0, 39.0, 9.0),
			0.08, 0.40, 0.36, 0.00,
			[[Vector3(-9.7, -10.7, -16.7), Vector3(10.2, 6.2, 20.2)]],
		],
		[
			"balcony_core_0035m.vgm_macro", 9999.0,
			Vector3(-10.0, -20.5, -11.0), Vector3(10.5, 17.0, 6.5),
			0.035, 0.38, 0.34, -0.01,
			[[Vector3(-2.8, -4.8, -0.8), Vector3(5.8, 5.8, 9.8)]],
		],
		[
			"balcony_hero_002m.vgm_macro", 9999.0,
			Vector3(-3.0, -10.0, -5.0), Vector3(6.0, 1.0, 6.0),
			0.02, 0.32, 0.30, -0.03,
			[],
		],
	]

	for sp: Array in specs:
		var handle: int = kernel.call("load_archive", VGM_DIR + "/" + str(sp[0]), float(sp[1]), sp[2], sp[3])
		assert(handle >= 0, "Failed to mmap VGM2 archive: " + str(sp[0]))
		mats.append(_make_epistemic_mat(float(sp[4]), float(sp[5]), float(sp[6]), float(sp[7]), sp[8]))
		cached_meshes.append({})
		cached_rids.append({})
	startup_header_ms = float(Time.get_ticks_usec() - t0) / 1000.0
	mask_synth_closure_bit = int(kernel.call("get_mask_synthetic_closure"))
	cached_scenario = get_world_3d().scenario

	# Pre-warm every coarse root cluster so frame 0 and every cold teleport have ZERO holes.
	var roots: PackedInt32Array = kernel.call("get_root_clusters")
	root_count_total = roots.size() >> 1
	for rk in range(0, roots.size(), 2):
		_upload_cluster(roots[rk], roots[rk + 1], false, cached_scenario)
	print("[BALCONY-VGM2-C++20] mmap 3 VGM2 tiers (0.08/0.035/0.02 m) + %d resident roots in %.2f ms" % [
		root_count_total, startup_header_ms
	])

	_build_layer23_physics()
	_build_photo_tier0_and_forest()

	if not bench_mode:
		var canvas := CanvasLayer.new()
		hud_panel = PanelContainer.new()
		hud_panel.position = Vector2(10, 10)
		var sb := StyleBoxFlat.new()
		sb.bg_color = Color(0.05, 0.07, 0.10, 0.72)
		sb.corner_radius_top_left = 6
		sb.corner_radius_top_right = 6
		sb.corner_radius_bottom_left = 6
		sb.corner_radius_bottom_right = 6
		sb.content_margin_left = 12
		sb.content_margin_right = 12
		sb.content_margin_top = 8
		sb.content_margin_bottom = 8
		hud_panel.add_theme_stylebox_override("panel", sb)
		hud = Label.new()
		hud.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0))
		hud.add_theme_font_size_override("font_size", 14)
		hud_panel.add_child(hud)
		canvas.add_child(hud_panel)
		add_child(canvas)

	_goto_bookmark(0)
	if not bench_mode:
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
	rids_created_total += 1
	kernel.call("mark_resident", ai, ci, true)
	total_raw_corners += int(dec[4])
	total_uniq_verts += int(dec[5])
	return int(dec[1])

func _free_all_rids() -> int:
	var freed := 0
	for ai in range(cached_rids.size()):
		var rids: Dictionary = cached_rids[ai]
		for rid in rids.values():
			RenderingServer.free_rid(rid)
			freed += 1
		rids.clear()
		cached_meshes[ai].clear()
	rids_freed_total += freed
	return freed

func _goto_bookmark(idx: int) -> void:
	var bm: Dictionary = bookmarks[clampi(idx, 0, bookmarks.size() - 1)]
	active_bookmark_name = str(bm["name"])
	cam.position = bm["pos"]
	cam.look_at(bm["look"], Vector3.UP)
	cam.fov = float(bm["fov"])
	var e: Vector3 = cam.rotation
	pitch = e.x
	yaw = e.y
	move_speed = float(bm["speed"])
	if sun_preset != 3:
		head_light.visible = bool(bm["lamp"])

# ---------------------------------------------------------------- input
func _input(ev: InputEvent) -> void:
	if bench_mode:
		return
	if ev is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		var mm_ev: InputEventMouseMotion = ev as InputEventMouseMotion
		yaw -= mm_ev.relative.x * 0.0022
		pitch = clampf(pitch - mm_ev.relative.y * 0.0022, -1.50, 1.50)
		cam.rotation = Vector3(pitch, yaw, 0.0)
	elif ev is InputEventMouseButton and ev.pressed:
		var mb: InputEventMouseButton = ev as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			move_speed = clampf(move_speed * 1.22, 0.5, 40.0)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			move_speed = clampf(move_speed / 1.22, 0.5, 40.0)
		elif mb.button_index == MOUSE_BUTTON_LEFT and Input.mouse_mode != Input.MOUSE_MODE_CAPTURED:
			Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	elif ev is InputEventKey and ev.pressed and not ev.echo:
		var k: InputEventKey = ev as InputEventKey
		match k.keycode:
			KEY_ESCAPE:
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if Input.mouse_mode == Input.MOUSE_MODE_CAPTURED else Input.MOUSE_MODE_CAPTURED
			KEY_F:
				head_light.visible = not head_light.visible
			KEY_M:
				_set_audit_mode(float((audit_mode + 1) % 3))
			KEY_P:
				hide_synthetic_closure = not hide_synthetic_closure
			KEY_BRACKETLEFT:
				detail_strength = maxf(0.0, detail_strength - 0.25)
				for m in mats:
					m.set_shader_parameter("u_detail_strength", detail_strength)
			KEY_BRACKETRIGHT:
				detail_strength = minf(1.5, detail_strength + 0.25)
				for m in mats:
					m.set_shader_parameter("u_detail_strength", detail_strength)
			KEY_L:
				_apply_sun_preset(sun_preset + 1)
			KEY_H:
				hud_visible = not hud_visible
				if hud_panel != null:
					hud_panel.visible = hud_visible
			KEY_T:
				photo_tier0_visible = not photo_tier0_visible
				if photo_tier0_root != null:
					photo_tier0_root.visible = photo_tier0_visible
			KEY_1: _goto_bookmark(0)
			KEY_2: _goto_bookmark(1)
			KEY_3: _goto_bookmark(2)
			KEY_4: _goto_bookmark(3)
			KEY_5: _goto_bookmark(4)
			KEY_6: _goto_bookmark(5)

# ---------------------------------------------------------------- native step
func _step_vgm2_native() -> Dictionary:
	var t0 := Time.get_ticks_usec()
	var cam_xf: Transform3D = cam.global_transform
	var cam_g: Vector3 = cam_xf.origin
	var vp_h: float = maxf(float(get_viewport().get_visible_rect().size.y), 720.0)
	var proj_scale: float = cam.get_camera_projection()[1][1] * vp_h * 0.5
	if last_vp_h != vp_h or last_cam_fov != cam.fov or last_cam_xform != cam_xf:
		var planes: Array[Plane] = cam.get_frustum()
		for p in range(6):
			var pl: Plane = planes[p]
			planes_buf[p * 4 + 0] = pl.normal.x
			planes_buf[p * 4 + 1] = pl.normal.y
			planes_buf[p * 4 + 2] = pl.normal.z
			planes_buf[p * 4 + 3] = pl.d
		last_cam_xform = cam_xf
		last_cam_fov = cam.fov
		last_vp_h = vp_h

	# exclude_mask bit 0 == the compiled `--mask-box` footprint of CORE_CUTOUT (tier 1) and
	# HERO_CUTOUT (tier 2); the shader's union-AABB child clip still seals the partial-overlap seam.
	var ex_mask: int = exclude_mask
	if hide_synthetic_closure:
		ex_mask = ex_mask | mask_synth_closure_bit
	var res: Dictionary = kernel.call("step_cut", cam_g.x, -cam_g.z, cam_g.y, proj_scale, TAU_PX, planes_buf, ex_mask, false)
	var added: PackedInt32Array = res["added"]
	var removed: PackedInt32Array = res["removed"]
	var stream_q: PackedInt32Array = res["stream_queue"]

	for k in range(0, removed.size(), 2):
		var r_ai: int = removed[k]
		var r_ci: int = removed[k + 1]
		var rids_r: Dictionary = cached_rids[r_ai]
		if rids_r.has(r_ci):
			RenderingServer.instance_set_visible(rids_r[r_ci], false)
	for k in range(0, added.size(), 2):
		var a_ai: int = added[k]
		var a_ci: int = added[k + 1]
		var rids_a: Dictionary = cached_rids[a_ai]
		if rids_a.has(a_ci):
			RenderingServer.instance_set_visible(rids_a[a_ci], true)

	var t_up0: int = Time.get_ticks_usec()
	var bytes_this_frame: int = 0
	var n_stream: int = mini(max_stream_clusters_per_frame, stream_q.size() >> 1)
	for k in range(n_stream):
		bytes_this_frame += _upload_cluster(stream_q[k * 2], stream_q[k * 2 + 1], false, cached_scenario)
	var upload_us: int = Time.get_ticks_usec() - t_up0

	if n_stream > 0 or not bool(res["idle_hit"]):
		var ev: PackedInt32Array = kernel.call("evict_lru", max_cached_rids)
		for k in range(0, ev.size(), 2):
			var e_ai: int = ev[k]
			var e_ci: int = ev[k + 1]
			var rids_e: Dictionary = cached_rids[e_ai]
			if rids_e.has(e_ci):
				RenderingServer.free_rid(rids_e[e_ci])
				rids_e.erase(e_ci)
				cached_meshes[e_ai].erase(e_ci)
				evicted_rids_total += 1
				rids_freed_total += 1

	var full_ms := float(Time.get_ticks_usec() - t0) / 1000.0
	var total_ms := float((Time.get_ticks_usec() - t0) - upload_us) / 1000.0
	total_stream_bytes += bytes_this_frame
	var miss_h: int = int(res["missing_hole_clusters"])
	total_missing_holes += miss_h
	if bool(res["idle_hit"]):
		idle_hits_count += 1
	return {
		"native_cut_us": float(res["cut_us"]),
		"total_step_ms": total_ms,
		"cold_upload_ms": float(upload_us) / 1000.0,
		"full_frame_ms": full_ms,
		"drawn_tris": int(res["drawn_tris"]),
		"desired_tris": int(res["desired_cut_tris"]),
		"active_cls": int(res["active_cls"]),
		"missing_holes": miss_h,
		"stream_q": stream_q.size() >> 1,
		"stream_kb": float(bytes_this_frame) / 1024.0,
		"idle_hit": bool(res["idle_hit"]),
	}

# ---------------------------------------------------------------- benchmark
func _finish_bench() -> void:
	var mean_ms: float = 0.0
	var max_ms: float = 0.0
	if not bench_step_samples.is_empty():
		var acc: float = 0.0
		for s in bench_step_samples:
			acc += float(s)
		mean_ms = acc / float(bench_step_samples.size())
		for s in bench_step_samples:
			max_ms = maxf(max_ms, float(s))
	var mean_cut_us: float = 0.0
	if not bench_cut_us_samples.is_empty():
		var acc2: float = 0.0
		for s in bench_cut_us_samples:
			acc2 += float(s)
		mean_cut_us = acc2 / float(bench_cut_us_samples.size())
	var freed: int = _free_all_rids()
	var leaked: int = rids_created_total - rids_freed_total
	var report := {
		"schema_version": "balcony_godot_vgm2_bench_v1",
		"site": "Mesa Verde Balcony House (az9d-mx47)",
		"godot_version": str(Engine.get_version_info()["string"]),
		"startup_header_ms": round(startup_header_ms * 100.0) / 100.0,
		"root_clusters_prewarmed": root_count_total,
		"max_stream_clusters_per_frame": max_stream_clusters_per_frame,
		"max_cached_rids": max_cached_rids,
		"exclude_mask": exclude_mask,
		"audit_modes_exercised": [0.0, 1.0],
		"viewpoints": bookmarks.map(func(b): return str(b["name"])),
		"frame0_cold_jumps": bench_frame0_log,
		"settled_phases": bench_records,
		"total_missing_holes": total_missing_holes,
		"evicted_rids_total": evicted_rids_total,
		"idle_hits": idle_hits_count,
		"rids_created_total": rids_created_total,
		"rids_freed_total": rids_freed_total,
		"leaked_rids": leaked,
		"total_step_ms_samples": bench_step_samples.size(),
		"total_step_ms_mean": round(mean_ms * 1000.0) / 1000.0,
		"total_step_ms_max": round(max_ms * 1000.0) / 1000.0,
		"native_cut_us_mean": round(mean_cut_us * 10.0) / 10.0,
		"indexed_raw_corners": total_raw_corners,
		"indexed_unique_verts": total_uniq_verts,
		"indexed_vertex_reduction_x": round(float(total_raw_corners) / maxf(1.0, float(total_uniq_verts)) * 100.0) / 100.0,
		"total_stream_mb": round(float(total_stream_bytes) / 1048576.0 * 1000.0) / 1000.0,
		"colliders": {
			"box_count": layer2_boxes,
			"cylinder_count": layer2_cylinders,
			"thin_wall_proxies": layer2_thin_walls,
		},
		"multimesh_viga_instances": multimesh_viga_instances,
		"tier0_photo_tris": tier0_photo_tris,
		"forest_tree_instances": forest_tree_instances,
	}
	var fa: FileAccess = FileAccess.open(BENCH_JSON_OUT, FileAccess.WRITE)
	if fa != null:
		fa.store_string(JSON.stringify(report, "  "))
		fa.close()
		print("[BALCONY_VGM2_BENCH] " + JSON.stringify(report))
	else:
		print("[BALCONY_VGM2_BENCH] FAILED to write " + BENCH_JSON_OUT)
	print("[BALCONY_VGM2_GODOT_CLEANUP] freed_rids=%d leaked_rids=%d" % [freed, leaked])
	get_tree().quit(0)

func _process(delta: float) -> void:
	if bench_mode:
		var n_phases: int = bookmarks.size() * 2
		if bench_phase >= n_phases:
			_finish_bench()
			return
		var wp: int = bench_phase >> 1
		var am: float = float(bench_phase & 1)
		if bench_step == 0:
			_goto_bookmark(wp)
			_set_audit_mode(am)
		var st: Dictionary = _step_vgm2_native()
		if bench_step == 0:
			bench_frame0_log.append({
				"phase": bench_phase,
				"wp": bookmarks[wp]["name"],
				"audit_mode": am,
				"drawn_tris": st["drawn_tris"],
				"desired_tris": st["desired_tris"],
				"missing_holes": st["missing_holes"],
				"stream_q": st["stream_q"],
				"native_cut_us": round(float(st["native_cut_us"]) * 10.0) / 10.0,
			})
		elif bench_step >= 2:
			bench_step_samples.append(round(float(st["total_step_ms"]) * 1000.0) / 1000.0)
			bench_cut_us_samples.append(float(st["native_cut_us"]))
		bench_step += 1
		if bench_step >= BENCH_SETTLE_FRAMES:
			bench_records.append({
				"phase": bench_phase,
				"wp": bookmarks[wp]["name"],
				"audit_mode": am,
				"drawn_tris": st["drawn_tris"],
				"desired_tris": st["desired_tris"],
				"active_cls": st["active_cls"],
				"native_cut_us": round(float(st["native_cut_us"]) * 10.0) / 10.0,
				"total_step_ms": round(float(st["total_step_ms"]) * 1000.0) / 1000.0,
				"missing_holes": st["missing_holes"],
				"stream_q": st["stream_q"],
			})
			bench_phase += 1
			bench_step = 0
		return

	var mult := 1.0
	if Input.is_key_pressed(KEY_SHIFT):
		mult = 3.0
	elif Input.is_key_pressed(KEY_ALT):
		mult = 0.35
	var dir := Vector3.ZERO
	if Input.is_key_pressed(KEY_W): dir -= cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_S): dir += cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_A): dir -= cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_D): dir += cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_E) or Input.is_key_pressed(KEY_SPACE): dir += Vector3.UP
	if Input.is_key_pressed(KEY_Q) or Input.is_key_pressed(KEY_CTRL): dir -= Vector3.UP
	if dir.length_squared() > 0.0001:
		cam.position += dir.normalized() * (move_speed * mult) * delta

	var st_live: Dictionary = _step_vgm2_native()
	hud_accum_sec += delta
	if hud != null and hud_visible and hud_accum_sec >= 0.10:
		hud_accum_sec = 0.0
		hud.text = (
			"Balcony House az9d-mx47 4-Tier (Photo UV-PBR + 3 VGM2 LiDAR + %d Trees) | %s | LiDAR: %dk tris (%d cls) | Cut: %.0f us | FPS: %d\n"
			+ "1-6 Vistas | T Photo+Trees:%s | M Audit:%s | [/] Detail:%.2f | P SynthMask:%s | F Lamp:%s | L Sun:%s | H HUD"
		) % [
			forest_tree_instances, active_bookmark_name, int(st_live["drawn_tris"]) / 1000, st_live["active_cls"],
			st_live["native_cut_us"], Engine.get_frames_per_second(),
			"ON" if photo_tier0_visible else "off",
			AUDIT_NAMES[audit_mode], detail_strength, "HIDE" if hide_synthetic_closure else "show",
			"ON" if head_light.visible else "off", SUN_NAMES[sun_preset],
		]

func _exit_tree() -> void:
	var freed := _free_all_rids()
	if bench_mode:
		print("[BALCONY_VGM2_GODOT_CLEANUP] freed_rids=%d leaked_rids=%d" % [
			freed, rids_created_total - rids_freed_total
		])
